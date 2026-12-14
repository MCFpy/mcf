"""
Provide functions for old policy tree allocations.

Most functions are no longer used.

Created on Thu Aug  3 15:23:17 2023
# -*- coding: utf-8 -*-
@author: MLechner
"""
from copy import copy, deepcopy
from math import inf, ceil
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
try:
    import ray
except (ImportError, OSError):
    ray = None
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from mcf import mcf_general as mcf_gp
from mcf import mcf_print_stats as mcf_ps
from mcf import optpolicy_pt_add as opt_pt_add
from mcf import optpolicy_pt_eff as opt_pt_eff
from mcf.mcfoptp_parallel_backend_ray_classical import init_ray_with_fallback, ray_put_all
from mcf.mcfoptp_parallel_backend_forest_executor import make_forest_executor
from mcf.mcfoptp_parallel_backends_base import (batched_tasks, batch_size_fct, SequentialExecutor,
                                                TaskSpec,
                                                )
if TYPE_CHECKING:
    from mcf.optpolicy_main import OptimalPolicy
    from mcf.optpolicy_init import GenCfg, OtherCfg, PtCfg

TreeResult = tuple[int | np.integer | list[list[Any]] | None, float, NDArray[Any] | None]


def policy_tree_allocation(optp_: 'OptimalPolicy',
                           data_df: DataFrame
                           ) -> tuple[DataFrame, str, dict]:
    """Compute optimal policy tree brute force (recursive algorithm)."""
    other_cfg, pt_cfg = optp_.other_cfg, optp_.pt_cfg
    no_of_features = len(optp_.var_x_type)
    if no_of_features > 30:
        txt_warning = ('\n\nWARNING\nWARNING\n'
                       f'{no_of_features} features specified for optimal policy tree. '
                       '\nWARNING Consider reducing this number by substantive reasoning or '
                       'checking variable importance statistics.\nWARNING\n\n'
                       )
    else:
        txt_warning = ''

    tie_allocation = None
    if other_cfg.restricted:
        costs, tie_allocation = opt_pt_add.automatic_cost(optp_, data_df, return_allocation=True)
    else:
        costs = other_cfg.costs_of_treat
    pt_cfg.cost_of_treat_restrict = np.asarray(costs, dtype=float)

    tree = (fit_policy_tree(optp_, data_df) if tie_allocation is None
            else capacity_tied_tree(optp_, data_df, tie_allocation))
    if tree is None:
        raise RuntimeError('No feasible first-level policy tree. Check the minimum '
                           'leaf size and the treatment-share restrictions.')
    pt_cfg.policy_tree = tree
    pt_alloc_np, _, _, pt_alloc_txt, tree_info_dic = pred_policy_allocation(optp_, data_df)
    if other_cfg.restricted and tie_allocation is None:
        capacities = other_cfg.max_by_treat
        if np.any(np.bincount(pt_alloc_np, minlength=len(capacities)) > capacities):
            revised = capacity_tied_tree(optp_, data_df, None, tree=tree)
            if revised is not tree:
                pt_cfg.policy_tree = revised
                pt_alloc_np, _, _, pt_alloc_txt, tree_info_dic = pred_policy_allocation(optp_,
                                                                                         data_df)
    allocation_df = DataFrame(data=pt_alloc_np, columns=('Policy Tree',))
    if pt_alloc_txt is None:
        return allocation_df, '', tree_info_dic

    return allocation_df, pt_alloc_txt + txt_warning, tree_info_dic


def capacity_tied_tree(optp_: 'OptimalPolicy', data_df: DataFrame,
                       clearing: NDArray[Any] | None, *, tree: list[list] | None = None,
                       ) -> list[list] | None:
    """Prefer a feasible tree among equally valuable training rules."""
    caps = optp_.other_cfg.max_by_treat
    scores = data_df[optp_.var_cfg.polscore_name].to_numpy() - optp_.pt_cfg.cost_of_treat_restrict
    candidate = None
    if clearing is not None:
        candidate, alternative = tree_for_marginal_ties(optp_, data_df, clearing)
        if candidate is not None and opt_pt_add.individually_optimal(scores, alternative):
            # Feasible and attains the upper bound for any policy based on these scores.
            return candidate

    if tree is None:
        tree = fit_policy_tree(optp_, data_df)
        if tree is None:
            return candidate
    local = copy(optp_)
    local.pt_cfg = copy(optp_.pt_cfg)
    local.pt_cfg.policy_tree = tree
    predicted, _, _, _, result = pred_policy_allocation(local, data_df, with_regions=True)
    feasible = np.all(np.bincount(predicted, minlength=len(caps)) <= caps)
    if not feasible:
        regions = result['region_df']['region_id'].to_numpy()
        tied, repaired = assign_tied_leaves(tree, regions, scores, caps)
        if repaired is not None:
            return repaired
        if tied and clearing is None:
            # Aggregate leaf rewards can tie even when every individual preference is strict.
            counts = np.bincount(np.argmax(scores, axis=1), minlength=len(caps))
            if np.all(counts <= caps):
                rows = np.arange(len(data_df))
                guide = opt_pt_add.allocate_tied_rows(rows, counts, data_df[list(optp_.var_x_type)])
                candidate, alternative = tree_for_marginal_ties(optp_, data_df, guide)
    if candidate is not None:
        rows = np.arange(len(scores))
        difference = scores[rows, alternative] - scores[rows, predicted]
        tolerance = 8 * np.finfo(float).eps * np.sum(np.abs(difference))
        gain = difference.sum()
        if gain > tolerance or (not feasible and gain >= -tolerance):
            return candidate
    return tree


def assign_tied_leaves(tree: list[list], region_ids: NDArray[Any], scores: NDArray[Any],
                       capacities: NDArray[Any],
                       ) -> tuple[bool, list[list] | None]:
    """Reassign whole fitted leaves among their equally valuable treatments if feasible."""
    ids, positions, sizes = np.unique(region_ids, return_inverse=True, return_counts=True)
    # Subtract the same score from every arm within a row to compare leaf totals accurately.
    margins = scores - scores[:, :1]
    totals = np.zeros((len(ids), scores.shape[1]))
    np.add.at(totals, positions, margins)
    rows = np.arange(len(ids))
    best_arm = np.argmax(totals, axis=1)
    best = totals[rows, best_arm, None]
    absolute = np.zeros_like(totals)
    np.add.at(absolute, positions, np.abs(margins))
    tolerance = 8 * np.finfo(float).eps * (absolute + absolute[rows, best_arm, None])
    ties = best - totals <= tolerance
    if not np.any(ties.sum(axis=1) > 1):
        return False, None
    choices = ties & (sizes[:, None] <= capacities)
    if np.any(~np.any(choices, axis=1)):
        return True, None
    # Solve only over the leaves of this fitted tree. A leaf is indivisible and gets one arm.
    leaves, arms = np.nonzero(choices)
    variables = np.arange(len(leaves))
    matrix = coo_matrix((np.r_[np.ones(len(leaves)), sizes[leaves]],
                         (np.r_[leaves, len(ids) + arms], np.tile(variables, 2))),
                        shape=(len(ids) + len(capacities), len(leaves)))
    lower = np.r_[np.ones(len(ids)), np.zeros(len(capacities))]
    upper = np.r_[np.ones(len(ids)), capacities]
    result = milp(np.zeros(len(leaves)), integrality=np.ones(len(leaves)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper))
    if not result.success:
        return True, None
    selected = result.x > 0.5
    repaired = deepcopy(tree)
    by_id = {node[0]: node for node in repaired}
    for region, arm in zip(ids[leaves[selected]], arms[selected]):
        node, side = divmod(int(region), 2)
        by_id[node][8][side] = int(arm)
    return True, repaired


def tree_for_marginal_ties(optp_: 'OptimalPolicy', data_df: DataFrame,
                           allocation: NDArray[Any],
                           ) -> tuple[list[list] | None, NDArray[Any] | None]:
    """Try a deterministic tree that follows a feasible individual assignment."""
    local = copy(optp_)
    local.pt_cfg = copy(optp_.pt_cfg)
    no_treat = len(optp_.other_cfg.max_by_treat)
    local.pt_cfg.cost_of_treat_restrict = np.zeros(no_treat)
    # These scores count how many training decisions a candidate tree reproduces. Use distinct
    # temporary columns so a policy score can itself also be a decision variable.
    local.var_cfg = copy(optp_.var_cfg)
    training = data_df.copy(deep=False)
    guide_names = []
    for treatment in range(no_treat):
        name = f'_tie_treatment_{treatment}'
        while name in training:
            name += '_'
        guide_names.append(name)
        training[name] = (allocation == treatment).astype(np.int8)
    local.var_cfg.polscore_name = guide_names
    local.pt_cfg.policy_tree = fit_policy_tree(local, training)
    if local.pt_cfg.policy_tree is None:
        return None, None
    predicted = pred_policy_allocation(local, training, with_regions=True)[0]
    counts = np.bincount(predicted, minlength=no_treat)
    if np.any(counts > optp_.other_cfg.max_by_treat):
        return None, None
    return local.pt_cfg.policy_tree, predicted


def fit_policy_tree(optp_: 'OptimalPolicy', data_df: DataFrame) -> list[list] | None:
    """Fit and combine the requested stages of a policy tree."""
    pt_cfg = optp_.pt_cfg
    tree_levels = 2 if pt_cfg.depth_tree_2 > 1 else 1
    data_df_list = [data_df]   # Put df in list for use of iterators
    level_2_dic = {'level_1_tree': None, 'level_2_tree_list': []}
    for tree_number in range(tree_levels):  # Iterate over levels
        for idx, data_tmp_df in enumerate(data_df_list):  # Iterate over leaves
            optp_local = get_adjusted_optp(optp_, tree_number)
            best_tree = None
            level_str = 'first' if tree_number == 0 else 'second'
            txt = f'\nCreating {level_str} level optimal policy tree'
            if tree_number == 1:
                txt += f'. Leaf of first tree: {idx+1}'
            if optp_.gen_cfg.with_output:
                mcf_ps.print_mcf(optp_.gen_cfg, txt, summary=False)
            if optp_.gen_cfg.method == 'policy_tree':
                best_tree, _, _ = opt_pt_eff.optimal_tree_eff_proc(
                    optp_local, data_tmp_df, seed=12345, zero_tol=optp_.int_cfg.zero_tol,
                    )
            else:
                best_tree, _, _ = optimal_tree_proc(optp_local, data_tmp_df, seed=12345)
            if best_tree is None:
                if tree_number == 0:
                    return None
                level_2_dic['level_2_tree_list'].append(None)
                continue

            if isinstance(best_tree, (int, np.integer)):
                best_tree = [[0, None, None, None, 1, None, None, None, [int(best_tree), None]]]
            if tree_number == 1:
                level_2_dic['level_2_tree_list'].append(best_tree)

        if tree_levels == 1:
            tree = best_tree
        elif tree_levels == 2:
            if tree_number == 0:
                level_2_dic['level_1_tree'] = best_tree
                # create new data_tmp_df_list from trainings data in leaf
                data_df_list, leaf_id_df_list = get_data_from_tree(optp_local, data_df, best_tree)
            elif tree_number == 1:
                # collect all trees and form new tree from the two tree levels
                tree = merge_tree_levels(leaf_id_df_list, level_2_dic)

    return renumber_tree(tree)


def policy_tree_prediction_only(optp_: 'OptimalPolicy',
                                data_df: DataFrame
                                ) -> tuple[DataFrame, str | None]:
    """Predict allocation with policy tree from potentially new data."""
    data_df = prepare_policy_tree_prediction(optp_, data_df)
    pt_alloc_np, _, _, pt_alloc_txt, _ = pred_policy_allocation(optp_, data_df)
    allocation_df = DataFrame(data=pt_alloc_np, columns=('Policy Tree',))

    return allocation_df, pt_alloc_txt


def prepare_policy_tree_prediction(optp_: 'OptimalPolicy',
                                   data_df: DataFrame, *,
                                   required_names: tuple[str, ...] | None = None,
                                   ) -> DataFrame:
    """Validate prediction features and lowercase names without changing the input."""
    x_type, x_values = optp_.var_x_type, optp_.var_x_values
    if required_names is not None:
        x_type = {name: x_type[name] for name in required_names}
    # Some consistency check of the data

    # Use lower-case column names without modifying the caller's dataframe.
    data_df = data_df.copy(deep=False)
    data_df.columns = [name.casefold() for name in data_df.columns]
    missing_vars = [name for name in x_type if name not in data_df.columns]

    if missing_vars:
        raise ValueError('Not all features used for training are included. '
                         f'\nMissing variables: {" ".join(missing_vars)}')
    try:
        x_pred_np = data_df[list(x_type)].to_numpy(dtype=float, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('All policy-tree prediction features must be numeric.') from exc

    if not np.all(np.isfinite(x_pred_np)):
        raise ValueError(
            'Policy-tree prediction features must contain only finite values.'
            )

    for name, var_type in x_type.items():
        if var_type != 'unord':
            continue

        values = data_df[name].unique()
        rounded_values = np.round(values)
        if np.sum(np.abs(values - rounded_values)) > optp_.int_cfg.sum_tol:
            raise TypeError('Categorical variables must be coded as integers.')
        unseen_values = np.setdiff1d(rounded_values, np.round(np.asarray(x_values[name])))
        if unseen_values.size:
            raise ValueError(f'The following values of {name} were not contained in the training '
                             f'data: {unseen_values.tolist()}'
                             )
    return data_df


def pred_policy_allocation(optp_: 'OptimalPolicy',
                           data_df: DataFrame, *,
                           with_regions: bool = False,
                           with_details: bool = True,
                           permutation: tuple[frozenset[str], NDArray[np.integer]] | None = None,
                           ) -> tuple[NDArray[Any], list, list, str | None, dict | None]:
    """Get predictions of optimal policy tree.

    With ``with_regions=True``, the final dictionary contains ``'region_df'`` and
    ``'regions'`` instead of the printed tree description. Region IDs identify
    terminal node sides and remain unchanged when predicting on a subset.
    ``with_details=False`` omits descriptions and per-leaf indices unless regions
    are requested. A permutation supplies split names and a common donor row for
    each observation. The results stay in the recipient rows' original order.

    Content of tree for each node:
    0: Node identifier (INT: 0-...)
    1: Parent knot
    2: Child node left
    3: Child node right
    4: Type of node (2: Active -> will be further splitted or made terminal
                    1: Terminal node, no further splits
                    0: previous node that lead already to further splits)
    5: String: Name of variable used for decision of next split
    6: x_type of variable (policy categorisation, maybe different from MCF)
    7: If x_type = 'unordered': Set of values that goes to left daughter
    7: If x_type = 0: Cut-off value (larger goes to right daughter)
    8: List of Treatment state for both daughters [left, right]

    """
    pt_cfg = optp_.pt_cfg
    gen_cfg = optp_.gen_cfg
    policy_tree = pt_cfg.policy_tree
    with_details = with_details or with_regions
    permuted_names, row_order = (frozenset(), None) if permutation is None else permutation

    if not policy_tree:
        raise RuntimeError('No fitted policy tree is available for prediction.')

    tree_by_id = {leaf[0]: leaf for leaf in policy_tree}
    if len(tree_by_id) != len(policy_tree):
        raise ValueError('Some leaf IDs are identical. Rerun programme.')

    root_nodes = [leaf for leaf in policy_tree if leaf[1] is None]
    if len(root_nodes) != 1:
        raise ValueError(f'Expected one root node, found {len(root_nodes)}.')

    terminal_leafs = [leaf for leaf in policy_tree if leaf[2] is None or leaf[3] is None]
    terminal_leafs_id = [leaf[0] for leaf in terminal_leafs]
    terminal_positions = {leaf[0]: idx for idx, leaf in enumerate(terminal_leafs)}

    split_types = {leaf[5]: leaf[6] for leaf in policy_tree if leaf[5] is not None}
    x_arrays = {name: data_df[name].to_numpy(copy=False) for name in split_types}
    for name, var_type in split_types.items():
        if var_type == 'unord':
            x_arrays[name] = np.round(x_arrays[name])

    total_obs = len(data_df)
    predicted_treatment = np.empty(total_obs, dtype=np.int64)
    predicted_region = np.empty(total_obs, dtype=np.int64) if with_regions else None
    region_rows = []
    assigned = np.zeros(total_obs, dtype=bool)

    splits_seq = [None] * len(terminal_leafs)
    obs = [None] * len(terminal_leafs)
    treat = [None] * len(terminal_leafs)
    indx_in_leaf = [None] * len(terminal_leafs)

    all_indices = np.arange(total_obs, dtype=np.intp)
    stack = [(root_nodes[0], all_indices, [])]

    while stack:
        leaf, indices, path = stack.pop()
        if leaf[5] is None:  # The fitted policy assigns one treatment to the entire sample.
            indices_by_side, paths_by_side, terminal_sides = (indices,), (path,), (0,)
        else:
            split_name = leaf[5]
            split_rows = indices
            if row_order is not None and split_name in permuted_names:
                split_rows = row_order[indices]
            values = x_arrays[split_name][split_rows]
            if leaf[6] == 'unord':
                goes_left = np.isin(values, tuple(leaf[7]))
            else:
                goes_left = values <= leaf[7]
            indices_by_side = (indices[goes_left], indices[~goes_left])
            if with_details:
                paths_by_side = tuple(path + [final_leaf_dict(leaf, branch)]
                                      for branch in ('left', 'right'))
            terminal_sides = [side for side in (0, 1) if leaf[side + 2] is None]

        if terminal_sides and with_details:
            position = terminal_positions[leaf[0]]
            splits_seq[position] = tuple(paths_by_side[side] for side in terminal_sides)
            obs[position] = tuple(len(indices_by_side[side]) for side in terminal_sides)
            treat[position] = tuple(leaf[8][side] for side in terminal_sides)
            indx_in_leaf[position] = tuple(
                DataFrame(data=indices_by_side[side], index=indices_by_side[side],
                          columns=('Sorter',))
                for side in terminal_sides
                )
        for side in terminal_sides:
            predicted_treatment[indices_by_side[side]] = leaf[8][side]
            assigned[indices_by_side[side]] = True
            if with_regions:
                region_id = 2 * int(leaf[0]) + side
                predicted_region[indices_by_side[side]] = region_id
                branch = 'root' if leaf[5] is None else ('left', 'right')[side]
                region_rows.append({'region_id': region_id,
                                    'node_id': int(leaf[0]),
                                    'side': branch,
                                    'treatment': int(leaf[8][side]),
                                    'rule': region_rule(paths_by_side[side]),
                                    'n_obs': len(indices_by_side[side]),
                                    })

        for side in (1, 0):
            child_id = leaf[side + 2]
            if child_id is not None:
                stack.append((tree_by_id[child_id], indices_by_side[side],
                              paths_by_side[side] if with_details else path))

    if not assigned.all():
        missing = np.flatnonzero(~assigned)
        raise RuntimeError('Policy-tree prediction left observations '
                           f'unassigned: {missing[:10].tolist()}'
                           )
    if with_regions:
        region_df = DataFrame({'region_id': predicted_region, 'treatment': predicted_treatment})
        regions = DataFrame(region_rows).sort_values('region_id').reset_index(drop=True)
        text = None
        tree_dic = {'region_df': region_df, 'regions': regions}
    elif with_details and gen_cfg.with_output:
        fairness_xvariable_correction = (
            optp_.fair_cfg.solvefair_used
            and optp_.fair_cfg.adjust_target in ('xvariables', 'scores_xvariables')
            )
        text, tree_dic = opt_pt_add.describe_tree(optp_, splits_seq, treat,
                                                  obs=obs, indx_in_leaf=indx_in_leaf,
                                                  fairness_corrected=fairness_xvariable_correction,
                                                  )
    else:
        text = tree_dic = None

    if not with_details:
        return predicted_treatment, [], [], None, None
    return predicted_treatment, indx_in_leaf, terminal_leafs_id, text, tree_dic


def region_rule(splits: list[dict[str, Any]]) -> str:
    """Describe a region path, rounding displayed thresholds to four significant digits."""
    conditions = []
    for split in splits:
        name = split['x_name']
        left = split['left or right'] == 'left'
        if split['x_type'] == 'unord':
            values = sorted(int(value) for value in split['cut-off or set'])
            comparison = 'in' if left else 'not in'
            conditions.append(f'{name} {comparison} {values}')
        else:
            comparison = '<=' if left else '>'
            cutoff = split['cut-off or set']
            conditions.append(f'{name} {comparison} {opt_pt_add.format_policy_tree_cutoff(cutoff)}')
    return ' and '.join(conditions) if conditions else 'All observations'


def two_leafs_info(tree: list[list, ...],
                   polscore_df: DataFrame,
                   x_df: DataFrame,
                   leaf: list,
                   polscore_is_index: bool = False,
                   ) -> tuple[tuple[list, ...], tuple[Any, ...], tuple[int, ...],
                              tuple[int, ...], tuple[Any, ...]]:
    """Compute the information contained in two adjacent leaves.

    Parameters
    ----------
    tree : List of lists.
    polscore_df : Dataframe. Policyscore or index.
    x_df : Dataframe. Policy variables.
    leaf : List. Terminal leaf under investigation.

    Raises
    ------
    Exception : If inconsistent leaf numbers.

    Returns
    -------
    leaf_splits : Tuple of List of dict. All splits that lead to left leaf.
    score : Tuple of Float. Final value of left leaf. (left, right)
    obs : Tuple of Int. Number of observations in leaf.

    """
    # Collect decision path of the two final leaves
    leaf_splits_pre = []
    parent_nr, current_nr = leaf[1], leaf[0]
    if len(tree) > 1:
        while parent_nr is not None:
            for leaf_i in tree:
                if leaf_i[0] == parent_nr:
                    if current_nr == leaf_i[2]:
                        left_right = 'left'
                    elif current_nr == leaf_i[3]:
                        left_right = 'right'
                    else:
                        raise RuntimeError('Leaf numbers are inconsistent.')
                    new_dic = final_leaf_dict(leaf_i, left_right)
                    leaf_splits_pre.append(new_dic.copy())
                    try:
                        parent_nr = leaf_i[1].copy()
                    except AttributeError:
                        parent_nr = leaf_i[1]
                    try:
                        current_nr = leaf_i[0].copy()
                    except AttributeError:
                        current_nr = leaf_i[0]
        leaf_splits_pre = list(reversed(leaf_splits_pre))  # Starting 1st split
        # compute policy score
        for split in leaf_splits_pre:
            polscore_df, x_df = subsample_leaf(polscore_df, x_df, split)
    final_dict_l = final_leaf_dict(leaf, 'left')
    final_dict_r = final_leaf_dict(leaf, 'right')
    polscore_df_l = subsample_leaf(polscore_df, x_df, final_dict_l)[0]
    polscore_df_r = subsample_leaf(polscore_df, x_df, final_dict_r)[0]
    obs = (polscore_df_l.shape[0], polscore_df_r.shape[0])
    if polscore_is_index:
        # Policy score contains index of observation
        score = (0, 0)
    else:
        polscore_df_l = polscore_df_l.iloc[:, leaf[8][0]]
        polscore_df_r = polscore_df_r.iloc[:, leaf[8][1]]
        score = (polscore_df_l.sum(axis=0), polscore_df_r.sum(axis=0))
    leaf_splits_r = deepcopy(leaf_splits_pre)
    leaf_splits_l = leaf_splits_pre   # one copy is enough
    leaf_splits_l.append(final_dict_l)
    leaf_splits_r.append(final_dict_r)
    leaf_splits = (leaf_splits_l, leaf_splits_r)
    polscore_df_lr = (polscore_df_l, polscore_df_r)
    # leaf[8] contains treatment information in final leaf

    terminal_sides = [side for side in (0, 1) if leaf[side + 2] is None]
    return (tuple(leaf_splits[side] for side in terminal_sides),
            tuple(score[side] for side in terminal_sides),
            tuple(obs[side] for side in terminal_sides),
            tuple(leaf[8][side] for side in terminal_sides),
            tuple(polscore_df_lr[side] for side in terminal_sides),
            )


def subsample_leaf(any_df: DataFrame,
                   x_df: DataFrame,
                   split: dict,
                   ) -> tuple[DataFrame, DataFrame]:
    """Reduces dataframes to data in leaf.

    Parameters
    ----------
    any_df : Dataframe. Policyscores, indices or any other of same length as x.
    x_df : Dataframe. Policy variables.
    split : dict. Split information.

    Returns
    -------
    polscore_df_red : Dataframe. Reduced.
    x_df_red : Dataframe. Reduced

    """
    if split['x_type'] == 'unord':
        condition = x_df[split['x_name']].round().isin(split['cut-off or set'])
        if split['left or right'] == 'right':
            condition = ~condition
    else:  # x not in set
        if split['left or right'] == 'left':
            condition = x_df[split['x_name']] <= split['cut-off or set']
        else:
            condition = x_df[split['x_name']] > split['cut-off or set']
    try:
        any_df_red = any_df[condition]
        x_df_red = x_df[condition]
    except RuntimeError as rte:
        raise RuntimeError('Most likely something went wrong with the indexing of the data. '
                           'It is likely that decision variables and scores have different indices.'
                           ) from rte
    return any_df_red, x_df_red


# Classical policy-tree search
def optimal_tree_proc(optp_: 'OptimalPolicy',
                      data_df: DataFrame,
                      seed: int = 12345,
                      ) -> TreeResult:
    """Build optimal policy tree."""
    gen_cfg, pt_cfg, int_cfg = optp_.gen_cfg, optp_.pt_cfg, optp_.int_cfg
    other_cfg = optp_.other_cfg
    if gen_cfg.with_output:
        print('\nBuilding optimal policy / decision tree')
    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, gen_cfg.with_output)

    (data_x, data_ps, data_ps_diff, name_x, type_x, values_x
     ) = opt_pt_add.prepare_data_for_tree_building(optp_, data_df, seed=seed)

    if gen_cfg.mp_parallel > 1.5:
        terminal, best_reward, stop = _terminal_candidate(
            data_ps, gen_cfg, other_cfg, pt_cfg, pt_cfg.depth, int_cfg.with_numba,
            )
        if stop or not type_x:
            return terminal
        ray_err_txt='Ray does not start up in policy tree estimation.'
        if int_cfg.mp_use_old_ray:
            if ray is None or ray_tree_search_multip_single is None:
                raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                                  'Install ray or use the new backend with '
                                  'mp_use_old_ray=False.'
                                  )
            if not ray.is_initialized():
                init_ray_with_fallback(gen_cfg.mp_parallel, gen_cfg, ray_err_txt=ray_err_txt)
            data_x_ref, data_ps_ref, data_ps_diff_ref = ray_put_all(data_x, data_ps, data_ps_diff)
            still_running = [ray_tree_search_multip_single.remote(
                data_ps_ref,
                data_ps_diff=data_ps_diff_ref, data_x=data_x_ref, name_x=name_x, type_x=type_x,
                values_x=values_x, gen_cfg=gen_cfg, pt_cfg=pt_cfg, other_cfg=other_cfg,
                treedepth=pt_cfg.depth, m_i=m_i, with_numba=int_cfg.with_numba, seed=int(m_i**3),
                zero_tol=int_cfg.zero_tol,
                )
                for m_i in range(len(type_x))
                ]
            task_positions = {task_ref: position for position, task_ref in enumerate(still_running)}
            idx = 0
            x_trees = [None] * len(type_x)
            pbar = tqdm(total=len(type_x), desc='Policy tree') if use_tqdm else None

            try:
                while still_running:
                    finished, still_running = ray.wait(still_running, num_returns=1)
                    finished_res = ray.get(finished)
                    for task_ref, ret_all_i in zip(finished, finished_res):
                        if pbar is not None:
                            pbar.update()
                        mcf_gp.progress_clean_memory(output=output_clean, current_idx=idx + 1,
                                                     total=len(type_x),
                                                     )
                        x_trees[task_positions[task_ref]] = ret_all_i
                        idx += 1
            finally:
                if pbar is not None:
                    pbar.close()

        else:
            maxworkers_local = gen_cfg.mp_parallel

            try:
                executor = make_forest_executor(int_cfg=int_cfg,
                                                maxworkers=maxworkers_local,
                                                ray_err_txt=ray_err_txt,
                                                )
            except RuntimeError as exc:
                if int_cfg.mp_backend == 'ray':
                    executor = SequentialExecutor()
                else:
                    raise RuntimeError('Failed to make executor in policy tree estimation.'
                                       ) from exc

            try:
                policy_tree_data_handle_final = executor.put_shared({'data_x': data_x,
                                                                     'data_ps': data_ps,
                                                                     'data_ps_diff': data_ps_diff,
                                                                     },
                                                                    name='policy_tree_data_final',
                                                                    )
                tasks = [TaskSpec(func=tree_search_multip_single_backend_policy_final,
                                  kwargs={'data': policy_tree_data_handle_final,
                                          'name_x': name_x,
                                          'type_x': type_x,
                                          'values_x': values_x,
                                          'gen_cfg': gen_cfg,
                                          'pt_cfg': pt_cfg,
                                          'other_cfg': other_cfg,
                                          'int_cfg': int_cfg,
                                          'm_i': m_i,
                                          },
                                  name=f'policy_tree_final_{m_i}',
                                  )
                         for m_i in range(len(type_x))
                         ]
                batch_size = batch_size_fct(no_batches=int_cfg.mp_batches,
                                            no_workers=gen_cfg.mp_parallel,
                                            no_tasks=len(tasks),
                                            )
                idx = 0
                x_trees = [None for _ in range(len(type_x))]


                task_iter = batched_tasks(tasks, batch_size=batch_size)
                if use_tqdm:
                    task_iter = tqdm(task_iter,
                                     total=ceil(len(tasks) / batch_size),
                                     desc='Policy tree batches',
                                     )
                for task_batch in task_iter:
                    batch_results = executor.map(task_batch)

                    for ret_all_i in batch_results:
                        mcf_gp.progress_clean_memory(output=output_clean,
                                                     current_idx=idx + 1,
                                                     total=len(type_x),
                                                     )
                        x_trees[idx] = ret_all_i
                        idx += 1

            finally:
                executor.shutdown()


        optimal_tree, optimal_reward, obs_total = terminal
        prefer_tied_split = pt_cfg.depth_tree_2 > 1
        for candidate_tree, candidate_reward, candidate_counts in x_trees:
            if candidate_tree is None:
                continue
            if candidate_reward > best_reward or (prefer_tied_split
                                                   and candidate_reward == best_reward):
                optimal_tree, optimal_reward, obs_total = (
                    candidate_tree, candidate_reward, candidate_counts,
                    )
                best_reward = candidate_reward
                prefer_tied_split = False
    else:
        optimal_tree, optimal_reward, obs_total = tree_search(data_ps,
                                                              data_ps_diff=data_ps_diff,
                                                              data_x=data_x, name_x=name_x,
                                                              type_x=type_x, values_x=values_x,
                                                              pt_cfg=pt_cfg, gen_cfg=gen_cfg,
                                                              other_cfg=other_cfg,
                                                              treedepth=pt_cfg.depth,
                                                              with_numba=int_cfg.with_numba,
                                                              seed=seed, zero_tol=int_cfg.zero_tol,
                                                              )
    return optimal_tree, optimal_reward, obs_total


def tree_search_multip_single_backend_policy_final(*, data: dict[str, Any],
                                                   name_x: Any,
                                                   type_x: Any,
                                                   values_x: Any,
                                                   gen_cfg: Any,
                                                   pt_cfg: Any,
                                                   other_cfg: Any,
                                                   int_cfg: Any,
                                                   m_i: int,
                                                   ) -> Any:
    """Backend-agnostic wrapper for one policy-tree search task."""
    return tree_search_multip_single(
        data['data_ps'],
        data_ps_diff=data['data_ps_diff'],
        data_x=data['data_x'],
        name_x=name_x,
        type_x=type_x,
        values_x=values_x,
        gen_cfg=gen_cfg,
        pt_cfg=pt_cfg,
        other_cfg=other_cfg,
        treedepth=pt_cfg.depth,
        m_i=m_i,
        with_numba=int_cfg.with_numba,
        seed=int(m_i ** 3),
        zero_tol=int_cfg.zero_tol,
    )


def _terminal_candidate(data_ps: NDArray[Any],
                        gen_cfg: 'GenCfg',
                        other_cfg: 'OtherCfg',
                        pt_cfg: 'PtCfg',
                        treedepth: int,
                        with_numba: bool,
                        ) -> tuple[TreeResult, float, bool]:
    """Return the leaf, its comparison reward and whether splitting can stop."""
    if len(data_ps) < pt_cfg.min_leaf_size:
        return (None, -inf, None), -inf, True

    terminal = opt_pt_add.evaluate_leaf(data_ps, gen_cfg, other_cfg, pt_cfg,
                                        with_numba=with_numba)
    treat, reward, _ = terminal
    restricted = other_cfg.restricted and pt_cfg.enforce_restriction
    comparison_reward = reward
    if restricted and len(data_ps) > other_cfg.max_by_treat[treat]:
        # A daughter can return the existing fallback for its parent's joint penalty.
        # A terminal root has no parent to enforce the capacity.
        comparison_reward = -inf
        if treedepth == pt_cfg.depth:
            terminal = (None, -inf, None)
    stop = treedepth == 1 or len(data_ps) < 2 * pt_cfg.min_leaf_size
    if stop or restricted:
        return terminal, comparison_reward, stop
    same_treatment = opt_pt_add.only_1st_tree_fct3(data_ps, pt_cfg.cost_of_treat_restrict)
    return terminal, reward, same_treatment


def tree_search(data_ps: NDArray[Any], *,
                data_ps_diff: NDArray[Any],
                data_x: NDArray[Any],
                name_x: list[str],
                type_x: list[str],
                values_x: list[Any],
                pt_cfg: 'PtCfg',
                gen_cfg: 'GenCfg',
                other_cfg: 'OtherCfg',
                treedepth: int,
                with_numba: bool = True,
                seed: int = 12345,
                zero_tol: float = 1e-10,
                root_feature: int | None = None,
                ) -> TreeResult:
    """Choose a terminal treatment or a split within the remaining depth."""
    if root_feature is None:
        best, best_reward, stop = _terminal_candidate(data_ps, gen_cfg, other_cfg, pt_cfg,
                                                      treedepth, with_numba)
        if stop:
            return best
        features = range(len(type_x))
    else:
        # The parallel driver evaluates the unsplit root once for all workers.
        if treedepth <= 1 or len(data_ps) < 2 * pt_cfg.min_leaf_size:
            return None, -inf, None
        best, best_reward = (None, -inf, None), -inf
        features = (root_feature,)

    # A tied split in the first stage can enable an improving split in the second stage.
    prefer_tied_split = root_feature is None and pt_cfg.depth_tree_2 > 1
    min_leaf_size = pt_cfg.min_leaf_size
    for m_i in features:
        if gen_cfg.with_output and treedepth == pt_cfg.depth and root_feature is None:
            txt = f'{name_x[m_i]:20s}  {m_i / len(type_x) * 100:4.1f}% of variables completed'
            mcf_ps.print_mcf(gen_cfg, txt, summary=False)
        match type_x[m_i]:
            case 'cont':
                values_x_to_check = opt_pt_add.get_values_cont_x(
                    data_x[:, m_i], pt_cfg.no_of_evalupoints, with_numba=with_numba,
                    )
            case 'unord' if treedepth < pt_cfg.depth:
                values_x_to_check = opt_pt_add.combinations_categorical(
                    data_x[:, m_i], data_ps_diff, pt_cfg.no_of_evalupoints, with_numba,
                    seed=seed, zero_tol=zero_tol,
                    )
            case _:
                values_x_to_check = values_x[m_i]

        for val_x in values_x_to_check:
            if type_x[m_i] == 'unord':
                left = np.isin(data_x[:, m_i], val_x)
            else:
                left = data_x[:, m_i] <= val_x
            obs_left = np.count_nonzero(left)
            if not min_leaf_size <= obs_left <= len(left) - min_leaf_size:
                continue

            right = ~left
            tree_l, reward_l, counts_l = tree_search(
                data_ps[left], data_ps_diff=data_ps_diff[left], data_x=data_x[left],
                name_x=name_x, type_x=type_x, values_x=values_x, pt_cfg=pt_cfg, gen_cfg=gen_cfg,
                other_cfg=other_cfg, treedepth=treedepth - 1, with_numba=with_numba,
                seed=seed + 1, zero_tol=zero_tol,
                )
            tree_r, reward_r, counts_r = tree_search(
                data_ps[right], data_ps_diff=data_ps_diff[right], data_x=data_x[right],
                name_x=name_x, type_x=type_x, values_x=values_x, pt_cfg=pt_cfg, gen_cfg=gen_cfg,
                other_cfg=other_cfg, treedepth=treedepth - 1, with_numba=with_numba,
                seed=seed + 1, zero_tol=zero_tol,
                )
            if other_cfg.restricted and pt_cfg.enforce_restriction:
                reward_l, reward_r = opt_pt_add.adjust_reward(
                    no_by_treat_l=counts_l, no_by_treat_r=counts_r, reward_l=reward_l,
                    reward_r=reward_r, with_numba=with_numba, max_by_treat=other_cfg.max_by_treat,
                    )
            split_reward = reward_l + reward_r
            if split_reward > best_reward or (prefer_tied_split and split_reward == best_reward):
                tree = opt_pt_add.merge_trees(tree_l=tree_l, tree_r=tree_r, name_x_m=name_x[m_i],
                                              type_x_m=type_x[m_i], val_x=val_x)
                best, best_reward = (tree, split_reward, counts_l + counts_r), split_reward
                prefer_tied_split = False
    return best


# No longer used, more efficient code available (no annotations)
# @ray.remote
def _ray_tree_search_multip_single(data_ps, *,
                                   data_ps_diff, data_x,
                                   name_x, type_x, values_x,
                                   gen_cfg, pt_cfg, other_cfg,
                                   treedepth, m_i,
                                   with_numba=True, seed=123456,
                                   zero_tol: float = 1e-10,
                                   ):
    """Prepare function for Ray."""
    return tree_search_multip_single(data_ps,
                                     data_ps_diff=data_ps_diff, data_x=data_x, name_x=name_x,
                                     type_x=type_x, values_x=values_x, gen_cfg=gen_cfg,
                                     pt_cfg=pt_cfg, other_cfg=other_cfg, treedepth=treedepth,
                                     m_i=m_i, with_numba=with_numba, seed=seed, zero_tol=zero_tol,
                                     )

ray_tree_search_multip_single = (ray.remote(_ray_tree_search_multip_single) if ray is not None
                                 else None
                                 )


def tree_search_multip_single(data_ps: NDArray[Any], *,
                              data_ps_diff: NDArray[Any],
                              data_x: NDArray[Any],
                              name_x: list[str],
                              type_x: list[str],
                              values_x: list[Any],
                              gen_cfg: 'GenCfg',
                              pt_cfg: 'PtCfg',
                              other_cfg: 'OtherCfg',
                              treedepth: int,
                              m_i: int,
                              with_numba: bool = True,
                              seed: int = 12345,
                              zero_tol: float = 1e-10,
                              ) -> TreeResult:
    """Search one root feature using the same daughter search as serial fitting."""
    return tree_search(data_ps, data_ps_diff=data_ps_diff, data_x=data_x, name_x=name_x,
                       type_x=type_x, values_x=values_x, pt_cfg=pt_cfg, gen_cfg=gen_cfg,
                       other_cfg=other_cfg, treedepth=treedepth, root_feature=m_i,
                       with_numba=with_numba, seed=seed, zero_tol=zero_tol)


def final_leaf_dict(leaf: list, left_right: str) -> dict:
    """Generate a dictionary used in evaluating the policy tree.

    Parameters
    ----------
    leaf : List.
    left_right : string.

    Returns
    -------
    return_dic :dict.

    """
    if leaf[5] is None or leaf[6] is None or leaf[7] is None or (
            left_right is None):
        print(leaf)
        raise ValueError('No valid entries in final leaf.')
    return_dic = {'x_name': leaf[5], 'x_type': leaf[6],
                  'cut-off or set': leaf[7], 'left or right': left_right
                  }
    return return_dic


def get_adjusted_optp(optp_: 'OptimalPolicy',
                      tree_number: int,
                      ) -> 'OptimalPolicy':
    """Copy and adjust instance of policy tree."""
    optp_local = deepcopy(optp_)
    match tree_number:
        case 0:
            optp_local.pt_cfg.depth = optp_.pt_cfg.depth_tree_1
        case 1:
            optp_local.pt_cfg.depth = optp_.pt_cfg.depth_tree_2
            optp_local.pt_cfg.depth_tree_2 = 1  # No further stage follows this search.
        case _:
            raise NotImplementedError('Not yet (?) implemented for more than 2 '
                                      'levels of optimal trees.'
                                      )
    return optp_local


def get_data_from_tree(optp_local: 'OptimalPolicy',
                       data_df: DataFrame,
                       tree: list[list]
                       ) -> tuple[list[DataFrame], list[tuple[int, int]]]:
    """Get the data and the attachment point for each terminal region."""
    leaf_data_df_list, leaf_id_list = [], []
    optp_local.pt_cfg.policy_tree = tree
    optp_local.gen_cfg.with_output = False
    _, idx_in_leaf, leaf_id, _, _ = pred_policy_allocation(optp_local, data_df)
    by_id = {node[0]: node for node in tree}
    for indices, node_id in zip(idx_in_leaf, leaf_id, strict=True):
        node = by_id[node_id]
        sides = (0,) if node[5] is None else [side for side in (0, 1) if node[2 + side] is None]
        for side, positions in zip(sides, indices, strict=True):
            leaf_id_list.append((node_id, side))
            leaf_data_df_list.append(data_df.iloc[positions['Sorter'].to_numpy()])

    return leaf_data_df_list, leaf_id_list


def renumber_tree(tree: list[list], first_id: int = 0) -> list[list]:
    """Assign consecutive IDs while preserving all tree connections."""
    old_ids = [node[0] for node in tree]
    if len(set(old_ids)) != len(old_ids):
        raise ValueError('Policy tree contains duplicate node IDs before renumbering.')

    id_map = {old_id: first_id + idx for idx, old_id in enumerate(old_ids)}
    for node in tree:
        node[0] = id_map[node[0]]
        for position in (1, 2, 3):
            if node[position] is not None:
                node[position] = id_map[node[position]]

    return tree


def merge_tree_levels(leaf_id_list: list[tuple[int, int]],
                      level_2_dic: dict,
                      ) -> list[list]:
    """Attach each second-stage tree to its exact first-stage terminal region."""
    tree = deepcopy(level_2_dic['level_1_tree'])
    subtrees = level_2_dic['level_2_tree_list']
    if tree[0][5] is None:
        return tree if subtrees[0] is None else deepcopy(subtrees[0])

    by_id = {node[0]: node for node in tree}
    next_id = max(by_id) + 1
    for (node_id, side), subtree in zip(leaf_id_list, subtrees, strict=True):
        if subtree is None:
            continue
        parent = by_id[node_id]
        if subtree[0][5] is None:
            parent[8][side] = subtree[0][8][0]
            continue
        subtree = renumber_tree(deepcopy(subtree), next_id)
        next_id += len(subtree)
        subtree[0][1] = node_id
        parent[side + 2], parent[4], parent[8][side] = subtree[0][0], 0, None
        tree.extend(subtree)
    return tree
