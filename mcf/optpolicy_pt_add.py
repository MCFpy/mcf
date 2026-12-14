"""
Provide functions for Black-Box allocations.

Created on Thu Aug  3 15:23:17 2023
# -*- coding: utf-8 -*-
@author: MLechner
"""
from collections.abc import Iterable, Sequence
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, count
from numbers import Real
from typing import Any, TYPE_CHECKING

from numba import njit, prange
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from mcf import mcf_print_stats as mcf_ps
if TYPE_CHECKING:
    from mcf.optpolicy_main import OptimalPolicy
    from mcf.optpolicy_init import GenCfg, VarCfg, FairCfg, OtherCfg, PtCfg


def merge_trees(*, tree_l: int | list[list], tree_r: int | list[list],
                name_x_m: str, type_x_m: str, val_x: Real | set[Real],
                _id_gen=count(1),
                ) -> list[list]:
    """Join the two search results. A terminal daughter stores its assigned treatment."""
    parent = [next(_id_gen), None, None, None, 1, name_x_m, type_x_m, val_x, [None, None]]
    tree = [parent]
    for side, daughter in enumerate((tree_l, tree_r)):
        if isinstance(daughter, list):
            child = daughter[0].copy()
            child[1] = parent[0]
            parent[2 + side] = child[0]
            parent[4] = 0
            tree.append(child)
            tree.extend(daughter[1:])
        else:
            parent[8][side] = int(daughter)
    return tree


def format_policy_tree_cutoff(value: float) -> str:
    """Display four significant digits in decimal notation, retaining leading zeros."""
    value = float(value)
    if value == 0:
        return '0'
    return np.format_float_positional(value, precision=4, unique=False, fractional=False,
                                     trim='-')


def describe_tree(optp_: 'OptimalPolicy',
                  splits_seq: list,
                  treat: list, *,
                  obs: list | None = None,
                  score_val: list | None = None,
                  indx_in_leaf: list | None = None,
                  fairness_corrected: bool = False,
                  ) -> tuple[str, dict]:
    """Describe leaves of policy tree."""
    gen_cfg, other_cfg = optp_.gen_cfg, optp_.other_cfg
    txt = '\n' + '-' * 100 + '\nDetails of the estimated policy tree '
    txt += '\n' + '- ' * 50
    actual_depth = max((len(path) for splits in splits_seq for path in splits), default=0)
    txt += (f'\nRequested depth of 1st tree: {optp_.pt_cfg.depth_tree_1_adj}, '
            f'requested depth of 2nd-stage trees: {optp_.pt_cfg.depth_tree_2_adj}, '
            f'requested total depth: {optp_.pt_cfg.total_depth_adj}'
            f'\nActual maximum depth of fitted tree: {actual_depth}'
            )
    txt += '\n' + '- ' * 50
    tree_dic = {}
    if fairness_corrected and optp_.fair_cfg.fair_strata is None:
        txt += ('\nFairness stratum statistics are unavailable for these data. '
                'Tree conditions are shown for the adjusted decision variables.\n'
                )
        fairness_corrected = False
    if fairness_corrected:
        fair_cfg, var_cfg = optp_.fair_cfg, optp_.var_cfg
        # For all leaves: describe
        strata_txt, _ = describe_protected_material_strata(fair_cfg, var_cfg)

        txt += strata_txt
    txt += '\n\nAnalysing the single leaves of the policy tree\n' + '- ' * 50
    for i, splits in enumerate(splits_seq):
        for j in range(len(treat[i])):
            # This is a final leaf
            leaf_key = 'Leaf' + str(i) + str(j)
            tree_dic[leaf_key] = {'splits': deepcopy(splits[j]), 'treatment': int(treat[i][j])}
            txt += f'\nLeaf {i:d}{j:d}:  '
            if not splits[j]:
                txt += 'All observations'
            if fairness_corrected:
                variables_leaf_name = []

            for splits_dic in splits[j]:  # Iterate over leaf information
                tree_dic[leaf_key]['splitvariable'] = splits_dic['x_name']
                if fairness_corrected:
                    variables_leaf_name.append(splits_dic['x_name'])

                tree_dic[leaf_key]['splitvariable_type'] = splits_dic['x_type']
                txt += f'{splits_dic["x_name"]:4s}'
                if splits_dic['x_type'] == 'unord':
                    if splits_dic['left or right'] == 'left':
                        txt += ' In:     '
                        tree_dic[leaf_key]['split_type'] = 'values are in set'
                    else:
                        txt += ' Not in: '
                        tree_dic[leaf_key]['split_type'] = (
                            'values are not in set')
                    values_to_print = np.sort(splits_dic['cut-off or set'])
                    tree_dic[leaf_key]['cut-off or set'] = values_to_print
                    for s_i in values_to_print:
                        if isinstance(s_i, int) or ((s_i - np.round(s_i)) < 0.00001):
                            txt += f'{int(np.round(s_i)):2d} '
                        else:
                            txt += f'{s_i:3.1f} '
                else:
                    if splits_dic['left or right'] == 'left':
                        txt += ' <='
                        tree_dic[leaf_key]['split_type'] = 'values are <= than'
                    else:
                        txt += ' > '
                        tree_dic[leaf_key]['split_type'] = 'values are > than'
                    cutoff_text = format_policy_tree_cutoff(splits_dic['cut-off or set'])
                    txt += f'{cutoff_text:>8} '
                    tree_dic[leaf_key]['cut-off or set'] = splits_dic['cut-off or set']
            txt += f'\nAlloc Treatment: {treat[i][j]:3d} '
            if obs is not None:
                txt += f'  Obs: {obs[i][j]:6d}  '
            if score_val is not None:
                txt += f'Avg.score: {score_val[i][j] / obs[i][j]:7.3f} '
                tmp = score_val[i][j] / obs[i][j] - other_cfg.costs_of_treat[treat[i][j]]
                txt += f'Avg.score-costs: {tmp:7.3f} '

            if fairness_corrected and variables_leaf_name:
                # Indices of obs in leaf
                variables_leaf_name = list(set(variables_leaf_name))
                idx = indx_in_leaf[i][j].to_numpy().reshape(-1)
                strata_indices_leaf_np = fair_cfg.fair_strata.to_numpy()[idx]

                variables_leaf_org_name = [
                    fair_cfg.decision_vars_fair_org_name[var]
                    for var in variables_leaf_name]

                x_data_leaf_np = fair_cfg.decision_vars_org_df[
                    variables_leaf_org_name].iloc[idx].to_numpy()

                txt_strata, _ = strata_specific_stats(
                    variables_leaf_org_name,
                    fair_cfg.x_ord_org_name,
                    strata_indices_leaf_np,
                    x_data_leaf_np,
                    var_width=20, return_strata_indices=False
                    )
                txt += txt_strata
            txt += '\n' + '- ' * 50
    txt += ('\nNote: For ordered variables, conditions use the fitted split thresholds.'
            '\nValues equal to a threshold follow the <= branch; larger values follow the > branch.'
            '\nThresholds are displayed with four significant digits and leading zeros.'
            '\nUse the fitted tree for allocation when full numerical precision is required.'
            ) + '\n' + '-' * 100
    mcf_ps.print_mcf(gen_cfg, txt, summary=True)

    return txt, tree_dic


def describe_protected_material_strata(fair_cfg: 'FairCfg',
                                       var_cfg: 'VarCfg',
                                       ) -> tuple[str, list[NDArray[Any]]]:
    """Describe the strata generated by the protected and mat.rel. variables."""
    # Get the necessary data from the fairness directory
    mat_rel_name = [var for var in fair_cfg.protected_matrel.columns
                    if var in var_cfg.material_ord_name
                    or var in var_cfg.protected_ord_name
                    or var in var_cfg.prot_mat_no_dummy_name
                    ]
    strata_indices_np = fair_cfg.fair_strata.to_numpy()
    mat_rel_np = fair_cfg.protected_matrel[mat_rel_name].to_numpy()
    if len(strata_indices_np) != len(mat_rel_np):
        raise ValueError('Array with indices of stratification variables '
                         'and array with protected variables have different '
                         f'length ({len(strata_indices_np)} vs '
                         f'{len(mat_rel_np)}. Probably, them come from '
                         'different datasets and are not compatible.'
                         )

    mat_rel_ord_name = [var for var in mat_rel_name
                        if var in var_cfg.material_ord_name or var in var_cfg.protected_ord_name
                        ]

    # Some descriptive stats(min-max, values) by stratum
    strata_no = np.unique(strata_indices_np)

    txt = '\n' + '- ' * 50
    txt = (f'\nInformation on the {len(strata_no)} strata build '
           'by the quantilization (based on the protected and materially '
           'relevant variables, if specified).'
           )
    var_width = 20

    txt_strata, strata_indices = strata_specific_stats(
        mat_rel_name,
        mat_rel_ord_name,
        strata_indices_np,
        mat_rel_np,
        var_width=var_width, return_strata_indices=True
        )
    txt += txt_strata + '\n' + '- ' * 50
    txt += f'\nGrouping setting for protected variables: {fair_cfg.protected_disc_method}.'
    if var_cfg.material_ord_name or var_cfg.material_unord_name:
        txt += ('\nGrouping setting for materially relevant variables: '
                f'{fair_cfg.material_disc_method}.'
                )
    txt += ('\nExact cells replace the configured grouping when the relevant features have '
            'sufficiently few values in this adjustment sample.'
            )
    txt += '\n' + '- ' * 50

    return txt, strata_indices


def strata_specific_stats(var_name: list[str],
                          var_ord_name: list[str],
                          strata_indices_np: NDArray[Any],
                          var_np: NDArray[Any], *,
                          var_width: int = 20,
                          return_strata_indices: bool = True,
                          ) -> tuple[str, list[NDArray[Any]]]:
    """Describe specific variables by stratum."""
    strata_no = np.unique(strata_indices_np)
    all_indices = np.arange(len(strata_indices_np))
    strata_indices = [] if return_strata_indices else None

    var_name_padded = [s.rjust(var_width) for s in var_name]
    txt = '\n\nVariable' + ' '.join(var_name_padded)
    subheader = []
    for name in var_name:
        sub_name = ('Min'.rjust(int(var_width/2)) + 'Max'.rjust(int(var_width/2))
                    if name in var_ord_name else 'Values'.center(var_width)
                    )
        subheader.append(sub_name)
    txt += '\nStratum obs ' + ' '.join(subheader)
    for stratum in strata_no:
        stratum = int(stratum)
        idx = all_indices[(strata_indices_np == stratum).reshape(-1)]
        if return_strata_indices:
            strata_indices.append(idx)
        var_stratum = var_np[idx]
        txt += f'\n{stratum:<5d} {len(var_stratum):>5d}'
        for jdx, name in enumerate(var_name):
            if name in var_ord_name:
                min_ = np.min(var_stratum[:, jdx])
                max_ = np.max(var_stratum[:, jdx])
                if isinteger(min_):
                    txt += f' {round(min_):>10d}'
                else:
                    txt += f' {min_:>10.3f}'
                if isinteger(max_):
                    txt += f' {round(max_):>9d}'
                else:
                    txt += f' {max_:>9.3f}'
            else:
                unique_val = np.unique(var_stratum[:, jdx])
                if isinteger(unique_val):
                    uni_str = [f'{round(s):>5d}' for s in unique_val]
                else:
                    uni_str = [f'{s:>5.2f}' for s in unique_val]
                txt += f'|{(" ".join(uni_str)).center(var_width)}'

    return txt, strata_indices


def isinteger(floating: NDArray[Any]) -> bool:
    """Decide if float is close enough to integer."""
    return np.all(np.abs(floating - np.round(floating)) < 1e-8)


def allocate_tied_rows(rows: NDArray[Any], counts: NDArray[Any],
                       decision_data: DataFrame,
                       ) -> NDArray[Any]:
    """Split tied demand across treatments, keeping identical decisions together where possible."""
    active = np.flatnonzero(counts)
    assignment = np.repeat(active, counts[active])
    if len(active) <= 1 or not len(decision_data.columns):
        return assignment
    keys = tuple(decision_data[name].to_numpy()[rows] for name in reversed(decision_data.columns))
    order = np.lexsort(keys)
    boundaries = np.zeros(len(rows) - 1, dtype=bool)
    for key in keys:
        ordered = key[order]
        boundaries |= ordered[1:] != ordered[:-1]
    starts = np.r_[0, np.flatnonzero(boundaries) + 1, len(rows)]
    sizes = np.diff(starts)
    # Give indivisible groups to the smallest bin that fits, largest groups first. If a whole
    # group cannot fit, revert to allocating tied rows in decision-variable order.
    if sizes.max() > 1:
        remaining = counts.copy()
        groups = np.empty(len(sizes), dtype=np.intp)
        for group in np.argsort(-sizes, kind='stable'):
            possible = np.flatnonzero(remaining >= sizes[group])
            if not len(possible):
                break
            treat = possible[np.argmin(remaining[possible])]
            groups[group] = treat
            remaining[treat] -= sizes[group]
        else:
            assignment = np.repeat(groups, sizes)
    result = np.empty_like(assignment)
    result[order] = assignment
    return result


def clearing_prices(scores: NDArray[Any], capacities: NDArray[Any],
                    decision_data: DataFrame, trial: NDArray[Any] | None = None,
                    ) -> tuple[NDArray[Any], NDArray[Any]]:
    """Clear positive-capacity treatments and price out excluded arms."""
    active = np.flatnonzero(capacities > 0)
    if len(active) < scores.shape[1]:
        if len(active) == 1:
            costs, allocation = np.zeros(1), np.zeros(len(scores), dtype=np.intp)
        else:
            start = None if trial is None else trial[active]
            costs, allocation = clearing_prices(scores[:, active], capacities[active],
                                                decision_data, start)
        prices = np.zeros(scores.shape[1])
        prices[active] = costs
        outside = np.flatnonzero(capacities == 0)
        best = (scores[:, active] - costs).max(axis=1)
        prices[outside] = np.maximum(0, (scores[:, outside] - best[:, None]).max(axis=0))
        return prices, active[allocation]
    if trial is not None and len(active) > 2:
        # At a marginal price, demand depends only on the set of best arms per row. The
        # feasibility check remains small even when inferior arms have many distinct scores.
        adjusted = scores - trial
        best = adjusted.max(axis=1, keepdims=True)
        tolerance = 8 * np.finfo(float).eps * (np.abs(scores) + trial + np.abs(best))
        eligible = best - adjusted <= tolerance
        eligible_groups, groups, sizes = np.unique(eligible, axis=0, return_inverse=True,
                                                    return_counts=True)
        supply_rows, arms = np.nonzero(eligible_groups)
        variables = np.arange(len(arms))
        ones = np.ones(len(arms))
        supply = coo_matrix((ones, (supply_rows, variables)), shape=(len(sizes), len(arms)))
        capacity = coo_matrix((ones, (arms, variables)), shape=(len(active), len(arms)))
        # Maximise the use of priced arms among all feasible assignments on these edges.
        objective = np.where(trial[arms] > 0, -1.0, 0.0)
        solution = linprog(objective, A_eq=supply, b_eq=sizes, A_ub=capacity,
                           b_ub=capacities, method='highs-ds')
        if solution.success:
            counts = np.zeros(eligible_groups.shape, dtype=np.int64)
            counts[supply_rows, arms] = np.rint(solution.x).astype(np.int64)
            used = counts.sum(axis=0)
            if (np.all(counts.sum(axis=1) == sizes) and np.all(used <= capacities)
                    and np.all(used[trial > 0] == capacities[trial > 0])):
                return trial, labels_from_counts(groups, counts, decision_data)
    return clearing_positive_prices(scores, capacities, decision_data)


def labels_from_counts(groups: NDArray[Any], counts: NDArray[Any],
                       decision_data: DataFrame,
                       ) -> NDArray[Any]:
    """Allocate the required treatment counts within each group of tied preferences."""
    order = np.argsort(groups, kind='stable')
    starts = np.r_[0, counts.sum(axis=1).cumsum()]
    allocation = np.empty(len(groups), dtype=np.intp)
    for group, assigned in enumerate(counts):
        rows = order[starts[group]:starts[group + 1]]
        allocation[rows] = allocate_tied_rows(rows, assigned, decision_data)
    return allocation


def clearing_positive_prices(scores: NDArray[Any], capacities: NDArray[Any],
                             decision_data: DataFrame,
                             ) -> tuple[NDArray[Any], NDArray[Any]]:
    """Find treatment prices and a capacity-feasible allocation at marginal score ties."""
    if scores.shape[1] == 2:
        # Only the score difference matters. Fill strict preferences first, then split the
        # observations at the clearing margin using the available treatment capacities.
        margin = scores[:, 1] - scores[:, 0]
        preferred = (margin > 0).astype(np.intp)
        demand = np.bincount(preferred, minlength=2)
        crowded = int(np.argmax(demand - capacities))
        limit = capacities[crowded]
        margin = margin if crowded == 1 else -margin
        rank = len(margin) - max(1, limit)
        cutoff = max(0.0, np.partition(margin, rank)[rank])
        prices = np.zeros(2)
        prices[crowded] = cutoff
        allocation = np.where(margin > cutoff, crowded, 1 - crowded)
        rows = np.flatnonzero(margin == cutoff)
        tied_counts = np.zeros(2, dtype=np.int64)
        tied_counts[crowded] = min(len(rows), limit - np.count_nonzero(margin > cutoff))
        tied_counts[1 - crowded] = len(rows) - tied_counts[crowded]
        allocation[rows] = allocate_tied_rows(rows, tied_counts, decision_data)
        return prices, allocation

    # A row-specific constant does not affect treatment choices. Identical score differences
    # form one supply group, regardless of how many observations have that profile.
    margins = scores - scores.max(axis=1, keepdims=True)
    profiles, groups, sizes = np.unique(margins, axis=0, return_inverse=True, return_counts=True)
    no_groups, no_treat = profiles.shape
    # Each assignment variable belongs to one group supply and one treatment capacity.
    columns = np.arange(profiles.size)
    ones = np.ones(profiles.size)
    supply = coo_matrix((ones, (columns // no_treat, columns)), shape=(no_groups, len(columns)))
    capacity = coo_matrix((ones, (columns % no_treat, columns)), shape=(no_treat, len(columns)))
    scale = -profiles.min() or 1.0
    solution = linprog(-profiles.ravel() / scale, A_eq=supply, b_eq=sizes,
                       A_ub=capacity, b_ub=capacities, method='highs-ds')
    if not solution.success:
        raise RuntimeError(f'Treatment-cost calibration failed: {solution.message}')
    # The transportation constraints with integer supplies and capacities have integral vertices.
    counts = np.rint(solution.x.reshape(profiles.shape)).astype(np.int64)
    if np.any(counts.sum(axis=1) != sizes) or np.any(counts.sum(axis=0) > capacities):
        raise RuntimeError('Treatment-cost calibration failed to recover integer allocations.')
    prices = -solution.ineqlin.marginals * scale
    # Other treatments can have different (inferior) scores in profiles that tie on exactly
    # the same best treatments. Pool those profiles before assigning the clearing labels.
    adjusted = profiles - prices
    best = adjusted.max(axis=1, keepdims=True)
    tolerance = 8 * np.finfo(float).eps * (np.abs(profiles) + prices + np.abs(best))
    tied = best - adjusted <= tolerance
    _, tie_group = np.unique(tied, axis=0, return_inverse=True)
    tied_counts = np.zeros((tie_group.max() + 1, no_treat), dtype=np.int64)
    np.add.at(tied_counts, tie_group, counts)
    return prices, labels_from_counts(tie_group[groups], tied_counts, decision_data)


def automatic_cost(optp_: 'OptimalPolicy', data_df: DataFrame, *,
                   return_allocation: bool = False,
                   ) -> list[float] | tuple[list[float], NDArray[Any] | None]:
    """Calibrate costs and optionally return a clearing allocation for tied score margins."""
    gen_cfg, var_cfg = optp_.gen_cfg, optp_.var_cfg
    other_cfg = optp_.other_cfg

    if gen_cfg.with_output:
        print('\nSearching cost values that fulfill constraints')
    data_ps = data_df[var_cfg.polscore_name].to_numpy()
    obs = data_ps.shape[0]

    max_by_treat = np.asarray(other_cfg.max_by_treat, dtype=np.int64)
    base_costs = np.asarray(other_cfg.costs_of_treat, dtype=float)
    costs_of_treat = base_costs.copy()

    max_iterations = 1000
    active_treatments = np.zeros(gen_cfg.no_of_treat, dtype=bool)

    seen_allocations = set()
    tie_allocation = None
    converged = False
    for iterations in range(max_iterations):
        adjusted_scores = data_ps - costs_of_treat
        treatments = np.argmax(adjusted_scores, axis=1)
        alloc = np.bincount(treatments, minlength=gen_cfg.no_of_treat)
        violations = alloc > max_by_treat
        excess_allocations = np.maximum(alloc - max_by_treat, 0)

        if not np.any(violations):
            converged = True
            break

        # A hash keeps the cycle check bounded by iterations even for large training samples.
        state = hash(treatments.tobytes())
        if state in seen_allocations:
            break
        seen_allocations.add(state)

        if iterations % 100 == 0 and gen_cfg.with_output:
            iter_string = ' '.join(f'({int(s):3d})' for s in excess_allocations)
            print(f'Iterations: {iterations}, {iter_string}')

        if not np.any(active_treatments):
            most_violated = int(np.argmax(excess_allocations))
            active_treatments[most_violated] = True
        else:
            active_treatments |= violations

        active_observations = int(np.sum(alloc[active_treatments]))
        active_capacity = int(np.sum(max_by_treat[active_treatments]))

        if active_observations <= active_capacity:
            active_treatments[:] = False
            most_violated = int(np.argmax(excess_allocations))
            active_treatments[most_violated] = True
            active_observations = int(alloc[most_violated])
            active_capacity = int(max_by_treat[most_violated])

        outside_treatments = ~active_treatments
        if not np.any(outside_treatments):
            raise RuntimeError('Automatic treatment-cost calibration cannot find a feasible '
                               'price adjustment.'
                               )
        observations_active = np.flatnonzero(active_treatments[treatments])
        outside_indices = np.flatnonzero(outside_treatments)
        best_active_scores = adjusted_scores[observations_active, treatments[observations_active]]
        best_outside_scores = np.max(adjusted_scores[np.ix_(observations_active, outside_indices)],
                                     axis=1
                                     )
        margins = best_active_scores - best_outside_scores
        no_to_move = active_observations - active_capacity
        partitioned_margins = np.partition(margins, no_to_move - 1)
        last_to_move = float(partitioned_margins[no_to_move - 1])

        score_scale = max(1.0,
                          abs(last_to_move),
                          float(np.max(np.abs(best_active_scores))),
                          float(np.max(np.abs(best_outside_scores)))
                          )
        numerical_tolerance = 8 * np.spacing(1.0) * score_scale

        if no_to_move < len(partitioned_margins):
            first_to_stay = float(np.min(partitioned_margins[no_to_move:]))
            if first_to_stay > last_to_move:
                cost_increase = last_to_move + (first_to_stay - last_to_move) / 2
            else:
                # Stop at the clearing margin before the tied group moves as a whole.
                costs_of_treat[active_treatments] += last_to_move
                break
        else:
            cost_increase = last_to_move + numerical_tolerance

        costs_of_treat[active_treatments] += max(cost_increase, numerical_tolerance)

    if not converged:
        shadow_prices, tie_allocation = clearing_prices(data_ps - base_costs, max_by_treat,
                                                       data_df[list(optp_.var_x_type)],
                                                       costs_of_treat - base_costs)
        costs_of_treat = base_costs + shadow_prices
    shadow_costs = costs_of_treat - base_costs
    cost_multipliers = np.asarray(other_cfg.costs_of_treat_mult, dtype=float,)
    costs_of_treat_neu = (base_costs + shadow_costs * cost_multipliers).tolist()
    if tie_allocation is not None or gen_cfg.with_output:
        adjusted = data_ps - np.asarray(costs_of_treat_neu)
    if tie_allocation is not None:
        # A user multiplier can intentionally move marginal observations away from a tie.
        if not individually_optimal(adjusted, tie_allocation):
            tie_allocation = None
    if gen_cfg.with_output:
        treatments = np.argmax(adjusted, axis=1) if tie_allocation is None else tie_allocation
        alloc = np.bincount(treatments, minlength=gen_cfg.no_of_treat).astype(np.int32)
        txt = ('\n' + '=' * 100 +
               '\nAutomatic determination of cost that fullfil contraints in'
               ' unconstraint optimisation using allocation'
               '\naccording to best best policy score (Black Box)'
               + '\n' + '-' * 100
               )
        txt += '\nConstraints (share): '
        for j in max_by_treat:
            txt += f'{j / obs:7.2%} '
        txt += '\n' + '- ' * 50
        txt += '\nCost values determined by unconstrained optimization: '
        for j in costs_of_treat:
            txt += f'{j:8.3f}'
        mult_str = [str(round(mult, 3)) for mult in other_cfg.costs_of_treat_mult]
        mult = ' '.join(mult_str)
        txt += f'\nMultipliers to be used: {mult}'
        txt += ('\n' + '- ' * 50
                + '\nAdjusted cost values and allocation in unconstrained optimization'
                )
        for idx, cost in enumerate(costs_of_treat_neu):
            txt += f'\nCost: {cost:8.3f}    Obs.: {alloc[idx]:6d}    Share: {alloc[idx] / obs:6.2%}'
        txt += '\n' + '-' * 100
        mcf_ps.print_mcf(gen_cfg, txt, summary=True)

    if return_allocation:
        return costs_of_treat_neu, tie_allocation
    return costs_of_treat_neu


def individually_optimal(scores: NDArray[Any], allocation: NDArray[Any]) -> bool:
    """Check equality with the row-wise maximum to floating-point precision."""
    maximum = scores.max(axis=1)
    selected = scores[np.arange(len(scores)), allocation]
    tolerance = 8 * np.finfo(float).eps * np.maximum(np.abs(maximum), np.abs(selected))
    return bool(np.all(maximum - selected <= tolerance))


def combinations_categorical(single_x_np: NDArray[Any],
                             ps_np_diff: NDArray[Any],
                             no_of_evalupoints: int,
                             with_numba: bool, *,
                             seed: int = 123456,
                             zero_tol: float = 1e-10,
                             ) -> list[tuple]:
    """Choose distinct categorical partitions for the legacy policy tree."""
    values = np.unique(single_x_np)
    no_of_values = len(values)
    no_of_combinations = total_sample_splits_categorical(no_of_values)
    if no_of_combinations <= no_of_evalupoints:
        combinations_new = all_combinations_no_complements(list(values))
    else:
        values_sorted, no_of_ps = get_values_ordered(single_x_np, ps_np_diff, values, no_of_values,
                                                     with_numba=with_numba, zero_tol=zero_tol,
                                                     )
        combinations_new = sorted_values_into_combinations(
            values_sorted, no_of_ps, no_of_values, budget=no_of_evalupoints, seed=seed)

    return combinations_new


def total_sample_splits_categorical(no_of_values: int) -> int:
    """
    Compute total # of sample splits that can be generated by categoricals.

    Parameters
    ----------
    no_of_values : Int.

    Returns
    -------
    no_of_splits: Int.

    """
    return (1 << (no_of_values - 1)) - 1 if no_of_values > 1 else 0


def all_combinations_no_complements(values: list) -> list[tuple]:
    """Create all possible combinations of list elements, removing complements.

    Parameters
    ----------
    values : List. Elements to be combined.

    Returns
    -------
    list_without_complements : List of tuples.

    """
    candidates = (group for size in range(1, len(values)) for group in combinations(values, size))
    return drop_complements(candidates, values)


def drop_complements(list_all: Iterable[tuple], values: Sequence[Real]) -> list[tuple]:
    """Keep the first representation of each proper binary partition."""
    if len(values) < 2:
        return []
    universe = frozenset(values)
    anchor = values[-1]
    seen = set()
    splits = []
    for combination in list_all:
        side = frozenset(combination)
        key = universe - side if anchor in side else side
        if key and key not in seen:
            splits.append(tuple(combination))
            seen.add(key)
    return splits


def sorted_values_into_combinations(values_sorted: NDArray[Any], no_of_ps: int, no_of_values: int,
                                    *, budget: int | None = None, seed: int = 123456,
                                    ) -> list[tuple]:
    """Choose distinct score-ordered partitions and fill a budget with additional splits."""
    if no_of_values < 2 or no_of_ps == 0:
        return []
    values = np.sort(values_sorted[:no_of_values, 0])
    orders = np.searchsorted(values, values_sorted[:no_of_values, :no_of_ps])
    prefixes = [0] * no_of_ps
    suffixes = [0] * no_of_ps
    full = (1 << no_of_values) - 1
    available = np.zeros((no_of_ps, no_of_values), dtype=bool)
    # Group by the smaller side's size: only splits at the same size can be duplicates.
    # Record each distinct partition at its first score column and cut position.
    for size in range(1, no_of_values // 2 + 1):
        seen = set()
        first = orders[size - 1].tolist()
        last = orders[-size].tolist()
        for col, (first_rank, last_rank) in enumerate(zip(first, last)):
            prefixes[col] |= 1 << first_rank
            suffixes[col] |= 1 << last_rank
            for side, cut in ((prefixes[col], size), (suffixes[col], no_of_values - size)):
                # At equal sizes either half can represent the same partition.
                key = min(side, full ^ side) if 2 * size == no_of_values else side
                if key not in seen:
                    available[col, cut] = True
                    seen.add(key)

    # Retain score order when all candidates fit. Uniform sampling gives each partition
    # one chance regardless of how many contrasts generated it. flatnonzero visits cuts
    # in ascending order within each score column.
    candidates = np.flatnonzero(available)
    if budget is not None and len(candidates) > budget:
        if budget == 1:
            middle = len(candidates) // 2
            candidates = candidates[middle:middle + 1]
        else:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(candidates), size=budget, replace=False)
            candidates = candidates[indices]
    columns, cuts = np.divmod(candidates, no_of_values)
    # Share the original NumPy scalar labels between the retained partitions.
    labels = np.fromiter(values, dtype=object, count=no_of_values)
    splits = [tuple(labels[orders[:cut, col]]) for col, cut in zip(columns, cuts)]
    if budget is not None and len(splits) < budget:
        return add_combis(splits, values, budget, seed=seed)
    return splits


@lru_cache(maxsize=32)
def random_category_subsets(no_values: int,
                            target_size: int,
                            seed: int,
                            ) -> tuple[tuple[int, ...], ...]:
    """Cache distinct random subsets of category positions, excluding the last."""
    target_size = min(target_size, total_sample_splits_categorical(no_values))
    rng = np.random.default_rng(seed=seed)
    subsets = []
    seen = set()

    while len(subsets) < target_size:
        selected = rng.integers(0, 2, size=no_values - 1, dtype=np.int8).astype(bool)
        positions = tuple(np.flatnonzero(selected).tolist())
        if not positions or positions in seen:
            continue
        subsets.append(positions)
        seen.add(positions)

    return tuple(subsets)


def add_combis(combinations_: list[tuple],
               values: NDArray[Any],
               target_size: int, *,
               seed: int,
               ) -> list[tuple]:
    """Add randomly selected combinations not represented so far."""
    values = np.asarray(values)
    target_size = min(target_size, total_sample_splits_categorical(len(values)))
    if target_size <= 0:
        return []
    values_set = frozenset(values.tolist())
    last_value = values[-1]

    def canonical(combination: tuple) -> frozenset:
        """Represent complementary splits by the same set."""
        combination_set = frozenset(combination)
        if last_value in combination_set:
            combination_set = values_set - combination_set

        return combination_set

    combinations_new = []
    combinations_set = set()
    for combination in combinations_:
        combination_key = canonical(combination)
        if combination_key and combination_key not in combinations_set:
            combinations_new.append(tuple(combination))
            combinations_set.add(combination_key)

    if len(combinations_new) >= target_size:
        return combinations_new[:target_size]

    for positions in random_category_subsets(len(values), target_size, seed):
        combination = tuple(values[position] for position in positions)
        combination_key = frozenset(combination)
        if combination_key in combinations_set:
            continue

        combinations_new.append(combination)
        combinations_set.add(combination_key)
        if len(combinations_new) >= target_size:
            break

    return combinations_new


def get_values_ordered(single_x_np: NDArray[Any],
                       ps_np_diff: NDArray[Any],
                       values: NDArray[Any],
                       no_of_values: int, *,
                       with_numba: bool = True,
                       zero_tol: float = 1e-10,
                       ) -> tuple[NDArray[Any], int]:
    """
    Sort values according policy score differences: NUR Durchlauferhitzer.

    Parameters
    ----------
    single_x_np : 1D numpy array. Covariate.
    ps_np_diff : 2 D numpy array. Policy scores as difference.
    values : 1D numpy array. All unique values of x.
    no_of_values : Int. #  of Unique values of x.
    with_numba : Boolean. Use numba module. Default is True.

    Returns
    -------
    values_sorted : 2D numpy array. Sorted values.

    """
    if with_numba:
        values_sorted, no_of_ps = get_values_ordered_numba(single_x_np, ps_np_diff, values,
                                                           no_of_values, zero_tol=zero_tol,
                                                           )
    else:
        values_sorted, no_of_ps = get_values_ordered_no_numba(single_x_np, ps_np_diff, values,
                                                              no_of_values, zero_tol=zero_tol,
                                                              )
    return values_sorted, no_of_ps


@njit
def get_values_ordered_numba(single_x_np:  NDArray[Any],
                             ps_np_diff:   NDArray[Any],
                             values:       NDArray[Any],
                             no_of_values: int, *,
                             zero_tol: float = 1e-10,
                             ) -> tuple[NDArray[Any], int]:
    """
    Sort values by mean of ps_np_diff within each group defined by single_x_np.

    This version:
      - Accumulates sums & counts in one pass (O(N * P))
      - Computes means in-place (O(V * P))
      - Sorts each column (O(P * V log V))
      - Never allocates big boolean masks or intermediate slices.

    Parameters
    ----------
    single_x_np   : 1D array of length N, group labels (must match `values`)
    ps_np_diff    : 2D array of shape (N, P), policy-score differences
    values        : 1D array of length V, all unique group labels
    no_of_values  : int, = V

    Returns
    -------
    values_sorted : 2D array of shape (V, P), the `values` array reordered by
                    ascending mean ps_np_diff in each column
    no_of_ps      : int, = P
    """
    n = single_x_np.shape[0]
    no_of_ps = ps_np_diff.shape[1]

    # accumulators
    sums = np.zeros((no_of_values, no_of_ps), dtype=np.float64)
    counts = np.zeros(no_of_values,           dtype=np.int64)

    # one‐pass: group sums & counts
    # One pass through the observations. Since values is sorted,
    # binary search identifies the corresponding category.
    for r in range(n):
        x = single_x_np[r]
        i = np.searchsorted(values, x)

        if i >= no_of_values or not np.isclose(values[i], x, rtol=zero_tol, atol=zero_tol):
            raise ValueError('Categorical value is not contained in values.')

        counts[i] += 1
        for j in range(no_of_ps):
            sums[i, j] += ps_np_diff[r, j]

    # compute group means
    for i in range(no_of_values):
        cnt = counts[i]
        if cnt > 0:
            inv = 1.0 / cnt
            for j in range(no_of_ps):
                sums[i, j] *= inv
        else:
            # optional: define what you want when a group is empty
            for j in range(no_of_ps):
                sums[i, j] = 0.0

    # allocate output and sort each column
    values_sorted = np.empty((no_of_values, no_of_ps), dtype=values.dtype)
    for j in range(no_of_ps):
        idx = np.argsort(sums[:, j])  # 1D argsort is supported in nopython
        for k in range(no_of_values):
            values_sorted[k, j] = values[idx[k]]

    return values_sorted, no_of_ps


@njit(parallel=True)  # Turns out to increase computation time, not used
def get_values_ordered_numba_prange(single_x_np: NDArray[Any],
                                    ps_np_diff: NDArray[Any],
                                    values: NDArray[Any],
                                    no_of_values: int, *,
                                    zero_tol: float = 1e-10,
                                    ) -> tuple[NDArray[Any], int]:
    """
    Sort values according policy score differences.

    Parameters
    ----------
    single_x_np : 1D numpy array. Covariate.
    ps_np_diff : 2 D numpy array. Policy scores as difference.
    values : 1D numpy array. All unique values of x.
    no_of_values : Int. #  of Unique values of x.

    Returns
    -------
    values_sorted : 2D numpy array. Sorted values.

    """
    no_of_ps = np.shape(ps_np_diff)[1]  # because of Numba
    mean_y_by_values = np.empty((no_of_values, no_of_ps))
    no_val = len(values)
    for i in prange(no_val):                      # pylint: disable=E1133
        val = values[i]
        ps_group = ps_np_diff[np.isclose(single_x_np, val, atol=zero_tol, rtol=zero_tol), :]
        for j in range(no_of_ps):  # wg numba
            mean_y_by_values[i, j] = np.mean(ps_group[:, j])

    values_sorted = np.empty((no_of_values, no_of_ps), dtype=values.dtype)
    for j in range(no_of_ps):
        indices = np.argsort(mean_y_by_values[:, j])
        values_sorted[:, j] = values[indices]

    return values_sorted, no_of_ps


def get_values_ordered_no_numba(single_x_np: NDArray[Any],
                                ps_np_diff: NDArray[Any],
                                values: NDArray[Any],
                                no_of_values: int,
                                zero_tol: float = 1e-10,
                                ) -> tuple[NDArray[Any], int]:
    """Sort categories by their mean policy-score differences."""
    no_of_ps = ps_np_diff.shape[1]

    category_codes = np.searchsorted(values, single_x_np)
    if (np.any(category_codes >= no_of_values)
            or not np.all(np.isclose(values[category_codes], single_x_np,
                                     rtol=zero_tol, atol=zero_tol))
            ):
        raise ValueError('Categorical value is not contained in values.')

    counts = np.bincount(category_codes, minlength=no_of_values)
    score_sums = np.empty((no_of_values, no_of_ps), dtype=float)

    for idx in range(no_of_ps):
        score_sums[:, idx] = np.bincount(category_codes,
                                         weights=ps_np_diff[:, idx],
                                         minlength=no_of_values,
                                         )
    mean_y_by_values = np.zeros_like(score_sums)
    np.divide(score_sums, counts[:, None], out=mean_y_by_values, where=counts[:, None] > 0)

    values_sorted = np.empty((no_of_values, no_of_ps), dtype=values.dtype)
    for idx in range(no_of_ps):
        indices = np.argsort(mean_y_by_values[:, idx])
        values_sorted[:, idx] = values[indices]

    return values_sorted, no_of_ps


def adjust_reward(*, no_by_treat_l: NDArray[Any],
                  no_by_treat_r: NDArray[Any],
                  reward_l: float,
                  reward_r: float,
                  with_numba: bool,
                  max_by_treat: int
                  ) -> tuple[NDArray[Any], NDArray[Any]]:
    """Adjust rewards if restrictions are violated.

    Parameters
    ----------
    no_by_treat_l : Numpy array.
    no_by_treat_r : Numpy array.
    reward_l : Float.
    reward_r : Float.
    with_numba : Boolean.
    max_by_treat : Int.

    Returns
    -------
    reward_l : Numpy array.
    reward_r : Numpy array.

    """
    if with_numba:
        reward_l, reward_r = adjust_reward_numba(no_by_treat_l, no_by_treat_r,
                                                 reward_l, reward_r, max_by_treat
                                                 )
    else:
        reward_l, reward_r = adjust_reward_no_numba(no_by_treat_l, no_by_treat_r,
                                                    reward_l, reward_r, max_by_treat
                                                    )
    return reward_l, reward_r


# Check for optimization, June, 5, 2024
@njit
def adjust_reward_numba(no_by_treat_l: NDArray[Any],
                        no_by_treat_r: NDArray[Any],
                        reward_l: float,
                        reward_r: float,
                        max_by_treat: int
                        ) -> tuple[NDArray[Any], NDArray[Any]]:
    """Adjust rewards if restrictions are violated.

    Parameters
    ----------
    no_by_treat_l : Numpy array.
    no_by_treat_r : Numpy array.
    reward_l : Float.
    reward_r : Float.
    max_by_treat : Dict. Parameter.

    Returns
    -------
    reward_l : Numpy array.
    reward_r : Numpy array.

    """
    if no_by_treat_l is not None and no_by_treat_r is not None:
        no_by_treat = no_by_treat_l + no_by_treat_r
        violations = no_by_treat > max_by_treat
        if np.any(violations):
            diff_max = 0.0
            for idx, _ in enumerate(max_by_treat):
                if not violations[idx]:
                    continue
                if max_by_treat[idx] <= 0:
                    diff_max = 1.0
                    break
                relative_excess = (no_by_treat[idx] - max_by_treat[idx]) / max_by_treat[idx]
                diff_max = max(diff_max, relative_excess)

            diff = min(diff_max, 1.0)
            reward_l = reward_l - diff * np.abs(reward_l)
            reward_r = reward_r - diff * np.abs(reward_r)

    return reward_l, reward_r


def adjust_reward_no_numba(no_by_treat_l: NDArray[Any],
                           no_by_treat_r: NDArray[Any],
                           reward_l: float,
                           reward_r: float,
                           max_by_treat: int
                           ) -> tuple[NDArray[Any], NDArray[Any]]:
    """Adjust rewards if restrictions are violated.

    Parameters
    ----------
    no_by_treat_l : Numpy array.
    no_by_treat_r : Numpy array.
    reward_l : Float.
    reward_r : Float.
    max_by_treat : List of Int.

    Returns
    -------
    reward_l : Numpy array.
    reward_r : Numpy array.

    """
    if (no_by_treat_l is None) or (no_by_treat_r is None):
        return reward_l, reward_r
    no_by_treat = no_by_treat_l + no_by_treat_r
    violations = no_by_treat > max_by_treat
    if np.any(violations):
        violating_capacity = max_by_treat[violations]
        if np.any(violating_capacity <= 0):
            diff = 1.0
        else:
            relative_excess = ((no_by_treat[violations] - violating_capacity)
                               / violating_capacity)
            diff = min(np.max(relative_excess), 1.0)

        reward_l = reward_l - diff * np.abs(reward_l)
        reward_r = reward_r - diff * np.abs(reward_r)

    return reward_l, reward_r


# No longer needed, more efficient version available
def prepare_data_for_tree_building(
        optp_: 'OptimalPolicy',
        data_df: DataFrame,
        seed: int = 123456
        ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], list, list, list]:
    """Prepare data for tree building."""
    int_cfg, var_cfg = optp_.int_cfg, optp_.var_cfg
    x_type, x_values = optp_.var_x_type, optp_.var_x_values
    gen_cfg, pt_cfg = optp_.gen_cfg, optp_.pt_cfg
    data_ps = data_df[var_cfg.polscore_name].to_numpy(copy=True)
    data_ps_diff = data_ps[:, 1:] - data_ps[:, 0, np.newaxis]
    no_of_x = len(x_type)
    name_x = [None for _ in range(no_of_x)]
    type_x = [None for _ in range(no_of_x)]
    values_x = [None for _ in range(no_of_x)]
    for j, key in enumerate(x_type.keys()):
        name_x[j], type_x[j] = key, x_type[key]
        values_x[j] = sorted(x_values[key]) if x_values[key] is not None else None
    #                  this is None for continuous variables
    data_x = data_df[name_x].to_numpy(copy=True)
    del data_df
    if gen_cfg.x_unord_flag:
        for m_i in range(no_of_x):
            if type_x[m_i] == 'unord':
                data_x[:, m_i] = np.round(data_x[:, m_i])
                values_x[m_i] = combinations_categorical(data_x[:, m_i], data_ps_diff,
                                                         pt_cfg.no_of_evalupoints,
                                                         int_cfg.with_numba,
                                                         seed=seed,
                                                         zero_tol=int_cfg.zero_tol,
                                                         )
    return data_x, data_ps, data_ps_diff, name_x, type_x, values_x


# Version optimized by ChatGPT-4o.mini-high, 2025, July, 1
@njit
def only_1st_tree_fct3(data_ps: NDArray[Any], costs_of_treat: NDArray[Any]) -> bool:
    """Find out if further splits make any sense.

    Return True if every row of (data_ps - costs_of_treat)
    has its maximum in the *same* column.
    """
    n_rows, n_cols = data_ps.shape

    # --- Find argmax in row 0 ---------------------------------
    ref_idx = 0
    # first element
    best_val0 = data_ps[0, 0] - costs_of_treat[0]
    for j in range(1, n_cols):
        tmp = data_ps[0, j] - costs_of_treat[j]
        if tmp > best_val0:
            best_val0 = tmp
            ref_idx = j

    # --- Check all other rows --------------------------------
    for i in range(1, n_rows):
        # find argmax in row i
        best_val = data_ps[i, 0] - costs_of_treat[0]
        best_j = 0
        for j in range(1, n_cols):
            tmp = data_ps[i, j] - costs_of_treat[j]
            if tmp > best_val:
                best_val = tmp
                best_j = j

        # early exit on first mismatch
        if best_j != ref_idx:
            return False

    return True


def evaluate_leaf(data_ps: NDArray[Any],
                  gen_cfg: 'GenCfg',
                  other_cfg: 'OtherCfg',
                  pt_cfg: 'PtCfg',
                  with_numba: bool = True
                  ) -> tuple[int, np.floating, int]:
    """Evaluate final value of leaf taking restriction into account.

    Parameters
    ----------
    data_ps : Numpy array. Policy scores.
    gen_cfg : GenCfg dataclass. Controls.
    other_cfg, pt_cfg : Dataclass. Controls.

    Returns
    -------
    treat_ind: Int. Index of treatment.
    reward: Int. Value of leaf.
    no_per_treat: Numpy 1D-array of int.

    """
    if with_numba:
        indi, reward_by_treat, obs_all = evaluate_leaf_numba(data_ps, gen_cfg.no_of_treat,
                                                             other_cfg.max_by_treat,
                                                             (other_cfg.restricted
                                                              and pt_cfg.enforce_restriction),
                                                             pt_cfg.cost_of_treat_restrict
                                                             )
    else:
        indi, reward_by_treat, obs_all = evaluate_leaf_no_numba(data_ps, gen_cfg.no_of_treat,
                                                                other_cfg, pt_cfg
                                                                )
    return indi, reward_by_treat, obs_all


# Version optimized by ChatGPT-4o.mini-high, 2025, July, 1
@njit(parallel=False)
def evaluate_leaf_numba(data_ps: NDArray[Any],
                        no_of_treatments: int,
                        max_by_treat: NDArray[Any],
                        restricted: bool,
                        costs_of_treat: NDArray[Any],
                        ) -> tuple[int, np.floating[Any], NDArray[Any]]:
    """Evaluate final value of leaf taking restriction into account.

    Parameters
    ----------
    data_ps : Numpy array. Policy scores.
    ...

    Returns
    -------
    treat_ind: Int. Index of treatment.
    reward: Int. Value of leaf.
    no_per_treat: Numpy 1D-array of int.

    """
    obs = data_ps.shape[0]

    # 1) compute column sums in pure Python loops
    col_sums = np.empty(no_of_treatments, dtype=np.float64)
    for j in range(no_of_treatments):
        s = 0.0
        for i in range(obs):
            s += data_ps[i, j]
        col_sums[j] = s

    # 2) find best valid treatment
    best_reward = -np.inf
    best_treat = -1
    for j in range(no_of_treatments):
        if restricted and obs > max_by_treat[j]:
            # this treatment would exceed its own max_by_treat[j]
            continue
        # evaluate reward
        r = col_sums[j] - costs_of_treat[j] * obs
        if r > best_reward:
            best_reward = r
            best_treat = j

    # 3) fallback: if all were restricted out, pick the one with smallest
    #              over-limit
    if restricted and best_treat == -1:
        # obs - max_by_treat[j] is > 0 for every j; pick j with minimal
        # (obs - max_by_treat[j])
        min_diff = obs - max_by_treat[0]
        best_treat = 0
        for j in range(1, no_of_treatments):
            diff = obs - max_by_treat[j]
            if diff < min_diff:
                min_diff = diff
                best_treat = j
        best_reward = col_sums[best_treat] - costs_of_treat[best_treat] * obs

    # 4) build the obs_all vector
    obs_all = np.zeros(no_of_treatments, dtype=np.int64)
    obs_all[best_treat] = obs

    return best_treat, best_reward, obs_all


def evaluate_leaf_no_numba(data_ps: NDArray[Any],
                           no_of_treat: int,
                           other_cfg: 'OtherCfg',
                           pt_cfg: 'PtCfg',
                           ) -> tuple[int, np.floating[Any], int]:
    """Evaluate final value of leaf taking restriction into account.

    Returns
    -------
    treat_ind: Int. Index of treatment.
    reward: Int. Value of leaf.
    no_per_treat: Numpy 1D-array of int.

    """
    obs_all, obs = np.zeros(no_of_treat), len(data_ps)
    indi = np.arange(no_of_treat)
    costs_of_treat = pt_cfg.cost_of_treat_restrict
    if other_cfg.restricted and pt_cfg.enforce_restriction:
        diff_obs = obs - other_cfg.max_by_treat
        treat_not_ok = diff_obs > 0.999
        if np.any(treat_not_ok):
            treat_ok = np.invert(treat_not_ok)
            data_ps_tmp = data_ps[:, treat_ok]
            if data_ps_tmp.size == 0:
                idx = np.argmin(diff_obs)
                treat_ok[idx] = True
                data_ps = data_ps[:, treat_ok]
            else:
                data_ps = data_ps_tmp
            indi = indi[treat_ok]      # Remove obs that violate restriction
            costs_of_treat = pt_cfg.cost_of_treat_restrict[indi]
    reward_by_treat = data_ps.sum(axis=0, dtype=np.float64) - costs_of_treat * obs
    max_i = np.argmax(reward_by_treat)
    obs_all[indi[max_i]] = obs

    return indi[max_i], reward_by_treat[max_i], obs_all


def get_values_cont_x(data_vector: NDArray[Any],
                      no_of_evalupoints: int,
                      with_numba: bool = True,
                      ) -> NDArray[Any]:
    """Get cut-off points for tree splitting for continuous variables.

    Parameters
    ----------
    data_vector : Numpy-1D array. Sorted vector
    no_of_evalupoints : Int.
    with_numba : Boolean. Use numba module. Default is True.

    Returns
    -------
    Numpy 1D-array. Sorted cut-off-points

    """
    if with_numba:
        data_vector_new = get_values_cont_x_numba(data_vector, no_of_evalupoints)
    else:
        data_vector_new = get_values_cont_x_no_numba(data_vector, no_of_evalupoints)

    return data_vector_new


@njit
def get_values_cont_x_numba(data_vector: NDArray[Any], no_of_evalupoints: int) -> NDArray[Any]:
    """Get cut-off points for tree splitting for continuous variables.

    Parameters
    ----------
    data_vector : Numpy-1D array. Sorted vector
    no_of_evalupoints : Int.

    Returns
    -------
    Numpy 1D-array. Sorted cut-off-points

    """
    data_vector = np.unique(data_vector)
    obs = len(data_vector)

    if no_of_evalupoints > (obs - 10):
        return data_vector

    indices = np.linspace(obs / no_of_evalupoints, obs, no_of_evalupoints + 1)
    data_vector_new = np.empty(no_of_evalupoints)

    for i in range(no_of_evalupoints):
        indices_i = int(indices[i])
        data_vector_new[i] = data_vector[indices_i]

    return data_vector_new


@njit(parallel=True)  # Turns out to increase computation time, not used
def get_values_cont_x_numba_prange(data_vector: NDArray[Any],
                                   no_of_evalupoints: int
                                   ) -> NDArray[Any]:
    """Get cut-off points for tree splitting for continuous variables.

    Parameters
    ----------
    data_vector : Numpy-1D array. Sorted vector
    no_of_evalupoints : Int.

    Returns
    -------
    Numpy 1D-array. Sorted cut-off-points

    """
    data_vector = np.unique(data_vector)
    obs = len(data_vector)
    if no_of_evalupoints > (obs - 10):
        data_vector_new = data_vector
    else:
        indices = np.linspace(obs / no_of_evalupoints, obs, no_of_evalupoints+1)
        data_vector_new = np.empty(no_of_evalupoints)
        for i in prange(no_of_evalupoints):              # pylint: disable=E1133
            indices_i = np.uint32(indices[i])
            data_vector_new[i] = data_vector[indices_i]

    return data_vector_new


def get_values_cont_x_no_numba(data_vector: NDArray[Any],
                               no_of_evalupoints: int
                               ) -> NDArray[Any]:
    """Get cut-off points for tree splitting for continuous variables.

       No longer used; only kept if no_numba version would be needed

    Parameters
    ----------
    sorted_data : Numpy-1D array. Sorted vector
    no_of_evalupoints : Int.

    Returns
    -------
    Numpy 1D-array. Sorted cut-off-points

    """
    data_vector = np.unique(data_vector)
    obs = len(data_vector)
    if no_of_evalupoints > (obs - 10):
        return data_vector
    indices = np.uint32(np.linspace(obs / no_of_evalupoints, obs, no_of_evalupoints, endpoint=False)
                        )
    return data_vector[indices]
