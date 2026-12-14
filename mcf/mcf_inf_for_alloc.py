"""Created on Fri Mar 21 07:37:16 2025.

Contains functions for the estimation and inference of values of allocations,
when policy scores evaluated here are based on mcf training.

# -*- coding: utf-8 -*-
@author: MLechner
"""
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING
from time import time

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
import pandas as pd
from scipy import sparse

from mcf import mcf_ate
from mcf import mcf_bias_adjustment as mcf_ba
from mcf.mcf_bias_adjustment_variance import get_ba_residuals
from mcf import mcf_common_support as mcf_cs
from mcf import mcf_data
from mcf import mcf_estimation as mcf_est
from mcf import mcf_inf_for_alloc_versions as mcf_alloc_tv
from mcf import mcf_init_update_helper as mcf_init_update
from mcf import mcf_general as mcf_gp
from mcf import mcf_local_centering as mcf_lc
from mcf import mcf_print_stats as mcf_ps
from mcf import mcf_weight as mcf_w
from mcf.mcf_regional_variance import RegionalPredictionVariance
from mcf import mcf_versions as mcf_tv

if TYPE_CHECKING:
    from mcf.mcf_init import IntCfg
    from mcf.mcf_main import ModifiedCausalForest


def predict_different_allocations_main(self: 'ModifiedCausalForest',
                                       data_df: DataFrame,
                                       allocations_df: DataFrame | None = None, *,
                                       allocation_probabilities: dict[str, DataFrame] | None = None,
                                       observed_outcomes: DataFrame | None = None,
                                       observed_policy_masks: DataFrame | None = None,
                                       regional_prediction_variance: bool = False,
                                       ) -> tuple[dict[str, Any], Path | None]:
    """
    Predict average potential outcomes + IATEs for different allocations.

    meth:`~ModifiedCausalForest.train` method must be run beforehand.

    Parameters
    ----------
    data_df : DataFrame
        Data used to compute the predictions. It must contain information
        about features (and treatment if effects for treatment specific
        subpopulations are desired as well).
    allocations_df : Dataframe or None, optional
        Different allocations which are to be evaluated. The length of this
        dataframe must be the same as the length of data_df.
        Default is None.
    allocation_probabilities : Dictionary or None, optional
        Named probability DataFrames, with one row per prediction observation and columns
        in the trained treatment-code order. Only ordinary discrete treatments are supported.
        Policy names are case insensitive. Deterministic and probability policies can be combined.
    observed_outcomes : DataFrame or None, optional
        Original-scale outcomes of the independent prediction sample, in trained outcome order.
    observed_policy_masks : DataFrame or None, optional
        Boolean policy columns; True replaces that row's modeled value by its observed outcome.
        A policy without a modeled allocation must have an all-True mask. Rows match by position.

    Returns
    -------
    results : Dictionary.
        Results. This dictionary has the following structure:
        'ate': Average treatment effects
        'ate_se': Standard error of average treatment effects
        'ate_effect_list': List with name with estiamted effects
        'alloc_df': Dataframe with value and variance of value for all
                    allocations investigated.
        'retained_positions': Zero-based positions in the supplied prediction data.
        'retained_ids': Retained ID columns as a DataFrame, or None if unavailable.
        'n_input', 'n_retained': Counts before and after cleaning and common support.
        'allocation_treatment_map': For version models, a dictionary mapping allocation codes
                    to (main treatment, version) pairs. None for ordinary models.

    outpath : Pathlib object
        Location of directory in which output is saved.
    """
    time_start = time()
    report = {}

    data_df, _ = mcf_data.data_frame_vars_lower(data_df.copy())
    n_input = len(data_df)
    if n_input == 0:
        raise ValueError('Allocation evaluation requires at least one prediction observation.')
    position_name = '_mcf_alloc_position'
    configured_ids = self.var_cfg.id_name
    if isinstance(configured_ids, str):
        configured_ids = [configured_ids]
    if position_name in data_df.columns or position_name in (configured_ids or []):
        raise ValueError(f'The reserved column {position_name!r} conflicts with prediction data '
                         'or its configured IDs.')
    if allocations_df is not None:
        if not isinstance(allocations_df, DataFrame):
            raise TypeError('allocations_df must be a DataFrame or None.')
        if any(not isinstance(name, str) for name in allocations_df.columns):
            raise ValueError('Deterministic policy names must be strings.')
        allocations_df, deterministic_names = mcf_data.data_frame_vars_lower(allocations_df.copy())
    else:
        deterministic_names = []
    probabilities = prepare_allocation_probabilities(self, allocation_probabilities, n_input)
    model_names = [*deterministic_names, *probabilities]
    check_allocation_names(model_names, data_df.columns.tolist(), position_name)
    observed_y, observed_masks = prepare_observed_policies(self, observed_outcomes,
                                                           observed_policy_masks, n_input,
                                                           model_names)
    alloc_names = [*model_names, *(name for name in observed_masks if name not in model_names)]
    check_allocation_names(alloc_names, data_df.columns.tolist(), position_name)
    if allocations_df is not None:
        for name in deterministic_names:
            if name in observed_masks:
                allocations_df.iloc[observed_masks[name], allocations_df.columns.get_loc(name)] = (
                    self.gen_cfg.d_values[0])
    data_df[position_name] = np.arange(n_input, dtype=np.int64)
    # Initialise again with data information
    data_df = mcf_init_update.p_update_pred(self, data_df)
    if self.gen_tv_cfg.yes:
        mcf_init_update.gen_tv_update_pred(self)
    # Apply the fitted mapping to observed treatments before adding policy allocations.
    if self.p_cfg.d_in_pred:
        data_df = mcf_data.check_recode_treat_variable(self, data_df, train=False)
    data_df = basic_data_compability_diff_allocations(self, data_df, allocations_df)
    mcf_init_update.int_update_pred(self, len(data_df))
    mcf_init_update.post_update_pred(self, data_df)
    if self.gen_cfg.with_output:
        mcf_ps.print_dic_values_all(self, summary_top=True, summary_dic=False, train=False)
    # Prepare data: Add and recode variables for GATES (Z). Recode categorical
    #    variables to prime numbers, cont. vars. This is done here as we need
    #    the same variables as were used in training.
    data_df = mcf_data.create_xz_variables(self, data_df, train=False)
    if self.gen_cfg.with_output and self.gen_cfg.verbose:
        mcf_data.print_prime_value_corr(self.data_train_dict, self.gen_cfg, summary=False)
    # Clean data and remove missings and unncessary variables
    if self.dc_cfg.clean_data:
        keep_names = [*deterministic_names, position_name]
        data_df, report['alloc_prediction_obs'] = mcf_data.clean_data(self, data_df, train=False,
                                                                      d_alloc_names=keep_names)
    else:
        report['alloc_prediction_obs'] = len(data_df)
    time_1 = time()

    # Enforce common support as determined in training
    if self.cs_cfg.type_:
        (data_df, _, report['alloc_cs_p_share_deleted'],
         report['alloc_cs_p_obs_remain'], _, _, _, _
         ) = mcf_cs.common_support_p_score(self, data_df, None, train=False, p_score_only=False)
    else:
        report['alloc_cs_p_share_deleted'] = 0
        report['alloc_cs_p_obs_remain'] = len(data_df)

    data_df = data_df.copy().reset_index(drop=True)
    retained_positions = data_df.pop(position_name).to_numpy(dtype=np.int64)
    if len(retained_positions) == 0:
        raise ValueError('No prediction observations remain after cleaning and common support.')
    id_names = self.var_cfg.id_name
    if isinstance(id_names, str):
        id_names = [id_names]
    id_names = [name for name in (id_names or []) if name in data_df.columns]
    retained_ids = data_df[id_names].copy() if id_names else None
    probabilities = {name: values[retained_positions] for name, values in probabilities.items()}
    observed_masks = {name: mask[retained_positions] for name, mask in observed_masks.items()}
    if observed_y is not None:
        observed_y = observed_y[retained_positions]

    time_2 = time()

    # Enforce local centering for IATE as (and if) enforced in training
    if self.lc_cfg.yes and self.lc_cfg.uncenter_po:
        _, _, y_pred_x_df, _ = mcf_lc.local_centering(self, data_df, fill_y_df=None, train=False)
    else:
        y_pred_x_df = 0

    time_3 = time()
    time_delta_weight = time_delta_ate = time_delta_alloc = 0

    if self.gen_tv_cfg.yes:
        score_type = self.gen_tv_cfg.score_type or ()
        if isinstance(score_type, str):
            score_type = (score_type,)
        if (self.gen_tv_cfg.addscores
                and any(score in score_type for score in ('prop_main', 'prog_main'))):
            scores_pred, self.gen_tv_cfg.score_names = mcf_tv.tv_scores_predict(self, data_df)
            regular_scores = scores_pred[0].scores_df
            if regular_scores is not None:
                data_df = pd.concat((data_df, regular_scores.reset_index(drop=True)), axis=1)

    ate_dic = w_alloc_np = w_alloc_var_np = None

    regional_sampling = None
    if regional_prediction_variance:
        if (len(deterministic_names) != 1 or probabilities or observed_masks or self.gen_tv_cfg.yes
                or len(self.var_cfg.y_name) != 1 or self.p_cfg.cluster_std):
            raise ValueError('Regional prediction variance requires one constant deterministic '
                             'policy, one outcome and independent rows with ordinary treatments.')
        assignments = data_df[deterministic_names[0]]
        if assignments.nunique() != 1:
            raise ValueError('Regional prediction variance requires a constant treatment.')
        regional_sampling = RegionalPredictionVariance(len(data_df), int(assignments.iloc[0]),
                                                       retained_ids)

    only_one_fold_one_round = self.cf_cfg.folds == 1 and len(self.cf_cfg.est_rounds) == 1
    for fold in range(self.cf_cfg.folds):
        time_w_start = time()
        forest_dic = self.forest[fold][0]
        if self.gen_tv_cfg.yes:
            scores_list = self.gen_tv_cfg.scores_version_list
            self.gen_tv_cfg.scores_version_round = (
                None if scores_list is None
                else mcf_tv.version_scores_for_forest(scores_list[0], forest_dic)
                )
        if self.gen_cfg.with_output and self.gen_cfg.verbose:
            print(f'\n\nWeight maxtrix {fold+1} / {self.cf_cfg.folds} forests')
        weights_dic, _ = mcf_w.get_weights_mp(data_df, forest_dic,
                                              reg_round='regular', with_output=True,
                                              cf_cfg=self.cf_cfg, ct_cfg=self.ct_cfg,
                                              gen_cfg=self.gen_cfg, int_cfg=self.int_cfg,
                                              p_cfg=self.p_cfg, var_cfg=self.var_cfg,
                                              gen_tv_cfg_yes=self.gen_tv_cfg.yes,
                                              )
        time_delta_weight += time() - time_w_start

        time_a_start = time()
        # Estimate ATE n fold
        _, y_pot_f, y_pot_var_f, txt_w_f = mcf_ate.ate_est(self, data_df, weights_dic,
                                                           pred_alloc=True
                                                           )
        # Aggregate ATEs over folds
        ate_dic, _ = mcf_est.aggregate_pots(self, y_pot_f, y_pot_var_f,
                                            txt=txt_w_f, effect_dic=ate_dic, fold=fold,
                                            title='All in one treatment',
                                            )
        if self.int_cfg.del_forest:
            del forest_dic['forest']
        time_delta_ate += time() - time_a_start

        time_i_start = time()
        if alloc_names:
            allocation_result = alloc_est(self, data_df, weights_dic, alloc_names=alloc_names,
                                          allocation_probabilities=probabilities,
                                          observed_policy_masks=observed_masks or None)
            w_alloc_f_np, w_alloc_var_f_np, names, _ = allocation_result
            if regional_sampling is not None:
                regional_sampling.add_fold(self, weights_dic, w_alloc_f_np[0, 0])
            if fold == 0:
                w_alloc_np = np.zeros_like(w_alloc_f_np)
                w_alloc_var_np = np.zeros_like(w_alloc_f_np)
                alloc_all_names = names

            w_alloc_np += w_alloc_f_np
            w_alloc_var_np += w_alloc_var_f_np
        time_delta_alloc += time() - time_i_start

    if alloc_names:
        time_i_start = time()
        w_alloc_np /= self.cf_cfg.folds
        w_alloc_var_np /= (self.cf_cfg.folds ** 2)
        if observed_masks:
            observed_result = observed_policy_values(observed_y, observed_masks,
                                                     alloc_names, y_pred_x_df)
            observed_values, observed_variances = observed_result
            w_alloc_np += observed_values
            w_alloc_var_np += observed_variances
        time_delta_alloc += time() - time_i_start

    if not only_one_fold_one_round and self.int_cfg.del_forest:
        self.forest[fold] = None
        # Without this and the following delete, it becomes impossible
        # to reuse the same forest for several data sets, which is bad.

    if self.int_cfg.del_forest:
        self.forest = None

    del weights_dic

    # ATE (corresponding to all are allocated into the same treatment)
    time_a_start = time()
    ate, ate_se, ate_effect_list = mcf_ate.ate_effects_print(self,
                                                             ate_dic, y_pred_x_df,
                                                             balancing_test=False, pred_alloc=True,
                                                             )
    time_delta_ate += time() - time_a_start

    report_tables: list[tuple[str, pd.DataFrame, str]] = []
    if alloc_names:
        time_i_start = time()
        alloc_df, txt_alloc = alloc_effects_print(self,
                                                  w_alloc_np, w_alloc_var_np,
                                                  y_pred_x_df, len(data_df),
                                                  alloc_names=alloc_all_names,
                                                  alloc_single_names=alloc_names,
                                                  report_tables=report_tables,
                                                  restore_levels=not bool(observed_masks),
                                                  )
        time_delta_alloc += time() - time_i_start
    else:
        alloc_df, txt_alloc = None, ''

    # Collect results
    results = {
        # Keep well tested & well formated structure + names of predict method
        'ate': ate, 'ate_se': ate_se, 'ate_effect_list': ate_effect_list, 'alloc_df': alloc_df,
        'retained_positions': retained_positions, 'retained_ids': retained_ids,
        'n_input': n_input, 'n_retained': len(retained_positions),
        'allocation_treatment_map': None,
        }
    if regional_sampling is not None:
        results['regional_prediction_variance'] = regional_sampling.variance(self.cf_cfg.folds,
                                                                            y_pred_x_df)
    if self.gen_tv_cfg.yes:
        effect_map = mcf_ps.version_treatment_map(self)
        results['effect_treatment_map'] = effect_map
        results['allocation_treatment_map'] = dict(enumerate(effect_map.values()))

    if self.gen_cfg.with_output:
        report['alloc_mcf_pred_results'] = results
        report['alloc_welfare_tables'] = report_tables
        report['alloc_welfare_allocations'] = txt_alloc
        self.report['predict_list'].append(report.copy())
        self.report['alloc_welfare_allocations'] = txt_alloc

    time_end = time()
    if self.gen_cfg.with_output:
        time_string = [
            'Data preparation and stats II:                  ',
            'Common support:                                 ',
            'Local centering (recoding of Y):                ',
            'Weights:                                        ',
            'All-in-1-treatment rule:                        ',
            'Other allocation rules:                         ',
            '\nTotal time prediction for allocations:          ']
        time_difference = [time_1 - time_start, time_2 - time_1, time_3 - time_2,
                           time_delta_weight, time_delta_ate, time_delta_alloc,
                           time_end - time_start
                           ]
        mcf_ps.print_mcf(self.gen_cfg, self.time_strings['time_train'])
        time_pred = mcf_ps.print_timing(self.gen_cfg, 'Predictions for allocations',
                                        time_string, time_difference, summary=True
                                        )
        self.time_strings['time_pred'] = time_pred

    return results, self.gen_cfg.outpath


def prepare_observed_policies(mcf_: 'ModifiedCausalForest',
                              observed_outcomes: DataFrame | None,
                              observed_policy_masks: DataFrame | None,
                              n_pred: int,
                              model_names: list[str],
                              ) -> tuple[NDArray[np.float64] | None,
                                         dict[str, NDArray[np.bool_]]]:
    """Validate independent observed outcomes and positional policy fallback masks."""
    if observed_policy_masks is None:
        if observed_outcomes is not None:
            raise ValueError('observed_outcomes requires observed_policy_masks.')
        return None, {}
    if not isinstance(observed_policy_masks, DataFrame) or not isinstance(observed_outcomes,
                                                                          DataFrame):
        raise TypeError('Observed policy masks and observed outcomes must both be DataFrames.')
    if mcf_.gen_tv_cfg.yes or mcf_.gen_cfg.d_type != 'discrete':
        raise NotImplementedError('Observed-outcome policies require ordinary discrete treatments.')
    if mcf_.p_cfg.cluster_std:
        raise NotImplementedError('Observed-outcome policies currently require independent '
                                  'observations; clustered inference is not implemented.')
    if mcf_.gen_cfg.weighted or mcf_.p_cfg.choice_based_sampling:
        raise NotImplementedError('Observed-outcome policies do not support sampling weights '
                                  'or choice-based sampling.')
    if mcf_.lc_cfg.yes and not mcf_.lc_cfg.uncenter_po:
        raise ValueError('Observed-outcome policies require original outcome levels; enable '
                         'lc_uncenter_po or disable local centering before training.')
    if len(observed_policy_masks) != n_pred or len(observed_outcomes) != n_pred:
        raise ValueError('Observed outcomes and masks must match the prediction rows by position.')
    if observed_policy_masks.shape[1] == 0:
        raise ValueError('observed_policy_masks must contain at least one policy.')
    masks = {}
    for name in observed_policy_masks.columns:
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Observed policy names must be nonempty strings.')
        name_lower = name.casefold()
        if name_lower in masks:
            raise ValueError('Observed policy names must be unique ignoring case.')
        column = observed_policy_masks[name]
        if not isinstance(column, pd.Series) or not pd.api.types.is_bool_dtype(column.dtype):
            raise ValueError('Observed policy masks must have Boolean columns.')
        if column.isna().any():
            raise ValueError('Observed policy masks must not contain missing values.')
        mask = column.to_numpy(dtype=bool, copy=True)
        if name_lower not in model_names and not mask.all():
            raise ValueError(f'Policy {name!r} needs a modeled allocation on every unmasked row.')
        masks[name_lower] = mask
    if any(not isinstance(name, str) for name in observed_outcomes.columns):
        raise ValueError('Observed outcome columns must be outcome names.')
    outcome_names = [name[:-3] if name in (mcf_.var_cfg.y_name_lc or ()) else name
                     for name in mcf_.var_cfg.y_name]
    if [name.casefold() for name in observed_outcomes.columns] != outcome_names:
        raise ValueError(f'Observed outcome columns must be {outcome_names} in that order, '
                         'with original-scale values.')
    try:
        values = observed_outcomes.to_numpy(dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError('Observed outcomes must be numeric.') from exc
    used = np.any(np.column_stack(list(masks.values())), axis=1)
    if not np.isfinite(values[used]).all():
        raise ValueError('Observed outcomes must be finite on every row used by a policy.')
    return values, masks


def prepare_allocation_probabilities(mcf_: 'ModifiedCausalForest',
                                     allocation_probabilities: dict[str, DataFrame] | None,
                                     n_pred: int,
                                     ) -> dict[str, NDArray[np.float64]]:
    """Validate probability inputs before any prediction rows can be removed."""
    if allocation_probabilities is None:
        return {}
    if not isinstance(allocation_probabilities, dict):
        raise TypeError('allocation_probabilities must be a dictionary of named DataFrames.')
    if allocation_probabilities and mcf_.gen_tv_cfg.yes:
        raise NotImplementedError('Probability policies do not yet support treatment versions.')
    if allocation_probabilities and mcf_.gen_cfg.d_type != 'discrete':
        raise NotImplementedError('Probability policies require discrete treatments.')
    result = {}
    treatment_codes = list(mcf_.gen_cfg.d_values)
    for name, frame in allocation_probabilities.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Each probability policy must have a nonempty string name.')
        name_lower = name.casefold()
        if name_lower in result:
            raise ValueError('Probability policy names must be unique ignoring case.')
        if not isinstance(frame, DataFrame):
            raise TypeError(f'Probability policy {name!r} must be a DataFrame.')
        if len(frame) != n_pred:
            raise ValueError(f'Probability policy {name!r} must have {n_pred} rows in input order.')
        if frame.columns.tolist() != treatment_codes:
            raise ValueError(f'Probability policy {name!r} must have treatment columns '
                             f'{treatment_codes} in exactly that order.')
        try:
            values = frame.to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            message = f'Probability policy {name!r} must contain numeric probabilities.'
            raise ValueError(message) from exc
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f'Probability policy {name!r} must be finite and nonnegative.')
        sums = values.sum(axis=1)
        if not np.allclose(sums, 1.0, rtol=0, atol=mcf_.int_cfg.sum_tol):
            raise ValueError(f'Probabilities for policy {name!r} must sum to one in every row.')
        # Remove harmless floating-point deviations after the unit-sum check.
        result[name_lower] = values / sums[:, None]
    return result


def check_allocation_names(alloc_names: list[str],
                           data_names: list[str],
                           position_name: str,
                           ) -> None:
    """Protect policy outputs and the temporary position column from name collisions."""
    if any(not isinstance(name, str) or not name.strip() for name in alloc_names):
        raise ValueError('Allocation names must be nonempty strings.')
    if len(set(alloc_names)) != len(alloc_names):
        raise ValueError('Deterministic and probability policy names must be unique ignoring case.')
    collisions = set(alloc_names).intersection([*data_names, position_name])
    if collisions:
        raise ValueError(f'Allocation names conflict with prediction data: {sorted(collisions)}.')
    output_names = [*alloc_names]
    for index, name in enumerate(alloc_names):
        output_names.extend(name + '_m_' + other for other in alloc_names[index + 1:])
    if len(output_names) != len(set(output_names)):
        raise ValueError('Allocation names conflict with names of pairwise policy differences.')


def _sparse_policy_weights(forest: sparse.csr_array | sparse.csr_matrix,
                           shares: NDArray[np.float64],
                           required: NDArray[np.bool_],
                           treatment: int,
                           result: NDArray[np.float64], int_cfg: 'IntCfg', *,
                           native_normalization: bool,
                           ) -> None:
    """Pool policy shares over sparse forest rows, with bounded row and nonzero counts."""
    forest = forest.tocsr(copy=False)
    start = 0
    while start < len(shares):
        # A single unusually wide row forms its own block.
        entry_limit = int(forest.indptr[start]) + 262144
        stop = int(np.searchsorted(forest.indptr, entry_limit, side='right')) - 1
        stop = min(max(start + 1, stop), start + 16384, len(shares))
        rows = np.flatnonzero(required[start:stop]) + start
        start = stop
        if not rows.size:
            continue
        block = forest[rows, :]
        if not block.has_canonical_format:
            block.sum_duplicates()
        lengths = np.diff(block.indptr)
        if native_normalization or np.any(block.data < 0):
            # Keep native precision for deterministic policies and sum signed rows in
            # their original order so cancellation cannot change the normalisation.
            sum_dtype = None if native_normalization else np.float64
            sums = np.array([block.data[left:right].sum(dtype=sum_dtype) for left, right in
                             zip(block.indptr[:-1], block.indptr[1:])])
        else:
            sums = np.zeros(len(rows), dtype=np.float64)
            nonempty = lengths > 0
            sums[nonempty] = np.add.reduceat(block.data, block.indptr[:-1][nonempty],
                                             dtype=np.float64)
        invalid = (sums <= int_cfg.zero_tol) | ~np.isfinite(sums)
        if invalid.any():
            raise RuntimeError(f'Empty treatment weights for prediction row {rows[invalid][0]}, '
                               f'treatment position {treatment}.')
        rescale = (sums <= 1 - int_cfg.sum_tol) | (sums >= 1 + int_cfg.sum_tol)
        if native_normalization and rescale.any():
            factors = np.ones_like(sums, dtype=np.result_type(sums.dtype, np.float32))
            np.divide(1, sums, out=factors, where=rescale)
            block.data = block.data * np.repeat(factors, lengths)
        elif not native_normalization:
            block = block.astype(np.float64, copy=False)
            if rescale.any():
                divisors = np.where(rescale, sums, 1.0)
                block.data /= np.repeat(divisors, lengths)
        result += (block.T @ shares[rows]).T


def _list_policy_weights(forest: Sequence[Sequence[Sequence[NDArray[Any]]]],
                         shares: NDArray[np.float64], required: NDArray[np.bool_],
                         treatment: int, result: NDArray[np.float64], int_cfg: 'IntCfg', *,
                         native_normalization: bool,
                         ) -> None:
    """Accumulate only the listed donor entries for each active policy."""
    for row in np.flatnonzero(required):
        indices, values = forest[row][treatment]
        values = np.asarray(values, dtype=None if native_normalization else np.float64)
        total = values.sum()
        if not np.isfinite(total) or total <= int_cfg.zero_tol:
            raise RuntimeError(f'Empty treatment weights for prediction row {row}, '
                               f'treatment position {treatment}.')
        if not (1 - int_cfg.sum_tol) < total < (1 + int_cfg.sum_tol):
            values = values / total
        for policy in np.flatnonzero(shares[row]):
            result[policy, indices] += shares[row, policy] * values


def allocation_weights(mcf_: 'ModifiedCausalForest',
                       weights_dic: dict[str, Any],
                       deterministic: NDArray[np.int32],
                       deterministic_names: list[str],
                       probabilities: dict[str, NDArray[np.float64]],
                       alloc_names: list[str],
                       n_pred: int, *,
                       observed_policy_masks: dict[str, NDArray[np.bool_]] | None = None,
                       native_normalization: bool = False,
                       ) -> NDArray[np.float64]:
    """Pool policy weights, optionally correcting each treatment before pooling.

    For policy a and treatment d, average transformed prediction features using
    the policy probabilities q_ad(X). Adjust that treatment's aggregate outcome
    weights at this target, preserving its population mass before pooling.
    """
    n_y = len(weights_dic['y_dat_np'])
    no_treat = len(mcf_.gen_cfg.d_values)
    no_alloc = len(alloc_names)
    int_cfg, p_ba_cfg = mcf_.int_cfg, mcf_.p_ba_cfg
    masks = observed_policy_masks or {}
    modeled = np.ones(n_pred, dtype=bool)
    if masks and all(name in masks for name in alloc_names):
        modeled.fill(False)
        for name in alloc_names:
            modeled |= ~masks[name]
    weights = weights_dic['weights']
    result = np.zeros((no_alloc, n_y), dtype=np.float64)
    pooled = np.empty_like(result) if p_ba_cfg.yes else result
    ba_data = mcf_ba.get_ba_data_prediction(weights_dic, p_ba_cfg) if p_ba_cfg.yes else None
    for treat_idx in range(no_treat):
        shares = np.zeros((n_pred, no_alloc), dtype=np.float64)
        for alloc_idx, name in enumerate(alloc_names):
            if name in probabilities:
                shares[:, alloc_idx] = probabilities[name][:, treat_idx]
            elif name in deterministic_names:
                column = deterministic_names.index(name)
                shares[:, alloc_idx] = deterministic[:, column] == treat_idx
            if name in masks:
                shares[masks[name], alloc_idx] = 0.0
        required = modeled if p_ba_cfg.yes else np.any(shares, axis=1)
        if not required.any():
            continue
        if p_ba_cfg.yes:
            pooled.fill(0.0)
        if int_cfg.weight_as_sparse:
            _sparse_policy_weights(weights[treat_idx], shares, required, treat_idx, pooled,
                                   int_cfg, native_normalization=native_normalization)
        else:
            _list_policy_weights(weights, shares, required, treat_idx, pooled,
                                 int_cfg, native_normalization=native_normalization)
        if p_ba_cfg.yes:
            for alloc_idx in range(no_alloc):
                policy_share = shares[:, alloc_idx]
                mass = policy_share.sum()
                if mass <= int_cfg.zero_tol:
                    continue
                ba_target = mcf_ba.target_ba_data(ba_data, weights=policy_share)
                adjusted = mcf_ba.bias_correction_wregr(pooled[alloc_idx] / mass,
                                                        weights_dic['y_dat_np'][:, 0], ba_target,
                                                        int_dtype=np.float64, out_dtype=np.float32,
                                                        pos_weights_only=p_ba_cfg.pos_weights_only,
                                                        zero_tol=int_cfg.zero_tol,
                                                        ridge=p_ba_cfg.ridge, cv_k=p_ba_cfg.cv_k,
                                                        treatment_index=treat_idx)
                pooled[alloc_idx] = adjusted * mass
            result += pooled
    return result


def modeled_policy_values(mcf_: 'ModifiedCausalForest',
                          data_df: DataFrame,
                          weights_dic: dict[str, Any],
                          alloc_names: list[str],
                          probabilities: dict[str, NDArray[np.float64]],
                          observed_masks: dict[str, NDArray[np.bool_]],
                          ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str], str]:
    """Estimate modeled policy components, retaining their partial population masses."""
    int_cfg, p_cfg = mcf_.int_cfg, mcf_.p_cfg
    n_pred, no_alloc = len(data_df), len(alloc_names)
    deterministic_names = [name for name in alloc_names
                           if name not in probabilities and name in data_df.columns]
    deterministic = np.int32(np.round(data_df[deterministic_names].to_numpy()))
    weights = allocation_weights(mcf_, weights_dic, deterministic, deterministic_names,
                                 probabilities, alloc_names, n_pred,
                                 observed_policy_masks=observed_masks)
    weights /= n_pred
    shares = np.array([1 - observed_masks[name].mean() if name in observed_masks else 1.0
                       for name in alloc_names])
    for index, share in enumerate(shares):
        if share == 0:
            weights[index] = 0.0
            continue
        total = weights[index].sum()
        if not np.isfinite(total) or abs(total) <= int_cfg.zero_tol:
            raise RuntimeError(f'Modeled weights for policy {alloc_names[index]!r} have no mass.')
        normalized = weights[index] / share
        if p_cfg.max_weight_share < 1:
            capped = mcf_gp.bound_norm_weights(normalized,
                                               max_weight_share=p_cfg.max_weight_share,
                                               zero_tol=int_cfg.zero_tol,
                                               sum_tol=int_cfg.sum_tol,
                                               negative_weights_possible=mcf_.p_ba_cfg.yes)
            normalized = capped[0]
        weights[index] = normalized * share
    residuals = get_ba_residuals(weights_dic, mcf_.p_ba_cfg, bootstrap=p_cfg.se_boot_ate,
                                se_yes=bool(np.any(shares > 0)))
    outcomes = np.asarray(weights_dic['y_dat_np'])
    no_out = outcomes.shape[1]
    no_rows = no_alloc * (no_alloc + 1) // 2
    values, variances = np.zeros((no_rows, no_out)), np.zeros((no_rows, no_out))
    names = list(alloc_names)
    for index, share in enumerate(shares):
        if share == 0:
            continue
        for out_idx in range(no_out):
            result = mcf_est.weight_var(weights[index] / share, outcomes[:, out_idx], None, p_cfg,
                                        bootstrap=p_cfg.se_boot_ate, keep_all=int_cfg.keep_w0,
                                        normalize=True, zero_tol=int_cfg.zero_tol,
                                        auxiliary_residuals=residuals is not None,
                                        keep_point_weights=mcf_.p_ba_cfg.yes,
                                        residual_dat=(None if residuals is None
                                                      else residuals[:, out_idx]),
                                        sum_tol=int_cfg.sum_tol, seed=123345, min_obs=5)
            values[index, out_idx] = share * result[0]
            variances[index, out_idx] = share**2 * result[1]
    row = no_alloc
    for first, first_name in enumerate(alloc_names):
        for second in range(first + 1, no_alloc):
            names.append(first_name + '_m_' + alloc_names[second])
            values[row] = values[first] - values[second]
            if shares[first] == 0 or shares[second] == 0:
                variances[row] = variances[first] + variances[second]
            elif np.array_equal(weights[first], weights[second]):
                variances[row] = 0.0
            else:
                for out_idx in range(no_out):
                    result = mcf_est.weight_var(weights[first] - weights[second],
                                                outcomes[:, out_idx], None, p_cfg,
                                                bootstrap=p_cfg.se_boot_ate,
                                                keep_all=int_cfg.keep_w0, normalize=False,
                                                w_reference=weights[second],
                                                auxiliary_residuals=residuals is not None,
                                                keep_point_weights=mcf_.p_ba_cfg.yes,
                                                residual_dat=(None if residuals is None
                                                              else residuals[:, out_idx]),
                                                zero_tol=int_cfg.zero_tol,
                                                sum_tol=int_cfg.sum_tol, seed=123345, min_obs=5)
                    variances[row, out_idx] = result[1]
            row += 1
    return values, variances, names, ''


def observed_policy_values(observed_y: NDArray[np.float64],
                           observed_masks: dict[str, NDArray[np.bool_]],
                           alloc_names: list[str],
                           y_pred_lc: DataFrame | pd.Series | int,
                           ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Add observed values, partial LC restoration and joint residual-based variances.

    Outcomes are independent of the forest-training sample, conditional on target X.
    The same outcome-specific residual proxy is used for every policy, so contrasts
    cancel common observed contributions exactly. LC predictions, when available,
    supply the conditional outcome mean; otherwise sample centering is the proxy.
    Centering uses all finite supplied target outcomes, independent of policy masks.
    HC1 accounts for residual centering; LC estimation uncertainty remains omitted.
    """
    n_pred, no_out = observed_y.shape
    no_alloc = len(alloc_names)
    mask = np.array([observed_masks.get(name, np.zeros(n_pred, dtype=bool))
                     for name in alloc_names])
    weights = mask.astype(float) / n_pred
    lc_predictions = (y_pred_lc.to_numpy().reshape(n_pred, no_out)
                      if isinstance(y_pred_lc, (DataFrame, pd.Series))
                      else np.zeros((n_pred, no_out)))
    no_rows = no_alloc * (no_alloc + 1) // 2
    values, variances = np.zeros((no_rows, no_out)), np.zeros((no_rows, no_out))
    for out_idx in range(no_out):
        observed = observed_y[:, out_idx]
        finite = np.isfinite(observed)
        safe_observed = np.where(finite, observed, 0.0)
        values[:no_alloc, out_idx] = (weights @ safe_observed
                                      + (~mask).astype(float) @ lc_predictions[:, out_idx] / n_pred)
        residual = np.zeros(n_pred)
        count = int(finite.sum())
        if count >= 2:
            residual[finite] = observed[finite] - lc_predictions[finite, out_idx]
            residual[finite] -= residual[finite].mean()
            residual_squared = residual**2 * count / (count - 1)
            variances[:no_alloc, out_idx] = weights**2 @ residual_squared
        else:
            residual_squared = np.zeros(n_pred)
            variances[:no_alloc, out_idx] = np.where(mask.any(axis=1), np.nan, 0.0)
        row = no_alloc
        for first in range(no_alloc):
            for second in range(first + 1, no_alloc):
                difference = weights[first] - weights[second]
                values[row, out_idx] = values[first, out_idx] - values[second, out_idx]
                if not np.any(difference):
                    variances[row, out_idx] = 0.0
                elif count >= 2:
                    variances[row, out_idx] = difference**2 @ residual_squared
                else:
                    variances[row, out_idx] = np.nan
                row += 1
    return values, variances


def alloc_est(mcf_: 'ModifiedCausalForest',
              data_df: DataFrame,
              weights_dic: dict,
              alloc_names: list[str] | None = None, *,
              allocation_probabilities: dict[str, NDArray[np.float64]] | None = None,
              observed_policy_masks: dict[str, NDArray[np.bool_]] | None = None,
              ) -> tuple[NDArray[Any], NDArray[Any], list[str], str]:
    """Estimate values of allocations & their SE using scores & IATEs.

    Parameters
    ----------
    mcf_ : mcf object.
    data_df : DataFrame. Prediction data.
    weights_dic : Dict.
              Contains weights and numpy data.
    alloc_names : List of strings or None, optional
              Names of all policies, in output order. Deterministic policies are in data_df.
    allocation_probabilities : Dictionary or None, optional
              Validated probability arrays for retained rows, keyed by their policy names.

    Returns
    -------
    allocations_np : Numpy array. Value of evaluations.
    allocations_var_np : Numpy array. Variance value of evaluations.
    effect_list : List of strings with name of effects (same order as ATE)

    """
    if observed_policy_masks:
        return modeled_policy_values(mcf_, data_df, weights_dic, alloc_names,
                                     allocation_probabilities or {}, observed_policy_masks)
    txt = ''
    int_cfg = mcf_.int_cfg
    p_ba_yes = mcf_.p_ba_cfg.yes
    # Training data
    y_dat = weights_dic['y_dat_np']

    if mcf_.gen_cfg.d_type == 'continuous':
        raise NotImplementedError('Evaluation of allocations is only available'
                                  'for discrete treatments.'
                                  )
    if mcf_.p_cfg.choice_based_sampling:
        raise NotImplementedError('Evaluation of allocations is NOT available'
                                  'for choice based sampling.'
                                  )
    if mcf_.gen_cfg.weighted:
        raise NotImplementedError('Evaluation of allocations is NOT available'
                                  'for weighted sampling.'
                                  )

    probabilities = allocation_probabilities or {}
    if probabilities and mcf_.gen_tv_cfg.yes:
        raise NotImplementedError('Probability policies do not yet support treatment versions.')
    deterministic_names = [name for name in alloc_names if name not in probabilities]
    d_alloc_np = np.int32(np.round(data_df[deterministic_names].to_numpy()))
    no_of_alloc = len(alloc_names)

    n_p, no_of_out = len(data_df), len(mcf_.var_cfg.y_name)

    # Step 1: Aggregate weights
    if mcf_.gen_cfg.with_output and mcf_.gen_cfg.verbose:
        print('\n\nComputing values of allocations')

    # Compute weights for each alloc
    if mcf_.gen_tv_cfg.yes:
        w_alloc, txt_versions = mcf_alloc_tv.version_allocation_weights(
            mcf_, data_df, weights_dic, alloc_names)
        txt += txt_versions
    else:
        w_alloc = allocation_weights(mcf_, weights_dic, d_alloc_np, deterministic_names,
                                     probabilities, alloc_names, n_p,
                                     native_normalization=not (probabilities or p_ba_yes))

    # Step 2: Get allocations
    # Step 2.1: Check and normalize weights
    sumw = np.sum(w_alloc, axis=1)
    w_alloc /= n_p
    for alloc_idx in range(no_of_alloc):
        if -int_cfg.sum_tol < sumw[alloc_idx] < int_cfg.sum_tol:
            if mcf_.gen_cfg.with_output:
                txt += (f'\nAloc name: {alloc_names[alloc_idx]}) '
                        f'\nAllocation weights: {w_alloc[alloc_idx, :]}'
                        'Weights are all zero. Not good. Redo statistic without this variable.'
                        ' \nOr try to use more bootstraps.'
                        ' \nOr Sample may be too small.'
                        )
                mcf_ps.print_mcf(mcf_.gen_cfg, txt, summary=True)
                raise RuntimeError(txt)

        if mcf_.p_cfg.max_weight_share < 1:
            w_alloc[alloc_idx, :], _, share = mcf_gp.bound_norm_weights(
                 w_alloc[alloc_idx, :],
                 max_weight_share=mcf_.p_cfg.max_weight_share, zero_tol=int_cfg.zero_tol,
                 sum_tol=int_cfg.sum_tol,
                 negative_weights_possible=p_ba_yes or mcf_.gen_tv_cfg.yes,
                 )
            if mcf_.gen_cfg.with_output:
                txt += ('\nShare of weights censored at'
                        f'{mcf_.p_cfg.max_weight_share*100:8.3f}%: '
                        f'{share*100:8.3f}%  Alloc type: {alloc_idx:2} '
                        )

        if mcf_.gen_tv_cfg.yes:
            total = np.sum(w_alloc[alloc_idx, :])
            if not np.isfinite(total) or abs(total) <= int_cfg.sum_tol:
                raise RuntimeError('Treatment-version allocation weights have zero or nonfinite '
                                   'total mass after weight capping.')

    cl_dat = weights_dic['cl_dat_np'] if mcf_.p_cfg.cluster_std else None

    residuals = get_ba_residuals(weights_dic, mcf_.p_ba_cfg,
                                bootstrap=mcf_.p_cfg.se_boot_ate)
    # Step 2.2 Compute welfares and their variance for the allocations
    welfare_level = np.zeros((no_of_alloc, no_of_out))
    welfare_level_var = np.empty_like(welfare_level)
    for alloc_idx in range(no_of_alloc):
        for out_idx in range(no_of_out):
            ret = mcf_est.weight_var(
                w_alloc[alloc_idx, :], y_dat[:, out_idx],
                cl_dat, mcf_.p_cfg,
                auxiliary_residuals=residuals is not None,
                keep_point_weights=mcf_.p_ba_cfg.yes,
                residual_dat=None if residuals is None else residuals[:, out_idx],
                bootstrap=mcf_.p_cfg.se_boot_ate,
                keep_all=int_cfg.keep_w0,
                se_yes=True,
                normalize=True,
                zero_tol=int_cfg.zero_tol, sum_tol = int_cfg.sum_tol,
                seed=123345, min_obs=5,
                )
            welfare_level[alloc_idx, out_idx] = ret[0]
            welfare_level_var[alloc_idx, out_idx] = ret[1]

    # Step 2.3 Compute difference of welfare & their variance
    no_of_alloc_diff = np.int32(np.round(no_of_alloc * (no_of_alloc - 1) / 2))
    welfare_diff = np.zeros((no_of_alloc_diff, no_of_out))
    welfare_diff_var = np.empty_like(welfare_diff)
    alloc_diff_idx = 0
    alloc_diff_names = []
    for alloc1_idx, alloc1_name in enumerate(alloc_names):
        if alloc1_idx == no_of_alloc - 1:
            break
        alloc2_names = alloc_names[alloc1_idx+1:]
        for alloc2_idx, alloc2_name in enumerate(alloc2_names, start=alloc1_idx + 1):
            alloc_diff_names.append(alloc1_name + '_m_' + alloc2_name)
            for out_idx in range(no_of_out):
                w_ref = w_alloc[alloc2_idx, :]
                ret = mcf_est.weight_var(
                    w_alloc[alloc1_idx, :] - w_alloc[alloc2_idx, :],
                    y_dat[:, out_idx],
                    cl_dat, mcf_.p_cfg,
                    auxiliary_residuals=residuals is not None,
                    keep_point_weights=mcf_.p_ba_cfg.yes,
                    residual_dat=None if residuals is None else residuals[:, out_idx],
                    bootstrap=mcf_.p_cfg.se_boot_ate,
                    keep_all=int_cfg.keep_w0,
                    se_yes=True,
                    normalize=False,
                    w_reference=w_ref, unit_reference=True,
                    zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol,
                    seed=123345, min_obs=5,
                    )
                welfare_diff[alloc_diff_idx, out_idx] = ret[0]
                welfare_diff_var[alloc_diff_idx, out_idx] = ret[1]

            alloc_diff_idx += 1

    all_names = [*alloc_names, *alloc_diff_names]
    welfare = np.concatenate((welfare_level, welfare_diff))
    welfare_var = np.concatenate((welfare_level_var, welfare_diff_var))

    return welfare, welfare_var, all_names, txt


def alloc_effects_print(mcf_: 'ModifiedCausalForest',
                        w_alloc_np: NDArray[Any],
                        w_alloc_var_np: NDArray[Any],
                        y_pred_lc: NDArray[Any],
                        obs: int, *,
                        alloc_names: list[str] | None = None,
                        alloc_single_names: list[str] | None = None,
                        report_tables: list[tuple[str, pd.DataFrame, str]] | None = None,
                        restore_levels: bool = True,
                        ) -> tuple[DataFrame, str]:
    """Restore outcome levels, format allocation results and optionally print them."""
    txt = ''
    if isinstance(y_pred_lc, (pd.Series, pd.DataFrame)):
        lc_yes, y_pred_lc_avg = True, np.mean(y_pred_lc, axis=0)
    else:
        lc_yes, y_pred_lc_avg = False, 0

    if lc_yes and restore_levels:
        w_alloc_np = w_alloc_np.copy()
        for out_idx in range(len(mcf_.var_cfg.y_name)):
            w_alloc_np[:len(alloc_single_names), out_idx] += y_pred_lc_avg.iloc[out_idx]

    if mcf_.gen_cfg.with_output:
        txt += '\n' * 2 + '=' * 100
        txt += '\nEffects of Allocations Estimation \n' + '-' * 100 + '\n'
        txt += 'Average Outcomes'
        txt += '\n' + '-' * 100
        if mcf_.p_cfg.se_boot_ate > 1:
            bootstrap_title = ('\nBootstrap standard errors with ' if restore_levels
                               else '\nModeled-component bootstrap standard errors with ')
            txt += bootstrap_title + f'{mcf_.p_cfg.se_boot_ate:<6} replications'
        for out_idx, out_name in enumerate(mcf_.var_cfg.y_name):
            out_name_txt = out_name[:-3] if lc_yes else out_name
            txt += '\nOutcome variable: ' + out_name_txt

            txt += '\n' + '- ' * 50
            txt += '\n    Outcomes of different allocations'

            stderr, t_val, p_val = mcf_est.compute_inference(w_alloc_np[:, out_idx],
                                                             w_alloc_var_np[:, out_idx]
                                                             )
            report_rows = [] if report_tables is not None else None
            txt += mcf_ps.print_effect(w_alloc_np[:, out_idx],  # Effect
                                       stderr,
                                       t_val,
                                       p_val,
                                       alloc_names,
                                       no_comparison=True,
                                       report_rows=report_rows,
                                       )

            add_txt = (f'\nNumber of observations used for these calculations: {obs}.'
                       '\nThere could be small differences in standard '
                       'errors compared to all-in-1-allocations, \ndue to '
                       'differences in computation.'
                       '\nNote that cross-fitting and efficient estimation of '
                       'IATEs (if used) is not accounted for.'
                       )
            if mcf_.gen_tv_cfg.yes:
                add_txt += ('\nPolicy standard errors use the final allocation weights '
                            'including overlap between rules.')
                if (mcf_.p_ba_cfg.yes and mcf_.p_ba_cfg.se_method == 'residual'
                        and mcf_.p_cfg.se_boot_ate < 2):
                    add_txt += (' Analytic variances multiply these weights by the '
                                'auxiliary residual for each donor under its observed version.')
            if not restore_levels:
                residual_source = ('centered local-centering residuals' if lc_yes
                                   else 'sample-centered observed outcomes')
                add_txt += ('\nModeled-component SEs use the usual MCF method. Observed-outcome '
                            'contributions use analytic HC1 variances based on '
                            f'{residual_source}, including when forest SEs use bootstrap. '
                            'Residual centering uses all finite supplied prediction outcomes. '
                            'Training and prediction outcome contributions are combined under '
                            'their conditional independence given prediction covariates. '
                            'Joint policy differences cancel shared observed contributions. '
                            'No separate local-centering estimation or prediction-covariate '
                            'sampling uncertainty is included.')
            se_info = mcf_ps.print_se_info(mcf_.p_cfg.cluster_std,
                                            mcf_.p_cfg.se_boot_ate,
                                            additional_info=add_txt,
                                            )
            txt += se_info
            if report_tables is not None:
                table_df = pd.DataFrame([values for _, values in report_rows],
                                        index=[label for label, _ in report_rows],
                                        columns=['Estimate', 'SE', 't-value', 'p-value', 'Sig.'])
                note = ' '.join(se_info.replace('-' * 100, '').split())
                report_tables.append((out_name_txt, table_df, note))
        txt += '\n' + '-' * 100
        mcf_ps.print_mcf(mcf_.gen_cfg, txt, summary=True, non_summary=True)

    # Fill dataframe to return information about estimation
    row_names = ('est', 'var',)
    cols = len(mcf_.var_cfg.y_name) * len(alloc_names)
    rows = len(row_names)
    alloc_np = np.zeros((rows, cols))
    idx = 0
    col_names = []
    for out_idx, out_name in enumerate(mcf_.var_cfg.y_name):
        for alloc_idx, alloc in enumerate(alloc_names):
            col_names.append(out_name + '_' + alloc)
            alloc_np[0, idx] = w_alloc_np[alloc_idx, out_idx]
            alloc_np[1, idx] = w_alloc_var_np[alloc_idx, out_idx]
            idx += 1
    alloc_df = pd.DataFrame(data=alloc_np, index=row_names, columns=col_names)

    return alloc_df, txt


def basic_data_compability_diff_allocations(self: 'ModifiedCausalForest',
                                            data_df: DataFrame,
                                            allocations_df: DataFrame | None,
                                            ) -> DataFrame:
    """Perform basic data consistency checks and merge dataframes."""
    if allocations_df is None:
        return data_df

    if len(data_df) != len(allocations_df):
        raise ValueError(f'Length of DataFrame containing features ({len(data_df)}) and '
                         f'DataFrame containing allocations {len(allocations_df)} must be the same.'
                         )
    if self.gen_tv_cfg.yes:
        try:
            values = allocations_df.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError('Version allocations must contain integer treatment codes.') from exc
        if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
            raise ValueError('Version allocations must contain finite integer treatment codes.')
        d_values = range(self.gen_tv_cfg.no_of_treat_all)
        unique_values_all = set(values.ravel())
    else:
        unique_values_all = set(np.unique(allocations_df.values.ravel()))
        _, d_values, _ = mcf_data.get_treat_info(self)
    if not unique_values_all.issubset(set(d_values)):
        diff = unique_values_all.difference(set(d_values))
        raise ValueError(f'Treatment values in specified allocations {unique_values_all} '
                         'must be contained in treatment values used in training '
                         f'{set(d_values)}. The following values were not used in training: {diff}'
                         )
    alloc_names = allocations_df.columns
    if min(d_values) != 0:
        for name in alloc_names:
            allocations_df[name] -= min(d_values)

    data_both_df = pd.concat((data_df.reset_index(drop=True),
                              allocations_df.reset_index(drop=True)),
                             axis=1,
                             )
    return data_both_df
