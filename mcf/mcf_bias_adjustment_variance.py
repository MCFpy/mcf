"""Prepare reusable construction-sample residuals for bias-adjusted inference."""
from copy import copy
from time import perf_counter
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf import mcf_bias_adjustment as mcf_ba
from mcf.mcf_data import get_treat_info
from mcf.mcf_general import offset_column
from mcf.mcf_init_values_cfg import analytic_residual_requested, POOLED_BA_RESIDUAL_ERROR
from mcf.mcf_print_stats import print_mcf

if TYPE_CHECKING:
    from mcf.mcf_bias_adjustment import BaFeatureMap
    from mcf.mcf_init_predict import PBiasAdjustmentCfg
    from mcf.mcf_main import ModifiedCausalForest


def get_ba_residuals(weights_dic: dict[str, Any],
                     p_ba_cfg: 'PBiasAdjustmentCfg', *,
                     bootstrap: int | bool = 0,
                     se_yes: bool = True,
                     ) -> NDArray[np.float32] | None:
    """Select an active analytic cache without silently changing variance methods."""
    if (not se_yes or (bootstrap or 0) >= 2 or not p_ba_cfg.yes
            or getattr(p_ba_cfg, 'se_method', 'weight') != 'residual'):
        return None
    if weights_dic.get('ba_residuals_need_versions'):
        raise ValueError(POOLED_BA_RESIDUAL_ERROR)
    residuals = weights_dic.get('ba_residuals')
    if residuals is None:
        raise ValueError('Retrain with p_ba_se_method=\'residual\' and analytic standard '
                         'errors enabled to prepare bias-adjustment residuals.')
    outcome = weights_dic.get('y_dat_np')
    if residuals.ndim != 2 or (outcome is not None and residuals.shape != outcome.shape):
        raise ValueError('Bias-adjustment residuals do not match the saved outcome rows '
                         'and columns. Retrain the estimator.')
    return residuals


def prepare_ba_residuals(mcf_: 'ModifiedCausalForest',
                         train_df: pd.DataFrame,
                         outcome_df: pd.DataFrame,
                         feature_map: 'BaFeatureMap',
                         prognostic_scores: NDArray[Any] | None, *,
                         relative_prog_score: bool = False,
                         ) -> tuple[NDArray[np.float32] | None, dict[str, Any]]:
    """Compute each observed-treatment residual once, using predictions learnt on A.

    Existing unstandardised prognostic predictions are reused for their outcome.
    Additional outcome models are temporary and never enter retained worker data.
    Raw residuals also equal centred-outcome residuals when the same local-centre
    predictor is subtracted from the outcome and its treatment-specific prediction.
    """
    if not analytic_residual_requested(mcf_):
        return None, {}
    started = perf_counter()
    var_cfg = mcf_.var_cfg
    outcome_names = list(var_cfg.y_name)
    if mcf_.lc_cfg.yes:
        raw_names = {lc_name: ey_name.removesuffix('_Ey_x')
                     for lc_name, ey_name in zip(var_cfg.y_name_lc, var_cfg.y_name_ey_x)}
        outcome_names = [raw_names.get(name, name) for name in outcome_names]
    score_outcome = (var_cfg.y_tree_name_unc if mcf_.lc_cfg.yes
                     else var_cfg.y_tree_name)[0]
    info: dict[str, Any] = {'outcomes': outcome_names, 'reused_outcomes': [],
                            'fitted_outcomes': [], 'observations': len(outcome_df)}
    tv_cfg = mcf_.gen_tv_cfg
    if tv_cfg.yes and any(len(labels) > 1 for labels in tv_cfg.d_dict['sub_treat']):
        # Each cell has its own observed outcome law. Predict only the donors in that cell.
        names = list(var_cfg.d_name[:2])
        train_groups = train_df.groupby(names, sort=False, observed=True).indices
        donor_groups = outcome_df.groupby(names, sort=False, observed=True).indices
        main_values = tv_cfg.d_dict['main_treat']
        versions = dict(zip(main_values, tv_cfg.d_dict['sub_treat'], strict=True))
        main_columns = {value: col for col, value in enumerate(mcf_.gen_cfg.d_values)}
        residuals = np.empty((len(outcome_df), len(outcome_names)), dtype=np.float32)
        cell = copy(mcf_)
        cell.gen_cfg = copy(mcf_.gen_cfg)
        cell.gen_cfg.no_of_treat = 1
        for pair, rows in donor_groups.items():
            if pair not in train_groups:
                raise ValueError(f'No construction-sample outcomes for treatment/version {pair}.')
            main = pair[0]
            cell.gen_cfg.d_values = [main]
            scores = None
            if len(versions[main]) == 1 and prognostic_scores is not None:
                col = main_columns[main]
                scores = prognostic_scores[rows, col:col + 1]
            residuals[rows] = _observed_residuals(
                cell, train_df.iloc[train_groups[pair]], outcome_df.iloc[rows], feature_map,
                outcome_names, score_outcome, scores, relative_prog_score, info)
        info['version_cells'] = len(donor_groups)
    else:
        residuals = _observed_residuals(mcf_, train_df, outcome_df, feature_map, outcome_names,
                                        score_outcome, prognostic_scores, relative_prog_score, info)
    if not np.all(np.isfinite(residuals)):
        raise ValueError('Bias-adjustment inference requires finite outcome residuals.')
    info['seconds'] = perf_counter() - started
    info['bytes'] = residuals.nbytes
    if mcf_.gen_cfg.with_output:
        print_mcf(mcf_.gen_cfg,
                  '\nPrepared auxiliary residuals for bias-adjustment standard errors: '
                  f'{len(outcome_names)} outcome(s), {len(info["reused_outcomes"])} reused '
                  f'prognostic model set(s), {len(info["fitted_outcomes"])} additional set(s).',
                  summary=False)
    return residuals, info


def _observed_residuals(mcf_: 'ModifiedCausalForest', train_df: pd.DataFrame,
                        outcome_df: pd.DataFrame, feature_map: 'BaFeatureMap',
                        outcome_names: list[str], score_outcome: str,
                        prognostic_scores: NDArray[Any] | None, relative_prog_score: bool,
                        info: dict[str, Any]) -> NDArray[np.float32]:
    """Fit each outcome on the construction sample and score its observed donor treatment."""
    d_name, d_values, _ = get_treat_info(mcf_)
    treatment = outcome_df[d_name[0]].to_numpy(dtype=np.float64)
    treatment_index = np.full(len(outcome_df), -1, dtype=np.intp)
    for index, value in enumerate(d_values):
        selected = np.isclose(treatment, value, atol=feature_map.zero_tol,
                              rtol=feature_map.zero_tol)
        treatment_index[selected] = index
    if np.any(treatment_index < 0):
        raise ValueError('An estimation treatment has no auxiliary outcome predictor.')
    residuals = np.empty((len(outcome_df), len(outcome_names)), dtype=np.float32)
    var_cfg = mcf_.var_cfg
    rows = np.arange(len(outcome_df))
    for column, name in enumerate(outcome_names):
        if name == score_outcome and prognostic_scores is not None:
            predictions = prognostic_scores
            origin = feature_map.prog_origin if relative_prog_score else 0
            info['reused_outcomes'].append(name)
        else:
            auxiliary = copy(mcf_)
            auxiliary.gen_cfg = copy(mcf_.gen_cfg)
            auxiliary.gen_cfg.with_output = False
            auxiliary.var_cfg = copy(var_cfg)
            auxiliary.var_cfg.y_tree_name = [name]
            auxiliary.var_cfg.y_tree_name_unc = [name]
            auxiliary.lc_cfg = copy(mcf_.lc_cfg)
            auxiliary.lc_cfg.yes = False
            temporary_map = mcf_ba.make_ba_feature_map(auxiliary)
            predictions, _ = mcf_ba.get_scores(
                auxiliary, train_df=train_df, predict_df=outcome_df,
                names_ordered=feature_map.ordered,
                names_unordered=list(feature_map.categories), use_prop_score=False,
                use_prog_score=True, cv_k=mcf_.p_ba_cfg.cv_k,
                estimator_name=mcf_.p_ba_cfg.estimator, feature_map=temporary_map,
                relative_prog_score=True)
            origin = temporary_map.prog_origin
            del auxiliary, temporary_map
            info['fitted_outcomes'].append(name)
        observed = outcome_df[name].to_numpy()
        if origin:
            observed = offset_column(observed, origin)
        residuals[:, column] = observed.astype(np.float64, copy=False) - predictions[
            rows, treatment_index]
    return residuals
