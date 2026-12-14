"""Calibrate bias-adjustment ridge penalties using construction observations only."""
from copy import copy
from time import perf_counter
from typing import Any, TYPE_CHECKING
from warnings import warn

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf import mcf_bias_adjustment as mcf_ba
from mcf import mcf_estimation_weighted_regression as mcf_ewr
from mcf.mcf_data import get_treat_info
from mcf.mcf_print_stats import print_mcf

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


_CALIBRATION_SHARE = 0.25
_CALIBRATION_MAX_PER_TREATMENT = 500
_MIN_CALIBRATION_OBSERVATIONS = 4
_FALLBACK_MULTIPLIER = 1e-3
_CALIBRATION_SEED = 9324577


def _calibration_rows(treatment: NDArray[np.floating],
                       treatment_values: NDArray[Any],
                       zero_tol: float,
                       ) -> tuple[NDArray[np.integer], list[int], list[int]]:
    """Reserve bounded, stratified calibration rows without changing forest training."""
    rng = np.random.default_rng(_CALIBRATION_SEED)
    rows = []
    construction_counts, calibration_counts = [], []
    for value in treatment_values:
        indices = np.flatnonzero(np.isclose(treatment, value, atol=zero_tol, rtol=zero_tol))
        count = len(indices)
        calibration_count = min(int(_CALIBRATION_SHARE * count),
                                _CALIBRATION_MAX_PER_TREATMENT, max(0, count - 2))
        if calibration_count < _MIN_CALIBRATION_OBSERVATIONS:
            calibration_count = 0
        if calibration_count:
            rows.append(rng.choice(indices, size=calibration_count, replace=False))
        construction_counts.append(count)
        calibration_counts.append(calibration_count)
    selected = np.sort(np.concatenate(rows)) if rows else np.empty(0, dtype=np.intp)
    return selected, construction_counts, calibration_counts


def _calibration_design(arrays: tuple[NDArray[Any] | None, ...],
                         zero_tol: float,
                         ) -> NDArray[np.float64]:
    """Standardise auxiliary features using calibration covariates and scores only."""
    prog, prop, raw = arrays
    blocks = []
    for block in (raw, prog, prop):
        if block is not None:
            values = np.asarray(block, dtype=np.float64)
            centre = np.mean(values, axis=0)
            scale = np.std(values, axis=0)
            scale = np.where(scale > zero_tol, scale, 1.0)
            blocks.append((values - centre) / scale)
    if not blocks:
        raise ValueError('Ridge calibration requires at least one adjustment feature source.')
    result = np.concatenate(blocks, axis=1)
    if not np.all(np.isfinite(result)):
        raise ValueError('Bias-adjustment calibration features must be finite.')
    return result


def calibrate_ridge(mcf_: 'ModifiedCausalForest',
                      train_df: pd.DataFrame,
                      ) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Select one relative ridge penalty per treatment, without final filling outcomes.

    Only auxiliary score models use the temporary construction/calibration split.
    The caller continues to train the causal forest and production score models on
    the entire construction sample. Existing construction-only outcome centring is
    retained; the calibration loss is an approximation to final local regression risk.
    """
    started = perf_counter()
    d_name, d_values, _ = get_treat_info(mcf_)
    d_values = np.asarray(d_values)
    treatment = train_df[d_name[0]].to_numpy(dtype=np.float64)
    zero_tol = mcf_.int_cfg.zero_tol
    calibration_rows, construction_counts, calibration_counts = _calibration_rows(
        treatment, d_values, zero_tol)
    info: dict[str, Any] = {
        'method': 'construction_sample_global_ridge_cv',
        'share': _CALIBRATION_SHARE,
        'max_per_treatment': _CALIBRATION_MAX_PER_TREATMENT,
        'fallback_multiplier': _FALLBACK_MULTIPLIER,
        'construction_observations': len(train_df),
        'calibration_observations': len(calibration_rows),
        'score_training_observations': len(train_df) - len(calibration_rows),
        'outcome': mcf_.var_cfg.y_name[0],
        'uses_existing_construction_centring': bool(mcf_.lc_cfg.yes),
        'treatments': [],
    }
    multipliers = [_FALLBACK_MULTIPLIER] * len(d_values)
    design = calibration_outcome = calibration_treatment = None
    if calibration_rows.size:
        training_mask = np.ones(len(train_df), dtype=bool)
        training_mask[calibration_rows] = False
        calibration = train_df.iloc[calibration_rows]
        feature_map = mcf_ba.make_ba_feature_map(mcf_)
        auxiliary = copy(mcf_)
        auxiliary.gen_cfg = copy(mcf_.gen_cfg)
        auxiliary.gen_cfg.with_output = False
        arrays = mcf_ba.compute_scores_x(auxiliary, train_df.iloc[np.flatnonzero(training_mask)],
                                         calibration, feature_map=feature_map,
                                         relative_prog_score=True)
        # Auxiliary fitted models are not part of the trained estimator or worker payloads.
        del feature_map, auxiliary
        design = _calibration_design(arrays, zero_tol)
        del arrays
        calibration_outcome = calibration[mcf_.var_cfg.y_name[0]].to_numpy(dtype=np.float64)
        calibration_treatment = treatment[calibration_rows]
        if not np.all(np.isfinite(calibration_outcome)):
            raise ValueError('Bias-adjustment calibration outcomes must be finite.')

    rho_grid = np.r_[0.0, np.logspace(-5, 2, 30)]
    fallback_treatments = []
    for idx, value in enumerate(d_values):
        count = calibration_counts[idx]
        detail: dict[str, Any] = {
            'treatment': value.item() if isinstance(value, np.generic) else value,
            'construction_observations': construction_counts[idx],
            'calibration_observations': count,
        }
        if count == 0:
            fallback_treatments.append(detail['treatment'])
            detail.update(status='fallback_insufficient_calibration',
                          multiplier=_FALLBACK_MULTIPLIER)
        else:
            use = np.isclose(calibration_treatment, value, atol=zero_tol, rtol=zero_tol)
            x_treat = design[use]
            keep = np.ptp(x_treat, axis=0) > 0.0
            x_treat = x_treat[:, keep]
            x_treat -= np.mean(x_treat, axis=0)
            no_slopes = x_treat.shape[1]
            if no_slopes == 0:
                multipliers[idx] = 0.0
                detail.update(status='intercept_only', multiplier=0.0, design_scale=0.0,
                              slope_columns=0)
            else:
                design_scale = float(np.sum(x_treat * x_treat) / (count * no_slopes))
                x_treat = np.column_stack((np.ones(count), x_treat))
                folds = min(max(2, mcf_.p_ba_cfg.cv_k or 5), count)
                best_lambda, result = mcf_ewr.ridge_cv_penalty(
                    x_treat, calibration_outcome[use], np.full(count, 1.0 / count),
                    lambdas=rho_grid * design_scale, k=folds, shuffle=True,
                    seed=_CALIBRATION_SEED, not_penalize_first_k=1, dtype=np.float64,
                    normalize_train_weights=True)
                multipliers[idx] = float(rho_grid[result['best_idx']])
                detail.update(status='calibrated', multiplier=multipliers[idx],
                              design_scale=design_scale, selected_lambda=best_lambda,
                              slope_columns=no_slopes, cv_folds=folds,
                              selected_loss=float(result['wmse'][result['best_idx']]),
                              validation_losses=result['wmse'].tolist())
        info['treatments'].append(detail)

    if fallback_treatments:
        warn('Too few construction observations for ridge calibration in treatment(s) '
             f'{fallback_treatments}. Using the predetermined relative penalty '
             f'{_FALLBACK_MULTIPLIER:g} for those treatments.', RuntimeWarning, stacklevel=2)
    info['rho_grid'] = rho_grid.tolist()
    info['seconds'] = perf_counter() - started
    if mcf_.gen_cfg.with_output:
        penalties = ', '.join(f'{value:g}: {rho:.4g}'
                              for value, rho in zip(d_values, multipliers))
        print_mcf(mcf_.gen_cfg,
                  '\nBias-adjustment ridge calibration on the construction sample: '
                  f'{len(calibration_rows)} observations; relative penalties '
                  f'(treatment: multiplier): {penalties}.', summary=True)
    return tuple(multipliers), info
