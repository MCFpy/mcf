"""
Contains functions for implementing weight based bias correction.

Created on 10.11.2025

@author: MLechner
# -*- coding: utf-8 -*-
"""
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray, DTypeLike
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from mcf import mcf_bias_adjustment_tuning as mcf_bat
from mcf import mcf_bias_adjustment_variance as mcf_bav
from mcf import mcf_estimation_weighted_regression as mcf_ewr
from mcf.mcf_data import get_treat_info
from mcf.mcf_general import compact_origin, observed_median, offset_column as _offset_column
from mcf.mcf_print_stats import print_mcf
from mcf.mcf_estimation import predict_proba_aligned
from mcf.mcf_estimation_generic import (best_regression, scale, regress_instance,
                                        cv_k_update_train, NumericOutcomeClassifier,
                                        )

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init_predict import PBiasAdjustmentCfg as PBaCfg

type ArrayLike = NDArray[Any] | None
type BaArrays = tuple[ArrayLike, ArrayLike, ArrayLike]


@dataclass(slots=True, kw_only=True)
class BaFeatureMap:
    """Retain one estimation round's feature definitions, fitted scores, and scaling."""

    ordered: list[str]
    categories: dict[str, NDArray[Any]]
    x_names: list[str]
    d_values: NDArray[Any]
    zero_tol: float
    prog_models: list[BaseEstimator | float] | None = None
    prog_scalers: list[StandardScaler | None] | None = None
    prog_discrete: bool = False
    prop_model: RandomForestClassifier | None = None
    scaling: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = field(
        default_factory=dict)
    ridge_multipliers: tuple[float, ...] | None = None
    ridge_calibration: dict[str, Any] = field(default_factory=dict)
    residuals: NDArray[np.float32] | None = None
    residual_info: dict[str, Any] = field(default_factory=dict)
    ordered_origins: dict[str, int | float] | None = None
    prog_origin: int | float = 0


def make_ba_feature_map(mcf_: 'ModifiedCausalForest') -> BaFeatureMap:
    """Copy the training schema so later predictions cannot redefine its columns."""
    _, d_values, _ = get_treat_info(mcf_)
    # Resolve raw covariates only after screening and feature selection have finished.
    if mcf_.p_ba_cfg.use_x:
        if getattr(mcf_.var_cfg, 'x_name_ba_all', False):
            mcf_.var_cfg.x_name_ba = list(mcf_.var_x_type)
        else:
            mcf_.var_cfg.x_name_ba = [name for name in mcf_.var_cfg.x_name_ba
                                     if name in mcf_.var_x_type]
    return BaFeatureMap(
        ordered=[name for name, kind in mcf_.var_x_type.items() if kind == 0],
        categories={name: np.asarray(mcf_.var_x_values[name]).copy()
                    for name, kind in mcf_.var_x_type.items() if kind in (1, 2)},
        x_names=list(mcf_.var_cfg.x_name_ba or ()), d_values=np.asarray(d_values).copy(),
        zero_tol=mcf_.int_cfg.zero_tol)


def _fit_ordered_origins(feature_map: BaFeatureMap, data_df: pd.DataFrame, *,
                         raw_covariates: bool = False) -> None:
    """Keep local variation when a large common level would consume float32 precision."""
    if getattr(feature_map, 'ordered_origins', None) is not None:
        return
    selected = set(feature_map.x_names) if raw_covariates else None
    origins: dict[str, int | float] = {}
    for name in feature_map.ordered:
        if selected is not None and name not in selected:
            continue
        values = data_df[name].to_numpy()
        if not values.size:
            continue
        origin = compact_origin(values)
        if origin:
            origins[name] = origin
    feature_map.ordered_origins = origins


def feature_matrix(data_df: pd.DataFrame, feature_map: BaFeatureMap, *,
                   raw_covariates: bool = False,
                   ) -> NDArray[np.float32]:
    """Apply stored column and category definitions without fitting to prediction data."""
    ordered = feature_map.ordered
    categories = feature_map.categories
    if raw_covariates:
        ordered = [name for name in feature_map.x_names if name in ordered]
        categories = {name: categories[name] for name in feature_map.x_names
                      if name in categories}
    # Older fitted maps expect unshifted inputs for both stored weights and score models.
    origins = getattr(feature_map, 'ordered_origins', None) or {}
    offset_needed = any(name in origins for name in ordered)
    if offset_needed:
        continuous = np.empty((len(data_df), len(ordered)), dtype=np.float32, order='F')
        for column, name in enumerate(ordered):
            values = data_df[name].to_numpy()
            if name in origins:
                values = _offset_column(values, origins[name])
            continuous[:, column] = values
    else:
        continuous = data_df[ordered].to_numpy(dtype=np.float32)
    categorical = data_df[list(categories)].copy()
    for name, values in categories.items():
        categorical[name] = pd.Categorical(categorical[name], categories=values)
        if categorical[name].isna().any():
            raise ValueError(f'Unknown or missing bias-adjustment category in {name!r}.')
    if categories:
        categorical = pd.get_dummies(categorical, columns=list(categories),
                                      prefix=list(categories), drop_first=raw_covariates,
                                      dtype=np.float32)
    dummies = categorical.to_numpy(dtype=np.float32)
    blocks = (continuous, dummies) if raw_covariates else (dummies, continuous)
    values = continuous if offset_needed and not categories else np.concatenate(blocks, axis=1)
    if not np.all(np.isfinite(values)):
        raise ValueError('Bias-adjustment features must be finite.')
    return values


def predict_ba_arrays(data_df: pd.DataFrame, feature_map: BaFeatureMap, *,
                      p_ba_cfg: 'PBaCfg | None' = None,
                      ) -> BaArrays:
    """Evaluate saved scores and scaling on prediction rows, without refitting."""
    prog = prop = x_ba = None
    use_prog = (feature_map.prog_models is not None
                and (p_ba_cfg is None or p_ba_cfg.use_prog_score))
    use_prop = (feature_map.prop_model is not None
                and (p_ba_cfg is None or p_ba_cfg.use_prop_score))
    if use_prog or use_prop:
        features = feature_matrix(data_df, feature_map)
        if use_prog:
            prog = np.empty((len(data_df), len(feature_map.prog_models)), dtype=np.float32)
            for idx, (model, scaler) in enumerate(zip(feature_map.prog_models,
                                                       feature_map.prog_scalers)):
                x_predict = features if scaler is None else scaler.transform(features)
                if isinstance(model, (float, np.floating)):
                    prog[:, idx] = model
                elif feature_map.prog_discrete:
                    prog[:, idx] = model.predict_proba(x_predict) @ model.classes_
                else:
                    prog[:, idx] = model.predict(x_predict)
        if use_prop:
            prop = predict_proba_aligned(feature_map.prop_model, features,
                                         feature_map.d_values, dtype=np.float32,
                                         zero_tol=feature_map.zero_tol)[:, 1:]
    if 'x' in feature_map.scaling and (p_ba_cfg is None or p_ba_cfg.use_x):
        x_ba = feature_matrix(data_df, feature_map, raw_covariates=True)
    result = []
    for name, block in zip(('prog', 'prop', 'x'), (prog, prop, x_ba)):
        if block is not None:
            centre, scale_values = feature_map.scaling[name]
            block = ((block - centre) / scale_values).astype(np.float32)
        result.append(block)
    return result[0], result[1], result[2]

def get_weights_eval_ba(weights: NDArray[np.floating],
                        no_of_treat: int,
                        zero_tol: float = 1e-10,
                        ) -> NDArray[np.floating]:
    """Pool normalized local forest weights with equal mass per treatment."""
    if weights.ndim not in (2, 3) or weights.shape[-2] != no_of_treat:
        raise ValueError('Bias-adjustment weights must have one row per treatment.')

    totals = weights.sum(axis=-1)
    if np.any(np.abs(totals) <= zero_tol):
        raise ValueError('Cannot compute bias-adjustment evaluation weights because at least one '
                         'treatment cell has zero total weight.')

    size = (weights.shape[0], weights.shape[2]) if weights.ndim == 3 else weights.shape[1]
    weights_eval = np.zeros(size, dtype=weights.dtype)

    for t_idx in range(no_of_treat):
        if weights.ndim == 3:
            weights_eval += weights[:, t_idx, :] / totals[:, t_idx, None]
        else:
            weights_eval += weights[t_idx, :] / totals[t_idx]

    return weights_eval


@dataclass(slots=True, kw_only=True)
class BaData:
    """Holds the data used in ba_adjustments within each fold."""

    x_ba_train: ArrayLike
    prog_sc_train: ArrayLike
    prop_sc_train: ArrayLike

    x_ba_eval: ArrayLike
    prog_sc_eval: ArrayLike
    prop_sc_eval: ArrayLike

    weights_eval: ArrayLike
    ridge_multipliers: tuple[float, ...] | None = None
    residuals: NDArray[Any] | None = None


def get_ba_data_prediction(weights_dic: dict[str, Any], p_ba_cfg: 'PBaCfg', *,
                           data_df: pd.DataFrame | None = None,
                           ) -> BaData:
    """Pair enabled outcome-sample regressors with matching prediction-sample features."""
    sources = (p_ba_cfg.use_x, p_ba_cfg.use_prog_score, p_ba_cfg.use_prop_score)
    feature_map = weights_dic.get('ba_feature_map')
    cached_df = weights_dic.get('ba_prediction_data')
    prediction_df = cached_df if data_df is None else data_df
    same_sample = data_df is None or data_df is cached_df
    prediction = weights_dic.get('ba_predict') if same_sample else None
    if prediction is None or weights_dic.get('ba_predict_sources', sources) != sources:
        if feature_map is None or prediction_df is None:
            raise ValueError('Retrain the forest to prepare effect-specific '
                             'adjustment targets.')
        prediction = predict_ba_arrays(prediction_df, feature_map, p_ba_cfg=p_ba_cfg)
        # Reuse only this exact sample and enabled sources, never a same-sized sample.
        weights_dic['ba_prediction_data'] = prediction_df
        weights_dic['ba_predict'] = prediction
        weights_dic['ba_predict_sources'] = sources
    if prediction is None:
        raise ValueError('Retrain the forest to prepare effect-specific adjustment targets.')

    def select_block(key: str, enabled: bool, evaluation: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
        """Select corresponding prepared blocks and check their common feature dimension."""
        if not enabled:
            return None, None
        training = weights_dic[key]
        if training is None or evaluation is None:
            raise ValueError('Requested bias-adjustment regressors were not prepared during '
                             'training. Retrain with the corresponding source enabled.')
        if (training.ndim != 2 or evaluation.ndim != 2
                or training.shape[1] != evaluation.shape[1]):
            raise ValueError('Training and prediction adjustment columns must match.')
        return training, evaluation

    prog_eval, prop_eval, x_eval = prediction
    x_train, x_eval = select_block('x_ba_dat', p_ba_cfg.use_x, x_eval)
    prog_train, prog_eval = select_block('prog_dat_np', p_ba_cfg.use_prog_score, prog_eval)
    prop_train, prop_eval = select_block('prop_dat_np', p_ba_cfg.use_prop_score, prop_eval)
    if all(block is None for block in (x_train, prog_train, prop_train)):
        raise ValueError('Bias adjustment requires at least one regressor source. '
                         'Keep a source enabled or set p_ba=False.')

    return BaData(x_ba_train=x_train, prog_sc_train=prog_train, prop_sc_train=prop_train,
                  x_ba_eval=x_eval, prog_sc_eval=prog_eval, prop_sc_eval=prop_eval,
                  weights_eval=None,
                  ridge_multipliers=weights_dic.get('ba_ridge_multipliers'),
                  residuals=weights_dic.get('ba_residuals'),
                  )


def target_ba_data(ba_data: BaData, *,
                   rows: slice | NDArray[np.bool_] | NDArray[np.integer] | None = None,
                   weights: NDArray[np.floating] | None = None,
                   ) -> BaData:
    """Reduce transformed prediction features to the requested target mean."""
    evaluation = (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval)
    sizes = {len(block) for block in evaluation if block is not None}
    if len(sizes) != 1:
        raise ValueError('Bias-adjustment target must contain matching, nonempty prediction rows.')
    n_rows = sizes.pop()
    if isinstance(rows, slice):
        evaluation = tuple(None if block is None else block[rows] for block in evaluation)
        n_rows = len(range(n_rows)[rows])
        rows = None
    elif rows is not None:
        rows = np.asarray(rows)
        if rows.dtype == np.bool_:
            if rows.shape != (n_rows,):
                raise ValueError('The target row mask must match the prediction sample.')
            rows = np.flatnonzero(rows)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError('Target row indices must form a one-dimensional integer array.')
        n_rows = len(rows)
    if n_rows == 0:
        raise ValueError('Bias-adjustment target must contain matching, nonempty prediction rows.')

    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        with np.errstate(over='ignore'):
            mass = weights.sum()
        if (len(weights) != n_rows or not np.all(np.isfinite(weights))
                or np.any(weights < 0) or mass <= 0):
            raise ValueError('Target weights must match prediction rows and have positive mass.')
        if np.isinf(mass):
            weights = weights / weights.max()
            mass = weights.sum()
        weights = weights / mass

    def target_mean(block: ArrayLike) -> ArrayLike:
        """Reduce one feature block, bounding the row gather for a subgroup."""
        if block is None:
            return None
        if n_rows == 1:
            return (block[:1] if rows is None else block[rows]).astype(np.float64)

        # Slices use views. For an indexed group, cap the temporary selection at about 1 MiB.
        row_bytes = max(1, block.shape[1] * block.itemsize)
        batch = n_rows if rows is None else max(1, (1 << 20) // row_bytes)
        total = np.zeros(block.shape[1], dtype=np.float64)
        for start in range(0, n_rows, batch):
            part = slice(start, start + batch)
            values = block[part] if rows is None else block[rows[part]]
            if weights is None:
                total += values.sum(axis=0, dtype=np.float64)
            else:
                # Mixed-dtype contraction accumulates directly in float64.
                total += np.einsum('i,ij->j', weights[part], values, dtype=np.float64,
                                   optimize=False)
            del values
        if weights is None:
            total /= n_rows
        return total.reshape(1, -1)

    means = [target_mean(block) for block in evaluation]
    return replace(ba_data, x_ba_eval=means[0], prog_sc_eval=means[1], prop_sc_eval=means[2],
                    weights_eval=None)


# TODO: In the future: Create CUDA version
def bias_correction_wregr(weights: NDArray[np.floating],
                          y_dat: NDArray[Any],
                          ba_data: BaData, *,
                          int_dtype: DTypeLike = np.float64,
                          out_dtype: DTypeLike = np.float64,
                          pos_weights_only: bool = False,
                          w_index: NDArray[np.integer] | None = None,
                          zero_tol: float = 1e-10,
                          ridge: bool = True,
                          cv_k: int = 5,
                          treatment_index: int = 0,
                          ) -> NDArray[np.floating]:
    """Adjust weights, preserving the local intercept and original weight sum.

    Center regressors within the fitting sample and shift their evaluation mean.
    Reduce evaluation blocks to one row before combining them. Ridge fitting
    weights are normalized independently of their incoming scale. The stored
    construction-sample multiplier scales their average slope variance.
    y_dat and cv_k remain accepted for compatibility; final outcomes do not
    select the penalty or otherwise enter these equivalent weights.
    """
    def regressors_add(regr_train: NDArray[Any],
                       regr_eval: NDArray[Any],
                       x_train: NDArray[Any],
                       x_eval: NDArray[Any] | None,
                       ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Append training columns and their mean in the evaluation distribution."""
        regr_train = np.concatenate((regr_train, x_train), axis=1)
        if x_eval is None:
            mean_eval = np.zeros(x_train.shape[1], dtype=int_dtype)
        else:
            if x_eval.ndim != 2 or x_eval.shape != (obs_eva, x_train.shape[1]):
                raise ValueError('Bias-adjustment evaluation blocks must have matching rows '
                                 'and the same columns as their training blocks.')
            if eval_weights is None:
                mean_eval = np.mean(x_eval, axis=0, dtype=int_dtype)
            else:
                # Accumulate in the requested precision without a full cast/copy of X.
                mean_eval = np.einsum('i,ij->j', eval_weights, x_eval, dtype=int_dtype,
                                      casting='unsafe', optimize=False)
        regr_eval = np.concatenate((regr_eval, mean_eval))

        return regr_train, regr_eval

    # Build regressor matrix  (all regressors are 2D arrays, if they exist)
    w_nonzero = np.abs(weights) > zero_tol  # Use only rows with nonzero weights
    #                             otherwise they may come from a different treatment
    obs = int(np.sum(w_nonzero))

    regr_train = np.ones((obs, 1), dtype=out_dtype)  # Constant term
    eva = (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval)
    obs_eva = obs if all(a is None for a in eva) else max(len(a) for a in eva if a is not None)
    if ba_data.weights_eval is None:
        eval_weights = None
        mean_intercept = 1.0 if obs_eva else np.nan
    else:
        eval_weights = np.asarray(ba_data.weights_eval, dtype=int_dtype)
        if eval_weights.ndim != 1 or eval_weights.shape[0] != obs_eva:
            raise ValueError('Bias-adjustment evaluation weights must have one entry per row.')
        eval_weights = eval_weights / eval_weights.sum()
        mean_intercept = eval_weights.sum()
    regr_eval = np.asarray([mean_intercept], dtype=int_dtype)

    if ba_data.x_ba_train is not None:
        if w_index is None:
            x_ba_train = ba_data.x_ba_train[w_nonzero]
        else:
            x_ba_train = ba_data.x_ba_train[w_index][w_nonzero]

        regr_train, regr_eval = regressors_add(regr_train, regr_eval, x_ba_train, ba_data.x_ba_eval)
    if ba_data.prog_sc_train is not None:
        if w_index is None:
            prog_sc_train = ba_data.prog_sc_train[w_nonzero]
        else:
            prog_sc_train = ba_data.prog_sc_train[w_index][w_nonzero]

        regr_train, regr_eval = regressors_add(regr_train, regr_eval,
                                               prog_sc_train, ba_data.prog_sc_eval,
                                               )
    if ba_data.prop_sc_train is not None:
        if w_index is None:
            prop_sc_train = ba_data.prop_sc_train[w_nonzero]
        else:
            prop_sc_train = ba_data.prop_sc_train[w_index][w_nonzero]

        regr_train, regr_eval = regressors_add(regr_train, regr_eval, prop_sc_train,
                                               ba_data.prop_sc_eval,
                                               )
    if obs > 0 and regr_train.shape[1] > 1:
        # A locally constant regressor carries no information beyond the intercept.
        keep = np.r_[True, np.ptp(regr_train[:, 1:], axis=0) > 0.0]
        if not np.all(keep):
            regr_train = regr_train[:, keep]
            regr_eval = regr_eval[keep]

        # Keep the intercept separate from rank-deficient covariates. Apply the same
        # shift to their evaluation mean, preserving the prediction target.
        regr_train = regr_train.astype(int_dtype, copy=False)
        regr_eval = regr_eval.astype(int_dtype, copy=False)
        center_weights = np.abs(weights[w_nonzero]).astype(int_dtype, copy=False)
        center_weights /= np.sum(center_weights)
        center = center_weights @ regr_train[:, 1:]
        regr_train[:, 1:] -= center
        regr_eval[1:] -= center * regr_eval[0]

    # run WOLS & obtain weights from this regression
    if ridge:
        # choose penalty
        w_non_zero = weights[w_nonzero].astype(int_dtype, copy=False).reshape(-1, 1)
        # Use positive fitting weights; restore the original signed weight sum below.
        if np.any(w_non_zero < 0.0):
            if np.any(w_non_zero > 0.0):
                raise ValueError('Ridge bias adjustment requires fitting weights with a common '
                                 'sign. Mixed-sign IV weights require separate handling.')
            w_non_zero *= -1.0
        # GATE weights are accumulated sums; their scale must not change ridge penalties.
        weight_scale = np.sum(np.abs(w_non_zero))
        if weight_scale > zero_tol:
            w_non_zero /= weight_scale
        multipliers = ba_data.ridge_multipliers
        if multipliers is None:
            raise ValueError('Retrain with p_ba=True and p_ba_ridge=True to calibrate ridge '
                             'penalties using the construction sample.')
        if (not isinstance(treatment_index, (int, np.integer))
                or not 0 <= treatment_index < len(multipliers)):
            raise ValueError('The bias-adjustment treatment index has no calibrated penalty.')
        multiplier = multipliers[treatment_index]
        if not np.isfinite(multiplier) or multiplier < 0.0:
            raise ValueError('Calibrated ridge multipliers must be finite and nonnegative.')
        slopes = regr_train[:, 1:]
        design_scale = (float(np.einsum('i,ij,ij->', w_non_zero.ravel(), slopes, slopes,
                                        optimize=False)) / slopes.shape[1]
                        if slopes.shape[1] else 0.0)
        best_lam = multiplier * design_scale
        weights_ba, _ = mcf_ewr.ridge_equivalent_weights_for_mean(regr_train,
                                                                  w_non_zero,
                                                                  y=None,
                                                                  lam=best_lam,
                                                                  x_eval=regr_eval,
                                                                  int_dtype=int_dtype,
                                                                  out_dtype=out_dtype,
                                                                  weights_eval=None,
                                                                  not_penalize_first_k=1,
                                                                  return_residuals=False,
                                                                  )
    else:
        weights_ba, _ = mcf_ewr.wls_equivalent_weights_for_mean(regr_train,
                                                                weights[w_nonzero].reshape(-1, 1),
                                                                y=None,
                                                                x_eval=regr_eval,
                                                                int_dtype=int_dtype,
                                                                out_dtype=out_dtype,
                                                                weights_eval=None,
                                                                return_residuals=False,
                                                                )
    weights_ba = weights_ba.reshape(-1)                                   # pylint: disable=E1101

    sum_weighs_ba = np.sum(weights_ba)
    # Eleminate negative weights & recompute positive weights
    if np.any(weights_ba < 0.0) and pos_weights_only:
        weights_ba = mcf_ewr.project_to_simplex(weights_ba, sum_weighs_ba, dtype=out_dtype,)
    # Make sure outgoing weights have same sum as incoming weights
    if  np.abs(sum_weighs_ba) > zero_tol:
        weights_ba *= (np.sum(weights) / sum_weighs_ba)
    # Adjust the positive weights
    weights_all = np.zeros_like(weights, dtype=weights_ba.dtype)
    weights_all[w_nonzero] = weights_ba

    return weights_all


def _version_ba_block(base: NDArray[np.float64], mass: NDArray[np.floating],
                      features: NDArray[np.float64], target: NDArray[np.float64],
                      protected: ArrayLike, protected_target: ArrayLike, *,
                      multiplier: float, rank_tol: float, target_arm: int | None = None,
                      ) -> NDArray[np.float64]:
    """Correct the residual BA-feature imbalance without changing native version-design moments.

    Fit positive-weight projections on an intercept and the native version design H. Residualise
    both donor features and their evaluation rows using that projection. If R denotes the donor
    residual matrix and r a target row, add W R (R' W R + lambda I)^+ (r - R' v) to the
    native version weights v. The SVD operates on sqrt(W) R, including for signed v.
    """
    mass = np.asarray(mass, dtype=np.float64)
    mass = mass / mass.sum()
    sqrt_mass = np.sqrt(mass)[:, None]
    # Centre before projecting so a common feature level cannot influence rank or the penalty.
    centered = features - features[0]
    mean = mass @ centered
    centered -= mean
    residual = sqrt_mass * centered
    source_norm = np.linalg.norm(residual, axis=0)
    n_targets = 1 if protected_target is None else len(protected_target)
    eval_residual = np.broadcast_to((target - features[0]) - mean,
                                    (n_targets, features.shape[1])).copy()
    if protected is not None and protected.shape[1]:
        protected = np.asarray(protected, dtype=np.float64)
        design = protected - protected[0]
        mean_h = mass @ design
        design -= mean_h
        design *= sqrt_mass
        scale_h = np.linalg.norm(design, axis=0)
        keep = scale_h > 0
        if np.any(keep):
            design = design[:, keep] / scale_h[keep]
            eval_h = (protected_target[:, keep] - protected[0, keep] - mean_h[keep]) / scale_h[keep]
            u, singular, vt = np.linalg.svd(design, full_matrices=False)
            stable = singular > np.finfo(np.float64).eps * max(design.shape) * singular[0]
            if stable.sum() >= len(mass) - 1:
                return base
            basis = u[:, stable]
            coefficients = basis.T @ residual
            residual -= basis @ coefficients
            eval_residual -= ((eval_h @ vt[stable].T) / singular[stable]) @ coefficients

    if target_arm is not None:
        target_by_arm = np.zeros((base.shape[1], features.shape[1]), dtype=np.float64)
        target_by_arm[target_arm] = eval_residual[0]
        eval_residual = target_by_arm

    # A duplicate of a native regressor can leave pure roundoff in the residual matrix.
    # Compare against the original BA column before any inversion, including on float32 caches.
    keep = np.linalg.norm(residual, axis=0) > rank_tol * source_norm
    if not np.any(keep):
        return base
    residual = residual[:, keep]
    eval_residual = eval_residual[:, keep]
    if multiplier == 0:
        # A change in covariate units must not remove an identifiable OLS direction.
        residual /= source_norm[keep]
        eval_residual /= source_norm[keep]
    u, singular, vt = np.linalg.svd(residual, full_matrices=False)
    scale = max(singular[0], 1.0 if multiplier == 0 else source_norm[keep].max())
    stable = singular > rank_tol * scale
    if not np.any(stable):
        return base
    singular, u, vt = singular[stable], u[:, stable], vt[stable]
    penalty = multiplier * (singular @ singular) / residual.shape[1]
    # Columns of base are the native version predictions. All originate from positive forest
    # weights, but may themselves have mixed signs and are never used to fit this regression.
    imbalance = eval_residual.T - residual.T @ (base / sqrt_mass)
    inverse = singular / (singular**2 + penalty)
    return base + sqrt_mass * (u @ (inverse[:, None] * (vt @ imbalance)))


def adjust_version_weights(version_weights: list[NDArray[np.floating]],
                           fit_weights: NDArray[np.floating], donor_rows: NDArray[np.intp],
                           dummies: NDArray[np.floating], x_train: ArrayLike, x_eval: ArrayLike,
                           ba_data: BaData, *, interacted: bool, ridge: bool,
                           treatment_index: int, zero_tol: float,
                           ) -> list[NDArray[np.float64]]:
    """Use a common BA slope in a separable fit and one slope per supported version otherwise.

    The ridge multiplier belongs to the main treatment. Scale it by the average local variance
    of the retained residual BA columns using forest weights normalised over the fitted block.
    """
    blocks = (ba_data.x_ba_train, ba_data.prog_sc_train, ba_data.prop_sc_train)
    targets = (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval)
    if ba_data.weights_eval is not None or any(b is not None and len(b) != 1 for b in targets):
        target_data = target_ba_data(ba_data, weights=ba_data.weights_eval)
        targets = (target_data.x_ba_eval, target_data.prog_sc_eval, target_data.prop_sc_eval)
    features = np.concatenate([b[donor_rows] for b in blocks if b is not None], axis=1)
    # Treat variation at the precision of the stored training inputs as unidentifiable.
    precision = max((np.finfo(b.dtype).eps for b in blocks if b is not None
                     and np.issubdtype(b.dtype, np.floating)), default=np.finfo(np.float64).eps)
    rank_tol = max(zero_tol, 4 * precision)
    features = np.asarray(features, dtype=np.float64)
    target = np.concatenate([b[0] for b in targets if b is not None]).astype(np.float64)
    adjusted = np.column_stack(version_weights).astype(np.float64, copy=False)
    multiplier = 0.0
    if ridge:
        if ba_data.ridge_multipliers is None:
            raise ValueError('Retrain with bias adjustment to prepare its ridge multipliers.')
        multiplier = ba_data.ridge_multipliers[treatment_index]
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError('Bias-adjustment ridge multipliers must be finite and nonnegative.')

    n_versions = adjusted.shape[1]
    if interacted:
        for arm in range(n_versions):
            rows = dummies[:, arm] != 0
            # A centred slope in version arm has target zero for all other versions. Ridge on
            # version indicators can give their native predictions some mass on these rows.
            adjusted[rows] = _version_ba_block(
                adjusted[rows], fit_weights[rows], features[rows], target[None, :],
                None if x_train is None else x_train[rows], x_eval, multiplier=multiplier,
                rank_tol=rank_tol, target_arm=arm)
    else:
        design = dummies if x_train is None else np.column_stack((dummies, x_train))
        eval_design = np.eye(n_versions)
        if x_eval is not None:
            eval_design = np.column_stack((eval_design, np.repeat(x_eval, n_versions, axis=0)))
        adjusted = _version_ba_block(adjusted, fit_weights, features, target[None, :],
                                     design, eval_design, multiplier=multiplier, rank_tol=rank_tol)
    return [adjusted[:, arm] for arm in range(n_versions)]


def get_ba_data_train(idx_sub: pd.Index,
                      idx: pd.Index,
                      prog: ArrayLike = None,
                      prop: ArrayLike = None,
                      x_ba: ArrayLike = None,
                      ) -> tuple[ArrayLike, ArrayLike, ArrayLike,]:
    """Select rows of data that correspond to idx_sub."""
    if prog is None:
        prog_dat = None
    else:
        prog_dat = pd.DataFrame(prog, index=idx).loc[idx_sub].to_numpy(dtype=prog.dtype, copy=False)
    if prop is None:
        prop_dat = None
    else:
        prop_dat = pd.DataFrame(prop, index=idx).loc[idx_sub].to_numpy(dtype=prop.dtype, copy=False)
    if x_ba is None:
        x_ba_dat = None
    else:
        x_ba_dat = pd.DataFrame(x_ba, index=idx).loc[idx_sub].to_numpy(dtype=x_ba.dtype, copy=False)

    return prog_dat, prop_dat, x_ba_dat


# Can be used for training and prediction
def compute_scores_x(mcf_: 'ModifiedCausalForest',
                     train_df: pd.DataFrame,
                     predict_df: pd.DataFrame, *,
                     feature_map: BaFeatureMap | None = None,
                     relative_prog_score: bool = False,
                     ) -> BaArrays:
    """Compute score and covariate features, optionally retaining a relative outcome origin."""
    var_x_type = mcf_.var_x_type

    use_prop_score = mcf_.p_ba_cfg.use_prop_score
    use_prog_score = mcf_.p_ba_cfg.use_prog_score
    use_x = mcf_.p_ba_cfg.use_x
    if feature_map is None:
        feature_map = make_ba_feature_map(mcf_)

    # Estimate the prognostic and/or propensity score in the train_df data and
    # predict their values in the predict_df data

    # Get the ordered and unordered variables
    names_ordered = [name for name, type_ in var_x_type.items() if type_ in [0]]
    names_unordered = [name for name, type_ in var_x_type.items() if type_ in [1, 2]]
    if use_prop_score or use_prog_score:
        prog_score, prop_score = get_scores(mcf_,
                                            train_df=train_df, predict_df=predict_df,
                                            names_ordered=names_ordered,
                                            names_unordered=names_unordered,
                                            use_prop_score = use_prop_score,
                                            use_prog_score = use_prog_score,
                                            cv_k=mcf_.p_ba_cfg.cv_k,
                                            estimator_name=mcf_.p_ba_cfg.estimator,
                                            feature_map=feature_map,
                                            relative_prog_score=relative_prog_score,
                                            )
    else:
        prog_score = prop_score = None
        if use_x:
            _fit_ordered_origins(feature_map, train_df, raw_covariates=True)

    if use_x:
        x_np = feature_matrix(predict_df, feature_map, raw_covariates=True)
    else:
        x_np = None
    # Ensure that we return only 2D arrays (progscore is 2D automatically)
    if prog_score is not None and prog_score.ndim == 1:
        prog_score = prog_score.reshape(-1, 1)
    if x_np is not None and x_np.ndim == 1:
        x_np = x_np.reshape(-1, 1)

    return prog_score, prop_score, x_np


def get_x(mcf_: 'ModifiedCausalForest',
          data_df: pd.DataFrame,
          names_ordered: list[str],
          names_unordered: list[str],
          ) -> NDArray[Any]:
    """Get x values als numpy array (dummies for ordered variables)."""
    x_name_ba = mcf_.var_cfg.x_name_ba
    names_ba_ordered = [name for name in x_name_ba if name in names_ordered]
    names_ba_unordered = [name for name in x_name_ba if name in names_unordered]

    if names_ba_ordered:
        x_ba_o = data_df[names_ba_ordered].to_numpy(dtype=np.float32)
    else:
        x_ba_o = None

    if names_ba_unordered:
        x_ba_u_df = data_df[names_ba_unordered].copy()
        for name in names_ba_unordered:
            x_ba_u_df[name] = pd.Categorical(x_ba_u_df[name],
                                            categories=mcf_.var_x_values[name],
                                            )
        x_ba_u_df = pd.get_dummies(data=x_ba_u_df,
                                   columns=names_ba_unordered,
                                   prefix=names_ba_unordered,
                                   drop_first=True,
                                   dtype='int8',
                                   )
        x_ba_u = x_ba_u_df.values
    else:
        x_ba_u = None

    if names_ba_ordered and names_ba_unordered:
        return np.concatenate((x_ba_o, x_ba_u.astype(np.float32)), axis=1)

    if names_ba_ordered and not names_ba_unordered:
        return x_ba_o

    return x_ba_u


def get_scores(mcf_: 'ModifiedCausalForest', *,
               train_df: pd.DataFrame,
               predict_df: pd.DataFrame,
               names_ordered: list[str],
               names_unordered: list[str],
               use_prop_score: bool = True,
               use_prog_score: bool = True,
               cv_k: int | None = 5,
               estimator_name: str | None = None,
               feature_map: BaFeatureMap | None = None,
               relative_prog_score: bool = False,
               ) -> tuple[ArrayLike, ArrayLike]:
    """Return fitted scores in outcome units or relative to the construction outcome origin."""
    # This procedure maybe optimized for doing training and prediction only
    # Not yet fully thought through to the end
    # train = train_df is not None
    # predict = predict_df is not None
    d_name, d_values, no_of_treat = get_treat_info(mcf_)
    y_tree_name = mcf_.var_cfg.y_tree_name
    y_tree_name_unc = mcf_.var_cfg.y_tree_name_unc
    obs_bigdata = mcf_.int_cfg.obs_bigdata
    boot = mcf_.cf_cfg.boot
    lc_cfg, gen_cfg = mcf_.lc_cfg, mcf_.gen_cfg
    zero_tol = mcf_.int_cfg.zero_tol
    with_output = gen_cfg.with_output

    d_predict_np, d_in_predict_df = None, False
    y_predict_np, y_in_predict_df = None, False

    if feature_map is None:
        feature_map = make_ba_feature_map(mcf_)
    _fit_ordered_origins(feature_map, train_df)
    x_train_np = feature_matrix(train_df, feature_map)
    x_predict_np = feature_matrix(predict_df, feature_map)
    d_train_np = train_df[d_name].to_numpy(dtype=np.float32)

    if with_output: # and predict:
        d_in_predict_df = d_name[0] in predict_df.columns
        if d_in_predict_df:  # later used to compute out-of-sample fit measures
            d_predict_np = predict_df[d_name].to_numpy(dtype=np.float32)

    # obs_predict = 0 if predict else x_predict_np.shape[0]
    obs_predict = x_predict_np.shape[0]

    # Use same parameters for both classifier estimations
    params_rfc = {"n_estimators": boot,
                  'criterion': 'gini',
                  "max_features": "sqrt",
                  "bootstrap": True,
                  "oob_score": False,
                  "n_jobs": gen_cfg.mp_parallel,
                  "random_state": 42,
                  "verbose": False,
                  'min_samples_split': 5,
                  }
    if use_prog_score:
        if with_output:
            txt = '\nComputing prognostic scores for bias adjustment'
            print_mcf(gen_cfg, txt, summary=False)

        # if predict:
        prog_score_np = np.empty((obs_predict, no_of_treat), dtype=np.float32)

        #   if train:
        y_name = y_tree_name_unc if lc_cfg.yes else y_tree_name
        observed = train_df[y_name[0]].to_numpy()
        # Use the same central construction outcome for every treatment's fitted scores.
        origin = observed_median(observed)
        feature_map.prog_origin = origin
        if origin:
            observed = _offset_column(observed, origin)
        y_train_np = observed.astype(np.float32, copy=False)

        # Only prognostic score for variable used to build forest used

        if with_output: # and predict:
            y_in_predict_df = y_name[0] in predict_df.columns
            if y_in_predict_df:
                observed = predict_df[y_name[0]].to_numpy()
                if origin:
                    observed = _offset_column(observed, origin)
                y_predict_np = observed.astype(np.float32, copy=False)

        # Create a model, either a RFclassifier or a regression based method
        # if train:
        y_discrete = np.unique(y_train_np).shape[0] < 10
        feature_map.prog_discrete = y_discrete
        feature_map.prog_models, feature_map.prog_scalers = [], []

        if y_discrete:
            rfc_all = NumericOutcomeClassifier(**params_rfc)

        # Train for each individual treatment
        for idx, d_treatment in enumerate(d_values):
            scaler = None

            # Train on the treatment group
            # if train:
            treatments = np.isclose(d_train_np, d_treatment, rtol=zero_tol, atol=zero_tol).ravel()
            x_tmp_np = x_train_np[treatments].copy()
            y_tmp_np = y_train_np[treatments].ravel().copy()
            # Get a new clean instance
            if y_discrete:
                obj = deepcopy(rfc_all)
                # train the model
                obj.fit(x_tmp_np, y_tmp_np)
                # predict on the full prediction dataset
                prog_score_np[:, idx] = obj.predict_proba(x_predict_np) @ obj.classes_
                transform_x = False
            else:
                n_train_treat = x_tmp_np.shape[0]
                if n_train_treat == 0:
                    raise ValueError(f'No score-training observations for treatment {d_treatment}.')
                cv_k_treat = min(cv_k_update_train(cv_k, n_train_treat), n_train_treat)
                estimator_treat = ('Mean' if estimator_name == 'automatic' and n_train_treat == 1
                                   else estimator_name)
                (estimator, params, txt_sel, _, transform_x, txt_mse
                 ) = best_regression(x_tmp_np, y_tmp_np.ravel(),
                                     estimator=estimator_treat, boot=boot, seed=123456,
                                     max_workers=gen_cfg.mp_parallel,
                                     test_share=0, cross_validation_k=cv_k_treat,
                                     obs_bigdata=obs_bigdata,
                                     )
                if transform_x:
                    scaler, x_train, x_pred = scale(x_tmp_np.copy(), x_predict_np.copy())
                else:
                    x_train, x_pred = x_tmp_np, x_predict_np

                obj = regress_instance(estimator, params)
                if obj is None:
                    mean = np.average(y_tmp_np.ravel())
                    prog_score_np[:, idx] = mean
                else:
                    obj.fit(x_train, y_tmp_np.ravel())
                    prog_score_np[:, idx] = obj.predict(x_pred)

            feature_map.prog_models.append(float(mean) if obj is None else obj)
            feature_map.prog_scalers.append(scaler)

            if with_output and y_in_predict_df and d_in_predict_df:
                treatments_p = np.isclose(d_predict_np, d_treatment, atol=zero_tol, rtol=zero_tol
                                          ).ravel()
                if not np.any(treatments_p):
                    continue
                x_predict = x_pred if transform_x else x_predict_np
                if obj is not None:
                    score = obj.score(x_predict[treatments_p], y_predict_np[treatments_p],)
                else:
                    score = 0
                if y_discrete:
                    txt = (f'\nOut-of-sample accuracy of prognostic score '
                           f'of treatment {d_treatment: d}: {score:.2%}'
                           '\n' + '- ' * 50
                           )
                else:
                    txt = (txt_sel + txt_mse +
                           '\nOut-of-sample R2 of prognostic score of '
                           f'treatment {d_treatment: d}: {score:.2%}'
                           '\n' + '- ' * 50
                           )
                print_mcf(gen_cfg, txt, summary=False)
    else:
        prog_score_np = None

    if use_prop_score:
        if with_output:
            txt = '\nComputing propensity scores for bias adjustment'
            print_mcf(gen_cfg, txt, summary=False)
        # Always use a classifier for the discrete treatments
        classif = RandomForestClassifier(**params_rfc)

        # Train on the training data
        classif.fit(x_train_np, d_train_np.ravel())
        feature_map.prop_model = classif

        # Predict the probabilities with the features of the prediction data

        prop_all = predict_proba_aligned(classif, x_predict_np, d_values,
                                         dtype=np.float32, zero_tol=zero_tol,
                                         )
        if with_output and d_in_predict_df:
            score = classif.score(x_predict_np, d_predict_np)
            txt = (f'\nOut-of-sample accuracy of propensity score: {score:.2%} '
                   '(score method of RandomForestClassifier by scikit-learn)'
                   )
            print_mcf(gen_cfg, txt, summary=False)

        # First category skipped becaused probabilities add up to 1
        prop_score_np = prop_all[:, 1:]
    else:
        prop_score_np = None

    # Retained score models and their standardisation both use the training origin.
    if not relative_prog_score and prog_score_np is not None and feature_map.prog_origin:
        prog_score_np = prog_score_np.astype(np.float64) + feature_map.prog_origin
    return prog_score_np, prop_score_np


def compute_ba_arrays(mcf_: 'ModifiedCausalForest', *,
                      train_df: pd.DataFrame,
                      predict_df: pd.DataFrame,
                      additional_data: tuple[pd.DataFrame, pd.DataFrame] | None = None,
                      ) -> tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike, ArrayLike, ArrayLike,
                                 dict[str, BaFeatureMap]]:
    """Fit and retain the feature map for each round before forest chunking."""
    def prepare(train: pd.DataFrame, outcome: pd.DataFrame) -> tuple[BaArrays, BaFeatureMap]:
        """Scale outcome features once and keep that same map for future targets."""
        feature_map = make_ba_feature_map(mcf_)
        if mcf_.p_ba_cfg.ridge:
            (feature_map.ridge_multipliers,
             feature_map.ridge_calibration) = mcf_bat.calibrate_ridge(mcf_, train)
        arrays = compute_scores_x(mcf_, train, outcome, feature_map=feature_map,
                                  relative_prog_score=True)
        feature_map.residuals, feature_map.residual_info = mcf_bav.prepare_ba_residuals(
            mcf_, train, outcome, feature_map, arrays[0], relative_prog_score=True)
        scaled = []
        for name, block in zip(('prog', 'prop', 'x'), arrays):
            if block is not None:
                centre = np.mean(block, axis=0, dtype=np.float64)
                scales = np.std(block, axis=0, dtype=np.float64)
                # A constant outcome column has zero centred values. Retain target
                # differences; support checks are separate from feature preparation.
                scales = np.where(scales > feature_map.zero_tol, scales, 1.0)
                feature_map.scaling[name] = centre, scales
                block = ((block - centre) / scales).astype(np.float32)
            scaled.append(block)
        return (scaled[0], scaled[1], scaled[2]), feature_map

    regular, regular_map = prepare(train_df, predict_df)
    feature_maps = {'regular': regular_map}
    if mcf_.gen_cfg.any_eff:
        train_add, predict_add = ((predict_df, train_df) if additional_data is None
                                  else additional_data)
        additional, feature_maps['additional'] = prepare(train_add, predict_add)
    else:
        additional = (None, None, None)
    return (*regular, *additional, feature_maps)
