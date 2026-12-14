"""
Contains functions for the estimation of various effect.

Created on Mon Jun 19 17:50:33 2023.

# -*- coding: utf-8 -*-
@author: MLechner
"""
from copy import deepcopy
from time import time
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray, DTypeLike
from scipy.stats import t
from scipy.special import erfc                                              # pylint: disable=E0611
from sklearn.base import BaseEstimator, is_classifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from mcf.mcf_cluster_inference import score_variance
from mcf import mcf_version_inference as mcf_vi
from mcf import mcf_print_stats as mcf_ps
from mcf import mcf_estimation_generic as mcf_est_g

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg
    from mcf.mcf_init_predict import PCfg

type Number = int | float | np.integer | np.floating
type ScoreInst =  BaseEstimator | float | np.floating | int | np.integer | None
type ScoreScaler = StandardScaler | None


def effect_from_potential(pot_y: NDArray[Any],
        pot_y_var: mcf_vi.Variance,
        d_values_in: list[int, float] | NDArray[np.floating | np.integer], *,
        se_yes: bool = True,
        continuous: bool = False,
        return_comparison: bool = True,
        sequential: bool = False,
        sequential_dic: dict | None = None,
        effect_var: NDArray[Any] | None = None,
        d_sub_values: list[int, float] | NDArray[np.floating | np.integer] | None = None,
        ) -> tuple[NDArray[Any],
                   NDArray[Any] | list[Any] | None,
                   NDArray[Any] | list[Any] | None,
                   NDArray[Any] | list[Any] | None,
                   NDArray[Any] | list[Any] | None,
                   ]:
    """Compute effects and stats from potential outcomes.

    Parameters
    ----------
    pot_y_ao : Numpy array. Potential outcomes.
    pot_y_var_ao : Numpy array. Variance of potential outcomes.
    d_values_in : List. Treatment values.
    se_yes : Bool. Compute standard errors. Default is True.
    continuous: Bool. Continuous treatment. Default is False.
    return_comparison: Bool. Return an array indicating the treatments that are
                             compared. Default is True.

    Returns
    -------
    est : Numpy array. Point estimates.
    se : Numpy array. Standard error.
    t_val : Numpy array. t-value.
    p_val : Numpy array.
    ...

    """
    d_values = d_values_in if d_sub_values is None else joint_d_values(
        d_values_in, d_sub_values)

    if effect_var is not None and (continuous or sequential):
        raise ValueError('Explicit effect variances require discrete treatment contrasts.')
    if effect_var is not None and effect_var.shape != (len(d_values) * (len(d_values)-1) // 2,):
        raise ValueError('Incorrect effect variance shape or comparison count.')

    if sequential:
        if continuous:
            raise NotImplementedError('QIATEs are not yet implemented for continuous treatments.')
        # dim of pot_y: (no_of_comparisons, 2)
        est = pot_y[:, 1] - pot_y[:, 0]
        if se_yes:
            var = mcf_vi.pair_variance(pot_y_var, 0, 1, axis=1)
            stderr, t_val, p_val = compute_inference(est, var)
        else:
            stderr = t_val = p_val = None
        if return_comparison:
            m = est.shape[0]  # size by what we actually computed
            d_vals = np.asarray(d_values)
            comparison = np.empty((m, 2), dtype=d_vals.dtype)
            # no_of_comparisons = round(len(d_values) * (len(d_values) - 1) / 2)
            # comparison = np.empty((no_of_comparisons, 2), dtype=np.int32)
            for _, values in sequential_dic.items():
                comparison[values[0], 0] = d_vals[values[2]]
                comparison[values[0], 1] = d_vals[values[1]]
        else:
            comparison = None
    else:
        if continuous:
            est = pot_y[1:] - pot_y[:-1]
            if se_yes:
                var = mcf_vi.adjacent_effect_variance(pot_y_var)
                stderr, t_val, p_val = compute_inference(est, var)
            else:
                stderr = t_val = p_val = None

            if return_comparison:
                d_vals = np.asarray(d_values)
                # pairs are (t_{i+1}, t_i)
                comparison = np.column_stack((d_vals[1:], d_vals[:-1])).astype(d_vals.dtype,
                                                                               copy=False
                                                                               )
            else:
                comparison = None

        else:  # Optimized for discrete case
            no_of_treat = len(d_values)
            idx, jnd = np.triu_indices(no_of_treat, k=1)
            est = pot_y[jnd] - pot_y[idx]
            if se_yes:
                var = (mcf_vi.effect_variance(pot_y_var) if effect_var is None
                       else effect_var)
                stderr, t_val, p_val = compute_inference(est, var)
            else:
                stderr = t_val = p_val = None
            if return_comparison:
                d_vals = np.asarray(d_values)
                comparison = np.empty((idx.size, 2), dtype=d_vals.dtype)
                comparison[:, 0] = d_vals[jnd]
                comparison[:, 1] = d_vals[idx]
            else:
                comparison = None

    return est, stderr, t_val, p_val, comparison


def compute_inference_080(estimate: NDArray[Any],
                          variance: NDArray[Any]
                          ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Compute inference."""
    # This functions requires that RuntimeWarning are turned to exceptions
    # in the calling code. Otherwise it will not use the except block.
    # It is not done here, because of run-time considerations, as when this
    # function is called in large loops it may not be efficient to change
    # warnings too often.
    constant = 0.000001

    # Check if estimate contains NaNs
    mask_est = np.isnan(estimate)
    if mask_est.any():
        estimate = np.where(mask_est,  0, estimate)

    # Check if variance contains NaNs
    mask_var = np.isnan(variance) | (variance < constant)
    if mask_var.any():
        variance = np.where(mask_var,  constant, variance)

    # In case there are still issues with divisions
    try:
        stderr = np.sqrt(variance)
    except RuntimeWarning:
        if len(estimate) == 1:
            try:
                stderr = 100 * np.abs(estimate + constant)
            except RuntimeWarning:
                stderr = 100
        else:
            stderr = np.zeros_like(estimate)
            for idx, est in enumerate(estimate):
                try:
                    stderr[idx] = np.sqrt(variance[idx])
                except RuntimeWarning:
                    stderr[idx] = 100 * np.abs(estimate[idx] + constant)

    try:
        t_val = np.abs(estimate / stderr)
    except RuntimeWarning:
        if len(estimate) == 1:
            t_val = 0
            try:
                stderr = 100 * np.abs(estimate + constant)
            except RuntimeWarning:
                stderr = 100
        else:
            t_val = np.zeros_like(estimate)
            for idx, est in enumerate(estimate):
                try:
                    t_val[idx] = est / stderr[idx]
                except RuntimeWarning:
                    continue
    p_val = t.sf(t_val, 1_000_000) * 2

    return stderr, t_val, p_val


def compute_inference(estimate: NDArray[Any],
                      variance: NDArray[Any], *,
                      var_floor: float = 0.0
                      ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Compute inference."""
    est = np.array(estimate, dtype=float, copy=True)  # local copy
    var = np.array(variance, dtype=float, copy=True)

    np.nan_to_num(est, copy=False, nan=0.0)
    np.nan_to_num(var, copy=False, nan=np.nan)  # Preserve unavailable variance.
    np.maximum(var, var_floor, out=var)   # clip negatives to floor

    stderr = np.sqrt(var)
    t_val = np.divide(np.abs(est), stderr, out=np.full_like(est, np.nan), where=stderr > 0)
    p_val = erfc(np.abs(t_val) / np.sqrt(2.0))  # two-sided normal tail; more efficient

    return stderr, t_val, p_val


def aggregate_pots(mcf_: 'ModifiedCausalForest',
                   y_pot_f: NDArray[Any] | list[NDArray[Any]],
                   y_pot_var_f: NDArray[Any] | list[NDArray[Any]], *,
                   txt: str,
                   effect_dic: dict,
                   fold: int,
                   pot_is_list: bool = False,
                   title: str = '',
                   ) -> tuple[dict, float]:
    """Aggregate the effects from the independent training data folds."""
    start_time = time()
    first_fold = fold == 0
    last_fold = fold == mcf_.cf_cfg.folds - 1
    if pot_is_list:
        len_list = len(y_pot_f)
    w_text = f'\n\n{title}: Analysis of weights in fold {fold}\n'
    if first_fold:
        if pot_is_list:
            effect_dic = {'y_pot': [0] * len_list, 'y_pot_var': [0] * len_list,
                          'txt_weights': [''] * len_list
                          }
        else:
            effect_dic = {'y_pot': 0, 'y_pot_var': 0, 'txt_weights': ''}
    if pot_is_list:
        y_pot = deepcopy(effect_dic['y_pot'])
        effect_dic['y_pot'] = [y_pot[idx] + val for idx, val in enumerate(y_pot_f)]
        if y_pot_var_f is not None:
            y_pot_var = deepcopy(effect_dic['y_pot_var'])
            effect_dic['y_pot_var'] = [mcf_vi.add(y_pot_var[idx], val)
                                     for idx, val in enumerate(y_pot_var_f)]
    else:
        effect_dic['y_pot'] += y_pot_f
        if y_pot_var_f is not None:
            effect_dic['y_pot_var'] = mcf_vi.add(effect_dic['y_pot_var'], y_pot_var_f)
    if last_fold:   # counting folds starts with 0
        if pot_is_list:
            y_pot = deepcopy(effect_dic['y_pot'])
            effect_dic['y_pot'] = [x / (fold + 1) for x in y_pot]
            if y_pot_var_f is not None:
                y_pot_var = deepcopy(effect_dic['y_pot_var'])
                effect_dic['y_pot_var'] = [mcf_vi.scale(x, 1 / ((fold + 1) ** 2))
                                         for x in y_pot_var]
        else:
            effect_dic['y_pot'] /= (fold + 1)
            if y_pot_var_f is not None:
                effect_dic['y_pot_var'] = mcf_vi.scale(
                    effect_dic['y_pot_var'], 1 / ((fold + 1) ** 2))
    if pot_is_list:
        txt_all = deepcopy(effect_dic['txt_weights'])
        effect_dic['txt_weights'] = [txt_all[idx] + w_text + val for idx, val in enumerate(txt)]
    else:
        effect_dic['txt_weights'] += w_text + txt

    return effect_dic, time() - start_time


def average_vals(dict_list: dict) -> dict:
    """Average effect dictionary if needed and remove list around it."""
    def avg_pots(est0: list | NDArray[Any],
                 est1: list | NDArray[Any],
                 var0: list | NDArray[Any] | None,
                 var1: list | NDArray[Any] | None,
                 ) -> tuple[list | NDArray[Any], list | NDArray[Any]]:
        """Average 2 potentials, and their variances."""
        if isinstance(est0, list):
            est = [None] * len(est0)
            if var0 is not None:
                var = [None] * len(est0)
            for idx, est0_ in enumerate(est0):
                est[idx] = (est0_ + est1[idx]) / 2
                if var0 is not None:
                    var[idx] = mcf_vi.scale(mcf_vi.add(var0[idx], var1[idx]), 0.5)
        else:
            est = (est0 + est1) / 2
            var = mcf_vi.scale(mcf_vi.add(var0, var1), 0.5) if var0 is not None else None

        return est, var

    def merge_text(txt_list0: list[str] | str, txt_list1: list[str] | str) -> list[str] | str:
        """Merge text."""
        if isinstance(txt_list0, list):
            txt_list = [None] * len(txt_list0)
            for idx, txt0 in enumerate(txt_list0):
                txt_list[idx] = txt0 + '\n' + txt_list1[idx]
        else:
            txt_list = txt_list0 + '\n' + txt_list1

        return txt_list

    if dict_list[0] is None:
        return None

    if len(dict_list) == 1:
        return dict_list[0]

    # Average the respective elements in both elements of the list

    avg_dict = {}
    if dict_list[1] is None:
        avg_dict['y_pot'], avg_dict['y_pot_var'] = avg_pots(dict_list[0]['y_pot'], 0,
                                                            dict_list[0]['y_pot_var'], 0,
                                                            )
        avg_dict['txt_weights'] = merge_text(dict_list[0]['txt_weights'], '')
    else:
        avg_dict['y_pot'], avg_dict['y_pot_var'] = avg_pots(dict_list[0]['y_pot'],
                                                            dict_list[1]['y_pot'],
                                                            dict_list[0]['y_pot_var'],
                                                            dict_list[1]['y_pot_var'],
                                                            )
        avg_dict['txt_weights'] = merge_text(dict_list[0]['txt_weights'],
                                             dict_list[1]['txt_weights'],
                                             )

    return avg_dict


def add_with_list(pot_all: list[NDArray[Any]],
                  pot_add: list[NDArray[Any]]
                  ) -> list[NDArray[Any]]:
    """Add potential to previous if both contained in lists."""
    return [pot_all[idx] + val for idx, val in enumerate(pot_add)]


def weight_var(w0_dat: NDArray[Any],
               y_dat: NDArray[Any],
               cl_dat: NDArray[Any] | None,
               p_cfg: 'PCfg', *,
               normalize: bool = True,
               w_for_diff: NDArray[Any] | None = None,
               w_reference: NDArray[Any] | None = None,
               unit_reference: bool = False,
               bootstrap: int = 0,
               keep_some_0: bool = False,
               se_yes: bool = True,
               keep_all: bool = False,
               zero_tol: float = 1e-10,
               sum_tol: float = 1e-8,
               residual_dat: NDArray[Any] | None = None,
               auxiliary_residuals: bool = False,
               keep_point_weights: bool = False,
               seed: int = 123345,
               min_obs: int = 5,
               ) -> tuple[NDArray[Any] | float, NDArray[Any] | float | None, NDArray[Any],]:
    """Generate the weight-based variance.

    Parameters
    ----------
    w0_dat : Numpy array. Weights.
    y_dat : Numpy array. Outcomes.
    cl_dat : Numpy array. Cluster indicator.
    p_cfg : PCfg dtaclass. Parameters.
    normalize : Boolean. Normalisation. Default is True.
    w_for_diff : Numpy array. weights used for difference when clustering.
                 Default is None.
    w_reference : Numpy array or None. Weights of the subtracted normalized mean.
                  Supply with normalize=False for joint contrast inference.
    unit_reference : Boolean. Both components of the contrast represent unit-mass means.
    bootstrap: Int. If > 1: Use bootstrap instead for SE estimation.
    keep_some_0, se_yes, keep_all: Booleans.
    ...

    Returns
    -------
    est, variance, w_ret

    Notes
    -----
    For analytic SEs of normalized means, center outcomes at their weighted mean
    before estimating conditional moments or weighted contributions. This is a
    ratio linearization; point estimates use the original outcomes. Auxiliary
    residuals change only the analytic variance. With keep_point_weights, the BA
    point estimate uses every supplied coefficient; variance filtering is unchanged.
    With w_reference, use joint ratio linearisation for a difference of normalised
    means unless auxiliary residuals are supplied. IV-scaled weights retain their
    existing variance calculation.
    """
    if w_reference is not None:
        if normalize or w_for_diff is not None:
            raise ValueError('Contrast inference requires normalize=False and w_for_diff=None.')
        return weight_var_contrast(w0_dat, y_dat, cl_dat, p_cfg, w_reference,
                                  bootstrap=bootstrap, keep_some_0=keep_some_0, se_yes=se_yes,
                                  keep_all=keep_all, zero_tol=zero_tol, sum_tol=sum_tol,
                                  seed=seed, min_obs=min_obs, residual_dat=residual_dat,
                                  unit_reference=unit_reference)

    if (p_cfg.cluster_std and cl_dat is not None and bootstrap < 1
            and w_for_diff is None):
        return weight_var_clustered(w0_dat, y_dat, cl_dat, p_cfg,
                                    normalize=normalize, keep_some_0=keep_some_0, se_yes=se_yes,
                                    keep_all=keep_all, zero_tol=zero_tol, sum_tol=sum_tol,
                                    residual_dat=residual_dat, seed=seed, min_obs=min_obs)

    w_dat = np.array(w0_dat, dtype=np.float64 if normalize else None, copy=True)

    if p_cfg.cluster_std and cl_dat is not None and bootstrap < 1:
        r_dat = None if residual_dat is None else residual_dat.copy()

        # w_dat already includes any sampling-weight adjustment.
        w_dat, y_dat, _, _, residual_dat = aggregate_cluster_nonzero_w(
            cl_dat, w_dat, y_dat=y_dat.copy(), r_dat=r_dat, norma=normalize,
            zero_tol=zero_tol, sum_tol=sum_tol,
            )
        if w_for_diff is not None:
            w_dat = w_dat - w_for_diff

    if not se_yes:
        keep_some_0, bootstrap = False, 0

    origin = 0.
    if normalize:
        total = w_dat.sum()
        if abs(total) > sum_tol:
            w_dat /= abs(total)
            # Restore the common level exactly, including when small coefficients are filtered.
            first = 0 if abs(w_dat[0]) > zero_tol else np.argmax(np.abs(w_dat))
            anchor = np.asarray(y_dat[first], dtype=np.float64)
            y_dat = np.subtract(y_dat, anchor, dtype=np.float64)
            origin = anchor if total > 0 else -anchor
    w_ret = w_dat  # Already a private copy, in the original observation order.

    residual_vec = None if residual_dat is None else np.asarray(residual_dat).reshape(-1)
    if residual_vec is not None and residual_vec.shape != w_dat.shape:
        raise ValueError('Residuals and estimation weights must have equal length.')

    if residual_vec is not None and bootstrap < 2 and not auxiliary_residuals:
        # Preserve the existing treatment-version regression residual path.
        est = np.asarray(origin).item() + np.dot(w_dat, np.asarray(y_dat).reshape(-1))
        variance = np.dot(w_dat**2, residual_vec**2) if se_yes else None
        return est, variance, w_ret

    # Early fast-path (no SEs, no bootstrap, no conditional var, no clustering)
    if ((not se_yes) and (bootstrap < 1) and (not p_cfg.cond_var) and (not p_cfg.cluster_std)):
        est = float(origin + w_dat @ y_dat)

        return est, None, w_ret

    est_full = origin + np.dot(w_dat, y_dat) if keep_point_weights else None
    if keep_all:
        w_nonzero = np.ones_like(w_dat, dtype=bool)
    else:
        w_nonzero = np.abs(w_dat) > zero_tol  # use non-zero only to speed up

    only_copy = np.all(w_nonzero)
    if keep_some_0 and not only_copy:  # to possibly improve variance estimate
        sum_nonzero = w_nonzero.sum()
        obs_all = len(w_dat)
        sum_0 = obs_all - sum_nonzero
        zeros_to_keep = 0.05 * obs_all  # keep to 5% of all obs as zeros
        zeros_to_switch = round(sum_0 - zeros_to_keep)
        if zeros_to_switch <= 2:
            only_copy = True
        else:
            ind_of_0 = np.where(~w_nonzero)[0]
            rng = np.random.default_rng(seed=seed)
            ind_to_true = rng.choice(ind_of_0, size=zeros_to_switch, replace=False)
            w_nonzero[ind_to_true] = True

    if only_copy:
        w_dat2 = w_dat
    else:
        w_dat2, y_dat = w_dat[w_nonzero], y_dat[w_nonzero]

    obs = len(w_dat2)
    est = est_full if keep_point_weights else np.dot(w_dat2, y_dat)
    if not keep_point_weights and obs and normalize and abs(total) > sum_tol:
        if only_copy:
            est += origin
        else:
            # Thresholding can change the mass represented by the retained coefficients.
            retained = w_dat2.sum()
            if abs(retained) > sum_tol:
                est = origin + est * (np.sign(total) / retained)
            else:
                est += anchor * retained

    if residual_vec is not None and bootstrap < 2 and auxiliary_residuals:
        # Variance uses every supplied coefficient independently of point filtering.
        # Include every supplied coefficient, including small and signed weights.
        if se_yes:
            contributions = np.asarray(w_dat, dtype=np.float64) * residual_vec
            variance = float(np.dot(contributions, contributions))
        else:
            variance = None
        return est, variance, w_ret

    if obs < min_obs:
        variance = np.nan if se_yes else None

        return est, variance, w_ret

    if se_yes:
        if bootstrap > 1:
            if p_cfg.cluster_std and cl_dat is not None:
                cl_sub = cl_dat if only_copy else cl_dat[w_nonzero]
                cl_sub = cl_sub.reshape(-1)
                unique_cl_id, inverse = np.unique(cl_sub, return_inverse=True)
                obs_cl = unique_cl_id.size

                # Micro-speedup: precompute indices per cluster
                clusters_idx = [np.where(inverse == j)[0] for j in range(obs_cl)]

            rng = np.random.default_rng(seed=seed)
            est_b = np.empty(bootstrap)
            for b_idx in range(bootstrap):
                if p_cfg.cluster_std and cl_dat is not None:
                    idx_cl = rng.integers(0, high=obs_cl, size=obs_cl)
                    # concatenate precomputed groups (much faster than per-loop boolean scans)
                    idx = np.concatenate([clusters_idx[j] for j in idx_cl])
                else:
                    idx = rng.integers(0, high=obs, size=obs)
                w_b = w_dat2[idx].copy()
                if normalize:
                    sum_w_b = np.sum(w_b)
                    if abs(sum_w_b) <= sum_tol:
                        return est, np.nan, w_ret
                    w_b /= sum_w_b
                est_b[b_idx] = np.dot(w_b, y_dat[idx])
            variance = np.var(est_b)
        else:
            y_var = np.asarray(y_dat).reshape(-1)
            sum_w_var = np.sum(w_dat2)
            if normalize and abs(sum_w_var) > sum_tol:
                # Linearize the normalized mean: w_i * (y_i - weighted_mean).
                y_var = y_var - np.dot(w_dat2, y_var) / sum_w_var
            if p_cfg.cond_var:
                sort_ind = np.argsort(w_dat2, kind='stable')
                y_s, w_s = y_var[sort_ind], w_dat2[sort_ind]
                if p_cfg.knn:
                    k = int(round(p_cfg.knn_const * np.sqrt(obs) * 2))
                    k = max(p_cfg.knn_min_k, min(k, obs // 2))
                    exp_y_cond_w, var_y_cond_w = mcf_est_g.knn_weight_moments(y_s, w_s, k)
                else:
                    band = (mcf_est_g.bandwidth_nw_rule_of_thumb(w_s, kernel=p_cfg.nw_kern,
                                                                 zero_tol=zero_tol,
                                                                 ) * p_cfg.nw_bandw
                            )
                    exp_y_cond_w = mcf_est_g.nadaraya_watson(y_s, w_s, w_s, p_cfg.nw_kern, band)
                    var_y_cond_w = mcf_est_g.nadaraya_watson((y_s - exp_y_cond_w)**2, w_s, w_s,
                                                             p_cfg.nw_kern, band
                                                             )
                variance = np.dot(w_s**2, var_y_cond_w) + obs * np.var(w_s * exp_y_cond_w)
            else:
                variance = obs * np.var(w_dat2 * y_var)
            variance *= obs / (obs-1)  # Finite sample adjustm.
    else:
        variance = None

    return est, variance, w_ret


def weight_var_clustered(w0_dat: NDArray[Any],
                         y_dat: NDArray[Any],
                         cl_dat: NDArray[Any],
                         p_cfg: 'PCfg', *,
                         normalize: bool = True,
                         keep_some_0: bool = False,
                         se_yes: bool = True,
                         keep_all: bool = False,
                         zero_tol: float = 1e-10,
                         sum_tol: float = 1e-8,
                         residual_dat: NDArray[Any] | None = None,
                         seed: int = 123345,
                         min_obs: int = 5,
                         ) -> tuple[float, float | None, NDArray[np.float64]]:
    """Compute analytical clustered inference without dividing by cluster weight totals.

    Normalized means use cluster sums of ratio-linearized contributions. Regression
    residuals use sums of weighted residuals. Conditional moments concern the cluster
    contributions, ordered by cluster weight totals. A cluster with cancelling weights
    remains in the variance sample if it contains any nonzero individual weights.
    """
    weights = np.asarray(w0_dat, dtype=np.float64).reshape(-1)
    outcome = np.asarray(y_dat, dtype=np.float64).reshape(-1)
    clusters = np.asarray(cl_dat).reshape(-1)
    if weights.size != outcome.size or weights.size != clusters.size:
        raise ValueError('Weights, outcomes and cluster indicators must have equal length.')
    residual = None if residual_dat is None else np.asarray(residual_dat).reshape(-1)
    if residual is not None and residual.size != weights.size:
        raise ValueError('Residuals must contain one value per observation.')

    cluster_values, inverse = np.unique(clusters, return_inverse=True)
    no_clusters = cluster_values.size
    nonzero = np.abs(weights) > zero_tol
    selected = inverse[nonzero]
    weights, outcome = weights[nonzero], outcome[nonzero]
    sum_weights = float(weights.sum())
    valid_total = abs(sum_weights) > sum_tol
    origin = 0.
    if normalize and valid_total:
        weights = weights / sum_weights
        origin = outcome[0]
        outcome = outcome - origin
    w_ret = np.bincount(selected, weights=weights, minlength=no_clusters)
    est = float(origin + np.dot(weights, outcome))
    if not se_yes:
        return est, None, w_ret
    if not weights.size or (normalize and not valid_total):
        return est, np.nan, w_ret

    if residual is not None:
        residual = residual[nonzero]
        if np.any(np.abs(weights * residual) > zero_tol):
            # Retain the regression variance convention, without a new small-sample factor.
            scores = np.bincount(selected, weights=weights * residual, minlength=no_clusters)
            return est, float(np.dot(scores, scores)), w_ret

    observed = np.zeros(no_clusters, dtype=bool)
    observed[selected] = True
    keep = np.ones(no_clusters, dtype=bool) if keep_all else observed
    if keep_some_0 and not keep_all:
        zeros = np.flatnonzero(~keep)
        count = min(zeros.size, round(0.05 * no_clusters))
        if count:
            rng = np.random.default_rng(seed)
            keep[rng.choice(zeros, size=count, replace=False)] = True
    obs = int(keep.sum())
    if obs < max(2, min_obs):
        return est, np.nan, w_ret

    if normalize:
        centered = outcome - np.dot(weights, outcome) / weights.sum()
        contributions = weights * centered
    else:
        contributions = weights * outcome
    scores = np.bincount(selected, weights=contributions, minlength=no_clusters)[keep]
    variance = score_variance(scores, w_ret[keep], p_cfg, zero_tol=zero_tol)
    return est, variance, w_ret



def weight_var_contrast(w_diff: NDArray[Any],
                        y_dat: NDArray[Any],
                        cl_dat: NDArray[Any] | None,
                        p_cfg: 'PCfg',
                        w_reference: NDArray[Any], *,
                        bootstrap: int = 0,
                        keep_some_0: bool = False,
                        se_yes: bool = True,
                        keep_all: bool = False,
                        zero_tol: float = 1e-10,
                        sum_tol: float = 1e-8,
                        seed: int = 123345,
                        min_obs: int = 5,
                        residual_dat: NDArray[Any] | None = None,
                        unit_reference: bool = False,
                        ) -> tuple[float, float | None, NDArray[np.float64]]:
    """Estimate a contrast and its joint ratio-linearized variance.

    The first component has weights w_diff + w_reference, the second w_reference.
    For a difference of unit-mass means, normalize both rows and remove a common outcome level.
    Otherwise retain the supplied component totals in the point estimate and bootstrap draws.
    Conditional moments concern the joint linearized contributions, ordered by
    contrast weight. Clustering sums contributions before estimating the variance.
    A bootstrap draw with a zero component denominator makes the variance unavailable.
    Supplied residuals instead give the analytic conditional variance of the final
    difference weights. Explicit bootstrap settings retain their existing calculation.
    """
    w_diff = np.asarray(w_diff, dtype=np.float64).reshape(-1)
    w_b = np.asarray(w_reference, dtype=np.float64).reshape(-1)
    y_dat = np.asarray(y_dat, dtype=np.float64).reshape(-1)
    if w_diff.shape != w_b.shape or w_diff.shape != y_dat.shape:
        raise ValueError('Contrast weights, reference weights and outcomes must have equal length.')
    cl_use = None if cl_dat is None else np.asarray(cl_dat).reshape(-1)
    if cl_use is not None and cl_use.size != y_dat.size:
        raise ValueError('Cluster indicators and outcomes must have equal length.')

    w_a = w_diff + w_b
    if unit_reference:
        total_a, total_b = w_a.sum(), w_b.sum()
        if abs(total_a) > sum_tol and abs(total_b) > sum_tol:
            w_a = w_a / total_a
            w_b = w_b / total_b
            w_diff = w_a - w_b
            first = 0 if abs(w_b[0]) > zero_tol else np.argmax(np.abs(w_b))
            y_dat = y_dat - y_dat[first]
    est = float(np.dot(w_diff, y_dat))
    w_ret = w_diff.copy()
    clustered = p_cfg.cluster_std and cl_use is not None
    if clustered and bootstrap < 2:
        _, inverse_all = np.unique(cl_use, return_inverse=True)
        w_ret = np.bincount(inverse_all, weights=w_diff)
    if not se_yes:
        return est, None, w_ret
    if residual_dat is not None and bootstrap < 2:
        residuals = np.asarray(residual_dat, dtype=np.float64).reshape(-1)
        if residuals.shape != w_diff.shape:
            raise ValueError('Residuals and contrast weights must have equal length.')
        contributions = w_diff * residuals
        if clustered:
            contributions = np.bincount(inverse_all, weights=contributions)
        return est, float(np.dot(contributions, contributions)), w_ret
    if not np.any(w_diff):
        variance = 0.0 if abs(w_b.sum()) > sum_tol else np.nan
        return est, variance, w_ret

    # Equal component weights may still have nonzero influence when their means differ.
    keep = np.ones(w_diff.size, dtype=bool) if keep_all else (
        (np.abs(w_a) > zero_tol) | (np.abs(w_b) > zero_tol))
    if keep_some_0 and not keep_all:
        zeros = np.flatnonzero(~keep)
        count = min(zeros.size, round(0.05 * w_diff.size))
        if count:
            rng_keep = np.random.default_rng(seed)
            keep[rng_keep.choice(zeros, size=count, replace=False)] = True
    w_a, w_b, y_use = w_a[keep], w_b[keep], y_dat[keep]
    difference = w_diff[keep]
    if not y_use.size:
        return est, np.nan, w_ret

    # A common anchor improves numerical stability and cancels from each contribution.
    first = 0 if abs(w_a[0]) > zero_tol or abs(w_b[0]) > zero_tol else np.argmax(np.abs(w_b))
    y_use = y_use - y_use[first]
    ay, by = w_a * y_use, w_b * y_use
    if clustered:
        _, inverse = np.unique(cl_use[keep], return_inverse=True)
        w_a = np.bincount(inverse, weights=w_a)
        w_b = np.bincount(inverse, weights=w_b)
        ay = np.bincount(inverse, weights=ay)
        by = np.bincount(inverse, weights=by)
        difference = np.bincount(inverse, weights=difference)

    obs = w_a.size
    sum_a, sum_b = float(w_a.sum()), float(w_b.sum())
    if obs < max(2, min_obs) or abs(sum_a) <= sum_tol or abs(sum_b) <= sum_tol:
        return est, np.nan, w_ret

    if bootstrap > 1:
        rng = np.random.default_rng(seed)
        estimates = np.empty(bootstrap)
        for idx in range(bootstrap):
            sample = rng.integers(0, obs, size=obs)
            den_a, den_b = w_a[sample].sum(), w_b[sample].sum()
            if abs(den_a) <= sum_tol or abs(den_b) <= sum_tol:
                return est, np.nan, w_ret
            estimates[idx] = (sum_a * ay[sample].sum() / den_a
                              - sum_b * by[sample].sum() / den_b)
        return est, float(np.var(estimates)), w_ret

    mean_a, mean_b = ay.sum() / sum_a, by.sum() / sum_b
    influence = (ay - w_a * mean_a) - (by - w_b * mean_b)
    scale = np.abs(w_a) + np.abs(w_b) if p_cfg.cond_var and p_cfg.knn else None
    variance = score_variance(influence, difference, p_cfg, zero_tol=zero_tol, weight_scale=scale)
    return est, variance, w_ret


def aggregate_cluster_nonzero_w(cl_dat: NDArray[Any],
                                w_dat: NDArray[Any], *,
                                y_dat: NDArray[Any] | None = None,
                                r_dat: NDArray[Any] | None = None,
                                norma: bool = True,
                                w2_dat: NDArray[Any] | None = None,
                                sweights: NDArray[Any] | None = None,
                                y2_compute: bool = False,
                                zero_tol: float = 1e-10,
                                sum_tol: float = 1e-8,
                                ) -> tuple[NDArray[Any], NDArray[Any] | None,
                                           NDArray[Any], NDArray[Any] | None, NDArray[Any] | None,
                                           ]:
    """Aggregate weighted cluster means.

    Parameters
    ----------
    cl_dat : Numpy array. Cluster indicator.
    w_dat : Numpy array. Weights.
    y_dat : Numpy array. Outcomes.
    ...

    Returns
    -------
    w_agg : Numpy array. Aggregated weights. Normalised to one.
    y_agg : Numpy array. Aggregated outcomes.
    w_agg2 : Numpy array. Aggregated weights. Normalised to one.
    y_agg2 : Numpy array. Aggregated outcomes.
    ....
    """
    cluster_no = np.unique(cl_dat)
    no_cluster = len(cluster_no)
    w_nonzero = np.abs(w_dat) > zero_tol

    if y_dat is None:
        y_agg = None
    else:
        if y_dat.ndim == 1:
            y_dat = np.reshape(y_dat, (-1, 1))
        q_obs = np.size(y_dat, axis=1)
        y_agg = np.zeros((no_cluster, q_obs))

    if r_dat is not None:
        r_dat = np.asarray(r_dat)
        if r_dat.ndim == 1:
            r_dat = r_dat.reshape(-1, 1)
        if r_dat.shape != (len(w_dat), 1):
            raise ValueError('Cluster residuals must have shape (n,) or (n, 1).')
    r_agg = None if r_dat is None else np.zeros((no_cluster, 1))

    y2_agg = np.copy(y_agg) if y2_compute else None
    w_agg = np.zeros(no_cluster)
    if w2_dat is not None:
        w2_agg = np.zeros(no_cluster, dtype=w_dat.dtype)
        w2_nonzero = np.abs(w2_dat) > zero_tol
    else:
        w2_agg = None
        w2_nonzero = False
    for j, cl_ind in enumerate(cluster_no):
        in_cluster = (cl_dat == cl_ind).reshape(-1)
        in_cluster_nonzero = in_cluster & w_nonzero
        in_cluster_non_zero2 = in_cluster & w2_nonzero if y2_compute else None

        if np.any(in_cluster_nonzero):
            w_agg[j] = np.sum(w_dat[in_cluster_nonzero])
            if w2_dat is not None:
                w2_agg[j] = np.sum(w2_dat[in_cluster])
            if r_agg is not None:
                if sweights is None:
                    r_agg[j, 0] = (np.dot(w_dat[in_cluster_nonzero], r_dat[in_cluster_nonzero, 0])
                                   / w_agg[j]
                                   )
                else:
                    r_agg[j, 0] = (np.dot(
                        w_dat[in_cluster_nonzero] * sweights[in_cluster_nonzero].reshape(-1),
                        r_dat[in_cluster_nonzero, 0])
                        / w_agg[j]
                        )
            if y_dat is not None and np.any(in_cluster_nonzero):
                for odx in range(q_obs):
                    if sweights is None:
                        y_agg[j, odx] = (np.dot(w_dat[in_cluster_nonzero],
                                                y_dat[in_cluster_nonzero, odx])
                                         / w_agg[j]
                                         )
                        if y2_agg is not None:
                            y2_agg[j, odx] = (np.dot(w2_dat[in_cluster_non_zero2],
                                                     y_dat[in_cluster_non_zero2, odx])
                                              / w2_agg[j]
                                              )
                    else:
                        y_agg[j, odx] = (np.dot(
                            w_dat[in_cluster_nonzero] * sweights[in_cluster_nonzero].reshape(-1),
                            y_dat[in_cluster_nonzero, odx])
                            / w_agg[j]
                            )
                        if y2_agg is not None:
                            y2_agg[j, odx] = (np.dot(w2_dat[in_cluster_non_zero2]
                                                     * sweights[in_cluster_non_zero2].reshape(-1),
                                                     y_dat[in_cluster_non_zero2, odx]
                                                     ) / w2_agg[j]
                                              )
    if norma:
        sum_w_agg = np.sum(w_agg)
        if not -sum_tol < sum_w_agg < sum_tol:
            w_agg = w_agg / sum_w_agg
        if w2_dat is not None:
            sum_w2_agg = np.sum(w2_agg)
            if not 1 - sum_tol < sum_w2_agg < 1 + sum_tol:
                w2_agg = w2_agg / sum_w2_agg

    return w_agg, y_agg, w2_agg, y2_agg, r_agg


def analyse_weights(weights: NDArray[Any] | list[NDArray[Any]],
                    title: str | None,
                    gen_cfg: 'GenCfg',
                    p_cfg: 'PCfg', *,
                    gen_tv_total_treat: int | None = None,
                    ate: bool = True,
                    continuous: bool = False,
                    no_of_treat_cont: int | None = None,
                    d_values_cont: NDArray[Any] | None = None,
                    iv: bool = False,
                    zero_tol: float = 1e-10,
                    sum_tol: float = 1e-8,
                    line_length: int = 100,
                    min_obs: int = 5,
                    n_total: int | None = None,
                    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any],
                               NDArray[Any], NDArray[Any], NDArray[Any],
                               NDArray[Any], NDArray[Any], NDArray[Any],
                               str]:
    """Describe dense rows or stored coefficients with implicit zeros up to n_total."""
    txt = ''
    if ate:
        txt += '\n' * 2 + '=' * line_length
        if iv:
            txt += '\nAnalysis of weights: ' + title
        else:
            txt += '\nAnalysis of weights (normalised to add to 1): ' + title
    if gen_tv_total_treat is None:
        no_of_treat = no_of_treat_cont if continuous else gen_cfg.no_of_treat
    else:
        no_of_treat = gen_tv_total_treat

    nonzero = np.empty(no_of_treat, dtype=np.uint32)
    equalzero, mean_nonzero = np.empty_like(nonzero), np.empty(no_of_treat)
    std_nonzero, gini_all = np.empty_like(mean_nonzero), np.empty_like(mean_nonzero)
    gini_nonzero = np.empty_like(mean_nonzero)
    share_largest_q = np.zeros((no_of_treat, 3))
    sum_larger = np.zeros((no_of_treat, len(p_cfg.q_w)))
    obs_larger = np.zeros_like(sum_larger)
    for j in range(no_of_treat):
        w_j = weights[j]
        sum_w = w_j.sum()
        if not ((1 - sum_tol < sum_w < 1 + sum_tol) or (-zero_tol < sum_w < zero_tol)) and not iv:
            w_j = w_j / sum_w
        w_nonzero = w_j[np.abs(w_j) > zero_tol]
        n_nonzero = len(w_nonzero)
        nonzero[j] = n_nonzero
        n_all = len(w_j) if n_total is None else n_total
        equalzero[j] = n_all - n_nonzero
        mean_nonzero[j], std_nonzero[j] = np.mean(w_nonzero), np.std(w_nonzero)
        gini_all[j] = mcf_est_g.gini_coeff_all(w_j, n_total=n_total)
        gini_nonzero[j] = mcf_est_g.gini_coeff_all(w_nonzero)
        w_pos = np.abs(w_nonzero)  # Consider absolute size only
        w_pos_sum = w_pos.sum()
        if n_nonzero > min_obs:
            qqq = np.quantile(w_pos, (0.99, 0.95, 0.9))
            for i in range(3):
                share_largest_q[j, i] = (np.sum(w_pos[w_pos >= (qqq[i] - zero_tol)])
                                         / w_pos_sum * 100
                                         )
            for idx, val in enumerate(p_cfg.q_w):
                sum_larger[j, idx] = np.sum(w_pos[w_pos >= (val - zero_tol)]) / w_pos_sum * 100
                obs_larger[j, idx] = len(w_pos[w_pos >= (val - zero_tol)]) / n_nonzero * 100
        elif gen_cfg.with_output:
            txt += f'\nNot more than {min_obs} nonzero weights for treatment {j}.'
    if ate:
        txt += mcf_ps.txt_weight_stat(nonzero=nonzero, equalzero=equalzero,
                                      mean_nonzero=mean_nonzero, std_nonzero=std_nonzero,
                                      gini_all=gini_all, gini_nonzero=gini_nonzero,
                                      share_largest_q=share_largest_q, sum_larger=sum_larger,
                                      obs_larger=obs_larger, gen_cfg=gen_cfg, p_cfg=p_cfg,
                                      continuous=continuous, d_values_cont=d_values_cont,
                                      )
    return (nonzero, equalzero, mean_nonzero, std_nonzero, gini_all, gini_nonzero, share_largest_q,
            sum_larger, obs_larger, txt,
            )


def joint_d_values(main_values: list[int],
                   sub_values: list[list[int]],
                   as_string: bool = False,
                   ) -> list[int] | list[str]:
    """Keep legacy effect codes when unique, otherwise use positions in fitted pair order."""
    groups = zip(main_values, sub_values, strict=True)
    if as_string:
        return [f'{main}_{version}' for main, versions in groups for version in versions]

    codes = [int(main) * 1000 + int(version) for main, versions in groups for version in versions]
    if len(set(codes)) != len(codes):
        return list(range(len(codes)))
    return codes


def predict_proba_aligned(classif, x_np: NDArray[Any],
                          d_values: list[int | float] | NDArray[Any], *,
                          dtype: DTypeLike = np.float32,
                          zero_tol: float = 1e-10,
                          ) -> NDArray[np.floating]:
    """Predict class probabilities aligned to the global treatment-value order."""
    raw = classif.predict_proba(x_np)
    out = np.zeros((raw.shape[0], len(d_values)), dtype=dtype)

    classes = np.asarray(classif.classes_)
    for j, d_val in enumerate(d_values):
        pos = np.flatnonzero(np.isclose(classes, d_val, atol=zero_tol, rtol=zero_tol))
        if pos.size == 1:
            out[:, j] = raw[:, int(pos[0])]
        elif pos.size > 1:
            raise RuntimeError(
                f'Multiple classifier classes match treatment value {d_val}. '
                f'classes_={classes.tolist()}'
            )
        # If pos.size == 0, the class was absent in this fitted sample;
        # keep probability zero for this treatment.

    return out


def prognostic_score_train(*, y_np: NDArray,
                           x_np: NDArray,
                           d_np: NDArray,
                           params_classif: dict,
                           d_values: list[Number] | tuple[Number, ...],
                           cv_k: int | None,
                           boot: int,
                           mp_parallel: int,
                           obs_bigdata: int,
                           estimators: list[str] | tuple[str, ...] | None = None,
                           zero_tol: float,
                           ) -> tuple[list[ScoreInst], list[ScoreScaler]]:
    """Train prognostic scores (for each treatment)."""
    y_discrete = np.unique(y_np).shape[0] < 10
    d_np = np.asarray(d_np).reshape(-1)

    instances, scalers = [], []
    for d_treatment in d_values:

        # Train on the treatment group
        treatments = np.isclose(d_np, d_treatment, rtol=zero_tol, atol=zero_tol).squeeze()
        if not np.any(treatments):
            raise ValueError(f'No observations found for treatment value {d_treatment}.')
        x_tmp_np = x_np[treatments].copy()
        y_tmp_np = y_np[treatments].squeeze().copy()

        if x_tmp_np.shape[0] < 3:
            obj = np.average(y_tmp_np.ravel())
            scaler = None
            instances.append(obj)
            scalers.append(scaler)
            continue

        # Get a new clean instance
        if y_discrete:
            obj = mcf_est_g.NumericOutcomeClassifier(**params_classif)
            # train the model
            obj.fit(x_tmp_np, y_tmp_np)
            scaler = None
        else:
            # Find best estimator for continuous outcomes
            if cv_k is None:
                cv_k_treat = mcf_est_g.cv_k_update_train(cv_k, x_tmp_np.shape[0],)
            else:
                cv_k_treat = cv_k
            cv_k_treat = min(cv_k_treat, x_tmp_np.shape[0])  # Avoid empty folds
            (estimator, params, _, _, transform_x, _
             ) = mcf_est_g.best_regression(x_tmp_np,  y_tmp_np.ravel(), estimator=estimators,
                                           boot=boot, seed=123456, max_workers=mp_parallel,
                                           test_share=0, cross_validation_k=cv_k_treat,
                                           obs_bigdata=obs_bigdata,
                                           )
            if transform_x:
                scaler, x_train, _ = mcf_est_g.scale(x_tmp_np.copy(), None)
            else:
                x_train = x_tmp_np
                scaler = None

            obj = mcf_est_g.regress_instance(estimator, params)
            if obj is None:
                obj = np.average(y_tmp_np.ravel())
            else:
                obj.fit(x_train, y_tmp_np.ravel())
        instances.append(obj)
        scalers.append(scaler)

    return instances, scalers


def prognostic_score_predict(*,
                             x_np: NDArray,
                             instances: list[ScoreInst],
                             scalers: list[ScoreScaler],
                             dtype: DTypeLike,
                             ) -> NDArray:
    """Predict prognostic scores for each treatment."""
    prog_score_np = np.empty((len(x_np), len(instances)), dtype=dtype)

    for idx, obj in enumerate(instances):
        if isinstance(obj, (float, int, np.floating, np.integer)):
            prog_score_np[:, idx] = obj
            continue

        scaler = scalers[idx]
        x_pred = x_np if scaler is None else scaler.transform(x_np)

        if is_classifier(obj):
            classes = np.asarray(obj.classes_, dtype=dtype)
            prog_score_np[:, idx] = obj.predict_proba(x_pred) @ classes
        else:
            prog_score_np[:, idx] = obj.predict(x_pred)

    return prog_score_np


def propensity_score_train(*,
                           x_np: NDArray,
                           d_np: NDArray,
                           params: dict,
                           ) -> tuple[RandomForestClassifier, None]:
    """Predict propensity score with multiple treatments."""
    classif = RandomForestClassifier(**params)
    classif.fit(x_np, d_np.ravel())

    return classif, None


def propensity_score_predict(*,
                             x_np: NDArray,
                             classif: RandomForestClassifier,
                             d_values: list[Number] | tuple[Number, ...],
                             dtype: DTypeLike,
                             zero_tol: float,
                             ) -> NDArray:
    """Predict propensity score."""
    prop_all = predict_proba_aligned(classif, x_np, d_values, dtype=dtype, zero_tol=zero_tol,
                                     )
    return prop_all[:, 1:]   # Propensity scores add up to one -> remove 1st score


def train_scores(*,
                 y_np: NDArray,
                 x_np: NDArray,
                 d_np: NDArray,
                 d_values: list[Number] | tuple[Number, ...],
                 cv_k: int | None,
                 boot: int,
                 mp_parallel: int,
                 obs_bigdata: int,
                 estimators: list[str] | tuple[str, ...] | None = None,
                 zero_tol: float,
                 ps_yes: bool,
                 pg_yes: bool,
                 ) -> tuple[RandomForestClassifier, list[ScoreInst], list[ScoreScaler]]:
    """Train propensity and prognostic scores."""
    # Use same parameters for both classifier estimations
    params_rfc = {'n_estimators': boot,
                  'criterion': 'gini',
                  'max_features': 'sqrt',
                  'bootstrap': True,
                  'oob_score': False,
                  'n_jobs': mp_parallel,
                  'random_state': 42,
                  'verbose': False,
                  'min_samples_split': 5,
                  }
    if ps_yes:
        ps_inst, _ = propensity_score_train(x_np=x_np, d_np=d_np, params=params_rfc)
    else:
        ps_inst = None

    # Prognostic score
    if pg_yes:
        pg_inst, pg_scalers = prognostic_score_train(y_np=y_np,
                                                     x_np=x_np,
                                                     d_np=d_np,
                                                     params_classif=params_rfc,
                                                     d_values=d_values,
                                                     cv_k=cv_k,
                                                     boot=boot,
                                                     mp_parallel=mp_parallel,
                                                     obs_bigdata=obs_bigdata,
                                                     estimators=estimators,
                                                     zero_tol=zero_tol,
                                                     )
    else:
        pg_inst = pg_scalers = None

    return ps_inst, pg_inst, pg_scalers


def predict_scores(*,
                   x_np: NDArray,
                   ps_inst: RandomForestClassifier,
                   pg_inst: list[ScoreInst],
                   pg_scalers: list[ScoreScaler],
                   d_values: list[Number] | tuple[Number, ...],
                   dtype: DTypeLike,
                   zero_tol: float,
                   ps_yes: bool,
                   pg_yes: bool,
                   ) -> tuple[NDArray, NDArray]:
    """Predict propensity and prognostic scores."""
    if ps_yes:
        prop_score_np = propensity_score_predict(x_np=x_np,
                                                 classif=ps_inst,
                                                 d_values=d_values,
                                                 dtype=dtype,
                                                 zero_tol=zero_tol,
                                                 )
    else:
        prop_score_np = None
    if pg_yes:
        prog_score_np = prognostic_score_predict(x_np=x_np,
                                                 instances=pg_inst,
                                                 scalers=pg_scalers,
                                                 dtype=dtype,
                                                 )
    else:
        prog_score_np = None

    return prop_score_np, prog_score_np


def get_score_names(d_values: list[Number] | tuple[Number, ...]) -> tuple[list[str], list[str]]:
    """Generate variable names for prognostic and propensity scores."""
    prog_score_name = [f'prognostic_score_main_{d_value}' for d_value in d_values]
    prop_score_name = [f'propensity_score_main_{d_value}' for d_value in d_values]
    prop_score_name = prop_score_name[1:]  # Propensity scores add up to one -> remove 1st

    return prop_score_name, prog_score_name


def dtype_score(*, obs_bigdata, obs1: int=0, obs2: int=0,) -> DTypeLike:
    """Return dtype depending on data size."""
    return np.float64 if obs1 < obs_bigdata and obs2 < obs_bigdata else np.float32
