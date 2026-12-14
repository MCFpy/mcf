"""
Created on Mon Jun 19 15:51:30 2023.

@author: MLechner

Contains the functions needed for computing the ATE.

@author: MLechner
-*- coding: utf-8 -*-
"""
from copy import deepcopy
from time import time
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf import mcf_version_inference as mcf_vi
from mcf import mcf_bias_adjustment as mcf_ba
from mcf.mcf_bias_adjustment_variance import get_ba_residuals
from mcf import mcf_versions as mcf_tv
from mcf import mcf_estimation as mcf_est
from mcf import mcf_general as mcf_gp
from mcf import mcf_print_stats as mcf_ps
from mcf.mcf_ate import get_data_for_final_ate_estimation
from mcf.mcf_effect_helpers import single_treatment_pos

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, IntCfg, CtGrid, GenTvCfg, PBaCfg, VarCfg
    from mcf.mcf_init_predict import PCfg


def ate_weights(mcf_: 'ModifiedCausalForest',  *,
                data_df: pd.DataFrame,
                weights_dic: dict[str, Any],
                balancing_test: bool = False,
                w_ate_only: bool = False,
                with_output: bool = True,
                iv: bool = False,
                pred_alloc: bool = False,
                ) -> tuple[NDArray[Any], float]:
    """Accumulate weights for ATEs estimation.

    Parameters
    ----------
    mcf_ : mcf object.
    data_df : DataFrame.
               Prediction data.
    w_ate : Numpy array.
               Weights, so far accumulated.
    weights_dic : Dict.
               Contains weights and numpy data.
    balancing_test: Boolean,  optional. Default is False.
    w_ate_only : Boolean, optional.
               Only weights are needed as output. Default is False.
    with_output : Boolean, optional.
               Output printed if True. Default is True.
    iv : Boolean, optional.
               Local average treatment effect estimation. True will prevent
               weights from being forced to be positive and normalized. Default is False.
    pred_alloc : Boolean, optional.
               Evaluate all-in-1-treatment allocations if True.

    Returns
    -------
    w_ate_1dim : Numpy array. Weights used for ATE computation.
    pot_y : Numpy array. Potential outcomes.
    pot_y_var : Numpy array. Variance of potential outcomes.
    effect_list : List of strings with name of effects (same order as ATE)

    """
    time_start = time()
    gen_cfg, ct_cfg, int_cfg, gen_tv_cfg, _, zero_tol, sum_tol = _assign_cfg_tol(mcf_)

    if gen_cfg.with_output and gen_cfg.verbose and not w_ate_only and with_output:
        _print_titles(balancing_test, pred_alloc, 'Accumulating weights for')

    var_cfg, p_cfg, y_dat, w_dat = _change_cfg_dat(mcf_.var_cfg, mcf_.p_cfg, weights_dic, gen_cfg,
                                                   balancing_test,
                                                   )
    p_cfg.atet, p_cfg.gatet, _, no_of_treat, d_values = _continuous(gen_cfg, ct_cfg, p_cfg)

    d_p, _, w_p, n_p = get_data_for_final_ate_estimation(data_df, gen_cfg, p_cfg, var_cfg, ate=True,
                                                         need_count=int_cfg.weight_as_sparse or iv,
                                                         )
    n_y = len(y_dat)
    no_of_ates, p_cfg.atet = _ates(d_p, p_cfg, no_of_treat)
    t_probs = p_cfg.choice_based_probs

    # Step 1: Aggregate weights
    w_ate = np.zeros((no_of_ates, no_of_treat, n_y))

    ind_d_val = np.arange(no_of_treat)
    weights = weights_dic['weights']
    if int_cfg.weight_as_sparse:
        for i in range(n_p):
            t_pos = 0
            if p_cfg.atet:
                d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                t_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
            for t_ind, _ in enumerate(d_values):
                w_i_csr = weights[t_ind][i, :]   # copy, but still sparse
                if gen_cfg.weighted:
                    w_i_csr = w_i_csr.multiply(w_dat.reshape(-1))
                sum_wi = w_i_csr.sum()
                if not iv and (sum_wi <= zero_tol):
                    txt = f'\nEmpty leaf. Observation: {i}'
                    mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                    raise RuntimeError(txt)
                if not iv and not (1-sum_tol) < sum_wi < (1+sum_tol):
                    w_i_csr = w_i_csr.multiply(1 / sum_wi)
                if gen_cfg.weighted:
                    w_i_csr = w_i_csr.multiply(w_p[i])
                if p_cfg.choice_based_sampling:
                    d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                    i_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
                    w_i_csr = w_i_csr.multiply(t_probs[i_pos])

                # Add only stored entries; never reconstruct a dense prediction row.
                w_i_csr = w_i_csr.tocsr()
                if not w_i_csr.has_canonical_format:
                    w_i_csr.sum_duplicates()
                w_index = w_i_csr.indices
                w_values = w_i_csr.data.astype(w_ate.dtype, copy=False)
                w_ate[0, t_ind, w_index] += w_values
                if p_cfg.atet:
                    w_ate[t_pos + 1, t_ind, w_index] += w_values
    else:
        for i, weight_i in enumerate(weights):
            w_add = np.zeros((no_of_treat, n_y))
            for t_ind, _ in enumerate(d_values):
                w_i = weight_i[t_ind][1].copy()
                if gen_cfg.weighted:
                    w_i = w_i * w_dat[weight_i[t_ind][0]].reshape(-1)
                if not iv:
                    sum_wi = np.sum(w_i)
                    if np.abs(sum_wi) <= sum_tol:
                        txt = (f'\nZero weight. Index: {weight_i[t_ind][0]} '
                               f'd_value: {t_ind}\nWeights: {w_i}'
                               )
                        mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                        raise RuntimeError(txt)
                if not iv and (not (1-sum_tol) < sum_wi < (1+sum_tol)):
                    w_i = w_i / sum_wi
                if gen_cfg.weighted:
                    w_i = w_i * w_p[i]
                if p_cfg.choice_based_sampling:
                    d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                    i_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
                    w_add[t_ind, weight_i[t_ind][0]] = w_i * t_probs[i_pos]
                else:
                    w_add[t_ind, weight_i[t_ind][0]] = w_i
            w_ate[0, :, :] += w_add
            if p_cfg.atet:
                d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                t_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
                w_ate[t_pos + 1, :, :] += w_add

    return w_ate, time() - time_start


def ate_estimate_pot(mcf_: 'ModifiedCausalForest', *,
                     data_df: pd.DataFrame,
                     w_ate: NDArray | None,
                     weights_dic: dict[str, Any],
                     balancing_test: bool = False,
                     w_ate_only: bool = False,
                     with_output: bool = True,
                     iv: bool = False,
                     pred_alloc: bool = False,
                     tv_scores_pred_precomp: list[NDArray[Any] | None] | None = None,
                     ) -> tuple[NDArray[Any] | None, NDArray[Any] | None, mcf_vi.Variance, 
                          str | None, float]:
    """Estimate ATEs and their standard errors.

    Parameters
    ----------
    mcf_ : mcf object.
    data_df : DataFrame. Prediction data.
    weights_dic : Dict.
               Contains last chunk of weights and numpy data (here only used to access data).
    balancing_test: Boolean,  optional. Default is False.
    w_ate_only : Boolean, optional.
               Only weights are needed as output. Default is False.
    with_output : Boolean, optional.
               Output printed if True. Default is True.
    iv : Boolean, optional.
               Local average treatment effect estimation. True will prevent
               weights from being forced to be positive and normalized. Default is False.
    pred_alloc : Boolean, optional.
               Evaluate all-in-1-treatment allocations if True.

    Returns
    -------
    w_ate_1dim : Numpy array. Weights used for ATE computation.
    pot_y : Numpy array. Potential outcomes.
    pot_y_var : Numpy array. Variance of potential outcomes.
    effect_list : List of strings with name of effects (same order as ATE)
    dtime: time used.

    """
    time_start = time()
    gen_cfg, ct_cfg, int_cfg, gen_tv_cfg, p_ba_cfg, zero_tol, sum_tol = _assign_cfg_tol(mcf_)
    results_container_w, results_container_r, txt = None, None, ''

    print_output = gen_cfg.with_output and not w_ate_only and with_output

    if print_output and gen_cfg.verbose:
        _print_titles(balancing_test, pred_alloc, 'Computing')

    var_cfg, p_cfg, y_dat, _ = _change_cfg_dat(mcf_.var_cfg, mcf_.p_cfg, weights_dic, gen_cfg,
                                               balancing_test,
                                               )
    p_cfg.atet, p_cfg.gatet, continuous, no_of_treat, d_values = _continuous(gen_cfg, ct_cfg, p_cfg)

    tv_scores_pred = None
    if gen_tv_cfg.yes:
        # Obtain the data for the later regression step (treatment versions)
        d_train, x_tv_train, x_tv_pred = mcf_tv.get_tv_data(data_df, weights_dic, mcf_.var_cfg,
                                                            zero_tol=zero_tol,
                                                            score_names=gen_tv_cfg.score_names,
                                                            )
        score_type = gen_tv_cfg.score_type or ()
        if isinstance(score_type, str):
            score_type = (score_type,)
        global_tv_scores = (gen_tv_cfg.addscores
                            and not gen_tv_cfg.score_version_local
                            and ('prop_version' in score_type or 'prog_version' in score_type)
                            )
        if global_tv_scores and x_tv_train is not None and x_tv_pred is not None:
            scores_round = gen_tv_cfg.scores_version_round
            if scores_round is None or len(scores_round) != gen_cfg.no_of_treat:
                raise ValueError('Global version scores must contain one entry per main treatment.')
            if len(x_tv_pred) != len(data_df):
                raise ValueError('Version-regression covariates do not match prediction rows.')
            for score_dc in scores_round:
                if score_dc.names is None or len(score_dc.names) == 0:
                    continue
                if score_dc.scores_np is None:
                    raise ValueError('Global version-score ATE requires cached outcome scores.')
                if score_dc.scores_np.shape != (len(y_dat), len(score_dc.names)):
                    raise ValueError('Cached version scores do not match the forest outcome rows '
                                     'and score columns.'
                                     )
            # Reuse these predictions across versions and reference populations.
            tv_scores_pred = mcf_tv.predict_version_scores(data_df, scores_round,
                                                           ps_yes='prop_version' in score_type,
                                                           pg_yes='prog_version' in score_type,
                                                           dtype=np.float64, zero_tol=zero_tol,
                                                           scores_precomputed
                                                               =tv_scores_pred_precomp,
                                                           )
    else:
        d_train = x_tv_train = x_tv_pred = None
    if p_ba_cfg.yes:
        # Extract information for bias adjustment
        ba_data = mcf_ba.get_ba_data_prediction(weights_dic, p_ba_cfg, data_df=data_df)
    else:
        ba_data = None

    ba_residuals = get_ba_residuals(
        weights_dic, p_ba_cfg, bootstrap=p_cfg.se_boot_ate,
        se_yes=not (p_cfg.ate_no_se_only or balancing_test or w_ate_only))
    n_y, no_of_out = len(y_dat), len(var_cfg.y_name)

    d_p, _, w_p, n_p = get_data_for_final_ate_estimation(data_df, gen_cfg, p_cfg, var_cfg, ate=True,
                                                         need_count=int_cfg.weight_as_sparse or iv,
                                                         )
    no_of_ates, p_cfg.atet = _ates(d_p, p_cfg, no_of_treat)

    sumw = np.sum(w_ate, axis=2)
    if iv:
        sumw = np.ones_like(sumw) * n_p

    weights_eval = None

    if gen_tv_cfg.yes:
        # Expand to new treatment dimension; redefine d_values, no_of_treat
        no_of_treat, d_values, weights_eval, sumw, w_ate, _, _ = mcf_tv.expand_dimension(
            weights_eval, sumw, w_ate, None, None,
            gen_tv_cfg=gen_tv_cfg,
            )
        version_res_dat = np.full(w_ate.shape[:2], None, dtype=object)
        if balancing_test:
            # Keep the original outcome columns first so y_tree_index remains valid.
            y_tv = np.concatenate((weights_dic['y_dat_np'], y_dat), axis=1)
            res_start = weights_dic['y_dat_np'].shape[1]
        else:
            y_tv, res_start = y_dat, 0
    else:
        version_res_dat = None

    w_ate_export = None if p_cfg.ate_no_se_only else np.zeros_like(w_ate)

    for a_idx in range(no_of_ates):
        if p_ba_cfg.yes:
            target_weights = mcf_tv.version_reference_weights(
                len(data_df), d_pred=d_p, d_values=gen_cfg.d_values, reference_index=a_idx,
                prediction_weights=w_p if gen_cfg.weighted else None,
                choice_based_probs=(p_cfg.choice_based_probs
                                    if p_cfg.choice_based_sampling else None),
                zero_tol=zero_tol)
            ba_target = mcf_ba.target_ba_data(ba_data, weights=target_weights)

        if gen_tv_cfg.yes:
            maintreat_idx, subtreat_idx = 0, 0
            tv_weights_eval = None
            if x_tv_pred is not None and p_ba_cfg.yes:
                tv_weights_eval = target_weights
            elif x_tv_pred is not None:
                pred_weights = w_p if gen_cfg.weighted else None
                choice_probs = (p_cfg.choice_based_probs
                                if p_cfg.choice_based_sampling else None)
                tv_weights_eval = mcf_tv.version_reference_weights(len(x_tv_pred),
                                                                   d_pred=d_p,
                                                                   d_values=gen_cfg.d_values,
                                                                   reference_index=a_idx,
                                                                   prediction_weights=pred_weights,
                                                                   choice_based_probs=choice_probs,
                                                                   zero_tol=zero_tol,
                                                                   )
        else:
            maintreat_idx, subtreat_idx = None, None

        for ta_idx in range(no_of_treat):
            if not iv and (-zero_tol < sumw[a_idx, ta_idx] < zero_tol):
                if print_output:
                    txt += (f'\nTreatment: {ta_idx}, ATE number: {a_idx})'
                            f'\nATE weights: {w_ate[a_idx, ta_idx, :]}'
                            )
                if w_ate_only:
                    sumw[a_idx, ta_idx] = 1
                    if gen_cfg.with_output:
                        txt += 'ATE weights are all zero.'
                    mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                else:
                    txt += (f'\nATE weights: {w_ate[a_idx, ta_idx, :]} '
                            'ATE weights are all zero. Not good. Redo statistic without this '
                            'variable. '
                            '\nOr try to use more bootstraps.'
                            '\nOr Sample may be too small.'
                            '\nOr Problem may be with CBGATE only.'
                            )
                    mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                    raise RuntimeError(txt)

            if gen_tv_cfg.yes:
                (w_ate[a_idx, ta_idx, :], results_container_w, res_tv, results_container_r,
                 maintreat_idx, subtreat_idx, txt_tv,
                 ) = mcf_tv.version_wregr(w_ate[a_idx, ta_idx, :],
                                          y_train=y_tv, d_train=d_train,
                                          x_train=x_tv_train, x_pred=x_tv_pred,
                                          cfg=gen_tv_cfg, ba_cfg=p_ba_cfg,
                                          ba_data=ba_target if p_ba_cfg.yes else None,
                                          weights_eval=tv_weights_eval,
                                          container_w=results_container_w,
                                          container_r=results_container_r,
                                          treat_idx=ta_idx,
                                          maintreat_idx=maintreat_idx, subtreat_idx=subtreat_idx,
                                          int_dtype=np.float64, out_dtype=np.float32,
                                          zero_tol=zero_tol,
                                          ridge=gen_tv_cfg.estimator == 'ridge',
                                          penalize_version
                                              =gen_tv_cfg.penalize_version[maintreat_idx],
                                          return_residuals=True, standardize_x=True,
                                          mp_parallel=gen_cfg.mp_parallel,
                                          obs_bigdata=int_cfg.obs_bigdata,
                                          allow_local_version_scores=True,
                                          use_train_score_cache=tv_scores_pred is not None,
                                          scores_pred=(None if tv_scores_pred is None
                                                       else tv_scores_pred[maintreat_idx]),
                                          )
                txt += txt_tv
                if res_tv is not None:
                    res_tv = res_tv.reshape(n_y, -1)
                    version_res_dat[a_idx, ta_idx] = res_tv[:, res_start:]
            if not continuous:
                w_ate[a_idx, ta_idx, :] /= sumw[a_idx, ta_idx]

            if p_ba_cfg.yes and not gen_tv_cfg.yes:
                w_ate[a_idx, ta_idx, :] = mcf_ba.bias_correction_wregr(w_ate[a_idx, ta_idx, :],
                                                                       weights_dic['y_dat_np'][
                                                                           :, 0],
                                                                       ba_target,
                                                                       int_dtype=np.float64,
                                                                       out_dtype=np.float32,
                                                                       pos_weights_only
                                                                         =p_ba_cfg.pos_weights_only,
                                                                       zero_tol=int_cfg.zero_tol,
                                                                       ridge=p_ba_cfg.ridge,
                                                                       cv_k=p_ba_cfg.cv_k,
                                                                       treatment_index
                                                                           =ta_idx,
                                                                       )
            if not p_cfg.ate_no_se_only:
                w_ate_export[a_idx, ta_idx, :] = w_ate[a_idx, ta_idx, :]

            if (p_cfg.max_weight_share < 1) and not continuous:
                if iv:
                    w_ate[a_idx, ta_idx, :], _, share = mcf_gp.bound_norm_weights_not_one(
                         w_ate[a_idx, ta_idx, :], p_cfg.max_weight_share,
                         zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol,
                         )
                else:
                    w_ate[a_idx, ta_idx, :], _, share = mcf_gp.bound_norm_weights(
                         w_ate[a_idx, ta_idx, :],
                         max_weight_share=p_cfg.max_weight_share,
                         zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol,
                         negative_weights_possible=p_ba_cfg.yes or gen_tv_cfg.yes,
                         )
                if gen_cfg.with_output:
                    txt += (f'\nShare of weights censored at {p_cfg.max_weight_share*100:8.3f}%: '
                            f'{share*100:8.3f}%  ATE type: {a_idx:2} Treatment: {ta_idx:2}'
                            )
    if w_ate_only:
        return w_ate_export, None, None, None, time() - time_start
    if continuous:
        # Use the larger grid for estimation. This means that the 'missing
        # weights have to generated from existing weights (linear interpol.)
        i_w01, i_w10 = ct_cfg.w_to_dr_int_w01, ct_cfg.w_to_dr_int_w10
        index_full = ct_cfg.w_to_dr_index_full
        d_values_dr = ct_cfg.d_values_dr_np
        no_of_treat_dr = len(d_values_dr)
    else:
        no_of_treat_dr = None

    no_of_treat_1dim = no_of_treat_dr if continuous else no_of_treat
    pot_y = np.empty((no_of_ates, no_of_treat_1dim, no_of_out))
    if p_cfg.ate_no_se_only:
        pot_y_var = None
    else:
        pot_y_var = mcf_vi.wrap(np.empty_like(pot_y), False, adjacent=continuous)

    if p_cfg.cluster_std:
        cl_dat = weights_dic['cl_dat_np']
        if p_cfg.se_boot_ate < 1:
            w_ate_1dim = np.zeros((no_of_ates, no_of_treat_1dim, len(np.unique(cl_dat))))
        else:
            w_ate_1dim = np.zeros((no_of_ates, no_of_treat_1dim, n_y))
    else:
        cl_dat = None
        w_ate_1dim = np.zeros((no_of_ates, no_of_treat_1dim, n_y))
    dose_clusters = (mcf_vi.cluster_index(cl_dat) if continuous and pot_y_var is not None
                     and cl_dat is not None else None)
    # Normalize weights
    for a_idx in range(no_of_ates):
        previous_weights = None
        for t_idx in range(no_of_treat):
            for o_idx in range(no_of_out):
                if continuous:
                    for i, (w01, w10) in enumerate(zip(i_w01, i_w10)):
                        if t_idx == (no_of_treat - 1):  # last element,no inter
                            w_ate_cont = w_ate[a_idx, t_idx, :]
                        else:
                            w_ate_cont = (w10 * w_ate[a_idx, t_idx, :]
                                          + w01 * w_ate[a_idx, t_idx+1, :]
                                          )
                        w_ate_cont = w_ate_cont / np.sum(w_ate_cont)
                        if p_cfg.max_weight_share < 1:
                            if iv:
                                w_ate_cont, _, share = mcf_gp.bound_norm_weights_not_one(
                                     w_ate_cont, p_cfg.max_weight_share,
                                     zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol,
                                     )
                            else:
                                w_ate_cont, _, share = mcf_gp.bound_norm_weights(
                                     w_ate_cont, max_weight_share=p_cfg.max_weight_share,
                                     zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol,
                                     negative_weights_possible=p_ba_cfg.yes or gen_tv_cfg.yes,
                                     )
                        vres = mcf_vi.outcome_residual(version_res_dat, a_idx, t_idx, o_idx)
                        if ba_residuals is not None:
                            vres = ba_residuals[:, o_idx]
                        ret = mcf_est.weight_var(w_ate_cont, y_dat[:, o_idx], cl_dat,  p_cfg,
                                                 residual_dat=vres, bootstrap=p_cfg.se_boot_ate,
                                                 auxiliary_residuals=ba_residuals is not None,
                                                 keep_point_weights=p_ba_cfg.yes,
                                                 keep_all=int_cfg.keep_w0,
                                                 se_yes=not p_cfg.ate_no_se_only,
                                                 zero_tol=int_cfg.zero_tol,
                                                 sum_tol=int_cfg.sum_tol, seed=123345, min_obs=5,
                                                 )
                        ti_idx = index_full[t_idx, i]  # pylint: disable=E1136
                        pot_y[a_idx, ti_idx, o_idx] = ret[0]
                        if not p_cfg.ate_no_se_only:
                            mcf_vi.assign(pot_y_var, (a_idx, ti_idx, o_idx), ret[1])
                        if o_idx == 0:
                            if pot_y_var is not None:
                                if previous_weights is not None:
                                    pot_y_var.adjacent[a_idx, ti_idx - 1] = mcf_vi.dose_variance(
                                        (w_ate_cont, previous_weights), y_dat, dose_clusters, p_cfg,
                                        bootstrap=p_cfg.se_boot_ate, keep_all=int_cfg.keep_w0,
                                        zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol)
                                previous_weights = w_ate_cont
                            w_ate_1dim[a_idx, ti_idx, :] = (ret[2] if p_cfg.cluster_std
                                                            else w_ate_cont
                                                            )
                        if t_idx == (no_of_treat - 1):  # last element,no inter
                            break
                else:
                    vres = mcf_vi.outcome_residual(version_res_dat, a_idx, t_idx, o_idx)
                    if ba_residuals is not None:
                        vres = ba_residuals[:, o_idx]
                    ret = mcf_est.weight_var(w_ate[a_idx, t_idx, :], y_dat[:, o_idx], cl_dat, p_cfg,
                                             residual_dat=vres, bootstrap=p_cfg.se_boot_ate,
                                             auxiliary_residuals=ba_residuals is not None,
                                             keep_point_weights=p_ba_cfg.yes,
                                             keep_all=int_cfg.keep_w0,
                                             se_yes=not p_cfg.ate_no_se_only, normalize=not iv,
                                             zero_tol = int_cfg.zero_tol, sum_tol = int_cfg.sum_tol,
                                             seed=123345, min_obs=5,
                                             )
                    pot_y[a_idx, t_idx, o_idx] = ret[0]
                    if not p_cfg.ate_no_se_only:
                        mcf_vi.assign(pot_y_var, (a_idx, t_idx, o_idx), ret[1])
                    if o_idx == 0:
                        w_ate_1dim[a_idx, t_idx, :] = (ret[2] if p_cfg.cluster_std
                                                       else w_ate[a_idx, t_idx, :]
                                                       )
    if print_output:
        if continuous:
            no_of_treat, d_values = no_of_treat_dr, d_values_dr
        if not balancing_test:
            ( _, _, _, _, _, _, _, _, _, txt_weight
             ) = mcf_est.analyse_weights(w_ate_1dim[0, :, :], 'Weights to compute ATE', gen_cfg,
                                        p_cfg,
                                        ate=True, continuous=continuous,
                                        no_of_treat_cont=no_of_treat,
                                        d_values_cont=d_values, iv=iv, zero_tol=int_cfg.zero_tol,
                                        )
            txt += txt_weight

    if cl_dat is not None and not continuous and pot_y_var is not None:
        pot_y_var = mcf_vi.cluster_variance(pot_y_var, w_ate, y_dat, cl_dat, p_cfg,
                                            bootstrap=p_cfg.se_boot_ate,
                                            keep_all=int_cfg.keep_w0, normalize=not iv,
                                            zero_tol=zero_tol, sum_tol=sum_tol)
    elif gen_tv_cfg.yes and pot_y_var is not None:
        pot_y_var = mcf_vi.wrap(pot_y_var, True)
        mcf_vi.update_many(pot_y_var, w_ate, y_dat, gen_tv_cfg.no_of_treat_per_main, p_cfg,
                           residuals=version_res_dat, auxiliary_residuals=ba_residuals,
                           bootstrap=p_cfg.se_boot_ate,
                           keep_all=int_cfg.keep_w0, zero_tol=int_cfg.zero_tol,
                           sum_tol=int_cfg.sum_tol)

    return w_ate_export, pot_y, pot_y_var, txt, time() - time_start


def _assign_cfg_tol(mcf_: 'ModifiedCausalForest'
                    ) -> tuple['GenCfg', 'CtGrid', 'IntCfg', 'GenTvCfg', 'PBaCfg', bool]:
    """Assign short-cuts for cfg instances."""
    return(mcf_.gen_cfg,
           mcf_.ct_cfg,
           mcf_.int_cfg,
           mcf_.gen_tv_cfg,
           mcf_.p_ba_cfg,
           mcf_.int_cfg.zero_tol,
           mcf_.int_cfg.sum_tol,
           )


def _print_titles(balancing_test: bool, pred_alloc: bool, txt: str) -> None:
    """Print titles."""
    if balancing_test:
        print(f'\n\n{txt} balancing tests (in ATE-like fashion)')
    elif pred_alloc:
        print(f'\n\n{txt} average outcomes for all-in-1-treatment allocations')
    else:
        print(f'\n\n{txt} ATEs')


def _change_cfg_dat(var_cfg_in: 'VarCfg',
                    p_cfg_in: 'PCfg',
                    weights_dic: dict[str, Any],
                    gen_cfg: 'GenCfg',
                    balancing_test: bool,
                    ) -> tuple['VarCfg', 'PCfg', 'GenCfg', NDArray, NDArray]:
    """Make some changes for non-ATE estimation and return data."""
    w_dat = weights_dic['w_dat_np'] if gen_cfg.weighted else None
    if balancing_test:
        var_cfg, p_cfg = deepcopy(var_cfg_in), deepcopy(p_cfg_in)
        var_cfg.y_name = var_cfg.x_name_balance_test
        p_cfg.atet, p_cfg.gatet = False, False

        y_dat = weights_dic['x_bala_np']
    else:
        var_cfg, p_cfg = var_cfg_in, p_cfg_in
        y_dat = weights_dic['y_dat_np']

    return var_cfg, p_cfg, y_dat, w_dat


def _continuous(gen_cfg: 'GenCfg',
                ct_cfg: 'CtGrid',
                p_cfg: 'PCfg',
                ) -> tuple[bool, bool, bool, int, int | float]:
    """Change parameters to estimate for continuous treatments and return info."""
    if gen_cfg.d_type == 'continuous':
        continuous = True
        atet = gatet = False
        no_of_treat, d_values = ct_cfg.grid_w, ct_cfg.grid_w_val
    else:
        continuous = False
        atet, gatet = p_cfg.atet, p_cfg.gatet
        no_of_treat, d_values = gen_cfg.no_of_treat, gen_cfg.d_values

    return atet, gatet, continuous, no_of_treat, d_values


def _ates(d_p: NDArray, p_cfg: 'PCfg', no_of_treat: int) -> tuple[int, bool]:
    if (d_p is not None) and (p_cfg.atet or p_cfg.gatet):
        no_of_ates = no_of_treat + 1      # Compute ATEs, ATET, ATENT
        atet = p_cfg.atet
    else:
        atet, no_of_ates = False, 1

    return no_of_ates, atet
