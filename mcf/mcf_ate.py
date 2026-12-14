"""
Created on Mon Jun 19 15:51:30 2023.

@author: MLechner

Contains the functions needed for computing the ATE.

@author: MLechner
-*- coding: utf-8 -*-
"""
from collections.abc import Callable
from copy import deepcopy
from typing import Any, TYPE_CHECKING
from urllib.parse import quote
import warnings

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import norm

from mcf import mcf_version_inference as mcf_vi
from mcf import mcf_bias_adjustment as mcf_ba
from mcf.mcf_bias_adjustment_variance import get_ba_residuals
from mcf import mcf_versions as mcf_tv
from mcf import mcf_estimation as mcf_est
from mcf import mcf_general as mcf_gp
from mcf import mcf_general_sys as mcf_sys
from mcf import mcf_print_stats as mcf_ps
from mcf.mcf_effect_helpers import single_treatment_pos

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, IntCfg, VarCfg, PCfg


def ate_est(mcf_: 'ModifiedCausalForest',
            data_df: pd.DataFrame,
            weights_dic: dict, *,
            balancing_test: bool = False,
            w_ate_only: bool = False,
            with_output: bool = True,
            iv: bool = False,
            pred_alloc: bool = False,
            reference_treatment: str | None = None,
            joint_stage: Callable | None = None,
            ) -> tuple[NDArray[Any] | None, NDArray[Any] | None, mcf_vi.Variance, str | None]:
    """Estimate ATEs and their standard errors.

    Parameters
    ----------
    mcf_ : mcf object.
    data_df : DataFrame. Prediction data.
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
    joint_stage : Callable, optional.
               Consume effective donor coefficients, stage outcomes and active residuals for
               joint inference on the global IV ratio.

    Returns
    -------
    w_ate_1dim : Numpy array. Weights used for ATE computation.
    pot_y : Numpy array. Potential outcomes.
    pot_y_var : Numpy array. Variance of potential outcomes.
    effect_list : List of strings with name of effects (same order as ATE)

    """
    gen_cfg, ct_cfg, int_cfg = mcf_.gen_cfg, mcf_.ct_cfg, mcf_.int_cfg
    gen_tv_cfg, p_ba_cfg = mcf_.gen_tv_cfg, mcf_.p_ba_cfg
    zero_tol, sum_tol = int_cfg.zero_tol, int_cfg.sum_tol
    results_container_w, results_container_r, txt = None, None, ''

    print_output = not w_ate_only and with_output

    if gen_cfg.with_output and gen_cfg.verbose and print_output:
        if balancing_test:
            print('\n\nComputing balancing tests (in ATE-like fashion)')
        elif pred_alloc:
            print('\n\nComputing average outcomes for all-in-1-treatment allocations')
        else:
            print('\n\nComputing ATEs')

    w_dat = weights_dic['w_dat_np'] if gen_cfg.weighted else None

    if balancing_test:
        var_cfg, p_cfg = deepcopy(mcf_.var_cfg), deepcopy(mcf_.p_cfg)
        var_cfg.y_name = var_cfg.x_name_balance_test
        p_cfg.atet, p_cfg.gatet = 0, 0
        y_dat = weights_dic['x_bala_np']
    else:
        var_cfg, p_cfg = mcf_.var_cfg, mcf_.p_cfg
        y_dat = weights_dic['y_dat_np']

    if gen_cfg.d_type == 'continuous':
        continuous = True
        p_cfg.atet = p_cfg.gatet = False
        no_of_treat, d_values = ct_cfg.grid_w, ct_cfg.grid_w_val
    else:
        continuous = False
        no_of_treat, d_values = gen_cfg.no_of_treat, gen_cfg.d_values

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
                                                           )
    else:
        d_train = x_tv_train = x_tv_pred = None
    if p_ba_cfg.yes:
        # Extract information for bias adjustment
        ba_data = mcf_ba.get_ba_data_prediction(weights_dic, p_ba_cfg)
    else:
        ba_data = None

    d_p, _, w_p, n_p = get_data_for_final_ate_estimation(
        data_df, gen_cfg, p_cfg, var_cfg, ate=True, need_count=int_cfg.weight_as_sparse or iv,
        reference_treatment=reference_treatment,
        )
    ba_residuals = get_ba_residuals(
        weights_dic, p_ba_cfg, bootstrap=p_cfg.se_boot_ate,
        se_yes=not (p_cfg.ate_no_se_only or balancing_test or w_ate_only))
    n_y, no_of_out = len(y_dat), len(var_cfg.y_name)

    if (d_p is not None) and (p_cfg.atet or p_cfg.gatet):
        no_of_ates = no_of_treat + 1      # Compute ATEs, ATET, ATENT
    else:
        p_cfg.atet, no_of_ates = False, 1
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
                    if reference_treatment is not None:
                        # Preserve tied forest weights when applying an IV choice factor.
                        w_i_csr = w_i_csr.astype(np.float64, copy=False)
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
                # if p_cfg.choice_based_sampling:
                #     i_pos = ind_d_val[isclose(d_p[i], d_values, atol=zero_tol, rtol=zero_tol)]
                #     w_add[t_ind, weight_i[t_ind][0]] = w_i * t_probs[int(i_pos)]
                # else:
                #     w_add[t_ind, weight_i[t_ind][0]] = w_i
                if p_cfg.choice_based_sampling:
                    d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                    i_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
                    w_add[t_ind, weight_i[t_ind][0]] = w_i * t_probs[i_pos]
                else:
                    w_add[t_ind, weight_i[t_ind][0]] = w_i
            w_ate[0, :, :] += w_add
            # if p_cfg.atet:
            #     w_ate[ind_d_val[isclose(d_p[i], d_values, atol=zero_tol, rtol=zero_tol)]+1, :, :
            #           ] += w_add
            if p_cfg.atet:
                d_value = d_p[i, 0] if gen_tv_cfg.yes else d_p[i]
                t_pos = single_treatment_pos(d_value, d_values, ind_d_val, zero_tol=zero_tol)
                w_ate[t_pos + 1, :, :] += w_add

    if iv:
        target_mass = iv_reference_masses(
            n_p, d_p, d_values, no_of_ates, prediction_weights=w_p,
            choice_based_probs=t_probs if p_cfg.choice_based_sampling else None)
        sumw = np.broadcast_to(target_mass, w_ate.shape[:2])
    else:
        sumw = np.sum(w_ate, axis=2)
        if reference_treatment is not None and np.any(sumw <= 0):
            raise ValueError('Each requested IV reference population must have positive target '
                             'mass.')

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
                if gen_cfg.with_output and print_output:
                    txt += (f'\nTreatment: {ta_idx}, ATE number: {a_idx})'
                            f'\nATE weights: {w_ate[a_idx, ta_idx, :]}'
                            )
                if w_ate_only:
                    sumw[a_idx, ta_idx] = 1
                    if gen_cfg.with_output:
                        txt += 'ATE weights are all zero.'
                    mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                else:
                    txt += (f'\nATE weights: {w_ate[a_idx, ta_idx, :]} ATE weights are all zero. '
                            'Not good. Redo statistic without this variable. '
                            ' \nOr try to use more bootstraps.'
                            ' \nOr Sample may be too small.'
                            ' \nOr Problem may be with CBGATE only.'
                            )
                    mcf_ps.print_mcf(gen_cfg, txt, summary=True)
                    raise RuntimeError(txt)

            if gen_tv_cfg.yes:
                (w_ate[a_idx, ta_idx, :], results_container_w, res_tv, results_container_r,
                 maintreat_idx, subtreat_idx, txt_tv,
                 ) = mcf_tv.version_wregr(w_ate[a_idx, ta_idx, :],
                                          y_train=y_tv,
                                          d_train=d_train,
                                          x_train=x_tv_train,
                                          x_pred=x_tv_pred,
                                          cfg=gen_tv_cfg, ba_cfg=p_ba_cfg,
                                          ba_data=ba_target if p_ba_cfg.yes else None,
                                          weights_eval=tv_weights_eval,
                                          container_w=results_container_w,
                                          container_r=results_container_r,
                                          treat_idx=ta_idx,
                                          maintreat_idx=maintreat_idx,
                                          subtreat_idx=subtreat_idx,
                                          int_dtype=np.float64, out_dtype=np.float32,
                                          zero_tol=int_cfg.zero_tol,
                                          ridge=gen_tv_cfg.estimator == 'ridge',
                                          penalize_version=gen_tv_cfg.penalize_version[maintreat_idx
                                                                                       ],
                                          return_residuals=True,
                                          standardize_x=True,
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
                w_ate[a_idx, ta_idx, :] = mcf_ba.bias_correction_wregr(
                    w_ate[a_idx, ta_idx, :],
                    weights_dic['y_dat_np'][:, 0],
                    ba_target,
                    int_dtype=np.float64, out_dtype=np.float32,
                    pos_weights_only=p_ba_cfg.pos_weights_only,
                    zero_tol=int_cfg.zero_tol,
                    ridge=p_ba_cfg.ridge,
                    cv_k=p_ba_cfg.cv_k, treatment_index=ta_idx,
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
        return w_ate_export, None, None, None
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
                                     zero_tol=int_cfg.zero_tol,
                                     sum_tol=int_cfg.sum_tol,
                                     )
                            else:
                                w_ate_cont, _, share = mcf_gp.bound_norm_weights(
                                     w_ate_cont, max_weight_share=p_cfg.max_weight_share,
                                     zero_tol=int_cfg.zero_tol,
                                     sum_tol=int_cfg.sum_tol,
                                     negative_weights_possible=p_ba_cfg.yes or gen_tv_cfg.yes,
                                     )
                        vres = mcf_vi.outcome_residual(version_res_dat, a_idx, t_idx, o_idx)
                        if ba_residuals is not None:
                            vres = ba_residuals[:, o_idx]
                        ret = mcf_est.weight_var(
                            w_ate_cont, y_dat[:, o_idx], cl_dat,  p_cfg,
                            residual_dat=vres,
                            auxiliary_residuals=ba_residuals is not None,
                            keep_point_weights=p_ba_cfg.yes,
                            bootstrap=p_cfg.se_boot_ate,
                            keep_all=int_cfg.keep_w0,
                            se_yes=not p_cfg.ate_no_se_only,
                            zero_tol = int_cfg.zero_tol, sum_tol = int_cfg.sum_tol,
                            seed=123345, min_obs=5,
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
                                             residual_dat=vres,
                                             auxiliary_residuals=ba_residuals is not None,
                                             keep_point_weights=p_ba_cfg.yes,
                                             bootstrap=p_cfg.se_boot_ate,
                                             keep_all=int_cfg.keep_w0,
                                             se_yes=not p_cfg.ate_no_se_only,
                                             normalize=not iv,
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
    if gen_cfg.with_output and print_output:
        if continuous:
            no_of_treat, d_values = no_of_treat_dr, d_values_dr
        if not balancing_test:
            _, _, _, _, _, _, _, _, _, txt_weight = mcf_est.analyse_weights(
                w_ate_1dim[0, :, :], 'Weights to compute ATE', gen_cfg, p_cfg,
                ate=True, continuous=continuous, no_of_treat_cont=no_of_treat,
                d_values_cont=d_values, iv=iv,
                zero_tol=int_cfg.zero_tol,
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

    if joint_stage is not None:
        # The joint IV calculation needs donor coefficients on the same scale as the point
        # estimates. Reuse the post-cap array after computing the separate stage variances.
        del w_ate_1dim
        clustered = cl_dat is not None and p_cfg.se_boot_ate < 1
        keep_all = (p_ba_cfg.yes or int_cfg.keep_w0
                    or (p_cfg.ate_no_se_only and not p_cfg.cond_var and not p_cfg.cluster_std))
        for reference in w_ate:
            for arm in reference:
                if clustered:
                    # weight_var_clustered drops small coefficients before normalising.
                    active = np.abs(arm) > zero_tol
                    total = arm[active].sum()
                    arm[~active] = 0
                    if abs(total) > sum_tol:
                        arm /= total
                else:
                    # weight_var normalises first and keeps every BA coefficient for its point.
                    total = abs(arm.sum())
                    if total >= sum_tol and not 1 - sum_tol < total < 1 + sum_tol:
                        arm /= total
                    if not keep_all:
                        arm[np.abs(arm) <= zero_tol] = 0
        joint_stage(w_ate, y_dat, residuals=ba_residuals)

    return w_ate_export, pot_y, pot_y_var, txt


def ate_effects_print(mcf_: 'ModifiedCausalForest',
                      effect_dic: dict,
                      y_pred_lc: pd.DataFrame | pd.Series | NDArray[Any] | int, *,
                      balancing_test: bool = False,
                      pred_alloc: bool = False,
                      extra_title: str = '',
                      reference_labels: list[str] | None = None,
                      reference_weights: NDArray[np.float64] | None = None,
                      global_first_stage: NDArray[Any] | None = None,
                      global_se: NDArray[np.float64] | None = None,
                      ) -> tuple[NDArray[Any], NDArray[Any], list]:
    """Compute ATE(T)'s from potential outcomes and print them."""
    gen_cfg, ct_cfg, p_cfg = mcf_.gen_cfg, mcf_.ct_cfg, mcf_.p_cfg
    var_cfg, int_cfg, gen_tv_cfg = mcf_.var_cfg, mcf_.int_cfg, mcf_.gen_tv_cfg
    y_pot, y_pot_var = effect_dic['y_pot'], effect_dic['y_pot_var']
    no_of_ates = y_pot.shape[0]
    lc_yes = isinstance(y_pred_lc, (pd.Series, pd.DataFrame))
    if gen_cfg.with_output and lc_yes:
        if reference_weights is None:
            center = np.atleast_1d(np.mean(y_pred_lc, axis=0))
            centers = np.broadcast_to(center, (no_of_ates, center.size))
        else:
            centers = reference_weights @ y_pred_lc.to_numpy().reshape(len(y_pred_lc), -1)
    continuous = gen_cfg.d_type == 'continuous'
    if gen_tv_cfg.yes:
        d_values = gen_tv_cfg.d_dict['main_treat']
        d_sub_values = gen_tv_cfg.d_dict['sub_treat']
        no_of_sub_treat = [len(vals) for vals in d_sub_values]
    else:
        d_values = ct_cfg.d_values_dr_np if continuous else gen_cfg.d_values
        d_sub_values = no_of_sub_treat = None
    no_of_treat = len(d_values)
    y_name = var_cfg.x_name_balance_test if balancing_test else var_cfg.y_name

    if gen_cfg.with_output:
        if gen_tv_cfg.yes:
            group_labels, treatment_labels = mcf_ps.version_display_labels(
                mcf_ps.version_treatment_map(mcf_))
        else:
            group_labels = d_values if reference_labels is None else reference_labels
            treatment_labels = {}
        txt = '\n' * 2 + '=' * 100
        if balancing_test:
            txt += '\nBalancing Tests\n' + '-' * 100
        elif pred_alloc:
            txt += '\nAll are allocated into 1 treatment\n' + '-' * 100
        else:
            txt += '\nAverage Treatment Effects Estimation ' + extra_title + '\n' + '-' * 100
        txt += '\n'

        if gen_cfg.ate_eff and not p_cfg.ate_no_se_only and not balancing_test:
            if global_first_stage is None:
                txt += mcf_ps.print_efficiency_se_info()
            else:
                txt += ('\nEach stage pools the two estimation rounds before computing the ratio.'
                        '\nThe standard errors below refer to reduced-form potentials.\n')

        if pred_alloc:
            txt += 'Average Outcome'
        elif global_first_stage is not None:
            txt += 'Reduced-form potential outcomes'
        else:
            txt += 'Potential outcomes'
        txt += '\n' + '-' * 100
        if p_cfg.se_boot_ate > 1:
            txt += f'\nBootstrap standard errors with {p_cfg.se_boot_ate:<6} replications'
        for o_idx, out_name in enumerate(y_name):
            txt += '\nOutcome variable: ' + out_name
            for a_idx in range(no_of_ates):
                y_pred_lc_ate = centers[a_idx] if lc_yes else None
                if a_idx == 0:
                    txt += '    Reference population: All'
                else:
                    txt += f'\n   Reference population: Treatment group: {group_labels[a_idx-1]}'
                if pred_alloc:
                    txt += '\nTreatment    Average Outcome  SE of AO     '
                else:
                    if mcf_.p_cfg.ate_no_se_only:
                        txt += '\nTreatment  Potential Outcome'
                    else:
                        txt += '\nTreatment  Potential Outcome  SE of PO     '
                if lc_yes:
                    txt += '  Uncentered Outcome'
                if gen_tv_cfg.yes:
                    t_idx = 0
                    for main_idx in range(no_of_treat):
                        for _ in range(no_of_sub_treat[main_idx]):
                            code = gen_tv_cfg.d_all_values_one_label[t_idx]
                            txt += f'\n{treatment_labels[str(code)]:<9} '
                            txt += ate_effects_print_helper(
                                y_pot, y_pot_var, y_pred_lc_ate, a_idx=a_idx, t_idx=t_idx,
                                o_idx=o_idx, ate_no_se_only=mcf_.p_cfg.ate_no_se_only,
                                lc_yes=lc_yes,
                                )
                            t_idx += 1
                        txt += '\n' + '- ' * 50
                else:
                    for t_idx in range(no_of_treat):
                        txt += (f'\n{d_values[t_idx]:>10.5f} ' if continuous
                                else f'\n{d_values[t_idx]:<9} '
                                )
                        txt += ate_effects_print_helper(y_pot, y_pot_var, y_pred_lc_ate,
                                                        a_idx=a_idx, t_idx=t_idx, o_idx=o_idx,
                                                        ate_no_se_only=mcf_.p_cfg.ate_no_se_only,
                                                        lc_yes=lc_yes,
                                                        )
        if pred_alloc:
            txt += '\n' + '-' * 100 + '\nComparison of all-in-1 allocations'
        elif global_first_stage is not None:
            txt += '\n' + '-' * 100 + '\nGlobal LATE (pooled reduced form / pooled first stage)'
            if not p_cfg.ate_no_se_only:
                txt += ('\nJoint inference includes the estimated first stage and its covariance '
                        'with the reduced form, conditional on the fitted forest weights.')
                if p_cfg.se_boot_ate > 1:
                    txt += '\nThe multiplier bootstrap uses the same draw for each shared unit.'
        else:
            txt += '\n' + '-' * 100 + '\nTreatment effects (ATE, ATETs)'
        txt += '\n' + '-' * 100

    no_all_treat = sum(no_of_sub_treat) if gen_tv_cfg.yes else no_of_treat
    if continuous:  # Adjacent dose comparisons
        ate = np.empty((len(y_name), no_of_ates, no_all_treat - 1), dtype=np.float64)
    else:
        ate = np.empty((len(y_name), no_of_ates, round(no_all_treat * (no_all_treat - 1) / 2)),
                       dtype=np.float64
                       )
    ate_se = np.empty_like(ate)
    if balancing_test and gen_cfg.with_output:
        ate_t = np.empty_like(ate)

    old_filters = warnings.filters.copy()
    warnings.filterwarnings('error', category=RuntimeWarning)
    try:
        for o_idx, out_name in enumerate(y_name):
            if gen_cfg.with_output:
                txt += f'\nOutcome variable: {out_name}'
            for a_idx in range(no_of_ates):
                if gen_cfg.with_output:
                    if a_idx == 0:
                        txt += '   Reference population: All'
                        label_ate = 'ATE'
                    else:
                        txt += f'   Reference population: Treatment group {group_labels[a_idx-1]}'
                        label_ate = 'ATET' + (str(d_values[a_idx-1]) if reference_labels is None
                                              else quote(str(group_labels[a_idx-1]), safe=''))
                    txt += '\n' + '- ' * 50
                pot_y_ao = y_pot[a_idx, :, o_idx]
                if mcf_.p_cfg.ate_no_se_only:
                    pot_y_var_ao = None
                else:
                    pot_y_var_ao = mcf_vi.take(y_pot_var, (a_idx, slice(None), o_idx))
                est, stderr, t_val, p_val, effect_list = mcf_est.effect_from_potential(
                    pot_y_ao, pot_y_var_ao, d_values,
                    continuous=continuous, d_sub_values=d_sub_values,
                    se_yes=not p_cfg.ate_no_se_only and global_first_stage is None,
                    )
                if global_first_stage is not None:
                    est = est / global_first_stage[a_idx]
                    if not p_cfg.ate_no_se_only:
                        if global_se is None:
                            raise ValueError('Global LATE requires joint standard errors.')
                        stderr, t_val, p_val = mcf_est.compute_inference(
                            est, np.square(global_se[a_idx, o_idx:o_idx + 1]))
                ate[o_idx, a_idx], ate_se[o_idx, a_idx] = est, stderr
                if balancing_test and gen_cfg.with_output:
                    ate_t[o_idx, a_idx] = t_val
                if gen_cfg.with_output:
                    display_pairs = ([[treatment_labels[str(left)], treatment_labels[str(right)]]
                                      for left, right in effect_list]
                                     if gen_tv_cfg.yes else effect_list)
                    txt += mcf_ps.print_effect(est, stderr, t_val, p_val, display_pairs,
                                               continuous=continuous, gen_tv_cfg_yes=gen_tv_cfg.yes,
                                               )
                    csv_label = label_ate + out_name
                    if global_first_stage is not None:
                        csv_label += '_global_LATE_joint'
                    mcf_ps.effect_to_csv(est, stderr, t_val, p_val, display_pairs,
                                         path=p_cfg.paths['ate_iate_fig_pfad_csv'], label=csv_label)
                    txt += mcf_ps.print_se_info(p_cfg.cluster_std, p_cfg.se_boot_ate)
                    if continuous and not balancing_test and a_idx == 0:
                        dose_response_figure(out_name, var_cfg.d_name[0], est, stderr,
                                             d_values=d_values[1:], int_cfg=int_cfg, p_cfg=p_cfg,
                                             with_output=gen_cfg.with_output
                                             )
    finally:
        warnings.filters = old_filters
    # warnings.resetwarnings()
    if balancing_test and gen_cfg.with_output:
        average_t = np.mean(ate_t)
        txt += '\nVariables investigated for balancing test:'
        for name in var_cfg.x_name_balance_test:
            txt += f' {name}'
        txt += '\n' + '- ' * 50 + '\n' + 'Balancing test summary measure'
        txt += ' (average t-value of ATEs):'
        txt += f' {average_t:6.2f}' + '\n' + '-' * 100
    if gen_cfg.with_output:
        mcf_ps.print_mcf(gen_cfg, txt, summary=True, non_summary=False)
        mcf_ps.print_mcf(gen_cfg, effect_dic['txt_weights'] + txt, summary=False)

    return ate, ate_se, effect_list


def ate_effects_print_helper(y_pot: NDArray[Any],
                             y_pot_var: mcf_vi.Variance,
                             y_pred_lc_ate: NDArray[Any] | None, *,
                             a_idx: int = None, t_idx: int = None,
                             o_idx: int = None,
                             ate_no_se_only: bool = False, lc_yes: bool = True,
                             ) -> str:
    """Print output in this function to avoid code duplication."""
    txt = f' {y_pot[a_idx, t_idx, o_idx]:>12.6f}'
    if not ate_no_se_only:
        sqrt_var = np.sqrt(mcf_vi.take(y_pot_var, (a_idx, t_idx, o_idx)))
        txt += f'   {sqrt_var:>12.6f}'
    if lc_yes:
        y_adjust = y_pot[a_idx, t_idx, o_idx] + y_pred_lc_ate[o_idx]
        txt += f'       {y_adjust:>12.6f}'

    return txt


def iv_reference_masses(n_rows: int, d_pred: NDArray[Any] | None,
                        d_values: list[int] | tuple[int, ...] | NDArray[Any], n_reference: int, *,
                        prediction_weights: NDArray[np.floating] | None = None,
                        choice_based_probs: list[float] | NDArray[np.floating] | None = None,
                        ) -> NDArray[np.float64]:
    """Return the total target weight for the population and each requested treatment subgroup."""
    weights = mcf_tv.version_reference_weights(
        n_rows, d_pred=d_pred, d_values=d_values, reference_index=0,
        prediction_weights=prediction_weights, choice_based_probs=choice_based_probs)
    masses = np.empty((n_reference, 1), dtype=np.float64)
    masses[0, 0] = weights.sum()
    if n_reference > 1:
        if d_pred is None or n_reference != len(d_values) + 1:
            raise ValueError('Treatment-specific IV effects require aligned prediction treatments.')
        observed = np.asarray(d_pred).reshape(-1)
        for index, treatment in enumerate(d_values, start=1):
            masses[index, 0] = weights[observed == treatment].sum()
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError('Each requested IV reference population must have positive target mass.')
    return masses


def get_data_for_final_ate_estimation(data_df: pd.DataFrame,
                                      gen_cfg: 'GenCfg',
                                      p_cfg: 'PCfg',
                                      var_cfg: 'VarCfg', *,
                                      ate: bool = True,
                                      need_count: bool = False,
                                      reference_treatment: str | None = None,
                                      smooth_z: list[bool] | None = None,
                                      ) -> tuple[NDArray[Any] | None, list[NDArray[Any]] | None,
                                                 NDArray[Any] | None, int | None]:
    """Get data needed to compute final weight based estimates.

    Parameters
    ----------
    data_df : DataFrame. Contains prediction data.
    gen_cfg : GenCfg dataclass. General parameters.
    p_cfg : PCfg dataclass. Prediction parameters.
    var_cfg : VarCfg dataclass. Variables.
    ate : Boolean, optional. ATE or GATE estimation. Default is True (ATE).
    need_count : Boolean. Need to count number of observations.
    reference_treatment : Optional treatment variable defining the reference population.
    smooth_z : Optional list of indicators for kernel-smoothed heterogeneity variables.

    Returns
    -------
    d_dat : Numpy array. Treatment.
    z_dat : List of Numpy arrays. Unsmoothed labels retain their original dtype.
    w_dat : Numpy array. External sampling weights.
    obs : Int. Number of observations.

    """
    obs = len(data_df.index) if need_count else None
    w_dat = data_df[var_cfg.w_name].to_numpy(copy=True) if gen_cfg.weighted else None

    # IV stage arms are instrument values; the target population is defined by observed treatment.
    d_names = var_cfg.d_name if reference_treatment is None else [reference_treatment]
    needs_treatment = p_cfg.atet or p_cfg.gatet or p_cfg.choice_based_sampling
    if needs_treatment and d_names[0] in data_df.columns:
        d_dat = np.int32(np.round(data_df[d_names].to_numpy(copy=True)))
    else:
        d_dat = None

    if not ate and var_cfg.z_name:
        z_dat = [data_df[name].to_numpy(copy=False) for name in var_cfg.z_name]
        if smooth_z and any(smooth_z):
            # Keep the common numeric precision previously used in kernel calculations.
            kernel_dtype = np.result_type(*(column.dtype for column in z_dat))
            for idx, smooth in enumerate(smooth_z):
                if smooth:
                    z_dat[idx] = z_dat[idx].astype(kernel_dtype, copy=False)
    else:
        z_dat = None

    return d_dat, z_dat, w_dat, obs


def dose_response_figure(y_name: str, d_name: str,
                         effects: NDArray[Any],
                         stderr: NDArray[Any], *,
                         d_values: list | NDArray[Any],
                         int_cfg: 'IntCfg',
                         p_cfg: dict,
                         with_output: bool = True,
                         ) -> None:
    """Plot average effects between adjacent doses at their upper endpoints."""
    titel = 'Average effect between adjacent doses: ' + y_name + ' ' + d_name
    file_title = 'DR_adjacent' + y_name + d_name
    cint = norm.ppf(p_cfg.ci_level + 0.5 * (1 - p_cfg.ci_level))
    upper = effects + stderr * cint
    lower = effects - stderr * cint
    label_ci = f'{p_cfg.ci_level:2.0%}-CI'
    label_m, label_0, line_0 = 'ATE', '_nolegend_', '_-k'
    zeros = np.zeros_like(effects)
    file_name_jpeg = p_cfg.paths['ate_iate_fig_pfad_jpeg'] / f'{file_title}.jpeg'
    file_name_pdf = p_cfg.paths['ate_iate_fig_pfad_pdf'] / f'{file_title}.pdf'
    file_name_csv = p_cfg.paths['ate_iate_fig_pfad_csv'] / f'{file_title}plotdat.csv'
    fig, axs = plt.subplots()
    axs.set_title(titel.replace('vs', ' vs '))
    axs.set_ylabel('Average effect between adjacent doses')
    axs.set_xlabel('Dose (upper endpoint)')
    axs.plot(d_values, effects, label=label_m, color='b')
    axs.plot(d_values, zeros, line_0, label=label_0)
    axs.fill_between(d_values, upper, lower, alpha=0.3, color='b', label=label_ci)
    axs.legend(loc=int_cfg.legend_loc, shadow=True, fontsize=int_cfg.fontsize)
    if with_output:
        mcf_sys.delete_file_if_exists(file_name_jpeg)
        mcf_sys.delete_file_if_exists(file_name_pdf)
        fig.savefig(file_name_jpeg, dpi=int_cfg.dpi)
        fig.savefig(file_name_pdf, dpi=int_cfg.dpi)
        if int_cfg.show_plots:
            plt.show()
        plt.close()

        upper, lower = upper.reshape(-1, 1), lower.reshape(-1, 1)
        effects = effects.reshape(-1, 1)
        d_values_np = np.array(d_values, copy=True).reshape(-1, 1)
        effects_et_al = np.concatenate((upper, effects, lower, d_values_np), axis=1)
        cols = ['upper', 'effects', 'lower', 'd_values']
        datasave = pd.DataFrame(data=effects_et_al, columns=cols)
        mcf_sys.delete_file_if_exists(file_name_csv)
        datasave.to_csv(file_name_csv, index=False)
