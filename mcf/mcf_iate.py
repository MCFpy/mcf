"""
Created on Mon Jun 19 15:51:30 2023.

@author: MLechner

Contains the functions needed for computing the IATE.

@author: MLechner
-*- coding: utf-8 -*-
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from threading import Lock
from types import TracebackType
from typing import Any, Self, TYPE_CHECKING
import warnings

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.sparse import csr_matrix, vstack
try:
    import ray
except (ImportError, OSError):
    ray = None
try:
    from tqdm.auto import tqdm
except (ImportError, OSError):
    tqdm = None

from mcf import mcf_version_inference as mcf_vi
from mcf.mcf_effect_helpers import interpolate_dose_weights, normalise_dose_weights
from mcf import mcf_bias_adjustment as mcf_ba
from mcf.mcf_bias_adjustment_variance import get_ba_residuals
from mcf import mcf_bias_adjustment_cuda as mcf_ba_cuda
from mcf import mcf_estimation as mcf_est
from mcf import mcf_cuda, mcf_iate_cuda
from mcf import mcf_general as mcf_gp
from mcf import mcf_general_sys as mcf_sys
from mcf import mcf_print_stats as mcf_ps
from mcf.mcf_versions import get_tv_data, version_wregr, GenTvData, predict_version_scores
from mcf import mcfoptp_parallel_backend_ray_classical as mcf_ray
from mcf.mcfoptp_parallel_backend_forest_executor import (forest_executor_with_shared,
                                                          map_task_batches, forest_executor_context,
                                                          )
from mcf.mcfoptp_parallel_backends_base import TaskSpec, print_runtime_info


type ArrayLike = NDArray[Any] | None
type IateRow = tuple[int, NDArray[Any], mcf_vi.Variance, ArrayLike, mcf_vi.Variance]
type WeightTotals = tuple[NDArray[np.float64], ...]

type IateBuffers = tuple[NDArray[Any], mcf_vi.Variance, ArrayLike, mcf_vi.Variance]


if TYPE_CHECKING:
    from torch import device as TorchDevice
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, IntCfg, CtGrid, PBaCfg, GenTvCfg
    from mcf.mcf_init_predict import PCfg


@dataclass(slots=True)
class IateCudaSession:
    """Hold donor tensors for one prediction sample, forest fold and estimation round."""

    devices: tuple['TorchDevice', ...]
    donors: dict['TorchDevice', mcf_iate_cuda.IateDonors] = field(default_factory=dict, init=False)
    ba_training: dict['TorchDevice', mcf_ba_cuda.BaDataCuda] = field(default_factory=dict,
                                                                    init=False)
    precision: int = field(default=32, init=False)
    outcome_origins: ArrayLike = field(default=None, init=False)
    executor: ThreadPoolExecutor | None = field(default=None, init=False)

    def __enter__(self) -> Self:
        """Reuse the same device worker pool over successive host weight chunks."""
        if len(self.devices) > 1:
            self.executor = ThreadPoolExecutor(max_workers=len(self.devices))
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Finish all workers before releasing their donor state, also on failure."""
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        self.donors.clear()
        self.ba_training.clear()
        self.outcome_origins = None


def iate_est_mp(mcf_: 'ModifiedCausalForest',
                weights_dic: dict,
                w_ate: NDArray[Any], *,
                reg_round: bool = True,
                iv_scaling: bool = False,
                iv: bool = False,
                x_tv_df: pd.DataFrame | None = None,
                x_tv_pred_np: NDArray[Any] | None = None,
                print_progress: bool = True,
                weight_diagnostics: bool = True,
                tv_scores_pred_precomp: list[NDArray[Any] | None] | None = None,
                cuda_session: IateCudaSession | None = None,
                ) -> tuple[NDArray[Any], mcf_vi.Variance, ArrayLike, mcf_vi.Variance, str]:
    """
    Estimate IATE and their standard errors, MP version.

    Parameters
    ----------
    mcf_ : mcf object.

    weights_dic : Dict.
              Contains weights and numpy data.
    balancing_test: Boolean.
              Default is False.
    reg_round : Boolean.
              First round of estimation

    Returns
    -------
    pot_y : Numpy array. Potential outcomes.
    pot_y_var : Numpy array. Variance of potential outcomes.

    """
    def warn_text_to_console() -> None:
        print('If prediction file is large, this step may take long. If '
              'nothing seems to happen, it may be worth to try do the '
              'estimation without using "sparse" weight matrix. This needs '
              'more memory, but could be substantially faster '
              '(int_weight_as_sparse = False).'
              )

    p_cfg, int_cfg, gen_cfg = mcf_.p_cfg, mcf_.int_cfg, mcf_.gen_cfg
    var_cfg, ct_cfg = mcf_.var_cfg, mcf_.ct_cfg
    p_ba_cfg, gen_tv_cfg = mcf_.p_ba_cfg, mcf_.gen_tv_cfg
    zero_tol = int_cfg.zero_tol
    progress = gen_cfg.with_output and gen_cfg.verbose and print_progress
    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, progress)

    iate_m_ate_flag = p_cfg.iate_m_ate and not iv_scaling
    if reg_round and not iv_scaling:
        iate_se_flag, se_boot_iate = p_cfg.iate_se, p_cfg.se_boot_iate
    else:
        iate_se_flag = se_boot_iate = False

    if gen_cfg.with_output and gen_cfg.verbose:
        print('\nComputing IATEs 1/2 (potential outcomes)')

    weights, y_dat = weights_dic['weights'], weights_dic['y_dat_np']
    w_dat = weights_dic['w_dat_np'] if gen_cfg.weighted else None

    cluster_contrasts = False
    if p_cfg.cluster_std and iate_se_flag:
        cl_dat = weights_dic['cl_dat_np']
        if gen_cfg.d_type == 'discrete':
            clusters = mcf_vi.cluster_index(cl_dat)
            no_of_cluster = clusters.count
            cluster_contrasts = no_of_cluster < len(y_dat)
            if cluster_contrasts:
                cl_dat = clusters
        else:
            no_of_cluster = len(np.unique(cl_dat))
    else:
        no_of_cluster = cl_dat = None

    # Joint cluster inference uses the same donor-level contributions as ATE and GATE.
    n_x = weights[0].shape[0] if int_cfg.weight_as_sparse else len(weights)
    devices = ()
    combined_adjustment = gen_tv_cfg.yes and p_ba_cfg.yes
    if int_cfg.cuda and not (cluster_contrasts or combined_adjustment) and n_x:
        if cuda_session is not None:
            devices = cuda_session.devices[:n_x]
        elif not mcf_.low_mem_cfg.yes:
            devices = mcf_cuda.selected_cuda_devices(getattr(int_cfg, 'cuda_devices', None))[:n_x]
    cuda = bool(devices)

    if p_ba_cfg.yes:
        # Extract information needed for bias adjustment
        ba_data = mcf_ba.get_ba_data_prediction(weights_dic, p_ba_cfg)
    else:
        ba_data = None

    ba_residuals = get_ba_residuals(
        weights_dic, p_ba_cfg, bootstrap=se_boot_iate, se_yes=iate_se_flag)
    if ba_data is not None:
        ba_data = replace(ba_data, residuals=ba_residuals)

    if gen_tv_cfg.yes:
        if (cuda and cuda_session is not None and x_tv_pred_np is not None
                and all(device in cuda_session.donors for device in devices)):
            # Training covariates were transformed and transferred with this fold's first chunk.
            d_train, x_tv_train, x_tv_pred = weights_dic['d_dat'], None, x_tv_pred_np
        else:
            d_train, x_tv_train, x_tv_pred = get_tv_data(
                x_tv_df, weights_dic, mcf_.var_cfg, zero_tol=zero_tol,
                x_tv_pred_np=x_tv_pred_np, score_names=gen_tv_cfg.score_names)
        gen_tv_data = GenTvData(d_train=d_train, x_tv_train=x_tv_train, x_tv_pred=x_tv_pred,)
    else:
        gen_tv_data = None
    tv_scores_train_np = tv_scores_pred_np = None  # Prepared global version scores

    n_y, no_of_out = len(y_dat), len(var_cfg.y_name)
    if gen_cfg.d_type == 'continuous':
        no_of_treat = ct_cfg.grid_w
        d_values_dr = ct_cfg.d_values_dr_np
        no_of_treat_dr = len(d_values_dr)
    else:
        no_of_treat, d_values = gen_cfg.no_of_treat, gen_cfg.d_values
        no_of_treat_dr, d_values_dr = no_of_treat, d_values

    n_levels = gen_tv_cfg.no_of_treat_all if gen_tv_cfg.yes else no_of_treat_dr
    pot_y = np.empty((n_x, n_levels, no_of_out))
    weight_diagnostics = gen_cfg.with_output and weight_diagnostics
    totals: WeightTotals = ()
    if weight_diagnostics:
        thresholds = (n_levels, len(p_cfg.q_w))
        totals = (*[np.zeros(n_levels) for _ in range(6)], np.zeros((n_levels, 3)),
                  np.zeros(thresholds), np.zeros(thresholds), np.zeros(n_levels))

    pot_y_m_ate = np.empty_like(pot_y) if iate_m_ate_flag else None
    pot_y_var = np.empty_like(pot_y) if iate_se_flag else None
    pot_y_m_ate_var = np.empty_like(pot_y) if (iate_se_flag and iate_m_ate_flag
                                               ) else None
    continuous = gen_cfg.d_type == 'continuous'
    joint_variance = gen_tv_cfg.yes or cluster_contrasts
    pot_y_var = mcf_vi.wrap(pot_y_var, joint_variance, adjacent=continuous)
    pot_y_m_ate_var = mcf_vi.wrap(pot_y_m_ate_var, joint_variance, adjacent=continuous)
    if joint_variance:
        if pot_y_var is not None:
            pot_y_var.marginal.fill(0)
        if pot_y_m_ate_var is not None:
            pot_y_m_ate_var.marginal.fill(0)

    if w_ate is not None:
        w_ate = w_ate[0, :, :]
    if not p_cfg.iate_m_ate:
        w_ate = None
    if gen_cfg.mp_automatic:
        maxworkers = mcf_sys.find_no_of_workers(gen_cfg.mp_parallel, gen_cfg.sys_share,
                                                zero_tol=int_cfg.zero_tol,
                                                )
    else:
        maxworkers = gen_cfg.mp_parallel

    if gen_tv_cfg.yes:
        score_type = gen_tv_cfg.score_type or ()
        if isinstance(score_type, str):
            score_type = (score_type,)

        global_tv_scores = (gen_tv_cfg.addscores
                            and not gen_tv_cfg.score_version_local
                            and ('prop_version' in score_type or 'prog_version' in score_type)
                            )
        if global_tv_scores:
            if gen_tv_cfg.scores_version_round is None:
                raise ValueError('Global version scores require gen_tv_cfg.scores_version_round.')
            if len(gen_tv_cfg.scores_version_round) != no_of_treat:
                raise ValueError('Global version scores must contain one entry per main treatment.')
            if gen_tv_data is None or gen_tv_data.x_tv_pred is None:
                raise ValueError('Global version scores require x_tv_pred.')
            if x_tv_df is None:
                raise ValueError('Global version-score prediction requires named covariates in '
                                 'x_tv_df, even when x_tv_pred_np is supplied.'
                                 )
            if len(x_tv_df) != n_x or gen_tv_data.x_tv_pred.shape[0] != n_x:
                raise ValueError('Prediction covariates must have one row per IATE observation.')

            ps_v_yes = 'prop_version' in score_type
            pg_v_yes = 'prog_version' in score_type
            if cuda:
                dtype_vers = mcf_est.dtype_score(obs_bigdata=int_cfg.obs_bigdata, obs1=0, obs2=n_x)
            else:
                # Defer CPU downcasting to the existing per-regression precision rule.
                dtype_vers = np.float64

            tv_scores_train_np = []
            for score_dc in gen_tv_cfg.scores_version_round:
                if score_dc.names is None or len(score_dc.names) == 0:
                    tv_scores_train_np.append(None)
                    continue
                if score_dc.scores_np is None:
                    raise ValueError('Global version-score IATE requires cached outcome scores.')
                if score_dc.scores_np.shape != (n_y, len(score_dc.names)):
                    raise ValueError('Cached version scores do not match the forest outcome rows '
                                     'and score columns.'
                                     )
                tv_scores_train_np.append(score_dc.scores_np)

            tv_scores_pred_np = predict_version_scores(x_tv_df,
                                                       gen_tv_cfg.scores_version_round,
                                                       ps_yes=ps_v_yes, pg_yes=pg_v_yes,
                                                       dtype=dtype_vers, zero_tol=zero_tol,
                                                       scores_precomputed
                                                           =tv_scores_pred_precomp,
                                                       )
            if not cuda:
                gen_tv_data = GenTvData(d_train=d_train,
                                        x_tv_train=x_tv_train, x_tv_pred=x_tv_pred,
                                        scores_pred=tv_scores_pred_np,
                                        )
    if gen_cfg.mp_parallel < 1.5 or cuda:
        # The CUDA path runs one host thread per GPU inside this process.
        maxworkers = 1

    if maxworkers > 1 and int_cfg.mp_use_old_ray:
        if ray is None or ray_iate_func1_for_mp_many_obs is None:
            raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                              'Install ray or use the new backend with '
                              'mp_use_old_ray=False.'
                              )
        if not ray.is_initialized():
            ray_is_running, maxworkers = mcf_ray.init_ray_with_fallback(
                maxworkers, gen_cfg,
                mem_object_store=int_cfg.mem_object_store_3,
                mem_object_store_2=int_cfg.mem_object_store_2,
                ray_err_txt='Ray does not startup in IATE estimation 1/2',
                )
            if not ray_is_running:
                maxworkers = 1

    if not cuda:
        print_runtime_info(gen_cfg, int_cfg, maxworkers, txt_method='IATE 1/2')
        if gen_cfg.with_output and gen_cfg.verbose:
            print('Number of parallel processes (IATE): ', maxworkers)
    if int_cfg.weight_as_sparse:
        iterator = len(weights)   # Number of treatments
    kw_args = {'no_of_out': no_of_out, 'n_y': n_y, 'ct_cfg': ct_cfg, 'int_cfg': int_cfg,
               'gen_cfg': gen_cfg, 'p_cfg': p_cfg, 'iate_se_flag': iate_se_flag,
               'se_boot_iate': se_boot_iate, 'iate_m_ate_flag': iate_m_ate_flag,
               'gen_tv_cfg': gen_tv_cfg, 
               }
    if gen_cfg.with_output and not weight_diagnostics:
        worker_cfg = copy(gen_cfg)
        worker_cfg.with_output = False
        kw_args['gen_cfg'] = worker_cfg

    if maxworkers == 1:
        if cuda:
            session = IateCudaSession(devices) if cuda_session is None else cuda_session
            totals = _iate_cuda_predictions(
                session, devices, weights, y_dat, (pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var),
                mcf_=mcf_, worker_args=kw_args, w_dat=w_dat, w_ate=w_ate, cl_dat=cl_dat,
                no_of_cluster=no_of_cluster, gen_tv_data=gen_tv_data, ba_data=ba_data,
                ba_residuals=ba_residuals, tv_scores_train=tv_scores_train_np,
                tv_scores_pred=tv_scores_pred_np, no_of_treat_dr=no_of_treat_dr, iv=iv,
                print_progress=progress, totals=totals)
        else:

            iterator_idx = range(n_x)
            if use_tqdm:
                iterator_idx = tqdm(iterator_idx, total=n_x, desc='IATE 1/2', leave=False,
                                    dynamic_ncols=True
                                    )
            for idx in iterator_idx:
                if int_cfg.weight_as_sparse:
                    weights_idx = [weights[t_idx][idx, :] for t_idx in range(iterator)]
                else:
                    weights_idx = weights[idx]
                ret_all_i = iate_func1_for_mp(idx, weights_idx,
                                              cl_dat=cl_dat, no_of_cluster=no_of_cluster,
                                              w_dat=w_dat, w_ate=w_ate, y_dat=y_dat,
                                              **kw_args,
                                              ba_data=ba_data, p_ba_cfg=p_ba_cfg,
                                              gen_tv_data=gen_tv_data, iv=iv,
                                              )
                assign_ret_all_i(pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var, ret_all_i[:5])
                if weight_diagnostics:
                    totals = add_weight_totals(totals, (*ret_all_i[5][:9], ret_all_i[6]))
                mcf_gp.progress_clean_memory(output=output_clean, current_idx=idx+1, total=n_x)
    else:
        rows_per_split = 1e9    # Just a large number; feature is not used
        no_of_splits = round(n_x / rows_per_split)
        no_of_splits = min(max(no_of_splits, maxworkers), n_x)
        if gen_cfg.with_output and gen_cfg.verbose:
            print('IATE-1: Avg. number of obs per split:',
                  f'{n_x / no_of_splits:5.2f}.',
                  ' Number of splits: ', no_of_splits)
        obs_idx_list = np.array_split(np.arange(n_x), no_of_splits)
        ray_err_txt='Ray does not startup in IATE estimation 1/2'
        if int_cfg.mp_use_old_ray:
            if ray is None or ray_iate_func1_for_mp_many_obs is None:
                raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                                   'Install ray or use the new backend with mp_use_old_ray=False.'
                                   )
            if not ray.is_initialized():
                mcf_ray.init_ray_with_fallback(maxworkers, gen_cfg,
                                               mem_object_store=int_cfg.mem_object_store_3,
                                               mem_object_store_2=int_cfg.mem_object_store_2,
                                               ray_err_txt=ray_err_txt,
                                               )
            mcf_ray.print_object_store(gen_cfg, int_cfg.mem_object_store_3)
            y_dat_ref, gen_tv_data_ref = mcf_ray.ray_put_all(y_dat, gen_tv_data)

            if int_cfg.weight_as_sparse:
                still_running = [ray_iate_func1_for_mp_many_obs.remote(
                    idx, [weights[t_idx][idx, :] for t_idx in range(iterator)],
                    cl_dat=cl_dat, no_of_cluster=no_of_cluster, w_dat=w_dat, w_ate=w_ate,
                    y_dat=y_dat_ref,
                    **kw_args,
                    ba_data=ba_data, p_ba_cfg=p_ba_cfg, gen_tv_data=gen_tv_data_ref, iv=iv,
                    ) for idx in obs_idx_list
                    ]
                if gen_cfg.with_output and gen_cfg.verbose:
                    warn_text_to_console()
            else:
                still_running = [ray_iate_func1_for_mp_many_obs.remote(
                    idx, [weights[idxx] for idxx in idx],
                    cl_dat=cl_dat, no_of_cluster=no_of_cluster, w_dat=w_dat, w_ate=w_ate,
                    y_dat=y_dat_ref,
                    **kw_args,
                    ba_data=ba_data, p_ba_cfg=p_ba_cfg, gen_tv_data=gen_tv_data_ref, iv=iv,
                    )
                    for idx in obs_idx_list
                    ]
            jdx = 0
            pbar = (tqdm(total=no_of_splits, desc='IATE 1/2', leave=False, dynamic_ncols=True)
                    if use_tqdm else None
                    )
            try:
                while len(still_running) > 0:
                    finished, still_running = ray.wait(still_running, num_returns=1)
                    finished_res = ray.get(finished)
                    for ret_all_i_list, batch_totals in finished_res:
                        for ret_all_i in ret_all_i_list:
                            assign_ret_all_i(pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var,
                                             ret_all_i)
                        totals = add_weight_totals(totals, batch_totals)
                        jdx += 1
                        if pbar is not None:
                            pbar.update(1)

                        mcf_gp.progress_clean_memory(output=output_clean, current_idx=jdx,
                                                     total=no_of_splits,
                                                     )
            finally:
                if pbar is not None:
                    pbar.close()

            *_, finished_res, finished = mcf_ray.ray_del_refs(f1=finished_res, f2=finished,
                                                              mp_ray_del=int_cfg.mp_ray_del,
                                                              )
        else:
            shared_iate_data = {'y_dat': y_dat, 'gen_tv_data': gen_tv_data}
            fail_txt='Failed to make executor in IATE estimation 1/2.'
            with forest_executor_with_shared(int_cfg=int_cfg, maxworkers=maxworkers,
                                             shared_obj=shared_iate_data,
                                             shared_name='iate_func1_data',
                                             ray_err_txt=ray_err_txt, fail_txt=fail_txt,
                                             ) as (executor, data_handle, maxworkers):
                if int_cfg.weight_as_sparse:
                    if gen_cfg.with_output and gen_cfg.verbose:
                        warn_text_to_console()

                    tasks = [TaskSpec(func=iate_func1_many_obs_backend,
                                      kwargs={'obs_idx': idx,
                                              'weights_chunk': [weights[t_idx][idx, :]
                                                                for t_idx in range(iterator)
                                                                ],
                                              'data': data_handle,
                                              'cl_dat': cl_dat,
                                              'no_of_cluster': no_of_cluster,
                                              'w_dat': w_dat,
                                              'w_ate': w_ate,
                                              'kw_args': kw_args,
                                              'ba_data': ba_data,
                                              'p_ba_cfg': p_ba_cfg,
                                              'iv': iv,
                                              },
                                      name=f'iate_func1_{jdx}',
                                      )
                             for jdx, idx in enumerate(obs_idx_list)
                             ]
                else:
                    tasks = [TaskSpec(func=iate_func1_many_obs_backend,
                                      kwargs={'obs_idx': idx,
                                              'weights_chunk': [weights[idxx] for idxx in idx],
                                              'data': data_handle,
                                              'cl_dat': cl_dat,
                                              'no_of_cluster': no_of_cluster,
                                              'w_dat': w_dat,
                                              'w_ate': w_ate,
                                              'kw_args': kw_args,
                                              'ba_data': ba_data,
                                              'p_ba_cfg': p_ba_cfg,
                                              'iv': iv,
                                              },
                                      name=f'iate_func1_{jdx}',
                                      )
                             for jdx, idx in enumerate(obs_idx_list)
                             ]
                jdx = 0
                pbar = (tqdm(total=no_of_splits, desc='IATE 1/2', leave=False, dynamic_ncols=True)
                        if use_tqdm else None
                        )
                try:
                    for ret_all_i_list, batch_totals in map_task_batches(
                            executor=executor, tasks=tasks, int_cfg=int_cfg, maxworkers=maxworkers,
                            min_worker_waves=4 if int_cfg.mp_backend == 'joblib' else 1):
                        for ret_all_i in ret_all_i_list:
                            assign_ret_all_i(pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var,
                                             ret_all_i)
                        totals = add_weight_totals(totals, batch_totals)
                        jdx += 1
                        if pbar is not None:
                            pbar.update(1)
                        mcf_gp.progress_clean_memory(output=output_clean, current_idx=jdx,
                                                     total=no_of_splits,
                                                     )
                finally:
                    if pbar is not None:
                        pbar.close()
    if weight_diagnostics:
        (nonzero, equal_0, mean_nonzero, std_nonzero, gini_all, gini_nonzero,
         share_largest_q, sum_larger, obs_larger, share_censored) = totals
        txt = '\n' + '=' * 100
        txt += ('\nAnalysis of weights (normalised to add to 1) of IATE'
                '(stats are averaged over all effects)')
        txt += mcf_ps.txt_weight_stat(nonzero=nonzero / n_x, equalzero=equal_0 / n_x,
                                      mean_nonzero=mean_nonzero / n_x,
                                      std_nonzero=std_nonzero / n_x, gini_all=gini_all / n_x,
                                      gini_nonzero=gini_nonzero / n_x,
                                      share_largest_q=share_largest_q / n_x,
                                      sum_larger=sum_larger / n_x, obs_larger=obs_larger / n_x,
                                      gen_cfg=gen_cfg, p_cfg=p_cfg,
                                      share_censored=share_censored / max(n_x, 1),
                                      continuous=gen_cfg.d_type == 'continuous',
                                      d_values_cont=d_values_dr,
                                      )
    else:
        txt = ''

    return pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var, txt


def _iate_cuda_predictions(session: IateCudaSession, devices: tuple['TorchDevice', ...],
                           weights: list[Any], y_dat: NDArray[Any], outputs: IateBuffers, *,
                           mcf_: 'ModifiedCausalForest', worker_args: dict[str, Any],
                           w_dat: ArrayLike, w_ate: ArrayLike, cl_dat: ArrayLike,
                           no_of_cluster: int | None, gen_tv_data: GenTvData | None,
                           ba_data: mcf_ba.BaData | None, ba_residuals: ArrayLike,
                           tv_scores_train: list[ArrayLike] | None,
                           tv_scores_pred: list[ArrayLike] | None,
                           no_of_treat_dr: int, iv: bool, print_progress: bool,
                           totals: WeightTotals) -> WeightTotals:
    """Compute disjoint prediction rows on each GPU, using every donor on each device."""
    gen_cfg, int_cfg, p_cfg = mcf_.gen_cfg, mcf_.int_cfg, mcf_.p_cfg
    tv_cfg, ba_cfg = mcf_.gen_tv_cfg, mcf_.p_ba_cfg
    pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var = outputs
    n_x, n_levels, no_of_out = pot_y.shape
    if gen_cfg.with_output and gen_cfg.verbose:
        device_names = ', '.join(map(str, devices))
        message = f'Computing IATEs on {len(devices)} CUDA device(s): {device_names}.'
        if gen_cfg.d_type == 'continuous':
            message += ' Continuous-treatment CUDA estimation is experimental.'
        mcf_ps.print_mcf(gen_cfg, message, summary=True)

    if any(device not in session.donors for device in devices):
        # Preserve within-column differences. IV weights retain their original outcome mass.
        origins = [mcf_gp.compact_origin(column) for column in y_dat.T]
        session.precision = 64 if iv and any(origins) else 32
        if not iv and any(origins):
            centered = np.empty(y_dat.shape, dtype=np.float32, order='F')
            for col, origin in enumerate(origins):
                values = y_dat[:, col]
                centered[:, col] = mcf_gp.offset_column(values, origin) if origin else values
            y_dat = centered
            session.outcome_origins = np.asarray(origins, dtype=np.float64)
    precision, outcome_origins = session.precision, session.outcome_origins
    x_tv_pred = gen_tv_data.x_tv_pred if tv_cfg.yes else None
    feature_bytes = 4 * (x_tv_pred.shape[1] if x_tv_pred is not None else 0)
    if tv_scores_pred is not None:
        feature_bytes += 4 * sum(s.shape[1] for s in tv_scores_pred if s is not None)
    ba_columns = 0
    if ba_cfg.yes:
        mcf_iate_cuda.check_ba_cuda_configuration(gen_cfg, p_cfg, tv_cfg)
        ba_columns = 1 + sum(block.shape[1] for block in (ba_data.x_ba_train,
                             ba_data.prog_sc_train, ba_data.prop_sc_train) if block is not None)
    # Static donor arrays are resident before sizing each card's remaining workspace.
    scratch_bytes = 0
    if pot_y_m_ate is not None or (pot_y_var is not None and int_cfg.keep_w0):
        scratch_bytes = 64 * len(y_dat)
    if ba_residuals is not None:
        scratch_bytes += 24 * len(y_dat)
    scalar_bytes = precision // 8
    level_bytes = 8 if outcome_origins is not None else scalar_bytes
    output_bytes = n_levels * level_bytes
    if pot_y_var is not None:
        contrast_count = 0
        if gen_cfg.d_type == 'continuous':
            contrast_count = no_of_treat_dr - 1
        elif tv_cfg.yes:
            contrast_count = sum(k * (k - 1) // 2 for k in tv_cfg.no_of_treat_per_main)
        output_bytes += scalar_bytes * (n_levels + contrast_count)
    output_bytes *= no_of_out * (1 + (pot_y_m_ate is not None))
    preserve_dtype = ba_cfg.yes or precision == 64
    output_lock = Lock()

    def estimate_rows(index: int, device: 'TorchDevice') -> WeightTotals:
        """Keep donor tensors resident while each assigned prediction batch is processed."""
        rows = slice(index * n_x // len(devices), (index + 1) * n_x // len(devices))
        donors = session.donors.get(device)
        if donors is None:
            donors = mcf_iate_cuda.prepare_iate_donors(
                y_dat, device=device, precision=precision, cl_dat_np=cl_dat, w_dat_np=w_dat,
                w_ate_np=w_ate if pot_y_m_ate is not None else None,
                outcome_origins_np=outcome_origins, ba_residuals_np=ba_residuals,
                d_tv_train_np=gen_tv_data.d_train if tv_cfg.yes else None,
                x_tv_train_np=gen_tv_data.x_tv_train if tv_cfg.yes else None,
                tv_sub_treat_np=tv_cfg.d_dict['sub_treat'] if tv_cfg.yes else None,
                tv_d_all_values_np=tv_cfg.d_all_values if tv_cfg.yes else None,
                tv_scores_train_np=tv_scores_train)
            if ba_cfg.yes:
                session.ba_training[device] = mcf_ba_cuda.prepare_ba_training_cuda(
                    ba_data, y_dat[:, 0], device=device, zero_tol=int_cfg.zero_tol)
            session.donors[device] = donors
        load_ba_targets = None
        target_bytes = feature_bytes
        if ba_cfg.yes:
            load_ba_targets, target_bytes = mcf_ba_cuda.prepare_ba_batches_cuda(
                ba_data, y_dat[:, 0], device=device, zero_tol=int_cfg.zero_tol,
                prepared=session.ba_training[device])
        storage = mcf_iate_cuda._weight_storage(
            weights, n_x, weight_as_sparse=int_cfg.weight_as_sparse,
            preserve_dtype=preserve_dtype, rows=rows)
        batch_size = mcf_iate_cuda.max_batch_size(
            rows.stop - rows.start, weights, 0.33, int_cfg.weight_as_sparse, gen_cfg,
            device=device,
            contrast_bytes_per_row=output_bytes, feature_bytes_per_row=target_bytes,
            scratch_bytes=scratch_bytes, preserve_weight_dtype=preserve_dtype,
            ba_columns=ba_columns, weight_storage=storage, show_memory=len(devices) == 1)

        diagnostics: WeightTotals = ()
        for start in range(rows.start, rows.stop, batch_size):
            batch = slice(start, min(start + batch_size, rows.stop))
            size = batch.stop - start
            if size == n_x:
                batch_weights = weights
            elif int_cfg.weight_as_sparse:
                batch_weights = [weight[batch, :] for weight in weights]
            else:
                batch_weights = weights[batch]
            batch_scores = ([score[batch] if score is not None else None
                             for score in tv_scores_pred] if tv_scores_pred is not None
                            else None)
            values, var, differences, diff_var, stats, censored = mcf_iate_cuda.iate_cuda(
                batch_weights, donors=donors, device=device, precision=precision,
                no_of_cluster=no_of_cluster, p_ba_cfg=ba_cfg, **worker_args,
                ba_data=load_ba_targets(batch) if load_ba_targets is not None else None,
                x_tv_pred_np=x_tv_pred[batch] if x_tv_pred is not None else None,
                tv_scores_pred_np=batch_scores, n_x=size, no_of_treat_dr=no_of_treat_dr,
                iv=iv, print_progress=print_progress and len(devices) == 1)
            pot_y[batch] = values
            if pot_y_m_ate is not None:
                pot_y_m_ate[batch] = differences
            if pot_y_var is not None:
                # Packed contrast arrays can be created on first assignment by any worker.
                with output_lock:
                    mcf_vi.assign(pot_y_var, batch, var)
                    if pot_y_m_ate_var is not None:
                        mcf_vi.assign(pot_y_m_ate_var, batch, diff_var)
            for batch_stats in stats:
                diagnostics = add_weight_totals(diagnostics, (*batch_stats, censored * size))
            del batch_weights, values, var, differences, diff_var
        return diagnostics

    # Device results follow row order, independent of worker completion.
    for diagnostics in mcf_cuda.run_on_devices(devices, estimate_rows, executor=session.executor):
        totals = add_weight_totals(totals, diagnostics)
    return totals


def iate_func1_many_obs_backend(*, obs_idx: Any,
                                weights_chunk: list[Any],
                                data: dict[str, Any],
                                cl_dat: Any,
                                no_of_cluster: int,
                                w_dat: Any,
                                w_ate: Any,
                                kw_args: dict[str, Any],
                                ba_data: Any,
                                p_ba_cfg: Any,
                                iv: bool,
                                ) -> Any:
    """Backend-agnostic wrapper for one IATE chunk."""
    return iate_func1_for_mp_many_obs(obs_idx, weights_chunk,
                                      cl_dat=cl_dat, no_of_cluster=no_of_cluster, w_dat=w_dat,
                                      w_ate=w_ate, y_dat=data['y_dat'], **kw_args, ba_data=ba_data,
                                      p_ba_cfg=p_ba_cfg, gen_tv_data=data['gen_tv_data'], iv=iv,
                                      )


def iate_effects_print(mcf_: 'ModifiedCausalForest',
                       effect_dic: dict,
                       effect_m_ate_dic: dict,
                       y_pred_x_df: pd.DataFrame, *,
                       extra_title: str = '',
                       iv: bool = False,
                       print_progress: bool = True,
                       report: dict | None = None,
                       ) -> tuple[NDArray[Any], NDArray[Any], list[NDArray[Any], NDArray[Any]],
                                  pd.DataFrame | None, str
                                  ]:
    """Compute, print effects, add potential outcomes to prediction data."""
    p_cfg, int_cfg, gen_cfg = mcf_.p_cfg, mcf_.int_cfg, mcf_.gen_cfg
    var_cfg, ct_cfg, lc_cfg = mcf_.var_cfg, mcf_.ct_cfg, mcf_.lc_cfg
    gen_tv_cfg = mcf_.gen_tv_cfg
    # low_mem_cfg = mcf_.low_mem_cfg
    zero_tol = int_cfg.zero_tol
    progress = gen_cfg.with_output and gen_cfg.verbose and print_progress
    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, progress)

    if gen_cfg.d_type == 'continuous':
        no_of_treat = ct_cfg.grid_w
        d_values_dr = ct_cfg.d_values_dr_np
        no_of_treat_dr = len(d_values_dr)
        d_sub_values = None
    else:
        no_of_treat, d_values = gen_cfg.no_of_treat, gen_cfg.d_values
        no_of_treat_dr, d_values_dr = no_of_treat, d_values
        d_sub_values = gen_tv_cfg.d_dict['sub_treat'] if gen_tv_cfg.yes else None

    if gen_tv_cfg.yes:
        no_of_treat_pot = gen_tv_cfg.no_of_treat_all
        d_values_pot = gen_tv_cfg.d_all_values_one_label
    else:
        no_of_treat_pot = no_of_treat_dr
        d_values_pot = d_values_dr

    if gen_cfg.with_output and gen_cfg.verbose:
        if iv:
            print('\nComputing LIATEs 2/2 (effects)' + extra_title)
        else:
            print('\nComputing IATEs 2/2 (effects)' + extra_title)
    if gen_cfg.d_type == 'continuous':
        dim_3 = round(no_of_treat_dr - 1)
    else:
        no_of_treat_all = gen_tv_cfg.no_of_treat_all if gen_tv_cfg.yes else no_of_treat
        dim_3 = round(no_of_treat_all * (no_of_treat_all - 1) / 2)

    y_pot, y_pot_var = effect_dic['y_pot'], effect_dic['y_pot_var']
    if effect_m_ate_dic is None:
        y_pot_m_ate_var = y_pot_m_ate = None
    else:
        y_pot_m_ate = effect_m_ate_dic['y_pot']
        y_pot_m_ate_var = effect_m_ate_dic['y_pot_var']
    n_x, no_of_out = y_pot.shape[0], y_pot.shape[2]
    iate = np.empty((n_x, no_of_out, dim_3, 2))    # iate, iate_m_ate

    if p_cfg.iate_se:
        iate_se, iate_p = np.empty_like(iate), np.empty_like(iate)
    else:
        iate_se = iate_p = None

    if gen_cfg.mp_parallel < 1.5:
        maxworkers = 1
    else:
        if gen_cfg.mp_automatic:
            maxworkers = mcf_sys.find_no_of_workers(gen_cfg.mp_parallel,
                                                    gen_cfg.sys_share,
                                                    zero_tol=zero_tol,
                                                    )
        else:
            maxworkers = gen_cfg.mp_parallel

    ray_err_txt = 'Ray not starting up in IATE estimation 2/2'
    if maxworkers > 1 and int_cfg.mp_use_old_ray:
        if (ray is None
            or ray_iate_func2_for_mp_single is None
                or ray_iate_func2_for_mp_mult is None
                ):
            raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                              'Install ray or use the new backend with '
                              'mp_use_old_ray=False.'
                              )
        if not ray.is_initialized():
            ray_is_running, maxworkers = mcf_ray.init_ray_with_fallback(
                maxworkers, gen_cfg,
                mem_object_store=int_cfg.mem_object_store_3,
                mem_object_store_2=int_cfg.mem_object_store_2,
                ray_err_txt=ray_err_txt,
                )
            if not ray_is_running:
                maxworkers = 1

    print_runtime_info(gen_cfg, int_cfg, maxworkers, txt_method='IATE 2/2')

    effect_list = None

    no_of_treat_dr_all = gen_tv_cfg.no_of_treat_all if gen_tv_cfg.yes else no_of_treat_dr
    no_of_treat_all = gen_tv_cfg.no_of_treat_all if gen_tv_cfg.yes else no_of_treat
    kw_args = {'no_of_out':no_of_out, 'd_type': gen_cfg.d_type, 'd_values': d_values_dr,
               'no_of_treat': no_of_treat_dr_all,
               }
    if maxworkers == 1:
        se = getattr(p_cfg, 'iate_se', False)
        m_ate = getattr(p_cfg, 'iate_m_ate', False)
        iterator_idx = range(n_x)
        if use_tqdm:
            iterator_idx = tqdm(iterator_idx, total=n_x, desc='IATE 2/2',
                                leave=False, dynamic_ncols=True
                                )
        for idx in iterator_idx:
            match (se, m_ate):
                case (True, True):
                    y_pot_v = mcf_vi.take(y_pot_var, idx)
                    y_pot_m = y_pot_m_ate[idx]
                    y_pot_m_v = mcf_vi.take(y_pot_m_ate_var, idx)
                case (True, False):
                    y_pot_v = mcf_vi.take(y_pot_var, idx)
                    y_pot_m = None
                    y_pot_m_v = None
                case (False, True):
                    y_pot_v = None
                    y_pot_m = y_pot_m_ate[idx]
                    y_pot_m_v = None
                case _:
                    y_pot_v = y_pot_m = y_pot_m_v = None

            ret_all_idx = iate_func2_for_mp(idx,
                                            **kw_args,
                                            pot_y_i=y_pot[idx], pot_y_var_i=y_pot_v,
                                            pot_y_m_ate_i=y_pot_m, pot_y_m_ate_var_i=y_pot_m_v,
                                            iate_se_flag=p_cfg.iate_se,
                                            iate_m_ate_flag=p_cfg.iate_m_ate,
                                            d_sub_values=d_sub_values,
                                            )
            mcf_gp.progress_clean_memory(output=output_clean, current_idx=idx+1, total=n_x)
            iate[idx, :, :, :] = ret_all_idx[1]
            if p_cfg.iate_se:
                iate_se[idx, :, :, :] = ret_all_idx[2]
                iate_p[idx, :, :, :] = ret_all_idx[3]
            if idx == n_x - 1:
                effect_list = ret_all_idx[4]
    else:
        if int_cfg.iate_chunk_size is None:
            # This function is executed after the low_mem branch
            number_indices_chunk = np.ceil(n_x / maxworkers)
        else:
            number_indices_chunk = int_cfg.iate_chunk_size

        if number_indices_chunk > 1:
            indices_chuncks = get_chunck_of_indices(n_x, number_indices_chunk)
            no_of_chunks = len(indices_chuncks)
        else:
            indices_chuncks = None
            no_of_chunks = n_x

        if gen_cfg.with_output and gen_cfg.verbose:
            print(f'Number of chunks: {no_of_chunks}')
            print('Maximum number of observations in each chunk: '
                  f'{number_indices_chunk}'
                  )
        if int_cfg.mp_use_old_ray:
            mcf_ray.print_object_store(gen_cfg, int_cfg.mem_object_store_3)

            if p_cfg.iate_se and p_cfg.iate_m_ate:
                if number_indices_chunk == 1:
                    still_running = [
                        ray_iate_func2_for_mp_single.remote(idx,
                                                            **kw_args,
                                                            pot_y_i=y_pot[idx],
                                                            pot_y_var_i=mcf_vi.take(y_pot_var, idx),
                                                            pot_y_m_ate_i=y_pot_m_ate[idx],
                                                            pot_y_m_ate_var_i=(
                                                                mcf_vi.take(y_pot_m_ate_var, idx)),
                                                            iate_se_flag=True, iate_m_ate_flag=True,
                                                            d_sub_values=d_sub_values,
                                                            )
                        for idx in range(n_x)
                        ]
                else:
                    still_running = [
                        ray_iate_func2_for_mp_mult.remote(idx_ch,
                                                          **kw_args,
                                                          pot_y_chunk=y_pot[idx_ch],
                                                          pot_y_var_chunk=(
                                                              mcf_vi.take(y_pot_var, idx_ch)),
                                                          pot_y_m_ate_chunk=y_pot_m_ate[idx_ch],
                                                          pot_y_m_ate_var_chunk
                                                              =mcf_vi.take(y_pot_m_ate_var, idx_ch),
                                                          iate_se_flag=True, iate_m_ate_flag=True,
                                                          d_sub_values=d_sub_values,
                                                          )
                        for idx_ch in indices_chuncks
                        ]
            elif p_cfg.iate_se and not p_cfg.iate_m_ate:
                if number_indices_chunk == 1:
                    still_running = [
                        ray_iate_func2_for_mp_single.remote(idx,
                                                            **kw_args,
                                                            pot_y_i=y_pot[idx],
                                                            pot_y_var_i=mcf_vi.take(y_pot_var, idx),
                                                            pot_y_m_ate_i=None,
                                                            pot_y_m_ate_var_i=None,
                                                            iate_se_flag=True,
                                                            iate_m_ate_flag=False,
                                                            d_sub_values=d_sub_values,
                                                            )
                        for idx in range(n_x)
                        ]
                else:
                    still_running = [
                        ray_iate_func2_for_mp_mult.remote(idx_ch,
                                                          **kw_args,
                                                          pot_y_chunk=y_pot[idx_ch],
                                                          pot_y_var_chunk=(
                                                              mcf_vi.take(y_pot_var, idx_ch)),
                                                          pot_y_m_ate_chunk=None,
                                                          pot_y_m_ate_var_chunk=None,
                                                          iate_se_flag=True, iate_m_ate_flag=False,
                                                          d_sub_values=d_sub_values,
                                                          )
                        for idx_ch in indices_chuncks
                        ]
            elif not p_cfg.iate_se and p_cfg.iate_m_ate:
                if number_indices_chunk == 1:
                    still_running = [
                        ray_iate_func2_for_mp_single.remote(idx,
                                                            **kw_args,
                                                            pot_y_i=y_pot[idx], pot_y_var_i=None,
                                                            pot_y_m_ate_i=y_pot_m_ate[idx],
                                                            pot_y_m_ate_var_i=None,
                                                            iate_se_flag=False,
                                                            iate_m_ate_flag=True,
                                                            d_sub_values=d_sub_values,
                                                            )
                        for idx in range(n_x)
                        ]
                else:
                    still_running = [
                        ray_iate_func2_for_mp_mult.remote(idx_ch,
                                                          **kw_args,
                                                          pot_y_chunk=y_pot[idx_ch],
                                                          pot_y_var_chunk=None,
                                                          pot_y_m_ate_chunk=y_pot_m_ate[idx_ch],
                                                          pot_y_m_ate_var_chunk=None,
                                                          iate_se_flag=False, iate_m_ate_flag=True,
                                                          d_sub_values=d_sub_values,
                                                          )
                        for idx_ch in indices_chuncks
                        ]
            else:
                if number_indices_chunk == 1:
                    still_running = [
                        ray_iate_func2_for_mp_single.remote(idx,
                                                            **kw_args,
                                                            pot_y_i=y_pot[idx], pot_y_var_i=None,
                                                            pot_y_m_ate_i=None,
                                                            pot_y_m_ate_var_i=None,
                                                            iate_se_flag=False,
                                                            iate_m_ate_flag=False,
                                                            d_sub_values=d_sub_values,
                                                            )
                        for idx in range(n_x)
                        ]
                else:
                    still_running = [
                        ray_iate_func2_for_mp_mult.remote(idx_ch,
                                                          **kw_args,
                                                          pot_y_chunk=y_pot[idx_ch],
                                                          pot_y_var_chunk=None,
                                                          pot_y_m_ate_chunk=None,
                                                          pot_y_m_ate_var_chunk=None,
                                                          iate_se_flag=False, iate_m_ate_flag=False,
                                                          d_sub_values=d_sub_values,
                                                          )
                        for idx_ch in indices_chuncks
                        ]
            if number_indices_chunk == 1:
                jdx = 0
                pbar = (tqdm(total=n_x, desc='IATE 2/2', leave=False, dynamic_ncols=True)
                        if use_tqdm else None
                        )
                try:
                    while len(still_running) > 0:
                        finished, still_running = ray.wait(still_running, num_returns=1)
                        finished_res = ray.get(finished)
                        # IATE 2/2, old-Ray, number_indices_chunk == 1
                        for ret_all_i2 in finished_res:
                            iix = ret_all_i2[0]
                            iate[iix, :, :, :] = ret_all_i2[1]
                            if p_cfg.iate_se:
                                iate_se[iix, :, :, :] = ret_all_i2[2]
                                iate_p[iix, :, :, :] = ret_all_i2[3]
                            if jdx == n_x - 1:
                                effect_list = ret_all_i2[4]
                            jdx += 1
                            if pbar is not None:
                                pbar.update(1)
                            mcf_gp.progress_clean_memory(output=output_clean, current_idx=jdx,
                                                         total=n_x,
                                                         )
                finally:
                    if pbar is not None:
                        pbar.close()
            else:
                chunk_jdx = 0
                obs_jdx = 0
                pbar = (tqdm(total=len(indices_chuncks), desc='IATE 2/2', leave=False,
                             dynamic_ncols=True
                             )
                        if use_tqdm else None
                        )
                try:
                    while len(still_running) > 0:
                        finished, still_running = ray.wait(still_running, num_returns=1)
                        finished_res = ray.get(finished)
                        for ret_all_i2_all in finished_res:
                            for ret_all_i2 in ret_all_i2_all:
                                iix = ret_all_i2[0]
                                iate[iix, :, :, :] = ret_all_i2[1]
                                if p_cfg.iate_se:
                                    iate_se[iix, :, :, :] = ret_all_i2[2]
                                    iate_p[iix, :, :, :] = ret_all_i2[3]
                                if obs_jdx == n_x - 1:
                                    effect_list = ret_all_i2[4]
                                obs_jdx += 1

                            chunk_jdx += 1
                            if pbar is not None:
                                pbar.update(1)

                            mcf_gp.progress_clean_memory(output=output_clean,
                                                         current_idx=chunk_jdx,
                                                         total=len(indices_chuncks))
                finally:
                    if pbar is not None:
                        pbar.close()

            *_, finished_res, finished = mcf_ray.ray_del_refs(f1=finished_res, f2=finished,
                                                              mp_ray_del=int_cfg.mp_ray_del,
                                                              )
        else:
            with forest_executor_context(int_cfg=int_cfg, maxworkers=maxworkers,
                                         ray_err_txt=ray_err_txt,
                                         fail_txt='Failed to make executor in IATE estimation 2/2.',
                                         ) as (executor, maxworkers):
                iate_se_flag = p_cfg.iate_se is True
                iate_m_ate_flag = p_cfg.iate_m_ate is True

                if number_indices_chunk == 1:
                    tasks = [TaskSpec(func=iate_func2_single_backend,
                                      kwargs={'idx': idx,
                                              'kw_args': kw_args,
                                              'pot_y_i': y_pot[idx],
                                              'pot_y_var_i': (mcf_vi.take(y_pot_var, idx)
                                                             if iate_se_flag else None),
                                              'pot_y_m_ate_i': (y_pot_m_ate[idx] if iate_m_ate_flag
                                                                else None),
                                              'pot_y_m_ate_var_i': (
                                                  mcf_vi.take(y_pot_m_ate_var, idx)
                                                  if iate_se_flag and iate_m_ate_flag else None),
                                              'iate_se_flag': iate_se_flag,
                                              'iate_m_ate_flag': iate_m_ate_flag,
                                              'd_sub_values': d_sub_values,
                                              },
                                      name=f'iate_func2_single_{idx}',
                                      )
                             for idx in range(n_x)
                             ]
                    chunk_jdx = 0
                    pbar = (tqdm(total=n_x, desc='IATE 2/2', leave=False, dynamic_ncols=True)
                            if use_tqdm else None
                            )
                    try:
                        for ret_all_i2 in map_task_batches(executor=executor, tasks=tasks,
                                                           int_cfg=int_cfg, maxworkers=maxworkers,
                                                           min_worker_waves = (
                                                               4 if int_cfg.mp_backend == 'joblib'
                                                               else 1
                                                               ),
                                                           ):
                            iix = ret_all_i2[0]
                            iate[iix, :, :, :] = ret_all_i2[1]

                            if p_cfg.iate_se:
                                iate_se[iix, :, :, :] = ret_all_i2[2]
                                iate_p[iix, :, :, :] = ret_all_i2[3]

                            if chunk_jdx == n_x - 1:
                                effect_list = ret_all_i2[4]
                            chunk_jdx += 1
                            if pbar is not None:
                                pbar.update(1)
                            mcf_gp.progress_clean_memory(output=output_clean, current_idx=chunk_jdx,
                                                         total=n_x,
                                                         )
                    finally:
                        if pbar is not None:
                            pbar.close()
                else:
                    tasks = [TaskSpec(func=iate_func2_mult_backend,
                                      kwargs={'idx_chunk': idx_ch,
                                              'kw_args': kw_args,
                                              'pot_y_chunk': y_pot[idx_ch],
                                              'pot_y_var_chunk': (
                                                  mcf_vi.take(y_pot_var, idx_ch)
                                                  if iate_se_flag else None),
                                              'pot_y_m_ate_chunk': (y_pot_m_ate[idx_ch]
                                                                    if iate_m_ate_flag else None),
                                              'pot_y_m_ate_var_chunk': (
                                                  mcf_vi.take(y_pot_m_ate_var, idx_ch)
                                                                        if iate_se_flag
                                                                        and iate_m_ate_flag
                                                                        else None),
                                              'iate_se_flag': iate_se_flag,
                                              'iate_m_ate_flag': iate_m_ate_flag,
                                              'd_sub_values': d_sub_values,
                                              },
                                      name=f'iate_func2_mult_{jdx}',
                                      )
                             for jdx, idx_ch in enumerate(indices_chuncks)
                             ]
                    chunk_jdx = 0
                    obs_jdx = 0
                    pbar = (tqdm(total=len(indices_chuncks), desc='IATE 2/2', leave=False,
                                 dynamic_ncols=True
                                 )
                            if use_tqdm else None
                            )
                    try:
                        for ret_all_i2_all in map_task_batches(executor=executor, tasks=tasks,
                                                               int_cfg=int_cfg,
                                                               maxworkers=maxworkers,
                                                               min_worker_waves = (
                                                                   4 if int_cfg.mp_backend ==
                                                                   'joblib' else 1
                                                                   ),
                                                               ):
                            for ret_all_i2 in ret_all_i2_all:
                                iix = ret_all_i2[0]
                                iate[iix, :, :, :] = ret_all_i2[1]

                                if p_cfg.iate_se:
                                    iate_se[iix, :, :, :] = ret_all_i2[2]
                                    iate_p[iix, :, :, :] = ret_all_i2[3]

                                if obs_jdx == n_x - 1:
                                    effect_list = ret_all_i2[4]

                                obs_jdx += 1

                            chunk_jdx += 1
                            if pbar is not None:
                                pbar.update(1)

                            mcf_gp.progress_clean_memory(output=output_clean, current_idx=chunk_jdx,
                                                         total=len(indices_chuncks),
                                                         )
                    finally:
                        if pbar is not None:
                            pbar.close()
    if gen_cfg.with_output:
        report_tables = [] if report is not None else None
        display_pairs = effect_list
        if gen_tv_cfg.yes:
            labels = mcf_ps.treatment_label_map(mcf_)
            display_pairs = [[labels[str(left)], labels[str(right)]] for left, right in effect_list]
        txt_iate_long, txt_iate = mcf_ps.print_iate(iate, iate_se,
                                                  iate_p=iate_p, effect_list=display_pairs,
                                                  gen_cfg=gen_cfg, p_cfg=p_cfg,
                                                  var_cfg=var_cfg, extra_title=extra_title,
                                                  gen_tv_cfg_yes=gen_tv_cfg.yes,
                                                  zero_tol=zero_tol,
                                                  report_tables=report_tables,
                                                  )
        if report is not None:
            report['iate_tables'] = report_tables
        mcf_ps.print_mcf(gen_cfg, txt_iate_long, summary=True)

        if p_cfg.iate_m_ate:
            mcf_ps.print_mcf(gen_cfg, effect_dic['txt_weights'], summary=False)
    else:
        txt_iate = ''

    # Add results to data file
    y_pot_np = np.empty((n_x, no_of_out * no_of_treat_pot))
    if p_cfg.iate_se:
        y_pot_se_np = np.empty_like(y_pot_np)
    if gen_cfg.d_type == 'continuous':
        dim = round(no_of_out * (no_of_treat_dr - 1))
    else:
        dim = round(no_of_out * no_of_treat_all * (no_of_treat_all - 1) / 2)
    iate_np = np.empty((n_x, dim))
    if p_cfg.iate_m_ate:
        iate_mate_np = np.empty_like(iate_np)
    if p_cfg.iate_se:
        iate_se_np = np.empty_like(iate_np)
        if p_cfg.iate_m_ate:
            iate_mate_se_np = np.empty_like(iate_np)

    jdx = j2dx = jdx_unlc = 0
    name_pot, name_eff, name_eff0 = [], [], []
    y_pot_unlc_np = None
    if lc_cfg.uncenter_po and isinstance(y_pred_x_df, (pd.Series, pd.DataFrame)):
        name_pot_unlc, y_pot_unlc_np = [], np.empty((n_x, no_of_treat_pot))

        if isinstance(var_cfg.y_tree_name, list):
            y_tree_name = var_cfg.y_tree_name[0]
        else:
            y_tree_name = var_cfg.y_tree_name
        y_pred_x_np = mcf_gp.to_numpy_big_data(y_pred_x_df, int_cfg.obs_bigdata,
                                               preserve_outcome_levels=True)
    else:
        name_pot_unlc = y_tree_name = name_y_pot_unlc = y_pred_x_np = None

    reference_codes = np.asarray(effect_list)[:, 1]
    if gen_tv_cfg.yes:
        relative_to_first = reference_codes == d_values_pot[0]
    else:
        relative_to_first = np.isclose(reference_codes, d_values_dr[0],
                                       atol=zero_tol, rtol=zero_tol)

    for o_idx, o_name in enumerate(var_cfg.y_name):
        for t_idx, t_name in enumerate(d_values_pot):
            name_pot += [o_name + str(t_name)]
            y_pot_np[:, jdx] = y_pot[:, t_idx, o_idx]

            if o_name == y_tree_name and lc_cfg.uncenter_po:
                name_pot_unlc += [o_name + str(t_name) + '_un_lc']
                y_pot_unlc_np[:, jdx_unlc] = y_pot_np[:, jdx] + y_pred_x_np[:, o_idx]

                jdx_unlc += 1
            if p_cfg.iate_se:
                y_pot_se_np[:, jdx] = np.sqrt(mcf_vi.take(y_pot_var, (slice(None), t_idx, o_idx)))
            jdx += 1
        for t2_idx, t2_name in enumerate(effect_list):
            name_eff += [o_name + str(t2_name[0]) + 'vs' + str(t2_name[1])]
            if relative_to_first[t2_idx]:
                # Usually, control
                name_eff0 += [o_name + str(t2_name[0]) + 'vs' + str(t2_name[1])]
            iate_np[:, j2dx] = iate[:, o_idx, t2_idx, 0]
            if p_cfg.iate_m_ate:
                iate_mate_np[:, j2dx] = iate[:, o_idx, t2_idx, 1]

            if p_cfg.iate_se:
                iate_se_np[:, j2dx] = iate_se[:, o_idx, t2_idx, 0]
                if p_cfg.iate_m_ate:
                    iate_mate_se_np[:, j2dx] = iate_se[:, o_idx, t2_idx, 1]
            j2dx += 1
    name_y_pot = [s + '_pot' for s in name_pot]
    uncenter = lc_cfg.uncenter_po and isinstance(y_pred_x_df, (pd.Series, pd.DataFrame,))
    if uncenter:
        name_y_pot_unlc = [s + '_pot' for s in name_pot_unlc]
    txt = '_liate' if iv else '_iate'
    name_iate = [s + txt for s in name_eff]
    name_iate0 = [s + txt for s in name_eff0]
    name_y_pot_se = name_iate_se = None
    name_iate_mate = name_iate_mate0 = name_iate_mate_se = None
    name_iate_se0 = name_iate_mate_se0 = None
    if p_cfg.iate_m_ate:
        txt = '_liatemlate' if iv else '_iatemate'
        name_iate_mate = [s + txt for s in name_eff]
        name_iate_mate0 = [s + txt for s in name_eff0]

    if p_cfg.iate_se:
        name_y_pot_se = [s + '_pot_se' for s in name_pot]
        txt = '_liate_se' if iv else '_iate_se'
        name_iate_se = [s + txt for s in name_eff]
        name_iate_se0 = [s + txt for s in name_eff0]
        if p_cfg.iate_m_ate:
            txt = '_liatemlate_se' if iv else '_iatemate_se'
            name_iate_mate_se = [s + txt for s in name_eff]
            name_iate_mate_se0 = [s + txt for s in name_eff0]
    if gen_cfg.with_output or gen_cfg.return_iate_sp:
        y_pot_df = pd.DataFrame(data=y_pot_np, columns=name_y_pot)
        iate_df = pd.DataFrame(data=iate_np, columns=name_iate)
        if p_cfg.iate_m_ate:
            iate_mate_df = pd.DataFrame(data=iate_mate_np, columns=name_iate_mate)
        else:
            iate_mate_df = None
        if p_cfg.iate_se:
            y_pot_se_df = pd.DataFrame(data=y_pot_se_np, columns=name_y_pot_se)
            iate_se_df = pd.DataFrame(data=iate_se_np, columns=name_iate_se)
            if p_cfg.iate_m_ate:
                iate_mate_se_df = pd.DataFrame(data=iate_mate_se_np, columns=name_iate_mate_se)
            else:
                iate_mate_se_df = None
        else:
            y_pot_se_df = iate_se_df = iate_mate_se_df = None

        se = bool(getattr(p_cfg, 'iate_se'))
        m_ate = bool(getattr(p_cfg, 'iate_m_ate'))
        match (se, m_ate):
            case (True, True):
                df_list = [y_pot_df, y_pot_se_df, iate_df, iate_se_df, iate_mate_df, iate_mate_se_df
                           ]
            case (True, False):
                df_list = [y_pot_df, y_pot_se_df, iate_df, iate_se_df]
            case (False, True):
                df_list = [y_pot_df, iate_df, iate_mate_df]
            case _:
                df_list = [y_pot_df, iate_df]

        if uncenter:
            pot_y_unlc_df = pd.DataFrame(data=y_pot_unlc_np, columns=name_y_pot_unlc)
            df_list.append(pot_y_unlc_df)

        results_df = pd.concat(df_list, axis=1)
        if gen_cfg.with_output:
            mcf_ps.print_mcf(gen_cfg, '\nIndividualized ATE ' + extra_title, summary=False)
            mcf_ps.print_descriptive_df(gen_cfg, results_df, varnames='all', summary=False)

    names_pot_iate = {'names_y_pot': name_y_pot, 'names_y_pot_se': name_y_pot_se,
                      'names_iate': name_iate, 'names_iate_se': name_iate_se,
                      'names_iate_mate': name_iate_mate, 'names_iate_mate_se': name_iate_mate_se,
                      }
    names_pot_iate0 = {'names_y_pot': name_y_pot, 'names_y_pot_se': name_y_pot_se,
                       'names_iate': name_iate0, 'names_iate_se': name_iate_se0,
                       'names_iate_mate': name_iate_mate0, 'names_iate_mate_se': name_iate_mate_se0,
                       }
    if uncenter:
        names_pot_iate['names_y_pot_uncenter'] = name_y_pot_unlc
        names_pot_iate0['names_y_pot_uncenter'] = name_y_pot_unlc

    if not gen_cfg.return_iate_sp:
        results_df = None

    return iate, iate_se, (names_pot_iate, names_pot_iate0), results_df, txt_iate


def iate_func2_single_backend(*, idx: int,
                              kw_args: dict[str, Any],
                              pot_y_i: Any,
                              pot_y_var_i: mcf_vi.Variance,
                              pot_y_m_ate_i: Any,
                              pot_y_m_ate_var_i: mcf_vi.Variance,
                              iate_se_flag: bool,
                              iate_m_ate_flag: bool,
                              d_sub_values: Any,
                              ) -> Any:
    """Backend-agnostic wrapper for one-observation IATE post-processing."""
    return iate_func2_for_mp_single(idx,
                                    **kw_args,
                                    pot_y_i=pot_y_i, pot_y_var_i=pot_y_var_i,
                                    pot_y_m_ate_i=pot_y_m_ate_i,
                                    pot_y_m_ate_var_i=pot_y_m_ate_var_i,
                                    iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                                    d_sub_values=d_sub_values,
                                    )


def iate_func2_mult_backend(*,
                            idx_chunk: Any,
                            kw_args: dict[str, Any],
                            pot_y_chunk: Any,
                            pot_y_var_chunk: mcf_vi.Variance,
                            pot_y_m_ate_chunk: Any,
                            pot_y_m_ate_var_chunk: mcf_vi.Variance,
                            iate_se_flag: bool,
                            iate_m_ate_flag: bool,
                            d_sub_values: Any,
                            ) -> Any:
    """Backend-agnostic wrapper for chunked IATE post-processing."""
    return iate_func2_for_mp_mult(idx_chunk,
                                  **kw_args,
                                  pot_y_chunk=pot_y_chunk, pot_y_var_chunk=pot_y_var_chunk,
                                  pot_y_m_ate_chunk=pot_y_m_ate_chunk,
                                  pot_y_m_ate_var_chunk=pot_y_m_ate_var_chunk,
                                  iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                                  d_sub_values=d_sub_values,
                                  )


def diagnostic_weights(indices: NDArray[np.integer],
                       weights: NDArray[Any], *,
                       clusters: NDArray[Any] | None = None,
                       zero_tol: float = 1e-10,
                       sum_tol: float = 1e-8,
                       ) -> NDArray[np.float64]:
    """Retain stored donor or cluster coefficients in the order of the full row."""
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if np.any(indices[1:] <= indices[:-1]):
        order = np.argsort(indices, kind='stable')
        indices = indices[order]
        # Match the dense assignment, which keeps the last value for a repeated donor.
        keep = np.r_[indices[:-1] != indices[1:], True]
        indices, weights = indices[keep], weights[order[keep]]
    if clusters is not None:
        use = np.abs(weights) > zero_tol
        _, codes = np.unique(clusters[indices[use]], return_inverse=True)
        weights = np.bincount(codes.ravel(), weights=weights[use]).astype(np.float64, copy=False)
        total = weights.sum()
        if not -sum_tol < total < sum_tol:
            weights = weights / total
    return weights


def iate_func1_for_mp(idx: int,
                      weights_i: list[Any], *,
                      cl_dat: 'ArrayLike | mcf_vi.ClusterIndex',
                      no_of_cluster: int | None,
                      w_dat: ArrayLike,
                      w_ate: ArrayLike,
                      y_dat: NDArray[Any],
                      no_of_out: int,
                      n_y: int,
                      ct_cfg: 'CtGrid', int_cfg: 'IntCfg', gen_cfg: 'GenCfg', p_cfg: 'PCfg',
                      ba_data: Any,
                      p_ba_cfg: 'PBaCfg',
                      gen_tv_data: GenTvData | None,
                      gen_tv_cfg: 'GenTvCfg',
                      iate_se_flag: bool,
                      se_boot_iate: int,
                      iate_m_ate_flag: bool,
                      iv: bool = False,
                      ) -> tuple[int, NDArray[Any], mcf_vi.Variance, NDArray[Any] | None, 
                          mcf_vi.Variance, tuple[NDArray[Any] | str, ...], NDArray[Any]]:
    """
    Compute function to be looped over observations for Multiprocessing.

    Parameters
    ----------
    idx : Int. Counter. Element of prediction data.
    weights_i : List of index/weight pairs or sparse rows exposing col and data.
    cl_dat : Numpy vector. Cluster variable.
    no_of_cluster : Int. Number of clusters.
    w_dat : Numpy vector. Sampling weights.
    w_ate : Numpy array. Weights for ATE.
    y_dat : Numpy array. Outcome variable.
    no_of_out : Int. Number of outcomes.
    n_y : Int. Length of outcome data.
    ct_cfg, int_cfg, gen_cfg, p_cfg : Dict, DC. Parameters.
    iate_se_flag : Boolean. Compute standard errors.
    se_boot_iate : Boolean. Compute bootstrap standard errors.
    iate_m_ate_flag : Boolean. Compute difference to average potential outcome.
    ...

    Returns
    -------
    idx: Int. Counter.
    pot_y_i: Numpy array.
    pot_y_var_i: Numpy array.
    pot_y_m_ate_i: Numpy array.
    pot_y_m_ate_var_i: Numpy array.
    l1_to_9: Tuple of lists.
    """
    def get_weights_idx(weights_i: list[Any],
                         t_idx: int,
                         weight_as_sparse: bool,
                         ) -> tuple[NDArray[Any], NDArray[np.integer]]:
        """Extract weights and their position in training data."""
        if weight_as_sparse:
            w_index = weights_i[t_idx].col    # scr with indices
            w_i = weights_i[t_idx].data
        else:
            w_index = weights_i[t_idx][0]    # Indices of non-zero weights
            w_i = weights_i[t_idx][1].copy()
        return w_i, w_index

    def adjust_for_weighting(w_i: NDArray[Any],
                              w_dat: NDArray[Any],
                              w_index: NDArray[np.integer],
                              weight_as_sparse: bool,
                              ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Adjust for sample weights."""
        w_t = w_dat[w_index].ravel()
        if weight_as_sparse:
            w_i = w_i * w_t
        else:
            w_i *= w_t
        return w_i, w_t

    def normalise_w(w_i: NDArray[Any], eps: float) -> NDArray[Any]:
        """Normalize weights."""
        w_i_sum = np.sum(w_i)
        if abs(w_i_sum) > zero_tol and not (1 - eps) < w_i_sum < (1 + eps):
            w_i = w_i / w_i_sum
        return w_i

    # Define or extract some constants and flags
    sum_tol = int_cfg.sum_tol
    zero_tol = int_cfg.zero_tol
    weighted = gen_cfg.weighted
    weight_as_sparse = int_cfg.weight_as_sparse
    keep_w0 = int_cfg.keep_w0
    max_weight_share = p_cfg.max_weight_share
    gen_tv = gen_tv_cfg.yes
    p_ba = p_ba_cfg.yes
    ba_residuals = getattr(ba_data, 'residuals', None)

    weight_var = mcf_est.weight_var   # This is shortcut name for a function

    cluster_std = p_cfg.cluster_std if iate_se_flag else False
    cluster_contrasts = cluster_std and gen_cfg.d_type == 'discrete' and no_of_cluster < n_y
    if cluster_contrasts:
        clusters = mcf_vi.cluster_index(cl_dat)
        cl_dat = clusters.codes
        cluster_weights, cluster_uncapped = [], []

    def weight_var_iate(w_i: NDArray[Any],
                        w_index: NDArray[np.integer],
                        y_col: NDArray[Any],
                        cl_i: NDArray[Any] | None,
                        residual_dat: NDArray[Any] | None, *,
                        y_local: NDArray[Any] | None = None,
                        ) -> tuple[NDArray[Any] | np.floating | float,
                                   NDArray[Any] | np.floating | float | None, NDArray[Any]]:
        """Keep the full variance sample and return weights in caller order."""
        expand = keep_w0 and iate_se_flag
        if expand:
            w_use = np.zeros(n_y, dtype=w_i.dtype)
            w_use[w_index] = w_i
            y_use = y_col
            cl_use = cl_dat if cluster_std else None
            if residual_dat is None:
                r_use = None
            else:
                r_use = np.zeros(n_y, dtype=residual_dat.dtype)
                r_use[w_index] = residual_dat.reshape(-1)
                if cluster_std and cl_use is not None and se_boot_iate < 1:
                    r_use = r_use.reshape(-1, 1)
        else:
            w_use = w_i
            y_use = y_col[w_index] if y_local is None else y_local
            cl_use = cl_i
            r_use = residual_dat

        est, variance, w_ret = weight_var(
            w_use, y_use, cl_use, p_cfg,
            residual_dat=r_use, se_yes=iate_se_flag, bootstrap=se_boot_iate,
            auxiliary_residuals=ba_residuals is not None,
            keep_point_weights=p_ba,
            keep_all=keep_w0, normalize=not iv, zero_tol=zero_tol, sum_tol=sum_tol,
            seed=123345, min_obs=5,
            )
        if expand and not (cluster_std and cl_use is not None and se_boot_iate < 1):
            w_ret = w_ret[w_index]

        return est, variance, w_ret

    bound_norm_weights_not_one = mcf_gp.bound_norm_weights_not_one
    bound_norm_weights = mcf_gp.bound_norm_weights

    if gen_tv:
        d_tv_train = gen_tv_data.d_train
        x_tv_train = gen_tv_data.x_tv_train
        x_tv_pred = None if x_tv_train is None else gen_tv_data.x_tv_pred[idx, :].reshape(1, -1)

    if gen_cfg.d_type == 'continuous':
        continuous, d_values_dr = True, ct_cfg.d_values_dr_np
        no_of_treat = ct_cfg.grid_w
        i_w01, i_w10 = ct_cfg.w_to_dr_int_w01, ct_cfg.w_to_dr_int_w10
        index_full = ct_cfg.w_to_dr_index_full
        no_of_treat_dr = len(d_values_dr)
    else:
        continuous, d_values_dr = False, gen_cfg.d_values
        no_of_treat = no_of_treat_dr = gen_cfg.no_of_treat
        i_w01 = i_w10 = index_full = None
    pot_y_i = np.empty((no_of_treat_dr, no_of_out))

    if gen_tv:
        treat_main = gen_tv_cfg.no_of_treat_per_main
        pot_y_i = np.repeat(pot_y_i, repeats=treat_main, axis=0)

    pot_y_m_ate_i = np.empty_like(pot_y_i) if iate_m_ate_flag else None

    if iate_se_flag:
        pot_y_var_i = np.empty_like(pot_y_i)
        pot_y_m_ate_var_i = np.empty_like(pot_y_i) if iate_m_ate_flag else None
    else:
        pot_y_var_i = pot_y_m_ate_var_i = None

    tmp_diff = np.zeros(n_y) if iate_m_ate_flag and not continuous else None

    if p_ba and not continuous:
        ba_target = mcf_ba.target_ba_data(ba_data, rows=slice(idx, idx + 1))
    share_i = np.zeros(pot_y_i.shape[0])
    rows_for_report = []
    # From here onwards, distinguish between main and subtreated
    no_of_m_treat = no_of_treat
    if gen_tv:
        no_treat_per_main = gen_tv_cfg.no_of_treat_per_main
    else:
        no_treat_per_main = [1] * no_of_m_treat   # No treatment versions

    t_idx = 0    # All treatments
    pot_y_var_i = mcf_vi.wrap(pot_y_var_i, gen_tv, adjacent=continuous)
    pot_y_m_ate_var_i = mcf_vi.wrap(pot_y_m_ate_var_i, gen_tv, adjacent=continuous)
    previous_level = previous_uncapped = previous_reference = None
    if continuous and iate_se_flag:
        dose_se = {'bootstrap': se_boot_iate, 'keep_all': int_cfg.keep_w0,
                   'zero_tol': zero_tol, 'sum_tol': sum_tol}
    for t_m_idx in range(no_of_m_treat):
        tv_start = t_idx
        tv_weights, tv_unc, tv_residuals = [], [], []

        extra_weight_p1 = continuous and t_m_idx < no_of_m_treat-1
        w_i_t, w_index = get_weights_idx(weights_i, t_m_idx, weight_as_sparse)

        if extra_weight_p1:  # Only continuous case
            w_index_p1 = (weights_i[t_m_idx+1].col if weight_as_sparse
                          else weights_i[t_m_idx+1][0]
                          )
            w_index_both = np.unique(np.concatenate((w_index, w_index_p1)))
            w_i = np.zeros(n_y)
            w_i[w_index] = w_i_t
            w_i_p1 = np.zeros_like(w_i)
            if weight_as_sparse:
                w_i_p1[w_index_p1] = weights_i[t_m_idx+1].data
            else:
                w_i_p1[w_index_p1] = weights_i[t_m_idx+1][1].copy()
            w_i = w_i[w_index_both]
            w_i_p1 = w_i_p1[w_index_both]
        else:
            w_index_both = w_index
            w_i = w_i_t

        if weighted:
            weight_index = w_index_both if extra_weight_p1 else w_index
            w_t = w_dat[weight_index].ravel()
            w_i = w_i * w_t

            if extra_weight_p1:
                # Each knot represents a conditional mean with unit donor mass.
                w_i = normalise_dose_weights(w_i)
                w_i_p1 = normalise_dose_weights(w_i_p1 * w_t)

        if continuous:
            # Each final dose has one set of weights shared by every outcome.
            following = w_i_p1 if extra_weight_p1 else None
            clusters = cl_dat[w_index_both] if cluster_std else None
            for i, (w01, w10) in enumerate(zip(i_w01, i_w10)):
                dose = index_full[t_m_idx, i]
                uncapped = interpolate_dose_weights(w_i, following, w10, w01)
                level = uncapped
                if max_weight_share < 1:
                    level, _, share = bound_norm_weights(
                        uncapped, max_weight_share=max_weight_share,
                        zero_tol=zero_tol, sum_tol=sum_tol)
                    if i == 0:
                        share_i[t_m_idx] = share

                if gen_cfg.with_output:
                    rows_for_report.append(diagnostic_weights(
                        w_index_both, level, clusters=cl_dat if cluster_std else None,
                        zero_tol=zero_tol, sum_tol=sum_tol))
                if iate_se_flag or iate_m_ate_flag:
                    level_row = np.zeros(n_y)
                    level_row[w_index_both] = level
                if iate_m_ate_flag:
                    if max_weight_share >= 1:
                        individual = level_row
                    else:
                        individual = np.zeros(n_y)
                        individual[w_index_both] = uncapped
                    reference = None
                    if w_ate is not None:
                        next_ate = w_ate[t_m_idx + 1] if extra_weight_p1 else None
                        reference = interpolate_dose_weights(w_ate[t_m_idx], next_ate, w10, w01)
                    difference = individual if reference is None else individual - reference

                for o_idx in range(no_of_out):
                    y_col = y_dat[:, o_idx]
                    point, variance, _ = weight_var_iate(level, w_index_both, y_col, clusters, None)
                    pot_y_i[dose, o_idx] = point
                    if iate_se_flag:
                        mcf_vi.assign(pot_y_var_i, (dose, o_idx), variance)
                    if iate_m_ate_flag:
                        point, variance, _ = weight_var(
                            difference, y_col, cl_dat, p_cfg,
                            normalize=reference is None and not iv,
                            w_reference=reference, unit_reference=True, bootstrap=se_boot_iate,
                            se_yes=iate_se_flag,
                            keep_all=int_cfg.keep_w0, zero_tol=zero_tol, sum_tol=sum_tol)
                        pot_y_m_ate_i[dose, o_idx] = point
                        if iate_se_flag:
                            mcf_vi.assign(pot_y_m_ate_var_i, (dose, o_idx), variance)

                if iate_se_flag:
                    if previous_level is not None:
                        pot_y_var_i.adjacent[dose - 1] = mcf_vi.dose_variance(
                            (level_row, previous_level), y_dat, cl_dat, p_cfg, **dose_se)
                        if iate_m_ate_flag:
                            rows = (individual, previous_uncapped)
                            if reference is not None:
                                rows += (reference, previous_reference)
                            pot_y_m_ate_var_i.adjacent[dose - 1] = mcf_vi.dose_variance(
                                rows, y_dat, cl_dat, p_cfg, **dose_se)
                    previous_level = level_row
                    if iate_m_ate_flag:
                        previous_uncapped, previous_reference = individual, reference
                if not extra_weight_p1:
                    break
            continue

        if not iv:
            w_i = normalise_w(w_i, sum_tol)

        # A joint version fit starts from the original positive forest weights.
        if p_ba and not gen_tv:
            w_i = mcf_ba.bias_correction_wregr(w_i,
                                               y_dat[w_index, 0],
                                               ba_target,
                                               int_dtype=np.float64, out_dtype=np.float32,
                                               pos_weights_only=p_ba_cfg.pos_weights_only,
                                               w_index=w_index,
                                               zero_tol=zero_tol,
                                               ridge=p_ba_cfg.ridge,
                                               cv_k=p_ba_cfg.cv_k,
                                               treatment_index=t_m_idx,
                                               )
        # Select prediction scores in prediction-row order, not outcome-weight order.
        scores_pred_t = None
        if gen_tv and gen_tv_data.scores_pred is not None:
            scores_main = gen_tv_data.scores_pred[t_m_idx]
            if scores_main is not None:
                scores_pred_t = scores_main[idx:idx + 1, :]

        # Expand weights
        results_container_w, results_container_r = None, None
        for t_sub_idx in range(no_treat_per_main[t_m_idx]):
            if gen_tv:
                (w_i, results_container_w, version_res_dat, results_container_r, _, _, _
                 ) = version_wregr(w_i,
                                   y_train=y_dat,
                                   d_train=d_tv_train,
                                   x_train=x_tv_train,
                                   x_pred=x_tv_pred,
                                   cfg=gen_tv_cfg,
                                   container_w=results_container_w,
                                   container_r=results_container_r,
                                   w_index=w_index,
                                   treat_idx=t_idx,
                                   maintreat_idx=t_m_idx,
                                   subtreat_idx=t_sub_idx,
                                   int_dtype=np.float64, out_dtype=np.float32,
                                   zero_tol=int_cfg.zero_tol,
                                   ridge=gen_tv_cfg.estimator == 'ridge',
                                   penalize_version=gen_tv_cfg.penalize_version[t_m_idx],
                                   return_residuals=True,
                                   standardize_x=True,
                                   mp_parallel=gen_cfg.mp_parallel,
                                   obs_bigdata=int_cfg.obs_bigdata,
                                   allow_local_version_scores=False,
                                   scores_pred=scores_pred_t,
                                   use_train_score_cache=True,
                                   ba_data=ba_target if p_ba else None, ba_cfg=p_ba_cfg,
                                   )
            else:
                version_res_dat = None
            w_i_unc = w_i.copy()

            if max_weight_share < 1:
                # Regression weights use a threshold relative to total absolute weight.
                denom_abs = np.sum(np.abs(w_i))
                if denom_abs > sum_tol:
                    max_share_now = np.max(np.abs(w_i)) / denom_abs
                    if max_share_now > max_weight_share + zero_tol:
                        if iv:
                            w_i, _, share_i[t_idx] = bound_norm_weights_not_one(
                                w_i, max_weight_share,
                                zero_tol=zero_tol, sum_tol=sum_tol,
                                )
                        else:
                            w_i, _, share_i[t_idx] = bound_norm_weights(
                                w_i,
                                max_weight_share=max_weight_share,
                                zero_tol=zero_tol, sum_tol=sum_tol,
                                negative_weights_possible=p_ba or gen_tv,
                                )
                    else:
                        share_i[t_idx] = 0.0
                else:
                    share_i[t_idx] = 0.0

            cl_i = cl_dat[w_index] if cluster_std else None
            if cluster_std and gen_cfg.with_output:
                rows_for_report.append(diagnostic_weights(w_index, w_i, clusters=cl_dat))

            if cluster_contrasts:
                # Donor positions differ across arms, even when their cluster IDs match.
                row_ptr = np.array([0, len(w_index)])
                cluster_weights.append(csr_matrix((w_i, w_index, row_ptr), shape=(1, n_y)))
                if iate_m_ate_flag:
                    cluster_uncapped.append(csr_matrix((w_i_unc, w_index, row_ptr), shape=(1, n_y)))

            if gen_tv and iate_se_flag:
                tv_weights.append(w_i)
                tv_unc.append(w_i_unc)
                tv_residuals.append(version_res_dat)

            for o_idx in range(no_of_out):
                y_col = y_dat[:, o_idx]
                if version_res_dat is None or version_res_dat.ndim == 1:
                    vres = version_res_dat
                else:
                    vres = version_res_dat[:, o_idx]
                ba_residual = (None if ba_residuals is None
                               else ba_residuals[:, o_idx])
                if ba_residual is not None:
                    vres = ba_residual[w_index]
                ret = weight_var_iate(w_i, w_index, y_col, cl_i, vres)
                pot_y_i[t_idx, o_idx] = ret[0]
                if iate_se_flag:
                    mcf_vi.assign(pot_y_var_i, (t_idx, o_idx), ret[1])
                if cluster_std:
                    if o_idx == 0 and iate_m_ate_flag:
                        tmp_diff.fill(0.0)
                        tmp_diff[w_index] = w_i_unc
                        w_diff = tmp_diff if w_ate is None else tmp_diff - w_ate[t_idx, :]
                    if iate_m_ate_flag:
                        w_ref = (None if iv or w_ate is None else
                                 w_ate[t_idx, :])
                        ret = weight_var(
                            w_diff, y_col, cl_dat, p_cfg,
                            residual_dat=ba_residual, normalize=w_ate is None and not iv,
                            auxiliary_residuals=ba_residual is not None,
                            keep_point_weights=p_ba,
                            w_reference=w_ref, unit_reference=True,
                            bootstrap=se_boot_iate,
                            se_yes=iate_se_flag, keep_all=keep_w0,
                            zero_tol=zero_tol, sum_tol=sum_tol,
                            seed=123345, min_obs=5,
                            )
                else:
                    if o_idx == 0:
                        if gen_cfg.with_output:
                            rows_for_report.append(diagnostic_weights(w_index, ret[2]))
                        if iate_m_ate_flag:
                            # build normalized uncentered weights directly
                            # into scratch
                            tmp_diff.fill(0.0)
                            tmp_diff[w_index] = w_i_unc
                            s_unc = tmp_diff[w_index].sum()
                            # IV weights retain their first-stage scale in deviations.
                            if not iv and not (1 - sum_tol) < s_unc < (1 + sum_tol):
                                tmp_diff[w_index] /= s_unc

                            w_diff = tmp_diff if w_ate is None else tmp_diff - w_ate[t_idx, :]
                    if iate_m_ate_flag:
                        w_ref = (None if iv or w_ate is None else
                                 w_ate[t_idx, :])
                        ret = weight_var(
                            w_diff, y_col, None, p_cfg,
                            residual_dat=ba_residual, normalize=w_ate is None and not iv,
                            auxiliary_residuals=ba_residual is not None,
                            keep_point_weights=p_ba,
                            w_reference=w_ref, unit_reference=True,
                            bootstrap=se_boot_iate, se_yes=iate_se_flag,
                            keep_all=keep_w0,
                            zero_tol=zero_tol, sum_tol=sum_tol,
                            seed=123345, min_obs=5,
                            )
                if iate_m_ate_flag:
                    pot_y_m_ate_i[t_idx, o_idx] = ret[0]
                if iate_m_ate_flag and iate_se_flag:
                    mcf_vi.assign(pot_y_m_ate_var_i, (t_idx, o_idx), ret[1])
            t_idx += 1

        if gen_tv and iate_se_flag:
            mcf_vi.update_iate(pot_y_var_i, tv_weights, tv_residuals, y_dat, w_index,
                               tv_start, p_cfg, bootstrap=se_boot_iate,
                               auxiliary_residuals=ba_residuals, keep_all=keep_w0,
                               zero_tol=zero_tol, sum_tol=sum_tol)
            if iate_m_ate_flag and w_ate is not None:
                mcf_vi.update_iate(pot_y_m_ate_var_i, tv_unc, None, y_dat, w_index,
                                   tv_start, p_cfg, reference=w_ate,
                                   auxiliary_residuals=ba_residuals,
                                   bootstrap=se_boot_iate, keep_all=keep_w0,
                                   zero_tol=zero_tol, sum_tol=sum_tol)

    if cluster_contrasts:
        inference = {'bootstrap': se_boot_iate, 'keep_all': keep_w0,
                     'zero_tol': zero_tol, 'sum_tol': sum_tol}
        pot_y_var_i = mcf_vi.cluster_variance(pot_y_var_i, vstack(cluster_weights, format='csr'),
                                              y_dat, clusters, p_cfg, normalize=not iv, **inference)
        if iate_m_ate_flag:
            pot_y_m_ate_var_i = mcf_vi.cluster_variance(
                pot_y_m_ate_var_i, vstack(cluster_uncapped, format='csr'), y_dat, clusters,
                p_cfg, reference=w_ate, normalize=not iv and w_ate is not None, **inference,
                )

    l1_to_9 = ()
    if gen_cfg.with_output:
        l1_to_9 = mcf_est.analyse_weights(
            rows_for_report, None, gen_cfg, p_cfg, gen_tv_total_treat=pot_y_i.shape[0],
            ate=False, n_total=no_of_cluster if cluster_std else n_y, zero_tol=zero_tol)
    return idx, pot_y_i, pot_y_var_i, pot_y_m_ate_i, pot_y_m_ate_var_i, l1_to_9, share_i



def assign_ret_all_i(pot_y: NDArray[Any],
                     pot_y_var: mcf_vi.Variance,
                     pot_y_m_ate: ArrayLike,
                     pot_y_m_ate_var: mcf_vi.Variance,
                     ret_all_i: IateRow,
                     ) -> None:
    """Store one prediction and its requested variances."""
    idx = ret_all_i[0]
    pot_y[idx, :, :] = ret_all_i[1]
    if pot_y_m_ate is not None:
        pot_y_m_ate[idx, :, :] = ret_all_i[3]
    if pot_y_var is not None:
        mcf_vi.assign(pot_y_var, idx, ret_all_i[2])
    if pot_y_m_ate_var is not None:
        mcf_vi.assign(pot_y_m_ate_var, idx, ret_all_i[4])

def add_weight_totals(totals: WeightTotals, values: tuple[NDArray[Any], ...]) -> WeightTotals:
    """Accumulate diagnostics as rows or completed worker batches arrive."""
    if not totals:
        return tuple(np.array(value, dtype=np.float64, copy=True) for value in values)
    for total, value in zip(totals, values, strict=True):
        total += value
    return totals


# @ray.remote
def _ray_iate_func1_for_mp_many_obs_impl(idx_list, weights_list, *,
                                         cl_dat, no_of_cluster, w_dat, w_ate, y_dat, no_of_out, n_y,
                                         ct_cfg, int_cfg, gen_cfg, p_cfg, ba_data, p_ba_cfg,
                                         gen_tv_data, gen_tv_cfg, iate_se_flag, se_boot_iate,
                                         iate_m_ate_flag,
                                         iv=False,
                                         ):
    """Compute IATE for several obs in one loop (MP)."""
    return iate_func1_for_mp_many_obs(idx_list, weights_list,
                                      cl_dat=cl_dat, no_of_cluster=no_of_cluster, w_dat=w_dat,
                                      w_ate=w_ate, y_dat=y_dat, no_of_out=no_of_out, n_y=n_y,
                                      ct_cfg=ct_cfg, int_cfg=int_cfg, gen_cfg=gen_cfg, p_cfg=p_cfg,
                                      ba_data=ba_data, p_ba_cfg=p_ba_cfg, gen_tv_data=gen_tv_data,
                                      gen_tv_cfg=gen_tv_cfg, iate_se_flag=iate_se_flag,
                                      se_boot_iate=se_boot_iate, iate_m_ate_flag=iate_m_ate_flag,
                                      iv=iv
                                      )


ray_iate_func1_for_mp_many_obs = (ray.remote(_ray_iate_func1_for_mp_many_obs_impl)
                                  if ray is not None else None
                                  )


def iate_func1_for_mp_many_obs(idx_list: NDArray[np.integer],
                               weights_list: list[Any], *,
                               cl_dat: 'ArrayLike | mcf_vi.ClusterIndex',
                               no_of_cluster: int | None,
                               w_dat: ArrayLike,
                               w_ate: ArrayLike,
                               y_dat: NDArray[Any],
                               no_of_out: int,
                               n_y: int,
                               ct_cfg: 'CtGrid',
                               int_cfg: 'IntCfg',
                               gen_cfg: 'GenCfg',
                               p_cfg: 'PCfg',
                               ba_data: 'mcf_ba.BaData | None',
                               p_ba_cfg: 'PBaCfg',
                               gen_tv_data: GenTvData | None,
                               gen_tv_cfg: 'GenTvCfg',
                               iate_se_flag: bool,
                               se_boot_iate: int,
                               iate_m_ate_flag: bool,
                               iv: bool = False,
                               ) -> tuple[list[IateRow], WeightTotals]:
    """Return the prediction rows and one diagnostic total for the worker batch."""
    ret_all = []
    totals: WeightTotals = ()
    if int_cfg.weight_as_sparse:
        iterator = len(weights_list)
    for i, idx_org in enumerate(idx_list):
        if int_cfg.weight_as_sparse:
            weights_i = [weights_list[t_idx][i, :] for t_idx in range(iterator)]
        else:
            weights_i = weights_list[i]
        ret = iate_func1_for_mp(idx_org, weights_i,
                                cl_dat=cl_dat, no_of_cluster=no_of_cluster, w_dat=w_dat,
                                w_ate=w_ate, y_dat=y_dat, no_of_out=no_of_out, n_y=n_y,
                                ct_cfg=ct_cfg, int_cfg=int_cfg, gen_cfg=gen_cfg, p_cfg=p_cfg,
                                ba_data=ba_data, p_ba_cfg=p_ba_cfg, gen_tv_data=gen_tv_data,
                                gen_tv_cfg=gen_tv_cfg, iate_se_flag=iate_se_flag,
                                se_boot_iate=se_boot_iate, iate_m_ate_flag=iate_m_ate_flag, iv=iv,
                                )
        ret_all.append(ret[:5])
        if gen_cfg.with_output:
            totals = add_weight_totals(totals, (*ret[5][:9], ret[6]))

    return ret_all, totals


# @ray.remote
def _ray_iate_func2_for_mp_single_impl(idx, *,
                                       no_of_out, pot_y_i, pot_y_var_i, pot_y_m_ate_i,
                                       pot_y_m_ate_var_i, d_type, d_values, no_of_treat,
                                       iate_se_flag, iate_m_ate_flag,
                                       d_sub_values=None,
                                       ):
    """Make function compatible with Ray."""
    return iate_func2_for_mp(idx,
                             no_of_out=no_of_out, pot_y_i=pot_y_i, pot_y_var_i=pot_y_var_i,
                             pot_y_m_ate_i=pot_y_m_ate_i, pot_y_m_ate_var_i=pot_y_m_ate_var_i,
                             d_type=d_type, d_values=d_values, no_of_treat=no_of_treat,
                             iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                             d_sub_values=d_sub_values
                             )


ray_iate_func2_for_mp_single = (ray.remote(_ray_iate_func2_for_mp_single_impl)
                                if ray is not None else None
                                )


def iate_func2_for_mp_single(idx, *,
                             no_of_out, pot_y_i, pot_y_var_i, pot_y_m_ate_i, pot_y_m_ate_var_i,
                             d_type, d_values, no_of_treat, iate_se_flag, iate_m_ate_flag,
                             d_sub_values=None,
                             ):
    """Make function compatible with Ray."""
    return iate_func2_for_mp(idx,
                             no_of_out=no_of_out, pot_y_i=pot_y_i, pot_y_var_i=pot_y_var_i,
                             pot_y_m_ate_i=pot_y_m_ate_i, pot_y_m_ate_var_i=pot_y_m_ate_var_i,
                             d_type=d_type, d_values=d_values, no_of_treat=no_of_treat,
                             iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                             d_sub_values=d_sub_values
                             )


# @ray.remote
def _ray_iate_func2_for_mp_mult_impl(idx_list: list[int] | NDArray[np.integer], *,
                        no_of_out: int,
                        pot_y_chunk: NDArray[Any],
                        pot_y_var_chunk: mcf_vi.Variance,
                        pot_y_m_ate_chunk: NDArray[Any] | None,
                        pot_y_m_ate_var_chunk: mcf_vi.Variance,
                        d_type: str,
                        d_values: list[int | float] | NDArray[Any],
                        no_of_treat: int,
                        iate_se_flag: bool,
                        iate_m_ate_flag: bool,
                        d_sub_values: list[list[int]] | None = None,
                        ) -> list[tuple[int, NDArray[Any], NDArray[Any] | None,
                                        NDArray[Any] | None, Any]]:
    """Make function compatible with Ray for multiple indices."""
    if pot_y_var_chunk is None and pot_y_m_ate_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=None, pot_y_m_ate_i=None, pot_y_m_ate_var_i=None,
                                       d_type=d_type, d_values=d_values, no_of_treat=no_of_treat,
                                       iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    elif pot_y_var_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=None, pot_y_m_ate_i=pot_y_m_ate_chunk[pos],
                                       pot_y_m_ate_var_i=None, d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag, d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    elif pot_y_m_ate_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=mcf_vi.take(pot_y_var_chunk, pos),
                                       pot_y_m_ate_i=None,
                                       pot_y_m_ate_var_i=None, d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    else:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=mcf_vi.take(pot_y_var_chunk, pos),
                                       pot_y_m_ate_i=pot_y_m_ate_chunk[pos],
                                       pot_y_m_ate_var_i=mcf_vi.take(pot_y_m_ate_var_chunk, pos),
                                       d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]

    return iate_list


ray_iate_func2_for_mp_mult = (ray.remote(_ray_iate_func2_for_mp_mult_impl) if ray is not None
                              else None
                              )


def iate_func2_for_mp_mult(idx_list: list[int] | NDArray[np.integer], *,
                        no_of_out: int,
                        pot_y_chunk: NDArray[Any],
                        pot_y_var_chunk: mcf_vi.Variance,
                        pot_y_m_ate_chunk: NDArray[Any] | None,
                        pot_y_m_ate_var_chunk: mcf_vi.Variance,
                        d_type: str,
                        d_values: list[int | float] | NDArray[Any],
                        no_of_treat: int,
                        iate_se_flag: bool,
                        iate_m_ate_flag: bool,
                        d_sub_values: list[list[int]] | None = None,
                        ) -> list[tuple[int, NDArray[Any], NDArray[Any] | None,
                                        NDArray[Any] | None, Any]]:
    """Make function compatible with Ray for multiple indices."""
    if pot_y_var_chunk is None and pot_y_m_ate_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=None, pot_y_m_ate_i=None, pot_y_m_ate_var_i=None,
                                       d_type=d_type, d_values=d_values, no_of_treat=no_of_treat,
                                       iate_se_flag=iate_se_flag, iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    elif pot_y_var_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=None, pot_y_m_ate_i=pot_y_m_ate_chunk[pos],
                                       pot_y_m_ate_var_i=None, d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag, d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    elif pot_y_m_ate_chunk is None and pot_y_m_ate_var_chunk is None:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=mcf_vi.take(pot_y_var_chunk, pos),
                                       pot_y_m_ate_i=None,
                                       pot_y_m_ate_var_i=None, d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    else:
        iate_list = [iate_func2_for_mp(idx, no_of_out=no_of_out, pot_y_i=pot_y_chunk[pos],
                                       pot_y_var_i=mcf_vi.take(pot_y_var_chunk, pos),
                                       pot_y_m_ate_i=pot_y_m_ate_chunk[pos],
                                       pot_y_m_ate_var_i=mcf_vi.take(pot_y_m_ate_var_chunk, pos),
                                       d_type=d_type, d_values=d_values,
                                       no_of_treat=no_of_treat, iate_se_flag=iate_se_flag,
                                       iate_m_ate_flag=iate_m_ate_flag,
                                       d_sub_values=d_sub_values,
                                       )
                     for pos, idx in enumerate(idx_list)
                     ]
    return iate_list



def iate_func2_for_mp(idx: int, *,
                        no_of_out: int,
                        pot_y_i: NDArray[Any],
                        pot_y_var_i: mcf_vi.Variance,
                        pot_y_m_ate_i: NDArray[Any] | None,
                        pot_y_m_ate_var_i: mcf_vi.Variance,
                        d_type: str,
                        d_values: list[int | float] | NDArray[Any],
                        no_of_treat: int,
                        iate_se_flag: bool,
                        iate_m_ate_flag: bool,
                        d_sub_values: list[list[int]] | None = None,
                        ) -> tuple[int, NDArray[Any], NDArray[Any] | None,
                                   NDArray[Any] | None, Any]:
    """
    Do computations for IATE with MP. Second chunck.

    Parameters
    ----------
    idx : Int. Counter.
    no_of_out : Int. Number of outcomes.
    pot_y_i : Numpy array.
    pot_y_var_i : Numpy array.
    pot_y_m_ate_i : Numpy array.
    pot_y_m_ate_var_i : Numpy array.
    c_dict : Dict. Parameters.

    Returns
    -------
    iate_i : Numpy array.
    iate_se_i : Numpy array.
    iate_p_i : Numpy array.
    effect_list : List.
    """
    # obs x outcome x effects x type_of_effect
    if d_type == 'continuous':
        dim = (no_of_out, no_of_treat - 1, 2)
    else:
        dim = (no_of_out, round(no_of_treat * (no_of_treat - 1) / 2), 2)
    iate_i = np.full(dim, np.nan)
    if iate_se_flag:
        iate_se_i = np.full(dim, np.nan)
        iate_p_i = np.full(dim, np.nan)
    else:
        iate_se_i = iate_p_i = None

    iterator = 2 if iate_m_ate_flag else 1
    compute_comparison_label = True

    old_filters = warnings.filters.copy()
    warnings.filterwarnings('error', category=RuntimeWarning)
    try:
        effect_list = None
        for o_i in range(no_of_out):
            for jdx in range(iterator):
                if jdx == 0:
                    pot_y_ao = pot_y_i[:, o_i]
                    pot_y_var_ao = (mcf_vi.take(pot_y_var_i, (slice(None), o_i))
                                    if iate_se_flag else None)
                else:
                    pot_y_ao = pot_y_m_ate_i[:, o_i]
                    pot_y_var_ao = (mcf_vi.take(pot_y_m_ate_var_i, (slice(None), o_i))
                                    if iate_se_flag else None)
                ret = mcf_est.effect_from_potential(pot_y_ao, pot_y_var_ao, d_values,
                                                    se_yes=iate_se_flag,
                                                    continuous=d_type == 'continuous',
                                                    return_comparison=compute_comparison_label,
                                                    d_sub_values=d_sub_values,
                                                    )
                if compute_comparison_label:
                    effect_list = ret[4]
                if iate_se_flag:
                    iate_i[o_i, :, jdx], iate_se_i[o_i, :, jdx], _, iate_p_i[o_i, :, jdx] = ret[:4]
                else:
                    iate_i[o_i, :, jdx], _, _, _ = ret[:4]
                compute_comparison_label = False
    finally:
        warnings.filters = old_filters

    return idx, iate_i, iate_se_i, iate_p_i, effect_list


def get_chunck_of_indices(n_x: int,
                          size_per_chunk: int | float | np.integer | np.floating,
                          ) -> list[NDArray[np.intp]]:
    """Create chunks of indices as list to be used for array splitting."""
    indices = np.arange(n_x)
    num_chunks = int(np.ceil(n_x / size_per_chunk))

    return np.array_split(indices, num_chunks)
