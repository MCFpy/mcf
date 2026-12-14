"""Created on Sat Jun  3 07:51:00 2023.

Contains the data related functions needed for building the forst.

@author: MLechner
-*- coding: utf-8 -*-
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, TYPE_CHECKING

from numba import njit, prange
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
try:
    import ray
except (ImportError, OSError):
    ray = None
try:
    import torch  # type: ignore[import]
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]

from mcf import mcf_cuda as mcf_c
from mcf import mcf_data
from mcf.mcf_estimation_generic import NumericOutcomeClassifier
from mcf import mcf_general as mcf_gp
from mcf import mcf_general_sys as mcf_gp_sys
from mcf import mcf_print_stats as mcf_ps
from mcf import mcfoptp_parallel_backend_ray_classical as mcf_ray
from mcf.mcfoptp_parallel_backend_forest_executor import (forest_executor_with_shared,
                                                          map_task_batches,
                                                          )
from mcf.mcfoptp_parallel_backends_base import TaskSpec, print_runtime_info

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init_train import CfCfg


def prepare_data_for_forest(mcf_: 'ModifiedCausalForest',
                            data_df: pd.DataFrame,
                            no_y_nn: bool = False, *,
                            panel_sampling: bool = False,
                            ) -> tuple[list[str], NDArray[np.int8], list[list[Any]], CfCfg,
                                       float | np.floating, NDArray[Any], int, NDArray[np.intp],
                                       NDArray[np.intp], NDArray[np.intp],
                                       NDArray[np.intp] | list[int], int, int | None,
                                       tuple[NDArray[np.signedinteger] | None, int], int | None]:
    """Prepare data for Forest and variable importance estimation.

    Parameters
    ----------
    data_df : DataFrame. Data.
    no_y_nn : Bool. Default is False.
    panel_sampling : Bool. Prepare cluster codes for tree construction.

    Returns
    -------
    x_name : List of covariate names.
    x_type : NDArray[np.int8]
    x_values : List of covariate value lists.
    cf_cfg : CFCfg dataclass. Parameters (updated).
    pen_mult : Multiplier for penalty.
    data_np : Numpy array. Data for estimation.
    y_i : INT. Index of position of y in data_np.
    y_nn_i : Numpy array of INT.
    x_i : Numpy array of INT.
    x_ind : Numpy array of INT.
    x_ai_ind : Numpy array of INT.
    d_i : INT.
    w_i : Weight column index or None.
    panel_clusters : Integer codes in row order and the number of clusters, or (None, 0).
    d_grid_i : Continuous-treatment grid column index or None.

    """
    cf_cfg, var_cfg = mcf_.cf_cfg, mcf_.var_cfg
    x_name, x_type = mcf_gp.get_key_values_in_list(mcf_.var_x_type)
    x_type = np.array(x_type)
    x_type = x_type.astype(np.int8, copy=False)
    x_name2, x_values = mcf_gp.get_key_values_in_list(mcf_.var_x_values)
    if x_name != x_name2:
        raise RuntimeError('Wrong order of names', x_name, x_name2)
    p_x = len(x_name)     # Number of variables
    cf_cfg = m_n_grid(cf_cfg, p_x)  # Grid for # of var's used for split
    x_ind = np.array(range(p_x))    # Indices instead of names of variable
    if not var_cfg.x_name_always_in == []:
        x_ai_ind = np.array([i for i in range(p_x) if x_name[i] in var_cfg.x_name_always_in])
    else:
        x_ai_ind = []              # Indices of variables used for all splits
    if len(data_df.columns) > len(set(data_df.columns)):
        duplicates = [x for x in list(data_df.columns) if list(data_df.columns).count(x) > 1]
        raise RuntimeError(f'Duplicate variable names.{duplicates}'
                           ' Names are NOT case sensitive')
    y_dat = data_df[var_cfg.y_tree_name].to_numpy()
    # Splitting uses within-treatment variation and differences from matched outcomes.
    # Use the same origin for both before forming squares or casting to single precision.
    origin = mcf_gp.observed_median(y_dat)
    y_dat = mcf_gp.offset_column(y_dat.ravel(), origin).reshape(-1, 1)
    pen_mult = cf_cfg.p_diff_penalty * np.var(y_dat) if cf_cfg.mtot == 1 else 0

    len_d_name = 1  # Only main treatment used
    len_y_match_name = len(var_cfg.y_match_name)

    y_i, d_i = 0, 1

    if mcf_.gen_tv_cfg.yes or (isinstance(var_cfg.d_name, (tuple, list)) and len_d_name > 1):
        d_dat = data_df[[var_cfg.d_name[0]]].to_numpy(copy=True)
    else:
        d_dat = data_df[var_cfg.d_name].to_numpy(copy=True)

    if mcf_.gen_cfg.d_type != 'continuous':
        check_forest_treatment_codes(d_dat,
                                     no_of_treat=mcf_.gen_cfg.no_of_treat,
                                     d_values=mcf_.gen_cfg.d_values,
                                     zero_tol=mcf_.int_cfg.zero_tol,
                                     )
    y_nn = (np.zeros((len(d_dat), len_y_match_name)) if no_y_nn
            else data_df[var_cfg.y_match_name].to_numpy()
            )
    if not no_y_nn and cf_cfg.mtot in (1, 4):
        y_nn = np.asarray(y_nn, dtype=np.float64) - origin
    y_nn_i = np.arange(d_i + len_d_name, d_i + len_d_name + len_y_match_name)
    x_dat = data_df[x_name].to_numpy(copy=True)

    # for col_indx in range(np.shape(x_dat)[1]):
    for col_indx in range(x_dat.shape[1]):
        if x_type[col_indx] > 0:
            x_dat[:, col_indx] = np.around(x_dat[:, col_indx])
    x_i = np.arange(
        d_i + len_d_name + len_y_match_name,
        d_i + len_d_name + len_y_match_name + len(var_cfg.x_name))
    data_np = np.concatenate((y_dat, d_dat, y_nn, x_dat), axis=1)
    if mcf_.gen_cfg.weighted:
        w_dat = data_df[var_cfg.w_name].to_numpy()
        data_np = np.concatenate((data_np, w_dat), axis=1)
        w_i = data_np.shape[1] - 1
    else:
        w_i = None
    if mcf_.gen_cfg.d_type == 'continuous':
        d_grid_dat = data_df[var_cfg.grid_nn_name].to_numpy()
        data_np = np.concatenate((data_np, d_grid_dat), axis=1)
        d_grid_i = data_np.shape[1] - 1
    else:
        d_grid_i = None

    if mcf_.int_cfg.bigdata_train and data_np.dtype == np.float64:
        data_np = data_np.astype(np.float32)  # Saves some memory

    panel_clusters = (None, 0)
    if panel_sampling:
        # Sorted numeric labels preserve the cluster draw order for a given seed.
        clusters = pd.Categorical(data_df[var_cfg.cluster_name[-1]].to_numpy())
        panel_clusters = (clusters.codes, len(clusters.categories))

    return (x_name, x_type, x_values, cf_cfg, pen_mult, data_np,
            y_i, y_nn_i, x_i, x_ind, x_ai_ind, d_i, w_i, panel_clusters, d_grid_i
            )


def m_n_grid(cf_cfg: 'CfCfg', no_vars: int) -> dict:
    """Generate the grid for the # of coefficients (log-scale).Sort n_min grid.

    Parameters
    ----------
    cf_cfg : CfCfg dataclass. Parameters of MCF estimation
    no_vars : INT. Number of x-variables used for tree building

    Returns
    -------
    cf_cfg : CfCfg dataclass. Updated (globally) dataclass with parameters.

    """
    m_min = max(round(cf_cfg.m_share_min * no_vars), 1)
    m_max = max(m_min, round(cf_cfg.m_share_max * no_vars))
    if m_min == m_max:
        cf_cfg.m_grid = 1
        grid_m = m_min
    else:
        if cf_cfg.m_grid == 1:
            grid_m = round((m_min + m_max) / 2)
        else:
            grid_m = mcf_gp.grid_log_scale(m_max, m_min, cf_cfg.m_grid)
            grid_m = [int(idx) for idx in grid_m]
    if (isinstance(cf_cfg.n_min_values, (list, tuple, np.ndarray))
            and len(cf_cfg.n_min_values) > 1):

        cf_cfg.n_min_values = sorted(cf_cfg.n_min_values, reverse=True)
    cf_cfg.m_values = grid_m   # changes this dictionary globally

    return cf_cfg


def nn_matched_outcomes(mcf_: 'ModifiedCausalForest',
                        data_df: pd.DataFrame,
                        print_out: bool = True
                        ) -> tuple[pd.DataFrame, dict]:
    """Find nearest neighbours (master file)."""
    if len(data_df) > 50000:   # Otherwise ***_issue17 is faster
        data_new_df, mcf_.var_cfg = nn_matched_outcomes_072(mcf_, data_df, print_out)
    else:
        d_name, d_values, no_of_treat = mcf_data.get_treat_info(mcf_)
        data_nn, txt = nn_matched_outcomes_issue_17(
            data_df,
            var_x_type=mcf_.var_x_type,
            y_tree_name=mcf_.var_cfg.y_tree_name,
            y_tree_name_unc=mcf_.var_cfg.y_tree_name_unc,
            match_nn_prog_score=mcf_.cf_cfg.match_nn_prog_score,
            lc_yes=mcf_.lc_cfg.yes,
            d_name=d_name,
            d_values=d_values,
            no_of_treats=no_of_treat,
            mtot=mcf_.cf_cfg.mtot,
            boot=mcf_.cf_cfg.boot,
            mp_parallel=mcf_.gen_cfg.mp_parallel,
            nn_main_diag_only=mcf_.cf_cfg.nn_main_diag_only,
            zero_tol=mcf_.int_cfg.zero_tol,
            )
        data_new_df = pd.concat((data_df.reset_index(drop=True), data_nn.reset_index(drop=True)),
                                axis=1,
                                )
        mcf_.var_cfg.y_match_name = list(data_nn.columns)

        if mcf_.gen_cfg.with_output:
            mcf_ps.print_mcf(mcf_.gen_cfg, txt, summary=True)
            if print_out:
                mcf_ps.print_mcf(mcf_.gen_cfg, '\nMatched outcomes', summary=True)
                mcf_ps.print_descriptive_df(mcf_.gen_cfg,
                                            data_new_df,
                                            varnames=mcf_.var_cfg.y_match_name,
                                            summary=True
                                            )
                if mcf_.int_cfg.descriptive_stats:
                    txt = '\nStatistics on matched neighbours of variable used '
                    txt += 'for tree building'
                    mcf_ps.print_mcf(mcf_.gen_cfg, txt, summary=True)
                    d_name = (mcf_.var_cfg.grid_nn_name if mcf_.gen_cfg.d_type == 'continuous'
                              else mcf_.var_cfg.d_name
                              )
                    if mcf_.gen_tv_cfg.yes or (isinstance(d_name, (tuple, list))
                                               and len(d_name) > 1):
                        d_name = [d_name[0]]
                    mcf_ps.statistics_by_treatment(mcf_.gen_cfg, data_new_df,
                                                   d_name, mcf_.var_cfg.y_match_name,
                                                   only_next=mcf_.gen_cfg.d_type == 'continuous',
                                                   summary=False,
                                                   data_train_dic=mcf_.data_train_dict
                                                   )
    return data_new_df, mcf_.var_cfg


def nn_matched_outcomes_072(mcf_: 'ModifiedCausalForest',
                            data_df: pd.DataFrame,
                            print_out: bool = True
                            ) -> tuple[pd.DataFrame, dict]:
    """Find nearest neighbours."""
    var_cfg, gen_cfg, cf_cfg = mcf_.var_cfg, mcf_.gen_cfg, mcf_.cf_cfg
    lc_cfg, var_x_type, int_cfg = mcf_.lc_cfg, mcf_.var_x_type, mcf_.int_cfg

    if gen_cfg.x_type_1 or gen_cfg.x_type_2:  # Expand cat var to dummy
        var_names_unordered = mcf_gp.dic_get_list_of_key_by_item(var_x_type, [1, 2])
        x_dummies = pd.get_dummies(data_df[var_names_unordered].astype('category'), dtype=int)
    else:
        x_dummies = None

    if gen_cfg.x_type_0:
        var_names_ordered = mcf_gp.dic_get_list_of_key_by_item(var_x_type, [0])
        x_ord = data_df[var_names_ordered]
    else:
        x_ord = None

    match (gen_cfg.x_type_0, gen_cfg.x_type_1 or gen_cfg.x_type_2):
        case (True, True):  x_df = pd.concat([x_dummies, x_ord], axis=1)
        case (True, False): x_df = x_ord
        case (False, _):    x_df = x_dummies

    x_dat = x_df.to_numpy(copy=True)
    y_dat = data_df[var_cfg.y_tree_name].to_numpy()
    match_origin = mcf_gp.compact_origin(y_dat.ravel())
    if match_origin:
        y_dat = mcf_gp.offset_column(y_dat.ravel(), match_origin).reshape(-1, 1)
    if cf_cfg.match_nn_prog_score:
        y_dat_match = data_df[var_cfg.y_tree_name_unc].to_numpy() if lc_cfg.yes else y_dat
    else:
        y_dat_match = None
    d_name, d_values, no_of_treat = mcf_data.get_treat_info(mcf_)
    d_dat = data_df[d_name].to_numpy(copy=True)
    obs = len(x_dat)                        # Reduce x_dat to prognostic scores
    if (cf_cfg.match_nn_prog_score
        and cf_cfg.mtot in (1, 4)
            and (len(x_df.columns) >= 2 * no_of_treat)):

        if gen_cfg.with_output and gen_cfg.verbose:
            mcf_ps.print_mcf(gen_cfg, '\nComputing prognostic score for matching', summary=False)

        origin = mcf_gp.observed_median(y_dat_match)
        y_dat_match = mcf_gp.offset_column(y_dat_match.ravel(), origin)
        x_dat_neu = np.empty((obs, no_of_treat))

        params = {'n_estimators': cf_cfg.boot,
                  'max_features': 'sqrt',
                  'bootstrap': True,
                  'oob_score': False,
                  'n_jobs': gen_cfg.mp_parallel,
                  'random_state': 42,
                  'verbose': False,
                  }
        if len(np.unique(y_dat_match)) < 10:
            y_rf_obj_all = NumericOutcomeClassifier(**params)
        else:
            y_rf_obj_all = RandomForestRegressor(**params)

        for midx, d_val in enumerate(d_values):
            y_rf_obj = deepcopy(y_rf_obj_all)
            d_m = np.isclose(d_dat, d_val, atol=int_cfg.zero_tol, rtol=int_cfg.zero_tol)
            d_m = d_m.reshape(len(d_m))
            x_dat_m = x_dat[d_m, :].copy()
            y_dat_m = y_dat_match[d_m].copy()
            y_rf_obj.fit(x_dat_m, y_dat_m.ravel())
            x_dat_neu[:, midx] = y_rf_obj.predict(x_dat)
            # Matching only needs the predictions, not the fitted forest.
            del y_rf_obj, x_dat_m, y_dat_m
        x_dat = x_dat_neu

    if (cf_cfg.match_nn_prog_score
        and (cf_cfg.mtot in [1, 4])
            and (len(x_df.columns) < 2 * no_of_treat)):
        if gen_cfg.with_output and gen_cfg.verbose:
            txt = '\nPrognostic scores not used for matching '
            txt += '(too few covariates)'
            mcf_ps.print_mcf(gen_cfg, txt, summary=False)
    if cf_cfg.mtot in [1, 4]:
        y_match = np.empty((obs, no_of_treat))
        # determine distance metric of Mahalanobis matching
        k = np.shape(x_dat)
        if k[1] > 1:
            # No gain in using GPU
            cov_x_inv = get_inv_cov(x_dat, cf_cfg.nn_main_diag_only, cuda=False)
        else:
            cov_x_inv = np.ones((1, 1))
        devices = ()
        if int_cfg.cuda and len(cov_x_inv) > gen_cfg.no_of_treat:
            # Low-dimensional prognostic-score matching is faster on the CPU.
            devices = mcf_c.selected_cuda_devices(getattr(int_cfg, 'cuda_devices', None))
        cuda = bool(devices)
        if cuda:
            maxworkers = 1  # Device workers share the input arrays in this process.
        else:
            # If covariance is low dimensional, using prange is fastest
            if (isinstance(cov_x_inv, (int, float))
                or len(cov_x_inv) <= gen_cfg.no_of_treat
                    or gen_cfg.mp_parallel < 1.5):
                maxworkers = 1
            else:
                # Use ray for the higher dimensional cases
                if gen_cfg.mp_automatic:
                    maxworkers = mcf_gp_sys.find_no_of_workers(gen_cfg.mp_parallel,
                                                               gen_cfg.sys_share,
                                                               zero_tol=int_cfg.zero_tol,
                                                               )
                else:
                    maxworkers = gen_cfg.mp_parallel

        if maxworkers > 1 and int_cfg.mp_use_old_ray:
            if ray is None or ray_nn_neighbour_mcf2 is None:
                raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                                  'Install ray or use the new backend with mp_use_old_ray=False.'
                                  )
            if not ray.is_initialized():
                ray_is_running, maxworkers = mcf_ray.init_ray_with_fallback(
                    maxworkers, gen_cfg,
                    mem_object_store_2=int_cfg.mem_object_store_2,
                    ray_err_txt='Ray did not start in nearest neighbour matching.',
                    )
                if not ray_is_running:
                    maxworkers = 1

        if gen_cfg.with_output and gen_cfg.verbose:
            print('Method used: Matching')
            txt = ''
            if maxworkers > 1:
                print_runtime_info(gen_cfg, int_cfg, maxworkers, txt_method='matching')
            if int_cfg.cuda and not cuda:
                txt += '  CPU matching is used for this configuration.'
            elif cuda:
                txt += f'  CUDA devices used for NN matching: {len(devices)}.'
            if txt != '':
                mcf_ps.print_mcf(gen_cfg, txt, summary=False)

        kw_args = {'obs': obs, 'zero_tol': int_cfg.zero_tol}
        if cuda:
            match_on_cuda_devices(y_match, y_dat, x_dat, d_dat, cov_x_inv=cov_x_inv,
                                  d_values=d_values, devices=devices, zero_tol=int_cfg.zero_tol)
        elif maxworkers == 1:
            for i_treat, i_value in enumerate(d_values):
                y_match[:, i_treat] = nn_neighbour_cpu(
                    y_dat, x_dat, d_dat, cov_x_inv=cov_x_inv, treat_value=i_value,
                    i_treat=i_treat, parallel=gen_cfg.mp_parallel >= 1.5, **kw_args)[0]
        else:
            ray_err_txt='Ray did not start in nearest neighbour matching.'
            if int_cfg.mp_use_old_ray:
                (x_dat_ref, y_dat_ref, d_dat_ref, cov_x_inv_ref
                 ) = mcf_ray.ray_put_all(x_dat, y_dat, d_dat, cov_x_inv)

                still_running = [ray_nn_neighbour_mcf2.remote(y_dat_ref, x_dat_ref, d_dat_ref,
                                                              cov_x_inv=cov_x_inv_ref,
                                                              treat_value=d_values[idx],
                                                              i_treat=idx, cuda=cuda,
                                                              **kw_args,
                                                              )
                                 for idx in range(no_of_treat)
                                 ]
                while len(still_running) > 0:
                    finished, still_running = ray.wait(still_running, num_returns=1)
                    finished_res = ray.get(finished)
                    for res in finished_res:
                        y_match[:, res[1]] = res[0]
                (x_dat_ref, y_dat_ref, d_dat_ref, cov_x_inv_ref, finished_res, finished
                 ) = mcf_ray.ray_del_refs(x_dat_ref, y_dat_ref, d_dat_ref, cov_x_inv_ref,
                                          f1=finished_res, f2=finished,
                                          mp_ray_del=int_cfg.mp_ray_del,
                                          )
            else:
                shared_nn_data = {'x_dat': x_dat, 'y_dat': y_dat, 'd_dat': d_dat,
                                  'cov_x_inv': cov_x_inv,
                                  }
                fail_txt='Failed to make executor in nearest neighbour matching.'
                with forest_executor_with_shared(int_cfg=int_cfg, maxworkers=maxworkers,
                                                 shared_obj=shared_nn_data,
                                                 shared_name='nn_matching_data',
                                                 ray_err_txt=ray_err_txt,
                                                 fail_txt=fail_txt,
                                                 ) as (executor, data_handle, maxworkers):
                    tasks = [TaskSpec(func=nn_neighbour_mcf2_backend,
                                      kwargs={'data': data_handle,
                                              'treat_value': d_values[idx],
                                              'i_treat': idx,
                                              'kw_args': kw_args,
                                              },
                                      name=f'nn_match_{idx}',
                                      )
                             for idx in range(no_of_treat)
                             ]
                    for res in map_task_batches(executor=executor, tasks=tasks, int_cfg=int_cfg,
                                                maxworkers=maxworkers,
                                                min_worker_waves = (
                                                    4 if int_cfg.mp_backend == 'joblib' else 1
                                                    ),
                                                ):
                        y_match[:, res[1]] = res[0]
        if match_origin:
            y_match += match_origin
    else:
        y_match = np.zeros((obs, no_of_treat))
    treat_val_str = [str(i) for i in d_values]
    y_match_name = [var_cfg.y_tree_name[0] + "_NN" + treat_val_str[i]
                    for i in range(no_of_treat)]
    var_cfg.y_match_name = y_match_name
    y_match_df = pd.DataFrame(data=y_match, columns=y_match_name, index=data_df.index)
    data_new_df = pd.concat([data_df.reset_index(drop=True), y_match_df.reset_index(drop=True)],
                            axis=1,
                            )
    if gen_cfg.with_output and print_out:
        mcf_ps.print_mcf(gen_cfg, '\nMatched outcomes', summary=True)
        mcf_ps.print_descriptive_df(gen_cfg, data_new_df, varnames=y_match_name, summary=True)
    if gen_cfg.with_output and int_cfg.descriptive_stats and print_out:
        txt = '\nStatistics on matched neighbours of variable used for'
        txt += ' tree building'
        mcf_ps.print_mcf(gen_cfg, txt, summary=True)
        d_name = var_cfg.grid_nn_name if gen_cfg.d_type == 'continuous' else var_cfg.d_name
        if mcf_.gen_tv_cfg.yes or (isinstance(d_name, (tuple, list)) and len(d_name) > 1):
            d_name = [d_name[0]]
        mcf_ps.statistics_by_treatment(gen_cfg, data_new_df, d_name, var_cfg.y_match_name,
                                       only_next=gen_cfg.d_type == 'continuous', summary=False,
                                       data_train_dic=mcf_.data_train_dict
                                       )
    return data_new_df, var_cfg


def nn_neighbour_mcf2_backend(*, data: dict[str, Any],
                              treat_value: Any,
                              i_treat: int,
                              kw_args: dict[str, Any],
                              ) -> tuple[Any, int]:
    """Return the matched-outcome vector and column index for one treatment."""
    y_dat = data['y_dat']
    x_dat = data['x_dat']
    d_dat = data['d_dat']
    cov_x_inv = data['cov_x_inv']

    return nn_neighbour_cpu(y_dat, x_dat, d_dat, cov_x_inv=cov_x_inv, treat_value=treat_value,
                            i_treat=i_treat, **kw_args)


# @ray.remote
# def ray_nn_neighbour_mcf2(y_dat: NDArray[Any],
#                           x_dat: NDArray[Any],
#                           d_dat: NDArray[Any], *,
#                           obs: int,
#                           cov_x_inv: NDArray[Any],
#                           treat_value: list | tuple | NDArray[Any],
#                           i_treat: int,
#                           cuda: bool,
#                           zero_tol: float = 1e-10,
#                           ) -> tuple[NDArray[Any], int]:
#     """Make procedure compatible for Ray."""
#     if cuda:
#         y_all, i_treat = nn_neighbour_mcf2_cuda(y_dat, x_dat, d_dat,
#                                                 obs=obs, cov_x_inv_np=cov_x_inv,
#                                                 treat_value=treat_value,
#                                                 i_treat=i_treat, zero_tol=zero_tol,
#                                                 )
#     else:
#         y_all, i_treat = nn_neighbour_mcf2(y_dat, x_dat, d_dat,
#                                            obs=obs, cov_x_inv=cov_x_inv, treat_value=treat_value,
#                                            i_treat=i_treat, zero_tol=zero_tol,
#                                            )
#     y_all = y_all.flatten()

#     return y_all, i_treat
def _ray_nn_neighbour_mcf2_impl(y_dat: NDArray[Any],
                                x_dat: NDArray[Any],
                                d_dat: NDArray[Any], *,
                                obs: int,
                                cov_x_inv: NDArray[Any],
                                treat_value: list | tuple | NDArray[Any],
                                i_treat: int,
                                cuda: bool,
                                zero_tol: float = 1e-10,
                                ) -> tuple[NDArray[Any], int]:
    """Implement legacy Ray wrapper."""
    if cuda:
        y_all, i_treat = nn_neighbour_mcf2_cuda(y_dat, x_dat, d_dat,
                                                obs=obs, cov_x_inv_np=cov_x_inv,
                                                treat_value=treat_value, i_treat=i_treat,
                                                zero_tol=zero_tol,
                                                )
    else:
        y_all, i_treat = nn_neighbour_cpu(y_dat, x_dat, d_dat, obs=obs, cov_x_inv=cov_x_inv,
                                          treat_value=treat_value, i_treat=i_treat,
                                          zero_tol=zero_tol)
    return y_all, i_treat


ray_nn_neighbour_mcf2 = ray.remote(_ray_nn_neighbour_mcf2_impl) if ray is not None else None


def match_on_cuda_devices(y_match: NDArray[Any],
                          y_dat: NDArray[Any],
                          x_dat: NDArray[Any],
                          d_dat: NDArray[Any], *,
                          cov_x_inv: NDArray[Any],
                          d_values: list | tuple | NDArray[Any],
                          devices: tuple[torch.device, ...],
                          zero_tol: float,
                          ) -> None:
    """Fill disjoint blocks of treatment columns and observation rows on the selected devices."""
    obs, no_of_treat = y_match.shape
    cells = obs * no_of_treat
    worker_count = min(len(devices), cells)

    def match_block(worker: int, device: torch.device) -> None:
        # Consecutive blocks share at most one treatment column and never share output cells.
        start = worker * cells // worker_count
        stop = (worker + 1) * cells // worker_count
        while start < stop:
            i_treat, first_row = divmod(start, obs)
            size = min(stop - start, obs - first_row)
            rows = slice(first_row, first_row + size)
            matched, _ = nn_neighbour_mcf2_cuda(
                y_dat, x_dat, d_dat, obs=obs, cov_x_inv_np=cov_x_inv, treat_value=d_values[i_treat],
                i_treat=i_treat, zero_tol=zero_tol, rows=rows, device=device)
            y_match[rows, i_treat] = matched
            start += size

    mcf_c.run_on_devices(devices[:worker_count], match_block)


def nn_neighbour_mcf2_cuda(y_dat_np: NDArray[Any],
                           x_dat_np: NDArray[Any],
                           d_dat_np: NDArray[Any], *,
                           obs: int,
                           cov_x_inv_np: NDArray[Any],
                           treat_value: list | tuple | NDArray[Any] | int | float,
                           i_treat: int,
                           zero_tol: float = 1e-10,
                           rows: slice = slice(None),
                           device: torch.device | str = 'cuda',
                           ) -> tuple[NDArray[Any], int]:
    """Match the requested rows against all donors in the specified treatment."""
    # Resolve actual treatment value (scalar) from list/array if needed
    if isinstance(treat_value, (list, tuple, np.ndarray)):
        treat_val = treat_value[i_treat]
    else:
        treat_val = treat_value

    donors = np.isclose(d_dat_np, treat_val, atol=zero_tol, rtol=zero_tol).reshape(obs)
    own_treatment = donors[rows]
    matched = np.zeros(len(own_treatment), dtype=np.float32)
    if not donors.any():
        return matched, i_treat
    outcomes = y_dat_np.ravel()
    matched[own_treatment] = outcomes[rows][own_treatment]
    query_rows = ~own_treatment
    if query_rows.any():
        dtype = mcf_c.tdtype('float', 32)
        x_t = torch.as_tensor(x_dat_np[donors], device=device, dtype=dtype)
        y_t = torch.as_tensor(outcomes[donors], device=device, dtype=dtype)
        queries = torch.as_tensor(x_dat_np[rows][query_rows], device=device, dtype=dtype)
        metric = torch.as_tensor(cov_x_inv_np, device=device, dtype=dtype)
        predictions = torch.empty(len(queries), device=device, dtype=dtype)
        for idx in range(len(queries)):
            diff = x_t - queries[idx]
            dist = torch.sum((diff @ metric) * diff, dim=1)
            nearest = dist <= torch.min(dist) + zero_tol
            predictions[idx] = torch.mean(y_t[nearest])
        matched[query_rows] = predictions.cpu().numpy()
    return matched, i_treat


def indexed_nearest_donors(donors: NDArray[Any], queries: NDArray[Any], metric: NDArray[Any],
                           zero_tol: float) -> NDArray[np.intp] | None:
    """Return separated unique donors; -1 requests the original distance and tie calculation."""
    n_cols = donors.shape[1]
    if (not 1 <= n_cols <= 6 or len(donors) < 32 or len(queries) * len(donors) < 100_000
            or donors.dtype not in (np.float32, np.float64) or zero_tol < 0):
        return None

    # A Cholesky factor embeds the symmetric quadratic form in Euclidean coordinates.
    # The original distance is calculated from coordinate differences before multiplication.
    # Bound roundoff from those products by the condition number of the original metric.
    metric64 = metric.astype(np.float64, copy=False)
    norm = np.linalg.norm(metric64, ord=np.inf)
    symmetric = 0.5 * metric64 + 0.5 * metric64.T
    precision = np.finfo(donors.dtype)
    safe_scale = precision.max ** 0.25 / 16
    if not np.isfinite(norm) or norm > safe_scale:
        return None
    try:
        minimum = np.linalg.eigvalsh(symmetric)[0]
        if minimum <= 0:
            return None
        relative = 64 * n_cols**2 * precision.eps * (norm / minimum)
        if relative >= 0.02:
            return None
        factor = np.linalg.cholesky(symmetric)
    except np.linalg.LinAlgError:
        return None

    # Center in double precision before transforming, including for float32 input.
    origin = donors[0].astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        centered_donors = donors - origin
        centered_queries = queries - origin
    span = np.maximum(np.max(np.abs(centered_donors)), np.max(np.abs(centered_queries)))
    if not np.isfinite(span) or span > safe_scale:
        return None
    # Absolute error in a transformed distance includes cancellation between transformed
    # points. The last term also covers underflow in the original squared distances.
    margin = (64 * n_cols**2 * np.finfo(np.float64).eps * span * np.sqrt(norm)
              + np.sqrt(precision.tiny) * safe_scale)
    tree = cKDTree(centered_donors @ factor)
    distances, indices = tree.query(centered_queries @ factor, k=2)
    nearest_upper = (distances[:, 0] + margin)**2 * (1 + relative)
    next_lower = np.maximum(distances[:, 1] - margin, 0)**2 * (1 - relative)
    separated = next_lower > (nearest_upper + zero_tol) * (1 + precision.eps)
    return np.where(separated, indices[:, 0], -1)


def nn_neighbour_cpu(y_dat: NDArray[Any], x_dat: NDArray[Any], d_dat: NDArray[Any], *,
                     obs: int, cov_x_inv: NDArray[Any], treat_value: int | float, i_treat: int,
                     zero_tol: float = 1e-10, parallel: bool = False) -> tuple[NDArray[Any], int]:
    """Match separated neighbours directly and evaluate the remaining rows with Numba."""
    # Numba requires both operands of matrix multiplication to have the same dtype.
    # Raw covariates can be integers or float32 while the fitted inverse covariance is float64.
    x_dat = x_dat.astype(cov_x_inv.dtype, copy=False)
    if parallel:
        d_dat = d_dat.astype(np.float64, copy=False)
    match = nn_neighbour_mcf2_parallel if parallel else nn_neighbour_mcf2
    args = {'cov_x_inv': cov_x_inv, 'treat_value': treat_value, 'i_treat': i_treat,
            'zero_tol': zero_tol}
    d_flat = d_dat.reshape(-1)
    mask = np.isclose(d_flat, treat_value, atol=zero_tol, rtol=zero_tol)
    donors = None
    if x_dat.shape[1] <= 6 and (parallel or np.all(d_flat[mask] == treat_value)):
        donors = indexed_nearest_donors(x_dat[mask], x_dat[~mask], cov_x_inv, zero_tol)
    if donors is None or not np.any(donors >= 0):
        return match(y_dat, x_dat, d_dat, obs=obs, **args)

    result = y_dat.ravel().astype(np.float64)
    targets = np.flatnonzero(~mask)
    known = donors >= 0
    result[targets[known]] = 0.0 + result[mask][donors[known]]
    if not known.all():
        # Keep every donor in its original order for averaging at ties.
        remaining = mask.copy()
        remaining[targets[~known]] = True
        matched, _ = match(y_dat[remaining], x_dat[remaining], d_dat[remaining],
                           obs=int(remaining.sum()), **args)
        result[remaining] = matched
    return result, i_treat


@njit
def nn_neighbour_mcf2(y_dat: NDArray[Any],
                      x_dat: NDArray[Any],
                      d_dat: NDArray[Any], *,
                      obs: int,
                      cov_x_inv: NDArray[Any],
                      treat_value: list | tuple | NDArray[Any],
                      i_treat: int,
                      zero_tol: float = 1e-10,
                      ) -> tuple[NDArray[Any], int]:
    """Find nearest neighbour-y in subsamples by value of d.

    Parallelized with ray. This is slower than the version below.

    Parameters
    ----------
    y_dat : Numpy array: Outcome variable
    x_dat : Numpy array: Covariates
    d_dat : Numpy array: Treatment
    obs : INT64: Sample size
    cov_x_inv : Numpy array: inverse of covariance matrix
    treat_values : Numpy array: possible values of D
    i_treat : Position treat_values investigated

    Returns
    -------
    y_all : Numpy series with matched values.
    i_treat: see above (included to ease mulithreading which may confuse positions).

    """
    mask = np.isclose(d_dat, treat_value, atol=zero_tol, rtol=zero_tol).reshape(-1)
    x_t = x_dat[mask]
    # One floating-point matched outcome per row, including fractional means at ties.
    y_all = y_dat.ravel().astype(np.float64)
    y_t = y_all[mask]

    for i in range(obs):
        if treat_value != d_dat[i]:
            # x_diff = x_t - x_dat[i, :]
            x_diff = x_t - x_dat[i]
            dist = np.sum((x_diff @ cov_x_inv) * x_diff, axis=1)
            min_ind = np.where(dist <= (dist.min() + zero_tol))
            y_all[i] = np.mean(y_t[min_ind])

    return y_all, i_treat


@njit(parallel=True)
def nn_neighbour_mcf2_parallel(y_dat: NDArray[Any],
                               x_dat: NDArray[Any],
                               d_dat: NDArray[Any], *,
                               obs: int,
                               cov_x_inv: NDArray[Any],
                               treat_value: list | tuple | NDArray[Any],
                               i_treat: int,
                               zero_tol: float = 1e-10,
                               ) -> tuple[NDArray[Any], int]:
    """Find nearest neighbour-y in subsamples by value of d.

    Parallelized on the CPU (faster than using ray on the other function).

    Parameters
    ----------
    y_dat : Numpy array: Outcome variable
    x_dat : Numpy array: Covariates
    d_dat : Numpy array: Treatment
    obs : int: Sample size
    cov_x_inv : Numpy array: inverse of covariance matrix
    treat_values : Numpy array: possible values of D
    i_treat : Position treat_values investigated

    Returns
    -------
    y_all : Numpy series with matched values.
    i_treat: see above (included to ease mulithreading which may confuse
                        positions).

    """
    # Currently, does not run if cov_x_inv is matrix (at least a larger one)
    mask = np.isclose(d_dat, treat_value, atol=zero_tol, rtol=zero_tol).reshape(-1)
    x_t = x_dat[mask]
    # One floating-point matched outcome per row, including fractional means at ties.
    y_all = y_dat.ravel().astype(np.float64)
    y_t = y_all[mask]
    all_idx = np.arange(obs)
    non_treat_idx = all_idx[~mask]
    n_obs = len(non_treat_idx)
    for idx in prange(n_obs):                                 # pylint: disable=not-an-iterable
        i = int(non_treat_idx[idx])
        x_diff = x_t - x_dat[i]
        diffcovinv = x_diff @ cov_x_inv
        dist = np.sum(diffcovinv * x_diff, axis=1)
        min_ind = np.where(dist <= (dist.min() + zero_tol))
        y_all[i] = np.mean(y_t[min_ind])

    return y_all, i_treat


def get_inv_cov(x_dat: NDArray[Any],
                main_diag_only: bool,
                cuda: bool = False
                ) -> NDArray[Any]:
    """Get inverse of covariance matrix."""
    cols_x = x_dat.shape[1]
    if cuda:
        x_dat_t = torch.from_numpy(x_dat.T)
        x_dat_t = x_dat_t.to('cuda')
        try:
            cov_x = torch.cov(x_dat_t)
        except AttributeError:
            x_dat_t = x_dat_t.to(torch.float32)
            cov_x = torch.cov(x_dat_t)
        if main_diag_only:
            cov_x = cov_x * torch.eye(cols_x, device='cuda')   # only main diag
        rank_not_ok = True
        counter = 0
        while rank_not_ok:
            if counter == 20:
                cov_x = cov_x * torch.eye(cols_x, device='cuda')
            if counter > 20:
                cov_x_inv_t = torch.eye(cols_x, device='cuda')
                break
            if torch.linalg.matrix_rank(cov_x) < cols_x:   # pylint: disable=not-callable
                cov_x += 0.5 * torch.diag(cov_x) * torch.eye(cols_x, device='cuda')
                counter += 1
            else:
                cov_x_inv_t = torch.linalg.inv(cov_x)   # pylint: disable=not-callable
                rank_not_ok = False
        cov_x_inv_t = cov_x_inv_t.to('cpu')
        cov_x_inv = cov_x_inv_t.numpy()
    else:
        try:
            cov_x = np.cov(x_dat, rowvar=False)
        except AttributeError:
            cov_x = np.cov(x_dat.astype(np.float32), rowvar=False)
        if main_diag_only:
            cov_x = cov_x * np.eye(cols_x)   # only main diag
        rank_not_ok = True
        counter = 0
        while rank_not_ok:
            if counter == 20:
                cov_x *= np.eye(cols_x)
            if counter > 20:
                cov_x_inv = np.eye(cols_x)
                break
            if np.linalg.matrix_rank(cov_x) < cols_x:
                cov_x += 0.5 * np.diag(cov_x) * np.eye(cols_x)
                counter += 1
            else:
                cov_x_inv = np.linalg.inv(cov_x)
                rank_not_ok = False

    return cov_x_inv


def nn_matched_outcomes_issue_17(df: pd.DataFrame, *,
                                 var_x_type: dict[str, int],
                                 y_tree_name: list[str],
                                 y_tree_name_unc: list[str],
                                 match_nn_prog_score: bool,
                                 lc_yes: bool,
                                 d_name: str,
                                 d_values: list[int],
                                 no_of_treats: int,
                                 mtot: int,
                                 boot: int,
                                 mp_parallel: int,
                                 nn_main_diag_only: bool,
                                 use_n_gb_memory: float = 8,
                                 zero_tol: float = 1e-10,
                                 ) -> tuple[pd.DataFrame, str]:
    """
    Estimate potential outcomes using nearest neighbour matching.

    Finds nearest neighbours for each unit under different treatment conditions
    using Mahalanobis distance based on covariates (X) or estimated prognostic
    scores. It then imputes the potential outcome for a given treatment `d` for
    a unit `i` by averaging the observed outcomes of its nearest neighbour(s)
    found within the group of units that actually received treatment `d`.

    More efficient procedure based on the one provided by Dieter Verbeemen in
    issue 17.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing features (X), the treatment indicator (D),
        and the outcome variable(s) (Y).
    var_x_type : dict[str, int]
        Dictionary mapping covariate names (keys) to their type (values).
        Types: 0 = ordered (continuous/ordinal), 1 = unordered type 1,
        2 = unordered type 2.
        Unordered variables will be one-hot encoded.
    y_tree_name : list[str]
        List containing the single name of the observed outcome variable used
        for matching and potentially for training the prognostic score model.
        Example: ['outcome'].
    y_tree_name_unc : list[str]
        List containing the single name of the outcome variable used for
        training the prognostic score model *if* `yes` is True. This might be
        an uncentered version of the outcome. Example: ['outcome_uncentered'].
    ...
    use_n_gb_memory: float
        Positive target in GiB for temporary matching arrays, with 20% headroom.
        Batch sizes account for the actual dtypes and intermediate arrays.
        Input/output arrays and other memory held by the process are excluded.
        At least one query row is processed, even if it exceeds this target.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the matched potential outcomes for each treatment condition.
    ...

    Notes
    -----
    - Matching is based on Mahalanobis distance, calculated either on original
      (potentially one-hot encoded) covariates or on estimated prognostic
      scores.
    - Prognostic scores are estimated using treatment-specific RandomForest
      models
      if `match_nn_prog_score` is True and conditions are met.
    - Unordered variables specified in `var_x_type` (types 1 or 2) are
      automatically one-hot encoded before matching or prognostic score
      calculation.
    - The order of columns derived from `var_x_type` matters for reproducibility
      if `match_nn_prog_score` is True, due to feature sub-sampling in
      RandomForest.
      The implementation tries to maintain order but relies on Python dictionary
      ordering (guaranteed since Python 3.7).
    - Distance calculations are chunked to manage memory usage.
      Different batch sizes can affect floating-point rounding when averaging
      tied neighbours.
    - If the covariance matrix for Mahalanobis distance is singular or
      near-singular,
      regularization is attempted by adding scaled diagonal elements. If this
      fails, the identity matrix is used.

    """
    # Get the ordered and unordered variables
    var_names_ordered = [var_name for var_name, type_ in var_x_type.items() if type_ in [0]]
    var_names_unordered = [var_name for var_name, type_ in var_x_type.items() if type_ in [1, 2]]
    txt = ''
    if mtot in [1, 4] and (not np.isfinite(use_n_gb_memory) or use_n_gb_memory <= 0):
        raise ValueError('use_n_gb_memory must be finite and strictly positive.')
    # categorize the unordered variables
    df[var_names_unordered] = df[var_names_unordered].astype("category")

    # Get the numpy x and y data
    df_x_o = df[var_names_ordered]

    if var_names_unordered:
        df_x_u = pd.get_dummies(data=df[var_names_unordered],
                                columns=var_names_unordered,
                                prefix=var_names_unordered,
                                dtype=int,
                                )
        np_x = pd.concat([df_x_u, df_x_o], axis=1).to_numpy(dtype=np.float32)
    else:
        np_x = df_x_o.to_numpy(dtype=np.float32)

    observed = df[y_tree_name].to_numpy()
    match_origin = mcf_gp.compact_origin(observed.ravel())
    if match_origin:
        observed = mcf_gp.offset_column(observed.ravel(), match_origin).reshape(-1, 1)
    np_y = observed.astype(np.float32, copy=False)
    np_d = df[d_name].to_numpy(dtype=np.float64)   # Required for the logical comparison below

    # Get th amount of observations
    n_observations = np_x.shape[0]  # Reduce x_dat to prognostic scores

    if match_nn_prog_score:

        # Set np_match_y
        if lc_yes:
            np_match_y = df[y_tree_name_unc].values
        else:
            np_match_y = observed

        # Create a pseudo feature matrix
        # If the "number of features" is >= 2 * "number of treatments"
        #
        # --> Train for each treatment a model and predict
        # -- If you've 4 treatments, then the new pseudo feature matrix contains
        #     4 columns with each a prediction
        if (mtot in [1, 4]) and (np_x.shape[1] >= (2 * no_of_treats)):
            txt += '\nComputing prognostic score for matching'
            origin = mcf_gp.observed_median(np_match_y)
            np_match_y = mcf_gp.offset_column(np_match_y.ravel(), origin)
            np_x_pseudo = np.empty((n_observations, no_of_treats))
            params = {"n_estimators": boot,
                      "max_features": "sqrt",
                      "bootstrap": True,
                      "oob_score": False,
                      "n_jobs": mp_parallel,
                      "random_state": 42,
                      "verbose": False,
                      }
            # Train for each individual treatment
            for idx, d_treatment in enumerate(d_values):

                # Create a model, either a classifier or a regressor
                if np.unique(np_match_y).shape[0] < 10:
                    rfc = NumericOutcomeClassifier(**params)
                else:
                    rfc = RandomForestRegressor(**params)

                # Train on the treatment group
                treatments = np.isclose(np_d, d_treatment, atol=zero_tol, rtol=zero_tol).ravel()
                tmp_np_x = np_x[treatments].copy()
                tmp_np_y = np_match_y[treatments].ravel().copy()

                # train the model
                rfc.fit(tmp_np_x, tmp_np_y)

                # predict on the full dataset
                np_x_pseudo[:, idx] = rfc.predict(np_x)
                # Release each forest before fitting the next one or matching.
                del rfc, tmp_np_x, tmp_np_y

            # Matching takes ownership of the scores; no second copy is needed.
            np_x = np_x_pseudo
            del np_x_pseudo

        else:
            txt += "\nPrognostic scores not used for matching (too few covariates)"
    else:
        np_match_y = None

    if mtot in [1, 4]:

        # determine distance metric of Mahalanobis matching
        n_cols = np_x.shape[1]
        inv_cov_x = np.ones((1, 1))
        if n_cols > 1:

            # calculate covariance matrix if we've more than one column
            cov_x = np.cov(np.array(np_x), rowvar=False)

            # # only main diag
            if nn_main_diag_only:
                cov_x = cov_x * np.eye(cov_x.shape[1])

            for i in range(21):
                if i == 20:
                    cov_x *= np.eye(n_cols)
                if np.linalg.matrix_rank(cov_x) < n_cols:
                    cov_x += 0.5 * np.diag(cov_x) * np.eye(n_cols)
                else:
                    inv_cov_x = np.linalg.inv(cov_x)
                    break
            else:
                # if attempt 20 didn't work, the for loop was never been broken
                # therefor we'll enter the "else" part
                # and we have to set the covariance matrix to the identity
                # matrix
                inv_cov_x = np.eye(n_cols)
        inv_cov_x = inv_cov_x.astype(np.float32)
        #
        # Calculate the distances
        #

        # Placeholder for the matched outcomes
        np_match_y = np.empty((n_observations, no_of_treats), dtype=np.float32)

        # Allow for x_diff, its matrix product and elementwise product, as well
        # as distances, the tie mask and its conversion for outcome averaging.
        # Prognostic scores are float64, whereas raw covariates are float32.
        distance_itemsize = np.dtype(np.result_type(np_x.dtype, inv_cov_x.dtype)).itemsize
        mean_itemsize = np.dtype(np.result_type(np.bool_, np_y.dtype)).itemsize
        bytes_per_pair = (np_x.shape[1] * (np_x.dtype.itemsize + 2 * distance_itemsize)
                          + distance_itemsize + np.dtype(np.bool_).itemsize + mean_itemsize
                          )
        # Per-row minima, counts, averaged outcomes and division results.
        row_overhead = 4 * max(distance_itemsize, mean_itemsize, np.dtype(np.intp).itemsize)
        budget_bytes = int(0.8 * use_n_gb_memory * 1024**3)

        # Loop over the treatment groups
        for i_treat, i_value in enumerate(d_values):

            # mask the treatment group
            mask = np.isclose(np_d, i_value, atol=zero_tol, rtol=zero_tol).squeeze()

            # set the result
            np_match_y[:, i_treat] = np_y.squeeze()

            # get the masked values
            temp_np_x = np_x[mask, :]
            temp_np_control = np_x[~mask, :]
            temp_np_y = np_y[mask, :]
            control_idx = np.flatnonzero(~mask)

            # Bound temporary storage per query row, retaining at least one row.
            bytes_per_row = len(temp_np_x) * bytes_per_pair + row_overhead
            chunk_size = max(1, min(len(temp_np_control), budget_bytes // bytes_per_row))

            donors = None
            # Budget double-precision coordinates, the tree and its two neighbours per query.
            tree_bytes = n_observations * (32 * n_cols + 128)
            if tree_bytes <= budget_bytes and np.all(np.isfinite(temp_np_y)):
                donors = indexed_nearest_donors(temp_np_x, temp_np_control, inv_cov_x, zero_tol)
            for i_chunk in range(0, len(temp_np_control), chunk_size):
                batch = slice(i_chunk, i_chunk + chunk_size)
                queries = temp_np_control[batch]
                if donors is not None:
                    matches = donors[batch]
                    known = matches >= 0
                    if known.all():
                        np_match_y[control_idx[batch], i_treat] = 0.0 + temp_np_y[matches, 0]
                        continue
                    if known.any():
                        queries = queries[~known]

                x_diff = temp_np_x[None, :, :] - queries[:, None, :]
                dist = np.sum((x_diff @ inv_cov_x) * x_diff, axis=2)
                del x_diff
                is_min_dist = dist <= (dist.min(axis=1, keepdims=True) + zero_tol)
                del dist
                if donors is not None and known.any():
                    # Preserve the original matrix shape and donor order in the float32 mean.
                    full_mask = np.zeros((len(matches), len(temp_np_x)), dtype=bool)
                    full_mask[known, matches[known]] = True
                    full_mask[~known] = is_min_dist
                    is_min_dist = full_mask
                    del full_mask

                # n_element for the mean
                n_min = is_min_dist.sum(axis=1)

                # calculate the mean
                np_match_y[control_idx[i_chunk: i_chunk + chunk_size], i_treat] = (
                    (is_min_dist @ temp_np_y).squeeze() / n_min
                    )  # type: ignore
                del is_min_dist, n_min

            del temp_np_x, temp_np_control, temp_np_y, control_idx

        if match_origin:
            np_match_y = np_match_y.astype(np.float64) + match_origin
    else:
        np_match_y = np.zeros((n_observations, no_of_treats))

    # Create the names of the new columns
    match_y_names = [f"{y_tree_name[0]}_NN_{d}" for d in d_values]

    return pd.DataFrame(data=np_match_y, columns=match_y_names, index=df.index,), txt


def check_forest_treatment_codes(d_dat: NDArray[Any], *,
                                 no_of_treat: int,
                                 d_values: list[int | float] | NDArray[Any],
                                 zero_tol: float,
                                 ) -> None:
    """Check that forest splitting receives zero-based discrete treatment codes."""
    d_flat = np.asarray(d_dat).reshape(-1)

    if not np.all(np.isfinite(d_flat)):
        raise ValueError('Treatment variable contains NaN or infinite values.')

    d_int = d_flat.astype(np.int64, copy=False)

    if not np.all(np.isclose(d_flat, d_int, atol=zero_tol, rtol=zero_tol)):
        raise ValueError('Forest splitting expects discrete treatment codes to be integer-valued. '
                         f'Observed treatment values are {np.unique(d_flat).tolist()}.'
                         )
    expected = np.arange(no_of_treat, dtype=np.int64)
    observed = np.unique(d_int)

    if not np.array_equal(observed, expected):
        raise ValueError('Forest splitting expects drecoded internal treatment labels 0, ..., '
                         f'no_of_treat - 1. Expected {expected.tolist()}, '
                         f'observed {observed.tolist()}, gen_cfg.d_values is {list(d_values)}. '
                         'This indicates that the treatment was not recoded before forest building.'
                         )
