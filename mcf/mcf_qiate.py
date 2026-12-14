"""
Created on Fri Oct 11 14:13:30 2024.

@author: MLechner

Contains additional functions needed for computing the QIATE.

@author: MLechner
-*- coding: utf-8 -*-
"""

from collections.abc import Iterator
from dataclasses import dataclass
from os import remove
from pathlib import Path
from textwrap import fill
from typing import Any, TYPE_CHECKING
import warnings

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
try:
    import ray
except (ImportError, OSError):
    ray = None
import pandas as pd
from scipy.stats import norm, rankdata
from scipy.interpolate import PchipInterpolator
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from mcf import mcf_ate
from mcf import mcf_estimation as mcf_est
from mcf import mcf_general_sys as mcf_sys
from mcf import mcf_print_stats as mcf_ps
from mcf import mcf_version_inference as mcf_vi
from mcf import mcfoptp_parallel_backend_ray_classical as mcf_ray
from mcf.mcf_estimation_generic import bandwidth_nw_rule_of_thumb
from mcf.mcf_estimation_generic import kernel_proc
from mcf.mcf_general import (bound_norm_weights, bound_norm_weights_not_one, progress_clean_memory,
                             tqdm_setup,
                             )
from mcf.mcfoptp_parallel_backend_forest_executor import (forest_executor_with_shared,
                                                          map_task_batches,
                                                          )
from mcf.mcfoptp_parallel_backends_base import TaskSpec

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, IntCfg
    from mcf.mcf_init_predict import PCfg


type QiateVariances = NDArray[Any] | list[mcf_vi.VersionVariance]


type QiateWeights = tuple[NDArray[np.floating], NDArray[np.floating]]
type QiatePotentials = tuple[NDArray[np.floating], NDArray[np.floating] | mcf_vi.VersionVariance]
type QiateLevelWeights = tuple[QiatePotentials | None, NDArray[np.floating]]
type QuantileGroup = tuple[tuple[int, float], ...]
type QiateResult = tuple[int, QiatePotentials, QiatePotentials | None, QiatePotentials | None]


@dataclass
class QiateData:
    """Read-only prediction inputs shared by quantile workers."""

    y: NDArray[Any]
    clusters: NDArray[Any] | None
    w_train: NDArray[Any] | None
    d_pred: NDArray[Any] | None
    w_pred: NDArray[Any] | None
    weights: Any
    ranks: NDArray[np.floating]
    comparisons: dict
    bandwidth: float | None
    kernel: str | None
    gen_cfg: 'GenCfg'
    int_cfg: 'IntCfg'
    p_cfg: 'PCfg'
    iv: bool


def qiate_est(mcf_: 'ModifiedCausalForest',
              data_df: pd.DataFrame,
              weights_dic: dict,
              y_pot: NDArray[Any], *,
              y_pot_var: mcf_vi.Variance = None,
              with_output: bool = True,
              iv: bool = False,
              ) -> tuple[NDArray[Any], QiateVariances, NDArray[Any] | None, QiateVariances | None,
                         NDArray[Any] | None, QiateVariances | None, dict, str]:
    """Estimate QIATEs and their standard errors."""
    gen_cfg, int_cfg = mcf_.gen_cfg, mcf_.int_cfg
    p_cfg, var_cfg = mcf_.p_cfg, mcf_.var_cfg
    output_yes = gen_cfg.with_output and gen_cfg.verbose and with_output
    use_tqdm, output_clean = tqdm_setup(tqdm, output_yes)

    if gen_cfg.with_output and gen_cfg.verbose and with_output:
        print('\nComputing QIATE')

    if gen_cfg.d_type == 'continuous':
        raise NotImplementedError('QIATE only implemented for discrete treatments. Maybe (!) '
                                  'support for continuous treatments will be added in the future.'
                                  )
    y_dat, weights_all, w_dat, cl_dat = assign_data(weights_dic, gen_cfg, p_cfg)
    d_p, _, w_p, _ = mcf_ate.get_data_for_final_ate_estimation(data_df,
                                                               gen_cfg, p_cfg, var_cfg,
                                                               ate=False, need_count=False,
                                                               )
    no_of_out = len(var_cfg.y_name)

    no_of_treat = gen_cfg.no_of_treat
    treat_comp_label = get_comparison_labels(no_of_treat, gen_cfg.d_values)

    # Define dictionary that relates the respective treatment comparison and
    # outcome variable to the order for this particular IATE (
    # & get that quantile data)
    iate_q_np, iate_q_key_dic = get_iate_order(y_pot, y_pot_var, no_of_treat, no_of_out, p_cfg)
    if p_cfg.qiate_smooth:
        bandwidth_nw, kernel_nw = get_nadarya_watson_parameters(iate_q_np[:, 0, 0],
                                                                p_cfg.qiate_smooth_bandwidth,
                                                                zero_tol=int_cfg.zero_tol,
                                                                )
    else:
        bandwidth_nw = kernel_nw = None

    # Initialize q-variables, comparison specific potential outcomes, weights
    q_values = p_cfg.qiate_quantiles
    no_of_q_values = len(q_values)
    (y_pot, y_pot_var, y_pot_mmed, y_pot_mmed_var, y_pot_mopp, y_pot_mopp_var
     ) = initialise_pot_qiate(no_of_q_values, len(iate_q_key_dic), no_of_out)
    if p_cfg.cluster_std and p_cfg.qiate_se:
        # Each quantile worker returns the marginal variances and its paired contrasts.
        y_pot_var = list(y_pot_var)
        y_pot_mmed_var = list(y_pot_mmed_var)
        y_pot_mopp_var = list(y_pot_mopp_var)
    # Optimisations concerning the use of the weights matrix and ray.
    files_to_delete, _, weights_all, maxworkers, txt = optimize_initialize_mp_qiate(weights_all,
                                                                                    gen_cfg,
                                                                                    int_cfg,
                                                                                    with_output
                                                                                    )
    # Construct each quantile's forest weights once. Reflected quantiles share one worker.
    data = QiateData(y_dat, cl_dat, w_dat, d_p, w_p, weights_all, iate_q_np, iate_q_key_dic,
                     bandwidth_nw, kernel_nw, gen_cfg, int_cfg, p_cfg, iv)
    median = None
    if p_cfg.qiate_m_mqiate:
        includes_median = np.any(np.isclose(q_values, 0.5, rtol=0, atol=np.finfo(float).eps))
        median = qiate_level_weights(0.5, data, compute_level=bool(includes_median))
    if median is None:
        y_pot_mmed = y_pot_mmed_var = None
    if not p_cfg.qiate_m_opp:
        y_pot_mopp = y_pot_mopp_var = None

    groups = qiate_groups(q_values, p_cfg.qiate_m_opp)
    batches = qiate_results(groups, data, median, maxworkers)
    if use_tqdm:
        batches = tqdm(batches, total=len(groups), desc='QIATE')
    for count, batch in enumerate(batches, 1):
        for idx, level, minus_median, minus_opposite in batch:
            y_pot[idx], y_pot_var[idx] = level
            if minus_median is not None:
                y_pot_mmed[idx], y_pot_mmed_var[idx] = minus_median
            if minus_opposite is not None:
                y_pot_mopp[idx], y_pot_mopp_var[idx] = minus_opposite
        if maxworkers > 1:
            progress_clean_memory(output=output_clean, current_idx=count, total=len(groups))

    if files_to_delete:  # delete temporary files
        for file in files_to_delete:
            remove(file)

    qiate_est_dic = {'d_values': gen_cfg.d_values,
                     'no_of_out': no_of_out,
                     'var_cfg': var_cfg,
                     'q_values': q_values,
                     'ref_pop_lab': 'All',
                     'iate_q_key_dic': iate_q_key_dic,
                     'p_cfg': p_cfg,
                     'treat_comp_label': treat_comp_label
                     }
    return (y_pot, y_pot_var, y_pot_mmed, y_pot_mmed_var, y_pot_mopp, y_pot_mopp_var, qiate_est_dic,
            txt
            )


def qiate_groups(q_values: NDArray[np.floating], opposite: bool) -> list[QuantileGroup]:
    """Pair each requested quantile with its reflection when a contrast requires it."""
    if not opposite:
        return [((i, q),) for i, q in enumerate(q_values)]
    groups = []
    paired = set()
    for i, q in enumerate(q_values):
        if i in paired:
            continue
        # Public quantile grids are symmetric. Allow roundoff in q + (1 - q).
        j = len(q_values) - 1 - i
        if not np.isclose(q_values[j], 1 - q, rtol=0, atol=4 * np.finfo(float).eps):
            raise ValueError('Opposite-quantile comparisons require a symmetric quantile grid.')
        paired.add(j)
        groups.append(((i, q),) if i == j else ((i, q), (j, q_values[j])))
    return groups


def qiate_results(groups: list[QuantileGroup], data: QiateData,
                  median: QiateLevelWeights | None, maxworkers: int) -> Iterator[list[QiateResult]]:
    """Run the same quantile calculations in serial or on the configured parallel backend."""
    # Expose arrays individually to backends that share large arrays through memory maps.
    inputs = vars(data)
    if maxworkers == 1:
        for group in groups:
            yield qiate_group(group, inputs, median)
    elif data.int_cfg.mp_use_old_ray:
        data_ref, median_ref = mcf_ray.ray_put_all(inputs, median)
        pending = [ray_qiate_mp.remote(group, data_ref, median_ref) for group in groups]
        while pending:
            finished, pending = ray.wait(pending, num_returns=1)
            yield ray.get(finished[0])
    else:
        with forest_executor_with_shared(int_cfg=data.int_cfg, maxworkers=maxworkers,
                                         shared_obj=inputs, shared_name='qiate_data',
                                         ray_err_txt='Ray does not start in QIATE estimation.',
                                         fail_txt='Failed to make executor in QIATE estimation.'
                                         ) as (executor, data_handle, maxworkers):
            median_handle = (executor.put_shared(median, name='qiate_median')
                             if median is not None else None)
            tasks = [TaskSpec(func=qiate_group, args=(group, data_handle, median_handle),
                              name=f'qiate_{group[0][0]}') for group in groups]
            yield from map_task_batches(executor=executor, tasks=tasks, int_cfg=data.int_cfg,
                                        maxworkers=maxworkers,
                                        min_worker_waves=4 if data.int_cfg.mp_backend == 'joblib'
                                        else 1)


def qiate_group(group: QuantileGroup, inputs: dict[str, Any],
                median: QiateLevelWeights | None) -> list[QiateResult]:
    """Estimate levels and requested comparisons from one set of weights per quantile."""
    data = QiateData(**inputs)
    levels = [median if median is not None and abs(q - 0.5) <= np.finfo(float).eps
              else qiate_level_weights(q, data) for _, q in group]
    results = []
    for pos, (idx, _) in enumerate(group):
        level, uncapped = levels[pos]
        minus_median = (qiate_potentials(uncapped, data, reference=median[1])
                        if median is not None else None)
        minus_opposite = (qiate_potentials(uncapped, data, reference=levels[-1 - pos][1])
                          if data.p_cfg.qiate_m_opp else None)
        results.append((idx, level, minus_median, minus_opposite))
    return results


ray_qiate_mp = ray.remote(qiate_group) if ray is not None else None


def qiate_level_weights(quantile: float, data: QiateData, *,
                        compute_level: bool = True) -> QiateLevelWeights:
    """Evaluate the level immediately and retain only uncapped weights for contrasts."""
    capped, uncapped = qiate_weights(quantile, data, cap_weights=compute_level)
    level = qiate_potentials(capped, data) if compute_level else None
    return level, uncapped


def qiate_weights(q_value: float, data: QiateData, *, cap_weights: bool = True) -> QiateWeights:
    """Aggregate and normalise donor weights for each comparison, treatment arm and outcome."""
    gen_cfg, int_cfg, p_cfg = data.gen_cfg, data.int_cfg, data.p_cfg
    no_of_comp, no_of_out = len(data.comparisons), data.y.shape[1]
    shape = (no_of_comp, 2, len(data.y), no_of_out)
    uncapped = np.zeros(shape)
    capped = np.empty_like(uncapped) if cap_weights and p_cfg.max_weight_share < 1 else uncapped
    forest = data.weights
    if ray is not None and isinstance(forest, ray.ObjectRef):
        forest = ray.get(forest)
    if int_cfg.weight_as_sparse:
        forest = [matrix.tocsr(copy=False) for matrix in forest]
    kernel = 1 if data.kernel == 'epanechikov' else 2
    if p_cfg.choice_based_sampling:
        if data.d_pred is None:
            raise ValueError('Choice-based sampling requires prediction treatments d_p.')
        main_d = np.asarray(data.d_pred).reshape(len(data.d_pred), -1)[:, 0]

    for outcome in range(no_of_out):
        for comp, first, second in data.comparisons.values():
            selected, factors = qiate_rank_selection(data.ranks[:, comp, outcome], q_value,
                                                     data.bandwidth, kernel, int_cfg.zero_tol)
            if gen_cfg.weighted:
                sample_weights = data.w_pred[selected].reshape(-1)
            if p_cfg.choice_based_sampling:
                # Prediction treatments have already been encoded in gen_cfg.d_values.
                positions = np.searchsorted(gen_cfg.d_values, main_d[selected])
                if (np.any(positions >= gen_cfg.no_of_treat)
                        or not np.array_equal(np.asarray(gen_cfg.d_values)[positions],
                                              main_d[selected])):
                    raise ValueError('Prediction treatments do not match the fitted treatments.')
                choice_probs = np.asarray(p_cfg.choice_based_probs)[positions]

            for arm, treatment in enumerate((first, second)):
                row = uncapped[comp, arm, :, outcome]
                if int_cfg.weight_as_sparse:
                    matrix = forest[treatment]
                for i, pred_idx in enumerate(selected):
                    if int_cfg.weight_as_sparse:
                        # These views are read-only here, including for shared worker inputs.
                        start, stop = matrix.indptr[pred_idx], matrix.indptr[pred_idx + 1]
                        idx, weights = matrix.indices[start:stop], matrix.data[start:stop]
                    else:
                        idx, weights = forest[pred_idx][treatment]
                    if gen_cfg.weighted:
                        weights = weights * data.w_train[idx].reshape(-1)
                    total = np.sum(weights)
                    if (abs(total) > int_cfg.zero_tol
                            and not 1-int_cfg.sum_tol < total < 1+int_cfg.sum_tol):
                        weights = weights / total
                    if gen_cfg.weighted:
                        weights = weights * sample_weights[i]
                    weights = weights * factors[i]
                    if p_cfg.choice_based_sampling:
                        weights = weights * choice_probs[i]
                    row[idx] += weights

    totals = np.sum(uncapped, axis=2)
    for comp, arm, outcome in np.ndindex(totals.shape):
        row = uncapped[comp, arm, :, outcome]
        total = totals[comp, arm, outcome]
        if total > int_cfg.sum_tol and not 1-int_cfg.sum_tol < total < 1+int_cfg.sum_tol:
            row /= total
        if capped is not uncapped:
            if data.iv:
                limited, _, _ = bound_norm_weights_not_one(row, p_cfg.max_weight_share,
                                                           zero_tol=int_cfg.zero_tol,
                                                           sum_tol=int_cfg.sum_tol)
            else:
                limited, _, _ = bound_norm_weights(row, max_weight_share=p_cfg.max_weight_share,
                                                   zero_tol=int_cfg.zero_tol,
                                                   sum_tol=int_cfg.sum_tol)
            capped[comp, arm, :, outcome] = limited
    return capped, uncapped


def qiate_potentials(weights: NDArray[np.floating], data: QiateData, *,
                     reference: NDArray[np.floating] | None = None) -> QiatePotentials:
    """Evaluate one quantile or its difference from a reference on the same donor rows."""
    p_cfg, int_cfg = data.p_cfg, data.int_cfg
    potentials = np.empty((weights.shape[0], 2, data.y.shape[1]))
    variances = np.zeros_like(potentials)
    for comp, arm, outcome in np.ndindex(potentials.shape):
        row = weights[comp, arm, :, outcome]
        reference_row = None
        if reference is not None:
            reference_row = reference[comp, arm, :, outcome]
            row = row - reference_row
        point, variance, _ = mcf_est.weight_var(
            row, data.y[:, outcome], data.clusters, p_cfg,
            normalize=reference is None and not data.iv,
            w_reference=None if data.iv else reference_row, unit_reference=True,
            bootstrap=p_cfg.se_boot_qiate, keep_all=int_cfg.keep_w0, se_yes=p_cfg.qiate_se,
            zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol)
        potentials[comp, arm, outcome] = point
        if p_cfg.qiate_se:
            variances[comp, arm, outcome] = variance

    if data.clusters is not None and p_cfg.qiate_se:
        variances = qiate_cluster_variance(variances, weights, data.y,
                                           mcf_vi.cluster_index(data.clusters), p_cfg, int_cfg,
                                           reference=reference, iv=data.iv)
    return potentials, variances


def qiate_cluster_variance(marginals: NDArray[np.floating],
                           weights: NDArray[np.floating],
                           outcomes: NDArray[np.floating],
                           clusters: mcf_vi.ClusterIndex,
                           p_cfg: 'PCfg',
                           int_cfg: 'IntCfg', *,
                           reference: NDArray[np.floating] | None = None,
                           iv: bool = False,
                           ) -> mcf_vi.VersionVariance:
    """Match the two arms within clusters using each outcome's own quantile weights."""
    result = mcf_vi.wrap(marginals, True)
    for out_idx in range(outcomes.shape[1]):
        out = slice(out_idx, out_idx + 1)
        pair = mcf_vi.cluster_variance(
            marginals[:, :, out], weights[:, :, :, out_idx], outcomes[:, out], clusters, p_cfg,
            reference=None if reference is None else reference[:, :, :, out_idx],
            bootstrap=p_cfg.se_boot_qiate, keep_all=int_cfg.keep_w0,
            zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol, normalize=not iv)
        mcf_vi.assign(result, (slice(None), slice(None), out), pair)
    return result


def qiate_rank_selection(ranks: NDArray[np.floating], quantile: float | np.floating,
                         bandwidth: float | np.floating | None, kernel: int,
                         zero_tol: float) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
    """Select prediction rows for one outcome and comparison, in their original order."""
    distance = ranks - np.quantile(ranks, quantile)
    if bandwidth is not None:
        weights = kernel_proc(distance / bandwidth, kernel)
        selected = np.flatnonzero(weights > zero_tol)
        if selected.size:
            weights = weights[selected]
            return selected, weights / np.sum(weights) * len(weights)

    # Select every tie at the closest rank, using the lower rank for equidistant values.
    distance = np.abs(distance)
    closest = np.min(ranks[distance == np.min(distance)])
    selected = np.flatnonzero(ranks == closest)
    weights = np.ones(len(selected))
    return selected, weights / np.sum(weights) * len(weights)


def get_w_rel_q(iate_q_np: NDArray[Any],
                iate_q_key_dic: dict,
                q_val: float | np.floating,
                weights_all_ref: Any, *,
                no_of_outcomes: int = 1,
                bandwidth: float | np.floating | None = 1,
                kernel_str: str | None = 'epanechikov',
                w_is_csr: bool = False,
                zero_tol: float = 1e-10,
                ) -> tuple[list[list[Any]],
                           list[list[NDArray[np.bool_]]],
                           list[list[NDArray[Any]]]
                           ]:
    """Return selected forest rows, masks and kernel weights for each comparison and outcome."""
    # Get neighbouring observation (comparison specific)
    no_of_comparisons = len(iate_q_key_dic)
    weights = [[None for _ in range(no_of_outcomes)] for _ in range(no_of_comparisons)]
    w_q = [[None for _ in range(no_of_outcomes)] for _ in range(no_of_comparisons)]
    relevant_data = [[None for _ in range(no_of_outcomes)] for _ in range(no_of_comparisons)]

    if ray is not None and isinstance(weights_all_ref, ray.ObjectRef):
        weights_all = ray.get(weights_all_ref)
    else:
        weights_all = weights_all_ref

    kernel = 1 if kernel_str == 'epanechikov' else 2

    for value in iate_q_key_dic.values():   # Treatment comparisons
        for out_idx in range(no_of_outcomes):
            order_dat = iate_q_np[:, value[0], out_idx]
            selected, factors = qiate_rank_selection(order_dat, q_val, bandwidth, kernel, zero_tol)
            if w_is_csr:
                weights[value[0]][out_idx] = [weights_all[t_idx][selected, :]
                                              for t_idx in value[1:]]
            else:
                weights[value[0]][out_idx] = [[weights_all[i][t_idx] for t_idx in value[1:]]
                                              for i in selected]
            mask = np.zeros(len(order_dat), dtype=bool)
            mask[selected] = True
            w_q[value[0]][out_idx] = factors
            relevant_data[value[0]][out_idx] = mask

    return weights, relevant_data, w_q


def initialise_pot_qiate(no_of_qval: int,
                         no_of_comparisons: int,
                         no_of_out: int
                         ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any],
                                    NDArray[Any], NDArray[Any],
                                    ]:
    """Initialise variables that store the potential outcomes."""
    y_pot = np.empty((no_of_qval, no_of_comparisons, 2, no_of_out))
    y_pot_var = np.zeros_like(y_pot)
    y_pot_mmed = np.empty_like(y_pot)
    y_pot_mmed_var = np.zeros_like(y_pot)
    y_pot_mopp = np.empty_like(y_pot)
    y_pot_mopp_var = np.zeros_like(y_pot)

    return y_pot, y_pot_var, y_pot_mmed, y_pot_mmed_var, y_pot_mopp, y_pot_mopp_var


def get_nadarya_watson_parameters(x_dat: NDArray[Any],
                                  qiate_smooth_bandwidth: float,
                                  zero_tol: float = 1e-10,
                                  ) -> tuple[np.floating | float, str]:
    """Smoothing parameters in Nadaraya-Watson estimation."""
    kernel = 'epanechikov'
    bandwidth = bandwidth_nw_rule_of_thumb(x_dat, kernel=1, zero_tol=zero_tol)
    bandwidth *= qiate_smooth_bandwidth

    return bandwidth, kernel


def optimize_initialize_mp_qiate(weights_all: Any,
                                 gen_cfg: 'GenCfg',
                                 int_cfg: 'IntCfg',
                                 with_output: bool,
                                 ) -> tuple[set, None, Any, int, str]:
    """Define multiprocession and initialize ray (if used)."""
    files_to_delete, save_w_file = set(), None
    txt = ''
    weights_all2 = weights_all

    if gen_cfg.mp_parallel < 1.5:
        maxworkers = 1
    else:
        if gen_cfg.mp_automatic:
            maxworkers = mcf_sys.find_no_of_workers(gen_cfg.mp_parallel, gen_cfg.sys_share / 2,
                                                    zero_tol=int_cfg.zero_tol,
                                                    )
        else:
            maxworkers = gen_cfg.mp_parallel
        if weights_all2 is None:
            maxworkers = round(maxworkers / 2)
        if not maxworkers > 0:
            maxworkers = 1

    if gen_cfg.with_output and gen_cfg.verbose and with_output:
        print('Number of parallel processes (QIATE): ', maxworkers, flush=True)

    if maxworkers > 1 and int_cfg.mp_use_old_ray:
        if ray is None or ray_qiate_mp is None:
            raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                              'Install ray or use the new backend with mp_use_old_ray=False.'
                              )

        if not ray.is_initialized():
            ray_is_running, maxworkers = mcf_ray.init_ray_with_fallback(
                maxworkers, gen_cfg,
                mem_object_store=int_cfg.mem_object_store_3,
                mem_object_store_2=int_cfg.mem_object_store_2,
                ray_err_txt='Ray does not start up in QIATE estimation.',
                )
        else:
            ray_is_running = True

        if ray_is_running:
            mcf_ray.print_object_store(gen_cfg, int_cfg.mem_object_store_3)
            weights_all_ref = mcf_ray.ray_put_all(weights_all)
        else:
            maxworkers = 1
            weights_all_ref = weights_all
    else:
        weights_all_ref = weights_all

    return files_to_delete, save_w_file, weights_all_ref, maxworkers, txt


def assign_data(weights_dic: dict,
                gen_cfg: 'GenCfg',
                p_cfg: dict,
                ) -> tuple[NDArray[Any], Any, NDArray[Any] | None, NDArray[Any] | None]:
    """Assign variables from weights_dic dictionary."""
    y_dat = weights_dic['y_dat_np']
    weights_all = weights_dic['weights']
    w_dat = weights_dic['w_dat_np'] if gen_cfg.weighted else None
    cl_dat = weights_dic['cl_dat_np'] if p_cfg.cluster_std else None

    return y_dat, weights_all, w_dat, cl_dat


def get_comparison_labels(no_of_treat: int,
                          d_values: (list[np.floating | np.integer | int | float]
                                     | NDArray[np.floating | np.integer]),
                          ) -> list[str]:
    """Compute labels for treatment comparisons."""
    jdx = 0
    treat_comp_label = [None for _ in range(round(no_of_treat * (no_of_treat - 1) / 2))]
    for t1_idx, t1_lab in enumerate(d_values):
        for t2_idx in range(t1_idx+1, no_of_treat):
            treat_comp_label[jdx] = str(d_values[t2_idx]) + 'vs' + str(t1_lab)
            jdx += 1

    return treat_comp_label


def get_iate_order(y_pot: NDArray[Any],
                   y_pot_var: mcf_vi.Variance,
                   no_of_treat: int,
                   no_of_out: int,
                   p_cfg: 'PCfg',
                   ) -> tuple[NDArray[Any], dict]:
    """Compute the position for IATE and also a key to find it later."""
    if p_cfg.qiate_bias_adjust and y_pot_var is None:
        raise ValueError('QIATE rank adjustment requires IATE standard errors.')
    obs = len(y_pot)
    quantile_key_dic = {}
    quantile_np = np.empty((obs, round(no_of_treat * (no_of_treat - 1) / 2), no_of_out))

    running_idx = 0
    for t1_idx in range(no_of_treat - 1):
        str1 = str(t1_idx) + '_'
        for t2_idx in range(t1_idx + 1, no_of_treat):
            key_str = str1 + str(t2_idx)
            for o_idx in range(no_of_out):
                iate = y_pot[:, t2_idx, o_idx] - y_pot[:, t1_idx, o_idx]
                ranks = rankdata(iate, method='average', nan_policy='raise')
                quantile_np[:, running_idx, o_idx] = (ranks - 0.5) / obs

                if p_cfg.qiate_bias_adjust:
                    variance = mcf_vi.take(y_pot_var, (slice(None), slice(None), o_idx))
                    iate_var = mcf_vi.pair_variance(variance, t1_idx, t2_idx, axis=1)
                    if np.any(iate_var < 0):
                        raise ValueError('QIATE rank adjustment requires nonnegative variances.')
                    iate_se = np.sqrt(iate_var)
                    quantile_np[:, running_idx, o_idx] = bias_adjust_qiate(
                        quantile_np[:, running_idx, o_idx], iate, iate_se,
                        draws=p_cfg.qiate_bias_adjust_draws,
                        simex=False
                        )
                quantile_key_dic[key_str] = (running_idx, t1_idx, t2_idx, )
            running_idx += 1

    return quantile_np, quantile_key_dic


def bias_adjust_qiate(iate_quantile_np: NDArray[Any],
                      iate_np: NDArray[Any],
                      iate_se_np: NDArray[Any],
                      draws: int = 100,
                      simex: bool = False,
                      ) -> NDArray[Any]:
    """Compute bias adjustment."""
    OLD_SIMULATION = False                          # pylint: disable=C0103

    obs = iate_quantile_np.shape[0]
    rng_qiate = np.random.default_rng(seed=125435)

    if simex:
        est_error_simul_np = rng_qiate.normal(loc=0, scale=1, size=(obs, draws))
        grid = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5,)
        len_grid = len(grid)
        iate_simul_rank = np.empty((len(iate_np), len_grid, draws))

        for g_idx, noise_level in enumerate(grid):
            iate_est_simul = iate_np.reshape(-1, 1) + est_error_simul_np * np.sqrt(noise_level)
            for h in range(draws):
                iate_simul_rank[:, g_idx, h] = iate_est_simul[:, h].argsort(
                    axis=0).argsort(axis=0) + 0.5  # .reshape(-1)

        iate_simul_rank_mean = np.mean(iate_simul_rank, axis=-1)
        iate_rank_np = iate_quantile_np * obs

        rank_iate_adj_np = simex_diff_rank_adjustment(iate_rank_np, iate_se_np,
                                                      iate_simul_rank_mean, grid
                                                      )
        iate_quantile_adj_np = np.clip(rank_iate_adj_np / obs, 0, 1)

    elif OLD_SIMULATION:
        est_error_simul_np = rng_qiate.normal(loc=0, scale=1, size=(obs, draws))
        iate_simul_rank = np.empty_like(est_error_simul_np)   # OBS x DRAWS
        iate_est_simul = iate_np.reshape(-1, 1) + est_error_simul_np
        for h in range(est_error_simul_np.shape[1]):
            iate_simul_rank[:, h] = iate_est_simul[:, h].argsort(
                axis=0).argsort(axis=0).reshape(-1) + 0.5

        iate_simul_rank_mean = np.mean(iate_simul_rank, axis=1).reshape(-1, 1)

        for h in range(est_error_simul_np.shape[1]):
            iate_simul_rank[:, h] = iate_est_simul[:, h].argsort(
                axis=0).argsort(axis=0).reshape(-1) + 0.5
        iate_simul_rank_mean = np.mean(iate_simul_rank, axis=1).reshape(-1, 1)
        iate_quantile_adj_np = np.clip(
            delta_quantile_adjustment(iate_quantile_np, iate_simul_rank_mean / obs),
            0, 1
            )
    else:
        iate_bias_adjust_np = bias_adjust_value(iate_np, iate_quantile_np, iate_se_np,)
        iate_quantile_adj_np = switch_ranks(iate_bias_adjust_np, iate_np)

    return iate_quantile_adj_np


def bias_adjust_value(iate_np: NDArray[Any],
                      iate_quantile_np: NDArray[Any],
                      iate_se_np: NDArray[Any],
                      tolerance_0_1: float | np.floating = 1e-10,
                      ) -> NDArray[Any]:
    """Subtract the normal-quantile displacement at each IATE's observed rank."""
    if not np.isfinite(iate_se_np).all() or np.any(iate_se_np < 0):
        raise ValueError('QIATE rank adjustment requires finite, nonnegative IATE standard errors.')
    quantiles = np.clip(iate_quantile_np, tolerance_0_1, 1 - tolerance_0_1)
    return iate_np - iate_se_np * norm.ppf(quantiles)


def switch_ranks(iate_bias_adjust_np: NDArray[Any],
                 iate_np: NDArray[Any],
                 ) -> NDArray[Any]:
    """Locate original IATEs in the corrected distribution, assigning half mass to ties."""
    corrected = np.sort(iate_bias_adjust_np)
    below = np.searchsorted(corrected, iate_np, side='left')
    below_or_equal = np.searchsorted(corrected, iate_np, side='right')
    return (below + below_or_equal) / (2 * len(corrected))


def simex_diff_rank_adjustment(iate_est_rank: NDArray[Any],
                               iate_est_se: NDArray[Any] | None,
                               iate_simul_rank: NDArray[Any],
                               grid: list[float | np.floating],
                               ) -> NDArray[Any]:
    """Adjust ranks by regression."""
    x_dim = 6

    x_var = np.empty((len(iate_est_rank), x_dim, len(grid)))
    y_var = np.empty((len(iate_est_rank), len(grid),))
    ones = np.ones(len(iate_est_rank))

    for gidx, noise_level in enumerate(grid):
        y_var[:, gidx] = iate_est_rank - iate_simul_rank[:, gidx]
        x_var[:, :, gidx] = make_x_simex_diff(x_dim, ones, iate_est_se, noise_level)

    x_var_pred = make_x_simex_diff(x_dim, ones, iate_est_se, -1)

    x_list = [x_var[:, :, gidx] for gidx, _ in enumerate(grid)]
    x_varf = np.concatenate(x_list, axis=0)

    y_list = [y_var[:, gidx] for gidx, _ in enumerate(grid)]
    y_varf = np.concatenate(y_list, axis=0)
    # Does OLS make sense for a difference in rank regression?
    beta = np.linalg.solve(x_varf.T @ x_varf, x_varf.T @ y_varf)

    delta = x_var_pred @ beta

    rank_adjusted = iate_est_rank - delta

    return rank_adjusted


def make_x_simex_diff(x_dim: int,
                      ones: NDArray[Any],
                      iate_est_se: NDArray[Any],
                      noise_level: float | np.floating,
                      ) -> NDArray[Any]:
    """Make matrices with independent variables."""
    x_var = np.zeros((len(iate_est_se), x_dim))
    x_var[:, 0] = ones
    x_var[:, 1] = noise_level
    if x_dim > 2:
        x_var[:, 2] = noise_level ** 2
    if x_dim > 3:
        x_var[:, 3] = iate_est_se * noise_level
    if x_dim > 4:
        x_var[:, 4] = iate_est_se * (noise_level ** 2)
    if x_dim > 5:
        x_var[:, 5] = (iate_est_se * noise_level) ** 2

    return x_var


def delta_quantile_adjustment(est_q: NDArray[Any],
                              simul_q: NDArray[Any]
                              ) -> NDArray[Any]:
    """Compute adjusted quantile positions of estimated IATEs."""
    delta = simul_q - est_q.reshape(-1, 1)
    new_quantil = est_q.reshape(-1, 1) - delta

    return new_quantil.reshape(-1)


def qiate_effects_print(mcf_: 'ModifiedCausalForest',
                        effect_dic: dict,
                        effect_m_med_dic: dict | None,
                        effect_m_opp_dic: dict | None,
                        qiate_est_dic: dict, *,
                        special_txt: str | None = None
                        ) -> tuple[NDArray[Any], NDArray[Any] | None,
                                   NDArray[Any] | None, NDArray[Any] | None,
                                   NDArray[Any] | None, NDArray[Any] | None,
                                   list[Path]]:
    """Compute QIATE results, print statistics, and generate figures."""
    continuous = False
    p_cfg, int_cfg, gen_cfg = mcf_.p_cfg, mcf_.int_cfg, mcf_.gen_cfg
    q_values = p_cfg.qiate_quantiles
    no_of_qval = len(q_values)
    mid_value = int(np.argmin(np.abs(q_values - 0.5)))
    y_pot, y_pot_var = effect_dic['y_pot'], effect_dic['y_pot_var']

    m_med_yes = effect_m_med_dic is not None
    m_opp_yes = effect_m_opp_dic is not None
    figure_list: list[Path] = []

    if m_med_yes:
        y_pot_m_med = effect_m_med_dic['y_pot']
        y_pot_m_med_var = effect_m_med_dic['y_pot_var']
    else:
        y_pot_m_med = y_pot_m_med_var = None

    if m_opp_yes:
        y_pot_m_opp = effect_m_opp_dic['y_pot']
        y_pot_m_opp_var = effect_m_opp_dic['y_pot_var']
    else:
        y_pot_m_opp = y_pot_m_opp_var = None

    if special_txt is not None:
        mcf_ps.print_mcf(gen_cfg, '\n' + '=' * 100 + special_txt, summary=True, non_summary=False)

    treat_comp_labels = qiate_est_dic['treat_comp_label']
    seq_dic = qiate_est_dic['iate_q_key_dic']
    no_of_out, var_cfg = qiate_est_dic['no_of_out'], qiate_est_dic['var_cfg']
    p_cfg = qiate_est_dic['p_cfg']
    effect_type_label = 'QIATE', 'QIATE(q) - QIATE(0.5)', 'QIATE(q) - QIATE(1-q)', 'Distribution'

    qiate = np.empty((no_of_qval, no_of_out, len(treat_comp_labels)))
    qiate_se = np.empty_like(qiate) if p_cfg.qiate_se else None
    qiate_mmed = np.empty_like(qiate) if m_med_yes else None
    qiate_mmed_se = np.empty_like(qiate) if m_med_yes and p_cfg.qiate_se else None
    qiate_mopp = np.empty_like(qiate) if m_opp_yes else None
    qiate_mopp_se = np.empty_like(qiate) if m_opp_yes and p_cfg.qiate_se else None

    txt = ''
    if gen_cfg.with_output and gen_cfg.qiate_eff and p_cfg.qiate_se:
        txt += mcf_ps.print_efficiency_se_info()

    old_filters = warnings.filters.copy()
    warnings.filterwarnings('error', category=RuntimeWarning)
    try:
        for o_idx in range(no_of_out):
            outcome_key = (slice(None), slice(None), o_idx)
            if gen_cfg.with_output:
                txt += '\n' + '-' * 100 + f'\nOutcome variable: {var_cfg.y_name[o_idx]}      '
                txt += 'Reference population: All'
                txt += '\n' + '- ' * 50

            ret_qiate = [None for _ in range(no_of_qval)]
            ret_qiate_mmed = [None for _ in range(no_of_qval)] if m_med_yes else None
            ret_qiate_mopp = [None for _ in range(no_of_qval)] if m_opp_yes else None

            for q_idx, _ in enumerate(q_values):
                variance = mcf_vi.take(y_pot_var[q_idx], outcome_key)
                ret = mcf_est.effect_from_potential(y_pot[q_idx][:, :, o_idx],
                                                    variance,
                                                    gen_cfg.d_values, continuous=continuous,
                                                    sequential=True, sequential_dic=seq_dic,
                                                    se_yes=p_cfg.qiate_se
                                                    )
                ret_qiate[q_idx] = ret
                qiate[q_idx, o_idx, :] = ret[0]
                if p_cfg.qiate_se:
                    qiate_se[q_idx, o_idx, :] = ret[1]

                if m_med_yes:
                    variance = mcf_vi.take(y_pot_m_med_var[q_idx], outcome_key)
                    ret = mcf_est.effect_from_potential(y_pot_m_med[q_idx][:, :, o_idx],
                                                        variance,
                                                        gen_cfg.d_values, continuous=continuous,
                                                        sequential=True, sequential_dic=seq_dic,
                                                        se_yes=p_cfg.qiate_se,
                                                        )
                    ret_qiate_mmed[q_idx] = ret
                    qiate_mmed[q_idx, o_idx, :] = ret[0]
                    if p_cfg.qiate_se:
                        qiate_mmed_se[q_idx, o_idx, :] = ret[1]

                if m_opp_yes:
                    variance = mcf_vi.take(y_pot_m_opp_var[q_idx], outcome_key)
                    ret = mcf_est.effect_from_potential(y_pot_m_opp[q_idx][:, :, o_idx],
                                                        variance,
                                                        gen_cfg.d_values, continuous=continuous,
                                                        sequential=True, sequential_dic=seq_dic,
                                                        se_yes=p_cfg.qiate_se,
                                                        )
                    ret_qiate_mopp[q_idx] = ret
                    qiate_mopp[q_idx, o_idx, :] = ret[0]
                    if p_cfg.qiate_se:
                        qiate_mopp_se[q_idx, o_idx, :] = ret[1]

            if gen_cfg.with_output:
                txt += '\nQuantile Individualized Average Treatment Effects\n' + '- ' * 50
                txt += f'\nOutcome: {var_cfg.y_name[o_idx]} Ref. pop.: All\n'
                txt += mcf_ps.print_effect_z(ret_qiate, ret_qiate_mmed, q_values, 'QIATE', 'ATE',
                                             gates_minus_previous=False, qiate=True,
                                             gmopp_r=ret_qiate_mopp, z_values_org=None,
                                             gen_tv_cfg_yes=mcf_.gen_tv_cfg.yes,
                                             )
                if p_cfg.qiate_se:
                    txt += '\n' + mcf_ps.print_se_info(p_cfg.cluster_std, p_cfg.se_boot_qiate)
                txt += mcf_ps.print_minus_ate_info(gen_cfg.weighted)

        if gen_cfg.with_output:
            for o_idx, o_lab in enumerate(var_cfg.y_name):
                for t_idx, t_lab in enumerate(treat_comp_labels):
                    for e_idx, e_lab in enumerate(effect_type_label):
                        figure_disc = None
                        if e_idx == 0:
                            effects = qiate[:, o_idx, t_idx]
                            ste = qiate_se[:, o_idx, t_idx] if p_cfg.qiate_se else None
                            med_f = qiate[mid_value, o_idx, t_idx]
                            med_f_se = qiate_se[mid_value, o_idx, t_idx] if p_cfg.qiate_se else 0.0
                            cdf_pdf = False
                        elif e_idx == 1:
                            med_f, med_f_se = 0, None
                            if m_med_yes:
                                effects = qiate_mmed[:, o_idx, t_idx]
                                ste = qiate_mmed_se[:, o_idx, t_idx] if p_cfg.qiate_se else None
                            else:
                                effects = ste = None
                            cdf_pdf = False
                        elif e_idx == 2:
                            med_f, med_f_se = 0, None
                            if m_opp_yes:
                                effects = qiate_mopp[:, o_idx, t_idx]
                                ste = qiate_mopp_se[:, o_idx, t_idx] if p_cfg.qiate_se else None
                            else:
                                effects = ste = None
                            cdf_pdf = False
                        else:
                            effects = qiate[:, o_idx, t_idx]
                            ste = qiate_se[:, o_idx, t_idx] if p_cfg.qiate_se else None
                            med_f, med_f_se = 0, None
                            cdf_pdf = True

                        if not continuous and effects is not None:
                            left, right = t_lab.split('vs')
                            effect_label = 'QIATE(q)' if e_idx == 0 else e_lab
                            title_effect = ('Distribution from QIATEs' if cdf_pdf
                                            else effect_label)
                            title_parts = (f'{title_effect}: T{left} vs T{right}',
                                           f'Outcome: {o_lab}; reference population: All',
                                           )
                            display_title = '\n'.join(fill(part, width=70)
                                                     for part in title_parts)
                            file_title = e_lab + ' ' + ' ' + o_lab + ' ' + t_lab
                            figure_disc = make_qiate_figures_discr(file_title, q_values,
                                                                   effects, ste,
                                                                   gen_cfg=gen_cfg,
                                                                   int_cfg=int_cfg,
                                                                   p_cfg=p_cfg,
                                                                   effect_label=effect_label,
                                                                   med=med_f, med_se=med_f_se,
                                                                   cdf_pdf=cdf_pdf,
                                                                   display_title=display_title
                                                                   )
                        reference_label = str(gen_cfg.d_values[0])
                        vs0 = t_lab.endswith('vs' + reference_label)
                        if vs0 and e_idx != 2 and ( (m_med_yes and e_idx == 1)
                                                   or (not m_med_yes and e_idx == 0)
                                                   ):
                            if figure_disc is not None:
                                figure_list.append(figure_disc)

            txt += '-' * 100
            mcf_ps.print_mcf(gen_cfg, txt, summary=True, non_summary=True)
    finally:
        warnings.filters = old_filters

    return qiate, qiate_se, qiate_mmed, qiate_mmed_se, qiate_mopp, qiate_mopp_se, figure_list


def make_qiate_figures_discr(titel: str,
                             q_values: list[float] | NDArray[Any],
                             effects: NDArray[Any],
                             stderr: NDArray[Any] | None, *,
                             gen_cfg: 'GenCfg',
                             int_cfg: 'IntCfg',
                             p_cfg: 'PCfg',
                             effect_label: str,
                             med: int | float | None = 0,
                             med_se: int | float | None = None,
                             cdf_pdf: bool = False,
                             display_title: str | None = None
                             ) -> Path | None:
    """Plot QIATE results or their reconstructed distribution and export plot data."""
    titel_f = titel.replace(' ', '').replace('-', 'M').replace('.', '')
    titel_tmp = (titel.replace('vs', ' vs ') if display_title is None
                 else display_title)

    file_name_jpeg = p_cfg.paths['qiate_fig_pfad_jpeg'] / f'{titel_f}.jpeg'
    file_name_pdf = p_cfg.paths['qiate_fig_pfad_pdf'] / f'{titel_f}.pdf'
    file_name_csv = p_cfg.paths['qiate_fig_pfad_csv'] / f'{titel_f}plotdat.csv'
    file_name_f_jpeg = p_cfg.paths['qiate_fig_pfad_jpeg'] / f'{titel_f}fill.jpeg'
    file_name_f_pdf = p_cfg.paths['qiate_fig_pfad_pdf'] / f'{titel_f}fill.pdf'

    q_values_np = np.asarray(q_values).reshape(-1)
    effects = np.asarray(effects).reshape(-1)

    if cdf_pdf:
        try:
            pdf_smooth, cdf, values = make_cdf_pdf(effects, q_values_np)
        except ValueError as exc:
            for file_name in (file_name_jpeg, file_name_pdf, file_name_csv,
                              file_name_f_jpeg, file_name_f_pdf):
                mcf_sys.delete_file_if_exists(file_name)
            txt = f'\nDistribution plot omitted: {titel}\nReason: {exc}\n'
            mcf_ps.print_mcf(gen_cfg, txt, summary=True)
            return None

        figs, (axs_cdf, axs_pdf) = plt.subplots(2, 1, sharex=True, figsize=(7, 6),
                                               constrained_layout=True)
        axs_cdf.plot(values, cdf, color='b')
        axs_cdf.set_ylabel('CDF')
        axs_cdf.set_ylim(0, 1)
        axs_pdf.plot(values, pdf_smooth, color='r')
        axs_pdf.set_ylabel('Density')
        axs_pdf.set_ylim(0, 1.05 * float(np.max(pdf_smooth)))
        axs_pdf.set_xlabel('Treatment effect')
        figs.suptitle(titel_tmp, fontsize=int_cfg.fontsize)

        mcf_sys.delete_file_if_exists(file_name_f_jpeg)
        mcf_sys.delete_file_if_exists(file_name_f_pdf)
        figs.savefig(file_name_f_jpeg, dpi=int_cfg.dpi, bbox_inches='tight')
        figs.savefig(file_name_f_pdf, dpi=int_cfg.dpi, bbox_inches='tight')
        if int_cfg.show_plots:
            plt.show()
        plt.close(figs)

        datasave = pd.DataFrame({'values': np.asarray(values).reshape(-1),
                                'cdf': np.asarray(cdf).reshape(-1),
                                'pdf': np.asarray(pdf_smooth).reshape(-1)}
                                )
        mcf_sys.delete_file_if_exists(file_name_csv)
        datasave.to_csv(file_name_csv, index=False)
        return file_name_f_jpeg

    with_se = stderr is not None
    med_label = '_nolegend_' if med_se is None else 'QIATE(0.5)'
    med_curve = None if med is None else med * np.ones(len(q_values_np))
    ci_level = f'{p_cfg.ci_level:.0%}'
    label_ci_effect = f'{effect_label}: {ci_level} pointwise CI'
    label_ci_reference = f'{med_label}: {ci_level} CI'
    med_upper: NDArray[Any] | None = None
    med_lower: NDArray[Any] | None = None

    if with_se:
        stderr = np.asarray(stderr).reshape(-1)
        cint = norm.ppf(p_cfg.ci_level + 0.5 * (1 - p_cfg.ci_level))
        upper = effects + stderr * cint
        lower = effects - stderr * cint
        if med_curve is not None and med_se is not None:
            med_upper = med_curve + med_se * cint
            med_lower = med_curve - med_se * cint

    figs, axs = plt.subplots()
    axs.plot(q_values_np, effects, label=effect_label, color='b')
    if with_se:
        axs.fill_between(q_values_np, upper, lower, alpha=0.3, color='b',
                         label=label_ci_effect)
    if med_curve is not None:
        if with_se and med_se is not None:
            axs.fill_between(q_values_np, med_upper, med_lower, alpha=0.3, color='r',
                             label=label_ci_reference)
        axs.plot(q_values_np, med_curve, '-r', label=med_label)

    axs.set_ylabel(effect_label)
    axs.legend(loc=int_cfg.legend_loc, shadow=True, fontsize=int_cfg.fontsize)
    axs.set_title(titel_tmp, fontsize=int_cfg.fontsize)
    axs.set_xlabel('Quantiles')
    figs.tight_layout()
    mcf_sys.delete_file_if_exists(file_name_f_jpeg)
    mcf_sys.delete_file_if_exists(file_name_f_pdf)
    figs.savefig(file_name_f_jpeg, dpi=int_cfg.dpi, bbox_inches='tight')
    figs.savefig(file_name_f_pdf, dpi=int_cfg.dpi, bbox_inches='tight')
    if int_cfg.show_plots:
        plt.show()
    plt.close(figs)

    if with_se:
        fig, axe = plt.subplots()
        for idx, q_value in enumerate(q_values_np):
            axe.plot([q_value, q_value], [upper[idx], lower[idx]], 'b-', linewidth=0.7)

        axe.plot(q_values_np, effects, '_-b', label=effect_label)
        axe.plot(q_values_np, upper, 'v-b', label=label_ci_effect)
        axe.plot(q_values_np, lower, '^-b', label='_nolegend_')
        if med_curve is not None:
            axe.plot(q_values_np, med_curve, '-r', label=med_label)
            if med_se is not None:
                axe.plot(q_values_np, med_upper, '--r', label=label_ci_reference)
                axe.plot(q_values_np, med_lower, '--r', label='_nolegend_')

        axe.set_ylabel(effect_label)
        axe.legend(loc=int_cfg.legend_loc, shadow=True, fontsize=int_cfg.fontsize)
        axe.set_title(titel_tmp, fontsize=int_cfg.fontsize)
        axe.set_xlabel('Quantiles')
        fig.tight_layout()
        mcf_sys.delete_file_if_exists(file_name_jpeg)
        mcf_sys.delete_file_if_exists(file_name_pdf)
        fig.savefig(file_name_jpeg, dpi=int_cfg.dpi, bbox_inches='tight')
        fig.savefig(file_name_pdf, dpi=int_cfg.dpi, bbox_inches='tight')
        if int_cfg.show_plots:
            plt.show()
        plt.close(fig)

    plot_values = {}
    if with_se:
        plot_values['upper'] = upper
    plot_values[effect_label] = effects
    if with_se:
        plot_values['lower'] = lower
    if med_curve is not None:
        reference_name = 'zero_reference' if med_se is None else 'QIATE(0.5)'
        plot_values[reference_name] = med_curve
        if with_se and med_se is not None:
            plot_values['med_upper'] = med_upper
            plot_values['med_lower'] = med_lower
    plot_values['q_values'] = q_values_np

    datasave = pd.DataFrame({name: np.asarray(values).reshape(-1)
                            for name, values in plot_values.items()})
    mcf_sys.delete_file_if_exists(file_name_csv)
    datasave.to_csv(file_name_csv, index=False)

    return file_name_f_jpeg


def make_cdf_pdf(values: NDArray[Any],
                 q_values: NDArray[Any] | list[float]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reconstruct a CDF and continuous density over the supplied quantile range.

    The density integrates to q_values[-1] - q_values[0] on this range.
    Tails are not extrapolated, and quantile estimates are not rearranged.
    """
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.asarray(q_values, dtype=np.float64)
    if values.ndim != 1 or quantiles.ndim != 1 or values.shape != quantiles.shape:
        raise ValueError('Effect values and quantile probabilities must be matching 1D arrays.')
    if values.size < 2:
        raise ValueError('At least two quantile estimates are required.')
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(quantiles)):
        raise ValueError('Effect values and quantile probabilities must be finite.')
    if np.any((quantiles < 0) | (quantiles > 1)) or np.any(np.diff(quantiles) <= 0):
        raise ValueError('Quantile probabilities must increase strictly within [0, 1].')
    if np.any(values[1:] < values[:-1]):
        raise ValueError('Crossing QIATE estimates do not define an increasing quantile curve.')
    if np.any(values[1:] == values[:-1]):
        raise ValueError('Tied QIATE estimates do not define a continuous density.')

    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            cdf_interp = PchipInterpolator(values, quantiles, extrapolate=False)
            # Include every original knot and resolve each interval separately.
            intervals = np.linspace(values[:-1], values[1:], 33, axis=1)
            grid = np.append(intervals[:, :-1].reshape(-1), values[-1])
            cdf = cdf_interp(grid)
            pdf = cdf_interp.derivative()(grid)
    except FloatingPointError as error:
        raise ValueError('Density reconstruction is numerically unstable.') from error
    if not np.all(np.isfinite(cdf)) or not np.all(np.isfinite(pdf)):
        raise ValueError('Density reconstruction produced non-finite values.')

    # A monotone interpolant has a nonnegative derivative; remove round-off negatives.
    pdf = np.maximum(pdf, 0.0)
    return pdf, cdf, grid
