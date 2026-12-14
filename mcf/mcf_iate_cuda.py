"""
Created on Mon Jun 19 15:51:30 2023.

@author: MLechner

Contains the functions needed for computing the IATE.

@author: MLechner
-*- coding: utf-8 -*-
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import spmatrix

try:
    import torch  # type: ignore[import]
    from mcf import mcf_version_inference_cuda as mcf_vi_cuda
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from mcf import mcf_version_inference as mcf_vi
from mcf.mcf_effect_helpers import interpolate_dose_weights, normalise_dose_weights
from mcf import mcf_bias_adjustment_cuda as mcf_ba_cuda
from mcf import mcf_cuda
from mcf import mcf_estimation_cuda as mcf_est_cuda
from mcf import mcf_general as mcf_gp
from mcf import mcf_print_stats as mcf_ps
from mcf.mcf_versions_cuda import version_wregr_cuda

if TYPE_CHECKING:
    from mcf.mcf_init import GenCfg, IntCfg, CtGrid, GenTvCfg
    from mcf.mcf_init_predict import PCfg, PBiasAdjustmentCfg
    from torch import Tensor
    from torch import dtype as TorchDType
else:
    Tensor = Any
    TorchDType = Any

type ArrayLike = NDArray[Any] | None
type TensorLike = Tensor | None


@dataclass(slots=True, kw_only=True)
class IateDonors:
    """Outcome-sample tensors shared by all prediction batches on one device."""

    y_dat: Tensor
    cl_dat: TensorLike
    w_dat: TensorLike
    w_ate: TensorLike
    outcome_origins: TensorLike
    ba_residuals: TensorLike
    d_tv_train: TensorLike
    x_tv_train: TensorLike
    tv_sub_treat: Tensor | list[Tensor] | None
    tv_d_all_values: TensorLike
    tv_scores_train: list[TensorLike] | None


def current_cuda_device() -> torch.device:
    """Validate the selected CUDA device before allocating shared adjustment data."""
    mcf_cuda.require_torch()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError('CUDA estimation requested, but PyTorch sees no available CUDA device.')
    try:
        device = torch.cuda.current_device()
    except AssertionError:
        device = 0
        torch.cuda.set_device(device)
    if not 0 <= device < torch.cuda.device_count():
        device = 0
        torch.cuda.set_device(device)
    return torch.device('cuda', device)


def check_ba_cuda_configuration(gen_cfg: 'GenCfg',
                                p_cfg: 'PCfg',
                                gen_tv_cfg: 'GenTvCfg',
                                ) -> None:
    """Reject configurations without a CUDA bias-adjustment kernel."""
    if (gen_tv_cfg.yes or gen_cfg.d_type == 'continuous' or gen_cfg.weighted
            or p_cfg.cluster_std or p_cfg.qiate):
        raise ValueError('CUDA bias adjustment does not support treatment versions, continuous '
                         'treatments, sample weighting, clustered inference, or QIATEs.')


def ba_weight_rows_cuda(weights_i: list[Any] | torch.Tensor, *,
                         weight_as_sparse: bool,
                         iv: bool = False,
                         zero_tol: float = 1e-10,
                         sum_tol: float = 1e-8,
                         ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Normalise treatment fitting weights without constructing a pooled target."""
    rows = []
    for row in weights_i:
        if weight_as_sparse:
            row = row.coalesce()
            index, weights = row.indices().reshape(-1), row.values()
        else:
            index, weights = row[0].to(dtype=torch.int64), row[1]
        row_sum = weights.sum()
        if (not iv and abs(row_sum) > zero_tol
                and not 1.0 - sum_tol < row_sum < 1.0 + sum_tol):
            weights = weights / row_sum
        rows.append((index, weights))
    if not rows:
        raise ValueError('Bias adjustment requires at least one treatment weight row.')
    return rows


def iate_cuda(weights_list: list[NDArray[Any] | Sequence[Any]], *,
              cl_dat_np: ArrayLike = None,
              no_of_cluster: int,
              w_dat_np: ArrayLike = None,
              w_ate_np: ArrayLike = None,
              y_dat_np: ArrayLike = None,
              outcome_origins_np: ArrayLike = None,
              precision: int = 32,
              no_of_out: int,
              n_y: int,
              ct_cfg: 'CtGrid',
              int_cfg: 'IntCfg',
              gen_cfg: 'GenCfg',
              p_cfg: 'PCfg',
              d_tv_train_np: ArrayLike = None,
              x_tv_train_np: ArrayLike = None,
              x_tv_pred_np: ArrayLike,
              tv_scores_train_np: list[NDArray[Any] | None] | None = None,
              tv_scores_pred_np: list[NDArray[Any] | None] | None = None,
              gen_tv_cfg: 'GenTvCfg',
              iate_se_flag: bool,
              se_boot_iate: bool,
              iate_m_ate_flag: bool,
              n_x: int,
              no_of_treat_dr: int,
              iv: bool = False,
              ba_data: mcf_ba_cuda.BaDataCuda | None = None,
              p_ba_cfg: 'PBiasAdjustmentCfg | None' = None,
              ba_residuals_np: ArrayLike = None,
              donors: IateDonors | None = None,
              device: torch.device | str | None = None,
              print_progress: bool | None = None,
              ) -> tuple[NDArray[Any], mcf_vi.Variance, NDArray[Any] | None, mcf_vi.Variance, 
                          list[list[NDArray[Any]]], NDArray[Any]]:
    """Compute IATE and SE of IATE using GPU."""
    p_ba = p_ba_cfg is not None and p_ba_cfg.yes
    if p_ba:
        check_ba_cuda_configuration(gen_cfg, p_cfg, gen_tv_cfg)
        if ba_data is None:
            raise ValueError('CUDA bias adjustment requires prepared training and target data.')
    gen_tv = gen_tv_cfg.yes
    tv_estimator = gen_tv_cfg.estimator == 'ridge'
    tv_min_subtreat = gen_tv_cfg.tv_min_subtreat
    tv_cv_k = gen_tv_cfg.cv_k

    residual_se = (p_ba and getattr(p_ba_cfg, 'se_method', 'weight') == 'residual'
                   and iate_se_flag and se_boot_iate < 2)
    if donors is None:
        if y_dat_np is None:
            raise ValueError('CUDA IATE estimation requires donor outcomes.')
        donors = prepare_iate_donors(
            y_dat_np, device='cuda' if device is None else device, precision=precision,
            cl_dat_np=cl_dat_np, w_dat_np=w_dat_np, w_ate_np=w_ate_np if iate_m_ate_flag else None,
            outcome_origins_np=outcome_origins_np,
            ba_residuals_np=ba_residuals_np if residual_se else None,
            d_tv_train_np=d_tv_train_np, x_tv_train_np=x_tv_train_np,
            tv_sub_treat_np=(gen_tv_cfg.d_dict['sub_treat'] if d_tv_train_np is not None else None),
            tv_d_all_values_np=gen_tv_cfg.d_all_values, tv_scores_train_np=tv_scores_train_np)
    elif device is not None:
        requested = torch.device(device)
        if (requested.type != donors.y_dat.device.type
                or requested.index is not None and requested != donors.y_dat.device):
            raise ValueError('CUDA IATE batch and donor tensors must use the same device.')

    device = donors.y_dat.device
    float_dtype = mcf_cuda.tdtype('float', precision)
    ba_residuals = donors.ba_residuals if residual_se else None
    if residual_se and ba_residuals is None:
        raise ValueError('Retrain with residual analytic bias-adjustment inference enabled '
                         'before requesting its CUDA standard errors.')
    if donors.y_dat.shape != (n_y, no_of_out) or donors.y_dat.dtype != float_dtype:
        raise ValueError('CUDA IATE donor outcomes must match the requested shape and precision.')
    origins = donors.outcome_origins
    weights, x_tv_pred, tv_scores_pred = _prediction_to_device(
        weights_list, weight_as_sparse=int_cfg.weight_as_sparse,
        x_tv_pred_np=x_tv_pred_np if gen_tv else None, tv_scores_pred_np=tv_scores_pred_np,
        device=device, precision=precision, preserve_weight_dtype=p_ba or precision == 64)

    pot_y = torch.empty((n_x, no_of_treat_dr, no_of_out),
                        device=device,
                        dtype=float_dtype if origins is None else origins.dtype,
                        )
    if gen_tv:
        treat_main_tv = torch.tensor(gen_tv_cfg.no_of_treat_per_main,
                                     device=pot_y.device,
                                     dtype=torch.int32,
                                     )
        pot_y = pot_y.repeat_interleave(treat_main_tv, dim=1)
    else:
        treat_main_tv = None

    pot_y_m_ate = torch.empty_like(pot_y) if iate_m_ate_flag else None
    pot_y_var = torch.empty_like(pot_y, dtype=float_dtype) if iate_se_flag else None
    pot_y_m_ate_var = torch.empty_like(pot_y_var) if iate_se_flag and iate_m_ate_flag else None
    continuous = gen_cfg.d_type == 'continuous'
    pot_y_var = mcf_vi.wrap(pot_y_var, gen_tv, adjacent=continuous)
    pot_y_m_ate_var = mcf_vi.wrap(pot_y_m_ate_var, gen_tv, adjacent=continuous)
    if gen_tv:
        if pot_y_var is not None:
            pot_y_var.marginal.zero_()
        if pot_y_m_ate_var is not None:
            pot_y_m_ate_var.marginal.zero_()
    share_censored = torch.zeros(pot_y.shape[1], device=device, dtype=float_dtype)
    diagnostic_totals: list[torch.Tensor] = []

    if gen_cfg.d_type == 'continuous':
        d_values_dr = _input_tensor(ct_cfg.d_values_dr_np, device)
    else:
        d_values_dr = torch.tensor(gen_cfg.d_values,
                                   device=device,
                                   dtype=mcf_cuda.tdtype('int', precision),
                                   )
    if print_progress is None:
        print_progress = gen_cfg.with_output and gen_cfg.verbose
    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, print_progress)

    idx_iter = range(n_x)
    if use_tqdm:
        idx_iter = tqdm(idx_iter, total=n_x, desc='IATE CUDA')
    for idx in idx_iter:
        if int_cfg.weight_as_sparse:
            weights_idx = [weights_tx[idx] for weights_tx in weights]
        else:
            weights_idx = weights[idx]

        if gen_tv and tv_scores_pred is not None:
            tv_scores_pred_idx = [None if score is None else score[idx, :].reshape(1, -1)
                                  for score in tv_scores_pred
                                  ]
        else:
            tv_scores_pred_idx = None

        ret_all_i = iate_func1_for_cuda(
            idx=idx,
            weights_i=weights_idx,
            cl_dat=donors.cl_dat,
            no_of_cluster=no_of_cluster,
            w_dat=donors.w_dat,
            w_ate=donors.w_ate,
            y_dat=donors.y_dat,
            outcome_origins=origins,
            no_of_out=no_of_out,
            n_y=n_y,
            ct_cfg=ct_cfg,
            int_cfg=int_cfg,
            gen_cfg=gen_cfg,
            p_cfg=p_cfg,
            ba_data=ba_data,
            p_ba_cfg=p_ba_cfg,
            ba_residuals=ba_residuals,
            gen_tv=gen_tv,
            d_tv_train=donors.d_tv_train,
            x_tv_train=donors.x_tv_train,
            x_tv_pred=(x_tv_pred[idx, :].reshape(1, -1)
                       if gen_tv and x_tv_pred is not None else None),
            tv_scores_train=donors.tv_scores_train,
            tv_scores_pred=tv_scores_pred_idx,
            gen_tv_cfg=gen_tv_cfg,
            treat_main_tv=treat_main_tv,
            tv_estimator=tv_estimator,
            tv_sub_treat=donors.tv_sub_treat,
            tv_d_all_values=donors.tv_d_all_values,
            tv_min_subtreat=tv_min_subtreat,
            tv_cv_k=tv_cv_k,
            tv_penalize_version=gen_tv_cfg.penalize_version,
            iate_se_flag=iate_se_flag,
            se_boot_iate=se_boot_iate,
            iate_m_ate_flag=iate_m_ate_flag,
            d_values_dr=d_values_dr,
            precision=precision,
            zero_tol=int_cfg.zero_tol,
            sum_tol=int_cfg.sum_tol,
            iv=iv,
            )
        (pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var, diagnostic_totals, share_censored,
         ) = assign_ret_all_i_cuda(pot_y=pot_y,
                                   pot_y_var=pot_y_var,
                                   pot_y_m_ate=pot_y_m_ate,
                                   pot_y_m_ate_var=pot_y_m_ate_var,
                                   diagnostic_totals=diagnostic_totals,
                                   share_censored=share_censored,
                                   ret_all_i=ret_all_i,
                                   n_x=n_x,
                                   idx=idx,
                                   )
        mcf_gp.progress_clean_memory(output=output_clean, current_idx=idx + 1, total=n_x)

    (pot_y_np, pot_y_var_np, pot_y_m_ate_np, pot_y_m_ate_var_np, share_censored_np, l1_to_9_np,
     ) = gpu_to_numpy(pot_y=pot_y,
                      pot_y_var=pot_y_var,
                      pot_y_m_ate=pot_y_m_ate,
                      pot_y_m_ate_var=pot_y_m_ate_var,
                      share_censored=share_censored,
                      diagnostic_totals=diagnostic_totals,
                      )
    return (pot_y_np, pot_y_var_np, pot_y_m_ate_np, pot_y_m_ate_var_np, l1_to_9_np,
            share_censored_np,
            )


def gpu_to_numpy(*, pot_y: torch.Tensor,
                 pot_y_var: torch.Tensor | mcf_vi.VersionVariance | None,
                 pot_y_m_ate: TensorLike,
                 pot_y_m_ate_var: torch.Tensor | mcf_vi.VersionVariance | None,
                 share_censored: torch.Tensor,
                 diagnostic_totals: list[torch.Tensor],
                 ) -> tuple[NDArray[Any], mcf_vi.Variance, NDArray[Any] | None, mcf_vi.Variance, 
                          NDArray[Any], list[list[NDArray[Any]]]]:
    """Move tensors back to CPU and convert to NumPy arrays."""

    def to_numpy(x: TensorLike) -> NDArray[Any] | None:
        if isinstance(x, torch.Tensor):
            # detach() to be safe if tensors still track gradients
            return x.detach().cpu().numpy()

        return x

    pot_y_np = to_numpy(pot_y)
    pot_y_var_np = mcf_vi.mapped(pot_y_var, to_numpy)
    pot_y_m_ate_np = to_numpy(pot_y_m_ate)
    pot_y_m_ate_var_np = mcf_vi.mapped(pot_y_m_ate_var, to_numpy)
    share_censored_np = to_numpy(share_censored)

    totals = [v.detach().cpu().numpy() for v in diagnostic_totals]
    l1_to_9_list = [totals] if totals else []

    return (pot_y_np, pot_y_var_np, pot_y_m_ate_np, pot_y_m_ate_var_np, share_censored_np,
            l1_to_9_list,
            )


def assign_ret_all_i_cuda(*, pot_y: torch.Tensor,
                          pot_y_var: torch.Tensor | mcf_vi.VersionVariance | None,
                          pot_y_m_ate: TensorLike,
                          pot_y_m_ate_var: torch.Tensor | mcf_vi.VersionVariance | None,
                          diagnostic_totals: list[torch.Tensor],
                          share_censored: torch.Tensor,
                          ret_all_i: Any,
                          n_x: int,
                          idx: int | None = None,
                          ) -> tuple[torch.Tensor, TensorLike | mcf_vi.VersionVariance, 
                          TensorLike, TensorLike | mcf_vi.VersionVariance, 
                          list[torch.Tensor], torch.Tensor]:
    """Use to avoid duplicate code when collecting CUDA results."""
    if idx is None:
        idx = int(ret_all_i[0])

    pot_y_i = ret_all_i[1]
    pot_y_var_i = ret_all_i[2]
    pot_y_m_ate_i = ret_all_i[3]
    pot_y_m_ate_var_i = ret_all_i[4]
    l1_to_9_i = ret_all_i[5]
    share_i = ret_all_i[6]

    pot_y[idx, :, :] = pot_y_i

    if pot_y_var is not None and pot_y_var_i is not None:
        mcf_vi.assign(pot_y_var, idx, pot_y_var_i)

    if pot_y_m_ate is not None and pot_y_m_ate_i is not None:
        pot_y_m_ate[idx, :, :] = pot_y_m_ate_i

    if pot_y_m_ate_var is not None and pot_y_m_ate_var_i is not None:
        mcf_vi.assign(pot_y_m_ate_var, idx, pot_y_m_ate_var_i)

    if l1_to_9_i is not None:
        # The last entry contains report text. Sum the nine numerical arrays on the device.
        if diagnostic_totals:
            for total, value in zip(diagnostic_totals, l1_to_9_i[:-1]):
                total.add_(value)
        else:
            diagnostic_totals.extend(value.to(torch.float64, copy=True) for value in l1_to_9_i[:-1])

    share_censored = share_censored + share_i / n_x

    return pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var, diagnostic_totals, share_censored


def iate_func1_for_cuda(*, idx: int,
                        weights_i: list[Any] | torch.Tensor,
                        cl_dat: TensorLike,
                        no_of_cluster: int | None,
                        w_dat: TensorLike,
                        w_ate: TensorLike,
                        y_dat: torch.Tensor,
                        outcome_origins: TensorLike = None,
                        no_of_out: int,
                        n_y: int,
                        ct_cfg: 'CtGrid',
                        int_cfg: 'IntCfg',
                        gen_cfg: 'GenCfg',
                        p_cfg: 'PCfg',
                        gen_tv_cfg: 'GenTvCfg',
                        ba_data: mcf_ba_cuda.BaDataCuda | None = None,
                        p_ba_cfg: 'PBiasAdjustmentCfg | None' = None,
                        ba_residuals: TensorLike = None,
                        gen_tv: bool = False,
                        d_tv_train: TensorLike = None,
                        x_tv_train: TensorLike = None,
                        x_tv_pred: TensorLike = None,
                        tv_scores_train: list[TensorLike] | None = None,
                        tv_scores_pred: list[TensorLike] | None = None,
                        treat_main_tv: TensorLike = None,
                        tv_estimator: bool = True,
                        tv_sub_treat: TensorLike = None,
                        tv_d_all_values: TensorLike = None,
                        tv_min_subtreat: int | None = 10,
                        tv_cv_k: int | None = 5,
                        tv_penalize_version: bool | list[bool] = False,
                        iate_se_flag: bool = False,
                        se_boot_iate: int = 0,
                        iate_m_ate_flag: bool = False,
                        d_values_dr: torch.Tensor | None = None,
                        precision: int = 32,
                        iv: bool = False,
                        sum_tol: float = 1e-8,
                        zero_tol: float = 1e-10,
                        ) -> tuple[int, torch.Tensor, TensorLike | mcf_vi.VersionVariance, 
                          TensorLike, TensorLike | mcf_vi.VersionVariance, 
                          tuple[torch.Tensor | str, ...] | None, torch.Tensor]:
    """Compute function to be looped over observations for CUDA."""
    device = y_dat.device
    dtype = mcf_cuda.tdtype('float', precision)
    int_dtype = torch.float64
    out_dtype = mcf_cuda.tdtype('float', precision)
    p_ba = p_ba_cfg is not None and p_ba_cfg.yes
    if p_ba:
        check_ba_cuda_configuration(gen_cfg, p_cfg, gen_tv_cfg)
        if ba_data is None:
            raise ValueError('CUDA bias adjustment requires prepared training and target data.')
        if ba_data.device != device or ba_data.n_train != n_y:
            raise ValueError('Bias-adjustment data must match the outcome rows and CUDA device.')

    residual_se = (p_ba and getattr(p_ba_cfg, 'se_method', 'weight') == 'residual'
                   and iate_se_flag and se_boot_iate < 2)
    if residual_se:
        if ba_residuals is None:
            raise ValueError('Retrain with residual analytic bias-adjustment inference enabled '
                             'before requesting its CUDA standard errors.')
        if ba_residuals.shape != (n_y, no_of_out) or ba_residuals.device != device:
            raise ValueError('Bias-adjustment residuals must match outcomes and CUDA device.')
    else:
        ba_residuals = None

    ret_ma = None

    if gen_cfg.d_type == 'continuous':
        continuous = True
        no_of_treat = ct_cfg.grid_w
        i_w01 = ct_cfg.w_to_dr_int_w01
        i_w10 = ct_cfg.w_to_dr_int_w10
        index_full = ct_cfg.w_to_dr_index_full
        no_of_treat_dr = len(d_values_dr)
    else:
        continuous = False
        no_of_treat = gen_cfg.no_of_treat
        no_of_treat_dr = gen_cfg.no_of_treat
        i_w01 = None
        i_w10 = None
        index_full = None

    point_dtype = dtype if outcome_origins is None else outcome_origins.dtype
    pot_y_i = torch.empty((no_of_treat_dr, no_of_out), device=device, dtype=point_dtype)
    if gen_tv:
        pot_y_i = pot_y_i.repeat_interleave(treat_main_tv, dim=0)

    pot_y_m_ate_i = torch.empty_like(pot_y_i) if iate_m_ate_flag else None
    share_i = torch.zeros(pot_y_i.shape[0], device=device, dtype=dtype)

    pot_y_var_i = torch.empty_like(pot_y_i, dtype=dtype) if iate_se_flag else None
    pot_y_m_ate_var_i = torch.empty_like(pot_y_var_i) if iate_se_flag and iate_m_ate_flag else None
    cluster_std = p_cfg.cluster_std if iate_se_flag else False

    def weight_var_iate(w_i: torch.Tensor,
                        w_index: torch.Tensor,
                        y_col: torch.Tensor,
                        cl_i: TensorLike,
                        residual_dat: TensorLike, *,
                        y_local: TensorLike = None,
                        ) -> tuple[torch.Tensor, TensorLike, torch.Tensor]:
        """Keep the full variance sample and return weights in caller order."""
        expand = int_cfg.keep_w0 and iate_se_flag
        if expand:
            w_use = w_i.new_zeros((n_y,))
            w_use[w_index] = w_i
            y_use = y_col
            cl_use = cl_dat if cluster_std else None
            if residual_dat is None:
                r_use = None
            else:
                r_use = residual_dat.new_zeros((n_y,))
                r_use[w_index] = residual_dat.reshape(-1)
        else:
            w_use = w_i
            y_use = y_col[w_index] if y_local is None else y_local
            cl_use = cl_i
            r_use = residual_dat

        est, variance, w_ret = mcf_est_cuda.weight_var_cuda(
            w_use, y_use, cl_use, p_cfg,
            residual_dat=r_use, auxiliary_residuals=residual_se,
            keep_point_weights=p_ba,
            se_yes=iate_se_flag, bootstrap=se_boot_iate,
            keep_all=int_cfg.keep_w0, precision=precision, normalize=not iv,
            zero_tol=int_cfg.zero_tol, sum_tol=int_cfg.sum_tol, seed=123345, min_obs=5,
            )
        if expand and not (cluster_std and cl_use is not None and se_boot_iate < 1):
            w_ret = w_ret[w_index]

        return est, variance, w_ret

    if cluster_std and no_of_cluster is None:
        raise ValueError('no_of_cluster must be provided when cluster_std is True.')
    diagnostic_rows: list[torch.Tensor] = []

    def add_diagnostic_row(index: torch.Tensor, values: torch.Tensor) -> None:
        # The original dense row used indexed assignment, including for ragged inputs.
        if not int_cfg.weight_as_sparse:
            donors, inverse = torch.unique(index, sorted=True, return_inverse=True)
            compact = values.new_empty(donors.numel())
            compact[inverse] = values
            index, values = donors, compact
        if cluster_std:
            values = mcf_est_cuda.aggregate_cluster_nonzero_w_cuda(
                cl_dat[index], values, precision=precision, zero_tol=zero_tol, sum_tol=sum_tol)[0]
        diagnostic_rows.append(values.to(dtype=dtype))

    no_of_m_treat = no_of_treat
    no_treat_per_main = [1] * no_of_m_treat if not gen_tv else treat_main_tv

    if gen_tv:
        if len(tv_penalize_version) == 1:
            tv_penalize_version = tv_penalize_version * no_of_m_treat
        tv_penalize_version_cuda = torch.tensor(tv_penalize_version, device=device, dtype=torch.bool
                                                )
    t_idx = 0

    pot_y_var_i = mcf_vi.wrap(pot_y_var_i, gen_tv, adjacent=continuous)
    pot_y_m_ate_var_i = mcf_vi.wrap(pot_y_m_ate_var_i, gen_tv, adjacent=continuous)
    ba_rows = None
    evaluation_mean = None
    if p_ba:
        ba_rows = ba_weight_rows_cuda(weights_i,
                                       weight_as_sparse=int_cfg.weight_as_sparse, iv=iv,
                                       zero_tol=zero_tol, sum_tol=sum_tol)
        evaluation_mean = mcf_ba_cuda.evaluation_mean_cuda(ba_data,
                                                           prediction_index=idx,
                                                           int_dtype=int_dtype)
    previous_level = previous_uncapped = previous_reference = None
    if continuous and iate_se_flag:
        dose_se = {'bootstrap': se_boot_iate, 'keep_all': int_cfg.keep_w0,
                   'zero_tol': zero_tol, 'sum_tol': sum_tol}
    for t_m_idx in range(no_of_m_treat):
        tv_start = t_idx
        tv_weights, tv_unc, tv_residuals = [], [], []
        extra_weight_p1 = continuous and (t_m_idx < no_of_m_treat - 1)

        if ba_rows is not None:
            w_index, w_i_t = ba_rows[t_m_idx]
        elif int_cfg.weight_as_sparse:
            coalesced_tensor = weights_i[t_m_idx].coalesce()
            w_index = coalesced_tensor.indices().reshape(-1)
            w_i_t = coalesced_tensor.values()
        else:
            w_index = weights_i[t_m_idx][0].to(dtype=torch.int64)
            w_i_t = weights_i[t_m_idx][1].clone()

        if extra_weight_p1:
            if int_cfg.weight_as_sparse:
                coalesced_tensor_p1 = weights_i[t_m_idx + 1].coalesce()
                w_index_p1 = coalesced_tensor_p1.indices().reshape(-1)
            else:
                w_index_p1 = weights_i[t_m_idx + 1][0]

            w_index_both = torch.unique(torch.cat((w_index, w_index_p1)))

            w_i = torch.zeros(n_y, device=device, dtype=dtype)
            w_i[w_index] = w_i_t

            w_i_p1 = torch.zeros_like(w_i)
            if int_cfg.weight_as_sparse:
                w_i_p1[w_index_p1] = coalesced_tensor_p1.values()
            else:
                w_i_p1[w_index_p1] = weights_i[t_m_idx + 1][1].clone()

            w_i = w_i[w_index_both]
            w_i_p1 = w_i_p1[w_index_both]
        else:
            w_index_both = w_index
            w_i = w_i_t.to(dtype=dtype) if precision == 64 else w_i_t

        if gen_cfg.weighted and w_dat is not None:
            weight_index = w_index_both if extra_weight_p1 else w_index
            w_t = w_dat[weight_index].reshape(-1)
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
                if p_cfg.max_weight_share < 1:
                    # Capping mutates its input. IATE-minus-ATE needs the original donor row.
                    if iate_m_ate_flag:
                        level = uncapped.clone()
                    level, _, share = mcf_gp.bound_norm_weights_cuda(
                        level, max_weight_share=p_cfg.max_weight_share,
                        zero_tol=zero_tol, sum_tol=sum_tol)
                    if i == 0:
                        share_i[t_m_idx] = share

                if gen_cfg.with_output:
                    add_diagnostic_row(w_index_both, level)
                if iate_se_flag or iate_m_ate_flag:
                    level_row = y_dat.new_zeros((n_y,))
                    level_row[w_index_both] = level
                if iate_m_ate_flag:
                    if p_cfg.max_weight_share >= 1:
                        individual = level_row
                    else:
                        individual = y_dat.new_zeros((n_y,))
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
                        point, variance, _ = mcf_est_cuda.weight_var_cuda(
                            difference, y_col, cl_dat, p_cfg, normalize=False,
                            w_reference=reference, bootstrap=se_boot_iate, se_yes=iate_se_flag,
                            keep_all=int_cfg.keep_w0, zero_tol=zero_tol, sum_tol=sum_tol,
                            precision=precision)
                        pot_y_m_ate_i[dose, o_idx] = point
                        if iate_se_flag:
                            mcf_vi.assign(pot_y_m_ate_var_i, (dose, o_idx), variance)

                if outcome_origins is not None:
                    # Each interpolated dose is a mean. A difference of two means has zero mass.
                    pot_y_i[dose] += outcome_origins
                    if iate_m_ate_flag and reference is None:
                        pot_y_m_ate_i[dose] += outcome_origins

                if iate_se_flag:
                    if previous_level is not None:
                        pot_y_var_i.adjacent[dose - 1] = mcf_vi_cuda.dose_variance_cuda(
                            (level_row, previous_level), y_dat, cl_dat, p_cfg, **dose_se)
                        if iate_m_ate_flag:
                            rows = (individual, previous_uncapped)
                            if reference is not None:
                                rows += (reference, previous_reference)
                            pot_y_m_ate_var_i.adjacent[dose - 1] = mcf_vi_cuda.dose_variance_cuda(
                                rows, y_dat, cl_dat, p_cfg, **dose_se)
                    previous_level = level_row
                    if iate_m_ate_flag:
                        previous_uncapped, previous_reference = individual, reference
                if not extra_weight_p1:
                    break
            continue

        if not p_ba:
            w_i_sum = w_i.sum()
            w_i_sum_val = float(w_i_sum)
            if (not (1.0 - sum_tol < w_i_sum_val < 1.0 + sum_tol)
                    and not iv):
                w_i = w_i / w_i_sum

        if p_ba:
            w_i = mcf_ba_cuda.bias_correction_wregr_cuda(
                w_i, y_dat, ba_data,
                int_dtype=int_dtype, out_dtype=out_dtype,
                pos_weights_only=p_ba_cfg.pos_weights_only, w_index=w_index,
                zero_tol=zero_tol, ridge=p_ba_cfg.ridge, cv_k=p_ba_cfg.cv_k,
                treatment_index=t_m_idx,
                evaluation_mean=evaluation_mean,
                )

        results_container_w, results_container_r = None, None

        for t_sub_idx in range(no_treat_per_main[t_m_idx]):
            if gen_tv:
                scores_train_t = tv_scores_train[t_m_idx] if tv_scores_train is not None else None
                scores_pred_t = tv_scores_pred[t_m_idx] if tv_scores_pred is not None else None

                (w_i, results_container_w, version_res_dat, results_container_r, _, _, _,
                 ) = version_wregr_cuda(w_i,
                                        y_train=y_dat,
                                        d_train=d_tv_train,
                                        x_train=x_tv_train,
                                        x_pred=x_tv_pred,
                                        d_sub_only=tv_sub_treat[t_m_idx],
                                        d_all_values=tv_d_all_values,
                                        tv_min_subtreat=tv_min_subtreat,
                                        cv_k=tv_cv_k,
                                        container_w=results_container_w,
                                        container_r=results_container_r,
                                        w_index=w_index,
                                        treat_idx=t_idx,
                                        maintreat_idx=t_m_idx,
                                        subtreat_idx=t_sub_idx,
                                        int_dtype=int_dtype,
                                        out_dtype=out_dtype,
                                        zero_tol=int_cfg.zero_tol,
                                        ridge=tv_estimator,
                                        penalize_version=tv_penalize_version_cuda[t_m_idx],
                                        return_residuals=True,
                                        standardize_x=True,
                                        interacted=gen_tv_cfg.specification == 'interacted',
                                        cfg=gen_tv_cfg,
                                        scores_train=scores_train_t,
                                        scores_pred=scores_pred_t,
                                        allow_local_version_scores=False,
                                        use_train_score_cache=True,
                                        )
            else:
                version_res_dat = None

            w_i_unc = w_i.clone()

            if p_cfg.max_weight_share < 1:
                denom_abs = w_i.abs().sum()
                if denom_abs > sum_tol:
                    max_share_now = w_i.abs().max() / denom_abs
                    if max_share_now > p_cfg.max_weight_share + zero_tol:
                        if iv:
                            w_i, _, share_i[t_idx] = (
                                mcf_gp.bound_norm_weights_not_one_cuda(w_i,
                                                                       p_cfg.max_weight_share,
                                                                       zero_tol=int_cfg.zero_tol,
                                                                       sum_tol=int_cfg.sum_tol,
                                                                       )
                                )
                        else:
                            w_i, _, share_i[t_idx] = mcf_gp.bound_norm_weights_cuda(
                                w_i,
                                max_weight_share=p_cfg.max_weight_share,
                                zero_tol=int_cfg.zero_tol,
                                sum_tol=int_cfg.sum_tol,
                                negative_weights_possible=p_ba or gen_tv,
                                )
                    else:
                        share_i[t_idx] = torch.tensor(0.0, device=device, dtype=dtype)
                else:
                    share_i[t_idx] = torch.tensor(0.0, device=device, dtype=dtype)

            cl_i = cl_dat[w_index] if cluster_std else None
            if gen_cfg.with_output and cluster_std:
                add_diagnostic_row(w_index, w_i)

            if iate_m_ate_flag:
                uncapped_diff = w_i_unc
                if not cluster_std and not iv:
                    unc_sum = w_i_unc.sum()
                    if not 1.0 - sum_tol < float(unc_sum) < 1.0 + sum_tol:
                        uncapped_diff = w_i_unc / unc_sum
                w_diff = y_dat.new_zeros((n_y,))
                w_diff[w_index] = uncapped_diff
                if w_ate is not None:
                    w_diff = w_diff - w_ate[t_idx]
                w_ref = None if iv or w_ate is None else w_ate[t_idx]

            if gen_tv and iate_se_flag:
                tv_weights.append(w_i)
                tv_unc.append(w_i_unc)
                tv_residuals.append(version_res_dat)

            for o_idx in range(no_of_out):
                ba_residual_col = None if ba_residuals is None else ba_residuals[:, o_idx]
                if ba_residual_col is not None:
                    vres = ba_residual_col[w_index]
                elif version_res_dat is None or version_res_dat.ndim == 1:
                    vres = version_res_dat
                else:
                    vres = version_res_dat[:, o_idx]
                ret = weight_var_iate(w_i, w_index, y_dat[:, o_idx], cl_i, vres)
                pot_y_i[t_idx, o_idx] = ret[0]
                if pot_y_var_i is not None and ret[1] is not None:
                    # pylint: disable-next=unsupported-assignment-operation
                    mcf_vi.assign(pot_y_var_i, (t_idx, o_idx), ret[1])

                if o_idx == 0 and gen_cfg.with_output and not cluster_std:
                    add_diagnostic_row(w_index, ret[2])
                if iate_m_ate_flag:
                    ret_ma = mcf_est_cuda.weight_var_cuda(
                        w_diff, y_dat[:, o_idx], cl_dat if cluster_std else None, p_cfg,
                        residual_dat=ba_residual_col, auxiliary_residuals=residual_se,
                        keep_point_weights=p_ba, normalize=False, w_reference=w_ref,
                        bootstrap=se_boot_iate, se_yes=iate_se_flag, keep_all=int_cfg.keep_w0,
                        precision=precision, zero_tol=zero_tol, sum_tol=sum_tol,
                        seed=123345, min_obs=5)
                if pot_y_m_ate_i is not None:
                    pot_y_m_ate_i[t_idx, o_idx] = ret_ma[0]
                if pot_y_m_ate_var_i is not None and ret_ma[1] is not None:
                    # pylint: disable-next=unsupported-assignment-operation
                    mcf_vi.assign(pot_y_m_ate_var_i, (t_idx, o_idx), ret_ma[1])

            if outcome_origins is not None:
                # Empty or cancelling rows retain their actual mass when restoring the level.
                pot_y_i[t_idx] += normalised_mass_cuda(w_i, sum_tol) * outcome_origins
                if iate_m_ate_flag:
                    mass = normalised_mass_cuda(uncapped_diff, sum_tol)
                    if w_ref is not None:
                        mass = mass - normalised_mass_cuda(w_ref, sum_tol)
                    pot_y_m_ate_i[t_idx] += mass * outcome_origins

            t_idx += 1

        if gen_tv and iate_se_flag:
            mcf_vi.update_iate(pot_y_var_i, tv_weights, tv_residuals, y_dat, w_index,
                               tv_start, p_cfg, bootstrap=se_boot_iate,
                               keep_all=int_cfg.keep_w0, zero_tol=zero_tol, sum_tol=sum_tol)
            if iate_m_ate_flag and w_ate is not None:
                mcf_vi.update_iate(pot_y_m_ate_var_i, tv_unc, None, y_dat, w_index,
                                   tv_start, p_cfg, reference=w_ate,
                                   bootstrap=se_boot_iate, keep_all=int_cfg.keep_w0,
                                   zero_tol=zero_tol, sum_tol=sum_tol)

    l1_to_9 = None
    if gen_cfg.with_output:
        l1_to_9 = mcf_est_cuda.analyse_weights_cuda(
            diagnostic_rows, None, gen_cfg, p_cfg, n_total=no_of_cluster if cluster_std else n_y,
            gen_tv_total_treat=t_idx if gen_tv else None, ate=False, continuous=continuous,
            no_of_treat_cont=no_of_treat_dr, d_values_cont=d_values_dr, precision=precision,
            zero_tol=zero_tol, sum_tol=sum_tol)
    return idx, pot_y_i, pot_y_var_i, pot_y_m_ate_i, pot_y_m_ate_var_i, l1_to_9, share_i



def normalised_mass_cuda(weights: torch.Tensor, sum_tol: float) -> torch.Tensor:
    """Return the signed unit mass of a normalised row or its unresolved near-zero total."""
    total = weights.sum(dtype=torch.float64)
    return torch.where(total.abs() > sum_tol, total.sign(), total)


def _input_tensor(values: NDArray[Any] | Sequence[Any] | Tensor, device: torch.device | str,
                  dtype: TorchDType | None = None) -> Tensor:
    """Copy read-only NumPy inputs to the target and share writable storage when possible."""
    if isinstance(values, np.ndarray) and not values.flags.writeable:
        return torch.tensor(values, device=device, dtype=dtype)
    return torch.as_tensor(values, device=device, dtype=dtype)


def _score_tensors(scores: list[ArrayLike] | None, device: torch.device | str,
                   dtype: TorchDType) -> list[TensorLike] | None:
    """Keep entries for treatments without scores in their original positions."""
    if scores is None:
        return None
    return [None if values is None else _input_tensor(values, device, dtype)
            for values in scores]


def prepare_iate_donors(y_dat_np: NDArray[Any], *, device: torch.device | str,
                        precision: int = 32, cl_dat_np: ArrayLike = None,
                        w_dat_np: ArrayLike = None, w_ate_np: ArrayLike = None,
                        outcome_origins_np: ArrayLike = None, ba_residuals_np: ArrayLike = None,
                        d_tv_train_np: ArrayLike = None, x_tv_train_np: ArrayLike = None,
                        tv_sub_treat_np: Sequence[Any] | ArrayLike = None,
                        tv_d_all_values_np: Sequence[int] | ArrayLike = None,
                        tv_scores_train_np: list[ArrayLike] | None = None) -> IateDonors:
    """Transfer the complete donor sample once for this device and forest round."""
    def convert(values: ArrayLike | Sequence[Any], dtype: TorchDType | None) -> TensorLike:
        return None if values is None else _input_tensor(values, device, dtype)

    float_dtype = mcf_cuda.tdtype('float', precision)
    int_dtype = mcf_cuda.tdtype('int', precision)
    if ba_residuals_np is not None and ba_residuals_np.shape != y_dat_np.shape:
        raise ValueError('Bias-adjustment residuals must match outcome rows and columns.')
    tv_sub_treat = tv_values = None
    if d_tv_train_np is not None:
        if isinstance(tv_sub_treat_np, (list, tuple)):
            tv_sub_treat = [_input_tensor(values, device, int_dtype)
                            for values in tv_sub_treat_np]
        else:
            tv_sub_treat = convert(tv_sub_treat_np, int_dtype)
        tv_values = convert(tv_d_all_values_np, int_dtype)
    return IateDonors(y_dat=_input_tensor(y_dat_np, device, float_dtype),
                      cl_dat=convert(cl_dat_np, None), w_dat=convert(w_dat_np, float_dtype),
                      w_ate=convert(w_ate_np, float_dtype),
                      outcome_origins=convert(outcome_origins_np, torch.float64),
                      ba_residuals=convert(ba_residuals_np, float_dtype),
                      d_tv_train=convert(d_tv_train_np, int_dtype),
                      x_tv_train=convert(x_tv_train_np, float_dtype),
                      tv_sub_treat=tv_sub_treat, tv_d_all_values=tv_values,
                      tv_scores_train=_score_tensors(tv_scores_train_np, device, float_dtype))


def _prediction_to_device(weights: Sequence[Any] | NDArray[Any], *, weight_as_sparse: bool,
                          x_tv_pred_np: ArrayLike, tv_scores_pred_np: list[ArrayLike] | None,
                          device: torch.device | str, precision: int, preserve_weight_dtype: bool,
                          ) -> tuple[list[Any], TensorLike, list[TensorLike] | None]:
    """Transfer weights and version covariates for one prediction batch."""
    float_dtype = mcf_cuda.tdtype('float', precision)
    if weight_as_sparse:
        weight_precision = None if preserve_weight_dtype else precision
        rows = [scipy_sparse_to_torch_sparse(weight, weight_precision, device=device)
                for weight in weights]
    else:
        # Ragged rows retain integer donor indices even for homogeneous NumPy inputs.
        value_dtype = None if preserve_weight_dtype else float_dtype
        rows = [[(_input_tensor(row[0], device, torch.int64),
                  _input_tensor(row[1], device, value_dtype)) for row in prediction]
                for prediction in weights]
    x_pred = None if x_tv_pred_np is None else _input_tensor(x_tv_pred_np, device, float_dtype)
    return rows, x_pred, _score_tensors(tv_scores_pred_np, device, float_dtype)


def tensor_to_gpu(weights_l_np: NDArray[Any] | Sequence[Any], *,
                  cl_dat_np: ArrayLike,
                  w_dat_np: ArrayLike,
                  w_ate_np: ArrayLike,
                  y_dat_np: NDArray[Any],
                  weight_as_sparse: bool,
                  iate_m_ate_flag: bool,
                  d_tv_train_np: ArrayLike = None,
                  x_tv_train_np: ArrayLike = None,
                  x_tv_pred_np: ArrayLike = None,
                  tv_sub_treat_np: list[int] | tuple[int, ...] | ArrayLike = None,
                  tv_d_all_values_np: list[int] | tuple[int, ...] | ArrayLike = None,
                  tv_scores_train_np: list[NDArray[Any] | None] | None = None,
                  tv_scores_pred_np: list[NDArray[Any] | None] | None = None,
                  precision: int = 32,
                  device: torch.device | str = 'cuda',
                  preserve_weight_dtype: bool = False,
                  ) -> tuple[torch.Tensor | list[Any],
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             TensorLike,
                             list[TensorLike] | None,
                             list[TensorLike] | None,
                             ]:
    """Convert both donor and prediction inputs for callers that need a single batch."""
    donors = prepare_iate_donors(
        y_dat_np, device=device, precision=precision, cl_dat_np=cl_dat_np, w_dat_np=w_dat_np,
        w_ate_np=w_ate_np if iate_m_ate_flag else None, d_tv_train_np=d_tv_train_np,
        x_tv_train_np=x_tv_train_np if d_tv_train_np is not None else None,
        tv_sub_treat_np=tv_sub_treat_np, tv_d_all_values_np=tv_d_all_values_np,
        tv_scores_train_np=tv_scores_train_np)
    weights, x_pred, scores_pred = _prediction_to_device(
        weights_l_np, weight_as_sparse=weight_as_sparse,
        x_tv_pred_np=x_tv_pred_np if d_tv_train_np is not None else None,
        tv_scores_pred_np=tv_scores_pred_np, device=device, precision=precision,
        preserve_weight_dtype=preserve_weight_dtype)
    return (weights, donors.cl_dat, donors.w_dat, donors.w_ate, donors.y_dat,
            donors.d_tv_train, donors.x_tv_train, x_pred, donors.tv_sub_treat,
            donors.tv_d_all_values, donors.tv_scores_train, scores_pred)


def scipy_sparse_to_torch_sparse(scipy_sparse_matrix: spmatrix,
                                 precision: int | None = 32,
                                 device: torch.device | str = 'cuda',
                                 ) -> torch.Tensor:
    """Convert a SciPy sparse matrix to a torch COO sparse tensor on `device`."""
    dtype = mcf_cuda.tdtype('float', precision) if precision is not None else None
    device = torch.device(device)

    # Ensure COO format (covers csr, csc, etc.)
    coo = scipy_sparse_matrix.tocoo()

    # Build indices (2 x nnz) as int64, without unnecessary copies
    indices_np = np.vstack((coo.row, coo.col)).astype(np.int64, copy=False)
    indices = torch.from_numpy(indices_np)

    values = _input_tensor(coo.data, device, dtype)

    # Respect the caller's sparse checks, including when they are enabled for testing.
    check_invariants = torch.sparse.check_sparse_tensor_invariants.is_enabled()
    sparse_tensor = torch.sparse_coo_tensor(indices, values, size=coo.shape, dtype=dtype,
                                            device=device, check_invariants=check_invariants,
                                            )
    return sparse_tensor


def _weight_storage(weights: Sequence[Any], n_x: int, *, weight_as_sparse: bool,
                    preserve_dtype: bool, rows: slice | None = None) -> tuple[int, int, int, int]:
    """Return weight storage and largest supports for a contiguous range of prediction rows."""
    start, stop, step = (rows if rows is not None else slice(None)).indices(n_x)
    if step != 1:
        raise ValueError('CUDA weight planning requires contiguous prediction rows.')
    largest_arm = 0
    if weight_as_sparse:
        row_bytes = np.zeros(max(stop - start, 0), dtype=np.int64)
        row_support = np.zeros_like(row_bytes)
        for weight in weights:
            if weight.format == 'csr':
                counts = np.diff(weight.indptr[start:stop + 1])
            else:
                counts = np.bincount(weight.tocoo(copy=False).row, minlength=n_x)[start:stop]
            # Count all stored entries, including signed weights, explicit zeros and duplicates.
            largest_arm = max(largest_arm, int(counts.max(initial=0)))
            row_support += counts
            itemsize = weight.dtype.itemsize if preserve_dtype else 4
            row_bytes += np.multiply(counts, 16 + itemsize, dtype=np.int64)
        return (int(row_bytes.sum()), int(row_bytes.max(initial=0)), largest_arm,
                int(row_support.max(initial=0)))

    total_bytes = max_bytes = max_support = 0
    for idx in range(start, stop):
        size = support = 0
        for row in weights[idx]:
            count = len(row[0])
            largest_arm = max(largest_arm, count)
            support += count
            size += 8 * count + (np.asarray(row[1]).nbytes if preserve_dtype else 4 * count)
        total_bytes += size
        max_bytes = max(max_bytes, size)
        max_support = max(max_support, support)
    return total_bytes, max_bytes, largest_arm, max_support


def max_batch_size(n_x: int,
                   weights: Any,
                   max_share_weights: float,
                   weight_as_sparse: bool,
                   gen_cfg: 'GenCfg', *,
                   contrast_bytes_per_row: int = 0,
                   scratch_bytes: int = 0,
                   feature_bytes_per_row: int = 0,
                   ba_columns: int = 0,
                   preserve_weight_dtype: bool = False,
                   device: torch.device | str | int | None = None,
                   show_memory: bool = True,
                   weight_storage: tuple[int, int, int, int] | None = None,
                   ) -> int:
    """Find maximum batch size for CUDA computations."""
    # in gigabytes
    in_gb = 1024 ** -3

    if device is None:
        device = current_cuda_device()
    elif isinstance(device, int):
        device = torch.device('cuda', device)
    else:
        device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('CUDA batch-size calculation requires a CUDA device.')

    props = torch.cuda.get_device_properties(device)
    total_memory = props.total_memory * in_gb

    allocated_memory = torch.cuda.memory_allocated(device=device) * in_gb
    reserved_memory = torch.cuda.memory_reserved(device=device) * in_gb
    reusable_memory = max(reserved_memory - allocated_memory, 0)

    try:
        free_driver_bytes, _ = torch.cuda.mem_get_info(device)
        free_driver_memory = free_driver_bytes * in_gb

        # Driver-free memory excludes PyTorch-reserved cached memory. Since cached
        # memory is reusable by PyTorch, add it back for this batch-size heuristic.
        free_memory = free_driver_memory + reusable_memory
    except RuntimeError:
        free_driver_memory = total_memory - reserved_memory

        # Fallback if cudaMemGetInfo is not available for some reason.
        free_memory = total_memory - allocated_memory

    free_memory = max(free_memory, 0)

    txt = '\n' + f'CUDA device:             {device} ({props.name})'
    txt += '\n' + f'Total GPU memory:        {total_memory:.3f} GB'
    txt += '\n' + f'Allocated GPU memory:    {allocated_memory:.3f} GB'
    txt += '\n' + f'Reserved GPU memory:     {reserved_memory:.3f} GB'
    txt += '\n' + f'Reusable cached memory:  {reusable_memory:.3f} GB'
    txt += '\n' + f'Driver-free GPU memory:  {free_driver_memory:.3f} GB'
    txt += '\n' + f'Usable free GPU memory:  {free_memory:.3f} GB'

    extra_bytes_per_row = feature_bytes_per_row + contrast_bytes_per_row
    if weight_storage is None:
        weight_storage = _weight_storage(weights, n_x, weight_as_sparse=weight_as_sparse,
                                         preserve_dtype=preserve_weight_dtype)
    weight_bytes, largest_row_bytes, largest_arm, largest_support = weight_storage
    largest_row_bytes += extra_bytes_per_row
    if ba_columns:
        # Fit one treatment at a time and retain the normalised rows for this prediction.
        scratch_bytes += mcf_ba_cuda.ba_workspace_bytes_cuda(largest_arm, ba_columns)
        scratch_bytes += 8 * largest_support
    weight_memory = (weight_bytes + n_x * extra_bytes_per_row) * in_gb

    txt += f'\nGPU memory for batched prediction data: {weight_memory:.3f} GB'

    # Guard against degenerate cases.
    scratch_memory = scratch_bytes * in_gb
    if scratch_memory >= free_memory and scratch_bytes:
        raise MemoryError(f'Insufficient free memory on {device} for the IATE workspace. '
                          'Use CPU estimation or select a GPU with more free memory.')
    usable_mem = max(free_memory - scratch_memory, 0) * max(max_share_weights, 1e-6)
    if scratch_bytes:
        txt += f'\nReserved IATE workspace:  {scratch_memory:.3f} GB'
    if usable_mem <= 0 or weight_memory <= 0:
        no_batches = 1
    else:
        no_batches = max(1, ceil(weight_memory / usable_mem))

    batch_max_size = max(1, ceil(n_x / no_batches))
    if largest_row_bytes:
        rows_that_fit = int(usable_mem / (largest_row_bytes * in_gb))
        if rows_that_fit < 1:
            raise MemoryError(f'Insufficient memory on {device} for one IATE prediction row. '
                              'Use CPU estimation or select a GPU with more free memory.')
        batch_max_size = min(batch_max_size, rows_that_fit)
        no_batches = max(1, ceil(n_x / batch_max_size))

    txt += '\n' + f'# of batches: {no_batches}'
    txt += ('\nGPU memory needed for one batch of weight matrix: '
            f'{weight_memory / no_batches:.2f} GB'
            )
    if show_memory:
        mcf_ps.print_mcf(gen_cfg, txt, summary=True)

    return batch_max_size
