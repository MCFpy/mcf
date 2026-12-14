"""
Contains functions for the estimation of various effect.

Created on Mon Jun 19 17:50:33 2023.

# -*- coding: utf-8 -*-
@author: MLechner
"""
from __future__ import annotations

from math import sqrt, pi
from typing import TYPE_CHECKING

try:
    import torch  # type: ignore[import]
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]

from mcf import mcf_version_inference as mcf_vi
from mcf import mcf_cuda as mcf_c
from mcf.mcf_estimation import joint_d_values
from mcf import mcf_print_stats as mcf_ps

if TYPE_CHECKING:
    from mcf.mcf_init import GenCfg
    from mcf.mcf_init_predict import PCfg


def compute_inference_cuda(estimate: torch.Tensor,
                           variance: torch.Tensor, *,
                           var_floor: float = 0.0,
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute inference, CUDA version."""
    est = estimate.to(dtype=torch.float64 if estimate.dtype == torch.float64 else estimate.dtype)
    var = variance.to(dtype=est.dtype)

    est = torch.nan_to_num(est, nan=0.0)
    var = torch.nan_to_num(var, nan=float('nan'))  # Preserve unavailable variance.
    var = torch.clamp(var, min=var_floor)

    stderr = torch.sqrt(var)
    t_val = torch.full_like(est, float('nan'))
    valid = stderr > 0
    t_val[valid] = torch.abs(est[valid]) / stderr[valid]
    p_val = torch.erfc(torch.abs(t_val) / sqrt(2.0))

    return stderr, t_val, p_val


def joint_d_values_cuda(main_values: list[int] | torch.Tensor,
                        sub_values: list[list[int] | torch.Tensor] | torch.Tensor,
                        as_string: bool = False,
                        ) -> list[int] | list[str]:
    """Use the CPU contrast codes for treatment-version values supplied as lists or tensors."""
    def integer_list(values: list[int] | torch.Tensor) -> list[int]:
        """Copy a tensor group to the host once before converting its labels."""
        if torch is not None and isinstance(values, torch.Tensor):
            values = values.tolist()
        return [int(value) for value in values]

    if torch is not None and isinstance(sub_values, torch.Tensor):
        sub_values = sub_values.tolist()
    main_vals = integer_list(main_values)
    sub_vals = [integer_list(group) for group in sub_values]
    return joint_d_values(main_vals, sub_vals, as_string=as_string)


def effect_from_potential_cuda(pot_y: torch.Tensor,
        pot_y_var: torch.Tensor | mcf_vi.VersionVariance | None,
        d_values_in: list[int | float] | torch.Tensor, *,
        se_yes: bool = True,
        continuous: bool = False,
        return_comparison: bool = True,
        sequential: bool = False,
        sequential_dic: dict | None = None,
        effect_var: torch.Tensor | None = None,
        d_sub_values: list[list[int] | torch.Tensor] | torch.Tensor | None = None,
        ) -> tuple[torch.Tensor,
                   torch.Tensor | None,
                   torch.Tensor | None,
                   torch.Tensor | None,
                   torch.Tensor | None,
                   ]:
    """Compute effects and stats from potential outcomes, CUDA version."""
    mcf_c.require_torch()

    device = pot_y.device
    d_values = d_values_in if d_sub_values is None else joint_d_values_cuda(
        d_values_in, d_sub_values)

    label_dtype = torch.int64 if d_sub_values is not None else None
    d_vals = torch.as_tensor(d_values, dtype=label_dtype, device=device)

    if effect_var is not None and (continuous or sequential):
        raise ValueError('Explicit effect variances require discrete treatment contrasts.')
    if effect_var is not None and effect_var.shape != (len(d_values) * (len(d_values)-1) // 2,):
        raise ValueError('Incorrect effect variance shape or comparison count.')

    if sequential:
        if continuous:
            raise NotImplementedError(
                'QIATEs are not yet implemented for continuous treatments.'
            )
        if sequential_dic is None:
            raise ValueError('sequential_dic must be provided if sequential=True.')

        est = pot_y[:, 1] - pot_y[:, 0]
        if se_yes:
            var = pot_y_var[:, 1] + pot_y_var[:, 0]
            stderr, t_val, p_val = compute_inference_cuda(est, var)
        else:
            stderr = t_val = p_val = None

        if return_comparison:
            comparison = torch.empty((est.shape[0], 2),
                                     device=device,
                                     dtype=d_vals.dtype,
                                     )
            for values in sequential_dic.values():
                comparison[values[0], 0] = d_vals[values[2]]
                comparison[values[0], 1] = d_vals[values[1]]
        else:
            comparison = None

        return est, stderr, t_val, p_val, comparison

    if continuous:
        est = pot_y[1:] - pot_y[:-1]
        if se_yes:
            var = mcf_vi.adjacent_effect_variance(pot_y_var)
            stderr, t_val, p_val = compute_inference_cuda(est, var)
        else:
            stderr = t_val = p_val = None

        if return_comparison:
            comparison = torch.stack((d_vals[1:], d_vals[:-1]), dim=1)
        else:
            comparison = None

        return est, stderr, t_val, p_val, comparison

    no_of_treat = len(d_values)
    idx, jnd = torch.triu_indices(no_of_treat, no_of_treat, offset=1, device=device)
    est = pot_y[jnd] - pot_y[idx]

    if se_yes:
        var = mcf_vi.effect_variance(pot_y_var) if effect_var is None else effect_var
        stderr, t_val, p_val = compute_inference_cuda(est, var)
    else:
        stderr = t_val = p_val = None

    if return_comparison:
        comparison = torch.empty((idx.numel(), 2), device=device, dtype=d_vals.dtype)
        comparison[:, 0] = d_vals[jnd]
        comparison[:, 1] = d_vals[idx]
    else:
        comparison = None

    return est, stderr, t_val, p_val, comparison


def weight_var_cuda(w0_dat: torch.Tensor,
                    y0_dat: torch.Tensor,
                    cl_dat: torch.Tensor | None,
                    p_cfg: 'PCfg', *,
                    normalize: bool = True,
                    w_for_diff: torch.Tensor | None = None,
                    w_reference: torch.Tensor | None = None,
                    bootstrap: int = 0,
                    keep_some_0: bool = False,
                    se_yes: bool = True,
                    keep_all: bool = False,
                    precision: int = 32,
                    zero_tol: float = 1e-10,
                    sum_tol: float = 1e-8,
                    residual_dat: torch.Tensor | None = None,
                    auxiliary_residuals: bool = False,
                    keep_point_weights: bool = False,
                    seed: int = 123345,
                    min_obs: int = 5,
                    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Generate weight-based variance, matching the CPU ratio linearization.

    Analytic SEs of normalized means use outcomes centered at their weighted mean.
    Point estimates use the original outcomes. With w_reference, use joint
    ratio linearization for a difference of normalized means. IV-scaled
    weights retain their existing variance calculation. Supplied analytic residuals
    instead use squared final weights, including final difference weights for a contrast.
    keep_point_weights retains all supplied coefficients for the point estimate only;
    variance filtering and its nonparametric regression sample remain unchanged.
    """
    if w_reference is not None:
        if normalize or w_for_diff is not None:
            raise ValueError('Contrast inference requires normalize=False and w_for_diff=None.')
        return weight_var_contrast_cuda(w0_dat, y0_dat, cl_dat, p_cfg, w_reference,
                                       bootstrap=bootstrap, keep_some_0=keep_some_0,
                                       se_yes=se_yes, keep_all=keep_all, precision=precision,
                                       zero_tol=zero_tol, sum_tol=sum_tol,
                                       residual_dat=residual_dat, seed=seed, min_obs=min_obs)

    if (p_cfg.cluster_std and cl_dat is not None and bootstrap < 1
            and w_for_diff is None):
        return weight_var_clustered_cuda(w0_dat, y0_dat, cl_dat, p_cfg,
                                         normalize=normalize, keep_some_0=keep_some_0,
                                         se_yes=se_yes, keep_all=keep_all, precision=precision,
                                         zero_tol=zero_tol, sum_tol=sum_tol,
                                         residual_dat=residual_dat, seed=seed, min_obs=min_obs)

    mcf_c.require_torch()  # Raises error if torch import failed
    device = w0_dat.device
    dtype = mcf_c.tdtype('float', precision)

    w_dat = w0_dat.to(device=device, dtype=dtype).clone()
    y_dat = y0_dat.to(device=device, dtype=dtype).clone()
    cl = cl_dat.to(device=device) if cl_dat is not None else None

    if residual_dat is None:
        residual_vec = None
    else:
        residual_vec = residual_dat.to(device=device, dtype=dtype).reshape(-1)

    # Cluster aggregation for non-bootstrap SEs
    if p_cfg.cluster_std and cl is not None and bootstrap < 1:
        # w_dat already includes any sampling-weight adjustment.
        w_dat, y_dat, _, _, residual_dat = aggregate_cluster_nonzero_w_cuda(
            cl, w_dat, y_dat=y_dat, r_dat=residual_dat, norma=normalize,
            precision=precision, zero_tol=zero_tol, sum_tol=sum_tol,
            )
        if w_for_diff is not None:
            w_dat = w_dat - w_for_diff.to(device=device, dtype=dtype)
        if residual_dat is None:
            residual_vec = None
        else:
            residual_vec = residual_dat.to(device=device, dtype=dtype).reshape(-1)

    # If no SEs, no bootstrap / extra zero handling
    if not se_yes:
        keep_some_0 = False
        bootstrap = 0

    # Optional normalization of weights
    if normalize:
        sum_w_dat = w_dat.sum().abs()
        sum_w_val = float(sum_w_dat)
        close_to_zero = sum_w_val < sum_tol
        close_to_one = abs(sum_w_val - 1.0) < sum_tol
        if not (close_to_zero or close_to_one):
            w_dat = w_dat / sum_w_dat

    w_ret = w_dat.clone()

    if residual_vec is not None and bootstrap < 2 and not auxiliary_residuals:
        if residual_vec.numel() != w_dat.numel() or y_dat.numel() != w_dat.numel():
            raise ValueError('Residuals, weights, and outcomes must have equal length.')
        # Preserve the established regression-residual estimate and arithmetic.
        est = torch.dot(w_dat, y_dat.reshape(-1))
        var = torch.dot(w_dat ** 2, residual_vec ** 2) if se_yes else None
        return est, var, w_ret

    if (not se_yes) and (bootstrap < 1) and (not p_cfg.cond_var) and (not p_cfg.cluster_std):
        est = torch.dot(w_dat, y_dat.reshape(-1))

        return est, None, w_ret

    # Mask of observations to keep
    if keep_all:
        w_pos = torch.ones_like(w_dat, dtype=torch.bool, device=device)
    else:
        # use non-zero only to speed up
        w_pos = w_dat.abs() > zero_tol

    only_copy = bool(torch.all(w_pos))

    # Optionally keep a random subset of zero-weight obs
    if keep_some_0 and not only_copy:
        sum_pos = int(w_pos.sum().item())
        obs_all = int(w_dat.numel())
        sum_0 = obs_all - sum_pos
        zeros_to_keep = int(round(0.05 * obs_all))
        zeros_to_switch = sum_0 - zeros_to_keep

        if zeros_to_switch <= 2:
            only_copy = True
        else:
            zero_idx = (~w_pos).nonzero(as_tuple=False).view(-1)
            zeros_to_switch = min(zeros_to_switch, int(zero_idx.numel()))
            if zeros_to_switch > 0:
                g_cuda = torch.Generator(device=device)
                g_cuda.manual_seed(seed)
                perm = torch.randperm(zero_idx.numel(), generator=g_cuda, device=device,
                                      )[:zeros_to_switch]
                idx_to_true = zero_idx[perm]
                w_pos[idx_to_true] = True

    # Apply mask
    if only_copy:
        w_dat2 = w_dat.clone()
        y_use = y_dat
        cl_use = cl
    else:
        w_dat2 = w_dat[w_pos]
        y_use = y_dat[w_pos]
        cl_use = cl[w_pos] if cl is not None else None

    y_use = y_use.reshape(-1)

    obs = int(w_dat2.numel())
    est = (torch.dot(w_dat, y_dat.reshape(-1)) if keep_point_weights
           else torch.dot(w_dat2, y_use.reshape(-1)))

    if residual_vec is not None and bootstrap < 2 and auxiliary_residuals:
        if residual_vec.numel() != w_dat.numel() or y_dat.numel() != w_dat.numel():
            raise ValueError('Residuals, weights, and outcomes must have equal length.')
        # Use all final weights for the noise variance, independently of point filtering.
        if se_yes:
            weighted_residual = w_dat.to(torch.float64) * residual_vec.to(torch.float64)
            var = torch.dot(weighted_residual, weighted_residual)
            return est, var, w_ret
        return est, None, w_ret

    if obs < min_obs:
        variance = torch.full_like(est, float('nan')) if se_yes else None

        return est, variance, w_ret

    variance: torch.Tensor | None
    if se_yes:
        # Bootstrap SE
        if bootstrap > 1:
            # Precompute cluster info for block bootstrap
            if p_cfg.cluster_std and cl_use is not None:
                cl_sub = cl_use.reshape(-1)
                unique_cl = torch.unique(cl_sub)
                obs_cl = int(unique_cl.numel())
            else:
                cl_sub = None
                unique_cl = None
                obs_cl = 0

            g_cuda = torch.Generator(device=device)
            g_cuda.manual_seed(seed)
            est_b = torch.empty(bootstrap, device=device, dtype=dtype)

            for b_idx in range(bootstrap):
                if p_cfg.cluster_std and cl_sub is not None:
                    # Block bootstrap on clusters
                    idx_cl = torch.randint(low=0, high=obs_cl, size=(obs_cl,), generator=g_cuda,
                                           device=device, dtype=torch.long,
                                           )
                    cl_boot = unique_cl[idx_cl]

                    idx_list: list[torch.Tensor] = []
                    for cl_i in cl_boot:
                        mask = cl_sub == cl_i
                        idx_i = torch.nonzero(mask, as_tuple=False,).view(-1)
                        if idx_i.numel() > 0:
                            idx_list.append(idx_i)
                    if idx_list:
                        idx = torch.cat(idx_list, dim=0)
                    else:
                        idx = torch.empty(0, dtype=torch.long, device=device)
                else:
                    # IID bootstrap
                    idx = torch.randint(low=0, high=obs, size=(obs,), generator=g_cuda,
                                        device=device, dtype=torch.long,
                                        )
                w_b = w_dat2[idx].clone()
                if normalize:
                    sum_w_b = w_b.sum()
                    if abs(float(sum_w_b)) <= sum_tol:
                        return est, torch.full_like(est, float('nan')), w_ret
                    w_b = w_b / sum_w_b

                est_b[b_idx] = torch.dot(w_b, y_use[idx])

            variance = torch.var(est_b, unbiased=False)

        # Analytic SE
        else:
            y_var = y_use
            sum_w_var = w_dat2.sum()
            if normalize and abs(float(sum_w_var)) > sum_tol:
                # Linearize the normalized mean: w_i * (y_i - weighted_mean).
                # Subtract an anchor first to avoid cancellation for large outcome levels.
                y_var = y_var - y_var[0]
                y_var = y_var - torch.dot(w_dat2, y_var) / sum_w_var
            if p_cfg.cond_var:
                sort_ind = torch.argsort(w_dat2, stable=True)
                y_s = y_var[sort_ind]
                w_s = w_dat2[sort_ind]

                if p_cfg.knn:
                    k = int(round(p_cfg.knn_const * sqrt(obs) * 2.0))
                    k = max(p_cfg.knn_min_k, min(k, obs // 2))

                    exp_y_cond_w, var_y_cond_w = knn_weight_moments_cuda(y_s, w_s, k)
                else:
                    band = bandwidth_nw_rule_of_thumb_cuda(w_s,
                                                           kernel=p_cfg.nw_kern, zero_tol=zero_tol,
                                                           ) * p_cfg.nw_bandw
                    exp_y_cond_w = nadaraya_watson_cuda(y_s, w_s, w_s,
                                                        p_cfg.nw_kern, band, zero_tol=zero_tol,
                                                        )
                    var_y_cond_w = nadaraya_watson_cuda((y_s - exp_y_cond_w) ** 2, w_s, w_s,
                                                        p_cfg.nw_kern, band,
                                                        zero_tol=zero_tol,
                                                         )
                variance = torch.dot(w_s ** 2, var_y_cond_w)
                variance = variance + obs * torch.var(w_s * exp_y_cond_w, unbiased=False)
                variance = variance * obs / (obs - 1)
            else:
                variance = obs * torch.var(w_dat2 * y_var, unbiased=False)
                variance = variance * obs / (obs - 1)
    else:
        variance = None

    return est, variance, w_ret


def weight_var_clustered_cuda(w0_dat: torch.Tensor,
                              y_dat: torch.Tensor,
                              cl_dat: torch.Tensor,
                              p_cfg: 'PCfg', *,
                              normalize: bool = True,
                              keep_some_0: bool = False,
                              se_yes: bool = True,
                              keep_all: bool = False,
                              precision: int = 32,
                              zero_tol: float = 1e-10,
                              sum_tol: float = 1e-8,
                              residual_dat: torch.Tensor | None = None,
                              seed: int = 123345,
                              min_obs: int = 5,
                              ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Compute analytical clustered inference from cluster contributions, matching CPU."""
    mcf_c.require_torch()
    device = w0_dat.device
    dtype = mcf_c.tdtype('float', precision)
    weights = w0_dat.to(device=device, dtype=dtype).reshape(-1)
    outcome = y_dat.to(device=device, dtype=dtype).reshape(-1)
    clusters = cl_dat.to(device=device).reshape(-1)
    if weights.numel() != outcome.numel() or weights.numel() != clusters.numel():
        raise ValueError('Weights, outcomes and cluster indicators must have equal length.')
    residual = (None if residual_dat is None
                else residual_dat.to(device=device, dtype=dtype).reshape(-1))
    if residual is not None and residual.numel() != weights.numel():
        raise ValueError('Residuals must contain one value per observation.')

    cluster_values, inverse = torch.unique(clusters, return_inverse=True)
    no_clusters = int(cluster_values.numel())
    nonzero = weights.abs() > zero_tol
    selected = inverse[nonzero]
    weights, outcome = weights[nonzero], outcome[nonzero]
    sum_weights = weights.sum()
    valid_total = abs(float(sum_weights)) > sum_tol
    if normalize and valid_total:
        weights = weights / sum_weights

    def aggregate(values: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(no_clusters, device=device, dtype=dtype)
        return result.scatter_add_(0, selected, values)

    w_ret = aggregate(weights)
    est = torch.dot(weights, outcome)
    if not se_yes:
        return est, None, w_ret
    if not weights.numel() or (normalize and not valid_total):
        return est, torch.full_like(est, float('nan')), w_ret

    if residual is not None:
        residual = residual[nonzero]
        if torch.any((weights * residual).abs() > zero_tol):
            scores = aggregate(weights * residual)
            return est, torch.dot(scores, scores), w_ret

    observed = torch.zeros(no_clusters, device=device, dtype=torch.bool)
    observed[selected] = True
    keep = torch.ones_like(observed) if keep_all else observed
    if keep_some_0 and not keep_all:
        zeros = torch.nonzero(~keep, as_tuple=False).reshape(-1)
        count = min(int(zeros.numel()), round(0.05 * no_clusters))
        if count:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            positions = torch.randperm(zeros.numel(), generator=generator, device=device)[:count]
            keep[zeros[positions]] = True
    obs = int(keep.sum())
    if obs < max(2, min_obs):
        return est, torch.full_like(est, float('nan')), w_ret

    if normalize:
        centered = outcome - outcome[0]
        centered = centered - torch.dot(weights, centered) / weights.sum()
        contributions = weights * centered
    else:
        contributions = weights * outcome
    scores = aggregate(contributions)[keep]
    coordinate = w_ret[keep].clone()
    if p_cfg.cond_var and float(coordinate.max() - coordinate.min()) > zero_tol:
        if float(coordinate[torch.argmax(coordinate.abs())]) < 0:
            coordinate = -coordinate
        order = torch.argsort(coordinate, stable=True)
        scores, coordinate = scores[order], coordinate[order]
        if p_cfg.knn:
            k = int(round(p_cfg.knn_const * sqrt(obs) * 2))
            k = max(p_cfg.knn_min_k, min(k, obs // 2))
            mean_cond, var_cond = knn_weight_moments_cuda(scores, coordinate, k)
        else:
            bandwidth = (bandwidth_nw_rule_of_thumb_cuda(
                coordinate, kernel=p_cfg.nw_kern, zero_tol=zero_tol) * p_cfg.nw_bandw)
            mean_cond = nadaraya_watson_cuda(
                scores, coordinate, coordinate, p_cfg.nw_kern, bandwidth, zero_tol=zero_tol)
            var_cond = nadaraya_watson_cuda(
                (scores - mean_cond)**2, coordinate, coordinate, p_cfg.nw_kern, bandwidth,
                zero_tol=zero_tol)
        variance = var_cond.clamp_min(0.0).sum() + obs * torch.var(mean_cond, unbiased=False)
    else:
        variance = obs * torch.var(scores, unbiased=False)
    variance = variance * obs / (obs - 1)
    return est, variance, w_ret



def weight_var_contrast_cuda(w_diff: torch.Tensor,
                             y_dat: torch.Tensor,
                             cl_dat: torch.Tensor | None,
                             p_cfg: 'PCfg',
                             w_reference: torch.Tensor, *,
                             bootstrap: int = 0,
                             keep_some_0: bool = False,
                             se_yes: bool = True,
                             keep_all: bool = False,
                             precision: int = 32,
                             zero_tol: float = 1e-10,
                             sum_tol: float = 1e-8,
                             residual_dat: torch.Tensor | None = None,
                             seed: int = 123345,
                             min_obs: int = 5,
                             ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Compute the joint contrast variance on the input tensor's device.

    Match weight_var_contrast, including joint resampling, component normalization,
    conditional moments of linearized contributions and aggregation by cluster.
    """
    mcf_c.require_torch()
    device, dtype = w_diff.device, mcf_c.tdtype('float', precision)
    w_diff = w_diff.to(device=device, dtype=dtype).reshape(-1)
    w_b = w_reference.to(device=device, dtype=dtype).reshape(-1)
    y_dat = y_dat.to(device=device, dtype=dtype).reshape(-1)
    if w_diff.shape != w_b.shape or w_diff.shape != y_dat.shape:
        raise ValueError('Contrast weights, reference weights and outcomes must have equal length.')
    cl_use = None if cl_dat is None else cl_dat.to(device=device).reshape(-1)
    if cl_use is not None and cl_use.numel() != y_dat.numel():
        raise ValueError('Cluster indicators and outcomes must have equal length.')

    w_a = w_diff + w_b
    est = torch.dot(w_diff, y_dat)
    w_ret = w_diff.clone()
    clustered = p_cfg.cluster_std and cl_use is not None
    if clustered and bootstrap < 2:
        clusters, inverse_all = torch.unique(cl_use, return_inverse=True)
        w_ret = torch.zeros(clusters.numel(), device=device, dtype=dtype)
        w_ret.scatter_add_(0, inverse_all, w_diff)
    if not se_yes:
        return est, None, w_ret
    if residual_dat is not None and bootstrap < 2:
        residual = residual_dat.to(device=device, dtype=torch.float64).reshape(-1)
        if residual.numel() != w_diff.numel():
            raise ValueError('Residuals and contrast weights must have equal length.')
        contribution = w_diff.to(torch.float64) * residual
        if clustered:
            cluster_contribution = torch.zeros(clusters.numel(), device=device,
                                               dtype=torch.float64)
            cluster_contribution.scatter_add_(0, inverse_all, contribution)
            contribution = cluster_contribution
        return est, torch.dot(contribution, contribution), w_ret
    if not bool(torch.any(w_diff != 0)):
        variance = 0.0 if abs(float(w_b.sum())) > sum_tol else float('nan')
        return est, torch.full_like(est, variance), w_ret

    keep = torch.ones_like(w_diff, dtype=torch.bool) if keep_all else (
        (w_a.abs() > zero_tol) | (w_b.abs() > zero_tol))
    if keep_some_0 and not keep_all:
        zeros = torch.nonzero(~keep, as_tuple=False).reshape(-1)
        count = min(zeros.numel(), round(0.05 * w_diff.numel()))
        if count:
            generator_keep = torch.Generator(device=device)
            generator_keep.manual_seed(seed)
            order = torch.randperm(zeros.numel(), generator=generator_keep, device=device)
            keep[zeros[order[:count]]] = True
    w_a, w_b, y_use = w_a[keep], w_b[keep], y_dat[keep]
    difference = w_diff[keep]
    if not y_use.numel():
        return est, torch.full_like(est, float('nan')), w_ret

    y_use = y_use - y_use[0]
    ay, by = w_a * y_use, w_b * y_use
    if clustered:
        clusters, inverse = torch.unique(cl_use[keep], return_inverse=True)
        count = clusters.numel()
        a_cluster = torch.zeros(count, device=device, dtype=dtype)
        b_cluster = torch.zeros_like(a_cluster)
        ay_cluster = torch.zeros_like(a_cluster)
        by_cluster = torch.zeros_like(a_cluster)
        diff_cluster = torch.zeros_like(a_cluster)
        a_cluster.scatter_add_(0, inverse, w_a)
        b_cluster.scatter_add_(0, inverse, w_b)
        ay_cluster.scatter_add_(0, inverse, ay)
        by_cluster.scatter_add_(0, inverse, by)
        diff_cluster.scatter_add_(0, inverse, difference)
        w_a, w_b, ay, by = a_cluster, b_cluster, ay_cluster, by_cluster
        difference = diff_cluster

    obs = w_a.numel()
    sum_a, sum_b = w_a.sum(), w_b.sum()
    if (obs < max(2, min_obs)
            or abs(float(sum_a)) <= sum_tol or abs(float(sum_b)) <= sum_tol):
        return est, torch.full_like(est, float('nan')), w_ret

    if bootstrap > 1:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        estimates = torch.empty(bootstrap, device=device, dtype=dtype)
        for idx in range(bootstrap):
            sample = torch.randint(0, obs, (obs,), generator=generator, device=device)
            den_a, den_b = w_a[sample].sum(), w_b[sample].sum()
            if abs(float(den_a)) <= sum_tol or abs(float(den_b)) <= sum_tol:
                return est, torch.full_like(est, float('nan')), w_ret
            estimates[idx] = (sum_a * ay[sample].sum() / den_a
                              - sum_b * by[sample].sum() / den_b)
        return est, torch.var(estimates, unbiased=False), w_ret

    mean_a, mean_b = ay.sum() / sum_a, by.sum() / sum_b
    influence = (ay - w_a * mean_a) - (by - w_b * mean_b)
    if p_cfg.cond_var and float(difference.max() - difference.min()) > zero_tol:
        # Match the CPU orientation for invariance to reversing the contrast.
        if float(difference[torch.argmax(difference.abs())]) < 0:
            difference = -difference
        order = torch.argsort(difference, stable=True)
        influence, difference = influence[order], difference[order]
        if p_cfg.knn:
            k = int(round(p_cfg.knn_const * sqrt(obs) * 2))
            k = max(p_cfg.knn_min_k, min(k, obs // 2))
            mean_cond, var_cond = knn_weight_moments_cuda(
                influence, difference, k, weight_scale=(w_a.abs() + w_b.abs())[order])
        else:
            bandwidth = (bandwidth_nw_rule_of_thumb_cuda(
                difference, kernel=p_cfg.nw_kern, zero_tol=zero_tol) * p_cfg.nw_bandw)
            mean_cond = nadaraya_watson_cuda(
                influence, difference, difference, p_cfg.nw_kern, bandwidth, zero_tol=zero_tol)
            var_cond = nadaraya_watson_cuda(
                (influence - mean_cond)**2, difference, difference, p_cfg.nw_kern, bandwidth,
                zero_tol=zero_tol)
        variance = var_cond.clamp_min(0.0).sum() + obs * torch.var(mean_cond, unbiased=False)
    else:
        variance = obs * torch.var(influence, unbiased=False)
    variance = variance * obs / (obs - 1)
    return est, variance, w_ret


def aggregate_cluster_nonzero_w_cuda(cl_dat: torch.Tensor,
                                     w_dat: torch.Tensor, *,
                                     y_dat: torch.Tensor | None = None,
                                     r_dat: torch.Tensor | None = None,
                                     norma: bool = True,
                                     w2_dat: torch.Tensor | None = None,
                                     sweights: torch.Tensor | None = None,
                                     y2_compute: bool = False,
                                     precision: int = 32,
                                     zero_tol: float = 1e-10,
                                     sum_tol: float = 1e-8,
                                     ) -> tuple[torch.Tensor,
                                                torch.Tensor | None,
                                                torch.Tensor | None,
                                                torch.Tensor | None,
                                                torch.Tensor | None,
                                                ]:
    """Aggregate weighted cluster means (CUDA version).

    Parameters
    ----------
    cl_dat : Tensor, shape (n,). Cluster indicators.
    w_dat : Tensor, shape (n,). Weights.
    y_dat : Tensor, shape (n,) or (n, q). Outcomes (optional).
    r_dat : Tensor, shape (n,) or (n, 1). Residuals (optional).
    norma : bool. If True, normalize aggregated weights to sum to 1.
    w2_dat : Tensor, shape (n,). Second set of weights (optional).
    sweights : Tensor, shape (n,). Additional (sampling) weights (optional).
    y2_compute : bool. If True, compute second set of aggregated outcomes.
    precision : int. Floating precision selector for mcf_c.tdtype.
    zero_tol : float. Threshold below which weights are treated as zero.
    sum_tol : float. Tolerance for checking sums close to 1.

    Returns
    -------
    w_agg : Tensor, shape (n_clusters,). Aggregated weights (possibly normalized).
    y_agg : Tensor or None, shape (n_clusters, q). Aggregated outcomes.
    w2_agg : Tensor or None, shape (n_clusters,). Second set of aggregated weights.
    y2_agg : Tensor or None, shape (n_clusters, q). Second set of aggregated outcomes.
    r_agg : Tensor or None, shape (n_clusters, 1). Second set of aggregated outcomes.
    """
    mcf_c.require_torch()
    device = cl_dat.device
    dtype = mcf_c.tdtype('float', precision)

    cl_flat = cl_dat.reshape(-1)
    w_flat = w_dat.reshape(-1)

    if y2_compute and w2_dat is None:
        raise ValueError('y2_compute=True requires w2_dat to be provided.')

    # Unique clusters
    cluster_vals = torch.unique(cl_flat)
    n_clusters = cluster_vals.numel()

    # Mask for “positive” (non-negligible) weights
    w_pos = w_flat.abs() > zero_tol

    # Handle outcomes
    if y_dat is not None:
        if y_dat.ndim == 1:
            y_dat = y_dat.reshape(-1, 1)
        else:
            y_dat = y_dat.reshape(-1, y_dat.shape[1])
        q_obs = y_dat.shape[1]
        y_dat = y_dat.to(device=device, dtype=dtype)
        y_agg = torch.zeros((n_clusters, q_obs), device=device, dtype=dtype,)
    else:
        y_agg = None
        q_obs = 0  # not used if y_dat is None

    if r_dat is not None:
        if r_dat.ndim == 1:
            r_dat = r_dat.reshape(-1, 1)
        else:
            r_dat = r_dat.reshape(-1, r_dat.shape[1])
        r_dat = r_dat.to(device=device, dtype=dtype)

    if r_dat is None:
        r_agg = None
    else:
        r_agg = torch.zeros((n_clusters, 1), device=device, dtype=dtype,)

    # Second outcomes
    if y2_compute and y_dat is not None:
        y2_agg = torch.zeros((n_clusters, q_obs), device=device, dtype=dtype,)
    else:
        y2_agg = None

    # Second weight set
    if w2_dat is not None:
        w2_flat = w2_dat.to(device=device, dtype=dtype).reshape(-1)
        w2_agg = torch.zeros(n_clusters, device=device, dtype=dtype)
        w2_pos = w2_flat.abs() > zero_tol
    else:
        w2_flat = w2_agg = w2_pos = None

    # Optional sampling weights
    if sweights is not None:
        sweights_flat = sweights.to(device=device, dtype=dtype).reshape(-1)
    else:
        sweights_flat = None

    # Aggregation loop over clusters
    w_agg = torch.zeros(n_clusters, device=device, dtype=dtype)

    for j, cl_val in enumerate(cluster_vals):
        in_cluster = cl_flat == cl_val
        in_cluster_pos = in_cluster & w_pos

        if not torch.any(in_cluster_pos):
            continue

        # Main weight aggregation
        w_cluster = w_flat[in_cluster_pos]
        w_agg[j] = w_cluster.sum()

        if r_agg is not None:
            r_cluster = r_dat[in_cluster_pos, :]
            if sweights_flat is None:
                eff_w = w_cluster
            else:
                eff_w = w_cluster * sweights_flat[in_cluster_pos].reshape(-1)

            # Weighted mean over all outcome dimensions at once
            # shape: (1, n_in_cluster) @ (n_in_cluster, q_obs) -> (1, q_obs)
            num = eff_w.unsqueeze(0) @ r_cluster
            r_agg[j, :] = (num / w_agg[j]).squeeze(0)

        # Aggregated outcomes (first set)
        if y_dat is not None:
            y_cluster = y_dat[in_cluster_pos, :]
            if sweights_flat is None:
                eff_w = w_cluster
            else:
                eff_w = w_cluster * sweights_flat[in_cluster_pos].reshape(-1)

            # Weighted mean over all outcome dimensions at once
            # shape: (1, n_in_cluster) @ (n_in_cluster, q_obs) -> (1, q_obs)
            num = eff_w.unsqueeze(0) @ y_cluster
            y_agg[j, :] = (num / w_agg[j]).squeeze(0)

        # Second weight set and outcomes
        if w2_flat is not None:
            # Note: sum over all in_cluster (as in original code)
            w2_agg[j] = w2_flat[in_cluster].sum()

            if y2_compute and y_dat is not None:
                in_cluster_pos2 = in_cluster & w2_pos
                if torch.any(in_cluster_pos2):
                    y_cluster2 = y_dat[in_cluster_pos2, :]
                    if sweights_flat is None:
                        eff_w2 = w2_flat[in_cluster_pos2]
                    else:
                        eff_w2 = (w2_flat[in_cluster_pos2]
                                  * sweights_flat[in_cluster_pos2].reshape(-1)
                                  )
                    num2 = eff_w2.unsqueeze(0) @ y_cluster2
                    y2_agg[j, :] = (num2 / w2_agg[j]).squeeze(0)

    # Optional normalization of aggregated weights to sum to 1
    if norma:
        sum_w_agg = w_agg.sum()
        sum_w_agg_val = sum_w_agg.item()
        if not -sum_tol < sum_w_agg_val < sum_tol:
            w_agg = w_agg / sum_w_agg_val

        if w2_agg is not None:
            sum_w2_agg = w2_agg.sum()
            sum_w2_agg_val = sum_w2_agg.item()
            if not 1.0 - sum_tol < sum_w2_agg_val < 1.0 + sum_tol:
                w2_agg = w2_agg / sum_w2_agg_val

    return w_agg, y_agg, w2_agg, y2_agg, r_agg


def knn_weight_moments_cuda(data: torch.Tensor, coordinate: torch.Tensor, k: int, *,
                            weight_scale: torch.Tensor | None = None,
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate conditional moments from full tied neighbourhoods on the current device."""
    n = data.numel()
    q = coordinate.to(torch.float64).contiguous()
    values = data.to(torch.float64)
    scale = q.abs() if weight_scale is None else weight_scale.to(torch.float64)
    if weight_scale is not None:
        # Equal conditioning coefficients must share their numerical resolution.
        groups, counts = torch.unique_consecutive(q, return_counts=True)
        if groups.numel() < n:
            scale = torch.segment_reduce(scale, 'max', lengths=counts).repeat_interleave(counts)
    radius = torch.finfo(torch.float32).eps * scale
    lower, upper = q - radius, q + radius
    # Equal opposite extremes have no unique sign convention. Keep their windows symmetric.
    symmetric = (q[0] < 0) & (q[-1] > 0) & ((q[0] + q[-1]).abs() <= radius[0] + radius[-1])
    # Stop at directly overlapping intervals. Pairwise overlap is not transitive.
    left = torch.searchsorted(upper.cummax(dim=0).values, lower)
    right = torch.searchsorted(lower.flip((0,)).cummin(dim=0).values.flip((0,)), upper,
                               right=True) - 1
    middle = left + right  # Twice the midrank.
    k = min(k, n)
    width = (k + symmetric * ((middle - k + 1) % 2)).clamp(max=n)
    start = torch.where(symmetric, (middle - width + 1) // 2, middle // 2 - (k - 1) // 2)
    start = torch.minimum(start.clamp_min(0), n - width)
    stop = right[start + width - 1] + 1
    start = left[start]
    length = stop - start

    anchor = values.median()
    centered = values - anchor
    sums = torch.cat((values.new_zeros(1), centered.cumsum(dim=0)))
    squares = torch.cat((values.new_zeros(1), centered.square().cumsum(dim=0)))
    mean = (sums[stop] - sums[start]) / length
    variance = (squares[stop] - squares[start]) / length - mean.square()
    # A large earlier outcome or a nearly constant window can exhaust prefix-sum precision.
    unstable = variance <= (32 * sqrt(torch.finfo(torch.float64).eps) * squares[stop] / length)
    mean = mean + anchor
    if unstable.any():
        changes = torch.cat((start.new_zeros(1), (values[1:] != values[:-1]).cumsum(dim=0)))
        flat = unstable & (changes[stop - 1] == changes[start])
        mean[flat], variance[flat] = values[start[flat]], 0
        repair = unstable & ~flat
        bounds = torch.stack((start[repair], stop[repair]), dim=1)
        unique, inverse = torch.unique(bounds, dim=0, return_inverse=True)
        if unique.numel():
            means, variances = [], []
            for lo, hi in unique.tolist():
                part = values[lo:hi]
                var, avg = torch.var_mean(part - part[0], unbiased=False)
                means.append(avg + part[0])
                variances.append(var)
            mean[repair] = torch.stack(means)[inverse]
            variance[repair] = torch.stack(variances)[inverse]
    return mean.to(data.dtype), variance.clamp_min(0).to(data.dtype)


def moving_avg_mean_var_cuda(data: torch.Tensor,
                             k: int,
                             mean_and_var: bool = True,
                             precision: int = 32,
                             ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute moving average of mean and variance (CUDA/version-agnostic).

    Parameters
    ----------
    data : Tensor. 1d dependent variable. Typically sorted.
    k : int. Number of neighbours in the moving window.
    mean_and_var : bool. Whether to compute both mean and variance.

    Returns
    -------
    mean : Tensor, same length as data.
    var : Tensor if mean_and_var is True, otherwise None.
    """
    mcf_c.require_torch()
    if data.ndim != 1:
        raise TypeError('moving_avg_mean_var_cuda expects a 1d tensor.')

    device = data.device
    dtype = mcf_c.tdtype('float', precision)

    # Ensure correct dtype on same device
    data = data.to(device=device, dtype=dtype)

    obs = data.shape[0]
    k = int(k)

    if k <= 0:
        raise ValueError('k must be a positive integer.')

    if k >= obs:
        mean_val = data.mean()
        mean = torch.full((obs,), mean_val, device=device, dtype=dtype)
        if mean_and_var:
            var_val = data.var(unbiased=False)
            var = torch.full((obs,), var_val, device=device, dtype=dtype,)
        else:
            var = None

        return mean, var

    # Rolling mean via cumulative sum
    cumsum = torch.cumsum(data, dim=0)
    cumsum[k:] = cumsum[k:] - cumsum[:-k]
    mean = cumsum[k - 1:] / k

    if mean_and_var:
        data_s = data ** 2
        cumsum_s = torch.cumsum(data_s, dim=0)
        cumsum_s[k:] = cumsum_s[k:] - cumsum_s[:-k]
        mean_s = cumsum_s[k - 1:] / k
        var = mean_s - mean ** 2
    else:
        var = None

    # Pad to original length by repeating edge values
    pad_before = (obs - mean.shape[0]) // 2
    pad_after = obs - mean.shape[0] - pad_before

    if pad_before > 0 or pad_after > 0:
        mean = torch.cat([mean[0].view(1).repeat(pad_before),
                          mean,
                          mean[-1].view(1).repeat(pad_after),
                          ],
                         )
        if mean_and_var:
            var = torch.cat([var[0].view(1).repeat(pad_before),
                             var,
                             var[-1].view(1).repeat(pad_after),
                             ],
                            )
    return mean, var


def bandwidth_nw_rule_of_thumb_cuda(data: torch.Tensor,
                                    kernel: int = 1,
                                    zero_tol: float = 1e-10,
                                    ) -> torch.Tensor:
    """Rule-of-thumb bandwidth for NW kernel regression (CUDA-friendly).

    Li & Racine (2004), Nonparametric Econometrics, bottom of p. 66.

    Returns
    -------
    bandwidth : 0-dim tensor (scalar) on same device/dtype as data.
    """
    data = data.reshape(-1)
    obs = data.shape[0]

    if obs < 5:
        raise ValueError(f'Only {obs} observations for bandwidth selection.')

    device = data.device
    dtype = data.dtype

    # IQR / 1.349
    q = torch.tensor([0.75, 0.25], device=device, dtype=dtype)
    q75, q25 = torch.quantile(data, q)
    iqr = (q75 - q25) / 1.349

    # Standard deviation
    std = torch.std(data, correction=0)

    # sss = min(std, iqr) if iqr > zero_tol else std  (all in tensor-land)
    sss = torch.where(iqr > zero_tol, torch.minimum(std, iqr), std,)
    # Basic ROT bandwidth
    bandwidth = sss * (obs ** -0.2)

    # Kernel-specific constants
    if kernel == 1:        # Epanechnikov
        bandwidth = bandwidth * 2.34
    elif kernel == 2:      # Gaussian
        bandwidth = bandwidth * 1.06

    # Enforce lower bound: if bandwidth < zero_tol -> set to 1.0
    one = torch.tensor(1.0, device=device, dtype=dtype)
    bandwidth = torch.where(bandwidth < zero_tol, one, bandwidth)

    return bandwidth



def nadaraya_watson_cuda(y_dat: torch.Tensor,
                         x_dat: torch.Tensor,
                         grid: torch.Tensor,
                         kernel: int,
                         bandwidth: float | torch.Tensor, *,
                         zero_tol: float = 1e-10,
                         ) -> torch.Tensor:
    """Compute Nadaraya-Watson one dimensional nonparametric regression (cuda).

    Parameters
    ----------
    y_dat : Tensor. Dependent variable.
    x_dat :  Tensor. Independent variable.
    grid : Tensor. Values of x for which to create predictions.
    kernel : Int. 1: Epanechikov  2: Normal.
    bandwidth : Float. Bandwidth.

    Returns
    -------
    estimate : Tensor. Estimated quantity.

    """
    return _kernel_grid_cuda(x_dat, grid, kernel, bandwidth, y_dat=y_dat, min_density=zero_tol)


def kernel_density_cuda(data: torch.Tensor,
                        grid: torch.Tensor,
                        kernel: int,
                        bandwidth: float | torch.Tensor,
                        ) -> torch.Tensor:
    """Compute nonparametric density estimate on a grid (CUDA version).

    Parameters
    ----------
    data : Tensor, shape (n,) or (n, 1). Sample points.
    grid : Tensor, shape (m,) or (m, 1). Evaluation grid.
    kernel : int. 1: Epanechnikov, 2: Gaussian (as in kernel_proc_cuda).
    bandwidth : float or 0-dim tensor. Bandwidth.

    Returns
    -------
    f_grid : Tensor, shape (m,). Estimated density at grid points.
    """
    return _kernel_grid_cuda(data, grid, kernel, bandwidth)


def kernel_density_y_cuda(y_dat: torch.Tensor,
                          x_dat: torch.Tensor,
                          grid: torch.Tensor,
                          kernel: int,
                          bandwidth: float | torch.Tensor,
                          ) -> torch.Tensor:
    """Estimate E[y * K((x - grid) / h)] style quantity (CUDA version).

    Parameters
    ----------
    y_dat : Tensor with one row per observation. Weights can be shared across grid points
        or supplied separately for each point. One grid point also accepts multiple columns.
    x_dat : Tensor with one coordinate per observation.
    grid : Tensor of evaluation points.
    kernel : int. 1: Epanechnikov, 2: Gaussian.
    bandwidth : Positive scalar.

    Returns
    -------
    Tensor of weighted densities, with the original scalar result for two 1d inputs of
    observations and one grid point.
    """
    result = _kernel_grid_cuda(x_dat, grid, kernel, bandwidth, y_dat=y_dat)
    return result.squeeze(-1) if y_dat.ndim == 1 else result


def _kernel_grid_cuda(data: torch.Tensor, grid: torch.Tensor, kernel: int,
                      bandwidth: float | torch.Tensor, *, y_dat: torch.Tensor | None = None,
                      min_density: float | None = None) -> torch.Tensor:
    """Evaluate each grid block once for the density, weighted density or their ratio."""
    mcf_c.require_torch()
    x = data.reshape(-1)
    grid = grid.reshape(-1).to(x)
    bw = torch.as_tensor(bandwidth, device=x.device, dtype=x.dtype)
    if bw <= 0:
        raise ValueError(f'Bandwidth must be positive, got {float(bw)}.')
    if y_dat is not None:
        if y_dat.ndim not in (1, 2):
            raise TypeError('y_dat must be 1d or 2d.')
        if y_dat.shape[0] != x.numel():
            raise ValueError('First dimension of y_dat and x_dat must match.')
        y = y_dat.unsqueeze(1) if y_dat.ndim == 1 else y_dat
        n_grid = y.shape[1] if grid.numel() == 1 else grid.numel()
        y = y.to(x).expand(-1, n_grid)
    else:
        n_grid, y = grid.numel(), None

    # Limit one kernel matrix to 4 MiB, or one donor column for very large samples.
    dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    result = torch.empty(n_grid, device=x.device, dtype=dtype)
    bytes_per_column = max(1, x.numel()) * result.element_size()
    block_size = max(1, (4 * 1024**2) // bytes_per_column)
    shared_weights = None
    if grid.numel() == 1 and n_grid > 1:
        # All outcome columns at a single point share one column of kernel weights.
        shared_weights = kernel_proc_cuda((x[:, None] - grid) / bw, kernel)
    for start in range(0, max(1, n_grid), block_size):
        cols = slice(start, start + block_size)
        weights = shared_weights
        if weights is None:
            weights = kernel_proc_cuda((x[:, None] - grid[cols]) / bw, kernel)
        if y is None:
            result[cols] = weights.mean(dim=0) / bw
        else:
            weighted = (weights * y[:, cols]).mean(dim=0) / bw
            if min_density is not None:
                density = weights.mean(dim=0) / bw
                weighted = weighted / density.clamp_min(min_density)
            result[cols] = weighted
        del weights
    return result


def kernel_proc_cuda(data: torch.Tensor, kernel: int) -> torch.Tensor:
    """Feed data through kernel for nonparametric estimation (cuda version).

    This function works for matrices and vectors.

    Parameters
    ----------
    data : Tensor. Data.
    kernel : Int. 1: Epanechikov  2: Normal.

    Returns
    -------
    y : Tensor. Kernel applied to data.

    """
    if kernel == 1:
        abs_data = data.abs()
        inside = abs_data < 1
        y_dat = torch.zeros_like(data)
        y_dat[inside] = 0.75 * (1.0 - abs_data[inside] ** 2)

        return y_dat

    if kernel == 2:  # This works for matrices
        # Gaussian kernel: (1/sqrt(2π)) * exp(-u^2 / 2)
        inv_sqrt_2pi = 1.0 / sqrt(2.0 * pi)

        return inv_sqrt_2pi * torch.exp(-0.5 * data ** 2)

    raise ValueError('Only Epanechikov and normal kernel supported.')



def analyse_weights_cuda(weights: torch.Tensor | list[torch.Tensor],
                         title: str | None,
                         gen_cfg: 'GenCfg',
                         p_cfg: 'PCfg', *,
                         n_total: int | None = None,
                         gen_tv_total_treat: int | None = None,
                         ate: bool = True,
                         continuous: bool = False,
                         no_of_treat_cont: int | None = None,
                         d_values_cont: torch.Tensor | None = None,
                         precision: int = 32,
                         iv: bool = False,
                         sum_tol: float = 1e-8,
                         zero_tol: float = 1e-10,
                         line_length: int = 100,
                         min_obs: int = 5,
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                    torch.Tensor, torch.Tensor, torch.Tensor,
                                    torch.Tensor, torch.Tensor, torch.Tensor,
                                    str,
                                    ]:
    """Describe the weights (CUDA version)."""
    mcf_c.require_torch()
    device = weights[0].device if isinstance(weights, list) else weights.device
    float_dtype = mcf_c.tdtype('float', precision)
    int_dtype = mcf_c.tdtype('int', precision)

    txt = ''

    if ate:
        txt += '\n' * 2 + '=' * line_length
        if iv:
            txt += '\nAnalysis of weights: '
        else:
            txt += '\nAnalysis of weights (normalised to add to 1): '
        if title is not None:
            txt += title

    if continuous:
        if no_of_treat_cont is None:
            raise ValueError('no_of_treat_cont must be provided when '
                             'continuous is True.'
                             )
    if gen_tv_total_treat is None:
        no_of_treat = no_of_treat_cont if continuous else gen_cfg.no_of_treat
    else:
        no_of_treat = gen_tv_total_treat

    # Allocate result containers on correct device / dtype
    nonzero = torch.zeros(no_of_treat, device=device, dtype=int_dtype,)
    equal_0 = torch.zeros_like(nonzero)

    mean_nonzero = torch.zeros( no_of_treat, device=device, dtype=float_dtype,)
    std_pos = torch.zeros_like(mean_nonzero)
    gini_all = torch.zeros_like(mean_nonzero)
    gini_nonzero = torch.zeros_like(mean_nonzero)

    share_largest_q = torch.zeros((no_of_treat, 3), device=device, dtype=float_dtype,)
    sum_larger = torch.zeros((no_of_treat, len(p_cfg.q_w)), device=device, dtype=float_dtype,)
    obs_larger = torch.zeros_like(sum_larger)

    # Quantiles for "largest q" shares
    quantiles = torch.tensor([0.99, 0.95, 0.90], device=device, dtype=float_dtype,)
    few_obs_flag = False

    for j in range(no_of_treat):
        row = weights[j]
        total = row.sum()
        sum_j = float(total)

        close_to_one = abs(sum_j - 1.0) < sum_tol
        close_to_zero = abs(sum_j) < zero_tol

        if (not (close_to_one or close_to_zero)) and (not iv):
            w_j = row / total
        else:
            w_j = row

        # Positive / relevant weights (by absolute value > sum_tol)
        w_pos = w_j[torch.abs(w_j) > zero_tol]
        n_pos = int(w_pos.numel())
        n_all = w_j.numel() if n_total is None else n_total

        nonzero[j] = n_pos
        equal_0[j] = n_all - n_pos

        if n_pos > 0:
            mean_nonzero[j] = w_pos.mean()
            std_pos[j] = w_pos.std(unbiased=False)

            gini_all[j] = gini_coeff_pos_cuda(w_j, zero_tol=zero_tol, n_total=n_all)
            gini_nonzero[j] = gini_coeff_pos_cuda(w_pos, zero_tol=zero_tol)

            w_pos_abs = w_pos.abs()
            w_pos_sum = w_pos_abs.sum()

            if n_pos > min_obs:
                qqq = torch.quantile(w_pos_abs, quantiles)
                for i in range(3):
                    thr = qqq[i] - zero_tol
                    share_largest_q[j, i] = w_pos_abs[w_pos_abs >= thr].sum() / w_pos_sum * 100.0

                for idx_q, val in enumerate(p_cfg.q_w):
                    thr = val - zero_tol
                    mask = w_pos_abs >= thr
                    sum_larger[j, idx_q] = w_pos_abs[mask].sum() / w_pos_sum * 100.0
                    obs_larger[j, idx_q] = mask.sum().float() / n_pos * 100.0
            else:
                if gen_cfg.with_output:
                    few_obs_flag = True
        else:
            # No positive weights at all in this group
            if gen_cfg.with_output:
                few_obs_flag = True

    if few_obs_flag and gen_cfg.with_output:
        txt += '\nLess than 5 observations in some groups.'

    if ate:
        txt += mcf_ps.txt_weight_stat(nonzero=nonzero, equalzero=equal_0, mean_nonzero=mean_nonzero,
                                      std_nonzero=std_pos, gini_all=gini_all,
                                      gini_nonzero=gini_nonzero,
                                      share_largest_q=share_largest_q, sum_larger=sum_larger,
                                      obs_larger=obs_larger, gen_cfg=gen_cfg, p_cfg=p_cfg,
                                      continuous=continuous, d_values_cont=d_values_cont,
                                      )
    return (nonzero, equal_0, mean_nonzero, std_pos, gini_all, gini_nonzero, share_largest_q,
            sum_larger, obs_larger, txt,
            )


def gini_coeff_pos_cuda(x_dat: torch.Tensor, zero_tol: float = 1e-10, *,
                        n_total: int | None = None) -> torch.Tensor:
    """Compute Gini coefficient of absolute tensor values."""
    mcf_c.require_torch()

    x_flat = torch.abs(x_dat.reshape(-1))
    sss = x_flat.sum()

    if not (sss > zero_tol).item():
        return torch.zeros((), device=x_flat.device, dtype=x_flat.dtype)

    x_sorted = torch.sort(x_flat).values
    n_obs = x_sorted.numel() if n_total is None else n_total
    # Implicit zeros precede every stored absolute weight in the sorted sample.
    first_rank = n_obs - x_sorted.numel() + 1
    ranks = torch.arange(first_rank, n_obs + 1, device=x_flat.device, dtype=x_flat.dtype)

    return 2 * torch.sum(ranks * x_sorted) / (n_obs * sss) - (n_obs + 1) / n_obs
