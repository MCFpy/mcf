"""CUDA inference for treatment versions and adjacent doses, retaining outcomes on the device."""
from math import sqrt
from typing import TYPE_CHECKING

import torch

from mcf import mcf_estimation_cuda as generic
from mcf.mcf_version_inference import VersionVariance, independent_block

if TYPE_CHECKING:
    from mcf.mcf_init_predict import PCfg


def joint_mean_variance_cuda(weights: torch.Tensor,
                             signs: torch.Tensor,
                             outcome: torch.Tensor,
                             p_cfg: 'PCfg', *,
                             bootstrap: int,
                             keep_all: bool,
                             zero_tol: float,
                             sum_tol: float,
                             population_size: int | None = None,
                             population_indices: torch.Tensor | None = None,
                             seed: int = 123345,
                             min_obs: int = 5,
                             clusters: torch.Tensor | None = None) -> torch.Tensor:
    """Use paired rows and joint ratio influences, matching the CPU algorithm."""
    outcome = outcome.reshape(-1)
    if weights.ndim != 2 or weights.shape != (signs.numel(), outcome.numel()):
        raise ValueError('Incompatible component weights, signs and outcome dimensions.')
    if keep_all and population_size is not None and population_size > outcome.numel():
        indices = (torch.arange(outcome.numel(), device=outcome.device)
                   if population_indices is None else population_indices)
        expanded_weights = weights.new_zeros((weights.shape[0], population_size))
        expanded_outcome = outcome.new_zeros((population_size,))
        expanded_weights[:, indices] = weights
        expanded_outcome[indices] = outcome
        weights, outcome = expanded_weights, expanded_outcome
    active: list[int] = []
    coefficients: list[float] = []
    for index, coefficient in enumerate(signs.tolist()):
        for position, previous in enumerate(active):
            if torch.equal(weights[index], weights[previous]):
                coefficients[position] += coefficient
                break
        else:
            active.append(index)
            coefficients.append(coefficient)
    selected = [pos for pos, coefficient in enumerate(coefficients) if coefficient != 0]
    if not selected:
        valid = bool(torch.all(weights.sum(dim=1).abs() > sum_tol))
        return outcome.new_tensor(0.0 if valid else float('nan'))
    weights = weights[[active[pos] for pos in selected]]
    signs = outcome.new_tensor([coefficients[pos] for pos in selected])
    if clusters is not None:
        clusters = clusters.reshape(-1)
        if clusters.numel() != outcome.numel():
            raise ValueError('One cluster label per outcome row is required.')
        weights = torch.where(weights.abs() > zero_tol, weights, 0)
    if not keep_all:
        keep = torch.any(weights.abs() > zero_tol, dim=0)
        weights, outcome = weights[:, keep], outcome[keep]
        if clusters is not None:
            clusters = clusters[keep]
    if not outcome.numel():
        return outcome.new_tensor(float('nan'))
    outcome = outcome - outcome[0]
    moments = None
    if clusters is not None:
        moments = weights * outcome
        labels, codes = torch.unique(clusters, return_inverse=True)
        shape = (weights.shape[0], labels.numel())
        weights = weights.new_zeros(shape).index_add_(1, codes, weights)
        moments = moments.new_zeros(shape).index_add_(1, codes, moments)
    obs = weights.shape[1]
    totals = weights.sum(dim=1)
    if obs < max(2, min_obs) or bool(torch.any(totals.abs() <= sum_tol)):
        return outcome.new_tensor(float('nan'))
    if bootstrap > 1:
        generator = torch.Generator(device=outcome.device)
        generator.manual_seed(seed)
        estimates = outcome.new_empty((bootstrap,))
        for index in range(bootstrap):
            sample = torch.randint(0, obs, (obs,), generator=generator, device=outcome.device)
            sampled = weights[:, sample]
            denominators = sampled.sum(dim=1)
            if bool(torch.any(denominators.abs() <= sum_tol)):
                return outcome.new_tensor(float('nan'))
            numerator = (sampled @ outcome[sample] if moments is None
                         else moments[:, sample].sum(dim=1))
            estimates[index] = signs @ (totals * numerator / denominators)
        return torch.var(estimates, unbiased=False)
    if moments is None:
        means = (weights @ outcome) / totals
        influence = (signs[:, None] * weights * (outcome[None, :] - means[:, None])).sum(dim=0)
    else:
        means = moments.sum(dim=1) / totals
        influence = (signs[:, None] * (moments - weights * means[:, None])).sum(dim=0)
    coordinate = signs @ weights
    if p_cfg.cond_var and float(coordinate.max() - coordinate.min()) > zero_tol:
        if float(coordinate[torch.argmax(coordinate.abs())]) < 0:
            coordinate = -coordinate
        order = torch.argsort(coordinate, stable=True)
        influence, coordinate = influence[order], coordinate[order]
        if p_cfg.knn:
            k = int(round(p_cfg.knn_const * sqrt(obs) * 2))
            k = max(p_cfg.knn_min_k, min(k, obs // 2))
            scale = signs.abs() @ weights.abs()
            mean_cond, var_cond = generic.knn_weight_moments_cuda(
                influence, coordinate, k, weight_scale=scale[order])
        else:
            bandwidth = (generic.bandwidth_nw_rule_of_thumb_cuda(
                coordinate, kernel=p_cfg.nw_kern, zero_tol=zero_tol) * p_cfg.nw_bandw)
            mean_cond = generic.nadaraya_watson_cuda(
                influence, coordinate, coordinate, p_cfg.nw_kern, bandwidth, zero_tol=zero_tol)
            var_cond = generic.nadaraya_watson_cuda(
                (influence - mean_cond)**2, coordinate, coordinate, p_cfg.nw_kern, bandwidth,
                zero_tol=zero_tol)
        variance = var_cond.clamp_min(0).sum() + obs * torch.var(mean_cond, unbiased=False)
    else:
        variance = obs * torch.var(influence, unbiased=False)
    return variance * obs / (obs - 1)


def dose_variance_cuda(weights: tuple[torch.Tensor, ...], outcome: torch.Tensor,
                       clusters: torch.Tensor | None, p_cfg: 'PCfg', *,
                       bootstrap: int, keep_all: bool,
                       zero_tol: float, sum_tol: float) -> torch.Tensor:
    """Estimate adjacent dose contrasts on-device using the same donor or cluster draws."""
    signs = (1, -1) if len(weights) == 2 else (1, -1, -1, 1)
    matrix = torch.stack(weights).to(dtype=torch.float64)
    if matrix.shape != (len(signs), len(outcome)) or outcome.ndim != 2:
        raise ValueError('Adjacent-dose inference requires two or four aligned donor rows.')
    if not keep_all:
        used = torch.any(matrix.abs() > zero_tol, dim=0)
        outcome, matrix = outcome[used], matrix[:, used]
        if clusters is not None:
            clusters = clusters.reshape(-1)[used]
    coefficients = matrix.new_tensor(signs)
    return torch.stack([joint_mean_variance_cuda(
        matrix, coefficients, y.to(dtype=matrix.dtype), p_cfg, clusters=clusters,
        bootstrap=bootstrap, keep_all=True, zero_tol=zero_tol, sum_tol=sum_tol)
        for y in outcome.T])


def update_iate_cuda(value: VersionVariance,
                     weights: list[torch.Tensor],
                     residuals: list[torch.Tensor | None] | None,
                     outcome: torch.Tensor,
                     indices: torch.Tensor,
                     start: int,
                     p_cfg: 'PCfg', *,
                     reference: torch.Tensor | None,
                     bootstrap: int,
                     keep_all: bool,
                     zero_tol: float,
                     sum_tol: float) -> None:
    """Compute corrections on-device from final local IATE weights."""
    count = len(weights)
    local = torch.stack(weights)
    if reference is None:
        totals = local.sum(dim=1).abs()
        rescale = (totals > sum_tol) & ((totals - 1).abs() >= sum_tol)
        local[rescale] /= totals[rescale, None]
        y_use = outcome[indices]
        ref = None
    else:
        totals = local.sum(dim=1)
        rescale = (totals - 1).abs() >= sum_tol
        local[rescale] /= totals[rescale, None]
        expanded = local.new_zeros((count, outcome.shape[0]))
        expanded[:, indices] = local
        local, y_use = expanded, outcome
        ref = reference[start:start + count]
    support = local.abs() > zero_tol
    if ref is not None:
        support |= ref.abs() > zero_tol
    if not bool(torch.any(support.sum(dim=0) > 1)):
        return
    fits = (residuals if reference is None and bootstrap < 2 and residuals is not None
            else [None] * count)
    active = [fit is not None for fit in fits]
    covariance = outcome.new_zeros((outcome.shape[1], count, count))
    if any(active):
        res = torch.stack([outcome.new_zeros((indices.numel(), outcome.shape[1])) if r is None
                           else r.reshape(indices.numel(), -1) for r in fits])
        for out in range(outcome.shape[1]):
            for row in range(0, y_use.shape[0], 2048):
                end = min(row + 2048, y_use.shape[0])
                scores = local[:, row:end] * res[:, row:end, out]
                covariance[out] += scores @ scores.T
    if all(active):
        first, second = torch.triu_indices(count, count, 1, device=outcome.device)
        joint = (covariance[:, first, first] + covariance[:, second, second]
                 - 2 * covariance[:, first, second]).T
        value.contrast[(start, start + count)] = joint.clamp_min(0)
        return
    overlap = (support.to(dtype=outcome.dtype) @ support.to(dtype=outcome.dtype).T > 0).tolist()
    joint_values = independent_block(value.marginal, 0, (start, start + count))
    position = -1
    for first in range(count - 1):
        for second in range(first + 1, count):
            position += 1
            if not overlap[first][second]:
                continue
            for out in range(outcome.shape[1]):
                if active[first] and active[second]:
                    joint_values[position, out] = (
                        covariance[out, first, first] + covariance[out, second, second]
                        - 2 * covariance[out, first, second]).clamp_min(0)
                    continue
                a, b = local[second], local[first]
                if ref is None:
                    components = torch.stack((a, b))
                    signs = outcome.new_tensor((1., -1.))
                else:
                    components = torch.stack((a, ref[second], b, ref[first]))
                    signs = outcome.new_tensor((1., -1., -1., 1.))
                joint = joint_mean_variance_cuda(
                    components, signs, y_use[:, out], p_cfg,
                    bootstrap=bootstrap, keep_all=keep_all, population_size=outcome.shape[0],
                    population_indices=indices if reference is None else None,
                    zero_tol=zero_tol, sum_tol=sum_tol)
                joint_values[position, out] = joint
    value.contrast[(start, start + count)] = joint_values
