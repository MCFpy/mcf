"""Joint cluster inference for contrasts of weighted potential outcomes."""
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse, sparray, spmatrix

from mcf import mcf_estimation_generic as generic

if TYPE_CHECKING:
    from mcf.mcf_init_predict import PCfg


type ClusterWeights = NDArray[np.floating] | sparray | spmatrix


@dataclass(frozen=True, slots=True)
class ClusterIndex:
    """Dense cluster codes aligned with the outcome-sample donors."""

    codes: NDArray[np.integer]
    count: int


def cluster_index(clusters: NDArray[Any] | ClusterIndex) -> ClusterIndex:
    """Factorise donor labels once, preserving the sorted bootstrap population order."""
    if isinstance(clusters, ClusterIndex):
        return clusters
    labels, codes = np.unique(np.asarray(clusters).reshape(-1), return_inverse=True)
    return ClusterIndex(codes, len(labels))


def score_variance(scores: NDArray[np.floating], coordinate: NDArray[np.floating],
                   p_cfg: 'PCfg', *, zero_tol: float,
                   weight_scale: NDArray[np.floating] | None = None) -> float:
    """Estimate the variance of summed cluster scores, with the usual G/(G-1) correction."""
    obs = len(scores)
    if p_cfg.cond_var and np.ptp(coordinate) > zero_tol:
        if coordinate[np.argmax(np.abs(coordinate))] < 0:
            coordinate = -coordinate
        order = np.argsort(coordinate, kind='stable')
        scores, coordinate = scores[order], coordinate[order]
        if p_cfg.knn:
            k = int(round(p_cfg.knn_const * np.sqrt(obs) * 2))
            k = max(p_cfg.knn_min_k, min(k, obs // 2))
            scale = None if weight_scale is None else weight_scale[order]
            mean_cond, var_cond = generic.knn_weight_moments(scores, coordinate, k,
                                                             weight_scale=scale)
        else:
            bandwidth = (generic.bandwidth_nw_rule_of_thumb(
                coordinate, kernel=p_cfg.nw_kern, zero_tol=zero_tol) * p_cfg.nw_bandw)
            mean_cond = generic.nadaraya_watson(
                scores, coordinate, coordinate, p_cfg.nw_kern, bandwidth)
            var_cond = generic.nadaraya_watson(
                (scores - mean_cond)**2, coordinate, coordinate, p_cfg.nw_kern, bandwidth)
        variance = np.maximum(var_cond, 0).sum() + obs * np.var(mean_cond)
    else:
        variance = obs * np.var(scores)
    return float(variance * (obs / (obs - 1)))


@dataclass(slots=True)
class ArmSums:
    """Per-cluster weights and weighted outcomes for one arm and target population."""

    mass: NDArray[np.float64]
    moments: NDArray[np.float64]
    support: NDArray[np.bool_]
    anchor: NDArray[np.float64] | None


def arm_sums(weights: ClusterWeights, outcome: NDArray[np.floating], clusters: ClusterIndex, *,
             local_clusters: NDArray[np.integer] | None,
             unit_total: bool, center: bool,
             zero_tol: float, sum_tol: float) -> list[ArmSums]:
    """Reduce each dense or sparse weight row once, independently of the number of contrasts."""
    if issparse(weights):
        weights = weights.tocsr()
        if not weights.has_canonical_format:
            weights = weights.copy()
            weights.sum_duplicates()
    n_clusters = clusters.count if local_clusters is None else len(local_clusters)
    result = []
    for arm in range(weights.shape[0]):
        if issparse(weights):
            start, stop = weights.indptr[arm:arm+2]
            donors = weights.indices[start:stop]
            row = weights.data[start:stop]
            nonzero = np.abs(row) > zero_tol
            donors, row = donors[nonzero], row[nonzero]
        else:
            donors = np.flatnonzero(np.abs(weights[arm]) > zero_tol)
            row = weights[arm, donors]
        row = np.asarray(row, dtype=np.float64)
        total = row.sum()
        if unit_total and abs(total) > sum_tol:
            row = row / total
        codes = clusters.codes[donors]
        if local_clusters is not None:
            codes = np.searchsorted(local_clusters, codes)
        mass = np.bincount(codes, weights=row, minlength=n_clusters)
        support = np.zeros(n_clusters, dtype=bool)
        support[codes] = True  # May carry nonzero influence even when signed weights cancel.
        # An inactive donor may have a very different outcome level from this arm.
        anchor = outcome[donors.min()].astype(np.float64) if center and donors.size else None
        moments = np.empty((n_clusters, outcome.shape[1]))
        for out in range(outcome.shape[1]):
            y = outcome[donors, out]
            if anchor is not None:
                y = y - anchor[out]
            moments[:, out] = np.bincount(codes, weights=row * y, minlength=n_clusters)
        result.append(ArmSums(mass, moments, support, anchor))
    return result


def bootstrap_variance(mass: NDArray[np.float64], moments: NDArray[np.float64],
                       signs: NDArray[np.integer], totals: NDArray[np.float64], *,
                       normalize: bool, bootstrap: int, sum_tol: float) -> NDArray[np.float64]:
    """Resample a common cluster population for every component and outcome of a contrast."""
    rng = np.random.default_rng(123345)
    n_components, n_clusters, n_out = moments.shape
    estimates = np.empty((bootstrap, n_out))
    # Bound temporary draw counts independently of the number of bootstrap replications.
    batch_size = max(1, 131_072 // n_clusters)
    moments_matrix = moments.transpose(1, 0, 2).reshape(n_clusters, n_components * n_out)
    for start in range(0, bootstrap, batch_size):
        stop = min(start + batch_size, bootstrap)
        batch = stop - start
        draws = rng.integers(0, n_clusters, size=(batch, n_clusters))
        draws += np.arange(batch)[:, None] * n_clusters
        frequency = np.bincount(draws.ravel(), minlength=batch * n_clusters).reshape(
            batch, n_clusters)
        sums = (frequency @ moments_matrix).reshape(batch, n_components, n_out)
        if normalize:
            denominator = frequency @ mass.T
            if np.any(np.abs(denominator) <= sum_tol):
                return np.full(n_out, np.nan)
            sums *= (totals / denominator)[:, :, None]
        estimates[start:stop] = np.einsum('k,bky->by', signs, sums)
    return np.var(estimates, axis=0)


def contrast_variance(parts: list[ArmSums], signs: list[int], p_cfg: 'PCfg', *,
                      normalize: bool, bootstrap: int, keep_all: bool,
                      zero_tol: float, sum_tol: float) -> NDArray[np.float64]:
    """Compare two arms or two arm-specific differences on their common cluster population."""
    n_out = parts[0].moments.shape[1]
    keep = (slice(None) if keep_all else np.logical_or.reduce([part.support for part in parts]))
    mass = np.stack([part.mass[keep] for part in parts])
    moments = np.stack([part.moments[keep] for part in parts])
    totals = mass.sum(axis=1)
    if normalize and np.any(np.abs(totals) <= sum_tol):
        return np.full(n_out, np.nan)

    # A component and its identical reference cancel in every draw, even when omitted by a draw.
    coefficients = np.asarray(signs).copy()
    for second in range(1, len(parts)):
        for first in range(second):
            if (coefficients[first] and np.array_equal(parts[first].anchor, parts[second].anchor)
                    and np.array_equal(mass[first], mass[second])
                    and np.array_equal(moments[first], moments[second])):
                coefficients[first] += coefficients[second]
                coefficients[second] = 0
                break
    active = coefficients != 0
    if not np.any(active):
        return np.zeros(n_out)
    coefficients, mass, moments, totals = (coefficients[active], mass[active],
                                            moments[active], totals[active])
    if mass.shape[1] < 5:
        return np.full(n_out, np.nan)
    if bootstrap > 1:
        return bootstrap_variance(mass, moments, coefficients, totals, normalize=normalize,
                                  bootstrap=bootstrap, sum_tol=sum_tol)
    if normalize:
        means = moments.sum(axis=1) / totals[:, None]
        moments -= mass[:, :, None] * means[:, None, :]
    scores = np.einsum('k,kgy->gy', coefficients, moments)
    coordinate = coefficients @ mass
    scale = np.abs(coefficients) @ np.abs(mass) if p_cfg.cond_var and p_cfg.knn else None
    return np.array([score_variance(scores[:, out], coordinate, p_cfg, zero_tol=zero_tol,
                                    weight_scale=scale)
                     for out in range(n_out)])
