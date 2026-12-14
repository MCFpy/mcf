"""Transport marginal and joint variances for treatment versions, clusters and adjacent doses."""
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse

from mcf import mcf_cluster_inference as cluster
from mcf.mcf_cluster_inference import ClusterIndex, ClusterWeights, cluster_index

if TYPE_CHECKING:
    from mcf.mcf_init_predict import PCfg


@dataclass
class VersionVariance:
    """Internal transport of marginal variances and packed joint contrast variances.

    Keys are half-open treatment ranges (start, stop). Each value replaces the
    marginal treatment axis with the upper-triangle pairs in that range.
    Continuous doses use adjacent instead, with one fewer entry on the treatment axis.
    """

    marginal: Any
    treatment_axis: int
    contrast: dict[tuple[int, int], Any] = field(default_factory=dict)
    adjacent: Any = None  # Continuous doses only, one variance per neighbouring pair.


type Variance = NDArray[np.floating] | VersionVariance | None


def adjacent_buffer(values: Any, axis: int) -> Any:
    """Allocate one joint variance per adjacent pair on the treatment axis."""
    shape = list(values.shape)
    shape[axis] -= 1
    if isinstance(values, np.ndarray):
        return np.full(shape, np.nan, dtype=values.dtype)
    return values.new_full(shape, float('nan'))


def wrap(marginal: Any, enabled: bool, *, adjacent: bool = False) -> Any:
    """Keep ordinary arrays unchanged, including disabled inference."""
    if marginal is None or not (enabled or adjacent) or isinstance(marginal, VersionVariance):
        return marginal
    axis = marginal.ndim - 2
    return VersionVariance(marginal, axis,
                           adjacent=adjacent_buffer(marginal, axis) if adjacent else None)


def marginal(value: Any) -> Any:
    """Access potential-outcome variances without contrast corrections."""
    return value.marginal if isinstance(value, VersionVariance) else value


def empty_like(value: Any, shape: tuple[int, ...]) -> Any:
    """Allocate a receiving buffer, preserving the explicit variance payload."""
    array = marginal(value)
    out = (np.empty(shape, dtype=array.dtype) if isinstance(array, np.ndarray)
           else array.new_empty(shape))
    if isinstance(value, VersionVariance):
        out[...] = 0
        axis = value.treatment_axis + len(shape) - value.marginal.ndim
        return VersionVariance(out, axis,
                               adjacent=adjacent_buffer(out, axis)
                               if value.adjacent is not None else None)
    return out


def independent_block(values: Any, axis: int, block: tuple[int, int]) -> Any:
    """Pack independent marginal sums for one main treatment's comparisons."""
    start, stop = block
    first, second = np.triu_indices(stop - start, 1)
    first, second = first + start, second + start
    if isinstance(values, np.ndarray):
        return np.take(values, first, axis=axis) + np.take(values, second, axis=axis)
    import torch
    first_t = torch.as_tensor(first, device=values.device)
    second_t = torch.as_tensor(second, device=values.device)
    return values.index_select(axis, first_t) + values.index_select(axis, second_t)


def take(value: Any, key: Any) -> Any:
    """Slice observations/outcomes; a single treatment returns its marginal."""
    if value is None:
        return None
    if not isinstance(value, VersionVariance):
        return value[key]
    keys = key if isinstance(key, tuple) else (key,)
    keys += (slice(None),) * (value.marginal.ndim - len(keys))
    treatment_key = keys[value.treatment_axis]
    result = value.marginal[keys]
    if isinstance(treatment_key, (int, np.integer)):
        return result
    if treatment_key != slice(None):
        raise ValueError('Version variances require the complete treatment axis.')
    axis = value.treatment_axis - sum(isinstance(k, (int, np.integer))
                                      for k in keys[:value.treatment_axis])
    return VersionVariance(result, axis,
                           {block: val[keys] for block, val in value.contrast.items()},
                           None if value.adjacent is None else value.adjacent[keys])


def assign(target: Any, key: Any, source: Any) -> None:
    """Collect worker/chunk results without dropping their contrast variances."""
    if not isinstance(target, VersionVariance):
        if isinstance(source, VersionVariance):
            raise TypeError('A version variance requires a version-aware receiving buffer.')
        target[key] = source
        return
    keys = key if isinstance(key, tuple) else (key,)
    keys += (slice(None),) * (target.marginal.ndim - len(keys))
    target.marginal[keys] = marginal(source)
    if isinstance(keys[target.treatment_axis], (int, np.integer)):
        if isinstance(source, VersionVariance):
            raise ValueError('Cannot assign joint variances to a single treatment.')
        return
    if keys[target.treatment_axis] != slice(None):
        raise ValueError('Version variances require the complete treatment axis.')
    source_adjacent = source.adjacent if isinstance(source, VersionVariance) else None
    if (source_adjacent is None) != (target.adjacent is None):
        raise ValueError('Cannot mix continuous-dose and ordinary variances.')
    if source_adjacent is not None:
        target.adjacent[keys] = source_adjacent
    incoming = source.contrast if isinstance(source, VersionVariance) else {}
    for block in target.contrast.keys() | incoming.keys():
        if block not in target.contrast:
            target.contrast[block] = independent_block(
                target.marginal, target.treatment_axis, block)
        if block in incoming:
            target.contrast[block][keys] = incoming[block]
        else:
            source_axis = target.treatment_axis - sum(isinstance(k, (int, np.integer))
                                                      for k in keys[:target.treatment_axis])
            target.contrast[block][keys] = independent_block(marginal(source), source_axis, block)


def mapped(value: Any, function: Callable[[Any], Any]) -> Any:
    """Map a backend conversion or arithmetic operation to all variance fields."""
    if value is None:
        return None
    if isinstance(value, VersionVariance):
        return VersionVariance(function(value.marginal), value.treatment_axis,
                               {key: function(val) for key, val in value.contrast.items()},
                               None if value.adjacent is None else function(value.adjacent))
    return function(value)


def add(left: Any, right: Any) -> Any:
    """Add independent-fold variances, including empty initial accumulators."""
    if isinstance(right, VersionVariance) and not isinstance(left, VersionVariance):
        if np.isscalar(left) and left == 0:
            return mapped(right, lambda val: val.copy() if isinstance(val, np.ndarray)
                          else val.clone())
        raise TypeError('Inconsistent version variance aggregation.')
    if isinstance(left, VersionVariance):
        if np.isscalar(right) and right == 0:
            return mapped(left, lambda val: val.copy() if isinstance(val, np.ndarray)
                          else val.clone())
        if not isinstance(right, VersionVariance):
            raise TypeError('Inconsistent version variance aggregation.')
        if left.treatment_axis != right.treatment_axis:
            raise ValueError('Inconsistent treatment axes.')
        contrasts = {}
        for key in left.contrast.keys() | right.contrast.keys():
            a = (left.contrast[key] if key in left.contrast
                 else independent_block(left.marginal, left.treatment_axis, key))
            b = (right.contrast[key] if key in right.contrast
                 else independent_block(right.marginal, right.treatment_axis, key))
            contrasts[key] = a + b
        if (left.adjacent is None) != (right.adjacent is None):
            raise ValueError('Cannot combine folds with different continuous-dose variances.')
        adjacent = None if left.adjacent is None else left.adjacent + right.adjacent
        return VersionVariance(left.marginal + right.marginal, left.treatment_axis,
                               contrasts, adjacent)
    return left + right


def scale(value: Any, factor: float) -> Any:
    """Apply the existing fold, efficient-round or duplication variance factor."""
    return mapped(value, lambda val: val * factor)


def pair_variance(value: Any, first: int, second: int, *, axis: int) -> Any:
    """Select one treatment contrast across all remaining observation and outcome axes."""
    values = marginal(value)
    if not -values.ndim <= axis < values.ndim:
        raise ValueError('Invalid treatment axis.')
    axis %= values.ndim
    low, high = sorted((first, second))
    if not 0 <= low < high < values.shape[axis]:
        raise ValueError('A treatment contrast requires two distinct, in-range treatment indices.')
    key = [slice(None)] * values.ndim
    if isinstance(value, VersionVariance):
        if axis != value.treatment_axis:
            raise ValueError('The requested axis does not match the treatment variance axis.')
        for (start, stop), contrast in value.contrast.items():
            if start <= low < high < stop:
                i, j = low - start, high - start
                key[axis] = i * (2 * (stop - start) - i - 1) // 2 + j - i - 1
                return contrast[tuple(key)]
    key[axis] = low
    left = values[tuple(key)]
    key[axis] = high
    return left + values[tuple(key)]


def effect_variance(value: Any) -> Any:
    """Return variances in the existing upper-triangle comparison order."""
    values = marginal(value)
    if values.ndim != 1:
        raise ValueError('Effect inference requires one marginal variance per treatment.')
    no_treat = values.shape[0]
    first, second = np.triu_indices(no_treat, 1)
    result = values[first] + values[second]
    if isinstance(value, VersionVariance):
        for (start, stop), contrast in value.contrast.items():
            i, j = np.triu_indices(stop - start, 1)
            i, j = i + start, j + start
            position = i * (2 * no_treat - i - 1) // 2 + j - i - 1
            result[position] = contrast
        # Remove tiny negatives caused by subtracting cross-products in a sandwich.
        if isinstance(result, np.ndarray):
            result = np.maximum(result, 0)
        else:
            result = result.clamp_min(0)
    return result


def cluster_variance(marginals: Variance, weights: ClusterWeights, outcome: NDArray[np.floating],
                     clusters: NDArray[Any] | ClusterIndex, p_cfg: 'PCfg', *,
                     reference: ClusterWeights | None = None,
                     bootstrap: int = 0, keep_all: bool = False, normalize: bool = True,
                     zero_tol: float = 1e-10, sum_tol: float = 1e-8) -> VersionVariance | None:
    """Attach joint variances when donor clusters contribute to both treatment arms.

    The last two weight axes are treatments and donors. All preceding axes identify target
    populations. A sparse two-dimensional matrix is also accepted. Reference weights are
    the separate coefficients of the means subtracted from each treatment. Raw labels and
    factorised cluster indices must both follow the outcome rows. Fixed-scale IV inference
    uses normalize=False; it neither recentres outcomes nor renormalises bootstrap draws.
    """
    if marginals is None:
        return None
    result = wrap(marginals, True)
    outcome = np.asarray(outcome)
    indexed = cluster_index(clusters)
    if (outcome.ndim != 2 or weights.shape[-1] != outcome.shape[0]
            or indexed.codes.size != outcome.shape[0]
            or result.marginal.shape != (*weights.shape[:-1], outcome.shape[1])):
        raise ValueError('Cluster inference requires aligned arms, donor rows and outcomes.')
    if reference is not None and reference.shape != weights.shape:
        raise ValueError('Reference weights must match the treatment and donor axes.')
    n_arms = weights.shape[-2]
    block = (0, n_arms)
    local_clusters = None
    if not keep_all and issparse(weights) and (reference is None or issparse(reference)):
        # Sparse IATEs need cluster-sized workspaces only for their contributing donors.
        donors = weights.tocoo(copy=False).col
        if reference is not None:
            donors = np.concatenate((donors, reference.tocoo(copy=False).col))
        local_clusters = np.unique(indexed.codes[donors])
    for key in np.ndindex(weights.shape[:-2]):
        arm_weights = weights[key] if key else weights
        local = cluster.arm_sums(arm_weights, outcome, indexed,
                                 unit_total=normalize and reference is None, center=normalize,
                                 local_clusters=local_clusters, zero_tol=zero_tol, sum_tol=sum_tol)
        ref = None
        support = [arm.support for arm in local]
        if reference is not None:
            ref_weights = reference[key] if key else reference
            ref = cluster.arm_sums(ref_weights, outcome, indexed, unit_total=False,
                                   center=normalize, local_clusters=local_clusters,
                                   zero_tol=zero_tol, sum_tol=sum_tol)
            support = [left | right.support for left, right in zip(support, ref, strict=True)]
        for position, (low, high) in enumerate(zip(*np.triu_indices(n_arms, 1), strict=True)):
            if not np.any(support[low] & support[high]):
                continue
            if block not in result.contrast:
                result.contrast[block] = independent_block(
                    result.marginal, result.treatment_axis, block)
            parts, signs = [local[high], local[low]], [1, -1]
            if ref is not None:
                parts.extend((ref[high], ref[low]))
                signs.extend((-1, 1))
            result.contrast[block][(*key, position)] = cluster.contrast_variance(
                parts, signs, p_cfg, normalize=normalize,
                bootstrap=bootstrap, keep_all=keep_all, zero_tol=zero_tol, sum_tol=sum_tol)
    return result


def dose_variance(weights: tuple[NDArray[np.floating], ...], outcome: NDArray[np.floating],
                  clusters: NDArray[Any] | ClusterIndex | None, p_cfg: 'PCfg', *,
                  bootstrap: int, keep_all: bool,
                  zero_tol: float, sum_tol: float) -> NDArray[np.float64]:
    """Estimate the variance of adjacent normalized means on their common donor population.

    Supply the upper and lower dose weights. For a difference from a reference population,
    append its corresponding upper and lower dose weights. Bootstrap draws use identical
    donors or clusters for all components. The point weights include any dose-specific cap.
    """
    signs = (1, -1) if len(weights) == 2 else (1, -1, -1, 1)
    matrix = np.stack(weights, dtype=np.float64)
    if matrix.shape != (len(signs), len(outcome)) or outcome.ndim != 2:
        raise ValueError('Adjacent-dose inference requires two or four aligned donor rows.')
    index = cluster_index(clusters) if clusters is not None else None
    if index is not None and len(index.codes) != matrix.shape[1]:
        raise ValueError('One cluster label per outcome row is required.')
    used = slice(None)
    if index is None and not keep_all:
        used = np.flatnonzero(np.any(np.abs(matrix) > zero_tol, axis=0))
        matrix = matrix[:, used]
        keep_all = True  # The union of contributing donors has already been selected.
    if not matrix.shape[1]:
        return np.full(outcome.shape[1], np.nan)

    # Bound the simultaneous donor moments across arms and outcomes (2 MiB, or one outcome).
    units = matrix.shape[1] if index is None else index.count
    chunk = max(1, 262_144 // (len(signs) * units))
    variance = np.empty(outcome.shape[1])
    for first in range(0, outcome.shape[1], chunk):
        columns = slice(first, first + chunk)
        if index is None:
            y = outcome[used, columns]
            anchor = np.asarray(y[0], dtype=np.float64)
            centered = y - anchor
            parts = [cluster.ArmSums(row, row[:, None] * centered, np.abs(row) > zero_tol, anchor)
                     for row in matrix]
        else:
            parts = cluster.arm_sums(matrix, outcome[:, columns], index, local_clusters=None,
                                     unit_total=False, center=True,
                                     zero_tol=zero_tol, sum_tol=sum_tol)
        variance[columns] = cluster.contrast_variance(
            parts, list(signs), p_cfg, normalize=True, bootstrap=bootstrap, keep_all=keep_all,
            zero_tol=zero_tol, sum_tol=sum_tol)
    return variance


def adjacent_effect_variance(value: Variance) -> Any:
    """Get the jointly estimated variances for one continuous dose-response curve."""
    if not isinstance(value, VersionVariance) or value.adjacent is None:
        raise ValueError('Adjacent-dose standard errors require joint donor weights. '
                         'Run prediction again to compute them.')
    return value.adjacent


def joint_mean_variance(weights: NDArray[np.floating],
                        signs: NDArray[np.floating],
                        outcome: NDArray[np.floating],
                        p_cfg: 'PCfg', *,
                        bootstrap: int,
                        keep_all: bool,
                        zero_tol: float,
                        sum_tol: float,
                        population_size: int | None = None,
                        population_indices: NDArray[np.integer] | None = None,
                        seed: int = 123345,
                        min_obs: int = 5) -> float:
    """Joint ratio inference for two or four fixed-weight normalized means.

    Each component keeps its supplied scale, as in weight_var_contrast. Common
    bootstrap indices refer to actual outcome rows. Analytical conditional
    inference smooths the joint influence, using the existing KNN/NW settings.
    """
    from mcf import mcf_estimation_generic as generic

    weights = np.asarray(weights, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64).reshape(-1)
    if weights.ndim != 2 or weights.shape != (signs.size, outcome.size):
        raise ValueError('Incompatible component weights, signs and outcome dimensions.')
    if keep_all and population_size is not None and population_size > outcome.size:
        indices = np.arange(outcome.size) if population_indices is None else population_indices
        expanded_weights = np.zeros((weights.shape[0], population_size), dtype=weights.dtype)
        expanded_outcome = np.zeros(population_size, dtype=outcome.dtype)
        expanded_weights[:, indices] = weights
        expanded_outcome[indices] = outcome
        weights, outcome = expanded_weights, expanded_outcome
    # Cancel identical components before support selection or bootstrap divisions.
    active: list[int] = []
    coefficients: list[float] = []
    for index, coefficient in enumerate(signs):
        for position, previous in enumerate(active):
            if np.array_equal(weights[index], weights[previous]):
                coefficients[position] += float(coefficient)
                break
        else:
            active.append(index)
            coefficients.append(float(coefficient))
    nonzero = np.asarray(coefficients) != 0
    if not np.any(nonzero):
        totals = weights.sum(axis=1)
        return 0.0 if np.all(np.abs(totals) > sum_tol) else np.nan
    weights = weights[np.asarray(active)[nonzero]]
    signs = np.asarray(coefficients)[nonzero]
    keep = (np.ones(outcome.size, dtype=bool) if keep_all
            else np.any(np.abs(weights) > zero_tol, axis=0))
    weights, outcome = weights[:, keep], outcome[keep]
    obs = outcome.size
    totals = weights.sum(axis=1)
    if obs < max(2, min_obs) or np.any(np.abs(totals) <= sum_tol):
        return np.nan
    outcome = outcome - outcome[0]
    if bootstrap > 1:
        rng = np.random.default_rng(seed)
        estimates = np.empty(bootstrap)
        for index in range(bootstrap):
            sample = rng.integers(0, obs, size=obs)
            sampled = weights[:, sample]
            denominators = sampled.sum(axis=1)
            if np.any(np.abs(denominators) <= sum_tol):
                return np.nan
            estimates[index] = signs @ (totals * (sampled @ outcome[sample]) / denominators)
        return float(np.var(estimates))
    means = (weights @ outcome) / totals
    influence = (signs[:, None] * weights * (outcome[None, :] - means[:, None])).sum(axis=0)
    coordinate = signs @ weights
    if p_cfg.cond_var and np.ptp(coordinate) > zero_tol:
        if coordinate[np.argmax(np.abs(coordinate))] < 0:
            coordinate = -coordinate
        order = np.argsort(coordinate, kind='stable')
        influence, coordinate = influence[order], coordinate[order]
        if p_cfg.knn:
            k = int(round(p_cfg.knn_const * np.sqrt(obs) * 2))
            k = max(p_cfg.knn_min_k, min(k, obs // 2))
            scale = np.abs(signs) @ np.abs(weights)
            mean_cond, var_cond = generic.knn_weight_moments(influence, coordinate, k,
                                                             weight_scale=scale[order])
        else:
            bandwidth = (generic.bandwidth_nw_rule_of_thumb(
                coordinate, kernel=p_cfg.nw_kern, zero_tol=zero_tol) * p_cfg.nw_bandw)
            mean_cond = generic.nadaraya_watson(
                influence, coordinate, coordinate, p_cfg.nw_kern, bandwidth)
            var_cond = generic.nadaraya_watson(
                (influence - mean_cond)**2, coordinate, coordinate, p_cfg.nw_kern, bandwidth)
        variance = np.maximum(var_cond, 0).sum() + obs * np.var(mean_cond)
    else:
        variance = obs * np.var(influence)
    return float(variance * obs / (obs - 1))


def outcome_residual(residuals: NDArray[np.object_] | None,
                     target: int, treatment: int, outcome: int) -> NDArray[np.floating] | None:
    """Select one outcome from a fitted version regression, leaving unfitted arms as None."""
    fit = None if residuals is None else residuals[target, treatment]
    return None if fit is None else fit[:, outcome]


def _ba_contrast_variances(weights: NDArray[np.floating], residuals: NDArray[np.floating],
                           reference: NDArray[np.floating] | None, *,
                           sum_tol: float) -> NDArray[np.float64]:
    """Apply the final signed weight contrasts to independent-sample outcome residuals."""
    count, observations = weights.shape
    totals = weights.sum(axis=1, dtype=np.float64)
    valid = np.abs(totals) > sum_tol
    if reference is None:
        totals = np.abs(totals)  # Marginal level weights are normalised by absolute total mass.
    else:
        ref_totals = reference.sum(axis=1, dtype=np.float64)
        valid &= np.abs(ref_totals) > sum_tol
        ref_scale = np.divide(1., ref_totals, out=np.ones(count), where=valid)
    scale = np.divide(1., totals, out=np.ones(count), where=valid)
    variances = np.zeros((count * (count - 1) // 2, residuals.shape[1]))
    for start in range(0, observations, 2048):
        rows = slice(start, start + 2048)
        arms = weights[:, rows] * scale[:, None]
        if reference is not None:
            arms -= reference[:, rows] * ref_scale[:, None]
        squared_residuals = np.square(residuals[rows], dtype=np.float64)
        position = 0
        for first in range(count - 1):
            differences = arms[first + 1:] - arms[first]
            np.square(differences, out=differences)
            stop = position + len(differences)
            variances[position:stop] += differences @ squared_residuals
            position = stop
    return variances


def update(value: VersionVariance,
           weights: NDArray[np.floating],
           outcome: NDArray[np.floating],
           counts: list[int],
           p_cfg: 'PCfg', *,
           residuals: list[NDArray[np.floating] | None] | NDArray[Any] | None = None,
           auxiliary_residuals: NDArray[np.floating] | None = None,
           reference: NDArray[np.floating] | None = None,
           bootstrap: int = 0,
           keep_all: bool = False,
           population_size: int | None = None,
           population_indices: NDArray[np.integer] | None = None,
           zero_tol: float = 1e-10,
           sum_tol: float = 1e-8) -> None:
    """Attach within-main-treatment corrections using final estimator weights.

    Both active residual paths use their joint sandwich. If either component
    uses generic inference (including small-cell fallbacks), the contrast uses
    joint generic inference. Independent-sample residuals apply to both levels and reference
    differences when a bias-adjusted version estimate requests analytic residual inference.
    """
    if not isinstance(value, VersionVariance):
        raise TypeError('Joint version inference requires a VersionVariance payload.')
    if value.marginal.shape != (sum(counts), outcome.shape[1]):
        raise ValueError('Version counts and marginal variance dimensions disagree.')
    if weights.shape != (sum(counts), outcome.shape[0]):
        raise ValueError('Version weights and outcome dimensions disagree.')
    use_auxiliary = auxiliary_residuals is not None and bootstrap < 2
    if use_auxiliary and auxiliary_residuals.shape != outcome.shape:
        raise ValueError('Bias-adjustment residuals must match the donor rows and outcomes.')
    threshold = 0. if use_auxiliary else zero_tol
    start = 0
    for count in counts:
        stop = start + count
        if count < 2:
            start = stop
            continue
        group = np.asarray(weights[start:stop], dtype=np.float64)
        if reference is None and not use_auxiliary:
            totals = np.abs(group.sum(axis=1))
            rescale = ((totals > sum_tol) & (np.abs(totals - 1) >= sum_tol))
            if np.any(rescale):
                group = group.copy()
                group[rescale] /= totals[rescale, None]
        ref_group = None if reference is None else np.asarray(reference[start:stop])
        overlaps = False
        for row in range(0, outcome.shape[0], 2048):
            supported = np.abs(group[:, row:row + 2048]) > threshold
            if ref_group is not None:
                supported |= np.abs(ref_group[:, row:row + 2048]) > threshold
            if np.any(supported.sum(axis=0) > 1):
                overlaps = True
                break
        if not overlaps:
            start = stop
            continue
        if use_auxiliary:
            value.contrast[(start, stop)] = _ba_contrast_variances(
                group, auxiliary_residuals, ref_group, sum_tol=sum_tol)
            start = stop
            continue
        covariance = np.zeros((outcome.shape[1], count, count), dtype=np.float64)
        fits = (residuals[start:stop] if reference is None and bootstrap < 2
                and residuals is not None else [None] * count)
        active = [fit is not None for fit in fits]
        if any(active):
            for out in range(outcome.shape[1]):
                for row in range(0, outcome.shape[0], 2048):
                    end = min(row + 2048, outcome.shape[0])
                    scores = np.zeros((count, end - row), dtype=np.float64)
                    for arm, fit in enumerate(fits):
                        if fit is not None:
                            np.multiply(group[arm, row:end], fit[row:end, out], out=scores[arm])
                    covariance[out] += scores @ scores.T
        if all(active):
            first, second = np.triu_indices(count, 1)
            joint = (covariance[:, first, first] + covariance[:, second, second]
                     - 2 * covariance[:, first, second]).T
            value.contrast[(start, stop)] = np.maximum(joint, 0)
            start = stop
            continue
        support = np.abs(group) > zero_tol
        if ref_group is not None:
            support |= np.abs(ref_group) > zero_tol
        joint_values = independent_block(value.marginal, 0, (start, stop))
        first_indices, second_indices = np.triu_indices(count, 1)
        for position, (first, second) in enumerate(zip(first_indices, second_indices)):
            if not np.any(support[first] & support[second]):
                continue
            for out in range(outcome.shape[1]):
                a, b = group[second], group[first]
                if active[first] and active[second]:
                    # Use final normalized/capped weights, not pre-cap projector weights.
                    joint_values[position, out] = max(
                        0, covariance[out, first, first] + covariance[out, second, second]
                        - 2 * covariance[out, first, second])
                    continue
                if ref_group is None:
                    components = np.stack((a, b))
                    signs = np.array((1., -1.))
                else:
                    components = np.stack((a, ref_group[second], b, ref_group[first]))
                    signs = np.array((1., -1., -1., 1.))
                joint = joint_mean_variance(
                    components, signs, outcome[:, out], p_cfg,
                    bootstrap=bootstrap, keep_all=keep_all,
                    zero_tol=zero_tol, sum_tol=sum_tol, population_size=population_size,
                    population_indices=population_indices)
                joint_values[position, out] = joint
        value.contrast[(start, stop)] = joint_values
        start = stop


def update_many(value: VersionVariance,
                weights: Any,
                outcome: Any,
                counts: list[int],
                p_cfg: 'PCfg', *,
                residuals: Any = None,
                auxiliary_residuals: NDArray[np.floating] | None = None,
                reference: Any = None,
                bootstrap: int = 0,
                keep_all: bool = False,
                zero_tol: float = 1e-10,
                sum_tol: float = 1e-8) -> None:
    """Attach ATE/GATE corrections after marginal inference has finished."""
    for key in np.ndindex(weights.shape[:-2]):
        part = take(value, key)
        update(part, weights[key], outcome, counts, p_cfg,
               residuals=None if residuals is None else residuals[key],
               auxiliary_residuals=auxiliary_residuals,
               reference=None if reference is None else reference[key],
               bootstrap=bootstrap, keep_all=keep_all, zero_tol=zero_tol, sum_tol=sum_tol)
        assign(value, key, part)


def update_iate(value: VersionVariance,
                weights: list[Any],
                residuals: list[Any] | None,
                outcome: Any,
                indices: Any,
                start: int,
                p_cfg: 'PCfg', *,
                auxiliary_residuals: NDArray[np.floating] | None = None,
                reference: Any = None,
                bootstrap: int = 0,
                keep_all: bool = False,
                zero_tol: float = 1e-10,
                sum_tol: float = 1e-8) -> None:
    """Reuse one main treatment's local IATE fit; never regress prediction chunks."""
    count = len(weights)
    if count < 2:
        return
    if not isinstance(outcome, np.ndarray):
        if auxiliary_residuals is not None:
            raise ValueError('Bias-adjusted treatment-version inference requires the CPU.')
        from mcf.mcf_version_inference_cuda import update_iate_cuda
        update_iate_cuda(value, weights, residuals, outcome, indices, start, p_cfg,
                         reference=reference, bootstrap=bootstrap, keep_all=keep_all,
                         zero_tol=zero_tol, sum_tol=sum_tol)
        return
    if reference is None:
        occupied = np.zeros(len(indices), dtype=bool)
        threshold = 0. if auxiliary_residuals is not None and bootstrap < 2 else zero_tol
        for weight in weights:
            total = abs(weight.sum())
            normalized = (weight / total if total > sum_tol and abs(total - 1) >= sum_tol
                          else weight)
            supported = np.abs(normalized) > threshold
            if np.any(occupied & supported):
                break
            occupied |= supported
        else:
            return
    local = np.stack(weights)
    res = None
    if residuals is not None:
        res = [None if val is None else np.asarray(val).reshape(len(indices), -1)
               for val in residuals]
    if reference is None:
        y_use = outcome[indices]
        if auxiliary_residuals is not None:
            auxiliary_residuals = auxiliary_residuals[indices]
        ref = None
    else:
        if auxiliary_residuals is None:
            totals = local.sum(axis=1)
            rescale = np.abs(totals - 1) >= sum_tol
            local[rescale] /= totals[rescale, None]
        expanded = np.zeros((count, outcome.shape[0]), dtype=local.dtype)
        expanded[:, indices] = local
        local = expanded
        y_use = outcome
        ref = reference[start:start + count]
    part = VersionVariance(value.marginal[start:start + count], 0)
    update(part, local, y_use, [count], p_cfg, residuals=res, reference=ref,
           auxiliary_residuals=auxiliary_residuals,
           bootstrap=bootstrap, keep_all=keep_all, population_size=outcome.shape[0],
           population_indices=indices if reference is None else None,
           zero_tol=zero_tol, sum_tol=sum_tol)
    for (left, right), contrast in part.contrast.items():
        value.contrast[(start + left, start + right)] = contrast
