"""Common-unit multiplier bootstrap for linearised global IV effects."""

from numbers import Integral

import numpy as np
from numpy.typing import NDArray


def joint_multiplier_se(influence: NDArray, bootstrap: int, *, seed: int = 123345,
                        unit_positions: NDArray | None = None, n_units: int | None = None,
                        ) -> NDArray:
    """Estimate standard errors of pooled ratios with fixed fitted forest weights.

    The first axis contains one joint influence per physical outcome row or sampling cluster.
    Combine numerator and denominator influences across stages, folds and estimation rounds
    before calling. All remaining axes index outputs. Units must follow the same canonical order
    for every output. For a reference population with fewer active units, pass its sorted
    positions and the total number of units in that common order.

    Each replicate assigns one Rademacher multiplier per common unit, reused across all effects.
    Multiply the supplied unit scores directly so disjoint stage donors have zero theoretical
    cross-covariance even when their fitted residuals have nonzero sample means. Center the
    replicate sums when computing their sample variance, then apply G/(G-1) for the active
    reference population. This resamples the linearised Wald estimator conditional on the
    fitted forests, outcome weights and prediction covariates.
    """
    if not isinstance(bootstrap, Integral) or bootstrap < 2:
        raise ValueError('The IV multiplier bootstrap requires at least two replicates.')
    scores = np.asarray(influence)
    if not scores.ndim:
        raise ValueError('IV influences require a leading unit axis.')
    active, shape = scores.shape[0], scores.shape[1:]
    n_outputs = int(np.prod(shape, dtype=np.intp))
    if n_units is None:
        n_units = active
    if not isinstance(n_units, Integral) or n_units < active:
        raise ValueError('The common IV unit count must cover all active units.')
    if unit_positions is not None:
        unit_positions = np.asarray(unit_positions)
        if (unit_positions.shape != (active,) or unit_positions.dtype.kind not in 'iu'
                or np.any(unit_positions[1:] <= unit_positions[:-1])
                or (active and (unit_positions[0] < 0 or unit_positions[-1] >= n_units))):
            raise ValueError('Active IV unit positions must be distinct, sorted and in range.')
        if active == n_units:
            unit_positions = None
    elif n_units != active:
        raise ValueError('Supply the active unit positions within the common IV unit order.')
    if active < 2 or not n_outputs:
        return np.full(shape, np.nan)

    scores = scores.reshape(active, n_outputs)
    mean = np.zeros(n_outputs)
    sum_squares = np.zeros(n_outputs)
    rng = np.random.default_rng(seed)

    # Keep draw and score blocks near 8 MiB. For large unit counts, stream one
    # replicate at a time so the random sequence always follows replicate then unit order.
    max_elements = 1_048_576
    batch = min(bootstrap, max(1, max_elements // max(n_units, n_outputs)))
    score_rows = max(1, max_elements // n_outputs)
    for done in range(0, bootstrap, batch):
        count = min(batch, bootstrap - done)
        values = np.zeros((count, n_outputs))
        for start in range(0, n_units, max_elements):
            stop = min(start + max_elements, n_units)
            signs = rng.random((count, stop - start))
            np.greater_equal(signs, 0.5, out=signs)
            signs *= 2
            signs -= 1
            if unit_positions is None:
                first, last = start, stop
            else:
                first, last = np.searchsorted(unit_positions, (start, stop))
                signs = signs[:, unit_positions[first:last] - start]

            for row in range(first, last, score_rows):
                end = min(row + score_rows, last)
                values += signs[:, row-first:end-first] @ scores[row:end]

        # Merge the batch means and squared deviations without storing all replicates.
        batch_mean = values.mean(axis=0)
        values -= batch_mean
        shift = batch_mean - mean
        sum_squares += np.einsum('ij,ij->j', values, values)
        sum_squares += shift**2 * (done * count / (done + count))
        mean += shift * (count / (done + count))

    variance = sum_squares / (bootstrap - 1) * (active / (active - 1))
    return np.sqrt(variance).reshape(shape)
