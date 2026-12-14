"""Joint donor- or cluster-level inference for the global IV ratio at fixed forest weights."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pandas import factorize

from mcf.mcf_iv_bootstrap import joint_multiplier_se


@dataclass(slots=True)
class StageScores:
    """One forest's instrument contrast contributions, grouped by independent sampling unit."""

    unit_ids: NDArray[Any]
    scores: NDArray[np.float64]   # Unit, reference population, outcome.
    support: NDArray[np.bool_]    # Includes nonzero coefficients that cancel within a cluster.
    valid: NDArray[np.bool_]      # Arm weight sums and independent support permit inference.


def stage_scores(weights: NDArray[np.floating], outcomes: NDArray[Any], unit_ids: NDArray[Any], *,
                 residuals: NDArray[np.floating] | None = None,
                 zero_tol: float = 1e-10,
                 ) -> StageScores:
    """Form one forest's arm-1 minus arm-0 scores from its effective point-estimate weights.

    The weights have axes (reference, instrument arm, donor). Each normalized mean uses
    w_i * (Y_i - weighted arm mean). The supplied coefficients retain their observed totals.
    A raw-outcome arm needs at least two independent supporting units to estimate its
    dispersion. Auxiliary residual inference uses w_i * residual_i from the fitted stage model.
    """
    weights = np.asarray(weights)
    outcomes = np.asarray(outcomes)
    labels = np.asarray(unit_ids).reshape(-1)
    if weights.ndim != 3 or weights.shape[1:] != (2, len(labels)):
        raise ValueError('IV stage weights must have two instrument arms and one column per donor.')
    if outcomes.ndim != 2 or outcomes.shape[0] != len(labels):
        raise ValueError('IV stage outcomes must have one row per donor.')
    if residuals is not None:
        residuals = np.asarray(residuals)
        if residuals.shape != outcomes.shape:
            raise ValueError('IV stage residuals and outcomes must have the same shape.')

    # Avoid storing units that do not contribute to any requested reference population.
    donors = np.flatnonzero(np.any(weights, axis=(0, 1)))
    codes, unit_labels = factorize(labels[donors], sort=True)
    if np.any(codes < 0):
        raise ValueError('IV inference requires a nonmissing ID for every contributing unit.')
    n_units, n_ref, n_out = len(unit_labels), weights.shape[0], outcomes.shape[1]
    scores = np.zeros((n_units, n_ref, n_out))
    support = np.zeros((n_units, n_ref), dtype=bool)
    valid = np.ones(n_ref, dtype=bool)

    for ref in range(n_ref):
        for arm, sign in enumerate((-1, 1)):
            row = weights[ref, arm, donors]
            active = np.flatnonzero(row)
            w = np.asarray(row[active], dtype=np.float64)
            total = w.sum()
            if not np.isfinite(total) or abs(total) <= zero_tol:
                valid[ref] = False
                break
            arm_codes = codes[active]
            if residuals is None and np.all(arm_codes == arm_codes[0]):
                # A single independent unit has no within-arm dispersion estimate.
                valid[ref] = False
                break
            arm_donors = donors[active]
            support[arm_codes, ref] = True
            for out in range(n_out):
                if residuals is None:
                    y = outcomes[arm_donors, out].astype(np.float64)
                    y -= y[0]   # Preserve small differences on top of a large common outcome level.
                    y -= np.dot(w, y) / total
                else:
                    y = residuals[arm_donors, out]
                scores[:, ref, out] += sign * np.bincount(arm_codes, weights=w * y,
                                                         minlength=n_units)
    return StageScores(unit_labels, scores, support, valid)


def stage_sink(scores: list[StageScores], unit_ids: NDArray[Any], *,
               zero_tol: float) -> Callable[..., None]:
    """Collect a stage's scores before its temporary weights and outcomes are released."""
    def collect(weights: NDArray[np.floating], outcomes: NDArray[Any], *,
                residuals: NDArray[np.floating] | None) -> None:
        scores.append(stage_scores(weights, outcomes, unit_ids, residuals=residuals,
                                   zero_tol=zero_tol))

    return collect


def global_late_se(first_stage_scores: Sequence[StageScores],
                   reduced_form_scores: Sequence[StageScores], *,
                   first_stage: NDArray[np.floating],
                   reduced_form: NDArray[np.floating],
                   bootstrap: int = 0, seed: int = 123345, zero_tol: float = 1e-10,
                   ) -> NDArray[np.float64]:
    """Return global Wald standard errors by reference and outcome, holding forest weights fixed.

    Pool each stage over its contributing folds and rounds before combining the two stages.
    For unit u the ratio influence is (score_R[u] - LATE * score_F[u]) / F. Equal unit IDs
    represent the same donor or cluster, also when their contributions come from different
    forests. A reference with G contributing units uses G/(G-1) times the sum of squared
    unit influences, or common multiplier draws from the same influences. Raw outcomes are
    centered within each instrument arm. Auxiliary residuals target zero conditional means,
    so their weighted scores enter directly without subtracting sample means.
    """
    first_stage = np.asarray(first_stage, dtype=np.float64)
    reduced_form = np.asarray(reduced_form, dtype=np.float64)
    if (first_stage.ndim != 1 or reduced_form.ndim != 2
            or len(first_stage) != len(reduced_form)):
        raise ValueError('IV stage estimates must use the same reference populations.')
    if not first_stage_scores or not reduced_form_scores:
        raise ValueError('Joint IV inference requires both stages.')

    first_parts = len(first_stage_scores)
    parts = [*first_stage_scores, *reduced_form_scores]
    n_ref, n_out = reduced_form.shape
    for idx, part in enumerate(parts):
        expected = (len(part.unit_ids), n_ref, 1 if idx < first_parts else n_out)
        if part.scores.shape != expected:
            raise ValueError('Stage scores do not match the IV reference populations and outcomes.')

    # Preserve exact IDs, including large integers if the stages use different integer dtypes.
    ids = [part.unit_ids for part in parts]
    id_dtype = None if all(x.dtype == ids[0].dtype for x in ids) else object
    codes, all_ids = factorize(np.concatenate(ids, dtype=id_dtype), sort=True)
    boundaries = np.cumsum([len(x) for x in ids[:-1]])
    locations = np.split(codes, boundaries)
    n_units = len(all_ids)
    se = np.full((n_ref, n_out), np.nan)
    for ref, denominator in enumerate(first_stage):
        if (not np.isfinite(denominator) or abs(denominator) <= zero_tol
                or not all(part.valid[ref] for part in parts)):
            continue
        # Process one reference at a time. The same unit may recur in both stages and rounds.
        active = np.zeros(n_units, dtype=bool)
        den_scores = np.zeros(n_units)
        ratio_scores = np.zeros((n_units, n_out))
        for idx, (part, loc) in enumerate(zip(parts, locations)):
            active[loc[part.support[:, ref]]] = True
            if idx < first_parts:
                den_scores[loc] += part.scores[:, ref, 0]
            else:
                ratio_scores[loc] += part.scores[:, ref, :]
        count = np.count_nonzero(active)
        if count < 2:
            continue
        den_scores /= first_parts
        ratio_scores /= len(reduced_form_scores)
        for out, late in enumerate(reduced_form[ref] / denominator):
            ratio_scores[:, out] -= late * den_scores
        ratio_scores /= denominator
        positions = np.flatnonzero(active)
        if count != n_units:
            ratio_scores = ratio_scores[positions]
        if bootstrap > 1:
            se[ref] = joint_multiplier_se(ratio_scores, bootstrap, seed=seed,
                                          unit_positions=positions, n_units=n_units)
        else:
            sum_squares = np.einsum('ij,ij->j', ratio_scores, ratio_scores)
            se[ref] = np.sqrt(sum_squares * (count / (count - 1)))
    return se
