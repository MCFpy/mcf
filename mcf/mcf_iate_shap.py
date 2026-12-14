"""Sampled group Shapley values for fitted MCF prediction models."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame


_SHAP_BATCH_BYTES = 32 * 1024**2


@dataclass(slots=True, frozen=True)
class ShapGroup:
    """A set of covariates and all their columns in the prediction matrix."""

    label: str
    variables: tuple[str, ...]
    columns: NDArray[np.intp]


@dataclass(slots=True, frozen=True)
class ShapReport:
    """Content shared by the text and PDF reports."""

    title: str
    table: DataFrame
    note: str


# Preserve the class name used in saved reports from the initial SHAP implementation.
IateShapReport = ShapReport


def save_shap_csv(local: DataFrame, directory: Path, stem: str, *, first: int = 1,
                  number_first: bool = False) -> Path:
    """Save signed values without replacing CSVs cited by earlier reports."""
    for number in count(first):
        suffix = f'_{number}' if number_first or number != 1 else ''
        path = directory / f'{stem}{suffix}.csv'
        try:
            csv_file = path.open('x', encoding='utf-8', newline='')
        except FileExistsError:
            continue
        try:
            with csv_file:
                local.to_csv(csv_file, index=False)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path


def shap_feature_aliases(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Map the fitted recodings and GATE bins to their original covariates."""
    metadata = metadata or {}
    aliases = {name + 'cr': name for name in metadata.get('q_inv_cr_dict', {})}
    aliases.update((binned, name) for name, binned in
                   metadata.get('z_new_name_dict', {}).items())
    aliases.update(metadata.get('prime_old_name_dict', {}))
    parents = {}
    for name, parent in aliases.items():
        while parent in aliases:
            parent = aliases[parent]
        parents[name] = parent
    return parents


def shap_feature_groups(x_names: list[str], dummy_groups: list[list[str]],
                        groups: dict[str, tuple[str, ...]] | None, *,
                        aliases: dict[str, str] | None = None,
                        allow_missing: bool = False,
                        ) -> list[ShapGroup]:
    """Partition fitted columns by original covariate, then apply the requested groups."""
    if len(set(x_names)) != len(x_names):
        raise ValueError('Grouped SHAP requires unique names for the fitted feature columns.')
    aliases = aliases or {}
    dummy_owner = {name: block[-1] for block in dummy_groups for name in block[:-1]}
    variables: dict[str, list[int]] = {}
    for position, name in enumerate(x_names):
        owner = dummy_owner.get(name, name)
        variables.setdefault(aliases.get(owner, owner), []).append(position)

    groups = dict(groups or {})
    members = {name for names in groups.values() for name in names}
    unknown = members.difference(variables)
    if unknown and not allow_missing:
        raise ValueError('Unknown covariates in shap_groups (formerly post_shap_groups): '
                         f'{", ".join(sorted(unknown))}. '
                         'Use the original names of covariates retained in this model.')
    if unknown:
        groups = {label: tuple(name for name in names if name in variables)
                  for label, names in groups.items()}
        groups = {label: names for label, names in groups.items() if names}
    labels = {label.casefold() for label in groups}
    for name in variables.keys() - members:
        if name.casefold() in labels:
            raise ValueError(f'SHAP group {name!r} also names an ungrouped covariate. '
                             'Choose a distinct group label.')
    groups.update((name, (name,)) for name in variables if name not in members)
    return [ShapGroup(label, names, np.array(
        [col for name in names for col in variables[name]], dtype=np.intp))
        for label, names in groups.items()]


def sampled_group_shap(predict: Callable[[NDArray[Any]], NDArray[np.floating]],
                       observations: NDArray[Any],
                       background: NDArray[Any], groups: list[ShapGroup], *,
                       permutations: int, rng: np.random.Generator,
                       ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                  float | NDArray[np.float64]]:
    """Explain predictions relative to the same empirical marginal background.

    Each path starts at a reference row and reveals one group at a time. The columns not
    yet revealed come from that same row. The group increment is the prediction change
    averaged over reference rows and over the sampled group orders.

    Matrix-valued predictions share the same hybrids. The contributions then have shape
    (observations, groups, outputs). Vector-valued predictions retain the two-dimensional
    contribution array and scalar reference.
    """
    predictions = np.asarray(predict(observations), dtype=np.float64)
    scalar_output = predictions.ndim == 1
    predictions = predictions.reshape(len(observations), -1)
    outputs = predictions.shape[1]
    background_predictions = np.asarray(predict(background), dtype=np.float64)
    background_predictions = background_predictions.reshape(len(background), outputs)
    # Averaging large levels directly can give nonzero importance for a constant model.
    origin = background_predictions[0].copy()
    background_predictions = background_predictions - origin
    centred_predictions = predictions - origin
    reference_change = background_predictions.mean(axis=0)
    baseline = origin + reference_change
    if len(groups) == 1:
        if scalar_output:
            return centred_predictions - reference_change, predictions[:, 0], float(baseline[0])
        return (centred_predictions - reference_change)[:, None], predictions, baseline

    orders: Counter[tuple[int, ...]] = Counter()
    for position in range(0, permutations, 2):
        order = tuple(rng.permutation(len(groups)).tolist())
        orders[order] += 1
        if position + 1 < permutations:
            orders[order[::-1]] += 1

    contributions = np.zeros((len(observations), len(groups), outputs), dtype=np.float64)
    # Bound the batch size without reducing the precision of a fitted model's inputs.
    dtype = np.result_type(observations, background)
    width = observations.shape[1]
    max_rows = max(1, _SHAP_BATCH_BYTES // max(width * dtype.itemsize, outputs * 8))
    background_batch = min(len(background), max_rows)
    for first in range(0, len(background), background_batch):
        donors = background[first:first + background_batch].astype(dtype, copy=False)
        donor_base = background_predictions[first:first + len(donors)].mean(axis=0)
        donor_weight = len(donors) / len(background)
        row_batch = max(1, max_rows // (len(donors) * (len(groups) - 1)))
        for start in range(0, len(observations), row_batch):
            x = observations[start:start + row_batch]
            rows = slice(start, start + len(x))
            full = centred_predictions[rows] - donor_base
            steps_per_batch = max(1, max_rows // (len(x) * len(donors)))
            for order, count in orders.items():
                weight = donor_weight * count / permutations
                mixed = np.broadcast_to(donors, (len(x), *donors.shape)).copy()
                previous = np.zeros((len(x), outputs))
                for begin in range(0, len(groups) - 1, steps_per_batch):
                    block = order[begin:min(begin + steps_per_batch, len(groups) - 1)]
                    variants = np.empty((len(block), *mixed.shape), dtype=dtype)
                    for pos, group in enumerate(block):
                        columns = groups[group].columns
                        mixed[:, :, columns] = x[:, None, columns]
                        variants[pos] = mixed
                    fitted = np.asarray(predict(variants.reshape(-1, width)), dtype=np.float64)
                    fitted = fitted.reshape(len(block), len(x), len(donors), outputs) - origin
                    fitted -= donor_base
                    means = fitted.mean(axis=2)
                    increments = np.diff(np.concatenate((previous[None], means)), axis=0)
                    contributions[rows, list(block)] += weight * increments.swapaxes(0, 1)
                    previous = means[-1]
                contributions[rows, order[-1]] += weight * (full - previous)
    if scalar_output:
        return contributions[:, :, 0], predictions[:, 0], float(baseline[0])
    return contributions, predictions, baseline
