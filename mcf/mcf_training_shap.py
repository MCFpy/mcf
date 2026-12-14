"""Grouped SHAP diagnostics for models fitted during MCF training."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from textwrap import fill
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf.mcf_iate_shap import ShapGroup, ShapReport, sampled_group_shap, shap_feature_aliases
from mcf.mcf_iate_shap import save_shap_csv, shap_feature_groups
from mcf.mcf_print_stats import print_mcf

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


@dataclass(slots=True, frozen=True)
class ShapFold:
    """Attributions for sampled holdout rows explained by the same fitted model."""

    fold: int
    rows: NDArray[np.intp]
    contributions: NDArray[np.float64]
    predictions: NDArray[np.float64]
    reference: NDArray[np.float64]
    reference_size: int


@dataclass(slots=True, kw_only=True)
class TrainingShap:
    """Sample held-out rows once and explain them under the corresponding fitted model."""

    groups: list[ShapGroup]
    missing_covariates: list[str]
    observation_ids: NDArray[Any]
    selected: NDArray[np.bool_]
    background_size: int
    permutations: int
    rng: np.random.Generator
    folds: list[ShapFold] = field(default_factory=list)

    @classmethod
    def from_estimator(cls, mcf_: 'ModifiedCausalForest | None', x_names: list[str],
                       dummy_names: dict[str, list[str]] | None, observation_ids: NDArray[Any],
                       ) -> 'TrainingShap | None':
        """Prepare one diagnostic if training SHAP and output are enabled."""
        if (mcf_ is None or not training_shap_enabled(mcf_) or not x_names
                or not len(observation_ids)):
            return None
        post = mcf_.post_cfg
        requested = getattr(post, 'shap_groups', None)
        dummy_groups = [[*dummies, name] for name, dummies in (dummy_names or {}).items()]
        groups = shap_feature_groups(x_names, dummy_groups, requested,
                                     aliases=shap_feature_aliases(mcf_.data_train_dict),
                                     allow_missing=True)
        missing = sorted({name for names in (requested or {}).values() for name in names}
                         .difference(name for group in groups for name in group.variables))
        rng = np.random.default_rng(483019)
        size = min(len(observation_ids), getattr(post, 'shap_max_obs', 200))
        selected = np.zeros(len(observation_ids), dtype=bool)
        selected[rng.choice(len(selected), size=size, replace=False)] = True
        return cls(groups=groups, missing_covariates=missing, observation_ids=observation_ids,
                   selected=selected, background_size=getattr(post, 'shap_background_size', 16),
                   permutations=getattr(post, 'shap_permutations', 16), rng=rng)

    def explain(self, predict: Callable[[NDArray[Any]], NDArray[np.floating]] | None,
                test: NDArray[Any] | pd.DataFrame, train: NDArray[Any] | pd.DataFrame, *,
                positions: NDArray[np.intp] | None = None, fold: int = 1,
                offsets: NDArray[np.float64] | float = 0,
                ) -> None:
        """Explain a fold's held-out rows. With a constant fit, offsets give its exact values."""
        selected = self.selected if positions is None else self.selected[positions]
        local_rows = np.flatnonzero(selected)
        if not len(local_rows):
            return
        donor_rows = self.rng.choice(len(train), size=min(len(train), self.background_size),
                                     replace=False)
        if predict is None:
            # An intercept-only model gives its reference prediction for every coalition.
            reference = np.zeros_like(np.atleast_1d(offsets), dtype=np.float64)
            fitted = np.broadcast_to(reference, (len(local_rows), len(reference)))
            shap = np.zeros((len(local_rows), len(self.groups), len(reference)))
        else:
            test_sample = (test.iloc[local_rows].to_numpy() if isinstance(test, pd.DataFrame)
                           else test[local_rows])
            train_sample = (train.iloc[donor_rows].to_numpy() if isinstance(train, pd.DataFrame)
                            else train[donor_rows])
            shap, fitted, reference = sampled_group_shap(
                predict, test_sample, train_sample, self.groups,
                permutations=self.permutations, rng=self.rng)
            if shap.ndim == 2:
                shap = shap[:, :, None]
                fitted = fitted[:, None]
        rows = local_rows if positions is None else positions[local_rows]
        # Centring regressions can have large outcome offsets. Apply them after attribution.
        self.folds.append(ShapFold(fold, rows, shap, fitted + offsets,
                                   np.atleast_1d(reference) + offsets, len(donor_rows)))

    def report(self, mcf_: 'ModifiedCausalForest', *, key: str, stem: str,
               title: str, targets: list[str], scope: str, probabilities: bool = False,
               ) -> None:
        """Save signed contributions and show their mean absolute values in TXT and PDF."""
        rows = np.concatenate([fold.rows for fold in self.folds])
        order = np.argsort(rows, kind='stable')
        rows = rows[order]
        shap = np.concatenate([fold.contributions for fold in self.folds])[order]
        fitted = np.concatenate([fold.predictions for fold in self.folds])[order]
        reference = np.concatenate([np.broadcast_to(fold.reference, fold.predictions.shape)
                                    for fold in self.folds])[order]
        fold_ids = np.concatenate([np.full(len(fold.rows), fold.fold) for fold in self.folds])
        fold_ids = fold_ids[order]
        labels = [group.label for group in self.groups]
        no_targets = len(targets)
        local = pd.DataFrame(shap.swapaxes(1, 2).reshape(-1, len(labels)),
                             columns=[f'SHAP {label}' for label in labels])
        local.insert(0, 'reference_prediction', reference.reshape(-1))
        local.insert(0, 'prediction', fitted.reshape(-1))
        local.insert(0, 'target', np.tile(targets, len(rows)))
        local.insert(0, 'fold', np.repeat(fold_ids, no_targets))
        local.insert(0, 'observation_id', np.repeat(self.observation_ids[rows], no_targets))
        local.insert(0, 'row_position', np.repeat(rows, no_targets))
        path = save_shap_csv(local, mcf_.gen_cfg.outpath, stem)

        unit = 'percentage points' if probabilities else 'outcome units'
        means = np.abs(shap).mean(axis=0) * (100 if probabilities else 1)
        table = pd.DataFrame(means, columns=targets,
                             index=pd.Index(labels, name='Variable or group'))
        table = table.sort_values(targets[0], ascending=False, kind='stable')
        table = table.apply(lambda column: column.map('{:.6g}'.format))
        references = [fold.reference_size for fold in self.folds]
        ref_size = str(max(references))
        if min(references) < max(references):
            ref_size = f'{min(references)} to {max(references)}'
        note = (
            f'{scope} SHAP explains {len(rows):,} of {len(self.selected):,} held-out rows. '
            f'Each reported fold uses {ref_size} sampled training rows as its reference. '
            f'The budget is {self.permutations:,} group orderings per explained row. '
            f'Values are mean absolute SHAP in {unit}. '
            'Signed contributions sum to the prediction minus the reference for each row.'
            )
        if probabilities:
            note += ' The CSV gives probabilities and changes on the 0 to 1 probability scale.'
        if no_targets > 1:
            note += ' Groups are ordered by the first column.'
        definitions = [f'{group.label} = {", ".join(group.variables)}' for group in self.groups
                       if group.variables != (group.label,)]
        if definitions:
            note += '\nGroup definitions\n' + '\n'.join(definitions)
        if self.missing_covariates:
            note += '\nRequested covariates absent from this fit are '
            note += ', '.join(self.missing_covariates) + '.'
        note += (f'\nSigned values are in {path.name} in the training output folder. '
                 f'Observation IDs use {mcf_.var_cfg.id_name[0]}. Row positions start at zero '
                 'within the evaluation sample for this diagnostic.')
        details = '\n'.join(fill(line, width=100) for line in note.splitlines())
        msg = f'\n{title}\n' + '-' * 75 + '\n' + details
        print_mcf(mcf_.gen_cfg, msg + '\n\n' + table.reset_index().to_string(index=False),
                  summary=True)
        mcf_.report.setdefault(key, []).append(ShapReport(title, table, note))


def class_events(variable: str, levels: Iterable[Any], mapping: Mapping[Any, Any]) -> list[str]:
    """Name fitted classes in input units, including multiple originals sharing a code."""
    originals: dict[Any, list[Any]] = {}
    for label, code in mapping.items():
        originals.setdefault(code, []).append(label)
    categories = [originals.get(level, [level]) for level in levels]
    labels = [label for group in categories for label in group]
    format_label = str if len({str(label) for label in labels}) == len(labels) else repr
    events = []
    for group in categories:
        if len(group) == 1:
            events.append(f'{variable} = {format_label(group[0])}')
        else:
            values = ', '.join(format_label(label) for label in group)
            events.append(f'{variable} in {{{values}}}')
    return events


def training_shap_enabled(mcf_: 'ModifiedCausalForest | None') -> bool:
    """Check the training-only option, including estimators saved before it was added."""
    return (mcf_ is not None and mcf_.gen_cfg.with_output
            and getattr(mcf_.post_cfg, 'shap_training', False))
