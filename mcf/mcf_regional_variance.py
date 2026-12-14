"""Sampling variance of C prediction covariates in regional welfare certification."""

from typing import Any, TYPE_CHECKING

import numpy as np
from pandas import DataFrame
from scipy.sparse import csr_matrix

from mcf import mcf_bias_adjustment as mcf_ba
from mcf import mcf_general as mcf_gp

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


class RegionalPredictionVariance:
    """Combine the same randomly sampled prediction rows across fitted forest folds."""

    def __init__(self, n_pred: int, treatment: int, identifiers: DataFrame | None = None) -> None:
        self.treatment = treatment
        self.row_scores = np.zeros(n_pred)
        # Balanced delete-groups limit repeated pooled regressions for large regional samples.
        n_groups = min(n_pred, max(64, int(np.ceil(np.sqrt(n_pred)))))
        self.groups = np.random.default_rng(124721).permutation(n_pred) % n_groups
        if (n_groups < n_pred and identifiers is not None and not identifiers.isna().any(axis=None)
                and not identifiers.duplicated().any()):
            # Scatter the seeded groups from a stable ID order back to the supplied row order.
            ids = identifiers.reset_index(drop=True)
            try:
                ordered = ids.sort_values(ids.columns.tolist())
            except TypeError:
                # Mixed-type IDs such as 1 and '1' are distinct but cannot be compared directly.
                ordered = ids.sort_values(ids.columns.tolist(), key=lambda values: values.map(
                    lambda value: (type(value).__name__, repr(value))))
            self.groups[ordered.index.to_numpy()] = self.groups.copy()
        self.counts = np.bincount(self.groups)
        self.group_scores = np.zeros(n_groups)
        self.nonlinear = False

    def add_fold(self, model: 'ModifiedCausalForest', weights_dic: dict[str, Any],
                 full_value: float) -> None:
        """Reuse one fold's leaf weights and original aggregate policy point estimate."""
        n_pred = len(self.groups)
        if n_pred < 2:
            return
        outcome = np.asarray(weights_dic['y_dat_np'][:, 0], dtype=np.float64)
        treatment = self.treatment
        weights = weights_dic['weights']
        if model.int_cfg.weight_as_sparse:
            rows = csr_matrix(weights[treatment], dtype=np.float64)
        else:
            treated = [row[treatment] for row in weights]
            lengths = [len(indices) for indices, _ in treated]
            rows = csr_matrix((np.concatenate([w for _, w in treated]).astype(np.float64),
                               np.concatenate([indices for indices, _ in treated]),
                               np.r_[0, np.cumsum(lengths)]), shape=(n_pred, len(outcome)))
        totals = np.asarray(rows.sum(axis=1)).ravel()
        if not np.isfinite(totals).all() or np.any(totals <= model.int_cfg.zero_tol):
            raise ValueError('Regional prediction weights must have positive finite mass.')
        rescale = np.abs(totals - 1) >= model.int_cfg.sum_tol
        if rescale.any():
            totals[~rescale] = 1
            rows = rows.multiply((1 / totals)[:, None]).tocsr()
        weight_sum = np.asarray(rows.sum(axis=0)).ravel()
        max_share = model.p_cfg.max_weight_share
        # With nonnegative weights this bound also covers every delete-group replicate.
        smallest_sample = n_pred - self.counts.max()
        cap_inactive = (max_share >= 1
                        or weight_sum.max() / smallest_sample + model.int_cfg.zero_tol < max_share)
        if not model.p_ba_cfg.yes and cap_inactive:
            # The pooled estimator is a mean of fitted responses at the C covariates.
            self.row_scores += rows @ outcome
            return

        # Clipping and bias adjustment act on pooled weights. Deleting rows changes that
        # transformation and, with bias adjustment, the target covariate mean itself.
        self.nonlinear = True
        int_cfg = model.int_cfg
        ba = model.p_ba_cfg
        ba_data = mcf_ba.get_ba_data_prediction(weights_dic, ba) if ba.yes else None
        for group, count in enumerate(self.counts):
            dropped = self.groups == group
            removed = np.asarray(rows[dropped].sum(axis=0)).ravel()
            remaining = n_pred - count
            pooled = (weight_sum - removed) / remaining
            if ba.yes:
                target = mcf_ba.target_ba_data(ba_data, rows=~dropped)
                pooled = mcf_ba.bias_correction_wregr(pooled, outcome, target,
                                                      out_dtype=np.float32,
                                                      pos_weights_only=ba.pos_weights_only,
                                                      zero_tol=int_cfg.zero_tol,
                                                      ridge=ba.ridge, cv_k=ba.cv_k,
                                                      treatment_index=treatment).astype(np.float64)
            if max_share < 1:
                pooled, _, _ = mcf_gp.bound_norm_weights(
                    pooled, max_weight_share=max_share, zero_tol=int_cfg.zero_tol,
                    sum_tol=int_cfg.sum_tol, negative_weights_possible=ba.yes)
            total = pooled.sum()
            if abs(total - 1) >= int_cfg.sum_tol and abs(total) >= int_cfg.sum_tol:
                pooled /= abs(total)
            if not (ba.yes or int_cfg.keep_w0):
                pooled[np.abs(pooled) <= int_cfg.zero_tol] = 0
            deleted_value = pooled @ outcome
            self.group_scores[group] += (full_value
                                         + remaining / count * (full_value - deleted_value))

    def variance(self, folds: int, local_levels: Any) -> float:
        """Add back each row's local-centering level before measuring between-row variation."""
        n_pred = len(self.groups)
        if n_pred < 2:
            return np.nan
        scores = self.row_scores / folds
        if hasattr(local_levels, 'to_numpy'):
            scores += local_levels.to_numpy().reshape(-1)
        if not self.nonlinear:
            return float(np.var(scores, ddof=1) / n_pred)
        group_means = np.bincount(self.groups, weights=scores) / self.counts
        pseudo_values = self.group_scores / folds + group_means
        centered = pseudo_values - np.average(pseudo_values, weights=self.counts)
        variance = np.average(centered ** 2, weights=self.counts)
        return float(variance / (len(self.counts) - 1))
