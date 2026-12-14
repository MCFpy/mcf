"""Treatment-version regression weights for supplied allocation rules."""
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf import mcf_bias_adjustment as mcf_ba
from mcf import mcf_versions as mcf_tv

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


def version_allocation_weights(mcf_: 'ModifiedCausalForest',
                                data_df: pd.DataFrame,
                                weights_dic: dict[str, Any],
                                alloc_names: list[str],
                                ) -> tuple[NDArray[np.float64], str]:
    """Return policy weights with total mass equal to the prediction sample size.

    Allocation codes index the rows of gen_tv_cfg.d_all_values. Each policy/version
    cell gets its own forest-weighted regression and prediction reference population.
    Normalized cell weights are multiplied by the number of assigned observations.
    The caller applies its existing policy-level normalization, capping and inference.
    """
    gen_cfg, cfg, int_cfg = mcf_.gen_cfg, mcf_.gen_tv_cfg, mcf_.int_cfg
    zero_tol, sum_tol = int_cfg.zero_tol, int_cfg.sum_tol
    y_train = weights_dic['y_dat_np']
    n_pred, n_train = len(data_df), len(y_train)
    if n_pred == 0:
        raise ValueError('Version allocation evaluation requires prediction observations.')
    values = data_df[alloc_names].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
        raise ValueError('Version allocation codes must be finite integers.')
    no_versions = cfg.no_of_treat_all
    if np.any(values < 0) or np.any(values >= no_versions):
        raise ValueError('Version allocation codes must index gen_tv_cfg.d_all_values.')
    allocations = values.astype(np.int64)

    d_train, x_train, x_pred = mcf_tv.get_tv_data(data_df, weights_dic, mcf_.var_cfg,
                                                zero_tol=zero_tol,
                                                score_names=cfg.score_names,
                                                )
    score_type = cfg.score_type or ()
    if isinstance(score_type, str):
        score_type = (score_type,)
    global_scores = (cfg.addscores and not cfg.score_version_local
                     and ('prop_version' in score_type or 'prog_version' in score_type))
    scores_pred = None
    if global_scores and x_train is not None and x_pred is not None:
        scores_round = cfg.scores_version_round
        if scores_round is None or len(scores_round) != gen_cfg.no_of_treat:
            raise ValueError('Global version scores must contain one entry per main treatment.')
        if len(x_pred) != n_pred:
            raise ValueError('Version-regression covariates do not match prediction rows.')
        for score_dc in scores_round:
            if score_dc.names is None or len(score_dc.names) == 0:
                continue
            if score_dc.scores_np is None:
                raise ValueError('Global version-score allocations require cached outcome scores.')
            if score_dc.scores_np.shape != (n_train, len(score_dc.names)):
                raise ValueError('Cached version scores do not match the forest outcome rows '
                                 'and score columns.')
        scores_pred = mcf_tv.predict_version_scores(data_df, scores_round,
                                                     ps_yes='prop_version' in score_type,
                                                     pg_yes='prog_version' in score_type,
                                                     dtype=np.float64, zero_tol=zero_tol,
                                                     )

    ba_data = (mcf_ba.get_ba_data_prediction(weights_dic, mcf_.p_ba_cfg, data_df=data_df)
               if mcf_.p_ba_cfg.yes else None)
    stops = np.cumsum(cfg.no_of_treat_per_main)
    starts = np.r_[0, stops[:-1]]
    forest_weights = weights_dic['weights']
    policy_weights = np.zeros((len(alloc_names), n_train), dtype=np.float64)
    txt = ''
    for policy_idx, policy_name in enumerate(alloc_names):
        for version_idx in np.unique(allocations[:, policy_idx]):
            selected = allocations[:, policy_idx] == version_idx
            rows = np.flatnonzero(selected)
            main_idx = int(np.searchsorted(stops, version_idx, side='right'))
            first_idx = int(starts[main_idx])
            sub_idx = int(version_idx - first_idx)
            base_weights = np.zeros(n_train, dtype=np.float64)
            for row_idx in rows:
                if int_cfg.weight_as_sparse:
                    row = forest_weights[main_idx][row_idx, :].tocsr()
                    if not row.has_canonical_format:
                        row.sum_duplicates()
                    indices = row.indices
                    values = row.data.astype(np.float64, copy=True)
                else:
                    indices, row_values = forest_weights[row_idx][main_idx]
                    values = np.asarray(row_values, dtype=np.float64).copy()
                total = np.sum(values)
                if total <= zero_tol:
                    raise RuntimeError(f'Empty leaf for allocation {policy_name}, '
                                       f'version {version_idx}, observation {row_idx}.')
                if not (1 - sum_tol) < total < (1 + sum_tol):
                    values /= total
                np.add.at(base_weights, indices, values)
            # Retain the ATE input scale; normalizing here changes the ridge penalty.
            eval_weights = selected.astype(np.float64) if x_pred is not None else None
            ba_target = mcf_ba.target_ba_data(ba_data, rows=rows) if ba_data is not None else None
            adjusted, container, _, _, _, _, txt_cell = mcf_tv.version_wregr(
                base_weights,
                cfg=cfg, ba_cfg=mcf_.p_ba_cfg, ba_data=ba_target, y_train=y_train, d_train=d_train,
                x_train=x_train, x_pred=x_pred,
                weights_eval=eval_weights,
                treat_idx=first_idx, maintreat_idx=main_idx, subtreat_idx=0,
                int_dtype=np.float64, out_dtype=np.float32,
                zero_tol=zero_tol, ridge=cfg.estimator == 'ridge',
                penalize_version=cfg.penalize_version[main_idx],
                return_residuals=False, standardize_x=True,
                mp_parallel=gen_cfg.mp_parallel, obs_bigdata=int_cfg.obs_bigdata,
                allow_local_version_scores=True,
                use_train_score_cache=scores_pred is not None,
                scores_pred=None if scores_pred is None else scores_pred[main_idx],
                )
            if sub_idx:
                if container is None or container[sub_idx] is None:
                    raise RuntimeError('Version regression did not return the allocated version.')
                adjusted = container[sub_idx]
            adjusted = np.asarray(adjusted, dtype=np.float64)
            total = np.sum(adjusted)
            if not np.isfinite(total) or abs(total) <= zero_tol:
                raise RuntimeError('Treatment-version allocation produced zero-sum weights.')
            policy_weights[policy_idx] += len(rows) * adjusted / total
            txt += txt_cell

    return policy_weights, txt
