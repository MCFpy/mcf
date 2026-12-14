"""Created on Thu Oct 31 10:08:06 2024.

Contains IV specific functions.

@author: MLechner
# -*- coding: utf-8 -*-
"""
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from scipy import sparse

from mcf import mcf_ate
from mcf import mcf_estimation as mcf_est
from mcf import mcf_gate
from mcf import mcf_iate
from mcf import mcf_weight as mcf_w

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


# Compute weights of reduced form & 1st stage
def get_weights_iv_local(mcf_: 'ModifiedCausalForest', *,
                         mcf_1st: 'ModifiedCausalForest',
                         mcf_redf: 'ModifiedCausalForest',
                         forest_1st_dic: dict,
                         forest_redf_dic: dict,
                         iate_1st_dic: dict | None,
                         iate_eff_1st_dic: dict | None,
                         data_df: DataFrame,
                         round_: str,
                         local_effects: bool = True,
                         no_1st_weights: bool = False,
                         ) -> tuple[dict | None, dict, dict]:
    """Get IV adjusted weights."""
    if no_1st_weights:
        weights_1st_dic = None
    else:
        weights_1st_dic, _ = mcf_w.get_weights_mp(data_df, forest_1st_dic,
                                                  reg_round=round_ == 'regular',
                                                  cf_cfg=mcf_1st.cf_cfg, ct_cfg=mcf_1st.ct_cfg,
                                                  gen_cfg=mcf_1st.gen_cfg, int_cfg=mcf_1st.int_cfg,
                                                  p_cfg=mcf_1st.p_cfg, var_cfg=mcf_1st.var_cfg,
                                                  gen_tv_cfg_yes=mcf_1st.gen_tv_cfg.yes,
                                                  )
    # Scale reduced form weights by 1st stage effects
    if local_effects:
        effect_dic = iate_1st_dic if round_ == 'regular' else iate_eff_1st_dic

        if effect_dic is None:
            # With one fold the current first-stage weights also give the scaling denominator.
            if mcf_.cf_cfg.folds != 1 or weights_1st_dic is None:
                raise ValueError('Local IV scaling requires first-stage potentials from all folds.')
            potentials = first_stage_potentials(mcf_1st, weights_1st_dic, data_df, round_)
        else:
            potentials = effect_dic['y_pot']
        iate_1st = np.squeeze(potentials, axis=-1)
        iate_d_z = iate_1st[:, 1] - iate_1st[:, 0]

    weights_redf_dic, _ = mcf_w.get_weights_mp(data_df, forest_redf_dic,
                                               reg_round=round_ == 'regular',
                                               cf_cfg=mcf_redf.cf_cfg, ct_cfg=mcf_redf.ct_cfg,
                                               gen_cfg=mcf_redf.gen_cfg, int_cfg=mcf_redf.int_cfg,
                                               p_cfg=mcf_redf.p_cfg, var_cfg=mcf_redf.var_cfg,
                                               gen_tv_cfg_yes=mcf_redf.gen_tv_cfg.yes,
                                               )
    if local_effects:
        donor_weights = weights_redf_dic['w_dat_np'] if mcf_.gen_cfg.weighted else None
        weights_local_dic = scale_weights_1st_stage(
            iate_d_z, weights_redf_dic, mcf_.int_cfg.weight_as_sparse, donor_weights=donor_weights,
            unit_forest_rows=True)
    else:
        weights_local_dic = {}

    return weights_1st_dic, weights_redf_dic, weights_local_dic


def check_first_stage(effect_1st: NDArray[Any], zero_tol: float) -> None:
    """Require a finite, nonzero denominator wherever an IV ratio is computed."""
    if not np.all(np.isfinite(effect_1st)):
        raise RuntimeError('Estimated first-stage effects contain non-finite values.')

    if np.any(np.abs(effect_1st) <= zero_tol):
        raise RuntimeError('Estimated first-stage effect is zero or numerically indistinguishable '
                           'from zero. IV effects cannot be computed.'
                           )


def scale_weights_1st_stage(effect_1st: NDArray[Any],
                            weights_redf_dic: dict,
                            weight_as_sparse: bool, *,
                            donor_weights: NDArray[np.floating] | None = None,
                            unit_forest_rows: bool = False,
                            zero_tol: float = 1e-10,
                            ) -> dict:
    """Scale weights by each target's first stage, correcting unit-mass forest rows if requested."""
    effect_1st = np.asarray(effect_1st)

    check_first_stage(effect_1st, zero_tol)

    if unit_forest_rows:
        effect_1st = effect_1st.astype(np.float64, copy=False)
    if weight_as_sparse:
        inverse_stage = 1 / effect_1st.reshape(-1, 1)
        rows = weights_redf_dic['weights']
        survey = donor_weights
        if unit_forest_rows:
            survey = (np.ones(rows[0].shape[1]) if survey is None
                      else np.asarray(survey, dtype=np.float64))
        weights = []
        for row_weights in rows:
            scale = inverse_stage
            if survey is not None:
                # Measure the unit forest mass before applying the inverse first stage.
                mass = row_weights @ survey.reshape(-1, 1)
                if not np.all(np.isfinite(mass)) or np.any(mass <= 0):
                    raise ValueError('Each IV forest arm requires positive donor sampling mass.')
                scale = inverse_stage / mass
            weights.append(_scale_sparse_rows(row_weights, scale))
    else:
        rows = weights_redf_dic['weights']
        weights = []
        for obs, row in enumerate(rows):
            stage = effect_1st if len(effect_1st) < len(rows) else effect_1st[obs]
            scaled_row = []
            for indices, values in row:
                denominator = stage
                if unit_forest_rows:
                    values = np.asarray(values, dtype=np.float64)
                    mass = (values.sum() if donor_weights is None
                            else np.dot(values, donor_weights.reshape(-1)[indices]))
                    if not np.isfinite(mass) or mass <= 0:
                        raise ValueError('Each IV forest arm requires positive donor mass.')
                    denominator = stage * mass
                scaled_row.append([indices.copy(), values / denominator])
            weights.append(scaled_row)
    # Inputs such as donor outcomes are read-only. Bias-adjustment caches belong to each mapping.
    weights_scaled_dic = weights_redf_dic.copy()
    weights_scaled_dic['weights'] = weights

    return weights_scaled_dic


def _scale_sparse_rows(weights: sparse.spmatrix | sparse.sparray,
                       scale: NDArray[np.floating]) -> sparse.csr_matrix | sparse.csr_array:
    """Scale canonical CSR rows directly and keep all stored coefficients independent."""
    if (weights.format != 'csr' or not weights.has_canonical_format
            or len(scale) != weights.shape[0]):
        return weights.multiply(scale).tocsr()

    result = weights.astype(np.result_type(weights.dtype, scale.dtype), copy=True)
    # Bound each temporary scale vector to about 131,072 coefficients for typical forest rows.
    rows = max(1, 131_072 * result.shape[0] // max(1, result.nnz))
    for start in range(0, result.shape[0], rows):
        stop = min(start + rows, result.shape[0])
        ptr = result.indptr[start:stop + 1]
        result.data[ptr[0]:ptr[-1]] *= np.repeat(scale[start:stop], np.diff(ptr))
    return result


def first_stage_potentials(mcf_1st: 'ModifiedCausalForest', weights: dict, data_df: DataFrame,
                           round_: str) -> NDArray[Any]:
    """Compute the two potential treatment levels needed for the local IV denominator."""
    potentials, _, _, _, _ = mcf_iate.iate_est_mp(
        mcf_1st, weights, None, reg_round=round_ == 'regular', iv_scaling=True,
        weight_diagnostics=False,
        x_tv_df=data_df[mcf_1st.var_cfg.x_name_tv] if mcf_1st.gen_tv_cfg.yes else None)
    return potentials


def iate_1st_stage_all_folds_rounds(mcf_: 'ModifiedCausalForest',
                                    mcf_1st: 'ModifiedCausalForest',
                                    data_df: DataFrame,
                                    only_one_fold_one_round: bool, *,
                                    rounds: tuple[str, ...] | None = None,
                                    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Pool first-stage potentials across folds for each requested estimation round."""
    iate_1st_dic = iate_eff_1st_dic = None
    if rounds is None:
        rounds = mcf_.cf_cfg.est_rounds
    for fold in range(mcf_.cf_cfg.folds):
        for round_ in rounds:
            idx = 0 if only_one_fold_one_round or round_ == 'regular' else 1
            forest_1st_dic = mcf_1st.forest[fold][idx]
            if mcf_.gen_cfg.with_output and mcf_.gen_cfg.verbose:
                print(f'\n\nWeight matrix (1st stage) {fold+1} /',
                      f'{mcf_.cf_cfg.folds} forests, {round_}')
            weights_1st_dic, _ = mcf_w.get_weights_mp(data_df, forest_1st_dic,
                                                      reg_round=round_ == 'regular',
                                                      cf_cfg=mcf_1st.cf_cfg, ct_cfg=mcf_1st.ct_cfg,
                                                      gen_cfg=mcf_1st.gen_cfg,
                                                      int_cfg=mcf_1st.int_cfg,
                                                      p_cfg=mcf_1st.p_cfg, var_cfg=mcf_1st.var_cfg,
                                                      gen_tv_cfg_yes=mcf_1st.gen_tv_cfg.yes,
                                                      )
            potentials = first_stage_potentials(mcf_1st, weights_1st_dic, data_df, round_)
            if round_ == 'regular':
                iate_1st_dic, _ = mcf_est.aggregate_pots(
                    mcf_1st, potentials, None, txt='', effect_dic=iate_1st_dic,
                    fold=fold, title='IATE (1st stage')
            else:
                iate_eff_1st_dic, _ = mcf_est.aggregate_pots(
                    mcf_1st, potentials, None, txt='', effect_dic=iate_eff_1st_dic,
                    fold=fold, title='IATE additional (1st stage)')
    return iate_1st_dic, iate_eff_1st_dic


def bala_1st_redf(instances: tuple['ModifiedCausalForest', 'ModifiedCausalForest',
                                   'ModifiedCausalForest'], *,
                  weights: tuple[dict, dict, dict],
                  bala_1st_dic: dict,
                  bala_redf_dic: dict,
                  data_df: DataFrame,
                  fold: int,
                  ) -> tuple[dict, dict]:
    """Perform balancing tests for 1st stage and reduced form."""
    mcf_, mcf_1st, mcf_redf = instances
    _, weights_1st_dic, weights_redf_dic = weights
    reference_treatment = mcf_.var_cfg.d_name[0]
    _, y_pot_f, y_pot_var_f, txt_w_f = mcf_ate.ate_est(
        mcf_1st, data_df, weights_1st_dic, balancing_test=True,
        reference_treatment=reference_treatment)
    # Aggregate Balancing results over folds
    bala_1st_dic, _ = mcf_est.aggregate_pots(mcf_1st, y_pot_f, y_pot_var_f,
                                          txt=txt_w_f, effect_dic=bala_1st_dic, fold=fold,
                                          title='Reduced form balancing check: ',
                                          )

    _, y_pot_f, y_pot_var_f, txt_w_f = mcf_ate.ate_est(
        mcf_redf, data_df, weights_redf_dic, balancing_test=True,
        reference_treatment=reference_treatment)
    # Aggregate Balancing results over folds
    bala_redf_dic, _ = mcf_est.aggregate_pots(mcf_redf, y_pot_f, y_pot_var_f,
                                              txt=txt_w_f, effect_dic=bala_redf_dic, fold=fold,
                                              title='Reduced form balancing check: ',
                                              )
    return bala_1st_dic, bala_redf_dic


def ate_iv(instances: tuple['ModifiedCausalForest', 'ModifiedCausalForest',
                            'ModifiedCausalForest'], *,
           weights: tuple[dict, dict, dict],
           late_local_dic: dict,
           ate_1st_dic: dict,
           ate_redf_dic: dict,
           data_df: DataFrame,
           fold: int,
           local_effects: bool = True,
           joint_stages: tuple[Callable, Callable] | None = None,
           ) -> tuple[NDArray[Any] | None, dict | None, NDArray[Any], dict, NDArray[Any], dict]:
    """Compute the local LATE and both stages for the current forest."""
    # Unpack inputs
    mcf_, mcf_1st, mcf_redf = instances
    weights_local_dic, weights_1st_dic, weights_redf_dic = weights

    # 1st stage for current fold
    reference_treatment = mcf_.var_cfg.d_name[0]
    first_sink, reduced_sink = (None, None) if joint_stages is None else joint_stages
    w_ate_1st, y_pot_1st_f, y_pot_var_1st_f, txt_w_1st_f = mcf_ate.ate_est(
        mcf_1st, data_df, weights_1st_dic, reference_treatment=reference_treatment,
        joint_stage=first_sink)
    # Reduced form for current fold
    w_ate_redf, y_pot_redf_f, y_pot_var_redf_f, txt_w_redf_f = mcf_ate.ate_est(
        mcf_redf, data_df, weights_redf_dic, reference_treatment=reference_treatment,
        joint_stage=reduced_sink)
    # Aggregate ATEs over folds
    ate_1st_dic, _ = mcf_est.aggregate_pots(mcf_1st, y_pot_1st_f, y_pot_var_1st_f,
                                           txt=txt_w_1st_f, effect_dic= ate_1st_dic, fold=fold,
                                           title='ATE (1st stage)',
                                           )
    ate_redf_dic, _ = mcf_est.aggregate_pots(mcf_redf, y_pot_redf_f, y_pot_var_redf_f,
                                             txt=txt_w_redf_f, effect_dic=ate_redf_dic, fold=fold,
                                             title='ATE (reduced form)',
                                             )
    if local_effects:
        w_late_local, y_pot_f_local, y_pot_var_f_local, txt_w_f_local = mcf_ate.ate_est(
            mcf_, data_df, weights_local_dic, iv=True,
            )
        # Aggregate ATEs over folds
        late_local_dic, _ = mcf_est.aggregate_pots(mcf_, y_pot_f_local, y_pot_var_f_local,
                                                   txt=txt_w_f_local, effect_dic=late_local_dic,
                                                   fold=fold, title='LATE(local)',
                                                   )
    else:
        w_late_local = late_local_dic = None

    return w_late_local, late_local_dic, w_ate_1st, ate_1st_dic, w_ate_redf, ate_redf_dic


def bgate_iv(mcf_: 'ModifiedCausalForest',
             data_df: DataFrame, *,
             lbgate_global_dic: dict[str, Any] | None,
             lbgate_local_dic: dict[str, Any] | None,
             lbgate_m_late_global_dic: dict[str, Any] | None,
             lbgate_m_late_local_dic: dict[str, Any] | None,
             fold: int,
             iv_tuple: tuple['ModifiedCausalForest', 'ModifiedCausalForest',
                             dict, dict] | None = None,
             gate_type: str = 'BGATE',
             title: str = 'LBGATE',
             global_effects: bool = False,
             local_effects: bool = True,
             round_: str = 'regular',
             ) -> tuple[dict[str, Any] | None, dict[str, Any] | None,
                        dict[str, Any] | None, dict[str, Any] | None,
                        dict[str, Any] | None, dict[str, Any] | None, str]:
    """Compute BGATE with instrumental variables."""
    txt_b = ''
    if global_effects:

        raise NotImplementedError('LBGATEs, LCGATEs, and LGATEs are not '
                                  'implemented for global compliers.'
                                  )
    lbgate_est_global_dic = None

    if local_effects:
        (y_pot_lbgate_f, y_pot_var_lbgate_f, y_pot_mlate_lbgate_f,
         y_pot_mlate_var_lbgate_f, lbgate_est_local_dic, txt_w_f, txt_b,
         ) = mcf_gate.bgate_est(mcf_, data_df, None,
                                gate_type=gate_type, iv_tuple=iv_tuple, iv_round=round_,
                                )
        lbgate_local_dic, _ = mcf_est.aggregate_pots(mcf_, y_pot_lbgate_f, y_pot_var_lbgate_f,
                                                     txt=txt_w_f, effect_dic=lbgate_local_dic,
                                                     fold=fold, pot_is_list=True,
                                                     title=title+' (local)'
                                                     )
        if y_pot_mlate_lbgate_f is not None:
            lbgate_m_late_local_dic, _ = mcf_est.aggregate_pots(mcf_, y_pot_mlate_lbgate_f,
                                                                y_pot_mlate_var_lbgate_f,
                                                                txt=txt_w_f,
                                                                effect_dic=lbgate_m_late_local_dic,
                                                                fold=fold, pot_is_list=True,
                                                                title=title + ' minus LATE (local)',
                                                                )
    else:
        lbgate_est_local_dic = None

    return (lbgate_global_dic, lbgate_local_dic, lbgate_m_late_global_dic, lbgate_m_late_local_dic,
            lbgate_est_global_dic, lbgate_est_local_dic, txt_b
            )


def gate_iv(mcf_: 'ModifiedCausalForest',
            data_df: DataFrame, *,
            weights: tuple[dict, dict, dict],
            # w_late_global: npt.NDArray[Any],
            w_late_local: NDArray[Any],
            lgate_global_dic: dict,
            lgate_local_dic: dict,
            lgate_m_late_global_dic: dict,
            lgate_m_late_local_dic: dict,
            fold: int,
            title: str = 'LGATE',
            global_effects: bool = False,
            local_effects: bool = True,
            ) -> tuple[dict, dict, dict, dict, dict, dict,]:
    """Compute GATE with instrumental variables."""
    # weights_local_dic, weights_1st_dic, weights_redf_dic = weights
    weights_local_dic, _, _ = weights
    if global_effects:
        raise NotImplementedError('LBGATEs, LCGATEs, and LGATEs are not implemented for global '
                                  'compliers.'
                                  )
    lgate_est_global_dic = None

    if local_effects:
        (y_pot_lgate_f, y_pot_var_lgate_f, y_pot_mlate_lgate_f,
         y_pot_mlate_var_lgate_f, lgate_est_local_dic, txt_w_f
         ) = mcf_gate.gate_est(mcf_, data_df, weights_local_dic, w_late_local, iv=True)

        lgate_local_dic, _ = mcf_est.aggregate_pots(mcf_, y_pot_lgate_f, y_pot_var_lgate_f,
                                                    txt=txt_w_f, effect_dic=lgate_local_dic,
                                                    fold=fold,
                                                    pot_is_list=True, title=title+' (local)'
                                                 )
        if y_pot_mlate_lgate_f is not None:
            lgate_m_late_local_dic, _ = mcf_est.aggregate_pots(mcf_, y_pot_mlate_lgate_f,
                                                               y_pot_mlate_var_lgate_f,
                                                               txt=txt_w_f,
                                                               effect_dic=lgate_m_late_local_dic,
                                                               fold=fold, pot_is_list=True,
                                                               title=title + ' minus LATE (local)',
                                                               )
    else:
        lgate_est_local_dic = None

    return (lgate_global_dic, lgate_local_dic, lgate_m_late_global_dic,
            lgate_m_late_local_dic, lgate_est_global_dic, lgate_est_local_dic
            )


def iate_iv(mcf_: 'ModifiedCausalForest', *,
            weights_dic: dict[str, Any],
            iate_dic: dict[str, Any] | None,
            iate_m_ate_dic: dict[str, Any] | None,
            w_ate: NDArray[Any] | None,
            round_: str,
            fold: int,
            iv: bool = True,
            title: str = 'LIATE',
            x_tv_df: DataFrame | None = None,
            ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Accumulate individual effects and deviations within one IV estimation round."""
    pot_y, pot_y_var, pot_y_m_ate, pot_y_m_ate_var, txt = mcf_iate.iate_est_mp(
        mcf_, weights_dic, w_ate, reg_round=round_ == 'regular', iv=iv,
        weight_diagnostics=mcf_.p_cfg.iate_m_ate,
        x_tv_df=x_tv_df if mcf_.gen_tv_cfg.yes else None,
        )
    iate_dic, _ = mcf_est.aggregate_pots(
        mcf_, pot_y, pot_y_var, txt=txt, effect_dic=iate_dic, fold=fold, title=title,
        )
    if pot_y_m_ate is not None:
        deviation_title = title + (' minus LATE' if iv else ' minus ATE')
        iate_m_ate_dic, _ = mcf_est.aggregate_pots(
            mcf_, pot_y_m_ate, pot_y_m_ate_var, txt=txt, effect_dic=iate_m_ate_dic,
            fold=fold, title=deviation_title,
            )
    return iate_dic, iate_m_ate_dic
