"""
Created on Mon Nov 24 13:53:14 2025.

@author: MLechner

 -*- coding: utf-8 -*-
"""
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import fields
from numbers import Real
from pathlib import Path
from threading import Lock, RLock
from typing import Any, TYPE_CHECKING
from weakref import WeakKeyDictionary

import numpy as np

from mcf import mcf_init_values_cfg as mcf_initvals
from mcf.mcf_init_predict import PBiasAdjustmentCfg, PCfg, PostCfg, resolve_shap_aliases
from mcf.mcf_iv_donors import DonorLayout, iv_donor_layout
from mcf.mcf_print_stats import print_dic
from mcf.mcf_general_sys import define_outpath

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest


# Locks belong to live estimators in this process, outside their pickle/deepcopy state.
_prediction_locks = WeakKeyDictionary()
_prediction_locks_guard = Lock()


def prediction_copy(fitted: 'ModifiedCausalForest', *, delete_forest: bool,
                    ) -> 'ModifiedCausalForest':
    """Give a prediction private settings and writable bookkeeping, sharing fitted payloads."""
    working = copy(fitted)
    for name, cfg in vars(fitted).items():
        if name.endswith('_cfg'):
            setattr(working, name, copy(cfg))

    # Data preparation can extend or rename the variable lists. Treatment recodings are read-only.
    for field in fields(working.var_cfg):
        names = getattr(working.var_cfg, field.name)
        if isinstance(names, list):
            setattr(working.var_cfg, field.name, names.copy())
    # Older version fits may recover missing labels on their first prediction.
    working.gen_tv_cfg.d_dict = copy(fitted.gen_tv_cfg.d_dict)
    working.report = fitted.report.copy()
    working.report['predict_list'] = fitted.report['predict_list'].copy()
    working.time_strings = fitted.time_strings.copy()
    if delete_forest and fitted.forest is not None:
        # Defer deletion until success. Copy the fold lists and dictionaries, never the tree data.
        working.forest = [None if fold is None else [copy(forest) for forest in fold]
                          for fold in fitted.forest]
    return working


@contextmanager
def prediction_state(fitted: 'ModifiedCausalForest', *, iv: bool = False,
                     ) -> Iterator['ModifiedCausalForest']:
    """Commit changes to the caller and its fitted IV stages only on successful return."""
    with _prediction_locks_guard:
        lock = _prediction_locks.setdefault(fitted, RLock())
    with lock:
        delete_forest = fitted.int_cfg.del_forest
        working = prediction_copy(fitted, delete_forest=delete_forest)
        if iv:
            working.iv_mcf = {name: (None if stage is None else
                                     prediction_copy(stage, delete_forest=delete_forest))
                              for name, stage in fitted.iv_mcf.items()}
        yield working
        if iv:
            for name, stage in working.iv_mcf.items():
                if stage is not None:
                    vars(fitted.iv_mcf[name]).update(vars(stage))
            working.iv_mcf = fitted.iv_mcf
        vars(fitted).update(vars(working))


def change_keywords(mcf_: 'ModifiedCausalForest',
                    estimator: str,
                    predict_analyse: str,
                    new_keywords: dict[str, Any],
                    ) -> DonorLayout | None:
    """Apply controlling settings before validating the variable lists they enable."""
    iv = estimator == 'iv'
    analysis = predict_analyse == 'analyse'
    prediction = predict_analyse == 'predict'

    check_if_good_instance(mcf_.instance_used_for_training, mcf_.instance_used_for_prediction,
                           prediction, analysis,
                           )
    check_if_dictionary(new_keywords)
    new_keywords = resolve_shap_aliases(new_keywords)
    if 'shap_training' in new_keywords:
        raise ValueError('Set shap_training in the constructor before train() or train_iv().')

    # Validate the entire option set before committing it, including for direct analysis calls.
    fitted = mcf_
    mcf_ = copy(fitted)
    configs = ('gen_cfg', 'gen_tv_cfg', 'p_cfg', 'p_ba_cfg', 'post_cfg', 'var_cfg', 'cs_cfg')
    for name in configs:
        setattr(mcf_, name, copy(getattr(fitted, name)))

    control_keys = ('p_ate_no_se_only', 'p_ba', 'p_ba_use_x', 'p_bt_yes', 'p_bgate', 'p_cbgate')
    variable_keys = ('var_z_name_ord', 'var_z_name_unord',
                     'var_x_name_balance_test_ord', 'var_x_name_balance_test_unord',
                     'var_x_name_balance_bgate', 'var_x_name_ba',
                     )
    ordered_keys = [key for key in control_keys if key in new_keywords]
    ordered_keys.extend(key for key in new_keywords
                        if key not in control_keys and key not in variable_keys)
    # Resolve dependent defaults only after the options governing them have been applied.
    dependent = [key for key in ('p_atet', 'p_iate_se')
                 if key in new_keywords and new_keywords[key] is None]
    reset_stats = 'post_est_stats' in new_keywords and new_keywords['post_est_stats'] is None
    if reset_stats:
        ordered_keys.remove('post_est_stats')
    ordered_keys = [key for key in ordered_keys if key not in dependent] + dependent
    for key in ordered_keys:
        value = new_keywords[key]
        if key == 'p_bt_yes' and value is None:
            has_balance_names = any(new_keywords.get(name, getattr(mcf_.var_cfg, name[4:]))
                                    for name in variable_keys[2:4])
            if not has_balance_names:
                value = False
        mcf_ = change_method_for_prediction_and_analysis(mcf_, key, value, iv=iv)

    if mcf_.p_cfg.ate_no_se_only:
        for name in ('atet', 'gatet', 'bgate', 'cbgate', 'bt_yes', 'iate', 'iate_se',
                     'iate_m_ate', 'qiate', 'qiate_se', 'qiate_m_mqiate', 'qiate_m_opp',
                     'se_boot_ate', 'se_boot_gate', 'se_boot_iate', 'se_boot_qiate'):
            setattr(mcf_.p_cfg, name, False)

    if reset_stats:
        default_post = PostCfg.from_args(mcf_.p_cfg)
        mcf_.post_cfg.est_stats = default_post.est_stats
        mcf_.post_cfg.add_pred_to_data_file = default_post.add_pred_to_data_file

    # New grouping variables can enable GATEs, so resolve them before BGATE balancing names.
    for key in variable_keys[:2]:
        if key in new_keywords:
            mcf_ = change_method_for_prediction_and_analysis(mcf_, key, new_keywords[key], iv=iv)
    mcf_.var_cfg.z_name = (mcf_.var_cfg.z_name_cont
                           + mcf_.var_cfg.z_name_ord
                           + mcf_.var_cfg.z_name_unord
                           )
    mcf_.p_cfg.gate = not mcf_.p_cfg.ate_no_se_only and bool(mcf_.var_cfg.z_name)
    if not mcf_.p_cfg.gate:
        mcf_.p_cfg.bgate = mcf_.p_cfg.cbgate = mcf_.p_cfg.gatet = False

    for key in variable_keys[2:]:
        if key in new_keywords:
            mcf_ = change_method_for_prediction_and_analysis(mcf_, key, new_keywords[key], iv=iv)
    if mcf_.p_cfg.bt_yes and any(key in new_keywords for key in variable_keys[2:4]):
        mcf_.var_cfg.x_name_balance_test = list(dict.fromkeys(
            mcf_.var_cfg.x_name_balance_test_ord + mcf_.var_cfg.x_name_balance_test_unord))
        if not mcf_.var_cfg.x_name_balance_test and not mcf_.var_cfg.z_name:
            mcf_.p_cfg.bt_yes = False

    if (analysis and mcf_.p_cfg.choice_based_sampling
            and ('p_choice_based_sampling' in new_keywords or
                 'p_choice_based_probs' in new_keywords)):
        mcf_initvals.p_cb_normalize(mcf_.p_cfg.choice_based_probs, mcf_.gen_cfg.no_of_treat)
    mcf_.gen_cfg.agg_yes = mcf_.p_cfg.gate
    mcf_initvals.inconsistencies(mcf_)
    donor_layout = prepare_iv_inference(mcf_) if iv and prediction else None

    if mcf_.gen_cfg.with_output:
        (mcf_.gen_cfg.outfiletext, mcf_.gen_cfg.outfilesummary, mcf_.gen_cfg.outpath,
         mcf_.p_cfg.paths) = change_output_locations(mcf_.gen_cfg.outfiletext,
                                                     mcf_.gen_cfg.outfilesummary,
                                                     mcf_.gen_cfg.outpath,
                                                     # mcf_.p_cfg.paths,
                                                     qiate=mcf_.p_cfg.qiate,
                                                     cbgate=mcf_.p_cfg.cbgate,
                                                     bgate=mcf_.p_cfg.bgate,
                                                     )
        print_dic(new_keywords, 'new_keywords', mcf_.gen_cfg, summary=True)

    for name in configs:
        setattr(fitted, name, getattr(mcf_, name))

    # A later sensitivity fit must apply explicit role changes to its raw training specification.
    changed = {key[4:] for key in variable_keys if key in new_keywords
               and variable_names_needed(mcf_, key) and key != 'var_x_name_ba'}
    if changed:
        fitted._changed_variable_roles = getattr(fitted, '_changed_variable_roles', set()) | changed
    return donor_layout


def prepare_iv_inference(mcf_: 'ModifiedCausalForest') -> DonorLayout | None:
    """Check fitted inference inputs and align donors before committing prediction settings."""
    check_iv_ba_residuals(mcf_)
    p_cfg = mcf_.p_cfg
    if p_cfg.ate_no_se_only or p_cfg.cluster_std or 'global' not in p_cfg.iv_aggregation_method:
        return None

    return iv_donor_layout(mcf_.iv_mcf['firststage'], mcf_.iv_mcf['reducedform'],
                           additional=mcf_.gen_cfg.ate_eff)


def check_iv_ba_residuals(mcf_: 'ModifiedCausalForest') -> None:
    """Check each stage and estimation round that will actually use residual standard errors."""
    if not mcf_initvals.analytic_residual_requested(mcf_):
        return
    p_cfg = mcf_.p_cfg
    ate = (p_cfg.se_boot_ate or 0) < 2
    iate = p_cfg.iate and p_cfg.iate_se and (p_cfg.se_boot_iate or 0) < 2
    gate = ('local' in p_cfg.iv_aggregation_method and (p_cfg.gate or p_cfg.bgate or p_cfg.cbgate)
            and (p_cfg.se_boot_gate or 0) < 2)
    for stage_name in ('firststage', 'reducedform'):
        # Local group effects use the reduced-form outcomes. Individual SEs use the regular round.
        stage_gate = gate and stage_name == 'reducedform'
        required = (ate or iate or stage_gate,
                    (ate and mcf_.gen_cfg.ate_eff) or (stage_gate and mcf_.gen_cfg.gate_eff))
        stage = mcf_.iv_mcf[stage_name]
        for fold, forests in enumerate(stage.forest, start=1):
            for idx, round_name in enumerate(stage.cf_cfg.est_rounds):
                if not required[idx]:
                    continue
                forest = forests[idx]
                residuals = forest.get('ba_residuals')
                if getattr(residuals, 'shape', None) != forest['y_train_df'].shape:
                    raise ValueError(f'IV {stage_name}, fold {fold}, {round_name} round lacks '
                                     'residuals matching its estimation outcomes. Retrain with '
                                     "p_ba_se_method='residual' and analytic standard errors.")


def variable_names_needed(mcf_: 'ModifiedCausalForest', key: str) -> bool:
    """Whether a variable-name update is used by the effective prediction settings."""
    match key:
        case 'var_x_name_ba':
            return bool(mcf_.p_ba_cfg.yes and mcf_.p_ba_cfg.use_x)
        case 'var_x_name_balance_test_ord' | 'var_x_name_balance_test_unord':
            return bool(mcf_.p_cfg.bt_yes and not mcf_.p_cfg.ate_no_se_only)
        case 'var_x_name_balance_bgate':
            return bool(mcf_.p_cfg.bgate and mcf_.p_cfg.gate and not mcf_.p_cfg.ate_no_se_only)
        case 'var_z_name_ord' | 'var_z_name_unord':
            return not mcf_.p_cfg.ate_no_se_only
        case _:
            return True


def change_output_locations(outfile: Path,
                            outfilesummary: Path,
                            outpath: Path, *,
                            qiate: bool = False,
                            cbgate: bool = False,
                            bgate: bool = False,
                            ) -> tuple[Path, Path, Path, dict[str, Path]]:
    """Change the output location to avoid overwriting old results."""
    outpath_n = define_outpath(outpath, new_outpath=True)
    outfilesummary_n = outpath_n / outfilesummary.name
    outfile_n = outpath_n / outfile.name

    paths_n = mcf_initvals.get_directories_for_output(outpath_n,
                                                      True,
                                                      qiate=qiate,
                                                      cbgate=cbgate,
                                                      bgate=bgate,
                                                      )
    return outfile_n, outfilesummary_n, outpath_n, paths_n


def prediction_keyword_default(mcf_: 'ModifiedCausalForest', key: str) -> Any:
    """Resolve the requested constructor default against the active prediction settings."""
    if key == 'gen_output_type':
        return 2
    if key == 'cs_type':
        return 0 if mcf_.gen_cfg.d_type == 'continuous' else 1
    if key.startswith('p_ba_') or key == 'p_ba':
        name = 'yes' if key == 'p_ba' else key[5:]
        return getattr(PBiasAdjustmentCfg.from_args(), name, None)
    if key.startswith('post_'):
        return getattr(PostCfg.from_args(mcf_.p_cfg), key[5:], None)
    if key == 'p_choice_based_probs':
        return None
    if key.startswith('p_'):
        # A default lookup must not create output directories or refit any models.
        gen = copy(mcf_.gen_cfg)
        gen.with_output = False
        p = mcf_.p_cfg
        defaults = PCfg.from_args(gen, cluster_std=p.cluster_std,
                                  ate_no_se_only=p.ate_no_se_only if key != 'p_ate_no_se_only'
                                  else None,
                                  gatet=p.gatet if key == 'p_atet' else None,
                                  qiate_se=p.qiate_se if key == 'p_iate_se' else None,
                                  qiate_bias_adjust=p.qiate_bias_adjust if key == 'p_iate_se'
                                  else None)
        name = 'gate_no_evalu_points' if key == 'p_gates_no_evalu_points' else key[2:]
        return getattr(defaults, name, None)
    if key in ('var_z_name_ord', 'var_z_name_unord',
               'var_x_name_balance_test_ord', 'var_x_name_balance_test_unord'):
        return []
    return None


def change_method_for_prediction_and_analysis(mcf_: 'ModifiedCausalForest',
                                              key: Any,
                                              value: Any,
                                              iv: bool,
                                              ) -> 'ModifiedCausalForest':
    """Change configuration files for prediction and analysis."""
    check_if_string(key)
    if not variable_names_needed(mcf_, key):
        return mcf_
    if value is None:
        if key == 'no_treatment_versions':
            return mcf_
        value = prediction_keyword_default(mcf_, key)
        # These settings can be disabled after training. A reset may also keep the fitted value.
        if key == 'cs_type' and value:
            if mcf_.cs_cfg.type_ == value:
                return mcf_
            raise ValueError(f'{key}=None selects {value}, which is unavailable for this fit. '
                             'Retrain with the default common-support method.')
        if key in ('p_ba_use_prop_score', 'p_ba_use_prog_score', 'p_bt_yes') and value:
            cfg = mcf_.p_cfg if key == 'p_bt_yes' else mcf_.p_ba_cfg
            name = 'bt_yes' if key == 'p_bt_yes' else key[5:]
            if getattr(cfg, name):
                return mcf_
            raise ValueError(f'{key}=None selects True, but this setting is disabled. '
                             'Use a model trained with the setting enabled.')
    x_ord_names = mcf_.var_cfg.x_name_ord
    x_unord_names = mcf_.var_cfg.x_name_unord

    match key:
        # predict(), predict_iv()
        # Variable names (they must already be used in training)
        case 'var_x_name_balance_test_ord':
            mcf_.var_cfg.x_name_balance_test_ord = check_valid_names(key, value,
                                                                     valid_names_ord=x_ord_names,
                                                                     )
        case 'var_x_name_balance_test_unord':
            mcf_.var_cfg.x_name_balance_test_unord = check_valid_names(
                key, value,
                valid_names_ord=None,
                valid_names_unord=x_unord_names,
                )
        case 'var_x_name_balance_bgate':
            if value is None:
                # The stored grouping names already use their trained, internal encodings.
                names = mcf_.var_cfg.z_name
                mcf_.p_cfg.bgate = len(names) > 1
                mcf_.var_cfg.x_name_balance_bgate = names.copy() if mcf_.p_cfg.bgate else []
                return mcf_
            mcf_.var_cfg.x_name_balance_bgate = check_valid_names(
                key, value,
                valid_names_ord=x_ord_names,
                valid_names_unord=x_unord_names,
                )
        case 'var_x_name_ba':
            ba_ord = x_ord_names + mcf_.var_cfg.x_name_always_in_ord
            ba_unord = x_unord_names + mcf_.var_cfg.x_name_always_in_unord
            if value is None or isinstance(value, str) and value.strip().casefold() == 'all':
                names = list(mcf_.var_x_type)
            else:
                names = check_valid_names(key, value,
                                           valid_names_ord=ba_ord,
                                           valid_names_unord=ba_unord,
                                           )
                names = [name for name in names if name in mcf_.var_x_type]
            trained_names = (set(mcf_.var_x_type)
                             if getattr(mcf_.var_cfg, 'x_name_ba_all', False)
                             else set(mcf_.var_cfg.x_name_ba or []) & set(mcf_.var_x_type))
            if set(names) != trained_names:
                raise ValueError('var_x_name_ba is fixed during training. '
                                 'Retrain to use a different set of bias-adjustment covariates.'
                                 )
        case 'var_z_name_ord':
            mcf_.var_cfg.z_name_ord = check_valid_names(
                key, value,
                valid_names_ord=x_ord_names,
                valid_names_unord=None,
                )
        case 'var_z_name_unord':
            mcf_.var_cfg.z_name_unord = check_valid_names(
                key, value,
                valid_names_ord=None,
                valid_names_unord=x_unord_names,
                )
        # Limited flexibility for bias adjustment scores and variable may be
        # needed (and additionally checked) otherwise.
        case 'cs_type':
            mcf_.cs_cfg.type_ = int_allow_only_specific_values(key, value, (0,))
        case 'p_ba':
            mcf_.p_ba_cfg.yes = change_bool_one_way(key, value, False)
        case 'p_ba_pos_weights_only':
            mcf_.p_ba_cfg.pos_weights_only = change_bool_both_ways(key, value)
        case 'p_ba_use_x':
            mcf_.p_ba_cfg.use_x = change_bool_both_ways(key, value)
        case 'p_ba_use_prop_score':
            mcf_.p_ba_cfg.use_prop_score = change_bool_one_way(key, value, False)
        case 'p_ba_use_prog_score':
            mcf_.p_ba_cfg.use_prog_score = change_bool_one_way(key, value, False)
        case 'p_ba_ridge':
            mcf_.p_ba_cfg.ridge = change_bool_both_ways(key, value)
        case 'p_ba_se_method':
            mcf_.p_ba_cfg.se_method = mcf_.p_ba_cfg.normalise_se_method(value)

        # Parameters to predict (and their standard errors)
        case 'p_ate_no_se_only':
            mcf_.p_cfg.ate_no_se_only = change_bool_both_ways(key, value)
        case 'p_atet':
            mcf_.p_cfg.atet = change_bool_both_ways(key, value)
        case 'p_gatet':
            mcf_.p_cfg.gatet = change_bool_both_ways(key, value)
        case 'p_bgate':
            mcf_.p_cfg.bgate = change_bool_both_ways(key, value)
        case 'p_cbgate':
            mcf_.p_cfg.cbgate = change_bool_both_ways(key, value)
        case 'p_iate':
            mcf_.p_cfg.iate = change_bool_both_ways(key, value)
        case 'p_iate_se':
            mcf_.p_cfg.iate_se = change_bool_both_ways(key, value)
        case 'p_iate_m_ate':
            mcf_.p_cfg.iate_m_ate = change_bool_both_ways(key, value)

        case 'p_bgate_sample_share':
            mcf_.p_cfg.bgate_sample_share = None if value is None else value_pos_max(key, value, 1)
        case 'p_gates_minus_previous':
            mcf_.p_cfg.gates_minus_previous = change_bool_both_ways(key, value)
        case 'p_gates_smooth_bandwidth':
            mcf_.p_cfg.gates_smooth_bandwidth = value_pos_max(key, value,
                                                              maxv=float('inf'))
        case 'p_gates_smooth':
            mcf_.p_cfg.gates_smooth = change_bool_both_ways(key, value)
        case 'p_gates_smooth_no_evalu_points':
            mcf_.p_cfg.gates_smooth_no_evalu_points = value_integer(key, value, minv=2, maxv=100000)
        case 'p_gates_no_evalu_points':
            mcf_.p_cfg.gate_no_evalu_points = value_integer(key, value, minv=2, maxv=100000)

        case 'p_qiate':
            mcf_.p_cfg.qiate = change_bool_one_way(key, value, False)
        case 'p_qiate_se':
            mcf_.p_cfg.qiate_se = change_bool_one_way(key, value, False)
        case 'p_qiate_m_mqiate':
            mcf_.p_cfg.qiate_m_mqiate = change_bool_both_ways(key, value)
        case 'p_qiate_m_opp':
            mcf_.p_cfg.qiate_m_opp = change_bool_both_ways(key, value)
        case 'p_qiate_no_of_quantiles':
            mcf_.p_cfg.qiate_no_of_quantiles = value_integer(key, value, minv=10, maxv=float('inf'))
            qn = mcf_.p_cfg.qiate_no_of_quantiles
            mcf_.p_cfg.qiate_quantiles = np.arange(qn) / qn + 0.5 / qn
        case 'p_qiate_smooth':
            mcf_.p_cfg.qiate_smooth = change_bool_both_ways(key, value)
        case 'p_qiate_smooth_bandwidth':
            mcf_.p_cfg.qiate_smooth_bandwidth = value_pos_max(key, value, maxv=float('inf'))
        case 'p_qiate_bias_adjust':
            mcf_.p_cfg.qiate_bias_adjust = change_bool_both_ways(key, value)

        case 'p_bt_yes':
            mcf_.p_cfg.bt_yes = change_bool_one_way(key, value, False)

        case 'p_choice_based_sampling':
            mcf_.p_cfg.choice_based_sampling = change_bool_both_ways(key, value)
        case 'p_choice_based_probs':
            mcf_.p_cfg.choice_based_probs = (None if value is None else
                                             check_cb_probs(key, value, mcf_.gen_cfg.no_of_treat))
        case 'p_cond_var':
            mcf_.p_cfg.cond_var = change_bool_both_ways(key, value)
        case 'p_knn':
            mcf_.p_cfg.knn = change_bool_both_ways(key, value)
        case 'p_knn_const':
            mcf_.p_cfg.knn_const = value_pos_max(key, value, maxv=float('inf'))
        case 'p_knn_min_k':
            mcf_.p_cfg.knn_min_k = value_integer(key, value, minv=1, maxv=float('inf'))
        case 'p_nw_bandw':
            mcf_.p_cfg.nw_bandw = value_pos_max(key, value, maxv=float('inf'))
        case 'p_nw_kern':
            mcf_.p_cfg.nw_kern = int_valid_values(key, value, (1, 2,))
        case 'p_ci_level':
            mcf_.p_cfg.ci_level = value_pos_max(key, value, maxv=0.9999999999)

        case 'p_iv_aggregation_method':
            if iv:
                mcf_.p_cfg.iv_aggregation_method = mcf_initvals.iv_agg_method_fct(value)
            else:
                raise ValueError(f'{key} requires IV estimation.')

        case 'p_se_boot_ate':
            mcf_.p_cfg.se_boot_ate = check_bootstrap_se(key, value)
        case 'p_se_boot_gate':
            mcf_.p_cfg.se_boot_gate = check_bootstrap_se(key, value)
        case 'p_se_boot_iate':
            mcf_.p_cfg.se_boot_iate = check_bootstrap_se(key, value)
        case 'p_se_boot_qiate':
            mcf_.p_cfg.se_boot_qiate = check_bootstrap_se(key, value)

        case 'gen_output_type':
            mcf_.gen_cfg.output_type = int_valid_values(key, value, (0, 1, 2,))
            match mcf_.gen_cfg.output_type:
                case 0:
                    mcf_.gen_cfg.print_to_file = False
                    mcf_.gen_cfg.print_to_terminal = True
                case 1:
                    mcf_.gen_cfg.print_to_file = True
                    mcf_.gen_cfg.print_to_terminal = False
                case _:
                    mcf_.gen_cfg.print_to_file = True
                    mcf_.gen_cfg.print_to_terminal = True
            if not mcf_.gen_cfg.with_output:
                mcf_.gen_cfg.print_to_file = False
                mcf_.gen_cfg.print_to_terminal = False

        # analyse()
        case 'post_bin_corr_threshold':
            mcf_.post_cfg.bin_corr_threshold = value_pos_max(key, value, maxv=1)
        case 'post_bin_corr_yes':
            mcf_.post_cfg.bin_corr_yes = change_bool_both_ways(key, value)
        case 'post_est_stats':
            mcf_.post_cfg.est_stats = change_bool_both_ways(key, value)

        case 'post_kmeans_yes':
            mcf_.post_cfg.kmeans_yes = change_bool_both_ways(key, value)
        case 'post_kmeans_no_of_groups':
            mcf_.post_cfg.kmeans_no_of_groups = mcf_initvals.kmeans_groups_fct(value)
        case 'post_kmeans_max_tries':
            mcf_.post_cfg.kmeans_max_tries = value_integer(key, value, minv=1, maxv=10000)
        case 'post_kmeans_min_size_share':
            mcf_.post_cfg.kmeans_min_size_share = value_pos_max(key, value, maxv=33)
        case 'post_kmeans_replications':
            mcf_.post_cfg.kmeans_replications = value_integer(key, value, minv=1, maxv=1000)
        case 'post_kmeans_single':
            mcf_.post_cfg.kmeans_single = change_bool_both_ways(key, value)

        case 'post_random_forest_vi':
            mcf_.post_cfg.random_forest_vi = change_bool_both_ways(key, value)
        case 'post_shap':
            mcf_.post_cfg.shap = False if value is None else change_bool_both_ways(key, value)
        case 'post_shap_effect':
            mcf_.post_cfg.shap_effect = mcf_.post_cfg.normalise_shap_effect(value)
        case 'shap_groups':
            mcf_.post_cfg.shap_groups = mcf_.post_cfg.normalise_shap_groups(value)
        case 'shap_max_obs':
            mcf_.post_cfg.shap_max_obs = mcf_.post_cfg.normalise_shap_count(key, value, 200)
        case 'shap_background_size':
            mcf_.post_cfg.shap_background_size = mcf_.post_cfg.normalise_shap_count(key, value, 16)
        case 'shap_permutations':
            mcf_.post_cfg.shap_permutations = mcf_.post_cfg.normalise_shap_count(key, value, 16)
        case 'post_relative_to_first_group_only':
            mcf_.post_cfg.relative_to_first_group_only = change_bool_both_ways(key, value)
        case 'post_plots':
            mcf_.post_cfg.plots = change_bool_both_ways(key, value)
        case 'post_tree':
            mcf_.post_cfg.tree = change_bool_both_ways(key, value)

        case 'no_treatment_versions':
            if len(mcf_.var_cfg.d_name) == 2:
                mcf_.var_cfg.d_name = mcf_.var_cfg.d_name[:-1]
                mcf_.gen_tv_cfg.d_dict = {}
            mcf_.gen_tv_cfg.yes = False
            mcf_.var_cfg.x_name_tv = []

        case _:
            not_a_valid_key(key)

    return mcf_


def check_if_bool(key: str, value: Any):
    """Check if value is a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f'{key} must be Boolean.')


def check_if_int(key: str, value: Any):
    """Check if value is integer."""
    if not isinstance(value, int):
        raise TypeError(f'{key} must be an integer.')


def check_if_number(key: str, value: Any):
    """Check if value is a number."""
    if not isinstance(value, Real):
        raise TypeError(f'{key} must be a number.')


def check_if_string(key: Any):
    """Check if input is a string."""
    if not isinstance(key, str):
        raise TypeError('Key of dictionary used to change parameters for '
                        'prediction analysis must be specified as string.'
                        )


def check_if_dictionary(new_keywords: Any) -> None:
    """Check if user input is a dictionary."""
    if not isinstance(new_keywords, dict):
        raise TypeError('Keyword "new_keywords" must be passed as dictionary.')


def check_if_good_instance(used_for_training: bool,
                           used_for_prediction: bool,
                           prediction: bool,
                           analysis: bool,
                           ) -> None:
    """Check use of MCF instance in prediction & analysis before."""
    if prediction:
        if not used_for_training:
            raise ValueError('ModifiedCausalForest instance has not yet used for training. '
                             'Train forest before using it for prediction. '
                             )
        if used_for_prediction:
            raise ValueError('ModifiedCausalForest instance has already been used for prediction. '
                             'Use instance used in training but not yet in '
                             'prediction (deepcopy trained instance if same '
                             'forest is used in several predictions. '
                             )
    if analysis:
        if not used_for_prediction:
            raise ValueError('ModifiedCausalForest instance must be used for '
                             'prediction before the "analyse" method can be used. '
                             )


def not_a_valid_key(key: Any) -> None:
    """Raise exception when key is not among valid keys."""
    raise ValueError(f'{key} cannot be changed in the predict method (or is not a valid keyword). ')


def check_valid_names(
        key: str,
        names: Any,
        valid_names_ord: list[str] | tuple[str,...] | None = None,
        valid_names_unord: list[str] | tuple[str,...] | None = None,
        ) -> list[str]:
    """Check if value is list or tuple."""
    # List or tuple?
    if not isinstance(names, (list, tuple,)):
        raise ValueError(f'{key} must be specified as list or tuple.')
    # Strings inside?
    if any(not isinstance(name, str) for name in names):
        raise TypeError('All variable names must be specified as strings.')

    if valid_names_ord is None:
        valid_names_ord = []
    if valid_names_unord is None:
        valid_names_unord = []

    # Names already used in training?
    names = [name.casefold() for name in names]
    names_ord = [name for name in names if name in valid_names_ord]
    names_unord_prime = [name + '_prime' for name in names if name + '_prime' in valid_names_unord]
    names_unord_org = [name for name in names if name + '_prime' in valid_names_unord]
    names_new = [*names_ord, *names_unord_prime,]
    names_selected_org = [*names_ord, *names_unord_org,]
    invalid_names = [name for name in names if name not in names_selected_org]
    if invalid_names:
        valid_names = [*valid_names_ord, *valid_names_unord]
        raise ValueError(f'Names specified for {key} must be among '
                         f'{" ".join(valid_names)}. This is not true for '
                         f'{" ".join(invalid_names)}.'
                         )
    return names_new

def int_allow_only_specific_values(key: str, value: Any, allowed_values: int
                                   ) -> int:
    """Change value of an integer to allowed value."""
    check_if_int(key, value)
    if value not in allowed_values:
        raise ValueError('{key} can only be changed to one of the following'
                         'values {" ".join(target_ok)}'
                         )
    return value


def change_bool_one_way(key: str, value: Any, target_ok: bool) -> bool:
    """Change value of a boolen in only one direction."""
    check_if_bool(key, value)
    if value != target_ok:
        raise ValueError(f'{key} can only be changed to {target_ok}')

    return value

def change_bool_both_ways(key: str, value: Any) -> bool:
    """Change value of a boolen in only one direction."""
    check_if_bool(key, value)

    return value


def value_pos_max(key: str, value: Any, maxv=1) -> Real:
    """Check if we have a value between 0 and maxv."""
    check_if_number(key, value)
    if not 0 < value <= maxv:
        raise ValueError(f'Value of {key} must be positive and not larger than {maxv}.')
    return value


def value_integer(key: str,
                  value: Any,
                  minv: Real = 1,
                  maxv: Real = 100000
                  ) -> int:
    """Check if integer is in a certain range."""
    check_if_number(key, value)
    value = round(value)
    if not minv <= value <= maxv:
        raise ValueError(f'Value of {key} must be between {minv} and {maxv}. '
                         f'Specified value is {value}'
                         )
    return value


def check_cb_probs(key: str, probs: Any, no_of_treat: int) -> list[np.floating]:
    """Check probabilities for choice based sampling."""
    if not isinstance(probs, (list, tuple,)):
        raise TypeError(f'{key} must be specified as list or tuple.')
    if any(not isinstance(prob, (Real, np.floating)) for prob in probs):
        raise TypeError('All variable names must be specified as numbers.')
    if len(probs) != no_of_treat:
        raise TypeError(f'{key}: Number of probabilites is not equal to '
                         'number of treatments.'
                         )
    return mcf_initvals.p_cb_normalize(probs, no_of_treat)


def int_valid_values(key: str, value: Any, valid_vals: list[int] | tuple[int, ...]) -> int:
    """Round a numeric input and check that the resulting integer is allowed."""
    if not isinstance(value, Real):
        raise TypeError(f'{key} must be specified as a number.')

    value_int = int(round(value))
    if value_int not in valid_vals:
        allowed = ', '.join(str(val) for val in valid_vals)
        raise TypeError(f'{key} must round to one of: {allowed}.')

    return value_int


def check_bootstrap_se(key: str, value: Any):
    """Set bootstrap values."""
    if not isinstance(value, (bool, Real)):
        raise TypeError(f'{key} must be boolean or a positive number.')

    if value is False:
        return value

    if value is True:
        return 99

    if value > 5:
        return round(value)

    raise ValueError(f'{key} must be larger than 5 (or False.')
