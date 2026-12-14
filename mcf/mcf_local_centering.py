"""Created on Thu Mai 11 11:05:15 2023.

Contains the functions needed for local centering.
@author: MLechner
-*- coding: utf-8 -*-
"""
from copy import copy, deepcopy
from numbers import Real
from typing import Any, Literal, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from mcf import mcf_data
from mcf import mcf_estimation_generic as mcf_gf
from mcf.mcf_general import (compact_origin, get_key_values_in_list, observed_median, offset_column,
                             to_numpy_big_data)
from mcf.mcf_general_sys import print_mememory_statistics
from mcf.mcf_print_stats import print_mcf, print_descriptive_df
from mcf.mcf_training_shap import TrainingShap, class_events, training_shap_enabled
from mcf.mcf_variable_importance import print_variable_importance

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, VarCfg
    from mcf.mcf_init_train import LcCfg


def _center_target(y: NDArray[Any]) -> tuple[NDArray[Any], int | float]:
    """Remove a common level using the observations supplied to this regression."""
    origin = observed_median(y)
    return (offset_column(y, origin) if origin else y), origin


def _fit_centering_model(x: NDArray[Any], y: NDArray[Any], estimator: str, params: dict[str, Any]
                         ) -> tuple[Any, int | float]:
    """Fit the local mean in coordinates determined by this fold's training outcomes."""
    target, origin = _center_target(y)
    model = mcf_gf.regress_instance(estimator, params)
    if model is None:
        model = float(np.mean(target))
    else:
        model.fit(x, target)
    return model, origin


def _predict_centering_model(model: Any, x: NDArray[Any], origin: int | float
                             ) -> NDArray[np.floating] | float:
    """Restore outcome levels before combining predictions from different folds."""
    if isinstance(model, Real):
        return float(model) + origin
    values = model.predict(x)
    return np.asarray(values, dtype=np.float64) + origin if origin else values


def _explain_centering_fit(shap: TrainingShap, fits: list[tuple[Any, ...]],
                           test: NDArray[Any], train: NDArray[Any], *,
                           positions: NDArray[np.intp] | None = None, fold: int = 1,
                           ) -> None:
    """Explain the fitted outcome regressions in their fold-specific coordinates."""
    def predict(x: NDArray[Any]) -> NDArray[np.float64]:
        fitted = np.empty((len(x), len(fits)), dtype=np.float64)
        for outcome, fit in enumerate(fits):
            fitted[:, outcome] = _predict_centering_model(fit[0], x, 0)
        return fitted

    offsets = np.array([fit[2] if len(fit) == 3 else 0 for fit in fits], dtype=np.float64)
    if all(isinstance(fit[0], Real) for fit in fits):
        constants = np.array([fit[0] for fit in fits]) + offsets
        shap.explain(None, test, train, positions=positions, fold=fold, offsets=constants)
    else:
        shap.explain(predict, test, train, positions=positions, fold=fold, offsets=offsets)


def local_centering(mcf_: 'ModifiedCausalForest',
                    tree_df: pd.DataFrame, *,
                    fill_y_df: pd.DataFrame | None = None,
                    train: bool = True,
                    seed: int = 9324561,
                    title: str = '',
                    prepare_additional: bool = True,
                    prediction_round: Literal['regular', 'additional'] = 'regular',
                    ) -> tuple[pd.DataFrame | None, pd.DataFrame | None,
                               pd.DataFrame | None, str | None]:
    """Center outcomes using the construction sample of each estimation round.

    Cross-fitting prepares a second ensemble when the construction and filling samples will
    be reversed. Auxiliary columns retain that round's residuals until forest construction.
    With an independent nuisance holdout, both rounds use the same held-out fit. Prediction
    uses the requested ensemble, with the regular ensemble as the legacy/holdout fallback.
    """
    lc_cfg, gen_cfg, var_cfg = mcf_.lc_cfg, mcf_.gen_cfg, mcf_.var_cfg
    var_x_type, data_train_dict = mcf_.var_x_type, mcf_.data_train_dict
    cf_cfg, int_cfg = mcf_.cf_cfg, mcf_.int_cfg
    if prediction_round not in ('regular', 'additional'):
        raise ValueError('Invalid local-centering prediction round.')
    mcf_additional = None
    if train:
        lc_cfg.forests_additional = None
        lc_cfg.additional_names = {}
        if prepare_additional and gen_cfg.any_eff and fill_y_df is not None and lc_cfg.cs_cv:
            if len(fill_y_df) < 2 or lc_cfg.cs_cv_k < 2:
                raise ValueError('Reversed centering requires at least two observations and folds.')
            # Copy only the configuration that local_centering modifies, before renaming outcomes.
            mcf_additional = copy(mcf_)
            mcf_additional.lc_cfg = copy(lc_cfg)
            mcf_additional.var_cfg = deepcopy(var_cfg)
            mcf_additional.lc_cfg.cs_cv_k = min(lc_cfg.cs_cv_k, len(fill_y_df))
    if gen_cfg.with_output:
        print_lc_header(gen_cfg, lc_cfg, title=title)

    x_lc_np = None

    y_0_dtype = np.float64 if len(tree_df) < int_cfg.obs_bigdata else np.float32

    x_name, x_type = get_key_values_in_list(var_x_type)
    # Get correct dataframes depending on task and cross-validation
    if train:
        if lc_cfg.cs_cv:   # Crossvalidate ... only tree data is used
            tree_mcf_df, fill_y_mcf_df = tree_df.copy(), fill_y_df
        else:  # Use lc.cs_share of data for lc (and cs) estim. only
            # Take the same share of obs. from both input samples
            if fill_y_df is None:
                fill_y_lc_df = fill_y_mcf_df = None
                tree_mcf_df, tree_lc_df = train_test_split(tree_df, test_size=lc_cfg.cs_share,
                                                           random_state=seed
                                                           )
            else:
                tree_mcf_df, tree_lc_df = train_test_split(tree_df, test_size=lc_cfg.cs_share,
                                                           random_state=seed
                                                           )
                fill_y_mcf_df, fill_y_lc_df = train_test_split(fill_y_df, test_size=lc_cfg.cs_share,
                                                               random_state=seed
                                                               )
            if fill_y_lc_df is None:
                data_lc_df = tree_lc_df.reset_index(drop=True)
            else:
                data_lc_df = pd.concat((tree_lc_df.reset_index(drop=True),
                                        fill_y_lc_df.reset_index(drop=True)),
                                       axis=0,
                                       )
            x_lc_df, _ = mcf_data.get_x_data(data_lc_df, x_name)

        if fill_y_df is not None:
            x_fy_df, _ = mcf_data.get_x_data(fill_y_mcf_df, x_name)
    else:
        tree_mcf_df, fill_y_mcf_df = tree_df, None

    x_tree_df, obs_mcf = mcf_data.get_x_data(tree_mcf_df, x_name)

    # Create dummies for categorical variables
    names_unordered = [x_name[j] for j, val in enumerate(x_type) if val > 0]
    # Get covariates (as dummies if categorical)
    if names_unordered:  # List is not empty; predict and train
        x_tree_df, dummy_names = mcf_data.dummies_for_unord(x_tree_df, names_unordered,
                                                            data_train_dict=data_train_dict
                                                            )
    else:
        dummy_names = None

    x_tree_np = to_numpy_big_data(x_tree_df, int_cfg.obs_bigdata)
    if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
        print_mememory_statistics(gen_cfg, 'Local centering: Start')
    lc_r2_txt = None
    if train:
        max_workers = 1 if int_cfg.replication else gen_cfg.mp_parallel
        if names_unordered:
            if fill_y_df is not None:
                x_fy_df, _ = mcf_data.dummies_for_unord(x_fy_df, names_unordered,
                                                        data_train_dict=data_train_dict
                                                        )
            if not lc_cfg.cs_cv:
                x_lc_df, _ = mcf_data.dummies_for_unord(x_lc_df, names_unordered,
                                                        data_train_dict=data_train_dict
                                                        )
        if not lc_cfg.cs_cv:
            x_lc_np = to_numpy_big_data(x_lc_df, int_cfg.obs_bigdata)
        if fill_y_df is not None:
            x_fy_np = to_numpy_big_data(x_fy_df, int_cfg.obs_bigdata)

        y_tree_np = to_numpy_big_data(tree_mcf_df[var_cfg.y_name], int_cfg.obs_bigdata,
                                      preserve_outcome_levels=True)
        if y_0_dtype == np.float32 and any(compact_origin(column) for column in y_tree_np.T):
            y_0_dtype = np.float64

        # For reversed holdout estimation, selection must also exclude both forest samples.
        x_select_np, y_select_np = x_tree_np, y_tree_np[:, 0].ravel()
        if prepare_additional and gen_cfg.any_eff and fill_y_df is not None and not lc_cfg.cs_cv:
            x_select_np = x_lc_np
            y_select_np = to_numpy_big_data(data_lc_df[var_cfg.y_name[0]],
                                             int_cfg.obs_bigdata, preserve_outcome_levels=True,
                                             ).ravel()
        y_select_np, _ = _center_target(y_select_np)
        # Find best estimator for first outcome.
        estimator, params, txt_sel, _, transform_x, txt_mse = mcf_gf.best_regression(
            x_select_np, y_select_np, estimator=lc_cfg.estimator,
            boot=cf_cfg.boot, seed=seed, max_workers=max_workers, test_share=lc_cfg.cs_share,
            cross_validation_k=lc_cfg.cs_cv_k if lc_cfg.cs_cv else 0,
            obs_bigdata=int_cfg.obs_bigdata
            )
        if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
            print_mememory_statistics(gen_cfg, 'Local centering training: After best_regression')
        forests_all = []
        y_x_tree = np.zeros((len(x_tree_np), len(var_cfg.y_name)), dtype=y_0_dtype)
        if fill_y_df is not None:
            y_x_fy = np.zeros((len(x_fy_np), len(var_cfg.y_name)), dtype=y_0_dtype)
        shap = None
        if training_shap_enabled(mcf_):
            ids = tree_mcf_df[var_cfg.id_name[0]].to_numpy(copy=False)
            shap = TrainingShap.from_estimator(mcf_, x_tree_df.columns.tolist(), dummy_names, ids)
        if lc_cfg.cs_cv:
            index = np.arange(obs_mcf)       # indices
            rng = np.random.default_rng(seed=seed)
            rng.shuffle(index)
            index_folds = np.array_split(index, lc_cfg.cs_cv_k)
            for fold_pred in range(lc_cfg.cs_cv_k):
                fold_train = [x for idx, x in enumerate(index_folds) if idx != fold_pred]
                index_train = np.hstack(fold_train)
                index_pred = index_folds[fold_pred]
                if transform_x:
                    scaler, x_train, x_pred = mcf_gf.scale(x_tree_np[index_train],
                                                           x_tree_np[index_pred]
                                                           )
                    x_fy_np_ = None if fill_y_df is None else scaler.transform(x_fy_np)
                else:
                    x_train = x_tree_np[index_train]
                    x_pred = x_tree_np[index_pred]
                    x_fy_np_ = None if fill_y_df is None else x_fy_np.copy()
                    scaler = None
                forests_y = []
                for idx, _ in enumerate(var_cfg.y_name):
                    y_obj, origin = _fit_centering_model(
                        x_train, y_tree_np[index_train, idx], estimator, params)
                    y_x_tree[index_pred, idx] = _predict_centering_model(y_obj, x_pred, origin)
                    if fill_y_df is not None:
                        y_x_fy[:, idx] += _predict_centering_model(y_obj, x_fy_np_, origin)
                    # Each fit creates a new model; the fold scaler is not refitted.
                    fit = (y_obj, scaler, origin) if origin else (y_obj, scaler)
                    forests_y.append(fit)
                    if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
                        print_mememory_statistics(gen_cfg,
                                                  'Local centering training: During cross-fitting',
                                                  )
                forests_all.append(forests_y)
                if shap is not None:
                    _explain_centering_fit(shap, forests_y, x_pred, x_train,
                                           positions=index_pred, fold=fold_pred + 1)
            if gen_cfg.with_output:
                for idx, y_name in enumerate(var_cfg.y_name):
                    txt_return = print_lc_info(y_name,
                                               y_as_classifier=False,
                                               gen_cfg=gen_cfg, txt_sel=txt_sel,
                                               y_pred=y_x_tree[:, idx].ravel(),
                                               y_true=y_tree_np[:, idx].ravel(),
                                               )
                    if idx == 0:
                        lc_r2_txt = txt_return
            if fill_y_df is not None:
                y_x_fy /= lc_cfg.cs_cv_k
        else:
            forests_y = []
            if transform_x:
                scaler, x_lc_np_, x_tree_np_ = mcf_gf.scale(x_lc_np, x_test=x_tree_np)
                if fill_y_df is not None:
                    x_fy_np_ = scaler.transform(x_fy_np)
            else:
                x_lc_np_, x_tree_np_ = x_lc_np, x_tree_np
                if fill_y_df is not None:
                    x_fy_np_ = x_fy_np
                scaler = None
            for idx, y_name in enumerate(var_cfg.y_name):
                y_lc_np = to_numpy_big_data(
                    data_lc_df[y_name], int_cfg.obs_bigdata, preserve_outcome_levels=True).ravel()
                y_obj, origin = _fit_centering_model(x_lc_np_, y_lc_np, estimator, params)
                y_x_tree[:, idx] = _predict_centering_model(y_obj, x_tree_np_, origin)
                if fill_y_df is not None:
                    y_x_fy[:, idx] = _predict_centering_model(y_obj, x_fy_np_, origin)
                # Each outcome has its own model; all use the same fitted scaler.
                fit = (y_obj, scaler, origin) if origin else (y_obj, scaler)
                forests_y.append(fit)
                if gen_cfg.with_output:
                    txt_return = print_lc_info(y_name,
                                               y_as_classifier=False,
                                               gen_cfg=gen_cfg, txt_sel=txt_sel,
                                               y_pred=y_x_tree[:, idx].ravel(),
                                               y_true=y_tree_np[:, idx].ravel(),
                                               )
                    if idx == 0:
                        lc_r2_txt = txt_return
            if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
                print_mememory_statistics(gen_cfg, 'Local centering training: During prediction')
            forests_all.append(forests_y)
            if shap is not None:
                _explain_centering_fit(shap, forests_y, x_tree_np_, x_lc_np_)
        if isinstance(var_cfg.y_name, str):
            var_cfg.y_name = [var_cfg.y_name]
        y_cent_name = [name + '_lc' for name in var_cfg.y_name]
        y_x_name = [name + '_Ey_x' for name in var_cfg.y_name]
        var_cfg.y_name_lc, var_cfg.y_name_ey_x = y_cent_name, y_x_name

        # Use predictions to center outcomes
        y_m_yx_tree = y_tree_np - y_x_tree
        # Transfer back to pandas DataFrames
        y_m_yx_tree_df = pd.DataFrame(data=y_m_yx_tree, columns=y_cent_name)
        y_x_tree_df = pd.DataFrame(data=y_x_tree, columns=y_x_name)
        # Reset indices for existing dataframes
        tree_mcf_df = tree_mcf_df.reset_index(drop=True)
        tree_add_y_lc_df = pd.concat((tree_mcf_df, y_m_yx_tree_df, y_x_tree_df), axis=1)
        if fill_y_df is not None:
            y_m_yx_fy = (to_numpy_big_data(fill_y_mcf_df[var_cfg.y_name], int_cfg.obs_bigdata,
                                           preserve_outcome_levels=True)
                         - y_x_fy)
            y_m_yx_fy_df = pd.DataFrame(data=y_m_yx_fy, columns=y_cent_name)
            y_x_fy_df = pd.DataFrame(data=y_x_fy, columns=y_x_name)
            fill_y_mcf_df = fill_y_mcf_df.reset_index(drop=True)
            fill_add_y_lc_df = pd.concat((fill_y_mcf_df, y_m_yx_fy_df, y_x_fy_df), axis=1)
        else:
            fill_add_y_lc_df = None

        if gen_cfg.with_output:
            print_mcf(gen_cfg, txt_mse, summary=False)
            if shap is not None:
                suffix = '_'.join(title.replace('(', '').replace(')', '').lower().split())
                stem = 'local_centering_grouped_shap' + (f'_{suffix}' if suffix else '')
                heading = f'Grouped SHAP for local-centring outcomes {title}'.strip()
                scope = ('The table explains the outcome predictions used for local centring '
                         'on held-out construction rows.')
                if all(isinstance(fit[0], Real) for fit in forests_y):
                    scope += ' Each fold fits a constant mean. All SHAP values are zero.'
                else:
                    scope += ' Permutation R2 uses a separate diagnostic fit.'
                if var_cfg.y_name[0] in var_cfg.d_value_mapping:
                    name = var_cfg.y_name[0]
                    event = class_events(name, [1], var_cfg.d_value_mapping[name])[0]
                    scope += f' The first-stage outcome is the zero-one indicator for {event}.'
                shap.report(mcf_, key='lc_shap', stem=stem, title=heading,
                            targets=var_cfg.y_name, scope=scope)

            if names_unordered:
                names_unordered_print = data_train_dict['prime_old_name_dict']
            else:
                names_unordered_print = None
            for y_idx, objects in enumerate(forests_y):
                obj, scaler = objects[:2]
                if obj is not None and not isinstance(obj, Real):
                    target = tree_mcf_df[[var_cfg.y_name[y_idx]]]
                    if len(objects) == 3:
                        values = offset_column(target.iloc[:, 0].to_numpy(), objects[2])
                        target = pd.DataFrame(values, index=target.index, columns=target.columns)
                    print_variable_importance(
                        deepcopy(obj), x_tree_df, target,
                        x_name=x_name, names_uo=names_unordered, unordered_dummy_names=dummy_names,
                        gen_cfg=gen_cfg, summary=True, name_label_dict=names_unordered_print,
                        obs_bigdata=int_cfg.obs_bigdata, classification=False, scaler=scaler
                        )
            all_y_name = [*var_cfg.y_name, *y_cent_name, *y_x_name]
            if fill_y_df is None:
                print_descriptive_df(gen_cfg, tree_add_y_lc_df, varnames=all_y_name, summary=False)
            else:
                print_descriptive_df(gen_cfg,
                                     pd.concat((tree_add_y_lc_df, fill_add_y_lc_df), axis=0),
                                     varnames=all_y_name, summary=False
                                     )
        lc_cfg.forests = forests_all
        var_cfg = adjust_y_names(var_cfg, gen_cfg, var_cfg.y_name, y_cent_name, summary=True)
        y_x_df = None

        mcf_.lc_cfg = lc_cfg
        mcf_.var_cfg = var_cfg
        if mcf_additional is not None:
            # Start again from raw outcomes: B constructs, A fills the additional forest.
            additional_tree_df, additional_fill_df, _, additional_txt = local_centering(
                mcf_additional, fill_y_df, fill_y_df=tree_df, train=True, seed=seed,
                title=(title + ' additional round').strip(), prepare_additional=False,
                )
            lc_cfg.forests_additional = mcf_additional.lc_cfg.forests
            used_names = set(tree_add_y_lc_df.columns) | set(fill_add_y_lc_df.columns)
            for name in (*y_cent_name, *y_x_name):
                additional_name = name + '_additional'
                while additional_name in used_names:
                    additional_name += '_'
                used_names.add(additional_name)
                lc_cfg.additional_names[name] = additional_name
                # All cross-fit outputs retain input row order and have reset indices.
                tree_add_y_lc_df[additional_name] = additional_fill_df[name].to_numpy(copy=True)
                fill_add_y_lc_df[additional_name] = additional_tree_df[name].to_numpy(copy=True)
            if additional_txt is not None:
                lc_r2_txt = ('Regular round: ' + (lc_r2_txt or '')
                             + '\nAdditional round: ' + additional_txt
                             )
    else:  # Predict Ey|X
        forests = lc_cfg.forests
        if prediction_round == 'additional':
            additional_forests = getattr(lc_cfg, 'forests_additional', None)
            if additional_forests is not None:
                forests = additional_forests
        if not forests:
            raise ValueError('Estimator used for centering was not saved for prediction.')
        # Saved two-element entries contain fits on the original outcome scale.
        if y_0_dtype == np.float32 and any(len(fit) == 3 for fold in forests for fit in fold):
            y_0_dtype = np.float64
        y_x_np = np.zeros((len(x_tree_np), len(var_cfg.y_name)), dtype=y_0_dtype)
        no_of_folds = len(forests)
        for forest in forests:   # Loops over training folds
            for idx, fit in enumerate(forest):  # Loops over outcomes
                model, scaler = fit[:2]
                origin = fit[2] if len(fit) == 3 else 0
                x_tree_np_ = x_tree_np if scaler is None else scaler.transform(x_tree_np)
                y_x_np[:, idx] += _predict_centering_model(model, x_tree_np_, origin)

        y_x_np /= no_of_folds
        tree_add_y_lc_df = fill_add_y_lc_df = None
        y_x_df = pd.DataFrame(data=y_x_np, columns=var_cfg.y_name_ey_x)

    if fill_y_df is None:
        fill_add_y_lc_df = None
    if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
        print_mememory_statistics(gen_cfg, 'Local centering: End')

    return tree_add_y_lc_df, fill_add_y_lc_df, y_x_df, lc_r2_txt


def centering_data_for_round(mcf_: 'ModifiedCausalForest',
                             data_df: pd.DataFrame, *,
                             additional: bool,
                             ) -> pd.DataFrame:
    """Select the round's centered outcomes without changing columns used by the other round."""
    if not additional or not mcf_.lc_cfg.yes:

        return data_df
    names = getattr(mcf_.lc_cfg, 'additional_names', {})

    if not names:

        return data_df
    missing = [name for name in names.values() if name not in data_df.columns]

    if missing:
        raise ValueError(f'Missing additional-round centering columns: {missing}')

    result = data_df.copy(deep=False)
    for target, source in names.items():
        # Whole-column replacement leaves the original frame's shared blocks untouched.
        result[target] = data_df[source].to_numpy(copy=True)

    return result


def print_lc_header(gen_cfg: 'GenCfg', lc_cfg: 'LcCfg', title: str = '') -> None:
    """Print the header."""
    print_mcf(gen_cfg, '=' * 100 + f'\nLocal Centering  {title}', summary=True)
    if gen_cfg.verbose:
        txt = '\nLocal centering is done '
        if lc_cfg.cs_cv:
            txt += 'by cross-validation'
        else:
            txt += 'in an independent random sample'
        print_mcf(gen_cfg, txt, summary=False)


def print_lc_info(y_name: str, *,
                  y_as_classifier: bool,
                  gen_cfg: 'GenCfg',
                  txt_sel: str,
                  y_pred: NDArray[Any],
                  y_true: NDArray[Any],
                  summary=True
                  ) -> str:
    """Compute some basic info on outcome regression in local centering."""
    if y_as_classifier:
        fit = accuracy_score(y_true, y_pred, normalize=True)
        method = 'Accuracy score'
    else:
        fit = r2_score(y_true, y_pred)
        method = 'R2'
    txt = '\n' + 100 * '-' + '\nFit of Ey|x for local centering (Best method: '
    txt += (txt_sel + '). ' + method + f' for {y_name}: {fit:5.2%} \n'
            + '- ' * 50)
    print_mcf(gen_cfg, txt, summary=summary)
    txt_return = txt_sel + ' of Ey|x (' + method + f') for {y_name}: {fit:5.2%}'

    return txt_return


def adjust_y_names(var_cfg: 'VarCfg',
                   gen_cfg: 'GenCfg',
                   y_name_old: list[str],
                   y_name_new: list[str],
                   summary: bool = True
                   ) -> dict:
    """
    Switch variables names of y in dictionary.

    Parameters
    ----------
    var_cfg : VarCfg Dataclass. Variables.
    y_name_old : List of strings. Old variable names.
    y_name_new : List of strings. New variable names.
    with_output : Boolean.

    Returns
    -------
    var_cfg : VarCfg Dataclass. Modified variable names.

    """
    var_cfg.y_tree_name_unc = var_cfg.y_tree_name.copy()
    for indx, y_name in enumerate(y_name_old):
        if (var_cfg.y_tree_name is None
            or var_cfg.y_tree_name == []
                or y_name == var_cfg.y_tree_name[0]):
            var_cfg.y_tree_name = [y_name_new[indx]]
            break
    var_cfg.y_name = y_name_new
    if gen_cfg.with_output:
        txt = '\n' + 'New variable to build trees in RF: '
        txt += f' {var_cfg.y_tree_name[0]}'
        print_mcf(gen_cfg, txt, summary=summary)

    return var_cfg
