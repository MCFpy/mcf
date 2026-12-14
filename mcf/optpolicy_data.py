"""
Provides the data related functions.

Created on Sun Jul 16 13:10:45 2023
# -*- coding: utf-8 -*-
@author: MLechner
"""
from dataclasses import fields
from hashlib import sha256
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mcf import mcf_data
from mcf import mcf_general as mcf_gp
from mcf import mcf_print_stats as mcf_ps
from mcf.optpolicy_init import score_blocks

if TYPE_CHECKING:
    from mcf.optpolicy_main import OptimalPolicy
    from mcf.optpolicy_init import GenCfg, VarCfg


def check_generated_names(var_cfg: 'VarCfg', generated_names: list[str]) -> None:
    """Reject generated columns that replace another configured input column."""
    input_names = {name.casefold() for item in fields(var_cfg)
                    for name in (getattr(var_cfg, item.name) or [])}
    conflicts = input_names.intersection(name.casefold() for name in generated_names)
    if conflicts:
        raise ValueError('Adjusted column names conflict with configured input variables: '
                         f'{", ".join(sorted(conflicts))}. Rename these input columns.'
                         )


def check_data_estrisk(optp_: 'OptimalPolicy', data_df: pd.DataFrame) -> None:
    """Prepare data for estimation with risk adjustment."""
    # SE available?
    var_polscore_se_name = var_available(
        optp_.var_cfg.polscore_se_name, list(data_df.columns),
        needed='must_have')
    if not var_polscore_se_name:
        raise ValueError('No information on Standard Errors of Policy Score. '
                         'This information is necessary for the adjustments '
                         'for estimation errors in those scores. Programme is terminated.'
                         )
    # Score and SE has same length?
    if ((len_ps := len(optp_.var_cfg.polscore_name))
            != (len_ps_se := len(optp_.var_cfg.polscore_se_name))):
        raise ValueError('Number of names of policy_score and of their '
                         'standard errors must be of same length.'
                         f'{len_ps} policy scores, {len_ps_se} standard errors.'
                         )
    # Check numerical values
    try:
        scores_np = data_df[optp_.var_cfg.polscore_name].to_numpy(dtype=float, copy=False)
        scores_se_np = data_df[optp_.var_cfg.polscore_se_name].to_numpy(dtype=float, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('Policy scores and their standard errors must be numeric.') from exc

    if not np.all(np.isfinite(scores_np)):
        raise ValueError('Policy scores must contain only finite values.')
    if not np.all(np.isfinite(scores_se_np)):
        raise ValueError('Standard errors of policy scores must contain only finite values.')
    if np.any(scores_se_np < 0):
        raise ValueError('Standard errors of policy scores must be nonnegative.')


def fair_complete_cases(data_df: pd.DataFrame, names: list[str], gen_cfg: 'GenCfg', *,
                        keep_all_rows: bool = False) -> pd.DataFrame:
    """Select complete fairness inputs before estimating distributions or encoding categories."""
    var_available(names, list(data_df.columns), needed='must_have')
    missing = np.zeros(len(data_df), dtype=bool)
    incomplete_names = []
    for name in dict.fromkeys(names):
        column = data_df[name]
        invalid = column.isna().to_numpy()
        if not pd.api.types.is_numeric_dtype(column):
            # Ordinary policy cleaning also treats the literal string 'nan' as missing.
            invalid |= column.eq('nan').to_numpy(dtype=bool, na_value=False)
        if invalid.any():
            incomplete_names.append(name)
            missing |= invalid

    if not missing.any() and len(data_df):
        return data_df
    if keep_all_rows and incomplete_names:
        raise ValueError('Fairness-adjusted prediction requires complete inputs for every row. '
                         f'Missing values were found in {", ".join(incomplete_names)}.')
    if missing.all():
        raise ValueError('No complete observations remain for fairness adjustment.')
    if gen_cfg.with_output:
        mcf_ps.print_mcf(gen_cfg, f'{missing.sum()} incomplete observations removed before '
                         'fairness adjustment.', summary=False)
    return data_df.loc[~missing]


def prepare_data_fair(optp_: 'OptimalPolicy', data_df: pd.DataFrame,) -> pd.DataFrame:
    """Prepare data for fairness correction of policy scores.

    Prepare data for fairness correction of policy scores:
    1) Convert relevant variable names to lowercase.
    2) Check presence of protected and material features in data_df.
    3) Ensure no overlap between protected and material features.
    4) Remove protected variables from x_ord/x_unord in optp_.var_cfg.
    5) Create dummy variables for unordered protected and material features.
    6) Print informational text if desired.

    Parameters
    ----------
    optp_ : object
        An object (likely a parameter container) with attributes:
        - var_cfg : dict with keys like 'protected_ord_name',
                     'protected_unord_name', 'material_ord_name',
                     'material_unord_name', 'polscore_name',
                     'x_ord_name', 'x_unord_name', etc.
        - gen_cfg : dict controlling output (e.g., 'with_output').
        - fair_cfg : FairCfg dataclass controlling fairness adjustment methods
                      (e.g., 'adj_type').
        - report   : dict to store diagnostic strings,
                     e.g. 'fairscores_delete_x_vars_txt'.
    data_df : pd.DataFrame
        Input data containing the features specified in optp_.var_cfg.

    Returns
    -------
    data_df : pd.DataFrame
        Modified DataFrame where:
        - Protected unordered features have been replaced by dummy variables.
        - Material unordered features have also been replaced by dummy
          variables.
        - Protected features have been removed from x_ord/x_unord in var_cfg.

    Raises
    ------
    ValueError
        If required protected features are missing or if there's an overlap
        between protected and material features or if no protected features
        are available for fairness correction.
    """
    var_cfg = optp_.var_cfg

    # Recode all variables to lower case
    var_cfg.protected_ord_name = case_insensitve(var_cfg.protected_ord_name.copy())
    var_cfg.protected_unord_name = case_insensitve(var_cfg.protected_unord_name.copy())
    var_cfg.polscore_name = case_insensitve(var_cfg.polscore_name.copy())
    data_df.columns = case_insensitve(data_df.columns.tolist())
    var_cfg.material_ord_name = case_insensitve(var_cfg.material_ord_name.copy())
    var_cfg.material_unord_name = case_insensitve(var_cfg.material_unord_name.copy())
    var_cfg.x_ord_name = case_insensitve(var_cfg.x_ord_name.copy())
    var_cfg.x_unord_name = case_insensitve(var_cfg.x_unord_name.copy())

    # Check if variables are available in data_df
    protected_ord = var_available(var_cfg.protected_ord_name, list(data_df.columns),
                                  needed='must_have',
                                  )
    protected_unord = var_available(var_cfg.protected_unord_name, list(data_df.columns),
                                    needed='must_have',
                                    )
    material_ord = var_available(var_cfg.material_ord_name, list(data_df.columns),
                                 needed='must_have',
                                 )
    material_unord = var_available(var_cfg.material_unord_name, list(data_df.columns),
                                   needed='must_have',
                                   )
    if not (protected_ord or protected_unord):
        raise ValueError('Neither ordered nor unordered protected features specified. Fairness '
                         'adjustment is impossible without specifying at least one protected '
                         'feature.'
                         )
    prot_list = [*var_cfg.protected_ord_name, *var_cfg.protected_unord_name]
    mat_list = [*var_cfg.material_ord_name, *var_cfg.material_unord_name]
    common_elements = [elem for elem in prot_list if elem in mat_list]
    if common_elements:
        raise ValueError(f'Fairness adjustment: {" ".join(common_elements)} '
                         'are included among protected and '
                         'materially relevant features. This is logically '
                         'inconsistent.')

    if optp_.gen_cfg.with_output:
        txt_print = ('\n' + '-' * 100
                     + '\nFairness adjusted score '
                     f'(method: {optp_.fair_cfg.adj_type})'
                     + '\n' + '- ' * 50
                     + f'\nProtected features: {" ".join(prot_list)}'
                     )
        if mat_list:
            txt_print += f'\nMaterially relevant features: {" ".join(mat_list)}'
        txt_print += '\n' + '- ' * 50
        mcf_ps.print_mcf(optp_.gen_cfg, txt_print, summary=True)

    # Delete protected variables from x_ord and x_unord and create dummies
    del_x_var_list, optp_.var_cfg.prot_mat_no_dummy_name = [], []
    if protected_ord:
        del_x_var_list = [var for var in var_cfg.x_ord_name if var in var_cfg.protected_ord_name]
        optp_.var_cfg.x_ord_name = [var for var in var_cfg.x_ord_name
                                    if var not in var_cfg.protected_ord_name
                                    ]
        optp_.var_cfg.protected_name = var_cfg.protected_ord_name.copy()
        optp_.var_cfg.prot_mat_no_dummy_name = var_cfg.protected_ord_name.copy()
    else:
        optp_.var_cfg.protected_name = []

    if protected_unord:
        del_x_var_list.extend([var for var in var_cfg.x_unord_name
                               if var in var_cfg.protected_unord_name
                               ]
                              )
        optp_.var_cfg.x_unord_name = [var for var in var_cfg.x_unord_name
                                      if var not in var_cfg.protected_unord_name
                                      ]
        dummies_df = pd.get_dummies(data_df[var_cfg.protected_unord_name],
                                    columns=var_cfg.protected_unord_name,
                                    dtype=int
                                    )
        optp_.var_cfg.prot_mat_no_dummy_name.extend(var_cfg.protected_unord_name.copy())
        optp_.var_cfg.protected_name.extend(dummies_df.columns)
        # Add dummies to data_df
        data_df = pd.concat((data_df, dummies_df), axis=1)

    if not (protected_ord or protected_unord):
        raise ValueError('No features available for fairness corrections.')

    if material_ord:
        optp_.var_cfg.material_name = var_cfg.material_ord_name.copy()
        optp_.var_cfg.prot_mat_no_dummy_name.extend(
            var_cfg.material_ord_name.copy())
    else:
        optp_.var_cfg.material_name = []
    if material_unord:
        dummies_df = pd.get_dummies(data_df[var_cfg.material_unord_name],
                                    columns=var_cfg.material_unord_name,
                                    dtype=int,
                                    )
        optp_.var_cfg.prot_mat_no_dummy_name.extend(
            var_cfg.material_unord_name.copy()
            )
        optp_.var_cfg.material_name.extend(dummies_df.columns)
        # Add dummies to data_df
        data_df = pd.concat((data_df, dummies_df), axis=1)

    if del_x_var_list and optp_.gen_cfg.with_output:
        optp_.report['fairscores_delete_x_vars_txt'] = (
            'The following variables will not be used as decision variables '
            'because they are specified as protected (fairness) by user: '
            f'{", ".join(del_x_var_list)}.')
        mcf_ps.print_mcf(optp_.gen_cfg,
                         optp_.report['fairscores_delete_x_vars_txt'],
                         summary=True)
    else:
        optp_.report['fairscores_delete_x_vars_txt'] = None

    return data_df


def classifier_categories(data_df: pd.DataFrame, names: list[str]) -> dict[str, pd.Index]:
    """Record observed categories in the order used by the fitted dummy variables."""
    return {name: pd.Categorical(data_df[name]).remove_unused_categories().categories
            for name in names}


def prior_classifier_categories(x_name_train: list[str], n_ordered: int,
                                names: list[str],
                                ) -> dict[str, pd.Index]:
    """Recover the numeric categories from the ordered dummy names of a saved classifier."""
    labels = {name: [] for name in names}
    for column in x_name_train[n_ordered:]:
        name, _, label = column.rpartition('_')
        labels[name].append(label)
    # Parse integer labels directly to preserve large codes; float() round-trips float labels.
    return {name: pd.Index([int(x) if x.lstrip('-').isdigit() else float(x) for x in values])
            for name, values in labels.items()}


def prepare_data_for_classifiers(data_df: pd.DataFrame, var_cfg: 'VarCfg',
                                 scaler: StandardScaler | None = None,
                                 x_name_train: list[str] | None = None, *,
                                 raw_feature_names: tuple[list[str], list[str]] | None = None,
                                 category_values: dict[str, pd.Index] | None = None,
                                 ) -> tuple[NDArray[Any], list[str], StandardScaler]:
    """
    Prepare numeric & dummy-encoded feature data for classifier.

    This function:
      1) Ensures case-insensitivity for input variable names.
      2) Identifies ordered and unordered feature names specified in `var_cfg`,
         then extracts those columns from `data_df`.
      3) Creates dummy variables for any unordered categorical features.
      4) (Optionally) checks that the generated feature columns match a
         previously recorded training feature set (`x_name_train`). If they
         differ, it raises an error.
      5) Applies standard scaling to the numeric feature matrix (either by
         fitting a new `StandardScaler` if `scaler` is None, or by using the
         provided one).

    Parameters
    ----------
    data_df : pd.DataFrame
        The input DataFrame containing all potential features. Its column names
        may be in various cases (upper/lower). This function expects that
        columns specified in `var_cfg` exist in `data_df`.
    var_cfg : VarCfg Dataclass
        An object with entries like:
          - 'x_ord_name': list of strings for ordered (numeric) features.
          - 'x_unord_name': list of strings for unordered (categorical)
                            features.
          (These keys must exist or be empty lists.)
    raw_feature_names : tuple of two lists of str, optional
        Retained ordered and unordered features, respectively, before dummy encoding.
        Defaults to the configured lists used by older fitted classifiers.
    category_values : dict of pandas.Index, optional
        Observed categories for each retained unordered feature, in training column order.
        For earlier saved classifiers, recover their values from the fitted dummy names.
    scaler : sklearn.preprocessing.StandardScaler, optional
        If provided, this scaler object (already fitted) will be used to
        transform the feature matrix. If None, a new StandardScaler is
        created and fitted on `data_df`’s features.
    x_name_train : list of str, optional
        The expected feature column names in the final transformed data (as
        used in training). If provided, the function checks that the new
        dummy-encoded and numeric feature columns match exactly (both names
        and order). A prediction batch may contain a subset of the fitted categories.

    Returns
    -------
    x_dat_trans_np : np.ndarray
        A 2D NumPy array of shape (n_samples, n_features), containing scaled
        and/or dummy-encoded features.
    x_name : list of str
        The list of feature names corresponding to the columns of
        `x_dat_trans_np`.
    scaler : sklearn.preprocessing.StandardScaler
        The fitted StandardScaler (either newly created or the same one
        passed in).

    Raises
    ------
    ValueError
        - If no features are found in the DataFrame (i.e., neither ordered
          nor unordered features are available).
        - If `x_name_train` is not None and the newly generated feature names
          do not match `x_name_train`.

    Notes
    -----
    - Ordered features (`x_ord_name`) are presumed numeric and directly
      concatenated.
    - Unordered features (`x_unord_name`) are converted into dummy variables
      with `pd.get_dummies`.
    - The feature matrix is standardized via scikit-learn's StandardScaler
      (mean=0, std=1). If `scaler` is given, the existing scaler is used;
      otherwise, a new scaler is fitted.
    - If the user supplies `x_name_train`, the function strictly enforces
      matching feature columns so that the trained model can be applied
      consistently at prediction time.
    """
    # ensure case insensitivity of variable names
    if raw_feature_names is None:
        raw_feature_names = (var_cfg.x_ord_name, var_cfg.x_unord_name)
    x_ord_name, x_unord_name = (case_insensitve(names) for names in raw_feature_names)
    data_df = data_df.copy(deep=False)
    data_df.columns = case_insensitve(data_df.columns.tolist())
    x_name = []
    x_ordered = var_available(x_ord_name, list(data_df.columns), needed='must_have')
    x_unordered = var_available(x_unord_name, list(data_df.columns), needed='must_have')
    if x_ordered:
        x_name.extend(x_ord_name)
        x_ord_np = data_df[x_ord_name].to_numpy()
    else:
        x_ord_np = None

    if x_unordered:
        if category_values is None:
            category_values = (classifier_categories(data_df, x_unord_name) if x_name_train is None
                               else prior_classifier_categories(x_name_train, len(x_name),
                                                                x_unord_name))
        categorical = {}
        for name in x_unord_name:
            levels = category_values[name]
            # Object lookup compares numeric values exactly across dtypes, even above 2**53.
            codes = pd.Index(levels, dtype=object).get_indexer(data_df[name])
            unknown = (codes < 0) & data_df[name].notna().to_numpy()
            if unknown.any():
                values = data_df.loc[unknown, name].unique().tolist()
                raise ValueError(f'Prediction data contain categorical values of {name} that were '
                                 f'not observed during training: {values}.')
            categorical[name] = pd.Categorical.from_codes(codes, categories=levels)
        x_dummies_df = pd.get_dummies(pd.DataFrame(categorical), columns=x_unord_name, dtype=int)
        x_name.extend(x_dummies_df.columns)
        x_dummies_np = x_dummies_df.to_numpy()
    else:
        x_dummies_np = None

    match (bool(x_ordered), bool(x_unordered)):
        case (True, True):
            x_dat_np = np.concatenate((x_ord_np, x_dummies_np), axis=1)
        case (True, False):
            x_dat_np = x_ord_np.copy()
        case (False, True):
            x_dat_np = x_dummies_np.copy()
        case _:
            raise ValueError('No features available for bps_classifier.')

    if x_name_train is not None:
        x_name_train = list(x_name_train)
        unexpected_names = [name for name in x_name if name not in x_name_train]
        if unexpected_names:
            raise ValueError('Prediction data contain categorical values that were not observed '
                             'during training. Corresponding variables: '
                             f'{" ".join(unexpected_names)}'
                             )

        if x_name != x_name_train:
            position = {name: idx for idx, name in enumerate(x_name)}
            x_dat_aligned_np = np.zeros((len(data_df), len(x_name_train)), dtype=x_dat_np.dtype)
            for idx, name in enumerate(x_name_train):
                if name in position:
                    x_dat_aligned_np[:, idx] = x_dat_np[:, position[name]]

            x_dat_np = x_dat_aligned_np
            x_name = x_name_train

    # Rescaling features by subtracting mean and dividing by std
    # (save in scaler object for later use in allocation method)
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(x_dat_np)
    x_dat_trans_np = scaler.transform(x_dat_np)

    return x_dat_trans_np, x_name, scaler


def prepare_data_bb_pt(optp_: 'OptimalPolicy',
                       data_df: pd.DataFrame,
                       ) -> tuple[pd.DataFrame, bool | None]:
    """Prepare and check data for Black-Box allocations."""
    var_cfg, gen_cfg = optp_.var_cfg, optp_.gen_cfg
    data_df, var_names = mcf_data.data_frame_vars_lower(data_df)
    bb_rest_variable = None
    # Check status of variables, available and in good shape
    if var_available(var_cfg.polscore_name, var_names, needed='must_have'):
        names_to_inc = var_cfg.polscore_name.copy()
    else:
        raise ValueError('Policy scores not in data. Cannot train model.')
    if var_cfg.x_ord_name is None:
        var_cfg.x_ord_name = []
    if var_cfg.x_unord_name is None:
        var_cfg.x_unord_name = []

    if gen_cfg.method != 'best_policy_score':
        if var_cfg.x_ord_name:
            x_ordered = var_available(var_cfg.x_ord_name, var_names, needed='must_have')
        else:
            x_ordered = False

        if var_cfg.x_unord_name:
            x_unordered = var_available(var_cfg.x_unord_name, var_names, needed='must_have')
        else:
            x_unordered = False

        if not (x_ordered or x_unordered):
            raise ValueError('No features specified for tree building')

        optp_.var_cfg.x_name = []
        if x_ordered:
            names_to_inc.extend(var_cfg.x_ord_name)
            optp_.var_cfg.x_name.extend(var_cfg.x_ord_name)
        if x_unordered:
            names_to_inc.extend(var_cfg.x_unord_name)
            optp_.var_cfg.x_name.extend(var_cfg.x_unord_name)

    if gen_cfg.method in ('best_policy_score', 'bps_classifier'):
        bb_rest_variable = var_available(var_cfg.bb_restrict_name, var_names, needed='nice_to_have')
        if bb_rest_variable and var_cfg.bb_restrict_name[0] not in names_to_inc:
            names_to_inc.extend(var_cfg.bb_restrict_name)

    data_new_df, optp_.var_cfg.id_name = mcf_data.clean_reduce_data(
        data_df, names_to_inc, gen_cfg, var_cfg.id_name,
        descriptive_stats=gen_cfg.with_output
        )
    if gen_cfg.method == 'best_policy_score':
        return data_new_df, bb_rest_variable
    retained, optp_.report['removed_vars'] = mcf_data.screen_variables(optp_, data_new_df)
    var_cfg.x_name = retained.tolist()
    if not var_cfg.x_name and gen_cfg.method == 'bps_classifier':
        raise ValueError('No decision variables remain after screening.')
    (optp_.var_x_type, optp_.var_x_values, optp_.gen_cfg
     ) = classify_var_for_pol_tree(optp_, data_new_df,
                                   var_cfg.x_name,
                                   eff=gen_cfg.method == 'policy_tree'
                                   )

    return data_new_df, bb_rest_variable


def continuous_split_grid(values: NDArray[Any], no_of_evalupoints: int) -> NDArray[Any]:
    """Take equally spaced ranks of sorted distinct values, with the original half-step offset."""
    n_values = len(values)
    if n_values <= no_of_evalupoints:
        return values
    start = n_values / no_of_evalupoints / 2
    stop = n_values - 1 - start
    indices = np.linspace(start, stop, num=no_of_evalupoints, dtype=np.int32)
    grid = values[indices]
    if values.dtype == np.uint64:
        # The full Python integer list could promote to float64 when spanning the signed limit.
        value_dtype = np.asarray(values[[0, -1]].tolist()).dtype
        grid = grid.astype(value_dtype, copy=False)
    return grid


def classify_var_for_pol_tree(optp_: 'OptimalPolicy',
                              data_df: pd.DataFrame,
                              all_var_names: list | tuple,
                              eff: bool = False,
                              ) -> tuple[dict, dict, 'GenCfg']:
    """Classify variables as most convenient for policy trees building."""
    var_cfg, pt_cfg, gen_cfg = optp_.var_cfg, optp_.pt_cfg, optp_.gen_cfg
    x_continuous = x_ordered = x_unordered = False
    x_type_dic, x_value_dic = {}, {}
    list_of_missing_vars = []
    for var in all_var_names:
        values = np.unique(data_df[var].to_numpy())  # Sorted values
        if var in var_cfg.x_ord_name:
            if len(values) > pt_cfg.no_of_evalupoints:
                x_type_dic.update({var: 'cont'})
                if eff:
                    grid = continuous_split_grid(values, pt_cfg.no_of_evalupoints)
                    x_value_dic[var] = grid.tolist()
                else:
                    x_value_dic.update({var: None})
                x_continuous = True
            else:
                x_type_dic.update({var: 'disc'})
                x_value_dic.update({var: values.tolist()})
                x_ordered = True
        elif var in var_cfg.x_unord_name:
            if len(values) < 3:
                raise ValueError(f'{var} has only {len(values)}'
                                 ' different values. Remove it from the '
                                 'list of unorderd variables and add it '
                                 'to the list of ordered variables.')
            values_round = np.round(values)
            if np.sum(np.abs(values-values_round)) > optp_.int_cfg.sum_tol:
                raise TypeError('Categorical variables must be coded as integers.')
            x_type_dic.update({var: 'unord'})
            x_value_dic.update({var: values.tolist()})
            x_unordered = True
        else:
            list_of_missing_vars.append(var)
    if list_of_missing_vars:
        raise ValueError(f'{' '.join(list_of_missing_vars)} is neither '
                         'contained in list of ordered nor in list of unordered variables.')

    gen_cfg.x_cont_flag = x_continuous
    gen_cfg.x_ord_flag = x_ordered
    gen_cfg.x_unord_flag = x_unordered

    return x_type_dic, x_value_dic, gen_cfg


def evaluation_score_blocks(optp_: 'OptimalPolicy', size: int) -> list[tuple[str, ...]]:
    """Recover ordered evaluation scores, including the original roles in older fitted policies."""
    names = optp_.var_cfg.polscore_desc_name or []
    if len(set(names)) == len(names):
        # Older adjustments removed individual names from the concatenated descriptive blocks.
        # Recover the blocks only when the stored list matches that old representation.
        snapshots = []
        if optp_.estriskcfg.estrisk_used and optp_.estriskcfg.var_cfg_original is not None:
            snapshots.append(optp_.estriskcfg.var_cfg_original)
        if (optp_.fair_cfg.solvefair_used and optp_.fair_cfg.var_cfg_original is not None
                and optp_.fair_cfg.adjust_target in ('scores', 'scores_xvariables')):
            snapshots.append(optp_.fair_cfg.var_cfg_original)
        if snapshots:
            if (len(snapshots) == 2 and snapshots[0].polscore_name
                    == [name + '_fair' for name in snapshots[1].polscore_name]):
                snapshots.reverse()
            descriptive = snapshots[0].polscore_desc_name or []
            previous = [cfg.polscore_name for cfg in snapshots]
            history = [name for group in previous for name in group]
            old_names = dict.fromkeys([*descriptive, *history])
            if names == list(old_names):
                return score_blocks(descriptive, size, previous=previous)
    return score_blocks(names, size)


def prepare_data_eval(optp_: 'OptimalPolicy',
                      data_df: pd.DataFrame,
                      ) -> tuple[pd.DataFrame, bool, bool, bool, list, list[str] | None]:
    """Prepare and check data for evaluation."""
    var_cfg = optp_.var_cfg
    data_df, var_names = mcf_data.data_frame_vars_lower(data_df)
    no_of_treat = len(optp_.gen_cfg.d_values)
    # var_available(var_cfg.polscore_name, var_names, needed='nice_to_have')
    d_ok = var_available(var_cfg.d_name, var_names, needed='nice_to_have')
    blocks = evaluation_score_blocks(optp_, no_of_treat)
    polscore_desc_name = [name for block in blocks
                          if var_available(block, var_names, needed='nice_to_have')
                          for name in block]
    polscore_desc_ok = bool(polscore_desc_name)
    if not polscore_desc_ok:
        polscore_desc_name = None

    polscore_ok = var_available(var_cfg.polscore_name, var_names, needed='nice_to_have')
    desc_var_list = []
    if var_available(var_cfg.bb_restrict_name, var_names, needed='nice_to_have'):
        desc_var_list.extend(var_cfg.bb_restrict_name)
    if var_available(var_cfg.x_ord_name, var_names, needed='nice_to_have'):
        desc_var_list.extend(var_cfg.x_ord_name)
    if var_available(var_cfg.x_unord_name, var_names, needed='nice_to_have'):
        desc_var_list.extend(var_cfg.x_unord_name)
    if var_available(var_cfg.protected_ord_name, var_names, needed='nice_to_have'):
        desc_var_list.extend(var_cfg.protected_ord_name)
    if var_available(var_cfg.protected_unord_name, var_names, needed='nice_to_have'):
        desc_var_list.extend(var_cfg.protected_unord_name)

    return (data_df, d_ok, polscore_ok, polscore_desc_ok,
            mcf_gp.remove_dupl_keep_order(desc_var_list), polscore_desc_name,
            )


def var_available(variable_all: list | tuple | None,
                  var_names: list | tuple,
                  needed: bool = 'nice_to_have',
                  error_message: str | None = None,
                  ) -> bool:
    """Check if variable is available and unique in list of variable names."""
    if variable_all is None or variable_all == []:
        return False
    if not isinstance(variable_all, (list, tuple)):
        variable_all = [variable_all]
    # ensure case insensitive comparisons
    variable_all_ci = [variable.casefold() for variable in variable_all]
    var_names_ci = [variable.casefold() for variable in var_names]

    count0 = [variable for variable in variable_all_ci
              if variable not in var_names_ci]
    if count0 and needed == 'must_have':
        if error_message is None:
            raise ValueError(f'Required variable/s {" ".join(count0)} '
                             'is/are not available. Available variables are '
                             f'{" ".join(var_names)}'
                             )
        raise ValueError(error_message + f'{" ".join(var_names)}')

    count2p = [variable for variable in variable_all_ci
               if var_names_ci.count(variable) > 1]
    if count2p:
        raise ValueError(f'{" ".join(count2p)} appear more than once in data '
                         f'\nAll variables: {" ".join(var_names_ci)}. '
                         '\nNote that all variable names were transformed '
                         'to lower case. Maybe the original '
                         'variable names are case sensitive. In this case, you '
                         'want to change their names.'
                         )
    return not count0


def case_insensitve(variables: list | tuple | None) -> list | tuple | None:
    """Return list or string of lowercase."""
    if variables is not None and variables != [] and variables != ():
        if isinstance(variables, (list, tuple)):
            return [var.casefold() for var in variables]
        return variables.casefold()

    return variables


def dataframe_checksum(data_df: pd.DataFrame) -> str:
    """Get a checksum for dataframe."""
    row_hashes = pd.util.hash_pandas_object(data_df, index=True, categorize=True)
    metadata = repr((tuple(data_df.columns), tuple(map(str, data_df.dtypes)), data_df.shape,)
                    ).encode()

    hash_object = sha256()
    hash_object.update(metadata)
    hash_object.update(row_hashes.to_numpy(dtype=np.uint64, copy=False).tobytes())

    return hash_object.hexdigest()
