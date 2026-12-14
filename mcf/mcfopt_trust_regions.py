"""Reusable steps for regional certification and evaluation of a learned policy.

The workflow combines the existing MCF, optimal-policy and reporting classes.
Pass the outcome, treatment, identifier and confounder names explicitly to each
workflow step. Synthetic data generation belongs to the example script. Constructor
keyword dictionaries allow empirical applications to select estimator and policy
settings without changing these helpers.
"""
from copy import copy, deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from mcf import mcf_common_support as mcf_cs
from mcf import mcf_data

from mcf.mcf_main import ModifiedCausalForest
from mcf.mcf_print_stats import print_mcf
from mcf.optpolicy_main import OptimalPolicy
from mcf.reporting import McfOptPolReport
from mcf.mcfopt_trust_reporting import prepare_certified_policy_report


def normalize_fallback_options(options: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate the selected fallback options and retain their construction order.

    'human_majority' selects B's regional modal treatment outside certified regions;
    'human_probabilistic' retains actual human decisions there. Supply either option
    or both in a tuple or list. A single string also selects one option. Duplicate
    or empty selections are rejected. The returned tuple is independent of the caller's list.
    """
    if isinstance(options, str):
        selected = (options,)
    elif isinstance(options, (tuple, list)):
        selected = tuple(options)
    else:
        raise TypeError('fallback_options must be a string, tuple or list of option names.')
    if not selected or any(not isinstance(option, str) for option in selected):
        raise ValueError('Select at least one fallback option: '
                         '\'human_majority\' or \'human_probabilistic\'.')
    selected = tuple(option.casefold() for option in selected)
    if any(option not in ('human_majority', 'human_probabilistic') for option in selected):
        raise ValueError('Unknown fallback option. Use \'human_majority\', '
                         '\'human_probabilistic\', or both in order.')
    if len(set(selected)) != len(selected):
        raise ValueError('Each fallback option may be selected only once.')
    return selected


def human_modal_treatments(region_ids: pd.Series,
                           treatments: pd.Series,
                           treatment_values: tuple[int, ...],
                           ) -> dict[int, int]:
    """Find the modal observed treatment in each policy-learning region.

    Inputs must describe the same rows in the same order. Ties are resolved
    by choosing the smallest treatment code, independently of column order.
    Only observed regions are returned; no mode is invented for empty regions.
    """
    if not region_ids.index.equals(treatments.index):
        raise ValueError('Region identifiers and treatments must have matching indices.')
    regions = _integer_codes(region_ids.to_numpy(), 'region_ids')
    observed = _integer_codes(treatments.to_numpy(), 'treatments')
    values = _integer_codes(np.asarray(treatment_values), 'treatment_values')
    if len(values) == 0 or len(np.unique(values)) != len(values):
        raise ValueError('treatment_values must contain distinct treatment codes.')
    if not np.isin(observed, values).all():
        raise ValueError('Observed treatments include codes outside treatment_values.')
    values = np.sort(values)
    modes = {}
    for region in np.unique(regions):
        counts = np.array([(observed[regions == region] == value).sum() for value in values])
        modes[int(region)] = int(values[np.argmax(counts)])

    return modes


def regional_certification(region_summary: pd.DataFrame,
                           cutoff: float = 1.645,
                           ) -> pd.DataFrame:
    """Apply the one-sided regional certification rule to independent estimates.

    Rows identify regions. Required columns are ai_mean, ai_variance,
    human_mean, human_variance, n_c and n_d. Both variance columns must contain
    variances of estimated means, not outcome variances or standard errors.
    C and D must be independent samples of the same regional population given A's support
    and B's policy and regions. AI variance includes forest-training and prediction-sample
    variation. Each regional sample requires at least two observations.

    Return the input columns plus gain, se, lower_bound, certified, status and
    reason. Certification requires gain > cutoff * se. Missing estimates,
    invalid variances or insufficient counts produce unavailable inference,
    NaN inferential outputs and certified=False. The cutoff applies separately
    to each region; this function does not impose a multiple-testing correction.
    """
    required = ('ai_mean', 'ai_variance', 'human_mean', 'human_variance', 'n_c', 'n_d')
    missing = [name for name in required if name not in region_summary]
    if missing:
        raise ValueError(f'Missing certification columns: {missing}.')
    if not region_summary.index.is_unique:
        raise ValueError('Certification requires one row per region.')
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('cutoff must be finite and nonnegative.')
    result = region_summary.copy()
    values = result[list(required)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    ai_mean, ai_var, human_mean, human_var, n_c, n_d = values.T
    counts_ok = (np.isfinite(n_c) & np.isfinite(n_d) & (n_c >= 2) & (n_d >= 2)
                 & (n_c == np.floor(n_c)) & (n_d == np.floor(n_d)))
    means_ok = np.isfinite(ai_mean) & np.isfinite(human_mean)
    variances_ok = (np.isfinite(ai_var) & np.isfinite(human_var)
                    & (ai_var >= 0) & (human_var >= 0))
    with np.errstate(over='ignore', invalid='ignore'):
        gain = ai_mean - human_mean
        se = np.sqrt(ai_var + human_var)
        lower_bound = gain - cutoff * se
    numeric_ok = np.isfinite(gain) & np.isfinite(se) & np.isfinite(lower_bound)
    available = counts_ok & means_ok & variances_ok & numeric_ok
    certified = available & (lower_bound > 0)
    result['gain'] = np.where(available, gain, np.nan)
    result['se'] = np.where(available, se, np.nan)
    result['lower_bound'] = np.where(available, lower_bound, np.nan)
    result['certified'] = certified
    result['status'] = np.where(available,
                                np.where(certified, 'certified', 'not certified'),
                                'inference unavailable',
                                )
    result['reason'] = np.select((~counts_ok, ~means_ok, ~variances_ok, ~numeric_ok),
                                 ('Insufficient or invalid regional counts.',
                                  'A regional mean is missing or nonfinite.',
                                  'A mean variance is missing, negative or nonfinite.',
                                  'The combined inference is nonfinite.',
                                  ),
                                 default='',
                                 )

    return result


def make_hybrid_probabilities(region_ids: NDArray[np.integer], *,
                              ai_treatments: NDArray[np.integer],
                              human_probabilities: pd.DataFrame,
                              certified: dict[int, bool],
                              ) -> pd.DataFrame:
    """Replace human assignment probabilities by AI choices in certified regions.

    Rows are matched by position. DataFrame columns must be the actual treatment
    codes, in the desired treatment order, rather than ordinal column positions.
    Missing region entries in certified imply human assignment. Input
    probabilities must be finite, nonnegative and sum to one in every row.
    The returned DataFrame preserves the input index and treatment columns.
    """
    regions = _integer_codes(np.asarray(region_ids), 'region_ids')
    choices = _integer_codes(np.asarray(ai_treatments), 'ai_treatments')
    treatment_values = _integer_codes(human_probabilities.columns.to_numpy(), 'probability columns')
    if len(treatment_values) == 0 or not human_probabilities.columns.is_unique:
        raise ValueError('Probability columns must contain distinct treatment codes.')
    if len(regions) != len(human_probabilities) or len(choices) != len(regions):
        raise ValueError('Region, AI-allocation and probability rows must match.')
    if not np.isin(choices, treatment_values).all():
        raise ValueError('An AI allocation is absent from the probability treatment columns.')
    if any(not isinstance(value, (bool, np.bool_)) for value in certified.values()):
        raise ValueError('Certification decisions must be boolean.')
    _integer_codes(np.asarray(list(certified)), 'certified region identifiers')
    probabilities = human_probabilities.to_numpy(dtype=float, copy=True)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError('Each probability row must be finite, nonnegative and sum to one.')
    use_ai = np.array([certified.get(int(region), False) for region in regions], dtype=bool)
    probabilities[use_ai, :] = (choices[use_ai, None] == treatment_values[None, :]).astype(float)

    return pd.DataFrame(probabilities,
                        index=human_probabilities.index,
                        columns=human_probabilities.columns,
                        )


def predict_assignment_probabilities(mcf: 'ModifiedCausalForest',
                                     data_df: pd.DataFrame,
                                     ) -> tuple[pd.DataFrame, NDArray[np.bool_]]:
    """Apply A's fitted propensity model and support cutoffs to raw observations.

    The supplied MCF must already have fitted common-support classifiers and
    cutoffs. This function performs no fitting and uses only covariates. It
    reuses MCF preprocessing, probability prediction and support rules while
    keeping the supplied model and raw data unchanged.

    Return probabilities with actual treatment-code columns and the same index
    and row order as data_df, plus an aligned support mask. Rows with missing or
    nonfinite covariates, or unseen unordered categories, have NaN probabilities
    and are off-support. Other off-support rows retain their probabilities.
    The helper supports discrete treatments without treatment versions.
    """
    if mcf.gen_cfg.d_type != 'discrete' or mcf.gen_tv_cfg.yes:
        raise NotImplementedError('Assignment probabilities require discrete treatments '
                                  'without treatment versions.')
    if not mcf.cs_cfg.forests or mcf.cs_cfg.cut_offs is None:
        raise ValueError('Fit the MCF common-support classifiers and cutoffs on A first.')
    if any(not isinstance(name, str) for name in data_df.columns):
        raise ValueError('Input column names must be strings.')
    data = data_df.copy()
    data.columns = data.columns.str.casefold()
    if not data.columns.is_unique:
        raise ValueError('Input column names must be unique, ignoring case.')
    _, treatment_values, no_treatments = mcf_data.get_treat_info(mcf)
    probabilities = pd.DataFrame(np.nan, index=data_df.index, columns=list(treatment_values))
    on_support = np.zeros(len(data_df), dtype=bool)

    # Copy only preprocessing state. Fitted forests are shared and never refit.
    model = copy(mcf)
    model.var_cfg = deepcopy(mcf.var_cfg)
    model.gen_cfg = deepcopy(mcf.gen_cfg)
    model.p_cfg = deepcopy(mcf.p_cfg)
    model.data_train_dict = deepcopy(mcf.data_train_dict)
    model.gen_cfg.agg_yes = model.gen_cfg.with_output = False
    model.p_cfg.atet = model.p_cfg.gatet = False
    raw_names = model.data_train_dict['prime_old_name_dict'].copy()
    raw_names.update({(name + 'cr').casefold(): name
                      for name in model.data_train_dict['q_inv_cr_dict']})
    covariates = list(dict.fromkeys(raw_names.get(name, name) for name in model.var_cfg.x_name))
    missing = [name for name in covariates if name not in data]
    if missing:
        raise ValueError(f'Missing propensity-model covariates: {missing}.')
    work = data[covariates].copy().reset_index(drop=True)
    if any(not pd.api.types.is_numeric_dtype(work[name]) for name in covariates):
        raise ValueError('Propensity-model covariates must be numeric, as in MCF training.')
    valid = np.isfinite(work.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    work = work.loc[valid].copy()
    if work.empty:
        return probabilities, on_support
    row_name = '__mcf_trust_row__'
    while row_name in work:
        row_name += '_'
    work[row_name] = work.index
    model.var_cfg.id_name = [row_name]
    work = mcf_data.create_xz_variables(model, work, train=False)
    if work.empty:
        return probabilities, on_support
    score_results = mcf_cs.common_support_p_score(model,
                                                  work,
                                                  None,
                                                  train=False,
                                                  p_score_only=True,
                                                  )
    score_frame = score_results[-1]
    score_names = [f'P{index}' for index in range(no_treatments)]
    score_values = score_frame[score_names].to_numpy()
    if not np.isfinite(score_values).all():
        raise RuntimeError('The fitted assignment model returned nonfinite probabilities.')
    _, _, support_frame = mcf_cs.on_off_support_df(model.cs_cfg,
                                                   model.var_cfg.id_name,
                                                   score_values,
                                                   work,
                                                   return_predicted=True,
                                                   )
    positions = work.index.to_numpy(dtype=int)
    probabilities.iloc[positions, :] = score_values
    on_support[positions] = support_frame['on_support'].to_numpy(dtype=bool)

    return probabilities, on_support


def _integer_codes(values: NDArray[np.number],
                   name: str,
                   ) -> NDArray[np.int64]:
    """Validate one-dimensional numeric codes without changing their meaning."""
    if values.ndim != 1:
        raise ValueError(f'{name} must be one-dimensional.')
    if values.dtype.kind not in 'iuf' and len(values):
        raise ValueError(f'{name} must contain numeric integer codes.')
    if values.dtype.kind == 'i':
        return values.astype(np.int64)
    if values.dtype.kind == 'u':
        if (values >= 2**63).any():
            raise ValueError(f'{name} contains integer codes outside int64 range.')
        return values.astype(np.int64)
    numeric = values.astype(float)
    if (not np.isfinite(numeric).all() or (numeric != np.floor(numeric)).any()
            or (numeric < np.iinfo(np.int64).min).any()
            or (numeric >= 2**63).any()):
        raise ValueError(f'{name} must contain finite integer codes within int64 range.')

    return values.astype(np.int64)


type _VariableNames = str | list[str] | tuple[str, ...]


def _variable_names(value: _VariableNames | None, keyword: str) -> list[str]:
    """Normalise an explicitly supplied feature list without changing the caller's input."""
    if value is None:
        values = []
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise TypeError(f'{keyword} must be a string or a sequence of column names.')
    if any(not isinstance(name, str) or not name.strip() for name in values):
        raise ValueError(f'{keyword} must contain nonempty column names.')
    return [name.casefold() for name in values]


def _single_variable_name(value: _VariableNames, keyword: str) -> str:
    """Require one explicitly supplied identifier, outcome or ordinary treatment variable."""
    values = _variable_names(value, keyword)
    if len(values) != 1:
        raise ValueError(f'{keyword} must specify exactly one column. The workflow requires '
                         'one identifier, one outcome and one ordinary treatment variable; '
                         'treatment versions are not supported.')
    return values[0]


def check_policy_variables(*, var_x_name_ord: _VariableNames | None,
                            var_x_name_unord: _VariableNames | None,
                            policy_x_name_ord: _VariableNames | None,
                            policy_x_name_unord: _VariableNames | None) -> None:
    """Require a nonempty decision-variable set contained in the forest confounders.

    Compare the union of ordered and unordered variables, ignoring case. A policy
    can use fewer variables than the forests, but cannot introduce a new variable.
    Caller lists are not changed. Run this check before splitting and again when
    learning a policy directly from already prepared samples.
    """
    forest_names = set(_variable_names(var_x_name_ord, 'var_x_name_ord'))
    forest_names.update(_variable_names(var_x_name_unord, 'var_x_name_unord'))
    policy_names = set(_variable_names(policy_x_name_ord, 'policy_x_name_ord'))
    policy_names.update(_variable_names(policy_x_name_unord, 'policy_x_name_unord'))
    if not policy_names:
        raise ValueError('Specify at least one policy decision variable in policy_x_name_ord '
                         'or policy_x_name_unord.')
    missing = sorted(policy_names - forest_names)
    if missing:
        raise ValueError('Policy decision variables must be a subset of the forest variables. '
                         'Add these variables to the forest specification or remove them '
                         f'from the policy specification: {missing}.')


def _require_original_outcomes(forest: ModifiedCausalForest) -> None:
    """Keep policy scores and welfare comparisons on the observed outcome scale."""
    if forest.lc_cfg.yes and not forest.lc_cfg.uncenter_po:
        raise ValueError('This workflow requires original-level potential outcomes. '
                         'Set lc_uncenter_po=True when local centering is enabled, '
                         'or use lc_yes=False.')


def _require_observed_outcomes(data_df: pd.DataFrame, outcome_name: str) -> None:
    """Reject incomplete outcomes before they can change regional means or denominators."""
    outcomes = data_df[outcome_name]
    if (not pd.api.types.is_numeric_dtype(outcomes)
            or not np.isfinite(outcomes.to_numpy(dtype=float, na_value=np.nan)).all()):
        raise ValueError('The workflow requires numeric, finite observed outcomes for every row. '
                         'Prepare complete-outcome data before sample splitting or certification.')


def _check_variable_roles(options: dict[str, Any], *, var_d_name: str,
                          var_id_name: str, var_y_name: str | None = None) -> None:
    """Keep constructor keywords consistent with the explicitly supplied variable roles."""
    for keyword, expected in (('var_y_name', var_y_name), ('var_d_name', var_d_name),
                              ('var_id_name', var_id_name)):
        if expected is not None and keyword in options:
            supplied = _single_variable_name(options[keyword], keyword)
            if supplied != expected:
                raise ValueError(f'{keyword} conflicts with its explicit argument. '
                                 'Select the outcome, treatment and identifier consistently '
                                 'in the workflow arguments and constructor keywords.')


def make_forest(output_path: Path, *, var_y_name: _VariableNames,
                var_d_name: _VariableNames, var_id_name: _VariableNames,
                var_x_name_ord: _VariableNames | None = (),
                var_x_name_unord: _VariableNames | None = (),
                use_common_support: bool = True,
                forest_kwargs: dict[str, Any] | None = None) -> ModifiedCausalForest:
    """Construct an MCF from explicit variable roles and optional constructor keywords.

    Supply one outcome, one ordinary treatment variable and one identifier. Ordered
    and unordered confounders are separate arguments. Names are matched without case
    sensitivity; strings or single-element sequences are accepted for single variables.
    Copy forest_kwargs and let supplied keywords override ordinary defaults, including
    the output path. Unknown keywords reach ModifiedCausalForest unchanged. Outcome,
    treatment, identifier and confounder keywords must match the explicit arguments used
    throughout the workflow; conflicting selections are rejected. This also preserves
    the sample-preparation columns and the policy-variable subset check.
    C/E use use_common_support=False: their population is already fixed by A, so an
    explicit cs_type other than zero is rejected rather than silently overwritten.
    All other constructor options retain their usual meaning and compatibility checks.
    """
    y_name = _single_variable_name(var_y_name, 'var_y_name')
    d_name = _single_variable_name(var_d_name, 'var_d_name')
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    forest_ord = _variable_names(var_x_name_ord, 'var_x_name_ord')
    forest_unord = _variable_names(var_x_name_unord, 'var_x_name_unord')
    options = {'var_d_name': [d_name], 'var_y_name': y_name, 'var_id_name': id_name,
               'var_x_name_ord': forest_ord, 'var_x_name_unord': forest_unord,
               'gen_outpath': output_path}
    if forest_kwargs is not None:
        options.update(forest_kwargs)
    _check_variable_roles(options, var_y_name=y_name, var_d_name=d_name, var_id_name=id_name)
    for keyword, expected in (('var_x_name_ord', forest_ord), ('var_x_name_unord', forest_unord)):
        if _variable_names(options[keyword], keyword) != expected:
            raise ValueError(f'{keyword} in forest_kwargs conflicts with its explicit argument. '
                             'Change the explicit forest confounder arguments consistently; '
                             'sample preparation and policy-variable checks use those arguments.')
    if not use_common_support:
        if options.get('cs_type', 0) != 0:
            raise ValueError('C/E forests use A-defined support and require cs_type=0. '
                             'Set cs_type=0 in the C/E keyword dictionaries.')
        options['cs_type'] = 0
    return ModifiedCausalForest(**options)


def prediction_features(data_df: pd.DataFrame, *, var_id_name: _VariableNames,
                        var_x_name_ord: _VariableNames | None = (),
                        var_x_name_unord: _VariableNames | None = ()) -> pd.DataFrame:
    """Supply only the explicit confounders and identifier, never prediction-sample outcomes."""
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    columns = [id_name, *_variable_names(var_x_name_ord, 'var_x_name_ord'),
               *_variable_names(var_x_name_unord, 'var_x_name_unord')]
    return data_df.loc[:, columns].copy()


def check_retained_rows(result: dict[str, Any], data_df: pd.DataFrame,
                        id_name: str) -> None:
    """Prevent an unnoticed change of target population during allocation inference."""
    expected = np.arange(len(data_df))
    if not np.array_equal(result['retained_positions'], expected):
        raise RuntimeError('Allocation inference removed prediction observations after A support '
                           'screening. Check missing values and prediction preparation.')
    identifiers = result['retained_ids']
    if identifiers is None or not np.array_equal(identifiers[id_name].to_numpy(),
                                                 data_df[id_name].to_numpy()):
        raise RuntimeError('Allocation inference changed prediction identifiers or their order.')


def allocation_summary(result: dict[str, Any], outcome_name: str) -> pd.DataFrame:
    """Format jointly estimated policy levels and differences, preserving covariance."""
    values = result['alloc_df'].T.rename(columns={'est': 'welfare', 'var': 'variance'})
    values.index = values.index.str.removeprefix(outcome_name + '_')
    values['se'] = np.sqrt(values['variance'].where(values['variance'] >= 0))
    values.index.name = 'Policy or comparison'
    return values.loc[:, ['welfare', 'se', 'variance']]


def allocate_sample_sizes(total_sample_size: int,
                          sample_shares: tuple[float, float, float, float, float],
                          no_treatments: int = 2,
                          ) -> tuple[int, int, int, int, int]:
    """Convert A/B/C/D/E shares to integer counts while retaining the requested total.

    A-D must have positive shares; E may be omitted by assigning it zero.
    Round down first and give remaining observations to the largest fractional
    remainders, resolving ties in A/B/C/D/E order. Very small active samples are
    rejected here; sufficient treatment variation is also checked during fitting.
    """
    if (isinstance(total_sample_size, (bool, np.bool_))
            or not isinstance(total_sample_size, (int, np.integer)) or total_sample_size <= 0):
        raise ValueError('total_sample_size must be a positive integer.')
    if (isinstance(no_treatments, (bool, np.bool_))
            or not isinstance(no_treatments, (int, np.integer)) or no_treatments < 2):
        raise ValueError('no_treatments must be an integer of at least two.')
    shares = np.asarray(sample_shares, dtype=float)
    if (shares.shape != (5,) or not np.isfinite(shares).all() or (shares < 0).any()
            or (shares[:4] <= 0).any() or not np.isclose(shares.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError('sample_shares must contain five finite shares summing to one; '
                         'A-D must be positive and E may be zero.')

    # Normalising within the accepted numerical tolerance prevents rounding drift.
    # Largest-remainder allocation keeps both the total and a zero share for E exact.
    requested = int(total_sample_size) * shares / shares.sum()
    sizes = np.floor(requested).astype(int)
    remaining = int(total_sample_size) - int(sizes.sum())
    priority = np.argsort(-(requested - sizes), kind='stable')
    sizes[priority[:remaining]] += 1
    minimum = np.array([no_treatments, 2, no_treatments + 1, 2,
                        no_treatments + 1 if shares[4] > 0 else 0])
    if np.any(sizes < minimum):
        raise ValueError('The allocated samples are too small for the treatment count and '
                         'independent training/prediction parts. Increase the total or shares.')
    return int(sizes[0]), int(sizes[1]), int(sizes[2]), int(sizes[3]), int(sizes[4])


def learn_scores_and_support(samples: dict[str, pd.DataFrame], *, counts: pd.DataFrame,
                             output_path: Path, var_y_name: _VariableNames,
                             var_d_name: _VariableNames, var_id_name: _VariableNames,
                             var_x_name_ord: _VariableNames | None = (),
                             var_x_name_unord: _VariableNames | None = (),
                             forest_kwargs: dict[str, Any] | None = None,
                             ) -> tuple[ModifiedCausalForest, tuple[int, ...]]:
    """Fit A's forest and apply its covariate-only support rule to all later samples.

    Update samples B-E and their support counts in place. An omitted E is left
    empty and never passed to a predictor. With cs_type=0, retain all samples without
    support prediction. Return A's forest and treatment codes. forest_kwargs forwards
    constructor options through make_forest without changing the supplied dictionary.
    """
    # 2. Learn scores on A. The same A-trained support gate is applied to every later sample.
    # Propensity forests are needed for MCF's default support check, not to evaluate human welfare.
    d_name = _single_variable_name(var_d_name, 'var_d_name')
    all_treatments = np.concatenate([frame[d_name].to_numpy() for frame in samples.values()])
    expected = tuple(int(value) for value in np.unique(all_treatments))
    forest_a = make_forest(output_path / 'mcf_A', var_y_name=var_y_name,
                           var_d_name=var_d_name, var_id_name=var_id_name,
                           var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord,
                           forest_kwargs=forest_kwargs)
    _require_original_outcomes(forest_a)
    train_a = forest_a.train(samples['A'])
    treatments = tuple(int(value) for value in forest_a.gen_cfg.d_values)
    if len(treatments) < 2 or treatments != expected:
        raise RuntimeError('A training must retain every treatment observed in the full data. '
                           'Increase A or address treatment-specific data/support losses.')
    eligible = forest_a.report['cs_t_obs_eligible']
    holdout = forest_a.report['cs_t_obs_holdout']
    counts['other pre-screen exclusions'] = 0
    counts['propensity holdout'] = 0
    counts['eligible for support'] = counts['assigned']
    counts.loc['A', 'other pre-screen exclusions'] = (counts.loc['A', 'assigned']
                                                   - eligible - holdout)
    counts.loc['A', 'propensity holdout'] = holdout
    counts.loc['A', 'eligible for support'] = eligible
    counts.loc['A', 'on support'] = forest_a.report['cs_t_obs_remain']
    for label in 'BCDE':
        if label == 'E' and counts.loc[label, 'assigned'] == 0:
            counts.loc[label, 'on support'] = 0
            continue
        if forest_a.cs_cfg.type_ != 0:
            features = prediction_features(samples[label], var_id_name=var_id_name,
                                           var_x_name_ord=var_x_name_ord,
                                           var_x_name_unord=var_x_name_unord)
            _, keep = predict_assignment_probabilities(forest_a, features)
            samples[label] = samples[label].loc[keep].reset_index(drop=True)
        counts.loc[label, 'on support'] = len(samples[label])
        if samples[label].empty:
            raise RuntimeError(f'Sample {label} is empty after A common-support screening.')
    counts['off support'] = counts['eligible for support'] - counts['on support']
    counts['forest training'] = 0
    counts.loc['A', 'forest training'] = len(train_a['tree_df']) + len(train_a['fill_y_df'])

    return forest_a, treatments


def learn_policy(forest_a: ModifiedCausalForest, *, b_data: pd.DataFrame,
                 treatments: tuple[int, ...], output_path: Path,
                 var_id_name: _VariableNames, var_d_name: _VariableNames,
                 policy_x_name_ord: _VariableNames | None,
                 policy_x_name_unord: _VariableNames | None,
                 var_x_name_ord: _VariableNames | None = (),
                 var_x_name_unord: _VariableNames | None = (),
                 policy_kwargs: dict[str, Any] | None = None,
                 fallback_options: str | tuple[str, ...] | list[str] = (
                     'human_majority', 'human_probabilistic'),
                 ) -> tuple[OptimalPolicy, pd.DataFrame, dict[int, int]]:
    """Learn B's policy tree and the selected historical modal fallback, if requested.

    A provides out-of-sample scores for B. The returned region metadata and modal
    rule depend only on A/B and are subsequently reused unchanged in C/D/E.
    policy_kwargs supplies OptimalPolicy constructor options; supplied values
    override defaults, including the two tree-stage depths (2 and 2).
    The var_x_name_* arguments supply A's prediction inputs;
    policy_x_name_* explicitly selects decision variables as a subset of them.
    Treatment, identifier and decision-variable keywords must agree with the explicit
    arguments. A supplied var_polscore_name must keep the A-generated score names
    and order, which define treatment codes. Regional certification requires
    gen_method='policy_tree' (the default here) or 'policy tree old'.
    Compute B's regional modes only when fallback_options contains 'human_majority'; otherwise
    return an empty modal dictionary and omit human_mode from the region metadata.
    """
    fallback_options = normalize_fallback_options(fallback_options)
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    d_name = _single_variable_name(var_d_name, 'var_d_name')
    check_policy_variables(var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord,
                           policy_x_name_ord=policy_x_name_ord,
                           policy_x_name_unord=policy_x_name_unord)
    policy_ord = _variable_names(policy_x_name_ord, 'policy_x_name_ord')
    policy_unord = _variable_names(policy_x_name_unord, 'policy_x_name_unord')
    options = {'var_d_name': d_name, 'var_id_name': id_name,
               'var_x_name_ord': policy_ord, 'var_x_name_unord': policy_unord,
               'gen_method': 'policy_tree', 'pt_depth_tree_1': 2, 'pt_depth_tree_2': 2,
               'gen_outpath': output_path / 'optimal_policy'}
    if policy_kwargs is not None:
        options.update(policy_kwargs)
    _check_variable_roles(options, var_d_name=d_name, var_id_name=id_name)
    for keyword, expected in (('var_x_name_ord', policy_ord), ('var_x_name_unord', policy_unord)):
        if _variable_names(options[keyword], keyword) != expected:
            raise ValueError(f'{keyword} in policy_kwargs conflicts with its explicit '
                             'policy_x_name_* argument. Select decision variables in those '
                             'explicit arguments consistently.')
    if options['gen_method'] not in ('policy_tree', 'policy tree old'):
        raise ValueError('Regional certification requires gen_method=\'policy_tree\' or '
                         '\'policy tree old\' so that the learned rule has identifiable regions.')
    _require_original_outcomes(forest_a)
    # 3. B learns the AI policy and any requested modal fallback; C/D/E do not select either.
    features = prediction_features(b_data, var_id_name=id_name,
                                   var_x_name_ord=var_x_name_ord,
                                   var_x_name_unord=var_x_name_unord)
    scores = forest_a.predict(features)
    score_key = 'names_y_pot_uncenter' if forest_a.lc_cfg.yes else 'names_y_pot'
    score_names = scores['iate_names_dic'][0][score_key]
    score_rows = scores['iate_data_df'].set_index(id_name, verify_integrity=True)
    b_data = b_data.set_index(id_name, verify_integrity=True)
    if set(score_rows.index) != set(b_data.index):
        raise RuntimeError('Policy-score prediction changed B after the fixed support screening.')
    b_data[score_names] = score_rows.loc[b_data.index, score_names]
    b_data = b_data.reset_index()

    # Policy variables may be a user-selected subset of the observed covariates.
    # Keep the learned score order aligned with treatment codes 0 to K-1.
    options.setdefault('var_polscore_name', score_names)
    supplied_scores = options['var_polscore_name']
    if (not isinstance(supplied_scores, (list, tuple))
            or any(not isinstance(name, str) for name in supplied_scores)
            or [name.casefold() for name in supplied_scores]
            != [name.casefold() for name in score_names]):
        raise ValueError('var_polscore_name must retain the A-generated score names and order. '
                         'Their order defines the treatment codes used for certification.')
    policy = OptimalPolicy(**options)
    solved, b_data = policy.solve(b_data, data_title='B: policy learning')
    policy.evaluate(solved['allocation_df'], b_data, data_title='B: training scores only')
    b_regions = policy.predict_regions(b_data)
    metadata = b_regions['regions'].set_index('region_id', verify_integrity=True)
    modal = {}
    if 'human_majority' in fallback_options:
        modal = human_modal_treatments(b_regions['region_df']['region_id'], b_data[d_name],
                                       treatments)
        if any(region not in modal for region in metadata.index):
            raise RuntimeError('A fitted region has no B observations for its modal '
                               'human treatment.')
        metadata['human_mode'] = pd.Series(modal)
    metadata = metadata.rename(columns={'n_obs': 'n_b', 'treatment': 'ai_treatment'})

    return policy, metadata, modal


def prepare_inference_samples(samples: dict[str, pd.DataFrame], *, counts: pd.DataFrame,
                              split_ids: dict[str, NDArray[Any]], forest_training_share: float,
                              treatments: tuple[int, ...], var_id_name: _VariableNames,
                              ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Split supported C and optional E into independent training and prediction parts.

    Rows are already randomly ordered by split_samples, so slicing introduces
    no further randomisation. forest_training_share is the fraction of EACH supported
    C/E sample used to fit its forest; the remainder supplies independent prediction rows.
    MCF honesty operates separately within each training part. Update split_ids in place
    and return the four parts plus an integer-valued count table. Empty E parts record
    an omitted evaluation.
    """
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    if not np.isfinite(forest_training_share) or not 0 < forest_training_share < 1:
        raise ValueError('forest_training_share must be finite and strictly between zero and one.')
    if len(treatments) < 2:
        raise ValueError('At least two fitted treatment states are required.')
    counts = counts.copy()
    if 'forest training' not in counts:
        # Earlier workflow tables stored A's construction and filling count under 'on support'.
        counts['forest training'] = 0
        counts.loc['A', 'forest training'] = counts.loc['A', 'on support']
    counts['prediction or rule learning'] = counts['on support']
    counts.loc['A', 'prediction or rule learning'] = 0
    parts = {}
    for label in 'CE':
        sample = samples[label]
        train_size = int(len(sample) * forest_training_share)
        if (label != 'E' or counts.loc['E', 'assigned'] > 0) and (
                train_size < len(treatments) or train_size >= len(sample)):
            raise ValueError(f'Sample {label} has too few supported observations for '
                             'all treatment states and a separate prediction part.')
        parts[label + '_train'] = sample.iloc[:train_size].copy()
        parts[label + '_predict'] = sample.iloc[train_size:].reset_index(drop=True)
        counts.loc[label, ['forest training', 'prediction or rule learning']] = (
            train_size, len(sample) - train_size)
        for suffix in ('_train', '_predict'):
            split_ids[label + suffix] = parts[label + suffix][id_name].to_numpy().copy()
    return parts, counts.astype(int)


def certify_regions(policy: OptimalPolicy, *, metadata: pd.DataFrame,
                    c_train: pd.DataFrame, c_predict: pd.DataFrame, d_data: pd.DataFrame,
                    treatments: tuple[int, ...], output_path: Path, cutoff: float,
                    var_y_name: _VariableNames, var_d_name: _VariableNames,
                    var_id_name: _VariableNames, var_x_name_ord: _VariableNames | None = (),
                    var_x_name_unord: _VariableNames | None = (),
                    forest_kwargs: dict[str, Any] | None = None,
                    ) -> tuple[ModifiedCausalForest, pd.DataFrame]:
    """Compare C's regional AI welfare with D's independent observed human means.

    Target the mean gain in each population region retained by A's support rule, conditional
    on the learned policy and partition. C training, C prediction and D must contain independent
    observations from the same supported population. C prediction uncertainty uses original-scale
    fitted outcomes under the AI treatment, including variation in covariates within the region.
    D supplies outcomes under actual human assignments. This is a first-order variance estimate.
    The training component retains the forest approximation and treats local centering as fitted.
    Fit one C forest and reuse it across regions. The returned table retains all
    B-defined regions, including those with unavailable certification inference.
    forest_kwargs forwards constructor options; C requires cs_type=0.
    """
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('The certification cutoff must be finite and nonnegative.')
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    y_name = _single_variable_name(var_y_name, 'var_y_name')
    _require_observed_outcomes(d_data, y_name)
    sample_ids = pd.concat([frame[id_name] for frame in (c_train, c_predict, d_data)],
                           ignore_index=True)
    if sample_ids.isna().any() or not sample_ids.is_unique:
        raise ValueError('Regional certification requires distinct, nonmissing observation IDs '
                         'within and across C training, C prediction and D.')

    # C's training part fits the forest; independent prediction covariates define regional AI means.
    # D outcomes estimate the historical human benchmark without sharing C observations.
    forest_c = make_forest(output_path / 'mcf_C', var_y_name=var_y_name,
                           var_d_name=var_d_name, var_id_name=var_id_name,
                           var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord,
                           use_common_support=False, forest_kwargs=forest_kwargs)
    _require_original_outcomes(forest_c)
    if forest_c.p_cfg.cluster_std:
        raise NotImplementedError('Regional population certification requires independent C and D '
                                  'observations. Clustered target sampling is not supported.')
    forest_c.train(c_train)
    if tuple(forest_c.gen_cfg.d_values) != treatments:
        raise RuntimeError('C training must contain all treatment states in the same order as A.')
    c_policy = policy.predict_regions(c_predict)
    fitted = c_policy['regions'].set_index('region_id', verify_integrity=True)
    if (not metadata.index.is_unique or set(metadata.index) != set(fitted.index)
            or not np.array_equal(metadata['ai_treatment'],
                                  fitted.loc[metadata.index, 'treatment'])):
        raise ValueError('Regional metadata must match all fitted policy regions and treatments.')
    c_regions = c_policy['region_df']['region_id'].to_numpy()
    assigned_treatments = c_policy['region_df']['treatment'].to_numpy()
    d_regions = policy.predict_regions(d_data)['region_df']['region_id'].to_numpy()
    regional = metadata.copy()
    for column in ('ai_mean', 'ai_variance', 'ai_forest_variance', 'ai_prediction_variance',
                   'human_mean', 'human_variance'):
        regional[column] = np.nan
    regional['n_c'], regional['n_d'] = 0, 0
    for region in regional.index:
        in_c, in_d = c_regions == region, d_regions == region
        regional.loc[region, ['n_c', 'n_d']] = (int(in_c.sum()), int(in_d.sum()))
        human_y = d_data.loc[in_d, y_name]
        if len(human_y):
            regional.loc[region, 'human_mean'] = human_y.mean()
        if len(human_y) > 1:
            regional.loc[region, 'human_variance'] = human_y.var(ddof=1) / len(human_y)
        if not in_c.any():
            continue
        region_data = c_predict.loc[in_c].reset_index(drop=True)
        allocation = pd.DataFrame({'ai': assigned_treatments[in_c]})
        features = prediction_features(region_data, var_id_name=id_name,
                                       var_x_name_ord=var_x_name_ord,
                                       var_x_name_unord=var_x_name_unord)
        inference = forest_c.predict_different_allocations(features, allocation,
                                                           regional_prediction_variance=True)
        check_retained_rows(inference, region_data, id_name)
        values = inference['alloc_df'][forest_c.var_cfg.y_name[0] + '_ai']
        regional.loc[region, 'ai_mean'] = values['est']
        forest_var = values['var']
        prediction_var = inference['regional_prediction_variance']
        regional.loc[region, ['ai_forest_variance', 'ai_prediction_variance']] = (
            forest_var, prediction_var)
        if forest_var >= 0 and prediction_var >= 0:
            regional.loc[region, 'ai_variance'] = forest_var + prediction_var

    # C and D are independent conditional on A/B, so their estimated variances add.
    # Both regional samples require at least two rows to estimate their sampling variances.
    regional = regional_certification(regional, cutoff)
    regional.index.name = 'Region'
    return forest_c, regional


def evaluate_policies(policy: OptimalPolicy, *, regional: pd.DataFrame,
                      modal: dict[int, int], e_train: pd.DataFrame, e_predict: pd.DataFrame,
                      treatments: tuple[int, ...], output_path: Path, cutoff: float,
                      var_y_name: _VariableNames, var_d_name: _VariableNames,
                      var_id_name: _VariableNames, var_x_name_ord: _VariableNames | None = (),
                      var_x_name_unord: _VariableNames | None = (),
                      forest_kwargs: dict[str, Any] | None = None,
                      fallback_options: str | tuple[str, ...] | list[str] = (
                          'human_majority', 'human_probabilistic'),
                      ) -> dict[str, Any]:
    """Fit E's forest and jointly evaluate the selected hybrids and both benchmarks.

    Return the forest, raw allocation inference, welfare/SE table, realised
    treatment shares and descriptive quantities. Call only when E is requested.
    forest_kwargs forwards constructor options; E requires cs_type=0. Construct each
    selected fallback in its supplied order from the same AI rule and certificates.
    Omitted regions use the selected human fallback. Supply one boolean or numeric
    0/1 decision per listed region. Only majority-fallback regions need a modal treatment.
    Both AI and actual human assignment remain benchmarks. One selected fallback gives
    three policy values and three differences; both give four values and six differences.
    A single joint inference call preserves covariance, including between the hybrids.
    """
    fallback_options = normalize_fallback_options(fallback_options)
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    y_name = _single_variable_name(var_y_name, 'var_y_name')
    d_name = _single_variable_name(var_d_name, 'var_d_name')
    _require_observed_outcomes(e_predict, y_name)
    certified = regional['certified']
    if not certified.index.is_unique:
        raise ValueError('Certification requires one decision per region.')
    _integer_codes(certified.index.to_numpy(), 'certified region identifiers')
    if not certified.isin([False, True]).all():
        raise ValueError('Certification decisions must be boolean or numeric 0/1.')
    # Build each selected hybrid separately, in order, using the same fixed A-D decisions.
    # Neither hybrid changes the other; modal fallback is never a separate full modal policy.
    e_regions = policy.predict_regions(e_predict)['region_df']
    region_ids = e_regions['region_id']
    e_certified = certified.reindex(region_ids, fill_value=False).to_numpy(dtype=bool)
    ai = e_regions['treatment'].to_numpy(dtype=int)
    allocations = pd.DataFrame({'ai': ai})
    observed_masks = pd.DataFrame(index=allocations.index)
    for option in fallback_options:
        if option == 'human_majority':
            fallback_modes = region_ids.loc[~e_certified].map(modal)
            if not fallback_modes.isin(treatments).all():
                raise ValueError('Each majority-fallback region needs a valid modal treatment.')
            majority = ai.copy()
            majority[~e_certified] = fallback_modes.to_numpy(dtype=int)
            allocations['hybrid_human_majority'] = majority
        else:
            allocations['hybrid_human_probabilistic'] = ai
            observed_masks['hybrid_human_probabilistic'] = ~e_certified
    # True selects observed Y on that row. Actual human assignment always remains a benchmark.
    # Only the selected human-fallback hybrid needs a partial observed-outcome mask.
    observed_masks['human'] = True
    forest_e = make_forest(output_path / 'mcf_E', var_y_name=var_y_name,
                           var_d_name=var_d_name, var_id_name=var_id_name,
                           var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord,
                           use_common_support=False, forest_kwargs=forest_kwargs)
    _require_original_outcomes(forest_e)
    forest_e.train(e_train)
    if tuple(forest_e.gen_cfg.d_values) != treatments:
        raise RuntimeError('E training must contain all treatment states in the same order as A.')
    e_features = prediction_features(e_predict, var_id_name=id_name,
                                     var_x_name_ord=var_x_name_ord,
                                     var_x_name_unord=var_x_name_unord)
    evaluation = forest_e.predict_different_allocations(e_features,
                                                        allocations,
                                                        observed_outcomes=e_predict[[y_name]],
                                                        observed_policy_masks=observed_masks,
                                                       )
    check_retained_rows(evaluation, e_predict, id_name)
    welfare = allocation_summary(evaluation, forest_e.var_cfg.y_name[0])

    # Actual human decisions determine the realized treatment shares on fallback rows.
    realized = allocations.assign(human=e_predict[d_name].to_numpy())
    if 'human_probabilistic' in fallback_options:
        realized['hybrid_human_probabilistic'] = np.where(e_certified, ai, realized['human'])
    shares = pd.DataFrame(index=realized.columns, columns=treatments, dtype=float)
    for name in realized:
        shares.loc[name] = [(realized[name] == treatment).mean() for treatment in treatments]
    shares.columns = [f'Treatment {treatment}' for treatment in treatments]
    shares.index.name = 'Policy'
    descriptive = pd.DataFrame({'value': [len(e_predict), e_certified.mean(), cutoff]},
                               index=['E prediction observations', 'E certified share',
                                        'Certification cutoff'])
    descriptive.index.name = 'Quantity'

    allocation_analysis = describe_hybrid_allocations(
        e_predict, allocations=realized.set_axis(e_predict.index), certified=e_certified,
        treatments=treatments, fallback_options=fallback_options,
        var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord)
    return {'forest': forest_e, 'evaluation': evaluation, 'welfare': welfare,
            'shares': shares, 'descriptive': descriptive, 'fallback_options': fallback_options,
            'allocation_analysis': allocation_analysis}


def describe_hybrid_allocations(data_df: pd.DataFrame, *,
                                allocations: pd.DataFrame,
                                certified: NDArray[np.bool_],
                                treatments: tuple[int, ...],
                                fallback_options: tuple[str, ...],
                                var_x_name_ord: _VariableNames | None = (),
                                var_x_name_unord: _VariableNames | None = (),
                                ) -> dict[str, pd.DataFrame]:
    """Describe changes from AI to each realised hybrid on the same prediction rows.

    allocations must contain ``'ai'`` and ``'hybrid_'`` plus each selected fallback name.
    Supply realised treatment codes: the probabilistic hybrid uses observed D in
    non-certified regions, not the AI placeholders used for welfare inference.
    Data and allocations must have equal, unique indices in the same order.

    A switcher receives a different treatment under the hybrid than under AI.
    All switchers must be outside certified regions. Report treatment shares for
    non-certified observations and switchers, and transitions for all non-certified
    observations. The transition share denominator is the non-certified count.

    Covariates compare switchers with non-switchers within non-certified regions.
    Ordered variables have means and sample SDs; unordered variables have category
    shares. All counts are descriptive. No outcomes, policy scores, welfare or
    inferential standard errors enter these tables. An empty group's count is zero;
    its mean, SD and proportions are NaN. A single observation has an undefined SD.
    """
    if not isinstance(data_df, pd.DataFrame) or not isinstance(allocations, pd.DataFrame):
        raise TypeError('Data and allocations must be pandas DataFrames.')
    if (not data_df.index.is_unique or not allocations.index.is_unique
            or not data_df.index.equals(allocations.index)):
        raise ValueError('Data and allocations require matching unique indices in the same order.')
    if not allocations.columns.is_unique:
        raise ValueError('Allocation column names must be unique.')
    if (not isinstance(fallback_options, tuple) or not fallback_options
            or any(not isinstance(option, str)
                   or option not in ('human_majority', 'human_probabilistic')
                   for option in fallback_options)
            or len(set(fallback_options)) != len(fallback_options)):
        raise ValueError('Select distinct human_majority and/or human_probabilistic options.')
    required = ['ai', *('hybrid_' + option for option in fallback_options)]
    missing = [name for name in required if name not in allocations]
    if missing:
        raise ValueError(f'Missing realised allocation columns: {missing}.')
    flags = np.asarray(certified)
    if flags.ndim != 1 or flags.dtype.kind != 'b' or len(flags) != len(data_df):
        raise ValueError('certified must contain one boolean per prediction row.')
    values = _integer_codes(np.asarray(treatments), 'treatments')
    if len(values) == 0 or len(np.unique(values)) != len(values):
        raise ValueError('treatments must contain distinct treatment codes.')
    choices = {}
    for name in required:
        codes = _integer_codes(allocations[name].to_numpy(), name)
        if not np.isin(codes, values).all():
            raise ValueError(f'Allocation {name} contains an unknown treatment code.')
        choices[name] = codes
    if any(not isinstance(name, str) for name in data_df.columns):
        raise ValueError('Data column names must be strings.')
    data = data_df.rename(columns=str.casefold)
    if not data.columns.is_unique:
        raise ValueError('Data column names must be unique, ignoring case.')
    ordered = _variable_names(var_x_name_ord, 'var_x_name_ord')
    unordered = _variable_names(var_x_name_unord, 'var_x_name_unord')
    names = ordered + unordered
    if len(set(names)) != len(names):
        raise ValueError('Descriptive covariates must be distinct across both variable lists.')
    missing = [name for name in names if name not in data]
    if missing:
        raise ValueError(f'Missing descriptive covariates: {missing}.')
    for name in names:
        if data[name].isna().any():
            raise ValueError(f'Descriptive covariate {name} contains missing values.')
        if name in ordered and not pd.api.types.is_numeric_dtype(data[name]):
            raise ValueError(f'Ordered descriptive covariate {name} must be numeric.')
        if (pd.api.types.is_numeric_dtype(data[name])
                and not np.isfinite(data[name].to_numpy(dtype=float)).all()):
            raise ValueError(f'Descriptive covariate {name} contains nonfinite values.')

    noncertified = ~flags
    n_all, n_noncert = len(data), int(noncertified.sum())
    summary_rows, share_rows, transition_rows, ordered_rows, unordered_rows = [], [], [], [], []
    for option in fallback_options:
        name = 'hybrid_' + option
        hybrid = choices[name]
        switchers = hybrid != choices['ai']
        if np.any(switchers & flags):
            raise ValueError(f'{name} changes the AI treatment in a certified region.')
        unchanged = noncertified & ~switchers
        n_switch, n_unchanged = int(switchers.sum()), int(unchanged.sum())
        summary_rows.append({'policy': name, 'n_all': n_all, 'n_noncert': n_noncert,
                             'n_switchers': n_switch,
                             'share_all': n_switch / n_all if n_all else np.nan,
                             'share_noncert': n_switch / n_noncert if n_noncert else np.nan})
        for group, mask in (('Non-certified', noncertified), ('Switchers', switchers)):
            n_group = int(mask.sum())
            for rule, codes in (('AI', choices['ai']), ('Hybrid', hybrid)):
                for treatment in values:
                    count = int(np.sum(codes[mask] == treatment))
                    share_rows.append({'policy': name, 'group': group, 'rule': rule,
                                       'n': n_group, 'treatment': int(treatment), 'count': count,
                                       'share': count / n_group if n_group else np.nan})
        for ai_treatment in values:
            for hybrid_treatment in values:
                count = int(np.sum(noncertified & (choices['ai'] == ai_treatment)
                                   & (hybrid == hybrid_treatment)))
                transition_rows.append({'policy': name, 'ai_treatment': int(ai_treatment),
                                        'hybrid_treatment': int(hybrid_treatment), 'count': count,
                                        'share_noncert': (count / n_noncert
                                                           if n_noncert else np.nan)})
        for variable in ordered:
            numeric = data[variable].to_numpy(dtype=float)
            switched, stayed = numeric[switchers], numeric[unchanged]
            ordered_rows.append({'policy': name, 'variable': variable,
                                 'n_switch': n_switch,
                                 'mean_switch': float(switched.mean()) if n_switch else np.nan,
                                 'sd_switch': (float(switched.std(ddof=1))
                                                if n_switch > 1 else np.nan),
                                 'n_unchanged': n_unchanged,
                                 'mean_unchanged': float(stayed.mean()) if n_unchanged else np.nan,
                                 'sd_unchanged': (float(stayed.std(ddof=1))
                                                  if n_unchanged > 1 else np.nan)})
        for variable in unordered:
            categories = pd.unique(data[variable])
            categories = (sorted(categories) if pd.api.types.is_numeric_dtype(data[variable])
                          else sorted(categories, key=str))
            for category in categories:
                equals = data[variable].eq(category).to_numpy(dtype=bool)
                count_switch = int(np.sum(equals & switchers))
                count_unchanged = int(np.sum(equals & unchanged))
                unordered_rows.append({'policy': name, 'variable': variable, 'category': category,
                                       'n_switch': n_switch,
                                       'share_switch': (count_switch / n_switch
                                                        if n_switch else np.nan),
                                       'n_unchanged': n_unchanged,
                                       'share_unchanged': (count_unchanged / n_unchanged
                                                           if n_unchanged else np.nan)})
    return {
        'summary': pd.DataFrame(summary_rows).set_index('policy'),
        'shares': pd.DataFrame(share_rows, columns=('policy', 'group', 'rule', 'n', 'treatment',
                                                  'count', 'share')),
        'transitions': pd.DataFrame(transition_rows, columns=('policy', 'ai_treatment',
                                                            'hybrid_treatment', 'count',
                                                            'share_noncert')),
        'covariates_ordered': pd.DataFrame(ordered_rows, columns=(
            'policy', 'variable', 'n_switch', 'mean_switch', 'sd_switch', 'n_unchanged',
            'mean_unchanged', 'sd_unchanged')),
        'covariates_unordered': pd.DataFrame(unordered_rows, columns=(
            'policy', 'variable', 'category', 'n_switch', 'share_switch', 'n_unchanged',
            'share_unchanged')),
        }


def save_results(*, forest_a: ModifiedCausalForest, forest_c: ModifiedCausalForest,
                 policy: OptimalPolicy, regional: pd.DataFrame, counts: pd.DataFrame,
                 evaluation: dict[str, Any] | None, output_path: Path, cutoff: float,
                 fallback_options: str | tuple[str, ...] | list[str] = (
                     'human_majority', 'human_probabilistic'),
                 ) -> Path:
    """Report A's forest, certified policy trees and independent E policy comparisons.

    The standard MCF section describes A and its B score predictions only. Annotate
    a report-only copy of the policy; do not change the fitted tree, certificates or
    live report history. Certification and selected hybrid figures follow policy
    learning. The final section explains the workflow before presenting E welfare.
    All added tables are also printed to TXT and saved as CSV where applicable.
    With evaluation=None, retain A and C/D reporting but omit E allocation analyses.
    """
    fallback_options = normalize_fallback_options(fallback_options)
    if evaluation is not None:
        evaluated_options = normalize_fallback_options(evaluation.get('fallback_options',
                                                                      fallback_options))
        if evaluated_options != fallback_options:
            raise ValueError('The report fallback_options must match evaluated options and order.')
    output_path.mkdir(parents=True, exist_ok=True)
    forest_e = None if evaluation is None else evaluation['forest']
    presentation = prepare_certified_policy_report(
        policy, regional=regional, fallback_options=fallback_options,
        output_path=output_path, cutoff=cutoff)
    leaves = presentation['leaf_table']
    scope_note = (
        'SCOPE OF THIS MCF SECTION: only the forest trained on sample A and its policy-score '
        'predictions for sample B are described here. All forest characteristics, training '
        'sample sizes and common-support settings in this section refer to A. '
        'The separate C forest supplies regional AI welfare for certification against D; '
        'the optional E forest supplies final policy evaluation. These results appear after '
        'the optimal-policy section.')
    if forest_a.gen_cfg.iate_eff:
        scope_note += (' A uses efficient IATE policy scores: the construction and filling '
                       'samples exchange roles and predictions from both rounds are averaged.')
    if not forest_a.p_cfg.iate_se:
        scope_note += (' Individual IATE standard errors are not requested; this does not '
                       'disable regional or policy-welfare inference.')
    support_text = (
        'A learns the common-support rule, which is then applied to B, C, D and any E. '
        'C/E use cs_type=0 because their input samples have already passed A screening; '
        'they do not define a new support population.'
        if forest_a.cs_cfg.type_ else
        'A common-support screening is disabled (cs_type=0). No sample is restricted by '
        'an estimated support rule.')
    scope_note += ' ' + support_text

    # Explain the distinct roles of training, regional certification and final evaluation.
    # Read fitted settings rather than assuming that the example defaults were retained.
    settings = pd.DataFrame({'Method and role': {
        'MCF section': 'Forest A only; its predictions on B are used to learn the AI rule.',
        'A: policy scores': (
            'Efficient IATE potential-outcome scores; two honest rounds are averaged.'
            if forest_a.gen_cfg.iate_eff else
            'Ordinary IATE potential-outcome scores from A.'),
        'Common support': support_text,
        'B: AI policy': ('Policy tree learned from A scores on B. Its regions are fixed '
                         'before certification and evaluation.'),
        'C: regional AI welfare': (
            'Target the regional population retained by A, conditional on the learned policy. '
            'First-order uncertainty adds conditional forest variance and variation from C '
            'prediction covariates. Delete-group replicates reapply pooled clipping and bias '
            'adjustment when active. Include restored local-centering levels in C sampling.'),
        'D: human benchmark': ('Observed outcomes under actual human assignment in the same '
                               'supported region. D, C training and C prediction consist of '
                               'independent observations. D variance is the sample outcome '
                               'variance divided by its regional count.'),
        'Regional certification': (
            f'Certify when gain - {cutoff:g} * SE > 0. Gain is C AI welfare minus D human '
            'welfare; independent C/D mean variances are added. Decisions are pointwise.'),
        'Unavailable certification': ('Insufficient observations or unavailable inference '
                                      'imply human fallback, not a certificate.'),
        'Selected fallback options': ', '.join(fallback_options),
        'human_majority': ('B regional modal treatment outside certified regions; smallest '
                           'treatment code breaks ties.' if 'human_majority' in fallback_options
                           else 'Not selected.'),
        'human_probabilistic': ('Retain actual human decisions outside certified regions; '
                                'evaluate their observed outcomes.'
                                if 'human_probabilistic' in fallback_options else 'Not selected.'),
        'E: final evaluation': ('Independent E forest and E prediction rows. Evaluate AI, '
                                'humans and selected hybrids jointly.'
                                if evaluation is not None else
                                'Not requested (sample E share = 0).'),
        'Hybrid switchers': ('A switcher receives a different treatment under a hybrid than '
                             'under AI alone. Such switches can occur only outside certified '
                             'regions. Descriptions use E prediction observations.'
                             if evaluation is not None else
                             'Not requested (sample E share = 0).'),
        'Decision variables': ', '.join(policy.var_x_type),
        'Training and prediction sizes': ('See the separate A-E sample-allocation table; '
                                          'each forest has its own training observations.'),
        }})
    settings.index.name = 'Step or setting'
    notes = (
        'The certificates compare the AI rule with the observed human mechanism in D. '
        'They do not provide simultaneous error control or certify the majority fallback. '
        'E welfare uses aggregated forest weights for modelled assignments and observed Y '
        'for retained human decisions. Joint contrasts account for shared weights and '
        'observed outcomes. Local-centering levels are restored for modelled contributions. '
        'E SEs retain the MCF approximation: no separate uncertainty for local-centering '
        'estimation or prediction covariates. Observed-outcome contributions use centered '
        'local-centering residuals with HC1; without local centering, sample-centered outcomes '
        'also contain conditional-mean variation.')
    if evaluation is None:
        notes = ('Only C/D certification is reported. E evaluation and switcher analysis '
                 'were not requested. The cutoff is applied separately to each region, '
                 'without simultaneous error control. Regional welfare refers to the population '
                 'retained by A. Independent C prediction covariates and D outcomes both '
                 'contribute sampling variation in addition to conditional forest uncertainty.')

    regional_output = (regional.copy() if 'human_majority' in fallback_options else
                       regional.drop(columns='human_mode', errors='ignore').copy())
    # Display why a certificate did or did not pass, including an unsuccessful significance test.
    # The original certification decisions and numerical result tables remain unchanged.
    display_regions = regional_output.copy()
    reasons = leaves.set_index('region_id')['reason']
    display_regions['reason'] = reasons.reindex(display_regions.index)
    display_regions['reason'] = display_regions['reason'].replace({
        'The lower confidence bound is positive.': 'Positive lower bound',
        'The estimated AI gain is nonpositive.': 'Nonpositive gain',
        'The estimated gain is positive, but the lower confidence bound is not positive.':
            'Lower bound not positive'})
    leaf_names = leaves.reset_index().set_index('region_id')['Leaf']
    display_regions.index = pd.Index(leaf_names.reindex(display_regions.index), name='Leaf')
    region_columns = ['ai_treatment']
    if 'human_majority' in fallback_options:
        region_columns.append('human_mode')
    region_columns.extend(['n_b', 'n_c', 'n_d', 'ai_mean', 'human_mean'])
    action_table = leaves[['ai_treatment', 'status']].copy()
    for option in fallback_options:
        action_table[option] = [
            f'AI {int(row.ai_treatment)}' if row.certified else
            f'Majority {int(regional.loc[row.region_id, "human_mode"])}'
            if option == 'human_majority' else 'Human decision'
            for row in leaves.itertuples()]
    certification_tables = [
        ('Sample allocation and common support', counts,
         'Eligible rows exclude A propensity holdouts and earlier reductions such as feature '
         'selection or a training-size cap. On support plus off support equals eligible. '
         'With screening disabled, all eligible rows count as on support. A forest training '
         'counts construction and filling rows after any additional local-centering holdout. '
         'C/E training and prediction counts describe their independent sample splits.'),
        ('Certified policy tree: actions by leaf', action_table,
         'Leaf labels match the figures. Every hybrid keeps the AI action in certified '
         'regions; its selected human fallback applies in the remaining regions. Full '
         'rules appear in the tree descriptions and certified_tree_leaves.csv.'),
        ('Regional sample sizes and welfare', display_regions[region_columns],
         'B learns the policy. C estimates population AI welfare and D supplies observed human '
         'outcomes. Both regional samples require at least two observations for certification.'),
        ('Regional certification evidence',
         display_regions[['gain', 'se', 'lower_bound', 'status', 'reason']],
         f'Lower bound = C AI mean - D human mean - {cutoff:g} * SE. A positive lower '
         'bound certifies the leaf. The reason column explains each decision.')]
    sections = [{'title': 'Regional certification and hybrid policy trees',
                 'text': presentation['method_text'], 'color': 'blue',
                 'tables': certification_tables}]
    for title, figure, note in presentation['hybrid_figures']:
        sections.append({'title': title, 'text': note, 'color': 'blue', 'figures': [figure]})
    if evaluation is not None:
        analysis = evaluation['allocation_analysis']
        allocation_tables = [
            ('Treatment shares on E', evaluation['shares'],
             'Shares of all retained E prediction observations. Human-probabilistic fallback '
             'shares use actual observed treatments in non-certified regions.'),
            ('Hybrid switchers relative to AI', analysis['summary'],
             'Switcher = hybrid treatment differs from AI treatment. Counts in certified '
             'regions are zero by construction. Denominators are stated in the table.'),
            ('Treatment shares outside certified regions and among switchers', analysis['shares'],
             'Shares use the indicated group count, n. Empty groups have unavailable shares.'),
            ('Treatment transitions outside certified regions', analysis['transitions'],
             'Rows show AI-to-hybrid treatment counts among non-certified E observations. '
             'Off-diagonal entries are switchers; diagonal entries retain the AI treatment.'),
            ('Ordered covariates of switchers and non-switchers', analysis['covariates_ordered'],
             'Means and sample standard deviations within the non-certified population only. '
             'These are descriptive associations, not estimated treatment effects.'),
            ('Unordered covariates of switchers and non-switchers',
             analysis['covariates_unordered'],
             'Category shares within each indicated non-certified group; integer category '
             'codes are not averaged. Empty groups have unavailable shares.')]
        sections.append({'title': 'Allocation analysis of the hybrid policies on E',
                         'text': 'All comparisons in this section use the unrestricted AI rule '
                                 'as the reference allocation. Certified-region assignments '
                                 'are identical under AI and every hybrid.',
                         'color': 'blue', 'tables': allocation_tables})
    final_tables = [('Methods used for certification and policy evaluation', settings, None)]
    if evaluation is not None:
        final_tables.extend([
            ('Final E welfare and policy differences', evaluation['welfare'],
             'Contrasts are first policy minus second policy; SEs use their joint covariance.'),
            ('Final E descriptive quantities', evaluation['descriptive'],
             'E quantities refer to retained prediction observations, not forest training rows.')])
    sections.append({'title': 'Methods and final policy evaluation', 'text': notes,
                     'color': 'green', 'tables': final_tables})

    for section in sections:
        for fitted in (forest_a, forest_c, forest_e, policy):
            if fitted is not None:
                print_mcf(fitted.gen_cfg, '\n' + section['title'] + '\n' + section['text'],
                          summary=True)
        for title, table, note in section.get('tables', []):
            formatted = table.to_string(float_format='{:.6f}'.format)
            text = f'\n{title}\n{formatted}\n' + (note or '') + '\n'
            for fitted in (forest_a, forest_c, forest_e, policy):
                if fitted is not None:
                    print_mcf(fitted.gen_cfg, text, summary=True)
        section['tables'] = [(title, table.round(6), note)
                             for title, table, note in section.get('tables', [])]
    regional_output.to_csv(output_path / 'regional_certification.csv')
    leaves.to_csv(output_path / 'certified_tree_leaves.csv')
    settings.to_csv(output_path / 'workflow_methods.csv')
    if evaluation is not None:
        evaluation['welfare'].to_csv(output_path / 'evaluation_welfare.csv')
        evaluation['shares'].to_csv(output_path / 'treatment_shares.csv')
        for key, table in evaluation['allocation_analysis'].items():
            table.to_csv(output_path / f'hybrid_allocation_{key}.csv')
    counts.to_csv(output_path / 'sample_counts.csv')
    report = McfOptPolReport(mcf=forest_a, mcf_note=scope_note,
                             optpol=presentation['report_policy'], additional_sections=sections,
                             outputpath=output_path, outputfile='Report_trustworthy_regions')
    return report.report()


def split_samples(data_df: pd.DataFrame, *,
                  sample_shares: tuple[float, float, float, float, float],
                  var_y_name: _VariableNames, var_d_name: _VariableNames,
                  policy_x_name_ord: _VariableNames | None,
                  policy_x_name_unord: _VariableNames | None,
                  var_id_name: _VariableNames, var_x_name_ord: _VariableNames | None = (),
                  var_x_name_unord: _VariableNames | None = (), seed: int = 42,
                  ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, NDArray[Any]]]:
    """Partition observed empirical or simulated data once into disjoint A/B/C/D/E samples.

    Supply the outcome, treatment, identifier, confounders and policy decision variables
    as explicit keyword arguments. Decision variables must form a nonempty subset of
    the forest variables; this is checked before the split. Single variables accept a
    string or a one-element sequence; features accept a string, list or tuple. Names
    and columns are matched without case sensitivity.
    Only the specified observed columns are retained. Caller inputs are not modified.
    The current workflow handles one fully observed numeric outcome and K ordinary
    treatments coded 0 to K-1, as required by OptimalPolicy. Treatment versions are
    not supported. Missing or nonfinite outcomes are rejected without dropping rows.

    Return sample frames, assigned counts and original split IDs.
    A-D require positive shares; E may have zero share. All shares sum to one.
    """
    check_policy_variables(var_x_name_ord=var_x_name_ord, var_x_name_unord=var_x_name_unord,
                           policy_x_name_ord=policy_x_name_ord,
                           policy_x_name_unord=policy_x_name_unord)
    if any(not isinstance(name, str) for name in data_df.columns):
        raise ValueError('DataFrame column names must be strings.')
    data = data_df.rename(columns=str.casefold)
    if not data.columns.is_unique:
        raise ValueError('DataFrame column names must be unique, ignoring case.')
    id_name = _single_variable_name(var_id_name, 'var_id_name')
    y_name = _single_variable_name(var_y_name, 'var_y_name')
    d_name = _single_variable_name(var_d_name, 'var_d_name')
    observed = list(dict.fromkeys([id_name, y_name, d_name,
                                  *_variable_names(var_x_name_ord, 'var_x_name_ord'),
                                  *_variable_names(var_x_name_unord, 'var_x_name_unord')]))
    missing = [name for name in observed if name not in data]
    if missing:
        raise ValueError(f'Missing observed data columns: {missing}.')
    data = data.loc[:, observed].copy()
    if data[id_name].isna().any() or not data[id_name].is_unique:
        raise ValueError('Observation identifiers must be nonmissing and unique.')
    _require_observed_outcomes(data, y_name)
    treatments = np.unique(_integer_codes(data[d_name].to_numpy(), 'observed treatments'))
    if len(treatments) < 2 or not np.array_equal(treatments, np.arange(len(treatments))):
        raise ValueError('OptimalPolicy requires at least two treatments coded 0 to K-1. '
                         'Recode empirical treatment labels before splitting the data.')
    sample_sizes = allocate_sample_sizes(len(data), sample_shares, len(treatments))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    boundaries = np.cumsum((0, *sample_sizes))
    samples = {label: data.iloc[order[boundaries[i]:boundaries[i + 1]]].reset_index(drop=True)
               for i, label in enumerate('ABCDE')}
    split_ids = {label: frame[id_name].to_numpy().copy() for label, frame in samples.items()}
    counts = pd.DataFrame({'assigned': sample_sizes}, index=list('ABCDE'))
    counts.index.name = 'Sample'

    return samples, counts, split_ids
