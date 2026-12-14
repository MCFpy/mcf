"""Extract labelled statistical evidence from completed MCF and OptimalPolicy runs.

Author: Hugo Bodory

The supported design has ordinary discrete treatments. Prediction and evaluation retain their
original units. IATE distributions and score-based policy gains are descriptive. Inference for
MCF estimates uses the existing compute_inference routine.
"""

from collections.abc import Sequence
from copy import deepcopy
import math
import re
from typing import TYPE_CHECKING, Any, SupportsFloat
import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from mcf.mcf_estimation import compute_inference
from mcf.mcf_result_metadata import (
    ordinary_discrete_prediction, policy_metadata, prediction_metadata,
)

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.optpolicy_main import OptimalPolicy


def number(x: SupportsFloat | None) -> float | None:
    """Convert a finite numerical scalar to a Python float, preserving missingness."""
    if x is None:
        return None
    value = float(x)
    return value if math.isfinite(value) else None


def effect(value: SupportsFloat | None, se: SupportsFloat | None = None, *,
           variance: SupportsFloat | None = None, alpha: float = 0.05) -> dict[str, Any]:
    """Return an estimate, its SE and MCF's two-sided normal p-value.

    An explicit estimator variance takes precedence over the SE. A reported zero SE is retained
    with undefined inference, as in MCF 0.12. Missing or invalid uncertainty remains unavailable.
    """
    estimate = number(value)
    if variance is None:
        stderr = number(se)
        if stderr is not None and stderr < 0:
            stderr = None
    else:
        var = number(variance)
        stderr = math.sqrt(var) if var is not None and var >= 0 else None
    p_value = None
    if estimate is not None and stderr is not None and stderr > 0:
        # Standardize once. Squaring an already returned SE can underflow or overflow.
        _, _, p_values = compute_inference(np.array([estimate / stderr]), np.ones(1))
        p_value = number(p_values[0])
    significance = 'unknown'
    if p_value is not None:
        significance = 'significant' if p_value < alpha else 'not significant'
    return {'estimate': estimate, 'se': stderr, 'p_value': p_value, 'significance': significance}


def _labelled_rows(key: str, array: ArrayLike, ses: ArrayLike | None,
                   axes: Sequence[str], labels: Sequence[Sequence[Any]],
                   alpha: float) -> list[dict[str, Any]]:
    """Label every cell of one MCF estimand, after checking its axes and standard errors."""
    estimates = np.asarray(array, dtype=float)
    expected = tuple(len(axis) for axis in labels)
    if estimates.shape != expected:
        raise ValueError(f'{key}: estimate shape {estimates.shape} differs from metadata '
                         f'{expected}.')
    errors = None if ses is None else np.asarray(ses, dtype=float)
    if errors is not None and errors.shape != expected:
        raise ValueError(f'{key}: SE shape {errors.shape} differs from estimate shape {expected}.')

    treated_names = {'ATE': 'ATET', 'GATE': 'GATET', 'GATE_DIFF': 'GATET_DIFF'}
    rows = []
    for index in np.ndindex(estimates.shape):
        row = {name: axis[i] for name, axis, i in zip(axes, labels, index, strict=True)}
        row.update(effect(estimates[index], None if errors is None else errors[index], alpha=alpha))
        row['estimand'] = key
        if row.get('population', 'all') != 'all':
            row['estimand'] = treated_names.get(key, key)
        rows.append(row)
    return rows


def _population_labels(shape: tuple[int, ...], axis: int,
                       treatments: Sequence[Any]) -> list[str]:
    """Return MCF's overall and observed-treatment reference populations."""
    if axis >= len(shape):
        raise ValueError(f'Missing population dimension in estimate array with shape {shape}.')
    if shape[axis] == 1:
        return ['all']
    if shape[axis] != len(treatments) + 1:
        raise ValueError(f'Unexpected population dimension {shape[axis]} for {len(treatments)} '
                         'treatments.')
    return ['all', *(f'observed treatment {treatment}' for treatment in treatments)]


def extract_prediction(mcf: 'ModifiedCausalForest', results: dict[str, Any], *,
                       metadata: dict[str, Any] | None = None,
                       alpha: float = 0.05) -> dict[str, Any]:
    """Collect labelled effects and IATE distributions from a completed ordinary prediction.

    Explicit metadata override the snapshot saved with the result. A legacy result without a
    snapshot uses the fitted configuration when it is consistent with the prediction history.
    MCF orders pairs by the earlier treatment first and reports later minus earlier.
    """
    if results.get('effect_treatment_map') is not None:
        raise NotImplementedError('LLM interpretation does not support treatment-version results.')
    if 'iate_1st' in results or ('prediction_metadata' in results
                                 and results['prediction_metadata'] is None):
        raise NotImplementedError('LLM interpretation supports ordinary discrete treatments only.')
    reports = [entry for entry in mcf.report.get('predict_list', [])
               if entry.get('mcf_pred_results') is not None]
    matched = next((entry for entry in reversed(reports)
                    if entry['mcf_pred_results'] is results), None)
    notes = []
    source = 'caller snapshot'
    if metadata is None and 'prediction_metadata' in results:
        metadata = results['prediction_metadata']
        source = 'snapshot saved with prediction'
    if metadata is None:
        if not ordinary_discrete_prediction(mcf):
            raise NotImplementedError('LLM interpretation supports ordinary discrete '
                                      'treatments only.')
        if reports and reports[-1]['mcf_pred_results'] is not results:
            raise ValueError('Historical prediction requires its matching configuration snapshot. '
                             'Pass metadata captured after that prediction.')
        metadata = prediction_metadata(mcf)
        source = 'current MCF configuration'
        if matched is None:
            notes.append('Prediction identity unavailable in the report. The caller supplies the '
                         'matching forest configuration.')

    outcomes, treatments = list(metadata['outcomes']), list(metadata['treatments'])
    pairs = [[later, earlier] for i, earlier in enumerate(treatments)
             for later in treatments[i + 1:]]
    actual_pairs = results.get('ate_effect_list')
    if actual_pairs is not None and np.asarray(actual_pairs).tolist() != pairs:
        raise ValueError('Treatment comparisons differ from the ordinary MCF configuration.')

    provenance = {'outcomes': outcomes, 'treatments': treatments, 'configuration_source': source,
                  'notes': notes, 'weighted_estimation': metadata.get('weighted'),
                  'significance_level': alpha,
                  'inference_source': 'MCF compute_inference using returned uncertainty'}
    for key in ('fitted_outcomes', 'treatment_coding'):
        if key in metadata:
            provenance[key] = deepcopy(metadata[key])
    if results.get('prediction_sample_size') is not None:
        provenance['prediction_input_rows'] = int(results['prediction_sample_size'])
    if results.get('iate_eff') is not None:
        provenance['efficient_iate'] = bool(results['iate_eff'])
    if matched:
        cleaning = matched.get('prediction_obs')
        if isinstance(cleaning, (tuple, list)) and len(cleaning) == 2:
            provenance['rows_before_cleaning'], provenance['rows_dropped_in_cleaning'] = cleaning
        elif isinstance(cleaning, (int, float, np.number)):
            provenance['prediction_obs'] = number(cleaning)
        for key in ('cs_p_share_deleted', 'cs_p_obs_remain'):
            if isinstance(matched.get(key), (int, float, np.number)):
                provenance[key] = number(matched[key])

    effects, unavailable = [], []
    ate = results.get('ate')
    if ate is None:
        unavailable.append('ATE')
    else:
        populations = _population_labels(np.shape(ate), 1, treatments)
        effects.extend(_labelled_rows('ATE', ate, results.get('ate_se'),
                                      ('outcome', 'population', 'comparison'),
                                      (outcomes, populations, pairs), alpha))

    for base in ('gate', 'bgate', 'cbgate'):
        for key in (base, base + '_diff'):
            arrays = results.get(key)
            if arrays is None:
                unavailable.append(key)
                continue
            group_info = results.get('gate_names_values') or {}
            names, errors = group_info.get('z_names_list'), results.get(key + '_se')
            if (names is None or len(arrays) != len(names)
                    or (errors is not None and len(errors) != len(names))):
                raise ValueError(f'{key}: estimates, SEs and group-variable metadata must match.')
            for j, (name, array) in enumerate(zip(names, arrays, strict=True)):
                populations = _population_labels(np.shape(array), 2, treatments)
                values = list(group_info[name])
                rows = _labelled_rows(key.upper(), array, None if errors is None else errors[j],
                                      ('group_value', 'outcome', 'population', 'comparison'),
                                      (values, outcomes, populations, pairs), alpha)
                for row in rows:
                    row['group_variable'] = name
                    if key.endswith('_diff'):
                        if metadata['gates_minus_previous']:
                            row['reference'] = 'previous evaluation point'
                            if row['group_value'] == values[0]:
                                row.update(estimate=None, se=None, p_value=None,
                                           significance='unknown')
                        elif base == 'gate':
                            row['reference'] = 'corresponding population average effect'
                        else:
                            row['reference'] = ('average treatment effect in the balanced '
                                                'reference population')
                effects.extend(rows)

    for key in ('qiate', 'qiate_mmed', 'qiate_mopp'):
        array = results.get(key)
        if array is None:
            unavailable.append(key)
        else:
            effects.extend(_labelled_rows(key.upper(), array, results.get(key + '_se'),
                                          ('quantile', 'outcome', 'comparison'),
                                          (metadata['quantiles'], outcomes, pairs), alpha))

    output = {'effects': effects, 'iate_distributions': [], 'unavailable': unavailable,
              'prediction_metadata': provenance}
    if results.get('iate') is None:
        unavailable.append('IATE')
    else:
        # Axis 3 holds the IATE level, followed by its optional deviation from the ATE.
        estimates = np.asarray(results['iate'])
        if (estimates.ndim != 4 or estimates.shape[1:3] != (len(outcomes), len(pairs))
                or estimates.shape[3] < 1):
            raise ValueError(f'IATE: estimate shape {estimates.shape} differs from metadata.')
        for j, k in np.ndindex(estimates.shape[1:3]):
            vector = estimates[:, j, k, 0]
            values = vector[np.isfinite(vector)]
            row = {'outcome': outcomes[j], 'comparison': pairs[k], 'n': values.size}
            if values.size:
                row.update(mean=number(values.mean()), sd=number(values.std()),
                           positive_share=number((values > 0).mean()),
                           negative_share=number((values < 0).mean()))
                quantiles = np.quantile(values, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
                row.update(zip(('min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'),
                               map(number, quantiles), strict=True))
            output['iate_distributions'].append(row)
        output['iate_distribution_note'] = (
            'Unweighted distribution of finite estimated IATEs. Shares describe signs of '
            'estimates. Sampling uncertainty and sampling weights are excluded.')
    return output


def _cluster_means_match(data: pd.DataFrame, means: pd.DataFrame,
                         counts: dict[int, int]) -> bool:
    """Compare rounded, count-weighted cluster means to means from the prediction frame."""
    if (means.empty or not means.index.isin(data.columns).all() or not means.columns.is_unique
            or set(means.columns) != set(counts)):
        return False
    implied = np.average(means.to_numpy(dtype=float), axis=1,
                         weights=[counts[col] for col in means.columns])
    actual = data.loc[:, means.index].mean().to_numpy(dtype=float)
    return bool(np.allclose(implied, actual, atol=0.005001, rtol=0))


def match_analysis(mcf: 'ModifiedCausalForest', results: dict[str, Any]) -> dict[str, Any] | None:
    """Find one cluster table consistent with prediction counts and rounded effect means.

    If available, potential-outcome means provide an additional comparison. Matching aggregate
    summaries cannot establish row identity. Ambiguous or unverifiable matches are omitted.
    """
    data = results.get('iate_data_df')
    entries = [entry for entry in mcf.report.get('analyse_list', [])
               if entry.get('knn_table') is not None]
    if not entries:
        return None

    matches = []
    if data is not None:
        for entry in entries:
            table = entry['knn_table']
            counts = {int(i): int(n) for i, n in
                      re.findall(r'Cluster\s+(\d+):\s*(\d+)', table.get('obs_cluster_str', ''))}
            means = table.get('IATE_df')
            if (not counts or sum(counts.values()) != len(data)
                    or not isinstance(means, pd.DataFrame)
                    or not _cluster_means_match(data, means, counts)):
                continue
            potential = table.get('PotOutcomes_df')
            if isinstance(potential, pd.DataFrame) and potential.index.isin(data.columns).all():
                if not _cluster_means_match(data, potential, counts):
                    continue
            matches.append(entry)
    if len(matches) == 1:
        warnings.warn('Cluster counts and rounded means match. Pass analysis explicitly to '
                      'confirm sample identity.', stacklevel=2)
        return matches[0]
    warnings.warn('No unique cluster table matches this prediction. Supply analysis explicitly '
                  'to include a verified table.', stacklevel=2)
    return None


def extract_policy(optpol: 'OptimalPolicy', evaluation: dict[str, Any],
                   allocation_inference: dict[str, Any] | None = None, *,
                   alpha: float = 0.05, allocation_mcf: 'ModifiedCausalForest | None' = None,
                   allocation_matches: bool | None = None,
                   metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect descriptive score gains and separate MCF allocation estimates and contrasts.

    Only full-population alternatives are compared with the observed score benchmark. Switchers
    are specific to each rule. The variance in alloc_df describes an estimated policy value or a
    difference of values. Differing retained sample sizes rule out correspondence with evaluate().
    """
    if 'policy_metadata' in evaluation:
        if evaluation['policy_metadata'] is None:
            raise NotImplementedError('LLM interpretation supports ordinary discrete '
                                      'policies only.')
        if metadata is None:
            metadata = evaluation['policy_metadata']
    elif optpol.report.get('opt_versions') and (not metadata or 'treatment_order' not in metadata):
        raise NotImplementedError('LLM interpretation supports ordinary discrete policies only.')
    entries = evaluation['results_dic']
    history = optpol.report.get('evalu_list', [])
    # MCF 0.12 appends welfare importance as a third field. Older records have two fields.
    descriptions = [entry[0] for entry in history if entry[1] is entries]
    if metadata is None:
        if history and history[-1][1] is not entries:
            raise ValueError('Historical policy evaluation requires its matching policy metadata.')
        metadata = policy_metadata(optpol)

    rows = []
    for key, item in entries.items():
        row = {'allocation': key, 'n': item.get('number of observations'),
               'treatment_shares': item.get('treatment share'), 'gross_value': item.get(key),
               'net_value': item.get('welfare net of costs')}
        if key.startswith('All ') and 'All observed' in entries:
            observed = entries['All observed']
            benchmarks = (('gross', observed.get('All observed')),
                          ('net', observed.get('welfare net of costs')))
            for field, benchmark in benchmarks:
                value = row[field + '_value']
                if value is not None and benchmark is not None:
                    row[field + '_gain_vs_observed'] = number(value - benchmark)
        rows.append(row)

    contrasts, notes = [], []
    if allocation_inference is not None and allocation_inference.get('alloc_df') is not None:
        if allocation_mcf is not None and not ordinary_discrete_prediction(allocation_mcf):
            raise NotImplementedError('LLM interpretation supports ordinary discrete '
                                      'treatments only.')
        if (allocation_inference.get('allocation_treatment_map') is not None
                or allocation_inference.get('effect_treatment_map') is not None):
            raise NotImplementedError('LLM interpretation does not support version allocations.')
        frame = allocation_inference['alloc_df']
        if not frame.columns.is_unique or not frame.index.is_unique:
            raise ValueError('Allocation estimates require unique outcome and allocation labels.')
        for column in frame:
            result = effect(frame.at['est', column], variance=frame.at['var', column], alpha=alpha)
            contrasts.append({'label': column, **result})
        if allocation_mcf is not None:
            for entry in allocation_mcf.report.get('predict_list', []):
                if entry.get('alloc_mcf_pred_results') is allocation_inference:
                    notes.extend(note for _, _, note in entry.get('alloc_welfare_tables', []))
        n_retained = allocation_inference.get('n_retained')
        if n_retained is None:
            # Earlier runs may have recorded the inference sample size only in their report.
            pattern = r'Number of observations used for these calculations:\s*([\d,]+)'
            sizes = {int(x.replace(',', '')) for note in notes for x in re.findall(pattern, note)}
        else:
            sizes = {int(n_retained)}
        eval_sizes = {int(row['n']) for row in rows if row['allocation'].startswith('All ')
                      and row['n'] is not None}
        if sizes and eval_sizes and sizes != eval_sizes:
            allocation_matches = False
            notes.append(f'Sample-size mismatch: allocation inference {sorted(sizes)} versus '
                         f'evaluation {sorted(eval_sizes)}.')
            correspondence = 'different reported sample sizes'
        elif allocation_matches is False:
            correspondence = 'caller reports different inputs'
        elif allocation_matches is True:
            correspondence = 'caller confirmed the inputs'
        else:
            correspondence = 'unverified'
        if sizes and sizes == eval_sizes:
            notes.append('Sample counts agree. Row identity requires separate confirmation.')
        notes.append('MCF allocation inference omits uncertainty from cross-fitting and '
                     'efficient IATE estimation when used.')
        notes.append('Correspondence to score evaluation: ' + correspondence)
        if allocation_matches is not True:
            warnings.warn('Allocation inference/evaluation correspondence is not confirmed. '
                          'Interpret the results separately.', stacklevel=2)

    return {**deepcopy(metadata), 'evaluation': rows,
            'evaluation_metadata': descriptions or ['Evaluation identity unavailable in report.'],
            'significance_level': alpha, 'allocation_inference': contrasts,
            'inference_note': 'Score gains are descriptive. Inference applies only to the '
                              'corresponding MCF allocation estimate or contrast.',
            'allocation_inference_notes': notes}
