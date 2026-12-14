"""Describe certified policy-tree regions without changing their fitted allocation rule."""
from copy import copy
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
from pandas import DataFrame, Series

from mcf.optpolicy_tree_plot import TreeFigure, save_annotated_policy_tree_figure

if TYPE_CHECKING:
    from mcf.optpolicy_main import OptimalPolicy


def _leaf_names(policy_tree: list[list[Any]]) -> dict[int, str]:
    """Match existing Leafij labels, including nodes with only one terminal side."""
    if len(policy_tree) == 1 and policy_tree[0][5] is None:
        return {2 * int(policy_tree[0][0]): 'Leaf00'}
    terminal = [node for node in policy_tree if node[2] is None or node[3] is None]
    names = {}
    for position, node in enumerate(terminal):
        sides = [side for side in (0, 1) if node[side + 2] is None]
        for index, side in enumerate(sides):
            names[2 * int(node[0]) + side] = f'Leaf{position}{index}'
    return names


def _certification_reason(row: Series) -> str:
    """Explain the recorded decision using full-precision evidence, never rounded labels."""
    if bool(row['certified']):
        return 'The lower confidence bound is positive.'
    if str(row['status']) == 'inference unavailable':
        reason = row['reason']
        return str(reason) if isinstance(reason, str) and reason.strip() else (
            'Regional inference is unavailable.')
    if float(row['gain']) <= 0:
        return 'The estimated AI gain is nonpositive.'
    return 'The estimated gain is positive, but the lower confidence bound is not positive.'


def _number(value: Any) -> str:
    """Format unavailable inference explicitly while retaining useful numerical precision."""
    return f'{float(value):.6g}' if np.isfinite(float(value)) else 'unavailable'


def _leaf_action(row: Series, *, option: str) -> str:
    """Describe a hybrid's implemented action, not a counterfactual treatment lottery."""
    if bool(row['certified']):
        return f'Use AI treatment {int(row["ai_treatment"])}'
    if option == 'human_majority':
        return f'Use treatment {int(row["human_mode"])} (human majority)'
    return 'Retain human decision'


def _plot_evidence(row: Series) -> tuple[str, str]:
    """Keep figure evidence compact; complete numbers and reasons remain in the table."""
    if row['status'] == 'inference unavailable':
        return 'Inference unavailable', 'Reason: see leaf table'
    comparison = '> 0' if bool(row['certified']) else '<= 0'
    return (f'Gain {float(row["gain"]):.3g}; SE {float(row["se"]):.3g}',
            f'LB {float(row["lower_bound"]):.3g} {comparison}')


def prepare_certified_policy_report(policy: 'OptimalPolicy', *, regional: DataFrame,
                                    fallback_options: tuple[str, ...], output_path: Path,
                                    cutoff: float) -> dict[str, Any]:
    """Build certified tree figures, a leaf table and an isolated policy report copy.

    The regional table must contain every terminal region of the fitted policy,
    indexed by its stable region ID. No evaluation sample is needed. Neither the
    fitted tree nor the live policy's report, configuration or prediction behavior
    is changed. Figures retain the same partition and use B's retained counts.
    """
    allowed = ('human_majority', 'human_probabilistic')
    if (not fallback_options or any(option not in allowed for option in fallback_options)
            or len(set(fallback_options)) != len(fallback_options)):
        raise ValueError('Select each supported human fallback option at most once.')
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('The certification cutoff must be finite and nonnegative.')
    names = _leaf_names(policy.pt_cfg.policy_tree)
    if not regional.index.is_unique or set(regional.index) != set(names):
        raise ValueError('The certification table must contain every fitted terminal region once.')
    required = {'rule', 'ai_treatment', 'n_b', 'n_c', 'n_d', 'certified', 'status', 'reason',
                'gain', 'se', 'lower_bound'}
    if 'human_majority' in fallback_options:
        required.add('human_mode')
    missing = sorted(required - set(regional.columns))
    if missing:
        raise ValueError(f'Missing certified-tree reporting columns: {missing}.')

    records, text_blocks = [], []
    annotations: dict[int, str] = {}
    colors: dict[int, str] = {}
    counts: dict[int, int] = {}
    hybrid_annotations: dict[str, dict[int, str]] = {option: {} for option in fallback_options}
    for region, name in names.items():
        row = regional.loc[region]
        count = row['n_b']
        if (not np.isfinite(count) or float(count) < 0 or float(count) != int(count)
                or isinstance(count, (bool, np.bool_))):
            raise ValueError('Each B leaf count must be a nonnegative integer.')
        counts[region] = int(count)
        certified = bool(row['certified'])
        status = 'Certified' if certified else (
            'Not certified: inference unavailable' if row['status'] == 'inference unavailable'
            else 'Not certified')
        reason = _certification_reason(row)
        colors[region] = '#d9eddf' if certified else (
            '#e5e7eb' if row['status'] == 'inference unavailable' else '#f8e5cc')
        record = {'leaf': name, 'region_id': region, 'node_id': region // 2,
                  'side': ('left', 'right')[region % 2], 'rule': str(row['rule']),
                  'ai_treatment': int(row['ai_treatment']), 'n_b': counts[region],
                  'n_c': row['n_c'], 'n_d': row['n_d'], 'certified': certified,
                  'status': row['status'], 'reason': reason,
                  'gain': row['gain'], 'se': row['se'], 'lower_bound': row['lower_bound']}
        header = f'{name} | Region {region}'
        evidence = (f'Gain {_number(row["gain"])}; SE {_number(row["se"])}\n'
                    f'Lower bound {_number(row["lower_bound"])}')
        plot_status = 'Certified' if certified else 'Not certified'
        plot_evidence = _plot_evidence(row)
        annotations[region] = (
            f'{name} | R{region} | AI {int(row["ai_treatment"])}\n'
            + f'{plot_status} | n_B = {counts[region]:,}\n' + '\n'.join(plot_evidence))
        block = (f'{header}\nRule: {row["rule"]}\nAI treatment: {int(row["ai_treatment"])}'
                 f'; n_B: {counts[region]}; n_C: {row["n_c"]}; n_D: {row["n_d"]}'
                 f'\n{status}. {reason}\n{evidence}')
        for option in fallback_options:
            action = _leaf_action(row, option=option)
            record['hybrid_' + option] = action
            compact_action = (f'AI treatment {int(row["ai_treatment"])}' if certified else
                              f'Human majority: treatment {int(row["human_mode"])}'
                              if option == 'human_majority' else 'Retain human decision')
            last_line = ('Inference unavailable' if row['status'] == 'inference unavailable'
                         else plot_evidence[1])
            hybrid_annotations[option][region] = (
                f'{name} | R{region}\n' + compact_action
                + f'\n{plot_status} | n_B = {counts[region]:,}\n' + last_line)
            block += f'\n{option}: {action}'
        records.append(record)
        text_blocks.append(block)
    leaf_table = DataFrame(records).set_index('leaf').rename_axis('Leaf')

    method_text = (
        'The partition and AI recommendations are learned using A and B. C estimates each '
        "region's AI welfare for the population retained by A's support rule. Independent D "
        'outcomes estimate its actual human benchmark. The AI variance includes conditional forest '
        'uncertainty and variation from sampling C prediction covariates. '
        'Gain = AI mean - human mean; SE = sqrt(AI mean variance + human mean variance). '
        f'The lower confidence bound is gain - {cutoff:g} * SE. A region is certified only '
        'when this bound is strictly positive; unavailable inference is not certified. '
        'Decisions use unrounded estimates. The one-sided tests are pointwise, without '
        'simultaneous error control. Green leaves are certified; orange leaves are not '
        'certified; grey leaves have unavailable inference. Hybrid rules use AI in certified '
        'leaves and their selected human fallback elsewhere. Human majority is the B mode '
        '(smallest-code tie break), which need not exceed 50%. Human probabilistic retains '
        'actual human decisions and is not a fixed treatment or a newly fitted lottery. '
        'Counts n_B refer to the retained policy-learning observations. Leaf IDs match the '
        'tree descriptions; region IDs identify stored node sides. All trees have the same '
        'fitted partition; these annotations do not refit it. Split cutoffs are displayed '
        'with four significant digits and leading zeros; allocation uses their full precision. '
        'The PDF omits B training-score '
        'evaluation. When requested, final welfare comparisons are reported separately using '
        'independent E observations.')
    note = ('Yes: the split condition holds; No: it does not. n counts B observations. '
            'Green: certified; orange: not certified; grey: inference unavailable. '
            f'Certification requires gain - {cutoff:g} * SE > 0, using unrounded estimates. '
            'Leaf IDs match the accompanying tables; region IDs identify stored results. '
            'Split cutoffs show four significant digits; allocation uses full precision.')

    plot_policy = copy(policy)
    plot_policy.gen_cfg = copy(policy.gen_cfg)
    plot_policy.gen_cfg.outpath = Path(output_path) / 'policy_trees'
    certification_figure = save_annotated_policy_tree_figure(
        plot_policy, leaf_annotations=annotations, leaf_colors=colors, leaf_counts=counts,
        data_title='AI recommendations and regional certification', note=note)
    hybrid_figures: list[tuple[str, TreeFigure, str]] = []
    for option in fallback_options:
        title = 'Hybrid policy: ' + option
        figure = save_annotated_policy_tree_figure(
            plot_policy, leaf_annotations=hybrid_annotations[option], leaf_colors=colors,
            leaf_counts=counts, data_title=title, note=note)
        if figure is not None:
            hybrid_figures.append((title, figure, note))

    report_policy = copy(policy)
    report_policy.report = policy.report.copy()
    report_policy.report['evaluation'] = False
    report_policy.report['training_tree_figure'] = certification_figure
    report_policy.report['training_leaf_information'] = (
        '\nCERTIFIED POLICY TREE\n' + method_text + '\n\n' + '\n\n'.join(text_blocks))
    return {'report_policy': report_policy, 'leaf_table': leaf_table,
            'hybrid_figures': hybrid_figures, 'certification_figure': certification_figure,
            'method_text': method_text}
