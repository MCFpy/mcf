"""
Created on Fri Jun 23 10:03:35 2023.

Contains the functions needed for computing the GATEs.

@author: MLechner
-*- coding: utf-8 -*-

"""
from copy import copy, deepcopy
from itertools import combinations
from os import listdir
from pathlib import Path
from textwrap import fill
from typing import Any, TYPE_CHECKING
import warnings

import numpy as np
from numpy.typing import NDArray
from matplotlib.backend_bases import FigureManagerBase
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import norm

from mcf import mcf_version_inference as mcf_vi
from mcf import mcf_estimation as mcf_est
from mcf import mcf_general as mcf_gp
from mcf import mcf_general_sys as mcf_sys
from mcf import mcf_print_stats as mcf_ps

type FloatScalar = float | np.floating[Any]
type ListTupleNdArray = list[Any] | tuple[Any, ...] | NDArray[Any]

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import IntCfg
    from mcf.mcf_init_predict import PCfg


def make_gate_figures_discr(titel: str,
                            z_name: str,
                            z_vals: list,
                            z_type: int, *,
                            effects: NDArray[Any],
                            stderr: NDArray[Any],
                            effect_label: str,
                            reference_label: str,
                            int_cfg: 'IntCfg',
                            p_cfg: 'PCfg',
                            ate: FloatScalar = 0,
                            ate_se: FloatScalar | None = None,
                            gate_type: str = 'GATE',
                            z_smooth: bool = False,
                            display_title: str | None = None,
                            iv_labels: tuple[str, str] | None = None,
                            x_values_unord_org: dict | None = None,
                            ) -> Path:
    """Generate the figures for GATE results (discrete treatments).

    Parameters
    ----------
    titel : String. (Messy) title of plot and basis for files.
    z_name : String. Name of variable.
    z_vals : List. Values of z-variables.
    z_type : Int. Type of variable (ordered or unordered)
    effects : 1D Numpy array. Effects for all z-values.
    stderr : 1D Numpy array. Standard errors for all effects.
    int_cfg : IntCfg Dataclass. Parameters.
    p_cfg : PCfg dataclass. Parameters.
    Additional keyword parameters.
    """
    if isinstance(z_type, (list, tuple, np.ndarray)):
        z_type = z_type[0]
    z_values, z_name_ = z_vals, mcf_ps.del_added_chars(z_name, prime=True)
    if z_type > 0:
        z_values, _ = mcf_gp.recode_if_all_prime(z_vals, z_name, x_values_unord_org)
    x_values, tick_labels = gate_axis_values(z_values, z_smooth)
    titel_f = gate_file_stem(titel)

    file_name_jpeg, file_name_pdf, file_name_csv = gate_fig_file_helper(p_cfg, gate_type, titel_f)

    label_m = gate_str = effect_label
    ate_label = reference_label
    gate_str_y = label_y = 'Effect - average' if ate_se is None else 'Effect'
    ate *= np.ones((len(z_values), 1))
    cint = norm.ppf(p_cfg.ci_level + 0.5 * (1 - p_cfg.ci_level))
    upper, lower = effects + stderr * cint, effects - stderr * cint
    if ate_se is not None:
        ate_upper, ate_lower = ate + ate_se * cint, ate - ate_se * cint
    ci_level = f'{p_cfg.ci_level:.0%}'
    label_ci_effect = f'{label_m}: {ci_level} pointwise CI'
    label_ci_reference = f'{ate_label}: {ci_level} CI'
    file_name_f_jpeg = None
    if (z_type == 0) and (len(z_values) > int_cfg.no_filled_plot):
        if z_smooth:
            file_name_f_jpeg, file_name_f_pdf, _ = gate_fig_file_helper(p_cfg, gate_type,
                                                                        titel_f + 'fill',
                                                                        )
            figs, axs = plt.subplots()
            axs.plot(z_values, effects, label=label_m, color='b')
            axs.fill_between(z_values, upper, lower, alpha=0.3, color='b', label=label_ci_effect)
            line_ate = '-r'
            if ate_se is not None:
                axs.fill_between(z_values, ate_upper.reshape(-1), ate_lower.reshape(-1),
                                 alpha=0.3, color='r', label=label_ci_reference,
                                 )
                label_ate = ate_label
            else:
                label_ate = '_nolegend_'
            axs.plot(z_values, ate, line_ate, label=label_ate)
            axs.set_ylabel(label_y)
            axs.legend(loc=int_cfg.legend_loc, shadow=True, fontsize=int_cfg.fontsize)
            titel_tmp = titel.replace('vs', ' vs ') if display_title is None else display_title
            axs.set_title(titel_tmp, fontsize=int_cfg.fontsize)
            axs.set_xlabel(z_name_)
            figs.tight_layout()
            mcf_sys.delete_file_if_exists(file_name_f_jpeg)
            mcf_sys.delete_file_if_exists(file_name_f_pdf)
            figs.savefig(file_name_f_jpeg, dpi=int_cfg.dpi, bbox_inches='tight')
            figs.savefig(file_name_f_pdf, dpi=int_cfg.dpi, bbox_inches='tight')
            _finish_gate_figure(figs, int_cfg.show_plots)
        e_line, u_line, l_line = '_-', 'v-', '^-'
    else:
        e_line, u_line, l_line = 'o', 'v', '^'
    connect_y, connect_x = np.empty(2), np.empty(2)
    fig, axe = plt.subplots()
    for idx, i_lab in enumerate(x_values):
        connect_y[0], connect_y[1] = upper[idx], lower[idx]
        connect_x[0], connect_x[1] = i_lab, i_lab
        axe.plot(connect_x, connect_y, 'b-', linewidth=0.7)
    axe.plot(x_values, effects, e_line + 'b', label=gate_str)
    axe.set_ylabel(gate_str_y)
    axe.plot(x_values, upper, u_line + 'b', label=label_ci_effect)
    axe.plot(x_values, lower, l_line + 'b', label='_nolegend_')
    axe.plot(x_values, ate, '-' + 'r', label=ate_label)
    if ate_se is not None:
        axe.plot(x_values, ate_upper, '--' + 'r', label=label_ci_reference)
        axe.plot(x_values, ate_lower, '--' + 'r', label='_nolegend_')
    if tick_labels is not None:
        axe.set_xticks(x_values, tick_labels, rotation=30, ha='right')
    axe.legend(loc=int_cfg.legend_loc, shadow=True, fontsize=int_cfg.fontsize)
    titel_tmp = titel.replace('vs', ' vs ') if display_title is None else display_title
    axe.set_title(titel_tmp, fontsize=int_cfg.fontsize)
    axe.set_xlabel(z_name_)
    fig.tight_layout()
    mcf_sys.delete_file_if_exists(file_name_jpeg)
    mcf_sys.delete_file_if_exists(file_name_pdf)
    fig.savefig(file_name_jpeg, dpi=int_cfg.dpi, bbox_inches='tight')
    fig.savefig(file_name_pdf, dpi=int_cfg.dpi, bbox_inches='tight')
    _finish_gate_figure(fig, int_cfg.show_plots, keep_interactive=True)
    datasave = pd.DataFrame({'upper': upper.ravel(), 'effects': effects.ravel(),
                             'lower': lower.ravel(), 'ate': ate.ravel()})
    if ate_se is not None:
        datasave['ate_upper'] = ate_upper.ravel()
        datasave['ate_lower'] = ate_lower.ravel()
    datasave['z_values'] = z_values
    if iv_labels is not None:
        datasave['treatment_comparison'], datasave['reference_population'] = iv_labels
    mcf_sys.delete_file_if_exists(file_name_csv)
    datasave.to_csv(file_name_csv, index=False)

    file_name = file_name_jpeg if file_name_f_jpeg is None else file_name_f_jpeg

    return file_name


def _finish_gate_figure(fig: Figure, show_plots: bool, *, keep_interactive: bool = False) -> None:
    """Display a saved GATE figure and release it when no GUI needs it."""
    if show_plots:
        backend = plt.get_backend().casefold()
        if backend == 'inline' or backend.endswith('.backend_inline'):
            # The notebook backend's pyplot.show() also closes the user's other figures.
            from IPython.display import display
            display(fig)
        elif type(fig.canvas.manager).show is not FigureManagerBase.show:
            plt.show()
            if keep_interactive:
                return
    plt.close(fig)


def gate_axis_values(z_values: list, z_smooth: bool) -> tuple[list | NDArray, list[str] | None]:
    """Use labelled positions when a numerical axis cannot resolve the observed groups."""
    values = np.asarray(z_values)
    if z_smooth:
        return z_values, None
    if values.dtype.kind in 'biuf':
        coordinates = values.astype(np.float64)
        low, high = float(np.min(coordinates)), float(np.max(coordinates))
        # Matplotlib expands nearly constant numerical axes relative to their magnitude.
        if (len(z_values) == 1 or (len(np.unique(coordinates)) == len(z_values)
                and high - low > 1e-12 * max(abs(low), abs(high)))):
            return z_values, None
    return np.arange(len(z_values)), [str(value) for value in z_values]


def make_gate_figures_cont(titel: str,
                           z_name: str,
                           z_vals: list, *,
                           effects: NDArray[Any],
                           int_cfg: 'IntCfg',
                           p_cfg: 'PCfg',
                           ate: FloatScalar | None = None,
                           gate_type: str = 'GATE',
                           d_values: list | None = None,
                           z_type: int = 0,
                           z_smooth: bool = False,
                           x_values_unord_org: dict | None = None
                           ) -> Path:
    """Generate the figures for GATE results (continuous treatments).

    Parameters
    ----------
    titel : String. (Messy) title of plot and basis for files.
    z_vals : List. Values of z-variables.
    effects : 1D Numpy array. Effects for all z-values.
    int_cfg : IntCfg Dataclass instance. Parameters.
    p_cfg : PCfg dataclass. Parameters.
    Additional keyword parameters.
    """
    z_values, z_name_ = z_vals, mcf_ps.del_added_chars(z_name, prime=True)
    if z_type > 0:
        z_values, _ = mcf_gp.recode_if_all_prime(z_vals, z_name, x_values_unord_org)
    x_values, tick_labels = gate_axis_values(z_values, z_smooth)
    titel = 'Dose response ' + titel
    titel_f = gate_file_stem(titel)

    match gate_type:
        case 'GATE' | 'CBGATE' | 'BGATE' as gt:
            prefix = gt.lower()
            file_name_jpeg = p_cfg.paths[f'{prefix}_fig_pfad_jpeg'] / f'{titel_f}.jpeg'
            file_name_pdf = p_cfg.paths[f'{prefix}_fig_pfad_pdf'] / f'{titel_f}.pdf'
            suffix_map = {'GATE': 'ATE',
                          'CBGATE': 'avg(CBGATE)',
                          'BGATE': 'avg(BGATE)'
                          }
            gate_str = gt if ate is not None else f'{gt}-{suffix_map[gt]}'
            if ate is None and p_cfg.gates_minus_previous:
                gate_str = f'{gt}(change)'
        case _:
            file_name_jpeg = file_name_pdf = gate_str = None

    fig, axe = plt.subplots(subplot_kw={"projection": "3d"})
    z_plt = np.transpose(effects)
    x_plt, y_plt = np.meshgrid(x_values, d_values[1:])
    surf = axe.plot_surface(x_plt, y_plt, z_plt, cmap='coolwarm_r',
                            linewidth=0, antialiased=False)
    plt.title(titel)
    axe.set_ylabel('Dose (upper endpoint)')
    axe.set_zlabel(f'{gate_str} between adjacent doses')
    if tick_labels is not None:
        axe.set_xticks(x_values, tick_labels, rotation=30, ha='right')
    axe.set_xlabel(z_name_)
    fig.colorbar(surf, shrink=0.5, aspect=5)
    mcf_sys.delete_file_if_exists(file_name_jpeg)
    mcf_sys.delete_file_if_exists(file_name_pdf)
    fig.savefig(file_name_jpeg, dpi=int_cfg.dpi)
    fig.savefig(file_name_pdf, dpi=int_cfg.dpi)
    _finish_gate_figure(fig, int_cfg.show_plots)

    return file_name_jpeg


def gate_file_stem(title: str) -> str:
    """Use the same filename convention for plot data and the compact tables."""
    return title.replace(' ', '').replace('-', 'M').replace('.', '')


def gate_tables_nice(p_cfg: 'PCfg', d_values: ListTupleNdArray, gate_type: str = 'GATE', *,
                     prefixes: set[str] | None = None,
                     treatment_names: list[str] | None = None,
                     ) -> None:
    """Write one compact table per grouping variable, outcome, reference and effect type."""
    if gate_type not in ('GATE', 'BGATE', 'CBGATE'):
        raise ValueError('Wrong gate_type variable.')
    folder = p_cfg.paths[f'{gate_type.lower()}_fig_pfad_csv']
    filenames = []
    if prefixes is None:
        try:
            filenames = listdir(folder)
        except OSError:
            print(f'Folder {folder} not found.', f' No nice printing of {gate_type}')
            return
    gate_tables_nice_by_hugo_bodory(folder, filenames, d_values, prefixes=prefixes,
                                    treatment_names=treatment_names)


def gate_tables_nice_by_hugo_bodory(path: Path, filenames: list[str], treatments: ListTupleNdArray,
                                    *, prefixes: set[str] | None = None,
                                    treatment_names: list[str] | None = None) -> None:
    """Write the requested tables, or discover them from existing plot-data CSV files."""
    comparisons = list(combinations(treatments, 2))
    if not comparisons:
        return
    if prefixes is None:
        first, second = comparisons[0]
        suffix = gate_file_stem(f'{second}vs{first}') + 'plotdat.csv'
        prefixes = {name[:-len(suffix)] for name in filenames
                    if name.endswith(suffix) and not name.startswith('_')}
    for prefix in sorted(prefixes):
        tables({'path': path, 'effect_name': prefix, 'combi': comparisons,
                'treatment_names': treatment_names, 'number_of_combi': len(comparisons),
                'number_of_stats': 3,
                'number_of_decimal_places': 3, 'multiplier_rows': 2})


def generate_treatment_names(combi: Any) -> list[str]:
    """
    Generate names for comparisons of treatment levels.

    Parameters
    ----------
    combi = LIST of tuples. Treatment combinations.

    Returns
    -------
    columns : LIST
        List of strings with all possible combinations of treatment levels.

    """
    columns = [str(i_c[1]) + " vs. " + str(i_c[0]) for i_c in combi]

    return columns


def generate_gate_table(params: dict, label_row: list | pd.Index | bool = False
                        ) -> pd.DataFrame | None:
    """Align each comparison's effect and confidence limits on the same group values."""
    name = params['directory_effect']
    statistics = ['effects', 'lower', 'upper']
    labels = list(params['treatment_names'])
    # pandas 3.1 unified the CSV float parsers. Earlier versions need round-trip precision
    # to retain adjacent group values when aligning treatment comparisons.
    pandas_version = tuple(map(int, pd.__version__.split('.')[:2]))
    read_options = {'float_precision': 'round_trip'} if pandas_version < (3, 1) else {}
    comparisons = []
    for idx, (lower, upper) in enumerate(params['combi']):
        suffix = gate_file_stem(f'{upper}vs{lower}') + 'plotdat.csv'
        try:
            data = pd.read_csv(f'{name}{suffix}', **read_options)
        except FileNotFoundError:
            return None
        if 'z_values' not in data and 'x_values' in data:
            data = data.rename(columns={'x_values': 'z_values'})
        data = data.set_index('z_values')
        if data.empty or not data.index.is_unique or data.index.hasnans:
            return None
        if comparisons:
            groups = comparisons[0].index
            if len(data) != len(groups) or not groups.isin(data.index).all():
                return None
            data = data.reindex(groups)
        if 'reference_population' in data:
            metadata = data[['treatment_comparison', 'reference_population']].drop_duplicates()
            if len(metadata) != 1:
                return None
            pair, reference = metadata.iloc[0]
            labels[idx] = f'{pair} (reference population: {reference})'
        comparisons.append(data[statistics])

    parts = [frame[stat] for stat in statistics for frame in comparisons]
    result = pd.concat(parts, axis=1).round(params['number_of_decimal_places'])
    result.columns = labels * len(statistics)
    if label_row is not False:
        result.index = label_row
    return result


def create_dataframe_for_results(data: pd.DataFrame, n_1: int = 2, n_2: int = 3) -> pd.DataFrame:
    """Allocate alternating effect and confidence-interval rows, preserving exact group labels."""
    groups = data.index
    filler = 0.0 if pd.api.types.is_float_dtype(groups.dtype) else 0
    index = np.full(n_1 * len(groups), filler, dtype=object)
    index[::n_1] = groups.to_numpy(dtype=object)
    columns = data.columns[:data.shape[1] // n_2]
    index_name = 'idx'
    if len(columns) == 1 and pd.api.types.is_numeric_dtype(groups.dtype):
        # Existing single-comparison tables leave the header empty for integral group values.
        if (groups % 1 == 0).any():
            index_name = None
    return pd.DataFrame(index=pd.Index(index, name=index_name, dtype=object),
                        columns=columns, dtype=object)


def create_confidence_interval(x_var: FloatScalar, y_var: FloatScalar) -> str:
    """
    Create confidence interval as string in squared brackets.

    Parameters
    ----------
    x_var : FLOAT
        Lower bound of a confidence interval.
    y_var : FLOAT
        Upper bound of a confidence interval.

    Returns
    -------
    STRING
        Confidence interval as string in squared brackets.

    """
    return '[' + str(x_var) + ', ' + str(y_var) + ']'


def tables(params: dict) -> None:
    """
    Generate CSV files with point estimates and inference.

    Create a dataframe indicating effects (upper rows) and confidence
    intervals (lower rows) for each treatment combination and evaluation
    point. Then transform the dataframe to a CSV file.

    Parameters
    ----------
    params : DICTIONARY
        path: Pathlib object. Directory for CSV files.
        effect_name : STRING. Effect name based on CSV file name.
        low : INTEGER. Lowest treatment level (>=0)
        high : INTEGER Highest treatment level.
        number_of_treatments = number of treatments
        number_of_stats = number of statisticss
        number_of_decimal_places = decimal points
        multiplier_rows = multiplier rows
        number_of_combi = number of treatment combinations

    Returns
    -------
        None

    """
    if params.get('treatment_names') is None:
        params['treatment_names'] = generate_treatment_names(params['combi'])
    params['directory_effect'] = params['path'] / params['effect_name']
    stats_table = generate_gate_table(params)
    if stats_table is not None:
        d_f = create_dataframe_for_results(stats_table,
                                           n_1=params['multiplier_rows'],
                                           n_2=params['number_of_stats'])
        for k_int in range(0, d_f.shape[0], params['multiplier_rows']):
            for l_int in range(d_f.shape[1]):
                d_f.iloc[k_int, l_int] = stats_table.iloc[
                    int(k_int / params['multiplier_rows']), l_int]
                c_int = create_confidence_interval(
                    stats_table.iloc[int(k_int / params['multiplier_rows']),
                                     l_int + params['number_of_combi']],
                    stats_table.iloc[int(k_int / params['multiplier_rows']),
                                     l_int + 2 * params['number_of_combi']])
                d_f.iloc[int(k_int) + 1, l_int] = c_int
        directory_table = params['path'] / ('_' + params['effect_name'] + '_table.csv')
        d_f.to_csv(directory_table)


def gate_effects_print(mcf_: 'ModifiedCausalForest', *,
                       effect_dic: dict,
                       effect_m_ate_dic: dict,
                       gate_est_dic: dict,
                       ate: NDArray[Any],
                       ate_se: NDArray[Any] | None,
                       gate_type: str = 'GATE',
                       iv: bool = False,
                       special_txt: str | None = None
                       ) -> tuple[list[FloatScalar],
                                  list[FloatScalar | None], list[FloatScalar | None],
                                  list[FloatScalar | None],
                                  list[Path]
                                  ]:
    """Compute effects and print them."""
    int_cfg, gen_cfg = mcf_.int_cfg, mcf_.gen_cfg
    ate_type = 'LATE' if iv else 'ATE'
    var_x_type = copy(mcf_.var_x_type)
    y_pot_all, y_pot_var_all = effect_dic['y_pot'], effect_dic['y_pot_var']
    txt_all = effect_dic['txt_weights']
    m_ate_yes = effect_m_ate_dic is not None
    figure_list = []
    table_prefixes = set()
    if m_ate_yes:
        y_pot_m_ate_all = effect_m_ate_dic['y_pot']
        y_pot_m_ate_var_all = effect_m_ate_dic['y_pot_var']
    else:
        y_pot_m_ate_var_all = y_pot_m_ate_all = None
    if special_txt is not None:
        mcf_ps.print_mcf(mcf_.gen_cfg, '\n' + '=' * 100 + special_txt,
                         summary=True, non_summary=False
                         )
    # Get parameters and info computed in 'gate_est'
    continuous = gate_est_dic['continuous']
    d_values_dr = gate_est_dic['d_values_dr']
    treat_comp_label = gate_est_dic['treat_comp_label']
    treat_comp_display: list[str] = []
    ref_pop_lab = gate_est_dic['ref_pop_lab']
    ref_display_labels = ref_pop_lab
    if gen_cfg.with_output and not continuous:
        if mcf_.gen_tv_cfg.yes:
            main_labels, labels_by_code = mcf_ps.version_display_labels(
                mcf_ps.version_treatment_map(mcf_))
            ref_display_labels = ['All', *main_labels]
        elif iv:
            labels = mcf_ps.iv_treatment_labels(mcf_)
            labels_by_code = {str(code): f'T{label}' for code, label in
                              zip(d_values_dr, labels, strict=True)}
        else:
            labels_by_code = mcf_ps.treatment_label_map(mcf_)
        for comparison in treat_comp_label:
            left, right = comparison.split('vs')
            treat_comp_display.append(f'{labels_by_code[left]} vs {labels_by_code[right]}')

    no_of_out, var_cfg = gate_est_dic['no_of_out'], gate_est_dic['var_cfg']
    var_x_values, p_cfg = gate_est_dic['var_x_values'], gate_est_dic['p_cfg']
    iv_lab = 'L' if iv else ''
    if p_cfg.gates_minus_previous:
        effect_type_label = iv_lab + gate_type, iv_lab + gate_type + '(change)'
    else:
        effect_type_label = iv_lab + gate_type, iv_lab + gate_type + f' - {ate_type}'
    gate = [None for _ in range(len(var_cfg.z_name))]
    gate_se, gate_diff,  gate_se_diff = gate[:], gate[:], gate[:]
    z_type_l = [None for _ in range(len(var_cfg.z_name))]
    z_values_l = z_type_l[:]
    z_smooth_l = [False] * len(var_cfg.z_name)
    for zj_idx, z_name in enumerate(var_cfg.z_name):
        z_type_l[zj_idx] = var_x_type[z_name]    # Ordered: 0, Unordered > 0
        z_values_l[zj_idx] = var_x_values[z_name]
        if gate_est_dic['smooth_yes']:
            z_smooth_l[zj_idx] = z_name in gate_est_dic['z_name_smooth']

    for z_name_j, z_name in enumerate(var_cfg.z_name):
        with warnings.catch_warnings(action='error', category=RuntimeWarning):
            z_name_ = mcf_ps.del_added_chars(z_name, prime=True)
            z_type = z_type_l[z_name_j]
            y_pot = deepcopy(y_pot_all[z_name_j])
            y_pot_var = deepcopy(y_pot_var_all[z_name_j])
            txt_weight = txt_all[z_name_j] if gate_type == 'GATE' else ''
            txt = ''
            if gen_cfg.gate_eff and z_name_j == 0:
                txt += mcf_ps.print_efficiency_se_info()
            if m_ate_yes:
                y_pot_m_ate = deepcopy(y_pot_m_ate_all[z_name_j])
                y_pot_m_ate_var = deepcopy(y_pot_m_ate_var_all[z_name_j])
            if gen_cfg.with_output and gen_cfg.verbose:
                print(z_name_j+1, '(', len(var_cfg.z_name), ')', z_name_, flush=True)
            z_values, z_smooth = z_values_l[z_name_j], z_smooth_l[z_name_j]

            no_of_zval = len(z_values)
            gate_z = np.empty((no_of_zval, no_of_out, gate_est_dic['no_of_tgates'],
                               len(treat_comp_label)
                               )
                              )
            gate_z_se, gate_z_mate = np.empty_like(gate_z), np.empty_like(gate_z)
            gate_z_mate_se = np.empty_like(gate_z)
            for o_idx in range(no_of_out):
                if gen_cfg.with_output:
                    txt += '\n' + '-' * 100 + F'\nOutcome variable: {var_cfg.y_name[o_idx]}      '
                for a_idx in range(gate_est_dic['no_of_tgates']):
                    if gen_cfg.with_output:
                        txt += f'Reference population: {ref_display_labels[a_idx]}'
                        txt += '\n' + '- ' * 50
                    ret_gate = [None for _ in range(no_of_zval)]
                    ret_gate_mate = [None for _ in range(no_of_zval)]
                    for zj_idx, _ in enumerate(z_values):
                        ret = mcf_est.effect_from_potential(
                            y_pot[zj_idx, a_idx, :, o_idx].reshape(-1),
                            mcf_vi.take(y_pot_var, (zj_idx, a_idx, slice(None), o_idx)),
                            d_values_dr, continuous=continuous)
                        ret_gate[zj_idx] = ret
                        gate_z[zj_idx, o_idx, a_idx, :] = ret[0]
                        gate_z_se[zj_idx, o_idx, a_idx, :] = ret[1]
                        if m_ate_yes:
                            ret = mcf_est.effect_from_potential(
                                y_pot_m_ate[zj_idx, a_idx, :, o_idx].reshape(-1),
                                mcf_vi.take(y_pot_m_ate_var, (zj_idx, a_idx, slice(None), o_idx)),
                                d_values_dr, continuous=continuous
                                )
                            gate_z_mate[zj_idx, o_idx, a_idx, :] = ret[0]
                            gate_z_mate_se[zj_idx, o_idx, a_idx, :] = ret[1]
                            ret_gate_mate[zj_idx] = ret
                        else:
                            gate_z_mate = gate_z_mate_se = ret_gate_mate = None
                    if gen_cfg.with_output:
                        txt += (f'\n{"Local" if iv else ""}Group Average Treatment '
                                f'Effects ({iv_lab + gate_type})'
                                + '\n' + '- ' * 50
                                )
                        txt += (f'\nHeterogeneity: {z_name_} Outcome: '
                                + f'{var_cfg.y_name[o_idx]} Ref. pop.: '
                                + f'{ref_display_labels[a_idx]}\n')
                        if z_type > 0:
                            z_values_org = (
                                gate_est_dic['var_x_values_unord_org'][z_name_]
                                )
                        else:
                            z_values_org = None
                        txt += mcf_ps.print_effect_z(
                            ret_gate, ret_gate_mate, z_values, gate_type, ate_type,
                            iv=iv,
                            gates_minus_previous=p_cfg.gates_minus_previous,
                            z_values_org=z_values_org, z_smooth=z_smooth,
                            comparison_labels=treat_comp_display if iv or mcf_.gen_tv_cfg.yes
                            else None,
                            gen_tv_cfg_yes=mcf_.gen_tv_cfg.yes,
                            )
                        txt += '\n' + mcf_ps.print_se_info(p_cfg.cluster_std, p_cfg.se_boot_gate)
                        if not p_cfg.gates_minus_previous:
                            txt += mcf_ps.print_minus_ate_info(gen_cfg.weighted)
        if gen_cfg.with_output:
            for a_idx, a_lab in enumerate(ref_pop_lab):
                gatet_yes = not a_idx == 0
                if iv and gatet_yes:
                    # Keep filesystem identifiers numeric even for arbitrary treatment names.
                    a_lab = str(d_values_dr[a_idx - 1])
                for o_idx, o_lab in enumerate(var_cfg.y_name):
                    for t_idx, t_lab in enumerate(treat_comp_label):
                        # A single continuous-treatment surface shows all adjacent contrasts.
                        if continuous and t_idx < len(treat_comp_label) - 1:
                            continue
                        for e_idx, e_lab in enumerate(effect_type_label):
                            figure_disc = figure_cont = None
                            if e_idx == 0:
                                effects = gate_z[:, o_idx, a_idx, t_idx]
                                ste = gate_z_se[:, o_idx, a_idx, t_idx]
                                ate_f = ate[o_idx, a_idx, t_idx]
                                ate_f_se = ate_se[o_idx, a_idx, t_idx]
                            else:
                                ate_f, ate_f_se = 0, None
                                if m_ate_yes and not p_cfg.gates_minus_previous:
                                    effects = gate_z_mate[:, o_idx, a_idx, t_idx]
                                    ste = gate_z_mate_se[:, o_idx, a_idx, t_idx]
                                else:
                                    effects = ste = None
                            z_values_f = var_x_values[z_name].copy()

                            if not continuous and effects is not None:
                                plot_effect = ('GATET' if gatet_yes and gate_type == 'GATE'
                                               else gate_type
                                               )
                                plot_reference = ('ATET' if gatet_yes and gate_type == 'GATE'
                                                  else 'ATE'
                                                  )
                                plot_effect = iv_lab + plot_effect
                                plot_reference = iv_lab + plot_reference
                                if e_idx == 1:
                                    if gate_type != 'GATE':
                                        plot_reference = f'avg.({plot_effect})'
                                    plot_effect = f'{plot_effect}-{plot_reference}'
                                    plot_reference = '_nolegend_'
                                ref_display = ('All' if a_idx == 0
                                               else f'T{ref_display_labels[a_idx]}')
                                title_parts = (f'{plot_effect}: {treat_comp_display[t_idx]}',
                                               f'Outcome: {o_lab}; grouped by: {z_name_}',
                                               f'Reference population: {ref_display}',
                                               )
                                display_title = '\n'.join(fill(part, width=70)
                                                         for part in title_parts)
                                prefix = f'{e_lab} {z_name_} {a_lab} {o_lab} '
                                table_prefixes.add(gate_file_stem(prefix))
                                figure_disc = make_gate_figures_discr(
                                    prefix + t_lab,
                                    z_name, z_values_f, z_type,
                                    effects=effects, stderr=ste, int_cfg=int_cfg, p_cfg=p_cfg,
                                    effect_label=plot_effect, reference_label=plot_reference,
                                    display_title=display_title,
                                    iv_labels=(treat_comp_display[t_idx], ref_display)
                                    if iv else None,
                                    ate=ate_f, ate_se=ate_f_se, gate_type=gate_type,
                                    z_smooth=z_smooth,
                                    x_values_unord_org=gate_est_dic['var_x_values_unord_org']
                                    )
                            if continuous and (e_idx == 0 or m_ate_yes):
                                if e_idx == 0:
                                    ate_f = ate[o_idx, a_idx, :]
                                    effects = gate_z[:, o_idx, a_idx, :]
                                else:
                                    ate_f = None
                                    effects = gate_z_mate[:, o_idx, a_idx, :]
                                figure_cont = make_gate_figures_cont(
                                    e_lab + ' ' + z_name_ + ' ' + a_lab + ' ' + o_lab, z_name,
                                    z_values_f,
                                    effects=effects, int_cfg=int_cfg, p_cfg=p_cfg, ate=ate_f,
                                    gate_type=gate_type, d_values=d_values_dr,
                                    z_type=z_type, z_smooth=z_smooth,
                                    x_values_unord_org=gate_est_dic['var_x_values_unord_org'],
                                    )
                            figure_file = figure_disc if figure_cont is None else figure_cont
                            reference_label = str(d_values_dr[0])
                            vs0 = continuous or t_lab.endswith('vs' + reference_label)
                            if a_idx == 0 and vs0 and ((m_ate_yes and e_idx == 1)
                                                       or (not m_ate_yes and e_idx == 0)
                                                       ):
                                figure_list.append(figure_file)

        gate[z_name_j], gate_se[z_name_j] = gate_z, gate_z_se
        if m_ate_yes:
            gate_diff[z_name_j] = gate_z_mate
            gate_se_diff[z_name_j] = gate_z_mate_se
        else:
            gate_diff = gate_se_diff = None
        if gen_cfg.with_output:
            if gate_type in ('CBGATE', 'BGATE'):
                mcf_ps.print_mcf(gen_cfg, txt, summary=True)
            else:
                mcf_ps.print_mcf(gen_cfg, txt_weight + txt, summary=False)
                mcf_ps.print_mcf(gen_cfg, txt, summary=True, non_summary=False)

    if gen_cfg.with_output and not continuous:
        gate_tables_nice(p_cfg, gate_est_dic['d_values'], gate_type=gate_type,
                         prefixes=table_prefixes,
                         treatment_names=treat_comp_display if mcf_.gen_tv_cfg.yes else None)

    return gate, gate_se, gate_diff, gate_se_diff, figure_list


def get_names_values(mcf_: 'ModifiedCausalForest',
                     gate_est_dic: dict,
                     bgate_est_dic: dict,
                     cbgate_est_dic: dict
                     ) -> dict:
    """Collect information about Gates for the final results dictionary."""
    if gate_est_dic is not None:
        est_dic = gate_est_dic
    elif bgate_est_dic is not None:
        est_dic = bgate_est_dic
    elif cbgate_est_dic is not None:
        est_dic = cbgate_est_dic
    else:
        est_dic = None
    gate_names_values = {'z_names_list': est_dic['var_cfg'].z_name}
    # for idx, z_name in enumerate(est_dic['var_cfg'].z_name):
    for z_name in est_dic['var_cfg'].z_name:
        if mcf_.var_x_type[z_name] > 0:
            values, _ = mcf_gp.recode_if_all_prime(est_dic['var_x_values'][z_name].copy(),
                                                   z_name,
                                                   est_dic['var_x_values_unord_org']
                                                   )
            var = mcf_ps.del_added_chars(z_name, prime=True)
            index_to_replace = gate_names_values['z_names_list'].index(z_name)
            gate_names_values['z_names_list'][index_to_replace] = var
        else:
            var = z_name
            values = est_dic['var_x_values'][z_name]

        gate_names_values[var] = values

    return gate_names_values


def gate_fig_file_helper(p_cfg: 'PCfg', gate_type: str, titel: str) -> tuple[Path, Path, Path]:
    """Get the Gate file names to save the figures."""
    match gate_type:
        case 'GATE' | 'CBGATE' | 'BGATE':
            prefix = gate_type.lower()
            file_name_jpeg = p_cfg.paths[f'{prefix}_fig_pfad_jpeg'] / f'{titel}.jpeg'
            file_name_pdf = p_cfg.paths[f'{prefix}_fig_pfad_pdf']/ f'{titel}.pdf'
            file_name_csv = p_cfg.paths[f'{prefix}_fig_pfad_csv'] / f'{titel}plotdat.csv'
        case _:
            file_name_jpeg = file_name_pdf = file_name_csv = None

    return file_name_jpeg, file_name_pdf, file_name_csv
