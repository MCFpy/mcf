"""
Contains general functions for printing and descriptive stats.

Created on Thu May 11 16:30:11 2023

@author: MLechner
# -*- coding: utf-8 -*-
"""
from dataclasses import is_dataclass, fields
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any, TYPE_CHECKING

from scipy.stats import norm
import pandas as pd
import numpy as np
from numpy.typing import NDArray

from mcf import mcf_general as mcf_gp
from mcf import mcf_general_sys as mcf_sys

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, VarCfg
    from mcf.mcf_init_predict import PCfg


def print_dic_values_all(mcf_: 'ModifiedCausalForest',
                         summary_top: bool = True,
                         summary_dic: bool = True,
                         train: bool = True,
                         title: str = '',
                         ) -> None:
    """Print the dictionaries."""
    txt = '=' * 100 + '\nModified Causal Forest: '
    txt += 'Training ' if train else 'Prediction '
    txt += title + '\n' + '-' * 100
    print_mcf(mcf_.gen_cfg, txt, summary=summary_top)
    print_dic_values(mcf_, summary=summary_dic, train=train)


def print_dic_values(mcf_: 'ModifiedCausalForest',
                     summary: bool = False,
                     train: bool | None = None
                     ) -> None:
    """Print values of dictionaries that determine module."""
    dic_list = []
    dic_name_list = []
    dc_list = [mcf_.ct_cfg, mcf_.cs_cfg, mcf_.int_cfg, mcf_.gen_cfg, mcf_.gen_tv_cfg, mcf_.dc_cfg,
               mcf_.fs_cfg, mcf_.lc_cfg, mcf_.low_mem_cfg,
               mcf_.var_cfg, mcf_.cf_cfg, mcf_.p_cfg, mcf_.p_ba_cfg, mcf_.post_cfg,
               ]
    dc_label_list = ['ct_cfg', 'cs_cfg', 'int_cfg', 'gen_cfg', 'gen_tv_cfg', 'dc_cfg',
                     'fs_cfg', 'lc_cfg', 'low_mem_cfg', 
                     'var_cfg', 'cf_cfg', 'p_cfg', 'p_ba_cfg', 'post_cfg',
                     ]
    if mcf_.sens_cfg is not None:
        dc_list.append(mcf_.sens_cfg)
        dc_label_list.append('sens_cfg')
    print_str_list = [string_dc(dc_inst, dc_label_list[idx]) for idx, dc_inst in enumerate(dc_list)]
    print_str = '\n'.join(print_str_list)
    print_mcf(mcf_.gen_cfg, print_str, summary=summary)

    # if mcf_.blind_dict is not None:
    #     dic_list.append('blind_dict')
    if not train:
        dic_list.extend([mcf_.var_x_type, mcf_.var_x_values])
        dic_name_list.extend(['var_x_type', 'var_x_values'])
    for dic, dic_name in zip(dic_list, dic_name_list):
        print_dic(dic, dic_name, mcf_.gen_cfg, summary=summary)
    print_mcf(mcf_.gen_cfg, '\n', summary=summary)


def desc_by_treatment(mcf_: 'ModifiedCausalForest',
                      data_df: pd.DataFrame,
                      summary: bool = False,
                      stage: int = 1,
                      subtreatments: bool = False,
                      ) -> None:
    """Descripe stats by treatment in different versions."""
    if stage == 1:
        variables_to_desc = [*mcf_.var_cfg.y_name, *mcf_.var_cfg.x_name_balance_test,]
    elif stage == 2:
        variables_to_desc = [*mcf_.var_cfg.y_name, *mcf_.var_cfg.x_name]
    else:
        variables_to_desc = [*mcf_.var_cfg.x_name]

    d_name = (mcf_.var_cfg.grid_nn_name if mcf_.gen_cfg.d_type == 'continuous'
              else mcf_.var_cfg.d_name
              )
    d_name_main = [d_name[0]] if mcf_.gen_tv_cfg.yes else d_name

    statistics_by_treatment(mcf_.gen_cfg, data_df, d_name_main, variables_to_desc,
                            only_next=mcf_.gen_cfg.d_type == 'continuous',
                            summary=summary, data_train_dic=mcf_.data_train_dict
                            )
    if subtreatments:
        main_treat_vals = np.sort(pd.unique(data_df[d_name[0]]))
        for treat in main_treat_vals:
            # data_sel_df = data_df.loc[data_df[d_name[0]] == treat]
            data_sel_df = data_df.loc[np.isclose(data_df[d_name[0]], treat,
                                                 atol=mcf_.int_cfg.zero_tol,
                                                 rtol=mcf_.int_cfg.zero_tol)
                                      ]
            txt = '\n' + '=' * 100
            txt += f'\nTreatment: {int(treat)}'
            txt += '\n' + '-' * 100
            print_mcf(mcf_.gen_cfg, txt, summary=summary)
            statistics_by_treatment(
                mcf_.gen_cfg, data_sel_df, [d_name[1]], variables_to_desc,
                only_next=mcf_.gen_cfg.d_type == 'continuous', summary=summary,
                data_train_dic=mcf_.data_train_dict
                )


def print_mcf(gen_cfg: 'GenCfg',
              *strings: str,
              summary: bool = False,
              non_summary: bool = True
              ) -> None:
    """Print output to different files and terminal."""
    if gen_cfg.print_to_terminal:
        print(*strings)
    if gen_cfg.print_to_file:
        if non_summary:
            print_f(gen_cfg.outfiletext, *strings)
        if summary:
            print_f(gen_cfg.outfilesummary, *strings)


def print_f(file_to_print_to: Path | str, *strings: str) -> None:
    """
    Print strings into file (substitute print function).

    Parameters
    ----------
    file_to_print : String, Path.
        Name of file to print to.
    *strings : Non-keyword arguments.

    Returns
    -------
    None.

    """
    with open(file_to_print_to, mode='a', encoding='utf-8') as file:
        file.write('\n')
        file.write(' '.join(str(text) for text in strings))


def print_dic(dic: dict,
              dic_name: str,
              gen_cfg: 'GenCfg',
              summary: bool = False,
              ) -> None:
    """Print dictionary in a simple way."""
    print_mcf(gen_cfg, '\n' + dic_name, '\n' + '- ' * 50, summary=summary)
    for keys, values in dic.items():
        if isinstance(values, (list, tuple)):
            if not values:
                values = ['Not available']
            if len(values) < 20:
                sss = [str(x) for x in values]
            else:
                sss = [str(values[0]), ' ... ', str(values[-1])]
            print_mcf(gen_cfg, keys, ':  ', ' '.join(sss), summary=summary)
        else:
            print_mcf(gen_cfg, keys, ':  ', values, summary=summary)


def string_dc(dc_instance: Any, label: str) -> str:
    """Return a readable one-per-line dump of a dataclass instance."""
    if not is_dataclass(dc_instance):
        raise TypeError('str_dc expects a dataclass instance')

    fs = fields(dc_instance)
    if not fs:
        return f'{dc_instance.__class__.__name__}()'

    name_w = max(len(f.name) for f in fs)
    lines = []
    for f in fs:
        val = getattr(dc_instance, f.name)
        lines.append(f'{label}.{f.name:<{name_w}} = {val!r}')

    return '\n'.join(lines)


def print_timing(gen_cfg: 'GenCfg',
                 title: str,
                 text: str,
                 time_diff: float,
                 summary: bool = False,
                 ) -> str:
    """Show date and duration of a programme and its different parts."""
    print_str = '\n' + '-' * 100 + '\n'
    print_str += f'{title} executed at: {datetime.now()}\n' + '- ' * 50
    for i in range(0, len(text), 1):
        print_str += '\n' + f'{text[i]} {timedelta(seconds=time_diff[i])}'
    print_str += '\n'  # + '-' * 100
    print_mcf(gen_cfg, print_str, summary=summary)

    return print_str


def print_descriptive_df(gen_cfg: 'GenCfg',
                         data_df: pd.DataFrame,
                         varnames: str = 'all',
                         summary: bool = False,
                         ) -> None:
    """Print descriptive statistics of a DataFrame."""
    data_sel = data_df[varnames] if varnames != 'all' else data_df
    desc_stat = data_sel.describe()
    if (varnames == 'all') or len(varnames) > 10:
        to_print_2 = desc_stat.transpose()
    else:
        to_print_2 = desc_stat
    with pd.option_context('display.max_rows', 500, 'display.max_columns', 500,
                           'display.expand_frame_repr', True, 'display.width', 150,
                           'chop_threshold', 1e-13
                           ):
        print_mcf(gen_cfg, '\nShort info on data used:\n' + '- ' * 50, summary=summary)
        to_print_1 = StringIO()
        data_sel.info(verbose=True, memory_usage='deep', buf=to_print_1, show_counts=True)
        print_mcf(gen_cfg,  to_print_1.getvalue(), summary=summary)
        print_mcf(gen_cfg, to_print_2, summary=summary)


def statistics_by_treatment(gen_cfg: 'GenCfg',
                            data_df: pd.DataFrame,
                            treat_name, var_name, *,
                            only_next: bool = False,
                            summary: bool = False,
                            median_yes: bool = True,
                            std_yes: bool = True,
                            balancing_yes: bool = True,
                            data_train_dic: dict | None = None
                            ) -> None:
    """Descriptive statistics by treatment status."""
    txt = '\n------------- Statistics by treatment status ------------------'
    print_mcf(gen_cfg, txt, summary=summary)
    data = data_df[treat_name+var_name]
    if data_train_dic is not None and len(data_train_dic) > 0:
        data = change_name_value_df(data,
                                    data_train_dic['prime_old_name_dict'],
                                    data_train_dic['prime_values_dict'],
                                    data_train_dic['unique_values_dict']
                                    )
        var_name = [data_train_dic['prime_old_name_dict'].get(item, item)
                    for item in var_name.copy()
                    ]
    mean = data.groupby(treat_name).mean(numeric_only=True)
    std = data.groupby(treat_name).std()
    count = data.groupby(treat_name).count()
    count2 = data[treat_name+[var_name[0]]].groupby(treat_name).count()
    with pd.option_context('display.max_rows', 500, 'display.max_columns', 500,
                           'display.expand_frame_repr', True, 'display.width', 150,
                           'chop_threshold', 1e-13
                           ):
        print_mcf(gen_cfg, 'Number of observations:', summary=summary)
        print_mcf(gen_cfg, count2.transpose(), summary=summary)
        print_mcf(gen_cfg, '\nMean', summary=summary)
        print_mcf(gen_cfg, mean.transpose(), summary=summary)
        if median_yes:
            print_mcf(gen_cfg, '\nMedian', summary=False)
            print_mcf(gen_cfg, data.groupby(treat_name).median().transpose(), summary=False)
        if std_yes:
            print_mcf(gen_cfg, '\nStandard deviation', summary=False)
            print_mcf(gen_cfg, std.transpose(), summary=False)
        if balancing_yes:
            balancing_tests(gen_cfg, mean, std, count,
                            only_next=only_next, summary=summary, subtitle='(descriptive)'
                            )


def balancing_tests(gen_cfg: 'GenCfg',
                    mean: pd.DataFrame,
                    std: pd.DataFrame,
                    count: pd.DataFrame, *,
                    only_next: bool = False,
                    summary: bool = False,
                    subtitle: str = ''
                    ) -> None:
    """Compute balancing tests."""
    std = std.replace(to_replace=0, value=-1)
    value_of_treat = list(reversed(mean.index))
    value_of_treat2 = value_of_treat[:]
    print_mcf(gen_cfg, '\n' + '-' * 100 + '\nBalancing tests ' + subtitle
              + '\n' + '- ' * 50, summary=summary)
    for i in value_of_treat:
        if i >= value_of_treat[-1]:
            value_of_treat2.remove(i)
            for j in value_of_treat2:
                mean_diff = mean.loc[i, :] - mean.loc[j, :]
                std_diff = np.sqrt((std.loc[i, :]**2) / count.loc[i]
                                   + (std.loc[j, :]**2) / count.loc[j]
                                   )
                t_diff = mean_diff.div(std_diff).abs()
                p_diff = 2 * norm.sf(t_diff) * 100
                stand_diff = mean_diff / np.sqrt((std.loc[i, :]**2 + std.loc[j, :]**2) / 2) * 100
                stand_diff.abs()
                if isinstance(i, (float, np.float16, np.float32, np.float64)):
                    txt = f'\nComparing treatments {i:>5.2f} and {j:>5.2f}'
                else:
                    txt = f'\nComparing treatments {i:>2d} and {j:>2d}'
                txt += '\nVariable                          Mean       Std'
                txt += '        t-val   p-val (%) Stand.Difference (%)'
                for jdx, val in enumerate(mean_diff):
                    txt += (f'\n{mean_diff.index[jdx]:30} {val:10.5f}'
                            f'{std_diff.iloc[jdx]:10.5f} {t_diff.iloc[jdx]:9.2f}'
                            f'{p_diff[jdx]:9.2f} {stand_diff.iloc[jdx]:9.2f}'
                            )
                print_mcf(gen_cfg, txt, summary=summary)
                if only_next:
                    break


def variable_features(mcf_: 'ModifiedCausalForest', summary: bool = False) -> None:
    """Show variables and their key features."""
    var_x_type, var_x_values = mcf_.var_x_type, mcf_.var_x_values
    txt = '\n' + '=' * 100 + '\nFeatures used to build causal forest\n'
    txt += '-' * 100
    for name in var_x_type.keys():
        txt += f'\n{name:20}   '
        if var_x_type[name] == 0:
            txt += 'Ordered   '
            if var_x_values[name]:
                if isinstance(var_x_values[name], (list, tuple, set, dict)):
                    for val in var_x_values[name]:
                        if isinstance(val, float):
                            txt += f'{val:>6.2f} '
                        else:
                            txt += f'{val:>6} '
                else:
                    txt += var_x_values[name]
            else:
                txt += 'Continuous'
        else:
            txt += f'Unordered {len(var_x_values[name])} different values'
    txt += '\n' + '-' * 100
    print_mcf(mcf_.gen_cfg, txt, summary=summary)


def print_efficiency_se_info() -> str:
    """Print inference information for efficient effect estimates."""
    return ('\nEfficient estimation: Point estimates average the two X-fitting '
            'estimates. For inference, the corresponding variances are averaged rather than '
            'estimating their covariance. The resulting variance estimate is conservative.'
            '\n' + '-' * 100
            )


def print_effect(est: NDArray[Any],
                 stderr: NDArray[Any] | None,
                 t_val: NDArray[Any] | None,
                 p_val: NDArray[Any] | None,
                 effect_list: list[Any], *,
                 add_title: str | None = None,
                 continuous: bool = False,
                 print_first_line: bool = True,
                 print_last_line: bool = True,
                 small_p_val_only: bool = False,
                 no_comparison: bool = False,
                 gen_tv_cfg_yes: bool = False,
                 report_rows: list[tuple[str, list[str]]] | None = None,
                 ) -> str:
    """Print treatment effects.

    Parameters
    ----------
    est : Numpy array. Point estimate.
    stderr : Numpy array. Standard error.
    t_val : Numpy array. t/z-value.
    p_val : Numpy array. p-value.
    effect_list : List of Int. Treatment values involved in comparison.
    add_title : None or string. Additional title.
    continuous : Boolean. True if treatment is continuous.
    print_first_line : Boolean. If False, do not print first line. Default is True.
    small_p_val_only :Boolean. If True, print effects only if p_value is less than 10%.
                               Default is False.
    no_comparison : Boolean, optional. Do not print comparisons.
    ...

    Returns
    -------
    print_str : String. String version of output.
    """
    print_str = ''
    if print_first_line:
        if add_title is None:
            print_str += '\nComparison                Estimate'
            if stderr is not None:
                print_str += '   Standard error t-value   p-value'
        else:
            print_str += f'Comparison {add_title}              Estimate'
            if stderr is not None:
                print_str += '   Standard error t-value   p-value'
        print_str += '\n' + '- ' * 50
    print_str += '\n' + ''
    for j in range(np.size(est)):
        if small_p_val_only and p_val[j] > 0.1:
            continue
        if no_comparison:
            if continuous:
                compf = f'{effect_list[j]:<22.5f}'
            else:
                compf = f'{effect_list[j]:<22}'
        else:
            if continuous:
                compf = f'{effect_list[j][0]:<9.5f} vs {effect_list[j][1]:>9.5f}'
            else:
                compf = f'{effect_list[j][0]:<9} vs {effect_list[j][1]:>9}'
        if report_rows is not None:
            report_row_start = len(print_str) + len(compf) + 1
        print_str += compf + ' '
        print_str += f'{est[j]:12.6f}'

        if stderr is not None:
            print_str += f'  {stderr[j]:12.6f} '
            print_str += f'{t_val[j]:8.2f}  {p_val[j]:8.3%} '
            if p_val[j] < 0.001:
                print_str += '****'
            elif p_val[j] < 0.01:
                print_str += ' ***'
            elif p_val[j] < 0.05:
                print_str += '  **'
            elif p_val[j] < 0.1:
                print_str += '   *'

        if report_rows is not None:
            cells = print_str[report_row_start:].split()
            if stderr is not None and len(cells) == 4:
                cells.append('')
            label = compf.strip() if no_comparison else ' '.join(compf.split())
            report_rows.append((label, cells))

        print_str += '\n'

    if print_last_line:
        print_str += '- ' * 50
        if gen_tv_cfg_yes:
            print_str += print_se_tv_warning()

    return print_str


def print_se_tv_warning() -> str:
    """Print warning about standard errors in version estimation."""
    print_str = ('\nStandard errors for comparisons of versions within the same main treatment are '
                 '\napproximations and may be unreliabe.'
                 )
    print_str += '\n' + '- ' * 50

    return print_str


def effect_to_csv(est: NDArray[Any],
                  stderr: NDArray[Any],
                  t_val: NDArray[Any],
                  p_val: NDArray[Any],
                  effect_list: list[list[str]] | NDArray[Any], *,
                  path: Path | None = None,
                  label: str | None = None
                  ) -> None:
    """Save effects to csv files.

    Parameters
    ----------
    est : Numpy array. Point estimate.
    stderr : Numpy array. Standard error.
    t_val : Numpy array. t/z-value.
    p_val : Numpy array. p-value.
    effect_list : Treatment codes or pairs of formatted version labels.
    pfad: Pathlib object. Path to which the save csv-File is saved to.
          Default is None.
    label: String. Label for filename. Default is None.

    Returns
    -------
    None.
    """
    file_tmp = label + '.csv' if isinstance(label, str) else 'effect.csv'
    file = path / (file_tmp if isinstance(path, str) else file_tmp)
    mcf_sys.delete_file_if_exists(file)
    names_est, names_se, names_tval, names_pval = [], [], [], []
    for j in range(np.size(est)):
        if isinstance(effect_list[j][0], str):
            effect_name = f'{effect_list[j][0]}vs{effect_list[j][1]}'
        else:
            effect_name = str(effect_list[j][0]) + str(effect_list[j][1])
        names_est.append('ATE_' + effect_name)
        if stderr is not None:
            names_se.append('ATE_SE_' + effect_name)
            names_tval.append('ATE_t_' + effect_name)
            names_pval.append('ATE_p_' + effect_name)
    if stderr is None:
        names = names_est
        match est:
            case list() | tuple() as seq: data = seq
            case float() | int() as x:    data = [x]
            case np.ndarray() as arr:     data = np.reshape(arr, (1, -1))
            case _:
                raise TypeError('Unknown data type for saving effects to file.')

    else:
        names = names_est + names_se + names_tval + names_pval
        match est:
            case list() | tuple() as seq:
                data = seq + stderr + t_val + p_val
            case float() | int() as x:
                data = [x, stderr, t_val, p_val]
            case np.ndarray() as arr:
                data = np.concatenate((arr, stderr, t_val, p_val))
                data = np.reshape(data, (1, -1))
            case _:
                raise TypeError('Unknown data type for saving effects to file.')

    data_df = pd.DataFrame(data, columns=names)
    data_df.to_csv(file, index=False)


def print_se_info(cluster_std: bool,
                  se_boot: int,
                  additional_info: str | None = None
                  ) -> str:
    """Print some info on computation of standard errors."""
    print_str = ''
    if cluster_std:
        if se_boot > 0:
            print_str += '\nClustered standard errors by bootstrap.'
        else:
            print_str += '\nClustered standard errors by group aggregation.'
        print_str += '\n' + '-' * 100 + '\n'
    if se_boot > 0:
        print_str += f'Bootstrap replications: {se_boot:d}' + '\n' + '-' * 100
    if additional_info is not None:
        print_str += '\n' + additional_info

    return print_str


def txt_weight_stat(*, nonzero: NDArray[Any],
                    equalzero: NDArray[Any],
                    mean_nonzero: NDArray[Any],
                    std_nonzero: NDArray[Any],
                    gini_all: NDArray[Any],
                    gini_nonzero: NDArray[Any],
                    share_largest_q: NDArray[Any],
                    sum_larger: NDArray[Any],
                    obs_larger: NDArray[Any],
                    gen_cfg: 'GenCfg',
                    p_cfg: 'PCfg',
                    share_censored: NDArray[Any] | float | int = 0,
                    continuous: bool = False,
                    d_values_cont: bool | None = None
                    ) -> None:
    """Print the weight statistics.

    Parameters
    ----------
    nonzero : Numpy array.
    equalzero : Numpy array.
    mean_nonzero : Numpy array.
    std_nonzero : Numpy array.
    gini_all : Numpy array.
    gini_nonzero : Numpy array.
    share_largest_q : Numpy array.
    sum_larger : Numpy array.
    obs_larger : Numpy array.
    gen_cfg : GenCfg dataclass. Parameters.
    p_cfg : PCfg dataclass. Parameters.
    share_censored: Numpy array. Default is 0.
    continuous : Boolean. Default is False.
    d_values_cont : Boolean. Default is None.

    Returns
    -------
    None.

    """
    d_values = d_values_cont if continuous else gen_cfg.d_values
    txt = ''
    for j, d_value in enumerate(d_values):
        if continuous:
            if j != round(len(d_values)/2):  # print only for 1 value in middle
                continue
        txt += '\n' + '- ' * 50 + f'\nTreatment group: {d_value:<4}\n'
        txt += '- ' * 50
        txt += (f'\n# of weights <> 0: {round(nonzero[j], 2):<6} '
                f'# of weights = 0: {round(equalzero[j], 2):<6} '
                f'Mean of non-zero weights: {mean_nonzero[j]:7.4f} '
                f'Std of non-zero weights: {std_nonzero[j]:7.4f}'
                )
        txt += ('\nGini coefficient (incl. weights=0):                        '
                f'{gini_all[j]:7.2f}'
                )
        txt += ('\nGini coefficient (non-zero weights > 0):                   '
                f'{gini_nonzero[j]:7.2f}'
                )
        txt += ('\nShare of 1% / 5% / 10% largest weights of all weights <> 0:'
                f'{share_largest_q[j, 0]:7.2f}% {share_largest_q[j, 1]:7.2f}%'
                f' {share_largest_q[j, 2]:7.2f}%'
                )
        txt += '\nShare of abs(weights) > 0.5,0.25,0.1,...,0.01 (among w<>0): '
        for i in range(len(p_cfg.q_w)):
            txt += f'{sum_larger[j, i]:7.2f}%'
        txt += '\nShare of obs. with abs(weights)>0.5, ..., 0.01 (among w<>0):'
        for i in range(len(p_cfg.q_w)):
            txt += f'{obs_larger[j, i]:7.2f}%'
        if np.size(share_censored) > 1:
            txt += ('\nShare of weights censored at'
                    f' {p_cfg.max_weight_share:8.2%}: {share_censored[j]:8.4%}'
                    )
    txt += '\n' + '=' * 100

    return txt


def print_iate(iate: NDArray[Any],
               iate_se: NDArray[Any] | None, *,
               iate_p: NDArray[Any] | None,
               effect_list: list[list[str]] | NDArray[Any],
               gen_cfg: 'GenCfg',
               p_cfg: 'PCfg',
               var_cfg: 'VarCfg',
               gen_tv_cfg_yes: bool = False,
               extra_title: str = '',
               zero_tol: float = 1e-10,
               report_tables: list[tuple[str, int, pd.DataFrame]] | None = None,
               ) -> tuple[str, str]:
    """Print statistics for the two types of IATEs.

    Parameters
    ----------
    iate : 4D Numpy array. Effects. (obs x outcome x effects x type_of_effect)
    iate_se : 4D Numpy array. Standard errors.
    iate_t : 4D Numpy array.
    iate_p : 4D Numpy array.
    effect_list : List. Names of effects.
    gen_cfg : GenCfg dataclass. Parameters.
    p_cfg : PCfg dataclass. Control paramaters.
    var_cfg : VarCfg Dataclass. Variables.
    reg_round : Boolean. True if regular estimation round. Default is True.

    Returns
    -------
    txt : String. Text to print.

    """
    no_outcomes = np.size(iate, axis=1)
    n_obs = len(iate)
    str_f, str_m, str_l = '=' * 100, '-' * 100, '- ' * 50
    print_str = ('\n' + str_f + '\nDescriptives for IATE estimation '
                 + extra_title + '\n' + str_m)
    print_str_short = ''
    iterator = 2 if p_cfg.iate_m_ate else 1

    for types in range(iterator):
        if types == 0:
            effect_title = '\nEffect: IATE\n' + str_l
        else:
            effect_title = '\nEffect: IATE minus ATE ' + '(weights not censored)\n' + str_l
        print_str += effect_title
        print_str_short += effect_title
        for o_idx in range(no_outcomes):
            y_name = var_cfg.y_name[o_idx]
            if len(y_name) > 3 and y_name[-3:] == '_lc':
                y_name = y_name[:-3]
            string = f'\nOutcome variable: {y_name}\n'
            print_str_short += string
            print_str += string + str_l
            str1 = '\nComparison           Mean       Median         Std'
            if p_cfg.iate_se:
                string = str1 + '  Effect > 0  mean(SE)  sig 10%   sig 5%   sig 1%'
            else:
                string = str1 + '  Effect > 0'
            print_str_short += string + '\n'
            print_str += string
            table_rows: list[list[str]] = []
            table_index: list[str] = []
            for jdx, effects in enumerate(effect_list):
                fdstring = (f'{effects[0]:<9.5f} vs {effects[1]:>9.5f}'
                            if gen_cfg.d_type == 'continuous'
                            else f'{effects[0]:<4} vs {effects[1]:>4} '
                            )
                string = '\n' + fdstring
                est = iate[:, o_idx, jdx, types].reshape(-1)
                if p_cfg.iate_se:
                    stderr = iate_se[:, o_idx, jdx, types].reshape(-1)
                    p_val = iate_p[:, o_idx, jdx, types].reshape(-1)
                string += (f'{np.mean(est):12.5f} {np.median(est):12.5f}'
                           f' {np.std(est):12.5f} '
                           f'{np.count_nonzero(est > zero_tol) / n_obs:7.2%}'
                           )
                if p_cfg.iate_se:
                    string += (f' {np.mean(stderr):12.5f}'
                               f' {np.count_nonzero(p_val < 0.1)/n_obs:8.2%}'
                               f' {np.count_nonzero(p_val < 0.05)/n_obs:8.2%}'
                               f' {np.count_nonzero(p_val < 0.01)/n_obs:8.2%}'
                               )
                if report_tables is not None:
                    table_index.append(' '.join(fdstring.split()))
                    table_rows.append(string[1 + len(fdstring):].split())
                print_str_short += string
                print_str += string
            if report_tables is not None:
                columns = ['Mean', 'Median', 'Std', 'Effect > 0']
                if p_cfg.iate_se:
                    columns += ['Mean SE', 'sig 10%', 'sig 5%', 'sig 1%']
                table_df = pd.DataFrame(table_rows, index=table_index, columns=columns)
                report_tables.append((y_name, types, table_df))
        print_str += '\n' + str_m + '\n'
    print_str += '\n' + str_m
    if p_cfg.iate_se:
        print_str += '\n' + print_se_info(p_cfg.cluster_std, p_cfg.se_boot_iate)

        if gen_cfg.iate_eff:
            print_str += print_efficiency_se_info()

        print_str += print_minus_ate_info(gen_cfg.weighted, gate_or_iate='IATE')

        if gen_tv_cfg_yes:
            print_str += print_se_tv_warning()

    return print_str, print_str_short


def print_minus_ate_info(weighted: bool,
                         gate_or_iate: str = 'GATE'
                         ) -> str:
    """Print info about effects minus ATE."""
    print_str = ('Weights used for comparison with ATE are not truncated. '
                 f'Therefore, {gate_or_iate}s - ATE may not aggregate to 0.'
                 + '\n' + '-' * 100
                 )
    if weighted:
        print_str += ('Such differences may be particulary pronounced when sampling weights are '
                      'used.'
                      )
    return print_str


def print_effect_z(g_r: list[Any] | tuple[Any],
                   gm_r: list[Any] | tuple[Any],
                   z_values: list[int | float],
                   gate_str: str,
                   ate_str: str, *,
                   gates_minus_previous: bool = False,
                   iv: bool = False,
                   qiate: bool = False,
                   comparison_labels: list[str] | None = None,
                   gmopp_r: list[Any] | None = None,
                   z_values_org: list | None = None,
                   z_smooth: bool = False,
                   gen_tv_cfg_yes: bool = False,
                   ) -> str:
    """Print treatment effects."""
    no_of_effect_per_z = np.size(g_r[0][0])
    qiate_no_se = qiate and g_r[0][1] is None
    if gates_minus_previous:
        print_str = ('- ' * 50 + f'\n                   {gate_str}'
                     + f'                                {gate_str}(change)')
    else:
        if qiate:
            print_str = ('- ' * 50 + '\n                   QIATE(q)    '
                         '                            QIATE(q) - QIATE(0.5)'
                         '                    QIATE(q) - QIATE(1-q)')
        else:
            lgate_str = 'L' + gate_str if iv else gate_str
            print_str = ('- ' * 50 + f'\n                   {lgate_str}'
                         f'                                {lgate_str} - '
                         f'{ate_str}')
    if qiate_no_se:
        print_str += ('\nComparison Quantile          Est'
                      '                    Est'
                      '                     Est\n'
                      + '- ' * 50 + '\n'
                      )
    elif qiate:
        print_str += ('\nComparison Quantile    Est         SE  t-val   p-val'
                      + '         Est        SE  t-val   p-val'
                      + '         Est        SE  t-val   p-val\n'
                      + '- ' * 50 + '\n'
                      )
    else:
        print_str += ('\nComparison      Z      Est         SE  t-val   p-val'
                      + '         Est        SE  t-val   p-val\n' + '- ' * 50
                      + '\n')
    if z_values_org is not None:
        z_values, _ = mcf_gp.recode_if_all_prime(z_values, None, z_values_org)
    if qiate or z_smooth:
        prec = find_precision(z_values)
        labels = [f'{value:.{prec}f}' for value in z_values]
    else:
        # Keep the actual category labels, including integers outside float64 precision.
        labels = [str(value) for value in z_values]
    for j in range(no_of_effect_per_z):
        for zind, z_val in enumerate(z_values):
            treat_s = (f'{g_r[zind][4][j][0]:<3} vs {g_r[zind][4][j][1]:>3}'
                       if comparison_labels is None else comparison_labels[j])
            val_s = f' {labels[zind]:>6} '

            if qiate_no_se:
                est_s = f'{g_r[zind][0][j]:>14.5f}'
                est_m_s = f'{gm_r[zind][0][j]:>23.5f}' if gm_r is not None else ' ' * 23
                if gmopp_r is None:
                    est_opp_s = ' ' * 24
                elif 0.4999 < z_val < 0.501:
                    est_opp_s = f'{0:>24.5f}'
                else:
                    est_opp_s = f'{gmopp_r[zind][0][j]:>24.5f}'

                print_str += treat_s + val_s + est_s + est_m_s + est_opp_s + '\n'
                continue

            estse_s = f'{g_r[zind][0][j]:>9.5f}  {g_r[zind][1][j]:>9.5f}'
            t_p_s = f'{g_r[zind][2][j]:>6.2f}  {g_r[zind][3][j]:>6.2%}'
            s_s = stars(g_r[zind][3][j])
            if gm_r is not None:
                estsem_s = f'{gm_r[zind][0][j]:>9.5f}  {gm_r[zind][1][j]:>9.5f}'
                tm_p_s = f'{gm_r[zind][2][j]:>6.2f}  {gm_r[zind][3][j]:>6.2%}'
                sm_s = stars(gm_r[zind][3][j])
            else:
                estsem_s = tm_p_s = sm_s = ' '
            if gmopp_r is not None:
                if 0.4999 < z_val < 0.501:
                    estsemopp_s = f'{0:>9.5f}  {0:>9.5f}'
                    tmopp_p_s = f'{0:>6.2f}  {1:>6.2%}'
                    smopp_s = stars(100)
                else:
                    estsemopp_s = f'{gmopp_r[zind][0][j]:>9.5f}  {gmopp_r[zind][1][j]:>9.5f}'
                    tmopp_p_s = f'{gmopp_r[zind][2][j]:>6.2f}  {gmopp_r[zind][3][j]:>6.2%}'
                    smopp_s = stars(gmopp_r[zind][3][j])
            else:
                estsemopp_s = tmopp_p_s = smopp_s = ' '
            print_str += (treat_s + val_s + estse_s + t_p_s + s_s
                          + estsem_s + tm_p_s + sm_s
                          + estsemopp_s + tmopp_p_s + smopp_s
                          + '\n'
                          )
        if j < no_of_effect_per_z-1:
            print_str += '- ' * 50 + '\n'
    if not qiate:
        print_str += '-' * 100
        print_str += ('\nShown values of Z may represent the order of the '
                      'values (starting with 0) instead of the original values.'
                      )
        print_str += '\n' + '-' * 100

    if gen_tv_cfg_yes:
        print_str += print_se_tv_warning()

    return print_str


def find_precision(values: NDArray[Any]):
    """Find precision so that all values can be differentiated in printing."""
    len_v = len(np.unique(values))
    precision = 20
    for prec in range(20):
        rounded = np.around(values, decimals=prec)
        if len(set(rounded)) == len_v:  # all unique
            precision = prec            # + 2
            break

    return precision


def stars(pval: np.floating | float) -> str:
    """Create string with stars for p-values."""
    if pval < 0.001:
        return '****'
    if pval < 0.01:
        return ' ***'
    if pval < 0.05:
        return '  **'
    if pval < 0.1:
        return '   *'

    return '    '


def del_added_chars(name: str, prime: bool = False, catv: bool = False) -> str:
    """Remove added indicators for primes and categoricals for printing."""
    if prime and name.endswith('_prime'):
        name = name[:-6]
    elif catv and name.endswith('catv'):
        name = name[:-4]

    return name


def change_name_value_df(indata_df: pd.DataFrame,
                         in_out_name_dict: dict,
                         indata_value: dict,
                         outdata_value: dict,
                         ) -> pd.DataFrame:
    """Change names and values of primes back to original (discrete values."""
    # Rename columns
    # outdata_df = indata_df.rename(columns=in_out_name_dict, inplace=False)
    outdata_df = indata_df.copy()
    for (in_name, out_name) in in_out_name_dict.items():
        if in_name in outdata_df.columns:
            if out_name not in outdata_df.columns:
                outdata_df[out_name] = outdata_df[in_name].replace(
                    indata_value[in_name], outdata_value[out_name])
            outdata_df = outdata_df.drop(in_name, axis=1)

    return outdata_df


def version_treatment_map(mcf_: 'ModifiedCausalForest') -> dict[int, tuple[Any, int]]:
    """Map each effect code to its original main treatment and version, in fitted order."""
    pairs = mcf_.gen_tv_cfg.d_all_values
    codes = mcf_.gen_tv_cfg.d_all_values_one_label
    if pairs is None or codes is None:
        raise ValueError('Treatment/version metadata are required for effect labels.')
    main_name = mcf_.var_cfg.d_name[0]
    main_labels = {code: value for value, code in mcf_.var_cfg.d_value_mapping[main_name].items()}
    return {int(code): (main_labels[main], int(version))
            for code, (main, version) in zip(codes, pairs, strict=True)}


def version_display_labels(version_map: dict[int, tuple[Any, int]],
                           ) -> tuple[list[str], dict[str, str]]:
    """Format main-treatment and effect-code labels, distinguishing numeric and text levels."""
    main_labels = {main: str(main) for main, _ in version_map.values()}
    if len(set(main_labels.values())) < len(main_labels):
        main_labels = {main: repr(main) if isinstance(main, str) else label
                       for main, label in main_labels.items()}
    effect_labels = {str(code): f'T{main_labels[main]}/V{version}'
                     for code, (main, version) in version_map.items()}
    return list(main_labels.values()), effect_labels


def iv_treatment_labels(mcf_: 'ModifiedCausalForest') -> list[str]:
    """Format original binary treatment labels in fitted order for IV reports."""
    d_name = mcf_.var_cfg.d_name[0]
    mapping = mcf_.var_cfg.d_value_mapping.get(d_name, {})
    originals = {code: label for label, code in mapping.items()}
    values = [originals.get(code, code) for code in mcf_.gen_cfg.d_values]
    labels = [str(value) for value in values]
    if len(set(labels)) != len(labels):
        labels = [repr(value) if isinstance(value, str) else str(value) for value in values]
    return labels


def treatment_label_map(mcf_: 'ModifiedCausalForest') -> dict[str, str]:
    """Map discrete effect codes to treatment and, where present, version labels."""
    tv_cfg = mcf_.gen_tv_cfg
    if not tv_cfg.yes:
        return {str(value): f'T{value}' for value in mcf_.gen_cfg.d_values}

    return version_display_labels(version_treatment_map(mcf_))[1]
