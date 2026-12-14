"""Created on Fri Dec  8 13:42:19 2023.

Contains classes and methods needed for mcf and optimal policy reporting.

# -*- coding: utf-8 -*-

@author: MLechner
"""
from bisect import bisect
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import t

from mcf.mcf_estimation import compute_inference
from mcf.mcf_print_stats import version_display_labels
from mcf.optpolicy_main import OptimalPolicyVersions

if TYPE_CHECKING:
    from mcf.reporting import McfOptPolReport
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init_predict import PCfg
    from mcf.mcf_init import GenCfg, GenTvCfg


def general(rep_o: 'McfOptPolReport') -> str:
    """Provide basic information."""
    def basic_helper(outpath: Path | str | None,
                     outfiletext: Path | str | None,
                     outfilesummary: Path | str | None,
                     titel: str,
                     mcf: bool = False,
                     ) -> str:
        """Create method-specific output string."""
        help_txt = '\n\n' + titel + f'\nAll outputs: {outpath}'
        if mcf:
            help_txt += ('\nSubdirectories with figures and data are named "ate_iate", "gate", '
                         '"bgate", and "common support" and contain the content indicated by their '
                         'name. '
                         )
        help_txt += f'\nDetailed text output: {outfiletext}\nSummary text output: {outfilesummary}'

        return help_txt

    txt = ('\nWelcome to the mcf estimation and optimal policy package.'
           '\nThis report provides you with a summary of specifications and results. More '
           'detailed information can be found in the respective output files. Figures and data are '
           'provided in the output path in csv-format. This will partly allow you to recreate the '
           'figures on your own.'
           )
    pre_titel = 'Output path information for '
    if rep_o.mcf_o is not None:
        txt += basic_helper(rep_o.mcf_o.gen_cfg.outpath,
                            rep_o.mcf_o.gen_cfg.outfiletext,
                            rep_o.mcf_o.gen_cfg.outfilesummary,
                            pre_titel + 'MCF ESTIMATION', mcf=True
                            )
    if rep_o.sens_o is not None:
        txt += basic_helper(rep_o.sens_o.gen_cfg.outpath,
                            rep_o.sens_o.gen_cfg.outfiletext,
                            rep_o.sens_o.gen_cfg.outfilesummary,
                            pre_titel + 'SENSITIVITY ANALYSIS'
                            )
    if rep_o.opt_o is not None:
        if isinstance(rep_o.opt_o, OptimalPolicyVersions):
            loc = rep_o.opt_o.optp
            if isinstance(loc, list):
                loc = loc[0]
            location = loc.gen_cfg
        else:
            location = rep_o.opt_o.gen_cfg
        txt += basic_helper(location.outpath,
                            location.outfiletext,
                            location.outfilesummary,
                            pre_titel + 'OPTIMAL POLICY ANALYSIS'
                            )
    txt += '\n' * 2 + 'BACKGROUND\n'
    if rep_o.mcf_o is not None:
        txt += ('\nESTIMATION OF EFFECTS'
                '\nThe MCF is a comprehensive causal machine learning estimator for the estimation '
                'of treatment effects at various levels of granularity, from the average effect at '
                'the population level to very fine grained effects at the (almost) individual '
                'level. Since most effects at the higher levels are obtained from lower level '
                'effects, all effects are internally consistent. Recently, the basic package has '
                'been extended to cover new average effects (like Balanced Group Average Treatment '
                'Effects, BGATEs, see Bearth and Lechner, 2025, and Quantile Individualized '
                'Average Treatment Effects, QIATE, see Kutz and Lechner, 2025) as well as for an '
                'optimal policy (decision) module. '
                '\nEffect estimation is implemented for identification by unconfoundedness and '
                'instrumental variables. While unconfoundedness estimation can deal with multiple '
                'treatments, instrumental variable estimation is (currently) restricted to binary '
                'instruments and binary treatments. '
                '\nThe basis of the MCF estimator is the causal forest suggested by Wager and '
                'Athey (2018). Their estimator has been changed in several dimensions which are '
                'described in Lechner (2018). The main changes relate to the objective function as '
                'well as to the aggreation of effects. Lechner and Mareckova (2025a) provide the '
                'MCF\'s asymptotic guarantees for the case of unconfoundedness. '
                'Based on asymptotic '
                'theory and a large simulation study, they also compare the MCF to other '
                'approaches like the Generalized Random Forest (GRF, Athey, Tibshirani, Wager, 2019'
                ') and Double Machine Learning (DML, Chernozhukov, Chetverikov, Demirer, Duflo, '
                'Hansen, Newey, Robins, 2018, Knaus, 2022). In this comparison the MCF faired very '
                'well, in particular, but not only, for heterogeneity estimation. Some operational '
                'issues of the MCF are discussed in Bodory, Busshof, Lechner (2022) and Bodory, '
                'Mascolo, and Lechner (2024). There are several empirical studies in different '
                'fields using the MCF, like Cockx, Lechner, Boolens (2023), Boller, Lechner, Okasa '
                '(2025), or Audrino, Chassot, Huang, Knaus, Lechner, Ortega (2024), for example.'
                '\nThe asymptotic guarantees (and some finite sample behaviour) of the '
                'instrumental variable version of the MCF is discussed in Lechner and Mareckova '
                '(2025b). '
                )
        txt += '\n' * 2 + 'References'
        txt += ('\n- Athey, S., J. Tibshirani, S. Wager (2019): Generalized Random Forests, The '
                'Annals of Statistics,  47, 1148-1178.'
                '\n- Athey, S., S. Wager (2019): Estimating Treatment Effects '
                'with Causal Forests: An Application,  Observational Studies, 5, 21-35.'
                'Audrino, F., J. Chassot, C. Huang, M. Knaus, M. Lechner, and J.P. Ortega (2024): '
                'How does post-earnings announcement sentiment affect firms\' dynamics? New '
                'evidence from causal machine learning, Journal of Financial Econometrics, 22, '
                '1184, 575-604.'
                '\n- Bearth, N., and M. Lechner (2025): Causal Machine '
                'Learning for Moderation Effects, Journal of Business & Economic Statistics. '
                '\n- Boller, D., M. Lechner, and G. Okasa (2025): '
                'The effect of sport in online dating: evidence from causal '
                'machine learning, Humanities and Social Sciences Communications, 2025,12:39.'
                '\n- Bodory, H., H. Busshoff, M. Lechner (2023): High Resolution Treatment Effects '
                'Estimation:  Uncovering Effect Heterogeneities with the Modified Causal Forest, '
                'Entropy, 24, 1039. '
                '\n- Bodory, H., F. Mascolo, M. Lechner (2024): Enabling Decision Making with the '
                'Modified Causal Forest: Policy Trees for Treatment Assignment, Algorithm, 17, 318.'
                '\n- Chernozhukov, V., D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, '
                'J. Robins (2018): Double/debiased  machine learning for treatment and structural '
                'parameters, Econometrics Journal,  21, C1-C68.'
                '\n- Cockx, B., M. Lechner, J. Bollens (2023): Priority to unemployed immigrants? '
                'A causal machine  learning evaluation of training in Belgium, Labour Economics, '
                '80, Article 102306.'
                '\n- Knaus, M. (2022): Double Machine Learning based Program Evaluation under '
                'Unconfoundedness,  Econometrics Journal. '
                '\n- Kutz, J, and M. Lechner (2025): Quantile '
                'Individualized Average Treatment Effects, arXiv.'
                '\n- Lechner, M. (2018): Modified Causal Forests for '
                'Estimating Heterogeneous Causal Effects, arXiv.'
                '\n- Lechner, M. (2023): Causal Machine Learning and its Use '
                'for Public Policy, Swiss Journal of  Economics & Statistics, 159:8.'
                '\n- Lechner, M., J. Mareckova (2025): Comprehensive Causal Machine Learning, '
                'arXiv.'
                '\n- Lechner, M., J. Mareckova (2026): Comprehensive Causal '
                'Machine Learning with Instrumental Variables,  arXiv. '
                '\n- Wager, S., S. Athey (2018): Estimation & Inference of Heterogeneous Treatment '
                'Effects using  Random Forests, Journal of the American Statistical Association, '
                '113:523, 1228-1242.'
                )
        if rep_o.mcf_o.gen_cfg.any_eff:
            estimators_list = []
            if rep_o.mcf_o.gen_cfg.ate_eff:
                estimators_list.append('ATE')
            if rep_o.mcf_o.gen_cfg.gate_eff:
                estimators_list.append('GATEs')
            if rep_o.mcf_o.gen_cfg.iate_eff:
                estimators_list.append('IATEs')
            if rep_o.mcf_o.gen_cfg.qiate_eff:
                estimators_list.append('QIATEs')
            txt += ('\n' * 2 + 'INCREASED EFFICIENCY'
                    '\nIn order to increase the efficiency of the effect estimation of the '
                    f'{", ".join(estimators_list)}, a second set of effects is computed by '
                    'reversing the role of the two samples used to build the forest and to '
                    'populate it with the outcome information. The resulting two effects are '
                    'averaged to obtain a more precise estimator. '
                    )
            if rep_o.mcf_o.gen_cfg.iv:
                txt += ('\nThe IV stage estimates pool the two requested rounds. The global LATE '
                        'table describes inference for their ratio.')
            else:
                txt += ('\nInference in this case is conservative as standard errors are obtained '
                        'from the average variances of the two estimation runs.')
    if rep_o.sens_o is not None:
        txt += ('\n\nSENSITIVITY'
                + '\nSensitivity analysis is currently experimental and not (yet) documented here.'
                )
    if rep_o.opt_o is not None:
        txt += ('\nThe optimal policy module offers three (basic) algorithms that can be used to '
                'exploit fine grained knowledge about effect heterogeneity to obtain decision '
                'rules. The current version is implemented for discrete treatments only. '
                '\nThere is also an option for different fairness adjustments, as well as an '
                'option to take into account estimation risk.'
                '\n\nThe BEST_POLICY_SCORE algorithm starts by assigning each unit to the '
                'treatment with the highest policy score net of treatment costs. Without '
                'binding treatment-share constraints, this maximizes the mean policy score '
                'net of costs. When restrictions are specified, additional restricted '
                'allocations are constructed using several allocation rules. '
                'This algorithm is computationally not burdensome. However, it will not be '
                'easy to understand how the implied rules depends on the features of the unit. Its '
                'statistical properties are also not clear (for estimated treatment '
                'heterogeneity) and there is a certain danger of overfitting, which could lead to '
                'an unsatisfactory out-of-training-sample performance. '
                '\n\nThe BPS_CLASSIFIER classifier algorithm runs a classifier for each of the '
                'allocations obtained by the BEST_POLICY_SCORE algorithm. One advantage of this '
                'approach compared to the BEST_POLICY_SCORE algorithm is that prediction of the '
                'allocation of (new) observations is fast because it does not require to recompute '
                'the policy score (as it is the case with the BEST_POLICY_SCORE algorithm). The '
                'specific classifier is selected among four different classifiers from '
                'scikit-learn: a neural network, AdaBoost, and two classification random forests. '
                'Both forests use a minimum leaf size of 2; their minimum sample counts required '
                'to split an internal node are 2 and 5. The selection is made '
                'according to the out-of-sample performance of the Accuracy Score of scikit-learn.'
                '\n\nThe POLICY TREE algorithm builds optimal shallow decision trees. While these '
                'trees are unlikely to lead to gloablly optimal allocations, and are '
                'computationally much more expensive, they have the advantage that the decision '
                'rule is much easier to understand and that some statistical properties are known, '
                'at least for certain versions of such decision trees (e.g., Zhou, Athey, Wager, '
                '2023). The basic algorithmic implementation follows the recursive algorithm '
                'suggested by Zhou, Athey, Wager (2023) with three (more substantial) deviations '
                '(=extensions).'
                '\nExtension 1: Since using One Hot Encoding for categorical variables may lead to '
                'rather extreme leaves for such variables with many different values when '
                'building (shallow) trees (splitting one value against the rest), a more '
                'sophisticated procedure is used that allows to have several values of the '
                'categorical variables on both sides of the split.'
                '\nExtension 2: Constraints are allowed for. They are handled in a sequential '
                'manner: First, an approximate treatment-specific cost vector is obtained and used '
                'to adjust the policy score accordingly. Second, trees that violate the '
                'constraints are removed (to some extent, optional). '
                '\nExtensions 3: There are several options implemented to reduce the computational '
                'burden, which are discussed below in the section showing the implementation of '
                'the policy score. '
                )

        txt += ('\n' * 2 + 'References'
                '\n-Zhou, Z., S. Athey, S. Wager (2023): Offline Multi-Action Policy Learning: '
                'Generalization and Optimization, Operations Research, INFORMS, 71(1), 148-183.'
                )
    return txt


def sensitivity(sens_o: 'ModifiedCausalForest', empty_lines_end: int) -> str:
    """Sensitivity part of description."""
    if sens_o.sens_cfg.reference_population is None:
        ref_pop = 'the largest treatment'
    else:
        ref_pop = f'treatment {sens_o.sens_cfg.reference_population}'
    txt = ('\nMETHOD'
           '\nThis sensitivity analysis is based on a placebo-like experiment: '
           '\n(1) Using a random forest classifier, probabilities into the different treatments '
           f'are estimated. Predictions are based on {sens_o.sens_cfg.cv_k}-fold cross-fitting. '
           f'\n(2) All observations that do not belong to {ref_pop} are deleted. '
           '\n(3) The conditional treatment probabilities are used to simulate treatments on the '
           'remaining observations. These treatments should feature the same selectivity as the '
           'original data but with a zero treatment effect. '
           '\n(4) Training is performed on this reduced data and the usual effects are estimated. '
           'Ideally, they are close to zero. '
           '\n(5) If the results dictionary of the prediction method is passed to the sensitivity '
           'method, and if it includes estimated IATEs, the same data as in the estimation is '
           'used. In this case the estimated IATEs are compared to the placebo IATEs. This '
           'indicates in which regions of the IATEs violations may take place.'
           )
    txt += '\n' * 2 + 'APPLICATION'
    txt += f'\nThe following scenarions are investigated: {", ".join(sens_o.sens_cfg.scenarios)}'

    if sens_o.sens_cfg.replications > 1:
        txt += (f'\nSimulations are repeated {sens_o.sens_cfg.replications} times and results '
                'are averaged to reduce simulation noise.'
                )
    txt += f'\nPath for all output files: \n   {sens_o.gen_cfg.outpath}\n'

    if sens_o.sens_cfg.cbgate:
        txt += '\nCBGATE is investigated. '
        txt += 'Output is contained in the output files.'
    if sens_o.sens_cfg.bgate:
        txt += '\nBGATE is investigated. '
        txt += 'Output is contained in the output files.'
    if sens_o.sens_cfg.iate:
        txt += ('\nIATEs are investigated. If estimated IATEs are available, '
                'then plots comparing placebo IATEs with estimated IATEs are presented below. '
                )
        txt += 'Further statistics are contained in the output files.'
    if sens_o.sens_cfg.iate_se:
        txt += '\nStandard errors for IATEs are available. Output is contained in the output files.'

    txt += '\n' * 2 + 'IMPORTANT REMARK'
    txt += ('\nThis sensitivity analysis is experimental, rudimentary, and not yet fully tested '
            '(although it appears to work fine in tests so far). In the future, it will be '
            'expanded and improved. '
            )
    sens_txt_ate = sens_o.report.get('sens_txt_ate')
    if sens_txt_ate is not None and not sens_o.report.get('sens_ate_tables'):
        txt += '\n\nRESULTS: ATE\n' + sens_txt_ate
    if sens_o.report['sens_plots_iate'] is not None:
        txt += '\n\nRESULTS: Plots of estimated and placebo IATEs\n'

    return txt + '\n' * empty_lines_end


def mcf_general(mcf_o: 'ModifiedCausalForest', empty_lines_end: int, iv: bool) -> str:
    """Collect general mcf information."""
    mtot = mcf_o.cf_cfg.mtot  # 1 standard
    prog_score = mcf_o.cf_cfg.match_nn_prog_score
    if prog_score:
        matching = ('Prognostic-score matching is requested. If the number of matching '
                    'variables after dummy encoding is less than twice the number of groups '
                    'being matched, Mahalanobis matching on the covariates is used.'
                    )
    else:
        matching = 'Nearest neighbour matching uses Mahalanobis distance on the covariates.'

    txt = '\nMETHOD\n'
    if iv:
        txt += ('The instrumental variable method is used. MCFs are run for the first stage and '
                'the reduced form.\n'
                )
    if mtot == 1:
        txt += 'The standard MCF method is used for forest building. ' + matching
    else:
        txt += 'Nonstandard method for training the MCF is used. ARE YOU SURE THIS WAS ON PURPOSE?'

    txt += f'\nFeature selection is {"" if mcf_o.fs_cfg.yes else "not "}used.'
    txt += f'\nLocal centering is {"" if mcf_o.lc_cfg.yes else "not "} used.'
    txt += f'\nCommon support is {"" if mcf_o.cs_cfg.type_ > 0 else "not "}enforced.'

    txt += '\n\nVARIABLES'
    y_name = [y[:-3] if y[-3:] == '_lc' else y for y in mcf_o.var_cfg.y_name]
    out = 'Outcome' if len(y_name) == 1 else 'Outcomes'
    txt += f'\n{out}: {", ".join(y_name)}'
    if mcf_o.gen_cfg.d_type == 'continuous':
        d_values = [str(val) for val in mcf_o.ct_cfg.d_values_dr_np]
    else:
        d_values = [str(val) for val in mcf_o.gen_cfg.d_values]
    txt += f'\nTreatment: {mcf_o.var_cfg.d_name[0]} (with values {" ".join(d_values)})'
    if iv:
        txt += f'\nInstrument: {mcf_o.var_cfg.iv_name[0]}'
    conf = 'instrument confounders' if iv else 'confounders'
    if mcf_o.var_cfg.x_name_ord:
        txt += (f'\nOrdered {conf}:  {", ".join(mcf_o.var_cfg.x_name_ord)}')
    if mcf_o.var_cfg.x_name_unord:
        var = [y[:-6] if y.endswith('_prime') else y for y in mcf_o.var_cfg.x_name_unord]
        txt += f'\nUnordered (categorical) {conf}: {", ".join(var)}'
    if mcf_o.var_cfg.z_name_cont:
        txt += f'\nContinuous heterogeneity variables: {", ".join(mcf_o.var_cfg.z_name_cont)}'
    if mcf_o.var_cfg.z_name_ord:
        txt += ('\nOrdered heterogeneity variables (few values, continuous '
                f'variables are discretized): {", ".join(mcf_o.var_cfg.z_name_ord)}')
    if mcf_o.var_cfg.z_name_unord:
        var = [y[:-6] if y.endswith('_prime') else y for y in mcf_o.var_cfg.z_name_unord]
        txt += f'\nUnordered heterogeneity variables:  {", ".join(var)}'
    if mcf_o.var_cfg.x_name_balance_test and mcf_o.p_cfg.bt_yes:
        var = [y[:-6] if y.endswith('_prime') else y for y in mcf_o.var_cfg.x_name_balance_test]
        txt += f'\nVariables to check balancing: {", ".join(var)}'
    if mcf_o.var_cfg.x_name_balance_bgate:
        txt += ('\nVariables to balance the distribution for the BGATE: '
                f' {", ".join(mcf_o.var_cfg.x_name_balance_bgate)}')
    if mcf_o.gen_cfg.weighted:
        txt += f'\n\nWeighting used. Weights are contained in {mcf_o.var_cfg.w_name[0]}'
    if mcf_o.p_cfg.cluster_std:
        txt += ('\n\nClustered standard errors used. Clusters are contained in'
                f' {mcf_o.var_cfg.cluster_name[0]}')
    if mcf_o.gen_cfg.panel_data:
        txt += '\n\nPanel data used.'

    effects = add_effects(mcf_o.p_cfg, mcf_o.gen_cfg)
    txt += f'\n\nEFFECTS CONFIGURED\n{", ".join(effects)}'

    if mcf_o.var_cfg.z_name_unord or mcf_o.var_cfg.x_name_unord:
        txt += '\n' * 2 + 'NOTE on unordered variables: '
        txt += ('\nOne-hot-encoding (dummy variables) is not used as it is expected to perform '
                'poorly with trees: It may lead to splits of one category versus all other '
                'categories. Instead the approach used is analogous to the one discussed in '
                'Chapter 9.2.4 of Hastie, Tibshirani, Friedmann (2013), The Elements of '
                'Statistical Learning, 2nd edition. '
                )
    return txt + '\n' * empty_lines_end


def mcf_iate_analyse(mcf_o: 'ModifiedCausalForest',
                     empty_lines_end: int,
                     iv: bool = False
                     ) -> tuple[str, object | None, str, str, pd.DataFrame | None]:
    """Create text, table, and figures for ate estimation."""
    txt = '\n' * 2 + 'This section contains parts of the descriptive analysis  of the '
    txt += 'LIATEs. ' if iv else 'IATEs. '
    txt += ('More detailed tables and figures are contained in the output files and directories. '
            'When enabled, additional outputs include variable importance statistics from '
            'regression random forests and results from regression trees. These analyses use '
            'the estimated effects as dependent variables and the available confounders and '
            'heterogeneity variables as features. '
            )
    if iv:
        txt += ('\nFigures relate to the distributions of the LIATEs as well '
                'as to the IATEs for the first stage and the reduced form. '
                )
    figure_note = '\n' * empty_lines_end
    knn_text = ''
    if (mcf_o.report.get('knn_table') is not None
            and mcf_o.report['knn_table'] is not None):
        knn_text = '\n' * 2 + 'K-MEANS CLUSTERING'
        knn_text += '\nThe sample is divided using k-means clustering based on the estimated '
        knn_text += 'LIATEs' if iv else 'IATEs'
        knn_text += ('. The number of clusters is determined by maximizing the Average Silhouette '
                     'Score on a given grid. The following table shows the means of the '
                     )
        knn_text += 'LIATEs' if iv else 'IATEs'
        knn_text += ', potential outcomes, and the features in these clusters, respectively.'
        if mcf_o.post_cfg.kmeans_single:
            knn_text += ('There are also results for clustering according to single effects only. '
                         'These results are contained in the respective .txt-files.'
                         )
    if mcf_o.report.get('fig_iate') is not None:
        fig_iate = mcf_o.report['fig_iate']
    else:
        fig_iate = None

    knn_table = None if mcf_o.report.get('knn_table') is None else mcf_o.report['knn_table']
    knn_text += '\n' * empty_lines_end

    return txt, fig_iate, figure_note, knn_text, knn_table


def mcf_iate_part1(mcf_o: 'ModifiedCausalForest',
                   empty_lines_end: int,
                   iv: bool = False
                   ) -> str:
    """Text basic descriptives of IATEs."""
    txt = '\n' * 2 + 'This section contains parts of the descriptive analysis of the '
    txt += 'LIATEs. ' if iv else 'IATEs. '
    txt += 'Use the analyse method to obtain more descriptives of the '
    txt += 'LIATEs, ' if iv else 'IATEs, '
    txt += 'like their distribution, and their relations to the features.'

    if not mcf_o.report.get('iate_tables'):
        txt += '\n' * 2 + 'RESULTS' + '\n' + mcf_o.report['iate_text']

    return txt + '\n' * empty_lines_end


def mcf_balance(empty_lines_end: int, iv: bool = False) -> str:
    """Text balancing tests."""
    txt = '\n' * 2 + 'Balancing tests are experimental. See the output files for the results.'
    if iv:
        txt += 'Balancing tests are for 1st stage and reduced form only.'

    return txt + '\n' * empty_lines_end


def mcf_gate(mcf_o: 'ModifiedCausalForest',
             empty_lines_end: int,
             gate_type: str = 'gate',
             iv: bool = False
             ) -> tuple[list, str, str]:
    """Create text, table, and figures for gate estimation."""
    txt = ('Note: Detailed tables and figures for additional effects are '
           'contained in the output files and output directories. '
           )
    if gate_type == 'gate' and mcf_o.p_cfg.gatet:
        txt += ('Similarly, figures and tables of the effects for the '
                'different treatment groups are contained in the output files and directories.'
                )
    if iv:
        txt += 'Estimated effects are Group Averaged Local Complier Effects. '
        figure_list = mcf_o.report['fig_' + gate_type + '_local']
    else:
        figure_list = mcf_o.report['fig_' + gate_type]

    if gate_type == 'bgate':
        txt_bgate = ('\nVariables to balance the distribution for the BGATE: '
                     f' {", ".join(mcf_o.var_cfg.x_name_balance_bgate)}')
        return_tuple = (figure_list, txt + '\n' * empty_lines_end, txt_bgate)
    else:
        return_tuple = (figure_list, txt + '\n' * empty_lines_end)
    return return_tuple


def mcf_ate_proc(mcf_o: 'ModifiedCausalForest',
                 empty_lines_end: int,
                 iv: bool = False,
                 alloc: bool = False
                 ) -> tuple[str, list | tuple, list | tuple | None, int]:
    """Create text and table for ate estimation."""
    p_cfg = mcf_o.p_cfg
    txt = ''
    if p_cfg.se_boot_ate:
        txt += ('\n\nMETHOD'
                f'\nBootstrap standard errors with {p_cfg.se_boot_ate} replications. '
                )
    txt += '\n' * 2 + 'RESULT '
    tables_results_extra = None
    if iv:
        tables_results_local = tables_results_global = None
        txt_local = txt_global = None
        txt += '\n'
        if global_iv := 'mcf_pred_results_global' in mcf_o.report:
            txt_global = 'Local Average Treatment Effects for Global Compliers'
            tables_results_global = build_ate_table(mcf_o,
                                                    alloc=alloc,
                                                    iv_local=False,
                                                    iv_global=True
                                                    )
        if local_iv := 'mcf_pred_results_local' in mcf_o.report:
            txt_local = 'Averaged Local Complier Effects'
            tables_results_local = build_ate_table(mcf_o,
                                                   alloc=alloc,
                                                   iv_local=True,
                                                   iv_global=False
                                                   )
        if local_iv and global_iv:
            txt += '(1) ' + txt_global + ' (2) ' + txt_local
            tables_results = tables_results_global
            tables_results_extra = tables_results_local
        elif local_iv:
            txt += txt_local
            tables_results = tables_results_local
        elif global_iv:
            txt += txt_global
            tables_results = tables_results_global
        else:
            tables_results = None

    else:
        tables_results = build_ate_table(mcf_o,
                                         alloc=alloc,
                                         iv_local=False,
                                         iv_global=False
                                         )  # List:One Table per outcome
    table_note = results_table_note(p_cfg.atet, alloc)
    if iv and global_iv and not p_cfg.ate_no_se_only:
        se_target = mcf_o.report['mcf_pred_results_global'].get('ate_se_target')
        if se_target == 'joint_fixed_forest_weights':
            table_note += (' For global complier effects, standard errors and tests include the '
                           'estimated first stage and its covariance with the reduced form. '
                           'Inference conditions on the fitted weights and prediction sample.')
        elif se_target == 'conditional_on_fitted_first_stage':
            table_note += (' For global complier effects, the standard errors and tests hold the '
                           'fitted first-stage effect fixed.')

    return txt, tables_results, tables_results_extra, table_note + '\n' * empty_lines_end


def mcf_welfare_alloc(mcf_o: 'ModifiedCausalForest', empty_lines_end: int) -> str:
    """Create text and table for welfare estimation of different allocations."""
    if mcf_o.report.get('alloc_welfare_tables'):
        return '\n' * empty_lines_end

    return mcf_o.report['alloc_welfare_allocations'] + '\n' * empty_lines_end


def results_table_note(treatment_specific: bool, alloc: bool = False) -> str:
    """Create Note for results tables."""
    table_note = (' *, **, ***, **** denote significance at the 10%, 5%, 1%, 0.1% level. The '
                  'results for the '
                  )
    if alloc:
        table_note += 'average '
    else:
        table_note += 'potential '
    table_note += 'outcomes '
    if treatment_specific and not alloc:
        table_note += 'and the treatment specific effects'
    table_note += 'can be found in the output files.'

    return table_note


def build_ate_table(mcf_o: 'ModifiedCausalForest',
                    alloc: bool = False,
                    iv_local: bool = False,
                    iv_global: bool = False
                    ) -> list:
    """Build table for ATE estimation as DataFrame."""
    if alloc and 'alloc_mcf_pred_results' in mcf_o.report:
        dic = mcf_o.report['alloc_mcf_pred_results']
    elif iv_local:
        dic = mcf_o.report['mcf_pred_results_local']
    elif iv_global:
        dic = mcf_o.report['mcf_pred_results_global']
    else:
        dic = mcf_o.report['mcf_pred_results']
    ate, ate_se = dic['ate'], dic['ate_se']
    version_map = dic.get('effect_treatment_map')
    if version_map:
        _, labels = version_display_labels(version_map)
        ate_effect_list = [f'{labels[str(left)]} vs {labels[str(right)]}'
                           for left, right in dic['ate_effect_list']]
    else:
        ate_effect_list = [f'{left} vs {right}' for left, right in dic['ate_effect_list']]
    # 3D numpy arrays, outcome, treatment population, 3rd element compariosn
    table_list = []
    for o_idx in range(ate.shape[0]):
        ate_1d = ate[o_idx, 0, :].reshape(-1, 1)
        ate_se_1d = ate_se[o_idx, 0, :].reshape(-1, 1)
        if iv_global and dic.get('ate_se_target') == 'joint_fixed_forest_weights':
            _, t_val, p_val = compute_inference(ate_1d, np.square(ate_se_1d))
        else:
            t_val = np.abs(ate_1d / ate_se_1d)
            p_val = t.sf(t_val, 1000000) * 2
        p_stars = [p_star_string(float(val)) for val in p_val.ravel()]
        ate_1d = np.round(ate_1d, 3)
        ate_se_1d = np.round(ate_se_1d, 3)
        t_val = np.round(t_val, 2)
        p_val = np.round(p_val * 100, 2)
        col1_name = 'Difference' if alloc else 'Effect'
        table1_df = pd.DataFrame(data=np.concatenate((ate_1d, ate_se_1d, t_val, p_val), axis=1),
                                 index=ate_effect_list,
                                 columns=(col1_name, 'SE', 't-val', 'p_val (%)'),
                                 )
        table2_df = pd.DataFrame(data=p_stars, index=ate_effect_list, columns=('Sig.', ))
        table_df = pd.concat((table1_df, table2_df,), axis=1)
        table_list.append(table_df)

    return table_list


def p_star_string(p_val: float) -> str:
    """Create stars for p values."""
    cuts = [0.001, 0.01, 0.05, 0.1]
    stars = ['****', ' ***', '  **', '   *', '    ']

    return stars[bisect(cuts, p_val)]


def ba_inference_text(mcf_o: 'ModifiedCausalForest', *, alloc: bool = False) -> str:
    """Describe the actual variance method for each requested bias-adjusted effect."""
    ba_cfg, p_cfg = mcf_o.p_ba_cfg, mcf_o.p_cfg
    if not ba_cfg.yes:
        return ''
    if p_cfg.ate_no_se_only and not alloc:
        return '\nStandard errors were not requested.'
    residual = getattr(ba_cfg, 'se_method', 'weight') == 'residual'
    effect_settings = [('Policy values' if alloc else 'ATE', p_cfg.se_boot_ate)]
    if not alloc:
        if p_cfg.gate or p_cfg.bgate or p_cfg.cbgate:
            effect_settings.append(('GATEs', p_cfg.se_boot_gate))
        if p_cfg.iate and p_cfg.iate_se:
            effect_settings.append(('IATEs', p_cfg.se_boot_iate))
    methods = []
    residual_used = False
    for effect, bootstrap in effect_settings:
        if bootstrap and bootstrap > 1:
            method = f'bootstrap ({bootstrap} replications)'
        elif residual:
            method = 'auxiliary-residual variance'
            residual_used = True
        else:
            method = 'existing weight-based variance'
        methods.append(f'{effect}: {method}')
    txt = '\nBias-adjusted inference. ' + '; '.join(methods) + '.'
    if residual_used:
        group = 'treatment-version' if mcf_o.gen_tv_cfg.yes else 'treatment'
        txt += ('\nAnalytic variances combine squared final contrast weights with squared '
                f'residuals from {group}-specific outcome predictors fitted on the construction '
                'sample. Residuals are reused across prediction targets. This estimates the '
                'conditional outcome-noise component.')
    return txt


def mcf_results(mcf_o: 'ModifiedCausalForest',
                empty_lines_end: int,
                iv: bool = False,
                alloc: bool = False
                ) -> str:
    """Text some general remarks about the estimation process."""
    p_cfg = mcf_o.p_cfg
    txt = '\n' * 2 + 'GENERAL REMARKS'
    if alloc:
        txt += ('\nMean values and their standard error are computed for various user-provided '
                'treatment allocations . These values are based on aggregating the respective '
                'estimated potential outcomes. '
                )
    else:
        txt += ('\nThe following results for the different parameters are all based on the same '
                'causal forests (CF). The combination of the CF with the potentially new data '
                'provided leads to weight matrices. These matrices may be large requiring some '
                'computational optimisations, such as processing them in batches and saving them '
                'in a sparse matrix format. One advantage of this approach is that aggregated '
                'effects '
                )
        txt += '(LATE, LGATE, LBGATE) ' if iv else '(ATE, GATE, BGATE) '
        txt += 'can be computed by aggregation of the weights used for the '
    if alloc:
        txt += 'Thus a high internal consistency is preserved.'
    else:
        if iv:
            txt += ('LIATE when local IV aggregation is used. This produces LGATEs and '
                    'averaged local complier effects. '
                    '\nFor each reference population, global IV aggregation pools the reduced-'
                    'form and first-stage effects across forest chunks and estimation rounds. '
                    'Their ratio gives the global LATE. It can differ from the averaged local '
                    'complier effect when individual first stages differ.'
                    )
        else:
            txt += ('IATE. Thus a high internal consistency is preserved in the sense that IATEs '
                    'will aggregate to GATEs, which in turn will aggregate to ATEs.'
                    )
    if p_cfg.max_weight_share < 1 or p_cfg.choice_based_sampling:
        txt += '\n' * 2 + 'ESTIMATION'
    if p_cfg.max_weight_share < 1:
        txt += ('\nWeights of individual training observations are truncated '
                f'at {p_cfg.max_weight_share:4.2%}. '
                )
        if alloc:
            txt += 'No truncation of weights for value differences.'
        else:
            txt += 'Aggregation of '
            txt += ('LIATEs to averaged local complier effects and LGATEs' if iv
                    else 'IATEs to ATE and GATEs'
                    )
            txt += ' may not be exact due to weight truncation.'
    if p_cfg.choice_based_sampling:
        probs = ', '.join(str(prob) for prob in p_cfg.choice_based_probs)
        txt += f'\nChoice-based sampling by treatment uses probabilities {probs}.'
    txt += '\n' * 2 + 'INFERENCE'
    joint_late = iv and (mcf_o.report.get('mcf_pred_results_global', {}).get('ate_se_target')
                         == 'joint_fixed_forest_weights')
    if joint_late and not p_cfg.ate_no_se_only:
        txt += ('\nFor the global LATE, donor contributions to both estimated stages are pooled '
                'across chunks and estimation rounds. Inference conditions on the fitted weights, '
                'nuisance models and prediction sample.')
        if p_cfg.se_boot_ate > 1:
            txt += (' The multiplier bootstrap assigns one random sign per donor or cluster '
                    'in each replication.')
        else:
            txt += ' The joint variance uses the squared donor or cluster contributions.'
        txt += '\nInference for the separate stages and local effects follows.'
    ba_text = ba_inference_text(mcf_o, alloc=alloc)
    if ba_text:
        txt += ba_text
    else:
        txt += ('\nInference is based on the weight matrix. Bootstrap inference, when enabled '
                'for an effect type, estimates variance from repeated resampling. '
                'For the standard analytical variance estimator, '
                )
        if not p_cfg.cond_var:
            txt += 'the unconditional variance of weighted outcomes is used.'
        else:
            txt += 'conditional moments are estimated using '
            if p_cfg.knn:
                txt += 'k-nearest neighbours.'
            else:
                txt += 'Nadaraya-Watson kernel regression.'
    if p_cfg.cluster_std:
        txt += ('\nStandard errors are clustered. '
                f'Cluster variable: {", ".join(mcf_o.var_cfg.cluster_name)}. '
                'For effects with bootstrap inference enabled, entire clusters are resampled. '
                'Otherwise, variance estimation uses aggregation within clusters.'
                )
    if not (iv or alloc):
        txt += '\n' * 2 + 'NOTE'
        txt += ('\nTreatment effects for specific treatment groups (so-called treatment effects on '
                'the treated or non-treated) can only be provided if the data provided for '
                'prediction contains a treatment variable (which is not required for the other '
                'effects).'
                )
    return txt + '\n' * empty_lines_end


def mcf_prediction(mcf_o: 'ModifiedCausalForest', empty_lines_end: int) -> str:
    """Create the general text for predictions."""
    txt = (f'Prediction is configured to use up to {mcf_o.gen_cfg.mp_parallel} CPU '
           f'{"cores" if mcf_o.gen_cfg.mp_parallel > 1 else "core"}.'
           )
    if mcf_o.int_cfg.cuda and mcf_o.p_cfg.iate:
        if mcf_o.gen_tv_cfg.yes and mcf_o.p_ba_cfg.yes:
            txt += '\nBias-adjusted treatment-version IATEs were computed on the CPU.'
        else:
            txt += '\nCUDA is enabled for eligible IATE predictions.'
        if mcf_o.low_mem_cfg.yes and not (mcf_o.gen_tv_cfg.yes and mcf_o.p_ba_cfg.yes):
            txt += ' The selected GPUs process the prediction rows of each weight chunk.'

    return txt + '\n' * empty_lines_end


def mcf_forest(mcf_o: 'ModifiedCausalForest', empty_lines_end: int, iv: bool = False) -> str:
    """Text the forest method."""
    if iv:
        dc_1st = mcf_o.iv_mcf['firststage'].cf_cfg
        dc_redf = mcf_o.iv_mcf['reducedform'].cf_cfg
        rep_1st, rep_redf = mcf_o.report['cf_1st'], mcf_o.report['cf_redf']
        dc, rep = dc_redf, rep_redf
    else:
        dc, rep = mcf_o.cf_cfg, mcf_o.report['cf']

    txt = '\n' * 2 + 'METHOD and tuning parameters'
    if iv:
        txt += ('\nThe method used for forest building for the 1st stage is '
                f'{dc_1st.estimator_str}. {dc_redf.estimator_str} is used for the reduced form. '
                )
    else:
        txt += f'\n{dc.estimator_str} is used for forest building.'

    if dc.compare_only_to_zero:
        txt += ('MSE is only computed for IATEs comparing all treatments to the first (control) '
                'treatment.'
                )
    if iv:
        txt += (f'\nThe causal forest consists of {dc_1st.boot}, {dc_redf.boot} (1st stage, '
                'reduced form) trees.'
                f'\nThe minimum leaf size is {rep_1st["n_min"]}, {rep_redf["n_min"]}.'
                '\nThe baseline number of candidate variables per split is '
                f'{rep_1st["m_split"]}, {rep_redf["m_split"]}.'
                '\nThe share of data used in the subsamples for forest '
                f'building is {rep_1st["f_share_build"]:4.0%}, {rep_redf["f_share_build"]:4.0%}.'
                '\nThe share of the data used in the subsamples for forest '
                f'evaluation (outcomes) is {rep_1st["f_share_fill"]:4.0%}, '
                f'{rep_redf["f_share_fill"]:4.0%}.'
                f'\nAlpha regularity is set to {rep_1st["alpha"]:3.0%}, '
                f'{rep_redf["alpha"]:3.0%}. '
                f'\n\n{rep_1st["y_name_tree"]}, {rep_redf["y_name_tree"]} are the outcome variable '
                'used for splitting. '
                )
    else:
        txt += (f'\nThe causal forest consists of {dc.boot} trees. '
                f'\nThe minimum leaf size is {rep["n_min"]}. '
                '\nThe baseline number of candidate variables per split is '
                f'{rep["m_split"]}. '
                '\nThe share of data used in the subsamples for forest '
                f'building is {rep["f_share_build"]:4.0%}.'
                '\nThe share of the data used in the subsamples for forest '
                f'evaluation (outcomes) is {rep["f_share_fill"]:4.0%}.'
                f'\nAlpha regularity is set to {rep["alpha"]:3.0%}.'
                f'\n\n{rep["y_name_tree"]} is the outcome variable used for splitting '
                )
    if mcf_o.lc_cfg.yes:
        txt += '(locally centered).'
    var = rep["Features"].replace('_prime', '')
    txt += f'\nThe features used for splitting are {var}.'

    txt += '\n' * 2 + 'CHARACTERISTICS OF THE TRAINED CAUSAL FORESTS'
    if iv:
        txt += (f'\nEach tree has on average {rep_1st["leaves_mean"]:5.2f}, '
                f'{rep_redf["leaves_mean"]:5.2f} (1st stage, reduced form) leaves. '
                f'\nEach leaf contains on average {rep_1st["obs_leaf_mean"]:4.1f}, '
                f'{rep_redf["obs_leaf_mean"]:4.1f}  observations. The median # of observations per '
                f'leaf is {rep_1st["obs_leaf_med"]:2.0f}, {rep_redf["obs_leaf_med"]:2.0f}. '
                f'\nThe smallest leaves have {rep_1st["obs_leaf_min"]:2.0f}, '
                f'{rep_redf["obs_leaf_min"]:2.0f} observations.'
                f'\nThe largest leaf has {rep_1st["obs_leaf_max"]:3.0f}, '
                f'{rep_redf["obs_leaf_max"]:3.0f} observations.'
                f'\n{rep_1st["share_leaf_merged"]:5.2%}, {rep_redf["share_leaf_merged"]:5.2%} of '
                'the leaves were merged when populating the forest with outcomes. Note that '
                'the data used populating the leaves are from the honesty sample for the reduced '
                'form, while the 1st stage is using the same data as was used to build the trees '
                '(thus, it is not honest). '
                )
    else:
        txt += (f'\nEach tree has on average {rep["leaves_mean"]:5.2f} leaves. '
                f'\nEach leaf contains on average {rep["obs_leaf_mean"]:4.1f} observations. The '
                f'median # of observations per leaf is {rep["obs_leaf_med"]:2.0f}. '
                f'\nThe smallest leaves have {rep["obs_leaf_min"]:2.0f} observations.'
                f'\nThe largest leaf has {rep["obs_leaf_max"]:3.0f} observations.'
                )
        txt += (f'\n{rep["share_leaf_merged"]:5.2%} of the leaves were merged '
                'when populating the forest with outcomes from the honesty sample.'
                )
    if dc.folds > 1 or mcf_o.gen_cfg.iate_eff:
        txt += '\n' * 2 + 'NOTE'
        if dc.folds > 1 and mcf_o.gen_cfg.iate_eff:
            txt += 'S'
        if dc.folds > 1:
            txt += (f'\nTo reduce computational demands, data is randomly splitted in {dc.folds} '
                    'folds. In each fold, forests and effects are estimated. Subsequently, effects '
                    f'are averaged over the {dc.folds} folds.'
                    )
        if mcf_o.gen_cfg.iate_eff:
            txt += ('\nFor the estimation of the "efficient" IATEs, the role of the samples used '
                    'for building the forest and populating it are reversed. Subsequently, the two '
                    'sets of estimates for the IATEs are averaged.'
                    )
    return txt + '\n' * empty_lines_end


def mcf_local_center(mcf_o: 'ModifiedCausalForest',
                     empty_lines_end: int,
                     iv: bool = False
                     ) -> str:
    """Text the local centering results."""
    lc_cfg = mcf_o.lc_cfg
    txt = ('\nMETHOD'
           '\nLocal centering predicts the outcome conditional on the features '
           '(without the treatment). '
           )
    if lc_cfg.estimator == 'automatic':
        txt += ('The regression method is selected by minimizing out-of-sample mean squared '
                'error for the first outcome, '
                )
        if lc_cfg.cs_cv:
            txt += f'using {lc_cfg.cs_cv_k}-fold cross-validation. '
        else:
            txt += 'using a held-out validation sample. '
    else:
        txt += f'The specified regression method is {lc_cfg.estimator}. '

    txt += ('Further details are contained in '
            f'{mcf_o.gen_cfg.outfiletext}. '
            '\nThe respective out-of-sample predictions are subtracted from the observed outcome '
            'in the training data used to build the forest. '
            )
    if mcf_o.lc_cfg.cs_cv:
        txt += ('These out-of-sample predictions are generated by '
                f'{mcf_o.lc_cfg.cs_cv_k}-fold cross-validation.'
                )
    else:
        txt += (f'\n{mcf_o.lc_cfg.cs_share:5.2%} of the training data is used for local centering '
                'only.'
                )
    txt += '\n\nRESULTS'
    if iv:
        txt += f'\nOut-of-sample fit (1st stage) for {mcf_o.report["lc_r2_1st"]} '
        txt += f'\nOut-of-sample fit (reduced form) for {mcf_o.report["lc_r2_redform"]} '
    else:
        txt += f'\nOut-of-sample fit for {mcf_o.report["lc_r2"]} '

    return txt + '\n' * empty_lines_end


def mcf_common_support(mcf_o: 'ModifiedCausalForest',
                       empty_lines_end: int,
                       train: bool = True,
                       iv: bool = False,
                       alloc: bool = False
                       ) -> str:
    """Text the common support results."""
    txt = ''
    if train:
        txt += '\nMETHOD'
        txt += ('\nThe common support analysis is based on checking the '
                'overlap in the out-of-sample predictions of the propensity '
                )
        if iv:
            txt += 'scores (PS) for the different values of the instrument. '
        else:
            txt += 'scores (PS) for the different treatment arms. '
        txt += ('PSs are estimated by random forest classifiers. Common support is imposed '
                'using lower and upper probability cutoffs.'
                )
        if mcf_o.cs_cfg.type_ == 1:
            first = 'instrument value' if iv else 'treatment arm'
            txt += (f' Under the min-max/quantile rule, the probability of the first {first} '
                    'is excluded from the cutoff checks.'
                    )
        else:
            txt += ' Under the fixed-bound rule, all probabilities are checked.'

        txt += (' These cutoffs are also applied to the data used for predicting the effects.')
        if mcf_o.cs_cfg.type_ == 1:
            quant = mcf_o.cs_cfg.quantil
            string = "min / max" if quant == 1 else str(quant*100) + "% quantile"
            txt += f'\nOverlap is determined by the {string} rule.'
        else:
            min_p = mcf_o.cs_cfg.min_p
            txt += (f'\nYou set the upper bound of the PS to {1-min_p} and the'
                    f' lower bound to {min_p}'
                    )
        if mcf_o.cs_cfg.adjust_limits > 0 and mcf_o.cs_cfg.type_ == 1:
            txt += f'\nCut-offs for PS are widened by {mcf_o.cs_cfg.adjust_limits}.'
        if mcf_o.lc_cfg.cs_cv:
            txt += ('\nOut-of-sample predictions are generated by '
                    f'{mcf_o.lc_cfg.cs_cv_k}-fold cross-validation.'
                    )
        else:
            txt += (f'\n{mcf_o.lc_cfg.cs_share:5.2%} of the training data '
                    ' is used for common support estimation only.'
                    )
        share_del = mcf_o.report['cs_t_share_deleted']
        obs_keep = mcf_o.report['cs_t_obs_remain']
        txt += '\n' * 2 + 'RESULTS'
        if not mcf_o.lc_cfg.cs_cv:
            holdout = mcf_o.report.get('cs_t_obs_holdout')
            if holdout is None:
                # Older fits recorded a single share for the holdout and off-support rows.
                txt += (f'\nShare held out or off support: {share_del:5.2%}'
                        '\nThe saved fit does not distinguish these two groups.'
                        f'\nNumber of observations remaining: {obs_keep:5}')
                return txt + '\n' * empty_lines_end
            txt += f'\nObservations held out for propensity estimation: {holdout}'
    else:
        if alloc and 'alloc_cs_p_share_deleted' in mcf_o.report:
            share_del = mcf_o.report['alloc_cs_p_share_deleted']
            obs_keep = mcf_o.report['alloc_cs_p_obs_remain']
        else:
            share_del = mcf_o.report['cs_p_share_deleted']
            obs_keep = mcf_o.report['cs_p_obs_remain']
    txt += (f'\nShare of eligible observations off support: {share_del:5.2%}'
            f'\nNumber of observations remaining: {obs_keep:5}')
    if share_del > 0.1:
        txt += ('\nWARNING: Check output files whether the distribution of the '
                'features changed due to the deletion of part of the data.'
                )
    return txt + '\n' * empty_lines_end


def mcf_feature_selection(mcf_o: 'ModifiedCausalForest',
                          empty_lines_end: int,
                          iv: bool = False
                          ) -> str:
    """Text the feature selection result."""
    txt = '\nMETHOD'
    txt += ('\nA Random Forest is trained for the reduced form outcome (classifier or regression, '
            'treatment variable not included) '
            )
    if mcf_o.fs_cfg.rel_vi_keep_if != 'y_relevant':
        txt += 'and the propensity score (classifier). '
        if mcf_o.gen_cfg.d_type == 'continuous':
            txt += ('The treatment classifier predicts membership in the fitted nearest-neighbour '
                    'dose cells, with a separate cell for zero dose. ')
    txt += 'Out-of-sample fit is measured by R2 for regressions and '
    if mcf_o.fs_cfg.mse_for_classifier:
        txt += 'negative mean squared error of predicted class probabilities for classifiers. '
    else:
        txt += 'the accuracy score for classifiers. '
    txt += '\n'
    if mcf_o.fs_cfg.rel_vi_keep_if != 'y_relevant':
        txt += 'For the propensity score and the outcome predictions, '
    else:
        txt += 'For the outcome prediction, '
    txt += ('variable importance statistics are computed by randomizing / permuting individual '
            'features / covariates and computing the resulting loss of out-of-sample fit. If the '
            'out-of-sample fit for the outcome is reduced by more than '
            f'{mcf_o.fs_cfg.rel_vi_threshold_y:5.2%}'
            )
    if mcf_o.fs_cfg.rel_vi_keep_if in ('y_and_d_relevant', 'y_or_d_relevant'):
        txt += ' and ' if mcf_o.fs_cfg.rel_vi_keep_if == 'y_and_d_relevant' else ' or '
        txt += ('the out-of-sample fit for the propensity score is reduced by more than '
                f'{mcf_o.fs_cfg.rel_vi_threshold_d:5.2%}'
                )
    txt += ', the feature is kept. Otherwise, the respective feature is deleted. '

    if iv:
        txt += '\nFeature selection is based on the 1st stage only.'
    other = mcf_o.fs_cfg.other_sample
    txt += '\nFeature selection is performed '
    if other:
        txt += (f'on an independent random sample ({mcf_o.fs_cfg.other_sample_share:5.2%} of the '
                'training data). This training data is reduced accordingly (i.e. this data is not '
                'used to train the causal forest. '
                )
    else:
        txt += 'on the same data as the other parts of training.'
    txt += '\n' * 2 + 'RESULT\n'
    if mcf_o.report['fs_vars_deleted']:
        txt += 'The following variable'
        txt += ' is ' if len(mcf_o.report['fs_vars_deleted']) == 1 else 's were '
        txt += f'deleted: {" ".join(mcf_o.report["fs_vars_deleted"])}.'
    else:
        txt += 'Feature selection did not delete any variables.'

    return txt + '\n' * empty_lines_end


def mcf_descriptives(mcf_o: 'ModifiedCausalForest', empty_lines_end: int) -> str:
    """Provide basic descriptive information about training data."""
    screen = mcf_o.dc_cfg.screen_covariates
    percorr = screen and mcf_o.dc_cfg.check_perfectcorr
    clean = mcf_o.dc_cfg.clean_data
    dummy = mcf_o.dc_cfg.min_dummy_obs if screen else 0
    txt = ''
    if screen or percorr or clean or dummy:
        txt += '\nMETHOD'
        if screen:
            txt += '\nVariables without variation are removed.'
        if percorr:
            txt += '\nVariables that are perfectly correlated with other variables are removed.'
        if dummy:
            txt += (f'\nDummy variables with less than {dummy} observations '
                    'in the smaller group are removed.'
                    )
        if clean:
            txt += '\nRows with any missing values for variables needed for training are removed.'
    txt += '\n\n' * 2 + 'RESULTS'
    if screen:
        removed_vars = mcf_o.report['removed_vars']
        if removed_vars:
            txt += ('The following control variables were removed from the data: '
                    f'{" ".join(removed_vars)}'
                    )
        else:
            txt += '\nNo relevant variables were removed.'
    else:
        txt += '\nCovariate screening was disabled.'
    if clean:
        training_obs = mcf_o.report['training_obs']
        txt += f'\nSample size of training data: {training_obs[0]} '
        if training_obs[1] > 0:
            del_obs = training_obs[1]
            txt += f'\n    - Deleted number of observations: {del_obs}'
            remain_obs = training_obs[0] - del_obs
            txt += f'\nRemaining number of observations: {remain_obs}'
        else:
            txt += '   (no observations removed).'
    else:
        txt += '\nMissing-value cleaning was disabled.'

    return txt + '\n' * empty_lines_end


def mcf_training(mcf_o: 'ModifiedCausalForest', empty_lines_end: int) -> str:
    """Text basic training information."""
    txt = (f'Training uses {mcf_o.gen_cfg.mp_parallel} CPU '
           f'{"cores" if mcf_o.gen_cfg.mp_parallel > 1 else "core"}.'
           )
    if mcf_o.int_cfg.cuda:
        txt += ('\nCUDA is enabled for matching when the sample size and the number of '
                'matching variables meet the GPU criteria.'
                )

    return txt + '\n' * empty_lines_end


def mcf_version(gen_tv_cfg: 'GenTvCfg',  empty_lines_end: int, iv: bool = False) -> str:
    """Build string with all relevant informations on treatment versions."""
    if iv:
        raise NotImplementedError('Version estimation is not implemented for IV estimation.')

    if not gen_tv_cfg.yes:
        return None

    txt = ('Estimation uses the approach that allows for versions of the main treatments as '
           'as described in the paper by Kutz and Lechner (206): Treatment versions and causal '
           'forests, mimeo. The implementation is based on obtaining weights from a Modified '
           'Causal Forest for the main treatment. For each potential outcome of each main '
           'treatment, '
           )
    estimator = 'Ridge' if gen_tv_cfg.estimator == 'ridge' else 'OLS'
    txt += (f'we run a weighted {estimator} regression. In this regression, the versions for this '
           'main treatment are coded as dummy variables. Versions are only considered if they '
           f'have at least {gen_tv_cfg.tv_min_subtreat} training observations. Covariates '
           )
    if gen_tv_cfg.specification == 'interacted':
        txt += 'are fully interacted with the treatment dummies. '
    else:
        txt += 'enter as a linear index. '
    if gen_tv_cfg.estimator == 'ridge':
        txt += f'The penalty term is determined by {gen_tv_cfg.cv_k}-fold cross-validation.'
        penv = gen_tv_cfg.penalize_version
        if not any(penv):
            txt += ('\nThe coefficients of the version dummies are NOT penalized in the Ridge '
                    'regression.'
                    )
        elif all(penv):
            txt += ('\nAll coefficients of the version dummies are penalized in the Ridge '
                    'regression.'
                    )
        else:
            pen_txt = [f'{main}:  {penalize}' for main, penalize in enumerate(penv)]
            txt += ('\nWhether the coefficients of the version dummies are penalized in the Ridge '
                    f'regression depends on the main treatment: {", ".join(pen_txt)}'
                    )
    txt += ('\nNote that inference for treatment effects comparing versions of the same main '
            'treatments may be unreliable, but inference for comparisons across main treatments '
            'are ok.'
            )
    return txt + '\n' * empty_lines_end


def add_effects(p_cfg: 'PCfg', gen_cfg: 'GenCfg') -> list[str]:
    """Build list with effects to be shown."""
    effects = ['Average Treatment Effect (ATE)']
    if p_cfg.atet:
        effects.append('ATE for the treatment groups (ATET)')
    if p_cfg.gate:
        effects.append('Group Average Treatment Effect (GATE)')
    if p_cfg.gatet:
        effects.append('GATE for the treatment groups (GATET)')
    if p_cfg.bgate:
        effects.append('Balanced GATE (BGATE)')
    if p_cfg.cbgate:
        effects.append('Fully Balanced (CAUSAL) GATE (CBGATE)')
    if p_cfg.qiate:
        effects.append('Quantile Individualized Average Treatment Effect (QIATE)')
    if p_cfg.iate:
        effects.append('Individualized Average Treatment Effect (IATE)')
    if gen_cfg.ate_eff:
        effects.append('Efficient ATE')
    if gen_cfg.gate_eff:
        effects.append('Efficient GATE')
    if gen_cfg.qiate_eff:
        effects.append('Efficient QIATE')
    if gen_cfg.iate_eff:
        effects.append('Efficient IATE')

    return effects
