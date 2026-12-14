"""
Created on Thu Mai 11 11:05:15 2023.

Contains the functions needed for initialising the parameters of the programme.
@author: MLechner
-*- coding: utf-8 -*-
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, ClassVar, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from mcf import mcf_init_values_cfg as mcf_initvals
from mcf.mcf_init_update_helper import isinstance_scalar, bootstrap

type NumberLike = int | float | None
type IntLike = int | None
type BoolLike = bool | None
type StrLike = str | None
type ListLike = list[Any] | None
type ListofStrLike = list[str] | None
type ShapGroupsInput = Mapping[str, str | Sequence[str]] | None

if TYPE_CHECKING:
    from mcf.mcf_init import GenCfg


@dataclass(slots=True, kw_only=True)
class PCfg:
    """Effect-prediction configuration."""

    # canonical / toggles
    ate_no_se_only: bool = False
    atet: bool = False
    gatet: bool = False
    bgate: bool = False
    bt_yes: bool = False
    cbgate: bool = False

    # sampling
    choice_based_sampling: bool = False
    choice_based_probs: float | list[float] | tuple[float, ...] | None = 1

    # inference
    ci_level: float = 0.95
    cluster_std: bool = False
    cond_var: bool = True
    se_boot_ate: bool | NumberLike = False
    se_boot_gate: bool | NumberLike = False
    se_boot_iate: bool | NumberLike = False
    se_boot_qiate: bool | NumberLike = False

    # gates
    gates_minus_previous: bool = False
    gates_smooth: bool = True
    gates_smooth_bandwidth: NumberLike = 1
    gates_smooth_no_evalu_points: int = 50
    gate_no_evalu_points: int = 50

    # iate / qiate
    iate: bool = True
    iate_se: bool = False
    iate_m_ate: bool = False

    qiate: bool = False
    qiate_se: bool = False
    qiate_m_mqiate: bool = False
    qiate_m_opp: bool = False
    qiate_no_of_quantiles: int = 99
    qiate_quantiles: NDArray = field(default_factory=lambda: np.arange(99) / 99 + 0.5 / 99)
    qiate_smooth: bool = True
    qiate_smooth_bandwidth: NumberLike = 1
    qiate_bias_adjust: bool = False
    qiate_bias_adjust_draws: int = 1  # current logic uses 1

    # kernels / neighbors
    knn: bool = True
    knn_min_k: NumberLike = 10
    knn_const: NumberLike = 1
    nw_bandw: NumberLike = 1
    nw_kern: NumberLike = 1  # 1: Epanechnikov, 2: Normal

    # misc numeric limits
    max_cats_z_vars: NumberLike = None
    max_weight_share: NumberLike = 0.05
    bgate_sample_share: NumberLike = None

    # IV aggregation
    iv_aggregation_method: tuple[str, ...] = ('local', 'global')

    # quantile weights
    q_w: list[float] = field(default_factory=lambda: [0.5, 0.25, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
    # output paths injected by mcf_sys.get_fig_path
    paths: dict[str, Any] = field(default_factory=dict)

    # to be initialised later
    combi: tuple[Any, ...] | ListLike = field(default=None, init=False)
    directory_effect: Path | str | None = field(default=None, init=False)
    number_of_decimal_places: IntLike = field(default=None, init=False)
    number_of_stats: IntLike = field(default=None, init=False)
    number_of_treatments: IntLike = field(default=None, init=False)
    treatment_names: ListofStrLike = field(default=None, init=False)
    multiplier_rows: IntLike = field(default=None, init=False)
    gate: BoolLike = field(default=None, init=False)
    d_in_pred: BoolLike = field(default=None, init=False)

    @classmethod
    def from_args(cls,
                  gen_cfg: 'GenCfg',
                  *,
                  ate_no_se_only: BoolLike = None,
                  atet: BoolLike = None,
                  bgate: BoolLike = None,
                  bgate_sample_share: NumberLike = None,
                  bt_yes: BoolLike = None,
                  cbgate: BoolLike = None,
                  choice_based_sampling: BoolLike = None,
                  choice_based_probs: list[float] | tuple[float, ...] | None = None,
                  ci_level: NumberLike = None,
                  cluster_std: BoolLike = None,
                  cond_var: BoolLike = None,
                  gates_minus_previous: BoolLike = None,
                  gates_smooth: BoolLike = None,
                  gates_smooth_bandwidth: NumberLike = None,
                  gates_smooth_no_evalu_points: NumberLike = None,
                  gatet: BoolLike = None,
                  gate_no_evalu_points: NumberLike = None,
                  iate: BoolLike = None,
                  iate_se: BoolLike = None,
                  iate_m_ate: BoolLike = None,
                  iv_aggregation_method: Any = None,
                  knn: BoolLike = None,
                  knn_const: NumberLike = None,
                  knn_min_k: NumberLike = None,
                  nw_bandw: NumberLike = None,
                  nw_kern: NumberLike = None,
                  max_cats_z_vars: NumberLike = None,
                  max_weight_share: NumberLike = None,
                  qiate: BoolLike = None,
                  qiate_se: BoolLike = None,
                  qiate_m_mqiate: BoolLike = None,
                  qiate_m_opp: BoolLike = None,
                  qiate_no_of_quantiles: IntLike = None,
                  qiate_smooth: BoolLike = None,
                  qiate_smooth_bandwidth: NumberLike = None,
                  qiate_bias_adjust: BoolLike = None,
                  se_boot_ate: bool | NumberLike = None,
                  se_boot_gate: bool | NumberLike = None,
                  se_boot_iate: bool | NumberLike = None,
                  se_boot_qiate: bool | NumberLike = None,
                  ) -> 'PCfg':
        """Get input and normalize parameters."""
        # toggles with dependencies
        atet_b = atet is True
        gatet_b = gatet is True
        ate_no_se_only_b = ate_no_se_only is True
        if ate_no_se_only_b:
            atet_b = gatet_b = cbgate_b = bgate_b = bt_yes_b = False
            cluster_std_b = False
            gates_smooth_b = False
            iate_b = iate_se_b = iate_m_ate_b = False
            qiate_b = qiate_se_b = qiate_m_mqiate_b = qiate_m_opp_b = False
            se_boot_ate_v = se_boot_gate_v = False
            se_boot_iate_v = se_boot_qiate_v = False
        else:
            cbgate_b = cbgate is True
            bgate_b = bgate is True
            bt_yes_b = bt_yes is not False
            iate_b = iate is not False
            iate_se_b = iate_se is True
            iate_m_ate_b = iate_m_ate is True
            qiate_b = qiate is True
            qiate_se_b = qiate_se is True
            qiate_m_mqiate_b = qiate_m_mqiate is True
            qiate_m_opp_b = qiate_m_opp is True
            gates_smooth_b = gates_smooth is not False
            se_boot_ate_v = se_boot_ate
            se_boot_gate_v = se_boot_gate
            se_boot_iate_v = se_boot_iate
            se_boot_qiate_v = se_boot_qiate

        if gatet_b:
            atet_b = True
        if qiate_b:
            iate_b = True
        if not iate_b:
            iate_se_b = iate_m_ate_b = False

        # sampling
        if choice_based_sampling is True:
            if gen_cfg.d_type != 'discrete':
                raise NotImplementedError('No choice based sample with continuous treatments.')
            cbs_b = True
            cbp_v = choice_based_probs
        else:
            cbs_b = False
            cbp_v = 1

        # ci level
        ci_v = 0.95 if ci_level is None or not (0.5 < ci_level < 0.99999999) else float(ci_level)
        # cluster std and cond var
        cluster_std_b = cluster_std is True or gen_cfg.panel_data
        cond_var_b = cond_var is not False

        # gates smooth params
        gsbw_v = (1 if gates_smooth_bandwidth is None or gates_smooth_bandwidth <= 0
                  else gates_smooth_bandwidth
                  )
        gsnev_v = (50 if gates_smooth_no_evalu_points is None or gates_smooth_no_evalu_points < 2
                   else round(gates_smooth_no_evalu_points)
                   )
        gnev_v = (50 if gate_no_evalu_points is None or gate_no_evalu_points < 2
                  else round(gate_no_evalu_points)
                  )
        # qiate params
        qn_v = (99 if (qiate_no_of_quantiles is None
                       or not isinstance(qiate_no_of_quantiles, int)
                       or qiate_no_of_quantiles < 10)
                else qiate_no_of_quantiles
                )
        qq_v = np.arange(qn_v) / qn_v + 0.5 / qn_v
        q_smooth_b = qiate_smooth is not False
        qsbw_v = (1 if qiate_smooth_bandwidth is None or qiate_smooth_bandwidth <= 0
                  else qiate_smooth_bandwidth
                  )
        q_bias_b = qiate_bias_adjust is True
        if q_bias_b or qiate_se_b:
            iate_se_b = True
        q_bad_v = 1  # current bias adj uses 1 draw

        # kNN / NW
        knn_b = knn is not False
        knn_min_v = 10 if knn_min_k is None or knn_min_k <= 0 else knn_min_k
        knn_const_v = 1 if knn_const is None or knn_const < 0 else knn_const
        nw_bandw_v = 1 if nw_bandw is None or nw_bandw <= 0 else nw_bandw
        nw_kern_v = 1 if nw_kern is None or nw_kern != 2 else 2

        # bootstrap sizes (or False)
        se_boot_ate_v = bootstrap(se_boot_ate_v, 49, 199, cluster_std_b)
        se_boot_gate_v = bootstrap(se_boot_gate_v, 49, 199, cluster_std_b)
        se_boot_iate_v = bootstrap(se_boot_iate_v, 49, 199, cluster_std_b)
        se_boot_qiate_v = bootstrap(se_boot_qiate_v, 49, 199, cluster_std_b)

        # weights / limits
        mws_v = 0.05 if max_weight_share is None or max_weight_share <= 0 else max_weight_share
        q_w_v = [0.5, 0.25, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01]

        # IV aggregation method
        ivm_v = mcf_initvals.iv_agg_method_fct(iv_aggregation_method)

        # figure paths
        paths_v: dict[str, Any] = {}
        if gen_cfg.with_output:
            paths_v = mcf_initvals.get_directories_for_output(gen_cfg.outpath,
                                                              True,
                                                              qiate=qiate_b,
                                                              cbgate=cbgate_b,
                                                              bgate=bgate_b,
                                                              )
        return cls(ate_no_se_only=ate_no_se_only_b,
                   cbgate=cbgate_b,
                   atet=atet_b,
                   bgate=bgate_b,
                   bt_yes=bt_yes_b,
                   ci_level=ci_v,
                   choice_based_sampling=cbs_b,
                   choice_based_probs=cbp_v,
                   cluster_std=cluster_std_b,
                   cond_var=cond_var_b,
                   bgate_sample_share=bgate_sample_share,
                   gates_minus_previous=gates_minus_previous is True,
                   gates_smooth=gates_smooth_b,
                   gates_smooth_bandwidth=gsbw_v,
                   gates_smooth_no_evalu_points=gsnev_v,
                   gatet=gatet_b,
                   gate_no_evalu_points=gnev_v,
                   iate=iate_b,
                   iate_se=iate_se_b,
                   iate_m_ate=iate_m_ate_b,
                   iv_aggregation_method=ivm_v,
                   knn=knn_b,
                   knn_const=knn_const_v,
                   knn_min_k=knn_min_v,
                   nw_bandw=nw_bandw_v,
                   nw_kern=nw_kern_v,
                   max_cats_z_vars=max_cats_z_vars,
                   max_weight_share=mws_v,
                   q_w=q_w_v,
                   qiate=qiate_b,
                   qiate_se=qiate_se_b,
                   qiate_m_mqiate=qiate_m_mqiate_b,
                   qiate_m_opp=qiate_m_opp_b,
                   qiate_no_of_quantiles=qn_v,
                   qiate_quantiles=qq_v,
                   qiate_smooth=q_smooth_b,
                   qiate_smooth_bandwidth=qsbw_v,
                   qiate_bias_adjust=q_bias_b,
                   qiate_bias_adjust_draws=q_bad_v,
                   se_boot_ate=se_boot_ate_v,
                   se_boot_gate=se_boot_gate_v,
                   se_boot_iate=se_boot_iate_v,
                   se_boot_qiate=se_boot_qiate_v,
                   paths=paths_v,
                   )


@dataclass(slots=True, kw_only=True)
class PBiasAdjustmentCfg:
    """Configuration for bias adjustments."""

    yes: bool
    use_prop_score: bool
    use_prog_score: bool
    estimator: str
    cv_k: int
    use_x: bool
    ridge: bool
    pos_weights_only: bool
    se_method: str = 'weight'

    # Legacy evaluation fields remain unused; local evaluation uses forest data.
    x_ba_eval: NDArray | None = field(default=None, init=False)
    prog_score_eval: NDArray | None = field(default=None, init=False)
    prop_score_eval: NDArray | None = field(default=None, init=False)

    # The following 6 fields are currently not used (only needed when
    # for predition data is used to evaluate regressions
    # implementation is currently postponed)
    x_ba_eval_mean: NDArray | None = field(default=None, init=False)
    prog_score_eval_mean: NDArray | None = field(default=None, init=False)
    prop_score_eval_mean: NDArray | None = field(default=None, init=False)

    prog_score_instance: Any | None = field(default=None, init=False)
    prop_score_instance: Any | None = field(default=None, init=False)

    # allowed estimators (case-insensitive match)
    OK_ESTIMATORS: ClassVar[tuple[str, ...]] = (
        'RandomForest', 'RandomForestNminl5', 'RandomForestNminls5',
        'SupportVectorMachine', 'SupportVectorMachineC2',
        'SupportVectorMachineC4', 'AdaBoost', 'AdaBoost100', 'AdaBoost200',
        'GradBoost', 'GradBoostDepth6', 'GradBoostDepth12', 'LASSO',
        'NeuralNet', 'NeuralNetLarge', 'NeuralNetLarger',
        'Mean', 'automatic'
        )

    @staticmethod
    def normalise_se_method(value: str | None) -> str:
        """Validate the analytic variance method used with bias adjustment."""
        if value is None:
            return 'weight'
        if not isinstance(value, str):
            raise TypeError('p_ba_se_method must be a string or None.')
        method = value.strip().casefold()
        if method not in ('residual', 'weight'):
            raise ValueError('p_ba_se_method must be residual or weight.')
        return method

    @classmethod
    def from_args(cls,
                  *,
                  yes: BoolLike = False,
                  pos_weights_only: BoolLike = False,
                  use_prop_score: BoolLike = True,
                  use_prog_score: BoolLike = True,
                  use_x: BoolLike = False,
                  estimator: StrLike='RandomForest',
                  ridge: BoolLike = None,
                  se_method: StrLike = 'weight',
                  cv_k: NumberLike = None,
                  clustering: bool = False,
                  weighted: bool = False,
                  continuous: bool = False,
                  qiate: bool = False,
                  ) -> 'PBiasAdjustmentCfg':
        """Get input and normalize parameters."""
        yes_n = yes is True
        se_method_n = cls.normalise_se_method(se_method)

        use_prop_score_n = use_prop_score is not False
        use_prog_score_n = use_prog_score is not False

        if (estimator is None
                or (not use_prog_score_n and not (yes_n and se_method_n == 'residual'))):
            estimator_n: StrLike = 'RandomForest'
        else:
            names = cls.OK_ESTIMATORS
            names_cf = tuple(n.casefold() for n in names)
            try:
                pos = names_cf.index(estimator.casefold())
                estimator_n = names[pos]
            except ValueError:
                print('Estimator specified for bias adjustment is not valid.\n'
                      f'Specified estimator {estimator}.\n'
                      f'Allowed estimators: {" ".join(names)}'
                      )
                estimator_n = None  # mirrors: no key set in the original dict

        if cv_k is not None and not isinstance_scalar(cv_k):
            raise TypeError('Number of folds for cross-validation must be integer, float or None')
        if not isinstance(cv_k, (int, float)) or cv_k < 1:
            cv_k_n: IntLike = None
        else:
            cv_k_n = round(float(cv_k))
            if cv_k_n < 2:
                cv_k_n = None

        if not (ridge is None or isinstance(ridge, bool)):
            raise TypeError('Bias adjustment: ridge must be Boolean or None.')

        use_x_n = use_x is True
        if yes_n and not (use_prop_score_n or use_prog_score_n or use_x_n):
            raise ValueError('Specify which variables or scores to use for bias adjustments.'
                             )
        if yes_n and (clustering or weighted or continuous or qiate):
            raise ValueError('Clustering, weighting, QIATE estimation, and '
                             'continuous treatments are not allowed together with bias adjustment.'
                             )
        return cls(yes=yes_n,
                   pos_weights_only=pos_weights_only is True,
                   use_prop_score=use_prop_score_n,
                   use_prog_score=use_prog_score_n,
                   use_x=use_x_n,
                   estimator=estimator_n,
                   cv_k=cv_k_n,
                   ridge=ridge is not False,
                   se_method=se_method_n,
                   )


# Spellings distributed in the initial 0.12 development update.
SHAP_KEYWORD_ALIASES = {
    'post_shap_training': 'shap_training',
    'post_shap_groups': 'shap_groups',
    'post_shap_max_obs': 'shap_max_obs',
    'post_shap_background_size': 'shap_background_size',
    'post_shap_permutations': 'shap_permutations',
}


def resolve_shap_aliases(options: dict[str, Any]) -> dict[str, Any]:
    """Use the public SHAP names and reject conflicting non-default specifications."""
    resolved = options.copy()
    for alias, name in SHAP_KEYWORD_ALIASES.items():
        if alias in resolved:
            old_value = resolved.pop(alias)
            if old_value is not None and resolved.get(name) is not None:
                raise TypeError(f'Both {name!r} and its earlier spelling {alias!r} were supplied.')
            if resolved.get(name) is None:
                resolved[name] = old_value
    return resolved


@dataclass(slots=True, kw_only=True)
class PostCfg:
    """Post-estimation analysis and grouped SHAP diagnostics."""

    # normalized values (set by from_args)
    add_pred_to_data_file: bool = False
    bin_corr_threshold: NumberLike = 0.1
    bin_corr_yes: bool = True
    est_stats: bool = False
    kmeans_no_of_groups: list[int] | None = None
    kmeans_max_tries: int = 1000
    kmeans_single: bool = False
    kmeans_replications: int = 10
    kmeans_yes: bool = True
    kmeans_min_size_share: NumberLike = 1
    random_forest_vi: bool = True
    shap: bool = False
    shap_training: bool = False
    shap_effect: str | None = None
    shap_groups: dict[str, tuple[str, ...]] | None = None
    shap_max_obs: int = 200
    shap_background_size: int = 16
    shap_permutations: int = 16
    plots: bool = True
    relative_to_first_group_only: bool = True
    tree: bool = True
    tree_depths: tuple[int, ...] = (2, 3, 4, 5)

    def __setstate__(self, state: tuple[None, dict[str, Any]]) -> None:
        """Restore the SHAP defaults when unpickling older configurations."""
        self.shap = self.shap_training = False
        self.shap_effect = self.shap_groups = None
        self.shap_max_obs = 200
        self.shap_background_size = self.shap_permutations = 16
        for name, value in state[1].items():
            setattr(self, name, value)

    @staticmethod
    def normalise_shap_count(key: str, value: int | None, default: int) -> int:
        """Use the default or a positive integer for a SHAP sample size."""
        if value is None:
            return default
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{key} must be a positive integer or None.')
        return int(value)

    @staticmethod
    def normalise_shap_effect(value: str | None) -> str | None:
        """Accept an IATE column name or the default contrast selection."""
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError('post_shap_effect must be a nonempty IATE column name or None.')
        return value.casefold()

    @staticmethod
    def normalise_shap_groups(value: ShapGroupsInput) -> dict[str, tuple[str, ...]] | None:
        """Validate disjoint covariate groups before the analysis data are available."""
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise TypeError('shap_groups must map group labels to covariate names.')
        groups = {}
        used_names: set[str] = set()
        used_labels: set[str] = set()
        for label, names in value.items():
            if not isinstance(label, str) or not label.strip() or label.casefold() in used_labels:
                raise ValueError('SHAP group labels must be nonempty and unique.')
            if isinstance(names, str):
                names = (names,)
            if (not isinstance(names, Sequence) or not names
                    or not all(isinstance(name, str) and name.strip() for name in names)):
                raise ValueError(f'SHAP group {label!r} needs at least one covariate name.')
            names = tuple(dict.fromkeys(name.casefold() for name in names))
            repeated = used_names.intersection(names)
            if repeated:
                raise ValueError(f'SHAP groups must be disjoint: {", ".join(sorted(repeated))}.')
            used_names.update(names)
            used_labels.add(label.casefold())
            groups[label] = names
        return groups

    @classmethod
    def from_args(cls: type['PostCfg'], p_cfg: PCfg, *,
                  bin_corr_threshold: NumberLike = None,
                  bin_corr_yes: BoolLike = None,
                  est_stats: BoolLike = None,
                  kmeans_no_of_groups: mcf_initvals.KmeansGroupsInput = None,
                  kmeans_max_tries: NumberLike = None,
                  kmeans_replications: NumberLike = None,
                  kmeans_yes: BoolLike = None,
                  kmeans_single: BoolLike = None,
                  kmeans_min_size_share: NumberLike = None,
                  random_forest_vi: BoolLike = None,
                  shap: BoolLike = None,
                  shap_training: BoolLike = None,
                  shap_effect: str | None = None,
                  shap_groups: ShapGroupsInput = None,
                  shap_max_obs: IntLike = None,
                  shap_background_size: IntLike = None,
                  shap_permutations: IntLike = None,
                  relative_to_first_group_only: BoolLike = None,
                  plots: BoolLike = None,
                  tree: BoolLike = None,
                  ) -> 'PostCfg':
        """Get input and normalize parameters."""
        est_stats_b = est_stats is not False
        if not p_cfg.iate:
            est_stats_b = False

        bin_corr_yes_b = bin_corr_yes is not False
        if bin_corr_threshold is None or not 0 <= bin_corr_threshold <= 1:
            bin_corr_threshold_v = 0.1
        else:
            bin_corr_threshold_v = bin_corr_threshold

        plots_b = plots is not False
        rel_first_b = relative_to_first_group_only is not False
        kmeans_yes_b = kmeans_yes is not False
        kmeans_single_b = kmeans_single is True

        if kmeans_replications is None or kmeans_replications < 0:
            kmeans_replications_v = 10
        else:
            kmeans_replications_v = max(int(round(kmeans_replications)), 1)

        if kmeans_max_tries is None:
            kmeans_max_tries_v = 1000
        else:
            kmeans_max_tries_v = max(int(kmeans_max_tries), 10)

        if (kmeans_min_size_share is None
            or not isinstance_scalar(kmeans_min_size_share)
                or not 0 < kmeans_min_size_share < 33):
            kmeans_min_size_share_v = 1
        else:
            kmeans_min_size_share_v = kmeans_min_size_share

        for flag, value in (('post_shap', shap), ('shap_training', shap_training)):
            if value is not None and not isinstance(value, bool):
                raise TypeError(f'{flag} must be a Boolean or None.')

        add_pred_b = est_stats_b
        rf_vi_b = random_forest_vi is not False
        tree_b = tree is not False

        return cls(add_pred_to_data_file=add_pred_b,
                   bin_corr_threshold=bin_corr_threshold_v,
                   bin_corr_yes=bin_corr_yes_b,
                   est_stats=est_stats_b,
                   kmeans_no_of_groups=mcf_initvals.kmeans_groups_fct(kmeans_no_of_groups),
                   kmeans_max_tries=kmeans_max_tries_v,
                   kmeans_single=kmeans_single_b,
                   kmeans_replications=kmeans_replications_v,
                   kmeans_yes=kmeans_yes_b,
                   kmeans_min_size_share=kmeans_min_size_share_v,
                   random_forest_vi=rf_vi_b,
                   shap=shap is True,
                   shap_training=shap_training is True,
                   shap_effect=cls.normalise_shap_effect(shap_effect),
                   shap_groups=cls.normalise_shap_groups(shap_groups),
                   shap_max_obs=cls.normalise_shap_count('shap_max_obs', shap_max_obs, 200),
                   shap_background_size=cls.normalise_shap_count(
                       'shap_background_size', shap_background_size, 16),
                   shap_permutations=cls.normalise_shap_count(
                       'shap_permutations', shap_permutations, 16),
                   plots=plots_b,
                   relative_to_first_group_only=rel_first_b,
                   tree=tree_b,
                   )


@dataclass(slots=True, kw_only=True)
class LowMemCfg:
    """Normalized parameters for low memory predictions."""

    yes: bool = True
    max_chunksize: IntLike = None

    @classmethod
    def from_args(cls, *,
                  yes: bool = True,
                  max_chunksize: IntLike = None,
                  ) -> 'LowMemCfg':
        """Read, check, and normalize inputs."""
        if max_chunksize is not None:
            if yes and (not isinstance(max_chunksize, (int, float)) or max_chunksize < 0.1):
                raise ValueError('int_low_memory_chunksize must be a positive number (or None')

        max_chunksize_b = max_chunksize   # Will be set during training

        return cls(yes=yes, max_chunksize=max_chunksize_b)
