"""Capture the configuration used for ordinary treatment effects and policy evaluations."""

from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.optpolicy_main import OptimalPolicy


def ordinary_discrete_prediction(mcf: 'ModifiedCausalForest') -> bool:
    """Identify predictions for ordinary discrete treatments."""
    return (mcf.gen_cfg.d_type == 'discrete' and not mcf.gen_tv_cfg.yes
            and not getattr(mcf.gen_cfg, 'iv', False) and mcf.iv_mcf['firststage'] is None)


def prediction_metadata(mcf: 'ModifiedCausalForest') -> dict[str, Any]:
    """Snapshot outcome names, fitted treatment codes, QIATE grid and GATE difference reference.

    Capture this immediately after predict() when combining several runs of the same forest.
    When available, the training map also identifies the original labels behind MCF's codes.
    """
    if not ordinary_discrete_prediction(mcf):
        raise NotImplementedError('LLM interpretation supports ordinary discrete treatments only.')
    fitted = list(mcf.var_cfg.y_name)
    centred = getattr(mcf.var_cfg, 'y_name_lc', ())
    # Training records the generated names. An original variable may itself end in '_lc'.
    outcomes = [name.removesuffix('_lc') if name in centred else name for name in fitted]
    metadata = {'outcomes': outcomes, 'treatments': list(mcf.gen_cfg.d_values),
                'quantiles': deepcopy(mcf.p_cfg.qiate_quantiles),
                'gates_minus_previous': bool(mcf.p_cfg.gates_minus_previous),
                'weighted': bool(mcf.gen_cfg.weighted)}
    if fitted != outcomes:
        metadata['fitted_outcomes'] = fitted
    names = getattr(mcf.var_cfg, 'd_name', None)
    mappings = getattr(mcf.var_cfg, 'd_value_mapping', {})
    if names and names[0] in mappings:
        metadata['treatment_coding'] = [{'original': original, 'code': code}
                                        for original, code in mappings[names[0]].items()]
    return metadata


def policy_metadata(optpol: 'OptimalPolicy') -> dict[str, Any]:
    """Snapshot the treatment order, allocation constraints, fairness setting and learned rule."""
    if optpol.report.get('opt_versions'):
        raise NotImplementedError('LLM interpretation supports ordinary discrete policies only.')
    fields = ('costs_of_treat', 'costs_of_treat_mult', 'max_shares', 'restricted')
    return deepcopy({'treatment_order': list(optpol.gen_cfg.d_values),
                     'policy_configuration': {k: getattr(optpol.other_cfg, k, None)
                                              for k in fields},
                     'fairness_adjustment_used': getattr(optpol.fair_cfg, 'solvefair_used', None),
                     'policy_method': optpol.gen_cfg.method,
                     'policy_rule_text': optpol.report.get('training_leaf_information')})
