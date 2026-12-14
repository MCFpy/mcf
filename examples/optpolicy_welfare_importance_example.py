"""Evaluate grouped permutation importance for a fitted policy tree."""

from pathlib import Path

import numpy as np
import pandas as pd

from mcf.optpolicy_main import OptimalPolicy
from mcf.reporting import McfOptPolReport


def example_scores(rng: np.random.Generator, size: int) -> pd.DataFrame:
    """Generate decision variables and potential outcomes for three programmes."""
    months = rng.integers(0, 19, size=size)
    recent = rng.binomial(1, 0.82 - 0.032 * months)
    qualification = rng.integers(0, 3, size=size)
    market = rng.integers(0, 3, size=size)
    no_programme = 10 + 0.1 * qualification + 0.2 * market - 0.03 * months
    job_search = no_programme + np.where(recent == 1, 0.9, -0.2) + 0.65 * (market == 2)
    training = no_programme + np.where(months >= 9, 0.9, -0.35) + 0.65 * (qualification == 0)
    return pd.DataFrame({
        'months_out_of_work': months, 'recent_employment': recent,
        'qualification': qualification, 'labour_market': market,
        'no_programme': no_programme, 'job_search': job_search, 'training': training,
        })


def main(output_path: Path | None = None) -> None:
    """Fit once, then produce the welfare importance table on a separate cohort."""
    if output_path is None:
        output_path = Path.cwd() / 'example' / 'output' / 'welfare_importance'
    output_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    training_df = example_scores(rng, 2_000)
    evaluation_df = example_scores(rng, 2_500)

    optp = OptimalPolicy(
        gen_method='policy_tree', gen_mp_parallel=1, gen_outpath=output_path,
        gen_outfiletext='Policy_Tree_Welfare_Importance', gen_output_type=1,
        var_polscore_name=('no_programme', 'job_search', 'training'),
        var_x_name_ord=('months_out_of_work', 'recent_employment', 'qualification'),
        var_x_name_unord=('labour_market',),
        other_costs_of_treat=(0, 0.20, 0.40), pt_depth_tree_1=2, pt_depth_tree_2=2,
        pt_min_leaf_size=60, _int_show_plots=False, _int_output_no_new_dir=True,
        )
    optp.solve(training_df, data_title='Synthetic training cohort')
    allocation = optp.allocate(evaluation_df, data_title='Synthetic held-out cohort')
    optp.evaluate(
        allocation['allocation_df'], evaluation_df, data_title='Synthetic held-out cohort',
        # The labels below are supplied by this example and appear in the output table.
        welfare_vi_groups={
            'Work history': ('months_out_of_work', 'recent_employment'),
            'Qualification': 'qualification',
            'Local labour market': 'labour_market',
            },
        welfare_vi_repetitions=None,  # Use the default of five shuffles per group.
        )
    McfOptPolReport(optpol=optp, outputpath=output_path,
                    outputfile='Policy_Tree_Welfare_Importance').report()


if __name__ == '__main__':
    main()
