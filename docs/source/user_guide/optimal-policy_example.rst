Learning an optimal policy
==========================

Different types of policy rules
-------------------------------

The :py:class:`~mcf.optpolicy_main.OptimalPolicy` class offers three methods:

- ``policy_tree`` learns an interpretable rule from decision variables.
- ``best_policy_score`` assigns treatments from supplied scores, accounting for
  costs and requested restrictions where applicable.
- ``bps_classifier`` learns a classifier from best-score allocations.

The policy-tree approach follows `Zhou, Athey, and Wager (2022)
<https://doi.org/10.1287/opre.2022.2271>`_, with implementation differences in
scores, constraints and multi-valued features.

The following sections demonstrate how to implement these methods for policy learning. The :doc:`Algorithm reference <../algorithm_reference/optimal-policy_algorithm>` provides more details on the computational algorithms.

Policy Trees
------------

Generating data
~~~~~~~~~~~~~~~

The examples below use simulated true potential outcomes (``y_pot0`` etc.) as
policy scores to demonstrate the policy methods. For learning from estimated
MCF potential outcomes, follow :doc:`../getting_started` or the combined public
example. The code blocks in each example are intended to be read in sequence.

.. code-block:: python

    import os
    from mcf.example_data import example_data
    from mcf import OptimalPolicy
    from mcf.reporting import McfOptPolReport

    # Generate the data.
    training_df, prediction_df, name_dict=example_data(
        obs_y_d_x_iate=1000,
        obs_x_iate=1000,
        no_treatments=3
        )

Estimating an optimal policy tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Next, we initialize an instance by calling the :py:class:`~mcf.optpolicy_main.OptimalPolicy` class to estimate an optimal policy tree with maximum depth two (at most four leaves).

.. code-block:: python

    # Initializing a class instance.
    myoptp=OptimalPolicy(
        gen_method='policy_tree',
        var_polscore_name=('y_pot0', 'y_pot1', 'y_pot2'),
        var_x_name_ord=('x_cont0', 'x_ord0'),
        pt_depth_tree_1=2,
        pt_depth_tree_2=0,
        gen_outpath=os.getcwd() + '/out'
        )

Estimating sequentially optimal policy trees
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Alternatively, we can create an instance to estimate sequentially optimal policy trees. This may lead to a reduction in runtime by, for instance, creating two sequentially optimal trees of depth 2+1 instead of a single tree of depth 3. The two-stage search is sequential and need not match the optimum of a single search at the combined depth.

.. code-block:: python

    # Initializing a class instance.
    myoptp=OptimalPolicy(
        gen_method='policy_tree',
        var_polscore_name=('y_pot0', 'y_pot1', 'y_pot2'),
        var_x_name_ord=('x_cont0', 'x_ord0'),
        pt_depth_tree_1=2,
        pt_depth_tree_2=1,
        gen_outpath=os.getcwd() + '/out'
        )

Estimating a constrained optimal policy tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following alternative configuration uses treatment-share targets. Policy trees
use calibrated costs to encourage these shares, but the fitted tree may exceed
them. Inspect achieved shares in both training and new data.

.. code-block:: python

    # Initializing a class instance.
    myoptp=OptimalPolicy(
        gen_method='policy_tree',
        var_polscore_name=('y_pot0', 'y_pot1', 'y_pot2'),
        var_x_name_ord=('x_cont0', 'x_ord0'),
        pt_depth_tree_1=2,
        pt_depth_tree_2=0,
        other_max_shares=(0.2, 0.8, 0),
        gen_outpath=os.getcwd() + '/out'
        )

Solve, allocate, and evaluate methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After initializing a class instance, we use it to solve for an optimal allocation rule, to allocate units to treatment states, and to evaluate the allocations with potential outcome data.

.. code-block:: python

    # Solve, allocate, and evaluate methods.
    solve_dict, train_df=myoptp.solve(
        training_df,
        data_title='training'
        )

    results_eva_train=myoptp.evaluate(
        solve_dict['allocation_df'],
        train_df,
        data_title='training'
        )

    allocation_result=myoptp.allocate(
        prediction_df,
        data_title='prediction'
        )

    results_eva_pred=myoptp.evaluate(
        allocation_result['allocation_df'],
        (prediction_df.iloc[allocation_result['retained_positions']]
         if 'retained_positions' in allocation_result else prediction_df),
        data_title='prediction'
        )


``solve()`` returns a dictionary and retained training data; cleaning and
feature-selection holdouts can remove rows. ``allocate()`` returns a dictionary.
``evaluate()`` requires allocation and evaluation rows in exactly the same order
and pairs them by position, not by identifier. Resetting an index does not repair
a mismatch.

Allocation codes 0, 1, ... follow ``var_polscore_name`` order. Observed treatment
codes used for evaluation must follow that same order. For tree and classifier
assignment, new data need decision variables; welfare evaluation also needs
scores. Best-score allocation needs scores for the new observations, not just
features.

For the constrained example, inspect the allocation shares before calling
``evaluate()``, which may add reference-allocation columns:

.. code-block:: python

    for rule in solve_dict['allocation_df']:
        print(rule, solve_dict['allocation_df'][rule].value_counts(normalize=True))

Inference for different allocations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``OptimalPolicy.evaluate()`` summarises a specified allocation using evaluation scores. For model-based values, standard errors and joint contrasts, train a ``ModifiedCausalForest`` and call ``predict_different_allocations()`` on the policies together. A policy value is the mean original-scale outcome under its assignment rule for the evaluated population.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Input after ``data_df``
     - Meaning
   * - ``allocations_df=None``
     - Optional table of named deterministic policies, one trained treatment code per row. For ordinary treatments use codes after training recoding. Align all policy inputs with every input prediction row **by position before** cleaning/support selection.
   * - ``allocation_probabilities=None``
     - A dictionary of named probability DataFrames. Columns must be the trained ordinary treatment codes in exactly ``forest.gen_cfg.d_values`` order. Supply finite, nonnegative probabilities with row sums one, up to the numerical tolerance. The estimate integrates the lottery, with no simulated assignments. Deterministic and probability names must be distinct ignoring case and must avoid data-column names.
   * - ``observed_outcomes=None``, ``observed_policy_masks=None``
     - Supply original-scale outcomes with original trained outcome names and order on independent prediction observations. Each Boolean mask uses observed Y on True rows and that policy’s modelled contribution on False rows. An all-True policy can have only a mask. A partial mask needs a matching deterministic or probability policy. Deterministic codes may be missing on masked rows. Supply all available outcomes, including finite values on every used row.
   * - ``regional_prediction_variance=False``
     - Special opt-in for one constant deterministic treatment, one outcome, ordinary discrete treatments and independent observations. ``regional_prediction_variance`` in the return is a **separate variance component** for sampling prediction covariates. Fewer than two retained rows give NaN.


This example assumes a fitted binary-treatment forest with treatment codes 0 and 1, an independent complete prediction frame ``evaluation`` with outcome ``y``, and a learned rule and fallback mask ``ai_codes`` and ``defer_to_human`` in the same row order. The modelling frame ``features`` contains the required forest prediction variables for those same rows.

.. code-block:: python

    import pandas as pd

    assignments = pd.DataFrame({'ai': ai_codes, 'hybrid': ai_codes})
    masks = pd.DataFrame({'human': True, 'hybrid': defer_to_human},
                         index=evaluation.index)
    lottery = pd.DataFrame({0: 0.3, 1: 0.7}, index=evaluation.index)

    values = forest.predict_different_allocations(
        features, assignments,
        allocation_probabilities={'lottery': lottery},
        observed_outcomes=evaluation[['y']], observed_policy_masks=masks)
    estimates = values['alloc_df'].loc['est']
    standard_errors = values['alloc_df'].loc['var'].pow(0.5)

``alloc_df`` contains each policy and every pairwise difference, indexed by ``est`` and ``var``. A column ending in ``<first>_m_<second>`` is first minus second. It is ``None`` when there are no supplied policies. ``ate``, ``ate_se`` and ``ate_effect_list`` refer to constant-treatment comparisons. ``retained_positions``, ``retained_ids``, ``n_input`` and ``n_retained`` identify the rows actually evaluated. Select source rows using ``data_df.iloc[values['retained_positions']]``.

For deterministic **version allocations**, enumerate all main-treatment/version pairs from 0 in fitted order and check ``allocation_treatment_map`` before passing codes. ``effect_treatment_map`` identifies codes used in effect contrasts, which may differ. Match ``OptimalPolicyVersions.policyscores_dict`` key order and each within-key score order to the fitted forest. For example, one version of main treatment A and two of B occupy three allocation codes, 0, 1 and 2. Check the maps when original labels are sparse or nonconsecutive. Version policy learning requires ``solve()`` before ``allocate()``, including for best score. The retained-position rule also applies to version best-score allocations.

If you use bias adjustment, the relevant population for each treatment
consists of the people assigned to it. For a lottery, each person contributes
according to their probability of receiving that treatment. The overall value
is the average across treatments weighted by their shares.

When the rule retains a human decision, the observed outcome enters directly.
If this happens for everyone, the value is the mean observed outcome among
the retained observations. The standard error may differ from the usual
standard error of a sample mean when local centering is used.

Supplied allocations require discrete treatments without ``gen_weighted`` or ``p_choice_based_sampling``. Probability and observed policies require ordinary treatments. Observed policies additionally require independent training/prediction samples, unclustered observations and ``lc_uncenter_po=True`` when local centering is enabled. Deterministic treatment-version allocations support bias adjustment.

In the `regional evaluation example <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_trustworthy.py>`__,
``predict_regions()`` identifies the leaves of the fitted policy tree. A leaf
requires at least two retained prediction observations in sample C and two
observed outcomes in sample D. The lower confidence bound for the gain must
be strictly positive. Where the evidence is insufficient, one rule assigns
the most frequent treatment observed in the learning sample for that leaf.
The other retains actual human decisions. Both compare the learned rule
with observed human outcomes in sample D.

Certification includes uncertainty from sampling the characteristics in C.
Final evaluation uses a separate sample E and conditions on its retained
prediction characteristics. See :ref:`bias adjustment and inference <adjusted-inference>` for the interpretation
of standard errors.

Use ``estrisk_adjust()`` and its returned ``data_estrisk_df``. Scores are adjusted by subtracting ``estrisk_value`` times the corresponding score SE. Finite Python and NumPy scalar multipliers follow the same rule, including zero. Match score and SE columns in treatment order. Report which score block defines welfare when comparing adjustments.

Tree/classifier prediction uses the selected decision variables. The classifier uses fitted categorical levels, accepts subsets and numerically equivalent integer/float codes and rejects unseen levels.

To examine the role of a decision variable, shuffle its values across the
evaluation sample and apply the same fitted tree again. Compare the resulting
welfare with that under the original assignments. Use ``welfare_vi_groups``
to shuffle related variables together. The default is five repetitions.
See the `welfare example <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_welfare_importance_example.py>`__.


Estimate a policy tree under uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The method ``estrisk_adjust`` allows accounting for estimation error in the policy scores. Generally, the idea implemented follows the paper
*Policy Learning With Confidence* by Chernozhukov, Lee, Rosen, and Sun `(arXiv, 2025) <https://arxiv.org/abs/2502.04501>`_.

The following fragment assumes ``score_names`` and ``score_se_names`` identify
matching treatment columns in your data. Use a fresh instance for each
specification and pass the returned adjusted dataframe to policy learning:

.. code-block:: python

    risk_policy = OptimalPolicy(
        gen_method='policy_tree',
        var_polscore_name=score_names,
        var_polscore_se_name=score_se_names,
        var_x_name_ord=['x_cont0', 'x_ord0'],
        pt_depth_tree_1=2, pt_depth_tree_2=0,
        estrisk_value=1
    )
    risk_results = risk_policy.estrisk_adjust(training_df)
    risk_fit, risk_train_df = risk_policy.solve(risk_results['data_estrisk_df'])
    risk_evaluation = risk_policy.evaluate(risk_fit['allocation_df'], risk_train_df)

Evaluation uses current adjusted scores when all are supplied. Otherwise it may
fall back to an available descriptive-score block. Identify the score block when
comparing welfare across adjustments; see the ``evaluate()`` API.

Estimate a fair optimal policy tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Another alternative is to estimate a fair policy tree. This uses the ``solvefair``
method to build the decision rule. ``solvefair()`` returns a dictionary only.
The generated data in this example are complete; evaluation must still use
exactly the allocated rows. Supply protected variables for fairness diagnostics.
Adjustment targets and achieved fairness are distinct; see
:doc:`../algorithm_reference/fairscores`.

.. code-block:: python

    # Initializing a class instance.
    myoptp_fair=OptimalPolicy(
        gen_method='policy_tree',
        var_polscore_name=('y_pot0', 'y_pot1', 'y_pot2'),
        var_protected_name_ord=('x_ord0',),
        var_x_name_ord=('x_cont0',),
        pt_depth_tree_1=2,
        pt_depth_tree_2=0,
        gen_outpath=os.getcwd() + '/out'
        )

    # Solve, allocate, and evaluate methods.
    alloc_train_fair_dict=myoptp_fair.solvefair(
        training_df.copy(),
        data_title='training'
        )

    results_eva_train=myoptp_fair.evaluate(
        alloc_train_fair_dict['allocation_df'],
        training_df.copy(),
        data_title='training'
        )

    alloc_pred_fair_dict=myoptp_fair.allocate(
        prediction_df.copy(),
        data_title='prediction'
        )

    results_eva_pred=myoptp_fair.evaluate(
        alloc_pred_fair_dict['allocation_df'],
        prediction_df.copy(),
        data_title='prediction'
        )


The method ``winners_losers`` compares winners and losers between two allocations. It uses the k-means algorithm to cluster individuals who exhibit similar gains and losses across the two user-provided allocations. Each resulting group is described by the policy scores as well as the decision, protected, and materially relevant variables.


Reporting
~~~~~~~~~

Finally, the code creates a PDF report. Please note that the program saves by default information like summary statistics and leaf information for the policy tree in a folder in the current working directory.

.. code-block:: python

    # Generate the PDF report.
    my_report=McfOptPolReport(
        optpol=myoptp,
        outputpath=myoptp.gen_cfg.outpath,
        outputfile='Report_OptP_' + 'policy_tree'
        )
    my_report.report()

Best Policy Scores
------------------

The following code demonstrates how to obtain a policy rule based on the best-score method.

Estimating a policy rule using the best-score method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import os
    from mcf.example_data import example_data
    from mcf import OptimalPolicy
    from mcf.reporting import McfOptPolReport

.. code-block:: python

    # Creating data.
    training_df, prediction_df, name_dict=example_data(
        obs_y_d_x_iate=1000,
        obs_x_iate=1000,
        no_treatments=3
        )

.. code-block:: python

    # Initializing a class instance.
    myoptp=OptimalPolicy(
        gen_method='best_policy_score',
        var_polscore_name=('y_pot0', 'y_pot1', 'y_pot2'),
        var_x_name_ord=('x_cont0', 'x_ord0'),
        gen_outpath=os.getcwd() + '/out'
        )

.. code-block:: python

    # Solve, allocate, and evaluate methods.
    solve_dict, train_df=myoptp.solve(
        training_df,
        data_title='training'
        )

    results_eva_train=myoptp.evaluate(
        solve_dict['allocation_df'],
        train_df,
        data_title='training'
        )

    allocation_result=myoptp.allocate(
        prediction_df,
        data_title='prediction'
        )

    results_eva_pred=myoptp.evaluate(
        allocation_result['allocation_df'],
        (prediction_df.iloc[allocation_result['retained_positions']]
         if 'retained_positions' in allocation_result else prediction_df),
        data_title='prediction'
        )

.. code-block:: python

    # Generate a PDF report.
    my_report=McfOptPolReport(
        optpol=myoptp,
        outputpath=myoptp.gen_cfg.outpath,
        outputfile='Report_OptP_' + 'best_policy_score'
        )
    my_report.report()

With restrictions, best-score results can contain both restricted rules and the
unrestricted ``bb`` allocation. Select the intended column. A classifier learns
from its training labels; its predictions need not satisfy their treatment shares.
See :doc:`../algorithm_reference/optimal-policy_algorithm` for capacities and costs.
