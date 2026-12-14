.. _getting-started:

Getting started
===============

This guide shows how to estimate heterogeneous treatment effects, learn a policy
tree from those estimates, and inspect the results.

.. _platforms:

Installation and platform compatibility
---------------------------------------

Python and parallel processing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MCF 0.12.0 supports CPython 3.12 through 3.15. We recommend Python 3.14. On a supported
platform, install the release with ``python -m pip install "mcf==0.12.0"``. For Intel Macs, use
the conda-forge instructions below.

On Python 3.14, a standard installation uses Joblib. On a compatible platform, ``python -m pip
install "mcf[ray]==0.12.0"`` adds Ray 2.61.0. Set ``_int_mp_backend='ray'`` to select it
explicitly. Use Joblib on 3.15 because Ray 2.61.0 has no CPython 3.15 wheel.

On Python 3.12 and on non-Windows systems running Python 3.13, the standard installation includes Ray 2.59.0. On Windows with Python 3.13, use Joblib.

Operating systems and release checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Linux x86-64. The CPU suite passed from source on CPython 3.12.16, 3.13.5, 3.14.10 and 3.15.2.
Clean installations of the release wheel on 3.14.10 and 3.15.2 each passed 103 tests and 108
subtests. Two tests requiring real CUDA hardware were skipped in each run. Two-worker Joblib
training and prediction ran on both wheel-tested versions. Ray 2.61.0 imported on 3.14.10 and
MCF selected its backend. Multi-worker Ray execution remains unverified.

Windows x64. The binary dependencies resolved for Python 3.14 and 3.15, including the optional
3.14 Ray installation. Native Windows execution remains unverified.

Apple Silicon. The binary dependencies resolved for an arm64 macOS 14 target on Python 3.14 and
3.15, including optional Ray on 3.14. On a macOS 13 target, neither Python version could
install the pinned PyTorch wheel, which requires macOS 14. Native Apple Silicon execution
remains unverified.

Intel Macs. The standard PyPI installation lacks Intel macOS wheels for the pinned Numba and
PyTorch versions. With conda-forge, the complete CPU dependency set resolved for native x86-64
macOS 14 and 15 on Python 3.14 and 3.15. These environments use Joblib. A native Intel Mac run
is still pending.

Intel Macs on macOS 14 or 15
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a native Intel installation of conda and a new environment. The following commands install
the release on Python 3.14. Conda supplies all pinned dependencies, including CPU PyTorch and
Numba. Then pip installs the MCF wheel.

.. code-block:: bash

   conda create -n mcf-intel --override-channels -c conda-forge \
     python=3.14 pip pytorch=2.14.1 numba=0.68.0 numpy=2.5.3 pandas=3.0.6 \
     matplotlib=3.11.2 sympy=1.14.0 scikit-learn=1.9.1 scipy=1.18.1 \
     fpdf2=2.8.9 seaborn=0.13.2 statsmodels=0.15.0 joblib=1.6.0 psutil=7.2.2
   conda activate mcf-intel
   python -m pip install "mcf==0.12.0"
   python -m pip check

Example data
------------

The :py:func:`~mcf.example_data.example_data` function generates synthetic data and
returns variable names in ``name_dict``. The sample sizes, number of features,
number of treatments and type of heterogeneity can be chosen through its arguments.

.. code-block:: python

    from pathlib import Path

    from mcf.example_data import example_data
    from mcf import ModifiedCausalForest, OptimalPolicy
    from mcf.reporting import McfOptPolReport

    train_mcf_df, prediction_df, name_dict = example_data(
        obs_y_d_x_iate=3000, obs_x_iate=3000
    )
    prediction_df = prediction_df.sample(frac=1, random_state=42)
    split = len(prediction_df) // 2
    pred_mcf_train_pt_df = prediction_df.iloc[:split].copy()
    evaluate_pt_df = prediction_df.iloc[split:].copy()
    out = Path.cwd() / 'mcf_tutorial'

The forest, policy learning and final evaluation use separate samples.

To let treatment rankings vary with the covariates, opt into crossing response curves. The default is ``False``.

.. code-block:: python

    from mcf.example_data import example_data

    training_df, prediction_df, names = example_data(
        no_treatments=3, treatment_specific_heterogeneity=True,
        descr_stats=False, no_printing=True,
    )

Estimating heterogeneous treatment effects
------------------------------------------

Specify the outcome, treatment and ordered or unordered features when creating a
:py:class:`~mcf.mcf_main.ModifiedCausalForest`. Binary features belong in the ordered
list. Use numeric, nonmissing input data; see :doc:`user_guide/data_cleaning`.

.. code-block:: python

    mcf = ModifiedCausalForest(
        var_y_name='outcome', var_d_name='treat',
        var_x_name_ord=['x_cont0', 'x_cont1', 'x_ord1'],
        var_x_name_unord=['x_unord0'],
        gen_outpath=out / 'effects', _int_show_plots=False
    )
    training_results = mcf.train(train_mcf_df)
    results = mcf.predict(pred_mcf_train_pt_df)

``train()`` returns the processed construction and filling samples as ``tree_df``
and ``fill_y_df``, along with common-support information and ``path_output``.

Frequently used parameters
--------------------------

- ``cf_boot`` controls the number of trees.
- ``p_atet`` requests average effects by observed treatment status.
- ``var_z_name_cont``, ``var_z_name_ord`` and ``var_z_name_unord`` identify
  heterogeneity variables for group effects.
- ``p_gatet`` requests group effects by treatment status.
- ``var_y_tree_name`` selects the outcome used for constructing the forest.
- ``var_id_name`` identifies individual observations.

See :doc:`user_guide/estimation` and the :py:class:`API <mcf.mcf_main.ModifiedCausalForest>`
for the available settings.

Accessing results
-----------------

``predict()`` returns one dictionary. Unrequested treatment effect families and standard
errors are ``None``, and a key's presence does not mean that an estimate was computed.
Use the returned labels to identify treatment comparisons:

.. code-block:: python

    print(results['ate_effect_list'])
    print(results['ate'])
    print(results['ate_se'])

For example, for treatments 0, 1 and 2, the comparisons are 1 versus 0, 2 versus 0 and 2 versus 1.

The returned dataframe contains the predicted potential outcomes and the estimated IATEs.

.. code-block:: python

    data_train_pt = results['iate_data_df'].copy()
    estimate_names = results['iate_names_dic'][0]
    iate_df = data_train_pt[estimate_names['names_iate']]
    score_names = estimate_names['names_y_pot_uncenter']
    potential_outcomes_df = data_train_pt[score_names]

Here, uncentered potential outcomes are available because the example uses the
default local centering and one outcome. ``iate_names_dic`` is a tuple: element 0
covers all computed comparisons; element 1 restricts effect names to comparisons
with the first treatment.

The ``iate`` array stored in the results dictionary has shape ``(N, Y, C, 2)`` – retained observations, outcomes,
treatment comparisons, and effect type. Its last axis contains IATEs at index 0
and IATE-minus-ATE at index 1; the latter is ``NaN`` when not requested.
``iate_data_df`` can be ``None`` when ``p_iate`` is disabled or dataframe return
is disabled through the output settings. See ``_int_with_output`` and
``_int_return_iate_sp`` in the API.


Post-estimation
---------------

Use :py:meth:`~mcf.mcf_main.ModifiedCausalForest.analyse` for descriptive analysis
of estimated IATEs:

.. code-block:: python

    diagnostics = mcf.analyse(results)

This requires the keyword argument ``post_est_stats``, enabled output, and an IATE dataframe. With
k-means clustering enabled it returns augmented results; otherwise it returns
``None`` while other enabled analyses still run. These diagnostics describe
estimated heterogeneity; see :doc:`user_guide/post_estimation_diagnostics`.

After filtering, preserve the prediction rows' unique identifiers in ``iate_data_df`` when attaching estimates to external data. Match IDs whenever two forests may retain different observations. The sequence of remaining pandas index labels does not identify the original positions. For best-score policy allocation and ``predict_different_allocations``, ``retained_positions`` selects rows of the respective input with ``iloc``.

Learning an optimal policy rule
-------------------------------

The policy scores below are the estimated potential outcomes from ``predict()``.

.. code-block:: python

    policy = OptimalPolicy(
        gen_method='policy_tree', var_d_name='treat',
        var_polscore_name=score_names,
        var_x_name_ord=['x_cont0', 'x_cont1', 'x_ord1'],
        pt_depth_tree_1=2, pt_depth_tree_2=0,
        gen_outpath=out / 'policy', _int_show_plots=False
    )
    fit, data_train_pt = policy.solve(data_train_pt)
    train_evaluation = policy.evaluate(fit['allocation_df'], data_train_pt)

A depth-two tree has at most four leaves. Setting the second depth to zero
turns off the second tree stage. Choose the complexity according to the application;
see :doc:`user_guide/optimal-policy_example`.

``solve()`` returns a results dictionary and the retained training dataframe.
Evaluate its allocations on that returned dataframe: evaluation matches rows
by position, not by index or identifier. Allocation codes follow the order of
``var_polscore_name``. Observed treatment codes must use the same order.

Apply the rule to the separate evaluation sample:

.. code-block:: python

    test_results = mcf.predict(evaluate_pt_df)
    oos_df = test_results['iate_data_df'].copy()
    allocation = policy.allocate(oos_df)
    rows = oos_df.iloc[allocation['retained_positions']] if 'retained_positions' in allocation else oos_df
    evaluation = policy.evaluate(allocation['allocation_df'], rows)


Accessing and customizing output location
------------------------------------------

Use ``gen_outpath`` to choose each object's output directory. The resolved **mcf**
path is available as ``mcf.gen_cfg.outpath`` or ``results['path_output']``.
Enabled outputs include detailed and condensed text files, result tables and
figures. A PDF requires an explicit report call and has its own output directory:

.. code-block:: python

    report = McfOptPolReport(
        mcf=mcf, optpol=policy, outputpath=out, outputfile='Tutorial'
    )
    pdf_path = report.report()
    print(pdf_path)

The evaluation compares estimated outcomes under alternative allocations. For standard errors of the differences between policies, see :doc:`user_guide/optimal-policy_example`.

Without an explicit ``outputpath``, the PDF is saved in the ``output``
subdirectory of the current working directory. The report summarizes
selected estimation, analysis and policy-evaluation results saved by the
objects passed to it.

Next steps
----------

- The :doc:`user_guide` explains additional features and links to example scripts,
  including ``mcf_optpol_combined.py`` for cross-fitting.
- The :doc:`python_api` documents arguments and return values.
- The :doc:`algorithm_reference` explains the methods.
