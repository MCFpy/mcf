Experimental features
=====================

This section describes advanced and experimental features.
Consult the method-specific API before combining them. Please open an issue `here <https://github.com/MCFpy/mcf/issues>`__ if you encounter any problems or have any questions.

Balancing Tests
---------------

Treatment effects may be subject to selection bias if the distribution of the confounding features differs across treatment arms. The class :py:class:`~mcf.mcf_main.ModifiedCausalForest` provides the option to conduct balancing tests to assess whether the feature distributions are equal across treatment arms after adjustment by the Modified Causal Forest. The balancing tests are based on the estimation of average treatment effects (:math:`\text{ATE's}`) with user-specified features as outcomes. If the features are balanced across treatment arms, the estimated :math:`\text{ATE's}` should be close to zero.

The Modified Causal Forest runs balancing tests for the features specified in the parameters ``var_x_name_balance_test_ord`` and ``var_x_name_balance_test_unord`` if the parameter ``p_bt_yes`` is set to True. See also the table below.

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Parameter
     - Purpose
   * - ``p_bt_yes``
     - Enable balancing tests.
   * - ``var_x_name_balance_test_ord``
     - Ordered variables used as balancing-test outcomes.
   * - ``var_x_name_balance_test_unord``
     - Unordered variables used as balancing-test outcomes.

Please consult the :py:class:`API <mcf.mcf_main.ModifiedCausalForest>` for more details.

The results of the balancing tests are part of the txt-file in the output folder that the **mcf** package generates. You can find the location of this folder by accessing the `"outpath"` entry of the ``gen_cfg`` attribute of your Modified Causal Forest:

.. code-block:: python

    from mcf.example_data import example_data
    from mcf import ModifiedCausalForest

    # Generate example data using the built-in function `example_data()`
    training_df, prediction_df, name_dict = example_data()

    my_mcf = ModifiedCausalForest(
        var_y_name="outcome",
        var_d_name="treat",
        var_x_name_ord="x_cont0"
        )

    my_mcf.gen_cfg.outpath

Example
~~~~~~~

.. code-block:: python

    from mcf.example_data import example_data
    from mcf import ModifiedCausalForest

    # Generate example data using the built-in function `example_data()`
    training_df, prediction_df, name_dict = example_data()

    params = dict(
        var_y_name="outcome",
        var_d_name="treat",
        var_x_name_ord=["x_cont0", "x_cont1", "x_ord1"],
        var_x_name_unord=["x_unord0"],
        # Parameters for balancing tests:
        p_bt_yes=True,
        var_x_name_balance_test_ord=["x_cont0", "x_cont1", "x_ord1"],
        var_x_name_balance_test_unord=["x_unord0"]
    )

    my_mcf = ModifiedCausalForest(**params)
    my_mcf.train(training_df)
    results = my_mcf.predict(prediction_df)

    # sensitivity() needs a new, untrained instance with the same settings.
    my_mcf_sens = ModifiedCausalForest(**params)
    sensitivity_results = my_mcf_sens.sensitivity(
        training_df, prediction_df, results=results
    )


Sensitivity checks
------------------

:py:meth:`~mcf.mcf_main.ModifiedCausalForest.sensitivity` provides a simulation-based
diagnostic. The implemented ``basic`` scenario estimates treatment probabilities,
selects a reference treatment population and simulates placebo treatments.
Effects are known to be zero in this scenario, so estimated deviations from zero
help assess the procedure in that simulated setting. Replications reduce
simulation noise. This does not identify or bound arbitrary unobserved confounding.

The following fragment uses an existing **mcf** object and data:

.. code-block:: python

    sensitivity_results = my_mcf.sensitivity(
        training_df, prediction_df, results=results
    )

``results`` is required; pass ``None`` if no prior results are to be used. When
supplied results contain an IATE dataframe and name metadata, those rows take
precedence over ``prediction_df``. Feature selection is not supported by this
sensitivity procedure. See the method API for compatible settings.

The routine constructs private replication learners using raw outcome and feature roles. For ``results_avg['basic']['iate_data_df']``, the index gives zero-based positions in the chosen target sample retained in **every** replication. Identifiers and covariates retain their original values and dtypes. IATEs and available SEs are averaged by matching position, including in silent mode. The arithmetic mean of reported replication SEs is descriptive and does not supply an SE for the simulation average.

Local LLM
---------

   **Highly experimental.** A local language model can draft a summary of
   estimation and policy results. Check every claim against the original MCF
   output before using or sharing the text. In particular, verify treatment
   labels, the direction and size of each effect, and statistical significance.
   The `reporting example <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_combined_llm.py>`__
   starts with a dry run so that you can inspect the input before generation.

GPU Support
-----------

``_int_cuda=False`` or ``None`` uses CPU execution. To request GPU computation, install a CUDA-capable version of PyTorch and set ``_int_cuda=True``. If PyTorch cannot be loaded or CUDA is unavailable, the constructor warns and uses the CPU. ``_int_cuda_devices`` is a per-estimator **maximum count**. The default ``None`` permits all GPUs visible to PyTorch. A positive integer caps that number. A cap of 2 permits one GPU on a one-GPU host and two on a larger host. A cap of 1 uses PyTorch’s current device. Other visible devices are selected in ordinal order after the current device. Zero, negative numbers, floats and booleans are invalid. To run on the CPU, use ``_int_cuda=False``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Calculation or setting
     - Which calculations use the GPU?
   * - Full-weight and low-memory IATE prediction
     - Each device receives disjoint prediction rows and the complete donor information needed for them. The output returns in input row order after data preparation and trimming. A short chunk may use fewer devices than the cap.
   * - Ordinary discrete-treatment bias-adjusted IATEs
     - Eligible weighted OLS and ridge regressions run on CUDA. The local regressions use donor weights. This is separate from the user option for observation sampling weights. The usual BA restrictions on sampling weights, clustering, continuous treatments and QIATEs still apply.
   * - Joint treatment versions and bias adjustment
     - The combined IATE calculation runs on the CPU in both memory modes. An eligible versions-only IATE can use CUDA.
   * - Clustered standard errors
     - Discrete IATE contrasts with clustered SEs and repeated donor-cluster IDs use the joint CPU calculation.
   * - Training-time nearest-neighbour matching
     - The large-sample matching branch (more than 50,000 rows passed to the matching routine) can use CUDA for criteria that require nearest neighbours (``cf_mce_vart=1`` or ``3``) when the dimension of the matching metric exceeds the number of treatments. Queries for an arm retain its full donor pool, including ties across devices’ query blocks. Smaller samples and low-dimensional matching use the CPU.
   * - Other operations
     - The device cap controls eligible matching and IATE work. Forest-weight generation uses the CPU, as do policy-tree learning and ordinary aggregate effect calculations. ``gen_mp_parallel`` controls CPU workers separately.


See :doc:`computational_speed`.
