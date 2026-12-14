Inference
=========

Weights-based inference
-----------------------

The default inference uses the representation of effect estimates as weighted
averages of outcomes. It combines the expectation of conditional variance with
the variance of conditional expectation, conditioning on forest weights.
Conditional moments are estimated by k-nearest neighbors (default) or
Nadaraya-Watson kernel regression.

With ``p_cond_var=False``, variance is estimated directly from weighted outcomes
rather than conditional moments. See `Lechner and Mareckova, Comprehensive
Causal Machine Learning <https://arxiv.org/abs/2405.10198v2>`_ for the theoretical
context and its assumptions.

.. _adjusted-inference:

**Bias adjustment.** Suppose you want to estimate how a training programme
affects earnings for younger workers. Even after weighting, the workers used
to estimate potential earnings may have more work experience than the younger
workers in your prediction sample. Bias adjustment uses a weighted regression
to account for such remaining differences in observed characteristics.

Set ``p_ba=True`` before training. The adjustment is off by default.
It uses the estimated treatment probabilities and prognostic scores.
To include forest covariates as well, set ``p_ba_use_x=True``. The values
``var_x_name_ba='all'`` and ``var_x_name_ba=None`` both select the covariates
remaining after screening and :doc:`../user_guide/feature_selection`.

For an individual treatment effect, the adjustment uses the transformed
characteristics of that individual. For an average or group effect, it uses
their weighted mean in the relevant prediction population. In our example,
this is the mean for younger workers if we estimate their group effect.
For an effect on the treated, the reference population is restricted further
to the relevant treated observations.

With discrete treatment versions, MCF first checks which versions have
sufficient local support using the original positive forest weights.
It adjusts for the part of each additional covariate that the version
regression does not already explain. This preserves the fitted relationships
between versions before weights are capped. Both full-weight and low-memory
prediction support the joint adjustment.

The default, ``p_ba_se_method='weight'``, uses the final adjusted donor
weights to calculate standard errors. These weights can be negative. To use
``p_ba_se_method='residual'``, select it before training so the fitted model
stores the required residuals. This alternative measures uncertainty from
outcome variation conditional on the fitted design. Both calculations hold
the prediction population fixed. An explicitly requested bootstrap takes
precedence for the corresponding effect.

**Comparing estimates.** Two policies may use outcomes from the same workers.
For two estimated values :math:`\hat V_A` and :math:`\hat V_B`, the variance of
their difference is

.. math::

   \operatorname{Var}(\hat V_A-\hat V_B)
   = \operatorname{Var}(\hat V_A)+\operatorname{Var}(\hat V_B)
   - 2\operatorname{Cov}(\hat V_A,\hat V_B).

Use the standard error reported for the difference. The same principle applies
when comparing two versions of a treatment or a group effect with its reference
effect. With clustered data, MCF aggregates the contributions of observations
within each cluster before calculating the variance. Equal weights receive
the same rank in nearest-neighbour inference. All ties at the boundary of
a neighbourhood are included.

**Instrumental variables.** The global Wald estimate is a ratio of two
estimated effects. Its standard error takes account of uncertainty in the
reduced form and the first stage, including their covariance. Check
``global_result['ate_se_target']`` to identify the target. Local estimates
condition on the estimated individual first-stage scales. Under relevance,
conditional independence, exclusion and monotonicity, the global estimate
has a complier interpretation for the target population. Retrain an older
forest if the observations used in both stages can no longer be identified.

Bootstrap inference
-------------------

The weight-based bootstrap resamples observations or clusters and renormalizes
weights. It does not retrain an entire forest in every replication.
``p_se_boot_ate``, ``p_se_boot_gate``, ``p_se_boot_iate`` and ``p_se_boot_qiate``
control the corresponding inference.

Use ``p_cluster_std`` with ``var_cluster_name`` for clustered inference; see
:doc:`../user_guide/weights_clusters`. When efficiency improvements are enabled through ``gen_ate_eff``,
``gen_gate_eff``, ``gen_iate_eff`` or ``gen_qiate_eff``, the variance
calculation depends on the type of treatment effect being estimated.
See :doc:`../user_guide/estimation` for details.

Parameters
----------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Parameter
     - Purpose
   * - ``p_cond_var``
     - Use conditional moments (default True).
   * - ``p_knn``
     - Use k-nearest neighbors (True) or Nadaraya-Watson (False).
   * - ``p_se_boot_ate``, ``p_se_boot_gate``
     - Weight-based bootstrap for average and group effects.
   * - ``p_se_boot_iate``, ``p_se_boot_qiate``
     - Weight-based bootstrap for individual and quantile effects.
   * - ``p_ci_level``
     - Pointwise confidence level used in effect plots.

See the :py:class:`API <mcf.mcf_main.ModifiedCausalForest>` for details.

Example
~~~~~~~

.. code-block:: python

   from mcf.example_data import example_data
   from mcf import ModifiedCausalForest

   # Generate example data using the built-in function `example_data()`
   training_df, prediction_df, name_dict = example_data()

   my_mcf = ModifiedCausalForest(
       var_y_name="outcome",
       var_d_name="treat",
       var_x_name_ord=["x_cont0", "x_cont1", "x_ord1"],
       # Bootstrap of standard errors for ATE
       p_se_boot_ate=None,
       # Conditional mean & variances are used
       p_cond_var=True,
       # Specifies k-NN method
       p_knn=True
   )

   my_mcf.train(training_df)
   results = my_mcf.predict(prediction_df)
