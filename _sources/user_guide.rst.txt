User Guide
=======================

Choose a topic below or download a complete example to adapt to your data.

Modified Causal Forest
----------------------

.. toctree::
    :maxdepth: 1
    :numbered:

    user_guide/estimation
    user_guide/data_cleaning
    user_guide/weights_clusters
    user_guide/common_support
    user_guide/feature_selection
    user_guide/post_estimation_diagnostics
    user_guide/experimental_features
    user_guide/computational_speed

Optimal Policy
--------------

.. toctree::
    :maxdepth: 1
    :numbered:

    user_guide/optimal-policy_example

Example scripts
---------------

Each script in the `examples folder <https://github.com/MCFpy/mcf/tree/main/examples>`__ can be downloaded separately. Start with the minimal example for the estimator you want to use.

**Modified Causal Forest**

- `Estimate treatment effects with the minimum set of parameters <https://github.com/MCFpy/mcf/blob/main/examples/mcf_min_parameters.py>`__
- `Choose estimation options and update prediction settings <https://github.com/MCFpy/mcf/blob/main/examples/mcf_all_parameters.py>`__
- `Predict on the retained outcome sample used to fill the forest <https://github.com/MCFpy/mcf/blob/main/examples/mcf_training_prediction_data_same.py>`__
- `Find observations on common support across several training samples <https://github.com/MCFpy/mcf/blob/main/examples/mcf_commonsupport.py>`__
- `Balance groups before comparing treatment effects <https://github.com/MCFpy/mcf/blob/main/examples/mcf_bgate.py>`__
- `Estimate quantiles of individualised treatment effects <https://github.com/MCFpy/mcf/blob/main/examples/mcf_qiate.py>`__
- `Estimate global and local effects with an instrumental variable <https://github.com/MCFpy/mcf/blob/main/examples/mcf_iv.py>`__
- `Distinguish treatment versions and pool them for prediction <https://github.com/MCFpy/mcf/blob/main/examples/mcf_versions.py>`__

**Optimal Policy**

- `Learn an allocation rule with the minimum set of parameters <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_min_parameters.py>`__
- `Compare policy methods and their settings <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_all_parameters.py>`__
- `Account for estimation uncertainty in policy scores <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_estimation_uncertainty.py>`__
- `Adjust policy scores or decision variables for fairness <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_fairness.py>`__
- `Allocate treatments and their versions <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_versions.py>`__
- `Measure how decision variables affect policy welfare <https://github.com/MCFpy/mcf/blob/main/examples/optpolicy_welfare_importance_example.py>`__
- `Estimate treatment effects and learn a policy tree <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_combined.py>`__
- `Compare policy-tree decisions with observed human decisions <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_trustworthy.py>`__
- `Prepare a draft summary of the results with a local language model <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_combined_llm.py>`__
