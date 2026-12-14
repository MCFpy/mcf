Algorithm Reference
=======================

Here you can find a detailed explanation of the core processes involved in the **mcf**. Key methods such as training, inference, local centering, and the use of :math:`CBGATEs` and :math:`BGATEs` of the Modified Causal Forest module are covered. Additionally, the Policy Tree algorithm used in the Optimal Policy module is presented.

For bias adjustment and the interpretation of standard errors, see :doc:`algorithm_reference/inference`. The `treatment versions example <https://github.com/MCFpy/mcf/blob/main/examples/mcf_versions.py>`__ illustrates how to estimate separate effects for different versions of a programme.

Modified Causal Forest
----------------------

.. toctree::
    :maxdepth: 1
    :numbered:

    algorithm_reference/training
    algorithm_reference/inference
    algorithm_reference/local_centering
    algorithm_reference/bgates_cbgates
    algorithm_reference/QIATEs

Optimal Policy
--------------

.. toctree::
    :maxdepth: 1
    :numbered:

    algorithm_reference/optimal-policy_algorithm
    algorithm_reference/fairscores

The `policy evaluation example <https://github.com/MCFpy/mcf/blob/main/examples/mcf_optpol_trustworthy.py>`__ compares a learned rule with observed decisions on independent samples.
