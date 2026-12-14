Python API
==========


Use the following imports for the classes and functions described below.
Each example needs only the names it uses.

.. code-block:: python

    from mcf import ModifiedCausalForest, OptimalPolicy
    from mcf.optpolicy_main import OptimalPolicyVersions
    from mcf.example_data import example_data
    from mcf.reporting import McfOptPolReport
    from mcf.mcf_llm import McfLlm


.. autosummary::

   ~mcf.mcf_main.ModifiedCausalForest
   ~mcf.optpolicy_main.OptimalPolicy
   ~mcf.optpolicy_main.OptimalPolicyVersions
   ~mcf.reporting.McfOptPolReport
   ~mcf.mcf_llm.McfLlm
   ~mcf.example_data.example_data

ModifiedCausalForest
--------------------

.. currentmodule:: mcf.mcf_main

.. autoclass:: ModifiedCausalForest

.. autosummary::
   :toctree: generated

   ~ModifiedCausalForest.train
   ~ModifiedCausalForest.train_iv
   ~ModifiedCausalForest.predict
   ~ModifiedCausalForest.predict_different_allocations
   ~ModifiedCausalForest.predict_iv
   ~ModifiedCausalForest.analyse
   ~ModifiedCausalForest.sensitivity


OptimalPolicy
-------------

.. currentmodule:: mcf.optpolicy_main

.. autoclass:: OptimalPolicy

.. autosummary::
   :toctree: generated

   ~OptimalPolicy.allocate
   ~OptimalPolicy.predict_regions
   ~OptimalPolicy.evaluate
   ~OptimalPolicy.evaluate_multiple
   ~OptimalPolicy.estrisk_adjust
   ~OptimalPolicy.solvefair
   ~OptimalPolicy.solve
   ~OptimalPolicy.print_time_strings_all_steps
   ~OptimalPolicy.winners_losers

For an application of ``predict_regions()``, see :doc:`user_guide/optimal-policy_example`.


OptimalPolicyVersions
---------------------

.. currentmodule:: mcf.optpolicy_main

.. autoclass:: OptimalPolicyVersions

.. autosummary::
   :toctree: generated

   ~OptimalPolicyVersions.allocate
   ~OptimalPolicyVersions.evaluate
   ~OptimalPolicyVersions.solve
   ~OptimalPolicyVersions.print_time_strings_all_steps


McfOptPolReport
---------------

.. currentmodule:: mcf.reporting

.. autoclass:: McfOptPolReport

.. autosummary::
   :toctree: generated

   ~McfOptPolReport.report


McfLlm
------

.. currentmodule:: mcf.mcf_llm

.. autoclass:: McfLlm

.. autosummary::
   :toctree: generated

   ~McfLlm.prediction_metadata
   ~McfLlm.policy_metadata
   ~McfLlm.add_prediction
   ~McfLlm.add_policy
   ~McfLlm.load_evidence
   ~McfLlm.report

Read the warning in :doc:`user_guide/experimental_features` before using a generated summary.


Example data
------------

.. autofunction:: mcf.example_data.example_data
