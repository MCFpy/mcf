FAQ
==========================

.. contents::
   :local:
   :depth: 2

Installation
------------

- **How do I install the package?**

  You can install the package following the :ref:`Installation Guide <installation-guide>`.

  On Intel Macs follow :ref:`platforms` first. On other supported systems, use the following command.

  .. code-block:: bash

     python -m pip install "mcf==0.12.0"

Usage
-----

- **Where are my estimation and policy results?**

  MCF ``predict()`` returns a dictionary. In OptimalPolicy, ``solve()`` returns the fit dictionary and the retained data used for fitting. ``allocate()`` returns the allocation dictionary, and ``evaluate()`` returns an evaluation dictionary whose ``results_dic`` contains summaries for each rule. Enabled estimation output is in the resolved directory recorded by the fitted object. MCF exposes ``results['path_output']``, and policy exposes ``result['outpath']``. A PDF is created by calling ``McfOptPolReport(...).report()``. Its default directory is ``Path.cwd() / 'output'``.

  .. code-block:: python

      forest.train(training_df)
      results = forest.predict(prediction_df)
      print(results.keys())

  `Run mcf_all_parameters.py <https://github.com/MCFpy/mcf/blob/main/examples/mcf_all_parameters.py>`__

- **Which rows passed common support?**

  To see exclusions, inspect ``results['common_support_probabilities']`` from prediction or the analogous ``common_support_probabilities_tree`` and ``common_support_probabilities_fill_y`` from training. These tables require an active support check and enabled output. The ID and ``on_support`` indicator identify observations. For just the retained processed prediction data use ``mcf.predict(pred_df, exit_after_commonsupport=True)['inputdata_on_support']``. A usual prediction with IATE DataFrame return enabled includes the retained rows and estimates in ``iate_data_df``.

- **Do I include heterogeneity variables in the covariates?**

  Specify group-effect variables using ``var_z_name_cont``, ``var_z_name_ord`` or ``var_z_name_unord``. MCF adds them to its forest covariates automatically. With ``p_ate_no_se_only=True``, group variables are ignored, so specify at least one forest covariate through ``var_x_name_ord`` or ``var_x_name_unord``.

- **Why did estimates change after upgrading?**

  If you used bias adjustment, check which observations define the target population in :doc:`algorithm_reference/inference`. If you used feature selection, check the meaning of ``None`` in :doc:`user_guide/feature_selection`.

- **What's the difference between ordered and unordered variables?**

  Ordered variables are numerical variables that have a natural order, such as age or income. To increase the speed of the **mcf** algorithm, specify binary variables also as ordered ones.  Unordered variables, also known as categorical variables, are variables that don’t have a natural order, such as occupation or nationality.

Troubleshooting
---------------

- **I'm getting an error when I try to install the package. What should I do?**

  Make sure you have the latest version of pip installed. If the problem persists, please use the `issue tracker <https://github.com/MCFpy/mcf/issues>`__.

- **I'm getting an error with Ray. What should I do?**

  If you're getting an error with Ray, try resetting the kernel before every training. This can often solve issues related to Ray. If the problem persists, please use the `issue tracker <https://github.com/MCFpy/mcf/issues>`__.

- **The package has been installed successfully, but I'm getting an error when I try to import it. What should I do?**

  This could be due to a conflict with other packages or an `issue <https://github.com/MCFpy/mcf/issues>`__ with your Python environment. Try creating a new virtual environment and installing the package there. If the problem persists, please open an `issue <https://github.com/MCFpy/mcf/issues>`__ on the GitHub repository.

- **I'm getting unexpected results when I use the package. What should I do?**

  Make sure you're using the package as intended. Check the documentation and examples to see if you're using the functions and classes correctly. If you believe the results are incorrect, please open an `issue <https://github.com/MCFpy/mcf/issues>`__ on the GitHub repository.

- **The package is running slower than I expected. What can I do to improve performance?**

  Performance can depend on many factors, including the size of your data and your hardware. Check the documentation for tips on improving performance, specially the :ref:`Computational <computational-speed>` section.

- **I'm having trouble understanding how to use a certain feature of the package. Where can I find help?**

  The documentation is the best place to start. It provides a detailed explanation of all features and how to use them. If you're still having trouble, consider opening an `issue <https://github.com/MCFpy/mcf/issues>`__ on the GitHub repository.

- **I am getting an error during the Common Support Analysis, what can I do?**

  Are you sure the variables specified under 'var_x_name_unord' are discrete unordered ones? You might have provided a continuous ordered variable, but a discrete unordered one is expected. This raises a ValueError of the form:

   ::

      ValueError: Found array with 0 sample(s) (shape=(0, 1001)) while a minimum of 1 is required by RandomForestClassifier.
