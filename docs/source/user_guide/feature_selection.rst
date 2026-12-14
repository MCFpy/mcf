Feature selection
=================

Removing irrelevant features can improve prediction and reduce computation.
Set ``fs_yes`` to enable sequential feature selection. At each step, the
procedure removes at most one eligible original feature, refits the auxiliary
models and reassesses importance. It stops when none qualifies or at most two
original features remain.

Modified Causal Forest
----------------------

Auxiliary forests predict the selected tree outcome and treatment. Importance is
the loss in held-out prediction performance after permuting a feature. Regression
uses R-squared; classification uses probability MSE by default.

``fs_rel_vi_threshold_y`` and ``fs_rel_vi_threshold_d`` control removal thresholds.
The default ``fs_rel_vi_keep_if='y_or_d_relevant'`` keeps a feature relevant to
either target, so both must be unimportant for removal. ``'y_and_d_relevant'``
can remove a feature when either criterion is weak; ``'y_relevant'`` uses only
the outcome criterion. For ``fs_mse_for_classifier``, explicit ``None`` now uses probability MSE. To reproduce the earlier accuracy setting, pass ``False`` and refit.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Setting in ``ModifiedCausalForest`` with ``fs_yes=True``
     - 0.11.0
     - 0.12.0
   * - Omit ``fs_mse_for_classifier``
     - Probability MSE
     - Probability MSE
   * - ``fs_mse_for_classifier=None``
     - Accuracy
     - Probability MSE
   * - ``fs_mse_for_classifier=True``
     - Probability MSE
     - Probability MSE
   * - ``fs_mse_for_classifier=False``
     - Accuracy
     - Accuracy


The classifier score is the negative mean squared difference between one-hot test labels and predicted class probabilities, averaged over observations and classes. Higher scores are better. A class present only in the test data has predicted probability zero and contributes its squared error. Permuting a useful feature lowers the score. For example, an observation assigned probability 0.8 for the correct binary class scores better under MSE than one assigned 0.6, although both are classified correctly. Regression uses held-out R². Set ``fs_mse_for_classifier=False`` to use the accuracy of the most probable class. ``fs_yes=False`` remains the default.

``train()`` uses ``var_y_tree_name`` and the treatment, using the main arm for versioned treatments. Continuous-treatment relevance uses classes derived from the fitted nearest-neighbour dose grid (``ct_grid_nn``). On the recoded scale, doses at or below the zero tolerance have their own class. Other observations enter the nearest positive grid cell. ``train_iv()`` uses treatment as the first-stage outcome and the instrument as its treatment target, then uses the selected features in both forests. ``fs_rel_vi_keep_if='y_relevant'`` skips the treatment-target model in either case. The classifiers for low-cardinality outcome targets also use the selected score.

Always-in, remain, grouping and BGATE-balancing variables are protected by **mcf**.
Use ``var_x_name_remain_ord`` or ``var_x_name_remain_unord`` to protect required
confounders. Predictive relevance is not a test of causal identification.

Specifying a covariate in ``var_x_name_ba`` does not protect it from removal.
For instance, if work experience must remain in the model, include it in
``var_x_name_remain_ord``. With calibrated ridge adjustment or residual inference,
use a separate selection sample (``fs_other_sample=True``) or turn off feature selection.
See :ref:`bias adjustment and inference <adjusted-inference>`.

Optimal Policy
--------------

Selection uses each policy-score difference relative to the first score. A
feature qualifies for removal only when its importance is at or below
``fs_rel_vi_threshold`` for every difference. Continuous targets use held-out
R-squared; targets with few distinct values use classifier accuracy.

Selection applies to tree and classifier learning. The best-score method
ignores it; ``solvefair()`` and the versioned policy-tree path do not support it.
The protected-variable rules of the **mcf** should not be assumed to apply to policy learning.

Parameter overview
------------------

``fs_other_sample`` reserves observations for feature selection and excludes
them from subsequent fitting. ``fs_other_sample_share`` controls the share.
For policy learning, evaluate training allocations on the dataframe returned by
``solve()``. The class-specific APIs describe thresholds and defaults:
:py:class:`ModifiedCausalForest <mcf.mcf_main.ModifiedCausalForest>` and
:py:class:`OptimalPolicy <mcf.optpolicy_main.OptimalPolicy>`.

Example
--------

.. code-block:: python

    from mcf.example_data import example_data
    from mcf import ModifiedCausalForest

    # Generate example data using the built-in function `example_data()`
    training_df, prediction_df, name_dict = example_data()

    my_mcf = ModifiedCausalForest(
        var_y_name="outcome",
        var_d_name="treat",
        var_x_name_ord=["x_cont0", "x_cont1", "x_ord1"],
        # Parameters for feature selection:
        fs_yes=True,
        fs_mse_for_classifier=None,
        var_x_name_remain_ord=['x_cont0'],
        fs_other_sample=True,
        fs_other_sample_share=0.1,
        fs_rel_vi_keep_if='y_or_d_relevant'
    )


    my_mcf.train(training_df)
    print(my_mcf.var_cfg.x_name_ord)
    print(my_mcf.var_cfg.x_name_unord)

The output records the sequential selection and retained features.
