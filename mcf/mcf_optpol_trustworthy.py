"""Demonstrate regional certification of an AI policy with human fallback.

MCF 0.12 example. Run this file from a Python environment containing the modified
package modules supplied with it. No arguments or external data are required.

A learns potential-outcome scores and the common-support rule.
B learns the policy tree and, when requested, each leaf's historical modal treatment.
C estimates the AI policy's welfare within each leaf, using its own forest.
D supplies the independent observed human benchmark for certification.
E optionally evaluates the completed rules using an independent forest.
Set its sample share to zero to stop after regional certification.

Outside certified regions, the two fallback options are B's regional modal
treatment and actual human decisions. The latter uses observed E outcomes;
no fitted treatment lottery is needed. Select either fallback or both, in order.
E compares AI, actual humans and the selected hybrids, with joint standard errors
for their differences.

Certification concerns the regional population on A-defined support, conditional on the
learned policy and regions. C training rows, C prediction rows and D outcomes are independent.
The C variance includes the conditional forest contribution and sampling variation of C
prediction covariates. The fitted local-centering function is treated as given.
Final E welfare inference conditions on E prediction covariates. Its observed-outcome
variance contribution uses centered local-centering residuals
with an HC1 correction; without local centering, it uses sample-centered outcomes.
The one-sided certificates are pointwise, without simultaneous error control.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from mcf.example_data import example_data
from mcf import mcfopt_trust_regions as trust
from mcf import mcf_print_stats as mcf_ps


# Set the total number of observations and the shares assigned to A, B, C, D and E.
# Shares must sum to one. E can be zero; then redistribute its share among A-D.
TOTAL_SAMPLE_SIZE = 10_000
NO_TREATMENTS = 3  # Includes treatment 0; synthetic treatment codes are 0, ..., NO_TREATMENTS - 1.
SAMPLE_SHARES = (0.3, 0.1, 0.3, 0.1, 0.2)

# Each region is certified (=trusted) separately at an CERTIFICATION_CUTOFF level.
# No simultaneous guarantee across all regions is imposed by this cutoff.
# For example, using a value of 1.645 corresponds to an approximate 5% one-sided significance level.
# Larger values imply that fewer regions will be considered trustworthy (and thus be certified).
CERTIFICATION_CUTOFF = 1.645

# Select the fallback used outside certified regions: (i) B's regional modal treatment,
# or (ii) actual human decisions. Select either named option in a one-element tuple, or both.
# With both, construct option (i) and then option (ii) from the same AI policy and certificates.
# Joint evaluation keeps the covariance needed for standard errors of their differences.
HUMAN_FALLBACK_OPTIONS = ('human_majority', 'human_probabilistic')

# Fraction of EACH supported C/E sample used to train its inference forest.
# The remainder supplies independent prediction observations; this is
# separate from MCF's honest construction/filling split inside each training part.
C_E_FOREST_TRAINING_SHARE = 2 / 3
OUTPUT_PATH = Path.cwd() / 'trustworthy_regions'

# Select the observed outcome, treatment and unique observation identifier explicitly.
# For empirical data, replace these names and the confounder lists with your own columns.
VAR_Y_NAME = 'outcome'
VAR_D_NAME = 'treat'
VAR_ID_NAME = 'id'

# All 20 observed confounders enter the forests; ordered variables include continuous ones.
# Policy decision variables are chosen separately below and may use a smaller set.
VAR_X_NAME_ORD = ('x_cont0', 'x_cont1', 'x_cont2', 'x_cont3', 'x_cont4', 'x_cont5', 'x_cont6',
                  'x_ord0', 'x_ord1', 'x_ord2', 'x_ord3', 'x_ord4', 'x_ord5', 'x_ord6',
                  )
VAR_X_NAME_UNORD = ('x_unord0', 'x_unord1', 'x_unord2', 'x_unord3', 'x_unord4', 'x_unord5',
                    )

# Select policy decision variables separately to keep the regional rules interpretable.
# Every decision variable must also be among the forest confounders declared above.
POLICY_VAR_X_NAME_ORD = ('x_cont0', 'x_cont1', 'x_cont2')
POLICY_VAR_X_NAME_UNORD = ('x_unord0',)

# Optional MCF constructor keywords shared by A, C and E; empty dictionaries keep class defaults.
# Stage-specific entries override shared entries. C/E retain cs_type=0 because A defines support.
# Individual IATE SEs are unnecessary; regional and policy-welfare SEs are computed separately.
FOREST_KWARGS = {'p_iate_se': False}
# A supplies policy scores for B without inference. Average the two honest forest rounds
# for statistical efficiency; this increases computation. C/E use ordinary inference forests.
FOREST_A_KWARGS = {'gen_iate_eff': True}
FOREST_C_KWARGS = {}
FOREST_E_KWARGS = {}

# Expose the tree method and both split depths, matching the other policy-tree examples.
# The two stages allow at most 2 ** (2 + 2) leaves. Add other constructor keywords as needed.
POLICY_KWARGS = {'gen_method': 'policy_tree',
                 'pt_depth_tree_1': 2,
                 'pt_depth_tree_2': 2,
                 }

# Execute the application directly, following the other distribution examples.
time_start = perf_counter()
time_step = time_start
timings = {}
fallback_options = trust.normalize_fallback_options(HUMAN_FALLBACK_OPTIONS)
if not np.isfinite(CERTIFICATION_CUTOFF) or CERTIFICATION_CUTOFF < 0:
    raise ValueError('The certification cutoff must be finite and nonnegative.')

output_path = Path(OUTPUT_PATH)
output_path.mkdir(parents=True, exist_ok=True)

# 1. Partition once, before any model is fitted; the five outer samples cannot overlap.
# A zero E share leaves all evaluation objects absent while preserving A-D certification.
# Replace this synthetic-data block with an empirical DataFrame and adjust the variables above.
# split_samples retains only the specified observed columns, excluding simulated oracle outcomes.
all_data, _, _ = example_data(obs_y_d_x_iate=TOTAL_SAMPLE_SIZE,
                              no_treatments=NO_TREATMENTS,
                              treatment_specific_heterogeneity=True,
                              descr_stats=False
                              )
samples, counts, split_ids = trust.split_samples(all_data, sample_shares=SAMPLE_SHARES,
                                                 var_y_name=VAR_Y_NAME,
                                                 var_d_name=VAR_D_NAME,
                                                 var_id_name=VAR_ID_NAME,
                                                 var_x_name_ord=VAR_X_NAME_ORD,
                                                 var_x_name_unord=VAR_X_NAME_UNORD,
                                                 policy_x_name_ord=POLICY_VAR_X_NAME_ORD,
                                                 policy_x_name_unord=POLICY_VAR_X_NAME_UNORD,
                                                 )
timings['Data preparation'] = perf_counter() - time_step

# 2. Learn confounder-adjusted scores on A and reuse A's support rule in later samples.
# Support is defined by X alone, before B learns the policy and C/D assess its regions.
time_step = perf_counter()
forest_a, treatments = trust.learn_scores_and_support(samples, counts=counts,
                                                      output_path=output_path,
                                                      var_y_name=VAR_Y_NAME,
                                                      var_d_name=VAR_D_NAME,
                                                      var_id_name=VAR_ID_NAME,
                                                      var_x_name_ord=VAR_X_NAME_ORD,
                                                      var_x_name_unord=VAR_X_NAME_UNORD,
                                                      forest_kwargs=FOREST_KWARGS | FOREST_A_KWARGS,
                                                      )
timings['A: scores and support'] = perf_counter() - time_step
# 3. Learn the policy from A-predicted scores on B; learn B's human modes only for option (i).
# C, D and E do not select the tree, its regions or the modal fallback treatments.
time_step = perf_counter()
policy, metadata, modal = trust.learn_policy(forest_a, b_data=samples['B'],
                                             treatments=treatments,
                                             output_path=output_path,
                                             var_d_name=VAR_D_NAME,
                                             var_id_name=VAR_ID_NAME,
                                             var_x_name_ord=VAR_X_NAME_ORD,
                                             var_x_name_unord=VAR_X_NAME_UNORD,
                                             policy_x_name_ord=POLICY_VAR_X_NAME_ORD,
                                             policy_x_name_unord=POLICY_VAR_X_NAME_UNORD,
                                             fallback_options=fallback_options,
                                             policy_kwargs=POLICY_KWARGS,
                                             )
timings['B: policy learning'] = perf_counter() - time_step

# 4. Reserve independent C/E prediction rows, then compare regional C AI and D human means.
# These certificates determine where the completed hybrids follow the AI recommendation.
time_step = perf_counter()
parts, counts = trust.prepare_inference_samples(samples, counts=counts,
                                                split_ids=split_ids,
                                                forest_training_share=C_E_FOREST_TRAINING_SHARE,
                                                treatments=treatments,
                                                var_id_name=VAR_ID_NAME,
                                                )
timings['C/E: training/prediction split'] = perf_counter() - time_step
time_step = perf_counter()
# In each A-supported population region, C's forest-training and prediction-sample variances
# and the variance of observed human mean welfare in D contribute to the certificate.
forest_c, regional = trust.certify_regions(policy, metadata=metadata,
                                           c_train=parts['C_train'],
                                           c_predict=parts['C_predict'],
                                           d_data=samples['D'],
                                           treatments=treatments,
                                           output_path=output_path,
                                           cutoff=CERTIFICATION_CUTOFF,
                                           var_y_name=VAR_Y_NAME,
                                           var_d_name=VAR_D_NAME,
                                           var_id_name=VAR_ID_NAME,
                                           var_x_name_ord=VAR_X_NAME_ORD,
                                           var_x_name_unord=VAR_X_NAME_UNORD,
                                           forest_kwargs=FOREST_KWARGS | FOREST_C_KWARGS,
                                           )
timings['C/D: regional certification'] = perf_counter() - time_step
# 5. E is optional. Evaluate the selected hybrids jointly with AI and actual-human benchmarks.
# Skipping this block avoids E training, prediction and final policy-welfare calculations.
evaluation = None
timings['E: policy evaluation'] = None
if counts.loc['E', 'assigned'] > 0:
    time_step = perf_counter()
    evaluation = trust.evaluate_policies(policy, regional=regional,
                                         modal=modal,
                                         e_train=parts['E_train'],
                                         e_predict=parts['E_predict'],
                                         treatments=treatments,
                                         output_path=output_path,
                                         cutoff=CERTIFICATION_CUTOFF,
                                         var_y_name=VAR_Y_NAME,
                                         var_d_name=VAR_D_NAME,
                                         var_id_name=VAR_ID_NAME,
                                         var_x_name_ord=VAR_X_NAME_ORD,
                                         var_x_name_unord=VAR_X_NAME_UNORD,
                                         fallback_options=fallback_options,
                                         forest_kwargs=FOREST_KWARGS | FOREST_E_KWARGS,
                                         )
    timings['E: policy evaluation'] = perf_counter() - time_step
# 6. Feed a common collection of result tables to native text/PDF output and CSV files.
# Without E, the report states that evaluation was not requested and shows certification only.
time_step = perf_counter()
report_path = trust.save_results(forest_a=forest_a,
                                 forest_c=forest_c,
                                 policy=policy,
                                 regional=regional,
                                 counts=counts,
                                 evaluation=evaluation,
                                 fallback_options=fallback_options,
                                 output_path=output_path,
                                 cutoff=CERTIFICATION_CUTOFF
                                 )
timings['Reporting and output'] = perf_counter() - time_step
# Keep the results together for inspection in Spyder or an executed module namespace.
# None distinguishes a deliberately omitted evaluation from an estimated value of zero.
forest_e = None if evaluation is None else evaluation['forest']
results = {'report_path': report_path, 'regions': regional,
           'evaluation': None if evaluation is None else evaluation['evaluation'],
           'welfare': None if evaluation is None else evaluation['welfare'],
           'shares': None if evaluation is None else evaluation['shares'],
           'descriptive': None if evaluation is None else evaluation['descriptive'],
           'allocation_analysis': (None if evaluation is None
                                   else evaluation['allocation_analysis']),
           'sample_counts': counts, 'split_ids': split_ids,
           'forests': (forest_a, forest_c, forest_e),
           'policy': policy, 'timings': timings, 'fallback_options': fallback_options}

# Summarise the saved results without printing fitted forests or the full result dictionary.
# The detailed regional estimates and joint policy comparisons are already in the output files.
number_regions = len(results['regions'])
number_certified = int(results['regions']['certified'].sum())
print(f'\nCertified regions: {number_certified} of {number_regions}.')
print('Selected fallback options:', ', '.join(results['fallback_options']))
if results['welfare'] is None:
    print('Final evaluation not requested (sample E share = 0).')
else:
    policy_names = results['shares'].index
    welfare_table = results['welfare'].loc[policy_names, ['welfare', 'se']]
    print('\nFinal policy welfare and standard errors:')
    print(welfare_table.to_string(float_format='{:.6f}'.format))
print('\nPDF report:', results['report_path'])
print('CSV tables and PDF report directory:', output_path)

# Record each completed step and the overall elapsed time; an omitted E has no measured duration.
# Keep the timings in results and a separate CSV, and display them before the usual MCF greeting.
elapsed_seconds = perf_counter() - time_start
timings['Total'] = elapsed_seconds
timing_table = pd.DataFrame.from_dict(results['timings'], orient='index', columns=['seconds'])
timing_table.index.name = 'Step'
timing_table.to_csv(output_path / 'computation_times.csv')
# Use the package's usual hours:minutes:seconds timing display and text-output routing.
# A deliberately omitted E step remains None in the results/CSV and is not timed as zero.
time_string = [f'{name + ":":48}' for name, value in timings.items()
               if value is not None and name != 'Total']
time_difference = [value for name, value in timings.items()
                   if value is not None and name != 'Total']
time_string.append('\nTotal time trustworthy policy workflow:          ')
time_difference.append(timings['Total'])
if forest_a.gen_cfg.with_output:
    results['timing_text'] = mcf_ps.print_timing(
        forest_a.gen_cfg, 'Trustworthy policy workflow', time_string, time_difference,
        summary=True)
    if timings['E: policy evaluation'] is None:
        mcf_ps.print_mcf(forest_a.gen_cfg,
                        'E: policy evaluation: not requested (sample E share = 0).', summary=True)
print('End of computations.'
      '\n\nThanks for using ModifiedCausalForest and OptimalPolicy.'
      '\n\nYours sincerely\nMCF \U0001F600'
      )
