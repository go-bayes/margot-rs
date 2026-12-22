# What the engine implements and how to verify it

The runner estimates average outcomes under a modified treatment policy and the natural exposure course. Both arms use the same participants and share each fitted exposure and observation law. The runner reports their difference for continuous outcomes, including outcomes already expressed in standard deviation units. For binary outcomes it also reports their risk ratio and, when inference is available, a multiplicative 95% confidence interval.

## Roadmap

| Goal | Implementation and entry point | Scope |
|---|---|---|
| G1 · Analysis contracts | `margot-core::schema`, `margot-data`, `margot-sdr` | The first profile specifies two exposure occasions, ordered finite exposure domains, monotone observation and positive baseline weights. The foundations document the identification and inference assumptions. |
| G2 · Planning | `margot-core`, binary `margot-plan` | The planner validates metadata, constructs nested partitions and counts fits, predictions and storage requirements before execution. |
| G3 · Cohorts and policies | `margot-data::PreparedCohort`, `PolicySpec`, `PooledCap` | Typed views enforce the risk set at each occasion. Policy mapping includes every exposure value that maps to the observed value. |
| G4 · Baseline learners | `margot-learners`, binary `margot-bench-learner` | The library fits weighted averages and ridge models for real, binary and multinomial responses. |
| G5 · Estimation and inference | `margot-sdr::estimate_paired_for_outcome` | Given cross-fitted predictions, backward recursion yields both arm estimates, the difference, the optional ratio and uncertainty under participant or cluster sampling. |
| G6 · Cross-fitting and ensembles | `margot-data::assign_nested_folds`, `margot-engine::ensemble`, `margot-learners` | Inner validation determines ensemble weights. Further folds select penalties. Each training partition keeps whole clusters together. |
| G7 · Bounded execution | `margot-engine::run_pipeline`, `margot-core::resources` | The runner shares a thread budget across outer folds, first-stage arms and candidate fits. The `run` command can resume completed phases from verified checkpoints. The planner estimates memory requirements. The runner still needs to enforce the total memory budget across workers. |
| G8 · End-to-end run | `margot-engine`, binary `margot-run` | The runner accepts prepared cohorts and policy images in JSON and produces estimates, support summaries, learning records and inference status for generated examples. Large-sample validation belongs to G9. |
| G10 · Interface and reporting | The `margot-rs` binary and the `margotrs` R package | Analysts can prepare inputs, validate a plan, run individual analyses or batches, inspect reports and import tables. The executable validates plans and fits the models. |
| G12 · Extended learners | `margot-learners`, `margot-bench-learner`, `margot-engine::ensemble` | The engine fits proportional odds, lasso and elastic net, with fold-specific penalty selection. Forests and histogram boosting also fit categorical exposure laws. All three tree families, including XBART, fit continuous and binary responses. |

The [goal graph](../goal-graph.md) defines the broader milestones. The [dependency audit](dependency-audit.md) identifies the 21 locked registry packages and their roles.

## Behaviour covered by regression tests

Training requests bind responses and weights to the validated predictors and row order. Observation reasons distinguish dropout at the current occasion from dropout at an earlier occasion. The arm and partition on each raw joint contribution restrict trimming to the intended population. Type-7 interpolation agrees with the reference floating-point values, including when most contributions are zero.

Centring predictors and using scale-aware optimality criteria protect regression fits when covariates have different units. Active-set least squares can drop an earlier candidate and solve on differences between nearly identical prediction columns. A limited-memory multinomial solver supports wider designs. Probability validation covers scalar binary predictions, and canonical floating-point encoding makes request digests reproducible.

| Cross-fitting and learner selection | Expected behaviour |
|---|---|
| Targets for the outer refit | Each outer refit trains on the union of inner validation targets. A participant’s downstream fit excludes that participant’s inner fold, even when a learner can interpolate its training outcomes. Inner and penalty training targets retain the approximation based on predictions for their own training rows. |
| Complementary robustness case | A generated population has confounded exposures, a direct first-exposure effect and a noisy intermediate covariate. Correct linear outcome regressions recover the known effect despite misspecified exposure probabilities. |
| Signed responses | A sole eligible learner receives weight 1. With multiple learners, the default policy rejects an all-zero solution to normalised non-negative least squares (NNLS). An explicit alternative selects the eligible learner with the lowest validation loss and records the reason. |
| Missing predictions | Missing predictions at the first stage start at NaN and trigger an error if the recursion uses them. |
| Cached targets | The cache distinguishes training-only requests from requests that also require validation responses, preventing reuse of an incomplete result. |
| Error reporting | Error messages name the failed task, cause and candidate count while structured records retain the predictions for investigation. |
| Ordinal probabilities | An extreme linear predictor may give zero probability to an unobserved level through underflow. Policy arithmetic still requires a positive denominator when division is necessary. |
| Penalty selection | A penalty receives infinite validation loss if any fold exhausts its iterations. JSON represents infinite loss as `null` alongside the fold, penalty and cause. A converged alternative remains eligible. |
| Independent assertions | Generated exposure and observation probabilities determine the expected held-out contributions. Changing a validation outcome changes validation loss while the training fit and held-out prediction stay the same. |

| Tree fitting, scheduling and inference | Expected behaviour |
|---|---|
| Weights in the forest | The six bootstrap draws in the fixture now distinguish all five weighting rules. The expected success probability is 3/7. |
| Boosting penalties | The leaf penalty and minimum child Hessian are fractions of the root Hessian in each round. A split can separate a subgroup with 5% prevalence. |
| Worker errors | The runner joins all workers started in a batch before returning the earliest fold error. A budget of zero workers fails before dispatch. |
| Required intervals | A required interval applies to the additive contrast. A nonpositive augmented arm average precludes the log interval. The ratio record gives the reason. |
| Penalty path | The number of fitted models must equal the number of requested penalties before validation scoring begins. |
| Refit fallback | Each refit attempt starts with an empty fallback reason. The successful combination records its own selection rule. |
| Initial log odds | With unequal class weights and splitting disabled, the first boosting round must predict the weighted prevalence of 0.7. |
| Histogram subtraction | With a ten-billion-fold weight range, subtracting the smaller child can change the preferred cut. A direct count must recover the original cut. |
| Tied forest splits | Two identical predictors have equal gain for every bootstrap sample containing both classes. Each fit grows 1 tree. The root feature varies across seeds. |
| Complementary robustness | An independent outcome coin produces a nonzero terminal residual. Changing only the coin from −1 to +1 must change the augmented outcome by twice the product of the contributions from exposure and observation at both occasions. |

| Checkpoints, tree predictions and reporting | Expected behaviour |
|---|---|
| Checkpoint compatibility | The run identity includes a SHA-256 digest of the workspace and member manifests, `Cargo.lock`, the script that builds the engine and every file under each crate’s `src` directory. It also identifies the compilation target and the version of Rust. The manifest, component wrappers and phase records reject unknown fields. |
| Rare binary outcomes | The binary tree fit uses the same lower bound on curvature in the working response and its precision. Each row’s weighted score at the start of the sweep is bounded in magnitude by its normalised weight times the effective sample size. |
| Floating-point recovery | The pinned JSON parser uses its `float_roundtrip` feature. Finite checkpoint values recover their original 64 bits, including the sign of zero. |
| Inference requests | The runner validates interval eligibility and binary outcomes before opening the checkpoint directory. Users can request different inference, declare the weight mechanism or request a risk ratio when reusing the fitted phases. |
| Reordered input | The fixture reverses the source rows and removes a first-stage component. The entire untimed report must match a fresh fit on the reversed input. Both fits process participants in identifier order. |
| Validation rows | The runner compares the participant identifiers in a saved phase with the validation risk set for that fold and occasion. A missing or extra participant produces an error naming the component. |
| Residual variance | On the standardised outcome scale, the continuous tree fit shrinks the weighted average of squared residuals towards 1 after each sweep. Three prior observations contribute to the update. |
| Binary prediction | Each retained ensemble yields a probability. Predictions average those probabilities across sweeps. |
| Split probabilities and leaf draws | The two observations have outcomes −1 and +1 and admit only the cut between them. The prior probability of splitting at the root is 0.5. With a prior variance of 1 for the leaf and a residual variance of 1, the posterior probability of stopping is about 0.412. A second fixture compares leaf draws with their expected values after the variance update. |
| Worker errors | If a worker panics, the error identifies the outer fold. It includes the original message from a borrowed or owned string. |
| Timing records | Version 1 adds `timings.resumed_components` to timed reports. The array lists recovered component filenames in sorted order and is empty on a fresh run. Untimed reports omit timing details. |
| Durable writes | On every target the runner syncs the component file before renaming it. On Unix it also syncs the directory. |

### Recovery and extended learners

Use `margot-run --checkpoint-dir DIR` to save each outer fold’s shared exposure and observation predictions, terminal predictions under each arm and first-stage predictions under each arm. The first-stage checkpoint also retains the nested targets needed by the second arm. Both policies use the same terminal model. For example, if the shifted terminal prediction is missing, the runner refits the terminal model to recover that prediction. [Checkpoint format](../../crates/margot-engine/src/checkpoint.rs) · [Run phases](../../crates/margot-engine/src/pipeline.rs)

Alongside the build identity, the manifest identifies the cohort values in participant order, both policies at both occasions, realised folds, schema versions, engine version and model settings. Use a new checkpoint if the runner will skip a different set of exposure laws. Eligible runs can reuse fitted phases after changes to timing, worker count, requested inference, weight mechanism or the request for a risk ratio. Each component has a checksum that also identifies its run, phase, fold and arm where applicable. [Recovery fixtures](../../crates/margot-engine/tests/checkpoint.rs)

A shared policy lists the assigned exposure values in the order of the declared levels. Version 1 also accepts two vectors in time order (`ByOccasion`) and uses that form in reports when the maps differ. For example, on levels 1 through 7, `"shift": [[1,2,3,4,5,6,7],[2,3,4,5,6,7,7]]` keeps the first exposure natural and raises the second by 1 level up to 7. The first exposure ratio equals 1 for every participant. The first-stage regression for the shifted arm still trains on outcomes augmented under the second-occasion shift. [Policy and recursion fixture](../../crates/margot-engine/tests/pipeline.rs)

By default the runner fits an exposure law at each occasion. Set `skip_identity_exposure_laws` to `true` to omit that fit when both policies leave every exposure level unchanged. The exposure ratio equals 1 for participants who reach the occasion. For participants who dropped out earlier, the ratio at that occasion is undefined (`null` in JSON). Even if a nested training fold contains only a subset of the exposure categories, the identity ratio follows from the policy map. The runner still fits the observation law and identifies the skipped exposure law in the learning and support records.

Accelerated Bayesian additive regression trees (XBART) sample a split or a leaf from a Gaussian marginal likelihood and a depth-dependent split prior. The weighted prototype uses the effective sample size to calibrate that likelihood. For continuous outcomes, the variance update averages the residual variance across the effective sample and assigns three prior observations a variance of 1. The variance has a lower bound of 0.0001. For binary outcomes, each sweep uses a Newton working response with curvature bounded below by 0.000001. Predictions average the retained draws on the outcome scale for continuous outcomes and on the probability scale for binary outcomes. The defaults discard eight sweeps and retain fifteen ensembles of thirty trees each. [He, Yalov and Hahn (2019)](https://proceedings.mlr.press/v89/he19a.html) · [Weighted prototype](../../crates/margot-learners/src/fit/trees/xbart.rs)

### Report detail and outcome-wide runs

Both `margot-rs run` and `margot-rs run-batch` accept `--report-detail full|compact`. A compact fit scores validation rows in batches. Candidates share the predictor matrix for each batch. Dense predictions determine weights in the same participant order as a full fit. The compact report retains estimates, available intervals, support summaries and learner weights. A resumed `run` can use full checkpoints for a compact report. A full report requires a refit for each component saved in compact format. [Ensemble fitting](../../crates/margot-engine/src/ensemble.rs) · [Recovery](../../crates/margot-engine/tests/checkpoint.rs)

Forest, histogram boosting and XBART can use the same training features to construct bins at each requested resolution. Reuse requires the same design and positive-weight rows. Folds of one cohort read a single row-major copy of its predictors, which is freed when no design uses it. The tree learners reuse buffers for histograms and split searches. Boosting updates scores at the leaves. The engine assigns spare threads within an outer fold to candidate fits and to the two arms after preparing their first-stage targets. A fit can also borrow idle threads to grow the trees of a forest, or the class trees of one boosting round. It returns a thread after its current tree when another fit needs it. Each of those trees has its own random stream, so the number of threads does not change the result. Refit failures take effect in candidate order. [Tree fitting](../../crates/margot-learners/src/fit/trees.rs) · [Shared predictors](../../crates/margot-data/src/rows.rs) · [Fold scheduling](../../crates/margot-engine/src/ensemble.rs)

Both batch schemas assign outer folds once across the baseline cohort. Each outcome retains its own final observation mask. For example, a participant who reports wellbeing but skips the anxiety measure contributes an observed wellbeing score. Both analyses include that participant at baseline. For three exposure occasions, the runner shares the three exposure laws and the first two observation laws. Reuse requires the same task, prediction sides, training and validation participants, and learner settings. The runner fits the final observation law and regressions separately for each outcome. [Batch implementation](../../crates/margot-engine/src/batch.rs) · [Standalone comparisons](../../crates/margot-engine/tests/batch.rs)

With `run-batch --checkpoint-dir DIR`, the manifest records the engine build, schema version, shared columns, policies, realised folds and shared settings, including report detail and timing mode. Each outcome has a file named with the first 16 hexadecimal digits of the SHA-256 hash of its name. The checksum binds the report to the manifest, outcome name, specification and effective settings. On restart, the runner verifies every saved report before fitting any new or changed outcomes. Text inspection gives the contrast and requested ratios for each outcome. CSV export retains the outcome name in every table. [Checkpoint code](../../crates/margot-engine/src/checkpoint.rs) and [CLI fixtures](../../crates/margot-engine/tests/margot_cli.rs)

### Indexed estimation across exposure occasions

Version 2 uses the declared history at each exposure, fits the final regression on observed outcomes and fits each earlier regression on the augmented response from the following occasion. A zero step returns the prediction under the assigned exposure. Each arm’s average uses every baseline participant and the original baseline weights. With two exposures, version 2 retains the version-1 task names and seed paths. Longer histories use indexed names such as `g/3` and `m/2/shift`. [Multi-wave engine](../../crates/margot-engine/src/multi_wave.rs)

A multi-wave run defaults to one nested level (`min(T - 1, 1)`) for constructing training responses, reported as `nesting_mode = "full"` for two waves and `"partial"` for three or more waves. Setting `nesting_depth_limit` to `0` (`"none"`) skips inner nesting, while setting it to $T - 1$ (`"full"`, e.g. `3` on four waves) requests all levels. At the depth limit, the runner constructs the next occasion’s responses once per arm from fits on the current training partition. Learners and penalties use those responses for training and scoring within that partition. Every downstream fit excludes the outer validation fold. The runner records the deepest target split reached. A fit can proceed when the upper bound on the number of chains per outer fold is at most 1,024, counting distinct penalty partitions.

Both arms share the exposure and observation fits for each partition and occasion. Under `uncapped_reference`, a nested regression beginning at the second exposure needs laws from the second exposure onwards. Its training support and cumulative effective sample sizes begin at the occasion identified by `first_occasion`. Pooled trimming uses every occasion to estimate each training threshold. [Design and recursion](../design/t-wave-generalisation.md)

## Catalogue by crate

The catalogue covers 224 functions marked with `#[test]` and five compile-fail doctests. Each entry describes an assertion in the source. Run `cargo test --workspace --locked` to execute the suite.

### `margot-core` (27)

The planner suite covers the metadata contract, execution graph and messages returned to callers. [Planner](../../crates/margot-core/tests/planner.rs) and [CLI](../../crates/margot-core/tests/cli.rs)

| Function | Invariant and failure detected |
|---|---|
| `canonical_sha256_matches_an_independent_byte_digest` | A known byte sequence has a known hash, and oversized integer literals and misspelt controls fail before they can identify an unintended request. |
| `p01_strict_json_and_canonical_map_order` | Reordering the members of a JSON object leaves the digest unchanged, while changing array order changes its identity and duplicate names invalidate the request. |
| `p02_claimed_evidence_never_promotes_invented_metadata` | Assertions in the input leave evidence status unknown and attempted fits at zero, preventing unsupported claims of validation. |
| `p03_p04_reject_temporal_weight_mask_and_event_violations` | Future predictors, post-exposure weights, re-entry and incompatible events invalidate the plan before an unsupported causal comparison can proceed. |
| `p05_partitions_are_nested_and_keep_whole_unequal_clusters` | Every validation unit appears once within its parent and remains disjoint from training even when clusters differ in size. |
| `p05_p07_empty_risk_sets_fail_without_fold_reduction` | An empty risk set for the outcome invalidates the request with its declared fold count, while trimming uses all baseline rows. |
| `p06_response_capabilities_and_domain_are_checked` | Learners must support the requested response, category order and weight convention to avoid fitting a different nuisance model. |
| `p09_p29_inference_gates_are_additive_and_never_execute` | The planner records concurrent reasons for unavailable inference and rejects a required interval when its basis is unavailable. |
| `p10_supplied_components_never_fall_back_to_fitting` | An incompatible request for precomputed components fails before the planner can substitute new fits. |
| `p11_p12_p14_reference_graph_counts_and_reuse` | Worked task counts agree under four reuse settings, and reused fits share both seed and training membership. |
| `p13_fixed_mode_has_no_selection_or_child_contexts` | Prespecified weights require only the outer fits, detecting unintended tuning. |
| `p15_p16_graph_rejects_training_leakage_and_backward_edges` | Invalid dependencies expose training contamination and violations of execution order before dispatch. |
| `p17_no_all_data_refit_and_no_dispatched_work` | The planner keeps fitted tasks inside training partitions and reports zero attempts, preventing an all-cohort refit. |
| `p18_metadata_perturbations_protect_outer_and_inner_training_keys` | Mutating validation weights leaves the corresponding training identities intact, while changing the seed changes partition identity. |
| `p19_p20_p22_p23_memory_envelopes_admit_three_one_zero_workers` | Worked memory budgets admit 3, 1 or 0 workers and account for extra dense matrices, detecting overcommitment. |
| `p21_unknown_and_overflowing_bounds_do_not_certify_resources` | Missing bounds and overflowing arithmetic leave the memory requirement uncertified. |
| `p24_storage_includes_retained_outputs_old_files_and_staging` | The storage estimate includes retained output and replacement staging to account for space beyond the final file size. |
| `p30_uncapped_graph_and_buffers_are_distinct` | The untrimmed plan has its own expected fit counts, prediction scopes and buffer sizes, with zero trimming tasks. |
| `overflow_and_planner_limits_fail_before_unbounded_expansion` | Oversized unit counts, row totals and integers fail before graph expansion can exhaust memory. |
| `consumed_policy_weights_and_response_change_relevant_keys` | Changing a policy, ensemble weights or outcome units changes the identities of fits that use the changed input, preventing stale reuse. |
| `unchanged_risk_sets_require_identical_baseline_weight_totals` | An unchanged risk set must retain its weight total, while removing a tiny positive weight can leave the rounded total unchanged. |
| `convex_selection_declares_aligned_predictions_response_and_weights` | Every ensemble solve depends on aligned validation predictions, labels and weights, including recursive targets at the first occasion. |
| `canonical_float_fields_match_golden_bytes_and_digest` | Reference bytes and a known digest distinguish adjacent floating-point inputs and detect changes in numeric formatting. |
| `invalid_fixtures_emit_the_same_report_from_stdin_and_file` | Both input modes return identical error records and exit codes for future predictors and ineligible intervals. |
| `invented_fixture_emits_conditional_json_and_no_execution` | The planner returns 3,420 planned fits and zero attempts for the example, distinguishing estimated workload from completed work. |
| `unknown_command_is_a_structured_failure` | An unsupported command returns machine-readable failure and a nonzero exit status. |
| `split_identity_matches_the_canonical_digest` | Streaming the split identity gives the same digest as the canonical encoding. |

### `margot-data` (15)

Cohort construction restricts predictors to information available at each occasion. Policy arithmetic distinguishes exposure probabilities, observation probabilities and trimming thresholds. [Cohorts](../../crates/margot-data/tests/cohort.rs) and [policy arithmetic](../../crates/margot-data/tests/factors.rs)

| Function | Invariant and failure detected |
|---|---|
| `split_identity_is_order_independent_cluster_safe_and_nested` | Reordering rows leaves fold identity unchanged and every child unit belongs to its parent’s training rows, preventing cluster leakage. |
| `outer_holdout_and_post_decision_mutations_cannot_reach_training` | Mutating held-out rows and later measurements leaves first-exposure training inputs unchanged, detecting temporal or fold leakage. |
| `censored_rows_are_retained_but_terminal_labels_require_r3` | Prediction retains reached participants, scoring requires an observed outcome, and shifting the current exposure leaves earlier history intact. |
| `check_cohort_contract_at_construction` | Invalid identities, weights, histories, domains and observation records fail before they can determine analytic risk sets. |
| `unreached_transition_has_its_own_reason` | The reason for an unreached transition differs from observed loss, preventing inconsistent observation histories. |
| `complete_preimages_and_ordered_division` | Policy ratios sum the mass of every value mapped to the observed exposure and distinguish identity and structural zero from undefined division. |
| `pooled_type7_includes_all_zeros_and_keeps_raw_factors` | Reference quantiles include structural zeros, retain raw values and reject thresholds from another arm or partition. |
| `row_membership_digest_matches_the_canonical_digest` | Hashing participant, unit and fold in order gives the canonical membership digest. |
| `shared_rows_equal_each_view_row_and_show_no_other` | The shared copy of the predictors matches every row of standard and paired views. Printing a view’s rows shows none that belong to other folds. |
| `a_selection_of_rows_reaches_only_those_rows` | A selection of a selection keeps to its own rows, and reading beyond them fails. |
| `folds_share_one_copy_until_the_last_is_dropped` | Folds over the same predictors use one copy, and dropping the last one frees it. |
| `a_row_without_every_value_finite_is_never_shared` | A view that includes a missing or nonfinite predictor gets no shared copy. |
| `shifts_that_differ_only_in_the_sign_of_zero_are_kept_apart` | Two shifted exposures share a copy only if every bit agrees. |
| `stage_one_targets_require_the_same_ids_in_the_same_order` | The training view rejects dense targets with the wrong row count or a different ordering of participant IDs. |
| `multi_wave_type_seven_includes_structural_zeros_and_identity_mass` | With 99 raw steps, including three zeros after dropout, the threshold lies between the 98th and 99th values. An identity law with zero fitted mass retains a ratio of 1. |

### `margot-learners` (76)

Binary and multinomial ridge fits use damped Newton steps for up to 64 coefficients. Larger fits use limited-memory BFGS (L-BFGS), as do proportional-odds fits with more than 24 coefficients. For example, income around 80,000 and survey ratings from 1 to 7 give slopes with different curvatures. L-BFGS centres the search coordinates and scales updates by the curvature of each coordinate at the initial fit. The ridge penalty applies to slopes in those original units. Analytic solutions, score equations and constrained optima provide independent comparisons for the fitted models. The suite also covers access to cohort partitions and input to the learner binary. [Numerics](../../crates/margot-learners/tests/numerics.rs) · [Partition views](../../crates/margot-learners/tests/partition.rs) and [CLI](../../crates/margot-learners/tests/runner.rs)

| Function | Invariant and failure detected |
|---|---|
| `mean_is_invariant_for_each_response_kind_and_logits_tolerate_collinearity` | Rescaling weights leaves fitted averages unchanged and duplicate predictors receive equal penalised logistic slopes. |
| `nnls_can_remove_an_initially_active_candidate` | A candidate that first reduces error can finish with zero weight, detecting solvers that retain an incorrect active set. |
| `weighted_mean_rates_domain_order_and_rank_deficient_ridge` | Hand-derived averages, class frequencies and ridge coefficients detect lost category order and instability with duplicate columns. |
| `first_order_conditions_from_held_model_predictions_and_weight_invariance` | Scores reconstructed from predictions vanish at each fitted optimum and common weight scaling leaves the fits unchanged. |
| `intercept_only_rare_class_extreme_weights_and_out_of_range_logits` | Rare-class frequencies remain correct with very large weights and extreme logits yield valid boundary probabilities. |
| `fail_explicitly_on_bad_requests_single_class_and_exhausted_iterations` | Invalid data, unsupported class coverage, exhausted iterations, insufficient workspace and cancellation produce identifiable failures. |
| `column_schema_predictions_and_unsupported_responses` | A learner rejects the wrong response type and a fitted model rejects renamed predictors, preventing misaligned predictions. |
| `nnls_and_simplex_solve_different_weighted_problems` | Analytic solutions distinguish normalising NNLS coefficients after fitting from requiring the weights to sum to 1 during fitting. |
| `raw_scale_covariates_have_componentwise_stationary_fits` | Regression and ensemble solutions meet componentwise optimality tolerances when age and income have very different scales. |
| `correlated_and_duplicate_candidates_reach_the_optimum_on_a_small_face` | Highly correlated and duplicate prediction columns retain the known optimum within a bounded number of active-set updates. |
| `binary_combinations_validate_each_scalar_probability` | Invalid component probabilities and mismatched widths fail before a weighted average can conceal the error. |
| `ordinal_score_in_cutpoint_coordinates_and_binary_equivalence` | The ordinal fit satisfies the score equations at ordered cutpoints and reproduces binary logistic probabilities for two categories. |
| `raw_ordinal_lbfgs_recovers_the_same_known_optimum_after_centring` | In a seven-category model, the case weights at each design point equal the model probabilities. Fits on raw and centred predictors must recover the prescribed cutpoints and all 20 slopes within 79 iterations. |
| `unpenalised_lbfgs_ignores_constant_nonzero_columns` | With zero penalty, multinomial and proportional-odds fits must recover the known probabilities in the presence of constant predictors. |
| `ordinal_reports_exact_absent_positive_weight_levels` | Counts and missing-class labels reflect positive weights in declared order, preventing spurious ordinal support. |
| `elastic_net_path_matches_independent_subgradient_and_ridge_limit` | Elastic-net and lasso solutions satisfy the subgradient conditions along the penalty path and approach ridge as the mixing parameter approaches zero. |
| `standardised_solution_maps_to_raw_features_and_uses_training_scale` | Back-transformed coefficients reproduce the analytic prediction and another row’s prediction stays constant after adding an extreme held-out value. |
| `raw_multinomial_newton_converges_at_30_coefficients` | With seven exposure levels, raw survey ratings, age and income, Newton must converge in fewer than 80 iterations. Each predicted probability for the reference row must agree with a separate dense Newton fit within 10⁻⁹. Every raw coefficient must have an absolute penalised score below 10⁻⁹. |
| `raw_multinomial_lbfgs_converges_at_72_coefficients` | With 72 coefficients, L-BFGS must meet the same criteria for iterations, probabilities and scores. Both solvers must reject a workspace budget 1 byte below the reported bound. |
| `large_multinomial_matches_dense_newton_under_linear_workspace_budget` | Limited-memory multinomial fitting agrees with dense Newton fitting under a budget too small to store the dense Hessian. |
| `solve_positive_definite_system_from_lower_triangle` | A known linear system verifies that the solver uses the stored lower triangle in the correct orientation. |
| `qr_resolves_a_direction_lost_by_forming_the_gram_matrix` | QR factorisation recovers a nearly dependent direction that disappears in floating-point normal equations. |
| `log_loss_uses_logits_even_if_a_probability_underflows` | Loss computed from logits stays finite for an observed class whose reported probability rounds to zero. |
| `ordinal_underflow_allows_zero_mass_away_from_the_observed_denominator` | An extreme ordinal predictor can produce a valid zero mass while a policy division by an observed zero denominator still fails. |
| `prediction_and_scoring_use_the_same_held_out_ids_and_training_feature_order` | Training matrices must match their validated views and scoring keeps predictions in participant order, preventing swapped responses or predictors. |
| `blocks_add_rows_in_the_order_of_a_plain_loop` | The regression kernels take four rows at a time and match a loop over single rows in every bit, for any number of rows. |
| `scaling_a_row_handles_constant_features_and_scales_without_a_finite_reciprocal` | Standardisation sets constant predictors to zero and divides by scales too small to invert. |
| `blocked_sweeps_match_one_coordinate_at_a_time_bit_for_bit` | Updating HAL coefficients four at a time gives the same gradient bits as updating them singly. |
| `quoted_csv_and_invalid_records` | Quoted CSV fields parse correctly and malformed records fail, preventing silent column shifts. |
| `stdin_json_predicts_every_held_out_row_in_source_order` | The binary emits twelve normalised probability vectors and changing a held-out response leaves its fold’s fitted coefficients unchanged. |
| `csv_file_runs_a_weighted_ridge_on_realised_folds` | The CSV entry point returns both ridge fits and the four expected row identities, detecting lost folds or reordered output. |
| `standardisation_excludes_held_out_features_in_both_penalised_cli_modes` | Perturbing a held-out predictor leaves training coefficients unchanged in lasso and elastic-net runs, detecting leakage in standardisation. |

Forests draw uniformly with replacement from training rows with positive weight. Each draw contributes its case weight to the loss. The normalised weights of all draws in a tree sum to 1. Boosting uses all positive-weight training rows in every round. For squared error, their Hessians sum to 1. For binary log loss, the sum is at most 0.25. The default leaf penalty equals 1% of the root Hessian for that round. The minimum child Hessian uses the same scale. All three tree learners require positive training weight in each binary class. [Tree learners](../../crates/margot-learners/src/fit/trees.rs) · [Numerical comparisons](../../crates/margot-learners/tests/trees.rs) · [Binary probabilities](../../crates/margot-learners/src/fit/trees/link.rs) · [Histogram recount](../../crates/margot-learners/src/fit/trees/arena.rs) · [CLI comparisons](../../crates/margot-learners/tests/runner.rs)

For `ResponseKind::Categorical`, histogram boosting (`HistGbm`) fits a separate tree for each class in each round. All trees in a round use the same starting probabilities. A probability forest (`Forest`) selects splits by the reduction in weighted Gini impurity and averages the class proportions in the leaves across trees. Both learners return probabilities in the declared exposure order. A forest prediction of zero probability for an observed class has finite squared error during stacking. During penalty selection, zero probability for the observed class gives that penalty infinite log loss. [Categorical trees](../../crates/margot-learners/src/fit/trees/categorical.rs) · [Ensemble scoring](../../crates/margot-engine/src/ensemble.rs)

| Function | Invariant and failure detected |
|---|---|
| `softmax_stumps_match_three_weighted_newton_steps_from_the_same_priors` | In the first boosting round, all three class trees must reproduce the leaf updates and probabilities derived by hand. |
| `probability_forest_chooses_the_larger_weighted_gini_gain` | Known bootstrap draws determine the winning split and both leaves’ class probabilities, including the zeros in the pure leaf. |
| `seven_class_trees_reduce_held_out_interaction_and_threshold_log_loss` | On a seven-level exposure, each tree learner must attain less than 85% of the smaller held-out log loss from multinomial ridge and proportional odds. |
| `multiclass_bins_weights_support_and_workspace_follow_the_training_partition` | Both learners reproduce fits with shared bins and give the same predictions after weights are rescaled. An invalid domain or a missing class takes precedence over a small workspace. |
| `multiclass_link_retains_rare_tails_and_exact_unit_sums` | Representable softmax tails stay positive. After normalisation, zero masses remain zero and the probabilities sum to 1. |
| `sibling_recount_compares_a_rare_class_to_the_root` | A small class mass left after histogram subtraction triggers a recount against the original root mass. |
| `prediction_rejects_mismatched_leaf_storage` | Prediction returns a numerical failure when a leaf has the wrong type or its offset lies outside the stored probabilities. |
| `categorical_tree_cli_preserves_the_requested_domain_and_all_validation_rows` | Both tree learners return twelve held-out probability vectors through the CLI and retain the requested level order. |
| `tree_learners_reduce_held_out_interaction_loss_for_both_response_kinds` | On a separate grid of predictor values, each tree learner must attain less than 35% of the ridge learner’s squared prediction error for continuous and binary responses. |
| `normalised_case_weights_preserve_tree_splits_and_predictions` | Multiplying every case weight by 0.001 or 1,000 gives the same split features, thresholds and child indices. Held-out predictions must agree within an absolute tolerance of 10⁻¹² for both response kinds. |
| `seeded_bootstrap_uses_case_weights_once_in_each_drawn_leaf` | Six known draws give a class probability of 3/7 and a continuous prediction of −18/7. Omitting weights gives 1/2 and squaring weights gives 6/19. Counting each sampled row once gives 1/5 with weights or 1/4 with equal weights. |
| `one_boosting_round_matches_newton_leaves_gain_and_child_hessian` | Hand-derived updates specify both leaves for squared error and log loss. The root remains unsplit when the required gain exceeds the derived gain or a child Hessian falls below its minimum. |
| `tree_streams_replay_and_break_ties_independently_of_row_scoring` | Repeating a stream reproduces the fitted nodes and predictions. Two predictors coincide in training. Across seeds, both predictors appear at the root of individual trees. |
| `quantiles_exclude_zero_weight_rows_and_prediction_uses_raw_thresholds` | Extreme values in two zero-weight rows leave the fitted trees unchanged. A value equal to the median threshold takes the lower branch. A value just above the median takes the upper branch. |
| `tree_controls_class_support_and_workspace_fail_explicitly` | All three tree learners identify missing binary classes, unsupported responses, invalid settings and cancellation. The fit succeeds at the reported workspace bound. Reducing the budget by 1 byte produces a failure. |
| `sibling_histograms_recover_the_four_regularised_leaf_updates` | Four groups with unequal weights have known Newton updates. Each prediction must match its group’s update after the learner obtains a child histogram by subtraction. |
| `all_byte_bins_are_addressable_and_constant_columns_have_no_cuts` | A split isolates the last of 256 distinct values across a design with three additional constant predictors. Each constant predictor has zero thresholds. Four columns require 1,024 bytes for the bin indices of 256 rows. |
| `binary_link_matches_reference_probabilities_and_retains_rare_tails` | For small probabilities and large positive or negative log odds, binary probabilities and log loss agree with reference values within floating-point tolerance. |
| `tree_cli_matches_json_and_csv_with_identical_folds_and_settings` | JSON and CSV inputs give identical held-out predictions for all three tree learners. Changing a held-out predictor and response leaves the training loss and the other held-out prediction unchanged. |
| `unsplit_binary_boost_predicts_weighted_prevalence` | With splitting disabled, the prediction equals the weighted prevalence of 0.7 after the first Newton update. |
| `rare_binary_boost_resolves_a_five_percent_subgroup` | A predictor identifies ten cases among 200 observations. With a minimum child Hessian of 4% of the root Hessian, fitted risks must exceed 0.8 for cases and fall below 0.02 for controls. |
| `extreme_weight_sibling_recount_agrees_with_direct_split` | At a weight ratio of 10¹⁰, subtraction alone chooses threshold 0. Recounting the sibling must recover threshold 1 and the predictions from direct counts. |
| `xbart_replays_retained_sweeps_and_bins_only_positive_training_rows` | Changing a zero-weight predictor leaves the trees unchanged. A separate fit retains each sweep in turn. Averaging the draws reproduces the reported prediction under both response models. A constant training outcome requires zero sweeps. |
| `xbart_rejects_malformed_retained_sweeps` | Prediction reports a numerical failure for zero sweeps, zero trees per binary sweep, an inconsistent tree count or an overflow in the expected count. |
| `xbart_single_leaf_matches_hand_weighted_gaussian_and_logit_draws` | Weights of 3 and 1 imply an effective sample size of 1.6. Known normal draws determine the first continuous and binary predictions, the average probability over two sweeps and its log loss. |
| `xbart_rare_binary_prevalence_bounds_the_working_gradient` | At a weighted prevalence of 0.00000001, the minority leaf must match its expected logit. The retained ensembles must give finite probabilities strictly between 0 and 1. |
| `xbart_two_rows_choose_each_side_of_the_posterior_cut_boundary` | Two seeded uniform draws fall on opposite sides of the probability of stopping. The first must stop at the root and the second must split. |
| `xbart_second_sweep_uses_shrunk_residual_variance` | The first sweep fits two rows with a squared residual average near 0.002. Both leaf draws in the second sweep must agree with a variance near 0.601. |
| `shared_training_bins_preserve_tree_parameters_and_prediction_bits` | All three tree families must reproduce fitted parameters and predictions with shared and independently constructed bins. |
| `boosting_training_loss_matches_rescoring_the_finished_trees_bit_for_bit` | Scoring the finished ensemble reproduces the training objective and gradient from the leaf updates. |
| `shared_bins_reject_another_design_weight_support_or_resolution` | Reuse fails for another design, a different set of positive-weight rows or an unavailable resolution. |
| `root_histogram_equals_the_general_histogram` | With few or many predictors and 2 to 256 bins, the faster histogram for a tree’s first node matches the general one in every bit. |
| `root_counts_are_kept_only_where_they_fit_and_change_no_tree` | The row counts behind that histogram never raise the least workspace that shared bins accept, and the trees are the same without them. |
| `a_fitted_tree_holds_no_more_nodes_than_admission_allows` | A forest and a boosted ensemble fitted to five rows allocate room for at most nine nodes per tree. |
| `cut_scan_chooses_the_split_of_a_plain_scan` | Scanning cuts in blocks selects the same split as testing them one at a time, including across empty bins and constant predictors. |
| `class_scan_chooses_the_split_of_a_scan_that_skips_nothing` | With 2 to 10 classes and weights as small as 10⁻³⁰⁰, alone or mixed with larger ones, skipping cuts that cannot win leaves the selected split unchanged. |
| `class_scan_keeps_a_small_gain_beside_a_dominant_class` | One row outweighs 20,701 others, each in its own class. The scan must still select the slightly better of two cuts, although squaring the small weights loses them to rounding. |
| `softmax_by_class_matches_each_row_bit_for_bit` | Computing boosting probabilities for many rows at once matches the calculation for one row in every bit. |
| `sampling_exponential_is_accurate_and_stops_at_its_floor` | The exponential used for XBART cut weights agrees with the system function to within four units of rounding error. |
| `cut_table_draws_the_same_cut_as_the_plain_posterior` | In 600 simulated nodes, XBART draws the same cut as a direct calculation of the posterior. The prior variances range from 10⁻³⁰⁰ to 10³⁰⁶, and some priors are large enough to hide the differences between cuts. |
| `a_nonfinite_cut_score_is_a_numerical_failure` | A cut whose score overflows stops the fit with a numerical failure. |
| `borrowed_threads_change_no_tree_and_are_always_returned` | Forests and categorical boosting fit the same trees with 0, 1 or 6 borrowed threads. Each thread goes back separately, whether the fit succeeds, is cancelled or is asked to return it early. |
| `a_recalled_helper_takes_no_further_job` | A helper asked for its thread after 0 to 3 jobs stops there and returns it, even if the request comes while it waits for its next job. The main thread finishes the remaining jobs. |
| `mixed_resolutions_retain_quantiles_signed_zero_and_rare_levels` | Shared bin layouts reproduce the cut points and bin indices for each requested resolution. |

### `margot-sdr` (11)

Known nuisance predictions isolate the sequentially doubly robust (SDR) recursion and inference arithmetic from fitting. [Estimator suite](../../crates/margot-sdr/tests/sdr.rs)

| Function | Invariant and failure detected |
|---|---|
| `hand_recursion_and_paired_cluster_and_participant_inference` | Hand-derived augmented outcomes, participant influences, cluster totals and covariance detect wrong recursion order or independent-arm variance. |
| `rescaling_changes_only_unnormalised_totals` | Rescaling all baseline weights scales raw unit totals while leaving points, centred influences and standard errors unchanged. |
| `exact_regressions_or_exact_joint_factors_recover_intervention_truth` | An enumerated population recovers the known effect with either correct outcome regressions or correct exposure and observation probabilities. |
| `unavailable_intervals_keep_the_point_and_all_applicable_reasons` | Regularisation, an uncertain weight mechanism and too few units retain eligible point estimates and report each reason for withholding inference. |
| `rejects_misaligned_factors_invalid_rows_and_missing_required_predictions` | Invalid participant records and missing values fail on a reached path, while altering unreachable predictions leaves the estimate intact. |
| `externally_supplied_step_is_capped_before_backward_recursion` | An imported joint contribution is trimmed before recursion, detecting trimming of the final augmented outcome instead. |
| `constant_augmented_outcome_has_zero_dispersion_with_unequal_weights` | A constant response has zero dispersion despite unequal baseline weights, detecting spurious uncertainty from rounding. |
| `binary_risk_ratio_matches_hand_paired_influences_for_participants_and_clusters` | A risk ratio of 2/3 has log variance 127/54 by participant and 169/36 by cluster under four weight scales, detecting lost covariance or an incorrect multiplicative interval. |
| `risk_ratio_preserves_defined_points_and_reports_each_inference_gate` | Ratios and log ratios obey their respective domains, and unavailable ratio inference retains its reasons alongside eligible additive estimates. |
| `indexed_two_wave_sdr_matches_paired_arithmetic` | The two SDR interfaces agree on participant contributions, unit totals and inference. |
| `three_and_four_wave_dropout_and_paired_log_influences` | With dropout at each transition, the row contributions give a known weighted contrast, standard error on the log scale and interval for the risk ratio. |

### `margot-engine` (95)

The next table lists 82 engine tests. The 13 command-line tests in the interface section bring the crate total to 95. Generated cohorts exercise the public engine and its binary. A separate comparison distinguishes eligible learners with different validation losses. [Pipeline](../../crates/margot-engine/tests/pipeline.rs) · [Ensembles](../../crates/margot-engine/src/ensemble.rs)

| Function | Invariant and failure detected |
|---|---|
| `exact_paired_effects_and_reproducible_reports_for_both_outcomes` | A balanced population gives known continuous and binary effects, shared probabilities, expected support counts and byte-identical untimed reports. |
| `outer_outcome_mutation_leaves_every_owned_training_fit_unchanged` | After changing a held-out outcome, the estimate changes, training records stay intact and the resulting cluster variance agrees with direct summation. |
| `trimmed_intervals_are_labelled_and_weight_requirements_apply` | Trimmed runs label approximate Wald intervals. Unsupported weight mechanisms and point-only requests omit interval variance. |
| `grid_selection_is_nested_by_cluster_and_failures_remain_visible` | Penalty validation stays within the owning training clusters and a failed candidate retains its cause while the survivor receives weight 1. |
| `cli_reads_fixture_and_stdin_and_reports_invalid_input` | File and standard input yield the same contrast, and invalid input returns a failed status suitable for automated callers. |
| `stage_one_inner_targets_and_fits_exclude_the_inner_validation_outcome` | Mutating an inner validation outcome changes validation loss while leaving the split’s training digests and prediction unchanged. |
| `final_cap_pools_all_held_out_steps_once_and_reports_strict_exceedances` | Sorted held-out contributions reproduce each final threshold and strict exceedance count, detecting per-fold trimming or counting ties as exceedances. |
| `multinomial_penalty_search_uses_five_cluster_disjoint_folds` | Each multinomial search realises five validation folds and scores both penalties, detecting skipped tuning folds. |
| `outer_stage_one_refit_uses_the_union_of_inner_validation_targets` | The outer regression predicts 11/12 from inner held-out targets in a population where using full-training predictions would give 3/5. |
| `exact_outcome_regressions_recover_truth_with_confounding_and_misspecified_exposure` | Near-unpenalised outcome regressions recover the known effect with confounded exposures, detecting erroneous dependence on a correct exposure model. |
| `single_candidate_and_all_zero_policies_handle_standardised_outcomes` | Signed responses give a lone learner weight 1 and distinguish strict all-zero failure from an explicitly recorded fallback. |
| `all_zero_fallback_selects_lowest_validation_loss_for_signed_targets` | When both candidates predict in the wrong direction, the optional fallback chooses the learner with lower loss even if it appears second. |
| `penalty_nonconvergence_excludes_only_the_failed_grid_value` | The iteration budget allows only the larger penalty to converge and each failed fold has a recorded cause. |
| `sequential_and_parallel_outer_folds_emit_identical_untimed_json` | Runs with 1, 4 and 8 requested workers produce identical report bytes across four outer folds. |
| `binary_report_pairs_log_influences_before_aggregating_by_sampling_unit` | The generated risk ratio is 3/2 and its log variance is 4/3447 by participant or 1/99 by cluster, detecting errors in aggregation, interval construction or weight rescaling. |
| `binary_report_gates_log_intervals_and_continuous_ratios_require_opt_in` | The engine includes risk ratios by default for binary outcomes, accepts explicit requests for continuous outcomes and withholds log intervals for regularised or nonpositive risks. |
| `four_family_stack_replays_across_workers_and_uses_held_out_stage_one_targets` | For a standardised continuous outcome and a binary outcome, four learner families produce identical untimed reports with 1 or 4 workers. Independent predictions for the inner validation folds reproduce the natural-arm refit targets. The binary interval brackets the risk ratio and is symmetric on the log scale. |
| `zero_worker_budget_is_rejected` | A request for zero workers returns an error naming the setting. |
| `partial_folds_and_partial_arms_resume_with_byte_identical_reports` | The restored untimed report must match an uninterrupted run byte for byte after deleting a fold or selected arm files. A completed file keeps its timestamp. |
| `incompatible_cohort_policy_and_learner_settings_leave_the_manifest_intact` | The runner must reject an existing checkpoint after a change to an outcome, a policy, a penalty or `skip_identity_exposure_laws`. The original manifest stays intact. |
| `truncated_modified_and_swapped_components_fail_without_replacement` | The runner identifies the damaged component after truncation, a change in predictions or substitution of the other arm’s file. |
| `cli_resumes_from_checkpoint_directory_in_either_argument_order` | The file path and checkpoint option work in either order on successive runs. |
| `reordered_source_rows_reuse_verified_xbart_folds` | A partial XBART refit after row reversal must match a fresh run on the reversed rows byte for byte. |
| `manifest_binds_workspace_source_target_and_compiler` | A change to any of the three build identifiers invalidates the manifest. When both occasions still need an exposure law, the runner reuses every component under either setting of the skip option. |
| `rejected_inputs_leave_an_empty_directory_and_inference_upgrades_reuse_every_phase` | Three rejected policies leave the checkpoint directory empty. The first changes the natural exposure at occasion 1. The second changes it at occasion 2. The third shifts the second exposure outside its domain. The directory also stays empty after an ineligible interval request or a binary analysis request for a nonbinary outcome. A subsequent run reuses all ten components across two folds to produce intervals and a risk ratio. |
| `checkpoint_phases_roundtrip_finite_binary64_patterns_exactly` | Each of 4,102 finite values must retain every bit through a save and reload of the phase records. The fixture covers both signs, every finite exponent, subnormal values and signed zero. |
| `checksummed_payloads_reject_unknown_fields_and_incorrect_validation_ids` | A valid checksum accompanies each malformed phase. Unknown fields and missing or extra validation rows must each produce an error naming the component. |
| `worker_panic_identifies_fold_and_recovers_both_string_payload_types` | The worker error must name the fold and report a borrowed or owned string. Other payloads receive an explicit description. |
| `second_occasion_only_policy_recovers_the_effect_and_changes_stage_one_targets` | Raising only the second exposure adds three units for half the population. The estimated difference must equal 1.5. Participants lost after the first occasion identify the difference between the first-stage predictions under the two arms. |
| `skipping_a_shared_identity_law_recovers_the_second_occasion_effect_with_a_missing_inner_class` | Every participant in a nested training split has the same first exposure. The default run must report `MissingClasses`. Skipping the identity law must give a first-occasion ratio of 1 in both arms and recover the known second-occasion effect of 1.5 within 10⁻⁹. |
| `skipped_second_occasion_ratios_are_absent_for_unreached_rows` | When both policies leave the second exposure unchanged, all 288 participants who reach that occasion have a ratio of 1. The ratio is undefined for the 96 unreached participants. The natural, shifted and contrast estimates must agree byte for byte whether the runner fits or skips the exposure law. |
| `penalty_log_loss_distinguishes_zero_mass_from_a_small_positive_tail` | Zero probability for the observed class disqualifies the penalty. The smallest positive categorical probability has finite log loss. |
| `exact_zero_in_multinomial_tuning_excludes_only_the_affected_penalty` | The weak penalty assigns zero probability to a held-out class. The engine records the affected fold and selects the stronger penalty. |
| `zero_forest_mass_reaches_stacking_ratios_and_support` | Both ensemble rules retain valid forest zeros. The fitted ratios, counts of observed zero masses and effective sample sizes agree with the held-out laws. |
| `zero_forest_mass_rejects_a_nonidentity_division` | The runner rejects a policy ratio that requires division by an observed zero probability. |
| `coefficient_digest_includes_base_margins_and_leaf_probabilities` | The fitted models have different digests when only their starting margins or their leaf probabilities differ. |
| `seven_class_exposure_trees_stack_and_resume_with_binary_risk_ratios` | Both ensemble rules retain seven-class exposure predictions and a finite risk ratio. Resuming with a missing fold checkpoint reproduces the report bytes. |
| `non_lexicographic_input_ids_match_in_single_and_batch_at_one_and_four_threads` | With participant IDs in nonlexicographic order, the batch matches each standalone fit at 1 and 4 threads. |
| `compact_batch_with_two_folds_and_five_threads_matches_serial_and_full_digest` | The compact batch matches the serial and standalone reports and retains the full report’s digest of shared laws. |
| `continuous_and_binary_outcomes_inherit_the_batch_ratio_request` | Binary and continuous outcomes inherit the batch request for a ratio. An individual outcome can override the request. |
| `compact_multiclass_tree_batch_matches_both_standalone_reports` | Boosted trees and forests fit both the three-level exposure and the binary observation indicators. The compact reports for the continuous and binary outcomes must each match their standalone JSON byte for byte. |
| `mixed_batch_reproduces_every_standalone_report_byte_for_byte` | Binary and continuous outcomes retain their own observed counts. Each report matches its standalone run. |
| `compact_mixed_batch_matches_standalone_and_replays_at_eight_threads` | A two-outcome compact batch gives identical report bytes at 1 and 8 threads. Each complete outcome report matches its standalone fit, including available intervals. |
| `changing_a_terminal_mask_and_reordering_endpoints_preserve_other_reports` | After a change to a final mask and a reversal of outcome order, the other reports and the digest of shared laws agree with the original run. |
| `a_new_stage_one_penalty_grid_adds_only_its_nested_shared_fits` | Outcomes with the same additional tuning splits reuse their shared laws. A standalone fit reproduces learning and inference. |
| `different_penalty_fold_counts_match_each_standalone_report` | Outcomes using two or three penalty folds match their respective standalone reports. |
| `serial_batch_matches_threaded_runs_with_identity_skip_and_r3_overrides` | A batch reproduces standalone fits with a skipped identity law and different libraries for the final observation model. |
| `standalone_input_errors_in_later_outcomes_precede_any_batch_fit` | Invalid data or an empty learner library in a later outcome produce its standalone error before an earlier outcome fits. |
| `three_wave_batch_matches_each_standalone_at_both_details_and_thread_budgets` | Three outcomes with different terminal masks reproduce their standalone report bytes in full and compact detail at 1 and 8 threads. Changing the third outcome’s final mask leaves the first two reports identical. |
| `three_wave_batch_counts_only_shared_exposure_and_early_observation_fits` | The shared fit count agrees with the distinct exposure and early observation tasks. The batch needs fewer fits than separate analyses. |
| `changed_and_added_outcomes_resume_only_the_matching_report` | After changing B’s terminal library and adding C, the runner recovers A. All three untimed reports match the standalone fits byte for byte. |
| `inherited_outcome_library_changes_refit_only_outcomes_using_the_default` | The runner reuses an outcome’s report when the outcome overrides a changed default terminal library. |
| `malformed_shared_masks_are_reported_before_outcome_validation` | The runner reports an incorrect number of masks or a mask of the wrong length as a shared input error. |
| `multi_wave_batch_validates_each_terminal_transition_before_fitting` | Invalid terminal masks, reasons, values and source missingness identify the affected outcome before the runner writes a checkpoint. |
| `invalid_batches_fail_before_fitting` | Invalid outcome names, masks, values, libraries and schema fields fail validation. |
| `compact_checkpoints_share_fit_identity_and_full_reports_recover_their_audit` | A compact run can reuse full checkpoints. A full run recovers omitted records from compact components. |
| `stripping_only_the_compact_tag_invalidates_the_checksum` | Removing the `report_detail` field from a compact component invalidates its checksum. |
| `parallel_stage_one_checkpoints_resume_a_missing_arm_at_either_budget` | Runs with 1 and 10 threads reproduce the missing checkpoint and the uninterrupted report byte for byte. |
| `nonlexicographic_input_ids_recover_the_exact_binary_policy_effect_in_both_reports` | Both detail levels recover a risk difference of 0.5 to the last bit when participant identifiers sort differently as strings and numbers. |
| `compact_preserves_scientific_results_and_learning_for_both_outcomes` | After removing participant records, full and compact reports agree on inference, support and learning for both outcome kinds. |
| `five_family_reports_are_byte_identical_across_nested_thread_budgets` | Five candidate families produce the same untimed report with 1, 2, 3, 8 and 10 threads. |
| `parallel_binary_candidate_failure_preserves_the_untimed_report` | The serial and parallel reports record the same candidate failure for an unsupported binary response. |
| `every_algorithm_predicts_the_same_bits_in_one_row_uneven_and_full_batches` | Every learner gives the same predictions when the validation design is split into batches of different sizes. |
| `a_pool_takes_up_threads_freed_while_it_runs` | A pool with one thread grows to three when two become free, and returns them afterwards. |
| `a_pool_passes_on_a_panic_and_returns_its_threads` | A panic in one job reaches the caller with its message, and every borrowed or lent thread is accounted for. |
| `refit_failure_reselects_before_recording_later_candidates` | After a refit fails, the engine selects again and records only fits that the serial procedure would use. |
| `final_laws_follow_the_supplied_baseline_order` | Assembly uses the participant ID to retrieve each row’s laws and identifies missing IDs. |
| `shared_law_hits_require_the_same_rows_prediction_sides_and_fit_spec` | Cache reuse requires matching partitions, prediction sides and fit settings. The compact cache omits each candidate’s validation predictions and detects predictions bound to other rows. |
| `two_wave_reader_preserves_learning_support_and_paired_inference` | The two readers agree on every required learning record, factor, contribution and interval for continuous and binary outcomes. |
| `three_wave_factorial_recovers_both_policies_with_dropout` | A balanced population gives the known difference and risk ratio for a shift at every exposure or at the last two exposures. |
| `four_wave_full_and_capped_nesting_replay_across_budgets` | Four-occasion estimates and support agree across report formats. The untimed reports at each depth agree at 1 and 8 threads. |
| `late_holdout_mutations_leave_all_outer_training_fits_and_caps_unchanged` | At depth zero and at full depth, every training record and threshold for the fold agrees after changes to the held-out third covariate, exposure, final mask and outcome. |
| `indexed_histories_masks_and_split_feasibility_fail_closed` | Invalid histories, observation masks, terminal outcomes and infeasible splits produce errors. |
| `three_wave_cli_inspects_and_exports_each_occasion` | The individual-outcome command writes a compact report. Inspection shows the third exposure and fitting time. Export writes six support rows and all three timing phases. |
| `indexed_exposure_laws_retain_multiclass_tree_predictions` | At all three occasions, forests and histogram boosting return probabilities in the declared order for three exposure levels. |
| `outcome_three_shifts_only_the_current_exposure` | After swapping the two levels of the third exposure, each reached participant retains the original values of both earlier exposures and all covariates. |
| `confounded_three_wave_population_is_doubly_robust` | The population averages are 7 under the natural course and 11.25 under the shift. Ridge regression recovers both with constant models for exposure and observation. With both laws correctly specified, constant and tree regressions for the outcome also recover the two averages. |
| `penalised_libraries_replay_at_zero_and_one_target_levels` | At three and four occasions, all four candidates fit. Serial and parallel reports agree byte for byte. Full and compact reports agree on estimates, uncertainty, support and learning weights. |
| `six_occasions_share_one_tree_at_the_default_depth` | With six exposures and a nesting depth of two, the test allows at most 41 terminal regressions per outer fold, including the regressions fitted within each penalty split. |
| `rejects_oversized_target_tree_before_checking_fit_feasibility` | A request for 15 nested levels exceeds the chain budget before the runner inspects the training folds. |
| `rejects_unknown_version_two_configuration_field` | A misspelt depth setting produces an error naming the field. |
| `preflight_names_the_empty_terminal_validation_fold` | An empty terminal risk set on the validation side produces an error naming the affected fold. |

### Using the interfaces from a shell and from R

The 13 Rust integration tests below cover the analyst commands and report publication. [Rust source](../../crates/margot-engine/tests/margot_cli.rs)

| Function | Invariant and failure detected |
|---|---|
| `plan_matches_core_and_inspects_conditional_and_invalid_reports` | The saved plan agrees with the core planner. Text and JSON inspection retain the nine axes, counts, resources and reasons for each status. A parse failure produces an invalid plan that can also be inspected. |
| `run_overrides_threads_resumes_and_protects_saved_reports` | A two-worker run saves a report. A second write requires permission to replace the file. Recovery retains the estimates and learning records and identifies all ten recovered components in the report and timing table. |
| `binary_tables_copy_estimates_and_quote_multiline_failures` | A binary report retains the risk ratio and its logarithm in separate rows, with reasons for unavailable inference. An existing table prevents publication of the other tables. With replacement enabled, a failure containing a comma, quotation marks and a line break survives CSV escaping. |
| `late_output_conflict_preserves_both_files` | A second writer creates the destination during a run. The error gives the path to the completed JSON file and both files retain their contents. |
| `malformed_inputs_versions_and_options_return_structured_errors` | Malformed run inputs, unknown report versions, missing arguments and invalid thread counts produce a structured failure and exit code 2. |
| `compact_and_full_reports_have_identical_inspection_and_csv_projections` | Inspection and CSV export give the same summaries for full and compact reports. |
| `partial_batch_resume_replays_untimed_bytes_for_both_schemas` | The runner recovers the original report bytes when a checkpoint is missing, the outcomes have changed order and the thread count has increased from 1 to 4. The checkpoint filename is independent of punctuation in the outcome name. |
| `batch_checkpoints_verify_all_files_before_replacement_or_resume` | The runner stops before replacing a report if shared settings change or a checkpoint is missing its manifest, damaged, swapped or a symlink. |
| `batch_checkpoints_require_matching_report_detail_in_both_directions` | Both schemas reject a change between full and compact detail. Every file retains its original contents. |
| `single_and_batch_checkpoint_directories_are_mutually_exclusive` | The runner rejects a directory created by the other command before writing a second manifest. |
| `untimed_batch_exports_only_the_timings_header` | For either schema, an untimed batch produces a timings CSV with just the header. |
| `inspect_and_export_resumed_batches_project_every_outcome_in_order` | Both schemas list the resumed outcome. The CSV estimates, support and learning rows agree with the individual exports for every outcome. |
| `run_batch_accepts_stdin_and_files_and_emits_inspectable_exportable_runs` | Batch input works from a file or standard input. Each compact outcome can be inspected and exported independently. |

The R package suite runs offline with synthetic records. The `test_package` entry point runs the four groups of assertions listed below. Setting `MARGOT_RS_BIN` also exercises the executable. [Package tests](../../r/margotrs/tests/test_package.R)

| R function | What it checks |
|---|---|
| `test_presets` | The JSON for all seven presets matches the expected candidate objects, settings and field names. Outcome presets require an explicit outcome kind, role presets reject a supplied kind and each preset rejects unused tuning arguments. The helper `.margot_rs_count` rejects non-integer values and dimensioned inputs, including one-element matrices and arrays. |
| `test_files` | Both kinds of Git checkout marker protect output paths. Reading four CSVs from a result, an export directory or its parent preserves column types, including wholly missing confidence limits and a header-only timings table. Missing files, zero-byte files and empty headers raise distinct errors. |
| `test_batch_libraries` | A binary endpoint can override a shared continuous terminal library. If the endpoint inherits the ridge candidate, preparation fails. Each endpoint's earlier regressions require real responses and its final observation regression requires binary responses. |
| `test_client_inputs` | Both input schemas check masks and learner roles. Live fits use all five terminal candidates for continuous and binary outcomes. The untimed binary fit exports a header-only timings table. After doubling the continuous scores in a three-exposure batch, the engine reuses the binary report, refits the score and exports tables that agree with the report. |

Run the package suite from the workspace root. Use an absolute path to the executable because R runs the suite from a temporary directory.

```sh
export MARGOT_RS_BIN="$PWD/target/release/margot-rs"
pkg="$PWD/r/margotrs"
(cd "$(mktemp -d)" && R CMD build "$pkg" && R CMD check --no-manual margotrs_0.1.0.tar.gz)
```

The source-client script loads the client with `source()` from the workspace root. Its single `test_client` function covers the eight cases listed below using invented records. [R client cases](../../r/tests/test_client.R)

```sh
MARGOT_RS_BIN=target/release/margot-rs Rscript --vanilla r/tests/test_client.R
```

| Case | Invariant and failure detected |
|---|---|
| Input precision and weight dependencies | The client must retain every bit of `0.1 + 0.2` and the smallest positive normal double in JSON. The largest supported seed is written as an integer. A known weight rule requires an explicit declaration of its dependencies. |
| Continuous outcome | A standardised outcome passes from a data frame through fitting, both inspection formats and all four tables. Assertions cover the difference scale, observation masks, source missingness, histories, learner weights, support counts and skipped exposure laws. Invalid mask order, exposure types and binary outcomes must fail before fitting. |
| Binary outcome | The ratio row gives the point and confidence limits on the ratio scale. The companion row gives the point, standard error and confidence limits on the log scale. The console summary includes the ratio. |
| Multiple outcomes | The R client returns named continuous and binary reports with their own observed counts. Compact reporting keeps the digest of shared laws. |
| Multi-wave batch | A continuous score and a binary event use different final masks at three exposure occasions. Partial resume recovers the binary outcome, reproduces the score contrast and exports twelve support rows with the observed counts for each outcome. |
| Recovery | Reusing the checkpoint with a different worker count gives identical arm and contrast estimates. The timing table names every recovered component. |
| Storage and replacement | Both Git directory markers and worktree files protect descendants, including paths reached through a symlink. Refusing an overwrite or rejecting new input leaves the previous files intact. An explicit overwrite can succeed. |
| Planning | The invented request returns a conditional plan with nine axes and reasons. An invalid request returns the planner’s error code and reason. |

### Compile-fail doctests · 4 examples

The compiler rejects each example. The enclosing item identifies examples that share a local function name.

| Crate and enclosing item | Example | Contract enforced by the compiler |
|---|---|---|
| `margot-data::PredictionView` | `leak` | A prediction view exposes predictors only and rejects attempts to access held-out responses. |
| `margot-data::PooledCap::apply` | `twice` | The threshold operation accepts raw contributions and rejects already trimmed ones. |
| `margot-learners::FitRequest` | `replace` | The response slice stays bound to its validated design. |
| `margot-learners::FitRequest::from_training` | `leak` | The constructor accepts training views and rejects attempts to fit on a scoring view. |
