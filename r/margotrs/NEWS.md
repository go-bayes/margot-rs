# margotrs 0.10.0.9000 (v1.0.0 API Freeze Preparation)

* **Breaking pre-`v1.0.0` API unifications:**
  * **Default outcome learner preset:** `margotrs_lmtp_learners()` now defaults to `preset = "five_fam_xbart"` (matching empirical validation guidance).
  * **Consistent workflow argument order:** `trim_scope` now immediately follows `trim` across all four workflow entry points (`margotrs_lmtp_positivity()`, `margotrs_lmtp_paired()`, `margotrs_lmtp_policy_mean()`, and `margotrs_lmtp_survival()`), and `final_mask` immediately follows `policies` in `margotrs_lmtp_positivity()`.
  * **Unified survival output and EIF contracts:** Survival `estimates` and `restricted_time` tables now use `std_error`, `se_scale` (`"identity"` or `"log"`), `conf_level`, `ci_low`, `ci_high`, `interval_status`, and `unavailable_reasons` (replacing `se` and `log_se`). `margotrs_eif()` on `"margotrs_lmtp_survival_fit"` now streams via `margot-rs inspect --format json --include-eif` and returns a `"margotrs_eif"` S3 object (extracting the unprojected cumulative-incidence influence function) compatible with `margotrs_as_lmtp()`.
  * **Fail-closed survival and partial-fit guards:** Survival S3 accessors (`margotrs_effects()`, `margotrs_contrast()`, `margotrs_diagnostics()`, `margotrs_eif()`) now reject unexpected `...` arguments (such as `ref`, `conf_level`, or `estimand`) instead of silently ignoring them. `margotrs_eif()` and `margotrs_as_lmtp()` now require `allow_partial = TRUE` on partial batch fits.
  * **Engine version floor & manifest unification:** Minimum compatible engine version is now `margot-rs >= 0.10.0` (verified by `margotrs_version()$compatible`). All four workflows now stamp `contract_version = "1.0.0"` in `manifest.json` with consistent `inner_folds`, `cohort_digest`, `fold_digest`, `cohort_design_digest`, and `learner_presets` metadata, and survival accepts `seed` across `[0, 2^53 - 1]`.
* **Heterogeneity inference hardening, calibration, and monochrome Tufte plotting:**
  * **Integrity & orientation guards:** `margotrs_lmtp_survival()` now writes canonical data-independent `policy_definition` / `reference_definition` strings to `manifest.json`, and held-out verification validates exact `survival_meta` compatibility (`estimand`, `horizon`, `has_competing`, `horizons`, `interval_widths`). Zero-SE pointwise Wald intervals are now marked `"unavailable"` (`"zero_standard_error"`, `NA` CI and p-value) across all heterogeneity tables, with separate `toc_interval_status` and `qini_interval_status` columns on fixed-cutpoint targeting tiers. Print and plot headers label evaluations `"held-out"` only when `disjointness == "verified_ids_clusters"`.
  * **New heterogeneity ergonomics:** Added `direction = c("higher", "lower")` for harm/mortality/CIF outcomes in `margotrs_policy_value()` and `margotrs_targeting()`, `omnibus_test` (direct cluster-influence Wald $\chi^2_{K-1}$ test) in `margotrs_subgroups()`, `between_leaf_contrast` in `margotrs_policy_value()`, `top_leverage_units` across all four heterogeneity objects, and `na_action = c("fail", "omit")` in `margotrs_curve()` and `margotrs_targeting()`.
  * **Minimal monochrome Tufte plots:** Unified all six base-R `plot()` methods (`heterogeneity_plots.R` and `fit_plots.R`) into a single zero-gridline, opaque-grey monochrome grammar with consistent status markers (solid dot = nominal, hollow white-filled dot = approximate, `×` = unavailable, hollow triangle = extrapolated) and outline-only simultaneous sup-$t$ bands on curves.
* **CRAN & r-universe packaging readiness:** Added runnable `@examples` across all 41 manual topics (offline constructors run directly; engine workflows guard on `margotrs_version()$compatible`), added `.Rbuildignore` and `cran-comments.md`, added the Díaz et al. (2023) DOI to `DESCRIPTION`, removed the unused symlink under `tests/fixtures/`, and normalised file permissions.

# margotrs 0.10.0

* **35 exports + 6 base-R S3 `plot()` methods (zero new external dependencies):**
  * **Survival baseline policy heterogeneity (PR #33):** `margotrs_lmtp_survival()` now supports `report_detail = "scores"`, and `margotrs_scores()` now extracts participant-level survival scores for horizon risks (`cumulative_incidence`, `survival`, `event_free`) and restricted mean time summaries (`rmtl`, `rmst`) across paired, single-arm, and cross-fit (`ref =`) survival fits, feeding directly into `margotrs_subgroups()`, `margotrs_curve()`, `margotrs_policy_value()`, and `margotrs_targeting()`.
  * **Base-R S3 `plot()` methods for primary fits (PR #34):** Added `plot.margotrs_fit()` (forest plots for differences, ratios, and policy means) and `plot.margotrs_lmtp_survival_fit()` (horizon step curves with PAVA `projected = TRUE` overlays, `difference`, `rmtl`, and `rmst` views, competing-risks guards, and dashed `approximate_binding_trim` interval borders).
  * **Zero-toolchain binary installer (PR #35):** Added `margotrs_install_engine()` to download prebuilt GitHub Release binaries directly from R, verify archive checksums against `SHA256SUMS.txt`, smoke-test `margot-rs --version`, and install into `tools::R_user_dir("margotrs", "cache")/bin` (automatically discovered by subsequent R sessions).
* **Faster screened HAL engine (`margot-rs 0.10.0`, PR #36):** Compacted HAL basis/solver arrays onto positive-weight rows, added branchless 4-bit nibble LUTs, extended exact `O(1)` nested indicator overlaps, added an L1-resident Gaussian sub-Gram, and replaced binary logistic HAL's row-space inner sweeps with an exact Hessian-weighted Gram-space proximal-Newton + chord-Newton solver. Delivers **3.98×–6.34×** standalone binary HAL speedups (raising penalty-path convergence from `8/16` to `16/16`) and **1.50×–6.03×** end-to-end `six_fam_hal` paired LMTP speedups.
* Compatible with `margot-rs >= 0.9.0` (survival `report_detail = "scores"` requires `margot-rs >= 0.10.0`).

# margotrs 0.9.1

* Paired with `margot-rs 0.9.1`, delivering 1.13×–1.39× bit-identical wall-time speedups across tree, XBART, proportional-odds exposure solver, wide (`p = 250–500`), continuous, and multi-outcome workloads via reused scratch buffers, sparse tiny-node categorical splitting, fixed-`k` Gini scans, 1024-row tiled bounds-free histogram accumulation, fair per-worker thread shares with cooperative idle-core lending, and longest-processing-time-first dispatch.
* Fixed thread-budget oversubscription in `margotrs_lmtp_survival()` (`run-survival`) while reducing survival CPU-seconds by ~10%.
* Refreshed runnable web tutorials, clarifying figures, and multi-regime `v0.9.1` vs CRAN `lmtp 1.5.4` benchmarks.
* Compatible with `margot-rs >= 0.9.0` (no wire-format or API breaking changes).

# margotrs 0.9.0

* The engine now stops when no observed outcome supports an assigned exposure path. For discrete exposures it also checks that training folds contain responses at the required exposure levels. A passing check cannot establish support for every history.
* Survival models now construct training responses within each split. Early events and competing events complete individual paths. If every remaining participant following the policy drops out, the engine stops. Estimates and intervals can change. Refit affected models in a new output directory before comparing results.
* The R client reports separate variance contributions for targeting statistics. Supply the original specification to `margotrs_eif()` to recover baseline weights in participant or cluster order.
* Use `margot-rs --source-digest` or `margotrs_version(include_source_digest = TRUE)` to identify the engine source. The 0.9.0 client requires engine version 0.9.0 or later.

# margotrs 0.8.0

* **34 exports (6 new baseline policy heterogeneity functions + 4 base-R diagnostic `plot()` S3 methods, zero new external package dependencies):**
  * **Participant-level score retention (`report_detail = "scores"` and `margotrs_scores()`):** Retains compact unweighted participant augmented outcomes and outer-fold membership in paired and single-arm LMTP reports (explicitly rejected on discrete-time survival fits), with engine reconciliation against marginal estimates and cluster-robust SEs.
  * **Prespecified CATE subgroups and continuous curves (`margotrs_subgroups()`, `margotrs_curve()`):** Weighted cluster-sandwich subgroup effects/contrasts and low-dimensional baseline curve projections (`"linear"`, `"hinge"`, natural cubic spline `"ns"`, or custom basis) with joint Wald constancy tests, extrapolation flags, single-unit variance leverage diagnostics, and within-family simultaneous Gaussian sup-$t$ confidence bands (bounded above by the exact Šidák critical value via a private-state MRG32k3a generator that preserves caller RNG state and normal cache).
  * **Cluster-disjoint splitting & held-out evaluation (`margotrs_split_clusters()`, `margotrs_policy_value()`, `margotrs_targeting()`):** Deterministic cluster-level development/evaluation splitting with disjointness verification; held-out fixed binary policy-value evaluation with exact algebraic `heterogeneity_component` + `threshold_gap_component` gain decomposition; and held-out targeting evaluation (tie-safe Qini targeting area, TOC and Qini curves with simultaneous sup-$t$ bands for fixed/development cutpoints, BLP calibration slope, and held-out MSPE reduction).
  * **Lean base-R diagnostic plots:** Added `plot.margotrs_curve()`, `plot.margotrs_subgroups()`, `plot.margotrs_targeting()`, and `plot.margotrs_policy_value()` using only base R `graphics` and `grDevices`.
* Requires `margot-rs >= 0.8.0`.

# margotrs 0.7.0

* **28 exports (2 new survival functions + full S3 method support, zero breaking changes to the `v0.6.0` contract):**
  * **Discrete-time survival and competing-risks LMTP estimation:** Added `margotrs_lmtp_survival_spec()` (validating absorbing `0/1` event columns `events`, optional mutually exclusive `competing` event columns, discrete or continuous `exposures` for `T_A = 0..tau`, `censoring` masks `R_2..R_{tau+1}`, baseline weights, and clustering) and `margotrs_lmtp_survival()` (paired or single-arm curves over `1..64` intervals with per-occasion and nested-fold nuisance law reuse, optional bounded monotone PAVA projection, right-endpoint RMTL and single-event RMST, and survival-default `trim_scope = "per_occasion_positive"`).
  * **Unified S3 accessors and reloadability for survival fits:** Added `margotrs_effects()`, `margotrs_contrast()` (supporting `"difference"`, `"risk_ratio"`, `"survival_ratio"`, and `"event_free_ratio"`), `margotrs_diagnostics()`, lazy fingerprint-verified `margotrs_eif()`, `print()`, and `margotrs_read()` support (including both directory `manifest.json` and standalone `report.json` inputs) for `"margotrs_lmtp_survival_fit"` objects.
  * **Deferred survival EIF loading:** Survival fit objects store lean summary tables and diagnostics in memory while reading per-unit influence functions lazily from `report.json` with `manifest.json` run-ID, file-size, MD5, cohort-digest, and fold-digest verification.
* Requires `margot-rs >= 0.7.0`.

# margotrs 0.6.0

* **26 exports (5 new constructors, zero breaking changes to the `v0.5.0` contract):**
  * **Continuous-exposure LMTPs:** `exposure_type = "continuous"` in `margotrs_lmtp_spec()`, `density_ratio_preset` / `density_ratio` in `margotrs_lmtp_learners()`, `"density_ratio_linear"` / `"density_ratio_nonlinear"` in `margotrs_library()`, and four continuous policy constructors: `margotrs_lmtp_policy_shift_continuous()` (guarded `boundary = "keep"` default with singular-mass checks), `margotrs_lmtp_policy_threshold()`, `margotrs_lmtp_policy_fn()`, and `margotrs_lmtp_policy_natural()`.
  * **Stacked / nested target-trial clustered SDR:** `margotrs_lmtp_nested_spec()` for person-trial panels with person-level clustered cross-fitting and EIF inference, automatic trial-origin baseline encoding, and `"supplied"` / `"equal_per_trial"` weighting.
  * **`T = 1` paired estimation, `final_mask` positivity warming, and paired leverage diagnostics:** `margotrs_lmtp_paired()` now supports `T = 1..64`; `margotrs_lmtp_positivity()` accepts an outcome-free terminal `final_mask` (`R_{T+1}`) to fit/cache `q_T` in `law_store_dir` and report pre-outcome paired contrast-weight leverage (`paired_d2_sum`, `paired_sqrt_d2_sum`, `paired_top_1pct_d2_share`, `paired_max_unit_d2_share`, `paired_n_var`, and `capped_paired_*`); paired fits expose `max_unit_contrast_variance_share` and `contrast_n_var` alongside `top_1pct_contrast_variance_share`.
  * **Positive-weight and per-occasion trimming:** `trim_scope` (`"pooled_all"`, `"pooled_positive"`, `"per_occasion_positive"`) on `margotrs_lmtp_positivity()`, `margotrs_lmtp_paired()`, and `margotrs_lmtp_policy_mean()`.
  * **Opt-in pure-Rust screened HAL presets:** `"hal"` (`mean + GLM + screened zero-order HAL`) and `"six_fam_hal"` (`five_fam_xbart + screened HAL`) in `margotrs_library()` and `margotrs_lmtp_learners()` (`five_fam_xbart` / `trees_4fam` remain the recommended fast defaults).
* Requires `margot-rs >= 0.6.0`.

# margotrs 0.5.0

* **Breaking clean-slate `margotrs_*` API (21 exports, 100% documented via `roxygen2`):**
  * **Outcome-free setup:** `margotrs_lmtp_spec()` (zero-copy `data` reference, single `censoring = R2..RT` convention, `exposures = NULL` for `T = 1` censoring-only estimation, explicit `weight_dependencies`) and `margotrs_lmtp_learners()` (separate `continuous_outcome` and `binary_outcome` slots) plus `margotrs_library()`.
  * **Policies with wave-subset scheduling:** `margotrs_lmtp_policy_shift()`, `margotrs_lmtp_policy_static()`, `margotrs_lmtp_policy_map()`, `margotrs_lmtp_policy_kernel()`, and `margotrs_lmtp_policy_risk_ratio_ipsi()`.
  * **Dedicated LMTP workflows:** `margotrs_lmtp_positivity()`, `margotrs_lmtp_paired()`, and `margotrs_lmtp_policy_mean()`, supporting optional `outcome_data = NULL` matched by unique ID, defaulting `fail_on_degraded_exposure_law = TRUE`, `fail_on_degraded_nuisance_law = TRUE`, `continue_on_outcome_error = TRUE`, `record_timings = FALSE`, and `retain_input_json = FALSE`, and writing atomic `manifest.json` for lossless reloadability.
  * **Flat S3 result accessors & adapters:** `margotrs_read()`, `margotrs_effects()`, tidy 23-column `margotrs_contrast()` (reusing engine contrasts without loading EIFs and never crashing on unavailable ratios), `margotrs_diagnostics()`, lazy atomic `margotrs_eif()`, `margotrs_stage_predictions()`, `margotrs_as_lmtp()`, `margotrs_as_lmtp_contrast()`, `margotrs_version()`, and `margotrs_prune_law_store()`. Removed `v0.4.1` `margot_rs_*` wire helpers and moved `margot_rs_as_margot_lmtp()` downstream.
* **Pure-R RAM & speed guardrails:** Column-by-column chunked streaming JSON writer, single shared-cohort serialisation spliced across policies, omitted default `original_missingness` / `observation_reason` on the wire, lean `< 5 MB` disk-backed result objects populated from `inspect --format json`, lazy per-outcome atomic `numeric` EIF loading, scalar `fit_signature`, and opt-in `47,224 x 512` transport budget test (`MARGOTRS_BENCHMARK=1`).

# margotrs 0.4.1

* Updated `margot_rs_library()` iterative GLM controls (`logistic` and `proportional_odds`, including binary-outcome presets) to `tolerance = 1e-6` and `max_iterations = 400L`, leaving closed-form continuous `ridge` unchanged (`penalty = 1e-4`, `tolerance = 1e-12`, `max_iterations = 150L`).
* Updated exposure and observation presets to default to a three-tier standardised penalty ladder `c(0.01, 0.1, 1.0)` (resolving `glm_penalty = NULL` to `1e-2` and appending any strictly stronger tiers from `c(0.1, 1.0)` above an explicit `glm_penalty`), preventing high-dimensional L-BFGS convergence stalls.
* Paired with `margot-rs 0.4.1`, which adds active-class fitting for sparse categorical exposure folds (`>= 2` active classes), `Failure::LineSearchStalled`, and `2..=16` `inner_folds` planner validation while preserving fail-closed zero-mass checks for policy-demanded destinations.

# margotrs 0.4.0

* Added schema-v2 single-arm estimation (`policy = ...` on `margot_rs_prepare_multi_wave_input()` and `margot_rs_prepare_multi_wave_batch_input()`), one-occasion (`T = 1`) censoring-only reconstruction, retained held-out `stage_predictions` (`margot_rs_read_stage_predictions()`), and two-object single-arm `margot_rs_contrast()` / `margot_rs_as_lmtp()`.
* Added ORCID metadata and documentation site links.
