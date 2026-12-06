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
