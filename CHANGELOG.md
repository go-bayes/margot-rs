# Changelog

All notable changes to `margot-rs` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and `margot-rs` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version remains below `1.0.0`, input schemas, CLI options, learner presets and R helpers may change between releases.

## [Unreleased]

### Changed (behaviour-changing defaults, wire formats & checkpoint invalidation)
- **Standardised light-penalty GLM defaults (Rust and R):** `Controls::default()` now defaults to `penalty = 1e-4, standardize = true` in Rust, matching `margot_rs_library(..., glm_penalty = 1e-4, glm_standardize = TRUE)` in R (replacing the prior unstandardised `0.1` default that induced finite-sample regularisation bias on normalised losses). Solvers (`ridge`, `logistic`, `multinomial`, `proportional_odds`, `elastic_net`) use anchored `(anchor, delta_mean)` centring with max-abs prescaling and predict directly in centred/scaled coordinates, preserving full precision under extreme mean offsets (`1e16 + x`) and extreme scales (`1e-200 * x`..`1e200 * x`). `margot_rs_library()` now rejects `glm_penalty <= 0` and includes a `1e-2` standardised safeguard candidate on exposure and observation presets when `glm_penalty < 1e-2`.
- **Law store v3 framed binary format (`laws/v3/`):** Replaced ASCII-JSON law files with SHA-256-verified framed binary files (`MGLW`, schema 3) stored under `laws/v3/`, read with bounded streaming verification before payload allocation, and extended cross-shift reuse to natural-arm stage-one regressions (`recovered_natural_stage_one_laws`). Added `margot-rs prune-law-store DIR [--dry-run]` to clean legacy pre-v3 files. Do not straddle a single production batch across the upgrade.
- **Compact/EIF report interning and batch-level shared-learning deduplication:** Compact and EIF reports now intern repeated candidate libraries (`learning_libraries` / `library_id`), and multi-outcome Compact/EIF batch reports hoist unanimous shared-law learning records once into `shared_learning` / `shared_learning_libraries` (`report_format_version = 2`), with transparent hydration in `margot-rs inspect` and `margot-rs export`. `Full` reports are unchanged.
- **Tree arena & forest kernel updates:** Added root-to-leaf direct `mtry`-only forest splitting with occupied-bin range scanning, branchless stable partitioning, dual row-major/column-major L1d-aware histogram accumulation, bit-identical tree-major blocked prediction, and accurate dual-layout `binned_bytes` reporting. Floating-point summation order in tree splitting differs from `v0.2.2-alpha.1` on near-tied splits; law keys bind the build stamp so stale fits are never reused.
- **Tagged policy normalisation in `.margot_rs_prepare()`:** Schema-v2 R input builders now tag deterministic shift maps consistently so positivity and unseen-destination support checks match across plain vector and tagged policy inputs.

### Added & Hardened
- **Bounded streaming `(outcome, outer_fold)` batch scheduler & lock-free `ThreadBudget`:** Eliminated straggler tails via work-stealing across outcomes and outer folds, dynamic tail-bursting with per-helper token release, decoupled uncommitted report buffering in Compact/EIF mode, immediate per-outcome checkpoint persistence in deterministic commit order, cooperative fit cancellation on fatal aborts, dedicated `EngineError::Panic` classification (fatal `SharedLaw` for shared-law panics; isolated `stage = "panic"` under `--continue-on-outcome-error` for endpoint-local panics), and a multi-threaded fault-injection test suite.
- **Rust-side preflight failure merging (`--preflight-failures-json`):** `margot-rs run-batch` now merges R endpoint preflight failures atomically in Rust, removing post-hoc JSON patching from `r/margotrs`.
- **Role-based degradation auditing & diagnostics:** Classified exposure vs nuisance laws by task role, surfaced `degraded_nuisance_laws`, `nuisance_audit_performed`, `min_exposure_prob`, `min_observation_prob`, `requested_nesting_depth` and `chain_bound` across Rust reports and R diagnostics, added `fail_on_degraded_nuisance_law` (Rust and R) plus fail-closed nuisance-degradation checks in EIF adapters, classed `margot_rs_rr_unavailable` conditions, and structured `unavailable_contrasts` attributes on `margot_rs_as_margot_lmtp()`.

## [0.2.2-alpha.1] - 2026-12-04

### Added
- **Lightweight EIF report mode (`--report-detail eif`):** Emits unit-level centred influence functions (`unit_d`) on `natural` and `shift` arms when causal intervals are eligible (and also emits `unit_d` in schema-v1 and schema-v2 `full` reports), omitting bulky nuisance audit arrays while remaining self-contained for downstream contrasts and `ife` / `lmtp` interoperability. Rejected on outcome-free `positivity` audits and schema v1; `LawStore` normalises `eif` and `compact` nuisance records identically.
- **Cross-policy shared law store (`--law-store-dir`):** Allows sequential schema-v2 runs and outcome-wide batches across multiple shift policies to share verified exposure, observation, terminal observation and terminal outcome fits, while checking the in-memory `SharedLawCache` before disk reads, counting verified disk recoveries at the store boundary, and rejecting nested checkpoint/law-store paths.
- **Typed batch failure isolation (`--continue-on-outcome-error`):** Isolates per-outcome validation, budget and fitting failures into `failed_outcomes` with `status = "partial"` and CLI exit code `3`, while keeping shared-law, degraded-exposure, digest-mismatch and checkpoint errors strictly fatal. Preserves the four-CSV export contract and skips checkpointing failed outcomes so resumed runs retry only failed endpoints.
- **High-level R LMTP workflow, adapters and diagnostics:** Added `margot_rs_lmtp()`, `margot_rs_as_lmtp()` (constructing `lmtp`/`ife` objects from `unit_d` that reproduce `margot-rs` centred finite-cluster standard errors and contrasts exactly; native `lmtp` fits use an uncentred weighted-score convention that can differ under unequal weights or cluster sizes), `margot_rs_as_margot_lmtp()`, base-R `margot_rs_contrast()`, `margot_rs_effects()` and `margot_rs_diagnostics()`.

## [0.2.1-alpha.1] - 2026-12-04

### Changed (behaviour-changing defaults & checkpoint invalidation)
- **Workspace and R package versions synchronised:** Updated workspace `Cargo.toml` to `0.2.1-alpha.1` (previously stamped `0.1.0` in `engine_version`), `r/margotrs/DESCRIPTION` to `0.2.1.9000`, `CITATION.cff` and `README.md`. Bumped `LAW_STORE_SCHEMA` to `2`. Existing checkpoints and law stores from `v0.2.0-alpha.1` are invalidated by the version and source digest change; do not straddle production batches across the upgrade.
- **Multi-wave nesting depth default and labels:** Omitted `nesting_depth_limit` in schema v2 now resolves to `(waves - 1).min(1)` (previously `(waves - 1).min(2)`) as a computational default, recording the resolved integer in `report.config.nesting_depth_limit`. Replaced the ambiguous `capped_in_sample` label with `full` (`depth == waves - 1`), `partial` (`0 < depth < waves - 1`) and `none` (`depth == 0`, in-sample training targets), while keeping legacy `capped_in_sample` readable during deserialisation.
- **Identity-wave exposure skipping in both schemas:** Removed the `!tagged` exclusion in schema v1 and schema v2 so per-wave `skip_identity_exposure_laws` skips fitting `g_t` (while retaining `q_t`) whenever both resolved wave kernels are identity, including tagged by-occasion maps, transition matrices and risk-ratio IPSI policies. Defaulted `skip_identity_exposure_laws = TRUE` in the R client builders when omitted.
- **Response-aware XBART prior scale in `margot_rs_library("five_fam_xbart", ...)`:** Default `xbart_leaf_prior_scale` is now `0.50` for `"continuous"` (standardised response scale, including `stage_one` pseudo-outcomes) and `2.0` for `"binary"` (logit scale), replacing the previous `0.25` shared default. Exposed `xbart_leaf_prior_scale` and `xbart_prior_beta` in `margot_rs_library()`.

### Added
- **Degraded exposure-law diagnostics:** Both schema-v1 and schema-v2 reports (full and compact), `margot-rs inspect`, and `print.margot_rs_result()` now surface `degraded_exposure_laws` whenever candidate failures (such as `MissingClasses`) eliminate every non-`mean` candidate on an unskipped exposure law, distinguishing failure-driven fallback from legitimate simplex selection of `mean`. Added opt-in `fail_on_degraded_exposure_law` to `PipelineConfig` and the R client.
- **Unweighted convenience and prepare-time weight guards in R:** `margot_rs_prepare_input()`, `margot_rs_prepare_multi_wave_input()` and `margot_rs_prepare_multi_wave_batch_input()` now accept `weight = NULL` (generating unit weights, `weight_mechanism = "known_baseline_rule"` and empty `weight_dependencies`), and `margot_rs_prepare_positivity_input()` accepts `weight = NULL` (generating unit weights and empty `weight_dependencies`; positivity configs do not take `weight_mechanism`). Supplied weight columns under `inference = "interval_required"` now fail fast at prepare time when `weight_mechanism` is omitted, `"unknown"`, or `"estimated"`. `print.margot_rs_batch_result()` now reports per-endpoint SEs, 95% CIs, or interval-unavailability reasons.

## [0.2.0-alpha.1] - 2026-12-03

### Changed
- Sort rows by participant ID before fitting, predicting and computing digests for cohorts, folds and batch checkpoints in both run schemas. Reordering untimed inputs now produces identical reports.
- Accept explicit `trim` in `(0, 1]` for pooled type-7 quantiles of the joint step factors. A value of `1.0` uses the raw factors. The R input builders default to `0.999`. Rust requires an explicit value or a matching legacy `profile` alias. Canonical requests and configs now serialise `trim` in place of `profile`, changing digests on legacy inputs, and zero-based type-7 rank arithmetic may differ by at most one ULP from earlier thresholds.
- Renamed the unified Rust CLI executable from `margot` to `margot-rs` (`cargo build --release --locked --bin margot-rs`) so it does not share a name with the `margot` R package.

### Added
- Add atomic storage for predictions in schema v2 so `run`, `run-batch` and `positivity` can reuse verified fits. Batches also recover completed outcomes. The `run` command reuses compatible terminal predictions across policies and trim values. Timed reports count the laws recovered from disk.
- Accept tagged deterministic maps, transition matrices and the risk-ratio intervention of Díaz and Williams in both estimation schemas. Average fitted outcome predictions over discrete destinations and report observed and implied exposure prevalence.
- Add the outcome-free `margot-rs positivity` command and pure-R client for 1 to 64 occasions. Audit several policies on shared held-out laws, compare digests of exposure predictions with schema-v2 estimates, and inspect or export summaries of support.
- Report approximate 95% plug-in Wald intervals for eligible trimmed runs. The intervals and the standard error for the untrimmed correction shift hold fitted nuisance functions and empirical cap thresholds fixed. Regularisation bias remains unquantified.
- Report retained factor mass by arm and occasion, maximum cumulative factors by arm, the top 1% of independent units' share of contrast variance, and the zero-refit shift in the untrimmed correction with its own standard error. The JSON reports and CSV exports include all four summaries.
- Design roadmap for `v0.2` covering configurable trimming with labelled confidence intervals, outcome-free positivity validation, unified exogenous transition kernels (including risk-ratio keep-or-set incremental policies) and schema-v2 checkpoint persistence for shared laws (`docs/design/v0-2-trimming-positivity-kernels.md`).
- Acknowledgements section in `README.md` crediting the `lmtp` and `SuperLearner` authors and locked Rust/R dependencies.

## [0.1.0-alpha.1] - 2026-12-03

### Added
- Initial public alpha release of `margot-rs` under the MIT License (`CITATION.cff`, `LICENSE`).
- Pure-Rust workspace (`#![forbid(unsafe_code)]`, Rust edition 2021, zero FFI, 21 locked `crates.io` dependencies) implementing sequentially doubly robust (SDR) longitudinal modified treatment policy (LMTP) estimation across 2 to 64 exposure occasions.
- Built-in weighted parametric and tree learners (`mean`, `ridge`, `lasso`, `elastic_net`, `logistic`, `multinomial`, `proportional_odds`, `forest`, `hist_gbm`, `xbart`) with cross-fitted `simplex` and `normalised_nnls` ensembles.
- Outcome-wide batch estimation (`run-batch`) sharing cross-fitted exposure and pre-outcome observation laws across outcomes, with checkpoint recovery and deterministic multithreading (`--threads N`).
- Pure-R companion package `r/margotrs` (`NeedsCompilation: no`) providing input builders, validated learner presets, execution wrappers and CSV table importers.

[Unreleased]: https://github.com/go-bayes/margot-rs/compare/v0.1.0-alpha.1...HEAD
[0.1.0-alpha.1]: https://github.com/go-bayes/margot-rs/releases/tag/v0.1.0-alpha.1
