# Changelog

All notable changes to `margot-rs` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and `margot-rs` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version remains below `1.0.0`, input schemas, CLI options, learner presets and R helpers may change between releases.

## [Unreleased]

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
