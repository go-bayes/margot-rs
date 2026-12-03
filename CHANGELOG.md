# Changelog

All notable changes to `margot-rs` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and `margot-rs` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version remains below `1.0.0`, input schemas, CLI options, learner presets and R helpers may change between releases.

## [Unreleased]

### Changed
- Renamed the unified Rust CLI executable from `margot` to `margot-rs` (`cargo build --release --locked --bin margot-rs`) so it does not share a name with the `margot` R package.

### Added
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
