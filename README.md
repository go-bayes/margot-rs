# `margot-rs`

> **Release `v0.10.0` (Alpha):** Pure-Rust (`#![forbid(unsafe_code)]`, zero-FFI, MSRV 1.89) longitudinal modified treatment policy (LMTP) estimation engine and R client (`margotrs`). Responsible author: Joseph A. Bulbulia ([ORCID `0000-0002-5861-2056`](https://orcid.org/0000-0002-5861-2056)) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25380059.svg)](https://doi.org/10.5281/zenodo.25380059) (Concept DOI [`10.5281/zenodo.24764991`](https://doi.org/10.5281/zenodo.24764991)). Input schemas, CLI options, learner presets and R helpers may still evolve before `1.0.0`.

`margot-rs` is a pure-Rust engine for estimating causal effects under *longitudinal modified treatment policies (LMTPs)*, built directly on the methodological foundations and open-source design of Iván Díaz, Nicholas Williams and their collaborators in the [`lmtp`](https://github.com/nt-williams/lmtp) R package. For most studies, start with `lmtp`: it is flexible, well validated and fast enough for typical analyses.

Reach for `margot-rs` when longitudinal or outcome-wide studies exhaust memory or take days to run in R. `margot-rs` implements Díaz and Williams’s *sequentially doubly robust (SDR)* estimator in safe Rust (`#![forbid(unsafe_code)]`, zero FFI) with built-in weighted parametric and tree learners, cross-policy nuisance-law sharing and streaming I/O. In head-to-head `v0.9.1` benchmarks against CRAN `lmtp 1.5.4` (`SuperLearner` with `SL.mean`, `SL.glmnet`, `SL.ranger`, `SL.xgboost`; 5 outer-fold R workers) across seven regimes—discrete ($N = 5\text{k}, 10\text{k}$), wide ($p = 250$), multi-outcome ($M = 10$), continuous shift, discrete-time survival ($\tau = 4$), and nested target-trial clustered—`margotrs 0.9.1` runs **10×–60× faster at matched 5 threads** (**20×–118× faster at 14 threads**) in **23×–52× less peak RAM** with broadly aligned point estimates and equal or wider standard errors across the seven synthetic regimes (reflecting different learner stacks; see the [Technical Appendix](https://go-bayes.github.io/margot-rs/validation.html#multi-regime-comparison-with-r-lmtp-1.5.4-v0.9.1) and [`benchmarks/v0.9.1-vs-lmtp/`](benchmarks/v0.9.1-vs-lmtp/)). In earlier `v0.5.0` scaling and accuracy benchmarks ($N = 40{,}000$, $p = 51$, and 100 nonlinear $N = 2{,}000$ cohorts), `margotrs` completed $N = 40{,}000$ in **36–49 s at ~1.1 GiB** vs **72 min at 42.5 GiB** for R `lmtp` while `five_fam_xbart` lowered continuous-outcome policy RMSE by 28.9% ([`benchmarks/v0.5.0-vs-lmtp/`](benchmarks/v0.5.0-vs-lmtp/)). A companion pure-R package (`margotrs`, `NeedsCompilation: no`) prepares data frames, drives the compiled binary and returns objects ready for `lmtp` and `margot`.

## Why use `margot-rs v0.10.0`

`margot-rs` compiles the numerical solvers, tree learners and causal estimation routines required for longitudinal modified treatment policies into a pure-Rust executable (21 locked `crates.io` dependencies). Applied R researchers and automated scripts at the command line run the same deterministic engine.

- **Outcome-wide speed in bounded RAM:** `run-batch` and `--law-store-dir` share verified exposure, observation, terminal-observation and natural-arm stage-one regressions across outcomes and shift policies in a framed binary store (`laws/v3/`). On 40,000 participants across 40 outcomes, warm shifts average ~11–12 seconds per outcome.
- **Constant-memory large reports and crash recovery:** `report_detail = "eif"` keeps reports compact (~20 MB for 40 outcomes) while retaining each independent unit's influence function for downstream contrasts. Even 4–8 GB `full` reports stream-assemble and export in ~4–7 seconds at ~15–26 MB RAM, and interrupted runs resume across thread counts with bit-identical results.
- **Discrete, continuous, survival, competing-risks, and nested target-trial scope:** 1 to 64 exposure occasions in both paired two-arm and schema-v2 single-arm modes (including one-occasion censoring-only *augmented inverse probability weighting (AIPW)* and retained held-out stage predictions), deterministic continuous-exposure LMTP density-ratio estimation (`exposure_type = "continuous"`), discrete-time survival and competing-risks LMTP curves (`margotrs_lmtp_survival_spec()`, `margotrs_lmtp_survival()`, `run-survival`, cause-specific cumulative incidence, right-endpoint RMTL/RMST, bounded monotone PAVA projection, and per-occasion/nested-fold nuisance reuse across horizons), stacked/nested target-trial clustered SDR (`margotrs_lmtp_nested_spec()`), time-varying covariates, monotone censoring, baseline weights, clustered cross-fitting, exogenous transition kernels and binary risk-ratio incremental propensity score interventions.
- **Built-in pure-Rust learners:** weighted average, standardised ridge, lasso, elastic net, logistic, multinomial, proportional odds, random forest, histogram gradient boosting, *accelerated Bayesian additive regression trees (XBART)*, and opt-in screened zero-order *Highly Adaptive Lasso (HAL)* (`"hal"` and `"six_fam_hal"`), invariant across extreme covariate offsets (`1e16`) and response scales (`1e-8` to `1e8`).
- **Honest support, leverage diagnostics, trimming scopes and degradation gates:** outcome-free `positivity` audits with shared `margotrs_lmtp_spec()`, optional terminal `final_mask` warming and paired contrast-weight leverage diagnostics (`paired_top_1pct_d2_share`, `paired_max_unit_d2_share`, `paired_n_var`, and realised `max_unit_contrast_variance_share` / `contrast_n_var`), `trim_scope` (`"pooled_all"`, `"pooled_positive"`, `"per_occasion_positive"`), fail-fast exposure and nuisance degradation gates, and explicit `interval_status` labels (`nominal`, `approximate_binding_trim`, `unavailable`).
- **Baseline policy heterogeneity with simultaneous sup-$t$ bands and base-R diagnostic plots:** compact participant-score retention (`report_detail = "scores"`, `margotrs_scores()` across paired, single-arm, and discrete-time survival/competing-risks horizon & RMTL/RMST fits), prespecified subgroup (`margotrs_subgroups()`) and spline/hinge/linear CATE curves (`margotrs_curve()`), cluster-disjoint splitting (`margotrs_split_clusters()`), held-out Qini/TOC/BLP/MSPE targeting (`margotrs_targeting()`), held-out policy-value gain decomposition (`margotrs_policy_value()`), within-family simultaneous Gaussian sup-$t$ bands, and six zero-dependency base-R `plot()` methods (`plot(fit)` for LMTP and survival fits plus heterogeneity plots; see [Baseline Policy Heterogeneity](https://go-bayes.github.io/margot-rs/heterogeneity.html)).

**How often do the intervals include the population difference?** In a two-wave simulation with nonlinear confounding, we used version 0.9.0 with `trees_4fam` and five outer folds. With milder loss to follow-up, the untrimmed 95% confidence interval for a continuous outcome included the true difference in only 40 of 100 studies. Even if the software labels an interval `nominal`, a biased estimate can put the population difference outside the interval. See the [results for each outcome](https://go-bayes.github.io/margot-rs/validation.html#coverage-090) and [joint coverage with ten outer folds and `five_fam_xbart`](https://go-bayes.github.io/margot-rs/validation.html#do-both-intervals-include-their-targets-in-the-same-study).

## Install

Install the pure-R `margotrs` package (`NeedsCompilation: no`, requiring R 4.1 or later and `jsonlite` 1.8.0 or later), then download the checksum-verified prebuilt release binary directly from R (no Rust toolchain required):

```r
# Install the pure-R client (no Rust toolchain required), then fetch and SHA-256-verify the prebuilt engine
remotes::install_github("go-bayes/margot-rs", subdir = "r/margotrs")
margotrs::margotrs_install_engine()
margotrs::margotrs_version(include_source_digest = TRUE)
```

Or build `v0.10.0` from source with Rust 1.89 or later:

```sh
git clone --branch v0.10.0 --depth 1 https://github.com/go-bayes/margot-rs.git
cd margot-rs
cargo build --release --locked --bin margot-rs
export MARGOT_RS_BIN="$PWD/target/release/margot-rs"
R CMD INSTALL r/margotrs
```

## Quickstart

### From R (`margotrs`)

For multi-wave and outcome-wide studies, build an outcome-free cohort specification with `margotrs_lmtp_spec()` and learner stacks with `margotrs_lmtp_learners()`, then run `margotrs_lmtp_positivity()`, `margotrs_lmtp_paired()`, or `margotrs_lmtp_policy_mean()`. For example, suppose an exposure takes values `0`, `1`, `2` or `3`, and you want to evaluate a regime that shifts every participant up by one level where possible (`[1, 2, 3, 3]`) against the natural course (`[0, 1, 2, 3]`):

```r
library(margotrs)

spec <- margotrs_lmtp_spec(
  data = cohort_df,
  id = "pid",
  exposures = c("a1", "a2", "a3"),
  exposure_domain = 0:3,
  baseline = c("w1", "w2"),
  time_varying = list("l2", "l3"),
  censoring = c("r2", "r3"),
  weight = "wt",
  weight_mechanism = "known_baseline_rule",
  weight_dependencies = character(0),
  cluster = "cluster_id"
)

learners <- margotrs_lmtp_learners(preset = "trees_4fam")
policies <- list(shift_up = margotrs_lmtp_policy_shift(1L))

fit <- margotrs_lmtp_paired(
  spec = spec,
  outcomes = c("y_cont", "y_bin"),
  outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
  policies = policies,
  final_masks = "r4",
  learners = learners,
  report_detail = "eif",
  seed = 2026L,
  threads = 8L,
  out_dir = tempfile("margot-run-"),
  allow_in_repo = FALSE
)

margotrs_effects(fit)
margotrs_contrast(fit, scale = "difference")
margotrs_diagnostics(fit)
```

Reopen saved runs from disk with `margotrs_read(out_dir)`, stream a single outcome's atomic influence function with `margotrs_eif()`, or convert to `lmtp` / `lmtp_contrast` objects with `margotrs_as_lmtp()` and `margotrs_as_lmtp_contrast()`. For a self-contained synthetic script using `fixtures/`, see the [Quick Start guide](https://go-bayes.github.io/margot-rs/) and [`r/tests/test_client.R`](r/tests/test_client.R).

### From the CLI

The `margot-rs` binary separates pre-run planning (`plan`), outcome-free support audits (`positivity`), estimation (`run`, `run-batch`, and `run-survival`), summary inspection (`inspect`), CSV export (`export`) and store maintenance (`prune-law-store`):

```sh
bin=target/release/margot-rs
work=$(mktemp -d)

"$bin" plan fixtures/invented-tuned.json --out "$work/plan.json"
"$bin" run fixtures/lmtp-two-wave-synthetic.json --threads 2 \
  --checkpoint-dir "$work/checkpoints" --out "$work/report.json"
"$bin" inspect "$work/report.json" --format json
"$bin" export "$work/report.json" --out-dir "$work/tables"
```

## Documentation and guide for coding agents

- **Documentation site (for human readers):** [go-bayes.github.io/margot-rs](https://go-bayes.github.io/margot-rs/) — Quick Start, Applied R Workflow, CLI & Checkpoints, Statistical Contract & Support Audits, Technical Appendix (Validation, Performance & Development), and Reference.
- **Guide for coding agents:** [`skills/margot-rs/SKILL.md`](skills/margot-rs/SKILL.md) and [`llms.txt`](https://go-bayes.github.io/margot-rs/llms.txt) — operational invariants, canonical R and CLI recipes, failure gates and exit codes for automated agents.
- **Design specifications and verification:** [`docs/`](docs/foundations/README.md) holds the mathematical foundations, multi-wave recursion design, `lmtp` validation plan and [dependency audit](docs/implementation/dependency-audit.md). See [`CHANGELOG.md`](CHANGELOG.md) for release notes.

## Acknowledgements

`margot-rs` stands directly on the methodological foundations and open-source software created by Iván Díaz, Nicholas Williams and their collaborators in the [`lmtp`](https://github.com/nt-williams/lmtp) R package, together with the `lmtp` ecosystem and its dependencies such as [`SuperLearner`](https://github.com/ecpolley/SuperLearner). On the Rust and R tooling side, `margot-rs` depends on the Rust standard library and the maintainers of `serde`, `serde_json`, `sha2` from RustCrypto, `jsonlite` and every locked dependency recorded in the [dependency audit](docs/implementation/dependency-audit.md). We are grateful to all of those authors and contributors; every mistake, omission and limitation in `margot-rs` is ours alone.

## Citation and licence

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). `margot-rs` is distributed under the [MIT License](LICENSE).
