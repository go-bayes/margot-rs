# `margot-rs`

> **Release `v0.11.0` (Alpha):** Pure-Rust (`#![forbid(unsafe_code)]`, zero-FFI, MSRV 1.89) longitudinal modified treatment policy (LMTP) estimation engine and R client (`margotrs`). Contact author: Joseph A. Bulbulia ([ORCID `0000-0002-5861-2056`](https://orcid.org/0000-0002-5861-2056)) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24764991.svg)](https://doi.org/10.5281/zenodo.24764991) (Concept DOI [`10.5281/zenodo.24764991`](https://doi.org/10.5281/zenodo.24764991)). Input schemas, CLI options, learner presets and R helpers may still evolve before `1.0.0`.

`margot-rs` is a pure-Rust companion engine for estimating causal effects under *longitudinal modified treatment policies (LMTPs)*, built directly on the methodological foundations of Iván Díaz, Nicholas Williams, Katherine Hoffman, and Edward Schenck and the open-source [`lmtp`](https://github.com/nt-williams/lmtp) R package by Nicholas Williams and Iván Díaz. **For most studies, start with CRAN `lmtp`**—it is the reference R implementation, supports both TMLE and SDR, accepts any `SuperLearner` library (including custom wrappers) and general custom shift functions, and is well validated for typical cohort sizes.

| Choose CRAN `lmtp` (default) | Choose `margot-rs` as a companion |
|---|---|
| Standard single-outcome or modest multi-outcome studies that fit comfortably in R memory | Outcome-wide batches (dozens of outcomes × multiple policies) sharing nuisance laws across runs (`laws/v3/`) |
| TMLE or SDR with any `SuperLearner` library (including custom wrappers) or general custom R shift functions | Large or wide cohorts ($N \times p$) where per-worker R copies exceed workstation RAM (for example, 120 10-fold fits at $N = 40{,}024$ in ~34 min and ~2.5 GB peak RAM) |
| Direct use of the mature CRAN ecosystem in R | Multi-horizon discrete-time survival / competing-risks curves sharing exposure and censoring models across horizons, baseline policy heterogeneity scores, or zero-FFI deterministic CLI execution |

A companion pure-R package (`margotrs`, `NeedsCompilation: no`) prepares cohorts, drives the compiled binary (`#![forbid(unsafe_code)]`, zero FFI), and converts results directly to `lmtp` / `ife` objects via `margotrs_as_lmtp()` (matching `lmtp::lmtp_contrast()` standard errors within $2 \times 10^{-17}$ in `v0.3.0` parity checks; see the [Technical Appendix](https://go-bayes.github.io/margot-rs/validation.html)).

## Why use `margot-rs v0.11.0`

`margot-rs` compiles the numerical solvers, tree learners and causal estimation routines required for longitudinal modified treatment policies into a pure-Rust executable (21 locked `crates.io` dependencies). Applied R researchers and automated scripts at the command line run the same deterministic engine.

- **Outcome-wide batching in bounded memory:** `run-batch` and `--law-store-dir` share verified exposure, observation, terminal-observation and natural-arm stage-one regressions across outcomes and shift policies in a framed binary store (`laws/v3/`). On 40,000 participants across 40 outcomes, warm shifts average ~11–12 seconds per outcome at ~2.5 GB peak RAM.
- **Constant-memory large reports and crash recovery:** `report_detail = "eif"` keeps reports compact (~20 MB for 40 outcomes) while retaining each independent unit's influence function for downstream contrasts. Even 4–8 GB `full` reports stream-assemble and export in ~4–7 seconds at ~15–26 MB RAM, and interrupted runs resume across thread counts with bit-identical results.
- **Discrete, continuous, survival, competing-risks, and nested target-trial scope:** 1 to 64 exposure occasions in both paired two-arm and schema-v2 single-arm modes (including one-occasion censoring-only *augmented inverse probability weighting (AIPW)* and retained held-out stage predictions), deterministic continuous-exposure LMTP density-ratio estimation (`exposure_type = "continuous"`), discrete-time survival and competing-risks LMTP curves (`margotrs_lmtp_survival_spec()`, `margotrs_lmtp_survival()`, `run-survival`, cause-specific cumulative incidence, right-endpoint RMTL/RMST, bounded monotone PAVA projection, and per-occasion/nested-fold nuisance reuse across horizons), stacked/nested target-trial clustered SDR (`margotrs_lmtp_nested_spec()`), time-varying covariates, monotone censoring, baseline weights, clustered cross-fitting, exogenous transition kernels and binary risk-ratio incremental propensity score interventions.
- **Built-in pure-Rust learners:** weighted average, standardised ridge, lasso, elastic net, logistic, multinomial, proportional odds, random forest, histogram gradient boosting, *accelerated Bayesian additive regression trees (XBART)*, and opt-in screened zero-order *Highly Adaptive Lasso (HAL)* (`"hal"` and `"six_fam_hal"`), invariant across extreme covariate offsets (`1e16`) and response scales (`1e-8` to `1e8`).
- **Honest support, leverage diagnostics, trimming scopes and degradation gates:** outcome-free `positivity` audits with shared `margotrs_lmtp_spec()`, optional terminal `final_mask` warming and paired contrast-weight leverage diagnostics (`paired_top_1pct_d2_share`, `paired_max_unit_d2_share`, `paired_n_var`, and realised `max_unit_contrast_variance_share` / `contrast_n_var`), `trim_scope` (`"pooled_all"`, `"pooled_positive"`, `"per_occasion_positive"`), fail-fast exposure and nuisance degradation gates, and explicit `interval_status` labels (`nominal`, `approximate_binding_trim`, `unavailable`).
- **Baseline policy heterogeneity with simultaneous sup-$t$ bands and base-R diagnostic plots:** compact participant-score retention (`report_detail = "scores"`, `margotrs_scores()` across paired, single-arm, and discrete-time survival/competing-risks horizon & RMTL/RMST fits), prespecified subgroup (`margotrs_subgroups()`) and spline/hinge/linear CATE curves (`margotrs_curve()`), cluster-disjoint splitting (`margotrs_split_clusters()`), held-out Qini/TOC/BLP/MSPE targeting (`margotrs_targeting()`), held-out policy-value gain decomposition (`margotrs_policy_value()`), within-family simultaneous Gaussian sup-$t$ bands, and eight zero-dependency base-R `plot()` methods (`plot(fit)` for LMTP and survival fits, plus positivity, heterogeneity and policy-tree plots; see [Baseline Policy Heterogeneity](https://go-bayes.github.io/margot-rs/heterogeneity.html)).

**How often do the intervals include the population difference?** In a two-wave simulation with nonlinear confounding, we used version 0.9.0 with `trees_4fam` and five outer folds. With milder loss to follow-up, the untrimmed 95% confidence interval for a continuous outcome included the true difference in only 40 of 100 studies. Even if the software labels an interval `nominal`, a biased estimate can put the population difference outside the interval. See the [results for each outcome](https://go-bayes.github.io/margot-rs/validation.html#coverage-090) and [joint coverage with ten outer folds and `five_fam_xbart`](https://go-bayes.github.io/margot-rs/validation.html#do-both-intervals-include-their-targets-in-the-same-study).

## Install

Install the pure-R `margotrs` package (`NeedsCompilation: no`, requiring R 4.1 or later and `jsonlite` 1.8.0 or later), then download the checksum-verified prebuilt release binary directly from R (no Rust toolchain required):

```r
# Install the pure-R client (no Rust toolchain required), then fetch and SHA-256-verify the prebuilt engine
remotes::install_github("go-bayes/margot-rs", subdir = "r/margotrs")
margotrs::margotrs_install_engine()
margotrs::margotrs_version(include_source_digest = TRUE)
```

To replace an engine installed this way earlier, run `margotrs::margotrs_install_engine(overwrite = TRUE)`. In a new R session, `margotrs` uses the engine that `MARGOT_RS_BIN` names, if you have set it. Otherwise it looks on your `PATH`, then where the installer put the engine. `margotrs::margotrs_version()` shows which one it uses.

Or build `v0.11.0` from source with Rust 1.89 or later:

```sh
git clone --branch v0.11.0 --depth 1 https://github.com/go-bayes/margot-rs.git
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
