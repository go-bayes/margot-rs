# `margot-rs`

> **Release `v0.3.0`:** Pure-Rust (`#![forbid(unsafe_code)]`, zero-FFI) longitudinal modified treatment policy (LMTP) estimation engine and R client (`margotrs`). While the version remains below `1.0.0`, input schemas, CLI options, learner presets and R helpers may still evolve between minor releases.

`margot-rs` began with a practical goal: to speed up estimation in the `margot` R package, which wraps the R `lmtp` package (among other things). Both `lmtp` and `margot` estimate a cohort’s average outcome under a *longitudinal modified treatment policy (LMTP)*. As with the tango, it takes two regimes to define any causal estimand. The `lmtp` package offers remarkable flexibility in defining the policies to be compared. `lmtp` is an outstanding package. I encourage most users to start with `lmtp`—it is well validated and fast enough for most studies. However, our lab runs outcome-wide causal inference, which involves fitting dozens of models. A study can exhaust RAM even on the high-spec personal computers that we use. Even when RAM exhaustion is contained, estimation can take weeks in R.

I started learning Rust in 2025 hoping that someday I could work with frontier models on performance improvements. My own Rust learning has been slow, yet frontier agents have become astonishingly good this year (2026) at both mathematics and systems coding. Following a series of RAM snafus in R, I set a coordinated team of Gemini, Claude and OpenAI (Astra and Sol) models the challenge of building a pure-Rust engine for `lmtp`. The progress has been pretty remarkable. Today, `margot-rs` runs *sequentially doubly robust (SDR)* estimation in pure Rust with cross-fitted ensembles, baseline weights, clustered folds and monotone censoring. It does a good job of emulating the design of Williams and Díaz’s `lmtp` package with considerable speed enhancements and memory efficiency. For R users, a companion pure-R package (`margotrs`) prepares the data frames and calls the compiled `margot-rs` binary.

## Summary

`margot-rs` compiles the numerical solvers, tree learners and causal estimation components needed for longitudinal modified treatment policies into an executable, exposing that engine to both R and command-line workflows. In practice, `margot-rs` serves as a compiled counterpart to the core `margot` and `lmtp` estimation wrappers for discrete longitudinal shift policies.

| Area | What `margot-rs` provides |
|---|---|
| **Causal estimands** | Natural-course and shifted-regime averages, additive contrast (`shifted - natural`), binary risk ratio and optional continuous ratio of averages (`request_risk_ratio`). |
| **Longitudinal scope** | 2 to 64 exposure occasions with time-varying covariates, monotone censoring, baseline weights and cluster-respecting cross-fitting. |
| **Outcome-wide batching** | `run-batch` analyses multiple outcomes on a shared baseline cohort, fitting shared exposure models and pre-outcome observation models once per training fold. |
| **Built-in learners** | Weighted average, ridge, lasso, elastic net, logistic, multinomial, proportional odds, random forest, histogram boosting and *accelerated Bayesian additive regression trees (XBART)*. |
| **Execution and recovery** | Bounded multithreading (`--threads N`), deterministic byte-identical untimed reports across thread counts, compact JSON summaries and verified checkpoints. |
| **Interfaces and safety** | Pure-R package `r/margotrs` (`NeedsCompilation: no`) plus the `margot-rs` CLI; every workspace crate enforces `#![forbid(unsafe_code)]` with 21 locked `crates.io` packages ([dependency audit](docs/implementation/dependency-audit.md)). |

## Core terms

- **Arms and policy images:** An *arm* is a treatment regime evaluated on the cohort; in my lab's work we often compare a *shifted arm* with a *natural-course arm*. A *policy image* maps each level in `exposure_domain` to its assigned level (for example, on domain `[0, 1, 2]`, reducing every nonzero exposure by a step gives `[0, 0, 1]`).
- **Risk sets and nuisance laws:** The *risk set* at each occasion holds the baseline participants still under observation. An *exposure law* models the probability of each exposure level given measured history. An *observation law* models the probability of remaining under observation at the next occasion. Together, those two laws form the *joint contribution* at each occasion.
- **Schema versions 1 and 2:** *Schema version 1* covers two exposure occasions (`A1`, `A2`) and supports `plan`, `run` (with checkpoints) and `run-batch`. *Schema version 2* covers 2 to 64 exposure occasions for `run` and `run-batch`. Both commands can reuse predictions from `positivity` when the commands point at the same checkpoint directory.
- **Full versus compact reports:** By default, `report.json` retains predictions, fold assignments and contributions for each participant. With `--report-detail compact` (or `report_detail = "compact"` in R), the runner omits individual records while keeping every aggregate estimate, confidence interval, support count and learner weight.

## Quickstart

All estimation runs inside the compiled `margot-rs` executable. Build that binary once from the repository root with Rust and Cargo installed:

```sh
cargo build --release --locked --bin margot-rs
export MARGOT_RS_BIN="$PWD/target/release/margot-rs"
```

### Run from R

R analysts install the pure-R `margotrs` package (requiring R 4.1 or later and `jsonlite` 1.8.0 or later), prepare a data frame, call the compiled `margot-rs` binary and import the exported CSV tables.

```sh
R CMD INSTALL r/margotrs
```

From an R session, you can also install with `remotes::install_local("r/margotrs")` or load the legacy shim with `source("r/margot_rs_client.R")`. The example below runs a two-occasion analysis on the synthetic cohort included in `fixtures/`:

```r
library(margotrs)

fixture <- "fixtures/lmtp-two-wave-synthetic.json"
config <- jsonlite::read_json(fixture)$config
cohort <- jsonlite::read_json(fixture, simplifyVector = TRUE)$cohort

data <- data.frame(
  id = cohort$participant_id,
  cluster = cohort$cluster_id,
  weight = cohort$baseline_population_weight,
  W = cohort$covariates$W$values,
  a1 = cohort$exposure[1, ],
  a2 = cohort$exposure[2, ],
  r2 = cohort$observation_masks[2, ],
  r3 = cohort$observation_masks[3, ],
  y = cohort$outcome
)

input <- margot_rs_prepare_input(
  data,
  id = "id", weight = "weight", cluster = "cluster",
  exposures = c("a1", "a2"), baseline = "W", outcome = "y",
  masks = c("r2", "r3"), exposure_domain = 0:1,
  natural = 0:1, shift = c(1L, 1L), config = config,
  weight_dependencies = "W"
)

result <- margot_rs_run(input, out_dir = tempfile("analysis-"))
print(result)
margot_rs_read_tables(result)$estimates
```

Three defaults protect applied R workflows:

- **External output guard:** `margot_rs_run()`, `margot_rs_run_batch()` and `margot_rs_positivity()` refuse to write outputs or checkpoints inside a Git repository unless you pass `allow_in_repo = TRUE` (intended only for synthetic examples).
- **Explicit weight dependencies:** For known or estimated baseline weights, name the baseline covariates used to construct those weights in `weight_dependencies` (pass `character(0)` when weights are independent of baseline covariates).
- **Compact reports and learner presets:** Pass `report_detail = "compact"` to omit individual records from `report.json`. Build validated learner lists with `margot_rs_library()` (see [Built-in learners and ensembles](#built-in-learners-and-ensembles)).

### Run from the CLI

The `margot-rs` executable separates pre-run planning (`plan`), estimation (`run` and `run-batch`), summary inspection (`inspect`) and CSV export (`export`). The snippet below runs all four stages on the synthetic fixtures in `fixtures/`:

```sh
bin=target/release/margot-rs
work=$(mktemp -d)

"$bin" plan fixtures/invented-tuned.json --out "$work/plan.json"
"$bin" inspect "$work/plan.json"

"$bin" run fixtures/lmtp-two-wave-synthetic.json --threads 2 \
  --checkpoint-dir "$work/checkpoints" --out "$work/report.json"
"$bin" inspect "$work/report.json" --format json
"$bin" export "$work/report.json" --out-dir "$work/tables"
```

| Subcommand | Role | Main options |
|---|---|---|
| `plan` | Validates a two-occasion metadata request (schema v1 or v2), reporting nested fit counts, memory bounds and missing evidence. | `--out FILE`, `--overwrite` |
| `run` | Fits an individual outcome (schema v1 or v2) and writes the JSON report. | `--threads N`, `--report-detail full\|compact\|eif` (`eif` is schema v2 only), `--checkpoint-dir DIR`, `--law-store-dir DIR` (schema v2 only; must match `--checkpoint-dir` if both are supplied), `--out FILE`, `--overwrite` |
| `run-batch` | Fits multiple outcomes on a shared cohort (schema v1 or v2). | `--threads N`, `--report-detail full\|compact\|eif` (`eif` is schema v2 only), `--checkpoint-dir DIR`, `--law-store-dir DIR` (schema v2 only; distinct from or equal to `--checkpoint-dir`, never nested), `--continue-on-outcome-error` (schema v2 only; exits `3` on partial completion), `--out FILE`, `--overwrite` |
| `positivity` | Assesses support for exposure policies across 1 to 64 occasions in an outcome-free cohort. | `--checkpoint-dir DIR`, `--law-store-dir DIR` (must match `--checkpoint-dir` if both are supplied), `--threads N`, `--report-detail compact\|full`, `--out FILE`, `--overwrite` |
| `inspect` | Prints a readable summary or structured JSON from a plan, run, batch or positivity report. | `--format text\|json` |
| `export` | Writes aggregate CSV tables from a run, batch or positivity report. | `--out-dir DIR` (required), `--overwrite` |

All six subcommands accept `-` for standard input. By default, `plan`, `run`, `run-batch` and `positivity` write JSON to standard output. Pass `--out FILE` to save to disk. Invalid requests and runtime failures exit with code `2` and emit structured JSON describing the error. A schema-v2 `run-batch` with `--continue-on-outcome-error` that completes at least one outcome and isolates one or more endpoint-local failures writes a valid partial report (`status = "partial"`), exits with code `3`, and exports the same four CSV tables for its completed outcomes via `margot-rs export`.

## Multi-wave estimation (2 to 64 occasions)

Multi-wave analyses track time-varying covariates, exposures and monotone dropout across up to 64 exposure occasions under schema version 2.

- **Chronological data layout:** Pass exposure columns and observation masks in chronological order. The first mask includes every baseline participant; each later mask marks who remains under observation through the next exposure or the final outcome. After dropout, outcome values must be `NA` in R (`null` in JSON).
- **R preparation:** Call `margot_rs_prepare_multi_wave_input()` with `covariates_by_occasion` listing covariates first measured at each occasion (for example, `list("W", character(), "L3")`). Each occasion automatically retains earlier covariates and earlier exposures. Policies can be shared across occasions or passed as a chronological list of policy images.
- **Backward recursion and nesting depth:** Within each outer training fold, `margot-rs` works backwards from the final outcome using held-out inner folds to construct training responses for earlier regressions. The default nesting depth is `1` (`min(T - 1, 1)`), reported as `nesting_mode = "full"` for two waves and `"partial"` for three or more waves (`config.nesting_depth_limit` accepts `0` (`"none"`) through $T - 1$ (`"full"`), with an upper bound of 1,024 regression chains per outer fold). Outer validation units stay strictly held out at every depth.
- **Trimming:** Set `config.trim` to a probability in $(0,1]$. If the trim probability is less than $1$, the pooled type-7 quantile across all occasions sets the upper bound for the joint exposure and observation factors. The R builders default to `0.999`. A value of `1.0` uses the raw factors. Eligible trimmed runs report approximate plug-in Wald intervals. The intervals and the standard error for `untrimmed_correction_shift` hold the fitted nuisance functions and empirical cap thresholds fixed. Regularisation bias remains unquantified.

See the [worked R examples](r/tests/test_client.R) for a three-occasion script and the [multi-wave design note](docs/design/t-wave-generalisation.md) for the recursion details.

## Outcome-wide batches and checkpoints

Outcome-wide batches evaluate multiple outcomes on the same baseline cohort while fitting shared exposure laws and pre-outcome observation laws once per training fold. Each outcome retains its own final observation mask. Missing values on a given outcome leave that participant eligible for every other outcome’s analysis.

- **R batch workflow:** Prepare a multi-wave batch with `margot_rs_prepare_multi_wave_batch_input()`, passing shared `masks` through the final exposure (for example, `c("r2", "r3")` for three exposures) and a list of `outcomes` entries naming each `outcome`, `outcome_kind` and `final_mask`. Run the batch with `margot_rs_run_batch(batch, out_dir, checkpoint_dir = checkpoints)` (CSV export is enabled by default). See the [worked R examples](r/tests/test_client.R) for a complete mixed continuous and binary batch.
- **CLI batch workflow:** Once you have a prepared batch file (illustrated as `batch.json` below), run, inspect and export with three commands:

```sh
margot-rs run-batch batch.json --threads 10 --report-detail compact \
  --checkpoint-dir checkpoints --out results.json
margot-rs inspect results.json
margot-rs export results.json --out-dir tables
```

- **Selective checkpoint recovery:** Re-running a batch in the same `--checkpoint-dir` verifies saved outcome reports, reuses every unchanged outcome and fits only new or modified outcomes. You can change `--threads`, reorder outcomes, add outcomes or edit an individual outcome’s data or libraries while keeping prior fits intact. Use a fresh checkpoint directory for a batch if you change shared cohort data, policies, folds, trimming, report detail or timing settings.
- **Reusing laws in schema v2:** Point `positivity`, `run` and `run-batch` at the same `--checkpoint-dir` to reuse compatible exposure and pre-terminal observation predictions. During estimation, the store saves predictions for final observation and the terminal outcome. When you change the policy or trim in `run`, the engine reuses compatible fits and recomputes earlier outcome regressions and any trimming thresholds. Keep schema-v1 checkpoints in a separate directory.
- Keep `--checkpoint-dir` under your exclusive write control because anyone who can modify the files can also replace the checksums that detect corruption, and compact runs still store predictions for individual rows in `laws/`.
- **Detail and recovery counts:** A full checkpoint entry serves full and compact reports. A full report refits a compact entry and upgrades the stored copy. With `record_timings` enabled, `recovered_shared_laws` counts shared fits recovered from disk, including for unfinished batch outcomes. Timings for estimation give separate counts for final observation and terminal outcome regressions. Batch timings list the completed outcomes restored from saved reports.
- **Deterministic multithreading:** With `--threads N`, `margot-rs` distributes threads across outer folds, arms and candidate learners. Setting `record_timings` to `false` produces byte-identical reports across thread counts.

## Built-in learners and ensembles

`margot-rs` combines pure-Rust parametric and tree learners inside cross-fitted ensembles (`simplex` or `normalised_nnls`, both minimising weighted squared error).

| Role (`config` field) | Response type | Supported algorithms |
|---|---|---|
| `exposure` | Categorical (`exposure_domain`) | `mean`, `multinomial`, `proportional_odds`, `forest`, `hist_gbm` |
| `observation`, `observation_r3`, `observation_final` | Binary | `mean`, `logistic`, `forest`, `hist_gbm`, `xbart` |
| `terminal` (binary outcome) | Binary | `mean`, `logistic`, `forest`, `hist_gbm`, `xbart` |
| `terminal` (continuous outcome) | Continuous | `mean`, `ridge`, `lasso`, `elastic_net`, `forest`, `hist_gbm`, `xbart` |
| `stage_one` (earlier SDR regressions) | Continuous | `mean`, `ridge`, `lasso`, `elastic_net`, `forest`, `hist_gbm`, `xbart` |

- **R presets (`margot_rs_library()`):** Outcome presets (`"linear"`, `"trees_4fam"`, `"five_fam_xbart"`) require an explicit `outcome_kind` (`"continuous"` or `"binary"`), for example `margot_rs_library("trees_4fam", "binary")` or `margot_rs_library("five_fam_xbart", "continuous")`. Use `"continuous"` for `config$stage_one`. Role presets (`"exposure_linear"`, `"exposure_nonlinear"`, `"observation_linear"`, `"observation_nonlinear"`) omit `outcome_kind`. Run `?margot_rs_library` in R for full options and customisation.
- **Ensemble fallback:** A lone eligible learner receives weight `1`. Under `normalised_nnls`, an all-zero weight solution stops by default unless `all_zero_policy` is set to `"best_validation_loss"` (each fallback is recorded in the JSON report).
- **Standalone learner comparisons:** Directly compare individual learners on JSON or CSV inputs with `margot-bench-learner`:

```sh
cargo run --release --locked --bin margot-bench-learner -- \
  fixtures/bench-multinomial.json --learner proportional_odds --penalty 0
cargo run --release --locked --bin margot-bench-learner -- \
  fixtures/bench-ridge.csv --learner elastic_net --alpha 0.5 --standardize true
```

## Outputs and exported tables

Running `margot-rs export` (or `margot_rs_run(..., export_csv = TRUE)`) writes four aggregate CSV tables that omit individual identifiers. Import all four into R with `margot_rs_read_tables(result)`.

| File | Contents |
|---|---|
| `estimates.csv` | Natural and shifted averages, additive contrast (`shifted - natural`) and any ratio (`risk_ratio` / `log_risk_ratio` for binary outcomes; `mean_ratio` / `log_mean_ratio` for continuous outcomes when `request_risk_ratio` is `true`). |
| `support.csv` | Arm-by-occasion counts (reached, observed, zero fitted exposure mass), fractions outside `[0.1, 10]`, effective sample size, trimming summaries and whether an identity law for exposure was skipped. |
| `learning.csv` | Candidate weights, validation losses, failure reasons and skipped-law indicators by fold and role. |
| `timings.csv` | Recorded durations in seconds and recovered component names (header only for untimed runs). |

Batch tables prepend an `outcome` column sorted by name. In batch exports, `timings.csv` adds `__batch__` summary rows for shared-law duration, shared fit counts and recovered outcomes. Confidence intervals account for the covariance between both arms on the same cohort and require a known rule for baseline weights (when weighted) and at least two independent units (plus positive arm estimates for log ratios); trimmed runs report approximate plug-in Wald intervals holding fitted nuisances and empirical cap thresholds fixed.

## Architecture and verification

The Cargo workspace splits planning, cohort validation, learner fitting, SDR inference and pipeline orchestration into five crates.

| Crate | Responsibility |
|---|---|
| `margot-core` | Validates planning metadata and constructs the task graph and resource bounds. |
| `margot-data` | Validates cohort columns, observation masks and histories; constructs partitions and policy factors. |
| `margot-learners` | Fits weighted parametric, categorical and tree learners; combines held-out predictions. |
| `margot-sdr` | Computes arm averages, contrasts, ratios and confidence intervals for both arms from cross-fitted predictions. |
| `margot-engine` | Orchestrates nested ensembles, checkpoints, multi-outcome batches, CLI commands and CSV export. |

- **Automated verification:** Run `cargo test --workspace --locked` for the Rust suite. For the R client, set `MARGOT_RS_BIN` to the compiled executable and use `R CMD build r/margotrs`. Run `R CMD check --no-manual` on the resulting archive. The script `Rscript --vanilla r/tests/test_client.R` exercises the live client and compares IPSI estimates when `lmtp` is installed.
- **Additional binaries:** Alongside the unified `margot-rs` CLI, standalone binaries remain available for condensed planning graphs (`margot-plan --summary`), schema-v1 individual runs (`margot-run`) and learner comparisons (`margot-bench-learner`).

## Documentation

The `docs/` directory holds the mathematical specifications, multi-wave design, `lmtp` comparison plan and verification catalogues.

| Document | Contents |
|---|---|
| [Foundations](docs/foundations/README.md) | Causal identification assumptions, contracts and mathematical formulation. |
| [Multi-wave design](docs/design/t-wave-generalisation.md) | Schema version 2 recursion, rules for nesting depth and batching design. |
| [v0.2 design roadmap](docs/design/v0-2-trimming-positivity-kernels.md) | Configurable trimming and labelled intervals, outcome-free positivity, policy kernels (`RiskRatioIpsi`) and v2 checkpoints for shared laws. |
| [Planning](docs/planning/README.md) | Execution plan, cross-fitting inference and bounds on memory and storage. |
| [Reference comparisons](docs/planning/lmtp-validation-reference.md) | Comparison plan against the R `lmtp` package. |
| [Implementation and verification](docs/implementation/progress-and-test-catalogue.md) | Implemented milestones, recovery rules and verification catalogue. |
| [Dependency audit](docs/implementation/dependency-audit.md) | Locked workspace dependencies (`Cargo.lock`), feature audit and safety attributes. |
| [Goal graph](docs/goal-graph.md) | Dependency graph of milestones across the workspace. |

## Acknowledgements

`margot-rs` builds on the methodological foundations and open-source software created by Nicholas Williams, Iván Díaz and their collaborators in the [`lmtp`](https://github.com/nt-williams/lmtp) R package, together with the `lmtp` ecosystem and its dependencies such as [`SuperLearner`](https://github.com/ecpolley/SuperLearner). On the Rust and R tooling side, `margot-rs` depends on the Rust standard library and the maintainers of `serde`, `serde_json`, `sha2` from RustCrypto, `jsonlite` and every locked dependency recorded in the [dependency audit](docs/implementation/dependency-audit.md). We are grateful to all of those authors and contributors; every mistake, omission and limitation in `margot-rs` is ours alone.

## Citation and licence

Citation metadata is provided in [CITATION.cff](CITATION.cff). `margot-rs` is distributed under the [MIT License](LICENSE).
