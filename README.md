# `margot-rs`

> **Alpha release (`v0.1.0-alpha.1`):** `margot-rs` is an early research implementation undergoing empirical validation. File schemas, CLI flags, learner presets and R client helpers may change before `1.0.0`. Every workspace crate enforces `#![forbid(unsafe_code)]` with zero foreign-function interfaces.

`margot-rs` estimates the average outcome under a longitudinal modified treatment policy and compares it with the average under the natural exposure course. The Rust implementation uses sequentially doubly robust estimation for 2 to 64 exposure occasions. Both arms use the same participants. For binary outcomes, the runner reports a risk difference and a risk ratio.

## Plan, run and inspect an analysis

Build the analyst command from the workspace root. The examples use invented data and save their outputs in a fresh temporary directory.

```sh
cargo build --release --locked --bin margot
bin=target/release/margot
work=$(mktemp -d)

"$bin" plan fixtures/invented-tuned.json --out "$work/plan.json"
"$bin" inspect "$work/plan.json"

"$bin" run fixtures/lmtp-two-wave-synthetic.json --threads 2 \
  --checkpoint-dir "$work/checkpoints" --out "$work/report.json"
"$bin" inspect "$work/report.json" --format json
"$bin" export "$work/report.json" --out-dir "$work/tables"
```

Use `plan` to examine the assumptions, nested fits and memory requirements in a request. A conditional plan identifies the evidence that the planner still needs. Invalid requests return exit code 2 with the affected field and reason. The planner accepts invented metadata. The runner takes a different input containing prepared cohort columns, policy images and settings for fitting.

For example, to resume the fit above, run the same command with the same checkpoint directory and a new report filename. The runner verifies saved components before reuse. A timed report lists the components recovered.
The default thread count is 1. With `--threads N`, the runner divides the thread budget among active outer folds. Within a fold, spare threads can fit candidates or the two arms of the first-stage regression in parallel. Forest, histogram boosting and XBART candidates on the same training design can share bin boundaries derived from its positive-weight rows. Set `record_timings` to `false` for byte-identical reports across thread counts.

The default full report includes predictions, fold assignments and contributions for each participant. Use `--report-detail compact` to omit the participant records and retain the estimates, available intervals, support counts, learner weights and validation losses. An explicit `--report-detail` overrides the input configuration (`config$report_detail` in R). Use `inspect` and `export` on full or compact reports for individual outcomes or batches. With schema version 1, `margot run --report-detail compact` can reuse full checkpoints. If you later request a full report, the runner refits components saved in compact mode to recover the participant records.

All five commands accept `-` for standard input. The commands `plan`, `run` and `run-batch` write JSON to standard output unless you specify `--out`. To replace an existing report or table, pass `--overwrite`. For a new export, the exporter renames the directory into place after writing all four tables. In an existing directory, an advisory lock among `margot export` processes protects the four tables while the exporter stages and publishes them. A filename conflict during fitting leaves the completed report in a temporary file. The error gives the path to that file. Use `inspect` to see the policy at each occasion, estimates and confidence limits, reasons for unavailable intervals, support, learner weights, failed candidates and timings.

## Fit an outcome across several occasions

For each exposure occasion, a version-2 input includes an exposure column, the names of the variables in the history and the reason recorded for each observation transition. The first observation mask includes every baseline participant. Each subsequent mask records who remains under observation through the next exposure or, for the last mask, the outcome. For example, a participant who drops out after the second of three exposures contributes a prediction from the second regression. The participant’s outcome field must be null.

In R, call `margot_rs_prepare_multi_wave_input()` with the exposures and transition masks in chronological order. The argument `covariates_by_occasion` lists the covariates first available at each occasion. For example, `list("W", character(), "L3")` adds a baseline covariate and a covariate measured before the third exposure. Each history retains the earlier covariates and exposures. Pass a shared policy map or a list of maps in chronological order. Pass the prepared input to `margot_rs_run()`. With schema version 2, `margot run` rejects `--checkpoint-dir`. Use `inspect` for a summary and `export` for CSV tables. [Worked three-occasion example](r/tests/test_client.R)

The runner works backwards from the observed outcome. Within each outer training fold, it holds out groups of participants or whole clusters to predict the responses for earlier regressions. The default nesting depth is 1 for two exposures and 2 for longer histories. For $T$ exposure occasions, set `config.nesting_depth_limit` to an integer from 0 to $T-1$. At the depth limit, the runner fits the downstream regressions on the current training participants and predicts their responses on those same participants. Candidate and penalty comparisons reuse those responses across their scoring folds. The outer validation participants contribute only to the held-out evaluation.

The runner records the deepest level used to construct training responses in `effective_nesting_depth`. A depth of zero uses in-sample responses throughout each outer training fold. Fitting requires a plan of at most 1,024 regression chains per outer fold, including the outer chain and any chains needed for candidate and penalty comparisons.

Under `pooled_quantile99`, each arm’s training threshold uses raw steps from every occasion in the training partition, including zeros after dropout. The runner computes the final threshold from the held-out steps across all baseline participants. Use the support table to examine each arm at each occasion. [Indexed run format](crates/margot-engine/src/multi_wave.rs)

## Run several outcomes on the same cohort

A batch shares the baseline participants, exposures, histories and outer folds across outcomes. Each outcome has its own final observation mask. For example, a participant who reports wellbeing but skips an anxiety item contributes an observed wellbeing score. Both analyses include the participant at baseline.

In version 2, `shared.observation_masks` contains a mask for each exposure occasion. The first mask includes everyone. The last identifies who reached the final exposure. Record the reasons for transitions between those occasions in `shared.observation_reason`. Each entry in `outcomes` requires a unique `name`, an `outcome_kind`, the `outcome` values, `final_mask`, `final_observation_reason` and `outcome_original_missingness`. Use JSON null for the outcome wherever its final mask is false.

Within a training partition, the runner shares the exposure fits at every occasion and the observation fits up to the final exposure. For each outcome it fits the final observation model, estimates any trimming thresholds and works backwards through the outcome regressions. The final observation model uses the `observation` library unless the batch configuration specifies `observation_r3`. An outcome can override that choice with `observation_final` in version 2 or `observation_r3` in version 1. [Rust definitions](crates/margot-engine/src/batch.rs)

```sh
margot run-batch batch.json --threads 10 --report-detail compact --checkpoint-dir checkpoints --out results.json
margot inspect results.json
margot export results.json --out-dir tables
```

Resume a batch in the same checkpoint directory. You may change the thread count, reorder outcomes, add an outcome or revise its data or learner libraries. The runner verifies the saved reports, reuses those whose specifications and effective settings still match, and fits the remaining outcomes. Use a fresh checkpoint directory if you change the shared data, policies, folds, shared settings, report detail or timing mode. A damaged checkpoint stops the run.

In a timed batch, `batch_timings.resumed_outcomes` lists the reports recovered in the current run. Each recovered report retains the thread count used for its fit. Use `margot inspect results.json --format json` to see the support and learning tables for each outcome.

## Exported tables

| File | Contents |
|---|---|
| `estimates.csv` | Natural and shifted arm estimates, their difference and any requested ratio. The `risk_ratio` or `mean_ratio` row gives the ratio and its confidence limits. The companion `log_risk_ratio` or `log_mean_ratio` row gives the log ratio, its standard error and its confidence limits on the log scale. |
| `support.csv` | Counts by arm and occasion include observed transitions and observed exposures with zero fitted mass. Other columns give the fractions outside [0.1, 10], effective sample size, trimming threshold, number and fraction of positive contributions above the threshold, and whether the runner skipped the exposure law. For exposure ratios, the denominator counts participants who reached the occasion. For raw joint contributions, the denominator includes all baseline rows. |
| `learning.csv` | Weights, validation losses and failures for each candidate, and whether the runner skipped the exposure law for the same occasion. Within an outer fold, nested roles include the path to the training split. Candidate labels give the zero-based library position and algorithm. |
| `timings.csv` | Duration in seconds for each recorded phase and the names of recovered components. For untimed runs and batches, the table contains only the header. |

Batch tables start with an `outcome` column and list outcomes in name order. The support table contains a row for each outcome, arm and exposure occasion. In `timings.csv`, the `__batch__` rows give the time spent fitting shared laws, the number of shared fits and the outcomes recovered. The `count` column holds counts and `seconds` holds durations.

The additive contrast is shifted minus natural. For binary outcomes, divide the shifted risk by the natural risk to obtain the ratio. Both intervals use the covariance of the two arm estimates. Required additive intervals need an untrimmed analysis, a known rule for the baseline weights and at least two independent units. Inference on the log scale also requires positive arm estimates. A continuous analysis can request a ratio of averages with `request_risk_ratio`.

## Install the R client

With R 4.1 or later and `jsonlite` 1.8.0 or later installed, run the following from the workspace root. The R package contains only R code. For fitting, point it to the executable built above or put `margot` on `PATH`.

```sh
R CMD INSTALL r/margotrs
export MARGOT_RS_BIN="$PWD/target/release/margot"
```

From an R session you can also install the package with `remotes::install_local("r/margotrs")`. Existing scripts can continue to use `source("r/margot_rs_client.R")`.

## Run from R

The following example constructs a data frame from the invented cohort. Use original identifiers, recorded exposure levels and observation masks when preparing your own data.

```r
library(margotrs)
fixture <- "fixtures/lmtp-two-wave-synthetic.json"
config <- jsonlite::read_json(fixture)$config
cohort <- jsonlite::read_json(fixture, simplifyVector = TRUE)$cohort
data <- data.frame(id = cohort$participant_id, cluster = cohort$cluster_id,
                   weight = cohort$baseline_population_weight, W = cohort$covariates$W$values,
                   a1 = cohort$exposure[1, ], a2 = cohort$exposure[2, ],
                   r2 = cohort$observation_masks[2, ], r3 = cohort$observation_masks[3, ],
                   y = cohort$outcome)
input <- margot_rs_prepare_input(data, id = "id", weight = "weight", cluster = "cluster",
                                 exposures = c("a1", "a2"), baseline = "W", outcome = "y",
                                 masks = c("r2", "r3"), exposure_domain = 0:1,
                                 natural = 0:1, shift = c(1L, 1L), config = config,
                                 weight_dependencies = "W")
result <- margot_rs_run(input, out_dir = tempfile("analysis-"))
print(result)
margot_rs_read_tables(result)$estimates
```

To choose learners for an analysis, assign a candidate list to each regression in `config`. For example, `margot_rs_library("trees_4fam", "binary")` returns a weighted average, logistic regression, forest and histogram boosting for a binary endpoint. Use `outcome_kind = "continuous"` for earlier outcome regressions in `config$stage_one`. See `?margot_rs_library` for the exposure and observation presets.

The first history includes the named baseline covariates. The second also includes the first exposure and the named concurrent covariates. For known or estimated weights, name the baseline covariates used to construct the weights in `weight_dependencies`. Pass `character(0)` for a rule independent of baseline covariates. For an unknown or unspecified weight mechanism, you may omit the argument. Masks identify who was observed. Pass `observation_reason` and `original_missingness` when the reasons are known. Otherwise the adapter labels missing causes as unknown.

`input.json` and the default full `report.json` contain data for individual participants. Pass `report_detail = "compact"` to `margot_rs_run()` for a compact report. The CSV files in `tables/` contain aggregate summaries. The R client requires output and checkpoint directories outside Git checkouts by default. Use `allow_in_repo = TRUE` to permit a deliberate exception for an invented example. If the R process is killed mid-write, its output directory may contain a `.margot-client.lock` directory with backups of the previous input and report. You can resume into a fresh output directory using the same checkpoints.

For a version-2 batch, call `margot_rs_prepare_multi_wave_batch_input()` with the names of the shared masks in `masks`. Name the baseline covariates used for weighting in `weight_dependencies`. Use `character(0)` for weights independent of baseline covariates. For three exposures, for example, pass `masks = c("r2", "r3")`. Each entry in `outcomes` is a list such as `list(name = "event", outcome_kind = "binary", outcome = "event", final_mask = "r4_event", request_risk_ratio = TRUE)`. Use column names from the data frame for `outcome` and `final_mask`.

Pass the prepared batch to `margot_rs_run_batch(batch, out_dir, checkpoint_dir = checkpoints)`. By default, `margot_rs_run_batch` uses `export_csv = TRUE`. The result contains each report in `outcomes` and the four CSV paths in `paths$tables`. Set `export_csv = FALSE` to save only the input and report in the output directory. [Worked R batch example](r/tests/test_client.R)

## Rust components

| Crate | Responsibility |
|---|---|
| `margot-core` | Validate planning metadata and construct the task graph and resource estimates. |
| `margot-data` | Validate cohort columns, observation masks and histories. Construct partitions and apply policies. |
| `margot-learners` | Fit weighted regressions, categorical models and trees. Combine predictions on held-out rows. |
| `margot-sdr` | Estimate the arm averages, contrast, ratio and available intervals from cross-fitted predictions. |
| `margot-engine` | Fit the nested ensembles, recover checkpoints and produce versioned reports. |

The original commands remain available. Use `margot-plan --summary` for a condensed planning graph, `margot-run` for the version-1 runner and `margot-bench-learner --help` for learner comparisons with JSON or CSV input. All estimation runs in Rust. From R, analysts prepare data and call the same binary.

Within a training partition, regression candidates can select a penalty on further folds that keep clusters together. Both arms share the fitted exposure and observation laws. The outer first-stage refit uses training targets constructed on held-out inner folds. Under `pooled_quantile99`, each inner validation target uses its training partition’s threshold. The final estimates use thresholds from the pooled held-out steps.

For a categorical exposure law (`ResponseKind::Categorical`), add histogram boosting (`hist_gbm`) or a probability forest (`forest`) to `config.exposure`. Each learner returns probabilities in the order given by `exposure_domain`. For example, with levels `[2, 0, 1]`, the first probability refers to level 2. A forest can assign zero probability to a level. Both learners also accept the binary response in `config.observation`.

Use the learner binary to compare fits. It returns predictions in input order, fold labels, coefficients, gradient norms and elapsed time. Ridge uses a declared penalty on the original predictor scales. The multinomial model penalises class-centred slopes and leaves intercepts unpenalised. Proportional odds uses the declared domain order and returns increasing cutpoints with shared slopes. Lasso and elastic net can standardise predictors within training folds and return coefficients on the original scales.

```sh
cargo run --release --locked --bin margot-bench-learner -- fixtures/bench-multinomial.json --learner proportional_odds --penalty 0
cargo run --release --locked --bin margot-bench-learner -- fixtures/bench-ridge.csv --learner elastic_net --alpha 0.5 --standardize true
```

Both ensemble rules minimise weighted squared error. For categorical probabilities they use an indicator for each response category. A lone eligible learner receives weight 1. When normalised non-negative least squares returns all zeros, the default is to stop. Set `all_zero_policy` to `best_validation_loss` to permit selection by validation loss. Each fallback is recorded in the full report.

The workspace contains 218 Rust functions marked with `#[test]` and four compile-fail doctests. Run `cargo test --workspace --locked` to execute the suite.

The specifications describe the causal assumptions, the reference comparisons with `lmtp` and the evidence required for later releases. [Foundations](docs/foundations/README.md) · [Planning](docs/planning/README.md) · [Reference comparisons](docs/planning/lmtp-validation-reference.md) · [Implementation and verification](docs/implementation/progress-and-test-catalogue.md) · [Dependency audit](docs/implementation/dependency-audit.md) · [Goal graph](docs/goal-graph.md)

## Citation and licence

Citation metadata is provided in [CITATION.cff](CITATION.cff). `margot-rs` is available under the [MIT License](LICENSE).
