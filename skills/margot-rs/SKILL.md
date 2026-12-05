---
name: margot-rs
description: "Run, audit, and recover longitudinal modified treatment policy (LMTP) and schema-v2 single-arm policy average (1 to 64 occasions, including one-occasion AIPW) analyses with margot-rs (Rust CLI and margotrs R package). Use when preparing cohorts, auditing positivity without outcomes, running outcome-wide batches with shared law stores, reading retained stage predictions, inspecting diagnostics and trimming labels, or converting estimates for lmtp and margot."
---

# `margot-rs` Agent Operating Guide (`v0.3.0`)

Use this guide whenever you run or audit a longitudinal modified treatment policy (LMTP) study with `margot-rs` or the `margotrs` R package.

## Speed and memory profile (read before sizing jobs)

- **Native Rust parallelism and law sharing:** `margot-rs` runs weighted parametric and tree learners natively across threads inside a single process and shares verified exposure, observation, and natural-arm stage-one fits across outcomes and shifts via framed binary `laws/v3/` storage. On a 16-core Apple Silicon machine, 120 full 10-fold fits (40,000 participants × 40 outcomes × 3 shifts) finish in ~34 minutes, with warm shifts averaging ~11–12 seconds per outcome. Pass `--threads N` (or `threads = N` in R) directly to `margot-rs` instead of wrapping outcomes in outer R parallel workers.
- **Bounded memory from estimation through R contrasts:** A 40,000-participant × 40-outcome `eif` batch peaks at ~2.5 GB RAM (~20 MB `report.json`). Multi-gigabyte `full` reports (4–8 GB) stream-assemble, resume (~32 MB Rust RSS), and export (~15–26 MB RSS) in constant memory, and `margotrs` reads reports over 64 MiB via disk-backed streaming (~153 MB R RSS for 2,000-cluster contrasts).

## 1. Choose the right tool

- **Use `margot-rs` (`margotrs`)** for discrete longitudinal shift regimes, exogenous transition kernels, and binary incremental propensity score interventions on the risk-ratio scale, in paired mode across 2 to 64 exposure occasions or schema-v2 single-arm mode across 1 to 64 occasions (including one-occasion censoring-only *augmented inverse probability weighting (AIPW)* and retained stage predictions; single-arm mode requires an unreleased build past the `v0.3.0` tag). Reach for `margot-rs` first on multi-outcome or large-cohort studies where R's `lmtp` exhausts memory or runs for days.
- **Use R's `lmtp`** for continuous exposures or arbitrary R shift functions that dynamically depend on covariates outside discrete transition matrices or risk-ratio kernels.

## 2. Verify installation before running

```sh
margot-rs --version   # expect: margot-rs 0.3.0 (schema 1)
```

When `margot-rs` is absent from `PATH`, build it once from the repository root (`cargo build --release --locked --bin margot-rs`) and set `MARGOT_RS_BIN=/path/to/target/release/margot-rs`. Install the pure-R client with `R CMD INSTALL r/margotrs`.

## 3. Non-negotiable operational invariants

Follow all eight rules before writing code, launching a run, or reporting estimates:

1. **Keep outputs outside Git repositories.** Leave `allow_in_repo = FALSE` on real study data; write `out_dir`, `checkpoint_dir`, and `law_store_dir` to dedicated scratch or study output directories.
2. **Default to `report_detail = "eif"`.** `eif` produces compact reports (~0.5 MB per outcome at $N = 40{,}000$) while keeping centred unit influence functions (`unit_d`) required by `margot_rs_contrast()`, `margot_rs_as_lmtp()`, and `margot_rs_as_margot_lmtp()`. Use `"compact"` only when you need no cross-shift contrasts, and `"full"` only when auditing fold-level predictions or setting `retain_stage_predictions = TRUE` on a schema-v2 single-arm run (disk-backed reads keep R memory bounded above 64 MiB; call `margot_rs_read_stage_predictions()` to stream retained stage predictions from disk).
3. **Audit positivity before touching outcomes.** Run `margot_rs_positivity()` or `margot-rs positivity` first using the shared `law_store_dir`. Later `run` and `run-batch` calls automatically reuse those verified exposure and pre-terminal observation fits.
4. **Honestly declare baseline weight mechanics.** When supplying a `weight` column under `inference = "interval_required"`, set `weight_mechanism = "known_baseline_rule"` only when weights come from a known baseline design rule, and name every baseline covariate used to construct those weights in `weight_dependencies` (or `character(0)` if independent). Unknown or estimated weights require `inference = "point_only"`.
5. **Inspect `interval_status` before quoting confidence intervals.** Read `interval_status` from `margot_rs_effects()`, `margot_rs_contrast()`, or `estimates.csv`:
   - `"nominal"` — untrimmed (`trim = 1.0`) or default trimming (`trim = 0.999`) where at most 1% of positive weights hit the cap.
   - `"approximate_binding_trim"` — more than 1% of positive weights hit the empirical cap; the reported interval is a fixed-cap plug-in approximation that can undercover (for example, ~83% nominal 95% coverage at `trim = 0.95`). State that label beside every reported confidence interval.
   - `"unavailable"` — report the point estimate only and surface `interval_unavailable_reasons`.
6. **Inspect degradation and failure counts before interpreting estimates.** Read `margot_rs_diagnostics(fit)` (or `margot-rs inspect`) and confirm `degraded_exposure_laws`, `degraded_nuisance_laws`, `failed_candidate_count`, and `combiner_fallback_count`. Investigate every non-zero count before accepting results.
7. **Keep checkpoints and law stores isolated per engine version.** Law store v3 (`laws/v3/`) and outcome checkpoints bind the engine build stamp and configuration digest. Start a fresh directory after upgrading `margot-rs`, or clean obsolete files with `margot-rs prune-law-store DIR --stale-builds`.
8. **Respect directory layout rules.** `--law-store-dir` may match `--checkpoint-dir` or sit beside it as a sibling directory; keep the two paths non-nested and under your exclusive write control.

## 4. Canonical R workflow

```r
library(margotrs)

# 1. positivity audit without outcomes (populates shared law store)
pos_cfg <- list(
  outer_folds = 10L, inner_folds = 5L, root_seed = 2026L,
  combiner = "simplex", trim = 0.999,
  exposure = margot_rs_library("exposure_nonlinear"),
  observation = margot_rs_library("observation_nonlinear")
)
pos_input <- margot_rs_prepare_positivity_input(
  data = transform(df, r1 = TRUE), id = "pid", cluster = "cluster_id", weight = "wt",
  weight_dependencies = character(0),
  exposures = c("a1", "a2", "a3"),
  covariates_by_occasion = list(c("w1", "w2"), "l2", "l3"),
  observation_masks = c("r1", "r2", "r3"),
  exposure_domain = 0:3,
  config = pos_cfg,
  policies = list(shift_up = c(1L, 2L, 3L, 3L), shift_down = c(0L, 0L, 1L, 2L))
)
pos <- margot_rs_positivity(
  pos_input,
  out_dir = file.path(study_out, "positivity"),
  law_store_dir = file.path(study_out, "law_store"),
  threads = 10L
)
print(pos)

# 2. multi-outcome, multi-shift estimation reusing shared law store
fit <- margot_rs_lmtp(
  data = df, id = "pid", cluster = "cluster_id", weight = "wt",
  weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
  exposures = c("a1", "a2", "a3"),
  outcomes = c("y_cont", "y_bin"),
  outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
  baseline = c("w1", "w2"),
  time_varying = list("l2", "l3"),
  censoring = c("r2", "r3"),
  final_masks = "r4",
  shifts = list(shift_up = c(1L, 2L, 3L, 3L), shift_down = c(0L, 0L, 1L, 2L)),
  exposure_domain = 0:3,
  preset = "trees_4fam", # or "five_fam_xbart"
  exposure_preset = "exposure_nonlinear",
  observation_preset = "observation_nonlinear",
  folds = 10L, inner_folds = 5L, trim = 0.999,
  inference = "interval_required",
  report_detail = "eif",
  seed = 2026L, threads = 10L,
  out_dir = file.path(study_out, "lmtp"),
  law_store_dir = file.path(study_out, "law_store")
)

# 3. inspect diagnostics, effects, contrasts, and downstream adapters
diag <- margot_rs_diagnostics(fit)
eff  <- margot_rs_effects(fit)
ctr  <- margot_rs_contrast(fit, ref = fit, arm_ref = "shift", outcome = "y_cont",
                           shift_x = "shift_up", shift_ref = "shift_down")
ml   <- margot_rs_as_margot_lmtp(fit)
# lmtp interop: margot_rs_as_lmtp(fit, outcome = "y_cont", shift = "shift_up")
# plotting:     margot::margot_plot_effects(eff_table, xlab = "Difference")

# 4. schema-v2 single-arm run (1 to 64 occasions; e.g. T = 1 censoring-only)
sa_cfg <- list(
  outer_folds = 10L, inner_folds = 5L, root_seed = 2026L,
  combiner = "simplex", trim = 0.999,
  inference = "interval_required", weight_mechanism = "known_baseline_rule",
  outcome_kind = "continuous", retain_stage_predictions = TRUE,
  exposure = list(),
  observation = margot_rs_library("observation_nonlinear"),
  terminal = margot_rs_library("trees_4fam", outcome_kind = "continuous")
)
sa_in <- margot_rs_prepare_multi_wave_input(
  data = transform(df, sa_a = 0L, sa_observed = !is.na(y_cont)),
  id = "pid", cluster = "cluster_id", weight = "wt",
  weight_dependencies = character(0), exposures = "sa_a", outcome = "y_cont",
  covariates_by_occasion = list(c("w1", "w2")), masks = "sa_observed",
  exposure_domain = 0L, policy = 0L, config = sa_cfg
)
sa_fit <- margot_rs_run(sa_in, out_dir = file.path(study_out, "single_arm"),
                        report_detail = "full", threads = 10L)
sp <- margot_rs_read_stage_predictions(sa_fit)
# two-policy single-arm contrast on the same cohort: margot_rs_contrast(sa_a, ref = sa_b)
```

## 5. Canonical CLI workflow

```sh
# validate two-occasion planning metadata
margot-rs plan request.json --out plan.json
margot-rs inspect plan.json

# run outcome-wide batch with checkpointing, shared law store, and fault isolation
# (supply natural+shift for paired mode, or policy with schema_version = 2 for single-arm mode)
margot-rs run-batch batch.json \
  --threads 10 \
  --report-detail eif \
  --checkpoint-dir "$WORK/checkpoints" \
  --law-store-dir "$WORK/law_store" \
  --continue-on-outcome-error \
  --out "$WORK/report.json"

# stream-inspect or export csv tables (constant memory even on multi-gb full reports)
margot-rs inspect "$WORK/report.json" --format json
margot-rs inspect "$WORK/report.json" --format json --include-eif > "$WORK/eif_view.json"
margot-rs export "$WORK/report.json" --out-dir "$WORK/tables"

# full-detail schema-v2 single-arm batch (with policy and config.retain_stage_predictions = true)
# followed by single-outcome streaming stage-prediction extraction
margot-rs run-batch single_arm_batch.json \
  --threads 10 \
  --report-detail full \
  --law-store-dir "$WORK/law_store" \
  --out "$WORK/stage-report.json"
margot-rs inspect "$WORK/stage-report.json" --format json --include-stage-predictions --outcome=y_cont > "$WORK/stage_y_cont.json"

# clean obsolete law-store files after an engine upgrade
margot-rs prune-law-store "$WORK/law_store" --stale-builds --dry-run
margot-rs prune-law-store "$WORK/law_store" --stale-builds
```

## 6. Exit codes, partial batches, and crash recovery

| Exit code | Meaning | Action |
|---|---|---|
| `0` | Completed cleanly | Inspect diagnostics and `interval_status` before reporting. |
| `2` | Invalid request, schema error, degraded-law gate, checkpoint mismatch, or fatal worker error | Inspect structured JSON error on stdout/stderr and resolve the input or setting before retrying. |
| `3` | Partial batch under `--continue-on-outcome-error` (`status = "partial"`) | Completed outcomes are valid and exported; inspect `failed_outcomes`, repair failing endpoints, and re-run with the same `--checkpoint-dir` to retry only failed outcomes. |

- **Thread-invariant resume:** You may change `--threads` when resuming a batch from `--checkpoint-dir`. With `record_timings = false`, resumed reports are byte-identical across thread counts.
- **Interrupted R recovery guard:** When an R client process dies mid-run, the next call automatically recovers `.margot-client.lock`. When a recovery process itself dies mid-rollback, a sibling `.margot-client.lock.recovering` file remains to block concurrent writes—confirm that the PID recorded in that file is no longer running, remove `.margot-client.lock.recovering`, and retry.
