---
name: margot-rs
description: "Run, audit, and recover discrete, continuous-exposure, survival/competing-risks, nested target-trial, and baseline policy heterogeneity longitudinal modified treatment policy (LMTP) and schema-v2 single-arm policy average (1 to 64 occasions/intervals, including T = 1 paired and censoring-only AIPW) analyses with margot-rs (Rust CLI and margotrs v0.10.0 R package). Use when installing prebuilt binaries via margotrs_install_engine(), preparing outcome-free specs or survival specs, auditing positivity with final_mask and paired leverage diagnostics, running outcome-wide batches or survival curves with shared law stores and trim_scope, plotting LMTP or survival fits, evaluating baseline subgroups, spline/hinge/linear CATE curves with simultaneous sup-t bands, or held-out Qini/TOC/BLP/MSPE targeting and policy values (for both LMTP and survival fits), reading retained stage predictions, inspecting diagnostics and trimming labels, or converting estimates for lmtp."
---

# `margot-rs` Agent Operating Guide (`v0.10.0`)

Use this guide whenever you run or audit a longitudinal modified treatment policy (LMTP), discrete-time survival / competing-risks, or baseline policy heterogeneity study with `margot-rs` or the `margotrs` R package (`v0.10.0`, requires `margot-rs >= 0.9.0`; survival `report_detail = "scores"` requires `margot-rs >= 0.10.0`).

## Speed and memory profile (read before sizing jobs)

- **Native Rust parallelism and law sharing:** `margot-rs` runs weighted parametric and tree learners natively across threads inside a single process and shares verified exposure, observation, and natural-arm stage-one fits across outcomes and shifts via framed binary `laws/v3/` storage. On a 16-core Apple Silicon machine, 120 full 10-fold fits (40,000 participants × 40 outcomes × 3 shifts) finish in ~34 minutes, with warm shifts averaging ~11–12 seconds per outcome. Pass `--threads N` (or `threads = N` in R) directly to `margot-rs` instead of wrapping outcomes in outer R parallel workers.
- **Bounded memory from R transport through lazy contrasts:** `margotrs_lmtp_spec()` holds `data` by reference (+0.3 MB R heap at $N = 47{,}224 \times 512$), streams the shared cohort JSON once in chunks (~12 s, +73 MiB peak Vcells, omitting default missingness arrays), splices lightweight headers per policy (~0.4 s for 4 policies), and populates `< 5 MB` disk-backed `margotrs_fit` objects via `margot-rs inspect --format json`. Individual outcome EIFs load lazily on demand into atomic numeric vectors via `margotrs_eif()`.

## 1. Choose the right tool

- **Use `margot-rs` (`margotrs`)** for discrete longitudinal shift regimes, static regimes, exogenous transition kernels, binary Díaz–Williams risk-ratio IPSI (`margotrs_lmtp_policy_risk_ratio_ipsi()`), deterministic continuous-exposure LMTPs (`exposure_type = "continuous"` with `margotrs_lmtp_policy_shift_continuous()`, `_threshold()`, `_fn()`, `_natural()`), discrete-time survival and competing-risks LMTP curves (`margotrs_lmtp_survival_spec()`, `margotrs_lmtp_survival()`, `run-survival`, cause-specific cumulative incidence, right-endpoint RMTL/RMST, bounded monotone PAVA projection), and stacked/nested target-trial clustered SDR (`margotrs_lmtp_nested_spec()`), in paired mode (`margotrs_lmtp_paired()`) or schema-v2 single-arm mode (`margotrs_lmtp_policy_mean()`, including `T = 1` censoring-only AIPW via `exposures = NULL` and retained stage predictions) across 1 to 64 occasions/intervals.
- **Use R's `lmtp`** for non-deterministic continuous stochastic policies or custom SuperLearner/mlr3 learner stacks not built into `margot-rs`.

## 2. Verify installation before running

```sh
margot-rs --version   # expect: margot-rs 0.10.0 (schema 1)
margot-rs --source-digest
```

```r
margotrs::margotrs_version(include_source_digest = TRUE)
```

Record both versions and the digest of the engine source. If you set `MARGOT_RS_BIN`, use `"$MARGOT_RS_BIN" --source-digest` to verify the engine that R uses. Compare a downloaded archive with its entry in `SHA256SUMS.txt`.

When `margot-rs` is absent from `PATH`, run `margotrs::margotrs_install_engine()` directly from R to download and SHA-256-verify the prebuilt release executable into `tools::R_user_dir("margotrs", "cache")/bin` (automatically discovered without setting `MARGOT_RS_BIN`), or build `v0.10.0` from source (Rust 1.89+, `cargo build --release --locked --bin margot-rs`) and set `MARGOT_RS_BIN=/path/to/target/release/margot-rs`. Install the pure-R client with `R CMD INSTALL r/margotrs`.

## 3. Non-negotiable operational invariants

Follow all eight rules before writing code, launching a run, or reporting estimates:

1. **Keep outputs outside Git repositories.** Leave `allow_in_repo = FALSE` on real study data; write `out_dir`, `checkpoint_dir`, and `law_store_dir` to dedicated scratch or study output directories.
2. **Default to `report_detail = "eif"` for estimation (`"compact"` for positivity).** For `margotrs_lmtp_paired()` and `margotrs_lmtp_policy_mean()`, `"eif"` produces compact reports (~0.5 MB per outcome at $N = 40{,}000$) while keeping centred unit influence functions (`unit_d`) needed by `margotrs_eif()`, cross-policy `margotrs_contrast()`, `margotrs_as_lmtp()`, and `margotrs_as_lmtp_contrast()`; use `"compact"` only when no cross-policy EIF contrasts are needed, and `"full"` only when auditing fold-level predictions or setting `retain_stage_predictions = TRUE` on `margotrs_lmtp_policy_mean()`. For `margotrs_lmtp_survival()`, `"eif"` likewise retains horizon `unit_d` for lazy `margotrs_eif()` extraction; to compare two non-natural survival policies, pass both `policy` and `reference` to `margotrs_lmtp_survival()` (survival `margotrs_contrast()` extracts the stored paired contrast rather than contrasting two separate survival fits). For `margotrs_lmtp_positivity()`, leave the default `"compact"` (positivity accepts `"compact"` or `"full"`, not `"eif"`).
3. **Audit positivity before touching outcomes.** Build one outcome-free `spec <- margotrs_lmtp_spec(...)` (`censoring` strictly `R2..RT` or `NULL`), run `margotrs_lmtp_positivity()` with a shared `law_store_dir`, then pass the same `spec`, `learners`, and `law_store_dir` (plus optional separate `outcome_data`) to estimation.
4. **Honestly declare baseline weight mechanics.** When supplying `weight` under `inference = "interval_required"`, set `weight_mechanism = "known_baseline_rule"` only for weights from a known baseline design rule, and list every baseline covariate used to form those weights in `weight_dependencies` (or `character(0)` if independent). Unknown or estimated weights cannot use `inference = "interval_required"`; set `inference = "point_allowed"` or `"point_only"`.
5. **Inspect `interval_status` before quoting confidence intervals.** Read `interval_status` from `margotrs_effects()`, `margotrs_contrast()`, or `estimates.csv`:
   - `"nominal"` — untrimmed (`trim = 1.0`) or default trimming (`trim = 0.999`) where at most 1% of positive weights hit the cap.
   - `"approximate_binding_trim"` — more than 1% of positive weights hit the empirical cap; the reported interval is a fixed-cap plug-in approximation that can undercover. State that label beside every reported confidence interval.
   - `"unavailable"` — report the point estimate only and surface `unavailable_reasons`.
6. **Respect fail-fast degradation gates.** Both `fail_on_degraded_exposure_law` and `fail_on_degraded_nuisance_law` default to `TRUE` across all three workflows (paired with `continue_on_outcome_error = TRUE` in batches). Shared exposure or pre-terminal observation degradation aborts fatally with top-level `degraded_laws` candidate failure diagnostics; outcome-specific nuisance degradation isolates into `fit$status$failed_outcomes`. Never silently pass `allow_degraded = TRUE` to `margotrs_effects()` or `margotrs_eif()` without investigating why non-intercept candidates failed.
7. **Keep checkpoints and law stores isolated per engine version.** Law store v3 (`laws/v3/`) and outcome checkpoints bind the engine build stamp and configuration digest. Start a fresh directory after upgrading `margot-rs`, or clean obsolete files with `margotrs_prune_law_store(dir, stale_builds = TRUE, dry_run = TRUE)` before pruning.
8. **Respect directory layout rules.** In CLI `run-batch`, `--law-store-dir` may match `--checkpoint-dir` or sit in any separate non-nested directory (for example, a sibling directory). In CLI `run` / `positivity` and R `margotrs_lmtp_positivity()`, pass either one or the same path rather than two distinct directories; in R `margotrs_lmtp_paired()` and `margotrs_lmtp_policy_mean()`, `law_store_dir` must not nest with any per-policy `checkpoint_dir/<policy>` subdirectory (a distinct sibling directory is the clearest layout). Keep both paths under exclusive write control.

## 4. Canonical R workflow (`margotrs 0.10.0`)

```r
library(margotrs)

# 1. outcome-free cohort spec & learner bundle (zero-copy; shared across all verbs)
#    (use margotrs_lmtp_nested_spec() for stacked person-trial designs, or
#     exposure_type = "continuous" for deterministic continuous-exposure LMTPs)
spec <- margotrs_lmtp_spec(
  data = blind_df, id = "pid",
  exposures = c("a1", "a2", "a3"), exposure_domain = 0:3,
  baseline = c("w1", "w2"), time_varying = list("l2", "l3"),
  censoring = c("r2", "r3"),
  weight = "wt", weight_mechanism = "known_baseline_rule",
  weight_dependencies = character(0), cluster = "cluster_id"
)
learners <- margotrs_lmtp_learners(
  preset = "five_fam_xbart", # recommended default; opt-in "six_fam_hal" / "hal" available
  exposure_preset = "exposure_nonlinear",
  observation_preset = "observation_nonlinear"
)
policies <- list(
  shift_up = margotrs_lmtp_policy_shift(1L),
  shift_down = margotrs_lmtp_policy_shift(-1L)
)
law_store <- file.path(study_out, "law_store")

# 2. positivity audit without outcomes (final_mask warms q_T and emits paired leverage)
pos <- margotrs_lmtp_positivity(
  spec = spec, policies = policies, learners = learners,
  folds = 10L, inner_folds = 5L, trim = 0.999,
  trim_scope = "per_occasion_positive", final_mask = "r4",
  seed = 2026L, threads = 10L,
  out_dir = file.path(study_out, "positivity"),
  law_store_dir = law_store
)
print(pos)

# 3. paired multi-outcome, multi-policy estimation (T = 1..64) reusing shared law_store
fit <- margotrs_lmtp_paired(
  spec = spec,
  outcomes = c("y_cont", "y_bin"),
  outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
  policies = policies,
  outcome_data = outcomes_df, # optional separate frame matched 1-to-1 by spec$id
  final_masks = "r4",
  learners = learners,
  folds = 10L, inner_folds = 5L, trim = 0.999,
  trim_scope = "per_occasion_positive",
  inference = "interval_required",
  report_detail = "eif",
  seed = 2026L, threads = 10L,
  out_dir = file.path(study_out, "paired"),
  law_store_dir = law_store
)

# 4. reopen losslessly from disk, inspect diagnostics, tidy effects, contrasts & lazy EIF
fit  <- margotrs_read(file.path(study_out, "paired"))
diag <- margotrs_diagnostics(fit)
eff  <- margotrs_effects(fit)
ctr  <- margotrs_contrast(fit, policy = "shift_up", reference = "shift_down", scale = "difference")
eif  <- margotrs_eif(fit, outcome = "y_cont", policy = "shift_up", arm = "shift")

# 5. T = 1 censoring-only AIPW with retained stage predictions (no dummy exposure needed)
co_spec <- margotrs_lmtp_spec(
  data = cohort_df, id = "pid", exposures = NULL,
  baseline = c("w1", "w2"), weight = "wt",
  weight_mechanism = "known_baseline_rule",
  weight_dependencies = character(0), cluster = "cluster_id"
)
co_fit <- margotrs_lmtp_policy_mean(
  spec = co_spec, outcomes = "y_cont", outcome_kinds = "continuous",
  learners = learners, folds = 10L, inner_folds = 5L, trim = 0.999,
  report_detail = "full", retain_stage_predictions = TRUE,
  seed = 2026L, threads = 10L,
  out_dir = file.path(study_out, "censoring_only")
)
sp <- margotrs_stage_predictions(co_fit, outcome = "y_cont")
# two-policy single-arm contrast: margotrs_contrast(sa_a, ref = sa_b, scale = "difference")

# 6. discrete-time survival & competing-risks LMTP (tau = 1..64; trim_scope defaults to "per_occasion_positive")
#    (for censoring-only survival with exposures = NULL, omit exposure_domain and policy and use margotrs_effects() / arm = "policy"; see site/survival.qmd)
surv_spec <- margotrs_lmtp_survival_spec(
  data = surv_df, id = "pid",
  events = c("y1", "y2", "y3", "y4"),
  competing = c("d1", "d2", "d3", "d4"), # omit for single-event survival + RMST
  exposures = c("a1", "a2", "a3", "a4"), exposure_domain = 0:3,
  baseline = c("w1", "w2"), time_varying = list("l2", "l3", "l4"),
  censoring = c("r2", "r3", "r4", "r5"),
  weight = "wt", weight_mechanism = "known_baseline_rule",
  weight_dependencies = "w1", cluster = "cluster_id"
)
surv_fit <- margotrs_lmtp_survival(
  spec = surv_spec, policy = margotrs_lmtp_policy_shift(1L),
  reference = NULL, # pass a second margotrs_lmtp_policy_*() to contrast two non-natural survival regimes
  horizons = 1:4, learners = learners, folds = 5L, inner_folds = 3L,
  trim = 0.999, report_detail = "eif", seed = 2026L, threads = 4L,
  out_dir = file.path(study_out, "survival")
)
margotrs_contrast(surv_fit, scale = "event_free_ratio") # use "survival_ratio" when competing = NULL
surv_fit$restricted_time                                # RMTL (plus RMST when competing = NULL)
surv_eif <- margotrs_eif(surv_fit, horizon = 4L, arm = "shifted")

# 7. baseline policy heterogeneity (prespecified CATE + held-out targeting/policy value; see site/heterogeneity.qmd)
#    Use a fit with report_detail = "scores" (and trim = 1.0, or pass allow_trimmed = TRUE on margotrs_scores()).
het_fit <- margotrs_lmtp_paired(
  spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
  policies = policies["shift_up"], outcome_data = outcomes_df,
  final_masks = "r4", learners = learners, folds = 10L, inner_folds = 5L,
  trim = 1.0, report_detail = "scores", seed = 2026L, threads = 10L,
  out_dir = file.path(study_out, "het_scores"), law_store_dir = law_store
)
sc   <- margotrs_scores(het_fit, outcome = "y_cont", policy = "shift_up")
sg   <- margotrs_subgroups(sc, blind_df, group = "baseline_group", id = "pid", weight = "wt", cluster = "cluster_id")
cv   <- margotrs_curve(sc, blind_df, modifier = "w1", at = seq(-2, 2, by = 0.25),
                       basis = "ns", knots = c(-0.5, 0.5), boundary_knots = c(-2, 2),
                       id = "pid", weight = "wt", cluster = "cluster_id")
plot(sg); plot(cv) # lean base-R diagnostic plots with pointwise CIs and simultaneous sup-t bands
# For learned scores/rules, split clusters with margotrs_split_clusters(), run two INDEPENDENT engine fits,
# freeze dev predictions/rules, and evaluate with margotrs_targeting() + margotrs_policy_value() + plot().

# 7. optional lmtp / ife adapters (requires Suggests packages ife for margotrs_as_lmtp(),
#    lmtp for lmtp::lmtp_contrast())
# lmtp_up <- margotrs_as_lmtp(fit, outcome = "y_cont", policy = "shift_up", arm = "shift")
# ctr_obj <- margotrs_as_lmtp_contrast(fit, scale = "difference", outcome = "y_cont", policy = "shift_up")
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

# stream-inspect summary or eif projection and export aggregate csv tables
margot-rs inspect "$WORK/report.json" --format json
margot-rs inspect "$WORK/report.json" --format json --include-eif --outcome=y_cont > "$WORK/eif_y_cont.json"
margot-rs export "$WORK/report.json" --out-dir "$WORK/tables"

# full-detail schema-v2 single-arm batch (with policy and config.retain_stage_predictions = true)
# followed by single-outcome streaming stage-prediction extraction
margot-rs run-batch single_arm_batch.json \
  --threads 10 \
  --report-detail full \
  --law-store-dir "$WORK/law_store" \
  --out "$WORK/stage-report.json"
margot-rs inspect "$WORK/stage-report.json" --format json --include-stage-predictions --outcome=y_cont > "$WORK/stage_y_cont.json"

# run discrete-time survival and competing-risks LMTP estimation
margot-rs run-survival survival_request.json \
  --threads 10 \
  --report-detail eif \
  --out "$WORK/survival-report.json"
margot-rs inspect "$WORK/survival-report.json" --format json

# clean obsolete law-store files after an engine upgrade
margot-rs prune-law-store "$WORK/law_store" --stale-builds --dry-run
margot-rs prune-law-store "$WORK/law_store" --stale-builds
```

## 6. Exit codes, partial batches, and crash recovery

| Exit code | Meaning | Action |
|---|---|---|
| `0` | Completed cleanly | Inspect diagnostics and `interval_status` before reporting. |
| `2` | Invalid request, schema error, degraded-law gate, all batch outcomes failed (`AllBatchOutcomesFailed`), checkpoint mismatch, or fatal worker error | Inspect structured JSON `error` (and top-level `degraded_laws`, emitted whenever the fatal error carries non-empty degradation records such as degradation gates or `AllBatchOutcomesFailed` with degraded outcomes) before retrying. |
| `3` | Partial batch under `run-batch --continue-on-outcome-error` (`status = "partial"`) | `run-batch` writes a valid partial `report.json` (run `margot-rs export` for CSVs; `margotrs` exports automatically); inspect `failed_outcomes` (including `degraded_laws` when `stage = "degraded_nuisance"`), repair failing endpoints, and re-run with the same `--checkpoint-dir` (plus `--overwrite` or a fresh `--out` path) to retry only failed outcomes. |

- **Thread-invariant resume:** You may change `--threads` when resuming a batch from `--checkpoint-dir`. With `record_timings = false` (the `v0.5.0` R default), resumed reports are byte-identical across thread counts, and toggling `fail_on_degraded_*_law` preserves checkpoint compatibility digests while enforcing the current run's gates on restore.
- **Interrupted R recovery guard:** When an R client process dies mid-run, the next call on the same host and `out_dir` that passes preflight automatically recovers stale `.margot-run.lock` / `.margot-client.lock` files; if any prior outputs (`manifest.json`, `report.json`, CSVs, or completed policy subdirectories) already exist or were restored in `out_dir`, a retry with `overwrite = FALSE` stops with `output exists`, so pass `overwrite = TRUE` (with `checkpoint_dir` and `law_store_dir` to reuse completed work) or write to a fresh `out_dir`. When a recovery process itself dies mid-rollback, a sibling `.margot-run.lock.recovering` or `.margot-client.lock.recovering` guard file remains to block concurrent writes—confirm on the recorded host that the PID recorded in that file is no longer running, remove that file, and retry.
