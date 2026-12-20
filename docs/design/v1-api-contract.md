# `margot-rs` v1.0.0 Frozen API & Schema Contract

This document defines the stable public contract for the `margot-rs` command-line executable, on-disk JSON and binary wire formats, exported CSV tables, `manifest.json` run records, and the zero-FFI `margotrs` R package entering the `v1.x` series.

## 1. Semantic versioning & compatibility rules (`v1.x`)

1. **No breaking changes within `v1.x`:** Existing CLI subcommands, flag names, exit codes, JSON request fields, report fields, CSV column names, exported R function names, required argument positions, and return-object column names remain backward-compatible across all `1.x` minor and patch releases.
2. **Additive evolution only:** Minor releases (`1.1.0`, `1.2.0`, ...) may add optional JSON fields (with backward-compatible defaults), new CSV columns behind opt-in features, additive columns to R summary `data.frame` outputs, new learner presets, new policy constructors, new CLI flags, or new exported R functions.
3. **Engine-client handshake:** `margotrs` queries `margot-rs --version` and enforces a minimum compatible engine version (`>= 0.10.0` on the `0.10.0.9000` pre-release client, advancing to `>= 1.0.0` at release; exposed via `compatible` in `margotrs_version()`). Release builds also expose `margot-rs --source-digest` (`margotrs_version(include_source_digest = TRUE)`) for provenance verification alongside release `SHA256SUMS.txt` checksums.
4. **Safety and dependency boundaries:** All five workspace crates (`margot-core`, `margot-data`, `margot-learners`, `margot-sdr`, `margot-engine`) enforce `#![forbid(unsafe_code)]`, zero FFI, and `NeedsCompilation: no` in `r/margotrs/`.

---

## 2. CLI contract (`margot-rs`)

### 2.1 Global flags

- `--version`: prints `margot-rs <semver> (schema <u32>)` to stdout and exits `0`.
- `--source-digest`: prints the SHA-256 digest of the Rust source tree and manifests to stdout and exits `0`.
- `--help`: prints command usage to stdout and exits `0`.

### 2.2 Subcommands

Input paths accept `-` to stream JSON from stdin (except `prune-law-store`, which takes a directory path). JSON-emitting commands write to stdout unless `--out FILE` is supplied (`--overwrite` required to replace an existing file).

| Subcommand | Input schema(s) | Main flags |
|---|---|---|
| `plan` | Plan request (`schema_version` `1` or `2`) | `--out FILE`, `--overwrite` |
| `positivity` | Positivity request (`schema_version: 1`, `1 <= T <= 64`, discrete or continuous) | `--threads N`, `--law-store-dir DIR`, `--checkpoint-dir DIR`, `--report-detail compact\|full`, `--out FILE`, `--overwrite` |
| `run` | Paired `v1` (`T = 2`), paired `v2` (`1 <= T <= 64`), or single-arm `v2` (`1 <= T <= 64`) | `--threads N`, `--report-detail full\|compact\|eif\|scores`, `--checkpoint-dir DIR`, `--law-store-dir DIR` (`v2`), `--out FILE`, `--overwrite` |
| `run-batch` | Batch paired `v1`, batch paired `v2`, or batch single-arm `v2` | `--threads N`, `--report-detail full\|compact\|eif\|scores`, `--checkpoint-dir DIR`, `--law-store-dir DIR` (`v2`), `--continue-on-outcome-error` (`v2`), `--preflight-failures-json FILE` (`v2`), `--out FILE`, `--overwrite` |
| `run-survival` | Survival request (`schema_version: 1`, `1 <= tau <= 64`, paired or single-arm, optional competing risks, `0 <= T_A <= tau`) | `--threads N`, `--report-detail full\|compact\|eif\|scores`, `--out FILE`, `--overwrite` |
| `inspect` | Any plan, positivity, run, batch, or survival `report.json` | `--format text\|json`, `--include-eif`, `--include-stage-predictions`, `--include-scores`, `--outcome=NAME` |
| `export` | Any positivity, run, or batch `report.json` (rejects plan and survival reports) | `--out-dir DIR` (required), `--overwrite` |
| `prune-law-store` | Law store directory path | `--dry-run`, `--stale-builds`, `--out FILE`, `--overwrite` |

### 2.3 Exit codes

| Code | Contract |
|---:|---|
| `0` | Command succeeded (`status = "completed"` on run/batch/survival reports). |
| `2` | Fatal error: invalid request, schema mismatch, degraded-law gate, `AllBatchOutcomesFailed`, checkpoint incompatibility, or worker failure. Emits structured JSON on stderr/stdout with `error` (and top-level `degraded_laws` whenever non-empty). |
| `3` | Partial batch completion under `run-batch --continue-on-outcome-error` (`status = "partial"`). Writes a valid partial `report.json` and lists failed endpoints in `failed_outcomes`. |

---

## 3. On-disk wire, cache, checkpoint, and export schemas

### 3.1 Request & report schemas

- **LMTP runs & batches:** `schema_version = 1` (legacy two-occasion paired) and `schema_version = 2` (general `1 <= T <= 64`, discrete or continuous, paired or single-arm with `estimation_mode = "single_arm"`).
- **Positivity audits:** `schema_version = 1`, `report_type = "positivity"`, optional `final_mask` for terminal $q_T$ retention adjustment and paired contrast-weight leverage (`paired_top_1pct_d2_share`, `paired_max_unit_d2_share`, `paired_n_var`).
- **Survival & competing risks:** `schema_version = 1`, `estimation_mode = "survival_paired"` or `"survival_single_arm"`. `margot-rs inspect --format json` adds `"report_type": "survival"` in summary projections and supports `--include-eif` and `--include-scores` in constant streaming memory.
- **Report detail tiers (`--report-detail`):**
  - `"compact"`: summary tables and diagnostics only (no per-unit payloads).
  - `"eif"`: adds centred unit-level influence functions (`unit_d`) for lazy contrasts and `lmtp`/`ife` conversion. Default for `margotrs_lmtp_paired()`, `margotrs_lmtp_policy_mean()`, and `margotrs_lmtp_survival()`.
  - `"scores"`: adds `unit_d`, participant-level augmented scores (`augmented_outcome`), and `outer_membership` for baseline policy heterogeneity.
  - `"full"`: retains all fold-level nuisance fits and validation predictions (required for `retain_stage_predictions = TRUE`). Default for low-level CLI `run`, `run-batch`, and `run-survival` when omitted.

### 3.2 Reusable law store & checkpoints

- **Law store (`--law-store-dir`):** Binary frames stored under `laws/v3/law_<key>.bin` (`LAW_STORE_SCHEMA = 3`), keyed by engine build fingerprint, cohort digest, fold digest, occasion, covariate design, and learner library. Corrupt or mismatched frames are ignored safely; `prune-law-store` cleans legacy pre-v3 and stale-build entries.
- **Checkpoints (`--checkpoint-dir`):** `CHECKPOINT_SCHEMA = 3`, validated against cohort, fold, policy, and configuration digests before resuming.

### 3.3 Exported CSV tables (`margot-rs export`)

- **LMTP run / batch reports** (4 files; batches prepend an `outcome` column sorted lexicographically):
  - `estimates.csv`
  - `support.csv`
  - `learning.csv`
  - `timings.csv` (header-only when `record_timings = false`; batches append `__batch__` summary rows)
- **Positivity reports** (5 files):
  - `policies.csv` (includes `trim_scope` and scoped preview columns when `trim_scope` is active)
  - `support.csv` (includes per-occasion cap columns when `trim_scope` is active)
  - `exposure_levels.csv`
  - `learning.csv`
  - `timings.csv`
- **Privacy rule:** Exported CSV tables never contain participant or cluster identifiers.

### 3.4 R client `manifest.json`

Every `margotrs` workflow writes an atomic `manifest.json` into `out_dir` as its final commit point:

- `contract_version`: `"1.0.0"`
- `kind`: `"lmtp_positivity"`, `"lmtp_paired"`, `"lmtp_policy_mean"`, or `"lmtp_survival"`
- `run_id`: unique run identifier verified on disk before lazy EIF or score reads
- `metadata`: `engine_version`, `package_version`, `seed`, `outer_folds`, `inner_folds`, `learner_presets`, `trim`, `trim_scope`, `cohort_digest`, `fold_digest`, `cohort_design_digest`, and workflow-specific policy/horizon labels (including canonical data-independent `policy_definition` / `reference_definition` strings for both end-of-follow-up and survival fits).

---

## 4. Frozen R package API (`margotrs`, 37 exports + 8 `plot()` methods)

### 4.1 Default learner preset & parameter ordering

1. **Default outcome preset:** `margotrs_lmtp_learners()` defaults to `preset = "five_fam_xbart"`, `exposure_preset = "exposure_nonlinear"`, `observation_preset = "observation_nonlinear"`, and `density_ratio_preset = "density_ratio_nonlinear"`.
2. **Consistent argument ordering across all four workflow entry points:**
   - `trim_scope` immediately follows `trim` in `margotrs_lmtp_positivity()`, `margotrs_lmtp_paired()`, `margotrs_lmtp_policy_mean()`, and `margotrs_lmtp_survival()`.
   - `final_mask` immediately follows `policies` in `margotrs_lmtp_positivity()` (matching `final_masks` after `policies` in `margotrs_lmtp_paired()` and `margotrs_lmtp_policy_mean()`).
   - `trim_scope` defaults to `"pooled_all"` for end-of-follow-up LMTP workflows (matching CRAN `lmtp`; when a share $z$ of factors are structural zeros, the effective cap sits at the $(\text{trim} - z)/(1 - z)$ quantile of positive factors) and `"per_occasion_positive"` for `margotrs_lmtp_survival()` (computing a separate cap over strictly positive step factors at each interval).
   - `seed` accepts any non-negative finite integer in `[0, 2^53 - 1]` across all workflows, including survival.

### 4.2 Complete exported surface

| Category | Exports |
|---|---|
| Setup & binary (8) | `margotrs_install_engine`, `margotrs_version`, `margotrs_prune_law_store`, `margotrs_lmtp_spec`, `margotrs_lmtp_nested_spec`, `margotrs_lmtp_survival_spec`, `margotrs_lmtp_learners`, `margotrs_library` |
| Policies (9) | `margotrs_lmtp_policy_shift`, `margotrs_lmtp_policy_static`, `margotrs_lmtp_policy_map`, `margotrs_lmtp_policy_kernel`, `margotrs_lmtp_policy_risk_ratio_ipsi`, `margotrs_lmtp_policy_natural`, `margotrs_lmtp_policy_shift_continuous`, `margotrs_lmtp_policy_threshold`, `margotrs_lmtp_policy_fn` |
| Workflows (4) | `margotrs_lmtp_positivity`, `margotrs_lmtp_paired`, `margotrs_lmtp_policy_mean`, `margotrs_lmtp_survival` |
| Accessors (6) | `margotrs_read`, `margotrs_effects`, `margotrs_contrast`, `margotrs_diagnostics`, `margotrs_eif`, `margotrs_stage_predictions` |
| Heterogeneity (8) | `margotrs_scores`, `margotrs_split_clusters`, `margotrs_subgroups`, `margotrs_curve`, `margotrs_targeting`, `margotrs_policy_value`, `margotrs_tree_evaluate`, `margotrs_plot_policy_tree` |
| Adapters (2) | `margotrs_as_lmtp`, `margotrs_as_lmtp_contrast` |
| Base-R `plot()` S3 methods (8) | `plot.margotrs_positivity`, `plot.margotrs_fit`, `plot.margotrs_lmtp_survival_fit`, `plot.margotrs_subgroups`, `plot.margotrs_curve`, `plot.margotrs_targeting`, `plot.margotrs_policy_value`, `plot.margotrs_tree_eval` |

### 4.3 Unified estimation and EIF return contracts

1. **Ordinary LMTP effects and contrasts (`margotrs_effects()`, `margotrs_contrast()`):** 23-column tidy `data.frame` containing `outcome`, `outcome_kind`, `policy`, `reference`, `estimand`, `scale`, `policy_point`, `reference_point`, `estimate`, `std_error`, `se_scale`, `conf_level`, `ci_low`, `ci_high`, `null_value`, `p_value`, `interval_status`, `unavailable_reasons`, `trim`, `degraded_exposure_laws`, `degraded_nuisance_laws`, `independent_units`, `source`.
2. **Survival estimates (`fit$estimates`, `margotrs_effects(surv_fit)`, `margotrs_contrast(surv_fit)`):** Horizon-indexed tidy `data.frame` unified with the LMTP uncertainty column vocabulary: `horizon`, `policy`, `reference`, `estimand`, `estimate`, `projected`, `std_error`, `se_scale` (`"identity"` for risks/differences, `"log"` for risk/survival/event-free ratios), `conf_level` (fixed at `0.95`), `ci_low`, `ci_high`, `interval_status` (report-level conservative `"approximate_binding_trim"` when any occasion triggers binding trim, or `"unavailable"` when intervals are withheld), `unavailable_reasons`, `out_of_range`. Under competing risks, `event_free` denotes $1 - F_Y(h)$ (one minus the cause-specific cumulative incidence of the primary event, which includes participants who experienced the competing event first).
3. **Survival restricted-time summaries (`fit$restricted_time`):** `summary`, `convention`, `policy`, `reference`, `estimate`, `std_error`, `se_scale` (`"identity"`), `conf_level` (`0.95`), `ci_low`, `ci_high`, `interval_status`, `unavailable_reasons`.
4. **Influence functions (`margotrs_eif()`):** Both `margotrs_fit` and `margotrs_lmtp_survival_fit` stream via `margot-rs inspect --format json --include-eif` (filtering to one outcome on batch LMTP reports; on survival reports Rust streams the projection while R parses the projected horizon payload before selecting one horizon) and return a `"margotrs_eif"` S3 object with atomic `eif`, character `id`, `weights`, `point`, `std_error`, `representation` (`"unit_d"`, or `"participant_d"` for legacy reports), `sampling_unit`, `independent_units`, `trim`, `trim_scope`, `interval_status`, `cohort_digest`, `fold_digest`, `partial_batch`, and scalar `fit_signature` (plus `horizon` for survival fits). For survival fits, `eif` is always the **unprojected cumulative-incidence** $F(h)$ influence function (opposite in sign to survival probability $1 - F(h)$ returned by `lmtp::lmtp_survival()`). Survival `"margotrs_eif"` objects convert directly via `margotrs_as_lmtp(eif)`.
5. **Fail-closed boundaries:** Partial or degraded fits are refused by default across `margotrs_effects()`, `margotrs_contrast()`, `margotrs_eif()`, and `margotrs_as_lmtp()` (`allow_partial = FALSE`, `allow_degraded = FALSE`); trimmed scores are refused by `margotrs_scores()` unless `allow_trimmed = TRUE`; survival S3 accessors reject unexpected `...` arguments (such as `ref`, `conf_level`, or `estimand`) instead of silently ignoring them; and survival fits passed directly to unsupported single-endpoint helpers (`margotrs_as_lmtp()`, `margotrs_as_lmtp_contrast()`, `margotrs_stage_predictions()`, or cross-fit `margotrs_contrast(lmtp_fit, ref = surv_fit)`) fail closed with actionable messages.
