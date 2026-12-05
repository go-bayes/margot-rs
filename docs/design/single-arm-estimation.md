# Single-arm estimation (schema version 2)

## Scope

In addition to paired two-arm policy comparisons (`natural` vs `shift`), `margot-rs` supports single-arm sequentially doubly robust (SDR) estimation under schema version 2 (`schema_version = 2`) across $T \in [1, 64]$ exposure or observation occasions.

Single-arm mode covers:

- Single-outcome runs (`margot-rs run`) and checkpointed, streaming outcome-wide batches (`margot-rs run-batch`, including one-outcome batches, `--law-store-dir`, `--continue-on-outcome-error`, and `--preflight-failures-json`).
- One-occasion estimation ($T = 1$) and censoring-only sequential reconstruction using an identity map on a one-level constant exposure domain (`exposure_domain = [0]`, `policy = [0]`, `skip_identity_exposure_laws = true`, empty `exposure` library, and omitted or empty `stage_one`).
- All schema-v2 policy representations: shared or by-occasion deterministic maps, tagged deterministic maps, row-stochastic transition kernels, and risk-ratio incremental propensity score interventions (`risk_ratio_ipsi`).
- Optional held-out `stage_predictions` (`config.retain_stage_predictions = true`, `report_detail = "full"` only), recording per-participant, per-occasion `{ observed, assigned }` stage predictions alongside `outer_membership` and `policy.augmented_outcome`.
- All three report detail modes (`full`, `compact`, `eif`), explicit `trim` in $(0, 1]$, participant and cluster sampling, baseline population weights, continuous and binary terminal outcomes, `margot-rs inspect` (`--format text`, `--format json`, `--include-eif`, `--include-stage-predictions`, `--outcome=NAME`), `margot-rs export` (keeping the four-CSV layout with `estimand = "policy"`, `arm = "policy"`, and `phase = "sdr"`), and the `margotrs` R client (`margot_rs_prepare_multi_wave_input(..., policy = ...)`, `margot_rs_prepare_multi_wave_batch_input(..., policy = ...)`, `margot_rs_read_stage_predictions()`, `margot_rs_contrast(fit_a, ref = fit_b)`, and `margot_rs_as_lmtp()`).

Schema version 1 remains paired-only; supplying `policy` with `schema_version = 1` fails closed.

## Mathematical contract

For a single longitudinal treatment regime $d = (d_1, \dots, d_T)$ over $T \in [1, 64]$ occasions, the target causal estimand is the baseline-weighted average terminal outcome under regime $d$ and continued observation $\bar R = 1$:

$$
\theta_d = \frac{E_P\{w(W)\, Y^{d, \bar R = 1}\}}{E_P\{w(W)\}},
$$

where $W$ denotes the baseline covariates. Nuisance fitting, step-factor construction, pooled quantile trimming (`trim` in $(0, 1]$), backward SDR recursion, finite-unit variance estimation, `unit_d` influence functions, and interval gating follow the schema-v2 contract restricted to the single canonical arm `"policy"`:

- At $T = 1$, no earlier outcome regression exists (`nesting_depth_limit` must be `0`, `stage_one` may be omitted or empty, training-side factor windows and caps are skipped, and `training_factors` is empty). The recursion reduces to the one-step *augmented inverse probability weighting (AIPW)* estimator $\hat\phi_i^d = m_{1i}^d + h_{1i}(Y_i - m_{1i}^{\mathrm{obs}})$ when $R_{2i} = 1$ and $h_{1i} > 0$, and $\hat\phi_i^d = m_{1i}^d$ otherwise, where $m_{1i}^d = \sum_a d_1(a \mid A_{1i}, W_i)\, \hat Q_1(W_i, a)$ is the held-out outcome regression averaged over the policy, $m_{1i}^{\mathrm{obs}} = \hat Q_1(W_i, A_{1i})$ is the held-out regression at the observed exposure, and $h_{1i}$ is the trimmed step factor (the product of the exposure density ratio and $R_{2i} / \hat q_1(W_i, A_{1i})$).
- No contrast, arm covariance, or ratio is defined (`request_risk_ratio = true` is rejected). For binary terminal outcomes, raw finite-sample estimates and Wald intervals are retained unprojected, with `estimate_out_of_range = true` marked whenever $\hat\theta_d \notin [0, 1]$.

## Wire and R interface

- **Inputs:** Supply `policy` (mutually exclusive with `natural` and `shift`) with `schema_version = 2`. Hybrid or incomplete arm specifications fail closed at CLI peek and R preparation.
- **Reports:** Emit `"estimation_mode": "single_arm"` on both single-outcome reports and batch envelopes (plus every child outcome), using `policy_image`, `policy_factors`, `policy`, optional `timings.sdr_seconds` (when `record_timings = true`), optional `estimate_out_of_range`, and optional `stage_predictions` (full detail only, never exported to aggregate CSVs).
- **Checkpoints:** Batch checkpoints key on `("single_arm", policy)` and include `retain_stage_predictions` in the checkpoint config digest so paired/single-arm directories and stage-prediction toggles never collide.
