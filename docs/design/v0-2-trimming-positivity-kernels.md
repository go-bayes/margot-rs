# Trimming, outcome-free positivity, policy kernels and v2 checkpoints

This note specifies the `v0.2` design for `margot-rs` across four areas: configurable trimming of joint step factors with labelled confidence intervals, a dedicated outcome-free positivity command, unified exogenous policy kernels (including risk-ratio keep-or-set incremental interventions) and persistent schema-v2 checkpoints for shared nuisance laws.

All extensions retain the workspace constraints: Rust edition 2021, `#![forbid(unsafe_code)]`, zero foreign-function bindings, only the 21 locked `crates.io` dependencies already in `Cargo.lock` and a pure-R `r/margotrs` package (`NeedsCompilation: no`).

## 1. Configurable trimming and labelled intervals

Let $T$ be the number of exposure occasions, $R_t \in \{0,1\}$ indicate whether a participant remains under observation at occasion $t$, $H_t$ denote the declared history before exposure $A_t$ and $Y$ denote the terminal outcome. At each occasion $t \in \{1,\dots,T\}$, let $g_t(a \mid H_t)$ be the conditional exposure mass and $q_t(H_t, A_t) = \Pr(R_{t+1}=1 \mid H_t, A_t, R_t=1)$ be the conditional observation probability. For a policy $d$, let $r_t$ be the exposure weight ratio and $J_t = \mathbf{1}(R_{t+1}=1)\,r_t / q_t$ be the raw joint step factor, with $J_t = 0$ on censored or unreached transitions.

Replace the binary `profile` option with a numeric parameter `trim` in $(0, 1]$:

- **Rust JSON contract:** every new configuration must declare `trim`, and every report and digest echoes the active value. Retain `"uncapped_reference"` (`trim = 1.0`) and `"pooled_quantile99"` (`trim = 0.99`) as deprecated aliases during alpha releases, rejecting inputs where `profile` and `trim` disagree.
- **R client default:** new `margotrs` helpers default to `trim = 0.999` (matching the upstream `lmtp` default), while accepting any value in $(0, 1]$ such as `0.99` or `1.0`. Setting `trim = 1.0` skips quantile trimming altogether.
- **Pooling rule:** compute the type-7 `trim` quantile once across individual joint step factors $J_t$, using partition-local training thresholds and held-out pooling across all $T$ occasions (including structural and post-censoring zeros). Keep cumulative products as reported summaries rather than adding a cumulative trimming mode.

Under a binding threshold $c$, define the trimmed step factor $J_t^c = \min(J_t, c)$. Trimming trades bias for variance in the sequentially doubly robust (SDR) estimator: when outcome regressions are misspecified, a binding threshold breaks one-step orthogonal cancellation and can leave first-order bias that persists as sample size grows. Withholding intervals altogether leaves applied reporting tables without any measure of sampling uncertainty. Instead, `margot-rs` reports approximate Wald confidence intervals from the regularised influence scores whenever sampling-unit and weight-mechanism requirements hold, paired with explicit labels and weight summaries:

- **Explicit regularisation label:** mark every trimmed estimate with `regularisation_status = "trimmed"`. The plug-in Wald interval holds the fitted nuisance functions and empirical cap thresholds fixed. Regularisation bias remains unquantified.
- **Primary compact summaries (arm by occasion):** report the threshold $c$, the share of positive step factors strictly above $c$ and `retained_factor_mass_fraction` ($\sum J_t^c / \sum J_t$) separately for each arm and occasion so heavy mass loss at a late wave cannot hide inside a pooled figure. For example, if a binding threshold lifts effective sample size at the final wave while retaining less than 10% of the raw factor sum, the arm-by-occasion summary exposes that loss immediately. Also report the largest cumulative weight (unweighted and baseline-weighted) and the share of paired contrast variance driven by the top 1% of independent units (aggregated by cluster when clustered).
- **Supplemental zero-refit shift summary:** let $\rho_t = \prod_{s=1}^t J_s$ and $\rho_t^c = \prod_{s=1}^t J_s^c$ denote the untrimmed and trimmed cumulative factors through occasion $t$, and let $\bar m_t$ denote the cross-fitted sequential regressions from the trimmed fit (with $\bar m_{T+1} = Y$ and policy pushforward $\bar m_t^d$). Under true nuisance ratios, the multi-wave SDR score telescopes for arbitrary fixed functions $\bar m_t$, giving the identity
  $$\theta - \theta_c = \sum_{t=1}^T \mathbb{E}\!\left[(\rho_t - \rho_t^c)(\bar m_{t+1}^d - \bar m_t)\right].$$
  Evaluating this total difference on held-out predictions needs zero refits. Report `untrimmed_correction_shift` as a total-only supplemental quantity paired with its own plug-in standard error. The standard error holds fitted nuisance functions and empirical cap thresholds fixed. The reported point estimate remains the trimmed estimate.

## 2. Dedicated outcome-free positivity command

Add a dedicated `margot-rs positivity` subcommand and pure-R helpers (`margot_rs_prepare_positivity_input()` and `margot_rs_positivity()`) so investigators can evaluate practical exposure support across candidate policies before accessing outcomes:

- **Outcome-blind input boundary:** introduce an outcome-free `ExposureCohort` in `margot-data` covering $T \in [1, 64]$ exposure occasions. Reject `outcome`, `outcome_kind`, terminal mask $R_{T+1}$, `terminal` libraries and `stage_one` libraries at parse time with `#[serde(deny_unknown_fields)]`. Exclude any wave-$(T+1)$ retention proxy so pre-outcome policy appraisal stays strictly blind to terminal outcomes.
- **Explicit tagged observation masks:** in Rust JSON, represent pre-terminal masks $R_1,\dots,R_T$ with a required tagged field: either `{"kind": "complete"}` (verified against complete exposures and histories) or `{"kind": "explicit", "masks": [...]}` (enforcing $R_1 = 1$ and monotone $R_{t+1} \le R_t$). In R, permit explicit complete-case opt-in while raising an error if any exposure or history value is missing. Fitting pre-terminal observation laws $q_1,\dots,q_{T-1}$ is optional and requires explicit masks with $T \ge 2$.
- **Fit once, score many policies:** fit outer cross-fitted exposure laws $g_1,\dots,g_T$ (and optional $q_1,\dots,q_{T-1}$) once, then score every named policy in `policies` on those held-out predictions. Always fit $g_t$ even for an identity policy so propensity calibration and minimum observed masses appear in the report. Print a canonical per-occasion digest of held-out $g_t$ predictions to confirm parity with later estimation runs.
- **Non-failing ratio evaluation and three-way split:** retain strict errors in `run` and `run-batch`, while giving `positivity` a non-failing evaluator that classifies zero predicted mass and finishes scoring every policy. Split reached rows by arm and occasion into three disjoint groups:
  1. **Structural zeros:** the policy assigns zero mass to the observed level (counted separately and excluded from ratio tails).
  2. **Mechanical kernel branches:** the exposure ratio equals a known constant fixed by the policy kernel (counted separately so expected downweighting constants do not trigger lower-tail alarms).
  3. **Estimated positive ratios:** report upper-tail shares (`> 10`), lower-tail shares (`< 0.1`), type-7 quantiles (`p50`, `p90`, `p95`, `p99`, `max`), weighted mean ratio ($\mathbb{E}[r_t \mid H_t] = 1$ under full support), minimum positive observed mass, calibration bins and baseline-weighted plus cluster-level Kish effective sample size relative to baseline effective sample size.
- **All-destination support and objective blocking flags:** inspect every destination level $a'$ that a policy demands from histories with positive fitted mass, rather than checking observed exposures alone. Emit descriptive summaries alongside objective blocking flags only (non-finite ratio, zero fitted mass at a demanded destination, unseen shifted level in an outer training fold or empty risk set). Default to `--report-detail compact` (aggregates only), with per-participant `full` output opt-in.

## 3. Unified exogenous policy kernels and risk-ratio IPSI

Represent every discrete exogenous policy internally as a fixed row-stochastic transition matrix $K_t(a' \mid a)$ over the ordered `exposure_domain`, accessed through a per-row interface `kernel(row, wave)` (retaining sparse fast paths for one-hot deterministic maps):

- **Natural course:** identity matrix $K_t = I$.
- **Static and deterministic shifts:** one-hot rows mapping each level $a$ to its assigned destination $d_t(a)$.
- **Risk-ratio keep-or-set IPSI (`RiskRatioIpsi { treated_level, delta }`):** for binary exposures with finite $\delta > 0$, an up-shift ($\delta > 1$) keeps the natural exposure with probability $1/\delta$ and otherwise assigns `treated_level`, shifting prevalence from $e_t$ to $1 - (1 - e_t)/\delta$. For example, with $\delta = 2$ and natural prevalence $0.10$, half of untreated histories switch to treated and the shifted prevalence rises to $0.55$. A down-shift ($\delta \le 1$) keeps the natural exposure with probability $\delta$ and otherwise assigns the untreated level, shifting prevalence to $\delta e_t$.

Apply the same kernel $K_t$ in both halves of SDR:

1. **Exposure ratio numerator:** $g_t^d(a' \mid H_t) = \sum_a K_t(a' \mid a)\,g_t(a \mid H_t)$, giving $r_t = g_t^d(A_t \mid H_t) / g_t(A_t \mid H_t)$.
2. **Outcome-regression pushforward:** at every backward occasion (including nested training targets), evaluate $m_t(H_t, a')$ at discrete destination levels with $K_t(a' \mid A_t) > 0$ and form the expectation $m_t^d(H_t, A_t) = \sum_{a'} K_t(a' \mid A_t)\,m_t(H_t, a')$. Learners always receive valid discrete exposure levels, never fractional values.

Because $K_t$ is fixed and independent of the unknown data-generating law $P$, this family satisfies the fixed-policy efficiency theory of Díaz, Williams, Hoffman and Schenck (2023, *Journal of the American Statistical Association* 118(542): 846–857, Theorem 2) and retains the existing SDR efficient influence function and sequential double robustness without Monte Carlo draw noise or seed-freezing overhead. By contrast, odds-multiplier interventions that depend on the unknown propensity $g_t$ (such as Kennedy 2019; Díaz et al. 2023, Example 3) fall outside this fixed-kernel framework and are excluded by construction.

Unlike odds-multiplier interventions, risk-ratio keep-or-set policies retain structural positivity requirements: upward shifts ($\delta > 1$) require positive treated support ($e_t > 0$) and downward shifts ($\delta < 1$) require positive untreated support ($e_t < 1$). Both `positivity` and estimation reports inspect direction-specific destination support, isolate the mechanical $1/\delta$ or $\delta$ branch from tail summaries and report observed alongside implied shifted prevalence at every occasion. Validate analytical kernel estimates in R against the multi-seed mean of `lmtp::ipsi()` within Monte Carlo error.

Because the engine dispatches through `kernel(row, wave)`, future covariate-dependent deterministic policies (such as subgroup-stratified kernels or history-validated per-row maps depending solely on $H_t$) can be added as new tagged `PolicyInput` variants without altering existing schemas.

## 4. Schema-v2 checkpoint persistence for shared laws

Persist verified shared nuisance laws inside the existing `--checkpoint-dir` rather than adding a separate cache flag, scoped to schema v2 (leaving schema v1 frozen):

- **Canonical participant ordering:** sort both internal fitting order and all cohort and fold digests by canonical `participant_id` order so harmless row permutations (such as joining outcomes in R) leave predictions unchanged and keep saved entries valid.
- **Content-addressed atomic law store:** enable `--checkpoint-dir` on v2 `run`, `run-batch` and `positivity`, writing outer and nested law predictions atomically (temporary file then rename, `0o600` permissions, advisory directory locking). Key each entry by build stamp, canonical cohort digest, role, occasion, split path, ordered training and validation IDs, prediction side, learner library, combiner, fold counts and seed derivation.
- **Trim-free and detail-free law keys:** exclude `trim`, `report_detail` and policy choices from keys for exposure laws $g_t$, pre-terminal observation laws $q_t$ ($t < T$) and terminal outcome regressions $m_T$. Bind outcome-specific terminal observation laws $q_T$ to their outcome mask digest, and retain `trim` in keys for earlier sequential regressions $m_1,\dots,m_{T-1}$, thresholds and finished estimates. Changing `trim` therefore reuses compatible shared laws and fits only missing entries on demand (for example when a trimmed run needs an earlier wave skipped by an untrimmed run).
- **Provenance and crash recovery:** interrupted multi-outcome batches and sequential runs pointed at the same `--checkpoint-dir` recover persisted nested fits without holding all outcomes in memory, while matching per-occasion $g_t$ digests confirm parity between `positivity` and estimation runs.

## 5. Phased implementation plan

Deliver `v0.2` across three bounded pull requests before tagging `v0.2.0-alpha.1`:

1. **PR 1 — Canonical ordering, configurable `trim` and labelled intervals:** canonicalise `participant_id` fit and digest order; replace `profile` with explicit `trim` in $(0, 1]$ (with legacy aliases and R default `0.999`); emit approximate EIF Wald intervals on trimmed runs with explicit labels, arm-by-occasion retained factor mass, top-1% contrast-variance share by independent unit and total `untrimmed_correction_shift` with standard error.
2. **PR 2 — Unified policy kernels, `RiskRatioIpsi` and `margot-rs positivity`:** add `TransitionKernel` (`kernel(row, wave)`), tagged `PolicyInput`, discrete prediction pushforward, non-failing ratio states, three-way ratio splitting, all-destination support validation, printed per-occasion $g_t$ digests and the outcome-free `margot-rs positivity` CLI and pure-R client ($T \in [1, 64]$).
3. **PR 3 — Schema-v2 checkpoint law store:** persist content-addressed outer and nested shared laws under `--checkpoint-dir` for v2 `run`, `run-batch` and `positivity`, verified with kill-and-resume parity, row-permutation invariance, a multi-seed `lmtp::ipsi()` R parity suite and restart/memory timings.
