# G1: first supported LMTP analysis

## The first question

Consider an invented panel with an exposure measured at two occasions and an outcome measured later. The exposure has three ordered levels, coded 0, 1 and 2. We would compare the average terminal outcome under a policy that lowers the exposure by one level at both occasions, keeping zero at zero, with the average under the natural course. Both averages refer to the same population represented by baseline weights and to continued observation.

The first policy is a longitudinal modified treatment policy (LMTP): the assignment at an occasion depends on the natural exposure at that occasion under earlier policy assignments. The shift maps 0 to 0, 1 to 0 and 2 to 1. The natural-course comparator maps each level to itself. An invented continuous outcome is the first worked example. Binary terminal outcomes use the same average-outcome target and require their own acceptance cases before being advertised as supported.

Two occasions exercise treatment-confounder feedback and backward regression. Three exposure levels exercise a many-to-one policy and its complete preimage. The finite domain permits direct probability-mass estimation and explicit support checks. Continuous exposures, history-dependent policy rules, survival outcomes and interference remain later capabilities.

## Population and observation schedule

The baseline cohort is fixed before later follow-up. The initial profile includes baseline respondents who meet the declared eligibility conditions, have an observed first exposure and have a positive finite baseline population weight. Missingness of the first exposure determines eligibility in this profile; it is not retrospectively treated as follow-up dropout. Extending the target to people missing that first exposure would require an additional observation model and a revised profile.

For each eligible participant, the observation order is:

```text
baseline history and A1 → R2 → later history and A2 → R3 → Y
```

Here `A1` and `A2` are recorded exposures. `R2 = 1` means the second analysis block is observed; `R3 = 1` means the terminal outcome is observed. Observation is monotone: `R3 <= R2`. A participant with `R2 = 0` remains in the baseline cohort and contributes through the first backward regression. A participant with `R2 = 1, R3 = 0` also contributes through the second regression. Each arm uses the same baseline IDs and weights.

Observation events must match the actual temporal order. The initial profile concerns dropout before a complete subsequent block. Partial observation within a block may require another observation event or a different analysis specification. The engine must reject an incompatible schedule instead of treating a later predictor as known before dropout.

Original missingness is retained. An adapter may construct the declared monotone risk set from intermittent source observations by censoring at the first required missing block; later source values then remain excluded. The engine never imputes a missing exposure or terminal outcome. Missing baseline covariates require a declared preparation rule and training-only preprocessing where that rule estimates quantities from data.

Death is not ordinary missingness of a wellbeing outcome. The initial profile excludes truncation by death and competing events. Observation reasons must identify these events and trigger rejection of this profile; removing decedents after baseline would change the target and is also prohibited. Where event ascertainment is unknown, causal readiness remains unresolved. The substantive premise is that the outcome is well-defined under each regime for the target population; an absence of recorded deaths cannot prove that premise.

## Estimation and weighting

The first estimator is cross-fitted sequentially doubly robust (SDR) estimation. Its mathematical reference accepts fixed nuisance predictions, allowing later tests to assess arithmetic independently of learners. Both the observed and shifted exposure values are evaluated in each backward regression.

The engine accepts population weights as a separate type from learner case weights and exposure/observation ratios. The proposed nuisance-learning profile uses the baseline weights in normalised training and validation losses. The final weighted average uses the baseline weights once. The mathematical justification requires the weight to be a known function of baseline information retained in every history; the conditional nuisance functions then remain the same under baseline reweighting.

The initial inferential target is a weighted participant population under independent participants or independent clusters. The first inference contract treats the baseline weighting rule as known. It does not include uncertainty from estimating calibration weights, stratified or multistage survey designs, finite-population corrections or replicate-weight variance estimation. External weight columns need a declared interpretation; using a released column does not by itself establish population transport or a known weighting rule.

## Regularisation and limits

The proposed analysis profile retains the once-applied pooled type-7 0.99 cap on each arm's final joint exposure-and-observation factors, including post-censoring zeros. Training thresholds use their own training partitions so that held-out information cannot alter learned targets. That training rule is a new proposed Rust design choice; complete numerical compatibility with the R estimator is not claimed. The cap leaves population weights and raw support diagnostics separate. The mathematical document specifies the cap placement and distinguishes the exact, uncapped estimating identity from the regularised procedure.

Capping can change the correction for dropout and treatment assignment even when the probability models are correct. Standard SDR robustness and nominal coverage cannot simply be claimed for a cap that remains active asymptotically. The proposed Rust result retains the regularised point estimate and diagnostics but withholds a nominal causal confidence interval until a separate inferential basis is established. The uncapped arithmetic fixtures use fixed inputs to check the estimating identity.

## Related specifications

The [mathematical specification](mathematics.md) defines the target and reference equations. The [interface contracts](contracts.md) and [validation catalogue](validation.md) specify the required inputs, outputs and acceptance cases.
