# Data, learner and result contracts

The names below identify the proposed interfaces and their responsibilities. See the [implementation catalogue](../implementation/progress-and-test-catalogue.md) for the corresponding Rust components.

## C1. Study specification

`StudySpec` contains the schema version, baseline eligibility, causal target, exposure domain, policy maps and schedule, observation events, histories, outcome definition, weight interpretation, sampling unit, inference convention and regularisation profile. The initial profile has two exposure occasions and the current-value policies in [first-analysis.md](first-analysis.md). Its capability identifier must be explicit; unsupported policy classes receive an error.

`ExecutionSpec` separately contains learner choices and tuning rules, realised fold maps, random-stream derivation, thread and memory budgets, storage policy and recovery settings. The resolved plan contains both specifications and their digests. A change to either specification invalidates dependent stored components unless a documented compatibility rule demonstrates that the component is unaffected.

Causal identification has its own record: the adopted sufficient assumptions, their source and the application's argument. `schema_valid`, `causal_justification_status` and `numerical_validation_status` are separate fields. A plan can be structurally valid while causal justification remains unassessed.

## C2. Prepared cohort

The prepared cohort is an immutable columnar view over all baseline-eligible participants. The exact Arrow or Polars ownership boundary remains a G3 choice. The interface already requires explicit ownership, stable row identity and measured conversions.

| Field | Contract |
|---|---|
| `participant_id` | Unique, non-null identity within the baseline cohort. Canonical row order is recorded independently of file order. |
| `cluster_id` | Optional sampling/dependence group; distinct from participant identity. Repeated cluster IDs are valid. The declared sampling unit determines folds and inference. |
| `baseline_population_weight` | Finite positive value for every eligible participant in the initial profile. Stores the weighting rule/source, target interpretation, baseline dependencies, original scale and whether estimation uncertainty is omitted. Negative, missing and infinite weights fail validation. |
| `exposure_domain` | Ordered integer codes with declared labels and units. Models return probabilities in that domain order. Decimal score labels are metadata, not rounded floating-point class identities. |
| `history_map` | Explicit predictor references and temporal roles for every exposure, observation and outcome regression. Baseline information defining the weight is retained in each history. |
| `observation_masks` | Cumulative `R1`, `R2`, `R3`, with `R1 = 1` for the chosen cohort and `R3 <= R2 <= R1`. Original observation flags and reasons for exclusion are separate. |
| `outcome` | A declared original scale and either a finite real-valued terminal response or a binary response. Values are required only where `R3 = 1`; structural missingness remains missing. |
| `original_missingness` | Retained for every required source measure, before any permitted preparation. Distinguishes unavailable after dropout, item missingness and a recorded value. |
| `observation_reason` | Records observed, loss to follow-up, item missingness, administrative missingness, death, competing event or unknown. A death or competing-event flag rejects this initial profile; it cannot be relabelled as dropout or removed after baseline. Unknown ascertainment leaves causal readiness unresolved. |
| `preparation_record` | Eligibility, scoring, transforms, missingness rules, column identities and versioned input identity. Data-dependent preprocessing is assigned to training partitions. |

A required value missing while its analysis mask declares it observed is an error. Raw later observations may exist after monotone censoring, but analysis views prevent access to them. A request to reactivate a participant after dropout fails. The engine does not convert missing exposure values to zero, carry exposures forward or substitute predicted outcomes as observations. The causal-justification record separately states whether the outcome is well-defined for the baseline population under every regime and whether death/competing-event ascertainment is adequate.

Initial fitting operates on one outcome at a time. A later batch interface must retain outcome-specific terminal masks and the shared baseline target. It must not construct a complete-case intersection across outcomes. Paired contrasts require the same baseline IDs, weights and target; different nuisance-fitting risk sets are expected.

Baseline weighting based on a post-assignment variable is outside the first contract. A released calibration-weight column can be retained and used for point estimation under an explicit working interpretation, but unknown or estimated weight construction does not satisfy the known-rule inference derivation automatically. The result must expose that limitation. The initial uncapped causal-interval route requires the known-baseline-rule premise; otherwise the result records `causal_interval_unavailable_weight_mechanism` until a separate derivation is provided. Full survey-design inference requires a later contract.

## C3. Policies and probability components

`PolicySpec` contains a named deterministic map on the finite exposure domain at each assigned occasion. The initial map depends only on the current natural value. The engine computes the complete preimage and transformed mass. A shifted exposure view changes only the requested exposure coordinate for regression evaluation; it does not rewrite later observed covariates as if they were observed under intervention.

`ExposureProbabilities` contains ordered row IDs, occasion, fold identity, the full domain probability vector, the reached mask and fit/source identity. `ObservationProbabilities` contains the corresponding probability of the next block among the at-risk rows. Values must be finite and within their declared probability range; categorical vectors must sum to one within a specified numerical tolerance. A probability exactly zero has a mathematical meaning and cannot be silently replaced by an epsilon.

`RawExposureRatio`, `RawJointStepFactor` and `RegularisedJointStepFactor` are distinct semantic types. The factor records identify the arm, occasion, row order, observation mask, inputs and any cap operation. Post-censoring structural zero, policy-induced zero and invalid factor are distinct states. Conversion from raw to regularised is explicit and once-only.

Ratio evaluation uses the ordered M3 rules: an empty preimage gives zero; a preimage equal to the observed singleton itself gives one; every other nonempty preimage requires a positive fitted denominator, even when its numerator is zero. Zero predicted exposure mass at an observed category remains a diagnostic, including when an algebraic identity avoids division. The observation denominator is separately checked when needed. Outcome regressions also record exposure-level counts within their own training risk sets, by fold and occasion. For this initial profile, a required shifted level absent from that outcome-training set fails support validation; a positive exposure-model prediction is insufficient. Nonzero counts are necessary checks, not proof of conditional positivity.

The fixed-component route accepts externally computed probabilities, regression predictions or factors with the same identity and semantic checks. A free-floating matrix with only matching dimensions is insufficient. Required fields include training/validation identity where applicable, response scale, raw-versus-regularised status and target history. Supplied components cannot trigger an implicit refit.

## C4. Learner requests

Each `FitRequest` describes one regression task. Learners receive a training view, never unrestricted access to the whole study frame.

| Field | Contract |
|---|---|
| `task_identity` | Role, arm where relevant, occasion, outer/inner partition and specification digest. |
| `response_kind` | `Real`, `Binary` or `Categorical(domain)`. Real augmented outcomes may exceed terminal outcome bounds. |
| `training_rows` | Canonical IDs from the declared risk set and training partition. Includes the cluster partition identity. |
| `features` | Borrowed immutable columns or an explicitly budgeted materialised design matrix; feature order and transform state are recorded. |
| `response` | Finite values with the declared meaning. The backward recursion identifies the exact later component versions used to construct its target. |
| `case_weights` | Finite non-negative values with positive total on the task's training rows. The initial profile obtains these from baseline population weights through an explicit conversion. |
| `loss_and_penalty` | Normalised weighted loss and declared penalty convention. Tuning and validation use the same weighting semantics. |
| `random_stream` | Reproducible stream derived from a root seed and stable task identity, independent of scheduling order. |
| `resources` | Thread limit, allocation budget, cancellation signal and supported memory estimates. |

The minimum library needs weighted averages, real-valued linear/ridge regression, binary logistic regression and categorical probability regression. The three-level exposure therefore adds a multinomial probability capability to the earlier generic learner outline. Binary probabilities alone are insufficient for its exposure law.

At the terminal binary outcome, a probability learner is appropriate. Earlier SDR targets use real-valued regression. A learner that accepts only binary labels cannot be substituted because the original outcome was binary. No automatic clipping changes the augmented targets or final estimates.

The learner returns `FitOutcome`, containing a model handle or structured failure, convergence status, warnings, objective definition, effective settings, used weight total, feature schema and measured resources. A model handle can refer to a stored model so that a result need not retain every model in memory. Unsupported weights, absent required response capability, empty training sets, zero total case weight and non-finite predictions are failures with task context.

A one-class binary training response requires an explicitly supported constant-probability fit or a declared failure. A missing categorical class remains visible in the domain and class-count record. An algorithm's positive prediction does not erase the absence of observations in that class.

## C5. Prediction, resampling and ensembles

`PredictRequest` contains the model identity, feature view, ordered row IDs and a caller-owned output buffer or bounded output stream. Predictions preserve requested order, verify the training feature schema and declare whether they are real values or probabilities. The model cannot read held-out outcomes during prediction.

Outer folds split participants or whole clusters. All preprocessing, tuning and construction of recursive training targets respect the outer training boundary. The first two-occasion design also requires strict inner isolation: each inner training partition obtains its own downstream fits and targets. Reusing a downstream model selected on the full outer training set to construct an inner training target violates that contract. Candidate validation targets may use held-out outcomes only for scoring, through downstream functions trained without those validation rows.

Training-target cap thresholds are learned only within the applicable training partition. Inner validation uses that training threshold. The final-cohort pooled threshold is computed only after all fitted functions and tuning choices are frozen, and affects only final contribution evaluation. Both threshold scopes are recorded as defined in M7; the global threshold is never reused to construct training targets.

The ensemble records each candidate's validation predictions, weighted loss, failure status and combination weight. The first combination is a non-negative convex combination, with a declared loss for each response kind and weights summing to one. Categorical combinations preserve domain order. An all-candidates-failed task remains failed; no hidden intercept fallback produces apparent success. A baseline learner can be an explicitly declared candidate.

## C6. Results

`LmtpResult` is versioned and contains the following records.

| Record | Required content |
|---|---|
| `target` | Baseline cohort identity, causal/statistical interpretation, outcome scale, policy definitions, observation intervention, population-weight interpretation and sampling unit. |
| `estimates` | Both arm estimates and the additive contrast in original units; standard errors, intervals and their availability/status. |
| `inference` | Centring and normalisation convention, participant/cluster covariance method, critical value, confidence level, independent-unit count and omitted weight/design uncertainty. |
| `contributions` | Optional retained or streamed augmented outcomes, normalised participant contributions `D` and unnormalised cluster totals `U`, with distinct names, formulas, row IDs and scaling. Rescaling all weights leaves `D` invariant and scales `U` by the same constant; the covariance remains invariant. Paired covariance must be reproducible even when full arrays are not kept in memory. |
| `observation_diagnostics` | Risk-set counts by occasion, original and monotone masks, dropout counts, and at-risk/observed baseline-weight totals. |
| `support_diagnostics` | Raw probability and ratio summaries, conditional support failures, class counts, extreme-factor records and the separate regularisation record. |
| `regularisation` | Profile, raw-factor identity, training-partition and final-cohort thresholds, type-7 quantile rule, zero-type counts, counts and fractions of positive reached factors strictly above the threshold by arm/occasion, once-only application and inference availability. |
| `learning_record` | Realised folds, learners, effective settings, losses, combination weights, convergence, warnings and failures. |
| `execution_record` | Versions, seeds, specifications, measured runtime and peak memory, checkpoint/component identities and completion state. |

`UncappedReference` and `PooledQuantile99` results have distinct method identities. For the proposed capped profile, `standard_error` and `confidence_interval` for the causal target are unavailable until a separate target-specific justification is established. Optional `contribution_dispersion` is diagnostic only. An approximate-inference label alone is insufficient. Likewise, a weighted point estimate cannot silently inherit full survey-design validity; omitted weight-estimation uncertainty must remain explicit.

Output status distinguishes validation failure, fitting failure, numerical failure, completed estimation with unavailable inference, and completed estimation with declared inference limitations. A single cluster or incompatible paired targets prevents the corresponding nominal interval. Required population moments and cluster non-dominance are stated assumptions; finite-data diagnostics cannot certify them. An estimate outside the terminal outcome range is reported and diagnosed; it is not silently projected into range.

## C7. Storage, reuse and memory

The runner owns explicit I/O, checkpoint verification and resource scheduling. Component identities include input schema and content identity, baseline cohort, masks, histories, target weights, realised partitions, learner controls, seeds and policy/regularisation dependencies. Compatible reuse is demonstrated for the specific component; equal row counts or a matching filename do not establish compatibility.

The same exposure and observation probability fits can serve both policies because those models estimate the observed law. Policy-specific transformed masses, backward regressions and final contributions retain their own identities. Both policies use the same realised folds for reproducibility and paired inference. The runner may process policies in sequence if aligned contributions remain available for covariance.

Prefer shared immutable columns, row selections, caller-owned prediction buffers and bounded batches. The first implementation should measure each unavoidable design-matrix copy. A shared budget governs fold workers and learner threads. Rust memory safety does not prevent excessive allocation or an operating-system out-of-memory kill; resource exhaustion needs its own failure and recovery path.

Strict inner isolation can require a downstream recursion for each nested training partition, not merely a single cross-validation pass over an existing target vector. G2 must expand the fitting dependencies before execution and report counts of nuisance fits, candidate fits, recursive target builds and their maximum concurrent memory. As an illustrative recurrence, if each regression stage creates $V$ inner-training recursions plus a full-training refit, the number of downstream builds can grow with $(V+1)^T$ before candidate multiplicities and verified reuse. The initial profile therefore fixes $T=2$; longer schedules require a new resource assessment. Fixed learner settings avoid tuning branches. No automatic shortcut may weaken the isolation rule to fit a budget. A cheaper outer-only-honest selection procedure remains a possible future design, with its own contract and theoretical review.
