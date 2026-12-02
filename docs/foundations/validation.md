# Validation catalogue for G1 foundations

Each test must identify the input, expected property, independent reference, numerical tolerance and component version. Passing a schema check cannot substitute for a numerical or statistical result. Tests progress from deterministic arithmetic to learned components and then complete-pipeline simulations.

## V1. Deterministic mathematical cases

| ID | Case and expected result |
|---|---|
| M01 | Natural-course policy, complete observation and raw factors: every step ratio is one and the recursion telescopes to the observed outcome. The result is the baseline-weighted observed average and its corresponding variance. |
| M02 | Three-level lower policy with masses `(0.2, 0.5, 0.3)`: transformed masses `(0.7, 0.3, 0)` and ratios `(3.5, 0.6, 0)`. The floor uses both preimages. |
| M03 | Participant with observation pattern `(1,0,0)`: the full contribution is the first shifted prediction. Poisoned downstream values must never be accessed. |
| M04 | Pattern `(1,1,0)`: the second contribution is its shifted prediction; the first recursion still uses that contribution. Missing terminal outcome is not zero-filled. |
| M05 | Use the explicit independent-error structural model in M2 with finite supports, two exposures, feedback and known observation probabilities. Integrate over every exogenous and observation atom with its probability mass. Compute the weighted causal truth by structural intervention with nested natural values, independently of the estimator recursion. Oracle nuisance functions come from that same law and normalisation uses E_P[w]. Uncapped oracle arithmetic must recover that population truth. A sampled cohort or a second copy of the regression g-formula is not an exact independent reference. |
| M06 | Constant augmented outcome equal to 10: estimated average 10 and zero linearised variance under unequal weights and unequal cluster sizes. |
| M07 | Multiply all population/case weights by a positive constant: estimates, normalised participant contributions `D`, covariance and normalised penalised objectives remain invariant. Unnormalised cluster totals `U` and total weight scale by that constant. |
| M08 | Add a constant to the terminal outcome and translate all compatible regression predictions by that constant: both arm averages translate; the contrast and centred variance remain unchanged. |
| M09 | Paired contrast: variance from aligned contribution differences equals the arm-covariance expression. Permuted IDs must be realigned by verified identity or rejected. |
| M10 | Singleton clusters reproduce independent-participant variance. Unequal cluster sizes retain the participant target. A declared single cluster returns unavailable cluster inference. |
| M11 | Apply pooled type-7 0.99 capping to a hand-specified factor matrix containing reached-censored, unreached and policy-induced zeros, plus tied positive factors. Verify pooling, distinct training/evaluation thresholds, before-product placement, strict `value > threshold` selection and once-only application. Verify zero-type counts and the realised capped fraction among positive reached entries. Retain raw factors unchanged. |
| M12 | Capping an extreme but correct censoring factor generally changes the oracle correction. The test must expose that change rather than assert that regularisation retains exact identification or coverage. |
| M13 | In a finite two-occasion distribution, enumerate the mixed-correctness cases: at each occasion either the recursive conditional regression target or the joint exposure/observation mechanism is correct. Uncapped arithmetic must recover the target under each applicable case. Correct exposure probabilities with a wrong censoring model and wrong regression must not be labelled a double-robustness success. |
| M14 | Repeat M05 with binary terminal outcomes. The exact population target stays within `[0,1]`, while individual augmented targets can fall outside that interval. A separate finite-sample score example with an out-of-range estimate must retain the estimate and flag it without projection. |
| M15 | Exercise all ordered ratio guards. An empty preimage gives a policy-induced zero without division and is labelled separately from post-censoring structural zeros. A preimage equal to the observed singleton gives one, including natural course with a zero fitted mass. Every other nonempty preimage with a zero denominator fails, whether its numerator is positive or zero. No `0/0` is evaluated and the observed-category zero-mass diagnostic remains available. A required zero observation probability fails separately. |

## V2. Contract rejection and learner cases

| ID | Case and expected result |
|---|---|
| C01 | Duplicate participant IDs, missing target weights, negative/non-finite weights, invalid categorical codes, nonmonotone analysis masks or a missing required observed value fail with field and row context. |
| C02 | A future variable in an earlier history fails temporal validation. A partially observed block incompatible with the declared observation event fails rather than being silently collapsed. |
| C03 | A required shifted mass has a zero denominator: report unsupported policy/law. An empty at-risk or observed training set fails. No probability floor or changed policy is inserted. |
| C04 | A categorical class missing from a fold remains in the declared domain and the failure/support record. A one-class observation outcome uses only a declared constant learner capability. |
| C05 | A real SDR target outside `[0,1]` is accepted by real regression and rejected by a binary-only learner. Terminal binary outcome type does not override the later target's type. |
| C06 | Wrong component row IDs, fold identity, history schema, weights, outcome scale or cap status prevent reuse. Supplied regularised factors cannot be capped again. |
| C07 | A recorded death or competing event rejects the initial profile. Removing the affected participant after baseline is also rejected. Unknown event ascertainment cannot produce a completed causal-justification status. |
| C08 | An exposure level required for shifted outcome prediction is absent among that regression's observed training rows, despite appearing in the exposure-model risk set: report unsupported outcome-model support. |
| L01 | Weighted intercept fits reproduce weighted averages; weighted categorical intercept fits reproduce declared empirical masses. Linear and logistic learners agree with independent small numerical cases. |
| L02 | Test rank deficiency, separation, extreme case weights and failed convergence. Every learner either satisfies the declared tolerance or returns an inspectable failure. |
| L03 | Hold outer partition membership fixed and separately change outer-held-out baseline/later covariates, exposures, observation indicators and outcomes within the valid schema. Training preprocessing, training-row factors, cap thresholds, selected ensembles and recursive training targets remain unchanged. Whole clusters stay in one fold. Final contribution evaluation may change, including its separately recorded final-cohort cap. |
| L04 | One failed ensemble candidate remains visible; all failed candidates fail the task. Successful combination weights obey their constraints and categorical outputs retain the same domain order. |

## V3. Statistical validation after implementation

The simulation protocol must be approved as software validation before fitting starts. Use generated structural models with known causal targets and observation processes. Include informative dropout explained by measured history, treatment-confounder feedback, varied baseline weights, unequal independent cluster sizes and continuous and binary terminal outcomes. Distinguish weak support from deliberate violation of identifying assumptions.

Assess bias, empirical standard deviation, estimated standard errors, interval coverage and failure frequency. Include uncapped reference configurations with correct nuisances, deliberately misspecified nuisances at different occasions and mixed correctness across occasions. Separate consistency under sequential robustness from the stronger conditions needed for nominal interval coverage. Separately evaluate the actual capped profile; its performance cannot be inferred from the raw reference identity. Any candidate causal interval for the capped procedure requires a prespecified inferential proposal and its own justification; the proposed user-facing result currently withholds that interval.

Before examining results, fix the generating laws, sample sizes, number of independent replications, expected Monte Carlo precision, acceptable error criteria and handling of failed replicates. No numerical performance or coverage threshold is adopted by the present document. Selecting those quantities requires the completed model/estimator specification and resource plan; they are explicit prerequisites for G9.

The [staged validation programme](../planning/staged-validation.md) proposes explicit sample sizes, complexity dimensions, repetition counts and failure reporting for that future protocol. Its design points remain theoretical; exact generating laws and acceptance thresholds must be frozen before execution.

## V4. Numerical and computational acceptance

For hand-enumerated Float64 arithmetic, the proposed initial rule is `abs(actual - reference) <= 1e-10 + 1e-8 * abs(reference)`, after recording the scale. Exact categorical mappings, IDs, masks and fold membership require exact equality. These are proposed fixture tolerances, not claims about fitted algorithm agreement or scientific adequacy.

The exact population-identity cases enumerate probability-weighted atoms. A sampled finite cohort need not reproduce the population target at that tolerance; its discrepancy is sampling error and belongs to a separately specified statistical assessment. M13 and the population portion of M14 follow the same enumeration rule. Their population expectations must not be confused with the empirical estimator or its normalising sum of weights.

Optimisation requires task-specific convergence criteria and independent reference cases; agreement between two copies of the same implementation is insufficient. Summation should use a declared stable reduction. Reproducibility guarantees must state whether they concern a fixed build/thread plan or multiple architectures; cross-platform bitwise identity is not promised.

Measure end-to-end wall time, total peak memory, allocation counts or bytes where available, and time spent in preparation, learner fitting, prediction and I/O. Compare equivalent folds, learners, precision, stopping rules and statistical work. Record warm-up and compilation separately. Small fitted smoke tests do not establish full-cohort memory use.

Exercise cancellation, interruption during write, truncated/corrupt components, incompatible resume requests, and an insufficient resource budget. A resumed run must reproduce the uninterrupted result within its declared tolerance. Tests must demonstrate that limiting concurrency also limits aggregate learner threading.

## V5. Evidence states

Every case begins as `specified`, progresses to `implemented` only with an identified test, and becomes `passed` only with a retained result against a named version. The status `reviewed` applies to a derivation. A test result must identify the version on which the test ran.
