# G2 execution dependencies and task counts

The counts describe the proposed schedule for the worked two-occasion example.

## E1. Counting conventions

Let T be the number of exposure occasions, A the number of policy arms, F the number of outer folds, V the number of inner folds and C the number of fully specified candidate configurations in each regression library. The worked tuned example uses `PooledQuantile99` with T=2, A=2, F=5, V=5 and C=3 for every role. E6 separately defines the fully uncapped reference. A hyperparameter configuration is a candidate; a learner name with an unspecified search is insufficient. A fit means one candidate trained once on one risk set. An ensemble-weight solve is counted separately from a fit.

A **training context** identifies a permitted training set S and its parent split. A **regression bundle** selects and refits one regression role within a context. A tuned bundle makes C V inner candidate fits, scores their out-of-fold predictions with normalised baseline weights, solves a non-negative convex ensemble, then makes C full-context candidate refits. Planning reserves all C refits; zero combination weights may reduce actual work through recorded pruning. The reference logical counts assume all candidates succeed and remain active, no cache hits, no retries, and separate fits for each arm's outcome regressions. The ledger separately reports unique fit identities after the equivalences in E3; a repeated logical request does not require another fit when its identity is reused.

An exposure/observation mechanism bundle M(S) contains g1, q1, g2 and q2. Those observed-law regressions are shared across arms. M(S) always contains all T occasions, including in a context used only for a later outcome regression: G1's training threshold pools all T factors over every baseline row of S. Omitting an earlier occasion would change that threshold. Fitting rows remain role-specific risk sets within S.

## E2. The two-occasion construction

For each outer training set S, create its inner training sets S_v and corresponding validation sets B_v, for v=1,...,V. The same root split selects every root mechanism bundle, both Q2 bundles and both Q1 bundles. These context splits serve all arms; role-specific risk sets are intersections with those splits. Every tuned bundle inside S_v has its own V-fold selection wholly inside S_v. Those additional learner fits are included in C(V+1); they do not create further longitudinal suffixes because the outcome target at the last occasion is Y.

For each arm d, the following dependencies define the first regression Q1(S,d):

1. Build M(S), in-sample training factors and the arm's pooled training threshold. Fit/select Q2(S,d) with Y as response among R3=1.
2. For each S_v, build M(S_v) and its training threshold. Fit/select Q2(S_v,d) with Y as response. Evaluate the second-stage augmented target on S_v and B_v using those fitted functions and S_v's threshold. The target on S_v trains each Q1 candidate; the target on B_v scores its held-out prediction. Every required prediction is made on its own reached/observed risk set.
3. Select the Q1 ensemble using the concatenated inner validation predictions and the fold-specific validation targets. A row has exactly one such validation target. Reconstruct the full-training target using Q2(S,d), M(S) and S's threshold, then refit each selected Q1 candidate on S's R2=1 rows.
4. Store held-out g, q and observed/shifted Q predictions for the outer validation set. Outcome values are read by evaluation nodes, not by fitted models. Retain raw factors. Freeze all model selection and refits before computing either final pooled arm threshold.
5. Across all outer folds, compute each arm's final type-7 0.99 threshold from its complete n by T raw-factor matrix. Evaluate the final backward recursion with that threshold, then combine aligned contributions using the unchanged baseline weights and G1's inference-status rules.

Step 2 constructs downstream targets once per arm/context, then shares them among the C candidates for Q1. Candidate multiplicity does not multiply the entire recursion. A library in which the candidate itself changes downstream fitting would need a different graph and count.

```mermaid
flowchart TD
    S["Outer training context S"] --> MS["Observed-law mechanisms M(S)"]
    S --> Q2["Select and refit Q2(S, arm)"]
    S --> SV["V inner training contexts S_v"]
    SV --> MV["M(S_v) and training caps"]
    SV --> Q2V["Select and refit Q2(S_v, arm)"]
    MV --> TV["Inner training and validation targets"]
    Q2V --> TV
    TV --> SEL["Score inner Q1 candidates; select ensemble"]
    MS --> TC["Arm-specific training cap on S"]
    TC --> TS["Full-training target"]
    Q2 --> TS
    TS --> REF["Refit Q1 on S"]
    SEL --> REF
    REF --> HOLD["Store held-out component predictions"]
    Q2 --> HOLD
    MS --> HOLD
    HOLD --> FREEZE["All outer fitted functions frozen"]
    FREEZE --> CAP["Final pooled arm thresholds"]
    CAP --> SCORE["Backward evaluation and paired estimates"]
```

The diagram is a dependency graph for computation, not a causal graph. Earlier Q1 fitting never depends on the final pooled threshold. The final threshold does depend on held-out factors; the inference implications are stated separately.

## E3. Logical fit counts and equivalent requests

Per outer fold, there are 1+V distinct training contexts, 2T(1+V) mechanism regression bundles and A(2+V) outcome regression bundles. Q2 appears in the root and each child context; Q1 appears only in the root. Thus

$$
B=F\{2T(1+V)+A(2+V)\},\qquad N_{\mathrm{fit}}=B C(V+1).
$$

The expression applies to T=2 and the common tuning rule just specified; substituting a larger T into it is invalid. For the worked example:

| Quantity | Count |
|---|---:|
| Outer folds | 5 |
| Distinct training contexts | 30 |
| Mechanism regression bundles, shared across arms | 120 |
| Outcome regression bundles | 70 |
| Ensemble-weight solves | 190 |
| Inner candidate fits | 2,850 |
| Full-context candidate refits | 570 |
| Total candidate fits | 3,420 |
| Candidate fits without sharing observed-law mechanisms across arms | 5,580 |

The last row makes the value of existing sharing explicit. Sharing mechanisms saves 2,160 logical fit requests in this example. Terminal Q2 fitting also has an arm-invariant Y response. An optional equivalence check can share Q2 fits when risk sets, features, weights, candidate controls, splits and random streams agree. Making that equivalence part of the fit identity reduces the example by 540 fits, to 2,880 before the additional reuse below. Shifted predictions, factors and augmented targets still remain arm-specific.

A root g/q or Q2 candidate trained on S_v during root selection has the same primitive fit as that candidate's full-context child refit on S_v. Within an outer-root namespace, a pre-seed fit key uses actual training IDs, response, feature transforms, weights and candidate controls, rather than the request's parent path. Derive the stream from that key and the root seed; the final fit key includes the resolved stream. This makes the two requests identical when their consumed dependencies agree. Fit requests pass the original unscaled baseline weights sliced to their actual training rows; normalisation occurs only in that fit's weighted loss. Parent-context weight totals do not alter the request vector. G1's loss is invariant to uniform scaling, but exact component reuse still requires matching inputs. Parent task IDs remain distinct for traceability. For Q1, downstream target identities prevent unrelated reuse.

With all candidates active, root/child reuse removes F V C(2T+A)=450 fits from the capped example, leaving 2,970 unique candidate fits. Combining that reuse with terminal-Q sharing leaves 2,505. The savings overlap: subtracting 450 and 540 independently would double-count shared Q2 fits. Reuse across outer roots or other equivalences is excluded from this reference ledger unless separately proved. A changed dependency, effective setting or stream prevents the corresponding hit. The plan shows both 3,420 logical fit requests and 2,970 unique fit identities; a future implementation may advertise 2,505 only after enabling and verifying terminal-Q sharing.

A fixed library with predeclared combination weights and no data-driven tuning has no inner selection branches. With one fixed candidate per regression and two occasions, its count is F(2T+AT)=40 fits. With C candidates and fixed combination weights it is 40C. Learning combination weights constitutes selection and requires its declared validation branches, even if hyperparameters are fixed. Switching from tuned to fixed mode changes the requested fitting procedure and requires an explicit specification change.

For longer schedules, a recursive upper construction creates V child contexts for each earlier-stage selection plus the downstream recursion on the unchanged full context. If H(t) counts outcome bundles per arm in one suffix, H(T)=1 and H(t)=1+(V+1)H(t+1). Therefore H(1)=((V+1)^T-1)/V for V>0 before equivalent-context caching. This recurrence is a cost warning, not a supported extension or a claim that contexts with identical row sets are always semantically equivalent.

## E4. Prediction, target and cap work

Fit counts exclude prediction and recursion. Count a logical prediction request as one selected ensemble evaluated on one row set and one feature view. The reference uses separate observed and shifted Q feature views even when a later optimisation could combine them. One request invokes at most C constituent models; batching subdivides rows without creating new statistical fits.

Each mechanism regression bundle predicts on its own training context. Root mechanisms also predict on the outer holdout. In a child context, only the second-occasion mechanisms predict on the parent's inner validation set: Q1 validation needs its second-stage augmented target, while the child cap uses all-occasion factors only on the child training set. First-occasion child-validation predictions have no consumer and are omitted. Each Q2 bundle predicts observed and shifted values on both its training and evaluation sets. Each root Q1 bundle needs only its two outer-holdout feature views. Counts for the worked example are:

| Work item | Formula | Count |
|---|---|---:|
| Inner candidate validation predictions | B C V | 2,850 |
| Selected-mechanism logical prediction requests | 2 T F(1+V)+F(2T+2V) | 190 |
| Selected-Q logical prediction requests | 2 A F(3+2V) | 260 |
| Constituent prediction calls for those selected-model requests before prediction reuse, upper bound | C times (190+260) | 1,350 |
| Q1 training/inner-validation target builds | A F(1+2V) | 110 |
| Final backward stage evaluations, one task per arm/fold/stage | A F T | 20 |
| Training cap reductions | A F(1+V) | 60 |
| Final pooled cap reductions | A | 2 |

A Q2 target on the outer holdout is constructed only during final evaluation with the final threshold; it is not added to the 110 training-target builds. Raw-factor construction comprises A F(1+V)=60 full training matrices, A F=10 full outer-held-out matrices and A F V=50 single-occasion child-validation arrays. The total is 120 array-build requests containing 190 occasion-level factor tasks. A training threshold is applied to its corresponding inner evaluation rows without being re-estimated on them.

Each candidate fit also requires a preprocessing fit unless an explicit equivalence check shares it. Reserve at most 3,420 logical preprocessing fits in the worked example. Model loading, scoring, transformation, serialisation, hashing, quantile selection and aggregation are separate node classes. Their exact number comes from the expanded artefact graph and chosen storage policy. Candidate prediction reuse can reduce calls further when both model and requested view identities match; the constituent figure is an upper bound before that reuse. The listed logical counts follow the stated conventions; unique dispatched work is recorded separately.

## E5. Schedule, recovery and reproducibility

Each task contains a kind, dependencies, semantic and execution keys, permitted row sets, required outputs, byte/thread reservations, deterministic seed and retry policy. Topological readiness is necessary but insufficient for dispatch: resource admission and prerequisite evidence must also hold. A failed dependency blocks its descendants and preserves independently reusable outputs.

Schedule outer contexts through a common worker budget. Within a worker, visit child contexts in depth-first order and sequentially fit their candidates. Store a verified child target before releasing its child models and arrays. Keep the parent's partial out-of-fold predictions available until selection ends. Reuse a child M(S_v) across arms, with an explicitly charged lifetime or verified reload. Under the reference memory envelope, workers must commit completed outer-held-out components to storage and release those buffers and fitted model handles before the final barrier. A different retention policy must charge its additional global live memory.

Checkpoints are immutable, content-addressed components with checksums and a completion marker written only after all bytes are durable. Incomplete writes cannot be reused. A compatible resume traverses the same logical graph and reports planned, reused, attempted, completed, failed and skipped counts separately. The reference allows one attempt per task; retry or recomputation after interruption is an explicitly counted execution policy with its own budget. No hidden all-data refit follows cross-fitting.

## E6. Fully uncapped reference graph

The `UncappedReference` profile removes regularisation from both training-target construction and final evaluation. Every cap application becomes the identity operation, and there are no quantile reductions or quantile scratch buffers. Keeping capped training targets while removing only the final cap would define a different algorithm; it is excluded from this reference.

Root contexts still need g1, q1, g2 and q2. Root first-occasion mechanisms predict only on the outer holdout; there is no training cap or first-stage training-score consumer. Child contexts used only for Q1 selection need g2 and q2, because there is no all-occasion cap pool to construct. Q2 selection, the Q1 recursive targets, risk sets, weights, strict inner isolation and the final fitted-function freeze remain. The barrier now checks that all held-out component shards are complete before raw-factor evaluation and aggregation. The reference serves mathematical and software validation; specifying it here does not add an empirical untrimmed sensitivity analysis.

| Work item | Fully uncapped count for the same F, V, C and A |
|---|---:|
| Mechanism regression bundles: F(2T+2V) | 70 |
| Outcome regression bundles | 70 |
| Ensemble-weight solves | 140 |
| Inner candidate fits | 2,100 |
| Full-context candidate refits | 420 |
| Logical candidate fit requests | 2,520 |
| Unique candidate fits after root/child reuse | 2,220 |
| Unique fits after root/child reuse and terminal-Q sharing | 1,755 |
| Selected-mechanism logical prediction requests | 130 |
| Selected-Q logical prediction requests | 260 |
| Selected-model constituent prediction calls before prediction reuse, upper bound | 1,170 |
| Training-target builds / final backward evaluations | 110 / 20 |
| Occasion-level factor construction tasks | 130 |
| Training and final cap reductions | 0 |

Root/child reuse applies to two mechanism roles and A terminal-Q roles, saving F V C(2+A)=300 fits. Terminal-Q sharing then saves a further 465; the same overlapping-equivalence accounting applies. Risk-set failures, candidate pruning and checkpoint reuse still require separate actual-execution counts. I2's candidate inference argument applies to this fully uncapped graph.
