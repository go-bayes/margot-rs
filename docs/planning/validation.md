# G2 acceptance catalogue

## P1. Validator cases

| ID | Invented input and required property |
|---|---|
| P01 | Equivalent requests differing only in map-key order produce the same semantic plan. Changing feature/domain order where meaningful changes identity. Duplicate keys and unknown semantic fields fail. |
| P02 | Metadata-only requests produce a conditional plan. Invented missingness summaries cannot satisfy actual-data evidence. Authorisation remains separate from every validation status. |
| P03 | A future predictor, post-assignment population weight or re-entry mask fails with a named field and reason. |
| P04 | Death/competing events fail the initial profile; unknown ascertainment leaves causal justification unresolved. |
| P05 | Every independent cluster remains in a single fold at every level. An empty required risk set fails without automatic fold reduction. Unequal cluster sizes update row-count and memory bounds. |
| P06 | Categorical exposure fitting cannot use a binary-only learner. Unrestricted augmented outcomes cannot use binary-only response validation. Supplied candidate capabilities and domain order are checked. |
| P07 | Intersect risk sets after partitioning. All baseline rows remain in final denominators and each applicable factor pool. Empty categorical/shifted-regression support remains visible. |
| P08 | Observation state takes precedence in disjoint zero counts, while separate policy information is retained. Disjoint counts sum to the factor-pool size; overlapping diagnostics are labelled. |
| P09 | An interval-required capped request fails its inference gate. An estimate-allowed request retains every unavailable-inference reason without replacing one reason with another. |
| P10 | Supplied components with wrong fold, target, cap or feature identity fail reuse. Missing fixed components do not trigger fitting. |

## P2. Graph and count cases

| ID | Required property |
|---|---|
| P11 | Expand PooledQuantile99 with T=2, A=2, F=5, V=5, C=3 under the reference schedule. Recover 30 contexts, 190 regression bundles, 2,850 inner fits, 570 refits and 3,420 total fits. |
| P12 | Mechanism sharing changes 5,580 fits to 3,420. Root/child reuse changes 3,420 logical fit requests to 2,970 unique fits. Terminal-Q sharing alone gives 2,880, and both reuse rules give 2,505. A changed seed, target or feature contract prevents the corresponding hit. |
| P13 | One fixed candidate per role with fixed combination weights produces 40 fits. Learned combination weights require validation branches despite fixed hyperparameters. |
| P14 | For PooledQuantile99, recover 450 selected-model logical prediction requests, at most 1,350 constituent calls for those requests before prediction reuse, 110 training-target builds, 20 final backward tasks and 62 threshold reductions. Candidate validation predictions are counted separately. |
| P15 | Every Q1 inner-training target descends from Q2 and mechanisms fitted only inside its child context. A downstream full-outer model substituted into that target fails information-flow validation. |
| P16 | The final cap barrier has no path back to fitting or tuning. Its parents cover all outer-held-out factor shards. Missing, duplicated or misaligned shards fail. |
| P17 | No full-cohort final refit is present unless explicitly requested under a new contract. Checkpoint reuse preserves the logical graph and reports reduced execution work separately. |
| P18 | With folds fixed, mutate outer-held-out covariates, exposures, observation indicators and outcomes within the valid schema: all outer-training objects and selection remain unchanged. Separately mutate those same data roles inside an inner validation set: that split's train-side preprocessing, fits, thresholds and targets remain unchanged; all other dependency-permitted changes may occur, including scores, ensemble weights, parent full fits/thresholds/targets/refits/predictions and other inner partitions whose training sets contain the edited rows. A metadata-only test cannot establish runtime isolation. |

## P3. Resource and inference cases

| ID | Required property |
|---|---|
| P19 | Recompute the worked byte ledger independently: shared 76,388,608 bytes, worker 452,846,592 bytes, 2 GiB/1 GiB/512 MiB admission of 3/1/0 workers under the stated reserve and overhead. |
| P20 | A parent out-of-fold buffer survives while a child fits. Counting only the child's design matrix must fail the lifetime-ledger check. Training and evaluation buffers are both charged. |
| P21 | Borrowing a buffer shares one ownership charge; materialising a copy adds its full capacity. Unknown encoded width or solver workspace prevents strict resource admission. |
| P22 | A nonempty task that cannot fit fails before dispatch. Reducing fold count, learner candidates or inner isolation is not an admissible resource repair. |
| P23 | Exact quantile scratch and write staging consume memory/storage. Approximate quantiles cannot substitute for type 7. The final phase is separately checked after learner workspace release. |
| P24 | Truncated files, stale digests and absent completion markers fail checkpoint reuse. Peak storage includes an existing output, its temporary replacement and retained parent artefacts. |
| P25 | Use the analytic 0.99-cap counterexample in the inference document to demonstrate that cross-fitting alone cannot recover the causal mean with a persistently wrong Q. This is a population calculation, separate from fitted simulation. |
| P26 | An inference plan with only a fold seed and no realised split identity, score, weight premise or theorem reference remains incomplete. An outer split across members of the same cluster is invalid. |
| P27 | Contrast variance uses aligned participant/cluster contributions. A variance computed from F fold means fails the declared contract. Degenerate limiting variance receives an explicit status. Multiple unavailable reasons remain visible. |
| P28 | Two nuisance rates merely O(K^-1/4) do not automatically satisfy an o(K^-1/2) remainder condition. A cross-validation loss cannot upgrade an asserted convergence condition to verified evidence. |
| P29 | Reject attaching an uncapped interval to a capped point estimate. An interval-required uncapped plan remains conditional with inference_basis unknown until its theorem and implementation validation exist. |
| P30 | Expand the fully uncapped E6 graph: 140 bundles, 2,520 logical fits, 2,220 after root/child reuse, 1,755 after both reuse rules, 390 selected-model prediction requests, 130 occasion-level factor tasks and no cap reductions. Both training and final factors remain raw. Remove quantile scratch from the resource ledger. |

## P4. Evidence progression

All P01–P30 begin as `specified`. `Implemented` requires a named validator, graph builder or controlled execution test. `Passed` requires retained results against an identified version. The 27 G1 cases remain a separate catalogue; G2 neither replaces them nor marks them passed. Subsequent fitting, coverage studies and memory benchmarks require their own predeclared validation protocol and authority.

The [staged validation programme](staged-validation.md) separates exact cases from fitted statistical experiments, larger benchmarks and systems stress. SV0–SV3 name stages rather than extra acceptance cases; all P01–P30 retain their current evidence states.

Document integrity checks can verify arithmetic, local links, catalogue IDs and prose. Those checks establish the consistency of the specification, not a correct validator, a bounded Rust runtime or valid empirical intervals.
