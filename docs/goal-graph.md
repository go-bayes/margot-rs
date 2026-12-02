# Goal graph for `margot-rs`

The twin objectives are statistical performance at least comparable to `lmtp`, with improvements demonstrated where possible, and faster execution with efficient, bounded and memory-safe Rust implementations. A command-line interface exposes the workflow to external clients. The first major milestone is a complete run with a small learner library. Additional learners can develop against the same interfaces as the core pipeline matures.

The [G1 foundations](foundations/README.md) define the initial two-occasion analysis. The [G2 planning specification](planning/README.md) describes its validator and execution plan. The [implementation and test catalogue](implementation/progress-and-test-catalogue.md) records which parts of the roadmap the engine implements.

## Dependencies

Solid arrows identify prerequisites for completing a goal. Where several arrows enter a goal, all incoming prerequisites are required. Dashed arrows identify optional extensions. Component development and review can overlap before a prerequisite is complete.

```mermaid
flowchart TD
    G1["G1 · Define the first supported analysis<br/>Data, learner and result contracts"]
    G2["G2 · Validate specifications<br/>Produce an inspectable execution plan"]
    G3["G3 · Build the data and policy layer<br/>Histories, masks, weights and policy laws"]
    G4["G4 · Establish baseline Rust learners<br/>Weighted averages and regressions"]
    G5["G5 · Verify SDR and inference<br/>Use externally computed nuisance predictions"]
    G6["G6 · Add cross-fitting and ensembles<br/>Reproducible folds and recorded failures"]
    G7["G7 · Build bounded execution<br/>Scheduling, checkpoints and recovery"]
    G8["G8 · Complete a Rust LMTP run<br/>Generated data to estimates and inference status"]
    G9["G9 · Validate the complete pipeline<br/>Statistical behaviour, speed and peak memory"]
    G10["G10 · Connect clients and reporting<br/>Inspect, run, resume and export"]
    G11["G11 · Prepare an experimental release<br/>Reproducible examples and stated limits"]
    G12["G12 · Develop extensible learners early<br/>Regularised regression, forests and boosting"]
    G13["G13 · Extend estimation methods<br/>TMLE, survival and GRF as separate projects"]

    G1 --> G2
    G1 --> G3
    G2 --> G7
    G3 --> G4
    G3 --> G5
    G4 --> G6
    G5 --> G8
    G6 --> G8
    G7 --> G8
    G8 --> G9
    G8 --> G10
    G9 --> G11
    G10 --> G11
    G1 --> G12
    G2 --> G12
    G3 --> G12
    G12 -.-> G6
    G12 --> G9
    G11 -.-> G13
```

## Completion criteria

| Goal | Evidence required for completion |
|---|---|
| G1: Supported analysis and contracts | Specify the causal estimand, supported exposure and policy classes, temporal ordering, terminal outcomes, censoring, weight meanings and clustering. Define typed data, learner and result interfaces; separate analysis choices from execution settings. Record numerical tolerances and the evaluation protocol before comparison runs. |
| G2: Validator and plan | Invented metadata produce a deterministic resolved plan. Invalid histories, incompatible learner responses and unsupported policies produce errors naming the affected fields. The plan shows folds, learners, seeds, profile-specific logical and unique task counts, allocation lifetimes, thread limits, storage requirements and inference status. |
| G3: Data and policy layer | A chosen columnar representation maintains row identity, original missingness, outcome-specific risk sets and histories. Policy transforms and the corresponding exposure-ratio construction agree with independently derived examples. Allocation measurements identify copies and materialised arrays. |
| G4: Baseline learners | Weighted averages, linear and logistic regression, and categorical probability learners pass independent numerical cases, including rank deficiency, separation, extreme weights and declared failures. Response contracts distinguish binary labels, categorical domains and unrestricted regression targets. Rust dependencies and enabled features satisfy the runtime policy. |
| G5: SDR and inference | Sequentially doubly robust (SDR) recursion agrees with independently derived small examples using fixed nuisance predictions. Influence-function contributions, contrasts, population weighting and cluster aggregation pass separate checks. Dependence between estimates for the same participants is included in contrast uncertainty. |
| G6: Cross-fitting and ensembles | Saved folds reproduce predictions. Clusters stay within folds. Preprocessing and ensemble selection use only the permitted training data, with inner validation where required. Adopt and validate the core combination rule, including all-zero solutions. Failed learners, combination weights and the all-learners-failed case remain inspectable. |
| G7: Bounded execution and recovery | A shared resource budget governs concurrency, including threads used by learners. Deliberately interrupted fixture tasks resume to the same declared numerical tolerance as uninterrupted tasks. Stale or incompatible checkpoints are rejected. Resource requests that cannot fit the budget fail before dispatch where predictable. |
| G8: Complete Rust run | A reproducible generated-data example passes through preparation, nuisance fitting, SDR estimation and inference, then produces versioned results and diagnostic records, including explicit inference availability. The initial capped profile returns point estimates with causal intervals unavailable. The runtime uses the selected Rust implementations throughout. |
| G9: Complete-pipeline validation | Compare the supported profile and practical learner library with version-pinned `lmtp` validations. Require prespecified statistical adequacy/non-inferiority and measured speed/memory benefits; keep changes in fitting procedure explicit. An estimator-specific justification precedes any advertised causal interval; simulation coverage alone cannot establish a general theorem. Known-effect simulations evaluate bias and, for an explicitly justified candidate interval, coverage under declared scenarios, including nuisance-model misspecification and weak support. Component experiments measure total wall time and peak memory for matched statistical work; complete-estimator comparisons record every procedural difference. Claims remain point-estimation-only until a Rust interval is justified, with interval delivery recorded as an unmet capability. Results, failures and unresolved limits are retained against acceptance criteria set before evaluation. |
| G10: Interface and reporting | A client requests a validated plan, starts and resumes the runner, and displays failures. Versioned results support estimates, available intervals or explicit unavailable-inference reasons, support summaries and exports. Interface code contains no duplicate estimator logic. |
| G11: Experimental release candidate | Review confirms agreement between the implementation, supported capability matrix, reproducible examples, compatibility policy and validation results. A clean installation reproduces the documented workflow. Publishing a release remains a separate action. |
| G12: Early extensible learners | Regularised regression, regression/probability forests and gradient boosting develop in parallel against the G1 contract, G2 planner schemas and G3 data views. Each capability independently meets the response, weight, convergence, isolation, reproducibility and memory requirements before G6 uses it. Internal tuning and early stopping are declared graph work. G6 owns the core combiner; G12 may add a separately validated NNLS-compatibility variant. Algorithmic weighting refinements require review before learner admission. |
| G13: Additional estimators | Targeted maximum likelihood estimation (TMLE), survival estimators and generalised random forests (GRFs) each receive their own mathematical specification, implementation goals and validation programme. They are separate extensions. |

## Working order

G1 defines the proposed analysis. G2 specifies how the interface represents that analysis, including recursive fitting tasks, resource requirements and inference status. G3 supplies the data layer. G7 uses the G2 plan to schedule work within the execution budget. With a common data contract, baseline learners (G4) and estimator arithmetic (G5) can be tested independently.

The planning portion of G10 can be prototyped as soon as G2 is usable; complete interface integration depends on G8. G12 specifications can begin with G1/G2, and numerical prototypes can begin once G3 provides stable data views; G4 reference learners help verify shared numerical kernels. Validated G12 learners can be added to G6 individually, before G8 or G9 is complete. G8 requires a small functioning ensemble. The first complete pipeline can therefore precede forests and boosting, while a claim of parity with the practical `lmtp` ensemble requires those richer comparisons. The [early learner roadmap](planning/learner-roadmap.md) separates candidate learners, the combiner and hidden tuning work.

The [staged validation programme](planning/staged-validation.md) develops the theoretical route to G9: exact checks, statistical behaviour across sample sizes and complexity settings, larger benchmarks, then systems stress. Its proposed dimensions and replication counts await a frozen execution protocol; the programme does not mark G9 complete.

G8 establishes that the components work together. G9 establishes the evidence for both project objectives against [the LMTP reference validations](planning/lmtp-validation-reference.md), including statistical behaviour and computational cost. G11 packages that evidence for experimental users.

## Requirements throughout development

- Measure runtime, allocation and peak memory from the first numerical component. G9 adds complete-pipeline evidence; performance work begins earlier.
- Audit dependency features, foreign-code bindings and unsafe Rust as dependencies change. Memory safety and bounded memory consumption require separate checks.
- Keep policy laws, weight meanings, observation masks and failure behaviour explicit. Optimisation must retain the declared estimator and inference procedure.
- Keep generated fixtures independent of participant records. Numerical comparisons with existing packages are evidence to investigate; mathematical derivations resolve known reference defects.

The [scope](scope.md) records candidate libraries and the initial methodological boundaries.
