# Scope and first experiment

The project aims to match or improve on the statistical performance of `lmtp` and to reduce runtime while bounding memory use. Each component of the longitudinal estimator requires independent validation.

## Runtime requirements

The estimation runtime uses Rust and avoids dependencies on Python and C++ libraries. External clients call the engine through its command-line interface.

The component boundaries, libraries and milestones below are proposals. None establishes that a statistical method, library or execution path has been validated.

## Proposed components

| Component | Responsibility |
|---|---|
| Preparation | Measurement rules, eligibility, original missingness, histories, observation masks and weights |
| Learners | Explicit response types, fitting weights, prediction buffers, convergence and failures |
| Ensemble learning | Saved folds, training-only preprocessing, validation predictions and declared combination rules |
| Estimation | Policy application, exposure and observation components, backward regressions, contrasts and inference |
| Runner | Resolved execution settings, bounded scheduling, explicit storage and verified recovery |

The library should also accept externally computed nuisance predictions so that tests can check estimator arithmetic without fitting learners. Reporting functions should consume stable results without changing estimates or inference.

A client calls the Rust library through a separate executable. A versioned specification would describe the requested analysis; structured messages would report validation errors and progress. Columnar files would store large arrays. Engine validation would define configuration semantics for every caller.

## Reuse candidates

| Candidate | Potential use | Required check |
|---|---|---|
| [arrow-rs](https://arrow.apache.org/rust/arrow/) | Canonical columns and file interchange | Layout, feature selection and codecs |
| [Polars](https://docs.pola.rs/) | Preparation at a defined boundary | Conversions, allocations and the dependency graph |
| [faer](https://docs.rs/faer/latest/faer/) | Linear algebra | Numerical behaviour and control of threads |
| [Rayon](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html) | Parallel computation | One coordinated thread and memory budget |
| [Linfa](https://docs.rs/linfa/latest/linfa/) | Starting points for regression learners | Weights, response semantics and convergence |
| [SmartCore](https://docs.rs/smartcore/latest/smartcore/) | Starting points for trees and forests | Weighted probabilities, fitting behaviour and memory use |
| [Perpetual](https://docs.rs/perpetual/latest/perpetual/) | Gradient boosting | Independent statistical tests and integration |

The table lists candidates for future development. The [dependency audit](implementation/dependency-audit.md) lists the packages used in the workspace. A Rust interface can wrap foreign code. Inspect transitive dependencies and enabled features, including file compression, before claiming a Rust implementation throughout the runtime. Pure Rust dependencies can also contain unsafe Rust; review the safety boundary separately from the implementation language.

## Learners to develop

Weighted averages, linear and logistic regression, and a categorical/multinomial probability learner provide the first numerical references. Develop weighted regularised regression, regression/probability forests and gradient boosting alongside the core, admitting each capability when its contracts pass. The [early learner roadmap](planning/learner-roadmap.md) replaces a serial elastic-net/forest/boosting queue with parallel development and a versioned extension contract. Evaluate existing Rust implementations and contribute missing general capabilities where practical. NNLS is a separate ensemble combiner; lasso is a penalised regression learner.

Responses need distinct contracts. Binary probability models, categorical probability models, unrestricted continuous regression and fractional-response regression have different requirements. Earlier LMTP backward regressions can use pseudo-outcomes outside the original outcome range. An interface that accepts binary labels alone cannot perform those regressions.

Fitting weights, weights defining the target population and observation adjustments also need separate meanings. Each stage must declare how it uses each weight.

## First proposed experiment

Build a specification validator and a generator for a resolved execution plan. Use invented metadata, with no participant records or learner fitting. The experiment should distinguish the study specification from computational settings and expose unresolved requirements as structured diagnostics.

The experiment is complete when the same specification produces the same plan; invalid node references and conflicting timing rules receive informative errors; unsupported capabilities are reported; and a caller can distinguish validation failure from a runnable task. For example, if a history for an exposure includes an outcome measured later, validation should identify the conflicting nodes and their declared times. Causal identification, data readiness and fitting authority require separate review.

An adapter for another specification format requires an explicit mapping to the planner schema.

## Subsequent milestones

1. Validate sequentially doubly robust (SDR) estimation using externally computed nuisance components, contrasts between policies and weighted or clustered inference against independent calculations. Contrasts must account for dependence between estimates from the same participants.
2. Complete a generated-data workflow with a small learner library and reproducible resampling.
3. Add ensemble learning, retaining individual learner failures and all-candidates-failed outcomes.
4. Measure runtime and total peak memory under matched statistical work; then optimise allocation, scheduling and compatible reuse.
5. Admit richer learners throughout development after their individual validation; compare the practical ensemble against `lmtp` under the [reference plan](planning/lmtp-validation-reference.md). Expand estimation methods only after their separate contracts and validation. Targeted maximum likelihood estimation (TMLE), survival outcomes and generalised random forest (GRF) estimation remain separate milestones.

The [G1 foundations](foundations/README.md) refine the first profile to two exposure occasions with a three-level exposure, a one-level decrease policy and a natural-course comparator. Continuous outcomes come first; binary outcomes require their own acceptance cases. Monotone censoring, baseline population weights and clustered observations are included. The capped profile currently withholds causal intervals pending a separate inferential justification. Policy classes and exposure-ratio methods have explicit contracts and test specifications. Supporting a study in the interface does not establish that its estimator is implemented.

Where a reference package has a known defect, mathematical verification must resolve the disagreement. Synthetic data that exercise a workflow need additional scenarios with known causal effects before they can assess estimator bias or interval coverage.
