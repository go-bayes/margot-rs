# G1 foundations

These documents define a proposed first Rust LMTP analysis and the interfaces needed to implement it. Read them in the following order:

1. [First supported analysis](first-analysis.md): the question, population, observation schedule, weighting and scope.
2. [Mathematics](mathematics.md): notation, identification boundary, policy laws, censoring recursion, weighted inference and regularisation.
3. [Contracts](contracts.md): data, learner, prediction, result and recovery interfaces.
4. [Validation catalogue](validation.md): deterministic cases, rejection cases and later numerical, statistical and performance evidence.

The first profile uses two exposure occasions, a three-level ordinal exposure, a one-level decrease policy and a natural-course comparator. Baseline weights and monotone dropout are part of the initial design. The mathematical reference and the named capped analysis profile have distinct guarantees and result identities.

For discrete-time survival and competing-risks cumulative incidence, see [Discrete-time survival and competing risks](survival.md). The derivation covers absorbing risk sets, single-pass stage-one laws, backward SDR, RMST/RMTL influence functions and monotone curve projection.

For conditional effects by baseline characteristics, see [Subgroup effects and prespecified curves](baseline-policy-heterogeneity.md). The proofs cover participant scores, fitted nuisance functions, subgroup contrasts, clustered projection inference, held-out policy-value evaluation and prioritisation curves.

For the Rust components and tests that implement these specifications, see the [implementation and test catalogue](../implementation/progress-and-test-catalogue.md).

## Requirements and corresponding tests

A change to an equation, weight meaning, observation event, policy law or fitting risk set requires corresponding changes to the contracts and validation catalogue.

| Requirement | Mathematical location | Contract location | Initial evidence cases |
|---|---|---|---|
| Population, weights and paired uncertainty | M1, M5, M6 | C1, C4, C6 | M06–M10, L01 |
| Policy law and probability guards | M3 | C3 | M02, M15, C03 |
| Censoring and unavailable values | M1, M4 | C2, C3 | M03–M05, C02, C07 |
| Identification and sequential robustness | M2, M4 | C1, C6 | M05, M13, M14 |
| Regularisation and inference availability | M7 | C3, C5, C6 | M11, M12, C06 |
| Learner types, support and isolation | M6, M7 | C4, C5 | C04, C05, C08, L01–L04 |
| Recovery and resource limits | Declared execution contract | C7 | V4 computational protocol |

M1–M7 name sections in the mathematics document; C1–C7 name sections in the contracts document. The final column names test cases or sections in the validation catalogue.

The [G2 planning documents](../planning/README.md) specify a validator and expanded execution plan using invented metadata. The plan must expose the number of fits required by strict nesting, the lifetimes of retained models and arrays, and the resource limits. The statistical choice must remain visible when it determines computational cost.

The capped profile currently supplies point estimates and an explicit unavailable causal-interval status. Estimated weights without a supported weight mechanism and complex survey designs require further inferential work. Uncapped reference identities provide mathematical tests. No speed, memory-use or coverage claim is established until the corresponding implementation and evaluation exist.
