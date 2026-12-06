# G2: validation and execution planning

G2 makes the cost and prerequisites of the G1 analysis inspectable before fitting. A validator should report what it knows, expand the statistical work without weakening isolation, and schedule that work only within an explicit resource contract. Outer cross-fitting has a separate inferential role, with conditions that cannot be certified from schema checks.

The planning specifications cover the following topics.

1. [Validator](validator.md): inputs, evidence states, ordered checks, information access, component identity and diagnostics.
2. [Execution plan](execution-plan.md): the two-occasion dependency graph, definitions of tasks, exact statistical-task counts and recovery.
3. [Resources](resources.md): ownership, array lifetimes, admission formulas, worked memory and storage bounds, and measurement obligations.
4. [Cross-fitting and inference](cross-fitting-inference.md): the candidate uncapped confidence-interval argument, cluster handling and the separate difficulty introduced by persistent caps.
5. [Acceptance catalogue](validation.md): 30 cases for testing a planner implementation.
6. [Staged validation](staged-validation.md): explicit sample sizes, statistical complexity, learner workload, replication and resource requirements for future experiments.
7. [LMTP reference validations](lmtp-validation-reference.md): source-linked upstream comparisons and the joint statistical/systems objectives.
8. [Early learner roadmap](learner-roadmap.md): useful learner families developed in parallel and admitted under a versioned extension contract.
9. [Post-`v0.4.1` roadmap](v0.4-roadmap.md): prioritised sequence after `v0.4.1` (cross-platform CI and prebuilt release binaries, extensible high-level `margot_rs_*` R functions, and applied registered studies).

The worked capped tuned design expands to 3,420 logical fit requests and 2,970 unique candidate fits under the proposed root/child reuse rule. Optional terminal-Q sharing reduces that count to 2,505. The fully uncapped reference has its own graph and counts. Under the invented allocation envelopes, 2 GiB admits three simultaneous fold workers. Neither quantity is a performance measurement. The statistical graph is fixed by the specification; concurrency and verified component reuse can reduce peak resource use without changing the declared fitting procedure.

G2 preserves the target, observation schedule, weight definitions and cap rules from the [G1 foundations](../foundations/README.md). The planner distinguishes the causes of zero contributions and separates fixed combination weights from data-driven ensemble selection.

The [implementation and test catalogue](../implementation/progress-and-test-catalogue.md) identifies the planning, fitting and reporting capabilities available in the workspace.

## Interpreting a plan

Logical requests, unique fits, resumed work and actual attempts have distinct counts. Report measured resource use separately from the requirements calculated for an illustrative allocation envelope.

For the fully uncapped, weighted and censored graph, an inferential justification requires an algorithm-specific remainder proof under the stated cluster assumptions and validation of the implementation. The decomposition and cap counterexample describe theoretical properties. Empirical interval coverage requires separate evaluation.
