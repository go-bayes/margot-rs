# Staged validation at a glance

The [staged validation programme](staged-validation.md) begins with exact arithmetic checks, then examines how results change with sample size, statistical difficulty and computational work. Each comparison varies one of these dimensions at a time or specifies their interaction. Comparisons with `lmtp` cover statistical performance, speed and memory use. The 100,000-participant example illustrates a larger benchmark.

| Section | Validation question or requirement |
|---|---|
| S1. Scope and quantities | Define the statistical and computational objectives for the two-occasion analysis. Distinguish participant count, independent clusters and independent simulation replications. |
| S2. Four stages and their progression | Move from finite arithmetic to statistical evaluation, larger benchmarks and systems stress, with evidence needed at each transition. |
| S3. Explicit dimensions of complexity | Define proposed settings for data width, functional form, support, observation, weights, clustering and outcomes. |
| S4. Select scenarios without multiplying every setting | Use a reference law, individual changes and prespecified interactions, with correctness and assumption violations separately labelled. |
| S5. Vary computational work separately | Progress from supplied functions to fixed learners and tuned ensembles; expose the resulting fit counts and aggregate resource cost. |
| S6. Replication, comparisons and performance measures | Choose repetition counts for Monte Carlo precision and retain failed attempts in the evidence. |
| S7. Truth and timing records | Derive independent causal targets and measure equivalent computational work. |
| S8. Protocol required before execution | Freeze laws, methods, criteria, counts and authority before any experiments; preserve all current evidence states. |
