# G2 memory and resource budgets

The worked examples use invented dimensions and declared allocation envelopes to calculate resource requirements.

## R1. What the budget covers

An analysis receives a budget B bytes for the engine's aggregate resident memory, a thread-token budget P, a storage quota and an I/O concurrency limit. The resource ledger distinguishes shared resident inputs, resident artefacts kept between tasks, task-private allocations, model handles, temporary writes and a safety reserve. A byte is charged once to its owner. Multiple references to a shared buffer do not multiply its charge; a materialised copy does.

A proposed admission rule at schedule state s is

$$
M_{\mathrm{shared}}+M_{\mathrm{runner}}+M_{\mathrm{live}}(s)+\sum_{j\in\mathrm{active}(s)}M_j+M_{\mathrm{reserve}}\le B.
$$

Here M_live contains retained allocations outside the active task reservations; each M_j contains that task's private high-water allocation. Worker-level envelopes can instead include all of a worker's retained context arrays and active task allocations. When using those envelopes, remove the same arrays from M_live. Summing every task's lifetime allocation is not a peak-memory calculation; taking only the largest learner allocation misses live parent contexts and concurrent workers.

For each component, distinguish an audited upper bound, an empirical estimate and an unknown allocation requirement. A strict admissible plan needs enforceable bounds for every resident component. An empirical estimate can support an exploratory resource plan but cannot certify a hard ceiling. In the present theoretical work all backend-specific bounds remain proposed obligations. A plan using the invented envelopes below is therefore conditional.

The initial scheduling proposal uses one process with shared immutable columns and a bounded number of fold workers. Each candidate fit uses one learner thread; nested libraries must respect the same token budget. Multiple worker processes would require charging process-private copies and their caches separately. Memory-mapped files may consume resident pages; their mapped size and access pattern cannot be treated as free memory. Allocator fragmentation, runtime stacks, decompression and operating-system accounting require measurement and a reserve. Rust memory safety alone does not establish a resident-memory ceiling.

## R2. Required allocation and lifetime records

Every materialised artefact declares element type, shape, allocated capacity, validity/state storage, alignment, ownership and last consumer. A learner reports the maximum encoded feature width, simultaneous design matrices, solver workspace, model size and prediction workspace. Sparse storage includes indices and offsets. A categorical feature can expand into several columns; planning uses the maximum encoded width, not the source column count.

The reference schedule processes nested contexts depth first. A parent's out-of-fold buffers remain live while a child is fitted. After the child's targets and any reusable components have been committed, the child arrays can be released. The parent must not retain every child's solver workspace. Shared mechanisms across arms either remain charged while needed or are reloaded under a charged I/O/model reservation.

The exact type-7 quantile must be preserved. The first resource model permits an in-memory scratch copy for selection on one arm's full factor pool at a time, or an explicitly budgeted exact external selection algorithm. Approximate streaming quantiles are a different numerical contract. Stored zeros remain part of the pool, and non-finite required factors fail before selection.

## R3. A worked PooledQuantile99 envelope

Suppose the invented cohort has n=100,000 participants, no clustering, 80 numeric columns after encoding, and the tuned example F=5, V=5, C=3, T=2 and A=2. Let D=3 be exposure-domain size. Use Float64 values and 64-bit row indices. The resident-frame encoding uses only fixed schema declarations; learned transforms remain partition-specific and their outputs consume the adapter envelope. The example assumes the stated 80-column bound covers those outputs. Equal participant folds give 80,000 outer training rows and 64,000 inner training rows. These equal sizes are properties of the example; cluster plans must use actual or conservative maximum row counts.

The resident shared-frame envelope is 8np+40n+8 MiB, where p=80, the 40n term reserves row metadata and masks, and 8 MiB reserves schema/manifests. This gives 76,388,608 bytes. The envelope assumes all retained numeric/source columns fit inside the declared p columns; extra source columns, strings, original missingness buffers or dictionaries must be charged separately. It does not assert that an arbitrary Arrow table occupies that size.

For a context, let m count its training rows plus its evaluation rows. Reserve the following buffers, conservatively sized to m even where a smaller risk set would suffice:

| Buffer | Bytes |
|---|---:|
| Row indices | 8m |
| Selected g/q probabilities over T occasions | 8m T(D+1) |
| Raw joint factors for A arms | 8m A T |
| Observed and shifted Q predictions | 16m A T |
| Augmented target buffers | 8m A(T+1) |
| Candidate out-of-fold prediction buffers | 8m C[T(D+1)+AT] |
| Exact quantile scratch for one arm | 8m T |
| Active case weights and response | 16m |
| Observation and factor states | 8m |

For the stated dimensions, this is 544m bytes. With depth-first evaluation, reserve root and one child context together. Their training-plus-evaluation sizes are 100,000 and 80,000, giving 97,920,000 bytes. Counting only their training rows would understate the reservation because validation prediction buffers also occupy memory.

The hypothetical learner adapter additionally reserves one sequential preprocessing/fit/prediction envelope of three dense Float64 matrices on the largest training set: 3 times 8 times 80,000 times 80 = 153,600,000 bytes. That amount is an adapter requirement for this example, not a general bound for QR, iterative solvers or a selected crate. The adapter must bound all non-context allocations for preprocessing output, active design matrices, fitting workspaces, prediction workspaces and materialised shifted views within that amount. Those phases run sequentially; the reservation is their maximum simultaneous allocation, not three additional allowances. Existing context output buffers are already charged. An adapter exceeding the envelope must request more memory before execution.

Load at most one ensemble of C model handles at a time. Each handle, including its resident prediction state, must occupy at most 96 MiB/C (32 MiB for this example); unload it before loading another ensemble. A fit under construction is included in that live-handle limit or in the charged algorithm envelope. Model-size bounds here concern resident memory, independently of the illustrative serialised bound in R4. I/O and serialisation buffers receive 64 MiB per worker, and worker overhead receives 32 MiB. The complete worker envelope is therefore

$$
W=97{,}920{,}000+153{,}600{,}000+(96+64+32)2^{20}
=452{,}846{,}592\ \mathrm{bytes}.
$$

Let the engine budget be 2 GiB, runner overhead 128 MiB and the reserve the ceiling of 20% of B. With four thread tokens and one thread per worker, the admitted worker count is

$$
\min\left\{F,P,\left\lfloor\frac{B-M_{\mathrm{shared}}-M_{\mathrm{runner}}-M_{\mathrm{reserve}}}{W}\right\rfloor\right\}=3.
$$

This schedules five outer folds in waves; it does not change their statistical definitions. Global M_live is zero between fold tasks only because E5 requires completed outer-held-out components to be committed to storage and released, while all live parent/child arrays are included in W. If an adapter instead needs one additional dense 80,000 by 80 matrix beyond the declared envelope, W increases by 51,200,000 bytes and the 2 GiB example admits only two workers. The three-worker figure is conditional on the complete declared lifetime and workspace contract.

Under the same envelopes a 1 GiB budget admits one worker, while 512 MiB admits none. The latter result is `resource_budget_infeasible`. A caller may explicitly choose a smaller-allocation implementation that computes the same contract, or increase the budget. The engine cannot reduce the number of folds, discard learners or weaken inner isolation to fit.

The [staged validation programme](staged-validation.md) places this n=100,000, p=80 calculation among several proposed sizes and complexity settings. Every changed workload needs a fresh ledger. The example is neither a minimum participant count nor a measured performance guarantee.

## R4. Final evaluation and storage

The final threshold barrier follows the release of learner workspaces. One conservative final-phase allocation loads all arms' raw factors (8nAT), observed/shifted Q predictions (16nAT), two rolling augmented-outcome buffers per arm (16nA), and up to three cluster totals per participant (24n, bounding K by n). Exact quantile scratch adds 8nT for one arm; I/O adds 64 MiB. The example's numerical arrays occupy 16,800,000 bytes, in addition to shared/runner/reserve and I/O charges. That phase fits inside the example's 2 GiB envelope. Original outcome and population weights remain in the already charged shared frame. Additional retained outputs require separate charges or streaming.

Logical storage is separate from resident memory. The plan lists each retained file's worst-case uncompressed bytes, headers, checksum/metadata allowance and overlapping temporary write. Compression savings cannot support admission unless the codec has a proven bound. A committed destination and its replacement may coexist during an atomic update. Interrupted scratch files consume quota until verified cleanup.

For example, retaining all 3,420 candidate models under an invented maximum serialised size of 8 MiB each would require 26.71875 GiB for models alone, before equivalent-request reuse. All candidate full-context refits number 570 under the conservative logical count, or 4.453125 GiB at that same bound. Neither quantity includes predictions or write staging, and neither is a peak estimate for a reclaiming schedule. The actual storage quota remains unresolved until the retention policy and serialisation bounds are supplied. The plan must show the maximum simultaneous retained files under that policy, not only the sum of final outputs.

## R5. Admission, cancellation and measured evidence

Reserve resources before a task starts, release them after all live references end, and keep cancellation cooperative through fitting, prediction and I/O. A request for an unbounded expansion fails before allocation. If an allocation bound is exceeded, record the responsible component and fail safely where the runtime can recover; a process killed by the operating system is recovered from committed components, not described as a caught Rust error.

Deterministic reductions use a declared order or reproducible algorithm. More workers may change wall time; they must not change folds, seeds, tuning targets, the cap operator or the requested estimator. Exact bitwise identity across architectures is not promised. Measure actual aggregate peak resident memory, per-task allocations, fit/predict time, serialisation and I/O before endorsing a backend bound. The 20% reserve is an illustrative planning choice, not a validated universal allowance.

## R6. Resource change for the uncapped reference

E6 removes training and final quantile scratch. A conservative uncapped layout may retain the same upper capacities for other context arrays, including unused occasion slots, without evaluating unused predictions. Removing 8T bytes per context row from the worked envelope gives 528 bytes per row and a worker reservation of 449,966,592 bytes. The final phase removes its 1,600,000-byte quantile scratch. Admissions remain 3/1/0 for the three illustrative budgets. More compact context layouts may reduce these bounds after their ownership and lifetimes are specified. Keeping excess capacity is a memory bound, not additional statistical work.
