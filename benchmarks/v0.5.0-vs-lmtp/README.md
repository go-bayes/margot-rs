# `margotrs 0.5.0` vs R `lmtp 1.5.4` Synthetic Benchmark

Reproducible synthetic benchmark comparing `margotrs 0.5.0` (`margot-rs 0.5.0`) against R `lmtp 1.5.4` (`SuperLearner 2.0.42` with `SL.mean`, `SL.glmnet`, `SL.ranger`, and `SL.xgboost`) under R `4.6.2`.

## Contents

- `dgp.R`: synthetic two-wave nonlinear data generators (Part A exact analytically enumerated oracle truth; Part B $p = 51$ scaling generator).
- `measure_rss.py`: process-group and descendant RSS sampler (50 ms polling).
- `run.R`: Part A ($R = 100$ cohorts, $N = 2{,}000$, matched 5 workers/threads) and Part B ($N \in \{1\text{k}, 5\text{k}, 20\text{k}, 40\text{k}\}$ at $M = 1$; $M \in \{1, 5, 10\}$ at $N = 5\text{k}$; 5 and 14 Rust threads vs 5 R workers) benchmark runner.
- `summarise_and_plot.R`: generates `part_a_summary.csv`, `part_a_paired.csv`, `part_b_summary.csv`, and the comparison figures used in `site/validation.qmd`.
- `results/`: measured summary CSVs and software version provenance (`provenance.txt`).

## Reproducing

The published numbers in `results/` were recorded under R `4.6.2` with CRAN `lmtp 1.5.4`, `ife 0.2.5`, `SuperLearner 2.0.42`, `glmnet 5.2`, `ranger 0.18.0`, `xgboost 3.2.1.1`, `margotrs 0.5.0`, and `margot-rs 0.5.0 (schema 1)` (see `results/provenance.txt`).

Export single-threaded learner environment variables before starting R so `future::multisession` outer-fold workers do not oversubscribe CPU cores:

```sh
export R_RANGER_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1

# Quick smoke check (1 replicate + small scaling cell)
Rscript run.R --test --out-dir /tmp/bench-smoke

# Full Part A and Part B runs
Rscript run.R --part a --replicates 100 --n-a 2000 --threads-matched 5 --r-workers 5 --out-dir /tmp/bench-part-a
Rscript run.R --part b --threads-matched 5 --threads-full 14 --r-workers 5 --out-dir /tmp/bench-part-b

# Summarise and render figures from Part A and Part B outputs
Rscript summarise_and_plot.R \
  --part-a-dir /tmp/bench-part-a \
  --part-b-dir /tmp/bench-part-b \
  --out-dir /tmp/bench-summary
```
