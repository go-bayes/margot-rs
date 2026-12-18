# `margotrs 0.9.1` vs R `lmtp 1.5.4` Multi-Regime Synthetic Benchmark

Reproducible multi-regime synthetic benchmark comparing `margotrs 0.9.1` (`margot-rs 0.9.1`) against CRAN `lmtp 1.5.4` (`SuperLearner 2.0.42` with `SL.mean`, `SL.glmnet`, `SL.ranger`, and `SL.xgboost`) across all major estimation workflows shipped in `v0.6.0`–`v0.9.1`:

1. **Discrete ordinal LMTP (`N = 5,000` and `N = 10,000`, `p = 51`, 5×5 folds)**
2. **Wide high-dimensional LMTP (`N = 5,000`, `p = 250`, 5×3 folds)**
3. **Outcome-wide batch with shared law store (`M = 10` outcomes, `N = 2,000`, `p = 51`, 5×5 folds)**
4. **Continuous-exposure shift (`+0.5`, bounded `[-2, 6]`, `N = 5,000`, `p = 50`, 5×3 folds)**
5. **Discrete-time survival (`tau = 4` intervals, horizons `1:4`, `N = 2,500`, `p = 40`, 5×3 folds)**
6. **Stacked / nested target-trial clustered LMTP (`1,000` clusters × 4 trials = `4,000` rows, `p = 50`, 5×3 folds)**

Also records the `v0.9.0` → `v0.9.1` head-to-head bit-identical engine speedup table (`results/v090_vs_v091.csv`, 10-core Apple Silicon arm64) and strong thread-scaling parity table (`results/thread_scaling.csv`, 1, 5, 7, and 10 threads on `N = 2,000`, `p = 30`, `five_fam_xbart`).

## Contents

- `dgp.R`: synthetic data generators for discrete, continuous, survival, and nested-trial clustered panels.
- `measure_rss.py`: process-group and descendant RSS sampler (50 ms polling).
- `run.R`: executes all seven regimes for `margotrs` (`trees_4fam` and `five_fam_xbart` at matched 5 threads and 14 workstation threads) and CRAN `lmtp 1.5.4` (5 `future::multisession` workers with single-threaded learners).
- `summarise_and_plot.R`: produces summary CSVs and the 300-dpi comparison figures used in `site/validation.qmd`.
- `results/`: measured CSV tables and software provenance (`provenance.txt`).

## Reproducing

```sh
export R_RANGER_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1

# Fast smoke test (scaled cohort sizes across four regimes)
Rscript run.R --test --out-dir /tmp/bench-v091-smoke

# Full multi-regime run
Rscript run.R --threads-matched 5 --threads-full 14 --r-workers 5 --out-dir /tmp/bench-v091

# Summarise and render figures
Rscript summarise_and_plot.R --in-dir /tmp/bench-v091 --out-dir /tmp/bench-v091-summary
```
