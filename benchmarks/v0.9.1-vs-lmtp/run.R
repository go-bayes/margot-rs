#!/usr/bin/env Rscript
# Reproducible multi-regime synthetic benchmark:
# margotrs 0.9.1 (margot-rs 0.9.1) vs CRAN lmtp 1.5.4 (SuperLearner 2.0.42)
#
# Regimes covered (all paired natural-course vs modified-treatment-policy SDR):
#   1. discrete_n5k_p51       : 2-wave ordinal (1:7, shift +1), N=5,000, p=51, 5x5 folds
#   2. discrete_n10k_p51      : 2-wave ordinal (1:7, shift +1), N=10,000, p=51, 5x5 folds
#   3. wide_n5k_p250          : 2-wave wide ordinal (1:7, shift +1), N=5,000, p=250, 5x3 folds
#   4. multi_n2k_m10          : Outcome-wide M=10 outcomes (1:7, shift +1), N=2,000, p=51, 5x5 folds
#   5. continuous_n5k_p50     : 2-wave continuous shift (+0.5, keep in [-2, 6]), N=5,000, p=50, 5x3 folds
#   6. survival_n2500_tau4_p40: Discrete-time survival (tau=4, horizons 1:4, shift +1), N=2,500, p=40, 5x3 folds
#   7. nested_cluster_n4k_p50 : Stacked target-trial clustered (1,000 clusters x 4 trials), p=50, 5x3 folds

Sys.setenv(
  R_RANGER_NUM_THREADS = "1",
  OMP_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  VECLIB_MAXIMUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  RCPP_PARALLEL_NUM_THREADS = "1"
)

args <- commandArgs(trailingOnly = TRUE)
get_flag <- function(name) paste0("--", name) %in% args
get_opt <- function(name, default = NULL) {
  key <- paste0("--", name)
  idx <- match(key, args)
  if (is.na(idx) || idx == length(args)) return(default)
  args[[idx + 1L]]
}

script_path <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
script_dir <- dirname(script_path)
source(file.path(script_dir, "dgp.R"))

is_test <- get_flag("test")
mode <- get_opt("mode", "main")
out_dir <- get_opt("out-dir", file.path(tempdir(), "margot-v091-bench"))
threads_matched <- as.integer(get_opt("threads-matched", "5"))
threads_full <- as.integer(get_opt("threads-full", "14"))
r_workers <- as.integer(get_opt("r-workers", "5"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

r_sl_lib <- c("SL.mean", "SL.glmnet", "SL.ranger", "SL.xgboost")

# Linearised contrast (supports optional baseline weights and cluster IDs)
lmtp_pair_contrast <- function(fit_ref, fit_pol, weights = NULL, cluster = NULL) {
  m0 <- as.numeric(fit_ref$estimate@x)
  m1 <- as.numeric(fit_pol$estimate@x)
  e0 <- as.numeric(fit_ref$estimate@eif)
  e1 <- as.numeric(fit_pol$estimate@eif)
  n <- length(e0)
  w <- if (is.null(weights)) rep(1.0, n) else weights / mean(weights)
  ic <- w * ((e1 - m1) - (e0 - m0))
  if (!is.null(cluster)) {
    cl_sums <- tapply(ic, cluster, sum)
    g <- length(cl_sums)
    se <- sqrt(sum((cl_sums - mean(cl_sums))^2) / (n^2) * (g / (g - 1)))
  } else {
    se <- sqrt(stats::var(ic) / n)
  }
  c(estimate = m1 - m0, se = se)
}

# Child worker mode (invoked under measure_rss.py for exact process-tree RSS & wall time)
if (identical(mode, "child")) {
  regime <- get_opt("regime")
  engine <- get_opt("engine")
  threads <- as.integer(get_opt("threads", "5"))
  work_dir <- get_opt("work-dir")
  res_file <- get_opt("result-json")
  scale_n <- as.numeric(get_opt("scale-n", "1"))
  dir.create(work_dir, recursive = TRUE, showWarnings = FALSE)

  scale_int <- function(x, min_val = 400L) max(min_val, as.integer(round(x * scale_n)))
  get_se <- function(df) if ("std_error" %in% names(df)) df$std_error[[1L]] else df$se[[1L]]
  est_val <- NA_real_
  se_val <- NA_real_

  if (regime %in% c("discrete_n5k_p51", "discrete_n10k_p51", "wide_n5k_p250", "multi_n2k_m10")) {
    cfg <- switch(
      regime,
      discrete_n5k_p51  = list(n = scale_int(5000L),  p = 51L,  m = 1L,  inf = 5L),
      discrete_n10k_p51 = list(n = scale_int(10000L), p = 51L,  m = 1L,  inf = 5L),
      wide_n5k_p250     = list(n = scale_int(5000L),  p = 250L, m = 1L,  inf = 3L),
      multi_n2k_m10     = list(n = scale_int(2000L),  p = 51L,  m = 10L, inf = 5L)
    )
    panel <- make_discrete_panel(n = cfg$n, p = cfg$p, m_outcomes = cfg$m, seed = 9101L)
    d <- panel$data
    if (engine == "r_lmtp") {
      suppressPackageStartupMessages({ library(lmtp); library(SuperLearner); library(future) })
      future::plan(future::multisession, workers = threads)
      on.exit(future::plan(future::sequential), add = TRUE)
      shift_fn <- function(data, trt) pmin(data[[trt]] + 1L, 7L)
      ctrl <- lmtp::lmtp_control(.trim = 1.0, .learners_trt_folds = cfg$inf, .learners_outcome_folds = cfg$inf, .return_full_fits = FALSE)
      set.seed(9101L, "L'Ecuyer-CMRG")
      for (idx in seq_along(panel$outcomes)) {
        y <- panel$outcomes[[idx]]
        f0 <- lmtp::lmtp_sdr(
          data = d, trt = c("A1", "A2"), outcome = y,
          baseline = panel$baseline, time_vary = list(NULL, panel$time_varying),
          cens = c("R2", "R3"), shift = NULL, mtp = TRUE,
          outcome_type = "continuous", folds = 5L,
          learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
          weights = d$weight, control = ctrl
        )
        f1 <- lmtp::lmtp_sdr(
          data = d, trt = c("A1", "A2"), outcome = y,
          baseline = panel$baseline, time_vary = list(NULL, panel$time_varying),
          cens = c("R2", "R3"), shift = shift_fn, mtp = TRUE,
          outcome_type = "continuous", folds = 5L,
          learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
          weights = d$weight, control = ctrl
        )
        if (idx == 1L) {
          c0 <- lmtp_pair_contrast(f0, f1, weights = d$weight)
          est_val <- c0[["estimate"]]; se_val <- c0[["se"]]
        }
      }
    } else {
      suppressPackageStartupMessages(library(margotrs))
      preset <- if (engine == "margotrs_trees4") "trees_4fam" else "five_fam_xbart"
      spec <- margotrs_lmtp_spec(
        data = d, id = "id", exposures = c("A1", "A2"), exposure_domain = 1:7,
        baseline = panel$baseline, time_varying = list(panel$time_varying), censoring = "R2",
        weight = "weight", weight_mechanism = "known_baseline_rule", weight_dependencies = "W1"
      )
      okinds <- setNames(rep("continuous", length(panel$outcomes)), panel$outcomes)
      fit <- margotrs_lmtp_paired(
        spec = spec, outcomes = panel$outcomes, outcome_kinds = okinds,
        policies = list(shift_up = margotrs_lmtp_policy_shift(1L)), final_masks = "R3",
        learners = margotrs_lmtp_learners(preset), folds = 5L, inner_folds = cfg$inf,
        trim = 1.0, seed = 42L, threads = threads,
        out_dir = file.path(work_dir, "run"),
        law_store_dir = if (cfg$m > 1L) file.path(work_dir, "laws") else NULL,
        allow_in_repo = TRUE
      )
      ct <- margotrs_contrast(fit, scale = "difference")
      est_val <- ct$estimate[[1L]]; se_val <- get_se(ct)
    }
  } else if (regime == "continuous_n5k_p50") {
    panel <- make_continuous_panel(n = scale_int(5000L), p = 50L, seed = 9102L)
    d <- panel$data
    if (engine == "r_lmtp") {
      suppressPackageStartupMessages({ library(lmtp); library(SuperLearner); library(future) })
      future::plan(future::multisession, workers = threads)
      on.exit(future::plan(future::sequential), add = TRUE)
      shift_fn <- function(data, trt) {
        x <- data[[trt]]
        ifelse(x + 0.5 <= 6.0 & x + 0.5 >= -2.0, x + 0.5, x)
      }
      ctrl <- lmtp::lmtp_control(.trim = 0.999, .learners_trt_folds = 3L, .learners_outcome_folds = 3L, .return_full_fits = FALSE)
      set.seed(9102L, "L'Ecuyer-CMRG")
      f0 <- lmtp::lmtp_sdr(
        data = d, trt = c("A1", "A2"), outcome = "Y1",
        baseline = panel$baseline, time_vary = list(NULL, panel$time_varying),
        cens = c("R2", "R3"), shift = NULL, mtp = TRUE,
        outcome_type = "continuous", folds = 5L,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, control = ctrl
      )
      f1 <- lmtp::lmtp_sdr(
        data = d, trt = c("A1", "A2"), outcome = "Y1",
        baseline = panel$baseline, time_vary = list(NULL, panel$time_varying),
        cens = c("R2", "R3"), shift = shift_fn, mtp = TRUE,
        outcome_type = "continuous", folds = 5L,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, control = ctrl
      )
      c0 <- lmtp_pair_contrast(f0, f1)
      est_val <- c0[["estimate"]]; se_val <- c0[["se"]]
    } else {
      suppressPackageStartupMessages(library(margotrs))
      preset <- if (engine == "margotrs_trees4") "trees_4fam" else "five_fam_xbart"
      spec <- margotrs_lmtp_spec(
        data = d, id = "id", exposures = c("A1", "A2"), exposure_type = "continuous",
        baseline = panel$baseline, time_varying = list(panel$time_varying), censoring = "R2"
      )
      fit <- margotrs_lmtp_paired(
        spec = spec, outcomes = "Y1", outcome_kinds = "continuous",
        policies = list(plus = margotrs_lmtp_policy_shift_continuous(0.5, min = -2.0, max = 6.0, boundary = "keep")),
        final_masks = "R3",
        learners = margotrs_lmtp_learners(preset, density_ratio_preset = "density_ratio_nonlinear"),
        folds = 5L, inner_folds = 3L, trim = 0.999, seed = 42L, threads = threads,
        out_dir = file.path(work_dir, "run"), allow_in_repo = TRUE
      )
      ct <- margotrs_contrast(fit, scale = "difference")
      est_val <- ct$estimate[[1L]]; se_val <- get_se(ct)
    }
  } else if (regime == "survival_n2500_tau4_p40") {
    panel <- make_survival_panel(n = scale_int(2500L), p = 40L, tau = 4L, seed = 9103L)
    d <- panel$data
    if (engine == "r_lmtp") {
      suppressPackageStartupMessages({ library(lmtp); library(SuperLearner); library(future) })
      future::plan(future::multisession, workers = threads)
      on.exit(future::plan(future::sequential), add = TRUE)
      shift_fn <- function(data, trt) pmin(data[[trt]] + 1L, 3L)
      ctrl <- lmtp::lmtp_control(.trim = 0.999, .learners_trt_folds = 3L, .learners_outcome_folds = 3L, .return_full_fits = FALSE)
      d_lmtp <- as.data.frame(lmtp::event_locf(d, panel$events))
      set.seed(9103L, "L'Ecuyer-CMRG")
      s0 <- lmtp::lmtp_survival(
        data = d_lmtp, trt = panel$exposures, outcomes = panel$events,
        baseline = panel$baseline, time_vary = c(list(NULL), panel$time_varying),
        cens = panel$censoring, shift = NULL, estimator = "lmtp_sdr", mtp = TRUE,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, folds = 5L, control = ctrl
      )
      s1 <- lmtp::lmtp_survival(
        data = d_lmtp, trt = panel$exposures, outcomes = panel$events,
        baseline = panel$baseline, time_vary = c(list(NULL), panel$time_varying),
        cens = panel$censoring, shift = shift_fn, estimator = "lmtp_sdr", mtp = TRUE,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, folds = 5L, control = ctrl
      )
      # Terminal horizon h = 4 cumulative incidence difference = -(S_shift(4) - S_nat(4))
      c4 <- lmtp_pair_contrast(s0[[4L]], s1[[4L]])
      est_val <- -c4[["estimate"]]; se_val <- c4[["se"]]
    } else {
      suppressPackageStartupMessages(library(margotrs))
      preset <- if (engine == "margotrs_trees4") "trees_4fam" else "five_fam_xbart"
      spec <- margotrs_lmtp_survival_spec(
        data = d, id = "id", events = panel$events, exposures = panel$exposures,
        exposure_domain = 0:3, baseline = panel$baseline,
        time_varying = panel$time_varying, censoring = panel$censoring
      )
      fit <- margotrs_lmtp_survival(
        spec = spec, policy = margotrs_lmtp_policy_shift(1L), horizons = 1:4,
        learners = margotrs_lmtp_learners(preset), folds = 5L, inner_folds = 3L,
        trim = 0.999, seed = 42L, threads = threads,
        out_dir = file.path(work_dir, "run"), allow_in_repo = TRUE
      )
      ct <- margotrs_contrast(fit, scale = "difference")
      row4 <- ct[ct$horizon == 4L, , drop = FALSE]
      est_val <- row4$estimate[[1L]]; se_val <- get_se(row4)
    }
  } else if (regime == "nested_cluster_n4k_p50") {
    n_cl <- max(100L, as.integer(round(1000L * scale_n)))
    panel <- make_nested_cluster_panel(n_clusters = n_cl, n_trials = 4L, p = 50L, seed = 9104L)
    d <- panel$data
    if (engine == "r_lmtp") {
      suppressPackageStartupMessages({ library(lmtp); library(SuperLearner); library(future) })
      future::plan(future::multisession, workers = threads)
      on.exit(future::plan(future::sequential), add = TRUE)
      shift_fn <- function(data, trt) pmin(data[[trt]] + 1L, 3L)
      ctrl <- lmtp::lmtp_control(.trim = 1.0, .learners_trt_folds = 3L, .learners_outcome_folds = 3L, .return_full_fits = FALSE)
      d$trial_num <- as.numeric(d$trial_id)
      set.seed(9104L, "L'Ecuyer-CMRG")
      f0 <- lmtp::lmtp_sdr(
        data = d, trt = c("A1", "A2"), outcome = "Y1",
        baseline = c(panel$baseline, "trial_num"), time_vary = list(NULL, panel$time_varying),
        cens = c("R2", "R3"), shift = NULL, mtp = TRUE, id = "person_id",
        outcome_type = "continuous", folds = 5L,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, control = ctrl
      )
      f1 <- lmtp::lmtp_sdr(
        data = d, trt = c("A1", "A2"), outcome = "Y1",
        baseline = c(panel$baseline, "trial_num"), time_vary = list(NULL, panel$time_varying),
        cens = c("R2", "R3"), shift = shift_fn, mtp = TRUE, id = "person_id",
        outcome_type = "continuous", folds = 5L,
        learners_trt = r_sl_lib, learners_outcome = r_sl_lib, control = ctrl
      )
      c0 <- lmtp_pair_contrast(f0, f1, cluster = d$person_id)
      est_val <- c0[["estimate"]]; se_val <- c0[["se"]]
    } else {
      suppressPackageStartupMessages(library(margotrs))
      preset <- if (engine == "margotrs_trees4") "trees_4fam" else "five_fam_xbart"
      spec <- margotrs_lmtp_nested_spec(
        data = d, person = "person_id", trial = "trial_id",
        exposures = c("A1", "A2"), exposure_domain = 0:3,
        baseline = panel$baseline, time_varying = list(panel$time_varying), censoring = "R2"
      )
      fit <- margotrs_lmtp_paired(
        spec = spec, outcomes = "Y1", outcome_kinds = "continuous",
        policies = list(shift_up = margotrs_lmtp_policy_shift(1L)), final_masks = "R3",
        learners = margotrs_lmtp_learners(preset), folds = 5L, inner_folds = 3L,
        trim = 1.0, seed = 42L, threads = threads,
        out_dir = file.path(work_dir, "run"), allow_in_repo = TRUE
      )
      ct <- margotrs_contrast(fit, scale = "difference")
      est_val <- ct$estimate[[1L]]; se_val <- get_se(ct)
    }
  } else {
    stop("Unknown regime: ", regime)
  }

  stopifnot(is.finite(est_val), is.finite(se_val))
  jsonlite::write_json(list(estimate = est_val, se = se_val), res_file, auto_unbox = TRUE, digits = 12)
  quit(save = "no", status = 0L)
}

# Main driver: invoke each (regime, engine, threads) cell under measure_rss.py
measure_py <- file.path(script_dir, "measure_rss.py")
scale_n <- if (is_test) 0.15 else 1.0

regimes <- c(
  "discrete_n5k_p51",
  "discrete_n10k_p51",
  "wide_n5k_p250",
  "multi_n2k_m10",
  "continuous_n5k_p50",
  "survival_n2500_tau4_p40",
  "nested_cluster_n4k_p50"
)
if (is_test) regimes <- c("discrete_n5k_p51", "continuous_n5k_p50", "survival_n2500_tau4_p40", "nested_cluster_n4k_p50")

# Write software version provenance
prov_path <- file.path(out_dir, "provenance.txt")
pkg_ver <- function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else "missing"
engine_ver <- tryCatch(margotrs::margotrs_version()$engine_version, error = function(e) "unknown")
writeLines(c(
  paste("Date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste("R:", R.version.string),
  paste("Platform:", R.version$platform),
  paste("margotrs:", pkg_ver("margotrs")),
  paste("margot-rs:", engine_ver),
  paste("lmtp:", pkg_ver("lmtp")),
  paste("ife:", pkg_ver("ife")),
  paste("SuperLearner:", pkg_ver("SuperLearner")),
  paste("glmnet:", pkg_ver("glmnet")),
  paste("ranger:", pkg_ver("ranger")),
  paste("xgboost:", pkg_ver("xgboost")),
  paste("future:", pkg_ver("future")),
  paste("Matched concurrency:", threads_matched, "threads /", r_workers, "R workers"),
  paste("Full concurrency:", threads_full, "Rust threads")
), prov_path)

rows <- list()
row_idx <- 0L
out_csv <- file.path(out_dir, "multi_regime_results.csv")

run_cell <- function(regime, engine, threads) {
  tag <- sprintf("%s__%s__t%d", regime, engine, threads)
  cell_dir <- file.path(out_dir, "cells", tag)
  dir.create(cell_dir, recursive = TRUE, showWarnings = FALSE)
  metrics_json <- file.path(cell_dir, "metrics.json")
  res_json <- file.path(cell_dir, "result.json")
  cmd_args <- c(
    measure_py, "--out", metrics_json, "--",
    file.path(R.home("bin"), "Rscript"), script_path,
    "--mode", "child",
    "--regime", regime,
    "--engine", engine,
    "--threads", as.character(threads),
    "--scale-n", as.character(scale_n),
    "--work-dir", file.path(cell_dir, "work"),
    "--result-json", res_json
  )
  rc <- system2("python3", cmd_args)
  if (rc != 0L) stop("Cell failed: ", tag, " (rc=", rc, ")")
  m <- jsonlite::fromJSON(metrics_json)
  r <- jsonlite::fromJSON(res_json)
  row_idx <<- row_idx + 1L
  rows[[row_idx]] <<- data.frame(
    regime = regime,
    engine = engine,
    threads = threads,
    wall_seconds = m$wall_seconds,
    peak_tree_rss_mib = m$peak_tree_rss_mib,
    estimate = r$estimate,
    se = r$se,
    stringsAsFactors = FALSE
  )
  df_so_far <- do.call(rbind, rows)
  utils::write.csv(df_so_far, out_csv, row.names = FALSE)
  cat(sprintf("[CELL] %-24s %-16s t=%2d  wall=%7.2fs  rss=%8.1f MiB  est=%+.4f (SE=%.4f)\n",
              regime, engine, threads, m$wall_seconds, m$peak_tree_rss_mib, r$estimate, r$se))
  flush.console()
}

for (regime in regimes) {
  run_cell(regime, "margotrs_trees4", threads_matched)
  run_cell(regime, "margotrs_trees4", threads_full)
  run_cell(regime, "margotrs_xbart5", threads_matched)
  run_cell(regime, "margotrs_xbart5", threads_full)
  run_cell(regime, "r_lmtp", r_workers)
}

cat("\nSaved results to:", out_csv, "\n")
