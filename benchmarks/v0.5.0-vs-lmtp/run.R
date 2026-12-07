#!/usr/bin/env Rscript
# Experiment 049: margot-rs v0.5.0 (margotrs 0.5.0) vs R lmtp 1.5.4 head-to-head benchmark
# Part A: Nonlinear confounding accuracy, SE calibration & 95% coverage (continuous + binary RD/log-RR)
# Part B: Sample-size (N = 2k, 10k, 40k) and outcome-wide (M = 1, 5, 15) wall time & peak tree RSS

# Enforce single-threaded R learners when running R lmtp fold workers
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

script_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])))
source(file.path(script_dir, "dgp.R"))

is_test <- get_flag("test")
mode <- get_opt("mode", "main")
part <- get_opt("part", "all")
replicates <- as.integer(get_opt("replicates", if (is_test) "2" else "60"))
n_part_a <- as.integer(get_opt("n", if (is_test) "600" else "2000"))
out_dir <- get_opt("out-dir", file.path(tempdir(), "exp049"))
threads_matched <- as.integer(get_opt("threads-matched", "5"))
threads_full <- as.integer(get_opt("threads-full", "14"))
r_workers <- as.integer(get_opt("r-workers", "5"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Standard ARC R SuperLearner library (pinned to 1 thread via the 6 env vars above)
r_sl_lib <- c("SL.mean", "SL.glmnet", "SL.ranger", "SL.xgboost")

# Linearised weighted contrast inference (LMTP-IFE-001 unbiased weighted SE)
linearised_contrast <- function(fit_ref, fit_pol, weights, scale = c("difference", "log_risk_ratio")) {
  scale <- match.arg(scale)
  w <- weights / mean(weights)
  n <- length(w)
  m0 <- as.numeric(fit_ref$estimate@x)
  m1 <- as.numeric(fit_pol$estimate@x)
  phi0 <- w * (as.numeric(fit_ref$estimate@eif) - m0)
  phi1 <- w * (as.numeric(fit_pol$estimate@eif) - m1)
  if (scale == "difference") {
    est <- m1 - m0
    ic <- phi1 - phi0
    se <- sqrt(stats::var(ic) / n)
    z <- stats::qnorm(0.975)
    c(estimate = est, se = se, ci_low = est - z * se, ci_high = est + z * se,
      nat = m0, shf = m1)
  } else {
    est <- log(m1 / m0)
    ic <- phi1 / m1 - phi0 / m0
    se <- sqrt(stats::var(ic) / n)
    z <- stats::qnorm(0.975)
    c(estimate = est, se = se, ci_low = est - z * se, ci_high = est + z * se,
      nat = m0, shf = m1)
  }
}

# Child worker mode for Part B exact process-tree RSS & wall-time measurement
if (identical(mode, "child_part_b")) {
  engine <- get_opt("engine")
  n_b <- as.integer(get_opt("n-b"))
  m_b <- as.integer(get_opt("m-b"))
  thr_b <- as.integer(get_opt("threads-b", "5"))
  work_dir <- get_opt("work-dir")
  dir.create(work_dir, recursive = TRUE, showWarnings = FALSE)
  panel <- make_scaling_panel_049b(n = n_b, m_outcomes = m_b, seed = 4901L)
  d <- panel$data

  if (engine == "r_lmtp") {
    suppressPackageStartupMessages({
      library(lmtp)
      library(SuperLearner)
      library(future)
    })
    future::plan(future::multisession, workers = thr_b)
    on.exit(future::plan(future::sequential), add = TRUE)
    shift_fn <- function(data, trt) pmin(data[[trt]] + 1L, 7L)
    ctrl <- lmtp::lmtp_control(
      .trim = 1.0,
      .learners_trt_folds = 5L,
      .learners_outcome_folds = 5L,
      .return_full_fits = FALSE
    )
    set.seed(4901L, "L'Ecuyer-CMRG")
    for (y in panel$outcomes) {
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
      stopifnot(is.finite(as.numeric(f0$estimate@x)), is.finite(as.numeric(f1$estimate@x)))
    }
  } else if (engine %in% c("margotrs_trees4", "margotrs_xbart5")) {
    suppressPackageStartupMessages(library(margotrs))
    preset <- if (engine == "margotrs_trees4") "trees_4fam" else "five_fam_xbart"
    spec <- margotrs_lmtp_spec(
      data = d, id = "id",
      exposures = c("A1", "A2"), exposure_domain = 1:7,
      censoring = "R2",
      baseline = panel$baseline,
      time_varying = list(panel$time_varying),
      weight = "weight", weight_mechanism = "known_baseline_rule",
      weight_dependencies = panel$weight_dependencies
    )
    learners <- margotrs_lmtp_learners(
      preset = preset,
      exposure_preset = "exposure_nonlinear",
      observation_preset = "observation_nonlinear"
    )
    fit <- margotrs_lmtp_paired(
      spec = spec,
      outcomes = panel$outcomes,
      outcome_kinds = setNames(rep("continuous", length(panel$outcomes)), panel$outcomes),
      policies = list(raise = margotrs_lmtp_policy_shift(1L)),
      final_masks = "R3",
      learners = learners,
      folds = 5L, inner_folds = 5L, trim = 1.0,
      nesting_depth_limit = 0L,
      seed = 4901L, threads = thr_b,
      out_dir = file.path(work_dir, "fit"),
      law_store_dir = file.path(work_dir, "laws"),
      overwrite = TRUE
    )
    ct <- margotrs_contrast(fit)
    stopifnot(nrow(ct) == length(panel$outcomes), all(is.finite(ct$estimate)))
  } else {
    stop("unknown engine: ", engine)
  }
  quit(save = "no", status = 0L)
}

# ==============================================================================
# PART A: Accuracy, SE calibration, and 95% coverage under nonlinear confounding
# ==============================================================================
run_part_a <- function() {
  suppressPackageStartupMessages({
    library(lmtp)
    library(SuperLearner)
    library(future)
    library(margotrs)
  })

  truth_df <- truth_049a()
  write.csv(truth_df, file.path(out_dir, "part_a_truth.csv"), row.names = FALSE)
  est_csv <- file.path(out_dir, "part_a_estimates.csv")

  done_reps <- integer(0)
  cfg_path <- file.path(out_dir, "part_a_config.json")
  cur_cfg <- list(
    n_part_a = as.integer(n_part_a),
    threads_matched = as.integer(threads_matched),
    r_workers = as.integer(r_workers),
    lmtp = as.character(packageVersion("lmtp")),
    margotrs = as.character(packageVersion("margotrs"))
  )
  if (file.exists(est_csv)) {
    if (!file.exists(cfg_path)) {
      stop("Existing part_a_estimates.csv lacks part_a_config.json; use a fresh --out-dir.", call. = FALSE)
    }
    prev_cfg <- jsonlite::fromJSON(cfg_path)
    for (nm in names(cur_cfg)) {
      if (!identical(as.character(prev_cfg[[nm]]), as.character(cur_cfg[[nm]]))) {
        stop(sprintf("Part A resume config mismatch on '%s' (%s vs %s); use a fresh --out-dir.",
                     nm, as.character(prev_cfg[[nm]]), as.character(cur_cfg[[nm]])), call. = FALSE)
      }
    }
    prev <- read.csv(est_csv, stringsAsFactors = FALSE)
    if (nrow(prev)) {
      counts <- table(prev$rep)
      done_reps <- as.integer(names(counts)[counts >= 9L])
    }
  } else {
    jsonlite::write_json(cur_cfg, cfg_path, auto_unbox = TRUE, pretty = TRUE)
  }

  future::plan(future::multisession, workers = r_workers)
  on.exit(future::plan(future::sequential), add = TRUE)

  shift_fn <- function(data, trt) pmin(data[[trt]] + 1L, 7L)
  ctrl <- lmtp::lmtp_control(
    .trim = 1.0,
    .learners_trt_folds = 5L,
    .learners_outcome_folds = 5L,
    .return_full_fits = FALSE
  )
  lrn_trees4 <- margotrs_lmtp_learners(
    preset = "trees_4fam",
    exposure_preset = "exposure_nonlinear",
    observation_preset = "observation_nonlinear"
  )
  lrn_xbart5 <- margotrs_lmtp_learners(
    preset = "five_fam_xbart",
    exposure_preset = "exposure_nonlinear",
    observation_preset = "observation_nonlinear"
  )

  work_base <- file.path(out_dir, "work_part_a")
  dir.create(work_base, recursive = TRUE, showWarnings = FALSE)

  for (r in seq_len(replicates)) {
    if (r %in% done_reps) next
    d <- make_cohort_049a(r, n = n_part_a)
    rows <- list()

    # 1. R lmtp 1.5.4 (continuous + binary)
    t0 <- proc.time()[["elapsed"]]
    set.seed(491000L + r, "L'Ecuyer-CMRG")
    f_c0 <- lmtp::lmtp_sdr(
      data = d, trt = c("A1", "A2"), outcome = "zscore_continuous",
      baseline = baseline_049a, time_vary = list(NULL, "L2"),
      cens = c("R2", "R3"), shift = NULL, mtp = TRUE,
      outcome_type = "continuous", folds = 5L,
      learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
      weights = d$weight, control = ctrl
    )
    f_c1 <- lmtp::lmtp_sdr(
      data = d, trt = c("A1", "A2"), outcome = "zscore_continuous",
      baseline = baseline_049a, time_vary = list(NULL, "L2"),
      cens = c("R2", "R3"), shift = shift_fn, mtp = TRUE,
      outcome_type = "continuous", folds = 5L,
      learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
      weights = d$weight, control = ctrl
    )
    t_rc <- proc.time()[["elapsed"]] - t0

    t0b <- proc.time()[["elapsed"]]
    set.seed(492000L + r, "L'Ecuyer-CMRG")
    f_b0 <- lmtp::lmtp_sdr(
      data = d, trt = c("A1", "A2"), outcome = "binary_rr",
      baseline = baseline_049a, time_vary = list(NULL, "L2"),
      cens = c("R2", "R3"), shift = NULL, mtp = TRUE,
      outcome_type = "binomial", folds = 5L,
      learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
      weights = d$weight, control = ctrl
    )
    f_b1 <- lmtp::lmtp_sdr(
      data = d, trt = c("A1", "A2"), outcome = "binary_rr",
      baseline = baseline_049a, time_vary = list(NULL, "L2"),
      cens = c("R2", "R3"), shift = shift_fn, mtp = TRUE,
      outcome_type = "binomial", folds = 5L,
      learners_trt = r_sl_lib, learners_outcome = r_sl_lib,
      weights = d$weight, control = ctrl
    )
    t_rb <- proc.time()[["elapsed"]] - t0b

    c_lin <- linearised_contrast(f_c0, f_c1, d$weight, "difference")
    b_rd <- linearised_contrast(f_b0, f_b1, d$weight, "difference")
    b_lrr <- linearised_contrast(f_b0, f_b1, d$weight, "log_risk_ratio")

    rows[[length(rows) + 1L]] <- data.frame(
      rep = r, arm = "r_lmtp", outcome = "zscore_continuous", estimand = "difference",
      estimate = c_lin[["estimate"]], se = c_lin[["se"]],
      ci_low = c_lin[["ci_low"]], ci_high = c_lin[["ci_high"]],
      nat = c_lin[["nat"]], shf = c_lin[["shf"]],
      wall_seconds = t_rc + t_rb, interval_status = "nominal", degraded = NA_integer_,
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1L]] <- data.frame(
      rep = r, arm = "r_lmtp", outcome = "binary_rr", estimand = "difference",
      estimate = b_rd[["estimate"]], se = b_rd[["se"]],
      ci_low = b_rd[["ci_low"]], ci_high = b_rd[["ci_high"]],
      nat = b_rd[["nat"]], shf = b_rd[["shf"]],
      wall_seconds = t_rc + t_rb, interval_status = "nominal", degraded = NA_integer_,
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1L]] <- data.frame(
      rep = r, arm = "r_lmtp", outcome = "binary_rr", estimand = "log_risk_ratio",
      estimate = b_lrr[["estimate"]], se = b_lrr[["se"]],
      ci_low = b_lrr[["ci_low"]], ci_high = b_lrr[["ci_high"]],
      nat = b_lrr[["nat"]], shf = b_lrr[["shf"]],
      wall_seconds = t_rc + t_rb, interval_status = "nominal", degraded = NA_integer_,
      stringsAsFactors = FALSE
    )

    # 2 & 3. margotrs 0.5.0 (trees_4fam and five_fam_xbart, shared exposure/observation laws)
    spec <- margotrs_lmtp_spec(
      data = d, id = "id",
      exposures = c("A1", "A2"), exposure_domain = 1:7,
      censoring = "R2",
      baseline = baseline_049a, time_varying = list("L2"),
      weight = "weight", weight_mechanism = "known_baseline_rule",
      weight_dependencies = "W5"
    )
    rep_dir <- file.path(work_base, sprintf("rep_%03d", r))
    dir.create(rep_dir, recursive = TRUE, showWarnings = FALSE)
    law_dir <- file.path(rep_dir, "laws")

    for (arm_name in c("margotrs_trees4", "margotrs_xbart5")) {
      lrn <- if (arm_name == "margotrs_trees4") lrn_trees4 else lrn_xbart5
      # use isolated law store per arm so timing includes cold exposure+observation fitting cleanly
      arm_law_dir <- file.path(rep_dir, paste0("laws_", arm_name))
      t0m <- proc.time()[["elapsed"]]
      fit <- margotrs_lmtp_paired(
        spec = spec,
        outcomes = outcomes_049a,
        outcome_kinds = c(zscore_continuous = "continuous", binary_rr = "binary"),
        policies = list(raise = margotrs_lmtp_policy_shift(1L)),
        final_masks = "R3",
        learners = lrn,
        folds = 5L, inner_folds = 5L, trim = 1.0,
        nesting_depth_limit = 0L,
        request_risk_ratio = TRUE,
        seed = 493000L + r,
        threads = threads_matched,
        out_dir = file.path(rep_dir, arm_name),
        law_store_dir = arm_law_dir,
        overwrite = TRUE
      )
      t_m <- proc.time()[["elapsed"]] - t0m
      ct_diff <- margotrs_contrast(fit, scale = "difference")
      ct_ratio <- margotrs_contrast(fit, scale = "ratio", outcome = "binary_rr")
      ct <- rbind(ct_diff, ct_ratio)
      diag_m <- margotrs_diagnostics(fit)
      deg <- as.integer(NROW(diag_m$degraded_exposure) + NROW(diag_m$degraded_nuisance))

      for (k in seq_len(nrow(ct))) {
        row_k <- ct[k, , drop = FALSE]
        if (row_k$outcome == "zscore_continuous" && row_k$estimand == "difference") {
          rows[[length(rows) + 1L]] <- data.frame(
            rep = r, arm = arm_name, outcome = "zscore_continuous", estimand = "difference",
            estimate = row_k$estimate, se = row_k$std_error,
            ci_low = row_k$ci_low, ci_high = row_k$ci_high,
            nat = row_k$reference_point, shf = row_k$policy_point,
            wall_seconds = t_m, interval_status = row_k$interval_status, degraded = deg,
            stringsAsFactors = FALSE
          )
        } else if (row_k$outcome == "binary_rr" && row_k$estimand == "difference") {
          rows[[length(rows) + 1L]] <- data.frame(
            rep = r, arm = arm_name, outcome = "binary_rr", estimand = "difference",
            estimate = row_k$estimate, se = row_k$std_error,
            ci_low = row_k$ci_low, ci_high = row_k$ci_high,
            nat = row_k$reference_point, shf = row_k$policy_point,
            wall_seconds = t_m, interval_status = row_k$interval_status, degraded = deg,
            stringsAsFactors = FALSE
          )
        } else if (row_k$outcome == "binary_rr" && row_k$estimand == "risk_ratio") {
          # risk_ratio row carries std_error on log scale (se_scale == "log")
          lrr <- log(row_k$estimate)
          se_lrr <- row_k$std_error
          rows[[length(rows) + 1L]] <- data.frame(
            rep = r, arm = arm_name, outcome = "binary_rr", estimand = "log_risk_ratio",
            estimate = lrr, se = se_lrr,
            ci_low = log(row_k$ci_low), ci_high = log(row_k$ci_high),
            nat = row_k$reference_point, shf = row_k$policy_point,
            wall_seconds = t_m, interval_status = row_k$interval_status, degraded = deg,
            stringsAsFactors = FALSE
          )
        }
      }
    }
    # clean per-rep work directory to keep disk lean
    unlink(rep_dir, recursive = TRUE)

    batch_df <- do.call(rbind, rows)
    expected_keys <- expand.grid(
      arm = c("r_lmtp", "margotrs_trees4", "margotrs_xbart5"),
      pair = c("zscore_continuous::difference", "binary_rr::difference", "binary_rr::log_risk_ratio"),
      stringsAsFactors = FALSE
    )
    got_keys <- paste(batch_df$arm, batch_df$outcome, batch_df$estimand, sep = "::")
    want_keys <- paste(expected_keys$arm, expected_keys$pair, sep = "::")
    stopifnot(nrow(batch_df) == 9L, setequal(got_keys, want_keys))
    # Atomic replicate commit: replace any partial rows for rep r and rename into place
    combined <- if (file.exists(est_csv)) {
      prev_df <- read.csv(est_csv, stringsAsFactors = FALSE)
      rbind(prev_df[prev_df$rep != r, , drop = FALSE], batch_df)
    } else {
      batch_df
    }
    tmp_csv <- paste0(est_csv, ".tmp")
    write.csv(combined, tmp_csv, row.names = FALSE)
    stopifnot(file.rename(tmp_csv, est_csv))
    cat(sprintf("[Part A] rep %d/%d done (r_lmtp=%.2fs, trees4=%.2fs, xbart5=%.2fs)\n",
                r, replicates, t_rc + t_rb,
                batch_df$wall_seconds[batch_df$arm == "margotrs_trees4"][1L],
                batch_df$wall_seconds[batch_df$arm == "margotrs_xbart5"][1L]))
    flush.console()
  }
}

# ==============================================================================
# PART B: Sample-size and outcome-wide scaling (wall time + peak tree RSS)
# ==============================================================================
run_part_b <- function() {
  suppressPackageStartupMessages(library(jsonlite))
  py_bin <- Sys.which("python3")
  r_bin <- file.path(R.home("bin"), "Rscript")
  stopifnot(nzchar(py_bin), file.exists(r_bin))
  measure_py <- file.path(script_dir, "measure_rss.py")
  run_script <- file.path(script_dir, "run.R")

  grid <- if (is_test) {
    data.frame(
      cell = c("n600_m2"),
      n = c(600L),
      m = c(2L),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(
      cell = c("n1k_m1", "n5k_m1", "n20k_m1", "n40k_m1", "n5k_m5", "n5k_m10"),
      n = c(1000L, 5000L, 20000L, 40000L, 5000L, 5000L),
      m = c(1L, 1L, 1L, 1L, 5L, 10L),
      stringsAsFactors = FALSE
    )
  }

  configs <- data.frame(
    arm = c("r_lmtp_5w", "margotrs_trees4_5t", "margotrs_xbart5_5t",
            "margotrs_trees4_14t", "margotrs_xbart5_14t"),
    engine = c("r_lmtp", "margotrs_trees4", "margotrs_xbart5",
               "margotrs_trees4", "margotrs_xbart5"),
    threads = c(r_workers, threads_matched, threads_matched, threads_full, threads_full),
    stringsAsFactors = FALSE
  )

  scale_csv <- file.path(out_dir, "part_b_scaling.csv")
  cfg_b_path <- file.path(out_dir, "part_b_config.json")
  cur_cfg_b <- list(
    is_test = isTRUE(is_test),
    r_workers = as.integer(r_workers),
    threads_matched = as.integer(threads_matched),
    threads_full = as.integer(threads_full),
    lmtp = as.character(packageVersion("lmtp")),
    margotrs = as.character(packageVersion("margotrs"))
  )
  done_keys <- character(0)
  if (file.exists(scale_csv)) {
    if (!file.exists(cfg_b_path)) {
      stop("Existing part_b_scaling.csv lacks part_b_config.json; use a fresh --out-dir.", call. = FALSE)
    }
    prev_cfg_b <- jsonlite::fromJSON(cfg_b_path)
    for (nm in names(cur_cfg_b)) {
      if (!identical(as.character(prev_cfg_b[[nm]]), as.character(cur_cfg_b[[nm]]))) {
        stop(sprintf("Part B resume config mismatch on '%s' (%s vs %s); use a fresh --out-dir.",
                     nm, as.character(prev_cfg_b[[nm]]), as.character(cur_cfg_b[[nm]])), call. = FALSE)
      }
    }
    prev <- read.csv(scale_csv, stringsAsFactors = FALSE)
    done_keys <- paste(prev$cell, prev$arm, sep = "::")
  } else {
    jsonlite::write_json(cur_cfg_b, cfg_b_path, auto_unbox = TRUE, pretty = TRUE)
  }

  work_b <- file.path(out_dir, "work_part_b")
  dir.create(work_b, recursive = TRUE, showWarnings = FALSE)

  for (i in seq_len(nrow(grid))) {
    for (j in seq_len(nrow(configs))) {
      key <- paste(grid$cell[i], configs$arm[j], sep = "::")
      if (key %in% done_keys) next
      cell_dir <- file.path(work_b, paste0(grid$cell[i], "_", configs$arm[j]))
      dir.create(cell_dir, recursive = TRUE, showWarnings = FALSE)
      metrics_json <- file.path(cell_dir, "metrics.json")
      cmd_args <- c(
        measure_py, "--out", metrics_json, "--",
        r_bin, run_script,
        "--mode", "child_part_b",
        "--engine", configs$engine[j],
        "--n-b", as.character(grid$n[i]),
        "--m-b", as.character(grid$m[i]),
        "--threads-b", as.character(configs$threads[j]),
        "--work-dir", cell_dir
      )
      rc <- system2(py_bin, args = vapply(cmd_args, shQuote, character(1)))
      stopifnot(rc == 0L, file.exists(metrics_json))
      met <- jsonlite::fromJSON(metrics_json)
      stopifnot(
        identical(as.integer(met$returncode), 0L),
        isTRUE(met$measurement_ok),
        is.numeric(met$samples) && met$samples > 0,
        !is.null(met$peak_tree_rss_mib) && is.finite(as.numeric(met$peak_tree_rss_mib))
      )
      row_df <- data.frame(
        cell = grid$cell[i],
        n = grid$n[i],
        m = grid$m[i],
        p = 51L,
        arm = configs$arm[j],
        engine = configs$engine[j],
        threads = configs$threads[j],
        wall_seconds = as.numeric(met$wall_seconds),
        peak_tree_rss_mib = as.numeric(met$peak_tree_rss_mib),
        stringsAsFactors = FALSE
      )
      write.table(
        row_df, scale_csv, sep = ",", row.names = FALSE,
        col.names = !file.exists(scale_csv), append = file.exists(scale_csv)
      )
      unlink(cell_dir, recursive = TRUE)
      cat(sprintf("[Part B] %s / %s: %.2fs, peak RSS %.1f MiB\n",
                  grid$cell[i], configs$arm[j], row_df$wall_seconds, row_df$peak_tree_rss_mib))
      flush.console()
    }
  }
}

# Save provenance snapshot
lmtp_desc <- utils::packageDescription("lmtp")
lmtp_src <- if (!is.null(lmtp_desc$RemoteSha)) lmtp_desc$RemoteSha else {
  if (!is.null(lmtp_desc$Repository)) lmtp_desc$Repository else "unknown"
}
ife_ver <- if (requireNamespace("ife", quietly = TRUE)) as.character(packageVersion("ife")) else "NA"
writeLines(c(
  paste("date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste("R:", R.version.string),
  sprintf("lmtp: %s (%s)", as.character(packageVersion("lmtp")), lmtp_src),
  sprintf("ife: %s", ife_ver),
  paste("SuperLearner:", as.character(packageVersion("SuperLearner"))),
  paste("glmnet:", as.character(packageVersion("glmnet"))),
  paste("ranger:", as.character(packageVersion("ranger"))),
  paste("xgboost:", as.character(packageVersion("xgboost"))),
  paste("margotrs:", as.character(packageVersion("margotrs"))),
  paste("margot-rs:", margotrs::margotrs_version()$engine_version,
        sprintf("(schema %s)", margotrs::margotrs_version()$schema_version))
), file.path(out_dir, "provenance.txt"))

if (part %in% c("a", "all")) run_part_a()
if (part %in% c("b", "all")) run_part_b()
cat("Experiment 049 complete.\n")
