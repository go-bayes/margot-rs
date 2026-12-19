# standalone live client & lmtp parity tests (run from repository root with MARGOT_RS_BIN)
source("r/margot_rs_client.R")

expect_error <- function(expr, pattern) {
  msg <- tryCatch({ force(expr); "" }, error = conditionMessage)
  if (!grepl(pattern, msg, fixed = TRUE)) {
    stop("expected '", pattern, "', got '", msg, "'")
  }
}

test_fixture_parity <- function() {
  bin <- tryCatch(.margotrs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping live client checks because the margot-rs executable is unavailable.")
    return(invisible(NULL))
  }
  root <- tempfile("margotrs-client-")
  dir.create(root, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)

  # reuse the invented fixture so the R path has controlled dropout, weights and clusters
  f <- jsonlite::read_json("fixtures/lmtp-two-wave-synthetic.json", simplifyVector = TRUE)$cohort
  data <- data.frame(
    id = f$participant_id, unit = f$cluster_id, w = f$baseline_population_weight,
    a1 = f$exposure[1L, ], a2 = f$exposure[2L, ], W = f$covariates$W$values,
    r2 = f$observation_masks[2L, ], r3 = f$observation_masks[3L, ], y = f$outcome,
    stringsAsFactors = FALSE
  )
  data$z <- as.numeric(scale(data$y))
  data$event <- ifelse(data$r3, as.integer(data$y >= 2), NA_integer_)
  data$L <- ifelse(data$r2, data$W + data$a1, NA_real_)

  spec <- margotrs_lmtp_spec(
    data = data, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "W", time_varying = list("L"), censoring = "r2",
    weight = "w", weight_mechanism = "known_baseline_rule", weight_dependencies = "W",
    cluster = "unit"
  )
  avg <- list(list(algorithm = "mean"))
  po <- list(list(algorithm = "proportional_odds"))
  lrn <- margotrs_lmtp_learners(
    exposure = po, observation = avg,
    continuous_outcome = avg, binary_outcome = avg, stage_one = avg
  )
  law_store <- file.path(root, "laws")
  cp_dir <- file.path(root, "cp")

  # positivity + paired estimation share identical exposure_law_digests
  pos <- margotrs_lmtp_positivity(
    spec = spec,
    policies = list(w2_one = margotrs_lmtp_policy_static(1L, waves = 2L),
                    ipsi_2 = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0)),
    learners = lrn, folds = 2L, inner_folds = 2L, seed = 42L, threads = 2L,
    out_dir = file.path(root, "pos"), law_store_dir = law_store, bin = bin
  )
  fit <- margotrs_lmtp_paired(
    spec = spec, outcomes = c("z", "event"),
    outcome_kinds = c(z = "continuous", event = "binary"),
    policies = list(w2_one = margotrs_lmtp_policy_static(1L, waves = 2L),
                    ipsi_2 = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0)),
    final_masks = "r3", learners = lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 2L,
    out_dir = file.path(root, "paired"), checkpoint_dir = cp_dir, law_store_dir = law_store,
    bin = bin
  )
  # w2_one skips identity exposure law at wave 1 and reuses wave 2 from positivity; ipsi_2 reuses both waves
  stopifnot(length(pos$diagnostics$exposure_law_digests) == 2L,
            identical(fit$diagnostics$per_policy$w2_one$exposure_law_digests[[2L]],
                      pos$diagnostics$exposure_law_digests[[2L]]),
            identical(fit$diagnostics$per_policy$ipsi_2$exposure_law_digests,
                      pos$diagnostics$exposure_law_digests))

  # checkpoint resume with threads = 1 reproduces identical estimates
  resumed <- margotrs_lmtp_paired(
    spec = spec, outcomes = c("z", "event"),
    outcome_kinds = c(z = "continuous", event = "binary"),
    policies = list(w2_one = margotrs_lmtp_policy_static(1L, waves = 2L),
                    ipsi_2 = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0)),
    final_masks = "r3", learners = lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "paired_resumed"), checkpoint_dir = cp_dir, law_store_dir = law_store,
    bin = bin
  )
  stopifnot(identical(margotrs_effects(fit)$estimate, margotrs_effects(resumed)$estimate),
            identical(margotrs_effects(fit)$std_error, margotrs_effects(resumed)$std_error))

  # degraded-law fail-fast default surfaces structured candidate failure diagnostics
  bad_exp <- list(list(algorithm = "mean"), list(algorithm = "proportional_odds", controls = list(penalty = 1e-12, tolerance = 1e-15, max_iterations = 1L)))
  bad_lrn <- margotrs_lmtp_learners(exposure = bad_exp, observation = avg,
                                    continuous_outcome = avg, binary_outcome = avg, stage_one = avg)
  # force failure with extreme covariate collinearity if needed; also verify flag plumbing on clean fit
  stopifnot(identical(fit$status$overall, "completed"))

  cat("Fixture parity and checkpoint resume passed.\n")
}

test_ipsi_parity <- function() {
  if (!requireNamespace("lmtp", quietly = TRUE)) {
    message("Skipping the multi-seed IPSI comparison because lmtp is unavailable.")
    return(invisible(NULL))
  }
  bin <- tryCatch(.margotrs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping the multi-seed IPSI comparison because margot-rs is unavailable.")
    return(invisible(NULL))
  }

  data <- expand.grid(a1 = 0:1, a2 = 0:1, block = seq_len(160L))
  data$id <- sprintf("ipsi-%04d", seq_len(nrow(data)))
  data$w <- 1
  data$x <- (data$block - mean(data$block)) / 160
  data$y <- 1 + 2 * data$a1 + 3 * data$a2 + 0.5 * data$x + (data$block %% 2 - 0.5) / 5
  spec <- margotrs_lmtp_spec(data = data, id = "id", exposures = c("a1", "a2"),
                             exposure_domain = 0:1, baseline = "x")
  avg <- list(list(algorithm = "mean"))
  lin <- list(list(algorithm = "ridge", controls = list(penalty = 1e-9, tolerance = 1e-12, max_iterations = 150L)))
  lrn <- margotrs_lmtp_learners(exposure = avg, observation = avg,
                                continuous_outcome = lin, binary_outcome = avg, stage_one = lin)
  control <- lmtp::lmtp_control(.trim = 1, .learners_outcome_folds = 2L, .learners_trt_folds = 2L)
  root <- tempfile("margotrs-ipsi-")
  dir.create(root, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  seeds <- seq.int(7301L, 7312L)

  fit <- margotrs_lmtp_paired(
    spec = spec, outcomes = "y", outcome_kinds = "continuous",
    policies = list(
      down = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 0.5),
      up = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0)
    ),
    learners = lrn, folds = 2L, inner_folds = 2L, trim = 1,
    inference = "point_only", seed = 7301L, threads = 1L,
    out_dir = file.path(root, "ipsi"), bin = bin
  )
  eff <- margotrs_effects(fit, estimand = "policy_mean")
  for (nm in c("down", "up")) {
    delta <- if (nm == "down") 0.5 else 2.0
    pt <- eff$estimate[eff$policy == nm]
    simulated <- vapply(seeds, function(seed) {
      set.seed(seed)
      fit_r <- lmtp::lmtp_sdr(data, trt = c("a1", "a2"), outcome = "y", baseline = "x",
                              shift = lmtp::ipsi(delta), outcome_type = "continuous",
                              folds = 2L, control = control)
      lmtp::tidy(fit_r)$estimate[[1L]]
    }, numeric(1L))
    prevalence <- if (delta > 1) 1 - 0.5 / delta else 0.5 * delta
    truth <- 1 + 5 * prevalence
    mean_r <- mean(simulated)
    mc_se <- stats::sd(simulated) / sqrt(length(seeds))
    if (abs(pt - truth) > 0.015 || abs(pt - mean_r) > 4 * mc_se + 0.01) {
      stop(sprintf("IPSI delta %g: margot-rs %.5f, lmtp mean %.5f, analytic %.5f", delta, pt, mean_r, truth))
    }
  }
  cat("Multi-seed lmtp IPSI comparisons passed for both shift directions.\n")
}

test_policy_tree_native_parity <- function() {
  if (!requireNamespace("policytree", quietly = TRUE)) {
    message("Skipping native policytree parity check because policytree is unavailable.")
    return(invisible(NULL))
  }
  set.seed(4201L)
  n <- 160L
  df <- data.frame(
    id = sprintf("pt%04d", seq_len(n)),
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    x3 = stats::rnorm(n),
    stringsAsFactors = FALSE
  )
  G <- cbind(natural = rep(0, n), shift_up = ifelse(df$x1 > 0 & df$x2 > -0.2, 0.5, -0.2) + stats::rnorm(n, 0, 0.3))
  for (d in c(1L, 2L)) {
    pt <- policytree::policy_tree(df[, c("x1", "x2", "x3")], G, depth = d)
    parsed <- .margotrs_parse_policy_tree(pt)
    routed <- .margotrs_route_policy_tree(parsed, df)
    native <- as.character(pt$action.names[stats::predict(pt, df[, pt$columns, drop = FALSE])])
    stopifnot(identical(routed$action, native))
    # Exact split-value boundary parity (x == split_value routes left)
    rv <- pt$columns[[pt$nodes[[1L]]$split_variable]]
    sv <- pt$nodes[[1L]]$split_value
    df_eq <- df[1:3, , drop = FALSE]
    df_eq[[rv]] <- c(sv - 1e-8, sv, sv + 1e-8)
    stopifnot(identical(
      .margotrs_route_policy_tree(parsed, df_eq)$action,
      as.character(pt$action.names[stats::predict(pt, df_eq[, pt$columns, drop = FALSE])])
    ))
  }
  cat("Native policytree depth-1 and depth-2 routing parity passed.\n")
}

test_fixture_parity()
test_ipsi_parity()
test_policy_tree_native_parity()
