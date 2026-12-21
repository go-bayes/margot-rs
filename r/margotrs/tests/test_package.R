library(margotrs)

expect_error <- function(expr, text) {
  msg <- tryCatch({ force(expr); NULL }, error = conditionMessage)
  if (is.null(msg) || !grepl(text, msg, fixed = TRUE)) {
    stop("expected an error containing '", text, "', got: ", if (is.null(msg)) "no error" else msg)
  }
}

make_synthetic_cohort <- function(n = 80L, seed = 101L) {
  set.seed(seed)
  unit <- rep(seq_len(n / 4L), each = 4L)
  w <- 1 + (unit %% 2L) * 0.5
  W1 <- stats::rnorm(n)
  W2 <- stats::rbinom(n, 1L, 0.5)
  a1 <- as.integer(stats::rbinom(n, 1L, stats::plogis(0.3 * W1)))
  r2 <- as.logical(stats::rbinom(n, 1L, 0.85))
  L2 <- ifelse(r2, 0.5 * W1 + 0.4 * a1 + stats::rnorm(n, sd = 0.5), NA_real_)
  a2 <- ifelse(r2, as.integer(stats::rbinom(n, 1L, stats::plogis(0.2 * W1 + 0.3 * a1))), NA_integer_)
  r3_y <- r2 & as.logical(stats::rbinom(n, 1L, 0.90))
  r3_b <- r2 & as.logical(stats::rbinom(n, 1L, 0.88))
  y_cont <- ifelse(r3_y, 2.0 + 0.8 * a1 + 1.1 * a2 + 0.5 * W1 + stats::rnorm(n, sd = 0.3), NA_real_)
  y_neg <- ifelse(r3_y, -2.0 + 0.2 * a1 + 0.1 * a2 + stats::rnorm(n, sd = 0.2), NA_real_)
  y_bin <- ifelse(r3_b, as.integer(stats::rbinom(n, 1L, stats::plogis(-0.5 + 0.7 * a1 + 0.8 * a2 + 0.3 * W1))), NA_integer_)
  data.frame(
    id = sprintf("p%04d", seq_len(n)),
    unit = sprintf("u%02d", unit),
    w = w, W1 = W1, W2 = W2, a1 = a1, r2 = r2, L2 = L2, a2 = a2,
    r3_y = r3_y, r3_b = r3_b, y_cont = y_cont, y_neg = y_neg, y_bin = y_bin,
    stringsAsFactors = FALSE
  )
}

test_presets_and_learners <- function(root) {
  path <- file.path(root, "preset.json")
  ridge_controls <- '{"penalty":0.0001,"tolerance":1e-12,"max_iterations":150,"standardize":true}'
  binary_controls <- '{"penalty":0.0001,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_p01 <- '{"penalty":0.01,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_p1  <- '{"penalty":0.1,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_1   <- '{"penalty":1,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  reg_json <- function(name, ctrl) sprintf('{"algorithm":"%s","controls":%s}', name, ctrl)
  golden <- c(
    mean = '{"algorithm":"mean"}',
    ridge = reg_json("ridge", ridge_controls),
    logistic = reg_json("logistic", binary_controls),
    logistic_p01 = reg_json("logistic", prop_p01),
    logistic_p1 = reg_json("logistic", prop_p1),
    logistic_1 = reg_json("logistic", prop_1),
    proportional_odds_p01 = reg_json("proportional_odds", prop_p01),
    proportional_odds_p1 = reg_json("proportional_odds", prop_p1),
    proportional_odds_1 = reg_json("proportional_odds", prop_1),
    forest = '{"algorithm":{"forest":{"n_trees":80,"mtry":null,"min_node_size":5,"max_depth":12,"max_bins":64,"sample_fraction":1}}}',
    hist_gbm = '{"algorithm":{"hist_gbm":{"n_rounds":80,"learning_rate":0.05,"max_depth":4,"max_bins":64,"l2_leaf":0.01,"min_child_weight":0.001,"min_split_gain":0}}}',
    xbart_continuous = '{"algorithm":{"xbart":{"n_trees":25,"burn_in":6,"n_sweeps":12,"max_depth":5,"max_bins":64,"min_node_size":5,"prior_alpha":0.95,"prior_beta":1.25,"leaf_prior_scale":0.5}}}',
    xbart_binary = '{"algorithm":{"xbart":{"n_trees":25,"burn_in":6,"n_sweeps":12,"max_depth":5,"max_bins":64,"min_node_size":5,"prior_alpha":0.95,"prior_beta":1.25,"leaf_prior_scale":2}}}',
    hal = '{"algorithm":{"hal":{"max_degree":2,"max_knots_1d":16,"max_knots_2d":5,"screen_features":12,"max_2d_basis":384,"min_support":0.01,"l2_stabilizer":1e-06,"n_lambda":16,"lambda_min_ratio":0.005}},"controls":{"penalty":0.0001,"tolerance":1e-05,"max_iterations":400,"standardize":false}}'
  )
  check_wire <- function(lib, families) {
    margotrs:::.margotrs_write_json(lib, path)
    expected <- paste0("[", paste(golden[families], collapse = ","), "]")
    stopifnot(identical(jsonlite::read_json(path), jsonlite::fromJSON(expected, simplifyVector = FALSE)))
  }
  for (kind in c("continuous", "binary")) {
    reg <- if (kind == "continuous") "ridge" else "logistic"
    xb <- if (kind == "continuous") "xbart_continuous" else "xbart_binary"
    fams <- c("mean", reg, "forest", "hist_gbm", xb, "hal")
    check_wire(margotrs_library("linear", kind), fams[1:2])
    check_wire(margotrs_library("trees_4fam", kind), fams[1:4])
    check_wire(margotrs_library("five_fam_xbart", kind), fams[1:5])
    check_wire(margotrs_library("hal", kind), c("mean", reg, "hal"))
    check_wire(margotrs_library("six_fam_hal", kind), fams)
  }
  for (role in c("exposure", "observation")) {
    reg <- if (role == "exposure") "proportional_odds" else "logistic"
    fams <- c("mean", paste0(reg, c("_p01", "_p1", "_1")), "forest", "hist_gbm")
    check_wire(margotrs_library(paste0(role, "_linear")), fams[1:4])
    check_wire(margotrs_library(paste0(role, "_nonlinear")), fams)
  }
  custom_prop <- margotrs_library("exposure_linear", glm_penalty = 0.05)
  stopifnot(identical(vapply(custom_prop[-1L], function(x) x$controls$penalty, numeric(1L)), c(0.05, 0.1, 1.0)))
  expect_error(margotrs_library("linear"), "requires outcome_kind")
  expect_error(margotrs_library("exposure_linear", "continuous"), "does not take outcome_kind")
  expect_error(margotrs_library("linear", "continuous", n_trees = 10L), "unused tuning arguments")
  expect_error(margotrs_library("hal", "continuous", n_trees = 10L), "unused tuning arguments")
  expect_error(margotrs_library("trees_4fam", "continuous", hal_n_lambda = 10L), "unused tuning arguments")
  expect_error(margotrs_library("hal", "continuous", hal_n_lambda = 1L), "0 (fixed penalty) or at least 2")
  expect_error(margotrs_lmtp_learners(exposure = list(list(algorithm = list(hal = list())))), "incompatible algorithm")
  expect_error(margotrs_lmtp_learners(continuous_outcome = list(list(algorithm = "hal"))), "tagged configuration list")
  expect_error(margotrs_lmtp_learners(continuous_outcome = list(list(algorithm = list(hal = list(1L))))), "unique field names")
  # Existing positional callers to five_fam_xbart remain valid after appending HAL formals
  pos_xb <- margotrs_library("five_fam_xbart", "continuous", 20L, 20L, 10L, 2L, 4L, 1.25, 0.5, 1e-3, FALSE)
  stopifnot(identical(pos_xb[[2L]]$controls$penalty, 1e-3), isFALSE(pos_xb[[2L]]$controls$standardize))
  # Degree-1 HAL permits 0 2D knots and 0 screened features, and exposes hal_penalty
  hal_d1 <- margotrs_library("hal", "continuous", hal_max_degree = 1L, hal_max_knots_2d = 0L,
                             hal_screen_features = 0L, hal_n_lambda = 0L, hal_penalty = 5e-3)
  stopifnot(identical(hal_d1[[3L]]$controls$penalty, 5e-3))

  lrn_hal <- margotrs_lmtp_learners(
    preset = "six_fam_hal",
    learner_args = list(hal_max_knots_1d = 8L, hal_n_lambda = 10L, n_trees = 10L)
  )
  stopifnot(
    length(lrn_hal$continuous_outcome) == 6L,
    identical(lrn_hal$continuous_outcome[[6L]]$algorithm$hal$max_knots_1d, 8L),
    identical(lrn_hal$binary_outcome[[6L]]$algorithm$hal$n_lambda, 10L)
  )

  # Default preset in v1.0.0 is five_fam_xbart
  lrn_def <- margotrs_lmtp_learners()
  stopifnot(
    inherits(lrn_def, "margotrs_lmtp_learners"),
    identical(lrn_def$presets$outcome, "five_fam_xbart"),
    identical(length(lrn_def$continuous_outcome), 5L),
    identical(length(lrn_def$binary_outcome), 5L)
  )
  # Consistent argument ordering across all four workflow entry points
  pos_args <- names(formals(margotrs_lmtp_positivity))
  paired_args <- names(formals(margotrs_lmtp_paired))
  pm_args <- names(formals(margotrs_lmtp_policy_mean))
  surv_args <- names(formals(margotrs_lmtp_survival))
  stopifnot(
    match("trim_scope", pos_args) == match("trim", pos_args) + 1L,
    match("final_mask", pos_args) == match("policies", pos_args) + 1L,
    match("trim_scope", paired_args) == match("trim", paired_args) + 1L,
    match("trim_scope", pm_args) == match("trim", pm_args) + 1L,
    match("trim_scope", surv_args) == match("trim", surv_args) + 1L
  )

  lrn <- margotrs_lmtp_learners(preset = "linear", exposure_preset = "exposure_linear",
                                observation_preset = "observation_linear")
  stopifnot(inherits(lrn, "margotrs_lmtp_learners"),
            identical(lrn$continuous_outcome[[2L]]$algorithm, "ridge"),
            identical(lrn$binary_outcome[[2L]]$algorithm, "logistic"),
            length(capture.output(print(lrn))) >= 5L)
  expect_error(margotrs_lmtp_learners(binary_outcome = list(list(algorithm = "ridge"))), "incompatible algorithm")
  expect_error(margotrs_lmtp_learners(learner_args = list(bogus = 1L)), "unknown learner_args")
}

test_policies <- function() {
  sh <- margotrs_lmtp_policy_shift(1L)
  c_sh <- margotrs:::.margotrs_compile_policy(sh, 0:2, 2L)
  stopifnot(identical(as.integer(c_sh$images), c(1L, 2L, 2L)))

  sh_w2 <- margotrs_lmtp_policy_shift(1L, waves = 2L)
  c_sh_w2 <- margotrs:::.margotrs_compile_policy(sh_w2, 0:2, 3L)
  stopifnot(length(c_sh_w2$by_occasion) == 3L,
            identical(as.integer(c_sh_w2$by_occasion[[1L]]), 0:2),
            identical(as.integer(c_sh_w2$by_occasion[[2L]]), c(1L, 2L, 2L)),
            identical(as.integer(c_sh_w2$by_occasion[[3L]]), 0:2))

  expect_error(margotrs:::.margotrs_compile_policy(margotrs_lmtp_policy_shift(1L), c(0L, 2L, 4L), 2L),
               "leaves declared exposure_domain")

  st <- margotrs_lmtp_policy_static(1L, waves = 1L)
  c_st <- margotrs:::.margotrs_compile_policy(st, 0:1, 2L)
  stopifnot(identical(as.integer(c_st$by_occasion[[1L]]), c(1L, 1L)),
            identical(as.integer(c_st$by_occasion[[2L]]), 0:1))

  ipsi <- margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0, waves = 2L)
  c_ipsi <- margotrs:::.margotrs_compile_policy(ipsi, 0:1, 3L)
  stopifnot(identical(c_ipsi$kind, "risk_ratio_ipsi"),
            identical(as.numeric(c_ipsi$delta), c(1, 2, 1)))
  expect_error(margotrs:::.margotrs_compile_policy(ipsi, 0:2, 3L), "binary exposure_domain")

  kmat <- matrix(c(0.2, 0.8, 0.1, 0.9), nrow = 2L, byrow = TRUE)
  kern <- margotrs_lmtp_policy_kernel(kmat, waves = 1L)
  c_kern <- margotrs:::.margotrs_compile_policy(kern, 0:1, 2L)
  stopifnot(identical(c_kern$kind, "kernel"), length(c_kern$by_occasion) == 2L,
            identical(as.numeric(c_kern$by_occasion[[2L]][[1L]]), c(1, 0)))

  stopifnot(grepl("risk_ratio_ipsi", capture.output(print(ipsi))[[1L]], fixed = TRUE))
}

test_spec_and_streaming <- function(root) {
  d <- make_synthetic_cohort(40L)
  spec <- margotrs_lmtp_spec(
    data = d, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = c("W1", "W2"), time_varying = list("L2"), censoring = "r2",
    weight = "w", weight_mechanism = "known_baseline_rule", weight_dependencies = "W1",
    cluster = "unit"
  )
  stopifnot(inherits(spec, "margotrs_lmtp_spec"),
            identical(spec$waves, 2L),
            identical(spec$n_participants, 40L),
            identical(spec$independent_units, 10L),
            identical(spec$sampling_unit, "cluster"),
            identical(spec$history_map[[2L]], c("W1", "W2", "A1", "L2")),
            length(capture.output(print(spec))) >= 5L)

  # censoring-only T = 1 spec
  co_spec <- margotrs_lmtp_spec(data = d, id = "id", exposures = NULL, baseline = c("W1", "W2"))
  stopifnot(isTRUE(co_spec$censoring_only), identical(co_spec$waves, 1L), identical(co_spec$exposure_domain, 0L))

  # missing weight_dependencies fails closed
  expect_error(
    margotrs_lmtp_spec(d, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1,
                       baseline = "W1", censoring = "r2", weight = "w"),
    "weight_dependencies"
  )
  # censoring = NULL fails closed when exposures/covariates contain NA
  expect_error(
    margotrs_lmtp_spec(d, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1, baseline = "W1"),
    "supply censoring explicitly"
  )
  # non-monotone censoring fails closed
  bad_d <- d
  bad_d$r2[[1L]] <- FALSE
  bad_d$r3_y[[1L]] <- TRUE
  bad_spec <- margotrs_lmtp_spec(bad_d, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1,
                                 baseline = "W1", censoring = "r2")
  expect_error(
    margotrs:::.margotrs_resolve_outcomes(bad_spec, "y_cont", "continuous", final_masks = "r3_y",
                                          continue_on_outcome_error = FALSE),
    "monotone"
  )

  # streaming JSON writer exact precision & omitted default missingness/reasons
  body_path <- file.path(root, "body.jsonpart")
  spliced_path <- file.path(root, "spliced.json")
  # Default preset in v1.0.0 is five_fam_xbart
  lrn_def <- margotrs_lmtp_learners()
  stopifnot(
    inherits(lrn_def, "margotrs_lmtp_learners"),
    identical(lrn_def$presets$outcome, "five_fam_xbart"),
    identical(length(lrn_def$continuous_outcome), 5L),
    identical(length(lrn_def$binary_outcome), 5L)
  )
  # Consistent argument ordering across all four workflow entry points
  pos_args <- names(formals(margotrs_lmtp_positivity))
  paired_args <- names(formals(margotrs_lmtp_paired))
  pm_args <- names(formals(margotrs_lmtp_policy_mean))
  surv_args <- names(formals(margotrs_lmtp_survival))
  stopifnot(
    match("trim_scope", pos_args) == match("trim", pos_args) + 1L,
    match("final_mask", pos_args) == match("policies", pos_args) + 1L,
    match("trim_scope", paired_args) == match("trim", paired_args) + 1L,
    match("trim_scope", pm_args) == match("trim", pm_args) + 1L,
    match("trim_scope", surv_args) == match("trim", surv_args) + 1L
  )

  lrn <- margotrs_lmtp_learners(preset = "linear", exposure_preset = "exposure_linear",
                                observation_preset = "observation_linear")
  ro <- margotrs:::.margotrs_resolve_outcomes(spec, c("y_cont", "y_bin"),
                                              c(y_cont = "continuous", y_bin = "binary"),
                                              final_masks = c(y_cont = "r3_y", y_bin = "r3_b"))
  margotrs:::.margotrs_stream_batch_body(body_path, spec, 0:1, ro, "continuous", lrn)
  hdr <- list(schema_version = 2L,
              natural = margotrs:::.margotrs_policy_natural_wire(0:1),
              shift = margotrs:::.margotrs_compile_policy(margotrs_lmtp_policy_static(1L), 0:1, 2L),
              config = list(outer_folds = 2L, inner_folds = 2L, root_seed = 2^53 - 1, combiner = "simplex",
                            trim = 0.999, inference = "interval_required", outcome_kind = "continuous",
                            exposure = lrn$exposure, observation = lrn$observation,
                            terminal = lrn$continuous_outcome, stage_one = lrn$stage_one))
  margotrs:::.margotrs_splice_batch_input(spliced_path, hdr, body_path)
  parsed <- jsonlite::read_json(spliced_path, simplifyVector = FALSE)
  stopifnot(identical(parsed$schema_version, 2L),
            identical(parsed$config$root_seed, 2^53 - 1),
            is.null(parsed$shared$original_missingness),
            is.null(parsed$shared$observation_reason),
            is.null(parsed$outcomes[[1L]]$outcome_original_missingness),
            is.null(parsed$outcomes[[1L]]$final_observation_reason),
            length(parsed$shared$participant_id) == 40L,
            length(parsed$outcomes) == 2L,
            !is.null(parsed$outcomes[[2L]]$terminal))

  # offline nested spec tests: numeric trial ordering (2 vs 10), factor trial replacement,
  # equal_per_trial -> weight_mechanism = "estimated", duplicate (person, trial) guard,
  # and separate outcome_data joining on (person, trial)
  df_off <- data.frame(
    pid = c("p1", "p1", "p2", "p2", "p3"),
    tr_num = c(2L, 10L, 2L, 10L, 2L),
    tr_fac = factor(c("early", "late", "early", "late", "early"), levels = c("early", "late")),
    w = c(0, 1, 1, 0, 1),
    a1 = c(0L, 1L, 1L, 0L, 1L),
    y = c(1.0, 2.0, 1.5, 2.5, 1.2),
    stringsAsFactors = FALSE
  )
  ns_num <- margotrs_lmtp_nested_spec(
    data = df_off, person = "pid", trial = "tr_num",
    exposures = "a1", exposure_domain = 0:1, baseline = "w",
    trial_weighting = "equal_per_trial", trial_weights = c(1, 3)
  )
  stopifnot(
    identical(ns_num$weight_mechanism, "estimated"),
    identical(names(ns_num$nested$trial_weights), c("2", "10")),
    abs(ns_num$nested$trial_weights[["10"]] - 0.75) < 1e-12,
    identical(ns_num$cluster_sizes$min, 1L),
    identical(ns_num$cluster_sizes$max, 2L)
  )
  out_off <- df_off[rev(seq_len(nrow(df_off))), c("pid", "tr_num", "y")]
  ro_off <- margotrs:::.margotrs_resolve_outcomes(ns_num, "y", "continuous", outcome_data = out_off)
  stopifnot(identical(ro_off$out_order, rev(seq_len(nrow(df_off)))))
  ns_fac <- margotrs_lmtp_nested_spec(
    data = df_off, person = "pid", trial = "tr_fac",
    exposures = "a1", exposure_domain = 0:1, baseline = c("w", "tr_fac"),
    trial_weighting = "equal_per_trial"
  )
  stopifnot(!"tr_fac" %in% ns_fac$baseline, "tr_fac_late" %in% ns_fac$baseline)
  df_dup <- rbind(df_off, df_off[1L, ])
  df_dup$explicit_id <- paste0("r", seq_len(nrow(df_dup)))
  expect_error(
    margotrs_lmtp_nested_spec(df_dup, person = "pid", trial = "tr_num", id = "explicit_id",
                              exposures = "a1", exposure_domain = 0:1),
    "duplicate (person, trial)"
  )
  expect_error(
    margotrs_lmtp_nested_spec(df_off, person = "pid", trial = "tr_num",
                              exposures = "a1", exposure_domain = 0:1,
                              trial_weighting = "equal_per_trial",
                              weight_mechanism = "known_baseline_rule"),
    "invalid under trial_weighting"
  )
}

test_external_dir_and_lock_recovery <- function(root) {
  repo <- file.path(root, "checkout")
  dir.create(repo)
  file.create(file.path(repo, ".git"))
  expect_error(margotrs:::.margotrs_assert_external_dir(file.path(repo, "out")), "Git checkout")
  stopifnot(nzchar(margotrs:::.margotrs_assert_external_dir(file.path(repo, "out"), allow_in_repo = TRUE)))

  # SemVer 2.0 comparison including hyphenated pre-release and +build metadata
  stopifnot(isTRUE(margotrs:::.margotrs_version_at_least("0.5.0+local", "0.5.0")),
            isTRUE(margotrs:::.margotrs_version_at_least("0.5.1-rc-1", "0.5.0")),
            !isTRUE(margotrs:::.margotrs_version_at_least("0.5.0-rc.1", "0.5.0")),
            !isTRUE(margotrs:::.margotrs_version_at_least("0.4.1", "0.5.0")))

  # committed stale lock cleanup must preserve committed outputs
  out_dir <- file.path(root, "committed_run")
  dir.create(file.path(out_dir, "tables"), recursive = TRUE)
  writeLines('{"ok":true}', file.path(out_dir, "report.json"))
  lock <- file.path(out_dir, ".margot-client.lock")
  dir.create(lock)
  retired <- file.path(out_dir, "tables", ".estimates.csv-retired")
  writeLines("old", retired)
  margotrs:::.margotrs_write_owner(lock, list(
    pid = 999999L,
    host = as.character(Sys.info()[["nodename"]]),
    stage = "committed",
    retired_tables = list(list(dest = file.path(out_dir, "tables", "estimates.csv"), retired = retired))
  ))
  if (.Platform$OS.type == "unix") {
    recovered <- margotrs:::.margotrs_try_recover_stale_lock(lock, out_dir)
    stopifnot(isTRUE(recovered), !dir.exists(lock), !file.exists(retired),
              file.exists(file.path(out_dir, "report.json")))
  }
}

test_live_workflows <- function(root) {
  configured_bin <- Sys.getenv("MARGOT_RS_BIN")
  if (nzchar(configured_bin)) {
    # fail loudly if an explicit MARGOT_RS_BIN is missing or incompatible
    bin <- margotrs:::.margotrs_locate_bin(bin = configured_bin)
  } else {
    bin <- tryCatch(margotrs:::.margotrs_locate_bin(), error = function(e) NULL)
    if (is.null(bin)) {
      message("Skipping live margot-rs workflow tests because MARGOT_RS_BIN is unavailable.")
      return(invisible(NULL))
    }
  }

  ver <- margotrs_version(bin = bin)
  stopifnot(is.null(ver$source_digest))
  digest_line <- suppressWarnings(system2(bin, "--source-digest", stdout = TRUE, stderr = TRUE))
  if (is.null(attr(digest_line, "status"))) {
    pinned <- margotrs_version(bin = bin, include_source_digest = TRUE)
    stopifnot(identical(pinned$source_digest, digest_line), grepl("^[a-f0-9]{64}$", digest_line))
  } else {
    expect_error(margotrs_version(bin = bin, include_source_digest = TRUE), "valid source digest")
  }
  stopifnot(nzchar(ver$engine_version), ver$schema_version >= 1L)

  d <- make_synthetic_cohort(80L, seed = 202L)
  # separate outcome_data with shuffled rows to test strict outcome blinding & ID alignment
  blind_df <- d[, c("id", "unit", "w", "W1", "W2", "a1", "r2", "L2", "a2")]
  out_df <- d[rev(seq_len(nrow(d))), c("id", "r3_y", "r3_b", "y_cont", "y_neg", "y_bin")]
  rownames(out_df) <- NULL

  spec <- margotrs_lmtp_spec(
    data = blind_df, id = "id", exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = c("W1", "W2"), time_varying = list("L2"), censoring = "r2",
    weight = "w", weight_mechanism = "known_baseline_rule", weight_dependencies = "W1",
    cluster = "unit"
  )
  mean_lib <- list(list(algorithm = "mean"))
  fast_lrn <- margotrs_lmtp_learners(
    preset = "linear", exposure_preset = "exposure_linear", observation_preset = "observation_linear",
    exposure = mean_lib, observation = mean_lib,
    continuous_outcome = margotrs_library("linear", "continuous"),
    binary_outcome = margotrs_library("linear", "binary"),
    stage_one = margotrs_library("linear", "continuous")
  )
  law_store <- file.path(root, "shared_laws")
  pols <- list(
    static_1 = margotrs_lmtp_policy_static(1L),
    ipsi_2 = margotrs_lmtp_policy_risk_ratio_ipsi(1L, 2.0)
  )

  # 1. Positivity audit reusing shared spec & law_store
  pos <- margotrs_lmtp_positivity(
    spec = spec, policies = pols, learners = fast_lrn,
    folds = 2L, inner_folds = 2L, seed = 42L, threads = 1L,
    out_dir = file.path(root, "positivity"), law_store_dir = law_store, bin = bin
  )
  stopifnot(inherits(pos, "margotrs_positivity"),
            identical(pos$status$overall, "completed"),
            nrow(pos$policies) == 2L,
            length(pos$diagnostics$exposure_law_digests) == 2L,
            !file.exists(file.path(root, "positivity", "input.json")),
            length(capture.output(print(pos))) >= 4L)
  pos_reloaded <- margotrs_read(file.path(root, "positivity"), bin = bin)
  stopifnot(inherits(pos_reloaded, "margotrs_positivity"),
            identical(pos_reloaded$policies, pos$policies))

  # 2. Paired two-arm workflow with mixed outcomes + separate shuffled outcome_data
  fit <- margotrs_lmtp_paired(
    spec = spec,
    outcomes = c("y_cont", "y_neg", "y_bin"),
    outcome_kinds = c(y_cont = "continuous", y_neg = "continuous", y_bin = "binary"),
    policies = pols,
    outcome_data = out_df,
    final_masks = c(y_cont = "r3_y", y_neg = "r3_y", y_bin = "r3_b"),
    learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    request_risk_ratio = c(y_cont = TRUE, y_neg = TRUE, y_bin = TRUE),
    out_dir = file.path(root, "paired"),
    law_store_dir = law_store,
    report_detail = "eif",
    bin = bin
  )
  stopifnot(inherits(fit, "margotrs_fit"),
            inherits(fit, "margotrs_lmtp_paired"),
            identical(fit$status$overall, "completed"),
            !file.exists(file.path(root, "paired", "static_1", "input.json")),
            identical(fit$diagnostics$per_policy$static_1$exposure_law_digests,
                      pos$diagnostics$exposure_law_digests),
            as.numeric(utils::object.size(fit)) < 5 * 1024 * 1024,
            length(capture.output(print(fit))) >= 4L)

  # unified 23-column schema check on margotrs_effects() & margotrs_contrast()
  expected_cols <- c(
    "outcome", "outcome_kind", "policy", "reference", "estimand", "scale",
    "policy_point", "reference_point", "estimate", "std_error", "se_scale",
    "conf_level", "ci_low", "ci_high", "null_value", "p_value",
    "interval_status", "unavailable_reasons", "trim",
    "degraded_exposure_laws", "degraded_nuisance_laws",
    "independent_units", "source"
  )
  eff <- margotrs_effects(fit)
  con_diff <- margotrs_contrast(fit, scale = "difference")
  con_ratio <- margotrs_contrast(fit, scale = "ratio")
  stopifnot(identical(names(eff), expected_cols),
            identical(names(con_diff), expected_cols),
            identical(names(con_ratio), expected_cols),
            all(con_diff$source == "engine"),
            all(con_diff$se_scale == "identity"),
            all(con_ratio$se_scale == "log"),
            all(con_ratio$interval_status[con_ratio$outcome == "y_neg"] == "unavailable"),
            all(con_ratio$interval_status[con_ratio$outcome == "y_bin"] == "nominal"))

  # lossless reload via margotrs_read()
  reloaded <- margotrs_read(file.path(root, "paired"), bin = bin)
  stopifnot(identical(margotrs_effects(reloaded), eff),
            identical(margotrs_contrast(reloaded), con_diff))

  # within-fit policy-vs-policy contrast (lazy atomic EIF)
  pvp <- margotrs_contrast(reloaded, policy = "static_1", reference = "ipsi_2", scale = "difference", bin = bin)
  stopifnot(identical(names(pvp), expected_cols), nrow(pvp) == 3L, all(pvp$source == "eif"))

  # lazy atomic EIF & scalar fit_signature
  e1 <- margotrs_eif(reloaded, outcome = "y_cont", policy = "static_1", arm = "shift", bin = bin)
  stopifnot(inherits(e1, "margotrs_eif"),
            is.numeric(e1$eif), !is.list(e1$eif),
            length(e1$eif) == 20L,
            is.character(e1$fit_signature), length(e1$fit_signature) == 1L)

  # the saved design is keyed by participant, while inference uses clusters
  reordered <- spec
  reordered$data <- spec$data[rev(seq_len(nrow(spec$data))), ]
  weighted <- margotrs_eif(reloaded, outcome = "y_cont", policy = "static_1",
                           arm = "shift", bin = bin, spec = reordered)
  totals <- tapply(spec$data$w, spec$cluster_ids, sum)
  stopifnot(is.null(e1$baseline_mass), identical(weighted$weights, e1$weights),
            identical(weighted$eif, e1$eif),
            isTRUE(all.equal(weighted$baseline_mass, as.numeric(totals[e1$id]) / sum(totals))))
  reordered$data$w[1L] <- reordered$data$w[1L] + 1
  expect_error(margotrs_eif(reloaded, outcome = "y_cont", policy = "static_1",
                             spec = reordered, bin = bin), "do not match the fitted design")

  # diagnostics
  diag <- margotrs_diagnostics(reloaded)
  stopifnot(all(c("summary", "support", "learners", "degraded_exposure", "degraded_nuisance", "failed_outcomes", "timings") %in% names(diag)),
            nrow(diag$summary) == 2L, nrow(diag$support) > 0L, nrow(diag$learners) > 0L)

  # lmtp & lmtp_contrast adapters
  c_lmtp <- margotrs_as_lmtp_contrast(reloaded, scale = "difference", outcome = "y_cont", policy = "static_1", bin = bin)
  stopifnot(inherits(c_lmtp, "lmtp_contrast"), identical(c_lmtp$type, "additive"),
            isTRUE(all.equal(c_lmtp$estimates$estimate,
                             con_diff$estimate[con_diff$policy == "static_1" & con_diff$outcome == "y_cont"])))
  expect_error(
    margotrs_as_lmtp_contrast(reloaded, scale = "ratio", outcome = "y_neg", policy = "static_1", bin = bin),
    "ratio contrast unavailable"
  )
  if (requireNamespace("ife", quietly = TRUE)) {
    l_s <- margotrs_as_lmtp(reloaded, outcome = "y_cont", policy = "static_1", arm = "shift", bin = bin)
    l_n <- margotrs_as_lmtp(reloaded, outcome = "y_cont", policy = "static_1", arm = "natural", bin = bin)
    stopifnot(inherits(l_s, "lmtp"), is.character(attr(l_s, "margotrs")$fit_signature))
    if (requireNamespace("lmtp", quietly = TRUE)) {
      lc <- lmtp::lmtp_contrast(l_s, ref = l_n, type = "additive")
      stopifnot(isTRUE(all.equal(lc$estimates$estimate, c_lmtp$estimates$estimate, tolerance = 1e-10)),
                isTRUE(all.equal(lc$estimates$std.error, c_lmtp$estimates$std.error, tolerance = 1e-10)))
    }
  }

  # 3. Single-arm policy_mean parity with paired shift + two-fit contrast + stage_predictions
  sa_shift <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "sa_shift"), law_store_dir = law_store,
    report_detail = "full", retain_stage_predictions = TRUE, bin = bin
  )
  sa_nat <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_map(images = 0:1)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "sa_nat"), law_store_dir = law_store,
    report_detail = "eif", bin = bin
  )
  sa_con <- margotrs_contrast(sa_shift, ref = sa_nat, scale = "difference", bin = bin)
  pair_row <- con_diff[con_diff$policy == "static_1" & con_diff$outcome == "y_cont", , drop = FALSE]
  stopifnot(isTRUE(all.equal(sa_con$estimate, pair_row$estimate, tolerance = 1e-10)),
            isTRUE(all.equal(sa_con$std_error, pair_row$std_error, tolerance = 1e-10)))
  sp <- margotrs_stage_predictions(sa_shift, outcome = "y_cont", bin = bin)
  stopifnot(is.list(sp$stage_predictions), length(sp$stage_predictions) >= 1L, length(sp$outer_membership) == 80L)

  # 4. T = 1 censoring-only AIPW via exposures = NULL
  co_spec <- margotrs_lmtp_spec(data = d, id = "id", exposures = NULL, baseline = c("W1", "W2"), cluster = "unit")
  co_fit <- margotrs_lmtp_policy_mean(
    spec = co_spec, outcomes = "y_cont", outcome_kinds = "continuous",
    final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "censoring_only"), bin = bin
  )
  co_eff <- margotrs_effects(co_fit)
  stopifnot(nrow(co_eff) == 1L, identical(co_eff$estimand, "policy_mean"),
            identical(co_eff$policy, "natural"), is.finite(co_eff$estimate), is.finite(co_eff$std_error))

  # 5. Outcome-local preflight isolation with continue_on_outcome_error = TRUE
  bad_out <- out_df
  bad_out$y_bad <- bad_out$y_bin
  bad_out$y_bad[which(bad_out$r3_b)[[1L]]] <- 9L
  partial_fit <- suppressWarnings(margotrs_lmtp_paired(
    spec = spec, outcomes = c("y_cont", "y_bad"),
    outcome_kinds = c(y_cont = "continuous", y_bad = "binary"),
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = bad_out, final_masks = c(y_cont = "r3_y", y_bad = "r3_b"),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "partial"), law_store_dir = law_store,
    continue_on_outcome_error = TRUE, bin = bin
  ))
  stopifnot(identical(partial_fit$status$overall, "partial"),
            nrow(partial_fit$status$failed_outcomes) == 1L,
            identical(partial_fit$status$failed_outcomes$outcome[[1L]], "y_bad"))
  expect_error(margotrs_effects(partial_fit), "allow_partial = TRUE")
  expect_error(margotrs_eif(partial_fit, outcome = "y_cont", bin = bin), "allow_partial = TRUE")
  eif_part_ok <- margotrs_eif(partial_fit, outcome = "y_cont", allow_partial = TRUE, bin = bin)
  stopifnot(inherits(eif_part_ok, "margotrs_eif"), isTRUE(eif_part_ok$partial_batch))
  stopifnot(nrow(margotrs_effects(partial_fit, allow_partial = TRUE)) >= 2L)

  # 6. Degraded-law fail-fast default & allow_degraded override
  deg_lrn <- margotrs_lmtp_learners(
    exposure = list(
      list(algorithm = "mean"),
      list(algorithm = "proportional_odds",
           controls = list(penalty = 1e-6, tolerance = 1e-15, max_iterations = 1L, standardize = TRUE))
    ),
    observation = mean_lib,
    continuous_outcome = mean_lib,
    binary_outcome = mean_lib,
    stage_one = mean_lib
  )
  # default fail_on_degraded_exposure_law = TRUE aborts with structured degraded_laws diagnostics
  expect_error(
    margotrs_lmtp_paired(
      spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
      policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
      outcome_data = out_df, final_masks = "r3_y", learners = deg_lrn,
      folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
      out_dir = file.path(root, "deg_fail"), bin = bin
    ),
    "degraded_laws:"
  )
  # when fail_on_degraded_exposure_law = FALSE, fit completes with warning but accessors block unless allow_degraded = TRUE
  deg_fit <- suppressWarnings(margotrs_lmtp_paired(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = deg_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "deg_allow"),
    fail_on_degraded_exposure_law = FALSE, fail_on_degraded_nuisance_law = FALSE,
    bin = bin
  ))
  stopifnot(nrow(deg_fit$status$degraded_exposure_laws) > 0L)
  expect_error(margotrs_effects(deg_fit), "allow_degraded = TRUE")
  expect_error(margotrs_eif(deg_fit, outcome = "y_cont", policy = "static_1", bin = bin), "allow_degraded = TRUE")
  stopifnot(nrow(margotrs_effects(deg_fit, allow_degraded = TRUE)) >= 2L)

  # 7. Non-identity paired reference fails closed before creating output dir
  expect_error(
    margotrs_lmtp_paired(
      spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
      policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
      reference = list(static_0 = margotrs_lmtp_policy_static(0L)),
      outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
      folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
      out_dir = file.path(root, "bad_ref"), bin = bin
    ),
    "identity natural reference"
  )
  stopifnot(!dir.exists(file.path(root, "bad_ref")))

  # 8. Cross-fit contrast against reference = "natural" with different learners must NOT reuse fit A's stored contrast
  mean_only_lrn <- margotrs_lmtp_learners(
    exposure = mean_lib, observation = mean_lib,
    continuous_outcome = mean_lib, binary_outcome = mean_lib, stage_one = mean_lib
  )
  fit_b <- margotrs_lmtp_paired(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = mean_only_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "paired_mean_only"), law_store_dir = law_store,
    report_detail = "eif", bin = bin
  )
  xf <- margotrs_contrast(fit, ref = fit_b, policy = "static_1", reference = "natural",
                          outcome = "y_cont", scale = "difference", bin = bin)
  stopifnot(nrow(xf) == 1L,
            identical(xf$source, "eif"),
            isTRUE(all.equal(xf$estimate, xf$policy_point - xf$reference_point, tolerance = 1e-12)))

  # 9. Overwriting a saved fit with changed outcomes causes old_fit's lazy EIF read to fail closed
  ow_dir <- file.path(root, "overwrite_check")
  old_fit <- margotrs_lmtp_paired(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = ow_dir, law_store_dir = law_store, report_detail = "eif", bin = bin
  )
  shifted_out <- out_df
  shifted_out$y_cont <- shifted_out$y_cont + 10.0
  new_fit <- margotrs_lmtp_paired(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = shifted_out, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = ow_dir, law_store_dir = law_store, report_detail = "eif",
    overwrite = TRUE, bin = bin
  )
  stopifnot(is.finite(margotrs_eif(new_fit, outcome = "y_cont", policy = "static_1", bin = bin)$point))
  expect_error(margotrs_eif(old_fit, outcome = "y_cont", policy = "static_1", bin = bin),
               "no longer matches")

  # 10. Failed multi-policy overwrite retires previous manifest so margotrs_read() refuses mixed generations
  mix_dir <- file.path(root, "mix_check")
  margotrs_lmtp_paired(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = pols, outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = mix_dir, law_store_dir = law_store, report_detail = "compact", bin = bin
  )
  # lock second policy subdir with a live-PID owner so policy 2 fails mid-overwrite
  p2_lock <- file.path(mix_dir, "ipsi_2", ".margot-client.lock")
  dir.create(p2_lock)
  margotrs:::.margotrs_write_owner(p2_lock, list(pid = Sys.getpid(), host = as.character(Sys.info()[["nodename"]]), stage = "running"))
  expect_error(
    margotrs_lmtp_paired(
      spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
      policies = pols, outcome_data = shifted_out, final_masks = "r3_y", learners = fast_lrn,
      folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
      out_dir = mix_dir, law_store_dir = law_store, report_detail = "compact",
      overwrite = TRUE, bin = bin
    ),
    "locked"
  )
  unlink(p2_lock, recursive = TRUE)
  expect_error(margotrs_read(mix_dir, bin = bin), "neither manifest.json nor report.json")

  # 11. Compact-report cross-fit ratio contrast returns clean unavailable row (no crash)
  c1 <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "compact_1"), law_store_dir = law_store,
    report_detail = "compact", bin = bin
  )
  c2 <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_map(images = 0:1)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "compact_2"), law_store_dir = law_store,
    report_detail = "compact", bin = bin
  )
  cr <- margotrs_contrast(c1, ref = c2, scale = "ratio", bin = bin)
  stopifnot(nrow(cr) == 1L, identical(cr$interval_status, "unavailable"))
  # incompatible outer_folds on compact fits must still error (never hidden by unavailable fallback)
  c2_f3 <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_map(images = 0:1)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 1, seed = 42L, threads = 1L,
    out_dir = file.path(root, "compact_2_f3"), law_store_dir = law_store,
    report_detail = "compact", bin = bin
  )
  expect_error(margotrs_contrast(c1, ref = c2_f3, scale = "ratio", bin = bin), "cannot contrast fits")

  # 12. Law store dry-run prune
  pruned <- margotrs_prune_law_store(law_store, dry_run = TRUE, bin = bin)
  stopifnot(is.list(pruned), isTRUE(pruned$dry_run))

  # 13. Positive-weight & per-occasion trim_scope workflows, canonicalisation, and contrast guard
  fit_occ <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L, threads = 1L,
    out_dir = file.path(root, "trim_occ"), law_store_dir = law_store,
    report_detail = "eif", bin = bin, trim_scope = "per_occasion_positive"
  )
  fit_all <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_map(images = 0:1)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L, threads = 1L,
    out_dir = file.path(root, "trim_all"), law_store_dir = law_store,
    report_detail = "eif", bin = bin, trim_scope = "pooled_all"
  )
  stopifnot(identical(fit_occ$metadata$trim_scope, "per_occasion_positive"))
  stopifnot(identical(fit_all$metadata$trim_scope, "pooled_all"))
  # Verify scope propagated into the Rust engine report (not just R metadata).
  eif_occ <- margotrs_eif(fit_occ, outcome = "y_cont", policy = "static_1")
  eif_all <- margotrs_eif(fit_all, outcome = "y_cont", policy = "natural")
  stopifnot(identical(eif_occ$trim_scope, "per_occasion_positive"))
  stopifnot(identical(eif_all$trim_scope, "pooled_all"))
  # Mismatched trim_scope must fail contrast check (even at identical trim = 0.95).
  expect_error(margotrs_contrast(fit_occ, ref = fit_all, scale = "difference", bin = bin), "cannot contrast fits")
  # Matching per_occasion_positive fits contrast cleanly.
  fit_occ_nat <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_map(images = 0:1)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L, threads = 1L,
    out_dir = file.path(root, "trim_occ_nat"), law_store_dir = law_store,
    report_detail = "eif", bin = bin, trim_scope = "per_occasion_positive"
  )
  con_occ <- margotrs_contrast(fit_occ, ref = fit_occ_nat, scale = "difference", bin = bin)
  stopifnot(nrow(con_occ) == 1L, is.finite(con_occ$estimate))
  # trim = 1.0 canonicalises trim_scope to pooled_all so contrasts match.
  fit_untrim_occ <- margotrs_lmtp_policy_mean(
    spec = spec, outcomes = "y_cont", outcome_kinds = "continuous",
    policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    outcome_data = out_df, final_masks = "r3_y", learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "untrim_occ"), law_store_dir = law_store,
    report_detail = "eif", bin = bin, trim_scope = "per_occasion_positive"
  )
  stopifnot(identical(fit_untrim_occ$metadata$trim_scope, "pooled_all"))
  stopifnot(identical(margotrs_eif(fit_untrim_occ, outcome = "y_cont", policy = "static_1")$trim_scope, "pooled_all"))
  # Positivity preview with per_occasion_positive succeeds and records scope in engine output.
  pos_occ <- margotrs_lmtp_positivity(
    spec = spec, policies = list(static_1 = margotrs_lmtp_policy_static(1L)),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L,
    threads = 1L, out_dir = file.path(root, "pos_occ"), law_store_dir = law_store,
    bin = bin, trim_scope = "per_occasion_positive"
  )
  stopifnot(identical(pos_occ$metadata$trim_scope, "per_occasion_positive"))
  stopifnot(identical(as.character(pos_occ$diagnostics$policies$trim_scope[[1L]]), "per_occasion_positive"))
  stopifnot(nzchar(as.character(pos_occ$diagnostics$policies$thresholds_by_occasion[[1L]])))
  expect_error(
    margotrs_lmtp_positivity(
      spec = spec, policies = list(), learners = fast_lrn, folds = 2L, inner_folds = 2L,
      trim = 0.95, seed = 42L, out_dir = file.path(root, "pos_bad"),
      bin = bin, trim_scope = "bogus"
    ),
    "arg"
  )

  # 14. Continuous-exposure LMTP workflows: paired, single-arm, policy_fn temporal guard, positivity warm reuse & trim_scope
  set.seed(2026)
  n_c <- 180L
  w_c <- rbinom(n_c, 1L, 0.5)
  a1_c <- pmin(pmax(0.1 + 0.75 * runif(n_c) + 0.08 * w_c, 0), 1)
  r2_c <- as.integer(runif(n_c) < (0.9 - 0.1 * w_c))
  l2_c <- ifelse(r2_c == 1L, rbinom(n_c, 1L, 0.3 + 0.25 * a1_c), NA_real_)
  a2_c <- ifelse(r2_c == 1L, pmin(pmax(0.1 + 0.7 * runif(n_c) + 0.1 * l2_c, 0), 1), NA_real_)
  r3_c <- ifelse(r2_c == 1L, as.integer(runif(n_c) < 0.85), 0L)
  y_c <- ifelse(r3_c == 1L, 0.3 * w_c + 0.4 * l2_c + a1_c^2 + 0.5 * a2_c + rnorm(n_c, 0, 0.15), NA_real_)
  df_c <- data.frame(
    id = sprintf("c%04d", seq_len(n_c)),
    w = w_c, a1 = a1_c, r2 = r2_c, l2 = l2_c, a2 = a2_c, r3 = r3_c, y = y_c,
    stringsAsFactors = FALSE
  )
  spec_c <- margotrs_lmtp_spec(
    data = df_c, id = "id", exposures = c("a1", "a2"),
    baseline = "w", time_varying = list("l2"), censoring = "r2",
    exposure_type = "continuous"
  )
  stopifnot(identical(spec_c$exposure_type, "continuous"))
  expect_error(
    margotrs_lmtp_spec(data = df_c, id = "id", exposures = c("a1", "a2"),
                       exposure_domain = 0:1, baseline = "w", exposure_type = "continuous"),
    "exposure_domain = NULL"
  )
  pol_guarded <- margotrs_lmtp_policy_shift_continuous(delta = 0.15, min = 0, max = 1, boundary = "keep")
  pol_dyn <- margotrs_lmtp_policy_fn(function(d, trt) {
    # verify temporal order: wave 1 sees only w + a1, NOT l2/a2/y!
    if (identical(trt, "a1")) {
      stopifnot(!any(c("l2", "a2", "y") %in% names(d)))
      ifelse(d[[trt]] + 0.15 <= 1, d[[trt]] + 0.15, d[[trt]])
    } else {
      stopifnot("l2" %in% names(d), !"y" %in% names(d))
      delta2 <- 0.10 + 0.05 * d$l2
      ifelse(d[[trt]] + delta2 <= 1, d[[trt]] + delta2, d[[trt]])
    }
  }, label = "dynamic_guarded")
  lrn_c <- margotrs_lmtp_learners(
    preset = "linear",
    observation_preset = "observation_linear",
    density_ratio_preset = "density_ratio_nonlinear",
    learner_args = list(n_trees = 20L, n_rounds = 15L)
  )
  law_store_c <- file.path(root, "law_store_cont")
  pos_c <- margotrs_lmtp_positivity(
    spec = spec_c,
    policies = list(guarded = pol_guarded, natural = margotrs_lmtp_policy_natural()),
    learners = lrn_c, folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L,
    threads = 1L, out_dir = file.path(root, "pos_cont"),
    law_store_dir = law_store_c, record_timings = TRUE, bin = bin
  )
  stopifnot(inherits(pos_c, "margotrs_positivity"), length(pos_c$status$blocking_policies) == 0L)

  fit_c_paired <- margotrs_lmtp_paired(
    spec = spec_c, outcomes = "y", outcome_kinds = "continuous",
    policies = list(guarded = pol_guarded, dyn = pol_dyn),
    final_masks = "r3", learners = lrn_c, folds = 2L, inner_folds = 2L,
    trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "paired_cont"), law_store_dir = law_store_c,
    record_timings = TRUE, bin = bin
  )
  eff_c <- margotrs_effects(fit_c_paired)
  stopifnot(nrow(eff_c) >= 4L, all(is.finite(eff_c$estimate)))

  fit_c_single <- margotrs_lmtp_policy_mean(
    spec = spec_c, outcomes = "y", outcome_kinds = "continuous",
    policies = list(guarded = pol_guarded),
    final_masks = "r3", learners = lrn_c, folds = 2L, inner_folds = 2L,
    trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "single_cont"), law_store_dir = law_store_c, bin = bin
  )
  eff_s <- margotrs_effects(fit_c_single)
  eff_p_shift <- eff_c[eff_c$policy == "guarded" & eff_c$estimand == "policy_mean", ]
  stopifnot(abs(eff_s$estimate[[1L]] - eff_p_shift$estimate[[1L]]) < 1e-12)

  # singular hard clamp must fail closed by default on atomless continuous data
  pol_clamp <- margotrs_lmtp_policy_shift_continuous(delta = 0.30, min = 0, max = 1, boundary = "clamp")
  expect_error(
    margotrs_lmtp_policy_mean(
      spec = spec_c, outcomes = "y", outcome_kinds = "continuous",
      policies = list(clamp = pol_clamp),
      final_masks = "r3", learners = lrn_c, folds = 2L, inner_folds = 2L,
      trim = 1.0, seed = 42L, threads = 1L,
      out_dir = file.path(root, "clamp_fail"), bin = bin
    ),
    "singular"
  )

  # Continuous positivity + policy_mean also honour per_occasion_positive trim_scope
  pos_c_occ <- margotrs_lmtp_positivity(
    spec = spec_c,
    policies = list(guarded = pol_guarded),
    learners = lrn_c, folds = 2L, inner_folds = 2L, trim = 0.90, seed = 42L,
    threads = 1L, out_dir = file.path(root, "pos_cont_occ"),
    law_store_dir = law_store_c, bin = bin, trim_scope = "per_occasion_positive"
  )
  stopifnot(
    identical(pos_c_occ$metadata$trim_scope, "per_occasion_positive"),
    identical(as.character(pos_c_occ$diagnostics$policies$trim_scope[[1L]]), "per_occasion_positive"),
    nzchar(as.character(pos_c_occ$diagnostics$policies$thresholds_by_occasion[[1L]]))
  )
  fit_c_occ <- margotrs_lmtp_policy_mean(
    spec = spec_c, outcomes = "y", outcome_kinds = "continuous",
    policies = list(guarded = pol_guarded),
    final_masks = "r3", learners = lrn_c, folds = 2L, inner_folds = 2L,
    trim = 0.90, seed = 42L, threads = 1L,
    out_dir = file.path(root, "single_cont_occ"), law_store_dir = law_store_c,
    bin = bin, trim_scope = "per_occasion_positive"
  )
  stopifnot(all(is.finite(margotrs_effects(fit_c_occ)$estimate)))

  # policy_fn must reject cross-row aggregation (sample mean leakage), and natural policy works on discrete specs
  pol_leak <- margotrs_lmtp_policy_fn(function(d, trt) d[[trt]] + mean(d[[trt]]))
  expect_error(
    margotrs:::.margotrs_compile_continuous_policy(pol_leak, spec_c),
    "strictly row-local"
  )
  nat_disc <- margotrs:::.margotrs_compile_policy(
    margotrs_lmtp_policy_natural(),
    spec$exposure_domain,
    spec$waves
  )
  stopifnot(
    identical(nat_disc$kind, "deterministic_map"),
    identical(as.integer(nat_disc$images), as.integer(spec$exposure_domain))
  )

  # 15. Stage 3 stacked / nested target-trial clustered SDR (unequal clusters, discrete + continuous, standalone read)
  set.seed(303)
  n_pers <- 60L
  rows_n <- list()
  for (p in seq_len(n_pers)) {
    m_c <- if (p %% 5L == 0L) 1L else if (p %% 2L == 0L) 2L else 3L
    u_p <- stats::rnorm(1L, 0, 0.5)
    for (s in seq_len(m_c)) {
      w_val <- stats::rbinom(1L, 1L, stats::plogis(u_p))
      a1_val <- stats::rbinom(1L, 1L, stats::plogis(0.3 * w_val + 0.3 * u_p))
      a1_c_val <- pmin(pmax(0.15 + 0.65 * stats::runif(1L) + 0.1 * w_val, 0), 1)
      r2_val <- as.integer(stats::runif(1L) < 0.88)
      l2_val <- if (r2_val == 1L) stats::rbinom(1L, 1L, 0.3 + 0.3 * a1_val) else NA_real_
      a2_val <- if (r2_val == 1L) stats::rbinom(1L, 1L, stats::plogis(0.2 * l2_val + 0.3 * u_p)) else NA_integer_
      a2_c_val <- if (r2_val == 1L) pmin(pmax(0.15 + 0.65 * stats::runif(1L) + 0.1 * l2_val, 0), 1) else NA_real_
      r3_val <- if (r2_val == 1L) as.integer(stats::runif(1L) < 0.90) else 0L
      y_val <- if (r3_val == 1L) 1.0 + 0.5 * u_p + 0.5 * s + 0.6 * (a1_val + a2_val) + stats::rnorm(1L, 0, 0.2) else NA_real_
      rows_n[[length(rows_n) + 1L]] <- data.frame(
        person_id = sprintf("pers_%03d", p),
        trial_start = as.integer(s),
        w = w_val, a1 = a1_val, a2 = a2_val, a1_c = a1_c_val, a2_c = a2_c_val,
        r2 = r2_val, l2 = l2_val, r3 = r3_val, y = y_val,
        stringsAsFactors = FALSE
      )
    }
  }
  df_n <- do.call(rbind, rows_n)
  spec_n <- margotrs_lmtp_nested_spec(
    data = df_n, person = "person_id", trial = "trial_start",
    exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = "r2",
    trial_weighting = "supplied"
  )
  stopifnot(
    identical(spec_n$sampling_unit, "cluster"),
    identical(spec_n$independent_units, n_pers),
    "trial_start" %in% spec_n$baseline,
    identical(spec_n$cluster_sizes$min, 1L),
    identical(spec_n$cluster_sizes$max, 3L)
  )
  # Check equal_per_trial sums match equal trial mixture shares (1/3 each) and sets weight_mechanism = "estimated"
  spec_n_eq <- margotrs_lmtp_nested_spec(
    data = df_n, person = "person_id", trial = "trial_start",
    exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = "r2",
    trial_weighting = "equal_per_trial"
  )
  tw_sums <- tapply(spec_n_eq$data[[spec_n_eq$weight]], df_n$trial_start, sum)
  stopifnot(
    identical(spec_n_eq$weight_mechanism, "estimated"),
    "trial_start" %in% spec_n_eq$weight_dependencies,
    max(abs(as.numeric(tw_sums) / sum(tw_sums) - 1 / 3)) < 1e-12
  )

  fit_n_dir <- file.path(root, "nested_paired")
  fit_n <- margotrs_lmtp_paired(
    spec = spec_n, outcomes = "y", outcome_kinds = "continuous",
    policies = list(always_1 = margotrs_lmtp_policy_static(1L)),
    final_masks = "r3", learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = fit_n_dir, report_detail = "eif", bin = bin
  )
  eff_n <- margotrs_effects(fit_n)
  stopifnot(all(eff_n$independent_units == n_pers), all(is.finite(eff_n$std_error)))
  # Verify standalone report.json read (without manifest.json) preserves cluster metadata
  standalone_dir <- file.path(root, "nested_standalone")
  dir.create(standalone_dir)
  file.copy(file.path(fit_n_dir, "always_1", "report.json"), file.path(standalone_dir, "report.json"))
  read_sa <- margotrs_read(standalone_dir, bin = bin)
  stopifnot(
    identical(read_sa$metadata$sampling_unit, "cluster"),
    identical(read_sa$metadata$independent_units, n_pers),
    identical(read_sa$metadata$n_participants, nrow(df_n))
  )

  # Nested continuous exposure shift + single-arm contrast with unequal clusters (and separate outcome_data join)
  spec_nc <- margotrs_lmtp_nested_spec(
    data = df_n[, setdiff(names(df_n), c("y", "r3"))], person = "person_id", trial = "trial_start",
    exposures = c("a1_c", "a2_c"), baseline = "w",
    time_varying = list("l2"), censoring = "r2",
    trial_weighting = "supplied", exposure_type = "continuous"
  )
  fit_nc <- margotrs_lmtp_policy_mean(
    spec = spec_nc, outcomes = "y", outcome_kinds = "continuous",
    outcome_data = df_n[rev(seq_len(nrow(df_n))), c("person_id", "trial_start", "r3", "y")],
    policies = list(
      natural = margotrs_lmtp_policy_natural(),
      guarded = margotrs_lmtp_policy_shift_continuous(delta = 0.15, min = 0, max = 1, boundary = "keep")
    ),
    final_masks = "r3", learners = lrn_c,
    folds = 3L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "nested_cont_sa"), report_detail = "eif", bin = bin
  )
  con_nc <- margotrs_contrast(fit_nc, policy = "guarded", reference = "natural", scale = "difference", bin = bin)
  stopifnot(nrow(con_nc) == 1L, identical(con_nc$independent_units[[1L]], n_pers), is.finite(con_nc$std_error[[1L]]))
  # Verify margotrs_contrast() forwards cluster mapping cleanly for legacy participant_d vs unit_d alignment
  con_nc_cl <- margotrs_contrast(
    fit_nc, policy = "guarded", reference = "natural", scale = "difference",
    cluster = stats::setNames(spec_nc$cluster_ids, spec_nc$participant_ids),
    bin = bin
  )
  stopifnot(abs(con_nc_cl$std_error[[1L]] - con_nc$std_error[[1L]]) < 1e-12)

  # T = 1 positivity with outcome-free final_mask -> law_store reuse -> T = 1 paired vs single-arm parity
  set.seed(101)
  n_t1 <- 90L
  df_t1 <- data.frame(
    id = sprintf("t1_%03d", seq_len(n_t1)),
    w = stats::rnorm(n_t1),
    a1 = stats::rbinom(n_t1, 1L, 0.5),
    stringsAsFactors = FALSE
  )
  df_t1$r2 <- stats::rbinom(n_t1, 1L, stats::plogis(1.2 + 0.3 * df_t1$w))
  df_t1$y <- ifelse(df_t1$r2 == 1L, 0.4 + 0.5 * df_t1$a1 + 0.3 * df_t1$w + stats::rnorm(n_t1, 0, 0.25), NA_real_)
  spec_t1 <- margotrs_lmtp_spec(
    data = df_t1, id = "id", exposures = "a1", exposure_domain = 0:1,
    baseline = "w"
  )
  t1_law_dir <- file.path(root, "t1_laws")
  pos_t1 <- margotrs_lmtp_positivity(
    spec = spec_t1,
    policies = list(always_1 = margotrs_lmtp_policy_static(1L)),
    learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 0.99, trim_scope = "per_occasion_positive",
    final_mask = "r2",
    seed = 42L, threads = 1L,
    out_dir = file.path(root, "t1_pos"), law_store_dir = t1_law_dir, bin = bin
  )
  stopifnot(
    identical(pos_t1$diagnostics$baseline$censoring_mode, "terminal_only"),
    length(pos_t1$diagnostics$observation_laws) == 1L,
    identical(pos_t1$policies$paired_contrast_basis[[1L]], "joint_through_q_T"),
    is.finite(pos_t1$policies$paired_sqrt_d2_sum[[1L]]),
    is.finite(pos_t1$policies$paired_top_1pct_d2_share[[1L]]),
    is.finite(pos_t1$policies$paired_max_unit_d2_share[[1L]]),
    is.finite(pos_t1$policies$paired_n_var[[1L]]),
    is.finite(pos_t1$policies$capped_paired_sqrt_d2_sum[[1L]])
  )
  fit_t1_paired <- margotrs_lmtp_paired(
    spec = spec_t1, outcomes = "y", outcome_kinds = "continuous",
    policies = list(always_1 = margotrs_lmtp_policy_static(1L)),
    final_masks = "r2", learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "t1_paired"), law_store_dir = t1_law_dir,
    report_detail = "eif", bin = bin
  )
  fit_t1_sa <- margotrs_lmtp_policy_mean(
    spec = spec_t1, outcomes = "y", outcome_kinds = "continuous",
    policies = list(natural = margotrs_lmtp_policy_natural(), always_1 = margotrs_lmtp_policy_static(1L)),
    final_masks = "r2", learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "t1_sa"), law_store_dir = t1_law_dir,
    report_detail = "eif", bin = bin
  )
  con_t1_sa <- margotrs_contrast(fit_t1_sa, policy = "always_1", reference = "natural", scale = "difference", bin = bin)
  eff_t1_p <- margotrs_effects(fit_t1_paired, estimand = "difference")
  stopifnot(
    abs(eff_t1_p$estimate[[1L]] - con_t1_sa$estimate[[1L]]) < 1e-12,
    abs(eff_t1_p$std_error[[1L]] - con_t1_sa$std_error[[1L]]) < 1e-12,
    all(is.finite(fit_t1_paired$diagnostics$support$max_unit_contrast_variance_share)),
    all(is.finite(fit_t1_paired$diagnostics$support$contrast_n_var))
  )

  # Stage 4 pure-Rust screened HAL live paired fits (continuous & binary, 2-wave with auto-CV)
  df_hal <- make_synthetic_cohort(n = 240L, seed = 101L)
  df_hal$r3_y <- df_hal$r2 & (seq_len(nrow(df_hal)) %% 5L != 0L)
  df_hal$r3_b <- df_hal$r2 & (seq_len(nrow(df_hal)) %% 4L != 0L)
  df_hal$y_cont <- ifelse(df_hal$r3_y, 2.0 + 0.8 * df_hal$a1 + 1.1 * df_hal$a2 + 0.5 * df_hal$W1, NA_real_)
  df_hal$y_bin <- ifelse(df_hal$r3_b, as.integer((seq_len(nrow(df_hal)) + df_hal$a1 + df_hal$a2) %% 2L == 0L), NA_integer_)
  spec_hal <- margotrs_lmtp_spec(
    data = df_hal, id = "id", cluster = "unit", weight = "w",
    weight_dependencies = "W1", weight_mechanism = "known_baseline_rule",
    exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = c("W1", "W2"), time_varying = list("L2"), censoring = "r2"
  )
  lrn_hal_live <- margotrs_lmtp_learners(
    preset = "hal",
    exposure_preset = "exposure_linear",
    observation_preset = "observation_linear",
    learner_args = list(hal_max_knots_1d = 6L, hal_max_knots_2d = 3L, hal_max_2d_basis = 24L, hal_n_lambda = 6L)
  )
  fit_hal_live <- margotrs_lmtp_paired(
    spec = spec_hal, outcomes = c("y_cont", "y_bin"),
    outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
    policies = list(always_1 = margotrs_lmtp_policy_static(1L)),
    final_masks = c(y_cont = "r3_y", y_bin = "r3_b"), learners = lrn_hal_live,
    folds = 2L, inner_folds = 2L, trim = 0.99, seed = 42L, threads = 1L,
    out_dir = file.path(root, "hal_live"), report_detail = "full", bin = bin
  )
  eff_hal <- margotrs_effects(fit_hal_live, estimand = "difference")
  stopifnot(nrow(eff_hal) == 2L, all(is.finite(eff_hal$estimate)), all(is.finite(eff_hal$std_error)))
  hal_rep <- jsonlite::read_json(file.path(root, "hal_live", "always_1", "report.json"))
  hal_learning <- hal_rep$outcomes$y_cont$learning
  saw_hal_tuning <- any(vapply(hal_learning, function(rec) {
    any(vapply(rec$candidates, function(cnd) length(cnd$tuning) > 0L && is.null(cnd$failure), logical(1L)))
  }, logical(1L)))
  stopifnot(saw_hal_tuning)

  # Discrete-time survival and competing risks end-to-end live workflows
  set.seed(505)
  n_s <- 360L
  df_s <- data.frame(
    id = sprintf("s_%03d", seq_len(n_s)),
    cl = sprintf("c_%02d", ((seq_len(n_s) - 1L) %/% 4L) + 1L),
    w = stats::rnorm(n_s),
    wt = 1.0,
    stringsAsFactors = FALSE
  )
  df_s$wt <- ifelse(df_s$w > 0, 1.4, 0.8)
  df_s$a1 <- stats::rbinom(n_s, 1L, stats::plogis(0.3 * df_s$w))
  df_s$r2 <- stats::rbinom(n_s, 1L, stats::plogis(1.8 - 0.2 * df_s$w))
  df_s$y1 <- ifelse(df_s$r2 == 1L, stats::rbinom(n_s, 1L, stats::plogis(-0.9 + 0.4 * df_s$w - 0.6 * df_s$a1)), NA_integer_)
  df_s$d1 <- ifelse(df_s$r2 == 1L & df_s$y1 == 0L, stats::rbinom(n_s, 1L, stats::plogis(-1.8 + 0.3 * df_s$w)), ifelse(df_s$r2 == 1L, 0L, NA_integer_))
  at_risk2_no_comp <- df_s$r2 == 1L & df_s$y1 == 0L
  df_s$l2 <- ifelse(at_risk2_no_comp, 0.4 * df_s$w + 0.3 * df_s$a1 + stats::rnorm(n_s, 0, 0.5), NA_real_)
  l2_safe <- ifelse(at_risk2_no_comp, df_s$l2, 0.0)
  df_s$a2 <- ifelse(at_risk2_no_comp, stats::rbinom(n_s, 1L, stats::plogis(0.4 * l2_safe)), NA_integer_)
  a2_safe <- ifelse(at_risk2_no_comp, df_s$a2, 0L)
  df_s$r3 <- ifelse(at_risk2_no_comp, stats::rbinom(n_s, 1L, stats::plogis(1.7 - 0.2 * l2_safe)), NA_integer_)
  df_s$y2 <- ifelse(at_risk2_no_comp & df_s$r3 == 1L,
                    stats::rbinom(n_s, 1L, stats::plogis(-0.3 + 0.4 * l2_safe - 0.6 * a2_safe)),
                    ifelse(df_s$r2 == 1L & df_s$y1 == 1L, 1L, NA_integer_))
  # Competing-risk dataset: mask interval 2 after d1 == 1
  df_cr <- df_s
  at_risk2_cr <- df_cr$r2 == 1L & df_cr$y1 == 0L & df_cr$d1 == 0L
  df_cr$y2 <- ifelse(at_risk2_cr & df_cr$r3 == 1L, df_cr$y2,
                     ifelse(df_cr$r2 == 1L & df_cr$y1 == 1L, 1L,
                            ifelse(df_cr$r2 == 1L & df_cr$d1 == 1L, 0L, NA_integer_)))
  df_cr$d2 <- ifelse(at_risk2_cr & df_cr$r3 == 1L & df_cr$y2 == 0L,
                     stats::rbinom(n_s, 1L, stats::plogis(-1.8 + 0.3 * l2_safe)),
                     ifelse(at_risk2_cr & df_cr$r3 == 1L, 0L,
                            ifelse(df_cr$r2 == 1L & df_cr$d1 == 1L, 1L,
                                   ifelse(df_cr$r2 == 1L & df_cr$y1 == 1L, 0L, NA_integer_))))

  # Discrete-time survival input validation (non-integer discrete exposure & factor columns)
  df_bad_exp <- df_s
  df_bad_exp$a1[1L] <- 0.9
  expect_error(
    margotrs_lmtp_survival_spec(
      data = df_bad_exp, id = "id", events = c("y1", "y2"),
      exposures = c("a1", "a2"), exposure_domain = 0:1,
      baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
    ),
    "integer"
  )
  df_bad_fac <- df_s
  df_bad_fac$y1 <- factor(df_bad_fac$y1)
  expect_error(
    margotrs_lmtp_survival_spec(
      data = df_bad_fac, id = "id", events = c("y1", "y2"),
      exposures = c("a1", "a2"), exposure_domain = 0:1,
      baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
    ),
    "numeric"
  )

  spec_surv <- margotrs_lmtp_survival_spec(
    data = df_s, id = "id", cluster = "cl", weight = "wt",
    weight_mechanism = "known_baseline_rule", weight_dependencies = "w",
    events = c("y1", "y2"), exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  surv_dir <- file.path(root, "surv_paired")
  fit_surv <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 0.99, seed = 42L, threads = 1L,
    out_dir = surv_dir, report_detail = "eif", retain_input_json = TRUE,
    fail_on_degraded_exposure_law = FALSE, fail_on_degraded_nuisance_law = FALSE,
    bin = bin
  )
  stopifnot(file.exists(file.path(surv_dir, "input.json")), is.null(fit_surv$report))
  # Overwriting with retain_input_json = FALSE must remove stale input.json
  ver <- margotrs_version(bin = bin)
  stopifnot(
    isTRUE(ver$compatible),
    is.character(ver$engine_version) && nzchar(ver$engine_version),
    identical(ver$package_version, as.character(utils::packageVersion("margotrs")))
  )

  fit_surv <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 0.99, seed = 0L, threads = 1L,
    out_dir = surv_dir, report_detail = "eif", retain_input_json = FALSE, overwrite = TRUE,
    fail_on_degraded_exposure_law = FALSE, fail_on_degraded_nuisance_law = FALSE,
    bin = bin
  )
  stopifnot(
    !file.exists(file.path(surv_dir, "input.json")),
    identical(fit_surv$metadata$contract_version, "1.0.0"),
    identical(fit_surv$metadata$seed, 0L),
    identical(fit_surv$metadata$outer_folds, 3L),
    is.character(fit_surv$metadata$engine_version) && nzchar(fit_surv$metadata$engine_version),
    identical(fit_surv$metadata$package_version, as.character(utils::packageVersion("margotrs")))
  )
  eff_s <- margotrs_effects(fit_surv, estimand = "cumulative_incidence_difference")
  rr_s <- margotrs_contrast(fit_surv, scale = "risk_ratio")
  sr_s <- margotrs_contrast(fit_surv, scale = "survival_ratio")
  eif_s <- margotrs_eif(fit_surv, horizon = 2L, arm = "shifted", bin = bin)
  stopifnot(
    nrow(eff_s) == 2L,
    all(is.finite(eff_s$estimate)),
    all(is.finite(eff_s$std_error)),
    all(eff_s$se_scale == "identity"),
    all(eff_s$conf_level == 0.95),
    all(eff_s$interval_status %in% c("nominal", "approximate_binding_trim")),
    nrow(rr_s) == 2L, all(is.finite(rr_s$std_error)), all(rr_s$se_scale == "log"),
    nrow(sr_s) == 2L, all(is.finite(sr_s$std_error)), all(sr_s$se_scale == "log"),
    !is.null(fit_surv$restricted_time),
    all(is.finite(fit_surv$restricted_time$std_error)),
    all(fit_surv$restricted_time$se_scale == "identity"),
    all(fit_surv$restricted_time$conf_level == 0.95),
    any(grepl("^rmst_", fit_surv$restricted_time$summary)),
    any(grepl("^rmtl_", fit_surv$restricted_time$summary)),
    inherits(eif_s, "margotrs_eif"),
    identical(eif_s$horizon, 2L),
    identical(eif_s$representation, "unit_d"),
    length(eif_s$eif) == length(unique(df_s$cl)),
    length(eif_s$id) == length(unique(df_s$cl)),
    is.finite(eif_s$point),
    is.finite(eif_s$std_error)
  )
  # Verify unified v1.0.0 manifest.json contract on disk across all 4 workflows
  check_manifest_v1 <- function(dir_path, expected_kind) {
    m <- jsonlite::read_json(file.path(dir_path, "manifest.json"), simplifyVector = FALSE)
    stopifnot(
      identical(m$contract_version, "1.0.0"),
      identical(m$kind, expected_kind),
      !is.null(m$metadata$inner_folds),
      is.character(m$metadata$cohort_digest) && nzchar(m$metadata$cohort_digest),
      is.character(m$metadata$fold_digest) && nzchar(m$metadata$fold_digest),
      is.character(m$metadata$cohort_design_digest) && nzchar(m$metadata$cohort_design_digest),
      !is.null(m$metadata$learner_presets)
    )
  }
  check_manifest_v1(file.path(root, "positivity"), "lmtp_positivity")
  check_manifest_v1(file.path(root, "paired"), "lmtp_paired")
  check_manifest_v1(file.path(root, "sa_shift"), "lmtp_policy_mean")
  check_manifest_v1(surv_dir, "lmtp_survival")
  stopifnot(
    "unavailable_reasons" %in% names(fit_surv$estimates),
    "unavailable_reasons" %in% names(fit_surv$restricted_time)
  )
  # Survival accessors fail closed on unexpected ... arguments
  expect_error(margotrs_effects(fit_surv, outcome = "y"), "does not support")
  expect_error(margotrs_contrast(fit_surv, ref = fit_surv), "does not support")
  expect_error(margotrs_contrast(fit_surv, conf_level = 0.99), "does not support")
  expect_error(margotrs_eif(fit_surv, horizon = 2L, estimand = "survival"), "does not support")
  expect_error(margotrs_diagnostics(fit_surv, bogus = TRUE), "does not support")
  # Character dispatch to survival margotrs_contrast() with bin = bin works cleanly
  stopifnot(nrow(margotrs_contrast(surv_dir, scale = "difference", bin = bin)) == 2L)
  expect_error(margotrs_as_lmtp(fit_surv), "margotrs_eif")
  expect_error(margotrs_as_lmtp_contrast(fit_surv), "applies to LMTP fits")
  expect_error(margotrs_stage_predictions(fit_surv), "not supported for discrete-time survival fits")
  expect_error(margotrs_contrast(fit, ref = fit_surv), "cannot contrast")
  if (requireNamespace("ife", quietly = TRUE)) {
    lmtp_s <- margotrs_as_lmtp(eif_s)
    stopifnot(inherits(lmtp_s, "lmtp"))
  }
  expect_error(margotrs_eif(fit_surv, horizon = 2L, arm = "policy"), "shifted, natural")
  fit_surv_re <- margotrs_read(surv_dir, bin = bin)
  stopifnot(inherits(fit_surv_re, "margotrs_lmtp_survival_fit"),
            identical(fit_surv_re$horizons, c(1L, 2L)))
  # Standalone report.json without manifest.json must load cleanly via margotrs_read()
  surv_sa_dir <- file.path(root, "surv_standalone")
  dir.create(surv_sa_dir)
  file.copy(file.path(surv_dir, "report.json"), file.path(surv_sa_dir, "report.json"))
  fit_surv_sa <- margotrs_read(surv_sa_dir, bin = bin)
  stopifnot(inherits(fit_surv_sa, "margotrs_lmtp_survival_fit"),
            identical(fit_surv_sa$horizons, c(1L, 2L)),
            identical(fit_surv_sa$metadata$tau, 2L))

  # Continuous-exposure survival with dynamic policy_fn (checking temporal isolation)
  df_sc <- df_s
  df_sc$a1c <- pmin(pmax(0.2 + 0.4 * stats::plogis(df_sc$w) + stats::rnorm(n_s, 0, 0.12), 0.05), 0.95)
  df_sc$a2c <- ifelse(at_risk2_no_comp, pmin(pmax(0.2 + 0.4 * stats::plogis(l2_safe) + stats::rnorm(n_s, 0, 0.12), 0.05), 0.95), NA_real_)
  spec_sc <- margotrs_lmtp_survival_spec(
    data = df_sc, id = "id", events = c("y1", "y2"),
    exposures = c("a1c", "a2c"), exposure_type = "continuous",
    baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  pol_surv_fn <- margotrs_lmtp_policy_fn(function(d, trt) {
    if (identical(trt, "a1c")) stopifnot(!("l2" %in% names(d)))
    ifelse(d[[trt]] + 0.1 <= 0.95, d[[trt]] + 0.1, d[[trt]])
  })
  fit_sc <- margotrs_lmtp_survival(
    spec = spec_sc, policy = pol_surv_fn, learners = lrn_c,
    folds = 2L, inner_folds = 2L, trim = 0.99, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_cont_fn"), report_detail = "eif",
    bin = bin
  )
  stopifnot(all(is.finite(margotrs_contrast(fit_sc, scale = "difference")$estimate)))

  # Competing risks must withhold RMST, retain cause-specific RMTL, and refuse survival_ratio
  spec_cr <- margotrs_lmtp_survival_spec(
    data = df_cr, id = "id", events = c("y1", "y2"), competing = c("d1", "d2"),
    exposures = "a1", exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  fit_cr <- margotrs_lmtp_survival(
    spec = spec_cr,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_cr"), report_detail = "eif",
    bin = bin
  )
  stopifnot(
    isTRUE(fit_cr$has_competing),
    !any(grepl("^rmst", fit_cr$restricted_time$summary)),
    any(grepl("^rmtl", fit_cr$restricted_time$summary)),
    "event_free_ratio" %in% fit_cr$estimates$estimand,
    nrow(margotrs_contrast(fit_cr, scale = "event_free_ratio")) == 2L
  )
  expect_error(margotrs_contrast(fit_cr, scale = "survival_ratio"), "event_free_ratio")

  # Degraded survival fit must block accessors unless allow_degraded = TRUE
  fit_surv_deg <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = deg_lrn,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_deg"), report_detail = "eif",
    fail_on_degraded_exposure_law = FALSE, fail_on_degraded_nuisance_law = FALSE,
    bin = bin
  )
  expect_error(margotrs_effects(fit_surv_deg), "allow_degraded = TRUE")
  expect_error(margotrs_contrast(fit_surv_deg), "allow_degraded = TRUE")
  expect_error(margotrs_eif(fit_surv_deg, horizon = 2L), "allow_degraded = TRUE")
  stopifnot(nrow(margotrs_effects(fit_surv_deg, allow_degraded = TRUE)) > 0L)

  # Round 2 contract guards: stale-fit overwrite EIF rejection, censoring-only policy refusal,
  # empty later risk set, float horizons refusal, custom-reference standalone label, point_allowed diagnostics.
  ow_surv_dir <- file.path(root, "surv_overwrite")
  fit_surv_a <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_static(1L),
    reference = margotrs_lmtp_policy_static(0L),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = ow_surv_dir, report_detail = "eif", bin = bin
  )
  # Standalone read of custom-reference paired survival must label reference = "reference" (not "natural")
  custom_sa_dir <- file.path(root, "surv_custom_sa")
  dir.create(custom_sa_dir)
  file.copy(file.path(ow_surv_dir, "report.json"), file.path(custom_sa_dir, "report.json"))
  fit_custom_sa <- margotrs_read(custom_sa_dir, bin = bin)
  stopifnot(identical(fit_custom_sa$metadata$reference, "reference"))
  # Overwrite ow_surv_dir with a different policy -> fit_surv_a EIF read must fail closed
  fit_surv_b <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_static(0L),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = ow_surv_dir, report_detail = "eif", overwrite = TRUE, bin = bin
  )
  eif_b <- margotrs_eif(fit_surv_b, horizon = 2L, bin = bin)
  stopifnot(inherits(eif_b, "margotrs_eif"), length(eif_b$eif) == length(unique(df_s$cl)))
  expect_error(margotrs_eif(fit_surv_a, horizon = 2L, bin = bin), "no longer matches")

  # Censoring-only survival must reject non-NULL policy; float horizons must fail closed
  spec_surv_co <- margotrs_lmtp_survival_spec(
    data = df_s, id = "id", events = c("y1", "y2"),
    exposures = NULL, baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  expect_error(
    margotrs_lmtp_survival(
      spec = spec_surv_co, policy = margotrs_lmtp_policy_static(1L),
      learners = fast_lrn, folds = 2L, inner_folds = 2L, seed = 42L,
      out_dir = file.path(root, "surv_co_bad"), bin = bin
    ),
    "does not accept policy"
  )
  expect_error(
    margotrs_lmtp_survival(
      spec = spec_surv, policy = margotrs_lmtp_policy_static(1L), horizons = c(1.5, 2),
      learners = fast_lrn, folds = 2L, inner_folds = 2L, seed = 42L,
      out_dir = file.path(root, "surv_float_h"), bin = bin
    ),
    "integer"
  )
  # Empty at-risk interval 2 (everyone absorbed in interval 1) must be accepted with explicit exposure_domain
  df_all_abs <- df_s[seq_len(20L), ]
  df_all_abs$r2 <- 1L; df_all_abs$y1 <- 1L; df_all_abs$y2 <- 1L
  df_all_abs$a2 <- NA_integer_; df_all_abs$r3 <- NA_integer_; df_all_abs$l2 <- NA_real_
  spec_all_abs <- margotrs_lmtp_survival_spec(
    data = df_all_abs, id = "id", events = c("y1", "y2"),
    exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  stopifnot(inherits(spec_all_abs, "margotrs_lmtp_survival_spec"))

  # Weighted point_allowed survival surfaces interval_unavailable_reasons in diagnostics and EIF error
  spec_wt_unk <- margotrs_lmtp_survival_spec(
    data = df_s, id = "id", weight = "wt", weight_dependencies = "w",
    events = c("y1", "y2"), exposures = c("a1", "a2"), exposure_domain = 0:1,
    baseline = "w", time_varying = list("l2"), censoring = c("r2", "r3")
  )
  fit_wt_pa <- margotrs_lmtp_survival(
    spec = spec_wt_unk, policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0,
    inference = "point_allowed", seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_wt_pa"), report_detail = "eif", bin = bin
  )
  stopifnot(
    identical(margotrs_diagnostics(fit_wt_pa)$interval_status, "unavailable"),
    "causal_interval_unavailable_weight_mechanism" %in% margotrs_diagnostics(fit_wt_pa)$interval_unavailable_reasons,
    is.integer(margotrs_diagnostics(fit_wt_pa)$effective_nesting_depth)
  )
  expect_error(margotrs_eif(fit_wt_pa, horizon = 2L), "causal intervals are unavailable")

  # Round 3 guards: failed overwrite preserves prior retained input.json, manifest/report mismatch fails closed,
  # fractional horizon rejected in accessors, arm = "shift" alias works.
  staged_dir <- file.path(root, "surv_staged_ow")
  fit_staged <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = staged_dir, report_detail = "eif", retain_input_json = TRUE, bin = bin
  )
  orig_in_md5 <- unname(tools::md5sum(file.path(staged_dir, "input.json")))
  expect_error(
    margotrs_lmtp_survival(
      spec = spec_wt_unk, policy = margotrs_lmtp_policy_static(0L),
      learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
      out_dir = staged_dir, report_detail = "eif", retain_input_json = TRUE, overwrite = TRUE, bin = bin
    ),
    "weight_mechanism"
  )
  stopifnot(identical(unname(tools::md5sum(file.path(staged_dir, "input.json"))), orig_in_md5))
  # Out-of-band overwrite of report.json with a different policy must be caught by margotrs_read(dir),
  # while reloading report.json directly bypasses the stale manifest as advised.
  file.copy(file.path(ow_surv_dir, "report.json"), file.path(staged_dir, "report.json"), overwrite = TRUE)
  expect_error(margotrs_read(staged_dir, bin = bin), "disagree")
  fit_direct <- margotrs_read(file.path(staged_dir, "report.json"), bin = bin)
  stopifnot(inherits(fit_direct, "margotrs_lmtp_survival_fit"))
  # Direct report.json read on positivity preserves manifest metadata (no regression)
  pos_direct <- margotrs_read(file.path(root, "positivity", "report.json"), bin = bin)
  stopifnot(identical(pos_direct$metadata$seed, pos$metadata$seed))
  # Fractional horizon rejected in accessors; arm = "shift" alias matches "shifted"
  expect_error(margotrs_effects(fit_surv_b, horizon = 1.9), "integer")
  expect_error(margotrs_contrast(fit_surv_b, horizon = 1.9), "integer")
  expect_error(margotrs_eif(fit_surv_b, horizon = 1.9), "integer")
  stopifnot(identical(
    margotrs_eif(fit_surv_b, horizon = 2L, arm = "shift", bin = bin),
    margotrs_eif(fit_surv_b, horizon = 2L, arm = "shifted", bin = bin)
  ))
  # Survival baseline policy heterogeneity: report_detail = "scores", all 5 estimands,
  # cross-fit single-arm contrasts, competing-risks guards, and subgroups/curve/targeting/policy_value
  expect_error(margotrs_scores(fit_surv_b, estimand = "cumulative_incidence", bin = bin), "absent or empty")
  expect_error(margotrs_subgroups(fit_surv_b, df_s, group = "w", id = "id", cluster = "cl"), "margotrs_scores")

  fit_surv_sc <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_scores_paired"), report_detail = "scores",
    bin = bin
  )
  fit_surv_sc_trim <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 2L, inner_folds = 2L, trim = 0.99, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_scores_trim"), report_detail = "scores",
    bin = bin
  )
  expect_error(margotrs_scores(fit_surv_sc_trim, estimand = "cumulative_incidence", bin = bin), "refusing trimmed scores")
  sc_surv_trim_ok <- margotrs_scores(fit_surv_sc_trim, estimand = "cumulative_incidence", allow_trimmed = TRUE, bin = bin)
  stopifnot(inherits(sc_surv_trim_ok, "margotrs_scores"))

  # Extract all survival estimands (cumulative_incidence, survival, rmtl, rmst) and verify exact duality
  sc_ci2 <- margotrs_scores(fit_surv_sc, estimand = "cumulative_incidence", horizon = 2L, bin = bin)
  sc_sv2 <- margotrs_scores(fit_surv_sc, estimand = "survival", horizon = 2L, bin = bin)
  sc_rmtl <- margotrs_scores(fit_surv_sc, estimand = "rmtl", bin = bin)
  sc_rmst <- margotrs_scores(fit_surv_sc, estimand = "rmst", bin = bin)
  sc_ci2_arm <- margotrs_scores(fit_surv_sc, estimand = "cumulative_incidence", horizon = 2L, arm = "shift", bin = bin)
  wt_aligned <- df_s$wt[match(sc_ci2$id, as.character(df_s$id))]
  stopifnot(
    inherits(sc_ci2, "margotrs_scores"),
    identical(sc_ci2$outcome, "cumulative_incidence_h2"),
    identical(sc_sv2$outcome, "survival_h2"),
    identical(sc_rmtl$outcome, "rmtl"),
    identical(sc_rmst$outcome, "rmst"),
    identical(sc_ci2_arm$estimand, "policy_mean"),
    is.null(sc_ci2_arm$action_scores),
    max(abs(sc_sv2$score + sc_ci2$score)) < 1e-12,
    max(abs(sc_sv2$action_scores - (1.0 - sc_ci2$action_scores))) < 1e-12,
    max(abs(sc_rmst$score + sc_rmtl$score)) < 1e-12,
    abs(stats::weighted.mean(sc_ci2$score, wt_aligned) - sc_ci2$marginal_point) < 1e-10,
    abs(stats::weighted.mean(sc_rmst$score, wt_aligned) - sc_rmst$marginal_point) < 1e-10,
    length(sc_ci2$outer_membership) == nrow(df_s)
  )
  expect_error(margotrs_scores(fit_surv_sc, estimand = "rmst", horizon = 2L, bin = bin), "omit horizon")
  expect_error(margotrs_scores(fit_surv_sc, estimand = "cumulative_incidence", horizon = 1.5, bin = bin), "integer")
  # EIF extraction also works on report_detail = "scores"
  eif_sc <- margotrs_eif(fit_surv_sc, horizon = 2L, bin = bin)
  stopifnot(inherits(eif_sc, "margotrs_eif"), length(eif_sc$eif) == length(unique(df_s$cl)))

  # Downstream heterogeneity workflow on survival scores (subgroups, spline curve, targeting, policy_value)
  df_s_het <- df_s
  df_s_het$grp <- factor(ifelse(df_s_het$w < 0, "low", "high"), levels = c("low", "high"))
  df_s_het$rank_score <- df_s_het$w
  df_s_het$treat_rule <- df_s_het$w > 0
  # Omitting weights must fail closed via cohort_design_digest
  expect_error(margotrs_subgroups(sc_rmst, df_s_het, group = "grp", id = "id", cluster = "cl"), "cohort")
  sg_surv <- margotrs_subgroups(sc_rmst, df_s_het, group = "grp", id = "id", weight = "wt", cluster = "cl")
  cv_surv <- margotrs_curve(
    sc_sv2, df_s_het, modifier = "w", at = seq(-1, 1, length.out = 5L),
    basis = "linear", id = "id", weight = "wt", cluster = "cl"
  )
  tg_surv <- margotrs_targeting(sc_rmst, df_s_het, score = "rank_score", id = "id", weight = "wt", cluster = "cl")
  pv_surv <- margotrs_policy_value(sc_rmst, df_s_het, assign = "treat_rule", id = "id", weight = "wt", cluster = "cl")
  stopifnot(
    inherits(sg_surv, "margotrs_subgroups"),
    nrow(sg_surv$subgroups) == 2L,
    all(is.finite(sg_surv$subgroups$std_error)),
    sg_surv$reconciliation$point_gap < 1e-12,
    sg_surv$reconciliation$se_gap < 1e-12,
    inherits(cv_surv, "margotrs_curve"),
    all(is.finite(cv_surv$grid$estimate)),
    cv_surv$reconciliation$point_gap < 1e-12,
    inherits(tg_surv, "margotrs_targeting"),
    is.finite(tg_surv$qini$estimate),
    tg_surv$reconciliation$point_gap < 1e-12,
    inherits(pv_surv, "margotrs_policy_value"),
    pv_surv$reconciliation$point_gap < 1e-12,
    pv_surv$reconciliation$se_gap < 1e-12
  )

  # Single-arm survival scores and cross-fit survival contrast match paired survival scores
  fit_surv_sa1 <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_static(1L), paired = FALSE,
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_scores_sa1"), report_detail = "scores", bin = bin
  )
  fit_surv_sa0 <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_natural(), paired = FALSE,
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_scores_sa0"), report_detail = "scores", bin = bin
  )
  fit_surv_sa0_h1 <- margotrs_lmtp_survival(
    spec = spec_surv, policy = margotrs_lmtp_policy_natural(), paired = FALSE, horizons = 1L,
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_scores_sa0_h1"), report_detail = "scores", bin = bin
  )
  expect_error(margotrs_scores(fit_surv_sa1, ref = fit_surv_sa0_h1, estimand = "rmtl", bin = bin), "horizons")
  sc_surv_xfit <- margotrs_scores(fit_surv_sa1, ref = fit_surv_sa0, estimand = "rmtl", bin = bin)
  sg_surv_xfit <- margotrs_subgroups(sc_surv_xfit, df_s_het, group = "grp", id = "id", weight = "wt", cluster = "cl")
  stopifnot(
    inherits(sc_surv_xfit, "margotrs_scores"),
    identical(sc_surv_xfit$estimand, "difference"),
    identical(sc_surv_xfit$marginal_source, "reconstructed_from_arms"),
    max(abs(sc_surv_xfit$score - sc_rmtl$score)) < 1e-10,
    sg_surv_xfit$reconciliation$policy_point_gap < 1e-12,
    sg_surv_xfit$reconciliation$reference_point_gap < 1e-12
  )

  # Competing-risks survival scores: event_free and rmtl work; survival and rmst fail closed
  fit_cr_sc <- margotrs_lmtp_survival(
    spec = spec_cr, policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "surv_cr_scores"), report_detail = "scores", bin = bin
  )
  sc_cr_ef <- margotrs_scores(fit_cr_sc, estimand = "event_free", horizon = 2L, bin = bin)
  sc_cr_rmtl <- margotrs_scores(fit_cr_sc, estimand = "rmtl", bin = bin)
  stopifnot(
    identical(sc_cr_ef$outcome, "event_free_h2"),
    identical(sc_cr_rmtl$outcome, "rmtl"),
    abs(mean(sc_cr_ef$score) - sc_cr_ef$marginal_point) < 1e-10
  )
  expect_error(margotrs_scores(fit_cr_sc, estimand = "survival", bin = bin), "event_free")
  expect_error(margotrs_scores(fit_cr_sc, estimand = "rmst", bin = bin), "rmtl")

  # Baseline policy heterogeneity: streaming scores, subgroups, curve projections, and guards
  set.seed(20261208L)
  n_cl <- 70L
  cl_vec <- rep(seq_len(n_cl), each = 2L)
  n_h <- length(cl_vec)
  age <- stats::runif(n_h, -1, 1)
  w_h <- 1 + 0.5 * age
  a1_h <- sample(0:2, n_h, replace = TRUE)
  mid_h <- 0.5 * a1_h + stats::rnorm(n_h)
  a2_h <- sample(0:2, n_h, replace = TRUE)
  u_int <- stats::rnorm(n_cl)[cl_vec]
  u_slp <- stats::rnorm(n_cl, sd = 0.4)[cl_vec]
  y_var <- 0.4 * age + 0.6 * a1_h + 0.4 * mid_h + u_int + (0.4 + u_slp + 0.9 * age + 1.1 * pmax(age, 0)) * a2_h + stats::rnorm(n_h, sd = 0.3)
  y_con <- 0.4 * age + 0.6 * a1_h + 0.4 * mid_h + u_int + 0.5 * a2_h + stats::rnorm(n_h, sd = 0.3)
  r2_h <- stats::rbinom(n_h, 1L, 0.92)
  obs_h <- r2_h * stats::rbinom(n_h, 1L, 0.92)
  mid_h[r2_h == 0L] <- NA_real_
  a2_h[r2_h == 0L] <- NA_integer_
  y_var[obs_h == 0L] <- NA_real_
  y_con[obs_h == 0L] <- NA_real_
  # Include numeric ID >= 100000 to verify exact %.17g formatting (not scientific "1e+05")
  df_het <- data.frame(
    id = 100000L + seq_len(n_h),
    cluster = cl_vec,
    age = age,
    grp = factor(ifelse(age < 0, "lower", "higher"), levels = c("lower", "higher")),
    weight = w_h,
    a1 = a1_h, r2 = r2_h, mid = mid_h, a2 = a2_h,
    obs = obs_h, y_var = y_var, y_con = y_con,
    stringsAsFactors = FALSE
  )
  spec_het <- margotrs_lmtp_spec(
    data = df_het[c("id", "cluster", "age", "weight", "a1", "r2", "mid", "a2")],
    id = "id", cluster = "cluster", weight = "weight",
    weight_dependencies = "age", weight_mechanism = "known_baseline_rule",
    exposures = c("a1", "a2"), exposure_domain = 0:2,
    baseline = "age", time_varying = list("mid"), censoring = "r2"
  )
  lrn_het <- margotrs_lmtp_learners(
    preset = "linear",
    exposure = list(list(algorithm = "mean")),
    observation = list(list(algorithm = "mean"))
  )
  fit_het_full <- margotrs_lmtp_paired(
    spec = spec_het, outcomes = c("y_var", "y_con"),
    outcome_kinds = c(y_var = "continuous", y_con = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L), always2 = margotrs_lmtp_policy_static(2L)),
    outcome_data = df_het[c("id", "y_var", "y_con", "obs")],
    final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_full"), report_detail = "full", bin = bin
  )
  fit_het_eif <- margotrs_lmtp_paired(
    spec = spec_het, outcomes = "y_var",
    outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")],
    final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_eif"), report_detail = "eif", bin = bin
  )
  fit_het_trim <- margotrs_lmtp_paired(
    spec = spec_het, outcomes = "y_var",
    outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")],
    final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 0.95, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_trim"), report_detail = "full", bin = bin
  )
  fit_het_single <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var",
    outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")],
    final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_single"), report_detail = "full", bin = bin
  )

  # 1. Streaming score extraction, action_scores contract, and refusal guards
  expect_error(margotrs_scores(fit_het_eif, outcome = "y_var", bin = bin), "absent or empty")
  expect_error(margotrs_scores(fit_het_trim, outcome = "y_var", bin = bin), "refusing trimmed scores")
  sc_trim <- margotrs_scores(fit_het_trim, outcome = "y_var", allow_trimmed = TRUE, bin = bin)
  stopifnot(sc_trim$trim == 0.95)
  sc_up <- margotrs_scores(fit_het_full, outcome = "y_var", policy = "up", bin = bin)
  stopifnot(
    inherits(sc_up, "margotrs_scores"),
    length(sc_up$id) == n_h,
    "100001" %in% sc_up$id,
    identical(colnames(sc_up$action_scores), c("control", "treated")),
    identical(unname(sc_up$action_labels), c("natural", "up")),
    max(abs(sc_up$score - (sc_up$action_scores[, "treated"] - sc_up$action_scores[, "control"]))) < 1e-12,
    length(sc_up$outer_membership) == n_h
  )
  # Policy-vs-policy contrast scores within the same fit
  sc_pvp <- margotrs_scores(fit_het_full, outcome = "y_var", policy = "always2", reference = "up", bin = bin)
  stopifnot(
    identical(sc_pvp$marginal_source, "reconstructed_from_arms"),
    identical(unname(sc_pvp$action_labels), c("up", "always2"))
  )
  # Single-arm score extraction
  sc_sa <- margotrs_scores(fit_het_single, outcome = "y_var", policy = "up", bin = bin)
  stopifnot(identical(sc_sa$estimand, "policy_mean"), is.null(sc_sa$action_scores))

  # 2. Subgroups: row-order invariance, exact reconciliation, prototype equivalence, and guards
  df_rev <- df_het[rev(seq_len(nrow(df_het))), ]
  sg <- margotrs_subgroups(
    sc_up, data = df_rev, group = "grp", id = "id", weight = "weight", cluster = "cluster"
  )
  stopifnot(
    inherits(sg, "margotrs_subgroups"),
    identical(sg$groups$group, c("lower", "higher")),
    identical(sg$contrasts$contrast, "higher - lower"),
    abs(sg$reconciliation$decomposition_residual) < 1e-12,
    sg$reconciliation$point_gap < 1e-12,
    sg$reconciliation$se_gap < 1e-12,
    is.finite(sg$contrasts$covariance[[1L]]),
    all(is.finite(sg$groups$effective_n)),
    abs(sum(sg$groups$target_share) - 1) < 1e-12
  )
  # Compare directly against direct normal-equation cluster-sandwich projection
  ref_project <- function(B, y, w, cl) {
    bread <- solve(crossprod(B, w * B))
    coef <- drop(bread %*% crossprod(B, w * y))
    tot <- rowsum(B * (w * (y - drop(B %*% coef))), cl)
    g <- nrow(tot)
    list(coef = coef, vcov = bread %*% crossprod(tot) %*% bread * g / (g - 1))
  }
  ord_ref <- match(sc_up$id, sprintf("%.17g", df_het$id))
  df_ord <- df_het[ord_ref, ]
  ref_sg <- ref_project(cbind(df_ord$grp == "lower", df_ord$grp == "higher") * 1, sc_up$score, df_ord$weight, df_ord$cluster)
  stopifnot(
    identical(sg$reconciliation$input_verified, "design_digest"),
    all(sg$groups$interval_status == "nominal_fitted_score"),
    max(abs(sg$groups$estimate - ref_sg$coef)) < 1e-12,
    max(abs(unname(sg$vcov) - unname(ref_sg$vcov))) < 1e-12,
    abs(sg$contrasts$std_error[[1L]] - sqrt(drop(c(-1, 1) %*% ref_sg$vcov %*% c(-1, 1)))) < 1e-12
  )
  # Design digest rejects participant-level weight swap and within-fold cluster swap
  df_swap_w <- df_het
  df_swap_w$weight[c(1L, 2L)] <- df_swap_w$weight[c(2L, 1L)]
  expect_error(margotrs_subgroups(sc_up, data = df_swap_w, group = "grp", id = "id", weight = "weight", cluster = "cluster"),
               "weights or cluster membership")
  df_swap_cl <- df_het
  # Swap two participants within the same outer fold across two clusters
  f0_ids <- sc_up$id[sc_up$outer_membership == sc_up$outer_membership[[1L]]]
  f0_rows <- match(f0_ids, sprintf("%.17g", df_swap_cl$id))
  c_a <- df_swap_cl$cluster[f0_rows[[1L]]]
  other_row <- f0_rows[which(df_swap_cl$cluster[f0_rows] != c_a)[[1L]]]
  df_swap_cl$cluster[c(f0_rows[[1L]], other_row)] <- df_swap_cl$cluster[c(other_row, f0_rows[[1L]])]
  expect_error(margotrs_subgroups(sc_up, data = df_swap_cl, group = "grp", id = "id", weight = "weight", cluster = "cluster"),
               "weights or cluster membership")
  # Wrong weights / missing cluster / unused ... arguments fail loudly
  expect_error(margotrs_subgroups(sc_up, data = df_rev, group = "grp", id = "id", cluster = "cluster"), "weights or cluster")
  expect_error(margotrs_subgroups(sc_up, data = df_rev, group = "grp", id = "id", weight = "weight"), "cluster column is required")
  expect_error(margotrs_subgroups(sc_up, data = df_rev, group = "grp", id = "id", weight = "weight", cluster = "cluster", bogus = 1),
               "unexpected unused argument")
  # arm = "natural" forwarded cleanly through margotrs_subgroups and margotrs_curve
  sg_nat <- margotrs_subgroups(fit_het_full, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster",
                               outcome = "y_var", policy = "up", arm = "natural", bin = bin)
  stopifnot(all(sg_nat$groups$estimand == "policy_mean"), identical(sg_nat$metadata$policy, "natural"))
  # Custom subgroup contrast list, matrix, and "none"
  sg_list <- margotrs_subgroups(sc_up, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster",
                                contrasts = list(hi_lo = c("higher", "lower")))
  stopifnot(identical(sg_list$contrasts$contrast, "hi_lo"), abs(sg_list$contrasts$estimate - sg$contrasts$estimate) < 1e-12)
  cm <- matrix(c(-1, 1), nrow = 1L, dimnames = list("m_hi_lo", c("lower", "higher")))
  sg_mat <- margotrs_subgroups(sc_up, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster", contrasts = cm)
  stopifnot(identical(sg_mat$contrasts$contrast, "m_hi_lo"), abs(sg_mat$contrasts$estimate - sg$contrasts$estimate) < 1e-12)
  sg_none <- margotrs_subgroups(sc_up, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster", contrasts = "none")
  stopifnot(nrow(sg_none$contrasts) == 0L)
  # Sparse group (only 1 cluster) marks that group & its contrasts unavailable while keeping others valid
  df_sparse <- df_het
  df_sparse$grp3 <- as.character(df_sparse$grp)
  df_sparse$grp3[df_sparse$cluster == 1L] <- "singleton"
  sg_sparse <- margotrs_subgroups(sc_up, data = df_sparse, group = "grp3", id = "id", weight = "weight", cluster = "cluster")
  row_sing <- sg_sparse$groups[sg_sparse$groups$group == "singleton", ]
  row_hi <- sg_sparse$groups[sg_sparse$groups$group == "higher", ]
  stopifnot(
    is.finite(row_sing$estimate),
    is.na(row_sing$std_error),
    identical(row_sing$interval_status, "unavailable"),
    grepl("too_few_units", row_sing$unavailable_reasons, fixed = TRUE),
    is.finite(row_hi$std_error)
  )
  # Missing group labels refused by default, retained as "(missing)" stratum on opt-in
  df_na <- df_het
  df_na$grp[1:4] <- NA
  expect_error(margotrs_subgroups(sc_up, data = df_na, group = "grp", id = "id", weight = "weight", cluster = "cluster"), "missing value")
  sg_na <- margotrs_subgroups(sc_up, data = df_na, group = "grp", id = "id", weight = "weight", cluster = "cluster", na_action = "stratum")
  stopifnot(
    "(missing)" %in% sg_na$groups$group,
    abs(sg_na$reconciliation$decomposition_residual) < 1e-12,
    sg_na$reconciliation$missing_group_n == 4L
  )
  # Trimmed scores never report nominal
  sg_trim <- margotrs_subgroups(sc_trim, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster", allow_trimmed = TRUE)
  stopifnot(all(!grepl("^nominal", sg_trim$groups$interval_status)), all(!grepl("^nominal", sg_trim$contrasts$interval_status)))
  # Single-arm subgroup policy means (p_value NA on means, finite on contrast)
  sg_sa <- margotrs_subgroups(sc_sa, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster")
  stopifnot(
    all(sg_sa$groups$estimand == "policy_mean"),
    all(is.na(sg_sa$groups$p_value)),
    is.finite(sg_sa$contrasts$p_value[[1L]]),
    abs(sg_sa$reconciliation$decomposition_residual) < 1e-12
  )
  # Policy-vs-policy subgroups reconcile both arms cleanly
  sg_pvp <- margotrs_subgroups(sc_pvp, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster")
  stopifnot(abs(sg_pvp$reconciliation$decomposition_residual) < 1e-12, sg_pvp$reconciliation$point_gap < 1e-10)
  # Cross-fit ref = contrast (valid + incompatible fold/seed rejection + point_only no-warning check)
  fit_het_single2 <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(always2 = margotrs_lmtp_policy_static(2L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_single2"), report_detail = "full", bin = bin
  )
  sc_xfit <- margotrs_scores(fit_het_single2, ref = fit_het_single, outcome = "y_var",
                             policy = "always2", reference = "up", bin = bin)
  sg_xfit <- margotrs_subgroups(sc_xfit, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster")
  stopifnot(abs(sg_xfit$reconciliation$decomposition_residual) < 1e-12, sg_xfit$reconciliation$point_gap < 1e-10)
  fit_het_badseed <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(always2 = margotrs_lmtp_policy_static(2L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 99L, threads = 1L,
    out_dir = file.path(root, "het_badseed"), report_detail = "full", bin = bin
  )
  expect_error(
    margotrs_scores(fit_het_badseed, ref = fit_het_single, outcome = "y_var", policy = "always2", reference = "up", bin = bin),
    "different cohorts, folds"
  )
  # point_only unavailable intervals must suppress SEs cleanly without max() warnings
  fit_het_pt1 <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, inference = "point_only", seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_pt1"), report_detail = "full", bin = bin
  )
  fit_het_pt2 <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(always2 = margotrs_lmtp_policy_static(2L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, inference = "point_only", seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_pt2"), report_detail = "full", bin = bin
  )
  sc_pt <- margotrs_scores(fit_het_pt2, ref = fit_het_pt1, outcome = "y_var", policy = "always2", reference = "up", bin = bin)
  sg_pt <- withCallingHandlers(
    margotrs_subgroups(sc_pt, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster"),
    warning = function(w) stop("unexpected warning on point_only contrast: ", conditionMessage(w))
  )
  stopifnot(all(sg_pt$groups$interval_status == "unavailable"), all(is.na(sg_pt$groups$std_error)))
  # Participant-level (unclustered) sampling + rejecting grouping cluster column
  spec_uncl <- margotrs_lmtp_spec(
    data = df_het[c("id", "age", "weight", "a1", "r2", "mid", "a2")],
    id = "id", weight = "weight",
    weight_dependencies = "age", weight_mechanism = "known_baseline_rule",
    exposures = c("a1", "a2"), exposure_domain = 0:2,
    baseline = "age", time_varying = list("mid"), censoring = "r2"
  )
  fit_uncl <- margotrs_lmtp_paired(
    spec = spec_uncl, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_uncl"), report_detail = "full", bin = bin
  )
  sg_uncl <- margotrs_subgroups(fit_uncl$paths$out_dir, data = df_het, group = "grp", id = "id",
                                weight = "weight", outcome = "y_var", policy = "up", bin = bin)
  stopifnot(identical(sg_uncl$reconciliation$sampling_unit, "participant"), sg_uncl$reconciliation$point_gap < 1e-12)
  expect_error(
    margotrs_subgroups(fit_uncl, data = df_het, group = "grp", id = "id", weight = "weight",
                       cluster = "cluster", outcome = "y_var", policy = "up", bin = bin),
    "participant-level sampling"
  )

  # 3. Curve projections: linear default, hinge equivalence, ns boundary check, extrapolation,
  #    1-cluster curve support, custom basis invariance, rank/span guards, and print methods
  grid_at <- c(-0.75, 0, 0.75)
  cv_lin <- margotrs_curve(sc_up, data = df_rev, modifier = "age", at = grid_at,
                           id = "id", weight = "weight", cluster = "cluster")
  stopifnot(identical(cv_lin$metadata$basis, "linear"), all(cv_lin$grid$interval_status == "nominal_fitted_score"))
  cv_hinge <- margotrs_curve(
    sc_up, data = df_rev, modifier = "age", at = grid_at, basis = "hinge", knots = 0,
    contrasts = list(high_vs_low = c(0.75, -0.75)),
    id = "id", weight = "weight", cluster = "cluster"
  )
  B_ref <- cbind(1, df_ord$age, pmax(df_ord$age, 0))
  ref_cv <- ref_project(B_ref, sc_up$score, df_ord$weight, df_ord$cluster)
  B_at_ref <- cbind(1, grid_at, pmax(grid_at, 0))
  ref_wald <- drop(crossprod(ref_cv$coef[2:3], solve(ref_cv$vcov[2:3, 2:3], ref_cv$coef[2:3])))
  stopifnot(
    inherits(cv_hinge, "margotrs_curve"),
    max(abs(cv_hinge$grid$estimate - drop(B_at_ref %*% ref_cv$coef))) < 1e-12,
    max(abs(cv_hinge$grid$std_error - sqrt(diag(B_at_ref %*% ref_cv$vcov %*% t(B_at_ref))))) < 1e-12,
    abs(cv_hinge$constancy_test$statistic - ref_wald) < 1e-10,
    cv_hinge$constancy_test$df == 2L,
    nrow(cv_hinge$contrasts) == 1L,
    abs(cv_hinge$contrasts$estimate[[1L]] - (cv_hinge$grid$estimate[[3L]] - cv_hinge$grid$estimate[[1L]])) < 1e-12
  )
  # Extrapolation outside observed range is flagged
  cv_ext <- margotrs_curve(sc_up, data = df_het, modifier = "age", at = c(0, 2.5), basis = "linear",
                           contrasts = list(out = c(2.5, 0)), id = "id", weight = "weight", cluster = "cluster")
  stopifnot(isFALSE(cv_ext$grid$extrapolated[[1L]]), isTRUE(cv_ext$grid$extrapolated[[2L]]),
            identical(cv_ext$grid$interval_status[[2L]], "approximate_extrapolation"),
            isTRUE(cv_ext$contrasts$extrapolated[[1L]]),
            identical(cv_ext$contrasts$interval_status[[1L]], "approximate_extrapolation"))
  # Curve point supported by 1 cluster is marked unavailable (matching subgroup sparse-cluster guard)
  df_c1 <- df_het
  df_c1$ind <- ifelse(df_c1$cluster == 1L, 1.0, 0.0)
  cv_1cl <- margotrs_curve(sc_up, data = df_c1, modifier = "ind", at = c(0, 1),
                           basis = function(v) cbind(other = as.numeric(v == 0), one = as.numeric(v == 1)),
                           id = "id", weight = "weight", cluster = "cluster")
  stopifnot(
    cv_1cl$grid$contributing_clusters[[2L]] == 1L,
    identical(cv_1cl$grid$interval_status[[2L]], "unavailable"),
    is.na(cv_1cl$grid$std_error[[2L]]),
    is.finite(cv_1cl$grid$std_error[[1L]])
  )
  # Natural spline requires explicit boundary_knots
  expect_error(
    margotrs_curve(sc_up, data = df_het, modifier = "age", at = grid_at, basis = "ns", knots = 0,
                   id = "id", weight = "weight", cluster = "cluster"),
    "boundary_knots"
  )
  cv_ns <- margotrs_curve(
    sc_up, data = df_het, modifier = "age", at = grid_at, basis = "ns", knots = 0,
    boundary_knots = c(-1, 1), id = "id", weight = "weight", cluster = "cluster"
  )
  stopifnot(all(is.finite(cv_ns$grid$estimate)), all(is.finite(cv_ns$grid$std_error)), is.finite(cv_ns$constancy_test$p_value))
  # Reparametrisation invariance of constancy Wald test (implicit-intercept custom basis)
  custom_implicit <- function(v) cbind(a = 1 - pmax(v, 0), b = pmax(v, 0), c = v)
  cv_imp <- margotrs_curve(
    sc_up, data = df_het, modifier = "age", at = grid_at, basis = custom_implicit,
    id = "id", weight = "weight", cluster = "cluster"
  )
  stopifnot(
    max(abs(cv_imp$grid$estimate - cv_hinge$grid$estimate)) < 1e-11,
    abs(cv_imp$constancy_test$statistic - cv_hinge$constancy_test$statistic) < 1e-9
  )
  # Custom basis without constant in span marks constancy_test unavailable; rank-deficient basis errors
  cv_nospan <- margotrs_curve(sc_up, data = df_het, modifier = "age", at = grid_at,
                              basis = function(v) cbind(lin = v, sq = v * v),
                              id = "id", weight = "weight", cluster = "cluster")
  stopifnot(identical(cv_nospan$constancy_test$status, "unavailable"),
            identical(cv_nospan$constancy_test$unavailable_reasons, "constant_not_in_basis_span"))
  expect_error(
    margotrs_curve(sc_up, data = df_het, modifier = "age", at = grid_at,
                   basis = function(v) cbind(a = 1, b = v, c = 2 * v),
                   id = "id", weight = "weight", cluster = "cluster"),
    "rank-deficient"
  )
  # Print methods and character-path dispatch run cleanly
  stopifnot(
    length(utils::capture.output(print(sc_up))) >= 3L,
    length(utils::capture.output(print(sg))) >= 3L,
    length(utils::capture.output(print(cv_hinge))) >= 3L
  )
  cv_path <- margotrs_curve(fit_het_full$paths$out_dir, data = df_het, modifier = "age", at = grid_at,
                            outcome = "y_var", policy = "up", id = "id", weight = "weight", cluster = "cluster", bin = bin)
  stopifnot(max(abs(cv_path$grid$estimate - cv_lin$grid$estimate)) < 1e-12)

  # 4. report_detail = "scores": exact parity with "full" on scores, subgroups, curves, and EIF
  fit_het_scores <- margotrs_lmtp_paired(
    spec = spec_het, outcomes = c("y_var", "y_con"),
    outcome_kinds = c(y_var = "continuous", y_con = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "y_con", "obs")],
    final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_scores"), report_detail = "scores", bin = bin
  )
  sc_from_scores <- margotrs_scores(fit_het_scores, outcome = "y_var", policy = "up", bin = bin)
  sg_from_scores <- margotrs_subgroups(sc_from_scores, data = df_het, group = "grp", id = "id", weight = "weight", cluster = "cluster")
  cv_from_scores <- margotrs_curve(sc_from_scores, data = df_het, modifier = "age", at = grid_at,
                                   basis = "hinge", knots = 0, id = "id", weight = "weight", cluster = "cluster")
  eif_from_scores <- margotrs_eif(fit_het_scores, outcome = "y_var", policy = "up", arm = "shift", bin = bin)
  stopifnot(
    identical(sc_from_scores$id, sc_up$id),
    identical(sc_from_scores$outer_membership, sc_up$outer_membership),
    max(abs(sc_from_scores$score - sc_up$score)) < 1e-15,
    max(abs(sg_from_scores$groups$estimate - sg$groups$estimate)) < 1e-15,
    max(abs(sg_from_scores$groups$std_error - sg$groups$std_error)) < 1e-15,
    max(abs(cv_from_scores$grid$estimate - cv_hinge$grid$estimate)) < 1e-15,
    max(abs(cv_from_scores$grid$std_error - cv_hinge$grid$std_error)) < 1e-15,
    length(eif_from_scores$eif) == n_cl,
    file.info(fit_het_scores$paths$policies$up$report)$size < file.info(fit_het_full$paths$policies$up$report)$size
  )
  fit_het_single_scores <- margotrs_lmtp_policy_mean(
    spec = spec_het, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_het[c("id", "y_var", "obs")], final_masks = "obs", learners = lrn_het,
    folds = 2L, inner_folds = 2L, trim = 1.0, seed = 42L, threads = 1L,
    out_dir = file.path(root, "het_single_scores"), report_detail = "scores", bin = bin
  )
  sc_sa_scores <- margotrs_scores(fit_het_single_scores, outcome = "y_var", policy = "up", bin = bin)
  stopifnot(max(abs(sc_sa_scores$score - sc_sa$score)) < 1e-15, identical(sc_sa_scores$outer_membership, sc_sa$outer_membership))
  # Multi-block curve support (>16 columns) matches block_size = 1 exactly
  cv_20 <- margotrs_curve(sc_from_scores, data = df_het, modifier = "age", at = seq(-1, 1, length.out = 20L),
                          basis = "ns", knots = 0, boundary_knots = c(-1, 1),
                          id = "id", weight = "weight", cluster = "cluster")
  stopifnot(nrow(cv_20$grid) == 20L, all(cv_20$grid$contributing_clusters == n_cl), all(is.finite(cv_20$grid$std_error)))

  # Stage 2 live end-to-end: cluster-disjoint split -> two independent fits -> policy_value & targeting
  sp_cl <- margotrs_split_clusters(df_het, id = "id", cluster = "cluster", prop = 0.5, seed = 42L)
  stopifnot(
    length(intersect(sp_cl$development_ids, sp_cl$evaluation_ids)) == 0L,
    length(intersect(sp_cl$development_clusters, sp_cl$evaluation_clusters)) == 0L
  )
  df_dev <- df_het[sp_cl$development_rows, , drop = FALSE]
  df_ev <- df_het[sp_cl$evaluation_rows, , drop = FALSE]
  spec_dev <- margotrs_lmtp_spec(
    data = df_dev[c("id", "cluster", "age", "weight", "a1", "r2", "mid", "a2")],
    id = "id", cluster = "cluster", weight = "weight",
    weight_dependencies = "age", weight_mechanism = "known_baseline_rule",
    exposures = c("a1", "a2"), exposure_domain = 0:2,
    baseline = "age", time_varying = list("mid"), censoring = "r2"
  )
  spec_ev <- margotrs_lmtp_spec(
    data = df_ev[c("id", "cluster", "age", "weight", "a1", "r2", "mid", "a2")],
    id = "id", cluster = "cluster", weight = "weight",
    weight_dependencies = "age", weight_mechanism = "known_baseline_rule",
    exposures = c("a1", "a2"), exposure_domain = 0:2,
    baseline = "age", time_varying = list("mid"), censoring = "r2"
  )
  fit_dev <- margotrs_lmtp_paired(
    spec = spec_dev, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_dev[c("id", "y_var", "obs")], final_masks = "obs",
    learners = lrn_het, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 301L,
    threads = 1L, out_dir = file.path(root, "het_stage2_dev"),
    report_detail = "scores", bin = bin
  )
  fit_ev <- margotrs_lmtp_paired(
    spec = spec_ev, outcomes = "y_var", outcome_kinds = c(y_var = "continuous"),
    policies = list(up = margotrs_lmtp_policy_shift(1L)),
    outcome_data = df_ev[c("id", "y_var", "obs")], final_masks = "obs",
    learners = lrn_het, folds = 2L, inner_folds = 2L, trim = 1.0, seed = 302L,
    threads = 1L, out_dir = file.path(root, "het_stage2_eval"),
    report_detail = "scores", bin = bin
  )
  sc_dev <- margotrs_scores(fit_dev, outcome = "y_var", policy = "up", bin = bin)
  sc_ev <- margotrs_scores(fit_ev, outcome = "y_var", policy = "up", bin = bin)

  # Learn a simple linear CATE predictor and ATE-threshold rule strictly on development scores
  cv_dev <- margotrs_curve(sc_dev, data = df_dev, modifier = "age", at = c(-0.5, 0.5),
                           basis = "linear", id = "id", weight = "weight", cluster = "cluster")
  b0_dev <- cv_dev$coefficients$estimate[[1L]]
  b1_dev <- cv_dev$coefficients$estimate[[2L]]
  df_dev$cate_hat <- b0_dev + b1_dev * df_dev$age
  df_ev$cate_hat <- b0_dev + b1_dev * df_ev$age
  thr_dev <- sc_dev$marginal_point
  df_ev$rule_assign <- as.integer(df_ev$cate_hat >= thr_dev)

  pv_ev <- margotrs_policy_value(
    sc_ev, data = df_ev, assign = "rule_assign", threshold = thr_dev,
    id = "id", weight = "weight", cluster = "cluster",
    dev_scores = sc_dev, dev_data = df_dev
  )
  stopifnot(
    inherits(pv_ev, "margotrs_policy_value"),
    identical(pv_ev$metadata$disjointness, "verified_ids_clusters"),
    pv_ev$reconciliation$point_gap < 1e-12,
    pv_ev$reconciliation$se_gap < 1e-12,
    pv_ev$reconciliation$policy_point_gap < 1e-12,
    pv_ev$reconciliation$reference_point_gap < 1e-12,
    abs(pv_ev$reconciliation$delta_ctrl_minus_delta_trt_gap) < 1e-12
  )

  tg_ev <- margotrs_targeting(
    sc_ev, data = df_ev, score = "cate_hat", q = c(0.25, 0.5, 0.75, 1.0),
    score_scale = "outcome", cutpoints = "development",
    id = "id", weight = "weight", cluster = "cluster",
    dev_scores = sc_dev, dev_data = df_dev
  )
  stopifnot(
    inherits(tg_ev, "margotrs_targeting"),
    identical(tg_ev$metadata$disjointness, "verified_ids_clusters"),
    identical(tg_ev$metadata$cutpoint_source, "development_quantile"),
    identical(tg_ev$metadata$reference_source, "development_ate"),
    tg_ev$reconciliation$point_gap < 1e-12,
    tg_ev$reconciliation$se_gap < 1e-12,
    is.finite(tg_ev$qini$estimate), is.finite(tg_ev$qini$std_error),
    is.finite(tg_ev$calibration$slope), is.finite(tg_ev$mspe_reduction$estimate),
    identical(tg_ev$toc$interval_status[[4L]], "unavailable"),
    identical(tg_ev$toc$unavailable_reasons[[4L]], "full_cohort_tier")
  )
  # Row-permutation invariance on live evaluation data
  perm_ev <- rev(seq_len(nrow(df_ev)))
  pv_perm <- margotrs_policy_value(
    sc_ev, data = df_ev[perm_ev, , drop = FALSE], assign = "rule_assign", threshold = thr_dev,
    id = "id", weight = "weight", cluster = "cluster",
    dev_scores = sc_dev, dev_data = df_dev[rev(seq_len(nrow(df_dev))), , drop = FALSE]
  )
  tg_perm <- margotrs_targeting(
    sc_ev, data = df_ev[perm_ev, , drop = FALSE], score = "cate_hat", q = c(0.25, 0.5, 0.75, 1.0),
    score_scale = "outcome", cutpoints = "development",
    id = "id", weight = "weight", cluster = "cluster",
    dev_scores = sc_dev, dev_data = df_dev[rev(seq_len(nrow(df_dev))), , drop = FALSE]
  )
  stopifnot(
    max(abs(pv_ev$values$net_value - pv_perm$values$net_value)) < 1e-15,
    max(abs(pv_ev$comparisons$std_error - pv_perm$comparisons$std_error), na.rm = TRUE) < 1e-15,
    abs(tg_ev$qini$estimate - tg_perm$qini$estimate) < 1e-15,
    abs(tg_ev$qini$std_error - tg_perm$qini$std_error) < 1e-15,
    abs(tg_ev$mspe_reduction$estimate - tg_perm$mspe_reduction$estimate) < 1e-15
  )
}

test_heterogeneity_helpers <- function() {
  # 1. Locale-independent radix ordering in cohort design digest and named-vector extraction
  ids <- c("a1", "B2", "id_2", "id-10", "Z9", "m0")
  wts <- c(1.5, 0.8, 2.0, 1.0, 1.25, 0.75)
  cls <- c("c1", "c2", "c1", "c3", "c2", "c3")
  d0 <- margotrs:::.margotrs_cohort_design_digest(ids, wts, cls)
  ord_radix <- order(ids, method = "radix")
  ord_rev <- rev(seq_along(ids))
  ord_shuf <- c(4L, 1L, 6L, 2L, 5L, 3L)
  stopifnot(
    identical(margotrs:::.margotrs_cohort_design_digest(ids[ord_radix], wts[ord_radix], cls[ord_radix]), d0),
    identical(margotrs:::.margotrs_cohort_design_digest(ids[ord_rev], wts[ord_rev], cls[ord_rev]), d0),
    identical(margotrs:::.margotrs_cohort_design_digest(ids[ord_shuf], wts[ord_shuf], cls[ord_shuf]), d0)
  )
  # independent participants use the original weights in report order
  design <- data.frame(id = ids, w = wts, a = rep(0:1, 3L), b = seq_along(ids))
  spec <- margotrs_lmtp_spec(design, id = "id", exposures = "a", exposure_domain = 0:1,
                             baseline = "b", weight = "w", weight_dependencies = "b",
                             weight_mechanism = "known_baseline_rule")
  key <- margotrs:::.margotrs_cohort_design_digest(ids, wts)
  mass <- margotrs:::.margotrs_baseline_mass
  stopifnot(identical(mass(spec, key, ids[ord_rev], "participant", "unit_d"), rev(wts) / sum(wts)))
  expect_error(mass(spec, key, ids[-1L], "participant", "unit_d"), "cannot align")
  expect_error(mass(spec, NULL, ids, "participant", "unit_d"), "do not match")
  heavy <- spec
  heavy$data$w <- rep(1e308, length(ids))
  key_big <- margotrs:::.margotrs_cohort_design_digest(ids, heavy$data$w)
  stopifnot(all(mass(heavy, key_big, ids, "participant", "unit_d") == 1 / length(ids)))
  heavy$data$group <- rep(c("a", "b"), each = 3L)
  heavy$cluster <- "group"
  heavy$sampling_unit <- "cluster"
  cluster_key <- margotrs:::.margotrs_cohort_design_digest(ids, heavy$data$w, heavy$data$group)
  stopifnot(all(mass(heavy, cluster_key, c("b", "a"), "cluster", "unit_d") == 0.5))
  # Pin against canonical byte-ordered C-locale digest
  tf <- tempfile("margotrs-digest-pin-")
  on.exit(unlink(tf), add = TRUE)
  writeLines(sprintf("%s\t%.17g\t%s", ids[ord_radix], wts[ord_radix], cls[ord_radix]), tf, useBytes = TRUE)
  stopifnot(identical(d0, unname(as.character(tools::md5sum(tf)))))

  named_vec <- stats::setNames(as.list(seq_along(ids)), ids)
  ex_orig <- margotrs:::.margotrs_extract_named_num(named_vec, "test")
  ex_shuf <- margotrs:::.margotrs_extract_named_num(named_vec[ord_shuf], "test")
  stopifnot(
    identical(ex_orig$id, c("B2", "Z9", "a1", "id-10", "id_2", "m0")),
    identical(ex_orig$value, c(2, 5, 1, 4, 3, 6)),
    identical(ex_shuf$id, ex_orig$id),
    identical(ex_shuf$value, ex_orig$value)
  )
  # Discriminating dictionary-collation test: c("a1", "B2", "m0", "Z9") is sorted
  # under en_US.UTF-8 collation but unsorted in C/byte order c("B2", "Z9", "a1", "m0")
  old_loc <- Sys.getlocale("LC_COLLATE")
  on.exit(if (nzchar(old_loc)) suppressWarnings(Sys.setlocale("LC_COLLATE", old_loc)), add = TRUE)
  suppressWarnings(Sys.setlocale("LC_COLLATE", "en_US.UTF-8"))
  ids_loc <- c("a1", "B2", "m0", "Z9")
  w_loc <- c(1.1, 2.2, 3.3, 4.4)
  c_loc <- c("ca", "cb", "cc", "cd")
  idx_byte <- c(2L, 4L, 1L, 3L)
  d_loc_in <- margotrs:::.margotrs_cohort_design_digest(ids_loc, w_loc, c_loc)
  d_byte_in <- margotrs:::.margotrs_cohort_design_digest(ids_loc[idx_byte], w_loc[idx_byte], c_loc[idx_byte])
  ex_loc <- margotrs:::.margotrs_extract_named_num(stats::setNames(as.list(1:4), ids_loc), "test")
  stopifnot(
    identical(d_loc_in, d_byte_in),
    identical(ex_loc$id, c("B2", "Z9", "a1", "m0")),
    identical(ex_loc$value, c(2, 4, 1, 3))
  )
  if (nzchar(old_loc)) suppressWarnings(Sys.setlocale("LC_COLLATE", old_loc))

  # 2. Chunked curve cluster-support parity across block sizes with varying support counts
  cl_sizes <- c(1L, 5L, 12L, 20L)
  cl_group <- rep(seq_along(cl_sizes), times = cl_sizes)
  n_cl_u <- length(cl_group)
  cl_obs <- rep(seq_len(n_cl_u), each = 2L)
  grp_obs <- rep(cl_group, each = 2L)
  n_obs <- length(cl_obs)
  B <- sapply(seq_along(cl_sizes), function(k) as.numeric(grp_obs == k))
  w <- 0.5 + ((seq_len(n_obs) %% 5L) * 0.25)
  bread <- solve(crossprod(B, B * w))
  # 25 columns spanning multiple blocks: individual groups, pairs, full blend, zero column
  A_mat <- cbind(
    diag(4L),
    matrix(c(
      1, 1, 0, 0,
      0, 1, 1, 0,
      0, 0, 1, 1,
      1, 0, 1, 0,
      1, 1, 1, 1,
      0, 0, 0, 0
    ), nrow = 4L),
    matrix(rep(c(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1), length.out = 4L * 15L), nrow = 4L)
  )
  c1 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, cl_obs, A_mat, block_size = 1L)
  c8 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, cl_obs, A_mat, block_size = 8L)
  c16 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, cl_obs, A_mat, block_size = 16L)
  stopifnot(
    identical(c1, c8),
    identical(c1, c16),
    identical(c1[1:4], cl_sizes),
    identical(c1[[10L]], 0L),
    identical(c1[[9L]], sum(cl_sizes))
  )
  # Unclustered path (cl == seq_len(n_obs))
  u1 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, seq_len(n_obs), A_mat, block_size = 1L)
  u8 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, seq_len(n_obs), A_mat, block_size = 8L)
  u16 <- margotrs:::.margotrs_contributing_clusters_mat(B, bread, w, seq_len(n_obs), A_mat, block_size = 16L)
  stopifnot(
    identical(u1, u8),
    identical(u1, u16),
    identical(u1[1:4], 2L * cl_sizes),
    identical(u1[[10L]], 0L)
  )

  # 3. Partial-sort leverage parity against full sort (ties, k1 = 1, k1 = n_rows, extreme scales)
  set.seed(77)
  n_u <- 150L
  u_ord <- rnorm(n_u)
  u_ties <- c(rep(3.0, 5L), rep(1.0, n_u - 5L))
  u_big <- u_ord * 1e160
  u_tiny <- u_ord * 1e-160
  u_zero <- numeric(n_u)
  U_test <- cbind(u_ord, u_ties, u_ord, u_big, u_tiny, u_zero, u_ord)
  na_vec <- c(150L, 150L, 50L, 150L, 150L, 150L, 1L)
  lev <- margotrs:::.margotrs_leverage_mat(U_test, na_vec)
  for (j in 1:5) {
    u <- U_test[, j]
    p <- (u / max(abs(u)))^2
    p <- p / sum(p)
    k1 <- max(1L, min(n_u, as.integer(ceiling(0.01 * na_vec[[j]]))))
    ref_top1 <- sum(sort(p, decreasing = TRUE)[seq_len(k1)])
    stopifnot(
      abs(lev$top_1pct_variance_share[[j]] - ref_top1) < 1e-14,
      abs(lev$max_unit_variance_share[[j]] - max(p)) < 1e-14,
      abs(lev$variance_n_eff[[j]] - 1 / sum(p * p)) < 1e-12
    )
  }
  stopifnot(is.na(lev$top_1pct_variance_share[[6L]]), is.na(lev$top_1pct_variance_share[[7L]]))
  # k1 capped at n_rows (2 rows, n_active = 200 -> k1 = 2 -> top1 == 1)
  lev_cap <- margotrs:::.margotrs_leverage_mat(matrix(c(3, 4), nrow = 2L), 200L)
  stopifnot(abs(lev_cap$top_1pct_variance_share[[1L]] - 1.0) < 1e-14)
}

test_heterogeneity_stage2_offline <- function() {
  # Helper constructing a valid paired margotrs_scores fixture without invoking Rust
  make_scores_fixture <- function(ids, phi_ctrl, phi_trt, w, cl = NULL,
                                  sampling_unit = if (is.null(cl)) "participant" else "cluster",
                                  outcome = "y", policy = "shift", reference = "natural",
                                  trim = 1.0, cohort_digest = "coh_a") {
    ord <- order(ids, method = "radix")
    ids <- as.character(ids[ord])
    phi_ctrl <- as.numeric(phi_ctrl[ord])
    phi_trt <- as.numeric(phi_trt[ord])
    w <- as.numeric(w[ord])
    cl_use <- if (is.null(cl)) ids else as.character(cl[ord])
    w_share <- (w / max(w)) / sum(w / max(w))
    u_cl <- unique(cl_use)
    cl_int <- match(cl_use, u_cl)
    g <- length(u_cl)
    calc_ms <- function(y) {
      pt <- sum(w_share * y)
      tc <- if (g == length(y)) w_share * (y - pt) else drop(rowsum(w_share * (y - pt), cl_int, reorder = FALSE))
      se <- if (g >= 2L) sqrt((g / (g - 1)) * sum(tc * tc)) else NA_real_
      list(pt = pt, se = se)
    }
    diff_s <- phi_trt - phi_ctrl
    mc <- calc_ms(diff_s); mp <- calc_ms(phi_trt); mr <- calc_ms(phi_ctrl)
    act <- cbind(control = phi_ctrl, treated = phi_trt)
    rownames(act) <- ids
    dd <- margotrs:::.margotrs_cohort_design_digest(
      ids, w, if (identical(sampling_unit, "cluster")) cl_use else NULL
    )
    imeta <- list(
      trim = trim, trim_scope = if (trim < 1) "pooled_all" else "none",
      trim_binding_warning = FALSE, regularisation_status = "untrimmed",
      engine_interval_status = "nominal", interval_unavailable_reasons = character(0),
      degraded_exposure_laws = 0L, degraded_nuisance_laws = 0L
    )
    margotrs:::.margotrs_new_scores(
      outcome, "continuous", "difference", policy, reference, NA_character_,
      ids, diff_s, act, c(control = reference, treated = policy), NULL,
      sampling_unit, as.integer(g),
      mc$pt, mc$se, "engine", mp$pt, mp$se, mr$pt, mr$se,
      imeta, FALSE, cohort_digest, "fold_a", dd,
      NA_character_, NA_character_, "sig_a"
    )
  }

  # the two ordinates have different influence contributions at the same fixed cut
  tier <- data.frame(id = sprintf("unit%02d", 1:20), priority = rep(1:0, each = 10L))
  score_tier <- make_scores_fixture(tier$id, rep(0, 20), c(rep(1, 10), rep(0, 8), -0.1, 0.1), rep(1, 20))
  ord_tier <- margotrs_targeting(score_tier, tier, score = "priority", q = 0.5, cutpoints = 0.5)
  stopifnot(
    abs(ord_tier$toc$toc_max_unit_variance_share - 0.36 / 5.02) < 1e-12,
    abs(ord_tier$toc$max_unit_variance_share - 0.5) < 1e-12,
    abs(ord_tier$toc$toc_top_1pct_variance_share - 0.36 / 5.02) < 1e-12,
    abs(ord_tier$toc$variance_n_eff - 2) < 1e-12,
    abs(ord_tier$toc$toc_variance_n_eff - 5.02^2 / (18 * 0.5^4 + 0.4^4 + 0.6^4)) < 1e-12
  )

  # 1. margotrs_split_clusters: deterministic, permutation- & locale-invariant, restores RNG
  df_sp <- data.frame(
    id = c("a1", "B2", "m0", "Z9", "p1", "q2", "r3", "s4"),
    cl = c("c_a", "c_a", "c_B", "c_B", "c_m", "c_m", "c_Z", "c_Z"),
    stringsAsFactors = FALSE
  )
  set.seed(999L)
  seed_before <- get(".Random.seed", envir = .GlobalEnv)
  sp1 <- margotrs_split_clusters(df_sp, id = "id", cluster = "cl", prop = 0.5, seed = 7L)
  seed_after <- get(".Random.seed", envir = .GlobalEnv)
  stopifnot(
    identical(seed_before, seed_after),
    sp1$n_development_clusters == 2L,
    sp1$n_evaluation_clusters == 2L,
    length(intersect(sp1$development_clusters, sp1$evaluation_clusters)) == 0L,
    length(intersect(sp1$development_ids, sp1$evaluation_ids)) == 0L
  )
  sp_perm <- margotrs_split_clusters(df_sp[rev(seq_len(nrow(df_sp))), , drop = FALSE],
                                     id = "id", cluster = "cl", prop = 0.5, seed = 7L)
  stopifnot(
    identical(sp1$development_clusters, sp_perm$development_clusters),
    identical(sp1$evaluation_clusters, sp_perm$evaluation_clusters)
  )
  old_loc <- Sys.getlocale("LC_COLLATE")
  on.exit(if (nzchar(old_loc)) suppressWarnings(Sys.setlocale("LC_COLLATE", old_loc)), add = TRUE)
  suppressWarnings(Sys.setlocale("LC_COLLATE", "en_US.UTF-8"))
  sp_loc <- margotrs_split_clusters(df_sp, id = "id", cluster = "cl", prop = 0.5, seed = 7L)
  if (nzchar(old_loc)) suppressWarnings(Sys.setlocale("LC_COLLATE", old_loc))
  stopifnot(identical(sp1$development_clusters, sp_loc$development_clusters))

  # 2. Exact finite-atom cluster Gateaux derivative check (unequal cluster sizes 1, 2, 3, 2;
  #    unequal within-cluster weights; tied priorities spanning clusters)
  atom_df <- data.frame(
    id = paste0("p", 1:8),
    cl = c("c1", "c2", "c2", "c3", "c3", "c3", "c4", "c4"),
    w = c(1.5, 0.7, 2.3, 1.1, 0.9, 1.8, 1.2, 0.5),
    s = c(2.0, 1.0, 2.0, 0.5, 1.0, 3.0, 0.5, 2.0),
    assign = c(1L, 0L, 1L, 0L, 0L, 1L, 0L, 1L),
    stringsAsFactors = FALSE
  )
  phi0 <- c(0.4, -0.2, 0.9, 0.1, 0.5, -0.3, 0.7, 0.2)
  phi1 <- phi0 + c(1.8, 0.3, 1.4, -0.4, 0.6, 2.5, 0.1, 1.1)
  thr <- 0.35
  c0_fixed <- 0.65
  cuts_fixed <- c(2.0, 1.0, -Inf)

  eval_at_weights <- function(w_vec) {
    sc_w <- make_scores_fixture(atom_df$id, phi0, phi1, w_vec, cl = atom_df$cl)
    df_w <- atom_df; df_w$w <- w_vec
    pv <- margotrs_policy_value(sc_w, df_w, assign = "assign", threshold = thr,
                                id = "id", weight = "w", cluster = "cl")
    tg_fix <- margotrs_targeting(sc_w, df_w, score = "s", q = c(0.3, 0.7, 1.0),
                                 score_scale = "outcome", cutpoints = cuts_fixed,
                                 reference_constant = c0_fixed,
                                 id = "id", weight = "w", cluster = "cl")
    tg_ev <- margotrs_targeting(sc_w, df_w, score = "s", q = c(0.3, 0.7, 1.0),
                                score_scale = "outcome",
                                id = "id", weight = "w", cluster = "cl")
    c(
      rule_net = pv$values$net_value[[1L]],
      ctrl_net = pv$values$net_value[[2L]],
      trt_net = pv$values$net_value[[3L]],
      d_ctrl = pv$comparisons$estimate[[1L]],
      d_trt = pv$comparisons$estimate[[2L]],
      qini = tg_fix$qini$estimate[[1L]],
      toc1 = tg_fix$toc$toc[[1L]],
      qord1 = tg_fix$toc$qini_ordinate[[1L]],
      toc2 = tg_fix$toc$toc[[2L]],
      qord2 = tg_fix$toc$qini_ordinate[[2L]],
      slope = tg_fix$calibration$slope[[1L]],
      mpe = tg_fix$calibration$mean_prediction_error[[1L]],
      mspe_fixed = tg_fix$mspe_reduction$estimate[[1L]],
      mspe_eval = tg_ev$mspe_reduction$estimate[[1L]]
    )
  }

  sc_atom <- make_scores_fixture(atom_df$id, phi0, phi1, atom_df$w, cl = atom_df$cl)
  pv_atom <- margotrs_policy_value(sc_atom, atom_df, assign = "assign", threshold = thr,
                                   id = "id", weight = "w", cluster = "cl")
  tg_atom_fix <- margotrs_targeting(sc_atom, atom_df, score = "s", q = c(0.3, 0.7, 1.0),
                                    score_scale = "outcome", cutpoints = cuts_fixed,
                                    reference_constant = c0_fixed,
                                    id = "id", weight = "w", cluster = "cl")
  tg_atom_ev <- margotrs_targeting(sc_atom, atom_df, score = "s", q = c(0.3, 0.7, 1.0),
                                   score_scale = "outcome",
                                   id = "id", weight = "w", cluster = "cl")

  u_cl_atom <- unique(atom_df$cl)
  C_atom <- length(u_cl_atom)
  eps <- 1e-6
  deriv_mat <- matrix(0.0, nrow = C_atom, ncol = 14L)
  for (cc in seq_len(C_atom)) {
    in_c <- atom_df$cl == u_cl_atom[[cc]]
    w_plus <- atom_df$w * ifelse(in_c, 1.0 - eps + C_atom * eps, 1.0 - eps)
    w_minus <- atom_df$w * ifelse(in_c, 1.0 + eps - C_atom * eps, 1.0 + eps)
    deriv_mat[cc, ] <- (eval_at_weights(w_plus) - eval_at_weights(w_minus)) / (2.0 * eps)
  }
  se_gateaux <- sqrt(colSums(deriv_mat^2) / (C_atom * (C_atom - 1)))
  se_reported <- c(
    pv_atom$values$std_error[[1L]],
    pv_atom$values$std_error[[2L]],
    pv_atom$values$std_error[[3L]],
    pv_atom$comparisons$std_error[[1L]],
    pv_atom$comparisons$std_error[[2L]],
    tg_atom_fix$qini$std_error[[1L]],
    tg_atom_fix$toc$toc_std_error[[1L]],
    tg_atom_fix$toc$qini_std_error[[1L]],
    tg_atom_fix$toc$toc_std_error[[2L]],
    tg_atom_fix$toc$qini_std_error[[2L]],
    tg_atom_fix$calibration$slope_std_error[[1L]],
    tg_atom_fix$calibration$mpe_std_error[[1L]],
    tg_atom_fix$mspe_reduction$std_error[[1L]],
    tg_atom_ev$mspe_reduction$std_error[[1L]]
  )
  stopifnot(
    max(abs(se_reported - se_gateaux)) < 1e-7,
    max(abs(colMeans(deriv_mat))) < 1e-7
  )

  # 3. Exact machine-precision algebraic identities on atom fixture
  # 3a. Brute-force O(N^2) Qini pair sum & exact fractional-tie trapezoidal curve integral
  w_sh <- atom_df$w / sum(atom_df$w)
  S_atom <- phi1 - phi0
  psi_brute <- 0.0
  for (i in seq_len(nrow(atom_df))) {
    for (j in seq_len(nrow(atom_df))) {
      hij <- (if (atom_df$s[[j]] < atom_df$s[[i]]) 1.0 else if (atom_df$s[[j]] == atom_df$s[[i]]) 0.5 else 0.0) - 0.5
      psi_brute <- psi_brute + w_sh[[i]] * w_sh[[j]] * hij * S_atom[[i]]
    }
  }
  stopifnot(abs(tg_atom_ev$qini$estimate - psi_brute) < 1e-14)
  # Exact area under piecewise-linear fractional-tie Q(q) curve over tie-block breakpoints
  u_s_desc <- sort(unique(atom_df$s), decreasing = TRUE)
  q_breaks <- cumsum(vapply(u_s_desc, function(sv) sum(w_sh[atom_df$s == sv]), numeric(1L)))
  tg_breaks <- margotrs_targeting(sc_atom, atom_df, score = "s", q = q_breaks,
                                  id = "id", weight = "w", cluster = "cl")
  qx <- c(0.0, q_breaks)
  qy <- c(0.0, tg_breaks$toc$qini_ordinate)
  area_trap <- sum(0.5 * (qy[-1L] + qy[-length(qy)]) * diff(qx))
  stopifnot(abs(tg_atom_ev$qini$estimate - area_trap) < 1e-14)

  # 3b. Invariance of Qini to S + a, lambda * w, and monotone transform exp(s / 5)
  sc_shift <- make_scores_fixture(atom_df$id, phi0, phi1 + 7.5, atom_df$w * 3.0, cl = atom_df$cl)
  df_trans <- atom_df; df_trans$w <- atom_df$w * 3.0; df_trans$s <- exp(atom_df$s / 5.0)
  tg_trans <- margotrs_targeting(sc_shift, df_trans, score = "s", score_scale = "rank",
                                 id = "id", weight = "w", cluster = "cl")
  stopifnot(
    abs(tg_trans$qini$estimate - tg_atom_ev$qini$estimate) < 1e-14,
    abs(tg_trans$qini$std_error - tg_atom_ev$qini$std_error) < 1e-14,
    is.null(tg_trans$mspe_reduction),
    is.na(tg_trans$calibration$p_value_one),
    is.na(tg_trans$calibration$mean_prediction_error)
  )

  # 3c. Delta_ctrl - Delta_trt == marginal_estimate - threshold
  stopifnot(abs(pv_atom$reconciliation$delta_ctrl_minus_delta_trt_gap) < 1e-14)

  # 3d. MSPE reduction exact variance-slope identity: Var_w(s)*(2*slope - 1) - (s_mean - theta)^2
  cal_ev <- tg_atom_ev$calibration
  rhs_mspe <- cal_ev$score_variance * (2.0 * cal_ev$slope - 1.0) - (cal_ev$score_mean - cal_ev$marginal_ate)^2
  stopifnot(abs(tg_atom_ev$mspe_reduction$estimate - rhs_mspe) < 1e-13)

  # 3e. BLP slope matches margotrs_curve(basis = "linear")
  cv_lin <- margotrs_curve(sc_atom, atom_df, modifier = "s", at = c(1.0, 2.0), basis = "linear",
                           id = "id", weight = "w", cluster = "cl")
  stopifnot(
    abs(cal_ev$slope - cv_lin$coefficients$estimate[[2L]]) < 1e-13,
    abs(cal_ev$slope_std_error - cv_lin$coefficients$std_error[[2L]]) < 1e-13
  )

  # 3f. Fixed-cutpoint tier TOC matches margotrs_subgroups() group effect minus marginal ATE
  atom_df$tier1 <- ifelse(atom_df$s >= 2.0, "top", "rest")
  sg_tier <- margotrs_subgroups(sc_atom, atom_df, group = "tier1", id = "id", weight = "w", cluster = "cl")
  top_row <- sg_tier$groups[sg_tier$groups$group == "top", , drop = FALSE]
  stopifnot(abs(tg_atom_fix$toc$toc[[1L]] - (top_row$estimate - cal_ev$marginal_ate)) < 1e-13)

  # 3g. Singleton-cluster SE equals margot_policy_tree_evaluate() formula exactly
  sc_single <- make_scores_fixture(atom_df$id, phi0, phi1, atom_df$w, cl = NULL, sampling_unit = "participant")
  pv_single <- margotrs_policy_value(sc_single, atom_df, assign = "assign", threshold = thr,
                                     id = "id", weight = "w")
  n_s <- nrow(atom_df)
  D_ctrl_s <- atom_df$assign * (S_atom - thr)
  est_s <- sum(w_sh * D_ctrl_s)
  se_margot <- sqrt((n_s / (n_s - 1)) * sum((w_sh * (D_ctrl_s - est_s))^2))
  stopifnot(abs(pv_single$comparisons$std_error[[1L]] - se_margot) < 1e-14)

  # 3h. Exact-predictor identity (S == s): BLP slope == 1 with SE == 0 while marginal_ate_std_error > 0
  sc_eq <- make_scores_fixture(atom_df$id, rep(0.0, n_s), atom_df$s, atom_df$w, cl = atom_df$cl)
  tg_eq <- margotrs_targeting(sc_eq, atom_df, score = "s", id = "id", weight = "w", cluster = "cl")
  stopifnot(
    abs(tg_eq$calibration$slope - 1.0) < 1e-13,
    tg_eq$calibration$slope_std_error < 1e-13,
    is.finite(tg_eq$calibration$marginal_ate_std_error),
    tg_eq$calibration$marginal_ate_std_error > 0.1
  )

  # 3i. Shift invariance of BLP slope even with huge additive offset (1e13), adjacent -Inf cutpoints,
  #     and unavailable engine_interval_status masking calibration$marginal_ate_std_error
  df_big_shift <- atom_df; df_big_shift$s <- atom_df$s + 1e13
  tg_big_shift <- margotrs_targeting(sc_atom, df_big_shift, score = "s",
                                     q = c(0.3, 0.7, 1.0), cutpoints = c(1e13 + 1.0, -Inf, -Inf),
                                     id = "id", weight = "w", cluster = "cl")
  stopifnot(
    is.finite(tg_big_shift$calibration$slope),
    abs(tg_big_shift$calibration$slope - cal_ev$slope) < 1e-2,
    identical(tg_big_shift$toc$unavailable_reasons[[2L]], "full_cohort_tier"),
    identical(tg_big_shift$toc$unavailable_reasons[[3L]], "full_cohort_tier")
  )
  sc_unavail <- sc_atom; sc_unavail$engine_interval_status <- "unavailable"
  tg_unavail <- margotrs_targeting(sc_unavail, atom_df, score = "s", id = "id", weight = "w", cluster = "cl")
  stopifnot(is.na(tg_unavail$calibration$marginal_ate_std_error),
            is.na(tg_unavail$qini$std_error),
            is.na(tg_unavail$calibration$slope_std_error))

  # 4. Guardrails: constant assignment, gain decomposition, constant priority, disjointness & overlap rejection
  df_const <- atom_df; df_const$a0 <- 0L; df_const$a1 <- 1L; df_const$s0 <- 0.5
  pv_a0 <- margotrs_policy_value(sc_atom, df_const, assign = "a0", threshold = thr,
                                 threshold_source = "development_ate",
                                 id = "id", weight = "w", cluster = "cl")
  pv_a1 <- margotrs_policy_value(sc_atom, df_const, assign = "a1", threshold = thr,
                                 id = "id", weight = "w", cluster = "cl")
  stopifnot(
    pv_a0$comparisons$estimate[[1L]] == 0,
    identical(pv_a0$comparisons$unavailable_reasons[[1L]], "no_observed_assignment_disagreement"),
    identical(pv_a0$metadata$threshold_source, "development_ate"),
    identical(pv_a1$metadata$threshold_source, "fixed"),
    is.finite(pv_a0$comparisons$std_error[[2L]]),
    pv_a1$comparisons$estimate[[2L]] == 0,
    identical(pv_a1$comparisons$unavailable_reasons[[2L]], "no_observed_assignment_disagreement"),
    is.finite(pv_a1$comparisons$std_error[[1L]]),
    pv_atom$reconciliation$decomposition_max_gap < 1e-14,
    max(abs((pv_atom$comparisons$heterogeneity_component + pv_atom$comparisons$threshold_gap_component) -
            pv_atom$comparisons$estimate)) < 1e-14,
    is.finite(pv_atom$reconciliation$assigned_contrast)
  )
  tg_s0 <- margotrs_targeting(sc_atom, df_const, score = "s0", reference_constant = 0.5,
                              id = "id", weight = "w", cluster = "cl")
  tg_s0_ev <- margotrs_targeting(sc_atom, df_const, score = "s0",
                                 id = "id", weight = "w", cluster = "cl")
  stopifnot(
    tg_s0$qini$estimate == 0,
    identical(tg_s0$qini$unavailable_reasons, "constant_priority_score"),
    is.na(tg_s0$calibration$slope),
    identical(tg_s0$calibration$unavailable_reasons, "constant_priority_score"),
    tg_s0$mspe_reduction$estimate == 0,
    identical(tg_s0$mspe_reduction$unavailable_reasons, "predictor_identical_to_reference"),
    identical(tg_s0_ev$mspe_reduction$reference_source, "evaluation_ate"),
    abs(tg_s0_ev$mspe_reduction$estimate - (-(sc_atom$marginal_point - 0.5)^2)) < 1e-14,
    identical(tg_s0_ev$mspe_reduction$interval_status, "unavailable"),
    is.na(tg_s0_ev$mspe_reduction$std_error),
    identical(tg_s0_ev$mspe_reduction$unavailable_reasons, "degenerate_constant_predictor_estimated_ate")
  )
  # Subgroup max_normalised_weight, degraded-over-trimmed status priority, and split rng_kind provenance
  sg_atom <- margotrs_subgroups(sc_atom, atom_df, group = "assign", id = "id", weight = "w", cluster = "cl")
  stopifnot(
    "max_normalised_weight" %in% names(sg_atom$groups),
    all(sg_atom$groups$max_normalised_weight > 0 & sg_atom$groups$max_normalised_weight <= 1)
  )
  sc_deg_trim <- sc_atom; sc_deg_trim$trim <- 0.99; sc_deg_trim$degraded_exposure_laws <- 1L
  sg_dt <- margotrs_subgroups(
    sc_deg_trim, atom_df, group = "assign", id = "id", weight = "w", cluster = "cl",
    allow_trimmed = TRUE, allow_degraded = TRUE
  )
  stopifnot(all(sg_dt$groups$interval_status == "approximate_degraded_laws"))
  sp_rng <- margotrs_split_clusters(atom_df, id = "id", cluster = "cl", prop = 0.5, seed = 7L)
  stopifnot(is.character(sp_rng$rng_kind), length(sp_rng$rng_kind) >= 2L)
  # Extreme weight-scale invariance (w / max(w) * 1e308 -> finite entries, overflowing raw sum)
  df_bigw <- atom_df; df_bigw$w_big <- (atom_df$w / max(atom_df$w)) * 1e308
  df_bigw$g_na <- ifelse(seq_len(nrow(df_bigw)) <= 2L, NA_character_, as.character(df_bigw$assign))
  sc_bigw <- make_scores_fixture(
    df_bigw$id,
    sc_atom$action_scores[df_bigw$id, "control"],
    sc_atom$action_scores[df_bigw$id, "treated"],
    df_bigw$w_big,
    cl = df_bigw$cl
  )
  sg_ref_na <- margotrs_subgroups(sc_atom, df_bigw, group = "g_na", na_action = "stratum",
                                  id = "id", weight = "w", cluster = "cl")
  sg_big_na <- margotrs_subgroups(sc_bigw, df_bigw, group = "g_na", na_action = "stratum",
                                  id = "id", weight = "w_big", cluster = "cl")
  stopifnot(
    all(is.finite(sg_big_na$groups$std_error)),
    max(abs(sg_big_na$groups$std_error - sg_ref_na$groups$std_error)) < 1e-12,
    abs(sg_big_na$metadata$missing_weight_share - sg_ref_na$metadata$missing_weight_share) < 1e-14
  )
  # Custom curve basis aligns permuted named columns and rejects mismatched names
  df_b <- atom_df; df_b$v <- seq(-1, 1, length.out = nrow(df_b))
  bf_ref <- function(x) cbind(intercept = 1, slope = x)
  bf_swap <- function(x) if (length(x) == nrow(df_b)) cbind(intercept = 1, slope = x) else cbind(slope = x, intercept = 1)
  bf_bad <- function(x) if (length(x) == nrow(df_b)) cbind(intercept = 1, slope = x) else cbind(intercept = 1, bogus = x)
  cv_ref <- margotrs_curve(sc_atom, df_b, modifier = "v", basis = bf_ref, at = c(-0.5, 0.5),
                           id = "id", weight = "w", cluster = "cl")
  cv_swap <- margotrs_curve(sc_atom, df_b, modifier = "v", basis = bf_swap, at = c(-0.5, 0.5),
                            id = "id", weight = "w", cluster = "cl")
  stopifnot(
    length(cv_ref$grid$estimate) == 2L,
    all(is.finite(cv_ref$grid$estimate)),
    max(abs(cv_ref$grid$estimate - cv_swap$grid$estimate)) < 1e-14
  )
  err_bnm <- tryCatch(
    margotrs_curve(sc_atom, df_b, modifier = "v", basis = bf_bad, at = c(-0.5, 0.5),
                   id = "id", weight = "w", cluster = "cl"),
    error = function(e) conditionMessage(e)
  )
  stopifnot(grepl("inconsistent column names", err_bnm, fixed = TRUE))

  # Disjointness checks: shared cluster with disjoint IDs must fail
  dev_ok <- data.frame(id = paste0("d", 1:4), cl = c("d1", "d1", "d2", "d2"),
                       w = c(1, 1, 1, 1), s = c(0.1, 0.5, 1.5, 2.5), stringsAsFactors = FALSE)
  sc_dev_ok <- make_scores_fixture(dev_ok$id, c(0, 0, 0, 0), c(0.2, 0.4, 1.0, 1.4),
                                   dev_ok$w, cl = dev_ok$cl, cohort_digest = "coh_dev")
  tg_v_cl <- margotrs_targeting(sc_atom, atom_df, score = "s", dev_scores = sc_dev_ok, dev_data = dev_ok,
                                id = "id", weight = "w", cluster = "cl")
  tg_v_id <- margotrs_targeting(sc_atom, atom_df, score = "s", dev_scores = sc_dev_ok,
                                id = "id", weight = "w", cluster = "cl")
  stopifnot(
    identical(tg_v_cl$metadata$disjointness, "verified_ids_clusters"),
    identical(tg_v_id$metadata$disjointness, "verified_ids"),
    identical(tg_atom_ev$metadata$disjointness, "unverified")
  )
  # Mismatched policy_definition under identical policy name must fail
  sc_ev_def <- sc_atom; sc_ev_def$policy_definition <- '{"exposure_type":"discrete","waves":2,"kind":"shift","delta":1}'
  sc_dev_def <- sc_dev_ok; sc_dev_def$policy_definition <- '{"exposure_type":"discrete","waves":2,"kind":"shift","delta":-1}'
  err_def <- tryCatch(
    margotrs_targeting(sc_ev_def, atom_df, score = "s", dev_scores = sc_dev_def, dev_data = dev_ok,
                       id = "id", weight = "w", cluster = "cl"),
    error = function(e) conditionMessage(e)
  )
  stopifnot(grepl("policy definition", err_def, fixed = TRUE))
  dev_bad_cl <- dev_ok; dev_bad_cl$cl[[1L]] <- "c1"; dev_bad_cl$cl[[2L]] <- "c1"
  sc_dev_bad_cl <- make_scores_fixture(dev_bad_cl$id, c(0, 0, 0, 0), c(0.2, 0.4, 1.0, 1.4),
                                       dev_bad_cl$w, cl = dev_bad_cl$cl, cohort_digest = "coh_bad")
  err_cl <- tryCatch(
    margotrs_policy_value(sc_atom, atom_df, assign = "assign", dev_scores = sc_dev_bad_cl, dev_data = dev_bad_cl,
                          id = "id", weight = "w", cluster = "cl"),
    error = function(e) conditionMessage(e)
  )
  stopifnot(is.character(err_cl), grepl("clusters overlap", err_cl, fixed = TRUE))

  # Participant-level dev_scores with dev_cluster = NULL must not falsely certify cluster separation
  sc_dev_part <- make_scores_fixture(dev_ok$id, c(0, 0, 0, 0), c(0.2, 0.4, 1.0, 1.4),
                                     dev_ok$w, cl = NULL, sampling_unit = "participant", cohort_digest = "coh_dp")
  err_dev_cl_null <- tryCatch(
    margotrs_targeting(sc_atom, atom_df, score = "s", dev_scores = sc_dev_part, dev_data = dev_ok,
                       id = "id", weight = "w", cluster = "cl", dev_cluster = NULL),
    error = function(e) conditionMessage(e)
  )
  stopifnot(grepl("dev_cluster column is required", err_dev_cl_null, fixed = TRUE))

  # Mixed-design household check: participant-level eval with household column + clustered dev_scores
  # must return "verified_ids" (not "verified_ids_clusters") without dev_data, and reject overlap with dev_data
  ev_hh <- data.frame(id = paste0("e", 1:4), hh = c("H1", "H2", "H3", "H4"),
                      w = rep(1, 4), s = c(0.1, 0.4, 0.7, 1.2), assign = c(0L, 0L, 1L, 1L),
                      stringsAsFactors = FALSE)
  dev_hh <- data.frame(id = paste0("d", 1:4), hh = c("H1", "H1", "H5", "H5"),
                       w = rep(1, 4), s = c(0.2, 0.3, 0.8, 1.1), stringsAsFactors = FALSE)
  sc_ev_hh <- make_scores_fixture(ev_hh$id, rep(0, 4), c(0.2, 0.5, 0.9, 1.4), ev_hh$w,
                                  cl = NULL, sampling_unit = "participant", cohort_digest = "coh_evhh")
  sc_dev_hh <- make_scores_fixture(dev_hh$id, rep(0, 4), c(0.1, 0.3, 0.7, 1.0), dev_hh$w,
                                   cl = dev_hh$hh, sampling_unit = "cluster", cohort_digest = "coh_devhh")
  pv_mix <- margotrs_policy_value(sc_ev_hh, ev_hh, assign = "assign", id = "id", weight = "w",
                                  cluster = "hh", dev_scores = sc_dev_hh)
  tg_mix <- margotrs_targeting(sc_ev_hh, ev_hh, score = "s", id = "id", weight = "w",
                               cluster = "hh", dev_scores = sc_dev_hh)
  stopifnot(
    identical(pv_mix$metadata$disjointness, "verified_ids"),
    identical(tg_mix$metadata$disjointness, "verified_ids")
  )
  err_mix_ov <- tryCatch(
    margotrs_policy_value(sc_ev_hh, ev_hh, assign = "assign", id = "id", weight = "w",
                          cluster = "hh", dev_scores = sc_dev_hh, dev_data = dev_hh),
    error = function(e) conditionMessage(e)
  )
  stopifnot(grepl("clusters overlap", err_mix_ov, fixed = TRUE))

  err_rank_ref <- tryCatch(
    margotrs_targeting(sc_atom, atom_df, score = "s", score_scale = "rank", reference_constant = 0.0,
                       id = "id", weight = "w", cluster = "cl"),
    error = function(e) conditionMessage(e)
  )
  stopifnot(is.character(err_rank_ref), grepl("score_scale = 'outcome'", err_rank_ref, fixed = TRUE))

  # Single-arm score must be rejected by both Stage 2 evaluators
  sc_sa_fix <- sc_atom; sc_sa_fix$estimand <- "policy_mean"; sc_sa_fix$action_scores <- NULL
  err_sa1 <- tryCatch(margotrs_policy_value(sc_sa_fix, atom_df, assign = "assign", id = "id", weight = "w", cluster = "cl"),
                      error = function(e) conditionMessage(e))
  err_sa2 <- tryCatch(margotrs_targeting(sc_sa_fix, atom_df, score = "s", id = "id", weight = "w", cluster = "cl"),
                      error = function(e) conditionMessage(e))
  stopifnot(grepl("paired contrast scores", err_sa1, fixed = TRUE),
            grepl("paired contrast scores", err_sa2, fixed = TRUE))
}

test_simultaneous_bands_and_plots <- function() {
  # Synthetic fixture helper for offline simultaneous band & plot tests
  make_sc <- function(ids, y_ctrl, y_trt, w, cl = NULL, sampling_unit = "participant") {
    n <- length(ids)
    w_s <- (w / max(w)) / sum(w / max(w))
    s_con <- y_trt - y_ctrl
    pt <- sum(w_s * s_con)
    if (is.null(cl)) {
      u <- w_s * (s_con - pt)
      se <- sqrt((n / (n - 1)) * sum(u * u))
      u_p <- w_s * (y_trt - sum(w_s * y_trt))
      u_r <- w_s * (y_ctrl - sum(w_s * y_ctrl))
      se_p <- sqrt((n / (n - 1)) * sum(u_p * u_p))
      se_r <- sqrt((n / (n - 1)) * sum(u_r * u_r))
      ind_units <- as.integer(n)
    } else {
      cl_i <- match(as.character(cl), unique(as.character(cl)))
      g <- max(cl_i)
      u <- drop(rowsum(w_s * (s_con - pt), cl_i, reorder = FALSE))
      se <- sqrt((g / (g - 1)) * sum(u * u))
      u_p <- drop(rowsum(w_s * (y_trt - sum(w_s * y_trt)), cl_i, reorder = FALSE))
      u_r <- drop(rowsum(w_s * (y_ctrl - sum(w_s * y_ctrl)), cl_i, reorder = FALSE))
      se_p <- sqrt((g / (g - 1)) * sum(u_p * u_p))
      se_r <- sqrt((g / (g - 1)) * sum(u_r * u_r))
      ind_units <- as.integer(g)
    }
    structure(
      list(
        id = as.character(ids),
        score = as.numeric(s_con),
        action_scores = cbind(control = as.numeric(y_ctrl), treated = as.numeric(y_trt)),
        outer_fold = rep(0L, n),
        estimand = "difference",
        marginal_source = "paired_report",
        policy = "shift",
        reference = "natural",
        outcome = "y",
        outcome_kind = "continuous",
        marginal_point = pt,
        marginal_se = se,
        policy_point = sum(w_s * y_trt),
        policy_se = se_p,
        reference_point = sum(w_s * y_ctrl),
        reference_se = se_r,
        sampling_unit = sampling_unit,
        independent_units = ind_units,
        trim = 1.0,
        trim_scope = "pooled_all",
        trim_binding_warning = FALSE,
        regularisation_status = "untrimmed",
        engine_interval_status = "nominal",
        interval_unavailable_reasons = character(0),
        degraded_exposure_laws = 0L,
        degraded_nuisance_laws = 0L,
        cohort_digest = "sim_band_coh",
        cohort_design_digest = NA_character_,
        fold_digest = "sim_band_fold",
        policy_definition = NA_character_,
        reference_definition = NA_character_
      ),
      class = "margotrs_scores"
    )
  }

  # 1. RNG isolation & determinism across curve, subgroups, and targeting
  set.seed(2026L)
  n <- 300L
  df <- data.frame(
    id = sprintf("id%03d", seq_len(n)),
    cl = sprintf("c%02d", rep(seq_len(60L), each = 5L)),
    w = stats::runif(n, 0.6, 1.8),
    v = stats::rnorm(n),
    grp = factor(sample(c("low", "mid", "high"), n, replace = TRUE), levels = c("low", "mid", "high")),
    stringsAsFactors = FALSE
  )
  y0 <- 0.5 + 0.2 * df$v + stats::rnorm(n, 0, 0.8)
  tau_true <- 0.3 + 0.45 * df$v - 0.15 * (df$v^2) + ifelse(df$grp == "high", 0.35, 0.0)
  y1 <- y0 + tau_true + stats::rnorm(n, 0, 0.6)
  df$pred <- 0.25 + 0.4 * df$v + ifelse(df$grp == "high", 0.3, 0.0)
  df$assign <- as.integer(df$pred > 0.35)
  sc <- make_sc(df$id, y0, y1, df$w, cl = df$cl, sampling_unit = "cluster")

  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(999L)
  seed_before <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)

  at_grid <- seq(-2.0, 2.0, length.out = 21L)
  cv_ns <- margotrs_curve(
    sc, df, modifier = "v", at = at_grid, basis = "ns",
    knots = c(-0.5, 0.5), boundary_knots = c(-1.8, 1.8),
    contrasts = list(hi_lo = c(1.5, -1.5), mid_lo = c(0.0, -1.5)),
    id = "id", weight = "w", cluster = "cl", band_draws = 5000L, band_seed = 7L
  )
  stopifnot(identical(get(".Random.seed", envir = .GlobalEnv, inherits = FALSE), seed_before))

  z95 <- stats::qnorm(0.975)
  sb_c <- cv_ns$simultaneous_band
  stopifnot(
    identical(sb_c$method, "sup_t_gaussian"),
    is.finite(sb_c$crit_value),
    sb_c$crit_value >= z95,
    sb_c$crit_value <= sqrt(stats::qchisq(0.95, df = sb_c$rank)) + 0.05,
    identical(sb_c$n_active, 21L),
    identical(sb_c$status, "approximate_extrapolation"),
    all(cv_ns$grid$band_low <= cv_ns$grid$ci_low + 1e-12),
    all(cv_ns$grid$band_high >= cv_ns$grid$ci_high - 1e-12),
    all(cv_ns$contrasts$band_low <= cv_ns$contrasts$ci_low + 1e-12),
    all(cv_ns$contrasts$band_high >= cv_ns$contrasts$ci_high - 1e-12),
    is.finite(sb_c$contrasts_crit_value),
    sb_c$contrasts_crit_value >= z95
  )

  # Exact determinism across calls and custom RNGkind
  cv_ns2 <- margotrs_curve(
    sc, df, modifier = "v", at = at_grid, basis = "ns",
    knots = c(-0.5, 0.5), boundary_knots = c(-1.8, 1.8),
    id = "id", weight = "w", cluster = "cl", band_draws = 5000L, band_seed = 7L
  )
  stopifnot(identical(cv_ns$simultaneous_band$crit_value, cv_ns2$simultaneous_band$crit_value))

  # 1-point grid & duplicated grid collapse exactly to pointwise z without MC noise
  cv_1 <- margotrs_curve(sc, df, modifier = "v", at = 0.0, basis = "linear",
                         id = "id", weight = "w", cluster = "cl")
  cv_dup <- margotrs_curve(sc, df, modifier = "v", at = c(0.0, 0.0, 0.0), basis = "linear",
                           id = "id", weight = "w", cluster = "cl")
  stopifnot(
    abs(cv_1$simultaneous_band$crit_value - z95) < 1e-12,
    abs(cv_dup$simultaneous_band$crit_value - z95) < 1e-12,
    identical(cv_dup$simultaneous_band$rank, 1L)
  )

  # Invalid band arguments & insufficient tail resolution fail closed
  expect_error(margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), id = "id", weight = "w", cluster = "cl", band_draws = 50L), "band_draws")
  expect_error(margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), id = "id", weight = "w", cluster = "cl", band_draws = 100L, conf_level = 0.999), "too small")
  expect_error(margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), id = "id", weight = "w", cluster = "cl", band_seed = 1e12), "band_seed")

  # Basis-rescaling invariance: scaling one basis column by 1e7 leaves crit_value & rank invariant
  cv_unscaled <- margotrs_curve(
    sc, df, modifier = "v", at = seq(-1.5, 1.5, length.out = 11L),
    basis = function(v) cbind(intercept = rep(1.0, length(v)), lin = v),
    id = "id", weight = "w", cluster = "cl", band_draws = 5000L, band_seed = 19L
  )
  cv_scaled <- margotrs_curve(
    sc, df, modifier = "v", at = seq(-1.5, 1.5, length.out = 11L),
    basis = function(v) cbind(intercept = rep(1.0, length(v)), lin = v * 1e7),
    id = "id", weight = "w", cluster = "cl", band_draws = 5000L, band_seed = 19L
  )
  stopifnot(
    identical(cv_unscaled$simultaneous_band$rank, cv_scaled$simultaneous_band$rank),
    identical(cv_scaled$simultaneous_band$rank, 2L),
    cv_scaled$simultaneous_band$crit_value > z95 + 0.25,
    abs(cv_unscaled$simultaneous_band$crit_value - cv_scaled$simultaneous_band$crit_value) < 0.04,
    max(abs(cv_unscaled$grid_vcov - cv_scaled$grid_vcov)) < 1e-12
  )

  # Box-Muller normal RNG cache preservation: caller's next rnorm(1) is completely untouched
  old_rng <- RNGkind()
  on.exit(suppressWarnings(do.call(RNGkind, as.list(old_rng))), add = TRUE)
  RNGkind("Mersenne-Twister", "Box-Muller", "Rejection")
  set.seed(1234L)
  invisible(stats::rnorm(1L))
  bm_expected <- stats::rnorm(1L)
  set.seed(1234L)
  invisible(stats::rnorm(1L))
  invisible(margotrs_curve(sc, df, modifier = "v", at = c(-1, 0, 1), basis = "linear",
                           id = "id", weight = "w", cluster = "cl", band_draws = 2000L, band_seed = 3L))
  bm_actual <- stats::rnorm(1L)
  stopifnot(identical(bm_actual, bm_expected))
  suppressWarnings(do.call(RNGkind, as.list(old_rng)))

  # Positional backwards compatibility: allow_partial remains in its original positional slot
  tg_pos <- margotrs_targeting(
    sc, df, "pred", seq(0.2, 1.0, by = 0.2), "outcome", NULL, NULL,
    "id", "w", "cl", NULL, NULL, "id", "w", "cl",
    NULL, NULL, NULL, NULL, 0.95, FALSE
  )
  stopifnot(inherits(tg_pos, "margotrs_targeting"))

  # Zero-variance Qini tier with positive TOC variance retains separate unavailable reasons
  # and must NEVER emit a false singleton [est, est] band
  df_zv <- data.frame(
    id = paste0("z", 1:8),
    w = rep(1.0, 8L),
    s = c(0, 0, 0, 0, 1, 1, 1, 1),
    stringsAsFactors = FALSE
  )
  sc_zv <- make_sc(df_zv$id, rep(0.0, 8L), c(0, 0, 0, 0, 2, 2, 2, 2), df_zv$w)
  tg_zv <- margotrs_targeting(sc_zv, df_zv, score = "s", q = 0.5, cutpoints = 0.5,
                              id = "id", weight = "w")
  stopifnot(
    identical(tg_zv$simultaneous_band$qini_status, "unavailable"),
    identical(tg_zv$simultaneous_band$qini_unavailable_reasons, "zero_standard_error"),
    all(is.na(tg_zv$toc$qini_band_low)),
    all(is.na(tg_zv$toc$qini_band_high)),
    !identical(tg_zv$simultaneous_band$toc_status, "unavailable"),
    is.na(tg_zv$simultaneous_band$toc_unavailable_reasons)
  )

  # High conf_level = 0.999 works out of the box with default band_draws = NULL,
  # single-coordinate analytic quantile works even with small band_draws, tiny conf_level fails closed,
  # extreme 1 - 2^-53 stays finite via Sidak fallback, and Sidak caps simulated crit_value
  cv_999 <- margotrs_curve(sc, df, modifier = "v", at = c(-1, 0, 1), basis = "linear",
                           id = "id", weight = "w", cluster = "cl", conf_level = 0.999)
  sidak_3_999 <- stats::qnorm(-expm1(log1p(-0.001) / 3) / 2, lower.tail = FALSE)
  stopifnot(
    is.finite(cv_999$simultaneous_band$crit_value),
    cv_999$simultaneous_band$crit_value <= sidak_3_999 + 1e-12,
    cv_999$simultaneous_band$draws >= 50000L
  )
  cv_1_999 <- margotrs_curve(sc, df, modifier = "v", at = 0.0, basis = "linear",
                             id = "id", weight = "w", cluster = "cl",
                             conf_level = 0.999, band_draws = 100L)
  stopifnot(is.finite(cv_1_999$simultaneous_band$crit_value))
  expect_error(
    margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), basis = "linear",
                   id = "id", weight = "w", cluster = "cl", conf_level = 0.001, band_draws = 1000L),
    "too small"
  )
  cv_tiny_cl <- margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), basis = "linear",
                               id = "id", weight = "w", cluster = "cl", conf_level = 1e-6, band_draws = 10000L)
  stopifnot(
    identical(cv_tiny_cl$simultaneous_band$method, "sidak_tail_fallback"),
    is.finite(cv_tiny_cl$simultaneous_band$crit_value),
    cv_tiny_cl$simultaneous_band$crit_value < 0.002
  )
  cv_ext <- margotrs_curve(sc, df, modifier = "v", at = c(-1, 1), basis = "linear",
                           id = "id", weight = "w", cluster = "cl", conf_level = 1 - 2^-53)
  stopifnot(
    is.finite(cv_ext$simultaneous_band$crit_value),
    identical(cv_ext$simultaneous_band$method, "sidak_tail_fallback")
  )

  # Extreme outcome rescaling (1e-180) must preserve positive SE and rank
  sc_tiny <- make_sc(df$id, y0 * 1e-180, y1 * 1e-180, df$w, cl = df$cl, sampling_unit = "cluster")
  cv_tiny <- margotrs_curve(sc_tiny, df, modifier = "v", at = c(-1, 0, 1), basis = "linear",
                            id = "id", weight = "w", cluster = "cl", band_draws = 2000L, band_seed = 5L)
  stopifnot(
    all(is.finite(cv_tiny$grid$std_error) & cv_tiny$grid$std_error > 0),
    identical(cv_tiny$simultaneous_band$rank, 2L),
    is.finite(cv_tiny$simultaneous_band$crit_value)
  )

  # Subgroups simultaneous bands
  sg <- margotrs_subgroups(sc, df, group = "grp", id = "id", weight = "w", cluster = "cl",
                           band_draws = 5000L, band_seed = 11L)
  stopifnot(
    is.finite(sg$simultaneous_band$groups_crit_value),
    sg$simultaneous_band$groups_crit_value >= z95,
    all(sg$groups$band_low <= sg$groups$ci_low + 1e-12),
    all(sg$groups$band_high >= sg$groups$ci_high - 1e-12),
    is.finite(sg$simultaneous_band$contrasts_crit_value),
    sg$simultaneous_band$contrasts_crit_value >= z95,
    all(sg$contrasts$band_low <= sg$contrasts$ci_low + 1e-12),
    all(sg$contrasts$band_high >= sg$contrasts$ci_high - 1e-12)
  )

  # Targeting simultaneous bands: NA in descriptive quantile mode, valid in fixed-cutpoint mode
  tg_desc <- margotrs_targeting(sc, df, score = "pred", q = seq(0.2, 1.0, by = 0.2),
                                id = "id", weight = "w", cluster = "cl")
  stopifnot(
    all(is.na(tg_desc$toc$toc_band_low)),
    all(is.na(tg_desc$toc$qini_band_low)),
    identical(tg_desc$simultaneous_band$toc_status, "unavailable")
  )
  cuts <- as.numeric(stats::quantile(df$pred, probs = c(0.8, 0.6, 0.4, 0.2)))
  tg_fix <- margotrs_targeting(sc, df, score = "pred", q = c(0.2, 0.4, 0.6, 0.8),
                               cutpoints = cuts, id = "id", weight = "w", cluster = "cl",
                               band_draws = 5000L, band_seed = 13L)
  stopifnot(
    is.finite(tg_fix$simultaneous_band$toc_crit_value),
    tg_fix$simultaneous_band$toc_crit_value >= z95,
    is.finite(tg_fix$simultaneous_band$qini_crit_value),
    tg_fix$simultaneous_band$qini_crit_value >= z95,
    all(tg_fix$toc$toc_band_low <= tg_fix$toc$toc_ci_low + 1e-12),
    all(tg_fix$toc$toc_band_high >= tg_fix$toc$toc_ci_high - 1e-12),
    all(tg_fix$toc$qini_band_low <= tg_fix$toc$qini_ci_low + 1e-12),
    all(tg_fix$toc$qini_band_high >= tg_fix$toc$qini_ci_high - 1e-12)
  )

  # 2. Empirical simultaneous coverage check for spline projection (200 replicates, 95% nominal)
  set.seed(404L)
  at_cov <- seq(-1.5, 1.5, length.out = 15L)
  bk_cov <- c(-2.0, 2.0)
  kn_cov <- c(-0.5, 0.5)
  B_cov <- cbind(1.0, unclass(splines::ns(at_cov, knots = kn_cov, Boundary.knots = bk_cov, intercept = FALSE)))
  beta_true <- c(0.3, 0.5, -0.2, 0.4)
  theta_true <- drop(B_cov %*% beta_true)
  covered <- logical(200L)
  for (r in seq_len(200L)) {
    nr <- 200L
    vr <- stats::runif(nr, -1.9, 1.9)
    Br <- cbind(1.0, unclass(splines::ns(vr, knots = kn_cov, Boundary.knots = bk_cov, intercept = FALSE)))
    sr <- drop(Br %*% beta_true) + stats::rnorm(nr, 0, 1.0)
    dfr <- data.frame(id = sprintf("p%03d", seq_len(nr)), v = vr, w = rep(1.0, nr), stringsAsFactors = FALSE)
    scr <- make_sc(dfr$id, rep(0.0, nr), sr, dfr$w)
    cvr <- margotrs_curve(scr, dfr, modifier = "v", at = at_cov, basis = "ns",
                          knots = kn_cov, boundary_knots = bk_cov,
                          id = "id", weight = "w", band_draws = 3000L, band_seed = r)
    covered[[r]] <- all(theta_true >= cvr$grid$band_low & theta_true <= cvr$grid$band_high)
  }
  cov_rate <- mean(covered)
  stopifnot(cov_rate >= 0.89 && cov_rate <= 0.99)

  # 3. Base-R diagnostic plots render cleanly without mutating par()
  pv <- margotrs_policy_value(sc, df, assign = "assign", threshold = 0.35,
                              id = "id", weight = "w", cluster = "cl")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  mfrow_before <- graphics::par("mfrow")
  mar_before <- graphics::par("mar")
  stopifnot(identical(plot(cv_ns), cv_ns))
  stopifnot(identical(plot(cv_1), cv_1))
  stopifnot(identical(plot(sg, which = "groups"), sg))
  stopifnot(identical(plot(sg, which = "contrasts"), sg))
  stopifnot(identical(plot(tg_desc, which = "both"), tg_desc))
  stopifnot(identical(graphics::par("mfrow"), mfrow_before))
  stopifnot(identical(plot(tg_fix, which = "both", main = "Fixed cutpoints"), tg_fix))
  stopifnot(identical(plot(tg_fix, which = "toc", xlim = c(0, 0.9), ylim = c(-0.2, 1.5)), tg_fix))
  stopifnot(identical(plot(tg_fix, which = "qini", xlim = c(0, 0.9), ylim = c(-0.1, 0.5)), tg_fix))
  stopifnot(identical(plot(pv), pv))
  stopifnot(identical(graphics::par("mfrow"), mfrow_before))
  stopifnot(all(abs(graphics::par("mar") - mar_before) < 1e-12))

  # Regression checks: isolated finite curve intervals, single-tier targeting, and policy_mean legend
  cv_iso <- cv_ns
  keep_iso <- c(5L, 12L)
  cv_iso$grid$ci_low[-keep_iso] <- NA_real_
  cv_iso$grid$ci_high[-keep_iso] <- NA_real_
  cv_iso$grid$band_low[-keep_iso] <- NA_real_
  cv_iso$grid$band_high[-keep_iso] <- NA_real_
  stopifnot(identical(plot(cv_iso), cv_iso))

  tg_one <- margotrs_targeting(sc, df, score = "pred", q = 0.5, cutpoints = stats::median(df$pred),
                               id = "id", weight = "w", cluster = "cl")
  stopifnot(identical(plot(tg_one, which = "both"), tg_one))

  sc_pm <- sc
  sc_pm$estimand <- "policy_mean"
  sc_pm$reference <- NA_character_
  sc_pm$action_scores <- NULL
  sg_pm <- margotrs_subgroups(sc_pm, df, group = "grp", id = "id", weight = "w", cluster = "cl")
  stopifnot(identical(plot(sg_pm), sg_pm))

  sg_nc <- margotrs_subgroups(sc, df, group = "grp", contrasts = "none",
                              id = "id", weight = "w", cluster = "cl")
  expect_error(plot(sg_nc, which = "contrasts"), "no subgroup contrasts")

  # Offline tests for plot.margotrs_fit() and plot.margotrs_lmtp_survival_fit()
  mk_fit_fixture <- function(mode = "paired") {
    est <- data.frame(
      outcome = c("y1", "y2", "y1", "y2", "y1", "y2", "y1", "y2"),
      outcome_kind = c("continuous", "binary", "continuous", "binary", "continuous", "binary", "continuous", "binary"),
      policy = c("up", "up", "high", "high", "up", "up", "up", "up"),
      reference = c("natural", "natural", "natural", "natural", "natural", "natural", NA_character_, NA_character_),
      estimand = c("difference", "difference", "difference", "difference", "mean_ratio", "risk_ratio", "policy_mean", "policy_mean"),
      scale = c("difference", "difference", "difference", "difference", "ratio", "ratio", "level", "level"),
      estimate = c(0.25, 0.08, 0.42, 0.14, 1.18, 1.12, 1.15, 0.62),
      std_error = c(0.05, 0.03, 0.06, 0.04, 0.04, 0.05, 0.04, 0.03),
      ci_low = c(0.15, 0.02, 0.30, NA_real_, 1.09, 1.02, 1.07, 0.56),
      ci_high = c(0.35, 0.14, 0.54, NA_real_, 1.28, 1.23, 1.23, 0.68),
      interval_status = c("nominal", "approximate_binding_trim", "nominal", "unavailable", "nominal", "nominal", "nominal", "nominal"),
      degraded_exposure_laws = 0L,
      degraded_nuisance_laws = 0L,
      stringsAsFactors = FALSE
    )
    structure(
      list(
        status = list(overall = "completed", completed_outcomes = c("y1", "y2")),
        estimates = est,
        metadata = list(
          estimation_mode = mode,
          policies = c("up", "high"),
          reference = if (identical(mode, "single_arm")) NA_character_ else "natural",
          outcomes = c("y1", "y2")
        ),
        diagnostics = list(
          per_policy = list(up = list(outcomes = c("y1", "y2")), high = list(outcomes = c("y1", "y2"))),
          support = data.frame(
            outcome = c("y1", "y2", "y1", "y2"),
            policy = c("up", "up", "high", "high"),
            max_unit_contrast_variance_share = c(0.18, 0.04, 0.25, 0.09),
            stringsAsFactors = FALSE
          )
        ),
        paths = list()
      ),
      class = "margotrs_fit"
    )
  }
  f_pair <- mk_fit_fixture("paired")
  f_sa <- mk_fit_fixture("single_arm")
  stopifnot(identical(plot(f_pair), f_pair))
  stopifnot(identical(plot(f_pair, policy = "up", sort = "estimate"), f_pair))
  stopifnot(identical(plot(f_pair, scale = "ratio", policy = "up"), f_pair))
  stopifnot(isTRUE(graphics::par("xlog")))
  stopifnot(identical(plot(f_pair, scale = "ratio", policy = "up", log = ""), f_pair))
  stopifnot(!isTRUE(graphics::par("xlog")))
  stopifnot(identical(plot(f_pair, scale = "ratio", policy = "up", xlim = c(0, 2)), f_pair))
  stopifnot(!isTRUE(graphics::par("xlog")))
  stopifnot(identical(plot(f_pair, scale = "policy_mean"), f_pair))
  stopifnot(identical(plot(f_sa), f_sa))

  # Verify multi-panel mfg is NOT clobbered by par() restoration
  op_mp <- graphics::par(mfrow = c(1L, 2L))
  on.exit(graphics::par(op_mp), add = TRUE)
  plot(f_pair, policy = "up")
  mfg_after_1 <- graphics::par("mfg")
  plot(f_sa)
  mfg_after_2 <- graphics::par("mfg")
  stopifnot(identical(mfg_after_1[1:2], c(1L, 1L)), identical(mfg_after_2[1:2], c(1L, 2L)))
  graphics::par(op_mp)

  mk_surv_fixture <- function(paired = TRUE, has_competing = FALSE, interval_status = "nominal", oor = FALSE) {
    ef <- if (has_competing) "event_free" else "survival"
    if (paired) {
      est <- data.frame(
        horizon = rep(1:3, 6L),
        policy = "shift",
        reference = "natural",
        estimand = rep(c(
          "cumulative_incidence_shifted", "cumulative_incidence_reference", "cumulative_incidence_difference",
          paste0(ef, "_shifted"), paste0(ef, "_reference"), paste0(ef, "_difference")
        ), each = 3L),
        estimate = c(
          if (oor) -0.03 else 0.08, 0.15, 0.22,
          0.10, 0.20, 0.30,
          -0.02, -0.05, -0.08,
          if (oor) 1.03 else 0.92, 0.85, 0.78,
          0.90, 0.80, 0.70,
          0.02, 0.05, 0.08
        ),
        projected = c(
          0.08, 0.15, 0.22,
          0.10, 0.20, 0.30,
          rep(NA_real_, 3L),
          0.92, 0.85, 0.78,
          0.90, 0.80, 0.70,
          rep(NA_real_, 3L)
        ),
        std_error = rep(0.02, 18L),
        se_scale = rep("identity", 18L),
        conf_level = rep(0.95, 18L),
        ci_low = c(
          if (oor) -0.07 else 0.04, 0.11, 0.18,
          0.06, 0.16, 0.26,
          -0.06, -0.09, -0.12,
          if (oor) 0.99 else 0.88, 0.81, 0.74,
          0.86, 0.76, 0.66,
          -0.02, 0.01, 0.04
        ),
        ci_high = c(
          if (oor) 0.01 else 0.12, 0.19, 0.26,
          0.14, 0.24, 0.34,
          0.02, -0.01, -0.04,
          if (oor) 1.07 else 0.96, 0.89, 0.82,
          0.94, 0.84, 0.74,
          0.06, 0.09, 0.12
        ),
        interval_status = rep(interval_status, 18L),
        out_of_range = rep(oor, 18L),
        stringsAsFactors = FALSE
      )
      rt <- data.frame(
        summary = c("rmtl_shifted", "rmtl_reference", "rmtl_difference",
                    if (!has_competing) c("rmst_shifted", "rmst_reference", "rmst_difference")),
        convention = "discrete_right_endpoint",
        policy = "shift",
        reference = "natural",
        estimate = c(0.45, 0.60, -0.15, if (!has_competing) c(2.55, 2.40, 0.15)),
        std_error = c(0.04, 0.04, 0.03, if (!has_competing) c(0.04, 0.04, 0.03)),
        se_scale = "identity",
        conf_level = 0.95,
        ci_low = c(0.37, 0.52, -0.21, if (!has_competing) c(2.47, 2.32, 0.09)),
        ci_high = c(0.53, 0.68, -0.09, if (!has_competing) c(2.63, 2.48, 0.21)),
        interval_status = interval_status,
        stringsAsFactors = FALSE
      )
    } else {
      est <- data.frame(
        horizon = rep(1:3, 2L),
        policy = "shift",
        reference = NA_character_,
        estimand = rep(c("cumulative_incidence", ef), each = 3L),
        estimate = c(0.08, 0.15, 0.22, 0.92, 0.85, 0.78),
        projected = c(0.08, 0.15, 0.22, 0.92, 0.85, 0.78),
        std_error = rep(0.02, 6L),
        se_scale = rep("identity", 6L),
        conf_level = rep(0.95, 6L),
        ci_low = c(0.04, 0.11, 0.18, 0.88, 0.81, 0.74),
        ci_high = c(0.12, 0.19, 0.26, 0.96, 0.89, 0.82),
        interval_status = rep(interval_status, 6L),
        out_of_range = rep(FALSE, 6L),
        stringsAsFactors = FALSE
      )
      rt <- data.frame(
        summary = c("rmtl", if (!has_competing) "rmst"),
        convention = "discrete_right_endpoint",
        policy = "shift",
        reference = NA_character_,
        estimate = c(0.45, if (!has_competing) 2.55),
        std_error = c(0.04, if (!has_competing) 0.04),
        se_scale = "identity",
        conf_level = 0.95,
        ci_low = c(0.37, if (!has_competing) 2.47),
        ci_high = c(0.53, if (!has_competing) 2.63),
        interval_status = interval_status,
        stringsAsFactors = FALSE
      )
    }
    structure(
      list(
        kind = "lmtp_survival",
        estimation_mode = if (paired) "survival_paired" else "survival_single_arm",
        has_competing = has_competing,
        horizons = 1:3,
        interval_widths = c(1.0, 1.0, 1.0),
        estimates = est,
        restricted_time = rt,
        diagnostics = list(
          interval_status = interval_status,
          trim_binding_warning = identical(interval_status, "approximate_binding_trim"),
          degraded_exposure_laws = list(),
          degraded_nuisance_laws = list()
        ),
        metadata = list(policy = "shift", reference = if (paired) "natural" else NA_character_)
      ),
      class = c("margotrs_lmtp_survival_fit", "margotrs_fit")
    )
  }
  sf_p <- mk_surv_fixture(TRUE, FALSE)
  sf_s <- mk_surv_fixture(FALSE, FALSE)
  sf_cr <- mk_surv_fixture(TRUE, TRUE)
  sf_approx <- mk_surv_fixture(TRUE, FALSE, interval_status = "approximate_binding_trim", oor = TRUE)
  sf_unavail <- mk_surv_fixture(TRUE, FALSE, interval_status = "unavailable")
  stopifnot(identical(plot(sf_p), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "survival"), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "survival", projected = TRUE), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "difference"), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "rmst"), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "rmst", show_ci = FALSE), sf_p))
  stopifnot(identical(plot(sf_p, estimand = "rmtl"), sf_p))
  stopifnot(identical(plot(sf_s, estimand = "cumulative_incidence"), sf_s))
  stopifnot(identical(plot(sf_s, estimand = "rmst"), sf_s))
  stopifnot(identical(plot(sf_cr, estimand = "event_free"), sf_cr))
  stopifnot(identical(plot(sf_cr, estimand = "rmtl"), sf_cr))
  stopifnot(identical(plot(sf_approx, estimand = "cumulative_incidence"), sf_approx))
  stopifnot(identical(plot(sf_unavail, estimand = "rmst"), sf_unavail))
  expect_error(plot(sf_cr, estimand = "survival"), "event_free")
  expect_error(plot(sf_cr, estimand = "rmst"), "rmtl")
  expect_error(plot(sf_s, estimand = "difference"), "paired")
  expect_error(plot(sf_p, estimand = "difference", projected = TRUE), "projected")

  # Offline tests for plot.margotrs_positivity()
  mk_pos_fixture <- function(occasions = 1:3, with_retention = TRUE, with_cluster = TRUE, blocked = FALSE) {
    n_occ <- length(occasions)
    sup <- data.frame(
      diagnostic = rep("policy", 2L * n_occ),
      policy_name = rep(c("shift_up", "shift_up2"), each = n_occ),
      occasion = rep(as.integer(occasions), 2L),
      exposure_ess_ratio = c(seq(0.85, 0.35, length.out = n_occ), seq(0.55, 0.08, length.out = n_occ)),
      exposure_cluster_ess_ratio = if (with_cluster) {
        c(seq(0.80, 0.30, length.out = n_occ), seq(0.50, 0.06, length.out = n_occ))
      } else {
        rep(NA_real_, 2L * n_occ)
      },
      retention_ess_ratio = if (with_retention) {
        c(seq(0.75, 0.25, length.out = n_occ), seq(0.45, 0.04, length.out = n_occ))
      } else {
        rep(NA_real_, 2L * n_occ)
      },
      retention_cluster_ess_ratio = if (with_retention && with_cluster) {
        c(seq(0.70, 0.20, length.out = n_occ), seq(0.40, 0.03, length.out = n_occ))
      } else {
        rep(NA_real_, 2L * n_occ)
      },
      stringsAsFactors = FALSE
    )
    pol_tab <- data.frame(
      policy_name = c("shift_up", "shift_up2"),
      policy_kind = c("shift", "shift"),
      blocking_reasons = c("", if (blocked) "zero_fitted_destination_mass" else ""),
      capped_ess = c(97.1, 10.6),
      paired_n_var = c(6.6, 2.8),
      paired_top_1pct_d2_share = c(0.544, 0.884),
      stringsAsFactors = FALSE
    )
    structure(
      list(
        policies = pol_tab,
        status = list(
          overall = "completed",
          blocking_policies = if (blocked) "shift_up2" else character(0)
        ),
        diagnostics = list(
          summary = data.frame(n_participants = 1200L, independent_units = 300L, occasions = n_occ),
          support = sup
        )
      ),
      class = "margotrs_positivity"
    )
  }
  pos_multi <- mk_pos_fixture(1:3, TRUE, TRUE, FALSE)
  pos_blk <- mk_pos_fixture(1:3, TRUE, TRUE, TRUE)
  pos_1w <- mk_pos_fixture(1L, FALSE, FALSE, FALSE)
  stopifnot(identical(plot(pos_multi), pos_multi))
  stopifnot(identical(plot(pos_multi, xlim = c(0.5, 3.5)), pos_multi))
  stopifnot(identical(plot(pos_multi, policy = "shift_up", show_retention = FALSE), pos_multi))
  stopifnot(identical(plot(pos_multi, metric = "cluster_ess_ratio"), pos_multi))
  stopifnot(identical(plot(pos_blk), pos_blk))
  stopifnot(identical(plot(pos_1w), pos_1w))
  pos_gt1 <- pos_multi
  pos_gt1$diagnostics$support$exposure_ess_ratio[[1L]] <- 1.25
  stopifnot(identical(plot(pos_gt1, policy = "shift_up"), pos_gt1))
  stopifnot(graphics::par("usr")[[4L]] > 1.4)
  # Device-measured legend headroom stays above y = 1.0 even with 4 policies on a compact 7x4 device
  local({
    grDevices::pdf(NULL, width = 7, height = 4)
    on.exit(grDevices::dev.off(), add = TRUE)
    pos_4 <- pos_multi
    s1 <- pos_4$diagnostics$support[pos_4$diagnostics$support$policy_name == "shift_up", , drop = FALSE]
    pos_4$policies <- pos_4$policies[rep(1L, 4L), , drop = FALSE]
    pos_4$policies$policy_name <- paste0("shift_", 1:4)
    pos_4$diagnostics$support <- do.call(rbind, lapply(pos_4$policies$policy_name, function(nm) {
      s1$policy_name <- nm
      s1
    }))
    stopifnot(identical(plot(pos_4), pos_4))
    leg4 <- graphics::legend("topleft", legend = pos_4$policies$policy_name, lwd = 1.6, pch = 21L, cex = 0.80, bty = "n", plot = FALSE)
    stopifnot(min(leg4$text$y) - graphics::strheight("M", cex = 0.80) / 2 > 1.0)
  })
  expect_error(plot(pos_1w, metric = "cluster_ess_ratio"), "no finite cluster_ess_ratio")
  expect_error(plot(pos_multi, policy = "missing_pol"), "policy not found")
  expect_error(plot(sf_p, estimand = "rmst", projected = TRUE), "projected")
  sf_noproj <- sf_p
  sf_noproj$estimates$projected <- NA_real_
  expect_error(plot(sf_noproj, estimand = "cumulative_incidence", projected = TRUE), "monotone_projection")
  stopifnot(identical(graphics::par("mfrow"), mfrow_before))
  stopifnot(all(abs(graphics::par("mar") - mar_before) < 1e-12))
}

test_install_engine <- function() {
  # Offline tests for margotrs_install_engine() helpers, SHA-256 verification, and guards
  detect_fn <- get(".margotrs_detect_target", envir = asNamespace("margotrs"))
  parse_fn <- get(".margotrs_parse_sha256sums", envir = asNamespace("margotrs"))
  sha_fn <- get(".margotrs_sha256_file", envir = asNamespace("margotrs"))
  stopifnot(
    identical(detect_fn("Darwin", "arm64", "unix")$target, "aarch64-apple-darwin"),
    identical(detect_fn("Darwin", "x86_64", "unix")$target, "x86_64-apple-darwin"),
    identical(detect_fn("Linux", "x86_64", "unix")$target, "x86_64-unknown-linux-gnu"),
    identical(detect_fn("Windows", "x86-64", "windows")$target, "x86_64-pc-windows-msvc")
  )
  expect_error(detect_fn("Linux", "riscv64", "unix"), "no prebuilt")
  tmp_f <- tempfile("margot-sha-")
  on.exit(unlink(tmp_f), add = TRUE)
  writeBin(charToRaw("abc"), tmp_f)
  got_sha <- sha_fn(tmp_f)
  exp_sha <- "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  stopifnot(identical(got_sha, exp_sha))
  sums_lines <- c(
    paste0(strrep("0", 64L), "  other-file.tar.gz"),
    paste0(toupper(exp_sha), "  margot-rs-v0.9.1-aarch64-apple-darwin.tar.gz")
  )
  stopifnot(identical(parse_fn(sums_lines, "margot-rs-v0.9.1-aarch64-apple-darwin.tar.gz"), exp_sha))
  expect_error(parse_fn(sums_lines, "missing.tar.gz"), "not found")
  expect_error(margotrs_install_engine(version = "../bad"), "invalid release version")
  expect_error(margotrs_install_engine(version = "v0.9.1\n"), "invalid release version")
  expect_error(margotrs_install_engine(repo = "not a repo"), "owner/name")
  expect_error(margotrs_install_engine(repo = "../margot-rs"), "owner/name")
  expect_error(margotrs_install_engine(repo = "go-bayes/.."), "owner/name")
  expect_error(margotrs_install_engine(repo = "./margot-rs"), "owner/name")
  expect_error(margotrs_install_engine(target = "bogus-target"), "target must be")
}

test_heterogeneity_v011_hardening <- function() {
  mk_sc <- function(ids, phi0, phi1, w, cl = NULL, outcome = "y",
                    outcome_kind = "continuous", policy = "shift", reference = "natural",
                    pol_def = NA_character_, ref_def = NA_character_,
                    surv_meta = NULL, trim = 1.0) {
    ord <- order(ids, method = "radix")
    ids <- as.character(ids[ord]); phi0 <- as.numeric(phi0[ord]); phi1 <- as.numeric(phi1[ord])
    w <- as.numeric(w[ord])
    su <- if (is.null(cl)) "participant" else "cluster"
    cl_u <- if (is.null(cl)) ids else as.character(cl[ord])
    ws <- (w / max(w)) / sum(w / max(w))
    ucl <- unique(cl_u); ci <- match(cl_u, ucl); g <- length(ucl)
    ms <- function(y) {
      pt <- sum(ws * y)
      tc <- if (g == length(y)) ws * (y - pt) else drop(rowsum(ws * (y - pt), ci, reorder = FALSE))
      list(pt = pt, se = if (g >= 2L) sqrt((g / (g - 1)) * sum(tc * tc)) else NA_real_)
    }
    ds <- phi1 - phi0; mc <- ms(ds); mp <- ms(phi1); mr <- ms(phi0)
    act <- cbind(control = phi0, treated = phi1); rownames(act) <- ids
    dd <- margotrs:::.margotrs_cohort_design_digest(ids, w, if (su == "cluster") cl_u else NULL)
    im <- list(
      trim = trim, trim_scope = if (trim < 1) "pooled_all" else "none",
      trim_binding_warning = FALSE, regularisation_status = if (trim < 1) "trimmed" else "untrimmed",
      engine_interval_status = "nominal", interval_unavailable_reasons = character(0),
      degraded_exposure_laws = 0L, degraded_nuisance_laws = 0L
    )
    margotrs:::.margotrs_new_scores(
      outcome, outcome_kind, "difference", policy, reference, NA_character_,
      ids, ds, act, c(control = reference, treated = policy), NULL,
      su, as.integer(g), mc$pt, mc$se, "engine", mp$pt, mp$se, mr$pt, mr$se,
      im, FALSE, paste0("coh_", ids[[1L]]), "fold_1", dd,
      NA_character_, NA_character_, "sig_1",
      policy_definition = pol_def, reference_definition = ref_def,
      survival_meta = surv_meta
    )
  }

  set.seed(1101L)
  n_cl <- 40L
  n <- n_cl * 3L
  cl <- rep(sprintf("c%03d", seq_len(n_cl)), each = 3L)
  ids <- sprintf("p%04d", seq_len(n))
  w <- stats::runif(n, 0.7, 1.5)
  x <- stats::rnorm(n)
  grp <- factor(rep(c("low", "mid", "high"), length.out = n), levels = c("low", "mid", "high"))
  # Harm outcome: treatment REDUCES risk most when x > 0 (S < 0)
  phi0 <- 0.30 + 0.05 * x + stats::rnorm(n, 0, 0.04)
  true_tau <- -0.04 - 0.06 * x - 0.03 * (grp == "high")
  phi1 <- phi0 + true_tau + stats::rnorm(n, 0, 0.03)
  df <- data.frame(
    id = ids, cl = cl, w = w, x = x, grp = grp,
    assign = as.integer(x > 0),
    pred_harm = true_tau + stats::rnorm(n, 0, 0.02),
    rank_hi = -true_tau + stats::rnorm(n, 0, 0.02),
    stringsAsFactors = FALSE
  )
  sc <- mk_sc(ids, phi0, phi1, w, cl = cl)

  # 1. Subgroup omnibus Wald chi2 test & top_leverage_units
  sg <- margotrs_subgroups(sc, df, group = "grp", id = "id", weight = "w", cluster = "cl")
  C_man <- cbind(-1, diag(2L))
  delta_m <- drop(C_man %*% sg$groups$estimate)
  V_m <- C_man %*% sg$vcov %*% t(C_man)
  chi2_man <- sum(delta_m * solve(V_m, delta_m))
  stopifnot(
    !is.null(sg$omnibus_test),
    identical(sg$omnibus_test$df, 2L),
    abs(sg$omnibus_test$statistic - chi2_man) < 1e-11,
    abs(sg$omnibus_test$p_value - stats::pchisq(chi2_man, df = 2L, lower.tail = FALSE)) < 1e-12,
    nrow(sg$top_leverage_units) > 0L,
    all(c("section", "target", "unit_id", "variance_share") %in% names(sg$top_leverage_units))
  )
  # Max leverage unit share for first group matches groups$max_unit_variance_share
  g1_lev <- sg$top_leverage_units[sg$top_leverage_units$section == "group" & sg$top_leverage_units$target == "low", , drop = FALSE]
  stopifnot(abs(g1_lev$variance_share[[1L]] - sg$groups$max_unit_variance_share[[1L]]) < 1e-13)
  # K = 2 omnibus statistic equals squared contrast z-statistic
  df$bin_g <- ifelse(df$assign == 1L, "treat_leaf", "ctrl_leaf")
  sg2 <- margotrs_subgroups(sc, df, group = "bin_g", id = "id", weight = "w", cluster = "cl")
  z2 <- sg2$contrasts$estimate[[1L]] / sg2$contrasts$std_error[[1L]]
  stopifnot(abs(sg2$omnibus_test$statistic - z2^2) < 1e-11)
  sg_txt <- paste(capture.output(print(sg)), collapse = "\n")
  stopifnot(grepl("omnibus test", sg_txt, fixed = TRUE))

  # 2. Policy value: direction = "lower", between_leaf_contrast, exact decomposition, honest print
  thr <- 0.02
  pv_lo <- margotrs_policy_value(sc, df, assign = "assign", threshold = thr,
                                 id = "id", weight = "w", cluster = "cl", direction = "lower")
  pv_hi <- margotrs_policy_value(sc, df, assign = "assign", threshold = thr,
                                 id = "id", weight = "w", cluster = "cl", direction = "higher")
  # Natural gross_value unchanged; net_value adds threshold cost on harm scale
  stopifnot(
    identical(pv_lo$metadata$direction, "lower"),
    max(abs(pv_lo$values$gross_value - pv_hi$values$gross_value)) < 1e-14,
    abs(pv_lo$values$net_value[[1L]] - (pv_lo$values$gross_value[[1L]] + pv_lo$values$treated_share[[1L]] * thr)) < 1e-14,
    pv_lo$reconciliation$decomposition_max_gap < 1e-13,
    abs(pv_lo$reconciliation$delta_ctrl_minus_delta_trt_gap) < 1e-13,
    # Harm reduction rule has positive gain over universal_control and positive between_leaf_contrast
    pv_lo$comparisons$estimate[[1L]] > 0,
    pv_lo$between_leaf_contrast$estimate[[1L]] > 0
  )
  # between_leaf_contrast matches margotrs_subgroups() 2-group contrast exactly (with sign flip for lower)
  sg_leaf_est <- sg2$groups$estimate[sg2$groups$group == "treat_leaf"] -
    sg2$groups$estimate[sg2$groups$group == "ctrl_leaf"]
  stopifnot(
    abs(pv_hi$between_leaf_contrast$estimate[[1L]] - sg_leaf_est) < 1e-13,
    abs(pv_lo$between_leaf_contrast$estimate[[1L]] - (-sg_leaf_est)) < 1e-13,
    abs(pv_hi$between_leaf_contrast$std_error[[1L]] - sg2$contrasts$std_error[[1L]]) < 1e-13,
    abs(pv_lo$between_leaf_contrast$std_error[[1L]] - sg2$contrasts$std_error[[1L]]) < 1e-13,
    nrow(pv_lo$top_leverage_units) > 0L
  )
  # Single-leaf rule yields unavailable between_leaf_contrast
  df$all_one <- 1L
  pv_one <- margotrs_policy_value(sc, df, assign = "all_one", id = "id", weight = "w", cluster = "cl")
  stopifnot(
    identical(pv_one$between_leaf_contrast$interval_status[[1L]], "unavailable"),
    identical(pv_one$between_leaf_contrast$unavailable_reasons[[1L]], "single_assigned_leaf")
  )
  # Honest print label: unverified omits "held-out" in header and flags between-leaf note
  pv_unv_lines <- capture.output(print(pv_lo))
  pv_unv_txt <- paste(pv_unv_lines, collapse = "\n")
  stopifnot(!grepl("held-out", pv_unv_lines[[1L]], fixed = TRUE),
            grepl("direction = lower", pv_unv_txt, fixed = TRUE),
            grepl("values on outcome scale", pv_unv_txt, fixed = TRUE),
            grepl("not verified held-out", pv_unv_txt, fixed = TRUE))

  # Build cluster-disjoint dev split for verified held-out checks & survival_meta guards
  dev_cl <- rep(sprintf("d%03d", seq_len(20L)), each = 3L)
  dev_ids <- sprintf("dp%04d", seq_len(60L))
  dev_w <- stats::runif(60L, 0.8, 1.3)
  dev_x <- stats::rnorm(60L)
  dev_phi0 <- 0.30 + 0.05 * dev_x + stats::rnorm(60L, 0, 0.04)
  dev_tau <- -0.04 - 0.06 * dev_x
  dev_phi1 <- dev_phi0 + dev_tau + stats::rnorm(60L, 0, 0.03)
  dev_df <- data.frame(
    id = dev_ids, cl = dev_cl, w = dev_w,
    pred_harm = dev_tau + stats::rnorm(60L, 0, 0.02),
    rank_hi = -dev_tau + stats::rnorm(60L, 0, 0.02),
    stringsAsFactors = FALSE
  )
  dev_sc <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl)
  pv_ver <- margotrs_policy_value(sc, df, assign = "assign", threshold = thr,
                                  id = "id", weight = "w", cluster = "cl",
                                  dev_scores = dev_sc, dev_data = dev_df,
                                  dev_id = "id", dev_weight = "w", dev_cluster = "cl",
                                  direction = "lower")
  stopifnot(identical(pv_ver$metadata$disjointness, "verified_ids_clusters"),
            grepl("held-out", paste(capture.output(print(pv_ver)), collapse = "\n"), fixed = TRUE))

  # 3. Targeting: direction = "lower" (outcome & rank), numeric cutpoints, dev_data message, honest print
  tg_lo_out <- margotrs_targeting(
    sc, df, score = "pred_harm", q = c(0.25, 0.5, 1.0),
    score_scale = "outcome", cutpoints = "development",
    id = "id", weight = "w", cluster = "cl",
    dev_scores = dev_sc, dev_data = dev_df,
    dev_id = "id", dev_weight = "w", dev_cluster = "cl",
    direction = "lower"
  )
  tg_hi_neg <- margotrs_targeting(
    mk_sc(ids, -phi0, -phi1, w, cl = cl),
    transform(df, pred_harm = -pred_harm),
    score = "pred_harm", q = c(0.25, 0.5, 1.0),
    score_scale = "outcome", cutpoints = "development",
    id = "id", weight = "w", cluster = "cl",
    dev_scores = mk_sc(dev_ids, -dev_phi0, -dev_phi1, dev_w, cl = dev_cl),
    dev_data = transform(dev_df, pred_harm = -pred_harm),
    dev_id = "id", dev_weight = "w", dev_cluster = "cl",
    direction = "higher"
  )
  stopifnot(
    identical(tg_lo_out$metadata$direction, "lower"),
    tg_lo_out$qini$estimate > 0,
    abs(tg_lo_out$qini$estimate - tg_hi_neg$qini$estimate) < 1e-13,
    abs(tg_lo_out$qini$std_error - tg_hi_neg$qini$std_error) < 1e-13,
    max(abs(tg_lo_out$toc$toc - tg_hi_neg$toc$toc), na.rm = TRUE) < 1e-13,
    abs(tg_lo_out$calibration$slope - tg_hi_neg$calibration$slope) < 1e-13,
    abs(tg_lo_out$mspe_reduction$estimate - tg_hi_neg$mspe_reduction$estimate) < 1e-13,
    # Cutpoints reported on raw outcome scale (non-decreasing, Inf for full cohort)
    tg_lo_out$toc$cutpoint[[1L]] <= tg_lo_out$toc$cutpoint[[2L]],
    is.infinite(tg_lo_out$toc$cutpoint[[3L]]) && tg_lo_out$toc$cutpoint[[3L]] > 0,
    nrow(tg_lo_out$top_leverage_units) > 0L
  )
  # Numeric cutpoints on raw outcome scale under direction = "lower", score_scale = "outcome"
  tg_lo_num <- margotrs_targeting(
    sc, df, score = "pred_harm", q = c(0.3, 0.7, 1.0),
    score_scale = "outcome", cutpoints = c(-0.08, -0.02, Inf),
    id = "id", weight = "w", cluster = "cl", direction = "lower"
  )
  stopifnot(identical(tg_lo_num$toc$cutpoint, c(-0.08, -0.02, Inf)),
            tg_lo_num$toc$toc[[1L]] > 0)
  expect_error(
    margotrs_targeting(sc, df, score = "pred_harm", q = c(0.3, 0.7),
                       score_scale = "outcome", cutpoints = c(-0.02, -0.08),
                       id = "id", weight = "w", cluster = "cl", direction = "lower"),
    "non-decreasing"
  )
  # Rank scale with direction = "lower": higher rank_hi = higher priority, positive Qini for harm reduction
  tg_lo_rank <- margotrs_targeting(
    sc, df, score = "rank_hi", q = c(0.25, 0.5, 1.0),
    score_scale = "rank", id = "id", weight = "w", cluster = "cl", direction = "lower"
  )
  stopifnot(tg_lo_rank$qini$estimate > 0, tg_lo_rank$calibration$slope > 0)
  # Message when dev_data supplied with cutpoints = NULL
  got_msg <- FALSE
  withCallingHandlers(
    margotrs_targeting(sc, df, score = "pred_harm", id = "id", weight = "w", cluster = "cl",
                       dev_scores = dev_sc, dev_data = dev_df,
                       dev_id = "id", dev_weight = "w", dev_cluster = "cl"),
    message = function(m) {
      if (grepl("cutpoints = 'development'", conditionMessage(m), fixed = TRUE)) got_msg <<- TRUE
      invokeRestart("muffleMessage")
    }
  )
  stopifnot(got_msg)
  # Honest print header for targeting
  stopifnot(
    !grepl("held-out", paste(capture.output(print(tg_lo_num)), collapse = "\n"), fixed = TRUE),
    grepl("held-out", paste(capture.output(print(tg_lo_out)), collapse = "\n"), fixed = TRUE)
  )

  # 4. survival_meta validation in dev_scores & legacy policy_descriptions fallback
  sm_a <- list(estimand = "rmst", horizon = NA_integer_, horizons = 1:3, interval_widths = c(1, 1, 1), has_competing = FALSE)
  sm_b <- list(estimand = "rmst", horizon = NA_integer_, horizons = 1:3, interval_widths = c(1, 2, 1), has_competing = FALSE)
  sm_c <- list(estimand = "survival", horizon = 3L, horizons = NULL, interval_widths = NULL, has_competing = FALSE)
  sc_surv_e <- mk_sc(ids, phi0, phi1, w, cl = cl, outcome = "rmst", surv_meta = sm_a)
  sc_surv_d_ok <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl, outcome = "rmst", surv_meta = sm_a)
  sc_surv_d_iw <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl, outcome = "rmst", surv_meta = sm_b)
  sc_surv_d_es <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl, outcome = "rmst", surv_meta = sm_c)
  sc_nonsurv_d <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl, outcome = "rmst", surv_meta = NULL)
  pv_surv_ok <- margotrs_policy_value(sc_surv_e, df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                                      dev_scores = sc_surv_d_ok, dev_data = dev_df,
                                      dev_id = "id", dev_weight = "w", dev_cluster = "cl")
  stopifnot(identical(pv_surv_ok$metadata$disjointness, "verified_ids_clusters"))
  expect_error(
    margotrs_policy_value(sc_surv_e, df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                          dev_scores = sc_surv_d_iw, dev_data = dev_df,
                          dev_id = "id", dev_weight = "w", dev_cluster = "cl"),
    "interval_widths"
  )
  # Tiny mismatched interval_widths (e.g. 1e-15 vs 1e-13) are also rejected exactly
  sm_tiny_a <- list(estimand = "rmtl", horizon = NA_integer_, horizons = 1L, interval_widths = 1e-15, has_competing = FALSE)
  sm_tiny_b <- list(estimand = "rmtl", horizon = NA_integer_, horizons = 1L, interval_widths = 1e-13, has_competing = FALSE)
  expect_error(
    margotrs_policy_value(mk_sc(ids, phi0, phi1, w, cl = cl, outcome = "rmtl", surv_meta = sm_tiny_a),
                          df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                          dev_scores = mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, cl = dev_cl, outcome = "rmtl", surv_meta = sm_tiny_b),
                          dev_data = dev_df, dev_id = "id", dev_weight = "w", dev_cluster = "cl"),
    "interval_widths"
  )
  expect_error(
    margotrs_policy_value(sc_surv_e, df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                          dev_scores = sc_surv_d_es, dev_data = dev_df,
                          dev_id = "id", dev_weight = "w", dev_cluster = "cl"),
    "survival estimand"
  )
  expect_error(
    margotrs_policy_value(sc_surv_e, df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                          dev_scores = sc_nonsurv_d, dev_data = dev_df,
                          dev_id = "id", dev_weight = "w", dev_cluster = "cl"),
    "both be survival scores"
  )
  # Legacy survival policy_descriptions always falls back to NA_character_ (no false JSON mismatch)
  spdef <- get(".margotrs_survival_policy_def", envir = asNamespace("margotrs"))
  fake_legacy_fit <- list(metadata = list())
  fake_proj <- list(policy_descriptions = list(shift = "streamed_continuous_policy(cohort_digest=abc123, n=500)",
                                               policy = "static(1)"))
  stopifnot(is.na(spdef(fake_legacy_fit, fake_proj, "shift")),
            is.na(spdef(fake_legacy_fit, fake_proj, "policy")))
  fake_new_fit <- list(metadata = list(policy_definition = "{\"type\":\"shift\",\"delta\":1}"))
  stopifnot(identical(spdef(fake_new_fit, fake_proj, "shift"), "{\"type\":\"shift\",\"delta\":1}"))

  # 5b. Inference and leverage edge-case regression tests:
  # (a) omnibus cancellation under perfectly correlated cluster-level subgroup scores
  g_can <- 31L
  cl_can <- rep(sprintf("k%02d", seq_len(g_can)), each = 2L)
  id_can <- sprintf("u%03d", seq_len(2L * g_can))
  grp_can <- rep(c("a", "b"), times = g_can)
  j_idx <- rep(seq_len(g_can), each = 2L)
  s_can <- j_idx + ifelse(grp_can == "b", 1.0, 0.0)
  sc_can <- mk_sc(id_can, rep(0.0, length(id_can)), s_can, rep(1.0, length(id_can)), cl = cl_can)
  df_can <- data.frame(id = id_can, cl = cl_can, grp = grp_can, stringsAsFactors = FALSE)
  sg_can <- margotrs_subgroups(sc_can, df_can, group = "grp", id = "id", cluster = "cl")
  stopifnot(
    identical(sg_can$contrasts$interval_status[[1L]], "unavailable"),
    identical(sg_can$omnibus_test$status, "unavailable"),
    identical(sg_can$omnibus_test$unavailable_reasons, "singular_restriction_covariance"),
    is.na(sg_can$omnibus_test$statistic)
  )

  # (a2) omnibus zero guard is translation-invariant under tiny non-zero contrast SE
  d_tr <- data.frame(id = sprintf("t%04d", seq_len(512L)), grp = rep(c("a", "b"), each = 256L), stringsAsFactors = FALSE)
  y_tr <- 1.0 + rep(c(-1.0, 1.0), 256L) * 2^-36 + (d_tr$grp == "b") * 2^-40
  sc_tr_inv <- mk_sc(d_tr$id, rep(0.0, 512L), y_tr, rep(1.0, 512L), cl = NULL)
  sg_tr_inv <- margotrs_subgroups(sc_tr_inv, d_tr, group = "grp", id = "id")
  stopifnot(
    identical(sg_tr_inv$omnibus_test$status, "nominal_fitted_score"),
    is.finite(sg_tr_inv$omnibus_test$statistic)
  )

  # (b) Qini top_leverage_units attributes exact planted outlier (unclustered + clustered)
  df_out <- df
  phi1_out <- phi1
  # Plant a huge score spike in participant p0030 (cluster c010), which is NOT first in score sort order
  hit_row <- which(df_out$id == "p0030")
  hit_cl <- df_out$cl[[hit_row]]
  phi1_out[[hit_row]] <- phi1_out[[hit_row]] + 50.0
  sc_out_cl <- mk_sc(ids, phi0, phi1_out, w, cl = cl)
  tg_out_cl <- margotrs_targeting(sc_out_cl, df_out, score = "pred_harm", id = "id", weight = "w", cluster = "cl")
  q_top_cl <- tg_out_cl$top_leverage_units[tg_out_cl$top_leverage_units$section == "qini", , drop = FALSE]
  c_top_cl <- tg_out_cl$top_leverage_units[tg_out_cl$top_leverage_units$section == "calibration", , drop = FALSE]
  stopifnot(identical(q_top_cl$unit_id[[1L]], hit_cl), identical(c_top_cl$unit_id[[1L]], hit_cl))
  sc_out_id <- mk_sc(ids, phi0, phi1_out, w, cl = NULL)
  tg_out_id <- margotrs_targeting(sc_out_id, df_out, score = "pred_harm", id = "id", weight = "w")
  q_top_id <- tg_out_id$top_leverage_units[tg_out_id$top_leverage_units$section == "qini", , drop = FALSE]
  stopifnot(identical(q_top_id$unit_id[[1L]], "p0030"))

  # (c) constant B = 0.1 with random weights yields exact 0 TOC & Qini and unavailable interval
  sc_c01 <- mk_sc(ids, rep(0.0, n), rep(0.1, n), w, cl = cl)
  tg_c01 <- margotrs_targeting(sc_c01, df, score = "pred_harm", q = c(0.5, 1.0),
                               cutpoints = c(-0.04, -Inf), id = "id", weight = "w", cluster = "cl")
  stopifnot(
    tg_c01$toc$toc[[1L]] == 0,
    tg_c01$toc$qini_ordinate[[1L]] == 0,
    identical(tg_c01$toc$toc_interval_status[[1L]], "unavailable"),
    identical(tg_c01$toc$qini_interval_status[[1L]], "unavailable"),
    is.na(tg_c01$toc$qini_ci_low[[1L]])
  )

  # (d) balanced binary indicator S == score -> valid TOC CI, unavailable zero-SE Qini CI
  id8 <- sprintf("e%02d", 1:8)
  b8 <- c(0, 0, 0, 0, 1, 1, 1, 1)
  sc8 <- mk_sc(id8, rep(0.0, 8L), b8, rep(1.0, 8L), cl = NULL)
  df8 <- data.frame(id = id8, s = b8, stringsAsFactors = FALSE)
  tg8 <- margotrs_targeting(sc8, df8, score = "s", q = c(0.5, 1.0), cutpoints = c(1.0, -Inf), id = "id")
  stopifnot(
    !identical(tg8$toc$toc_interval_status[[1L]], "unavailable"),
    is.finite(tg8$toc$toc_ci_low[[1L]]) && is.finite(tg8$toc$toc_ci_high[[1L]]),
    identical(tg8$toc$qini_interval_status[[1L]], "unavailable"),
    identical(tg8$toc$qini_unavailable_reasons[[1L]], "zero_standard_error"),
    is.na(tg8$toc$qini_ci_low[[1L]])
  )

  # (e) complete-case marginal_leverage under na_action = "omit" excludes dropped outlier cluster
  phi1_drop <- phi1
  phi1_drop[[1L]] <- phi1_drop[[1L]] + 500.0   # row 1 is in cluster c001, dropped by df_na
  sc_drop <- mk_sc(ids, phi0, phi1_drop, w, cl = cl)
  df_na_chk <- df; df_na_chk$pred_harm[1:6] <- NA_real_
  tg_drop_omit <- margotrs_targeting(sc_drop, df_na_chk, score = "pred_harm",
                                     id = "id", weight = "w", cluster = "cl", na_action = "omit")
  stopifnot(tg_drop_omit$marginal_leverage$max_unit_variance_share < 0.25)

  # 5. zero-SE pointwise intervals become unavailable with NA CI/p-value (never degenerate [x, x])
  sc_const <- mk_sc(ids, rep(1.0, n), rep(1.5, n), w, cl = cl)
  sc_zero_s <- mk_sc(ids, rep(1.0, n), rep(1.0, n), w, cl = cl)
  sg_zero <- margotrs_subgroups(sc_const, df, group = "grp", id = "id", weight = "w", cluster = "cl")
  cv_zero <- margotrs_curve(sc_const, df, modifier = "x", at = c(-1, 0, 1), id = "id", weight = "w", cluster = "cl")
  pv_zero <- margotrs_policy_value(sc_const, df, assign = "assign", id = "id", weight = "w", cluster = "cl")
  pv_zero_all <- margotrs_policy_value(sc_zero_s, df, assign = "assign", id = "id", weight = "w", cluster = "cl")
  tg_zero <- margotrs_targeting(sc_const, df, score = "pred_harm", q = c(0.5, 1.0),
                                cutpoints = c(-0.05, -Inf), id = "id", weight = "w", cluster = "cl")
  stopifnot(
    all(sg_zero$groups$std_error == 0),
    all(sg_zero$groups$interval_status == "unavailable"),
    all(grepl("zero_standard_error", sg_zero$groups$unavailable_reasons, fixed = TRUE)),
    all(is.na(sg_zero$groups$ci_low) & is.na(sg_zero$groups$ci_high) & is.na(sg_zero$groups$p_value)),
    all(cv_zero$grid$interval_status == "unavailable"),
    all(is.na(cv_zero$grid$ci_low) & is.na(cv_zero$grid$p_value)),
    # Constant universal arms and between_leaf_contrast have zero SE; rule has genuine assign variance
    all(pv_zero$values$interval_status[2:3] == "unavailable"),
    identical(pv_zero$between_leaf_contrast$interval_status[[1L]], "unavailable"),
    is.na(pv_zero$between_leaf_contrast$p_value[[1L]]),
    # When S == 0 and phi0 == 1 everywhere, all policy values and gains have zero SE
    all(pv_zero_all$values$interval_status == "unavailable"),
    all(pv_zero_all$comparisons$interval_status == "unavailable"),
    identical(tg_zero$qini$interval_status[[1L]], "unavailable"),
    identical(tg_zero$calibration$interval_status[[1L]], "unavailable"),
    is.na(tg_zero$calibration$p_value_one[[1L]]),
    identical(tg_zero$toc$interval_status[[1L]], "unavailable")
  )

  # 6. na_action = "omit" in margotrs_curve() and margotrs_targeting()
  df_na <- df
  df_na$x[1:6] <- NA_real_         # drops 2 full clusters (c001, c002)
  df_na$pred_harm[1:6] <- NA_real_
  expect_error(
    margotrs_curve(sc, df_na, modifier = "x", at = c(-1, 0, 1), id = "id", weight = "w", cluster = "cl"),
    "na_action = 'omit'"
  )
  expect_error(
    margotrs_targeting(sc, df_na, score = "pred_harm", id = "id", weight = "w", cluster = "cl"),
    "na_action = 'omit'"
  )
  cv_omit <- margotrs_curve(sc, df_na, modifier = "x", at = c(-1, 0, 1),
                            id = "id", weight = "w", cluster = "cl", na_action = "omit")
  tg_omit <- margotrs_targeting(sc, df_na, score = "pred_harm",
                                id = "id", weight = "w", cluster = "cl",
                                direction = "lower", na_action = "omit")
  stopifnot(
    identical(cv_omit$reconciliation$n_participants, n),
    identical(cv_omit$reconciliation$n_complete, n - 6L),
    identical(cv_omit$reconciliation$independent_units, n_cl),
    identical(cv_omit$reconciliation$complete_units, n_cl - 2L),
    identical(cv_omit$reconciliation$missing_modifier_n, 6L),
    all(is.finite(cv_omit$grid$estimate)),
    identical(tg_omit$reconciliation$n_complete, n - 6L),
    identical(tg_omit$reconciliation$complete_units, n_cl - 2L),
    identical(tg_omit$reconciliation$missing_score_n, 6L),
    is.finite(tg_omit$qini$estimate),
    nrow(cv_omit$top_leverage_units) > 0L
  )
  # NaN / Inf still rejected even under na_action = "omit"
  df_inf <- df; df_inf$x[[1L]] <- Inf; df_inf$pred_harm[[1L]] <- NaN
  expect_error(
    margotrs_curve(sc, df_inf, modifier = "x", at = c(-1, 0, 1),
                   id = "id", weight = "w", cluster = "cl", na_action = "omit"),
    "NaN or infinite"
  )
  expect_error(
    margotrs_targeting(sc, df_inf, score = "pred_harm",
                       id = "id", weight = "w", cluster = "cl", na_action = "omit"),
    "NaN or infinite"
  )

  # 7. Plots render cleanly for approximate_* status and direction = "lower"
  sc_trim <- mk_sc(ids, phi0, phi1, w, cl = cl, trim = 0.99)
  sg_tr <- margotrs_subgroups(sc_trim, df, group = "grp", id = "id", weight = "w", cluster = "cl", allow_trimmed = TRUE)
  cv_tr <- margotrs_curve(sc_trim, df, modifier = "x", at = c(-1, 0, 1), id = "id", weight = "w", cluster = "cl", allow_trimmed = TRUE)
  pv_tr <- margotrs_policy_value(sc_trim, df, assign = "assign", id = "id", weight = "w", cluster = "cl",
                                 allow_trimmed = TRUE, direction = "lower")
  tg_tr <- margotrs_targeting(sc_trim, df, score = "pred_harm", q = c(0.3, 0.7, 1.0),
                              cutpoints = c(-0.08, -0.02, Inf), id = "id", weight = "w", cluster = "cl",
                              allow_trimmed = TRUE, direction = "lower")
  pdf_tmp <- tempfile("margotrs-v011-plots-", fileext = ".pdf")
  grDevices::pdf(pdf_tmp)
  on.exit({ grDevices::dev.off(); unlink(pdf_tmp) }, add = TRUE)
  stopifnot(
    identical(plot(sg_tr), sg_tr),
    identical(plot(cv_tr), cv_tr),
    identical(plot(cv_omit), cv_omit),
    identical(plot(pv_tr), pv_tr),
    identical(plot(tg_tr), tg_tr)
  )
}

test_policy_tree_evaluate_and_plots <- function() {
  set.seed(1201L)
  n <- 180L
  cl <- sprintf("c%03d", rep(seq_len(60L), each = 3L))
  ids <- sprintf("p%04d", seq_len(n))
  w <- exp(0.1 * stats::rnorm(n))
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  x3 <- stats::rnorm(n)
  tau <- ifelse(x1 > 0 & x2 > -0.2, 0.5, ifelse(x1 <= 0 & x3 < -0.2, 0.3, -0.2))
  phi0 <- 0.3 + stats::rnorm(n, 0, 0.4)
  phi1 <- phi0 + tau + stats::rnorm(n, 0, 0.4)
  df <- data.frame(id = ids, cl = cl, w = w, x1 = x1, x2 = x2, x3 = x3, stringsAsFactors = FALSE)

  dev_ids <- sprintf("d%04d", seq_len(90L))
  dev_cl <- sprintf("dc%03d", rep(seq_len(30L), each = 3L))
  dev_w <- rep(1.0, 90L)
  dev_phi0 <- stats::rnorm(90L, 0, 0.4)
  dev_phi1 <- dev_phi0 + 0.1 + stats::rnorm(90L, 0, 0.4)
  dev_df <- data.frame(id = dev_ids, cl = dev_cl, w = dev_w, stringsAsFactors = FALSE)

  mk_sc <- function(ids_, p0, p1, w_, cl_, policy = "shift_up", reference = "natural", trim = 1.0) {
    ord <- order(ids_, method = "radix")
    ids_ <- as.character(ids_[ord]); p0 <- as.numeric(p0[ord]); p1 <- as.numeric(p1[ord])
    w_ <- as.numeric(w_[ord]); cl_u <- as.character(cl_[ord])
    ws <- (w_ / max(w_)) / sum(w_ / max(w_))
    ucl <- unique(cl_u); ci <- match(cl_u, ucl); g <- length(ucl)
    ms <- function(y) {
      pt <- sum(ws * y)
      tc <- drop(rowsum(ws * (y - pt), ci, reorder = FALSE))
      list(pt = pt, se = sqrt((g / (g - 1)) * sum(tc * tc)))
    }
    ds <- p1 - p0; mc <- ms(ds); mp <- ms(p1); mr <- ms(p0)
    act <- cbind(control = p0, treated = p1); rownames(act) <- ids_
    dd <- margotrs:::.margotrs_cohort_design_digest(ids_, w_, cl_u)
    im <- list(
      trim = trim, trim_scope = if (trim < 1) "pooled_all" else "none",
      trim_binding_warning = FALSE, regularisation_status = if (trim < 1) "trimmed" else "untrimmed",
      engine_interval_status = "nominal", interval_unavailable_reasons = character(0),
      degraded_exposure_laws = 0L, degraded_nuisance_laws = 0L
    )
    margotrs:::.margotrs_new_scores(
      outcome = "y", outcome_kind = "continuous", estimand = "difference",
      policy = policy, reference = reference, arm_selected = NULL,
      id = ids_, score = ds, action_scores = act,
      action_labels = c(control = reference, treated = policy),
      outer_membership = NULL, sampling_unit = "cluster", independent_units = as.integer(g),
      marginal_point = mc$pt, marginal_se = mc$se, marginal_source = "paired_report",
      policy_point = mp$pt, policy_se = mp$se, reference_point = mr$pt, reference_se = mr$se,
      imeta = im, is_partial = FALSE, cohort_digest = NA_character_,
      fold_digest = NA_character_, cohort_design_digest = dd,
      report = NA_character_, reference_report = NA_character_, fit_signature = NA_character_,
      policy_definition = "{\"type\":\"shift\"}", reference_definition = "{\"type\":\"natural\"}",
      survival_meta = NULL
    )
  }

  sc <- mk_sc(ids, phi0, phi1, w, cl)
  sc_dev <- mk_sc(dev_ids, dev_phi0, dev_phi1, dev_w, dev_cl)

  # 1. Exact <= vs > boundary routing & depth-1 evaluation
  t_d1 <- list(
    nodes = list(
      list(is_leaf = FALSE, split_variable = 1L, split_value = df$x1[[10L]], left_child = 2L, right_child = 3L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = TRUE, action = 2L)
    ),
    columns = c("x1", "x2"),
    action.names = c("natural", "shift_up")
  )
  parsed1 <- margotrs:::.margotrs_parse_policy_tree(t_d1)
  rt1 <- margotrs:::.margotrs_route_policy_tree(parsed1, df)
  stopifnot(identical(rt1$action[[10L]], "natural"))  # exact equality x == split_value routes left!

  ev1 <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl",
                                dev_scores = sc_dev, dev_data = dev_df)
  stopifnot(
    inherits(ev1, "margotrs_tree_eval"),
    identical(ev1$metadata$disjointness, "verified_ids_clusters"),
    isTRUE(ev1$metadata$held_out_verified),
    nrow(ev1$leaves) == 2L,
    abs(sum(ev1$leaves$weighted_share) - 1.0) < 1e-12,
    grepl("held-out policy tree", paste(capture.output(print(ev1)), collapse = "\n"), fixed = TRUE)
  )

  # 2. Unverified split omits "held-out" header
  ev1_unv <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl")
  stopifnot(
    !isTRUE(ev1_unv$metadata$held_out_verified),
    !grepl("held-out", paste(capture.output(print(ev1_unv)), collapse = "\n"), fixed = TRUE)
  )

  # 3. Depth-0 tree (single occupied leaf fallback)
  t_d0 <- list(
    nodes = list(list(is_leaf = TRUE, action = 2L)),
    columns = "x1",
    action.names = c("natural", "shift_up")
  )
  ev0 <- margotrs_tree_evaluate(sc, t_d0, df, id = "id", weight = "w", cluster = "cl")
  stopifnot(
    nrow(ev0$leaves) == 1L,
    ev0$leaves$n[[1L]] == n,
    is.null(ev0$subgroups),
    is.na(ev0$leaves$band_low[[1L]]),
    identical(ev0$metadata$band_scope, "none"),
    abs(ev0$leaves$estimate[[1L]] - sc$marginal_point) < 1e-10
  )

  # 4. Asymmetric depth-2 tree with an empty leaf retained cleanly
  t_asym_empty <- list(
    nodes = list(
      list(is_leaf = FALSE, split_variable = 1L, split_value = 999.0, left_child = 2L, right_child = 3L),
      list(is_leaf = FALSE, split_variable = 2L, split_value = 0.0, left_child = 4L, right_child = 5L),
      list(is_leaf = TRUE, action = 2L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = TRUE, action = 2L)
    ),
    columns = c("x1", "x2"),
    action.names = c("natural", "shift_up")
  )
  ev_ae <- margotrs_tree_evaluate(sc, t_asym_empty, df, id = "id", weight = "w", cluster = "cl")
  stopifnot(
    nrow(ev_ae$leaves) == 3L,
    ev_ae$leaves$n[[3L]] == 0L,
    identical(ev_ae$leaves$interval_status[[3L]], "unavailable"),
    identical(ev_ae$leaves$unavailable_reasons[[3L]], "empty_leaf"),
    identical(ev_ae$metadata$band_scope, "active_leaves_only"),
    is.finite(ev_ae$metadata$band_critical_value) && ev_ae$metadata$band_critical_value > 1.96
  )

  # 4b. Band critical value, custom conf_level = 0.90, and unavailable CI caption (not "no disagreement")
  ev_90 <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl", conf_level = 0.90)
  stopifnot(
    identical(ev_90$metadata$band_scope, "all_leaves"),
    is.finite(ev_90$metadata$band_critical_value),
    all(ev_90$leaves$conf_level == 0.90)
  )
  ev_unav <- ev1
  ev_unav$policy_value$comparisons$ci_low <- NA_real_
  ev_unav$policy_value$comparisons$ci_high <- NA_real_
  ev_unav$policy_value$comparisons$unavailable_reasons <- "engine_interval_unavailable"
  sub_unav <- margotrs:::.margotrs_tree_subtitle_lines(ev_unav, digits = 3L)
  stopifnot(
    grepl("CI unavailable", sub_unav[[2L]], fixed = TRUE),
    !grepl("no disagreement", sub_unav[[2L]], fixed = TRUE)
  )

  # 5. Integer action.names requires explicit treated_action (prevents silent inversion)
  t_int_act <- t_d1
  t_int_act$action.names <- c(1L, 2L)
  expect_error(
    margotrs_tree_evaluate(sc, t_int_act, df, id = "id", weight = "w", cluster = "cl"),
    "treated_action"
  )
  ev_int <- margotrs_tree_evaluate(sc, t_int_act, df, id = "id", weight = "w", cluster = "cl",
                                   treated_action = 2L)
  stopifnot(identical(ev_int$metadata$treated_action, "2"))

  # 6. direction = "lower", signed/negative thresholds, and threshold_source forwarding
  ev_low <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl",
                                   direction = "lower", threshold = 0.05,
                                   threshold_source = "development_ate")
  stopifnot(
    identical(ev_low$metadata$direction, "lower"),
    identical(ev_low$metadata$threshold_source, "development_ate"),
    identical(ev_low$policy_value$metadata$threshold_source, "development_ate"),
    abs(ev_low$metadata$decision_boundary - (-0.05)) < 1e-12,
    all.equal(ev_low$leaves$estimate, ev1$leaves$estimate, tolerance = 1e-12) == TRUE
  )
  ev_neg_hi <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl",
                                      direction = "higher", threshold = -0.10,
                                      threshold_source = "harm_withholding")
  ev_neg_lo <- margotrs_tree_evaluate(sc, t_d1, df, id = "id", weight = "w", cluster = "cl",
                                      direction = "lower", threshold = -0.10)
  sub_neg <- margotrs:::.margotrs_tree_subtitle_lines(ev_neg_hi, digits = 2L)
  stopifnot(
    abs(ev_neg_hi$metadata$decision_boundary - (-0.10)) < 1e-12,
    abs(ev_neg_lo$metadata$decision_boundary - 0.10) < 1e-12,
    identical(ev_neg_hi$metadata$threshold_source, "harm_withholding"),
    identical(ev_neg_lo$metadata$threshold_source, "fixed"),
    grepl("threshold = -0.10", sub_neg[[2L]], fixed = TRUE)
  )
  # positional compatibility: 13th positional argument remains direction, not threshold_source
  ev_pos_lo <- margotrs_tree_evaluate(
    sc, t_d1, df, "id", "w", "cl", NULL, NULL, "id", "w", "cl", 0.05, "lower"
  )
  stopifnot(
    identical(ev_pos_lo$metadata$direction, "lower"),
    identical(ev_pos_lo$metadata$threshold_source, "fixed"),
    abs(ev_pos_lo$metadata$decision_boundary - (-0.05)) < 1e-12
  )

  # 7. Depth-2 3-variable tree + parity with policytree::predict() when installed
  t_3v <- list(
    nodes = list(
      list(is_leaf = FALSE, split_variable = 1L, split_value = 0.0, left_child = 2L, right_child = 3L),
      list(is_leaf = FALSE, split_variable = 3L, split_value = -0.2, left_child = 4L, right_child = 5L),
      list(is_leaf = FALSE, split_variable = 2L, split_value = -0.2, left_child = 6L, right_child = 7L),
      list(is_leaf = TRUE, action = 2L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = TRUE, action = 2L)
    ),
    columns = c("x1", "x2", "x3"),
    action.names = c("natural", "shift_up")
  )
  ev_3v <- margotrs_tree_evaluate(sc, t_3v, df, id = "id", weight = "w", cluster = "cl")
  stopifnot(identical(ev_3v$metadata$split_vars, c("x1", "x3", "x2")))

  # Small-scale (risk-difference) scores render cleanly without padding squash
  sc_small <- mk_sc(ids, phi0 * 0.02, phi1 * 0.02, w, cl)
  ev_small <- margotrs_tree_evaluate(sc_small, t_d1, df, id = "id", weight = "w", cluster = "cl")

  # 8. Validation errors (depth > 2, >2 actions, missing/non-finite covariate, cycle)
  t_d3 <- list(
    nodes = list(
      list(is_leaf = FALSE, split_variable = 1L, split_value = 0, left_child = 2L, right_child = 3L),
      list(is_leaf = FALSE, split_variable = 1L, split_value = -1, left_child = 4L, right_child = 5L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = FALSE, split_variable = 2L, split_value = 0, left_child = 6L, right_child = 7L),
      list(is_leaf = TRUE, action = 2L),
      list(is_leaf = TRUE, action = 1L),
      list(is_leaf = TRUE, action = 2L)
    ),
    columns = c("x1", "x2"),
    action.names = c("natural", "shift_up")
  )
  expect_error(margotrs_tree_evaluate(sc, t_d3, df, id = "id", weight = "w", cluster = "cl"), "up to depth 2")
  t_3act <- t_d1; t_3act$action.names <- c("natural", "shift_up", "other")
  expect_error(margotrs_tree_evaluate(sc, t_3act, df, id = "id", weight = "w", cluster = "cl"), "2-action")
  df_na <- df; df_na$x1[[5L]] <- NA_real_
  expect_error(margotrs_tree_evaluate(sc, t_d1, df_na, id = "id", weight = "w", cluster = "cl"), "missing or non-finite")
  t_cyc <- t_d1; t_cyc$nodes[[1L]]$left_child <- 1L
  expect_error(margotrs_tree_evaluate(sc, t_cyc, df, id = "id", weight = "w", cluster = "cl"), "cycle")

  # 9. Monochrome Tufte plots render cleanly across all geometries + rules-only + narrow width
  pdf_tmp <- tempfile("margotrs-policy-tree-", fileext = ".pdf")
  grDevices::pdf(pdf_tmp, width = 7.4, height = 4.5)
  on.exit({ grDevices::dev.off(); unlink(pdf_tmp) }, add = TRUE)
  stopifnot(
    identical(plot(ev1, type = "tree"), ev1),
    identical(plot(ev1, type = "partition"), ev1),
    identical(plot(ev1, type = "both"), ev1),
    identical(plot(ev0, type = "tree"), ev0),
    identical(plot(ev_ae, type = "tree"), ev_ae),
    identical(plot(ev_ae, type = "partition", show_points = "binned"), ev_ae),
    identical(plot(ev_ae, type = "partition", show_points = "none"), ev_ae),
    identical(plot(ev_3v, type = "tree"), ev_3v),
    identical(plot(ev_3v, type = "partition"), ev_3v),
    identical(plot(ev_90, type = "tree"), ev_90),
    identical(plot(ev_small, type = "tree"), ev_small),
    identical(plot(ev_small, type = "partition"), ev_small),
    identical(margotrs_plot_policy_tree(ev_low, type = "tree"), ev_low),
    identical(margotrs_plot_policy_tree(t_d1, type = "tree"), t_d1),
    identical(margotrs_plot_policy_tree(t_d1, type = "partition", data = df), t_d1),
    identical(margotrs_plot_policy_tree(t_asym_empty, type = "partition", data = df), t_asym_empty)
  )
  expect_error(plot(ev_3v, type = "both"), "3-variable")

  # Narrow single-column device renders cleanly without error
  pdf_nar <- tempfile("margotrs-policy-tree-narrow-", fileext = ".pdf")
  grDevices::pdf(pdf_nar, width = 3.8, height = 4.5)
  on.exit({ grDevices::dev.off(); unlink(pdf_nar) }, add = TRUE)
  stopifnot(identical(plot(ev_low, type = "tree"), ev_low))
}

run_all <- function() {
  root <- tempfile("margotrs-v050-")
  dir.create(root, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  test_presets_and_learners(root)
  test_policies()
  test_spec_and_streaming(root)
  test_external_dir_and_lock_recovery(root)
  test_heterogeneity_helpers()
  test_heterogeneity_stage2_offline()
  test_simultaneous_bands_and_plots()
  test_heterogeneity_v011_hardening()
  test_policy_tree_evaluate_and_plots()
  test_install_engine()
  test_live_workflows(root)
  cat("All margotrs package tests passed.\n")
}

run_all()
