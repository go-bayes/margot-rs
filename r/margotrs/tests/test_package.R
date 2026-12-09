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
  fit_surv <- margotrs_lmtp_survival(
    spec = spec_surv,
    policy = margotrs_lmtp_policy_static(1L),
    learners = fast_lrn,
    folds = 3L, inner_folds = 2L, trim = 0.99, seed = 42L, threads = 1L,
    out_dir = surv_dir, report_detail = "eif", retain_input_json = FALSE, overwrite = TRUE,
    fail_on_degraded_exposure_law = FALSE, fail_on_degraded_nuisance_law = FALSE,
    bin = bin
  )
  stopifnot(!file.exists(file.path(surv_dir, "input.json")))
  eff_s <- margotrs_effects(fit_surv, estimand = "cumulative_incidence_difference")
  rr_s <- margotrs_contrast(fit_surv, scale = "risk_ratio")
  sr_s <- margotrs_contrast(fit_surv, scale = "survival_ratio")
  stopifnot(
    nrow(eff_s) == 2L,
    all(is.finite(eff_s$estimate)),
    all(is.finite(eff_s$se)),
    nrow(rr_s) == 2L, all(is.na(rr_s$se)), all(is.finite(rr_s$log_se)),
    nrow(sr_s) == 2L, all(is.na(sr_s$se)), all(is.finite(sr_s$log_se)),
    !is.null(fit_surv$restricted_time),
    any(grepl("^rmst_", fit_surv$restricted_time$summary)),
    any(grepl("^rmtl_", fit_surv$restricted_time$summary)),
    length(margotrs_eif(fit_surv, horizon = 2L, arm = "shifted")) == length(unique(df_s$cl))
  )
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
  stopifnot(length(margotrs_eif(fit_surv_b, horizon = 2L)) == length(unique(df_s$cl)))
  expect_error(margotrs_eif(fit_surv_a, horizon = 2L), "no longer matches")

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
    margotrs_eif(fit_surv_b, horizon = 2L, arm = "shift"),
    margotrs_eif(fit_surv_b, horizon = 2L, arm = "shifted")
  ))
}

run_all <- function() {
  root <- tempfile("margotrs-v050-")
  dir.create(root, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  test_presets_and_learners(root)
  test_policies()
  test_spec_and_streaming(root)
  test_external_dir_and_lock_recovery(root)
  test_live_workflows(root)
  cat("All margotrs package tests passed.\n")
}

run_all()
