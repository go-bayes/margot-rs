# run from the repository root with MARGOT_RS_BIN set to the compiled executable
source("r/margot_rs_client.R")

expect_error <- function(expr, pattern) {
  message <- tryCatch({ force(expr); "" }, error = conditionMessage)
  if (!grepl(pattern, message, fixed = TRUE)) stop("expected '", pattern, "', got '", message, "'")
}

test_client <- function() {
  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping live client checks because the margot-rs executable is unavailable.")
    return(invisible(NULL))
  }
  root <- tempfile("margot client ")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE))

  precision <- list(x = 0.1 + 0.2, root_seed = 2^53 - 1, tiny = .Machine$double.xmin)
  encoded <- file.path(root, "precision.json")
  .margot_rs_json(precision, encoded)
  stopifnot(grepl('"root_seed":9007199254740991', readLines(encoded), fixed = TRUE),
            identical(.margot_rs_read(encoded), precision))

  # reuse the invented fixture so the R path has controlled dropout, weights and clusters
  f <- jsonlite::read_json("fixtures/lmtp-two-wave-synthetic.json", simplifyVector = TRUE)$cohort
  data <- data.frame(id = f$participant_id, unit = f$cluster_id, w = f$baseline_population_weight,
                     a1 = f$exposure[1L, ], a2 = f$exposure[2L, ], W = f$covariates$W$values,
                     r2 = f$observation_masks[2L, ], r3 = f$observation_masks[3L, ], y = f$outcome)
  data$z <- as.numeric(scale(data$y))
  data$event <- as.integer(data$y >= 2)
  data$L <- ifelse(data$r2, data$W + data$a1, NA_real_)
  library <- function(algorithm) list(list(algorithm = algorithm))
  config <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 42L, max_threads = 1L,
                 skip_identity_exposure_laws = TRUE, combiner = "simplex", profile = "uncapped_reference",
                 inference = "interval_required", weight_mechanism = "known_baseline_rule",
                 exposure = library("proportional_odds"), observation = library("mean"),
                 terminal = library("mean"), stage_one = library("mean"))
  expect_error(margot_rs_prepare_input(config = 1L), "expected a named config list")
  expect_error(margot_rs_prepare_multi_wave_input(config = 1L), "expected a named config list")
  for (blocks in list(list(NULL, "L"), list("W", NULL), list(NULL, NULL))) {
    prepare_blocks <- function(baseline, concurrent) {
      margot_rs_prepare_input(data, "id", "w", c("a1", "a2"), baseline, concurrent,
                              outcome = "z", masks = c("r2", "r3"), exposure_domain = 0:1,
                              natural = 0:1, shift = c(1L, 1L), config = config, weight_dependencies = character())
    }
    stopifnot(identical(prepare_blocks(blocks[[1L]], blocks[[2L]]),
                        prepare_blocks(as.character(blocks[[1L]]), as.character(blocks[[2L]]))))
  }
  make_input <- function(data, outcome, kind, ...) {
    margot_rs_prepare_input(data, "id", "w", c("a1", "a2"), baseline = "W", concurrent = "L",
                            outcome = outcome, cluster = "unit", masks = c("r2", "r3"), exposure_domain = 0:1,
                            natural = 0:1, shift = list(0:1, c(1L, 1L)), outcome_kind = kind, config = config, ...)
  }
  expect_error(make_input(data, "z", "continuous"), "supply weight_dependencies explicitly")
  config$weight_mechanism <- "unknown"
  expect_error(make_input(data, "z", "continuous"), "interval_required with a weight column")
  config$inference <- "point_allowed"
  stopifnot(identical(make_input(data, "z", "continuous")$cohort$weight_dependencies, I(character(0))))
  config$inference <- "interval_required"
  config$weight_mechanism <- "known_baseline_rule"
  input <- make_input(data, "z", "continuous", weight_dependencies = "W")
  config$profile <- NULL
  default_input <- make_input(data, "z", "continuous", weight_dependencies = "W")
  stopifnot(identical(default_input$config$trim, 0.999))
  config$profile <- "uncapped_reference"
  config$trim <- 0.999
  expect_error(make_input(data, "z", "continuous", weight_dependencies = "W"), "profile and trim disagree")
  config$trim <- NULL
  config$observation_r3 <- list(list(algorithm = "logistic", penalty_grid = list(folds = 2L, penalties = 0.125)))
  tuned <- make_input(data, "z", "continuous", weight_dependencies = "W")
  .margot_rs_json(tuned, encoded)
  stopifnot(identical(.margot_rs_read(encoded)$config$observation_r3[[1L]]$penalty_grid$penalties, list(0.125)))
  config$observation_r3 <- NULL
  for (invalid_detail in list(NA, NA_character_, "invalid", c("full", "compact"))) {
    config$report_detail <- invalid_detail
    expect_error(make_input(data, "z", "continuous", weight_dependencies = "W"), "invalid report_detail")
    expect_error(margot_rs_run(input, file.path(root, "bad-detail"), bin = bin,
                               report_detail = invalid_detail), "report_detail must be full, compact or eif")
  }
  config$report_detail <- NULL
  stopifnot(identical(as.character(input$cohort$history_map[[2L]]), c("W", "A1", "L")),
            all(input$cohort$observation_reason[[2L]][!data$r2] == "not_reached"),
            all(input$cohort$original_missingness$A2[!data$r2] == "unknown"))
  invalid <- data
  invalid$r3[which(!data$r2)[1L]] <- TRUE
  expect_error(make_input(invalid, "z", "continuous", weight_dependencies = "W"), "monotone")
  invalid <- data
  invalid$a1 <- factor(invalid$a1)
  expect_error(make_input(invalid, "z", "continuous", weight_dependencies = "W"), "numeric")
  invalid <- data
  invalid$event[which(data$r3)[1L]] <- 2
  expect_error(make_input(invalid, "event", "binary", weight_dependencies = "W"), "binary outcomes")
  invalid <- data
  invalid$z[which(!data$r3)[1L]] <- 0
  expect_error(make_input(invalid, "z", "continuous", weight_dependencies = "W"), "R3 = 0")

  # continuous estimates, saved artifacts and both inspection formats
  out_dir <- file.path(root, "continuous output")
  cp <- file.path(root, "checkpoint")
  without_links <- new.env(parent = environment(margot_rs_run))
  sys.source("r/margot_rs_client.R", envir = without_links)
  without_links$file.link <- function(...) FALSE
  run_without_links <- without_links$margot_rs_run
  expect_error(run_without_links(input, out_dir, bin = bin), "cannot publish input.json")
  stopifnot(!length(list.files(out_dir, all.files = TRUE, no.. = TRUE)))
  first <- margot_rs_run(input, out_dir, checkpoint_dir = cp, threads = 2L, bin = bin)
  stopifnot(inherits(first, "margot_rs_result"), first$config$max_threads == 2L,
            length(first$timings$resumed_components) == 0L, is.null(first$risk_ratio),
            all(file.exists(unlist(first$paths))), length(first$paths$tables) == 4L)
  audit <- margot_rs_inspect(first$paths$report, "json", bin)
  text <- margot_rs_inspect(first$paths$report, bin = bin)
  stopifnot(identical(audit$estimates[[3L]]$point, first$contrast$point),
            grepl("Support by arm", text, fixed = TRUE), length(audit$support) == 4L,
            any(grepl("contrast", capture.output(print(first)), fixed = TRUE)))
  tables <- lapply(first$paths$tables, read.csv, stringsAsFactors = FALSE)
  stopifnot(identical(tables$estimates$estimand, c("natural", "shift", "contrast")),
            identical(tables$estimates$scale, c("outcome", "outcome", "difference")),
            isTRUE(all.equal(tables$estimates$point, c(first$natural$point, first$shift$point, first$contrast$point))),
            identical(tables$support$reached, rep(c(nrow(data), sum(data$r2)), 2L)),
            all(c("effective_sample_size", "cap_threshold", "observed", "zero_observed_mass",
                  "positive_above_cap", "skipped_identity_exposure_law") %in% names(tables$support)),
            identical(as.logical(tables$support$skipped_identity_exposure_law), tables$support$occasion == 1L),
            identical(as.logical(tables$learning$skipped_identity_exposure_law), grepl("(^|/)q1$", tables$learning$role)),
            identical(vapply(audit$learning, "[[", logical(1L), "skipped_identity_exposure_law"),
                      as.logical(tables$learning$skipped_identity_exposure_law)),
            nrow(tables$learning) == length(audit$learning), all(tables$learning$weight == 1),
            "total" %in% tables$timings$phase)

  # binary risks and the multiplicative interval must survive both interfaces
  binary_input <- make_input(data, "event", "binary", weight_dependencies = "W")
  binary_input$config$root_seed <- precision$root_seed
  binary_input$config$report_detail <- "full"
  binary <- margot_rs_run(binary_input, file.path(root, "binary"), bin = bin, report_detail = "compact")
  stopifnot(identical(binary$config$report_detail, "compact"), length(binary$outer_membership) == 0L)
  estimates <- read.csv(binary$paths$tables[["estimates"]])
  row <- estimates[estimates$estimand == "risk_ratio", ]
  log_row <- estimates[estimates$estimand == "log_risk_ratio", ]
  ci <- unlist(binary$risk_ratio$confidence_interval)
  stopifnot(nrow(row) == 1L, nrow(log_row) == 1L, is.finite(binary$risk_ratio$log_ratio),
            binary$config$root_seed == precision$root_seed,
            isTRUE(all.equal(row$point, binary$risk_ratio$ratio)),
            is.na(row$standard_error), row$scale == "ratio", log_row$scale == "log_ratio",
            isTRUE(all.equal(log_row$point, binary$risk_ratio$log_ratio)),
            isTRUE(all.equal(log_row$standard_error, binary$risk_ratio$log_standard_error)),
            isTRUE(all.equal(c(row$ci_low, row$ci_high), ci)),
            isTRUE(all.equal(c(log_row$ci_low, log_row$ci_high), log(ci))),
            any(grepl("Risk ratio", capture.output(print(binary)), fixed = TRUE)))

  # each independent unit contains both last-wave exposures and observed outcomes
  multi_data <- expand.grid(unit = seq_len(16L), a1 = 0:1, a2 = 0:1, a3 = 0:1, last = 0:3)
  multi_data$id <- seq_len(nrow(multi_data))
  multi_data$W <- 1L + multi_data$unit %% 2L
  multi_data$w <- multi_data$W
  multi_data$r2 <- multi_data$last >= 1L
  multi_data$r3 <- multi_data$last >= 2L
  multi_data$r4 <- multi_data$last == 3L
  multi_data$event <- ifelse(multi_data$r4, multi_data$a3, NA_integer_)
  multi_config <- config
  multi_config$exposure <- library("mean")
  make_multi <- function(...) {
    margot_rs_prepare_multi_wave_input(multi_data, "id", "w", c("a1", "a2", "a3"),
                                       list("W", character(), character()), outcome = "event", cluster = "unit",
                                       masks = c("r2", "r3", "r4"), exposure_domain = 0:1, natural = 0:1,
                                       shift = list(0:1, c(1L, 1L), c(1L, 1L)), outcome_kind = "binary",
                                       config = multi_config, ...)
  }
  expect_error(make_multi(), "supply weight_dependencies explicitly")
  multi <- make_multi(weight_dependencies = "W")
  multi_config$profile <- NULL
  multi_config$record_timings <- FALSE
  trimmed <- make_multi(weight_dependencies = "W")
  stopifnot(identical(trimmed$config$trim, 0.999))
  trimmed_fit <- margot_rs_run(trimmed, file.path(root, "trimmed"), report_detail = "compact", bin = bin)
  trimmed_summary <- margot_rs_inspect(trimmed_fit$paths$report, "json", bin)
  diagnostics <- margot_rs_read_tables(trimmed_fit)
  arm_rows <- diagnostics$estimates$estimand %in% c("natural", "shift")
  contrast_row <- diagnostics$estimates$estimand == "contrast"
  ratio_row <- diagnostics$estimates$estimand == "risk_ratio"
  stopifnot(identical(trimmed_summary$trim, 0.999), identical(trimmed_summary$regularisation_status, "trimmed"),
            all(diagnostics$estimates$regularisation_status == "trimmed"),
            all(grepl("bias", diagnostics$estimates$regularisation_note, fixed = TRUE)),
            all(diagnostics$estimates$interval_available[arm_rows | contrast_row | ratio_row]),
            all(is.finite(diagnostics$estimates$max_cumulative_weight_unweighted[arm_rows])),
            all(is.finite(diagnostics$estimates$max_cumulative_weight_weighted[arm_rows])),
            is.numeric(diagnostics$estimates$top_1pct_contrast_variance_share),
            all(is.finite(diagnostics$estimates$untrimmed_correction_shift[arm_rows | contrast_row])),
            all(is.finite(diagnostics$estimates$untrimmed_correction_shift_se[arm_rows | contrast_row])),
            is.numeric(diagnostics$support$retained_factor_mass_fraction),
            all(diagnostics$support$retained_factor_mass_fraction[diagnostics$support$positive > 0] <= 1),
            any(grepl("Trim 0.999 (trimmed)", capture.output(print(trimmed_fit)), fixed = TRUE)))
  multi_config$profile <- "uncapped_reference"
  multi_config$record_timings <- NULL
  stopifnot(identical(multi$cohort$history_map[[3L]], I(c("W", "A1", "A2"))))
  multi_fit <- margot_rs_run(multi, file.path(root, "three occasions"), report_detail = "compact", bin = bin)
  multi_summary <- margot_rs_inspect(multi_fit$paths$report, "json", bin)
  multi_support <- read.csv(multi_fit$paths$tables[["support"]])
  multi_estimates <- read.csv(multi_fit$paths$tables[["estimates"]])
  stopifnot(multi_fit$schema_version == 2L, multi_fit$effective_nesting_depth == 1L,
            identical(multi_fit$nesting_mode, "partial"),
            isTRUE(all.equal(multi_fit$risk_ratio$ratio, 2)),
            length(multi_summary$support) == 6L, identical(multi_support$occasion, rep(1:3, 2L)),
            isTRUE(all.equal(multi_estimates$point[multi_estimates$estimand == "risk_ratio"], 2)))

  multi_data$r4_score <- multi_data$r4 & multi_data$a1 == 1L
  multi_data$score <- ifelse(multi_data$r4_score, multi_data$a2 + 0.5 * multi_data$a3, NA_real_)
  prepare_batch <- function(..., event_name = "event") {
    margot_rs_prepare_multi_wave_batch_input(multi_data, "id", "w", c("a1", "a2", "a3"),
        list("W", character(), character()), cluster = "unit", masks = c("r2", "r3"),
        outcomes = list(list(name = "score", outcome_kind = "continuous", outcome = "score", final_mask = "r4_score"),
                        list(name = event_name, outcome_kind = "binary", outcome = "event", final_mask = "r4",
                             request_risk_ratio = TRUE, observation_final = library("mean"))),
        exposure_domain = 0:1, natural = 0:1, shift = list(0:1, c(1L, 1L), c(1L, 1L)),
        config = multi_config, ...)
  }
  expect_error(prepare_batch(), "supply weight_dependencies explicitly")
  for (name in c("a\nb", "a\u0085b")) {
    expect_error(prepare_batch(weight_dependencies = "W", event_name = name), "control characters")
  }
  expect_error(prepare_batch(weight_dependencies = "W", event_name = "__batch__"), "reserved")
  multi_batch <- prepare_batch(weight_dependencies = "W")
  multi_config$profile <- NULL
  stopifnot(identical(prepare_batch(weight_dependencies = "W")$config$trim, 0.999))
  multi_config$profile <- "uncapped_reference"
  multi_cp <- file.path(root, "multi batch checkpoints")
  run_multi_batch <- function(dir) margot_rs_run_batch(multi_batch, file.path(root, dir), threads = 2L,
      report_detail = "compact", bin = bin, checkpoint_dir = multi_cp)
  first_batch <- run_multi_batch("multi batch")
  score_checkpoint <- file.path(multi_cp, "outcome_a575b79868a2336d.json")
  stopifnot(file.exists(score_checkpoint), unlink(score_checkpoint) == 0L)
  recovered <- run_multi_batch("multi batch resumed")
  support <- read.csv(recovered$paths$tables[["support"]])
  estimates <- read.csv(recovered$paths$tables[["estimates"]])
  stopifnot(identical(recovered$batch_timings$resumed_outcomes, list("event")),
            identical(first_batch$outcomes$event, recovered$outcomes$event),
            identical(first_batch$outcomes$score$contrast, recovered$outcomes$score$contrast),
            identical(recovered$outcomes$event$risk_ratio, multi_fit$risk_ratio),
            identical(names(recovered$paths$tables), c("estimates", "support", "learning", "timings")),
            all(file.exists(recovered$paths$tables)), nrow(support) == 12L,
            all(support$observed[support$outcome == "score" & support$occasion == 3L] == sum(multi_data$r4_score)),
            all(support$observed[support$outcome == "event" & support$occasion == 3L] == sum(multi_data$r4)),
            isTRUE(all.equal(estimates$point[estimates$estimand == "risk_ratio"], multi_fit$risk_ratio$ratio)))

  # each endpoint keeps its own terminal risk set in an outcome-wide run
  event_data <- data
  excluded <- which(data$r3)[1L]
  event_data$r3[excluded] <- FALSE
  event_data$event[excluded] <- NA_integer_
  event <- make_input(event_data, "event", "binary", weight_dependencies = "W")
  endpoint <- function(name, run) {
    cohort <- run$cohort
    list(name = name, outcome_kind = run$config$outcome_kind, outcome = cohort$outcome,
         r3_mask = cohort$observation_masks[[3L]], r3_observation_reason = cohort$observation_reason[[2L]],
         outcome_original_missingness = cohort$original_missingness$Y)
  }
  shared <- input$cohort
  shared$r1_mask <- shared$observation_masks[[1L]]
  shared$r2_mask <- shared$observation_masks[[2L]]
  shared$r2_observation_reason <- shared$observation_reason[[1L]]
  shared[c("observation_masks", "observation_reason", "outcome")] <- NULL
  shared$original_missingness$Y <- NULL
  batch <- input[c("schema_version", "natural", "shift", "config")]
  batch$config$request_risk_ratio <- TRUE
  batch$shared <- shared
  batch$outcomes <- list(first = endpoint("z", input), second = endpoint("event", event))
  batch_dir <- file.path(root, "batch")
  result <- margot_rs_run_batch(batch, batch_dir, threads = 2L, bin = bin)
  event_only <- margot_rs_run(event, file.path(root, "event alone"), export_csv = FALSE, bin = bin)
  printed <- capture.output(returned <- print(result))
  stopifnot(inherits(result, "margot_rs_batch_result"), identical(returned, result),
            length(printed) == 4L, grepl("2 outcomes", printed[[1L]], fixed = TRUE),
            identical(printed[[2L]], "Trim 1 (untrimmed)"),
            identical(names(result$outcomes), c("event", "z")),
            isTRUE(result$outcomes$event$config$request_risk_ratio),
            isTRUE(result$outcomes$z$config$request_risk_ratio), !is.null(result$outcomes$z$risk_ratio),
            identical(result$outcomes$z$contrast, first$contrast),
            identical(result$outcomes$event$risk_ratio, event_only$risk_ratio),
            is.finite(result$outcomes$event$risk_ratio$ratio),
            result$outcomes$event$shift_factors$support[[2L]]$observed == sum(event_data$r3),
            result$outcomes$z$shift_factors$support[[2L]]$observed == sum(data$r3),
            all(file.exists(unlist(result$paths))))
  missing_point <- result
  missing_point$outcomes$event$contrast$point <- NULL
  missing_point$outcomes$event$contrast$standard_error <- NULL
  missing_point$outcomes$event$contrast$confidence_interval <- NULL
  missing_point$outcomes$event$interval_unavailable_reasons <- list("point_only_requested")
  stopifnot("event  shifted minus natural = unavailable  SE unavailable  95% CI unavailable: point_only_requested" %in%
            capture.output(print(missing_point)))
  compact <- margot_rs_run_batch(batch, file.path(root, "compact batch"), bin = bin, report_detail = "compact")
  stopifnot(identical(compact$shared_laws_digest, result$shared_laws_digest),
            all(vapply(compact$outcomes, function(x) identical(x$config$report_detail, "compact") &&
                         !length(x$cross_fitted_laws), logical(1))))
  previous <- tools::md5sum(unlist(result$paths))
  invalid_batch <- batch
  invalid_batch$outcomes[[2L]]$name <- "z"
  expect_error(margot_rs_run_batch(invalid_batch, batch_dir, overwrite = TRUE, bin = bin), "unique")
  stopifnot(identical(previous, tools::md5sum(unlist(result$paths))))

  # a second call must use all saved components without changing the arm estimates
  resumed <- margot_rs_run(input, file.path(root, "resumed"), cp, threads = 1L, bin = bin)
  stopifnot(identical(first$natural$point, resumed$natural$point),
            identical(first$shift$point, resumed$shift$point),
            identical(first$contrast$point, resumed$contrast$point),
            length(resumed$timings$resumed_components) == 10L)
  times <- read.csv(resumed$paths$tables[["timings"]])
  stopifnot(setequal(times$resumed_component[times$phase == "resumed_components"], unlist(resumed$timings$resumed_components)))

  # both types of Git checkout marker, including a symlink to a worktree
  repo <- file.path(root, "checkout")
  dir.create(repo)
  file.create(file.path(repo, ".git"))
  alias <- file.path(root, "alias")
  stopifnot(file.symlink(repo, alias))
  expect_error(margot_rs_run_batch(batch, file.path(alias, "batch"), bin = bin), "Git checkout")
  expect_error(margot_rs_run(input, file.path(alias, "new", "output"), bin = bin), "Git checkout")
  expect_error(margot_rs_run(input, file.path(root, "unused"), file.path(repo, "cp"), bin = bin), "Git checkout")
  stopifnot(!dir.exists(file.path(repo, "new")), !dir.exists(file.path(root, "unused")))
  unlink(file.path(repo, ".git"))
  dir.create(file.path(repo, ".git"))
  expect_error(margot_rs_assert_external_dir(file.path(repo, "child")), "Git checkout")
  stopifnot(nzchar(margot_rs_assert_external_dir(repo, allow_in_repo = TRUE)))
  before <- tools::md5sum(unlist(first$paths))
  expect_error(margot_rs_run(input, out_dir, bin = bin), "output exists")
  bad_input <- input
  bad_input$schema_version <- 999L
  expect_error(run_without_links(bad_input, out_dir, overwrite = TRUE, bin = bin), "unsupported run input schema")
  stopifnot(identical(before, tools::md5sum(unlist(first$paths))), !dir.exists(file.path(out_dir, ".margot-client.lock")))
  updated <- run_without_links(input, out_dir, cp, overwrite = TRUE, bin = bin)
  stopifnot(identical(updated$contrast$point, first$contrast$point))

  # the planner returns diagnostics for both conditional and invalid requests
  plan_path <- file.path(root, "nested", "plans", "plan.json")
  expect_error(margot_rs_plan(list(), plan_path, bin = stop("missing binary")), "missing binary")
  expect_error(margot_rs_run(input, dirname(plan_path), bin = stop("missing binary")), "missing binary")
  stopifnot(!dir.exists(dirname(plan_path)))
  p <- margot_rs_plan("fixtures/invented-tuned.json", out_file = plan_path, bin = bin)
  stopifnot(identical(p$status, "conditional_plan"), length(p$axes) == 9L, length(p$diagnostics) > 0L)
  expect_error(margot_rs_plan("fixtures/invented-tuned.json", plan_path, bin = bin), "output exists")
  bad <- margot_rs_plan(list(schema_version = 999L), out_file = plan_path, overwrite = TRUE, bin = bin)
  stopifnot(identical(bad$status, "invalid"), identical(bad$diagnostics[[1L]]$code, "request_parse_or_io_error"))
  cat("All R client cases passed.\n")
}

test_positivity_client <- function() {
  f <- jsonlite::read_json("fixtures/lmtp-two-wave-synthetic.json", simplifyVector = TRUE)$cohort
  pre <- data.frame(id = f$participant_id, unit = f$cluster_id, w = f$baseline_population_weight,
                    a1 = f$exposure[1L, ], a2 = f$exposure[2L, ], W = f$covariates$W$values,
                    r1 = TRUE, r2 = f$observation_masks[2L, ], r3 = f$observation_masks[3L, ], y = f$outcome)
  average <- list(list(algorithm = "mean"))
  config <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 42L, combiner = "simplex", exposure = average)
  up <- margot_rs_policy_risk_ratio_ipsi(1L, 2)
  args <- list(data = pre, id = "id", weight = "w", exposures = c("a1", "a2"),
               covariates_by_occasion = list("W", character()), exposure_domain = 0:1,
               observation_masks = "complete", cluster = "unit", config = config,
               policies = list(up = up, static = c(1L, 1L)))
  expect_error(do.call(margot_rs_prepare_positivity_input, args), "missing reached value")
  one <- margot_rs_prepare_positivity_input(pre, "id", "w", "a1", list("W"), 0:1, "complete", config)
  stopifnot(identical(one$cohort$observation_masks, list(kind = "complete")))
  args$observation_masks <- c("r1", "r2")
  args$config$observation <- average
  two <- do.call(margot_rs_prepare_positivity_input, args)
  stopifnot(length(two$cohort$observation_reason) == 1L, identical(two$policies$up, up))
  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping live positivity checks because the margot-rs executable is unavailable.")
    return(invisible(NULL))
  }
  root <- tempfile("margot-positivity-")
  on.exit(unlink(root, recursive = TRUE))
  diagnostic <- margot_rs_positivity(two, file.path(root, "positivity"), threads = 2L, bin = bin)
  stopifnot(inherits(diagnostic, "margot_rs_positivity_result"),
            identical(diagnostic$report_detail, "compact"), length(diagnostic$observation_laws) == 1L,
            length(diagnostic$exposure_law_digests) == 2L)
  tables <- margot_rs_read_tables(diagnostic)
  stopifnot(identical(tables$policies$policy_kind, c("deterministic_map", "risk_ratio_ipsi")),
            identical(tables$support$diagnostic[1:2], rep("exposure_law", 2)),
            is.numeric(tables$exposure_levels$implied_shifted_prevalence))
  fit_config <- c(config, list(observation = average, terminal = average, stage_one = average,
                               inference = "point_only", trim = 1, record_timings = FALSE))
  fit <- margot_rs_prepare_multi_wave_input(pre, "id", "w", c("a1", "a2"), list("W", character()),
                                           "y", cluster = "unit", masks = c("r2", "r3"),
                                           exposure_domain = 0:1, natural = 0:1, shift = up, config = fit_config)
  fit <- margot_rs_run(fit, file.path(root, "estimation"), bin = bin, export_csv = FALSE)
  stopifnot(identical(fit$exposure_law_digests, diagnostic$exposure_law_digests),
            identical(fit$policy_kind$shift, "risk_ratio_ipsi"))
}

test_ipsi_parity <- function() {
  if (!requireNamespace("lmtp", quietly = TRUE)) {
    message("Skipping the multi-seed IPSI comparison because lmtp is unavailable.")
    return(invisible(NULL))
  }
  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping the multi-seed IPSI comparison because margot-rs is unavailable.")
    return(invisible(NULL))
  }

  # Cross each baseline value with both independent, balanced binary exposures.
  # Under a keep-or-set shift, the analytic mean is 1 + 5 times the shifted prevalence.
  data <- expand.grid(a1 = 0:1, a2 = 0:1, block = seq_len(160L))
  data$id <- sprintf("ipsi-%04d", seq_len(nrow(data)))
  data$w <- 1
  data$r2 <- data$r3 <- TRUE
  data$x <- (data$block - mean(data$block)) / 160
  data$y <- 1 + 2 * data$a1 + 3 * data$a2 + 0.5 * data$x + (data$block %% 2 - 0.5) / 5
  average <- list(list(algorithm = "mean"))
  linear <- list(list(algorithm = "ridge", controls = list(penalty = 1e-9, tolerance = 1e-12, max_iterations = 150L)))
  config <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 7301L, max_threads = 1L,
                 combiner = "simplex", exposure = average, observation = average,
                 terminal = linear, stage_one = linear, inference = "point_only",
                 trim = 1, record_timings = FALSE)
  control <- lmtp::lmtp_control(.trim = 1, .learners_outcome_folds = 2L, .learners_trt_folds = 2L)
  root <- tempfile("margot-ipsi-")
  on.exit(unlink(root, recursive = TRUE))
  seeds <- seq.int(7301L, 7312L)
  for (delta in c(0.5, 2)) {
    input <- margot_rs_prepare_multi_wave_input(
      data, "id", "w", c("a1", "a2"), list("x", character()), "y",
      masks = c("r2", "r3"), exposure_domain = 0:1, natural = 0:1,
      shift = margot_rs_policy_risk_ratio_ipsi(1L, delta), config = config
    )
    fit <- margot_rs_run(input, file.path(root, paste0("delta-", delta)), bin = bin, export_csv = FALSE)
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
    monte_carlo_se <- stats::sd(simulated) / sqrt(length(seeds))
    tolerance <- 4 * monte_carlo_se + 0.01
    if (abs(fit$shift$point - truth) > 0.015 || abs(fit$shift$point - mean_r) > tolerance) {
      stop(sprintf("IPSI delta %g: margot-rs %.5f, lmtp mean %.5f, analytic %.5f, MC SE %.5f",
                   delta, fit$shift$point, mean_r, truth, monte_carlo_se))
    }
  }
  cat("Multi-seed lmtp IPSI comparisons passed for both shift directions.\n")
}

test_single_arm_client <- function() {
  bin <- margot_rs_locate_bin()
  d <- expand.grid(unit = seq_len(8L), a1 = 0:1, a2 = 0:1, last = 0:2)
  d$id <- sprintf("sa-%03d", seq_len(nrow(d)))
  d$w <- 1 + d$unit %% 2L
  d$r2 <- d$last >= 1L
  d$r3 <- d$last == 2L
  d$a2[!d$r2] <- NA_integer_
  d$y <- ifelse(d$r3, 1 + 2 * d$a1 + 3 * d$a2, NA_real_)
  average <- list(list(algorithm = "mean"))
  cfg <- list(
    outer_folds = 2L, inner_folds = 2L, root_seed = 19L,
    combiner = "simplex", trim = 1, inference = "interval_required",
    weight_mechanism = "known_baseline_rule", record_timings = FALSE,
    skip_identity_exposure_laws = TRUE,
    exposure = average, observation = average, terminal = average, stage_one = average
  )
  root <- tempfile("margot-sa-")
  on.exit(unlink(root, recursive = TRUE))
  paired_in <- margot_rs_prepare_multi_wave_input(
    d, "id", "w", c("a1", "a2"), list("w", character()), "y",
    cluster = "unit", masks = c("r2", "r3"), exposure_domain = 0:1,
    natural = 0:1, shift = c(1L, 1L), config = cfg, weight_dependencies = "w"
  )
  single_in <- margot_rs_prepare_multi_wave_input(
    d, "id", "w", c("a1", "a2"), list("w", character()), "y",
    cluster = "unit", masks = c("r2", "r3"), exposure_domain = 0:1,
    config = cfg, weight_dependencies = "w", policy = c(1L, 1L)
  )
  paired <- margot_rs_run(paired_in, file.path(root, "paired"), bin = bin)
  single <- margot_rs_run(single_in, file.path(root, "single"), bin = bin)
  stopifnot(
    identical(single$estimation_mode, "single_arm"),
    isTRUE(all.equal(single$policy$point, paired$shift$point, tolerance = 1e-12)),
    isTRUE(all.equal(single$policy$standard_error, paired$shift$standard_error, tolerance = 1e-12))
  )
  cat("Single-arm R client parity passed.\n")
}

test_positivity_client()
test_client()
test_ipsi_parity()
test_single_arm_client()
