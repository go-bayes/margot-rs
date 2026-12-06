library(margotrs)

expect_error <- function(expr, text) {
  message <- tryCatch({ force(expr); NULL }, error = conditionMessage)
  if (is.null(message) || !grepl(text, message, fixed = TRUE)) {
    stop("expected an error containing '", text, "', got: ", if (is.null(message)) "no error" else message)
  }
}

test_presets <- function(root) {
  path <- file.path(root, "preset.json")
  ridge_controls <- '{"penalty":0.0001,"tolerance":1e-12,"max_iterations":150,"standardize":true}'
  binary_controls <- '{"penalty":0.0001,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_p01 <- '{"penalty":0.01,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_p1  <- '{"penalty":0.1,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  prop_1   <- '{"penalty":1,"tolerance":1e-06,"max_iterations":400,"standardize":true}'
  regression_json <- function(name, ctrl) sprintf('{"algorithm":"%s","controls":%s}', name, ctrl)
  golden <- c(mean = '{"algorithm":"mean"}',
              ridge = regression_json("ridge", ridge_controls),
              logistic = regression_json("logistic", binary_controls),
              logistic_p01 = regression_json("logistic", prop_p01),
              logistic_p1 = regression_json("logistic", prop_p1),
              logistic_1 = regression_json("logistic", prop_1),
              proportional_odds_p01 = regression_json("proportional_odds", prop_p01),
              proportional_odds_p1 = regression_json("proportional_odds", prop_p1),
              proportional_odds_1 = regression_json("proportional_odds", prop_1),
              forest = '{"algorithm":{"forest":{"n_trees":80,"mtry":null,"min_node_size":5,"max_depth":12,"max_bins":64,"sample_fraction":1}}}',
              hist_gbm = '{"algorithm":{"hist_gbm":{"n_rounds":80,"learning_rate":0.05,"max_depth":4,"max_bins":64,"l2_leaf":0.01,"min_child_weight":0.001,"min_split_gain":0}}}',
              xbart_continuous = '{"algorithm":{"xbart":{"n_trees":25,"burn_in":6,"n_sweeps":12,"max_depth":5,"max_bins":64,"min_node_size":5,"prior_alpha":0.95,"prior_beta":1.25,"leaf_prior_scale":0.5}}}',
              xbart_binary = '{"algorithm":{"xbart":{"n_trees":25,"burn_in":6,"n_sweeps":12,"max_depth":5,"max_bins":64,"min_node_size":5,"prior_alpha":0.95,"prior_beta":1.25,"leaf_prior_scale":2}}}')
  check_wire <- function(library, families) {
    margotrs:::.margot_rs_json(library, path)
    expected <- paste0("[", paste(golden[families], collapse = ","), "]")
    stopifnot(identical(jsonlite::read_json(path), jsonlite::fromJSON(expected, simplifyVector = FALSE)))
  }
  for (kind in c("continuous", "binary")) {
    regression <- if (kind == "continuous") "ridge" else "logistic"
    xbart <- if (kind == "continuous") "xbart_continuous" else "xbart_binary"
    families <- c("mean", regression, "forest", "hist_gbm", xbart)
    check_wire(margot_rs_library("linear", kind), families[1:2])
    check_wire(margot_rs_library("trees_4fam", kind), families[1:4])
    check_wire(margot_rs_library("five_fam_xbart", kind), families)
  }
  for (role in c("exposure", "observation")) {
    reg <- if (role == "exposure") "proportional_odds" else "logistic"
    families <- c("mean", paste0(reg, c("_p01", "_p1", "_1")), "forest", "hist_gbm")
    check_wire(margot_rs_library(paste0(role, "_linear")), families[1:4])
    check_wire(margot_rs_library(paste0(role, "_nonlinear")), families)
  }
  # explicit glm_penalty on propensity presets retains strictly stronger safeguard tiers
  custom_prop <- margot_rs_library("exposure_linear", glm_penalty = 0.05)
  stopifnot(identical(vapply(custom_prop[-1L], function(x) x$controls$penalty, numeric(1L)), c(0.05, 0.1, 1.0)))
  high_prop <- margot_rs_library("observation_linear", glm_penalty = 2.0)
  stopifnot(identical(vapply(high_prop[-1L], function(x) x$controls$penalty, numeric(1L)), 2.0))
  check_wire(margot_rs_library(outcome_kind = "continuous"), c("mean", "ridge"))
  custom <- margot_rs_library("five_fam_xbart", "continuous", n_trees = 7, n_rounds = 3, xbart_trees = 4,
                              xbart_burn_in = 0, xbart_sweeps = 2, xbart_prior_beta = 1.5,
                              xbart_leaf_prior_scale = 0.75)
  stopifnot(identical(custom[[3L]]$algorithm$forest$n_trees, 7L),
            identical(custom[[4L]]$algorithm$hist_gbm$n_rounds, 3L),
            identical(custom[[5L]]$algorithm$xbart[1:3], list(n_trees = 4L, burn_in = 0L, n_sweeps = 2L)),
            identical(custom[[5L]]$algorithm$xbart$prior_beta, 1.5),
            identical(custom[[5L]]$algorithm$xbart$leaf_prior_scale, 0.75))
  for (bad in list("tree", NA_character_, c("linear", "trees_4fam"), 1)) {
    expect_error(margot_rs_library(bad), "preset")
  }
  for (preset in c("linear", "trees_4fam", "five_fam_xbart")) {
    expect_error(margot_rs_library(preset), "requires outcome_kind")
    for (bad in list(NULL, "bin", NA_character_, c("binary", "continuous"), matrix("binary"))) {
      expect_error(margot_rs_library(preset, bad), "requires outcome_kind")
    }
  }
  for (preset in c("exposure_linear", "exposure_nonlinear", "observation_linear", "observation_nonlinear")) {
    expect_error(margot_rs_library(preset, "continuous"), "does not take outcome_kind")
  }
  tuning <- list(n_trees = 80L, n_rounds = 80L, xbart_trees = 25L, xbart_burn_in = 6L, xbart_sweeps = 12L,
                 xbart_prior_beta = 1.25, xbart_leaf_prior_scale = 0.5)
  for (preset in c("linear", "exposure_linear", "observation_linear", "trees_4fam", "exposure_nonlinear", "observation_nonlinear")) {
    kind <- if (preset %in% c("linear", "trees_4fam")) "continuous" else NULL
    unused <- if (preset %in% c("linear", "exposure_linear", "observation_linear")) tuning else tuning[3:7]
    for (name in names(unused)) {
      expect_error(do.call(margot_rs_library, c(list(preset, kind), unused[name])), paste0("unused tuning arguments for ", preset, ": ", name))
    }
  }
  for (name in names(tuning)[1:5]) {
    args <- list("five_fam_xbart", "continuous")
    for (bad in list(-1L, 1.25, Inf, NA_real_, "2", matrix(2L), array(2L, c(1L, 1L, 1L)), c(1, 2), .Machine$integer.max + 1)) {
      expect_error(do.call(margot_rs_library, c(args, setNames(list(bad), name))), name)
    }
    if (name != "xbart_burn_in") expect_error(do.call(margot_rs_library, c(args, setNames(list(0L), name))), name)
  }
  stopifnot(identical(margot_rs_library("five_fam_xbart", "continuous", xbart_prior_beta = 0)[[5L]]$algorithm$xbart$prior_beta, 0))
  expect_error(margot_rs_library("five_fam_xbart", "continuous", xbart_leaf_prior_scale = 0), "xbart_leaf_prior_scale")
  for (name in c("xbart_prior_beta", "xbart_leaf_prior_scale")) {
    args <- list("five_fam_xbart", "continuous")
    for (bad in list(-1, Inf, NaN, NA_real_, "1", c(1, 2), matrix(1))) {
      expect_error(do.call(margot_rs_library, c(args, setNames(list(bad), name))), name)
    }
  }
  custom_glm <- margot_rs_library("linear", "continuous", glm_penalty = 0.01, glm_standardize = FALSE)
  stopifnot(identical(custom_glm[[2L]]$controls$penalty, 0.01),
            identical(custom_glm[[2L]]$controls$standardize, FALSE))
  for (bad in list(0, -1, Inf, NaN, NA_real_, "0.01", c(0.1, 0.2), matrix(0.1))) {
    expect_error(margot_rs_library("linear", "continuous", glm_penalty = bad), "glm_penalty")
  }
  for (bad in list(NA, 1, "true", c(TRUE, FALSE), matrix(TRUE))) {
    expect_error(margot_rs_library("linear", "continuous", glm_standardize = bad), "glm_standardize")
  }
}

test_files <- function(root) {
  repo <- file.path(root, "checkout")
  dir.create(repo)
  marker <- file.path(repo, ".git")
  for (kind in c("directory", "file")) {
    if (kind == "directory") dir.create(marker) else file.create(marker)
    child <- file.path(repo, "new", "output")
    expect_error(margot_rs_assert_external_dir(child), "Git checkout")
    stopifnot(!dir.exists(child), identical(margot_rs_assert_external_dir(child, TRUE),
                                            file.path(normalizePath(repo), "new", "output")))
    unlink(marker, recursive = TRUE)
  }

  out_dir <- file.path(root, "invented run")
  directory <- file.path(out_dir, "tables")
  dir.create(directory, recursive = TRUE)
  table_names <- c("estimates", "support", "learning", "timings")
  paths <- setNames(file.path(directory, paste0(table_names, ".csv")), table_names)
  writeLines(c("outcome,estimand,point,standard_error,ci_low,ci_high", "001,contrast,1.5,,,", "NA,contrast,2,,,"), paths[["estimates"]])
  writeLines(c("arm,occasion,reached", "shift,1,4"), paths[["support"]])
  writeLines(c("candidate,weight,failed", '"0/mean",1,false'), paths[["learning"]])
  expect_error(margot_rs_read_tables(directory), "timings.csv")
  expect_error(margot_rs_read_tables(out_dir), "Missing exported CSV tables: timings.csv")
  file.create(paths[["timings"]])
  expect_error(margot_rs_read_tables(out_dir), paste0("Empty or unreadable exported CSV file: ", paths[["timings"]]))
  writeLines("", paths[["timings"]])
  expect_error(margot_rs_read_tables(out_dir), paste0("Empty CSV header in ", paths[["timings"]]))
  writeLines("phase,seconds,resumed_component,count", paths[["timings"]])
  tables <- margot_rs_read_tables(directory)
  stopifnot(identical(names(tables), table_names), all(vapply(tables, is.data.frame, logical(1))),
            identical(margot_rs_read_tables(out_dir), tables),
            identical(tables$estimates$outcome, c("001", "NA")), identical(tables$estimates$point, c(1.5, 2)),
            all(vapply(tables$estimates[c("standard_error", "ci_low", "ci_high")], identical, logical(1), c(NA_real_, NA_real_))),
            identical(tables$support$occasion, 1L), identical(tables$support$reached, 4L),
            identical(tables$support$arm, "shift"), identical(tables$learning$failed, FALSE),
            identical(tables$learning$weight, 1), identical(tables$timings$count, numeric()),
            identical(tables$timings$seconds, numeric()), nrow(tables$timings) == 0L)
  stale_policy <- file.path(directory, "policies.csv")
  writeLines("policy_name", stale_policy)
  expect_error(margot_rs_read_tables(directory), "Ambiguous CSV layout")
  expect_error(margot_rs_read_tables(out_dir), "Ambiguous CSV layout")
  writeLines('{"report_type":"run"}', file.path(out_dir, "report.json"))
  stopifnot(identical(margot_rs_read_tables(out_dir), tables))
  unlink(stale_policy)
  for (class in c("margot_rs_result", "margot_rs_batch_result")) {
    fit <- structure(list(paths = list(tables = rev(paths))), class = class)
    stopifnot(identical(margot_rs_read_tables(fit), tables))
    fit$paths$tables <- character()
    expect_error(margot_rs_read_tables(fit), "export_csv = TRUE")
  }
  expect_error(margot_rs_read_tables(list()), "directory")
  expect_error(margot_rs_run(list(), out_dir, bin = "", export_csv = FALSE), "output exists")
  stopifnot(!file.exists(file.path(out_dir, "input.json")), identical(margot_rs_read_tables(out_dir), tables))
  if (.Platform$OS.type != "windows") {
    linked <- file.path(root, "linked tables")
    dir.create(linked)
    stopifnot(file.symlink(directory, file.path(linked, "tables")))
    expect_error(margot_rs_run(list(), linked, bin = "", overwrite = TRUE, export_csv = FALSE), "symbolic link")
    stopifnot(identical(margot_rs_read_tables(out_dir), tables))
  }
  test_overwrite_rollback(normalizePath(out_dir), paths)
}

mock_run_client <- function() {
  client <- new.env(parent = asNamespace("margotrs"))
  for (name in c("margot_rs_run", ".margot_rs_execute_run", ".margot_rs_publish")) {
    client[[name]] <- get(name, envir = parent.env(client))
    environment(client[[name]]) <- client
  }
  client
}

test_overwrite_rollback <- function(out_dir, paths) {
  input <- file.path(out_dir, "input.json")
  report <- file.path(out_dir, "report.json")
  lock <- file.path(out_dir, ".margot-client.lock")
  staged_input <- file.path(lock, "staged-input.json")
  staged_report <- file.path(lock, "report.json")
  writeLines('{"input":"old"}', input)
  writeLines('{"report":"old"}', report)
  stale_policy <- file.path(out_dir, "tables", "policies.csv")
  writeLines("policy_name", stale_policy)
  paths <- c(paths, stale_policy)
  before <- tools::md5sum(c(input, report, paths))
  files <- mock_run_client()
  replace <- function(export_csv = FALSE) {
    files$margot_rs_run(list(run = "new"), out_dir, overwrite = TRUE, export_csv = export_csv, bin = "")
  }
  check_rollback <- function() {
    stopifnot(identical(tools::md5sum(c(input, report, paths)), before), !dir.exists(lock))
  }

  # the executable can finish writing its report and then fail to sync the directory
  files$.margot_rs_call <- function(bin, args, stdout) {
    writeLines('{"run":"new"}', args[[4L]])
    stopifnot(identical(args, c("run", staged_input, "--out", staged_report)))
    stop("margot-rs run exited 1: directory sync failed")
  }
  expect_error(replace(TRUE), "directory sync failed")
  check_rollback()

  # export reads the published report; an export error must roll back both JSON files
  files$.margot_rs_call <- function(bin, args, stdout) {
    if (args[[1L]] == "run") return(writeLines('{"run":"new"}', args[[4L]]))
    stopifnot(identical(args, c("export", report, "--out-dir", normalizePath(file.path(out_dir, "tables")), "--overwrite")),
              identical(jsonlite::read_json(report)$run, "new"))
    stop("margot-rs export exited 1")
  }
  expect_error(replace(TRUE), "margot-rs export exited 1")
  check_rollback()

  files$.margot_rs_call <- function(bin, args, stdout) writeLines('{"run":"new"}', args[[4L]])
  files$file.rename <- function(from, to) {
    if (identical(from, staged_report)) {
      stopifnot(!any(file.exists(paths)))
      return(FALSE)
    }
    file.rename(from, to)
  }
  expect_error(replace(), "cannot publish report.json")
  check_rollback()

  # refuse one move after the executable succeeds; all previous outputs must survive
  files$file.rename <- function(from, to) {
    allow <- basename(from) != "support.csv"
    moved <- logical(length(from))
    moved[allow] <- file.rename(from[allow], to[allow])
    moved
  }
  expect_error(suppressWarnings(replace()), "cannot complete overwrite")
  check_rollback()

  # refuse deletion only after the new report is visible
  files$file.rename <- base::file.rename
  files$unlink <- function(x, ...) {
    if (any(startsWith(basename(x), ".estimates.csv-"))) {
      stopifnot(identical(jsonlite::read_json(report)$run, "new"), !any(file.exists(paths)))
      return(1L)
    }
    unlink(x, ...)
  }
  warning_text <- NULL
  result <- withCallingHandlers(replace(), warning = function(w) {
    warning_text <<- conditionMessage(w)
    invokeRestart("muffleWarning")
  })
  stopifnot(identical(result$run, "new"), startsWith(warning_text, "cannot delete retired CSV files"))
  expect_error(margot_rs_read_tables(out_dir), "Missing exported CSV tables")
}

test_shim <- function(root) {
  # the package tarball includes the repository shim as a test fixture
  fixture <- if (file.exists("r/margot_rs_client.R")) "r/margot_rs_client.R" else "fixtures/margot_rs_client.R"
  checkout <- file.path(root, "shim checkout")
  sources <- file.path(checkout, "margotrs", "R")
  dir.create(sources, recursive = TRUE)
  shim <- file.path(checkout, "margot_rs_client.R")
  stopifnot(file.copy(fixture, shim))
  writeLines("loaded_client <- TRUE", file.path(sources, "client.R"))
  writeLines("loaded_presets <- TRUE", file.path(sources, "presets.R"))
  writeLines("loaded_lmtp <- TRUE", file.path(sources, "lmtp.R"))
  check_source <- function(path, chdir = FALSE) {
    target <- new.env(parent = baseenv())
    source(path, local = target, chdir = chdir)
    stopifnot(isTRUE(target$loaded_client), isTRUE(target$loaded_presets), isTRUE(target$loaded_lmtp))
  }
  path <- normalizePath(shim, winslash = "/")
  check_source(paste0("file://", path))
  check_source(path, chdir = TRUE)
  if (.Platform$OS.type != "windows") {
    alias <- file.path(root, "alias.R")
    stopifnot(file.symlink(shim, alias))
    check_source(paste0("file://", alias))

    # some base R versions open localhost URLs as literal, relative filenames
    cwd <- setwd(root)
    on.exit(setwd(cwd))
    encoded <- utils::URLencode(path)
    literal <- paste0("localhost", encoded)
    dir.create(dirname(literal), recursive = TRUE)
    stopifnot(file.copy(shim, literal))
    check_source(paste0("file://localhost", encoded))
  }
  stopifnot(unlink(file.path(sources, "client.R")) == 0L)
  expect_error(check_source(shim), "Install margotrs and call library(margotrs), or source this file from a complete repository checkout")
}

test_atomic_publish <- function(root) {
  out_dir <- file.path(root, "atomic publish")
  input <- file.path(out_dir, "input.json")
  report <- file.path(out_dir, "report.json")
  files <- mock_run_client()
  run <- function(overwrite = FALSE) {
    files$margot_rs_run(list(value = 1L), out_dir, overwrite = overwrite, export_csv = FALSE, bin = "")
  }
  contents <- function() list.files(out_dir, all.files = TRUE, no.. = TRUE)
  files$.margot_rs_call <- function(bin, args, stdout) writeLines('{"run":"new"}', args[[4L]])

  files$file.link <- function(...) FALSE
  expect_error(run(), "cannot publish input.json: target exists or filesystem does not support atomic no-replace hard links")
  stopifnot(!length(contents()))

  # another writer creates the destination just before the hard link
  other <- charToRaw('{"writer":"other"}\r\n')
  files$file.link <- function(from, to) {
    if (basename(to) == collision) writeBin(other, to)
    base::file.link(from, to)
  }
  for (collision in c("input.json", "report.json")) {
    dest <- file.path(out_dir, collision)
    expect_error(run(), paste("cannot publish", collision))
    stopifnot(identical(contents(), collision),
              identical(readBin(dest, "raw", n = file.size(dest)), other), unlink(dest) == 0L)
  }

  if (.Platform$OS.type != "windows") {
    missing <- file.path(root, "missing")
    files$file.link <- function(from, to) {
      stopifnot(file.symlink(missing, to))
      base::file.link(from, to)
    }
    expect_error(run(), "cannot publish input.json")
    stopifnot(identical(contents(), "input.json"), identical(Sys.readlink(input), missing),
              !file.exists(missing), unlink(input) == 0L)
  }

  files$file.link <- function(...) FALSE
  writeBin(other, input)
  writeBin(other, report)
  run(overwrite = TRUE)
  stopifnot(identical(contents(), c("input.json", "report.json")),
            identical(jsonlite::read_json(input), list(value = 1L)),
            identical(jsonlite::read_json(report), list(run = "new")))
}

test_batch_libraries <- function(args) {
  prepare <- function() do.call(margot_rs_prepare_multi_wave_batch_input, args)
  real <- margot_rs_library("trees_4fam", "continuous")
  binary <- margot_rs_library("trees_4fam", "binary")
  args$config$terminal <- real
  expect_error(prepare(), "'ridge' for terminal (binary)")
  args$outcomes[[1L]]$terminal <- binary
  batch <- prepare()
  stopifnot(identical(batch$config$terminal, real), identical(batch$config$outcome_kind, "continuous"),
            identical(batch$outcomes[[1L]]$terminal, binary), is.null(batch$outcomes[[2L]]$terminal))
  args$config$outcome_kind <- "binary"
  expect_error(prepare(), "'ridge' for terminal (binary)")
  args$config$outcome_kind <- "continuous"
  stopifnot(identical(prepare(), batch))

  args$outcomes[[1L]]$stage_one <- binary
  expect_error(prepare(), "'logistic' for stage_one")
  args$outcomes[[1L]]$stage_one <- real
  args$outcomes[[1L]]$observation_final <- real
  expect_error(prepare(), "'ridge' for observation_final")
  args$outcomes[[1L]]$observation_final <- binary
  overrides <- prepare()$outcomes[[1L]]
  stopifnot(identical(overrides$stage_one, real), identical(overrides$observation_final, binary))

  # no endpoint inherits the shared terminal, and no shared kind is declared
  args$config$outcome_kind <- NULL
  args$outcomes <- args$outcomes[1L]
  stopifnot(identical(prepare()$config$terminal, real))
  args$outcomes[[1L]]["outcome_kind"] <- list(NULL)
  expect_error(prepare(), "outcome_kind must be continuous or binary")
}

test_client_inputs <- function(root) {
  # every cluster contains all exposure histories and all dropout times
  d <- expand.grid(unit = seq_len(16L), a = 0:1, b = 0:1, c = 0:1, last = 0:3)
  d$id <- seq_len(nrow(d))
  d$w <- 1L + d$unit %% 2L
  d$r2 <- d$last >= 1L
  d$r3 <- d$last >= 2L
  d$r4 <- d$last == 3L
  d$b[!d$r2] <- NA_integer_
  d$c[!d$r3] <- NA_integer_
  d$score2 <- ifelse(d$r3, 1 + d$b, NA_real_)
  d$event2 <- ifelse(d$r3, d$b, NA_integer_)
  d$event3 <- ifelse(d$r4, d$c, NA_integer_)
  d$r4_score <- d$r4 & d$a == 1L
  d$score3 <- ifelse(d$r4_score, 1 + d$b + d$c, NA_real_)

  average <- list(list(algorithm = "mean"))
  config <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 42L,
                 combiner = "simplex", profile = "uncapped_reference", inference = "interval_required",
                 weight_mechanism = "known_baseline_rule", record_timings = TRUE,
                 skip_identity_exposure_laws = TRUE, exposure = average, observation = average,
                 terminal = average, stage_one = average)
  shared <- list(data = d, id = "id", cluster = "unit", weight = "w", exposure_domain = 0:1,
                 natural = 0:1, shift = c(1L, 1L), config = config, weight_dependencies = "w")
  two <- c(shared, list(exposures = c("a", "b"), masks = c("r2", "r3"), baseline = "w"))
  continuous <- do.call(margot_rs_prepare_input, c(two, list(outcome = "score2")))
  binary <- do.call(margot_rs_prepare_input, c(two, list(outcome = "event2", outcome_kind = "binary")))
  stopifnot(identical(continuous$schema_version, 1L), identical(binary$config$outcome_kind, "binary"))
  prepare_trim <- function(config) {
    args <- c(two, list(outcome = "score2"))
    args$config <- config
    do.call(margot_rs_prepare_input, args)$config
  }
  stopifnot(identical(prepare_trim(config)$profile, "uncapped_reference"),
            is.null(prepare_trim(config)$trim))
  explicit <- config
  explicit$profile <- NULL
  stopifnot(identical(prepare_trim(explicit)$trim, 0.999))
  for (trim in c(1, 0.999, 0.99)) {
    explicit$trim <- trim
    stopifnot(identical(prepare_trim(explicit)$trim, trim))
  }
  for (invalid_trim in list(NULL, NA_real_, NaN, Inf, -Inf, 0, -1, 1.01, "0.99", TRUE, c(0.99, 1), matrix(0.99))) {
    explicit["trim"] <- list(invalid_trim)
    expect_error(prepare_trim(explicit), "trim must be a single finite number")
  }
  explicit$profile <- "pooled_quantile99"
  explicit$trim <- 0.999
  expect_error(prepare_trim(explicit), "profile and trim disagree")
  explicit$trim <- 0.99
  stopifnot(identical(prepare_trim(explicit)$profile, explicit$profile),
            identical(prepare_trim(explicit)$trim, explicit$trim))
  invalid <- two
  invalid$data$r3[1L] <- TRUE
  expect_error(do.call(margot_rs_prepare_input, c(invalid, list(outcome = "score2"))), "monotone")
  args <- c(two, list(outcome = "score2"))
  args$config$record_timings <- matrix(TRUE, 1L, 1L)
  expect_error(do.call(margot_rs_prepare_input, args), "record_timings must be TRUE or FALSE")
  args$config <- config
  args$exposure_domain <- matrix(0:1, ncol = 1L)
  expect_error(do.call(margot_rs_prepare_input, args), "distinct integer exposure levels")
  args$exposure_domain <- 0:1
  for (policy in list(matrix(0:1, ncol = 1L), list(0:1, array(0:1, c(1L, 2L, 1L))))) {
    args$shift <- policy
    expect_error(do.call(margot_rs_prepare_input, args), "invalid policy images")
  }
  prepare_role <- function(role, algorithm, kind = "continuous") {
    args <- two
    args$config[[role]] <- list(list(algorithm = algorithm))
    args$outcome_kind <- kind
    args$outcome <- if (kind == "binary") "event2" else "score2"
    do.call(margot_rs_prepare_input, args)
  }
  expect_error(prepare_role("terminal", "ridge", "binary"), "'ridge' for terminal (binary)")
  expect_error(prepare_role("terminal", "logistic"), "'logistic' for terminal (continuous)")
  for (role in c("observation", "observation_r3", "terminal", "stage_one")) {
    expect_error(prepare_role(role, "proportional_odds"), paste0("'proportional_odds' for ", role))
  }
  expect_error(prepare_role("exposure", list(xbart = list(n_trees = 2L))), "'xbart' for exposure")
  expect_error(prepare_role("stage_one", list(typo = list())), "'typo' for stage_one")
  for (bad in list(list("ridge"), list(forest = list(), xbart = list()), c("ridge", "mean"))) {
    expect_error(prepare_role("stage_one", bad), "one algorithm name for stage_one")
  }
  for (algorithm in list(list(lasso = list(standardize = TRUE)), list(elastic_net = list(alpha = 0.5, standardize = TRUE)))) {
    stopifnot(identical(prepare_role("stage_one", algorithm, "binary")$config$stage_one[[1L]]$algorithm, algorithm))
  }

  three <- c(shared, list(exposures = c("a", "b", "c"), covariates_by_occasion = list("w", character(), character())))
  three$shift <- list(0:1, c(1L, 1L), c(1L, 1L))
  multi <- do.call(margot_rs_prepare_multi_wave_input, c(three, list(outcome = "event3",
      outcome_kind = "binary", masks = c("r2", "r3", "r4"))))
  stopifnot(identical(multi$schema_version, 2L), length(multi$cohort$observation_masks) == 4L,
            identical(as.character(multi$cohort$history_map[[3L]]), c("w", "A1", "A2")))
  specs <- list(list(name = "event", outcome_kind = "binary", outcome = "event3", final_mask = "r4"),
                list(name = "score", outcome_kind = "continuous", outcome = "score3", final_mask = "r4_score"))
  batch_args <- c(three, list(masks = c("r2", "r3"), outcomes = specs))
  test_batch_libraries(batch_args)
  batch <- do.call(margot_rs_prepare_multi_wave_batch_input, batch_args)
  stopifnot(identical(batch$schema_version, 2L), length(batch$shared$observation_masks) == 3L,
            identical(batch$outcomes[[1L]]$final_mask, I(d$r4)),
            identical(batch$outcomes[[2L]]$final_mask, I(d$r4_score)))
  batch_args$config$profile <- NULL
  stopifnot(identical(do.call(margot_rs_prepare_multi_wave_batch_input, batch_args)$config$trim, 0.999))
  batch_args$config$profile <- "uncapped_reference"
  batch_args$config$trim <- 0.99
  expect_error(do.call(margot_rs_prepare_multi_wave_batch_input, batch_args), "profile and trim disagree")
  batch_args$config$trim <- NULL
  batch_args$outcomes[[2L]]$name <- "event"
  expect_error(do.call(margot_rs_prepare_multi_wave_batch_input, batch_args), "unique")

  # weight = NULL emits unit weights, known_baseline_rule, and empty weight_dependencies
  unweighted <- c(two, list(outcome = "score2"))
  unweighted$weight <- NULL
  unweighted$weight_dependencies <- NULL
  unweighted$config$weight_mechanism <- NULL
  unweighted$config$skip_identity_exposure_laws <- NULL
  prep_u <- do.call(margot_rs_prepare_input, unweighted)
  stopifnot(identical(as.numeric(prep_u$cohort$baseline_population_weight), rep(1, nrow(d))),
            identical(prep_u$config$weight_mechanism, "known_baseline_rule"),
            identical(as.character(prep_u$cohort$weight_dependencies), character(0)),
            identical(prep_u$config$skip_identity_exposure_laws, TRUE))
  unweighted$config$skip_identity_exposure_laws <- FALSE
  stopifnot(identical(do.call(margot_rs_prepare_input, unweighted)$config$skip_identity_exposure_laws, FALSE))
  unweighted$config$skip_identity_exposure_laws <- TRUE
  unweighted$config$fail_on_degraded_exposure_law <- TRUE
  stopifnot(identical(do.call(margot_rs_prepare_input, unweighted)$config$fail_on_degraded_exposure_law, TRUE))
  unweighted$config$fail_on_degraded_exposure_law <- "yes"
  expect_error(do.call(margot_rs_prepare_input, unweighted), "fail_on_degraded_exposure_law must be TRUE or FALSE")
  unweighted$config$fail_on_degraded_exposure_law <- NULL
  unweighted$weight_dependencies <- "w"
  expect_error(do.call(margot_rs_prepare_input, unweighted), "non-empty weight_dependencies")
  unweighted$weight_dependencies <- NULL
  unweighted$config$weight_mechanism <- "estimated"
  expect_error(do.call(margot_rs_prepare_input, unweighted), "known_baseline_rule")

  # unweighted multi-wave and batch builders
  u_multi <- c(three, list(outcome = "event3", outcome_kind = "binary", masks = c("r2", "r3", "r4")))
  u_multi$weight <- NULL
  u_multi$weight_dependencies <- NULL
  u_multi$config$weight_mechanism <- NULL
  prep_um <- do.call(margot_rs_prepare_multi_wave_input, u_multi)
  stopifnot(identical(as.numeric(prep_um$cohort$baseline_population_weight), rep(1, nrow(d))),
            identical(prep_um$config$weight_mechanism, "known_baseline_rule"))
  u_batch <- c(three, list(masks = c("r2", "r3"), outcomes = specs))
  u_batch$weight <- NULL
  u_batch$weight_dependencies <- NULL
  u_batch$config$weight_mechanism <- NULL
  prep_ub <- do.call(margot_rs_prepare_multi_wave_batch_input, u_batch)
  stopifnot(identical(as.numeric(prep_ub$shared$baseline_population_weight), rep(1, nrow(d))),
            identical(prep_ub$config$weight_mechanism, "known_baseline_rule"))
  u_batch$weight_dependencies <- "w"
  expect_error(do.call(margot_rs_prepare_multi_wave_batch_input, u_batch), "non-empty weight_dependencies")

  # supplied weight column with interval_required rejects omitted, unknown, or estimated weight_mechanism
  for (bad_mech in list(NULL, "unknown", "estimated")) {
    bad_w <- c(two, list(outcome = "score2"))
    bad_w$config$inference <- "interval_required"
    bad_w$config["weight_mechanism"] <- list(bad_mech)
    expect_error(do.call(margot_rs_prepare_input, bad_w), "interval_required with a weight column")
  }
  # named or attributed character scalars (including jsonlite::unbox and S3 classes) must not bypass or falsely trip the weight guard
  s3_wrap <- function(s) structure(s, class = "enum_label", label = "attr")
  for (wrap in list(function(s) c(tag = s), function(s) structure(s, label = "attr"), jsonlite::unbox, s3_wrap)) {
    attr_bad <- c(two, list(outcome = "score2"))
    attr_bad$config$inference <- wrap("interval_required")
    attr_bad$config$weight_mechanism <- wrap("unknown")
    expect_error(do.call(margot_rs_prepare_input, attr_bad), "interval_required with a weight column")
    attr_ok <- c(two, list(outcome = "score2"))
    attr_ok$config$inference <- wrap("interval_required")
    attr_ok$config$weight_mechanism <- wrap("known_baseline_rule")
    prep_attr <- do.call(margot_rs_prepare_input, attr_ok)
    stopifnot(identical(prep_attr$config$inference, "interval_required"),
              identical(prep_attr$config$weight_mechanism, "known_baseline_rule"))
    attr_unweighted <- unweighted
    attr_unweighted$config$weight_mechanism <- wrap("known_baseline_rule")
    stopifnot(identical(do.call(margot_rs_prepare_input, attr_unweighted)$config$weight_mechanism, "known_baseline_rule"))
  }
  ok_point <- c(two, list(outcome = "score2"))
  ok_point$config$inference <- "point_allowed"
  ok_point$config$weight_mechanism <- "unknown"
  ok_point$weight_dependencies <- NULL
  stopifnot(identical(do.call(margot_rs_prepare_input, ok_point)$config$weight_mechanism, "unknown"))

  if (!nzchar(Sys.getenv("MARGOT_RS_BIN"))) {
    message("Skipping live margot executable tests because MARGOT_RS_BIN is unset.")
    return(invisible(NULL))
  }

  # small tree counts exercise the candidate wire format in the executable
  continuous$config$terminal <- margot_rs_library("five_fam_xbart", "continuous", n_trees = 2L, n_rounds = 2L,
                                                   xbart_trees = 2L, xbart_burn_in = 0L, xbart_sweeps = 1L)
  continuous$config$exposure <- margot_rs_library("exposure_nonlinear", n_trees = 2L, n_rounds = 2L)
  continuous$config$observation <- margot_rs_library("observation_nonlinear", n_trees = 2L, n_rounds = 2L)
  score <- margot_rs_run(continuous, file.path(root, "score"), report_detail = "compact")
  estimates <- margot_rs_read_tables(score)$estimates
  stopifnot(inherits(score, "margot_rs_result"), is.finite(score$contrast$point),
            all(estimates$regularisation_status == "untrimmed"),
            identical(estimates$regularisation_note, rep(NA_character_, 3L)),
            identical(estimates$untrimmed_correction_shift, rep(NA_real_, 3L)),
            isTRUE(all.equal(estimates$point[estimates$estimand == "contrast"], score$contrast$point)))

  out_dir <- dirname(score$paths$report)
  old_paths <- unlist(score$paths)
  before <- tools::md5sum(old_paths)
  other <- file.path(out_dir, "tables", "notes.csv")
  writeLines("keep", other)
  replace <- function(input) margot_rs_run(input, out_dir, overwrite = TRUE, export_csv = FALSE, report_detail = "compact")
  invalid <- binary
  invalid$schema_version <- 999L
  expect_error(replace(invalid), "unsupported run input schema")
  stopifnot(identical(tools::md5sum(old_paths), before), identical(margot_rs_read_tables(out_dir)$estimates, estimates))
  replacement <- replace(binary)
  stopifnot(identical(jsonlite::read_json(replacement$paths$report)$config$outcome_kind, "binary"),
            !length(replacement$paths$tables), !any(file.exists(score$paths$tables)), identical(readLines(other), "keep"))
  expect_error(margot_rs_read_tables(out_dir), "Missing exported CSV tables")

  binary$config$terminal <- margot_rs_library("five_fam_xbart", "binary", n_trees = 2L, n_rounds = 2L,
                                              xbart_trees = 2L, xbart_burn_in = 0L, xbart_sweeps = 1L)
  binary$config$record_timings <- FALSE
  binary$config$inference <- "point_only"
  event <- margot_rs_run(binary, file.path(root, "event"))
  rr <- event$risk_ratio$ratio
  event_tables <- margot_rs_read_tables(event)
  estimates <- event_tables$estimates
  uncertainty <- estimates[c("standard_error", "ci_low", "ci_high")]
  stopifnot(is.finite(rr), isTRUE(all.equal(rr, event$shift$point / event$natural$point)),
            identical(margot_rs_read_tables(file.path(root, "event")), event_tables),
            identical(event_tables$timings, data.frame(phase = character(), seconds = numeric(), resumed_component = character())),
            all(vapply(uncertainty, identical, logical(1), rep(NA_real_, nrow(estimates)))),
            all(c("2/forest", "3/hist_gbm", "4/xbart") %in% event_tables$learning$candidate[!event_tables$learning$failed]),
            isTRUE(all.equal(estimates$point[estimates$estimand == "risk_ratio"], rr)))

  checkpoints <- file.path(root, "checkpoints")
  first <- margot_rs_run_batch(batch, file.path(root, "batch"), checkpoint_dir = checkpoints, report_detail = "compact")
  # change only the continuous response so the binary checkpoint remains reusable
  batch$outcomes[[2L]]$outcome <- I(2 * as.numeric(batch$outcomes[[2L]]$outcome))
  resumed <- margot_rs_run_batch(batch, file.path(root, "resumed"), checkpoint_dir = checkpoints, report_detail = "compact")
  tables <- margot_rs_read_tables(resumed)
  observed <- tables$support[tables$support$occasion == 3L, ]
  stopifnot(inherits(resumed, "margot_rs_batch_result"),
            identical(resumed$batch_timings$resumed_outcomes, list("event")),
            identical(resumed$outcomes$event, first$outcomes$event),
            isTRUE(all.equal(resumed$outcomes$score$natural$point, 2 * first$outcomes$score$natural$point)),
            identical(sort(unique(tables$estimates$outcome)), c("event", "score")),
            isTRUE(all.equal(tables$estimates$point[tables$estimates$estimand == "risk_ratio"], 2)),
            nrow(tables$support) == 12L, nrow(observed) == 4L,
            all(observed$observed[observed$outcome == "event"] == sum(d$r4)),
            all(observed$observed[observed$outcome == "score"] == sum(d$r4_score)),
            nrow(tables$learning) > 0L, "event" %in% tables$timings$resumed_component)
}

test_print_run_recovery <- function() {
  run <- structure(list(status = "completed", schema_version = 2L, timings = list(total_seconds = 1)),
                   class = "margot_rs_result")
  counts <- list(recovered_shared_laws = 6L, recovered_terminal_observation_laws = 2L,
                 recovered_terminal_outcome_laws = 0L)
  text <- capture.output(print(run))
  stopifnot("Elapsed 1 seconds" %in% text, !any(grepl("resumed|Recovered", text)))
  for (timings in list(c(run$timings, counts), c(run$timings, list(law_recovery = counts)))) {
    run$timings <- timings
    text <- capture.output(print(run))
    stopifnot("Recovered laws: 6 shared, 2 terminal observation, 0 terminal outcome" %in% text,
              !any(grepl("components resumed", text, fixed = TRUE)))
  }
  run$schema_version <- 1L
  run$timings <- list(total_seconds = 1, resumed_components = list("shared_fold_0.json"))
  stopifnot("Elapsed 1 seconds; 1 components resumed" %in% capture.output(print(run)))

  run$degraded_exposure_laws <- list(list(
    task = "outer/0/g/2",
    failed_candidates = list("1/proportional_odds"),
    failure_reasons = list("MissingClasses"),
    surviving_candidates = list("0/mean")
  ))
  text <- capture.output(print(run))
  stopifnot(any(grepl("Warning: degraded exposure laws", text, fixed = TRUE)),
            any(grepl("outer/0/g/2", text, fixed = TRUE)))

  batch <- structure(list(
    trim = 0.999,
    regularisation_status = "trimmed_ratio_cap",
    outcomes = list(
      a = list(
        contrast = list(point = 0.25, standard_error = 0.05, confidence_interval = list(0.15, 0.35)),
        degraded_exposure_laws = run$degraded_exposure_laws
      ),
      b = list(
        contrast = list(point = -0.1, standard_error = NULL, confidence_interval = NULL),
        interval_unavailable_reasons = list("point_only_requested")
      )
    )
  ), class = "margot_rs_batch_result")
  btext <- capture.output(print(batch))
  stopifnot(any(grepl("SE 0.05  95% CI [0.15, 0.35]", btext, fixed = TRUE)),
            any(grepl("95% CI unavailable: point_only_requested", btext, fixed = TRUE)),
            any(grepl("Warning: degraded exposure laws", btext, fixed = TRUE)))
}

test_positivity <- function(root) {
  data <- expand.grid(a1 = 0:1, a2 = 0:1, d = 0:1, cluster = 1:8)
  data$id <- sprintf("audit-%03d", seq_len(nrow(data)))
  data$w <- 1
  data$r1 <- TRUE
  data$r2 <- data$d == 1L
  data$a2[!data$r2] <- NA_integer_
  config <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 17L, combiner = "simplex",
                 exposure = list(list(algorithm = "mean")), trim = 0.99)
  args <- list(data = data, id = "id", weight = "w", exposures = "a1",
               covariates_by_occasion = list(character()), exposure_domain = 0:1,
               observation_masks = "complete", cluster = "cluster", config = config,
               policies = list("001" = margot_rs_policy_risk_ratio_ipsi(1L, 2),
                               "NA" = c(1L, 1L), natural = margot_rs_policy_kernel(diag(2))))
  complete <- do.call(margot_rs_prepare_positivity_input, args)
  unweighted_pos <- args
  unweighted_pos$weight <- NULL
  prep_upos <- do.call(margot_rs_prepare_positivity_input, unweighted_pos)
  stopifnot(identical(as.numeric(prep_upos$cohort$baseline_population_weight), rep(1, nrow(data))))
  unweighted_pos$weight_dependencies <- "a1"
  expect_error(do.call(margot_rs_prepare_positivity_input, unweighted_pos), "non-empty weight_dependencies")
  stopifnot(identical(complete$cohort$observation_masks$kind, "complete"),
            identical(complete$policies[["001"]], margot_rs_policy_risk_ratio_ipsi(1L, 2)),
            identical(complete$policies[["NA"]]$kind, "deterministic_map"),
            identical(complete$policies$natural$kind, "kernel"),
            length(complete$cohort$observation_reason) == 0L)
  expect_error(margot_rs_policy_risk_ratio_ipsi(1L, c(1, NA_real_)), "finite positive")
  expect_error(margot_rs_policy_kernel(matrix(0, 2, 2)), "row-stochastic")
  expect_error(margot_rs_policy_map(0:1, list(0:1)), "images or by_occasion")
  for (field in c("outcome", "outcome_kind", "terminal", "stage_one")) {
    bad <- args
    bad$config[[field]] <- list()
    expect_error(do.call(margot_rs_prepare_positivity_input, bad), field)
  }
  bad <- args
  bad$data$a1[[1L]] <- NA_integer_
  expect_error(do.call(margot_rs_prepare_positivity_input, bad), "missing reached value")
  bad <- args
  bad$data$history <- NA_real_
  bad$covariates_by_occasion <- list("history")
  expect_error(do.call(margot_rs_prepare_positivity_input, bad), "missing reached value")
  bad <- args
  bad$config$observation <- config$exposure
  expect_error(do.call(margot_rs_prepare_positivity_input, bad), "requires explicit masks")
  args$exposures <- c("a1", "a2")
  args$covariates_by_occasion <- list(character(), character())
  expect_error(do.call(margot_rs_prepare_positivity_input, args), "missing reached value")
  args$observation_masks <- c("r1", "r2")
  args$config$observation <- config$exposure
  args$config["trim"] <- list(NULL)
  args$config$report_detail <- "full"
  args$policies[["001"]] <- margot_rs_policy_risk_ratio_ipsi(1L, c(2, 0.5))
  explicit <- do.call(margot_rs_prepare_positivity_input, args)
  stopifnot(identical(explicit$cohort$observation_masks$kind, "explicit"),
            length(explicit$cohort$observation_masks$masks) == 2L,
            length(explicit$cohort$observation_reason) == 1L, is.null(explicit$config$trim))
  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping live positivity checks because the margot-rs executable is unavailable.")
    return(invisible(NULL))
  }
  one <- margot_rs_positivity(complete, file.path(root, "complete"), bin = bin)
  checkpoint <- file.path(root, "positivity-laws")
  two <- margot_rs_positivity(explicit, file.path(root, "explicit"), bin = bin,
                              checkpoint_dir = checkpoint)
  stopifnot(inherits(one, "margot_rs_positivity_result"), identical(one$report_detail, "compact"),
            is.null(one$cross_fitted_laws), identical(two$report_detail, "full"),
            length(two$cross_fitted_laws) == nrow(data), is.null(two$policies[["001"]]$preview_cap),
            identical(one$baseline$censoring_mode, "complete"), identical(two$baseline$censoring_mode, "explicit"),
            length(two$observation_laws) == 1L, one$policies[["001"]]$occasions[[1L]]$prevalence[[2L]]$implied_shifted_prevalence == 0.75,
            two$policies[["001"]]$occasions[[2L]]$prevalence[[2L]]$implied_shifted_prevalence == 0.25)
  tables <- margot_rs_read_tables(one)
  stopifnot(identical(names(tables), c("policies", "support", "exposure_levels", "learning", "timings")),
            identical(margot_rs_read_tables(dirname(one$paths$report)), tables),
            identical(tables$policies$policy_name, c("001", "NA", "natural")),
            is.double(tables$exposure_levels$level), is.double(tables$support$weighted_brier_score),
            any(grepl("Blocking reasons", capture.output(print(one)), fixed = TRUE)))
  out_dir <- dirname(two$paths$report)
  positivity_only <- two$paths$tables[c("policies", "exposure_levels")]
  data$r3 <- data$r2
  data$score <- ifelse(data$r3, 1 + data$a2, NA_real_)
  run_config <- c(config, list(observation = config$exposure, terminal = config$exposure,
                               stage_one = config$exposure, inference = "point_only", record_timings = TRUE))
  input <- margot_rs_prepare_multi_wave_input(data, "id", "w", c("a1", "a2"), list(character(), character()),
      outcome = "score", masks = c("r2", "r3"), exposure_domain = 0:1, natural = 0:1, shift = c(1L, 1L),
      config = run_config, cluster = "cluster", weight_dependencies = character())
  run <- margot_rs_run(input, out_dir, overwrite = TRUE, bin = bin, checkpoint_dir = checkpoint)
  stopifnot(!any(file.exists(positivity_only)), identical(margot_rs_read_tables(out_dir), margot_rs_read_tables(run)),
            identical(run$exposure_law_digests, two$exposure_law_digests),
            run$timings$recovered_shared_laws == 6L,
            "Recovered laws: 6 shared, 0 terminal observation, 0 terminal outcome" %in% capture.output(print(run)),
            length(list.files(file.path(checkpoint, "laws", "v3"), pattern = "^law_")) > 6L)
  writeLines("policy_name", positivity_only[["policies"]])
  stopifnot(identical(margot_rs_read_tables(out_dir), margot_rs_read_tables(run)))

  replacement <- margot_rs_positivity(explicit, out_dir, overwrite = TRUE, bin = bin, report_detail = "compact")
  estimates <- run$paths$tables[["estimates"]]
  stopifnot(!file.exists(estimates), identical(replacement$report_detail, "compact"), is.null(replacement$cross_fitted_laws))
  writeLines("estimand", estimates)
  stopifnot(identical(margot_rs_read_tables(out_dir), margot_rs_read_tables(replacement)))
  expect_error(margot_rs_read_tables(dirname(estimates)), "Ambiguous CSV layout")
  expect_error(margot_rs_positivity(explicit, out_dir, bin = bin, report_detail = "f"), "report_detail must be full or compact")

  checkout <- file.path(root, "positivity-checkout")
  dir.create(checkout)
  dir.create(file.path(checkout, ".git"))
  expect_error(margot_rs_positivity(complete, checkout, bin = bin), "Git checkout")
  expect_error(margot_rs_positivity(complete, file.path(root, "external-audit"), bin = bin,
                                   checkpoint_dir = file.path(checkout, "laws")), "Git checkout")
}

test_lmtp_workflow_and_adapters <- function(root) {
  # Synthetic 3-wave dataset with unequal weights, unequal cluster sizes, shuffled rows,
  # monotone attrition, and both binary and continuous outcomes.
  set.seed(20261204L)
  cluster_sizes <- rep(c(16L, 24L, 32L, 48L), length.out = 20L)
  n <- sum(cluster_sizes)
  cluster <- rep(sprintf("cl_%02d", seq_along(cluster_sizes)), times = cluster_sizes)
  w_base <- rep(seq(0.6, 2.4, length.out = length(cluster_sizes)), times = cluster_sizes) *
    stats::runif(n, 0.7, 1.4)
  l0 <- stats::rnorm(n)
  a1 <- as.integer(stats::rbinom(n, 1L, stats::plogis(0.3 * l0)))
  r2 <- stats::rbinom(n, 1L, stats::plogis(1.4 + 0.2 * l0)) == 1L
  l1 <- ifelse(r2, 0.4 * l0 + 0.3 * a1 + stats::rnorm(n, sd = 0.7), NA_real_)
  a2_latent <- as.integer(stats::rbinom(n, 1L, stats::plogis(-0.1 + 0.3 * a1 + 0.2 * l0)))
  a2 <- ifelse(r2, a2_latent, NA_integer_)
  r3 <- r2 & (stats::rbinom(n, 1L, stats::plogis(1.3 + 0.2 * l0)) == 1L)
  l2 <- ifelse(r3, 0.3 * ifelse(r2, l1, 0) + 0.3 * a2_latent + stats::rnorm(n, sd = 0.7), NA_real_)
  a3_latent <- as.integer(stats::rbinom(n, 1L, stats::plogis(-0.1 + 0.3 * a2_latent + 0.2 * l0)))
  a3 <- ifelse(r3, a3_latent, NA_integer_)
  r4 <- r3 & (stats::rbinom(n, 1L, stats::plogis(1.2 + 0.2 * l0)) == 1L)
  y_cont <- ifelse(r4, 1.5 + 0.4 * l0 + 0.5 * a1 + 0.6 * a2_latent + 0.8 * a3_latent + stats::rnorm(n, sd = 0.6), NA_real_)
  y_bin <- ifelse(r4, as.integer(stats::rbinom(n, 1L, stats::plogis(-0.8 + 0.4 * l0 + 0.4 * a1 + 0.5 * a2_latent + 0.7 * a3_latent))), NA_integer_)
  d <- data.frame(
    pid = sprintf("p_%04d", seq_len(n)),
    cl = cluster,
    wt = w_base,
    l0 = l0, l1 = l1, l2 = l2,
    a1 = a1, a2 = a2, a3 = a3,
    r2 = r2, r3 = r3, r4 = r4,
    y_cont = y_cont, y_bin = y_bin,
    stringsAsFactors = FALSE
  )
  # Shuffle row order deliberately to verify canonical alignment.
  d <- d[sample.int(nrow(d)), , drop = FALSE]
  rownames(d) <- NULL

  shifts <- list(shift_up = c(1L, 1L), shift_down = c(0L, 0L))
  out_dir <- file.path(root, "lmtp_workflow")

  # Offline fail-closed validation checks.
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), c("y_cont", "y_bin"),
                              outcome_kinds = NULL, shifts = shifts, exposure_domain = 0:1,
                              seed = 1L, out_dir = out_dir, bin = ""), "outcome_kinds")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), c("y_cont", "y_bin"),
                              outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
                              shifts = shifts, exposure_domain = 0:1,
                              seed = NULL, out_dir = out_dir, bin = ""), "seed")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = list(natural = c(1L, 1L)),
                              exposure_domain = 0:1, seed = 1L, out_dir = out_dir, bin = ""), "shift names")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = list(null = c(1L, 1L)),
                              exposure_domain = 0:1, seed = 1L, out_dir = out_dir, bin = ""), "shift names")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = list(NATURAL = c(1L, 1L)),
                              exposure_domain = 0:1, seed = 1L, out_dir = out_dir, bin = ""), "shift names")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = list(Up = c(1L, 1L), up = c(0L, 0L)),
                              exposure_domain = 0:1, seed = 1L, out_dir = out_dir, bin = ""), "case-insensitively")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts,
                              exposure_domain = NULL, seed = 1L, out_dir = out_dir, bin = ""), "exposure_domain")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous",
                              shifts = list(up = margot_rs_policy_map(c(1L, 1L))),
                              exposure_domain = NULL, seed = 1L, out_dir = out_dir, bin = ""), "exposure_domain")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous",
                              shifts = list(up = margot_rs_policy_kernel(matrix(c(0, 1, 0, 1), 2, 2, byrow = TRUE))),
                              exposure_domain = NULL, seed = 1L, out_dir = out_dir, bin = ""), "exposure_domain")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = c("r2", "r3", "r4"), folds = 2.5,
                              seed = 1L, out_dir = out_dir, bin = ""), "whole number")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = c("r2", "r3", "r4"), inner_folds = 2.5,
                              seed = 1L, out_dir = out_dir, bin = ""), "whole number")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = c("r2", "r3", "r4"), nesting_depth_limit = 0.5,
                              seed = 1L, out_dir = out_dir, bin = ""), "whole number")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = NULL, seed = 1L, out_dir = out_dir, bin = ""), "supply censoring explicitly")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = c("r2", "r3", "r4"), final_masks = "r4",
                              seed = 1L, out_dir = out_dir, bin = ""), "final_masks = NULL")
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", shifts = shifts, exposure_domain = 0:1,
                              censoring = c("r2", "r3", "r4"), learner_args = list(typo = 1L),
                              seed = 1L, out_dir = out_dir, bin = ""), "unknown learner_args")

  # Package namespace must not leak unprefixed %||% or isTRUE_vec helpers.
  ns_names <- ls(asNamespace("margotrs"), all.names = TRUE)
  stopifnot(!("%||%" %in% ns_names), !("isTRUE_vec" %in% ns_names))

  # Synthetic unit tests for same-fit precision, RR range/unavailability, degraded gate, tol, and key collisions.
  make_synth_fit <- function(p_nat = 0.5, p_shift = 0.6, d_nat = c(u1 = -0.1, u2 = 0.1),
                             d_shift = c(u1 = 0.2, u2 = -0.2), contrast_pt = p_shift - p_nat,
                             contrast_se = sqrt(stats::var(d_shift - d_nat) / length(d_nat)),
                             rr_reasons = character(0), degraded = list()) {
    structure(list(
      status = "completed_with_interval",
      cohort_digest = "cd", fold_digest = "fd", sampling_unit = "cluster", independent_units = length(d_nat),
      config = list(outcome_kind = "binary", trim = 0.99),
      regularisation_status = "trimmed_approximate_interval",
      interval_unavailable_reasons = list(),
      degraded_exposure_laws = degraded,
      natural = list(point = p_nat, standard_error = sqrt(stats::var(d_nat) / length(d_nat)), unit_d = as.list(d_nat)),
      shift = list(point = p_shift, standard_error = sqrt(stats::var(d_shift) / length(d_shift)), unit_d = as.list(d_shift)),
      contrast = list(point = contrast_pt, standard_error = contrast_se),
      risk_ratio = if (length(rr_reasons)) list(interval_unavailable_reasons = as.list(rr_reasons)) else NULL
    ), class = "margot_rs_result")
  }
  # Same-fit additive contrast preserves paired precision without 1e16 cancellation,
  # including when pairing an eif report with a full report of the same fit.
  hi_fit <- make_synth_fit(p_nat = 1e16, p_shift = 1e16, contrast_pt = 1.0, contrast_se = 0.5)
  hi_full <- hi_fit
  hi_full$natural$participant_d <- list(p1 = -0.1, p2 = 0.1)
  hi_full$shift$participant_d <- list(p1 = 0.2, p2 = -0.2)
  stopifnot(identical(margot_rs_contrast(hi_fit, type = "additive")$estimates$estimate, 1.0),
            identical(margot_rs_contrast(hi_fit, type = "additive", arm_x = "natural", arm_ref = "shift")$estimates$estimate, -1.0),
            identical(margot_rs_contrast(hi_fit, type = "additive", arm_x = "s", arm_ref = "n")$estimates$estimate, 1.0),
            identical(margot_rs_contrast(hi_full, ref = hi_fit, type = "additive")$estimates$estimate, 1.0))
  # Cross-fit contrasts between distinct standalone fits must never borrow the other fit's stored contrast or RR reason.
  fit_x <- make_synth_fit(p_nat = 0.4, p_shift = 0.6, contrast_pt = 0.2, rr_reasons = "risk_ratio_interval_out_of_range")
  fit_r <- make_synth_fit(p_nat = 0.5, p_shift = 0.8, contrast_pt = 0.3)
  stopifnot(abs(margot_rs_contrast(fit_x, ref = fit_r, type = "additive")$estimates$estimate - 0.1) < 1e-12,
            abs(margot_rs_contrast(fit_x, ref = fit_r, type = "rr")$estimates$estimate - 1.2) < 1e-12)
  if (requireNamespace("ife", quietly = TRUE)) {
    lx <- margot_rs_as_lmtp(fit_x, arm = "shift")
    lr <- margot_rs_as_lmtp(fit_r, arm = "natural")
    stopifnot(abs(margot_rs_contrast(lx, ref = lr, type = "additive")$estimates$estimate - 0.1) < 1e-12,
              abs(margot_rs_contrast(lx, ref = lr, type = "rr")$estimates$estimate - 1.2) < 1e-12)
  }
  # Legacy participant_d-only fits with swapped arm EIFs must not falsely match as same-fit.
  legacy_a <- structure(list(
    status = "completed_with_interval",
    cohort_digest = "cd", fold_digest = "fd", sampling_unit = "participant", independent_units = 2L,
    config = list(outcome_kind = "continuous", trim = 1.0),
    regularisation_status = "untrimmed", interval_unavailable_reasons = list(), degraded_exposure_laws = list(),
    natural = list(point = 0.5, standard_error = 0.5, participant_d = list(p1 = -0.5, p2 = 0.5)),
    shift = list(point = 0.6, standard_error = 0.5, participant_d = list(p1 = 0.5, p2 = -0.5)),
    contrast = list(point = 0.1, standard_error = 1.0)
  ), class = "margot_rs_result")
  legacy_b <- legacy_a
  legacy_b$natural$participant_d <- list(p1 = 0.5, p2 = -0.5)
  legacy_b$shift$participant_d <- list(p1 = -0.5, p2 = 0.5)
  stopifnot(abs(margot_rs_contrast(legacy_a, ref = legacy_b, type = "additive")$estimates$std.error) < 1e-12)
  if (requireNamespace("ife", quietly = TRUE)) {
    la_s <- margot_rs_as_lmtp(legacy_a, arm = "shift")
    lb_n <- margot_rs_as_lmtp(legacy_b, arm = "natural")
    stopifnot(abs(margot_rs_contrast(la_s, ref = lb_n, type = "additive")$estimates$std.error) < 1e-12)
  }
  # RR contrast honours stored unavailability reasons and rejects overflow to [0, Inf].
  rr_unavail <- make_synth_fit(rr_reasons = "risk_ratio_interval_out_of_range")
  expect_error(margot_rs_contrast(rr_unavail, type = "rr"), "risk_ratio_interval_out_of_range")
  rr_overflow <- make_synth_fit(p_nat = 1.0, p_shift = 1000.0, d_nat = c(u1 = 0, u2 = 0), d_shift = c(u1 = -1e6, u2 = 1e6))
  expect_error(margot_rs_contrast(rr_overflow, type = "rr"), "risk_ratio_interval_out_of_range")
  # Degraded exposure law refused by default unless allow_degraded = TRUE.
  deg_fit <- make_synth_fit(degraded = list(list(task = "fold1/g2", failed_candidates = list("1/po"),
                                                 failure_reasons = list("err"), surviving_candidates = list("0/mean"))))
  expect_error(margot_rs_contrast(deg_fit), "degraded exposure law")
  stopifnot(is.finite(margot_rs_contrast(deg_fit, allow_degraded = TRUE)$estimates$estimate))
  if (requireNamespace("ife", quietly = TRUE)) {
    expect_error(margot_rs_as_lmtp(make_synth_fit(), tol = NA_real_), "tol must be")
    expect_error(margot_rs_as_lmtp(deg_fit), "degraded exposure law")
    l_deg <- margot_rs_as_lmtp(deg_fit, allow_degraded = TRUE)
    expect_error(margot_rs_contrast(l_deg, ref = l_deg), "degraded exposure")
    deg_nuis_fit <- make_synth_fit()
    deg_nuis_fit$degraded_nuisance_laws <- list(list(task = "outer/0/m2", failed_candidates = list("1/ridge"),
                                                     failure_reasons = list("err"), surviving_candidates = list("0/mean")))
    expect_error(margot_rs_as_lmtp(deg_nuis_fit), "degraded nuisance law")
    l_deg_nuis <- margot_rs_as_lmtp(deg_nuis_fit, allow_degraded = TRUE)
    expect_error(margot_rs_contrast(l_deg_nuis, ref = l_deg_nuis), "degraded nuisance")
    stopifnot(is.finite(margot_rs_contrast(l_deg_nuis, ref = l_deg_nuis, allow_degraded = TRUE)$estimates$estimate))
    # Document and check finite-cluster centring convention against native ife:
    # equal cluster weights agree; unequal cluster sizes (1 and 2) with constant score 1 differ (0 vs 1/3).
    ife_uncentred <- ife::influence_func_estimate(x = 1, eif = c(1, 1, 1), weights = c(1, 1, 1), id = c("c1", "c2", "c2"))
    ife_centred <- ife::influence_func_estimate(x = 1, eif = c(0, 0), weights = c(1, 1), id = c("c1", "c2"))
    stopifnot(abs(ife_uncentred@std_error - 1 / 3) < 1e-12, abs(ife_centred@std_error) < 1e-12)
  }
  # Pairwise contrast key collision and margot_lmtp_effects() lookup ambiguity rejected in margot_rs_as_margot_lmtp.
  coll_batch <- function(nm) {
    structure(list(status = "completed", outcomes = list(y = make_synth_fit()), failed_outcomes = list()),
              class = "margot_rs_batch_result")
  }
  coll_lmtp <- structure(list(shifts = list(a = coll_batch("a"), b_vs_c = coll_batch("b_vs_c"),
                                            a_vs_b = coll_batch("a_vs_b"), c = coll_batch("c"))),
                         class = "margot_rs_lmtp_result")
  expect_error(margot_rs_as_margot_lmtp(coll_lmtp, include_pairwise = TRUE), "colliding shift names")
  ambig_lmtp <- structure(list(shifts = list(a = coll_batch("a"), b = coll_batch("b"), y_b = coll_batch("y_b"))),
                          class = "margot_rs_lmtp_result")
  expect_error(margot_rs_as_margot_lmtp(ambig_lmtp, include_pairwise = TRUE), "ambiguous margot contrast lookup")
  trail_lmtp <- structure(list(shifts = list(a = coll_batch("a"), b_vs_ = coll_batch("b_vs_"), b = coll_batch("b"))),
                          class = "margot_rs_lmtp_result")
  expect_error(margot_rs_as_margot_lmtp(trail_lmtp, include_pairwise = TRUE), "ambiguous margot contrast lookup")

  # A directory or FIFO at a later shift's CSV path must be rejected before fitting even when overwrite = TRUE.
  bad_dest_out <- file.path(root, "bad_dest_out")
  dir.create(file.path(bad_dest_out, "shift_down", "tables", "estimates.csv"), recursive = TRUE)
  expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                              outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
                              censoring = c("r2", "r3", "r4"), shifts = shifts, exposure_domain = 0:1,
                              seed = 1L, out_dir = bad_dest_out, overwrite = TRUE, bin = ""),
               "not a regular file")
  if (.Platform$OS.type != "windows" && nzchar(Sys.which("mkfifo"))) {
    fifo_out <- file.path(root, "fifo_dest_out")
    dir.create(file.path(fifo_out, "shift_down", "tables"), recursive = TRUE)
    if (system2("mkfifo", shQuote(file.path(fifo_out, "shift_down", "tables", "estimates.csv"))) == 0L) {
      expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                                  outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
                                  censoring = c("r2", "r3", "r4"), shifts = shifts, exposure_domain = 0:1,
                                  seed = 1L, out_dir = fifo_out, overwrite = TRUE, bin = ""),
                   "not a regular file")
    }
  }

  # Symlinked shared tables/ destinations across distinct shift directories are rejected before fitting.
  if (.Platform$OS.type != "windows") {
    sym_out <- file.path(root, "sym_tables_out")
    shared_tab <- file.path(root, "shared_tables_target")
    dir.create(file.path(sym_out, "shift_up"), recursive = TRUE)
    dir.create(file.path(sym_out, "shift_down"), recursive = TRUE)
    dir.create(shared_tab, recursive = TRUE)
    file.symlink(shared_tab, file.path(sym_out, "shift_up", "tables"))
    file.symlink(shared_tab, file.path(sym_out, "shift_down", "tables"))
    expect_error(margot_rs_lmtp(d, "pid", c("a1", "a2", "a3"), "y_cont",
                                outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
                                censoring = c("r2", "r3", "r4"), shifts = shifts, exposure_domain = 0:1,
                                seed = 1L, out_dir = sym_out, bin = ""), "tables directories must resolve to distinct")
  }

  # Directory diagnostics must succeed when valid CSVs live at the root alongside an empty tables/ subdir.
  diag_dir <- file.path(root, "diag_root_csv")
  dir.create(file.path(diag_dir, "tables"), recursive = TRUE)
  writeLines(c("estimand,scale,point,standard_error,ci_low,ci_high,interval_available,unavailable_reasons",
               "natural,mean,0.5,0.1,0.3,0.7,true,",
               "shift,mean,0.6,0.1,0.4,0.8,true,",
               "contrast,difference,0.1,0.05,0.0,0.2,true,"), file.path(diag_dir, "estimates.csv"))
  writeLines(c("arm,occasion,reached,observed,effective_sample_size",
               "natural,1,10,10,10", "shift,1,10,10,10"), file.path(diag_dir, "support.csv"))
  writeLines(c("role,fold,candidate,weight,failed",
               "g1,1,0/mean,1,false"), file.path(diag_dir, "learning.csv"))
  writeLines(c("phase,seconds,count,resumed_component",
               "total,0.1,,"), file.path(diag_dir, "timings.csv"))
  d_root <- margot_rs_diagnostics(diag_dir)
  stopifnot(nrow(d_root$support) == 2L, nrow(d_root$learners) == 1L)

  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    message("Skipping live LMTP workflow and adapter parity tests because MARGOT_RS_BIN is unset.")
    return(invisible(NULL))
  }

  fit <- margot_rs_lmtp(
    data = d,
    id = "pid",
    exposures = c("a1", "a2", "a3"),
    outcomes = c("y_cont", "y_bin"),
    outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
    baseline = "l0",
    time_varying = list("l1", "l2"),
    censoring = c("r2", "r3"),
    final_masks = "r4",
    shifts = shifts,
    exposure_domain = 0:1,
    weight = "wt",
    weight_mechanism = "known_baseline_rule",
    weight_dependencies = character(0),
    cluster = "cl",
    preset = "linear",
    exposure_preset = "exposure_linear",
    observation_preset = "observation_linear",
    folds = 2L,
    inner_folds = 2L,
    trim = 0.99,
    inference = "interval_required",
    seed = 77L,
    threads = 2L,
    out_dir = out_dir,
    checkpoint_dir = file.path(root, "lmtp_cp"),
    report_detail = "eif",
    bin = bin
  )
  stopifnot(inherits(fit, "margot_rs_lmtp_result"),
            identical(names(fit$shifts), c("shift_up", "shift_down")),
            nrow(fit$failed_outcomes) == 0L,
            any(grepl("margot-rs LMTP workflow (2 shifts, 2 outcomes)", capture.output(print(fit)), fixed = TRUE)))

  # Second shift must reuse shared exposure/observation and terminal laws from .law_store.
  bt2 <- fit$shifts$shift_down$batch_timings
  stopifnot(bt2$shared_fit_count == 0L,
            bt2$recovered_shared_laws > 0L,
            bt2$recovered_terminal_observation_laws > 0L,
            bt2$recovered_terminal_outcome_laws > 0L)

  # Native tidy effects table joins log_standard_error onto risk_ratio and leaves arm p_value NA.
  eff <- margot_rs_effects(fit)
  rr_rows <- eff[eff$estimand == "risk_ratio", , drop = FALSE]
  arm_rows <- eff[eff$estimand %in% c("natural", "shift"), , drop = FALSE]
  stopifnot(nrow(rr_rows) == 2L,
            all(is.finite(rr_rows$standard_error)),
            all(is.finite(rr_rows$p_value)),
            all(is.na(arm_rows$p_value)))

  # Diagnostics deduplicate shared exposure laws across the 2 outcomes.
  diag <- margot_rs_diagnostics(fit)
  stopifnot(all(c("top_1pct_contrast_variance_share", "untrimmed_correction_shift") %in% names(diag$support)),
            any(diag$learners$scope == "shared"),
            all(diag$learners$n_fits[diag$learners$scope == "shared"] == 2L))

  # Base-R margot_rs_contrast matches Rust's paired additive & binary RR SE/CI to 1e-10.
  for (y in c("y_cont", "y_bin")) {
    rust_fit <- fit$shifts$shift_up$outcomes[[y]]
    c_add <- margot_rs_contrast(fit, type = "additive", outcome = y, shift_x = "shift_up")
    stopifnot(abs(c_add$estimates$estimate - rust_fit$contrast$point) < 1e-10,
              abs(c_add$estimates$std.error - rust_fit$contrast$standard_error) < 1e-10,
              abs(c_add$estimates$conf.low - rust_fit$contrast$confidence_interval[[1L]]) < 1e-10,
              abs(c_add$estimates$conf.high - rust_fit$contrast$confidence_interval[[2L]]) < 1e-10)
  }
  rust_bin <- fit$shifts$shift_up$outcomes$y_bin
  c_rr <- margot_rs_contrast(fit, type = "rr", outcome = "y_bin", shift_x = "shift_up")
  stopifnot(abs(c_rr$estimates$estimate - rust_bin$risk_ratio$ratio) < 1e-10,
            abs(c_rr$estimates$std.error - rust_bin$risk_ratio$log_standard_error) < 1e-10,
            abs(c_rr$estimates$conf.low - rust_bin$risk_ratio$confidence_interval[[1L]]) < 1e-10,
            abs(c_rr$estimates$conf.high - rust_bin$risk_ratio$confidence_interval[[2L]]) < 1e-10)

  # Cross-shift contrast (shift_up vs shift_down) and fail-closed shift_ref with ref = NULL.
  expect_error(margot_rs_contrast(fit, outcome = "y_cont", shift_x = "shift_up", shift_ref = "shift_down"),
               "supply ref")
  c_cross <- margot_rs_contrast(fit, ref = fit, type = "additive", arm_x = "shift", arm_ref = "shift",
                                outcome = "y_cont", shift_x = "shift_up", shift_ref = "shift_down")
  stopifnot(is.finite(c_cross$estimates$std.error), c_cross$estimates$std.error > 0)

  # Pinned lmtp 1.5.4 / ife 0.2.5 exact SE/CI parity acceptance gate.
  if (requireNamespace("ife", quietly = TRUE) && requireNamespace("lmtp", quietly = TRUE)) {
    for (y in c("y_cont", "y_bin")) {
      rust_fit <- fit$shifts$shift_up$outcomes[[y]]
      l_shift <- margot_rs_as_lmtp(fit, arm = "shift", outcome = y, shift = "shift_up")
      l_nat <- margot_rs_as_lmtp(fit, arm = "natural", outcome = y, shift = "shift_up")
      stopifnot(identical(class(l_shift), "lmtp"), identical(class(l_nat), "lmtp"))
      lc_add <- lmtp::lmtp_contrast(l_shift, ref = l_nat, type = "additive")
      stopifnot(abs(lc_add$estimates$estimate - rust_fit$contrast$point) < 1e-10,
                abs(lc_add$estimates$std.error - rust_fit$contrast$standard_error) < 1e-10,
                abs(lc_add$estimates$conf.low - rust_fit$contrast$confidence_interval[[1L]]) < 1e-10,
                abs(lc_add$estimates$conf.high - rust_fit$contrast$confidence_interval[[2L]]) < 1e-10)
    }
    l_bin_s <- margot_rs_as_lmtp(fit, arm = "shift", outcome = "y_bin", shift = "shift_up")
    l_bin_n <- margot_rs_as_lmtp(fit, arm = "natural", outcome = "y_bin", shift = "shift_up")
    lc_rr <- lmtp::lmtp_contrast(l_bin_s, ref = l_bin_n, type = "rr")
    stopifnot(abs(lc_rr$estimates$estimate - rust_bin$risk_ratio$ratio) < 1e-10,
              abs(lc_rr$estimates$std.error - rust_bin$risk_ratio$log_standard_error) < 1e-10,
              abs(lc_rr$estimates$conf.low - rust_bin$risk_ratio$confidence_interval[[1L]]) < 1e-10,
              abs(lc_rr$estimates$conf.high - rust_bin$risk_ratio$confidence_interval[[2L]]) < 1e-10)

    # Cross-shift lmtp_contrast must match margot_rs_contrast to 1e-10.
    l_up <- margot_rs_as_lmtp(fit, arm = "shift", outcome = "y_cont", shift = "shift_up")
    l_dn <- margot_rs_as_lmtp(fit, arm = "shift", outcome = "y_cont", shift = "shift_down")
    lc_cross <- lmtp::lmtp_contrast(l_up, ref = l_dn, type = "additive")
    stopifnot(abs(lc_cross$estimates$estimate - c_cross$estimates$estimate) < 1e-10,
              abs(lc_cross$estimates$std.error - c_cross$estimates$std.error) < 1e-10,
              abs(lc_cross$estimates$conf.low - c_cross$estimates$conf.low) < 1e-10,
              abs(lc_cross$estimates$conf.high - c_cross$estimates$conf.high) < 1e-10)
  }

  # margot container round-trip (additive + pairwise).
  mc <- margot_rs_as_margot_lmtp(fit, contrast_scale = "additive", include_pairwise = TRUE)
  stopifnot(all(c("models", "contrasts", "individual_tables", "combined_tables") %in% names(mc)),
            "combined_outcomes_shift_up_vs_null" %in% names(mc$combined_tables),
            "combined_outcomes_shift_up_vs_shift_down" %in% names(mc$combined_tables))
  if (requireNamespace("margot", quietly = TRUE) &&
      exists("margot_lmtp_effects", envir = asNamespace("margot"), inherits = FALSE)) {
    me <- margot::margot_lmtp_effects(mc)
    stopifnot(is.data.frame(me), nrow(me) >= 4L, all(c("y_cont", "y_bin") %in% me$outcome),
              all(is.finite(me$estimate)), all(is.finite(me$standard_error)))
    # Verify exact numeric agreement between margot_lmtp_effects() and margot_rs_contrast().
    me_up_cont <- me[me$outcome == "y_cont" & grepl("shift_up_vs_null$", me$contrast), , drop = FALSE]
    c_up_cont <- margot_rs_contrast(fit, type = "additive", outcome = "y_cont", shift_x = "shift_up")$estimates
    stopifnot(nrow(me_up_cont) == 1L,
              abs(me_up_cont$estimate - c_up_cont$estimate) < 1e-10,
              abs(me_up_cont$standard_error - c_up_cont$std.error) < 1e-10)
  }

  # Point-only and compact fits must refuse adapter & contrast conversion (no fabricated intervals).
  fit_po <- margot_rs_lmtp(
    data = d, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = "y_cont",
    outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
    censoring = c("r2", "r3", "r4"), shifts = list(up = c(1L, 1L)), exposure_domain = 0:1,
    weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
    cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
    observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
    inference = "point_only", seed = 77L, out_dir = file.path(root, "lmtp_po"),
    law_store_dir = fit$meta$law_store_dir, report_detail = "eif", bin = bin
  )
  expect_error(margot_rs_contrast(fit_po, outcome = "y_cont", shift_x = "up"), "unavailable")
  if (requireNamespace("ife", quietly = TRUE)) {
    expect_error(margot_rs_as_lmtp(fit_po, outcome = "y_cont", shift = "up"), "unavailable")
  }
  fit_compact <- margot_rs_lmtp(
    data = d, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = "y_cont",
    outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
    censoring = c("r2", "r3", "r4"), shifts = list(up = c(1L, 1L)), exposure_domain = 0:1,
    weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
    cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
    observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
    inference = "interval_required", seed = 77L, out_dir = file.path(root, "lmtp_compact"),
    law_store_dir = fit$meta$law_store_dir, report_detail = "compact", bin = bin
  )
  expect_error(margot_rs_contrast(fit_compact, outcome = "y_cont", shift_x = "up"), "neither unit_d nor participant_d")
  if (requireNamespace("ife", quietly = TRUE)) {
    expect_error(margot_rs_as_lmtp(fit_compact, outcome = "y_cont", shift = "up"), "neither unit_d nor participant_d")
  }

  # Partial batch isolation via margot_rs_run_batch(continue_on_outcome_error = TRUE).
  d_bad <- d
  d_bad$r4_bad <- d_bad$r4 & FALSE
  d_bad$y_bad <- NA_real_
  bad_batch <- margot_rs_prepare_multi_wave_batch_input(
    data = d_bad, id = "pid", weight = "wt", exposures = c("a1", "a2", "a3"),
    covariates_by_occasion = list("l0", "l1", "l2"),
    outcomes = list(
      list(name = "y_bad", outcome_kind = "continuous", outcome = "y_bad", final_mask = "r4_bad"),
      list(name = "y_cont", outcome_kind = "continuous", outcome = "y_cont", final_mask = "r4")
    ),
    cluster = "cl", masks = c("r2", "r3"), exposure_domain = 0:1,
    natural = 0:1, shift = c(1L, 1L),
    config = list(
      outer_folds = 2L, inner_folds = 2L, root_seed = 77L, combiner = "simplex",
      trim = 0.99, inference = "interval_required", weight_mechanism = "known_baseline_rule",
      report_detail = "eif", record_timings = TRUE,
      exposure = margot_rs_library("exposure_linear"),
      observation = margot_rs_library("observation_linear"),
      terminal = margot_rs_library("linear", "continuous"),
      stage_one = margot_rs_library("linear", "continuous")
    ),
    weight_dependencies = character(0)
  )
  warn_msg <- NULL
  partial <- withCallingHandlers(
    margot_rs_run_batch(bad_batch, file.path(root, "partial_batch"), bin = bin,
                        law_store_dir = fit$meta$law_store_dir, continue_on_outcome_error = TRUE),
    warning = function(w) {
      warn_msg <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  stopifnot(identical(partial$status, "partial"),
            identical(names(partial$outcomes), "y_cont"),
            identical(names(partial$failed_outcomes), "y_bad"),
            grepl("y_bad", warn_msg, fixed = TRUE),
            any(grepl("Failed outcomes (1):", capture.output(print(partial)), fixed = TRUE)))
  expect_error(margot_rs_effects(partial), "allow_partial = TRUE")
  stopifnot(nrow(margot_rs_effects(partial, allow_partial = TRUE)) > 0L)

  # High-level margot_rs_lmtp(..., continue_on_outcome_error = TRUE) isolates endpoint-local validation errors
  # (invalid binary value 2 and non-monotone final mask) while completing valid endpoints.
  d_iso <- d
  d_iso$y_bad_bin <- d_iso$y_bin
  obs_idx <- which(d_iso$r4)[[1L]]
  d_iso$y_bad_bin[[obs_idx]] <- 2L
  d_iso$r4_nonmono <- d_iso$r4
  dropped_idx <- which(!d_iso$r3)[[1L]]
  d_iso$r4_nonmono[[dropped_idx]] <- TRUE
  d_iso$y_nonmono <- d_iso$y_cont
  d_iso$y_nonmono[[dropped_idx]] <- 1.0
  d_iso[["__batch__"]] <- d_iso$y_cont
  nbsp_name <- "bad\u00a0"
  d_iso[[nbsp_name]] <- d_iso$y_cont
  iso_warn <- character()
  fit_iso <- withCallingHandlers(
    margot_rs_lmtp(
      data = d_iso, id = "pid", exposures = c("a1", "a2", "a3"),
      outcomes = c("y_bad_bin", "y_nonmono", "l0", "__batch__", nbsp_name, "y_cont"),
      outcome_kinds = stats::setNames(
        c("binary", "continuous", "continuous", "continuous", "continuous", "continuous"),
        c("y_bad_bin", "y_nonmono", "l0", "__batch__", nbsp_name, "y_cont")
      ),
      baseline = "l0", time_varying = list("l1", "l2"),
      censoring = c("r2", "r3"),
      final_masks = stats::setNames(
        c("r4", "r4_nonmono", "r4", "r4", "r4", "r4"),
        c("y_bad_bin", "y_nonmono", "l0", "__batch__", nbsp_name, "y_cont")
      ),
      shifts = list(up = c(1L, 1L)), exposure_domain = 0:1,
      weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
      cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
      observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
      trim = 0.99, inference = "interval_required", seed = 77L,
      out_dir = file.path(root, "lmtp_iso"), law_store_dir = fit$meta$law_store_dir,
      continue_on_outcome_error = TRUE, bin = bin
    ),
    warning = function(w) {
      iso_warn <<- c(iso_warn, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  expected_failed <- c("y_bad_bin", "y_nonmono", "l0", "__batch__", nbsp_name)
  stopifnot(identical(names(fit_iso$shifts$up$outcomes), "y_cont"),
            setequal(fit_iso$failed_outcomes$outcome, expected_failed),
            identical(fit_iso$shifts$up$status, "partial"),
            length(iso_warn) >= 1L)
  expect_error(margot_rs_effects(fit_iso), "allow_partial = TRUE")
  # Published report.json on disk, directory readers and Rust CLI inspect must all agree on partial status.
  iso_dir <- dirname(fit_iso$shifts$up$paths$report)
  expect_error(margot_rs_effects(iso_dir), "allow_partial = TRUE")
  stopifnot(nrow(margot_rs_effects(iso_dir, allow_partial = TRUE)) > 0L)
  iso_inspected <- margot_rs_inspect(fit_iso$shifts$up$paths$report, format = "json", bin = bin)
  stopifnot(identical(iso_inspected$status, "partial"),
            setequal(names(iso_inspected$failed_outcomes), expected_failed))

  # Overwriting an output directory on disk must not mutate an existing in-memory result object's effects.
  eff_before <- margot_rs_effects(fit)
  writeLines("corrupted,header", fit$shifts$shift_up$paths$tables[["estimates"]])
  stopifnot(identical(margot_rs_effects(fit), eff_before))

  # Plain shift vectors and tagged margot_rs_policy_map() enforce identical unseen-destination positivity checks.
  d_unseen <- d
  d_unseen$a1[] <- 0L
  d_unseen$a2[] <- 0L
  d_unseen$a3[] <- 0L
  expect_error(
    margot_rs_lmtp(
      data = d_unseen, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = "y_cont",
      outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
      censoring = c("r2", "r3", "r4"), shifts = list(up = c(1L, 1L)), exposure_domain = 0:1,
      weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
      cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
      observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
      seed = 77L, out_dir = file.path(root, "unseen_plain"), bin = bin
    ),
    "zero fitted mass at policy-demanded destination"
  )
  expect_error(
    margot_rs_lmtp(
      data = d_unseen, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = "y_cont",
      outcome_kinds = "continuous", baseline = "l0", time_varying = list("l1", "l2"),
      censoring = c("r2", "r3", "r4"), shifts = list(up = margot_rs_policy_map(c(1L, 1L))),
      exposure_domain = 0:1, weight = "wt", weight_mechanism = "known_baseline_rule",
      weight_dependencies = character(0), cluster = "cl", preset = "linear",
      exposure_preset = "exposure_linear", observation_preset = "observation_linear",
      folds = 2L, inner_folds = 2L, seed = 77L, out_dir = file.path(root, "unseen_tagged"), bin = bin
    ),
    "zero fitted mass at policy-demanded destination"
  )
  # Plain deterministic shift vector normalises to tagged deterministic_map in margot_rs_lmtp().
  stopifnot(identical(fit$shifts$shift_up$outcomes$y_cont$policy_kind$shift, "deterministic_map"))

  # margot_rs_as_margot_lmtp(contrast_scale = "rr", allow_partial = TRUE) skips outcomes with unavailable RR.
  fit_rr_mix <- fit
  fit_rr_mix$shifts$shift_up$outcomes$y_cont$natural$point <- -1.0
  rr_warn <- character()
  mc_rr <- withCallingHandlers(
    margot_rs_as_margot_lmtp(fit_rr_mix, contrast_scale = "rr", allow_partial = TRUE),
    warning = function(w) {
      rr_warn <<- c(rr_warn, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  stopifnot(length(rr_warn) >= 1L,
            identical(rownames(mc_rr$combined_tables$combined_outcomes_shift_up_vs_null), "y_bin"),
            is.data.frame(attr(mc_rr, "unavailable_contrasts")),
            nrow(attr(mc_rr, "unavailable_contrasts")) >= 1L,
            "y_cont" %in% attr(mc_rr, "unavailable_contrasts")$outcome)
  expect_error(margot_rs_as_margot_lmtp(fit_rr_mix, contrast_scale = "rr", allow_partial = FALSE), "strictly positive")

  # EIF adapters also fail closed on degraded nuisance laws unless allow_degraded = TRUE.
  fit_deg_nuis <- fit
  fit_deg_nuis$shifts$shift_up$outcomes$y_cont$degraded_nuisance_laws <- list(list(task = "outer/0/q/3"))
  expect_error(margot_rs_as_lmtp(fit_deg_nuis, outcome = "y_cont", shift = "shift_up"), "degraded nuisance law")
  stopifnot(is.list(margot_rs_as_lmtp(fit_deg_nuis, outcome = "y_cont", shift = "shift_up", allow_degraded = TRUE)))
  diag_sum <- margot_rs_diagnostics(fit)$summary
  stopifnot(all(c("requested_nesting_depth", "chain_bound", "min_exposure_prob",
                  "min_policy_destination_prob", "min_observation_prob",
                  "combiner_fallback_count", "nuisance_audit_performed") %in% names(diag_sum)),
            all(isTRUE(diag_sum$nuisance_audit_performed[[1L]])),
            all(diag_sum$combiner_fallback_count == 0L))
  eff_in_mem <- margot_rs_effects(fit)
  stopifnot("interval_status" %in% names(eff_in_mem),
            all(eff_in_mem$interval_status %in% c("nominal", "approximate_binding_trim", "unavailable")))
  eff_dir <- margot_rs_effects(file.path(fit$meta$out_dir, "shift_down"))
  stopifnot("interval_status" %in% names(eff_dir),
            identical(eff_dir$interval_status, eff_in_mem$interval_status[eff_in_mem$shift == "shift_down"]))

  # Disk-backed > 64 MiB loader (forced via threshold = 1 byte) must preserve 100% parity
  # across print(), margot_rs_effects(), margot_rs_diagnostics(), margot_rs_as_lmtp(),
  # margot_rs_contrast(), and margot_rs_as_margot_lmtp() on Full reports, and fail loudly on errors.
  fit_full_mem <- margot_rs_lmtp(
    data = d, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = c("y_cont", "y_bin"),
    outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
    baseline = "l0", time_varying = list("l1", "l2"), censoring = c("r2", "r3", "r4"),
    shifts = list(up = c(1L, 1L), down = c(0L, 0L)), exposure_domain = 0:1,
    weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
    cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
    observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
    trim = 0.99, inference = "interval_required", seed = 77L,
    report_detail = "full", out_dir = file.path(root, "full_mem"),
    law_store_dir = fit$meta$law_store_dir, bin = bin
  )
  old_thresh <- options(margot_rs.disk_backed_full_threshold_bytes = 1L)
  on.exit(options(old_thresh), add = TRUE)
  fit_full_disk <- margot_rs_lmtp(
    data = d, id = "pid", exposures = c("a1", "a2", "a3"), outcomes = c("y_cont", "y_bin"),
    outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
    baseline = "l0", time_varying = list("l1", "l2"), censoring = c("r2", "r3", "r4"),
    shifts = list(up = c(1L, 1L), down = c(0L, 0L)), exposure_domain = 0:1,
    weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = character(0),
    cluster = "cl", preset = "linear", exposure_preset = "exposure_linear",
    observation_preset = "observation_linear", folds = 2L, inner_folds = 2L,
    trim = 0.99, inference = "interval_required", seed = 77L,
    report_detail = "full", out_dir = file.path(root, "full_disk"),
    law_store_dir = fit$meta$law_store_dir, bin = bin
  )
  stopifnot(isTRUE(attr(fit_full_disk$shifts$up, "margot_rs_disk_backed_full")),
            identical(capture.output(print(fit_full_disk)), capture.output(print(fit_full_mem))),
            identical(margot_rs_effects(fit_full_disk), margot_rs_effects(fit_full_mem)),
            identical(margot_rs_diagnostics(fit_full_disk)$summary, margot_rs_diagnostics(fit_full_mem)$summary))
  lmtp_mem <- margot_rs_as_lmtp(fit_full_mem, outcome = "y_cont", shift = "up")
  lmtp_disk <- margot_rs_as_lmtp(fit_full_disk, outcome = "y_cont", shift = "up")
  stopifnot(isTRUE(all.equal(lmtp_disk$estimate@x, lmtp_mem$estimate@x, tolerance = 1e-15)),
            isTRUE(all.equal(lmtp_disk$estimate@std_error, lmtp_mem$estimate@std_error, tolerance = 1e-15)),
            isTRUE(all.equal(lmtp_disk$estimate@eif, lmtp_mem$estimate@eif, tolerance = 1e-15)))
  ctr_mem <- margot_rs_contrast(fit_full_mem, fit_full_mem, outcome = "y_cont", arm_ref = "shift", shift_x = "up", shift_ref = "down")
  ctr_disk <- margot_rs_contrast(fit_full_disk, fit_full_disk, outcome = "y_cont", arm_ref = "shift", shift_x = "up", shift_ref = "down")
  stopifnot(isTRUE(all.equal(ctr_disk$estimates, ctr_mem$estimates, tolerance = 1e-15)))
  ml_mem <- margot_rs_as_margot_lmtp(fit_full_mem)
  ml_disk <- margot_rs_as_margot_lmtp(fit_full_disk)
  stopifnot(isTRUE(all.equal(ml_disk$combined_tables, ml_mem$combined_tables, tolerance = 1e-15)))
  # Corrupt > threshold report must fail loudly (never silently fall back to full R JSON parsing).
  bad_big <- file.path(root, "bad_big_report.json")
  writeLines("{corrupt_json_trunc", bad_big)
  expect_error(margotrs:::.margot_rs_read_report(bad_big, bin = bin), "inspect --format json --include-eif failed")
  options(old_thresh)

  # Deduplicated batch combiner_fallback_count + [approximate_binding_trim] print badge.
  fake_cb <- fit$shifts$shift_up
  fake_cb$shared_learning <- list(list(task = "outer/0/g/1", combination = list(combiner_fallback = TRUE)))
  fake_cb$outcomes$y_cont$combiner_fallback_count <- 2L
  fake_cb$outcomes$y_bin$combiner_fallback_count <- 1L
  stopifnot(identical(margot_rs_diagnostics(fake_cb)$summary$combiner_fallback_count, 2L))
  fake_cb$outcomes$y_cont$interval_status <- "approximate_binding_trim"
  fake_cb$outcomes$y_cont$trim_binding_warning <- TRUE
  stopifnot(any(grepl("[approximate_binding_trim]", capture.output(print(fake_cb)), fixed = TRUE)))

  # Crash-safe R client lock recovery matrix (all 5 cases):
  this_host <- as.character(Sys.info()[["nodename"]])
  # (i) Truncated previous-report.tmp during stage="preparing" must NOT overwrite intact original.
  lock_prep <- file.path(root, "stale_lock_preparing")
  dir.create(file.path(lock_prep, ".margot-client.lock"), recursive = TRUE)
  writeLines("intact-original-report", file.path(lock_prep, "report.json"))
  writeLines("truncated-tmp", file.path(lock_prep, ".margot-client.lock", "previous-report.tmp"))
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z", stage = "preparing"),
    file.path(lock_prep, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_prep, ".margot-client.lock"), lock_prep)
  )), !dir.exists(file.path(lock_prep, ".margot-client.lock")),
      identical(readLines(file.path(lock_prep, "report.json")), "intact-original-report"))

  # (ii) Kill during stage="publishing" after PARTIAL CSV retirement (1 of 2 CSVs moved):
  #      restores retired CSV 1, PRESERVES untouched CSV 2, and removes newly written extra CSVs.
  lock_pub <- file.path(root, "stale_lock_publishing")
  dir.create(file.path(lock_pub, ".margot-client.lock"), recursive = TRUE)
  dir.create(file.path(lock_pub, "tables"), recursive = TRUE)
  writeLines("new-partial-report", file.path(lock_pub, "report.json"))
  writeLines("new-partial-input", file.path(lock_pub, "input.json"))
  writeLines("new-partial-csv", file.path(lock_pub, "tables", "estimates.csv"))
  writeLines("untouched-support-csv", file.path(lock_pub, "tables", "support.csv"))
  writeLines("extra-new-policy-csv", file.path(lock_pub, "tables", "policies.csv"))
  retired_est <- file.path(lock_pub, "tables", ".estimates.csv-retired")
  retired_sup <- file.path(lock_pub, "tables", ".support.csv-retired")
  writeLines("prior-estimates-csv", retired_est)
  # Note: retired_sup intentionally does NOT exist (simulates crash after moving estimates.csv but before moving support.csv)
  writeLines("prior-report", file.path(lock_pub, ".margot-client.lock", "previous-report"))
  writeLines("prior-input", file.path(lock_pub, ".margot-client.lock", "previous-input"))
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z",
         stage = "publishing", had_input = TRUE, had_report = TRUE,
         tables_dir = file.path(lock_pub, "tables"),
         retired_tables = list(
           list(dest = file.path(lock_pub, "tables", "estimates.csv"), retired = retired_est),
           list(dest = file.path(lock_pub, "tables", "support.csv"), retired = retired_sup)
         )),
    file.path(lock_pub, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_pub, ".margot-client.lock"), lock_pub)
  )), !dir.exists(file.path(lock_pub, ".margot-client.lock")),
      identical(readLines(file.path(lock_pub, "report.json")), "prior-report"),
      identical(readLines(file.path(lock_pub, "input.json")), "prior-input"),
      identical(readLines(file.path(lock_pub, "tables", "estimates.csv")), "prior-estimates-csv"),
      identical(readLines(file.path(lock_pub, "tables", "support.csv")), "untouched-support-csv"),
      !file.exists(file.path(lock_pub, "tables", "policies.csv")),
      !file.exists(retired_est))

  # (ii-b) Legacy journal without stage MUST preserve intact report.json even if a truncated previous-report exists.
  lock_leg <- file.path(root, "stale_lock_legacy")
  dir.create(file.path(lock_leg, ".margot-client.lock"), recursive = TRUE)
  writeLines("intact-legacy-report", file.path(lock_leg, "report.json"))
  writeLines("truncated-backup", file.path(lock_leg, ".margot-client.lock", "previous-report"))
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z"),
    file.path(lock_leg, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_leg, ".margot-client.lock"), lock_leg)
  )), identical(readLines(file.path(lock_leg, "report.json")), "intact-legacy-report"))

  # (ii-c) Existing recovery guard file blocks any competing recoverer strictly until cleared.
  lock_guard <- file.path(root, "stale_lock_guard")
  dir.create(file.path(lock_guard, ".margot-client.lock"), recursive = TRUE)
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z", stage = "running"),
    file.path(lock_guard, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  guard_file <- file.path(lock_guard, ".margot-client.lock.recovering")
  jsonlite::write_json(list(pid = 999998L, host = this_host), guard_file, auto_unbox = TRUE)
  stopifnot(!isTRUE(margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_guard, ".margot-client.lock"), lock_guard)),
            dir.exists(file.path(lock_guard, ".margot-client.lock")),
            file.exists(guard_file))
  unlink(guard_file, expand = FALSE)
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_guard, ".margot-client.lock"), lock_guard)
  )), !dir.exists(file.path(lock_guard, ".margot-client.lock")),
      !file.exists(guard_file))

  # Binding-trim interval_status & warning propagate through margot_rs_contrast() & margot_rs_as_margot_lmtp().
  fit_bt <- fit
  fit_bt$shifts$shift_up$outcomes$y_cont$interval_status <- "approximate_binding_trim"
  fit_bt$shifts$shift_up$outcomes$y_cont$trim_binding_warning <- TRUE
  bt_warns <- character()
  bt_ctr <- withCallingHandlers(
    margot_rs_contrast(fit_bt, outcome = "y_cont", shift_x = "shift_up"),
    warning = function(w) { bt_warns <<- c(bt_warns, conditionMessage(w)); invokeRestart("muffleWarning") }
  )
  stopifnot(identical(bt_ctr$estimates$interval_status, "approximate_binding_trim"),
            any(grepl("approximate_binding_trim", bt_warns, fixed = TRUE)))
  bt_ml <- suppressWarnings(margot_rs_as_margot_lmtp(fit_bt))
  stopifnot(identical(bt_ml$combined_tables$combined_outcomes_shift_up_vs_null["y_cont", "interval_status"],
                      "approximate_binding_trim"))

  # Legacy participant_d-only report survives > 64 MiB disk-backed projection (threshold = 1L).
  leg_eif_path <- file.path(root, "legacy_participant_d.json")
  leg_rep <- fit_full_mem$shifts$up$outcomes$y_cont
  leg_rep$natural$unit_d <- NULL; leg_rep$shift$unit_d <- NULL; leg_rep$contrast$unit_d <- NULL
  leg_rep$sampling_unit <- "participant"
  leg_rep$natural$participant_d <- list(p1 = -0.1, p2 = 0.1)
  leg_rep$shift$participant_d <- list(p1 = 0.2, p2 = -0.2)
  margotrs:::.margot_rs_json(leg_rep, leg_eif_path)
  old_t2 <- options(margot_rs.disk_backed_full_threshold_bytes = 1L)
  leg_loaded <- margotrs:::.margot_rs_read_report(leg_eif_path, bin = bin)
  options(old_t2)
  stopifnot(length(leg_loaded$natural$participant_d) == 2L,
            length(leg_loaded$shift$participant_d) == 2L)

  # (iii) Kill during stage="committed" MUST preserve committed new files (never roll back!).
  lock_comm <- file.path(root, "stale_lock_committed")
  dir.create(file.path(lock_comm, ".margot-client.lock"), recursive = TRUE)
  dir.create(file.path(lock_comm, "tables"), recursive = TRUE)
  writeLines("committed-new-report", file.path(lock_comm, "report.json"))
  writeLines("committed-new-input", file.path(lock_comm, "input.json"))
  writeLines("committed-new-csv", file.path(lock_comm, "tables", "estimates.csv"))
  retired_comm <- file.path(lock_comm, "tables", ".estimates.csv-old")
  writeLines("old-retired-csv", retired_comm)
  writeLines("old-report", file.path(lock_comm, ".margot-client.lock", "previous-report"))
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z",
         stage = "committed", had_input = TRUE, had_report = TRUE,
         tables_dir = file.path(lock_comm, "tables"),
         retired_tables = list(list(dest = file.path(lock_comm, "tables", "estimates.csv"), retired = retired_comm))),
    file.path(lock_comm, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_comm, ".margot-client.lock"), lock_comm)
  )), !dir.exists(file.path(lock_comm, ".margot-client.lock")),
      identical(readLines(file.path(lock_comm, "report.json")), "committed-new-report"),
      identical(readLines(file.path(lock_comm, "tables", "estimates.csv")), "committed-new-csv"),
      !file.exists(retired_comm))

  # (iv) Kill during stage="running" on fresh overwrite=FALSE leaves zero input.json/report.json.
  lock_fresh <- file.path(root, "stale_lock_fresh_running")
  dir.create(file.path(lock_fresh, ".margot-client.lock"), recursive = TRUE)
  writeLines("staged-only", file.path(lock_fresh, ".margot-client.lock", "staged-input.json"))
  jsonlite::write_json(
    list(pid = 999999L, host = this_host, started_at = "2026-01-01T00:00:00Z",
         stage = "running", had_input = FALSE, had_report = FALSE),
    file.path(lock_fresh, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(isTRUE(suppressMessages(
    margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_fresh, ".margot-client.lock"), lock_fresh)
  )), !dir.exists(file.path(lock_fresh, ".margot-client.lock")),
      !file.exists(file.path(lock_fresh, "input.json")),
      !file.exists(file.path(lock_fresh, "report.json")))

  # (v) Live PID lock is strictly refused AND second concurrent recoverer returns FALSE cleanly.
  lock_dir_live <- file.path(root, "stale_lock_live")
  dir.create(file.path(lock_dir_live, ".margot-client.lock"), recursive = TRUE)
  jsonlite::write_json(
    list(pid = Sys.getpid(), host = this_host, started_at = "2026-01-01T00:00:00Z", stage = "running"),
    file.path(lock_dir_live, ".margot-client.lock", "owner.json"), auto_unbox = TRUE
  )
  stopifnot(!isTRUE(margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_dir_live, ".margot-client.lock"), lock_dir_live)),
            dir.exists(file.path(lock_dir_live, ".margot-client.lock")),
            !isTRUE(margotrs:::.margot_rs_try_recover_stale_lock(file.path(lock_fresh, ".margot-client.lock"), lock_fresh)))
}

test_single_arm <- function(root) {
  d <- expand.grid(unit = seq_len(8L), a = 0:1, b = 0:1, last = 0:2)
  d$id <- seq_len(nrow(d))
  d$w <- 1 + d$unit %% 2L
  d$r2 <- d$last >= 1L
  d$r3 <- d$last == 2L
  d$b[!d$r2] <- NA_integer_
  d$y_cont <- ifelse(d$r3, 2 + d$a + 1.5 * d$b, NA_real_)
  d$y_bin <- ifelse(d$r3, as.integer(d$b == 1L), NA_integer_)
  d$a0 <- 0L
  d$y_one <- ifelse(d$r2, 3 + 0.5 * d$w, NA_real_)

  average <- list(list(algorithm = "mean"))
  cfg_two <- list(
    outer_folds = 2L, inner_folds = 2L, root_seed = 42L,
    combiner = "simplex", trim = 1, inference = "interval_required",
    weight_mechanism = "known_baseline_rule", record_timings = FALSE,
    skip_identity_exposure_laws = TRUE,
    exposure = average, observation = average, terminal = average, stage_one = average
  )

  # 1-wave censoring-only single-arm with 1-level domain, empty exposure, omitted stage_one, retain_stage_predictions = TRUE
  cfg_one <- cfg_two
  cfg_one$exposure <- list()
  cfg_one$stage_one <- NULL
  cfg_one$retain_stage_predictions <- TRUE
  one_in <- margot_rs_prepare_multi_wave_input(
    data = d, id = "id", weight = "w", exposures = "a0",
    covariates_by_occasion = list("w"), outcome = "y_one", cluster = "unit",
    masks = "r2", exposure_domain = 0L, config = cfg_one,
    weight_dependencies = "w", policy = 0L
  )
  stopifnot(
    identical(one_in$schema_version, 2L),
    is.null(one_in$natural),
    is.null(one_in$shift),
    identical(one_in$policy$kind, "deterministic_map"),
    identical(one_in$config$stage_one, list()),
    isTRUE(one_in$config$retain_stage_predictions),
    !any(c("natural", "shift", "NA") %in% names(one_in))
  )

  # Hybrid / invalid argument rejections
  expect_error(
    margot_rs_prepare_multi_wave_input(
      data = d, id = "id", weight = "w", exposures = c("a", "b"),
      covariates_by_occasion = list("w", character()), outcome = "y_cont",
      masks = c("r2", "r3"), exposure_domain = 0:1,
      natural = 0:1, shift = c(1L, 1L), config = cfg_two,
      weight_dependencies = "w", policy = c(1L, 1L)
    ),
    "supply either 'policy'"
  )
  expect_error(
    margot_rs_prepare_multi_wave_input(
      data = d, id = "id", weight = "w", exposures = c("a", "b"),
      covariates_by_occasion = list("w", character()), outcome = "y_cont",
      masks = c("r2", "r3"), exposure_domain = 0:1,
      natural = 0:1, shift = c(1L, 1L),
      config = c(cfg_two, list(retain_stage_predictions = TRUE)),
      weight_dependencies = "w"
    ),
    "retain_stage_predictions"
  )
  expect_error(
    margot_rs_prepare_multi_wave_input(
      data = d, id = "id", weight = "w", exposures = c("a", "b"),
      covariates_by_occasion = list("w", character()), outcome = "y_cont",
      masks = c("r2", "r3"), exposure_domain = 0:1,
      config = c(cfg_two, list(retain_stage_predictions = TRUE, report_detail = "compact")),
      weight_dependencies = "w", policy = c(1L, 1L)
    ),
    "retain_stage_predictions requires report_detail"
  )
  expect_error(
    margot_rs_prepare_multi_wave_input(
      data = d, id = "id", weight = "w", exposures = c("a", "b"),
      covariates_by_occasion = list("w", character()), outcome = "y_bin",
      outcome_kind = "binary", masks = c("r2", "r3"), exposure_domain = 0:1,
      config = c(cfg_two, list(request_risk_ratio = TRUE)),
      weight_dependencies = "w", policy = c(1L, 1L)
    ),
    "request_risk_ratio requires two arms"
  )

  # 1-wave single-arm batch with empty masks = character(0)
  batch_one <- margot_rs_prepare_multi_wave_batch_input(
    data = d, id = "id", weight = "w", exposures = "a0",
    covariates_by_occasion = list("w"),
    outcomes = list(list(name = "one", outcome_kind = "continuous", outcome = "y_one", final_mask = "r2")),
    cluster = "unit", masks = character(0), exposure_domain = 0L,
    config = cfg_one, weight_dependencies = "w", policy = 0L
  )
  stopifnot(
    identical(names(batch_one), c("schema_version", "policy", "config", "shared", "outcomes")),
    !any(c("natural", "shift", "NA") %in% names(batch_one)),
    length(batch_one$shared$observation_masks) == 1L,
    length(batch_one$shared$observation_reason) == 0L
  )

  # Reject request_risk_ratio on single-arm batch endpoint
  expect_error(
    margot_rs_prepare_multi_wave_batch_input(
      data = d, id = "id", weight = "w", exposures = c("a", "b"),
      covariates_by_occasion = list("w", character()),
      outcomes = list(list(name = "b", outcome_kind = "binary", outcome = "y_bin",
                           final_mask = "r3", request_risk_ratio = TRUE)),
      cluster = "unit", masks = "r2", exposure_domain = 0:1,
      config = cfg_two, weight_dependencies = "w", policy = c(1L, 1L)
    ),
    "request_risk_ratio requires two arms"
  )

  # Print method checks (including $ partial-match safety on paired reports and out-of-range note)
  paired_mock <- structure(list(
    status = "completed_with_interval",
    policy_images = list(0:1, c(1L, 1L)),
    natural = list(point = 1, standard_error = 0.1, confidence_interval = list(0.8, 1.2)),
    shift = list(point = 2, standard_error = 0.1, confidence_interval = list(1.8, 2.2)),
    contrast = list(point = 1, standard_error = 0.1, confidence_interval = list(0.8, 1.2))
  ), class = "margot_rs_result")
  ptxt <- capture.output(print(paired_mock))
  stopifnot(any(grepl("^contrast ", ptxt)), !any(grepl("single_arm", ptxt)))

  sa_mock <- structure(list(
    estimation_mode = "single_arm",
    status = "completed_with_interval",
    estimate_out_of_range = TRUE,
    policy = list(point = 1.12, standard_error = 0.05, confidence_interval = list(1.02, 1.22))
  ), class = "margot_rs_result")
  stxt <- capture.output(print(sa_mock))
  stopifnot(
    any(grepl("margot single_arm completed_with_interval", stxt, fixed = TRUE)),
    any(grepl("^policy ", stxt)),
    any(grepl("outside [0, 1]", stxt, fixed = TRUE))
  )

  sa_batch_mock <- structure(list(
    estimation_mode = "single_arm",
    outcomes = list(
      bin_oor = list(
        estimate_out_of_range = TRUE,
        policy = list(point = -0.05, standard_error = 0.02, confidence_interval = list(-0.09, -0.01))
      )
    )
  ), class = "margot_rs_batch_result")
  sbtxt <- capture.output(print(sa_batch_mock))
  stopifnot(
    any(grepl("margot single_arm batch (1 outcome)", sbtxt, fixed = TRUE)),
    any(grepl("bin_oor  policy = ", sbtxt, fixed = TRUE)),
    any(grepl("binary point outside [0, 1]", sbtxt, fixed = TRUE))
  )

  bin <- tryCatch(margot_rs_locate_bin(), error = function(e) NULL)
  if (is.null(bin)) {
    return(invisible(NULL))
  }

  # Live 1-wave censoring-only run with stage_predictions + tables + effects + diagnostics
  one_fit <- margot_rs_run(one_in, file.path(root, "sa_one"), bin = bin)
  stopifnot(
    identical(one_fit$estimation_mode, "single_arm"),
    length(one_fit$stage_predictions) == nrow(d),
    length(one_fit$outer_membership) == nrow(d),
    is.finite(one_fit$policy$point),
    is.finite(one_fit$policy$standard_error)
  )
  one_tables <- margot_rs_read_tables(one_fit)
  stopifnot(
    identical(one_tables$estimates$estimand, "policy"),
    identical(one_tables$support$arm, "policy"),
    isTRUE(one_tables$support$skipped_identity_exposure_law)
  )
  eff <- margot_rs_effects(one_fit)
  stopifnot(identical(eff$estimand, "policy"), identical(eff$shift, "policy"))
  diag <- margot_rs_diagnostics(one_fit)
  stopifnot(identical(diag$support$arm, "policy"), identical(diag$summary$shift, "policy"))
  insp <- margot_rs_inspect(one_fit$paths$report, format = "json", bin = bin)
  stopifnot(identical(insp$estimation_mode, "single_arm"), is.null(insp$stage_predictions))

  # Binding trim on single-arm report must not partially match trim_binding_warning via $trim
  fake_bind <- one_fit
  fake_bind$config$trim <- 0.5
  fake_bind$trim_binding_warning <- TRUE
  fake_bind$regularisation_status <- "trimmed_empirical_quantile"
  bind_txt <- paste(capture.output(print(fake_bind)), collapse = "\n")
  stopifnot(grepl("Trim 0.5 \\(", bind_txt), !grepl("Trim TRUE", bind_txt, fixed = TRUE))
  bind_diag <- margot_rs_diagnostics(fake_bind)
  stopifnot(isTRUE(all.equal(bind_diag$summary$trim, 0.5)))

  # Disk-backed read above threshold still recovers stage_predictions + outer_membership cleanly
  old_opt <- options(margot_rs.disk_backed_full_threshold_bytes = 1)
  on.exit(options(old_opt), add = TRUE)
  one_fit_disk <- margot_rs_run(one_in, file.path(root, "sa_one_disk"), bin = bin)
  options(old_opt)
  stopifnot(
    isTRUE(attr(one_fit_disk, "margot_rs_disk_backed_full")),
    is.null(one_fit_disk[["stage_predictions"]])
  )
  sp_disk <- margot_rs_read_stage_predictions(one_fit_disk, bin = bin)
  stopifnot(
    identical(sp_disk$stage_predictions, one_fit$stage_predictions),
    identical(sp_disk$outer_membership, one_fit$outer_membership)
  )
  sp_mem <- margot_rs_read_stage_predictions(one_fit)
  stopifnot(identical(sp_mem, sp_disk))
  # Overwriting report.json with a different fit must be detected by margot_rs_read_stage_predictions()
  one_in_other <- one_in
  one_in_other$cohort$outcome <- I(as.numeric(one_in$cohort$outcome) + 2.0)
  margot_rs_run(one_in_other, file.path(root, "sa_one_disk"), overwrite = TRUE, bin = bin)
  expect_error(margot_rs_read_stage_predictions(one_fit_disk, bin = bin), "no longer matches")

  # Paired fit signature must keep exact 13-field backwards-compatible shape
  paired_stub <- list(
    cohort_digest = "c", fold_digest = "f", sampling_unit = "participant",
    config = list(trim = 1), policy_images = list(0:1, c(1L, 1L)),
    natural = list(point = 1, standard_error = 0.1, unit_d = list(a = 0.1)),
    shift = list(point = 2, standard_error = 0.2, unit_d = list(a = 0.2)),
    contrast = list(point = 1, standard_error = 0.15)
  )
  stopifnot(identical(
    names(margotrs:::.margot_rs_fit_signature(paired_stub)),
    c("cohort_digest", "fold_digest", "sampling_unit", "trim", "policy_images",
      "natural_point", "natural_se", "natural_eif",
      "shift_point", "shift_se", "shift_eif", "contrast_point", "contrast_se")
  ))

  # Two-object base-R contrast of single-arm fits on the same cohort (including unclassed JSON)
  two_in_a <- margot_rs_prepare_multi_wave_input(
    data = d, id = "id", weight = "w", exposures = c("a", "b"), outcome = "y_cont",
    covariates_by_occasion = list("w", character()), cluster = "unit",
    masks = c("r2", "r3"), exposure_domain = 0:1,
    config = cfg_two, weight_dependencies = "w", policy = c(1L, 1L)
  )
  two_in_b <- margot_rs_prepare_multi_wave_input(
    data = d, id = "id", weight = "w", exposures = c("a", "b"), outcome = "y_cont",
    covariates_by_occasion = list("w", character()), cluster = "unit",
    masks = c("r2", "r3"), exposure_domain = 0:1,
    config = cfg_two, weight_dependencies = "w", policy = 0:1
  )
  sa_a <- margot_rs_run(two_in_a, file.path(root, "sa_two_a"), report_detail = "eif", bin = bin)
  sa_b <- margot_rs_run(two_in_b, file.path(root, "sa_two_b"), report_detail = "eif", bin = bin)
  ctr_auto <- margot_rs_contrast(sa_a, ref = sa_b)
  ctr_explicit <- margot_rs_contrast(sa_a, ref = sa_b, arm_x = "policy", arm_ref = "policy")
  raw_a <- jsonlite::read_json(sa_a$paths$report, simplifyVector = FALSE)
  ctr_raw <- margot_rs_contrast(raw_a, ref = sa_b)
  stopifnot(
    isTRUE(all.equal(ctr_auto$estimates$estimate, sa_a$policy$point - sa_b$policy$point, tolerance = 1e-12)),
    isTRUE(all.equal(ctr_explicit$estimates$estimate, ctr_auto$estimates$estimate)),
    isTRUE(all.equal(ctr_explicit$estimates$std.error, ctr_auto$estimates$std.error)),
    isTRUE(all.equal(ctr_raw$estimates$estimate, ctr_auto$estimates$estimate)),
    isTRUE(all.equal(ctr_raw$estimates$std.error, ctr_auto$estimates$std.error))
  )
  expect_error(margot_rs_contrast(sa_a), "single-arm reports have no natural/shift pair")
  # Fit signatures must distinguish different single-arm policies/estimates on the same cohort
  sig1 <- margotrs:::.margot_rs_fit_signature(sa_a)
  sig2 <- margotrs:::.margot_rs_fit_signature(sa_b)
  stopifnot(!identical(sig1, sig2), identical(sig1$estimation_mode, "single_arm"))
  if (requireNamespace("ife", quietly = TRUE)) {
    lmtp_sa <- margot_rs_as_lmtp(sa_a)
    stopifnot(identical(lmtp_sa$shift, "policy"), identical(attr(lmtp_sa, "margot_rs")$shift, "policy"))
  }

  # Live 2-wave mixed single-arm batch with checkpoint resume
  sa_batch_in <- margot_rs_prepare_multi_wave_batch_input(
    data = d, id = "id", weight = "w", exposures = c("a", "b"),
    covariates_by_occasion = list("w", character()),
    outcomes = list(
      list(name = "cont", outcome_kind = "continuous", outcome = "y_cont", final_mask = "r3"),
      list(name = "bin", outcome_kind = "binary", outcome = "y_bin", final_mask = "r3")
    ),
    cluster = "unit", masks = "r2", exposure_domain = 0:1,
    config = cfg_two, weight_dependencies = "w", policy = c(1L, 1L)
  )
  cp <- file.path(root, "sa_cp")
  b1 <- margot_rs_run_batch(sa_batch_in, file.path(root, "sa_b1"), checkpoint_dir = cp,
                            report_detail = "eif", bin = bin)
  stopifnot(
    identical(b1$estimation_mode, "single_arm"),
    length(b1$outcomes$cont$policy$unit_d) == 8L,
    length(b1$outcomes$bin$policy$unit_d) == 8L
  )
  expect_error(margot_rs_as_margot_lmtp(b1), "requires paired two-arm batch results")
  b1_tabs <- margot_rs_read_tables(b1)
  stopifnot(all(b1_tabs$estimates$estimand == "policy"), all(b1_tabs$support$arm == "policy"))
  # Resume after modifying only cont outcome
  sa_batch_in$outcomes[[1L]]$outcome <- I(2 * as.numeric(sa_batch_in$outcomes[[1L]]$outcome))
  b2 <- margot_rs_run_batch(sa_batch_in, file.path(root, "sa_b2"), checkpoint_dir = cp,
                            report_detail = "eif", bin = bin)
  stopifnot(
    identical(b2$outcomes$bin, b1$outcomes$bin),
    isTRUE(all.equal(b2$outcomes$cont$policy$point, 2 * b1$outcomes$cont$policy$point))
  )
}

test_package <- function() {
  root <- tempfile("margotrs-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE))
  test_presets(root)
  test_files(root)
  test_shim(root)
  test_atomic_publish(root)
  test_client_inputs(root)
  test_print_run_recovery()
  test_positivity(root)
  test_lmtp_workflow_and_adapters(root)
  test_single_arm(root)
}

test_package()
