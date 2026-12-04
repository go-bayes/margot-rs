library(margotrs)

expect_error <- function(expr, text) {
  message <- tryCatch({ force(expr); NULL }, error = conditionMessage)
  if (is.null(message) || !grepl(text, message, fixed = TRUE)) {
    stop("expected an error containing '", text, "', got: ", if (is.null(message)) "no error" else message)
  }
}

test_presets <- function(root) {
  path <- file.path(root, "preset.json")
  controls <- '{"penalty":0.1,"tolerance":1e-12,"max_iterations":150}'
  regression_json <- function(name) sprintf('{"algorithm":"%s","controls":%s}', name, controls)
  golden <- c(mean = '{"algorithm":"mean"}',
              ridge = regression_json("ridge"), logistic = regression_json("logistic"),
              proportional_odds = regression_json("proportional_odds"),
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
    families <- c("mean", if (role == "exposure") "proportional_odds" else "logistic", "forest", "hist_gbm")
    check_wire(margot_rs_library(paste0(role, "_linear")), families[1:2])
    check_wire(margot_rs_library(paste0(role, "_nonlinear")), families)
  }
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
    stopifnot(identical(args, c("run", input, "--out", staged_report)))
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
  check_source <- function(path, chdir = FALSE) {
    target <- new.env(parent = baseenv())
    source(path, local = target, chdir = chdir)
    stopifnot(isTRUE(target$loaded_client), isTRUE(target$loaded_presets))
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
            length(list.files(file.path(checkpoint, "laws"), pattern = "^law_")) > 6L)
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
}

test_package()
