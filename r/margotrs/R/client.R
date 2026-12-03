# command-line adapter; all fitting and inference run in Rust

margot_rs_locate_bin <- function(bin = Sys.getenv("MARGOT_RS_BIN")) {
  executable <- if (.Platform$OS.type == "windows") "margot-rs.exe" else "margot-rs"
  candidates <- if (nzchar(bin)) {
    c(path.expand(bin), unname(Sys.which(bin)))
  } else {
    c(unname(Sys.which("margot-rs")), file.path("target", c("release", "debug"), executable))
  }
  found <- candidates[nzchar(candidates) & file_test("-f", candidates) & file.access(candidates, 1L) == 0L]
  if (!length(found)) stop("Set MARGOT_RS_BIN to the executable built with cargo build --release --bin margot-rs.")
  normalizePath(found[[1L]], mustWork = TRUE)
}

.margot_rs_flag <- function(value, name) {
  if (!is.logical(value) || length(value) != 1L || !is.null(dim(value)) || is.na(value)) stop(name, " must be TRUE or FALSE")
}

.margot_rs_count <- function(value, name, minimum, maximum = .Machine$integer.max) {
  if (!is.numeric(value) || length(value) != 1L || !is.null(dim(value)) || !is.finite(value) ||
      value != trunc(value) || value < minimum || value > maximum) {
    stop(name, " must be a whole number between ", minimum, " and ", maximum)
  }
}

.margot_rs_link <- function(path) {
  target <- Sys.readlink(path)
  !is.na(target) & nzchar(target)
}

# resolve existing ancestors before appending any new directories
margot_rs_assert_external_dir <- function(path, allow_in_repo = FALSE) {
  .margot_rs_flag(allow_in_repo, "allow_in_repo")
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) stop("expected a directory path")
  path <- path.expand(path)
  parts <- character()
  while (!dir.exists(path)) {
    if (file.exists(path) || .margot_rs_link(path)) stop("expected a directory at ", path)
    parent <- dirname(path)
    if (parent == path) stop("cannot resolve directory ", path)
    parts <- c(basename(path), parts)
    path <- parent
  }
  current <- normalizePath(path, mustWork = TRUE)
  for (part in parts) {
    if (part == ".") next
    current <- if (part == "..") dirname(current) else file.path(current, part)
    if (file.exists(current) || .margot_rs_link(current)) {
      if (!dir.exists(current)) stop("expected a directory at ", current)
      current <- normalizePath(current, mustWork = TRUE)
    }
  }
  ancestor <- current
  while (!allow_in_repo) {
    marker <- file.path(ancestor, ".git")
    if (file.exists(marker) || .margot_rs_link(marker)) stop("output inside a Git checkout: ", current)
    parent <- dirname(ancestor)
    if (parent == ancestor) break
    ancestor <- parent
  }
  invisible(current)
}

margot_rs_prepare_input <- function(data, id, weight, exposures, baseline = character(),
                                    concurrent = character(), outcome, cluster = NULL, masks,
                                    exposure_domain, natural, shift,
                                    outcome_kind = c("continuous", "binary"), config,
                                    weight_dependencies = NULL, original_missingness = NULL,
                                    observation_reason = NULL) {
  if (!is.list(config)) stop("expected a named config list")
  if (missing(outcome_kind) && !is.null(config$outcome_kind)) outcome_kind <- config$outcome_kind
  outcome_kind <- match.arg(outcome_kind)
  if (is.null(baseline)) baseline <- character(0)
  if (is.null(concurrent)) concurrent <- character(0)
  .margot_rs_prepare(data, id, weight, exposures, list(baseline, concurrent), outcome, cluster, masks,
                     exposure_domain, natural, shift, outcome_kind, config, weight_dependencies,
                     original_missingness, observation_reason, 1L)
}

margot_rs_prepare_multi_wave_input <- function(data, id, weight, exposures, covariates_by_occasion,
                                               outcome, cluster = NULL, masks, exposure_domain, natural, shift,
                                               outcome_kind = c("continuous", "binary"), config,
                                               weight_dependencies = NULL, original_missingness = NULL,
                                               observation_reason = NULL) {
  if (!is.list(config)) stop("expected a named config list")
  if (missing(outcome_kind) && !is.null(config$outcome_kind)) outcome_kind <- config$outcome_kind
  outcome_kind <- match.arg(outcome_kind)
  .margot_rs_prepare(data, id, weight, exposures, covariates_by_occasion, outcome, cluster, masks,
                     exposure_domain, natural, shift, outcome_kind, config, weight_dependencies,
                     original_missingness, observation_reason, 2L)
}

.margot_rs_check_library <- function(library, role, outcome_kind) {
  if (!is.list(library) || !length(library) || !is.null(names(library))) stop("expected a list of candidates for ", role)
  binary <- c("mean", "logistic", "forest", "hist_gbm", "xbart")
  real <- c("mean", "ridge", "lasso", "elastic_net", "forest", "hist_gbm", "xbart")
  allowed <- switch(role,
    exposure = c("mean", "multinomial", "proportional_odds", "forest", "hist_gbm"),
    observation = , observation_r3 = , observation_final = binary,
    stage_one = real,
    # a shared terminal with no declared kind or inheriting endpoint is unused
    terminal = if (is.null(outcome_kind)) union(real, binary) else switch(outcome_kind, binary = binary, continuous = real)
  )
  for (j in seq_along(library)) {
    candidate <- library[[j]]
    if (!is.list(candidate) || is.null(candidate[["algorithm"]])) stop("missing algorithm for ", role)
    algorithm <- candidate[["algorithm"]]
    if (is.list(algorithm) && length(algorithm) == 1L) algorithm <- names(algorithm)
    if (!is.character(algorithm) || length(algorithm) != 1L || !is.null(dim(algorithm)) ||
        is.na(algorithm) || !nzchar(algorithm)) stop("expected one algorithm name for ", role, " candidate ", j)
    if (!algorithm %in% allowed) stop("incompatible algorithm '", algorithm, "' for ", role,
                                      if (role == "terminal" && !is.null(outcome_kind)) paste0(" (", outcome_kind, ")"))
    if (!is.null(candidate$penalty_grid)) {
      library[[j]]$penalty_grid$penalties <- I(candidate$penalty_grid$penalties)
    }
  }
  library
}

.margot_rs_reasons <- function(reached, observed) {
  ifelse(!reached, "not_reached", ifelse(observed, "observed", "unknown"))
}

# masks name the shared R2 through RT columns; each endpoint names its own final mask
margot_rs_prepare_multi_wave_batch_input <- function(data, id, weight, exposures, covariates_by_occasion,
                                                     outcomes, cluster = NULL, masks, exposure_domain, natural,
                                                     shift, config, weight_dependencies, original_missingness = NULL,
                                                     observation_reason = NULL) {
  if (!is.list(config) || is.null(names(config)) || anyDuplicated(names(config))) stop("expected a named config list")
  if (missing(weight_dependencies) || is.null(weight_dependencies)) stop("supply weight_dependencies explicitly")
  if (!is.list(outcomes) || !length(outcomes)) stop("batch requires at least one outcome")
  waves <- length(exposures)
  if (!is.character(masks) || length(masks) != waves - 1L || !all(masks %in% names(data))) {
    stop("masks must name the shared R2 through RT columns")
  }
  if (!is.null(observation_reason) && (!is.list(observation_reason) || length(observation_reason) != waves - 1L)) {
    stop("provide one shared observation_reason vector per early transition")
  }
  covariates <- unlist(covariates_by_occasion, use.names = FALSE)
  source_columns <- c(setNames(exposures, paste0("A", seq_len(waves))), setNames(covariates, covariates))
  if (!is.null(original_missingness) && (!is.list(original_missingness) || anyDuplicated(names(original_missingness)) ||
      !setequal(names(original_missingness), names(source_columns)))) stop("shared original_missingness must cover exposures and covariates")
  endpoints <- vector("list", length(outcomes))
  outcome_names <- character(length(outcomes))
  shared_kind <- config$outcome_kind
  if (!is.null(shared_kind) && !identical(shared_kind, "continuous") && !identical(shared_kind, "binary")) {
    stop("config$outcome_kind must be continuous or binary")
  }
  required <- c("name", "outcome_kind", "outcome", "final_mask")
  fields <- c(required, "request_risk_ratio", "terminal", "stage_one", "observation_final",
              "outcome_original_missingness", "final_observation_reason")
  for (i in seq_along(outcomes)) {
    spec <- outcomes[[i]]
    if (!is.list(spec) || anyDuplicated(names(spec)) || !all(required %in% names(spec)) ||
        !all(names(spec) %in% fields)) stop("invalid batch outcome fields at index ", i)
    if (!identical(spec$outcome_kind, "continuous") && !identical(spec$outcome_kind, "binary")) {
      stop("outcome_kind must be continuous or binary for batch outcome at index ", i)
    }
    name <- spec$name
    if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name) || trimws(name) != name ||
        grepl("\\p{Cc}", enc2utf8(name), perl = TRUE)) {
      stop("batch outcome names must be nonempty, trimmed and free of control characters")
    }
    if (name == "__batch__") stop("reserved batch outcome name __batch__")
    outcome_names[[i]] <- name
    if (anyDuplicated(outcome_names[seq_len(i)])) stop("batch outcome names must be unique")
    if (!is.null(spec$request_risk_ratio)) .margot_rs_flag(spec$request_risk_ratio, "request_risk_ratio")
    reasons <- observation_reason
    if (!is.null(reasons) || !is.null(spec$final_observation_reason)) {
      all_masks <- c(list(rep(TRUE, nrow(data))), lapply(c(masks, spec$final_mask), function(col) data[[col]]))
      defaults <- lapply(seq_len(waves), function(t) .margot_rs_reasons(all_masks[[t]], all_masks[[t + 1L]]))
      reasons <- c(if (is.null(reasons)) head(defaults, -1L) else reasons,
                   list(if (is.null(spec$final_observation_reason)) defaults[[waves]] else spec$final_observation_reason))
    }
    missingness <- original_missingness
    if (!is.null(missingness) || !is.null(spec$outcome_original_missingness)) {
      from_column <- function(col) ifelse(is.na(data[[col]]), "unknown", "recorded")
      if (is.null(missingness)) missingness <- lapply(source_columns, from_column)
      missingness$Y <- if (is.null(spec$outcome_original_missingness)) from_column(spec$outcome) else spec$outcome_original_missingness
    }
    local_config <- config
    local_config$outcome_kind <- spec$outcome_kind
    if (!is.null(spec$terminal)) local_config$terminal <- spec$terminal
    run <- margot_rs_prepare_multi_wave_input(
      data = data, id = id, weight = weight, exposures = exposures, covariates_by_occasion = covariates_by_occasion,
      outcome = spec$outcome, cluster = cluster, masks = c(masks, spec$final_mask), exposure_domain = exposure_domain,
      natural = natural, shift = shift, outcome_kind = spec$outcome_kind, config = local_config,
      weight_dependencies = weight_dependencies, original_missingness = missingness, observation_reason = reasons
    )
    cohort <- run$cohort
    endpoint <- list(name = name, outcome_kind = run$config$outcome_kind, outcome = cohort$outcome,
                     final_mask = cohort$observation_masks[[waves + 1L]], final_observation_reason = cohort$observation_reason[[waves]],
                     outcome_original_missingness = cohort$original_missingness$Y)
    endpoint$request_risk_ratio <- spec$request_risk_ratio
    if (!is.null(spec$terminal)) {
      endpoint$terminal <- run$config$terminal
    } else if (is.null(shared_kind)) {
      shared_kind <- run$config$outcome_kind
    }
    for (role in c("stage_one", "observation_final")) {
      if (!is.null(spec[[role]])) endpoint[[role]] <- .margot_rs_check_library(spec[[role]], role, spec$outcome_kind)
    }
    endpoints[[i]] <- endpoint
    cohort$outcome <- NULL
    cohort$original_missingness$Y <- NULL
    cohort$observation_masks <- head(cohort$observation_masks, -1L)
    cohort$observation_reason <- head(cohort$observation_reason, -1L)
    if (i == 1L) {
      batch <- run[c("schema_version", "natural", "shift", "config")]
      batch$shared <- cohort
    } else if (!identical(cohort, batch$shared)) {
      stop("shared cohort columns differ for outcome ", name)
    }
  }
  if (!is.null(shared_kind)) batch$config$outcome_kind <- shared_kind
  batch$config$terminal <- .margot_rs_check_library(config$terminal, "terminal", shared_kind)
  batch$outcomes <- endpoints
  batch
}

.margot_rs_prepare <- function(data, id, weight, exposures, covariates_by_occasion, outcome, cluster, masks,
                               exposure_domain, natural, shift, outcome_kind, config, weight_dependencies,
                               original_missingness, observation_reason, schema_version) {
  if (!is.data.frame(data) || !nrow(data) || anyDuplicated(names(data))) stop("expected a nonempty data.frame with unique column names")
  if (!is.list(config) || is.null(names(config)) || anyDuplicated(names(config))) stop("expected a named config list")
  if (!is.null(config$outcome_kind) && !identical(config$outcome_kind, outcome_kind)) stop("conflicting outcome_kind in config")
  config$outcome_kind <- outcome_kind
  column_names <- function(x, size, label) {
    if (length(x) != size || (length(x) && (!is.character(x) || anyNA(x) ||
        any(!nzchar(x)) || !all(x %in% names(data))))) stop("invalid column names for ", label)
  }
  for (name in c("id", "weight", "outcome")) column_names(get(name), 1L, name)
  waves <- if (schema_version == 1L) 2L else length(exposures)
  .margot_rs_count(waves, "exposure occasions", 2, 64)
  column_names(exposures, waves, "exposures")
  column_names(masks, waves, "masks")
  if (!is.list(covariates_by_occasion) || length(covariates_by_occasion) != waves) {
    stop("provide one covariate vector per occasion")
  }
  if (schema_version == 2L && !is.null(config$nesting_depth_limit)) {
    .margot_rs_count(config$nesting_depth_limit, "nesting_depth_limit", 0, waves - 1L)
  }
  for (block in covariates_by_occasion) column_names(block, length(block), "covariates")
  baseline <- covariates_by_occasion[[1L]]
  exposure_names <- paste0("A", seq_len(waves))
  mask_names <- paste0("R", seq_len(waves + 1L))
  if (!is.null(cluster)) column_names(cluster, 1L, "cluster")
  covariate_names <- unlist(covariates_by_occasion, use.names = FALSE)
  column_names(covariate_names, length(covariate_names), "covariates")
  if (anyDuplicated(c(exposures, outcome, masks, covariate_names)) ||
      any(covariate_names %in% c(exposure_names, "Y", mask_names, "participant_id", "cluster_id", "baseline_population_weight"))) {
    stop("duplicate roles or reserved covariate names")
  }
  ids <- function(name) {
    x <- data[[name]]
    if (!(is.character(x) || is.factor(x) || is.numeric(x)) || !is.null(dim(x)) ||
        anyNA(x) || (is.numeric(x) && any(!is.finite(x))) || any(!nzchar(as.character(x)))) stop("invalid identifiers in ", name)
    I(if (is.numeric(x)) sprintf("%.17g", x) else as.character(x))
  }
  numeric_column <- function(name) {
    x <- data[[name]]
    if (!is.numeric(x) || !is.null(dim(x)) || any(is.infinite(x) | is.nan(x))) stop("expected finite numeric values or NA in ", name)
    x
  }
  participant_id <- ids(id)
  if (anyDuplicated(participant_id)) stop("duplicate participant identifiers")
  weights <- numeric_column(weight)
  if (anyNA(weights) || any(weights <= 0)) stop("weights must be positive and finite")
  mask <- function(name) {
    x <- data[[name]]
    if (!(is.logical(x) || is.numeric(x)) || !is.null(dim(x)) || !all(x %in% c(0, 1))) stop("expected complete 0/1 masks in ", name)
    as.logical(x)
  }
  observed <- c(list(rep(TRUE, nrow(data))), unname(lapply(masks, mask)))
  for (t in seq_len(waves)) {
    if (any(observed[[t + 1L]] & !observed[[t]])) stop("observation masks must be monotone")
  }
  terminal <- observed[[waves + 1L]]
  if (!is.numeric(exposure_domain) || !is.null(dim(exposure_domain)) || !length(exposure_domain) || any(!is.finite(exposure_domain)) ||
      any(exposure_domain != trunc(exposure_domain) | exposure_domain < -2^31 | exposure_domain >= 2^31) ||
      anyDuplicated(exposure_domain)) stop("expected distinct integer exposure levels")
  policy <- function(map) {
    image <- function(x) {
      if (!is.numeric(x) || !is.null(dim(x)) || length(x) != length(exposure_domain) ||
          !all(x %in% exposure_domain)) stop("invalid policy images for exposure_domain")
      I(unname(x))
    }
    if (!is.list(map)) return(image(map))
    if (length(map) != waves) stop(if (schema_version == 1L) "provide a shared policy or two occasion-specific images" else "provide a shared policy or one image vector per occasion")
    unname(lapply(map, image))
  }
  natural_images <- policy(natural)
  shift_images <- policy(shift)
  exposure <- unname(lapply(exposures, numeric_column))
  for (x in exposure) if (!all(x[!is.na(x)] %in% exposure_domain)) stop("exposure outside declared domain")
  y <- numeric_column(outcome)
  if (any(!is.na(y[!terminal]))) stop("outcome present on a row with R", waves + 1L, " = 0")
  if (outcome_kind == "binary" && !all(y[terminal] %in% c(0, 1))) stop("observed binary outcomes must be 0 or 1")
  sources <- c(setNames(exposure, exposure_names), list(Y = y))
  reached <- setNames(observed, c(exposure_names, "Y"))
  covariates <- structure(list(), names = character())
  history_map <- vector("list", waves)
  history <- character()
  for (t in seq_len(waves)) {
    block <- covariates_by_occasion[[t]]
    if (t > 1L) history <- c(history, exposure_names[[t - 1L]])
    history <- c(history, block)
    history_map[[t]] <- I(history)
    for (name in block) {
      x <- numeric_column(name)
      sources[[name]] <- x
      reached[[name]] <- observed[[t]]
      covariates[[name]] <- if (schema_version == 1L) {
        list(available = c("first", "second")[[t]], values = I(x))
      } else {
        list(available_occasion = t, values = I(x))
      }
    }
  }
  for (name in names(sources)) {
    if (anyNA(sources[[name]][reached[[name]]])) stop("missing reached value in ", name)
  }
  # masks alone identify the observation transition, not the cause of non-observation
  if (is.null(observation_reason)) {
    observation_reason <- lapply(seq_len(waves), function(t) {
      .margot_rs_reasons(observed[[t]], observed[[t + 1L]])
    })
  }
  reasons <- c("observed", "not_reached", "lost", "item_missing", "administrative", "unknown")
  if (!is.list(observation_reason) || length(observation_reason) != waves) stop("expected one observation_reason vector per transition")
  for (i in seq_len(waves)) {
    x <- observation_reason[[i]]
    if (!is.character(x) || length(x) != nrow(data) || !all(x %in% reasons) ||
        any((x == "not_reached") != !observed[[i]]) ||
        any((x == "observed") != observed[[i + 1L]])) stop("invalid observation_reason at occasion ", i)
  }
  if (is.null(original_missingness)) {
    original_missingness <- lapply(sources, function(x) ifelse(is.na(x), "unknown", "recorded"))
  }
  if (!is.list(original_missingness) || anyDuplicated(names(original_missingness)) ||
      !setequal(names(original_missingness), names(sources))) stop("original_missingness must cover every source")
  for (name in names(sources)) {
    x <- original_missingness[[name]]
    if (!is.character(x) || length(x) != nrow(data) ||
        !all(x %in% c("recorded", "unknown", "after_dropout", "item_missing", "administrative")) ||
        (name %in% c(exposure_names, "Y") && any(x[reached[[name]]] != "recorded"))) stop("invalid original_missingness for ", name)
  }
  has_trim <- "trim" %in% names(config)
  has_profile <- "profile" %in% names(config)
  if (has_trim) {
    trim <- config[["trim"]]
    if (!is.numeric(trim) || length(trim) != 1L || !is.null(dim(trim)) ||
        !is.finite(trim) || trim <= 0 || trim > 1) stop("trim must be a single finite number in (0, 1]")
    config$trim <- as.numeric(trim)
  }
  if (has_profile) {
    legacy <- c(uncapped_reference = 1, pooled_quantile99 = 0.99)
    profile <- config[["profile"]]
    if (!is.character(profile) || length(profile) != 1L || !is.null(dim(profile)) ||
        !profile %in% names(legacy)) stop("invalid profile")
    if (has_trim && config$trim != legacy[[profile]]) stop("profile and trim disagree")
  }
  if (!has_trim && !has_profile) config$trim <- 0.999
  choices <- list(combiner = c("simplex", "normalised_nnls"),
                  inference = c("point_only", "point_allowed", "interval_required"))
  if (!is.null(config$weight_mechanism)) choices$weight_mechanism <- c("known_baseline_rule", "estimated", "unknown")
  if (!is.null(config$report_detail)) choices$report_detail <- c("full", "compact")
  for (name in names(choices)) {
    value <- config[[name]]
    if (!is.character(value) || length(value) != 1L || !value %in% choices[[name]]) stop("invalid ", name)
  }
  if (is.null(weight_dependencies)) {
    if (!is.null(config$weight_mechanism) && config$weight_mechanism != "unknown") {
      stop("supply weight_dependencies explicitly for weight_mechanism = ", config$weight_mechanism)
    }
    weight_dependencies <- character(0)
  }
  if (!is.character(weight_dependencies) || !is.null(dim(weight_dependencies)) ||
      anyNA(weight_dependencies) || anyDuplicated(weight_dependencies) ||
      !all(weight_dependencies %in% baseline)) stop("weight_dependencies must name baseline covariates")
  for (name in c("outer_folds", "inner_folds")) .margot_rs_count(config[[name]], name, 2, 65535)
  .margot_rs_count(config$root_seed, "root_seed", 0, 2^53 - 1)
  if (!is.null(config$max_threads)) .margot_rs_count(config$max_threads, "max_threads", 1)
  for (name in intersect(names(config), c("skip_identity_exposure_laws", "record_timings", "request_risk_ratio"))) {
    .margot_rs_flag(config[[name]], name)
  }
  for (role in c("exposure", "observation", "observation_r3", "terminal", "stage_one")) {
    library <- config[[role]]
    if (role == "observation_r3" && is.null(library)) next
    if (schema_version == 2L && role == "exposure" && identical(library, list()) &&
        isTRUE(config$skip_identity_exposure_laws)) {
      identity <- function(images) {
        maps <- if (is.list(images)) images else list(images)
        all(vapply(maps, function(x) all(x == exposure_domain), logical(1L)))
      }
      if (identity(natural_images) && identity(shift_images)) next
    }
    config[[role]] <- .margot_rs_check_library(library, role, outcome_kind)
  }
  cohort <- list(participant_id = participant_id, cluster_id = if (!is.null(cluster)) ids(cluster),
                 baseline_population_weight = I(weights), exposure_domain = I(exposure_domain),
                 exposure = lapply(exposure, I), covariates = covariates,
                 history_map = history_map,
                 weight_dependencies = I(as.character(weight_dependencies)),
                 observation_masks = lapply(observed, I),
                 original_missingness = lapply(original_missingness, I),
                 observation_reason = unname(lapply(observation_reason, I)), outcome = I(y))
  list(schema_version = schema_version, cohort = cohort, natural = natural_images, shift = shift_images, config = config)
}

.margot_rs_json <- function(x, path) {
  # jsonlite uses 15 significant digits with digits = NA. Request 17 significant digits.
  jsonlite::write_json(x, path, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null")
}

.margot_rs_read <- function(path) jsonlite::read_json(path, simplifyVector = FALSE)

.margot_rs_call <- function(bin, args, stdout, plan_output = NULL) {
  stderr <- tempfile()
  on.exit(unlink(stderr))
  status <- system2(bin, shQuote(args), stdout = stdout, stderr = stderr)
  if (status == 0L) return(invisible(status))
  message <- paste(readLines(stderr, warn = FALSE), collapse = "\n")
  reply <- tryCatch(.margot_rs_read(stdout), error = function(e) NULL)
  if (!is.null(plan_output) && status == 2L) {
    plan <- if (file.size(stdout) == 0 && file.exists(plan_output)) .margot_rs_read(plan_output) else reply
    if (!is.null(plan$planner_version) && identical(plan$status, "invalid")) return(invisible(status))
  }
  if (!is.null(reply$error)) message <- as.character(jsonlite::toJSON(reply$error, auto_unbox = TRUE))
  stop("margot-rs ", args[[1L]], " exited ", status, if (nzchar(message)) paste0(": ", message), call. = FALSE)
}

margot_rs_plan <- function(request, out_file = NULL, overwrite = FALSE, bin = margot_rs_locate_bin(), allow_in_repo = FALSE) {
  force(bin)
  .margot_rs_flag(overwrite, "overwrite")
  if (is.list(request)) {
    path <- tempfile(fileext = ".json")
    on.exit(unlink(path), add = TRUE)
    .margot_rs_json(request, path)
  } else {
    path <- request
  }
  stdout <- tempfile()
  on.exit(unlink(stdout), add = TRUE)
  args <- c("plan", path)
  if (!is.null(out_file)) {
    parent <- margot_rs_assert_external_dir(dirname(out_file), allow_in_repo)
    if (!dir.exists(parent) && !dir.create(parent, recursive = TRUE, showWarnings = FALSE) && !dir.exists(parent)) {
      stop("cannot create plan output directory: ", parent)
    }
    out_file <- file.path(parent, basename(out_file))
    args <- c(args, "--out", out_file, if (overwrite) "--overwrite")
  }
  result <- if (is.null(out_file)) stdout else out_file
  .margot_rs_call(bin, args, stdout, plan_output = result)
  .margot_rs_read(result)
}

margot_rs_inspect <- function(report_path, format = c("text", "json"), bin = margot_rs_locate_bin()) {
  format <- match.arg(format)
  stdout <- tempfile()
  on.exit(unlink(stdout))
  .margot_rs_call(bin, c("inspect", report_path, "--format", format), stdout)
  if (format == "json") .margot_rs_read(stdout) else paste(readLines(stdout, warn = FALSE), collapse = "\n")
}

margot_rs_run <- function(input, out_dir, checkpoint_dir = NULL, threads = NULL, overwrite = FALSE,
                          export_csv = TRUE, bin = margot_rs_locate_bin(), allow_in_repo = FALSE, report_detail = NULL) {
  .margot_rs_execute_run("run", input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin, allow_in_repo, report_detail)
}

margot_rs_run_batch <- function(input, out_dir, threads = NULL, overwrite = FALSE,
                                bin = margot_rs_locate_bin(), allow_in_repo = FALSE, report_detail = NULL,
                                checkpoint_dir = NULL, export_csv = TRUE) {
  if (!is.null(names(input$outcomes))) input$outcomes <- unname(input$outcomes)
  .margot_rs_execute_run("run-batch", input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin, allow_in_repo, report_detail)
}

.margot_rs_table_names <- c("estimates", "support", "learning", "timings")

.margot_rs_table_paths <- function(directory) {
  setNames(file.path(directory, paste0(.margot_rs_table_names, ".csv")), .margot_rs_table_names)
}

margot_rs_read_tables <- function(result) {
  if (inherits(result, c("margot_rs_result", "margot_rs_batch_result"))) {
    paths <- result$paths$tables
    if (!length(paths)) stop("This result has no exported CSV tables. Run with export_csv = TRUE.")
    paths <- paths[.margot_rs_table_names]
  } else if (is.character(result) && length(result) == 1L && !is.na(result) && dir.exists(result)) {
    paths <- .margot_rs_table_paths(result)
    present <- file_test("-f", paths)
    tables_dir <- file.path(result, "tables")
    if (!all(present) && dir.exists(tables_dir)) {
      nested <- .margot_rs_table_paths(tables_dir)
      if (all(file_test("-f", nested)) || !any(present)) paths <- nested
    }
  } else {
    stop("Supply a margot result or an existing directory containing the exported CSV tables.")
  }
  missing_tables <- is.na(paths) | !file_test("-f", paths)
  if (any(missing_tables)) stop("Missing exported CSV tables: ", paste0(.margot_rs_table_names[missing_tables], ".csv", collapse = ", "))
  lapply(paths, function(path) {
    size <- file.size(path)
    if (is.na(size) || size == 0) stop("Empty or unreadable exported CSV file: ", path)
    header_line <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
    if (!length(header_line) || !nzchar(trimws(header_line))) stop("Empty CSV header in ", path)
    columns <- names(utils::read.csv(text = header_line, check.names = FALSE))
    # outcome labels such as "001" and "NA" must survive import unchanged
    labels <- c("outcome", "estimand", "scale", "unavailable_reasons", "regularisation_status",
                "regularisation_note", "arm", "role",
                "candidate", "failure_reason", "phase", "resumed_component")
    classes <- ifelse(columns %in% labels, "character", NA_character_)
    classes[columns %in% c("interval_available", "failed", "skipped_identity_exposure_law")] <- "logical"
    classes[columns %in% c("occasion", "reached", "unreached", "reached_censored", "policy_zero", "positive",
                           "observed", "zero_observed_mass", "positive_above_cap", "fold")] <- "integer"
    classes[columns %in% c("point", "standard_error", "ci_low", "ci_high", "exposure_outside_fraction",
                           "raw_joint_outside_fraction", "effective_sample_size", "cap_threshold",
                           "fraction_positive_above_cap", "retained_factor_mass_fraction", "trim",
                           "max_cumulative_weight_unweighted", "max_cumulative_weight_weighted",
                           "top_1pct_contrast_variance_share", "untrimmed_correction_shift",
                           "untrimmed_correction_shift_se", "weight", "validation_loss", "seconds", "count")] <- "numeric"
    utils::read.csv(path, colClasses = classes, na.strings = "", stringsAsFactors = FALSE,
                    check.names = FALSE, encoding = "UTF-8")
  })
}

.margot_rs_publish <- function(staged, dest, overwrite) {
  if (overwrite) {
    if (!file.rename(staged, dest)) stop("cannot publish ", basename(dest))
  } else if (!suppressWarnings(file.link(staged, dest))) {
    stop("cannot publish ", basename(dest), ": target exists or filesystem does not support atomic no-replace hard links",
         " (use overwrite = TRUE if replacing)")
  }
  TRUE
}

.margot_rs_execute_run <- function(command, input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin, allow_in_repo, report_detail) {
  force(bin)
  .margot_rs_flag(overwrite, "overwrite")
  .margot_rs_flag(export_csv, "export_csv")
  if (!is.null(threads)) .margot_rs_count(threads, "threads", 1)
  if (!is.null(report_detail) && (!is.character(report_detail) || length(report_detail) != 1L ||
      !report_detail %in% c("full", "compact"))) stop("report_detail must be full or compact")
  out_dir <- margot_rs_assert_external_dir(out_dir, allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- margot_rs_assert_external_dir(checkpoint_dir, allow_in_repo)
  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir)
  }
  lock <- file.path(out_dir, ".margot-client.lock")
  if (!dir.create(lock, showWarnings = FALSE)) {
    if (dir.exists(lock)) stop("output directory is locked: ", out_dir)
    stop("cannot create lock directory: ", lock, " (check permissions and available space)")
  }
  keep_backups <- FALSE
  on.exit({
    if (!keep_backups && unlink(lock, recursive = TRUE, expand = FALSE) != 0L) warning("cannot remove run backups and lock: ", lock)
  }, add = TRUE)
  tables_dir <- file.path(out_dir, "tables")
  if (!export_csv && .margot_rs_link(tables_dir)) stop("tables directory is a symbolic link: ", tables_dir)
  if (export_csv || dir.exists(tables_dir)) {
    tables_dir <- margot_rs_assert_external_dir(tables_dir, allow_in_repo)
  }
  tables <- .margot_rs_table_paths(tables_dir)
  input_path <- file.path(out_dir, "input.json")
  report_path <- file.path(out_dir, "report.json")
  primary <- c(input_path, report_path)
  paths <- c(primary, tables)
  if (any(.margot_rs_link(paths) | dir.exists(paths))) stop("output path is a symbolic link or directory")
  if (!overwrite && any(file.exists(paths))) stop("output exists: ", paths[which(file.exists(paths))[[1L]]])

  # stage the complete input; retain previous results until both Rust commands succeed
  staged_input <- file.path(lock, "input.json")
  staged_report <- file.path(lock, "report.json")
  .margot_rs_json(input, staged_input)
  stale <- if (overwrite && !export_csv) tables[file.exists(tables)] else character()
  outputs <- c(primary, stale)
  backups <- file.path(lock, c("previous-input", "previous-report"))
  existing <- file.exists(primary)
  if (any(existing) && !all(file.copy(primary[existing], backups[existing], overwrite = FALSE))) stop("cannot back up existing results")
  # tables may be on another filesystem; keep their temporary names beside them
  retired <- if (length(stale)) tempfile(paste0(".", basename(stale), "-"), tmpdir = tables_dir) else character()
  backups <- c(backups, retired)
  existing <- c(existing, rep(TRUE, length(stale)))
  changed <- logical(length(outputs))
  success <- FALSE
  on.exit({
    if (!success) {
      failed <- character()
      for (i in which(changed)) {
        restored <- if (existing[[i]]) {
          suppressWarnings(file.rename(backups[[i]], outputs[[i]]))
        } else {
          unlink(outputs[[i]], expand = FALSE) == 0L
        }
        if (!restored) failed <- c(failed, outputs[[i]])
      }
      if (length(failed)) {
        keep_backups <- TRUE
        warning("rollback failed for ", paste(failed, collapse = ", "), "; retained backups: ",
                paste(backups[file.exists(backups)], collapse = ", "), "; lock: ", lock)
      }
    }
  }, add = TRUE, after = FALSE)

  changed[[1L]] <- .margot_rs_publish(staged_input, input_path, overwrite)
  args <- c(command, input_path, "--out", staged_report,
            if (!is.null(checkpoint_dir)) c("--checkpoint-dir", checkpoint_dir),
            if (!is.null(threads)) c("--threads", as.character(as.integer(threads))),
            if (!is.null(report_detail)) c("--report-detail", report_detail))
  stdout <- file.path(lock, "stdout")
  .margot_rs_call(bin, args, stdout)
  report <- .margot_rs_read(staged_report)
  # retire the old tables together; rollback can restore each successful move
  if (length(stale)) {
    moved <- suppressWarnings(file.rename(stale, retired))
    changed[match(stale, outputs)] <- moved
    if (!all(moved)) {
      warning("cannot remove previous CSV tables: ", paste(stale[!moved], collapse = ", "))
      stop("cannot complete overwrite")
    }
  }
  changed[[2L]] <- .margot_rs_publish(staged_report, report_path, overwrite)
  if (export_csv) .margot_rs_call(bin, c("export", report_path, "--out-dir", tables_dir, if (overwrite) "--overwrite"), stdout)
  success <- TRUE
  if (length(retired) && unlink(retired, expand = FALSE) != 0L) {
    warning("cannot delete retired CSV files: ", paste(retired[file.exists(retired)], collapse = ", "))
  }
  result <- c(report, list(paths = list(input = input_path, report = report_path, tables = if (export_csv) tables else character())))
  if (command == "run-batch") return(structure(result, class = "margot_rs_batch_result"))
  structure(result, class = "margot_rs_result")
}

.margot_rs_print_regularisation <- function(x) {
  trim <- if (is.null(x$trim)) x$config$trim else x$trim
  if (!is.null(trim) && !is.null(x$regularisation_status)) {
    cat("Trim ", trim, " (", x$regularisation_status, ")\n", sep = "")
  }
  if (!is.null(x$regularisation_note)) cat(x$regularisation_note, "\n", sep = "")
}

print.margot_rs_batch_result <- function(x, ...) {
  count <- length(x$outcomes)
  cat("margot batch (", count, if (count == 1L) " outcome" else " outcomes", ")\n", sep = "")
  .margot_rs_print_regularisation(x)
  for (name in names(x$outcomes)) {
    point <- x$outcomes[[name]]$contrast$point
    value <- if (is.null(point)) "unavailable" else format(point, digits = 6L)
    cat(name, "  shifted minus natural = ", value, "\n", sep = "")
  }
  invisible(x)
}

print.margot_rs_result <- function(x, ...) {
  fmt <- function(point) if (is.null(point)) "unavailable" else format(point, digits = 6L)
  interval <- function(ci, reasons) {
    if (is.null(ci)) return(paste("95% CI unavailable:", paste(unlist(reasons), collapse = ", ")))
    paste0("95% CI [", fmt(ci[[1L]]), ", ", fmt(ci[[2L]]), "]")
  }
  cat("margot ", x$status, "\n", sep = "")
  .margot_rs_print_regularisation(x)
  for (name in c("natural", "shift", "contrast")) {
    arm <- x[[name]]
    cat(name, fmt(arm$point), " SE", fmt(arm$standard_error), " ", interval(arm$confidence_interval, x$interval_unavailable_reasons), "\n")
  }
  rr <- x$risk_ratio
  if (!is.null(rr)) {
    label <- if (x$config$outcome_kind == "binary") "Risk ratio" else "Mean ratio"
    cat(label, fmt(rr$ratio), " log ratio", fmt(rr$log_ratio), " ", interval(rr$confidence_interval, rr$interval_unavailable_reasons), "\n")
  }
  if (is.null(x$timings)) cat("Timings were not recorded.\n") else {
    cat("Elapsed", fmt(x$timings$total_seconds), "seconds;", length(x$timings$resumed_components), "components resumed\n")
  }
  invisible(x)
}
