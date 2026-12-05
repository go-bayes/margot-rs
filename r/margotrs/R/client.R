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

margot_rs_prepare_input <- function(data, id, weight = NULL, exposures, baseline = character(),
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

margot_rs_prepare_multi_wave_input <- function(data, id, weight = NULL, exposures, covariates_by_occasion,
                                               outcome, cluster = NULL, masks, exposure_domain,
                                               natural = NULL, shift = NULL,
                                               outcome_kind = c("continuous", "binary"), config,
                                               weight_dependencies = NULL, original_missingness = NULL,
                                               observation_reason = NULL, policy = NULL) {
  if (!is.list(config)) stop("expected a named config list")
  if (missing(outcome_kind) && !is.null(config$outcome_kind)) outcome_kind <- config$outcome_kind
  outcome_kind <- match.arg(outcome_kind)
  .margot_rs_prepare(data, id, weight, exposures, covariates_by_occasion, outcome, cluster, masks,
                     exposure_domain, natural, shift, outcome_kind, config, weight_dependencies,
                     original_missingness, observation_reason, 2L, policy = policy)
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

.margot_rs_unicode_whitespace <- c(
  0x0009L:0x000DL, 0x0020L, 0x0085L, 0x00A0L, 0x1680L,
  0x2000L:0x200AL, 0x2028L, 0x2029L, 0x202FL, 0x205FL, 0x3000L
)

.margot_rs_validate_outcome_name <- function(name) {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) {
    stop("batch outcome names must be nonempty, trimmed and free of control characters")
  }
  cps <- utf8ToInt(enc2utf8(name))
  if (!length(cps) || anyNA(cps) ||
      cps[[1L]] %in% .margot_rs_unicode_whitespace ||
      cps[[length(cps)]] %in% .margot_rs_unicode_whitespace ||
      any(cps <= 0x1FL | (cps >= 0x7FL & cps <= 0x9FL))) {
    stop("batch outcome names must be nonempty, trimmed and free of control characters")
  }
  if (name == "__batch__") stop("reserved batch outcome name __batch__")
  invisible(name)
}

# masks name the shared R2 through RT columns; each endpoint names its own final mask
margot_rs_prepare_multi_wave_batch_input <- function(data, id, weight = NULL, exposures, covariates_by_occasion,
                                                     outcomes, cluster = NULL, masks, exposure_domain,
                                                     natural = NULL, shift = NULL, config,
                                                     weight_dependencies = NULL, original_missingness = NULL,
                                                     observation_reason = NULL, policy = NULL) {
  if (!is.list(config) || is.null(names(config)) || anyDuplicated(names(config))) stop("expected a named config list")
  single_arm <- !is.null(policy)
  if (single_arm) {
    if (!is.null(natural) || !is.null(shift)) {
      stop("supply either 'policy' for single-arm estimation or both 'natural' and 'shift' for two-arm estimation")
    }
    if (isTRUE(config$request_risk_ratio)) {
      stop("request_risk_ratio requires two arms")
    }
  } else if (is.null(natural) || is.null(shift)) {
    stop("supply either 'policy' for single-arm estimation or both 'natural' and 'shift' for two-arm estimation")
  }
  if (is.null(weight)) {
    if (!is.null(weight_dependencies) && length(weight_dependencies) > 0L) {
      stop("weight = NULL cannot be combined with non-empty weight_dependencies")
    }
    weight_dependencies <- character(0)
  } else if (missing(weight_dependencies) || is.null(weight_dependencies)) {
    stop("supply weight_dependencies explicitly")
  }
  if (!is.list(outcomes) || !length(outcomes)) stop("batch requires at least one outcome")
  waves <- length(exposures)
  .margot_rs_count(waves, "exposure occasions", if (single_arm) 1 else 2, 64)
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
  shared_role_cols <- unique(c(exposures, masks, covariates))
  valid_reasons <- c("observed", "not_reached", "lost", "item_missing", "administrative", "unknown")
  valid_miss <- c("recorded", "unknown", "after_dropout", "item_missing", "administrative")
  for (i in seq_along(outcomes)) {
    spec <- outcomes[[i]]
    if (!is.list(spec) || anyDuplicated(names(spec)) || !all(required %in% names(spec)) ||
        !all(names(spec) %in% fields)) stop("invalid batch outcome fields at index ", i)
    if (!identical(spec$outcome_kind, "continuous") && !identical(spec$outcome_kind, "binary")) {
      stop("outcome_kind must be continuous or binary for batch outcome at index ", i)
    }
    name <- spec$name
    .margot_rs_validate_outcome_name(name)
    outcome_names[[i]] <- name
    if (anyDuplicated(outcome_names[seq_len(i)])) stop("batch outcome names must be unique")
    if (!is.null(spec$request_risk_ratio)) {
      .margot_rs_flag(spec$request_risk_ratio, "request_risk_ratio")
      if (single_arm && isTRUE(spec$request_risk_ratio)) {
        stop("request_risk_ratio requires two arms")
      }
    }
    if (i == 1L) {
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
        weight_dependencies = weight_dependencies, original_missingness = missingness, observation_reason = reasons,
        policy = policy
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
        if (!is.null(spec[[role]])) {
          if (role == "stage_one" && single_arm && waves == 1L && identical(spec[[role]], list())) {
            endpoint[[role]] <- list()
          } else {
            endpoint[[role]] <- .margot_rs_check_library(spec[[role]], role, spec$outcome_kind)
          }
        }
      }
      endpoints[[i]] <- endpoint
      cohort$outcome <- NULL
      cohort$original_missingness$Y <- NULL
      cohort$observation_masks <- head(cohort$observation_masks, -1L)
      cohort$observation_reason <- head(cohort$observation_reason, -1L)
      batch <- run[c("schema_version", if (single_arm) "policy" else c("natural", "shift"), "config")]
      batch$shared <- cohort
      last_shared_mask <- as.logical(cohort$observation_masks[[waves]])
    } else {
      endpoints[[i]] <- .margot_rs_validate_batch_endpoint(
        data, spec, name, waves, shared_role_cols, last_shared_mask,
        valid_reasons, valid_miss, config, single_arm = single_arm
      )
      if (is.null(spec$terminal) && is.null(shared_kind)) shared_kind <- spec$outcome_kind
    }
  }
  if (!is.null(shared_kind)) batch$config$outcome_kind <- shared_kind
  batch$config$terminal <- .margot_rs_check_library(config$terminal, "terminal", shared_kind)
  batch$outcomes <- endpoints
  batch
}

.margot_rs_validate_batch_endpoint <- function(data, spec, name, waves, shared_role_cols, last_shared_mask,
                                               valid_reasons, valid_miss, config, single_arm = FALSE) {
  if (!is.character(spec$outcome_kind) || length(spec$outcome_kind) != 1L || !is.null(dim(spec$outcome_kind)) ||
      !spec$outcome_kind %in% c("continuous", "binary")) {
    stop("outcome_kind must be \"continuous\" or \"binary\"")
  }
  if (!is.character(spec$outcome) || length(spec$outcome) != 1L || is.na(spec$outcome) ||
      !nzchar(spec$outcome) || !spec$outcome %in% names(data)) {
    stop("invalid column names for outcome")
  }
  if (!is.character(spec$final_mask) || length(spec$final_mask) != 1L || is.na(spec$final_mask) ||
      !nzchar(spec$final_mask) || !spec$final_mask %in% names(data)) {
    stop("invalid column names for masks")
  }
  if (spec$outcome %in% shared_role_cols || spec$final_mask %in% shared_role_cols ||
      identical(spec$outcome, spec$final_mask)) {
    stop("duplicate roles or reserved covariate names")
  }
  fm_raw <- data[[spec$final_mask]]
  if (!(is.logical(fm_raw) || is.numeric(fm_raw)) || !is.null(dim(fm_raw)) || !all(fm_raw %in% c(0, 1))) {
    stop("expected complete 0/1 masks in ", spec$final_mask)
  }
  fm <- as.logical(fm_raw)
  if (any(fm & !last_shared_mask)) stop("observation masks must be monotone")
  y <- data[[spec$outcome]]
  if (!is.numeric(y) || !is.null(dim(y)) || any(is.infinite(y) | is.nan(y))) {
    stop("expected finite numeric values or NA in ", spec$outcome)
  }
  if (any(!is.na(y[!fm]))) stop("outcome present on a row with R", waves + 1L, " = 0")
  if (anyNA(y[fm])) stop("missing reached value in Y")
  if (spec$outcome_kind == "binary" && !all(y[fm] %in% c(0, 1))) {
    stop("observed binary outcomes must be 0 or 1")
  }
  final_reason <- if (is.null(spec$final_observation_reason)) {
    .margot_rs_reasons(last_shared_mask, fm)
  } else {
    spec$final_observation_reason
  }
  if (!is.character(final_reason) || length(final_reason) != nrow(data) || !all(final_reason %in% valid_reasons) ||
      any((final_reason == "not_reached") != !last_shared_mask) ||
      any((final_reason == "observed") != fm)) {
    stop("invalid observation_reason at occasion ", waves)
  }
  y_miss <- if (is.null(spec$outcome_original_missingness)) {
    ifelse(is.na(y), "unknown", "recorded")
  } else {
    spec$outcome_original_missingness
  }
  if (!is.character(y_miss) || length(y_miss) != nrow(data) || !all(y_miss %in% valid_miss) ||
      any(y_miss[fm] != "recorded")) {
    stop("invalid original_missingness for Y")
  }
  endpoint <- list(name = name, outcome_kind = spec$outcome_kind, outcome = I(y),
                   final_mask = I(fm), final_observation_reason = I(final_reason),
                   outcome_original_missingness = I(y_miss))
  endpoint$request_risk_ratio <- spec$request_risk_ratio
  if (!is.null(spec$terminal)) {
    endpoint$terminal <- .margot_rs_check_library(spec$terminal, "terminal", spec$outcome_kind)
  } else {
    .margot_rs_check_library(config$terminal, "terminal", spec$outcome_kind)
  }
  for (role in c("stage_one", "observation_final")) {
    if (!is.null(spec[[role]])) {
      if (role == "stage_one" && single_arm && waves == 1L && identical(spec[[role]], list())) {
        endpoint[[role]] <- list()
      } else {
        endpoint[[role]] <- .margot_rs_check_library(spec[[role]], role, spec$outcome_kind)
      }
    }
  }
  endpoint
}

.margot_rs_integer_levels <- function(x) {
  is.numeric(x) && is.null(dim(x)) && length(x) > 0L && all(is.finite(x)) &&
    all(x == trunc(x) & x >= -2^31 & x < 2^31)
}

margot_rs_policy_map <- function(images = NULL, by_occasion = NULL) {
  if (is.null(images) == is.null(by_occasion)) stop("supply images or by_occasion")
  vector <- function(x) {
    if (!.margot_rs_integer_levels(x)) stop("expected integer policy images")
    I(unname(x))
  }
  if (!is.null(images)) return(list(kind = "deterministic_map", images = vector(images)))
  if (!is.list(by_occasion) || !length(by_occasion)) stop("expected one image vector per occasion")
  list(kind = "deterministic_map", by_occasion = unname(lapply(by_occasion, vector)))
}

margot_rs_policy_risk_ratio_ipsi <- function(treated_level, delta) {
  if (!.margot_rs_integer_levels(treated_level) || length(treated_level) != 1L) {
    stop("treated_level must be a single integer")
  }
  if (!is.numeric(delta) || !is.null(dim(delta)) || !length(delta) || any(!is.finite(delta) | delta <= 0)) {
    stop("delta must contain finite positive numbers")
  }
  list(kind = "risk_ratio_ipsi", treated_level = unname(treated_level),
       delta = if (length(delta) == 1L) unname(delta) else I(unname(delta)))
}

margot_rs_policy_kernel <- function(matrix = NULL, by_occasion = NULL) {
  if (is.null(matrix) == is.null(by_occasion)) stop("supply matrix or by_occasion")
  rows <- function(x) {
    if (!is.matrix(x) || !is.numeric(x) || !nrow(x) || nrow(x) != ncol(x) ||
        any(!is.finite(x) | x < 0 | x > 1) || any(abs(rowSums(x) - 1) > 1e-12)) {
      stop("expected a square row-stochastic matrix")
    }
    lapply(seq_len(nrow(x)), function(i) I(unname(x[i, ])))
  }
  if (!is.null(matrix)) return(list(kind = "kernel", matrix = rows(matrix)))
  if (!is.list(by_occasion) || !length(by_occasion)) stop("expected one matrix per occasion")
  list(kind = "kernel", by_occasion = unname(lapply(by_occasion, rows)))
}

.margot_rs_prepare_policy <- function(policy, domain, waves, tagged = FALSE) {
  image <- function(x) {
    if (!.margot_rs_integer_levels(x) || length(x) != length(domain) || !all(x %in% domain)) {
      stop("invalid policy images for exposure_domain")
    }
    I(unname(x))
  }
  occasion <- function(x, validate) {
    if (!is.list(x) || length(x) != waves) stop("provide one policy per occasion")
    unname(lapply(x, validate))
  }
  if (!is.list(policy)) {
    images <- image(policy)
    return(if (tagged) margot_rs_policy_map(images) else images)
  }
  if (is.null(policy$kind)) {
    images <- occasion(policy, image)
    return(if (tagged) margot_rs_policy_map(by_occasion = images) else images)
  }
  check_fields <- function(shared, indexed) {
    if (anyDuplicated(names(policy)) || !all(names(policy) %in% c("kind", shared, indexed)) ||
        is.null(policy[[shared]]) == is.null(policy[[indexed]])) stop("invalid tagged policy fields")
  }
  if (identical(policy$kind, "deterministic_map")) {
    check_fields("images", "by_occasion")
    return(if (!is.null(policy$images)) margot_rs_policy_map(image(policy$images)) else
             margot_rs_policy_map(by_occasion = occasion(policy$by_occasion, image)))
  }
  if (identical(policy$kind, "risk_ratio_ipsi")) {
    if (anyDuplicated(names(policy)) || !setequal(names(policy), c("kind", "treated_level", "delta"))) {
      stop("invalid risk_ratio_ipsi fields")
    }
    result <- margot_rs_policy_risk_ratio_ipsi(policy$treated_level, policy$delta)
    if (length(domain) != 2L || !result$treated_level %in% domain) stop("risk_ratio_ipsi requires a binary exposure_domain containing treated_level")
    if (!length(result$delta) %in% c(1L, waves)) stop("provide a single delta or one delta per occasion")
    return(result)
  }
  if (identical(policy$kind, "kernel")) {
    check_fields("matrix", "by_occasion")
    matrix_from_rows <- function(rows) {
      if (!is.list(rows) || length(rows) != length(domain) ||
          !all(vapply(rows, function(row) is.numeric(row) && length(row) == length(domain), logical(1L)))) {
        stop("kernel dimensions differ from exposure_domain")
      }
      do.call(rbind, rows)
    }
    return(if (!is.null(policy$matrix)) margot_rs_policy_kernel(matrix_from_rows(policy$matrix)) else
             margot_rs_policy_kernel(by_occasion = occasion(policy$by_occasion, matrix_from_rows)))
  }
  stop("unknown policy kind")
}

.margot_rs_identity_policy <- function(policy, domain) {
  if (!is.list(policy)) return(all(policy == domain))
  if (is.null(policy$kind)) return(all(vapply(policy, function(images) all(images == domain), logical(1L))))
  switch(policy$kind,
    deterministic_map = .margot_rs_identity_policy(if (is.null(policy$images)) policy$by_occasion else policy$images, domain),
    risk_ratio_ipsi = all(policy$delta == 1),
    kernel = {
      matrices <- if (is.null(policy$matrix)) policy$by_occasion else list(policy$matrix)
      all(vapply(matrices, function(rows) all(do.call(rbind, rows) == diag(nrow = length(domain))), logical(1L)))
    },
    FALSE
  )
}

margot_rs_prepare_positivity_input <- function(data, id, weight = NULL, exposures, covariates_by_occasion,
                                               exposure_domain, observation_masks, config, policies = list(),
                                               cluster = NULL, weight_dependencies = character(),
                                               original_missingness = NULL, observation_reason = NULL) {
  if (!is.list(policies) || (length(policies) && (is.null(names(policies)) ||
      anyNA(names(policies)) || any(!nzchar(names(policies))) ||
      any(trimws(names(policies)) != names(policies)) || anyDuplicated(names(policies)) ||
      any(grepl("\\p{Cc}", enc2utf8(names(policies)), perl = TRUE))))) {
    stop("policies must have unique, nonempty, trimmed names without control characters")
  }
  .margot_rs_prepare(data, id, weight, exposures, covariates_by_occasion, NULL, cluster, observation_masks,
                     exposure_domain, NULL, NULL, NULL, config, weight_dependencies, original_missingness,
                     observation_reason, 2L, positivity_policies = if (length(policies)) policies else structure(list(), names = character()))
}

.margot_rs_prepare <- function(data, id, weight, exposures, covariates_by_occasion, outcome, cluster, masks,
                               exposure_domain, natural, shift, outcome_kind, config, weight_dependencies,
                               original_missingness, observation_reason, schema_version, positivity_policies = NULL,
                               policy = NULL) {
  if (!is.data.frame(data) || !nrow(data) || anyDuplicated(names(data))) stop("expected a nonempty data.frame with unique column names")
  if (!is.list(config) || is.null(names(config)) || anyDuplicated(names(config))) stop("expected a named config list")
  outcome_free <- !is.null(positivity_policies)
  single_arm <- !outcome_free && !is.null(policy)
  if (single_arm && !identical(schema_version, 2L)) {
    stop("single-arm estimation requires schema_version 2")
  }
  if (!outcome_free) {
    if (single_arm && (!is.null(natural) || !is.null(shift))) {
      stop("supply either 'policy' for single-arm estimation or both 'natural' and 'shift' for two-arm estimation")
    }
    if (!single_arm && (is.null(natural) || is.null(shift))) {
      stop("supply either 'policy' for single-arm estimation or both 'natural' and 'shift' for two-arm estimation")
    }
  }
  if (outcome_free) {
    allowed <- c("outer_folds", "inner_folds", "root_seed", "combiner", "all_zero_policy",
                 "exposure", "observation", "trim", "max_threads", "record_timings", "report_detail")
    unknown <- setdiff(names(config), allowed)
    if (length(unknown)) stop("invalid positivity config fields: ", paste(unknown, collapse = ", "))
  } else {
    if (!is.null(config$outcome_kind) && !identical(config$outcome_kind, outcome_kind)) stop("conflicting outcome_kind in config")
    config$outcome_kind <- outcome_kind
  }
  column_names <- function(x, size, label) {
    if (length(x) != size || (length(x) && (!is.character(x) || anyNA(x) ||
        any(!nzchar(x)) || !all(x %in% names(data))))) stop("invalid column names for ", label)
  }
  for (name in c("id", if (!is.null(weight)) "weight", if (!outcome_free) "outcome")) column_names(get(name), 1L, name)
  waves <- if (schema_version == 1L) 2L else length(exposures)
  .margot_rs_count(waves, "exposure occasions", if (outcome_free || single_arm) 1 else 2, 64)
  column_names(exposures, waves, "exposures")
  complete <- outcome_free && identical(masks, "complete")
  if (!complete) column_names(masks, waves, "masks")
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
  if (anyDuplicated(c(exposures, outcome, if (!complete) masks, covariate_names)) ||
      any(covariate_names %in% c(exposure_names, "Y", mask_names, "participant_id", "cluster_id", "baseline_population_weight")) ||
      (outcome_free && any(grepl("^[AR][0-9]+$", covariate_names, ignore.case = TRUE) |
                           tolower(covariate_names) %in% c("y", "outcome", "outcome_kind", "terminal", "stage_one",
                                                           "final_mask", "observation_final", "final_observation_reason")))) {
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
  if (is.null(weight)) {
    weights <- rep(1, nrow(data))
  } else {
    weights <- numeric_column(weight)
    if (anyNA(weights) || any(weights <= 0)) stop("weights must be positive and finite")
  }
  mask <- function(name) {
    x <- data[[name]]
    if (!(is.logical(x) || is.numeric(x)) || !is.null(dim(x)) || !all(x %in% c(0, 1))) stop("expected complete 0/1 masks in ", name)
    as.logical(x)
  }
  observed <- if (complete) {
    rep(list(rep(TRUE, nrow(data))), waves)
  } else if (outcome_free) {
    unname(lapply(masks, mask))
  } else {
    c(list(rep(TRUE, nrow(data))), unname(lapply(masks, mask)))
  }
  if (!all(observed[[1L]])) stop("baseline mask must be true")
  transitions <- seq_len(length(observed) - 1L)
  for (t in transitions) {
    if (any(observed[[t + 1L]] & !observed[[t]])) stop("observation masks must be monotone")
  }
  if (!.margot_rs_integer_levels(exposure_domain) || anyDuplicated(exposure_domain) ||
      (outcome_free && length(exposure_domain) < 2L)) stop("expected distinct integer exposure levels")
  if (!outcome_free) {
    tag_policy <- identical(schema_version, 2L)
    if (single_arm) {
      policy_images <- .margot_rs_prepare_policy(policy, exposure_domain, waves, tagged = tag_policy)
    } else {
      if (length(exposure_domain) < 2L) stop("expected at least two distinct integer exposure levels")
      natural_images <- .margot_rs_prepare_policy(natural, exposure_domain, waves, tagged = tag_policy)
      shift_images <- .margot_rs_prepare_policy(shift, exposure_domain, waves, tagged = tag_policy)
    }
  }
  exposure <- unname(lapply(exposures, numeric_column))
  for (x in exposure) if (!all(x[!is.na(x)] %in% exposure_domain)) stop("exposure outside declared domain")
  sources <- setNames(exposure, exposure_names)
  reached <- setNames(observed, c(exposure_names, if (!outcome_free) "Y"))
  if (!outcome_free) {
    terminal <- observed[[waves + 1L]]
    y <- numeric_column(outcome)
    if (any(!is.na(y[!terminal]))) stop("outcome present on a row with R", waves + 1L, " = 0")
    if (outcome_kind == "binary" && !all(y[terminal] %in% c(0, 1))) stop("observed binary outcomes must be 0 or 1")
    sources$Y <- y
  }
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
  if (complete) {
    if (length(observation_reason)) stop("complete masks require empty or omitted observation_reason")
    observation_reason <- list()
    transitions <- integer()
  }
  if (is.null(observation_reason)) {
    observation_reason <- lapply(transitions, function(t) {
      .margot_rs_reasons(observed[[t]], observed[[t + 1L]])
    })
  }
  reasons <- c("observed", "not_reached", "lost", "item_missing", "administrative", "unknown")
  if (!is.list(observation_reason) || length(observation_reason) != length(transitions)) stop("expected one observation_reason vector per transition")
  for (i in transitions) {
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
  has_trim <- "trim" %in% names(config) && (!outcome_free || !is.null(config[["trim"]]))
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
  if (!outcome_free && !has_trim && !has_profile) config$trim <- 0.999
  choices <- list(combiner = c("simplex", "normalised_nnls"))
  if (!outcome_free) choices$inference <- c("point_only", "point_allowed", "interval_required")
  if (outcome_free && !is.null(config$all_zero_policy)) {
    choices$all_zero_policy <- c("fail", "best_validation_loss")
  }
  if (!is.null(config$weight_mechanism)) choices$weight_mechanism <- c("known_baseline_rule", "estimated", "unknown")
  if (!is.null(config$report_detail)) {
    choices$report_detail <- if (!outcome_free && schema_version == 2L) c("full", "compact", "eif") else c("full", "compact")
  }
  for (name in names(choices)) {
    value <- config[[name]]
    if (!is.character(value) || length(value) != 1L || !is.null(dim(value))) stop("invalid ", name)
    attributes(value) <- NULL
    if (!value %in% choices[[name]]) stop("invalid ", name)
    config[[name]] <- value
  }
  if (is.null(weight)) {
    if (!is.null(weight_dependencies) && length(weight_dependencies) > 0L) {
      stop("weight = NULL cannot be combined with non-empty weight_dependencies")
    }
    if (!outcome_free) {
      if (!is.null(config$weight_mechanism) && !identical(config$weight_mechanism, "known_baseline_rule")) {
        stop("weight = NULL requires omitted or 'known_baseline_rule' weight_mechanism")
      }
      config$weight_mechanism <- "known_baseline_rule"
    }
    weight_dependencies <- character(0)
  } else {
    if (!outcome_free && identical(config$inference, "interval_required") &&
        !identical(config$weight_mechanism, "known_baseline_rule")) {
      stop("interval_required with a weight column requires config$weight_mechanism = 'known_baseline_rule'")
    }
    if (is.null(weight_dependencies)) {
      if (!is.null(config$weight_mechanism) && config$weight_mechanism != "unknown") {
        stop("supply weight_dependencies explicitly for weight_mechanism = ", config$weight_mechanism)
      }
      weight_dependencies <- character(0)
    }
  }
  if (!is.character(weight_dependencies) || !is.null(dim(weight_dependencies)) ||
      anyNA(weight_dependencies) || anyDuplicated(weight_dependencies) ||
      !all(weight_dependencies %in% baseline)) stop("weight_dependencies must name baseline covariates")
  for (name in c("outer_folds", "inner_folds")) .margot_rs_count(config[[name]], name, 2, 65535)
  .margot_rs_count(config$root_seed, "root_seed", 0, 2^53 - 1)
  if (!is.null(config$max_threads)) .margot_rs_count(config$max_threads, "max_threads", 1)
  if (!outcome_free && !"skip_identity_exposure_laws" %in% names(config)) {
    config$skip_identity_exposure_laws <- TRUE
  }
  for (name in intersect(names(config), c("skip_identity_exposure_laws", "record_timings",
                                          "request_risk_ratio", "fail_on_degraded_exposure_law",
                                          "fail_on_degraded_nuisance_law"))) {
    .margot_rs_flag(config[[name]], name)
  }
  if (!is.null(config$retain_stage_predictions)) {
    if (!single_arm) {
      stop("retain_stage_predictions is only supported for schema version 2 single-arm runs")
    }
    .margot_rs_flag(config$retain_stage_predictions, "retain_stage_predictions")
    if (isTRUE(config$retain_stage_predictions) && !is.null(config$report_detail) &&
        !identical(config$report_detail, "full")) {
      stop("retain_stage_predictions requires report_detail = 'full'")
    }
  }
  if (single_arm) {
    if (isTRUE(config$request_risk_ratio)) {
      stop("request_risk_ratio requires two arms")
    }
    if (length(exposure_domain) < 2L &&
        !(isTRUE(config$skip_identity_exposure_laws) && .margot_rs_identity_policy(policy_images, exposure_domain))) {
      stop("expected at least two distinct integer exposure levels unless all exposure laws are skipped")
    }
  }
  roles <- if (outcome_free) c("exposure", if (!is.null(config$observation)) "observation") else
    c("exposure", "observation", "observation_r3", "terminal", "stage_one")
  if (outcome_free && "observation" %in% roles && (complete || waves < 2L)) {
    stop("observation fitting requires explicit masks and at least two exposure occasions")
  }
  for (role in roles) {
    library <- config[[role]]
    if (role == "observation_r3" && is.null(library)) next
    if (single_arm && waves == 1L && role == "stage_one" && (is.null(library) || identical(library, list()))) {
      config$stage_one <- list()
      next
    }
    if (!outcome_free && schema_version == 2L && role == "exposure" && identical(library, list()) &&
        isTRUE(config$skip_identity_exposure_laws)) {
      if (single_arm && .margot_rs_identity_policy(policy_images, exposure_domain)) next
      if (!single_arm && .margot_rs_identity_policy(natural_images, exposure_domain) &&
          .margot_rs_identity_policy(shift_images, exposure_domain)) next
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
                 observation_reason = unname(lapply(observation_reason, I)))
  if (outcome_free) {
    cohort$observation_masks <- if (complete) list(kind = "complete") else
      list(kind = "explicit", masks = cohort$observation_masks)
    policies <- lapply(positivity_policies, .margot_rs_prepare_policy, domain = exposure_domain, waves = waves, tagged = TRUE)
    return(list(schema_version = 1L, cohort = cohort, policies = policies, config = config))
  }
  cohort$outcome <- I(y)
  if (single_arm) {
    return(list(schema_version = schema_version, cohort = cohort, policy = policy_images, config = config))
  }
  list(schema_version = schema_version, cohort = cohort, natural = natural_images, shift = shift_images, config = config)
}

.margot_rs_json <- function(x, path) {
  # jsonlite uses 15 significant digits with digits = NA. Request 17 significant digits.
  jsonlite::write_json(x, path, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null")
}

.margot_rs_read <- function(path) jsonlite::read_json(path, simplifyVector = FALSE)

.margot_rs_sniff_report_type <- function(path) {
  con <- file(path, open = "rb")
  on.exit(close(con), add = TRUE)
  raw_bytes <- readBin(con, what = "raw", n = 4096L)
  if (!length(raw_bytes)) return(NULL)
  head_txt <- rawToChar(raw_bytes[raw_bytes != as.raw(0L)])
  m <- regexec('"report_type"\\s*:\\s*"([^"]+)"', head_txt, perl = TRUE)
  hit <- regmatches(head_txt, m)[[1L]]
  if (length(hit) >= 2L) hit[[2L]] else NULL
}

.margot_rs_read_report <- function(path, bin = NULL) {
  threshold <- getOption("margot_rs.disk_backed_full_threshold_bytes", 64 * 1024 * 1024)
  sz <- suppressWarnings(file.info(path)$size)
  if (is.finite(sz) && sz > threshold) {
    if (is.null(bin)) bin <- margot_rs_locate_bin()
    if (!file.exists(bin)) {
      stop("report.json exceeds disk-backed threshold (", sz, " bytes) and margot-rs binary is unavailable: ", bin,
           call. = FALSE)
    }
    tmp_out <- tempfile(fileext = ".json")
    tmp_err <- tempfile()
    on.exit(unlink(c(tmp_out, tmp_err)), add = TRUE)
    st <- system2(bin, shQuote(c("inspect", path, "--format", "json", "--include-eif")),
                  stdout = tmp_out, stderr = tmp_err)
    if (!identical(st, 0L) || !file.exists(tmp_out) || isTRUE(file.info(tmp_out)$size == 0)) {
      err_msg <- if (file.exists(tmp_err)) paste(readLines(tmp_err, warn = FALSE), collapse = "\n") else ""
      out_msg <- if (file.exists(tmp_out) && isTRUE(file.info(tmp_out)$size < 16384)) {
        paste(readLines(tmp_out, warn = FALSE), collapse = "\n")
      } else {
        ""
      }
      detail <- paste(c(err_msg, out_msg)[nzchar(c(err_msg, out_msg))], collapse = " | ")
      stop("margot-rs inspect --format json --include-eif failed (exit ", st, ") for disk-backed report ",
           path, if (nzchar(detail)) paste0(": ", detail), call. = FALSE)
    }
    rep <- jsonlite::read_json(tmp_out, simplifyVector = FALSE)
    attr(rep, "margot_rs_disk_backed_full") <- TRUE
    return(rep)
  }
  .margot_rs_read(path)
}

.margot_rs_pid_alive <- function(pid) {
  if (!is.numeric(pid) || length(pid) != 1L || is.na(pid) || pid <= 0) return(TRUE)
  pid_int <- as.integer(pid)
  if (.Platform$OS.type == "unix") {
    out <- tryCatch(
      suppressWarnings(system2("ps", c("-p", as.character(pid_int), "-o", "pid="), stdout = TRUE, stderr = FALSE)),
      error = function(e) "alive"
    )
    st <- attr(out, "status")
    if (!is.null(st) && st != 0L) return(FALSE)
    return(any(nzchar(trimws(out))))
  }
  TRUE
}

.margot_rs_escape_regex <- function(x) {
  gsub("([][{}()+*^$.|?\\\\])", "\\\\\\1", x)
}

.margot_rs_worker_alive_for_dir <- function(lock, out_dir) {
  if (.Platform$OS.type != "unix") return(FALSE)
  lines <- tryCatch(
    suppressWarnings(system2("ps", c("-ww", "-ax", "-o", "pid=,args="), stdout = TRUE, stderr = FALSE)),
    error = function(e) character()
  )
  if (!length(lines)) return(FALSE)
  target_lock <- normalizePath(lock, mustWork = FALSE)
  target_out <- normalizePath(out_dir, mustWork = FALSE)
  # Match exact path boundaries so `/tmp/run` never false-matches `/tmp/run_2`.
  boundary_pat <- function(p) paste0("(^|[[:space:]'\"=])", .margot_rs_escape_regex(p), "($|[/[:space:]'\"])")
  pat_lock <- boundary_pat(target_lock)
  pat_out <- boundary_pat(target_out)
  any(grepl("(^|[/[:space:]])margot-rs([[:space:]]|$)", lines, perl = TRUE) &
      (grepl(pat_lock, lines, perl = TRUE) | grepl(pat_out, lines, perl = TRUE)))
}

.margot_rs_write_owner <- function(lock, owner_meta) {
  tmp <- file.path(lock, "owner.json.tmp")
  dest <- file.path(lock, "owner.json")
  .margot_rs_json(owner_meta, tmp)
  if (!isTRUE(suppressWarnings(file.rename(tmp, dest)))) {
    stop("cannot update client lock journal: ", dest)
  }
  invisible(dest)
}

.margot_rs_copy_backup_atomic <- function(src, dest) {
  tmp <- paste0(dest, ".tmp")
  unlink(tmp, expand = FALSE)
  if (!isTRUE(file.copy(src, tmp, overwrite = TRUE))) return(FALSE)
  src_sz <- suppressWarnings(file.info(src)$size)
  tmp_sz <- suppressWarnings(file.info(tmp)$size)
  if (!is.finite(src_sz) || !is.finite(tmp_sz) || src_sz != tmp_sz) {
    unlink(tmp, expand = FALSE)
    return(FALSE)
  }
  if (!isTRUE(suppressWarnings(file.rename(tmp, dest)))) {
    unlink(tmp, expand = FALSE)
    return(FALSE)
  }
  TRUE
}

.margot_rs_acquire_recovery_guard <- function(recover_lock, this_host) {
  # Atomic POSIX hard-link publication ensures the guard file already contains
  # complete owner metadata the instant it appears, and refusing to auto-reclaim
  # an existing guard prevents two simultaneous recoverers from racing on rollback.
  tmp <- tempfile(".margot-recover-", tmpdir = dirname(recover_lock))
  on.exit(unlink(tmp, expand = FALSE), add = TRUE)
  jsonlite::write_json(
    list(pid = Sys.getpid(), host = this_host, started_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")),
    tmp, auto_unbox = TRUE
  )
  isTRUE(suppressWarnings(file.link(tmp, recover_lock)))
}

.margot_rs_try_recover_stale_lock <- function(lock, out_dir) {
  this_host <- as.character(Sys.info()[["nodename"]])
  recover_lock <- paste0(lock, ".recovering")
  if (!.margot_rs_acquire_recovery_guard(recover_lock, this_host)) return(FALSE)
  on.exit(unlink(recover_lock, expand = FALSE), add = TRUE)

  # Re-read lock ownership strictly AFTER acquiring exclusive recovery guard while keeping
  # `lock` itself in place throughout rollback so no concurrent writer or recoverer can enter.
  if (!dir.exists(lock)) return(FALSE)
  owner_path <- file.path(lock, "owner.json")
  if (!file.exists(owner_path)) return(FALSE)
  owner <- tryCatch(jsonlite::read_json(owner_path, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(owner) || is.null(owner$pid) || is.null(owner$host)) return(FALSE)
  if (!identical(as.character(owner$host), this_host)) return(FALSE)
  if (.margot_rs_pid_alive(as.numeric(owner$pid))) return(FALSE)
  if (.margot_rs_worker_alive_for_dir(lock, out_dir)) return(FALSE)

  stage <- if (is.null(owner$stage)) "legacy" else as.character(owner$stage)
  prev_input <- file.path(lock, "previous-input")
  prev_report <- file.path(lock, "previous-report")
  input_path <- file.path(out_dir, "input.json")
  report_path <- file.path(out_dir, "report.json")
  retired_map <- owner$retired_tables

  if (identical(stage, "committed")) {
    # All outputs (input.json, report.json, and tables/*.csv) were already published;
    # NEVER roll back a committed result — only clean up retired backups and the lock.
    if (is.list(retired_map) && length(retired_map)) {
      for (entry in retired_map) {
        if (!is.null(entry$retired) && file.exists(entry$retired)) {
          unlink(entry$retired, expand = FALSE)
        }
      }
    }
  } else if (identical(stage, "preparing") || identical(stage, "running") || identical(stage, "legacy")) {
    # Outputs in out_dir were not replaced (or legacy backups may have been truncated mid-copy);
    # restore backups only when the target file is missing so intact committed files are never overwritten.
    if (file.exists(prev_input) && !file.exists(input_path)) {
      if (!isTRUE(suppressWarnings(file.rename(prev_input, input_path)))) return(FALSE)
    }
    if (file.exists(prev_report) && !file.exists(report_path)) {
      if (!isTRUE(suppressWarnings(file.rename(prev_report, report_path)))) return(FALSE)
    }
  } else {
    # stage == "publishing": restore finalized backups and retired CSVs without ever deleting
    # an existing CSV whose retirement rename had not yet occurred.
    had_input <- isTRUE(owner$had_input)
    had_report <- isTRUE(owner$had_report)
    if (had_input) {
      if (file.exists(prev_input) && !isTRUE(suppressWarnings(file.rename(prev_input, input_path)))) return(FALSE)
    } else if (file.exists(input_path)) {
      if (unlink(input_path, expand = FALSE) != 0L) return(FALSE)
    }
    if (had_report) {
      if (file.exists(prev_report) && !isTRUE(suppressWarnings(file.rename(prev_report, report_path)))) return(FALSE)
    } else if (file.exists(report_path)) {
      if (unlink(report_path, expand = FALSE) != 0L) return(FALSE)
    }
    retired_dests <- character()
    if (is.list(retired_map) && length(retired_map)) {
      for (entry in retired_map) {
        if (!is.null(entry$dest)) retired_dests <- c(retired_dests, as.character(entry$dest))
        if (!is.null(entry$retired) && !is.null(entry$dest) && file.exists(entry$retired)) {
          if (!isTRUE(suppressWarnings(file.rename(entry$retired, entry$dest)))) return(FALSE)
        }
      }
    }
    if (!is.null(owner$tables_dir) && dir.exists(owner$tables_dir)) {
      all_csvs <- .margot_rs_table_paths(
        owner$tables_dir,
        union(.margot_rs_table_names, .margot_rs_positivity_table_names)
      )
      # Only remove newly created CSVs that were NOT part of the prior committed table set.
      for (p in all_csvs) {
        if (!p %in% retired_dests && file.exists(p)) {
          if (unlink(p, expand = FALSE) != 0L || file.exists(p)) return(FALSE)
        }
      }
    }
  }
  if (unlink(lock, recursive = TRUE, expand = FALSE) != 0L) return(FALSE)
  message("recovered stale margot-rs client lock (stage=", stage, ") from dead PID ",
          owner$pid, " in ", out_dir)
  TRUE
}

.margot_rs_call <- function(bin, args, stdout, plan_output = NULL, partial_batch_output = NULL) {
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
  if (!is.null(partial_batch_output) && status == 3L && file.exists(partial_batch_output)) {
    partial <- tryCatch(.margot_rs_read_report(partial_batch_output, bin = bin), error = function(e) NULL)
    if (identical(partial$status, "partial") && length(partial$outcomes) > 0L && length(partial$failed_outcomes) > 0L) {
      return(invisible(status))
    }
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
                          export_csv = TRUE, bin = margot_rs_locate_bin(), allow_in_repo = FALSE,
                          report_detail = NULL, law_store_dir = NULL) {
  .margot_rs_execute_run("run", input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin,
                         allow_in_repo, report_detail, law_store_dir = law_store_dir)
}

margot_rs_run_batch <- function(input, out_dir, threads = NULL, overwrite = FALSE,
                                bin = margot_rs_locate_bin(), allow_in_repo = FALSE, report_detail = NULL,
                                checkpoint_dir = NULL, export_csv = TRUE, law_store_dir = NULL,
                                continue_on_outcome_error = FALSE) {
  if (!is.null(names(input$outcomes))) input$outcomes <- unname(input$outcomes)
  .margot_rs_execute_run("run-batch", input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin,
                         allow_in_repo, report_detail, law_store_dir = law_store_dir,
                         continue_on_outcome_error = continue_on_outcome_error)
}

margot_rs_positivity <- function(input, out_dir, threads = NULL, overwrite = FALSE, export_csv = TRUE,
                                 bin = margot_rs_locate_bin(), allow_in_repo = FALSE,
                                 report_detail = NULL, checkpoint_dir = NULL, law_store_dir = NULL) {
  .margot_rs_execute_run("positivity", input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin,
                         allow_in_repo, report_detail, law_store_dir = law_store_dir)
}

.margot_rs_table_names <- c("estimates", "support", "learning", "timings")

.margot_rs_positivity_table_names <- c("policies", "support", "exposure_levels", "learning", "timings")

.margot_rs_table_paths <- function(directory, table_names = .margot_rs_table_names) {
  setNames(file.path(directory, paste0(table_names, ".csv")), table_names)
}

margot_rs_read_tables <- function(result) {
  table_names <- if (inherits(result, "margot_rs_positivity_result")) .margot_rs_positivity_table_names else .margot_rs_table_names
  if (inherits(result, c("margot_rs_result", "margot_rs_batch_result", "margot_rs_positivity_result"))) {
    paths <- result$paths$tables
    if (!length(paths)) stop("This result has no exported CSV tables. Run with export_csv = TRUE.")
    paths <- paths[table_names]
  } else if (is.character(result) && length(result) == 1L && !is.na(result) && dir.exists(result)) {
    tables_dir <- file.path(result, "tables")
    report_path <- file.path(result, "report.json")
    if (file_test("-f", report_path)) {
      report_type <- .margot_rs_sniff_report_type(report_path)
      if (identical(report_type, "positivity")) {
        table_names <- .margot_rs_positivity_table_names
      } else if (!is.null(report_type) && !identical(report_type, "run") && !identical(report_type, "batch")) {
        stop("Unsupported report_type in ", report_path)
      }
    } else {
      directories <- c(result, tables_dir)
      has_estimates <- any(file_test("-f", file.path(directories, "estimates.csv")))
      has_policies <- any(file_test("-f", file.path(directories, "policies.csv")))
      if (has_estimates && has_policies) stop("Ambiguous CSV layout: found both estimates.csv and policies.csv")
      if (has_policies) table_names <- .margot_rs_positivity_table_names
    }
    paths <- .margot_rs_table_paths(result, table_names)
    present <- file_test("-f", paths)
    if (!all(present) && dir.exists(tables_dir)) {
      nested <- .margot_rs_table_paths(tables_dir, table_names)
      if (all(file_test("-f", nested)) || !any(present)) paths <- nested
    }
  } else {
    stop("Supply a margot result or an existing directory containing the exported CSV tables.")
  }
  missing_tables <- is.na(paths) | !file_test("-f", paths)
  if (any(missing_tables)) stop("Missing exported CSV tables: ", paste0(table_names[missing_tables], ".csv", collapse = ", "))
  lapply(paths, function(path) {
    size <- file.size(path)
    if (is.na(size) || size == 0) stop("Empty or unreadable exported CSV file: ", path)
    header_line <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
    if (!length(header_line) || !nzchar(trimws(header_line))) stop("Empty CSV header in ", path)
    columns <- names(utils::read.csv(text = header_line, check.names = FALSE))
    # outcome labels such as "001" and "NA" must survive import unchanged
    labels <- c("outcome", "estimand", "scale", "unavailable_reasons", "interval_status",
                "regularisation_status", "regularisation_note", "arm", "role",
                "candidate", "failure_reason", "phase", "resumed_component", "diagnostic", "policy_name",
                "policy_kind", "policy", "blocking_reasons", "preview_basis", "exposure_law_digest",
                "observed_mass_quantiles", "observed_q_quantiles", "mechanical_constants", "ratio_quantiles",
                "predicted_prob_quantiles", "calibration")
    classes <- ifelse(columns %in% labels, "character", NA_character_)
    classes[columns %in% c("interval_available", "failed", "skipped_identity_exposure_law")] <- "logical"
    classes[columns %in% c("occasion", "reached", "unreached", "reached_censored", "policy_zero", "positive",
                           "observed", "zero_observed_mass", "positive_above_cap", "fold",
                           "missing_predictions", "observed_next", "censored_next", "zero_q_on_observed",
                           "policy_zero_count", "mechanical_branch_count", "estimated_positive_count",
                           "estimated_zero_count", "invalid_ratio_count", "zero_fitted_destination_mass_count",
                           "unseen_demanded_level_in_training_fold_count", "observed_count", "min_outer_train_count",
                           "zero_count_train_folds", "zero_predicted_mass_count")] <- "integer"
    classes[columns %in% c("point", "standard_error", "ci_low", "ci_high", "exposure_outside_fraction",
                           "raw_joint_outside_fraction", "effective_sample_size", "cap_threshold",
                           "fraction_positive_above_cap", "retained_factor_mass_fraction", "trim",
                           "max_cumulative_weight_unweighted", "max_cumulative_weight_weighted",
                           "top_1pct_contrast_variance_share", "untrimmed_correction_shift",
                           "untrimmed_correction_shift_se", "weight", "validation_loss", "seconds", "count",
                           "threshold", "capped_ess", "level", "reached_weight_sum", "min_positive_observed_mass",
                           "weighted_brier_score", "weighted_log_loss", "weighted_retention_rate",
                           "min_positive_q_on_observed", "policy_zero_fraction", "mechanical_branch_fraction",
                           "upper_tail_gt_10_fraction", "lower_tail_lt_0_1_fraction", "weighted_mean_ratio",
                           "weighted_unsupported_policy_mass", "exposure_ess", "exposure_cluster_ess",
                           "exposure_ess_ratio", "exposure_cluster_ess_ratio", "retention_ess",
                           "retention_cluster_ess", "retention_ess_ratio", "retention_cluster_ess_ratio",
                           "observed_weighted_prevalence", "implied_shifted_prevalence", "mean_predicted_prob")] <- "numeric"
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

.margot_rs_execute_run <- function(command, input, out_dir, checkpoint_dir, threads, overwrite, export_csv, bin,
                                   allow_in_repo, report_detail, law_store_dir = NULL,
                                   continue_on_outcome_error = FALSE, preflight_failed = NULL) {
  force(bin)
  .margot_rs_flag(overwrite, "overwrite")
  .margot_rs_flag(export_csv, "export_csv")
  .margot_rs_flag(continue_on_outcome_error, "continue_on_outcome_error")
  if (!is.null(threads)) .margot_rs_count(threads, "threads", 1)
  allowed_details <- if (command == "positivity") c("full", "compact") else c("full", "compact", "eif")
  if (!is.null(report_detail)) {
    if (!is.character(report_detail) || length(report_detail) != 1L || !is.null(dim(report_detail))) {
      stop(if (command == "positivity") "report_detail must be full or compact" else "report_detail must be full, compact or eif")
    }
    attributes(report_detail) <- NULL
    if (!report_detail %in% allowed_details) {
      stop(if (command == "positivity") "report_detail must be full or compact" else "report_detail must be full, compact or eif")
    }
  }
  out_dir <- margot_rs_assert_external_dir(out_dir, allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- margot_rs_assert_external_dir(checkpoint_dir, allow_in_repo)
  if (!is.null(law_store_dir)) law_store_dir <- margot_rs_assert_external_dir(law_store_dir, allow_in_repo)
  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir)
  }
  lock <- file.path(out_dir, ".margot-client.lock")
  if (!dir.create(lock, showWarnings = FALSE)) {
    if (dir.exists(lock)) {
      if (!.margot_rs_try_recover_stale_lock(lock, out_dir) || !dir.create(lock, showWarnings = FALSE)) {
        stop("output directory is locked: ", out_dir)
      }
    } else {
      stop("cannot create lock directory: ", lock, " (check permissions and available space)")
    }
  }
  owner_meta <- list(
    pid = Sys.getpid(),
    host = as.character(Sys.info()[["nodename"]]),
    started_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    stage = "preparing"
  )
  .margot_rs_write_owner(lock, owner_meta)
  keep_backups <- FALSE
  on.exit({
    if (!keep_backups && unlink(lock, recursive = TRUE, expand = FALSE) != 0L) warning("cannot remove run backups and lock: ", lock)
  }, add = TRUE)
  tables_dir <- file.path(out_dir, "tables")
  if (!export_csv && .margot_rs_link(tables_dir)) stop("tables directory is a symbolic link: ", tables_dir)
  if (export_csv || dir.exists(tables_dir)) {
    tables_dir <- margot_rs_assert_external_dir(tables_dir, allow_in_repo)
  }
  table_names <- if (command == "positivity") .margot_rs_positivity_table_names else .margot_rs_table_names
  tables <- .margot_rs_table_paths(tables_dir, table_names)
  all_tables <- .margot_rs_table_paths(tables_dir, union(.margot_rs_table_names, .margot_rs_positivity_table_names))
  input_path <- file.path(out_dir, "input.json")
  report_path <- file.path(out_dir, "report.json")
  primary <- c(input_path, report_path)
  paths <- c(primary, all_tables)
  if (any(.margot_rs_link(paths) | dir.exists(paths))) stop("output path is a symbolic link or directory")
  if (!overwrite && any(file.exists(paths))) stop("output exists: ", paths[which(file.exists(paths))[[1L]]])

  # Stage the complete input inside the lock so fresh overwrite = FALSE runs never leave
  # an orphaned input.json if killed before Rust succeeds.
  staged_input <- file.path(lock, "staged-input.json")
  staged_report <- file.path(lock, "report.json")
  .margot_rs_json(input, staged_input)
  existing_tables <- if (overwrite) all_tables[file.exists(all_tables)] else character()
  outputs <- c(primary, existing_tables)
  backups <- file.path(lock, c("previous-input", "previous-report"))
  existing <- file.exists(primary)
  if (any(existing)) {
    for (idx in which(existing)) {
      if (!.margot_rs_copy_backup_atomic(primary[[idx]], backups[[idx]])) {
        stop("cannot back up existing results: ", basename(primary[[idx]]))
      }
    }
  }
  # Existing CSV tables may be on another filesystem; retire them beside tables_dir via atomic rename.
  retired <- if (length(existing_tables)) {
    tempfile(paste0(".", basename(existing_tables), "-"), tmpdir = tables_dir)
  } else {
    character()
  }
  backups <- c(backups, retired)
  existing <- c(existing, rep(TRUE, length(existing_tables)))
  changed <- logical(length(outputs))
  success <- FALSE
  on.exit({
    if (!success) {
      failed <- character()
      if (export_csv && dir.exists(tables_dir)) {
        for (p in tables) {
          if (file.exists(p) && !p %in% existing_tables) unlink(p, expand = FALSE)
        }
      }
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

  owner_meta$stage <- "running"
  owner_meta$had_input <- existing[[1L]]
  owner_meta$had_report <- existing[[2L]]
  owner_meta$tables_dir <- tables_dir
  .margot_rs_write_owner(lock, owner_meta)

  staged_preflight <- NULL
  if (command == "run-batch" && length(preflight_failed) > 0L) {
    staged_preflight <- file.path(lock, "preflight_failures.json")
    .margot_rs_json(preflight_failed, staged_preflight)
  }
  args <- c(command, staged_input, "--out", staged_report,
            if (!is.null(checkpoint_dir)) c("--checkpoint-dir", checkpoint_dir),
            if (!is.null(law_store_dir)) c("--law-store-dir", law_store_dir),
            if (isTRUE(continue_on_outcome_error)) "--continue-on-outcome-error",
            if (!is.null(staged_preflight)) c("--preflight-failures-json", staged_preflight),
            if (!is.null(threads)) c("--threads", as.character(as.integer(threads))),
            if (!is.null(report_detail)) c("--report-detail", report_detail))
  stdout <- file.path(lock, "stdout")
  exit_status <- if (command == "run-batch" && isTRUE(continue_on_outcome_error)) {
    .margot_rs_call(bin, args, stdout, partial_batch_output = staged_report)
  } else {
    .margot_rs_call(bin, args, stdout)
  }
  report <- .margot_rs_read_report(staged_report, bin = bin)

  retired_entries <- if (length(existing_tables)) {
    lapply(seq_along(existing_tables), function(k) list(dest = unname(existing_tables[[k]]), retired = unname(retired[[k]])))
  } else {
    list()
  }
  owner_meta$stage <- "publishing"
  owner_meta$retired_tables <- retired_entries
  .margot_rs_write_owner(lock, owner_meta)

  # Retire all previous CSV tables together so any crash during publish/export restores them cleanly.
  if (length(existing_tables)) {
    moved <- suppressWarnings(file.rename(existing_tables, retired))
    changed[match(existing_tables, outputs)] <- moved
    if (!all(moved)) {
      warning("cannot remove previous CSV tables: ", paste(existing_tables[!moved], collapse = ", "))
      stop("cannot complete overwrite")
    }
  }
  changed[[1L]] <- .margot_rs_publish(staged_input, input_path, overwrite)
  changed[[2L]] <- .margot_rs_publish(staged_report, report_path, overwrite)
  if (export_csv) .margot_rs_call(bin, c("export", report_path, "--out-dir", tables_dir, if (overwrite) "--overwrite"), stdout)

  # Record commit point atomically before deleting retired backups or unlocking:
  # a crash after this line must NEVER roll back the committed result.
  owner_meta$stage <- "committed"
  .margot_rs_write_owner(lock, owner_meta)
  success <- TRUE
  if (length(retired) && unlink(retired, expand = FALSE) != 0L) {
    warning("cannot delete retired CSV files: ", paste(retired[file.exists(retired)], collapse = ", "))
  }
  if (identical(exit_status, 3L) && length(report$failed_outcomes)) {
    warning("margot-rs batch completed partially; failed outcomes: ",
            paste(names(report$failed_outcomes), collapse = ", "), call. = FALSE)
  }
  result <- c(report, list(paths = list(input = input_path, report = report_path, tables = if (export_csv) tables else character())))
  class <- switch(command, "run-batch" = "margot_rs_batch_result",
                  positivity = "margot_rs_positivity_result", "margot_rs_result")
  res <- structure(result, class = class)
  if (isTRUE(attr(report, "margot_rs_disk_backed_full"))) {
    attr(res, "margot_rs_disk_backed_full") <- TRUE
  }
  if (export_csv && all(file_test("-f", tables))) {
    attr(res, "margot_rs_tables") <- margot_rs_read_tables(res)
  }
  res
}

.margot_rs_print_regularisation <- function(x) {
  trim <- if (is.null(x[["trim"]])) x[["config"]][["trim"]] else x[["trim"]]
  reg_status <- x[["regularisation_status"]]
  if (!is.null(trim) && !is.null(reg_status)) {
    cat("Trim ", trim, " (", reg_status, ")\n", sep = "")
  }
  reg_note <- x[["regularisation_note"]]
  if (!is.null(reg_note)) cat(reg_note, "\n", sep = "")
}

.margot_rs_print_degraded_exposure_laws <- function(degraded, indent = "") {
  if (!length(degraded)) return(invisible(NULL))
  labels <- vapply(degraded, function(item) {
    failed <- paste(unlist(item$failed_candidates), collapse = ", ")
    paste0(item$task, " (failed: ", failed, ")")
  }, character(1L))
  cat(indent, "Warning: degraded exposure laws fell back to marginal mean after candidate failure: ",
      paste(labels, collapse = "; "), "\n", sep = "")
}

print.margot_rs_batch_result <- function(x, ...) {
  fmt <- function(point) if (is.null(point)) "unavailable" else format(point, digits = 6L)
  interval <- function(ci, reasons, status = NULL, binding = FALSE) {
    if (is.null(ci)) return(paste("95% CI unavailable:", paste(unlist(reasons), collapse = ", ")))
    badge <- if (identical(status, "approximate_binding_trim") || isTRUE(binding)) " [approximate_binding_trim]" else ""
    paste0("95% CI [", fmt(ci[[1L]]), ", ", fmt(ci[[2L]]), "]", badge)
  }
  single_arm <- identical(x[["estimation_mode"]], "single_arm")
  count <- length(x[["outcomes"]])
  failed <- length(x[["failed_outcomes"]])
  suffix <- if (failed > 0L) paste0(", ", failed, " failed; partial") else ""
  cat("margot ", if (single_arm) "single_arm " else "", "batch (",
      count, if (count == 1L) " outcome" else " outcomes", suffix, ")\n", sep = "")
  .margot_rs_print_regularisation(x)
  for (name in names(x[["outcomes"]])) {
    outcome <- x[["outcomes"]][[name]]
    if (single_arm) {
      arm <- outcome[["policy"]]
      oor <- if (isTRUE(outcome[["estimate_out_of_range"]])) " [binary point outside [0, 1]]" else ""
      cat(name, "  policy = ", fmt(arm[["point"]]),
          "  SE ", fmt(arm[["standard_error"]]), "  ",
          interval(arm[["confidence_interval"]], outcome[["interval_unavailable_reasons"]],
                   outcome[["interval_status"]], outcome[["trim_binding_warning"]]),
          oor, "\n", sep = "")
    } else {
      contrast <- outcome[["contrast"]]
      cat(name, "  shifted minus natural = ", fmt(contrast[["point"]]),
          "  SE ", fmt(contrast[["standard_error"]]), "  ",
          interval(contrast[["confidence_interval"]], outcome[["interval_unavailable_reasons"]],
                   outcome[["interval_status"]], outcome[["trim_binding_warning"]]), "\n", sep = "")
    }
    .margot_rs_print_degraded_exposure_laws(outcome[["degraded_exposure_laws"]], indent = "  ")
  }
  if (failed > 0L) {
    cat("Failed outcomes (", failed, "):\n", sep = "")
    for (name in names(x[["failed_outcomes"]])) {
      entry <- x[["failed_outcomes"]][[name]]
      cat("  ", name, " [", entry[["stage"]], "]: ", entry[["error"]], "\n", sep = "")
    }
  }
  invisible(x)
}

print.margot_rs_result <- function(x, ...) {
  fmt <- function(point) if (is.null(point)) "unavailable" else format(point, digits = 6L)
  interval <- function(ci, reasons, status = NULL, binding = FALSE) {
    if (is.null(ci)) return(paste("95% CI unavailable:", paste(unlist(reasons), collapse = ", ")))
    badge <- if (identical(status, "approximate_binding_trim") || isTRUE(binding)) " [approximate_binding_trim]" else ""
    paste0("95% CI [", fmt(ci[[1L]]), ", ", fmt(ci[[2L]]), "]", badge)
  }
  single_arm <- identical(x[["estimation_mode"]], "single_arm")
  cat("margot ", if (single_arm) "single_arm " else "", x[["status"]], "\n", sep = "")
  .margot_rs_print_regularisation(x)
  .margot_rs_print_degraded_exposure_laws(x[["degraded_exposure_laws"]])
  if (single_arm) {
    arm <- x[["policy"]]
    cat("policy", fmt(arm[["point"]]), " SE", fmt(arm[["standard_error"]]), " ",
        interval(arm[["confidence_interval"]], x[["interval_unavailable_reasons"]],
                 x[["interval_status"]], x[["trim_binding_warning"]]), "\n")
    if (isTRUE(x[["estimate_out_of_range"]])) {
      cat("Note: binary point estimate lies outside [0, 1] (retained unprojected)\n")
    }
  } else {
    for (name in c("natural", "shift", "contrast")) {
      arm <- x[[name]]
      cat(name, fmt(arm[["point"]]), " SE", fmt(arm[["standard_error"]]), " ",
          interval(arm[["confidence_interval"]], x[["interval_unavailable_reasons"]],
                   x[["interval_status"]], x[["trim_binding_warning"]]), "\n")
    }
    rr <- x[["risk_ratio"]]
    if (!is.null(rr)) {
      label <- if (x[["config"]][["outcome_kind"]] == "binary") "Risk ratio" else "Mean ratio"
      cat(label, fmt(rr[["ratio"]]), " log ratio", fmt(rr[["log_ratio"]]), " ",
          interval(rr[["confidence_interval"]], rr[["interval_unavailable_reasons"]],
                   x[["interval_status"]], x[["trim_binding_warning"]]), "\n")
    }
  }
  timings <- x[["timings"]]
  if (is.null(timings)) {
    cat("Timings were not recorded.\n")
  } else {
    recovery <- timings[["law_recovery"]]
    if (is.null(recovery) && isTRUE(x[["schema_version"]] == 2L) && is.null(timings[["resumed_components"]])) {
      recovery <- timings
    }
    if (is.null(recovery)) {
      cat("Elapsed", fmt(timings[["total_seconds"]]), "seconds;", length(timings[["resumed_components"]]), "components resumed\n")
    } else {
      cat("Elapsed", fmt(timings[["total_seconds"]]), "seconds\n")
      if (!is.null(recovery[["recovered_shared_laws"]])) {
        cat("Recovered laws:", recovery[["recovered_shared_laws"]], "shared,",
            recovery[["recovered_terminal_observation_laws"]], "terminal observation,",
            recovery[["recovered_terminal_outcome_laws"]], "terminal outcome\n")
      }
    }
  }
  invisible(x)
}

print.margot_rs_positivity_result <- function(x, ...) {
  cat("Margot positivity audit\n")
  cat(x$baseline$n_participants, "participants,", length(x$exposure_laws), "exposure occasions,",
      x$baseline$independent_units, "independent units\n")
  for (name in names(x$policies)) {
    policy <- x$policies[[name]]
    reasons <- if (length(policy$blocking_reasons)) paste(unlist(policy$blocking_reasons), collapse = ", ") else "none"
    cat(name, "(", policy$policy_kind, ")  Blocking reasons ", reasons, "\n", sep = "")
  }
  invisible(x)
}

margot_rs_read_stage_predictions <- function(x, outcome = NULL, bin = NULL) {
  extract_one <- function(rep, label = NULL) {
    sp <- rep[["stage_predictions"]]
    om <- rep[["outer_membership"]]
    if (is.null(sp) || !is.list(sp) || !length(sp)) {
      prefix <- if (!is.null(label)) paste0("outcome '", label, "': ") else ""
      stop(prefix, "report does not contain retained stage_predictions; re-run with report_detail = 'full' and retain_stage_predictions = TRUE",
           call. = FALSE)
    }
    list(stage_predictions = sp, outer_membership = om)
  }

  read_from_disk <- function(report_path, filter_outcome = NULL) {
    if (!is.character(report_path) || length(report_path) != 1L || !file_test("-f", report_path)) {
      stop("saved report.json not found for stage_predictions extraction", call. = FALSE)
    }
    if (is.null(bin)) bin <- margot_rs_locate_bin()
    if (!file.exists(bin)) {
      stop("margot-rs binary is unavailable for reading stage_predictions: ", bin, call. = FALSE)
    }
    tmp_out <- tempfile(fileext = ".json")
    tmp_err <- tempfile()
    on.exit(unlink(c(tmp_out, tmp_err)), add = TRUE)
    cli_args <- c("inspect", report_path, "--format", "json", "--include-stage-predictions")
    if (!is.null(filter_outcome)) {
      cli_args <- c(cli_args, paste0("--outcome=", filter_outcome))
    }
    st <- system2(bin, shQuote(cli_args), stdout = tmp_out, stderr = tmp_err)
    if (!identical(st, 0L) || !file.exists(tmp_out) || isTRUE(file.info(tmp_out)$size == 0)) {
      err_msg <- if (file.exists(tmp_err)) paste(readLines(tmp_err, warn = FALSE), collapse = "\n") else ""
      out_msg <- if (file.exists(tmp_out) && isTRUE(file.info(tmp_out)$size < 16384)) {
        paste(readLines(tmp_out, warn = FALSE), collapse = "\n")
      } else {
        ""
      }
      detail <- paste(c(err_msg, out_msg)[nzchar(c(err_msg, out_msg))], collapse = " | ")
      stop("margot-rs inspect --format json --include-stage-predictions failed (exit ", st, ") for ",
           report_path, if (nzchar(detail)) paste0(": ", detail), call. = FALSE)
    }
    jsonlite::read_json(tmp_out, simplifyVector = FALSE)
  }

  verify_disk_identity <- function(expected, loaded, filter_outcome = NULL) {
    if (!identical(expected[["estimation_mode"]], loaded[["estimation_mode"]])) {
      stop("saved report.json on disk no longer matches this in-memory result (estimation_mode changed)", call. = FALSE)
    }
    if (!is.null(expected[["outcomes"]])) {
      if (is.null(loaded[["outcomes"]]) ||
          !identical(expected[["shared_laws_digest"]], loaded[["shared_laws_digest"]])) {
        stop("saved report.json on disk no longer matches this in-memory batch result (shared_laws_digest changed)", call. = FALSE)
      }
      if (is.null(filter_outcome) &&
          !identical(sort(names(expected[["outcomes"]])), sort(names(loaded[["outcomes"]])))) {
        stop("saved report.json on disk no longer matches this in-memory batch result (outcome set changed)", call. = FALSE)
      }
      check_names <- if (!is.null(filter_outcome)) filter_outcome else names(expected[["outcomes"]])
      for (nm in check_names) {
        exp_o <- expected[["outcomes"]][[nm]]
        got_o <- loaded[["outcomes"]][[nm]]
        if (is.null(got_o) ||
            !identical(exp_o[["cohort_digest"]], got_o[["cohort_digest"]]) ||
            !identical(exp_o[["fold_digest"]], got_o[["fold_digest"]]) ||
            !identical(exp_o[["policy_image"]], got_o[["policy_image"]])) {
          stop("saved report.json on disk no longer matches this in-memory batch result for outcome '", nm, "'", call. = FALSE)
        }
      }
    } else if (!identical(expected[["cohort_digest"]], loaded[["cohort_digest"]]) ||
               !identical(expected[["fold_digest"]], loaded[["fold_digest"]]) ||
               !identical(expected[["policy_image"]], loaded[["policy_image"]])) {
      stop("saved report.json on disk no longer matches this in-memory result (likely overwritten)", call. = FALSE)
    }
  }

  if (!is.null(outcome) && (!is.character(outcome) || length(outcome) != 1L || !nzchar(outcome))) {
    stop("outcome must be a single non-empty character string", call. = FALSE)
  }

  rep <- if (is.character(x) && length(x) == 1L) {
    report_path <- if (dir.exists(x)) file.path(x, "report.json") else x
    read_from_disk(report_path, filter_outcome = outcome)
  } else if (inherits(x, c("margot_rs_result", "margot_rs_batch_result")) || is.list(x)) {
    if (!is.null(outcome) && is.null(x[["outcomes"]])) {
      stop("outcome argument is only valid for batch reports", call. = FALSE)
    }
    if (!is.null(outcome) && !outcome %in% names(x[["outcomes"]])) {
      stop("supply a single valid outcome name from: ", paste(names(x[["outcomes"]]), collapse = ", "), call. = FALSE)
    }
    if (isTRUE(attr(x, "margot_rs_disk_backed_full"))) {
      loaded <- read_from_disk(x[["paths"]][["report"]], filter_outcome = outcome)
      verify_disk_identity(x, loaded, filter_outcome = outcome)
      loaded
    } else {
      x
    }
  } else {
    stop("expected a margot_rs_result, margot_rs_batch_result, report.json path, or output directory", call. = FALSE)
  }

  outcomes <- rep[["outcomes"]]
  if (!is.null(outcomes) && is.list(outcomes)) {
    if (!is.null(outcome)) {
      if (!outcome %in% names(outcomes)) {
        stop("outcome '", outcome, "' not found in report", call. = FALSE)
      }
      return(extract_one(outcomes[[outcome]], outcome))
    }
    return(setNames(lapply(names(outcomes), function(nm) extract_one(outcomes[[nm]], nm)), names(outcomes)))
  }
  if (!is.null(outcome)) {
    stop("outcome argument is only valid for batch reports", call. = FALSE)
  }
  extract_one(rep)
}
