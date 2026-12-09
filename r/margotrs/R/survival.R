# discrete-time survival and competing-risks LMTP specification and estimation

#' Specify a discrete-time survival and competing-risks LMTP cohort
#'
#' Validates participant identifiers, absorbing event indicators (`events`),
#' optional mutually exclusive competing-event indicators (`competing`),
#' exposures (`NULL` or length `1..tau`, discrete or continuous), covariates,
#' optional interval censoring masks (`censoring`, length `tau`), baseline
#' weights, and optional clustering once without copying covariate columns.
#'
#' Within each interval `t = 1..tau`, the temporal ordering is
#' `L_t -> A_t (when t <= T_A) -> R_{t+1} -> (Y_t, D_t)`. Once a participant
#' experiences `Y_t = 1` or `D_t = 1`, later covariates, exposures, and
#' censoring indicators are not read and may be `NA`.
#'
#' @param data Nonempty `data.frame` with unique column names.
#' @param id Single column name containing unique non-missing participant IDs.
#' @param events Character vector of length `tau` (`1..64`) naming absorbing
#'   binary `0/1` event-of-interest columns `Y_1..Y_tau`.
#' @param competing Optional character vector of length `tau` naming absorbing
#'   binary `0/1` competing-event columns `D_1..D_tau`, mutually exclusive with
#'   `events`.
#' @param exposures Either `NULL` (censoring-only survival, `T_A = 0`) or a
#'   character vector of length `1..tau` naming exposures `A_1..A_{T_A}`.
#' @param exposure_domain Optional integer vector of distinct exposure levels
#'   for discrete exposures (`T_A >= 1`).
#' @param baseline Character vector of baseline (`occasion = 1`) covariate
#'   column names.
#' @param time_varying Optional list of time-varying covariate character
#'   vectors: `NULL`, length `tau - 1` (occasions `2..tau`), or length `tau`
#'   (occasions `1..tau`, matching `baseline` if nonempty).
#' @param censoring Either `NULL` (complete ascertainment through `tau`) or a
#'   character vector of length `tau` naming binary `0/1` or logical
#'   `R_2..R_{tau+1}` interval-observation masks.
#' @param weight Optional single column name of strictly positive finite
#'   baseline population weights.
#' @param weight_mechanism Optional `"known_baseline_rule"`, `"estimated"`, or
#'   `"unknown"`.
#' @param weight_dependencies Character vector of baseline covariates on which
#'   the weights depend.
#' @param cluster Optional single column name identifying independent sampling
#'   clusters.
#' @param exposure_type `"discrete"` (default) or `"continuous"`.
#' @return An object of class `"margotrs_lmtp_survival_spec"`.
#' @export
margotrs_lmtp_survival_spec <- function(
  data,
  id,
  events,
  competing = NULL,
  exposures = NULL,
  exposure_domain = NULL,
  baseline = character(),
  time_varying = NULL,
  censoring = NULL,
  weight = NULL,
  weight_mechanism = NULL,
  weight_dependencies = NULL,
  cluster = NULL,
  exposure_type = c("discrete", "continuous")
) {
  exposure_type <- match.arg(exposure_type)
  if (!is.data.frame(data) || !nrow(data) || anyDuplicated(names(data))) {
    stop("expected a nonempty data.frame with unique column names", call. = FALSE)
  }
  n <- nrow(data)
  col_exists <- function(x, size, label) {
    if (length(x) != size || (length(x) && (!is.character(x) || anyNA(x) ||
        any(!nzchar(x)) || !all(x %in% names(data))))) {
      stop("invalid column names for ", label, call. = FALSE)
    }
  }
  col_exists(id, 1L, "id")
  if (!is.null(weight)) col_exists(weight, 1L, "weight")
  if (!is.null(cluster)) col_exists(cluster, 1L, "cluster")

  if (!is.character(events) || !length(events) || anyNA(events) ||
      any(!nzchar(events)) || anyDuplicated(events) || !all(events %in% names(data))) {
    stop("events must be a nonempty character vector of unique column names in data", call. = FALSE)
  }
  tau <- length(events)
  .margotrs_count(tau, "survival intervals", 1L, 64L)

  if (!is.null(competing)) {
    if (!is.character(competing) || length(competing) != tau || anyNA(competing) ||
        any(!nzchar(competing)) || anyDuplicated(competing) || !all(competing %in% names(data))) {
      stop("competing must be NULL or a character vector of length tau naming columns in data",
           call. = FALSE)
    }
  }

  if (is.null(exposures) || !length(exposures)) {
    if (identical(exposure_type, "continuous")) {
      stop("exposure_type = 'continuous' requires declared exposure columns", call. = FALSE)
    }
    if (!is.null(exposure_domain)) {
      stop("censoring-only survival specs (exposures = NULL) must leave exposure_domain = NULL",
           call. = FALSE)
    }
    exposures <- character(0)
    exposure_waves <- 0L
  } else {
    if (!is.character(exposures) || anyNA(exposures) || any(!nzchar(exposures)) ||
        anyDuplicated(exposures) || !all(exposures %in% names(data))) {
      stop("exposures must be NULL or a vector of unique column names in data", call. = FALSE)
    }
    exposure_waves <- length(exposures)
    if (exposure_waves > tau) {
      stop("length(exposures) cannot exceed length(events) = ", tau, call. = FALSE)
    }
    if (identical(exposure_type, "continuous")) {
      if (!is.null(exposure_domain)) {
        stop("continuous exposure survival specs must leave exposure_domain = NULL", call. = FALSE)
      }
    } else if (!is.null(exposure_domain)) {
      if (!.margotrs_integer_levels(exposure_domain) || anyDuplicated(exposure_domain) ||
          length(exposure_domain) < 2L) {
        stop("exposure_domain must contain at least two distinct finite integers", call. = FALSE)
      }
      exposure_domain <- as.integer(unname(exposure_domain))
    }
  }

  if (is.null(baseline)) baseline <- character(0)
  col_exists(baseline, length(baseline), "baseline")
  if (is.null(time_varying)) {
    covariates_by_occasion <- c(list(baseline), rep(list(character(0)), tau - 1L))
  } else if (is.list(time_varying) && length(time_varying) == tau - 1L) {
    covariates_by_occasion <- c(list(baseline), unname(time_varying))
  } else if (is.list(time_varying) && length(time_varying) == tau) {
    if (length(baseline) && !identical(baseline, time_varying[[1L]])) {
      stop("when time_varying has length tau, omit baseline or pass matching baseline covariates",
           call. = FALSE)
    }
    covariates_by_occasion <- unname(time_varying)
  } else {
    stop("time_varying must be NULL, a list of length tau - 1, or a list of length tau",
         call. = FALSE)
  }
  for (t in seq_len(tau)) {
    if (is.null(covariates_by_occasion[[t]])) covariates_by_occasion[[t]] <- character(0)
    col_exists(covariates_by_occasion[[t]], length(covariates_by_occasion[[t]]), "covariates")
  }
  baseline <- covariates_by_occasion[[1L]]
  covariate_names <- unlist(covariates_by_occasion, use.names = FALSE)

  if (!is.null(censoring) && !length(censoring)) censoring <- NULL
  if (!is.null(censoring)) {
    if (!is.character(censoring) || length(censoring) != tau || anyNA(censoring) ||
        any(!nzchar(censoring)) || anyDuplicated(censoring) || !all(censoring %in% names(data))) {
      stop("censoring must be NULL or a character vector of length tau naming R2..R_{tau+1}",
           call. = FALSE)
    }
  }

  role_cols <- c(exposures, censoring, events, competing, covariate_names)
  if (anyDuplicated(role_cols)) {
    stop("duplicate column roles across exposures, censoring, events, competing, and covariates",
         call. = FALSE)
  }

  participant_ids <- .margotrs_format_ids(data[[id]], id)
  if (anyDuplicated(participant_ids)) stop("duplicate participant identifiers", call. = FALSE)
  cluster_ids <- if (!is.null(cluster)) .margotrs_format_ids(data[[cluster]], cluster) else NULL
  independent_units <- if (is.null(cluster_ids)) n else length(unique(cluster_ids))
  sampling_unit <- if (is.null(cluster_ids)) "participant" else "cluster"

  if (!is.null(weight_mechanism)) {
    if (!is.character(weight_mechanism) || length(weight_mechanism) != 1L ||
        !weight_mechanism %in% c("known_baseline_rule", "estimated", "unknown")) {
      stop("invalid weight_mechanism", call. = FALSE)
    }
  }
  if (is.null(weight)) {
    if (!is.null(weight_dependencies) && length(weight_dependencies) > 0L) {
      stop("weight = NULL cannot be combined with non-empty weight_dependencies", call. = FALSE)
    }
    if (!is.null(weight_mechanism) && !identical(weight_mechanism, "known_baseline_rule")) {
      stop("weight = NULL requires omitted or 'known_baseline_rule' weight_mechanism", call. = FALSE)
    }
    weight_dependencies <- character(0)
  } else {
    w_col <- .margotrs_check_numeric_col(data[[weight]], weight)
    if (anyNA(w_col) || any(w_col <= 0)) stop("weights must be positive and finite", call. = FALSE)
    if (is.null(weight_dependencies)) {
      if (identical(weight_mechanism, "unknown")) {
        weight_dependencies <- character(0)
      } else {
        stop("supply weight_dependencies explicitly when weight is set", call. = FALSE)
      }
    }
  }
  if (!is.character(weight_dependencies) || anyNA(weight_dependencies) ||
      anyDuplicated(weight_dependencies) || !all(weight_dependencies %in% baseline)) {
    stop("weight_dependencies must name baseline covariates", call. = FALSE)
  }

  # Inductive at-risk masks for local continuous policy compilation & early validation.
  at_risk <- vector("list", tau)
  cur_risk <- rep(TRUE, n)
  for (t in seq_len(tau)) {
    at_risk[[t]] <- cur_risk
    r_next <- if (is.null(censoring)) {
      rep(TRUE, n)
    } else {
      raw_r <- data[[censoring[[t]]]]
      if (anyNA(raw_r[cur_risk])) {
        stop("missing censoring mask on at-risk rows in ", censoring[[t]], call. = FALSE)
      }
      if (is.logical(raw_r)) {
        raw_r
      } else if (is.numeric(raw_r) && all(raw_r[!is.na(raw_r)] %in% c(0, 1))) {
        raw_r == 1
      } else {
        stop("censoring column must be logical or 0/1: ", censoring[[t]], call. = FALSE)
      }
    }
    comp_t <- cur_risk & isTRUE(TRUE) & !is.na(r_next) & r_next
    y_col <- data[[events[[t]]]]
    if (anyNA(y_col[comp_t]) || !all(y_col[comp_t] %in% c(0, 1))) {
      stop("event column must be non-missing 0/1 on observed intervals: ", events[[t]], call. = FALSE)
    }
    if (!is.null(competing)) {
      d_col <- data[[competing[[t]]]]
      if (anyNA(d_col[comp_t]) || !all(d_col[comp_t] %in% c(0, 1))) {
        stop("competing column must be non-missing 0/1 on observed intervals: ",
             competing[[t]], call. = FALSE)
      }
      cur_risk <- comp_t & (y_col == 0) & (d_col == 0)
    } else {
      cur_risk <- comp_t & (y_col == 0)
    }
  }

  # Infer discrete exposure domain from at-risk rows if omitted and T_A >= 1.
  if (exposure_waves > 0L && identical(exposure_type, "discrete") && is.null(exposure_domain)) {
    vals <- integer(0)
    for (t in seq_len(exposure_waves)) {
      acol <- .margotrs_check_numeric_col(data[[exposures[[t]]]], exposures[[t]])
      ar <- acol[at_risk[[t]]]
      if (anyNA(ar)) stop("missing at-risk exposure in ", exposures[[t]], call. = FALSE)
      if (!.margotrs_integer_levels(ar)) {
        stop("discrete exposures must be finite integers in ", exposures[[t]], call. = FALSE)
      }
      vals <- c(vals, as.integer(ar))
    }
    exposure_domain <- sort(unique(vals))
    if (length(exposure_domain) < 2L) {
      stop("discrete exposure_domain must contain at least two distinct levels", call. = FALSE)
    }
  }

  structure(
    list(
      data = data,
      id = id,
      events = events,
      competing = competing,
      exposures = exposures,
      exposure_waves = exposure_waves,
      exposure_type = exposure_type,
      exposure_domain = exposure_domain,
      baseline = baseline,
      covariates_by_occasion = covariates_by_occasion,
      covariate_names = covariate_names,
      censoring = censoring,
      weight = weight,
      weight_mechanism = weight_mechanism,
      weight_dependencies = weight_dependencies,
      cluster = cluster,
      tau = tau,
      n_participants = n,
      independent_units = independent_units,
      sampling_unit = sampling_unit,
      at_risk = at_risk
    ),
    class = "margotrs_lmtp_survival_spec"
  )
}

#' @export
print.margotrs_lmtp_survival_spec <- function(x, ...) {
  cat("margotrs survival LMTP specification\n")
  cat("  participants:   ", x$n_participants, " (", x$independent_units, " ",
      x$sampling_unit, "s)\n", sep = "")
  cat("  intervals:      tau = ", x$tau, ", exposure_waves = ", x$exposure_waves,
      " (", x$exposure_type, ")\n", sep = "")
  cat("  competing risk: ", if (is.null(x$competing)) "none" else "declared", "\n", sep = "")
  cat("  censoring:      ", if (is.null(x$censoring)) "complete" else "interval masks", "\n", sep = "")
  invisible(x)
}

.margotrs_compile_survival_policy <- function(policy, spec) {
  if (!inherits(policy, "margotrs_lmtp_policy")) {
    stop("policies must be constructed with margotrs_lmtp_policy_*()", call. = FALSE)
  }
  t_a <- spec$exposure_waves
  if (t_a == 0L) {
    stop("policies cannot be supplied when exposure_waves = 0", call. = FALSE)
  }
  if (identical(spec$exposure_type, "discrete")) {
    return(.margotrs_compile_policy(policy, domain = spec$exposure_domain, waves = t_a))
  }
  # Continuous exposure survival policy compiled against inductive at_risk masks.
  if (!policy$kind %in% c("natural", "shift_continuous", "threshold", "policy_fn")) {
    stop("discrete policy '", policy$kind, "' cannot be used with continuous survival exposures",
         call. = FALSE)
  }
  if (identical(policy$kind, "natural")) {
    return(list(kind = "natural"))
  }
  if (!is.null(policy$waves) && any(policy$waves > t_a)) {
    stop("policy waves exceed exposure_waves = ", t_a, call. = FALSE)
  }
  active_waves <- if (is.null(policy$waves)) seq_len(t_a) else policy$waves
  n <- spec$n_participants
  values <- vector("list", t_a)
  for (t in seq_len(t_a)) {
    if (!t %in% active_waves) {
      values[t] <- list(NULL)
      next
    }
    reached <- spec$at_risk[[t]]
    obs <- as.numeric(spec$data[[spec$exposures[[t]]]])
    a_r <- obs[reached]
    if (identical(policy$kind, "shift_continuous")) {
      d_t <- if (length(policy$delta) == 1L) policy$delta[[1L]] else policy$delta[[t]]
      cand <- a_r + d_t
      sh_r <- if (identical(policy$boundary, "keep")) {
        ifelse(cand >= policy$min & cand <= policy$max, cand, a_r)
      } else {
        pmin(pmax(cand, policy$min), policy$max)
      }
    } else if (identical(policy$kind, "threshold")) {
      sh_r <- if (identical(policy$direction, "lower")) pmax(a_r, policy$threshold) else pmin(a_r, policy$threshold)
    } else {
      sh_r <- as.numeric(policy$fn(spec$data[reached, , drop = FALSE], spec$exposures[[t]], t))
    }
    if (length(sh_r) != sum(reached) || any(!is.finite(sh_r))) {
      stop("continuous survival policy produced non-finite shifted values at wave ", t, call. = FALSE)
    }
    full <- rep(NA_real_, n)
    full[reached] <- sh_r
    values[[t]] <- full
  }
  out <- list(
    kind = "shifted_exposure",
    values = values,
    allow_singular_shift = isTRUE(policy$allow_singular_shift)
  )
  if (!is.null(policy$label)) out$label <- policy$label
  out
}

.margotrs_write_survival_input <- function(
  path,
  spec,
  natural_wire,
  shift_wire,
  policy_wire,
  config
) {
  data <- spec$data
  n <- spec$n_participants
  tau <- spec$tau
  t_a <- spec$exposure_waves

  # Build covariates and history_map (wrap every JSON sequence in I() to block auto_unbox).
  covariates <- list()
  history_map <- vector("list", tau)
  running <- character(0)
  for (t in seq_len(tau)) {
    if (t > 1L && (t - 1L) <= t_a) {
      running <- c(running, paste0("A", t - 1L))
    }
    cov_t <- spec$covariates_by_occasion[[t]]
    for (nm in cov_t) {
      covariates[[nm]] <- list(
        available_occasion = as.integer(t),
        values = I(as.numeric(data[[nm]]))
      )
    }
    running <- c(running, cov_t)
    history_map[[t]] <- I(running)
  }
  if (!length(covariates)) covariates <- structure(list(), names = character(0))

  weights <- if (is.null(spec$weight)) rep(1.0, n) else as.numeric(data[[spec$weight]])
  cohort <- list(
    participant_id = I(.margotrs_format_ids(data[[spec$id]], spec$id)),
    cluster_id = if (is.null(spec$cluster)) NULL else I(.margotrs_format_ids(data[[spec$cluster]], spec$cluster)),
    baseline_population_weight = I(weights),
    exposure_domain = if (t_a > 0L && identical(spec$exposure_type, "discrete")) I(as.integer(spec$exposure_domain)) else I(integer(0)),
    exposure = if (t_a > 0L && identical(spec$exposure_type, "discrete")) {
      lapply(spec$exposures, function(col) I(as.integer(data[[col]])))
    } else {
      list()
    },
    covariates = covariates,
    history_map = history_map,
    weight_dependencies = I(spec$weight_dependencies),
    events = lapply(spec$events, function(col) I(as.integer(data[[col]])))
  )
  if (t_a > 0L && identical(spec$exposure_type, "continuous")) {
    cohort$exposure_continuous <- lapply(spec$exposures, function(col) I(as.numeric(data[[col]])))
  }
  if (!is.null(spec$censoring)) {
    cohort$censoring_masks <- lapply(spec$censoring, function(col) {
      raw <- data[[col]]
      I(if (is.logical(raw)) raw else ifelse(is.na(raw), NA, raw == 1))
    })
  }
  if (!is.null(spec$competing)) {
    cohort$competing <- lapply(spec$competing, function(col) I(as.integer(data[[col]])))
  }

  payload <- list(
    schema_version = 1L,
    cohort = cohort,
    config = config
  )
  if (!is.null(natural_wire) && !is.null(shift_wire)) {
    payload$natural <- natural_wire
    payload$shift <- shift_wire
  } else if (!is.null(policy_wire)) {
    payload$policy <- policy_wire
  }
  .margotrs_write_json(payload, path)
}

.margotrs_assemble_survival_fit <- function(report, policy_name, reference_name, paths, metadata) {
  paired <- identical(report$estimation_mode, "survival_paired")
  has_comp <- isTRUE(report$has_competing)
  ef_label <- if (has_comp) "event_free" else "survival"
  rr_ef_label <- if (has_comp) "event_free_ratio" else "survival_ratio"

  rows <- list()
  for (hr in report$horizon_results) {
    h <- as.integer(hr$horizon)
    if (paired) {
      add_row <- function(est_name, est_obj, proj = NA_real_) {
        ci <- est_obj$confidence_interval
        data.frame(
          horizon = h,
          policy = policy_name,
          reference = reference_name,
          estimand = est_name,
          estimate = as.numeric(est_obj$point),
          projected = as.numeric(proj),
          se = if (is.null(est_obj$standard_error)) NA_real_ else as.numeric(est_obj$standard_error),
          ci_low = if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]]),
          ci_high = if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]]),
          out_of_range = isTRUE(hr$estimate_out_of_range),
          stringsAsFactors = FALSE
        )
      }
      rows[[length(rows) + 1L]] <- add_row("cumulative_incidence_shifted", hr$shifted_ci,
                                           .margotrs_or(hr$projected_shifted_ci, NA_real_))
      rows[[length(rows) + 1L]] <- add_row("cumulative_incidence_reference", hr$natural_ci,
                                           .margotrs_or(hr$projected_natural_ci, NA_real_))
      rows[[length(rows) + 1L]] <- add_row("cumulative_incidence_difference", hr$contrast_ci, NA_real_)
      # Event-free / survival arm and contrast rows (exact affine duality: same SE, reflected CI).
      make_ef <- function(est_name, pt, se_obj, proj = NA_real_) {
        se <- if (is.null(se_obj$standard_error)) NA_real_ else as.numeric(se_obj$standard_error)
        ci <- se_obj$confidence_interval
        data.frame(
          horizon = h,
          policy = policy_name,
          reference = reference_name,
          estimand = est_name,
          estimate = as.numeric(pt),
          projected = as.numeric(proj),
          se = se,
          ci_low = if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[2L]]),
          ci_high = if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[1L]]),
          out_of_range = isTRUE(hr$estimate_out_of_range),
          stringsAsFactors = FALSE
        )
      }
      rows[[length(rows) + 1L]] <- make_ef(paste0(ef_label, "_shifted"), hr$shifted_event_free,
                                           hr$shifted_ci, .margotrs_or(hr$projected_shifted_event_free, NA_real_))
      rows[[length(rows) + 1L]] <- make_ef(paste0(ef_label, "_reference"), hr$natural_event_free,
                                           hr$natural_ci, .margotrs_or(hr$projected_natural_event_free, NA_real_))
      c_ci <- hr$contrast_ci$confidence_interval
      rows[[length(rows) + 1L]] <- data.frame(
        horizon = h,
        policy = policy_name,
        reference = reference_name,
        estimand = paste0(ef_label, "_difference"),
        estimate = as.numeric(hr$contrast_event_free),
        projected = NA_real_,
        se = if (is.null(hr$contrast_ci$standard_error)) NA_real_ else as.numeric(hr$contrast_ci$standard_error),
        ci_low = if (is.null(c_ci)) NA_real_ else -as.numeric(c_ci[[2L]]),
        ci_high = if (is.null(c_ci)) NA_real_ else -as.numeric(c_ci[[1L]]),
        out_of_range = isTRUE(hr$estimate_out_of_range),
        stringsAsFactors = FALSE
      )
      add_rr <- function(est_name, rr_obj) {
        ci <- rr_obj$confidence_interval
        data.frame(
          horizon = h,
          policy = policy_name,
          reference = reference_name,
          estimand = est_name,
          estimate = if (is.null(rr_obj$ratio)) NA_real_ else as.numeric(rr_obj$ratio),
          projected = NA_real_,
          se = if (is.null(rr_obj$log_standard_error)) NA_real_ else as.numeric(rr_obj$log_standard_error),
          ci_low = if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]]),
          ci_high = if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]]),
          out_of_range = isTRUE(hr$estimate_out_of_range),
          stringsAsFactors = FALSE
        )
      }
      rows[[length(rows) + 1L]] <- add_rr("risk_ratio", hr$risk_ratio_ci)
      rows[[length(rows) + 1L]] <- add_rr(rr_ef_label, hr$event_free_ratio)
    } else {
      ci <- hr$policy_ci$confidence_interval
      rows[[length(rows) + 1L]] <- data.frame(
        horizon = h,
        policy = policy_name,
        reference = NA_character_,
        estimand = "cumulative_incidence",
        estimate = as.numeric(hr$policy_ci$point),
        projected = as.numeric(.margotrs_or(hr$projected_policy_ci, NA_real_)),
        se = if (is.null(hr$policy_ci$standard_error)) NA_real_ else as.numeric(hr$policy_ci$standard_error),
        ci_low = if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]]),
        ci_high = if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]]),
        out_of_range = isTRUE(hr$estimate_out_of_range),
        stringsAsFactors = FALSE
      )
      rows[[length(rows) + 1L]] <- data.frame(
        horizon = h,
        policy = policy_name,
        reference = NA_character_,
        estimand = ef_label,
        estimate = as.numeric(hr$policy_event_free),
        projected = as.numeric(.margotrs_or(hr$projected_policy_event_free, NA_real_)),
        se = if (is.null(hr$policy_ci$standard_error)) NA_real_ else as.numeric(hr$policy_ci$standard_error),
        ci_low = if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[2L]]),
        ci_high = if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[1L]]),
        out_of_range = isTRUE(hr$estimate_out_of_range),
        stringsAsFactors = FALSE
      )
    }
  }
  estimates_df <- do.call(rbind, rows)
  rownames(estimates_df) <- NULL

  # Assemble contiguous right-endpoint RMTL and RMST table when present.
  build_lin <- function(obj, prefix) {
    if (is.null(obj)) return(NULL)
    if (identical(obj$mode, "paired")) {
      mk <- function(nm, e) {
        ci <- e$confidence_interval
        data.frame(
          summary = nm,
          convention = as.character(obj$convention),
          policy = policy_name,
          reference = reference_name,
          estimate = as.numeric(e$point),
          se = if (is.null(e$standard_error)) NA_real_ else as.numeric(e$standard_error),
          ci_low = if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]]),
          ci_high = if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]]),
          stringsAsFactors = FALSE
        )
      }
      rbind(
        mk(paste0(prefix, "_shifted"), obj$shifted),
        mk(paste0(prefix, "_reference"), obj$natural),
        mk(paste0(prefix, "_difference"), obj$contrast)
      )
    } else {
      e <- obj$policy
      ci <- e$confidence_interval
      data.frame(
        summary = prefix,
        convention = as.character(obj$convention),
        policy = policy_name,
        reference = NA_character_,
        estimate = as.numeric(e$point),
        se = if (is.null(e$standard_error)) NA_real_ else as.numeric(e$standard_error),
        ci_low = if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]]),
        ci_high = if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]]),
        stringsAsFactors = FALSE
      )
    }
  }
  restricted_time_df <- do.call(rbind, Filter(Negate(is.null), list(
    build_lin(report$rmtl, "rmtl"),
    build_lin(report$rmst, "rmst")
  )))
  if (!is.null(restricted_time_df)) rownames(restricted_time_df) <- NULL

  # Support diagnostics data.frame.
  supp_rows <- list()
  for (arm_nm in names(report$support)) {
    for (entry in report$support[[arm_nm]]) {
      supp_rows[[length(supp_rows) + 1L]] <- data.frame(
        arm = arm_nm,
        occasion = as.integer(entry$occasion),
        at_risk_observed = as.integer(entry$at_risk_observed),
        at_risk_censored = as.integer(entry$at_risk_censored),
        unreached_censored = as.integer(entry$unreached_censored),
        absorbed_event = as.integer(entry$absorbed_event),
        absorbed_competing = as.integer(entry$absorbed_competing),
        policy_zero = as.integer(entry$policy_zero),
        positive = as.integer(entry$positive),
        above_cap = as.integer(entry$above_cap),
        threshold = if (is.null(entry$threshold)) NA_real_ else as.numeric(entry$threshold),
        effective_positive_quantile_level = if (is.null(entry$effective_positive_quantile_level)) NA_real_ else as.numeric(entry$effective_positive_quantile_level),
        max_raw_factor = as.numeric(entry$max_raw_factor),
        min_observation_prob = if (is.null(entry$min_observation_prob)) NA_real_ else as.numeric(entry$min_observation_prob),
        stringsAsFactors = FALSE
      )
    }
  }
  support_df <- if (length(supp_rows)) do.call(rbind, supp_rows) else data.frame()
  rownames(support_df) <- NULL

  structure(
    list(
      kind = "lmtp_survival",
      estimation_mode = report$estimation_mode,
      has_competing = has_comp,
      horizons = as.integer(unlist(report$horizons)),
      interval_widths = as.numeric(unlist(report$interval_widths)),
      estimates = estimates_df,
      restricted_time = restricted_time_df,
      support = support_df,
      diagnostics = list(
        regularisation_status = report$regularisation_status,
        regularisation_note = report$regularisation_note,
        interval_status = report$interval_status,
        trim_binding_warning = isTRUE(report$trim_binding_warning),
        monotone_projection_applied = report$monotone_projection_applied,
        degraded_exposure_laws = report$degraded_exposure_laws,
        degraded_nuisance_laws = report$degraded_nuisance_laws,
        support = support_df
      ),
      metadata = metadata,
      paths = paths,
      report = report
    ),
    class = c("margotrs_lmtp_survival_fit", "margotrs_fit")
  )
}

#' Estimate discrete-time survival and competing-risks LMTP curves
#'
#' Runs the Rust `margot-rs run-survival` engine to estimate paired or
#' single-arm discrete-time cumulative incidence, survival (or event-free)
#' curves, paired differences and ratios, optional bounded monotone PAVA
#' projections, and contiguous right-endpoint RMTL (plus RMST when no
#' competing event is declared).
#'
#' Stage-one exposure and censoring laws are fitted once per occasion and outer
#' fold and reused across all requested horizons.
#'
#' @param spec A `"margotrs_lmtp_survival_spec"` object.
#' @param policy Optional `"margotrs_lmtp_policy"` object. Required when
#'   `paired = TRUE` or when `exposure_waves >= 1` (defaults to natural course
#'   when `paired = FALSE`). Must be `NULL` when `exposure_waves = 0`.
#' @param reference Optional comparison `"margotrs_lmtp_policy"` when
#'   `paired = TRUE` (defaults to the natural course).
#' @param paired Logical; if `TRUE` (default when `exposure_waves >= 1`),
#'   estimate paired contrasts against `reference`. Automatically `FALSE` when
#'   `exposure_waves = 0`.
#' @param horizons Optional integer vector of 1-based horizons in `1..tau`
#'   (default `seq_len(spec$tau)`).
#' @param interval_widths Optional positive numeric vector of length `tau` for
#'   right-endpoint RMTL/RMST (default `rep(1, spec$tau)`).
#' @param monotone_projection Logical; compute bounded monotone PAVA projection
#'   alongside raw SDR horizon estimates (default `TRUE`).
#' @param learners A `"margotrs_lmtp_learners"` object.
#' @param folds,inner_folds Outer and inner cross-fitting fold counts.
#' @param trim Step-factor quantile cap in `(0, 1]` (default `0.999`; `1.0`
#'   disables trimming).
#' @param trim_scope Survival trimming scope: `"per_occasion_positive"`
#'   (default for survival), `"pooled_positive"`, or `"pooled_all"`.
#' @param nesting_depth_limit Optional nested cross-fitting depth limit.
#' @param inference `"interval_required"`, `"point_allowed"`, or `"point_only"`.
#' @param combiner `"simplex"` or `"normalised_nnls"`.
#' @param seed Positive integer seed.
#' @param threads Optional positive integer thread count.
#' @param out_dir External output directory for `manifest.json` and `report.json`.
#' @param report_detail `"eif"` (default), `"compact"`, or `"full"`.
#' @param fail_on_degraded_exposure_law,fail_on_degraded_nuisance_law Logical
#'   guards against mean-only nuisance degradation.
#' @param record_timings,retain_input_json,overwrite,allow_in_repo Execution
#'   and directory safety controls.
#' @param bin Optional path to the `margot-rs` executable.
#' @return A `"margotrs_lmtp_survival_fit"` object.
#' @export
margotrs_lmtp_survival <- function(
  spec,
  policy = NULL,
  reference = NULL,
  paired = NULL,
  horizons = NULL,
  interval_widths = NULL,
  monotone_projection = TRUE,
  learners = margotrs_lmtp_learners(),
  folds = 10L,
  inner_folds = 5L,
  trim = 0.999,
  trim_scope = "per_occasion_positive",
  nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  combiner = c("simplex", "normalised_nnls"),
  seed,
  threads = NULL,
  out_dir,
  report_detail = c("eif", "compact", "full"),
  fail_on_degraded_exposure_law = TRUE,
  fail_on_degraded_nuisance_law = TRUE,
  record_timings = FALSE,
  retain_input_json = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = NULL
) {
  if (!inherits(spec, "margotrs_lmtp_survival_spec")) {
    stop("spec must be created with margotrs_lmtp_survival_spec()", call. = FALSE)
  }
  if (!inherits(learners, "margotrs_lmtp_learners")) {
    stop("learners must be created with margotrs_lmtp_learners()", call. = FALSE)
  }
  inference <- match.arg(inference)
  combiner <- match.arg(combiner)
  report_detail <- match.arg(report_detail)
  .margotrs_flag(monotone_projection, "monotone_projection")
  .margotrs_flag(fail_on_degraded_exposure_law, "fail_on_degraded_exposure_law")
  .margotrs_flag(fail_on_degraded_nuisance_law, "fail_on_degraded_nuisance_law")
  .margotrs_flag(record_timings, "record_timings")
  .margotrs_flag(retain_input_json, "retain_input_json")
  .margotrs_flag(overwrite, "overwrite")
  .margotrs_flag(allow_in_repo, "allow_in_repo")
  .margotrs_count(folds, "folds", 2L)
  .margotrs_count(inner_folds, "inner_folds", 2L)
  .margotrs_count(seed, "seed", 1L)
  if (!is.null(threads)) .margotrs_count(threads, "threads", 1L)
  if (!is.numeric(trim) || length(trim) != 1L || !is.finite(trim) || trim <= 0 || trim > 1) {
    stop("trim must be in (0, 1]", call. = FALSE)
  }
  trim_scope <- .margotrs_normalise_trim_scope(trim, trim_scope)

  if (is.null(paired)) {
    paired <- spec$exposure_waves > 0L && !is.null(policy)
  } else {
    .margotrs_flag(paired, "paired")
  }
  if (paired && spec$exposure_waves == 0L) {
    stop("paired survival contrasts require exposure_waves >= 1", call. = FALSE)
  }

  natural_wire <- NULL
  shift_wire <- NULL
  policy_wire <- NULL
  policy_name <- "natural"
  reference_name <- NA_character_
  if (paired) {
    if (is.null(policy)) stop("policy is required when paired = TRUE", call. = FALSE)
    ref_pol <- if (is.null(reference)) margotrs_lmtp_policy_natural() else reference
    natural_wire <- .margotrs_compile_survival_policy(ref_pol, spec)
    shift_wire <- .margotrs_compile_survival_policy(policy, spec)
    policy_name <- "policy"
    reference_name <- if (is.null(reference)) "natural" else "reference"
  } else if (spec$exposure_waves > 0L) {
    pol <- if (is.null(policy)) margotrs_lmtp_policy_natural() else policy
    policy_wire <- .margotrs_compile_survival_policy(pol, spec)
    policy_name <- if (is.null(policy)) "natural" else "policy"
  }

  if (!is.null(horizons)) {
    horizons <- as.integer(horizons)
    if (!length(horizons) || anyNA(horizons) || any(horizons < 1L | horizons > spec$tau)) {
      stop("horizons must contain integers in 1..tau", call. = FALSE)
    }
  }
  if (!is.null(interval_widths)) {
    interval_widths <- as.numeric(interval_widths)
    if (length(interval_widths) != spec$tau || any(!is.finite(interval_widths) | interval_widths <= 0)) {
      stop("interval_widths must be strictly positive finite numbers of length tau", call. = FALSE)
    }
  }

  out_dir <- .margotrs_assert_external_dir(out_dir, allow_in_repo = allow_in_repo)
  if (dir.exists(out_dir)) {
    if (!overwrite && length(list.files(out_dir, all.files = TRUE, no.. = TRUE)) > 0L) {
      stop("out_dir already exists and is non-empty; pass overwrite = TRUE to replace", call. = FALSE)
    }
  } else {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }

  bin_path <- .margotrs_locate_bin(bin = bin)
  in_path <- if (retain_input_json) file.path(out_dir, "input.json") else tempfile("margotrs-surv-in-", fileext = ".json")
  if (!retain_input_json) on.exit(unlink(in_path), add = TRUE)
  rep_path <- file.path(out_dir, "report.json")
  stdout_path <- tempfile("margotrs-surv-out-")
  on.exit(unlink(stdout_path), add = TRUE)

  exp_lib <- if (identical(spec$exposure_type, "continuous")) {
    .margotrs_or(learners$density_ratio, learners$observation)
  } else {
    learners$exposure
  }
  s1_lib <- .margotrs_or(learners$stage_one, learners$continuous_outcome)
  config <- list(
    monotone_projection = monotone_projection,
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    root_seed = as.integer(seed),
    max_threads = as.integer(.margotrs_or(threads, 1L)),
    report_detail = report_detail,
    request_risk_ratio = TRUE,
    skip_identity_exposure_laws = TRUE,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law,
    exposure = exp_lib,
    observation = learners$observation,
    terminal = learners$binary_outcome,
    stage_one = s1_lib,
    outcome_kind = "binary",
    combiner = combiner,
    trim = as.numeric(trim),
    inference = inference,
    record_timings = record_timings
  )
  if (!is.null(spec$weight_mechanism)) {
    config$weight_mechanism <- spec$weight_mechanism
  } else if (is.null(spec$weight)) {
    config$weight_mechanism <- "known_baseline_rule"
  }
  if (!identical(trim_scope, "pooled_all")) {
    config$trim_scope <- trim_scope
  }
  if (!is.null(horizons)) {
    config$horizons <- I(as.integer(horizons))
  }
  if (!is.null(interval_widths)) {
    config$interval_widths <- I(as.numeric(interval_widths))
  }
  if (!is.null(nesting_depth_limit)) {
    config$nesting_depth_limit <- as.integer(nesting_depth_limit)
  }

  .margotrs_write_survival_input(in_path, spec, natural_wire, shift_wire, policy_wire, config)
  args <- c("run-survival", in_path, "--out", rep_path, "--report-detail", report_detail)
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  if (overwrite) args <- c(args, "--overwrite")
  .margotrs_call(bin_path, args, stdout_path)

  report <- .margotrs_read_json(rep_path)
  metadata <- list(
    policy = policy_name,
    reference = reference_name,
    tau = spec$tau,
    exposure_waves = spec$exposure_waves,
    has_competing = !is.null(spec$competing),
    trim = trim,
    trim_scope = trim_scope,
    folds = as.integer(folds),
    seed = as.integer(seed),
    pkg_version = .margotrs_pkg_version()
  )
  manifest <- list(
    kind = "lmtp_survival",
    report = "report.json",
    metadata = metadata
  )
  man_path <- file.path(out_dir, "manifest.json")
  .margotrs_write_json(manifest, man_path)

  paths <- list(
    out_dir = out_dir,
    manifest = man_path,
    report = rep_path,
    input = if (retain_input_json) in_path else NULL
  )
  .margotrs_assemble_survival_fit(report, policy_name, reference_name, paths, metadata)
}

#' @rdname margotrs_effects
#' @export
margotrs_effects.margotrs_lmtp_survival_fit <- function(x, estimand = NULL, horizon = NULL, ...) {
  df <- x$estimates
  if (!is.null(estimand)) df <- df[df$estimand %in% estimand, , drop = FALSE]
  if (!is.null(horizon)) df <- df[df$horizon %in% as.integer(horizon), , drop = FALSE]
  rownames(df) <- NULL
  df
}

#' @rdname margotrs_diagnostics
#' @export
margotrs_diagnostics.margotrs_lmtp_survival_fit <- function(x, ...) {
  x$diagnostics
}

#' @rdname margotrs_eif
#' @export
margotrs_eif.margotrs_lmtp_survival_fit <- function(x, horizon = NULL, arm = c("shifted", "natural", "policy"), ...) {
  arm <- match.arg(arm)
  hrs <- x$report$horizon_results
  target_h <- if (is.null(horizon)) max(x$horizons) else as.integer(horizon[[1L]])
  match_idx <- which(vapply(hrs, function(hr) as.integer(hr$horizon) == target_h, logical(1)))
  if (!length(match_idx)) stop("horizon ", target_h, " not present in survival fit", call. = FALSE)
  hr <- hrs[[match_idx[[1L]]]]
  est_obj <- if (identical(hr$mode, "paired")) {
    if (identical(arm, "natural")) hr$natural_ci else hr$shifted_ci
  } else {
    hr$policy_ci
  }
  ud <- est_obj$unit_d
  if (is.null(ud) || !length(ud)) {
    .margotrs_eif_unavailable_error("unit_d is unavailable in this survival report (use report_detail = 'eif' or 'full')")
  }
  vals <- as.numeric(unlist(ud, use.names = FALSE))
  names(vals) <- names(ud)
  vals
}

#' @export
print.margotrs_lmtp_survival_fit <- function(x, ...) {
  cat("margotrs survival LMTP fit (", x$estimation_mode, ")\n", sep = "")
  cat("  horizons:       ", paste(x$horizons, collapse = ", "), "\n", sep = "")
  cat("  competing risk: ", if (x$has_competing) "yes (cause-specific CIF)" else "no", "\n", sep = "")
  cat("  intervals:      ", as.character(.margotrs_or(x$diagnostics$interval_status, "unknown")), "\n", sep = "")
  if (!is.null(x$restricted_time)) {
    cat("  restricted time:\n")
    print(x$restricted_time, row.names = FALSE)
  }
  invisible(x)
}
