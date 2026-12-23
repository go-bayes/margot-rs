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
#' @examples
#' df <- data.frame(
#'   id = paste0("s", 1:8),
#'   w = seq(-1, 1, length.out = 8),
#'   a1 = rep(0:1, 4),
#'   a2 = c(1L, 0L, 1L, 0L, NA_integer_, 1L, 0L, 1L),
#'   y1 = c(0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L),
#'   y2 = c(0L, 1L, 0L, 0L, 1L, 0L, 1L, 0L),
#'   r2 = rep(1L, 8),
#'   r3 = c(1L, 1L, 1L, 1L, NA_integer_, 1L, 1L, 1L)
#' )
#' spec <- margotrs_lmtp_survival_spec(
#'   data = df, id = "id", events = c("y1", "y2"),
#'   exposures = c("a1", "a2"), exposure_domain = 0:1,
#'   baseline = "w", censoring = c("r2", "r3")
#' )
#' print(spec)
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

  # Validate covariates, events, competing events, censoring, and exposures strictly (reject factors).
  at_risk <- vector("list", tau)
  cur_risk <- rep(TRUE, n)
  for (t in seq_len(tau)) {
    at_risk[[t]] <- cur_risk
    for (cname in covariates_by_occasion[[t]]) {
      ccol <- .margotrs_check_numeric_col(data[[cname]], cname)
      if (anyNA(ccol[cur_risk])) {
        stop("missing at-risk covariate value in ", cname, call. = FALSE)
      }
    }
    r_next <- if (is.null(censoring)) {
      rep(TRUE, n)
    } else {
      raw_r <- data[[censoring[[t]]]]
      if (anyNA(raw_r[cur_risk])) {
        stop("missing censoring mask on at-risk rows in ", censoring[[t]], call. = FALSE)
      }
      if (is.logical(raw_r)) {
        raw_r
      } else if (is.numeric(raw_r) && !is.factor(raw_r) && all(raw_r[!is.na(raw_r)] %in% c(0, 1))) {
        raw_r == 1
      } else {
        stop("censoring column must be logical or numeric 0/1: ", censoring[[t]], call. = FALSE)
      }
    }
    comp_t <- cur_risk & !is.na(r_next) & r_next
    y_col <- .margotrs_check_numeric_col(data[[events[[t]]]], events[[t]])
    if (anyNA(y_col[comp_t]) || !all(y_col[comp_t] %in% c(0, 1))) {
      stop("event column must be non-missing numeric 0/1 on observed intervals: ",
           events[[t]], call. = FALSE)
    }
    if (!is.null(competing)) {
      d_col <- .margotrs_check_numeric_col(data[[competing[[t]]]], competing[[t]])
      if (anyNA(d_col[comp_t]) || !all(d_col[comp_t] %in% c(0, 1))) {
        stop("competing column must be non-missing numeric 0/1 on observed intervals: ",
             competing[[t]], call. = FALSE)
      }
      if (any(y_col[comp_t] == 1 & d_col[comp_t] == 1)) {
        stop("simultaneous event and competing event at interval ", t, call. = FALSE)
      }
      cur_risk <- comp_t & (y_col == 0) & (d_col == 0)
    } else {
      cur_risk <- comp_t & (y_col == 0)
    }
  }

  # Validate exposures on at-risk rows regardless of whether exposure_domain was supplied.
  if (exposure_waves > 0L) {
    vals <- integer(0)
    for (t in seq_len(exposure_waves)) {
      acol <- .margotrs_check_numeric_col(data[[exposures[[t]]]], exposures[[t]])
      ar <- acol[at_risk[[t]]]
      if (anyNA(ar)) stop("missing at-risk exposure in ", exposures[[t]], call. = FALSE)
      if (identical(exposure_type, "discrete") && length(ar) > 0L) {
        if (!.margotrs_integer_levels(ar)) {
          stop("discrete at-risk exposures must be finite integers in ", exposures[[t]], call. = FALSE)
        }
        ar_int <- as.integer(ar)
        if (!is.null(exposure_domain) && !all(ar_int %in% exposure_domain)) {
          stop("at-risk exposure outside declared exposure_domain in ", exposures[[t]], call. = FALSE)
        }
        vals <- c(vals, ar_int)
      }
    }
    if (identical(exposure_type, "discrete") && is.null(exposure_domain)) {
      exposure_domain <- sort(unique(vals))
      if (length(exposure_domain) < 2L) {
        stop("discrete exposure_domain must contain at least two distinct levels", call. = FALSE)
      }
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
      participant_ids = participant_ids,
      cluster_ids = cluster_ids,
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
  .margotrs_compile_continuous_policy(policy, spec, reached_list = spec$at_risk[seq_len(t_a)])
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

  payload <- list(schema_version = 1L, cohort = cohort, config = config)
  if (!is.null(natural_wire) && !is.null(shift_wire)) {
    payload$natural <- natural_wire
    payload$shift <- shift_wire
  } else if (!is.null(policy_wire)) {
    payload$policy <- policy_wire
  }
  .margotrs_write_json(payload, path)
}

.margotrs_surv_row <- function(h, pol, ref, estimand, est, proj = NA_real_, std_error = NA_real_,
                               se_scale = "identity", conf_level = 0.95,
                               ci_low = NA_real_, ci_high = NA_real_,
                               interval_status = "nominal",
                               unavailable_reasons = NA_character_, oor = FALSE) {
  data.frame(
    horizon = as.integer(h),
    policy = pol,
    reference = ref,
    estimand = estimand,
    estimate = as.numeric(est),
    projected = as.numeric(proj),
    std_error = as.numeric(std_error),
    se_scale = as.character(se_scale),
    conf_level = as.numeric(conf_level),
    ci_low = as.numeric(ci_low),
    ci_high = as.numeric(ci_high),
    interval_status = as.character(interval_status),
    unavailable_reasons = as.character(unavailable_reasons),
    out_of_range = isTRUE(oor),
    stringsAsFactors = FALSE
  )
}

.margotrs_assemble_survival_fit <- function(report, policy_name, reference_name, paths, metadata) {
  paired <- identical(report$estimation_mode, "survival_paired")
  has_comp <- isTRUE(report$has_competing)
  ef_label <- if (has_comp) "event_free" else "survival"
  rr_ef_label <- if (has_comp) "event_free_ratio" else "survival_ratio"
  num_or_na <- function(x) if (is.null(x)) NA_real_ else as.numeric(x)
  fmt_reasons <- function(reasons) {
    vals <- unique(as.character(unlist(reasons)))
    vals <- vals[nzchar(vals)]
    if (length(vals)) paste(vals, collapse = "; ") else NA_character_
  }
  base_int_status <- as.character(.margotrs_or(
    report$interval_status,
    if (isTRUE(report$trim_binding_warning)) "approximate_binding_trim" else "nominal"
  ))
  row_int_status <- function(ci_lo, ci_hi, unavail_reasons = NULL) {
    if (length(unavail_reasons) > 0L || !is.finite(ci_lo) || !is.finite(ci_hi)) {
      "unavailable"
    } else {
      base_int_status
    }
  }

  rows <- list()
  push <- function(df) rows[[length(rows) + 1L]] <<- df
  for (hr in report$horizon_results) {
    h <- as.integer(hr$horizon)
    oor <- isTRUE(hr$estimate_out_of_range)
    hr_unavail <- hr$interval_unavailable_reasons
    if (paired) {
      for (item in list(
        list("cumulative_incidence_shifted", hr$shifted_ci, hr$projected_shifted_ci),
        list("cumulative_incidence_reference", hr$natural_ci, hr$projected_natural_ci),
        list("cumulative_incidence_difference", hr$contrast_ci, NULL)
      )) {
        e <- item[[2L]]; ci <- e$confidence_interval
        lo <- if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]])
        hi <- if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]])
        push(.margotrs_surv_row(
          h, policy_name, reference_name, item[[1L]], e$point, num_or_na(item[[3L]]),
          std_error = num_or_na(e$standard_error), se_scale = "identity",
          ci_low = lo, ci_high = hi,
          interval_status = row_int_status(lo, hi, hr_unavail),
          unavailable_reasons = fmt_reasons(hr_unavail), oor = oor
        ))
      }
      for (item in list(
        list(paste0(ef_label, "_shifted"), hr$shifted_event_free, hr$shifted_ci, hr$projected_shifted_event_free, FALSE),
        list(paste0(ef_label, "_reference"), hr$natural_event_free, hr$natural_ci, hr$projected_natural_event_free, FALSE),
        list(paste0(ef_label, "_difference"), hr$contrast_event_free, hr$contrast_ci, NULL, TRUE)
      )) {
        e <- item[[3L]]; ci <- e$confidence_interval; is_diff <- item[[5L]]
        lo <- if (is.null(ci)) NA_real_ else if (is_diff) -as.numeric(ci[[2L]]) else 1.0 - as.numeric(ci[[2L]])
        hi <- if (is.null(ci)) NA_real_ else if (is_diff) -as.numeric(ci[[1L]]) else 1.0 - as.numeric(ci[[1L]])
        push(.margotrs_surv_row(
          h, policy_name, reference_name, item[[1L]], item[[2L]], num_or_na(item[[4L]]),
          std_error = num_or_na(e$standard_error), se_scale = "identity",
          ci_low = lo, ci_high = hi,
          interval_status = row_int_status(lo, hi, hr_unavail),
          unavailable_reasons = fmt_reasons(hr_unavail), oor = oor
        ))
      }
      for (item in list(
        list("risk_ratio", hr$risk_ratio_ci),
        list(rr_ef_label, hr$event_free_ratio)
      )) {
        rr <- item[[2L]]; ci <- rr$confidence_interval
        lo <- if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]])
        hi <- if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]])
        rr_reasons <- c(hr_unavail, rr$interval_unavailable_reasons)
        push(.margotrs_surv_row(
          h, policy_name, reference_name, item[[1L]], num_or_na(rr$ratio),
          std_error = num_or_na(rr$log_standard_error), se_scale = "log",
          ci_low = lo, ci_high = hi,
          interval_status = row_int_status(lo, hi, rr_reasons),
          unavailable_reasons = fmt_reasons(rr_reasons), oor = oor
        ))
      }
    } else {
      e <- hr$policy_ci; ci <- e$confidence_interval
      lo <- if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]])
      hi <- if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]])
      push(.margotrs_surv_row(
        h, policy_name, NA_character_, "cumulative_incidence", e$point, num_or_na(hr$projected_policy_ci),
        std_error = num_or_na(e$standard_error), se_scale = "identity",
        ci_low = lo, ci_high = hi,
        interval_status = row_int_status(lo, hi, hr_unavail),
        unavailable_reasons = fmt_reasons(hr_unavail), oor = oor
      ))
      lo_ef <- if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[2L]])
      hi_ef <- if (is.null(ci)) NA_real_ else 1.0 - as.numeric(ci[[1L]])
      push(.margotrs_surv_row(
        h, policy_name, NA_character_, ef_label, hr$policy_event_free, num_or_na(hr$projected_policy_event_free),
        std_error = num_or_na(e$standard_error), se_scale = "identity",
        ci_low = lo_ef, ci_high = hi_ef,
        interval_status = row_int_status(lo_ef, hi_ef, hr_unavail),
        unavailable_reasons = fmt_reasons(hr_unavail), oor = oor
      ))
    }
  }
  estimates_df <- do.call(rbind, rows)
  rownames(estimates_df) <- NULL

  build_lin <- function(obj, prefix) {
    if (is.null(obj)) return(NULL)
    lin_unavail <- obj$interval_unavailable_reasons
    mk <- function(nm, e, ref_val) {
      ci <- e$confidence_interval
      lo <- if (is.null(ci)) NA_real_ else as.numeric(ci[[1L]])
      hi <- if (is.null(ci)) NA_real_ else as.numeric(ci[[2L]])
      data.frame(
        summary = nm,
        convention = as.character(obj$convention),
        policy = policy_name,
        reference = ref_val,
        estimate = as.numeric(e$point),
        std_error = num_or_na(e$standard_error),
        se_scale = "identity",
        conf_level = 0.95,
        ci_low = lo,
        ci_high = hi,
        interval_status = row_int_status(lo, hi, lin_unavail),
        unavailable_reasons = fmt_reasons(lin_unavail),
        stringsAsFactors = FALSE
      )
    }
    if (identical(obj$mode, "paired")) {
      rbind(
        mk(paste0(prefix, "_shifted"), obj$shifted, reference_name),
        mk(paste0(prefix, "_reference"), obj$natural, reference_name),
        mk(paste0(prefix, "_difference"), obj$contrast, reference_name)
      )
    } else {
      mk(prefix, obj$policy, NA_character_)
    }
  }
  restricted_time_df <- do.call(rbind, Filter(Negate(is.null), list(
    build_lin(report$rmtl, "rmtl"),
    build_lin(report$rmst, "rmst")
  )))
  if (!is.null(restricted_time_df)) rownames(restricted_time_df) <- NULL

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
        threshold = num_or_na(entry$threshold),
        effective_positive_quantile_level = num_or_na(entry$effective_positive_quantile_level),
        max_raw_factor = as.numeric(entry$max_raw_factor),
        min_observation_prob = num_or_na(entry$min_observation_prob),
        stringsAsFactors = FALSE
      )
    }
  }
  support_df <- if (length(supp_rows)) do.call(rbind, supp_rows) else data.frame()
  rownames(support_df) <- NULL

  unavail_reasons <- unique(as.character(unlist(lapply(
    report$horizon_results,
    function(hr) hr$interval_unavailable_reasons
  ))))
  report_size <- if (!is.null(paths$report) && file.exists(paths$report)) {
    as.numeric(file.info(paths$report)$size)
  } else {
    NA_real_
  }
  report_md5 <- if (!is.null(paths$report) && file.exists(paths$report)) {
    unname(tools::md5sum(paths$report))
  } else {
    NULL
  }

  # Keep the fit object lean in memory: do not retain raw per-unit report JSON.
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
        interval_unavailable_reasons = unavail_reasons,
        trim_binding_warning = isTRUE(report$trim_binding_warning),
        effective_nesting_depth = as.integer(.margotrs_or(report$effective_nesting_depth, NA_integer_)),
        monotone_projection_applied = report$monotone_projection_applied,
        policy_descriptions = report$policy_descriptions,
        degraded_exposure_laws = report$degraded_exposure_laws,
        degraded_nuisance_laws = report$degraded_nuisance_laws,
        support = support_df,
        timings = report$timings,
        fingerprint = list(
          report_size = report_size,
          report_md5 = report_md5,
          cohort_digest = as.character(.margotrs_or(report$cohort_digest, "")),
          fold_digest = as.character(.margotrs_or(report$fold_digest, "")),
          run_id = if (is.null(metadata$run_id)) NULL else as.character(metadata$run_id)
        )
      ),
      metadata = metadata,
      paths = paths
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
#' Stage-one exposure and censoring laws are fitted once per occasion and
#' partition (both outer and nested inner folds) and reused across all
#' requested horizons.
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
#' @param seed Explicit non-negative integer seed.
#' @param threads Optional positive integer thread count.
#' @param out_dir External output directory for `manifest.json` and `report.json`.
#' @param report_detail `"eif"` (default), `"scores"`, `"compact"`, or `"full"`.
#'   Use `"scores"` (or `"full"`) to retain compact participant-level augmented
#'   scores and `outer_membership` for [margotrs_scores()] and baseline policy
#'   heterogeneity analyses.
#' @param fail_on_degraded_exposure_law,fail_on_degraded_nuisance_law Logical
#'   guards against mean-only nuisance degradation.
#' @param record_timings,retain_input_json,overwrite,allow_in_repo Execution
#'   and directory safety controls.
#' @param bin Optional path to the `margot-rs` executable.
#' @return A `"margotrs_lmtp_survival_fit"` object.
#' @examples
#' \donttest{
#' if (isTRUE(tryCatch(margotrs_version()$compatible, error = function(e) FALSE))) {
#'   y1 <- rep(c(0L, 0L, 0L, 1L), 15)
#'   df <- data.frame(
#'     id = paste0("s", 1:60), w = seq(-1, 1, length.out = 60),
#'     a1 = rep(0:1, 30),
#'     y1 = y1,
#'     y2 = pmax(y1, rep(c(0L, 1L, 0L, 1L, 1L, 0L), 10))
#'   )
#'   spec <- margotrs_lmtp_survival_spec(
#'     df, id = "id", events = c("y1", "y2"),
#'     exposures = "a1", exposure_domain = 0:1, baseline = "w"
#'   )
#'   out <- tempfile("margotrs-surv-")
#'   fit <- margotrs_lmtp_survival(
#'     spec, policy = margotrs_lmtp_policy_static(1L),
#'     learners = margotrs_lmtp_learners(
#'       "linear", exposure_preset = "exposure_linear",
#'       observation = list(list(algorithm = "mean"))
#'     ),
#'     folds = 2L, inner_folds = 2L, seed = 42L, out_dir = out
#'   )
#'   margotrs_effects(fit)
#'   unlink(out, recursive = TRUE)
#' }
#' }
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
  report_detail = c("eif", "scores", "compact", "full"),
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
  .margotrs_count(folds, "folds", 2L, 65535L)
  .margotrs_count(inner_folds, "inner_folds", 2L, 65535L)
  if (missing(seed) || is.null(seed)) stop("supply seed explicitly", call. = FALSE)
  .margotrs_count(seed, "seed", 0, 2^53 - 1)
  if (!is.null(threads)) .margotrs_count(threads, "threads", 1L)
  if (!is.numeric(trim) || length(trim) != 1L || !is.finite(trim) || trim <= 0 || trim > 1) {
    stop("trim must be in (0, 1]", call. = FALSE)
  }
  if (is.null(trim_scope)) trim_scope <- "per_occasion_positive"
  trim_scope <- .margotrs_normalise_trim_scope(trim, trim_scope)

  if (spec$exposure_waves == 0L && (!is.null(policy) || !is.null(reference))) {
    stop("censoring-only survival (exposures = NULL) does not accept policy or reference", call. = FALSE)
  }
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
  policy_def <- NA_character_
  reference_def <- NA_character_
  policy_name <- "natural"
  reference_name <- NA_character_
  exp_type <- .margotrs_or(spec$exposure_type, "discrete")
  if (paired) {
    if (is.null(policy)) stop("policy is required when paired = TRUE", call. = FALSE)
    ref_pol <- if (is.null(reference)) margotrs_lmtp_policy_natural() else reference
    natural_wire <- .margotrs_compile_survival_policy(ref_pol, spec)
    shift_wire <- .margotrs_compile_survival_policy(policy, spec)
    policy_def <- .margotrs_policy_def_json(policy, shift_wire, spec$exposure_waves, exp_type, spec$exposure_domain)
    reference_def <- .margotrs_policy_def_json(ref_pol, natural_wire, spec$exposure_waves, exp_type, spec$exposure_domain)
    policy_name <- "policy"
    reference_name <- if (is.null(reference)) "natural" else "reference"
  } else if (spec$exposure_waves > 0L) {
    pol <- if (is.null(policy)) margotrs_lmtp_policy_natural() else policy
    policy_wire <- .margotrs_compile_survival_policy(pol, spec)
    policy_def <- .margotrs_policy_def_json(pol, policy_wire, spec$exposure_waves, exp_type, spec$exposure_domain)
    policy_name <- if (is.null(policy)) "natural" else "policy"
  } else {
    policy_def <- .margotrs_policy_def_json(NULL, NULL, 0L, exp_type, NULL)
  }

  if (!is.null(horizons)) {
    if (!.margotrs_integer_levels(horizons)) {
      stop("horizons must contain finite integer values in 1..tau", call. = FALSE)
    }
    horizons <- as.integer(horizons)
    if (anyDuplicated(horizons) || any(horizons < 1L | horizons > spec$tau)) {
      stop("horizons must contain unique integers in 1..tau", call. = FALSE)
    }
  }
  if (!is.null(nesting_depth_limit)) {
    nesting_depth_limit <- .margotrs_count(nesting_depth_limit, "nesting_depth_limit", 0L)
  }
  if (!is.null(interval_widths)) {
    interval_widths <- as.numeric(interval_widths)
    if (length(interval_widths) != spec$tau || any(!is.finite(interval_widths) | interval_widths <= 0)) {
      stop("interval_widths must be strictly positive finite numbers of length tau", call. = FALSE)
    }
  }

  out_dir <- .margotrs_assert_external_dir(out_dir, allow_in_repo = allow_in_repo)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  lock_dir <- file.path(out_dir, ".margot-client.lock")
  if (!dir.create(lock_dir, showWarnings = FALSE)) {
    stop("out_dir is locked by another margot-rs run: ", out_dir, call. = FALSE)
  }
  on.exit(unlink(lock_dir, recursive = TRUE, expand = FALSE), add = TRUE)
  existing_entries <- setdiff(list.files(out_dir, all.files = TRUE, no.. = TRUE), ".margot-client.lock")
  if (!overwrite && length(existing_entries) > 0L) {
    stop("out_dir already exists and is non-empty; pass overwrite = TRUE to replace", call. = FALSE)
  }

  bin_path <- .margotrs_locate_bin(bin = bin)
  # Stage both input.json and report.json before publishing so any engine or R-side failure
  # leaves a prior saved run's input.json, report.json, and manifest.json untouched.
  tmp_in <- tempfile("margotrs-surv-in-", fileext = ".json")
  on.exit(unlink(tmp_in, expand = FALSE), add = TRUE)
  rep_path <- file.path(out_dir, "report.json")
  staged_rep <- file.path(out_dir, paste0(".report.json.tmp.", Sys.getpid()))
  on.exit(unlink(staged_rep, expand = FALSE), add = TRUE)
  stdout_path <- tempfile("margotrs-surv-out-")
  on.exit(unlink(stdout_path, expand = FALSE), add = TRUE)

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
    root_seed = seed,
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
  if (trim < 1) config$trim_scope <- trim_scope
  if (!is.null(spec$weight_mechanism)) {
    config$weight_mechanism <- spec$weight_mechanism
  } else if (is.null(spec$weight)) {
    config$weight_mechanism <- "known_baseline_rule"
  }
  if (!is.null(horizons)) config$horizons <- I(as.integer(horizons))
  if (!is.null(interval_widths)) config$interval_widths <- I(as.numeric(interval_widths))
  if (!is.null(nesting_depth_limit)) config$nesting_depth_limit <- nesting_depth_limit

  .margotrs_write_survival_input(tmp_in, spec, natural_wire, shift_wire, policy_wire, config)
  args <- c("run-survival", tmp_in, "--out", staged_rep, "--report-detail", report_detail, "--overwrite")
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  .margotrs_call(bin_path, args, stdout_path)

  # Read compact summary via Rust inspect and stage retained input.json before touching live files.
  report <- .margotrs_inspect_json(staged_rep, bin = bin_path)
  report_md5 <- unname(tools::md5sum(staged_rep))
  saved_in <- file.path(out_dir, "input.json")
  staged_in <- NULL
  input_md5 <- NULL
  if (retain_input_json) {
    staged_in <- file.path(out_dir, paste0(".input.json.tmp.", Sys.getpid()))
    on.exit(unlink(staged_in, expand = FALSE), add = TRUE)
    if (.Platform$OS.type == "unix") {
      old_umask <- Sys.umask("0077")
      created <- tryCatch(file.create(staged_in), finally = Sys.umask(old_umask))
      if (!isTRUE(created) || !isTRUE(Sys.chmod(staged_in, mode = "0600"))) {
        stop("failed to create owner-only retained input.json: ", saved_in, call. = FALSE)
      }
      raw_in <- readBin(tmp_in, what = "raw", n = file.info(tmp_in)$size)
      writeBin(raw_in, staged_in)
      if (!isTRUE(Sys.chmod(staged_in, mode = "0600"))) {
        stop("failed to secure permissions on retained input.json: ", saved_in, call. = FALSE)
      }
    } else if (!isTRUE(file.copy(tmp_in, staged_in, overwrite = TRUE))) {
      stop("failed to stage retained input.json: ", saved_in, call. = FALSE)
    }
    input_md5 <- unname(tools::md5sum(staged_in))
  }

  run_id <- .margotrs_new_run_id()
  ver_info <- .margotrs_query_version(bin_path)
  metadata <- list(
    contract_version = "1.0.0",
    run_id = run_id,
    report_md5 = report_md5,
    input_md5 = input_md5,
    cohort_digest = as.character(.margotrs_or(report$cohort_digest, "")),
    fold_digest = as.character(.margotrs_or(report$fold_digest, "")),
    cohort_design_digest = .margotrs_cohort_design_digest(
      spec$participant_ids,
      if (!is.null(spec$weight)) spec$data[[spec$weight]] else NULL,
      spec$cluster_ids
    ),
    reference_is_natural = report$reference_is_natural,
    policy_descriptions = report$policy_descriptions,
    policy_definition = policy_def,
    reference_definition = reference_def,
    policy = policy_name,
    reference = reference_name,
    tau = spec$tau,
    exposure_waves = spec$exposure_waves,
    has_competing = !is.null(spec$competing),
    trim = trim,
    trim_scope = trim_scope,
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    folds = as.integer(folds),
    learner_presets = learners$presets,
    seed = seed,
    engine_version = ver_info$engine_version,
    package_version = .margotrs_pkg_version()
  )
  manifest <- list(
    contract_version = "1.0.0",
    kind = "lmtp_survival",
    run_id = run_id,
    report = "report.json",
    metadata = metadata
  )
  man_path <- file.path(out_dir, "manifest.json")
  staged_man <- file.path(out_dir, paste0(".manifest.json.tmp.", Sys.getpid()))
  on.exit(unlink(staged_man, expand = FALSE), add = TRUE)
  .margotrs_write_json(manifest, staged_man)

  # Commit staged files: enforce no-overwrite atomically via link(2) when overwrite = FALSE,
  # and publish input.json before report.json and manifest.json so manifest.json is the commit point.
  if (!overwrite) {
    if (file.exists(rep_path) || file.exists(man_path) || (!is.null(staged_in) && file.exists(saved_in))) {
      stop("refusing to overwrite existing survival output in ", out_dir, call. = FALSE)
    }
    if (.Platform$OS.type == "unix") {
      if (!is.null(staged_in)) {
        if (!isTRUE(suppressWarnings(file.link(staged_in, saved_in)))) {
          stop("refusing to overwrite existing input.json: ", saved_in, call. = FALSE)
        }
        unlink(staged_in, expand = FALSE)
      }
      if (!isTRUE(suppressWarnings(file.link(staged_rep, rep_path)))) {
        stop("refusing to overwrite existing report.json: ", rep_path, call. = FALSE)
      }
      unlink(staged_rep, expand = FALSE)
      if (!isTRUE(suppressWarnings(file.link(staged_man, man_path)))) {
        stop("refusing to overwrite existing manifest.json: ", man_path, call. = FALSE)
      }
      unlink(staged_man, expand = FALSE)
    } else {
      if (!is.null(staged_in) && !isTRUE(file.rename(staged_in, saved_in))) {
        stop("failed to publish retained input.json: ", saved_in, call. = FALSE)
      }
      if (!isTRUE(file.rename(staged_rep, rep_path))) {
        stop("failed to publish survival report.json: ", rep_path, call. = FALSE)
      }
      if (!isTRUE(file.rename(staged_man, man_path))) {
        stop("failed to publish survival manifest.json: ", man_path, call. = FALSE)
      }
    }
  } else {
    if (!is.null(staged_in)) {
      if (!isTRUE(file.rename(staged_in, saved_in))) {
        stop("failed to publish retained input.json: ", saved_in, call. = FALSE)
      }
    } else if (file.exists(saved_in)) {
      if (unlink(saved_in, expand = FALSE) != 0L || file.exists(saved_in)) {
        stop("failed to remove stale input.json on overwrite: ", saved_in, call. = FALSE)
      }
    }
    if (!isTRUE(file.rename(staged_rep, rep_path))) {
      stop("failed to publish survival report.json: ", rep_path, call. = FALSE)
    }
    if (!isTRUE(file.rename(staged_man, man_path))) {
      stop("failed to publish survival manifest.json: ", man_path, call. = FALSE)
    }
  }

  paths <- list(
    out_dir = out_dir,
    manifest = man_path,
    report = rep_path,
    input = if (retain_input_json) saved_in else NULL
  )
  .margotrs_assemble_survival_fit(report, policy_name, reference_name, paths, metadata)
}

.margotrs_surv_check_degraded <- function(x, allow_degraded) {
  .margotrs_flag(allow_degraded, "allow_degraded")
  n_deg <- length(x$diagnostics$degraded_exposure_laws) + length(x$diagnostics$degraded_nuisance_laws)
  if (!allow_degraded && n_deg > 0L) {
    stop("survival fit contains degraded nuisance/exposure laws; pass allow_degraded = TRUE to inspect anyway",
         call. = FALSE)
  }
}

.margotrs_surv_reject_dots <- function(fn_name, ...) {
  dots <- list(...)
  if (length(dots) > 0L) {
    nms <- names(dots)
    desc <- if (!is.null(nms) && any(nzchar(nms))) {
      paste(nms[nzchar(nms)], collapse = ", ")
    } else {
      paste0(length(dots), " positional argument(s)")
    }
    stop(fn_name, "() for survival fits does not support argument(s): ", desc, call. = FALSE)
  }
}

#' @rdname margotrs_effects
#' @export
margotrs_effects.margotrs_lmtp_survival_fit <- function(x, estimand = NULL, horizon = NULL,
                                                        allow_degraded = FALSE, ...) {
  .margotrs_surv_reject_dots("margotrs_effects", ...)
  .margotrs_surv_check_degraded(x, allow_degraded)
  df <- x$estimates
  if (!is.null(estimand)) df <- df[df$estimand %in% estimand, , drop = FALSE]
  if (!is.null(horizon)) {
    if (!.margotrs_integer_levels(horizon)) {
      stop("horizon must contain finite integer values", call. = FALSE)
    }
    df <- df[df$horizon %in% as.integer(horizon), , drop = FALSE]
  }
  rownames(df) <- NULL
  df
}

#' @rdname margotrs_contrast
#' @export
margotrs_contrast.margotrs_lmtp_survival_fit <- function(
  x,
  scale = c("difference", "risk_ratio", "survival_ratio", "event_free_ratio"),
  horizon = NULL,
  allow_degraded = FALSE,
  bin = NULL,
  ...
) {
  .margotrs_surv_reject_dots("margotrs_contrast", ...)
  if (!identical(x$estimation_mode, "survival_paired")) {
    stop("margotrs_contrast() requires a paired survival fit", call. = FALSE)
  }
  scale <- match.arg(scale)
  est_name <- switch(
    scale,
    difference = "cumulative_incidence_difference",
    risk_ratio = "risk_ratio",
    survival_ratio = if (isTRUE(x$has_competing)) {
      stop("use scale = 'event_free_ratio' when competing events are declared", call. = FALSE)
    } else "survival_ratio",
    event_free_ratio = if (isTRUE(x$has_competing)) "event_free_ratio" else "survival_ratio"
  )
  margotrs_effects(x, estimand = est_name, horizon = horizon, allow_degraded = allow_degraded)
}

#' @rdname margotrs_diagnostics
#' @export
margotrs_diagnostics.margotrs_lmtp_survival_fit <- function(x, ...) {
  .margotrs_surv_reject_dots("margotrs_diagnostics", ...)
  x$diagnostics
}

.margotrs_verify_survival_report_fingerprint <- function(x, unavailable_fn = stop) {
  rpath <- x$paths$report
  if (is.null(rpath) || !file_test("-f", rpath)) {
    unavailable_fn("survival report.json is not available on disk")
  }
  fp <- x$diagnostics$fingerprint
  if (!is.null(fp$run_id) && nzchar(fp$run_id) && !is.null(x$paths$manifest)) {
    if (!file_test("-f", x$paths$manifest)) {
      stop("manifest.json on disk is missing; saved survival run was overwritten", call. = FALSE)
    }
    cur_man <- tryCatch(.margotrs_read_json(x$paths$manifest), error = function(e) NULL)
    if (is.null(cur_man) || !identical(as.character(.margotrs_or(cur_man$run_id, "")), fp$run_id)) {
      stop("saved survival run on disk no longer matches this fit (manifest run_id changed)", call. = FALSE)
    }
  }
  if (!is.null(fp$report_size) && is.finite(fp$report_size)) {
    cur_sz <- as.numeric(file.info(rpath)$size)
    if (!is.finite(cur_sz) || !identical(cur_sz, fp$report_size)) {
      stop("report.json on disk no longer matches this survival fit (file size changed)", call. = FALSE)
    }
  }
  if (!is.null(fp$report_md5) && nzchar(fp$report_md5) &&
      !identical(unname(tools::md5sum(rpath)), fp$report_md5)) {
    stop("report.json on disk no longer matches this survival fit (content hash changed)", call. = FALSE)
  }
  rpath
}

#' @rdname margotrs_eif
#' @export
margotrs_eif.margotrs_lmtp_survival_fit <- function(
  x,
  horizon = NULL,
  arm = NULL,
  allow_degraded = FALSE,
  bin = NULL,
  ...
) {
  .margotrs_surv_reject_dots("margotrs_eif", ...)
  .margotrs_surv_check_degraded(x, allow_degraded)
  paired <- identical(x$estimation_mode, "survival_paired")
  if (is.null(arm)) {
    arm <- if (paired) "shifted" else "policy"
  } else {
    arm <- as.character(arm[[1L]])
    if (paired && identical(arm, "shift")) arm <- "shifted"
    valid <- if (paired) c("shifted", "natural") else "policy"
    if (!arm %in% valid) {
      stop("arm must be one of ", paste(valid, collapse = ", "), " for ", x$estimation_mode, call. = FALSE)
    }
  }
  if (is.null(horizon)) {
    target_h <- max(x$horizons)
  } else {
    if (length(horizon) != 1L || !.margotrs_integer_levels(horizon)) {
      stop("horizon must be a single finite integer", call. = FALSE)
    }
    target_h <- as.integer(horizon)
  }
  if (!target_h %in% x$horizons) stop("horizon ", target_h, " not present in survival fit", call. = FALSE)
  rpath <- .margotrs_verify_survival_report_fingerprint(x, unavailable_fn = .margotrs_eif_unavailable_error)
  fp <- x$diagnostics$fingerprint
  bin_path <- .margotrs_locate_bin(bin = bin)
  rep_obj <- .margotrs_inspect_projection(rpath, bin = bin_path, include_eif = TRUE)
  if (!is.null(fp$cohort_digest) && nzchar(fp$cohort_digest) &&
      !identical(as.character(.margotrs_or(rep_obj$cohort_digest, "")), fp$cohort_digest)) {
    stop("report.json on disk no longer matches this survival fit (cohort_digest changed)", call. = FALSE)
  }
  if (!is.null(fp$fold_digest) && nzchar(fp$fold_digest) &&
      !identical(as.character(.margotrs_or(rep_obj$fold_digest, "")), fp$fold_digest)) {
    stop("report.json on disk no longer matches this survival fit (fold_digest changed)", call. = FALSE)
  }
  hrs <- rep_obj$horizon_results
  match_idx <- which(vapply(hrs, function(hr) as.integer(hr$horizon) == target_h, logical(1)))
  if (!length(match_idx)) {
    stop("report.json on disk no longer contains horizon ", target_h, call. = FALSE)
  }
  hr <- hrs[[match_idx[[1L]]]]
  est_obj <- if (paired) {
    if (identical(arm, "natural")) hr$natural_ci else hr$shifted_ci
  } else {
    hr$policy_ci
  }
  exp_est_name <- if (paired) {
    if (identical(arm, "natural")) "cumulative_incidence_reference" else "cumulative_incidence_shifted"
  } else {
    "cumulative_incidence"
  }
  cached_row <- x$estimates[x$estimates$horizon == target_h & x$estimates$estimand == exp_est_name, , drop = FALSE]
  if (nrow(cached_row) == 1L && is.finite(cached_row$estimate[[1L]]) && !is.null(est_obj$point)) {
    if (abs(as.numeric(est_obj$point) - cached_row$estimate[[1L]]) > 1e-10 * max(1, abs(cached_row$estimate[[1L]]))) {
      stop("report.json on disk no longer matches this survival fit (estimate changed)", call. = FALSE)
    }
  }
  if (length(hr$interval_unavailable_reasons) > 0L) {
    .margotrs_eif_unavailable_error(
      "cannot extract survival EIF when causal intervals are unavailable: ",
      paste(unlist(hr$interval_unavailable_reasons), collapse = ", ")
    )
  }
  ud <- est_obj$unit_d
  if (is.null(ud) || !length(ud)) {
    .margotrs_eif_unavailable_error("unit_d is unavailable in this survival report (use report_detail = 'eif', 'scores', or 'full')")
  }
  vals <- as.numeric(unlist(ud, use.names = FALSE))
  id_vec <- as.character(names(ud))
  if (length(id_vec) != length(vals)) {
    stop("survival unit_d in report.json is missing unit identifiers", call. = FALSE)
  }
  pol_label <- if (paired && identical(arm, "natural")) {
    as.character(.margotrs_or(x$metadata$reference, "natural"))
  } else {
    as.character(.margotrs_or(x$metadata$policy, "policy"))
  }
  norm_rpath <- normalizePath(rpath, mustWork = TRUE)
  trim_val <- as.numeric(.margotrs_or(rep_obj$trim, .margotrs_or(x$metadata$trim, 1.0)))
  trim_sc <- .margotrs_normalise_trim_scope(
    trim_val,
    .margotrs_or(rep_obj$trim_scope, .margotrs_or(x$metadata$trim_scope, "per_occasion_positive"))
  )
  trim_bind <- isTRUE(rep_obj$trim_binding_warning) || isTRUE(x$diagnostics$trim_binding_warning)
  int_st <- as.character(.margotrs_or(
    rep_obj$interval_status,
    .margotrs_or(x$diagnostics$interval_status, if (trim_bind) "approximate_binding_trim" else "nominal")
  ))
  samp_unit <- as.character(.margotrs_or(rep_obj$sampling_unit, "participant"))
  indep_n <- as.integer(.margotrs_or(rep_obj$independent_units, length(vals)))
  outcome_lbl <- paste0("cumulative_incidence_h", target_h)
  sig <- .margotrs_scalar_signature(list(
    report = norm_rpath,
    horizon = target_h,
    estimation_mode = x$estimation_mode,
    cohort_digest = rep_obj$cohort_digest,
    fold_digest = rep_obj$fold_digest,
    sampling_unit = samp_unit,
    trim = trim_val,
    trim_scope = trim_sc
  ))
  structure(
    list(
      outcome = outcome_lbl,
      horizon = target_h,
      policy = pol_label,
      source_policy = as.character(.margotrs_or(x$metadata$policy, "policy")),
      report = norm_rpath,
      arm = arm,
      outcome_kind = "binary",
      point = as.numeric(est_obj$point),
      std_error = as.numeric(est_obj$standard_error),
      eif = vals,
      id = id_vec,
      weights = rep(1.0, length(vals)),
      representation = "unit_d",
      sampling_unit = samp_unit,
      independent_units = indep_n,
      trim = trim_val,
      trim_scope = trim_sc,
      regularisation_status = as.character(.margotrs_or(rep_obj$regularisation_status, NA_character_)),
      interval_status = int_st,
      trim_binding_warning = trim_bind,
      cohort_digest = as.character(.margotrs_or(rep_obj$cohort_digest, "")),
      fold_digest = as.character(.margotrs_or(rep_obj$fold_digest, "")),
      fit_signature = sig,
      degraded_exposure_laws = as.integer(length(rep_obj$degraded_exposure_laws)),
      degraded_nuisance_laws = as.integer(length(rep_obj$degraded_nuisance_laws)),
      partial_batch = FALSE,
      contrast_point = if (paired && !is.null(hr$contrast_ci)) as.numeric(hr$contrast_ci$point) else NULL,
      contrast_se = if (paired && !is.null(hr$contrast_ci)) as.numeric(hr$contrast_ci$standard_error) else NULL,
      risk_ratio_unavailable_reasons = if (paired && !is.null(hr$risk_ratio_ci)) {
        as.character(unlist(hr$risk_ratio_ci$interval_unavailable_reasons))
      } else character(0)
    ),
    class = "margotrs_eif"
  )
}

#' @export
print.margotrs_lmtp_survival_fit <- function(x, ...) {
  cat("margotrs survival LMTP fit (", x$estimation_mode, ")\n", sep = "")
  cat("  horizons:       ", paste(x$horizons, collapse = ", "), "\n", sep = "")
  cat("  competing risk: ", if (x$has_competing) "yes (cumulative incidence)" else "no", "\n", sep = "")
  cat("  intervals:      ", as.character(.margotrs_or(x$diagnostics$interval_status, "unknown")), "\n", sep = "")
  if (!is.null(x$restricted_time)) {
    cat("  restricted time:\n")
    print(x$restricted_time, row.names = FALSE)
  }
  invisible(x)
}
