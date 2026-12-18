# outcome-free LMTP cohort specification (zero-copy) and outcome preflight

#' Specify an outcome-free LMTP cohort
#'
#' Validates participant identifiers, exposures, covariates, monotone
#' observation masks, weights, and optional clustering once without copying
#' covariate columns or attaching outcomes. The resulting `"margotrs_lmtp_spec"`
#' object is shared by [margotrs_lmtp_positivity()], [margotrs_lmtp_paired()],
#' and [margotrs_lmtp_policy_mean()], guaranteeing `law_store_dir` compatibility
#' and outcome blinding by construction.
#'
#' One observation-mask convention is used throughout `margotrs`: `censoring`
#' is either `NULL` (complete exposure and covariate follow-up through
#' occasion `T`, failing closed on any `NA`) or a character vector of length
#' `T - 1` naming the shared `R2..RT` indicators. Terminal outcome masks
#' (`R_{T+1}`) are supplied per outcome at estimation time.
#'
#' Set `exposures = NULL` for a `T = 1` censoring-only specification (usable
#' with [margotrs_lmtp_policy_mean()] without adding a dummy exposure column).
#'
#' @param data Nonempty `data.frame` with unique column names. Held by
#'   reference without mutating or copying covariate columns.
#' @param id Single column name containing unique non-missing participant
#'   identifiers.
#' @param exposures Character vector of `T` (`1..64`) exposure column names, or
#'   `NULL` for a `T = 1` censoring-only specification.
#' @param exposure_domain Optional vector of distinct integer exposure levels.
#'   Required unless every policy is a level-based `risk_ratio_ipsi` policy or
#'   `exposures = NULL`.
#' @param baseline Character vector of baseline (`occasion = 1`) covariate
#'   column names.
#' @param time_varying Optional list of time-varying covariate character
#'   vectors: either `NULL`, length `T - 1` (occasions `2..T`), or length `T`
#'   (occasions `1..T`, matching `baseline` if `baseline` is nonempty).
#' @param censoring Either `NULL` (complete follow-up through `RT`) or a
#'   character vector of length `T - 1` naming binary 0/1 or logical `R2..RT`
#'   observation masks.
#' @param weight Optional single column name of strictly positive finite
#'   baseline population weights.
#' @param weight_mechanism Optional `"known_baseline_rule"`, `"estimated"`, or
#'   `"unknown"`.
#' @param weight_dependencies Character vector of baseline covariates on which
#'   the weights depend. Required explicitly when `weight` is set (unless
#'   `weight_mechanism = "unknown"`).
#' @param cluster Optional single column name identifying independent sampling
#'   clusters.
#' @param original_missingness Optional named list of per-column missingness
#'   reason vectors covering `A1..AT` and all covariates. When `NULL` (default),
#'   omitted on the wire so the Rust engine applies canonical defaults with
#'   identical digests.
#' @param observation_reason Optional list of length `T - 1` of transition
#'   reason character vectors. Omitted on the wire when `NULL` (default).
#' @param exposure_type Character scalar: `"discrete"` (default, preserving
#'   finite-domain integer exposures) or `"continuous"` (real-valued scalar
#'   exposures estimated via paired binary density-ratio classification).
#' @return An object of class `"margotrs_lmtp_spec"`.
#' @examples
#' df <- data.frame(
#'   id = paste0("p", 1:8),
#'   w = seq(-1, 1, length.out = 8),
#'   a1 = c(0L, 1L, 0L, 1L, 0L, 1L, 0L, 1L),
#'   a2 = c(1L, 1L, 0L, 0L, 1L, 0L, 1L, 0L),
#'   l2 = seq(0.1, 0.8, length.out = 8),
#'   r2 = rep(1L, 8)
#' )
#' spec <- margotrs_lmtp_spec(
#'   data = df, id = "id", exposures = c("a1", "a2"),
#'   exposure_domain = 0:1, baseline = "w",
#'   time_varying = list("l2"), censoring = "r2"
#' )
#' print(spec)
#' @export
margotrs_lmtp_spec <- function(
  data,
  id,
  exposures = NULL,
  exposure_domain = NULL,
  baseline = character(),
  time_varying = NULL,
  censoring = NULL,
  weight = NULL,
  weight_mechanism = NULL,
  weight_dependencies = NULL,
  cluster = NULL,
  original_missingness = NULL,
  observation_reason = NULL,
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

  censoring_only <- is.null(exposures)
  if (censoring_only) {
    if (identical(exposure_type, "continuous")) {
      stop("exposure_type = 'continuous' requires declared exposure columns (not exposures = NULL)", call. = FALSE)
    }
    waves <- 1L
    exposures <- character(0)
    if (!is.null(exposure_domain) && !identical(as.integer(exposure_domain), 0L)) {
      stop("exposures = NULL (censoring-only) uses an implicit single-level domain; leave exposure_domain = NULL",
           call. = FALSE)
    }
    exposure_domain <- 0L
  } else {
    if (!is.character(exposures) || !length(exposures) || anyNA(exposures) ||
        any(!nzchar(exposures)) || anyDuplicated(exposures) || !all(exposures %in% names(data))) {
      stop("exposures must be NULL or a vector of unique column names in data", call. = FALSE)
    }
    waves <- length(exposures)
    .margotrs_count(waves, "exposure occasions", 1L, 64L)
    if (identical(exposure_type, "continuous")) {
      if (!is.null(exposure_domain)) {
        stop("continuous exposure specs must leave exposure_domain = NULL", call. = FALSE)
      }
    } else if (!is.null(exposure_domain)) {
      if (!.margotrs_integer_levels(exposure_domain) || anyDuplicated(exposure_domain)) {
        stop("exposure_domain must contain distinct finite integers", call. = FALSE)
      }
      exposure_domain <- as.integer(unname(exposure_domain))
    }
  }

  if (is.null(baseline)) baseline <- character(0)
  col_exists(baseline, length(baseline), "baseline")
  if (is.null(time_varying)) {
    covariates_by_occasion <- c(list(baseline), rep(list(character(0)), waves - 1L))
  } else if (is.list(time_varying) && length(time_varying) == waves - 1L) {
    covariates_by_occasion <- c(list(baseline), unname(time_varying))
  } else if (is.list(time_varying) && length(time_varying) == waves) {
    if (length(baseline) && !identical(baseline, time_varying[[1L]])) {
      stop("when time_varying has length T, omit baseline or pass matching baseline covariates", call. = FALSE)
    }
    covariates_by_occasion <- unname(time_varying)
  } else {
    stop("time_varying must be NULL, a list of length T - 1, or a list of length T", call. = FALSE)
  }
  for (t in seq_len(waves)) {
    if (is.null(covariates_by_occasion[[t]])) covariates_by_occasion[[t]] <- character(0)
    col_exists(covariates_by_occasion[[t]], length(covariates_by_occasion[[t]]), "covariates")
  }
  baseline <- covariates_by_occasion[[1L]]
  covariate_names <- unlist(covariates_by_occasion, use.names = FALSE)

  # censoring is strictly NULL (complete through RT) or length T - 1 (R2..RT)
  if (!is.null(censoring) && !length(censoring)) censoring <- NULL
  if (!is.null(censoring)) {
    if (waves == 1L) {
      stop("censoring (R2..RT) must be NULL when T = 1; pass terminal outcome masks via final_masks", call. = FALSE)
    }
    if (!is.character(censoring) || length(censoring) != waves - 1L || anyNA(censoring) ||
        any(!nzchar(censoring)) || anyDuplicated(censoring) || !all(censoring %in% names(data))) {
      stop("censoring must be NULL or a character vector of length T - 1 naming R2..RT columns", call. = FALSE)
    }
  }

  exposure_role_names <- paste0("A", seq_len(waves))
  mask_role_names <- paste0("R", seq_len(waves + 1L))
  if (anyDuplicated(c(exposures, censoring, covariate_names)) ||
      any(covariate_names %in% c(exposure_role_names, "Y", mask_role_names,
                                 "participant_id", "cluster_id", "baseline_population_weight"))) {
    stop("duplicate roles or reserved covariate names", call. = FALSE)
  }

  # validate participant & cluster IDs once without copying covariates
  participant_ids <- .margotrs_format_ids(data[[id]], id)
  if (anyDuplicated(participant_ids)) stop("duplicate participant identifiers", call. = FALSE)
  cluster_ids <- if (!is.null(cluster)) .margotrs_format_ids(data[[cluster]], cluster) else NULL
  independent_units <- if (is.null(cluster_ids)) n else length(unique(cluster_ids))
  sampling_unit <- if (is.null(cluster_ids)) "participant" else "cluster"

  # validate weights and weight_dependencies consistently across positivity and estimation
  if (!is.null(weight_mechanism)) {
    if (!is.character(weight_mechanism) || length(weight_mechanism) != 1L || !is.null(dim(weight_mechanism)) ||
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
  if (!is.character(weight_dependencies) || !is.null(dim(weight_dependencies)) ||
      anyNA(weight_dependencies) || anyDuplicated(weight_dependencies) ||
      !all(weight_dependencies %in% baseline)) {
    stop("weight_dependencies must name baseline covariates", call. = FALSE)
  }

  # validate shared observation masks R2..RT once (monotone) without mutating data
  if (is.null(censoring)) {
    last_shared_mask <- rep(TRUE, n)
    shared_masks_logical <- NULL
  } else {
    shared_masks_logical <- vector("list", waves - 1L)
    prev <- rep(TRUE, n)
    for (t in seq_len(waves - 1L)) {
      cur <- .margotrs_check_mask_col(data[[censoring[[t]]]], censoring[[t]])
      if (any(cur & !prev)) stop("observation masks must be monotone", call. = FALSE)
      shared_masks_logical[[t]] <- cur
      prev <- cur
    }
    last_shared_mask <- prev
  }

  # validate exposures and covariates against their reached masks without copying columns
  for (t in seq_len(waves)) {
    reached_t <- if (t == 1L || is.null(shared_masks_logical)) NULL else shared_masks_logical[[t - 1L]]
    if (!censoring_only) {
      acol <- .margotrs_check_numeric_col(data[[exposures[[t]]]], exposures[[t]])
      if (is.null(reached_t)) {
        if (anyNA(acol)) {
          stop("supply censoring explicitly when exposures or covariates contain missing values: ",
               exposures[[t]], call. = FALSE)
        }
      } else if (anyNA(acol[reached_t])) {
        stop("missing reached value in A", t, " (", exposures[[t]], ")", call. = FALSE)
      }
      if (!is.null(exposure_domain)) {
        obs_a <- acol[!is.na(acol)]
        if (length(obs_a) && !all(obs_a %in% exposure_domain)) {
          stop("exposure outside declared exposure_domain in ", exposures[[t]], call. = FALSE)
        }
      }
    }
    for (cname in covariates_by_occasion[[t]]) {
      ccol <- .margotrs_check_numeric_col(data[[cname]], cname)
      if (is.null(reached_t)) {
        if (anyNA(ccol)) {
          stop("supply censoring explicitly when exposures or covariates contain missing values: ",
               cname, call. = FALSE)
        }
      } else if (anyNA(ccol[reached_t])) {
        stop("missing reached value in ", cname, call. = FALSE)
      }
    }
  }

  # validate optional explicit original_missingness and observation_reason if supplied
  if (!is.null(observation_reason)) {
    if (is.null(censoring)) {
      if (length(observation_reason)) {
        stop("complete masks require empty or omitted observation_reason", call. = FALSE)
      }
      observation_reason <- NULL
    } else {
      valid_reasons <- c("observed", "not_reached", "lost", "item_missing", "administrative", "unknown")
      if (!is.list(observation_reason) || length(observation_reason) != waves - 1L) {
        stop("expected one observation_reason vector per early transition (length T - 1)", call. = FALSE)
      }
      for (t in seq_len(waves - 1L)) {
        prev <- if (t == 1L) rep(TRUE, n) else shared_masks_logical[[t - 1L]]
        cur <- shared_masks_logical[[t]]
        rvec <- observation_reason[[t]]
        if (!is.character(rvec) || length(rvec) != n || !all(rvec %in% valid_reasons) ||
            any((rvec == "not_reached") != !prev) || any((rvec == "observed") != cur)) {
          stop("invalid observation_reason at transition ", t, call. = FALSE)
        }
      }
    }
  }
  if (!is.null(original_missingness)) {
    valid_miss <- c("recorded", "unknown", "after_dropout", "item_missing", "administrative")
    expected_keys <- c(exposure_role_names, covariate_names)
    if (!is.list(original_missingness) || anyDuplicated(names(original_missingness)) ||
        !setequal(names(original_missingness), expected_keys)) {
      stop("original_missingness must cover A1..AT and all declared covariates", call. = FALSE)
    }
    for (nm in expected_keys) {
      mvec <- original_missingness[[nm]]
      if (!is.character(mvec) || length(mvec) != n || !all(mvec %in% valid_miss)) {
        stop("invalid original_missingness for ", nm, call. = FALSE)
      }
      if (nm %in% exposure_role_names) {
        t_idx <- match(nm, exposure_role_names)
        reached_t <- if (t_idx == 1L || is.null(shared_masks_logical)) rep(TRUE, n) else shared_masks_logical[[t_idx - 1L]]
        if (any(mvec[reached_t] != "recorded")) {
          stop("invalid original_missingness for ", nm, call. = FALSE)
        }
      }
    }
  }

  # build history_map once
  history_map <- vector("list", waves)
  hist_acc <- character(0)
  for (t in seq_len(waves)) {
    if (t > 1L) hist_acc <- c(hist_acc, exposure_role_names[[t - 1L]])
    hist_acc <- c(hist_acc, covariates_by_occasion[[t]])
    history_map[[t]] <- hist_acc
  }

  structure(
    list(
      data = data,
      id = id,
      exposures = exposures,
      exposure_type = exposure_type,
      exposure_domain = exposure_domain,
      censoring_only = censoring_only,
      waves = as.integer(waves),
      baseline = baseline,
      covariates_by_occasion = covariates_by_occasion,
      covariate_names = covariate_names,
      history_map = history_map,
      censoring = censoring,
      weight = weight,
      weight_mechanism = weight_mechanism,
      weight_dependencies = as.character(weight_dependencies),
      cluster = cluster,
      original_missingness = original_missingness,
      observation_reason = observation_reason,
      n_participants = as.integer(n),
      independent_units = as.integer(independent_units),
      sampling_unit = sampling_unit,
      cluster_sizes = if (!is.null(cluster_ids)) {
        cs <- as.integer(table(cluster_ids))
        list(min = as.integer(min(cs)), median = as.numeric(stats::median(cs)), max = as.integer(max(cs)))
      } else {
        NULL
      },
      participant_ids = participant_ids,
      cluster_ids = cluster_ids,
      last_shared_mask = last_shared_mask
    ),
    class = "margotrs_lmtp_spec"
  )
}

#' @export
print.margotrs_lmtp_spec <- function(x, ...) {
  et <- .margotrs_or(x$exposure_type, "discrete")
  mode_label <- if (isTRUE(x$censoring_only)) "censoring-only (T = 1)" else paste0("T = ", x$waves, ", ", et)
  dom_label <- if (identical(et, "continuous")) {
    "<continuous>"
  } else if (is.null(x$exposure_domain)) {
    "<inferred for IPSI>"
  } else {
    paste(x$exposure_domain, collapse = ", ")
  }
  cat("margotrs LMTP spec (", mode_label, ")\n", sep = "")
  cat("  participants: ", x$n_participants, "  independent units: ", x$independent_units,
      " (", x$sampling_unit, ")",
      if (!is.null(x$cluster_sizes)) {
        paste0("  rows/cluster: ", x$cluster_sizes[["min"]], "/",
               format(x$cluster_sizes[["median"]]), "/", x$cluster_sizes[["max"]])
      } else "",
      "\n", sep = "")
  if (!is.null(x$nested)) {
    cat("  nested trial: ", x$nested$trial, " (", x$nested$n_trials, " origins; weighting = ",
        x$nested$trial_weighting, ")\n", sep = "")
  }
  if (!isTRUE(x$censoring_only)) {
    if (identical(et, "continuous")) {
      cat("  exposures:    ", paste(x$exposures, collapse = ", "), "  (continuous)\n", sep = "")
    } else {
      cat("  exposures:    ", paste(x$exposures, collapse = ", "), "  domain: [", dom_label, "]\n", sep = "")
    }
  }
  cat("  covariates:   ", length(x$covariate_names), " total (", length(x$baseline), " baseline)\n", sep = "")
  cat("  censoring:    ", if (is.null(x$censoring)) "complete through RT" else paste(x$censoring, collapse = ", "), "\n", sep = "")
  cat("  weights:      ", if (is.null(x$weight)) "none (equal)" else paste0(x$weight, " (", .margotrs_or(x$weight_mechanism, "unspecified"), ")"), "\n", sep = "")
  invisible(x)
}

# resolve exposure_domain for a set of policies (inferring only for level-based IPSI)
.margotrs_resolve_domain <- function(spec, policies) {
  if (identical(spec$exposure_type, "continuous")) return(integer(0))
  if (!is.null(spec$exposure_domain)) return(as.integer(spec$exposure_domain))
  has_positional <- any(vapply(policies, .margotrs_policy_is_positional, logical(1L)))
  if (has_positional) {
    stop("supply exposure_domain explicitly in margotrs_lmtp_spec() unless every policy is a level-based risk_ratio_ipsi policy",
         call. = FALSE)
  }
  vals <- sort(unique(unlist(lapply(spec$exposures, function(col) {
    v <- spec$data[[col]]
    v[!is.na(v)]
  }), use.names = FALSE)))
  if (!.margotrs_integer_levels(vals) || length(vals) < 2L) {
    stop("observed exposure values must be distinct finite integers to infer exposure_domain", call. = FALSE)
  }
  as.integer(vals)
}

# align optional outcome_data by unique participant ID and run endpoint-local preflight
.margotrs_resolve_outcomes <- function(spec, outcomes, outcome_kinds, outcome_data = NULL,
                                       final_masks = NULL, request_risk_ratio = NULL,
                                       continue_on_outcome_error = TRUE, single_arm = FALSE) {
  if (missing(outcome_kinds) || is.null(outcome_kinds)) {
    stop("supply outcome_kinds explicitly ('continuous' or 'binary')", call. = FALSE)
  }
  if (!is.character(outcomes) || !length(outcomes) || anyNA(outcomes) || any(!nzchar(outcomes)) ||
      anyDuplicated(outcomes)) {
    stop("outcomes must be a vector of unique nonempty column names", call. = FALSE)
  }
  if (!is.character(outcome_kinds) || !is.null(dim(outcome_kinds)) || anyNA(outcome_kinds)) {
    stop("outcome_kinds must be 'continuous' or 'binary' (scalar or named vector covering outcomes)", call. = FALSE)
  }
  if (length(outcome_kinds) == 1L && is.null(names(outcome_kinds))) {
    kinds <- setNames(rep(as.character(outcome_kinds), length(outcomes)), outcomes)
  } else {
    if (is.null(names(outcome_kinds)) || anyDuplicated(names(outcome_kinds)) ||
        !all(outcomes %in% names(outcome_kinds))) {
      stop("named outcome_kinds must cover every outcome", call. = FALSE)
    }
    kinds <- setNames(as.character(outcome_kinds[outcomes]), outcomes)
  }
  if (!all(kinds %in% c("continuous", "binary"))) {
    stop("outcome_kinds values must be 'continuous' or 'binary'", call. = FALSE)
  }

  # resolve outcome source and optional ID alignment without copying spec$data
  if (is.null(outcome_data)) {
    out_df <- spec$data
    out_order <- NULL
  } else {
    if (!is.data.frame(outcome_data) || !nrow(outcome_data) || anyDuplicated(names(outcome_data))) {
      stop("outcome_data must be a nonempty data.frame with unique column names", call. = FALSE)
    }
    if (spec$id %in% names(outcome_data)) {
      out_ids <- .margotrs_format_ids(outcome_data[[spec$id]], paste0("outcome_data$", spec$id))
    } else if (!is.null(spec$nested) && isTRUE(spec$nested$auto_id) &&
               all(c(spec$nested$person, spec$nested$trial) %in% names(outcome_data))) {
      out_ids <- .margotrs_nested_row_id(
        outcome_data[[spec$nested$person]],
        outcome_data[[spec$nested$trial]]
      )
    } else {
      stop("outcome_data must contain participant id column '", spec$id, "'", call. = FALSE)
    }
    if (anyDuplicated(out_ids)) stop("duplicate participant identifiers in outcome_data", call. = FALSE)
    if (length(out_ids) != spec$n_participants || !setequal(out_ids, spec$participant_ids)) {
      stop("outcome_data participant IDs must match margotrs_lmtp_spec participant IDs 1-to-1", call. = FALSE)
    }
    out_order <- match(spec$participant_ids, out_ids)
    if (identical(out_order, seq_len(spec$n_participants))) out_order <- NULL
    out_df <- outcome_data
  }
  if (!all(outcomes %in% names(out_df))) {
    missing_y <- setdiff(outcomes, names(out_df))
    stop("missing outcome column(s): ", paste(missing_y, collapse = ", "), call. = FALSE)
  }

  if (is.null(final_masks)) {
    resolved_masks <- setNames(rep(NA_character_, length(outcomes)), outcomes)
  } else if (is.character(final_masks) && length(final_masks) == 1L && is.null(names(final_masks))) {
    resolved_masks <- setNames(rep(as.character(final_masks), length(outcomes)), outcomes)
  } else if (is.character(final_masks) && !is.null(names(final_masks)) && !anyDuplicated(names(final_masks)) &&
             all(outcomes %in% names(final_masks))) {
    resolved_masks <- setNames(as.character(final_masks[outcomes]), outcomes)
  } else {
    stop("final_masks must be NULL, a single column name, or a uniquely named vector covering every outcome",
         call. = FALSE)
  }

  rr_flags <- NULL
  if (!is.null(request_risk_ratio)) {
    if (single_arm) stop("request_risk_ratio requires paired two-arm estimation", call. = FALSE)
    if (is.logical(request_risk_ratio) && length(request_risk_ratio) == 1L && is.null(names(request_risk_ratio))) {
      .margotrs_flag(request_risk_ratio, "request_risk_ratio")
      rr_flags <- setNames(rep(request_risk_ratio, length(outcomes)), outcomes)
    } else if (is.logical(request_risk_ratio) && !is.null(names(request_risk_ratio)) &&
               !anyDuplicated(names(request_risk_ratio)) && all(outcomes %in% names(request_risk_ratio))) {
      rr_flags <- setNames(as.logical(request_risk_ratio[outcomes]), outcomes)
      for (nm in outcomes) .margotrs_flag(rr_flags[[nm]], paste0("request_risk_ratio[", nm, "]"))
    } else {
      stop("request_risk_ratio must be NULL, TRUE/FALSE, or a uniquely named logical vector covering outcomes",
           call. = FALSE)
    }
  }

  shared_role_cols <- unique(c(spec$exposures, spec$censoring, spec$covariate_names))
  last_mask <- spec$last_shared_mask
  waves <- spec$waves
  preflight_failed <- list()
  valid_entries <- list()

  for (y in outcomes) {
    fm_col <- resolved_masks[[y]]
    err <- tryCatch({
      .margotrs_validate_outcome_name(y)
      if (is.null(outcome_data) && y %in% shared_role_cols) {
        stop("duplicate roles or reserved covariate names")
      }
      yv <- out_df[[y]]
      if (!is.null(out_order)) yv <- yv[out_order]
      .margotrs_check_numeric_col(yv, y)
      if (kinds[[y]] == "continuous") {
        obs <- yv[!is.na(yv)]
        if (length(obs) && all(obs %in% c(0, 1))) {
          warning("outcome '", y, "' is declared continuous but takes only 0/1 values", call. = FALSE)
        }
      }
      if (is.na(fm_col)) {
        # do not intersect with last_shared_mask so non-monotone outcomes still fail closed
        fm <- !is.na(yv)
        fm_source <- "derived"
      } else {
        if (fm_col %in% names(out_df)) {
          if (is.null(outcome_data) && (fm_col %in% shared_role_cols || identical(y, fm_col))) {
            stop("duplicate roles or reserved covariate names")
          }
          fm_raw <- out_df[[fm_col]]
          if (!is.null(out_order)) fm_raw <- fm_raw[out_order]
          fm_source <- "outcome_data"
        } else if (!is.null(outcome_data) && fm_col %in% names(spec$data)) {
          if (fm_col %in% shared_role_cols) stop("duplicate roles or reserved covariate names")
          fm_raw <- spec$data[[fm_col]]
          fm_source <- "spec_data"
        } else {
          stop("missing final_mask column: ", fm_col)
        }
        fm <- .margotrs_check_mask_col(fm_raw, fm_col)
      }
      if (any(fm & !last_mask)) stop("observation masks must be monotone")
      if (any(!is.na(yv[!fm]))) stop("outcome present on a row with R", waves + 1L, " = 0")
      if (anyNA(yv[fm])) stop("missing reached value in Y")
      if (kinds[[y]] == "binary" && !all(yv[fm] %in% c(0, 1))) {
        stop("observed binary outcomes must be 0 or 1")
      }
      valid_entries[[y]] <- list(
        name = y,
        outcome_kind = kinds[[y]],
        request_risk_ratio = if (is.null(rr_flags)) NULL else rr_flags[[y]],
        final_mask_col = fm_col,
        final_mask_source = fm_source
      )
      NULL
    }, error = function(e) conditionMessage(e))
    if (!is.null(err)) {
      if (!continue_on_outcome_error) stop(err, call. = FALSE)
      preflight_failed[[y]] <- list(stage = "validation", error = err)
    }
  }

  if (!length(valid_entries)) {
    summary_msg <- vapply(names(preflight_failed), function(nm) {
      paste0(nm, ": ", preflight_failed[[nm]]$error)
    }, character(1L))
    stop("all batch outcomes failed preflight: ", paste(summary_msg, collapse = "; "), call. = FALSE)
  }

  list(
    entries = valid_entries,
    outcome_names = names(valid_entries),
    all_outcomes = outcomes,
    outcome_kinds = kinds,
    out_df = out_df,
    out_order = out_order,
    preflight_failed = preflight_failed
  )
}
