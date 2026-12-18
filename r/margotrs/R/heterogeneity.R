# baseline policy heterogeneity: streaming participant scores, prespecified
# subgroup contrasts, and prespecified low-dimensional curve projections

.margotrs_reject_dots <- function(...) {
  dots <- list(...)
  if (length(dots) > 0L) {
    nms <- names(dots)
    lbl <- if (!is.null(nms) && any(nzchar(nms))) paste(nms[nzchar(nms)], collapse = ", ") else paste0(length(dots), " unnamed")
    stop("unexpected unused argument(s): ", lbl, call. = FALSE)
  }
  invisible(NULL)
}

.margotrs_extract_named_num <- function(map_obj, label) {
  if (is.null(map_obj) || !is.list(map_obj) || !length(map_obj)) {
    stop(label, " is absent or empty; re-run with report_detail = 'scores' or 'full'", call. = FALSE)
  }
  ids <- names(map_obj)
  if (is.null(ids) || anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
    stop(label, " has invalid or duplicated participant identifiers", call. = FALSE)
  }
  vals <- as.numeric(unlist(map_obj, use.names = FALSE))
  if (length(vals) != length(ids) || any(!is.finite(vals))) {
    stop(label, " contains non-finite or misaligned values", call. = FALSE)
  }
  ord <- order(ids, method = "radix")
  if (!is.unsorted(ord)) {
    return(list(id = as.character(ids), value = vals))
  }
  list(id = as.character(ids[ord]), value = vals[ord])
}

.margotrs_extract_outer_membership <- function(map_obj, expected_ids) {
  if (is.null(map_obj) || !is.list(map_obj) || !length(map_obj)) return(NULL)
  ids <- names(map_obj)
  if (identical(ids, expected_ids)) {
    vals <- as.integer(unlist(map_obj, use.names = FALSE))
  } else {
    if (is.null(ids) || length(ids) != length(expected_ids) ||
        anyDuplicated(ids) || !setequal(ids, expected_ids)) {
      stop("outer_membership identifiers do not match augmented_outcome identifiers", call. = FALSE)
    }
    vals <- as.integer(unlist(map_obj[expected_ids], use.names = FALSE))
  }
  if (length(vals) != length(expected_ids) || anyNA(vals)) {
    stop("outer_membership contains missing or invalid fold labels", call. = FALSE)
  }
  vals
}

.margotrs_scalar_num <- function(val) {
  if (is.null(val) || length(val) != 1L) return(NA_real_)
  out <- suppressWarnings(as.numeric(val))
  if (length(out) != 1L || !is.finite(out)) NA_real_ else out
}

.margotrs_require_untrimmed <- function(trim_val, allow_trimmed, verb = "extract") {
  if (length(trim_val) == 1L && is.finite(trim_val) && trim_val < 1 && !allow_trimmed) {
    stop("refusing trimmed scores (trim = ", trim_val, "); set allow_trimmed = TRUE to ", verb,
         " regularised scores", call. = FALSE)
  }
  invisible(NULL)
}

.margotrs_load_outcome_score_payload <- function(x, outcome, policy, allow_partial,
                                                 allow_degraded, bin) {
  is_partial <- identical(x$status$overall, "partial")
  if (is_partial && !allow_partial) {
    stop("refusing partial fit without allow_partial = TRUE", call. = FALSE)
  }
  pmeta <- x$diagnostics$per_policy[[policy]]
  if (!outcome %in% pmeta$outcomes) {
    stop("outcome '", outcome, "' not found in policy '", policy, "' (available: ",
         paste(pmeta$outcomes, collapse = ", "), ")", call. = FALSE)
  }
  rpath <- .margotrs_verify_report_fingerprint(x, policy)
  bin_path <- .margotrs_locate_bin(bin = bin)
  proj <- tryCatch(
    .margotrs_inspect_projection(
      rpath, bin = bin_path, include_scores = TRUE,
      outcome = if (isTRUE(pmeta$is_batch)) outcome else NULL
    ),
    margotrs_engine_error = function(e) {
      if (grepl("--include-scores", conditionMessage(e), fixed = TRUE)) {
        stop("installed margot-rs binary does not support inspect --include-scores; rebuild or upgrade margot-rs",
             call. = FALSE)
      }
      stop(e)
    }
  )
  if (!is.null(pmeta$shared_laws_digest) && !identical(proj$shared_laws_digest, pmeta$shared_laws_digest)) {
    stop("report.json on disk no longer matches this margotrs_fit (shared_laws_digest changed)", call. = FALSE)
  }
  fit <- if (isTRUE(pmeta$is_batch)) proj$outcomes[[outcome]] else proj
  if (is.null(fit)) stop("outcome '", outcome, "' missing from report projection", call. = FALSE)
  if (!allow_degraded) {
    for (fld in c("degraded_exposure_laws", "degraded_nuisance_laws")) {
      if (length(fit[[fld]]) > 0L) {
        tasks <- vapply(fit[[fld]], function(d) as.character(d$task), character(1L))
        kind_lbl <- if (identical(fld, "degraded_exposure_laws")) "exposure" else "nuisance"
        stop("refusing scores from fit with degraded ", kind_lbl, " law(s): ",
             paste(unique(tasks), collapse = ", "), " (set allow_degraded = TRUE to override)", call. = FALSE)
      }
    }
  }
  dd <- x$metadata$cohort_design_digest
  if (is.null(dd) || !is.character(dd) || length(dd) != 1L || is.na(dd) || !nzchar(dd)) dd <- NA_character_
  unavail <- if (length(fit$interval_unavailable_reasons) > 0L) as.character(unlist(fit$interval_unavailable_reasons)) else character(0)
  trim_val <- as.numeric(.margotrs_or(fit$config$trim, 1.0))
  trim_scope <- .margotrs_normalise_trim_scope(trim_val, fit$config$trim_scope)
  trim_bind <- isTRUE(fit$trim_binding_warning) ||
    (is.numeric(fit$max_fraction_positive_above_cap) && is.finite(fit$max_fraction_positive_above_cap) &&
       fit$max_fraction_positive_above_cap > 0.01)
  eng_status <- if (length(unavail) > 0L) {
    "unavailable"
  } else {
    as.character(.margotrs_or(fit$interval_status, if (trim_bind) "approximate_binding_trim" else "nominal"))
  }
  list(
    fit = fit,
    report = normalizePath(rpath, mustWork = TRUE),
    is_partial = is_partial,
    cohort_design_digest = dd,
    imeta = list(
      trim = trim_val,
      trim_scope = trim_scope,
      trim_binding_warning = trim_bind,
      regularisation_status = as.character(.margotrs_or(fit$regularisation_status, NA_character_)),
      engine_interval_status = eng_status,
      interval_unavailable_reasons = unavail,
      degraded_exposure_laws = as.integer(length(fit$degraded_exposure_laws)),
      degraded_nuisance_laws = as.integer(length(fit$degraded_nuisance_laws))
    )
  )
}

.margotrs_check_cached_point <- function(x, outcome, policy_label, arm_point) {
  pt <- .margotrs_scalar_num(arm_point)
  if (!is.finite(pt)) return(invisible(NULL))
  cached <- x$estimates[x$estimates$estimand == "policy_mean" &
                          x$estimates$outcome == outcome &
                          x$estimates$policy == policy_label, , drop = FALSE]
  exp_pts <- cached$estimate[is.finite(cached$estimate)]
  if (length(exp_pts) >= 1L && !any(abs(pt - exp_pts) <= 1e-10 * pmax(1, abs(exp_pts)))) {
    stop("report.json on disk no longer matches this margotrs_fit (outcome estimate changed)", call. = FALSE)
  }
  invisible(NULL)
}

.margotrs_new_scores <- function(
  outcome, outcome_kind, estimand, policy, reference, arm_selected,
  id, score, action_scores, action_labels, outer_membership,
  sampling_unit, independent_units,
  marginal_point, marginal_se, marginal_source,
  policy_point, policy_se, reference_point, reference_se,
  imeta, is_partial, cohort_digest, fold_digest, cohort_design_digest,
  report, reference_report, fit_signature,
  policy_definition = NA_character_, reference_definition = NA_character_,
  survival_meta = NULL
) {
  structure(
    list(
      outcome = outcome, outcome_kind = outcome_kind, estimand = estimand,
      policy = policy, reference = reference, arm = arm_selected,
      policy_definition = policy_definition, reference_definition = reference_definition,
      survival_meta = survival_meta,
      id = id, score = score, action_scores = action_scores, action_labels = action_labels,
      outer_membership = outer_membership, sampling_unit = sampling_unit,
      independent_units = independent_units, marginal_point = marginal_point,
      marginal_se = marginal_se, marginal_source = marginal_source,
      policy_point = policy_point, policy_se = policy_se,
      reference_point = reference_point, reference_se = reference_se,
      trim = imeta$trim, trim_scope = imeta$trim_scope,
      trim_binding_warning = imeta$trim_binding_warning,
      regularisation_status = imeta$regularisation_status,
      engine_interval_status = imeta$engine_interval_status,
      interval_unavailable_reasons = imeta$interval_unavailable_reasons,
      degraded_exposure_laws = imeta$degraded_exposure_laws,
      degraded_nuisance_laws = imeta$degraded_nuisance_laws,
      is_partial = isTRUE(is_partial), cohort_digest = cohort_digest,
      fold_digest = fold_digest, cohort_design_digest = cohort_design_digest,
      report = report, reference_report = reference_report, fit_signature = fit_signature
    ),
    class = "margotrs_scores"
  )
}

#' Lazily extract participant-level augmented scores from a saved report
#'
#' Streams unweighted participant-level `augmented_outcome` scores and
#' `outer_membership` from a saved `report_detail = "scores"` or
#' `report_detail = "full"` report via `margot-rs inspect --format json
#' --include-scores` (filtering to `--outcome=<y>` for multi-outcome batches).
#'
#' For paired fits contrasted against their stored reference arm (or cross-fit
#' policy-vs-policy contrasts), returns the additive contrast score vector
#' `score` alongside the unweighted two-column `action_scores` matrix
#' (`control`, `treated`) compatible with downstream policy-tree evaluation
#' interfaces. When passing `action_scores` to a positional evaluator such as
#' `margot::margot_policy_tree_evaluate()`, align features and weights to
#' `scores$id` explicitly. For single-arm fits (or when `arm` selects a single
#' arm of a paired fit), returns the arm's participant score vector with
#' `estimand = "policy_mean"` and `action_scores = NULL`.
#'
#' Prespecified baseline subgroup and curve summaries ([margotrs_subgroups()],
#' [margotrs_curve()]) may consume a full-cohort cross-fitted `"margotrs_scores"`
#' object under the stated regularity conditions. Data-adaptive policy learning
#' or forest evaluation must instead use separate, cluster-disjoint development
#' and evaluation fits; splitting one cross-fitted cohort leaks evaluation
#' outcomes into development nuisance models. For clustered evaluation cohorts,
#' obtain cluster-robust leaf intervals via [margotrs_subgroups()] on the
#' separate evaluation fit rather than independent-record intervals.
#'
#' @param x A `"margotrs_fit"` object or path to a saved output directory.
#' @param outcome Single character outcome name.
#' @param policy Optional policy name (defaults to the sole policy when
#'   unambiguous).
#' @param reference Optional reference policy name for within-fit or cross-fit
#'   policy-vs-policy contrast scores.
#' @param ref Optional reference `"margotrs_fit"` or `"margotrs_lmtp_survival_fit"`
#'   object (or saved output directory) for cross-fit policy-vs-policy contrast
#'   scores.
#' @param estimand For discrete-time survival fits (`"margotrs_lmtp_survival_fit"`),
#'   the target functional: `"cumulative_incidence"` (default), `"survival"`,
#'   `"event_free"`, `"rmtl"`, or `"rmst"`.
#' @param horizon For discrete-time survival horizon estimands
#'   (`"cumulative_incidence"`, `"survival"`, `"event_free"`), single integer
#'   horizon in `x$horizons` (defaults to `max(x$horizons)`). Must be `NULL`
#'   for `"rmtl"` and `"rmst"`.
#' @param arm Optional single-arm selector (`"shift"`, `"natural"`, or
#'   `"policy"`; `"shifted"` is also accepted for survival fits). Cannot be
#'   combined with `reference` or `ref`.
#' @param allow_partial Logical scalar (default `FALSE`).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param allow_trimmed Logical scalar (default `FALSE`). Untrimmed scores
#'   (`trim = 1`) are required by default because trimming alters the
#'   conditional target functional.
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Reserved for S3 dispatch; unexpected arguments raise an error.
#' @return An object of class `"margotrs_scores"`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   print(sc)
#' }
#' }
#' @export
margotrs_scores <- function(x, ...) UseMethod("margotrs_scores")

#' @rdname margotrs_scores
#' @export
margotrs_scores.character <- function(x, ..., bin = NULL) {
  margotrs_scores(margotrs_read(x, bin = bin), ..., bin = bin)
}

.margotrs_load_survival_score_payload <- function(x, allow_degraded, bin) {
  .margotrs_surv_check_degraded(x, allow_degraded)
  rpath <- .margotrs_verify_survival_report_fingerprint(
    x,
    unavailable_fn = function(msg) stop(msg, call. = FALSE)
  )
  fp <- x$diagnostics$fingerprint
  bin_path <- .margotrs_locate_bin(bin = bin)
  proj <- tryCatch(
    .margotrs_inspect_projection(rpath, bin = bin_path, include_scores = TRUE),
    margotrs_engine_error = function(e) {
      if (grepl("--include-scores|unsupported estimation_mode", conditionMessage(e))) {
        stop("installed margot-rs binary does not support survival inspect --include-scores; rebuild or upgrade margot-rs",
             call. = FALSE)
      }
      stop(e)
    }
  )
  if (!is.null(fp$cohort_digest) && nzchar(fp$cohort_digest) &&
      !identical(as.character(.margotrs_or(proj$cohort_digest, "")), fp$cohort_digest)) {
    stop("report.json on disk no longer matches this survival fit (cohort_digest changed)", call. = FALSE)
  }
  if (!is.null(fp$fold_digest) && nzchar(fp$fold_digest) &&
      !identical(as.character(.margotrs_or(proj$fold_digest, "")), fp$fold_digest)) {
    stop("report.json on disk no longer matches this survival fit (fold_digest changed)", call. = FALSE)
  }
  dd <- x$metadata$cohort_design_digest
  if (is.null(dd) || !is.character(dd) || length(dd) != 1L || is.na(dd) || !nzchar(dd)) dd <- NA_character_
  trim_val <- as.numeric(.margotrs_or(proj$trim, .margotrs_or(x$metadata$trim, 1.0)))
  trim_scope <- .margotrs_normalise_trim_scope(trim_val, .margotrs_or(proj$trim_scope, x$metadata$trim_scope))
  trim_bind <- isTRUE(proj$trim_binding_warning)
  list(
    proj = proj,
    report = normalizePath(rpath, mustWork = TRUE),
    cohort_design_digest = dd,
    trim = trim_val,
    trim_scope = trim_scope,
    trim_binding_warning = trim_bind,
    regularisation_status = as.character(.margotrs_or(proj$regularisation_status, NA_character_)),
    degraded_exposure_laws = as.integer(length(proj$degraded_exposure_laws)),
    degraded_nuisance_laws = as.integer(length(proj$degraded_nuisance_laws))
  )
}

.margotrs_extract_survival_target <- function(x, proj, estimand, target_h) {
  paired <- identical(proj$estimation_mode, "survival_paired")
  if (estimand %in% c("rmtl", "rmst")) {
    lin <- proj[[estimand]]
    if (is.null(lin)) {
      stop(estimand, " is unavailable in this survival fit (requires contiguous horizons 1..max_h",
           if (identical(estimand, "rmst")) " and no competing events" else "", ")", call. = FALSE)
    }
    unavail <- if (length(lin$interval_unavailable_reasons) > 0L) {
      as.character(unlist(lin$interval_unavailable_reasons))
    } else character(0)
    return(list(
      paired = paired,
      shifted = if (paired) lin$shifted else NULL,
      natural = if (paired) lin$natural else NULL,
      contrast = if (paired) lin$contrast else NULL,
      policy = if (!paired) lin$policy else NULL,
      unavail = unavail,
      reflect = FALSE
    ))
  }
  hrs <- proj$horizon_results
  match_idx <- which(vapply(hrs, function(hr) as.integer(hr$horizon) == target_h, logical(1)))
  if (!length(match_idx)) {
    stop("report.json on disk no longer contains horizon ", target_h, call. = FALSE)
  }
  hr <- hrs[[match_idx[[1L]]]]
  unavail <- if (length(hr$interval_unavailable_reasons) > 0L) {
    as.character(unlist(hr$interval_unavailable_reasons))
  } else character(0)
  list(
    paired = paired,
    shifted = if (paired) hr$shifted_ci else NULL,
    natural = if (paired) hr$natural_ci else NULL,
    contrast = if (paired) hr$contrast_ci else NULL,
    policy = if (!paired) hr$policy_ci else NULL,
    unavail = unavail,
    reflect = estimand %in% c("survival", "event_free")
  )
}

.margotrs_check_survival_cached_point <- function(x, estimand, target_h, arm_role, pt) {
  if (!is.finite(pt)) return(invisible(NULL))
  if (estimand %in% c("rmtl", "rmst")) {
    if (is.null(x$restricted_time)) return(invisible(NULL))
    row_nm <- switch(arm_role,
      shifted = paste0(estimand, "_shifted"),
      natural = paste0(estimand, "_reference"),
      policy = estimand
    )
    cached <- x$restricted_time[x$restricted_time$summary == row_nm, , drop = FALSE]
  } else {
    row_nm <- switch(arm_role,
      shifted = "cumulative_incidence_shifted",
      natural = "cumulative_incidence_reference",
      policy = "cumulative_incidence"
    )
    cached <- x$estimates[x$estimates$horizon == target_h & x$estimates$estimand == row_nm, , drop = FALSE]
  }
  if (nrow(cached) == 1L && is.finite(cached$estimate[[1L]])) {
    exp_pt <- cached$estimate[[1L]]
    if (abs(pt - exp_pt) > 1e-10 * max(1, abs(exp_pt))) {
      stop("report.json on disk no longer matches this survival fit (estimate changed)", call. = FALSE)
    }
  }
  invisible(NULL)
}

.margotrs_survival_policy_def <- function(fit, proj, arm_key) {
  # Prefer canonical data-independent manifest policy definitions; legacy survival
  # manifests without canonical definitions return NA so cross-version checks do not
  # falsely reject identical policies.
  if (identical(arm_key, "natural")) {
    md <- fit$metadata$reference_definition
  } else {
    md <- fit$metadata$policy_definition
  }
  if (!is.null(md) && length(md) == 1L && !is.na(md) && nzchar(as.character(md))) {
    return(as.character(md))
  }
  NA_character_
}

#' @rdname margotrs_scores
#' @export
margotrs_scores.margotrs_lmtp_survival_fit <- function(
  x,
  estimand = c("cumulative_incidence", "survival", "event_free", "rmtl", "rmst"),
  horizon = NULL,
  arm = NULL,
  ref = NULL,
  allow_degraded = FALSE,
  allow_trimmed = FALSE,
  bin = NULL,
  ...
) {
  .margotrs_reject_dots(...)
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  estimand <- match.arg(estimand)
  if (identical(estimand, "survival") && isTRUE(x$has_competing)) {
    stop("survival is unavailable with competing events; use estimand = 'event_free', 'cumulative_incidence', or 'rmtl'",
         call. = FALSE)
  }
  if (identical(estimand, "rmst") && isTRUE(x$has_competing)) {
    stop("rmst is unavailable when competing events are declared; use estimand = 'rmtl'", call. = FALSE)
  }
  is_linear <- estimand %in% c("rmtl", "rmst")
  if (is_linear) {
    if (!is.null(horizon)) {
      stop("horizon applies only to cumulative_incidence, survival, or event_free; omit horizon for ", estimand,
           call. = FALSE)
    }
    target_h <- NA_integer_
  } else {
    if (is.null(horizon)) {
      target_h <- max(x$horizons)
    } else {
      if (length(horizon) != 1L || !.margotrs_integer_levels(horizon)) {
        stop("horizon must be a single finite integer", call. = FALSE)
      }
      target_h <- as.integer(horizon)
    }
    if (!target_h %in% x$horizons) stop("horizon ", target_h, " not present in survival fit", call. = FALSE)
  }
  if (!is.null(ref) && is.character(ref) && length(ref) == 1L) ref <- margotrs_read(ref, bin = bin)
  if (!is.null(ref) && !inherits(ref, "margotrs_lmtp_survival_fit")) {
    stop("ref must be NULL, a margotrs_lmtp_survival_fit object, or a saved survival output directory", call. = FALSE)
  }
  if (!is.null(arm) && !is.null(ref)) {
    stop("arm cannot be combined with ref", call. = FALSE)
  }

  paired_x <- identical(x$estimation_mode, "survival_paired")
  outcome_label <- if (is_linear) estimand else sprintf("%s_h%d", estimand, target_h)
  outcome_kind <- if (is_linear) "continuous" else "binary"
  pol_name <- as.character(.margotrs_or(x$metadata$policy, if (paired_x) "shift" else "policy"))
  ref_name <- as.character(.margotrs_or(x$metadata$reference, if (paired_x) "natural" else NA_character_))

  mk_imeta <- function(ld, unavail, proj) {
    eng_status <- if (length(unavail) > 0L) {
      "unavailable"
    } else if (isTRUE(ld$trim_binding_warning) || identical(proj$interval_status, "approximate_binding_trim")) {
      "approximate_binding_trim"
    } else {
      as.character(.margotrs_or(proj$interval_status, "nominal"))
    }
    list(
      trim = ld$trim, trim_scope = ld$trim_scope,
      trim_binding_warning = ld$trim_binding_warning,
      regularisation_status = ld$regularisation_status,
      engine_interval_status = eng_status,
      interval_unavailable_reasons = unavail,
      degraded_exposure_laws = ld$degraded_exposure_laws,
      degraded_nuisance_laws = ld$degraded_nuisance_laws
    )
  }

  # Single-arm mode
  if ((!paired_x && is.null(ref)) || !is.null(arm)) {
    if (is.null(arm)) arm <- "policy"
    if (!is.character(arm) || length(arm) != 1L || is.na(arm)) {
      stop("arm must be a single character label", call. = FALSE)
    }
    if (paired_x) {
      if (identical(arm, "shifted")) arm <- "shift"
      arm <- match.arg(arm, c("shift", "natural"))
    } else {
      arm <- match.arg(arm, "policy")
    }
    ld <- .margotrs_load_survival_score_payload(x, allow_degraded, bin)
    .margotrs_require_untrimmed(ld$trim, allow_trimmed, "extract")
    tgt <- .margotrs_extract_survival_target(x, ld$proj, estimand, target_h)
    arm_role <- if (identical(arm, "shift")) "shifted" else arm
    arm_est <- tgt[[arm_role]]
    if (is.null(arm_est)) stop("arm '", arm, "' missing from survival report", call. = FALSE)
    raw_pt <- .margotrs_scalar_num(arm_est$point)
    .margotrs_check_survival_cached_point(x, estimand, target_h, arm_role, raw_pt)
    sc <- .margotrs_extract_named_num(arm_est$augmented_outcome, paste0(outcome_label, ".", arm, ".augmented_outcome"))
    vals <- if (isTRUE(tgt$reflect)) 1.0 - sc$value else sc$value
    pt <- if (isTRUE(tgt$reflect)) 1.0 - raw_pt else raw_pt
    se <- .margotrs_scalar_num(arm_est$standard_error)
    om <- .margotrs_extract_outer_membership(ld$proj$outer_membership, sc$id)
    pol_lbl <- if (identical(arm, "natural")) ref_name else pol_name
    pol_def <- .margotrs_survival_policy_def(x, ld$proj, arm)
    surv_meta <- list(
      estimand = estimand,
      horizon = if (is_linear) NA_integer_ else as.integer(target_h),
      horizons = if (is_linear) as.integer(unlist(ld$proj$horizons)) else NULL,
      interval_widths = if (is_linear) as.numeric(unlist(ld$proj$interval_widths)) else NULL,
      has_competing = isTRUE(x$has_competing)
    )
    imeta <- mk_imeta(ld, tgt$unavail, ld$proj)
    sig <- .margotrs_scalar_signature(list(
      report = ld$report, outcome = outcome_label, arm = arm,
      cohort_digest = ld$proj$cohort_digest, fold_digest = ld$proj$fold_digest,
      trim = imeta$trim, trim_scope = imeta$trim_scope
    ))
    return(.margotrs_new_scores(
      outcome_label, outcome_kind, "policy_mean", pol_lbl, NA_character_, arm,
      sc$id, vals, NULL, NULL, om,
      as.character(ld$proj$sampling_unit), as.integer(ld$proj$independent_units),
      pt, se, "engine", pt, se, NA_real_, NA_real_,
      imeta, FALSE, as.character(ld$proj$cohort_digest), as.character(ld$proj$fold_digest),
      ld$cohort_design_digest, ld$report, NA_character_, sig,
      policy_definition = pol_def, reference_definition = NA_character_,
      survival_meta = surv_meta
    ))
  }

  # Paired stored contrast vs cross-fit survival contrast
  la <- .margotrs_load_survival_score_payload(x, allow_degraded, bin)
  pa <- la$proj
  ta <- .margotrs_extract_survival_target(x, pa, estimand, target_h)
  if (is.null(ref)) {
    .margotrs_require_untrimmed(la$trim, allow_trimmed, "extract")
    raw_pol_pt <- .margotrs_scalar_num(ta$shifted$point)
    raw_ref_pt <- .margotrs_scalar_num(ta$natural$point)
    .margotrs_check_survival_cached_point(x, estimand, target_h, "shifted", raw_pol_pt)
    .margotrs_check_survival_cached_point(x, estimand, target_h, "natural", raw_ref_pt)
    sb <- .margotrs_extract_named_num(ta$natural$augmented_outcome, paste0(outcome_label, ".natural.augmented_outcome"))
    sa <- .margotrs_extract_named_num(ta$shifted$augmented_outcome, paste0(outcome_label, ".shifted.augmented_outcome"))
    if (!identical(sb$id, sa$id)) stop("natural and shifted augmented_outcome participant identifiers do not match", call. = FALSE)
    raw_diff <- sa$value - sb$value
    if (!is.null(ta$contrast$augmented_outcome) && length(ta$contrast$augmented_outcome) > 0L) {
      con <- .margotrs_extract_named_num(ta$contrast$augmented_outcome, paste0(outcome_label, ".contrast.augmented_outcome"))
      if (!identical(con$id, sa$id)) stop("contrast augmented_outcome participant identifiers do not match arm scores", call. = FALSE)
      if (max(abs(con$value - raw_diff)) > 1e-12 * max(1, max(abs(raw_diff)), max(abs(con$value)))) {
        stop("stored contrast augmented_outcome disagrees with shifted - natural arm scores", call. = FALSE)
      }
    }
    ctrl <- if (isTRUE(ta$reflect)) 1.0 - sb$value else sb$value
    trt <- if (isTRUE(ta$reflect)) 1.0 - sa$value else sa$value
    diff_score <- trt - ctrl
    om <- .margotrs_extract_outer_membership(pa$outer_membership, sa$id)
    imeta <- mk_imeta(la, ta$unavail, pa)
    raw_con_pt <- .margotrs_scalar_num(ta$contrast$point)
    marg_pt <- if (isTRUE(ta$reflect)) -raw_con_pt else raw_con_pt
    marg_se <- .margotrs_scalar_num(ta$contrast$standard_error)
    marg_src <- "engine"
    pol_pt <- if (isTRUE(ta$reflect)) 1.0 - raw_pol_pt else raw_pol_pt
    ref_pt <- if (isTRUE(ta$reflect)) 1.0 - raw_ref_pt else raw_ref_pt
    pol_se <- .margotrs_scalar_num(ta$shifted$standard_error)
    ref_se <- .margotrs_scalar_num(ta$natural$standard_error)
    ref_lbl <- ref_name; ref_rep <- la$report; dd <- la$cohort_design_digest
    pol_def <- .margotrs_survival_policy_def(x, pa, "shift")
    ref_def <- .margotrs_survival_policy_def(x, pa, "natural")
  } else {
    if (!identical(isTRUE(x$has_competing), isTRUE(ref$has_competing))) {
      stop("cannot contrast survival scores with mismatched competing-event declarations", call. = FALSE)
    }
    if (!is_linear && !target_h %in% ref$horizons) {
      stop("horizon ", target_h, " not present in reference survival fit", call. = FALSE)
    }
    lb <- .margotrs_load_survival_score_payload(ref, allow_degraded, bin)
    pb <- lb$proj
    if (!identical(as.character(pa$cohort_digest), as.character(pb$cohort_digest)) ||
        !identical(as.character(pa$fold_digest), as.character(pb$fold_digest)) ||
        !identical(as.character(pa$sampling_unit), as.character(pb$sampling_unit)) ||
        !identical(as.integer(pa$independent_units), as.integer(pb$independent_units)) ||
        !identical(la$trim, lb$trim) || !identical(la$trim_scope, lb$trim_scope)) {
      stop("cannot contrast survival scores from different cohorts, folds, sampling units, or trim settings",
           call. = FALSE)
    }
    if (is_linear && (!identical(as.integer(unlist(pa$horizons)), as.integer(unlist(pb$horizons))) ||
                      !identical(as.numeric(unlist(pa$interval_widths)), as.numeric(unlist(pb$interval_widths))))) {
      stop("cannot contrast restricted-time survival scores with different horizons or interval_widths", call. = FALSE)
    }
    if (!is.na(la$cohort_design_digest) && !is.na(lb$cohort_design_digest) &&
        !identical(la$cohort_design_digest, lb$cohort_design_digest)) {
      stop("cannot contrast survival scores with mismatched cohort weight/cluster designs", call. = FALSE)
    }
    .margotrs_require_untrimmed(la$trim, allow_trimmed, "extract")
    tb <- .margotrs_extract_survival_target(ref, pb, estimand, target_h)
    arm_a_role <- if (paired_x) "shifted" else "policy"
    arm_b_role <- if (identical(pb$estimation_mode, "survival_paired")) "shifted" else "policy"
    raw_pol_pt <- .margotrs_scalar_num(ta[[arm_a_role]]$point)
    raw_ref_pt <- .margotrs_scalar_num(tb[[arm_b_role]]$point)
    .margotrs_check_survival_cached_point(x, estimand, target_h, arm_a_role, raw_pol_pt)
    .margotrs_check_survival_cached_point(ref, estimand, target_h, arm_b_role, raw_ref_pt)
    sa <- .margotrs_extract_named_num(ta[[arm_a_role]]$augmented_outcome, paste0(outcome_label, ".", arm_a_role, ".augmented_outcome"))
    sb <- .margotrs_extract_named_num(tb[[arm_b_role]]$augmented_outcome, paste0(outcome_label, ".", arm_b_role, ".augmented_outcome"))
    if (!identical(sa$id, sb$id)) stop("participant identifiers do not match between policy and reference survival scores", call. = FALSE)
    oma <- .margotrs_extract_outer_membership(pa$outer_membership, sa$id)
    omb <- .margotrs_extract_outer_membership(pb$outer_membership, sb$id)
    if (!is.null(oma) && !is.null(omb) && !identical(oma, omb)) {
      stop("outer_membership fold assignments do not match between policy and reference survival fits", call. = FALSE)
    }
    om <- if (!is.null(oma)) oma else omb
    unavail <- unique(c(ta$unavail, tb$unavail))
    trim_bind <- isTRUE(la$trim_binding_warning) || isTRUE(lb$trim_binding_warning)
    eng_status <- if (length(unavail) > 0L || identical(pa$interval_status, "unavailable") ||
                      identical(pb$interval_status, "unavailable")) {
      "unavailable"
    } else if (trim_bind || identical(pa$interval_status, "approximate_binding_trim") ||
               identical(pb$interval_status, "approximate_binding_trim")) {
      "approximate_binding_trim"
    } else "nominal"
    imeta <- list(
      trim = la$trim, trim_scope = la$trim_scope, trim_binding_warning = trim_bind,
      regularisation_status = la$regularisation_status, engine_interval_status = eng_status,
      interval_unavailable_reasons = unavail,
      degraded_exposure_laws = la$degraded_exposure_laws + lb$degraded_exposure_laws,
      degraded_nuisance_laws = la$degraded_nuisance_laws + lb$degraded_nuisance_laws
    )
    ctrl <- if (isTRUE(tb$reflect)) 1.0 - sb$value else sb$value
    trt <- if (isTRUE(ta$reflect)) 1.0 - sa$value else sa$value
    diff_score <- trt - ctrl
    pol_pt <- if (isTRUE(ta$reflect)) 1.0 - raw_pol_pt else raw_pol_pt
    ref_pt <- if (isTRUE(tb$reflect)) 1.0 - raw_ref_pt else raw_ref_pt
    pol_se <- .margotrs_scalar_num(ta[[arm_a_role]]$standard_error)
    ref_se <- .margotrs_scalar_num(tb[[arm_b_role]]$standard_error)
    marg_pt <- if (is.finite(pol_pt) && is.finite(ref_pt)) pol_pt - ref_pt else NA_real_
    marg_se <- NA_real_
    marg_src <- "reconstructed_from_arms"
    ref_lbl <- as.character(.margotrs_or(ref$metadata$policy, "reference"))
    ref_rep <- lb$report
    dd <- if (!is.na(la$cohort_design_digest)) la$cohort_design_digest else lb$cohort_design_digest
    arm_a_key <- if (paired_x) "shift" else "policy"
    arm_b_key <- if (identical(pb$estimation_mode, "survival_paired")) "shift" else "policy"
    pol_def <- .margotrs_survival_policy_def(x, pa, arm_a_key)
    ref_def <- .margotrs_survival_policy_def(ref, pb, arm_b_key)
  }

  surv_meta <- list(
    estimand = estimand,
    horizon = if (is_linear) NA_integer_ else as.integer(target_h),
    horizons = if (is_linear) as.integer(unlist(pa$horizons)) else NULL,
    interval_widths = if (is_linear) as.numeric(unlist(pa$interval_widths)) else NULL,
    has_competing = isTRUE(x$has_competing)
  )
  action_mat <- cbind(control = ctrl, treated = trt)
  rownames(action_mat) <- sa$id
  sig <- .margotrs_scalar_signature(list(
    report = la$report, reference_report = ref_rep, outcome = outcome_label,
    policy = pol_name, reference = ref_lbl,
    cohort_digest = pa$cohort_digest, fold_digest = pa$fold_digest,
    trim = imeta$trim, trim_scope = imeta$trim_scope
  ))
  .margotrs_new_scores(
    outcome_label, outcome_kind, "difference", pol_name, ref_lbl, NA_character_,
    sa$id, diff_score, action_mat, c(control = ref_lbl, treated = pol_name), om,
    as.character(pa$sampling_unit), as.integer(pa$independent_units),
    marg_pt, marg_se, marg_src, pol_pt, pol_se, ref_pt, ref_se,
    imeta, FALSE, as.character(pa$cohort_digest), as.character(pa$fold_digest),
    dd, la$report, ref_rep, sig,
    policy_definition = pol_def, reference_definition = ref_def,
    survival_meta = surv_meta
  )
}

#' @rdname margotrs_scores
#' @export
margotrs_scores.margotrs_fit <- function(
  x, outcome, policy = NULL, reference = NULL, ref = NULL, arm = NULL,
  allow_partial = FALSE, allow_degraded = FALSE, allow_trimmed = FALSE,
  bin = NULL, ...
) {
  .margotrs_reject_dots(...)
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  if (missing(outcome) || !is.character(outcome) || length(outcome) != 1L || is.na(outcome) || !nzchar(outcome)) {
    stop("supply a single outcome name", call. = FALSE)
  }
  if (!is.null(ref) && is.character(ref) && length(ref) == 1L) ref <- margotrs_read(ref, bin = bin)
  if (!is.null(ref) && inherits(ref, "margotrs_lmtp_survival_fit")) {
    stop("margotrs_scores() does not support discrete-time survival fits in ref", call. = FALSE)
  }
  if (!is.null(ref) && !inherits(ref, "margotrs_fit")) {
    stop("ref must be NULL, a margotrs_fit object, or a saved output directory", call. = FALSE)
  }
  if (!is.null(arm) && (!is.null(reference) || !is.null(ref))) {
    stop("arm cannot be combined with reference or ref", call. = FALSE)
  }

  single_arm_x <- identical(x$metadata$estimation_mode, "single_arm")
  stored_ref <- x$metadata$reference
  if (!single_arm_x && !is.null(policy) && is.null(ref) && is.null(reference) &&
      (is.null(arm) || identical(arm, "natural")) &&
      identical(policy, stored_ref) && !policy %in% names(x$paths$policies)) {
    arm <- "natural"
    policy <- .margotrs_pick_ref_policy(x, outcome)
  }
  if (is.null(policy)) {
    if (length(x$paths$policies) == 1L) {
      policy <- names(x$paths$policies)[[1L]]
    } else if (identical(arm, "natural") && !single_arm_x) {
      policy <- .margotrs_pick_ref_policy(x, outcome)
    } else {
      stop("supply policy from: ", paste(names(x$paths$policies), collapse = ", "), call. = FALSE)
    }
  }
  if (!is.character(policy) || length(policy) != 1L || !policy %in% names(x$paths$policies)) {
    stop("unknown policy '", policy, "'; available: ", paste(names(x$paths$policies), collapse = ", "), call. = FALSE)
  }

  # Single-arm mode
  if ((single_arm_x && is.null(ref) && is.null(reference)) || !is.null(arm)) {
    if (is.null(arm)) arm <- "policy"
    arm <- match.arg(arm, c("policy", "shift", "natural"))
    if (single_arm_x && arm != "policy") stop("single-arm fits only have arm = 'policy'", call. = FALSE)
    if (!single_arm_x && arm == "policy") stop("paired fits use arm = 'shift' or 'natural'", call. = FALSE)
    ld <- .margotrs_load_outcome_score_payload(x, outcome, policy, allow_partial, allow_degraded, bin)
    .margotrs_require_untrimmed(ld$imeta$trim, allow_trimmed, "extract")
    fit <- ld$fit
    pol_label <- if (identical(arm, "natural")) as.character(stored_ref) else policy
    arm_est <- fit[[arm]]
    if (is.null(arm_est)) stop("arm '", arm, "' missing from report", call. = FALSE)
    .margotrs_check_cached_point(x, outcome, pol_label, arm_est$point)
    sc <- .margotrs_extract_named_num(arm_est$augmented_outcome, paste0(arm, ".augmented_outcome"))
    om <- .margotrs_extract_outer_membership(fit$outer_membership, sc$id)
    pt <- .margotrs_scalar_num(arm_est$point)
    se <- .margotrs_scalar_num(arm_est$standard_error)
    sig <- .margotrs_scalar_signature(list(report = ld$report, outcome = outcome, arm = arm,
                                           cohort_digest = fit$cohort_digest, fold_digest = fit$fold_digest,
                                           trim = ld$imeta$trim, trim_scope = ld$imeta$trim_scope))
    pol_def <- if (identical(arm, "natural")) {
      as.character(.margotrs_or(x$metadata$reference_definition, NA_character_))
    } else {
      as.character(.margotrs_or(x$metadata$policy_definitions[[policy]], NA_character_))
    }
    return(.margotrs_new_scores(
      outcome, as.character(.margotrs_or(fit$config$outcome_kind, "continuous")),
      "policy_mean", pol_label, NA_character_, arm,
      sc$id, sc$value, NULL, NULL, om,
      as.character(fit$sampling_unit), as.integer(fit$independent_units),
      pt, se, "engine", pt, se, NA_real_, NA_real_,
      ld$imeta, ld$is_partial, as.character(fit$cohort_digest), as.character(fit$fold_digest),
      ld$cohort_design_digest, ld$report, NA_character_, sig,
      policy_definition = pol_def, reference_definition = NA_character_
    ))
  }

  # Two-arm contrast mode (stored pair vs within-fit / cross-fit)
  stored_pair <- is.null(ref) && !single_arm_x && (is.null(reference) || identical(reference, stored_ref))
  la <- .margotrs_load_outcome_score_payload(x, outcome, policy, allow_partial, allow_degraded, bin)
  fa <- la$fit
  if (stored_pair) {
    .margotrs_require_untrimmed(la$imeta$trim, allow_trimmed, "extract")
    ref_label <- as.character(stored_ref)
    .margotrs_check_cached_point(x, outcome, policy, fa$shift$point)
    .margotrs_check_cached_point(x, outcome, ref_label, fa$natural$point)
    sb <- .margotrs_extract_named_num(fa$natural$augmented_outcome, "natural.augmented_outcome")
    sa <- .margotrs_extract_named_num(fa$shift$augmented_outcome, "shift.augmented_outcome")
    if (!identical(sb$id, sa$id)) stop("natural and shift augmented_outcome participant identifiers do not match", call. = FALSE)
    diff_score <- sa$value - sb$value
    if (!is.null(fa$contrast$augmented_outcome) && length(fa$contrast$augmented_outcome) > 0L) {
      con <- .margotrs_extract_named_num(fa$contrast$augmented_outcome, "contrast.augmented_outcome")
      if (!identical(con$id, sa$id)) stop("contrast.augmented_outcome participant identifiers do not match arm scores", call. = FALSE)
      if (max(abs(con$value - diff_score)) > 1e-12 * max(1, max(abs(diff_score)), max(abs(con$value)))) {
        stop("stored contrast.augmented_outcome disagrees with shift - natural arm scores", call. = FALSE)
      }
    }
    om <- .margotrs_extract_outer_membership(fa$outer_membership, sa$id)
    imeta <- la$imeta
    marg_pt <- .margotrs_scalar_num(fa$contrast$point)
    marg_se <- .margotrs_scalar_num(fa$contrast$standard_error)
    marg_src <- "engine"
    pol_pt <- .margotrs_scalar_num(fa$shift$point); pol_se <- .margotrs_scalar_num(fa$shift$standard_error)
    ref_pt <- .margotrs_scalar_num(fa$natural$point); ref_se <- .margotrs_scalar_num(fa$natural$standard_error)
    is_part <- la$is_partial; dd <- la$cohort_design_digest; ref_rep <- la$report
    pol_def <- as.character(.margotrs_or(x$metadata$policy_definitions[[policy]], NA_character_))
    ref_def <- as.character(.margotrs_or(x$metadata$reference_definition, NA_character_))
  } else {
    ref_obj <- if (is.null(ref)) x else ref
    single_arm_ref <- identical(ref_obj$metadata$estimation_mode, "single_arm")
    ref_stored_ref <- ref_obj$metadata$reference
    if (is.null(reference)) {
      if (length(ref_obj$metadata$policies) != 1L) {
        stop("supply reference policy name from: ", paste(ref_obj$metadata$policies, collapse = ", "), call. = FALSE)
      }
      ref_pol <- ref_obj$metadata$policies[[1L]]; ref_arm <- if (single_arm_ref) "policy" else "shift"; ref_label <- ref_pol
    } else {
      if (!is.character(reference) || length(reference) != 1L || is.na(reference)) {
        stop("reference must be a single policy name", call. = FALSE)
      }
      if (!single_arm_ref && identical(reference, ref_stored_ref) && !reference %in% ref_obj$metadata$policies) {
        ref_pol <- .margotrs_pick_ref_policy(ref_obj, outcome); ref_arm <- "natural"; ref_label <- as.character(ref_stored_ref)
      } else if (reference %in% ref_obj$metadata$policies) {
        ref_pol <- reference; ref_arm <- if (single_arm_ref) "policy" else "shift"; ref_label <- reference
      } else {
        stop("unknown reference policy '", reference, "'", call. = FALSE)
      }
    }
    arm_x <- if (single_arm_x) "policy" else "shift"
    lb <- .margotrs_load_outcome_score_payload(ref_obj, outcome, ref_pol, allow_partial, allow_degraded, bin)
    fb <- lb$fit; ia <- la$imeta; ib <- lb$imeta
    if (!identical(as.character(fa$cohort_digest), as.character(fb$cohort_digest)) ||
        !identical(as.character(fa$fold_digest), as.character(fb$fold_digest)) ||
        !identical(as.character(fa$sampling_unit), as.character(fb$sampling_unit)) ||
        !identical(as.integer(fa$independent_units), as.integer(fb$independent_units)) ||
        !identical(ia$trim, ib$trim) || !identical(ia$trim_scope, ib$trim_scope)) {
      stop("cannot contrast scores from different cohorts, folds, sampling units, or trim settings", call. = FALSE)
    }
    if (!identical(as.character(.margotrs_or(fa$config$outcome_kind, "continuous")),
                   as.character(.margotrs_or(fb$config$outcome_kind, "continuous")))) {
      stop("cannot contrast scores with different outcome_kind", call. = FALSE)
    }
    if (!is.na(la$cohort_design_digest) && !is.na(lb$cohort_design_digest) &&
        !identical(la$cohort_design_digest, lb$cohort_design_digest)) {
      stop("cannot contrast scores with mismatched cohort weight/cluster designs", call. = FALSE)
    }
    .margotrs_require_untrimmed(ia$trim, allow_trimmed, "extract")
    .margotrs_check_cached_point(x, outcome, policy, fa[[arm_x]]$point)
    .margotrs_check_cached_point(ref_obj, outcome, ref_label, fb[[ref_arm]]$point)
    sa <- .margotrs_extract_named_num(fa[[arm_x]]$augmented_outcome, paste0(arm_x, ".augmented_outcome"))
    sb <- .margotrs_extract_named_num(fb[[ref_arm]]$augmented_outcome, paste0(ref_arm, ".augmented_outcome"))
    if (!identical(sa$id, sb$id)) stop("participant identifiers do not match between policy and reference scores", call. = FALSE)
    oma <- .margotrs_extract_outer_membership(fa$outer_membership, sa$id)
    omb <- .margotrs_extract_outer_membership(fb$outer_membership, sb$id)
    if (!is.null(oma) && !is.null(omb) && !identical(oma, omb)) {
      stop("outer_membership fold assignments do not match between policy and reference fits", call. = FALSE)
    }
    om <- if (!is.null(oma)) oma else omb
    unavail <- unique(c(ia$interval_unavailable_reasons, ib$interval_unavailable_reasons))
    trim_bind <- isTRUE(ia$trim_binding_warning) || isTRUE(ib$trim_binding_warning)
    eng_status <- if (length(unavail) > 0L || identical(ia$engine_interval_status, "unavailable") ||
                      identical(ib$engine_interval_status, "unavailable")) {
      "unavailable"
    } else if (trim_bind || identical(ia$engine_interval_status, "approximate_binding_trim") ||
               identical(ib$engine_interval_status, "approximate_binding_trim")) {
      "approximate_binding_trim"
    } else "nominal"
    imeta <- list(
      trim = ia$trim, trim_scope = ia$trim_scope, trim_binding_warning = trim_bind,
      regularisation_status = ia$regularisation_status, engine_interval_status = eng_status,
      interval_unavailable_reasons = unavail,
      degraded_exposure_laws = as.integer(max(ia$degraded_exposure_laws, ib$degraded_exposure_laws)),
      degraded_nuisance_laws = as.integer(max(ia$degraded_nuisance_laws, ib$degraded_nuisance_laws))
    )
    diff_score <- sa$value - sb$value
    pol_pt <- .margotrs_scalar_num(fa[[arm_x]]$point); pol_se <- .margotrs_scalar_num(fa[[arm_x]]$standard_error)
    ref_pt <- .margotrs_scalar_num(fb[[ref_arm]]$point); ref_se <- .margotrs_scalar_num(fb[[ref_arm]]$standard_error)
    marg_pt <- pol_pt - ref_pt; marg_se <- NA_real_; marg_src <- "reconstructed_from_arms"
    is_part <- isTRUE(la$is_partial || lb$is_partial)
    dd <- if (!is.na(la$cohort_design_digest)) la$cohort_design_digest else lb$cohort_design_digest
    ref_rep <- lb$report
    pol_def <- as.character(.margotrs_or(x$metadata$policy_definitions[[policy]], NA_character_))
    ref_def <- if (identical(ref_arm, "natural")) {
      as.character(.margotrs_or(ref_obj$metadata$reference_definition, NA_character_))
    } else {
      as.character(.margotrs_or(ref_obj$metadata$policy_definitions[[ref_pol]], NA_character_))
    }
  }

  act <- cbind(control = sb$value, treated = sa$value)
  rownames(act) <- sa$id
  sig <- .margotrs_scalar_signature(list(
    report = la$report, reference_report = ref_rep, outcome = outcome,
    policy = policy, reference = ref_label,
    cohort_digest = fa$cohort_digest, fold_digest = fa$fold_digest,
    trim = imeta$trim, trim_scope = imeta$trim_scope
  ))
  .margotrs_new_scores(
    outcome, as.character(.margotrs_or(fa$config$outcome_kind, "continuous")),
    "difference", policy, ref_label, NA_character_,
    sa$id, diff_score, act, c(control = ref_label, treated = policy), om,
    as.character(fa$sampling_unit), as.integer(fa$independent_units),
    marg_pt, marg_se, marg_src, pol_pt, pol_se, ref_pt, ref_se,
    imeta, is_part, as.character(fa$cohort_digest), as.character(fa$fold_digest),
    dd, la$report, ref_rep, sig,
    policy_definition = pol_def, reference_definition = ref_def
  )
}

#' @export
print.margotrs_scores <- function(x, ...) {
  hdr <- if (identical(x$estimand, "policy_mean")) {
    paste0("margotrs participant scores (", x$policy, " / ", x$outcome, ", policy_mean)")
  } else {
    paste0("margotrs participant scores (", x$policy, " vs ", x$reference, " / ", x$outcome, ")")
  }
  cat(hdr, "\n", sep = "")
  cat("  n = ", length(x$id), "  units = ", x$independent_units, " (", x$sampling_unit, ")",
      "  trim = ", x$trim, " (", x$trim_scope, ")  engine_status = ", x$engine_interval_status, "\n", sep = "")
  cat("  marginal_point = ", format(x$marginal_point, digits = 6L),
      if (is.finite(x$marginal_se)) paste0("  marginal_se = ", format(x$marginal_se, digits = 6L)) else "",
      "  (", x$marginal_source, ")\n", sep = "")
  cat("  note: valid for prespecified baseline summaries; data-adaptive policy learning requires separate cluster-disjoint fits.\n")
  invisible(x)
}

# --- Shared internal resolver, column-subsetted alignment, reconciliation, and QR projection ---

.margotrs_resolve_scores_arg <- function(x, outcome, policy, reference, ref, arm,
                                         allow_partial, allow_degraded, allow_trimmed, bin) {
  if (inherits(x, "margotrs_scores")) {
    if (!is.null(outcome) && !identical(as.character(outcome), x$outcome)) stop("outcome does not match pre-extracted margotrs_scores ('", x$outcome, "')", call. = FALSE)
    if (!is.null(policy) && !identical(as.character(policy), x$policy)) stop("policy does not match pre-extracted margotrs_scores ('", x$policy, "')", call. = FALSE)
    if (!is.null(reference) && !identical(as.character(reference), x$reference)) stop("reference does not match pre-extracted margotrs_scores ('", x$reference, "')", call. = FALSE)
    if (!is.null(arm) && !identical(as.character(arm), x$arm)) stop("arm does not match pre-extracted margotrs_scores", call. = FALSE)
    if (!is.null(ref)) stop("ref cannot be supplied when x is already a margotrs_scores object", call. = FALSE)
    if (isTRUE(x$is_partial) && !allow_partial) stop("refusing scores from partial fit without allow_partial = TRUE", call. = FALSE)
    .margotrs_require_untrimmed(x$trim, allow_trimmed, "compute")
    if ((x$degraded_exposure_laws > 0L || x$degraded_nuisance_laws > 0L) && !allow_degraded) {
      stop("refusing scores from fit with degraded laws (set allow_degraded = TRUE to override)", call. = FALSE)
    }
    return(x)
  }
  if (is.character(x) && length(x) == 1L) x <- margotrs_read(x, bin = bin)
  if (inherits(x, "margotrs_lmtp_survival_fit")) {
    stop(
      "for discrete-time survival fits, extract scores first with margotrs_scores(fit, estimand = ..., horizon = ...) and pass the resulting margotrs_scores object",
      call. = FALSE
    )
  }
  if (!inherits(x, "margotrs_fit")) stop("x must be a margotrs_scores object, margotrs_fit object, or saved output directory", call. = FALSE)
  margotrs_scores(x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = arm,
                  allow_partial = allow_partial, allow_degraded = allow_degraded,
                  allow_trimmed = allow_trimmed, bin = bin)
}

.margotrs_check_conf_level <- function(conf_level) {
  if (!is.numeric(conf_level) || length(conf_level) != 1L || !is.null(dim(conf_level)) ||
      !is.finite(conf_level) || conf_level <= 0 || conf_level >= 1) {
    stop("conf_level must be a single finite number in (0, 1)", call. = FALSE)
  }
  conf_level
}

.margotrs_align_and_reconcile <- function(sc, data, id, weight, cluster, target_col = NULL,
                                          target_label = NULL, reconcile_arms = FALSE) {
  if (!is.data.frame(data) || !nrow(data)) stop("data must be a nonempty data.frame", call. = FALSE)
  .margotrs_col(data, id, "id")
  if (!is.null(target_col)) .margotrs_col(data, target_col, target_label)
  raw_ids <- .margotrs_format_ids(data[[id]], paste0("data$", id))
  if (identical(raw_ids, sc$id)) {
    idx <- NULL
  } else {
    if (anyDuplicated(raw_ids)) stop("duplicated participant identifiers in data$", id, call. = FALSE)
    idx <- match(sc$id, raw_ids)
    if (length(raw_ids) != length(sc$id) || anyNA(idx)) {
      stop("participant identifiers in data$", id, " must match the fitted cohort exactly (n = ",
           length(sc$id), ")", call. = FALSE)
    }
  }
  take <- function(vec) if (is.null(idx)) vec else vec[idx]

  target_vec <- if (is.null(target_col)) NULL else take(data[[target_col]])
  n_obs <- length(sc$id)
  if (is.null(weight)) {
    w <- rep(1.0, n_obs)
  } else {
    .margotrs_col(data, weight, "weight")
    w <- take(data[[weight]])
    if (!is.numeric(w) || !is.null(dim(w)) || any(!is.finite(w)) || any(w <= 0)) {
      stop("weight column '", weight, "' must contain strictly positive finite numeric values", call. = FALSE)
    }
    w <- as.numeric(w)
  }

  if (identical(sc$sampling_unit, "cluster")) {
    if (is.null(cluster)) stop("cluster column is required because the fitted report uses cluster sampling", call. = FALSE)
    .margotrs_col(data, cluster, "cluster")
    cl <- .margotrs_format_ids(take(data[[cluster]]), paste0("data$", cluster))
    u_cl <- unique(cl)
    cl_int <- match(cl, u_cl)
    n_units <- length(u_cl)
  } else if (!is.null(cluster)) {
    .margotrs_col(data, cluster, "cluster")
    cl <- .margotrs_format_ids(take(data[[cluster]]), paste0("data$", cluster))
    u_cl <- unique(cl)
    n_units <- length(u_cl)
    if (n_units != n_obs) {
      stop("report uses participant-level sampling, but supplied cluster column groups multiple participants", call. = FALSE)
    }
    cl_int <- seq_len(n_obs)
  } else {
    cl <- sc$id
    cl_int <- seq_len(n_obs)
    n_units <- n_obs
  }

  if (!is.na(sc$independent_units) && !identical(as.integer(n_units), as.integer(sc$independent_units))) {
    stop("distinct cluster count (", n_units, ") does not match report independent_units (", sc$independent_units, ")", call. = FALSE)
  }
  if (!is.null(sc$outer_membership) && identical(sc$sampling_unit, "cluster")) {
    first_fold <- integer(n_units)
    first_fold[cl_int] <- sc$outer_membership
    if (any(sc$outer_membership != first_fold[cl_int])) {
      stop("cluster column disagrees with report outer_membership (at least one cluster spans multiple outer folds)", call. = FALSE)
    }
  }

  input_verified <- "marginal_only"
  if (!is.null(sc$cohort_design_digest) && length(sc$cohort_design_digest) == 1L &&
      !is.na(sc$cohort_design_digest) && nzchar(sc$cohort_design_digest)) {
    got_digest <- .margotrs_cohort_design_digest(sc$id, w, if (identical(sc$sampling_unit, "cluster")) cl else NULL)
    if (!identical(got_digest, sc$cohort_design_digest)) {
      stop("participant-keyed weights or cluster membership do not match the fitted cohort design", call. = FALSE)
    }
    input_verified <- "design_digest"
  }

  # Normalise weights before scalar O(N) marginal reconciliation to prevent overflow
  w_scaled <- w / max(w)
  w_share <- w_scaled / sum(w_scaled)
  check_one <- function(y, expected_pt, expected_se, label) {
    got_pt <- sum(w_share * y)
    t_cl <- if (n_units == n_obs) {
      w_share * (y - got_pt)
    } else {
      drop(rowsum(w_share * (y - got_pt), cl_int, reorder = FALSE))
    }
    got_se <- if (n_units >= 2L) sqrt((n_units / (n_units - 1)) * sum(t_cl * t_cl)) else NA_real_
    pt_gap <- if (length(expected_pt) == 1L && is.finite(expected_pt)) abs(got_pt - expected_pt) else NA_real_
    if (length(expected_pt) == 1L && is.finite(expected_pt) && pt_gap > 1e-10 * max(1, abs(expected_pt))) {
      stop("reconciliation failed for ", label, " point estimate (score weighted mean = ",
           format(got_pt, digits = 12L), ", engine = ", format(expected_pt, digits = 12L),
           "); verify weight column and cohort alignment", call. = FALSE)
    }
    se_gap <- NA_real_
    if (length(expected_se) == 1L && is.finite(expected_se) && is.finite(got_se)) {
      se_gap <- abs(got_se - expected_se)
      if (se_gap > 1e-10 * max(1, abs(expected_se))) {
        stop("reconciliation failed for ", label, " standard error (cluster SE = ",
             format(got_se, digits = 12L), ", engine = ", format(expected_se, digits = 12L),
             "); verify weight and cluster columns", call. = FALSE)
      }
    }
    list(point = got_pt, se = got_se, point_gap = pt_gap, se_gap = se_gap, u_scaled = t_cl)
  }

  if ((identical(sc$marginal_source, "reconstructed_from_arms") || isTRUE(reconcile_arms)) &&
      !is.null(sc$action_scores)) {
    rec_pol <- check_one(sc$action_scores[, "treated"], sc$policy_point, sc$policy_se, "policy arm")
    rec_ref <- check_one(sc$action_scores[, "control"], sc$reference_point, sc$reference_se, "reference arm")
    rec_con <- check_one(sc$score, sc$marginal_point,
                         if (identical(sc$marginal_source, "reconstructed_from_arms")) NA_real_ else sc$marginal_se,
                         "marginal")
    pt_gaps <- c(rec_pol$point_gap, rec_ref$point_gap, rec_con$point_gap)
    se_gaps <- c(rec_pol$se_gap, rec_ref$se_gap, rec_con$se_gap)
    rec <- list(
      marginal_estimate = rec_con$point, marginal_se = rec_con$se,
      point_gap = if (any(is.finite(pt_gaps))) max(pt_gaps[is.finite(pt_gaps)]) else NA_real_,
      se_gap = if (any(is.finite(se_gaps))) max(se_gaps[is.finite(se_gaps)]) else NA_real_,
      policy_point_gap = rec_pol$point_gap, policy_se_gap = rec_pol$se_gap,
      reference_point_gap = rec_ref$point_gap, reference_se_gap = rec_ref$se_gap,
      marginal_source = sc$marginal_source, input_verified = input_verified
    )
    marg_u <- rec_con$u_scaled
  } else {
    rec_main <- check_one(sc$score, sc$marginal_point, sc$marginal_se, "marginal")
    rec <- list(
      marginal_estimate = rec_main$point, marginal_se = rec_main$se,
      point_gap = rec_main$point_gap, se_gap = rec_main$se_gap,
      marginal_source = sc$marginal_source, input_verified = input_verified
    )
    marg_u <- rec_main$u_scaled
  }

  list(target = target_vec, weight = w, w_share = w_share, cluster = cl_int,
       cluster_id = cl, n_clusters = as.integer(n_units),
       marginal_u_scaled = marg_u, reconciliation = rec)
}

# Single shared pivoted-QR cluster-sandwich projection kernel (Propositions 3 and 4)
.margotrs_cluster_project <- function(B, y, w, cl) {
  if (!is.matrix(B) || !is.numeric(B) || nrow(B) != length(y) || !ncol(B) || any(!is.finite(B))) {
    stop("basis matrix must be a nonempty finite numeric matrix aligned with scores", call. = FALSE)
  }
  w_max <- max(w)
  w <- (w / w_max) / sum(w / w_max)
  p <- ncol(B)
  sw <- sqrt(w)
  q <- qr(B * sw, tol = 1e-10)
  if (q$rank < p) stop("weighted design matrix is rank-deficient (rank ", q$rank, " < ", p, ")", call. = FALSE)
  R <- qr.R(q)[seq_len(p), seq_len(p), drop = FALSE]
  rc <- rcond(R)
  if (!is.finite(rc) || rc < 1e-10) {
    stop("weighted design matrix is numerically ill-conditioned (rcond = ", format(rc, digits = 3L), ")", call. = FALSE)
  }
  inv_piv <- order(q$pivot)
  coef <- as.numeric(backsolve(R, qr.qty(q, sw * y)[seq_len(p)])[inv_piv])
  names(coef) <- colnames(B)
  bread_piv <- tcrossprod(backsolve(R, diag(p)))
  bread <- 0.5 * (bread_piv[inv_piv, inv_piv, drop = FALSE] + t(bread_piv[inv_piv, inv_piv, drop = FALSE]))

  res <- y - drop(B %*% coef)
  y_scale <- max(abs(y))
  if (is.finite(y_scale) && y_scale > 0 && max(abs(res)) <= 1e-13 * y_scale) {
    res[] <- 0.0
  }
  T_mat <- rowsum(B * (w * res), cl, reorder = FALSE)
  g <- nrow(T_mat)
  U_scaled <- T_mat %*% bread
  vcov <- if (g >= 2L) {
    v <- (g / (g - 1)) * crossprod(U_scaled)
    0.5 * (v + t(v))
  } else {
    matrix(NA_real_, nrow = p, ncol = p)
  }
  dimnames(vcov) <- list(colnames(B), colnames(B))
  list(coef = coef, bread = bread, vcov = vcov, U_scaled = U_scaled, n_clusters = as.integer(g), condition_number = 1 / rc)
}

.margotrs_leverage_mat <- function(U_mat, n_active_vec) {
  m <- ncol(U_mat)
  max_s <- rep(NA_real_, m)
  top1_s <- rep(NA_real_, m)
  neff <- rep(NA_real_, m)
  n_rows <- nrow(U_mat)
  for (j in seq_len(m)) {
    na_j <- n_active_vec[[j]]
    if (is.na(na_j) || na_j < 2L) next
    u <- U_mat[, j]
    if (!length(u) || any(!is.finite(u))) next
    sc <- max(abs(u))
    if (!is.finite(sc) || sc <= 0) next
    s2 <- (u / sc)^2
    tot <- sum(s2)
    if (!is.finite(tot) || tot <= 0) next
    p <- s2 / tot
    k1 <- max(1L, min(n_rows, as.integer(ceiling(0.01 * na_j))))
    max_s[[j]] <- max(p)
    m_part <- n_rows - k1 + 1L
    top1_s[[j]] <- sum(sort(p, partial = m_part)[m_part:n_rows])
    neff[[j]] <- 1 / sum(p * p)
  }
  list(max_unit_variance_share = max_s, top_1pct_variance_share = top1_s, variance_n_eff = neff)
}

.margotrs_het_status_vec <- function(sc, min_cl_vec, base_available = TRUE, extrapolated = rep(FALSE, length(min_cl_vec))) {
  m <- length(min_cl_vec)
  status <- character(m)
  reasons <- rep(NA_character_, m)
  avail <- logical(m)
  eng_unavail <- identical(sc$engine_interval_status, "unavailable") || !isTRUE(base_available)
  base_reasons <- if (length(sc$interval_unavailable_reasons)) paste(unique(sc$interval_unavailable_reasons), collapse = "; ") else "engine_interval_unavailable"
  trimmed <- is.finite(sc$trim) && sc$trim < 1
  trim_st <- if (isTRUE(sc$trim_binding_warning) || identical(sc$engine_interval_status, "approximate_binding_trim")) {
    "approximate_binding_trim"
  } else "approximate_trimmed_scores"
  degraded <- sc$degraded_exposure_laws > 0L || sc$degraded_nuisance_laws > 0L
  for (j in seq_len(m)) {
    mc <- min_cl_vec[[j]]
    if (eng_unavail) {
      status[[j]] <- "unavailable"; reasons[[j]] <- base_reasons; avail[[j]] <- FALSE
    } else if (is.na(mc) || mc < 2L) {
      status[[j]] <- "unavailable"
      reasons[[j]] <- paste(unique(c(sc$interval_unavailable_reasons, "causal_interval_unavailable_too_few_units")), collapse = "; ")
      avail[[j]] <- FALSE
    } else if (degraded) {
      status[[j]] <- "approximate_degraded_laws"; avail[[j]] <- TRUE
    } else if (trimmed) {
      status[[j]] <- trim_st; avail[[j]] <- TRUE
    } else if (isTRUE(extrapolated[[j]])) {
      status[[j]] <- "approximate_extrapolation"; avail[[j]] <- TRUE
    } else if (mc < 30L) {
      status[[j]] <- "approximate_small_clusters"; avail[[j]] <- TRUE
    } else {
      status[[j]] <- "nominal_fitted_score"; avail[[j]] <- TRUE
    }
  }
  list(status = status, reasons = reasons, available = avail)
}

.margotrs_wald_vec <- function(est, U_mat, g_units, z, avail, omit_p_value = FALSE) {
  m <- ncol(U_mat)
  se <- rep(NA_real_, m)
  if (any(avail) && g_units >= 2L) {
    scale_g <- sqrt(g_units / (g_units - 1))
    for (j in which(avail)) {
      u <- U_mat[, j]
      mx <- max(abs(u))
      if (!is.finite(mx)) {
        se[[j]] <- NA_real_
      } else if (mx == 0) {
        se[[j]] <- 0.0
      } else {
        se[[j]] <- mx * scale_g * sqrt(sum((u / mx)^2))
      }
    }
  }
  zero_se <- avail & is.finite(se) & (se == 0 | (is.finite(est) & abs(est) > 0 & se <= 1e-13 * abs(est)))
  if (any(zero_se)) se[zero_se] <- 0.0
  eff_avail <- avail & is.finite(se) & se > 0
  ci_low <- ifelse(eff_avail, est - z * se, NA_real_)
  ci_high <- ifelse(eff_avail, est + z * se, NA_real_)
  if (isTRUE(omit_p_value)) {
    pval <- rep(NA_real_, length(est))
  } else {
    pval <- ifelse(eff_avail, 2 * stats::pnorm(abs(est) / se, lower.tail = FALSE), NA_real_)
  }
  list(se = unname(se), ci_low = unname(ci_low), ci_high = unname(ci_high),
       p_value = unname(pval), zero_se = unname(zero_se))
}

.margotrs_center_num <- function(x, mu) {
  d <- x - mu
  sc <- max(abs(x))
  if (is.finite(sc) && sc > 0 && max(abs(d)) <= 1e-13 * sc) d[] <- 0.0
  d
}

.margotrs_apply_zero_se <- function(st, w) {
  idx <- which(!is.na(w$zero_se) & w$zero_se)
  if (length(idx) > 0L) {
    st$available[idx] <- FALSE
    st$status[idx] <- "unavailable"
    for (j in idx) {
      cur <- st$reasons[[j]]
      st$reasons[[j]] <- if (is.na(cur) || !nzchar(cur)) {
        "zero_standard_error"
      } else if (grepl("zero_standard_error", cur, fixed = TRUE)) {
        cur
      } else {
        paste(cur, "zero_standard_error", sep = "; ")
      }
    }
  }
  st
}

.margotrs_bind_top_leverage <- function(parts) {
  if (!length(parts)) {
    return(data.frame(
      section = character(0), target = character(0), unit_id = character(0),
      variance_share = numeric(0), stringsAsFactors = FALSE
    ))
  }
  df <- do.call(rbind, parts)
  rownames(df) <- NULL
  df
}

.margotrs_top_leverage_units <- function(U_mat, cl_int, cluster_id, labels, section = NA_character_, top_n = 5L) {
  if (!is.matrix(U_mat) || !nrow(U_mat) || !ncol(U_mat)) return(.margotrs_bind_top_leverage(list()))
  u_map <- cluster_id[!duplicated(cl_int)]
  u_keys <- cl_int[!duplicated(cl_int)]
  rn <- rownames(U_mat)
  row_units <- if (!is.null(rn) && length(rn) == nrow(U_mat)) {
    u_map[match(as.integer(rn), u_keys)]
  } else {
    u_map[seq_len(nrow(U_mat))]
  }
  sec_vec <- if (length(section) == 1L) rep(as.character(section), ncol(U_mat)) else as.character(section)
  out <- list()
  for (j in seq_len(ncol(U_mat))) {
    u <- U_mat[, j]
    mx <- max(abs(u))
    if (!is.finite(mx) || mx == 0) next
    s2 <- (u / mx)^2
    tot <- sum(s2)
    if (!is.finite(tot) || tot <= 0) next
    sh <- s2 / tot
    ord <- order(sh, decreasing = TRUE)
    take <- ord[seq_len(min(as.integer(top_n), length(ord)))]
    take <- take[sh[take] > 0]
    if (length(take)) {
      out[[length(out) + 1L]] <- data.frame(
        section = rep(sec_vec[[j]], length(take)),
        target = rep(as.character(labels[[j]]), length(take)),
        unit_id = as.character(row_units[take]),
        variance_share = as.numeric(sh[take]),
        stringsAsFactors = FALSE
      )
    }
  }
  .margotrs_bind_top_leverage(out)
}

.margotrs_subgroup_omnibus_test <- function(coef, U_scaled, g_units, sc, n_cl_g, base_avail) {
  k <- length(coef)
  null_label <- if (identical(sc$estimand, "policy_mean")) "equal_subgroup_policy_means" else "equal_subgroup_effects"
  make_unavail <- function(reason) {
    list(null_hypothesis = null_label, statistic = NA_real_, df = NA_integer_,
         p_value = NA_real_, status = "unavailable", unavailable_reasons = reason)
  }
  min_cl <- if (length(n_cl_g)) min(n_cl_g) else 0L
  if (!base_avail || g_units < 2L || min_cl < 2L) {
    reasons <- unique(c(sc$interval_unavailable_reasons, if (min_cl < 2L) "causal_interval_unavailable_too_few_units"))
    return(make_unavail(if (length(reasons)) paste(reasons, collapse = "; ") else "engine_interval_unavailable"))
  }
  if (k < 2L) return(make_unavail("fewer_than_two_subgroups"))
  C_mat <- cbind(-1.0, diag(k - 1L))
  delta <- drop(C_mat %*% coef)
  # Form restriction influences directly to prevent catastrophic cancellation in C V C'
  U_c <- U_scaled %*% t(C_mat)
  u_scale <- max(abs(U_scaled))
  c_scale <- max(abs(coef))
  ref_scale <- max(if (is.finite(u_scale)) u_scale else 0.0, if (is.finite(c_scale)) c_scale else 0.0)
  for (j in seq_len(ncol(U_c))) {
    col_mx <- max(abs(U_c[, j]))
    if (!is.finite(col_mx) || (ref_scale > 0 && col_mx <= 1e-13 * ref_scale) || col_mx == 0) {
      return(make_unavail("singular_restriction_covariance"))
    }
  }
  V_c <- (g_units / (g_units - 1)) * crossprod(U_c)
  V_c <- 0.5 * (V_c + t(V_c))
  if (any(!is.finite(V_c))) return(make_unavail("non_finite_restriction_covariance"))
  eg <- eigen(V_c, symmetric = TRUE)
  if (any(!is.finite(eg$values)) || max(eg$values) <= 0 || min(eg$values) <= 1e-12 * max(eg$values)) {
    return(make_unavail("singular_restriction_covariance"))
  }
  stat <- sum((drop(crossprod(eg$vectors, delta))^2) / eg$values)
  df <- as.integer(k - 1L)
  st <- .margotrs_het_status_vec(sc, min_cl, base_available = base_avail)$status[[1L]]
  list(null_hypothesis = null_label, statistic = stat, df = df,
       p_value = stats::pchisq(stat, df = df, lower.tail = FALSE),
       status = st, unavailable_reasons = NA_character_)
}

.margotrs_fmt_pct <- function(conf_level) {
  paste0(format(100 * conf_level, trim = TRUE, digits = 6L, drop0trailing = TRUE), "%")
}

.margotrs_check_band_args <- function(band_draws, band_seed, conf_level = 0.95, check_tail = TRUE) {
  if (!is.numeric(band_seed) || length(band_seed) != 1L || !is.null(dim(band_seed)) ||
      !is.finite(band_seed) || abs(band_seed) > .Machine$integer.max ||
      band_seed != floor(band_seed)) {
    stop("band_seed must be a single finite 32-bit integer", call. = FALSE)
  }
  tail_p <- min(1.0 - conf_level, conf_level)
  if (is.null(band_draws)) {
    needed <- ceiling(50.0 / tail_p)
    if (!is.finite(needed) || needed > 1000000.0) {
      return(list(draws = 1000000L, seed = as.integer(band_seed), tail_fallback = TRUE))
    }
    return(list(draws = as.integer(max(10000.0, needed)), seed = as.integer(band_seed), tail_fallback = FALSE))
  }
  if (!is.numeric(band_draws) || length(band_draws) != 1L || !is.null(dim(band_draws)) ||
      !is.finite(band_draws) || band_draws < 100 || band_draws > 1000000 ||
      band_draws != floor(band_draws)) {
    stop("band_draws must be NULL or a single integer between 100 and 1000000", call. = FALSE)
  }
  if (isTRUE(check_tail) && band_draws * tail_p < 20.0 - 1e-12) {
    if (20.0 / tail_p > 1000000.0) {
      return(list(draws = as.integer(band_draws), seed = as.integer(band_seed), tail_fallback = TRUE))
    }
    stop("band_draws = ", as.integer(band_draws),
         " is too small to resolve the ", format(conf_level, digits = 6L),
         " simultaneous quantile (require band_draws * min(conf_level, 1 - conf_level) >= 20, i.e. at least ",
         as.integer(ceiling(20.0 / tail_p)), " draws)", call. = FALSE)
  }
  list(draws = as.integer(band_draws), seed = as.integer(band_seed), tail_fallback = FALSE)
}

# Private-state vectorized MRG32k3a Gaussian generator (exact 53-bit double arithmetic).
# Never reads or mutates .Random.seed, RNGkind(), or the C-level Box-Muller cache.
.margotrs_private_normal_rng <- function(seed_int, lanes = 1024L) {
  m1 <- 4294967087.0
  m2 <- 4294944443.0
  inv_m1 <- 1.0 / (m1 + 1.0)
  mix31 <- function(v) {
    m31 <- 2147483648.0
    vi <- as.integer(floor(v %% m31))
    vi <- bitwXor(vi, bitwShiftR(vi, 15L))
    vi <- as.integer((as.numeric(vi) * 668265.0) %% m31)
    vi <- bitwXor(vi, bitwShiftR(vi, 13L))
    vi <- as.integer((as.numeric(vi) * 747797.0) %% m31)
    vi <- bitwXor(vi, bitwShiftR(vi, 16L))
    as.numeric(vi)
  }
  lanes <- max(1L, as.integer(lanes))
  s_mag <- abs(as.numeric(seed_int))
  s_sign <- if (seed_int < 0L) 1073741827.0 else 0.0
  s_hash1 <- mix31(s_mag + s_sign + 1234567.0)
  s_hash2 <- mix31(s_hash1 * 265443.0 + s_mag + 9876543.0)
  idx <- as.numeric(seq_len(lanes))
  x1 <- (mix31(s_hash1 + mix31(idx * 104729.0 + s_hash2)) %% (m1 - 1.0)) + 1.0
  x2 <- (mix31(s_hash1 + mix31((idx + lanes) * 1299709.0 + s_hash2)) %% (m1 - 1.0)) + 1.0
  x3 <- (mix31(s_hash1 + mix31((idx + 2.0 * lanes) * 15485863.0 + s_hash2)) %% (m1 - 1.0)) + 1.0
  y1 <- (mix31(s_hash2 + mix31((idx + 3.0 * lanes) * 104729.0 + s_hash1)) %% (m2 - 1.0)) + 1.0
  y2 <- (mix31(s_hash2 + mix31((idx + 4.0 * lanes) * 1299709.0 + s_hash1)) %% (m2 - 1.0)) + 1.0
  y3 <- (mix31(s_hash2 + mix31((idx + 5.0 * lanes) * 15485863.0 + s_hash1)) %% (m2 - 1.0)) + 1.0
  for (w in 1:8) {
    nx <- (1403580.0 * x2 - 810728.0 * x3) %% m1
    x3 <- x2; x2 <- x1; x1 <- nx
    ny <- (527612.0 * y1 - 1370589.0 * y3) %% m2
    y3 <- y2; y2 <- y1; y1 <- ny
  }
  function(n) {
    steps <- as.integer(ceiling(n / lanes))
    out <- numeric(steps * lanes)
    pos <- 1L
    for (s in seq_len(steps)) {
      nx <- (1403580.0 * x2 - 810728.0 * x3) %% m1
      x3 <<- x2; x2 <<- x1; x1 <<- nx
      ny <- (527612.0 * y1 - 1370589.0 * y3) %% m2
      y3 <<- y2; y2 <<- y1; y1 <<- ny
      z <- (x1 - y1) %% m1
      out[pos:(pos + lanes - 1L)] <- ifelse(z > 0.0, z * inv_m1, m1 * inv_m1)
      pos <- pos + lanes
    }
    stats::qnorm(out[seq_len(n)])
  }
}

.margotrs_row_norms <- function(M) {
  nr <- nrow(M)
  out <- numeric(nr)
  for (i in seq_len(nr)) {
    v <- M[i, ]
    mx <- max(abs(v))
    if (!is.finite(mx)) {
      out[[i]] <- NA_real_
    } else if (mx == 0) {
      out[[i]] <- 0.0
    } else {
      out[[i]] <- mx * sqrt(sum((v / mx)^2))
    }
  }
  out
}

.margotrs_worst_status <- function(statuses) {
  if (!length(statuses)) return("unavailable")
  rank_map <- c(
    unavailable = 1L,
    approximate_degraded_laws = 2L,
    approximate_binding_trim = 3L,
    approximate_trimmed_scores = 4L,
    approximate_extrapolation = 5L,
    approximate_small_clusters = 6L,
    nominal_fitted_score = 7L
  )
  r <- rank_map[statuses]
  r[is.na(r)] <- 1L
  statuses[[which.min(r)]]
}

# Gaussian sup-t simultaneous confidence band over active reported coordinates
# (Montiel Olea & Plagborg-Moller 2019), bounded above by the exact Sidak
# critical value and below by the pointwise normal quantile. Factors base
# cluster influences via pivoted QR before row standardisation (zero M x M
# allocation for low-rank maps) and never mutates caller RNG state.
.margotrs_sup_t_band <- function(
  est, se, avail, statuses, conf_level, band_draws = NULL, band_seed = 1L,
  U_mat = NULL, U_base = NULL, A_mat = NULL, reasons = NULL
) {
  bargs_basic <- .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = FALSE)
  m_all <- length(est)
  alpha <- 1.0 - conf_level
  z <- stats::qnorm(alpha / 2.0, lower.tail = FALSE)
  band_low <- rep(NA_real_, m_all)
  band_high <- rep(NA_real_, m_all)

  # Never emit a false singleton [est, est] band for zero estimated SE
  zero_se <- avail & is.finite(se) & se == 0
  pos <- which(avail & is.finite(se) & se > 0)
  m <- length(pos)

  if (m == 0L) {
    unav_reason <- if (any(zero_se)) {
      "zero_standard_error"
    } else if (!is.null(reasons) && any(!is.na(reasons) & nzchar(reasons))) {
      paste(unique(reasons[!is.na(reasons) & nzchar(reasons)]), collapse = "; ")
    } else {
      "no_active_intervals"
    }
    return(list(
      band_low = band_low, band_high = band_high, crit_value = NA_real_,
      method = "sup_t_gaussian", draws = bargs_basic$draws, seed = bargs_basic$seed,
      conf_level = conf_level, n_active = 0L, rank = 0L,
      status = "unavailable", unavailable_reasons = unav_reason
    ))
  }

  band_st <- .margotrs_worst_status(statuses[pos])
  method_used <- "sup_t_gaussian"
  draws_used <- bargs_basic$draws

  if (m == 1L) {
    crit <- z
    rank_eff <- 1L
  } else {
    if (!is.null(U_base) && !is.null(A_mat)) {
      u_mx <- max(abs(U_base))
      U_sc <- if (is.finite(u_mx) && u_mx > 0) U_base / u_mx else U_base
      q_u <- qr(U_sc, LAPACK = TRUE)
      R_piv <- qr.R(q_u)
      R_u <- R_piv[, order(q_u$pivot), drop = FALSE]
      F_raw <- A_mat[pos, , drop = FALSE] %*% t(R_u)
    } else {
      U_pos <- U_mat[, pos, drop = FALSE]
      u_mx <- max(abs(U_pos))
      U_sc <- if (is.finite(u_mx) && u_mx > 0) U_pos / u_mx else U_pos
      q_u <- qr(U_sc, LAPACK = TRUE)
      R_piv <- qr.R(q_u)
      R_u <- R_piv[, order(q_u$pivot), drop = FALSE]
      F_raw <- t(R_u)
    }
    rn <- .margotrs_row_norms(F_raw)
    F_std <- F_raw / rn

    q_f <- qr(t(F_std), LAPACK = TRUE)
    R_f <- qr.R(q_f)
    d_len <- min(nrow(R_f), ncol(R_f))
    diag_f <- R_f[cbind(seq_len(d_len), seq_len(d_len))]
    max_d <- max(abs(diag_f))
    keep <- which(abs(diag_f) > 1e-6 * max_d)
    if (!length(keep)) keep <- 1L
    sgn <- ifelse(diag_f[keep] < 0, -1.0, 1.0)
    R_k <- R_f[keep, , drop = FALSE] * sgn
    F_mat <- t(R_k[, order(q_f$pivot), drop = FALSE])
    rn2 <- .margotrs_row_norms(F_mat)
    F_mat <- F_mat / rn2

    r <- ncol(F_mat)
    if (r == 1L) {
      crit <- z
      rank_eff <- 1L
    } else {
      # Exact Sidak upper bound for any m-variate unit-variance Gaussian maximum
      sidak_tail <- -expm1(log1p(-alpha) / m) / 2.0
      sidak_crit <- stats::qnorm(sidak_tail, lower.tail = FALSE)
      bargs <- .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = TRUE)
      draws_used <- bargs$draws
      rank_eff <- as.integer(r)

      if (isTRUE(bargs$tail_fallback)) {
        crit <- sidak_crit
        method_used <- "sidak_tail_fallback"
      } else {
        n_draws <- bargs$draws
        col_chunk <- 2000L
        row_chunk <- 256L
        draw_norm <- .margotrs_private_normal_rng(bargs$seed, lanes = min(r * col_chunk, 1024L))
        max_abs <- numeric(n_draws)
        done <- 0L
        while (done < n_draws) {
          b_cur <- min(col_chunk, n_draws - done)
          Xi <- matrix(draw_norm(r * b_cur), nrow = r, ncol = b_cur)
          cur_max <- numeric(b_cur)
          r_start <- 1L
          while (r_start <= m) {
            r_end <- min(r_start + row_chunk - 1L, m)
            Z_blk <- abs(F_mat[r_start:r_end, , drop = FALSE] %*% Xi)
            for (j in seq_len(nrow(Z_blk))) {
              zj <- Z_blk[j, ]
              gt <- zj > cur_max
              cur_max[gt] <- zj[gt]
            }
            r_start <- r_end + 1L
          }
          max_abs[(done + 1L):(done + b_cur)] <- cur_max
          done <- done + b_cur
        }
        q_hat <- unname(stats::quantile(max_abs, probs = conf_level, names = FALSE, type = 8L))
        crit <- min(sidak_crit, max(z, q_hat))
      }
    }
  }

  band_low[pos] <- est[pos] - crit * se[pos]
  band_high[pos] <- est[pos] + crit * se[pos]

  list(
    band_low = band_low, band_high = band_high, crit_value = crit,
    method = method_used, draws = draws_used, seed = bargs_basic$seed,
    conf_level = conf_level, n_active = as.integer(m), rank = as.integer(rank_eff),
    status = band_st, unavailable_reasons = NA_character_
  )
}

# Chunked cluster support count across columns of A_mat (p x m), bounding peak RAM
.margotrs_contributing_clusters_mat <- function(B, bread, w, cl, A_mat, block_size = 16L) {
  m <- ncol(A_mat)
  out <- integer(m)
  if (m == 0L) return(out)
  Bw <- B * w
  n_obs <- nrow(B)
  unclustered <- is.integer(cl) && length(cl) == n_obs && identical(cl, seq_len(n_obs))
  starts <- seq.int(1L, m, by = block_size)
  for (s in starts) {
    cols <- s:min(s + block_size - 1L, m)
    alpha <- abs(Bw %*% (bread %*% A_mat[, cols, drop = FALSE]))
    cw <- if (unclustered) alpha else rowsum(alpha, cl, reorder = FALSE)
    for (k in seq_along(cols)) {
      col_vals <- cw[, k]
      mx <- max(col_vals)
      if (is.finite(mx) && mx > 0) {
        out[[cols[[k]]]] <- as.integer(sum(col_vals > 1e-12 * mx))
      }
    }
  }
  out
}

.margotrs_resolve_subgroup_contrasts <- function(contrasts, levels_obs) {
  k <- length(levels_obs)
  if (identical(contrasts, "none") || is.null(contrasts)) {
    return(list(mat = matrix(numeric(0), nrow = 0L, ncol = k, dimnames = list(character(0), levels_obs)),
                pair_a = character(0), pair_b = character(0)))
  }
  if (identical(contrasts, "pairwise")) {
    rows <- list(); nms <- character(0); pa <- character(0); pb <- character(0)
    for (i in seq_len(k - 1L)) {
      for (j in seq.int(i + 1L, k)) {
        v <- numeric(k); v[[j]] <- 1; v[[i]] <- -1
        rows[[length(rows) + 1L]] <- v
        nms <- c(nms, paste0(levels_obs[[j]], " - ", levels_obs[[i]]))
        pa <- c(pa, levels_obs[[j]]); pb <- c(pb, levels_obs[[i]])
      }
    }
    mat <- do.call(rbind, rows); dimnames(mat) <- list(nms, levels_obs)
    return(list(mat = mat, pair_a = pa, pair_b = pb))
  }
  if (is.list(contrasts) && !is.data.frame(contrasts)) {
    if (!length(contrasts)) {
      return(list(mat = matrix(numeric(0), nrow = 0L, ncol = k, dimnames = list(character(0), levels_obs)),
                  pair_a = character(0), pair_b = character(0)))
    }
    rows <- vector("list", length(contrasts))
    nms <- names(contrasts); if (is.null(nms)) nms <- character(length(contrasts))
    pa <- character(length(contrasts)); pb <- character(length(contrasts))
    for (idx in seq_along(contrasts)) {
      pr <- contrasts[[idx]]
      if (!is.character(pr) || length(pr) != 2L || anyNA(pr) || any(!pr %in% levels_obs) || identical(pr[[1L]], pr[[2L]])) {
        stop("each contrast pair must name two distinct observed group levels", call. = FALSE)
      }
      v <- numeric(k); names(v) <- levels_obs
      v[[pr[[1L]]]] <- 1; v[[pr[[2L]]]] <- -1
      rows[[idx]] <- unname(v); pa[[idx]] <- pr[[1L]]; pb[[idx]] <- pr[[2L]]
      if (!nzchar(nms[[idx]])) nms[[idx]] <- paste0(pr[[1L]], " - ", pr[[2L]])
    }
    mat <- do.call(rbind, rows); dimnames(mat) <- list(nms, levels_obs)
    return(list(mat = mat, pair_a = pa, pair_b = pb))
  }
  if (is.matrix(contrasts) && is.numeric(contrasts)) {
    if (ncol(contrasts) != k || any(!is.finite(contrasts))) {
      stop("contrast matrix must be finite numeric with one column per observed group level", call. = FALSE)
    }
    if (!is.null(colnames(contrasts))) {
      if (!setequal(colnames(contrasts), levels_obs)) stop("contrast matrix column names must match observed group levels exactly", call. = FALSE)
      contrasts <- contrasts[, levels_obs, drop = FALSE]
    } else colnames(contrasts) <- levels_obs
    if (is.null(rownames(contrasts)) || any(!nzchar(rownames(contrasts)))) {
      rownames(contrasts) <- paste0("contrast_", seq_len(nrow(contrasts)))
    }
    pa <- rep(NA_character_, nrow(contrasts)); pb <- rep(NA_character_, nrow(contrasts))
    for (r in seq_len(nrow(contrasts))) {
      nz <- which(contrasts[r, ] != 0)
      if (length(nz) == 2L && identical(sort(unname(contrasts[r, nz])), c(-1, 1))) {
        pa[[r]] <- levels_obs[[nz[contrasts[r, nz] == 1]]]
        pb[[r]] <- levels_obs[[nz[contrasts[r, nz] == -1]]]
      }
    }
    return(list(mat = contrasts, pair_a = pa, pair_b = pb))
  }
  stop("contrasts must be 'pairwise', 'none', a list of group pairs, or a numeric contrast matrix", call. = FALSE)
}

#' Estimate prespecified baseline subgroup effects and contrasts
#'
#' Computes weighted subgroup policy effects (or single-arm policy means) and
#' joint cluster-robust standard errors from participant-level augmented scores
#' under Proposition 3 of the baseline heterogeneity foundations note.
#'
#' Verifies participant-keyed `(id, weight, cluster)` agreement when recorded
#' in the fit manifest and always reconciles the full cohort's weighted score
#' mean and intercept-only cluster standard error against the engine's stored
#' marginal results. Two groups may share clusters; the joint cluster
#' covariance uses all independent clusters so between-group contrasts account
#' for within-cluster correlation. Intervals are pointwise asymptotic
#' fitted-score sandwich intervals (`"nominal_fitted_score"`) requiring
#' independent clusters, adequate local support, and negligible first-order
#' fitted-nuisance error in every subgroup.
#'
#' @param x A `"margotrs_scores"` object, `"margotrs_fit"` object, or saved
#'   output directory.
#' @param data `data.frame` containing the baseline cohort columns (`id`,
#'   `group`, and optional `weight` and `cluster`). Must match the fitted
#'   cohort's participant IDs exactly.
#' @param group Single column name of the prespecified baseline subgroup
#'   variable in `data`.
#' @param id Single column name of participant identifiers in `data`
#'   (default `"id"`).
#' @param weight Optional single column name of strictly positive finite
#'   baseline weights in `data` (applied once).
#' @param cluster Optional single column name of independent sampling clusters
#'   in `data` (required when the fitted report uses cluster sampling).
#' @param contrasts `"pairwise"` (default), `"none"`, a list of length-2
#'   character vectors `c(group_a, group_b)` computing `group_a - group_b`, or
#'   a numeric contrast matrix with one column per observed group level.
#' @param na_action `"fail"` (default) refuses missing `group` values;
#'   `"stratum"` retains missing-group participants as an explicit `"(missing)"`
#'   stratum so the full-cohort cluster count and marginal decomposition remain
#'   intact.
#' @param outcome,policy,reference,ref,arm Optional score selectors (used when
#'   `x` is a `"margotrs_fit"` or path).
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded,allow_trimmed Logical flags (all default
#'   `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Reserved for S3 dispatch; unexpected arguments raise an error.
#' @param band_draws Number of Gaussian multiplier draws for simultaneous sup-t
#'   bands across subgroup estimates and contrasts (`NULL`, the default, uses
#'   at least `10000L` draws and scales automatically with `conf_level`). Must
#'   be named.
#' @param band_seed Deterministic 32-bit integer seed for simultaneous sup-t
#'   bands (default `1L`); caller RNG state and normal cache are untouched.
#'   Must be named.
#' @return An object of class `"margotrs_subgroups"` containing `groups`,
#'   `contrasts`, `vcov`, `omnibus_test` (asymptotic cluster-robust Wald
#'   \eqn{\chi^2_{K-1}} test of equal subgroup effects, without small-sample
#'   correction when few units appear in a subgroup), `simultaneous_band`,
#'   `top_leverage_units` (top variance-contributing units per estimate;
#'   `unit_id` holds participant or cluster identifiers and must not be
#'   published), `reconciliation`, and `metadata`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   sg <- margotrs_subgroups(sc, data = baseline_df,
#'                            group = "age_band", id = "id")
#'   print(sg)
#' }
#' }
#' @export
margotrs_subgroups <- function(x, ...) UseMethod("margotrs_subgroups")

#' @rdname margotrs_subgroups
#' @export
margotrs_subgroups.character <- function(x, ..., bin = NULL) {
  margotrs_subgroups(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_subgroups
#' @export
margotrs_subgroups.default <- function(
  x, data, group, id = "id", weight = NULL, cluster = NULL,
  contrasts = "pairwise", na_action = c("fail", "stratum"),
  outcome = NULL, policy = NULL, reference = NULL, ref = NULL, arm = NULL,
  conf_level = 0.95, allow_partial = FALSE, allow_degraded = FALSE,
  allow_trimmed = FALSE, bin = NULL, ...,
  band_draws = NULL, band_seed = 1L
) {
  .margotrs_reject_dots(...)
  na_action <- match.arg(na_action)
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  .margotrs_check_conf_level(conf_level)
  .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = FALSE)

  sc <- .margotrs_resolve_scores_arg(
    x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = arm,
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )
  aligned <- .margotrs_align_and_reconcile(sc, data, id = id, weight = weight, cluster = cluster,
                                           target_col = group, target_label = "group")
  raw_g <- aligned$target
  if (!is.null(dim(raw_g))) stop("group column must be a vector or factor", call. = FALSE)

  is_na_g <- is.na(raw_g)
  missing_n <- sum(is_na_g)
  missing_w_share <- if (missing_n > 0L) sum(aligned$w_share[is_na_g]) else 0.0
  if (missing_n > 0L && identical(na_action, "fail")) {
    stop("group column '", group, "' contains ", missing_n,
         " missing value(s); resolve missingness or set na_action = 'stratum'", call. = FALSE)
  }

  g_chr <- as.character(raw_g)
  obs_levels <- if (is.factor(raw_g)) levels(raw_g)[levels(raw_g) %in% unique(g_chr[!is_na_g])] else sort(unique(g_chr[!is_na_g]), method = "radix")
  if (missing_n > 0L) {
    if ("(missing)" %in% obs_levels) stop("observed group level collides with reserved missing stratum label '(missing)'", call. = FALSE)
    g_chr[is_na_g] <- "(missing)"
    obs_levels <- c(obs_levels, "(missing)")
  }
  if (length(obs_levels) < 2L) stop("group column '", group, "' must contain at least two observed levels", call. = FALSE)

  k <- length(obs_levels); n <- length(g_chr)
  g_idx <- match(g_chr, obs_levels)
  B <- matrix(0.0, nrow = n, ncol = k, dimnames = list(NULL, obs_levels))
  B[cbind(seq_len(n), g_idx)] <- 1.0
  n_g <- tabulate(g_idx, nbins = k)
  w_sum_g <- as.numeric(rowsum(aligned$w_share, g_idx, reorder = TRUE))
  w2_sum_g <- as.numeric(rowsum(aligned$w_share^2, g_idx, reorder = TRUE))
  eff_n_g <- (w_sum_g^2) / w2_sum_g
  max_w_g <- vapply(seq_len(k), function(j) max(aligned$w_share[g_idx == j]) / w_sum_g[[j]], numeric(1L))
  shares <- w_sum_g
  cl_by_g <- rowsum(B, aligned$cluster, reorder = FALSE) > 0
  n_cl_g <- as.integer(colSums(cl_by_g))

  proj <- .margotrs_cluster_project(B, sc$score, aligned$w_share, aligned$cluster)
  z <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)
  g_units <- proj$n_clusters
  base_avail <- g_units >= 2L && !identical(sc$engine_interval_status, "unavailable")

  st_g <- .margotrs_het_status_vec(sc, n_cl_g, base_available = base_avail)
  lev_g <- .margotrs_leverage_mat(proj$U_scaled, n_cl_g)
  w_g <- .margotrs_wald_vec(unname(proj$coef), proj$U_scaled, g_units, z, st_g$available,
                            omit_p_value = identical(sc$estimand, "policy_mean"))
  st_g <- .margotrs_apply_zero_se(st_g, w_g)
  band_g <- .margotrs_sup_t_band(
    unname(proj$coef), w_g$se, st_g$available, st_g$status, conf_level,
    band_draws = band_draws, band_seed = band_seed, U_mat = proj$U_scaled,
    reasons = st_g$reasons
  )
  groups_df <- data.frame(
    group = obs_levels, estimand = rep(sc$estimand, k),
    n = as.integer(n_g), n_clusters = n_cl_g, effective_n = eff_n_g,
    max_normalised_weight = max_w_g, target_share = shares,
    estimate = unname(proj$coef), std_error = w_g$se, conf_level = rep(conf_level, k),
    ci_low = w_g$ci_low, ci_high = w_g$ci_high,
    band_low = band_g$band_low, band_high = band_g$band_high,
    p_value = w_g$p_value,
    interval_type = rep("pointwise_subgroup", k), interval_status = st_g$status,
    engine_interval_status = rep(sc$engine_interval_status, k), unavailable_reasons = st_g$reasons,
    max_unit_variance_share = lev_g$max_unit_variance_share,
    top_1pct_variance_share = lev_g$top_1pct_variance_share,
    variance_n_eff = lev_g$variance_n_eff,
    trim = rep(sc$trim, k), trim_scope = rep(sc$trim_scope, k),
    stringsAsFactors = FALSE
  )

  con_spec <- .margotrs_resolve_subgroup_contrasts(contrasts, obs_levels)
  L <- con_spec$mat
  nr <- nrow(L)
  band_c <- NULL
  if (nr > 0L) {
    U_con <- proj$U_scaled %*% t(L)
    est_con <- drop(L %*% proj$coef)
    min_cl_c <- integer(nr); n_act_c <- integer(nr); cov_ab <- rep(NA_real_, nr)
    for (r in seq_len(nr)) {
      act <- which(L[r, ] != 0)
      min_cl_c[[r]] <- if (length(act)) min(n_cl_g[act]) else 0L
      n_act_c[[r]] <- if (length(act)) as.integer(sum(rowSums(cl_by_g[, act, drop = FALSE]) > 0)) else 0L
    }
    st_c <- .margotrs_het_status_vec(sc, min_cl_c, base_available = base_avail)
    lev_c <- .margotrs_leverage_mat(U_con, ifelse(min_cl_c >= 2L, n_act_c, 0L))
    w_c <- .margotrs_wald_vec(est_con, U_con, g_units, z, st_c$available, omit_p_value = FALSE)
    st_c <- .margotrs_apply_zero_se(st_c, w_c)
    band_c <- .margotrs_sup_t_band(
      unname(est_con), w_c$se, st_c$available, st_c$status, conf_level,
      band_draws = band_draws, band_seed = band_seed,
      U_base = proj$U_scaled, A_mat = L,
      reasons = st_c$reasons
    )
    for (r in seq_len(nr)) {
      if (!is.na(con_spec$pair_a[[r]]) && !is.na(con_spec$pair_b[[r]]) && st_c$available[[r]]) {
        cov_ab[[r]] <- proj$vcov[con_spec$pair_a[[r]], con_spec$pair_b[[r]]]
      }
    }
    contrasts_df <- data.frame(
      contrast = rownames(L), group_a = con_spec$pair_a, group_b = con_spec$pair_b,
      estimate = unname(est_con), std_error = w_c$se, covariance = cov_ab,
      conf_level = rep(conf_level, nr), ci_low = w_c$ci_low, ci_high = w_c$ci_high,
      band_low = band_c$band_low, band_high = band_c$band_high, p_value = w_c$p_value,
      min_clusters = min_cl_c, interval_type = rep("pointwise_contrast", nr),
      interval_status = st_c$status, engine_interval_status = rep(sc$engine_interval_status, nr),
      unavailable_reasons = st_c$reasons,
      max_unit_variance_share = lev_c$max_unit_variance_share,
      top_1pct_variance_share = lev_c$top_1pct_variance_share,
      variance_n_eff = lev_c$variance_n_eff,
      trim = rep(sc$trim, nr), trim_scope = rep(sc$trim_scope, nr),
      stringsAsFactors = FALSE
    )
  } else {
    contrasts_df <- data.frame(
      contrast = character(0), group_a = character(0), group_b = character(0),
      estimate = numeric(0), std_error = numeric(0), covariance = numeric(0),
      conf_level = numeric(0), ci_low = numeric(0), ci_high = numeric(0),
      band_low = numeric(0), band_high = numeric(0), p_value = numeric(0),
      min_clusters = integer(0), interval_type = character(0), interval_status = character(0),
      engine_interval_status = character(0), unavailable_reasons = character(0),
      max_unit_variance_share = numeric(0), top_1pct_variance_share = numeric(0),
      variance_n_eff = numeric(0), trim = numeric(0), trim_scope = character(0),
      stringsAsFactors = FALSE
    )
  }

  weighted_mean <- sum(shares * proj$coef)
  vcov_out <- proj$vcov
  if (!base_avail) vcov_out[, ] <- NA_real_ else if (any(n_cl_g < 2L)) { bad <- which(n_cl_g < 2L); vcov_out[bad, ] <- NA_real_; vcov_out[, bad] <- NA_real_ }

  omnibus <- .margotrs_subgroup_omnibus_test(unname(proj$coef), proj$U_scaled, g_units, sc, n_cl_g, base_avail)
  top_lev_parts <- list()
  if (base_avail) {
    ok_g <- which(n_cl_g >= 2L)
    if (length(ok_g)) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        proj$U_scaled[, ok_g, drop = FALSE], aligned$cluster, aligned$cluster_id,
        obs_levels[ok_g], section = "group"
      )
    }
    if (nr > 0L) {
      ok_c <- which(min_cl_c >= 2L)
      if (length(ok_c)) {
        top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
          U_con[, ok_c, drop = FALSE], aligned$cluster, aligned$cluster_id,
          rownames(L)[ok_c], section = "contrast"
        )
      }
    }
  }
  top_lev_df <- .margotrs_bind_top_leverage(top_lev_parts)

  sim_band <- list(
    method = band_g$method,
    conf_level = conf_level,
    draws = band_g$draws,
    seed = band_g$seed,
    groups_crit_value = band_g$crit_value,
    groups_n_active = band_g$n_active,
    groups_rank = band_g$rank,
    groups_status = band_g$status,
    groups_unavailable_reasons = band_g$unavailable_reasons,
    contrasts_method = if (!is.null(band_c)) band_c$method else NA_character_,
    contrasts_crit_value = if (!is.null(band_c)) band_c$crit_value else NA_real_,
    contrasts_n_active = if (!is.null(band_c)) band_c$n_active else 0L,
    contrasts_rank = if (!is.null(band_c)) band_c$rank else 0L,
    contrasts_status = if (!is.null(band_c)) band_c$status else "unavailable",
    contrasts_unavailable_reasons = if (!is.null(band_c)) band_c$unavailable_reasons else "no_contrasts"
  )

  structure(
    list(
      groups = groups_df, contrasts = contrasts_df, vcov = vcov_out,
      omnibus_test = omnibus,
      simultaneous_band = sim_band,
      top_leverage_units = top_lev_df,
      reconciliation = c(aligned$reconciliation, list(
        weighted_group_mean = weighted_mean,
        decomposition_residual = weighted_mean - aligned$reconciliation$marginal_estimate,
        n_participants = as.integer(n), independent_units = aligned$n_clusters,
        sampling_unit = sc$sampling_unit, missing_group_n = as.integer(missing_n),
        missing_group_weight_share = missing_w_share
      )),
      metadata = list(
        outcome = sc$outcome, outcome_kind = sc$outcome_kind, estimand = sc$estimand,
        policy = sc$policy, reference = sc$reference, group = group, na_action = na_action,
        trim = sc$trim, trim_scope = sc$trim_scope, regularisation_status = sc$regularisation_status,
        engine_interval_status = sc$engine_interval_status,
        degraded_exposure_laws = sc$degraded_exposure_laws, degraded_nuisance_laws = sc$degraded_nuisance_laws,
        cohort_digest = sc$cohort_digest, fold_digest = sc$fold_digest
      )
    ),
    class = "margotrs_subgroups"
  )
}

#' @export
print.margotrs_subgroups <- function(x, ...) {
  m <- x$metadata
  cat("margotrs baseline subgroups (", m$policy,
      if (!is.na(m$reference)) paste0(" vs ", m$reference) else "",
      " / ", m$outcome, " by ", m$group, ")\n", sep = "")
  cat("  n = ", x$reconciliation$n_participants, "  units = ", x$reconciliation$independent_units,
      " (", x$reconciliation$sampling_unit, ")  trim = ", m$trim,
      "  verified = ", x$reconciliation$input_verified, "\n", sep = "")
  ot <- x$omnibus_test
  if (!is.null(ot) && is.finite(ot$statistic)) {
    cat("  omnibus test (", ot$null_hypothesis, "): chi2(", ot$df, ") = ",
        format(ot$statistic, digits = 4L), ", p = ", format(ot$p_value, digits = 4L),
        " [", ot$status, "]\n", sep = "")
  } else if (!is.null(ot)) {
    cat("  omnibus test: unavailable (", ot$unavailable_reasons, ")\n", sep = "")
  }
  sb <- x$simultaneous_band
  if (!is.null(sb) && is.finite(sb$groups_crit_value)) {
    cat("  simultaneous band (", sb$method, ", ", .margotrs_fmt_pct(sb$conf_level),
        "): groups crit = ", format(sb$groups_crit_value, digits = 4L),
        if (is.finite(sb$contrasts_crit_value)) paste0(", contrasts crit = ", format(sb$contrasts_crit_value, digits = 4L)) else "",
        " [", sb$groups_status, "]\n", sep = "")
  }
  print(x$groups[, c("group", "n", "n_clusters", "target_share", "estimate", "std_error", "ci_low", "ci_high", "band_low", "band_high", "interval_status"), drop = FALSE],
        row.names = FALSE)
  if (nrow(x$contrasts) > 0L) {
    cat("\nContrasts:\n")
    print(x$contrasts[, c("contrast", "estimate", "std_error", "ci_low", "ci_high", "band_low", "band_high", "p_value", "interval_status"), drop = FALSE],
          row.names = FALSE)
  }
  invisible(x)
}

# --- Prespecified low-dimensional baseline curve / spline projection (Proposition 4) ---

.margotrs_build_curve_basis_fn <- function(basis, knots, boundary_knots) {
  if (is.function(basis)) {
    if (!is.null(knots) || !is.null(boundary_knots)) stop("knots and boundary_knots are not used when basis is a custom function", call. = FALSE)
    return(list(kind = "custom", fn = function(v) {
      mat <- basis(v)
      if (!is.matrix(mat) || !is.numeric(mat) || nrow(mat) != length(v) || !ncol(mat) || any(!is.finite(mat))) {
        stop("custom basis function must return a finite numeric matrix with nrow == length(v)", call. = FALSE)
      }
      if (is.null(colnames(mat)) || anyNA(colnames(mat)) || any(!nzchar(colnames(mat))) || anyDuplicated(colnames(mat))) {
        colnames(mat) <- paste0("b", seq_len(ncol(mat)))
      }
      mat
    }))
  }
  basis <- match.arg(basis, c("linear", "hinge", "ns"))
  if (identical(basis, "linear")) {
    if (!is.null(knots) || !is.null(boundary_knots)) stop("knots and boundary_knots are not used for basis = 'linear'", call. = FALSE)
    return(list(kind = "linear", fn = function(v) cbind(intercept = rep(1.0, length(v)), linear = as.numeric(v))))
  }
  if (identical(basis, "hinge")) {
    if (is.null(knots) || !is.numeric(knots) || !length(knots) || any(!is.finite(knots))) {
      stop("basis = 'hinge' requires a nonempty finite numeric knots vector", call. = FALSE)
    }
    if (!is.null(boundary_knots)) stop("boundary_knots is not used for basis = 'hinge'", call. = FALSE)
    k_vec <- sort(unique(as.numeric(knots)))
    k_labels <- make.unique(paste0("hinge_", sprintf("%.12g", k_vec)), sep = "_")
    return(list(kind = "hinge", knots = k_vec, fn = function(v) {
      v_num <- as.numeric(v)
      hinges <- vapply(k_vec, function(k) pmax(v_num - k, 0.0), numeric(length(v_num)))
      if (!is.matrix(hinges)) hinges <- matrix(hinges, nrow = length(v_num))
      colnames(hinges) <- k_labels
      cbind(intercept = rep(1.0, length(v_num)), linear = v_num, hinges)
    }))
  }
  if (is.null(boundary_knots) || !is.numeric(boundary_knots) || length(boundary_knots) != 2L ||
      any(!is.finite(boundary_knots)) || boundary_knots[[1L]] >= boundary_knots[[2L]]) {
    stop("basis = 'ns' requires explicit finite boundary_knots = c(lo, hi) with lo < hi", call. = FALSE)
  }
  bk <- as.numeric(boundary_knots)
  k_vec <- if (is.null(knots)) numeric(0) else {
    if (!is.numeric(knots) || any(!is.finite(knots))) stop("knots must be a finite numeric vector or NULL", call. = FALSE)
    kv <- sort(unique(as.numeric(knots)))
    if (length(kv) && (any(kv <= bk[[1L]]) || any(kv >= bk[[2L]]))) stop("interior knots for basis = 'ns' must lie strictly inside boundary_knots", call. = FALSE)
    kv
  }
  list(kind = "ns", knots = k_vec, boundary_knots = bk, fn = function(v) {
    sp <- splines::ns(as.numeric(v), knots = k_vec, Boundary.knots = bk, intercept = FALSE)
    mat <- unclass(sp); attributes(mat) <- list(dim = dim(sp))
    colnames(mat) <- paste0("ns_", seq_len(ncol(mat)))
    cbind(intercept = rep(1.0, length(v)), mat)
  })
}

.margotrs_constancy_wald_test <- function(B, coef, vcov, sc, min_clusters, base_avail) {
  p <- ncol(B)
  null_label <- if (identical(sc$estimand, "policy_mean")) "constant_policy_mean_projection" else "constant_effect_projection"
  make_unavail <- function(reason) list(null_hypothesis = null_label, statistic = NA_real_, df = NA_integer_, p_value = NA_real_, status = "unavailable", unavailable_reasons = reason)
  if (!base_avail || min_clusters < 2L) {
    reasons <- unique(c(sc$interval_unavailable_reasons, if (min_clusters < 2L) "causal_interval_unavailable_too_few_units"))
    return(make_unavail(if (length(reasons)) paste(reasons, collapse = "; ") else "engine_interval_unavailable"))
  }
  if (p < 2L) return(make_unavail("intercept_only_basis"))

  # Fast path when column 1 is an explicit literal intercept (avoids N x p QR)
  if (all(B[, 1L] == 1.0)) {
    delta <- coef[-1L]
    V_N <- vcov[-1L, -1L, drop = FALSE]
  } else {
    ones <- rep(1.0, nrow(B))
    a <- qr.coef(qr(B, tol = 1e-10), ones)
    if (any(!is.finite(a)) || max(abs(drop(B %*% a) - ones)) > 1e-8) return(make_unavail("constant_not_in_basis_span"))
    N <- svd(matrix(a, nrow = 1L), nu = 0L, nv = p)$v[, -1L, drop = FALSE]
    delta <- drop(crossprod(N, coef))
    V_N <- crossprod(N, vcov %*% N)
  }
  V_N <- 0.5 * (V_N + t(V_N))
  if (any(!is.finite(V_N))) return(make_unavail("non_finite_restriction_covariance"))
  eg <- eigen(V_N, symmetric = TRUE)
  if (any(!is.finite(eg$values)) || max(eg$values) <= 0 || min(eg$values) <= 1e-12 * max(eg$values)) {
    return(make_unavail("singular_restriction_covariance"))
  }
  stat <- sum((drop(crossprod(eg$vectors, delta))^2) / eg$values)
  df <- as.integer(p - 1L)
  st <- .margotrs_het_status_vec(sc, min_clusters, base_available = base_avail)$status[[1L]]
  list(null_hypothesis = null_label, statistic = stat, df = df,
       p_value = stats::pchisq(stat, df = df, lower.tail = FALSE),
       status = st, unavailable_reasons = NA_character_)
}

#' Project a longitudinal policy effect onto a prespecified baseline curve
#'
#' Estimates the weighted least-squares projection of participant-level
#' augmented scores onto a prespecified, finite-dimensional basis of a baseline
#' modifier `modifier`, with cluster-sandwich covariance, pointwise projection
#' intervals (`"nominal_fitted_score"`) at evaluation points `at`, optional
#' contrasts between grid points, and a joint Wald constancy test
#' (Proposition 4).
#'
#' Knots and boundary knots must be prespecified explicitly rather than
#' inferred from the data. Grid points outside the observed modifier range (or
#' outside `boundary_knots` for `basis = "ns"`) are flagged with
#' `extrapolated = TRUE` and `interval_status = "approximate_extrapolation"`.
#' Pointwise intervals (`ci_low`, `ci_high`) and simultaneous Gaussian sup-t
#' confidence bands (`band_low`, `band_high`, calibrated over the active
#' evaluation grid `at` using cluster-sandwich correlation structure) cover the
#' weighted projection `b(v)' beta` under the stated regularity conditions (not
#' nonparametric conditional effects without controlling approximation bias and
#' first-order fitted-nuisance error in each basis direction).
#'
#' @param x A `"margotrs_scores"` object, `"margotrs_fit"` object, or saved
#'   output directory.
#' @param data `data.frame` containing `id`, `modifier`, and optional `weight`
#'   and `cluster`.
#' @param modifier Single column name of the finite numeric baseline modifier
#'   in `data`.
#' @param at Numeric vector of prespecified evaluation points at which to
#'   evaluate the projected curve.
#' @param basis `"linear"` (default), `"hinge"`, `"ns"` (natural cubic spline
#'   via [splines::ns()]), or a user-supplied function `function(v)` returning
#'   a finite numeric basis matrix with `nrow == length(v)`.
#' @param knots Explicit finite numeric vector of knots (required for
#'   `basis = "hinge"`; optional interior knots strictly inside
#'   `boundary_knots` for `basis = "ns"`).
#' @param boundary_knots Explicit length-2 increasing numeric vector
#'   `c(lo, hi)` required for `basis = "ns"`.
#' @param contrasts Optional list of length-2 numeric vectors `c(v_a, v_b)`
#'   estimating the projected difference at `v_a` minus `v_b`.
#' @param id Single column name of participant identifiers in `data`
#'   (default `"id"`).
#' @param weight Optional single column name of strictly positive finite
#'   baseline weights in `data` (applied once).
#' @param cluster Optional single column name of independent sampling clusters
#'   in `data` (required when the fitted report uses cluster sampling).
#' @param outcome,policy,reference,ref,arm Optional score selectors (used when
#'   `x` is a `"margotrs_fit"` or path).
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded,allow_trimmed Logical flags (all default
#'   `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Reserved for S3 dispatch; unexpected arguments raise an error.
#' @param band_draws Number of Gaussian multiplier draws for the simultaneous
#'   sup-t band across `at` and optional `contrasts` (`NULL`, the default, uses
#'   at least `10000L` draws and scales automatically with `conf_level`). Must
#'   be named.
#' @param band_seed Deterministic 32-bit integer seed for the simultaneous
#'   sup-t band (default `1L`); caller RNG state and normal cache are untouched.
#'   Must be named.
#' @param na_action `"fail"` (default) refuses missing `modifier` values;
#'   `"omit"` drops participants with missing (`NA`) `modifier` values after
#'   full-cohort reconciliation and projects onto the complete-modifier
#'   subpopulation. Must be named.
#' @return An object of class `"margotrs_curve"` containing `grid`, `grid_vcov`,
#'   `contrasts`, `coefficients`, `vcov`, `constancy_test`, `simultaneous_band`,
#'   `top_leverage_units` (top variance-contributing units per grid point and
#'   contrast; `unit_id` holds participant or cluster identifiers and must not
#'   be published), `condition_number`, `reconciliation`, and `metadata`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   cv <- margotrs_curve(sc, data = baseline_df,
#'                        modifier = "age", id = "id")
#'   print(cv)
#' }
#' }
#' @export
margotrs_curve <- function(x, ...) UseMethod("margotrs_curve")

#' @rdname margotrs_curve
#' @export
margotrs_curve.character <- function(x, ..., bin = NULL) {
  margotrs_curve(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_curve
#' @export
margotrs_curve.default <- function(
  x, data, modifier, at, basis = c("linear", "hinge", "ns"),
  knots = NULL, boundary_knots = NULL, contrasts = NULL,
  id = "id", weight = NULL, cluster = NULL,
  outcome = NULL, policy = NULL, reference = NULL, ref = NULL, arm = NULL,
  conf_level = 0.95, allow_partial = FALSE, allow_degraded = FALSE,
  allow_trimmed = FALSE, bin = NULL, ...,
  band_draws = NULL, band_seed = 1L, na_action = c("fail", "omit")
) {
  .margotrs_reject_dots(...)
  na_action <- match.arg(na_action)
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  .margotrs_check_conf_level(conf_level)
  .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = FALSE)
  if (missing(at) || !is.numeric(at) || !is.null(dim(at)) || !length(at) || any(!is.finite(at))) {
    stop("at must be a nonempty finite numeric vector of evaluation points", call. = FALSE)
  }
  at <- as.numeric(at)

  sc <- .margotrs_resolve_scores_arg(
    x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = arm,
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )
  aligned <- .margotrs_align_and_reconcile(sc, data, id = id, weight = weight, cluster = cluster,
                                           target_col = modifier, target_label = "modifier")
  v_raw <- aligned$target
  if (!is.numeric(v_raw) || !is.null(dim(v_raw))) {
    stop("modifier column '", modifier, "' must be a numeric vector", call. = FALSE)
  }
  if (any(is.nan(v_raw) | is.infinite(v_raw))) {
    stop("modifier column '", modifier, "' must not contain NaN or infinite values", call. = FALSE)
  }
  is_na_v <- is.na(v_raw)
  missing_n <- as.integer(sum(is_na_v))
  missing_w_share <- if (missing_n > 0L) sum(aligned$w_share[is_na_v]) else 0.0
  if (missing_n > 0L && identical(na_action, "fail")) {
    stop("modifier column '", modifier, "' contains ", missing_n,
         " missing value(s); resolve missingness or set na_action = 'omit'", call. = FALSE)
  }
  if (missing_n > 0L) {
    keep <- !is_na_v
    if (sum(keep) < 2L) {
      stop("modifier column '", modifier, "' has fewer than two non-missing observations after omitting NAs", call. = FALSE)
    }
    v <- as.numeric(v_raw[keep])
    score_use <- sc$score[keep]
    w_use <- aligned$w_share[keep]
    w_use <- w_use / sum(w_use)
    cl_id_use <- aligned$cluster_id[keep]
    u_cl_use <- unique(cl_id_use)
    cl_use <- match(cl_id_use, u_cl_use)
  } else {
    v <- as.numeric(v_raw)
    score_use <- sc$score
    w_use <- aligned$w_share
    cl_id_use <- aligned$cluster_id
    cl_use <- aligned$cluster
  }
  v_range <- range(v)

  align_basis <- function(B_new, label) {
    if (ncol(B_new) != p) {
      stop("basis function returned inconsistent column counts for ", label, call. = FALSE)
    }
    cn_ref <- colnames(B)
    cn_new <- colnames(B_new)
    if (!is.null(cn_ref) && !is.null(cn_new) &&
        all(!is.na(cn_ref) & nzchar(cn_ref)) && all(!is.na(cn_new) & nzchar(cn_new)) &&
        !anyDuplicated(cn_ref) && !anyDuplicated(cn_new)) {
      if (!setequal(cn_ref, cn_new)) {
        stop("basis function returned inconsistent column names for ", label, call. = FALSE)
      }
      B_new <- B_new[, cn_ref, drop = FALSE]
    }
    B_new
  }
  bspec <- .margotrs_build_curve_basis_fn(basis, knots = knots, boundary_knots = boundary_knots)
  B <- bspec$fn(v)
  p <- ncol(B); m_at <- length(at)
  B_at <- align_basis(bspec$fn(at), "at")

  # Parse contrasts up front so all cluster support counts run in ONE matrix rowsum()
  has_con <- !is.null(contrasts)
  if (has_con) {
    if (!is.list(contrasts) || is.data.frame(contrasts) || !length(contrasts)) {
      stop("contrasts must be NULL or a nonempty list of numeric pairs c(v_a, v_b)", call. = FALSE)
    }
    nc <- length(contrasts)
    at_a <- numeric(nc); at_b <- numeric(nc)
    c_nms <- names(contrasts); if (is.null(c_nms)) c_nms <- character(nc)
    for (r in seq_len(nc)) {
      pr <- contrasts[[r]]
      if (!is.numeric(pr) || length(pr) != 2L || any(!is.finite(pr))) {
        stop("each curve contrast must be a finite numeric pair c(v_a, v_b)", call. = FALSE)
      }
      at_a[[r]] <- pr[[1L]]; at_b[[r]] <- pr[[2L]]
      if (!nzchar(c_nms[[r]])) c_nms[[r]] <- paste0(sprintf("%.12g", pr[[1L]]), " - ", sprintf("%.12g", pr[[2L]]))
    }
    B_ca <- align_basis(bspec$fn(at_a), "contrasts")
    B_cb <- align_basis(bspec$fn(at_b), "contrasts")
    B_cd <- B_ca - B_cb
  } else {
    nc <- 0L
  }

  proj <- .margotrs_cluster_project(B, score_use, w_use, cl_use)
  g_units <- proj$n_clusters
  z <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)
  base_avail <- g_units >= 2L && !identical(sc$engine_interval_status, "unavailable")

  A_all <- cbind(diag(p), t(B_at), if (nc > 0L) cbind(t(B_ca), t(B_cb), t(B_cd)) else NULL)
  cl_all <- .margotrs_contributing_clusters_mat(B, proj$bread, w_use, cl_use, A_all)
  coef_cl <- cl_all[seq_len(p)]
  grid_cl <- cl_all[p + seq_len(m_at)]

  is_extrap <- function(vals) {
    out <- vals < v_range[[1L]] | vals > v_range[[2L]]
    if (!is.null(bspec$boundary_knots)) out <- out | vals < bspec$boundary_knots[[1L]] | vals > bspec$boundary_knots[[2L]]
    out
  }

  st_coef <- .margotrs_het_status_vec(sc, coef_cl, base_available = base_avail)
  w_coef <- .margotrs_wald_vec(unname(proj$coef), proj$U_scaled, g_units, z, st_coef$available, omit_p_value = TRUE)
  st_coef <- .margotrs_apply_zero_se(st_coef, w_coef)
  coef_df <- data.frame(
    term = names(proj$coef), estimate = unname(proj$coef), std_error = w_coef$se,
    conf_level = rep(conf_level, p), ci_low = w_coef$ci_low, ci_high = w_coef$ci_high,
    contributing_clusters = coef_cl, interval_status = st_coef$status,
    stringsAsFactors = FALSE
  )

  grid_est <- drop(B_at %*% proj$coef)
  grid_U <- proj$U_scaled %*% t(B_at)
  ext_grid <- is_extrap(at)
  st_grid <- .margotrs_het_status_vec(sc, grid_cl, base_available = base_avail, extrapolated = ext_grid)
  lev_grid <- .margotrs_leverage_mat(grid_U, grid_cl)
  w_grid <- .margotrs_wald_vec(grid_est, grid_U, g_units, z, st_grid$available,
                               omit_p_value = identical(sc$estimand, "policy_mean"))
  st_grid <- .margotrs_apply_zero_se(st_grid, w_grid)
  band_grid <- .margotrs_sup_t_band(
    unname(grid_est), w_grid$se, st_grid$available, st_grid$status, conf_level,
    band_draws = band_draws, band_seed = band_seed,
    U_base = proj$U_scaled, A_mat = B_at, reasons = st_grid$reasons
  )
  grid_df <- data.frame(
    at = at, estimand = rep(sc$estimand, m_at), estimate = unname(grid_est),
    std_error = w_grid$se, conf_level = rep(conf_level, m_at),
    ci_low = w_grid$ci_low, ci_high = w_grid$ci_high,
    band_low = band_grid$band_low, band_high = band_grid$band_high,
    p_value = w_grid$p_value,
    contributing_clusters = grid_cl, extrapolated = ext_grid,
    interval_type = rep("pointwise_projection", m_at), interval_status = st_grid$status,
    engine_interval_status = rep(sc$engine_interval_status, m_at), unavailable_reasons = st_grid$reasons,
    max_unit_variance_share = lev_grid$max_unit_variance_share,
    top_1pct_variance_share = lev_grid$top_1pct_variance_share,
    variance_n_eff = lev_grid$variance_n_eff,
    trim = rep(sc$trim, m_at), trim_scope = rep(sc$trim_scope, m_at),
    stringsAsFactors = FALSE
  )

  at_labels <- make.unique(sprintf("%.12g", at), sep = "_")
  if (base_avail) {
    grid_vcov <- (g_units / (g_units - 1)) * crossprod(grid_U)
    grid_vcov <- 0.5 * (grid_vcov + t(grid_vcov))
    if (any(grid_cl < 2L)) { bad_g <- which(grid_cl < 2L); grid_vcov[bad_g, ] <- NA_real_; grid_vcov[, bad_g] <- NA_real_ }
  } else {
    grid_vcov <- matrix(NA_real_, nrow = m_at, ncol = m_at)
  }
  dimnames(grid_vcov) <- list(at_labels, at_labels)

  band_con <- NULL
  if (nc > 0L) {
    off <- p + m_at
    cl_ca <- cl_all[off + seq_len(nc)]
    cl_cb <- cl_all[off + nc + seq_len(nc)]
    cl_cd <- cl_all[off + 2L * nc + seq_len(nc)]
    min_cl_c <- pmin(cl_ca, cl_cb, cl_cd)
    ext_c <- is_extrap(at_a) | is_extrap(at_b)
    U_c <- proj$U_scaled %*% t(B_cd)
    est_c <- drop(B_cd %*% proj$coef)
    st_c <- .margotrs_het_status_vec(sc, min_cl_c, base_available = base_avail, extrapolated = ext_c)
    lev_c <- .margotrs_leverage_mat(U_c, ifelse(min_cl_c >= 2L, cl_cd, 0L))
    w_c <- .margotrs_wald_vec(est_c, U_c, g_units, z, st_c$available, omit_p_value = FALSE)
    st_c <- .margotrs_apply_zero_se(st_c, w_c)
    band_con <- .margotrs_sup_t_band(
      unname(est_c), w_c$se, st_c$available, st_c$status, conf_level,
      band_draws = band_draws, band_seed = band_seed,
      U_base = proj$U_scaled, A_mat = B_cd, reasons = st_c$reasons
    )
    contrasts_df <- data.frame(
      contrast = c_nms, at_a = at_a, at_b = at_b, estimate = unname(est_c),
      std_error = w_c$se, conf_level = rep(conf_level, nc), ci_low = w_c$ci_low,
      ci_high = w_c$ci_high, band_low = band_con$band_low, band_high = band_con$band_high,
      p_value = w_c$p_value,
      contributing_clusters = as.integer(min_cl_c), extrapolated = ext_c,
      interval_type = rep("pointwise_projection_contrast", nc), interval_status = st_c$status,
      engine_interval_status = rep(sc$engine_interval_status, nc), unavailable_reasons = st_c$reasons,
      max_unit_variance_share = lev_c$max_unit_variance_share,
      top_1pct_variance_share = lev_c$top_1pct_variance_share,
      variance_n_eff = lev_c$variance_n_eff,
      trim = rep(sc$trim, nc), trim_scope = rep(sc$trim_scope, nc),
      stringsAsFactors = FALSE
    )
  } else {
    contrasts_df <- data.frame(
      contrast = character(0), at_a = numeric(0), at_b = numeric(0), estimate = numeric(0),
      std_error = numeric(0), conf_level = numeric(0), ci_low = numeric(0), ci_high = numeric(0),
      band_low = numeric(0), band_high = numeric(0), p_value = numeric(0),
      contributing_clusters = integer(0), extrapolated = logical(0),
      interval_type = character(0), interval_status = character(0),
      engine_interval_status = character(0), unavailable_reasons = character(0),
      max_unit_variance_share = numeric(0), top_1pct_variance_share = numeric(0),
      variance_n_eff = numeric(0), trim = numeric(0), trim_scope = character(0),
      stringsAsFactors = FALSE
    )
  }

  constancy <- .margotrs_constancy_wald_test(B, proj$coef, proj$vcov, sc, min(coef_cl), base_avail)
  vcov_out <- proj$vcov
  if (!base_avail) vcov_out[, ] <- NA_real_ else if (any(coef_cl < 2L)) { bad_c <- which(coef_cl < 2L); vcov_out[bad_c, ] <- NA_real_; vcov_out[, bad_c] <- NA_real_ }

  top_lev_parts <- list()
  if (base_avail) {
    ok_g <- which(grid_cl >= 2L)
    if (length(ok_g)) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        grid_U[, ok_g, drop = FALSE], cl_use, cl_id_use,
        at_labels[ok_g], section = "grid"
      )
    }
    if (nc > 0L) {
      ok_c <- which(min_cl_c >= 2L)
      if (length(ok_c)) {
        top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
          U_c[, ok_c, drop = FALSE], cl_use, cl_id_use,
          c_nms[ok_c], section = "contrast"
        )
      }
    }
  }
  top_lev_df <- .margotrs_bind_top_leverage(top_lev_parts)

  sim_band <- list(
    method = band_grid$method,
    conf_level = conf_level,
    draws = band_grid$draws,
    seed = band_grid$seed,
    crit_value = band_grid$crit_value,
    n_active = band_grid$n_active,
    rank = band_grid$rank,
    status = band_grid$status,
    unavailable_reasons = band_grid$unavailable_reasons,
    contrasts_method = if (!is.null(band_con)) band_con$method else NA_character_,
    contrasts_crit_value = if (!is.null(band_con)) band_con$crit_value else NA_real_,
    contrasts_n_active = if (!is.null(band_con)) band_con$n_active else 0L,
    contrasts_rank = if (!is.null(band_con)) band_con$rank else 0L,
    contrasts_status = if (!is.null(band_con)) band_con$status else "unavailable",
    contrasts_unavailable_reasons = if (!is.null(band_con)) band_con$unavailable_reasons else "no_contrasts"
  )

  structure(
    list(
      grid = grid_df, grid_vcov = grid_vcov, contrasts = contrasts_df,
      coefficients = coef_df, vcov = vcov_out, constancy_test = constancy,
      simultaneous_band = sim_band,
      top_leverage_units = top_lev_df,
      condition_number = proj$condition_number,
      reconciliation = c(aligned$reconciliation, list(
        n_participants = as.integer(length(sc$id)),
        n_complete = as.integer(length(v)),
        independent_units = as.integer(aligned$n_clusters),
        complete_units = as.integer(g_units),
        sampling_unit = sc$sampling_unit, modifier_range = v_range,
        missing_modifier_n = missing_n,
        missing_modifier_weight_share = missing_w_share
      )),
      metadata = list(
        outcome = sc$outcome, outcome_kind = sc$outcome_kind, estimand = sc$estimand,
        policy = sc$policy, reference = sc$reference, modifier = modifier, na_action = na_action,
        basis = bspec$kind, knots = bspec$knots, boundary_knots = bspec$boundary_knots,
        trim = sc$trim, trim_scope = sc$trim_scope, regularisation_status = sc$regularisation_status,
        engine_interval_status = sc$engine_interval_status,
        degraded_exposure_laws = sc$degraded_exposure_laws, degraded_nuisance_laws = sc$degraded_nuisance_laws,
        cohort_digest = sc$cohort_digest, fold_digest = sc$fold_digest
      )
    ),
    class = "margotrs_curve"
  )
}

#' @export
print.margotrs_curve <- function(x, ...) {
  m <- x$metadata
  cat("margotrs baseline curve projection (", m$policy,
      if (!is.na(m$reference)) paste0(" vs ", m$reference) else "",
      " / ", m$outcome, " on ", m$modifier, ", basis = ", m$basis, ")\n", sep = "")
  miss_txt <- if (!is.null(x$reconciliation$missing_modifier_n) && x$reconciliation$missing_modifier_n > 0L) {
    paste0("  omitted_na = ", x$reconciliation$missing_modifier_n,
           " (complete n = ", x$reconciliation$n_complete, ", units = ", x$reconciliation$complete_units, ")")
  } else ""
  cat("  n = ", x$reconciliation$n_participants, "  units = ", x$reconciliation$independent_units,
      " (", x$reconciliation$sampling_unit, ")  trim = ", m$trim,
      "  cond = ", format(x$condition_number, digits = 3L),
      "  verified = ", x$reconciliation$input_verified, miss_txt, "\n", sep = "")
  ct <- x$constancy_test
  if (is.finite(ct$statistic)) {
    cat("  constancy test (", ct$null_hypothesis, "): chi2(", ct$df, ") = ",
        format(ct$statistic, digits = 4L), ", p = ", format(ct$p_value, digits = 4L),
        " [", ct$status, "]\n", sep = "")
  } else {
    cat("  constancy test: unavailable (", ct$unavailable_reasons, ")\n", sep = "")
  }
  sb <- x$simultaneous_band
  if (!is.null(sb) && is.finite(sb$crit_value)) {
    cat("  simultaneous band (", sb$method, ", ", .margotrs_fmt_pct(sb$conf_level),
        "): crit = ", format(sb$crit_value, digits = 4L),
        " across ", sb$n_active, " active points [", sb$status, "]\n", sep = "")
  }
  print(x$grid[, c("at", "estimate", "std_error", "ci_low", "ci_high", "band_low", "band_high", "interval_status"), drop = FALSE],
        row.names = FALSE)
  invisible(x)
}
