# explicit lmtp / lmtp_contrast interoperability adapters

.margotrs_ratio_unavailable_error <- function(...) {
  stop(structure(
    list(message = paste0(...), call = NULL),
    class = c("margotrs_ratio_unavailable", "error", "condition")
  ))
}

#' Convert one outcome and arm to an `lmtp` object
#'
#' Lazily loads a single outcome's atomic EIF via [margotrs_eif()], wraps it in
#' an `ife::influence_func_estimate()` S4 object, verifies standard-error
#' agreement with Rust within `tol`, and returns an `"lmtp"` S3 object usable
#' with `lmtp::lmtp_contrast()`. Metadata attached under `attr(obj, "margotrs")`
#' keeps a compact scalar `fit_signature` with no duplicated EIF vector. Note
#' that a survival `"margotrs_eif"` represents unprojected cumulative incidence
#' `F(h)`, which has the opposite sign to `lmtp::lmtp_survival()` (`1 - F(h)`).
#'
#' @param x A `"margotrs_fit"` object, `"margotrs_eif"` object, or saved output
#'   directory path.
#' @param outcome Single character outcome name (optional if `x` is a
#'   `"margotrs_eif"`).
#' @param policy Optional policy name.
#' @param arm Optional arm (`"shift"`, `"natural"`, or `"policy"`).
#' @param cluster Optional named participant-to-cluster map for legacy reports.
#' @param verify_se Logical scalar (default `TRUE`) checking `ife` SE against
#'   Rust.
#' @param tol Non-negative numeric relative tolerance for `verify_se`.
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param allow_partial Logical scalar (default `FALSE`); set `TRUE` to allow
#'   converting an outcome from a partial batch fit.
#' @return An object of class `"lmtp"`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir) && requireNamespace("ife", quietly = TRUE)) {
#'   fit <- margotrs_read(run_dir)
#'   obj <- margotrs_as_lmtp(fit, outcome = "y", arm = "shift")
#'   print(obj)
#' }
#' }
#' @export
margotrs_as_lmtp <- function(x, outcome = NULL, policy = NULL, arm = NULL,
                             cluster = NULL, verify_se = TRUE, tol = 1e-10,
                             allow_degraded = FALSE, bin = NULL,
                             allow_partial = FALSE) {
  .margotrs_flag(verify_se, "verify_se")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_partial, "allow_partial")
  if (!is.numeric(tol) || length(tol) != 1L || !is.null(dim(tol)) || !is.finite(tol) || tol < 0) {
    stop("tol must be a single finite non-negative number", call. = FALSE)
  }
  if (inherits(x, "margotrs_lmtp_survival_fit")) {
    stop("pass a survival margotrs_eif object from margotrs_eif(fit, horizon = ...) to margotrs_as_lmtp(), or use margotrs_effects() / margotrs_contrast() directly",
         call. = FALSE)
  }
  if (!requireNamespace("ife", quietly = TRUE)) {
    stop("Package 'ife' is required for margotrs_as_lmtp(). Install 'ife' or use margotrs_contrast() with no external dependencies.",
         call. = FALSE)
  }
  eif_obj <- if (inherits(x, "margotrs_eif")) {
    if (isTRUE(x$partial_batch) && !allow_partial) {
      stop("refusing lmtp conversion from partial batch EIF (set allow_partial = TRUE to override)", call. = FALSE)
    }
    if ((x$degraded_exposure_laws > 0L || x$degraded_nuisance_laws > 0L) && !allow_degraded) {
      stop("refusing lmtp conversion from degraded EIF (set allow_degraded = TRUE to override)", call. = FALSE)
    }
    x
  } else {
    margotrs_eif(x, outcome = outcome, policy = policy, arm = arm,
                 cluster = cluster, allow_degraded = allow_degraded,
                 allow_partial = allow_partial, bin = bin)
  }
  if (length(unique(eif_obj$id)) < 2L) {
    stop("at least two independent units are required for lmtp/ife inference", call. = FALSE)
  }
  ife_est <- ife::influence_func_estimate(
    x = eif_obj$point,
    eif = eif_obj$eif,
    weights = eif_obj$weights,
    id = eif_obj$id,
    critical_value = stats::qnorm(0.975)
  )
  if (verify_se) {
    err <- abs(ife_est@std_error - eif_obj$std_error)
    if (!is.finite(err) || err > tol * max(1, abs(eif_obj$std_error))) {
      stop("SE verification failed: ife std_error = ", format(ife_est@std_error, digits = 12L),
           " vs Rust standard_error = ", format(eif_obj$std_error, digits = 12L), call. = FALSE)
    }
  }
  outcome_type <- if (identical(eif_obj$outcome_kind, "binary")) "binomial" else "continuous"
  structure(
    list(
      estimator = "SDR",
      estimate = ife_est,
      shift = eif_obj$policy,
      outcome_type = outcome_type,
      outcome_reg = NULL,
      density_ratios = NULL,
      fits_m = NULL,
      fits_r = NULL
    ),
    class = "lmtp",
    margotrs = list(
      arm = eif_obj$arm,
      outcome = eif_obj$outcome,
      outcome_kind = eif_obj$outcome_kind,
      policy = eif_obj$policy,
      source_policy = eif_obj$source_policy,
      fit_signature = eif_obj$fit_signature,
      cohort_digest = eif_obj$cohort_digest,
      fold_digest = eif_obj$fold_digest,
      sampling_unit = eif_obj$sampling_unit,
      independent_units = eif_obj$independent_units,
      trim = eif_obj$trim,
      trim_scope = .margotrs_normalise_trim_scope(eif_obj$trim, eif_obj$trim_scope),
      regularisation_status = eif_obj$regularisation_status,
      interval_status = eif_obj$interval_status,
      trim_binding_warning = eif_obj$trim_binding_warning,
      eif_representation = eif_obj$representation,
      degraded_exposure_laws = eif_obj$degraded_exposure_laws,
      degraded_nuisance_laws = eif_obj$degraded_nuisance_laws
    )
  )
}

#' Convert one contrast to an `lmtp_contrast` object
#'
#' Computes a single-outcome contrast via [margotrs_contrast()] and formats it
#' as an `"lmtp_contrast"` S3 object (`type = "additive"` or `"rr"`, with
#' `estimates` columns `shift`, `ref`, `estimate`, `std.error`, `conf.low`,
#' `conf.high`, `p.value`, `interval_status`). Raises a typed
#' `"margotrs_ratio_unavailable"` error if a ratio interval is unavailable.
#'
#' @param x A `"margotrs_fit"` object or saved output directory.
#' @param ref Optional reference `"margotrs_fit"` object or directory.
#' @param scale `"difference"` (maps to `type = "additive"`) or `"ratio"` (maps
#'   to `type = "rr"`).
#' @param outcome Single character outcome name.
#' @param policy Optional single policy name in `x`.
#' @param reference Optional single reference policy name.
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded Logical override flags.
#' @param bin Optional path to the `margot-rs` executable.
#' @return An object of class `"lmtp_contrast"`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   obj <- margotrs_as_lmtp_contrast(fit, outcome = "y", scale = "difference")
#'   print(obj)
#' }
#' }
#' @export
margotrs_as_lmtp_contrast <- function(
  x,
  ref = NULL,
  scale = c("difference", "ratio"),
  outcome,
  policy = NULL,
  reference = NULL,
  conf_level = 0.95,
  allow_partial = FALSE,
  allow_degraded = FALSE,
  bin = NULL
) {
  if (inherits(x, "margotrs_lmtp_survival_fit") || inherits(ref, "margotrs_lmtp_survival_fit")) {
    stop("margotrs_as_lmtp_contrast() applies to LMTP fits; use margotrs_contrast() directly on survival fits",
         call. = FALSE)
  }
  scale <- match.arg(scale)
  if (missing(outcome) || !is.character(outcome) || length(outcome) != 1L || is.na(outcome) || !nzchar(outcome)) {
    stop("supply a single outcome name for margotrs_as_lmtp_contrast()", call. = FALSE)
  }
  if (!is.null(policy) && (!is.character(policy) || length(policy) != 1L)) {
    stop("supply a single policy name for margotrs_as_lmtp_contrast()", call. = FALSE)
  }
  df <- margotrs_contrast(
    x = x, ref = ref, scale = scale, policy = policy, reference = reference,
    outcome = outcome, conf_level = conf_level,
    allow_partial = allow_partial, allow_degraded = allow_degraded, bin = bin
  )
  if (nrow(df) != 1L) {
    stop("margotrs_as_lmtp_contrast() requires a single policy/outcome contrast (got ", nrow(df), " rows); specify policy",
         call. = FALSE)
  }
  if (identical(df$interval_status[[1L]], "unavailable")) {
    reason <- .margotrs_or(df$unavailable_reasons[[1L]], "interval_unavailable")
    if (scale == "ratio") {
      .margotrs_ratio_unavailable_error("ratio contrast unavailable: ", reason)
    }
    stop("contrast interval unavailable: ", reason, call. = FALSE)
  }
  lmtp_type <- if (scale == "difference") "additive" else "rr"
  tab <- data.frame(
    shift = df$policy_point[[1L]],
    ref = df$reference_point[[1L]],
    estimate = df$estimate[[1L]],
    std.error = df$std_error[[1L]],
    conf.low = df$ci_low[[1L]],
    conf.high = df$ci_high[[1L]],
    p.value = df$p_value[[1L]],
    interval_status = df$interval_status[[1L]],
    stringsAsFactors = FALSE
  )
  structure(
    list(type = lmtp_type, null = if (lmtp_type == "additive") 0 else 1, estimates = tab),
    class = "lmtp_contrast"
  )
}
