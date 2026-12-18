# LMTP modified treatment policy constructors and compiler

.margotrs_check_waves_subset <- function(waves) {
  if (is.null(waves)) return(NULL)
  if (!.margotrs_integer_levels(waves) || any(waves < 1L) || anyDuplicated(waves)) {
    stop("waves must be NULL or a vector of distinct positive integer occasion indices", call. = FALSE)
  }
  sort(as.integer(waves))
}

#' Construct an additive integer shift policy
#'
#' Shifts each discrete exposure level by `delta`, clamped to the endpoints of
#' `exposure_domain`. When `waves` is specified, unshifted occasions remain at
#' the identity map.
#'
#' @param delta Single finite integer shift (for example, `1L` or `-1L`).
#' @param waves Optional vector of positive integer occasion indices (1-based)
#'   on which to apply the shift. `NULL` applies the shift on every occasion.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_shift(1L)
#' margotrs_lmtp_policy_shift(1L, waves = 2L)
#' @export
margotrs_lmtp_policy_shift <- function(delta, waves = NULL) {
  if (!.margotrs_integer_levels(delta) || length(delta) != 1L) {
    stop("delta must be a single finite integer", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  structure(
    list(kind = "shift", delta = as.integer(unname(delta)), waves = waves),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a static regime policy
#'
#' Sets exposure to a single target integer `level` across all occasions (or on
#' the selected `waves`, leaving other occasions at identity).
#'
#' @param level Single integer exposure level belonging to `exposure_domain`.
#' @param waves Optional vector of positive integer occasion indices (1-based).
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_static(1L)
#' @export
margotrs_lmtp_policy_static <- function(level, waves = NULL) {
  if (!.margotrs_integer_levels(level) || length(level) != 1L) {
    stop("level must be a single finite integer", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  structure(
    list(kind = "static", level = as.integer(unname(level)), waves = waves),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a deterministic exposure map policy
#'
#' Maps each level of `exposure_domain` (by position) to a target integer level.
#' Supply either `images` (shared across occasions, optionally restricted to
#' `waves`) or `by_occasion` (one image vector per occasion).
#'
#' @param images Integer vector of length `length(exposure_domain)`.
#' @param by_occasion List of `T` integer image vectors, one per occasion.
#' @param waves Optional vector of positive integer occasion indices when using
#'   `images`; cannot be combined with `by_occasion`.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_map(images = c(1L, 2L, 3L, 3L))
#' @export
margotrs_lmtp_policy_map <- function(images = NULL, by_occasion = NULL, waves = NULL) {
  if (is.null(images) == is.null(by_occasion)) {
    stop("supply images or by_occasion", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  if (!is.null(by_occasion) && !is.null(waves)) {
    stop("waves cannot be combined with by_occasion", call. = FALSE)
  }
  check_vec <- function(x) {
    if (!.margotrs_integer_levels(x)) stop("expected integer policy images", call. = FALSE)
    as.integer(unname(x))
  }
  if (!is.null(images)) {
    return(structure(
      list(kind = "deterministic_map", images = check_vec(images), waves = waves),
      class = c("margotrs_lmtp_policy", "list")
    ))
  }
  if (!is.list(by_occasion) || !length(by_occasion)) {
    stop("expected one image vector per occasion", call. = FALSE)
  }
  structure(
    list(kind = "deterministic_map", by_occasion = unname(lapply(by_occasion, check_vec)), waves = NULL),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a stochastic transition kernel policy
#'
#' Defines a row-stochastic transition matrix over `exposure_domain`, either
#' shared across occasions (`matrix`, optionally restricted to `waves`) or
#' varying by occasion (`by_occasion`).
#'
#' @param matrix Square numeric row-stochastic matrix with dimensions matching
#'   `exposure_domain`.
#' @param by_occasion List of `T` square row-stochastic matrices.
#' @param waves Optional vector of positive integer occasion indices when using
#'   `matrix`; cannot be combined with `by_occasion`.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' K <- matrix(c(0.5, 0.5, 0.0, 1.0), nrow = 2, byrow = TRUE)
#' margotrs_lmtp_policy_kernel(matrix = K)
#' @export
margotrs_lmtp_policy_kernel <- function(matrix = NULL, by_occasion = NULL, waves = NULL) {
  if (is.null(matrix) == is.null(by_occasion)) {
    stop("supply matrix or by_occasion", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  if (!is.null(by_occasion) && !is.null(waves)) {
    stop("waves cannot be combined with by_occasion", call. = FALSE)
  }
  check_mat <- function(x) {
    if (!is.matrix(x) || !is.numeric(x) || !nrow(x) || nrow(x) != ncol(x) ||
        any(!is.finite(x) | x < 0 | x > 1) || any(abs(rowSums(x) - 1) > 1e-12)) {
      stop("expected a square row-stochastic matrix", call. = FALSE)
    }
    unname(x)
  }
  if (!is.null(matrix)) {
    return(structure(
      list(kind = "kernel", matrix = check_mat(matrix), waves = waves),
      class = c("margotrs_lmtp_policy", "list")
    ))
  }
  if (!is.list(by_occasion) || !length(by_occasion)) {
    stop("expected one matrix per occasion", call. = FALSE)
  }
  structure(
    list(kind = "kernel", by_occasion = unname(lapply(by_occasion, check_mat)), waves = NULL),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a Diaz-Williams risk-ratio incremental propensity score (IPSI) policy
#'
#' Implements the Diaz-Williams risk-ratio keep-or-set incremental propensity
#' score intervention (distinct from Kennedy odds-ratio IPSI). For a binary
#' exposure with treated level `treated_level`:
#' - `delta > 1` scales the untreated probability down by `1 / delta`;
#' - `0 < delta < 1` scales the treated probability down by `delta`;
#' - `delta == 1` is the identity policy.
#'
#' @param treated_level Single integer identifying the treated level in a
#'   binary `exposure_domain`.
#' @param delta Single positive finite numeric risk-ratio factor, or a numeric
#'   vector of length `T` (one per occasion).
#' @param waves Optional vector of positive integer occasion indices when
#'   `delta` is scalar; unshifted occasions receive `delta = 1`.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_risk_ratio_ipsi(treated_level = 1L, delta = 1.5)
#' @export
margotrs_lmtp_policy_risk_ratio_ipsi <- function(treated_level, delta, waves = NULL) {
  if (!.margotrs_integer_levels(treated_level) || length(treated_level) != 1L) {
    stop("treated_level must be a single integer", call. = FALSE)
  }
  if (!is.numeric(delta) || !is.null(dim(delta)) || !length(delta) ||
      any(!is.finite(delta) | delta <= 0)) {
    stop("delta must contain finite positive numbers", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  if (!is.null(waves) && length(delta) != 1L) {
    stop("waves requires a scalar delta", call. = FALSE)
  }
  structure(
    list(kind = "risk_ratio_ipsi", treated_level = as.integer(unname(treated_level)),
         delta = as.numeric(unname(delta)), waves = waves),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a natural-course (identity) policy for continuous exposures
#'
#' Evaluates the observed exposure without modification across all occasions.
#'
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_natural()
#' @export
margotrs_lmtp_policy_natural <- function() {
  structure(list(kind = "natural", waves = NULL), class = c("margotrs_lmtp_policy", "list"))
}

#' Construct an additive continuous-exposure shift policy
#'
#' Shifts a continuous exposure by `delta` on selected `waves` (or all
#' occasions). By default (`boundary = "keep"`), a guarded shift is applied:
#' observations whose shifted value would fall outside `[min, max]` retain
#' their natural exposure value, avoiding artificial singular boundary atoms.
#' Set `boundary = "clamp"` only when natural boundary atoms exist or when
#' paired with `allow_singular_shift = TRUE`.
#'
#' @param delta Single finite numeric shift or a numeric vector of length `T`
#'   (one per occasion).
#' @param min,max Numeric lower and upper feasibility bounds (default `-Inf`,
#'   `Inf`).
#' @param boundary `"keep"` (default guarded shift) or `"clamp"`.
#' @param waves Optional vector of positive integer occasion indices (1-based)
#'   when `delta` is scalar; unshifted occasions remain at identity.
#' @param allow_singular_shift Logical flag (default `FALSE`) overriding the
#'   engine's empirical singular-mass check when clamping onto an unoccupied
#'   boundary point.
#' @param label Optional character label recorded in compact reports.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_shift_continuous(delta = 0.5, max = 5.0)
#' @export
margotrs_lmtp_policy_shift_continuous <- function(
  delta,
  min = -Inf,
  max = Inf,
  boundary = c("keep", "clamp"),
  waves = NULL,
  allow_singular_shift = FALSE,
  label = NULL
) {
  if (!is.numeric(delta) || !is.null(dim(delta)) || !length(delta) || any(!is.finite(delta))) {
    stop("delta must contain finite numeric values", call. = FALSE)
  }
  if (!is.numeric(min) || length(min) != 1L || is.na(min) ||
      !is.numeric(max) || length(max) != 1L || is.na(max) || min > max) {
    stop("min and max must be non-missing scalars with min <= max", call. = FALSE)
  }
  boundary <- match.arg(boundary)
  waves <- .margotrs_check_waves_subset(waves)
  if (!is.null(waves) && length(delta) != 1L) {
    stop("waves requires a scalar delta", call. = FALSE)
  }
  .margotrs_flag(allow_singular_shift, "allow_singular_shift")
  if (!is.null(label) && (!is.character(label) || length(label) != 1L || is.na(label) || !nzchar(label))) {
    stop("label must be NULL or a nonempty character scalar", call. = FALSE)
  }
  structure(
    list(
      kind = "shift_continuous",
      delta = as.numeric(unname(delta)),
      min = as.numeric(min),
      max = as.numeric(max),
      boundary = boundary,
      waves = waves,
      allow_singular_shift = isTRUE(allow_singular_shift),
      label = label
    ),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a continuous-exposure threshold policy
#'
#' Truncates exposure into `[lower, upper]` (`pmin(pmax(a, lower), upper)`) and
#' marks observations outside `[lower, upper]` as structural zeros (`r_t = 0`).
#' Note that a threshold onto a point with zero natural probability mass is
#' singular and is refused by default unless `allow_singular_shift = TRUE`.
#'
#' @param lower,upper Numeric threshold bounds (default `-Inf`, `Inf`); at
#'   least one must be finite.
#' @param waves Optional vector of positive integer occasion indices (1-based).
#' @param allow_singular_shift Logical flag (default `FALSE`).
#' @param label Optional character label recorded in compact reports.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_threshold(lower = 1.0)
#' @export
margotrs_lmtp_policy_threshold <- function(
  lower = -Inf,
  upper = Inf,
  waves = NULL,
  allow_singular_shift = FALSE,
  label = NULL
) {
  if (!is.numeric(lower) || length(lower) != 1L || is.na(lower) ||
      !is.numeric(upper) || length(upper) != 1L || is.na(upper) || lower > upper) {
    stop("lower and upper must be non-missing scalars with lower <= upper", call. = FALSE)
  }
  if (!is.finite(lower) && !is.finite(upper)) {
    stop("supply at least one finite lower or upper threshold", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  .margotrs_flag(allow_singular_shift, "allow_singular_shift")
  if (!is.null(label) && (!is.character(label) || length(label) != 1L || is.na(label) || !nzchar(label))) {
    stop("label must be NULL or a nonempty character scalar", call. = FALSE)
  }
  structure(
    list(
      kind = "threshold",
      lower = as.numeric(lower),
      upper = as.numeric(upper),
      waves = waves,
      allow_singular_shift = isTRUE(allow_singular_shift),
      label = label
    ),
    class = c("margotrs_lmtp_policy", "list")
  )
}

#' Construct a custom `lmtp`-style continuous policy function
#'
#' Wraps a deterministic row-local function `fn(data, trt)` for continuous
#' exposures. At each active occasion `t`, `fn` receives a data frame restricted
#' to the reached rows, declared pre-exposure history columns `H_t`, and the
#' current exposure column `trt`, and compilation checks row-local invariance on
#' a small prefix slice to reject cross-row aggregations (such as sample means).
#' User closures should not capture full-sample or future data from their
#' enclosing environment.
#'
#' @param fn Function with signature `function(data, trt)` returning a finite
#'   numeric vector of length `nrow(data)`.
#' @param waves Optional vector of positive integer occasion indices (1-based).
#' @param allow_singular_shift Logical flag (default `FALSE`).
#' @param label Optional character label recorded in compact reports.
#' @return A `"margotrs_lmtp_policy"` object.
#' @examples
#' margotrs_lmtp_policy_fn(function(data, trt) pmin(data[[trt]] + 0.5, 5.0))
#' @export
margotrs_lmtp_policy_fn <- function(
  fn,
  waves = NULL,
  allow_singular_shift = FALSE,
  label = NULL
) {
  if (!is.function(fn)) {
    stop("fn must be a function(data, trt)", call. = FALSE)
  }
  waves <- .margotrs_check_waves_subset(waves)
  .margotrs_flag(allow_singular_shift, "allow_singular_shift")
  if (!is.null(label) && (!is.character(label) || length(label) != 1L || is.na(label) || !nzchar(label))) {
    stop("label must be NULL or a nonempty character scalar", call. = FALSE)
  }
  structure(
    list(
      kind = "policy_fn",
      fn = fn,
      waves = waves,
      allow_singular_shift = isTRUE(allow_singular_shift),
      label = label
    ),
    class = c("margotrs_lmtp_policy", "list")
  )
}

.margotrs_policy_def_json <- function(pol, compiled, waves, exposure_type = "discrete",
                                      exposure_domain = NULL) {
  # Canonical, data-independent policy summary (never cohort shifted-exposure arrays
  # and never user closure source) including resolved active waves and exposure domain.
  w_int <- as.integer(waves)
  if (w_int == 0L) {
    return(as.character(jsonlite::toJSON(
      list(exposure_type = "censoring_only", waves = 0L, kind = "censoring_only"),
      auto_unbox = TRUE, digits = NA, null = "null"
    )))
  }
  all_waves <- seq_len(w_int)
  if (identical(exposure_type, "continuous")) {
    if (is.null(pol) || identical(pol$kind, "natural") || identical(compiled$kind, "natural")) {
      obj <- list(exposure_type = "continuous", waves = w_int, kind = "natural")
    } else if (identical(pol$kind, "shift_continuous")) {
      act_w <- if (is.null(pol$waves)) all_waves else as.integer(pol$waves)
      delta_vec <- if (length(pol$delta) == 1L) rep(as.numeric(pol$delta), length(act_w)) else as.numeric(pol$delta)
      obj <- list(
        exposure_type = "continuous", waves = w_int,
        kind = "shift_continuous", delta = delta_vec, min = pol$min, max = pol$max,
        boundary = pol$boundary, active_waves = act_w,
        allow_singular_shift = isTRUE(pol$allow_singular_shift)
      )
    } else if (identical(pol$kind, "threshold")) {
      act_w <- if (is.null(pol$waves)) all_waves else as.integer(pol$waves)
      obj <- list(
        exposure_type = "continuous", waves = w_int,
        kind = "threshold", lower = pol$lower, upper = pol$upper,
        active_waves = act_w, allow_singular_shift = isTRUE(pol$allow_singular_shift)
      )
    } else {
      # Custom user closures (policy_fn) cannot be canonically compared across environments
      # without risking closure-captured data or literal leaks into manifest.json.
      return(NA_character_)
    }
  } else {
    obj <- list(
      exposure_type = "discrete",
      waves = w_int,
      exposure_domain = as.integer(exposure_domain),
      compiled = compiled
    )
  }
  as.character(jsonlite::toJSON(obj, auto_unbox = TRUE, digits = NA, null = "null"))
}

#' @export
print.margotrs_lmtp_policy <- function(x, ...) {
  w_str <- if (is.null(x$waves)) "all occasions" else paste0("waves ", paste(x$waves, collapse = ","))
  switch(x$kind,
    shift = cat("margotrs LMTP policy: shift (", sprintf("%+d", x$delta), "; ", w_str, ")\n", sep = ""),
    static = cat("margotrs LMTP policy: static (level = ", x$level, "; ", w_str, ")\n", sep = ""),
    deterministic_map = cat("margotrs LMTP policy: deterministic_map (",
                            if (!is.null(x$by_occasion)) paste0(length(x$by_occasion), " occasions") else w_str,
                            ")\n", sep = ""),
    kernel = cat("margotrs LMTP policy: kernel (",
                 if (!is.null(x$by_occasion)) paste0(length(x$by_occasion), " occasions") else w_str,
                 ")\n", sep = ""),
    risk_ratio_ipsi = cat("margotrs LMTP policy: risk_ratio_ipsi (treated = ", x$treated_level,
                          ", delta = ", paste(format(x$delta), collapse = ","),
                          if (!is.null(x$waves)) paste0("; ", w_str) else "", ")\n", sep = ""),
    natural = cat("margotrs LMTP policy: natural (identity)\n"),
    shift_continuous = cat("margotrs LMTP policy: shift_continuous (delta = ",
                           paste(format(x$delta), collapse = ","), ", boundary = ", x$boundary,
                           "; ", w_str, ")\n", sep = ""),
    threshold = cat("margotrs LMTP policy: threshold ([", format(x$lower), ", ", format(x$upper),
                    "]; ", w_str, ")\n", sep = ""),
    policy_fn = cat("margotrs LMTP policy: policy_fn (",
                    if (!is.null(x$label)) paste0(x$label, "; ") else "", w_str, ")\n", sep = ""),
    cat("margotrs LMTP policy: ", x$kind, "\n", sep = "")
  )
  invisible(x)
}

# internal policy compilation into Rust schema-v2 tagged PolicyInput

.margotrs_policy_natural_wire <- function(domain) {
  list(kind = "deterministic_map", images = I(as.integer(unname(domain))))
}

.margotrs_policy_is_positional <- function(policy) {
  if (!inherits(policy, "margotrs_lmtp_policy")) return(TRUE)
  !identical(policy$kind, "risk_ratio_ipsi")
}

.margotrs_compile_policy <- function(policy, domain, waves) {
  if (!inherits(policy, "margotrs_lmtp_policy")) {
    stop("policies must be constructed with margotrs_lmtp_policy_*()", call. = FALSE)
  }
  domain <- as.integer(unname(domain))
  if (!is.null(policy$waves) && any(policy$waves > waves)) {
    stop("policy waves exceed occasion count T = ", waves, call. = FALSE)
  }
  expand_waves <- function(active_val, identity_val, subset) {
    if (is.null(subset) || length(subset) == waves) return(NULL)
    out <- rep(list(identity_val), waves)
    for (w in subset) out[[w]] <- active_val
    out
  }
  if (identical(policy$kind, "shift")) {
    shifted <- pmin(pmax(domain + policy$delta, min(domain)), max(domain))
    if (!all(shifted %in% domain)) {
      stop("additive shift by ", policy$delta,
           " leaves declared exposure_domain; use margotrs_lmtp_policy_map() for gapped domains",
           call. = FALSE)
    }
    by_occ <- expand_waves(I(as.integer(shifted)), I(domain), policy$waves)
    if (!is.null(by_occ)) {
      return(list(kind = "deterministic_map", by_occasion = by_occ))
    }
    return(list(kind = "deterministic_map", images = I(as.integer(shifted))))
  }
  if (identical(policy$kind, "static")) {
    if (!policy$level %in% domain) {
      stop("static policy level ", policy$level, " is not in exposure_domain", call. = FALSE)
    }
    imgs <- rep(as.integer(policy$level), length(domain))
    by_occ <- expand_waves(I(imgs), I(domain), policy$waves)
    if (!is.null(by_occ)) {
      return(list(kind = "deterministic_map", by_occasion = by_occ))
    }
    return(list(kind = "deterministic_map", images = I(imgs)))
  }
  if (identical(policy$kind, "deterministic_map")) {
    check_img <- function(x) {
      if (length(x) != length(domain) || !all(x %in% domain)) {
        stop("invalid policy images for exposure_domain", call. = FALSE)
      }
      I(as.integer(unname(x)))
    }
    if (!is.null(policy$by_occasion)) {
      if (length(policy$by_occasion) != waves) {
        stop("by_occasion deterministic_map must have length T = ", waves, call. = FALSE)
      }
      return(list(kind = "deterministic_map", by_occasion = lapply(policy$by_occasion, check_img)))
    }
    imgs <- check_img(policy$images)
    by_occ <- expand_waves(imgs, I(domain), policy$waves)
    if (!is.null(by_occ)) {
      return(list(kind = "deterministic_map", by_occasion = by_occ))
    }
    return(list(kind = "deterministic_map", images = imgs))
  }
  if (identical(policy$kind, "kernel")) {
    to_rows <- function(m) {
      if (nrow(m) != length(domain) || ncol(m) != length(domain)) {
        stop("kernel dimensions differ from exposure_domain", call. = FALSE)
      }
      lapply(seq_len(nrow(m)), function(i) I(as.numeric(unname(m[i, ]))))
    }
    if (!is.null(policy$by_occasion)) {
      if (length(policy$by_occasion) != waves) {
        stop("by_occasion kernel must have length T = ", waves, call. = FALSE)
      }
      return(list(kind = "kernel", by_occasion = lapply(policy$by_occasion, to_rows)))
    }
    rows <- to_rows(policy$matrix)
    id_rows <- to_rows(diag(nrow = length(domain)))
    by_occ <- expand_waves(rows, id_rows, policy$waves)
    if (!is.null(by_occ)) {
      return(list(kind = "kernel", by_occasion = by_occ))
    }
    return(list(kind = "kernel", matrix = rows))
  }
  if (identical(policy$kind, "risk_ratio_ipsi")) {
    if (length(domain) != 2L || !policy$treated_level %in% domain) {
      stop("risk_ratio_ipsi requires a binary exposure_domain containing treated_level", call. = FALSE)
    }
    if (!is.null(policy$waves)) {
      dvec <- rep(1, waves)
      dvec[policy$waves] <- policy$delta[[1L]]
      return(list(kind = "risk_ratio_ipsi", treated_level = policy$treated_level,
                  delta = if (waves == 1L) dvec[[1L]] else I(dvec)))
    }
    if (!length(policy$delta) %in% c(1L, waves)) {
      stop("risk_ratio_ipsi delta must be scalar or length T = ", waves, call. = FALSE)
    }
    return(list(
      kind = "risk_ratio_ipsi",
      treated_level = policy$treated_level,
      delta = if (length(policy$delta) == 1L) policy$delta[[1L]] else I(policy$delta)
    ))
  }
  if (identical(policy$kind, "natural")) {
    return(.margotrs_policy_natural_wire(domain))
  }
  if (policy$kind %in% c("shift_continuous", "threshold", "policy_fn")) {
    stop("continuous policy '", policy$kind, "' cannot be used with a discrete exposure spec", call. = FALSE)
  }
  stop("unknown policy kind: ", policy$kind, call. = FALSE)
}

.margotrs_compile_continuous_policy <- function(policy, spec, reached_list = NULL) {
  if (!inherits(policy, "margotrs_lmtp_policy")) {
    stop("policies must be constructed with margotrs_lmtp_policy_*()", call. = FALSE)
  }
  if (!policy$kind %in% c("natural", "shift_continuous", "threshold", "policy_fn")) {
    stop("discrete policy '", policy$kind, "' cannot be used with a continuous exposure spec", call. = FALSE)
  }
  waves <- if (!is.null(spec$waves)) spec$waves else spec$exposure_waves
  n <- spec$n_participants
  if (!is.null(policy$waves) && any(policy$waves > waves)) {
    stop("policy waves exceed occasion count T = ", waves, call. = FALSE)
  }
  if (identical(policy$kind, "natural")) {
    return(list(kind = "natural"))
  }
  active_waves <- if (is.null(policy$waves)) seq_len(waves) else policy$waves
  data <- spec$data
  if (is.null(reached_list)) {
    reached_list <- vector("list", waves)
    for (t in seq_len(waves)) {
      reached_list[[t]] <- if (t == 1L || is.null(spec$censoring)) {
        rep(TRUE, n)
      } else {
        as.logical(data[[spec$censoring[[t - 1L]]]])
      }
    }
  }
  values <- vector("list", waves)
  sz_list <- vector("list", waves)
  any_sz <- FALSE
  for (t in seq_len(waves)) {
    if (!t %in% active_waves) {
      values[t] <- list(NULL)
      sz_list[t] <- list(NULL)
      next
    }
    reached <- reached_list[[t]]
    trt_col <- spec$exposures[[t]]
    obs <- as.numeric(data[[trt_col]])
    a_r <- obs[reached]
    sz_r <- NULL
    if (identical(policy$kind, "shift_continuous")) {
      if (!length(policy$delta) %in% c(1L, waves)) {
        stop("shift_continuous delta must be scalar or length T = ", waves, call. = FALSE)
      }
      d_t <- if (length(policy$delta) == 1L) policy$delta[[1L]] else policy$delta[[t]]
      cand <- a_r + d_t
      if (identical(policy$boundary, "keep")) {
        in_bounds <- cand >= policy$min & cand <= policy$max
        sh_r <- ifelse(in_bounds, cand, a_r)
      } else {
        sh_r <- pmin(pmax(cand, policy$min), policy$max)
      }
    } else if (identical(policy$kind, "threshold")) {
      sh_r <- pmin(pmax(a_r, policy$lower), policy$upper)
      sz_r <- (a_r < policy$lower) | (a_r > policy$upper)
    } else if (identical(policy$kind, "policy_fn")) {
      # restrict data strictly to reached rows, declared H_t, and current trt
      hist_cols <- character(0)
      if (t > 1L) hist_cols <- c(hist_cols, spec$exposures[seq_len(t - 1L)])
      for (k in seq_len(t)) hist_cols <- c(hist_cols, spec$covariates_by_occasion[[k]])
      allowed_cols <- unique(c(hist_cols, trt_col))
      sub_df <- data[reached, allowed_cols, drop = FALSE]
      sh_r <- policy$fn(sub_df, trt_col)
      if (!is.numeric(sh_r) || !is.null(dim(sh_r)) || length(sh_r) != sum(reached) || any(!is.finite(sh_r))) {
        stop("policy_fn must return a finite numeric vector of length sum(reached) at occasion ", t, call. = FALSE)
      }
      sh_r <- as.numeric(unname(sh_r))
      if (nrow(sub_df) >= 4L) {
        probe <- policy$fn(sub_df[seq_len(2L), , drop = FALSE], trt_col)
        if (!is.numeric(probe) || length(probe) != 2L || any(!is.finite(probe)) ||
            any(abs(as.numeric(probe) - sh_r[seq_len(2L)]) > 1e-12)) {
          stop(
            "policy_fn must be strictly row-local (evaluation on a 2-row subset differed from the full reached frame at occasion ",
            t,
            "); do not compute sample-wide statistics across rows",
            call. = FALSE
          )
        }
      }
    }
    if (any(!is.finite(sh_r))) {
      stop("continuous policy produced non-finite values at occasion ", t, call. = FALSE)
    }
    has_sz_t <- !is.null(sz_r) && any(sz_r)
    if (all(sh_r == a_r) && !has_sz_t) {
      values[t] <- list(NULL)
      sz_list[t] <- list(NULL)
    } else {
      full_v <- rep(NA_real_, n)
      full_v[reached] <- sh_r
      values[[t]] <- full_v
      if (has_sz_t) {
        full_sz <- rep(FALSE, n)
        full_sz[reached] <- sz_r
        sz_list[[t]] <- full_sz
        any_sz <- TRUE
      } else {
        sz_list[t] <- list(NULL)
      }
    }
  }
  out <- list(
    kind = "shifted_exposure",
    values = values,
    allow_singular_shift = isTRUE(policy$allow_singular_shift)
  )
  if (any_sz) out$structural_zero <- sz_list
  if (!is.null(policy$label)) out$label <- policy$label
  out
}

.margotrs_is_identity_wire <- function(wire, domain) {
  if (identical(wire$kind, "natural")) return(TRUE)
  if (identical(wire$kind, "shifted_exposure")) {
    return(all(vapply(wire$values, is.null, logical(1L))))
  }
  domain <- as.integer(unname(domain))
  switch(wire$kind,
    deterministic_map = {
      if (!is.null(wire$images)) all(as.integer(wire$images) == domain)
      else all(vapply(wire$by_occasion, function(v) all(as.integer(v) == domain), logical(1L)))
    },
    risk_ratio_ipsi = all(as.numeric(wire$delta) == 1),
    kernel = {
      mats <- if (!is.null(wire$matrix)) list(wire$matrix) else wire$by_occasion
      id_mat <- diag(nrow = length(domain))
      all(vapply(mats, function(rows) all(do.call(rbind, lapply(rows, as.numeric)) == id_mat), logical(1L)))
    },
    FALSE
  )
}
