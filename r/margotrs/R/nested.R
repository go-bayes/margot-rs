#' Build a stacked / nested target-trial LMTP specification
#'
#' Convenience constructor wrapping [margotrs_lmtp_spec()] for stacked or
#' emulated nested target trials where the same individual (`person`) may enter
#' multiple eligible trial starts (`trial`). Enforces unique `(person, trial)`
#' pairs, clusters cross-fitting and influence-function inference by `person`,
#' includes the trial-origin column as a baseline covariate, and supports
#' explicit target-trial weighting.
#'
#' @param data Data frame containing one row per eligible person-trial.
#' @param person Character column name identifying unique individuals (passed
#'   as `cluster` to [margotrs_lmtp_spec()]).
#' @param trial Character column name identifying trial start / origin. Numeric
#'   or integer columns are added directly to `baseline`; character or factor
#'   columns are one-hot encoded into numeric baseline indicator columns
#'   (omitting the reference level) and replace any direct references to `trial`
#'   in `baseline` or `weight_dependencies`.
#' @param exposures Character vector of exposure column names (`A1`, ..., `AT`),
#'   or `NULL` for censoring-only (`T = 1`) specifications.
#' @param id Optional character column name for unique person-trial row IDs.
#'   When `NULL` (default), a collision-free `.margotrs_row_id` column is
#'   constructed from `person` and `trial`, and separate `outcome_data` frames
#'   may join either on `.margotrs_row_id` or directly on `(person, trial)`.
#' @param trial_weighting How to weight stacked person-trial rows:
#'   - `"supplied"` (default): keeps the supplied `weight` column (or equal
#'     unit weights when `weight = NULL`) untouched. When row weights are fixed
#'     at each trial's baseline (e.g. unit weights or known survey weights),
#'     clustered Hajek influence-function intervals for the stacked
#'     person-trial estimand are nominal.
#'   - `"equal_per_trial"`: normalises base weights within each trial origin
#'     `s` so trial `s` carries exact mixture mass `trial_weights[s]` (default
#'     `1 / S` per trial start). Because sample-estimated trial totals enter
#'     the weight denominators, `weight_mechanism` defaults to `"estimated"`,
#'     producing exact fixed-mixture point estimates while withholding nominal
#'     pooled-weight intervals unless explicitly overridden.
#' @param trial_weights Optional positive numeric vector of target mixture
#'   weights across trial origins (only used when
#'   `trial_weighting = "equal_per_trial"`). If named, names must match the
#'   unique values of `trial`; if unnamed, entries align with numerically
#'   sorted numeric/integer trials, `levels(trial)` (present levels) for
#'   factors, or byte-sorted labels for character columns. Normalised
#'   internally to sum to 1.
#' @param exposure_domain Optional integer vector of discrete exposure levels
#'   (must be `NULL` when `exposure_type = "continuous"`).
#' @param baseline Character vector of baseline covariate column names. The
#'   trial-origin covariate(s) are automatically included if absent.
#' @param time_varying Optional list of length `T - 1` of time-varying
#'   covariate column names.
#' @param censoring Optional character vector of length `T - 1` of retention
#'   mask column names.
#' @param weight Optional character name of an existing positive numeric base
#'   weight column. When `trial_weighting == "equal_per_trial"`, the adjusted
#'   stacked weight is written to `.margotrs_nested_weight` on the spec's
#'   internal data copy.
#' @param weight_mechanism Optional weight mechanism string (defaults to
#'   `"estimated"` when `trial_weighting == "equal_per_trial"`).
#' @param weight_dependencies Optional character vector of covariate names on
#'   which the weights depend (automatically includes the trial-origin
#'   covariate(s) when `trial_weighting == "equal_per_trial"`).
#' @param original_missingness Optional missingness specification passed to
#'   [margotrs_lmtp_spec()].
#' @param observation_reason Optional observation reason specification passed
#'   to [margotrs_lmtp_spec()].
#' @param exposure_type `"discrete"` (default) or `"continuous"`.
#' @return A `"margotrs_lmtp_spec"` object with an additional `$nested` metadata
#'   entry recording trial origin, weighting scheme, and target mixture weights.
#' @examples
#' df <- data.frame(
#'   person = rep(paste0("u", 1:6), each = 2),
#'   trial = rep(1:2, times = 6),
#'   w = rep(seq(-1, 1, length.out = 6), each = 2),
#'   a1 = rep(c(0L, 1L), 6)
#' )
#' spec <- margotrs_lmtp_nested_spec(
#'   data = df, person = "person", trial = "trial",
#'   exposures = "a1", exposure_domain = 0:1, baseline = "w"
#' )
#' print(spec)
#' @export
margotrs_lmtp_nested_spec <- function(
  data,
  person,
  trial,
  exposures = NULL,
  id = NULL,
  trial_weighting = c("supplied", "equal_per_trial"),
  trial_weights = NULL,
  exposure_domain = NULL,
  baseline = character(0),
  time_varying = NULL,
  censoring = NULL,
  weight = NULL,
  weight_mechanism = NULL,
  weight_dependencies = NULL,
  original_missingness = NULL,
  observation_reason = NULL,
  exposure_type = c("discrete", "continuous")
) {
  if (!is.data.frame(data) || nrow(data) == 0L) {
    stop("data must be a nonempty data frame", call. = FALSE)
  }
  .margotrs_col(data, person, "person")
  .margotrs_col(data, trial, "trial")
  trial_weighting <- match.arg(trial_weighting)
  exposure_type <- match.arg(exposure_type)

  p_raw <- data[[person]]
  t_raw <- data[[trial]]
  if (anyNA(p_raw) || any(!nzchar(as.character(p_raw)))) {
    stop("person column must not contain missing or empty values", call. = FALSE)
  }
  if (anyNA(t_raw) || any(!nzchar(as.character(t_raw)))) {
    stop("trial column must not contain missing or empty values", call. = FALSE)
  }
  p_chr <- .margotrs_format_ids(p_raw, person)
  t_chr <- .margotrs_format_ids(t_raw, trial)
  n_persons <- length(unique(p_chr))
  if (n_persons < 2L) {
    stop("stacked nested trials require at least 2 distinct persons in '", person, "'", call. = FALSE)
  }
  if (n_persons == nrow(data)) {
    warning("each person appears only once; cluster inference reduces to participant-level inference",
            call. = FALSE)
  }

  # Always validate (person, trial) uniqueness using collision-free length-prefixed keys.
  pair_key <- .margotrs_nested_row_id(p_chr, t_chr)
  if (anyDuplicated(pair_key)) {
    stop("duplicate (person, trial) pairs found in stacked data", call. = FALSE)
  }

  work <- data
  auto_id <- is.null(id)
  if (auto_id) {
    id_col <- ".margotrs_row_id"
    while (id_col %in% names(work)) id_col <- paste0(id_col, "_")
    work[[id_col]] <- pair_key
  } else {
    .margotrs_col(work, id, "id")
    id_col <- id
  }

  # Order unique trial origins canonically by their native type (never string-sorting numbers).
  if (is.numeric(t_raw) || is.integer(t_raw)) {
    uniq_vals <- sort(unique(t_raw))
    uniq_trials <- .margotrs_format_ids(uniq_vals, trial)
  } else if (is.factor(t_raw)) {
    present <- unique(t_chr)
    uniq_trials <- levels(t_raw)[levels(t_raw) %in% present]
  } else if (is.logical(t_raw)) {
    uniq_vals <- sort(unique(t_raw))
    uniq_trials <- as.character(uniq_vals)
  } else {
    uniq_trials <- sort(unique(t_chr), method = "radix")
  }
  n_trials <- length(uniq_trials)

  # Ensure trial origin is represented as numeric baseline covariate(s).
  trial_cov_cols <- character(0)
  replace_trial_ref <- function(cols) {
    cols <- as.character(cols)
    if (length(cols) == 0L) return(character(0))
    out <- character(0)
    for (nm in cols) {
      if (identical(nm, trial)) {
        out <- c(out, trial_cov_cols)
      } else {
        out <- c(out, nm)
      }
    }
    unique(out)
  }
  if (is.numeric(t_raw) || is.integer(t_raw) || is.logical(t_raw)) {
    work[[trial]] <- as.numeric(t_raw)
    trial_cov_cols <- trial
  } else if (n_trials >= 2L) {
    for (lv in uniq_trials[-1L]) {
      cname <- paste0(trial, "_", gsub("[^A-Za-z0-9_]", "_", lv))
      while (cname %in% names(work)) cname <- paste0(cname, "_")
      work[[cname]] <- as.numeric(t_chr == lv)
      trial_cov_cols <- c(trial_cov_cols, cname)
    }
  }
  baseline_out <- unique(c(replace_trial_ref(baseline), trial_cov_cols))

  # Validate base weights before coercion (reject factors/non-numeric columns).
  base_w <- if (is.null(weight)) {
    rep(1.0, nrow(work))
  } else {
    .margotrs_col(work, weight, "weight")
    w_raw <- work[[weight]]
    if (!is.numeric(w_raw) || is.factor(w_raw)) {
      stop("weight column '", weight, "' must be numeric (not a factor or character)", call. = FALSE)
    }
    w_in <- as.numeric(w_raw)
    if (any(!is.finite(w_in) | w_in <= 0)) {
      stop("weight column must contain positive finite numbers", call. = FALSE)
    }
    w_in
  }

  pi_map <- NULL
  weight_col <- weight
  wm_out <- weight_mechanism
  wd_out <- if (is.null(weight_dependencies)) NULL else replace_trial_ref(weight_dependencies)

  if (identical(trial_weighting, "supplied")) {
    if (!is.null(trial_weights)) {
      stop("trial_weights is only supported when trial_weighting = 'equal_per_trial'", call. = FALSE)
    }
  } else if (identical(trial_weighting, "equal_per_trial")) {
    if (is.null(trial_weights)) {
      pi_map <- stats::setNames(rep(1.0 / n_trials, n_trials), uniq_trials)
    } else {
      if (!is.numeric(trial_weights) || is.factor(trial_weights)) {
        stop("trial_weights must be a positive finite numeric vector", call. = FALSE)
      }
      tw <- as.numeric(trial_weights)
      if (length(tw) != n_trials || any(!is.finite(tw) | tw <= 0)) {
        stop("trial_weights must be a positive finite numeric vector of length ", n_trials, call. = FALSE)
      }
      tw <- tw / sum(tw)
      if (!is.null(names(trial_weights))) {
        if (!setequal(names(trial_weights), uniq_trials)) {
          stop("names(trial_weights) must match the unique values of '", trial, "'", call. = FALSE)
        }
        pi_map <- stats::setNames(tw[match(uniq_trials, names(trial_weights))], uniq_trials)
      } else {
        pi_map <- stats::setNames(tw, uniq_trials)
      }
    }
    adj_w <- numeric(nrow(work))
    for (tr in uniq_trials) {
      idx <- which(t_chr == tr)
      adj_w[idx] <- base_w[idx] * (nrow(work) * pi_map[[tr]] / sum(base_w[idx]))
    }
    w_col <- ".margotrs_nested_weight"
    while (w_col %in% names(work)) w_col <- paste0(w_col, "_")
    work[[w_col]] <- adj_w
    weight_col <- w_col
    # Sample-estimated trial counts W_s enter the denominator; never permit known_baseline_rule.
    if (identical(wm_out, "known_baseline_rule")) {
      stop(
        "weight_mechanism = 'known_baseline_rule' is invalid under trial_weighting = 'equal_per_trial' ",
        "because sample-estimated trial totals enter the weight denominators; use 'estimated' (default) ",
        "or supply fixed baseline weights with trial_weighting = 'supplied'",
        call. = FALSE
      )
    }
    if (is.null(wm_out)) wm_out <- "estimated"
    wd_out <- unique(c(as.character(wd_out), trial_cov_cols))
  }

  spec <- margotrs_lmtp_spec(
    data = work,
    id = id_col,
    exposures = exposures,
    exposure_domain = exposure_domain,
    baseline = baseline_out,
    time_varying = time_varying,
    censoring = censoring,
    weight = weight_col,
    weight_mechanism = wm_out,
    weight_dependencies = wd_out,
    cluster = person,
    original_missingness = original_missingness,
    observation_reason = observation_reason,
    exposure_type = exposure_type
  )
  spec$nested <- list(
    person = person,
    trial = trial,
    auto_id = auto_id,
    trial_covariates = trial_cov_cols,
    n_trials = n_trials,
    trial_weighting = trial_weighting,
    trial_weights = pi_map
  )
  spec
}
