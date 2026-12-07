#' Build a stacked / nested target-trial LMTP specification
#'
#' Convenience constructor wrapping [margotrs_lmtp_spec()] for stacked or
#' emulated nested target trials where the same individual (`person`) may enter
#' multiple eligible trial starts (`trial`). Enforces unique person-trial row
#' identifiers, clusters cross-fitting and influence-function inference by
#' `person`, includes the trial-origin column as a baseline covariate, and
#' computes explicit target-trial averaging weights.
#'
#' @param data Data frame containing one row per eligible person-trial.
#' @param person Character column name identifying unique individuals (passed
#'   as `cluster` to [margotrs_lmtp_spec()]).
#' @param trial Character column name identifying trial start / origin. Numeric
#'   or integer columns are added directly to `baseline`; character or factor
#'   columns are one-hot encoded into numeric baseline indicator columns
#'   (omitting the reference level).
#' @param exposures Character vector of exposure column names (`A1`, ..., `AT`),
#'   or `NULL` for censoring-only (`T = 1`) specifications.
#' @param id Optional character column name for unique person-trial row IDs.
#'   When `NULL` (default), a unique `.margotrs_row_id` column is constructed
#'   from `person` and `trial` (failing if duplicate `(person, trial)` pairs
#'   exist).
#' @param trial_weighting How to weight stacked person-trial rows:
#'   - `"equal_per_trial"` (default): normalises base weights within each trial
#'     origin `s` so trial `s` carries exact mixture mass `trial_weights[s]`
#'     (default `1 / S` per trial start), preventing frequent participants from
#'     dominating the pooled estimand.
#'   - `"equal_per_person"`: divides each row's base weight by that person's
#'     number of entered trials `m_c` (rescaled to mean 1), giving equal weight
#'     per unique person.
#'   - `"supplied"`: keeps the supplied `weight` column (or equal weights when
#'     `weight = NULL`) untouched.
#' @param trial_weights Optional positive numeric vector of target mixture
#'   weights across trial origins (only used when
#'   `trial_weighting = "equal_per_trial"`). If named, names must match the
#'   unique values of `trial`; otherwise length must match the number of sorted
#'   unique trial origins. Normalised internally to sum to 1.
#' @param exposure_domain Optional integer vector of discrete exposure levels
#'   (must be `NULL` when `exposure_type = "continuous"`).
#' @param baseline Character vector of baseline covariate column names. The
#'   trial-origin covariate(s) are automatically included if absent.
#' @param time_varying Optional list of length `T - 1` of time-varying
#'   covariate column names.
#' @param censoring Optional character vector of length `T - 1` of retention
#'   mask column names.
#' @param weight Optional character name of an existing positive base weight
#'   column. When `trial_weighting != "supplied"`, the adjusted stacked weight
#'   is written to `.margotrs_nested_weight` on the spec's internal data copy.
#' @param weight_mechanism Optional weight mechanism string (defaults to
#'   `"known_baseline_rule"` when `trial_weighting != "supplied"`).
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
#' @export
margotrs_lmtp_nested_spec <- function(
  data,
  person,
  trial,
  exposures = NULL,
  id = NULL,
  trial_weighting = c("equal_per_trial", "equal_per_person", "supplied"),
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
  p_chr <- as.character(p_raw)
  t_chr <- as.character(t_raw)
  n_persons <- length(unique(p_chr))
  if (n_persons < 2L) {
    stop("stacked nested trials require at least 2 distinct persons in '", person, "'", call. = FALSE)
  }
  if (n_persons == nrow(data)) {
    warning("each person appears only once; cluster inference reduces to participant-level inference",
            call. = FALSE)
  }

  work <- data
  if (is.null(id)) {
    row_id <- paste0(p_chr, "__trial_", t_chr)
    if (anyDuplicated(row_id)) {
      stop("duplicate (person, trial) pairs found; supply an explicit unique 'id' column", call. = FALSE)
    }
    id_col <- ".margotrs_row_id"
    while (id_col %in% names(work)) id_col <- paste0(id_col, "_")
    work[[id_col]] <- row_id
  } else {
    .margotrs_col(work, id, "id")
    id_col <- id
  }

  # Ensure trial origin is represented as numeric baseline covariate(s)
  trial_cov_cols <- character(0)
  if (is.numeric(t_raw) || is.integer(t_raw) || is.logical(t_raw)) {
    work[[trial]] <- as.numeric(t_raw)
    trial_cov_cols <- trial
  } else {
    levels_t <- sort(unique(t_chr))
    if (length(levels_t) >= 2L) {
      for (lv in levels_t[-1L]) {
        cname <- paste0(trial, "_", gsub("[^A-Za-z0-9_]", "_", lv))
        while (cname %in% names(work)) cname <- paste0(cname, "_")
        work[[cname]] <- as.numeric(t_chr == lv)
        trial_cov_cols <- c(trial_cov_cols, cname)
      }
    }
  }
  baseline_out <- unique(c(as.character(baseline), trial_cov_cols))

  # Resolve base weights and stacked trial-averaging weights
  base_w <- if (is.null(weight)) {
    rep(1.0, nrow(work))
  } else {
    .margotrs_col(work, weight, "weight")
    w_in <- as.numeric(work[[weight]])
    if (any(!is.finite(w_in) | w_in <= 0)) {
      stop("weight column must contain positive finite numbers", call. = FALSE)
    }
    w_in
  }

  uniq_trials <- sort(unique(t_chr))
  n_trials <- length(uniq_trials)
  pi_map <- NULL
  weight_col <- weight
  wm_out <- weight_mechanism
  wd_out <- weight_dependencies

  if (identical(trial_weighting, "supplied")) {
    if (!is.null(trial_weights)) {
      stop("trial_weights is only supported when trial_weighting = 'equal_per_trial'", call. = FALSE)
    }
  } else if (identical(trial_weighting, "equal_per_trial")) {
    if (is.null(trial_weights)) {
      pi_map <- stats::setNames(rep(1.0 / n_trials, n_trials), uniq_trials)
    } else {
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
    if (is.null(wm_out)) wm_out <- "known_baseline_rule"
    wd_out <- unique(c(as.character(wd_out), trial_cov_cols))
  } else if (identical(trial_weighting, "equal_per_person")) {
    if (!is.null(trial_weights)) {
      stop("trial_weights is only supported when trial_weighting = 'equal_per_trial'", call. = FALSE)
    }
    counts <- table(p_chr)
    mc <- as.numeric(counts[p_chr])
    adj_w <- base_w / mc
    adj_w <- adj_w * (nrow(work) / sum(adj_w))
    w_col <- ".margotrs_nested_weight"
    while (w_col %in% names(work)) w_col <- paste0(w_col, "_")
    work[[w_col]] <- adj_w
    weight_col <- w_col
    if (is.null(wm_out)) wm_out <- "known_baseline_rule"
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
    trial_covariates = trial_cov_cols,
    n_trials = n_trials,
    trial_weighting = trial_weighting,
    trial_weights = pi_map
  )
  spec
}
