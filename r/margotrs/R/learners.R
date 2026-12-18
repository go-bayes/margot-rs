# learner library presets and role-structured learner specification

#' Build a candidate learner library for one nuisance role
#'
#' Constructs a validated candidate list suitable for passing to
#' [margotrs_lmtp_learners()]. Exposure and observation presets use iterative
#' GLMs (`tolerance = 1e-6`, `max_iterations = 400L`) with a standardised
#' three-tier penalty safeguard ladder (`0.01`, `0.1`, `1.0`) to prevent
#' high-dimensional L-BFGS stalls.
#'
#' @param preset Character scalar preset name: one of `"linear"`,
#'   `"trees_4fam"`, `"five_fam_xbart"`, `"hal"`, `"six_fam_hal"`,
#'   `"exposure_linear"`, `"exposure_nonlinear"`, `"observation_linear"`,
#'   `"observation_nonlinear"`, `"density_ratio_linear"`, or
#'   `"density_ratio_nonlinear"`.
#' @param outcome_kind Required (`"continuous"` or `"binary"`) for outcome
#'   presets (`"linear"`, `"trees_4fam"`, `"five_fam_xbart"`, `"hal"`,
#'   `"six_fam_hal"`); must be `NULL` for exposure and observation presets.
#' @param n_trees Positive integer tree count for random forest candidates.
#' @param n_rounds Positive integer boosting round count for histogram GBM.
#' @param xbart_trees,xbart_burn_in,xbart_sweeps,xbart_prior_beta,xbart_leaf_prior_scale
#'   Tuning parameters for `"five_fam_xbart"` and `"six_fam_hal"`.
#' @param glm_penalty Optional positive numeric ridge/L2 penalty. Defaults to
#'   `1e-2` for exposure/observation presets and `1e-4` for outcome presets.
#' @param glm_standardize Logical scalar controlling predictor standardisation
#'   in linear/GLM candidates. Defaults to `TRUE`.
#' @param hal_max_degree,hal_max_knots_1d,hal_max_knots_2d,hal_screen_features,hal_max_2d_basis,hal_n_lambda,hal_penalty
#'   Tuning parameters for `"hal"` and `"six_fam_hal"` (screened zero-order
#'   Highly Adaptive Lasso). `hal_penalty` is used when `hal_n_lambda = 0L`
#'   (fixed-penalty mode).
#' @return An unnamed list of candidate learner specifications.
#' @examples
#' lib <- margotrs_library("five_fam_xbart", "continuous")
#' length(lib)
#' @export
margotrs_library <- function(preset = c("linear", "trees_4fam", "five_fam_xbart",
                                        "hal", "six_fam_hal",
                                        "exposure_linear", "exposure_nonlinear",
                                        "observation_linear", "observation_nonlinear",
                                        "density_ratio_linear", "density_ratio_nonlinear"),
                             outcome_kind = NULL, n_trees = 80L,
                             n_rounds = 80L, xbart_trees = 25L, xbart_burn_in = 6L,
                             xbart_sweeps = 12L, xbart_prior_beta = 1.25,
                             xbart_leaf_prior_scale = NULL,
                             glm_penalty = NULL, glm_standardize = TRUE,
                             hal_max_degree = 2L, hal_max_knots_1d = 16L,
                             hal_max_knots_2d = 5L, hal_screen_features = 12L,
                             hal_max_2d_basis = 384L, hal_n_lambda = 16L,
                             hal_penalty = 1e-4) {
  # reject ambiguous or abbreviated selectors in a saved analysis specification
  if (missing(preset)) preset <- preset[[1L]]
  if (!is.character(preset) || length(preset) != 1L || !is.null(dim(preset)) || is.na(preset)) {
    stop("expected a preset name", call. = FALSE)
  }
  if (preset %in% c("linear", "trees_4fam", "five_fam_xbart", "hal", "six_fam_hal")) {
    if (!is.character(outcome_kind) || length(outcome_kind) != 1L || !is.null(dim(outcome_kind)) ||
        !outcome_kind %in% c("continuous", "binary")) {
      stop(preset, " requires outcome_kind to be explicitly set to \"continuous\" or \"binary\"", call. = FALSE)
    }
    regression <- if (outcome_kind == "binary") "logistic" else "ridge"
  } else {
    regression <- switch(preset,
      exposure_linear = , exposure_nonlinear = "proportional_odds",
      observation_linear = , observation_nonlinear = ,
      density_ratio_linear = , density_ratio_nonlinear = "logistic",
      stop("unknown preset: ", preset, call. = FALSE)
    )
    if (!is.null(outcome_kind)) stop("role preset ", preset, " does not take outcome_kind", call. = FALSE)
  }

  linear <- preset %in% c("linear", "exposure_linear", "observation_linear", "density_ratio_linear")
  has_trees <- preset %in% c("trees_4fam", "five_fam_xbart", "six_fam_hal",
                             "exposure_nonlinear", "observation_nonlinear", "density_ratio_nonlinear")
  has_xbart <- preset %in% c("five_fam_xbart", "six_fam_hal")
  has_hal <- preset %in% c("hal", "six_fam_hal")
  unused <- c(
    n_trees = !has_trees && !missing(n_trees),
    n_rounds = !has_trees && !missing(n_rounds),
    xbart_trees = !has_xbart && !missing(xbart_trees),
    xbart_burn_in = !has_xbart && !missing(xbart_burn_in),
    xbart_sweeps = !has_xbart && !missing(xbart_sweeps),
    xbart_prior_beta = !has_xbart && !missing(xbart_prior_beta),
    xbart_leaf_prior_scale = !has_xbart && !missing(xbart_leaf_prior_scale),
    hal_max_degree = !has_hal && !missing(hal_max_degree),
    hal_max_knots_1d = !has_hal && !missing(hal_max_knots_1d),
    hal_max_knots_2d = !has_hal && !missing(hal_max_knots_2d),
    hal_screen_features = !has_hal && !missing(hal_screen_features),
    hal_max_2d_basis = !has_hal && !missing(hal_max_2d_basis),
    hal_n_lambda = !has_hal && !missing(hal_n_lambda),
    hal_penalty = !has_hal && !missing(hal_penalty)
  )
  if (any(unused)) {
    stop("unused tuning arguments for ", preset, ": ", paste(names(unused)[unused], collapse = ", "), call. = FALSE)
  }

  is_propensity <- preset %in% c("exposure_linear", "exposure_nonlinear",
                                 "observation_linear", "observation_nonlinear",
                                 "density_ratio_linear", "density_ratio_nonlinear")
  if (is.null(glm_penalty)) {
    glm_penalty <- if (is_propensity) 1e-2 else 1e-4
  }
  if (!is.numeric(glm_penalty) || length(glm_penalty) != 1L || !is.null(dim(glm_penalty)) ||
      !is.finite(glm_penalty) || glm_penalty <= 0) {
    stop("glm_penalty must be a single finite positive number", call. = FALSE)
  }
  .margotrs_flag(glm_standardize, "glm_standardize")

  is_iterative_glm <- regression %in% c("logistic", "proportional_odds")
  glm_tol <- if (is_iterative_glm) 1e-6 else 1e-12
  glm_max_iter <- if (is_iterative_glm) 400L else 150L
  make_glm_controls <- function(pen) {
    list(penalty = as.numeric(pen), tolerance = glm_tol,
         max_iterations = glm_max_iter, standardize = isTRUE(glm_standardize))
  }
  candidates <- list(
    list(algorithm = "mean"),
    list(algorithm = regression, controls = make_glm_controls(glm_penalty))
  )
  # propensity laws feed inverse-probability weights; retain strictly stronger ridge safeguards
  if (is_propensity) {
    safeguards <- c(0.1, 1.0)
    for (pen in safeguards[safeguards > glm_penalty]) {
      candidates[[length(candidates) + 1L]] <- list(
        algorithm = regression,
        controls = make_glm_controls(pen)
      )
    }
  }
  if (linear) return(candidates)

  if (has_trees) {
    .margotrs_count(n_trees, "n_trees", 1L)
    .margotrs_count(n_rounds, "n_rounds", 1L)
    is_density_ratio <- identical(preset, "density_ratio_nonlinear")
    forest <- list(n_trees = as.integer(n_trees), mtry = NULL,
                   min_node_size = if (is_density_ratio) 20L else 5L,
                   max_depth = if (is_density_ratio) 10L else 12L,
                   max_bins = 64L, sample_fraction = 1)
    hist_gbm <- list(n_rounds = as.integer(n_rounds), learning_rate = 0.05, max_depth = 4L,
                     max_bins = 64L, l2_leaf = if (is_density_ratio) 0.1 else 0.01,
                     min_child_weight = 0.001, min_split_gain = 0)
    candidates <- c(
      candidates,
      list(list(algorithm = list(forest = forest)),
           list(algorithm = list(hist_gbm = hist_gbm)))
    )
  }
  if (has_xbart) {
    .margotrs_count(xbart_trees, "xbart_trees", 1L)
    .margotrs_count(xbart_burn_in, "xbart_burn_in", 0L)
    .margotrs_count(xbart_sweeps, "xbart_sweeps", 1L)
    if (!is.numeric(xbart_prior_beta) || length(xbart_prior_beta) != 1L || !is.null(dim(xbart_prior_beta)) ||
        !is.finite(xbart_prior_beta) || xbart_prior_beta < 0) {
      stop("xbart_prior_beta must be a single finite non-negative number", call. = FALSE)
    }
    if (is.null(xbart_leaf_prior_scale)) {
      xbart_leaf_prior_scale <- if (outcome_kind == "binary") 2.0 else 0.50
    } else if (!is.numeric(xbart_leaf_prior_scale) || length(xbart_leaf_prior_scale) != 1L ||
               !is.null(dim(xbart_leaf_prior_scale)) || !is.finite(xbart_leaf_prior_scale) ||
               xbart_leaf_prior_scale <= 0) {
      stop("xbart_leaf_prior_scale must be a single finite positive number", call. = FALSE)
    }
    xbart <- list(n_trees = as.integer(xbart_trees), burn_in = as.integer(xbart_burn_in),
                  n_sweeps = as.integer(xbart_sweeps), max_depth = 5L, max_bins = 64L,
                  min_node_size = 5L, prior_alpha = 0.95, prior_beta = as.numeric(xbart_prior_beta),
                  leaf_prior_scale = as.numeric(xbart_leaf_prior_scale))
    candidates[[length(candidates) + 1L]] <- list(algorithm = list(xbart = xbart))
  }
  if (has_hal) {
    .margotrs_count(hal_max_degree, "hal_max_degree", 1L)
    if (!as.integer(hal_max_degree) %in% c(1L, 2L)) {
      stop("hal_max_degree must be 1 or 2", call. = FALSE)
    }
    .margotrs_count(hal_max_knots_1d, "hal_max_knots_1d", 1L)
    .margotrs_count(hal_max_2d_basis, "hal_max_2d_basis", 0L)
    .margotrs_count(hal_max_knots_2d, "hal_max_knots_2d",
                    if (as.integer(hal_max_degree) == 2L && as.integer(hal_max_2d_basis) > 0L) 1L else 0L)
    .margotrs_count(hal_screen_features, "hal_screen_features", 0L)
    .margotrs_count(hal_n_lambda, "hal_n_lambda", 0L)
    if (as.integer(hal_n_lambda) == 1L) {
      stop("hal_n_lambda must be 0 (fixed penalty) or at least 2", call. = FALSE)
    }
    if (!is.numeric(hal_penalty) || length(hal_penalty) != 1L || !is.null(dim(hal_penalty)) ||
        !is.finite(hal_penalty) || hal_penalty <= 0) {
      stop("hal_penalty must be a single finite positive number", call. = FALSE)
    }
    hal <- list(
      max_degree = as.integer(hal_max_degree),
      max_knots_1d = as.integer(hal_max_knots_1d),
      max_knots_2d = as.integer(hal_max_knots_2d),
      screen_features = as.integer(hal_screen_features),
      max_2d_basis = as.integer(hal_max_2d_basis),
      min_support = 0.01,
      l2_stabilizer = 1e-6,
      n_lambda = as.integer(hal_n_lambda),
      lambda_min_ratio = 5e-3
    )
    candidates[[length(candidates) + 1L]] <- list(
      algorithm = list(hal = hal),
      controls = list(penalty = as.numeric(hal_penalty), tolerance = 1e-5, max_iterations = 400L, standardize = FALSE)
    )
  }
  candidates
}

.margotrs_allowed_learner_args <- function(preset) {
  base <- c("glm_penalty", "glm_standardize")
  trees <- c("n_trees", "n_rounds")
  xbart <- c("xbart_trees", "xbart_burn_in", "xbart_sweeps", "xbart_prior_beta", "xbart_leaf_prior_scale")
  hal <- c("hal_max_degree", "hal_max_knots_1d", "hal_max_knots_2d",
           "hal_screen_features", "hal_max_2d_basis", "hal_n_lambda", "hal_penalty")
  if (preset %in% c("linear", "exposure_linear", "observation_linear", "density_ratio_linear")) {
    base
  } else if (preset == "hal") {
    c(base, hal)
  } else if (preset == "five_fam_xbart") {
    c(base, trees, xbart)
  } else if (preset == "six_fam_hal") {
    c(base, trees, xbart, hal)
  } else {
    c(base, trees)
  }
}

.margotrs_role_library <- function(preset, outcome_kind, learner_args) {
  allowed <- .margotrs_allowed_learner_args(preset)
  args <- list(preset = preset)
  if (!is.null(outcome_kind)) args$outcome_kind <- outcome_kind
  keep <- intersect(names(learner_args), allowed)
  if (length(keep)) args <- c(args, learner_args[keep])
  do.call(margotrs_library, args)
}

#' Configure nuisance learner libraries for LMTP workflows
#'
#' Bundles exposure, observation, continuous-outcome, binary-outcome, and
#' pseudo-outcome (`stage_one`) learner stacks into a single reusable object
#' shared by [margotrs_lmtp_positivity()], [margotrs_lmtp_paired()], and
#' [margotrs_lmtp_policy_mean()]. Separating `continuous_outcome` and
#' `binary_outcome` ensures mixed-outcome batches never misassign link
#' functions.
#'
#' @param preset Outcome and `stage_one` preset: `"five_fam_xbart"` (default),
#'   `"trees_4fam"`, `"hal"`, `"six_fam_hal"`, or `"linear"`.
#' @param exposure_preset Exposure preset: `"exposure_nonlinear"` (default) or
#'   `"exposure_linear"`.
#' @param observation_preset Observation/censoring preset:
#'   `"observation_nonlinear"` (default) or `"observation_linear"`.
#' @param learner_args Optional uniquely named list of tuning overrides passed
#'   to active presets (e.g. `n_trees`, `n_rounds`, `glm_penalty`).
#' @param exposure Optional explicit exposure candidate list (overrides
#'   `exposure_preset`). Pass `list()` only when all policies are identity maps.
#' @param observation Optional explicit shared observation candidate list.
#' @param observation_final Optional explicit terminal observation candidate
#'   list; defaults to `observation` when `NULL`.
#' @param continuous_outcome Optional explicit candidate list for continuous
#'   outcomes.
#' @param binary_outcome Optional explicit candidate list for binary outcomes.
#' @param stage_one Optional explicit candidate list for backward pseudo-outcome
#'   regressions.
#' @param density_ratio_preset Continuous-exposure density-ratio classifier
#'   preset: `"density_ratio_nonlinear"` (default) or `"density_ratio_linear"`.
#' @param density_ratio Optional explicit binary candidate list for continuous
#'   exposure density-ratio classification (overrides `density_ratio_preset`).
#' @return An object of class `"margotrs_lmtp_learners"`.
#' @examples
#' lrn <- margotrs_lmtp_learners()
#' print(lrn)
#' @export
margotrs_lmtp_learners <- function(
  preset = c("five_fam_xbart", "trees_4fam", "hal", "six_fam_hal", "linear"),
  exposure_preset = c("exposure_nonlinear", "exposure_linear"),
  observation_preset = c("observation_nonlinear", "observation_linear"),
  learner_args = list(),
  exposure = NULL,
  observation = NULL,
  observation_final = NULL,
  continuous_outcome = NULL,
  binary_outcome = NULL,
  stage_one = NULL,
  density_ratio_preset = c("density_ratio_nonlinear", "density_ratio_linear"),
  density_ratio = NULL
) {
  dr_preset_explicit <- !missing(density_ratio_preset)
  preset <- match.arg(preset)
  exposure_preset <- match.arg(exposure_preset)
  observation_preset <- match.arg(observation_preset)
  density_ratio_preset <- match.arg(density_ratio_preset)
  known <- c("glm_penalty", "glm_standardize", "n_trees", "n_rounds", "xbart_trees",
             "xbart_burn_in", "xbart_sweeps", "xbart_prior_beta", "xbart_leaf_prior_scale",
             "hal_max_degree", "hal_max_knots_1d", "hal_max_knots_2d",
             "hal_screen_features", "hal_max_2d_basis", "hal_n_lambda", "hal_penalty")
  if (length(learner_args)) {
    if (!is.list(learner_args) || is.null(names(learner_args)) || anyNA(names(learner_args)) ||
        any(!nzchar(names(learner_args))) || anyDuplicated(names(learner_args))) {
      stop("learner_args must be a uniquely named list", call. = FALSE)
    }
    unknown <- setdiff(names(learner_args), known)
    if (length(unknown)) stop("unknown learner_args: ", paste(unknown, collapse = ", "), call. = FALSE)
  }

  exp_lib <- if (is.null(exposure)) {
    .margotrs_role_library(exposure_preset, NULL, learner_args)
  } else if (identical(exposure, list())) {
    list()
  } else {
    .margotrs_check_library(exposure, "exposure")
  }
  obs_lib <- if (is.null(observation)) {
    .margotrs_role_library(observation_preset, NULL, learner_args)
  } else {
    .margotrs_check_library(observation, "observation")
  }
  obs_final_lib <- if (is.null(observation_final)) {
    NULL
  } else {
    .margotrs_check_library(observation_final, "observation_final")
  }
  cont_lib <- if (is.null(continuous_outcome)) {
    .margotrs_role_library(preset, "continuous", learner_args)
  } else {
    .margotrs_check_library(continuous_outcome, "terminal", "continuous")
  }
  bin_lib <- if (is.null(binary_outcome)) {
    .margotrs_role_library(preset, "binary", learner_args)
  } else {
    .margotrs_check_library(binary_outcome, "terminal", "binary")
  }
  s1_lib <- if (is.null(stage_one)) {
    .margotrs_role_library(preset, "continuous", learner_args)
  } else if (identical(stage_one, list())) {
    list()
  } else {
    .margotrs_check_library(stage_one, "stage_one")
  }
  dr_lib <- if (is.null(density_ratio)) {
    .margotrs_role_library(density_ratio_preset, NULL, learner_args)
  } else if (identical(density_ratio, list())) {
    list()
  } else {
    .margotrs_check_library(density_ratio, "density_ratio")
  }

  if (length(learner_args)) {
    active_allowed <- unique(c(
      if (is.null(exposure)) .margotrs_allowed_learner_args(exposure_preset),
      if (is.null(density_ratio) && dr_preset_explicit) .margotrs_allowed_learner_args(density_ratio_preset),
      if (is.null(observation)) .margotrs_allowed_learner_args(observation_preset),
      if (is.null(continuous_outcome) || is.null(binary_outcome) || is.null(stage_one)) {
        .margotrs_allowed_learner_args(preset)
      }
    ))
    unused_args <- setdiff(names(learner_args), active_allowed)
    if (length(unused_args)) {
      warning("learner_args not used by any active preset: ", paste(unused_args, collapse = ", "), call. = FALSE)
    }
  }

  structure(
    list(
      exposure = exp_lib,
      density_ratio = dr_lib,
      observation = obs_lib,
      observation_final = obs_final_lib,
      continuous_outcome = cont_lib,
      binary_outcome = bin_lib,
      stage_one = s1_lib,
      presets = list(
        outcome = preset,
        exposure = exposure_preset,
        density_ratio = density_ratio_preset,
        observation = observation_preset
      )
    ),
    class = "margotrs_lmtp_learners"
  )
}

.margotrs_cand_names <- function(lib) {
  if (!length(lib)) return("<empty>")
  vapply(lib, function(cnd) {
    alg <- cnd$algorithm
    if (is.list(alg) && length(alg) == 1L) names(alg)[[1L]] else as.character(alg)
  }, character(1L))
}

#' @export
print.margotrs_lmtp_learners <- function(x, ...) {
  cat("margotrs LMTP learners\n")
  cat("  exposure:           ", paste(.margotrs_cand_names(x$exposure), collapse = ", "), "\n", sep = "")
  if (!is.null(x$density_ratio)) {
    cat("  density_ratio:      ", paste(.margotrs_cand_names(x$density_ratio), collapse = ", "), "\n", sep = "")
  }
  cat("  observation:        ", paste(.margotrs_cand_names(x$observation), collapse = ", "), "\n", sep = "")
  if (!is.null(x$observation_final)) {
    cat("  observation_final:  ", paste(.margotrs_cand_names(x$observation_final), collapse = ", "), "\n", sep = "")
  }
  cat("  continuous_outcome: ", paste(.margotrs_cand_names(x$continuous_outcome), collapse = ", "), "\n", sep = "")
  cat("  binary_outcome:     ", paste(.margotrs_cand_names(x$binary_outcome), collapse = ", "), "\n", sep = "")
  cat("  stage_one:          ", paste(.margotrs_cand_names(x$stage_one), collapse = ", "), "\n", sep = "")
  invisible(x)
}
