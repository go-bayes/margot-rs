margot_rs_library <- function(preset = c("linear", "trees_4fam", "five_fam_xbart",
                                         "exposure_linear", "exposure_nonlinear",
                                         "observation_linear", "observation_nonlinear"),
                              outcome_kind = NULL, n_trees = 80L,
                              n_rounds = 80L, xbart_trees = 25L, xbart_burn_in = 6L,
                              xbart_sweeps = 12L, xbart_prior_beta = 1.25,
                              xbart_leaf_prior_scale = NULL,
                              glm_penalty = 1e-4, glm_standardize = TRUE) {
  # reject ambiguous or abbreviated selectors in a saved analysis specification
  if (missing(preset)) preset <- preset[[1L]]
  if (!is.character(preset) || length(preset) != 1L || !is.null(dim(preset)) || is.na(preset)) stop("expected a preset name")
  if (preset %in% c("linear", "trees_4fam", "five_fam_xbart")) {
    if (!is.character(outcome_kind) || length(outcome_kind) != 1L || !is.null(dim(outcome_kind)) ||
        !outcome_kind %in% c("continuous", "binary")) {
      stop(preset, " requires outcome_kind to be explicitly set to \"continuous\" or \"binary\"")
    }
    regression <- if (outcome_kind == "binary") "logistic" else "ridge"
  } else {
    regression <- switch(preset,
      exposure_linear = , exposure_nonlinear = "proportional_odds",
      observation_linear = , observation_nonlinear = "logistic",
      stop("unknown preset: ", preset)
    )
    if (!is.null(outcome_kind)) stop("role preset ", preset, " does not take outcome_kind")
  }

  linear <- preset %in% c("linear", "exposure_linear", "observation_linear")
  has_xbart <- preset == "five_fam_xbart"
  unused <- c(n_trees = linear && !missing(n_trees), n_rounds = linear && !missing(n_rounds),
              xbart_trees = !has_xbart && !missing(xbart_trees), xbart_burn_in = !has_xbart && !missing(xbart_burn_in),
              xbart_sweeps = !has_xbart && !missing(xbart_sweeps),
              xbart_prior_beta = !has_xbart && !missing(xbart_prior_beta),
              xbart_leaf_prior_scale = !has_xbart && !missing(xbart_leaf_prior_scale))
  if (any(unused)) stop("unused tuning arguments for ", preset, ": ", paste(names(unused)[unused], collapse = ", "))

  if (!is.numeric(glm_penalty) || length(glm_penalty) != 1L || !is.null(dim(glm_penalty)) ||
      !is.finite(glm_penalty) || glm_penalty <= 0) {
    stop("glm_penalty must be a single finite positive number")
  }
  if (!is.logical(glm_standardize) || length(glm_standardize) != 1L || !is.null(dim(glm_standardize)) ||
      is.na(glm_standardize)) {
    stop("glm_standardize must be TRUE or FALSE")
  }
  controls <- list(penalty = as.numeric(glm_penalty), tolerance = 1e-12,
                   max_iterations = 150L, standardize = isTRUE(glm_standardize))
  candidates <- list(list(algorithm = "mean"), list(algorithm = regression, controls = controls))
  # Exposure and observation laws feed directly into inverse-probability weights; add a
  # stronger 1e-2 standardised ridge safeguard alongside light regularisation to prevent
  # quasi-separation blowups while keeping cross-validated accuracy intact.
  is_propensity <- preset %in% c("exposure_linear", "exposure_nonlinear",
                                 "observation_linear", "observation_nonlinear")
  if (is_propensity && glm_penalty < 1e-2) {
    safeguard <- list(penalty = 1e-2, tolerance = 1e-12,
                      max_iterations = 150L, standardize = isTRUE(glm_standardize))
    candidates[[length(candidates) + 1L]] <- list(algorithm = regression, controls = safeguard)
  }
  if (linear) return(candidates)

  .margot_rs_count(n_trees, "n_trees", 1L)
  .margot_rs_count(n_rounds, "n_rounds", 1L)
  forest <- list(n_trees = as.integer(n_trees), mtry = NULL, min_node_size = 5L,
                 max_depth = 12L, max_bins = 64L, sample_fraction = 1)
  hist_gbm <- list(n_rounds = as.integer(n_rounds), learning_rate = 0.05, max_depth = 4L,
                   max_bins = 64L, l2_leaf = 0.01, min_child_weight = 0.001, min_split_gain = 0)
  candidates <- c(candidates, list(list(algorithm = list(forest = forest)),
                                   list(algorithm = list(hist_gbm = hist_gbm))))
  if (has_xbart) {
    .margot_rs_count(xbart_trees, "xbart_trees", 1L)
    .margot_rs_count(xbart_burn_in, "xbart_burn_in", 0L)
    .margot_rs_count(xbart_sweeps, "xbart_sweeps", 1L)
    if (!is.numeric(xbart_prior_beta) || length(xbart_prior_beta) != 1L || !is.null(dim(xbart_prior_beta)) ||
        !is.finite(xbart_prior_beta) || xbart_prior_beta < 0) {
      stop("xbart_prior_beta must be a single finite non-negative number")
    }
    if (is.null(xbart_leaf_prior_scale)) {
      # continuous outcomes standardise to SD 1; binary outcomes fit on the unscaled logit scale
      xbart_leaf_prior_scale <- if (outcome_kind == "binary") 2.0 else 0.50
    } else if (!is.numeric(xbart_leaf_prior_scale) || length(xbart_leaf_prior_scale) != 1L ||
               !is.null(dim(xbart_leaf_prior_scale)) || !is.finite(xbart_leaf_prior_scale) ||
               xbart_leaf_prior_scale <= 0) {
      stop("xbart_leaf_prior_scale must be a single finite positive number")
    }
    # xbart_sweeps maps to XbartConfig.n_sweeps: retained sweeps; total = burn_in + n_sweeps
    xbart <- list(n_trees = as.integer(xbart_trees), burn_in = as.integer(xbart_burn_in),
                  n_sweeps = as.integer(xbart_sweeps), max_depth = 5L, max_bins = 64L,
                  min_node_size = 5L, prior_alpha = 0.95, prior_beta = as.numeric(xbart_prior_beta),
                  leaf_prior_scale = as.numeric(xbart_leaf_prior_scale))
    candidates[[5L]] <- list(algorithm = list(xbart = xbart))
  }
  candidates
}
