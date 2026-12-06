\name{margot_rs_library}
\alias{margot_rs_library}
\title{Construct a candidate learner library}
\description{Choose candidate regressions for one engine role. Each preset includes a weighted average and a regression. The tree presets add a forest and histogram gradient boosting.}
\usage{
margot_rs_library(preset = c("linear", "trees_4fam", "five_fam_xbart",
  "exposure_linear", "exposure_nonlinear", "observation_linear",
  "observation_nonlinear"), outcome_kind = NULL,
  n_trees = 80L, n_rounds = 80L, xbart_trees = 25L, xbart_burn_in = 6L,
  xbart_sweeps = 12L, xbart_prior_beta = 1.25,
  xbart_leaf_prior_scale = NULL, glm_penalty = NULL, glm_standardize = TRUE)
}
\arguments{
\item{preset}{Exact preset name. For outcomes, \code{linear} supplies the average and regression, \code{trees_4fam} adds the two tree learners and \code{five_fam_xbart} also adds XBART. The exposure presets use proportional odds for ordered exposure levels. The observation presets use logistic regression for binary masks. In both roles, the \code{_nonlinear} preset adds the two tree learners.}
\item{outcome_kind}{Required for all three outcome presets. Supply \code{"continuous"} for ridge regression or \code{"binary"} for penalised logistic regression. Use \code{"continuous"} for \code{stage_one}, where the regression response is a pseudo-outcome. For exposure and observation presets, omit \code{outcome_kind} or pass \code{NULL}.}
\item{n_trees, n_rounds}{Positive integer counts of forest trees and boosting rounds, respectively. Supply these arguments only for presets that include the forest and boosting learners.}
\item{xbart_trees, xbart_sweeps}{Positive integer numbers of trees per ensemble and retained sweeps for XBART.}
\item{xbart_burn_in}{Non-negative integer number of XBART sweeps to discard before retaining draws.}
\item{xbart_prior_beta}{Non-negative depth-penalty exponent for the XBART tree split prior (default \code{1.25}).}
\item{xbart_leaf_prior_scale}{Positive ensemble prior variance for XBART leaves. When \code{NULL} (default), resolves to \code{0.50} for \code{"continuous"} (standardised response scale) and \code{2.0} for \code{"binary"} (unscaled logit scale).}
\item{glm_penalty}{Positive ridge regularisation penalty on the normalised loss for the base GLM candidate. When \code{NULL} (default), resolves to \code{1e-4} for outcome presets and \code{1e-2} for exposure and observation presets. Exposure and observation presets also append any strictly larger standardised safeguard tiers from \code{c(0.1, 1.0)}.}
\item{glm_standardize}{Logical flag indicating whether to centre and scale predictors before applying the GLM ridge penalty (default \code{TRUE}, returning coefficients on the raw predictor scale).}
}
\details{Closed-form continuous ridge regression uses a penalty of \code{1e-4}, a tolerance of \code{1e-12} and up to 150 iterations. Iterative GLMs (binary-outcome logistic regression, observation logistic regression and exposure proportional-odds regression) use a tolerance of \code{1e-6} and up to 400 iterations; propensity presets default to a three-tier standardised penalty ladder (\code{0.01}, \code{0.1}, \code{1.0}) to avoid high-dimensional L-BFGS convergence stalls while preserving held-out log-loss. To select the regularisation penalty by cross-validation within each training fold, supply a custom candidate list with a \code{penalty_grid} specifying \code{folds} and \code{penalties}.

All tree learners use 64 bins. Only \code{five_fam_xbart} accepts XBART arguments. The total number of sweeps is \code{xbart_burn_in + xbart_sweeps}. Supplying a tuning argument that the preset does not use raises an error, even when the supplied value equals the default.}
\value{An unnamed list of candidate specifications for schema version 1 or 2. Each candidate has an \code{algorithm} field. Tree algorithms contain named parameter lists.}
\examples{
terminal <- margot_rs_library("trees_4fam", outcome_kind = "binary")
terminal[[3]]$algorithm$forest
margot_rs_library("exposure_linear")
}
