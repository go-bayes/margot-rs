\name{margot_rs_lmtp}
\alias{margot_rs_lmtp}
\alias{print.margot_rs_lmtp_result}
\title{Run a multi-shift, multi-outcome LMTP workflow in Rust}
\description{Coordinate schema-v2 outcome-wide batches across one or more named shift policies while sharing a single content-addressed law store across all shifts.}
\usage{
margot_rs_lmtp(data, id, exposures, outcomes, outcome_kinds,
  baseline = character(), time_varying = NULL, censoring = NULL,
  final_masks = NULL, shifts, exposure_domain = NULL, weight = NULL,
  weight_mechanism = NULL, weight_dependencies = NULL, cluster = NULL,
  preset = c("trees_4fam", "five_fam_xbart", "linear"),
  exposure_preset = c("exposure_nonlinear", "exposure_linear"),
  observation_preset = c("observation_nonlinear", "observation_linear"),
  learner_args = list(), outcome_library = NULL, exposure_library = NULL,
  observation_library = NULL, stage_one_library = NULL, folds = 10L,
  inner_folds = 5L, trim = 0.999, nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  request_risk_ratio = NULL, combiner = c("simplex", "normalised_nnls"),
  seed, threads = NULL, out_dir, checkpoint_dir = NULL,
  law_store_dir = NULL, report_detail = c("eif", "compact", "full"),
  continue_on_outcome_error = FALSE, fail_on_degraded_exposure_law = FALSE,
  fail_on_degraded_nuisance_law = FALSE, overwrite = FALSE,
  allow_in_repo = FALSE, bin = margot_rs_locate_bin())

\method{print}{margot_rs_lmtp_result}(x, ...)
}
\arguments{
\item{data}{A nonempty data frame with unique column names.}
\item{id}{Name of the unique participant identifier column.}
\item{exposures}{Character vector naming at least two chronological integer exposure columns.}
\item{outcomes}{Character vector naming one or more outcome columns.}
\item{outcome_kinds}{Required character scalar (\code{"continuous"} or \code{"binary"}) or named vector covering every outcome.}
\item{baseline}{Character vector of baseline covariate column names.}
\item{time_varying}{Optional list of length \eqn{T - 1} (covariates for occasions \eqn{2 \dots T}) or length \eqn{T}.}
\item{censoring}{Optional character vector of shared observation masks of length \eqn{T - 1} (paired with \code{final_masks}) or length \eqn{T} (when \code{final_masks = NULL}). When \code{NULL}, exposures and covariates must be complete.}
\item{final_masks}{Optional single column name, named vector covering \code{outcomes}, or \code{NULL} (deriving \code{!is.na(data[[y]])} without hiding non-monotone outcomes).}
\item{shifts}{Nonempty list of policies with safe, case-insensitively unique directory names (excluding \code{"natural"} and \code{"null"}).}
\item{exposure_domain}{Distinct integer exposure levels; required unless every shift is a level-based IPSI policy (\code{\link{margot_rs_policy_risk_ratio_ipsi}}).}
\item{weight, weight_mechanism, weight_dependencies, cluster}{Optional baseline weight column, weight mechanism, weight dependencies and cluster identifier column.}
\item{preset, exposure_preset, observation_preset}{Library preset names passed to \code{\link{margot_rs_library}}.}
\item{learner_args}{Named list of role-validated tuning overrides forwarded to \code{\link{margot_rs_library}}.}
\item{outcome_library, exposure_library, observation_library, stage_one_library}{Optional explicit candidate libraries overriding the presets.}
\item{folds, inner_folds}{Outer and inner cross-fitting fold counts.}
\item{trim}{Pooled type-7 quantile cap in \eqn{(0, 1]} (default \code{0.999}).}
\item{nesting_depth_limit}{Optional integer nesting depth in \eqn{[0, T - 1]}; defaults to \code{min(T - 1, 1)}.}
\item{inference}{Inference mode: \code{"interval_required"}, \code{"point_allowed"}, or \code{"point_only"}.}
\item{request_risk_ratio}{Optional logical scalar or named vector requesting ratios of means on non-binary outcomes.}
\item{combiner}{SuperLearner combiner: \code{"simplex"} or \code{"normalised_nnls"}.}
\item{seed}{Required whole-number seed for cross-fitting and stochastic learners.}
\item{threads}{Optional thread budget.}
\item{out_dir}{External output directory receiving one subdirectory per shift.}
\item{checkpoint_dir}{Optional directory under which per-shift batch checkpoints are stored.}
\item{law_store_dir}{Optional shared law store directory (defaults to \file{.law_store} inside \code{out_dir}).}
\item{report_detail}{Detail level: \code{"eif"} (default), \code{"compact"}, or \code{"full"}.}
\item{continue_on_outcome_error}{Logical. Isolate endpoint-local validation, budget and fitting errors (recording them in \code{failed_outcomes} with \code{status = "partial"}) while keeping shared cohort, shared-law, degraded-exposure and checkpoint errors fatal.}
\item{fail_on_degraded_exposure_law}{Logical. Fail at fit time if an unskipped exposure law collapses to marginal mean after candidate failures. When \code{FALSE}, degraded exposure laws emit a warning and EIF adapters still fail closed unless \code{allow_degraded = TRUE}.}
\item{fail_on_degraded_nuisance_law}{Logical. Fail at fit time if any observation or outcome nuisance law collapses to marginal mean after candidate failures. When \code{FALSE}, degraded nuisance laws emit a warning and EIF adapters still fail closed unless \code{allow_degraded = TRUE}.}
\item{overwrite, allow_in_repo, bin}{Output replacement flag, repository-directory override and executable path.}
\item{x}{A \code{margot_rs_lmtp_result} object.}
\item{...}{Unused additional arguments.}
}
\value{A \code{margot_rs_lmtp_result} list containing \code{shifts}, \code{estimates}, \code{failed_outcomes}, \code{degraded_exposure_laws} and \code{meta}.}
