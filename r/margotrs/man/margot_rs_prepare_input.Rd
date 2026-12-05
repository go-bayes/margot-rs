\name{margot_rs_prepare_input}
\alias{margot_rs_prepare_input}
\alias{margot_rs_prepare_multi_wave_input}
\alias{margot_rs_prepare_multi_wave_batch_input}
\title{Prepare cohort data for a longitudinal policy comparison}
\description{Specify the exposure histories, observation masks and either two policies (\code{natural} and \code{shift}) or a single schema-v2 policy (\code{policy}) for the same baseline participants. Prepare a version-1 input for two exposures, or a version-2 input for two to 64 exposures (one to 64 exposures in single-arm mode) and one or more outcomes. Preparation takes place in R.}
\usage{
margot_rs_prepare_input(data, id, weight = NULL, exposures, baseline = character(),
  concurrent = character(), outcome, cluster = NULL, masks,
  exposure_domain, natural, shift, outcome_kind = c("continuous", "binary"),
  config, weight_dependencies = NULL, original_missingness = NULL,
  observation_reason = NULL)

margot_rs_prepare_multi_wave_input(data, id, weight = NULL, exposures,
  covariates_by_occasion, outcome, cluster = NULL, masks, exposure_domain,
  natural = NULL, shift = NULL, outcome_kind = c("continuous", "binary"), config,
  weight_dependencies = NULL, original_missingness = NULL,
  observation_reason = NULL, policy = NULL)

margot_rs_prepare_multi_wave_batch_input(data, id, weight = NULL, exposures,
  covariates_by_occasion, outcomes, cluster = NULL, masks, exposure_domain,
  natural = NULL, shift = NULL, config, weight_dependencies = NULL,
  original_missingness = NULL, observation_reason = NULL, policy = NULL)
}
\arguments{
\item{data}{A data frame with one row per baseline participant.}
\item{id, weight}{Name of the unique participant identifier column and optional name of the positive, finite baseline weight column. When \code{weight = NULL}, unit weights are generated with \code{weight_mechanism = "known_baseline_rule"} and empty \code{weight_dependencies}.}
\item{exposures}{Names of the integer-valued exposure columns, in chronological order.}
\item{baseline, concurrent}{Names of numeric covariates first available before the first and second exposures, respectively.}
\item{covariates_by_occasion}{List of character vectors, one per exposure. Each vector names the covariates first available on that occasion. Earlier exposures and covariates remain in the history. Use \code{character()} for an occasion with no new covariates.}
\item{outcome}{Name of the numeric outcome column. Use \code{NA} for participants outside the final observation mask.}
\item{cluster}{Optional name of the cluster identifier column. Members of a cluster stay in the same fold.}
\item{masks}{Names of complete, monotone logical or 0/1 columns in time order. For one outcome, supply one column per exposure, indicating observation through the next exposure or the final outcome. For a batch, supply only the transitions between exposures. The baseline mask includes every participant.}
\item{exposure_domain}{Distinct integer exposure levels in the order used by the policy maps and categorical predictions.}
\item{natural, shift}{For each exposure level in \code{exposure_domain}, give the assigned level under each policy (or a tagged policy helper such as \code{\link{margot_rs_policy_map}}, \code{\link{margot_rs_policy_kernel}} or \code{\link{margot_rs_policy_risk_ratio_ipsi}}). Supply both \code{natural} and \code{shift} for two-arm estimation, or leave both \code{NULL} and supply \code{policy} for single-arm estimation.}
\item{policy}{Optional single policy specification for schema-v2 single-arm estimation (mutually exclusive with \code{natural} and \code{shift}). Supports 1 to 64 exposure occasions; for censoring-only sequential reconstruction, supply an identity map on a one-level domain with \code{config$skip_identity_exposure_laws = TRUE} and an empty \code{exposure} library (and omit or leave empty \code{stage_one} when \eqn{T = 1}).}
\item{outcome_kind}{Response type for the terminal regression. Observed binary outcomes must be 0 or 1. Defaults to the setting in \code{config}, otherwise to continuous.}
\item{config}{Named list of engine settings. Supply \code{outer_folds}, \code{inner_folds}, \code{root_seed}, \code{combiner}, \code{inference} and the \code{exposure}, \code{observation}, \code{terminal} and \code{stage_one} candidate libraries. Earlier outcome regressions use continuous responses even for a binary endpoint. See \code{\link{margot_rs_library}}.}
\item{weight_dependencies}{Names of baseline covariates used to construct the weights. Use \code{character()} for weights independent of baseline covariates. Required when \code{weight} is supplied for batches or for a known or estimated weight mechanism; must be omitted or empty when \code{weight = NULL}.}
\item{observation_reason}{Optional list with one character vector per supplied transition, each in participant order. Allowed reasons are \code{observed}, \code{not_reached}, \code{lost}, \code{item_missing}, \code{administrative} and \code{unknown}. By default the masks determine who was reached and observed, and the cause of loss is unknown.}
\item{original_missingness}{Optional named list of character vectors in participant order for the exposure fields (\code{A1}, \code{A2}, etc.), named covariates and, for one outcome, \code{Y}. Allowed values are \code{recorded}, \code{unknown}, \code{after_dropout}, \code{item_missing} and \code{administrative}. By default missing causes are unknown.}
\item{outcomes}{List of endpoint specifications. Each supplies a unique \code{name}, an \code{outcome_kind} and column names for \code{outcome} and \code{final_mask}. Optional fields are \code{request_risk_ratio}, \code{terminal}, \code{stage_one}, \code{observation_final}, \code{final_observation_reason} and \code{outcome_original_missingness}. The last two fields take participant-level vectors. Each endpoint inherits the shared terminal library unless it supplies its own. Every terminal candidate must support the endpoint's outcome kind. For example, if the shared terminal library uses ridge regression, supply a binary terminal library for each binary endpoint. The \code{stage_one} library must support real responses and \code{observation_final} must support binary masks.}
}
\details{Set \code{config$trim} to a single finite number greater than zero and at most one. Values below one select the pooled type-7 quantile of the joint exposure and observation factors across all exposure occasions. Set \code{trim = 1} to use the raw factors. All three builders default to \code{trim = 0.999} when both \code{trim} and \code{profile} are omitted, and default to \code{skip_identity_exposure_laws = TRUE} when omitted (pass \code{FALSE} to force fitting identity exposure laws). Set \code{config$fail_on_degraded_exposure_law = TRUE} to fail if an unskipped exposure law collapses to marginal mean after candidate failures. In schema-v2 single-arm mode, set \code{config$retain_stage_predictions = TRUE} with \code{report_detail = "full"} to retain per-participant held-out stage predictions (\code{observed} and \code{assigned}) alongside \code{outer_membership} and \code{policy$augmented_outcome}; \code{request_risk_ratio = TRUE} is rejected in single-arm mode. When \code{weight} is supplied and \code{config$inference == "interval_required"}, \code{config$weight_mechanism} must be \code{"known_baseline_rule"}. The legacy \code{profile} values \code{"uncapped_reference"} and \code{"pooled_quantile99"} still select \code{1} and \code{0.99}, respectively. If you supply both settings, their values must agree.}
\value{A list ready for \code{\link{margot_rs_run}} or \code{\link{margot_rs_run_batch}}. A paired single-outcome input contains \code{schema_version}, \code{cohort}, \code{natural}, \code{shift} and \code{config}; a single-arm input replaces \code{natural} and \code{shift} with \code{policy}. A batch stores shared cohort fields in \code{shared} and endpoint-specific fields in \code{outcomes}.}
\examples{
d <- data.frame(id = 1:4, w = 1, a = c(0, 0, 1, 1), b = c(0, 1, 0, 1),
                observed_b = TRUE, observed_y = c(TRUE, TRUE, FALSE, TRUE),
                score = c(3, 5, NA, 7))
cfg <- list(outer_folds = 2L, inner_folds = 2L, root_seed = 42L,
            combiner = "simplex", trim = 1,
            inference = "point_only", exposure = margot_rs_library("exposure_linear"),
            observation = margot_rs_library("observation_linear"),
            terminal = margot_rs_library("linear", "continuous"),
            stage_one = margot_rs_library("linear", "continuous"))
input <- margot_rs_prepare_input(d, "id", "w", c("a", "b"), outcome = "score",
    masks = c("observed_b", "observed_y"), exposure_domain = 0:1,
    natural = 0:1, shift = c(1L, 1L), config = cfg)
input$cohort$history_map
}
