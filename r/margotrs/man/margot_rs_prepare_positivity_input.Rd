\name{margot_rs_prepare_positivity_input}
\alias{margot_rs_prepare_positivity_input}
\title{Prepare outcome-free exposure data for a positivity audit}
\usage{
margot_rs_prepare_positivity_input(
  data, id, weight = NULL, exposures, covariates_by_occasion, exposure_domain,
  observation_masks, config, policies = list(), cluster = NULL,
  weight_dependencies = character(), original_missingness = NULL,
  observation_reason = NULL
)
}
\arguments{
\item{data}{A data frame with a row for each participant.}
\item{id, weight, cluster}{Column names for participant ID, optional positive baseline weight (defaults to unit weights when \code{NULL}), and optional independent cluster ID.}
\item{exposures}{Column names for 1 to 64 discrete exposure occasions in time order.}
\item{covariates_by_occasion}{A list with a vector of newly available covariates for each occasion. Each history retains earlier covariates and exposures.}
\item{exposure_domain}{Distinct levels of the exposure, given as integers in the intended order. Give at least two levels.}
\item{observation_masks}{Use \code{"complete"} to declare complete exposures and histories. For explicit observation masks, give column names from the all-true baseline mask through the final exposure occasion.}
\item{config}{A named list with \code{outer_folds}, \code{inner_folds}, \code{root_seed}, \code{combiner}. Give the learners for exposure in \code{exposure}. Optional \code{observation} learners require explicit masks and at least two exposure occasions. Optional \code{trim} in \eqn{(0,1]} sets the quantile used to cap the held-out factors in the preview. The remaining options are \code{all_zero_policy}, \code{max_threads}, \code{record_timings} and \code{report_detail}.}
\item{policies}{A uniquely named list of integer image vectors or policies from \code{\link{margot_rs_policy_map}} and the other policy constructors. An empty list audits exposure laws alone.}
\item{weight_dependencies}{Names of baseline covariates used to construct the baseline weights.}
\item{original_missingness}{Optional named vectors of source missingness labels for exposures and covariates. Exposures use source names \code{A1}, \code{A2}, and so on. Defaults to \code{recorded} for present values and \code{unknown} for missing values.}
\item{observation_reason}{Optional list of reason vectors for the transitions between exposure occasions with explicit masks. Default reasons derive from the masks. Omit for complete data.}
}
\description{Validate exposure histories and encode an outcome-free input for \code{\link{margot_rs_positivity}}.}
\value{An input list for schema version 1 of the positivity command.}
