% Generated manually to match R/survival.R
\name{margotrs_lmtp_survival}
\alias{margotrs_lmtp_survival}
\alias{print.margotrs_lmtp_survival_fit}
\title{Estimate discrete-time survival and competing-risks LMTP curves}
\usage{
margotrs_lmtp_survival(
  spec,
  policy = NULL,
  reference = NULL,
  paired = NULL,
  horizons = NULL,
  interval_widths = NULL,
  monotone_projection = TRUE,
  learners = margotrs_lmtp_learners(),
  folds = 10L,
  inner_folds = 5L,
  trim = 0.999,
  trim_scope = "per_occasion_positive",
  nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  combiner = c("simplex", "normalised_nnls"),
  seed,
  threads = NULL,
  out_dir,
  report_detail = c("eif", "scores", "compact", "full"),
  fail_on_degraded_exposure_law = TRUE,
  fail_on_degraded_nuisance_law = TRUE,
  record_timings = FALSE,
  retain_input_json = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = NULL
)

\method{print}{margotrs_lmtp_survival_fit}(x, ...)
}
\arguments{
\item{spec}{A \code{"margotrs_lmtp_survival_spec"} object.}

\item{policy}{Optional \code{"margotrs_lmtp_policy"} object.}

\item{reference}{Optional comparison \code{"margotrs_lmtp_policy"} when \code{paired = TRUE}.}

\item{paired}{Logical; if \code{TRUE}, estimate paired contrasts against \code{reference}.}

\item{horizons}{Optional integer vector of 1-based horizons in \code{1..tau}.}

\item{interval_widths}{Optional positive numeric vector of length \code{tau} for right-endpoint RMTL/RMST.}

\item{monotone_projection}{Logical; compute bounded monotone PAVA projection alongside raw SDR horizon estimates.}

\item{learners}{A \code{"margotrs_lmtp_learners"} object.}

\item{folds, inner_folds}{Outer and inner cross-fitting fold counts.}

\item{trim}{Step-factor quantile cap in \code{(0, 1]} (default \code{0.999}).}

\item{trim_scope}{Survival trimming scope: \code{"per_occasion_positive"} (default),
\code{"pooled_positive"}, or \code{"pooled_all"}.}

\item{nesting_depth_limit}{Optional nested cross-fitting depth limit.}

\item{inference}{\code{"interval_required"}, \code{"point_allowed"}, or \code{"point_only"}.}

\item{combiner}{\code{"simplex"} or \code{"normalised_nnls"}.}

\item{seed}{Positive integer seed.}

\item{threads}{Optional positive integer thread count.}

\item{out_dir}{External output directory for \code{manifest.json} and \code{report.json}.}

\item{report_detail}{\code{"eif"} (default), \code{"scores"}, \code{"compact"}, or \code{"full"}.
Use \code{"scores"} (or \code{"full"}) to retain participant-level augmented scores
and \code{outer_membership} for \code{\link[=margotrs_scores]{margotrs_scores()}} and baseline policy
heterogeneity analyses.}

\item{fail_on_degraded_exposure_law, fail_on_degraded_nuisance_law}{Logical guards against mean-only nuisance degradation.}

\item{record_timings, retain_input_json, overwrite, allow_in_repo}{Execution and directory safety controls.}

\item{bin}{Optional path to the \code{margot-rs} executable.}

\item{x}{A \code{"margotrs_lmtp_survival_fit"} object.}

\item{...}{Unused additional arguments.}
}
\value{
A \code{"margotrs_lmtp_survival_fit"} object.
}
\description{
Runs the Rust \code{margot-rs run-survival} engine to estimate paired or single-arm
discrete-time cumulative incidence, survival (or event-free) curves, paired differences
and ratios, optional bounded monotone PAVA projections, and contiguous right-endpoint
RMTL (plus RMST when no competing event is declared).
}
