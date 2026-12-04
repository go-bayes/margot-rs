\name{margot_rs_as_lmtp}
\alias{margot_rs_as_lmtp}
\alias{margot_rs_as_margot_lmtp}
\alias{margot_rs_contrast}
\title{Adapt margot-rs fits to lmtp 1.5.4 / margot containers and compute EIF contrasts}
\description{Convert eligible \code{margot-rs} reports with unit-level influence functions (\code{unit_d}) into \code{lmtp}-classed objects backed by \pkg{ife}, build \pkg{margot}-compatible containers, or compute paired additive and ratio contrasts directly in base R.}
\usage{
margot_rs_as_lmtp(x, arm = c("shift", "natural"), outcome = NULL,
  shift = NULL, cluster = NULL, verify_se = TRUE, tol = 1e-10)

margot_rs_as_margot_lmtp(x, contrast_scale = c("additive", "rr"),
  include_pairwise = FALSE, allow_partial = FALSE)

margot_rs_contrast(x, ref = NULL, type = c("additive", "rr"),
  arm_x = "shift", arm_ref = "natural", outcome = NULL, shift_x = NULL,
  shift_ref = NULL, conf_level = 0.95)
}
\arguments{
\item{x}{A \code{margot_rs_result}, \code{margot_rs_batch_result}, \code{margot_rs_lmtp_result}, or (for \code{margot_rs_contrast}) an adapted \code{lmtp} object.}
\item{arm, arm_x, arm_ref}{Arm to extract: \code{"shift"} or \code{"natural"}.}
\item{outcome}{Outcome name when \code{x} is a batch or multi-shift result.}
\item{shift, shift_x, shift_ref}{Shift name when \code{x} or \code{ref} is a multi-shift result.}
\item{cluster}{Named character vector mapping participant IDs to cluster IDs, required only for legacy full reports lacking \code{unit_d}.}
\item{verify_se}{Logical. Verify that the constructed \pkg{ife} standard error matches the Rust engine's reported standard error within \code{tol}.}
\item{tol}{Relative tolerance for SE verification.}
\item{contrast_scale, type}{Contrast scale: \code{"additive"} or \code{"rr"} (risk ratio or ratio of means).}
\item{include_pairwise}{Logical. Include pairwise contrasts between shift arms in addition to shift-versus-natural contrasts.}
\item{allow_partial}{Logical. Permit adapting a partial batch with recorded failed outcomes.}
\item{ref}{Optional reference fit for cross-shift or two-object contrasts. When \code{NULL}, contrasts \code{arm_x} against \code{arm_ref} within \code{x}.}
\item{conf_level}{Two-sided confidence level in \eqn{(0, 1)}.}
}
\details{Reports must carry eligible causal intervals and influence functions (\code{report_detail = "eif"} or \code{"full"}). Point-only and compact reports are refused rather than synthesising intervals. \code{margot_rs_as_lmtp()} requires the suggested \pkg{ife} package and uses \code{unit_d} with unit weights so clustered and weighted standard errors match Rust exactly without double-weighting. \code{margot_rs_contrast()} runs in base R with no optional dependencies.}
\value{\code{margot_rs_as_lmtp()} returns an \code{lmtp}-classed list with \pkg{ife} estimate slot; \code{margot_rs_as_margot_lmtp()} returns a list with \code{models}, \code{contrasts}, \code{individual_tables} and \code{combined_tables}; \code{margot_rs_contrast()} returns an \code{lmtp_contrast}-classed list.}
