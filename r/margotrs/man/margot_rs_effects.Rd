\name{margot_rs_effects}
\alias{margot_rs_effects}
\alias{margot_rs_diagnostics}
\title{Extract tidy effects tables and support/learner diagnostics}
\description{Read exported \code{margot-rs} tables and report metadata into tidy effects and diagnostic summaries without external package dependencies.}
\usage{
margot_rs_effects(x, estimand = NULL, allow_partial = FALSE)

margot_rs_diagnostics(x)
}
\arguments{
\item{x}{A \code{margot_rs_result}, \code{margot_rs_batch_result}, \code{margot_rs_lmtp_result}, or output directory path.}
\item{estimand}{Optional character vector filtering rows by estimand (such as \code{"contrast"} or \code{"risk_ratio"}).}
\item{allow_partial}{Logical. Permit extracting effects from a partial batch with failed outcomes.}
}
\value{\code{margot_rs_effects()} returns a tidy data frame joining log-scale standard errors onto ratio rows and reporting degraded exposure-law counts. \code{margot_rs_diagnostics()} returns a list with \code{summary}, \code{support}, \code{learners} (deduplicating shared exposure and early observation laws across batch outcomes) and \code{degraded}.}
