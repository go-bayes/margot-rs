\name{margot_rs_read_tables}
\alias{margot_rs_read_tables}
\title{Read exported CSV tables}
\description{Read the arm estimates and contrasts, support by occasion, learner records and timings exported by the Rust engine.}
\usage{
margot_rs_read_tables(result)
}
\arguments{
\item{result}{A result object from \code{\link{margot_rs_run}}, \code{\link{margot_rs_run_batch}} or \code{\link{margot_rs_positivity}}, a directory containing the CSV files, or a run output directory containing the exports in its \file{tables} subdirectory.}
}
\value{For estimation, a named list of data frames containing \code{estimates}, \code{support}, \code{learning} and \code{timings}. For positivity audits, the list contains \code{policies}, \code{support}, \code{exposure_levels}, \code{learning} and \code{timings}. Labels retain their original text. Standard errors, confidence limits and numeric diagnostics retain their numeric type, including when every value is missing. The \code{estimates} table gives the trim value and regularisation label, the largest final cumulative factors for each arm before and after multiplication by baseline weight, and the share of squared centred contrast scores from the top one percent of independent units. For trimmed runs, the zero-refit correction shift gives the change from applying raw cumulative factors to the fitted outcome regressions. Its plug-in standard error uses the declared independent units and holds the supplied baseline weights, fitted nuisance functions and empirical cap thresholds fixed. The approximate plug-in Wald intervals also hold the fitted nuisance functions and empirical cap thresholds fixed. The \code{support} table reports the fraction of positive joint factor mass retained at each occasion. Untimed runs return a timings table with column names and zero rows. An error identifies missing or empty files.}
\examples{
\dontrun{
tables <- margot_rs_read_tables("analysis")
tables$estimates
}
}
