\name{margot_rs_read_tables}
\alias{margot_rs_read_tables}
\alias{margot_rs_read_stage_predictions}
\title{Read exported CSV tables and retained stage predictions}
\description{Read the arm estimates and contrasts, support by occasion, learner records and timings exported by the Rust engine, or extract participant-level \code{stage_predictions} and \code{outer_membership} from a saved full-detail single-arm report.}
\usage{
margot_rs_read_tables(result)

margot_rs_read_stage_predictions(x, outcome = NULL, bin = NULL)
}
\arguments{
\item{result}{A result object from \code{\link{margot_rs_run}}, \code{\link{margot_rs_run_batch}} or \code{\link{margot_rs_positivity}}, a directory containing the CSV files, or a run output directory containing the exports in its \file{tables} subdirectory.}
\item{x}{A single-arm \code{margot_rs_result} or \code{margot_rs_batch_result}, a path to \file{report.json}, or an output directory containing \file{report.json}.}
\item{outcome}{Optional outcome name when \code{x} is a batch report; when \code{NULL}, returns a named list keyed by outcome.}
\item{bin}{Optional path to the \code{margot-rs} executable, used when reading from disk.}
}
\details{When a saved \file{report.json} exceeds \code{getOption("margot_rs.disk_backed_full_threshold_bytes", 64 * 1024 * 1024)}, \code{\link{margot_rs_run}} and \code{\link{margot_rs_run_batch}} load a bounded EIF projection (\code{margot-rs inspect --format json --include-eif}) into memory, omitting \code{cross_fitted_laws}, \code{outer_membership} and \code{stage_predictions} from the returned R object while keeping the complete \file{report.json} on disk. \code{margot_rs_read_stage_predictions()} returns \code{stage_predictions} and \code{outer_membership} directly when present in memory, or streams them from the saved \file{report.json} via \code{margot-rs inspect --format json --include-stage-predictions} without loading \code{cross_fitted_laws}.}
\value{For estimation, a named list of data frames containing \code{estimates}, \code{support}, \code{learning} and \code{timings} (using \code{estimand = "policy"}, \code{arm = "policy"} and \code{phase = "sdr"} for single-arm reports; participant-level \code{stage_predictions} are never exported to aggregate CSVs). For positivity audits, the list contains \code{policies}, \code{support}, \code{exposure_levels}, \code{learning} and \code{timings}. Labels retain their original text. Standard errors, confidence limits and numeric diagnostics retain their numeric type, including when every value is missing. The \code{estimates} table gives the trim value and regularisation label, the largest final cumulative factors for each arm before and after multiplication by baseline weight, and the share of squared centred contrast scores from the top one percent of independent units. For trimmed runs, the zero-refit correction shift gives the change from applying raw cumulative factors to the fitted outcome regressions. Its plug-in standard error uses the declared independent units and holds the supplied baseline weights, fitted nuisance functions and empirical cap thresholds fixed. The approximate plug-in Wald intervals also hold the fitted nuisance functions and empirical cap thresholds fixed. The \code{support} table reports the fraction of positive joint factor mass retained at each occasion. Untimed runs return a timings table with column names and zero rows. An error identifies missing or empty files.}
\examples{
\dontrun{
tables <- margot_rs_read_tables("analysis")
tables$estimates
}
}
