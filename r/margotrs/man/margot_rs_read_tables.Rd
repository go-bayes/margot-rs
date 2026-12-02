\name{margot_rs_read_tables}
\alias{margot_rs_read_tables}
\title{Read the four exported CSV tables}
\description{Read the arm estimates and contrasts, support by occasion, learner records and timings exported by the Rust engine.}
\usage{
margot_rs_read_tables(result)
}
\arguments{
\item{result}{A result object from \code{\link{margot_rs_run}} or \code{\link{margot_rs_run_batch}}, a directory containing the four CSV files, or a run output directory containing the exports in its \file{tables} subdirectory.}
}
\value{A named list of four data frames containing \code{estimates}, \code{support}, \code{learning} and \code{timings}. Labels retain their original text. Standard errors and confidence limits are numeric, including when every value is missing. Untimed runs return a timings table with column names and zero rows. An error identifies missing or empty files.}
\examples{
\dontrun{
tables <- margot_rs_read_tables("analysis")
tables$estimates
}
}
