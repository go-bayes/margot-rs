\name{print.margot_rs_result}
\alias{print.margot_rs_result}
\alias{print.margot_rs_batch_result}
\title{Print fitted policy estimates}
\description{For a single outcome, print the arm estimates (and contrast and ratio in paired mode, or the single \code{policy} arm and any binary out-of-range note in single-arm mode), uncertainty, degraded exposure-law warnings, and timing status. For a batch, print the shifted-minus-natural contrast (or \code{policy} estimate in single-arm mode), standard error, 95\% confidence interval or unavailability reasons, and any degraded exposure-law warnings for each outcome. Both methods display the trim value and regularisation label when the report includes them.}
\usage{
\method{print}{margot_rs_result}(x, ...)
\method{print}{margot_rs_batch_result}(x, ...)
}
\arguments{
\item{x}{A result from \code{\link{margot_rs_run}} or \code{\link{margot_rs_run_batch}}.}
\item{...}{Additional arguments to the print generic. Neither method uses them.}
}
\value{The input object, invisibly.}
\examples{
\dontrun{
fit <- margot_rs_run(input, tempfile())
print(fit)
}
}
