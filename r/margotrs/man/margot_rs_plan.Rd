\name{margot_rs_plan}
\alias{margot_rs_plan}
\title{Validate planning metadata and estimate resource requirements}
\description{Pass planning metadata to the executable to examine the fit graph, required evidence and resource estimates before fitting.}
\usage{
margot_rs_plan(request, out_file = NULL, overwrite = FALSE,
  bin = margot_rs_locate_bin(), allow_in_repo = FALSE)
}
\arguments{
\item{request}{A list of planning metadata or the path to a JSON planning request. For the two-occasion planning contract, supply \code{study$trim} in \eqn{(0, 1]} or a legacy \code{study$profile} as described in \code{\link{margot_rs_prepare_input}}. The executable requires an explicit choice. A prepared cohort is input for \code{\link{margot_rs_run}}.}
\item{out_file}{Optional JSON file for the returned plan.}
\item{overwrite}{Logical. Permit replacement of an existing output file.}
\item{bin}{Path to the \code{margot-rs} executable.}
\item{allow_in_repo}{Logical. Permit a plan output file inside a Git checkout.}
}
\value{A list with the plan status and diagnostics, including the reasons for a conditional or invalid plan.}
\examples{
\dontrun{
plan <- margot_rs_plan("fixtures/invented-tuned.json")
plan$status
}
}
