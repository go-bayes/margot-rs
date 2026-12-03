\name{margot_rs_inspect}
\alias{margot_rs_inspect}
\title{Inspect a plan or a saved analysis report}
\description{Call the executable to summarise a planning report, a single-outcome report or a batch report. Summaries include the resolved trim value and regularisation label. Run summaries also show retained factor mass, cumulative-factor and contrast concentration, and the zero-refit correction shift where available.}
\usage{
margot_rs_inspect(report_path, format = c("text", "json"),
  bin = margot_rs_locate_bin())
}
\arguments{
\item{report_path}{Path to a JSON plan or report produced by the engine.}
\item{format}{Return a text summary or parse the JSON summary into an R list.}
\item{bin}{Path to the \code{margot-rs} executable.}
}
\value{A single character string for \code{"text"} or a list for \code{"json"}.}
\examples{
\dontrun{
cat(margot_rs_inspect(file.path("analysis", "report.json")))
}
}
