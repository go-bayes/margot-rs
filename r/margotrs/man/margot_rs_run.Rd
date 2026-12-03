\name{margot_rs_run}
\alias{margot_rs_run}
\alias{margot_rs_run_batch}
\title{Fit one outcome or a batch with the margot-rs executable}
\description{Write a prepared input to disk, run the Rust engine and read its report. A batch shares exposure and early observation fits across its outcomes.}
\usage{
margot_rs_run(input, out_dir, checkpoint_dir = NULL, threads = NULL,
  overwrite = FALSE, export_csv = TRUE, bin = margot_rs_locate_bin(),
  allow_in_repo = FALSE, report_detail = NULL)

margot_rs_run_batch(input, out_dir, threads = NULL, overwrite = FALSE,
  bin = margot_rs_locate_bin(), allow_in_repo = FALSE, report_detail = NULL,
  checkpoint_dir = NULL, export_csv = TRUE)
}
\arguments{
\item{input}{A prepared single-outcome or batch list. The input configuration selects the trim probability. See \code{\link{margot_rs_prepare_input}}.}
\item{out_dir}{Directory for \file{input.json}, \file{report.json} and the optional \file{tables} subdirectory. The input and full report contain participant records.}
\item{checkpoint_dir}{Optional directory for saving and resuming a version-1 single run or a batch of either version. Use the same directory to reuse verified components. Within a batch, the engine refits changed outcomes when the shared specification still matches. Version-2 single runs do not support checkpoints.}
\item{threads}{Optional positive integer overriding the configured thread budget.}
\item{overwrite}{Logical. Permit replacement of existing outputs.}
\item{export_csv}{Logical. Export the estimates, support, learning and timings tables.}
\item{bin}{Path to the \code{margot-rs} executable.}
\item{allow_in_repo}{Logical. Permit output and checkpoints inside a Git checkout.}
\item{report_detail}{Optional override, either \code{"full"} or \code{"compact"}. Compact reports omit participant records.}
}
\value{A \code{margot_rs_result} or \code{margot_rs_batch_result} list with the parsed report and a \code{paths} list. The latter gives input, report and exported table paths. A batch contains individual reports in \code{outcomes}, indexed by name.}
\examples{
\dontrun{
fit <- margot_rs_run(input, out_dir = tempfile(), report_detail = "compact")
margot_rs_read_tables(fit)$estimates
batch_fit <- margot_rs_run_batch(batch, tempfile(), checkpoint_dir = tempfile())
print(batch_fit)
}
}
