\name{margot_rs_run}
\alias{margot_rs_run}
\alias{margot_rs_run_batch}
\title{Fit one outcome or a batch with the margot-rs executable}
\description{Write a prepared input to disk, run the Rust engine and read its report. A batch shares exposure and early observation fits across its outcomes.}
\usage{
margot_rs_run(input, out_dir, checkpoint_dir = NULL, threads = NULL,
  overwrite = FALSE, export_csv = TRUE, bin = margot_rs_locate_bin(),
  allow_in_repo = FALSE, report_detail = NULL, law_store_dir = NULL)

margot_rs_run_batch(input, out_dir, threads = NULL, overwrite = FALSE,
  bin = margot_rs_locate_bin(), allow_in_repo = FALSE, report_detail = NULL,
  checkpoint_dir = NULL, export_csv = TRUE, law_store_dir = NULL,
  continue_on_outcome_error = FALSE)
}
\arguments{
\item{input}{A prepared single-outcome or batch list. The input configuration selects the trim probability. See \code{\link{margot_rs_prepare_input}}.}
\item{out_dir}{Directory for \file{input.json}, \file{report.json} and the optional \file{tables} subdirectory. The input and full report contain participant records.}
\item{checkpoint_dir}{Optional directory for saving and resuming fits in either schema. In schema v2, a single run reuses compatible exposure laws, observation laws and terminal outcome predictions. A batch also saves completed outcome reports and refits changed outcomes when the shared specification matches. Keep schema-v1 checkpoints in a separate directory. Keep the checkpoint directory under your exclusive write control because anyone who can modify the files can also replace the checksums that detect corruption, and compact runs still store predictions for individual rows in \file{laws/}.}
\item{threads}{Optional positive integer overriding the configured thread budget.}
\item{overwrite}{Logical. Permit replacement of existing outputs.}
\item{export_csv}{Logical. Export the estimates, support, learning and timings tables.}
\item{bin}{Path to the \code{margot-rs} executable.}
\item{allow_in_repo}{Logical. Permit output and checkpoints inside a Git checkout.}
\item{report_detail}{Optional override: \code{"full"}, \code{"compact"}, or (for schema v2) \code{"eif"}. Compact reports omit participant records; \code{"eif"} retains unit-level influence functions (\code{unit_d}) for eligible intervals while omitting bulky nuisance arrays.}
\item{law_store_dir}{Optional schema-v2 directory for cross-policy content-addressed law reuse.}
\item{continue_on_outcome_error}{Logical. For schema-v2 batches, isolate per-outcome validation and fitting errors into \code{failed_outcomes} (returning a partial batch with a warning) while keeping shared-law and checkpoint errors fatal.}
}
\details{Schema-v2 runs can reuse exposure and pre-terminal observation fits from \code{\link{margot_rs_positivity}}. Changing the policy or trim in a single run preserves compatible laws and terminal outcome predictions. Full checkpoints can serve compact reports. A full report refits entries saved with compact detail. Enable timings to see the counts recovered from disk.}
\value{A \code{margot_rs_result} or \code{margot_rs_batch_result} list with the parsed report and a \code{paths} list. The latter gives input, report and exported table paths. A batch contains individual reports in \code{outcomes}, indexed by name.}
\examples{
\dontrun{
fit <- margot_rs_run(input, out_dir = tempfile(), report_detail = "compact")
margot_rs_read_tables(fit)$estimates
batch_fit <- margot_rs_run_batch(batch, tempfile(), checkpoint_dir = tempfile())
print(batch_fit)
}
}
