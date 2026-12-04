\name{margot_rs_positivity}
\alias{margot_rs_positivity}
\title{Run an outcome-free positivity audit}
\usage{
margot_rs_positivity(
  input, out_dir, threads = NULL, overwrite = FALSE, export_csv = TRUE,
  bin = margot_rs_locate_bin(), allow_in_repo = FALSE,
  report_detail = NULL, checkpoint_dir = NULL, law_store_dir = NULL
)
}
\arguments{
\item{input}{A list from \code{\link{margot_rs_prepare_positivity_input}}.}
\item{out_dir}{Directory for the input, report and optional CSV tables.}
\item{checkpoint_dir}{Optional directory for verified exposure and pre-terminal observation predictions. A schema-v2 run can reuse compatible fits from the same directory. Keep schema-v1 checkpoints in a separate directory. Keep the checkpoint directory under your exclusive write control because anyone who can modify the files can also replace the checksums that detect corruption, and compact runs still store predictions for individual rows in \file{laws/}.}
\item{threads}{Maximum number of threads, given as a positive integer.}
\item{overwrite}{Whether to replace existing outputs.}
\item{export_csv}{Whether to export aggregate CSV tables.}
\item{bin}{Path to the executable \code{margot-rs}.}
\item{allow_in_repo}{Whether to permit output and checkpoints inside a Git checkout.}
\item{report_detail}{Use \code{"compact"} for summaries or \code{"full"} to retain predictions and ratios for each participant. With \code{NULL}, the engine uses \code{input$config$report_detail} if supplied and defaults to \code{"compact"} otherwise.}
\item{law_store_dir}{Optional alias for \code{checkpoint_dir} naming the shared law store directory.}
}
\description{Fit held-out exposure laws and optional observation laws once, then score each policy on the same predictions.}
\details{The report lists support failures, ratios determined by the policy, tails of estimated ratios and effective sample sizes. To obtain the implied prevalence at an occasion, the engine averages policy destination probabilities across reached participants using baseline weights. A completed audit can report blocking reasons for subsequent estimation. Compare \code{exposure_law_digests} with the corresponding field from a schema-version 2 run to confirm that the held-out predictions match. With timings enabled, \code{timings$recovered_shared_laws} counts the fits read from disk.}
\value{A \code{margot_rs_positivity_result} object containing the report and output paths. Use \code{\link{margot_rs_read_tables}} to import the CSV exports.}
