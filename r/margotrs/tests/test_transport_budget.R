library(margotrs)

# Opt-in 47,224 x 512 transport memory & wall-time budget test.
# Run with MARGOTRS_BENCHMARK=1 to exercise full large-cohort scale; otherwise runs a tiny sanity check.
test_transport_budget <- function() {
  full_scale <- identical(Sys.getenv("MARGOTRS_BENCHMARK"), "1")
  n <- if (full_scale) 47224L else 200L
  p <- if (full_scale) 512L else 12L

  set.seed(42L)
  cols <- vector("list", p + 4L)
  names(cols) <- c("id", "a1", "a2", "y", sprintf("W%03d", seq_len(p)))
  cols$id <- sprintf("id%06d", seq_len(n))
  cols$a1 <- sample(0:1, n, replace = TRUE)
  cols$a2 <- sample(0:1, n, replace = TRUE)
  cols$y <- stats::rnorm(n)
  for (j in seq_len(p)) {
    cols[[j + 4L]] <- stats::rnorm(n)
  }
  df <- structure(cols, class = "data.frame", row.names = .set_row_names(n))
  rm(cols)
  cov_names <- sprintf("W%03d", seq_len(p))

  gc_base <- gc(reset = TRUE)
  base_vcells_mb <- gc_base["Vcells", "used"] * 8 / (1024 * 1024)
  t0 <- proc.time()[["elapsed"]]
  spec <- margotrs_lmtp_spec(
    data = df, id = "id", exposures = c("a1", "a2"),
    exposure_domain = 0:1, baseline = cov_names
  )
  t_spec <- proc.time()[["elapsed"]] - t0

  lrn <- margotrs_lmtp_learners(preset = "linear", exposure_preset = "exposure_linear",
                                observation_preset = "observation_linear")
  ro <- margotrs:::.margotrs_resolve_outcomes(spec, "y", "continuous")
  root <- tempfile("margotrs-bench-")
  dir.create(root, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)

  body_path <- file.path(root, "body.jsonpart")
  t1 <- proc.time()[["elapsed"]]
  margotrs:::.margotrs_stream_batch_body(body_path, spec, 0:1, ro, "continuous", lrn)
  t_stream <- proc.time()[["elapsed"]] - t1
  gc_after <- gc()
  peak_vcells_delta_mb <- (gc_after["Vcells", "max used"] * 8 / (1024 * 1024)) - base_vcells_mb
  body_mb <- file.info(body_path)$size / (1024 * 1024)

  # splice 4 shifts onto the single pre-serialised body
  hdr <- list(schema_version = 2L,
              natural = margotrs:::.margotrs_policy_natural_wire(0:1),
              shift = margotrs:::.margotrs_compile_policy(margotrs_lmtp_policy_static(1L), 0:1, 2L),
              config = list(outer_folds = 5L, inner_folds = 5L, root_seed = 42L, combiner = "simplex",
                            trim = 0.999, inference = "interval_required", outcome_kind = "continuous",
                            exposure = lrn$exposure, observation = lrn$observation,
                            terminal = lrn$continuous_outcome, stage_one = lrn$stage_one))
  t2 <- proc.time()[["elapsed"]]
  for (k in seq_len(4L)) {
    margotrs:::.margotrs_splice_batch_input(file.path(root, paste0("shift_", k, ".json")), hdr, body_path)
  }
  t_splice <- proc.time()[["elapsed"]] - t2

  # verify omitted default missingness keeps JSON lean (read bounded 4 KiB prefix only)
  con <- file(body_path, open = "rb")
  on.exit(close(con), add = TRUE)
  head_raw <- readBin(con, what = "raw", n = 4096L)
  head_txt <- rawToChar(head_raw[head_raw != as.raw(0L)])
  stopifnot(!grepl('"original_missingness"', head_txt, fixed = TRUE))

  if (full_scale) {
    cat(sprintf("Transport benchmark (%d x %d): spec=%.2fs, stream=%.2fs (%.1f MB, +%.1f MB peak Vcells), 4x splice=%.2fs\n",
                n, p, t_spec, t_stream, body_mb, peak_vcells_delta_mb, t_splice))
    stopifnot(t_stream < 120, t_splice < 30, peak_vcells_delta_mb < 150)
  }
}

test_transport_budget()
