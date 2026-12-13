# binary discovery, version verification, subprocess execution and law-store pruning

.margotrs_min_engine_version <- "0.9.0"

.margotrs_version_at_least <- function(actual, minimum) {
  no_build <- sub("\\+.*$", "", actual)
  core <- sub("-.*$", "", no_build)
  is_pre <- grepl("-", no_build, fixed = TRUE)
  v_act <- numeric_version(core)
  v_min <- numeric_version(minimum)
  if (v_act > v_min) return(TRUE)
  if (v_act < v_min) return(FALSE)
  !is_pre
}

.margotrs_locate_bin <- function(bin = NULL, check_version = TRUE) {
  raw_bin <- if (is.null(bin)) Sys.getenv("MARGOT_RS_BIN") else bin
  if (!is.character(raw_bin) || length(raw_bin) != 1L || is.na(raw_bin)) {
    stop("bin must be NULL or a single path string", call. = FALSE)
  }
  executable <- if (.Platform$OS.type == "windows") "margot-rs.exe" else "margot-rs"
  candidates <- if (nzchar(raw_bin)) {
    c(path.expand(raw_bin), unname(Sys.which(raw_bin)))
  } else {
    c(unname(Sys.which("margot-rs")), file.path("target", c("release", "debug"), executable))
  }
  found <- candidates[nzchar(candidates) & file_test("-f", candidates) & file.access(candidates, 1L) == 0L]
  if (!length(found)) {
    stop("Set MARGOT_RS_BIN to the executable built with cargo build --release --bin margot-rs.", call. = FALSE)
  }
  resolved <- normalizePath(found[[1L]], mustWork = TRUE)
  if (isTRUE(check_version)) {
    ver <- .margotrs_query_version(resolved)
    if (!.margotrs_version_at_least(ver$engine_version, .margotrs_min_engine_version)) {
      stop("margot-rs binary at ", resolved, " reports version ", ver$engine_version,
           ", but margotrs ", .margotrs_pkg_version(), " requires >= ", .margotrs_min_engine_version,
           call. = FALSE)
    }
  }
  resolved
}

.margotrs_version_cache <- new.env(parent = emptyenv())

.margotrs_query_version <- function(bin_path) {
  fi <- file.info(bin_path)
  cache_key <- paste(bin_path, fi$size, as.numeric(fi$mtime), sep = "|")
  cached <- .margotrs_version_cache[[cache_key]]
  if (!is.null(cached)) return(cached)
  out <- tryCatch(
    suppressWarnings(system2(bin_path, "--version", stdout = TRUE, stderr = TRUE)),
    error = function(e) stop("failed to execute margot-rs --version at ", bin_path, ": ", conditionMessage(e), call. = FALSE)
  )
  st <- attr(out, "status")
  if (!is.null(st) && !identical(as.integer(st), 0L)) {
    stop("margot-rs --version exited ", st, " at ", bin_path, ": ", paste(out, collapse = "\n"), call. = FALSE)
  }
  line <- paste(trimws(out), collapse = " ")
  m <- regexec("margot-rs\\s+([0-9]+\\.[0-9]+\\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\\+[0-9A-Za-z.-]+)?)\\s+\\(schema\\s+([0-9]+)\\)", line, perl = TRUE)
  hit <- regmatches(line, m)[[1L]]
  if (length(hit) < 3L) {
    stop("unexpected margot-rs --version output at ", bin_path, ": ", line, call. = FALSE)
  }
  info <- list(
    engine_version = hit[[2L]],
    schema_version = as.integer(hit[[3L]]),
    raw = line
  )
  .margotrs_version_cache[[cache_key]] <- info
  info
}

#' Report package and engine versions
#'
#' Locates the `margot-rs` executable, runs `margot-rs --version`, verifies
#' compatibility with this R package, and returns version metadata.
#'
#' @param bin Optional path to the `margot-rs` executable. Defaults to
#'   `Sys.getenv("MARGOT_RS_BIN")`, then `PATH`, then `target/{release,debug}`.
#' @param include_source_digest If true, request the SHA-256 source digest from
#'   the engine. Older binaries without this capability raise an error.
#' @return A named list with elements `package_version`, `engine_version`,
#'   `schema_version`, `bin` and, when requested, `source_digest`.
#' @export
margotrs_version <- function(bin = NULL, include_source_digest = FALSE) {
  bin_path <- .margotrs_locate_bin(bin = bin, check_version = FALSE)
  info <- .margotrs_query_version(bin_path)
  result <- list(
    package_version = .margotrs_pkg_version(),
    engine_version = info$engine_version,
    schema_version = info$schema_version,
    bin = bin_path
  )
  if (isTRUE(include_source_digest)) {
    source_id <- suppressWarnings(system2(bin_path, "--source-digest", stdout = TRUE, stderr = TRUE))
    if (length(source_id) != 1L || !is.null(attr(source_id, "status")) ||
        !grepl("^[a-f0-9]{64}$", source_id)) {
      stop("This engine did not supply a valid source digest.", call. = FALSE)
    }
    result$source_digest <- source_id
  }
  result
}

.margotrs_format_degraded_records <- function(records) {
  if (!is.list(records) || !length(records)) return("")
  parts <- vapply(records, function(rec) {
    task <- as.character(.margotrs_or(rec$task, "unknown"))
    failed <- paste(unlist(rec$failed_candidates), collapse = ", ")
    reasons <- paste(unlist(rec$failure_reasons), collapse = "; ")
    surv <- paste(unlist(rec$surviving_candidates), collapse = ", ")
    paste0(
      task, " [failed: ", if (nzchar(failed)) failed else "none",
      if (nzchar(reasons)) paste0("; reasons: ", reasons) else "",
      "; surviving: ", if (nzchar(surv)) surv else "none", "]"
    )
  }, character(1L))
  paste(parts, collapse = "; ")
}

.margotrs_call <- function(bin, args, stdout, partial_batch_output = NULL) {
  stderr <- tempfile()
  on.exit(unlink(stderr), add = TRUE)
  status <- system2(bin, shQuote(args), stdout = stdout, stderr = stderr)
  if (identical(status, 0L)) return(invisible(status))
  err_text <- if (file.exists(stderr)) paste(readLines(stderr, warn = FALSE), collapse = "\n") else ""
  reply <- tryCatch(jsonlite::read_json(stdout, simplifyVector = FALSE), error = function(e) NULL)
  if (!is.null(partial_batch_output) && identical(status, 3L) && file.exists(partial_batch_output)) {
    partial <- tryCatch(.margotrs_inspect_json(partial_batch_output, bin = bin), error = function(e) NULL)
    if (identical(partial$status, "partial") && length(partial$outcomes) > 0L && length(partial$failed_outcomes) > 0L) {
      return(invisible(status))
    }
  }
  msg <- err_text
  if (!is.null(reply$error)) {
    msg <- as.character(jsonlite::toJSON(reply$error, auto_unbox = TRUE))
  }
  if (!is.null(reply$degraded_laws) && length(reply$degraded_laws)) {
    deg_summary <- .margotrs_format_degraded_records(reply$degraded_laws)
    if (nzchar(deg_summary)) {
      msg <- paste0(msg, " | degraded_laws: ", deg_summary)
    }
  }
  err_cond <- structure(
    list(
      message = paste0("margot-rs ", args[[1L]], " exited ", status, if (nzchar(msg)) paste0(": ", msg)),
      call = NULL,
      exit_status = status,
      error = reply$error,
      degraded_laws = reply$degraded_laws
    ),
    class = c("margotrs_engine_error", "error", "condition")
  )
  stop(err_cond)
}

.margotrs_inspect_json <- function(report_path, bin) {
  stdout <- tempfile(fileext = ".json")
  on.exit(unlink(stdout), add = TRUE)
  .margotrs_call(bin, c("inspect", report_path, "--format", "json"), stdout)
  jsonlite::read_json(stdout, simplifyVector = FALSE)
}

.margotrs_inspect_projection <- function(report_path, bin, include_eif = FALSE,
                                         include_stage_predictions = FALSE,
                                         include_scores = FALSE, outcome = NULL) {
  stdout <- tempfile(fileext = ".json")
  on.exit(unlink(stdout), add = TRUE)
  args <- c("inspect", report_path, "--format", "json")
  if (isTRUE(include_eif)) args <- c(args, "--include-eif")
  if (isTRUE(include_stage_predictions)) args <- c(args, "--include-stage-predictions")
  if (isTRUE(include_scores)) args <- c(args, "--include-scores")
  if (!is.null(outcome)) args <- c(args, paste0("--outcome=", outcome))
  .margotrs_call(bin, args, stdout)
  jsonlite::read_json(stdout, simplifyVector = FALSE)
}

#' Prune orphaned or stale entries from a shared law store
#'
#' Wraps `margot-rs prune-law-store` to inspect or remove unreferenced entries
#' in a reusable nuisance law store directory. Defaults to `dry_run = TRUE`.
#'
#' @param law_store_dir Path to the law store directory.
#' @param dry_run Logical scalar; if `TRUE` (the default), report candidates
#'   without deleting any files.
#' @param stale_builds Logical scalar; if `TRUE`, also prune entries produced
#'   by older engine build fingerprints.
#' @param allow_in_repo Logical scalar; allow directories inside a Git checkout.
#' @param bin Optional path to the `margot-rs` executable.
#' @return A list parsed from the `margot-rs prune-law-store` JSON report.
#' @export
margotrs_prune_law_store <- function(law_store_dir, dry_run = TRUE, stale_builds = FALSE,
                                     allow_in_repo = FALSE, bin = NULL) {
  .margotrs_flag(dry_run, "dry_run")
  .margotrs_flag(stale_builds, "stale_builds")
  resolved_dir <- .margotrs_assert_external_dir(law_store_dir, allow_in_repo = allow_in_repo)
  if (!dir.exists(resolved_dir)) {
    stop("law_store_dir does not exist: ", resolved_dir, call. = FALSE)
  }
  bin_path <- .margotrs_locate_bin(bin = bin)
  stdout <- tempfile(fileext = ".json")
  on.exit(unlink(stdout), add = TRUE)
  args <- c(
    "prune-law-store", resolved_dir,
    if (dry_run) "--dry-run",
    if (stale_builds) "--stale-builds"
  )
  .margotrs_call(bin_path, args, stdout)
  jsonlite::read_json(stdout, simplifyVector = FALSE)
}
