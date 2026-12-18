# binary discovery, version verification, subprocess execution and law-store pruning

.margotrs_min_engine_version <- "0.10.0"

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

.margotrs_default_bin_dir <- function() {
  file.path(tools::R_user_dir("margotrs", which = "cache"), "bin")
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
    c(
      unname(Sys.which("margot-rs")),
      file.path(.margotrs_default_bin_dir(), executable),
      file.path("target", c("release", "debug"), executable)
    )
  }
  found <- candidates[nzchar(candidates) & file_test("-f", candidates) & file.access(candidates, 1L) == 0L]
  if (!length(found)) {
    stop(
      "Could not locate the margot-rs executable. Install a prebuilt release binary with ",
      "margotrs_install_engine(), or build from source (cargo build --release --locked --bin margot-rs) ",
      "and set MARGOT_RS_BIN.",
      call. = FALSE
    )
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
#' Locates the `margot-rs` executable, runs `margot-rs --version`, checks
#' whether the engine satisfies this package's minimum version floor
#' (`compatible`), and returns version metadata.
#'
#' @param bin Optional path to the `margot-rs` executable. Defaults to
#'   `Sys.getenv("MARGOT_RS_BIN")`, then `PATH`, then the package cache `bin`
#'   directory (`tools::R_user_dir("margotrs", "cache")`), then
#'   `target/{release,debug}`.
#' @param include_source_digest If true, request the SHA-256 source digest from
#'   the engine. Older binaries without this capability raise an error.
#' @return A named list with elements `package_version`, `engine_version`,
#'   `schema_version`, `compatible`, `bin` and, when requested, `source_digest`.
#' @examples
#' \donttest{
#' tryCatch(margotrs_version(), error = function(e) message(conditionMessage(e)))
#' }
#' @export
margotrs_version <- function(bin = NULL, include_source_digest = FALSE) {
  .margotrs_flag(include_source_digest, "include_source_digest")
  bin_path <- .margotrs_locate_bin(bin = bin, check_version = FALSE)
  info <- .margotrs_query_version(bin_path)
  result <- list(
    package_version = .margotrs_pkg_version(),
    engine_version = info$engine_version,
    schema_version = info$schema_version,
    compatible = .margotrs_version_at_least(info$engine_version, .margotrs_min_engine_version),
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
#' @examples
#' \donttest{
#' if (isTRUE(tryCatch(margotrs_version()$compatible, error = function(e) FALSE))) {
#'   law_dir <- tempfile("margotrs-laws-")
#'   dir.create(law_dir)
#'   margotrs_prune_law_store(law_dir, dry_run = TRUE)
#'   unlink(law_dir, recursive = TRUE)
#' }
#' }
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

.margotrs_detect_target <- function(sysname = Sys.info()[["sysname"]],
                                    machine = Sys.info()[["machine"]],
                                    os_type = .Platform$OS.type) {
  sys_l <- tolower(as.character(sysname[[1L]]))
  mach_l <- tolower(as.character(machine[[1L]]))
  if (identical(os_type, "windows") || grepl("^mingw|^windows", sys_l)) {
    if (mach_l %in% c("x86_64", "x86-64", "amd64", "x64")) {
      return(list(target = "x86_64-pc-windows-msvc", ext = "zip", bin = "margot-rs.exe"))
    }
  } else if (identical(sys_l, "darwin")) {
    if (mach_l %in% c("arm64", "aarch64")) {
      return(list(target = "aarch64-apple-darwin", ext = "tar.gz", bin = "margot-rs"))
    }
    if (mach_l %in% c("x86_64", "amd64")) {
      return(list(target = "x86_64-apple-darwin", ext = "tar.gz", bin = "margot-rs"))
    }
  } else if (identical(sys_l, "linux")) {
    if (mach_l %in% c("x86_64", "amd64")) {
      return(list(target = "x86_64-unknown-linux-gnu", ext = "tar.gz", bin = "margot-rs"))
    }
  }
  stop(
    "no prebuilt margot-rs release binary is published for ", sysname, " / ", machine,
    "; build from source with `cargo build --release --locked --bin margot-rs`",
    call. = FALSE
  )
}

.margotrs_target_spec <- function(target) {
  specs <- list(
    "aarch64-apple-darwin" = list(target = "aarch64-apple-darwin", ext = "tar.gz", bin = "margot-rs"),
    "x86_64-apple-darwin" = list(target = "x86_64-apple-darwin", ext = "tar.gz", bin = "margot-rs"),
    "x86_64-unknown-linux-gnu" = list(target = "x86_64-unknown-linux-gnu", ext = "tar.gz", bin = "margot-rs"),
    "x86_64-pc-windows-msvc" = list(target = "x86_64-pc-windows-msvc", ext = "zip", bin = "margot-rs.exe")
  )
  if (!is.character(target) || length(target) != 1L || is.na(target) || !target %in% names(specs)) {
    stop("target must be NULL or one of: ", paste(names(specs), collapse = ", "), call. = FALSE)
  }
  specs[[target]]
}

.margotrs_parse_sha256sums <- function(lines, filename) {
  if (!is.character(lines) || !length(lines)) {
    stop("SHA256SUMS.txt is empty", call. = FALSE)
  }
  for (ln in lines) {
    ln <- trimws(ln)
    if (!nzchar(ln)) next
    m <- regexec("^([0-9a-fA-F]{64})\\s+\\*?(.+)$", ln, perl = TRUE)
    hit <- regmatches(ln, m)[[1L]]
    if (length(hit) == 3L && identical(trimws(hit[[3L]]), filename)) {
      return(tolower(hit[[2L]]))
    }
  }
  stop("archive '", filename, "' not found in SHA256SUMS.txt", call. = FALSE)
}

.margotrs_sha256_file <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  if (.Platform$OS.type == "windows") {
    ps <- Sys.which("powershell")
    if (nzchar(ps)) {
      cmd <- sprintf("(Get-FileHash -Algorithm SHA256 -LiteralPath '%s').Hash", gsub("'", "''", path, fixed = TRUE))
      out <- suppressWarnings(system2(ps, c("-NoProfile", "-Command", cmd), stdout = TRUE, stderr = TRUE))
      if (is.null(attr(out, "status")) && length(out) >= 1L) {
        digest <- tolower(trimws(out[[1L]]))
        if (grepl("^[0-9a-f]{64}$", digest)) return(digest)
      }
    }
    cu <- Sys.which("certutil")
    if (nzchar(cu)) {
      out <- suppressWarnings(system2(cu, c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE, stderr = TRUE))
      if (is.null(attr(out, "status"))) {
        cand <- tolower(gsub("\\s+", "", out))
        hit <- cand[grepl("^[0-9a-f]{64}$", cand)]
        if (length(hit) >= 1L) return(hit[[1L]])
      }
    }
    stop("cannot verify SHA-256 checksum: neither powershell nor certutil is available", call. = FALSE)
  }
  sha256sum_bin <- Sys.which("sha256sum")
  if (nzchar(sha256sum_bin)) {
    out <- suppressWarnings(system2(sha256sum_bin, shQuote(path), stdout = TRUE, stderr = TRUE))
    if (is.null(attr(out, "status")) && length(out) >= 1L) {
      digest <- tolower(sub("\\s+.*$", "", trimws(out[[1L]])))
      if (grepl("^[0-9a-f]{64}$", digest)) return(digest)
    }
  }
  shasum_bin <- Sys.which("shasum")
  if (nzchar(shasum_bin)) {
    out <- suppressWarnings(system2(shasum_bin, c("-a", "256", shQuote(path)), stdout = TRUE, stderr = TRUE))
    if (is.null(attr(out, "status")) && length(out) >= 1L) {
      digest <- tolower(sub("\\s+.*$", "", trimws(out[[1L]])))
      if (grepl("^[0-9a-f]{64}$", digest)) return(digest)
    }
  }
  openssl_bin <- Sys.which("openssl")
  if (nzchar(openssl_bin)) {
    out <- suppressWarnings(system2(openssl_bin, c("dgst", "-sha256", "-r", shQuote(path)), stdout = TRUE, stderr = TRUE))
    if (is.null(attr(out, "status")) && length(out) >= 1L) {
      digest <- tolower(sub("\\s+.*$", "", trimws(out[[1L]])))
      if (grepl("^[0-9a-f]{64}$", digest)) return(digest)
    }
  }
  stop("cannot verify SHA-256 checksum: no sha256sum, shasum, or openssl executable found on PATH", call. = FALSE)
}

.margotrs_default_release_tag <- function() {
  paste0("v", sub("^([0-9]+\\.[0-9]+\\.[0-9]+)\\..*$", "\\1", .margotrs_pkg_version()))
}

#' Download and verify a prebuilt `margot-rs` engine binary
#'
#' Downloads the prebuilt `margot-rs` release archive and `SHA256SUMS.txt` from
#' GitHub Releases, verifies the archive's SHA-256 digest before extraction,
#' smoke-tests `margot-rs --version` (for native-host targets), and installs the
#' executable into `dest_dir` (by default
#' `file.path(tools::R_user_dir("margotrs", "cache"), "bin")`, which `margotrs`
#' discovers automatically in future R sessions without setting
#' `MARGOT_RS_BIN`). Requires no Rust toolchain.
#'
#' @param version Release tag to download (for example `"v0.10.0"`, or
#'   `"0.10.0"`, which is normalised to `"v0.10.0"`). Defaults to the installed
#'   `margotrs` package's three-part release version.
#' @param dest_dir Target directory for the installed executable. Defaults to
#'   `file.path(tools::R_user_dir("margotrs", "cache"), "bin")`.
#' @param target Optional release target triple (`"aarch64-apple-darwin"`,
#'   `"x86_64-apple-darwin"`, `"x86_64-unknown-linux-gnu"`, or
#'   `"x86_64-pc-windows-msvc"`). Auto-detected from the current platform when
#'   `NULL`.
#' @param repo GitHub repository slug `"owner/repo"` (default
#'   `"go-bayes/margot-rs"`).
#' @param overwrite Logical scalar; if `TRUE`, replace an existing executable in
#'   `dest_dir` (default `FALSE`).
#' @param set_env Logical scalar; if `TRUE` (default), set `MARGOT_RS_BIN` to
#'   the installed executable path for the current R session.
#' @param quiet Logical scalar; suppress download and installation messages
#'   (default `FALSE`).
#' @return Invisibly returns the normalised path to the installed executable.
#' @examples
#' \donttest{
#' if (interactive()) {
#'   dest <- tempfile("margotrs-bin-")
#'   margotrs_install_engine(dest_dir = dest)
#'   unlink(dest, recursive = TRUE)
#' }
#' }
#' @export
margotrs_install_engine <- function(
  version = .margotrs_default_release_tag(),
  dest_dir = .margotrs_default_bin_dir(),
  target = NULL,
  repo = "go-bayes/margot-rs",
  overwrite = FALSE,
  set_env = TRUE,
  quiet = FALSE
) {
  if (!is.character(version) || length(version) != 1L || is.na(version) || !nzchar(version)) {
    stop("version must be a single nonempty release version string", call. = FALSE)
  }
  tag <- if (startsWith(version, "v")) version else paste0("v", version)
  if (!grepl("\\Av[0-9]+\\.[0-9]+\\.[0-9]+(?:-[0-9A-Za-z.-]+)?\\z", tag, perl = TRUE)) {
    stop("invalid release version tag '", version, "'", call. = FALSE)
  }
  if (!is.character(dest_dir) || length(dest_dir) != 1L || is.na(dest_dir) || !nzchar(dest_dir)) {
    stop("dest_dir must be a single nonempty directory path", call. = FALSE)
  }
  if (!is.character(repo) || length(repo) != 1L || is.na(repo) ||
      !grepl("\\A[A-Za-z0-9][A-Za-z0-9_-]*(?:\\.[A-Za-z0-9_-]+)*/[A-Za-z0-9][A-Za-z0-9_-]*(?:\\.[A-Za-z0-9_-]+)*\\z",
             repo, perl = TRUE)) {
    stop("repo must be of the form 'owner/name'", call. = FALSE)
  }
  .margotrs_flag(overwrite, "overwrite")
  .margotrs_flag(set_env, "set_env")
  .margotrs_flag(quiet, "quiet")

  host_spec <- tryCatch(.margotrs_detect_target(), error = function(e) NULL)
  spec <- if (is.null(target)) {
    if (is.null(host_spec)) .margotrs_detect_target() else host_spec
  } else {
    .margotrs_target_spec(target)
  }
  is_native_target <- !is.null(host_spec) && identical(spec$target, host_spec$target)
  stem <- sprintf("margot-rs-%s-%s", tag, spec$target)
  archive_name <- sprintf("%s.%s", stem, spec$ext)
  base_url <- sprintf("https://github.com/%s/releases/download/%s", repo, tag)

  dest_dir <- path.expand(dest_dir)
  final_bin <- file.path(dest_dir, spec$bin)
  if (file.exists(final_bin) && !overwrite) {
    stop("margot-rs executable already exists at ", final_bin, "; pass overwrite = TRUE to replace it", call. = FALSE)
  }

  stage <- tempfile("margotrs-install-")
  dir.create(stage, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(stage, recursive = TRUE, force = TRUE), add = TRUE)

  archive_path <- file.path(stage, archive_name)
  sums_path <- file.path(stage, "SHA256SUMS.txt")
  if (!quiet) message("Downloading ", archive_name, " and SHA256SUMS.txt from ", repo, " (", tag, ")...")
  dl_sums <- utils::download.file(paste0(base_url, "/SHA256SUMS.txt"), sums_path, mode = "wb", quiet = quiet)
  if (!identical(as.integer(dl_sums), 0L) || !file.exists(sums_path)) {
    stop("failed to download SHA256SUMS.txt for release ", tag, call. = FALSE)
  }
  dl_arch <- utils::download.file(paste0(base_url, "/", archive_name), archive_path, mode = "wb", quiet = quiet)
  if (!identical(as.integer(dl_arch), 0L) || !file.exists(archive_path)) {
    stop("failed to download ", archive_name, " for release ", tag, call. = FALSE)
  }

  expected_sha <- .margotrs_parse_sha256sums(readLines(sums_path, warn = FALSE), archive_name)
  actual_sha <- .margotrs_sha256_file(archive_path)
  if (!identical(actual_sha, expected_sha)) {
    stop(
      "SHA-256 verification failed for ", archive_name,
      " (expected ", expected_sha, ", got ", actual_sha, "); refusing to install",
      call. = FALSE
    )
  }

  extract_dir <- file.path(stage, "extract")
  dir.create(extract_dir, recursive = TRUE, showWarnings = FALSE)
  if (identical(spec$ext, "zip")) {
    utils::unzip(archive_path, exdir = extract_dir)
  } else {
    rc <- utils::untar(archive_path, exdir = extract_dir)
    if (!identical(as.integer(rc), 0L)) {
      stop("failed to extract archive ", archive_name, call. = FALSE)
    }
  }
  staged_bin <- file.path(extract_dir, stem, spec$bin)
  if (!file_test("-f", staged_bin)) {
    stop("expected executable '", file.path(stem, spec$bin), "' not found inside archive", call. = FALSE)
  }
  if (.Platform$OS.type != "windows") {
    Sys.chmod(staged_bin, mode = "0755")
  }

  # Verify the downloaded binary executes and matches the requested release tag on native hosts
  if (isTRUE(is_native_target)) {
    ver <- .margotrs_query_version(staged_bin)
    expected_ver <- sub("^v", "", tag)
    if (!identical(ver$engine_version, expected_ver)) {
      stop(
        "extracted binary reported version ", ver$engine_version,
        ", expected ", expected_ver, "; refusing to install",
        call. = FALSE
      )
    }
  }

  if (!dir.exists(dest_dir) && !dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("failed to create installation directory: ", dest_dir, call. = FALSE)
  }
  tmp_dest <- file.path(dest_dir, paste0(".", spec$bin, ".tmp.", Sys.getpid()))
  on.exit(unlink(tmp_dest, force = TRUE), add = TRUE)
  if (!isTRUE(file.copy(staged_bin, tmp_dest, overwrite = TRUE))) {
    stop("failed to stage executable into ", dest_dir, call. = FALSE)
  }
  if (.Platform$OS.type != "windows") {
    Sys.chmod(tmp_dest, mode = "0755")
  }
  if (!overwrite) {
    if (file.exists(final_bin)) {
      stop("margot-rs executable already exists at ", final_bin, "; pass overwrite = TRUE to replace it", call. = FALSE)
    }
    if (.Platform$OS.type == "unix") {
      if (!isTRUE(suppressWarnings(file.link(tmp_dest, final_bin)))) {
        stop("failed to install executable at ", final_bin, " (file may already exist)", call. = FALSE)
      }
      unlink(tmp_dest, force = TRUE)
    } else if (!isTRUE(file.rename(tmp_dest, final_bin))) {
      stop("failed to install executable at ", final_bin, call. = FALSE)
    }
  } else if (!isTRUE(file.rename(tmp_dest, final_bin))) {
    stop("failed to replace executable at ", final_bin, call. = FALSE)
  }
  installed <- normalizePath(final_bin, mustWork = TRUE)
  if (isTRUE(set_env)) {
    Sys.setenv(MARGOT_RS_BIN = installed)
  }
  if (!quiet) {
    message("Installed margot-rs ", tag, " (SHA-256 verified) to ", installed)
  }
  invisible(installed)
}
