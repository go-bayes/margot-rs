# crash-safe directory locking, staged execution, CSV table import and manifest I/O

.margotrs_table_names <- c("estimates", "support", "learning", "timings")
.margotrs_positivity_table_names <- c("policies", "support", "exposure_levels", "learning", "timings")

.margotrs_table_paths <- function(directory, table_names = .margotrs_table_names) {
  setNames(file.path(directory, paste0(table_names, ".csv")), table_names)
}

.margotrs_pid_alive <- function(pid) {
  if (!is.numeric(pid) || length(pid) != 1L || is.na(pid) || pid <= 0) return(TRUE)
  pid_int <- as.integer(pid)
  if (.Platform$OS.type == "unix") {
    out <- tryCatch(
      suppressWarnings(system2("ps", c("-p", as.character(pid_int), "-o", "pid="), stdout = TRUE, stderr = FALSE)),
      error = function(e) "alive"
    )
    st <- attr(out, "status")
    if (!is.null(st) && st != 0L) return(FALSE)
    return(any(nzchar(trimws(out))))
  }
  TRUE
}

.margotrs_escape_regex <- function(x) {
  gsub("([][{}()+*^$.|?\\\\])", "\\\\\\1", x)
}

.margotrs_worker_alive_for_dir <- function(lock, out_dir) {
  if (.Platform$OS.type != "unix") return(FALSE)
  lines <- tryCatch(
    suppressWarnings(system2("ps", c("-ww", "-ax", "-o", "pid=,args="), stdout = TRUE, stderr = FALSE)),
    error = function(e) character()
  )
  if (!length(lines)) return(FALSE)
  target_lock <- normalizePath(lock, mustWork = FALSE)
  target_out <- normalizePath(out_dir, mustWork = FALSE)
  boundary_pat <- function(p) paste0("(^|[[:space:]'\"=])", .margotrs_escape_regex(p), "($|[/[:space:]'\"])")
  pat_lock <- boundary_pat(target_lock)
  pat_out <- boundary_pat(target_out)
  any(grepl("(^|[/[:space:]])margot-rs([[:space:]]|$)", lines, perl = TRUE) &
      (grepl(pat_lock, lines, perl = TRUE) | grepl(pat_out, lines, perl = TRUE)))
}

.margotrs_write_owner <- function(lock, owner_meta) {
  tmp <- file.path(lock, "owner.json.tmp")
  dest <- file.path(lock, "owner.json")
  .margotrs_write_json(owner_meta, tmp)
  if (!isTRUE(suppressWarnings(file.rename(tmp, dest)))) {
    stop("cannot update client lock journal: ", dest, call. = FALSE)
  }
  invisible(dest)
}

.margotrs_copy_backup_atomic <- function(src, dest) {
  tmp <- paste0(dest, ".tmp")
  unlink(tmp, expand = FALSE)
  if (!isTRUE(file.copy(src, tmp, overwrite = TRUE))) return(FALSE)
  src_sz <- suppressWarnings(file.info(src)$size)
  tmp_sz <- suppressWarnings(file.info(tmp)$size)
  if (!is.finite(src_sz) || !is.finite(tmp_sz) || src_sz != tmp_sz) {
    unlink(tmp, expand = FALSE)
    return(FALSE)
  }
  if (!isTRUE(suppressWarnings(file.rename(tmp, dest)))) {
    unlink(tmp, expand = FALSE)
    return(FALSE)
  }
  TRUE
}

.margotrs_acquire_recovery_guard <- function(recover_lock, this_host) {
  tmp <- tempfile(".margot-recover-", tmpdir = dirname(recover_lock))
  on.exit(unlink(tmp, expand = FALSE), add = TRUE)
  jsonlite::write_json(
    list(pid = Sys.getpid(), host = this_host, started_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")),
    tmp, auto_unbox = TRUE
  )
  isTRUE(suppressWarnings(file.link(tmp, recover_lock)))
}

.margotrs_try_recover_stale_lock <- function(lock, out_dir) {
  this_host <- as.character(Sys.info()[["nodename"]])
  recover_lock <- paste0(lock, ".recovering")
  if (!.margotrs_acquire_recovery_guard(recover_lock, this_host)) return(FALSE)
  on.exit(unlink(recover_lock, expand = FALSE), add = TRUE)

  if (!dir.exists(lock)) return(FALSE)
  owner_path <- file.path(lock, "owner.json")
  if (!file.exists(owner_path)) return(FALSE)
  owner <- tryCatch(jsonlite::read_json(owner_path, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(owner) || is.null(owner$pid) || is.null(owner$host)) return(FALSE)
  if (!identical(as.character(owner$host), this_host)) return(FALSE)
  if (.margotrs_pid_alive(as.numeric(owner$pid))) return(FALSE)
  if (.margotrs_worker_alive_for_dir(lock, out_dir)) return(FALSE)

  stage <- if (is.null(owner$stage)) "legacy" else as.character(owner$stage)
  prev_input <- file.path(lock, "previous-input")
  prev_report <- file.path(lock, "previous-report")
  input_path <- file.path(out_dir, "input.json")
  report_path <- file.path(out_dir, "report.json")
  retired_map <- owner$retired_tables

  if (identical(stage, "committed")) {
    if (is.list(retired_map) && length(retired_map)) {
      for (entry in retired_map) {
        if (!is.null(entry$retired) && file.exists(entry$retired)) {
          unlink(entry$retired, expand = FALSE)
        }
      }
    }
  } else if (identical(stage, "preparing") || identical(stage, "running") || identical(stage, "legacy")) {
    if (file.exists(prev_input) && !file.exists(input_path)) {
      if (!isTRUE(suppressWarnings(file.rename(prev_input, input_path)))) return(FALSE)
    }
    if (file.exists(prev_report) && !file.exists(report_path)) {
      if (!isTRUE(suppressWarnings(file.rename(prev_report, report_path)))) return(FALSE)
    }
  } else {
    had_input <- isTRUE(owner$had_input)
    had_report <- isTRUE(owner$had_report)
    if (had_input) {
      if (file.exists(prev_input) && !isTRUE(suppressWarnings(file.rename(prev_input, input_path)))) return(FALSE)
    } else if (file.exists(input_path)) {
      if (unlink(input_path, expand = FALSE) != 0L) return(FALSE)
    }
    if (had_report) {
      if (file.exists(prev_report) && !isTRUE(suppressWarnings(file.rename(prev_report, report_path)))) return(FALSE)
    } else if (file.exists(report_path)) {
      if (unlink(report_path, expand = FALSE) != 0L) return(FALSE)
    }
    retired_dests <- character()
    if (is.list(retired_map) && length(retired_map)) {
      for (entry in retired_map) {
        if (!is.null(entry$dest)) retired_dests <- c(retired_dests, as.character(entry$dest))
        if (!is.null(entry$retired) && !is.null(entry$dest) && file.exists(entry$retired)) {
          if (!isTRUE(suppressWarnings(file.rename(entry$retired, entry$dest)))) return(FALSE)
        }
      }
    }
    if (!is.null(owner$tables_dir) && dir.exists(owner$tables_dir)) {
      all_csvs <- .margotrs_table_paths(
        owner$tables_dir,
        union(.margotrs_table_names, .margotrs_positivity_table_names)
      )
      for (p in all_csvs) {
        if (!p %in% retired_dests && file.exists(p)) {
          if (unlink(p, expand = FALSE) != 0L || file.exists(p)) return(FALSE)
        }
      }
    }
  }
  if (unlink(lock, recursive = TRUE, expand = FALSE) != 0L) return(FALSE)
  message("recovered stale margot-rs client lock (stage=", stage, ") from dead PID ",
          owner$pid, " in ", out_dir)
  TRUE
}

.margotrs_publish_file <- function(staged, dest, overwrite) {
  if (overwrite) {
    if (!file.rename(staged, dest)) stop("cannot publish ", basename(dest), call. = FALSE)
  } else if (!suppressWarnings(file.link(staged, dest))) {
    stop("cannot publish ", basename(dest),
         ": target exists or filesystem does not support atomic no-replace hard links (use overwrite = TRUE if replacing)",
         call. = FALSE)
  }
  TRUE
}

# read exported CSV tables with exact column types (preserving "001" and "NA" outcome labels)
.margotrs_read_tables_dir <- function(tables_dir, table_names = .margotrs_table_names) {
  paths <- .margotrs_table_paths(tables_dir, table_names)
  missing_tables <- !file_test("-f", paths)
  if (any(missing_tables)) {
    stop("Missing exported CSV tables in ", tables_dir, ": ",
         paste0(table_names[missing_tables], ".csv", collapse = ", "), call. = FALSE)
  }
  lapply(paths, function(path) {
    size <- file.size(path)
    if (is.na(size) || size == 0) stop("Empty or unreadable exported CSV file: ", path, call. = FALSE)
    header_line <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
    if (!length(header_line) || !nzchar(trimws(header_line))) stop("Empty CSV header in ", path, call. = FALSE)
    columns <- names(utils::read.csv(text = header_line, check.names = FALSE))
    labels <- c("outcome", "estimand", "scale", "unavailable_reasons", "interval_status",
                "regularisation_status", "regularisation_note", "arm", "role",
                "candidate", "failure_reason", "phase", "resumed_component", "diagnostic", "policy_name",
                "policy_kind", "policy", "blocking_reasons", "preview_basis", "trim_scope",
                "thresholds_by_occasion", "exposure_law_digest",
                "observed_mass_quantiles", "observed_q_quantiles", "mechanical_constants", "ratio_quantiles",
                "predicted_prob_quantiles", "calibration")
    classes <- ifelse(columns %in% labels, "character", NA_character_)
    classes[columns %in% c("interval_available", "failed", "skipped_identity_exposure_law")] <- "logical"
    classes[columns %in% c("occasion", "reached", "unreached", "reached_censored", "policy_zero", "positive",
                           "observed", "zero_observed_mass", "positive_above_cap", "fold",
                           "missing_predictions", "observed_next", "censored_next", "zero_q_on_observed",
                           "policy_zero_count", "mechanical_branch_count", "estimated_positive_count",
                           "estimated_zero_count", "invalid_ratio_count", "zero_fitted_destination_mass_count",
                           "unseen_demanded_level_in_training_fold_count", "observed_count", "min_outer_train_count",
                           "zero_count_train_folds", "zero_predicted_mass_count")] <- "integer"
    classes[columns %in% c("point", "standard_error", "ci_low", "ci_high", "exposure_outside_fraction",
                           "raw_joint_outside_fraction", "effective_sample_size", "cap_threshold",
                           "fraction_positive_above_cap", "retained_factor_mass_fraction", "trim",
                           "max_cumulative_weight_unweighted", "max_cumulative_weight_weighted",
                           "top_1pct_contrast_variance_share", "max_unit_contrast_variance_share",
                           "contrast_n_var", "untrimmed_correction_shift",
                           "untrimmed_correction_shift_se", "weight", "validation_loss", "seconds", "count",
                           "threshold", "capped_ess", "level", "reached_weight_sum", "min_positive_observed_mass",
                           "weighted_brier_score", "weighted_log_loss", "weighted_retention_rate",
                           "min_positive_q_on_observed", "policy_zero_fraction", "mechanical_branch_fraction",
                           "upper_tail_gt_10_fraction", "lower_tail_lt_0_1_fraction", "weighted_mean_ratio",
                           "weighted_unsupported_policy_mass", "exposure_ess", "exposure_cluster_ess",
                           "exposure_ess_ratio", "exposure_cluster_ess_ratio", "retention_ess",
                           "retention_cluster_ess", "retention_ess_ratio", "retention_cluster_ess_ratio",
                           "observed_weighted_prevalence", "implied_shifted_prevalence", "mean_predicted_prob")] <- "numeric"
    utils::read.csv(path, colClasses = classes, na.strings = "", stringsAsFactors = FALSE,
                    check.names = FALSE, encoding = "UTF-8")
  })
}

# crash-safe staged execution of one margot-rs command using a caller-supplied input writer callback
.margotrs_execute_staged <- function(command, write_input_fn, out_dir, checkpoint_dir = NULL,
                                     law_store_dir = NULL, threads = NULL, report_detail = NULL,
                                     continue_on_outcome_error = FALSE, preflight_failed = NULL,
                                     retain_input_json = FALSE, overwrite = FALSE,
                                     allow_in_repo = FALSE, bin) {
  out_dir <- .margotrs_assert_external_dir(out_dir, allow_in_repo = allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- .margotrs_assert_external_dir(checkpoint_dir, allow_in_repo = allow_in_repo)
  if (!is.null(law_store_dir)) law_store_dir <- .margotrs_assert_external_dir(law_store_dir, allow_in_repo = allow_in_repo)
  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir, call. = FALSE)
  }

  lock <- file.path(out_dir, ".margot-client.lock")
  if (!dir.create(lock, showWarnings = FALSE)) {
    if (dir.exists(lock)) {
      if (!.margotrs_try_recover_stale_lock(lock, out_dir) || !dir.create(lock, showWarnings = FALSE)) {
        stop("output directory is locked: ", out_dir, call. = FALSE)
      }
    } else {
      stop("cannot create lock directory: ", lock, " (check permissions and available space)", call. = FALSE)
    }
  }
  owner_meta <- list(
    pid = Sys.getpid(),
    host = as.character(Sys.info()[["nodename"]]),
    started_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    stage = "preparing"
  )
  .margotrs_write_owner(lock, owner_meta)
  keep_backups <- FALSE
  on.exit({
    if (!keep_backups && unlink(lock, recursive = TRUE, expand = FALSE) != 0L) {
      warning("cannot remove run backups and lock: ", lock, call. = FALSE)
    }
  }, add = TRUE)

  tables_dir <- .margotrs_assert_external_dir(file.path(out_dir, "tables"), allow_in_repo = allow_in_repo)
  table_names <- if (command == "positivity") .margotrs_positivity_table_names else .margotrs_table_names
  tables <- .margotrs_table_paths(tables_dir, table_names)
  all_tables <- .margotrs_table_paths(tables_dir, union(.margotrs_table_names, .margotrs_positivity_table_names))
  input_path <- file.path(out_dir, "input.json")
  report_path <- file.path(out_dir, "report.json")
  primary <- c(input_path, report_path)
  paths <- c(primary, all_tables)
  if (any(.margotrs_link(paths) | dir.exists(paths))) {
    stop("output path is a symbolic link or directory", call. = FALSE)
  }
  if (!overwrite && any(file.exists(paths))) {
    stop("output exists: ", paths[which(file.exists(paths))[[1L]]], call. = FALSE)
  }

  staged_input <- file.path(lock, "staged-input.json")
  staged_report <- file.path(lock, "report.json")
  write_input_fn(staged_input)

  existing_tables <- if (overwrite) all_tables[file.exists(all_tables)] else character()
  outputs <- c(primary, existing_tables)
  backups <- file.path(lock, c("previous-input", "previous-report"))
  existing <- file.exists(primary)
  if (any(existing)) {
    for (idx in which(existing)) {
      if (!.margotrs_copy_backup_atomic(primary[[idx]], backups[[idx]])) {
        stop("cannot back up existing results: ", basename(primary[[idx]]), call. = FALSE)
      }
    }
  }
  retired <- if (length(existing_tables)) {
    tempfile(paste0(".", basename(existing_tables), "-"), tmpdir = tables_dir)
  } else {
    character()
  }
  backups <- c(backups, retired)
  existing <- c(existing, rep(TRUE, length(existing_tables)))
  changed <- logical(length(outputs))
  success <- FALSE
  on.exit({
    if (!success) {
      failed <- character()
      if (dir.exists(tables_dir)) {
        for (p in tables) {
          if (file.exists(p) && !p %in% existing_tables) {
            if (unlink(p, expand = FALSE) != 0L || file.exists(p)) {
              failed <- c(failed, p)
            }
          }
        }
      }
      for (i in which(changed)) {
        restored <- if (existing[[i]]) {
          suppressWarnings(file.rename(backups[[i]], outputs[[i]]))
        } else {
          unlink(outputs[[i]], expand = FALSE) == 0L
        }
        if (!restored) failed <- c(failed, outputs[[i]])
      }
      if (length(failed)) {
        keep_backups <- TRUE
        warning("rollback failed for ", paste(failed, collapse = ", "), "; retained backups: ",
                paste(backups[file.exists(backups)], collapse = ", "), "; lock: ", lock, call. = FALSE)
      }
    }
  }, add = TRUE, after = FALSE)

  owner_meta$stage <- "running"
  owner_meta$had_input <- existing[[1L]]
  owner_meta$had_report <- existing[[2L]]
  owner_meta$tables_dir <- tables_dir
  .margotrs_write_owner(lock, owner_meta)

  staged_preflight <- NULL
  if (command == "run-batch" && length(preflight_failed) > 0L) {
    staged_preflight <- file.path(lock, "preflight_failures.json")
    .margotrs_write_json(preflight_failed, staged_preflight)
  }
  args <- c(
    command, staged_input, "--out", staged_report,
    if (!is.null(checkpoint_dir)) c("--checkpoint-dir", checkpoint_dir),
    if (!is.null(law_store_dir)) c("--law-store-dir", law_store_dir),
    if (isTRUE(continue_on_outcome_error)) "--continue-on-outcome-error",
    if (!is.null(staged_preflight)) c("--preflight-failures-json", staged_preflight),
    if (!is.null(threads)) c("--threads", as.character(as.integer(threads))),
    if (!is.null(report_detail)) c("--report-detail", report_detail)
  )
  stdout <- file.path(lock, "stdout")
  exit_status <- if (command == "run-batch" && isTRUE(continue_on_outcome_error)) {
    .margotrs_call(bin, args, stdout, partial_batch_output = staged_report)
  } else {
    .margotrs_call(bin, args, stdout)
  }

  # ALWAYS read lean O(1) summary via inspect --format json (never loads unit_d into R!)
  summary_rep <- .margotrs_inspect_json(staged_report, bin = bin)

  retired_entries <- if (length(existing_tables)) {
    lapply(seq_along(existing_tables), function(k) {
      list(dest = unname(existing_tables[[k]]), retired = unname(retired[[k]]))
    })
  } else {
    list()
  }
  owner_meta$stage <- "publishing"
  owner_meta$retired_tables <- retired_entries
  .margotrs_write_owner(lock, owner_meta)

  if (length(existing_tables)) {
    moved <- suppressWarnings(file.rename(existing_tables, retired))
    changed[match(existing_tables, outputs)] <- moved
    if (!all(moved)) stop("cannot retire previous CSV tables", call. = FALSE)
  }
  if (isTRUE(retain_input_json)) {
    changed[[1L]] <- .margotrs_publish_file(staged_input, input_path, overwrite)
  } else if (existing[[1L]]) {
    # remove stale input.json on overwrite when retain_input_json = FALSE
    if (unlink(input_path, expand = FALSE) == 0L) changed[[1L]] <- TRUE
  }
  changed[[2L]] <- .margotrs_publish_file(staged_report, report_path, overwrite)
  .margotrs_call(bin, c("export", report_path, "--out-dir", tables_dir, if (overwrite) "--overwrite"), stdout)

  # read exported CSVs before committing so an unreadable export still rolls back cleanly
  tbls <- .margotrs_read_tables_dir(tables_dir, table_names = table_names)

  owner_meta$stage <- "committed"
  .margotrs_write_owner(lock, owner_meta)
  success <- TRUE
  if (length(retired) && unlink(retired, expand = FALSE) != 0L) {
    warning("cannot delete retired CSV files: ", paste(retired[file.exists(retired)], collapse = ", "), call. = FALSE)
  }

  list(
    summary = summary_rep,
    tables = tbls,
    exit_status = exit_status,
    paths = list(
      dir = out_dir,
      report = report_path,
      input = if (isTRUE(retain_input_json)) input_path else NULL,
      tables_dir = tables_dir,
      tables = tables
    )
  )
}

.margotrs_run_state <- new.env(parent = emptyenv())
.margotrs_run_state$seq <- 0L

.margotrs_new_run_id <- function() {
  .margotrs_run_state$seq <- .margotrs_run_state$seq + 1L
  sprintf("%s-%d-%d", format(Sys.time(), "%Y%m%dT%H%M%OS6Z", tz = "UTC"), Sys.getpid(), .margotrs_run_state$seq)
}

.margotrs_try_recover_stale_root_lock <- function(lock, out_dir) {
  this_host <- as.character(Sys.info()[["nodename"]])
  recover_lock <- paste0(lock, ".recovering")
  if (!.margotrs_acquire_recovery_guard(recover_lock, this_host)) return(FALSE)
  on.exit(unlink(recover_lock, expand = FALSE), add = TRUE)
  if (!dir.exists(lock)) return(FALSE)
  owner_path <- file.path(lock, "owner.json")
  if (!file.exists(owner_path)) return(FALSE)
  owner <- tryCatch(jsonlite::read_json(owner_path, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(owner) || is.null(owner$pid) || is.null(owner$host)) return(FALSE)
  if (!identical(as.character(owner$host), this_host)) return(FALSE)
  if (.margotrs_pid_alive(as.numeric(owner$pid))) return(FALSE)
  if (.margotrs_worker_alive_for_dir(lock, out_dir)) return(FALSE)
  if (unlink(lock, recursive = TRUE, expand = FALSE) != 0L) return(FALSE)
  message("recovered stale margot-rs run lock from dead PID ", owner$pid, " in ", out_dir)
  TRUE
}

.margotrs_acquire_root_lock <- function(out_dir) {
  lock <- file.path(out_dir, ".margot-run.lock")
  if (!dir.create(lock, showWarnings = FALSE)) {
    if (dir.exists(lock)) {
      if (!.margotrs_try_recover_stale_root_lock(lock, out_dir) || !dir.create(lock, showWarnings = FALSE)) {
        stop("output directory is locked by another margotrs workflow: ", out_dir, call. = FALSE)
      }
    } else {
      stop("cannot create run lock directory: ", lock, call. = FALSE)
    }
  }
  .margotrs_write_owner(lock, list(
    pid = Sys.getpid(),
    host = as.character(Sys.info()[["nodename"]]),
    started_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    stage = "running"
  ))
  lock
}

.margotrs_write_manifest <- function(manifest, out_dir, overwrite) {
  dest <- file.path(out_dir, "manifest.json")
  if (.margotrs_link(dest) || dir.exists(dest)) {
    stop("manifest.json path is a symbolic link or directory: ", dest, call. = FALSE)
  }
  tmp <- tempfile(".manifest-", tmpdir = out_dir)
  on.exit(if (file.exists(tmp)) unlink(tmp, expand = FALSE), add = TRUE)
  .margotrs_write_json(manifest, tmp)
  .margotrs_publish_file(tmp, dest, overwrite = overwrite)
  invisible(dest)
}
