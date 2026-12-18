# flat S3 result accessors: read, effects, contrast, diagnostics, lazy EIF and stage predictions

#' Reload a saved margotrs run from disk
#'
#' Reopens a saved [margotrs_lmtp_paired()], [margotrs_lmtp_policy_mean()], or
#' [margotrs_lmtp_positivity()] output directory (via `manifest.json`), or a
#' standalone `margot-rs` output directory containing `report.json`, into a
#' lean disk-backed result object without loading influence functions into R
#' memory.
#'
#' @param path Path to a saved output directory (or `manifest.json` /
#'   `report.json` file).
#' @param bin Optional path to the `margot-rs` executable.
#' @return A `"margotrs_fit"`, `"margotrs_lmtp_survival_fit"`, or
#'   `"margotrs_positivity"` object.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   print(fit)
#' }
#' }
#' @export
margotrs_read <- function(path, bin = NULL) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop("path must be a single nonempty directory or file path", call. = FALSE)
  }
  path <- normalizePath(path.expand(path), mustWork = TRUE)
  direct_report <- FALSE
  if (file_test("-f", path)) {
    fname <- basename(path)
    if (fname == "manifest.json") {
      dir_path <- dirname(path)
    } else if (fname == "report.json") {
      dir_path <- dirname(path)
      direct_report <- TRUE
    } else {
      stop("expected an output directory, manifest.json, or report.json: ", path, call. = FALSE)
    }
  } else if (dir.exists(path)) {
    dir_path <- path
  } else {
    stop("path does not exist: ", path, call. = FALSE)
  }

  bin_path <- .margotrs_locate_bin(bin = bin)
  manifest_path <- file.path(dir_path, "manifest.json")

  read_one_dir <- function(pdir, table_names) {
    rpath <- file.path(pdir, "report.json")
    if (!file_test("-f", rpath)) stop("missing report.json in ", pdir, call. = FALSE)
    summary_rep <- .margotrs_inspect_json(rpath, bin = bin_path)
    tdir <- file.path(pdir, "tables")
    tpaths <- .margotrs_table_paths(tdir, table_names)
    if (!all(file_test("-f", tpaths))) {
      # allow standalone directories where export was not run yet by exporting to a temp folder
      tmp_tdir <- tempfile("margotrs-tables-")
      dir.create(tmp_tdir, recursive = TRUE)
      on.exit(unlink(tmp_tdir, recursive = TRUE), add = TRUE)
      stdout <- tempfile()
      on.exit(unlink(stdout), add = TRUE)
      .margotrs_call(bin_path, c("export", rpath, "--out-dir", tmp_tdir, "--overwrite"), stdout)
      tbls <- .margotrs_read_tables_dir(tmp_tdir, table_names = table_names)
      tpaths <- character(0)
      tdir <- NULL
    } else {
      tbls <- .margotrs_read_tables_dir(tdir, table_names = table_names)
    }
    ipath <- file.path(pdir, "input.json")
    list(
      summary = summary_rep,
      tables = tbls,
      paths = list(
        dir = pdir,
        report = rpath,
        input = if (file_test("-f", ipath)) ipath else NULL,
        tables_dir = tdir,
        tables = tpaths
      )
    )
  }

  if (file_test("-f", manifest_path)) {
    man <- .margotrs_read_json(manifest_path)
    kind <- as.character(.margotrs_or(man$kind, ""))
    if (identical(kind, "lmtp_survival") && !direct_report) {
      rpath <- file.path(dir_path, as.character(.margotrs_or(man$report, "report.json")))
      if (!file_test("-f", rpath)) stop("missing report.json in ", dir_path, call. = FALSE)
      # Use Rust inspect summary so large EIF maps are never materialized in R memory.
      rep_obj <- .margotrs_inspect_json(rpath, bin = bin_path)
      meta <- man$metadata
      if (is.null(meta$run_id) && !is.null(man$run_id)) meta$run_id <- man$run_id
      # Verify manifest.json agrees with report.json (catches any out-of-band CLI overwrite).
      if (!is.null(meta$report_md5) && nzchar(as.character(meta$report_md5)) &&
          !identical(unname(tools::md5sum(rpath)), as.character(meta$report_md5))) {
        stop("manifest.json and report.json disagree (report_md5 mismatch); reload report.json directly", call. = FALSE)
      }
      if (!is.null(meta$cohort_digest) && nzchar(as.character(meta$cohort_digest)) &&
          !identical(as.character(.margotrs_or(rep_obj$cohort_digest, "")), as.character(meta$cohort_digest))) {
        stop("manifest.json and report.json disagree (cohort_digest mismatch); reload report.json directly", call. = FALSE)
      }
      if (!is.null(meta$fold_digest) && nzchar(as.character(meta$fold_digest)) &&
          !identical(as.character(.margotrs_or(rep_obj$fold_digest, "")), as.character(meta$fold_digest))) {
        stop("manifest.json and report.json disagree (fold_digest mismatch); reload report.json directly", call. = FALSE)
      }
      if (identical(rep_obj$estimation_mode, "survival_paired") &&
          !is.null(rep_obj$reference_is_natural) &&
          !is.null(meta$reference_is_natural) &&
          !identical(isTRUE(rep_obj$reference_is_natural), isTRUE(meta$reference_is_natural))) {
        stop("manifest.json and report.json disagree (reference policy mismatch); reload report.json directly", call. = FALSE)
      }
      if (!is.null(meta$policy_descriptions) && !is.null(rep_obj$policy_descriptions) &&
          !identical(meta$policy_descriptions, rep_obj$policy_descriptions)) {
        stop("manifest.json and report.json disagree (policy mismatch); reload report.json directly", call. = FALSE)
      }
      ipath <- file.path(dir_path, "input.json")
      has_declared_input <- !is.null(meta$input_md5) && nzchar(as.character(meta$input_md5))
      if (has_declared_input &&
          (!file_test("-f", ipath) || !identical(unname(tools::md5sum(ipath)), as.character(meta$input_md5)))) {
        stop("manifest.json and input.json disagree (input_md5 mismatch or missing input.json); reload report.json directly", call. = FALSE)
      }
      paths <- list(
        out_dir = dir_path,
        manifest = manifest_path,
        report = rpath,
        input = if (has_declared_input && file_test("-f", ipath)) ipath else NULL
      )
      return(.margotrs_assemble_survival_fit(
        rep_obj,
        policy_name = as.character(.margotrs_or(meta$policy, "policy")),
        reference_name = if (is.null(meta$reference)) NA_character_ else as.character(meta$reference),
        paths = paths,
        metadata = meta
      ))
    }
    if (!identical(kind, "lmtp_survival")) {
      if (identical(kind, "lmtp_positivity")) {
      run <- read_one_dir(dir_path, .margotrs_positivity_table_names)
      meta <- man$metadata
      meta$trim_scope <- .margotrs_normalise_trim_scope(if (is.null(meta$trim)) 1 else meta$trim, meta$trim_scope)
      paths <- c(run$paths, list(out_dir = dir_path, manifest = manifest_path,
                                 law_store_dir = man$law_store_dir, checkpoint_dir = man$checkpoint_dir))
      return(.margotrs_assemble_positivity(run, metadata = meta, paths = paths))
    }
    if (kind %in% c("lmtp_paired", "lmtp_policy_mean")) {
      subdirs <- man$policy_subdirs
      pnames <- names(subdirs)
      policy_runs <- setNames(lapply(pnames, function(nm) {
        read_one_dir(file.path(dir_path, as.character(subdirs[[nm]])), .margotrs_table_names)
      }), pnames)
      meta <- man$metadata
      meta$outcomes <- as.character(unlist(meta$outcomes))
      meta$policies <- as.character(unlist(meta$policies))
      meta$exposure_domain <- as.integer(unlist(meta$exposure_domain))
      meta$trim_scope <- .margotrs_normalise_trim_scope(meta$trim, meta$trim_scope)
      paths <- list(
        out_dir = dir_path,
        manifest = manifest_path,
        law_store_dir = man$law_store_dir,
        checkpoint_dir = man$checkpoint_dir,
        policies = lapply(policy_runs, `[[`, "paths")
      )
      return(.margotrs_assemble_fit(
        policy_runs = policy_runs,
        kind = kind,
        estimation_mode = as.character(man$estimation_mode),
        metadata = meta,
        paths = paths
      ))
    }
      stop("unsupported manifest kind: ", kind, call. = FALSE)
    }
  }

  # fallback: standalone Rust report.json directory without manifest.json
  rpath <- file.path(dir_path, "report.json")
  if (!file_test("-f", rpath)) {
    stop("directory contains neither manifest.json nor report.json: ", dir_path, call. = FALSE)
  }
  summary_rep <- .margotrs_inspect_json(rpath, bin = bin_path)
  if (identical(summary_rep$report_type, "survival")) {
    ipath <- file.path(dir_path, "input.json")
    paired <- identical(summary_rep$estimation_mode, "survival_paired")
    ref_label <- if (!paired) {
      NA_character_
    } else if (isTRUE(summary_rep$reference_is_natural)) {
      "natural"
    } else {
      "reference"
    }
    meta <- list(
      policy = "policy",
      reference = ref_label,
      tau = as.integer(.margotrs_or(summary_rep$occasions, NA_integer_)),
      exposure_waves = as.integer(.margotrs_or(summary_rep$exposure_waves, NA_integer_)),
      has_competing = isTRUE(summary_rep$has_competing),
      trim = as.numeric(.margotrs_or(summary_rep$trim, NA_real_)),
      trim_scope = as.character(.margotrs_or(summary_rep$trim_scope, NA_character_)),
      outer_folds = as.integer(.margotrs_or(summary_rep$outer_folds, NA_integer_)),
      inner_folds = as.integer(.margotrs_or(summary_rep$inner_folds, NA_integer_)),
      folds = as.integer(.margotrs_or(summary_rep$outer_folds, NA_integer_)),
      seed = as.numeric(.margotrs_or(summary_rep$root_seed, NA_real_)),
      engine_version = as.character(.margotrs_or(summary_rep$engine_version, NA_character_)),
      package_version = .margotrs_pkg_version()
    )
    paths <- list(
      out_dir = dir_path,
      manifest = NULL,
      report = rpath,
      input = if (file_test("-f", ipath)) ipath else NULL
    )
    return(.margotrs_assemble_survival_fit(
      summary_rep,
      policy_name = meta$policy,
      reference_name = meta$reference,
      paths = paths,
      metadata = meta
    ))
  }
  if (identical(summary_rep$report_type, "positivity")) {
    run <- read_one_dir(dir_path, .margotrs_positivity_table_names)
    meta <- list(
      engine_version = NA_character_,
      package_version = .margotrs_pkg_version(),
      waves = as.integer(length(summary_rep$exposure_laws)),
      n_participants = as.integer(.margotrs_or(summary_rep$baseline$n_participants, NA_integer_)),
      independent_units = as.integer(.margotrs_or(summary_rep$baseline$independent_units, NA_integer_)),
      sampling_unit = as.character(.margotrs_or(summary_rep$baseline$sampling_unit, NA_character_)),
      policies = names(summary_rep$policies),
      exposure_domain = as.integer(unlist(summary_rep$domain))
    )
    return(.margotrs_assemble_positivity(run, metadata = meta, paths = c(run$paths, list(out_dir = dir_path))))
  }
  single_arm <- identical(summary_rep$estimation_mode, "single_arm")
  run <- read_one_dir(dir_path, .margotrs_table_names)
  p_label <- if (single_arm) "policy" else "shift"
  outcomes_map <- if (!is.null(summary_rep$outcomes) && is.list(summary_rep$outcomes)) summary_rep$outcomes else list(outcome = summary_rep)
  first_o <- outcomes_map[[1L]]
  meta <- list(
    engine_version = NA_character_,
    package_version = .margotrs_pkg_version(),
    estimation_mode = if (single_arm) "single_arm" else "paired",
    waves = as.integer(.margotrs_or(summary_rep$waves, .margotrs_or(first_o$occasions, 2L))),
    n_participants = as.integer(.margotrs_or(first_o$n_participants, NA_integer_)),
    independent_units = as.integer(.margotrs_or(first_o$independent_units, NA_integer_)),
    sampling_unit = as.character(.margotrs_or(first_o$sampling_unit, NA_character_)),
    outcomes = names(outcomes_map),
    outcome_kinds = NULL,
    policies = p_label,
    reference = if (single_arm) NA_character_ else "natural",
    exposure_domain = as.integer(unlist(first_o$domain)),
    censoring_only = FALSE,
    trim = as.numeric(.margotrs_or(summary_rep$trim, .margotrs_or(first_o$trim, NA_real_))),
    trim_scope = .margotrs_normalise_trim_scope(
      as.numeric(.margotrs_or(summary_rep$trim, .margotrs_or(first_o$trim, NA_real_))),
      .margotrs_or(summary_rep$trim_scope, first_o$trim_scope)
    ),
    seed = NA_real_,
    report_detail = NA_character_,
    record_timings = NA,
    retain_input_json = !is.null(run$paths$input)
  )
  .margotrs_assemble_fit(
    policy_runs = setNames(list(run), p_label),
    kind = if (single_arm) "lmtp_policy_mean" else "lmtp_paired",
    estimation_mode = meta$estimation_mode,
    metadata = meta,
    paths = list(out_dir = dir_path, manifest = NULL, policies = setNames(list(run$paths), p_label))
  )
}

#' Extract tidy effect estimates
#'
#' Returns a tidy `data.frame` of policy means, additive differences, and
#' multiplicative ratios from a fitted `"margotrs_fit"` object (or saved output
#' directory). Refuses partial or degraded fits unless `allow_partial = TRUE` /
#' `allow_degraded = TRUE`.
#'
#' @param x A `"margotrs_fit"` object or path to a saved output directory.
#' @param estimand Optional character vector filter (`"policy_mean"`,
#'   `"difference"`, `"risk_ratio"`, `"mean_ratio"`, or survival estimand names).
#' @param policy Optional character vector filter on policy names.
#' @param outcome Optional character vector filter on outcome names.
#' @param horizon Optional integer vector filter on survival horizons.
#' @param allow_partial Logical scalar (default `FALSE`).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable (used when `x` is a
#'   directory path).
#' @param ... Additional arguments passed to methods.
#' @return A tidy `data.frame` of estimates, standard errors (`std_error`,
#'   `se_scale`), confidence intervals (`conf_level`, `ci_low`, `ci_high`),
#'   and `interval_status` (23 columns for ordinary LMTP fits; horizon-indexed
#'   survival estimates for `"margotrs_lmtp_survival_fit"` objects).
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   margotrs_effects(fit, estimand = "difference")
#' }
#' }
#' @export
margotrs_effects <- function(x, ...) UseMethod("margotrs_effects")

#' @rdname margotrs_effects
#' @export
margotrs_effects.character <- function(x, ..., bin = NULL) {
  margotrs_effects(margotrs_read(x, bin = bin), ...)
}

#' @rdname margotrs_effects
#' @export
margotrs_effects.margotrs_fit <- function(x, estimand = NULL, policy = NULL, outcome = NULL,
                                          allow_partial = FALSE, allow_degraded = FALSE, ...) {
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  if (identical(x$status$overall, "partial") && !allow_partial) {
    stop("refusing partial fit without allow_partial = TRUE", call. = FALSE)
  }
  out <- x$estimates
  if (!is.null(estimand)) {
    if (!is.character(estimand) || !length(estimand)) stop("estimand must be a character vector", call. = FALSE)
    out <- out[out$estimand %in% estimand, , drop = FALSE]
  }
  if (!is.null(policy)) {
    if (!is.character(policy) || !length(policy)) stop("policy must be a character vector", call. = FALSE)
    out <- out[out$policy %in% policy, , drop = FALSE]
  }
  if (!is.null(outcome)) {
    if (!is.character(outcome) || !length(outcome)) stop("outcome must be a character vector", call. = FALSE)
    out <- out[out$outcome %in% outcome, , drop = FALSE]
  }
  if (!allow_degraded && nrow(out)) {
    bad_exp <- out$degraded_exposure_laws > 0L
    bad_nuis <- out$degraded_nuisance_laws > 0L
    if (any(bad_exp) || any(bad_nuis)) {
      stop("refusing estimates from fit with degraded laws (set allow_degraded = TRUE to override)", call. = FALSE)
    }
  }
  rownames(out) <- NULL
  out
}

#' Extract diagnostics tables
#'
#' Returns structured diagnostic tables (`summary`, `support`, `learners`,
#' `degraded_exposure`, `degraded_nuisance`, `failed_outcomes`, `timings`) for
#' a `"margotrs_fit"` or `"margotrs_positivity"` object (or saved output
#' directory).
#'
#' @param x A `"margotrs_fit"`, `"margotrs_positivity"`, or saved directory path.
#' @param bin Optional path to the `margot-rs` executable (used when `x` is a
#'   directory path).
#' @param ... Additional arguments passed to methods.
#' @return A named list of diagnostic `data.frame`s.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   names(margotrs_diagnostics(fit))
#' }
#' }
#' @export
margotrs_diagnostics <- function(x, ...) UseMethod("margotrs_diagnostics")

#' @rdname margotrs_diagnostics
#' @export
margotrs_diagnostics.character <- function(x, ..., bin = NULL) {
  margotrs_diagnostics(margotrs_read(x, bin = bin), ...)
}

#' @rdname margotrs_diagnostics
#' @export
margotrs_diagnostics.margotrs_fit <- function(x, ...) {
  list(
    summary = x$diagnostics$summary,
    support = x$diagnostics$support,
    learners = x$diagnostics$learners,
    degraded_exposure = x$status$degraded_exposure_laws,
    degraded_nuisance = x$status$degraded_nuisance_laws,
    failed_outcomes = x$status$failed_outcomes,
    timings = x$diagnostics$timings
  )
}

#' @rdname margotrs_diagnostics
#' @export
margotrs_diagnostics.margotrs_positivity <- function(x, ...) {
  list(
    summary = x$diagnostics$summary,
    policies = x$diagnostics$policies,
    support = x$diagnostics$support,
    exposure_levels = x$diagnostics$exposure_levels,
    learners = x$diagnostics$learners,
    degraded_exposure = x$status$degraded_exposure_laws,
    degraded_nuisance = x$status$degraded_nuisance_laws,
    timings = x$diagnostics$timings
  )
}

# recover the original design weights without storing them in the report
.margotrs_baseline_mass <- function(spec, digest, ids, sampling_unit, representation) {
  if (!inherits(spec, "margotrs_lmtp_spec") || !identical(spec$sampling_unit, sampling_unit)) {
    stop("supply the original cohort specification with matching sampling units", call. = FALSE)
  }
  pid <- .margotrs_format_ids(spec$data[[spec$id]], spec$id)
  cl <- if (!is.null(spec$cluster)) .margotrs_format_ids(spec$data[[spec$cluster]], spec$cluster)
  w <- if (is.null(spec$weight)) rep(1, length(pid)) else spec$data[[spec$weight]]
  if (!is.numeric(w) || length(w) != length(pid) || any(!is.finite(w)) || any(w <= 0) ||
      anyDuplicated(pid) || !identical(!is.null(cl), sampling_unit == "cluster") ||
      !identical(digest, .margotrs_cohort_design_digest(pid, w, cl))) {
    stop("the cohort identifiers, weights or clusters do not match the fitted design", call. = FALSE)
  }
  # preserve ordinary-scale rounding and avoid overflow before cluster aggregation
  if (!is.finite(sum(w))) w <- w / max(w)
  if (!is.null(cl)) {
    if (!identical(representation, "unit_d")) {
      stop("cluster baseline mass requires an independent-unit report", call. = FALSE)
    }
    totals <- rowsum(as.numeric(w), cl, reorder = FALSE)
    pid <- rownames(totals)
    w <- totals[, 1L]
  }
  if (anyDuplicated(ids) || !setequal(ids, pid) || !is.finite(sum(w))) {
    stop("cannot align baseline mass to independent units", call. = FALSE)
  }
  as.numeric(w[match(ids, pid)]) / sum(w)
}

#' Lazily load one outcome's atomic influence function from disk
#'
#' Streams only the requested outcome from `report.json` via
#' `margot-rs inspect --format json --include-eif --outcome=<y>` and unpacks
#' `unit_d` (or `participant_d`) immediately into a compact atomic `numeric`
#' vector plus character `id` vector. Refuses degraded fits unless
#' `allow_degraded = TRUE`.
#'
#' @param x A `"margotrs_fit"` object or path to a saved output directory.
#' @param outcome Single character outcome name.
#' @param policy Optional policy name (defaults to sole policy when unambiguous).
#' @param arm Optional arm selector: `"shift"` / `"natural"` for paired fits
#'   (or `"shifted"` / `"natural"` for paired survival fits), `"policy"` for
#'   single-arm fits.
#' @param horizon Optional single integer horizon for survival fits (defaults
#'   to the maximum fitted horizon).
#' @param cluster Optional named character vector mapping `participant_id` to
#'   `cluster_id` (only required for legacy `participant_d`-only cluster reports).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Additional arguments passed to methods (unexpected arguments raise
#'   an error on survival fits).
#' @param spec Optional original cohort specification for ordinary LMTP fits.
#'   The fitted design digest must match. Clustered fits require unit-level influence values.
#' @param allow_partial Logical scalar (default `FALSE`); set `TRUE` to allow
#'   extracting an EIF from a partial batch fit.
#' @return A `"margotrs_eif"` list containing atomic `eif`, `id`, `weights`,
#'   `point`, `std_error`, compatibility digests, and scalar `fit_signature`
#'   (plus `horizon` for survival fits, where `eif` is the unprojected
#'   cumulative-incidence influence function). With `spec`, `baseline_mass`
#'   gives each independent unit's share of the baseline weight in `id` order.
#'   The inference `weights` remain unchanged.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   eif <- margotrs_eif(fit, outcome = "y", arm = "shift")
#'   str(eif[c("outcome", "point", "std_error")])
#' }
#' }
#' @export
margotrs_eif <- function(x, ...) UseMethod("margotrs_eif")

#' @rdname margotrs_eif
#' @export
margotrs_eif.character <- function(x, ..., bin = NULL) {
  margotrs_eif(margotrs_read(x, bin = bin), ..., bin = bin)
}

.margotrs_eif_unavailable_error <- function(...) {
  stop(structure(
    list(message = paste0(...), call = NULL),
    class = c("margotrs_eif_unavailable", "error", "condition")
  ))
}

.margotrs_pick_ref_policy <- function(x, outcome) {
  pnames <- names(x$paths$policies)
  for (p in pnames) {
    if (outcome %in% x$diagnostics$per_policy[[p]]$outcomes) return(p)
  }
  pnames[[1L]]
}

.margotrs_verify_report_fingerprint <- function(x, policy) {
  pmeta <- x$diagnostics$per_policy[[policy]]
  rpath <- x$paths$policies[[policy]]$report
  if (!file_test("-f", rpath)) stop("saved report.json not found: ", rpath, call. = FALSE)
  # O(1) run-generation check via manifest.json catches any overwrite even when file size & estimates match
  expected_run_id <- x$metadata$run_id
  mpath <- x$paths$manifest
  if (!is.null(expected_run_id) && nzchar(as.character(expected_run_id)) && !is.null(mpath)) {
    if (!file_test("-f", mpath)) {
      stop("manifest.json on disk is missing; saved run was overwritten or interrupted", call. = FALSE)
    }
    cur_man <- tryCatch(.margotrs_read_json(mpath), error = function(e) NULL)
    if (is.null(cur_man) || !identical(as.character(.margotrs_or(cur_man$run_id, "")), as.character(expected_run_id))) {
      stop("saved run on disk no longer matches this margotrs_fit (manifest run_id changed)", call. = FALSE)
    }
  }
  if (!is.null(pmeta$report_size) && is.finite(pmeta$report_size)) {
    cur_sz <- as.numeric(file.info(rpath)$size)
    if (!is.finite(cur_sz) || !identical(cur_sz, pmeta$report_size)) {
      stop("report.json on disk no longer matches this margotrs_fit (file size changed)", call. = FALSE)
    }
  }
  est_csv <- if (length(x$paths$policies[[policy]]$tables) &&
                 "estimates" %in% names(x$paths$policies[[policy]]$tables)) {
    unname(x$paths$policies[[policy]]$tables[["estimates"]])
  } else {
    NULL
  }
  if (!is.null(pmeta$estimates_md5) && !is.na(pmeta$estimates_md5) &&
      !is.null(est_csv) && file.exists(est_csv)) {
    cur_md5 <- unname(tools::md5sum(est_csv))
    if (!identical(cur_md5, pmeta$estimates_md5)) {
      stop("exported estimates.csv on disk no longer matches this margotrs_fit (likely overwritten)", call. = FALSE)
    }
  }
  invisible(rpath)
}

#' @rdname margotrs_eif
#' @export
margotrs_eif.margotrs_fit <- function(x, outcome, policy = NULL, arm = NULL,
                                      cluster = NULL, allow_degraded = FALSE,
                                      bin = NULL, ..., spec = NULL,
                                      allow_partial = FALSE) {
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_partial, "allow_partial")
  if (identical(x$status$overall, "partial") && !allow_partial) {
    stop("refusing EIF extraction from partial fit without allow_partial = TRUE", call. = FALSE)
  }
  if (missing(outcome) || !is.character(outcome) || length(outcome) != 1L || is.na(outcome) || !nzchar(outcome)) {
    stop("supply a single outcome name", call. = FALSE)
  }
  single_arm <- identical(x$metadata$estimation_mode, "single_arm")
  ref_label <- x$metadata$reference

  # allow selecting the paired reference arm via policy = "natural" (or custom reference name)
  if (!single_arm && !is.null(policy) && (is.null(arm) || identical(arm, "natural")) &&
      identical(policy, ref_label) && !policy %in% names(x$paths$policies)) {
    arm <- "natural"
    policy <- .margotrs_pick_ref_policy(x, outcome)
  }
  if (is.null(policy)) {
    if (length(x$paths$policies) == 1L) {
      policy <- names(x$paths$policies)[[1L]]
    } else if (identical(arm, "natural") && !single_arm) {
      policy <- .margotrs_pick_ref_policy(x, outcome)
    } else {
      stop("supply policy from: ", paste(names(x$paths$policies), collapse = ", "), call. = FALSE)
    }
  }
  if (!is.character(policy) || length(policy) != 1L || !policy %in% names(x$paths$policies)) {
    stop("unknown policy '", policy, "'; available: ", paste(names(x$paths$policies), collapse = ", "), call. = FALSE)
  }
  if (is.null(arm)) {
    arm <- if (single_arm) "policy" else "shift"
  }
  arm <- match.arg(arm, c("shift", "natural", "policy"))
  if (single_arm && arm != "policy") stop("single-arm fits only have arm = 'policy'", call. = FALSE)
  if (!single_arm && arm == "policy") stop("paired fits use arm = 'shift' or 'natural'", call. = FALSE)

  pmeta <- x$diagnostics$per_policy[[policy]]
  if (!outcome %in% pmeta$outcomes) {
    stop("outcome '", outcome, "' not found in policy '", policy, "' (available: ",
         paste(pmeta$outcomes, collapse = ", "), ")", call. = FALSE)
  }
  rpath <- .margotrs_verify_report_fingerprint(x, policy)

  bin_path <- .margotrs_locate_bin(bin = bin)
  proj <- .margotrs_inspect_projection(
    rpath, bin = bin_path, include_eif = TRUE,
    outcome = if (isTRUE(pmeta$is_batch)) outcome else NULL
  )
  if (!is.null(pmeta$shared_laws_digest) && !identical(proj$shared_laws_digest, pmeta$shared_laws_digest)) {
    stop("report.json on disk no longer matches this margotrs_fit (shared_laws_digest changed)", call. = FALSE)
  }
  fit <- if (isTRUE(pmeta$is_batch)) proj$outcomes[[outcome]] else proj
  if (is.null(fit)) stop("outcome '", outcome, "' missing from report projection", call. = FALSE)

  if (length(fit$degraded_exposure_laws) > 0L && !allow_degraded) {
    tasks <- vapply(fit$degraded_exposure_laws, function(d) as.character(d$task), character(1L))
    stop("refusing EIF extraction from fit with degraded exposure law(s): ",
         paste(unique(tasks), collapse = ", "),
         " (set allow_degraded = TRUE to override)", call. = FALSE)
  }
  if (length(fit$degraded_nuisance_laws) > 0L && !allow_degraded) {
    tasks <- vapply(fit$degraded_nuisance_laws, function(d) as.character(d$task), character(1L))
    stop("refusing EIF extraction from fit with degraded nuisance law(s): ",
         paste(unique(tasks), collapse = ", "),
         " (set allow_degraded = TRUE to override)", call. = FALSE)
  }

  arm_est <- fit[[arm]]
  # verify loaded arm point agrees with the cached estimate on this margotrs_fit
  if (!is.null(arm_est) && !is.null(arm_est$point) && is.finite(as.numeric(arm_est$point))) {
    expected_pol <- if (identical(arm, "natural")) as.character(ref_label) else policy
    cached_row <- x$estimates[x$estimates$estimand == "policy_mean" &
                              x$estimates$outcome == outcome &
                              x$estimates$policy == expected_pol, , drop = FALSE]
    if (nrow(cached_row) == 1L && is.finite(cached_row$estimate[[1L]])) {
      exp_pt <- cached_row$estimate[[1L]]
      got_pt <- as.numeric(arm_est$point)
      if (abs(got_pt - exp_pt) > 1e-10 * max(1, abs(exp_pt))) {
        stop("report.json on disk no longer matches this margotrs_fit (outcome estimate changed)", call. = FALSE)
      }
    }
  }

  if (length(fit$interval_unavailable_reasons) > 0L) {
    .margotrs_eif_unavailable_error(
      "cannot extract EIF when causal intervals are unavailable: ",
      paste(unlist(fit$interval_unavailable_reasons), collapse = ", ")
    )
  }
  if (is.null(arm_est) || is.null(arm_est$standard_error) || !is.finite(arm_est$standard_error)) {
    .margotrs_eif_unavailable_error("arm '", arm, "' has no valid standard_error; re-run with inference = 'interval_required'")
  }

  if (length(arm_est$unit_d) > 0L) {
    id_vec <- as.character(names(arm_est$unit_d))
    eif_vec <- as.numeric(unlist(arm_est$unit_d, use.names = FALSE))
    rep_kind <- "unit_d"
  } else if (length(arm_est$participant_d) > 0L) {
    pids <- as.character(names(arm_est$participant_d))
    eif_vec <- as.numeric(unlist(arm_est$participant_d, use.names = FALSE))
    if (identical(fit$sampling_unit, "cluster")) {
      if (is.null(cluster) || is.null(names(cluster)) || !all(pids %in% names(cluster))) {
        stop("cluster report with participant_d requires named cluster vector mapping participant_id -> cluster_id", call. = FALSE)
      }
      id_vec <- as.character(unname(cluster[pids]))
    } else {
      id_vec <- pids
    }
    rep_kind <- "participant_d"
  } else {
    .margotrs_eif_unavailable_error("report contains neither unit_d nor participant_d; re-run with report_detail = 'eif' or 'full'")
  }

  eif_trim_scope <- .margotrs_normalise_trim_scope(fit$config$trim, fit$config$trim_scope)
  norm_rpath <- normalizePath(rpath, mustWork = TRUE)
  sig <- .margotrs_scalar_signature(list(
    report = norm_rpath,
    outcome = outcome,
    estimation_mode = .margotrs_or(fit$estimation_mode, "paired"),
    cohort_digest = fit$cohort_digest,
    fold_digest = fit$fold_digest,
    exposure_law_digests = fit$exposure_law_digests,
    sampling_unit = fit$sampling_unit,
    trim = fit$config$trim,
    trim_scope = eif_trim_scope,
    config = fit$config,
    policy_images = if (single_arm) fit$policy_image else fit$policy_images,
    contrast = if (!is.null(fit$contrast)) list(point = fit$contrast$point, se = fit$contrast$standard_error) else NULL
  ))

  trim_bind <- isTRUE(fit$trim_binding_warning) ||
    (is.numeric(fit$max_fraction_positive_above_cap) && is.finite(fit$max_fraction_positive_above_cap) &&
       fit$max_fraction_positive_above_cap > 0.01)
  int_st <- as.character(.margotrs_or(fit$interval_status, if (trim_bind) "approximate_binding_trim" else "nominal"))

  result <- structure(
    list(
      outcome = outcome,
      policy = if (identical(arm, "natural")) as.character(ref_label) else policy,
      source_policy = policy,
      report = norm_rpath,
      arm = arm,
      outcome_kind = as.character(.margotrs_or(fit$config$outcome_kind, "continuous")),
      point = as.numeric(arm_est$point),
      std_error = as.numeric(arm_est$standard_error),
      eif = eif_vec,
      id = id_vec,
      weights = rep(1.0, length(eif_vec)),
      representation = rep_kind,
      sampling_unit = as.character(fit$sampling_unit),
      independent_units = as.integer(fit$independent_units),
      trim = as.numeric(fit$config$trim),
      trim_scope = eif_trim_scope,
      regularisation_status = as.character(.margotrs_or(fit$regularisation_status, NA_character_)),
      interval_status = int_st,
      trim_binding_warning = trim_bind,
      cohort_digest = as.character(fit$cohort_digest),
      fold_digest = as.character(fit$fold_digest),
      fit_signature = sig,
      degraded_exposure_laws = as.integer(length(fit$degraded_exposure_laws)),
      degraded_nuisance_laws = as.integer(length(fit$degraded_nuisance_laws)),
      partial_batch = identical(x$status$overall, "partial"),
      contrast_point = if (!is.null(fit$contrast)) as.numeric(fit$contrast$point) else NULL,
      contrast_se = if (!is.null(fit$contrast)) as.numeric(fit$contrast$standard_error) else NULL,
      risk_ratio_unavailable_reasons = if (!is.null(fit$risk_ratio)) as.character(unlist(fit$risk_ratio$interval_unavailable_reasons)) else character(0)
    ),
    class = "margotrs_eif"
  )
  if (!is.null(spec)) {
    result$baseline_mass <- .margotrs_baseline_mass(
      spec, x$metadata$cohort_design_digest, id_vec, result$sampling_unit, rep_kind
    )
  }
  result
}

#' @export
print.margotrs_eif <- function(x, ...) {
  cat("margotrs atomic EIF (", x$policy, " / ", x$outcome, ", arm = ", x$arm, ")\n", sep = "")
  cat("  point = ", format(x$point, digits = 6L), "  SE = ", format(x$std_error, digits = 6L),
      "  units = ", x$independent_units, " (", x$sampling_unit, ", ", x$representation, ")\n", sep = "")
  invisible(x)
}

.margotrs_se_from_eif <- function(eif, id) {
  n <- length(eif)
  n_units <- length(unique(id))
  if (n_units < 2L) stop("at least two independent units are required", call. = FALSE)
  if (n_units == n) return(sqrt(stats::var(eif) / n))
  unit_sums <- tapply(eif, id, sum)
  unit_eif <- as.numeric(unit_sums) * (n_units / n)
  sqrt(stats::var(unit_eif) / n_units)
}

.margotrs_align_unit_eif <- function(e) {
  if (identical(e$sampling_unit, "cluster") && !identical(e$representation, "unit_d")) {
    n <- length(e$eif)
    sums <- tapply(e$eif, e$id, sum)
    ord <- order(names(sums), method = "radix")
    sums <- sums[ord]
    n_units <- length(sums)
    u <- as.numeric(sums) * (n_units / n)
    e$eif <- u - mean(u)
    e$id <- names(sums)
    e$weights <- rep(1.0, n_units)
    e$representation <- "unit_d"
  }
  e
}

.margotrs_contrast_row_from_eifs <- function(a, b, scale, conf_level) {
  scope_a <- .margotrs_normalise_trim_scope(a$trim, a$trim_scope)
  scope_b <- .margotrs_normalise_trim_scope(b$trim, b$trim_scope)
  if (!identical(a$cohort_digest, b$cohort_digest) || !identical(a$fold_digest, b$fold_digest) ||
      !identical(a$sampling_unit, b$sampling_unit) || !identical(a$trim, b$trim) ||
      !identical(scope_a, scope_b)) {
    stop("cannot contrast fits from different cohorts, folds, sampling units, or trim settings", call. = FALSE)
  }
  if (!identical(a$representation, b$representation)) {
    a <- .margotrs_align_unit_eif(a)
    b <- .margotrs_align_unit_eif(b)
  }
  if (!identical(a$id, b$id)) {
    if (length(a$id) == length(b$id) && !anyDuplicated(a$id) && !anyDuplicated(b$id) &&
        setequal(a$id, b$id)) {
      ord <- match(a$id, b$id)
      b$id <- b$id[ord]
      b$eif <- b$eif[ord]
      if (!is.null(b$weights)) b$weights <- b$weights[ord]
    } else {
      stop("independent unit IDs do not match between policy and reference fits", call. = FALSE)
    }
  }
  z <- stats::qnorm(1 - (1 - conf_level) / 2)
  con_status <- if (identical(a$interval_status, "approximate_binding_trim") ||
                    identical(b$interval_status, "approximate_binding_trim") ||
                    isTRUE(a$trim_binding_warning) || isTRUE(b$trim_binding_warning)) {
    "approximate_binding_trim"
  } else {
    "nominal"
  }
  deg_exp <- as.integer(max(a$degraded_exposure_laws, b$degraded_exposure_laws))
  deg_nuis <- as.integer(max(a$degraded_nuisance_laws, b$degraded_nuisance_laws))

  if (scale == "difference") {
    sgn <- if (identical(a$arm, "shift") && identical(b$arm, "natural")) 1.0 else -1.0
    same_pair <- identical(a$report, b$report) &&
      identical(a$outcome, b$outcome) &&
      identical(a$fit_signature, b$fit_signature) &&
      !identical(a$arm, b$arm) &&
      !is.null(a$contrast_point) && !is.null(a$contrast_se) &&
      identical(a$contrast_point, b$contrast_point) &&
      identical(a$contrast_se, b$contrast_se) &&
      is.finite(a$contrast_point) && is.finite(a$contrast_se) &&
      abs((a$point - b$point) - sgn * a$contrast_point) <= 1e-12 * max(1, abs(a$point), abs(b$point))
    if (same_pair) {
      est <- sgn * a$contrast_point
      se <- a$contrast_se
    } else {
      est <- a$point - b$point
      se <- .margotrs_se_from_eif(a$eif - b$eif, a$id)
    }
    if (!is.finite(est) || !is.finite(se) || se < 0) {
      lo <- NA_real_; hi <- NA_real_; pval <- NA_real_; st <- "unavailable"; reas <- "non_finite_contrast"
    } else {
      lo <- est - z * se
      hi <- est + z * se
      pval <- if (se == 0) { if (est == 0) 1.0 else 0.0 } else 2 * stats::pnorm(abs(est) / se, lower.tail = FALSE)
      st <- con_status
      reas <- NA_character_
    }
    return(data.frame(
      outcome = a$outcome, outcome_kind = a$outcome_kind,
      policy = a$policy, reference = b$policy,
      estimand = "difference", scale = "difference",
      policy_point = a$point, reference_point = b$point,
      estimate = est, std_error = se, se_scale = "identity",
      conf_level = conf_level, ci_low = lo, ci_high = hi,
      null_value = 0, p_value = pval,
      interval_status = st, unavailable_reasons = reas,
      trim = a$trim, degraded_exposure_laws = deg_exp,
      degraded_nuisance_laws = deg_nuis,
      independent_units = a$independent_units, source = "eif",
      stringsAsFactors = FALSE
    ))
  }

  # ratio scale (delta method on log scale; never throws on non-positive arm means)
  est_name <- if (identical(a$outcome_kind, "binary")) "risk_ratio" else "mean_ratio"
  make_unavail <- function(reason, est_val = NA_real_) {
    data.frame(
      outcome = a$outcome, outcome_kind = a$outcome_kind,
      policy = a$policy, reference = b$policy,
      estimand = est_name, scale = "ratio",
      policy_point = a$point, reference_point = b$point,
      estimate = est_val, std_error = NA_real_, se_scale = "log",
      conf_level = conf_level, ci_low = NA_real_, ci_high = NA_real_,
      null_value = 1, p_value = NA_real_,
      interval_status = "unavailable", unavailable_reasons = reason,
      trim = a$trim, degraded_exposure_laws = deg_exp,
      degraded_nuisance_laws = deg_nuis,
      independent_units = a$independent_units, source = "eif",
      stringsAsFactors = FALSE
    )
  }
  if (!is.finite(a$point) || !is.finite(b$point) || a$point <= 0 || b$point <= 0) {
    return(make_unavail("ratio_requires_strictly_positive_arm_means"))
  }
  est <- a$point / b$point
  log_est <- log(a$point) - log(b$point)
  log_eif <- a$eif / a$point - b$eif / b$point
  log_se <- .margotrs_se_from_eif(log_eif, a$id)
  if (!is.finite(log_est) || !is.finite(log_se) || log_se < 0) {
    return(make_unavail("risk_ratio_interval_out_of_range", est_val = est))
  }
  lo <- exp(log_est - z * log_se)
  hi <- exp(log_est + z * log_se)
  if (!is.finite(est) || est <= 0 || !is.finite(lo) || !is.finite(hi) || lo <= 0 || hi <= 0) {
    return(make_unavail("risk_ratio_interval_out_of_range", est_val = if (is.finite(est) && est > 0) est else NA_real_))
  }
  pval <- if (log_se == 0) {
    if (log_est == 0) 1.0 else 0.0
  } else {
    2 * stats::pnorm(abs(log_est) / log_se, lower.tail = FALSE)
  }
  data.frame(
    outcome = a$outcome, outcome_kind = a$outcome_kind,
    policy = a$policy, reference = b$policy,
    estimand = est_name, scale = "ratio",
    policy_point = a$point, reference_point = b$point,
    estimate = est, std_error = log_se, se_scale = "log",
    conf_level = conf_level, ci_low = lo, ci_high = hi,
    null_value = 1, p_value = pval,
    interval_status = con_status, unavailable_reasons = NA_character_,
    trim = a$trim, degraded_exposure_laws = deg_exp,
    degraded_nuisance_laws = deg_nuis,
    independent_units = a$independent_units, source = "eif",
    stringsAsFactors = FALSE
  )
}

#' Compute tidy causal contrasts across one or more outcomes
#'
#' Always returns a 23-column tidy `data.frame` matching [margotrs_effects()].
#' For paired fits contrasted against their stored reference arm, reuses the
#' Rust engine's stored contrasts without loading EIFs (`source = "engine"`).
#' For policy-vs-policy or cross-fit contrasts (including single-arm
#' [margotrs_lmtp_policy_mean()] fits), lazily loads atomic EIFs one outcome at
#' a time (`source = "eif"`). Unavailable ratio contrasts are recorded cleanly
#' with `interval_status = "unavailable"` instead of raising an error.
#'
#' @param x A `"margotrs_fit"` or `"margotrs_lmtp_survival_fit"` object, or
#'   saved output directory.
#' @param ref Optional reference `"margotrs_fit"` object (or directory) for
#'   cross-fit contrasts.
#' @param scale `"difference"` (default) or `"ratio"` for ordinary fits;
#'   `"difference"`, `"risk_ratio"`, `"survival_ratio"`, or
#'   `"event_free_ratio"` for paired survival fits.
#' @param policy Optional policy name(s) in `x`.
#' @param reference Optional reference policy name in `ref` (or in `x` when
#'   `ref = NULL` for within-fit policy-vs-policy contrasts).
#' @param outcome Optional character vector of outcome names (defaults to all
#'   common outcomes).
#' @param horizon Optional integer horizon filter for survival fits.
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial Logical scalar (default `FALSE`).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param cluster Optional participant-to-cluster mapping forwarded to
#'   [margotrs_eif()] when contrasting legacy `participant_d`-only clustered
#'   reports.
#' @param ... Additional arguments passed to methods.
#' @return A tidy `data.frame` of causal contrasts with `estimate`, `std_error`,
#'   `se_scale`, `conf_level`, `ci_low`, `ci_high`, and `interval_status`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   margotrs_contrast(fit, scale = "difference")
#' }
#' }
#' @export
margotrs_contrast <- function(x, ...) UseMethod("margotrs_contrast")

#' @rdname margotrs_contrast
#' @export
margotrs_contrast.character <- function(x, ..., bin = NULL) {
  margotrs_contrast(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_contrast
#' @export
margotrs_contrast.margotrs_fit <- function(
  x,
  ref = NULL,
  scale = c("difference", "ratio"),
  policy = NULL,
  reference = NULL,
  outcome = NULL,
  conf_level = 0.95,
  allow_partial = FALSE,
  allow_degraded = FALSE,
  bin = NULL,
  ...,
  cluster = NULL
) {
  scale <- match.arg(scale)
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  if (!is.numeric(conf_level) || length(conf_level) != 1L || !is.null(dim(conf_level)) ||
      !is.finite(conf_level) || conf_level <= 0 || conf_level >= 1) {
    stop("conf_level must be a single finite number in (0, 1)", call. = FALSE)
  }
  if (!is.null(ref) && is.character(ref) && length(ref) == 1L) {
    ref <- margotrs_read(ref, bin = bin)
  }
  if (!is.null(ref) && inherits(ref, "margotrs_lmtp_survival_fit")) {
    stop("cannot contrast an LMTP fit against a discrete-time survival fit", call. = FALSE)
  }
  if (!is.null(ref) && !inherits(ref, "margotrs_fit")) {
    stop("ref must be NULL, a margotrs_fit object, or a saved output directory", call. = FALSE)
  }
  if (identical(x$status$overall, "partial") && !allow_partial) {
    stop("refusing partial fit without allow_partial = TRUE", call. = FALSE)
  }
  if (!is.null(ref) && identical(ref$status$overall, "partial") && !allow_partial) {
    stop("refusing partial ref fit without allow_partial = TRUE", call. = FALSE)
  }

  z <- stats::qnorm(1 - (1 - conf_level) / 2)
  single_arm_x <- identical(x$metadata$estimation_mode, "single_arm")
  stored_ref <- x$metadata$reference

  # fast path: paired fit vs its stored reference arm (zero EIF loading when engine row exists)
  use_stored_pair <- is.null(ref) && !single_arm_x &&
    (is.null(reference) || identical(reference, stored_ref))

  if (use_stored_pair) {
    pols <- if (is.null(policy)) x$metadata$policies else as.character(policy)
    bad_p <- setdiff(pols, x$metadata$policies)
    if (length(bad_p)) stop("unknown policy: ", paste(bad_p, collapse = ", "), call. = FALSE)
    outs <- if (is.null(outcome)) x$status$completed_outcomes else as.character(outcome)
    bad_o <- setdiff(outs, x$status$completed_outcomes)
    if (length(bad_o)) stop("unknown outcome: ", paste(bad_o, collapse = ", "), call. = FALSE)

    est_df <- margotrs_effects(x, policy = pols, outcome = outs,
                               allow_partial = allow_partial, allow_degraded = allow_degraded)
    if (scale == "difference") {
      rows <- est_df[est_df$estimand == "difference", , drop = FALSE]
      if (abs(conf_level - 0.95) > 1e-12 && nrow(rows)) {
        ok <- rows$interval_status != "unavailable" & is.finite(rows$std_error)
        rows$conf_level <- conf_level
        rows$ci_low[ok] <- rows$estimate[ok] - z * rows$std_error[ok]
        rows$ci_high[ok] <- rows$estimate[ok] + z * rows$std_error[ok]
      }
      rownames(rows) <- NULL
      return(rows)
    }

    # ratio on stored paired fit: reuse engine rows where available, lazily compute via EIF only where absent
    parts <- list()
    for (p in pols) {
      p_outcomes <- x$diagnostics$per_policy[[p]]$outcomes
      for (y in outs) {
        if (!y %in% p_outcomes) {
          if (!is.null(outcome)) {
            stop("outcome '", y, "' not found in policy '", p, "'", call. = FALSE)
          }
          next
        }
        hit <- est_df[est_df$policy == p & est_df$outcome == y & est_df$scale == "ratio", , drop = FALSE]
        if (nrow(hit) == 1L) {
          if (abs(conf_level - 0.95) > 1e-12) {
            hit$conf_level <- conf_level
            if (hit$interval_status[[1L]] != "unavailable" &&
                is.finite(hit$std_error[[1L]]) && is.finite(hit$estimate[[1L]]) && hit$estimate[[1L]] > 0) {
              lo <- exp(log(hit$estimate[[1L]]) - z * hit$std_error[[1L]])
              hi <- exp(log(hit$estimate[[1L]]) + z * hit$std_error[[1L]])
              if (is.finite(lo) && is.finite(hi) && lo > 0 && hi > 0) {
                hit$ci_low <- lo
                hit$ci_high <- hi
              } else {
                hit$ci_low <- NA_real_
                hit$ci_high <- NA_real_
                hit$p_value <- NA_real_
                hit$interval_status <- "unavailable"
                hit$unavailable_reasons <- "risk_ratio_interval_out_of_range"
              }
            }
          }
          parts[[length(parts) + 1L]] <- hit
        } else {
          # catch ONLY typed EIF/interval unavailability; let integrity, binary, and degraded-law errors propagate
          row_eif <- tryCatch({
            ea <- margotrs_eif(x, outcome = y, policy = p, arm = "shift", allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
            eb <- margotrs_eif(x, outcome = y, policy = p, arm = "natural", allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
            .margotrs_contrast_row_from_eifs(ea, eb, scale = "ratio", conf_level = conf_level)
          }, margotrs_eif_unavailable = function(e) {
            diff_row <- est_df[est_df$policy == p & est_df$outcome == y & est_df$estimand == "difference", , drop = FALSE]
            okind <- if (nrow(diff_row)) diff_row$outcome_kind[[1L]] else "continuous"
            data.frame(
              outcome = y, outcome_kind = okind,
              policy = p, reference = stored_ref,
              estimand = if (identical(okind, "binary")) "risk_ratio" else "mean_ratio",
              scale = "ratio",
              policy_point = if (nrow(diff_row)) diff_row$policy_point[[1L]] else NA_real_,
              reference_point = if (nrow(diff_row)) diff_row$reference_point[[1L]] else NA_real_,
              estimate = NA_real_, std_error = NA_real_, se_scale = "log",
              conf_level = conf_level, ci_low = NA_real_, ci_high = NA_real_,
              null_value = 1, p_value = NA_real_,
              interval_status = "unavailable", unavailable_reasons = conditionMessage(e),
              trim = if (nrow(diff_row)) diff_row$trim[[1L]] else x$metadata$trim,
              degraded_exposure_laws = if (nrow(diff_row)) diff_row$degraded_exposure_laws[[1L]] else 0L,
              degraded_nuisance_laws = if (nrow(diff_row)) diff_row$degraded_nuisance_laws[[1L]] else 0L,
              independent_units = if (nrow(diff_row)) diff_row$independent_units[[1L]] else as.integer(.margotrs_or(x$metadata$independent_units, NA_integer_)),
              source = "eif", stringsAsFactors = FALSE
            )
          })
          parts[[length(parts) + 1L]] <- row_eif
        }
      }
    }
    out <- do.call(rbind, parts)
    rownames(out) <- NULL
    return(out)
  }

  # EIF-based path: within-fit policy-vs-policy OR cross-fit (x vs ref)
  ref_obj <- if (is.null(ref)) x else ref
  single_arm_ref <- identical(ref_obj$metadata$estimation_mode, "single_arm")
  if (is.null(ref) && is.null(reference)) {
    stop("single-arm fits have no paired reference; supply ref or reference policy name", call. = FALSE)
  }

  # resolve reference policy / arm
  ref_is_natural_label <- FALSE
  if (is.null(reference)) {
    if (length(ref_obj$metadata$policies) == 1L) {
      ref_pol <- ref_obj$metadata$policies[[1L]]
      ref_arm <- if (single_arm_ref) "policy" else "shift"
    } else {
      stop("supply reference policy name from: ", paste(ref_obj$metadata$policies, collapse = ", "), call. = FALSE)
    }
  } else {
    if (!is.character(reference) || length(reference) != 1L || is.na(reference)) {
      stop("reference must be a single policy name", call. = FALSE)
    }
    if (!single_arm_ref && identical(reference, ref_obj$metadata$reference) && !reference %in% ref_obj$metadata$policies) {
      ref_is_natural_label <- TRUE
      ref_pol <- NULL
      ref_arm <- "natural"
    } else if (reference %in% ref_obj$metadata$policies) {
      ref_pol <- reference
      ref_arm <- if (single_arm_ref) "policy" else "shift"
    } else {
      stop("unknown reference policy '", reference, "'", call. = FALSE)
    }
  }

  # resolve target policy / policies in x
  if (is.null(policy)) {
    pols <- if (is.null(ref)) setdiff(x$metadata$policies, reference) else x$metadata$policies
    if (!length(pols)) stop("no policies left to contrast against '", reference, "'", call. = FALSE)
  } else {
    pols <- as.character(policy)
    bad_p <- setdiff(pols, x$metadata$policies)
    if (length(bad_p)) stop("unknown policy: ", paste(bad_p, collapse = ", "), call. = FALSE)
  }
  arm_x <- if (single_arm_x) "policy" else "shift"

  common_outcomes <- intersect(x$status$completed_outcomes, ref_obj$status$completed_outcomes)
  outs <- if (is.null(outcome)) common_outcomes else as.character(outcome)
  if (!length(outs)) stop("no common completed outcomes to contrast", call. = FALSE)
  bad_o <- setdiff(outs, common_outcomes)
  if (length(bad_o)) stop("outcome(s) missing from x or ref: ", paste(bad_o, collapse = ", "), call. = FALSE)

  make_eif_unavail_row <- function(p, y, ref_lbl, reason) {
    est_x <- x$estimates[x$estimates$estimand == "policy_mean" & x$estimates$policy == p & x$estimates$outcome == y, , drop = FALSE]
    est_r <- ref_obj$estimates[ref_obj$estimates$estimand == "policy_mean" & ref_obj$estimates$policy == ref_lbl & ref_obj$estimates$outcome == y, , drop = FALSE]
    okind <- if (nrow(est_x)) est_x$outcome_kind[[1L]] else "continuous"
    data.frame(
      outcome = y, outcome_kind = okind,
      policy = p, reference = ref_lbl,
      estimand = if (scale == "difference") "difference" else if (identical(okind, "binary")) "risk_ratio" else "mean_ratio",
      scale = scale,
      policy_point = if (nrow(est_x)) est_x$estimate[[1L]] else NA_real_,
      reference_point = if (nrow(est_r)) est_r$estimate[[1L]] else NA_real_,
      estimate = NA_real_, std_error = NA_real_,
      se_scale = if (scale == "difference") "identity" else "log",
      conf_level = conf_level, ci_low = NA_real_, ci_high = NA_real_,
      null_value = if (scale == "difference") 0 else 1, p_value = NA_real_,
      interval_status = "unavailable", unavailable_reasons = reason,
      trim = x$metadata$trim,
      degraded_exposure_laws = if (nrow(est_x)) est_x$degraded_exposure_laws[[1L]] else 0L,
      degraded_nuisance_laws = if (nrow(est_x)) est_x$degraded_nuisance_laws[[1L]] else 0L,
      independent_units = as.integer(.margotrs_or(x$metadata$independent_units, NA_integer_)),
      source = "eif", stringsAsFactors = FALSE
    )
  }

  # check coarse compatibility before any EIF-unavailable ratio fallback can mask incompatible fits
  if (!is.null(ref)) {
    mx <- x$metadata
    mr <- ref_obj$metadata
    check_meta_eq <- function(field) {
      vx <- mx[[field]]
      vr <- mr[[field]]
      if (is.null(vx) || is.null(vr) || is.na(vx) || is.na(vr)) return(TRUE)
      if (is.numeric(vx) && is.numeric(vr)) return(identical(as.numeric(vx), as.numeric(vr)))
      identical(as.character(vx), as.character(vr))
    }
    scope_x <- .margotrs_normalise_trim_scope(mx$trim, mx$trim_scope)
    scope_r <- .margotrs_normalise_trim_scope(mr$trim, mr$trim_scope)
    if (!check_meta_eq("trim") || !identical(scope_x, scope_r) || !check_meta_eq("sampling_unit") ||
        !check_meta_eq("independent_units") || !check_meta_eq("n_participants") ||
        !check_meta_eq("outer_folds") || !check_meta_eq("seed")) {
      stop("cannot contrast fits from different cohorts, folds, sampling units, or trim settings", call. = FALSE)
    }
  }

  parts <- list()
  for (p in pols) {
    p_outcomes <- x$diagnostics$per_policy[[p]]$outcomes
    for (y in outs) {
      resolved_ref_pol <- if (ref_is_natural_label) .margotrs_pick_ref_policy(ref_obj, y) else ref_pol
      ref_outcomes <- ref_obj$diagnostics$per_policy[[resolved_ref_pol]]$outcomes
      if (!y %in% p_outcomes || !y %in% ref_outcomes) {
        if (!is.null(outcome)) {
          stop("outcome '", y, "' missing from requested policy/reference", call. = FALSE)
        }
        next
      }
      ref_lbl <- if (ref_is_natural_label) as.character(ref_obj$metadata$reference) else resolved_ref_pol
      row_i <- if (scale == "ratio") {
        tryCatch({
          ea <- margotrs_eif(x, outcome = y, policy = p, arm = arm_x, cluster = cluster, allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
          eb <- margotrs_eif(ref_obj, outcome = y, policy = resolved_ref_pol, arm = ref_arm, cluster = cluster, allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
          .margotrs_contrast_row_from_eifs(ea, eb, scale = scale, conf_level = conf_level)
        }, margotrs_eif_unavailable = function(e) make_eif_unavail_row(p, y, ref_lbl, conditionMessage(e)))
      } else {
        ea <- margotrs_eif(x, outcome = y, policy = p, arm = arm_x, cluster = cluster, allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
        eb <- margotrs_eif(ref_obj, outcome = y, policy = resolved_ref_pol, arm = ref_arm, cluster = cluster, allow_degraded = allow_degraded, allow_partial = allow_partial, bin = bin)
        .margotrs_contrast_row_from_eifs(ea, eb, scale = scale, conf_level = conf_level)
      }
      parts[[length(parts) + 1L]] <- row_i
    }
  }
  if (!length(parts)) stop("no common completed outcomes to contrast", call. = FALSE)
  out <- do.call(rbind, parts)
  rownames(out) <- NULL
  out
}

#' Lazily load retained held-out stage predictions from disk
#'
#' Streams retained `stage_predictions` and `outer_membership` from a saved
#' single-arm `report_detail = "full"` report built with
#' `retain_stage_predictions = TRUE`.
#'
#' @param x A `"margotrs_fit"` object or path to a saved output directory.
#' @param outcome Optional single outcome name (returns all outcomes if `NULL`).
#' @param policy Optional policy name (defaults to sole policy when unambiguous).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Additional arguments passed to methods.
#' @return A list with `stage_predictions` and `outer_membership` (or a named
#'   list of such lists when `outcome = NULL` in a multi-outcome batch).
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-pm-full")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   sp <- margotrs_stage_predictions(fit, outcome = "y")
#'   names(sp)
#' }
#' }
#' @export
margotrs_stage_predictions <- function(x, ...) UseMethod("margotrs_stage_predictions")

#' @rdname margotrs_stage_predictions
#' @export
margotrs_stage_predictions.character <- function(x, ..., bin = NULL) {
  margotrs_stage_predictions(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_stage_predictions
#' @export
margotrs_stage_predictions.margotrs_fit <- function(x, outcome = NULL, policy = NULL, bin = NULL, ...) {
  if (inherits(x, "margotrs_lmtp_survival_fit")) {
    stop("margotrs_stage_predictions() is not supported for discrete-time survival fits", call. = FALSE)
  }
  if (!is.null(outcome) && (!is.character(outcome) || length(outcome) != 1L || is.na(outcome) || !nzchar(outcome))) {
    stop("outcome must be NULL or a single nonempty character string", call. = FALSE)
  }
  if (is.null(policy)) {
    if (length(x$paths$policies) == 1L) {
      policy <- names(x$paths$policies)[[1L]]
    } else {
      stop("supply policy from: ", paste(names(x$paths$policies), collapse = ", "), call. = FALSE)
    }
  }
  if (!is.character(policy) || length(policy) != 1L || !policy %in% names(x$paths$policies)) {
    stop("unknown policy '", policy, "'", call. = FALSE)
  }
  pmeta <- x$diagnostics$per_policy[[policy]]
  if (!is.null(outcome) && !outcome %in% pmeta$outcomes) {
    stop("outcome '", outcome, "' not found in policy '", policy, "'", call. = FALSE)
  }
  rpath <- .margotrs_verify_report_fingerprint(x, policy)
  bin_path <- .margotrs_locate_bin(bin = bin)

  proj <- .margotrs_inspect_projection(
    rpath, bin = bin_path, include_stage_predictions = TRUE,
    outcome = if (isTRUE(pmeta$is_batch)) outcome else NULL
  )
  if (!is.null(pmeta$shared_laws_digest) && !identical(proj$shared_laws_digest, pmeta$shared_laws_digest)) {
    stop("report.json on disk no longer matches this margotrs_fit (shared_laws_digest changed)", call. = FALSE)
  }
  extract_one <- function(rep, label = NULL) {
    sp <- rep[["stage_predictions"]]
    om <- rep[["outer_membership"]]
    if (is.null(sp) || !is.list(sp) || !length(sp)) {
      prefix <- if (!is.null(label)) paste0("outcome '", label, "': ") else ""
      stop(prefix, "report does not contain retained stage_predictions; re-run with report_detail = 'full' and retain_stage_predictions = TRUE",
           call. = FALSE)
    }
    list(stage_predictions = sp, outer_membership = om)
  }
  if (isTRUE(pmeta$is_batch)) {
    outs <- proj$outcomes
    if (!is.null(outcome)) return(extract_one(outs[[outcome]], outcome))
    return(setNames(lapply(names(outs), function(nm) extract_one(outs[[nm]], nm)), names(outs)))
  }
  extract_one(proj)
}
