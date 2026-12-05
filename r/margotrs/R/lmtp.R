# High-level multi-shift LMTP workflow, lmtp 1.5.4 / margot adapters, contrasts and diagnostics.

.margot_rs_rr_unavailable_error <- function(...) {
  msg <- paste0(...)
  stop(structure(
    list(message = msg, call = NULL),
    class = c("margot_rs_rr_unavailable", "error", "condition")
  ))
}

.margot_rs_or <- function(a, b) if (is.null(a)) b else a

.margot_rs_is_true_vec <- function(x) !is.na(x) & as.logical(x)

.margot_rs_is_regular_file <- function(path) {
  if (.Platform$OS.type == "unix") {
    return(identical(suppressWarnings(system2("test", c("-f", shQuote(path)))), 0L))
  }
  file_test("-f", path)
}

.margot_rs_paths_nest <- function(a, b) {
  split_norm <- function(p) {
    parts <- strsplit(gsub("\\\\", "/", p), "/", fixed = TRUE)[[1L]]
    parts <- parts[nzchar(parts)]
    if (.Platform$OS.type == "windows" || identical(Sys.info()[["sysname"]], "Darwin")) {
      parts <- tolower(parts)
    }
    parts
  }
  pa <- split_norm(a)
  pb <- split_norm(b)
  if (identical(pa, pb)) return(FALSE)
  is_prefix <- function(short, long) {
    length(short) > 0L && length(short) < length(long) && identical(short, long[seq_along(short)])
  }
  is_prefix(pa, pb) || is_prefix(pb, pa)
}

.margot_rs_validate_shift_names <- function(shifts) {
  if (!is.list(shifts) || !length(shifts)) stop("shifts must be a nonempty named list of policies")
  nms <- names(shifts)
  if (is.null(nms) || anyNA(nms) || any(!nzchar(nms)) || any(trimws(nms) != nms) ||
      any(grepl("\\p{Cc}", enc2utf8(nms), perl = TRUE))) {
    stop("shifts must have nonempty, trimmed names without control characters")
  }
  if (any(tolower(nms) %in% c(".", "..", "natural", "null")) || any(startsWith(nms, ".")) ||
      any(grepl("[/\\\\:]", nms))) {
    stop("shift names must be safe directory names and cannot be 'natural', 'null' or start with '.'")
  }
  if (anyDuplicated(tolower(nms))) {
    stop("shift names must be unique case-insensitively")
  }
  nms
}

.margot_rs_allowed_learner_args <- function(preset) {
  base <- c("glm_penalty", "glm_standardize")
  known <- c(base, "n_trees", "n_rounds", "xbart_trees", "xbart_burn_in", "xbart_sweeps",
             "xbart_prior_beta", "xbart_leaf_prior_scale")
  if (preset %in% c("linear", "exposure_linear", "observation_linear")) {
    base
  } else if (preset == "five_fam_xbart") {
    known
  } else {
    c(base, "n_trees", "n_rounds")
  }
}

.margot_rs_role_library <- function(preset, outcome_kind, learner_args) {
  known <- c("glm_penalty", "glm_standardize", "n_trees", "n_rounds", "xbart_trees",
             "xbart_burn_in", "xbart_sweeps", "xbart_prior_beta", "xbart_leaf_prior_scale")
  if (length(learner_args)) {
    if (!is.list(learner_args) || is.null(names(learner_args)) || anyNA(names(learner_args)) ||
        any(!nzchar(names(learner_args))) || anyDuplicated(names(learner_args))) {
      stop("learner_args must be a uniquely named list")
    }
    unknown <- setdiff(names(learner_args), known)
    if (length(unknown)) stop("unknown learner_args: ", paste(unknown, collapse = ", "))
  }
  allowed <- .margot_rs_allowed_learner_args(preset)
  args <- list(preset = preset)
  if (!is.null(outcome_kind)) args$outcome_kind <- outcome_kind
  keep <- intersect(names(learner_args), allowed)
  if (length(keep)) args <- c(args, learner_args[keep])
  do.call(margot_rs_library, args)
}

margot_rs_lmtp <- function(
  data,
  id,
  exposures,
  outcomes,
  outcome_kinds,
  baseline = character(),
  time_varying = NULL,
  censoring = NULL,
  final_masks = NULL,
  shifts,
  exposure_domain = NULL,
  weight = NULL,
  weight_mechanism = NULL,
  weight_dependencies = NULL,
  cluster = NULL,
  preset = c("trees_4fam", "five_fam_xbart", "linear"),
  exposure_preset = c("exposure_nonlinear", "exposure_linear"),
  observation_preset = c("observation_nonlinear", "observation_linear"),
  learner_args = list(),
  outcome_library = NULL,
  exposure_library = NULL,
  observation_library = NULL,
  stage_one_library = NULL,
  folds = 10L,
  inner_folds = 5L,
  trim = 0.999,
  nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  request_risk_ratio = NULL,
  combiner = c("simplex", "normalised_nnls"),
  seed,
  threads = NULL,
  out_dir,
  checkpoint_dir = NULL,
  law_store_dir = NULL,
  report_detail = c("eif", "compact", "full"),
  continue_on_outcome_error = FALSE,
  fail_on_degraded_exposure_law = FALSE,
  fail_on_degraded_nuisance_law = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = margot_rs_locate_bin()
) {
  if (!is.data.frame(data) || !nrow(data) || anyDuplicated(names(data))) {
    stop("expected a nonempty data.frame with unique column names")
  }
  if (missing(seed) || is.null(seed)) stop("supply seed explicitly")
  .margot_rs_count(seed, "seed", 0, 2^53 - 1)
  if (missing(outcome_kinds) || is.null(outcome_kinds)) {
    stop("supply outcome_kinds explicitly ('continuous' or 'binary')")
  }
  if (!is.character(outcomes) || !length(outcomes) || anyNA(outcomes) || any(!nzchar(outcomes)) ||
      anyDuplicated(outcomes) || !all(outcomes %in% names(data))) {
    stop("outcomes must name unique existing columns in data")
  }
  if (!is.character(outcome_kinds) || !is.null(dim(outcome_kinds)) || anyNA(outcome_kinds)) {
    stop("outcome_kinds must be 'continuous' or 'binary' (scalar or named vector covering outcomes)")
  }
  if (length(outcome_kinds) == 1L && is.null(names(outcome_kinds))) {
    kinds <- setNames(rep(as.character(outcome_kinds), length(outcomes)), outcomes)
  } else {
    if (is.null(names(outcome_kinds)) || anyDuplicated(names(outcome_kinds)) ||
        !all(outcomes %in% names(outcome_kinds))) {
      stop("named outcome_kinds must cover every outcome")
    }
    kinds <- setNames(as.character(outcome_kinds[outcomes]), outcomes)
  }
  if (!all(kinds %in% c("continuous", "binary"))) {
    stop("outcome_kinds values must be 'continuous' or 'binary'")
  }
  for (y in outcomes[kinds == "continuous"]) {
    vals <- data[[y]]
    obs <- vals[!is.na(vals)]
    if (length(obs) && all(obs %in% c(0, 1))) {
      warning("outcome '", y, "' is declared continuous but takes only 0/1 values", call. = FALSE)
    }
  }

  shift_names <- .margot_rs_validate_shift_names(shifts)
  preset <- match.arg(preset)
  exposure_preset <- match.arg(exposure_preset)
  observation_preset <- match.arg(observation_preset)
  inference <- match.arg(inference)
  combiner <- match.arg(combiner)
  report_detail <- match.arg(report_detail)
  .margot_rs_flag(continue_on_outcome_error, "continue_on_outcome_error")
  .margot_rs_flag(fail_on_degraded_exposure_law, "fail_on_degraded_exposure_law")
  .margot_rs_flag(fail_on_degraded_nuisance_law, "fail_on_degraded_nuisance_law")
  .margot_rs_flag(overwrite, "overwrite")
  .margot_rs_flag(allow_in_repo, "allow_in_repo")
  if (!is.character(exposures) || length(exposures) < 2L || anyNA(exposures) || !all(exposures %in% names(data))) {
    stop("exposures must name at least two columns in data")
  }
  waves <- length(exposures)
  .margot_rs_count(folds, "folds", 2)
  .margot_rs_count(inner_folds, "inner_folds", 2)
  if (!is.null(nesting_depth_limit)) .margot_rs_count(nesting_depth_limit, "nesting_depth_limit", 0, waves - 1L)
  if (is.null(baseline)) baseline <- character(0)
  if (is.null(time_varying)) {
    covariates_by_occasion <- c(list(baseline), rep(list(character(0)), waves - 1L))
  } else if (is.list(time_varying) && length(time_varying) == waves - 1L) {
    covariates_by_occasion <- c(list(baseline), unname(time_varying))
  } else if (is.list(time_varying) && length(time_varying) == waves) {
    if (length(baseline) && !identical(baseline, time_varying[[1L]])) {
      stop("when time_varying has length T, omit baseline or pass matching baseline covariates")
    }
    covariates_by_occasion <- unname(time_varying)
  } else {
    stop("time_varying must be NULL, a list of length T - 1, or a list of length T")
  }

  # Disambiguate exposure_domain: required unless every shift is a level-based IPSI policy.
  has_positional <- any(vapply(shifts, function(s) {
    !is.list(s) || is.null(s$kind) || !identical(s$kind, "risk_ratio_ipsi")
  }, logical(1L)))
  if (is.null(exposure_domain)) {
    if (has_positional) {
      stop("supply exposure_domain explicitly unless every shift is a level-based IPSI policy")
    }
    vals <- sort(unique(unlist(lapply(exposures, function(col) data[[col]][!is.na(data[[col]])]), use.names = FALSE)))
    if (!.margot_rs_integer_levels(vals)) {
      stop("observed exposure values must be finite whole numbers to infer exposure_domain")
    }
    exposure_domain <- as.numeric(vals)
  }

  # Disambiguate censoring (length T-1 with final_masks, or length T shared, or NULL for complete exposures).
  work_data <- data
  make_mask_col <- function(base_name, values) {
    col <- base_name
    k <- 1L
    while (col %in% names(work_data)) {
      col <- paste0(base_name, "_", k)
      k <- k + 1L
    }
    work_data[[col]] <<- as.logical(values)
    col
  }
  if (is.null(censoring)) {
    cov_cols <- unlist(covariates_by_occasion, use.names = FALSE)
    check_cols <- unique(c(exposures, cov_cols))
    missing_cols <- check_cols[vapply(check_cols, function(col) anyNA(work_data[[col]]), logical(1L))]
    if (length(missing_cols)) {
      stop("supply censoring explicitly when exposures or covariates contain missing values: ",
           paste(missing_cols, collapse = ", "))
    }
    shared_masks <- vapply(seq_len(waves - 1L), function(t) {
      make_mask_col(paste0(".margot_rs_r", t + 1L), rep(TRUE, nrow(work_data)))
    }, character(1L))
  } else if (is.character(censoring) && length(censoring) == waves - 1L) {
    shared_masks <- censoring
  } else if (is.character(censoring) && length(censoring) == waves) {
    if (!is.null(final_masks)) {
      stop("supply censoring of length T - 1 with final_masks, or length T with final_masks = NULL")
    }
    shared_masks <- censoring[seq_len(waves - 1L)]
    final_masks <- censoring[[waves]]
  } else {
    stop("censoring must be NULL, length T - 1 (shared R2..RT), or length T (R2..R_{T+1})")
  }

  if (is.null(final_masks)) {
    # Do not intersect with shared R_T so non-monotone outcomes still fail closed.
    resolved_final_masks <- setNames(vapply(outcomes, function(y) {
      make_mask_col(paste0(".margot_rs_y_mask_", y), !is.na(work_data[[y]]))
    }, character(1L)), outcomes)
  } else if (is.character(final_masks) && length(final_masks) == 1L && is.null(names(final_masks))) {
    resolved_final_masks <- setNames(rep(as.character(final_masks), length(outcomes)), outcomes)
  } else if (is.character(final_masks) && !is.null(names(final_masks)) && !anyDuplicated(names(final_masks)) &&
             all(outcomes %in% names(final_masks))) {
    resolved_final_masks <- setNames(as.character(final_masks[outcomes]), outcomes)
  } else {
    stop("final_masks must be NULL, a single column name, or a uniquely named vector covering every outcome")
  }

  # Validate role libraries and request_risk_ratio.
  if (!is.null(request_risk_ratio)) {
    if (is.logical(request_risk_ratio) && length(request_risk_ratio) == 1L && is.null(names(request_risk_ratio))) {
      .margot_rs_flag(request_risk_ratio, "request_risk_ratio")
      rr_flags <- setNames(rep(request_risk_ratio, length(outcomes)), outcomes)
    } else if (is.logical(request_risk_ratio) && !is.null(names(request_risk_ratio)) &&
               !anyDuplicated(names(request_risk_ratio)) && all(outcomes %in% names(request_risk_ratio))) {
      rr_flags <- setNames(as.logical(request_risk_ratio[outcomes]), outcomes)
      for (nm in outcomes) .margot_rs_flag(rr_flags[[nm]], paste0("request_risk_ratio[", nm, "]"))
    } else {
      stop("request_risk_ratio must be NULL, TRUE/FALSE, or a uniquely named logical vector covering outcomes")
    }
  } else {
    rr_flags <- NULL
  }

  exp_lib <- if (is.null(exposure_library)) .margot_rs_role_library(exposure_preset, NULL, learner_args) else exposure_library
  obs_lib <- if (is.null(observation_library)) .margot_rs_role_library(observation_preset, NULL, learner_args) else observation_library
  s1_lib <- if (is.null(stage_one_library)) .margot_rs_role_library(preset, "continuous", learner_args) else stage_one_library
  term_cont <- if (is.null(outcome_library)) .margot_rs_role_library(preset, "continuous", learner_args) else outcome_library
  term_bin <- if (is.null(outcome_library)) .margot_rs_role_library(preset, "binary", learner_args) else outcome_library
  if (length(learner_args)) {
    active_allowed <- unique(c(
      if (is.null(exposure_library)) .margot_rs_allowed_learner_args(exposure_preset),
      if (is.null(observation_library)) .margot_rs_allowed_learner_args(observation_preset),
      if (is.null(stage_one_library) || is.null(outcome_library)) .margot_rs_allowed_learner_args(preset)
    ))
    unused_args <- setdiff(names(learner_args), active_allowed)
    if (length(unused_args)) {
      warning("learner_args not used by any active preset: ", paste(unused_args, collapse = ", "), call. = FALSE)
    }
  }

  # Validate shared roles and observation masks before endpoint-local preflight checks so shared errors remain fatal.
  if (!all(shared_masks %in% names(work_data))) {
    stop("masks must name the shared R2 through RT columns")
  }
  shared_covs <- unlist(covariates_by_occasion, use.names = FALSE)
  exposure_role_names <- paste0("A", seq_len(waves))
  mask_role_names <- paste0("R", seq_len(waves + 1L))
  if (anyDuplicated(c(exposures, shared_masks, shared_covs)) ||
      any(shared_covs %in% c(exposure_role_names, "Y", mask_role_names,
                             "participant_id", "cluster_id", "baseline_population_weight"))) {
    stop("duplicate roles or reserved covariate names")
  }
  shared_role_cols <- unique(c(exposures, shared_masks, shared_covs))
  shared_obs <- c(list(rep(TRUE, nrow(work_data))), lapply(shared_masks, function(col) {
    v <- work_data[[col]]
    if (!(is.logical(v) || is.numeric(v)) || !is.null(dim(v)) || !all(v %in% c(0, 1))) {
      stop("expected complete 0/1 masks in ", col)
    }
    as.logical(v)
  }))
  for (t in seq_len(waves - 1L)) {
    if (any(shared_obs[[t + 1L]] & !shared_obs[[t]])) stop("observation masks must be monotone")
  }
  last_shared_mask <- shared_obs[[waves]]

  # Isolate endpoint-local validation failures when continue_on_outcome_error = TRUE.
  preflight_failed <- list()
  valid_outcomes <- character()
  for (y in outcomes) {
    fm_col <- resolved_final_masks[[y]]
    err <- tryCatch({
      .margot_rs_validate_outcome_name(y)
      if (y %in% shared_role_cols || fm_col %in% shared_role_cols || identical(y, fm_col)) {
        stop("duplicate roles or reserved covariate names")
      }
      yv <- work_data[[y]]
      if (!is.numeric(yv) || !is.null(dim(yv)) || any(is.infinite(yv) | is.nan(yv))) {
        stop("expected finite numeric values or NA in ", y)
      }
      if (!fm_col %in% names(work_data)) stop("missing final_mask column: ", fm_col)
      fm_raw <- work_data[[fm_col]]
      if (!(is.logical(fm_raw) || is.numeric(fm_raw)) || !is.null(dim(fm_raw)) || !all(fm_raw %in% c(0, 1))) {
        stop("expected complete 0/1 masks in ", fm_col)
      }
      fm <- as.logical(fm_raw)
      if (any(fm & !last_shared_mask)) stop("observation masks must be monotone")
      if (any(!is.na(yv[!fm]))) stop("outcome present on a row with R", waves + 1L, " = 0")
      if (anyNA(yv[fm])) stop("missing reached value in Y")
      if (kinds[[y]] == "binary" && !all(yv[fm] %in% c(0, 1))) {
        stop("observed binary outcomes must be 0 or 1")
      }
      NULL
    }, error = function(e) conditionMessage(e))
    if (!is.null(err)) {
      if (!continue_on_outcome_error) stop(err, call. = FALSE)
      preflight_failed[[y]] <- list(stage = "validation", error = err)
    } else {
      valid_outcomes <- c(valid_outcomes, y)
    }
  }
  if (!length(valid_outcomes)) {
    summary_msg <- vapply(names(preflight_failed), function(nm) {
      paste0(nm, ": ", preflight_failed[[nm]]$error)
    }, character(1L))
    stop("all batch outcomes failed preflight: ", paste(summary_msg, collapse = "; "), call. = FALSE)
  }

  valid_kinds <- kinds[valid_outcomes]
  shared_kind <- if (all(valid_kinds == "binary")) "binary" else "continuous"
  shared_terminal <- if (shared_kind == "binary") term_bin else term_cont
  outcome_specs <- lapply(valid_outcomes, function(y) {
    kind <- kinds[[y]]
    spec <- list(name = y, outcome_kind = kind, outcome = y, final_mask = resolved_final_masks[[y]])
    if (!is.null(rr_flags)) spec$request_risk_ratio <- rr_flags[[y]]
    if (kind != shared_kind) spec$terminal <- if (kind == "binary") term_bin else term_cont
    spec
  })

  out_dir <- margot_rs_assert_external_dir(out_dir, allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- margot_rs_assert_external_dir(checkpoint_dir, allow_in_repo)
  resolved_law_store <- margot_rs_assert_external_dir(
    if (is.null(law_store_dir)) file.path(out_dir, ".law_store") else law_store_dir,
    allow_in_repo
  )

  # Validate distinct canonical per-shift directories and CSV destinations, non-nesting paths, and overwrite guards.
  shift_dirs <- setNames(vapply(shift_names, function(nm) {
    margot_rs_assert_external_dir(file.path(out_dir, nm), allow_in_repo)
  }, character(1L)), shift_names)
  if (anyDuplicated(shift_dirs) || anyDuplicated(tolower(shift_dirs))) {
    stop("shift output directories must resolve to distinct locations")
  }
  shift_table_dirs <- setNames(vapply(shift_names, function(nm) {
    margot_rs_assert_external_dir(file.path(shift_dirs[[nm]], "tables"), allow_in_repo)
  }, character(1L)), shift_names)
  if (anyDuplicated(shift_table_dirs) || anyDuplicated(tolower(shift_table_dirs))) {
    stop("shift tables directories must resolve to distinct locations")
  }
  if (!is.null(checkpoint_dir)) {
    for (nm in shift_names) {
      cp_shift <- margot_rs_assert_external_dir(file.path(checkpoint_dir, nm), allow_in_repo)
      if (.margot_rs_paths_nest(cp_shift, resolved_law_store)) {
        stop("--law-store-dir and --checkpoint-dir must not nest inside each other")
      }
    }
  }
  all_tab_names <- union(.margot_rs_table_names, .margot_rs_positivity_table_names)
  for (nm in shift_names) {
    candidates <- c(
      file.path(shift_dirs[[nm]], c("input.json", "report.json")),
      .margot_rs_table_paths(shift_table_dirs[[nm]], all_tab_names)
    )
    if (any(.margot_rs_link(candidates) | dir.exists(candidates))) {
      stop("output path is not a regular file (symbolic link, directory or special file)")
    }
    existing <- candidates[file.exists(candidates)]
    if (length(existing)) {
      non_regular <- existing[!vapply(existing, .margot_rs_is_regular_file, logical(1L))]
      if (length(non_regular)) {
        stop("output path is not a regular file (symbolic link, directory or special file)")
      }
      if (!overwrite) stop("output exists: ", existing[[1L]])
    }
  }

  cfg <- list(
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    root_seed = seed,
    combiner = combiner,
    trim = trim,
    inference = inference,
    outcome_kind = shared_kind,
    report_detail = report_detail,
    record_timings = TRUE,
    skip_identity_exposure_laws = TRUE,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law,
    exposure = exp_lib,
    observation = obs_lib,
    terminal = shared_terminal,
    stage_one = s1_lib
  )
  if (!is.null(weight_mechanism)) cfg$weight_mechanism <- weight_mechanism
  if (!is.null(nesting_depth_limit)) cfg$nesting_depth_limit <- as.integer(nesting_depth_limit)

  # Normalise all shifts up front into tagged policy objects so plain shift vectors and tagged maps
  # enforce identical positivity and unseen-destination checks, and validate before fitting begins.
  normalized_shifts <- lapply(shifts, .margot_rs_prepare_policy, domain = exposure_domain, waves = waves, tagged = TRUE)
  if (identical(cfg$exposure, list()) &&
      any(!vapply(normalized_shifts, .margot_rs_identity_policy, logical(1L), domain = exposure_domain))) {
    .margot_rs_check_library(cfg$exposure, "exposure", shared_kind)
  }
  base_batch <- margot_rs_prepare_multi_wave_batch_input(
    data = work_data,
    id = id,
    weight = weight,
    exposures = exposures,
    covariates_by_occasion = covariates_by_occasion,
    outcomes = outcome_specs,
    cluster = cluster,
    masks = shared_masks,
    exposure_domain = exposure_domain,
    natural = exposure_domain,
    shift = normalized_shifts[[1L]],
    config = cfg,
    weight_dependencies = weight_dependencies
  )
  if (!is.null(names(base_batch$outcomes))) base_batch$outcomes <- unname(base_batch$outcomes)

  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir)
  }
  if (!dir.exists(resolved_law_store) && !dir.create(resolved_law_store, recursive = TRUE, showWarnings = FALSE) && !dir.exists(resolved_law_store)) {
    stop("cannot create law store directory: ", resolved_law_store)
  }

  fitted <- setNames(vector("list", length(shift_names)), shift_names)
  for (nm in shift_names) {
    cp_shift <- if (is.null(checkpoint_dir)) NULL else file.path(checkpoint_dir, nm)
    batch_input <- base_batch
    batch_input$shift <- normalized_shifts[[nm]]
    batch_res <- .margot_rs_execute_run(
      command = "run-batch",
      input = batch_input,
      out_dir = shift_dirs[[nm]],
      checkpoint_dir = cp_shift,
      threads = threads,
      overwrite = overwrite,
      export_csv = TRUE,
      bin = bin,
      allow_in_repo = allow_in_repo,
      report_detail = report_detail,
      law_store_dir = resolved_law_store,
      continue_on_outcome_error = continue_on_outcome_error,
      preflight_failed = if (length(preflight_failed)) preflight_failed else NULL
    )
    fitted[[nm]] <- batch_res
  }
  if (length(preflight_failed)) {
    warning("margot-rs LMTP workflow skipped endpoint-local preflight failures: ",
            paste(names(preflight_failed), collapse = ", "), call. = FALSE)
  }

  # Verify natural-arm consistency across shifts for outcomes present in multiple shifts.
  if (length(shift_names) > 1L) {
    ref_shift <- fitted[[1L]]
    for (nm in shift_names[-1L]) {
      cur_shift <- fitted[[nm]]
      common <- intersect(names(ref_shift$outcomes), names(cur_shift$outcomes))
      for (y in common) {
        p1 <- ref_shift$outcomes[[y]]$natural$point
        p2 <- cur_shift$outcomes[[y]]$natural$point
        if (!is.null(p1) && !is.null(p2) && abs(p1 - p2) > 1e-10 * max(1, abs(p1))) {
          warning("natural arm estimate differs across shifts for outcome '", y, "' (",
                  shift_names[[1L]], ": ", format(p1, digits = 8L), " vs ", nm, ": ", format(p2, digits = 8L),
                  "); this can occur when shifts skip different identity exposure occasions", call. = FALSE)
        }
      }
    }
  }

  failed_rows <- do.call(rbind, lapply(shift_names, function(nm) {
    fl <- fitted[[nm]]$failed_outcomes
    if (!length(fl)) return(NULL)
    data.frame(
      shift = rep(nm, length(fl)),
      outcome = names(fl),
      stage = vapply(fl, function(e) as.character(e$stage), character(1L)),
      error = vapply(fl, function(e) as.character(e$error), character(1L)),
      stringsAsFactors = FALSE,
      row.names = NULL
    )
  }))
  if (is.null(failed_rows)) {
    failed_rows <- data.frame(shift = character(), outcome = character(), stage = character(),
                              error = character(), stringsAsFactors = FALSE)
  }

  degraded_rows <- .margot_rs_collect_degraded(fitted)
  degraded_nuisance_rows <- .margot_rs_collect_degraded(fitted, field = "degraded_nuisance_laws")
  if (nrow(degraded_rows) > 0L) {
    warning("margot-rs LMTP workflow completed with ", nrow(degraded_rows),
            " degraded exposure law record(s); EIF adapters refuse degraded fits unless allow_degraded = TRUE",
            call. = FALSE)
  }
  if (nrow(degraded_nuisance_rows) > 0L) {
    warning("margot-rs LMTP workflow completed with ", nrow(degraded_nuisance_rows),
            " degraded nuisance law record(s); EIF adapters refuse degraded fits unless allow_degraded = TRUE",
            call. = FALSE)
  }
  res <- structure(
    list(
      shifts = fitted,
      estimates = NULL,
      failed_outcomes = failed_rows,
      degraded_exposure_laws = degraded_rows,
      degraded_nuisance_laws = degraded_nuisance_rows,
      meta = list(
        engine_version = fitted[[1L]]$engine_version,
        waves = waves,
        outcomes = outcomes,
        outcome_kinds = kinds,
        shift_names = shift_names,
        trim = trim,
        seed = seed,
        report_detail = report_detail,
        out_dir = out_dir,
        law_store_dir = resolved_law_store,
        checkpoint_dir = checkpoint_dir
      )
    ),
    class = "margot_rs_lmtp_result"
  )
  res$estimates <- margot_rs_effects(res, allow_partial = TRUE)
  res
}

print.margot_rs_lmtp_result <- function(x, ...) {
  n_shifts <- length(x$shifts)
  n_outcomes <- length(x$meta$outcomes)
  n_failed <- nrow(x$failed_outcomes)
  cat("margot-rs LMTP workflow (", n_shifts, if (n_shifts == 1L) " shift" else " shifts", ", ",
      n_outcomes, if (n_outcomes == 1L) " outcome" else " outcomes",
      if (n_failed > 0L) paste0(", ", n_failed, " failed") else "", ")\n", sep = "")
  cat("Trim ", x$meta$trim, "  detail = ", x$meta$report_detail, "  waves = ", x$meta$waves, "\n", sep = "")
  contrasts <- x$estimates[x$estimates$estimand == "contrast", , drop = FALSE]
  if (nrow(contrasts)) {
    for (i in seq_len(nrow(contrasts))) {
      r <- contrasts[i, ]
      ci <- if (isTRUE(r$interval_available)) {
        badge <- if ("interval_status" %in% names(r) && identical(as.character(r$interval_status), "approximate_binding_trim")) {
          " [approximate_binding_trim]"
        } else {
          ""
        }
        paste0("95% CI [", format(r$ci_low, digits = 5L), ", ", format(r$ci_high, digits = 5L), "]", badge)
      } else {
        paste0("95% CI unavailable: ", r$unavailable_reasons)
      }
      cat("  ", r$shift, " / ", r$outcome, "  diff = ", format(r$point, digits = 5L),
          "  SE ", if (is.na(r$standard_error)) "unavailable" else format(r$standard_error, digits = 5L),
          "  ", ci, "\n", sep = "")
    }
  }
  if (nrow(x$degraded_exposure_laws)) {
    cat("Warning: ", nrow(x$degraded_exposure_laws), " degraded exposure law record(s) across shifts.\n", sep = "")
  }
  if (n_failed > 0L) {
    cat("Failed outcomes (", n_failed, "):\n", sep = "")
    for (i in seq_len(n_failed)) {
      cat("  ", x$failed_outcomes$shift[[i]], " / ", x$failed_outcomes$outcome[[i]],
          " [", x$failed_outcomes$stage[[i]], "]: ", x$failed_outcomes$error[[i]], "\n", sep = "")
    }
  }
  invisible(x)
}

.margot_rs_extract_single_fit <- function(x, outcome = NULL, shift = NULL) {
  is_plain_run <- is.list(x) && !inherits(x, c("margot_rs_batch_result", "margot_rs_lmtp_result")) &&
    ((!is.null(x[["natural"]]) && !is.null(x[["shift"]]) && !is.null(x[["contrast"]])) ||
       (identical(x[["estimation_mode"]], "single_arm") && !is.null(x[["policy"]])))
  if (inherits(x, "margot_rs_result") || is_plain_run) {
    default_shift <- if (identical(x[["estimation_mode"]], "single_arm")) "policy" else "shift"
    return(list(fit = x, outcome = .margot_rs_or(outcome, "outcome"), shift = .margot_rs_or(shift, default_shift)))
  }
  if (inherits(x, "margot_rs_batch_result")) {
    if (is.null(outcome) || !is.character(outcome) || length(outcome) != 1L || !outcome %in% names(x$outcomes)) {
      stop("supply a single valid outcome name from: ", paste(names(x$outcomes), collapse = ", "))
    }
    default_shift <- if (identical(x[["estimation_mode"]], "single_arm")) "policy" else "shift"
    return(list(fit = x$outcomes[[outcome]], outcome = outcome, shift = .margot_rs_or(shift, default_shift)))
  }
  if (inherits(x, "margot_rs_lmtp_result")) {
    if (is.null(shift)) {
      if (length(x$shifts) == 1L) shift <- names(x$shifts)[[1L]] else {
        stop("supply shift from: ", paste(names(x$shifts), collapse = ", "))
      }
    }
    if (!is.character(shift) || length(shift) != 1L || !shift %in% names(x$shifts)) {
      stop("unknown shift '", shift, "'; available: ", paste(names(x$shifts), collapse = ", "))
    }
    batch <- x$shifts[[shift]]
    if (is.null(outcome) || !is.character(outcome) || length(outcome) != 1L || !outcome %in% names(batch$outcomes)) {
      stop("supply a single valid outcome name from: ", paste(names(batch$outcomes), collapse = ", "))
    }
    return(list(fit = batch$outcomes[[outcome]], outcome = outcome, shift = shift))
  }
  stop("expected a margot_rs_result, margot_rs_batch_result, or margot_rs_lmtp_result")
}

.margot_rs_extract_unit_eif <- function(fit, arm = c("shift", "natural", "policy"), cluster = NULL, allow_degraded = FALSE) {
  arm <- match.arg(arm)
  .margot_rs_flag(allow_degraded, "allow_degraded")
  if (length(fit$degraded_exposure_laws) > 0L && !allow_degraded) {
    tasks <- vapply(fit$degraded_exposure_laws, function(d) as.character(d$task), character(1L))
    stop("refusing EIF extraction from fit with degraded exposure law(s): ",
         paste(unique(tasks), collapse = ", "),
         " (set allow_degraded = TRUE to override or fail_on_degraded_exposure_law = TRUE at fit time)")
  }
  if (length(fit$degraded_nuisance_laws) > 0L && !allow_degraded) {
    tasks <- vapply(fit$degraded_nuisance_laws, function(d) as.character(d$task), character(1L))
    stop("refusing EIF extraction from fit with degraded nuisance law(s): ",
         paste(unique(tasks), collapse = ", "),
         " (set allow_degraded = TRUE to override or fail_on_degraded_nuisance_law = TRUE at fit time)")
  }
  if (length(fit$interval_unavailable_reasons) > 0L) {
    stop("cannot extract EIF when causal intervals are unavailable: ",
         paste(unlist(fit$interval_unavailable_reasons), collapse = ", "))
  }
  arm_est <- fit[[arm]]
  if (is.null(arm_est) || is.null(arm_est$standard_error) || !is.finite(arm_est$standard_error)) {
    stop("arm '", arm, "' has no valid standard_error; re-run with inference = 'interval_required'")
  }
  if (length(arm_est$unit_d) > 0L) {
    unit_ids <- names(arm_est$unit_d)
    eif <- as.numeric(unlist(arm_est$unit_d, use.names = FALSE))
    return(list(
      point = as.numeric(arm_est$point),
      se = as.numeric(arm_est$standard_error),
      eif = eif,
      id = as.character(unit_ids),
      weights = rep(1.0, length(eif)),
      representation = "unit_d"
    ))
  }
  if (length(arm_est$participant_d) > 0L) {
    pids <- names(arm_est$participant_d)
    eif <- as.numeric(unlist(arm_est$participant_d, use.names = FALSE))
    if (identical(fit$sampling_unit, "cluster")) {
      if (is.null(cluster)) {
        stop("legacy full report with sampling_unit = 'cluster' and no unit_d requires cluster argument (named vector mapping participant_id -> cluster_id)")
      }
      if (is.null(names(cluster)) || !all(pids %in% names(cluster))) {
        stop("cluster must be a named vector covering every participant_id in participant_d")
      }
      id_vec <- as.character(unname(cluster[pids]))
    } else {
      id_vec <- as.character(pids)
    }
    return(list(
      point = as.numeric(arm_est$point),
      se = as.numeric(arm_est$standard_error),
      eif = eif,
      id = id_vec,
      weights = rep(1.0, length(eif)),
      representation = "participant_d"
    ))
  }
  stop("report contains neither unit_d nor participant_d; re-run with report_detail = 'eif' or 'full'")
}

.margot_rs_fit_signature <- function(fit) {
  arm_eif <- function(arm) {
    if (is.null(arm)) return(NULL)
    if (length(arm[["unit_d"]]) > 0L) arm[["unit_d"]] else arm[["participant_d"]]
  }
  if (identical(fit[["estimation_mode"]], "single_arm")) {
    pol <- fit[["policy"]]
    return(list(
      estimation_mode = "single_arm",
      cohort_digest = fit[["cohort_digest"]],
      fold_digest = fit[["fold_digest"]],
      sampling_unit = fit[["sampling_unit"]],
      trim = fit[["config"]][["trim"]],
      policy_image = fit[["policy_image"]],
      policy_point = if (!is.null(pol)) pol[["point"]] else NULL,
      policy_se = if (!is.null(pol)) pol[["standard_error"]] else NULL,
      policy_eif = arm_eif(pol)
    ))
  }
  nat <- fit[["natural"]]
  shf <- fit[["shift"]]
  con <- fit[["contrast"]]
  list(
    cohort_digest = fit[["cohort_digest"]],
    fold_digest = fit[["fold_digest"]],
    sampling_unit = fit[["sampling_unit"]],
    trim = fit[["config"]][["trim"]],
    policy_images = fit[["policy_images"]],
    natural_point = if (!is.null(nat)) nat[["point"]] else NULL,
    natural_se = if (!is.null(nat)) nat[["standard_error"]] else NULL,
    natural_eif = arm_eif(nat),
    shift_point = if (!is.null(shf)) shf[["point"]] else NULL,
    shift_se = if (!is.null(shf)) shf[["standard_error"]] else NULL,
    shift_eif = arm_eif(shf),
    contrast_point = if (!is.null(con)) con[["point"]] else NULL,
    contrast_se = if (!is.null(con)) con[["standard_error"]] else NULL
  )
}

margot_rs_as_lmtp <- function(x, arm = c("shift", "natural", "policy"), outcome = NULL, shift = NULL,
                              cluster = NULL, verify_se = TRUE, tol = 1e-10,
                              allow_degraded = FALSE) {
  arm_missing <- missing(arm)
  arm <- match.arg(arm)
  .margot_rs_flag(verify_se, "verify_se")
  .margot_rs_flag(allow_degraded, "allow_degraded")
  if (!is.numeric(tol) || length(tol) != 1L || !is.null(dim(tol)) || !is.finite(tol) || tol < 0) {
    stop("tol must be a single finite non-negative number")
  }
  if (!requireNamespace("ife", quietly = TRUE)) {
    stop("Package 'ife' is required for margot_rs_as_lmtp(). Install 'ife' (or use margot_rs_contrast() with no external dependencies).")
  }
  picked <- .margot_rs_extract_single_fit(x, outcome = outcome, shift = shift)
  fit <- picked$fit
  if (arm_missing && identical(fit[["estimation_mode"]], "single_arm")) {
    arm <- "policy"
  }
  extracted <- .margot_rs_extract_unit_eif(fit, arm = arm, cluster = cluster, allow_degraded = allow_degraded)
  if (length(unique(extracted$id)) < 2L) {
    stop("at least two independent units are required for lmtp/ife inference")
  }
  ife_obj <- ife::influence_func_estimate(
    x = extracted$point,
    eif = extracted$eif,
    weights = extracted$weights,
    id = extracted$id,
    critical_value = stats::qnorm(0.975)
  )
  if (verify_se) {
    err <- abs(ife_obj@std_error - extracted$se)
    if (!is.finite(err) || err > tol * max(1, abs(extracted$se))) {
      stop("SE verification failed: ife std_error = ", format(ife_obj@std_error, digits = 12L),
           " vs Rust standard_error = ", format(extracted$se, digits = 12L))
    }
  }
  outcome_kind <- .margot_rs_or(fit$config$outcome_kind, "continuous")
  outcome_type <- if (identical(outcome_kind, "binary")) "binomial" else "continuous"
  shift_label <- if (arm %in% c("natural", "policy")) arm else as.character(picked$shift)
  structure(
    list(
      estimator = "SDR",
      estimate = ife_obj,
      shift = shift_label,
      outcome_type = outcome_type,
      outcome_reg = NULL,
      density_ratios = NULL,
      fits_m = NULL,
      fits_r = NULL
    ),
    class = "lmtp",
    margot_rs = list(
      arm = arm,
      outcome = picked$outcome,
      outcome_kind = outcome_kind,
      shift = shift_label,
      source_shift = as.character(picked$shift),
      fit_signature = .margot_rs_fit_signature(fit),
      cohort_digest = fit$cohort_digest,
      fold_digest = fit$fold_digest,
      sampling_unit = fit$sampling_unit,
      independent_units = fit$independent_units,
      trim = fit$config$trim,
      regularisation_status = fit$regularisation_status,
      interval_status = fit$interval_status,
      trim_binding_warning = isTRUE(fit$trim_binding_warning) ||
        (is.numeric(fit$max_fraction_positive_above_cap) &&
           is.finite(fit$max_fraction_positive_above_cap) &&
           fit$max_fraction_positive_above_cap > 0.01),
      eif_representation = extracted$representation,
      degraded_exposure_laws_count = length(fit$degraded_exposure_laws),
      degraded_nuisance_laws_count = length(fit$degraded_nuisance_laws),
      contrast_point = if (!is.null(fit$contrast)) fit$contrast$point else NULL,
      contrast_se = if (!is.null(fit$contrast)) fit$contrast$standard_error else NULL,
      risk_ratio_unavailable_reasons = if (!is.null(fit$risk_ratio)) as.character(unlist(fit$risk_ratio$interval_unavailable_reasons)) else character(0)
    )
  )
}

.margot_rs_se_from_eif <- function(eif, id) {
  n <- length(eif)
  n_units <- length(unique(id))
  if (n_units < 2L) stop("at least two independent units are required")
  if (n_units == n) {
    return(sqrt(stats::var(eif) / n))
  }
  unit_sums <- tapply(eif, id, sum)
  unit_eif <- as.numeric(unit_sums) * (n_units / n)
  sqrt(stats::var(unit_eif) / n_units)
}

margot_rs_contrast <- function(x, ref = NULL, type = c("additive", "rr"),
                               arm_x = "shift", arm_ref = "natural",
                               outcome = NULL, shift_x = NULL, shift_ref = NULL,
                               conf_level = 0.95, allow_degraded = FALSE) {
  type <- match.arg(type)
  arm_x_missing <- missing(arm_x)
  arm_ref_missing <- missing(arm_ref)
  arm_x <- match.arg(arm_x, c("shift", "natural", "policy"))
  arm_ref <- match.arg(arm_ref, c("shift", "natural", "policy"))
  .margot_rs_flag(allow_degraded, "allow_degraded")
  if (!is.numeric(conf_level) || length(conf_level) != 1L || !is.null(dim(conf_level)) ||
      !is.finite(conf_level) || conf_level <= 0 || conf_level >= 1) {
    stop("conf_level must be a single finite number in (0, 1)")
  }
  z <- stats::qnorm(1 - (1 - conf_level) / 2)

  extract_side <- function(obj, arm, arm_missing, shift_name) {
    if (inherits(obj, "lmtp")) {
      meta <- attr(obj, "margot_rs")
      if (is.null(meta)) stop("lmtp object was not created by margot_rs_as_lmtp()")
      if (isTRUE(meta$degraded_exposure_laws_count > 0L) && !allow_degraded) {
        stop("refusing contrast on lmtp object with degraded exposure laws (set allow_degraded = TRUE to override)")
      }
      if (isTRUE(meta$degraded_nuisance_laws_count > 0L) && !allow_degraded) {
        stop("refusing contrast on lmtp object with degraded nuisance laws (set allow_degraded = TRUE to override)")
      }
      return(list(
        point = as.numeric(obj$estimate@x),
        eif = as.numeric(obj$estimate@eif),
        id = as.character(obj$estimate@id),
        arm = meta$arm,
        outcome = meta$outcome,
        source_shift = meta$source_shift,
        fit_signature = meta$fit_signature,
        cohort_digest = meta$cohort_digest,
        fold_digest = meta$fold_digest,
        sampling_unit = meta$sampling_unit,
        trim = meta$trim,
        interval_status = meta$interval_status,
        trim_binding_warning = isTRUE(meta$trim_binding_warning),
        contrast_point = meta$contrast_point,
        contrast_se = meta$contrast_se,
        rr_unavailable = meta$risk_ratio_unavailable_reasons,
        fit = NULL
      ))
    }
    picked <- .margot_rs_extract_single_fit(obj, outcome = outcome, shift = shift_name)
    if (arm_missing && identical(picked$fit[["estimation_mode"]], "single_arm")) {
      arm <- "policy"
    }
    ex <- .margot_rs_extract_unit_eif(picked$fit, arm = arm, allow_degraded = allow_degraded)
    list(
      point = ex$point,
      eif = ex$eif,
      id = ex$id,
      arm = arm,
      outcome = picked$outcome,
      source_shift = picked$shift,
      fit_signature = .margot_rs_fit_signature(picked$fit),
      cohort_digest = picked$fit$cohort_digest,
      fold_digest = picked$fit$fold_digest,
      sampling_unit = picked$fit$sampling_unit,
      trim = picked$fit$config$trim,
      interval_status = picked$fit$interval_status,
      trim_binding_warning = isTRUE(picked$fit$trim_binding_warning) ||
        (is.numeric(picked$fit$max_fraction_positive_above_cap) &&
           is.finite(picked$fit$max_fraction_positive_above_cap) &&
           picked$fit$max_fraction_positive_above_cap > 0.01),
      contrast_point = if (!is.null(picked$fit$contrast)) picked$fit$contrast$point else NULL,
      contrast_se = if (!is.null(picked$fit$contrast)) picked$fit$contrast$standard_error else NULL,
      rr_unavailable = if (!is.null(picked$fit$risk_ratio)) as.character(unlist(picked$fit$risk_ratio$interval_unavailable_reasons)) else character(0),
      fit = picked$fit
    )
  }

  same_fit_pair <- is.null(ref)
  if (same_fit_pair) {
    if (inherits(x, "lmtp")) stop("supply ref when x is an lmtp object")
    if (!is.null(shift_ref)) {
      stop("supply ref (and arm_ref = 'shift' for shift-vs-shift contrasts) when shift_ref is specified")
    }
    picked_x <- .margot_rs_extract_single_fit(x, outcome = outcome, shift = shift_x)
    if (identical(picked_x$fit[["estimation_mode"]], "single_arm")) {
      stop("single-arm reports have no natural/shift pair; supply ref to compute a contrast")
    }
    if (identical(arm_x, "policy") || identical(arm_ref, "policy")) {
      stop("arm 'policy' requires an explicit ref fit")
    }
    a <- extract_side(x, arm = arm_x, arm_missing = arm_x_missing, shift_name = shift_x)
    b <- extract_side(x, arm = arm_ref, arm_missing = arm_ref_missing, shift_name = shift_x)
  } else {
    a <- extract_side(x, arm = arm_x, arm_missing = arm_x_missing, shift_name = shift_x)
    b <- extract_side(ref, arm = arm_ref, arm_missing = arm_ref_missing, shift_name = shift_ref)
  }

  if (!identical(a$cohort_digest, b$cohort_digest) || !identical(a$fold_digest, b$fold_digest) ||
      !identical(a$sampling_unit, b$sampling_unit) || !identical(a$trim, b$trim)) {
    stop("cannot pair fits from different cohorts, folds, sampling units, or trim settings")
  }
  if (!identical(a$id, b$id)) {
    stop("independent unit IDs do not match between x and ref")
  }

  original_arm_pair <- !is.null(a$arm) && !is.null(b$arm) && !identical(a$arm, b$arm) &&
    (same_fit_pair ||
     (!is.null(a$fit) && !is.null(b$fit) && identical(a$fit, b$fit)) ||
     (!is.null(a$fit_signature) && identical(a$fit_signature, b$fit_signature)))

  con_interval_status <- if (identical(a$interval_status, "approximate_binding_trim") ||
                             identical(b$interval_status, "approximate_binding_trim") ||
                             isTRUE(a$trim_binding_warning) || isTRUE(b$trim_binding_warning)) {
    "approximate_binding_trim"
  } else {
    "nominal"
  }
  if (identical(con_interval_status, "approximate_binding_trim")) {
    warning("contrast involves a fit with binding trim (> 1% of positive weights capped); plug-in EIF intervals hold the empirical cap fixed, may under-cover, and are labelled 'approximate_binding_trim'", call. = FALSE)
  }

  if (type == "additive") {
    if (original_arm_pair && !is.null(a$contrast_point) && !is.null(a$contrast_se) &&
        is.finite(as.numeric(a$contrast_point)) && is.finite(as.numeric(a$contrast_se))) {
      sign <- if (identical(a$arm, "shift") && identical(b$arm, "natural")) 1.0 else -1.0
      est <- sign * as.numeric(a$contrast_point)
      se <- as.numeric(a$contrast_se)
    } else {
      est <- a$point - b$point
      se <- .margot_rs_se_from_eif(a$eif - b$eif, a$id)
    }
    if (!is.finite(est) || !is.finite(se) || se < 0) {
      stop("non-finite additive contrast estimate or standard error")
    }
    lo <- est - z * se
    hi <- est + z * se
    pval <- if (se == 0) {
      if (est == 0) 1.0 else 0.0
    } else {
      2 * stats::pnorm(abs(est) / se, lower.tail = FALSE)
    }
    tab <- data.frame(
      shift = a$point,
      ref = b$point,
      estimate = est,
      std.error = se,
      conf.low = lo,
      conf.high = hi,
      p.value = pval,
      interval_status = con_interval_status,
      stringsAsFactors = FALSE
    )
  } else {
    if (original_arm_pair) {
      rr_reasons <- unique(c(a$rr_unavailable, b$rr_unavailable))
      if (length(rr_reasons) > 0L) {
        .margot_rs_rr_unavailable_error("risk ratio interval unavailable: ", paste(rr_reasons, collapse = ", "))
      }
    }
    if (!is.finite(a$point) || !is.finite(b$point) || a$point <= 0 || b$point <= 0) {
      .margot_rs_rr_unavailable_error("ratio contrast requires strictly positive arm means")
    }
    est <- a$point / b$point
    log_est <- log(a$point) - log(b$point)
    log_eif <- a$eif / a$point - b$eif / b$point
    log_se <- .margot_rs_se_from_eif(log_eif, a$id)
    if (!is.finite(log_est) || !is.finite(log_se) || log_se < 0) {
      .margot_rs_rr_unavailable_error("risk_ratio_interval_out_of_range: non-finite log ratio or standard error")
    }
    lo <- exp(log_est - z * log_se)
    hi <- exp(log_est + z * log_se)
    if (!is.finite(est) || est <= 0 || !is.finite(lo) || !is.finite(hi) || lo <= 0 || hi <= 0) {
      .margot_rs_rr_unavailable_error("risk_ratio_interval_out_of_range: ratio or confidence interval limits are non-positive or non-finite")
    }
    pval <- if (log_se == 0) {
      if (log_est == 0) 1.0 else 0.0
    } else {
      2 * stats::pnorm(abs(log_est) / log_se, lower.tail = FALSE)
    }
    tab <- data.frame(
      shift = a$point,
      ref = b$point,
      estimate = est,
      std.error = log_se,
      conf.low = lo,
      conf.high = hi,
      p.value = pval,
      interval_status = con_interval_status,
      stringsAsFactors = FALSE
    )
  }
  structure(
    list(type = type, null = if (type == "additive") 0 else 1, estimates = tab),
    class = "lmtp_contrast"
  )
}

margot_rs_as_margot_lmtp <- function(x, contrast_scale = c("additive", "rr"),
                                     include_pairwise = FALSE, allow_partial = FALSE,
                                     allow_degraded = FALSE) {
  contrast_scale <- match.arg(contrast_scale)
  .margot_rs_flag(include_pairwise, "include_pairwise")
  .margot_rs_flag(allow_partial, "allow_partial")
  .margot_rs_flag(allow_degraded, "allow_degraded")
  if (inherits(x, "margot_rs_batch_result")) {
    shifts <- list(shift = x)
  } else if (inherits(x, "margot_rs_lmtp_result")) {
    shifts <- x$shifts
  } else {
    stop("expected a margot_rs_lmtp_result or margot_rs_batch_result")
  }
  if (any(vapply(shifts, function(b) identical(b[["estimation_mode"]], "single_arm"), logical(1L)))) {
    stop("margot_rs_as_margot_lmtp() requires paired two-arm batch results; single-arm reports have no natural/shift pair")
  }
  shift_names <- names(shifts)
  if (is.null(shift_names) || any(!nzchar(shift_names)) || anyDuplicated(tolower(shift_names)) ||
      any(tolower(shift_names) %in% c("natural", "null"))) {
    stop("shift names must be case-insensitively unique and cannot be 'natural' or 'null'")
  }
  has_partial <- any(vapply(shifts, function(b) identical(b$status, "partial") || length(b$failed_outcomes) > 0L, logical(1L)))
  if (has_partial && !allow_partial) {
    stop("refusing partial batch without allow_partial = TRUE")
  }
  outcomes <- unique(unlist(lapply(shifts, function(b) names(b$outcomes)), use.names = FALSE))
  has_ife <- requireNamespace("ife", quietly = TRUE)

  models <- setNames(vector("list", length(outcomes)), outcomes)
  contrasts <- setNames(vector("list", length(outcomes)), outcomes)
  individual_tables <- setNames(vector("list", length(outcomes)), outcomes)
  col_label <- if (contrast_scale == "additive") "E[Y(1)]-E[Y(0)]" else "E[Y(1)]/E[Y(0)]"
  combined_tables <- list()
  unavailable_rows <- list()

  put_unique <- function(container, key, value, label) {
    if (key %in% names(container)) {
      stop("duplicate ", label, " key '", key, "' caused by colliding shift names")
    }
    container[[key]] <- value
    container
  }

  make_tab_row <- function(cobj, row_name) {
    est <- cobj$estimates
    df <- data.frame(
      est$estimate, est$std.error, est$conf.low, est$conf.high,
      as.character(.margot_rs_or(est$interval_status, "nominal")),
      check.names = FALSE, stringsAsFactors = FALSE
    )
    colnames(df) <- c(col_label, "standard_error", "2.5 %", "97.5 %", "interval_status")
    rownames(df) <- row_name
    df
  }

  for (y in outcomes) {
    models[[y]] <- list()
    contrasts[[y]] <- list()
    individual_tables[[y]] <- list()
    nat_added <- FALSE
    for (s in shift_names) {
      batch <- shifts[[s]]
      if (!y %in% names(batch$outcomes)) next
      if (has_ife) {
        if (!nat_added) {
          models[[y]] <- put_unique(
            models[[y]], paste0(y, "_null"),
            margot_rs_as_lmtp(batch, arm = "natural", outcome = y, shift = "null", allow_degraded = allow_degraded),
            "model"
          )
          nat_added <- TRUE
        }
        models[[y]] <- put_unique(
          models[[y]], paste0(y, "_", s),
          margot_rs_as_lmtp(batch, arm = "shift", outcome = y, shift = s, allow_degraded = allow_degraded),
          "model"
        )
      }
      cobj <- if (contrast_scale == "rr" && allow_partial) {
        tryCatch(
          margot_rs_contrast(batch, type = contrast_scale, outcome = y, shift_x = s, allow_degraded = allow_degraded),
          margot_rs_rr_unavailable = function(e) {
            msg <- conditionMessage(e)
            unavailable_rows[[length(unavailable_rows) + 1L]] <<- data.frame(
              outcome = y, contrast = paste0(s, "_vs_null"), scale = contrast_scale,
              reason = msg, stringsAsFactors = FALSE
            )
            warning("skipping unavailable ratio contrast for ", s, " / ", y, ": ", msg, call. = FALSE)
            NULL
          }
        )
      } else {
        margot_rs_contrast(batch, type = contrast_scale, outcome = y, shift_x = s, allow_degraded = allow_degraded)
      }
      if (!is.null(cobj)) {
        ckey <- paste0(y, "_", s, "_vs_null")
        contrasts[[y]] <- put_unique(contrasts[[y]], ckey, cobj, "contrast")
        individual_tables[[y]] <- put_unique(individual_tables[[y]], ckey, make_tab_row(cobj, y), "individual table")
      }
    }
    if (include_pairwise && length(shift_names) >= 2L) {
      for (i in seq_len(length(shift_names) - 1L)) {
        for (j in seq.int(i + 1L, length(shift_names))) {
          s1 <- shift_names[[i]]
          s2 <- shift_names[[j]]
          if (!y %in% names(shifts[[s1]]$outcomes) || !y %in% names(shifts[[s2]]$outcomes)) next
          cobj <- if (contrast_scale == "rr" && allow_partial) {
            tryCatch(
              margot_rs_contrast(
                shifts[[s1]]$outcomes[[y]],
                ref = shifts[[s2]]$outcomes[[y]],
                type = contrast_scale,
                arm_x = "shift",
                arm_ref = "shift",
                outcome = y,
                shift_x = s1,
                shift_ref = s2,
                allow_degraded = allow_degraded
              ),
              margot_rs_rr_unavailable = function(e) {
                msg <- conditionMessage(e)
                unavailable_rows[[length(unavailable_rows) + 1L]] <<- data.frame(
                  outcome = y, contrast = paste0(s1, "_vs_", s2), scale = contrast_scale,
                  reason = msg, stringsAsFactors = FALSE
                )
                warning("skipping unavailable pairwise ratio contrast for ", s1, " vs ", s2, " / ", y, ": ", msg, call. = FALSE)
                NULL
              }
            )
          } else {
            margot_rs_contrast(
              shifts[[s1]]$outcomes[[y]],
              ref = shifts[[s2]]$outcomes[[y]],
              type = contrast_scale,
              arm_x = "shift",
              arm_ref = "shift",
              outcome = y,
              shift_x = s1,
              shift_ref = s2,
              allow_degraded = allow_degraded
            )
          }
          if (!is.null(cobj)) {
            ckey <- paste0(y, "_", s1, "_vs_", y, "_", s2)
            contrasts[[y]] <- put_unique(contrasts[[y]], ckey, cobj, "contrast")
            individual_tables[[y]] <- put_unique(individual_tables[[y]], ckey, make_tab_row(cobj, y), "individual table")
          }
        }
      }
    }
  }

  expected_keys <- list()
  for (s in shift_names) {
    ckeys <- setNames(paste0(outcomes, "_", s, "_vs_null"), outcomes)
    rows <- lapply(outcomes, function(y) individual_tables[[y]][[ckeys[[y]]]])
    keep_idx <- !vapply(rows, is.null, logical(1L))
    if (any(keep_idx)) {
      cname <- paste0("combined_outcomes_", s, "_vs_null")
      combined_tables <- put_unique(combined_tables, cname, do.call(rbind, rows[keep_idx]), "combined table")
      expected_keys[[cname]] <- ckeys[keep_idx]
    }
  }
  if (include_pairwise && length(shift_names) >= 2L) {
    for (i in seq_len(length(shift_names) - 1L)) {
      for (j in seq.int(i + 1L, length(shift_names))) {
        s1 <- shift_names[[i]]
        s2 <- shift_names[[j]]
        ckeys <- setNames(paste0(outcomes, "_", s1, "_vs_", outcomes, "_", s2), outcomes)
        rows <- lapply(outcomes, function(y) individual_tables[[y]][[ckeys[[y]]]])
        keep_idx <- !vapply(rows, is.null, logical(1L))
        if (any(keep_idx)) {
          cname <- paste0("combined_outcomes_", s1, "_vs_", s2)
          combined_tables <- put_unique(combined_tables, cname, do.call(rbind, rows[keep_idx]), "combined table")
          expected_keys[[cname]] <- ckeys[keep_idx]
        }
      }
    }
  }

  # Verify every combined_tables key resolves uniquely to its exact source contrast under margot_lmtp_effects() lookup rules.
  for (cname in names(combined_tables)) {
    k <- sub("^combined_outcomes_", "", cname)
    parts <- strsplit(k, "_vs_", fixed = TRUE)[[1L]]
    for (o in rownames(combined_tables[[cname]])) {
      cand_keys <- paste0(o, "_", k)
      if (length(parts) >= 2L) {
        for (split_i in seq_len(length(parts) - 1L)) {
          cand_keys <- c(
            cand_keys,
            paste0(o, "_", paste(parts[seq_len(split_i)], collapse = "_vs_"),
                   "_vs_", o, "_", paste(parts[-seq_len(split_i)], collapse = "_vs_"))
          )
        }
      }
      matched <- intersect(unique(cand_keys), names(contrasts[[o]]))
      expected <- expected_keys[[cname]][[o]]
      if (length(matched) != 1L || !identical(matched[[1L]], expected)) {
        stop("ambiguous margot contrast lookup for '", k, "' and outcome '", o,
             "' (expected: ", expected, "; matches: ", paste(matched, collapse = ", "), ")")
      }
    }
  }

  unavailable_df <- if (length(unavailable_rows)) {
    do.call(rbind, unavailable_rows)
  } else {
    data.frame(outcome = character(), contrast = character(), scale = character(),
               reason = character(), stringsAsFactors = FALSE)
  }
  structure(
    list(
      models = if (has_ife) models else NULL,
      contrasts = contrasts,
      individual_tables = individual_tables,
      combined_tables = combined_tables
    ),
    unavailable_contrasts = unavailable_df
  )
}

.margot_rs_collect_degraded <- function(shifts_list, field = "degraded_exposure_laws") {
  rows <- list()
  for (s in names(shifts_list)) {
    obj <- shifts_list[[s]]
    if (inherits(obj, "margot_rs_batch_result")) {
      for (y in names(obj$outcomes)) {
        deg <- obj$outcomes[[y]][[field]]
        for (item in deg) {
          rows[[length(rows) + 1L]] <- data.frame(
            shift = s,
            outcome = y,
            task = as.character(item$task),
            failed_candidates = paste(unlist(item$failed_candidates), collapse = ", "),
            failure_reasons = paste(unlist(item$failure_reasons), collapse = ", "),
            surviving_candidates = paste(unlist(item$surviving_candidates), collapse = ", "),
            stringsAsFactors = FALSE
          )
        }
      }
    } else if (inherits(obj, "margot_rs_result")) {
      for (item in obj[[field]]) {
        rows[[length(rows) + 1L]] <- data.frame(
          shift = s,
          outcome = "outcome",
          task = as.character(item$task),
          failed_candidates = paste(unlist(item$failed_candidates), collapse = ", "),
          failure_reasons = paste(unlist(item$failure_reasons), collapse = ", "),
          surviving_candidates = paste(unlist(item$surviving_candidates), collapse = ", "),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  if (!length(rows)) {
    return(data.frame(shift = character(), outcome = character(), task = character(),
                      failed_candidates = character(), failure_reasons = character(),
                      surviving_candidates = character(), stringsAsFactors = FALSE))
  }
  do.call(rbind, rows)
}

.margot_rs_effects_from_tables <- function(est, shift_name, degraded_counts, degraded_nuisance_counts = integer(0),
                                           trim_binding_outcomes = character(0)) {
  if (!"outcome" %in% names(est)) est$outcome <- "outcome"
  # Join log_standard_error from log_risk_ratio / log_mean_ratio onto ratio rows.
  log_rows <- est[est$estimand %in% c("log_risk_ratio", "log_mean_ratio"), , drop = FALSE]
  keep <- est[!est$estimand %in% c("log_risk_ratio", "log_mean_ratio"), , drop = FALSE]
  if (nrow(log_rows)) {
    for (i in seq_len(nrow(keep))) {
      if (keep$estimand[[i]] %in% c("risk_ratio", "mean_ratio")) {
        target <- paste0("log_", keep$estimand[[i]])
        idx <- which(log_rows$outcome == keep$outcome[[i]] & log_rows$estimand == target)
        if (length(idx) == 1L) keep$standard_error[[i]] <- log_rows$standard_error[[idx]]
      }
    }
  }
  pval <- rep(NA_real_, nrow(keep))
  for (i in seq_len(nrow(keep))) {
    if (!isTRUE(keep$interval_available[[i]]) || is.na(keep$standard_error[[i]]) || keep$standard_error[[i]] <= 0) next
    if (keep$estimand[[i]] == "contrast") {
      pval[[i]] <- 2 * stats::pnorm(abs(keep$point[[i]]) / keep$standard_error[[i]], lower.tail = FALSE)
    } else if (keep$estimand[[i]] %in% c("risk_ratio", "mean_ratio") && is.finite(keep$point[[i]]) && keep$point[[i]] > 0) {
      pval[[i]] <- 2 * stats::pnorm(abs(log(keep$point[[i]])) / keep$standard_error[[i]], lower.tail = FALSE)
    }
  }
  deg_n <- vapply(keep$outcome, function(y) {
    if (y %in% names(degraded_counts)) degraded_counts[[y]] else 0L
  }, integer(1L))
  deg_nuis_n <- vapply(keep$outcome, function(y) {
    if (y %in% names(degraded_nuisance_counts)) degraded_nuisance_counts[[y]] else 0L
  }, integer(1L))
  avail <- as.logical(keep$interval_available)
  int_status <- if ("interval_status" %in% names(keep) && !all(is.na(keep$interval_status))) {
    raw_st <- as.character(keep$interval_status)
    fallback_st <- ifelse(is.na(avail) | !avail, "unavailable",
                          ifelse(as.character(keep$outcome) %in% trim_binding_outcomes,
                                 "approximate_binding_trim", "nominal"))
    ifelse(is.na(raw_st) | !nzchar(raw_st), fallback_st, raw_st)
  } else {
    ifelse(is.na(avail) | !avail, "unavailable",
           ifelse(as.character(keep$outcome) %in% trim_binding_outcomes,
                  "approximate_binding_trim", "nominal"))
  }
  data.frame(
    shift = rep(shift_name, nrow(keep)),
    outcome = as.character(keep$outcome),
    estimand = as.character(keep$estimand),
    scale = as.character(keep$scale),
    point = as.numeric(keep$point),
    standard_error = as.numeric(keep$standard_error),
    ci_low = as.numeric(keep$ci_low),
    ci_high = as.numeric(keep$ci_high),
    p_value = pval,
    interval_available = avail,
    interval_status = as.character(int_status),
    unavailable_reasons = as.character(keep$unavailable_reasons),
    trim = if ("trim" %in% names(keep)) as.numeric(keep$trim) else NA_real_,
    regularisation_status = if ("regularisation_status" %in% names(keep)) as.character(keep$regularisation_status) else NA_character_,
    degraded_exposure_laws = deg_n,
    degraded_nuisance_laws = deg_nuis_n,
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

.margot_rs_binding_trim_outcomes <- function(outcomes_list) {
  nms <- names(outcomes_list)
  if (is.null(nms)) nms <- rep("outcome", length(outcomes_list))
  keep <- vapply(outcomes_list, function(o) {
    f <- as.numeric(.margot_rs_or(o$max_fraction_positive_above_cap, NA_real_))
    isTRUE(o$trim_binding_warning) || (is.finite(f) && f > 0.01)
  }, logical(1L))
  nms[keep]
}

.margot_rs_warn_binding_trim <- function(label, outcomes_list) {
  max_cap <- suppressWarnings(max(vapply(outcomes_list, function(o) {
    as.numeric(.margot_rs_or(o$max_fraction_positive_above_cap, NA_real_))
  }, numeric(1L)), na.rm = TRUE))
  if (is.finite(max_cap) && max_cap > 0.01) {
    warning(sprintf("%s: max arm-occasion cell capped %.1f%% of positive weights (trim binding > 1%%); plug-in EIF intervals hold the empirical cap fixed, may under-cover, and are labelled 'approximate_binding_trim'", label, 100 * max_cap), call. = FALSE)
  }
}

.margot_rs_object_tables <- function(obj) {
  cached <- attr(obj, "margot_rs_tables")
  if (!is.null(cached)) return(cached)
  margot_rs_read_tables(obj)
}

margot_rs_effects <- function(x, estimand = NULL, allow_partial = FALSE) {
  .margot_rs_flag(allow_partial, "allow_partial")
  if (inherits(x, "margot_rs_lmtp_result")) {
    if (nrow(x$failed_outcomes) > 0L && !allow_partial) {
      stop("refusing partial LMTP result without allow_partial = TRUE")
    }
    parts <- lapply(names(x$shifts), function(s) {
      batch <- x$shifts[[s]]
      deg <- setNames(vapply(names(batch$outcomes), function(y) length(batch$outcomes[[y]]$degraded_exposure_laws), integer(1L)),
                      names(batch$outcomes))
      deg_n <- setNames(vapply(names(batch$outcomes), function(y) length(batch$outcomes[[y]]$degraded_nuisance_laws), integer(1L)),
                        names(batch$outcomes))
      trim_bind <- .margot_rs_binding_trim_outcomes(batch$outcomes)
      .margot_rs_effects_from_tables(.margot_rs_object_tables(batch)$estimates, s, deg, deg_n, trim_bind)
    })
    out <- do.call(rbind, parts)
    for (s in names(x$shifts)) {
      .margot_rs_warn_binding_trim(sprintf("shift '%s'", s), x$shifts[[s]]$outcomes)
    }
  } else if (inherits(x, "margot_rs_batch_result")) {
    if ((identical(x$status, "partial") || length(x$failed_outcomes) > 0L) && !allow_partial) {
      stop("refusing partial batch without allow_partial = TRUE")
    }
    deg <- setNames(vapply(names(x$outcomes), function(y) length(x$outcomes[[y]]$degraded_exposure_laws), integer(1L)),
                    names(x$outcomes))
    deg_n <- setNames(vapply(names(x$outcomes), function(y) length(x$outcomes[[y]]$degraded_nuisance_laws), integer(1L)),
                      names(x$outcomes))
    trim_bind <- .margot_rs_binding_trim_outcomes(x$outcomes)
    shift_label <- if (identical(x[["estimation_mode"]], "single_arm")) "policy" else "shift"
    out <- .margot_rs_effects_from_tables(.margot_rs_object_tables(x)$estimates, shift_label, deg, deg_n, trim_bind)
    .margot_rs_warn_binding_trim("batch", x$outcomes)
  } else if (inherits(x, "margot_rs_result")) {
    deg <- c(outcome = length(x$degraded_exposure_laws))
    deg_n <- c(outcome = length(x$degraded_nuisance_laws))
    trim_bind <- .margot_rs_binding_trim_outcomes(list(outcome = x))
    shift_label <- if (identical(x[["estimation_mode"]], "single_arm")) "policy" else "shift"
    out <- .margot_rs_effects_from_tables(.margot_rs_object_tables(x)$estimates, shift_label, deg, deg_n, trim_bind)
    .margot_rs_warn_binding_trim("run", list(outcome = x))
  } else if (is.character(x) && length(x) == 1L && dir.exists(x)) {
    report_path <- file.path(x, "report.json")
    deg <- integer(0)
    deg_n <- integer(0)
    trim_bind <- character(0)
    shift_label <- "shift"
    if (file_test("-f", report_path)) {
      rep <- .margot_rs_read_report(report_path)
      if (identical(rep[["estimation_mode"]], "single_arm")) shift_label <- "policy"
      if ((identical(rep$status, "partial") || length(rep$failed_outcomes) > 0L) && !allow_partial) {
        stop("refusing partial batch without allow_partial = TRUE")
      }
      if (!is.null(rep$outcomes)) {
        deg <- setNames(vapply(names(rep$outcomes), function(y) length(rep$outcomes[[y]]$degraded_exposure_laws), integer(1L)),
                        names(rep$outcomes))
        deg_n <- setNames(vapply(names(rep$outcomes), function(y) length(rep$outcomes[[y]]$degraded_nuisance_laws), integer(1L)),
                          names(rep$outcomes))
        trim_bind <- .margot_rs_binding_trim_outcomes(rep$outcomes)
        .margot_rs_warn_binding_trim("batch", rep$outcomes)
      } else {
        deg <- c(outcome = length(rep$degraded_exposure_laws))
        deg_n <- c(outcome = length(rep$degraded_nuisance_laws))
        trim_bind <- .margot_rs_binding_trim_outcomes(list(outcome = rep))
        .margot_rs_warn_binding_trim("run", list(outcome = rep))
      }
    }
    tabs_est <- margot_rs_read_tables(x)$estimates
    if (shift_label == "shift" && nrow(tabs_est) && all(tabs_est$estimand == "policy")) {
      shift_label <- "policy"
    }
    out <- .margot_rs_effects_from_tables(tabs_est, shift_label, deg, deg_n, trim_bind)
  } else {
    stop("expected a margot_rs_result, margot_rs_batch_result, margot_rs_lmtp_result, or output directory")
  }
  if (!is.null(estimand)) {
    if (!is.character(estimand) || !length(estimand)) stop("estimand must be a character vector")
    out <- out[out$estimand %in% estimand, , drop = FALSE]
    rownames(out) <- NULL
  }
  out
}

margot_rs_diagnostics <- function(x) {
  if (inherits(x, "margot_rs_lmtp_result")) {
    shifts <- x$shifts
  } else if (inherits(x, c("margot_rs_batch_result", "margot_rs_result"))) {
    s_label <- if (identical(x[["estimation_mode"]], "single_arm")) "policy" else "shift"
    shifts <- setNames(list(x), s_label)
  } else if (is.character(x) && length(x) == 1L && dir.exists(x)) {
    tabs <- margot_rs_read_tables(x)
    report_path <- file.path(x, "report.json")
    rep <- if (file_test("-f", report_path)) .margot_rs_read_report(report_path) else NULL
    obj <- if (!is.null(rep)) {
      cls <- if (!is.null(rep$outcomes)) "margot_rs_batch_result" else "margot_rs_result"
      structure(rep, class = cls, margot_rs_tables = tabs)
    } else {
      structure(list(), class = "margot_rs_result", margot_rs_tables = tabs)
    }
    s_label <- if (identical(obj[["estimation_mode"]], "single_arm") ||
                     (nrow(tabs$estimates) && all(tabs$estimates$estimand == "policy"))) {
      "policy"
    } else {
      "shift"
    }
    shifts <- setNames(list(obj), s_label)
  } else {
    stop("expected a margot_rs_result, margot_rs_batch_result, margot_rs_lmtp_result, or output directory")
  }

  support_parts <- list()
  learner_parts <- list()
  summary_parts <- list()
  for (s in names(shifts)) {
    obj <- shifts[[s]]
    tabs <- .margot_rs_object_tables(obj)
    sup <- tabs$support
    est <- tabs$estimates
    lrn <- tabs$learning
    if (!"outcome" %in% names(sup)) sup$outcome <- "outcome"
    if (!"outcome" %in% names(est)) est$outcome <- "outcome"
    if (!"outcome" %in% names(lrn)) lrn$outcome <- "outcome"
    sup$shift <- s
    # Pull arm/contrast concentration & untrimmed correction shift metrics from estimates.csv.
    est_arm <- est[est$estimand %in% c("natural", "shift", "policy"),
                   intersect(c("outcome", "estimand", "max_cumulative_weight_unweighted",
                               "max_cumulative_weight_weighted", "untrimmed_correction_shift",
                               "untrimmed_correction_shift_se"), names(est)),
                   drop = FALSE]
    est_con <- est[est$estimand == "contrast",
                   intersect(c("outcome", "top_1pct_contrast_variance_share"), names(est)),
                   drop = FALSE]
    if (nrow(est_arm)) {
      names(est_arm)[names(est_arm) == "estimand"] <- "arm"
      sup <- merge(sup, est_arm, by = c("outcome", "arm"), all.x = TRUE, sort = FALSE)
    }
    if (nrow(est_con)) {
      sup <- merge(sup, est_con, by = "outcome", all.x = TRUE, sort = FALSE)
    }
    support_parts[[length(support_parts) + 1L]] <- sup

    if (nrow(lrn)) {
      # Deduplicate shared exposure and pre-terminal observation records across outcomes in a batch.
      waves <- max(sup$occasion, na.rm = TRUE)
      is_shared_role <- grepl("(^|/)g(/[0-9]+|[0-9]+)$", lrn$role) |
        (grepl("(^|/)q(/[0-9]+|[0-9]+)$", lrn$role) &
           !grepl(paste0("(^|/)q(/", waves, "|", waves, ")$"), lrn$role))
      lrn$scope <- ifelse(is_shared_role, "shared", "outcome")
      if (any(is_shared_role)) {
        shared_df <- lrn[is_shared_role, , drop = FALSE]
        dedup_key <- paste(shared_df$role, shared_df$fold, shared_df$candidate, sep = "\r")
        shared_df <- shared_df[!duplicated(dedup_key), , drop = FALSE]
        lrn <- rbind(shared_df, lrn[!is_shared_role, , drop = FALSE])
      }
      groups <- split(lrn, list(lrn$role, lrn$scope, lrn$candidate), drop = TRUE)
      learner_parts[[length(learner_parts) + 1L]] <- do.call(rbind, lapply(groups, function(g) {
        data.frame(
          shift = s,
          role = g$role[[1L]],
          scope = g$scope[[1L]],
          candidate = g$candidate[[1L]],
          n_fits = nrow(g),
          mean_weight = mean(g$weight, na.rm = TRUE),
          min_weight = min(g$weight, na.rm = TRUE),
          max_weight = max(g$weight, na.rm = TRUE),
          n_failed = sum(.margot_rs_is_true_vec(g$failed)),
          stringsAsFactors = FALSE
        )
      }))
    }

    shift_failed_cands_dedup <- if (nrow(lrn)) sum(.margot_rs_is_true_vec(lrn$failed)) else NA_integer_
    outcomes_list <- if (inherits(obj, "margot_rs_batch_result") && length(obj$outcomes)) obj$outcomes else list(outcome = obj)
    first_outcome <- outcomes_list[[1L]]
    outcome_names <- names(outcomes_list)
    if (is.null(outcome_names)) outcome_names <- rep("outcome", length(outcomes_list))
    exp_probs <- vapply(outcomes_list, function(o) as.numeric(.margot_rs_or(o$min_exposure_prob, NA_real_)), numeric(1L))
    dest_probs <- vapply(outcomes_list, function(o) as.numeric(.margot_rs_or(o$min_policy_destination_prob, NA_real_)), numeric(1L))
    obs_probs <- vapply(outcomes_list, function(o) as.numeric(.margot_rs_or(o$min_observation_prob, NA_real_)), numeric(1L))
    cap_fracs <- vapply(outcomes_list, function(o) as.numeric(.margot_rs_or(o$max_fraction_positive_above_cap, NA_real_)), numeric(1L))
    failed_cands <- vapply(outcomes_list, function(o) as.integer(.margot_rs_or(o$failed_candidate_count, 0L)), integer(1L))
    comb_fallbacks <- vapply(outcomes_list, function(o) as.integer(.margot_rs_or(o$combiner_fallback_count, 0L)), integer(1L))
    shared_cb_fb <- if (inherits(obj, "margot_rs_batch_result") && is.list(obj$shared_learning) && length(obj$shared_learning)) {
      sum(vapply(obj$shared_learning, function(r) isTRUE(r$combination$combiner_fallback), logical(1L)))
    } else {
      0L
    }
    comb_fallback_total <- max(0L, as.integer(sum(comb_fallbacks, na.rm = TRUE) - max(0L, length(outcomes_list) - 1L) * shared_cb_fb))
    skipped_oversized <- as.integer(.margot_rs_or(
      obj$batch_timings$skipped_oversized_saves,
      .margot_rs_or(
        obj$batch_timings$law_recovery$skipped_oversized_saves,
        .margot_rs_or(
          first_outcome$timings$skipped_oversized_saves,
          .margot_rs_or(first_outcome$timings$law_recovery$skipped_oversized_saves, 0L)
        )
      )
    ))
    min_exp_idx <- if (any(is.finite(exp_probs))) which.min(exp_probs) else NA_integer_
    min_dest_idx <- if (any(is.finite(dest_probs))) which.min(dest_probs) else NA_integer_
    min_obs_idx <- if (any(is.finite(obs_probs))) which.min(obs_probs) else NA_integer_
    max_cap_val <- if (any(is.finite(cap_fracs))) max(cap_fracs, na.rm = TRUE) else NA_real_
    failed_cand_total <- if (!is.na(shift_failed_cands_dedup)) as.integer(shift_failed_cands_dedup) else sum(failed_cands, na.rm = TRUE)
    summary_parts[[length(summary_parts) + 1L]] <- data.frame(
      shift = s,
      status = as.character(.margot_rs_or(obj$status, "completed")),
      trim = as.numeric(.margot_rs_or(.margot_rs_or(obj[["trim"]], first_outcome[["config"]][["trim"]]), NA_real_)),
      regularisation_status = as.character(.margot_rs_or(.margot_rs_or(obj$regularisation_status, first_outcome$regularisation_status), NA_character_)),
      nesting_mode = as.character(.margot_rs_or(first_outcome$nesting_mode, NA_character_)),
      requested_nesting_depth = as.integer(.margot_rs_or(first_outcome$requested_nesting_depth, NA_integer_)),
      effective_nesting_depth = as.integer(.margot_rs_or(first_outcome$effective_nesting_depth, NA_integer_)),
      chain_bound = as.integer(.margot_rs_or(first_outcome$chain_bound, NA_integer_)),
      min_exposure_prob = if (!is.na(min_exp_idx)) exp_probs[[min_exp_idx]] else NA_real_,
      min_exposure_prob_outcome = if (!is.na(min_exp_idx)) outcome_names[[min_exp_idx]] else NA_character_,
      min_policy_destination_prob = if (!is.na(min_dest_idx)) dest_probs[[min_dest_idx]] else NA_real_,
      min_policy_destination_prob_outcome = if (!is.na(min_dest_idx)) outcome_names[[min_dest_idx]] else NA_character_,
      min_observation_prob = if (!is.na(min_obs_idx)) obs_probs[[min_obs_idx]] else NA_real_,
      min_observation_prob_outcome = if (!is.na(min_obs_idx)) outcome_names[[min_obs_idx]] else NA_character_,
      max_fraction_positive_above_cap = max_cap_val,
      trim_binding_warning = is.finite(max_cap_val) && max_cap_val > 0.01,
      failed_candidate_count = failed_cand_total,
      combiner_fallback_count = comb_fallback_total,
      skipped_oversized_saves = skipped_oversized,
      nuisance_audit_performed = all(vapply(outcomes_list, function(o) isTRUE(o$nuisance_audit_performed), logical(1L))),
      completed_outcomes = if (inherits(obj, "margot_rs_batch_result")) length(obj$outcomes) else 1L,
      failed_outcomes = if (inherits(obj, "margot_rs_batch_result")) length(obj$failed_outcomes) else 0L,
      stringsAsFactors = FALSE
    )
  }

  learners_df <- if (length(learner_parts)) do.call(rbind, learner_parts) else {
    data.frame(shift = character(), role = character(), scope = character(), candidate = character(),
               n_fits = integer(), mean_weight = numeric(), min_weight = numeric(),
               max_weight = numeric(), n_failed = integer(), stringsAsFactors = FALSE)
  }
  rownames(learners_df) <- NULL
  support_df <- do.call(rbind, support_parts)
  rownames(support_df) <- NULL
  summary_df <- do.call(rbind, summary_parts)
  rownames(summary_df) <- NULL
  list(
    summary = summary_df,
    support = support_df,
    learners = learners_df,
    degraded = .margot_rs_collect_degraded(shifts, field = "degraded_exposure_laws"),
    degraded_nuisance = .margot_rs_collect_degraded(shifts, field = "degraded_nuisance_laws")
  )
}
