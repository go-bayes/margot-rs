# high-level LMTP workflows: positivity, paired estimation, and single-arm policy means

.margotrs_empty_failed_df <- function() {
  data.frame(
    policy = character(), outcome = character(), stage = character(),
    error = character(), degraded_tasks = character(),
    stringsAsFactors = FALSE
  )
}

.margotrs_empty_degraded_df <- function() {
  data.frame(
    policy = character(), outcome = character(), task = character(),
    failed_candidates = character(), failure_reasons = character(),
    surviving_candidates = character(),
    stringsAsFactors = FALSE
  )
}

.margotrs_collect_degraded_df <- function(policy_summaries, field = "degraded_exposure_laws") {
  rows <- list()
  for (p in names(policy_summaries)) {
    rep <- policy_summaries[[p]]
    outcomes <- if (!is.null(rep$outcomes) && is.list(rep$outcomes)) rep$outcomes else list(outcome = rep)
    for (y in names(outcomes)) {
      deg <- outcomes[[y]][[field]]
      if (!length(deg)) next
      for (item in deg) {
        rows[[length(rows) + 1L]] <- data.frame(
          policy = p,
          outcome = y,
          task = as.character(.margotrs_or(item$task, "")),
          failed_candidates = paste(unlist(item$failed_candidates), collapse = ", "),
          failure_reasons = paste(unlist(item$failure_reasons), collapse = "; "),
          surviving_candidates = paste(unlist(item$surviving_candidates), collapse = ", "),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  if (!length(rows)) return(.margotrs_empty_degraded_df())
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

.margotrs_collect_failed_df <- function(policy_summaries) {
  rows <- list()
  for (p in names(policy_summaries)) {
    fl <- policy_summaries[[p]]$failed_outcomes
    if (!length(fl)) next
    for (y in names(fl)) {
      entry <- fl[[y]]
      deg_tasks <- if (length(entry$degraded_laws)) {
        paste(vapply(entry$degraded_laws, function(d) as.character(.margotrs_or(d$task, "")), character(1L)), collapse = ", ")
      } else {
        ""
      }
      rows[[length(rows) + 1L]] <- data.frame(
        policy = p,
        outcome = y,
        stage = as.character(.margotrs_or(entry$stage, "")),
        error = as.character(.margotrs_or(entry$error, "")),
        degraded_tasks = deg_tasks,
        stringsAsFactors = FALSE
      )
    }
  }
  if (!length(rows)) return(.margotrs_empty_failed_df())
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

# build unified 23-column tidy estimates table from inspect summaries + exported CSVs
.margotrs_build_estimates_df <- function(policy_runs, estimation_mode, reference_name,
                                         outcome_kinds, independent_units) {
  parts <- list()
  seen_ref_outcomes <- character()
  ref_arm_points <- list()

  for (p in names(policy_runs)) {
    run <- policy_runs[[p]]
    est <- run$tables$estimates
    rep <- run$summary
    outcomes_map <- if (!is.null(rep$outcomes) && is.list(rep$outcomes)) rep$outcomes else list(outcome = rep)
    if (!"outcome" %in% names(est)) est$outcome <- names(outcomes_map)[[1L]]

    deg_exp <- setNames(vapply(names(outcomes_map), function(y) length(outcomes_map[[y]]$degraded_exposure_laws), integer(1L)),
                        names(outcomes_map))
    deg_nuis <- setNames(vapply(names(outcomes_map), function(y) length(outcomes_map[[y]]$degraded_nuisance_laws), integer(1L)),
                         names(outcomes_map))
    trim_bind <- names(outcomes_map)[vapply(outcomes_map, function(o) {
      f <- as.numeric(.margotrs_or(o$max_fraction_positive_above_cap, NA_real_))
      isTRUE(o$trim_binding_warning) || (is.finite(f) && f > 0.01)
    }, logical(1L))]

    # index log_risk_ratio / log_mean_ratio SEs and arm points by outcome
    log_rows <- est[est$estimand %in% c("log_risk_ratio", "log_mean_ratio"), , drop = FALSE]
    keep <- est[!est$estimand %in% c("log_risk_ratio", "log_mean_ratio"), , drop = FALSE]
    if (!nrow(keep)) next

    nat_pts <- setNames(rep(NA_real_, length(outcomes_map)), names(outcomes_map))
    shf_pts <- setNames(rep(NA_real_, length(outcomes_map)), names(outcomes_map))
    for (i in seq_len(nrow(keep))) {
      y <- as.character(keep$outcome[[i]])
      e <- as.character(keep$estimand[[i]])
      if (e == "natural") nat_pts[[y]] <- as.numeric(keep$point[[i]])
      if (e %in% c("shift", "policy")) shf_pts[[y]] <- as.numeric(keep$point[[i]])
    }

    row_list <- list()
    for (i in seq_len(nrow(keep))) {
      y <- as.character(keep$outcome[[i]])
      raw_e <- as.character(keep$estimand[[i]])
      # deduplicate reference arm policy_mean across multiple policies in a paired fit
      if (identical(estimation_mode, "paired") && raw_e == "natural") {
        if (y %in% seen_ref_outcomes) {
          prev_pt <- ref_arm_points[[y]]
          cur_pt <- as.numeric(keep$point[[i]])
          if (is.finite(prev_pt) && is.finite(cur_pt) && abs(cur_pt - prev_pt) > 1e-10 * max(1, abs(prev_pt))) {
            warning("reference arm estimate differs across policies for outcome '", y, "' (",
                    format(prev_pt, digits = 8L), " vs ", format(cur_pt, digits = 8L),
                    " in policy '", p, "'); each contrast row preserves its own reference_point", call. = FALSE)
          }
          next
        }
        seen_ref_outcomes <- c(seen_ref_outcomes, y)
        ref_arm_points[[y]] <- as.numeric(keep$point[[i]])
      }

      okind <- if (!is.null(outcome_kinds) && y %in% names(outcome_kinds)) {
        as.character(outcome_kinds[[y]])
      } else if (as.character(keep$scale[[i]]) %in% c("risk", "risk_difference") || raw_e == "risk_ratio") {
        "binary"
      } else {
        "continuous"
      }
      avail <- isTRUE(as.logical(keep$interval_available[[i]]))
      raw_st <- if ("interval_status" %in% names(keep)) as.character(keep$interval_status[[i]]) else NA_character_
      int_status <- if (!is.na(raw_st) && nzchar(raw_st)) {
        raw_st
      } else if (!avail) {
        "unavailable"
      } else if (y %in% trim_bind) {
        "approximate_binding_trim"
      } else {
        "nominal"
      }
      unavail_r <- as.character(keep$unavailable_reasons[[i]])
      if (!is.na(unavail_r) && !nzchar(unavail_r)) unavail_r <- NA_character_

      pt <- as.numeric(keep$point[[i]])
      se <- as.numeric(keep$standard_error[[i]])
      ci_lo <- as.numeric(keep$ci_low[[i]])
      ci_hi <- as.numeric(keep$ci_high[[i]])

      if (raw_e %in% c("policy", "shift", "natural")) {
        pol_col <- if (raw_e == "natural") as.character(reference_name) else p
        ref_col <- NA_character_
        est_name <- "policy_mean"
        scale_col <- "identity"
        se_scale <- "identity"
        pol_pt <- pt
        ref_pt <- NA_real_
        null_val <- NA_real_
        pval <- NA_real_
      } else if (raw_e == "contrast") {
        pol_col <- p
        ref_col <- as.character(reference_name)
        est_name <- "difference"
        scale_col <- "difference"
        se_scale <- "identity"
        pol_pt <- unname(shf_pts[[y]])
        ref_pt <- unname(nat_pts[[y]])
        null_val <- 0
        pval <- if (!avail || is.na(se) || !is.finite(se) || se < 0) {
          NA_real_
        } else if (se == 0) {
          if (pt == 0) 1.0 else 0.0
        } else {
          2 * stats::pnorm(abs(pt) / se, lower.tail = FALSE)
        }
      } else if (raw_e %in% c("risk_ratio", "mean_ratio")) {
        target <- paste0("log_", raw_e)
        lidx <- which(log_rows$outcome == y & log_rows$estimand == target)
        if (length(lidx) == 1L) se <- as.numeric(log_rows$standard_error[[lidx]])
        pol_col <- p
        ref_col <- as.character(reference_name)
        est_name <- raw_e
        scale_col <- "ratio"
        se_scale <- "log"
        pol_pt <- unname(shf_pts[[y]])
        ref_pt <- unname(nat_pts[[y]])
        null_val <- 1
        pval <- if (!avail || is.na(se) || !is.finite(se) || se < 0 || !is.finite(pt) || pt <= 0) {
          NA_real_
        } else if (se == 0) {
          if (log(pt) == 0) 1.0 else 0.0
        } else {
          2 * stats::pnorm(abs(log(pt)) / se, lower.tail = FALSE)
        }
      } else {
        next
      }

      row_list[[length(row_list) + 1L]] <- data.frame(
        outcome = y,
        outcome_kind = okind,
        policy = pol_col,
        reference = ref_col,
        estimand = est_name,
        scale = scale_col,
        policy_point = pol_pt,
        reference_point = ref_pt,
        estimate = pt,
        std_error = se,
        se_scale = se_scale,
        conf_level = 0.95,
        ci_low = ci_lo,
        ci_high = ci_hi,
        null_value = null_val,
        p_value = pval,
        interval_status = int_status,
        unavailable_reasons = unavail_r,
        trim = if ("trim" %in% names(keep)) as.numeric(keep$trim[[i]]) else NA_real_,
        degraded_exposure_laws = if (y %in% names(deg_exp)) deg_exp[[y]] else 0L,
        degraded_nuisance_laws = if (y %in% names(deg_nuis)) deg_nuis[[y]] else 0L,
        independent_units = as.integer(.margotrs_or(independent_units, NA_integer_)),
        source = "engine",
        stringsAsFactors = FALSE
      )
    }
    if (length(row_list)) parts[[length(parts) + 1L]] <- do.call(rbind, row_list)
  }

  if (!length(parts)) {
    return(data.frame(
      outcome = character(), outcome_kind = character(), policy = character(),
      reference = character(), estimand = character(), scale = character(),
      policy_point = numeric(), reference_point = numeric(), estimate = numeric(),
      std_error = numeric(), se_scale = character(), conf_level = numeric(),
      ci_low = numeric(), ci_high = numeric(), null_value = numeric(),
      p_value = numeric(), interval_status = character(),
      unavailable_reasons = character(), trim = numeric(),
      degraded_exposure_laws = integer(), degraded_nuisance_laws = integer(),
      independent_units = integer(), source = character(),
      stringsAsFactors = FALSE
    ))
  }
  out <- do.call(rbind, parts)
  rownames(out) <- NULL
  out
}

# build compact diagnostics tables from inspect summaries + CSV tables (zero EIFs!)
.margotrs_build_diagnostics_bundle <- function(policy_runs) {
  support_parts <- list()
  learner_parts <- list()
  summary_parts <- list()
  timing_parts <- list()
  per_policy <- list()

  for (p in names(policy_runs)) {
    run <- policy_runs[[p]]
    rep <- run$summary
    tabs <- run$tables
    sup <- tabs$support
    est <- tabs$estimates
    lrn <- tabs$learning
    tim <- tabs$timings
    outcomes_map <- if (!is.null(rep$outcomes) && is.list(rep$outcomes)) rep$outcomes else list(outcome = rep)
    first_o <- outcomes_map[[1L]]
    outcome_names <- names(outcomes_map)

    if (!"outcome" %in% names(sup)) sup$outcome <- outcome_names[[1L]]
    if (!"outcome" %in% names(est)) est$outcome <- outcome_names[[1L]]
    if (!"outcome" %in% names(lrn)) lrn$outcome <- outcome_names[[1L]]
    sup$policy <- p

    est_arm <- est[est$estimand %in% c("natural", "shift", "policy"),
                   intersect(c("outcome", "estimand", "max_cumulative_weight_unweighted",
                               "max_cumulative_weight_weighted", "untrimmed_correction_shift",
                               "untrimmed_correction_shift_se"), names(est)),
                   drop = FALSE]
    est_con <- est[est$estimand == "contrast",
                   intersect(c("outcome", "top_1pct_contrast_variance_share",
                               "max_unit_contrast_variance_share", "contrast_n_var"), names(est)),
                   drop = FALSE]
    if (nrow(est_arm)) {
      names(est_arm)[names(est_arm) == "estimand"] <- "arm"
      sup <- merge(sup, est_arm, by = c("outcome", "arm"), all.x = TRUE, sort = FALSE)
    }
    if (nrow(est_con)) {
      sup <- merge(sup, est_con, by = "outcome", all.x = TRUE, sort = FALSE)
    }
    support_parts[[length(support_parts) + 1L]] <- sup

    if (nrow(tim)) {
      tim$policy <- p
      timing_parts[[length(timing_parts) + 1L]] <- tim
    }

    if (nrow(lrn)) {
      waves <- suppressWarnings(max(sup$occasion, na.rm = TRUE))
      is_shared <- grepl("(^|/)g(/[0-9]+|[0-9]+)$", lrn$role) |
        (grepl("(^|/)q(/[0-9]+|[0-9]+)$", lrn$role) &
           !grepl(paste0("(^|/)q(/", waves, "|", waves, ")$"), lrn$role))
      lrn$scope <- ifelse(is_shared, "shared", "outcome")
      if (any(is_shared)) {
        shared_df <- lrn[is_shared, , drop = FALSE]
        dedup_key <- paste(shared_df$role, shared_df$fold, shared_df$candidate, sep = "\r")
        shared_df <- shared_df[!duplicated(dedup_key), , drop = FALSE]
        lrn <- rbind(shared_df, lrn[!is_shared, , drop = FALSE])
      }
      groups <- split(lrn, list(lrn$role, lrn$scope, lrn$candidate), drop = TRUE)
      learner_parts[[length(learner_parts) + 1L]] <- do.call(rbind, lapply(groups, function(g) {
        data.frame(
          policy = p,
          role = g$role[[1L]],
          scope = g$scope[[1L]],
          candidate = g$candidate[[1L]],
          n_fits = nrow(g),
          mean_weight = mean(g$weight, na.rm = TRUE),
          min_weight = min(g$weight, na.rm = TRUE),
          max_weight = max(g$weight, na.rm = TRUE),
          n_failed = sum(.margotrs_is_true_vec(g$failed)),
          stringsAsFactors = FALSE
        )
      }))
    }

    exp_probs <- vapply(outcomes_map, function(o) as.numeric(.margotrs_or(o$min_exposure_prob, NA_real_)), numeric(1L))
    dest_probs <- vapply(outcomes_map, function(o) as.numeric(.margotrs_or(o$min_policy_destination_prob, NA_real_)), numeric(1L))
    obs_probs <- vapply(outcomes_map, function(o) as.numeric(.margotrs_or(o$min_observation_prob, NA_real_)), numeric(1L))
    cap_fracs <- vapply(outcomes_map, function(o) as.numeric(.margotrs_or(o$max_fraction_positive_above_cap, NA_real_)), numeric(1L))
    failed_cands <- if (nrow(lrn)) sum(.margotrs_is_true_vec(lrn$failed)) else sum(vapply(outcomes_map, function(o) as.integer(.margotrs_or(o$failed_candidate_count, 0L)), integer(1L)))
    comb_fb <- sum(vapply(outcomes_map, function(o) as.integer(.margotrs_or(o$combiner_fallback_count, 0L)), integer(1L)))

    min_exp_idx <- if (any(is.finite(exp_probs))) which.min(exp_probs) else NA_integer_
    min_dest_idx <- if (any(is.finite(dest_probs))) which.min(dest_probs) else NA_integer_
    min_obs_idx <- if (any(is.finite(obs_probs))) which.min(obs_probs) else NA_integer_
    max_cap_val <- if (any(is.finite(cap_fracs))) max(cap_fracs, na.rm = TRUE) else NA_real_

    summary_parts[[length(summary_parts) + 1L]] <- data.frame(
      policy = p,
      status = as.character(.margotrs_or(rep$status, "completed")),
      trim = as.numeric(.margotrs_or(rep$trim, .margotrs_or(first_o$trim, NA_real_))),
      regularisation_status = as.character(.margotrs_or(rep$regularisation_status, .margotrs_or(first_o$regularisation_status, NA_character_))),
      nesting_mode = as.character(.margotrs_or(first_o$nesting_mode, NA_character_)),
      requested_nesting_depth = as.integer(.margotrs_or(first_o$requested_nesting_depth, NA_integer_)),
      effective_nesting_depth = as.integer(.margotrs_or(first_o$effective_nesting_depth, NA_integer_)),
      chain_bound = as.integer(.margotrs_or(first_o$chain_bound, NA_integer_)),
      min_exposure_prob = if (!is.na(min_exp_idx)) exp_probs[[min_exp_idx]] else NA_real_,
      min_exposure_prob_outcome = if (!is.na(min_exp_idx)) outcome_names[[min_exp_idx]] else NA_character_,
      min_policy_destination_prob = if (!is.na(min_dest_idx)) dest_probs[[min_dest_idx]] else NA_real_,
      min_policy_destination_prob_outcome = if (!is.na(min_dest_idx)) outcome_names[[min_dest_idx]] else NA_character_,
      min_observation_prob = if (!is.na(min_obs_idx)) obs_probs[[min_obs_idx]] else NA_real_,
      min_observation_prob_outcome = if (!is.na(min_obs_idx)) outcome_names[[min_obs_idx]] else NA_character_,
      max_fraction_positive_above_cap = max_cap_val,
      trim_binding_warning = is.finite(max_cap_val) && max_cap_val > 0.01,
      failed_candidate_count = as.integer(failed_cands),
      combiner_fallback_count = as.integer(comb_fb),
      nuisance_audit_performed = all(vapply(outcomes_map, function(o) isTRUE(o$nuisance_audit_performed), logical(1L))),
      completed_outcomes = as.integer(length(outcomes_map)),
      failed_outcomes = as.integer(length(rep$failed_outcomes)),
      stringsAsFactors = FALSE
    )

    # store only tiny per-policy metadata + O(1) immutable file fingerprint (never EIFs)
    rpath_p <- run$paths$report
    est_csv <- if (length(run$paths$tables) && "estimates" %in% names(run$paths$tables)) {
      unname(run$paths$tables[["estimates"]])
    } else {
      NULL
    }
    per_policy[[p]] <- list(
      shared_laws_digest = rep$shared_laws_digest,
      report_size = if (!is.null(rpath_p) && file.exists(rpath_p)) as.numeric(file.info(rpath_p)$size) else NA_real_,
      estimates_md5 = if (!is.null(est_csv) && file.exists(est_csv)) unname(tools::md5sum(est_csv)) else NA_character_,
      exposure_law_digests = unlist(rep$exposure_law_digests, use.names = FALSE),
      policy_kind = rep$policy_kind,
      status = as.character(.margotrs_or(rep$status, "completed")),
      outcomes = outcome_names,
      is_batch = !is.null(rep$outcomes) && is.list(rep$outcomes),
      estimate_out_of_range = setNames(vapply(outcomes_map, function(o) isTRUE(o$estimate_out_of_range), logical(1L)), outcome_names),
      degraded_exposure_counts = setNames(vapply(outcomes_map, function(o) length(o$degraded_exposure_laws), integer(1L)), outcome_names),
      degraded_nuisance_counts = setNames(vapply(outcomes_map, function(o) length(o$degraded_nuisance_laws), integer(1L)), outcome_names),
      risk_ratio_unavailable = setNames(lapply(outcomes_map, function(o) {
        if (!is.null(o$risk_ratio) && length(o$risk_ratio$interval_unavailable_reasons)) {
          as.character(unlist(o$risk_ratio$interval_unavailable_reasons))
        } else {
          character(0)
        }
      }), outcome_names)
    )
  }

  support_df <- if (length(support_parts)) do.call(rbind, support_parts) else data.frame()
  rownames(support_df) <- NULL
  learners_df <- if (length(learner_parts)) do.call(rbind, learner_parts) else {
    data.frame(policy = character(), role = character(), scope = character(), candidate = character(),
               n_fits = integer(), mean_weight = numeric(), min_weight = numeric(),
               max_weight = numeric(), n_failed = integer(), stringsAsFactors = FALSE)
  }
  rownames(learners_df) <- NULL
  summary_df <- if (length(summary_parts)) do.call(rbind, summary_parts) else data.frame()
  rownames(summary_df) <- NULL
  timings_df <- if (length(timing_parts)) do.call(rbind, timing_parts) else data.frame()
  rownames(timings_df) <- NULL

  list(
    summary = summary_df,
    support = support_df,
    learners = learners_df,
    timings = timings_df,
    per_policy = per_policy
  )
}

.margotrs_assemble_fit <- function(policy_runs, kind, estimation_mode, metadata, paths) {
  summaries <- lapply(policy_runs, `[[`, "summary")
  failed_df <- .margotrs_collect_failed_df(summaries)
  deg_exp_df <- .margotrs_collect_degraded_df(summaries, "degraded_exposure_laws")
  deg_nuis_df <- .margotrs_collect_degraded_df(summaries, "degraded_nuisance_laws")
  diag_bundle <- .margotrs_build_diagnostics_bundle(policy_runs)
  estimates_df <- .margotrs_build_estimates_df(
    policy_runs = policy_runs,
    estimation_mode = estimation_mode,
    reference_name = metadata$reference,
    outcome_kinds = metadata$outcome_kinds,
    independent_units = metadata$independent_units
  )
  overall_status <- if (nrow(failed_df) > 0L || any(diag_bundle$summary$status == "partial")) "partial" else "completed"
  completed_outcomes <- unique(as.character(estimates_df$outcome))
  trim_binding <- any(.margotrs_is_true_vec(diag_bundle$summary$trim_binding_warning))

  cls <- c("margotrs_fit", if (identical(estimation_mode, "single_arm")) "margotrs_lmtp_policy_mean" else "margotrs_lmtp_paired")
  structure(
    list(
      contract_version = "1.0.0",
      kind = kind,
      estimates = estimates_df,
      status = list(
        overall = overall_status,
        completed_outcomes = completed_outcomes,
        failed_outcomes = failed_df,
        degraded_exposure_laws = deg_exp_df,
        degraded_nuisance_laws = deg_nuis_df,
        trim_binding_warning = trim_binding
      ),
      diagnostics = diag_bundle,
      metadata = metadata,
      paths = paths
    ),
    class = cls
  )
}

.margotrs_assemble_positivity <- function(run, metadata, paths) {
  rep <- run$summary
  tabs <- run$tables
  deg_exp <- .margotrs_collect_degraded_df(list(positivity = rep), "degraded_exposure_laws")
  deg_nuis <- .margotrs_collect_degraded_df(list(positivity = rep), "degraded_nuisance_laws")

  pol_rows <- if (!is.null(tabs$policies) && nrow(tabs$policies)) tabs$policies else {
    data.frame(policy_name = character(), policy_kind = character(), blocking_reasons = character(),
               stringsAsFactors = FALSE)
  }
  if (nrow(pol_rows) && is.list(rep$policies) && length(rep$policies)) {
    pnames <- as.character(pol_rows$policy_name)
    get_pc <- function(nm, capped = FALSE) {
      entry <- rep$policies[[nm]]
      if (is.null(entry)) return(NULL)
      if (capped) entry$preview_cap$capped_paired_contrast else entry$paired_contrast
    }
    extract_pc_num <- function(field, capped = FALSE) {
      vapply(pnames, function(nm) {
        pc <- get_pc(nm, capped)
        if (is.null(pc) || is.null(pc[[field]])) NA_real_ else as.numeric(pc[[field]])
      }, numeric(1L))
    }
    pol_rows$paired_contrast_basis <- vapply(pnames, function(nm) {
      pc <- get_pc(nm, FALSE)
      if (is.null(pc) || is.null(pc$basis)) NA_character_ else as.character(pc$basis)
    }, character(1L))
    pc_fields <- c("d2_sum", "sqrt_d2_sum", "top_1pct_d2_share", "max_unit_d2_share", "n_var")
    for (fld in pc_fields) {
      pol_rows[[paste0("paired_", fld)]] <- extract_pc_num(fld, FALSE)
    }
    if (any(vapply(pnames, function(nm) !is.null(get_pc(nm, TRUE)), logical(1L)))) {
      for (fld in pc_fields) {
        pol_rows[[paste0("capped_paired_", fld)]] <- extract_pc_num(fld, TRUE)
      }
    }
  }
  summary_df <- data.frame(
    status = as.character(.margotrs_or(rep$status, "completed")),
    report_detail = as.character(.margotrs_or(rep$report_detail, "compact")),
    n_participants = as.integer(.margotrs_or(rep$baseline$n_participants, .margotrs_or(metadata$n_participants, NA_integer_))),
    independent_units = as.integer(.margotrs_or(rep$baseline$independent_units, .margotrs_or(metadata$independent_units, NA_integer_))),
    occasions = as.integer(.margotrs_or(metadata$waves, length(rep$exposure_laws))),
    n_policies = as.integer(length(rep$policies)),
    degraded_exposure_laws = as.integer(nrow(deg_exp)),
    degraded_nuisance_laws = as.integer(nrow(deg_nuis)),
    cohort_digest = as.character(.margotrs_or(rep$cohort_digest, NA_character_)),
    fold_digest = as.character(.margotrs_or(rep$fold_digest, NA_character_)),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      contract_version = "1.0.0",
      kind = "lmtp_positivity",
      policies = pol_rows,
      status = list(
        overall = as.character(.margotrs_or(rep$status, "completed")),
        degraded_exposure_laws = deg_exp,
        degraded_nuisance_laws = deg_nuis,
        blocking_policies = if (length(rep$policies)) {
          names(rep$policies)[vapply(rep$policies, function(p) length(p$blocking_reasons) > 0L, logical(1L))]
        } else {
          character(0)
        }
      ),
      diagnostics = list(
        summary = summary_df,
        policies = pol_rows,
        support = tabs$support,
        exposure_levels = tabs$exposure_levels,
        learners = tabs$learning,
        timings = tabs$timings,
        exposure_law_digests = unlist(rep$exposure_law_digests, use.names = FALSE),
        baseline = rep$baseline,
        exposure_laws = rep$exposure_laws,
        observation_laws = rep$observation_laws
      ),
      metadata = metadata,
      paths = paths
    ),
    class = "margotrs_positivity"
  )
}

# shared runner for margotrs_lmtp_paired() and margotrs_lmtp_policy_mean()
.margotrs_run_lmtp_workflow <- function(
  spec,
  outcomes,
  outcome_kinds,
  policies,
  reference_policy,
  reference_name,
  single_arm,
  outcome_data,
  final_masks,
  learners,
  folds,
  inner_folds,
  trim,
  nesting_depth_limit,
  inference,
  request_risk_ratio,
  combiner,
  seed,
  threads,
  out_dir,
  checkpoint_dir,
  law_store_dir,
  report_detail,
  retain_stage_predictions,
  continue_on_outcome_error,
  fail_on_degraded_exposure_law,
  fail_on_degraded_nuisance_law,
  record_timings,
  retain_input_json,
  overwrite,
  allow_in_repo,
  bin,
  trim_scope = "pooled_all"
) {
  if (!inherits(spec, "margotrs_lmtp_spec")) {
    stop("spec must be a margotrs_lmtp_spec object", call. = FALSE)
  }
  if (!inherits(learners, "margotrs_lmtp_learners")) {
    stop("learners must be a margotrs_lmtp_learners object", call. = FALSE)
  }
  if (!single_arm) {
    if (isTRUE(spec$censoring_only)) {
      stop("margotrs_lmtp_paired() requires declared exposures; use margotrs_lmtp_policy_mean() for censoring-only specs",
           call. = FALSE)
    }
  }
  if (missing(seed) || is.null(seed)) stop("supply seed explicitly", call. = FALSE)
  .margotrs_count(seed, "seed", 0, 2^53 - 1)
  .margotrs_count(folds, "folds", 2L, 65535L)
  .margotrs_count(inner_folds, "inner_folds", 2L, 65535L)
  if (!is.numeric(trim) || length(trim) != 1L || !is.null(dim(trim)) || !is.finite(trim) || trim <= 0 || trim > 1) {
    stop("trim must be a single finite number in (0, 1]", call. = FALSE)
  }
  trim_scope <- .margotrs_normalise_trim_scope(trim, trim_scope)
  if (!is.null(nesting_depth_limit)) {
    .margotrs_count(nesting_depth_limit, "nesting_depth_limit", 0L, spec$waves - 1L)
  }
  inference <- match.arg(inference, c("interval_required", "point_allowed", "point_only"))
  combiner <- match.arg(combiner, c("simplex", "normalised_nnls"))
  report_detail <- match.arg(report_detail, c("eif", "scores", "compact", "full"))
  .margotrs_flag(retain_stage_predictions, "retain_stage_predictions")
  .margotrs_flag(continue_on_outcome_error, "continue_on_outcome_error")
  .margotrs_flag(fail_on_degraded_exposure_law, "fail_on_degraded_exposure_law")
  .margotrs_flag(fail_on_degraded_nuisance_law, "fail_on_degraded_nuisance_law")
  .margotrs_flag(record_timings, "record_timings")
  .margotrs_flag(retain_input_json, "retain_input_json")
  .margotrs_flag(overwrite, "overwrite")
  .margotrs_flag(allow_in_repo, "allow_in_repo")
  if (retain_stage_predictions && (!single_arm || !identical(report_detail, "full"))) {
    stop("retain_stage_predictions = TRUE requires margotrs_lmtp_policy_mean() with report_detail = 'full'", call. = FALSE)
  }
  if (!is.null(threads)) .margotrs_count(threads, "threads", 1L)
  if (!is.null(spec$weight) && identical(inference, "interval_required") &&
      !identical(spec$weight_mechanism, "known_baseline_rule")) {
    stop("interval_required with a weight column requires weight_mechanism = 'known_baseline_rule' in spec", call. = FALSE)
  }

  # normalise policies input
  if (single_arm && is.null(policies)) {
    if (!isTRUE(spec$censoring_only)) {
      stop("supply policies explicitly unless spec was created with exposures = NULL (censoring-only)", call. = FALSE)
    }
    policies <- list(natural = margotrs_lmtp_policy_map(images = 0L))
  } else if (inherits(policies, "margotrs_lmtp_policy")) {
    policies <- list(policy = policies)
  }
  reserved_pol <- if (single_arm) c(".", "..") else c(".", "..", "natural", "null", tolower(reference_name))
  policy_names <- .margotrs_validate_policy_names(policies, reserved = unique(reserved_pol))

  is_continuous <- identical(spec$exposure_type, "continuous")
  all_pols_for_domain <- if (!is.null(reference_policy)) c(policies, list(reference_policy)) else policies
  exposure_domain <- .margotrs_resolve_domain(spec, all_pols_for_domain)
  if (!is_continuous && !single_arm && length(exposure_domain) < 2L) {
    stop("paired estimation requires at least two distinct integer exposure levels", call. = FALSE)
  }

  compile_one <- if (is_continuous) {
    function(p) .margotrs_compile_continuous_policy(p, spec = spec)
  } else {
    function(p) .margotrs_compile_policy(p, domain = exposure_domain, waves = spec$waves)
  }
  compiled_policies <- setNames(lapply(policies, compile_one), policy_names)
  compiled_ref <- if (!single_arm) {
    if (is.null(reference_policy)) {
      if (is_continuous) list(kind = "natural") else .margotrs_policy_natural_wire(exposure_domain)
    } else {
      ref_wire <- compile_one(reference_policy)
      if (!.margotrs_is_identity_wire(ref_wire, exposure_domain)) {
        stop("margotrs_lmtp_paired() requires an identity natural reference policy; for contrasts between two non-identity policies use margotrs_lmtp_policy_mean() and margotrs_contrast()",
             call. = FALSE)
      }
      ref_wire
    }
  } else {
    NULL
  }

  if (isTRUE(spec$censoring_only)) {
    if (!all(vapply(compiled_policies, .margotrs_is_identity_wire, logical(1L), domain = exposure_domain))) {
      stop("censoring-only specs (exposures = NULL) only permit identity policies", call. = FALSE)
    }
  }

  exp_lib <- if (isTRUE(spec$censoring_only)) {
    list()
  } else if (is_continuous) {
    if (!is.null(learners$density_ratio)) learners$density_ratio else margotrs_library("density_ratio_nonlinear")
  } else {
    learners$exposure
  }
  if (identical(exp_lib, list())) {
    all_wires <- if (!single_arm) c(compiled_policies, list(compiled_ref)) else compiled_policies
    if (any(!vapply(all_wires, .margotrs_is_identity_wire, logical(1L), domain = exposure_domain))) {
      stop("empty exposure learner library is only permitted when every policy is an identity map", call. = FALSE)
    }
  }
  s1_lib <- if (spec$waves == 1L) list() else learners$stage_one
  if (!single_arm && spec$waves >= 2L && identical(s1_lib, list())) {
    stop("stage_one learner library cannot be empty for multi-wave (T >= 2) paired estimation", call. = FALSE)
  }

  # validate outcomes & preflight
  resolved_outcomes <- .margotrs_resolve_outcomes(
    spec = spec,
    outcomes = outcomes,
    outcome_kinds = outcome_kinds,
    outcome_data = outcome_data,
    final_masks = final_masks,
    request_risk_ratio = request_risk_ratio,
    continue_on_outcome_error = continue_on_outcome_error,
    single_arm = single_arm
  )

  # validate binary & paths BEFORE touching disk
  bin_path <- .margotrs_locate_bin(bin = bin)
  ver_info <- .margotrs_query_version(bin_path)

  out_dir <- .margotrs_assert_external_dir(out_dir, allow_in_repo = allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- .margotrs_assert_external_dir(checkpoint_dir, allow_in_repo = allow_in_repo)
  resolved_law_store <- .margotrs_assert_external_dir(
    if (is.null(law_store_dir)) file.path(out_dir, ".law_store") else law_store_dir,
    allow_in_repo = allow_in_repo
  )
  policy_dirs <- setNames(vapply(policy_names, function(nm) {
    .margotrs_assert_external_dir(file.path(out_dir, nm), allow_in_repo = allow_in_repo)
  }, character(1L)), policy_names)
  if (anyDuplicated(policy_dirs) || anyDuplicated(tolower(policy_dirs))) {
    stop("policy output directories must resolve to distinct locations", call. = FALSE)
  }
  if (!is.null(checkpoint_dir)) {
    for (nm in policy_names) {
      cp_p <- .margotrs_assert_external_dir(file.path(checkpoint_dir, nm), allow_in_repo = allow_in_repo)
      if (.margotrs_paths_nest(cp_p, resolved_law_store)) {
        stop("--law-store-dir and --checkpoint-dir must not nest inside each other", call. = FALSE)
      }
    }
  }
  manifest_path <- file.path(out_dir, "manifest.json")
  if (.margotrs_link(manifest_path) || dir.exists(manifest_path)) {
    stop("manifest.json path is a symbolic link or directory: ", manifest_path, call. = FALSE)
  }
  if (!overwrite && file.exists(manifest_path)) {
    stop("output exists: ", manifest_path, call. = FALSE)
  }
  all_tab_names <- union(.margotrs_table_names, .margotrs_positivity_table_names)
  for (nm in policy_names) {
    cands <- c(file.path(policy_dirs[[nm]], c("input.json", "report.json")),
               .margotrs_table_paths(file.path(policy_dirs[[nm]], "tables"), all_tab_names))
    if (any(.margotrs_link(cands) | dir.exists(cands))) {
      stop("output path is not a regular file (symbolic link, directory or special file)", call. = FALSE)
    }
    existing <- cands[file.exists(cands)]
    if (length(existing)) {
      non_reg <- existing[!vapply(existing, .margotrs_is_regular_file, logical(1L))]
      if (length(non_reg)) stop("output path is not a regular file", call. = FALSE)
      if (!overwrite) stop("output exists: ", existing[[1L]], call. = FALSE)
    }
  }

  valid_kinds <- resolved_outcomes$outcome_kinds[resolved_outcomes$outcome_names]
  shared_kind <- if (all(valid_kinds == "binary")) "binary" else "continuous"
  shared_terminal <- if (shared_kind == "binary") learners$binary_outcome else learners$continuous_outcome

  cfg <- list(
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    root_seed = seed,
    combiner = combiner,
    trim = as.numeric(trim),
    inference = inference,
    outcome_kind = shared_kind,
    report_detail = report_detail,
    record_timings = record_timings,
    skip_identity_exposure_laws = TRUE,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law,
    exposure = exp_lib,
    observation = learners$observation,
    terminal = shared_terminal,
    stage_one = s1_lib
  )
  if (!identical(trim_scope, "pooled_all")) {
    cfg$trim_scope <- trim_scope
  }
  if (!is.null(spec$weight_mechanism)) {
    cfg$weight_mechanism <- spec$weight_mechanism
  } else if (is.null(spec$weight)) {
    cfg$weight_mechanism <- "known_baseline_rule"
  }
  if (!is.null(nesting_depth_limit)) cfg$nesting_depth_limit <- as.integer(nesting_depth_limit)
  if (single_arm && isTRUE(retain_stage_predictions)) cfg$retain_stage_predictions <- TRUE

  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir, call. = FALSE)
  }
  root_lock <- .margotrs_acquire_root_lock(out_dir)
  on.exit(unlink(root_lock, recursive = TRUE, expand = FALSE), add = TRUE)
  if (!overwrite && file.exists(manifest_path)) {
    stop("output exists: ", manifest_path, call. = FALSE)
  }
  if (!dir.exists(resolved_law_store) && !dir.create(resolved_law_store, recursive = TRUE, showWarnings = FALSE) && !dir.exists(resolved_law_store)) {
    stop("cannot create law store directory: ", resolved_law_store, call. = FALSE)
  }

  # stream shared cohort + outcomes body ONCE and splice lightweight headers per policy
  shared_body_path <- tempfile(".margot-shared-body-", tmpdir = out_dir, fileext = ".jsonpart")
  on.exit(unlink(shared_body_path, expand = FALSE), add = TRUE)
  .margotrs_stream_batch_body(
    body_path = shared_body_path,
    spec = spec,
    exposure_domain = exposure_domain,
    resolved_outcomes = resolved_outcomes,
    shared_kind = shared_kind,
    learners = learners,
    single_arm = single_arm
  )

  # retire any prior manifest before overwriting policy directories so an interrupted rerun
  # cannot be silently reloaded as a mixed generation
  if (overwrite && file.exists(manifest_path) && unlink(manifest_path, expand = FALSE) != 0L) {
    stop("cannot retire previous manifest.json in ", out_dir, call. = FALSE)
  }

  policy_runs <- setNames(vector("list", length(policy_names)), policy_names)
  for (nm in policy_names) {
    cp_p <- if (is.null(checkpoint_dir)) NULL else file.path(checkpoint_dir, nm)
    header_list <- if (single_arm) {
      list(schema_version = 2L, policy = compiled_policies[[nm]], config = cfg)
    } else {
      list(schema_version = 2L, natural = compiled_ref, shift = compiled_policies[[nm]], config = cfg)
    }
    policy_runs[[nm]] <- .margotrs_execute_staged(
      command = "run-batch",
      write_input_fn = function(dest) .margotrs_splice_batch_input(dest, header_list, shared_body_path),
      out_dir = policy_dirs[[nm]],
      checkpoint_dir = cp_p,
      law_store_dir = resolved_law_store,
      threads = threads,
      report_detail = report_detail,
      continue_on_outcome_error = continue_on_outcome_error,
      preflight_failed = if (length(resolved_outcomes$preflight_failed)) resolved_outcomes$preflight_failed else NULL,
      retain_input_json = retain_input_json,
      overwrite = overwrite,
      allow_in_repo = allow_in_repo,
      bin = bin_path
    )
  }

  if (length(resolved_outcomes$preflight_failed)) {
    warning("margotrs workflow skipped endpoint-local preflight failures: ",
            paste(names(resolved_outcomes$preflight_failed), collapse = ", "), call. = FALSE)
  }

  kind <- if (single_arm) "lmtp_policy_mean" else "lmtp_paired"
  estimation_mode <- if (single_arm) "single_arm" else "paired"
  run_id <- .margotrs_new_run_id()
  policy_def_json <- function(pol, compiled) {
    # Store strictly data-free canonical policy definitions (never participant-level shifted values
    # and never user closure source) including resolved active waves and exposure domain.
    all_waves <- seq_len(as.integer(spec$waves))
    if (is_continuous) {
      if (is.null(pol) || identical(compiled$kind, "natural")) {
        obj <- list(exposure_type = "continuous", waves = as.integer(spec$waves), kind = "natural")
      } else if (identical(pol$kind, "shift_continuous")) {
        act_w <- if (is.null(pol$waves)) all_waves else as.integer(pol$waves)
        delta_vec <- if (length(pol$delta) == 1L) rep(as.numeric(pol$delta), length(act_w)) else as.numeric(pol$delta)
        obj <- list(
          exposure_type = "continuous", waves = as.integer(spec$waves),
          kind = "shift_continuous", delta = delta_vec, min = pol$min, max = pol$max,
          boundary = pol$boundary, active_waves = act_w,
          allow_singular_shift = isTRUE(pol$allow_singular_shift)
        )
      } else if (identical(pol$kind, "threshold")) {
        act_w <- if (is.null(pol$waves)) all_waves else as.integer(pol$waves)
        obj <- list(
          exposure_type = "continuous", waves = as.integer(spec$waves),
          kind = "threshold", lower = pol$lower, upper = pol$upper,
          active_waves = act_w, allow_singular_shift = isTRUE(pol$allow_singular_shift)
        )
      } else {
        # Custom user closures (policy_fn) cannot be canonically compared across environments
        # without risking closure-captured data or literal leaks into manifest.json.
        return(NA_character_)
      }
    } else {
      obj <- list(
        exposure_type = "discrete",
        waves = as.integer(spec$waves),
        exposure_domain = as.integer(exposure_domain),
        compiled = compiled
      )
    }
    as.character(jsonlite::toJSON(obj, auto_unbox = TRUE, digits = NA, null = "null"))
  }

  first_cohort_digest <- ""
  first_fold_digest <- ""
  for (pr in policy_runs) {
    s <- pr$summary
    if (!is.null(s$cohort_digest) && nzchar(as.character(s$cohort_digest))) {
      first_cohort_digest <- as.character(s$cohort_digest)
      first_fold_digest <- as.character(.margotrs_or(s$fold_digest, ""))
      break
    }
    if (is.list(s$outcomes) && length(s$outcomes)) {
      for (oc in s$outcomes) {
        if (!is.null(oc$cohort_digest) && nzchar(as.character(oc$cohort_digest))) {
          first_cohort_digest <- as.character(oc$cohort_digest)
          first_fold_digest <- as.character(.margotrs_or(oc$fold_digest, ""))
          break
        }
      }
      if (nzchar(first_cohort_digest)) break
    }
  }

  metadata <- list(
    contract_version = "1.0.0",
    run_id = run_id,
    engine_version = ver_info$engine_version,
    package_version = .margotrs_pkg_version(),
    estimation_mode = estimation_mode,
    waves = spec$waves,
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    learner_presets = learners$presets,
    n_participants = spec$n_participants,
    independent_units = spec$independent_units,
    sampling_unit = spec$sampling_unit,
    cohort_digest = first_cohort_digest,
    fold_digest = first_fold_digest,
    cohort_design_digest = .margotrs_cohort_design_digest(
      spec$participant_ids,
      if (!is.null(spec$weight)) spec$data[[spec$weight]] else NULL,
      spec$cluster_ids
    ),
    outcomes = as.character(resolved_outcomes$all_outcomes),
    outcome_kinds = as.list(resolved_outcomes$outcome_kinds),
    policies = as.character(policy_names),
    reference = if (single_arm) NA_character_ else as.character(reference_name),
    policy_definitions = setNames(
      Map(policy_def_json, policies, compiled_policies),
      policy_names
    ),
    reference_definition = if (single_arm) NA_character_ else policy_def_json(reference_policy, compiled_ref),
    exposure_type = .margotrs_or(spec$exposure_type, "discrete"),
    exposure_domain = as.integer(exposure_domain),
    censoring_only = isTRUE(spec$censoring_only),
    trim = as.numeric(trim),
    trim_scope = trim_scope,
    seed = seed,
    report_detail = report_detail,
    record_timings = record_timings,
    retain_input_json = retain_input_json
  )
  paths <- list(
    out_dir = out_dir,
    manifest = manifest_path,
    law_store_dir = resolved_law_store,
    checkpoint_dir = checkpoint_dir,
    policies = lapply(policy_runs, `[[`, "paths")
  )

  fit <- .margotrs_assemble_fit(
    policy_runs = policy_runs,
    kind = kind,
    estimation_mode = estimation_mode,
    metadata = metadata,
    paths = paths
  )

  manifest <- list(
    contract_version = "1.0.0",
    run_id = run_id,
    kind = kind,
    estimation_mode = estimation_mode,
    status = fit$status$overall,
    metadata = metadata,
    policy_subdirs = setNames(as.list(policy_names), policy_names),
    law_store_dir = resolved_law_store,
    checkpoint_dir = checkpoint_dir
  )
  .margotrs_write_manifest(manifest, out_dir, overwrite = overwrite)

  if (nrow(fit$status$failed_outcomes) > 0L) {
    warning("margotrs ", kind, " completed partially; failed outcomes: ",
            paste(unique(fit$status$failed_outcomes$outcome), collapse = ", "), call. = FALSE)
  }
  if (nrow(fit$status$degraded_exposure_laws) > 0L) {
    warning("margotrs ", kind, " completed with ", nrow(fit$status$degraded_exposure_laws),
            " degraded exposure law record(s); accessors block degraded fits unless allow_degraded = TRUE",
            call. = FALSE)
  }
  if (nrow(fit$status$degraded_nuisance_laws) > 0L) {
    warning("margotrs ", kind, " completed with ", nrow(fit$status$degraded_nuisance_laws),
            " degraded nuisance law record(s); accessors block degraded fits unless allow_degraded = TRUE",
            call. = FALSE)
  }
  if (isTRUE(fit$status$trim_binding_warning)) {
    warning("margotrs ", kind, ": binding trim (> 1% of positive weights capped); intervals are labelled 'approximate_binding_trim'",
            call. = FALSE)
  }
  fit
}

#' Run an outcome-free LMTP positivity audit
#'
#' Audits cross-fitted exposure and retention support for one or more modified
#' treatment policies without loading outcomes. When `spec$censoring` is present
#' (`T >= 2`), fits pre-terminal retention laws `q_1..q_{T-1}`. When an
#' outcome-free terminal wave-retention mask `final_mask` (`R_{T+1}`) is also
#' supplied (for any `T = 1..64`), fits the terminal retention law `q_T` as
#' well, includes it in retention-adjusted ESS, preview caps, and paired
#' contrast-weight leverage diagnostics, and warms `law_store_dir` for
#' downstream estimation.
#'
#' @param spec A [margotrs_lmtp_spec()] object (must have exposures; not
#'   censoring-only).
#' @param policies Optional named list of discrete or continuous policy
#'   constructors ([margotrs_lmtp_policy_shift()], `_static()`, `_map()`,
#'   `_kernel()`, `_risk_ratio_ipsi()`, `_shift_continuous()`, `_threshold()`,
#'   `_fn()`, `_natural()`) to evaluate for support.
#' @param final_mask Optional outcome-free terminal wave-retention mask
#'   (`R_{T+1}`): `NULL` (default), a single column name in `spec$data`, or a
#'   logical / `0`/`1` vector of length `spec$n_participants` (monotone with
#'   `spec$censoring`). Enables retention-adjusted positivity for `T = 1` and
#'   full `q_1..q_T` retention adjustment for `T >= 2`.
#' @param learners A [margotrs_lmtp_learners()] object.
#' @param folds,inner_folds Outer and inner cross-validation fold counts.
#' @param trim Optional preview cap quantile in `(0, 1]`.
#' @param trim_scope Quantile population for `trim`: `"pooled_all"` (default,
#'   all rows and occasions including structural zeros), `"pooled_positive"`
#'   (strictly positive step factors pooled across occasions), or
#'   `"per_occasion_positive"` (strictly positive step factors per occasion).
#'   Ignored when `trim` is `NULL` or `1.0`.
#' @param combiner Ensemble combiner: `"simplex"` or `"normalised_nnls"`.
#' @param all_zero_policy Behaviour when all non-intercept candidates have zero
#'   weight: `"fail"` or `"best_validation_loss"`.
#' @param seed Explicit non-negative integer seed.
#' @param threads Optional positive integer Rust thread count.
#' @param out_dir Output directory (outside Git checkouts unless
#'   `allow_in_repo = TRUE`).
#' @param checkpoint_dir,law_store_dir Optional checkpoint and reusable law
#'   store directories.
#' @param report_detail `"compact"` (default) or `"full"`.
#' @param fail_on_degraded_exposure_law,fail_on_degraded_nuisance_law Logical
#'   flags (default `TRUE`) failing fast with structured candidate diagnostics
#'   if any exposure or observation law degrades to marginal mean fallback.
#' @param record_timings Logical flag (default `FALSE`) for deterministic
#'   timings omission.
#' @param retain_input_json Logical flag (default `FALSE`); set `TRUE` to keep
#'   `input.json` in `out_dir`.
#' @param overwrite,allow_in_repo Standard directory safety guards.
#' @param bin Optional path to the `margot-rs` executable.
#' @return An object of class `"margotrs_positivity"`.
#' @examples
#' \donttest{
#' if (isTRUE(tryCatch(margotrs_version()$compatible, error = function(e) FALSE))) {
#'   df <- data.frame(
#'     id = paste0("p", 1:40), w = seq(-1, 1, length.out = 40),
#'     a1 = rep(0:1, 20), r2 = rep(c(1L, 1L, 1L, 1L, 0L), 8)
#'   )
#'   spec <- margotrs_lmtp_spec(df, id = "id", exposures = "a1",
#'                              exposure_domain = 0:1, baseline = "w")
#'   out <- tempfile("margotrs-pos-")
#'   pos <- margotrs_lmtp_positivity(
#'     spec, policies = list(treat = margotrs_lmtp_policy_static(1L)),
#'     final_mask = "r2",
#'     learners = margotrs_lmtp_learners(
#'       "linear", exposure_preset = "exposure_linear",
#'       observation = list(list(algorithm = "mean"))
#'     ),
#'     folds = 2L, inner_folds = 2L, seed = 42L, out_dir = out
#'   )
#'   print(pos)
#'   unlink(out, recursive = TRUE)
#' }
#' }
#' @export
margotrs_lmtp_positivity <- function(
  spec,
  policies = list(),
  final_mask = NULL,
  learners = margotrs_lmtp_learners(),
  folds = 10L,
  inner_folds = 5L,
  trim = NULL,
  trim_scope = "pooled_all",
  combiner = c("simplex", "normalised_nnls"),
  all_zero_policy = c("fail", "best_validation_loss"),
  seed,
  threads = NULL,
  out_dir,
  checkpoint_dir = NULL,
  law_store_dir = NULL,
  report_detail = c("compact", "full"),
  fail_on_degraded_exposure_law = TRUE,
  fail_on_degraded_nuisance_law = TRUE,
  record_timings = FALSE,
  retain_input_json = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = NULL
) {
  if (!inherits(spec, "margotrs_lmtp_spec")) stop("spec must be a margotrs_lmtp_spec object", call. = FALSE)
  if (!inherits(learners, "margotrs_lmtp_learners")) stop("learners must be a margotrs_lmtp_learners object", call. = FALSE)
  if (isTRUE(spec$censoring_only)) {
    stop("margotrs_lmtp_positivity() requires declared exposures (not a censoring-only spec)", call. = FALSE)
  }
  if (any(grepl("^[AR][0-9]+$", spec$covariate_names, ignore.case = TRUE) |
          tolower(spec$covariate_names) %in% c("y", "outcome", "outcome_kind", "terminal", "stage_one",
                                               "final_mask", "observation_final", "final_observation_reason"))) {
    stop("covariate names cannot use reserved outcome/exposure/mask names in positivity audits", call. = FALSE)
  }
  if (missing(seed) || is.null(seed)) stop("supply seed explicitly", call. = FALSE)
  .margotrs_count(seed, "seed", 0, 2^53 - 1)
  .margotrs_count(folds, "folds", 2L, 65535L)
  .margotrs_count(inner_folds, "inner_folds", 2L, 65535L)
  if (!is.null(trim) && (!is.numeric(trim) || length(trim) != 1L || !is.null(dim(trim)) || !is.finite(trim) || trim <= 0 || trim > 1)) {
    stop("trim must be NULL or a single finite number in (0, 1]", call. = FALSE)
  }
  trim_scope <- .margotrs_normalise_trim_scope(if (is.null(trim)) 1 else trim, trim_scope)
  combiner <- match.arg(combiner)
  all_zero_policy <- match.arg(all_zero_policy)
  report_detail <- match.arg(report_detail)
  .margotrs_flag(fail_on_degraded_exposure_law, "fail_on_degraded_exposure_law")
  .margotrs_flag(fail_on_degraded_nuisance_law, "fail_on_degraded_nuisance_law")
  .margotrs_flag(record_timings, "record_timings")
  .margotrs_flag(retain_input_json, "retain_input_json")
  .margotrs_flag(overwrite, "overwrite")
  .margotrs_flag(allow_in_repo, "allow_in_repo")
  if (!is.null(threads)) .margotrs_count(threads, "threads", 1L)
  is_continuous <- identical(spec$exposure_type, "continuous")
  exp_lib <- if (is_continuous) {
    if (!is.null(learners$density_ratio)) learners$density_ratio else margotrs_library("density_ratio_nonlinear")
  } else {
    learners$exposure
  }
  if (!is_continuous && identical(exp_lib, list())) {
    stop("margotrs_lmtp_positivity() requires a nonempty exposure learner library", call. = FALSE)
  }

  if (inherits(policies, "margotrs_lmtp_policy")) {
    policies <- list(policy = policies)
  }
  if (!is.list(policies)) stop("policies must be a named list of margotrs_lmtp_policy objects", call. = FALSE)
  if (is_continuous) {
    exposure_domain <- integer(0)
    if (length(policies)) {
      pnames <- .margotrs_validate_policy_names(policies, reserved = c(".", ".."))
      compiled_policies <- setNames(lapply(policies, .margotrs_compile_continuous_policy, spec = spec), pnames)
    } else {
      compiled_policies <- list()
    }
    has_non_identity <- length(compiled_policies) > 0L &&
      any(!vapply(compiled_policies, .margotrs_is_identity_wire, logical(1L), domain = exposure_domain))
    if (has_non_identity && identical(exp_lib, list())) {
      stop("margotrs_lmtp_positivity() requires a nonempty density_ratio learner library for non-identity continuous policies", call. = FALSE)
    }
  } else if (length(policies)) {
    pnames <- .margotrs_validate_policy_names(policies, reserved = c(".", ".."))
    exposure_domain <- .margotrs_resolve_domain(spec, policies)
    compiled_policies <- setNames(lapply(policies, .margotrs_compile_policy, domain = exposure_domain, waves = spec$waves),
                                  pnames)
  } else {
    exposure_domain <- if (!is.null(spec$exposure_domain)) {
      as.integer(spec$exposure_domain)
    } else {
      vals <- sort(unique(unlist(lapply(spec$exposures, function(col) {
        v <- spec$data[[col]]
        v[!is.na(v)]
      }), use.names = FALSE)))
      if (!.margotrs_integer_levels(vals) || length(vals) < 2L) {
        stop("supply exposure_domain in margotrs_lmtp_spec()", call. = FALSE)
      }
      as.integer(vals)
    }
    compiled_policies <- list()
  }
  if (!is_continuous && length(exposure_domain) < 2L) {
    stop("positivity audit requires at least two distinct integer exposure levels", call. = FALSE)
  }

  resolved_final_mask <- NULL
  if (!is.null(final_mask)) {
    if (is.character(final_mask) && length(final_mask) == 1L && is.null(dim(final_mask)) &&
        !is.na(final_mask) && nzchar(final_mask)) {
      if (!final_mask %in% names(spec$data)) {
        stop("final_mask column not found in spec$data: ", final_mask, call. = FALSE)
      }
      if (final_mask %in% unique(c(spec$exposures, spec$censoring, spec$covariate_names))) {
        stop("final_mask column cannot reuse an exposure, censoring, or covariate column: ",
             final_mask, call. = FALSE)
      }
      resolved_final_mask <- .margotrs_check_mask_col(spec$data[[final_mask]], final_mask)
    } else if ((is.logical(final_mask) || is.numeric(final_mask)) && is.null(dim(final_mask)) &&
               length(final_mask) == spec$n_participants) {
      resolved_final_mask <- .margotrs_check_mask_col(final_mask, "final_mask")
    } else {
      stop("final_mask must be NULL, a column name in spec$data, or a logical/0-1 vector of length spec$n_participants",
           call. = FALSE)
    }
    if (any(resolved_final_mask & !spec$last_shared_mask)) {
      stop("final_mask must be monotone with spec$censoring", call. = FALSE)
    }
  }

  bin_path <- .margotrs_locate_bin(bin = bin)
  ver_info <- .margotrs_query_version(bin_path)
  out_dir <- .margotrs_assert_external_dir(out_dir, allow_in_repo = allow_in_repo)
  if (!is.null(checkpoint_dir)) checkpoint_dir <- .margotrs_assert_external_dir(checkpoint_dir, allow_in_repo = allow_in_repo)
  if (!is.null(law_store_dir)) law_store_dir <- .margotrs_assert_external_dir(law_store_dir, allow_in_repo = allow_in_repo)
  if (!is.null(checkpoint_dir) && !is.null(law_store_dir) && .margotrs_paths_nest(checkpoint_dir, law_store_dir)) {
    stop("--law-store-dir and --checkpoint-dir must not nest inside each other", call. = FALSE)
  }
  manifest_path <- file.path(out_dir, "manifest.json")
  if (.margotrs_link(manifest_path) || dir.exists(manifest_path)) {
    stop("manifest.json path is a symbolic link or directory: ", manifest_path, call. = FALSE)
  }
  if (!overwrite && file.exists(manifest_path)) {
    stop("output exists: ", manifest_path, call. = FALSE)
  }
  if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE) && !dir.exists(out_dir)) {
    stop("cannot create output directory: ", out_dir, call. = FALSE)
  }
  root_lock <- .margotrs_acquire_root_lock(out_dir)
  on.exit(unlink(root_lock, recursive = TRUE, expand = FALSE), add = TRUE)
  if (!overwrite && file.exists(manifest_path)) {
    stop("output exists: ", manifest_path, call. = FALSE)
  }
  if (overwrite && file.exists(manifest_path) && unlink(manifest_path, expand = FALSE) != 0L) {
    stop("cannot retire previous manifest.json in ", out_dir, call. = FALSE)
  }

  cfg <- list(
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    root_seed = seed,
    combiner = combiner,
    all_zero_policy = all_zero_policy,
    exposure = exp_lib,
    record_timings = record_timings,
    report_detail = report_detail,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law
  )
  if (!is.null(trim)) {
    cfg$trim <- as.numeric(trim)
    if (!identical(trim_scope, "pooled_all")) cfg$trim_scope <- trim_scope
  }
  if (!is.null(spec$censoring) && spec$waves >= 2L) {
    cfg$observation <- learners$observation
  }
  if (!is.null(resolved_final_mask)) {
    if (!is.null(learners$observation_final)) {
      cfg$observation_final <- learners$observation_final
    } else if (is.null(cfg$observation)) {
      cfg$observation <- learners$observation
    }
  }

  run <- .margotrs_execute_staged(
    command = "positivity",
    write_input_fn = function(dest) {
      .margotrs_stream_positivity_input(dest, spec, exposure_domain, compiled_policies, cfg,
                                        final_mask = resolved_final_mask)
    },
    out_dir = out_dir,
    checkpoint_dir = checkpoint_dir,
    law_store_dir = law_store_dir,
    threads = threads,
    report_detail = report_detail,
    retain_input_json = retain_input_json,
    overwrite = overwrite,
    allow_in_repo = allow_in_repo,
    bin = bin_path
  )

  run_id <- .margotrs_new_run_id()
  metadata <- list(
    contract_version = "1.0.0",
    run_id = run_id,
    engine_version = ver_info$engine_version,
    package_version = .margotrs_pkg_version(),
    waves = spec$waves,
    outer_folds = as.integer(folds),
    inner_folds = as.integer(inner_folds),
    learner_presets = learners$presets,
    n_participants = spec$n_participants,
    independent_units = spec$independent_units,
    sampling_unit = spec$sampling_unit,
    cohort_digest = as.character(.margotrs_or(run$summary$cohort_digest, "")),
    fold_digest = as.character(.margotrs_or(run$summary$fold_digest, "")),
    cohort_design_digest = .margotrs_cohort_design_digest(
      spec$participant_ids,
      if (!is.null(spec$weight)) spec$data[[spec$weight]] else NULL,
      spec$cluster_ids
    ),
    policies = names(compiled_policies),
    exposure_type = .margotrs_or(spec$exposure_type, "discrete"),
    exposure_domain = as.integer(exposure_domain),
    trim = trim,
    trim_scope = trim_scope,
    has_final_mask = !is.null(resolved_final_mask),
    seed = seed,
    report_detail = report_detail,
    record_timings = record_timings,
    retain_input_json = retain_input_json
  )
  paths <- c(run$paths, list(out_dir = out_dir, manifest = manifest_path,
                             law_store_dir = law_store_dir, checkpoint_dir = checkpoint_dir))
  res <- .margotrs_assemble_positivity(run, metadata = metadata, paths = paths)
  .margotrs_write_manifest(list(
    contract_version = "1.0.0",
    run_id = run_id,
    kind = "lmtp_positivity",
    status = res$status$overall,
    metadata = metadata,
    law_store_dir = law_store_dir,
    checkpoint_dir = checkpoint_dir
  ), out_dir, overwrite = overwrite)
  res
}

#' Estimate paired two-arm LMTP effects (`T = 1..64`)
#'
#' Fits one or more modified treatment policies paired against a reference
#' policy (natural course by default) across one or more outcomes via the
#' schema-v2 Rust batch engine. Streams cohort data column-by-column in bounded
#' memory, reuses shared exposure and pre-terminal observation laws across
#' policies via `law_store_dir`, writes an atomic `manifest.json` for lossless
#' reloading via [margotrs_read()], and returns a lean disk-backed
#' `"margotrs_fit"` object (without loading EIFs into R memory).
#'
#' Both `fail_on_degraded_exposure_law` and `fail_on_degraded_nuisance_law`
#' default to `TRUE`, paired with `continue_on_outcome_error = TRUE` so
#' outcome-specific degradation isolates cleanly while shared exposure or
#' pre-terminal observation degradation aborts fatally with candidate
#' diagnostics.
#'
#' @param spec A [margotrs_lmtp_spec()] object with `T = 1..64` declared
#'   exposures (not censoring-only).
#' @param outcomes Character vector of unique outcome column names.
#' @param outcome_kinds `"continuous"` or `"binary"` (scalar or named vector
#'   covering `outcomes`).
#' @param policies Named list of `"margotrs_lmtp_policy"` objects (or a single
#'   policy object).
#' @param reference Optional identity reference policy: `NULL` (natural course,
#'   default), an identity `"margotrs_lmtp_policy"` object, or a length-1 named
#'   list `list(label = identity_policy)` to customise the reference label.
#'   For contrasts between two non-identity policies, use
#'   [margotrs_lmtp_policy_mean()] and [margotrs_contrast()].
#' @param outcome_data Optional separate `data.frame` containing `spec$id`,
#'   `outcomes`, and optional `final_masks`, aligned 1-to-1 by participant ID.
#' @param final_masks Optional `NULL` (derived as `!is.na(y)`), single column
#'   name, or uniquely named character vector of `R_{T+1}` mask columns.
#' @param learners A [margotrs_lmtp_learners()] object.
#' @param folds,inner_folds Outer and inner cross-validation fold counts.
#' @param trim Pooled inverse-probability weight cap quantile in `(0, 1]`.
#' @param nesting_depth_limit Optional integer nesting depth limit in `0..(T-1)`.
#' @param inference `"interval_required"` (default), `"point_allowed"`, or
#'   `"point_only"`.
#' @param request_risk_ratio Optional `NULL`, logical scalar, or uniquely named
#'   logical vector requesting multiplicative ratios for continuous outcomes
#'   (binary outcomes always compute risk ratios in paired mode).
#' @param combiner `"simplex"` or `"normalised_nnls"`.
#' @param seed Explicit non-negative integer seed.
#' @param threads Optional positive integer Rust thread count.
#' @param out_dir Output directory (outside Git checkouts unless
#'   `allow_in_repo = TRUE`).
#' @param checkpoint_dir,law_store_dir Optional checkpoint and shared law store
#'   directories (`law_store_dir` defaults to `file.path(out_dir, ".law_store")`).
#' @param report_detail `"eif"` (default), `"scores"` (retains compact arm
#'   participant scores and outer fold membership alongside EIFs for
#'   heterogeneity analyses), `"compact"`, or `"full"`.
#' @param continue_on_outcome_error Logical flag (default `TRUE`).
#' @param fail_on_degraded_exposure_law,fail_on_degraded_nuisance_law Logical
#'   flags (default `TRUE`).
#' @param record_timings Logical flag (default `FALSE`).
#' @param retain_input_json Logical flag (default `FALSE`).
#' @param overwrite,allow_in_repo Directory safety guards.
#' @param bin Optional path to the `margot-rs` executable.
#' @param trim_scope Quantile population for `trim`: `"pooled_all"` (default,
#'   all rows and occasions including structural zeros), `"pooled_positive"`
#'   (strictly positive step factors pooled across occasions), or
#'   `"per_occasion_positive"` (strictly positive step factors per occasion).
#'   Canonicalises to `"pooled_all"` when `trim = 1.0`.
#' @return A lean disk-backed `"margotrs_fit"` (`"margotrs_lmtp_paired"`)
#'   object.
#' @examples
#' \donttest{
#' if (isTRUE(tryCatch(margotrs_version()$compatible, error = function(e) FALSE))) {
#'   df <- data.frame(
#'     id = paste0("p", 1:40), w = seq(-1, 1, length.out = 40),
#'     a1 = rep(0:1, 20),
#'     y = seq(-1, 1, length.out = 40) + rep(c(0, 0.5), 20)
#'   )
#'   spec <- margotrs_lmtp_spec(df, id = "id", exposures = "a1",
#'                              exposure_domain = 0:1, baseline = "w")
#'   out <- tempfile("margotrs-paired-")
#'   fit <- margotrs_lmtp_paired(
#'     spec, outcomes = "y", outcome_kinds = c(y = "continuous"),
#'     policies = list(treat = margotrs_lmtp_policy_static(1L)),
#'     learners = margotrs_lmtp_learners(
#'       "linear", exposure_preset = "exposure_linear",
#'       observation = list(list(algorithm = "mean"))
#'     ),
#'     folds = 2L, inner_folds = 2L, seed = 42L, out_dir = out
#'   )
#'   margotrs_effects(fit)
#'   unlink(out, recursive = TRUE)
#' }
#' }
#' @export
margotrs_lmtp_paired <- function(
  spec,
  outcomes,
  outcome_kinds,
  policies,
  reference = NULL,
  outcome_data = NULL,
  final_masks = NULL,
  learners = margotrs_lmtp_learners(),
  folds = 10L,
  inner_folds = 5L,
  trim = 0.999,
  trim_scope = "pooled_all",
  nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  request_risk_ratio = NULL,
  combiner = c("simplex", "normalised_nnls"),
  seed,
  threads = NULL,
  out_dir,
  checkpoint_dir = NULL,
  law_store_dir = NULL,
  report_detail = c("eif", "scores", "compact", "full"),
  continue_on_outcome_error = TRUE,
  fail_on_degraded_exposure_law = TRUE,
  fail_on_degraded_nuisance_law = TRUE,
  record_timings = FALSE,
  retain_input_json = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = NULL
) {
  ref_policy <- NULL
  ref_name <- "natural"
  if (!is.null(reference)) {
    if (inherits(reference, "margotrs_lmtp_policy")) {
      ref_policy <- reference
      ref_name <- "reference"
    } else if (is.list(reference) && length(reference) == 1L &&
               !is.null(names(reference)) && !is.na(names(reference)[[1L]]) &&
               nzchar(trimws(names(reference)[[1L]])) &&
               inherits(reference[[1L]], "margotrs_lmtp_policy")) {
      ref_name <- trimws(names(reference)[[1L]])
      ref_policy <- reference[[1L]]
    } else {
      stop("reference must be NULL, a margotrs_lmtp_policy object, or a length-1 named list of one policy", call. = FALSE)
    }
  }
  .margotrs_run_lmtp_workflow(
    spec = spec,
    outcomes = outcomes,
    outcome_kinds = outcome_kinds,
    policies = policies,
    reference_policy = ref_policy,
    reference_name = ref_name,
    single_arm = FALSE,
    outcome_data = outcome_data,
    final_masks = final_masks,
    learners = learners,
    folds = folds,
    inner_folds = inner_folds,
    trim = trim,
    nesting_depth_limit = nesting_depth_limit,
    inference = inference,
    request_risk_ratio = request_risk_ratio,
    combiner = combiner,
    seed = seed,
    threads = threads,
    out_dir = out_dir,
    checkpoint_dir = checkpoint_dir,
    law_store_dir = law_store_dir,
    report_detail = report_detail,
    retain_stage_predictions = FALSE,
    continue_on_outcome_error = continue_on_outcome_error,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law,
    record_timings = record_timings,
    retain_input_json = retain_input_json,
    overwrite = overwrite,
    allow_in_repo = allow_in_repo,
    bin = bin,
    trim_scope = trim_scope
  )
}

#' Estimate single-arm LMTP policy means (`T = 1..64` and censoring-only)
#'
#' Fits one or more single-arm policy means via the schema-v2 Rust single-arm
#' batch engine. Supports `T = 1..64` occasions, `T = 1` censoring-only
#' estimation (pass a [margotrs_lmtp_spec()] with `exposures = NULL` and leave
#' `policies = NULL`), and optional held-out `stage_predictions` retention
#' (`retain_stage_predictions = TRUE` with `report_detail = "full"`).
#'
#' @inheritParams margotrs_lmtp_paired
#' @param spec A [margotrs_lmtp_spec()] object (`T = 1..64`, including
#'   `exposures = NULL` censoring-only specs).
#' @param policies Named list of `"margotrs_lmtp_policy"` objects, a single
#'   policy object, or `NULL` when `spec` is censoring-only.
#' @param retain_stage_predictions Logical flag (default `FALSE`); requires
#'   `report_detail = "full"`.
#' @return A lean disk-backed `"margotrs_fit"` (`"margotrs_lmtp_policy_mean"`)
#'   object.
#' @examples
#' \donttest{
#' if (isTRUE(tryCatch(margotrs_version()$compatible, error = function(e) FALSE))) {
#'   df <- data.frame(
#'     id = paste0("p", 1:40), w = seq(-1, 1, length.out = 40),
#'     a1 = rep(0:1, 20),
#'     y = seq(-1, 1, length.out = 40) + rep(c(0, 0.5), 20)
#'   )
#'   spec <- margotrs_lmtp_spec(df, id = "id", exposures = "a1",
#'                              exposure_domain = 0:1, baseline = "w")
#'   out <- tempfile("margotrs-pm-")
#'   fit <- margotrs_lmtp_policy_mean(
#'     spec, outcomes = "y", outcome_kinds = c(y = "continuous"),
#'     policies = list(treat = margotrs_lmtp_policy_static(1L)),
#'     learners = margotrs_lmtp_learners(
#'       "linear", exposure_preset = "exposure_linear",
#'       observation = list(list(algorithm = "mean"))
#'     ),
#'     folds = 2L, inner_folds = 2L, seed = 42L, out_dir = out
#'   )
#'   margotrs_effects(fit)
#'   unlink(out, recursive = TRUE)
#' }
#' }
#' @export
margotrs_lmtp_policy_mean <- function(
  spec,
  outcomes,
  outcome_kinds,
  policies = NULL,
  outcome_data = NULL,
  final_masks = NULL,
  learners = margotrs_lmtp_learners(),
  folds = 10L,
  inner_folds = 5L,
  trim = 0.999,
  trim_scope = "pooled_all",
  nesting_depth_limit = NULL,
  inference = c("interval_required", "point_allowed", "point_only"),
  combiner = c("simplex", "normalised_nnls"),
  seed,
  threads = NULL,
  out_dir,
  checkpoint_dir = NULL,
  law_store_dir = NULL,
  report_detail = c("eif", "scores", "compact", "full"),
  retain_stage_predictions = FALSE,
  continue_on_outcome_error = TRUE,
  fail_on_degraded_exposure_law = TRUE,
  fail_on_degraded_nuisance_law = TRUE,
  record_timings = FALSE,
  retain_input_json = FALSE,
  overwrite = FALSE,
  allow_in_repo = FALSE,
  bin = NULL
) {
  .margotrs_run_lmtp_workflow(
    spec = spec,
    outcomes = outcomes,
    outcome_kinds = outcome_kinds,
    policies = policies,
    reference_policy = NULL,
    reference_name = NA_character_,
    single_arm = TRUE,
    outcome_data = outcome_data,
    final_masks = final_masks,
    learners = learners,
    folds = folds,
    inner_folds = inner_folds,
    trim = trim,
    nesting_depth_limit = nesting_depth_limit,
    inference = inference,
    request_risk_ratio = NULL,
    combiner = combiner,
    seed = seed,
    threads = threads,
    out_dir = out_dir,
    checkpoint_dir = checkpoint_dir,
    law_store_dir = law_store_dir,
    report_detail = report_detail,
    retain_stage_predictions = retain_stage_predictions,
    continue_on_outcome_error = continue_on_outcome_error,
    fail_on_degraded_exposure_law = fail_on_degraded_exposure_law,
    fail_on_degraded_nuisance_law = fail_on_degraded_nuisance_law,
    record_timings = record_timings,
    retain_input_json = retain_input_json,
    overwrite = overwrite,
    allow_in_repo = allow_in_repo,
    bin = bin,
    trim_scope = trim_scope
  )
}

#' @export
print.margotrs_fit <- function(x, ...) {
  n_pol <- length(x$metadata$policies)
  n_out <- length(x$metadata$outcomes)
  n_fail <- nrow(x$status$failed_outcomes)
  mode_str <- if (identical(x$metadata$estimation_mode, "single_arm")) "policy_mean" else "paired"
  cat("margotrs LMTP ", mode_str, " fit (", n_pol, if (n_pol == 1L) " policy" else " policies", ", ",
      n_out, if (n_out == 1L) " outcome" else " outcomes",
      if (n_fail > 0L) paste0(", ", n_fail, " failed") else "", ")\n", sep = "")
  scope_str <- if (!is.null(x$metadata$trim_scope) && !identical(x$metadata$trim_scope, "pooled_all")) {
    paste0(" (", x$metadata$trim_scope, ")")
  } else {
    ""
  }
  cat("Trim ", x$metadata$trim, scope_str, "  detail = ", x$metadata$report_detail,
      "  waves = ", x$metadata$waves, "  status = ", x$status$overall, "\n", sep = "")

  target_est <- if (identical(x$metadata$estimation_mode, "single_arm")) "policy_mean" else "difference"
  rows <- x$estimates[x$estimates$estimand == target_est, , drop = FALSE]
  if (nrow(rows)) {
    for (i in seq_len(nrow(rows))) {
      r <- rows[i, ]
      ci <- if (identical(r$interval_status, "unavailable") || is.na(r$ci_low)) {
        paste0("95% CI unavailable", if (!is.na(r$unavailable_reasons)) paste0(": ", r$unavailable_reasons) else "")
      } else {
        badge <- if (identical(r$interval_status, "approximate_binding_trim")) " [approximate_binding_trim]" else ""
        paste0("95% CI [", format(r$ci_low, digits = 5L), ", ", format(r$ci_high, digits = 5L), "]", badge)
      }
      label <- if (target_est == "difference") "diff = " else "mean = "
      cat("  ", r$policy, " / ", r$outcome, "  ", label, format(r$estimate, digits = 5L),
          "  SE ", if (is.na(r$std_error)) "unavailable" else format(r$std_error, digits = 5L),
          "  ", ci, "\n", sep = "")
    }
  }
  if (nrow(x$status$degraded_exposure_laws) > 0L) {
    cat("Warning: ", nrow(x$status$degraded_exposure_laws), " degraded exposure law record(s).\n", sep = "")
  }
  if (nrow(x$status$degraded_nuisance_laws) > 0L) {
    cat("Warning: ", nrow(x$status$degraded_nuisance_laws), " degraded nuisance law record(s).\n", sep = "")
  }
  if (n_fail > 0L) {
    cat("Failed outcomes (", n_fail, "):\n", sep = "")
    for (i in seq_len(n_fail)) {
      cat("  ", x$status$failed_outcomes$policy[[i]], " / ", x$status$failed_outcomes$outcome[[i]],
          " [", x$status$failed_outcomes$stage[[i]], "]: ", x$status$failed_outcomes$error[[i]], "\n", sep = "")
    }
  }
  invisible(x)
}

#' @export
print.margotrs_positivity <- function(x, ...) {
  s <- x$diagnostics$summary
  cat("margotrs LMTP positivity audit\n")
  cat("  ", s$n_participants[[1L]], " participants, ", s$occasions[[1L]], " exposure occasions, ",
      s$independent_units[[1L]], " independent units\n", sep = "")
  if (nrow(x$policies)) {
    for (i in seq_len(nrow(x$policies))) {
      r <- x$policies[i, ]
      br <- if (is.na(r$blocking_reasons) || !nzchar(r$blocking_reasons)) "none" else r$blocking_reasons
      cat("  ", r$policy_name, " (", r$policy_kind, ")  blocking: ", br, "\n", sep = "")
    }
  }
  if (nrow(x$status$degraded_exposure_laws) > 0L) {
    cat("Warning: ", nrow(x$status$degraded_exposure_laws), " degraded exposure law record(s).\n", sep = "")
  }
  if (nrow(x$status$degraded_nuisance_laws) > 0L) {
    cat("Warning: ", nrow(x$status$degraded_nuisance_laws), " degraded nuisance law record(s).\n", sep = "")
  }
  invisible(x)
}
