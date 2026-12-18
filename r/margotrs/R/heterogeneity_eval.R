# baseline policy heterogeneity (stage 2): cluster-disjoint splitting,
# held-out fixed policy-value evaluation, and held-out prioritisation /
# targeting evaluation (Propositions 5 and 6)

.margotrs_cluster_sum <- function(vec, cl_int, n_units, n_obs) {
  if (n_units == n_obs) {
    as.numeric(vec)
  } else {
    drop(rowsum(as.numeric(vec), cl_int, reorder = FALSE))
  }
}

.margotrs_eval_require_paired <- function(sc, caller) {
  if (!identical(sc$estimand, "difference") || is.null(sc$action_scores)) {
    stop(caller, " requires paired contrast scores (estimand = 'difference' with control and treated action_scores)",
         call. = FALSE)
  }
  invisible(NULL)
}

.margotrs_parse_binary_assign <- function(vec, col_name) {
  if (!is.null(dim(vec)) || !length(vec)) {
    stop("assign column '", col_name, "' must be a nonempty vector", call. = FALSE)
  }
  if (anyNA(vec)) {
    stop("assign column '", col_name, "' contains missing value(s)", call. = FALSE)
  }
  if (is.logical(vec)) return(as.numeric(vec))
  if (is.numeric(vec)) {
    if (any(!is.finite(vec)) || any(!(vec %in% c(0, 1)))) {
      stop("numeric assign column '", col_name, "' must contain only 0 and 1", call. = FALSE)
    }
    return(as.numeric(vec))
  }
  if (is.character(vec) || is.factor(vec)) {
    ch <- as.character(vec)
    if (any(!(ch %in% c("control", "treated")))) {
      stop("character/factor assign column '", col_name, "' must contain only 'control' and 'treated'", call. = FALSE)
    }
    return(as.numeric(ch == "treated"))
  }
  stop("assign column '", col_name, "' must be logical, 0/1 numeric, or 'control'/'treated'", call. = FALSE)
}

.margotrs_verify_dev_disjoint <- function(
  eval_sc, eval_aligned, dev_scores, dev_data,
  dev_id, dev_weight, dev_cluster, eval_cluster_supplied,
  allow_partial, allow_degraded, allow_trimmed, bin
) {
  if (is.null(dev_scores) && is.null(dev_data)) {
    return(list(disjointness = "unverified", dev_sc = NULL, dev_aligned = NULL,
                dev_weight = NULL, dev_row_idx = NULL))
  }
  dev_sc <- NULL
  dev_aligned <- NULL
  if (!is.null(dev_scores)) {
    dev_sc <- .margotrs_resolve_scores_arg(
      dev_scores, outcome = eval_sc$outcome, policy = eval_sc$policy,
      reference = eval_sc$reference, ref = NULL, arm = NULL,
      allow_partial = allow_partial, allow_degraded = allow_degraded,
      allow_trimmed = allow_trimmed, bin = bin
    )
    .margotrs_eval_require_paired(dev_sc, "dev_scores")
    if (!identical(dev_sc$outcome_kind, eval_sc$outcome_kind)) {
      stop("dev_scores outcome_kind does not match evaluation scores", call. = FALSE)
    }
    if (!identical(is.null(dev_sc$survival_meta), is.null(eval_sc$survival_meta))) {
      stop("dev_scores and evaluation scores must both be survival scores or both be non-survival scores", call. = FALSE)
    }
    if (!is.null(dev_sc$survival_meta)) {
      dm <- dev_sc$survival_meta
      em <- eval_sc$survival_meta
      if (!identical(dm$estimand, em$estimand) ||
          !identical(dm$horizon, em$horizon) ||
          !identical(isTRUE(dm$has_competing), isTRUE(em$has_competing))) {
        stop("dev_scores survival estimand, horizon, or competing-risks design does not match evaluation scores",
             call. = FALSE)
      }
      if (dm$estimand %in% c("rmst", "rmtl")) {
        if (!identical(as.integer(dm$horizons), as.integer(em$horizons)) ||
            length(dm$interval_widths) != length(em$interval_widths) ||
            (length(dm$interval_widths) > 0L && max(abs(dm$interval_widths - em$interval_widths)) > 1e-12)) {
          stop("dev_scores survival horizons or interval_widths do not match evaluation scores", call. = FALSE)
        }
      }
    }
    if (!is.null(dev_sc$policy_definition) && !is.null(eval_sc$policy_definition) &&
        !is.na(dev_sc$policy_definition) && !is.na(eval_sc$policy_definition) &&
        !identical(dev_sc$policy_definition, eval_sc$policy_definition)) {
      stop("dev_scores policy definition does not match evaluation scores", call. = FALSE)
    }
    if (!is.null(dev_sc$reference_definition) && !is.null(eval_sc$reference_definition) &&
        !is.na(dev_sc$reference_definition) && !is.na(eval_sc$reference_definition) &&
        !identical(dev_sc$reference_definition, eval_sc$reference_definition)) {
      stop("dev_scores reference policy definition does not match evaluation scores", call. = FALSE)
    }
    if (length(intersect(eval_sc$id, dev_sc$id)) > 0L) {
      stop("development and evaluation participant identifiers overlap", call. = FALSE)
    }
  }

  eval_has_cl <- identical(eval_sc$sampling_unit, "cluster") || isTRUE(eval_cluster_supplied)
  dev_is_cl <- !is.null(dev_sc) && identical(dev_sc$sampling_unit, "cluster")
  needs_cl_check <- eval_has_cl || dev_is_cl || !is.null(dev_cluster)
  dev_cl_checked <- FALSE
  dev_w <- NULL
  dev_row_idx <- NULL
  if (!is.null(dev_data)) {
    if (!is.data.frame(dev_data) || !nrow(dev_data)) {
      stop("dev_data must be a nonempty data.frame", call. = FALSE)
    }
    if (eval_has_cl && is.null(dev_cluster)) {
      stop("dev_cluster column is required to verify cluster disjointness against clustered evaluation scores",
           call. = FALSE)
    }
    if (!is.null(dev_sc)) {
      dev_aligned <- .margotrs_align_and_reconcile(
        dev_sc, dev_data, id = dev_id, weight = dev_weight,
        cluster = if (dev_is_cl) dev_cluster else NULL,
        target_col = NULL, target_label = NULL
      )
      dev_ids <- dev_sc$id
      dev_w <- dev_aligned$weight
      raw_dev_ids <- .margotrs_format_ids(dev_data[[dev_id]], paste0("dev_data$", dev_id))
      dev_row_idx <- if (identical(raw_dev_ids, dev_ids)) NULL else match(dev_ids, raw_dev_ids)
      if (!is.null(dev_cluster)) {
        .margotrs_col(dev_data, dev_cluster, "dev_cluster")
        dev_cl <- .margotrs_format_ids(dev_data[[dev_cluster]], paste0("dev_data$", dev_cluster))
      } else {
        dev_cl <- dev_aligned$cluster_id
      }
    } else {
      .margotrs_col(dev_data, dev_id, "dev_id")
      dev_ids <- .margotrs_format_ids(dev_data[[dev_id]], paste0("dev_data$", dev_id))
      if (anyDuplicated(dev_ids)) stop("duplicated participant identifiers in dev_data$", dev_id, call. = FALSE)
      if (length(intersect(eval_sc$id, dev_ids)) > 0L) {
        stop("development and evaluation participant identifiers overlap", call. = FALSE)
      }
      if (is.null(dev_weight)) {
        dev_w <- rep(1.0, nrow(dev_data))
      } else {
        .margotrs_col(dev_data, dev_weight, "dev_weight")
        dev_w <- dev_data[[dev_weight]]
        if (!is.numeric(dev_w) || !is.null(dim(dev_w)) || any(!is.finite(dev_w)) || any(dev_w <= 0)) {
          stop("dev_weight column '", dev_weight, "' must contain strictly positive finite numeric values", call. = FALSE)
        }
        dev_w <- as.numeric(dev_w)
      }
      if (!is.null(dev_cluster)) {
        .margotrs_col(dev_data, dev_cluster, "dev_cluster")
        dev_cl <- .margotrs_format_ids(dev_data[[dev_cluster]], paste0("dev_data$", dev_cluster))
      } else {
        dev_cl <- dev_ids
      }
    }
    if (eval_has_cl && !is.null(dev_cluster)) {
      if (length(intersect(eval_aligned$cluster_id, dev_cl)) > 0L) {
        stop("development and evaluation clusters overlap", call. = FALSE)
      }
      dev_cl_checked <- TRUE
    }
  }

  disj <- if (needs_cl_check) {
    if (dev_cl_checked) "verified_ids_clusters" else "verified_ids"
  } else {
    "verified_ids_clusters"
  }
  list(
    disjointness = disj,
    dev_sc = dev_sc,
    dev_aligned = dev_aligned,
    dev_weight = dev_w,
    dev_row_idx = dev_row_idx
  )
}

.margotrs_marginal_leverage <- function(aligned, base_avail) {
  lev <- .margotrs_leverage_mat(
    matrix(aligned$marginal_u_scaled, ncol = 1L),
    if (base_avail) aligned$n_clusters else 0L
  )
  list(
    max_unit_variance_share = lev$max_unit_variance_share[[1L]],
    top_1pct_variance_share = lev$top_1pct_variance_share[[1L]],
    variance_n_eff = lev$variance_n_eff[[1L]]
  )
}

#' Deterministically split a cohort into cluster-disjoint development and evaluation halves
#'
#' Partitions unique canonical cluster identifiers (or participant identifiers
#' when `cluster = NULL`) into disjoint `"development"` and `"evaluation"`
#' cohorts **before** nuisance fitting. Cluster IDs are sorted in
#' locale-independent radix order prior to seeded sampling so row order in
#' `data` cannot change the split.
#'
#' Fit `margot-rs` separately on the development and evaluation subsets so
#' evaluation outcomes never enter development nuisance fits, policy rules, or
#' prioritisation models.
#'
#' @param data Nonempty `data.frame` containing `id` and optional `cluster`.
#' @param id Single column name of unique participant identifiers in `data`
#'   (default `"id"`).
#' @param cluster Optional single column name of cluster identifiers in `data`.
#'   When `NULL`, each participant is treated as its own cluster.
#' @param prop Numeric scalar in `(0, 1)` giving the target proportion of
#'   clusters assigned to development (default `0.5`).
#' @param seed Single finite integer seed governing the cluster draw (default
#'   `1L`). Restores `.Random.seed` on exit.
#' @return An object of class `"margotrs_cluster_split"` containing
#'   participant-keyed `split` labels, row indices, participant IDs, and
#'   disjoint cluster sets.
#' @examples
#' df <- data.frame(
#'   id = paste0("p", 1:12),
#'   cl = rep(paste0("c", 1:6), each = 2)
#' )
#' sp <- margotrs_split_clusters(df, id = "id", cluster = "cl", seed = 1L)
#' print(sp)
#' @export
margotrs_split_clusters <- function(data, id = "id", cluster = NULL, prop = 0.5, seed = 1L) {
  if (!is.data.frame(data) || !nrow(data)) {
    stop("data must be a nonempty data.frame", call. = FALSE)
  }
  .margotrs_col(data, id, "id")
  if (!is.numeric(prop) || length(prop) != 1L || !is.null(dim(prop)) ||
      !is.finite(prop) || prop <= 0 || prop >= 1) {
    stop("prop must be a single finite number strictly between 0 and 1", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L || !is.null(dim(seed)) ||
      !is.finite(seed) || abs(seed) > .Machine$integer.max || seed != as.integer(seed)) {
    stop("seed must be a single finite 32-bit integer", call. = FALSE)
  }
  seed_int <- as.integer(seed)

  pid <- .margotrs_format_ids(data[[id]], paste0("data$", id))
  if (anyDuplicated(pid)) stop("duplicated participant identifiers in data$", id, call. = FALSE)
  if (is.null(cluster)) {
    cid <- pid
  } else {
    .margotrs_col(data, cluster, "cluster")
    cid <- .margotrs_format_ids(data[[cluster]], paste0("data$", cluster))
  }

  u_cl <- sort(unique(cid), method = "radix")
  n_cl <- length(u_cl)
  if (n_cl < 2L) stop("at least two distinct clusters are required to split", call. = FALSE)
  n_dev <- as.integer(round(prop * n_cl))
  if (n_dev < 1L || n_dev >= n_cl) {
    stop("prop = ", prop, " with ", n_cl, " clusters leaves an empty split", call. = FALSE)
  }

  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (had_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  on.exit({
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(seed_int)
  rng_kind <- RNGkind()
  dev_idx <- sample.int(n_cl, size = n_dev, replace = FALSE)
  dev_cl <- sort(u_cl[dev_idx], method = "radix")
  eval_cl <- sort(u_cl[-dev_idx], method = "radix")

  is_dev <- cid %in% dev_cl
  split_lbl <- ifelse(is_dev, "development", "evaluation")

  structure(
    list(
      id = pid,
      cluster = cid,
      split = split_lbl,
      development_rows = which(is_dev),
      evaluation_rows = which(!is_dev),
      development_ids = pid[is_dev],
      evaluation_ids = pid[!is_dev],
      development_clusters = dev_cl,
      evaluation_clusters = eval_cl,
      n_development = as.integer(sum(is_dev)),
      n_evaluation = as.integer(sum(!is_dev)),
      n_development_clusters = length(dev_cl),
      n_evaluation_clusters = length(eval_cl),
      prop = as.numeric(prop),
      seed = seed_int,
      rng_kind = rng_kind
    ),
    class = "margotrs_cluster_split"
  )
}

#' @export
print.margotrs_cluster_split <- function(x, ...) {
  cat("margotrs cluster-disjoint split (seed = ", x$seed, ", prop = ", x$prop, ")\n", sep = "")
  cat("  development: ", x$n_development, " participants in ", x$n_development_clusters, " clusters\n", sep = "")
  cat("  evaluation:  ", x$n_evaluation, " participants in ", x$n_evaluation_clusters, " clusters\n", sep = "")
  invisible(x)
}

#' Evaluate a fixed binary policy rule on held-out evaluation scores
#'
#' Estimates weighted gross value, benefit-threshold cost, net value, and
#' paired net-value gains over universal control and universal treatment for a
#' fixed binary baseline policy rule `assign` on evaluation-cohort paired
#' scores under Proposition 5.
#'
#' Subtracting `threshold` from the treated arm score before weighting matches
#' `margot::margot_policy_value_threshold()` and
#' `margot::margot_policy_tree_evaluate()`. Both uniform arm values and the
#' marginal contrast are reconciled against the evaluation engine report. When
#' `dev_scores` (and `dev_data` for clustered cohorts) are supplied,
#' participant-ID and cluster-ID disjointness are verified explicitly.
#'
#' Analytic cluster-robust asymptotic intervals condition on the frozen policy
#' rule and threshold; they do not include rule-learning uncertainty or
#' first-order fitted evaluation nuisance error. Each paired net-value gain
#' decomposes identically into a heterogeneity term
#' `p * (1 - p) * (theta_1 - theta_0)` plus a threshold-gap term
#' (`p * (theta_eval - threshold)` vs universal control and
#' `-(1 - p) * (theta_eval - threshold)` vs universal treatment). When
#' `threshold` is an estimated development ATE, beating one comparator alone
#' can reflect threshold estimation error under homogeneous effects; test effect
#' heterogeneity directly via the between-stratum contrast in
#' [margotrs_subgroups()] or require positive gain against both universal
#' comparators.
#'
#' To upgrade an external policy-tree evaluation (such as from
#' `margot::margot_policy_tree_evaluate()`) to cluster-robust longitudinal
#' inference, predict actions on the evaluation covariates outside this
#' function, map the recorded treatment column (`action_id == ev$threshold$treatment_column`)
#' into a binary column aligned by `id`, and pass `threshold = ev$threshold$value`.
#'
#' @param x A paired `"margotrs_scores"` object (`estimand = "difference"`),
#'   `"margotrs_fit"` object, or saved output directory.
#' @param data `data.frame` containing evaluation baseline columns (`id`,
#'   `assign`, and optional `weight` and `cluster`).
#' @param assign Single column name in `data` containing fixed binary policy
#'   assignments (`0`/`1`, `FALSE`/`TRUE`, or `"control"`/`"treated"`, with no
#'   missing values).
#' @param threshold Single finite numeric benefit threshold in benefit units
#'   (default `0`). Under `direction = "higher"`, `threshold` is subtracted from
#'   the treated arm reward (`dev_scores$marginal_point` for a development-ATE
#'   threshold); under `direction = "lower"`, positive `threshold` is the
#'   minimum required risk/harm reduction and enters `values$net_value` as added
#'   harm (`-dev_scores$marginal_point` for a development-ATE threshold).
#' @param threshold_source Optional single non-empty character label recording
#'   how `threshold` was specified (for example `"fixed"` or `"development_ate"`);
#'   defaults to `"zero"` when `threshold == 0` and `"fixed"` otherwise.
#' @param id Single column name of participant identifiers in `data`
#'   (default `"id"`).
#' @param weight Optional single column name of strictly positive finite
#'   baseline weights in `data` (applied once).
#' @param cluster Optional single column name of independent sampling clusters
#'   in `data` (required when the fitted report uses cluster sampling).
#' @param dev_scores Optional development `"margotrs_scores"`, `"margotrs_fit"`,
#'   or output directory used to verify participant-ID disjointness and
#'   outcome/policy orientation. For cross-fit contrasts (`ref` fit), supply a
#'   pre-extracted development `"margotrs_scores"` object.
#' @param dev_data Optional development `data.frame` used to verify cluster-ID
#'   disjointness (required alongside `dev_scores` to certify cluster separation
#'   on clustered cohorts).
#' @param dev_id,dev_weight,dev_cluster Column names in `dev_data` (defaulting
#'   to `id`, `weight`, and `cluster`).
#' @param outcome,policy,reference,ref Optional score selectors (used when `x`
#'   is a `"margotrs_fit"` or path).
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded,allow_trimmed Logical override flags
#'   (all default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Reserved for S3 dispatch; unexpected arguments raise an error.
#' @param direction `"higher"` (default: higher outcomes are beneficial) or
#'   `"lower"` (lower outcomes are beneficial, e.g. mortality or cumulative
#'   incidence; `values$gross_value` and `values$net_value` remain on the
#'   outcome's natural scale with positive `threshold` entering `net_value` as
#'   added harm, while paired gains and `between_leaf_contrast` are oriented in
#'   benefit units so positive values favour the policy rule). Must be named.
#' @return An object of class `"margotrs_policy_value"` containing `values`,
#'   `comparisons`, `between_leaf_contrast` (cluster-sandwich estimate of
#'   \eqn{E[B \mid \pi=1] - E[B \mid \pi=0]} in benefit units; tests leaf
#'   heterogeneity, not whether the rule beats universal comparators),
#'   `marginal_leverage`, `top_leverage_units` (`unit_id` holds participant or
#'   cluster identifiers and must not be published), `reconciliation`, and
#'   `metadata`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   pv <- margotrs_policy_value(sc, data = baseline_df,
#'                               assign = "treat_rule", id = "id")
#'   print(pv)
#' }
#' }
#' @export
margotrs_policy_value <- function(x, ...) UseMethod("margotrs_policy_value")

#' @rdname margotrs_policy_value
#' @export
margotrs_policy_value.character <- function(x, ..., bin = NULL) {
  margotrs_policy_value(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_policy_value
#' @export
margotrs_policy_value.default <- function(
  x, data, assign, threshold = 0, threshold_source = NULL,
  id = "id", weight = NULL, cluster = NULL,
  dev_scores = NULL, dev_data = NULL,
  dev_id = id, dev_weight = weight, dev_cluster = cluster,
  outcome = NULL, policy = NULL, reference = NULL, ref = NULL,
  conf_level = 0.95, allow_partial = FALSE, allow_degraded = FALSE,
  allow_trimmed = FALSE, bin = NULL, ...,
  direction = c("higher", "lower")
) {
  .margotrs_reject_dots(...)
  direction <- match.arg(direction)
  s_dir <- if (identical(direction, "higher")) 1.0 else -1.0
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  .margotrs_check_conf_level(conf_level)
  if (!is.numeric(threshold) || length(threshold) != 1L || !is.null(dim(threshold)) || !is.finite(threshold)) {
    stop("threshold must be a single finite numeric scalar", call. = FALSE)
  }
  threshold <- as.numeric(threshold)
  if (is.null(threshold_source)) {
    threshold_source <- if (threshold == 0) "zero" else "fixed"
  } else if (!is.character(threshold_source) || length(threshold_source) != 1L ||
             is.na(threshold_source) || !nzchar(threshold_source)) {
    stop("threshold_source must be NULL or a single non-empty character string", call. = FALSE)
  }

  sc <- .margotrs_resolve_scores_arg(
    x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = NULL,
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )
  .margotrs_eval_require_paired(sc, "margotrs_policy_value()")

  aligned <- .margotrs_align_and_reconcile(
    sc, data, id = id, weight = weight, cluster = cluster,
    target_col = assign, target_label = "assign", reconcile_arms = TRUE
  )
  pi_vec <- .margotrs_parse_binary_assign(aligned$target, assign)
  disj <- .margotrs_verify_dev_disjoint(
    sc, aligned, dev_scores = dev_scores, dev_data = dev_data,
    dev_id = dev_id, dev_weight = dev_weight, dev_cluster = dev_cluster,
    eval_cluster_supplied = !is.null(cluster),
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )

  n_obs <- length(sc$id)
  w_share <- aligned$w_share
  cl_int <- aligned$cluster
  g_units <- aligned$n_clusters
  z <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)
  base_avail <- g_units >= 2L && !identical(sc$engine_interval_status, "unavailable")

  phi_ctrl <- sc$action_scores[, "control"]
  phi_trt <- sc$action_scores[, "treated"]
  S <- sc$score
  B <- s_dir * S

  gamma_rule_gross <- phi_ctrl + pi_vec * S
  gamma_rule_net <- phi_ctrl + pi_vec * (S - s_dir * threshold)
  gamma_ctrl_net <- phi_ctrl
  gamma_trt_net <- phi_trt - s_dir * threshold

  n_trt <- as.integer(sum(pi_vec == 1))
  n_ctrl <- as.integer(n_obs - n_trt)
  share_trt <- sum(w_share * pi_vec)
  n_cl_trt <- as.integer(sum(.margotrs_cluster_sum(pi_vec, cl_int, g_units, n_obs) > 0))
  n_cl_ctrl <- as.integer(sum(.margotrs_cluster_sum(1.0 - pi_vec, cl_int, g_units, n_obs) > 0))

  gross_vals <- c(
    sum(w_share * gamma_rule_gross),
    sum(w_share * phi_ctrl),
    sum(w_share * phi_trt)
  )
  shares_val <- c(share_trt, 0.0, 1.0)
  net_vals <- c(
    sum(w_share * gamma_rule_net),
    sum(w_share * gamma_ctrl_net),
    sum(w_share * gamma_trt_net)
  )
  U_vals <- cbind(
    .margotrs_cluster_sum(w_share * .margotrs_center_num(gamma_rule_net, net_vals[[1L]]), cl_int, g_units, n_obs),
    .margotrs_cluster_sum(w_share * .margotrs_center_num(gamma_ctrl_net, net_vals[[2L]]), cl_int, g_units, n_obs),
    .margotrs_cluster_sum(w_share * .margotrs_center_num(gamma_trt_net, net_vals[[3L]]), cl_int, g_units, n_obs)
  )
  st_v <- .margotrs_het_status_vec(sc, rep(g_units, 3L), base_available = base_avail)
  lev_v <- .margotrs_leverage_mat(U_vals, rep(if (base_avail) g_units else 0L, 3L))
  w_v <- .margotrs_wald_vec(net_vals, U_vals, g_units, z, st_v$available, omit_p_value = TRUE)
  st_v <- .margotrs_apply_zero_se(st_v, w_v)

  values_df <- data.frame(
    policy = c("rule", "universal_control", "universal_treated"),
    treated_share = shares_val,
    n_treated = c(n_trt, 0L, as.integer(n_obs)),
    n_treated_clusters = c(n_cl_trt, 0L, as.integer(g_units)),
    gross_value = gross_vals,
    threshold_cost = shares_val * threshold,
    net_value = net_vals,
    std_error = w_v$se,
    conf_level = rep(conf_level, 3L),
    ci_low = w_v$ci_low,
    ci_high = w_v$ci_high,
    interval_type = rep("pointwise_policy_value", 3L),
    interval_status = st_v$status,
    engine_interval_status = rep(sc$engine_interval_status, 3L),
    unavailable_reasons = st_v$reasons,
    max_unit_variance_share = lev_v$max_unit_variance_share,
    top_1pct_variance_share = lev_v$top_1pct_variance_share,
    variance_n_eff = lev_v$variance_n_eff,
    trim = rep(sc$trim, 3L),
    trim_scope = rep(sc$trim_scope, 3L),
    stringsAsFactors = FALSE
  )

  # Paired net-value gains over universal control and universal treated (benefit orientation)
  D_ctrl <- pi_vec * (B - threshold)
  D_trt <- (pi_vec - 1.0) * (B - threshold)
  est_cmp <- c(sum(w_share * D_ctrl), sum(w_share * D_trt))
  ident_cmp <- c(n_trt == 0L, n_ctrl == 0L)
  act_cl <- c(n_cl_trt, n_cl_ctrl)
  theta_eval <- aligned$reconciliation$marginal_estimate
  theta_B <- s_dir * theta_eval
  theta_B1 <- if (n_trt > 0L) sum(w_share * pi_vec * B) / share_trt else NA_real_
  theta_B0 <- if (n_ctrl > 0L) sum(w_share * (1.0 - pi_vec) * B) / (1.0 - share_trt) else NA_real_
  assigned_contrast <- if (n_trt > 0L && n_ctrl > 0L) theta_B1 - theta_B0 else NA_real_
  het_comp <- if (n_trt > 0L && n_ctrl > 0L) share_trt * (1.0 - share_trt) * assigned_contrast else 0.0
  thresh_gap_comp <- c(share_trt * (theta_B - threshold), -(1.0 - share_trt) * (theta_B - threshold))
  U_cmp <- cbind(
    .margotrs_cluster_sum(w_share * .margotrs_center_num(D_ctrl, est_cmp[[1L]]), cl_int, g_units, n_obs),
    .margotrs_cluster_sum(w_share * .margotrs_center_num(D_trt, est_cmp[[2L]]), cl_int, g_units, n_obs)
  )
  st_c <- .margotrs_het_status_vec(sc, act_cl, base_available = base_avail)
  for (j in 1:2) {
    if (ident_cmp[[j]]) {
      est_cmp[[j]] <- 0.0
      st_c$available[[j]] <- FALSE
      st_c$status[[j]] <- "unavailable"
      st_c$reasons[[j]] <- "no_observed_assignment_disagreement"
    }
  }
  lev_c <- .margotrs_leverage_mat(U_cmp, ifelse(st_c$available, g_units, 0L))
  w_c <- .margotrs_wald_vec(est_cmp, U_cmp, g_units, z, st_c$available, omit_p_value = FALSE)
  st_c <- .margotrs_apply_zero_se(st_c, w_c)

  comparisons_df <- data.frame(
    comparison = c("rule - universal_control", "rule - universal_treated"),
    comparator = c("universal_control", "universal_treated"),
    estimate = est_cmp,
    heterogeneity_component = rep(het_comp, 2L),
    threshold_gap_component = thresh_gap_comp,
    std_error = w_c$se,
    conf_level = rep(conf_level, 2L),
    ci_low = w_c$ci_low,
    ci_high = w_c$ci_high,
    p_value = w_c$p_value,
    active_clusters = act_cl,
    interval_type = rep("pointwise_policy_gain", 2L),
    interval_status = st_c$status,
    engine_interval_status = rep(sc$engine_interval_status, 2L),
    unavailable_reasons = st_c$reasons,
    max_unit_variance_share = lev_c$max_unit_variance_share,
    top_1pct_variance_share = lev_c$top_1pct_variance_share,
    variance_n_eff = lev_c$variance_n_eff,
    trim = rep(sc$trim, 2L),
    trim_scope = rep(sc$trim_scope, 2L),
    stringsAsFactors = FALSE
  )

  # Direct cluster-sandwich between-leaf contrast: E[B | pi=1] - E[B | pi=0]
  min_cl_leaf <- as.integer(min(n_cl_trt, n_cl_ctrl))
  U_leaf <- NULL
  if (n_trt > 0L && n_ctrl > 0L) {
    d_b1 <- .margotrs_center_num(B[pi_vec == 1], theta_B1)
    d_b0 <- .margotrs_center_num(B[pi_vec == 0], theta_B0)
    u_leaf_i <- numeric(n_obs)
    u_leaf_i[pi_vec == 1] <- (w_share[pi_vec == 1] / share_trt) * d_b1
    u_leaf_i[pi_vec == 0] <- -(w_share[pi_vec == 0] / (1.0 - share_trt)) * d_b0
    U_leaf <- matrix(.margotrs_cluster_sum(u_leaf_i, cl_int, g_units, n_obs), ncol = 1L)
    st_leaf <- .margotrs_het_status_vec(sc, min_cl_leaf, base_available = base_avail)
    lev_leaf <- .margotrs_leverage_mat(U_leaf, if (st_leaf$available[[1L]]) g_units else 0L)
    w_leaf <- .margotrs_wald_vec(assigned_contrast, U_leaf, g_units, z, st_leaf$available, omit_p_value = FALSE)
    st_leaf <- .margotrs_apply_zero_se(st_leaf, w_leaf)
    between_leaf_df <- data.frame(
      contrast = "treated_leaf - control_leaf",
      estimate = assigned_contrast,
      std_error = w_leaf$se[[1L]],
      conf_level = conf_level,
      ci_low = w_leaf$ci_low[[1L]],
      ci_high = w_leaf$ci_high[[1L]],
      p_value = w_leaf$p_value[[1L]],
      n_treated = n_trt,
      n_control = n_ctrl,
      min_clusters = min_cl_leaf,
      interval_type = "pointwise_between_leaf_contrast",
      interval_status = st_leaf$status[[1L]],
      engine_interval_status = sc$engine_interval_status,
      unavailable_reasons = st_leaf$reasons[[1L]],
      max_unit_variance_share = lev_leaf$max_unit_variance_share[[1L]],
      top_1pct_variance_share = lev_leaf$top_1pct_variance_share[[1L]],
      variance_n_eff = lev_leaf$variance_n_eff[[1L]],
      trim = sc$trim,
      trim_scope = sc$trim_scope,
      stringsAsFactors = FALSE
    )
  } else {
    between_leaf_df <- data.frame(
      contrast = "treated_leaf - control_leaf",
      estimate = NA_real_, std_error = NA_real_, conf_level = conf_level,
      ci_low = NA_real_, ci_high = NA_real_, p_value = NA_real_,
      n_treated = n_trt, n_control = n_ctrl, min_clusters = min_cl_leaf,
      interval_type = "pointwise_between_leaf_contrast",
      interval_status = "unavailable",
      engine_interval_status = sc$engine_interval_status,
      unavailable_reasons = "single_assigned_leaf",
      max_unit_variance_share = NA_real_, top_1pct_variance_share = NA_real_,
      variance_n_eff = NA_real_, trim = sc$trim, trim_scope = sc$trim_scope,
      stringsAsFactors = FALSE
    )
  }

  top_lev_parts <- list()
  if (base_avail) {
    top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
      U_vals[, 1L, drop = FALSE], cl_int, aligned$cluster_id, "rule", section = "values"
    )
    ok_cmp <- which(st_c$available)
    if (length(ok_cmp)) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        U_cmp[, ok_cmp, drop = FALSE], cl_int, aligned$cluster_id,
        comparisons_df$comparison[ok_cmp], section = "comparisons"
      )
    }
    if (!is.null(U_leaf) && !identical(between_leaf_df$interval_status[[1L]], "unavailable")) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        U_leaf, cl_int, aligned$cluster_id, "treated_leaf - control_leaf", section = "between_leaf_contrast"
      )
    }
  }
  top_lev_df <- .margotrs_bind_top_leverage(top_lev_parts)

  marg_lev <- .margotrs_marginal_leverage(aligned, base_avail)
  delta_gap <- (est_cmp[[1L]] - est_cmp[[2L]]) - (theta_B - threshold)
  decomp_max_gap <- max(abs(est_cmp - (rep(het_comp, 2L) + thresh_gap_comp)))

  structure(
    list(
      values = values_df,
      comparisons = comparisons_df,
      between_leaf_contrast = between_leaf_df,
      marginal_leverage = marg_lev,
      top_leverage_units = top_lev_df,
      reconciliation = c(aligned$reconciliation, list(
        delta_ctrl_minus_delta_trt_gap = delta_gap,
        assigned_contrast = assigned_contrast,
        heterogeneity_component = het_comp,
        decomposition_max_gap = decomp_max_gap,
        n_participants = as.integer(n_obs),
        independent_units = as.integer(g_units),
        sampling_unit = sc$sampling_unit
      )),
      metadata = list(
        outcome = sc$outcome,
        outcome_kind = sc$outcome_kind,
        estimand = sc$estimand,
        policy = sc$policy,
        reference = sc$reference,
        assign = assign,
        direction = direction,
        threshold = threshold,
        threshold_source = threshold_source,
        conditioning = "fixed_policy_rule_and_threshold",
        disjointness = disj$disjointness,
        trim = sc$trim,
        trim_scope = sc$trim_scope,
        regularisation_status = sc$regularisation_status,
        engine_interval_status = sc$engine_interval_status,
        degraded_exposure_laws = sc$degraded_exposure_laws,
        degraded_nuisance_laws = sc$degraded_nuisance_laws,
        cohort_digest = sc$cohort_digest,
        fold_digest = sc$fold_digest,
        dev_cohort_digest = if (!is.null(disj$dev_sc)) disj$dev_sc$cohort_digest else NA_character_
      )
    ),
    class = "margotrs_policy_value"
  )
}

#' @export
print.margotrs_policy_value <- function(x, ...) {
  m <- x$metadata
  hdr <- if (identical(m$disjointness, "verified_ids_clusters")) {
    "margotrs held-out policy value"
  } else {
    "margotrs policy value"
  }
  dir_txt <- if (identical(m$direction, "lower")) ", direction = lower" else ""
  cat(hdr, " (", m$policy, " vs ", m$reference,
      " / ", m$outcome, ", assign = ", m$assign,
      ", threshold = ", format(m$threshold, digits = 4L), dir_txt, ")\n", sep = "")
  cat("  n = ", x$reconciliation$n_participants, "  units = ", x$reconciliation$independent_units,
      " (", x$reconciliation$sampling_unit, ")  disjointness = ", m$disjointness,
      "  verified = ", x$reconciliation$input_verified, "\n", sep = "")
  print(x$values[, c("policy", "treated_share", "gross_value", "net_value", "std_error", "ci_low", "ci_high", "interval_status"), drop = FALSE],
        row.names = FALSE)
  if (identical(m$direction, "lower")) {
    cat("  (values on outcome scale, lower is better; gains are benefit-oriented, positive favours rule)\n")
  }
  cat("\nPaired net-value gains:\n")
  print(x$comparisons[, c("comparison", "estimate", "std_error", "ci_low", "ci_high", "p_value", "max_unit_variance_share", "interval_status"), drop = FALSE],
        row.names = FALSE)
  blc <- x$between_leaf_contrast
  if (!is.null(blc) && nrow(blc) > 0L) {
    unver_note <- if (identical(m$disjointness, "verified_ids_clusters")) {
      ""
    } else {
      " (conditional on a fixed rule; not verified held-out)"
    }
    cat("\nBetween-leaf contrast (treated_leaf - control_leaf): ",
        if (is.finite(blc$estimate[[1L]])) format(blc$estimate[[1L]], digits = 5L) else "NA",
        if (is.finite(blc$std_error[[1L]])) {
          paste0(" (SE ", format(blc$std_error[[1L]], digits = 4L),
                 ", p = ", format(blc$p_value[[1L]], digits = 4L), ")")
        } else "",
        " [", blc$interval_status[[1L]], "]", unver_note, "\n", sep = "")
  }
  invisible(x)
}

# --- Held-out prioritisation, Qini, TOC, BLP calibration, and MSPE reduction (Proposition 6) ---

.margotrs_dev_weighted_cutpoints <- function(s_dev, w_dev, q) {
  if (!is.numeric(s_dev) || !is.null(dim(s_dev)) || !length(s_dev) || any(!is.finite(s_dev))) {
    stop("development score column must contain nonempty finite numeric values", call. = FALSE)
  }
  w_s <- w_dev / max(w_dev)
  p_dev <- w_s / sum(w_s)
  ord <- order(s_dev)
  s_ord <- s_dev[ord]
  p_ord <- p_dev[ord]
  n <- length(s_ord)
  grp_end <- c(which(s_ord[-n] != s_ord[-1L]), n)
  k <- length(grp_end)
  cp <- cumsum(p_ord)
  p_g <- cp[grp_end] - c(0.0, cp[grp_end[-k]])
  s_desc <- rev(s_ord[grp_end])
  cum_desc <- cumsum(rev(p_g))

  out <- numeric(length(q))
  for (m in seq_along(q)) {
    if (q[[m]] >= 1.0) {
      out[[m]] <- -Inf
    } else {
      idx <- which(cum_desc >= q[[m]] - 1e-12)[1L]
      if (is.na(idx)) idx <- k
      out[[m]] <- s_desc[[idx]]
    }
  }
  out
}

#' Evaluate a fixed baseline prioritisation or CATE score on held-out scores
#'
#' Evaluates a frozen real-valued baseline priority score or outcome-scale
#' conditional-effect prediction `score` on independent evaluation paired scores
#' under Proposition 6:
#'
#' 1. **Weighted tie-safe Qini targeting area (`qini`)**: empirical V-statistic
#'    plug-in with antisymmetric midrank kernel on unit scale (`int_0^1 q TOC(q) dq`)
#'    and analytic cluster-robust asymptotic variance via its `O(N log N)`
#'    Hajek projection (no density estimation).
#' 2. **Targeting curve (`toc`)**: `TOC(q)` and `Qini(q)` across fractions `q`.
#'    When `cutpoints = NULL`, evaluation weighted quantiles are used with
#'    fractional boundary tie allocation (`treated_share = q`; `n_treated` and
#'    `n_treated_clusters` report the boundary-inclusive support `score >= cutpoint`)
#'    and reported descriptively (`interval_status = "unavailable"`, reason
#'    `"evaluation_quantile_cutpoints"`). When `cutpoints = "development"` (using
#'    `dev_data[[score]]`) or a numeric cutpoint vector is supplied, analytic
#'    cluster-robust intervals are computed for each fixed tier, including the
#'    realised-share uncertainty term `U_Q = p U_T + T U_p`.
#' 3. **Calibration (`calibration`)**: Best Linear Predictor (BLP) slope from
#'    weighted regression of `S` on `(1, s)` alongside reconciled marginal ATE;
#'    when `score_scale = "outcome"`, also tests `slope = 1` and reports mean
#'    prediction error `E_w[S - s]`.
#' 4. **Held-out weighted MSPE reduction (`mspe_reduction`, when
#'    `score_scale = "outcome"`)**: positive values favour `score` over a
#'    constant predictor (`dev_scores$marginal_point` when supplied, a fixed
#'    `reference_constant`, or the evaluation ATE with an explicit `O(1/C)`
#'    finite-sample caveat).
#'
#' Reading `qini`, `calibration`, `mspe_reduction`, and `marginal_leverage`
#' side by side separates useful prioritisation from weak-support magnitude
#' blow-up.
#'
#' @param x A paired `"margotrs_scores"` object (`estimand = "difference"`),
#'   `"margotrs_fit"` object, or saved output directory.
#' @param data `data.frame` containing evaluation baseline columns (`id`,
#'   `score`, and optional `weight` and `cluster`).
#' @param score Single column name of the fixed finite numeric baseline priority
#'   or CATE prediction score in `data`.
#' @param q Strictly increasing numeric vector of target treated fractions in
#'   `(0, 1]` (default `seq(0.1, 1.0, by = 0.1)`).
#' @param score_scale `"outcome"` (default, for CATE predictions in outcome
#'   units: reports calibration slope vs 0 and 1, mean prediction error, and
#'   `mspe_reduction`) or `"rank"` (for arbitrary monotone ranking indices:
#'   reports Qini, targeting curve, and BLP slope vs 0 only).
#' @param cutpoints `NULL` (default: evaluation weighted quantiles, descriptive
#'   curve), `"development"` (fixed weighted quantiles computed from
#'   `dev_data[[score]]`), or a numeric vector of fixed cutpoints of length
#'   `length(q)` (non-increasing in `q`; `-Inf` selects the full cohort).
#' @param reference_constant Optional single finite numeric constant comparator
#'   for `mspe_reduction` (used when `score_scale = "outcome"`). Defaults to
#'   `dev_scores$marginal_point` when `dev_scores` is supplied, else the
#'   evaluation marginal ATE.
#' @param id Single column name of participant identifiers in `data`
#'   (default `"id"`).
#' @param weight Optional single column name of strictly positive finite
#'   baseline weights in `data` (applied once).
#' @param cluster Optional single column name of independent sampling clusters
#'   in `data` (required when the fitted report uses cluster sampling).
#' @param dev_scores Optional development `"margotrs_scores"`, `"margotrs_fit"`,
#'   or output directory for verified disjointness and default development ATE
#'   reference constant. For cross-fit contrasts (`ref` fit), supply a
#'   pre-extracted development `"margotrs_scores"` object.
#' @param dev_data Optional development `data.frame` for verified cluster
#'   disjointness and/or `cutpoints = "development"`.
#' @param dev_id,dev_weight,dev_cluster Column names in `dev_data` (defaulting
#'   to `id`, `weight`, and `cluster`).
#' @param outcome,policy,reference,ref Optional score selectors (used when `x`
#'   is a `"margotrs_fit"` or path).
#' @param conf_level Confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded,allow_trimmed Logical override flags
#'   (all default `FALSE`).
#' @param bin Optional path to the `margot-rs` executable.
#' @param ... Reserved for S3 dispatch; unexpected arguments raise an error.
#' @param band_draws Number of Gaussian multiplier draws for simultaneous sup-t
#'   bands across fixed-cutpoint TOC and Qini tiers (`NULL`, the default, uses
#'   at least `10000L` draws and scales automatically with `conf_level`). Must
#'   be named.
#' @param band_seed Deterministic 32-bit integer seed for simultaneous sup-t
#'   bands (default `1L`); caller RNG state and normal cache are untouched.
#'   Must be named.
#' @param direction `"higher"` (default: higher outcomes are beneficial) or
#'   `"lower"` (lower outcomes are beneficial, e.g. mortality or cumulative
#'   incidence; Qini and TOC are oriented so positive values indicate greater
#'   harm reduction in top-priority tiers. When `score_scale = "outcome"`, more
#'   negative predicted contrasts are prioritised first and numeric `cutpoints`
#'   are non-decreasing thresholds `score <= cutpoint`; when
#'   `score_scale = "rank"`, rank scores remain higher = higher priority). Must
#'   be named.
#' @param na_action `"fail"` (default) refuses missing `score` values; `"omit"`
#'   drops participants with missing (`NA`) `score` values after full-cohort
#'   reconciliation and evaluates targeting on the complete-score
#'   subpopulation. Must be named.
#' @return An object of class `"margotrs_targeting"` containing `qini`, `toc`,
#'   `simultaneous_band`, `calibration`, `mspe_reduction`, `marginal_leverage`,
#'   `top_leverage_units` (`unit_id` holds participant or cluster identifiers
#'   and must not be published), `reconciliation`, and `metadata`. In `toc`,
#'   the columns `toc_max_unit_variance_share`, `toc_top_1pct_variance_share`
#'   and `toc_variance_n_eff` describe the targeting operator characteristic;
#'   `toc_interval_status` and `qini_interval_status` report separate
#'   availability when only one ordinate has zero estimated standard error.
#'   The corresponding columns without the `toc_` prefix describe the Qini ordinate.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   tg <- margotrs_targeting(sc, data = baseline_df,
#'                            score = "priority_score", id = "id")
#'   print(tg)
#' }
#' }
#' @export
margotrs_targeting <- function(x, ...) UseMethod("margotrs_targeting")

#' @rdname margotrs_targeting
#' @export
margotrs_targeting.character <- function(x, ..., bin = NULL) {
  margotrs_targeting(margotrs_read(x, bin = bin), ..., bin = bin)
}

#' @rdname margotrs_targeting
#' @export
margotrs_targeting.default <- function(
  x, data, score, q = seq(0.1, 1.0, by = 0.1),
  score_scale = c("outcome", "rank"),
  cutpoints = NULL, reference_constant = NULL,
  id = "id", weight = NULL, cluster = NULL,
  dev_scores = NULL, dev_data = NULL,
  dev_id = id, dev_weight = weight, dev_cluster = cluster,
  outcome = NULL, policy = NULL, reference = NULL, ref = NULL,
  conf_level = 0.95, allow_partial = FALSE, allow_degraded = FALSE,
  allow_trimmed = FALSE, bin = NULL, ...,
  band_draws = NULL, band_seed = 1L,
  direction = c("higher", "lower"), na_action = c("fail", "omit")
) {
  .margotrs_reject_dots(...)
  score_scale <- match.arg(score_scale)
  direction <- match.arg(direction)
  na_action <- match.arg(na_action)
  s_dir <- if (identical(direction, "higher")) 1.0 else -1.0
  is_outcome_scale <- identical(score_scale, "outcome")
  flip_score <- is_outcome_scale && identical(direction, "lower")
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  .margotrs_check_conf_level(conf_level)
  bargs_chk <- .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = FALSE)

  if (!is.numeric(q) || !is.null(dim(q)) || !length(q) || any(!is.finite(q)) ||
      any(q <= 0 | q > 1) || (length(q) > 1L && any(diff(q) <= 0))) {
    stop("q must be a nonempty strictly increasing numeric vector in (0, 1]", call. = FALSE)
  }
  q <- as.numeric(q)

  if (!is.null(reference_constant)) {
    if (identical(score_scale, "rank")) {
      stop("reference_constant is only used when score_scale = 'outcome'", call. = FALSE)
    }
    if (!is.numeric(reference_constant) || length(reference_constant) != 1L ||
        !is.null(dim(reference_constant)) || !is.finite(reference_constant)) {
      stop("reference_constant must be NULL or a single finite numeric scalar", call. = FALSE)
    }
    reference_constant <- as.numeric(reference_constant)
  }

  sc <- .margotrs_resolve_scores_arg(
    x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = NULL,
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )
  .margotrs_eval_require_paired(sc, "margotrs_targeting()")

  aligned <- .margotrs_align_and_reconcile(
    sc, data, id = id, weight = weight, cluster = cluster,
    target_col = score, target_label = "score", reconcile_arms = FALSE
  )
  s_raw <- aligned$target
  if (!is.numeric(s_raw) || !is.null(dim(s_raw))) {
    stop("score column '", score, "' must be a numeric vector", call. = FALSE)
  }
  if (any(is.nan(s_raw) | is.infinite(s_raw))) {
    stop("score column '", score, "' must not contain NaN or infinite values", call. = FALSE)
  }
  is_na_s <- is.na(s_raw)
  missing_n <- as.integer(sum(is_na_s))
  missing_w_share <- if (missing_n > 0L) sum(aligned$w_share[is_na_s]) else 0.0
  if (missing_n > 0L && identical(na_action, "fail")) {
    stop("score column '", score, "' contains ", missing_n,
         " missing value(s); resolve missingness or set na_action = 'omit'", call. = FALSE)
  }

  disj <- .margotrs_verify_dev_disjoint(
    sc, aligned, dev_scores = dev_scores, dev_data = dev_data,
    dev_id = dev_id, dev_weight = dev_weight, dev_cluster = dev_cluster,
    eval_cluster_supplied = !is.null(cluster),
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )

  # Resolve cutpoint specification (internal priority scale: higher s_pri = higher priority)
  if (is.null(cutpoints)) {
    if (!is.null(dev_data) && is.data.frame(dev_data) && score %in% names(dev_data)) {
      message(
        "margotrs_targeting(): cutpoints = NULL produces descriptive evaluation-quantile tiers; ",
        "pass cutpoints = 'development' to fix tier cutpoints at dev_data quantiles and obtain tier CIs and simultaneous bands."
      )
    }
    cut_source <- "evaluation_quantile"
    fixed_cuts_pri <- NULL
    report_cuts <- NULL
  } else if (identical(cutpoints, "development")) {
    if (is.null(dev_data)) {
      stop("cutpoints = 'development' requires dev_data containing score column '", score, "'", call. = FALSE)
    }
    .margotrs_col(dev_data, score, "score")
    s_dev_raw <- if (is.null(disj$dev_row_idx)) dev_data[[score]] else dev_data[[score]][disj$dev_row_idx]
    w_dev_raw <- disj$dev_weight
    if (!is.numeric(s_dev_raw) || !is.null(dim(s_dev_raw)) || !length(s_dev_raw) ||
        any(is.nan(s_dev_raw) | is.infinite(s_dev_raw))) {
      stop("development score column must contain nonempty finite numeric values", call. = FALSE)
    }
    if (anyNA(s_dev_raw)) {
      if (identical(na_action, "fail")) {
        stop("development score column '", score, "' contains missing value(s); resolve missingness or set na_action = 'omit'", call. = FALSE)
      }
      keep_dev <- !is.na(s_dev_raw)
      if (!any(keep_dev)) stop("development score column has no non-missing values", call. = FALSE)
      s_dev_use <- as.numeric(s_dev_raw[keep_dev])
      w_dev_use <- w_dev_raw[keep_dev]
    } else {
      s_dev_use <- as.numeric(s_dev_raw)
      w_dev_use <- w_dev_raw
    }
    s_dev_pri <- if (flip_score) -s_dev_use else s_dev_use
    fixed_cuts_pri <- .margotrs_dev_weighted_cutpoints(s_dev_pri, w_dev_use, q)
    report_cuts <- if (flip_score) -fixed_cuts_pri else fixed_cuts_pri
    cut_source <- "development_quantile"
  } else if (is.numeric(cutpoints) && is.null(dim(cutpoints)) && length(cutpoints) == length(q)) {
    if (flip_score) {
      if (anyNA(cutpoints) || any(is.infinite(cutpoints) & cutpoints < 0)) {
        stop("numeric cutpoints with direction = 'lower' and score_scale = 'outcome' must not contain NA or -Inf", call. = FALSE)
      }
      if (length(cutpoints) > 1L && any(cutpoints[-1L] < cutpoints[-length(cutpoints)])) {
        stop("numeric cutpoints with direction = 'lower' and score_scale = 'outcome' must be non-decreasing as q increases", call. = FALSE)
      }
      report_cuts <- as.numeric(cutpoints)
      fixed_cuts_pri <- -report_cuts
    } else {
      if (anyNA(cutpoints) || any(is.infinite(cutpoints) & cutpoints > 0)) {
        stop("numeric cutpoints must not contain NA or +Inf", call. = FALSE)
      }
      if (length(cutpoints) > 1L && any(cutpoints[-1L] > cutpoints[-length(cutpoints)])) {
        stop("numeric cutpoints must be non-increasing as q increases", call. = FALSE)
      }
      report_cuts <- as.numeric(cutpoints)
      fixed_cuts_pri <- report_cuts
    }
    cut_source <- "fixed"
  } else {
    stop("cutpoints must be NULL, 'development', or a numeric vector of length length(q)", call. = FALSE)
  }

  n_full <- length(sc$id)
  if (missing_n > 0L) {
    keep <- !is_na_s
    if (sum(keep) < 2L) {
      stop("score column '", score, "' has fewer than two non-missing observations after omitting NAs", call. = FALSE)
    }
    s_orig <- as.numeric(s_raw[keep])
    S <- sc$score[keep]
    w_share <- aligned$w_share[keep]
    w_share <- w_share / sum(w_share)
    cl_id_use <- aligned$cluster_id[keep]
    u_cl_use <- unique(cl_id_use)
    cl_int <- match(cl_id_use, u_cl_use)
    g_units <- as.integer(length(u_cl_use))
    n_obs <- length(S)
    theta_hat <- sum(w_share * S)
  } else {
    s_orig <- as.numeric(s_raw)
    S <- sc$score
    w_share <- aligned$w_share
    cl_id_use <- aligned$cluster_id
    cl_int <- aligned$cluster
    g_units <- aligned$n_clusters
    n_obs <- n_full
    theta_hat <- aligned$reconciliation$marginal_estimate
  }

  s <- if (flip_score) -s_orig else s_orig
  B <- s_dir * S
  theta_B <- sum(w_share * B)
  z <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)
  base_avail <- g_units >= 2L && !identical(sc$engine_interval_status, "unavailable")
  y <- .margotrs_center_num(B, theta_B)

  # 1. Weighted tie-safe Qini targeting area (O(N log N) sorted tie blocks)
  ord <- order(s)
  s_ord <- s[ord]
  p_ord <- w_share[ord]
  y_ord <- y[ord]
  py_ord <- p_ord * y_ord
  grp_end <- c(which(s_ord[-n_obs] != s_ord[-1L]), n_obs)
  grp_start <- c(1L, grp_end[-length(grp_end)] + 1L)
  k_dist <- length(grp_end)

  cp <- cumsum(p_ord)
  p_g <- cp[grp_end] - c(0.0, cp[grp_end[-k_dist]])
  cpy <- cumsum(py_ord)
  py_g <- cpy[grp_end] - c(0.0, cpy[grp_end[-k_dist]])
  s_g <- s_ord[grp_end]

  u_qini_mat <- NULL
  if (k_dist < 2L) {
    qini_df <- data.frame(
      estimate = 0.0, std_error = NA_real_, conf_level = conf_level,
      ci_low = NA_real_, ci_high = NA_real_, p_value = NA_real_,
      n_distinct_scores = as.integer(k_dist), n_clusters = as.integer(g_units),
      interval_type = "pointwise_qini", interval_status = "unavailable",
      engine_interval_status = sc$engine_interval_status,
      unavailable_reasons = "constant_priority_score",
      max_unit_variance_share = NA_real_, top_1pct_variance_share = NA_real_,
      variance_n_eff = NA_real_, trim = sc$trim, trim_scope = sc$trim_scope,
      stringsAsFactors = FALSE
    )
  } else {
    p_less_g <- c(0.0, cp[grp_end[-k_dist]])
    a_g <- (p_less_g + 0.5 * p_g) - 0.5
    py_greater_g <- rev(cumsum(rev(c(py_g[-1L], 0.0))))
    G_g <- py_greater_g + 0.5 * py_g - 0.5 * sum(py_g)
    psi_hat <- sum(a_g * py_g)

    grp_len <- grp_end - grp_start + 1L
    a_ord <- rep.int(a_g, grp_len)
    G_ord <- rep.int(G_g, grp_len)
    phi_ord <- p_ord * (a_ord * y_ord + G_ord - 2.0 * psi_hat)
    # Restore original observation order before cluster aggregation so unit IDs align
    phi_orig <- numeric(n_obs)
    phi_orig[ord] <- phi_ord
    u_qini <- .margotrs_cluster_sum(phi_orig, cl_int, g_units, n_obs)
    u_qini_mat <- matrix(u_qini, ncol = 1L)

    st_q <- .margotrs_het_status_vec(sc, g_units, base_available = base_avail)
    lev_q <- .margotrs_leverage_mat(u_qini_mat, if (st_q$available[[1L]]) g_units else 0L)
    w_q <- .margotrs_wald_vec(psi_hat, u_qini_mat, g_units, z, st_q$available, omit_p_value = FALSE)
    st_q <- .margotrs_apply_zero_se(st_q, w_q)

    qini_df <- data.frame(
      estimate = psi_hat, std_error = w_q$se[[1L]], conf_level = conf_level,
      ci_low = w_q$ci_low[[1L]], ci_high = w_q$ci_high[[1L]], p_value = w_q$p_value[[1L]],
      n_distinct_scores = as.integer(k_dist), n_clusters = as.integer(g_units),
      interval_type = "pointwise_qini", interval_status = st_q$status[[1L]],
      engine_interval_status = sc$engine_interval_status,
      unavailable_reasons = st_q$reasons[[1L]],
      max_unit_variance_share = lev_q$max_unit_variance_share[[1L]],
      top_1pct_variance_share = lev_q$top_1pct_variance_share[[1L]],
      variance_n_eff = lev_q$variance_n_eff[[1L]],
      trim = sc$trim, trim_scope = sc$trim_scope,
      stringsAsFactors = FALSE
    )
  }

  # 2. Targeting curve (TOC and Qini ordinates across q)
  # Precompute per-cluster min/max score in O(N) from already-sorted s_ord (avoids per-q rowsum)
  cl_ord <- cl_int[ord]
  cl_max_s <- numeric(g_units)
  cl_max_s[cl_ord] <- s_ord
  cl_min_s <- numeric(g_units)
  cl_min_s[rev(cl_ord)] <- rev(s_ord)

  m_q <- length(q)
  if (is.null(fixed_cuts_pri)) {
    # Descriptive evaluation-quantile curve with exact fractional boundary weight allocation
    p_desc <- rev(p_g)
    py_desc <- rev(py_g)
    s_desc <- rev(s_g)
    w_cum <- cumsum(p_desc)
    w_above <- c(0.0, w_cum[-k_dist])
    py_cum <- cumsum(py_desc)
    py_above <- c(0.0, py_cum[-k_dist])
    grp_len_desc <- rev(grp_end - grp_start + 1L)
    n_cum_desc <- cumsum(grp_len_desc)

    cut_out <- numeric(m_q)
    share_out <- q
    n_trt_out <- integer(m_q)
    n_cl_out <- integer(m_q)
    toc_out <- numeric(m_q)
    qini_ord_out <- numeric(m_q)
    for (m in seq_len(m_q)) {
      qm <- q[[m]]
      if (qm >= 1.0) {
        cut_out[[m]] <- s_g[[1L]]
        share_out[[m]] <- 1.0
        n_trt_out[[m]] <- as.integer(n_obs)
        n_cl_out[[m]] <- as.integer(g_units)
        toc_out[[m]] <- 0.0
        qini_ord_out[[m]] <- 0.0
      } else {
        idx <- which(w_cum >= qm - 1e-12)[1L]
        if (is.na(idx)) idx <- k_dist
        frac <- max(0.0, min(1.0, (qm - w_above[[idx]]) / p_desc[[idx]]))
        num_m <- py_above[[idx]] + frac * py_desc[[idx]]
        cut_out[[m]] <- s_desc[[idx]]
        qini_ord_out[[m]] <- num_m
        toc_out[[m]] <- num_m / qm
        n_trt_out[[m]] <- as.integer(n_cum_desc[[idx]])
        n_cl_out[[m]] <- as.integer(sum(cl_max_s >= cut_out[[m]]))
      }
    }
    cut_report <- if (flip_score) -cut_out else cut_out
    toc_df <- data.frame(
      q = q, cutpoint = cut_report, cutpoint_source = rep(cut_source, m_q),
      treated_share = share_out, n_treated = n_trt_out, n_treated_clusters = n_cl_out,
      toc = toc_out, toc_std_error = rep(NA_real_, m_q),
      toc_ci_low = rep(NA_real_, m_q), toc_ci_high = rep(NA_real_, m_q),
      toc_band_low = rep(NA_real_, m_q), toc_band_high = rep(NA_real_, m_q),
      qini_ordinate = qini_ord_out, qini_std_error = rep(NA_real_, m_q),
      qini_ci_low = rep(NA_real_, m_q), qini_ci_high = rep(NA_real_, m_q),
      qini_band_low = rep(NA_real_, m_q), qini_band_high = rep(NA_real_, m_q),
      interval_type = rep("descriptive_evaluation_quantile", m_q),
      interval_status = rep("unavailable", m_q),
      toc_interval_status = rep("unavailable", m_q),
      qini_interval_status = rep("unavailable", m_q),
      engine_interval_status = rep(sc$engine_interval_status, m_q),
      unavailable_reasons = rep("evaluation_quantile_cutpoints", m_q),
      toc_unavailable_reasons = rep("evaluation_quantile_cutpoints", m_q),
      qini_unavailable_reasons = rep("evaluation_quantile_cutpoints", m_q),
      toc_max_unit_variance_share = rep(NA_real_, m_q),
      max_unit_variance_share = rep(NA_real_, m_q),
      toc_top_1pct_variance_share = rep(NA_real_, m_q),
      top_1pct_variance_share = rep(NA_real_, m_q),
      toc_variance_n_eff = rep(NA_real_, m_q),
      variance_n_eff = rep(NA_real_, m_q),
      trim = rep(sc$trim, m_q), trim_scope = rep(sc$trim_scope, m_q),
      stringsAsFactors = FALSE
    )
    sim_band <- list(
      method = "sup_t_gaussian", conf_level = conf_level,
      draws = bargs_chk$draws, seed = bargs_chk$seed,
      toc_method = "sup_t_gaussian", toc_crit_value = NA_real_, toc_n_active = 0L, toc_rank = 0L,
      toc_status = "unavailable", toc_unavailable_reasons = "evaluation_quantile_cutpoints",
      qini_method = "sup_t_gaussian", qini_crit_value = NA_real_, qini_n_active = 0L, qini_rank = 0L,
      qini_status = "unavailable", qini_unavailable_reasons = "evaluation_quantile_cutpoints"
    )
  } else {
    # Fixed-cutpoint tiers: analytic cluster-robust TOC and Qini ordinate intervals (Prop 6(2))
    share_out <- numeric(m_q)
    n_trt_out <- integer(m_q)
    n_cl_out <- integer(m_q)
    min_cl_out <- integer(m_q)
    toc_out <- rep(NA_real_, m_q)
    qini_ord_out <- numeric(m_q)
    special_reason <- rep(NA_character_, m_q)
    U_toc_mat <- matrix(0.0, nrow = g_units, ncol = m_q)
    U_qini_mat <- matrix(0.0, nrow = g_units, ncol = m_q)
    active_cols <- integer(0)
    psi_toc_list <- list()
    psi_qini_list <- list()

    for (m in seq_len(m_q)) {
      tm <- fixed_cuts_pri[[m]]
      if (is.infinite(tm) && tm < 0) {
        n_trt_out[[m]] <- as.integer(n_obs)
        share_out[[m]] <- 1.0
        n_cl_out[[m]] <- as.integer(g_units)
        min_cl_out[[m]] <- 0L
        toc_out[[m]] <- 0.0
        qini_ord_out[[m]] <- 0.0
        special_reason[[m]] <- "full_cohort_tier"
        next
      }
      in_tm <- s >= tm
      n_tm <- as.integer(sum(in_tm))
      n_trt_out[[m]] <- n_tm
      p_m <- sum(w_share[in_tm])
      share_out[[m]] <- p_m
      cl_trt <- as.integer(sum(cl_max_s >= tm))
      cl_ctrl <- as.integer(sum(cl_min_s < tm))
      n_cl_out[[m]] <- cl_trt
      min_cl_out[[m]] <- min(cl_trt, cl_ctrl)

      if (n_tm == 0L || p_m <= 0) {
        toc_out[[m]] <- NA_real_
        qini_ord_out[[m]] <- 0.0
        special_reason[[m]] <- "empty_tier"
      } else if (n_tm == n_obs) {
        toc_out[[m]] <- 0.0
        qini_ord_out[[m]] <- 0.0
        special_reason[[m]] <- "full_cohort_tier"
      } else {
        A <- as.numeric(in_tm)
        # Compute toc_m from centred y so constant scores produce exact 0 without dust
        toc_m <- sum(w_share[in_tm] * y[in_tm]) / p_m
        mu_A <- theta_B + toc_m
        qini_m <- p_m * toc_m
        toc_out[[m]] <- toc_m
        qini_ord_out[[m]] <- qini_m
        active_cols <- c(active_cols, m)
        d_ba <- numeric(n_obs)
        d_ba[in_tm] <- .margotrs_center_num(y[in_tm], toc_m)
        psi_toc_list[[length(psi_toc_list) + 1L]] <- w_share * ((d_ba / p_m) - y)
        psi_qini_list[[length(psi_qini_list) + 1L]] <- w_share * .margotrs_center_num((A - p_m) * y, qini_m)
      }
    }
    if (length(active_cols) > 0L) {
      psi_stack <- do.call(cbind, c(psi_toc_list, psi_qini_list))
      agg <- if (g_units == n_obs) psi_stack else rowsum(psi_stack, cl_int, reorder = FALSE)
      na_c <- length(active_cols)
      U_toc_mat[, active_cols] <- agg[, seq_len(na_c), drop = FALSE]
      U_qini_mat[, active_cols] <- agg[, na_c + seq_len(na_c), drop = FALSE]
    }

    st_t <- .margotrs_het_status_vec(sc, min_cl_out, base_available = base_avail)
    for (m in seq_len(m_q)) {
      if (!is.na(special_reason[[m]])) {
        st_t$available[[m]] <- FALSE
        st_t$status[[m]] <- "unavailable"
        st_t$reasons[[m]] <- special_reason[[m]]
      }
    }
    w_toc <- .margotrs_wald_vec(toc_out, U_toc_mat, g_units, z, st_t$available, omit_p_value = TRUE)
    w_qo <- .margotrs_wald_vec(qini_ord_out, U_qini_mat, g_units, z, st_t$available, omit_p_value = TRUE)
    st_toc <- .margotrs_apply_zero_se(st_t, w_toc)
    st_qo <- .margotrs_apply_zero_se(st_t, w_qo)
    st_comb <- .margotrs_apply_zero_se(st_t, list(zero_se = w_toc$zero_se | w_qo$zero_se))
    lev_toc <- .margotrs_leverage_mat(U_toc_mat, ifelse(st_toc$available, g_units, 0L))
    lev_qo <- .margotrs_leverage_mat(U_qini_mat, ifelse(st_qo$available, g_units, 0L))
    band_toc <- .margotrs_sup_t_band(
      toc_out, w_toc$se, st_toc$available, st_toc$status, conf_level,
      band_draws = band_draws, band_seed = band_seed, U_mat = U_toc_mat,
      reasons = st_toc$reasons
    )
    band_qo <- .margotrs_sup_t_band(
      qini_ord_out, w_qo$se, st_qo$available, st_qo$status, conf_level,
      band_draws = band_draws, band_seed = band_seed, U_mat = U_qini_mat,
      reasons = st_qo$reasons
    )

    toc_df <- data.frame(
      q = q, cutpoint = report_cuts, cutpoint_source = rep(cut_source, m_q),
      treated_share = share_out, n_treated = n_trt_out, n_treated_clusters = n_cl_out,
      toc = toc_out, toc_std_error = w_toc$se,
      toc_ci_low = w_toc$ci_low, toc_ci_high = w_toc$ci_high,
      toc_band_low = band_toc$band_low, toc_band_high = band_toc$band_high,
      qini_ordinate = qini_ord_out, qini_std_error = w_qo$se,
      qini_ci_low = w_qo$ci_low, qini_ci_high = w_qo$ci_high,
      qini_band_low = band_qo$band_low, qini_band_high = band_qo$band_high,
      interval_type = rep("pointwise_fixed_tier", m_q),
      interval_status = st_comb$status,
      toc_interval_status = st_toc$status,
      qini_interval_status = st_qo$status,
      engine_interval_status = rep(sc$engine_interval_status, m_q),
      unavailable_reasons = st_comb$reasons,
      toc_unavailable_reasons = st_toc$reasons,
      qini_unavailable_reasons = st_qo$reasons,
      # unprefixed shares retain their historical Qini meaning
      toc_max_unit_variance_share = lev_toc$max_unit_variance_share,
      max_unit_variance_share = lev_qo$max_unit_variance_share,
      toc_top_1pct_variance_share = lev_toc$top_1pct_variance_share,
      top_1pct_variance_share = lev_qo$top_1pct_variance_share,
      toc_variance_n_eff = lev_toc$variance_n_eff,
      variance_n_eff = lev_qo$variance_n_eff,
      trim = rep(sc$trim, m_q), trim_scope = rep(sc$trim_scope, m_q),
      stringsAsFactors = FALSE
    )
    sim_band <- list(
      method = band_toc$method, conf_level = conf_level,
      draws = band_toc$draws, seed = band_toc$seed,
      toc_method = band_toc$method, toc_crit_value = band_toc$crit_value,
      toc_n_active = band_toc$n_active, toc_rank = band_toc$rank,
      toc_status = band_toc$status, toc_unavailable_reasons = band_toc$unavailable_reasons,
      qini_method = band_qo$method, qini_crit_value = band_qo$crit_value,
      qini_n_active = band_qo$n_active, qini_rank = band_qo$rank,
      qini_status = band_qo$status, qini_unavailable_reasons = band_qo$unavailable_reasons
    )
  }

  # 3. BLP calibration slope (invariant to constant shift; never uses sample-centred intercept SE)
  s_mean_orig <- sum(w_share * s_orig)
  s_mean <- sum(w_share * s)
  s_cent <- s - s_mean
  s_var <- sum(w_share * s_cent * s_cent)

  mpe_est <- NA_real_; mpe_se <- NA_real_; mpe_lo <- NA_real_; mpe_hi <- NA_real_
  if (is_outcome_scale) {
    mpe_est <- theta_hat - s_mean_orig
    u_mpe <- .margotrs_cluster_sum(w_share * .margotrs_center_num(S - s_orig, mpe_est), cl_int, g_units, n_obs)
    st_mpe <- .margotrs_het_status_vec(sc, g_units, base_available = base_avail)
    w_mpe <- .margotrs_wald_vec(mpe_est, matrix(u_mpe, ncol = 1L), g_units, z, st_mpe$available, omit_p_value = TRUE)
    mpe_se <- w_mpe$se[[1L]]; mpe_lo <- w_mpe$ci_low[[1L]]; mpe_hi <- w_mpe$ci_high[[1L]]
  }

  slope_est <- NA_real_; slope_se <- NA_real_; slope_lo <- NA_real_; slope_hi <- NA_real_
  p_zero <- NA_real_; p_one <- NA_real_
  cal_status <- "unavailable"; cal_reason <- NA_character_
  cal_lev <- list(max_unit_variance_share = NA_real_, top_1pct_variance_share = NA_real_, variance_n_eff = NA_real_)
  u_slope_mat <- NULL

  if (k_dist < 2L || !is.finite(s_var) || s_var <= 0) {
    cal_reason <- "constant_priority_score"
  } else {
    sd_s <- sqrt(s_var)
    B_blp <- cbind(intercept = rep(1.0, n_obs), score = s_cent / sd_s)
    proj_blp <- tryCatch(
      .margotrs_cluster_project(B_blp, B, w_share, cl_int),
      error = function(e) NULL
    )
    if (is.null(proj_blp)) {
      cal_reason <- "ill_conditioned_score_design"
    } else {
      slope_est <- unname(proj_blp$coef[["score"]]) / sd_s
      u_slope_mat <- matrix(proj_blp$U_scaled[, 2L] / sd_s, ncol = 1L)
      st_s <- .margotrs_het_status_vec(sc, g_units, base_available = base_avail)
      w_s <- .margotrs_wald_vec(slope_est, u_slope_mat, g_units, z, st_s$available, omit_p_value = FALSE)
      st_s <- .margotrs_apply_zero_se(st_s, w_s)
      cal_status <- st_s$status[[1L]]; cal_reason <- st_s$reasons[[1L]]
      slope_se <- w_s$se[[1L]]; slope_lo <- w_s$ci_low[[1L]]; slope_hi <- w_s$ci_high[[1L]]
      p_zero <- w_s$p_value[[1L]]
      if (is_outcome_scale && isTRUE(st_s$available[[1L]]) && is.finite(slope_se) && slope_se > 0) {
        p_one <- 2 * stats::pnorm(abs(slope_est - 1.0) / slope_se, lower.tail = FALSE)
      }
      lev_s <- .margotrs_leverage_mat(u_slope_mat, if (st_s$available[[1L]]) g_units else 0L)
      cal_lev <- list(
        max_unit_variance_share = lev_s$max_unit_variance_share[[1L]],
        top_1pct_variance_share = lev_s$top_1pct_variance_share[[1L]],
        variance_n_eff = lev_s$variance_n_eff[[1L]]
      )
    }
  }

  calibration_df <- data.frame(
    slope = slope_est, slope_std_error = slope_se, conf_level = conf_level,
    slope_ci_low = slope_lo, slope_ci_high = slope_hi,
    p_value_zero = p_zero, p_value_one = p_one,
    marginal_ate = theta_hat,
    marginal_ate_std_error = if (base_avail && missing_n == 0L) aligned$reconciliation$marginal_se else NA_real_,
    score_mean = s_mean_orig, score_variance = s_var,
    mean_prediction_error = mpe_est, mpe_std_error = mpe_se,
    mpe_ci_low = mpe_lo, mpe_ci_high = mpe_hi,
    interval_type = "pointwise_blp_slope", interval_status = cal_status,
    engine_interval_status = sc$engine_interval_status,
    unavailable_reasons = cal_reason,
    max_unit_variance_share = cal_lev$max_unit_variance_share,
    top_1pct_variance_share = cal_lev$top_1pct_variance_share,
    variance_n_eff = cal_lev$variance_n_eff,
    trim = sc$trim, trim_scope = sc$trim_scope,
    stringsAsFactors = FALSE
  )

  # 4. Held-out weighted MSPE reduction vs constant predictor (positive favours score)
  u_mspe_mat <- NULL
  if (is_outcome_scale) {
    if (!is.null(reference_constant)) {
      ref_c0 <- reference_constant
      ref_source <- "fixed"
    } else if (!is.null(disj$dev_sc) && is.finite(disj$dev_sc$marginal_point)) {
      ref_c0 <- disj$dev_sc$marginal_point
      ref_source <- "development_ate"
    } else {
      ref_c0 <- theta_hat
      ref_source <- "evaluation_ate"
    }
    D_mspe <- (s_orig - ref_c0) * (2.0 * S - s_orig - ref_c0)
    if (all(s_orig == ref_c0)) {
      mspe_df <- data.frame(
        estimate = 0.0, std_error = NA_real_, conf_level = conf_level,
        ci_low = NA_real_, ci_high = NA_real_, p_value = NA_real_,
        reference_constant = ref_c0, reference_source = ref_source,
        interval_type = "pointwise_mspe_reduction", interval_status = "unavailable",
        engine_interval_status = sc$engine_interval_status,
        unavailable_reasons = "predictor_identical_to_reference",
        max_unit_variance_share = NA_real_, top_1pct_variance_share = NA_real_,
        variance_n_eff = NA_real_, trim = sc$trim, trim_scope = sc$trim_scope,
        stringsAsFactors = FALSE
      )
    } else if (identical(ref_source, "evaluation_ate") && all(s_orig == s_orig[[1L]])) {
      # For a constant predictor s == k against the estimated evaluation ATE,
      # MSPE_red(theta_hat) = -(theta_hat - k)^2 has vanishing first-order IF at k == theta.
      est_m <- sum(w_share * D_mspe)
      mspe_df <- data.frame(
        estimate = est_m, std_error = NA_real_, conf_level = conf_level,
        ci_low = NA_real_, ci_high = NA_real_, p_value = NA_real_,
        reference_constant = ref_c0, reference_source = ref_source,
        interval_type = "pointwise_mspe_reduction", interval_status = "unavailable",
        engine_interval_status = sc$engine_interval_status,
        unavailable_reasons = "degenerate_constant_predictor_estimated_ate",
        max_unit_variance_share = NA_real_, top_1pct_variance_share = NA_real_,
        variance_n_eff = NA_real_, trim = sc$trim, trim_scope = sc$trim_scope,
        stringsAsFactors = FALSE
      )
    } else {
      est_m <- sum(w_share * D_mspe)
      u_mspe_mat <- matrix(.margotrs_cluster_sum(w_share * .margotrs_center_num(D_mspe, est_m), cl_int, g_units, n_obs), ncol = 1L)
      st_m <- .margotrs_het_status_vec(sc, g_units, base_available = base_avail)
      lev_m <- .margotrs_leverage_mat(u_mspe_mat, if (st_m$available[[1L]]) g_units else 0L)
      w_m <- .margotrs_wald_vec(est_m, u_mspe_mat, g_units, z, st_m$available, omit_p_value = FALSE)
      st_m <- .margotrs_apply_zero_se(st_m, w_m)
      mspe_df <- data.frame(
        estimate = est_m, std_error = w_m$se[[1L]], conf_level = conf_level,
        ci_low = w_m$ci_low[[1L]], ci_high = w_m$ci_high[[1L]], p_value = w_m$p_value[[1L]],
        reference_constant = ref_c0, reference_source = ref_source,
        interval_type = "pointwise_mspe_reduction", interval_status = st_m$status[[1L]],
        engine_interval_status = sc$engine_interval_status,
        unavailable_reasons = st_m$reasons[[1L]],
        max_unit_variance_share = lev_m$max_unit_variance_share[[1L]],
        top_1pct_variance_share = lev_m$top_1pct_variance_share[[1L]],
        variance_n_eff = lev_m$variance_n_eff[[1L]],
        trim = sc$trim, trim_scope = sc$trim_scope,
        stringsAsFactors = FALSE
      )
    }
  } else {
    ref_source <- NA_character_
    mspe_df <- NULL
  }

  top_lev_parts <- list()
  if (base_avail) {
    if (!is.null(u_qini_mat) && !identical(qini_df$interval_status[[1L]], "unavailable")) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        u_qini_mat, cl_int, cl_id_use, "qini", section = "qini"
      )
    }
    if (!is.null(u_slope_mat) && !identical(cal_status, "unavailable")) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        u_slope_mat, cl_int, cl_id_use, "blp_slope", section = "calibration"
      )
    }
    if (!is.null(u_mspe_mat) && !is.null(mspe_df) && !identical(mspe_df$interval_status[[1L]], "unavailable")) {
      top_lev_parts[[length(top_lev_parts) + 1L]] <- .margotrs_top_leverage_units(
        u_mspe_mat, cl_int, cl_id_use, "mspe_reduction", section = "mspe_reduction"
      )
    }
  }
  top_lev_df <- .margotrs_bind_top_leverage(top_lev_parts)

  if (missing_n > 0L) {
    u_marg_sub <- .margotrs_cluster_sum(w_share * .margotrs_center_num(S, theta_hat), cl_int, g_units, n_obs)
    lev_m_sub <- .margotrs_leverage_mat(matrix(u_marg_sub, ncol = 1L), if (base_avail) g_units else 0L)
    marg_lev <- list(
      max_unit_variance_share = lev_m_sub$max_unit_variance_share[[1L]],
      top_1pct_variance_share = lev_m_sub$top_1pct_variance_share[[1L]],
      variance_n_eff = lev_m_sub$variance_n_eff[[1L]]
    )
  } else {
    marg_lev <- .margotrs_marginal_leverage(aligned, base_avail)
  }

  structure(
    list(
      qini = qini_df,
      toc = toc_df,
      simultaneous_band = sim_band,
      calibration = calibration_df,
      mspe_reduction = mspe_df,
      marginal_leverage = marg_lev,
      top_leverage_units = top_lev_df,
      reconciliation = c(aligned$reconciliation, list(
        n_participants = as.integer(n_full),
        n_complete = as.integer(n_obs),
        independent_units = as.integer(aligned$n_clusters),
        complete_units = as.integer(g_units),
        complete_marginal_estimate = theta_hat,
        sampling_unit = sc$sampling_unit,
        missing_score_n = missing_n,
        missing_score_weight_share = missing_w_share
      )),
      metadata = list(
        outcome = sc$outcome,
        outcome_kind = sc$outcome_kind,
        estimand = sc$estimand,
        policy = sc$policy,
        reference = sc$reference,
        score = score,
        score_scale = score_scale,
        direction = direction,
        na_action = na_action,
        cutpoint_source = cut_source,
        reference_source = ref_source,
        conditioning = if (is.null(fixed_cuts_pri)) "fixed_priority_score" else "fixed_priority_score_and_cutpoints",
        disjointness = disj$disjointness,
        trim = sc$trim,
        trim_scope = sc$trim_scope,
        regularisation_status = sc$regularisation_status,
        engine_interval_status = sc$engine_interval_status,
        degraded_exposure_laws = sc$degraded_exposure_laws,
        degraded_nuisance_laws = sc$degraded_nuisance_laws,
        cohort_digest = sc$cohort_digest,
        fold_digest = sc$fold_digest,
        dev_cohort_digest = if (!is.null(disj$dev_sc)) disj$dev_sc$cohort_digest else NA_character_
      )
    ),
    class = "margotrs_targeting"
  )
}

#' @export
print.margotrs_targeting <- function(x, ...) {
  m <- x$metadata
  hdr <- if (identical(m$disjointness, "verified_ids_clusters")) {
    "margotrs held-out targeting evaluation"
  } else {
    "margotrs targeting evaluation"
  }
  dir_txt <- if (identical(m$direction, "lower")) ", direction = lower" else ""
  cat(hdr, " (", m$policy, " vs ", m$reference,
      " / ", m$outcome, " by ", m$score, ", scale = ", m$score_scale, dir_txt, ")\n", sep = "")
  miss_txt <- if (!is.null(x$reconciliation$missing_score_n) && x$reconciliation$missing_score_n > 0L) {
    paste0("  omitted_na = ", x$reconciliation$missing_score_n,
           " (complete n = ", x$reconciliation$n_complete, ", units = ", x$reconciliation$complete_units, ")")
  } else ""
  cat("  n = ", x$reconciliation$n_participants, "  units = ", x$reconciliation$independent_units,
      " (", x$reconciliation$sampling_unit, ")  disjointness = ", m$disjointness,
      "  cutpoints = ", m$cutpoint_source, miss_txt, "\n", sep = "")
  q1 <- x$qini
  cat("  Qini area: ", format(q1$estimate, digits = 5L),
      if (is.finite(q1$std_error)) paste0(" (SE ", format(q1$std_error, digits = 4L), ", p = ", format(q1$p_value, digits = 4L), ")") else "",
      " [", q1$interval_status, "]\n", sep = "")
  cal <- x$calibration
  cat("  BLP slope: ", format(cal$slope, digits = 5L),
      if (is.finite(cal$slope_std_error)) paste0(" (SE ", format(cal$slope_std_error, digits = 4L),
                                                 ", p0 = ", format(cal$p_value_zero, digits = 4L),
                                                 if (is.finite(cal$p_value_one)) paste0(", p1 = ", format(cal$p_value_one, digits = 4L)) else "", ")") else "",
      " [", cal$interval_status, "]\n", sep = "")
  if (!is.null(x$mspe_reduction)) {
    mr <- x$mspe_reduction
    cat("  MSPE reduction (", mr$reference_source, "): ", format(mr$estimate, digits = 5L),
        if (is.finite(mr$std_error)) paste0(" (SE ", format(mr$std_error, digits = 4L), ", p = ", format(mr$p_value, digits = 4L), ")") else "",
        " [", mr$interval_status, "]\n", sep = "")
  }
  cat("  Marginal contrast max cluster share: ", format(x$marginal_leverage$max_unit_variance_share, digits = 4L), "\n", sep = "")
  invisible(x)
}
