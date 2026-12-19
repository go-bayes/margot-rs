# Zero-dependency policy-tree evaluation and minimal monochrome Tufte plotting.
# Duck-types externally fitted policytree::policy_tree objects (or equivalent
# plain lists with $nodes, $columns, $action.names) without adding policytree
# to Imports. All plots use base graphics and grDevices only.

# ---------------------------------------------------------------------------
# Internal tree parser, validator, and exact router
# ---------------------------------------------------------------------------

.margotrs_fmt_cut <- function(val, digits = 2L) {
  if (!is.finite(val)) return(as.character(val))
  formatC(val, format = "f", digits = as.integer(digits))
}

.margotrs_parse_policy_tree <- function(tree, var_labels = NULL, action_labels = NULL, digits = 2L) {
  if (!is.list(tree)) {
    stop("tree must be a policy_tree object or a list with nodes, columns, and action.names", call. = FALSE)
  }
  nodes <- tree$nodes
  cols <- tree$columns
  act_raw <- tree$action.names
  if (!is.list(nodes) || !length(nodes)) {
    stop("tree$nodes must be a non-empty list of node records", call. = FALSE)
  }
  if (!is.character(cols) || !length(cols) || anyNA(cols) || any(!nzchar(cols))) {
    stop("tree$columns must be a non-empty character vector of covariate names", call. = FALSE)
  }
  if (anyDuplicated(cols)) {
    stop("tree$columns must contain unique covariate names", call. = FALSE)
  }
  if (is.null(act_raw) || !length(act_raw) || anyNA(act_raw)) {
    stop("tree$action.names must be a non-empty vector without missing values", call. = FALSE)
  }
  action_names <- as.character(act_raw)
  if (any(!nzchar(action_names)) || anyDuplicated(action_names)) {
    stop("tree$action.names must contain unique non-empty names", call. = FALSE)
  }

  disp_var <- function(v) {
    if (!is.null(var_labels) && v %in% names(var_labels)) {
      as.character(var_labels[[v]])[[1L]]
    } else {
      v
    }
  }
  disp_act <- function(a) {
    if (!is.null(action_labels) && a %in% names(action_labels)) {
      as.character(action_labels[[a]])[[1L]]
    } else {
      a
    }
  }

  n_nodes <- length(nodes)
  n_cols <- length(cols)
  n_acts <- length(action_names)
  visited <- logical(n_nodes)
  leaves_acc <- list()
  edges_acc <- list()
  split_vars_order <- character(0)
  max_depth <- 0L

  walk <- function(node_id, depth, conds, bounds) {
    if (!is.numeric(node_id) || length(node_id) != 1L || is.na(node_id) ||
        node_id < 1 || node_id > n_nodes || node_id != as.integer(node_id)) {
      stop("tree contains an out-of-range child node index: ", node_id, call. = FALSE)
    }
    nid <- as.integer(node_id)
    if (visited[[nid]]) {
      stop("tree$nodes contains a cycle or shared child at node ", nid, call. = FALSE)
    }
    visited[[nid]] <<- TRUE
    if (depth > max_depth) max_depth <<- as.integer(depth)

    nd <- nodes[[nid]]
    if (!is.list(nd) || !is.logical(nd$is_leaf) || length(nd$is_leaf) != 1L || is.na(nd$is_leaf)) {
      stop("tree$nodes[[", nid, "]] must contain a scalar logical is_leaf field", call. = FALSE)
    }

    if (isTRUE(nd$is_leaf)) {
      act <- nd$action
      if (!is.numeric(act) || length(act) != 1L || is.na(act) ||
          act < 1 || act > n_acts || act != as.integer(act)) {
        stop("leaf node ", nid, " has invalid action index: ", act, call. = FALSE)
      }
      act_i <- as.integer(act)
      act_nm <- action_names[[act_i]]
      rule_str <- if (length(conds)) paste(conds, collapse = " & ") else "All"
      leaves_acc[[length(leaves_acc) + 1L]] <<- list(
        node_id = nid,
        depth = as.integer(depth),
        action_index = act_i,
        action_name = act_nm,
        action_label = disp_act(act_nm),
        rule = rule_str,
        bounds = bounds
      )
      return(invisible(NULL))
    }

    if (depth >= 2L) {
      stop("margotrs policy-tree tools support trees up to depth 2 (found split at depth ", depth, ")", call. = FALSE)
    }
    sv_idx <- nd$split_variable
    sv_val <- nd$split_value
    lc <- nd$left_child
    rc <- nd$right_child
    if (!is.numeric(sv_idx) || length(sv_idx) != 1L || is.na(sv_idx) ||
        sv_idx < 1 || sv_idx > n_cols || sv_idx != as.integer(sv_idx)) {
      stop("internal node ", nid, " has invalid split_variable index: ", sv_idx, call. = FALSE)
    }
    if (!is.numeric(sv_val) || length(sv_val) != 1L || !is.finite(sv_val)) {
      stop("internal node ", nid, " must have a finite numeric split_value", call. = FALSE)
    }
    if (is.null(lc) || is.null(rc)) {
      stop("internal node ", nid, " is missing left_child or right_child", call. = FALSE)
    }
    var_nm <- cols[[as.integer(sv_idx)]]
    if (!(var_nm %in% split_vars_order)) {
      split_vars_order <<- c(split_vars_order, var_nm)
    }
    var_lbl <- disp_var(var_nm)
    cut_lbl <- .margotrs_fmt_cut(sv_val, digits = digits)

    edges_acc[[length(edges_acc) + 1L]] <<- list(
      parent_id = nid, child_id = as.integer(lc), side = "left",
      variable = var_nm, var_label = var_lbl, split_value = as.numeric(sv_val),
      edge_label = paste0(var_lbl, " <= ", cut_lbl),
      short_label = paste0("<= ", cut_lbl),
      depth_from = as.integer(depth), depth_to = as.integer(depth + 1L)
    )
    edges_acc[[length(edges_acc) + 1L]] <<- list(
      parent_id = nid, child_id = as.integer(rc), side = "right",
      variable = var_nm, var_label = var_lbl, split_value = as.numeric(sv_val),
      edge_label = paste0(var_lbl, " > ", cut_lbl),
      short_label = paste0("> ", cut_lbl),
      depth_from = as.integer(depth), depth_to = as.integer(depth + 1L)
    )

    b_left <- bounds
    cur_l <- if (var_nm %in% names(b_left)) b_left[[var_nm]] else c(-Inf, Inf)
    b_left[[var_nm]] <- c(cur_l[[1L]], min(cur_l[[2L]], as.numeric(sv_val)))

    b_right <- bounds
    cur_r <- if (var_nm %in% names(b_right)) b_right[[var_nm]] else c(-Inf, Inf)
    b_right[[var_nm]] <- c(max(cur_r[[1L]], as.numeric(sv_val)), cur_r[[2L]])

    walk(lc, depth + 1L, c(conds, paste0(var_lbl, " <= ", cut_lbl)), b_left)
    walk(rc, depth + 1L, c(conds, paste0(var_lbl, " > ", cut_lbl)), b_right)
  }

  walk(1L, 0L, character(0), list())

  n_leaves <- length(leaves_acc)
  leaf_ids <- paste0("leaf_", seq_len(n_leaves))
  for (i in seq_len(n_leaves)) {
    leaves_acc[[i]]$leaf_index <- i
    leaves_acc[[i]]$leaf_id <- leaf_ids[[i]]
  }

  leaves_df <- data.frame(
    leaf_id = leaf_ids,
    node_id = vapply(leaves_acc, `[[`, integer(1L), "node_id"),
    depth = vapply(leaves_acc, `[[`, integer(1L), "depth"),
    action_index = vapply(leaves_acc, `[[`, integer(1L), "action_index"),
    action = vapply(leaves_acc, `[[`, character(1L), "action_name"),
    action_label = vapply(leaves_acc, `[[`, character(1L), "action_label"),
    rule = vapply(leaves_acc, `[[`, character(1L), "rule"),
    stringsAsFactors = FALSE
  )

  edges_df <- if (length(edges_acc)) {
    data.frame(
      parent_id = vapply(edges_acc, `[[`, integer(1L), "parent_id"),
      child_id = vapply(edges_acc, `[[`, integer(1L), "child_id"),
      side = vapply(edges_acc, `[[`, character(1L), "side"),
      variable = vapply(edges_acc, `[[`, character(1L), "variable"),
      var_label = vapply(edges_acc, `[[`, character(1L), "var_label"),
      split_value = vapply(edges_acc, `[[`, numeric(1L), "split_value"),
      edge_label = vapply(edges_acc, `[[`, character(1L), "edge_label"),
      short_label = vapply(edges_acc, `[[`, character(1L), "short_label"),
      depth_from = vapply(edges_acc, `[[`, integer(1L), "depth_from"),
      depth_to = vapply(edges_acc, `[[`, integer(1L), "depth_to"),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(
      parent_id = integer(0), child_id = integer(0), side = character(0),
      variable = character(0), var_label = character(0), split_value = numeric(0),
      edge_label = character(0), short_label = character(0),
      depth_from = integer(0), depth_to = integer(0), stringsAsFactors = FALSE
    )
  }

  list(
    nodes = nodes,
    columns = cols,
    action_names = action_names,
    depth = as.integer(max_depth),
    split_vars = split_vars_order,
    leaves = leaves_df,
    leaf_bounds = stats::setNames(lapply(leaves_acc, `[[`, "bounds"), leaf_ids),
    edges = edges_df,
    raw_tree = list(nodes = nodes, columns = cols, action.names = action_names)
  )
}

.margotrs_extract_num_col <- function(data, v) {
  col_v <- data[[v]]
  if (!is.null(dim(col_v)) || is.factor(col_v) || is.character(col_v) || !is.atomic(col_v)) {
    stop("splitting column '", v, "' must be a numeric vector (got ", paste(class(col_v), collapse = "/"), ")", call. = FALSE)
  }
  as.numeric(col_v)
}

.margotrs_route_policy_tree <- function(parsed, data) {
  if (!is.data.frame(data)) {
    stop("data must be a data.frame", call. = FALSE)
  }
  sv <- parsed$split_vars
  if (length(sv)) {
    miss_cols <- setdiff(sv, names(data))
    if (length(miss_cols)) {
      stop("data is missing policy-tree splitting column(s): ", paste(miss_cols, collapse = ", "), call. = FALSE)
    }
    for (v in sv) {
      num_v <- .margotrs_extract_num_col(data, v)
      n_bad <- sum(!is.finite(num_v))
      if (n_bad > 0L) {
        stop("splitting column '", v, "' contains ", n_bad, " missing or non-finite value(s)", call. = FALSE)
      }
    }
  }

  n <- nrow(data)
  if (n == 0L) {
    return(list(leaf_index = integer(0), leaf_id = character(0),
                action_index = integer(0), action = character(0)))
  }

  nodes <- parsed$nodes
  cols <- parsed$columns
  node_to_leaf_idx <- stats::setNames(seq_len(nrow(parsed$leaves)), as.character(parsed$leaves$node_id))

  # Vectorised routing from root (at most 2 steps since depth <= 2)
  cur_node <- rep(1L, n)
  for (step in seq_len(max(1L, parsed$depth + 1L))) {
    uniq_nodes <- unique(cur_node)
    moved <- FALSE
    for (nid in uniq_nodes) {
      nd <- nodes[[nid]]
      if (isTRUE(nd$is_leaf)) next
      moved <- TRUE
      idx <- which(cur_node == nid)
      v_nm <- cols[[as.integer(nd$split_variable)]]
      vals <- as.numeric(data[[v_nm]][idx])
      go_left <- vals <= as.numeric(nd$split_value)
      cur_node[idx[go_left]] <- as.integer(nd$left_child)
      cur_node[idx[!go_left]] <- as.integer(nd$right_child)
    }
    if (!moved) break
  }

  leaf_idx <- unname(node_to_leaf_idx[as.character(cur_node)])
  if (anyNA(leaf_idx)) {
    stop("internal error: failed to route all rows to terminal leaves", call. = FALSE)
  }
  list(
    leaf_index = as.integer(leaf_idx),
    leaf_id = parsed$leaves$leaf_id[leaf_idx],
    action_index = parsed$leaves$action_index[leaf_idx],
    action = parsed$leaves$action[leaf_idx]
  )
}

.margotrs_resolve_treated_action <- function(action_names, treated_action, policy_name = NULL) {
  if (length(action_names) != 2L) {
    stop("margotrs_tree_evaluate() requires a 2-action policy tree (found ",
         length(action_names), " actions: ", paste(action_names, collapse = ", "), ")", call. = FALSE)
  }
  if (is.null(treated_action)) {
    if (!is.null(policy_name) && !is.na(policy_name) && policy_name %in% action_names) {
      return(as.character(policy_name))
    }
    stop("specify treated_action explicitly (must match one of tree$action.names: ",
         paste(sprintf("'%s'", action_names), collapse = ", "),
         "); automatic matching is only used when scores$policy matches an action name", call. = FALSE)
  }
  if (is.numeric(treated_action) && length(treated_action) == 1L && !is.na(treated_action) &&
      treated_action %in% c(1, 2)) {
    return(action_names[[as.integer(treated_action)]])
  }
  if (is.character(treated_action) && length(treated_action) == 1L && !is.na(treated_action) &&
      treated_action %in% action_names) {
    return(treated_action)
  }
  stop("treated_action must be 1, 2, or one of ",
       paste(sprintf("'%s'", action_names), collapse = ", "), call. = FALSE)
}

# Compute single-leaf contrast statistics when all evaluation rows land in one leaf.
.margotrs_single_leaf_subgroup <- function(sc, aligned, leaf_id, conf_level) {
  n <- length(sc$score)
  B <- matrix(1.0, nrow = n, ncol = 1L, dimnames = list(NULL, leaf_id))
  w_sum <- sum(aligned$w_share)
  w2_sum <- sum(aligned$w_share^2)
  eff_n <- (w_sum^2) / w2_sum
  max_w <- max(aligned$w_share) / w_sum
  n_cl <- length(unique(aligned$cluster))

  proj <- .margotrs_cluster_project(B, sc$score, aligned$w_share, aligned$cluster)
  z <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)
  g_units <- proj$n_clusters
  base_avail <- g_units >= 2L && !identical(sc$engine_interval_status, "unavailable")
  st <- .margotrs_het_status_vec(sc, n_cl, base_available = base_avail)
  lev <- .margotrs_leverage_mat(proj$U_scaled, n_cl)
  w <- .margotrs_wald_vec(unname(proj$coef), proj$U_scaled, g_units, z, st$available,
                          omit_p_value = identical(sc$estimand, "policy_mean"))
  st <- .margotrs_apply_zero_se(st, w)

  data.frame(
    group = leaf_id,
    estimand = sc$estimand,
    n = as.integer(n),
    n_clusters = as.integer(n_cl),
    effective_n = eff_n,
    max_normalised_weight = max_w,
    target_share = 1.0,
    estimate = unname(proj$coef[[1L]]),
    std_error = w$se[[1L]],
    conf_level = conf_level,
    ci_low = w$ci_low[[1L]],
    ci_high = w$ci_high[[1L]],
    band_low = NA_real_,
    band_high = NA_real_,
    p_value = w$p_value[[1L]],
    interval_type = "pointwise_subgroup",
    interval_status = st$status[[1L]],
    engine_interval_status = sc$engine_interval_status,
    unavailable_reasons = st$reasons[[1L]],
    max_unit_variance_share = lev$max_unit_variance_share[[1L]],
    top_1pct_variance_share = lev$top_1pct_variance_share[[1L]],
    variance_n_eff = lev$variance_n_eff[[1L]],
    trim = sc$trim,
    trim_scope = sc$trim_scope,
    stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# Exported policy-tree evaluator
# ---------------------------------------------------------------------------

#' Evaluate an externally fitted policy tree on policy-contrast scores
#'
#' Evaluates a frozen depth-0, depth-1, or depth-2 policy tree (such as a native
#' `policytree::policy_tree` object or an equivalent plain list with `nodes`,
#' `columns`, and `action.names`) against doubly robust policy-contrast scores.
#' Leaf-level signed policy contrasts are estimated on the raw
#' policy-minus-reference scale by composing [margotrs_subgroups()] (with an
#' exact single-leaf fallback when only one terminal leaf is populated), and
#' whole-rule net value, paired gains, between-leaf contrast, and
#' development/evaluation disjointness are computed by composing
#' [margotrs_policy_value()].
#'
#' The `policytree` package is not required at install or runtime; trees are
#' duck-typed from their list fields and routed with the exact left-inclusive
#' inequality (`x <= split_value` goes to `left_child`, `x > split_value` goes
#' to `right_child`).
#'
#' @param x A paired `"margotrs_scores"` object (`estimand = "difference"`),
#'   a `"margotrs_fit"` or `"margotrs_lmtp_survival_fit"` object, or a path to
#'   a saved report directory / JSON file.
#' @param tree A fitted `policy_tree` object (depth 0, 1, or 2) or a list with
#'   elements `nodes`, `columns`, and `action.names`.
#' @param data Evaluation data frame containing participant IDs, optional
#'   weights/clusters, and all splitting covariates used by `tree`.
#' @param id Participant identifier column name (default `"id"`).
#' @param weight Optional sampling weight column name.
#' @param cluster Optional cluster identifier column name.
#' @param dev_scores Optional development-sample `"margotrs_scores"` object (or
#'   fit/path) used to verify participant and cluster disjointness.
#' @param dev_data Optional development-sample data frame used together with
#'   `dev_scores` for disjointness checks.
#' @param dev_id,dev_weight,dev_cluster Column names in `dev_data` (defaulting
#'   to `id`, `weight`, and `cluster`).
#' @param threshold Finite numeric per-unit treatment cost or benefit threshold
#'   forwarded to [margotrs_policy_value()] (default `0`; negative values are
#'   permitted, for example for harm-withholding thresholds or development-sample
#'   average effects of opposite sign to `direction`). For a development-ATE
#'   threshold pass `dev_scores$marginal_point` when `direction = "higher"` and
#'   `-dev_scores$marginal_point` when `direction = "lower"`.
#' @param threshold_source Optional single non-empty character label recording
#'   how `threshold` was specified (for example `"fixed"` or
#'   `"development_ate"`); forwarded to [margotrs_policy_value()] (defaults to
#'   `"zero"` when `threshold == 0` and `"fixed"` otherwise). Passed by name
#'   after `...` to preserve positional compatibility with `direction`.
#' @param direction Whether higher (`"higher"`, default) or lower (`"lower"`,
#'   e.g. mortality or cumulative incidence) outcomes represent benefit. Leaf
#'   estimates remain on the raw policy-minus-reference scale; policy-value
#'   gains and the decision boundary (`+threshold` for `"higher"`, `-threshold`
#'   for `"lower"`) follow `direction`.
#' @param treated_action Which of the two actions in `tree$action.names`
#'   corresponds to assigning `scores$policy` (`1`, `2`, or an exact action
#'   name). When `NULL` (default), `scores$policy` is matched automatically if
#'   it appears in `tree$action.names`; otherwise an explicit value is required
#'   to prevent silent sign flips.
#' @param outcome,policy,reference,ref Optional score-selection arguments when
#'   `x` is a fit object or report path.
#' @param conf_level Two-sided confidence level in `(0, 1)` (default `0.95`).
#' @param allow_partial,allow_degraded,allow_trimmed,bin Score-extraction flags
#'   forwarded when `x` is a fit object or report path.
#' @param ... Reserved; unexpected arguments raise an error.
#' @param band_draws Optional integer number of multiplier draws for
#'   simultaneous sup-t leaf confidence bands (default `NULL` uses 5,000).
#' @param band_seed Integer RNG seed for simultaneous leaf bands (default `1L`).
#'
#' @return An S3 object of class `"margotrs_tree_eval"` with components:
#'   - `leaves`: canonical left-to-right data frame of all terminal leaves
#'     (retaining empty leaves with `n = 0L` and `interval_status = "unavailable"`),
#'     with leaf rule, assigned action, `treated` flag, `weighted_share`, raw
#'     signed policy contrast `estimate`, pointwise CI, simultaneous sup-t band
#'     (covering populated leaves), p-value, and variance-leverage diagnostics.
#'   - `subgroups`: the underlying `"margotrs_subgroups"` object when at least
#'     two leaves are populated (`NULL` when only one leaf is populated).
#'   - `policy_value`: the composed `"margotrs_policy_value"` object for the
#'     whole tree rule (paired gains vs universal control and universal treated,
#'     between-leaf contrast, and disjointness verification).
#'   - `tree`: parsed tree structure (`nodes`, `columns`, `action_names`,
#'     `depth`, `split_vars`, `edges`, `leaf_bounds`).
#'   - `eval_covariates`: compact data frame containing only the aligned
#'     splitting covariates and normalised evaluation weights for partition
#'     plotting (no participant IDs, clusters, or outcomes).
#'   - `metadata`: list of cohort, policy, direction, threshold, disjointness,
#'     and tree summary metadata.
#'
#' @seealso [margotrs_plot_policy_tree()], [margotrs_subgroups()],
#'   [margotrs_policy_value()]
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("eval_df") && exists("fitted_tree")) {
#'   fit <- margotrs_read(run_dir)
#'   sc <- margotrs_scores(fit, outcome = "y")
#'   ev <- margotrs_tree_evaluate(sc, fitted_tree, data = eval_df, id = "id")
#'   plot(ev, type = "tree")
#' }
#' }
#' @export
margotrs_tree_evaluate <- function(
  x, tree, data, id = "id", weight = NULL, cluster = NULL,
  dev_scores = NULL, dev_data = NULL, dev_id = id, dev_weight = weight,
  dev_cluster = cluster, threshold = 0, direction = c("higher", "lower"),
  treated_action = NULL, outcome = NULL, policy = NULL, reference = NULL,
  ref = NULL, conf_level = 0.95, allow_partial = FALSE,
  allow_degraded = FALSE, allow_trimmed = FALSE, bin = NULL, ...,
  threshold_source = NULL, band_draws = NULL, band_seed = 1L
) {
  .margotrs_reject_dots(...)
  direction <- match.arg(direction)
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_flag(allow_trimmed, "allow_trimmed")
  .margotrs_check_conf_level(conf_level)
  .margotrs_check_band_args(band_draws, band_seed, conf_level, check_tail = FALSE)
  if (!is.numeric(threshold) || length(threshold) != 1L || !is.null(dim(threshold)) || !is.finite(threshold)) {
    stop("threshold must be a single finite numeric scalar", call. = FALSE)
  }
  threshold <- as.numeric(threshold)
  if (!is.null(threshold_source) &&
      (!is.character(threshold_source) || length(threshold_source) != 1L ||
       is.na(threshold_source) || !nzchar(threshold_source))) {
    stop("threshold_source must be NULL or a single non-empty character string", call. = FALSE)
  }

  sc <- .margotrs_resolve_scores_arg(
    x, outcome = outcome, policy = policy, reference = reference, ref = ref, arm = NULL,
    allow_partial = allow_partial, allow_degraded = allow_degraded,
    allow_trimmed = allow_trimmed, bin = bin
  )
  .margotrs_eval_require_paired(sc, "margotrs_tree_evaluate()")

  parsed <- .margotrs_parse_policy_tree(tree)
  treated_nm <- .margotrs_resolve_treated_action(parsed$action_names, treated_action, policy_name = sc$policy)
  control_nm <- setdiff(parsed$action_names, treated_nm)[[1L]]

  # Reconcile cohort alignment first so routing checks operate on the exact evaluation cohort
  aligned <- .margotrs_align_and_reconcile(
    sc, data, id = id, weight = weight, cluster = cluster,
    target_col = NULL, target_label = "data"
  )
  id_chr <- .margotrs_format_ids(data[[id]], paste0("data$", id))
  idx_sc <- match(sc$id, id_chr)
  eval_data_aligned <- data[idx_sc, , drop = FALSE]
  routed <- .margotrs_route_policy_tree(parsed, eval_data_aligned)

  assign_vec <- as.integer(routed$action == treated_nm)
  leaf_fac <- factor(routed$leaf_id, levels = parsed$leaves$leaf_id)

  # Add temporary non-colliding columns for delegating to margotrs_policy_value() and margotrs_subgroups()
  assign_col <- ".margotrs_tree_assign"
  while (assign_col %in% names(eval_data_aligned)) assign_col <- paste0(assign_col, "_")
  leaf_col <- ".margotrs_tree_leaf"
  while (leaf_col %in% names(eval_data_aligned)) leaf_col <- paste0(leaf_col, "_")
  eval_df <- eval_data_aligned
  eval_df[[assign_col]] <- assign_vec
  eval_df[[leaf_col]] <- leaf_fac

  # Whole-rule policy value, paired gains, between-leaf contrast, and verified disjointness
  pv <- margotrs_policy_value(
    sc, eval_df, assign = assign_col, id = id, weight = weight, cluster = cluster,
    dev_scores = dev_scores, dev_data = dev_data, dev_id = dev_id,
    dev_weight = dev_weight, dev_cluster = dev_cluster,
    threshold = threshold, threshold_source = threshold_source,
    direction = direction,
    conf_level = conf_level, allow_partial = allow_partial,
    allow_degraded = allow_degraded, allow_trimmed = allow_trimmed, bin = bin
  )

  # Leaf-level signed policy contrasts (raw policy-minus-reference scale)
  pop_levels <- levels(leaf_fac)[tabulate(as.integer(leaf_fac), nbins = nlevels(leaf_fac)) > 0L]
  sg <- NULL
  if (length(pop_levels) >= 2L) {
    sg <- margotrs_subgroups(
      sc, eval_df, group = leaf_col, id = id, weight = weight, cluster = cluster,
      contrasts = "none", na_action = "fail", conf_level = conf_level,
      allow_partial = allow_partial, allow_degraded = allow_degraded,
      allow_trimmed = allow_trimmed, bin = bin,
      band_draws = band_draws, band_seed = band_seed
    )
    pop_tbl <- sg$groups
  } else {
    pop_tbl <- .margotrs_single_leaf_subgroup(sc, aligned, pop_levels[[1L]], conf_level)
  }

  # Merge populated leaf estimates onto ALL canonical terminal leaves (retaining empty leaves)
  n_leaves <- nrow(parsed$leaves)
  leaves_out <- data.frame(
    leaf_id = parsed$leaves$leaf_id,
    node_id = parsed$leaves$node_id,
    depth = parsed$leaves$depth,
    rule = parsed$leaves$rule,
    action = parsed$leaves$action,
    treated = parsed$leaves$action == treated_nm,
    n = integer(n_leaves),
    n_clusters = integer(n_leaves),
    effective_n = rep(NA_real_, n_leaves),
    weighted_share = numeric(n_leaves),
    estimate = rep(NA_real_, n_leaves),
    std_error = rep(NA_real_, n_leaves),
    conf_level = rep(conf_level, n_leaves),
    ci_low = rep(NA_real_, n_leaves),
    ci_high = rep(NA_real_, n_leaves),
    band_low = rep(NA_real_, n_leaves),
    band_high = rep(NA_real_, n_leaves),
    p_value = rep(NA_real_, n_leaves),
    interval_status = rep("unavailable", n_leaves),
    unavailable_reasons = rep("empty_leaf", n_leaves),
    max_unit_variance_share = rep(NA_real_, n_leaves),
    stringsAsFactors = FALSE
  )
  m_idx <- match(pop_tbl$group, leaves_out$leaf_id)
  leaves_out$n[m_idx] <- as.integer(pop_tbl$n)
  leaves_out$n_clusters[m_idx] <- as.integer(pop_tbl$n_clusters)
  leaves_out$effective_n[m_idx] <- pop_tbl$effective_n
  leaves_out$weighted_share[m_idx] <- pop_tbl$target_share
  leaves_out$estimate[m_idx] <- pop_tbl$estimate
  leaves_out$std_error[m_idx] <- pop_tbl$std_error
  leaves_out$ci_low[m_idx] <- pop_tbl$ci_low
  leaves_out$ci_high[m_idx] <- pop_tbl$ci_high
  leaves_out$band_low[m_idx] <- pop_tbl$band_low
  leaves_out$band_high[m_idx] <- pop_tbl$band_high
  leaves_out$p_value[m_idx] <- pop_tbl$p_value
  leaves_out$interval_status[m_idx] <- pop_tbl$interval_status
  leaves_out$unavailable_reasons[m_idx] <- pop_tbl$unavailable_reasons
  leaves_out$max_unit_variance_share[m_idx] <- pop_tbl$max_unit_variance_share

  # Compact privacy-safe covariate subset for partition plotting (splitting vars + weight share only)
  eval_cov <- data.frame(
    .w_share = aligned$w_share,
    .leaf_id = routed$leaf_id,
    .treated = assign_vec == 1L,
    stringsAsFactors = FALSE
  )
  for (v in parsed$split_vars) {
    eval_cov[[v]] <- as.numeric(eval_data_aligned[[v]])
  }

  # Development sample size metadata when supplied
  dev_n <- NA_integer_
  if (!is.null(dev_data) && is.data.frame(dev_data)) {
    dev_n <- as.integer(nrow(dev_data))
  } else if (!is.null(dev_scores) && inherits(dev_scores, "margotrs_scores") && !is.null(dev_scores$id)) {
    dev_n <- as.integer(length(dev_scores$id))
  }

  n_banded <- sum(is.finite(leaves_out$band_low) & is.finite(leaves_out$band_high))
  band_scope_str <- if (n_banded == 0L) {
    "none"
  } else if (n_banded == n_leaves) {
    "all_leaves"
  } else {
    "active_leaves_only"
  }
  disj_status <- pv$metadata$disjointness
  meta <- list(
    outcome = sc$outcome,
    policy = sc$policy,
    reference = sc$reference,
    estimand = sc$estimand,
    direction = direction,
    threshold = threshold,
    threshold_source = pv$metadata$threshold_source,
    decision_boundary = if (identical(direction, "lower")) -threshold else threshold,
    treated_action = treated_nm,
    control_action = control_nm,
    conf_level = conf_level,
    n = as.integer(length(sc$id)),
    n_units = as.integer(aligned$n_clusters),
    sampling_unit = sc$sampling_unit,
    disjointness = disj_status,
    held_out_verified = identical(disj_status, "verified_ids_clusters"),
    verification_basis = pv$metadata$verification_basis,
    dev_n = dev_n,
    tree_depth = parsed$depth,
    split_vars = parsed$split_vars,
    n_leaves = as.integer(n_leaves),
    n_populated_leaves = as.integer(length(pop_levels)),
    n_empty_leaves = as.integer(n_leaves - length(pop_levels)),
    band_scope = band_scope_str,
    band_critical_value = if (!is.null(sg) && !is.null(sg$simultaneous_band)) sg$simultaneous_band$groups_crit_value else NA_real_,
    omnibus_test = if (!is.null(sg)) sg$omnibus_test else NULL
  )

  structure(
    list(
      leaves = leaves_out,
      subgroups = sg,
      policy_value = pv,
      tree = parsed,
      eval_covariates = eval_cov,
      metadata = meta
    ),
    class = "margotrs_tree_eval"
  )
}

#' Print a margotrs policy-tree evaluation
#'
#' @param x A `"margotrs_tree_eval"` object from [margotrs_tree_evaluate()].
#' @param ... Unused.
#' @return Invisibly returns `x`.
#' @export
print.margotrs_tree_eval <- function(x, ...) {
  m <- x$metadata
  hdr_prefix <- if (isTRUE(m$held_out_verified)) "margotrs held-out policy tree" else "margotrs policy tree"
  cat(sprintf("%s (%s vs %s / %s, depth = %d, direction = %s, threshold = %g [%s])\n",
              hdr_prefix, m$policy, m$reference, m$outcome, m$tree_depth, m$direction,
              m$threshold, m$threshold_source))
  cat(sprintf("  n = %d  units = %d (%s)  disjointness = %s  treated_action = %s\n",
              m$n, m$n_units, m$sampling_unit, m$disjointness, m$treated_action))
  if (!is.na(m$dev_n)) {
    cat(sprintf("  development n = %d\n", m$dev_n))
  }
  cat("\nLeaf policy contrasts (raw ", m$policy, " - ", m$reference, " scale):\n", sep = "")
  show_cols <- intersect(
    c("leaf_id", "rule", "action", "n", "weighted_share", "estimate", "std_error",
      "ci_low", "ci_high", "band_low", "band_high", "interval_status"),
    names(x$leaves)
  )
  print(x$leaves[, show_cols, drop = FALSE], row.names = FALSE)
  if (!is.null(x$policy_value) && !is.null(x$policy_value$comparisons)) {
    cat("\nWhole-rule net-value gains (direction = ", m$direction, ", net of threshold = ", m$threshold, "):\n", sep = "")
    cc <- x$policy_value$comparisons
    print(cc[, intersect(c("comparison", "estimate", "std_error", "ci_low", "ci_high", "p_value", "interval_status"), names(cc)), drop = FALSE],
          row.names = FALSE)
  }
  if (!is.null(m$omnibus_test) && is.list(m$omnibus_test)) {
    ot <- m$omnibus_test
    if (is.finite(ot$p_value)) {
      cat(sprintf("\nLeaf equal-effects omnibus test: chi2(%d) = %.2f, p = %s [%s]\n",
                  ot$df, ot$statistic,
                  if (ot$p_value < 1e-4) "< 0.0001" else formatC(ot$p_value, format = "f", digits = 4L),
                  ot$status))
    }
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# Internal Tufte monochrome policy-tree plotting helpers
# ---------------------------------------------------------------------------

.margotrs_wquant <- function(x, w, probs) {
  ok <- is.finite(x) & is.finite(w) & w > 0
  x <- x[ok]; w <- w[ok]
  if (!length(x)) return(rep(NA_real_, length(probs)))
  ord <- order(x)
  x <- x[ord]; w <- w[ord]
  cw <- cumsum(w) / sum(w)
  vapply(probs, function(p) {
    idx <- which(cw >= p)
    if (length(idx)) x[[idx[[1L]]]] else x[[length(x)]]
  }, numeric(1L))
}

.margotrs_leaf_share_by_node <- function(parsed, leaf_shares) {
  # Bottom-up sum of weighted shares so each branch width reflects routed evaluation share
  shares <- stats::setNames(numeric(length(parsed$nodes)), as.character(seq_along(parsed$nodes)))
  for (i in seq_len(nrow(parsed$leaves))) {
    shares[[as.character(parsed$leaves$node_id[[i]])]] <- leaf_shares[[i]]
  }
  # Process internal nodes from deepest to root
  if (nrow(parsed$edges) > 0L) {
    depths <- sort(unique(parsed$edges$depth_from), decreasing = TRUE)
    for (d in depths) {
      sub_e <- parsed$edges[parsed$edges$depth_from == d, , drop = FALSE]
      for (pid in unique(sub_e$parent_id)) {
        ch <- sub_e$child_id[sub_e$parent_id == pid]
        shares[[as.character(pid)]] <- sum(shares[as.character(ch)], na.rm = TRUE)
      }
    }
  }
  shares
}

.margotrs_node_y_positions <- function(parsed) {
  # Place terminal leaves at y = n_leaves, ..., 1 (top to bottom) and internal nodes at midpoint of children
  n_leaves <- nrow(parsed$leaves)
  y_map <- stats::setNames(rep(NA_real_, length(parsed$nodes)), as.character(seq_along(parsed$nodes)))
  for (i in seq_len(n_leaves)) {
    y_map[[as.character(parsed$leaves$node_id[[i]])]] <- as.numeric(n_leaves - i + 1L)
  }
  if (nrow(parsed$edges) > 0L) {
    depths <- sort(unique(parsed$edges$depth_from), decreasing = TRUE)
    for (d in depths) {
      sub_e <- parsed$edges[parsed$edges$depth_from == d, , drop = FALSE]
      for (pid in unique(sub_e$parent_id)) {
        ch <- sub_e$child_id[sub_e$parent_id == pid]
        y_map[[as.character(pid)]] <- mean(y_map[as.character(ch)])
      }
    }
  }
  y_map
}

.margotrs_node_depth_map <- function(parsed) {
  d_map <- stats::setNames(rep(0L, length(parsed$nodes)), as.character(seq_along(parsed$nodes)))
  if (nrow(parsed$edges) > 0L) {
    for (i in seq_len(nrow(parsed$edges))) {
      d_map[[as.character(parsed$edges$child_id[[i]])]] <- parsed$edges$depth_to[[i]]
    }
  }
  d_map
}

.margotrs_fmt_signed <- function(val, digits = 2L) {
  d <- as.integer(digits)
  v <- if (is.finite(val) && abs(val) < 0.5 * (10^(-d))) 0.0 else val
  sprintf("%+.*f", d, v)
}

.margotrs_fit_cex <- function(txt, max_in, base_cex, min_cex = 0.52) {
  if (!nzchar(txt) || !is.finite(max_in) || max_in <= 0) return(base_cex)
  w <- graphics::strwidth(txt, units = "inches", cex = base_cex)
  if (!is.finite(w) || w <= max_in) return(base_cex)
  max(min_cex, base_cex * (max_in / w) * 0.97)
}

.margotrs_tree_subtitle_lines <- function(eval_obj, digits = 2L) {
  m <- eval_obj$metadata
  pv <- eval_obj$policy_value
  line1 <- sprintf("n = %d (units = %d, %s) | %s",
                   m$n, m$n_units, m$sampling_unit,
                   if (isTRUE(m$held_out_verified)) {
                     if (!is.na(m$dev_n)) sprintf("disjointness verified (dev n = %d)", m$dev_n) else "disjointness verified"
                   } else {
                     "UNVERIFIED SPLIT"
                   })
  comp <- pv$comparisons
  fmt_gain <- function(cmp_name, label) {
    row <- comp[comp$comparison == cmp_name, , drop = FALSE]
    if (!nrow(row) || !is.finite(row$estimate[[1L]])) return(NULL)
    est_s <- .margotrs_fmt_signed(row$estimate[[1L]], digits = digits)
    if (is.finite(row$ci_low[[1L]]) && is.finite(row$ci_high[[1L]])) {
      sprintf("%s %s [%s, %s]", label, est_s,
              .margotrs_fmt_signed(row$ci_low[[1L]], digits = digits),
              .margotrs_fmt_signed(row$ci_high[[1L]], digits = digits))
    } else {
      rsn <- if ("unavailable_reasons" %in% names(row)) as.character(row$unavailable_reasons[[1L]]) else NA_character_
      tag <- if (!is.na(rsn) && grepl("no_observed_assignment_disagreement", rsn, fixed = TRUE)) {
        "no disagreement"
      } else {
        "CI unavailable"
      }
      sprintf("%s %s (%s)", label, est_s, tag)
    }
  }
  g_ctl <- fmt_gain("rule - universal_control", "Net gain vs control:")
  g_trt <- fmt_gain("rule - universal_treated", "vs treated:")
  parts2 <- c(g_ctl, g_trt)
  if (identical(m$direction, "lower")) {
    parts2 <- c(parts2, "benefit = lower outcome")
  }
  if (m$threshold != 0) {
    parts2 <- c(parts2, sprintf("threshold = %.*f", digits, m$threshold))
  }
  line2 <- paste(parts2, collapse = "  |  ")
  c(line1, line2)
}

# Draw left-to-right dendrogram joined to aligned leaf forest plot in a single coordinate frame.
.margotrs_draw_tree_panel <- function(parsed, eval_obj = NULL, action_labels = NULL,
                                      digits = 2L, main = NULL) {
  pal <- .margotrs_plot_palette()
  has_eval <- !is.null(eval_obj)
  leaves <- if (has_eval) eval_obj$leaves else parsed$leaves
  n_leaves <- nrow(leaves)
  depth <- parsed$depth

  act_lbl <- function(a) {
    if (!is.null(action_labels) && a %in% names(action_labels)) {
      as.character(action_labels[[a]])[[1L]]
    } else {
      a
    }
  }

  din_w <- graphics::par("din")[[1L]]
  compact_narrow <- is.finite(din_w) && din_w < 5.0

  # Format summary text into 3 crisp aligned sub-columns so Action / n (share) / est [CI] line up
  act_texts <- vapply(leaves$action, act_lbl, character(1L))
  if (has_eval) {
    n_texts <- vapply(seq_len(n_leaves), function(i) {
      sprintf("n=%d (%.0f%%)", leaves$n[[i]], 100 * leaves$weighted_share[[i]])
    }, character(1L))
    est_texts <- vapply(seq_len(n_leaves), function(i) {
      if (leaves$n[[i]] == 0L || !is.finite(leaves$estimate[[i]])) {
        "--"
      } else if (is.finite(leaves$ci_low[[i]]) && is.finite(leaves$ci_high[[i]])) {
        sprintf("%.*f [%.*f, %.*f]", digits, leaves$estimate[[i]],
                digits, leaves$ci_low[[i]], digits, leaves$ci_high[[i]])
      } else {
        sprintf("%.*f [NA]", digits, leaves$estimate[[i]])
      }
    }, character(1L))
    right_lines <- paste0(act_texts, "  ", n_texts, "  ", est_texts)
  } else {
    n_texts <- rep("", n_leaves)
    est_texts <- rep("", n_leaves)
    right_lines <- act_texts
  }

  # Single coordinate frame: x in [0, 1], y in [y_lo, y_hi]
  top_mar <- if (has_eval) 4.4 else 2.8
  bot_mar <- if (has_eval) 4.4 else 1.5
  op <- graphics::par(mar = c(bot_mar, 0.8, top_mar, 0.8), xpd = NA)
  on.exit(graphics::par(op), add = TRUE)

  y_lo <- if (compact_narrow && has_eval) 0.25 else 0.45
  y_hi <- n_leaves + 0.62
  graphics::plot.new()
  graphics::plot.window(xlim = c(0, 1), ylim = c(y_lo, y_hi))

  pin_w <- max(1.5, graphics::par("pin")[[1L]])
  ch_y <- graphics::strheight("M", cex = 0.80)
  cex_lbl <- if (compact_narrow) 0.70 else 0.78
  cex_edge <- if (compact_narrow) 0.66 else 0.75

  # Measure exact per-depth edge label widths so depth-1 labels never collide with depth-2 trunks
  edge_arm_frac <- function(d_from) {
    sub_e <- parsed$edges[parsed$edges$depth_from == d_from, , drop = FALSE]
    if (!nrow(sub_e)) return(0.14)
    w_in <- max(graphics::strwidth(sub_e$edge_label, units = "inches", cex = cex_edge), na.rm = TRUE)
    max(0.14, (w_in / pin_w) + 0.045)
  }

  if (has_eval) {
    if (compact_narrow) {
      tree_x0 <- 0.02
      tree_x1 <- if (depth == 0L) 0.14 else 0.44
      depth_xs <- if (depth == 0L) tree_x1 else seq(tree_x0, tree_x1, length.out = depth + 1L)
      for_x0 <- tree_x1 + 0.05
      for_x1 <- 0.96
      col1_x <- col2_x <- col3_x <- NA_real_
    } else {
      ci_hdr <- sprintf("est [%s CI]", .margotrs_fmt_pct(eval_obj$metadata$conf_level))
      w_c1 <- max(graphics::strwidth(c("Action", act_texts), units = "inches", cex = cex_lbl, font = 2L), na.rm = TRUE) / pin_w
      w_c2 <- max(graphics::strwidth(c("n (share)", n_texts), units = "inches", cex = cex_lbl, font = 2L), na.rm = TRUE) / pin_w
      w_c3 <- max(graphics::strwidth(c(ci_hdr, est_texts), units = "inches", cex = cex_lbl, font = 2L), na.rm = TRUE) / pin_w
      col_gap <- 0.018
      txt_frac <- min(0.42, w_c1 + w_c2 + w_c3 + 2 * col_gap + 0.01)

      if (depth == 0L) {
        arm_fracs <- 0.12
      } else {
        arm_fracs <- vapply(seq(0L, depth - 1L), edge_arm_frac, numeric(1L))
      }
      raw_tree_frac <- sum(arm_fracs)
      max_tree_frac <- max(0.28, 0.99 - txt_frac - 0.17 - 0.05)
      if (raw_tree_frac > max_tree_frac) {
        shrink_r <- max_tree_frac / raw_tree_frac
        arm_fracs <- arm_fracs * shrink_r
        cex_edge <- max(0.52, cex_edge * shrink_r)
      }
      tree_x0 <- 0.02
      depth_xs <- if (depth == 0L) tree_x0 + arm_fracs else c(tree_x0, tree_x0 + cumsum(arm_fracs))
      tree_x1 <- depth_xs[[length(depth_xs)]]
      gap1 <- 0.035
      gap2 <- 0.025
      for_x0 <- tree_x1 + gap1
      for_x1 <- max(for_x0 + 0.16, 0.99 - txt_frac - gap2)
      col1_x <- for_x1 + gap2
      col2_x <- col1_x + w_c1 + col_gap
      col3_x <- col2_x + w_c2 + col_gap
    }
  } else {
    max_txt_in <- max(graphics::strwidth(right_lines, units = "inches", cex = cex_lbl + 0.05), na.rm = TRUE)
    txt_frac <- min(0.32, max(0.14, (max_txt_in / pin_w) + 0.04))
    tree_x0 <- 0.04
    tree_x1 <- 0.96 - txt_frac
    depth_xs <- if (depth == 0L) tree_x1 else seq(tree_x0, tree_x1, length.out = depth + 1L)
    col1_x <- tree_x1 + 0.03
  }

  y_map <- .margotrs_node_y_positions(parsed)
  d_map <- .margotrs_node_depth_map(parsed)

  # Subtle #EBEBEB row bands behind treated leaves (matching 2D partition fill)
  if (has_eval) {
    band_half <- if (compact_narrow) 0.40 else 0.38
    for (i in seq_len(n_leaves)) {
      if (isTRUE(leaves$treated[[i]])) {
        yi <- as.numeric(n_leaves - i + 1L)
        graphics::rect(for_x0 - 0.015, yi - band_half, 0.995, yi + band_half,
                       col = "#EBEBEB", border = NA)
      }
    }
  }

  # Draw orthogonal elbow dendrogram using measured per-depth x positions
  x_at_depth <- function(d) {
    if (depth == 0L) return(tree_x1)
    depth_xs[[as.integer(d) + 1L]]
  }

  node_shares <- if (has_eval) .margotrs_leaf_share_by_node(parsed, leaves$weighted_share) else NULL
  if (nrow(parsed$edges) > 0L) {
    for (e_i in seq_len(nrow(parsed$edges))) {
      e <- parsed$edges[e_i, ]
      x_from <- x_at_depth(e$depth_from)
      x_to <- x_at_depth(e$depth_to)
      # If child is a leaf at shallower depth than tree$depth (asymmetric tree), extend cleanly to tree_x1
      ch_is_leaf <- isTRUE(parsed$nodes[[e$child_id]]$is_leaf)
      x_end <- if (ch_is_leaf) tree_x1 else x_to
      y_from <- y_map[[as.character(e$parent_id)]]
      y_to <- y_map[[as.character(e$child_id)]]
      sh <- if (has_eval) node_shares[[as.character(e$child_id)]] else 0.5
      is_empty_br <- has_eval && (!is.finite(sh) || sh <= 0)
      br_lwd <- if (is_empty_br) 0.8 else if (has_eval) 0.7 + 3.6 * min(1, max(0, sh)) else 1.2
      br_col <- if (is_empty_br) "#888888" else pal$primary
      br_lty <- if (is_empty_br) 3L else 1L

      graphics::segments(x_from, y_from, x_from, y_to, col = br_col, lwd = br_lwd, lty = br_lty)
      graphics::segments(x_from, y_to, x_end, y_to, col = br_col, lwd = br_lwd, lty = br_lty)

      # Unboxed split condition label sitting neatly above/below its horizontal arm
      x_mid <- x_from + 0.010
      lbl_y_off <- if (e$side == "left") ch_y * 0.95 else -ch_y * 1.05
      graphics::text(x_mid, y_to + lbl_y_off, labels = e$edge_label,
                     adj = c(0, 0.5), cex = cex_edge, col = pal$primary)
    }
  } else {
    graphics::segments(tree_x0, 1, tree_x1, 1, col = pal$primary, lwd = 2.0)
    graphics::text(tree_x0, 1 + ch_y * 0.95, labels = "All participants", adj = c(0, 0.5),
                   cex = cex_edge, col = pal$primary)
  }

  # Draw small anchor dots at split nodes
  if (nrow(parsed$edges) > 0L) {
    split_ids <- unique(parsed$edges$parent_id)
    for (sid in split_ids) {
      graphics::points(x_at_depth(d_map[[as.character(sid)]]), y_map[[as.character(sid)]],
                       pch = 19, cex = 0.55, col = pal$primary)
    }
  }

  # Draw aligned leaf forest plot when evaluated
  if (has_eval) {
    m <- eval_obj$metadata
    vals <- c(0, m$decision_boundary, leaves$estimate, leaves$ci_low, leaves$ci_high,
              leaves$band_low, leaves$band_high)
    vals <- vals[is.finite(vals)]
    xr <- if (length(vals)) range(vals) else c(-0.5, 0.5)
    pad <- if (diff(xr) == 0) 0.5 else 0.10 * diff(xr)
    xlim_f <- c(xr[[1L]] - pad, xr[[2L]] + pad)
    map_x <- function(v) for_x0 + ((v - xlim_f[[1L]]) / diff(xlim_f)) * (for_x1 - for_x0)

    # Zero hairline and optional decision-threshold line
    x_zero <- map_x(0)
    graphics::segments(x_zero, 0.48, x_zero, n_leaves + 0.42, col = pal$ref, lwd = 0.8, lty = 1L)
    if (is.finite(m$decision_boundary) && m$decision_boundary != 0) {
      x_thr <- map_x(m$decision_boundary)
      graphics::segments(x_thr, 0.48, x_thr, n_leaves + 0.42, col = pal$secondary, lwd = 0.9, lty = 3L)
    }

    has_band <- any(is.finite(leaves$band_low) & is.finite(leaves$band_high))
    approx_vec <- .margotrs_is_approx(leaves$interval_status)
    cap_h <- 0.09

    for (i in seq_len(n_leaves)) {
      yi <- as.numeric(n_leaves - i + 1L)
      if (leaves$n[[i]] == 0L || !is.finite(leaves$estimate[[i]])) {
        next
      }
      is_ap <- isTRUE(approx_vec[[i]])
      is_unav <- identical(leaves$interval_status[[i]], "unavailable")
      if (is.finite(leaves$band_low[[i]]) && is.finite(leaves$band_high[[i]])) {
        bx1 <- map_x(leaves$band_low[[i]])
        bx2 <- map_x(leaves$band_high[[i]])
        graphics::segments(bx1, yi, bx2, yi, col = pal$secondary, lwd = 0.9,
                           lty = if (is_ap) 2L else 1L)
        graphics::segments(bx1, yi - cap_h, bx1, yi + cap_h, col = pal$secondary, lwd = 0.9)
        graphics::segments(bx2, yi - cap_h, bx2, yi + cap_h, col = pal$secondary, lwd = 0.9)
      }
      if (is.finite(leaves$ci_low[[i]]) && is.finite(leaves$ci_high[[i]])) {
        graphics::segments(map_x(leaves$ci_low[[i]]), yi, map_x(leaves$ci_high[[i]]), yi,
                           col = pal$primary, lwd = 2.2, lty = if (is_ap) 2L else 1L)
      }
      pt_pch <- if (is_unav) 4L else if (is_ap) 21L else 19L
      pt_bg <- if (pt_pch == 21L) "white" else pal$primary
      graphics::points(map_x(leaves$estimate[[i]]), yi, pch = pt_pch,
                       col = pal$primary, bg = pt_bg, cex = 0.95)
    }

    # Open Tufte x-axis spanning strictly the forest zone (character-height scaled spacing)
    n_tk <- if ((for_x1 - for_x0) * pin_w < 1.8) 3L else 4L
    ticks <- pretty(xlim_f, n = n_tk)
    ticks <- ticks[ticks >= xlim_f[[1L]] & ticks <= xlim_f[[2L]]]
    if (!length(ticks)) ticks <- c(xlim_f[[1L]], xlim_f[[2L]])
    ax_y <- if (compact_narrow) 0.28 else 0.45
    graphics::segments(map_x(min(ticks)), ax_y, map_x(max(ticks)), ax_y, col = pal$primary, lwd = 0.8)
    for (tk in ticks) {
      xt <- map_x(tk)
      graphics::segments(xt, ax_y, xt, ax_y - ch_y * 0.45, col = pal$primary, lwd = 0.8)
      graphics::text(xt, ax_y - ch_y * 0.85, labels = formatC(tk, format = "fg", digits = 3L),
                     adj = c(0.5, 1), cex = 0.76, col = pal$primary)
    }
    ax_lbl <- sprintf("Leaf contrast (%s - %s)", m$policy, m$reference)
    graphics::text(0.5 * (for_x0 + for_x1), ax_y - ch_y * 2.55, labels = ax_lbl,
                   adj = c(0.5, 1), cex = 0.82, col = pal$primary)

    # Aligned leaf action & numeric summary columns
    for (i in seq_len(n_leaves)) {
      yi <- as.numeric(n_leaves - i + 1L)
      fnt <- if (isTRUE(leaves$treated[[i]])) 2L else 1L
      if (compact_narrow) {
        graphics::text(for_x0, yi - 0.25, labels = right_lines[[i]],
                       adj = c(0, 0.5), cex = cex_lbl * 0.92, font = fnt, col = pal$primary)
      } else {
        graphics::text(col1_x, yi, labels = act_texts[[i]], adj = c(0, 0.5), cex = cex_lbl, font = fnt, col = pal$primary)
        graphics::text(col2_x, yi, labels = n_texts[[i]], adj = c(0, 0.5), cex = cex_lbl, font = 1L, col = pal$primary)
        graphics::text(col3_x, yi, labels = est_texts[[i]], adj = c(0, 0.5), cex = cex_lbl, font = fnt, col = pal$primary)
      }
    }

    # Subtle column headers above the 3 aligned text columns when wide
    if (!compact_narrow) {
      hdr_y <- n_leaves + 0.48
      graphics::text(col1_x, hdr_y, labels = "Action", adj = c(0, 0.5), cex = cex_lbl * 0.90, col = pal$muted)
      graphics::text(col2_x, hdr_y, labels = "n (share)", adj = c(0, 0.5), cex = cex_lbl * 0.90, col = pal$muted)
      graphics::text(col3_x, hdr_y, labels = ci_hdr, adj = c(0, 0.5), cex = cex_lbl * 0.90, col = pal$muted)
    }

    # Compact bottom key encoding treated shading + interval symbols (auto-fitted to device width)
    key_bits <- c("Shaded row = treated leaf", "Thick = pointwise CI")
    if (has_band) key_bits <- c(key_bits, "Capped = simultaneous sup-t")
    if (any(approx_vec)) key_bits <- c(key_bits, "Hollow = approx CI")
    if (any(leaves$interval_status == "unavailable" & leaves$n > 0L)) key_bits <- c(key_bits, "x = unavail")
    key_txt <- paste(key_bits, collapse = "  |  ")
    key_cex <- .margotrs_fit_cex(key_txt, pin_w, 0.72)
    graphics::mtext(key_txt, side = 1, line = 3.2, adj = 0, cex = key_cex, col = pal$muted)

    title_txt <- if (!is.null(main)) {
      main
    } else if (isTRUE(m$held_out_verified)) {
      sprintf("Held-out policy tree: %s vs %s (%s)", m$policy, m$reference, m$outcome)
    } else {
      sprintf("Policy tree: %s vs %s (%s)", m$policy, m$reference, m$outcome)
    }
    subs <- .margotrs_tree_subtitle_lines(eval_obj, digits = digits)
    graphics::mtext(title_txt, side = 3, line = 2.8, adj = 0, font = 2,
                    cex = .margotrs_fit_cex(title_txt, pin_w, 0.98), col = pal$primary)
    graphics::mtext(subs[[1L]], side = 3, line = 1.65, adj = 0,
                    cex = .margotrs_fit_cex(subs[[1L]], pin_w, 0.76),
                    font = if (isTRUE(m$held_out_verified)) 1L else 2L,
                    col = if (isTRUE(m$held_out_verified)) pal$muted else pal$primary)
    if (nzchar(subs[[2L]])) {
      graphics::mtext(subs[[2L]], side = 3, line = 0.65, adj = 0,
                      cex = .margotrs_fit_cex(subs[[2L]], pin_w, 0.74), col = pal$muted)
    }
  } else {
    # Rules-only schematic (no estimates, never training rewards)
    for (i in seq_len(n_leaves)) {
      yi <- as.numeric(n_leaves - i + 1L)
      graphics::text(col1_x, yi, labels = right_lines[[i]],
                     adj = c(0, 0.5), cex = cex_lbl + 0.05, font = 2L, col = pal$primary)
    }
    title_txt <- if (!is.null(main)) main else sprintf("Policy tree rules (depth = %d)", depth)
    graphics::mtext(title_txt, side = 3, line = 1.2, adj = 0, font = 2, cex = 0.98, col = pal$primary)
    graphics::mtext("Rules only (supply margotrs_tree_evaluate() output for held-out leaf contrasts)",
                    side = 3, line = 0.2, adj = 0, cex = 0.76, col = pal$muted)
  }
  invisible(NULL)
}

# Draw 1D step-function partition (used for 1-variable trees and conditional 3-variable panels)
.margotrs_draw_1d_partition <- function(var_nm, var_lbl, leaf_rows, leaf_bounds,
                                        x_vals, w_vals, eval_obj = NULL,
                                        action_labels = NULL, digits = 2L,
                                        main = NULL, sub = NULL, ylim_override = NULL) {
  pal <- .margotrs_plot_palette()
  has_eval <- !is.null(eval_obj)
  act_lbl <- function(a) {
    if (!is.null(action_labels) && a %in% names(action_labels)) {
      as.character(action_labels[[a]])[[1L]]
    } else {
      a
    }
  }

  # Collect finite split cutpoints for this variable
  cuts <- numeric(0)
  for (lid in leaf_rows$leaf_id) {
    b <- leaf_bounds[[lid]][[var_nm]]
    if (!is.null(b)) cuts <- c(cuts, b[is.finite(b)])
  }
  cuts <- sort(unique(cuts))

  # Clip display x-range to 1%-99% weighted quantiles while keeping all cutpoints inside with margin
  xq <- if (length(x_vals)) .margotrs_wquant(x_vals, w_vals, c(0.01, 0.99)) else c(-1, 1)
  if (any(!is.finite(xq)) || diff(xq) <= 0) {
    xq <- if (length(x_vals)) range(x_vals[is.finite(x_vals)]) else c(-1, 1)
  }
  all_x <- c(xq, cuts)
  xr <- range(all_x[is.finite(all_x)])
  xpad <- if (diff(xr) == 0) 1.0 else 0.08 * diff(xr)
  xlim <- c(xr[[1L]] - xpad, xr[[2L]] + xpad)

  # Build ordered interval geometry for each leaf
  n_l <- nrow(leaf_rows)
  x_lo <- numeric(n_l); x_hi <- numeric(n_l)
  for (i in seq_len(n_l)) {
    b <- leaf_bounds[[leaf_rows$leaf_id[[i]]]][[var_nm]]
    x_lo[[i]] <- if (!is.null(b) && is.finite(b[[1L]])) max(xlim[[1L]], b[[1L]]) else xlim[[1L]]
    x_hi[[i]] <- if (!is.null(b) && is.finite(b[[2L]])) min(xlim[[2L]], b[[2L]]) else xlim[[2L]]
  }

  if (has_eval) {
    m <- eval_obj$metadata
    y_all <- c(0, m$decision_boundary, leaf_rows$estimate, leaf_rows$ci_low, leaf_rows$ci_high,
               leaf_rows$band_low, leaf_rows$band_high)
    y_all <- y_all[is.finite(y_all)]
    if (!is.null(ylim_override)) {
      ylim <- ylim_override
    } else {
      yr <- if (length(y_all)) range(y_all) else c(-0.5, 0.5)
      ypad <- if (diff(yr) == 0) 0.5 else 0.14 * diff(yr)
      ylim <- c(yr[[1L]] - ypad, yr[[2L]] + ypad)
    }
    # Reserve bottom strip below data region for the action bar + rug
    y_span <- diff(ylim)
    strip_h <- 0.16 * y_span
    strip_gap <- 0.05 * y_span
    y_plot_lo <- ylim[[1L]] - strip_gap - strip_h

    graphics::plot(NA, xlim = xlim, ylim = c(y_plot_lo, ylim[[2L]]),
                   xlab = var_lbl,
                   ylab = sprintf("Leaf contrast (%s - %s)", m$policy, m$reference),
                   bty = "n", xaxt = "n", yaxt = "n", las = 1)
    y_ticks <- pretty(ylim, n = 5L)
    y_ticks <- y_ticks[y_ticks >= ylim[[1L]] & y_ticks <= ylim[[2L]]]
    graphics::axis(2, at = y_ticks, las = 1, col = pal$primary, col.ticks = pal$primary, tcl = -0.25)
    x_ticks <- pretty(xlim, n = 5L)
    x_ticks <- x_ticks[x_ticks >= xlim[[1L]] & x_ticks <= xlim[[2L]]]
    graphics::axis(1, at = x_ticks, col = pal$primary, col.ticks = pal$primary, tcl = -0.25)
    if (length(cuts)) {
      graphics::axis(3, at = cuts, labels = vapply(cuts, .margotrs_fmt_cut, character(1L), digits = digits),
                     lwd = 0, lwd.ticks = 0.8, col.ticks = pal$primary, col.axis = pal$primary,
                     tcl = -0.25, padj = 0.6, cex.axis = 0.76)
    }

    # Zero hairline & optional decision boundary
    graphics::segments(xlim[[1L]], 0, xlim[[2L]], 0, col = pal$ref, lwd = 0.8)
    if (is.finite(m$decision_boundary) && m$decision_boundary != 0) {
      graphics::segments(xlim[[1L]], m$decision_boundary, xlim[[2L]], m$decision_boundary,
                         col = pal$secondary, lwd = 0.9, lty = 3L)
    }

    # Vertical split hairlines
    for (ct in cuts) {
      graphics::segments(ct, y_plot_lo, ct, ylim[[2L]], col = pal$primary, lwd = 0.8, lty = 2L)
    }

    # Step intervals: CI rectangles, simultaneous dotted lines, solid estimate step
    approx_vec <- .margotrs_is_approx(leaf_rows$interval_status)
    for (i in seq_len(n_l)) {
      if (x_hi[[i]] <= x_lo[[i]]) next
      is_ap <- isTRUE(approx_vec[[i]])
      if (is.finite(leaf_rows$ci_low[[i]]) && is.finite(leaf_rows$ci_high[[i]])) {
        graphics::rect(x_lo[[i]], leaf_rows$ci_low[[i]], x_hi[[i]], leaf_rows$ci_high[[i]],
                       col = pal$ci_fill, border = if (is_ap) pal$primary else NA,
                       lty = if (is_ap) 2L else 1L, lwd = 0.8)
      }
      if (is.finite(leaf_rows$band_low[[i]]) && is.finite(leaf_rows$band_high[[i]])) {
        graphics::segments(x_lo[[i]], leaf_rows$band_low[[i]], x_hi[[i]], leaf_rows$band_low[[i]],
                           col = pal$band_edge, lty = 3L, lwd = 1.0)
        graphics::segments(x_lo[[i]], leaf_rows$band_high[[i]], x_hi[[i]], leaf_rows$band_high[[i]],
                           col = pal$band_edge, lty = 3L, lwd = 1.0)
      }
      if (is.finite(leaf_rows$estimate[[i]])) {
        graphics::segments(x_lo[[i]], leaf_rows$estimate[[i]], x_hi[[i]], leaf_rows$estimate[[i]],
                           col = pal$primary, lwd = 2.0)
        pt_pch <- if (identical(leaf_rows$interval_status[[i]], "unavailable")) 4L else if (is_ap) 21L else 19L
        graphics::points(0.5 * (x_lo[[i]] + x_hi[[i]]), leaf_rows$estimate[[i]],
                         pch = pt_pch, col = pal$primary,
                         bg = if (pt_pch == 21L) "white" else pal$primary, cex = 0.85)
      }
      # Bottom action strip (clearly separated from #D9D9D9 CI rectangles)
      s_y0 <- y_plot_lo
      s_y1 <- y_plot_lo + strip_h
      is_trt <- isTRUE(leaf_rows$treated[[i]])
      graphics::rect(x_lo[[i]], s_y0, x_hi[[i]], s_y1,
                     col = if (is_trt) "#EBEBEB" else "white",
                     border = pal$primary, lwd = 0.7)
      lbl_i <- sprintf("%s (%.0f%%)", act_lbl(leaf_rows$action[[i]]), 100 * leaf_rows$weighted_share[[i]])
      box_w <- x_hi[[i]] - x_lo[[i]]
      if (graphics::strwidth(lbl_i, cex = 0.72) <= box_w * 0.94) {
        graphics::text(0.5 * (x_lo[[i]] + x_hi[[i]]), 0.5 * (s_y0 + s_y1),
                       labels = lbl_i, cex = 0.72, font = if (is_trt) 2L else 1L, col = pal$primary)
      } else if (graphics::strwidth(act_lbl(leaf_rows$action[[i]]), cex = 0.68) <= box_w * 0.94) {
        graphics::text(0.5 * (x_lo[[i]] + x_hi[[i]]), 0.5 * (s_y0 + s_y1),
                       labels = act_lbl(leaf_rows$action[[i]]), cex = 0.68,
                       font = if (is_trt) 2L else 1L, col = pal$primary)
      }
    }

    # Subtle inward covariate rug
    if (length(x_vals)) {
      xv_in <- x_vals[is.finite(x_vals) & x_vals >= xlim[[1L]] & x_vals <= xlim[[2L]]]
      if (length(xv_in) > 400L) {
        xv_in <- .margotrs_wquant(xv_in, rep(1, length(xv_in)), seq(0.005, 0.995, length.out = 200L))
      }
      if (length(xv_in)) {
        graphics::rug(xv_in, side = 1, ticksize = 0.02, col = "#888888", lwd = 0.5)
      }
    }
  } else {
    # Rules-only 1D action strip
    graphics::plot(NA, xlim = xlim, ylim = c(0, 1), xlab = var_lbl, ylab = "",
                   bty = "n", yaxt = "n", xaxt = "n")
    x_ticks <- pretty(xlim, n = 5L)
    x_ticks <- x_ticks[x_ticks >= xlim[[1L]] & x_ticks <= xlim[[2L]]]
    graphics::axis(1, at = x_ticks, col = pal$primary, col.ticks = pal$primary, tcl = -0.25)
    if (length(cuts)) {
      graphics::axis(3, at = cuts, labels = vapply(cuts, .margotrs_fmt_cut, character(1L), digits = digits),
                     lwd = 0, lwd.ticks = 0.8, col.ticks = pal$primary, col.axis = pal$primary,
                     tcl = -0.25, padj = 0.6, cex.axis = 0.76)
    }
    for (i in seq_len(n_l)) {
      if (x_hi[[i]] <= x_lo[[i]]) next
      is_alt <- (i %% 2L) == 0L
      graphics::rect(x_lo[[i]], 0.25, x_hi[[i]], 0.75,
                     col = if (is_alt) "#EBEBEB" else "white", border = pal$primary, lwd = 0.9)
      graphics::text(0.5 * (x_lo[[i]] + x_hi[[i]]), 0.5,
                     labels = act_lbl(leaf_rows$action[[i]]), cex = 0.85, font = 2L, col = pal$primary)
    }
  }

  if (!is.null(main)) {
    graphics::mtext(main, side = 3, line = if (!is.null(sub) && nzchar(sub)) 2.9 else 2.2,
                    adj = 0, font = 2, cex = 0.94, col = pal$primary)
  }
  if (!is.null(sub) && nzchar(sub)) {
    graphics::mtext(sub, side = 3, line = 1.85, adj = 0, cex = 0.75, col = pal$muted)
  }
  invisible(NULL)
}

# Draw 2D rectangle partition (treated = #EBEBEB, control = white, parent-clipped splits)
.margotrs_draw_2d_partition <- function(parsed, eval_obj = NULL, data = NULL,
                                        var_labels = NULL, action_labels = NULL,
                                        digits = 2L, show_points = "auto", main = NULL) {
  pal <- .margotrs_plot_palette()
  has_eval <- !is.null(eval_obj)
  leaves <- if (has_eval) eval_obj$leaves else parsed$leaves
  v1 <- parsed$split_vars[[1L]]
  v2 <- parsed$split_vars[[2L]]
  disp_v <- function(v) if (!is.null(var_labels) && v %in% names(var_labels)) as.character(var_labels[[v]])[[1L]] else v
  act_lbl <- function(a) if (!is.null(action_labels) && a %in% names(action_labels)) as.character(action_labels[[a]])[[1L]] else a

  # Retrieve covariate vectors + weights
  if (has_eval) {
    x1 <- eval_obj$eval_covariates[[v1]]
    x2 <- eval_obj$eval_covariates[[v2]]
    wt <- eval_obj$eval_covariates$.w_share
  } else {
    if (is.null(data) || !is.data.frame(data) || !all(c(v1, v2) %in% names(data))) {
      stop("2D partition plot of an unevaluated tree requires data containing columns: ",
           paste(c(v1, v2), collapse = ", "), call. = FALSE)
    }
    x1 <- .margotrs_extract_num_col(data, v1)
    x2 <- .margotrs_extract_num_col(data, v2)
    wt <- rep(1 / length(x1), length(x1))
  }

  # Collect split cutpoints per axis so boundaries always sit comfortably inside the frame
  cuts1 <- parsed$edges$split_value[parsed$edges$variable == v1]
  cuts2 <- parsed$edges$split_value[parsed$edges$variable == v2]
  q1 <- .margotrs_wquant(x1, wt, c(0.01, 0.99))
  q2 <- .margotrs_wquant(x2, wt, c(0.01, 0.99))
  r1 <- range(c(q1, cuts1)[is.finite(c(q1, cuts1))])
  r2 <- range(c(q2, cuts2)[is.finite(c(q2, cuts2))])
  span1 <- if (diff(r1) == 0) 1.0 else diff(r1)
  span2 <- if (diff(r2) == 0) 1.0 else diff(r2)
  p1_lo <- if (length(cuts1) && any(abs(cuts1 - r1[[1L]]) <= 0.08 * span1)) 0.65 * span1 else 0.08 * span1
  p1_hi <- if (length(cuts1) && any(abs(cuts1 - r1[[2L]]) <= 0.08 * span1)) 0.65 * span1 else 0.08 * span1
  p2_lo <- if (length(cuts2) && any(abs(cuts2 - r2[[1L]]) <= 0.08 * span2)) 0.65 * span2 else 0.08 * span2
  p2_hi <- if (length(cuts2) && any(abs(cuts2 - r2[[2L]]) <= 0.08 * span2)) 0.65 * span2 else 0.08 * span2
  xlim <- c(r1[[1L]] - p1_lo, r1[[2L]] + p1_hi)
  ylim <- c(r2[[1L]] - p2_lo, r2[[2L]] + p2_hi)

  op <- graphics::par(mar = c(5.4, 4.4, 4.2, 3.2))
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(NA, xlim = xlim, ylim = ylim,
                 xlab = "", ylab = disp_v(v2),
                 bty = "n", xaxt = "n", yaxt = "n", las = 1)
  graphics::mtext(disp_v(v1), side = 1, line = 2.6, cex = 0.95, col = pal$primary)
  u_x1 <- sort(unique(x1[is.finite(x1)]))
  u_x2 <- sort(unique(x2[is.finite(x2)]))
  t1 <- if (length(u_x1) <= 4L) u_x1 else pretty(xlim, n = 5L)
  t1 <- t1[t1 >= xlim[[1L]] & t1 <= xlim[[2L]]]
  t2 <- if (length(u_x2) <= 4L) u_x2 else pretty(ylim, n = 5L)
  t2 <- t2[t2 >= ylim[[1L]] & t2 <= ylim[[2L]]]
  graphics::axis(1, at = t1, col = pal$primary, col.ticks = pal$primary, tcl = -0.25)
  graphics::axis(2, at = t2, las = 1, col = pal$primary, col.ticks = pal$primary, tcl = -0.25)
  u_cuts1 <- sort(unique(cuts1[is.finite(cuts1)]))
  u_cuts2 <- sort(unique(cuts2[is.finite(cuts2)]))
  if (length(u_cuts1)) {
    graphics::axis(3, at = u_cuts1, labels = vapply(u_cuts1, .margotrs_fmt_cut, character(1L), digits = digits),
                   lwd = 0, lwd.ticks = 0.8, col.ticks = pal$primary, col.axis = pal$primary,
                   tcl = -0.25, padj = 0.6, cex.axis = 0.75)
  }
  if (length(u_cuts2)) {
    graphics::axis(4, at = u_cuts2, labels = vapply(u_cuts2, .margotrs_fmt_cut, character(1L), digits = digits),
                   las = 1, lwd = 0, lwd.ticks = 0.8, col.ticks = pal$primary, col.axis = pal$primary,
                   tcl = -0.25, cex.axis = 0.75)
  }

  # Draw leaf rectangles first (flat #EBEBEB for treated, white for control)
  n_l <- nrow(leaves)
  rects <- vector("list", n_l)
  for (i in seq_len(n_l)) {
    lid <- leaves$leaf_id[[i]]
    b <- parsed$leaf_bounds[[lid]]
    bx <- if (!is.null(b[[v1]])) b[[v1]] else c(-Inf, Inf)
    by <- if (!is.null(b[[v2]])) b[[v2]] else c(-Inf, Inf)
    rx0 <- max(xlim[[1L]], bx[[1L]]); rx1 <- min(xlim[[2L]], bx[[2L]])
    ry0 <- max(ylim[[1L]], by[[1L]]); ry1 <- min(ylim[[2L]], by[[2L]])
    rects[[i]] <- c(rx0, ry0, rx1, ry1)
    is_trt <- if (has_eval) isTRUE(leaves$treated[[i]]) else (leaves$action_index[[i]] == 2L)
    if (rx1 > rx0 && ry1 > ry0) {
      graphics::rect(rx0, ry0, rx1, ry1,
                     col = if (is_trt) "#EBEBEB" else "white",
                     border = "#BBBBBB", lwd = 0.5)
    }
  }

  # Optional background density / points (drawn under split lines & text labels)
  pt_mode <- show_points
  if (identical(pt_mode, "auto")) {
    pt_mode <- if (length(x1) > 2000L) "binned" else "points"
  }
  in_box <- is.finite(x1) & is.finite(x2) & x1 >= xlim[[1L]] & x1 <= xlim[[2L]] &
    x2 >= ylim[[1L]] & x2 <= ylim[[2L]]
  if (identical(pt_mode, "points") && any(in_box)) {
    graphics::points(x1[in_box], x2[in_box], pch = 16, cex = 0.32, col = "#9A9A9A")
  } else if (identical(pt_mode, "binned") && any(in_box)) {
    nx <- 22L; ny <- 16L
    bx <- seq(xlim[[1L]], xlim[[2L]], length.out = nx + 1L)
    by <- seq(ylim[[1L]], ylim[[2L]], length.out = ny + 1L)
    ix <- findInterval(x1[in_box], bx, rightmost.closed = TRUE)
    iy <- findInterval(x2[in_box], by, rightmost.closed = TRUE)
    ok_b <- ix >= 1L & ix <= nx & iy >= 1L & iy <= ny
    if (any(ok_b)) {
      cell_key <- (iy[ok_b] - 1L) * nx + ix[ok_b]
      w_cell <- as.numeric(tapply(wt[in_box][ok_b], cell_key, sum))
      keys <- as.integer(names(tapply(wt[in_box][ok_b], cell_key, sum)))
      w_max <- max(w_cell, na.rm = TRUE)
      if (is.finite(w_max) && w_max > 0) {
        cx <- 0.5 * (bx[((keys - 1L) %% nx) + 1L] + bx[((keys - 1L) %% nx) + 2L])
        cy <- 0.5 * (by[((keys - 1L) %/% nx) + 1L] + by[((keys - 1L) %/% nx) + 2L])
        dx <- 0.42 * diff(bx[1:2]) * sqrt(w_cell / w_max)
        dy <- 0.42 * diff(by[1:2]) * sqrt(w_cell / w_max)
        graphics::rect(cx - dx, cy - dy, cx + dx, cy + dy, col = "#CCCCCC", border = NA)
      }
    }
  }

  # Draw crisp black parent-clipped split segments
  # Walk internal nodes with their parent bounding boxes
  draw_split_seg <- function(nid, box_x, box_y) {
    nd <- parsed$nodes[[nid]]
    if (isTRUE(nd$is_leaf)) return(invisible(NULL))
    v_nm <- parsed$columns[[as.integer(nd$split_variable)]]
    sv <- as.numeric(nd$split_value)
    if (identical(v_nm, v1)) {
      if (sv >= box_x[[1L]] && sv <= box_x[[2L]]) {
        graphics::segments(sv, box_y[[1L]], sv, box_y[[2L]], col = pal$primary, lwd = 1.5)
      }
      draw_split_seg(as.integer(nd$left_child), c(box_x[[1L]], min(box_x[[2L]], sv)), box_y)
      draw_split_seg(as.integer(nd$right_child), c(max(box_x[[1L]], sv), box_x[[2L]]), box_y)
    } else if (identical(v_nm, v2)) {
      if (sv >= box_y[[1L]] && sv <= box_y[[2L]]) {
        graphics::segments(box_x[[1L]], sv, box_x[[2L]], sv, col = pal$primary, lwd = 1.5)
      }
      draw_split_seg(as.integer(nd$left_child), box_x, c(box_y[[1L]], min(box_y[[2L]], sv)))
      draw_split_seg(as.integer(nd$right_child), box_x, c(max(box_y[[1L]], sv), box_y[[2L]]))
    }
  }
  draw_split_seg(1L, xlim, ylim)

  # Direct centred region labels with automatic numbered-key fallback for narrow slivers
  overflow_notes <- character(0)
  for (i in seq_len(n_l)) {
    rc <- rects[[i]]
    bw <- rc[[3L]] - rc[[1L]]
    bh <- rc[[4L]] - rc[[2L]]
    if (bw <= 0 || bh <= 0) next
    cx <- 0.5 * (rc[[1L]] + rc[[3L]])
    cy <- 0.5 * (rc[[2L]] + rc[[4L]])
    a_txt <- act_lbl(leaves$action[[i]])
    if (has_eval) {
      est_txt <- if (leaves$n[[i]] == 0L || !is.finite(leaves$estimate[[i]])) {
        "n=0"
      } else if (is.finite(leaves$ci_low[[i]]) && is.finite(leaves$ci_high[[i]])) {
        sprintf("%.*f [%.*f, %.*f]", digits, leaves$estimate[[i]],
                digits, leaves$ci_low[[i]], digits, leaves$ci_high[[i]])
      } else {
        sprintf("%.*f [NA]", digits, leaves$estimate[[i]])
      }
      sh_txt <- sprintf("n=%d (%.0f%%)", leaves$n[[i]], 100 * leaves$weighted_share[[i]])
      full_lbl <- paste(a_txt, est_txt, sh_txt, sep = "\n")
    } else {
      full_lbl <- a_txt
    }
    is_trt <- if (has_eval) isTRUE(leaves$treated[[i]]) else (leaves$action_index[[i]] == 2L)
    need_w <- graphics::strwidth(full_lbl, cex = 0.76) * 1.12
    need_h <- graphics::strheight(full_lbl, cex = 0.76) * 1.35
    if (need_w <= bw && need_h <= bh) {
      # Subtle white halo box so labels remain crisp over binned density squares
      graphics::rect(cx - need_w * 0.52, cy - need_h * 0.52,
                     cx + need_w * 0.52, cy + need_h * 0.52,
                     col = if (is_trt) "#EBEBEB" else "white", border = NA)
      graphics::text(cx, cy, labels = full_lbl, cex = 0.76,
                     font = if (is_trt) 2L else 1L, col = pal$primary)
    } else {
      tag <- sprintf("(%d)", i)
      graphics::text(cx, cy, labels = tag, cex = 0.80, font = 2L, col = pal$primary)
      overflow_notes <- c(overflow_notes, paste0(tag, " ", gsub("\n", " | ", full_lbl)))
    }
  }

  # Marginal inward rugs
  if (any(in_box)) {
    rx1 <- x1[in_box]; rx2 <- x2[in_box]
    if (length(rx1) > 300L) rx1 <- .margotrs_wquant(rx1, rep(1, length(rx1)), seq(0.005, 0.995, length.out = 180L))
    if (length(rx2) > 300L) rx2 <- .margotrs_wquant(rx2, rep(1, length(rx2)), seq(0.005, 0.995, length.out = 180L))
    graphics::rug(rx1, side = 1, ticksize = 0.018, col = "#888888", lwd = 0.5)
    graphics::rug(rx2, side = 2, ticksize = 0.018, col = "#888888", lwd = 0.5)
  }

  title_txt <- if (!is.null(main)) {
    main
  } else if (has_eval) {
    m <- eval_obj$metadata
    if (isTRUE(m$held_out_verified)) {
      sprintf("Held-out policy partition: %s vs %s (%s)", m$policy, m$reference, m$outcome)
    } else {
      sprintf("Policy partition: %s vs %s (%s)", m$policy, m$reference, m$outcome)
    }
  } else {
    "Policy partition (rules only)"
  }
  graphics::mtext(title_txt, side = 3, line = 2.6, adj = 0, font = 2, cex = 0.96, col = pal$primary)
  sub_txt <- if (has_eval) {
    m <- eval_obj$metadata
    sprintf("Shaded = %s  |  White = %s  |  %s",
            act_lbl(m$treated_action), act_lbl(m$control_action),
            if (isTRUE(m$held_out_verified)) "disjointness verified" else "UNVERIFIED SPLIT")
  } else {
    "Shaded vs white regions show assigned actions (rules only)"
  }
  graphics::mtext(sub_txt, side = 3, line = 1.5, adj = 0, cex = 0.76,
                  font = if (has_eval && !isTRUE(eval_obj$metadata$held_out_verified)) 2L else 1L,
                  col = if (has_eval && !isTRUE(eval_obj$metadata$held_out_verified)) pal$primary else pal$muted)
  if (length(overflow_notes)) {
    graphics::mtext(paste(overflow_notes, collapse = "   "), side = 1, line = 4.1, adj = 0,
                    cex = 0.68, col = pal$muted)
  }
  invisible(NULL)
}

# Dispatcher for partition geometry (0, 1, 2, or 3 distinct splitting variables)
.margotrs_draw_partition_panel <- function(parsed, eval_obj = NULL, data = NULL,
                                           var_labels = NULL, action_labels = NULL,
                                           digits = 2L, show_points = "auto", main = NULL) {
  sv <- parsed$split_vars
  has_eval <- !is.null(eval_obj)
  leaves <- if (has_eval) eval_obj$leaves else parsed$leaves
  disp_v <- function(v) if (!is.null(var_labels) && v %in% names(var_labels)) as.character(var_labels[[v]])[[1L]] else v

  if (length(sv) == 0L) {
    # Depth-0 tree: no splits; fall back cleanly to the tree summary panel
    return(.margotrs_draw_tree_panel(parsed, eval_obj = eval_obj, action_labels = action_labels,
                                     digits = digits, main = main))
  }

  if (length(sv) == 1L) {
    v1 <- sv[[1L]]
    if (has_eval) {
      x1 <- eval_obj$eval_covariates[[v1]]
      wt <- eval_obj$eval_covariates$.w_share
    } else {
      if (is.null(data) || !is.data.frame(data) || !(v1 %in% names(data))) {
        stop("1D partition plot of an unevaluated tree requires data containing column '", v1, "'", call. = FALSE)
      }
      x1 <- .margotrs_extract_num_col(data, v1)
      wt <- rep(1 / length(x1), length(x1))
    }
    op <- graphics::par(mar = c(4.4, 4.4, 4.8, 1.2))
    on.exit(graphics::par(op), add = TRUE)
    t_txt <- if (!is.null(main)) {
      main
    } else if (has_eval) {
      m <- eval_obj$metadata
      if (isTRUE(m$held_out_verified)) {
        sprintf("Held-out policy partition: %s vs %s (%s)", m$policy, m$reference, m$outcome)
      } else {
        sprintf("Policy partition: %s vs %s (%s)", m$policy, m$reference, m$outcome)
      }
    } else {
      sprintf("Policy partition by %s (rules only)", disp_v(v1))
    }
    s_txt <- if (has_eval) {
      m <- eval_obj$metadata
      has_b1d <- any(is.finite(leaves$band_low) & is.finite(leaves$band_high))
      bits <- c(sprintf("Shaded band = %s pointwise CI", .margotrs_fmt_pct(m$conf_level)))
      if (has_b1d) bits <- c(bits, "Dotted = simultaneous sup-t")
      bits <- c(bits, if (isTRUE(m$held_out_verified)) "disjointness verified" else "UNVERIFIED SPLIT")
      paste(bits, collapse = "  |  ")
    } else ""
    return(.margotrs_draw_1d_partition(v1, disp_v(v1), leaves, parsed$leaf_bounds, x1, wt,
                                       eval_obj = eval_obj, action_labels = action_labels,
                                       digits = digits, main = t_txt, sub = s_txt))
  }

  if (length(sv) == 2L) {
    return(.margotrs_draw_2d_partition(parsed, eval_obj = eval_obj, data = data,
                                       var_labels = var_labels, action_labels = action_labels,
                                       digits = digits, show_points = show_points, main = main))
  }

  # 3 distinct splitting variables (depth-2 tree where left and right children split different variables):
  # draw two conditional 1D step-function panels sharing a common y-axis.
  root_nd <- parsed$nodes[[1L]]
  root_var <- parsed$columns[[as.integer(root_nd$split_variable)]]
  root_cut <- as.numeric(root_nd$split_value)
  lc_nd <- parsed$nodes[[as.integer(root_nd$left_child)]]
  rc_nd <- parsed$nodes[[as.integer(root_nd$right_child)]]
  v_left <- parsed$columns[[as.integer(lc_nd$split_variable)]]
  v_right <- parsed$columns[[as.integer(rc_nd$split_variable)]]

  if (has_eval) {
    xr <- eval_obj$eval_covariates[[root_var]]
    xl <- eval_obj$eval_covariates[[v_left]]
    xrr <- eval_obj$eval_covariates[[v_right]]
    wt <- eval_obj$eval_covariates$.w_share
  } else {
    if (is.null(data) || !is.data.frame(data) || !all(sv %in% names(data))) {
      stop("3-variable partition plot of an unevaluated tree requires data containing columns: ",
           paste(sv, collapse = ", "), call. = FALSE)
    }
    xr <- .margotrs_extract_num_col(data, root_var)
    xl <- .margotrs_extract_num_col(data, v_left)
    xrr <- .margotrs_extract_num_col(data, v_right)
    wt <- rep(1 / length(xr), length(xr))
  }

  is_left_leaf <- vapply(leaves$leaf_id, function(lid) {
    b <- parsed$leaf_bounds[[lid]][[root_var]]
    !is.null(b) && is.finite(b[[2L]]) && b[[2L]] <= root_cut + 1e-12
  }, logical(1L))
  left_rows <- leaves[is_left_leaf, , drop = FALSE]
  right_rows <- leaves[!is_left_leaf, , drop = FALSE]

  ylim_shared <- NULL
  if (has_eval) {
    m <- eval_obj$metadata
    y_all <- c(0, m$decision_boundary, leaves$estimate, leaves$ci_low, leaves$ci_high,
               leaves$band_low, leaves$band_high)
    y_all <- y_all[is.finite(y_all)]
    yr <- if (length(y_all)) range(y_all) else c(-0.5, 0.5)
    ypad <- if (diff(yr) == 0) 0.5 else 0.14 * diff(yr)
    ylim_shared <- c(yr[[1L]] - ypad, yr[[2L]] + ypad)
  }

  din_w <- graphics::par("din")[[1L]]
  mfrow_v <- if (is.finite(din_w) && din_w < 5.2) c(2L, 1L) else c(1L, 2L)
  op <- graphics::par(mfrow = mfrow_v, mar = c(4.2, 4.2, 3.5, 1.0), oma = c(0, 0, 2.2, 0))
  on.exit(graphics::par(op), add = TRUE)

  in_l <- is.finite(xr) & xr <= root_cut
  in_r <- is.finite(xr) & xr > root_cut
  cut_lbl <- .margotrs_fmt_cut(root_cut, digits = digits)
  .margotrs_draw_1d_partition(v_left, disp_v(v_left), left_rows, parsed$leaf_bounds,
                              xl[in_l], wt[in_l], eval_obj = eval_obj,
                              action_labels = action_labels, digits = digits,
                              main = sprintf("Branch A: %s <= %s", disp_v(root_var), cut_lbl),
                              ylim_override = ylim_shared)
  .margotrs_draw_1d_partition(v_right, disp_v(v_right), right_rows, parsed$leaf_bounds,
                              xrr[in_r], wt[in_r], eval_obj = eval_obj,
                              action_labels = action_labels, digits = digits,
                              main = sprintf("Branch B: %s > %s", disp_v(root_var), cut_lbl),
                              ylim_override = ylim_shared)

  pal <- .margotrs_plot_palette()
  outer_t <- if (!is.null(main)) {
    main
  } else if (has_eval) {
    m <- eval_obj$metadata
    if (isTRUE(m$held_out_verified)) {
      sprintf("Held-out conditional policy partition: %s vs %s (%s)", m$policy, m$reference, m$outcome)
    } else {
      sprintf("Conditional policy partition: %s vs %s (%s) | UNVERIFIED SPLIT", m$policy, m$reference, m$outcome)
    }
  } else {
    "Conditional policy partition (rules only)"
  }
  graphics::mtext(outer_t, side = 3, outer = TRUE, line = 0.6, adj = 0.02, font = 2, cex = 0.96, col = pal$primary)
  invisible(NULL)
}

# ---------------------------------------------------------------------------
# Exported S3 plot method & standalone helper
# ---------------------------------------------------------------------------

#' Plot a margotrs policy-tree evaluation
#'
#' Draws a minimal black-and-white Tufte diagnostic figure for a
#' `"margotrs_tree_eval"` object produced by [margotrs_tree_evaluate()], using
#' only base `graphics` and `grDevices`.
#'
#' - `type = "tree"` renders a left-to-right unboxed orthogonal dendrogram
#'   (branch thickness proportional to held-out weighted share) joined directly
#'   in a single coordinate frame to an aligned leaf forest plot with pointwise
#'   and simultaneous sup-t confidence intervals, treated-leaf shading, and
#'   whole-rule net-value gains in the subtitle.
#' - `type = "partition"` adapts automatically to the number of distinct
#'   splitting covariates: a 1D step function with action strip (1 variable), a
#'   2D flat-grey/white rectangle partition with parent-clipped split lines (2
#'   variables), or two conditional 1D step panels sharing a common y-axis (3
#'   variables).
#' - `type = "both"` draws the dendrogram-forest and partition views together.
#'
#' @param x A `"margotrs_tree_eval"` object from [margotrs_tree_evaluate()].
#' @param type One of `"tree"` (default), `"partition"`, or `"both"`.
#' @param var_labels Optional named character vector mapping raw covariate
#'   column names to display labels.
#' @param action_labels Optional named character vector mapping raw action names
#'   to display labels.
#' @param digits Integer decimal places for cutpoints and leaf estimates
#'   (default `2L`).
#' @param show_points For 2D partitions: `"auto"` (default: subtle dots up to
#'   2,000 rows, weighted binned squares above 2,000 rows), `"none"`, `"points"`,
#'   or `"binned"`.
#' @param main Optional plot title override.
#' @param ... Unused.
#'
#' @return Invisibly returns `x`.
#' @seealso [margotrs_tree_evaluate()], [margotrs_plot_policy_tree()]
#' @export
plot.margotrs_tree_eval <- function(
  x, type = c("tree", "partition", "both"),
  var_labels = NULL, action_labels = NULL, digits = 2L,
  show_points = c("auto", "none", "points", "binned"), main = NULL, ...
) {
  .margotrs_reject_dots(...)
  type <- match.arg(type)
  show_points <- match.arg(show_points)
  if (!is.numeric(digits) || length(digits) != 1L || !is.finite(digits) ||
      digits < 0 || digits > 10 || digits != as.integer(digits)) {
    stop("digits must be a finite non-negative integer scalar (0..10)", call. = FALSE)
  }
  digits <- as.integer(digits)

  # Re-parse display labels if custom var_labels or digits were requested
  parsed <- .margotrs_parse_policy_tree(x$tree$raw_tree, var_labels = var_labels,
                                        action_labels = action_labels, digits = digits)

  if (identical(type, "tree")) {
    .margotrs_draw_tree_panel(parsed, eval_obj = x, action_labels = action_labels,
                              digits = digits, main = main)
  } else if (identical(type, "partition")) {
    .margotrs_draw_partition_panel(parsed, eval_obj = x, var_labels = var_labels,
                                   action_labels = action_labels, digits = digits,
                                   show_points = show_points, main = main)
  } else {
    if (length(parsed$split_vars) == 3L) {
      stop("type = 'both' is not supported for 3-variable conditional partitions; plot type = 'tree' and type = 'partition' separately",
           call. = FALSE)
    }
    op <- graphics::par(mfrow = c(2L, 1L))
    on.exit(graphics::par(op), add = TRUE)
    .margotrs_draw_tree_panel(parsed, eval_obj = x, action_labels = action_labels,
                              digits = digits, main = main)
    .margotrs_draw_partition_panel(parsed, eval_obj = x, var_labels = var_labels,
                                   action_labels = action_labels, digits = digits,
                                   show_points = show_points, main = NULL)
  }
  invisible(x)
}

#' Plot a policy tree in minimal black-and-white Tufte style
#'
#' Plots either an evaluated `"margotrs_tree_eval"` object (from
#' [margotrs_tree_evaluate()]) with held-out leaf contrasts and whole-rule
#' net-value gains, or an externally fitted `policytree::policy_tree` object
#' (or equivalent plain list) as a rules-only schematic without substituting
#' development-sample training rewards.
#'
#' @param x A `"margotrs_tree_eval"` object, a native `policytree::policy_tree`
#'   object (depth 0, 1, or 2), or a plain list with `nodes`, `columns`, and
#'   `action.names`.
#' @param type One of `"tree"` (default), `"partition"`, or `"both"`.
#' @param data Optional data frame supplying covariate ranges when plotting
#'   `type = "partition"` for an unevaluated tree. Ignored when `x` is a
#'   `"margotrs_tree_eval"` object.
#' @param var_labels Optional named character vector mapping raw covariate
#'   column names to display labels.
#' @param action_labels Optional named character vector mapping raw action names
#'   to display labels.
#' @param digits Integer decimal places for cutpoints and leaf estimates
#'   (default `2L`).
#' @param show_points For 2D partitions: `"auto"`, `"none"`, `"points"`, or
#'   `"binned"`.
#' @param main Optional plot title override.
#' @param ... Unused.
#'
#' @return Invisibly returns `x`.
#' @seealso [margotrs_tree_evaluate()], [plot.margotrs_tree_eval()]
#' @examples
#' tree <- list(
#'   nodes = list(
#'     list(is_leaf = FALSE, split_variable = 1L, split_value = 0, left_child = 2L, right_child = 3L),
#'     list(is_leaf = TRUE, action = 1L),
#'     list(is_leaf = TRUE, action = 2L)
#'   ),
#'   columns = "x1",
#'   action.names = c("natural", "shift_up")
#' )
#' margotrs_plot_policy_tree(tree, type = "tree")
#' @export
margotrs_plot_policy_tree <- function(
  x, type = c("tree", "partition", "both"), data = NULL,
  var_labels = NULL, action_labels = NULL, digits = 2L,
  show_points = c("auto", "none", "points", "binned"), main = NULL, ...
) {
  .margotrs_reject_dots(...)
  type <- match.arg(type)
  show_points <- match.arg(show_points)
  if (inherits(x, "margotrs_tree_eval")) {
    return(plot.margotrs_tree_eval(
      x, type = type, var_labels = var_labels, action_labels = action_labels,
      digits = digits, show_points = show_points, main = main
    ))
  }
  if (!is.numeric(digits) || length(digits) != 1L || !is.finite(digits) ||
      digits < 0 || digits > 10 || digits != as.integer(digits)) {
    stop("digits must be a finite non-negative integer scalar (0..10)", call. = FALSE)
  }
  digits <- as.integer(digits)
  parsed <- .margotrs_parse_policy_tree(x, var_labels = var_labels,
                                        action_labels = action_labels, digits = digits)
  if (identical(type, "tree")) {
    .margotrs_draw_tree_panel(parsed, eval_obj = NULL, action_labels = action_labels,
                              digits = digits, main = main)
  } else if (identical(type, "partition")) {
    .margotrs_draw_partition_panel(parsed, eval_obj = NULL, data = data,
                                   var_labels = var_labels, action_labels = action_labels,
                                   digits = digits, show_points = show_points, main = main)
  } else {
    if (length(parsed$split_vars) == 3L) {
      stop("type = 'both' is not supported for 3-variable conditional partitions; plot type = 'tree' and type = 'partition' separately",
           call. = FALSE)
    }
    op <- graphics::par(mfrow = c(2L, 1L))
    on.exit(graphics::par(op), add = TRUE)
    .margotrs_draw_tree_panel(parsed, eval_obj = NULL, action_labels = action_labels,
                              digits = digits, main = main)
    .margotrs_draw_partition_panel(parsed, eval_obj = NULL, data = data,
                                   var_labels = var_labels, action_labels = action_labels,
                                   digits = digits, show_points = show_points, main = NULL)
  }
  invisible(x)
}
