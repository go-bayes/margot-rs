#!/usr/bin/env Rscript
# Pre-specified Monte Carlo calibration study for margot-rs v0.11.0 baseline
# policy heterogeneity (subgroups, spline curves, held-out targeting/Qini/TOC,
# held-out policy value / between-leaf contrast, and discrete-time survival).
#
# All synthetic DGPs, seeds, sample sizes, and truth definitions are fixed
# before execution and recorded in results/metadata.json.

suppressPackageStartupMessages({
  library(parallel)
  library(splines)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  hit <- which(args == flag)
  if (length(hit) && hit[[1L]] < length(args)) args[[hit[[1L]] + 1L]] else default
}

bin_path <- get_arg("--bin", Sys.getenv("MARGOT_RS_BIN", unset = ""))
pkg_dir <- get_arg("--pkg-dir", file.path(getwd(), "r", "margotrs"))
out_dir <- get_arg("--out-dir", file.path(getwd(), "benchmarks", "v0.11.0-het-calibration", "results"))
n_cores <- as.integer(get_arg("--cores", "14"))
r_null <- as.integer(get_arg("--r-null", "400"))
r_het <- as.integer(get_arg("--r-het", "300"))
r_surv <- as.integer(get_arg("--r-surv", "150"))
n_truth <- as.integer(get_arg("--n-truth", "1000000"))
n_pop <- as.integer(get_arg("--n-pop", "200000"))

if (!nzchar(bin_path) || !file.exists(bin_path)) {
  stop("supply --bin /path/to/margot-rs or set MARGOT_RS_BIN", call. = FALSE)
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
Sys.setenv(MARGOT_RS_BIN = normalizePath(bin_path, mustWork = TRUE))

if (requireNamespace("pkgload", quietly = TRUE)) {
  pkgload::load_all(pkg_dir, quiet = TRUE)
} else {
  library(margotrs)
}

wilson_ci <- function(k, n, conf = 0.95) {
  if (n <= 0L) return(c(rate = NA_real_, lo = NA_real_, hi = NA_real_))
  p <- k / n
  z <- stats::qnorm(1 - (1 - conf) / 2)
  denom <- 1 + z^2 / n
  mid <- (p + z^2 / (2 * n)) / denom
  half <- (z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n)) / denom
  c(rate = p, lo = max(0, mid - half), hi = min(1, mid + half))
}

# Fixed pre-specified modifier grid, subgroup cuts, and spline basis
V_GRID <- seq(-1.5, 1.5, length.out = 9L)
V_CUTS <- c(-0.67448975, 0.0, 0.67448975) # exact N(0, 1) quartiles
GRP_LEVELS <- c("Q1", "Q2", "Q3", "Q4")
NS_KNOTS <- 0.0
NS_BDRY <- c(-1.5, 1.5)
Q_GRID <- c(0.25, 0.50, 0.75, 1.00)

cut_v_group <- function(v) {
  factor(
    ifelse(v < V_CUTS[[1L]], "Q1",
    ifelse(v < V_CUTS[[2L]], "Q2",
    ifelse(v < V_CUTS[[3L]], "Q3", "Q4"))),
    levels = GRP_LEVELS
  )
}

ns_design <- function(v) {
  sp <- splines::ns(as.numeric(v), knots = NS_KNOTS, Boundary.knots = NS_BDRY, intercept = FALSE)
  mat <- unclass(sp); attributes(mat) <- list(dim = dim(sp))
  cbind(intercept = rep(1.0, length(v)), mat)
}

# --- DGP 1 & 2: Two-wave clustered longitudinal LMTP with nonlinear confounding + attrition ---
# Satisfies sequential exchangeability exactly while creating genuine within-cluster correlation:
# baseline covariates carry cluster components, u_a affects exposures only, and u_y affects Y only.
sim_two_wave <- function(n_clusters, cl_size, het = FALSE, seed = 1L, counterfactual = FALSE) {
  set.seed(seed)
  n <- n_clusters * cl_size
  cl_idx <- rep(seq_len(n_clusters), each = cl_size)
  u_y <- stats::rnorm(n_clusters, 0, 0.45)[cl_idx]
  u_a <- stats::rnorm(n_clusters, 0, 0.25)[cl_idx]

  v <- sqrt(0.30) * stats::rnorm(n_clusters)[cl_idx] + sqrt(0.70) * stats::rnorm(n)
  w2 <- sqrt(0.25) * stats::rnorm(n_clusters)[cl_idx] + sqrt(0.75) * stats::rnorm(n)
  w3 <- stats::rbinom(n, 1L, stats::plogis(0.4 * v - 0.3 * w2))

  # Wave 1 binary exposure with nonlinear confounding
  p_a1 <- stats::plogis(-0.2 + 0.55 * sin(v) - 0.35 * w2 + 0.35 * w3 + 0.25 * v * w2 + u_a)
  a1_nat <- stats::rbinom(n, 1L, p_a1)

  # Helper generating (L2, A2, Y) under a given a1 and policy on a2
  eps_l2_shared <- stats::rnorm(n, 0, 0.65)
  gen_path <- function(a1_val, force_a2 = NULL) {
    l2 <- 0.45 * v + 0.35 * cos(w2) + 0.55 * a1_val + eps_l2_shared
    p_a2 <- stats::plogis(-0.15 + 0.50 * a1_val + 0.40 * tanh(l2) - 0.30 * v + 0.25 * w2 + u_a)
    a2_val <- if (is.null(force_a2)) stats::rbinom(n, 1L, p_a2) else rep(as.integer(force_a2), n)

    if (het) {
      tau1 <- 0.15 + 0.35 * tanh(1.2 * v) - 0.10 * (v^2 - 1.0) + 0.15 * w2
      tau2 <- 0.20 + 0.30 * tanh(1.2 * v) + 0.10 * w2
      l2_eff <- 0.45 * tanh(l2)
    } else {
      # Exact pure null of heterogeneity for always_1 vs always_0:
      # Y^(1,1) - Y^(0,0) = 0.45 * 0.55 + 0.15 + 0.15 = 0.5475 identically across (v, w2, w3, u_y),
      # while baseline outcomes, exposures, and censoring remain strongly nonlinearly confounded.
      tau1 <- rep(0.15, n)
      tau2 <- rep(0.15, n)
      l2_eff <- 0.45 * l2
    }
    mu_y <- 1.0 + 0.50 * sin(v) + 0.35 * w2^2 - 0.25 * w3 + l2_eff +
      tau1 * a1_val + tau2 * a2_val + 0.25 * a1_val * (if (het) 0.20 * tanh(v) else 0.0) + u_y
    eps_y <- stats::rnorm(n, 0, 0.85)
    list(l2 = l2, a2 = a2_val, y = mu_y + eps_y, mu_y = mu_y)
  }

  if (counterfactual) {
    # Exact counterfactual contrast always_1 vs always_0 integrating over cluster effects and L2
    p_ref <- gen_path(rep(0L, n), force_a2 = 0L)
    p_trt <- gen_path(rep(1L, n), force_a2 = 1L)
    return(list(
      v = v, w2 = w2, w3 = w3, grp = cut_v_group(v),
      y_nat = p_ref$mu_y, y_trt = p_trt$mu_y,
      tau_i = p_trt$mu_y - p_ref$mu_y
    ))
  }

  obs <- gen_path(a1_nat, force_a2 = NULL)
  # Informative attrition (~10% wave 2, ~9% wave 3 -> ~18% total)
  r2 <- as.logical(stats::rbinom(n, 1L, stats::plogis(2.35 - 0.30 * v + 0.25 * a1_nat - 0.20 * w2)))
  r3 <- r2 & as.logical(stats::rbinom(n, 1L, stats::plogis(2.45 - 0.25 * obs$l2 + 0.20 * obs$a2 - 0.15 * v)))

  data.frame(
    id = sprintf("p%05d", seq_len(n)),
    cluster = sprintf("c%04d", cl_idx),
    v = v,
    w2 = w2,
    w3 = as.numeric(w3),
    grp = cut_v_group(v),
    a1 = as.integer(a1_nat),
    r2 = r2,
    l2 = ifelse(r2, obs$l2, NA_real_),
    a2 = ifelse(r2, as.integer(obs$a2), NA_integer_),
    r3 = r3,
    y = ifelse(r3, obs$y, NA_real_),
    stringsAsFactors = FALSE
  )
}

# --- DGP 3: Discrete-time survival (tau = 4) with cluster copula, censoring, and heterogeneous hazard ---
# Time-independent per-wave cluster Gaussian copula (rho = 0.40) creates genuine within-cluster
# outcome correlation without frailty-induced collider bias across horizons (exact M2).
sim_survival_tau4 <- function(n_clusters, cl_size, seed = 1L, counterfactual = FALSE) {
  set.seed(seed)
  n <- n_clusters * cl_size
  cl_idx <- rep(seq_len(n_clusters), each = cl_size)
  u_a <- stats::rnorm(n_clusters, 0, 0.25)[cl_idx]

  v <- sqrt(0.30) * stats::rnorm(n_clusters)[cl_idx] + sqrt(0.70) * stats::rnorm(n)
  w2 <- sqrt(0.25) * stats::rnorm(n_clusters)[cl_idx] + sqrt(0.75) * stats::rnorm(n)
  w3 <- stats::rbinom(n, 1L, stats::plogis(0.35 * v - 0.25 * w2))

  # Sequential binary exposure at waves 1..4; shifted policy sets a_t = 1 at all waves
  run_surv_path <- function(force_all_one = FALSE, with_censoring = FALSE) {
    a_mat <- matrix(0L, nrow = n, ncol = 4L)
    l_mat <- matrix(0.0, nrow = n, ncol = 4L)
    y_mat <- matrix(0L, nrow = n, ncol = 4L)
    c_mat <- matrix(1L, nrow = n, ncol = 4L) # 1 = uncensored
    alive <- rep(TRUE, n)
    uncens <- rep(TRUE, n)
    prev_a <- rep(0L, n)
    prev_l <- 0.4 * v + 0.3 * w2
    surv_prob <- rep(1.0, n)
    surv_mat <- matrix(0.0, nrow = n, ncol = 4L)
    rho_cl <- 0.40

    for (t in 1:4) {
      if (t == 1L) {
        l_t <- prev_l
      } else {
        l_t <- 0.35 * prev_l + 0.30 * prev_a + 0.25 * sin(v) + stats::rnorm(n, 0, 0.5)
      }
      l_mat[, t] <- l_t
      p_a <- stats::plogis(-0.15 + 0.45 * prev_a + 0.35 * tanh(l_t) - 0.30 * v + 0.25 * w2 + u_a)
      a_t <- if (force_all_one) rep(1L, n) else stats::rbinom(n, 1L, p_a)
      a_mat[, t] <- a_t

      # Heterogeneous hazard reduction: strong reduction when v > 0, mild/near-zero when v < -1
      trt_logodds <- -0.45 - 0.90 * tanh(1.2 * v) - 0.20 * w2
      h_t <- stats::plogis(-1.95 + 0.18 * t + 0.45 * sin(v) + 0.30 * tanh(l_t) +
                           0.25 * w3 + trt_logodds * a_t)
      if (counterfactual) {
        surv_prob <- surv_prob * (1.0 - h_t)
        surv_mat[, t] <- surv_prob
      } else {
        if (with_censoring) {
          p_unc <- stats::plogis(2.85 - 0.15 * t - 0.20 * v + 0.15 * a_t)
          unc_t <- uncens & as.logical(stats::rbinom(n, 1L, p_unc))
          c_mat[, t] <- as.integer(unc_t)
          uncens <- unc_t
        }
        z_ev <- sqrt(rho_cl) * stats::rnorm(n_clusters)[cl_idx] + sqrt(1.0 - rho_cl) * stats::rnorm(n)
        ev_t <- alive & uncens & (stats::pnorm(z_ev) < h_t)
        y_mat[, t] <- ifelse(!uncens, NA_integer_, ifelse(!alive | ev_t, 1L, 0L))
        alive <- alive & !ev_t
      }
      prev_a <- a_t
      prev_l <- l_t
    }
    if (counterfactual) {
      return(list(surv_mat = surv_mat, rmst = rowSums(surv_mat), cif4 = 1.0 - surv_mat[, 4L]))
    }
    # Mask post-event / post-censoring predictors cleanly as NA
    for (t in 2:4) {
      gone <- (c_mat[, t - 1L] == 0L) | (!is.na(y_mat[, t - 1L]) & y_mat[, t - 1L] == 1L)
      l_mat[gone, t] <- NA_real_
      a_mat[gone, t] <- NA_integer_
      # Keep monotone cumulative event indicator 1 after event, NA after censoring
      cens_prev <- c_mat[, t - 1L] == 0L
      c_mat[cens_prev, t] <- 0L
      ev_prev <- !is.na(y_mat[, t - 1L]) & y_mat[, t - 1L] == 1L
      c_mat[ev_prev, t] <- 1L
      y_mat[ev_prev, t] <- 1L
      y_mat[c_mat[, t] == 0L, t] <- NA_integer_
    }
    list(a = a_mat, l = l_mat, y = y_mat, c = c_mat)
  }

  if (counterfactual) {
    nat <- run_surv_path(force_all_one = FALSE)
    trt <- run_surv_path(force_all_one = TRUE)
    return(list(
      v = v, w2 = w2, w3 = w3, grp = cut_v_group(v),
      rmst_nat = nat$rmst, rmst_trt = trt$rmst, rmst_diff = trt$rmst - nat$rmst,
      cif4_nat = nat$cif4, cif4_trt = trt$cif4, cif4_diff = trt$cif4 - nat$cif4
    ))
  }

  obs <- run_surv_path(force_all_one = FALSE, with_censoring = TRUE)
  data.frame(
    id = sprintf("s%05d", seq_len(n)),
    cluster = sprintf("c%04d", cl_idx),
    v = v, w2 = w2, w3 = as.numeric(w3), grp = cut_v_group(v),
    a1 = obs$a[, 1L], a2 = obs$a[, 2L], a3 = obs$a[, 3L], a4 = obs$a[, 4L],
    l2 = obs$l[, 2L], l3 = obs$l[, 3L], l4 = obs$l[, 4L],
    c1 = as.logical(obs$c[, 1L]), c2 = as.logical(obs$c[, 2L]),
    c3 = as.logical(obs$c[, 3L]), c4 = as.logical(obs$c[, 4L]),
    y1 = obs$y[, 1L], y2 = obs$y[, 2L], y3 = obs$y[, 3L], y4 = obs$y[, 4L],
    stringsAsFactors = FALSE
  )
}

# --- Exact Population Truths ---
compute_population_truth <- function(cf_obj, tau_vec) {
  # 1. Exact subgroup truths
  sg_truth <- vapply(GRP_LEVELS, function(g) mean(tau_vec[cf_obj$grp == g]), numeric(1L))
  names(sg_truth) <- GRP_LEVELS
  con_names <- character(0); con_truth <- numeric(0)
  for (i in 1:3) {
    for (j in (i + 1L):4L) {
      con_names <- c(con_names, paste0(GRP_LEVELS[[j]], " - ", GRP_LEVELS[[i]]))
      con_truth <- c(con_truth, sg_truth[[j]] - sg_truth[[i]])
    }
  }
  names(con_truth) <- con_names

  # 2. Exact population weighted projection onto the fixed ns basis
  B_pop <- ns_design(cf_obj$v)
  beta_pop <- as.numeric(qr.solve(B_pop, tau_vec))
  B_grid <- ns_design(V_GRID)
  curve_truth <- as.numeric(B_grid %*% beta_pop)

  list(
    ate = mean(tau_vec),
    subgroups = sg_truth,
    contrasts = con_truth,
    curve = curve_truth,
    beta = beta_pop
  )
}

# Per-replicate exact conditional truth on independent large population
compute_conditional_eval_truth <- function(pop_cf, tau_vec, y_nat_vec, coef_hat,
                                           threshold, cuts_report, direction = "higher") {
  s_dir <- if (identical(direction, "higher")) 1.0 else -1.0
  flip_score <- identical(direction, "lower")
  X_pop <- cbind(1.0, pop_cf$v, pop_cf$v^2, pop_cf$w2, pop_cf$w3)
  s_pop <- as.numeric(X_pop %*% coef_hat)
  s_pri <- if (flip_score) -s_pop else s_pop
  B_pop <- s_dir * tau_vec
  theta_B <- mean(B_pop)
  n_p <- length(B_pop)

  # Frozen policy rule: treat when predicted benefit exceeds threshold
  pi_pop <- as.numeric(s_pri > threshold)
  p_trt <- mean(pi_pop)
  gross_rule <- mean(y_nat_vec + pi_pop * tau_vec)
  net_rule <- mean(y_nat_vec + pi_pop * (tau_vec - s_dir * threshold))
  gain_ctrl <- mean(pi_pop * (B_pop - threshold))
  gain_trt <- mean((pi_pop - 1.0) * (B_pop - threshold))
  leaf_diff <- if (p_trt > 0 && p_trt < 1) {
    mean(B_pop[pi_pop == 1]) - mean(B_pop[pi_pop == 0])
  } else NA_real_

  # Integrated Qini truth on large population (exact O(N log N) V-stat)
  ord <- order(s_pri)
  y_c <- (B_pop - theta_B)[ord]
  ranks <- (seq_len(n_p) - 0.5) / n_p - 0.5
  qini_truth <- sum(ranks * y_c) / n_p

  # BLP slope truth
  sv <- stats::var(s_pri)
  blp_truth <- if (is.finite(sv) && sv > 0) stats::cov(B_pop, s_pri) / sv else NA_real_

  # Fixed-cutpoint TOC and Qini ordinates (using actual population share p(c_m))
  cuts_pri <- if (flip_score) -cuts_report else cuts_report
  m_q <- length(cuts_pri)
  toc_truth <- rep(NA_real_, m_q)
  qo_truth <- rep(NA_real_, m_q)
  for (m in seq_len(m_q)) {
    cm <- cuts_pri[[m]]
    if (is.infinite(cm) && cm < 0) {
      toc_truth[[m]] <- 0.0
      qo_truth[[m]] <- 0.0
    } else {
      in_m <- s_pri >= cm
      pm <- mean(in_m)
      if (pm > 0 && pm < 1) {
        toc_truth[[m]] <- mean(B_pop[in_m]) - theta_B
        qo_truth[[m]] <- pm * toc_truth[[m]]
      } else if (pm >= 1) {
        toc_truth[[m]] <- 0.0
        qo_truth[[m]] <- 0.0
      }
    }
  }

  list(
    net_rule = net_rule,
    gain_ctrl = gain_ctrl,
    gain_trt = gain_trt,
    leaf_diff = leaf_diff,
    qini = qini_truth,
    blp = blp_truth,
    toc = toc_truth,
    qo = qo_truth
  )
}

# Fit simple ridge-stabilised baseline CATE model on development scores
fit_dev_cate_model <- function(df, scores_vec) {
  X <- cbind(1.0, df$v, df$v^2, df$w2, df$w3)
  XtX <- crossprod(X)
  pen <- diag(c(0, rep(1.0, ncol(X) - 1L)))
  as.numeric(solve(XtX + pen, crossprod(X, scores_vec)))
}

predict_cate <- function(df, coef_hat) {
  X <- cbind(1.0, df$v, df$v^2, df$w2, df$w3)
  as.numeric(X %*% coef_hat)
}

# --- Single Replicate Runner: Two-Wave Continuous (Regime 1 Null & Regime 2 Het) ---
run_one_two_wave <- function(rep_idx, het, truth, pop_cf) {
  seed_rep <- (if (het) 20000L else 10000L) + rep_idx
  df <- sim_two_wave(n_clusters = 300L, cl_size = 5L, het = het, seed = seed_rep)
  work <- tempfile(sprintf("cal-%s-%04d-", if (het) "het" else "null", rep_idx))
  dir.create(work, recursive = TRUE)
  on.exit(unlink(work, recursive = TRUE, force = TRUE), add = TRUE)

  lrn <- margotrs_lmtp_learners("five_fam_xbart")
  pol_trt <- margotrs_lmtp_policy_static(1L)
  pol_ref <- margotrs_lmtp_policy_static(0L)
  run_fit <- function(sub_df, sub_dir, fit_seed) {
    spec <- margotrs_lmtp_spec(
      data = sub_df,
      id = "id",
      exposures = c("a1", "a2"),
      exposure_domain = 0:1,
      baseline = c("v", "w2", "w3"),
      time_varying = list("l2"),
      censoring = "r2",
      cluster = "cluster"
    )
    margotrs_lmtp_policy_mean(
      spec = spec,
      outcomes = "y",
      outcome_kinds = "continuous",
      policies = list(always_1 = pol_trt, always_0 = pol_ref),
      final_masks = "r3",
      learners = lrn,
      folds = 5L,
      trim = 1.0,
      seed = fit_seed,
      threads = 1L,
      out_dir = sub_dir,
      law_store_dir = file.path(sub_dir, "laws"),
      report_detail = "scores",
      continue_on_outcome_error = FALSE
    )
  }

  tryCatch({
    # 1. Full-cohort subgroups + spline curve
    fit_full <- run_fit(df, file.path(work, "full"), fit_seed = seed_rep)
    sc_full <- margotrs_scores(fit_full, outcome = "y", policy = "always_1", reference = "always_0")
    sg <- margotrs_subgroups(sc_full, df, group = "grp", id = "id", cluster = "cluster",
                             band_draws = 5000L, band_seed = seed_rep)
    cv <- margotrs_curve(sc_full, df, modifier = "v", at = V_GRID,
                         basis = "ns", knots = NS_KNOTS, boundary_knots = NS_BDRY,
                         id = "id", cluster = "cluster",
                         band_draws = 5000L, band_seed = seed_rep)

    # 2. Cluster-disjoint 50/50 split (150 dev + 150 eval clusters)
    sp <- margotrs_split_clusters(df, id = "id", cluster = "cluster", prop = 0.5, seed = seed_rep)
    dev_df <- df[sp$development_rows, , drop = FALSE]
    eval_df <- df[sp$evaluation_rows, , drop = FALSE]
    fit_dev <- run_fit(dev_df, file.path(work, "dev"), fit_seed = seed_rep + 100000L)
    fit_eval <- run_fit(eval_df, file.path(work, "eval"), fit_seed = seed_rep + 200000L)
    sc_dev <- margotrs_scores(fit_dev, outcome = "y", policy = "always_1", reference = "always_0")
    sc_eval <- margotrs_scores(fit_eval, outcome = "y", policy = "always_1", reference = "always_0")

    # Align dev_df to sc_dev$id order before fitting CATE model
    dev_ord <- match(sc_dev$id, dev_df$id)
    coef_dev <- fit_dev_cate_model(dev_df[dev_ord, , drop = FALSE], sc_dev$score)
    dev_df$cate_hat <- predict_cate(dev_df, coef_dev)
    eval_df$cate_hat <- predict_cate(eval_df, coef_dev)
    thr_dev <- sc_dev$marginal_point
    eval_df$rule_dev <- as.integer(eval_df$cate_hat > thr_dev)

    tg <- margotrs_targeting(
      sc_eval, eval_df, score = "cate_hat", q = Q_GRID,
      score_scale = "outcome", cutpoints = "development",
      id = "id", cluster = "cluster",
      dev_scores = sc_dev, dev_data = dev_df,
      dev_id = "id", dev_cluster = "cluster",
      band_draws = 5000L, band_seed = seed_rep
    )
    pv <- margotrs_policy_value(
      sc_eval, eval_df, assign = "rule_dev", threshold = thr_dev,
      threshold_source = "development_ate",
      id = "id", cluster = "cluster",
      dev_scores = sc_dev, dev_data = dev_df,
      dev_id = "id", dev_cluster = "cluster"
    )

    # Conditional population truth for frozen development score/rule/cutpoints
    cond_tr <- compute_conditional_eval_truth(
      pop_cf, pop_cf$tau_i, pop_cf$y_nat, coef_dev,
      threshold = thr_dev, cuts_report = tg$toc$cutpoint, direction = "higher"
    )
    if (!het) {
      # Exact null identities (avoid tiny MC noise around exact zero)
      cond_tr$leaf_diff <- 0.0
      cond_tr$qini <- 0.0
      cond_tr$blp <- 0.0
      cond_tr$toc <- rep(0.0, length(Q_GRID))
      cond_tr$qo <- rep(0.0, length(Q_GRID))
    }

    # In-sample negative control (only in pure null: fit same CATE model on eval_sc itself!)
    insample <- NULL
    if (!het) {
      ev_ord <- match(sc_eval$id, eval_df$id)
      coef_in <- fit_dev_cate_model(eval_df[ev_ord, , drop = FALSE], sc_eval$score)
      eval_df$cate_in <- predict_cate(eval_df, coef_in)
      eval_df$rule_in <- as.integer(eval_df$cate_in > sc_eval$marginal_point)
      tg_in <- margotrs_targeting(sc_eval, eval_df, score = "cate_in", q = Q_GRID,
                                  id = "id", cluster = "cluster")
      pv_in <- margotrs_policy_value(sc_eval, eval_df, assign = "rule_in",
                                     threshold = sc_eval$marginal_point,
                                     id = "id", cluster = "cluster")
      insample <- list(
        qini_p = tg_in$qini$p_value[[1L]],
        blp_p = tg_in$calibration$p_value_zero[[1L]],
        leaf_p = pv_in$between_leaf_contrast$p_value[[1L]]
      )
    }

    # Evaluate coverage & rejection indicators
    sg_g <- sg$groups
    sg_c <- sg$contrasts
    cv_g <- cv$grid
    toc_d <- tg$toc[1:3, , drop = FALSE] # non-full tiers q = 0.25, 0.50, 0.75

    ate_est_val <- sg$reconciliation$marginal_estimate
    ate_se_val <- sg$reconciliation$marginal_se
    list(
      ok = TRUE,
      # Marginal ATE
      ate_est = ate_est_val,
      ate_se = ate_se_val,
      ate_cov = (ate_est_val - 1.959964 * ate_se_val <= truth$ate) &&
                (ate_est_val + 1.959964 * ate_se_val >= truth$ate),
      # Subgroups
      sg_est = sg_g$estimate,
      sg_se = sg_g$std_error,
      sg_pt_cov = (sg_g$ci_low <= truth$subgroups) & (sg_g$ci_high >= truth$subgroups),
      sg_sim_cov = all(sg_g$band_low <= truth$subgroups & sg_g$band_high >= truth$subgroups),
      sg_status = sg_g$interval_status,
      sg_con_pt_cov = (sg_c$ci_low <= truth$contrasts) & (sg_c$ci_high >= truth$contrasts),
      sg_con_sim_cov = all(sg_c$band_low <= truth$contrasts & sg_c$band_high >= truth$contrasts),
      sg_omnibus_p = sg$omnibus_test$p_value,
      sg_omnibus_status = sg$omnibus_test$status,
      # Spline curve
      cv_est = cv_g$estimate,
      cv_se = cv_g$std_error,
      cv_pt_cov = (cv_g$ci_low <= truth$curve) & (cv_g$ci_high >= truth$curve),
      cv_sim_cov = all(cv_g$band_low <= truth$curve & cv_g$band_high >= truth$curve),
      cv_status = cv_g$interval_status,
      cv_const_p = cv$constancy_test$p_value,
      cv_const_status = cv$constancy_test$status,
      # Held-out targeting
      qini_est = tg$qini$estimate[[1L]],
      qini_se = tg$qini$std_error[[1L]],
      qini_p = tg$qini$p_value[[1L]],
      qini_truth = cond_tr$qini,
      qini_cov = (tg$qini$ci_low[[1L]] <= cond_tr$qini) && (tg$qini$ci_high[[1L]] >= cond_tr$qini),
      qini_status = tg$qini$interval_status[[1L]],
      blp_est = tg$calibration$slope[[1L]],
      blp_se = tg$calibration$slope_std_error[[1L]],
      blp_p0 = tg$calibration$p_value_zero[[1L]],
      blp_truth = cond_tr$blp,
      blp_cov = (tg$calibration$slope_ci_low[[1L]] <= cond_tr$blp) && (tg$calibration$slope_ci_high[[1L]] >= cond_tr$blp),
      blp_status = tg$calibration$interval_status[[1L]],
      toc_pt_cov = (toc_d$toc_ci_low <= cond_tr$toc[1:3]) & (toc_d$toc_ci_high >= cond_tr$toc[1:3]),
      toc_sim_cov = all(toc_d$toc_band_low <= cond_tr$toc[1:3] & toc_d$toc_band_high >= cond_tr$toc[1:3]),
      toc_status = toc_d$toc_interval_status,
      qo_pt_cov = (toc_d$qini_ci_low <= cond_tr$qo[1:3]) & (toc_d$qini_ci_high >= cond_tr$qo[1:3]),
      qo_sim_cov = all(toc_d$qini_band_low <= cond_tr$qo[1:3] & toc_d$qini_band_high >= cond_tr$qo[1:3]),
      qo_status = toc_d$qini_interval_status,
      # Held-out policy value & between-leaf contrast
      pv_net_est = pv$values$net_value[[1L]],
      pv_net_se = pv$values$std_error[[1L]],
      pv_net_truth = cond_tr$net_rule,
      pv_net_cov = (pv$values$ci_low[[1L]] <= cond_tr$net_rule) && (pv$values$ci_high[[1L]] >= cond_tr$net_rule),
      leaf_est = pv$between_leaf_contrast$estimate[[1L]],
      leaf_se = pv$between_leaf_contrast$std_error[[1L]],
      leaf_p = pv$between_leaf_contrast$p_value[[1L]],
      leaf_truth = cond_tr$leaf_diff,
      leaf_cov = (pv$between_leaf_contrast$ci_low[[1L]] <= cond_tr$leaf_diff) && (pv$between_leaf_contrast$ci_high[[1L]] >= cond_tr$leaf_diff),
      leaf_status = pv$between_leaf_contrast$interval_status[[1L]],
      insample = insample
    )
  }, error = function(e) {
    list(ok = FALSE, error = conditionMessage(e))
  })
}

# --- Single Replicate Runner: Survival tau = 4 (Regime 3) ---
run_one_survival <- function(rep_idx, truth_rmst, truth_cif4, pop_cf) {
  seed_rep <- 30000L + rep_idx
  df <- sim_survival_tau4(n_clusters = 300L, cl_size = 5L, seed = seed_rep)
  work <- tempfile(sprintf("cal-surv-%04d-", rep_idx))
  dir.create(work, recursive = TRUE)
  on.exit(unlink(work, recursive = TRUE, force = TRUE), add = TRUE)

  lrn <- margotrs_lmtp_learners("five_fam_xbart")
  pol <- margotrs_lmtp_policy_static(1L)
  run_sfit <- function(sub_df, sub_dir, fit_seed) {
    spec <- margotrs_lmtp_survival_spec(
      data = sub_df,
      id = "id",
      events = c("y1", "y2", "y3", "y4"),
      exposures = c("a1", "a2", "a3", "a4"),
      exposure_domain = 0:1,
      baseline = c("v", "w2", "w3"),
      time_varying = list("l2", "l3", "l4"),
      censoring = c("c1", "c2", "c3", "c4"),
      cluster = "cluster"
    )
    margotrs_lmtp_survival(
      spec = spec,
      policy = pol,
      reference = margotrs_lmtp_policy_natural(),
      paired = TRUE,
      learners = lrn,
      folds = 5L,
      trim = 1.0,
      seed = fit_seed,
      threads = 1L,
      out_dir = sub_dir,
      report_detail = "scores"
    )
  }

  tryCatch({
    fit_full <- run_sfit(df, file.path(work, "full"), fit_seed = seed_rep)
    sc_rmst <- margotrs_scores(fit_full, estimand = "rmst")
    sc_cif4 <- margotrs_scores(fit_full, estimand = "cumulative_incidence", horizon = 4L)

    sg_r <- margotrs_subgroups(sc_rmst, df, group = "grp", id = "id", cluster = "cluster",
                               band_draws = 5000L, band_seed = seed_rep)
    cv_r <- margotrs_curve(sc_rmst, df, modifier = "v", at = V_GRID,
                           basis = "ns", knots = NS_KNOTS, boundary_knots = NS_BDRY,
                           id = "id", cluster = "cluster",
                           band_draws = 5000L, band_seed = seed_rep)

    sg_c <- margotrs_subgroups(sc_cif4, df, group = "grp", id = "id", cluster = "cluster",
                               band_draws = 5000L, band_seed = seed_rep)
    cv_c <- margotrs_curve(sc_cif4, df, modifier = "v", at = V_GRID,
                           basis = "ns", knots = NS_KNOTS, boundary_knots = NS_BDRY,
                           id = "id", cluster = "cluster",
                           band_draws = 5000L, band_seed = seed_rep)

    # Cluster-disjoint held-out evaluation on CIF(4) with direction = "lower"!
    sp <- margotrs_split_clusters(df, id = "id", cluster = "cluster", prop = 0.5, seed = seed_rep)
    dev_df <- df[sp$development_rows, , drop = FALSE]
    eval_df <- df[sp$evaluation_rows, , drop = FALSE]
    fit_dev <- run_sfit(dev_df, file.path(work, "dev"), fit_seed = seed_rep + 100000L)
    fit_eval <- run_sfit(eval_df, file.path(work, "eval"), fit_seed = seed_rep + 200000L)
    sc_dev_c <- margotrs_scores(fit_dev, estimand = "cumulative_incidence", horizon = 4L)
    sc_eval_c <- margotrs_scores(fit_eval, estimand = "cumulative_incidence", horizon = 4L)

    dev_ord <- match(sc_dev_c$id, dev_df$id)
    coef_dev <- fit_dev_cate_model(dev_df[dev_ord, , drop = FALSE], sc_dev_c$score)
    dev_df$cate_cif <- predict_cate(dev_df, coef_dev)
    eval_df$cate_cif <- predict_cate(eval_df, coef_dev)
    # Benefit threshold under direction = "lower": -dev_ate (positive harm reduction)
    thr_dev <- -sc_dev_c$marginal_point
    eval_df$rule_cif <- as.integer((-eval_df$cate_cif) > thr_dev)

    tg_c <- margotrs_targeting(
      sc_eval_c, eval_df, score = "cate_cif", q = Q_GRID,
      score_scale = "outcome", cutpoints = "development",
      id = "id", cluster = "cluster",
      dev_scores = sc_dev_c, dev_data = dev_df,
      dev_id = "id", dev_cluster = "cluster",
      band_draws = 5000L, band_seed = seed_rep,
      direction = "lower"
    )
    pv_c <- margotrs_policy_value(
      sc_eval_c, eval_df, assign = "rule_cif", threshold = thr_dev,
      threshold_source = "development_ate",
      id = "id", cluster = "cluster",
      dev_scores = sc_dev_c, dev_data = dev_df,
      dev_id = "id", dev_cluster = "cluster",
      direction = "lower"
    )

    cond_tr <- compute_conditional_eval_truth(
      pop_cf, pop_cf$cif4_diff, pop_cf$cif4_nat, coef_dev,
      threshold = thr_dev, cuts_report = tg_c$toc$cutpoint, direction = "lower"
    )

    list(
      ok = TRUE,
      # RMST
      rmst_sg_est = sg_r$groups$estimate,
      rmst_sg_se = sg_r$groups$std_error,
      rmst_sg_pt_cov = (sg_r$groups$ci_low <= truth_rmst$subgroups) & (sg_r$groups$ci_high >= truth_rmst$subgroups),
      rmst_sg_sim_cov = all(sg_r$groups$band_low <= truth_rmst$subgroups & sg_r$groups$band_high >= truth_rmst$subgroups),
      rmst_sg_status = sg_r$groups$interval_status,
      rmst_omni_p = sg_r$omnibus_test$p_value,
      rmst_cv_est = cv_r$grid$estimate,
      rmst_cv_se = cv_r$grid$std_error,
      rmst_cv_pt_cov = (cv_r$grid$ci_low <= truth_rmst$curve) & (cv_r$grid$ci_high >= truth_rmst$curve),
      rmst_cv_sim_cov = all(cv_r$grid$band_low <= truth_rmst$curve & cv_r$grid$band_high >= truth_rmst$curve),
      rmst_cv_status = cv_r$grid$interval_status,
      rmst_const_p = cv_r$constancy_test$p_value,
      # CIF(4)
      cif_sg_est = sg_c$groups$estimate,
      cif_sg_se = sg_c$groups$std_error,
      cif_sg_pt_cov = (sg_c$groups$ci_low <= truth_cif4$subgroups) & (sg_c$groups$ci_high >= truth_cif4$subgroups),
      cif_sg_sim_cov = all(sg_c$groups$band_low <= truth_cif4$subgroups & sg_c$groups$band_high >= truth_cif4$subgroups),
      cif_sg_status = sg_c$groups$interval_status,
      cif_omni_p = sg_c$omnibus_test$p_value,
      cif_cv_est = cv_c$grid$estimate,
      cif_cv_se = cv_c$grid$std_error,
      cif_cv_pt_cov = (cv_c$grid$ci_low <= truth_cif4$curve) & (cv_c$grid$ci_high >= truth_cif4$curve),
      cif_cv_sim_cov = all(cv_c$grid$band_low <= truth_cif4$curve & cv_c$grid$band_high >= truth_cif4$curve),
      cif_cv_status = cv_c$grid$interval_status,
      cif_const_p = cv_c$constancy_test$p_value,
      # Held-out direction = "lower" on CIF(4)
      cif_qini_est = tg_c$qini$estimate[[1L]],
      cif_qini_se = tg_c$qini$std_error[[1L]],
      cif_qini_p = tg_c$qini$p_value[[1L]],
      cif_qini_truth = cond_tr$qini,
      cif_qini_cov = (tg_c$qini$ci_low[[1L]] <= cond_tr$qini) && (tg_c$qini$ci_high[[1L]] >= cond_tr$qini),
      cif_qini_status = tg_c$qini$interval_status[[1L]],
      cif_leaf_est = pv_c$between_leaf_contrast$estimate[[1L]],
      cif_leaf_se = pv_c$between_leaf_contrast$std_error[[1L]],
      cif_leaf_p = pv_c$between_leaf_contrast$p_value[[1L]],
      cif_leaf_truth = cond_tr$leaf_diff,
      cif_leaf_cov = (pv_c$between_leaf_contrast$ci_low[[1L]] <= cond_tr$leaf_diff) && (pv_c$between_leaf_contrast$ci_high[[1L]] >= cond_tr$leaf_diff),
      cif_leaf_status = pv_c$between_leaf_contrast$interval_status[[1L]]
    )
  }, error = function(e) {
    list(ok = FALSE, error = conditionMessage(e))
  })
}

# --- Summary helpers ---
normalize_worker_result <- function(r) {
  if (is.list(r) && !inherits(r, "try-error") && !is.null(r$ok)) return(r)
  msg <- if (inherits(r, "try-error")) {
    paste(as.character(r), collapse = " ")
  } else if (is.null(r)) {
    "worker returned NULL"
  } else {
    paste("unexpected worker result:", paste(class(r), collapse = "/"))
  }
  list(ok = FALSE, error = msg)
}

rate_row <- function(regime, metric, vec_logical, n_attempted, n_failed, status_vec = NULL,
                     bias = NA_real_, emp_sd = NA_real_, mean_se = NA_real_, pooled = FALSE) {
  valid <- vec_logical[!is.na(vec_logical)]
  n_eval <- length(valid)
  k_hit <- sum(valid)
  w <- wilson_ci(k_hit, n_eval)
  n_unav <- if (!is.null(status_vec)) sum(status_vec == "unavailable", na.rm = TRUE) else sum(is.na(vec_logical))
  n_approx <- if (!is.null(status_vec)) sum(startsWith(as.character(status_vec), "approximate_"), na.rm = TRUE) else 0L
  data.frame(
    regime = regime,
    metric = metric,
    n_attempted = as.integer(n_attempted),
    n_failed = as.integer(n_failed),
    n_evaluated = as.integer(n_eval),
    n_unavailable = as.integer(n_unav),
    n_approximate = as.integer(n_approx),
    rate = w[["rate"]],
    wilson_low = if (isTRUE(pooled)) NA_real_ else w[["lo"]],
    wilson_high = if (isTRUE(pooled)) NA_real_ else w[["hi"]],
    bias = bias,
    emp_sd = emp_sd,
    mean_se = mean_se,
    se_ratio = if (is.finite(emp_sd) && emp_sd > 0 && is.finite(mean_se)) mean_se / emp_sd else NA_real_,
    stringsAsFactors = FALSE
  )
}

summarise_two_wave <- function(res_list, regime_name, truth, is_null) {
  res_list <- lapply(res_list, normalize_worker_result)
  n_att <- length(res_list)
  ok_idx <- vapply(res_list, function(r) isTRUE(r$ok), logical(1L))
  n_fail <- sum(!ok_idx)
  ok <- res_list[ok_idx]
  if (!length(ok)) {
    errs <- unique(vapply(res_list[!ok_idx], function(r) paste(as.character(r$error), collapse = " "), character(1L)))
    stop("all replicates failed in ", regime_name, ": ", paste(utils::head(errs, 3L), collapse = " | "), call. = FALSE)
  }

  get_num <- function(f) vapply(ok, function(r) as.numeric(r[[f]]), numeric(1L))
  get_lgl <- function(f) vapply(ok, function(r) as.logical(r[[f]]), logical(1L))
  get_chr <- function(f) vapply(ok, function(r) as.character(r[[f]]), character(1L))
  get_mat <- function(f) do.call(rbind, lapply(ok, `[[`, f))

  ate_est <- get_num("ate_est"); ate_se <- get_num("ate_se")
  sg_est <- get_mat("sg_est"); sg_se <- get_mat("sg_se"); sg_pt <- get_mat("sg_pt_cov")
  sg_con_pt <- get_mat("sg_con_pt_cov")
  cv_est <- get_mat("cv_est"); cv_se <- get_mat("cv_se"); cv_pt <- get_mat("cv_pt_cov")
  toc_pt <- get_mat("toc_pt_cov"); qo_pt <- get_mat("qo_pt_cov")

  rows <- list(
    rate_row(regime_name, "marginal_ate_ci95_cov", get_lgl("ate_cov"), n_att, n_fail,
             bias = mean(ate_est - truth$ate), emp_sd = stats::sd(ate_est), mean_se = mean(ate_se)),
    rate_row(regime_name, "subgroups_pointwise_ci95_mean", as.logical(sg_pt), n_att * 4L, n_fail * 4L,
             status_vec = as.character(get_mat("sg_status")),
             bias = mean(sweep(sg_est, 2L, truth$subgroups, "-")),
             emp_sd = mean(apply(sg_est, 2L, stats::sd)), mean_se = mean(sg_se), pooled = TRUE),
    rate_row(regime_name, "subgroups_simultaneous_supt95_cov", get_lgl("sg_sim_cov"), n_att, n_fail),
    rate_row(regime_name, "subgroups_contrasts_pointwise_ci95_mean", as.logical(sg_con_pt), n_att * 6L, n_fail * 6L, pooled = TRUE),
    rate_row(regime_name, "subgroups_contrasts_supt95_cov", get_lgl("sg_con_sim_cov"), n_att, n_fail),
    rate_row(regime_name, if (is_null) "subgroups_omnibus_type1_p05" else "subgroups_omnibus_power_p05",
             get_num("sg_omnibus_p") < 0.05, n_att, n_fail, status_vec = get_chr("sg_omnibus_status")),
    rate_row(regime_name, "curve_ns_pointwise_ci95_mean", as.logical(cv_pt), n_att * length(V_GRID), n_fail * length(V_GRID),
             status_vec = as.character(get_mat("cv_status")),
             bias = mean(sweep(cv_est, 2L, truth$curve, "-")),
             emp_sd = mean(apply(cv_est, 2L, stats::sd)), mean_se = mean(cv_se), pooled = TRUE),
    rate_row(regime_name, "curve_ns_simultaneous_supt95_cov", get_lgl("cv_sim_cov"), n_att, n_fail),
    rate_row(regime_name, if (is_null) "curve_ns_constancy_type1_p05" else "curve_ns_constancy_power_p05",
             get_num("cv_const_p") < 0.05, n_att, n_fail, status_vec = get_chr("cv_const_status")),
    rate_row(regime_name, "heldout_qini_ci95_cov", get_lgl("qini_cov"), n_att, n_fail,
             status_vec = get_chr("qini_status"),
             bias = mean(get_num("qini_est") - get_num("qini_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("qini_est") - get_num("qini_truth"), na.rm = TRUE),
             mean_se = mean(get_num("qini_se"), na.rm = TRUE)),
    rate_row(regime_name, if (is_null) "heldout_qini_type1_p05" else "heldout_qini_power_p05",
             get_num("qini_p") < 0.05, n_att, n_fail, status_vec = get_chr("qini_status")),
    rate_row(regime_name, "heldout_blp_ci95_cov", get_lgl("blp_cov"), n_att, n_fail,
             status_vec = get_chr("blp_status"),
             bias = mean(get_num("blp_est") - get_num("blp_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("blp_est") - get_num("blp_truth"), na.rm = TRUE),
             mean_se = mean(get_num("blp_se"), na.rm = TRUE)),
    rate_row(regime_name, if (is_null) "heldout_blp_type1_p05" else "heldout_blp_power_p05",
             get_num("blp_p0") < 0.05, n_att, n_fail, status_vec = get_chr("blp_status")),
    rate_row(regime_name, "heldout_toc_fixed_pointwise_ci95_mean", as.logical(toc_pt), n_att * 3L, n_fail * 3L,
             status_vec = as.character(get_mat("toc_status")), pooled = TRUE),
    rate_row(regime_name, "heldout_toc_fixed_supt95_cov", get_lgl("toc_sim_cov"), n_att, n_fail),
    rate_row(regime_name, "heldout_qini_ord_fixed_pointwise_ci95_mean", as.logical(qo_pt), n_att * 3L, n_fail * 3L,
             status_vec = as.character(get_mat("qo_status")), pooled = TRUE),
    rate_row(regime_name, "heldout_qini_ord_fixed_supt95_cov", get_lgl("qo_sim_cov"), n_att, n_fail),
    rate_row(regime_name, "heldout_policy_net_value_ci95_cov", get_lgl("pv_net_cov"), n_att, n_fail,
             bias = mean(get_num("pv_net_est") - get_num("pv_net_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("pv_net_est") - get_num("pv_net_truth"), na.rm = TRUE),
             mean_se = mean(get_num("pv_net_se"), na.rm = TRUE)),
    rate_row(regime_name, "heldout_between_leaf_ci95_cov", get_lgl("leaf_cov"), n_att, n_fail,
             status_vec = get_chr("leaf_status"),
             bias = mean(get_num("leaf_est") - get_num("leaf_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("leaf_est") - get_num("leaf_truth"), na.rm = TRUE),
             mean_se = mean(get_num("leaf_se"), na.rm = TRUE)),
    rate_row(regime_name, if (is_null) "heldout_between_leaf_type1_p05" else "heldout_between_leaf_power_p05",
             get_num("leaf_p") < 0.05, n_att, n_fail, status_vec = get_chr("leaf_status"))
  )

  if (is_null) {
    in_q <- vapply(ok, function(r) r$insample$qini_p < 0.05, logical(1L))
    in_b <- vapply(ok, function(r) r$insample$blp_p < 0.05, logical(1L))
    in_l <- vapply(ok, function(r) r$insample$leaf_p < 0.05, logical(1L))
    rows <- c(rows, list(
      rate_row(regime_name, "insample_negctrl_qini_type1_p05", in_q, n_att, n_fail),
      rate_row(regime_name, "insample_negctrl_blp_type1_p05", in_b, n_att, n_fail),
      rate_row(regime_name, "insample_negctrl_between_leaf_type1_p05", in_l, n_att, n_fail)
    ))
  }
  do.call(rbind, rows)
}

summarise_survival <- function(res_list, truth_rmst, truth_cif4) {
  res_list <- lapply(res_list, normalize_worker_result)
  n_att <- length(res_list)
  ok_idx <- vapply(res_list, function(r) isTRUE(r$ok), logical(1L))
  n_fail <- sum(!ok_idx)
  ok <- res_list[ok_idx]
  if (!length(ok)) {
    errs <- unique(vapply(res_list[!ok_idx], function(r) paste(as.character(r$error), collapse = " "), character(1L)))
    stop("all replicates failed in survival regime: ", paste(utils::head(errs, 3L), collapse = " | "), call. = FALSE)
  }

  get_num <- function(f) vapply(ok, function(r) as.numeric(r[[f]]), numeric(1L))
  get_lgl <- function(f) vapply(ok, function(r) as.logical(r[[f]]), logical(1L))
  get_chr <- function(f) vapply(ok, function(r) as.character(r[[f]]), character(1L))
  get_mat <- function(f) do.call(rbind, lapply(ok, `[[`, f))

  r_sg_est <- get_mat("rmst_sg_est"); r_sg_se <- get_mat("rmst_sg_se")
  r_cv_est <- get_mat("rmst_cv_est"); r_cv_se <- get_mat("rmst_cv_se")
  c_sg_est <- get_mat("cif_sg_est"); c_sg_se <- get_mat("cif_sg_se")
  c_cv_est <- get_mat("cif_cv_est"); c_cv_se <- get_mat("cif_cv_se")

  do.call(rbind, list(
    rate_row("survival_tau4_rmst", "subgroups_pointwise_ci95_mean", as.logical(get_mat("rmst_sg_pt_cov")), n_att * 4L, n_fail * 4L,
             status_vec = as.character(get_mat("rmst_sg_status")),
             bias = mean(sweep(r_sg_est, 2L, truth_rmst$subgroups, "-")),
             emp_sd = mean(apply(r_sg_est, 2L, stats::sd)), mean_se = mean(r_sg_se), pooled = TRUE),
    rate_row("survival_tau4_rmst", "subgroups_simultaneous_supt95_cov", get_lgl("rmst_sg_sim_cov"), n_att, n_fail),
    rate_row("survival_tau4_rmst", "subgroups_omnibus_power_p05", get_num("rmst_omni_p") < 0.05, n_att, n_fail),
    rate_row("survival_tau4_rmst", "curve_ns_pointwise_ci95_mean", as.logical(get_mat("rmst_cv_pt_cov")), n_att * length(V_GRID), n_fail * length(V_GRID),
             status_vec = as.character(get_mat("rmst_cv_status")),
             bias = mean(sweep(r_cv_est, 2L, truth_rmst$curve, "-")),
             emp_sd = mean(apply(r_cv_est, 2L, stats::sd)), mean_se = mean(r_cv_se), pooled = TRUE),
    rate_row("survival_tau4_rmst", "curve_ns_simultaneous_supt95_cov", get_lgl("rmst_cv_sim_cov"), n_att, n_fail),
    rate_row("survival_tau4_rmst", "curve_ns_constancy_power_p05", get_num("rmst_const_p") < 0.05, n_att, n_fail),
    rate_row("survival_tau4_cif4", "subgroups_pointwise_ci95_mean", as.logical(get_mat("cif_sg_pt_cov")), n_att * 4L, n_fail * 4L,
             status_vec = as.character(get_mat("cif_sg_status")),
             bias = mean(sweep(c_sg_est, 2L, truth_cif4$subgroups, "-")),
             emp_sd = mean(apply(c_sg_est, 2L, stats::sd)), mean_se = mean(c_sg_se), pooled = TRUE),
    rate_row("survival_tau4_cif4", "subgroups_simultaneous_supt95_cov", get_lgl("cif_sg_sim_cov"), n_att, n_fail),
    rate_row("survival_tau4_cif4", "subgroups_omnibus_power_p05", get_num("cif_omni_p") < 0.05, n_att, n_fail),
    rate_row("survival_tau4_cif4", "curve_ns_pointwise_ci95_mean", as.logical(get_mat("cif_cv_pt_cov")), n_att * length(V_GRID), n_fail * length(V_GRID),
             status_vec = as.character(get_mat("cif_cv_status")),
             bias = mean(sweep(c_cv_est, 2L, truth_cif4$curve, "-")),
             emp_sd = mean(apply(c_cv_est, 2L, stats::sd)), mean_se = mean(c_cv_se), pooled = TRUE),
    rate_row("survival_tau4_cif4", "curve_ns_simultaneous_supt95_cov", get_lgl("cif_cv_sim_cov"), n_att, n_fail),
    rate_row("survival_tau4_cif4", "curve_ns_constancy_power_p05", get_num("cif_const_p") < 0.05, n_att, n_fail),
    rate_row("survival_tau4_cif4", "heldout_lower_qini_ci95_cov", get_lgl("cif_qini_cov"), n_att, n_fail,
             status_vec = get_chr("cif_qini_status"),
             bias = mean(get_num("cif_qini_est") - get_num("cif_qini_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("cif_qini_est") - get_num("cif_qini_truth"), na.rm = TRUE),
             mean_se = mean(get_num("cif_qini_se"), na.rm = TRUE)),
    rate_row("survival_tau4_cif4", "heldout_lower_qini_power_p05", get_num("cif_qini_p") < 0.05, n_att, n_fail,
             status_vec = get_chr("cif_qini_status")),
    rate_row("survival_tau4_cif4", "heldout_lower_between_leaf_ci95_cov", get_lgl("cif_leaf_cov"), n_att, n_fail,
             status_vec = get_chr("cif_leaf_status"),
             bias = mean(get_num("cif_leaf_est") - get_num("cif_leaf_truth"), na.rm = TRUE),
             emp_sd = stats::sd(get_num("cif_leaf_est") - get_num("cif_leaf_truth"), na.rm = TRUE),
             mean_se = mean(get_num("cif_leaf_se"), na.rm = TRUE)),
    rate_row("survival_tau4_cif4", "heldout_lower_between_leaf_power_p05", get_num("cif_leaf_p") < 0.05, n_att, n_fail,
             status_vec = get_chr("cif_leaf_status"))
  ))
}

# === Main Execution ===
t0 <- proc.time()[["elapsed"]]
cat(sprintf("Starting margot-rs v0.11.0 heterogeneity calibration (cores=%d, R_null=%d, R_het=%d, R_surv=%d)\n",
            n_cores, r_null, r_het, r_surv))

cat(sprintf("Computing exact counterfactual truths (N_truth=%d, N_pop=%d)...\n", n_truth, n_pop))
cf_null <- sim_two_wave(n_clusters = as.integer(n_truth / 5L), cl_size = 5L, het = FALSE, seed = 9001L, counterfactual = TRUE)
truth_null <- compute_population_truth(cf_null, cf_null$tau_i)
pop_null <- list(v = cf_null$v[seq_len(n_pop)], w2 = cf_null$w2[seq_len(n_pop)],
                 w3 = cf_null$w3[seq_len(n_pop)], y_nat = cf_null$y_nat[seq_len(n_pop)],
                 tau_i = cf_null$tau_i[seq_len(n_pop)])
rm(cf_null); gc(FALSE)

cf_het <- sim_two_wave(n_clusters = as.integer(n_truth / 5L), cl_size = 5L, het = TRUE, seed = 9002L, counterfactual = TRUE)
truth_het <- compute_population_truth(cf_het, cf_het$tau_i)
pop_het <- list(v = cf_het$v[seq_len(n_pop)], w2 = cf_het$w2[seq_len(n_pop)],
                w3 = cf_het$w3[seq_len(n_pop)], y_nat = cf_het$y_nat[seq_len(n_pop)],
                tau_i = cf_het$tau_i[seq_len(n_pop)])
rm(cf_het); gc(FALSE)

cf_surv <- sim_survival_tau4(n_clusters = as.integer(n_truth / 5L), cl_size = 5L, seed = 9003L, counterfactual = TRUE)
truth_rmst <- compute_population_truth(cf_surv, cf_surv$rmst_diff)
truth_cif4 <- compute_population_truth(cf_surv, cf_surv$cif4_diff)
pop_surv <- list(v = cf_surv$v[seq_len(n_pop)], w2 = cf_surv$w2[seq_len(n_pop)],
                 w3 = cf_surv$w3[seq_len(n_pop)], cif4_nat = cf_surv$cif4_nat[seq_len(n_pop)],
                 cif4_diff = cf_surv$cif4_diff[seq_len(n_pop)])
rm(cf_surv); gc(FALSE)

cat(sprintf("Truths ready (%.1fs): null ATE=%.4f | het ATE=%.4f, Q1=%.4f..Q4=%.4f | RMST ATE=%.4f | CIF4 ATE=%.4f\n",
            proc.time()[["elapsed"]] - t0,
            truth_null$ate, truth_het$ate, truth_het$subgroups[["Q1"]], truth_het$subgroups[["Q4"]],
            truth_rmst$ate, truth_cif4$ate))

# Regime 1: Pure null
t1 <- proc.time()[["elapsed"]]
cat(sprintf("Running Regime 1: Pure Null (R=%d)...\n", r_null))
res_null <- parallel::mclapply(seq_len(r_null), function(i) {
  run_one_two_wave(i, het = FALSE, truth = truth_null, pop_cf = pop_null)
}, mc.cores = n_cores)
sum_null <- summarise_two_wave(res_null, "pure_null", truth_null, is_null = TRUE)
utils::write.csv(sum_null, file.path(out_dir, "summary_null.csv"), row.names = FALSE)
cat(sprintf("Regime 1 finished in %.1fs (failed=%d/%d)\n",
            proc.time()[["elapsed"]] - t1, sum_null$n_failed[[1L]], r_null))
print(sum_null[, c("metric", "n_evaluated", "rate", "wilson_low", "wilson_high", "se_ratio")], digits = 3L)

# Regime 2: Nonlinear heterogeneity
t2 <- proc.time()[["elapsed"]]
cat(sprintf("\nRunning Regime 2: Nonlinear Heterogeneity (R=%d)...\n", r_het))
res_het <- parallel::mclapply(seq_len(r_het), function(i) {
  run_one_two_wave(i, het = TRUE, truth = truth_het, pop_cf = pop_het)
}, mc.cores = n_cores)
sum_het <- summarise_two_wave(res_het, "nonlinear_het", truth_het, is_null = FALSE)
utils::write.csv(sum_het, file.path(out_dir, "summary_het.csv"), row.names = FALSE)
cat(sprintf("Regime 2 finished in %.1fs (failed=%d/%d)\n",
            proc.time()[["elapsed"]] - t2, sum_het$n_failed[[1L]], r_het))
print(sum_het[, c("metric", "n_evaluated", "rate", "wilson_low", "wilson_high", "bias", "se_ratio")], digits = 3L)

# Regime 3: Discrete-time survival heterogeneity (tau = 4)
t3 <- proc.time()[["elapsed"]]
cat(sprintf("\nRunning Regime 3: Discrete-Time Survival tau=4 (R=%d)...\n", r_surv))
res_surv <- parallel::mclapply(seq_len(r_surv), function(i) {
  run_one_survival(i, truth_rmst = truth_rmst, truth_cif4 = truth_cif4, pop_cf = pop_surv)
}, mc.cores = n_cores)
sum_surv <- summarise_survival(res_surv, truth_rmst = truth_rmst, truth_cif4 = truth_cif4)
utils::write.csv(sum_surv, file.path(out_dir, "summary_survival.csv"), row.names = FALSE)
cat(sprintf("Regime 3 finished in %.1fs (failed=%d/%d)\n",
            proc.time()[["elapsed"]] - t3, sum_surv$n_failed[[1L]], r_surv))
print(sum_surv[, c("regime", "metric", "n_evaluated", "rate", "wilson_low", "wilson_high", "bias", "se_ratio")], digits = 3L)

# Combined summary & provenance metadata
all_sum <- rbind(sum_null, sum_het, sum_surv)
utils::write.csv(all_sum, file.path(out_dir, "summary_all.csv"), row.names = FALSE)
saveRDS(
  list(truth_null = truth_null, truth_het = truth_het, truth_rmst = truth_rmst, truth_cif4 = truth_cif4,
       res_null = res_null, res_het = res_het, res_surv = res_surv),
  file.path(out_dir, "raw_replicates.rds")
)

meta <- list(
  r_version = R.version.string,
  learner_preset = "five_fam_xbart",
  folds = 5L,
  trim = 1.0,
  n_clusters = 300L,
  cluster_size = 5L,
  n_participants = 1500L,
  r_null = r_null,
  r_het = r_het,
  r_surv = r_surv,
  n_truth = n_truth,
  n_pop = n_pop,
  total_wall_seconds = round(proc.time()[["elapsed"]] - t0, 1L),
  truths = list(null = truth_null, het = truth_het, rmst = truth_rmst, cif4 = truth_cif4)
)
jsonlite::write_json(meta, file.path(out_dir, "metadata.json"), auto_unbox = TRUE, pretty = TRUE)
cat(sprintf("\nAll calibration regimes complete in %.1fs. Results written to %s\n",
            proc.time()[["elapsed"]] - t0, out_dir))
