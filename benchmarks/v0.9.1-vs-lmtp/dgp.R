# Synthetic data generators for the v0.9.1 vs CRAN lmtp 1.5.4 multi-regime benchmark.
# Strictly synthetic data with fixed seeds; zero empirical records.

expit <- function(z) 1 / (1 + exp(-z))

# 1. Discrete ordinal two-wave panel (N, p, M outcomes; domain 1:7, shift +1)
make_discrete_panel <- function(n = 5000L, p = 51L, m_outcomes = 1L, seed = 9101L) {
  set.seed(seed)
  w_mat <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(w_mat) <- sprintf("W%d", seq_len(p))
  df <- as.data.frame(w_mat)
  df$id <- sprintf("u%06d", seq_len(n))
  df$weight <- exp(0.15 * pmin(pmax(w_mat[, 1], -2), 2))

  eta1 <- -0.25 + 0.40 * w_mat[, 1] - 0.30 * w_mat[, 2] + 0.25 * w_mat[, 3] * w_mat[, 4]
  df$A1 <- 1L + rbinom(n, 6L, expit(eta1))
  df$R2 <- rbinom(n, 1L, expit(2.20 - 0.25 * w_mat[, 1] + 0.15 * w_mat[, 2]))

  l2 <- 0.35 * w_mat[, 1] + 0.20 * (df$A1 - 4.0) + rnorm(n, 0, 0.75)
  df$L2 <- ifelse(df$R2 == 1L, l2, NA_real_)
  eta2 <- -0.15 + 0.30 * l2 + 0.22 * (df$A1 - 4.0) - 0.20 * w_mat[, 2]
  a2_raw <- 1L + rbinom(n, 6L, expit(eta2))
  df$A2 <- ifelse(df$R2 == 1L, a2_raw, NA_integer_)
  df$R3 <- ifelse(df$R2 == 1L, rbinom(n, 1L, expit(2.15 - 0.20 * l2)), 0L)

  a2s <- ifelse(df$R2 == 1L, df$A2, 4.0)
  outcomes <- sprintf("Y%d", seq_len(m_outcomes))
  for (m in seq_len(m_outcomes)) {
    mu <- 0.40 * w_mat[, 1] - 0.30 * w_mat[, 2] + 0.30 * l2 +
      (0.20 + 0.12 * sin(w_mat[, 1]) + 0.03 * m) * ((df$A1 + a2s) / 2 - 4.0)
    df[[outcomes[[m]]]] <- ifelse(df$R2 == 1L & df$R3 == 1L, mu + rnorm(n, 0, 0.80), NA_real_)
  }
  list(
    data = df,
    baseline = sprintf("W%d", seq_len(p)),
    time_varying = "L2",
    outcomes = outcomes
  )
}

# 2. Continuous-exposure two-wave panel (N, p; shift +0.5 bounded in [-2, 6])
make_continuous_panel <- function(n = 5000L, p = 50L, seed = 9102L) {
  set.seed(seed)
  w_mat <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(w_mat) <- sprintf("W%d", seq_len(p))
  df <- as.data.frame(w_mat)
  df$id <- sprintf("c%06d", seq_len(n))

  eta1 <- 1.8 + 0.35 * w_mat[, 1] - 0.25 * w_mat[, 2] + 0.20 * w_mat[, 3] * w_mat[, 4]
  df$A1 <- pmin(pmax(eta1 + rnorm(n, 0, 0.90), -1.8), 5.8)
  df$R2 <- rbinom(n, 1L, expit(2.30 - 0.20 * w_mat[, 1] + 0.12 * w_mat[, 2]))

  l2 <- 0.30 * w_mat[, 1] + 0.25 * (df$A1 - 1.8) + rnorm(n, 0, 0.70)
  df$L2 <- ifelse(df$R2 == 1L, l2, NA_real_)
  eta2 <- 1.9 + 0.30 * l2 + 0.25 * (df$A1 - 1.8) - 0.20 * w_mat[, 2]
  a2_raw <- pmin(pmax(eta2 + rnorm(n, 0, 0.90), -1.8), 5.8)
  df$A2 <- ifelse(df$R2 == 1L, a2_raw, NA_real_)
  df$R3 <- ifelse(df$R2 == 1L, rbinom(n, 1L, expit(2.20 - 0.18 * l2)), 0L)

  a2s <- ifelse(df$R2 == 1L, df$A2, 1.8)
  mu <- 0.35 * w_mat[, 1] - 0.25 * w_mat[, 2] + 0.30 * l2 +
    (0.28 + 0.12 * sin(w_mat[, 1])) * ((df$A1 + a2s) / 2 - 1.8)
  df$Y1 <- ifelse(df$R2 == 1L & df$R3 == 1L, mu + rnorm(n, 0, 0.80), NA_real_)
  list(data = df, baseline = sprintf("W%d", seq_len(p)), time_varying = "L2")
}

# 3. Discrete-time survival panel (N, tau intervals, p covariates; 4-level exposure 0:3, shift +1)
make_survival_panel <- function(n = 5000L, p = 40L, tau = 4L, seed = 9103L) {
  set.seed(seed)
  w_mat <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(w_mat) <- sprintf("W%d", seq_len(p))
  df <- as.data.frame(w_mat)
  df$id <- sprintf("s%06d", seq_len(n))

  at_risk <- rep(TRUE, n)
  ev <- rep(0L, n)
  pa <- rep(1L, n)
  pl <- w_mat[, 1]
  for (t in seq_len(tau)) {
    if (t > 1L) {
      lt <- ifelse(at_risk, 0.35 * pl - 0.18 * (pa - 1.5) + rnorm(n, 0, 0.70), NA_real_)
      df[[paste0("L", t)]] <- lt
      pl <- ifelse(at_risk, lt, pl)
    }
    at <- ifelse(at_risk, rbinom(n, 3L, expit(-0.20 + 0.35 * pl + 0.20 * w_mat[, 2])), NA_integer_)
    df[[paste0("A", t)]] <- at
    pa <- ifelse(at_risk, at, pa)
    rn <- ifelse(at_risk, rbinom(n, 1L, expit(2.50 - 0.25 * pl)), NA_integer_)
    df[[paste0("R", t + 1L)]] <- rn
    obs <- at_risk & (rn == 1L)
    ny <- obs & (runif(n) < expit(-2.30 + 0.35 * pl - 0.28 * pa + 0.15 * t))
    ev[ny] <- 1L
    df[[paste0("Y", t)]] <- ifelse(obs | ev == 1L, ev, NA_integer_)
    at_risk <- obs & (ev == 0L)
  }
  list(
    data = df,
    baseline = sprintf("W%d", seq_len(p)),
    time_varying = as.list(paste0("L", 2:tau)),
    exposures = paste0("A", seq_len(tau)),
    censoring = paste0("R", 2:(tau + 1L)),
    events = paste0("Y", seq_len(tau))
  )
}

# 4. Stacked / nested target-trial clustered panel (n_clusters x n_trials rows, p covariates)
make_nested_cluster_panel <- function(n_clusters = 1000L, n_trials = 4L, p = 50L, seed = 9104L) {
  set.seed(seed)
  n <- n_clusters * n_trials
  cluster_idx <- rep(seq_len(n_clusters), each = n_trials)
  trial_idx <- rep(seq_len(n_trials), times = n_clusters)

  u_cluster <- rnorm(n_clusters, 0, 0.55)[cluster_idx]
  w_mat <- matrix(rnorm(n * p), nrow = n, ncol = p)
  w_mat[, 1] <- 0.65 * u_cluster + 0.75 * w_mat[, 1]
  colnames(w_mat) <- sprintf("W%d", seq_len(p))
  df <- as.data.frame(w_mat)
  df$person_id <- sprintf("cl%04d", cluster_idx)
  df$trial_id <- trial_idx
  df$row_id <- sprintf("cl%04d_t%d", cluster_idx, trial_idx)

  eta1 <- -0.20 + 0.38 * w_mat[, 1] - 0.28 * w_mat[, 2] + 0.12 * (trial_idx - 2.5)
  df$A1 <- rbinom(n, 3L, expit(eta1))
  df$R2 <- rbinom(n, 1L, expit(2.25 - 0.22 * w_mat[, 1]))
  l2 <- 0.32 * w_mat[, 1] + 0.22 * (df$A1 - 1.5) + 0.25 * u_cluster + rnorm(n, 0, 0.70)
  df$L2 <- ifelse(df$R2 == 1L, l2, NA_real_)
  eta2 <- -0.10 + 0.30 * l2 + 0.20 * (df$A1 - 1.5) - 0.18 * w_mat[, 2]
  df$A2 <- ifelse(df$R2 == 1L, rbinom(n, 3L, expit(eta2)), NA_integer_)
  df$R3 <- ifelse(df$R2 == 1L, rbinom(n, 1L, expit(2.15 - 0.18 * l2)), 0L)

  a2s <- ifelse(df$R2 == 1L, df$A2, 1.5)
  mu <- 0.38 * w_mat[, 1] - 0.25 * w_mat[, 2] + 0.30 * l2 + 0.30 * u_cluster +
    (0.24 + 0.10 * sin(w_mat[, 1])) * ((df$A1 + a2s) / 2 - 1.5)
  df$Y1 <- ifelse(df$R2 == 1L & df$R3 == 1L, mu + rnorm(n, 0, 0.75), NA_real_)
  list(data = df, baseline = sprintf("W%d", seq_len(p)), time_varying = "L2")
}
