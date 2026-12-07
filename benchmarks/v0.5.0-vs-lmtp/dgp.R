# Strictly synthetic two-wave nonlinear DGPs for Experiment 049
# Part A: exact analytically enumerated nonlinear confounding (continuous + binary)
# Part B: realistic high-dimensional longitudinal scaling panels (p = 50, M outcomes)

baseline_049a <- paste0("W", 1:5)
outcomes_049a <- c("zscore_continuous", "binary_rr")
support_049a <- list(
  W1 = c(-1, -0.3, 0.3, 1),
  W2 = c(-1, 1),
  W3 = c(-0.8, 0, 0.8),
  W4 = c(-1, 1),
  W5 = 0:1
)
cuts_049a <- c(-2.2, -1.35, -0.55, 0.15, 0.95, 1.85)
weights_049a <- function(w) ifelse(w$W5 == 1L, 1.30, 0.80)

index1_049a <- function(w) {
  0.85 * w$W1 * w$W2 + 0.85 * (w$W3 > 0.4) + 0.70 * w$W1^2 - 0.32 * w$W4 + 0.28 * w$W5 - 0.65
}
prob_l2_049a <- function(w, a1) {
  plogis(-0.2 + 0.42 * (a1 - 4) + 0.65 * w$W1 * w$W2 + 0.55 * (w$W3 > 0.4) + 0.28 * w$W4)
}
index2_049a <- function(w, a1, l2) {
  0.25 * (a1 - 4) + 0.95 * l2 + 0.55 * w$W1 * w$W2 + 0.32 * (a1 - 4) * sign(w$W1) + 0.42 * w$W5
}
mean_raw_049a <- function(w, a1, l2, a2) {
  0.8 * w$W1 * w$W2 + 0.80 * (w$W3 > 0.4) + 0.75 * w$W1^2 + 0.22 * w$W4 +
    0.28 * w$W5 + 0.6 * l2 + 0.14 * (a1 - 4) + 0.20 * (a2 - 4) +
    0.22 * (a1 - 4) * sign(w$W1) + 0.24 * (a2 - 4) * sign(l2) + 0.38 * (a2 >= 5) * w$W5
}
weight_noise_049a <- 1.35
raise_049a <- function(a) pmin(a + 1L, 7L)

ordinal_049a <- function(index, u) {
  findInterval(index + qlogis(u), cuts_049a) + 1L
}
mass_049a <- function(a, index) {
  cuts <- c(-Inf, cuts_049a, Inf)
  plogis(cuts[a + 1L] - index) - plogis(cuts[a] - index)
}

history_law_049a <- function(shift = FALSE) {
  w <- expand.grid(support_049a)
  rows <- list()
  weight <- weights_049a(w) / sum(weights_049a(w))
  for (draw1 in 1:7) {
    a1 <- if (shift) raise_049a(draw1) else draw1
    p1 <- mass_049a(draw1, index1_049a(w))
    for (l2 in c(-1, 1)) {
      pl <- prob_l2_049a(w, a1)
      if (l2 == -1) pl <- 1 - pl
      for (draw2 in 1:7) {
        a2 <- if (shift) raise_049a(draw2) else draw2
        p <- weight * p1 * pl * mass_049a(draw2, index2_049a(w, a1, l2))
        mu <- mean_raw_049a(w, a1, l2, a2)
        rows[[length(rows) + 1L]] <- data.frame(p = p, mu = mu)
      }
    }
  }
  law <- do.call(rbind, rows)
  stopifnot(abs(sum(law$p) - 1) < 1e-13)
  law
}

natural_law_049a <- history_law_049a(FALSE)
risk_intercept_049a <- uniroot(function(b) {
  sum(natural_law_049a$p * plogis(b + 0.59 * natural_law_049a$mu)) - 0.35
}, c(-10, 10), tol = 1e-13)$root
risk_049a <- function(mu) plogis(risk_intercept_049a + 0.59 * mu)

moments_049a <- function(shift = FALSE) {
  law <- if (shift) history_law_049a(TRUE) else natural_law_049a
  with(law, c(
    raw = sum(p * mu),
    raw2 = sum(p * (mu^2 + weight_noise_049a^2 / 3)),
    risk = sum(p * risk_049a(mu))
  ))
}

truth_049a <- function() {
  m0 <- moments_049a(FALSE)
  m1 <- moments_049a(TRUE)
  sd0 <- sqrt(m0["raw2"] - m0["raw"]^2)
  z_diff <- unname((m1["raw"] - m0["raw"]) / sd0)
  rd <- unname(m1["risk"] - m0["risk"])
  rr <- unname(m1["risk"] / m0["risk"])
  data.frame(
    outcome = c("zscore_continuous", "binary_rr", "binary_rr", "binary_rr"),
    estimand = c("difference", "difference", "risk_ratio", "log_risk_ratio"),
    natural = c(0.0, unname(m0["risk"]), unname(m0["risk"]), unname(m0["risk"])),
    shifted = c(z_diff, unname(m1["risk"]), unname(m1["risk"]), unname(m1["risk"])),
    truth = c(z_diff, rd, rr, log(rr)),
    stringsAsFactors = FALSE
  )
}

make_cohort_049a <- function(rep_id, n = 2000L) {
  set.seed(49000000L + as.integer(rep_id), "Mersenne-Twister", "Inversion", "Rejection")
  w <- as.data.frame(lapply(support_049a, function(x) x[1L + floor(runif(n) * length(x))]))
  u1 <- runif(n); ul <- runif(n); u2 <- runif(n)
  ur2 <- runif(n); ur3 <- runif(n); uy <- runif(n); ub <- runif(n)
  a1 <- ordinal_049a(index1_049a(w), u1)
  l2 <- ifelse(ul < prob_l2_049a(w, a1), 1, -1)
  a2 <- ordinal_049a(index2_049a(w, a1, l2), u2)
  mu <- mean_raw_049a(w, a1, l2, a2)
  risk <- risk_049a(mu)
  r2 <- as.integer(ur2 < plogis(1.55 - 0.47 * w$W1 * w$W2 - 0.25 * (a1 < 3) - 0.25 * w$W5))
  r3 <- as.integer(r2 == 1L & ur3 < plogis(1.50 - 0.45 * l2 - 0.36 * (a2 >= 6) + 0.24 * w$W4))
  m0 <- moments_049a(FALSE)
  sd0 <- sqrt(m0["raw2"] - m0["raw"]^2)
  z <- (mu + weight_noise_049a * (2 * uy - 1) - m0["raw"]) / sd0
  d <- data.frame(
    id = paste0("p", seq_len(n)),
    w,
    weight = weights_049a(w),
    A1 = as.integer(a1),
    R2 = r2,
    L2 = l2,
    A2 = as.integer(a2),
    R3 = r3,
    zscore_continuous = as.numeric(z),
    binary_rr = as.integer(ub < risk),
    stringsAsFactors = FALSE
  )
  d[r2 == 0L, c("L2", "A2")] <- NA
  d[r3 == 0L, outcomes_049a] <- NA
  d
}

make_scaling_panel_049b <- function(n, m_outcomes, p_base = 40L, p_tv = 10L, seed = 4901L) {
  set.seed(as.integer(seed), "Mersenne-Twister", "Inversion", "Rejection")
  w_mat <- matrix(rnorm(n * p_base), nrow = n, ncol = p_base)
  colnames(w_mat) <- paste0("W", seq_len(p_base))
  w_bin <- as.integer(w_mat[, 1L] > 0)
  wt <- ifelse(w_bin == 1L, 1.25, 0.80)
  idx1 <- 0.45 * w_mat[, 1L] - 0.35 * w_mat[, 2L] + 0.30 * w_mat[, 1L] * w_mat[, 3L] +
    0.25 * (w_mat[, 4L] > 0.5)
  a1 <- findInterval(idx1 + qlogis(runif(n)), cuts_049a) + 1L
  r2 <- as.integer(runif(n) < plogis(1.70 - 0.25 * w_mat[, 1L] - 0.20 * (a1 < 3)))
  l_mat <- matrix(rnorm(n * p_tv), nrow = n, ncol = p_tv)
  l_mat[, 1L] <- l_mat[, 1L] + 0.30 * (a1 - 4) + 0.35 * w_mat[, 1L]
  l_mat[, 2L] <- l_mat[, 2L] - 0.25 * (a1 - 4) + 0.30 * w_mat[, 2L]
  colnames(l_mat) <- paste0("L2_", seq_len(p_tv))
  idx2 <- 0.35 * (a1 - 4) + 0.45 * l_mat[, 1L] - 0.25 * l_mat[, 2L] + 0.25 * w_mat[, 1L] * w_mat[, 2L]
  a2 <- findInterval(idx2 + qlogis(runif(n)), cuts_049a) + 1L
  r3 <- as.integer(r2 == 1L & runif(n) < plogis(1.65 - 0.25 * l_mat[, 1L] - 0.20 * (a2 >= 6)))
  y_mat <- matrix(NA_real_, nrow = n, ncol = m_outcomes)
  colnames(y_mat) <- paste0("Y", seq_len(m_outcomes))
  for (j in seq_len(m_outcomes)) {
    slope <- 0.08 + 0.015 * ((j - 1L) %% 5L)
    k1 <- 1L + ((j - 1L) %% p_base)
    k2 <- 1L + ((j + 2L) %% p_base)
    y_j <- 0.35 * w_mat[, k1] - 0.25 * w_mat[, k2] + 0.30 * l_mat[, 1L] +
      slope * (a1 - 4) + (slope + 0.05) * (a2 - 4) +
      0.15 * w_mat[, 1L] * (a2 >= 5) + rnorm(n, sd = 0.85)
    y_mat[, j] <- as.numeric(scale(y_j))
  }
  d <- cbind(
    data.frame(id = paste0("p", seq_len(n)), weight = wt, W_bin = w_bin, stringsAsFactors = FALSE),
    as.data.frame(w_mat),
    data.frame(A1 = as.integer(a1), R2 = r2),
    as.data.frame(l_mat),
    data.frame(A2 = as.integer(a2), R3 = r3),
    as.data.frame(y_mat)
  )
  d[r2 == 0L, c(colnames(l_mat), "A2")] <- NA
  d[r3 == 0L, colnames(y_mat)] <- NA
  list(
    data = d,
    baseline = c("W_bin", colnames(w_mat)),
    time_varying = colnames(l_mat),
    outcomes = colnames(y_mat),
    weight_dependencies = "W_bin"
  )
}
