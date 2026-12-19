#!/usr/bin/env Rscript
# Generate clarifying tutorial and diagnostic figures for the margot-rs Quarto site.
# All datasets are strictly synthetic with fixed seeds. Requires margotrs >= 0.9.0,
# ggplot2, patchwork, scales, and a compiled margot-rs 0.9.0 executable (via MARGOT_RS_BIN).

suppressPackageStartupMessages({
  library(margotrs)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(name, default = NULL) {
  key <- paste0("--", name)
  idx <- match(key, args)
  if (is.na(idx) || idx == length(args)) return(default)
  args[[idx + 1L]]
}

out_dir <- get_opt("out-dir", file.path("site", "assets"))
summary_path <- get_opt("summary-out", "")
threads <- as.integer(get_opt("threads", "8"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

ver <- margotrs_version()
cat(sprintf("Generating site figures with margotrs %s / engine %s (%d threads)\n",
            ver$package_version, ver$engine_version, threads))

summary_lines <- character()
add_summary <- function(...) {
  txt <- paste0(...)
  cat(txt, "\n")
  summary_lines <<- c(summary_lines, txt)
}

# Minimal monochrome Tufte publication theme (zero gridlines, open axes, opaque greys)
theme_margot <- function(base_size = 11) {
  theme_classic(base_size = base_size) +
    theme(
      panel.grid = element_blank(),
      axis.line = element_line(color = "#111111", linewidth = 0.45),
      axis.ticks = element_line(color = "#111111", linewidth = 0.45),
      axis.text = element_text(color = "#222222"),
      axis.title = element_text(color = "#111111"),
      plot.title = element_text(face = "bold", size = base_size + 1.2, hjust = 0, color = "#111111"),
      plot.subtitle = element_text(color = "#555555", size = base_size - 0.6, hjust = 0),
      plot.caption = element_text(color = "#555555", size = base_size - 1.5, hjust = 0),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.background = element_blank(),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = base_size, color = "#111111"),
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA)
    )
}

col_nat <- "#888888"
col_shift <- "#111111"
col_alt <- "#BDBDBD"
col_warn <- "#444444"
col_ok <- "#111111"
fill_nat <- "#FFFFFF"
fill_shift <- "#333333"
fill_warn <- "#CCCCCC"

# ---------------------------------------------------------------------------
# Shared synthetic 3-wave cohort used across index.qmd and r-workflow.qmd
# ---------------------------------------------------------------------------
simulate_lmtp_cohort <- function(n = 1200L, seed = 2026L) {
  set.seed(seed)
  expit <- function(z) 1 / (1 + exp(-z))

  w1 <- rnorm(n)
  w2 <- rbinom(n, 1L, 0.45)
  wt <- exp(0.15 * pmin(pmax(w1, -2), 2))
  cluster_id <- sprintf("c%03d", rep(seq_len(n / 4L), each = 4L))

  a1 <- rbinom(n, 3L, expit(0.0 + 0.35 * w1 + 0.20 * w2))
  r2 <- rbinom(n, 1L, expit(2.2 - 0.30 * w1 + 0.15 * a1))

  l2 <- ifelse(r2 == 1L, 0.35 * w1 + 0.25 * (a1 - 1.5) + rnorm(n, 0, 0.7), NA_real_)
  l2_s <- ifelse(r2 == 1L, l2, 0.0)
  a2 <- ifelse(r2 == 1L, rbinom(n, 3L, expit(0.0 + 0.30 * l2_s + 0.20 * (a1 - 1.5))), NA_integer_)
  a2_s <- ifelse(r2 == 1L, a2, 0L)
  r3 <- ifelse(r2 == 1L, rbinom(n, 1L, expit(2.1 - 0.25 * l2_s + 0.10 * a2_s)), 0L)

  l3 <- ifelse(r3 == 1L, 0.30 * l2_s + 0.25 * (a2_s - 1.5) + rnorm(n, 0, 0.7), NA_real_)
  l3_s <- ifelse(r3 == 1L, l3, 0.0)
  a3 <- ifelse(r3 == 1L, rbinom(n, 3L, expit(0.0 + 0.30 * l3_s + 0.20 * (a2_s - 1.5))), NA_integer_)
  a3_s <- ifelse(r3 == 1L, a3, 0L)
  r4 <- ifelse(r3 == 1L, rbinom(n, 1L, expit(2.0 - 0.25 * l3_s + 0.10 * a3_s)), 0L)
  dose <- (a1 + a2_s + a3_s) / 3
  y_cont <- ifelse(
    r4 == 1L,
    0.35 * w1 + 0.25 * w2 + 0.30 * l3_s + 0.45 * dose + 0.12 * sin(w1) * dose + rnorm(n, 0, 0.75),
    NA_real_
  )
  y_bin <- ifelse(
    r4 == 1L,
    rbinom(n, 1L, expit(-1.2 + 0.35 * w1 + 0.25 * l3_s + 0.40 * dose)),
    NA_integer_
  )

  data.frame(
    pid = sprintf("p%04d", seq_len(n)),
    cluster_id = cluster_id,
    wt = wt,
    w1 = w1,
    w2 = w2,
    a1 = a1, r2 = r2,
    l2 = l2, a2 = a2, r3 = r3,
    l3 = l3, a3 = a3, r4 = r4,
    y_cont = y_cont,
    y_bin = y_bin,
    stringsAsFactors = FALSE
  )
}

cohort_df <- simulate_lmtp_cohort(n = 1200L, seed = 2026L)

# ---------------------------------------------------------------------------
# Figure 1: fig_policy_shifts.png — What a modified treatment policy does
# ---------------------------------------------------------------------------
obs_a1 <- cohort_df$a1
shift_a1 <- pmin(obs_a1 + 1L, 3L)

disc_df <- rbind(
  data.frame(level = 0:3, prop = as.numeric(table(factor(obs_a1, levels = 0:3))) / length(obs_a1),
             regime = "Observed (natural course)"),
  data.frame(level = 0:3, prop = as.numeric(table(factor(shift_a1, levels = 0:3))) / length(shift_a1),
             regime = "Shifted: shift(+1), clamped at 3")
)
disc_df$regime <- factor(disc_df$regime, levels = c("Observed (natural course)", "Shifted: shift(+1), clamped at 3"))

p_disc <- ggplot(disc_df, aes(x = factor(level), y = prop, fill = regime)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65, color = "#111111", linewidth = 0.35) +
  geom_text(
    aes(label = sprintf("%.0f%%", 100 * prop)),
    position = position_dodge(width = 0.72),
    vjust = -0.4, size = 3.1, color = "#111111"
  ) +
  annotate("segment", x = 1.0, xend = 1.9, y = 0.49, yend = 0.49,
           arrow = arrow(length = unit(0.15, "cm")), color = "#111111", linewidth = 0.6) +
  annotate("segment", x = 2.0, xend = 2.9, y = 0.49, yend = 0.49,
           arrow = arrow(length = unit(0.15, "cm")), color = "#111111", linewidth = 0.6) +
  annotate("segment", x = 3.0, xend = 3.9, y = 0.49, yend = 0.49,
           arrow = arrow(length = unit(0.15, "cm")), color = "#111111", linewidth = 0.6) +
  annotate("text", x = 2.45, y = 0.53, label = "0 -> 1, 1 -> 2, 2 -> 3  (shift +1)",
           size = 3.0, fontface = "bold", color = "#111111") +
  annotate("text", x = 4.0, y = 0.605, label = "3 -> 3 (clamped)",
           size = 2.9, color = "#444444", fontface = "italic") +
  scale_fill_manual(values = c("Observed (natural course)" = fill_nat,
                               "Shifted: shift(+1), clamped at 3" = fill_shift)) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.64), expand = c(0, 0)) +
  labs(
    title = "A. Discrete policy: shift(+1)",
    subtitle = "Wave 1 exposure (0..3, N = 1,200); level 3 stays at 3",
    x = "Exposure level (A1)",
    y = "Share of participants",
    fill = NULL
  ) +
  theme_margot()

# Continuous boundary = "keep" vs "clamp"
set.seed(2026L)
x_cont <- pmin(pmax(rnorm(4000L, mean = 2.8, sd = 1.05), 0), 5)
x_keep <- ifelse(x_cont + 0.5 <= 5, x_cont + 0.5, x_cont)
frac_boundary <- mean(x_cont + 0.5 > 5)

cont_plot_df <- rbind(
  data.frame(x = x_cont, regime = "Observed exposure"),
  data.frame(x = x_keep, regime = 'shift_continuous(+0.5, boundary = "keep")')
)
cont_plot_df$regime <- factor(
  cont_plot_df$regime,
  levels = c("Observed exposure", 'shift_continuous(+0.5, boundary = "keep")')
)

p_cont <- ggplot(cont_plot_df, aes(x = x, color = regime, linetype = regime)) +
  annotate("rect", xmin = 4.5, xmax = 5.0, ymin = 0, ymax = Inf, fill = "#EBEBEB") +
  geom_density(linewidth = 0.9, bounds = c(0, 5), fill = NA) +
  geom_vline(xintercept = 4.5, linetype = "dotted", color = "#555555", linewidth = 0.75) +
  annotate("text", x = 0.12, y = 0.48, hjust = 0, vjust = 1, size = 2.85, color = "#333333",
           label = sprintf("Boundary zone [4.5, 5.0] (%.1f%%)\nkeep: retains natural value\nclamp: piles mass at x = 5", 100 * frac_boundary)) +
  scale_color_manual(values = c("Observed exposure" = "#666666",
                                'shift_continuous(+0.5, boundary = "keep")' = "#111111")) +
  scale_linetype_manual(values = c("Observed exposure" = "dashed",
                                   'shift_continuous(+0.5, boundary = "keep")' = "solid")) +
  scale_x_continuous(limits = c(0, 5), breaks = 0:5) +
  scale_y_continuous(limits = c(0, 0.52), expand = c(0, 0)) +
  labs(
    title = 'B. Continuous policy: boundary = "keep"',
    subtitle = "Shift +0.5 on [0, 5]; avoids a singular point mass at 5",
    x = "Continuous exposure (A)",
    y = "Density",
    color = NULL, linetype = NULL
  ) +
  theme_margot()

fig_pol <- (p_disc | p_cont) +
  plot_annotation(
    title = "What a modified treatment policy does to the exposure distribution",
    subtitle = "Modified policies shift each participant's natural exposure inside observed support rather than forcing everyone to one fixed level",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.0, color = "#111111"),
      plot.subtitle = element_text(color = "#555555", size = 10.0),
      plot.background = element_rect(fill = "white", color = NA)
    )
  )
ggsave(file.path(out_dir, "fig_policy_shifts.png"), fig_pol, width = 10.8, height = 4.8, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# Run quickstart & workflow positivity + paired fits on cohort_df
# ---------------------------------------------------------------------------
work <- tempfile("margot-site-figs-")
dir.create(work, recursive = TRUE)

spec_3w <- margotrs_lmtp_spec(
  data = cohort_df[, setdiff(names(cohort_df), c("y_cont", "y_bin"))],
  id = "pid",
  exposures = c("a1", "a2", "a3"),
  exposure_domain = 0:3,
  baseline = c("w1", "w2"),
  time_varying = list("l2", "l3"),
  censoring = c("r2", "r3"),
  weight = "wt",
  weight_mechanism = "known_baseline_rule",
  weight_dependencies = "w1",
  cluster = "cluster_id"
)
outcomes_df <- cohort_df[, c("pid", "y_cont", "y_bin")]

learners_xbart <- margotrs_lmtp_learners(
  preset = "five_fam_xbart",
  exposure_preset = "exposure_nonlinear",
  observation_preset = "observation_nonlinear"
)
law_store <- file.path(work, "law_store")

pos_policies <- list(
  shift_up = margotrs_lmtp_policy_shift(1L),
  shift_up2 = margotrs_lmtp_policy_shift(2L)
)

pos_fit <- margotrs_lmtp_positivity(
  spec = spec_3w,
  policies = pos_policies,
  learners = learners_xbart,
  folds = 5L,
  inner_folds = 3L,
  trim = 0.999,
  trim_scope = "per_occasion_positive",
  final_mask = "r4",
  seed = 2026L,
  threads = threads,
  out_dir = file.path(work, "positivity"),
  law_store_dir = law_store,
  allow_in_repo = TRUE
)

add_summary("=== QUICKSTART / WORKFLOW POSITIVITY ===")
add_summary(paste(capture.output(print(pos_fit)), collapse = "\n"))
add_summary(paste(capture.output(print(
  pos_fit$policies[, c("policy_name", "paired_sqrt_d2_sum", "paired_top_1pct_d2_share",
                       "paired_max_unit_d2_share", "paired_n_var")]
)), collapse = "\n"))

# Paired fit for Quick Start (five_fam_xbart)
paired_fit <- margotrs_lmtp_paired(
  spec = spec_3w,
  outcomes = c("y_cont", "y_bin"),
  outcome_kinds = c(y_cont = "continuous", y_bin = "binary"),
  policies = list(shift_up = margotrs_lmtp_policy_shift(1L)),
  outcome_data = outcomes_df,
  final_masks = "r4",
  learners = learners_xbart,
  folds = 5L,
  inner_folds = 3L,
  trim = 0.999,
  trim_scope = "per_occasion_positive",
  report_detail = "eif",
  seed = 2026L,
  threads = threads,
  out_dir = file.path(work, "paired"),
  law_store_dir = law_store,
  allow_in_repo = TRUE
)

add_summary("\n=== QUICKSTART PAIRED EFFECTS & CONTRASTS ===")
eff_tab <- margotrs_effects(paired_fit)
ctr_tab <- margotrs_contrast(paired_fit, scale = "difference")
add_summary(paste(capture.output(print(
  eff_tab[, intersect(c("outcome", "policy", "estimand", "estimate", "std_error", "ci_low", "ci_high", "interval_status"), names(eff_tab))]
)), collapse = "\n"))
add_summary(paste(capture.output(print(
  ctr_tab[, intersect(c("outcome", "policy", "estimate", "std_error", "ci_low", "ci_high", "p_value", "interval_status"), names(ctr_tab))]
)), collapse = "\n"))
add_summary("\n=== DIAGNOSTICS SUMMARY ===")
diag_paired <- margotrs_diagnostics(paired_fit)
add_summary(paste(capture.output(print(
  diag_paired$summary[, intersect(c("policy", "outcome", "status", "degraded_exposure_laws", "degraded_nuisance_laws",
                                    "failed_candidate_count", "combiner_fallback_count",
                                    "max_fraction_positive_above_cap", "top_1pct_contrast_variance_share",
                                    "contrast_n_var"), names(diag_paired$summary))]
)), collapse = "\n"))

# ---------------------------------------------------------------------------
# Figure 2: fig_positivity_audit.png — Reading an outcome-free positivity audit
# ---------------------------------------------------------------------------
exp_lvl <- pos_fit$diagnostics$exposure_levels
sup_pos <- pos_fit$diagnostics$support
pol_tab <- pos_fit$policies

# Panel A: Observed vs policy-implied marginal prevalence across occasions for shift_up vs shift_up2
lvl_cols <- names(exp_lvl)
cat("exposure_levels cols:", paste(lvl_cols, collapse = ", "), "\n")
cat("support cols:", paste(names(sup_pos), collapse = ", "), "\n")
cat("policies cols:", paste(names(pol_tab), collapse = ", "), "\n")

obs_col <- "observed_weighted_prevalence"
imp_col <- "implied_shifted_prevalence"

exp_sub <- exp_lvl[exp_lvl$policy_name %in% c("shift_up", "shift_up2") & !is.na(exp_lvl$policy_name), , drop = FALSE]
obs_sub <- unique(exp_sub[, c("occasion", "level", obs_col)])
obs_sub$regime <- "Observed"
names(obs_sub) <- c("occasion", "level", "share", "regime")
imp_sub <- exp_sub[, c("occasion", "level", imp_col, "policy_name")]
names(imp_sub) <- c("occasion", "level", "share", "regime")
imp_sub$regime <- ifelse(imp_sub$regime == "shift_up", "shift(+1) [moderate]", "shift(+2) [aggressive]")
prev_df <- rbind(obs_sub, imp_sub)
prev_df <- prev_df[!is.na(prev_df$share), , drop = FALSE]
prev_df$occasion_lab <- factor(paste0("Wave ", prev_df$occasion), levels = paste0("Wave ", 1:3))
prev_df$regime <- factor(prev_df$regime, levels = c("Observed", "shift(+1) [moderate]", "shift(+2) [aggressive]"))

p_pos_a <- ggplot(prev_df, aes(x = factor(level), y = share, fill = regime)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72, color = "#111111", linewidth = 0.3) +
  facet_wrap(~ occasion_lab, nrow = 1) +
  scale_fill_manual(values = c("Observed" = "#FFFFFF",
                               "shift(+1) [moderate]" = "#999999",
                               "shift(+2) [aggressive]" = "#222222")) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.02), expand = c(0, 0)) +
  labs(
    title = "A. Observed vs policy-implied exposure prevalence by wave",
    subtitle = "shift(+2) pushes ~88% of participants onto level 3, where observed prevalence is ~16%",
    x = "Exposure level",
    y = "Weighted share of cohort",
    fill = NULL
  ) +
  theme_margot()

# Panel B: Effective sample size and paired contrast leverage from pos_fit$policies
idx_pol <- match(c("shift_up", "shift_up2"), pol_tab$policy_name)
ess_metrics <- data.frame(
  policy = rep(c("shift(+1)\n[moderate]", "shift(+2)\n[aggressive]"), times = 3L),
  metric = factor(rep(c("Preview capped\narm ESS", "Paired contrast\neffective N (n_var)", "Top 1% contrast\nweight share (%)"), each = 2L),
                  levels = c("Preview capped\narm ESS", "Paired contrast\neffective N (n_var)", "Top 1% contrast\nweight share (%)")),
  value = c(
    as.numeric(pol_tab$capped_ess[idx_pol]),
    as.numeric(pol_tab$paired_n_var[idx_pol]),
    100 * as.numeric(pol_tab$paired_top_1pct_d2_share[idx_pol])
  ),
  stringsAsFactors = FALSE
)
ess_metrics$policy <- factor(ess_metrics$policy, levels = c("shift(+1)\n[moderate]", "shift(+2)\n[aggressive]"))
ess_metrics$lab <- ifelse(grepl("%", ess_metrics$metric),
                          sprintf("%.1f%%", ess_metrics$value),
                          sprintf("%.0f", ess_metrics$value))

p_pos_b <- ggplot(ess_metrics, aes(x = policy, y = value, fill = policy)) +
  geom_col(width = 0.52, color = "#111111", linewidth = 0.35) +
  geom_text(aes(label = lab), vjust = -0.35, size = 3.2, fontface = "bold", color = "#111111") +
  facet_wrap(~ metric, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = c("shift(+1)\n[moderate]" = "#D9D9D9",
                               "shift(+2)\n[aggressive]" = "#222222")) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.20))) +
  labs(
    title = "B. Outcome-free effective sample size and paired contrast leverage (N = 1,200)",
    subtitle = "Aggressive shift(+2) collapses effective sample size and concentrates contrast variance in a handful of participants",
    x = NULL,
    y = NULL,
    fill = NULL
  ) +
  theme_margot() +
  theme(legend.position = "none")

fig_pos <- (p_pos_a / p_pos_b) +
  plot_layout(heights = c(1.05, 1.0)) +
  plot_annotation(
    title = "Reading an outcome-free positivity audit before inspecting outcomes",
    subtitle = "3-wave synthetic cohort (N = 1,200, 300 clusters, final_mask = \"r4\", five_fam_xbart); marginal prevalence is necessary but not sufficient for conditional support",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.0, color = "#111111"),
      plot.subtitle = element_text(color = "#555555", size = 10.0),
      plot.background = element_rect(fill = "white", color = NA)
    )
  )
ggsave(file.path(out_dir, "fig_positivity_audit.png"), fig_pos, width = 10.8, height = 7.4, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# Figures 3 & 4: Survival (single-event and competing risks) from survival.qmd
# ---------------------------------------------------------------------------
simulate_survival_cohort <- function(n = 600L, seed = 2026L, include_competing = FALSE) {
  set.seed(seed)
  expit <- function(z) 1 / (1 + exp(-z))

  w1 <- rnorm(n)
  w2 <- rbinom(n, 1L, 0.45)
  wt <- exp(0.15 * pmin(pmax(w1, -2), 2))
  cluster_id <- sprintf("c%03d", rep(seq_len(n / 4L), each = 4L))

  df <- data.frame(
    pid = sprintf("p%04d", seq_len(n)),
    cluster_id = cluster_id,
    wt = wt, w1 = w1, w2 = w2,
    stringsAsFactors = FALSE
  )

  at_risk <- rep(TRUE, n)
  ev_ever <- rep(0L, n)
  cp_ever <- rep(0L, n)
  prev_a <- rep(1L, n)
  prev_l <- w1

  for (t in 1:4) {
    if (t > 1L) {
      lt <- ifelse(at_risk, 0.35 * prev_l - 0.25 * (prev_a - 1.5) + rnorm(n, 0, 0.7), NA_real_)
      df[[paste0("l", t)]] <- lt
      prev_l <- ifelse(at_risk, lt, prev_l)
    }

    p_high <- expit(-0.2 + 0.45 * prev_l + 0.3 * w2)
    at <- ifelse(at_risk, rbinom(n, 3L, p_high), NA_integer_)
    df[[paste0("a", t)]] <- at
    prev_a <- ifelse(at_risk, at, prev_a)

    p_obs <- expit(2.2 - 0.35 * prev_l + 0.15 * prev_a)
    r_next <- ifelse(at_risk, rbinom(n, 1L, p_obs), NA_integer_)
    df[[paste0("r", t + 1L)]] <- r_next

    obs_risk <- at_risk & (r_next == 1L)
    h_y <- expit(-2.3 + 0.45 * prev_l - 0.35 * prev_a + 0.15 * t)

    if (include_competing) {
      h_d <- expit(-2.7 - 0.25 * prev_l + 0.20 * w2 + 0.10 * t)
      u <- runif(n)
      new_y <- obs_risk & (u < h_y)
      new_d <- obs_risk & !new_y & (u < h_y + h_d)
      ev_ever[new_y] <- 1L
      cp_ever[new_d] <- 1L
      df[[paste0("y", t)]] <- ifelse(obs_risk | ev_ever == 1L | cp_ever == 1L, ev_ever, NA_integer_)
      df[[paste0("d", t)]] <- ifelse(obs_risk | ev_ever == 1L | cp_ever == 1L, cp_ever, NA_integer_)
      at_risk <- obs_risk & (ev_ever == 0L) & (cp_ever == 0L)
    } else {
      new_y <- obs_risk & (runif(n) < h_y)
      ev_ever[new_y] <- 1L
      df[[paste0("y", t)]] <- ifelse(obs_risk | ev_ever == 1L, ev_ever, NA_integer_)
      at_risk <- obs_risk & (ev_ever == 0L)
    }
  }
  df
}

surv_df <- simulate_survival_cohort(n = 600L, seed = 2026L, include_competing = FALSE)
surv_spec <- margotrs_lmtp_survival_spec(
  data = surv_df, id = "pid",
  events = c("y1", "y2", "y3", "y4"),
  exposures = c("a1", "a2", "a3", "a4"),
  exposure_domain = 0:3,
  baseline = c("w1", "w2"),
  time_varying = list("l2", "l3", "l4"),
  censoring = c("r2", "r3", "r4", "r5"),
  weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = "w1",
  cluster = "cluster_id"
)
surv_fit <- margotrs_lmtp_survival(
  spec = surv_spec,
  policy = margotrs_lmtp_policy_shift(1L),
  horizons = 1:4,
  interval_widths = c(1, 1, 1, 1),
  monotone_projection = TRUE,
  learners = learners_xbart,
  folds = 5L, inner_folds = 3L,
  trim = 0.999, trim_scope = "per_occasion_positive",
  report_detail = "eif",
  seed = 2026L, threads = threads,
  out_dir = file.path(work, "surv_single"),
  allow_in_repo = TRUE
)

add_summary("\n=== SURVIVAL SINGLE-EVENT ===")
s_eff <- margotrs_effects(surv_fit, estimand = c("cumulative_incidence_shifted", "cumulative_incidence_reference"))
s_diff <- margotrs_contrast(surv_fit, scale = "difference")
add_summary(paste(capture.output(print(s_eff[, intersect(c("horizon", "estimand", "estimate", "projected", "std_error", "ci_low", "ci_high"), names(s_eff))])), collapse = "\n"))
add_summary(paste(capture.output(print(s_diff[, intersect(c("horizon", "estimate", "std_error", "ci_low", "ci_high"), names(s_diff))])), collapse = "\n"))
add_summary(paste(capture.output(print(surv_fit$restricted_time)), collapse = "\n"))

# Build discrete-time step plot from F(0) = 0 with raw SDR pointwise CIs + hollow PAVA markers + right-endpoint RMTL shading
s_plot <- s_eff
s_plot$arm_lab <- ifelse(grepl("shifted", s_plot$estimand), "Shifted: shift(+1)", "Natural course (censoring prevented)")
s_plot$arm_lab <- factor(s_plot$arm_lab, levels = c("Natural course (censoring prevented)", "Shifted: shift(+1)"))
s_zero <- data.frame(
  horizon = c(0L, 0L),
  estimate = c(0, 0),
  projected = c(0, 0),
  ci_low = c(NA_real_, NA_real_),
  ci_high = c(NA_real_, NA_real_),
  arm_lab = factor(c("Natural course (censoring prevented)", "Shifted: shift(+1)"),
                   levels = c("Natural course (censoring prevented)", "Shifted: shift(+1)"))
)
s_curve <- rbind(
  s_zero,
  s_plot[, c("horizon", "estimate", "projected", "ci_low", "ci_high", "arm_lab")]
)
s_curve$h_dodge <- ifelse(s_curve$horizon == 0L, 0,
                          s_curve$horizon + ifelse(s_curve$arm_lab == "Shifted: shift(+1)", 0.06, -0.06))

# Right-endpoint RMTL rectangles for Shifted arm (shaded lightly to show sum_{h=1}^4 Delta_h F(h))
rmtl_rects <- s_plot[s_plot$arm_lab == "Shifted: shift(+1)", ]
rmtl_rects$xmin <- rmtl_rects$horizon - 1
rmtl_rects$xmax <- rmtl_rects$horizon

p_surv_a <- ggplot() +
  geom_rect(data = rmtl_rects, aes(xmin = xmin, xmax = xmax, ymin = 0, ymax = estimate),
            fill = "#EBEBEB", color = NA) +
  geom_step(data = s_curve, aes(x = horizon, y = estimate, color = arm_lab, linetype = arm_lab),
            direction = "hv", linewidth = 0.85) +
  geom_errorbar(data = s_curve[s_curve$horizon > 0L, ],
                aes(x = h_dodge, ymin = ci_low, ymax = ci_high, color = arm_lab),
                width = 0.12, linewidth = 0.65) +
  geom_point(data = s_curve[s_curve$horizon > 0L, ],
             aes(x = h_dodge, y = estimate, color = arm_lab, shape = arm_lab), size = 2.5) +
  geom_point(data = s_curve[s_curve$horizon > 0L, ],
             aes(x = h_dodge, y = projected, color = arm_lab),
             shape = 1, size = 4.1, stroke = 0.8, show.legend = FALSE) +
  annotate("text", x = 2.5, y = 0.035, size = 2.9, color = "#444444", fontface = "italic",
           label = "Shaded area = right-endpoint RMTL (shifted)") +
  scale_color_manual(values = c("Natural course (censoring prevented)" = "#666666",
                                "Shifted: shift(+1)" = "#111111")) +
  scale_linetype_manual(values = c("Natural course (censoring prevented)" = "dashed",
                                   "Shifted: shift(+1)" = "solid")) +
  scale_shape_manual(values = c("Natural course (censoring prevented)" = 17,
                                "Shifted: shift(+1)" = 16)) +
  scale_x_continuous(breaks = 0:4) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  coord_cartesian(ylim = c(-0.03, max(s_curve$ci_high, na.rm = TRUE) * 1.12)) +
  labs(
    title = "A. Discrete-time cumulative incidence F(h)",
    subtitle = "Bars: raw SDR 95% CIs; hollow rings: PAVA projection",
    x = "Follow-up horizon (h)",
    y = "Cumulative incidence F(h)",
    color = NULL, linetype = NULL, shape = NULL
  ) +
  theme_margot()

rmtl_diff <- surv_fit$restricted_time[surv_fit$restricted_time$summary == "rmtl_difference", ]
rmst_diff <- surv_fit$restricted_time[surv_fit$restricted_time$summary == "rmst_difference", ]
rt_note <- sprintf(
  "4-interval restricted time:\nRMTL diff: %+.2f [%+.2f, %+.2f]\nRMST diff: %+.2f [%+.2f, %+.2f]",
  rmtl_diff$estimate, rmtl_diff$ci_low, rmtl_diff$ci_high,
  rmst_diff$estimate, rmst_diff$ci_low, rmst_diff$ci_high
)

p_surv_b <- ggplot(s_diff, aes(x = horizon, y = estimate)) +
  geom_hline(yintercept = 0, linetype = "solid", color = "#888888", linewidth = 0.5) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.14, color = "#111111", linewidth = 0.75) +
  geom_point(color = "#111111", size = 2.6) +
  geom_text(aes(label = sprintf("%+.1f pp", 100 * estimate)),
            nudge_x = 0.14, hjust = 0, size = 2.9, color = "#111111") +
  annotate("text", x = 0.72, y = -0.34, hjust = 0, vjust = 0,
           label = rt_note, size = 2.85, color = "#333333") +
  scale_x_continuous(breaks = 1:4, limits = c(0.65, 4.75)) +
  scale_y_continuous(labels = function(x) sprintf("%+.0f pp", 100 * x)) +
  coord_cartesian(ylim = c(-0.36, 0.05)) +
  labs(
    title = "B. Paired risk difference (shifted - natural)",
    subtitle = "Accounts for paired covariance across arms (pointwise 95% CIs)",
    x = "Follow-up horizon (h)",
    y = "Risk difference (percentage points)"
  ) +
  theme_margot()

fig_surv1 <- (p_surv_a | p_surv_b) +
  plot_annotation(
    title = "Single-event discrete-time survival LMTP output (N = 600, tau = 4, five_fam_xbart)",
    subtitle = "Natural course adjusts for informative interval censoring (differs from raw completer incidence)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.0, color = "#111111"),
      plot.subtitle = element_text(color = "#555555", size = 10.0),
      plot.background = element_rect(fill = "white", color = NA)
    )
  )
ggsave(file.path(out_dir, "fig_survival_single.png"), fig_surv1, width = 10.8, height = 5.0, dpi = 300, bg = "white")

# Competing risks fit
cr_df <- simulate_survival_cohort(n = 600L, seed = 2027L, include_competing = TRUE)
cr_spec <- margotrs_lmtp_survival_spec(
  data = cr_df, id = "pid",
  events = c("y1", "y2", "y3", "y4"),
  competing = c("d1", "d2", "d3", "d4"),
  exposures = c("a1", "a2", "a3", "a4"),
  exposure_domain = 0:3,
  baseline = c("w1", "w2"),
  time_varying = list("l2", "l3", "l4"),
  censoring = c("r2", "r3", "r4", "r5"),
  weight = "wt", weight_mechanism = "known_baseline_rule", weight_dependencies = "w1",
  cluster = "cluster_id"
)
cr_fit <- margotrs_lmtp_survival(
  spec = cr_spec,
  policy = margotrs_lmtp_policy_shift(1L),
  horizons = 1:4,
  learners = learners_xbart,
  folds = 5L, inner_folds = 3L,
  trim = 0.999, trim_scope = "per_occasion_positive",
  seed = 2027L, threads = threads,
  out_dir = file.path(work, "surv_competing"),
  allow_in_repo = TRUE
)

add_summary("\n=== SURVIVAL COMPETING RISKS ===")
cr_eff <- margotrs_effects(cr_fit, estimand = c("cumulative_incidence_shifted", "cumulative_incidence_reference"))
cr_diff <- margotrs_contrast(cr_fit, scale = "difference")
add_summary(paste(capture.output(print(cr_eff[, intersect(c("horizon", "estimand", "estimate", "projected", "std_error", "ci_low", "ci_high"), names(cr_eff))])), collapse = "\n"))
add_summary(paste(capture.output(print(cr_diff[, intersect(c("horizon", "estimate", "std_error", "ci_low", "ci_high"), names(cr_diff))])), collapse = "\n"))
add_summary(paste(capture.output(print(cr_fit$restricted_time)), collapse = "\n"))
cr_sup <- margotrs_diagnostics(cr_fit)$support
add_summary(paste(capture.output(print(cr_sup[cr_sup$arm == "shift", c("occasion", "at_risk_observed", "at_risk_censored", "unreached_censored", "absorbed_event", "absorbed_competing", "policy_zero", "positive")])), collapse = "\n"))

cr_plot <- cr_eff
cr_plot$arm_lab <- ifelse(grepl("shifted", cr_plot$estimand), "Shifted: shift(+1)", "Natural course (censoring prevented)")
cr_plot$arm_lab <- factor(cr_plot$arm_lab, levels = c("Natural course (censoring prevented)", "Shifted: shift(+1)"))
cr_zero <- data.frame(
  horizon = c(0L, 0L), estimate = c(0, 0), projected = c(0, 0),
  ci_low = c(NA_real_, NA_real_), ci_high = c(NA_real_, NA_real_),
  arm_lab = factor(c("Natural course (censoring prevented)", "Shifted: shift(+1)"),
                   levels = c("Natural course (censoring prevented)", "Shifted: shift(+1)"))
)
cr_curve <- rbind(cr_zero, cr_plot[, c("horizon", "estimate", "projected", "ci_low", "ci_high", "arm_lab")])
cr_curve$h_dodge <- ifelse(cr_curve$horizon == 0L, 0,
                           cr_curve$horizon + ifelse(cr_curve$arm_lab == "Shifted: shift(+1)", 0.06, -0.06))

cr_rmtl_d <- cr_fit$restricted_time[cr_fit$restricted_time$summary == "rmtl_difference", ]
cr_note <- sprintf("Cause-specific RMTL diff:\n%+.2f [%+.2f, %+.2f]\nRMST intentionally withheld",
                   cr_rmtl_d$estimate, cr_rmtl_d$ci_low, cr_rmtl_d$ci_high)

p_cr_a <- ggplot() +
  geom_step(data = cr_curve, aes(x = horizon, y = estimate, color = arm_lab, linetype = arm_lab),
            direction = "hv", linewidth = 0.85) +
  geom_errorbar(data = cr_curve[cr_curve$horizon > 0L, ],
                aes(x = h_dodge, ymin = ci_low, ymax = ci_high, color = arm_lab),
                width = 0.12, linewidth = 0.65) +
  geom_point(data = cr_curve[cr_curve$horizon > 0L, ],
             aes(x = h_dodge, y = estimate, color = arm_lab, shape = arm_lab), size = 2.5) +
  geom_point(data = cr_curve[cr_curve$horizon > 0L, ],
             aes(x = h_dodge, y = projected, color = arm_lab),
             shape = 1, size = 4.1, stroke = 0.8, show.legend = FALSE) +
  annotate("text", x = 0.15, y = max(cr_curve$ci_high, na.rm = TRUE) * 1.06, hjust = 0, vjust = 1,
           label = cr_note, size = 2.85, color = "#333333") +
  scale_color_manual(values = c("Natural course (censoring prevented)" = "#666666",
                                "Shifted: shift(+1)" = "#111111")) +
  scale_linetype_manual(values = c("Natural course (censoring prevented)" = "dashed",
                                   "Shifted: shift(+1)" = "solid")) +
  scale_shape_manual(values = c("Natural course (censoring prevented)" = 17,
                                "Shifted: shift(+1)" = 16)) +
  scale_x_continuous(breaks = 0:4) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  coord_cartesian(ylim = c(0, max(cr_curve$ci_high, na.rm = TRUE) * 1.15)) +
  labs(
    title = "A. Cause-specific cumulative incidence F_Y(h)",
    subtitle = "Complement 1 - F_Y(h) is event-free, not overall survival",
    x = "Follow-up horizon (h)",
    y = "Cause-specific incidence F_Y(h)",
    color = NULL, linetype = NULL, shape = NULL
  ) +
  theme_margot()

# Panel B: Per-occasion cohort status breakdown (why per_occasion_positive matters!)
sh_sup <- cr_sup[cr_sup$arm == "shift", ]
risk_long <- rbind(
  data.frame(occasion = sh_sup$occasion, status = "At risk, observed", n = sh_sup$at_risk_observed),
  data.frame(occasion = sh_sup$occasion, status = "Censored this wave", n = sh_sup$at_risk_censored),
  data.frame(occasion = sh_sup$occasion, status = "Prior censored", n = sh_sup$unreached_censored),
  data.frame(occasion = sh_sup$occasion, status = "Absorbed: event (Y)", n = sh_sup$absorbed_event),
  data.frame(occasion = sh_sup$occasion, status = "Absorbed: competing (D)", n = sh_sup$absorbed_competing)
)
risk_long$status <- factor(
  risk_long$status,
  levels = c("Absorbed: competing (D)", "Absorbed: event (Y)",
             "Prior censored", "Censored this wave", "At risk, observed")
)

p_cr_b <- ggplot(risk_long, aes(x = factor(occasion), y = n, fill = status)) +
  geom_col(width = 0.60, color = "#111111", linewidth = 0.3) +
  scale_fill_manual(values = c(
    "At risk, observed" = "#FFFFFF",
    "Censored this wave" = "#D9D9D9",
    "Prior censored" = "#A6A6A6",
    "Absorbed: event (Y)" = "#555555",
    "Absorbed: competing (D)" = "#111111"
  )) +
  scale_y_continuous(expand = c(0, 0), limits = c(0, 630)) +
  labs(
    title = "B. Per-occasion risk-set & absorption status",
    subtitle = "Structural zeros accumulate, motivating per_occasion_positive",
    x = "Interval (t)",
    y = "Participants (N = 600)",
    fill = NULL
  ) +
  theme_margot() +
  guides(fill = guide_legend(nrow = 2))

fig_cr <- (p_cr_a | p_cr_b) +
  plot_annotation(
    title = "Competing-risks LMTP cumulative incidence and per-occasion risk-set flow",
    subtitle = "N = 600 clustered participants, tau = 4 intervals, five_fam_xbart; swap events and competing to audit competing-event incidence F_D(h)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.0, color = "#111111"),
      plot.subtitle = element_text(color = "#555555", size = 10.0),
      plot.background = element_rect(fill = "white", color = NA)
    )
  )
ggsave(file.path(out_dir, "fig_survival_competing.png"), fig_cr, width = 11.0, height = 5.2, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# Figure 5: fig_trimming_calibration.png — Step-factor scopes & trimming coverage
# ---------------------------------------------------------------------------
# Panel A: Illustrate per-occasion positive step factors J_t = r_t / q_t and why pooling structural zeros lowers the cap
set.seed(2026L)
n_sim <- 3000L
r_obs_w <- c(1.00, 0.78, 0.56) # surviving fraction by wave
j_list <- lapply(1:3, function(w) {
  is_pos <- runif(n_sim) < r_obs_w[w]
  vals <- numeric(n_sim)
  vals[is_pos] <- exp(rnorm(sum(is_pos), mean = 0.05 + 0.18 * (w - 1), sd = 0.55 + 0.12 * (w - 1)))
  data.frame(wave = w, j = vals, is_pos = is_pos)
})
j_all <- do.call(rbind, j_list)

q_level <- 0.99
cap_pooled_all <- as.numeric(stats::quantile(j_all$j, probs = q_level, type = 7))
cap_per_occ <- tapply(j_all$j[j_all$is_pos], j_all$wave[j_all$is_pos],
                      function(x) as.numeric(stats::quantile(x, probs = q_level, type = 7)))

j_pos <- j_all[j_all$is_pos, ]
j_pos$wave_lab <- factor(sprintf("Wave %d (%d%% structural zeros)",
                                 j_pos$wave, round(100 * (1 - r_obs_w[j_pos$wave]))),
                         levels = sprintf("Wave %d (%d%% structural zeros)", 1:3, round(100 * (1 - r_obs_w))))

cap_df <- data.frame(
  wave_lab = factor(sprintf("Wave %d (%d%% structural zeros)", 1:3, round(100 * (1 - r_obs_w))),
                    levels = sprintf("Wave %d (%d%% structural zeros)", 1:3, round(100 * (1 - r_obs_w)))),
  pooled_all = cap_pooled_all,
  per_occ_pos = as.numeric(cap_per_occ)
)
cap_long <- rbind(
  data.frame(wave_lab = cap_df$wave_lab, cap = cap_df$pooled_all, scope = "pooled_all (99th pct incl. zeros)"),
  data.frame(wave_lab = cap_df$wave_lab, cap = cap_df$per_occ_pos, scope = "per_occasion_positive (99th pct > 0)")
)
cap_long$scope <- factor(cap_long$scope, levels = c("pooled_all (99th pct incl. zeros)", "per_occasion_positive (99th pct > 0)"))

p_trim_a <- ggplot(j_pos, aes(x = j)) +
  geom_histogram(bins = 36, fill = "#D9D9D9", color = "white", linewidth = 0.15) +
  geom_vline(data = cap_long, aes(xintercept = cap, color = scope, linetype = scope), linewidth = 0.9) +
  facet_wrap(~ wave_lab, nrow = 1) +
  scale_x_log10(breaks = c(0.2, 0.5, 1, 2, 5, 10, 20), labels = c("0.2", "0.5", "1", "2", "5", "10", "20")) +
  scale_color_manual(values = c("pooled_all (99th pct incl. zeros)" = "#555555",
                                "per_occasion_positive (99th pct > 0)" = "#111111")) +
  scale_linetype_manual(values = c("pooled_all (99th pct incl. zeros)" = "dashed",
                                   "per_occasion_positive (99th pct > 0)" = "solid")) +
  labs(
    title = "A. Per-occasion positive step factors J_t = r_t / q_t and trim_scope caps (trim = 0.99)",
    subtitle = "Including post-censoring structural zeros in pooled_all pulls the empirical cap downward, capping more active rows in later waves",
    x = "Positive step factor J_t (log scale)",
    y = "Active participants",
    color = NULL, linetype = NULL
  ) +
  theme_margot()

# Panel B: Published 1,000-replicate v0.3.0 trimming stress calibration
trim_cal <- data.frame(
  trim_lab = c("trim = 1.00\n(untrimmed)", "trim = 0.999\n(default)", "trim = 0.99", "trim = 0.95"),
  capped_pct = c(0.0, 0.54, 4.39, 16.93),
  cov_pct = c(94.9, 94.4, 90.7, 83.3),
  status = c("nominal", "nominal", "approximate_binding_trim", "approximate_binding_trim"),
  stringsAsFactors = FALSE
)
trim_cal$mcse <- sqrt((trim_cal$cov_pct / 100) * (1 - trim_cal$cov_pct / 100) / 1000) * 100
trim_cal$status <- factor(trim_cal$status, levels = c("nominal", "approximate_binding_trim"))

p_trim_b <- ggplot(trim_cal, aes(x = capped_pct, y = cov_pct, shape = status, fill = status)) +
  geom_hline(yintercept = 95, linetype = "dashed", color = "#777777", linewidth = 0.6) +
  geom_vline(xintercept = 1.0, linetype = "dotted", color = "#555555", linewidth = 0.8) +
  annotate("text", x = 1.35, y = 80.5, hjust = 0, size = 2.95, color = "#444444", fontface = "italic",
           label = "1% binding-trim warning threshold") +
  geom_line(aes(group = 1), color = "#888888", linewidth = 0.7) +
  geom_errorbar(aes(ymin = cov_pct - 1.96 * mcse, ymax = cov_pct + 1.96 * mcse),
                width = 0.45, linewidth = 0.75, color = "#111111") +
  geom_point(size = 3.1, color = "#111111", stroke = 0.8) +
  annotate("text", x = 0.0, y = 97.6, hjust = 0, size = 2.9, color = "#111111", fontface = "bold",
           label = "trim = 1.00 (94.9%)") +
  annotate("text", x = 1.15, y = 86.8, hjust = 0, size = 2.9, color = "#111111", fontface = "bold",
           label = "trim = 0.999 default (94.4%)") +
  annotate("segment", x = 0.58, xend = 1.10, y = 92.8, yend = 87.4, color = "#555555", linewidth = 0.4) +
  annotate("text", x = 4.39, y = 93.7, hjust = 0.5, size = 2.9, color = "#444444",
           label = "trim = 0.99 (90.7%)") +
  annotate("text", x = 16.93, y = 87.0, hjust = 0.5, size = 2.9, color = "#444444",
           label = "trim = 0.95 (83.3%)") +
  scale_shape_manual(values = c("nominal" = 21, "approximate_binding_trim" = 21)) +
  scale_fill_manual(values = c("nominal" = "#111111", "approximate_binding_trim" = "white")) +
  scale_x_continuous(limits = c(-0.6, 19.5), labels = function(x) paste0(x, "%")) +
  scale_y_continuous(limits = c(78, 99.8), labels = function(x) paste0(x, "%")) +
  labs(
    title = "B. Empirical 95% coverage vs share of positive weights capped (v0.3.0, 1,000 replicates)",
    subtitle = "Error bars show +/- 1.96 Monte Carlo SE; hollow circles mark approximate_binding_trim (> 1% capped)",
    x = "Share of positive step factors capped",
    y = "Empirical 95% CI coverage",
    shape = NULL, fill = NULL
  ) +
  theme_margot()

fig_trim <- (p_trim_a / p_trim_b) +
  plot_layout(heights = c(1.0, 1.05)) +
  plot_annotation(
    title = "Step-factor trimming scopes and honest interval calibration",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.0, color = "#111111"),
      plot.background = element_rect(fill = "white", color = NA)
    )
  )
ggsave(file.path(out_dir, "fig_trimming_calibration.png"), fig_trim, width = 10.6, height = 7.4, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# Figure 6: fig_v090_coverage.png — v0.9.0 individual vs joint coverage
# ---------------------------------------------------------------------------
v090_df <- data.frame(
  loss = factor(c(
    "Milder loss", "Milder loss", "Heavier loss", "Heavier loss",
    "Milder loss", "Milder loss", "Milder loss",
    "Heavier loss", "Heavier loss", "Heavier loss"
  ), levels = c("Milder loss", "Heavier loss")),
  target = factor(c(
    "Average scores", "Risks", "Average scores", "Risks",
    "Average scores", "Risks", "Both together (joint)",
    "Average scores", "Risks", "Both together (joint)"
  ), levels = c("Both together (joint)", "Risks", "Average scores")),
  setting = factor(c(
    rep("trees_4fam, 5 folds (95% individual CI)", 4),
    rep("five_fam_xbart, 10 folds (97.5% Bonferroni / 95% joint)", 6)
  ), levels = c("trees_4fam, 5 folds (95% individual CI)",
                "five_fam_xbart, 10 folds (97.5% Bonferroni / 95% joint)")),
  covered = c(40, 83, 52, 91, 97, 94, 91, 89, 94, 84),
  n = 100L,
  stringsAsFactors = FALSE
)
# Wilson 95% binomial interval for Monte Carlo uncertainty across 100 replicates
wilson_ci <- function(k, n, z = 1.96) {
  p <- k / n
  denom <- 1 + z^2 / n
  centre <- (p + z^2 / (2 * n)) / denom
  half <- z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n) / denom
  cbind(lo = pmax(0, 100 * (centre - half)), hi = pmin(100, 100 * (centre + half)))
}
ci_mat <- wilson_ci(v090_df$covered, v090_df$n)
v090_df$lo <- ci_mat[, "lo"]
v090_df$hi <- ci_mat[, "hi"]

v090_df$vjust_lab <- ifelse(v090_df$setting == "trees_4fam, 5 folds (95% individual CI)", 1.95, -0.85)

fig_v090 <- ggplot(v090_df, aes(x = covered, y = target, color = setting, fill = setting, shape = setting)) +
  geom_vline(xintercept = 95, linetype = "dashed", color = "#777777", linewidth = 0.65) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.16, orientation = "y",
                position = position_dodge(width = 0.48), linewidth = 0.8) +
  geom_point(position = position_dodge(width = 0.48), size = 3.0, stroke = 0.8) +
  geom_text(aes(label = sprintf("%d/100", covered), vjust = vjust_lab),
            position = position_dodge(width = 0.48),
            size = 2.95, fontface = "bold", show.legend = FALSE) +
  facet_wrap(~ loss, nrow = 1) +
  scale_color_manual(values = c(
    "trees_4fam, 5 folds (95% individual CI)" = "#555555",
    "five_fam_xbart, 10 folds (97.5% Bonferroni / 95% joint)" = "#111111"
  )) +
  scale_fill_manual(values = c(
    "trees_4fam, 5 folds (95% individual CI)" = "white",
    "five_fam_xbart, 10 folds (97.5% Bonferroni / 95% joint)" = "#111111"
  )) +
  scale_shape_manual(values = c(
    "trees_4fam, 5 folds (95% individual CI)" = 24,
    "five_fam_xbart, 10 folds (97.5% Bonferroni / 95% joint)" = 21
  )) +
  scale_x_continuous(limits = c(25, 102), breaks = seq(30, 100, by = 10),
                     labels = function(x) paste0(x, "%")) +
  labs(
    title = "Version 0.9.0 interval coverage under two-wave nonlinear confounding (100 studies, N = 2,000, untrimmed)",
    subtitle = "Error bars show 95% Wilson Monte Carlo intervals; dashed line marks 95% nominal target (note differing nominal levels across settings)",
    x = "Studies whose interval includes the population difference (%)",
    y = NULL,
    color = NULL, fill = NULL, shape = NULL
  ) +
  theme_margot() +
  guides(color = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

ggsave(file.path(out_dir, "fig_v090_coverage.png"), fig_v090, width = 10.6, height = 4.6, dpi = 300, bg = "white")

if (nzchar(summary_path)) {
  writeLines(summary_lines, summary_path)
}
cat("All 6 data-driven figures generated cleanly in:", out_dir, "\n")
