#!/usr/bin/env Rscript
# Summarise Experiment 049 (margot-rs v0.5.0 vs R lmtp 1.5.4) and render 300-dpi figures + PDF

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(name, default = NULL) {
  key <- paste0("--", name)
  idx <- match(key, args)
  if (is.na(idx) || idx == length(args)) return(default)
  args[[idx + 1L]]
}

part_a_dir <- get_opt("part-a-dir")
part_b_dir <- get_opt("part-b-dir")
out_dir <- get_opt("out-dir")
stopifnot(!is.null(part_a_dir), !is.null(part_b_dir), !is.null(out_dir))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

est <- read.csv(file.path(part_a_dir, "part_a_estimates.csv"), stringsAsFactors = FALSE)
truth <- read.csv(file.path(part_a_dir, "part_a_truth.csv"), stringsAsFactors = FALSE)
scale_df <- read.csv(file.path(part_b_dir, "part_b_scaling.csv"), stringsAsFactors = FALSE)

# Merge analytical oracle truth into Part A estimates
est <- merge(
  est,
  truth[, c("outcome", "estimand", "truth")],
  by = c("outcome", "estimand"),
  all.x = TRUE
)
stopifnot(!anyNA(est$truth))
est$err <- est$estimate - est$truth
est$covered <- as.integer(est$ci_low <= est$truth & est$truth <= est$ci_high)

# Harmonise display labels and Okabe-Ito palette
arm_levels_a <- c("r_lmtp", "margotrs_trees4", "margotrs_xbart5")
arm_labels_a <- c(
  r_lmtp = "R lmtp 1.5.4\n(SL 4-fam, 5 workers)",
  margotrs_trees4 = "margotrs 0.5.0\n(trees_4fam, 5 threads)",
  margotrs_xbart5 = "margotrs 0.5.0\n(five_fam_xbart, 5 threads)"
)
arm_cols_a <- c(
  r_lmtp = "#D55E00",
  margotrs_trees4 = "#0072B2",
  margotrs_xbart5 = "#009E73"
)

est$key <- paste(est$outcome, est$estimand, sep = "::")
key_labels <- c(
  "zscore_continuous::difference" = "Continuous outcome\n(mean difference, SD)",
  "binary_rr::difference" = "Binary outcome\n(risk difference)",
  "binary_rr::log_risk_ratio" = "Binary outcome\n(log risk ratio)"
)
est$panel_label <- factor(key_labels[est$key], levels = unname(key_labels))
est$arm_f <- factor(est$arm, levels = arm_levels_a, labels = unname(arm_labels_a))

# Compute Part A performance summary with Monte Carlo SEs
keys <- names(key_labels)
sum_rows <- list()
for (k in keys) {
  for (a in arm_levels_a) {
    sub <- est[est$key == k & est$arm == a, , drop = FALSE]
    n_rep <- nrow(sub)
    bias <- mean(sub$err)
    bias_mcse <- stats::sd(sub$err) / sqrt(n_rep)
    mse <- mean(sub$err^2)
    rmse <- sqrt(mse)
    # delta-method MC SE for RMSE
    rmse_mcse <- stats::sd(sub$err^2) / (2 * rmse * sqrt(n_rep))
    emp_sd <- stats::sd(sub$estimate)
    mean_se <- mean(sub$se)
    se_sd_ratio <- mean_se / emp_sd
    cov <- mean(sub$covered)
    cov_mcse <- sqrt(cov * (1 - cov) / n_rep)
    med_wall <- stats::median(sub$wall_seconds)
    mean_wall <- mean(sub$wall_seconds)
    sum_rows[[length(sum_rows) + 1L]] <- data.frame(
      key = k,
      panel = key_labels[[k]],
      outcome = sub$outcome[1L],
      estimand = sub$estimand[1L],
      arm = a,
      n_reps = n_rep,
      truth = sub$truth[1L],
      mean_est = mean(sub$estimate),
      bias = bias,
      bias_mcse = bias_mcse,
      rmse = rmse,
      rmse_mcse = rmse_mcse,
      emp_sd = emp_sd,
      mean_se = mean_se,
      se_sd_ratio = se_sd_ratio,
      coverage = cov,
      coverage_mcse = cov_mcse,
      mean_wall_s = mean_wall,
      median_wall_s = med_wall,
      degraded_total = sum(sub$degraded),
      stringsAsFactors = FALSE
    )
  }
}
part_a_summary <- do.call(rbind, sum_rows)

# Compute paired RMSE gain (R RMSE - Rust RMSE) and correlation within cohorts
pair_rows <- list()
for (k in keys) {
  ref <- est[est$key == k & est$arm == "r_lmtp", , drop = FALSE]
  ref <- ref[order(ref$rep), ]
  for (a in c("margotrs_trees4", "margotrs_xbart5")) {
    cur <- est[est$key == k & est$arm == a, , drop = FALSE]
    cur <- cur[order(cur$rep), ]
    stopifnot(identical(ref$rep, cur$rep))
    n_rep <- nrow(ref)
    rmse_r <- sqrt(mean(ref$err^2))
    rmse_m <- sqrt(mean(cur$err^2))
    gain <- rmse_r - rmse_m
    # influence function of paired RMSE difference for 95% MC CI
    if_diff <- (ref$err^2 - mean(ref$err^2)) / (2 * rmse_r) -
      (cur$err^2 - mean(cur$err^2)) / (2 * rmse_m)
    gain_se <- stats::sd(if_diff) / sqrt(n_rep)
    pair_rows[[length(pair_rows) + 1L]] <- data.frame(
      key = k,
      outcome = ref$outcome[1L],
      estimand = ref$estimand[1L],
      rust_arm = a,
      n_reps = n_rep,
      r_rmse = rmse_r,
      rust_rmse = rmse_m,
      rmse_gain = gain,
      rmse_gain_lo = gain - 1.96 * gain_se,
      rmse_gain_hi = gain + 1.96 * gain_se,
      correlation = stats::cor(ref$estimate, cur$estimate),
      speedup_wall = mean(ref$wall_seconds) / mean(cur$wall_seconds),
      stringsAsFactors = FALSE
    )
  }
}
part_a_paired <- do.call(rbind, pair_rows)

# Compute Part B scaling ratios against r_lmtp_5w
r_ref_b <- scale_df[scale_df$arm == "r_lmtp_5w", c("cell", "wall_seconds", "peak_tree_rss_mib")]
names(r_ref_b)[2:3] <- c("r_wall_seconds", "r_peak_rss_mib")
part_b_summary <- merge(scale_df, r_ref_b, by = "cell", all.x = TRUE)
part_b_summary$speedup_vs_r <- part_b_summary$r_wall_seconds / part_b_summary$wall_seconds
part_b_summary$rss_ratio_vs_r <- part_b_summary$r_peak_rss_mib / part_b_summary$peak_tree_rss_mib
part_b_summary$peak_rss_gib <- part_b_summary$peak_tree_rss_mib / 1024.0
part_b_summary <- part_b_summary[order(part_b_summary$n, part_b_summary$m, part_b_summary$arm), ]

write.csv(part_a_summary, file.path(out_dir, "part_a_summary.csv"), row.names = FALSE)
write.csv(part_a_paired, file.path(out_dir, "part_a_paired.csv"), row.names = FALSE)
write.csv(part_b_summary, file.path(out_dir, "part_b_summary.csv"), row.names = FALSE)

# Common clean house theme
base_theme <- theme_minimal(base_size = 11) +
  theme(
    plot.background = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA),
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.title = element_text(face = "bold", size = 12.5),
    plot.subtitle = element_text(colour = "grey30", size = 9.5),
    legend.position = "bottom"
  )

# ==============================================================================
# Figure 1: Accuracy (RMSE & Bias) and 95% Coverage under Nonlinear Confounding
# ==============================================================================
part_a_summary$panel_f <- factor(part_a_summary$panel, levels = unname(key_labels))
part_a_summary$arm_f <- factor(part_a_summary$arm, levels = arm_levels_a, labels = unname(arm_labels_a))
col_map_a <- setNames(unname(arm_cols_a), unname(arm_labels_a))

p1_rmse <- ggplot(part_a_summary, aes(x = arm_f, y = rmse, colour = arm_f)) +
  geom_pointrange(
    aes(ymin = pmax(0, rmse - 1.96 * rmse_mcse), ymax = rmse + 1.96 * rmse_mcse),
    size = 0.7, linewidth = 0.8
  ) +
  geom_text(aes(label = sprintf("%.4f", rmse)), nudge_x = 0.28, size = 3.0, show.legend = FALSE) +
  facet_wrap(~ panel_f, scales = "free_y", nrow = 1) +
  scale_colour_manual(values = col_map_a, name = NULL) +
  labs(title = "A. Policy RMSE against analytical oracle truth (lower is better)",
       x = NULL, y = "Policy RMSE (± 1.96 MC SE)") +
  base_theme +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())

p1_cov <- ggplot(part_a_summary, aes(x = arm_f, y = 100 * coverage, colour = arm_f)) +
  geom_hline(yintercept = 95, linetype = "dashed", colour = "grey40", linewidth = 0.6) +
  geom_pointrange(
    aes(ymin = pmax(0, 100 * (coverage - 1.96 * coverage_mcse)),
        ymax = pmin(100, 100 * (coverage + 1.96 * coverage_mcse))),
    size = 0.7, linewidth = 0.8
  ) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * coverage)), nudge_x = 0.28, size = 3.0, show.legend = FALSE) +
  facet_wrap(~ panel_f, nrow = 1) +
  scale_colour_manual(values = col_map_a, name = NULL) +
  coord_cartesian(ylim = c(20, 102)) +
  labs(title = "B. Empirical 95% confidence-interval coverage (nominal = 95%)",
       x = NULL, y = "95% CI coverage (%)") +
  base_theme +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())

fig1 <- (p1_rmse / p1_cov) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Nonlinear two-wave LMTP accuracy and calibration: margotrs 0.5.0 vs R lmtp 1.5.4",
    subtitle = sprintf(
      "Identical cohorts (N = 2,000, R = %d replicates, 5 outer / 5 inner folds, untrimmed, 5 workers/threads); error bars show ±1.96 Monte Carlo SE",
      max(part_a_summary$n_reps)
    ),
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5),
      plot.subtitle = element_text(colour = "grey30", size = 10),
      legend.position = "bottom"
    )
  )

ggsave(file.path(out_dir, "fig1_accuracy_coverage.png"), fig1, width = 10.5, height = 6.8, dpi = 300, bg = "white")

# ==============================================================================
# Figure 2: Replicate-Level Estimate Distributions vs Analytical Truth
# ==============================================================================
est$panel_f <- factor(est$panel, levels = unname(key_labels))
truth_plot <- unique(part_a_summary[, c("panel_f", "truth")])
fig2 <- ggplot(est, aes(x = estimate, y = arm_f, fill = arm_f, colour = arm_f)) +
  geom_vline(data = truth_plot, aes(xintercept = truth), linetype = "dashed", colour = "black", linewidth = 0.7) +
  geom_violin(alpha = 0.22, linewidth = 0.5, scale = "width", trim = FALSE) +
  geom_boxplot(width = 0.18, outlier.size = 0.9, alpha = 0.65, colour = "grey20") +
  facet_wrap(~ panel_f, scales = "free_x", nrow = 1) +
  scale_fill_manual(values = col_map_a, guide = "none") +
  scale_colour_manual(values = col_map_a, guide = "none") +
  scale_y_discrete(limits = rev(unname(arm_labels_a))) +
  labs(
    title = "Cohort-level estimate distributions relative to exact population truth",
    subtitle = sprintf("Dashed black line = exact enumerated oracle truth (R = %d cohorts, N = 2,000, nonlinear exposure/observation/outcome laws)",
                       max(part_a_summary$n_reps)),
    x = "Estimated causal contrast",
    y = NULL
  ) +
  base_theme

ggsave(file.path(out_dir, "fig2_estimate_distributions.png"), fig2, width = 10.5, height = 4.6, dpi = 300, bg = "white")

# ==============================================================================
# Figure 3: Scaling with Sample Size (N) and Outcome Count (M): Time & Peak RSS
# ==============================================================================
arm_levels_b <- c("r_lmtp_5w", "margotrs_trees4_5t", "margotrs_xbart5_5t",
                  "margotrs_trees4_14t", "margotrs_xbart5_14t")
arm_labels_b <- c(
  r_lmtp_5w = "R lmtp 1.5.4 (5 workers)",
  margotrs_trees4_5t = "margotrs trees_4fam (5 thr)",
  margotrs_xbart5_5t = "margotrs five_fam_xbart (5 thr)",
  margotrs_trees4_14t = "margotrs trees_4fam (14 thr)",
  margotrs_xbart5_14t = "margotrs five_fam_xbart (14 thr)"
)
arm_cols_b <- c(
  "R lmtp 1.5.4 (5 workers)" = "#D55E00",
  "margotrs trees_4fam (5 thr)" = "#56B4E9",
  "margotrs five_fam_xbart (5 thr)" = "#CC79A7",
  "margotrs trees_4fam (14 thr)" = "#0072B2",
  "margotrs five_fam_xbart (14 thr)" = "#009E73"
)
part_b_summary$arm_f <- factor(part_b_summary$arm, levels = arm_levels_b, labels = unname(arm_labels_b))

n_curve <- part_b_summary[part_b_summary$m == 1L, , drop = FALSE]
m_curve <- part_b_summary[part_b_summary$n == 5000L, , drop = FALSE]

p3_nw <- ggplot(n_curve, aes(x = n / 1000, y = wall_seconds, colour = arm_f, group = arm_f)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_y_log10() +
  scale_colour_manual(values = arm_cols_b, name = NULL) +
  labs(title = "A. Single-outcome wall time vs N (p = 51)",
       x = "Sample size N (thousands)", y = "Wall time (seconds, log scale)") +
  base_theme

p3_nr <- ggplot(n_curve, aes(x = n / 1000, y = peak_rss_gib, colour = arm_f, group = arm_f)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_y_log10() +
  scale_colour_manual(values = arm_cols_b, name = NULL) +
  labs(title = "B. Single-outcome peak RAM vs N (process tree)",
       x = "Sample size N (thousands)", y = "Peak RSS (GiB, log scale)") +
  base_theme

p3_mw <- ggplot(m_curve, aes(x = m, y = wall_seconds, colour = arm_f, group = arm_f)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_y_log10() +
  scale_x_continuous(breaks = sort(unique(m_curve$m))) +
  scale_colour_manual(values = arm_cols_b, name = NULL) +
  labs(title = "C. Outcome-wide wall time vs M outcomes (N = 5,000)",
       x = "Number of outcomes (M)", y = "Wall time (seconds, log scale)") +
  base_theme

p3_mr <- ggplot(m_curve, aes(x = m, y = peak_rss_gib, colour = arm_f, group = arm_f)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_y_log10() +
  scale_x_continuous(breaks = sort(unique(m_curve$m))) +
  scale_colour_manual(values = arm_cols_b, name = NULL) +
  labs(title = "D. Outcome-wide peak RAM vs M outcomes (N = 5,000)",
       x = "Number of outcomes (M)", y = "Peak RSS (GiB, log scale)") +
  base_theme

fig3 <- ((p3_nw | p3_nr) / (p3_mw | p3_mr)) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Wall time and peak memory scaling: margotrs 0.5.0 vs R lmtp 1.5.4",
    subtitle = "Matched 16-core Apple Silicon workstation (two-wave shift, p = 51 covariates, 5 outer / 5 inner folds, summed process-group RSS)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5),
      plot.subtitle = element_text(colour = "grey30", size = 10),
      legend.position = "bottom"
    )
  )

ggsave(file.path(out_dir, "fig3_scaling_speed_memory.png"), fig3, width = 11.0, height = 7.4, dpi = 300, bg = "white")

# ==============================================================================
# Figure 4: Speedup & Memory-Reduction Factor Summary Bars
# ==============================================================================
ratios_b <- part_b_summary[part_b_summary$arm %in% c("margotrs_trees4_5t", "margotrs_xbart5_5t",
                                                      "margotrs_trees4_14t", "margotrs_xbart5_14t"), , drop = FALSE]
cell_labels <- c(
  n1k_m1 = "N=1k, M=1",
  n5k_m1 = "N=5k, M=1",
  n20k_m1 = "N=20k, M=1",
  n40k_m1 = "N=40k, M=1",
  n5k_m5 = "N=5k, M=5",
  n5k_m10 = "N=5k, M=10"
)
ratios_b$cell_f <- factor(cell_labels[ratios_b$cell], levels = unname(cell_labels))

p4_sp <- ggplot(ratios_b, aes(x = cell_f, y = speedup_vs_r, fill = arm_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72) +
  geom_text(aes(label = sprintf("%.0fx", speedup_vs_r)),
            position = position_dodge(width = 0.78), vjust = -0.35, size = 2.7) +
  scale_fill_manual(values = arm_cols_b, name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.14))) +
  labs(title = "A. Wall-time speedup over R lmtp 1.5.4 (higher is faster)",
       x = NULL, y = "Speedup factor\n(R wall / margotrs wall)") +
  base_theme +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

p4_mem <- ggplot(ratios_b, aes(x = cell_f, y = rss_ratio_vs_r, fill = arm_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72) +
  geom_text(aes(label = sprintf("%.0fx", rss_ratio_vs_r)),
            position = position_dodge(width = 0.78), vjust = -0.35, size = 2.7) +
  scale_fill_manual(values = arm_cols_b, name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.14))) +
  labs(title = "B. Peak memory reduction over R lmtp 1.5.4 (higher is leaner)",
       x = NULL, y = "Memory reduction\n(R RSS / margotrs RSS)") +
  base_theme +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

fig4 <- (p4_sp / p4_mem) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Compute and memory gains of margotrs 0.5.0 relative to R lmtp 1.5.4",
    subtitle = "Shared law_store_dir amortises exposure and observation fitting across outcomes (M = 5, 10)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5),
      plot.subtitle = element_text(colour = "grey30", size = 10),
      legend.position = "bottom"
    )
  )

ggsave(file.path(out_dir, "fig4_speedup_memory_ratios.png"), fig4, width = 10.5, height = 7.6, dpi = 300, bg = "white")

# Combined 4-page PDF for easy reading in HEAP
pdf(file.path(out_dir, "exp049_margotrs_v05_vs_lmtp_plots.pdf"), width = 11, height = 7.5)
print(fig1)
print(fig2)
print(fig3)
print(fig4)
dev.off()

cat("Saved all summaries and 4 figures + PDF to:", out_dir, "\n")
