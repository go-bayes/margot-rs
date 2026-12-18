#!/usr/bin/env Rscript
# Summarise multi-regime v0.9.1 vs CRAN lmtp 1.5.4 results and render 300-dpi figures.

suppressPackageStartupMessages({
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

script_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])))
in_dir <- get_opt("in-dir", file.path(script_dir, "results"))
out_dir <- get_opt("out-dir", file.path(script_dir, "results"))
fig_dir <- get_opt("fig-dir", out_dir)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

raw_path <- file.path(in_dir, "multi_regime_results.csv")
stopifnot(file.exists(raw_path))
raw <- utils::read.csv(raw_path, stringsAsFactors = FALSE)

regime_labels <- c(
  discrete_n5k_p51       = "Discrete LMTP\n(N = 5k, p = 51, 5x5)",
  discrete_n10k_p51      = "Discrete LMTP\n(N = 10k, p = 51, 5x5)",
  wide_n5k_p250          = "Wide design\n(N = 5k, p = 250, 5x3)",
  multi_n2k_m10          = "Multi-outcome batch\n(M = 10, N = 2k, 5x5)",
  continuous_n5k_p50     = "Continuous shift\n(N = 5k, p = 50, 5x3)",
  survival_n2500_tau4_p40 = "Discrete survival\n(N = 2.5k, tau = 4, 5x3)",
  nested_cluster_n4k_p50 = "Nested clustered\n(1k clusters x 4, 5x3)"
)

# Build paired summary table vs r_lmtp
regimes <- intersect(names(regime_labels), unique(raw$regime))
sum_rows <- lapply(regimes, function(reg) {
  sub <- raw[raw$regime == reg, , drop = FALSE]
  rl <- sub[sub$engine == "r_lmtp", , drop = FALSE]
  t4_5  <- sub[sub$engine == "margotrs_trees4" & sub$threads == 5L, , drop = FALSE]
  t4_14 <- sub[sub$engine == "margotrs_trees4" & sub$threads == 14L, , drop = FALSE]
  xb_5  <- sub[sub$engine == "margotrs_xbart5" & sub$threads == 5L, , drop = FALSE]
  xb_14 <- sub[sub$engine == "margotrs_xbart5" & sub$threads == 14L, , drop = FALSE]
  data.frame(
    regime = reg,
    label = gsub("\n", " ", regime_labels[[reg]]),
    lmtp_wall_s = rl$wall_seconds[[1L]],
    lmtp_rss_gib = rl$peak_tree_rss_mib[[1L]] / 1024,
    lmtp_est = rl$estimate[[1L]],
    lmtp_se = rl$se[[1L]],
    trees4_t5_wall_s = t4_5$wall_seconds[[1L]],
    trees4_t5_rss_gib = t4_5$peak_tree_rss_mib[[1L]] / 1024,
    trees4_t14_wall_s = t4_14$wall_seconds[[1L]],
    trees4_t14_rss_gib = t4_14$peak_tree_rss_mib[[1L]] / 1024,
    xbart5_t5_wall_s = xb_5$wall_seconds[[1L]],
    xbart5_t5_rss_gib = xb_5$peak_tree_rss_mib[[1L]] / 1024,
    xbart5_t14_wall_s = xb_14$wall_seconds[[1L]],
    xbart5_t14_rss_gib = xb_14$peak_tree_rss_mib[[1L]] / 1024,
    xbart5_est = xb_14$estimate[[1L]],
    xbart5_se = xb_14$se[[1L]],
    speedup_xbart5_t5 = rl$wall_seconds[[1L]] / xb_5$wall_seconds[[1L]],
    speedup_xbart5_t14 = rl$wall_seconds[[1L]] / xb_14$wall_seconds[[1L]],
    speedup_trees4_t14 = rl$wall_seconds[[1L]] / t4_14$wall_seconds[[1L]],
    ram_ratio_xbart5_t5 = rl$peak_tree_rss_mib[[1L]] / xb_5$peak_tree_rss_mib[[1L]],
    ram_ratio_xbart5_t14 = rl$peak_tree_rss_mib[[1L]] / xb_14$peak_tree_rss_mib[[1L]],
    stringsAsFactors = FALSE
  )
})
summary_df <- do.call(rbind, sum_rows)
utils::write.csv(summary_df, file.path(out_dir, "multi_regime_summary.csv"), row.names = FALSE)

# Clean editorial theme matching site/figures/generate_figures.R
pal <- c(
  "R lmtp 1.5.4 (5 workers)"         = "#B84A39",
  "margotrs 0.9.1 XBART (5 thr)"     = "#1D5B79",
  "margotrs 0.9.1 XBART (14 thr)"    = "#2A9D8F",
  "margotrs 0.9.1 trees_4fam (14 thr)" = "#6C9A8B"
)

theme_pub <- function() {
  theme_minimal(base_size = 10.5) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.y = element_blank(),
      panel.grid.major.x = element_line(colour = "#E5E7EB", linewidth = 0.4),
      axis.title = element_text(colour = "#1F2937", face = "bold", size = 10),
      axis.text = element_text(colour = "#374151", size = 9),
      plot.title = element_text(colour = "#111827", face = "bold", size = 11.5),
      plot.subtitle = element_text(colour = "#4B5563", size = 9.5),
      legend.position = "top",
      legend.title = element_blank(),
      plot.margin = margin(8, 12, 8, 8)
    )
}

plot_df <- do.call(rbind, lapply(seq_len(nrow(summary_df)), function(i) {
  r <- summary_df[i, ]
  lbl <- regime_labels[[r$regime]]
  data.frame(
    regime = factor(lbl, levels = rev(unname(regime_labels[regimes]))),
    series = factor(
      c("R lmtp 1.5.4 (5 workers)", "margotrs 0.9.1 XBART (5 thr)", "margotrs 0.9.1 XBART (14 thr)"),
      levels = c("R lmtp 1.5.4 (5 workers)", "margotrs 0.9.1 XBART (5 thr)", "margotrs 0.9.1 XBART (14 thr)")
    ),
    wall_s = c(r$lmtp_wall_s, r$xbart5_t5_wall_s, r$xbart5_t14_wall_s),
    rss_gib = c(r$lmtp_rss_gib, r$xbart5_t5_rss_gib, r$xbart5_t14_rss_gib),
    stringsAsFactors = FALSE
  )
}))

ann_wall <- data.frame(
  regime = factor(unname(regime_labels[summary_df$regime]), levels = rev(unname(regime_labels[regimes]))),
  x = summary_df$lmtp_wall_s * 1.18,
  lbl = sprintf("%.0fx faster", summary_df$speedup_xbart5_t14),
  stringsAsFactors = FALSE
)
ann_ram <- data.frame(
  regime = factor(unname(regime_labels[summary_df$regime]), levels = rev(unname(regime_labels[regimes]))),
  x = summary_df$lmtp_rss_gib * 1.18,
  lbl = sprintf("%.0fx less RAM", summary_df$ram_ratio_xbart5_t14),
  stringsAsFactors = FALSE
)

p_wall <- ggplot(plot_df, aes(x = wall_s, y = regime, colour = series)) +
  geom_linerange(
    aes(xmin = 1, xmax = wall_s),
    position = position_dodge(width = 0.66), linewidth = 3.6, alpha = 0.90
  ) +
  geom_point(position = position_dodge(width = 0.66), size = 2.6) +
  geom_text(
    data = ann_wall, aes(x = x, y = regime, label = lbl),
    inherit.aes = FALSE, hjust = 0, size = 3.0, fontface = "bold", colour = "#0F766E"
  ) +
  scale_x_log10(
    labels = label_number(suffix = "s", accuracy = 1),
    limits = c(1, max(summary_df$lmtp_wall_s) * 4.8),
    breaks = c(1, 5, 10, 30, 100, 300, 1000)
  ) +
  scale_colour_manual(values = pal[1:3]) +
  labs(title = "A. End-to-end wall time (log scale)", x = "Wall time (seconds, lower is faster)", y = NULL) +
  theme_pub()

p_ram <- ggplot(plot_df, aes(x = rss_gib, y = regime, colour = series)) +
  geom_linerange(
    aes(xmin = 0.1, xmax = rss_gib),
    position = position_dodge(width = 0.66), linewidth = 3.6, alpha = 0.90
  ) +
  geom_point(position = position_dodge(width = 0.66), size = 2.6) +
  geom_text(
    data = ann_ram, aes(x = x, y = regime, label = lbl),
    inherit.aes = FALSE, hjust = 0, size = 3.0, fontface = "bold", colour = "#1D5B79"
  ) +
  scale_x_log10(
    labels = label_number(suffix = " GiB", accuracy = 0.1),
    limits = c(0.1, max(summary_df$lmtp_rss_gib) * 5.2),
    breaks = c(0.1, 0.3, 1, 3, 10, 30)
  ) +
  scale_colour_manual(values = pal[1:3]) +
  labs(title = "B. Peak process-tree RAM (log scale)", x = "Peak summed RSS (GiB, lower is leaner)", y = NULL) +
  theme_pub() +
  theme(axis.text.y = element_blank())

fig1 <- (p_wall + p_ram) +
  plot_layout(guides = "collect", widths = c(1.15, 1.0)) +
  plot_annotation(
    title = "margotrs 0.9.1 (five_fam_xbart) vs CRAN lmtp 1.5.4 across seven LMTP regimes",
    subtitle = "Paired SDR contrasts on identical synthetic cohorts (Apple Silicon arm64, R 4.6.2); callouts compare 14-thread margotrs vs 5-worker lmtp.",
    theme = theme(
      plot.title = element_text(face = "bold", size = 12.5, colour = "#111827"),
      plot.subtitle = element_text(size = 9.5, colour = "#4B5563"),
      legend.position = "top"
    )
  )

ggsave(file.path(fig_dir, "fig_v091_vs_lmtp_regimes.png"), fig1, width = 12.2, height = 6.2, dpi = 300, bg = "white")

# Figure 2: v0.9.0 -> v0.9.1 bit-identical speedup + thread scaling
v091_path <- file.path(script_dir, "results", "v090_vs_v091.csv")
if (file.exists(v091_path)) {
  vdf <- utils::read.csv(v091_path, stringsAsFactors = FALSE)
  vdf$label <- factor(vdf$label, levels = rev(vdf$label))
  vdf$tag <- sprintf("%.2fx (%+.1f%% CPU-s)", vdf$speedup, vdf$cpu_pct_change)

  p_sp <- ggplot(vdf, aes(x = speedup, y = label)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#9CA3AF", linewidth = 0.5) +
    geom_col(fill = "#2A9D8F", width = 0.62) +
    geom_text(aes(x = speedup + 0.02, label = tag), hjust = 0, size = 3.0, colour = "#111827", fontface = "bold") +
    scale_x_continuous(limits = c(0, 1.85), breaks = seq(0, 1.6, 0.2), labels = function(x) sprintf("%.1fx", x)) +
    labs(
      title = "A. Bit-identical speedup: v0.9.0 to v0.9.1 (10 threads)",
      x = "Wall-time speedup (v0.9.0 / v0.9.1)", y = NULL
    ) +
    theme_pub()

  tdf <- data.frame(
    threads = c(1, 5, 7, 10),
    wall_s = c(86.36, 17.74, 13.51, 9.79),
    scaling = c(1.00, 86.36 / 17.74, 86.36 / 13.51, 86.36 / 9.79),
    hjust_v = c(-0.15, -0.15, -0.15, 1.15),
    vjust_v = c(1.30, 1.30, 1.30, -0.45)
  )
  p_th <- ggplot(tdf, aes(x = threads, y = scaling)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#9CA3AF", linewidth = 0.6) +
    geom_line(colour = "#1D5B79", linewidth = 1.1) +
    geom_point(colour = "#1D5B79", size = 3.0) +
    geom_text(aes(label = sprintf("%.2fx (%.1fs)", scaling, wall_s), hjust = hjust_v, vjust = vjust_v),
              size = 2.9, colour = "#1F2937", fontface = "bold") +
    scale_x_continuous(breaks = c(1, 5, 7, 10), limits = c(0.5, 11.4)) +
    scale_y_continuous(breaks = c(1, 3, 5, 7, 10), limits = c(0, 11.0)) +
    labs(
      title = "B. Strong thread scaling (N = 2k, p = 30, XBART)",
      x = "Rust threads (all bit-identical to t = 1)", y = "Speedup vs 1 thread"
    ) +
    theme_pub() +
    theme(panel.grid.major.y = element_line(colour = "#E5E7EB", linewidth = 0.4))

  fig2 <- (p_sp + p_th) +
    plot_layout(widths = c(1.35, 1.0)) +
    plot_annotation(
      title = "margot-rs v0.9.1 bit-identical throughput gains and thread scaling",
      subtitle = "Every workload and thread count produced byte-for-byte identical CSV estimates, standard errors, and weights (Apple Silicon arm64).",
      theme = theme(
        plot.title = element_text(face = "bold", size = 12.5, colour = "#111827"),
        plot.subtitle = element_text(size = 9.5, colour = "#4B5563")
      )
    )
  ggsave(file.path(fig_dir, "fig_v091_speedup.png"), fig2, width = 12.0, height = 4.9, dpi = 300, bg = "white")
}

cat("Wrote summaries and figures to:", out_dir, "and", fig_dir, "\n")
