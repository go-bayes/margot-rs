#!/usr/bin/env Rscript
# Generate Tufte-style monochrome two-panel calibration figure from
# benchmarks/v0.11.0-het-calibration/results/summary_all.csv.
# Uses base R graphics only (zero third-party plotting dependencies).

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1L) args[[1L]] else "benchmarks/v0.11.0-het-calibration/results/summary_all.csv"
out_png <- if (length(args) >= 2L) args[[2L]] else "site/assets/fig_v011_het_calibration.png"

d <- utils::read.csv(csv_path, stringsAsFactors = FALSE)

# Panel A: Replicate-level 95% coverage ONLY (exact independent Wilson intervals;
# pooled multi-coordinate pointwise means are tabulated separately without naive binomial whiskers).
pa_spec <- data.frame(
  regime = c(
    rep("pure_null", 8L),
    rep("nonlinear_het", 8L),
    rep("survival_tau4_rmst", 2L),
    rep("survival_tau4_cif4", 4L)
  ),
  metric = c(
    "marginal_ate_ci95_cov",
    "subgroups_simultaneous_supt95_cov",
    "subgroups_contrasts_supt95_cov",
    "curve_ns_simultaneous_supt95_cov",
    "heldout_qini_ci95_cov",
    "heldout_toc_fixed_supt95_cov",
    "heldout_policy_net_value_ci95_cov",
    "heldout_between_leaf_ci95_cov",
    "marginal_ate_ci95_cov",
    "subgroups_simultaneous_supt95_cov",
    "subgroups_contrasts_supt95_cov",
    "curve_ns_simultaneous_supt95_cov",
    "heldout_qini_ci95_cov",
    "heldout_toc_fixed_supt95_cov",
    "heldout_policy_net_value_ci95_cov",
    "heldout_between_leaf_ci95_cov",
    "subgroups_simultaneous_supt95_cov",
    "curve_ns_simultaneous_supt95_cov",
    "subgroups_simultaneous_supt95_cov",
    "curve_ns_simultaneous_supt95_cov",
    "heldout_lower_qini_ci95_cov",
    "heldout_lower_between_leaf_ci95_cov"
  ),
  label = c(
    "Null: Marginal ATE",
    "Null: Subgroups sup-t",
    "Null: Contrasts sup-t",
    "Null: Spline curve sup-t",
    "Null: Held-out Qini",
    "Null: Held-out TOC sup-t",
    "Null: Held-out policy value",
    "Null: Held-out between-leaf",
    "Het: Marginal ATE",
    "Het: Subgroups sup-t",
    "Het: Contrasts sup-t",
    "Het: Spline curve sup-t",
    "Het: Held-out Qini",
    "Het: Held-out TOC sup-t",
    "Het: Held-out policy value",
    "Het: Held-out between-leaf",
    "RMST: Subgroups sup-t",
    "RMST: Spline curve sup-t",
    "CIF(4): Subgroups sup-t",
    "CIF(4): Spline curve sup-t",
    "CIF(4): Held-out Qini (lower)",
    "CIF(4): Held-out between-leaf"
  ),
  is_supt = c(
    FALSE, TRUE, TRUE, TRUE, FALSE, TRUE, FALSE, FALSE,
    FALSE, TRUE, TRUE, TRUE, FALSE, TRUE, FALSE, FALSE,
    TRUE, TRUE, TRUE, TRUE, FALSE, FALSE
  ),
  group_id = c(rep(1L, 8L), rep(2L, 8L), rep(3L, 2L), rep(4L, 4L)),
  stringsAsFactors = FALSE
)

pa <- merge(pa_spec, d, by = c("regime", "metric"), sort = FALSE)
# Preserve exact spec order
ord_key <- paste(pa_spec$regime, pa_spec$metric, sep = "::")
pa <- pa[match(ord_key, paste(pa$regime, pa$metric, sep = "::")), , drop = FALSE]

# Add slight vertical spacing between regime blocks
n_a <- nrow(pa)
y_a <- numeric(n_a)
cur <- 0
for (i in rev(seq_len(n_a))) {
  cur <- cur + 1
  if (i < n_a && pa$group_id[[i]] != pa$group_id[[i + 1L]]) cur <- cur + 0.75
  y_a[[i]] <- cur
}

# Panel B: Pure-null Type I error (alpha = 0.05): held-out vs deliberately invalid in-sample
get_row <- function(reg, met) d[d$regime == reg & d$metric == met, , drop = FALSE]
pb_held <- rbind(
  get_row("pure_null", "heldout_qini_type1_p05"),
  get_row("pure_null", "heldout_blp_type1_p05"),
  get_row("pure_null", "heldout_between_leaf_type1_p05"),
  get_row("pure_null", "subgroups_omnibus_type1_p05"),
  get_row("pure_null", "curve_ns_constancy_type1_p05")
)
pb_in <- rbind(
  get_row("pure_null", "insample_negctrl_qini_type1_p05"),
  get_row("pure_null", "insample_negctrl_blp_type1_p05"),
  get_row("pure_null", "insample_negctrl_between_leaf_type1_p05")
)
pb_labels <- c("Qini area", "BLP slope", "Between-leaf\ncontrast", "Subgroups\nomnibus", "Spline\nconstancy")
y_b <- c(5.5, 4.3, 3.1, 1.6, 0.5)

dir.create(dirname(out_png), recursive = TRUE, showWarnings = FALSE)
grDevices::png(out_png, width = 10.5, height = 6.2, units = "in", res = 300, bg = "white", pointsize = 10)
on.exit(grDevices::dev.off(), add = TRUE)

graphics::layout(matrix(c(1L, 2L), nrow = 1L), widths = c(1.35, 1.0))
graphics::par(tcl = -0.25, las = 1L, family = "sans")

# --- Panel A ---
graphics::par(mar = c(4.4, 12.2, 3.4, 1.2))
graphics::plot(
  NA, NA, xlim = c(84, 100.5), ylim = c(0.3, max(y_a) + 2.4),
  xlab = "Empirical 95% coverage (%, axis truncated 84–100%)", ylab = "",
  yaxt = "n", xaxt = "n", bty = "n", main = ""
)
graphics::axis(1L, at = c(85, 90, 95, 100), labels = c("85%", "90%", "95%", "100%"), lwd = 0.7, col = "#111111")
graphics::axis(2L, at = y_a, labels = pa$label, tick = FALSE, lwd = 0, cex.axis = 0.78, col.axis = "#111111")
graphics::abline(v = 95, col = "#666666", lty = 2L, lwd = 0.8)

# Subtle regime block dividers
for (g_cut in c(8L, 16L, 18L)) {
  ym <- mean(c(y_a[[g_cut]], y_a[[g_cut + 1L]]))
  graphics::segments(84.5, ym, 100, ym, col = "#E5E5E5", lwd = 0.6)
}

graphics::segments(100 * pa$wilson_low, y_a, 100 * pa$wilson_high, y_a, col = "#111111", lwd = 1.2)
pt_pch <- ifelse(pa$is_supt, 21L, 19L)
pt_bg <- ifelse(pa$is_supt, "white", "#111111")
graphics::points(100 * pa$rate, y_a, pch = pt_pch, bg = pt_bg, col = "#111111", cex = 0.88)

graphics::legend(
  "topleft",
  legend = c("Single-target 95% CI", "Simultaneous 95% sup-t band"),
  pch = c(19L, 21L), pt.bg = c("#111111", "white"), col = "#111111",
  bty = "n", cex = 0.76, horiz = FALSE
)
graphics::mtext("A. Replicate-level 95% coverage (Wilson 95% MC intervals)", side = 3L, line = 1.6, adj = 0, font = 2L, cex = 0.92)
graphics::mtext("five_fam_xbart, 300 clusters x 5 (150 per split), untrimmed; 0/850 failures", side = 3L, line = 0.4, adj = 0, col = "#555555", cex = 0.74)

# --- Panel B ---
graphics::par(mar = c(4.4, 7.2, 3.4, 1.5))
graphics::plot(
  NA, NA, xlim = c(0, 52), ylim = c(0, 6.4),
  xlab = "Null rejection rate at alpha = 0.05 (%)", ylab = "",
  yaxt = "n", xaxt = "n", bty = "n", main = ""
)
graphics::axis(1L, at = c(0, 5, 10, 20, 30, 40), labels = c("0%", "5%", "10%", "20%", "30%", "40%"), lwd = 0.7, col = "#111111")
graphics::axis(2L, at = y_b, labels = pb_labels, tick = FALSE, lwd = 0, cex.axis = 0.80, col.axis = "#111111")
graphics::abline(v = 5, col = "#666666", lty = 2L, lwd = 0.8)
graphics::segments(0, 2.35, 45, 2.35, col = "#E5E5E5", lwd = 0.6)

# Connecting lines for paired held-out vs in-sample negative control
for (j in 1:3) {
  graphics::segments(100 * pb_held$rate[[j]], y_b[[j]], 100 * pb_in$rate[[j]], y_b[[j]],
                     col = "#BBBBBB", lty = 1L, lwd = 0.9)
}

# Held-out / prespecified (filled)
graphics::segments(100 * pb_held$wilson_low, y_b, 100 * pb_held$wilson_high, y_b, col = "#111111", lwd = 1.4)
graphics::points(100 * pb_held$rate, y_b, pch = 19L, col = "#111111", cex = 0.95)
graphics::text(100 * pb_held$wilson_high + 1.0, y_b + 0.16,
               sprintf("%.1f%%", 100 * pb_held$rate), adj = c(0, 0.5), cex = 0.72, col = "#111111")

# Deliberately invalid in-sample negative control (open circle)
graphics::segments(100 * pb_in$wilson_low, y_b[1:3], 100 * pb_in$wilson_high, y_b[1:3], col = "#555555", lwd = 1.2)
graphics::points(100 * pb_in$rate, y_b[1:3], pch = 21L, bg = "white", col = "#111111", cex = 0.98)
graphics::text(100 * pb_in$wilson_high + 0.9, y_b[1:3],
               sprintf("%.1f%%", 100 * pb_in$rate), adj = c(0, 0.5), cex = 0.72, col = "#555555")

graphics::legend(
  "bottomright",
  legend = c("Valid (cluster-disjoint / prespecified)", "Deliberately invalid (in-sample score)"),
  pch = c(19L, 21L), pt.bg = c("#111111", "white"), col = "#111111",
  bty = "n", cex = 0.74
)
graphics::mtext("B. Pure-null Type I error (R = 400)", side = 3L, line = 1.6, adj = 0, font = 2L, cex = 0.92)
graphics::mtext("Constant effect 0.5475 under nonlinear confounding & attrition", side = 3L, line = 0.4, adj = 0, col = "#555555", cex = 0.74)

cat("Wrote Tufte B&W calibration figure to", out_png, "\n")
