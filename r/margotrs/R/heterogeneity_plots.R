# Base-R diagnostic plot methods for baseline policy heterogeneity objects.
# Uses only base graphics and grDevices (zero third-party plotting dependencies).

.margotrs_plot_palette <- function() {
  list(
    primary = "#1f4e79",
    accent = "#4a7fb5",
    band_fill = grDevices::adjustcolor("#4a7fb5", alpha.f = 0.18),
    ci_fill = grDevices::adjustcolor("#1f4e79", alpha.f = 0.22),
    warn = "#c0392b",
    ref = "#555555",
    grid = "#e6e6e6",
    muted = "#666666"
  )
}

# Draw shaded confidence ribbons over contiguous finite runs without bridging NAs;
# isolated single finite points are drawn as vertical error bars.
.margotrs_plot_ribbon <- function(x, lo, hi, col, seg_col = col, seg_lwd = 3.0,
                                  border_col = NULL, border_lty = 2L) {
  ok <- is.finite(x) & is.finite(lo) & is.finite(hi)
  if (!any(ok)) return(invisible(NULL))
  r <- rle(ok)
  ends <- cumsum(r$lengths)
  starts <- ends - r$lengths + 1L
  for (i in which(r$values)) {
    idx <- starts[[i]]:ends[[i]]
    if (length(idx) >= 2L) {
      graphics::polygon(
        c(x[idx], rev(x[idx])),
        c(lo[idx], rev(hi[idx])),
        col = col, border = NA
      )
      if (!is.null(border_col)) {
        graphics::lines(x[idx], lo[idx], col = border_col, lty = border_lty, lwd = 1.0)
        graphics::lines(x[idx], hi[idx], col = border_col, lty = border_lty, lwd = 1.0)
      }
    } else {
      graphics::segments(x[idx], lo[idx], x[idx], hi[idx], col = seg_col, lwd = seg_lwd,
                         lty = if (is.null(border_col)) 1L else border_lty)
    }
  }
  invisible(NULL)
}

.margotrs_has_approx <- function(statuses) {
  if (is.null(statuses) || !length(statuses)) return(FALSE)
  any(!is.na(statuses) & startsWith(as.character(statuses), "approximate_"))
}

.margotrs_approx_note <- function(statuses) {
  if (.margotrs_has_approx(statuses)) " | approx CI (dashed)" else ""
}

.margotrs_plot_range <- function(vals, include = numeric(0), pad = 0.08) {
  v <- c(vals, include)
  v <- v[is.finite(v)]
  if (!length(v)) return(c(-1, 1))
  rng <- range(v)
  span <- rng[[2L]] - rng[[1L]]
  if (!is.finite(span) || span <= 0) {
    d <- max(0.1, abs(rng[[1L]]) * 0.1)
    return(c(rng[[1L]] - d, rng[[2L]] + d))
  }
  c(rng[[1L]] - pad * span, rng[[2L]] + pad * span)
}

.margotrs_fmt_p <- function(p) {
  if (!is.finite(p)) return("NA")
  if (p < 1e-4) return("< 0.0001")
  sprintf("%.4f", p)
}

.margotrs_leverage_note <- function(max_shares) {
  ms <- max_shares[is.finite(max_shares)]
  if (!length(ms)) return("")
  mx <- max(ms)
  if (mx > 0.10) sprintf(" | max var share %.1f%%", 100 * mx) else ""
}

#' Diagnostic plot for a baseline curve projection
#'
#' Draws the projected conditional effect or policy-mean curve from
#' [margotrs_curve()] in base R, showing pointwise Wald confidence intervals,
#' simultaneous Gaussian sup-t confidence bands, observed modifier range,
#' extrapolated points, and the joint constancy test.
#'
#' @param x A `"margotrs_curve"` object returned by [margotrs_curve()].
#' @param show_band Logical; draw simultaneous sup-t confidence band (default
#'   `TRUE`).
#' @param show_pointwise Logical; draw pointwise confidence interval (default
#'   `TRUE`).
#' @param show_zero Logical; draw a horizontal reference line at `0` for
#'   difference estimands (default `TRUE`).
#' @param show_marginal Logical; draw a dashed line at the marginal estimate
#'   (default `TRUE`).
#' @param main Optional plot title.
#' @param xlab,ylab Optional axis labels.
#' @param ylim Optional length-2 numeric y-axis limits.
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   cv <- margotrs_curve(fit, data = baseline_df, modifier = "age",
#'                        outcome = "y", id = "id")
#'   plot(cv)
#' }
#' }
#' @export
plot.margotrs_curve <- function(
  x, show_band = TRUE, show_pointwise = TRUE, show_zero = TRUE,
  show_marginal = TRUE, main = NULL, xlab = NULL, ylab = NULL, ylim = NULL, ...
) {
  .margotrs_flag(show_band, "show_band")
  .margotrs_flag(show_pointwise, "show_pointwise")
  .margotrs_flag(show_zero, "show_zero")
  .margotrs_flag(show_marginal, "show_marginal")

  pal <- .margotrs_plot_palette()
  g <- x$grid[order(x$grid$at), , drop = FALSE]
  xv <- g$at
  yv <- g$estimate
  m <- x$metadata
  is_diff <- identical(m$estimand, "difference")
  has_band <- isTRUE(show_band) && all(c("band_low", "band_high") %in% names(g)) &&
    any(is.finite(g$band_low) & is.finite(g$band_high))
  has_ci <- isTRUE(show_pointwise) && any(is.finite(g$ci_low) & is.finite(g$ci_high))

  ref_y <- c(
    if (is_diff && isTRUE(show_zero)) 0.0,
    if (isTRUE(show_marginal)) x$reconciliation$marginal_estimate
  )
  if (is.null(ylim)) {
    ylim <- .margotrs_plot_range(
      c(yv, if (has_ci) c(g$ci_low, g$ci_high), if (has_band) c(g$band_low, g$band_high)),
      include = ref_y
    )
  }
  if (is.null(main)) {
    main <- paste0(
      m$policy, if (!is.na(m$reference)) paste0(" vs ", m$reference) else "",
      " (", m$outcome, ", basis = ", m$basis, ")"
    )
  }
  if (is.null(xlab)) xlab <- m$modifier
  if (is.null(ylab)) ylab <- if (is_diff) "Projected policy contrast" else "Projected policy mean"

  op <- graphics::par(mar = c(4.6, 4.6, 3.6, 1.5))
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    xv, yv, type = "n", xlab = xlab, ylab = ylab, main = "", ylim = ylim,
    bty = "l", las = 1L, ...
  )
  graphics::grid(col = pal$grid, lty = 1L)

  approx_grid <- .margotrs_has_approx(g$interval_status[is.finite(g$ci_low) & is.finite(g$ci_high)])
  if (has_band) {
    .margotrs_plot_ribbon(xv, g$band_low, g$band_high, pal$band_fill, seg_col = pal$accent, seg_lwd = 1.6,
                          border_col = if (approx_grid) pal$accent else NULL, border_lty = 2L)
  }
  if (has_ci) {
    .margotrs_plot_ribbon(xv, g$ci_low, g$ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 3.2,
                          border_col = if (approx_grid) pal$primary else NULL, border_lty = 2L)
  }

  if (is_diff && isTRUE(show_zero)) graphics::abline(h = 0, col = pal$ref, lty = 3L)
  show_m <- isTRUE(show_marginal) && is.finite(x$reconciliation$marginal_estimate)
  if (show_m) {
    graphics::abline(h = x$reconciliation$marginal_estimate, col = pal$muted, lty = 2L)
  }
  if (any(g$extrapolated) && length(x$reconciliation$modifier_range) == 2L) {
    mr <- x$reconciliation$modifier_range
    bounds <- if (!is.null(m$boundary_knots) && length(m$boundary_knots) == 2L) {
      c(max(mr[[1L]], m$boundary_knots[[1L]]), min(mr[[2L]], m$boundary_knots[[2L]]))
    } else {
      mr
    }
    if (bounds[[1L]] <= bounds[[2L]]) {
      graphics::abline(v = bounds, col = pal$warn, lty = 3L)
    } else {
      graphics::abline(v = unique(c(mr, m$boundary_knots)), col = pal$warn, lty = 3L)
    }
  }

  graphics::lines(xv, yv, col = pal$primary, lwd = 2.0)
  in_rng <- !g$extrapolated
  if (any(in_rng)) graphics::points(xv[in_rng], yv[in_rng], pch = 19L, cex = 0.85, col = pal$primary)
  if (any(g$extrapolated)) graphics::points(xv[g$extrapolated], yv[g$extrapolated], pch = 2L, cex = 0.9, col = pal$warn)

  ct <- x$constancy_test
  sb <- x$simultaneous_band
  sub_txt <- paste0(
    "n = ", x$reconciliation$n_participants, " (units = ", x$reconciliation$independent_units, ")",
    if (!is.null(ct) && is.finite(ct$p_value)) paste0(" | constancy p = ", .margotrs_fmt_p(ct$p_value)) else "",
    if (!is.null(sb) && is.finite(sb$crit_value)) paste0(" | sup-t = ", format(sb$crit_value, digits = 3L)) else "",
    .margotrs_approx_note(g$interval_status[is.finite(g$ci_low) & is.finite(g$ci_high)]),
    .margotrs_leverage_note(g$max_unit_variance_share)
  )
  graphics::mtext(main, side = 3L, line = 1.8, adj = 0, font = 2L, cex = 1.0)
  graphics::mtext(sub_txt, side = 3L, line = 0.5, adj = 0, col = pal$muted, cex = 0.82)

  marg_lab <- if (is_diff) "Marginal ATE" else "Marginal estimate"
  entries <- list(list(lab = "Estimate", col = pal$primary, lwd = 2.0, lty = 1L, pch = 19L))
  if (has_ci) {
    entries[[length(entries) + 1L]] <- list(
      lab = paste0(.margotrs_fmt_pct(g$conf_level[[1L]]), " pointwise CI"),
      col = pal$ci_fill, lwd = 6.0, lty = 1L, pch = NA_integer_
    )
  }
  if (has_band) {
    entries[[length(entries) + 1L]] <- list(
      lab = paste0(.margotrs_fmt_pct(sb$conf_level), " simultaneous grid band"),
      col = pal$band_fill, lwd = 6.0, lty = 1L, pch = NA_integer_
    )
  }
  if (show_m) {
    entries[[length(entries) + 1L]] <- list(
      lab = marg_lab, col = pal$muted, lwd = 1.2, lty = 2L, pch = NA_integer_
    )
  }
  if (any(g$extrapolated)) {
    entries[[length(entries) + 1L]] <- list(
      lab = "Extrapolated", col = pal$warn, lwd = NA_real_, lty = NA_integer_, pch = 2L
    )
  }
  graphics::legend(
    "topleft",
    legend = vapply(entries, `[[`, character(1L), "lab"),
    col = vapply(entries, `[[`, character(1L), "col"),
    lwd = vapply(entries, `[[`, numeric(1L), "lwd"),
    lty = vapply(entries, `[[`, integer(1L), "lty"),
    pch = vapply(entries, `[[`, integer(1L), "pch"),
    bty = "n", cex = 0.78
  )
  invisible(x)
}

#' Diagnostic forest plot for baseline subgroup estimates and contrasts
#'
#' Draws a horizontal dot-interval diagnostic plot of subgroup estimates or
#' subgroup contrasts from [margotrs_subgroups()] in base R, showing pointwise
#' Wald intervals and simultaneous sup-t bands.
#'
#' @param x A `"margotrs_subgroups"` object returned by [margotrs_subgroups()].
#' @param which `"groups"` (default) or `"contrasts"`.
#' @param show_band Logical; draw simultaneous sup-t whiskers (default `TRUE`).
#' @param show_pointwise Logical; draw pointwise confidence bars (default
#'   `TRUE`).
#' @param show_zero Logical; draw vertical reference line at `0` for contrasts
#'   or difference estimands (default `TRUE`).
#' @param show_marginal Logical; draw vertical dashed line at marginal estimate
#'   when `which = "groups"` (default `TRUE`).
#' @param main Optional plot title.
#' @param xlab Optional x-axis label.
#' @param xlim Optional length-2 numeric x-axis limits.
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   sg <- margotrs_subgroups(fit, data = baseline_df, group = "age_band",
#'                            outcome = "y", id = "id")
#'   plot(sg)
#' }
#' }
#' @export
plot.margotrs_subgroups <- function(
  x, which = c("groups", "contrasts"), show_band = TRUE, show_pointwise = TRUE,
  show_zero = TRUE, show_marginal = TRUE, main = NULL, xlab = NULL, xlim = NULL, ...
) {
  which <- match.arg(which)
  .margotrs_flag(show_band, "show_band")
  .margotrs_flag(show_pointwise, "show_pointwise")
  .margotrs_flag(show_zero, "show_zero")
  .margotrs_flag(show_marginal, "show_marginal")

  pal <- .margotrs_plot_palette()
  m <- x$metadata
  is_groups <- identical(which, "groups")
  df <- if (is_groups) x$groups else x$contrasts
  if (!nrow(df)) stop("no subgroup contrasts available to plot", call. = FALSE)

  labels <- if (is_groups) paste0(df$group, " (n=", df$n, ")") else df$contrast
  k <- nrow(df)
  y_pos <- rev(seq_len(k))
  has_band <- isTRUE(show_band) && all(c("band_low", "band_high") %in% names(df)) &&
    any(is.finite(df$band_low) & is.finite(df$band_high))
  has_ci <- isTRUE(show_pointwise) && any(is.finite(df$ci_low) & is.finite(df$ci_high))

  show_0 <- isTRUE(show_zero) && (!is_groups || identical(m$estimand, "difference"))
  show_m <- is_groups && isTRUE(show_marginal) && is.finite(x$reconciliation$marginal_estimate)
  if (is.null(xlim)) {
    xlim <- .margotrs_plot_range(
      c(df$estimate, if (has_ci) c(df$ci_low, df$ci_high), if (has_band) c(df$band_low, df$band_high)),
      include = c(if (show_0) 0.0, if (show_m) x$reconciliation$marginal_estimate)
    )
  }
  if (is.null(main)) {
    main <- paste0(
      if (is_groups) "Subgroup estimates: " else "Subgroup contrasts: ",
      m$policy, if (!is.na(m$reference)) paste0(" vs ", m$reference) else "",
      " (", m$outcome, " by ", m$group, ")"
    )
  }
  if (is.null(xlab)) {
    xlab <- if (!is_groups) "Subgroup contrast" else if (identical(m$estimand, "difference")) "Policy contrast" else "Policy mean"
  }

  left_mar <- min(14, max(5.5, max(nchar(labels)) * 0.48 + 1.5))
  op <- graphics::par(mar = c(4.6, left_mar, 3.6, 1.5))
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    df$estimate, y_pos, type = "n", xlim = xlim, ylim = c(0.45, k + 0.85),
    xlab = xlab, ylab = "", yaxt = "n", main = "", bty = "l", ...
  )
  graphics::grid(ny = NA, col = pal$grid, lty = 1L)
  graphics::axis(2L, at = y_pos, labels = labels, las = 1L, cex.axis = 0.85)

  if (show_0) graphics::abline(v = 0, col = pal$ref, lty = 3L)
  if (show_m) graphics::abline(v = x$reconciliation$marginal_estimate, col = pal$muted, lty = 2L)

  is_approx <- !is.na(df$interval_status) & startsWith(as.character(df$interval_status), "approximate_")
  if (has_band) {
    ok_b <- is.finite(df$band_low) & is.finite(df$band_high)
    if (any(ok_b)) {
      b_lty <- ifelse(is_approx[ok_b], 2L, 1L)
      graphics::segments(df$band_low[ok_b], y_pos[ok_b], df$band_high[ok_b], y_pos[ok_b],
                         col = pal$accent, lwd = 1.4, lty = b_lty)
      cap <- 0.10
      graphics::segments(df$band_low[ok_b], y_pos[ok_b] - cap, df$band_low[ok_b], y_pos[ok_b] + cap,
                         col = pal$accent, lwd = 1.2)
      graphics::segments(df$band_high[ok_b], y_pos[ok_b] - cap, df$band_high[ok_b], y_pos[ok_b] + cap,
                         col = pal$accent, lwd = 1.2)
    }
  }
  if (has_ci) {
    ok_c <- is.finite(df$ci_low) & is.finite(df$ci_high)
    if (any(ok_c)) {
      c_lty <- ifelse(is_approx[ok_c], 2L, 1L)
      graphics::segments(df$ci_low[ok_c], y_pos[ok_c], df$ci_high[ok_c], y_pos[ok_c],
                         col = pal$primary, lwd = 3.0, lty = c_lty)
    }
  }
  graphics::points(df$estimate, y_pos, pch = 19L, cex = 1.05, col = pal$primary)

  leg_lab <- character(0); leg_col <- character(0); leg_lwd <- numeric(0); leg_lty <- integer(0)
  if (has_ci) {
    leg_lab <- c(leg_lab, paste0(.margotrs_fmt_pct(df$conf_level[[1L]]), " pointwise CI"))
    leg_col <- c(leg_col, pal$primary); leg_lwd <- c(leg_lwd, 3.0); leg_lty <- c(leg_lty, 1L)
  }
  if (has_band) {
    leg_lab <- c(leg_lab, paste0(.margotrs_fmt_pct(df$conf_level[[1L]]), " simultaneous band"))
    leg_col <- c(leg_col, pal$accent); leg_lwd <- c(leg_lwd, 1.4); leg_lty <- c(leg_lty, 1L)
  }
  if (show_m) {
    marg_lab <- if (identical(m$estimand, "difference")) "Marginal ATE" else "Marginal estimate"
    leg_lab <- c(leg_lab, marg_lab)
    leg_col <- c(leg_col, pal$muted); leg_lwd <- c(leg_lwd, 1.2); leg_lty <- c(leg_lty, 2L)
  }
  if (length(leg_lab)) {
    graphics::legend("top", legend = leg_lab, col = leg_col, lwd = leg_lwd,
                     lty = leg_lty, horiz = TRUE, bty = "n", cex = 0.74)
  }

  sb <- x$simultaneous_band
  ot <- x$omnibus_test
  crit <- if (is_groups) sb$groups_crit_value else sb$contrasts_crit_value
  sub_txt <- paste0(
    "n = ", x$reconciliation$n_participants, " (units = ", x$reconciliation$independent_units, ")",
    if (!is.null(ot) && is.finite(ot$p_value)) paste0(" | omnibus p = ", .margotrs_fmt_p(ot$p_value)) else "",
    if (!is.null(crit) && is.finite(crit)) paste0(" | sup-t = ", format(crit, digits = 3L)) else "",
    .margotrs_approx_note(df$interval_status[is.finite(df$ci_low) & is.finite(df$ci_high)]),
    .margotrs_leverage_note(df$max_unit_variance_share)
  )
  graphics::mtext(main, side = 3L, line = 1.8, adj = 0, font = 2L, cex = 0.98)
  graphics::mtext(sub_txt, side = 3L, line = 0.5, adj = 0, col = pal$muted, cex = 0.82)
  invisible(x)
}

#' Diagnostic plot for held-out targeting evaluation (TOC and Qini curves)
#'
#' Draws base-R diagnostic plots of the Targeting Operator Characteristic (TOC)
#' curve and/or the Qini prioritisation curve from [margotrs_targeting()],
#' including pointwise intervals and simultaneous sup-t bands when fixed or
#' development cutpoints were supplied.
#'
#' @param x A `"margotrs_targeting"` object returned by [margotrs_targeting()].
#' @param which `"both"` (default; two-panel TOC + Qini), `"toc"`, or `"qini"`.
#' @param show_band Logical; draw simultaneous sup-t bands when available
#'   (default `TRUE`).
#' @param show_pointwise Logical; draw pointwise confidence intervals when
#'   available (default `TRUE`).
#' @param main Optional title (single-panel mode) or outer title (`which = "both"`).
#' @param xlim Optional length-2 numeric x-axis limits (default `c(0, 1)`).
#' @param ylim Optional length-2 numeric y-axis limits (applied to the plotted
#'   panel in single-panel mode, or both panels when supplied with
#'   `which = "both"`).
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   tg <- margotrs_targeting(fit, data = baseline_df,
#'                            score = "priority_score",
#'                            outcome = "y", id = "id")
#'   plot(tg)
#' }
#' }
#' @export
plot.margotrs_targeting <- function(
  x, which = c("both", "toc", "qini"), show_band = TRUE, show_pointwise = TRUE,
  main = NULL, xlim = c(0, 1), ylim = NULL, ...
) {
  which <- match.arg(which)
  .margotrs_flag(show_band, "show_band")
  .margotrs_flag(show_pointwise, "show_pointwise")

  pal <- .margotrs_plot_palette()
  td <- x$toc
  m <- x$metadata
  q1 <- x$qini
  cal <- x$calibration
  sb <- x$simultaneous_band
  xv <- ifelse(is.finite(td$treated_share), td$treated_share, td$q)

  is_lower <- identical(m$direction, "lower")
  approx_toc <- .margotrs_has_approx(td$interval_status[is.finite(td$toc_ci_low) & is.finite(td$toc_ci_high)])
  approx_qo <- .margotrs_has_approx(td$interval_status[is.finite(td$qini_ci_low) & is.finite(td$qini_ci_high)])

  draw_toc <- function(panel_title = NULL) {
    ok <- is.finite(xv) & is.finite(td$toc)
    has_band <- isTRUE(show_band) && all(c("toc_band_low", "toc_band_high") %in% names(td)) &&
      any(is.finite(td$toc_band_low) & is.finite(td$toc_band_high))
    has_ci <- isTRUE(show_pointwise) && any(is.finite(td$toc_ci_low) & is.finite(td$toc_ci_high))
    yl <- if (is.null(ylim)) {
      .margotrs_plot_range(
        c(td$toc[ok], if (has_ci) c(td$toc_ci_low, td$toc_ci_high), if (has_band) c(td$toc_band_low, td$toc_band_high)),
        include = 0.0
      )
    } else ylim
    graphics::plot(
      xv[ok], td$toc[ok], type = "n", xlim = xlim, ylim = yl,
      xlab = "Treated fraction",
      ylab = if (is_lower) "TOC (harm reduction vs ATE)" else "TOC (top-q contrast minus ATE)",
      main = "", bty = "l", las = 1L, ...
    )
    graphics::grid(col = pal$grid, lty = 1L)
    if (has_band) {
      .margotrs_plot_ribbon(xv, td$toc_band_low, td$toc_band_high, pal$band_fill, seg_col = pal$accent, seg_lwd = 1.6,
                            border_col = if (approx_toc) pal$accent else NULL, border_lty = 2L)
    }
    if (has_ci) {
      .margotrs_plot_ribbon(xv, td$toc_ci_low, td$toc_ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 3.2,
                            border_col = if (approx_toc) pal$primary else NULL, border_lty = 2L)
    }
    graphics::abline(h = 0, col = pal$ref, lty = 3L)
    if (any(ok)) {
      graphics::lines(xv[ok], td$toc[ok], col = pal$primary, lwd = 2.0)
      graphics::points(xv[ok], td$toc[ok], pch = 19L, cex = 0.8, col = pal$primary)
    }
    if (has_ci || has_band) {
      cl_lbl <- .margotrs_fmt_pct(sb$conf_level)
      ll <- c(if (has_ci) paste0(cl_lbl, " pointwise CI"), if (has_band) paste0(cl_lbl, " simultaneous band"))
      lc <- c(if (has_ci) pal$ci_fill, if (has_band) pal$band_fill)
      graphics::legend("topright", legend = ll, col = lc, lwd = 6.0, bty = "n", cex = 0.75)
    }
    ttl <- if (!is.null(panel_title)) panel_title else "Targeting Operator Characteristic (TOC)"
    sub <- if (identical(m$cutpoint_source, "evaluation_quantile")) {
      "descriptive evaluation-quantile tiers (no tier CI)"
    } else if (!is.null(sb) && is.finite(sb$toc_crit_value)) {
      paste0("cutpoints: ", m$cutpoint_source, " | sup-t = ", format(sb$toc_crit_value, digits = 3L),
             if (approx_toc) " | approx CI (dashed)" else "")
    } else {
      paste0("cutpoints: ", m$cutpoint_source, if (approx_toc) " | approx CI (dashed)" else "")
    }
    if (is_lower) sub <- paste0(sub, " | lower better")
    graphics::mtext(ttl, side = 3L, line = 1.4, adj = 0, font = 2L, cex = 0.95)
    graphics::mtext(sub, side = 3L, line = 0.3, adj = 0, col = pal$muted, cex = 0.78)
  }

  draw_qini <- function(panel_title = NULL) {
    ok <- is.finite(xv) & is.finite(td$qini_ordinate)
    has_band <- isTRUE(show_band) && all(c("qini_band_low", "qini_band_high") %in% names(td)) &&
      any(is.finite(td$qini_band_low) & is.finite(td$qini_band_high))
    has_ci <- isTRUE(show_pointwise) && any(is.finite(td$qini_ci_low) & is.finite(td$qini_ci_high))
    yl <- if (is.null(ylim)) {
      .margotrs_plot_range(
        c(td$qini_ordinate[ok], if (has_ci) c(td$qini_ci_low, td$qini_ci_high),
          if (has_band) c(td$qini_band_low, td$qini_band_high)),
        include = 0.0
      )
    } else ylim
    graphics::plot(
      c(0, xv[ok]), c(0, td$qini_ordinate[ok]), type = "n", xlim = xlim, ylim = yl,
      xlab = "Treated fraction",
      ylab = if (is_lower) "Qini ordinate (share * harm-reduction TOC)" else "Qini ordinate (treated share * TOC)",
      main = "", bty = "l", las = 1L, ...
    )
    graphics::grid(col = pal$grid, lty = 1L)
    if (has_band) {
      .margotrs_plot_ribbon(xv, td$qini_band_low, td$qini_band_high, pal$band_fill, seg_col = pal$accent, seg_lwd = 1.6,
                            border_col = if (approx_qo) pal$accent else NULL, border_lty = 2L)
    }
    if (has_ci) {
      .margotrs_plot_ribbon(xv, td$qini_ci_low, td$qini_ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 3.2,
                            border_col = if (approx_qo) pal$primary else NULL, border_lty = 2L)
    }
    graphics::abline(h = 0, col = pal$ref, lty = 3L)
    if (any(ok)) {
      graphics::lines(c(0, xv[ok]), c(0, td$qini_ordinate[ok]), col = pal$primary, lwd = 2.0)
      graphics::points(xv[ok], td$qini_ordinate[ok], pch = 19L, cex = 0.8, col = pal$primary)
    }
    if ((has_ci || has_band) && identical(which, "qini")) {
      cl_lbl <- .margotrs_fmt_pct(sb$conf_level)
      ll <- c(if (has_ci) paste0(cl_lbl, " pointwise CI"), if (has_band) paste0(cl_lbl, " simultaneous band"))
      lc <- c(if (has_ci) pal$ci_fill, if (has_band) pal$band_fill)
      graphics::legend("topleft", legend = ll, col = lc, lwd = 6.0, bty = "n", cex = 0.75)
    }
    ttl <- if (!is.null(panel_title)) panel_title else "Qini Prioritisation Curve"
    sub_base <- paste0(
      "Qini = ", format(q1$estimate, digits = 3L),
      if (is.finite(q1$p_value)) paste0(" (p = ", .margotrs_fmt_p(q1$p_value), ")") else "",
      if (is.finite(cal$slope)) paste0(" | BLP = ", format(cal$slope, digits = 3L)) else ""
    )
    sub_extra <- if (identical(m$cutpoint_source, "evaluation_quantile") && identical(which, "qini")) {
      " | descriptive tiers"
    } else if (!is.null(sb) && is.finite(sb$qini_crit_value)) {
      paste0(" | sup-t = ", format(sb$qini_crit_value, digits = 3L))
    } else ""
    graphics::mtext(ttl, side = 3L, line = 1.4, adj = 0, font = 2L, cex = 0.95)
    graphics::mtext(paste0(sub_base, sub_extra), side = 3L, line = 0.3, adj = 0, col = pal$muted, cex = 0.76)
  }

  if (identical(which, "both")) {
    op <- graphics::par(mfrow = c(1L, 2L), mar = c(4.4, 4.4, 3.2, 1.2), oma = c(0, 0, if (is.null(main)) 0.4 else 2.0, 0))
    on.exit(graphics::par(op), add = TRUE)
    draw_toc()
    draw_qini()
    if (!is.null(main)) graphics::mtext(main, outer = TRUE, side = 3L, line = 0.3, font = 2L, cex = 1.05)
  } else {
    op <- graphics::par(mar = c(4.6, 4.6, 3.4, 1.5))
    on.exit(graphics::par(op), add = TRUE)
    if (identical(which, "toc")) draw_toc(main) else draw_qini(main)
  }
  invisible(x)
}

#' Diagnostic plot for held-out policy-value gain decomposition
#'
#' Draws a base-R horizontal dot-interval diagnostic plot of paired net-value
#' gains (`rule - universal_control` and `rule - universal_treated`) from
#' [margotrs_policy_value()], optionally overlaying the exact algebraic
#' `heterogeneity_component` and `threshold_gap_component` markers.
#'
#' @param x A `"margotrs_policy_value"` object returned by
#'   [margotrs_policy_value()].
#' @param show_decomposition Logical; overlay heterogeneity and threshold-gap
#'   component markers (default `TRUE`).
#' @param main Optional plot title.
#' @param xlab Optional x-axis label.
#' @param xlim Optional length-2 numeric x-axis limits.
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-scores-run")
#' if (dir.exists(run_dir) && exists("baseline_df")) {
#'   fit <- margotrs_read(run_dir)
#'   pv <- margotrs_policy_value(fit, data = baseline_df,
#'                               assign = "treat_rule",
#'                               outcome = "y", id = "id")
#'   plot(pv)
#' }
#' }
#' @export
plot.margotrs_policy_value <- function(
  x, show_decomposition = TRUE, main = NULL, xlab = NULL, xlim = NULL, ...
) {
  .margotrs_flag(show_decomposition, "show_decomposition")
  pal <- .margotrs_plot_palette()
  cmp <- x$comparisons
  m <- x$metadata
  k <- nrow(cmp)
  y_pos <- rev(seq_len(k))

  if (is.null(xlim)) {
    xlim <- .margotrs_plot_range(
      c(cmp$estimate, cmp$ci_low, cmp$ci_high,
        if (isTRUE(show_decomposition)) c(cmp$heterogeneity_component, cmp$threshold_gap_component)),
      include = 0.0
    )
  }
  is_lower <- identical(m$direction, "lower")
  if (is.null(main)) {
    pfx <- if (identical(m$disjointness, "verified_ids_clusters")) "Held-out policy gains: " else "Policy gains: "
    main <- paste0(pfx, m$policy, " vs ", m$reference, " (", m$outcome, ")")
  }
  if (is.null(xlab)) {
    xlab <- if (is_lower) "Paired net benefit gain (lower outcome better)" else "Paired net-value gain"
  }

  left_mar <- min(15, max(9.5, max(nchar(cmp$comparison)) * 0.48 + 1.5))
  op <- graphics::par(mar = c(4.6, left_mar, 3.8, 1.5))
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    cmp$estimate, y_pos, type = "n", xlim = xlim, ylim = c(0.4, k + 0.7),
    xlab = xlab, ylab = "", yaxt = "n", main = "", bty = "l", ...
  )
  graphics::grid(ny = NA, col = pal$grid, lty = 1L)
  graphics::axis(2L, at = y_pos, labels = cmp$comparison, las = 1L, cex.axis = 0.85)
  graphics::abline(v = 0, col = pal$ref, lty = 3L)

  is_approx <- !is.na(cmp$interval_status) & startsWith(as.character(cmp$interval_status), "approximate_")
  ok_c <- is.finite(cmp$ci_low) & is.finite(cmp$ci_high)
  if (any(ok_c)) {
    graphics::segments(cmp$ci_low[ok_c], y_pos[ok_c], cmp$ci_high[ok_c], y_pos[ok_c],
                       col = pal$primary, lwd = 2.8, lty = ifelse(is_approx[ok_c], 2L, 1L))
  }
  graphics::points(cmp$estimate, y_pos, pch = 19L, cex = 1.15, col = pal$primary)

  if (isTRUE(show_decomposition)) {
    graphics::points(cmp$heterogeneity_component, y_pos + 0.18, pch = 18L, cex = 1.1, col = pal$accent)
    graphics::points(cmp$threshold_gap_component, y_pos - 0.18, pch = 15L, cex = 0.9, col = pal$warn)
    graphics::legend(
      "topright",
      legend = c("Total gain (CI)", "Heterogeneity component", "Threshold-gap component"),
      col = c(pal$primary, pal$accent, pal$warn),
      pch = c(19L, 18L, 15L), lwd = c(2.4, NA_real_, NA_real_),
      bty = "n", cex = 0.78
    )
  }

  trt_share <- x$values$treated_share[x$values$policy == "rule"]
  ac <- x$reconciliation$assigned_contrast
  sub_txt <- paste0(
    "p_trt = ", sprintf("%.2f", trt_share),
    " | c = ", format(m$threshold, digits = 3L), " (", m$threshold_source, ")",
    if (is.finite(ac)) paste0(" | leaf diff = ", format(ac, digits = 3L)) else "",
    .margotrs_approx_note(cmp$interval_status[ok_c]),
    .margotrs_leverage_note(cmp$max_unit_variance_share)
  )
  graphics::mtext(main, side = 3L, line = 1.9, adj = 0, font = 2L, cex = 0.96)
  graphics::mtext(sub_txt, side = 3L, line = 0.6, adj = 0, col = pal$muted, cex = 0.74)
  invisible(x)
}
