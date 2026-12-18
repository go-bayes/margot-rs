# Base-R diagnostic plot methods for baseline policy heterogeneity objects.
# Uses only base graphics and grDevices (zero third-party plotting dependencies).

.margotrs_plot_palette <- function() {
  list(
    primary = "#111111",
    secondary = "#555555",
    accent = "#555555",
    ci_fill = "#D9D9D9",
    band_edge = "#555555",
    warn = "#111111",
    ref = "#777777",
    muted = "#555555"
  )
}

# Draw outline-only confidence band boundaries over contiguous finite runs without bridging NAs.
.margotrs_plot_band_outline <- function(x, lo, hi, col, lty = 3L, lwd = 1.0) {
  ok <- is.finite(x) & is.finite(lo) & is.finite(hi)
  if (!any(ok)) return(invisible(NULL))
  r <- rle(ok)
  ends <- cumsum(r$lengths)
  starts <- ends - r$lengths + 1L
  for (i in which(r$values)) {
    idx <- starts[[i]]:ends[[i]]
    if (length(idx) >= 2L) {
      graphics::lines(x[idx], lo[idx], col = col, lty = lty, lwd = lwd)
      graphics::lines(x[idx], hi[idx], col = col, lty = lty, lwd = lwd)
    } else {
      graphics::segments(x[idx], lo[idx], x[idx], hi[idx], col = col, lty = lty, lwd = lwd)
    }
  }
  invisible(NULL)
}

# Draw shaded confidence ribbons over contiguous finite runs without bridging NAs;
# isolated single finite points are drawn as vertical error bars. Optional `approx`
# logical vector dashes ribbon borders only over contiguous approximate stretches.
.margotrs_plot_ribbon <- function(x, lo, hi, col, seg_col = col, seg_lwd = 3.0,
                                  approx = NULL, border_col = NULL, border_lty = 2L) {
  ok <- is.finite(x) & is.finite(lo) & is.finite(hi)
  if (!any(ok)) return(invisible(NULL))
  r <- rle(ok)
  ends <- cumsum(r$lengths)
  starts <- ends - r$lengths + 1L
  has_ap <- !is.null(approx) && !is.null(border_col)
  for (i in which(r$values)) {
    idx <- starts[[i]]:ends[[i]]
    if (length(idx) >= 2L) {
      graphics::polygon(
        c(x[idx], rev(x[idx])),
        c(lo[idx], rev(hi[idx])),
        col = col, border = NA
      )
      if (has_ap) {
        ap_run <- !is.na(approx[idx]) & approx[idx]
        if (any(ap_run)) {
          ra <- rle(ap_run)
          ae <- cumsum(ra$lengths)
          as_ <- ae - ra$lengths + 1L
          for (j in which(ra$values)) {
            sub_idx <- idx[as_[[j]]:ae[[j]]]
            if (length(sub_idx) >= 2L) {
              graphics::lines(x[sub_idx], lo[sub_idx], col = border_col, lty = border_lty, lwd = 1.0)
              graphics::lines(x[sub_idx], hi[sub_idx], col = border_col, lty = border_lty, lwd = 1.0)
            } else {
              graphics::segments(x[sub_idx], lo[sub_idx], x[sub_idx], hi[sub_idx],
                                 col = border_col, lty = border_lty, lwd = 1.2)
            }
          }
        }
      }
    } else {
      is_ap_pt <- has_ap && isTRUE(approx[[idx]])
      graphics::segments(x[idx], lo[idx], x[idx], hi[idx], col = seg_col, lwd = seg_lwd,
                         lty = if (is_ap_pt) border_lty else 1L)
    }
  }
  invisible(NULL)
}

.margotrs_is_approx <- function(statuses) {
  if (is.null(statuses) || !length(statuses)) return(logical(0))
  !is.na(statuses) & startsWith(as.character(statuses), "approximate_")
}

.margotrs_has_approx <- function(statuses) {
  any(.margotrs_is_approx(statuses))
}

.margotrs_fmt_p_eq <- function(p) {
  if (!is.finite(p)) return("p = NA")
  if (p < 1e-4) return("p < 0.0001")
  sprintf("p = %.4f", p)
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

  op <- graphics::par(mar = c(4.6, 4.6, 3.6, 1.5), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    xv, yv, type = "n", xlab = xlab, ylab = ylab, main = "", ylim = ylim,
    bty = "l", las = 1L, ...
  )

  approx_vec <- .margotrs_is_approx(g$interval_status)
  has_approx_ci <- any(approx_vec & is.finite(g$ci_low) & is.finite(g$ci_high))
  if (has_ci) {
    .margotrs_plot_ribbon(xv, g$ci_low, g$ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 2.0,
                          approx = approx_vec, border_col = if (has_approx_ci) pal$primary else NULL, border_lty = 2L)
  }
  if (has_band) {
    .margotrs_plot_band_outline(xv, g$band_low, g$band_high, col = pal$band_edge, lty = 3L, lwd = 1.0)
  }

  if (is_diff && isTRUE(show_zero)) graphics::abline(h = 0, col = pal$ref, lty = 1L, lwd = 0.6)
  show_m <- isTRUE(show_marginal) && is.finite(x$reconciliation$marginal_estimate)
  if (show_m) {
    graphics::abline(h = x$reconciliation$marginal_estimate, col = pal$secondary, lty = 2L, lwd = 0.9)
  }
  if (any(g$extrapolated) && length(x$reconciliation$modifier_range) == 2L) {
    mr <- x$reconciliation$modifier_range
    bounds <- if (!is.null(m$boundary_knots) && length(m$boundary_knots) == 2L) {
      c(max(mr[[1L]], m$boundary_knots[[1L]]), min(mr[[2L]], m$boundary_knots[[2L]]))
    } else {
      mr
    }
    b_ticks <- if (bounds[[1L]] <= bounds[[2L]]) bounds else unique(c(mr, m$boundary_knots))
    graphics::rug(b_ticks, side = 1L, ticksize = 0.035, lwd = 1.2, col = pal$primary)
  }

  graphics::lines(xv, yv, col = pal$primary, lwd = 1.5)
  in_rng <- !g$extrapolated
  if (any(in_rng)) graphics::points(xv[in_rng], yv[in_rng], pch = 19L, cex = 0.80, col = pal$primary)
  if (any(g$extrapolated)) {
    graphics::points(xv[g$extrapolated], yv[g$extrapolated], pch = 24L, cex = 0.85,
                     col = pal$primary, bg = "white")
  }

  ct <- x$constancy_test
  sb <- x$simultaneous_band
  rec <- x$reconciliation
  n_omit <- if (!is.null(rec$missing_modifier_n)) as.integer(rec$missing_modifier_n) else 0L
  n_show <- if (n_omit > 0L && !is.null(rec$n_complete)) rec$n_complete else rec$n_participants
  u_show <- if (n_omit > 0L && !is.null(rec$complete_units)) rec$complete_units else rec$independent_units
  sub_txt <- paste0(
    "n = ", n_show, if (n_omit > 0L) paste0(" (", n_omit, " omitted)") else "",
    ", units = ", u_show,
    .margotrs_leverage_note(g$max_unit_variance_share),
    if (!is.null(ct) && is.finite(ct$p_value)) paste0(" | constancy ", .margotrs_fmt_p_eq(ct$p_value)) else ""
  )
  graphics::mtext(main, side = 3L, line = 1.8, adj = 0, font = 2L, cex = 1.0)
  graphics::mtext(sub_txt, side = 3L, line = 0.5, adj = 0, col = pal$muted, cex = 0.80)

  marg_lab <- if (is_diff) "Marginal ATE" else "Marginal estimate"
  if (n_omit > 0L) marg_lab <- paste0(marg_lab, " (full cohort)")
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
      col = pal$band_edge, lwd = 1.1, lty = 3L, pch = NA_integer_
    )
  }
  if (has_approx_ci) {
    entries[[length(entries) + 1L]] <- list(
      lab = "Approximate CI boundary", col = pal$primary, lwd = 1.1, lty = 2L, pch = NA_integer_
    )
  }
  if (show_m) {
    entries[[length(entries) + 1L]] <- list(
      lab = marg_lab, col = pal$secondary, lwd = 0.9, lty = 2L, pch = NA_integer_
    )
  }
  if (any(g$extrapolated)) {
    entries[[length(entries) + 1L]] <- list(
      lab = "Extrapolated", col = pal$primary, lwd = NA_real_, lty = NA_integer_, pch = 24L
    )
  }
  graphics::legend(
    "topleft",
    legend = vapply(entries, `[[`, character(1L), "lab"),
    col = vapply(entries, `[[`, character(1L), "col"),
    lwd = vapply(entries, `[[`, numeric(1L), "lwd"),
    lty = vapply(entries, `[[`, integer(1L), "lty"),
    pch = vapply(entries, `[[`, integer(1L), "pch"),
    pt.bg = rep("white", length(entries)),
    bty = "n", cex = 0.76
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
  op <- graphics::par(mar = c(4.6, left_mar, 3.6, 1.5), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    df$estimate, y_pos, type = "n", xlim = xlim, ylim = c(0.45, k + 1.15),
    xlab = xlab, ylab = "", yaxt = "n", main = "", bty = "n", ...
  )
  graphics::axis(1L, lwd = 0.7, col = pal$primary)
  graphics::axis(2L, at = y_pos, labels = labels, las = 1L, tick = FALSE, lwd = 0, cex.axis = 0.85)

  if (show_0) graphics::abline(v = 0, col = pal$ref, lty = 1L, lwd = 0.6)
  if (show_m) graphics::abline(v = x$reconciliation$marginal_estimate, col = pal$secondary, lty = 2L, lwd = 0.9)

  is_approx <- .margotrs_is_approx(df$interval_status)
  is_unavail <- !is.na(df$interval_status) & df$interval_status == "unavailable"
  has_approx <- any(is_approx & is.finite(df$ci_low) & is.finite(df$ci_high))
  has_unavail <- any(is_unavail)
  if (has_band) {
    ok_b <- is.finite(df$band_low) & is.finite(df$band_high)
    if (any(ok_b)) {
      graphics::segments(df$band_low[ok_b], y_pos[ok_b], df$band_high[ok_b], y_pos[ok_b],
                         col = pal$accent, lwd = 1.0)
      cap <- 0.09
      graphics::segments(df$band_low[ok_b], y_pos[ok_b] - cap, df$band_low[ok_b], y_pos[ok_b] + cap,
                         col = pal$accent, lwd = 0.9)
      graphics::segments(df$band_high[ok_b], y_pos[ok_b] - cap, df$band_high[ok_b], y_pos[ok_b] + cap,
                         col = pal$accent, lwd = 0.9)
    }
  }
  if (has_ci) {
    ok_c <- is.finite(df$ci_low) & is.finite(df$ci_high)
    if (any(ok_c)) {
      graphics::segments(df$ci_low[ok_c], y_pos[ok_c], df$ci_high[ok_c], y_pos[ok_c],
                         col = pal$primary, lwd = 2.4)
    }
  }
  pt_pch <- ifelse(is_unavail, 4L, ifelse(is_approx, 21L, 19L))
  pt_bg <- ifelse(is_approx, "white", pal$primary)
  graphics::points(df$estimate, y_pos, pch = pt_pch, cex = 0.95, col = pal$primary, bg = pt_bg)

  leg_lab <- character(0); leg_col <- character(0); leg_lwd <- numeric(0)
  leg_lty <- integer(0); leg_pch <- integer(0); leg_bg <- character(0)
  if (has_ci) {
    leg_lab <- c(leg_lab, paste0(.margotrs_fmt_pct(df$conf_level[[1L]]), " pointwise CI"))
    leg_col <- c(leg_col, pal$primary); leg_lwd <- c(leg_lwd, 2.4); leg_lty <- c(leg_lty, 1L)
    leg_pch <- c(leg_pch, NA_integer_); leg_bg <- c(leg_bg, NA_character_)
  }
  if (has_band) {
    leg_lab <- c(leg_lab, paste0(.margotrs_fmt_pct(df$conf_level[[1L]]), " simultaneous band"))
    leg_col <- c(leg_col, pal$accent); leg_lwd <- c(leg_lwd, 1.0); leg_lty <- c(leg_lty, 1L)
    leg_pch <- c(leg_pch, NA_integer_); leg_bg <- c(leg_bg, NA_character_)
  }
  if (has_approx) {
    leg_lab <- c(leg_lab, "Approximate CI")
    leg_col <- c(leg_col, pal$primary); leg_lwd <- c(leg_lwd, NA_real_); leg_lty <- c(leg_lty, NA_integer_)
    leg_pch <- c(leg_pch, 21L); leg_bg <- c(leg_bg, "white")
  }
  if (has_unavail) {
    leg_lab <- c(leg_lab, "CI unavailable")
    leg_col <- c(leg_col, pal$primary); leg_lwd <- c(leg_lwd, NA_real_); leg_lty <- c(leg_lty, NA_integer_)
    leg_pch <- c(leg_pch, 4L); leg_bg <- c(leg_bg, NA_character_)
  }
  if (show_m) {
    marg_lab <- if (identical(m$estimand, "difference")) "Marginal ATE" else "Marginal estimate"
    leg_lab <- c(leg_lab, marg_lab)
    leg_col <- c(leg_col, pal$secondary); leg_lwd <- c(leg_lwd, 0.9); leg_lty <- c(leg_lty, 2L)
    leg_pch <- c(leg_pch, NA_integer_); leg_bg <- c(leg_bg, NA_character_)
  }
  if (length(leg_lab)) {
    graphics::legend("top", legend = leg_lab, col = leg_col, lwd = leg_lwd,
                     lty = leg_lty, pch = leg_pch, pt.bg = leg_bg,
                     ncol = min(2L, length(leg_lab)), bty = "o", bg = "white",
                     box.col = NA, cex = 0.72)
  }

  ot <- x$omnibus_test
  ot_approx <- !is.null(ot) && .margotrs_has_approx(ot$status)
  sub_txt <- paste0(
    "n = ", x$reconciliation$n_participants, " (units = ", x$reconciliation$independent_units, ")",
    .margotrs_leverage_note(df$max_unit_variance_share),
    if (!is.null(ot) && is.finite(ot$p_value)) {
      paste0(" | equal-effects ", .margotrs_fmt_p_eq(ot$p_value),
             " (df=", ot$df, if (ot_approx) ", approx)" else ")")
    } else ""
  )
  graphics::mtext(main, side = 3L, line = 1.8, adj = 0, font = 2L, cex = 0.96)
  graphics::mtext(sub_txt, side = 3L, line = 0.5, adj = 0, col = pal$muted, cex = 0.76)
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
  toc_st <- if ("toc_interval_status" %in% names(td)) td$toc_interval_status else td$interval_status
  qo_st <- if ("qini_interval_status" %in% names(td)) td$qini_interval_status else td$interval_status
  approx_toc_vec <- .margotrs_is_approx(toc_st)
  approx_qo_vec <- .margotrs_is_approx(qo_st)
  has_approx_toc <- any(approx_toc_vec & is.finite(td$toc_ci_low) & is.finite(td$toc_ci_high))
  has_approx_qo <- any(approx_qo_vec & is.finite(td$qini_ci_low) & is.finite(td$qini_ci_high))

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
      ylab = if (is_lower) "TOC (excess harm reduction in top-q vs overall)" else "TOC (top-q contrast minus ATE)",
      main = "", bty = "l", las = 1L, ...
    )
    if (has_ci) {
      .margotrs_plot_ribbon(xv, td$toc_ci_low, td$toc_ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 2.0,
                            approx = approx_toc_vec, border_col = if (has_approx_toc) pal$primary else NULL, border_lty = 2L)
    }
    if (has_band) {
      .margotrs_plot_band_outline(xv, td$toc_band_low, td$toc_band_high, col = pal$band_edge, lty = 3L, lwd = 1.0)
    }
    graphics::abline(h = 0, col = pal$ref, lty = 1L, lwd = 0.6)
    if (any(ok)) {
      graphics::lines(xv[ok], td$toc[ok], col = pal$primary, lwd = 1.5)
      graphics::points(xv[ok], td$toc[ok], pch = 19L, cex = 0.78, col = pal$primary)
    }
    if (has_ci || has_band) {
      cl_lbl <- .margotrs_fmt_pct(sb$conf_level)
      ll <- c(if (has_ci) paste0(cl_lbl, " pointwise CI"),
              if (has_band) paste0(cl_lbl, " simultaneous band"),
              if (has_approx_toc) "Approx CI boundary")
      lc <- c(if (has_ci) pal$ci_fill, if (has_band) pal$band_edge, if (has_approx_toc) pal$primary)
      lw <- c(if (has_ci) 6.0, if (has_band) 1.1, if (has_approx_toc) 1.1)
      lt <- c(if (has_ci) 1L, if (has_band) 3L, if (has_approx_toc) 2L)
      graphics::legend("topright", legend = ll, col = lc, lwd = lw, lty = lt, bty = "n", cex = 0.72)
    }
    ttl <- if (!is.null(panel_title)) panel_title else "Targeting Operator Characteristic (TOC)"
    sub <- if (identical(m$cutpoint_source, "evaluation_quantile")) {
      "descriptive tiers (no tier CI)"
    } else {
      paste0("cutpoints: ", m$cutpoint_source)
    }
    if (is_lower && !identical(which, "both")) sub <- paste0(sub, " | outcome: lower is better")
    graphics::mtext(ttl, side = 3L, line = 1.4, adj = 0, font = 2L, cex = 0.92)
    graphics::mtext(sub, side = 3L, line = 0.3, adj = 0, col = pal$muted, cex = 0.74)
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
      ylab = if (is_lower) "Qini ordinate (share * excess harm reduction)" else "Qini ordinate (treated share * TOC)",
      main = "", bty = "l", las = 1L, ...
    )
    if (has_ci) {
      .margotrs_plot_ribbon(xv, td$qini_ci_low, td$qini_ci_high, pal$ci_fill, seg_col = pal$primary, seg_lwd = 2.0,
                            approx = approx_qo_vec, border_col = if (has_approx_qo) pal$primary else NULL, border_lty = 2L)
    }
    if (has_band) {
      .margotrs_plot_band_outline(xv, td$qini_band_low, td$qini_band_high, col = pal$band_edge, lty = 3L, lwd = 1.0)
    }
    graphics::abline(h = 0, col = pal$ref, lty = 1L, lwd = 0.6)
    if (any(ok)) {
      graphics::lines(c(0, xv[ok]), c(0, td$qini_ordinate[ok]), col = pal$primary, lwd = 1.5)
      graphics::points(xv[ok], td$qini_ordinate[ok], pch = 19L, cex = 0.78, col = pal$primary)
    }
    if ((has_ci || has_band) && identical(which, "qini")) {
      cl_lbl <- .margotrs_fmt_pct(sb$conf_level)
      ll <- c(if (has_ci) paste0(cl_lbl, " pointwise CI"),
              if (has_band) paste0(cl_lbl, " simultaneous band"),
              if (has_approx_qo) "Approx CI boundary")
      lc <- c(if (has_ci) pal$ci_fill, if (has_band) pal$band_edge, if (has_approx_qo) pal$primary)
      lw <- c(if (has_ci) 6.0, if (has_band) 1.1, if (has_approx_qo) 1.1)
      lt <- c(if (has_ci) 1L, if (has_band) 3L, if (has_approx_qo) 2L)
      graphics::legend("topleft", legend = ll, col = lc, lwd = lw, lty = lt, bty = "n", cex = 0.72)
    }
    ttl <- if (!is.null(panel_title)) panel_title else "Qini Prioritisation Curve"
    sub_base <- paste0(
      "Qini = ", format(q1$estimate, digits = 3L),
      if (is.finite(q1$p_value)) paste0(" (", .margotrs_fmt_p_eq(q1$p_value), ")") else "",
      if (is.finite(cal$slope)) paste0(" | BLP = ", format(cal$slope, digits = 3L)) else ""
    )
    sub_extra <- paste0(
      if (identical(m$cutpoint_source, "evaluation_quantile") && identical(which, "qini")) " | descriptive" else "",
      if (is_lower && !identical(which, "both")) " | outcome: lower is better" else ""
    )
    graphics::mtext(ttl, side = 3L, line = 1.4, adj = 0, font = 2L, cex = 0.92)
    graphics::mtext(paste0(sub_base, sub_extra), side = 3L, line = 0.3, adj = 0, col = pal$muted, cex = 0.72)
  }

  if (identical(which, "both")) {
    outer_note <- if (!is.null(main)) {
      if (is_lower) paste0(main, " (outcome: lower is better)") else main
    } else if (is_lower) {
      "Outcome orientation: lower is better"
    } else {
      NULL
    }
    op <- graphics::par(mfrow = c(1L, 2L), mar = c(4.4, 4.4, 3.2, 1.2), oma = c(0, 0, if (is.null(outer_note)) 0.4 else 2.0, 0))
    on.exit(graphics::par(op), add = TRUE)
    draw_toc()
    draw_qini()
    if (!is.null(outer_note)) {
      graphics::mtext(outer_note, outer = TRUE, side = 3L, line = 0.3,
                      font = if (is.null(main)) 1L else 2L,
                      col = if (is.null(main)) pal$muted else "black",
                      cex = if (is.null(main)) 0.85 else 1.0)
    }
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
  op <- graphics::par(mar = c(4.6, left_mar, 4.4, 1.5), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  graphics::plot(
    cmp$estimate, y_pos, type = "n", xlim = xlim, ylim = c(0.4, k + 0.7),
    xlab = xlab, ylab = "", yaxt = "n", main = "", bty = "n", ...
  )
  graphics::axis(1L, lwd = 0.7, col = pal$primary)
  graphics::axis(2L, at = y_pos, labels = cmp$comparison, las = 1L, tick = FALSE, lwd = 0, cex.axis = 0.85)
  graphics::abline(v = 0, col = pal$ref, lty = 1L, lwd = 0.6)

  is_approx <- .margotrs_is_approx(cmp$interval_status)
  is_unavail <- !is.na(cmp$interval_status) & cmp$interval_status == "unavailable"
  ok_c <- is.finite(cmp$ci_low) & is.finite(cmp$ci_high)
  has_approx <- any(is_approx & ok_c)
  if (any(ok_c)) {
    graphics::segments(cmp$ci_low[ok_c], y_pos[ok_c], cmp$ci_high[ok_c], y_pos[ok_c],
                       col = pal$primary, lwd = 2.0)
  }
  pt_pch <- ifelse(is_unavail, 4L, ifelse(is_approx, 21L, 19L))
  pt_bg <- ifelse(is_approx, "white", pal$primary)
  graphics::points(cmp$estimate, y_pos, pch = pt_pch, cex = 1.05, col = pal$primary, bg = pt_bg)

  if (isTRUE(show_decomposition)) {
    graphics::points(cmp$heterogeneity_component, y_pos + 0.18, pch = 18L, cex = 1.0, col = pal$secondary)
    graphics::points(cmp$threshold_gap_component, y_pos - 0.18, pch = 22L, cex = 0.88, col = pal$secondary, bg = "white")
    leg_l <- c("Total gain (CI)", "Heterogeneity component", "Threshold-gap component",
               if (has_approx) "Approximate CI")
    leg_c <- c(pal$primary, pal$secondary, pal$secondary, if (has_approx) pal$primary)
    leg_p <- c(19L, 18L, 22L, if (has_approx) 21L)
    leg_w <- c(2.0, NA_real_, NA_real_, if (has_approx) NA_real_)
    leg_b <- c(pal$primary, NA_character_, "white", if (has_approx) "white")
    graphics::legend(
      "topright", legend = leg_l, col = leg_c, pch = leg_p, pt.bg = leg_b, lwd = leg_w,
      bty = "n", cex = 0.74
    )
  } else if (has_approx) {
    graphics::legend("topright", legend = "Approximate CI", col = pal$primary, pch = 21L,
                     pt.bg = "white", bty = "n", cex = 0.74)
  }

  trt_share <- x$values$treated_share[x$values$policy == "rule"]
  blc <- x$between_leaf_contrast
  sub_line1 <- paste0(
    "p_trt = ", sprintf("%.2f", trt_share),
    " | c = ", format(m$threshold, digits = 3L), " (", m$threshold_source, ")",
    .margotrs_leverage_note(cmp$max_unit_variance_share)
  )
  sub_line2 <- if (!is.null(blc) && nrow(blc) > 0L &&
                   is.finite(blc$estimate[[1L]]) && is.finite(blc$ci_low[[1L]]) && is.finite(blc$ci_high[[1L]])) {
    paste0("leaf diff ", format(blc$estimate[[1L]], digits = 2L),
           " [", format(blc$ci_low[[1L]], digits = 2L), ", ", format(blc$ci_high[[1L]], digits = 2L), "]")
  } else ""
  graphics::mtext(main, side = 3L, line = 2.4, adj = 0, font = 2L, cex = 0.94)
  graphics::mtext(sub_line1, side = 3L, line = 1.25, adj = 0, col = pal$muted, cex = 0.74)
  if (nzchar(sub_line2)) {
    graphics::mtext(sub_line2, side = 3L, line = 0.25, adj = 0, col = pal$muted, cex = 0.74)
  }
  invisible(x)
}
