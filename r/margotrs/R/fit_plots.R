# Base-R diagnostic plot methods for LMTP and discrete-time survival fit objects.
# Uses only base graphics and grDevices (zero third-party plotting dependencies)
# with a unified colourblind-safe policy palette on neutral ink scaffolding.

.margotrs_fit_inks <- function(n) {
  rep_len(.margotrs_plot_palette()$series, n)
}

.margotrs_plot_caption <- function(notes, pal) {
  if (length(notes)) {
    graphics::mtext(paste(notes, collapse = " | "), side = 3L, line = 0.45, adj = 0, cex = 0.80, col = pal$muted)
  }
  invisible(NULL)
}

.margotrs_plot_header <- function(main, notes, pal) {
  if (!is.null(main) && nzchar(main)) {
    graphics::mtext(main, side = 3L, line = 1.65, adj = 0, font = 2L, cex = 1.05, col = pal$primary)
  }
  .margotrs_plot_caption(notes, pal)
  invisible(NULL)
}

.margotrs_draw_ci_point <- function(est, lo, hi, y, col, pch = 21L, ci_avail = TRUE,
                                    show_ci = TRUE, approx = FALSE,
                                    band_lo = NA_real_, band_hi = NA_real_,
                                    show_band = FALSE, band_col = col,
                                    lwd = 2.2, cex = 1.65, cap_in = 0.055) {
  # Draw optional simultaneous band as uncapped outer hairline tails so nothing bleeds through dashed CIs.
  has_b <- isTRUE(show_band) && is.finite(band_lo) && is.finite(band_hi)
  draw_ci <- isTRUE(ci_avail) && isTRUE(show_ci) && is.finite(lo) && is.finite(hi)
  if (has_b) {
    if (draw_ci) {
      if (band_lo < lo) graphics::segments(band_lo, y, lo, y, col = band_col, lwd = 0.9, lend = 1L)
      if (band_hi > hi) graphics::segments(hi, y, band_hi, y, col = band_col, lwd = 0.9, lend = 1L)
    } else {
      graphics::segments(band_lo, y, band_hi, y, col = band_col, lwd = 0.9, lend = 1L)
    }
  }
  if (isTRUE(ci_avail)) {
    if (draw_ci) {
      cap <- graphics::yinch(cap_in)
      graphics::segments(lo, y, hi, y, col = col, lwd = lwd, lty = if (isTRUE(approx)) 2L else 1L, lend = 1L)
      graphics::segments(c(lo, hi), y - cap, c(lo, hi), y + cap, col = col, lwd = lwd, lend = 1L)
    }
    if (isTRUE(approx)) {
      graphics::points(est, y, pch = pch, col = col, bg = "white", cex = cex, lwd = 1.9)
    } else {
      # Crisp white halo separates the filled point estimate cleanly from its interval bar.
      graphics::points(est, y, pch = pch, col = "white", bg = "white", cex = cex + 0.40)
      graphics::points(est, y, pch = pch, col = col, bg = col, cex = cex, lwd = 1.2)
    }
  } else {
    graphics::points(est, y, pch = 4L, col = col, cex = 1.35, lwd = 1.8)
  }
  invisible(NULL)
}

.margotrs_prob_ylim <- function(vals) {
  finite_vals <- vals[is.finite(vals)]
  rng <- .margotrs_plot_range(finite_vals)
  if (!length(finite_vals)) return(c(0.0, 1.0))
  lo <- if (min(finite_vals) >= 0.0) max(0.0, rng[[1L]]) else rng[[1L]]
  hi <- if (max(finite_vals) <= 1.0) min(1.0, rng[[2L]]) else rng[[2L]]
  if (hi <= lo) c(0.0, 1.0) else c(lo, hi)
}

.margotrs_draw_curve_ribbon <- function(x, lo, hi, fill_col, line_col, approx = FALSE, outline_only = FALSE) {
  if (isTRUE(outline_only)) {
    .margotrs_plot_band_outline(x, lo, hi, col = line_col, lty = if (isTRUE(approx)) 2L else 3L, lwd = 0.9)
  } else {
    .margotrs_plot_ribbon(x, lo, hi, col = fill_col, seg_col = line_col, seg_lwd = 1.8,
                          approx = if (isTRUE(approx)) rep(TRUE, length(x)) else NULL,
                          border_col = if (isTRUE(approx)) line_col else NULL, border_lty = 2L)
  }
  invisible(NULL)
}

#' Forest plot for an LMTP fit
#'
#' Draws a base-R horizontal forest plot of paired contrasts (`"difference"` or
#' `"ratio"`) or `"policy_mean"` estimates from a `"margotrs_fit"` object
#' returned by [margotrs_lmtp_paired()] or [margotrs_lmtp_policy_mean()].
#' Distinguishes `"nominal"`, `"approximate_binding_trim"`, and `"unavailable"`
#' intervals visually and restores modified graphical parameters on exit.
#'
#' @param x A `"margotrs_fit"` object.
#' @param scale Estimand scale to plot: `"difference"` (default for paired
#'   fits), `"ratio"`, or `"policy_mean"` (default for single-arm fits).
#' @param policy Optional character vector of policy names to include.
#' @param outcome Optional character vector of outcome names to include.
#' @param sort Row ordering: `"none"` (preserve fit order top-to-bottom,
#'   default) or `"estimate"` (sort outcomes by estimate ascending bottom-to-top).
#' @param show_zero Logical; draw a vertical null reference line at `0`
#'   (`"difference"`) or `1` (`"ratio"`) (default `TRUE`).
#' @param allow_partial Logical scalar (default `FALSE`).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param main Optional plot title.
#' @param xlab Optional x-axis label.
#' @param xlim Optional length-2 numeric x-axis limits.
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   plot(fit)
#' }
#' }
#' @export
plot.margotrs_fit <- function(
  x,
  scale = c("difference", "ratio", "policy_mean"),
  policy = NULL,
  outcome = NULL,
  sort = c("none", "estimate"),
  show_zero = TRUE,
  allow_partial = FALSE,
  allow_degraded = FALSE,
  main = NULL,
  xlab = NULL,
  xlim = NULL,
  ...
) {
  if (missing(scale)) {
    scale <- if (identical(x$metadata$estimation_mode, "single_arm")) "policy_mean" else "difference"
  } else {
    scale <- match.arg(scale)
  }
  sort <- match.arg(sort)
  .margotrs_flag(show_zero, "show_zero")
  .margotrs_flag(allow_partial, "allow_partial")
  .margotrs_flag(allow_degraded, "allow_degraded")

  if (identical(scale, "policy_mean")) {
    df <- margotrs_effects(
      x, estimand = "policy_mean", policy = policy, outcome = outcome,
      allow_partial = allow_partial, allow_degraded = allow_degraded
    )
    ref_val <- NA_real_
  } else {
    df <- margotrs_contrast(
      x, scale = scale, policy = policy, outcome = outcome,
      allow_partial = allow_partial, allow_degraded = allow_degraded
    )
    ref_val <- if (identical(scale, "ratio")) 1.0 else 0.0
  }
  if (is.null(df) || !nrow(df)) stop("no estimates available to plot for scale = '", scale, "'", call. = FALSE)

  n_dropped <- sum(!is.finite(df$estimate))
  df <- df[is.finite(df$estimate), , drop = FALSE]
  if (!nrow(df)) stop("no finite estimates available to plot", call. = FALSE)

  outcomes <- unique(as.character(df$outcome))
  pols <- unique(as.character(df$policy))
  if (identical(sort, "estimate") && length(outcomes) > 1L) {
    ord_vals <- vapply(outcomes, function(o) mean(df$estimate[df$outcome == o]), numeric(1L))
    outcomes <- outcomes[order(ord_vals)]
  } else {
    outcomes <- rev(outcomes)
  }

  n_out <- length(outcomes)
  n_pol <- length(pols)
  cols <- .margotrs_fit_inks(n_pol)
  pal <- .margotrs_plot_palette()
  pchs <- rep_len(c(21L, 22L, 24L, 23L, 25L), n_pol)

  # Top-to-bottom within-outcome dodging matches legend order left-to-right.
  offsets <- if (n_pol == 1L) 0.0 else seq(0.24, -0.24, length.out = n_pol)
  y_pos <- match(as.character(df$outcome), outcomes) + offsets[match(as.character(df$policy), pols)]
  st_vec <- if ("interval_status" %in% names(df)) as.character(df$interval_status) else rep("nominal", nrow(df))
  st_vec[is.na(st_vec)] <- "nominal"
  ci_avail <- st_vec != "unavailable" & is.finite(df$ci_low) & is.finite(df$ci_high)

  dots <- list(...)
  use_log_x <- FALSE
  if (identical(scale, "ratio")) {
    pos_vals <- c(df$estimate, if (any(ci_avail)) c(df$ci_low[ci_avail], df$ci_high[ci_avail]))
    all_pos <- all(pos_vals > 0) && (is.null(xlim) || all(is.finite(xlim) & xlim > 0))
    if ("log" %in% names(dots)) {
      use_log_x <- grepl("x", as.character(dots$log), fixed = TRUE)
    } else {
      use_log_x <- isTRUE(all_pos)
    }
  } else if ("log" %in% names(dots)) {
    use_log_x <- grepl("x", as.character(dots$log), fixed = TRUE)
  }

  if (is.null(xlim)) {
    inc <- if (isTRUE(show_zero) && is.finite(ref_val)) ref_val else numeric(0)
    x_vals <- c(df$estimate, if (any(ci_avail)) c(df$ci_low[ci_avail], df$ci_high[ci_avail]))
    if (isTRUE(use_log_x)) {
      pos_x <- x_vals[is.finite(x_vals) & x_vals > 0]
      pos_inc <- inc[is.finite(inc) & inc > 0]
      xlim <- exp(.margotrs_plot_range(log(pos_x), include = log(pos_inc)))
    } else {
      xlim <- .margotrs_plot_range(x_vals, include = inc)
    }
  }
  if (is.null(xlab)) {
    xlab <- switch(scale,
      difference = "Estimated difference (95% CI)",
      ratio = if (isTRUE(use_log_x)) "Estimated ratio (95% CI, log scale)" else "Estimated ratio (95% CI)",
      policy_mean = "Estimated policy mean (95% CI)"
    )
  }
  if (is.null(main)) {
    ref_lbl <- if (!identical(scale, "policy_mean") && "reference" %in% names(df)) {
      refs <- unique(stats::na.omit(as.character(df$reference)))
      if (length(refs) == 1L) paste0(" vs ", refs) else ""
    } else ""
    pol_lbl <- if (n_pol == 1L) paste0(pols, ref_lbl) else paste0(n_pol, " policies", ref_lbl)
    main <- paste0("LMTP ", gsub("_", " ", scale, fixed = TRUE), ": ", pol_lbl)
  }

  max_lbl <- max(nchar(outcomes, type = "width"), 4L)
  left_mar <- min(14.0, max(5.2, 2.2 + 0.48 * max_lbl))
  op <- graphics::par(mar = c(4.6, left_mar, 3.6, 1.4), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  top_pad <- if (n_pol > 1L) 1.05 else 0.55
  plot_args <- c(
    list(
      x = NA, y = NA,
      xlim = xlim, ylim = c(0.45, n_out + top_pad),
      xlab = xlab, ylab = "", main = "",
      xaxt = "n", yaxt = "n", bty = "n"
    ),
    if (isTRUE(use_log_x) && !("log" %in% names(dots))) list(log = "x") else list(),
    dots
  )
  do.call(graphics::plot, plot_args)
  graphics::axis(1L, lwd = 0.75, col = pal$primary)
  # Subtle row guides help the eye track outcome labels across to their estimates.
  graphics::abline(h = seq_len(n_out), col = pal$guide, lwd = 0.75)
  if (isTRUE(show_zero) && is.finite(ref_val)) {
    graphics::abline(v = ref_val, col = pal$ref, lty = 1L, lwd = 0.85)
  }
  graphics::axis(2L, at = seq_len(n_out), labels = outcomes, las = 1L, tick = FALSE, lwd = 0)

  has_approx <- any(ci_avail & st_vec == "approximate_binding_trim")
  has_unavail <- any(!ci_avail)
  pt_cex <- if (n_pol == 1L) 1.65 else 1.45
  for (i in seq_len(nrow(df))) {
    p_idx <- match(as.character(df$policy[[i]]), pols)
    .margotrs_draw_ci_point(
      est = df$estimate[[i]], lo = df$ci_low[[i]], hi = df$ci_high[[i]],
      y = y_pos[[i]], col = cols[[p_idx]], pch = pchs[[p_idx]],
      ci_avail = ci_avail[[i]], show_ci = TRUE,
      approx = identical(st_vec[[i]], "approximate_binding_trim"),
      lwd = 2.2, cex = pt_cex
    )
  }

  if (n_pol > 1L) {
    graphics::legend(
      "top", legend = pols, col = cols, pch = pchs, pt.bg = cols, pt.cex = 1.25, lwd = 2.0,
      horiz = TRUE, bty = "n", cex = 0.82
    )
  }
  lev_note <- ""
  sup_df <- x$diagnostics$support
  if (identical(scale, "difference") && is.data.frame(sup_df) &&
      "max_unit_contrast_variance_share" %in% names(sup_df)) {
    keep_sup <- rep(TRUE, nrow(sup_df))
    if ("outcome" %in% names(sup_df)) keep_sup <- keep_sup & as.character(sup_df$outcome) %in% outcomes
    if ("policy" %in% names(sup_df)) keep_sup <- keep_sup & as.character(sup_df$policy) %in% pols
    lev_note <- sub("^ \\| ", "", .margotrs_leverage_note(as.numeric(sup_df$max_unit_contrast_variance_share[keep_sup])))
  }
  notes <- c(
    if (nzchar(lev_note)) lev_note,
    if (has_approx) "hollow + dashed: approximate_binding_trim",
    if (has_unavail) "x: interval unavailable",
    if (n_dropped > 0L) sprintf("%d non-finite row(s) omitted", n_dropped)
  )
  .margotrs_plot_header(main, notes, pal)
  invisible(x)
}

#' Diagnostic plot for a discrete-time survival LMTP fit
#'
#' Draws base-R cumulative incidence, survival (or event-free) curves, paired
#' contrast curves, or right-endpoint RMTL/RMST summaries from a
#' `"margotrs_lmtp_survival_fit"` object returned by [margotrs_lmtp_survival()].
#' Restores modified graphical parameters on exit and uses zero third-party
#' plotting dependencies.
#'
#' @param x A `"margotrs_lmtp_survival_fit"` object.
#' @param estimand Curve or summary to plot: `"cumulative_incidence"` (default),
#'   `"survival"`, `"event_free"`, `"difference"` (paired cumulative incidence
#'   difference across horizons), `"rmtl"`, or `"rmst"`.
#' @param projected Logical; for horizon curves (`"cumulative_incidence"`,
#'   `"survival"`, `"event_free"`), plot bounded monotone PAVA projected point
#'   curves instead of raw SDR estimates (default `FALSE`). Pointwise Wald
#'   ribbons are suppressed when `projected = TRUE`. Rejected for
#'   `"difference"`, `"rmtl"`, and `"rmst"`.
#' @param show_ci Logical; draw shaded 95% confidence ribbons (curves) or
#'   interval segments (RMTL/RMST) when available (default `TRUE`).
#' @param show_zero Logical; draw a null reference line at `0` for difference
#'   plots (default `TRUE`).
#' @param allow_degraded Logical scalar (default `FALSE`).
#' @param main Optional plot title.
#' @param xlab,ylab Optional axis labels.
#' @param ylim Optional length-2 numeric y-axis limits.
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-surv-run")
#' if (dir.exists(run_dir)) {
#'   fit <- margotrs_read(run_dir)
#'   plot(fit, estimand = "cumulative_incidence")
#' }
#' }
#' @export
plot.margotrs_lmtp_survival_fit <- function(
  x,
  estimand = c("cumulative_incidence", "survival", "event_free", "difference", "rmtl", "rmst"),
  projected = FALSE,
  show_ci = TRUE,
  show_zero = TRUE,
  allow_degraded = FALSE,
  main = NULL,
  xlab = NULL,
  ylab = NULL,
  ylim = NULL,
  ...
) {
  estimand <- match.arg(estimand)
  .margotrs_flag(projected, "projected")
  .margotrs_flag(show_ci, "show_ci")
  .margotrs_flag(show_zero, "show_zero")
  .margotrs_flag(allow_degraded, "allow_degraded")
  .margotrs_surv_check_degraded(x, allow_degraded)

  paired <- identical(x$estimation_mode, "survival_paired")
  has_comp <- isTRUE(x$has_competing)
  if (identical(estimand, "survival") && has_comp) {
    stop("survival is unavailable with competing events; use estimand = 'event_free', 'cumulative_incidence', or 'rmtl'",
         call. = FALSE)
  }
  if (identical(estimand, "rmst") && has_comp) {
    stop("rmst is unavailable when competing events are declared; use estimand = 'rmtl'", call. = FALSE)
  }
  if (identical(estimand, "difference") && !paired) {
    stop("estimand = 'difference' requires a paired survival fit", call. = FALSE)
  }
  if (isTRUE(projected) && estimand %in% c("difference", "rmtl", "rmst")) {
    stop("projected = TRUE applies only to cumulative_incidence, survival, or event_free curves", call. = FALSE)
  }

  pal <- .margotrs_plot_palette()
  ref_col <- pal$reference
  pol_lbl <- as.character(.margotrs_or(x$metadata$policy, if (paired) "shift" else "policy"))
  ref_lbl <- as.character(.margotrs_or(x$metadata$reference, if (paired) "natural" else NA_character_))

  st <- as.character(.margotrs_or(x$diagnostics$interval_status, "nominal"))
  is_approx <- identical(st, "approximate_binding_trim") || isTRUE(x$diagnostics$trim_binding_warning)
  is_unavail <- identical(st, "unavailable")
  note_parts <- c(
    if (is_approx) "dashed: approximate_binding_trim",
    if (is_unavail) "intervals: unavailable"
  )

  # Restricted time (RMTL / RMST) summary plot
  if (estimand %in% c("rmtl", "rmst")) {
    rt <- x$restricted_time
    if (is.null(rt) || !nrow(rt)) {
      stop(estimand, " is unavailable in this survival fit (requires contiguous horizons 1..max_h)", call. = FALSE)
    }
    sub <- rt[grepl(paste0("^", estimand, "($|_)"), rt$summary), , drop = FALSE]
    if (!nrow(sub)) stop(estimand, " summary rows not found in survival fit", call. = FALSE)

    lbl_upper <- toupper(estimand)
    ci_suffix <- if (isTRUE(show_ci) && !is_unavail) " (95% CI)" else ""
    draw_rt_panel <- function(rows, labels, cols, panel_xlab, panel_main, null_zero = FALSE) {
      ci_avail <- !is_unavail & is.finite(rows$ci_low) & is.finite(rows$ci_high)
      x_lim <- .margotrs_plot_range(
        c(rows$estimate, if (isTRUE(show_ci) && any(ci_avail)) c(rows$ci_low[ci_avail], rows$ci_high[ci_avail])),
        include = if (isTRUE(null_zero) && isTRUE(show_zero)) 0.0 else numeric(0)
      )
      graphics::plot(
        NA, NA, xlim = x_lim, ylim = c(0.5, nrow(rows) + 0.5),
        xlab = panel_xlab, ylab = "", main = "",
        xaxt = "n", yaxt = "n", bty = "n", ...
      )
      graphics::axis(1L, lwd = 0.75, col = pal$primary)
      graphics::abline(h = seq_len(nrow(rows)), col = pal$guide, lwd = 0.75)
      if (isTRUE(null_zero) && isTRUE(show_zero)) {
        graphics::abline(v = 0.0, col = pal$ref, lty = 1L, lwd = 0.85)
      }
      graphics::axis(2L, at = seq_len(nrow(rows)), labels = labels, las = 1L, tick = FALSE, lwd = 0)
      for (i in seq_len(nrow(rows))) {
        .margotrs_draw_ci_point(
          est = rows$estimate[[i]], lo = rows$ci_low[[i]], hi = rows$ci_high[[i]],
          y = i, col = cols[[i]], pch = if (identical(cols[[i]], ref_col)) 22L else 21L,
          ci_avail = ci_avail[[i]], show_ci = show_ci, approx = is_approx,
          lwd = 2.2, cex = 1.50
        )
      }
      .margotrs_plot_header(panel_main, note_parts, pal)
    }

    if (paired) {
      arm_rows <- sub[sub$summary %in% paste0(estimand, c("_reference", "_shifted")), , drop = FALSE]
      diff_row <- sub[sub$summary == paste0(estimand, "_difference"), , drop = FALSE]
      op <- graphics::par(mfrow = c(1L, 2L), mar = c(4.6, 5.8, 3.6, 1.2))
      on.exit(graphics::par(op), add = TRUE)
      arm_lbls <- ifelse(grepl("_shifted$", arm_rows$summary), pol_lbl, ref_lbl)
      arm_cols <- ifelse(grepl("_shifted$", arm_rows$summary), pal$data, ref_col)
      draw_rt_panel(
        arm_rows, arm_lbls, arm_cols,
        paste0(lbl_upper, ci_suffix),
        .margotrs_or(main, paste0(lbl_upper, " by arm"))
      )
      if (nrow(diff_row) == 1L) {
        draw_rt_panel(
          diff_row, "Difference", pal$data,
          paste0(lbl_upper, " contrast", ci_suffix),
          paste0(pol_lbl, " - ", ref_lbl),
          null_zero = TRUE
        )
      }
    } else {
      op <- graphics::par(mar = c(4.6, 6.2, 3.6, 1.4))
      on.exit(graphics::par(op), add = TRUE)
      draw_rt_panel(
        sub, pol_lbl, pal$data,
        paste0(lbl_upper, ci_suffix),
        .margotrs_or(main, paste0(lbl_upper, ": ", pol_lbl))
      )
    }
    return(invisible(x))
  }

  # Horizon curve plots (cumulative_incidence, survival, event_free, difference)
  ef_name <- if (has_comp) "event_free" else "survival"
  base_est <- if (identical(estimand, "cumulative_incidence")) {
    "cumulative_incidence"
  } else if (identical(estimand, "difference")) {
    "cumulative_incidence_difference"
  } else {
    ef_name
  }

  est_df <- x$estimates
  hs <- sort(unique(as.integer(x$horizons)))
  widths <- as.numeric(x$interval_widths)
  non_unit_w <- length(widths) >= max(hs) && any(abs(widths - 1.0) > 1e-12)
  x_vals <- if (non_unit_w) cumsum(widths)[hs] else hs
  if (is.null(xlab)) xlab <- if (non_unit_w) "Follow-up time" else "Horizon"

  val_col <- if (isTRUE(projected)) {
    if (!"projected" %in% names(est_df) || !any(is.finite(est_df$projected))) {
      stop("projected = TRUE requires a fit estimated with monotone_projection = TRUE", call. = FALSE)
    }
    note_parts <- c(note_parts, "PAVA monotone projection (point curve)")
    "projected"
  } else {
    "estimate"
  }
  draw_ci <- isTRUE(show_ci) && identical(val_col, "estimate") && !is_unavail

  op <- graphics::par(mar = c(4.6, 4.8, 3.6, 1.4), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  if (identical(estimand, "difference")) {
    sub <- est_df[est_df$estimand == base_est, , drop = FALSE]
    sub <- sub[match(hs, sub$horizon), , drop = FALSE]
    yv <- sub$estimate
    if (is.null(ylim)) {
      ylim <- .margotrs_plot_range(
        c(yv, if (draw_ci) c(sub$ci_low, sub$ci_high)),
        include = if (isTRUE(show_zero)) 0.0 else numeric(0)
      )
    }
    diff_main <- .margotrs_or(main, paste0("Risk difference: ", pol_lbl, " - ", ref_lbl))
    graphics::plot(
      x_vals, yv, type = "n", ylim = ylim, xaxt = "n",
      xlab = xlab,
      ylab = .margotrs_or(ylab, "Cumulative incidence difference"),
      main = "",
      bty = "l", las = 1L, ...
    )
    graphics::axis(1L, at = x_vals, labels = x_vals)
    if (isTRUE(show_zero)) graphics::abline(h = 0.0, col = pal$ref, lty = 1L, lwd = 0.85)
    if (draw_ci) {
      .margotrs_draw_curve_ribbon(x_vals, sub$ci_low, sub$ci_high, pal$ci_fill, pal$data, approx = is_approx)
    }
    graphics::lines(x_vals, yv, col = pal$data, lwd = 2.0)
    graphics::points(x_vals, yv, pch = 21L, col = if (is_approx) pal$data else "white",
                     bg = if (is_approx) "white" else pal$data, cex = 1.25, lwd = if (is_approx) 1.7 else 1.1)
    .margotrs_plot_header(diff_main, note_parts, pal)
    return(invisible(x))
  }

  pretty_est <- switch(estimand,
    cumulative_incidence = "Cumulative incidence",
    survival = "Survival probability",
    event_free = if (has_comp) "Event-free probability" else "Survival probability"
  )
  if (is.null(ylab)) ylab <- pretty_est

  curves <- if (paired) {
    list(
      list(
        df = est_df[est_df$estimand == paste0(base_est, "_reference"), , drop = FALSE],
        label = ref_lbl, col = ref_col, fill = NULL, outline_only = TRUE, lty = 1L, pch = 22L, lwd = 1.5
      ),
      list(
        df = est_df[est_df$estimand == paste0(base_est, "_shifted"), , drop = FALSE],
        label = pol_lbl, col = pal$data, fill = pal$ci_fill, outline_only = FALSE, lty = 1L, pch = 21L, lwd = 2.0
      )
    )
  } else {
    list(
      list(
        df = est_df[est_df$estimand == base_est, , drop = FALSE],
        label = pol_lbl, col = pal$data, fill = pal$ci_fill, outline_only = FALSE, lty = 1L, pch = 21L, lwd = 2.0
      )
    )
  }
  curves <- lapply(curves, function(crv) {
    crv$df <- crv$df[match(hs, crv$df$horizon), , drop = FALSE]
    crv$y <- crv$df[[val_col]]
    crv
  })
  has_oor <- identical(val_col, "estimate") && any(vapply(curves, function(crv) {
    any(isTRUE(crv$df$out_of_range) | (!is.na(crv$df$out_of_range) & as.logical(crv$df$out_of_range)) |
          (is.finite(crv$y) & (crv$y < 0.0 | crv$y > 1.0)))
  }, logical(1L)))
  if (has_oor) note_parts <- c(note_parts, "raw estimate outside [0, 1]")

  if (is.null(ylim)) {
    all_vals <- unlist(lapply(curves, function(crv) {
      c(crv$y, if (draw_ci) c(crv$df$ci_low, crv$df$ci_high))
    }), use.names = FALSE)
    ylim <- .margotrs_prob_ylim(all_vals)
  }
  default_main <- if (paired) {
    paste0(pretty_est, ": ", pol_lbl, " vs ", ref_lbl)
  } else {
    paste0(pretty_est, ": ", pol_lbl)
  }
  curve_main <- .margotrs_or(main, default_main)
  graphics::plot(
    x_vals, curves[[length(curves)]]$y, type = "n", ylim = ylim, xaxt = "n",
    xlab = xlab, ylab = ylab, main = "",
    bty = "l", las = 1L, ...
  )
  graphics::axis(1L, at = x_vals, labels = x_vals)
  if (draw_ci) {
    for (crv in curves) {
      .margotrs_draw_curve_ribbon(x_vals, crv$df$ci_low, crv$df$ci_high, crv$fill, crv$col,
                                  approx = is_approx, outline_only = isTRUE(crv$outline_only))
    }
  }
  for (crv in curves) {
    graphics::lines(x_vals, crv$y, col = crv$col, lwd = crv$lwd, lty = crv$lty)
  }
  for (crv in curves) {
    if (is_approx) {
      graphics::points(x_vals, crv$y, pch = crv$pch, col = crv$col, bg = "white", cex = 1.15, lwd = 1.6)
    } else {
      graphics::points(x_vals, crv$y, pch = crv$pch, col = "white", bg = "white", cex = 1.35)
      graphics::points(x_vals, crv$y, pch = crv$pch, col = crv$col, bg = crv$col, cex = 1.12, lwd = 1.1)
    }
  }
  if (paired) {
    leg_pos <- if (identical(estimand, "cumulative_incidence")) "topleft" else "bottomleft"
    graphics::legend(
      leg_pos, legend = c(pol_lbl, ref_lbl),
      col = c(pal$data, ref_col), lty = c(1L, 1L), pch = c(21L, 22L),
      pt.bg = if (is_approx) c("white", "white") else c(pal$data, ref_col),
      pt.cex = 1.12, lwd = c(2.0, 1.5), bty = "n", cex = 0.84
    )
  }
  .margotrs_plot_header(curve_main, note_parts, pal)
  invisible(x)
}

#' Diagnostic support plot for an outcome-free LMTP positivity audit
#'
#' Draws a minimal base-R plot of effective sample size (ESS) ratio
#' across exposure occasions for each candidate policy in a
#' `"margotrs_positivity"` object returned by [margotrs_lmtp_positivity()].
#' Solid filled points show exposure-only ESS ratios, hollow points show
#' retention-adjusted ESS ratios when available, and `x` marks policies with
#' blocking support failures. Uses a colourblind-safe policy palette backed by
#' redundant shape and line-type distinctions, restores modified graphical
#' parameters on exit, and uses zero third-party plotting dependencies.
#'
#' @param x A `"margotrs_positivity"` object.
#' @param policy Optional character vector of policy names to include.
#' @param metric ESS ratio metric to plot: `"ess_ratio"` (participant-level
#'   Kish ESS ratio, default) or `"cluster_ess_ratio"` (cluster-level ESS ratio
#'   when clustering was declared).
#' @param show_retention Logical; overlay retention-adjusted ESS ratios when
#'   present in the audit (default `TRUE`).
#' @param main Optional plot title.
#' @param xlab,ylab Optional axis labels.
#' @param ylim Optional length-2 numeric y-axis limits (default `NULL`, spanning
#'   `0` to at least `1` and extending when observed ESS ratios exceed `1`).
#' @param ... Additional graphical arguments passed to [graphics::plot()].
#' @return Invisibly returns `x`.
#' @examples
#' \donttest{
#' run_dir <- file.path(tempdir(), "margotrs-positivity-run")
#' if (dir.exists(run_dir)) {
#'   pos <- margotrs_read(run_dir)
#'   plot(pos)
#' }
#' }
#' @export
plot.margotrs_positivity <- function(
  x,
  policy = NULL,
  metric = c("ess_ratio", "cluster_ess_ratio"),
  show_retention = TRUE,
  main = NULL,
  xlab = NULL,
  ylab = NULL,
  ylim = NULL,
  ...
) {
  metric <- match.arg(metric)
  .margotrs_flag(show_retention, "show_retention")

  sup <- x$diagnostics$support
  if (!is.data.frame(sup) || !nrow(sup)) {
    stop("no support table available in positivity object", call. = FALSE)
  }
  if ("diagnostic" %in% names(sup)) {
    sup <- sup[as.character(sup$diagnostic) == "policy", , drop = FALSE]
  }
  if (!nrow(sup)) {
    stop("no policy-level support rows available to plot", call. = FALSE)
  }

  pol_tab <- if (is.data.frame(x$policies)) x$policies else data.frame(stringsAsFactors = FALSE)
  pol_order <- if (nrow(pol_tab) && "policy_name" %in% names(pol_tab)) {
    as.character(pol_tab$policy_name)
  } else {
    unique(as.character(sup$policy_name))
  }
  if (!is.null(policy)) {
    policy <- as.character(policy)
    missing_pol <- setdiff(policy, pol_order)
    if (length(missing_pol)) {
      stop("policy not found in positivity audit: ", paste(missing_pol, collapse = ", "), call. = FALSE)
    }
    pol_order <- policy
    sup <- sup[as.character(sup$policy_name) %in% pol_order, , drop = FALSE]
  }
  if (!length(pol_order) || !nrow(sup)) {
    stop("no matching policies available to plot", call. = FALSE)
  }

  exp_col <- if (identical(metric, "cluster_ess_ratio")) "exposure_cluster_ess_ratio" else "exposure_ess_ratio"
  ret_col <- if (identical(metric, "cluster_ess_ratio")) "retention_cluster_ess_ratio" else "retention_ess_ratio"
  if (!exp_col %in% names(sup)) {
    stop("column '", exp_col, "' not found in positivity support table", call. = FALSE)
  }
  exp_vals_all <- as.numeric(sup[[exp_col]])
  if (!any(is.finite(exp_vals_all))) {
    stop("no finite ", metric, " values available to plot", call. = FALSE)
  }
  has_ret <- isTRUE(show_retention) && ret_col %in% names(sup) &&
    any(is.finite(as.numeric(sup[[ret_col]])))

  occs <- sort(unique(as.integer(sup$occasion)))
  n_pol <- length(pol_order)
  pal <- .margotrs_plot_palette()
  cols <- .margotrs_fit_inks(n_pol)
  ltys <- rep_len(c(1L, 2L, 4L, 1L, 2L, 4L), n_pol)
  # Matching fillable shapes keep filled (exposure) and hollow (retention) markers paired and crisp.
  pchs <- rep_len(c(21L, 22L, 24L, 23L, 25L), n_pol)

  blocked_pols <- as.character(x$status$blocking_policies)
  if (nrow(pol_tab) && all(c("policy_name", "blocking_reasons") %in% names(pol_tab))) {
    br <- as.character(pol_tab$blocking_reasons)
    blocked_pols <- union(blocked_pols, as.character(pol_tab$policy_name)[!is.na(br) & nzchar(br)])
  }
  blocked_pols <- intersect(blocked_pols, pol_order)

  if (is.null(xlab)) xlab <- "Exposure occasion"
  if (is.null(ylab)) {
    ylab <- if (identical(metric, "cluster_ess_ratio")) {
      "Cluster ESS / baseline cluster ESS"
    } else {
      "ESS / baseline ESS"
    }
  }
  if (is.null(main)) {
    main <- if (n_pol == 1L) paste0("Positivity support: ", pol_order) else "Positivity support across occasions"
  }

  # Keep connecting lines centred on integer occasions and apply a small bounded
  # horizontal offset to points only when retention overlays are drawn.
  min_step <- if (length(occs) >= 2L) min(diff(occs)) else 1.0
  dx <- if (has_ret) min(0.16 * min_step, 0.019 * max(1.0, diff(range(occs)))) else 0.0
  xlim <- if (length(occs) == 1L) {
    c(occs[[1L]] - 0.4, occs[[1L]] + 0.4)
  } else {
    x_pad <- max(2.4 * dx, 0.04 * diff(range(occs)))
    c(min(occs) - x_pad, max(occs) + x_pad)
  }
  user_ylim <- !is.null(ylim)
  if (!user_ylim) {
    all_y <- c(exp_vals_all, if (has_ret) as.numeric(sup[[ret_col]]))
    all_y <- all_y[is.finite(all_y)]
    y_upper <- max(1.0, max(all_y))
    y_axis_top <- if (y_upper > 1.0) max(pretty(c(0.0, y_upper))) else 1.0
    ylim <- c(0.0, y_axis_top)
  }
  op <- graphics::par(mar = c(4.6, 4.8, 3.8, 1.4), tcl = -0.25)
  on.exit(graphics::par(op), add = TRUE)

  # Reserve device-measured headroom above the data axis for the policy legend when using default limits.
  y_span <- max(1e-6, diff(ylim))
  headroom <- 0.0
  if (!user_ylim) {
    pin_h <- graphics::par("pin")[[2L]]
    csi <- graphics::par("csi")
    if (is.finite(pin_h) && pin_h > 0 && is.finite(csi) && csi > 0) {
      leg_frac <- min(0.55, ((n_pol + 0.80) * csi * 0.80) / max(pin_h, 0.5))
      headroom <- y_span * leg_frac / (1.0 - leg_frac)
    } else {
      headroom <- y_span * (0.09 * min(n_pol, 4L) + 0.06)
    }
  }
  ylim_plot <- c(ylim[[1L]], ylim[[2L]] + headroom)

  graphics::plot(
    NA, NA, xlim = xlim, ylim = ylim_plot, xaxt = "n", yaxt = "n",
    xlab = xlab, ylab = ylab, main = "",
    bty = "n", ...
  )
  graphics::axis(1L, at = occs, labels = occs, lwd = 0.75, col = pal$primary)
  y_ticks <- pretty(ylim)
  y_ticks <- y_ticks[y_ticks >= ylim[[1L]] - 1e-9 & y_ticks <= ylim[[2L]] + 1e-9]
  graphics::axis(2L, at = y_ticks, las = 1L, lwd = 0.75, col = pal$primary)
  guide_ticks <- y_ticks[y_ticks > ylim[[1L]] + 1e-9 & abs(y_ticks - 1.0) > 1e-9]
  if (length(guide_ticks)) {
    graphics::abline(h = guide_ticks, col = pal$guide, lwd = 0.65)
  }
  graphics::abline(h = 1.0, col = "#AAAAAA", lty = 3L, lwd = 0.9)

  # Draw exposure trajectories first, then paired markers on top (omitting a second
  # retention stroke avoids doubled/ragged lines when retention closely tracks exposure).
  series <- lapply(seq_len(n_pol), function(i) {
    nm <- pol_order[[i]]
    sub <- sup[as.character(sup$policy_name) == nm, , drop = FALSE]
    sub <- sub[match(occs, as.integer(sub$occasion)), , drop = FALSE]
    list(
      ye = as.numeric(sub[[exp_col]]),
      yr = if (has_ret) as.numeric(sub[[ret_col]]) else NULL,
      is_blk = nm %in% blocked_pols
    )
  })
  for (i in seq_len(n_pol)) {
    si <- series[[i]]
    if (sum(is.finite(si$ye)) >= 2L) {
      graphics::lines(occs, si$ye, col = cols[[i]], lty = ltys[[i]], lwd = 2.1)
    }
  }
  for (i in seq_len(n_pol)) {
    si <- series[[i]]
    if (has_ret && any(is.finite(si$yr))) {
      xr <- occs + dx
      if (si$is_blk) {
        graphics::points(xr, si$yr, pch = 4L, col = cols[[i]], cex = 1.15, lwd = 1.5)
      } else {
        graphics::points(xr, si$yr, pch = pchs[[i]], col = cols[[i]], bg = "white", cex = 1.35, lwd = 1.8)
      }
    }
    if (any(is.finite(si$ye))) {
      xe <- occs - dx
      if (si$is_blk) {
        graphics::points(xe, si$ye, pch = 4L, col = cols[[i]], cex = 1.25, lwd = 1.7)
      } else {
        graphics::points(xe, si$ye, pch = pchs[[i]], col = "white", bg = "white", cex = 1.58)
        graphics::points(xe, si$ye, pch = pchs[[i]], col = cols[[i]], bg = cols[[i]], cex = 1.35, lwd = 1.4)
      }
    }
  }

  # Attach compact per-policy metrics (matching trimmed or untrimmed basis) to legend labels.
  leg_labels <- vapply(pol_order, function(nm) {
    if (!nrow(pol_tab) || !"policy_name" %in% names(pol_tab)) return(nm)
    row_i <- pol_tab[as.character(pol_tab$policy_name) == nm, , drop = FALSE]
    if (!nrow(row_i)) return(nm)
    bits <- character(0)
    use_cap <- "capped_ess" %in% names(row_i) && is.finite(as.numeric(row_i$capped_ess[[1L]]))
    if (use_cap) {
      bits <- c(bits, sprintf("trimmed ESS %.0f", as.numeric(row_i$capped_ess[[1L]])))
    }
    nv_col <- if (use_cap && "capped_paired_n_var" %in% names(row_i) &&
                  is.finite(as.numeric(row_i$capped_paired_n_var[[1L]]))) {
      "capped_paired_n_var"
    } else if ("paired_n_var" %in% names(row_i)) {
      "paired_n_var"
    } else NULL
    if (!is.null(nv_col) && is.finite(as.numeric(row_i[[nv_col]][[1L]]))) {
      bits <- c(bits, sprintf("N_var %.1f", as.numeric(row_i[[nv_col]][[1L]])))
    }
    top_col <- if (use_cap && "capped_paired_top_1pct_d2_share" %in% names(row_i) &&
                   is.finite(as.numeric(row_i$capped_paired_top_1pct_d2_share[[1L]]))) {
      "capped_paired_top_1pct_d2_share"
    } else if ("paired_top_1pct_d2_share" %in% names(row_i)) {
      "paired_top_1pct_d2_share"
    } else NULL
    if (!is.null(top_col) && is.finite(as.numeric(row_i[[top_col]][[1L]]))) {
      bits <- c(bits, sprintf("top 1%% %.0f%%", 100 * as.numeric(row_i[[top_col]][[1L]])))
    }
    if (length(bits)) paste0(nm, " (", paste(bits, collapse = ", "), ")") else nm
  }, character(1L), USE.NAMES = FALSE)

  leg_pos <- if (headroom > 0) "topleft" else "bottomleft"
  graphics::legend(
    leg_pos, legend = leg_labels, col = cols, lty = ltys,
    pch = ifelse(pol_order %in% blocked_pols, 4L, pchs),
    pt.bg = cols, pt.cex = 1.25, pt.lwd = 1.4,
    lwd = 2.0, seg.len = 2.8, bty = "n", cex = 0.80, xpd = NA
  )

  notes <- character(0)
  s_df <- x$diagnostics$summary
  if (is.data.frame(s_df) && nrow(s_df) >= 1L && is.finite(s_df$n_participants[[1L]])) {
    u_txt <- if ("independent_units" %in% names(s_df) && is.finite(s_df$independent_units[[1L]])) {
      sprintf(" (units = %d)", as.integer(s_df$independent_units[[1L]]))
    } else ""
    notes <- c(notes, sprintf("n = %d%s", as.integer(s_df$n_participants[[1L]]), u_txt))
  }
  if (has_ret) notes <- c(notes, "filled = exposure-only, hollow = + retention")
  if (length(blocked_pols)) notes <- c(notes, "x = blocked policy")
  .margotrs_plot_header(main, notes, pal)
  invisible(x)
}
