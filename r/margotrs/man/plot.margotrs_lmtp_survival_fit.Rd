% Generated manually to match R/fit_plots.R
\name{plot.margotrs_lmtp_survival_fit}
\alias{plot.margotrs_lmtp_survival_fit}
\title{Diagnostic plot for a discrete-time survival LMTP fit}
\usage{
\method{plot}{margotrs_lmtp_survival_fit}(
  x,
  estimand = c(
    "cumulative_incidence", "survival", "event_free",
    "difference", "rmtl", "rmst"
  ),
  projected = FALSE,
  show_ci = TRUE,
  show_zero = TRUE,
  allow_degraded = FALSE,
  main = NULL,
  xlab = NULL,
  ylab = NULL,
  ylim = NULL,
  ...
)
}
\arguments{
\item{x}{A \code{"margotrs_lmtp_survival_fit"} object.}

\item{estimand}{Curve or summary to plot: \code{"cumulative_incidence"} (default),
\code{"survival"}, \code{"event_free"}, \code{"difference"} (paired cumulative incidence
difference across horizons), \code{"rmtl"}, or \code{"rmst"}.}

\item{projected}{Logical; for horizon curves (\code{"cumulative_incidence"},
\code{"survival"}, \code{"event_free"}), plot bounded monotone PAVA projected
point curves instead of raw SDR estimates (default \code{FALSE}). Pointwise
Wald ribbons are suppressed when \code{projected = TRUE}. Rejected for
\code{"difference"}, \code{"rmtl"}, and \code{"rmst"}.}

\item{show_ci}{Logical; draw shaded 95\% confidence ribbons (curves) or
interval segments (RMTL/RMST) when available (default \code{TRUE}).}

\item{show_zero}{Logical; draw a null reference line at \code{0} for difference
plots (default \code{TRUE}).}

\item{allow_degraded}{Logical scalar (default \code{FALSE}).}

\item{main}{Optional plot title.}

\item{xlab, ylab}{Optional axis labels.}

\item{ylim}{Optional length-2 numeric y-axis limits.}

\item{...}{Additional graphical arguments passed to \code{\link[graphics:plot]{graphics::plot()}}.}
}
\value{
Invisibly returns \code{x}.
}
\description{
Draws base-R cumulative incidence, survival (or event-free) curves, paired
contrast curves, or right-endpoint RMTL/RMST summaries from a
\code{"margotrs_lmtp_survival_fit"} object returned by \code{\link[=margotrs_lmtp_survival]{margotrs_lmtp_survival()}}.
Restores graphical parameters on exit and uses zero third-party plotting
dependencies.
}
