% Generated manually to match R/fit_plots.R
\name{plot.margotrs_fit}
\alias{plot.margotrs_fit}
\title{Forest plot for an LMTP fit}
\usage{
\method{plot}{margotrs_fit}(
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
)
}
\arguments{
\item{x}{A \code{"margotrs_fit"} object.}

\item{scale}{Estimand scale to plot: \code{"difference"} (default for paired
fits), \code{"ratio"}, or \code{"policy_mean"} (default for single-arm fits).}

\item{policy}{Optional character vector of policy names to include.}

\item{outcome}{Optional character vector of outcome names to include.}

\item{sort}{Row ordering: \code{"none"} (preserve fit order, default) or
\code{"estimate"} (sort outcomes by estimate ascending).}

\item{show_zero}{Logical; draw a vertical null reference line at \code{0}
(\code{"difference"}) or \code{1} (\code{"ratio"}) (default \code{TRUE}).}

\item{allow_partial}{Logical scalar (default \code{FALSE}).}

\item{allow_degraded}{Logical scalar (default \code{FALSE}).}

\item{main}{Optional plot title.}

\item{xlab}{Optional x-axis label.}

\item{xlim}{Optional length-2 numeric x-axis limits.}

\item{...}{Additional graphical arguments passed to \code{\link[graphics:plot]{graphics::plot()}}.}
}
\value{
Invisibly returns \code{x}.
}
\description{
Draws a base-R horizontal forest plot of paired contrasts (\code{"difference"} or
\code{"ratio"}) or \code{"policy_mean"} estimates from a \code{"margotrs_fit"} object
returned by \code{\link[=margotrs_lmtp_paired]{margotrs_lmtp_paired()}} or \code{\link[=margotrs_lmtp_policy_mean]{margotrs_lmtp_policy_mean()}}.
Distinguishes \code{"nominal"}, \code{"approximate_binding_trim"}, and \code{"unavailable"}
intervals visually and restores graphical parameters on exit.
}
