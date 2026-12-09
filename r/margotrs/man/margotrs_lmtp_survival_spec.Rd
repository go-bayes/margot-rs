% Generated manually to match R/survival.R
\name{margotrs_lmtp_survival_spec}
\alias{margotrs_lmtp_survival_spec}
\alias{print.margotrs_lmtp_survival_spec}
\title{Specify a discrete-time survival and competing-risks LMTP cohort}
\usage{
margotrs_lmtp_survival_spec(
  data,
  id,
  events,
  competing = NULL,
  exposures = NULL,
  exposure_domain = NULL,
  baseline = character(),
  time_varying = NULL,
  censoring = NULL,
  weight = NULL,
  weight_mechanism = NULL,
  weight_dependencies = NULL,
  cluster = NULL,
  exposure_type = c("discrete", "continuous")
)

\method{print}{margotrs_lmtp_survival_spec}(x, ...)
}
\arguments{
\item{data}{Nonempty \code{data.frame} with unique column names.}

\item{id}{Single column name containing unique non-missing participant IDs.}

\item{events}{Character vector of length \code{tau} (\code{1..64}) naming absorbing
binary \code{0/1} event-of-interest columns \code{Y_1..Y_tau}.}

\item{competing}{Optional character vector of length \code{tau} naming absorbing
binary \code{0/1} competing-event columns \code{D_1..D_tau}, mutually exclusive with
\code{events}.}

\item{exposures}{Either \code{NULL} (censoring-only survival, \code{T_A = 0}) or a
character vector of length \code{1..tau} naming exposures \code{A_1..A_{T_A}}.}

\item{exposure_domain}{Optional integer vector of distinct exposure levels for discrete
exposures (\code{T_A >= 1}).}

\item{baseline}{Character vector of baseline (\code{occasion = 1}) covariate column names.}

\item{time_varying}{Optional list of time-varying covariate character vectors: \code{NULL},
length \code{tau - 1} (occasions \code{2..tau}), or length \code{tau}.}

\item{censoring}{Either \code{NULL} (complete ascertainment through \code{tau}) or a
character vector of length \code{tau} naming binary \code{0/1} or logical
\code{R_2..R_{tau+1}} interval-observation masks.}

\item{weight}{Optional single column name of strictly positive finite baseline population weights.}

\item{weight_mechanism}{Optional \code{"known_baseline_rule"}, \code{"estimated"}, or \code{"unknown"}.}

\item{weight_dependencies}{Character vector of baseline covariates on which the weights depend.}

\item{cluster}{Optional single column name identifying independent sampling clusters.}

\item{exposure_type}{\code{"discrete"} (default) or \code{"continuous"}.}

\item{x}{A \code{"margotrs_lmtp_survival_spec"} object.}

\item{...}{Unused additional arguments.}
}
\value{
An object of class \code{"margotrs_lmtp_survival_spec"}.
}
\description{
Validates participant identifiers, absorbing event indicators, optional mutually
exclusive competing-event indicators, exposures, covariates, interval censoring masks,
baseline weights, and optional clustering once without copying covariate columns.
}
