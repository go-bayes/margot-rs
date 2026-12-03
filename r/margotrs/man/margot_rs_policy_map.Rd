\name{margot_rs_policy_map}
\alias{margot_rs_policy_map}
\alias{margot_rs_policy_risk_ratio_ipsi}
\alias{margot_rs_policy_kernel}
\title{Construct a discrete exogenous exposure policy}
\usage{
margot_rs_policy_map(images = NULL, by_occasion = NULL)

margot_rs_policy_risk_ratio_ipsi(treated_level, delta)

margot_rs_policy_kernel(matrix = NULL, by_occasion = NULL)
}
\arguments{
\item{images}{For each exposure level in the domain, give the integer level the policy assigns.}
\item{by_occasion}{A list with an image vector or a transition matrix for each occasion. Use a shared argument or \code{by_occasion}.}
\item{treated_level}{The treated integer level in a binary exposure domain.}
\item{delta}{A finite positive scalar shared across occasions or a vector with entries for each occasion.}
\item{matrix}{A square numeric matrix with rows and columns in the order of the exposure domain. Each row gives the probabilities of the assigned levels and sums to 1.}
}
\description{Construct tagged policies for the positivity, run and batch input builders.}
\details{The intervention of Díaz and Williams keeps the natural exposure with probability \eqn{1/\delta} for \eqn{\delta>1} and otherwise assigns the treated level. For \eqn{0<\delta<1}, it keeps the natural exposure with probability \eqn{\delta} and otherwise assigns the untreated level. When \eqn{\delta=1}, both levels stay unchanged. The Rust engine applies the policy to fitted exposure masses and averages fitted outcome predictions over the discrete destinations.}
\value{A tagged policy list accepted by the input builders.}
\examples{
margot_rs_policy_map(c(1L, 1L))
margot_rs_policy_risk_ratio_ipsi(1L, c(2, 0.5))
margot_rs_policy_kernel(matrix(c(0.5, 0.5, 0, 1), 2, byrow = TRUE))
}
