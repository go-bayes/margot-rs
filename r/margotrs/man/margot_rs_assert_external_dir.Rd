\name{margot_rs_assert_external_dir}
\alias{margot_rs_assert_external_dir}
\title{Check where analysis files will be written}
\description{Resolve existing directories and symbolic links, then check the proposed path and its ancestors for a Git checkout.}
\usage{
margot_rs_assert_external_dir(path, allow_in_repo = FALSE)
}
\arguments{
\item{path}{Directory path, which may include directories yet to be created.}
\item{allow_in_repo}{Logical. Set to true to permit an output directory in a Git checkout, for example when using invented data.}
}
\value{The resolved path, invisibly. A prohibited path raises an error before any directories are created.}
\examples{
outside <- margot_rs_assert_external_dir(tempfile())
}
