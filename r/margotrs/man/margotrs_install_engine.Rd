% Generated manually to match R/binary.R
\name{margotrs_install_engine}
\alias{margotrs_install_engine}
\title{Download and verify a prebuilt \code{margot-rs} engine binary}
\usage{
margotrs_install_engine(
  version = paste0("v", .margotrs_pkg_version()),
  dest_dir = .margotrs_default_bin_dir(),
  target = NULL,
  repo = "go-bayes/margot-rs",
  overwrite = FALSE,
  set_env = TRUE,
  quiet = FALSE
)
}
\arguments{
\item{version}{Release tag to download (for example \code{"v0.9.1"}, or \code{"0.9.1"},
which is normalised to \code{"v0.9.1"}). Defaults to the installed \code{margotrs}
package version.}

\item{dest_dir}{Target directory for the installed executable. Defaults to
\code{file.path(tools::R_user_dir("margotrs", "cache"), "bin")}.}

\item{target}{Optional release target triple (\code{"aarch64-apple-darwin"},
\code{"x86_64-apple-darwin"}, \code{"x86_64-unknown-linux-gnu"}, or
\code{"x86_64-pc-windows-msvc"}). Auto-detected from the current platform when
\code{NULL}.}

\item{repo}{GitHub repository slug \code{"owner/repo"} (default
\code{"go-bayes/margot-rs"}).}

\item{overwrite}{Logical scalar; if \code{TRUE}, replace an existing executable in
\code{dest_dir} (default \code{FALSE}).}

\item{set_env}{Logical scalar; if \code{TRUE} (default), set \code{MARGOT_RS_BIN} to
the installed executable path for the current R session.}

\item{quiet}{Logical scalar; suppress download and installation messages
(default \code{FALSE}).}
}
\value{
Invisibly returns the normalised path to the installed executable.
}
\description{
Downloads the prebuilt \code{margot-rs} release archive and \code{SHA256SUMS.txt} from
GitHub Releases, verifies the archive's SHA-256 digest before extraction,
smoke-tests \code{margot-rs --version} (for native-host targets), and installs the
executable into \code{dest_dir} (by default
\code{file.path(tools::R_user_dir("margotrs", "cache"), "bin")}, which \code{margotrs}
discovers automatically in future R sessions without setting
\code{MARGOT_RS_BIN}). Requires no Rust toolchain.
}
