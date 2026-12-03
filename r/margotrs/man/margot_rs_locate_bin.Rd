\name{margot_rs_locate_bin}
\alias{margot_rs_locate_bin}
\title{Find the margot-rs executable}
\description{Resolve an explicit path or command name. With an empty setting, search the system path, then the release and debug build directories relative to the working directory.}
\usage{
margot_rs_locate_bin(bin = Sys.getenv("MARGOT_RS_BIN"))
}
\arguments{
\item{bin}{Executable path or command name, by default the value of \env{MARGOT_RS_BIN}.}
}
\value{An absolute path to an executable file. The function raises an error if it cannot find the executable.}
\examples{
\dontrun{
margot_rs_locate_bin()
}
}
