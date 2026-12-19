# load the same definitions as the installed package into the caller's environment
local({
  script_dir <- "r"
  for (i in rev(seq_along(sys.frames()))) {
    loader <- sys.function(i)
    if (identical(loader, base::source) || identical(loader, base::sys.source)) {
      frame <- sys.frame(i)
      path <- if (identical(loader, base::source)) frame$ofile else frame$file
      if (is.character(path)) {
        if (grepl("^file://(localhost/|/|[A-Za-z]:/)", path)) {
          path <- sub("^file://(localhost)?", "", path)
          if (.Platform$OS.type == "windows") path <- sub("^/([A-Za-z]:/)", "\\1", path)
          # base R can open file URLs as literal paths, including percent signs
          if (!file.exists(path)) path <- utils::URLdecode(path)
        } else if (isTRUE(frame$chdir)) {
          path <- basename(path)
        }
        script_dir <- dirname(normalizePath(path, mustWork = TRUE))
      }
      break
    }
  }
  r_files <- c(
    "utils.R", "binary.R", "learners.R", "policies.R", "spec.R", "nested.R",
    "stream_json.R", "execute.R", "workflows.R", "survival.R", "results.R",
    "adapters.R", "heterogeneity.R", "heterogeneity_eval.R",
    "heterogeneity_plots.R", "fit_plots.R", "policy_tree.R"
  )
  sources <- file.path(script_dir, "margotrs", "R", r_files)
  if (!all(file.exists(sources))) {
    stop("Cannot find the margotrs package sources. Install margotrs and call library(margotrs), or source this file from a complete repository checkout.")
  }
  for (file in sources) {
    sys.source(file, envir = parent.env(environment()))
  }
})
