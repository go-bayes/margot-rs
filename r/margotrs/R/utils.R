#' @importFrom grDevices adjustcolor
#' @importFrom graphics abline axis grid legend lines mtext par plot points polygon segments
#' @importFrom jsonlite fromJSON read_json toJSON write_json
#' @importFrom splines ns
#' @importFrom stats pchisq pnorm qnorm quantile setNames var
#' @importFrom tools R_user_dir md5sum
#' @importFrom utils download.file file_test head packageVersion read.csv untar unzip
NULL

# internal validation and path primitives

.margotrs_or <- function(a, b) if (is.null(a)) b else a

.margotrs_col <- function(data, col, label) {
  if (!is.character(col) || length(col) != 1L || is.na(col) || !nzchar(col)) {
    stop(label, " must be a nonempty character column name", call. = FALSE)
  }
  if (!col %in% names(data)) {
    stop(label, " column '", col, "' not found in data", call. = FALSE)
  }
  invisible(col)
}

.margotrs_nested_row_id <- function(person_vals, trial_vals) {
  p_chr <- .margotrs_format_ids(person_vals, "person")
  t_chr <- .margotrs_format_ids(trial_vals, "trial")
  sprintf("%d:%s|%d:%s", nchar(p_chr, type = "bytes"), p_chr, nchar(t_chr, type = "bytes"), t_chr)
}

.margotrs_normalise_trim_scope <- function(trim, trim_scope = NULL) {
  if (is.null(trim_scope) || (length(trim_scope) == 1L && is.na(trim_scope))) {
    return("pooled_all")
  }
  if (!is.character(trim_scope) || length(trim_scope) != 1L || !is.null(dim(trim_scope))) {
    stop("trim_scope must be one of 'pooled_all', 'pooled_positive', 'per_occasion_positive'", call. = FALSE)
  }
  scope <- match.arg(trim_scope, c("pooled_all", "pooled_positive", "per_occasion_positive"))
  if (!is.null(trim) && is.numeric(trim) && length(trim) == 1L && is.finite(trim) && trim == 1) {
    return("pooled_all")
  }
  scope
}

.margotrs_is_true_vec <- function(x) !is.na(x) & as.logical(x)

.margotrs_flag <- function(value, name) {
  if (!is.logical(value) || length(value) != 1L || !is.null(dim(value)) || is.na(value)) {
    stop(name, " must be TRUE or FALSE", call. = FALSE)
  }
  invisible(value)
}

.margotrs_count <- function(value, name, minimum, maximum = .Machine$integer.max) {
  if (!is.numeric(value) || length(value) != 1L || !is.null(dim(value)) || !is.finite(value) ||
      value != trunc(value) || value < minimum || value > maximum) {
    stop(name, " must be a whole number between ", minimum, " and ", maximum, call. = FALSE)
  }
  invisible(value)
}

.margotrs_integer_levels <- function(x) {
  is.numeric(x) && is.null(dim(x)) && length(x) > 0L && all(is.finite(x)) &&
    all(x == trunc(x) & x > -2^31 & x < 2^31)
}

.margotrs_link <- function(path) {
  target <- Sys.readlink(path)
  !is.na(target) & nzchar(target)
}

.margotrs_is_regular_file <- function(path) {
  if (.Platform$OS.type == "unix") {
    return(identical(suppressWarnings(system2("test", c("-f", shQuote(path)))), 0L))
  }
  file_test("-f", path)
}

.margotrs_paths_nest <- function(a, b) {
  split_norm <- function(p) {
    parts <- strsplit(gsub("\\\\", "/", p), "/", fixed = TRUE)[[1L]]
    parts <- parts[nzchar(parts)]
    if (.Platform$OS.type == "windows" || identical(Sys.info()[["sysname"]], "Darwin")) {
      parts <- tolower(parts)
    }
    parts
  }
  pa <- split_norm(a)
  pb <- split_norm(b)
  if (identical(pa, pb)) return(FALSE)
  is_prefix <- function(short, long) {
    length(short) > 0L && length(short) < length(long) && identical(short, long[seq_along(short)])
  }
  is_prefix(pa, pb) || is_prefix(pb, pa)
}

# resolve existing ancestors before appending any new directories
.margotrs_assert_external_dir <- function(path, allow_in_repo = FALSE) {
  .margotrs_flag(allow_in_repo, "allow_in_repo")
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop("expected a directory path", call. = FALSE)
  }
  path <- path.expand(path)
  parts <- character()
  while (!dir.exists(path)) {
    if (file.exists(path) || .margotrs_link(path)) stop("expected a directory at ", path, call. = FALSE)
    parent <- dirname(path)
    if (parent == path) stop("cannot resolve directory ", path, call. = FALSE)
    parts <- c(basename(path), parts)
    path <- parent
  }
  current <- normalizePath(path, mustWork = TRUE)
  for (part in parts) {
    if (part == ".") next
    current <- if (part == "..") dirname(current) else file.path(current, part)
    if (file.exists(current) || .margotrs_link(current)) {
      if (!dir.exists(current)) stop("expected a directory at ", current, call. = FALSE)
      current <- normalizePath(current, mustWork = TRUE)
    }
  }
  ancestor <- current
  while (!allow_in_repo) {
    marker <- file.path(ancestor, ".git")
    if (file.exists(marker) || .margotrs_link(marker)) {
      stop("output inside a Git checkout: ", current, call. = FALSE)
    }
    parent <- dirname(ancestor)
    if (parent == ancestor) break
    ancestor <- parent
  }
  invisible(current)
}

.margotrs_unicode_whitespace <- c(
  0x0009L:0x000DL, 0x0020L, 0x0085L, 0x00A0L, 0x1680L,
  0x2000L:0x200AL, 0x2028L, 0x2029L, 0x202FL, 0x205FL, 0x3000L
)

.margotrs_validate_outcome_name <- function(name) {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) {
    stop("outcome names must be nonempty, trimmed and free of control characters", call. = FALSE)
  }
  cps <- utf8ToInt(enc2utf8(name))
  if (!length(cps) || anyNA(cps) ||
      cps[[1L]] %in% .margotrs_unicode_whitespace ||
      cps[[length(cps)]] %in% .margotrs_unicode_whitespace ||
      any(cps <= 0x1FL | (cps >= 0x7FL & cps <= 0x9FL))) {
    stop("outcome names must be nonempty, trimmed and free of control characters", call. = FALSE)
  }
  if (name == "__batch__") stop("reserved outcome name __batch__", call. = FALSE)
  invisible(name)
}

.margotrs_validate_policy_names <- function(policies, reserved = c(".", "..", "natural", "null")) {
  if (!is.list(policies) || !length(policies)) {
    stop("policies must be a nonempty named list", call. = FALSE)
  }
  nms <- names(policies)
  if (is.null(nms) || anyNA(nms) || any(!nzchar(nms)) || any(trimws(nms) != nms) ||
      any(grepl("\\p{Cc}", enc2utf8(nms), perl = TRUE))) {
    stop("policies must have nonempty, trimmed names without control characters", call. = FALSE)
  }
  if (any(tolower(nms) %in% reserved) || any(startsWith(nms, ".")) ||
      any(grepl("[/\\\\:]", nms))) {
    stop("policy names must be safe directory names and cannot be reserved or start with '.'", call. = FALSE)
  }
  if (anyDuplicated(tolower(nms))) {
    stop("policy names must be unique case-insensitively", call. = FALSE)
  }
  nms
}

.margotrs_format_ids <- function(x, label) {
  if (!(is.character(x) || is.factor(x) || is.numeric(x)) || !is.null(dim(x)) ||
      anyNA(x) || (is.numeric(x) && any(!is.finite(x)))) {
    stop("invalid identifiers in ", label, call. = FALSE)
  }
  out <- if (is.numeric(x)) sprintf("%.17g", x) else as.character(x)
  if (any(!nzchar(out))) stop("invalid identifiers in ", label, call. = FALSE)
  out
}

.margotrs_check_numeric_col <- function(x, label) {
  if (!is.numeric(x) || !is.null(dim(x)) || any(is.infinite(x) | is.nan(x))) {
    stop("expected finite numeric values or NA in ", label, call. = FALSE)
  }
  invisible(x)
}

.margotrs_check_mask_col <- function(x, label) {
  if (!(is.logical(x) || is.numeric(x)) || !is.null(dim(x)) || anyNA(x) || !all(x %in% c(0, 1))) {
    stop("expected complete 0/1 masks in ", label, call. = FALSE)
  }
  as.logical(x)
}

.margotrs_check_library <- function(library, role, outcome_kind = NULL) {
  if (!is.list(library) || !length(library) || !is.null(names(library))) {
    stop("expected an unnamed nonempty list of candidates for ", role, call. = FALSE)
  }
  binary <- c("mean", "logistic", "forest", "hist_gbm", "xbart", "hal")
  real <- c("mean", "ridge", "lasso", "elastic_net", "forest", "hist_gbm", "xbart", "hal")
  allowed <- switch(role,
    exposure = c("mean", "multinomial", "proportional_odds", "forest", "hist_gbm"),
    density_ratio = binary,
    observation = , observation_r3 = , observation_final = binary,
    stage_one = real,
    terminal = if (is.null(outcome_kind)) union(real, binary) else switch(outcome_kind, binary = binary, continuous = real),
    stop("unknown learner role: ", role, call. = FALSE)
  )
  for (j in seq_along(library)) {
    candidate <- library[[j]]
    if (!is.list(candidate) || is.null(candidate[["algorithm"]])) {
      stop("missing algorithm for ", role, " candidate ", j, call. = FALSE)
    }
    raw_alg <- candidate[["algorithm"]]
    is_tagged <- is.list(raw_alg) && length(raw_alg) == 1L
    algorithm <- if (is_tagged) names(raw_alg) else raw_alg
    if (!is.character(algorithm) || length(algorithm) != 1L || !is.null(dim(algorithm)) ||
        is.na(algorithm) || !nzchar(algorithm)) {
      stop("expected one algorithm name for ", role, " candidate ", j, call. = FALSE)
    }
    if (identical(algorithm, "hal")) {
      if (!is_tagged || !is.list(raw_alg[[1L]])) {
        stop("algorithm 'hal' requires a tagged configuration list, e.g. list(hal = list())", call. = FALSE)
      }
      hal_cfg <- raw_alg[[1L]]
      if (length(hal_cfg) > 0L) {
        nms <- names(hal_cfg)
        if (is.null(nms) || anyNA(nms) || any(!nzchar(nms)) || anyDuplicated(nms)) {
          stop("algorithm 'hal' configuration must use unique field names", call. = FALSE)
        }
      }
    }
    if (!algorithm %in% allowed) {
      stop("incompatible algorithm '", algorithm, "' for ", role,
           if (role == "terminal" && !is.null(outcome_kind)) paste0(" (", outcome_kind, ")"),
           call. = FALSE)
    }
    if (!is.null(candidate$penalty_grid)) {
      library[[j]]$penalty_grid$penalties <- I(candidate$penalty_grid$penalties)
    }
  }
  library
}

.margotrs_pkg_version <- function() {
  tryCatch(as.character(utils::packageVersion("margotrs")), error = function(e) "0.11.0")
}

# deterministic 128-bit MD5 digest of participant-keyed (id, weight, cluster)
# so downstream heterogeneity helpers verify weights and clusters per participant
.margotrs_cohort_design_digest <- function(ids, weights = NULL, clusters = NULL) {
  id_chr <- as.character(ids)
  n <- length(id_chr)
  ord <- order(id_chr, method = "radix")
  if (is.unsorted(ord)) {
    id_s <- id_chr[ord]
    w_s <- if (is.null(weights)) rep(1.0, n) else as.numeric(weights)[ord]
    c_s <- if (is.null(clusters)) id_s else as.character(clusters)[ord]
  } else {
    id_s <- id_chr
    w_s <- if (is.null(weights)) rep(1.0, n) else as.numeric(weights)
    c_s <- if (is.null(clusters)) id_s else as.character(clusters)
  }
  tmp <- tempfile("margotrs-design-")
  on.exit(unlink(tmp), add = TRUE)
  writeLines(sprintf("%s\t%.17g\t%s", id_s, w_s, c_s), tmp, sep = "\n", useBytes = TRUE)
  unname(as.character(tools::md5sum(tmp)))
}

# deterministic compact scalar digest for fit identity without embedding EIFs
.margotrs_scalar_signature <- function(parts) {
  txt <- as.character(jsonlite::toJSON(parts, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null"))
  bytes <- as.integer(charToRaw(enc2utf8(txt)))
  # 64-bit split FNV-1a style deterministic fingerprint using two 32-bit lanes
  h1 <- 2166136261
  h2 <- 3735928559
  mod32 <- 4294967296
  for (b in bytes) {
    h1 <- ((h1 * 16777619) + b) %% mod32
    h2 <- ((h2 * 16777213) + b + 31) %% mod32
  }
  sprintf("%08x%08x-%d", as.integer(h1 %% 2147483647), as.integer(h2 %% 2147483647), length(bytes))
}
