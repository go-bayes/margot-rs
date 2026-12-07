# pure-R streaming column-by-column JSON writer (bounded O(chunk) peak RAM)

.margotrs_write_json <- function(x, path) {
  # jsonlite uses 15 significant digits with digits = NA; request 17 significant digits
  jsonlite::write_json(x, path, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null")
}

.margotrs_read_json <- function(path) {
  jsonlite::read_json(path, simplifyVector = FALSE)
}

.margotrs_write_raw <- function(con, text) {
  writeBin(charToRaw(enc2utf8(text)), con)
}

.margotrs_json_key <- function(k) {
  as.character(jsonlite::toJSON(as.character(k), auto_unbox = TRUE))
}

# stream atomic vectors in fixed chunks so 47k x 512 cohorts stay under ~10 MB R RAM
.margotrs_stream_num_vec <- function(con, x, chunk_size = 2048L) {
  n <- length(x)
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    comma_raw <- charToRaw(",")
    starts <- seq.int(1L, n, by = chunk_size)
    for (k in seq_along(starts)) {
      if (k > 1L) writeBin(comma_raw, con)
      i1 <- starts[[k]]
      i2 <- min(i1 + chunk_size - 1L, n)
      raw_chunk <- charToRaw(as.character(jsonlite::toJSON(x[i1:i2], digits = I(17L), na = "null", auto_unbox = FALSE)))
      # strip surrounding '[' and ']' in raw bytes to avoid extra CHARSXP string interning
      writeBin(raw_chunk[2L:(length(raw_chunk) - 1L)], con)
    }
  }
  .margotrs_write_raw(con, "]")
}

.margotrs_stream_int_vec <- function(con, x, chunk_size = 4096L) {
  n <- length(x)
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    starts <- seq.int(1L, n, by = chunk_size)
    for (k in seq_along(starts)) {
      if (k > 1L) .margotrs_write_raw(con, ",")
      i1 <- starts[[k]]
      i2 <- min(i1 + chunk_size - 1L, n)
      sub_x <- as.integer(x[i1:i2])
      if (anyNA(sub_x)) {
        txt <- ifelse(is.na(sub_x), "null", as.character(sub_x))
        .margotrs_write_raw(con, paste(txt, collapse = ","))
      } else {
        .margotrs_write_raw(con, paste(sub_x, collapse = ","))
      }
    }
  }
  .margotrs_write_raw(con, "]")
}

.margotrs_stream_const_int <- function(con, value, n, chunk_size = 4096L) {
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    val_str <- as.character(as.integer(value))
    full_len <- min(n, chunk_size)
    full_raw <- charToRaw(paste(rep.int(val_str, full_len), collapse = ","))
    comma_raw <- charToRaw(",")
    rem <- n
    first <- TRUE
    while (rem > 0L) {
      if (!first) writeBin(comma_raw, con)
      first <- FALSE
      if (rem >= full_len) {
        writeBin(full_raw, con)
        rem <- rem - full_len
      } else {
        writeBin(charToRaw(paste(rep.int(val_str, rem), collapse = ",")), con)
        rem <- 0L
      }
    }
  }
  .margotrs_write_raw(con, "]")
}

.margotrs_stream_bool_vec <- function(con, x, chunk_size = 4096L) {
  n <- length(x)
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    tokens <- c("false", "true")
    starts <- seq.int(1L, n, by = chunk_size)
    for (k in seq_along(starts)) {
      if (k > 1L) .margotrs_write_raw(con, ",")
      i1 <- starts[[k]]
      i2 <- min(i1 + chunk_size - 1L, n)
      sub_x <- as.logical(x[i1:i2])
      .margotrs_write_raw(con, paste(tokens[as.integer(sub_x) + 1L], collapse = ","))
    }
  }
  .margotrs_write_raw(con, "]")
}

.margotrs_stream_const_true <- function(con, n, chunk_size = 4096L) {
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    full_len <- min(n, chunk_size)
    full_raw <- charToRaw(paste(rep.int("true", full_len), collapse = ","))
    comma_raw <- charToRaw(",")
    rem <- n
    first <- TRUE
    while (rem > 0L) {
      if (!first) writeBin(comma_raw, con)
      first <- FALSE
      if (rem >= full_len) {
        writeBin(full_raw, con)
        rem <- rem - full_len
      } else {
        writeBin(charToRaw(paste(rep.int("true", rem), collapse = ",")), con)
        rem <- 0L
      }
    }
  }
  .margotrs_write_raw(con, "]")
}

.margotrs_stream_const_one <- function(con, n, chunk_size = 4096L) {
  .margotrs_stream_const_int(con, 1L, n, chunk_size = chunk_size)
}

.margotrs_stream_str_vec <- function(con, x, chunk_size = 4096L) {
  n <- length(x)
  .margotrs_write_raw(con, "[")
  if (n > 0L) {
    starts <- seq.int(1L, n, by = chunk_size)
    for (k in seq_along(starts)) {
      if (k > 1L) .margotrs_write_raw(con, ",")
      i1 <- starts[[k]]
      i2 <- min(i1 + chunk_size - 1L, n)
      s <- as.character(jsonlite::toJSON(as.character(x[i1:i2]), auto_unbox = FALSE))
      .margotrs_write_raw(con, substr(s, 2L, nchar(s) - 1L))
    }
  }
  .margotrs_write_raw(con, "]")
}

# stream shared cohort JSON object (used by both batch runs and positivity)
.margotrs_stream_shared_cohort <- function(con, spec, exposure_domain, for_positivity = FALSE,
                                           final_mask = NULL) {
  n <- spec$n_participants
  waves <- spec$waves
  data <- spec$data

  .margotrs_write_raw(con, '{"participant_id":')
  .margotrs_stream_str_vec(con, spec$participant_ids)

  .margotrs_write_raw(con, ',"cluster_id":')
  if (is.null(spec$cluster_ids)) {
    .margotrs_write_raw(con, "null")
  } else {
    .margotrs_stream_str_vec(con, spec$cluster_ids)
  }

  .margotrs_write_raw(con, ',"baseline_population_weight":')
  if (is.null(spec$weight)) {
    .margotrs_stream_const_one(con, n)
  } else {
    .margotrs_stream_num_vec(con, data[[spec$weight]])
  }

  if (identical(spec$exposure_type, "continuous")) {
    .margotrs_write_raw(con, ',"exposure_domain":[],"exposure":[],"exposure_continuous":[')
    for (t in seq_len(waves)) {
      if (t > 1L) .margotrs_write_raw(con, ",")
      .margotrs_stream_num_vec(con, data[[spec$exposures[[t]]]])
    }
    .margotrs_write_raw(con, "]")
  } else {
    .margotrs_write_raw(con, ',"exposure_domain":')
    .margotrs_stream_int_vec(con, exposure_domain)

    .margotrs_write_raw(con, ',"exposure":[')
    if (isTRUE(spec$censoring_only)) {
      .margotrs_stream_const_int(con, 0L, n)
    } else {
      for (t in seq_len(waves)) {
        if (t > 1L) .margotrs_write_raw(con, ",")
        .margotrs_stream_int_vec(con, data[[spec$exposures[[t]]]])
      }
    }
    .margotrs_write_raw(con, "]")
  }

  .margotrs_write_raw(con, ',"covariates":{')
  first_cov <- TRUE
  cov_idx <- 0L
  for (t in seq_len(waves)) {
    for (cname in spec$covariates_by_occasion[[t]]) {
      if (!first_cov) .margotrs_write_raw(con, ",")
      first_cov <- FALSE
      cov_idx <- cov_idx + 1L
      .margotrs_write_raw(con, paste0(.margotrs_json_key(cname), ':{"available_occasion":', t, ',"values":'))
      .margotrs_stream_num_vec(con, data[[cname]])
      .margotrs_write_raw(con, "}")
      if (cov_idx %% 32L == 0L) gc(FALSE)
    }
  }
  .margotrs_write_raw(con, "}")

  .margotrs_write_raw(con, ',"history_map":')
  hm_wire <- lapply(spec$history_map, function(v) I(as.character(v)))
  .margotrs_write_raw(con, as.character(jsonlite::toJSON(hm_wire, auto_unbox = TRUE)))

  .margotrs_write_raw(con, ',"weight_dependencies":')
  .margotrs_write_raw(con, as.character(jsonlite::toJSON(I(as.character(spec$weight_dependencies)), auto_unbox = TRUE)))

  .margotrs_write_raw(con, ',"observation_masks":')
  if (for_positivity) {
    if (is.null(spec$censoring)) {
      .margotrs_write_raw(con, '{"kind":"complete"}')
    } else {
      .margotrs_write_raw(con, '{"kind":"explicit","masks":[')
      .margotrs_stream_const_true(con, n)
      for (col in spec$censoring) {
        .margotrs_write_raw(con, ",")
        .margotrs_stream_bool_vec(con, data[[col]])
      }
      .margotrs_write_raw(con, "]}")
    }
  } else {
    .margotrs_write_raw(con, "[")
    .margotrs_stream_const_true(con, n)
    if (waves > 1L) {
      if (is.null(spec$censoring)) {
        for (t in seq_len(waves - 1L)) {
          .margotrs_write_raw(con, ",")
          .margotrs_stream_const_true(con, n)
        }
      } else {
        for (col in spec$censoring) {
          .margotrs_write_raw(con, ",")
          .margotrs_stream_bool_vec(con, data[[col]])
        }
      }
    }
    .margotrs_write_raw(con, "]")
  }

  # omit original_missingness and observation_reason when NULL (Rust PR #10 fills identical defaults)
  if (!is.null(spec$original_missingness)) {
    .margotrs_write_raw(con, ',"original_missingness":{')
    nms <- names(spec$original_missingness)
    for (i in seq_along(nms)) {
      if (i > 1L) .margotrs_write_raw(con, ",")
      .margotrs_write_raw(con, paste0(.margotrs_json_key(nms[[i]]), ":"))
      .margotrs_stream_str_vec(con, spec$original_missingness[[nms[[i]]]])
    }
    .margotrs_write_raw(con, "}")
  }
  if (!is.null(spec$observation_reason)) {
    .margotrs_write_raw(con, ',"observation_reason":[')
    for (i in seq_along(spec$observation_reason)) {
      if (i > 1L) .margotrs_write_raw(con, ",")
      .margotrs_stream_str_vec(con, spec$observation_reason[[i]])
    }
    .margotrs_write_raw(con, "]")
  }
  if (for_positivity && !is.null(final_mask)) {
    .margotrs_write_raw(con, ',"final_mask":')
    .margotrs_stream_bool_vec(con, final_mask)
  }
  .margotrs_write_raw(con, "}")
}

# serialise ,"shared":{...},"outcomes":[...]} ONCE to a temporary body file reused across all policies
.margotrs_stream_batch_body <- function(body_path, spec, exposure_domain, resolved_outcomes,
                                        shared_kind, learners, single_arm = FALSE) {
  con <- file(body_path, open = "wb")
  on.exit(close(con), add = TRUE)

  .margotrs_write_raw(con, ',"shared":')
  .margotrs_stream_shared_cohort(con, spec, exposure_domain, for_positivity = FALSE)

  .margotrs_write_raw(con, ',"outcomes":[')
  out_df <- resolved_outcomes$out_df
  out_order <- resolved_outcomes$out_order
  entries <- resolved_outcomes$entries
  for (i in seq_along(entries)) {
    if (i > 1L) .margotrs_write_raw(con, ",")
    ent <- entries[[i]]
    y <- ent$name
    yv <- out_df[[y]]
    if (!is.null(out_order)) yv <- yv[out_order]
    fm <- switch(ent$final_mask_source,
      derived = !is.na(yv),
      outcome_data = {
        v <- out_df[[ent$final_mask_col]]
        if (!is.null(out_order)) v <- v[out_order]
        as.logical(v)
      },
      spec_data = as.logical(spec$data[[ent$final_mask_col]])
    )

    .margotrs_write_raw(con, paste0('{"name":', .margotrs_json_key(y),
                                    ',"outcome_kind":', .margotrs_json_key(ent$outcome_kind)))
    if (!is.null(ent$request_risk_ratio)) {
      .margotrs_write_raw(con, paste0(',"request_risk_ratio":', if (isTRUE(ent$request_risk_ratio)) "true" else "false"))
    }
    .margotrs_write_raw(con, ',"final_mask":')
    .margotrs_stream_bool_vec(con, fm)
    .margotrs_write_raw(con, ',"outcome":')
    .margotrs_stream_num_vec(con, yv)
    if (!identical(ent$outcome_kind, shared_kind)) {
      term_lib <- if (identical(ent$outcome_kind, "binary")) learners$binary_outcome else learners$continuous_outcome
      .margotrs_write_raw(con, ',"terminal":')
      .margotrs_write_raw(con, as.character(jsonlite::toJSON(term_lib, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null")))
    }
    if (!is.null(learners$observation_final)) {
      .margotrs_write_raw(con, ',"observation_final":')
      .margotrs_write_raw(con, as.character(jsonlite::toJSON(learners$observation_final, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null")))
    }
    .margotrs_write_raw(con, "}")
  }
  .margotrs_write_raw(con, "]}")
  invisible(body_path)
}

# stream one compiled policy directly to disk (avoids stringifying 60k-row continuous shifts)
.margotrs_stream_policy <- function(con, wire) {
  if (!identical(wire$kind, "shifted_exposure")) {
    .margotrs_write_raw(
      con,
      as.character(jsonlite::toJSON(wire, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null"))
    )
    return(invisible(NULL))
  }
  .margotrs_write_raw(con, '{"kind":"shifted_exposure","values":[')
  vals <- wire$values
  for (t in seq_along(vals)) {
    if (t > 1L) .margotrs_write_raw(con, ",")
    if (is.null(vals[[t]])) {
      .margotrs_write_raw(con, "null")
    } else {
      .margotrs_stream_num_vec(con, vals[[t]])
    }
  }
  .margotrs_write_raw(con, "]")
  if (!is.null(wire$structural_zero)) {
    .margotrs_write_raw(con, ',"structural_zero":[')
    szs <- wire$structural_zero
    for (t in seq_along(szs)) {
      if (t > 1L) .margotrs_write_raw(con, ",")
      if (is.null(szs[[t]])) {
        .margotrs_write_raw(con, "null")
      } else {
        .margotrs_stream_bool_vec(con, szs[[t]])
      }
    }
    .margotrs_write_raw(con, "]")
  }
  if (isTRUE(wire$allow_singular_shift)) {
    .margotrs_write_raw(con, ',"allow_singular_shift":true')
  }
  if (!is.null(wire$label)) {
    .margotrs_write_raw(con, paste0(',"label":', .margotrs_json_key(wire$label)))
  }
  .margotrs_write_raw(con, "}")
  invisible(NULL)
}

# splice a per-policy header onto the pre-serialised shared+outcomes body via chunked binary copy
.margotrs_splice_batch_input <- function(dest_path, header_list, body_path, copy_chunk = 1024L * 1024L) {
  out_con <- file(dest_path, open = "wb")
  on.exit(close(out_con), add = TRUE)
  .margotrs_write_raw(out_con, paste0('{"schema_version":', as.integer(header_list$schema_version)))
  if (!is.null(header_list$policy)) {
    .margotrs_write_raw(out_con, ',"policy":')
    .margotrs_stream_policy(out_con, header_list$policy)
  } else {
    .margotrs_write_raw(out_con, ',"natural":')
    .margotrs_stream_policy(out_con, header_list$natural)
    .margotrs_write_raw(out_con, ',"shift":')
    .margotrs_stream_policy(out_con, header_list$shift)
  }
  .margotrs_write_raw(out_con, ',"config":')
  .margotrs_write_raw(
    out_con,
    as.character(jsonlite::toJSON(header_list$config, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null"))
  )
  in_con <- file(body_path, open = "rb")
  on.exit(close(in_con), add = TRUE)
  repeat {
    buf <- readBin(in_con, what = "raw", n = copy_chunk)
    if (!length(buf)) break
    writeBin(buf, out_con)
  }
  invisible(dest_path)
}

# stream PositivityInput directly to disk
.margotrs_stream_positivity_input <- function(dest_path, spec, exposure_domain, compiled_policies, config,
                                              final_mask = NULL) {
  con <- file(dest_path, open = "wb")
  on.exit(close(con), add = TRUE)
  .margotrs_write_raw(con, '{"schema_version":1,"policies":{')
  pnames <- names(compiled_policies)
  for (i in seq_along(compiled_policies)) {
    if (i > 1L) .margotrs_write_raw(con, ",")
    .margotrs_write_raw(con, paste0(.margotrs_json_key(pnames[[i]]), ":"))
    .margotrs_stream_policy(con, compiled_policies[[i]])
  }
  .margotrs_write_raw(con, '},"config":')
  .margotrs_write_raw(
    con,
    as.character(jsonlite::toJSON(config, auto_unbox = TRUE, digits = I(17L), na = "null", null = "null"))
  )
  .margotrs_write_raw(con, ',"cohort":')
  .margotrs_stream_shared_cohort(con, spec, exposure_domain, for_positivity = TRUE,
                                 final_mask = final_mask)
  .margotrs_write_raw(con, "}")
  invisible(dest_path)
}
