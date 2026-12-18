#![forbid(unsafe_code)]

use margot_core::{
    encoding::canonical, schema::MAX_INPUT_BYTES, validate_request_str, OverallStatus, PlanReport,
};
use margot_engine::{
    prune_law_store_with_options, report_export, BatchOutcomeFailure, BatchRunInput, EngineError,
    MultiWaveBatchRunInput, MultiWaveRunInput, MultiWaveSingleArmBatchRunInput,
    MultiWaveSingleArmRunInput, PipelineOptions, PositivityInput, ReportDetail, RunConfig,
    RunInput, SurvivalRunInput,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

const HELP: &str = "margot-rs plan REQUEST.json|- [--out FILE] [--overwrite]
margot-rs run INPUT.json|- [--checkpoint-dir DIR] [--law-store-dir DIR] [--threads N] [--report-detail full|compact|eif|scores] [--out FILE] [--overwrite]
margot-rs run-batch INPUT.json|- [--checkpoint-dir DIR] [--law-store-dir DIR] [--continue-on-outcome-error] [--preflight-failures-json FILE] [--threads N] [--report-detail full|compact|eif|scores] [--out FILE] [--overwrite]
margot-rs run-survival INPUT.json|- [--threads N] [--report-detail full|compact|eif|scores] [--out FILE] [--overwrite]
margot-rs positivity INPUT.json|- [--checkpoint-dir DIR] [--law-store-dir DIR] [--threads N] [--report-detail compact|full] [--out FILE] [--overwrite]
margot-rs prune-law-store DIR [--dry-run] [--stale-builds] [--out FILE] [--overwrite]
margot-rs inspect REPORT.json|- [--format text|json] [--include-eif] [--include-stage-predictions] [--include-scores] [--outcome NAME]
margot-rs export REPORT.json|- --out-dir DIR [--overwrite]
margot-rs --source-digest
margot-rs --version | -V";

#[derive(Default)]
struct Options {
    out: Option<PathBuf>,
    checkpoint_dir: Option<PathBuf>,
    law_store_dir: Option<PathBuf>,
    preflight_failures_json: Option<PathBuf>,
    continue_on_outcome_error: bool,
    dry_run: bool,
    stale_builds: bool,
    include_eif: bool,
    include_stage_predictions: bool,
    include_scores: bool,
    outcome: Option<String>,
    threads: Option<usize>,
    report_detail: Option<ReportDetail>,
    format: Option<String>,
    out_dir: Option<PathBuf>,
    overwrite: bool,
}

fn invalid(error: impl std::fmt::Display) -> EngineError {
    EngineError::Invalid(error.to_string())
}

impl Options {
    fn parse(command: &str, mut args: impl Iterator<Item = String>) -> Result<Self, EngineError> {
        let mut opts = Self::default();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| invalid(format!("expected a value for {flag}")))
            };
            match (command, flag.as_str()) {
                (
                    "plan" | "run" | "run-batch" | "run-survival" | "positivity"
                    | "prune-law-store",
                    "--out",
                ) if opts.out.is_none() => opts.out = Some(value()?.into()),
                (
                    "plan" | "run" | "run-batch" | "run-survival" | "positivity" | "export"
                    | "prune-law-store",
                    "--overwrite",
                ) if !opts.overwrite => opts.overwrite = true,
                ("run" | "run-batch" | "positivity", "--checkpoint-dir")
                    if opts.checkpoint_dir.is_none() =>
                {
                    opts.checkpoint_dir = Some(value()?.into())
                }
                ("run" | "run-batch" | "positivity", "--law-store-dir")
                    if opts.law_store_dir.is_none() =>
                {
                    opts.law_store_dir = Some(value()?.into())
                }
                ("run-batch", "--continue-on-outcome-error") if !opts.continue_on_outcome_error => {
                    opts.continue_on_outcome_error = true;
                }
                ("run-batch", "--preflight-failures-json")
                    if opts.preflight_failures_json.is_none() =>
                {
                    opts.preflight_failures_json = Some(value()?.into());
                }
                ("prune-law-store", "--dry-run") if !opts.dry_run => {
                    opts.dry_run = true;
                }
                ("prune-law-store", "--stale-builds") if !opts.stale_builds => {
                    opts.stale_builds = true;
                }
                ("run" | "run-batch" | "run-survival" | "positivity", "--threads")
                    if opts.threads.is_none() =>
                {
                    opts.threads = Some(
                        value()?
                            .parse::<usize>()
                            .ok()
                            .filter(|n| *n > 0)
                            .ok_or_else(|| invalid("--threads requires a positive integer"))?,
                    );
                }
                ("run" | "run-batch" | "run-survival" | "positivity", "--report-detail")
                    if opts.report_detail.is_none() =>
                {
                    opts.report_detail = Some(match value()?.as_str() {
                        "full" => ReportDetail::Full,
                        "compact" => ReportDetail::Compact,
                        "eif" => ReportDetail::Eif,
                        "scores" => ReportDetail::Scores,
                        _ => {
                            return Err(invalid(
                                "expected --report-detail full, compact, eif or scores",
                            ))
                        }
                    });
                }
                ("inspect", "--format") if opts.format.is_none() => {
                    let format = value()?;
                    if !matches!(format.as_str(), "text" | "json") {
                        return Err(invalid("expected --format text or json"));
                    }
                    opts.format = Some(format);
                }
                ("inspect", "--include-eif") if !opts.include_eif => {
                    opts.include_eif = true;
                }
                ("inspect", "--include-stage-predictions") if !opts.include_stage_predictions => {
                    opts.include_stage_predictions = true;
                }
                ("inspect", "--include-scores") if !opts.include_scores => {
                    opts.include_scores = true;
                }
                ("inspect", "--outcome") if opts.outcome.is_none() => {
                    let raw = args
                        .next()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| invalid("expected a value for --outcome"))?;
                    opts.outcome = Some(raw);
                }
                ("inspect", arg) if arg.starts_with("--outcome=") && opts.outcome.is_none() => {
                    let raw = &arg["--outcome=".len()..];
                    if raw.is_empty() {
                        return Err(invalid("expected a value for --outcome"));
                    }
                    opts.outcome = Some(raw.to_owned());
                }
                ("export", "--out-dir") if opts.out_dir.is_none() => {
                    opts.out_dir = Some(value()?.into())
                }
                _ => {
                    return Err(invalid(format!(
                        "unexpected or repeated option {flag} for {command}"
                    )))
                }
            }
        }
        if (opts.include_eif || opts.include_stage_predictions || opts.include_scores)
            && opts.format.as_deref() != Some("json")
        {
            return Err(invalid(
                "inspect --include-eif, --include-stage-predictions, and --include-scores require --format json",
            ));
        }
        if opts.outcome.is_some()
            && !(opts.include_eif || opts.include_stage_predictions || opts.include_scores)
        {
            return Err(invalid(
                "inspect --outcome requires --include-eif, --include-stage-predictions, or --include-scores",
            ));
        }
        if command == "export" && opts.out_dir.is_none() {
            return Err(invalid("export requires --out-dir DIR"));
        }
        if let Some(path) = &opts.out {
            report_export::check_destination(path, opts.overwrite).map_err(invalid)?;
        }
        Ok(opts)
    }

    fn configure_run(&self, config: &mut RunConfig) {
        if let Some(n) = self.threads {
            config.max_threads = n;
        }
        if let Some(detail) = self.report_detail {
            config.report_detail = detail;
        }
    }

    fn emit_streaming_batch(
        &self,
        stream: impl FnOnce(Option<&Path>, &mut dyn Write) -> Result<bool, EngineError>,
    ) -> Result<bool, EngineError> {
        if let Some(out_path) = &self.out {
            let spill_parent = match out_path.parent() {
                Some(p) if !p.as_os_str().is_empty() => Some(p),
                Some(_) => Some(Path::new(".")),
                None => None,
            };
            report_export::save_streaming(out_path, self.overwrite, |w| stream(spill_parent, w))
        } else {
            let mut out = BufWriter::new(io::stdout().lock());
            let partial = stream(None, &mut out)?;
            writeln!(out).and_then(|()| out.flush()).map_err(invalid)?;
            Ok(partial)
        }
    }

    fn emit(&self, value: &impl Serialize) -> Result<(), EngineError> {
        if let Some(path) = &self.out {
            return report_export::save_json(path, self.overwrite, value).map_err(invalid);
        }
        let mut out = BufWriter::new(io::stdout().lock());
        serde_json::to_writer(&mut out, value).map_err(invalid)?;
        writeln!(out).and_then(|()| out.flush()).map_err(invalid)
    }
}

fn reader(path: &str) -> io::Result<Box<dyn Read>> {
    if path == "-" {
        Ok(Box::new(io::stdin().lock()))
    } else {
        Ok(Box::new(BufReader::with_capacity(
            512 * 1024,
            File::open(path)?,
        )))
    }
}

// Keep stdin replayable even when schema_version follows the cohort.
struct StdinSpool(PathBuf);

impl Drop for StdinSpool {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn open_run_input(path: &str) -> io::Result<(Option<StdinSpool>, BufReader<File>)> {
    if path != "-" {
        return Ok((
            None,
            BufReader::with_capacity(512 * 1024, File::open(path)?),
        ));
    }
    let mut options = OpenOptions::new();
    options.create_new(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut index = 0;
    let (spool, mut file) = loop {
        let path = env::temp_dir().join(format!("margot-stdin-{}-{index}", std::process::id()));
        match options.open(&path) {
            Ok(file) => {
                // Unlink before copying the cohort where open files can be unlinked.
                // Otherwise the guard removes the spool after the reader closes.
                let spool = fs::remove_file(&path).err().map(|_| StdinSpool(path));
                break (spool, file);
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => index += 1,
            Err(error) => return Err(error),
        }
    };
    io::copy(&mut io::stdin().lock(), &mut file)?;
    file.rewind()?;
    Ok((spool, BufReader::with_capacity(512 * 1024, file)))
}

fn execute() -> Result<ExitCode, EngineError> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(|| invalid(HELP))?;
    if command == "--source-digest" {
        println!("{}", env!("MARGOT_SOURCE_DIGEST"));
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(command.as_str(), "--version" | "-V") {
        println!(
            "margot-rs {} (schema {})",
            env!("CARGO_PKG_VERSION"),
            margot_core::SCHEMA_VERSION
        );
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(command.as_str(), "--help" | "-h") {
        println!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    if !matches!(
        command.as_str(),
        "plan"
            | "run"
            | "run-batch"
            | "run-survival"
            | "positivity"
            | "prune-law-store"
            | "inspect"
            | "export"
    ) {
        return Err(invalid(HELP));
    }
    let path = args
        .next()
        .filter(|s| !s.starts_with("--"))
        .ok_or_else(|| invalid("expected an input file or - for stdin"))?;
    let opts = Options::parse(&command, args)?;
    match command.as_str() {
        "plan" => {
            let mut input = String::new();
            let report = match reader(&path).and_then(|r| {
                r.take(MAX_INPUT_BYTES as u64 + 1)
                    .read_to_string(&mut input)
            }) {
                Ok(_) => validate_request_str(&input),
                Err(e) => PlanReport::parse_failure(e.to_string()),
            };
            opts.emit(&canonical(&report))?;
            if report.status == OverallStatus::Invalid {
                return Ok(ExitCode::from(2));
            }
        }
        "prune-law-store" => {
            let report = prune_law_store_with_options(
                &PathBuf::from(&path),
                opts.dry_run,
                opts.stale_builds,
            )?;
            opts.emit(&report)?;
        }
        "run-survival" => {
            let mut input: SurvivalRunInput =
                serde_json::from_reader(reader(&path).map_err(invalid)?).map_err(invalid)?;
            opts.configure_run(&mut input.config.fitting);
            opts.emit(&input.run()?)?;
        }
        "positivity" => {
            let mut input: PositivityInput =
                serde_json::from_reader(reader(&path).map_err(invalid)?).map_err(invalid)?;
            if let Some(threads) = opts.threads {
                input.config.max_threads = threads;
            }
            if let Some(detail) = opts.report_detail {
                input.config.report_detail = detail;
            }
            opts.emit(&input.run_with_options(&PipelineOptions {
                checkpoint_dir: opts.checkpoint_dir.clone(),
                law_store_dir: opts.law_store_dir.clone(),
                continue_on_outcome_error: false,
                preflight_failures: BTreeMap::new(),
            })?)?;
        }
        "run" | "run-batch" => {
            fn present<'de, D: serde::Deserializer<'de>>(de: D) -> Result<bool, D::Error> {
                serde::de::IgnoredAny::deserialize(de)?;
                Ok(true)
            }
            #[derive(Deserialize)]
            struct Version {
                schema_version: u32,
                #[serde(default, deserialize_with = "present")]
                policy: bool,
                #[serde(default, deserialize_with = "present")]
                natural: bool,
                #[serde(default, deserialize_with = "present")]
                shift: bool,
            }
            let (spool, mut input) = open_run_input(&path).map_err(invalid)?;
            let header = serde_json::from_reader::<_, Version>(&mut input).map_err(invalid)?;
            input.rewind().map_err(invalid)?;
            if !matches!(header.schema_version, 1 | 2) {
                return Err(invalid("unsupported run input schema"));
            }
            let single_arm = match (header.policy, header.natural, header.shift) {
                (false, true, true) => false,
                (true, false, false) => true,
                _ => {
                    return Err(invalid(
                        "supply either 'policy' for single-arm estimation or both 'natural' and 'shift' for two-arm estimation",
                    ));
                }
            };
            if single_arm && header.schema_version != 2 {
                return Err(invalid("single-arm estimation requires schema_version 2"));
            }
            let preflight_failures: BTreeMap<String, BatchOutcomeFailure> =
                if let Some(pf_path) = &opts.preflight_failures_json {
                    let bytes = fs::read(pf_path).map_err(invalid)?;
                    serde_json::from_slice(&bytes).map_err(invalid)?
                } else {
                    BTreeMap::new()
                };
            let options = PipelineOptions {
                checkpoint_dir: opts.checkpoint_dir.clone(),
                law_store_dir: opts.law_store_dir.clone(),
                continue_on_outcome_error: opts.continue_on_outcome_error,
                preflight_failures,
            };
            match (command.as_str(), header.schema_version, single_arm) {
                ("run", 1, false) => {
                    let mut input: RunInput = serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config);
                    opts.emit(&input.run_with_options(&options)?)?;
                }
                ("run", 2, false) => {
                    let mut input: MultiWaveRunInput =
                        serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config.fitting);
                    opts.emit(&input.run_with_options(&options)?)?;
                }
                ("run", 2, true) => {
                    let mut input: MultiWaveSingleArmRunInput =
                        serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config.base.fitting);
                    opts.emit(&input.run_with_options(&options)?)?;
                }
                ("run-batch", 1, false) => {
                    let mut input: BatchRunInput =
                        serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config);
                    opts.emit(&input.run_with_options(&options)?)?;
                }
                ("run-batch", 2, false) => {
                    let mut input: MultiWaveBatchRunInput =
                        serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config.fitting);
                    let partial = if input.config.fitting.report_detail.keeps_scores()
                        && input.outcomes.len() > 1
                    {
                        opts.emit_streaming_batch(|parent, mut w| {
                            input.run_streaming_to_writer_in(&options, parent, &mut w)
                        })?
                    } else {
                        let report = input.run_with_options(&options)?;
                        let partial = report.status == "partial";
                        opts.emit(&report)?;
                        partial
                    };
                    if partial {
                        return Ok(ExitCode::from(3));
                    }
                }
                ("run-batch", 2, true) => {
                    let mut input: MultiWaveSingleArmBatchRunInput =
                        serde_json::from_reader(input).map_err(invalid)?;
                    drop(spool);
                    opts.configure_run(&mut input.config.base.fitting);
                    let partial = if input.config.base.fitting.report_detail.keeps_scores()
                        && input.outcomes.len() > 1
                    {
                        opts.emit_streaming_batch(|parent, mut w| {
                            input.run_streaming_to_writer_in(&options, parent, &mut w)
                        })?
                    } else {
                        let report = input.run_with_options(&options)?;
                        let partial = report.status == "partial";
                        opts.emit(&report)?;
                        partial
                    };
                    if partial {
                        return Ok(ExitCode::from(3));
                    }
                }
                _ => return Err(invalid("unsupported run input schema")),
            }
        }
        _ => {
            let (spool, input) = open_run_input(&path).map_err(invalid)?;
            if opts.include_eif || opts.include_stage_predictions || opts.include_scores {
                let mut proj_opts = report_export::ProjectionOptions::default();
                proj_opts.include_eif = opts.include_eif;
                proj_opts.include_stage_predictions = opts.include_stage_predictions;
                proj_opts.include_scores = opts.include_scores;
                proj_opts.only_outcome = opts.outcome.as_deref();
                if proj_opts.only_outcome.is_some() {
                    let mut buf = Vec::new();
                    report_export::write_projection_with_options(input, &mut buf, proj_opts)
                        .map_err(invalid)?;
                    let mut out = BufWriter::with_capacity(256 * 1024, io::stdout().lock());
                    out.write_all(&buf)
                        .and_then(|()| out.flush())
                        .map_err(invalid)?;
                } else {
                    let mut out = BufWriter::with_capacity(256 * 1024, io::stdout().lock());
                    report_export::write_projection_with_options(input, &mut out, proj_opts)
                        .map_err(invalid)?;
                }
                drop(spool);
            } else {
                let summary = report_export::summary_from_reader(input).map_err(invalid)?;
                drop(spool);
                if let Some(dir) = opts.out_dir {
                    report_export::export(&dir, opts.overwrite, &summary).map_err(invalid)?;
                } else if opts.format.as_deref() == Some("json") {
                    opts.emit(&summary)?;
                } else {
                    let mut out = BufWriter::new(io::stdout().lock());
                    report_export::write_text(&mut out, &summary)
                        .and_then(|()| out.flush())
                        .map_err(invalid)?;
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    execute().unwrap_or_else(|error| {
        let degraded = error.degraded_records();
        let payload = if degraded.is_empty() {
            serde_json::json!({"schema_version": 1, "status": "failed", "error": error})
        } else {
            serde_json::json!({
                "schema_version": 1,
                "status": "failed",
                "error": error,
                "degraded_laws": degraded
            })
        };
        let _ = Options::default().emit(&payload);
        ExitCode::from(2)
    })
}
