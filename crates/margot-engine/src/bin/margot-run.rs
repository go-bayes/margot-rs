#![forbid(unsafe_code)]
use margot_engine::{EngineError, PipelineOptions, RunInput};
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    process::ExitCode,
};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    if env::args()
        .skip(1)
        .any(|arg| arg == "-h" || arg == "--help")
    {
        println!("margot-run [FILE|-] [--checkpoint-dir DIR]\nRead a version-1 JSON cohort, policy images and pipeline config; write the run report to stdout.");
        return ExitCode::SUCCESS;
    }
    let mut run = || {
        let mut path = None;
        let mut options = PipelineOptions::default();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--checkpoint-dir" if options.checkpoint_dir.is_none() => {
                    let dir = args
                        .next()
                        .filter(|s| !s.is_empty() && !s.starts_with("--"))
                        .ok_or_else(|| {
                            EngineError::Invalid("expected a checkpoint directory".into())
                        })?;
                    options.checkpoint_dir = Some(dir.into());
                }
                _ if path.is_none() && !arg.starts_with("--") => path = Some(arg),
                _ => return Err(EngineError::Invalid(format!("unexpected argument {arg}"))),
            }
        }
        let reader: Box<dyn Read> = match path.as_deref() {
            None | Some("-") => Box::new(io::stdin().lock()),
            Some(file) => {
                Box::new(File::open(file).map_err(|e| EngineError::Invalid(e.to_string()))?)
            }
        };
        let input: RunInput = serde_json::from_reader(io::BufReader::new(reader))
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        input.run_with_options(&options)
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    let (status, write) = match run() {
        Ok(report) => (ExitCode::SUCCESS, serde_json::to_writer(&mut out, &report)),
        Err(error) => (
            ExitCode::from(2),
            serde_json::to_writer(
                &mut out,
                &serde_json::json!({"schema_version":1,"status":"failed","error":error}),
            ),
        ),
    };
    if write.is_err() || writeln!(out).is_err() || out.flush().is_err() {
        ExitCode::FAILURE
    } else {
        status
    }
}
