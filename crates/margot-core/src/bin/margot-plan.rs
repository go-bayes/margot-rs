#![forbid(unsafe_code)]
use margot_core::{plan_json, schema::MAX_INPUT_BYTES, OverallStatus};
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    process::ExitCode,
};

fn run() -> Result<ExitCode, String> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] || args == ["-h"] {
        println!("margot-plan [plan] [FILE|-] [--summary]\nReads invented planning metadata from stdin by default.");
        return Ok(ExitCode::SUCCESS);
    }
    if args.first().map(String::as_str) == Some("plan") {
        args.remove(0);
    }
    let summary = args.last().map(String::as_str) == Some("--summary");
    if summary {
        args.pop();
    }
    let reader: Box<dyn Read> = match args.as_slice() {
        [] => Box::new(io::stdin().lock()),
        [file] if file == "-" => Box::new(io::stdin().lock()),
        [file] => Box::new(File::open(file).map_err(|e| e.to_string())?),
        _ => return Err("expected a single JSON file or stdin".into()),
    };
    let mut bytes = Vec::new();
    reader
        .take(MAX_INPUT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let report = plan_json(&bytes)?;
    let invalid = report.status == OverallStatus::Invalid;
    let mut value = serde_json::to_value(report).map_err(|e| e.to_string())?;
    if let Some(graph) = value
        .get_mut("graph")
        .and_then(serde_json::Value::as_object_mut)
        .filter(|_| summary)
    {
        for key in ["tasks", "sets", "splits", "fit_reuse_groups"] {
            graph.remove(key);
        }
        graph.insert("detail_omitted".into(), true.into());
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &value).map_err(|e| e.to_string())?;
    writeln!(out).map_err(|e| e.to_string())?;
    Ok(if invalid {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    })
}
fn main() -> ExitCode {
    run().unwrap_or_else(|observed| {
        let report = margot_core::PlanReport::parse_failure(observed);
        let _ = serde_json::to_writer(io::stdout().lock(), &report);
        ExitCode::from(2)
    })
}
