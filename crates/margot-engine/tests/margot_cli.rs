#![forbid(unsafe_code)]
pub mod common;
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

const COHORT: &[u8] = include_bytes!("../../../fixtures/lmtp-two-wave-synthetic.json");
const PLAN: &[u8] = include_bytes!("../../../fixtures/invented-tuned.json");
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        loop {
            let path = std::env::temp_dir().join(format!(
                "margot-cli-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{e}"),
            }
        }
    }
    fn run(&self, args: &[&str], input: &[u8], code: i32) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_margot-rs"))
            .args(args)
            .current_dir(&self.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(code),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        output
    }
    fn read(&self, path: impl AsRef<Path>) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

#[test]
fn plan_matches_core_and_inspects_conditional_and_invalid_reports() {
    let w = Work::new();
    w.run(&["plan", "-", "--out", "plan.json"], PLAN, 0);
    let bytes = w.read("plan.json");
    let report = json(&bytes);
    let canonical = margot_core::encoding::canonical(&margot_core::validate_request_str(
        std::str::from_utf8(PLAN).unwrap(),
    ));
    assert_eq!(report, canonical);
    let s = json(
        &w.run(&["inspect", "-", "--format", "json"], &bytes, 0)
            .stdout,
    );
    assert_eq!(s["axes"].as_object().unwrap().len(), 9);
    for key in [
        "axes",
        "request_digest",
        "inference",
        "diagnostics",
        "status",
    ] {
        assert_eq!(s[key], report[key]);
    }
    assert_eq!(s["task_counts"], report["graph"]["ledger"]);
    assert_eq!(s["memory_envelope"], report["resources"]);
    assert!(s.get("canonical_request").is_none());
    let text = String::from_utf8(w.run(&["inspect", "plan.json"], &[], 0).stdout).unwrap();
    for label in [
        "conditional_plan",
        "Causal interval",
        "logical",
        "unique",
        "Memory envelope",
        "inference_basis",
    ] {
        assert!(text.contains(label));
    }
    w.run(&["plan", "-", "--out", "plan.json"], b"", 2);
    assert_eq!(bytes, w.read("plan.json"));
    w.run(&["plan", "-", "--out", "plan.json", "--overwrite"], b"{", 2);
    let bad = json(
        &w.run(&["inspect", "plan.json", "--format", "json"], &[], 0)
            .stdout,
    );
    assert_eq!(bad["status"], "invalid");
    assert_eq!(bad["diagnostics"][0]["code"], "request_parse_or_io_error");
    assert!(bad["memory_envelope"].is_null());
    assert!(bad["task_counts"].is_null());
    assert_eq!(
        json(
            &w.run(&["export", "plan.json", "--out-dir", "tables"], &[], 2)
                .stdout
        )["status"],
        "failed"
    );
    assert!(!w.0.join("tables").exists());
}

#[test]
fn run_overrides_threads_resumes_and_protects_saved_reports() {
    let w = Work::new();
    fs::write(w.0.join("input.json"), COHORT).unwrap();
    let args = [
        "run",
        "input.json",
        "--threads",
        "2",
        "--checkpoint-dir",
        "cp",
        "--out",
        "report.json",
    ];
    w.run(&args, &[], 0);
    let bytes = w.read("report.json");
    let first = json(&bytes);
    assert_eq!(first["config"]["max_threads"], 2);
    assert_eq!(first["timings"]["resumed_components"], json!([]));
    assert_eq!(json(&w.run(&args, &[], 2).stdout)["status"], "failed");
    assert_eq!(bytes, w.read("report.json"));
    let mut overwrite = args.to_vec();
    overwrite.push("--overwrite");
    w.run(&overwrite, &[], 0);
    let second = json(&w.read("report.json"));
    for key in ["natural", "shift", "contrast", "learning"] {
        assert_eq!(first[key], second[key]);
    }
    let s = json(
        &w.run(&["inspect", "report.json", "--format", "json"], &[], 0)
            .stdout,
    );
    assert_eq!(s["status"], second["status"]);
    assert_eq!(s["policy_images"], second["policy_images"]);
    assert_eq!(s["estimates"][2]["point"], second["contrast"]["point"]);
    assert_eq!(
        s["estimates"][1]["standard_error"],
        second["shift"]["standard_error"]
    );
    assert_eq!(s["risk_ratio_absence_reason"], "ratio_not_requested");
    assert_eq!(s["estimates"][2]["scale"], "difference");
    let mut requested = second.clone();
    requested["config"]["request_risk_ratio"] = json!(true);
    let inspect = |value: &Value| {
        serde_json::to_value(
            margot_engine::report_export::summary(&serde_json::to_vec(value).unwrap()).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(
        inspect(&requested)["risk_ratio_absence_reason"],
        "ratio_missing_from_report"
    );
    requested["risk_ratio"] = json!({
        "ratio": 2.0, "log_ratio": 2.0_f64.ln(), "log_standard_error": 0.1,
        "confidence_interval": [1.5, 3.0], "interval_unavailable_reasons": []
    });
    let means = inspect(&requested);
    let ratio = &means["estimates"][3];
    let log = &means["estimates"][4];
    assert_eq!(ratio["estimand"], "mean_ratio");
    assert_eq!(ratio["scale"], "ratio");
    assert_eq!(ratio["point"], 2.0);
    assert!(ratio["standard_error"].is_null());
    assert_eq!(ratio["ci_low"], 1.5);
    assert_eq!(ratio["ci_high"], 3.0);
    assert_eq!(log["estimand"], "log_mean_ratio");
    assert_eq!(log["scale"], "log_ratio");
    assert_eq!(log["point"], 2.0_f64.ln());
    assert_eq!(log["standard_error"], 0.1);
    assert_eq!(log["ci_low"], 1.5_f64.ln());
    assert_eq!(log["ci_high"], 3.0_f64.ln());
    requested["risk_ratio"]["confidence_interval"] = json!([0.0, 3.0]);
    assert_eq!(
        inspect(&requested)["estimates"][4]["interval_available"],
        false
    );
    requested["risk_ratio"] = Value::Null;
    requested["config"]["outcome_kind"] = json!("binary");
    requested["config"]["request_risk_ratio"] = json!(false);
    assert_eq!(
        inspect(&requested)["risk_ratio_absence_reason"],
        "ratio_missing_from_report"
    );
    assert_eq!(
        s["timings"]["resumed_components"].as_array().unwrap().len(),
        10
    );
    assert_eq!(
        s["support"][3]["effective_sample_size"],
        second["shift_factors"]["support"][1]["effective_sample_size"]
    );
    assert_eq!(s["support"].as_array().unwrap().len(), 4);
    let text = String::from_utf8(
        w.run(&["inspect", "report.json", "--format", "text"], &[], 0)
            .stdout,
    )
    .unwrap();
    for label in [
        "contrast",
        "95% confidence",
        "Policy images",
        "ESS",
        "zero observed mass",
        "positive above cap",
        "skipped identity exposure law",
        "validation_loss",
        "resumed_components",
    ] {
        assert!(text.contains(label));
    }
    w.run(&["export", "report.json", "--out-dir", "tables"], &[], 0);
    let timings = String::from_utf8(w.read("tables/timings.csv")).unwrap();
    assert!(timings.contains("total,"));
    assert!(timings.contains("resumed_components,,shared_fold_0.json\r\n"));
}

#[test]
fn compact_and_full_reports_have_identical_inspection_and_csv_projections() {
    let w = Work::new();
    let mut input = json(COHORT);
    input["config"]["report_detail"] = json!("compact");
    let bytes = serde_json::to_vec(&input).unwrap();
    let full = json(
        &w.run(&["run", "-", "--report-detail", "full"], &bytes, 0)
            .stdout,
    );
    let mut compact = json(
        &w.run(&["run", "-", "--report-detail", "compact"], COHORT, 0)
            .stdout,
    );
    assert!(full["outer_membership"].as_object().unwrap().len() > 1);
    assert!(compact["outer_membership"].as_object().unwrap().is_empty());
    assert_eq!(compact["config"]["report_detail"], "compact");
    assert!(compact["timings"]["total_seconds"].is_number());
    // Two executions have independent clocks. Project the same measured timings in both.
    compact["timings"] = full["timings"].clone();
    let full = serde_json::to_vec(&full).unwrap();
    let compact = serde_json::to_vec(&compact).unwrap();
    for format in ["text", "json"] {
        let args = ["inspect", "-", "--format", format];
        assert_eq!(
            w.run(&args, &full, 0).stdout,
            w.run(&args, &compact, 0).stdout
        );
    }
    w.run(&["export", "-", "--out-dir", "full"], &full, 0);
    w.run(&["export", "-", "--out-dir", "compact"], &compact, 0);
    for table in [
        "estimates.csv",
        "support.csv",
        "learning.csv",
        "timings.csv",
    ] {
        assert_eq!(
            w.read(Path::new("full").join(table)),
            w.read(Path::new("compact").join(table)),
            "{table}"
        );
    }
}

#[test]
fn binary_tables_copy_estimates_and_quote_multiline_failures() {
    let w = Work::new();
    let mut input = json(COHORT);
    for y in input["cohort"]["outcome"].as_array_mut().unwrap() {
        if !y.is_null() {
            *y = json!(u8::from(y.as_f64().unwrap() >= 2.0));
        }
    }
    input["config"]["outcome_kind"] = json!("binary");
    input["config"]["terminal"] = json!([{"algorithm":"ridge"},{"algorithm":"mean"}]);
    input["config"]["inference"] = json!("point_only");
    input["config"]["record_timings"] = json!(false);
    let mut report = json(
        &w.run(&["run", "-"], &serde_json::to_vec(&input).unwrap(), 0)
            .stdout,
    );
    assert!(report["risk_ratio"]["ratio"].is_number());
    // Exercise report transport with a failure message containing each CSV metacharacter.
    let diagnostic = "fit, \"A\"\r\nfailed";
    let record = report["learning"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["candidates"][0]["failure"].is_string())
        .expect("ridge fails on a binary response");
    assert_eq!(record["candidates"][0]["weight"], 0.0);
    record["candidates"][0]["failure"] = json!(diagnostic);
    let bytes = serde_json::to_vec(&report).unwrap();
    let s = json(
        &w.run(&["inspect", "-", "--format", "json"], &bytes, 0)
            .stdout,
    );
    assert_eq!(s["risk_ratio"], report["risk_ratio"]);
    assert!(s["learning"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["failure_reason"] == diagnostic && r["failed"] == true && r["weight"] == 0.0));
    assert_eq!(s["estimates"][2]["interval_available"], false);
    let text = String::from_utf8(w.run(&["inspect", "-"], &bytes, 0).stdout).unwrap();
    assert!(text.contains("point_only_requested") && text.contains("log_risk_ratio"));
    let args = ["export", "-", "--out-dir", "tables"];
    fs::create_dir(w.0.join("tables")).unwrap();
    fs::write(w.0.join("tables/learning.csv"), b"existing").unwrap();
    w.run(&args, &bytes, 2);
    assert_eq!(w.read("tables/learning.csv"), b"existing");
    assert!(!w.0.join("tables/estimates.csv").exists());
    let mut overwrite = args.to_vec();
    overwrite.push("--overwrite");
    w.run(&overwrite, &bytes, 0);
    let estimates = String::from_utf8(w.read("tables/estimates.csv")).unwrap();
    let header = estimates.lines().next().unwrap();
    assert!(header.starts_with("estimand,point,standard_error,ci_low,ci_high,scale,interval_available,unavailable_reasons,"));
    assert!(header.ends_with("trim,regularisation_status,regularisation_note,max_cumulative_weight_unweighted,max_cumulative_weight_weighted,top_1pct_contrast_variance_share,untrimmed_correction_shift,untrimmed_correction_shift_se"));
    assert_eq!(estimates.lines().count(), 6);
    assert!(estimates.lines().any(|row| row.starts_with(&format!(
        "risk_ratio,{},,,,ratio,",
        report["risk_ratio"]["ratio"]
    ))));
    assert!(estimates.lines().any(|row| row.starts_with(&format!(
        "log_risk_ratio,{},,,,log_ratio,",
        report["risk_ratio"]["log_ratio"]
    ))));
    assert!(estimates.contains("false,point_only_requested"));
    let support = String::from_utf8(w.read("tables/support.csv")).unwrap();
    assert_eq!(support.lines().count(), 5);
    assert!(support.contains("natural,1,32,0,"));
    assert!(support
        .lines()
        .next()
        .unwrap()
        .ends_with("observed,zero_observed_mass,positive_above_cap,skipped_identity_exposure_law,retained_factor_mass_fraction"));
    let learning = String::from_utf8(w.read("tables/learning.csv")).unwrap();
    assert!(learning.contains(",true,\"fit, \"\"A\"\"\r\nfailed\"\r\n"));
    assert_eq!(
        w.read("tables/timings.csv"),
        b"phase,seconds,resumed_component\r\n"
    );
}

#[test]
fn malformed_inputs_versions_and_options_return_structured_errors() {
    let w = Work::new();
    for flag in ["--version", "-V"] {
        let version = w.run(&[flag], &[], 0);
        assert_eq!(
            String::from_utf8(version.stdout).unwrap(),
            format!("margot-rs {} (schema 1)\n", env!("CARGO_PKG_VERSION"))
        );
    }
    fs::create_dir(w.0.join("folder")).unwrap();
    for (args, cause) in [
        (vec!["run", "-", "--out", "-"], "--out cannot be '-'"),
        (
            vec!["run", "-", "--out", "absent/report.json"],
            "cannot stage output",
        ),
        (
            vec!["run", "-", "--out", "folder", "--overwrite"],
            "output is a symlink or non-regular file",
        ),
    ] {
        let error = json(&w.run(&args, &[], 2).stdout);
        assert!(error["error"].to_string().contains(cause), "{error}");
    }
    for (args, data) in [
        (vec!["run", "-"], "{}"),
        (vec!["run", "-", "--threads", "0"], ""),
        (vec!["run", "-", "--threads", "1.5"], ""),
        (vec!["run", "-", "--report-detail", "short"], ""),
        (vec!["run", "-", "--report-detail"], ""),
        (vec!["run", "-", "--out"], ""),
        (vec!["inspect", "-", "--format", "csv"], ""),
        (
            vec!["inspect", "-"],
            r#"{"schema_version":2,"engine_version":"1"}"#,
        ),
        (vec!["export", "-"], ""),
        (vec!["export", "-", "--out-dir", "tables"], "{}"),
    ] {
        let error = json(&w.run(&args, data.as_bytes(), 2).stdout);
        assert_eq!(error["status"], "failed");
        assert_eq!(error["schema_version"], 1);
        assert!(error["error"].is_object());
    }
}

#[test]
fn late_output_conflict_preserves_both_files() {
    use margot_engine::report_export::{check_destination, save_json};
    let w = Work::new();
    let path = w.0.join("report.json");
    check_destination(&path, false).unwrap();
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 0);
    fs::write(&path, b"other writer").unwrap();
    let report = json!({"completed": true});
    let error = save_json(&path, false, &report).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    let message = error.to_string();
    let (_, saved) = message.split_once("completed JSON retained at ").unwrap();
    assert_eq!(json(&fs::read(saved).unwrap()), report);
    assert_eq!(w.read("report.json"), b"other writer");
}

#[test]
fn run_batch_accepts_stdin_and_files_and_emits_inspectable_exportable_runs() {
    let w = Work::new();
    let (mut input, _) = common::batch::inputs();
    input.config.record_timings = true;
    input.outcomes.truncate(2);
    let bytes = serde_json::to_vec(&input).unwrap();
    let args = [
        "run-batch",
        "-",
        "--threads",
        "2",
        "--report-detail",
        "compact",
        "--out",
        "batch.json",
    ];
    w.run(&args, &bytes, 0);
    let saved = w.read("batch.json");
    let batch = json(&saved);
    // Two outer folds, each with its root and two inner splits, each fitting g1, q1 and g2.
    assert_eq!(batch["batch_timings"]["shared_fit_count"], 18);
    assert!(
        batch["batch_timings"]["shared_laws_seconds"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(
        batch["batch_timings"]["per_outcome_seconds"]
            .as_object()
            .unwrap()
            .len(),
        2
    );
    for (i, name) in ["binary_rr", "zscore_continuous"].iter().enumerate() {
        let report = &batch["outcomes"][*name];
        assert_eq!(report["config"]["max_threads"], 2);
        assert_eq!(report["config"]["report_detail"], "compact");
        assert!(report["outer_membership"].as_object().unwrap().is_empty());
        let bytes = serde_json::to_vec(report).unwrap();
        let summary = json(
            &w.run(&["inspect", "-", "--format", "json"], &bytes, 0)
                .stdout,
        );
        assert_eq!(
            summary["estimates"][2]["point"],
            report["contrast"]["point"]
        );
        let dir = format!("tables{i}");
        w.run(&["export", "-", "--out-dir", &dir], &bytes, 0);
        assert!(w.0.join(dir).join("estimates.csv").exists());
    }
    w.run(&args, b"", 2);
    assert_eq!(w.read("batch.json"), saved);
    fs::write(w.0.join("input.json"), bytes).unwrap();
    w.run(
        &[
            "run-batch",
            "input.json",
            "--out",
            "batch.json",
            "--overwrite",
        ],
        &[],
        0,
    );
    for args in [
        vec!["run-batch", "-", "--checkpoint-dir", "cp"],
        vec!["run-batch", "-", "--threads", "0"],
        vec!["run-batch", "-", "--report-detail", "unknown"],
    ] {
        assert_eq!(json(&w.run(&args, b"", 2).stdout)["status"], "failed");
    }
}

fn batch_payload(version: u32, timed: bool) -> Value {
    let mut input = match version {
        1 => serde_json::to_value(common::batch::inputs().0).unwrap(),
        2 => serde_json::to_value(common::batch::three_wave().0).unwrap(),
        _ => unreachable!(),
    };
    input["outcomes"].as_array_mut().unwrap().truncate(2);
    input["config"]["record_timings"] = json!(timed);
    input
}

fn outcome_file(name: &str) -> String {
    use sha2::{Digest, Sha256};
    let hex = format!("{:x}", Sha256::digest(name.as_bytes()));
    format!("outcome_{}.json", &hex[..16])
}

#[test]
fn partial_batch_resume_replays_untimed_bytes_for_both_schemas() {
    for version in [1, 2] {
        let w = Work::new();
        let mut input = batch_payload(version, false);
        input["outcomes"][1]["name"] = json!("../binary, \"rr\"");
        let bytes = serde_json::to_vec(&input).unwrap();
        input["outcomes"].as_array_mut().unwrap().reverse();
        let replay = serde_json::to_vec(&input).unwrap();
        for detail in ["compact", "full"] {
            let args = [
                "run-batch",
                "-",
                "--checkpoint-dir",
                detail,
                "--report-detail",
                detail,
            ];
            let run = |threads: &str, input: &[u8]| {
                let mut options = args.to_vec();
                options.extend(["--threads", threads]);
                w.run(&options, input, 0).stdout
            };
            let original = run("1", &bytes);
            let saved = w.0.join(detail).join(outcome_file("../binary, \"rr\""));
            let retained = fs::read(&saved).unwrap();
            assert_eq!(
                json(&retained)["payload"]["binding"]["name"],
                "../binary, \"rr\""
            );
            fs::remove_file(w.0.join(detail).join(outcome_file("zscore_continuous"))).unwrap();
            assert!(original == run("4", &replay), "{version} {detail}");
            assert!(retained == fs::read(&saved).unwrap());
        }
    }
}

#[test]
fn batch_checkpoints_verify_all_files_before_replacement_or_resume() {
    for version in [1, 2] {
        let w = Work::new();
        let input = batch_payload(version, true);
        let bytes = serde_json::to_vec(&input).unwrap();
        let args = [
            "run-batch",
            "-",
            "--checkpoint-dir",
            "saved",
            "--report-detail",
            "compact",
        ];
        w.run(&args, &bytes, 0);
        let dir = w.0.join("saved");
        let manifest = dir.join("batch_manifest.json");
        let first = dir.join(outcome_file("binary_rr"));
        let second = dir.join(outcome_file("zscore_continuous"));
        let original = [&manifest, &first, &second].map(|p| fs::read(p).unwrap());
        for (field, value) in [("root_seed", json!(13)), ("record_timings", json!(false))] {
            let mut changed = input.clone();
            changed["config"][field] = value;
            let error = json(
                &w.run(&args, &serde_json::to_vec(&changed).unwrap(), 2)
                    .stdout,
            );
            assert!(
                error["error"].get("IncompatibleCheckpoint").is_some(),
                "{error}"
            );
            assert!(original == [&manifest, &first, &second].map(|p| fs::read(p).unwrap()));
        }
        // A changed specification must never turn a damaged file into a cache miss.
        let mut changed = input.clone();
        changed["outcomes"][0]["terminal"] = json!([{"algorithm":"mean"}]);
        let changed = serde_json::to_vec(&changed).unwrap();
        let fail = || {
            let err = json(&w.run(&args, &changed, 2).stdout);
            assert!(err["error"].get("Checkpoint").is_some(), "{err}");
        };
        fs::write(&first, &original[2]).unwrap();
        fail();
        assert_eq!(fs::read(&first).unwrap(), original[2]);
        fs::remove_file(&first).unwrap();
        let mut tampered = json(&original[2]);
        tampered["payload"]["report"]["contrast"]["point"] = json!(9876);
        let mut foreign = input.clone();
        foreign["config"]["root_seed"] = json!(13);
        let mut other_args = args;
        other_args[3] = "other";
        w.run(&other_args, &serde_json::to_vec(&foreign).unwrap(), 0);
        let foreign = w.read(Path::new("other").join(outcome_file("zscore_continuous")));
        for mutated in [
            serde_json::to_vec(&tampered).unwrap(),
            b"{".to_vec(),
            foreign,
        ] {
            fs::write(&second, &mutated).unwrap();
            fail();
            assert!(!first.exists());
            assert_eq!(fs::read(&second).unwrap(), mutated);
        }
        // A valid checksum cannot make a report with the wrong config eligible for resume.
        let mut inconsistent = json(&original[2]);
        inconsistent["payload"]["report"]["config"]["root_seed"] = json!(13);
        let manifest_digest = margot_core::encoding::ordered_digest(&json(&original[0])["payload"]);
        let checksum = margot_core::encoding::ordered_digest(&(
            manifest_digest,
            outcome_file("zscore_continuous"),
            &inconsistent["payload"],
        ));
        inconsistent["checksum"] = json!(checksum);
        fs::write(&second, serde_json::to_vec(&inconsistent).unwrap()).unwrap();
        let err = json(&w.run(&args, &bytes, 2).stdout);
        assert!(err["error"]["Checkpoint"]["cause"]
            .as_str()
            .unwrap()
            .contains("saved report config"));
        assert!(!first.exists());
        #[cfg(unix)]
        {
            let target = w.0.join("real-report.json");
            fs::write(&target, &original[2]).unwrap();
            fs::remove_file(&second).unwrap();
            std::os::unix::fs::symlink(&target, &second).unwrap();
            fail();
            assert_eq!(fs::read_link(&second).unwrap(), target);
            assert_eq!(fs::read(&target).unwrap(), original[2]);
            fs::remove_file(&second).unwrap();
        }
        fs::write(&second, &original[2]).unwrap();
        fs::write(&manifest, b"{}").unwrap();
        fail();
        assert_eq!(fs::read(&manifest).unwrap(), b"{}");
        fs::remove_file(&manifest).unwrap();
        fail();
        assert!(!manifest.exists() && !first.exists());
    }
}

#[test]
fn batch_checkpoints_require_matching_report_detail_in_both_directions() {
    for version in [1, 2] {
        let w = Work::new();
        let bytes = serde_json::to_vec(&batch_payload(version, false)).unwrap();
        for (detail, other) in [("compact", "full"), ("full", "compact")] {
            let mut args = [
                "run-batch",
                "-",
                "--checkpoint-dir",
                detail,
                "--report-detail",
                detail,
            ];
            w.run(&args, &bytes, 0);
            let snapshot = || -> std::collections::BTreeMap<_, _> {
                fs::read_dir(w.0.join(detail))
                    .unwrap()
                    .map(|e| {
                        let e = e.unwrap();
                        (e.file_name(), fs::read(e.path()).unwrap())
                    })
                    .collect()
            };
            let original = snapshot();
            args[5] = other;
            let err = json(&w.run(&args, &bytes, 2).stdout);
            let mismatch = &err["error"]["IncompatibleCheckpoint"];
            assert!(mismatch["expected"].as_str().unwrap().contains(other));
            assert!(mismatch["found"].as_str().unwrap().contains(detail));
            assert!(original == snapshot());
        }
    }
}

#[test]
fn single_and_batch_checkpoint_directories_are_mutually_exclusive() {
    let w = Work::new();
    let batch = serde_json::to_vec(&batch_payload(1, false)).unwrap();
    let single_args = ["run", "-", "--checkpoint-dir", "single"];
    let batch_args = ["run-batch", "-", "--checkpoint-dir", "batch"];
    w.run(&single_args, COHORT, 0);
    w.run(&batch_args, &batch, 0);
    for (command, dir, input, excluded) in [
        ("run", "batch", COHORT, "manifest.json"),
        (
            "run-batch",
            "single",
            batch.as_slice(),
            "batch_manifest.json",
        ),
    ] {
        let err = json(
            &w.run(&[command, "-", "--checkpoint-dir", dir], input, 2)
                .stdout,
        );
        assert!(err["error"]["Checkpoint"]["cause"]
            .as_str()
            .unwrap()
            .contains("separate directories"));
        assert!(!w.0.join(dir).join(excluded).exists());
    }
}

#[test]
fn untimed_batch_exports_only_the_timings_header() {
    for version in [1, 2] {
        let w = Work::new();
        let input = serde_json::to_vec(&batch_payload(version, false)).unwrap();
        let report = w.run(&["run-batch", "-"], &input, 0).stdout;
        w.run(&["export", "-", "--out-dir", "tables"], &report, 0);
        let csv = String::from_utf8(w.read("tables/timings.csv")).unwrap();
        assert_eq!(
            csv.lines().collect::<Vec<_>>(),
            ["outcome,phase,seconds,resumed_component,count"]
        );
    }
}

#[test]
fn inspect_and_export_resumed_batches_project_every_outcome_in_order() {
    for version in [1, 2] {
        let w = Work::new();
        let bytes = serde_json::to_vec(&batch_payload(version, true)).unwrap();
        let args = [
            "run-batch",
            "-",
            "--checkpoint-dir",
            "cp",
            "--report-detail",
            "compact",
        ];
        w.run(&args, &bytes, 0);
        fs::remove_file(w.0.join("cp").join(outcome_file("zscore_continuous"))).unwrap();
        let saved = w.run(&args, &bytes, 0).stdout;
        let batch = json(&saved);
        assert_eq!(
            batch["batch_timings"]["resumed_outcomes"],
            json!(["binary_rr"])
        );
        assert!(batch["batch_timings"]["shared_fit_count"].as_u64().unwrap() > 0);
        let summary = json(
            &w.run(&["inspect", "-", "--format", "json"], &saved, 0)
                .stdout,
        );
        let text = String::from_utf8(w.run(&["inspect", "-"], &saved, 0).stdout).unwrap();
        for term in [
            "binary_rr",
            "zscore_continuous",
            "risk_ratio",
            "95% CI",
            "Resumed outcomes: 1",
        ] {
            assert!(text.contains(term), "{text}");
        }
        w.run(&["export", "-", "--out-dir", "tables"], &saved, 0);
        for (table, first_column) in [
            ("estimates", "estimand"),
            ("support", "arm"),
            ("learning", "fold"),
            ("timings", "phase"),
        ] {
            let csv = String::from_utf8(w.read(format!("tables/{table}.csv"))).unwrap();
            assert!(csv.starts_with(&format!("outcome,{first_column},")));
            if table == "support" {
                assert_eq!(csv.lines().count(), 1 + 2 * 2 * (version as usize + 1));
            }
            if table == "timings" {
                for phase in ["shared_laws", "shared_fit_count", "resumed_outcomes"] {
                    assert!(csv
                        .lines()
                        .any(|row| row.starts_with(&format!("__batch__,{phase},"))));
                }
                continue;
            }
            let mut combined = Vec::new();
            for (name, report) in batch["outcomes"].as_object().unwrap() {
                let single = serde_json::to_vec(report).unwrap();
                let dir = format!("{name}-{table}");
                w.run(&["export", "-", "--out-dir", &dir], &single, 0);
                let reference = String::from_utf8(w.read(format!("{dir}/{table}.csv"))).unwrap();
                combined.extend(
                    reference
                        .lines()
                        .skip(1)
                        .map(|line| format!("{name},{line}")),
                );
                assert_eq!(
                    summary["outcomes"][name]["estimates"][2]["point"],
                    report["contrast"]["point"]
                );
            }
            assert_eq!(csv.lines().skip(1).collect::<Vec<_>>(), combined);
        }
        let resumed_all = json(&w.run(&args, &bytes, 0).stdout);
        assert_eq!(resumed_all["batch_timings"]["shared_fit_count"], 0);
        assert_eq!(resumed_all["outcomes"], batch["outcomes"]);
    }
}

fn permute_participant_columns(value: &mut Value, order: &[usize]) {
    // In these fixtures only participant columns have the full cohort length.
    match value {
        Value::Array(rows) if rows.len() == order.len() => {
            *rows = order.iter().map(|&i| rows[i].clone()).collect();
        }
        Value::Array(columns) => {
            for column in columns {
                permute_participant_columns(column, order);
            }
        }
        Value::Object(columns) => {
            for column in columns.values_mut() {
                permute_participant_columns(column, order);
            }
        }
        _ => {}
    }
}

fn canonical_rows(input: &Value) -> Vec<usize> {
    let ids = input["participant_id"].as_array().unwrap();
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_by_key(|&i| ids[i].as_str().unwrap());
    order
}

#[test]
fn untimed_run_and_batch_reports_and_bindings_ignore_row_permutations() {
    for version in [1, 2] {
        let w = Work::new();
        let bytes = |input: &Value| serde_json::to_vec(input).unwrap();
        let mut run = if version == 1 {
            json(COHORT)
        } else {
            serde_json::to_value(common::multi_wave::input(3, false, 16)).unwrap()
        };
        run["config"].as_object_mut().unwrap().remove("profile");
        run["config"]["trim"] = json!(0.999);
        run["config"]["record_timings"] = json!(false);
        let mut order = canonical_rows(&run["cohort"]);
        permute_participant_columns(&mut run["cohort"], &order);
        let expected = w.run(&["run", "-"], &bytes(&run), 0).stdout;
        let cohort = run["cohort"].clone();
        let digest = if version == 1 {
            margot_core::encoding::ordered_digest(
                &serde_json::from_value::<margot_data::CohortColumns>(cohort).unwrap(),
            )
        } else {
            margot_core::encoding::ordered_digest(
                &serde_json::from_value::<margot_data::MultiWaveCohortColumns>(cohort).unwrap(),
            )
        };
        assert_eq!(json(&expected)["cohort_digest"], digest);
        order = (0..order.len()).rev().collect();
        permute_participant_columns(&mut run["cohort"], &order);
        assert_eq!(w.run(&["run", "-"], &bytes(&run), 0).stdout, expected);

        let mut batch = batch_payload(version, false);
        batch["config"]["trim"] = json!(0.999);
        let order = canonical_rows(&batch["shared"]);
        permute_participant_columns(&mut batch["shared"], &order);
        permute_participant_columns(&mut batch["outcomes"], &order);
        let args = [
            "run-batch",
            "-",
            "--report-detail",
            "compact",
            "--checkpoint-dir",
        ];
        let expected = w
            .run(&[&args[..], &["canonical"]].concat(), &bytes(&batch), 0)
            .stdout;
        let manifest = w.read("canonical/batch_manifest.json");
        assert_eq!(json(&manifest)["payload"]["config"]["trim"], 0.999);
        let shared = batch["shared"].clone();
        let shared_digest = if version == 1 {
            margot_core::encoding::ordered_digest(
                &serde_json::from_value::<margot_engine::BatchSharedCohort>(shared).unwrap(),
            )
        } else {
            margot_core::encoding::ordered_digest(
                &serde_json::from_value::<margot_engine::MultiWaveBatchSharedCohort>(shared)
                    .unwrap(),
            )
        };
        assert_eq!(
            json(&manifest)["payload"]["shared_cohort_digest"],
            shared_digest,
        );
        let mut order: Vec<_> = (0..order.len()).collect();
        order.rotate_left(7);
        order.reverse();
        permute_participant_columns(&mut batch["shared"], &order);
        permute_participant_columns(&mut batch["outcomes"], &order);
        assert_eq!(
            w.run(&[&args[..], &["permuted"]].concat(), &bytes(&batch), 0)
                .stdout,
            expected
        );
        assert_eq!(w.read("permuted/batch_manifest.json"), manifest);
        for name in batch["outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["name"].as_str().unwrap())
        {
            let file = outcome_file(name);
            assert_eq!(
                w.read(format!("canonical/{file}")),
                w.read(format!("permuted/{file}"))
            );
        }
        assert_eq!(
            w.run(&[&args[..], &["canonical"]].concat(), &bytes(&batch), 0)
                .stdout,
            expected
        );

        batch["config"]["trim"] = json!(0.99);
        let failed = w.run(&[&args[..], &["canonical"]].concat(), &bytes(&batch), 2);
        assert!(json(&failed.stdout)["error"]
            .get("IncompatibleCheckpoint")
            .is_some());
    }
}

#[test]
fn run_and_batch_accept_explicit_trim_and_legacy_aliases_in_both_schemas() {
    for version in [1, 2] {
        let version_config = if version == 1 {
            json(COHORT)
        } else {
            serde_json::to_value(common::multi_wave::input(3, false, 16)).unwrap()
        };
        for (command, mut input) in [
            ("run", version_config),
            ("run-batch", batch_payload(version, false)),
        ] {
            let w = Work::new();
            input["config"]["record_timings"] = json!(false);
            let base_config = input["config"].clone();
            let mut submit = |trim: Option<Value>, profile: Option<&str>, code| {
                input["config"] = base_config.clone();
                let config = input["config"].as_object_mut().unwrap();
                config.remove("profile");
                config.remove("trim");
                if let Some(trim) = trim {
                    config.insert("trim".into(), trim);
                }
                if let Some(profile) = profile {
                    config.insert("profile".into(), json!(profile));
                }
                let bytes = serde_json::to_vec(&input).unwrap();
                w.run(&[command, "-", "--report-detail", "compact"], &bytes, code)
                    .stdout
            };
            for (trim, alias) in [(1.0, "uncapped_reference"), (0.99, "pooled_quantile99")] {
                let explicit = submit(Some(json!(trim)), None, 0);
                assert_eq!(explicit, submit(None, Some(alias), 0));
                assert_eq!(explicit, submit(Some(json!(trim)), Some(alias), 0));
                let report = json(&explicit);
                let result = if command == "run" {
                    &report
                } else {
                    &report["outcomes"]["binary_rr"]
                };
                assert_eq!(result["config"]["trim"], trim);
                assert_eq!(
                    result["regularisation_status"],
                    if trim == 1.0 { "untrimmed" } else { "trimmed" }
                );
                assert_eq!(result["regularisation_note"].is_null(), trim == 1.0);
            }
            for (trial, alias, error) in [
                (None, None, "expected trim or profile"),
                (
                    Some(json!(0.999)),
                    Some("pooled_quantile99"),
                    "profile and trim disagree",
                ),
                (Some(json!(0)), None, "trim must be a finite number"),
                (Some(json!(1.01)), None, "trim must be a finite number"),
                (
                    Some(Value::Null),
                    Some("uncapped_reference"),
                    "expected f64",
                ),
            ] {
                let reply = submit(trial, alias, 2);
                assert!(
                    String::from_utf8_lossy(&reply).contains(error),
                    "{command} v{version}: {}",
                    String::from_utf8_lossy(&reply)
                );
            }
        }
    }
}

#[test]
fn inspect_legacy_trimmed_report_omits_synthesised_interval_note() {
    let w = Work::new();
    let mut input = json(COHORT);
    input["config"]
        .as_object_mut()
        .unwrap()
        .insert("profile".into(), json!("pooled_quantile99"));
    let out = w.run(
        &["run", "-", "--report-detail", "compact"],
        &serde_json::to_vec(&input).unwrap(),
        0,
    );
    let mut legacy = json(&out.stdout);
    let obj = legacy.as_object_mut().unwrap();
    obj.remove("regularisation_status");
    obj.remove("regularisation_note");
    obj["config"].as_object_mut().unwrap().remove("trim");
    obj["config"]
        .as_object_mut()
        .unwrap()
        .insert("profile".into(), json!("pooled_quantile99"));
    let summary = json(
        &w.run(
            &["inspect", "-", "--format", "json"],
            &serde_json::to_vec(&legacy).unwrap(),
            0,
        )
        .stdout,
    );
    assert_eq!(summary["trim"], 0.99);
    assert_eq!(summary["regularisation_status"], "trimmed");
    assert!(summary["regularisation_note"].is_null());
}
