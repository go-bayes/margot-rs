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
    assert!(header.ends_with("trim,regularisation_status,regularisation_note,max_cumulative_weight_unweighted,max_cumulative_weight_weighted,top_1pct_contrast_variance_share,untrimmed_correction_shift,untrimmed_correction_shift_se,interval_status,max_unit_contrast_variance_share,contrast_n_var"));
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
    let digest = w.run(&["--source-digest"], &[], 0);
    assert_eq!(
        String::from_utf8(digest.stdout).unwrap().trim(),
        env!("MARGOT_SOURCE_DIGEST")
    );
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
            let snapshot = || -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
                fn collect_files(
                    dir: &std::path::Path,
                    out: &mut std::collections::BTreeMap<PathBuf, Vec<u8>>,
                ) {
                    for entry in fs::read_dir(dir).unwrap() {
                        let path = entry.unwrap().path();
                        if path.is_dir() {
                            collect_files(&path, out);
                        } else {
                            out.insert(path.clone(), fs::read(path).unwrap());
                        }
                    }
                }
                let mut out = std::collections::BTreeMap::new();
                collect_files(&w.0.join(detail), &mut out);
                out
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
        let shared_fits = batch["batch_timings"]["shared_fit_count"].as_u64().unwrap();
        if version == 1 {
            assert!(shared_fits > 0);
        } else {
            assert_eq!(shared_fits, 0);
            assert!(
                batch["batch_timings"]["recovered_shared_laws"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        }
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
            let shared_learning = batch.get("shared_learning").and_then(Value::as_array);
            let shared_libs = batch
                .get("shared_learning_libraries")
                .and_then(Value::as_array);
            for (name, report) in batch["outcomes"].as_object().unwrap() {
                let mut standalone = report.clone();
                if table == "learning" {
                    if let (Some(shared), Some(libs)) = (shared_learning, shared_libs) {
                        // Hydrate batch-hoisted shared_learning back onto the single-outcome copy.
                        let mut merged_libs = libs.clone();
                        let offset = merged_libs.len();
                        if let Some(local_libs) = standalone
                            .get("learning_libraries")
                            .and_then(Value::as_array)
                        {
                            merged_libs.extend(local_libs.iter().cloned());
                        }
                        let mut merged_learning = shared.clone();
                        if let Some(local) = standalone.get("learning").and_then(Value::as_array) {
                            for mut item in local.iter().cloned() {
                                if let Some(id) = item.get("library_id").and_then(Value::as_u64) {
                                    item["library_id"] = json!(id as usize + offset);
                                }
                                merged_learning.push(item);
                            }
                        }
                        standalone["learning_libraries"] = Value::Array(merged_libs);
                        standalone["learning"] = Value::Array(merged_learning);
                    }
                }
                let single = serde_json::to_vec(&standalone).unwrap();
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

fn checkpoint_run(w: &Work, command: &str, dir: &str, input: &Value) -> Vec<u8> {
    w.run(
        &[command, "-", "--checkpoint-dir", dir],
        &serde_json::to_vec(input).unwrap(),
        0,
    )
    .stdout
}

fn checkpoint_laws(w: &Work, dir: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(w.0.join(dir).join("laws").join("v3"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "bin"))
        .collect();
    paths.sort();
    paths
}

fn law_input() -> Value {
    let (_, inputs) = common::batch::three_wave();
    // Include a regression whose predictions vary across discrete destinations.
    let mut input = serde_json::to_value(&inputs[2]).unwrap();
    input["config"]["trim"] = json!(0.99);
    input["config"]["skip_identity_exposure_laws"] = json!(false);
    input["shift"] = json!({"kind": "risk_ratio_ipsi", "treated_level": 1, "delta": 2.0});
    input
}

fn positivity_input(run: &Value) -> Value {
    let mut cohort = run["cohort"].clone();
    let masks = cohort["observation_masks"].as_array_mut().unwrap();
    masks.pop();
    cohort["observation_masks"] = json!({"kind": "explicit", "masks": masks});
    cohort["observation_reason"].as_array_mut().unwrap().pop();
    cohort.as_object_mut().unwrap().remove("outcome");
    cohort["original_missingness"]
        .as_object_mut()
        .unwrap()
        .remove("Y");
    let mut config = json!({});
    for key in [
        "outer_folds",
        "inner_folds",
        "root_seed",
        "combiner",
        "all_zero_policy",
        "exposure",
        "observation",
        "record_timings",
    ] {
        if let Some(value) = run["config"].get(key) {
            config[key] = value.clone();
        }
    }
    config["report_detail"] = json!("full");
    json!({"schema_version": 1, "cohort": cohort, "config": config,
           "policies": {"shift": run["shift"]}})
}

// Three-occasion indexed task names in these fixtures identify each recovered role.
fn law_task_counts(report: &Value) -> [u64; 3] {
    let mut counts = [0; 3];
    for record in report["learning"].as_array().unwrap() {
        let task = record["task"].as_str().unwrap();
        if task.ends_with("/m/3") {
            counts[2] += 1;
        } else if task.ends_with("/q/3") {
            counts[1] += 1;
        } else if task.contains("/g/") || task.contains("/q/") {
            counts[0] += 1;
        }
    }
    counts
}

fn recovered(timings: &Value) -> [u64; 3] {
    [
        "recovered_shared_laws",
        "recovered_terminal_observation_laws",
        "recovered_terminal_outcome_laws",
    ]
    .map(|key| timings[key].as_u64().unwrap())
}

#[test]
fn indexed_checkpoints_replay_cold_warm_and_interrupted_reports_byte_for_byte() {
    let w = Work::new();
    let mut batch = batch_payload(2, false);
    batch["config"]["trim"] = json!(0.99);
    for detail in ["compact", "full"] {
        for (command, mut input) in [("run", law_input()), ("run-batch", batch.clone())] {
            input["config"]["report_detail"] = json!(detail);
            let fresh = w
                .run(&[command, "-"], &serde_json::to_vec(&input).unwrap(), 0)
                .stdout;
            let dir = format!("{command}-{detail}");
            assert_eq!(checkpoint_run(&w, command, &dir, &input), fresh);
            assert_eq!(checkpoint_run(&w, command, &dir, &input), fresh);
            let laws = checkpoint_laws(&w, &dir);
            assert!(laws.len() > 10);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert!(laws.iter().all(|law| {
                    fs::metadata(law).unwrap().permissions().mode() & 0o777 == 0o600
                }));
            }
            for law in laws.iter().step_by(3) {
                fs::remove_file(law).unwrap();
            }
            // A killed writer may leave a private temporary file beside published laws.
            let staged = w.0.join(&dir).join("laws/.margot-interrupted.tmp");
            fs::write(&staged, b"incomplete").unwrap();
            if command == "run-batch" {
                fs::remove_file(w.0.join(&dir).join(outcome_file("binary_rr"))).unwrap();
            }
            assert_eq!(checkpoint_run(&w, command, &dir, &input), fresh);
            assert_eq!(fs::read(staged).unwrap(), b"incomplete");
        }
    }
}

#[test]
fn positivity_and_estimation_share_outer_laws_in_either_row_order_and_depth() {
    let w = Work::new();
    let mut input = law_input();
    let mut audit_input = positivity_input(&input);
    let mut rows = canonical_rows(&input["cohort"]);
    rows.rotate_left(7);
    rows.reverse();
    permute_participant_columns(&mut audit_input["cohort"], &rows);
    let audit = json(&checkpoint_run(&w, "positivity", "cross", &audit_input));
    assert_eq!(checkpoint_laws(&w, "cross").len(), 10);

    for depth in [0, 2] {
        let dir = format!("depth-{depth}");
        checkpoint_run(&w, "positivity", &dir, &audit_input);
        input["config"]["nesting_depth_limit"] = json!(depth);
        input["config"]["record_timings"] = json!(true);
        let fitted = json(&checkpoint_run(&w, "run", &dir, &input));
        assert_eq!(recovered(&fitted["timings"]), [10, 0, 0]);
        assert_eq!(fitted["exposure_content_digest"], audit["cohort_digest"]);
        assert_eq!(
            fitted["exposure_law_digests"],
            audit["exposure_law_digests"]
        );
        input["config"]["record_timings"] = json!(false);
        let cold = w.run(&["run", "-"], &serde_json::to_vec(&input).unwrap(), 0);
        assert_eq!(checkpoint_run(&w, "run", &dir, &input), cold.stdout);
    }

    audit_input["config"]["record_timings"] = json!(true);
    checkpoint_run(&w, "run", "run-first", &input);
    let reverse = json(&checkpoint_run(&w, "positivity", "run-first", &audit_input));
    assert_eq!(reverse["timings"]["recovered_shared_laws"], 10);
}

#[test]
fn indexed_law_keys_isolate_outcomes_and_reuse_shared_nested_fits() {
    let w = Work::new();
    let first = law_input();
    let mut second = first.clone();
    let mut order: Vec<_> = (0..canonical_rows(&first["cohort"]).len()).collect();
    order.reverse();
    for y in second["cohort"]["outcome"].as_array_mut().unwrap() {
        if let Some(value) = y.as_f64() {
            *y = json!(value + 3.0);
        }
    }
    let cold = w.run(&["run", "-"], &serde_json::to_vec(&second).unwrap(), 0);
    permute_participant_columns(&mut second["cohort"], &order);
    let fitted = json(&checkpoint_run(&w, "run", "sequential", &first));
    let [shared, terminal_q, terminal_m] = law_task_counts(&fitted);
    assert!(shared > 10 && terminal_q > 2 && terminal_m > 2);

    second["config"]["record_timings"] = json!(true);
    let warm = json(&checkpoint_run(&w, "run", "sequential", &second));
    assert_eq!(recovered(&warm["timings"]), [shared, terminal_q, 0]);
    assert_eq!(warm["exposure_law_digests"], fitted["exposure_law_digests"]);
    second["config"]["record_timings"] = json!(false);
    assert_eq!(
        checkpoint_run(&w, "run", "sequential", &second),
        cold.stdout
    );

    // A different final reason binds the final q even if the response mask
    // is unchanged. The terminal regression depends only on the mask and Y.
    let reasons = second["cohort"]["observation_reason"][2]
        .as_array_mut()
        .unwrap();
    let changed = reasons.iter_mut().find(|r| **r == "lost").unwrap();
    *changed = json!("item_missing");
    second["config"]["record_timings"] = json!(true);
    let reason = json(&checkpoint_run(&w, "run", "sequential", &second));
    assert_eq!(recovered(&reason["timings"]), [shared, 0, terminal_m]);

    let row = second["cohort"]["outcome"]
        .as_array()
        .unwrap()
        .iter()
        .position(|y| !y.is_null())
        .unwrap();
    second["cohort"]["outcome"][row] = Value::Null;
    second["cohort"]["observation_masks"][3][row] = json!(false);
    second["cohort"]["observation_reason"][2][row] = json!("item_missing");
    second["cohort"]["original_missingness"]["Y"][row] = json!("item_missing");
    let mask = json(&checkpoint_run(&w, "run", "sequential", &second));
    assert_eq!(recovered(&mask["timings"]), [shared, 0, 0]);
}

#[test]
fn trim_and_policy_changes_reuse_compatible_laws_and_terminal_predictions() {
    let w = Work::new();
    let mut input = law_input();
    let cap99 = json(&checkpoint_run(&w, "run", "trimmed", &input));
    let cap99_counts = law_task_counts(&cap99);
    assert!(cap99_counts[0] > 10 && cap99_counts[2] > 2);

    for trim in [0.999, 1.0] {
        input["config"]["trim"] = json!(trim);
        input["config"]["record_timings"] = json!(true);
        // Change the kernel and the skip option while still fitting every outer g.
        input["shift"]["delta"] = json!(0.5);
        input["config"]["skip_identity_exposure_laws"] = json!(true);
        let warm = json(&checkpoint_run(&w, "run", "trimmed", &input));
        let counts = law_task_counts(&warm);
        assert_eq!(recovered(&warm["timings"]), counts);
        assert_eq!(counts[2], cap99_counts[2]);
        input["config"]["record_timings"] = json!(false);
        let cold = w.run(&["run", "-"], &serde_json::to_vec(&input).unwrap(), 0);
        assert_eq!(checkpoint_run(&w, "run", "trimmed", &input), cold.stdout);
    }

    let untrimmed = json(&checkpoint_run(&w, "run", "untrimmed", &input));
    let untrimmed_counts = law_task_counts(&untrimmed);
    assert!(untrimmed_counts[0] < cap99_counts[0]);
    input["config"]["trim"] = json!(0.99);
    input["config"]["record_timings"] = json!(true);
    let filled = json(&checkpoint_run(&w, "run", "untrimmed", &input));
    assert_eq!(law_task_counts(&filled), cap99_counts);
    assert_eq!(recovered(&filled["timings"]), untrimmed_counts);
}

#[test]
fn trim_scope_changes_reuse_shared_laws_and_match_cold_bytes() {
    let w = Work::new();
    let mut input = law_input();
    input["config"]["trim"] = json!(1.0);
    input["config"]["record_timings"] = json!(true);
    let untrimmed = json(&checkpoint_run(&w, "run", "scope-store", &input));
    let untrimmed_counts = law_task_counts(&untrimmed);

    for scope in ["pooled_all", "pooled_positive", "per_occasion_positive"] {
        input["config"]["trim"] = json!(0.99);
        input["config"]["trim_scope"] = json!(scope);
        input["config"]["record_timings"] = json!(true);
        let warm = json(&checkpoint_run(&w, "run", "scope-store", &input));
        let rec = recovered(&warm["timings"]);
        // Exposure, observation, and terminal outcome laws recover from the shared store.
        assert!(rec[0] >= untrimmed_counts[0]);
        assert!(rec[1] >= untrimmed_counts[1]);
        assert_eq!(rec[2], untrimmed_counts[2]);
        input["config"]["record_timings"] = json!(false);
        let cold = w.run(&["run", "-"], &serde_json::to_vec(&input).unwrap(), 0);
        assert_eq!(
            checkpoint_run(&w, "run", "scope-store", &input),
            cold.stdout
        );
    }
}

fn parse_binary_law(bytes: &[u8]) -> (Value, Vec<f64>, Vec<f64>) {
    assert!(bytes.len() >= 44 && &bytes[0..4] == b"MGLW");
    let meta_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    let meta_end = 44 + meta_len;
    let meta: Value = serde_json::from_slice(&bytes[44..meta_end]).unwrap();
    let mut cursor = meta_end;
    let read_vec = |cursor: &mut usize| {
        let count = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap()) as usize;
        *cursor += 8;
        let end = *cursor + count * 8;
        let vals: Vec<f64> = bytes[*cursor..end]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        *cursor = end;
        vals
    };
    let v0 = read_vec(&mut cursor);
    let v1 = read_vec(&mut cursor);
    assert_eq!(cursor, bytes.len());
    (meta, v0, v1)
}

fn encode_binary_law_frame(
    meta: &Value,
    v0: &[f64],
    v1: &[f64],
    corrupt_checksum: bool,
) -> Vec<u8> {
    let meta_bytes = serde_json::to_vec(meta).unwrap();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"MGLW");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&[0u8; 32]);
    buf.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    for &v in v0 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
    for &v in v1 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let mut hash = margot_core::encoding::sha256_bytes(&buf[40..]);
    if corrupt_checksum {
        hash[0] ^= 0xff;
    }
    buf[8..40].copy_from_slice(&hash);
    buf
}

#[test]
fn checkpoint_changes_miss_for_changed_inputs_and_upgrade_report_detail_in_place() {
    let w = Work::new();
    let full_input = law_input();
    let mut compact = full_input.clone();
    compact["config"]["report_detail"] = json!("compact");
    let fresh_compact = checkpoint_run(&w, "run", "detail", &compact);
    let paths = checkpoint_laws(&w, "detail");
    let envelopes = || {
        paths
            .iter()
            .map(|p| parse_binary_law(&fs::read(p).unwrap()).0)
            .collect::<Vec<_>>()
    };
    assert!(envelopes().iter().all(|e| e["report_detail"] == "compact"));

    let mut timed = full_input.clone();
    timed["config"]["record_timings"] = json!(true);
    let upgraded = json(&checkpoint_run(&w, "run", "detail", &timed));
    let counts = law_task_counts(&upgraded);
    assert_eq!(recovered(&upgraded["timings"]), [0; 3]);
    assert_eq!(checkpoint_laws(&w, "detail"), paths);
    assert!(envelopes().iter().all(|e| e["report_detail"] == "full"));

    let stored: Vec<_> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    compact["config"]["record_timings"] = json!(true);
    let projected = json(&checkpoint_run(&w, "run", "detail", &compact));
    assert_eq!(recovered(&projected["timings"]), counts);
    assert!(projected["learning"].as_array().unwrap().iter().all(|fit| {
        fit.get("inner_membership").is_none()
            && fit["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .all(|c| c.get("validation_predictions").is_none())
    }));
    compact["config"]["record_timings"] = json!(false);
    assert_eq!(checkpoint_run(&w, "run", "detail", &compact), fresh_compact);
    assert!(paths
        .iter()
        .zip(stored)
        .all(|(p, bytes)| fs::read(p).unwrap() == bytes));

    for change in [
        "covariate",
        "weight",
        "fold",
        "inner fold",
        "seed",
        "learner",
    ] {
        let mut input = timed.clone();
        match change {
            "covariate" => input["cohort"]["covariates"]["W"]["values"][0] = json!(4.0),
            "weight" => input["cohort"]["baseline_population_weight"][0] = json!(1.5),
            "fold" => input["config"]["outer_folds"] = json!(3),
            "inner fold" => input["config"]["inner_folds"] = json!(3),
            "seed" => input["config"]["root_seed"] = json!(2026),
            "learner" => {
                input["config"]["exposure"] = json!([
                    {"algorithm": "mean"}, {"algorithm": "multinomial"}
                ])
            }
            _ => unreachable!(),
        }
        let actual = json(&checkpoint_run(&w, "run", "detail", &input));
        let expected = if change == "learner" {
            let q_early = actual["learning"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| {
                    let task = r["task"].as_str().unwrap();
                    task.ends_with("/q/1") || task.ends_with("/q/2")
                })
                .count() as u64;
            [q_early, counts[1], counts[2]]
        } else {
            [0; 3]
        };
        assert_eq!(recovered(&actual["timings"]), expected, "{change}");
        input["config"]["record_timings"] = json!(false);
        let cold = w.run(&["run", "-"], &serde_json::to_vec(&input).unwrap(), 0);
        assert_eq!(checkpoint_run(&w, "run", "detail", &input), cold.stdout);
    }
}

#[test]
fn corrupt_penalty_split_law_aborts_with_an_untuned_candidate_available() {
    let w = Work::new();
    let mut input = law_input();
    input["config"]["stage_one"] = json!([
        {"algorithm": "mean"},
        {"algorithm": "ridge", "penalty_grid": {"folds": 2, "penalties": [0.1, 0.001]}}
    ]);
    checkpoint_run(&w, "run", "tuned", &input);
    let law = checkpoint_laws(&w, "tuned")
        .into_iter()
        .find(|path| {
            let (meta, _, _) = parse_binary_law(&fs::read(path).unwrap());
            let task = meta["record"]["task"].as_str().unwrap();
            task.starts_with("outer/0/inner/0/penalty/2/0/") && task.ends_with("/m/3")
        })
        .expect("terminal law used only by the ridge penalty split");
    fs::write(&law, b"corrupt law").unwrap();
    let output = w.run(
        &["run", "-", "--checkpoint-dir", "tuned"],
        &serde_json::to_vec(&input).unwrap(),
        2,
    );
    assert_eq!(
        json(&output.stdout)["error"]["Checkpoint"]["component"],
        law.file_name().unwrap().to_str().unwrap()
    );
}

#[test]
fn indexed_checkpoint_corruption_and_legacy_collision_are_structured_errors() {
    let w = Work::new();
    let input = law_input();
    let bytes = serde_json::to_vec(&input).unwrap();
    checkpoint_run(&w, "run", "checked", &input);
    let files = checkpoint_laws(&w, "checked");
    for case in [
        "checksum",
        "wrong key",
        "coverage",
        "length",
        "g probability",
        "q probability",
        "bad magic",
        "truncated",
    ] {
        let path = files
            .iter()
            .find(|p| {
                let (meta, _, _) = parse_binary_law(&fs::read(p).unwrap());
                let task = meta["record"]["task"].as_str().unwrap();
                if case == "q probability" {
                    task.ends_with("/q/3")
                } else {
                    task.ends_with("/g/1")
                }
            })
            .unwrap();
        let original = fs::read(path).unwrap();
        let damaged = match case {
            "bad magic" => {
                let mut b = original.clone();
                b[0] = b'X';
                b
            }
            "truncated" => original[..20].to_vec(),
            _ => {
                let (mut meta, v0, mut v1) = parse_binary_law(&original);
                match case {
                    "checksum" => {}
                    "wrong key" => meta["key_digest"] = json!("wrong key"),
                    "coverage" => meta["row_digests"][1] = json!("wrong rows"),
                    "length" => {
                        v1.pop();
                    }
                    "g probability" | "q probability" => {
                        v1[0] = 2.0;
                    }
                    _ => unreachable!(),
                }
                encode_binary_law_frame(&meta, &v0, &v1, case == "checksum")
            }
        };
        fs::write(path, &damaged).unwrap();
        let failed = w.run(&["run", "-", "--checkpoint-dir", "checked"], &bytes, 2);
        let error = json(&failed.stdout);
        let cause = error["error"]["Checkpoint"]["cause"].as_str().unwrap();
        let expected = match case {
            "checksum" | "wrong key" => "checksum",
            "coverage" | "length" => "row coverage",
            "g probability" => "probabilit",
            "q probability" => "outside [0, 1]",
            "bad magic" => "magic",
            "truncated" => "truncated",
            _ => unreachable!(),
        };
        assert!(cause.contains(expected), "{case}: {cause}");
        assert_eq!(fs::read(path).unwrap(), damaged);
        fs::write(path, original).unwrap();
    }

    w.run(&["run", "-", "--checkpoint-dir", "legacy"], COHORT, 0);
    let manifest = w.read("legacy/manifest.json");
    for (command, input) in [
        ("run", input.clone()),
        ("positivity", positivity_input(&input)),
        ("run-batch", batch_payload(2, false)),
    ] {
        let failure = w.run(
            &[command, "-", "--checkpoint-dir", "legacy"],
            &serde_json::to_vec(&input).unwrap(),
            2,
        );
        let error = &json(&failure.stdout)["error"]["Checkpoint"];
        assert_eq!(error["component"], "manifest.json");
        if command != "run-batch" {
            assert_eq!(
                error["cause"],
                "legacy checkpoints require a separate directory"
            );
        }
    }
    assert_eq!(w.read("legacy/manifest.json"), manifest);
    assert!(!w.0.join("legacy/laws").exists());
    for (command, input) in [
        ("run", COHORT.to_vec()),
        (
            "run-batch",
            serde_json::to_vec(&batch_payload(1, false)).unwrap(),
        ),
    ] {
        let failure = w.run(&[command, "-", "--checkpoint-dir", "checked"], &input, 2);
        assert_eq!(
            json(&failure.stdout)["error"]["Checkpoint"]["component"],
            "laws"
        );
    }

    let v1_batch = serde_json::to_vec(&batch_payload(1, false)).unwrap();
    w.run(
        &["run-batch", "-", "--checkpoint-dir", "legacy-batch"],
        &v1_batch,
        0,
    );
    let failure = w.run(&["run", "-", "--checkpoint-dir", "legacy-batch"], &bytes, 2);
    assert_eq!(
        json(&failure.stdout)["error"]["Checkpoint"]["component"],
        "batch_manifest.json"
    );
}

#[test]
fn positivity_recovers_shared_laws_from_a_schema_v2_batch_directory() {
    let w = Work::new();
    let batch = batch_payload(2, false);
    let fitted = json(&checkpoint_run(&w, "run-batch", "batch-first", &batch));
    let manifest = w.read("batch-first/batch_manifest.json");
    assert_eq!(json(&manifest)["payload"]["schema_version"], 2);

    let mut input = positivity_input(&law_input());
    input["config"]["record_timings"] = json!(true);
    let fresh = w.run(
        &["positivity", "-"],
        &serde_json::to_vec(&input).unwrap(),
        0,
    );
    assert!(json(&fresh.stdout)["timings"]
        .get("recovered_shared_laws")
        .is_none());
    let text = w.run(&["inspect", "-"], &fresh.stdout, 0);
    assert!(!String::from_utf8(text.stdout)
        .unwrap()
        .contains("Recovered shared laws"));

    let audit = checkpoint_run(&w, "positivity", "batch-first", &input);
    let text = w.run(&["inspect", "-"], &audit, 0);
    assert!(String::from_utf8(text.stdout)
        .unwrap()
        .contains("Recovered shared laws: 10."));
    let audit = json(&audit);
    assert_eq!(audit["timings"]["recovered_shared_laws"], 10);
    assert_eq!(
        audit["exposure_law_digests"],
        fitted["exposure_law_digests"]
    );
    assert_eq!(w.read("batch-first/batch_manifest.json"), manifest);
}

#[test]
fn indexed_batch_separates_terminal_outcome_laws_for_the_same_mask() {
    let w = Work::new();
    let mut batch = batch_payload(2, true);
    let mut second = batch["outcomes"][0].clone();
    second["name"] = json!("shifted_response");
    for y in second["outcome"].as_array_mut().unwrap() {
        if let Some(value) = y.as_f64() {
            *y = json!(value + 3.0);
        }
    }
    batch["outcomes"][1] = second;
    let report = checkpoint_run(&w, "run-batch", "same-mask", &batch);
    let fitted = json(&report);
    let first = &fitted["outcomes"]["zscore_continuous"];
    let second = &fitted["outcomes"]["shifted_response"];
    let [shared, terminal_q, terminal_m] = law_task_counts(first);
    assert!(shared > 10 && terminal_q > 2 && terminal_m > 2);
    assert_eq!(recovered(&first["timings"]), [0; 3]);
    // Both shared laws and matching terminal_q are served from in-memory batch caches (0 disk reads on cold start).
    assert_eq!(recovered(&second["timings"]), [0, 0, 0]);
    assert_eq!(recovered(&fitted["batch_timings"]), [0, 0, 0]);
    assert!(
        (second["natural"]["point"].as_f64().unwrap()
            - first["natural"]["point"].as_f64().unwrap()
            - 3.0)
            .abs()
            < 1e-10
    );

    let text = String::from_utf8(w.run(&["inspect", "-"], &report, 0).stdout).unwrap();
    assert!(text.contains("Recovered shared laws: 0."));
    assert!(text.contains("Recovered terminal observation laws: 0."));
    assert!(text.contains("Recovered terminal outcome laws: 0."));

    // A second run against the same law store recovers shared, terminal_q (once from disk, then RAM) and separate terminal_m laws.
    let mut shifted_policy = batch.clone();
    shifted_policy["shift"] = json!([0, 0]);
    let warm_report = w.run(
        &[
            "run-batch",
            "-",
            "--law-store-dir",
            w.0.join("same-mask").to_str().unwrap(),
        ],
        &serde_json::to_vec(&shifted_policy).unwrap(),
        0,
    );
    let warm = json(&warm_report.stdout);
    assert_eq!(
        recovered(&warm["batch_timings"]),
        [shared, terminal_q, 2 * terminal_m]
    );

    let fresh = w.run(&["run-batch", "-"], &serde_json::to_vec(&batch).unwrap(), 0);
    let fresh = json(&fresh.stdout);
    for timings in [
        &fresh["outcomes"]["shifted_response"]["timings"],
        &fresh["batch_timings"],
    ] {
        assert!(timings
            .as_object()
            .unwrap()
            .keys()
            .all(|key| !key.starts_with("recovered_")));
    }
}

#[test]
fn indexed_batch_recovers_shared_laws_for_unfinished_outcomes() {
    let w = Work::new();
    let mut batch = batch_payload(2, true);
    let mut audit = positivity_input(&law_input());
    audit["config"]["record_timings"] = json!(true);
    checkpoint_run(&w, "positivity", "batch-laws", &audit);
    let cold = json(&checkpoint_run(&w, "run-batch", "batch-laws", &batch));
    let first = &cold["outcomes"]["zscore_continuous"];
    let second = &cold["outcomes"]["binary_rr"];
    let shared = law_task_counts(second)[0];
    assert_eq!(recovered(&first["timings"]), [10, 0, 0]);
    assert_eq!(recovered(&second["timings"]), [0, 0, 0]);
    assert_eq!(recovered(&cold["batch_timings"]), [10, 0, 0]);
    assert_eq!(cold["batch_timings"]["shared_fit_count"], shared - 10);
    assert!(w
        .0
        .join("batch-laws")
        .join(outcome_file("binary_rr"))
        .exists());
    assert_eq!(
        json(&checkpoint_run(&w, "positivity", "batch-laws", &audit))["timings"]
            ["recovered_shared_laws"],
        10
    );

    fs::remove_file(w.0.join("batch-laws").join(outcome_file("binary_rr"))).unwrap();
    batch["outcomes"].as_array_mut().unwrap().reverse();
    let resumed = json(&checkpoint_run(&w, "run-batch", "batch-laws", &batch));
    assert_eq!(
        resumed["batch_timings"]["resumed_outcomes"],
        json!(["zscore_continuous"])
    );
    assert_eq!(
        recovered(&resumed["batch_timings"]),
        law_task_counts(second)
    );
    assert_eq!(resumed["batch_timings"]["shared_fit_count"], 0);
    assert_eq!(resumed["outcomes"]["zscore_continuous"], *first);
}

#[test]
fn cli_eif_law_store_and_partial_batch_exit_code_three() {
    let w = Work::new();
    let (batch, _) = common::batch::three_wave();
    let mut partial_batch = serde_json::to_value(&batch).unwrap();
    // Corrupt outcome 0 terminal response so validation fails on outcome 0 while outcome 1 succeeds.
    let masks = partial_batch["outcomes"][0]["final_mask"]
        .as_array()
        .unwrap()
        .clone();
    let hidden = masks.iter().position(|m| m == false).unwrap();
    partial_batch["outcomes"][0]["outcome"][hidden] = json!(123.0);
    let input_path = w.0.join("partial_batch.json");
    fs::write(&input_path, serde_json::to_vec(&partial_batch).unwrap()).unwrap();

    let out_path = w.0.join("partial_report.json");
    let law_dir = w.0.join("shared_laws");
    let run = w.run(
        &[
            "run-batch",
            input_path.to_str().unwrap(),
            "--report-detail",
            "eif",
            "--law-store-dir",
            law_dir.to_str().unwrap(),
            "--continue-on-outcome-error",
            "--out",
            out_path.to_str().unwrap(),
        ],
        &[],
        3,
    );
    assert!(run.stdout.is_empty());
    let saved = fs::read(&out_path).unwrap();
    let report = json(&saved);
    assert_eq!(report["status"], json!("partial"));
    assert_eq!(
        report["outcomes"].as_object().unwrap().len(),
        batch.outcomes.len() - 1
    );
    assert_eq!(report["failed_outcomes"].as_object().unwrap().len(), 1);
    let good = report["outcomes"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert!(!good["natural"]["unit_d"].as_object().unwrap().is_empty());
    assert!(!good["shift"]["unit_d"].as_object().unwrap().is_empty());
    assert!(good["natural"].get("participant_d").is_none());

    // Inspect & export work cleanly on the partial Eif report, keeping the 4-CSV contract.
    let summary = json(
        &w.run(
            &["inspect", out_path.to_str().unwrap(), "--format", "json"],
            &[],
            0,
        )
        .stdout,
    );
    assert_eq!(summary["status"], json!("partial"));
    let csv_dir = w.0.join("tables");
    w.run(
        &[
            "export",
            out_path.to_str().unwrap(),
            "--out-dir",
            csv_dir.to_str().unwrap(),
        ],
        &[],
        0,
    );
    let mut files: Vec<_> = fs::read_dir(&csv_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "estimates.csv",
            "learning.csv",
            "support.csv",
            "timings.csv"
        ]
    );

    // Schema v1 rejects --report-detail eif and --law-store-dir.
    let (v1_batch, _) = common::batch::inputs();
    let v1_bytes = serde_json::to_vec(&v1_batch).unwrap();
    let err_eif = json(
        &w.run(&["run-batch", "-", "--report-detail", "eif"], &v1_bytes, 2)
            .stdout,
    );
    assert_eq!(err_eif["status"], json!("failed"));
    let err_ls = json(
        &w.run(
            &[
                "run-batch",
                "-",
                "--law-store-dir",
                law_dir.to_str().unwrap(),
            ],
            &v1_bytes,
            2,
        )
        .stdout,
    );
    assert_eq!(err_ls["status"], json!("failed"));
}

#[test]
fn cli_prune_law_store_preflight_merge_and_degraded_nuisance_gate() {
    let w = Work::new();
    let (mut batch, _) = common::batch::three_wave();
    batch.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    let law_dir = w.0.join("store");
    let pf_path = w.0.join("preflight.json");
    fs::write(
        &pf_path,
        serde_json::to_vec(&json!({
            "missing_outcome": {"stage": "preflight", "error": "zero observed outcome rows"}
        }))
        .unwrap(),
    )
    .unwrap();
    let out_path = w.0.join("merged.json");
    let bytes = serde_json::to_vec(&batch).unwrap();
    w.run(
        &[
            "run-batch",
            "-",
            "--law-store-dir",
            law_dir.to_str().unwrap(),
            "--continue-on-outcome-error",
            "--preflight-failures-json",
            pf_path.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
        ],
        &bytes,
        3,
    );
    let merged = json(&fs::read(&out_path).unwrap());
    assert_eq!(merged["status"], json!("partial"));
    assert_eq!(
        merged["failed_outcomes"]["missing_outcome"]["stage"],
        json!("preflight")
    );
    assert_eq!(merged["report_format_version"], json!(2));
    assert!(!merged["shared_learning"].as_array().unwrap().is_empty());

    // Plant legacy schema-2 JSON law files alongside laws/v3/ and verify dry-run + prune.
    let legacy_file = law_dir.join("laws").join("law_legacy_v2.json");
    fs::write(&legacy_file, b"{\"legacy\":true}").unwrap();
    let dry = json(
        &w.run(
            &["prune-law-store", law_dir.to_str().unwrap(), "--dry-run"],
            &[],
            0,
        )
        .stdout,
    );
    assert_eq!(dry["dry_run"], json!(true));
    assert_eq!(dry["legacy_files_found"], json!(1));
    assert_eq!(dry["files_removed"], json!(0));
    assert!(legacy_file.exists());
    let live = json(
        &w.run(&["prune-law-store", law_dir.to_str().unwrap()], &[], 0)
            .stdout,
    );
    assert_eq!(live["files_removed"], json!(1));
    assert!(!legacy_file.exists());
    assert!(!checkpoint_laws(&w, "store").is_empty());

    // fail_on_degraded_nuisance_law blocks a nuisance law that degrades to mean-only.
    let mut degraded = batch.clone();
    degraded.config.fitting.fail_on_degraded_nuisance_law = true;
    degraded.outcomes[0].terminal = Some(
        serde_json::from_value(json!([
            {"algorithm": "mean"},
            {"algorithm": "logistic", "controls": {"penalty": 1e-4, "tolerance": 1e-12, "max_iterations": 0, "standardize": true}}
        ]))
        .unwrap(),
    );
    let err = json(
        &w.run(
            &["run-batch", "-"],
            &serde_json::to_vec(&degraded).unwrap(),
            2,
        )
        .stdout,
    );
    assert_eq!(err["status"], json!("failed"));
    assert_eq!(
        err["degraded_laws"],
        err["error"]["BatchOutcome"]["cause"]["DegradedNuisanceLaw"]["records"]
    );
    let deg = &err["error"]["BatchOutcome"]["cause"]["DegradedNuisanceLaw"];
    assert!(deg["tasks"].as_array().is_some_and(|t| !t.is_empty()));
    let records = deg["records"]
        .as_array()
        .expect("DegradedNuisanceLaw must expose structured records");
    assert_eq!(records.len(), deg["tasks"].as_array().unwrap().len());
    assert!(records.iter().all(|r| {
        r["failed_candidates"]
            .as_array()
            .is_some_and(|f| !f.is_empty())
            && r["failure_reasons"]
                .as_array()
                .is_some_and(|f| !f.is_empty())
            && r["surviving_candidates"]
                .as_array()
                .is_some_and(|s| s.iter().any(|c| c == "0/mean"))
    }));
}

#[test]
fn cli_inspect_include_scores_streams_single_outcome() {
    let w = Work::new();
    let (mut batch, _) = common::batch::three_wave();
    batch.config.fitting.report_detail = margot_engine::ReportDetail::Full;
    let out_path = w.0.join("full_batch.json");
    let bytes = serde_json::to_vec(&batch).unwrap();
    w.run(
        &["run-batch", "-", "--out", out_path.to_str().unwrap()],
        &bytes,
        0,
    );

    // --include-scores without --format json must fail cleanly.
    let err = json(
        &w.run(
            &["inspect", out_path.to_str().unwrap(), "--include-scores"],
            &[],
            2,
        )
        .stdout,
    );
    assert_eq!(err["status"], json!("failed"));

    // Stream a single outcome with --include-scores --outcome=...
    let first_outcome = batch.outcomes[0].name.as_str();
    let proj = json(
        &w.run(
            &[
                "inspect",
                out_path.to_str().unwrap(),
                "--format",
                "json",
                "--include-scores",
                &format!("--outcome={first_outcome}"),
            ],
            &[],
            0,
        )
        .stdout,
    );
    let outcomes = proj["outcomes"].as_object().unwrap();
    assert_eq!(outcomes.len(), 1);
    let out = &outcomes[first_outcome];
    let n = batch.shared.participant_id.len();
    assert_eq!(out["natural"]["augmented_outcome"].as_object().unwrap().len(), n);
    assert_eq!(out["shift"]["augmented_outcome"].as_object().unwrap().len(), n);
    assert_eq!(out["contrast"]["augmented_outcome"].as_object().unwrap().len(), n);
    assert_eq!(out["outer_membership"].as_object().unwrap().len(), n);
    assert!(out["contrast"].get("unit_d").is_none());
    assert!(out.get("cross_fitted_laws").is_none());
    assert!(out["natural_factors"].get("raw_joint").is_none());

    // Unknown --outcome must fail cleanly rather than returning an empty outcome map.
    let missing = json(
        &w.run(
            &[
                "inspect",
                out_path.to_str().unwrap(),
                "--format",
                "json",
                "--include-scores",
                "--outcome=missing_outcome",
            ],
            &[],
            2,
        )
        .stdout,
    );
    assert_eq!(missing["status"], json!("failed"));

    // Single-arm full run report supports --include-scores.
    let mut single_in = serde_json::to_value(&batch).unwrap();
    single_in["policy"] = single_in["shift"].clone();
    single_in.as_object_mut().unwrap().remove("natural");
    single_in.as_object_mut().unwrap().remove("shift");
    single_in["config"]["request_risk_ratio"] = json!(false);
    if let Some(arr) = single_in["outcomes"].as_array_mut() {
        for o in arr.iter_mut() {
            o["request_risk_ratio"] = json!(false);
        }
    }
    let single_out = w.0.join("single_batch.json");
    w.run(
        &["run-batch", "-", "--out", single_out.to_str().unwrap()],
        &serde_json::to_vec(&single_in).unwrap(),
        0,
    );
    let sp = json(
        &w.run(
            &[
                "inspect",
                single_out.to_str().unwrap(),
                "--format",
                "json",
                "--include-scores",
                &format!("--outcome={first_outcome}"),
            ],
            &[],
            0,
        )
        .stdout,
    );
    let sout = &sp["outcomes"][first_outcome];
    assert_eq!(
        sout["policy"]["augmented_outcome"]
            .as_object()
            .unwrap()
            .len(),
        n
    );
    assert_eq!(sout["outer_membership"].as_object().unwrap().len(), n);
    assert!(sout["policy"].get("unit_d").is_none());

    // report_detail = "scores" matches Full scores/folds/points/SEs while omitting Full audit bloat.
    let scores_out = w.0.join("scores_batch.json");
    w.run(
        &[
            "run-batch",
            "-",
            "--report-detail",
            "scores",
            "--out",
            scores_out.to_str().unwrap(),
        ],
        &bytes,
        0,
    );
    let scores_rep = json(&fs::read(&scores_out).unwrap());
    let sc_o = &scores_rep["outcomes"][first_outcome];
    assert_eq!(
        sc_o["natural"]["augmented_outcome"],
        out["natural"]["augmented_outcome"]
    );
    assert_eq!(
        sc_o["shift"]["augmented_outcome"],
        out["shift"]["augmented_outcome"]
    );
    assert_eq!(sc_o["outer_membership"], out["outer_membership"]);
    assert_eq!(sc_o["contrast"]["point"], out["contrast"]["point"]);
    assert_eq!(
        sc_o["contrast"]["standard_error"],
        out["contrast"]["standard_error"]
    );
    assert!(!sc_o["natural"]["unit_d"].as_object().unwrap().is_empty());
    assert!(sc_o["contrast"].get("augmented_outcome").is_none());
    assert!(sc_o["contrast"].get("unit_d").is_none());
    assert!(sc_o["natural"].get("participant_d").is_none());
    assert!(sc_o.get("cross_fitted_laws").is_none());
    assert!(sc_o["natural_factors"].get("raw_joint").is_none());
    assert!(scores_out.metadata().unwrap().len() < out_path.metadata().unwrap().len());
    // Single-arm report_detail = "scores" works cleanly too.
    let single_scores_out = w.0.join("single_scores_batch.json");
    w.run(
        &[
            "run-batch",
            "-",
            "--report-detail",
            "scores",
            "--out",
            single_scores_out.to_str().unwrap(),
        ],
        &serde_json::to_vec(&single_in).unwrap(),
        0,
    );
    let ss_rep = json(&fs::read(&single_scores_out).unwrap());
    let ss_o = &ss_rep["outcomes"][first_outcome];
    assert_eq!(
        ss_o["policy"]["augmented_outcome"],
        sout["policy"]["augmented_outcome"]
    );
    assert_eq!(ss_o["outer_membership"], sout["outer_membership"]);
    assert!(!ss_o["policy"]["unit_d"].as_object().unwrap().is_empty());
    assert!(ss_o.get("cross_fitted_laws").is_none());
}
