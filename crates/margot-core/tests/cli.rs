#![forbid(unsafe_code)]
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn invalid_fixtures_emit_the_same_report_from_stdin_and_file() {
    for (file, source, code) in [
        (
            "invalid-future-predictor.json",
            include_bytes!("../../../fixtures/invalid-future-predictor.json").as_slice(),
            "future_or_unknown_predictor",
        ),
        (
            "invalid-capped-interval.json",
            include_bytes!("../../../fixtures/invalid-capped-interval.json").as_slice(),
            "causal_interval_unavailable_regularisation",
        ),
    ] {
        let file_result = Command::new(env!("CARGO_BIN_EXE_margot-plan"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(format!("../../fixtures/{file}"))
            .arg("--summary")
            .output()
            .unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_margot-plan"))
            .arg("--summary")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(source).unwrap();
        let stdin_result = child.wait_with_output().unwrap();
        assert_eq!(file_result.status.code(), Some(2));
        assert_eq!(stdin_result.stdout, file_result.stdout);
        let value: serde_json::Value = serde_json::from_slice(&stdin_result.stdout).unwrap();
        assert!(value["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == code));
    }
}

#[test]
fn invented_fixture_emits_conditional_json_and_no_execution() {
    let output = Command::new(env!("CARGO_BIN_EXE_margot-plan"))
        .args(["plan", "../../fixtures/invented-tuned.json", "--summary"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["status"], "conditional_plan");
    assert_eq!(value["execution_available"], false);
    assert_eq!(value["graph"]["ledger"]["logical_fits"], 3420);
    assert_eq!(value["graph"]["ledger"]["actual_attempts"], 0);
    assert!(value["graph"].get("tasks").is_none());
}

#[test]
fn unknown_command_is_a_structured_failure() {
    let output = Command::new(env!("CARGO_BIN_EXE_margot-plan"))
        .arg("fit")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["status"], "invalid");
    assert_eq!(value["execution_available"], false);
}
