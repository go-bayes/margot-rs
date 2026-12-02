#![forbid(unsafe_code)]
use serde_json::Value;
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn stdin_json_predicts_every_held_out_row_in_source_order() {
    let input = include_str!("../../../fixtures/bench-multinomial.json");
    let run = |input: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_margot-bench-learner"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let first = run(input);
    assert_eq!(
        first["fold_results"][0]["diagnostics"]["request_source"],
        "unchecked_benchmark"
    );
    let mut changed: Value = serde_json::from_str(input).unwrap();
    changed["response"][0] = 0.into();
    let second = run(&changed.to_string());
    assert_eq!(
        first["fold_results"][0]["coefficients"],
        second["fold_results"][0]["coefficients"]
    );
    let predictions = first["held_out_predictions"].as_array().unwrap();
    assert_eq!(predictions.len(), 12);
    for row in predictions {
        let row = row.as_array().unwrap();
        assert_eq!(row.len(), 3);
        assert!((row.iter().map(|v| v.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
#[test]
fn csv_file_runs_a_weighted_ridge_on_realised_folds() {
    let output = Command::new(env!("CARGO_BIN_EXE_margot-bench-learner"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "../../fixtures/bench-ridge.csv",
            "--learner",
            "ridge",
            "--penalty",
            "0.25",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let v: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(v["row_ids"], serde_json::json!(["a", "b", "c", "d"]));
    assert_eq!(v["fold_results"].as_array().unwrap().len(), 2);
}

#[test]
fn standardisation_excludes_held_out_features_in_both_penalised_cli_modes() {
    for mode in ["lasso", "elastic_net"] {
        let execute = |held: f64| {
            let mut child = Command::new(env!("CARGO_BIN_EXE_margot-bench-learner"))
                .args(["--learner", mode, "--standardize", "true"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let input = serde_json::json!({"features":[[held],[5.0],[7.0],[3.0],[10.0],[4.0]],
                "response":[2,5,6,2,10,5],"weights":[1,1,2,1,2,1],"folds":[0,1,0,1,0,1]});
            write!(child.stdin.take().unwrap(), "{input}").unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stdout)
            );
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        let a = execute(1.0);
        let b = execute(1e4);
        assert_eq!(
            a["fold_results"][0]["coefficients"],
            b["fold_results"][0]["coefficients"]
        );
        assert_eq!(a["held_out_predictions"][2], b["held_out_predictions"][2]);
        assert_ne!(a["held_out_predictions"][0], b["held_out_predictions"][0]);
    }
}

#[test]
fn tree_cli_matches_json_and_csv_with_identical_folds_and_settings() {
    let csv = include_str!("../../../fixtures/bench-ridge.csv");
    let execute = |input: &str, args: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_margot-bench-learner"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    for (learner, flag, key, config) in [
        (
            "xbart",
            "--xbart-config",
            "xbart_config",
            serde_json::json!({"n_trees":3,"min_node_size":1,"burn_in":2,"n_sweeps":5}),
        ),
        (
            "forest",
            "--forest-config",
            "forest_config",
            serde_json::json!({"n_trees":7,"min_node_size":1}),
        ),
        (
            "hist_gbm",
            "--hist-gbm-config",
            "hist_gbm_config",
            serde_json::json!({"n_rounds":7}),
        ),
    ] {
        let mut json = serde_json::json!({"features":[[-2],[1],[-1],[2]],"feature_names":["x"],"response":[1,2,-1,4],
            "weights":[1,2,1,3],"folds":[0,0,1,1],"row_ids":["a","b","c","d"],"learner":learner,"random_stream":17});
        json[key] = config.clone();
        let a = execute(&json.to_string(), &[]);
        let b = execute(
            csv,
            &[
                "--learner",
                learner,
                flag,
                &config.to_string(),
                "--random-stream",
                "17",
            ],
        );
        for key in ["held_out_predictions", "row_ids", "feature_names", "folds"] {
            assert_eq!(a[key], b[key]);
        }
        // A held-out extreme predictor and outcome cannot alter its fold's fitted
        // thresholds, training loss or the prediction for another validation row.
        json["features"][0][0] = serde_json::json!(1e12);
        json["response"][0] = serde_json::json!(-1e12);
        let changed = execute(&json.to_string(), &[]);
        assert_eq!(
            a["held_out_predictions"][1],
            changed["held_out_predictions"][1]
        );
        for key in ["trees", "objective"] {
            assert_eq!(
                a["fold_results"][0]["diagnostics"][key],
                changed["fold_results"][0]["diagnostics"][key]
            );
        }
        for report in [a, b] {
            let diag = &report["fold_results"][0]["diagnostics"];
            assert_eq!(diag["iterations"], 7);
            assert_eq!(diag["random_stream"], 17);
            assert_eq!(diag["trees"]["resolved_mtry"], 1);
        }
    }
}

#[test]
fn categorical_tree_cli_preserves_the_requested_domain_and_all_validation_rows() {
    for learner in ["forest", "hist_gbm"] {
        let predict = |domain: &str, levels: [i32; 3]| {
            let output = Command::new(env!("CARGO_BIN_EXE_margot-bench-learner"))
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .args([
                    "../../fixtures/bench-multinomial.json",
                    "--learner",
                    learner,
                    "--kind",
                    "categorical",
                    "--domain",
                    domain,
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            let report: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                report["response_kind"],
                serde_json::json!({"categorical": levels})
            );
            let rows: Vec<[f64; 3]> =
                serde_json::from_value(report["held_out_predictions"].clone()).unwrap();
            assert_eq!(rows.len(), 12);
            for row in &rows {
                assert_eq!(row.iter().sum::<f64>(), 1.0);
            }
            rows
        };
        let ordered = predict("0,1,2", [0, 1, 2]);
        let permuted = predict("2,0,1", [2, 0, 1]);
        for (row, ([p0, p1, p2], actual)) in ordered.into_iter().zip(permuted).enumerate() {
            for (expected, value) in [p2, p0, p1].into_iter().zip(actual) {
                assert!(
                    (expected - value).abs() < 1e-12,
                    "{learner} row {row}: expected {expected}, got {value}"
                );
            }
        }
    }
}
