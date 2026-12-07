#![forbid(unsafe_code)]
pub mod common;

use margot_engine::{MultiWaveRunInput, PipelineOptions};
use serde_json::{json, Value};

fn hal_candidate(n_lambda: usize) -> Value {
    json!({
        "algorithm": {
            "hal": {
                "max_degree": 2,
                "max_knots_1d": 6,
                "max_knots_2d": 3,
                "screen_features": 6,
                "max_2d_basis": 32,
                "min_support": 0.02,
                "l2_stabilizer": 1e-6,
                "n_lambda": n_lambda,
                "lambda_min_ratio": 1e-2
            }
        },
        "controls": {
            "penalty": 1e-3,
            "tolerance": 1e-6,
            "max_iterations": 300,
            "standardize": false
        }
    })
}

#[test]
fn hal_runs_end_to_end_across_real_binary_observation_and_auto_cv() {
    for binary in [false, true] {
        let mut v = serde_json::to_value(common::multi_wave::input(2, binary, 32)).unwrap();
        v["config"]["report_detail"] = json!("full");
        v["config"]["observation"] = json!([{"algorithm": "mean"}, hal_candidate(6)]);
        v["config"]["stage_one"] = json!([{"algorithm": "mean"}, hal_candidate(6)]);
        v["config"]["terminal"] = json!([{"algorithm": "mean"}, hal_candidate(6)]);
        let report = serde_json::from_value::<MultiWaveRunInput>(v)
            .unwrap()
            .run()
            .unwrap();
        assert!(report.contrast.point.is_finite());
        let se = report
            .contrast
            .standard_error
            .expect("finite standard error");
        assert!(se.is_finite() && se >= 0.0);

        let report_val = serde_json::to_value(&report).unwrap();
        let learning = report_val["learning"].as_array().unwrap();
        let mut saw_hal_fit = false;
        let mut saw_hal_tuning = false;
        for rec in learning {
            let libs = rec["library"].as_array().unwrap();
            let cands = rec["candidates"].as_array().unwrap();
            for (lib, cand) in libs.iter().zip(cands) {
                if lib["algorithm"].get("hal").is_some() {
                    assert!(
                        cand["failure"].is_null(),
                        "unexpected HAL failure: {:?}",
                        cand["failure"]
                    );
                    if !cand["tuning"].as_array().unwrap().is_empty() {
                        saw_hal_tuning = true;
                    }
                    for fit in cand["fits"].as_array().unwrap() {
                        let alg = fit["diagnostics"]["algorithm"].as_str().unwrap_or("");
                        if alg.starts_with("screened_hal_") {
                            saw_hal_fit = true;
                            assert!(fit["diagnostics"]["hal"].is_object());
                            assert!(!fit["coefficient_digest"].as_str().unwrap().is_empty());
                        }
                    }
                }
            }
        }
        assert!(saw_hal_fit, "expected screened HAL fit records");
        assert!(saw_hal_tuning, "expected auto-CV penalty tuning records");
    }
}

#[test]
fn hal_supports_clustered_auto_cv_and_law_store_replay() {
    let mut v = serde_json::to_value(common::multi_wave::input(1, false, 16)).unwrap();
    assert!(v["cohort"]["cluster_id"].is_array());
    v["config"]["observation"] = json!([{"algorithm": "mean"}, hal_candidate(5)]);
    v["config"]["terminal"] = json!([{"algorithm": "mean"}, hal_candidate(5)]);
    v["config"]["record_timings"] = json!(true);

    let tmp = std::env::temp_dir().join(format!(
        "margot-hal-law-store-clustered-replay-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let opts = PipelineOptions {
        law_store_dir: Some(tmp.clone()),
        ..Default::default()
    };
    let first = serde_json::from_value::<MultiWaveRunInput>(v.clone())
        .unwrap()
        .run_with_options(&opts)
        .unwrap();
    let second = serde_json::from_value::<MultiWaveRunInput>(v)
        .unwrap()
        .run_with_options(&opts)
        .unwrap();
    let _ = std::fs::remove_dir_all(&tmp);

    assert!((first.contrast.point - second.contrast.point).abs() < 1e-12);
    assert!(
        (first.contrast.standard_error.unwrap() - second.contrast.standard_error.unwrap()).abs()
            < 1e-12
    );
    assert!(
        second
            .timings
            .as_ref()
            .and_then(|t| t.law_recovery.as_ref())
            .map(|r| {
                r.recovered_shared_laws
                    + r.recovered_terminal_observation_laws
                    + r.recovered_terminal_outcome_laws
            })
            .unwrap_or(0)
            > 0,
        "expected warm law_store replay to recover shared laws"
    );
}

#[test]
fn hal_auto_ratio_cv_has_zero_holdout_leakage_into_lambda_max_or_stacking_prediction() {
    let mut base = serde_json::to_value(common::multi_wave::input(1, false, 20)).unwrap();
    base["config"]["report_detail"] = json!("full");
    base["config"]["terminal"] = json!([{"algorithm": "mean"}, hal_candidate(6)]);

    let mut serial_pred_a = None;
    for threads in [1usize, 4usize] {
        base["config"]["max_threads"] = json!(threads);
        let rep_a = serde_json::to_value(
            serde_json::from_value::<MultiWaveRunInput>(base.clone())
                .unwrap()
                .run()
                .unwrap(),
        )
        .unwrap();

        // Find a participant held out in outer/0/m1's inner fold 0 (so it is in inner/0's
        // validation split and NOT in inner/0's training split), then mutate its outcome.
        let rec_a = rep_a["learning"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| {
                r["task"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("outer/0/"))
                    && r["library"]
                        .as_array()
                        .is_some_and(|l| l.len() > 1 && l[1]["algorithm"].get("hal").is_some())
            })
            .expect("outer/0 HAL outcome learning record");
        let task_name = rec_a["task"].as_str().unwrap().to_owned();
        let pids = base["cohort"]["participant_id"].as_array().unwrap();
        let outcomes = base["cohort"]["outcome"].as_array().unwrap();
        let (held_out_id, row_pos) = rec_a["inner_membership"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, f)| f.as_u64() == Some(0))
            .find_map(|(id, _)| {
                let idx = pids.iter().position(|p| p.as_str() == Some(id.as_str()))?;
                outcomes[idx].is_number().then_some((id.clone(), idx))
            })
            .expect("observed participant in inner fold 0");
        let mut mutated = base.clone();
        mutated["cohort"]["outcome"][row_pos] = json!(999.0);

        let rep_b = serde_json::to_value(
            serde_json::from_value::<MultiWaveRunInput>(mutated)
                .unwrap()
                .run()
                .unwrap(),
        )
        .unwrap();
        let rec_b = rep_b["learning"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["task"].as_str() == Some(task_name.as_str()))
            .unwrap();

        // Every HAL fit on inner fold 0 (nested sub-folds + inner-fold refit) excludes
        // held_out_id, so lambda_max, penalty, and coefficient_digest must be invariant.
        let inner0_fits = |rec: &Value| -> Vec<(f64, f64, String)> {
            rec["candidates"][1]["fits"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|f| {
                    f["diagnostics"]["task_identity"]
                        .as_str()
                        .unwrap_or("")
                        .contains("inner/0/candidate/1")
                })
                .map(|f| {
                    (
                        f["diagnostics"]["hal"]["lambda_max"].as_f64().unwrap(),
                        f["diagnostics"]["controls"]["penalty"].as_f64().unwrap(),
                        f["coefficient_digest"].as_str().unwrap().to_owned(),
                    )
                })
                .collect()
        };
        let fa = inner0_fits(rec_a);
        let fb = inner0_fits(rec_b);
        assert!(fa.len() > 6, "expected nested sub-fold fits plus refit");
        assert_eq!(
            fa, fb,
            "holdout outcome mutated inner fold 0 lambda_max/fits (threads={threads})!"
        );

        // The held-out participant's stacking validation prediction must also be bit-for-bit
        // invariant to mutating its own outcome (no leakage via ratio selection).
        let pred_a = rec_a["candidates"][1]["validation_predictions"][&held_out_id][0]
            .as_f64()
            .expect("held-out validation prediction A");
        let pred_b = rec_b["candidates"][1]["validation_predictions"][&held_out_id][0]
            .as_f64()
            .expect("held-out validation prediction B");
        assert_eq!(
            pred_a.to_bits(),
            pred_b.to_bits(),
            "holdout outcome leaked into its own HAL stacking prediction (threads={threads}): {pred_a} vs {pred_b}"
        );
        if let Some(prev) = serial_pred_a {
            assert_eq!(
                prev,
                pred_a.to_bits(),
                "serial vs threaded HAL validation prediction diverged"
            );
        } else {
            serial_pred_a = Some(pred_a.to_bits());
        }
    }
}

#[test]
fn hal_earlier_stage_ratio_cv_reconstructs_nested_targets_without_leakage() {
    let mut base = serde_json::to_value(common::multi_wave::input(2, false, 32)).unwrap();
    base["config"]["report_detail"] = json!("full");
    base["config"]["stage_one"] = json!([{"algorithm": "mean"}, hal_candidate(4)]);
    base["config"]["terminal"] = json!([{"algorithm": "mean"}, hal_candidate(4)]);

    let rep_a = serde_json::to_value(
        serde_json::from_value::<MultiWaveRunInput>(base.clone())
            .unwrap()
            .run()
            .unwrap(),
    )
    .unwrap();

    let rec_a = rep_a["learning"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| {
            r["task"]
                .as_str()
                .is_some_and(|t| t == "outer/0/m1/natural")
        })
        .expect("outer/0/m1/natural record");
    let tune = rec_a["candidates"][1]["tuning"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| {
            t["context"]
                .as_str()
                .is_some_and(|c| c.contains("/inner/0/penalty/"))
        })
        .expect("inner/0 recursive HAL penalty tuning");
    let pids = base["cohort"]["participant_id"].as_array().unwrap();
    let outcomes = base["cohort"]["outcome"].as_array().unwrap();
    let row_pos = tune["fold_membership"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, f)| f.as_u64() == Some(0))
        .find_map(|(id, _)| {
            let idx = pids.iter().position(|p| p.as_str() == Some(id.as_str()))?;
            outcomes[idx].is_number().then_some(idx)
        })
        .expect("observed participant held out of recursive penalty sub-fold 0");
    let orig = base["cohort"]["outcome"][row_pos].as_f64().unwrap();
    base["cohort"]["outcome"][row_pos] = json!(orig + 10.0);

    let rep_b = serde_json::to_value(
        serde_json::from_value::<MultiWaveRunInput>(base)
            .unwrap()
            .run()
            .unwrap(),
    )
    .unwrap();
    let rec_b = rep_b["learning"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["task"].as_str() == Some("outer/0/m1/natural"))
        .unwrap();

    let sub0_fits = |rec: &Value| -> Vec<(String, f64, String)> {
        rec["candidates"][1]["fits"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| {
                f["diagnostics"]["task_identity"]
                    .as_str()
                    .unwrap_or("")
                    .contains("/inner/0/candidate/1/penalty/0")
            })
            .map(|f| {
                (
                    f["training_digest"].as_str().unwrap().to_owned(),
                    f["diagnostics"]["hal"]["lambda_max"].as_f64().unwrap(),
                    f["coefficient_digest"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    };
    let fa = sub0_fits(rec_a);
    let fb = sub0_fits(rec_b);
    assert_eq!(fa.len(), 4);
    assert_eq!(
        fa, fb,
        "held-out terminal outcome leaked into earlier-stage HAL ratio sub-fold 0!"
    );
}
