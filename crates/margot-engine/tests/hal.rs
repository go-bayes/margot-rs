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
fn hal_auto_ratio_cv_has_zero_holdout_leakage_into_lambda_max() {
    let mut base = serde_json::to_value(common::multi_wave::input(1, false, 20)).unwrap();
    base["config"]["report_detail"] = json!("full");
    base["config"]["terminal"] = json!([{"algorithm": "mean"}, hal_candidate(6)]);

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
    let row_pos = rec_a["inner_membership"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, f)| f.as_u64() == Some(0))
        .find_map(|(id, _)| {
            let idx = pids.iter().position(|p| p.as_str() == Some(id.as_str()))?;
            outcomes[idx].is_number().then_some(idx)
        })
        .expect("observed participant in inner fold 0");
    base["cohort"]["outcome"][row_pos] = json!(999.0);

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
        .find(|r| r["task"].as_str() == Some(task_name.as_str()))
        .unwrap();

    // Every HAL fit on inner fold 0 (whose training split excludes held_out_id) must have
    // identical lambda_max, penalty, and coefficient_digest despite the huge holdout mutation.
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
    assert_eq!(fa.len(), 6);
    assert_eq!(
        fa, fb,
        "holdout outcome mutated inner fold 0 lambda_max/fits!"
    );
}
