#![forbid(unsafe_code)]
pub mod common;
use margot_data::{
    Missingness, MultiWaveCohort, MultiWaveCohortColumns, ObservationReason, Role, Side,
};
use margot_engine::{MultiWavePolicyImages, MultiWaveRunInput, MultiWaveRunReport, RunInput};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    process::{Command, Stdio},
};

use common::multi_wave::{input, input_atoms};

fn payload(input: &MultiWaveRunInput) -> Value {
    serde_json::to_value(input).unwrap()
}
fn run(v: Value) -> MultiWaveRunReport {
    serde_json::from_value::<MultiWaveRunInput>(v)
        .unwrap()
        .run()
        .unwrap()
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}");
}

#[test]
fn two_wave_reader_preserves_learning_support_and_paired_inference() {
    for binary in [false, true] {
        let mut v2 = payload(&input(2, binary, 8));
        v2["config"]["nesting_depth_limit"] = json!(1);
        v2["config"]["stage_one"] = json!([{"algorithm":"mean"},{"algorithm":{"forest":{"n_trees":3,"max_depth":2,"min_node_size":2}}}]);
        let mut v1 = v2.clone();
        v1["schema_version"] = json!(1);
        v1["config"]
            .as_object_mut()
            .unwrap()
            .remove("nesting_depth_limit");
        let col = v1["cohort"]["covariates"]["W"].as_object_mut().unwrap();
        col.remove("available_occasion");
        col.insert("available".into(), json!("first"));
        let old = serde_json::from_value::<RunInput>(v1)
            .unwrap()
            .run()
            .unwrap();
        let new = run(v2);
        close(new.contrast.point, if binary { 0.5 } else { 1. });
        if binary {
            close(new.risk_ratio.as_ref().unwrap().ratio.unwrap(), 2.);
        }
        let a = serde_json::to_value(old).unwrap();
        let b = serde_json::to_value(new).unwrap();
        for k in [
            "natural",
            "shift",
            "contrast",
            "arm_covariance",
            "risk_ratio",
            "outer_membership",
            "cross_fitted_laws",
            "fold_digest",
        ] {
            assert_eq!(a[k], b[k], "{k}");
        }
        for arm in ["natural_factors", "shift_factors"] {
            for k in ["support", "raw_joint", "raw_exposure_ratios", "threshold"] {
                assert_eq!(a[arm][k], b[arm][k], "{arm} {k}");
            }
        }
        let records = |v: &Value| {
            v["learning"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| (r["task"].as_str().unwrap().to_owned(), r.clone()))
                .collect::<BTreeMap<_, _>>()
        };
        let mut expected = records(&a);
        // The uncapped suffix uses only the second occasion's laws.
        for fold in 0..2 {
            for inner in 0..2 {
                for role in ["g1", "q1"] {
                    assert!(expected
                        .remove(&format!("outer/{fold}/m1/inner/{inner}/{role}"))
                        .is_some());
                }
            }
        }
        assert_eq!(expected, records(&b));
    }
}

#[test]
fn three_wave_factorial_recovers_both_policies_with_dropout() {
    for binary in [false, true] {
        for identity_first in [false, true] {
            let mut input = input(3, binary, 16);
            if identity_first {
                input.shift =
                    MultiWavePolicyImages::ByOccasion(vec![vec![0, 1], vec![1, 1], vec![1, 1]]);
            }
            input.config.fitting.skip_identity_exposure_laws = true;
            let report = input.run().unwrap();
            assert_eq!(
                (
                    report.nesting_mode,
                    report.effective_nesting_depth,
                    report.config.nesting_depth_limit
                ),
                ("partial", 1, Some(1))
            );
            let mut full_input = crate::input(3, binary, 16);
            if identity_first {
                full_input.shift =
                    MultiWavePolicyImages::ByOccasion(vec![vec![0, 1], vec![1, 1], vec![1, 1]]);
            }
            full_input.config.fitting.skip_identity_exposure_laws = true;
            full_input.config.nesting_depth_limit = Some(2);
            let full_report = full_input.run().unwrap();
            assert_eq!(
                (
                    full_report.nesting_mode,
                    full_report.effective_nesting_depth,
                    full_report.config.nesting_depth_limit
                ),
                ("full", 2, Some(2))
            );
            let serialised = serde_json::to_value(&report).unwrap();
            let fixed = serialised["learning"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| {
                    r["task"].as_str().unwrap().ends_with("/shift")
                        && r["validation_metric"] == "weighted_squared_error"
                        && r["candidates"][0]["validation_loss"].is_null()
                })
                .unwrap();
            assert_eq!(fixed["inner_membership"], json!({}));
            assert_eq!(fixed["candidates"][0]["validation_predictions"], json!({}));
            let means = if binary {
                (0.5, 1.)
            } else {
                (2.5, if identity_first { 3.5 } else { 4. })
            };
            close(report.natural.point, means.0);
            close(report.shift.point, means.1);
            close(report.contrast.point, means.1 - means.0);
            if binary {
                close(report.risk_ratio.unwrap().ratio.unwrap(), 2.);
            }
            for (t, stats) in report.shift_factors.support.iter().enumerate() {
                assert_eq!(stats.reached, 16 * 8 * (4 - t));
                assert_eq!(stats.reached_censored, 16 * 8);
                assert_eq!(stats.unreached, 16 * 8 * t);
                assert_eq!(
                    stats.skipped_identity_exposure_law,
                    identity_first && t == 0
                );
            }
            assert_eq!(
                report.shift_factors.raw_exposure_ratios["p0-0-0"][0],
                Some(if identity_first { 1. } else { 0. })
            );
            assert_eq!(
                report.shift_factors.raw_exposure_ratios["p0-0-0"][1..],
                [None, None]
            );
        }
    }
}

#[test]
fn four_wave_full_and_capped_nesting_replay_across_budgets() {
    let base = payload(&input(4, false, 32));
    for depth in [0, 2, 3] {
        let mut v = base.clone();
        v["config"]["nesting_depth_limit"] = json!(depth);
        let mut projection = None;
        for detail in ["full", "compact"] {
            v["config"]["report_detail"] = json!(detail);
            v["config"]["max_threads"] = json!(1);
            let fit = run(v.clone());
            close(fit.contrast.point, 2.0);
            assert_eq!(fit.effective_nesting_depth, depth);
            assert_eq!(fit.config.nesting_depth_limit, Some(depth));
            assert_eq!(
                fit.nesting_mode,
                match depth {
                    0 => "none",
                    3 => "full",
                    _ => "partial",
                }
            );
            let bytes = serde_json::to_vec(&fit).unwrap();
            v["config"]["max_threads"] = json!(8);
            assert!(
                bytes == serde_json::to_vec(&run(v.clone())).unwrap(),
                "thread-dependent report at depth {depth}, {detail}"
            );
            let summary = margot_engine::report_export::summary(&bytes).unwrap();
            let result = json!([
                summary,
                fit.training_factors,
                fit.shared_law_digest,
                fit.arm_covariance,
                fit.interval_unavailable_reasons
            ]);
            if detail == "compact" {
                let text = std::str::from_utf8(&bytes).unwrap();
                for name in [
                    "outer_membership",
                    "cross_fitted_laws",
                    "participant_d",
                    "inner_membership",
                    "validation_predictions",
                    "fold_membership",
                    "raw_exposure_ratios",
                ] {
                    assert!(!text.contains(&format!("\"{name}\"")), "{name}");
                }
            }
            if let Some(full) = projection.take() {
                assert_eq!(result, full);
            } else {
                projection = Some(result);
            }
            assert_eq!(fit.outer_membership.is_empty(), detail == "compact");
        }
    }
}

#[test]
fn late_holdout_mutations_leave_all_outer_training_fits_and_caps_unchanged() {
    for depth in [0, 2] {
        let mut x = if depth == 0 {
            selection_input(3, Some(0), 32)
        } else {
            input(3, false, 16)
        };
        x.config.fitting.trim = margot_core::Trim::try_from(0.99).unwrap();
        x.config.fitting.inference = margot_core::InferenceRequest::PointAllowed;
        let a = run(payload(&x));
        let c = &mut x.cohort;
        for (i, id) in c.participant_id.iter().enumerate() {
            if a.outer_membership[id] != 0 || !c.observation_masks[2][i] {
                continue;
            }
            c.exposure[2][i] = c.exposure[2][i].map(|v| 1 - v);
            c.covariates.get_mut("L3").unwrap().values[i] = Some(7.0);
            let observed = !c.observation_masks[3][i];
            c.observation_masks[3][i] = observed;
            c.observation_reason[2][i] = if observed {
                ObservationReason::Observed
            } else {
                ObservationReason::Lost
            };
            c.original_missingness.get_mut("Y").unwrap()[i] = if observed {
                Missingness::Recorded
            } else {
                Missingness::AfterDropout
            };
            c.outcome[i] = observed.then_some(17.);
        }
        let b = x.run().unwrap();
        let records = |r: &MultiWaveRunReport| {
            serde_json::to_vec(
                &r.learning
                    .iter()
                    .filter(|v| v.task.starts_with("outer/0/"))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let caps = |r: &MultiWaveRunReport| {
            serde_json::to_vec(
                &r.training_factors
                    .iter()
                    .filter(|v| v.context == "outer/0" || v.context.starts_with("outer/0/"))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        assert_eq!(records(&a), records(&b));
        if depth == 0 {
            assert_eq!(
                a.training_factors
                    .iter()
                    .filter(|r| r.context == "outer/0" && r.threshold.is_some())
                    .count(),
                2
            );
        }
        assert_eq!(caps(&a), caps(&b));
        assert_ne!(a.natural.point, b.natural.point);
        for fit in [&a, &b] {
            assert!(fit.contrast.confidence_interval.is_some());
            assert_eq!(
                fit.regularisation_status,
                margot_core::RegularisationStatus::Trimmed
            );
            assert!(fit.interval_unavailable_reasons.is_empty());
            for arm in [&fit.natural_factors, &fit.shift_factors] {
                let mut pool = arm
                    .raw_joint
                    .values()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                assert_eq!(pool.len(), 3 * fit.outer_membership.len());
                pool.sort_by(f64::total_cmp);
                let index = 1. + (pool.len() - 1) as f64 * 0.99;
                let (lo, hi) = (
                    pool[index.floor() as usize - 1],
                    pool[index.ceil() as usize - 1],
                );
                let h = index.fract();
                assert_eq!(
                    arm.threshold.unwrap().to_bits(),
                    if lo == hi { lo } else { (1. - h) * lo + h * hi }.to_bits()
                );
            }
        }
    }
}

#[test]
fn indexed_histories_masks_and_split_feasibility_fail_closed() {
    let x = input(3, false, 8);
    let reject = |change: fn(&mut MultiWaveCohortColumns)| {
        let mut c = x.cohort.clone();
        change(&mut c);
        assert!(MultiWaveCohort::new(c).is_err());
    };
    reject(|c| c.history_map[1].push("L3".into()));
    reject(|c| c.history_map[1].push("A2".into()));
    reject(|c| c.history_map[2].retain(|v| v != "A1"));
    reject(|c| c.observation_masks[3][0] = true);
    reject(|c| c.outcome[0] = Some(3.));
    reject(|c| c.weight_dependencies.push("L3".into()));
    reject(|c| c.observation_reason[2][0] = ObservationReason::Observed);
    reject(|c| {
        let col = c.covariates.remove("W").unwrap();
        c.covariates.insert("R4".into(), col);
    });
    let cohort = MultiWaveCohort::new(x.cohort.clone()).unwrap();
    let fold = cohort.assign_folds(2, 42).unwrap().partition(0).unwrap();
    let view = fold
        .predict_on(Side::Validation, Role::Exposure(1))
        .unwrap();
    assert_eq!(view.names(), ["W", "A1"]);
    assert!(fold.training(Role::Outcome(1), None).is_err());
    assert!(fold
        .predict_on(Side::Training, Role::Observation(3))
        .is_err());
    let bad = input(3, false, 2).run().unwrap_err().to_string();
    assert!(bad.contains("units"), "{bad}");
}

#[test]
fn three_wave_cli_inspects_and_exports_each_occasion() {
    let dir = common::Directory::create();
    let path = dir.0.join("input.json");
    let mut x = input(3, false, 16);
    x.config.fitting.record_timings = true;
    fs::write(&path, serde_json::to_vec(&x).unwrap()).unwrap();
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_margot-rs"))
            .args(args)
            .current_dir(&dir.0)
            .output()
            .unwrap()
    };
    for args in [
        &[
            "run",
            "input.json",
            "--checkpoint-dir",
            "checkpoint",
            "--threads",
            "2",
            "--report-detail",
            "compact",
            "--out",
            "fit.json",
        ][..],
        &["inspect", "fit.json"],
        &["export", "fit.json", "--out-dir", "tables"],
    ] {
        let out = cli(args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        if args[0] == "inspect" {
            let text = String::from_utf8(out.stdout).unwrap();
            assert!(text.contains("shift 3: reached"));
            assert!(text.contains("fitting_seconds"));
        }
    }
    assert!(dir.0.join("checkpoint/laws").is_dir());
    let support = fs::read_to_string(dir.0.join("tables/support.csv")).unwrap();
    assert_eq!(support.lines().count(), 7);
    assert!(dir.0.join("tables/estimates.csv").is_file());
    let timings = fs::read_to_string(dir.0.join("tables/timings.csv")).unwrap();
    let fit: Value = serde_json::from_slice(&fs::read(dir.0.join("fit.json")).unwrap()).unwrap();
    assert_eq!(timings.lines().count(), 4);
    let phases = ["fitting", "paired_sdr", "total"];
    for (row, phase) in timings.lines().skip(1).zip(phases) {
        let cells = row.split(',').collect::<Vec<_>>();
        assert_eq!(cells.len(), 3);
        assert_eq!(cells[0], phase);
        assert_eq!(
            cells[1].parse::<f64>().unwrap(),
            fit["timings"][format!("{}_seconds", cells[0])]
                .as_f64()
                .unwrap()
        );
        assert_eq!(cells[2], "");
    }
}

#[test]
fn version_two_inspection_requires_a_non_null_effective_depth() {
    let mut x = input(2, false, 4);
    x.config.nesting_depth_limit = Some(0);
    let mut report = serde_json::to_value(x.run().unwrap()).unwrap();
    let inspect =
        |v: &Value| margot_engine::report_export::summary(&serde_json::to_vec(v).unwrap());
    let summary = serde_json::to_value(inspect(&report).unwrap()).unwrap();
    assert_eq!(summary["effective_nesting_depth"], 0);
    let requires_depth = |v: &Value| {
        let error = inspect(v).err().expect("v2 requires a depth");
        assert!(
            error.to_string().contains("effective_nesting_depth"),
            "{error}"
        );
    };
    report
        .as_object_mut()
        .unwrap()
        .remove("effective_nesting_depth");
    requires_depth(&report);
    report["effective_nesting_depth"] = Value::Null;
    requires_depth(&report);
    report["schema_version"] = json!(1);
    assert!(inspect(&report).is_ok());
}

#[test]
fn run_replays_a_piped_cohort_that_precedes_the_schema_version() {
    let mut x = input(2, false, 4);
    x.config.nesting_depth_limit = Some(0);
    x.config.fitting.report_detail = margot_engine::ReportDetail::Compact;
    // Serialising this ordered map puts the cohort before schema_version.
    let input = payload(&x);
    let mut child = Command::new(env!("CARGO_BIN_EXE_margot-rs"))
        .args(["run", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &input).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report, serde_json::to_value(x.run().unwrap()).unwrap());
}

#[test]
fn indexed_exposure_laws_retain_multiclass_tree_predictions() {
    let mut x = input(3, false, 16);
    x.cohort.exposure_domain = vec![2, 0, 1];
    x.cohort.baseline_population_weight.fill(1.0);
    for column in &mut x.cohort.exposure {
        for (i, value) in column.iter_mut().enumerate() {
            // Eight exposure combinations per unit, each repeated for four dropout times.
            *value = value.map(|_| [0, 0, 0, 0, 1, 1, 1, 2][i / 4 % 8]);
        }
    }
    x.natural = MultiWavePolicyImages::Shared(vec![2, 0, 1]);
    x.shift = x.natural.clone();
    x.config.fitting.exposure = serde_json::from_value(json!([
        {"algorithm":{"forest":{"n_trees":3,"min_node_size":1000}}},
        {"algorithm":{"hist_gbm":{"n_rounds":3,"min_child_weight":1.0}}}
    ]))
    .unwrap();
    let fit = x.run().unwrap();
    close(fit.contrast.point, 0.);
    // Both learners have a single leaf. These counts tally exposure labels 0, 1, 2
    // in the three seeded bootstrap samples, by occasion and held-out inner fold.
    let forest_counts = [
        [[172, 155, 57], [219, 125, 40]],
        [[136, 116, 36], [153, 104, 31]],
        [[85, 80, 27], [96, 69, 27]],
    ];
    let mut seen = [false; 3];
    for task in &fit.learning {
        if let Some(t) = task.task.strip_prefix("outer/0/g/") {
            let t = t.parse::<usize>().unwrap() - 1;
            seen[t] = true;
            assert_eq!(task.candidates.len(), 2);
            for (j, c) in task.candidates.iter().enumerate() {
                assert!(c.failure.is_none(), "{:?}", c.failure);
                assert!(!c.validation_predictions.is_empty());
                for (id, p) in &c.validation_predictions {
                    assert_eq!(p.len(), 3);
                    let fold = usize::from(task.inner_membership[id]);
                    let counts = if j == 0 {
                        forest_counts[t][fold]
                    } else {
                        [4, 3, 1]
                    };
                    let total = f64::from(counts.iter().sum::<i32>());
                    for (&probability, label) in p.iter().zip([2, 0, 1]) {
                        close(probability, f64::from(counts[label]) / total);
                    }
                }
            }
        }
    }
    assert_eq!(seen, [true; 3]);
    for law in fit.cross_fitted_laws.values().flatten().flatten() {
        assert_eq!(law.g.len(), 3);
        margot_data::check_probabilities(&law.g).unwrap();
    }
}

#[test]
fn outcome_three_shifts_only_the_current_exposure() {
    let x = input(3, false, 4);
    let cohort = MultiWaveCohort::new(x.cohort).unwrap();
    let fold = cohort.assign_folds(2, 42).unwrap().partition(0).unwrap();
    let view = fold.predict_on(Side::Validation, Role::Outcome(2)).unwrap();
    assert_eq!(view.names(), ["W", "A1", "A2", "L3", "A3"]);
    let swap = margot_data::PolicySpec::new(vec![0, 1], vec![1, 0]).unwrap();
    assert!(!view.is_empty());
    for i in 0..view.len() {
        let observed = view.features(i).unwrap();
        let shifted = view.shifted_features(i, &swap).unwrap();
        assert_eq!(shifted[..4], observed[..4]);
        assert_eq!(shifted[4], 1. - observed[4]);
    }
}

fn selection_input(waves: usize, depth: Option<usize>, clusters: usize) -> MultiWaveRunInput {
    let mut x = input_atoms(waves, false, clusters, &[0, 1, 2, (1 << waves) - 1]);
    x.config.nesting_depth_limit = depth;
    x.config.fitting.stage_one = serde_json::from_value(json!([
        {"algorithm":"mean"},
        {"algorithm":"ridge","penalty_grid":{"folds":2,"penalties":[0.1,0.001]}},
        {"algorithm":{"forest":{"n_trees":2,"max_depth":2,"min_node_size":2}}},
        {"algorithm":{"hist_gbm":{"n_rounds":2,"max_depth":2}}}
    ]))
    .unwrap();
    x
}

fn target_depth(r: &MultiWaveRunReport) -> usize {
    // Terminal regressions are fitted exactly once per target chain. Learner
    // scoring and penalty CV have their own internal splits within those chains.
    let suffix = format!("/m/{}", r.occasions);
    r.learning
        .iter()
        .filter(|r| r.task.ends_with(&suffix))
        .map(|r| r.task.matches("/inner/").count() + r.task.matches("/penalty/").count())
        .max()
        .unwrap()
}

#[test]
fn depth_one_stage_one_penalties_score_with_their_own_terminal_fit() {
    let mut x = input(2, false, 16);
    x.config.nesting_depth_limit = Some(1);
    x.config.fitting.stage_one = serde_json::from_value(json!([
        {"algorithm":"ridge","penalty_grid":{"folds":2,"penalties":[0.1,0.001]}}
    ]))
    .unwrap();
    x.cohort.baseline_population_weight.fill(1.0);
    let seed = x.config.fitting.root_seed;
    let cohort = MultiWaveCohort::new(x.cohort.clone()).unwrap();
    let outer = cohort.assign_folds(2, seed).unwrap().partition(0).unwrap();
    let inner = outer
        .nested_folds(2, seed, "outer/0/m1")
        .unwrap()
        .partition(0)
        .unwrap();
    let context = "outer/0/m1/inner/0/penalty/2";
    let splits = inner.nested_folds(2, seed, context).unwrap();
    let membership: BTreeMap<_, _> = splits.membership().collect();
    for (id, outcome) in x.cohort.participant_id.iter().zip(&mut x.cohort.outcome) {
        if let Some(y) = outcome {
            *y = if membership.get(id.as_str()) == Some(&0) {
                10.0
            } else {
                0.0
            };
        }
    }
    let fit = x.run().unwrap();
    let stage_one = fit
        .learning
        .iter()
        .find(|r| r.task == "outer/0/m1/natural")
        .unwrap();
    let tuning = stage_one.candidates[0]
        .tuning
        .iter()
        .find(|p| p.context == context)
        .unwrap();
    // Each penalty fold trains on a constant outcome (0 or 10). Half the held-out
    // targets equal that training mean. The other half have residual +20 or -20
    // because the observation factor is 2. Using the pooled mean of 5 gives 125.
    assert_eq!(tuning.losses.len(), 2);
    for &loss in &tuning.losses {
        close(loss, 200.0);
    }
}

#[test]
fn penalised_libraries_replay_at_zero_and_one_target_levels() {
    for waves in [3, 4] {
        for depth in [0, 1] {
            let mut x = selection_input(waves, Some(depth), 32);
            let mut full = None;
            for detail in [
                margot_engine::ReportDetail::Full,
                margot_engine::ReportDetail::Compact,
            ] {
                x.config.fitting.report_detail = detail;
                x.config.fitting.max_threads = 1;
                let serial = run(payload(&x));
                assert_eq!(serial.effective_nesting_depth, depth);
                // Penalty scoring at depth one fits a depth-zero suffix within the inner fold.
                assert_eq!(target_depth(&serial), if depth == 0 { 0 } else { 2 });
                let tuned = serial
                    .learning
                    .iter()
                    .filter(|r| r.library.len() == 4)
                    .collect::<Vec<_>>();
                assert!(!tuned.is_empty());
                for r in tuned {
                    for candidate in &r.candidates {
                        assert!(
                            candidate.failure.is_none(),
                            "{}: {:?}",
                            r.task,
                            candidate.failure
                        );
                    }
                    assert!(r.candidates[1].tuning.iter().any(|p| p.selected.is_some()));
                }
                let bytes = serde_json::to_vec(&serial).unwrap();
                let text = std::str::from_utf8(&bytes).unwrap();
                for field in [
                    "inner_membership",
                    "validation_predictions",
                    "fold_membership",
                ] {
                    assert_eq!(
                        text.contains(&format!("\"{field}\"")),
                        detail == margot_engine::ReportDetail::Full
                    );
                }
                x.config.fitting.max_threads = 8;
                let parallel = run(payload(&x));
                assert!(
                    bytes == serde_json::to_vec(&parallel).unwrap(),
                    "T={waves}, D={depth}, detail={detail:?}"
                );
                let summary = margot_engine::report_export::summary(&bytes).unwrap();
                assert!(serial.contrast.confidence_interval.is_some());
                let projection = serde_json::to_vec(&(
                    summary,
                    serial.training_factors,
                    serial.arm_covariance,
                    serial.shared_law_digest,
                    serial
                        .learning
                        .iter()
                        .map(|r| r.combination.weights())
                        .collect::<Vec<_>>(),
                ))
                .unwrap();
                if let Some(expected) = &full {
                    assert!(&projection == expected, "T={waves}, D={depth}");
                } else {
                    full = Some(projection);
                }
            }
        }
    }
}

#[test]
fn six_occasions_share_one_tree_at_the_default_depth() {
    let mut x = selection_input(6, None, 64);
    x.config.fitting.report_detail = margot_engine::ReportDetail::Compact;
    let fit = x.run().unwrap();
    assert_eq!(fit.effective_nesting_depth, 1);
    assert_eq!(fit.nesting_mode, "partial");
    assert_eq!(fit.config.nesting_depth_limit, Some(1));
    assert_eq!(target_depth(&fit), 2);

    let mut depth_two = selection_input(6, Some(2), 64);
    depth_two.config.fitting.report_detail = margot_engine::ReportDetail::Compact;
    let fit_two = depth_two.run().unwrap();
    assert_eq!(fit_two.effective_nesting_depth, 2);
    assert_eq!(fit_two.nesting_mode, "partial");
    assert_eq!(fit_two.config.nesting_depth_limit, Some(2));
    assert_eq!(target_depth(&fit_two), 3);
    for fold in 0..fit_two.config.fitting.outer_folds {
        let prefix = format!("outer/{fold}/");
        let terminals = fit_two
            .learning
            .iter()
            .filter(|r| r.task.starts_with(&prefix) && r.task.ends_with("/m/6"))
            .count();
        // Four direct children of at most nine chains each, plus four depth-zero penalty chains.
        assert!(
            terminals <= 1 + 4 * 9 + 4,
            "{terminals} terminal fits in fold {fold}"
        );
    }
    assert!(fit_two
        .learning
        .iter()
        .filter(|r| r.library.len() == 4)
        .all(|r| r.candidates.iter().all(|c| c.failure.is_none())));
}

#[test]
fn rejects_oversized_target_tree_before_checking_fit_feasibility() {
    let mut x = input_atoms(16, false, 2, &[0, 1]);
    x.config.nesting_depth_limit = Some(15);
    assert!(
        matches!(x.run(), Err(margot_engine::EngineError::Invalid(message)) if message.contains("1024"))
    );
}

#[test]
fn depth_one_budget_counts_candidate_penalty_folds() {
    // 1 outer + 31 inner + p refit folds + 31*p candidate penalty folds.
    for (penalty_folds, expected_error) in [(31, "insufficient independent units"), (32, "1024")] {
        let mut x = input(2, false, 2);
        x.config.nesting_depth_limit = Some(1);
        x.config.fitting.inner_folds = 31;
        x.config.fitting.stage_one = serde_json::from_value(json!([
            {"algorithm":"ridge","penalty_grid":{"folds":penalty_folds,"penalties":[0.1, 0.001]}}
        ]))
        .unwrap();
        let error = x.run().unwrap_err().to_string();
        assert!(error.contains(expected_error), "{error}");
    }
}

#[test]
fn rejects_unknown_version_two_configuration_field() {
    let mut v = payload(&input(3, false, 2));
    v["config"]["nesting_dept_limit"] = json!(1);
    let err = serde_json::from_value::<MultiWaveRunInput>(v)
        .err()
        .unwrap();
    assert!(err.to_string().contains("nesting_dept_limit"), "{err}");
}

fn confounded_population() -> MultiWaveRunInput {
    // Each cluster is one exact copy of the finite population. Every training
    // and validation fold therefore has the population conditional frequencies.
    let mut x = input(3, false, 0);
    x.config.nesting_depth_limit = Some(1);
    let c = &mut x.cohort;
    let mut add = |unit: usize, w: i32, exposures: [i32; 3], l3: i32, last: usize, count: usize| {
        let [a1, a2, a3] = exposures;
        // Balance a nonzero terminal residual within every observed cell.
        for replicate in 0..2 * count {
            let noise = if replicate % 2 == 0 { -1 } else { 1 };
            c.participant_id.push(format!("p{}", c.outcome.len()));
            c.cluster_id.as_mut().unwrap().push(format!("u{unit}"));
            c.baseline_population_weight.push(1.);
            c.covariates
                .get_mut("W")
                .unwrap()
                .values
                .push(Some(w.into()));
            c.covariates
                .get_mut("L3")
                .unwrap()
                .values
                .push((last >= 2).then_some(l3.into()));
            for (t, a) in exposures.iter().enumerate() {
                c.exposure[t].push((t <= last).then_some(*a));
                c.observation_reason[t].push(if t > last {
                    ObservationReason::NotReached
                } else if t == last {
                    ObservationReason::Lost
                } else {
                    ObservationReason::Observed
                });
            }
            for (t, mask) in c.observation_masks.iter_mut().enumerate() {
                mask.push(t <= last);
            }
            c.outcome.push(
                (last == 3).then_some(f64::from(1 + 2 * w + a1 + 2 * a2 + 3 * l3 + 4 * a3 + noise)),
            );
        }
    };
    for unit in 0..8 {
        for w in 0..=1 {
            for a1 in 0..=1 {
                add(unit, w, [a1, 0, 0], 0, 0, 8);
                for a2 in 0..=1 {
                    add(unit, w, [a1, a2, 0], 0, 1, 4);
                    for l3 in 0..=1 {
                        // P(L3=1 | A2) = 1/4 + A2/2. The log odds for A3 and R4 are
                        // (W + L3 - 1) log(2) and (W - L3) log(2), respectively.
                        let reached = if l3 == a2 { 18 } else { 6 };
                        let probability = |log2_odds| match log2_odds {
                            -1 => (1, 3),
                            0 => (1, 2),
                            1 => (2, 3),
                            _ => unreachable!(),
                        };
                        let (g, g_den) = probability(w + l3 - 1);
                        let (q, q_den) = probability(w - l3);
                        for a3 in 0..=1 {
                            let exposed = reached * if a3 == 1 { g } else { g_den - g } / g_den;
                            assert_eq!(exposed * q % q_den, 0);
                            let observed = exposed * q / q_den;
                            add(unit, w, [a1, a2, a3], l3, 2, exposed - observed);
                            add(unit, w, [a1, a2, a3], l3, 3, observed);
                        }
                    }
                }
            }
        }
    }
    for (name, t) in [
        ("W", 0),
        ("A1", 0),
        ("A2", 1),
        ("A3", 2),
        ("L3", 2),
        ("Y", 3),
    ] {
        c.original_missingness.insert(
            name.into(),
            c.observation_masks[t]
                .iter()
                .map(|&seen| {
                    if seen {
                        Missingness::Recorded
                    } else {
                        Missingness::AfterDropout
                    }
                })
                .collect(),
        );
    }
    x
}

#[test]
fn confounded_three_wave_population_is_doubly_robust() {
    let mut x = confounded_population();
    let learner = |algorithm| {
        serde_json::from_value(json!([{"algorithm": algorithm, "controls":
        {"penalty": 1e-12, "tolerance": 1e-12, "max_iterations": 200}}]))
        .unwrap()
    };
    // Naturally each binary covariate and exposure has mean 1/2. Setting
    // all exposures to 1 also raises mean L3 to 3/4 via A2.
    let truth = |r: &MultiWaveRunReport| {
        for (value, expected) in [
            (r.natural.point, 7.),
            (r.shift.point, 11.25),
            (r.contrast.point, 4.25),
        ] {
            assert!((value - expected).abs() < 1e-8, "{value} vs {expected}");
        }
    };
    let misspecified = run(payload(&x));
    assert!((misspecified.shift.point - 11.25).abs() > 0.1);
    x.config.fitting.terminal = learner("ridge");
    x.config.fitting.stage_one = learner("ridge");
    truth(&run(payload(&x)));

    x.config.fitting.exposure = learner("proportional_odds");
    x.config.fitting.observation = learner("logistic");
    x.config.fitting.terminal = learner("mean");
    x.config.fitting.stage_one = learner("mean");
    truth(&run(payload(&x)));

    let trees = serde_json::from_value::<Vec<_>>(json!([
        {"algorithm":{"forest":{"n_trees":2,"max_depth":2,"min_node_size":2}}},
        {"algorithm":{"hist_gbm":{"n_rounds":2,"max_depth":2}}}
    ]))
    .unwrap();
    x.config.fitting.terminal = trees.clone();
    x.config.fitting.stage_one = trees;
    let flexible = x.run().unwrap();
    truth(&flexible);
    for task in flexible.learning.iter().filter(|r| r.library.len() == 2) {
        for candidate in &task.candidates {
            assert!(
                candidate.failure.is_none(),
                "{}: {:?}",
                task.task,
                candidate.failure
            );
            let mut scores = candidate.validation_predictions.values().map(|v| v[0]);
            let first = scores.next().unwrap();
            assert!(
                scores.any(|p| p != first),
                "constant predictions in {}",
                task.task
            );
        }
    }
}

#[test]
fn preflight_names_the_empty_terminal_validation_fold() {
    let mut x = input(3, false, 8);
    let cohort = MultiWaveCohort::new(x.cohort.clone()).unwrap();
    let part = cohort.assign_folds(2, 42).unwrap().partition(0).unwrap();
    let folds = part.nested_folds(2, 42, "outer/0/m/3").unwrap();
    let split = folds.partition(0).unwrap();
    let ids: std::collections::BTreeSet<_> = split.row_ids(Side::Validation).collect();
    for (i, id) in x.cohort.participant_id.iter().enumerate() {
        if ids.contains(id.as_str()) && x.cohort.observation_masks[3][i] {
            x.cohort.observation_masks[3][i] = false;
            x.cohort.observation_reason[2][i] = ObservationReason::Lost;
            x.cohort.outcome[i] = None;
            x.cohort.original_missingness.get_mut("Y").unwrap()[i] = Missingness::AfterDropout;
        }
    }
    assert!(
        matches!(x.run(), Err(margot_engine::EngineError::Invalid(message))
        if message == "outer/0/m/3/inner/0: empty terminal validation risk set")
    );
}

#[test]
fn default_nesting_labels_and_legacy_capped_in_sample_deserialise() {
    let two_wave = input(2, false, 8).run().unwrap();
    assert_eq!(
        (
            two_wave.effective_nesting_depth,
            two_wave.nesting_mode,
            two_wave.config.nesting_depth_limit
        ),
        (1, "full", Some(1))
    );

    let four_wave = input(4, false, 16).run().unwrap();
    assert_eq!(
        (
            four_wave.effective_nesting_depth,
            four_wave.nesting_mode,
            four_wave.config.nesting_depth_limit
        ),
        (1, "partial", Some(1))
    );

    let mut legacy = serde_json::to_value(&four_wave).unwrap();
    legacy["nesting_mode"] = json!("capped_in_sample");
    let bytes = serde_json::to_vec(&legacy).unwrap();
    let parsed: MultiWaveRunReport = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.nesting_mode, "capped_in_sample");
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let summary_json = serde_json::to_value(&summary).unwrap();
    assert_eq!(summary_json["nesting_mode"], json!("capped_in_sample"));
}

#[test]
fn degraded_exposure_law_surfaces_in_reports_and_fails_when_requested() {
    let make_degraded = |detail, fail| {
        let mut x = input(2, false, 8);
        x.config.fitting.skip_identity_exposure_laws = true;
        x.config.fitting.report_detail = detail;
        x.config.fitting.fail_on_degraded_exposure_law = fail;
        x.config.fitting.exposure = serde_json::from_value(json!([
            {"algorithm": "mean"},
            {"algorithm": "proportional_odds", "controls": {"penalty": 1e-12, "tolerance": 1e-300, "max_iterations": 1}}
        ]))
        .unwrap();
        x
    };

    for detail in [
        margot_engine::ReportDetail::Full,
        margot_engine::ReportDetail::Compact,
    ] {
        let report = make_degraded(detail, false).run().unwrap();
        assert!(!report.degraded_exposure_laws.is_empty());
        assert!(report.degraded_exposure_laws.iter().all(|d| {
            d.failed_candidates == vec!["1/proportional_odds".to_owned()]
                && d.surviving_candidates == vec!["0/mean".to_owned()]
        }));
        let bytes = serde_json::to_vec(&report).unwrap();
        let summary = margot_engine::report_export::summary(&bytes).unwrap();
        let summary_json = serde_json::to_value(&summary).unwrap();
        assert_eq!(
            summary_json["degraded_exposure_laws"]
                .as_array()
                .unwrap()
                .len(),
            report.degraded_exposure_laws.len()
        );
        let mut text = Vec::new();
        margot_engine::report_export::write_text(&mut text, &summary).unwrap();
        assert!(String::from_utf8(text)
            .unwrap()
            .contains("exposure law(s) degraded to mean-only after candidate failure"));
    }

    assert!(matches!(
        make_degraded(margot_engine::ReportDetail::Full, true).run(),
        Err(margot_engine::EngineError::SharedLaw(inner))
            if inner.to_string().contains("exposure law degraded to mean-only after candidate failure")
    ));

    // When a non-mean candidate succeeds, degraded_exposure_laws must stay empty.
    let mut healthy = input(2, false, 8);
    healthy.config.fitting.exposure = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": "proportional_odds"}
    ]))
    .unwrap();
    healthy.config.fitting.fail_on_degraded_exposure_law = true;
    let ok = healthy.run().unwrap();
    assert!(ok.degraded_exposure_laws.is_empty());
}

#[test]
fn eif_report_detail_emits_unit_d_only_when_intervals_eligible_and_roundtrips_cleanly() {
    let mut full_in = input(3, true, 16);
    full_in.config.fitting.report_detail = margot_engine::ReportDetail::Full;
    let full = full_in.run().unwrap();

    let mut eif_in = input(3, true, 16);
    eif_in.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    let eif = eif_in.run().unwrap();

    assert_eq!(eif.natural.point, full.natural.point);
    assert_eq!(eif.shift.point, full.shift.point);
    assert_eq!(eif.contrast.point, full.contrast.point);
    assert_eq!(eif.natural.standard_error, full.natural.standard_error);
    assert_eq!(eif.shift.standard_error, full.shift.standard_error);
    assert_eq!(eif.contrast.standard_error, full.contrast.standard_error);
    assert_eq!(eif.natural.unit_d, full.natural.unit_d);
    assert_eq!(eif.shift.unit_d, full.shift.unit_d);
    assert_eq!(eif.natural.unit_d.len(), eif.independent_units);
    assert!(eif.contrast.unit_d.is_empty());

    let bytes = serde_json::to_vec(&eif).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    for stripped in [
        "\"outer_membership\"",
        "\"cross_fitted_laws\"",
        "\"participant_d\"",
        "\"unit_u\"",
        "\"augmented_outcome\"",
        "\"validation_predictions\"",
    ] {
        assert!(!text.contains(stripped), "Eif report leaked {stripped}");
    }
    assert!(text.contains("\"unit_d\""));
    let parsed: MultiWaveRunReport = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.natural.unit_d, eif.natural.unit_d);
    assert_eq!(parsed.shift.unit_d, eif.shift.unit_d);

    let full_summary =
        margot_engine::report_export::summary(&serde_json::to_vec(&full).unwrap()).unwrap();
    let eif_summary = margot_engine::report_export::summary(&bytes).unwrap();
    assert_eq!(
        serde_json::to_value(&eif_summary).unwrap(),
        serde_json::to_value(&full_summary).unwrap()
    );

    // Point-only Eif report omits unit_d and rejects forged unit_d on deserialisation.
    let mut point_only = input(3, true, 16);
    point_only.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    point_only.config.fitting.inference = margot_engine::InferenceRequest::PointOnly;
    let po_report = point_only.run().unwrap();
    assert!(po_report.natural.unit_d.is_empty());
    assert!(po_report.shift.unit_d.is_empty());
    let mut forged = serde_json::to_value(&po_report).unwrap();
    forged["natural"]["unit_d"] = json!({"c0": 0.1});
    assert!(serde_json::from_value::<MultiWaveRunReport>(forged).is_err());

    // Eligible Eif report also rejects forged contrast.unit_d.
    let mut forged_contrast = serde_json::to_value(&eif).unwrap();
    forged_contrast["contrast"]["unit_d"] = json!({"c0": 0.1});
    assert!(serde_json::from_value::<MultiWaveRunReport>(forged_contrast).is_err());
}

#[test]
fn positive_trim_scopes_preserve_fold_isolation_and_single_arm_parity() {
    use margot_core::{Trim, TrimScope};

    for scope in [TrimScope::PooledPositive, TrimScope::PerOccasionPositive] {
        let mut x = selection_input(3, Some(0), 32);
        x.config.fitting.trim = Trim::with_scope(0.95, scope).unwrap();
        x.config.fitting.inference = margot_core::InferenceRequest::PointAllowed;
        let a = run(payload(&x));
        // Mutate wave 3 in outer fold 0; outer/0 training learning and caps must be bit-identical.
        let c = &mut x.cohort;
        for (i, id) in c.participant_id.iter().enumerate() {
            if a.outer_membership[id] != 0 || !c.observation_masks[2][i] {
                continue;
            }
            c.exposure[2][i] = c.exposure[2][i].map(|v| 1 - v);
            c.covariates.get_mut("L3").unwrap().values[i] = Some(7.0);
            c.outcome[i] = c.observation_masks[3][i].then_some(17.0);
        }
        let b = x.run().unwrap();
        let records = |r: &MultiWaveRunReport| {
            serde_json::to_vec(
                &r.learning
                    .iter()
                    .filter(|v| v.task.starts_with("outer/0/"))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let caps = |r: &MultiWaveRunReport| {
            serde_json::to_vec(
                &r.training_factors
                    .iter()
                    .filter(|v| v.context == "outer/0" || v.context.starts_with("outer/0/"))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        assert_eq!(records(&a), records(&b));
        assert_eq!(caps(&a), caps(&b));

        // Per-occasion mode sets scalar threshold = None while populating per-occasion support.cap_threshold.
        if scope == TrimScope::PerOccasionPositive {
            assert_eq!(a.shift_factors.threshold, None);
            assert!(a
                .shift_factors
                .support
                .iter()
                .all(|s| s.cap_threshold.is_some()));
        } else {
            assert!(a.shift_factors.threshold.is_some());
        }

        // Exported summary carries nondefault trim_scope.
        let summary =
            margot_engine::report_export::summary(&serde_json::to_vec(&a).unwrap()).unwrap();
        let summary_json = serde_json::to_value(&summary).unwrap();
        assert_eq!(summary_json["trim_scope"], json!(scope));
    }

    // Single-arm T=1: pooled_positive and per_occasion_positive produce identical estimates.
    let mut single_pos = input(1, true, 16);
    single_pos.config.fitting.trim = Trim::with_scope(0.9, TrimScope::PooledPositive).unwrap();
    let sa_pos = margot_engine::MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: single_pos.cohort.clone(),
        policy: single_pos.shift.clone(),
        config: margot_engine::MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: single_pos.config.clone(),
        },
    }
    .run()
    .unwrap();
    let mut sa_occ_cfg = single_pos.config.clone();
    sa_occ_cfg.fitting.trim = Trim::with_scope(0.9, TrimScope::PerOccasionPositive).unwrap();
    let sa_occ = margot_engine::MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: single_pos.cohort,
        policy: single_pos.shift,
        config: margot_engine::MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: sa_occ_cfg,
        },
    }
    .run()
    .unwrap();
    assert_eq!(sa_pos.policy.point, sa_occ.policy.point);
    assert_eq!(sa_pos.policy.standard_error, sa_occ.policy.standard_error);
    assert_eq!(sa_occ.policy_factors.threshold, None);
    assert_eq!(
        sa_occ.policy_factors.support[0].cap_threshold,
        sa_pos.policy_factors.threshold
    );
}

#[test]
fn discrete_stage_one_shift_and_single_arm_law_store_recovery_and_invalidation() {
    let base = input(2, false, 16);
    let mut base_cfg = base.config;
    base_cfg.fitting.record_timings = true;
    base_cfg.nesting_depth_limit = Some(0);
    let law_dir = std::env::temp_dir().join(format!(
        "margot_discrete_stage1_shift_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let opts = margot_engine::PipelineOptions {
        law_store_dir: Some(law_dir.clone()),
        ..Default::default()
    };
    let make_paired =
        |shift: margot_engine::MultiWavePolicyImages| margot_engine::MultiWaveRunInput {
            schema_version: 2,
            cohort: base.cohort.clone(),
            natural: base.natural.clone(),
            shift,
            config: base_cfg.clone(),
        };

    // 1. Cold stochastic kernel paired run populates natural and shifted stage-one laws.
    let shift_a = margot_engine::MultiWavePolicyImages::Tagged(margot_data::PolicyInput::Kernel {
        matrix: None,
        by_occasion: Some(vec![
            vec![vec![0.25, 0.75], vec![0.1, 0.9]],
            vec![vec![0.2, 0.8], vec![0.05, 0.95]],
        ]),
    });
    let cold = make_paired(shift_a.clone())
        .run_with_options(&opts)
        .unwrap();
    let rec_cold = cold
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_cold.recovered_natural_stage_one_laws, 0);
    assert_eq!(rec_cold.recovered_shift_stage_one_laws, 0);

    // 2. Warm repeat recovers both natural and shifted stage-one laws bit-for-bit.
    let warm = make_paired(shift_a.clone())
        .run_with_options(&opts)
        .unwrap();
    let rec_warm = warm
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_warm.recovered_natural_stage_one_laws, 2);
    assert_eq!(rec_warm.recovered_shift_stage_one_laws, 2);
    assert_eq!(warm.natural.point.to_bits(), cold.natural.point.to_bits());
    assert_eq!(warm.shift.point.to_bits(), cold.shift.point.to_bits());
    assert_eq!(warm.contrast.point.to_bits(), cold.contrast.point.to_bits());

    // 3. Changing wave-1 stochastic kernel (same wave-2 kernel) must miss m1/shift and match cold.
    let shift_b = margot_engine::MultiWavePolicyImages::Tagged(margot_data::PolicyInput::Kernel {
        matrix: None,
        by_occasion: Some(vec![
            vec![vec![0.45, 0.55], vec![0.15, 0.85]],
            vec![vec![0.2, 0.8], vec![0.05, 0.95]],
        ]),
    });
    let warm_b = make_paired(shift_b.clone())
        .run_with_options(&opts)
        .unwrap();
    let rec_b = warm_b
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_b.recovered_natural_stage_one_laws, 2);
    assert_eq!(rec_b.recovered_shift_stage_one_laws, 0);
    let cold_b = make_paired(shift_b.clone()).run().unwrap();
    assert_eq!(warm_b.shift.point.to_bits(), cold_b.shift.point.to_bits());

    // 4. Single-arm stochastic kernel recovers shifted stage-one laws and invalidates on kernel change.
    let make_single =
        |policy: margot_engine::MultiWavePolicyImages| margot_engine::MultiWaveSingleArmRunInput {
            schema_version: 2,
            cohort: base.cohort.clone(),
            policy,
            config: margot_engine::MultiWaveSingleArmRunConfig {
                retain_stage_predictions: false,
                base: base_cfg.clone(),
            },
        };
    let sa_store_dir = std::env::temp_dir().join(format!(
        "margot_discrete_single_arm_stage1_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let sa_opts = margot_engine::PipelineOptions {
        law_store_dir: Some(sa_store_dir.clone()),
        ..Default::default()
    };
    let sa_cold_nostore = make_single(shift_a.clone()).run().unwrap();
    let sa_populate = make_single(shift_a.clone())
        .run_with_options(&sa_opts)
        .unwrap();
    assert_eq!(
        sa_populate
            .timings
            .as_ref()
            .and_then(|t| t.law_recovery.as_ref())
            .unwrap()
            .recovered_shift_stage_one_laws,
        0
    );
    let sa_warm = make_single(shift_a).run_with_options(&sa_opts).unwrap();
    let rec_sa = sa_warm
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_sa.recovered_shift_stage_one_laws, 2);
    assert_eq!(
        sa_warm.policy.point.to_bits(),
        sa_cold_nostore.policy.point.to_bits()
    );
    let sa_alt_warm = make_single(shift_b.clone())
        .run_with_options(&sa_opts)
        .unwrap();
    assert_eq!(
        sa_alt_warm
            .timings
            .as_ref()
            .and_then(|t| t.law_recovery.as_ref())
            .unwrap()
            .recovered_shift_stage_one_laws,
        0
    );
    let sa_alt_cold = make_single(shift_b).run().unwrap();
    assert_eq!(
        sa_alt_warm.policy.point.to_bits(),
        sa_alt_cold.policy.point.to_bits()
    );

    let _ = std::fs::remove_dir_all(&law_dir);
    let _ = std::fs::remove_dir_all(&sa_store_dir);
}

#[test]
fn t1_paired_estimation_matches_single_arm_and_allows_empty_stage_one() {
    let mut paired_in = input(1, false, 16);
    // Vary outcome across clusters so cluster-level contrast totals have positive variance.
    for (i, y) in paired_in.cohort.outcome.iter_mut().enumerate() {
        if let Some(v) = y {
            let cluster_idx = (i / 4) as f64;
            let a1 = f64::from(paired_in.cohort.exposure[0][i].unwrap_or(0));
            *v += 0.15 * cluster_idx * a1 + 0.05 * cluster_idx;
        }
    }
    paired_in.config.fitting.stage_one.clear();
    let cohort_sa = paired_in.cohort.clone();
    let nat_sa = paired_in.natural.clone();
    let shift_sa = paired_in.shift.clone();
    let cfg_sa = paired_in.config.clone();
    let paired = paired_in.run().unwrap();
    assert_eq!(paired.occasions, 1);
    assert!(paired.contrast.standard_error.is_some());
    assert!(paired
        .contrast
        .diagnostics
        .top_1pct_contrast_variance_share
        .is_some());
    assert!(paired
        .contrast
        .diagnostics
        .max_unit_contrast_variance_share
        .is_some());
    assert!(paired.contrast.diagnostics.contrast_n_var.is_some());

    let sa_nat = margot_engine::MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cohort_sa.clone(),
        policy: nat_sa.clone(),
        config: margot_engine::MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: cfg_sa.clone(),
        },
    }
    .run()
    .unwrap();
    let sa_shift = margot_engine::MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cohort_sa.clone(),
        policy: shift_sa.clone(),
        config: margot_engine::MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: cfg_sa.clone(),
        },
    }
    .run()
    .unwrap();

    assert!((paired.natural.point - sa_nat.policy.point).abs() < 1e-12);
    assert!((paired.shift.point - sa_shift.policy.point).abs() < 1e-12);
    assert!((paired.contrast.point - (sa_shift.policy.point - sa_nat.policy.point)).abs() < 1e-12);

    // T = 1 paired batch run matches single-run paired report and exports cleanly.
    let batch_req = json!({
        "schema_version": 2,
        "natural": nat_sa,
        "shift": shift_sa,
        "config": cfg_sa,
        "shared": {
            "participant_id": cohort_sa.participant_id,
            "cluster_id": cohort_sa.cluster_id,
            "baseline_population_weight": cohort_sa.baseline_population_weight,
            "exposure_domain": cohort_sa.exposure_domain,
            "exposure": cohort_sa.exposure,
            "covariates": cohort_sa.covariates,
            "history_map": cohort_sa.history_map,
            "weight_dependencies": cohort_sa.weight_dependencies,
            "observation_masks": [cohort_sa.observation_masks[0]]
        },
        "outcomes": [{
            "name": "y1",
            "outcome_kind": "continuous",
            "final_mask": cohort_sa.observation_masks[1],
            "outcome": cohort_sa.outcome,
            "terminal": null,
            "stage_one": null,
            "observation_final": null
        }]
    });
    let batch_in: margot_engine::MultiWaveBatchRunInput =
        serde_json::from_value(batch_req).unwrap();
    let batch = batch_in.run().unwrap();
    let b_out = &batch.outcomes["y1"];
    assert!((b_out.contrast.point - paired.contrast.point).abs() < 1e-12);
    assert!(
        (b_out.contrast.standard_error.unwrap() - paired.contrast.standard_error.unwrap()).abs()
            < 1e-12
    );
    let summary =
        margot_engine::report_export::summary(&serde_json::to_vec(&batch).unwrap()).unwrap();
    let summary_json = serde_json::to_value(&summary).unwrap();
    assert_eq!(summary_json["waves"], 1);
}

#[test]
fn a_reached_policy_destination_needs_observed_terminal_support() {
    for observed_clusters in [0, 1] {
        let mut x = input(1, false, 8);
        x.config.fitting.trim = margot_core::Trim::UNTRIMMED;
        let c = &mut x.cohort;
        for i in 0..c.outcome.len() {
            let observed = c.exposure[0][i] == Some(0) || i / 4 < observed_clusters;
            c.observation_masks[1][i] = observed;
            c.observation_reason[0][i] = if observed {
                ObservationReason::Observed
            } else {
                ObservationReason::Lost
            };
            c.outcome[i] = observed.then_some((i % 2) as f64);
            c.original_missingness.get_mut("Y").unwrap()[i] = if observed {
                Missingness::Recorded
            } else {
                Missingness::AfterDropout
            };
        }
        let single = margot_engine::MultiWaveSingleArmRunInput {
            schema_version: 2,
            cohort: x.cohort.clone(),
            policy: x.shift.clone(),
            config: margot_engine::MultiWaveSingleArmRunConfig {
                retain_stage_predictions: false,
                base: x.config.clone(),
            },
        };
        let expected = "policy-demanded level unseen in outcome training fold";
        assert!(matches!(x.run(), Err(err) if err.to_string().contains(expected)));
        assert!(matches!(single.run(), Err(err) if err.to_string().contains(expected)));
    }
}

fn remove_endpoint(c: &mut MultiWaveCohortColumns, i: usize) {
    let waves = c.exposure.len();
    c.observation_masks[waves][i] = false;
    c.observation_reason[waves - 1][i] = ObservationReason::Lost;
    c.outcome[i] = None;
    c.original_missingness.get_mut("Y").unwrap()[i] = Missingness::AfterDropout;
}

#[test]
fn held_out_rows_already_at_the_destination_need_training_support() {
    let mut x = input(1, false, 8);
    x.config.fitting.trim = margot_core::Trim::UNTRIMMED;
    let membership = run(payload(&x)).outer_membership;
    let c = &mut x.cohort;
    for i in 0..c.outcome.len() {
        if membership[&c.participant_id[i]] == 0 {
            c.exposure[0][i] = Some(1);
        } else if c.exposure[0][i] == Some(1) && c.outcome[i].is_some() {
            remove_endpoint(c, i);
        }
    }
    // fold 0 needs predictions at 1. only level 0 has training outcomes.
    let unsupported: MultiWaveRunInput = serde_json::from_value(payload(&x)).unwrap();
    let expected = "policy-demanded level unseen in outcome training fold";
    assert!(matches!(unsupported.run(), Err(e) if e.to_string().contains(expected)));

    // changing only an unreached origin must leave the natural estimate intact.
    x.cohort.exposure_domain.push(2);
    x.natural = MultiWavePolicyImages::Shared(vec![0, 1, 2]);
    x.shift = MultiWavePolicyImages::Shared(vec![0, 1, 1]);
    close(x.run().unwrap().contrast.point, 0.0);
}

#[test]
fn terminal_levels_can_be_observed_without_any_complete_policy_path() {
    let mut x = input(2, false, 8);
    x.config.fitting.trim = margot_core::Trim::UNTRIMMED;
    let c = &mut x.cohort;
    for i in 0..c.outcome.len() {
        if c.outcome[i].is_some() && c.exposure[0][i] == Some(1) && c.exposure[1][i] == Some(1) {
            remove_endpoint(c, i);
        }
    }
    assert!(
        matches!(x.run(), Err(margot_engine::EngineError::Invalid(msg))
            if msg.contains("empty cumulative positive policy support through terminal observation"))
    );
}

#[test]
fn one_observed_destination_per_outer_fold_suffices() {
    let mut x = input(1, false, 8);
    x.config.fitting.trim = margot_core::Trim::UNTRIMMED;
    let membership = run(payload(&x)).outer_membership;
    let mut seen = std::collections::BTreeSet::new();
    let c = &mut x.cohort;
    for i in 0..c.outcome.len() {
        if c.exposure[0][i] == Some(1) && c.outcome[i].is_some() {
            if seen.insert(membership[&c.participant_id[i]]) {
                continue;
            }
            remove_endpoint(c, i);
        }
    }
    assert_eq!(seen.len(), 2);
    let supported = run(payload(&x));
    assert_eq!(supported.outer_membership, membership);
    assert_eq!(supported.shift_factors.support[0].positive, 2);
    x.shift = x.natural.clone();
    close(x.run().unwrap().contrast.point, 0.0);
}

#[test]
fn downstream_targets_require_support_within_their_own_split() {
    let mut x = input(2, false, 16);
    x.config.fitting.trim = margot_core::Trim::UNTRIMMED;
    x.config.nesting_depth_limit = Some(0);
    let membership = run(payload(&x)).outer_membership;
    let mut seen = std::collections::BTreeSet::new();
    let c = &mut x.cohort;
    for i in 0..c.outcome.len() {
        if c.exposure[1][i] == Some(1) && c.outcome[i].is_some() {
            if c.exposure[0][i] == Some(1) && seen.insert(membership[&c.participant_id[i]]) {
                continue;
            }
            remove_endpoint(c, i);
        }
    }
    assert_eq!(seen.len(), 2);
    // the two outer fits each have one responder at the destination.
    assert_eq!(run(payload(&x)).shift_factors.support[1].positive, 2);
    x.config.nesting_depth_limit = Some(1);
    assert!(
        matches!(x.run(), Err(margot_engine::EngineError::Invalid(msg))
        if msg.contains("/inner/") && msg.contains("policy-demanded level unseen"))
    );
}
