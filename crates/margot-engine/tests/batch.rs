#![forbid(unsafe_code)]
pub mod common;

use common::batch as fixture;
use margot_data::{Missingness, ObservationReason};
use margot_engine::{BatchRunInput, EngineError, PolicyImages, ReportDetail, Trim};
use serde_json::{json, to_vec};

#[test]
fn mixed_batch_reproduces_every_standalone_report_byte_for_byte() {
    let (mut batch, singles) = fixture::inputs();
    let names: Vec<_> = batch.outcomes.iter().map(|s| s.name.clone()).collect();
    batch.config.max_threads = 2;
    let result = batch.run().unwrap();
    assert!(result.batch_timings.is_none());
    assert_eq!(result.outcomes.len(), singles.len());
    for (name, single) in names.iter().zip(singles) {
        let report = &result.outcomes[name];
        let n = single.cohort.observation_masks[2]
            .iter()
            .filter(|&&r| r)
            .count();
        assert_eq!(report.shift_factors.support[1].observed, n);
        assert_eq!(report.natural_factors.support[1].observed, n);
        assert!(report.shift_factors.threshold.is_some());
        assert_eq!(
            to_vec(report).unwrap(),
            to_vec(&single.run().unwrap()).unwrap(),
            "{name}"
        );
    }
    assert!(result.outcomes["binary_rr"]
        .risk_ratio
        .as_ref()
        .unwrap()
        .ratio
        .is_some());
    assert!(result.outcomes["zscore_continuous"].risk_ratio.is_none());
}

#[test]
fn non_lexicographic_input_ids_match_in_single_and_batch_at_one_and_four_threads() {
    let run = |threads| {
        let (mut batch, singles) = fixture::inputs();
        let ids: Vec<_> = [10, 9, 2, 1]
            .into_iter()
            .chain(3..9)
            .chain(11..=batch.shared.participant_id.len())
            .map(|id| id.to_string())
            .collect();
        batch.shared.participant_id = ids.clone();
        batch.config.max_threads = threads;
        let names: Vec<_> = batch.outcomes.iter().map(|s| s.name.clone()).collect();
        let result = batch.run().unwrap();
        for (name, mut single) in names.iter().zip(singles) {
            single.cohort.participant_id = ids.clone();
            single.config.max_threads = threads;
            assert!(
                to_vec(&result.outcomes[name]).unwrap() == to_vec(&single.run().unwrap()).unwrap(),
                "{name} differs at {threads} threads"
            );
        }
        to_vec(&result).unwrap()
    };
    assert!(run(1) == run(4), "batch differs between thread counts");
}

#[test]
fn compact_batch_with_two_folds_and_five_threads_matches_serial_and_full_digest() {
    let (mut batch, singles) = fixture::inputs();
    batch.config.outer_folds = 2;
    batch.config.report_detail = ReportDetail::Compact;
    batch.config.max_threads = 1;
    let serial = batch.clone().run().unwrap();
    assert!(serial.batch_timings.is_none());
    batch.config.max_threads = 5;
    let parallel = batch.clone().run().unwrap();
    assert!(to_vec(&serial).unwrap() == to_vec(&parallel).unwrap());
    for (spec, mut single) in batch.outcomes.iter().zip(singles) {
        single.config.outer_folds = 2;
        single.config.max_threads = 5;
        single.config.report_detail = ReportDetail::Compact;
        assert!(
            to_vec(&parallel.outcomes[&spec.name]).unwrap()
                == to_vec(&single.run().unwrap()).unwrap(),
            "{}",
            spec.name
        );
    }
    batch.config.report_detail = ReportDetail::Full;
    assert_eq!(
        parallel.shared_laws_digest,
        batch.run().unwrap().shared_laws_digest
    );
}

#[test]
fn continuous_and_binary_outcomes_inherit_the_batch_ratio_request() {
    let (mut batch, _) = fixture::inputs();
    batch.config.request_risk_ratio = true;
    batch.outcomes[0].request_risk_ratio = None;
    batch.outcomes[1].request_risk_ratio = None;
    let result = batch.run().unwrap();
    for name in ["zscore_continuous", "binary_rr"] {
        let report = &result.outcomes[name];
        assert!(report.config.request_risk_ratio, "{name}");
        assert!(report.risk_ratio.is_some(), "{name}");
    }
    // The third outcome explicitly requests no ratio of means.
    let opted_out = &result.outcomes["zscore_extra_dropout"];
    assert!(!opted_out.config.request_risk_ratio);
    assert!(opted_out.risk_ratio.is_none());
}

#[test]
fn compact_multiclass_tree_batch_matches_both_standalone_reports() {
    let (mut batch, singles) = fixture::inputs();
    batch.outcomes.truncate(2);
    batch.shared.exposure_domain = vec![0, 1, 2];
    batch.natural = PolicyImages::Shared(vec![0, 1, 2]);
    batch.shift = PolicyImages::Shared(vec![1, 2, 2]);
    for occasion in &mut batch.shared.exposure {
        // Each four-person cluster has at least three observed exposures at each occasion.
        for cluster in occasion.chunks_mut(4) {
            for (level, observed) in cluster.iter_mut().flatten().enumerate() {
                *observed = (level % 3) as i32;
            }
        }
    }
    let boost = serde_json::from_value(json!({
        "algorithm": {"hist_gbm": {"n_rounds": 2, "max_depth": 1}}
    }))
    .unwrap();
    let forest = serde_json::from_value(json!({
        "algorithm": {"forest": {"n_trees": 8, "min_node_size": 8, "max_depth": 1}}
    }))
    .unwrap();
    batch.config.exposure = vec![boost, forest];
    batch.config.observation = batch.config.exposure.iter().rev().cloned().collect();
    batch.config.report_detail = ReportDetail::Compact;
    for spec in &mut batch.outcomes {
        spec.observation_r3 = None;
    }
    let result = batch.clone().run().unwrap();
    assert_eq!(result.outcomes.len(), 2);
    for (spec, mut single) in batch.outcomes.iter().zip(singles) {
        single.cohort.exposure_domain = batch.shared.exposure_domain.clone();
        single.cohort.exposure = batch.shared.exposure.clone();
        single.natural = batch.natural.clone();
        single.shift = batch.shift.clone();
        single.config.exposure = batch.config.exposure.clone();
        single.config.observation = batch.config.observation.clone();
        single.config.observation_r3 = None;
        single.config.report_detail = ReportDetail::Compact;

        let report = &result.outcomes[&spec.name];
        assert!(report.cross_fitted_laws.is_empty());
        for role in ["/g1", "/g2", "/q1", "/q2"] {
            let mut records = report
                .learning
                .iter()
                .filter(|r| r.task.ends_with(role))
                .peekable();
            assert!(records.peek().is_some(), "{} {role}", spec.name);
            for record in records {
                assert_eq!(record.candidates.len(), 2);
                for candidate in &record.candidates {
                    assert!(
                        candidate.failure.is_none(),
                        "{}: {:?}",
                        record.task,
                        candidate.failure
                    );
                }
            }
        }
        assert!(
            to_vec(report).unwrap() == to_vec(&single.run().unwrap()).unwrap(),
            "{}",
            spec.name
        );
    }
}

#[test]
fn compact_mixed_batch_matches_standalone_and_replays_at_eight_threads() {
    let (mut batch, singles) = fixture::inputs();
    batch.outcomes.truncate(2);
    batch.config.report_detail = ReportDetail::Compact;
    batch.config.max_threads = 1;
    batch.config.trim = Trim::UNTRIMMED;
    // Fit a boosted tree alongside the forest on the shared observation rows.
    batch.config.observation.push(
        serde_json::from_value(json!({
            "algorithm": {"hist_gbm": {"n_rounds": 3, "max_depth": 2}}
        }))
        .unwrap(),
    );
    let serial = batch.clone().run().unwrap();
    batch.config.max_threads = 8;
    let parallel = batch.clone().run().unwrap();
    assert!(to_vec(&serial).unwrap() == to_vec(&parallel).unwrap());
    for (spec, mut single) in batch.outcomes.iter().zip(singles) {
        single.config.report_detail = ReportDetail::Compact;
        single.config.max_threads = 1;
        single.config.trim = batch.config.trim;
        single.config.observation = batch.config.observation.clone();
        let report = &serial.outcomes[&spec.name];
        assert!(report.cross_fitted_laws.is_empty());
        assert!(
            report.contrast.standard_error.is_some()
                && report.contrast.confidence_interval.is_some()
        );
        assert!(report
            .learning
            .iter()
            .flat_map(|r| &r.candidates)
            .all(|c| c.validation_predictions.is_empty()));
        assert!(
            to_vec(report).unwrap() == to_vec(&single.run().unwrap()).unwrap(),
            "{}",
            spec.name
        );
    }
    batch.config.report_detail = ReportDetail::Full;
    let full = batch.run().unwrap();
    let rows = &full.outcomes["binary_rr"].cross_fitted_laws;
    let expected = margot_core::encoding::ordered_digest(
        &rows
            .iter()
            .map(|(id, steps)| (id, &steps[0], steps[1].as_ref().map(|law| &law.g)))
            .collect::<Vec<_>>(),
    );
    assert_eq!(serial.shared_laws_digest, expected);
}

#[test]
fn changing_a_terminal_mask_and_reordering_endpoints_preserve_other_reports() {
    let (batch, _) = fixture::inputs();
    let mut changed = batch.clone();
    let report = batch.run().unwrap();
    let full = changed.outcomes[0].clone();
    let extra = &mut changed.outcomes[2];
    extra.r3_mask = full.r3_mask;
    extra.r3_observation_reason = full.r3_observation_reason;
    extra.outcome_original_missingness = full.outcome_original_missingness;
    extra.outcome = full.outcome;
    changed.outcomes.reverse();
    let other = changed.run().unwrap();
    assert_eq!(report.shared_laws_digest, other.shared_laws_digest);
    for name in ["zscore_continuous", "binary_rr"] {
        assert_eq!(
            to_vec(&report.outcomes[name]).unwrap(),
            to_vec(&other.outcomes[name]).unwrap()
        );
    }
    let before = &report.outcomes["zscore_extra_dropout"];
    let after = &other.outcomes["zscore_extra_dropout"];
    assert_ne!(
        before.shift_factors.observation_digest,
        after.shift_factors.observation_digest
    );
    assert_eq!(
        before.shift_factors.exposure_digest,
        after.shift_factors.exposure_digest
    );
    assert!(before.shift_factors.support[1].observed < after.shift_factors.support[1].observed);
}

#[test]
fn a_new_stage_one_penalty_grid_adds_only_its_nested_shared_fits() {
    use margot_engine::ensemble::Candidate;
    // the extra binary dropout leaves a penalty split without any
    // outcomes at the assigned level. check that case separately.
    let (mut batch, mut singles) = fixture::inputs_with_binary_dropout(false);
    let tuned: Vec<Candidate> = serde_json::from_value(json!([
        {"algorithm":"ridge", "penalty_grid":{"folds":2, "penalties":[1.0, 0.1]}}
    ]))
    .unwrap();
    let mut unsupported = fixture::inputs().1.remove(1);
    unsupported.config.trim = Trim::UNTRIMMED;
    unsupported.config.stage_one = tuned.clone();
    let err = format!("{:?}", unsupported.run().unwrap_err());
    assert!(err.contains("policy-demanded level unseen in outcome training fold"));

    batch.config.trim = Trim::UNTRIMMED;
    batch.config.record_timings = true;
    for spec in &mut batch.outcomes[1..] {
        spec.stage_one = Some(tuned.clone());
    }
    let result = batch.run().unwrap();
    // Each outer fold has a root, two inner splits, and two penalty splits
    // within each of those three contexts. They are common even across the two tuned endpoints.
    assert_eq!(
        result.batch_timings.unwrap().shared_fit_count,
        2 * (3 + 3 * 2) * 3
    );
    let mut reference = singles.remove(1);
    reference.config.trim = Trim::UNTRIMMED;
    reference.config.stage_one = tuned;
    let single = reference.run().unwrap();
    let paired = &result.outcomes["binary_rr"];
    assert_eq!(
        to_vec(&paired.learning).unwrap(),
        to_vec(&single.learning).unwrap()
    );
    assert_eq!(
        to_vec(&paired.risk_ratio).unwrap(),
        to_vec(&single.risk_ratio).unwrap()
    );
    assert_eq!(
        to_vec(&paired.contrast).unwrap(),
        to_vec(&single.contrast).unwrap()
    );
    assert!(paired.contrast.standard_error.is_some());
}

#[test]
fn different_penalty_fold_counts_match_each_standalone_report() {
    let (mut batch, singles) = fixture::inputs();
    batch.outcomes.truncate(2);
    let mut expected = Vec::new();
    for ((spec, mut single), folds) in batch.outcomes.iter_mut().zip(singles).zip([2, 3]) {
        let library = serde_json::from_value(json!([
            {"algorithm": "ridge", "penalty_grid": {"folds": folds, "penalties": [1.0, 0.1]}}
        ]))
        .unwrap();
        single.config.stage_one = library;
        spec.stage_one = Some(single.config.stage_one.clone());
        expected.push((spec.name.clone(), to_vec(&single.run().unwrap()).unwrap()));
    }
    let report = batch.run().unwrap();
    for (name, bytes) in expected {
        assert_eq!(to_vec(&report.outcomes[&name]).unwrap(), bytes, "{name}");
    }
}

#[test]
fn serial_batch_matches_threaded_runs_with_identity_skip_and_r3_overrides() {
    let (mut batch, singles) = fixture::inputs();
    batch.config.skip_identity_exposure_laws = true;
    batch.config.max_threads = 1;
    batch.shift = PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]]);
    batch.config.observation_r3 = Some(
        serde_json::from_value(json!([
            {"algorithm": {"forest": {"n_trees": 8, "min_node_size": 64}}}
        ]))
        .unwrap(),
    );
    // Continuous endpoints can explicitly request a ratio of means.
    batch.outcomes[0].request_risk_ratio = Some(true);
    let result = batch.clone().run().unwrap();
    for (spec, mut single) in batch.outcomes.iter().zip(singles) {
        single.shift = batch.shift.clone();
        single.config.skip_identity_exposure_laws = true;
        single.config.max_threads = 2;
        single.config.request_risk_ratio = spec
            .request_risk_ratio
            .unwrap_or(batch.config.request_risk_ratio);
        if single.config.observation_r3.is_none() {
            single.config.observation_r3 = batch.config.observation_r3.clone();
        }
        let report = &result.outcomes[&spec.name];
        assert!(report.shift_factors.support[0].skipped_identity_exposure_law);
        assert!(!report.shift_factors.support[1].skipped_identity_exposure_law);
        assert_eq!(
            to_vec(report).unwrap(),
            to_vec(&single.run().unwrap()).unwrap(),
            "{}",
            spec.name
        );
    }
    assert!(result.outcomes["zscore_continuous"].risk_ratio.is_some());
}

#[test]
fn standalone_input_errors_in_later_outcomes_precede_any_batch_fit() {
    for case in [
        "masked Y",
        "binary value",
        "empty stage one",
        "no observed outcomes",
        "missingness length",
    ] {
        let (mut batch, mut singles) = fixture::inputs();
        let spec = &mut batch.outcomes[1];
        let mut single = singles.remove(1);
        match case {
            "masked Y" => {
                let i = spec.r3_mask.iter().position(|&r| !r).unwrap();
                spec.outcome[i] = Some(0.0);
                single.cohort.outcome[i] = Some(0.0);
            }
            "binary value" => {
                let i = spec.r3_mask.iter().position(|&r| r).unwrap();
                spec.outcome[i] = Some(2.0);
                single.cohort.outcome[i] = Some(2.0);
            }
            "empty stage one" => {
                spec.stage_one = Some(Vec::new());
                single.config.stage_one.clear();
            }
            "no observed outcomes" => {
                for (i, observed) in spec.r3_mask.iter_mut().enumerate().filter(|(_, r)| **r) {
                    *observed = false;
                    spec.r3_observation_reason[i] = ObservationReason::ItemMissing;
                    spec.outcome_original_missingness[i] = Missingness::ItemMissing;
                    spec.outcome[i] = None;
                }
                single.cohort.observation_masks[2] = spec.r3_mask.clone();
                single.cohort.observation_reason[1] = spec.r3_observation_reason.clone();
                single
                    .cohort
                    .original_missingness
                    .insert("Y".into(), spec.outcome_original_missingness.clone());
                single.cohort.outcome = spec.outcome.clone();
            }
            "missingness length" => {
                spec.outcome_original_missingness.pop();
                single
                    .cohort
                    .original_missingness
                    .get_mut("Y")
                    .unwrap()
                    .pop();
            }
            _ => panic!("unknown invalid-input case {case}"),
        }
        let expected = single.run().unwrap_err().to_string();
        // A ridge learner cannot fit the categorical exposure. Reaching the first fit would fail there.
        batch.config.exposure = serde_json::from_value(json!([{"algorithm":"ridge"}])).unwrap();
        let Err(EngineError::BatchOutcome { name, cause }) = batch.run() else {
            panic!("expected an outcome error for {case}");
        };
        assert_eq!(name, "binary_rr", "{case}");
        assert_eq!(cause.to_string(), expected, "{case}");
    }
}

#[test]
fn invalid_batches_fail_before_fitting() {
    let (batch, _) = fixture::inputs();
    let reject = |input: BatchRunInput, expected: &str| {
        let error = input.run().unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    };
    let mut bad = batch.clone();
    bad.outcomes.clear();
    reject(bad, "at least one outcome");
    let mut bad = batch.clone();
    bad.outcomes[1].name = bad.outcomes[0].name.clone();
    reject(bad, "unique");
    let mut bad = batch.clone();
    bad.outcomes[1].name = " ".into();
    reject(bad, "nonempty");
    for name in [" x", "x ", "a\nb", "a\u{0085}b"] {
        let mut bad = batch.clone();
        bad.outcomes[1].name = name.into();
        reject(bad, "trimmed");
    }
    let mut bad = batch.clone();
    bad.outcomes[1].name = "__batch__".into();
    reject(bad, "reserved");
    for (name, message) in [
        ("__batch__", "reserved"),
        ("a\nb", "control"),
        ("a\u{0085}b", "control"),
    ] {
        let (mut bad, _) = fixture::three_wave();
        bad.outcomes[1].name = name.into();
        assert!(bad.run().unwrap_err().to_string().contains(message));
    }
    let mut bad = batch.clone();
    let i = bad.shared.r2_mask.iter().position(|&r| !r).unwrap();
    bad.outcomes[2].r3_mask[i] = true;
    reject(bad, "non-monotone");
    let mut bad = batch.clone();
    let i = bad.outcomes[1].r3_mask.iter().position(|&r| r).unwrap();
    bad.outcomes[1].outcome[i] = Some(2.0);
    reject(bad, "zero or one");
    let mut bad = batch.clone();
    bad.outcomes[0].r3_mask.pop();
    reject(bad, "incomplete");
    let mut bad = batch.clone();
    bad.outcomes[2].observation_r3 = Some(vec![]);
    reject(bad, "empty");
    let mut bad = batch.clone();
    bad.config.observation_r3 = Some(vec![]);
    for spec in &mut bad.outcomes {
        spec.observation_r3 = Some(bad.config.observation.clone());
    }
    reject(bad, "empty batch observation_r3");
    let mut bad = batch.clone();
    bad.schema_version = 2;
    reject(bad, "schema");
    let mut wire = serde_json::to_value(batch).unwrap();
    wire["outcomes"][0]["obsevation_r3"] = json!([]);
    assert!(serde_json::from_value::<BatchRunInput>(wire).is_err());
}

#[test]
fn three_wave_batch_matches_each_standalone_at_both_details_and_thread_budgets() {
    for trim in [Trim::UNTRIMMED, Trim::try_from(0.99).unwrap()] {
        for detail in [ReportDetail::Full, ReportDetail::Compact] {
            let (mut batch, singles) = fixture::three_wave();
            batch.config.fitting.report_detail = detail;
            batch.config.fitting.trim = trim;
            batch.config.fitting.inference = margot_engine::InferenceRequest::PointAllowed;
            let mut expected = Vec::new();
            for (spec, mut single) in batch.outcomes.iter().zip(singles) {
                single.config.fitting.report_detail = detail;
                single.config.fitting.trim = trim;
                single.config.fitting.inference = batch.config.fitting.inference;
                expected.push((spec.name.clone(), to_vec(&single.run().unwrap()).unwrap()));
            }
            let serial = batch.clone().run().unwrap();
            batch.config.fitting.max_threads = 8;
            let threaded = batch.clone().run().unwrap();
            assert!(to_vec(&serial).unwrap() == to_vec(&threaded).unwrap());
            for (name, bytes) in expected {
                assert!(
                    bytes == to_vec(&threaded.outcomes[&name]).unwrap(),
                    "{name}"
                );
            }
            // Restore the third outcome's missing terminal rows, then fit it first.
            let original = batch.outcomes[0].clone();
            let third = &mut batch.outcomes[2];
            third.final_mask = original.final_mask;
            third.final_observation_reason = original.final_observation_reason;
            third.outcome = original.outcome;
            third.outcome_original_missingness = original.outcome_original_missingness;
            batch.outcomes.reverse();
            let changed = batch.run().unwrap();
            assert_eq!(changed.shared_laws_digest, threaded.shared_laws_digest);
            for name in ["binary_rr", "zscore_continuous"] {
                assert!(
                    to_vec(&changed.outcomes[name]).unwrap()
                        == to_vec(&threaded.outcomes[name]).unwrap()
                );
            }
            assert!(threaded.outcomes["binary_rr"]
                .risk_ratio
                .as_ref()
                .unwrap()
                .ratio
                .is_some());
            assert!(
                threaded.outcomes["zscore_extra_dropout"]
                    .natural_factors
                    .support[2]
                    .observed
                    < threaded.outcomes["zscore_continuous"]
                        .natural_factors
                        .support[2]
                        .observed
            );
        }
    }
}

#[test]
fn three_wave_batch_counts_only_shared_exposure_and_early_observation_fits() {
    let (mut input, _) = fixture::three_wave();
    input.config.fitting.record_timings = true;
    let mut individual_fits = Vec::new();
    for spec in &input.outcomes {
        let mut single = input.clone();
        single.outcomes = vec![spec.clone()];
        individual_fits.push(
            single
                .run()
                .unwrap()
                .batch_timings
                .unwrap()
                .shared_fit_count,
        );
    }
    let report = input.run().unwrap();
    let count = report.batch_timings.unwrap().shared_fit_count;
    assert!(count > 0 && count < individual_fits.iter().sum::<usize>());
    // All endpoints use identical inner fold counts. Each needed partition fits once.
    assert_eq!(count, *individual_fits.iter().max().unwrap());
    let r = &report.outcomes["zscore_continuous"];
    let expected = margot_core::encoding::ordered_digest(
        &r.cross_fitted_laws
            .iter()
            .map(|(id, row)| (id, &row[..2], row[2].as_ref().map(|law| &law.g)))
            .collect::<Vec<_>>(),
    );
    assert_eq!(expected, report.shared_laws_digest);
    let unique_tasks: std::collections::BTreeSet<_> = report
        .outcomes
        .values()
        .flat_map(|r| &r.learning)
        .map(|r| r.task.as_str())
        .filter(|p| {
            ["/g/1", "/g/2", "/g/3", "/q/1", "/q/2"]
                .iter()
                .any(|end| p.ends_with(end))
        })
        .collect();
    assert_eq!(count, unique_tasks.len());
}

#[test]
fn multi_wave_batch_validates_each_terminal_transition_before_fitting() {
    for case in [
        "mask length",
        "return",
        "reason",
        "masked value",
        "missing value",
        "source status",
        "binary",
    ] {
        let (mut batch, _) = fixture::three_wave();
        let spec = &mut batch.outcomes[1];
        let observed = spec.final_mask.iter().position(|&r| r).unwrap();
        let unreached = batch.shared.observation_masks[2]
            .iter()
            .position(|&r| !r)
            .unwrap();
        match case {
            "mask length" => {
                spec.final_mask.pop();
            }
            "return" => {
                spec.final_mask[unreached] = true;
            }
            "reason" => {
                spec.final_observation_reason[unreached] = ObservationReason::ItemMissing;
            }
            "masked value" => {
                spec.outcome[unreached] = Some(0.0);
            }
            "missing value" => {
                spec.outcome[observed] = None;
            }
            "source status" => {
                spec.outcome_original_missingness[observed] = Missingness::Unknown;
            }
            _ => {
                spec.outcome[observed] = Some(0.5);
            }
        }
        let directory = common::Directory::create();
        let err = batch.run_with_options(&directory.options()).unwrap_err();
        assert!(
            matches!(err, EngineError::BatchOutcome { ref name, .. } if name == "binary_rr"),
            "{case}: {err}"
        );
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 0);
    }
}

#[test]
fn changed_and_added_outcomes_resume_only_the_matching_report() {
    for timed in [false, true] {
        let dir = common::Directory::create();
        let (mut batch, mut singles) = fixture::three_wave();
        batch.config.fitting.record_timings = timed;
        batch.config.fitting.max_threads = 1;
        for (spec, name) in batch.outcomes.iter_mut().zip(["A", "B", "C"]) {
            spec.name = name.into();
        }
        let mut first = batch.clone();
        first.outcomes.truncate(2);
        let first = first.run_with_options(&dir.options()).unwrap();
        let a_path = dir.0.join("outcome_559aead08264d579.json");
        let b_path = dir.0.join("outcome_df7e70e5021544f4.json");
        let a_bytes = std::fs::read(&a_path).unwrap();
        let b_bytes = std::fs::read(&b_path).unwrap();
        let manifest = std::fs::read(dir.0.join("batch_manifest.json")).unwrap();

        let terminal =
            serde_json::from_value(json!([{"algorithm":"logistic"}, {"algorithm":"mean"}]))
                .unwrap();
        singles[1].config.fitting.terminal = terminal;
        batch.outcomes[1].terminal = Some(singles[1].config.fitting.terminal.clone());
        batch.config.fitting.max_threads = 4;
        batch.outcomes.reverse();
        let resumed = batch.clone().run_with_options(&dir.options()).unwrap();
        assert!(std::fs::read(a_path).unwrap() == a_bytes);
        assert!(std::fs::read(b_path).unwrap() != b_bytes);
        assert!(std::fs::read(dir.0.join("batch_manifest.json")).unwrap() == manifest);
        assert!(to_vec(&first.outcomes["A"]).unwrap() == to_vec(&resumed.outcomes["A"]).unwrap());
        if timed {
            assert_eq!(resumed.batch_timings.unwrap().resumed_outcomes, ["A"]);
            assert_eq!(resumed.outcomes["A"].config.fitting.max_threads, 1);
            assert_eq!(resumed.outcomes["B"].config.fitting.max_threads, 4);
            let replay = batch.run_with_options(&dir.options()).unwrap();
            assert_eq!(
                replay.batch_timings.unwrap().resumed_outcomes,
                ["A", "B", "C"]
            );
        } else {
            for (single, name) in singles.into_iter().zip(["A", "B", "C"]) {
                let expected = to_vec(&single.run().unwrap()).unwrap();
                assert!(
                    to_vec(&resumed.outcomes[name]).unwrap() == expected,
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn inherited_outcome_library_changes_refit_only_outcomes_using_the_default() {
    let dir = common::Directory::create();
    let (mut batch, _) = fixture::inputs();
    batch.config.record_timings = true;
    batch.outcomes.truncate(2);
    batch.clone().run_with_options(&dir.options()).unwrap();
    batch.config.terminal = serde_json::from_value(json!([{"algorithm":"mean"}])).unwrap();
    let resumed = batch.run_with_options(&dir.options()).unwrap();
    assert_eq!(
        resumed.batch_timings.unwrap().resumed_outcomes,
        ["binary_rr"]
    );
}

#[test]
fn malformed_shared_masks_are_reported_before_outcome_validation() {
    for case in ["count", "early length", "last length"] {
        let (mut batch, _) = fixture::three_wave();
        let masks = &mut batch.shared.observation_masks;
        match case {
            "count" => {
                masks.pop();
            }
            "early length" => {
                masks[0].pop();
            }
            _ => {
                masks.last_mut().unwrap().pop();
            }
        }
        let err = batch.run().unwrap_err();
        assert!(
            matches!(err, EngineError::Invalid(ref message) if message.contains("shared observation_masks")),
            "{err}"
        );
    }
}

#[test]
fn batch_text_inspection_surfaces_degraded_exposure_laws_per_outcome() {
    let (mut batch, _) = fixture::three_wave();
    batch.outcomes.truncate(1);
    batch.config.fitting.skip_identity_exposure_laws = true;
    batch.config.fitting.report_detail = margot_engine::ReportDetail::Compact;
    batch.config.fitting.exposure = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": "proportional_odds", "controls": {"penalty": 1e-4, "tolerance": 1e-15, "max_iterations": 1}}
    ]))
    .unwrap();
    let report = batch.run().unwrap();
    let name = report.outcomes.keys().next().unwrap();
    assert!(!report.outcomes[name].degraded_exposure_laws.is_empty());
    let bytes = serde_json::to_vec(&report).unwrap();
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    let rendered = String::from_utf8(text).unwrap();
    assert!(
        rendered.contains(&format!(
            "Warning ({name}): {} exposure law(s) degraded to mean-only after candidate failure:",
            report.outcomes[name].degraded_exposure_laws.len()
        )),
        "{rendered}"
    );
}

#[test]
fn law_store_dir_reuses_laws_across_distinct_shifts_and_guards_lock_paths() {
    let law_dir = common::Directory::create();
    let cp_a = common::Directory::create();
    let cp_b = common::Directory::create();

    let (mut batch_a, _) = fixture::three_wave();
    batch_a.config.fitting.record_timings = true;
    batch_a.config.fitting.report_detail = margot_engine::ReportDetail::Compact;
    // Shift every occasion so all exposure laws are fitted and stored.
    batch_a.shift = margot_engine::MultiWavePolicyImages::Shared(vec![1, 1]);
    let opts_a = margot_engine::PipelineOptions {
        checkpoint_dir: Some(cp_a.0.clone()),
        law_store_dir: Some(law_dir.0.clone()),
        continue_on_outcome_error: false,
        ..Default::default()
    };
    let report_a = batch_a.clone().run_with_options(&opts_a).unwrap();
    assert_eq!(report_a.status, "completed");
    // Empty law store on cold start must record zero disk recoveries (memory cache hits are not disk reads).
    let cold_recovery = report_a
        .batch_timings
        .as_ref()
        .unwrap()
        .law_recovery
        .as_ref()
        .unwrap();
    assert_eq!(cold_recovery.recovered_shared_laws, 0);
    assert_eq!(cold_recovery.recovered_terminal_observation_laws, 0);
    assert_eq!(cold_recovery.recovered_terminal_outcome_laws, 0);

    // the binary endpoint is missing on every all-zero path, even with cached laws.
    let mut unsupported = batch_a.clone();
    unsupported.shift = margot_engine::MultiWavePolicyImages::Shared(vec![0, 0]);
    let cached = margot_engine::PipelineOptions {
        law_store_dir: Some(law_dir.0.clone()),
        ..Default::default()
    };
    assert!(matches!(
        unsupported.run_with_options(&cached),
        Err(EngineError::BatchOutcome { name, cause }) if name == "binary_rr"
            && cause.to_string().contains("empty cumulative positive policy support")
    ));

    // use a supported second policy to verify reuse across report details.
    let mut batch_b = batch_a.clone();
    batch_b.shift =
        margot_engine::MultiWavePolicyImages::ByOccasion(vec![vec![0, 0], vec![1, 1], vec![1, 1]]);
    batch_b.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    let opts_b = margot_engine::PipelineOptions {
        checkpoint_dir: Some(cp_b.0.clone()),
        law_store_dir: Some(law_dir.0.clone()),
        continue_on_outcome_error: false,
        ..Default::default()
    };
    let report_b = batch_b.clone().run_with_options(&opts_b).unwrap();
    let recovery = report_b
        .batch_timings
        .as_ref()
        .unwrap()
        .law_recovery
        .as_ref()
        .unwrap();
    assert!(recovery.recovered_shared_laws > 0);
    assert!(recovery.recovered_terminal_observation_laws > 0);
    assert!(recovery.recovered_terminal_outcome_laws > 0);
    assert!(recovery.recovered_natural_stage_one_laws > 0);
    assert_eq!(report_b.batch_timings.as_ref().unwrap().shared_fit_count, 0);

    // Cold run of shift B without law store must match point estimates and unit_d identically.
    let mut cold_b = batch_b.clone();
    cold_b.config.fitting.record_timings = false;
    let cold_report = cold_b.run().unwrap();
    for (name, est) in &report_b.outcomes {
        assert_eq!(est.natural.point, cold_report.outcomes[name].natural.point);
        assert_eq!(est.shift.point, cold_report.outcomes[name].shift.point);
        assert_eq!(
            est.natural.unit_d,
            cold_report.outcomes[name].natural.unit_d
        );
        assert_eq!(est.shift.unit_d, cold_report.outcomes[name].shift.unit_d);
    }

    // Same directory for checkpoint_dir and law_store_dir shares one lock without deadlocking.
    let same_dir = common::Directory::create();
    let opts_same = margot_engine::PipelineOptions {
        checkpoint_dir: Some(same_dir.0.clone()),
        law_store_dir: Some(same_dir.0.clone()),
        continue_on_outcome_error: false,
        ..Default::default()
    };
    assert_eq!(
        batch_a.clone().run_with_options(&opts_same).unwrap().status,
        "completed"
    );

    // Nested law_store_dir inside checkpoint_dir is rejected fail-closed (including via `..` traversal).
    let nested = margot_engine::PipelineOptions {
        checkpoint_dir: Some(same_dir.0.clone()),
        law_store_dir: Some(same_dir.0.join("nested")),
        continue_on_outcome_error: false,
        ..Default::default()
    };
    assert!(matches!(
        batch_a.clone().run_with_options(&nested),
        Err(EngineError::Invalid(msg)) if msg.contains("must not nest")
    ));
    let nested_dotdot = margot_engine::PipelineOptions {
        checkpoint_dir: Some(same_dir.0.join("nonexistent/../cp_sub")),
        law_store_dir: Some(same_dir.0.join("cp_sub/child")),
        continue_on_outcome_error: false,
        ..Default::default()
    };
    assert!(matches!(
        batch_a.run_with_options(&nested_dotdot),
        Err(EngineError::Invalid(msg)) if msg.contains("must not nest")
    ));
}

#[test]
fn batch_isolation_recovers_partial_outcomes_and_keeps_shared_errors_fatal() {
    let cp = common::Directory::create();
    let (mut batch, _) = fixture::three_wave();
    batch.config.fitting.record_timings = true;
    // Outcome 0 fails validation (outcome present where final_mask is false), testing first-valid anchor.
    let bad_zero = batch.outcomes[0].name.clone();
    let good_one = batch.outcomes[1].name.clone();
    let mut bad_first = batch.outcomes[0].clone();
    let hidden = bad_first
        .final_mask
        .iter()
        .position(|&obs| !obs)
        .expect("at least one censored row");
    bad_first.outcome[hidden] = Some(999.0);
    batch.outcomes[0] = bad_first;

    // Strict mode (default) fails fast on outcome 0.
    assert!(batch.clone().run().is_err());

    // Isolated mode skips bad outcome 0, completes good outcome 1, and records status = "partial".
    let opts = margot_engine::PipelineOptions {
        checkpoint_dir: Some(cp.0.clone()),
        law_store_dir: None,
        continue_on_outcome_error: true,
        ..Default::default()
    };
    let partial = batch.run_with_options(&opts).unwrap();
    assert_eq!(partial.status, "partial");
    assert!(partial.outcomes.contains_key(&good_one));
    assert!(!partial.outcomes.contains_key(&bad_zero));
    assert_eq!(partial.failed_outcomes[&bad_zero].stage, "validation");

    // Inspect summary reflects status = "partial" and failed_outcomes.
    let bytes = serde_json::to_vec(&partial).unwrap();
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let summary_json = serde_json::to_value(&summary).unwrap();
    assert_eq!(summary_json["status"], json!("partial"));
    assert!(summary_json["failed_outcomes"][&bad_zero].is_object());
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    assert!(String::from_utf8(text)
        .unwrap()
        .contains("Failed outcomes (1):"));

    // Fixing outcome 0 and resuming recovers good_one from checkpoint and completes with status = "completed".
    let (mut fixed, _) = fixture::three_wave();
    fixed.config.fitting.record_timings = true;
    let completed = fixed.run_with_options(&opts).unwrap();
    assert_eq!(completed.status, "completed");
    assert!(completed.failed_outcomes.is_empty());
    assert!(completed
        .batch_timings
        .as_ref()
        .unwrap()
        .resumed_outcomes
        .contains(&good_one));

    // Shared exposure-law degradation stays fatal even with continue_on_outcome_error = true.
    let (mut degraded, _) = fixture::three_wave();
    degraded.config.fitting.skip_identity_exposure_laws = true;
    degraded.config.fitting.fail_on_degraded_exposure_law = true;
    degraded.config.fitting.exposure = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": "proportional_odds", "controls": {"penalty": 1e-4, "tolerance": 1e-15, "max_iterations": 1}}
    ]))
    .unwrap();
    assert!(matches!(
        degraded.run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: None,
            law_store_dir: None,
            continue_on_outcome_error: true,
            ..Default::default()
        }),
        Err(EngineError::SharedLaw(_))
    ));
}

#[test]
fn concurrent_fold_batch_scheduler_is_bit_exact_across_thread_counts() {
    let (mut base, _) = fixture::three_wave();
    base.config.fitting.record_timings = false;
    base.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    base.config.fitting.outer_folds = 3;
    base.config.fitting.inner_folds = 2;
    base.config.fitting.terminal = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": {"forest": {"n_trees": 6, "max_depth": 4, "min_node_size": 2, "max_bins": 16}}},
        {"algorithm": {"hist_gbm": {"n_rounds": 6, "max_depth": 3, "max_bins": 16}}},
        {"algorithm": {"xbart": {"n_trees": 4, "burn_in": 2, "n_sweeps": 3, "max_depth": 3, "max_bins": 16, "min_node_size": 2}}}
    ]))
    .unwrap();
    base.config.fitting.stage_one = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": {"hist_gbm": {"n_rounds": 5, "max_depth": 3, "max_bins": 16}}}
    ]))
    .unwrap();
    // Expand to 5 outcomes sharing and varying final observation masks.
    let y0 = base.outcomes[0].clone();
    let y1 = base.outcomes[1].clone();
    for k in 0..3 {
        let mut extra = if k % 2 == 0 { y0.clone() } else { y1.clone() };
        extra.name = format!("extra_{k}");
        if k == 0 {
            for val in extra.outcome.iter_mut().flatten() {
                *val += 0.25;
            }
        }
        base.outcomes.push(extra);
    }

    let run_threads = |threads: usize| {
        let mut input = base.clone();
        input.config.fitting.max_threads = threads;
        let report = input.run().unwrap();
        serde_json::to_vec(&report).unwrap()
    };
    let reference = run_threads(1);
    let ref_text = std::str::from_utf8(&reference).unwrap();
    assert!(
        !ref_text.contains("\"fits\""),
        "eif batch report must omit bulky learning fits"
    );
    for threads in [2, 4, 8] {
        assert_eq!(
            run_threads(threads),
            reference,
            "multi-outcome batch report differed at max_threads = {threads}"
        );
    }

    // Verify full detail still retains FitRecord entries and matches across thread counts.
    let mut full_in = base.clone();
    full_in.config.fitting.report_detail = margot_engine::ReportDetail::Full;
    full_in.config.fitting.max_threads = 1;
    let full_1 = serde_json::to_vec(&full_in.clone().run().unwrap()).unwrap();
    assert!(std::str::from_utf8(&full_1).unwrap().contains("\"fits\""));
    full_in.config.fitting.max_threads = 4;
    let full_4 = serde_json::to_vec(&full_in.run().unwrap()).unwrap();
    assert_eq!(full_1, full_4);
}

#[test]
fn concurrent_batch_partial_isolation_matches_serial_order() {
    let (mut base, _) = fixture::three_wave();
    base.config.fitting.record_timings = false;
    base.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    let mut bad = base.outcomes[0].clone();
    bad.name = "failing_mid".into();
    bad.final_mask.fill(false);
    bad.final_observation_reason = base.shared.observation_masks[1]
        .iter()
        .map(|&reached| {
            if reached {
                margot_data::ObservationReason::Unknown
            } else {
                margot_data::ObservationReason::NotReached
            }
        })
        .collect();
    bad.outcome.fill(None);
    bad.outcome_original_missingness
        .fill(margot_engine::MissingnessStatus::Unknown);
    let mut tail = base.outcomes[1].clone();
    tail.name = "tail_ok".into();
    base.outcomes.insert(1, bad);
    base.outcomes.push(tail);

    let opts = margot_engine::PipelineOptions {
        checkpoint_dir: None,
        law_store_dir: None,
        continue_on_outcome_error: true,
        ..Default::default()
    };
    let mut serial = base.clone();
    serial.config.fitting.max_threads = 1;
    let serial_bytes = serde_json::to_vec(&serial.run_with_options(&opts).unwrap()).unwrap();

    let mut parallel = base.clone();
    parallel.config.fitting.max_threads = 4;
    let parallel_bytes = serde_json::to_vec(&parallel.run_with_options(&opts).unwrap()).unwrap();
    assert_eq!(serial_bytes, parallel_bytes);
}

#[test]
fn post_preflight_worker_fold_failure_and_eif_parity_and_nuisance_degradation() {
    let (mut base, _) = fixture::three_wave();
    base.config.fitting.record_timings = false;
    base.config.fitting.report_detail = margot_engine::ReportDetail::Eif;
    base.config.fitting.outer_folds = 2;

    // Build an outcome that passes preflight (has both 0 and 1 overall) but fails inside a
    // worker fold because logistic without a mean fallback cannot converge in 0 iterations.
    let mut worker_fail = base.outcomes[1].clone();
    worker_fail.name = "worker_fold_fail".into();
    worker_fail.terminal = Some(vec![margot_engine::ensemble::Candidate {
        algorithm: margot_engine::ensemble::Algorithm::Logistic,
        controls: margot_learners::Controls {
            penalty: 1e-4,
            tolerance: 1e-15,
            max_iterations: 0,
            standardize: true,
        },
        penalty_grid: None,
    }]);

    // Build an outcome whose non-mean terminal candidate fails while mean survives,
    // exercising degraded_nuisance_laws independently of degraded_exposure_laws.
    let mut degraded_y = base.outcomes[1].clone();
    degraded_y.name = "degraded_terminal".into();
    degraded_y.terminal = Some(vec![
        margot_engine::ensemble::Candidate {
            algorithm: margot_engine::ensemble::Algorithm::Mean,
            controls: margot_learners::Controls::default(),
            penalty_grid: None,
        },
        margot_engine::ensemble::Candidate {
            algorithm: margot_engine::ensemble::Algorithm::Logistic,
            controls: margot_learners::Controls {
                penalty: 1e-4,
                tolerance: 1e-15,
                max_iterations: 0,
                standardize: true,
            },
            penalty_grid: None,
        },
    ]);

    let mut extra_ok = base.outcomes[0].clone();
    extra_ok.name = "tail_after_worker_fail".into();
    base.outcomes.push(worker_fail);
    base.outcomes.push(degraded_y);
    base.outcomes.push(extra_ok);

    let opts = margot_engine::PipelineOptions {
        checkpoint_dir: None,
        law_store_dir: None,
        continue_on_outcome_error: true,
        ..Default::default()
    };
    let mut serial = base.clone();
    serial.config.fitting.max_threads = 1;
    let serial_report = serial.run_with_options(&opts).unwrap();
    let serial_bytes = serde_json::to_vec(&serial_report).unwrap();
    assert_eq!(serial_report.status, "partial");
    assert_eq!(
        serial_report.failed_outcomes["worker_fold_fail"].stage,
        "fit"
    );
    assert!(serial_report
        .outcomes
        .contains_key("tail_after_worker_fail"));
    let deg_rep = &serial_report.outcomes["degraded_terminal"];
    assert!(deg_rep.degraded_exposure_laws.is_empty());
    assert!(
        !deg_rep.degraded_nuisance_laws.is_empty(),
        "expected degraded_nuisance_laws to flag failed non-mean terminal candidate"
    );

    for threads in [2, 4, 8] {
        let mut par = base.clone();
        par.config.fitting.max_threads = threads;
        let par_bytes = serde_json::to_vec(&par.run_with_options(&opts).unwrap()).unwrap();
        assert_eq!(
            par_bytes, serial_bytes,
            "post-preflight worker-fold failure differed at max_threads = {threads}"
        );
    }

    // Verify Full vs Eif scientific parity (exact points, SEs, CIs, unit_d) and interned libraries.
    let mut full_in = base.clone();
    full_in.config.fitting.report_detail = margot_engine::ReportDetail::Full;
    full_in.config.fitting.max_threads = 4;
    let full_report = full_in.run_with_options(&opts).unwrap();
    let eif_val: serde_json::Value = serde_json::from_slice(&serial_bytes).unwrap();
    let y0_eif_json = &eif_val["outcomes"][base.outcomes[0].name.as_str()];
    assert!(
        y0_eif_json["learning_libraries"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "Eif report must intern learning_libraries"
    );
    assert!(
        y0_eif_json["learning"][0].get("library").is_none()
            && y0_eif_json["learning"][0].get("library_id").is_some(),
        "Eif learning entries must reference library_id instead of repeating inline library"
    );
    for (name, eif_outcome) in &serial_report.outcomes {
        let full_outcome = &full_report.outcomes[name];
        assert_eq!(eif_outcome.natural.point, full_outcome.natural.point);
        assert_eq!(eif_outcome.shift.point, full_outcome.shift.point);
        assert_eq!(eif_outcome.contrast.point, full_outcome.contrast.point);
        assert_eq!(
            eif_outcome.contrast.standard_error,
            full_outcome.contrast.standard_error
        );
        assert_eq!(eif_outcome.natural.unit_d, full_outcome.natural.unit_d);
        assert_eq!(eif_outcome.shift.unit_d, full_outcome.shift.unit_d);
    }
}

#[test]
fn degraded_nuisance_diagnostics_shared_obs_escalation_checkpoint_toggle_and_omitted_defaults() {
    let (mut base, _) = fixture::three_wave();
    base.config.fitting.record_timings = false;

    // 1. Outcome-specific terminal degradation isolates cleanly with stage="degraded_nuisance"
    // and full structured degraded_laws records under continue_on_outcome_error.
    let mut partial_in = base.clone();
    partial_in.config.fitting.fail_on_degraded_nuisance_law = true;
    partial_in.outcomes[0].terminal = Some(
        serde_json::from_value(json!([
            {"algorithm": "mean"},
            {"algorithm": "logistic", "controls": {"penalty": 1e-4, "tolerance": 1e-12, "max_iterations": 0, "standardize": true}}
        ]))
        .unwrap(),
    );
    let partial = partial_in
        .run_with_options(&margot_engine::PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(partial.status, "partial");
    let failed_name = &base.outcomes[0].name;
    let fail = &partial.failed_outcomes[failed_name];
    assert_eq!(fail.stage, "degraded_nuisance");
    assert!(!fail.degraded_laws.is_empty());
    assert!(fail.degraded_laws.iter().all(|d| {
        !d.failed_candidates.is_empty()
            && !d.failure_reasons.is_empty()
            && d.surviving_candidates.contains(&"0/mean".to_owned())
    }));
    assert!(
        fail.error.contains("failed:") && fail.error.contains("surviving: 0/mean"),
        "expected formatted candidate details in error: {}",
        fail.error
    );

    // 2. Shared pre-terminal observation degradation (q/1..q/(T-1)) escalates to fatal SharedLaw
    // even when continue_on_outcome_error = true.
    let mut shared_obs_in = base.clone();
    shared_obs_in.config.fitting.fail_on_degraded_nuisance_law = true;
    shared_obs_in.config.fitting.observation = serde_json::from_value(json!([
        {"algorithm": "mean"},
        {"algorithm": "logistic", "controls": {"penalty": 1e-4, "tolerance": 1e-12, "max_iterations": 0, "standardize": true}}
    ]))
    .unwrap();
    let shared_err = shared_obs_in
        .run_with_options(&margot_engine::PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        matches!(
            &shared_err,
            EngineError::SharedLaw(inner)
                if matches!(
                    inner.as_ref(),
                    EngineError::DegradedNuisanceLaw { records, .. } if !records.is_empty()
                )
        ),
        "expected fatal SharedLaw(DegradedNuisanceLaw), got: {shared_err:?}"
    );

    // 3. Toggling fail_on_degraded_exposure_law / fail_on_degraded_nuisance_law preserves
    // batch checkpoint compatibility.
    let cp_dir = std::env::temp_dir().join(format!(
        "margot-rs-cp-toggle-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut cp_first = base.clone();
    cp_first.config.fitting.record_timings = true;
    cp_first.config.fitting.fail_on_degraded_exposure_law = false;
    cp_first.config.fitting.fail_on_degraded_nuisance_law = false;
    let first_rep = cp_first
        .clone()
        .run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: Some(cp_dir.clone()),
            ..Default::default()
        })
        .unwrap();
    let mut cp_second = cp_first.clone();
    cp_second.config.fitting.fail_on_degraded_exposure_law = true;
    cp_second.config.fitting.fail_on_degraded_nuisance_law = true;
    let resumed_rep = cp_second
        .run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: Some(cp_dir.clone()),
            ..Default::default()
        })
        .unwrap();
    let _ = std::fs::remove_dir_all(&cp_dir);
    assert_eq!(resumed_rep.shared_laws_digest, first_rep.shared_laws_digest);
    assert_eq!(
        resumed_rep
            .batch_timings
            .as_ref()
            .unwrap()
            .resumed_outcomes
            .len(),
        base.outcomes.len()
    );

    // 3b. Resuming a checkpoint saved with fail = false that ACTUALLY had degraded laws must
    // still enforce fail = true (both non-streaming and streaming Full detail).
    let deg_cp_dir = std::env::temp_dir().join(format!(
        "margot-rs-cp-deg-gate-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut deg_save = base.clone();
    deg_save.config.fitting.report_detail = margot_engine::ReportDetail::Full;
    deg_save.config.fitting.fail_on_degraded_nuisance_law = false;
    deg_save.outcomes[0].terminal = Some(
        serde_json::from_value(json!([
            {"algorithm": "mean"},
            {"algorithm": "logistic", "controls": {"penalty": 1e-4, "tolerance": 1e-12, "max_iterations": 0, "standardize": true}}
        ]))
        .unwrap(),
    );
    let saved_permissive = deg_save
        .clone()
        .run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: Some(deg_cp_dir.clone()),
            ..Default::default()
        })
        .unwrap();
    let deg_outcome_name = base.outcomes[0].name.clone();
    assert!(
        !saved_permissive.outcomes[&deg_outcome_name]
            .degraded_nuisance_laws
            .is_empty(),
        "permissive save must actually record degraded_nuisance_laws before testing strict resume"
    );

    // Non-streaming strict resume rejects the degraded outcome (fatal without continue, isolated with continue).
    let mut strict_resume = deg_save.clone();
    strict_resume.config.fitting.fail_on_degraded_nuisance_law = true;
    let strict_err = strict_resume
        .clone()
        .run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: Some(deg_cp_dir.clone()),
            continue_on_outcome_error: false,
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(
        &strict_err,
        EngineError::BatchOutcome { name, cause }
            if name == &deg_outcome_name
                && matches!(cause.as_ref(), EngineError::DegradedNuisanceLaw { records, .. } if !records.is_empty())
    ));
    let strict_partial = strict_resume
        .clone()
        .run_with_options(&margot_engine::PipelineOptions {
            checkpoint_dir: Some(deg_cp_dir.clone()),
            continue_on_outcome_error: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(strict_partial.status, "partial");
    assert!(!strict_partial.outcomes.contains_key(&deg_outcome_name));
    assert_eq!(
        strict_partial.failed_outcomes[&deg_outcome_name].stage,
        "degraded_nuisance"
    );
    assert!(!strict_partial.failed_outcomes[&deg_outcome_name]
        .degraded_laws
        .is_empty());

    // Streaming Full-detail strict resume also blocks the degraded slice.
    let stream_out = deg_cp_dir.join("streamed-partial.json");
    let mut stream_file = std::fs::File::create(&stream_out).unwrap();
    let is_partial = strict_resume
        .run_streaming_to_writer_in(
            &margot_engine::PipelineOptions {
                checkpoint_dir: Some(deg_cp_dir.clone()),
                continue_on_outcome_error: true,
                ..Default::default()
            },
            Some(deg_cp_dir.as_path()),
            &mut stream_file,
        )
        .unwrap();
    assert!(is_partial);
    let stream_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stream_out).unwrap()).unwrap();
    assert!(stream_json["outcomes"].get(&deg_outcome_name).is_none());
    assert_eq!(
        stream_json["failed_outcomes"][&deg_outcome_name]["stage"],
        json!("degraded_nuisance")
    );
    assert!(
        stream_json["failed_outcomes"][&deg_outcome_name]["degraded_laws"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    let _ = std::fs::remove_dir_all(&deg_cp_dir);

    // 3c. One-outcome batch where all outcomes fail under continue_on_outcome_error preserves
    // structured failed_outcomes (including degraded_laws) in AllBatchOutcomesFailed.
    let mut single_fail = base.clone();
    single_fail.outcomes.truncate(1);
    single_fail.config.fitting.fail_on_degraded_nuisance_law = true;
    single_fail.outcomes[0].terminal = deg_save.outcomes[0].terminal.clone();
    let all_failed_err = single_fail
        .run_with_options(&margot_engine::PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        matches!(
            &all_failed_err,
            EngineError::AllBatchOutcomesFailed { failed_outcomes }
                if failed_outcomes
                    .get(&deg_outcome_name)
                    .is_some_and(|f| f.stage == "degraded_nuisance" && !f.degraded_laws.is_empty())
        ),
        "expected structured AllBatchOutcomesFailed, got: {all_failed_err:?}"
    );

    // 4. Omitting original_missingness and observation_reason in batch JSON matches explicit
    // defaults bit-for-bit on shared digests and outcome estimates.
    let mut explicit_default = base.clone();
    let n = explicit_default.shared.participant_id.len();
    let waves = explicit_default.shared.exposure.len();
    explicit_default.shared.observation_reason = (0..waves - 1)
        .map(|t| {
            margot_data::default_observation_reason(
                &explicit_default.shared.observation_masks[t],
                &explicit_default.shared.observation_masks[t + 1],
            )
        })
        .collect();
    explicit_default.shared.original_missingness.clear();
    for (t, col) in explicit_default.shared.exposure.iter().enumerate() {
        explicit_default
            .shared
            .original_missingness
            .insert(format!("A{}", t + 1), margot_data::default_missingness(col));
    }
    for (name, col) in &explicit_default.shared.covariates {
        explicit_default
            .shared
            .original_missingness
            .insert(name.clone(), margot_data::default_missingness(&col.values));
    }
    let reached = explicit_default
        .shared
        .observation_masks
        .last()
        .unwrap()
        .clone();
    assert_eq!(reached.len(), n);
    for spec in &mut explicit_default.outcomes {
        spec.final_observation_reason =
            margot_data::default_observation_reason(&reached, &spec.final_mask);
        spec.outcome_original_missingness = margot_data::default_missingness(&spec.outcome);
    }
    let exp_rep = explicit_default.clone().run().unwrap();

    let mut omitted_json = serde_json::to_value(&explicit_default).unwrap();
    omitted_json["shared"]
        .as_object_mut()
        .unwrap()
        .remove("original_missingness");
    omitted_json["shared"]
        .as_object_mut()
        .unwrap()
        .remove("observation_reason");
    for spec in omitted_json["outcomes"].as_array_mut().unwrap() {
        spec.as_object_mut()
            .unwrap()
            .remove("final_observation_reason");
        spec.as_object_mut()
            .unwrap()
            .remove("outcome_original_missingness");
    }
    let omitted_in: margot_engine::MultiWaveBatchRunInput =
        serde_json::from_value(omitted_json).unwrap();
    let omit_rep = omitted_in.run().unwrap();
    assert_eq!(omit_rep.shared_laws_digest, exp_rep.shared_laws_digest);
    assert_eq!(omit_rep.exposure_law_digests, exp_rep.exposure_law_digests);
    for name in exp_rep.outcomes.keys() {
        assert_eq!(
            omit_rep.outcomes[name].contrast.point,
            exp_rep.outcomes[name].contrast.point
        );
        assert_eq!(
            omit_rep.outcomes[name].contrast.standard_error,
            exp_rep.outcomes[name].contrast.standard_error
        );
    }
}

#[test]
fn each_outcome_needs_its_own_observed_policy_destinations() {
    let (mut batch, _) = fixture::three_wave();
    batch.config.fitting.trim = Trim::UNTRIMMED;
    let endpoint = &mut batch.outcomes[1];
    for (i, &level) in batch.shared.exposure[2].iter().enumerate() {
        if level == Some(1) && endpoint.final_mask[i] {
            endpoint.final_mask[i] = false;
            endpoint.final_observation_reason[i] = ObservationReason::ItemMissing;
            endpoint.outcome[i] = None;
            endpoint.outcome_original_missingness[i] = Missingness::ItemMissing;
        }
    }
    let mut supported = batch.clone();
    supported.outcomes.remove(1);
    assert_eq!(supported.run().unwrap().outcomes.len(), 2);
    let options = margot_engine::PipelineOptions {
        continue_on_outcome_error: true,
        ..Default::default()
    };
    for _ in 0..2 {
        let partial = batch.clone().run_with_options(&options).unwrap();
        assert_eq!(partial.outcomes.len(), 2);
        assert_eq!(partial.failed_outcomes.len(), 1);
        assert!(partial.failed_outcomes.contains_key("binary_rr"));
        assert!(
            matches!(batch.clone().run(), Err(e) if e.to_string().contains("policy-demanded level unseen"))
        );
        batch.outcomes.reverse();
    }
}
