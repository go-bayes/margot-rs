#![forbid(unsafe_code)]
pub mod common;
use common::Directory;
use margot_engine::{EngineError, PolicyImages, ReportDetail, RunInput};
use std::{fs, process::Command, time::SystemTime};

const FIXTURE: &str = include_str!("../../../fixtures/lmtp-two-wave-synthetic.json");

fn input() -> RunInput {
    let mut input: RunInput = serde_json::from_str(FIXTURE).unwrap();
    input.config.record_timings = false;
    input
}

#[test]
fn compact_checkpoints_share_fit_identity_and_full_reports_recover_their_audit() {
    let dir = Directory::create();
    let run = |detail, save| {
        let mut input = input();
        input.config.report_detail = detail;
        input.config.record_timings = true;
        if save {
            input.run_with_options(&dir.options()).unwrap()
        } else {
            input.run().unwrap()
        }
    };
    let mut compact = run(ReportDetail::Compact, true);
    assert!(compact
        .timings
        .take()
        .unwrap()
        .resumed_components
        .is_empty());
    let manifest = fs::read(dir.0.join("manifest.json")).unwrap();
    let name = "stage_one_natural_fold_0.json";
    let path = dir.0.join(name);
    let compact_component = fs::read(&path).unwrap();
    let mut resumed = run(ReportDetail::Compact, true);
    assert_eq!(resumed.timings.take().unwrap().resumed_components.len(), 10);
    assert_eq!(
        serde_json::to_vec(&compact).unwrap(),
        serde_json::to_vec(&resumed).unwrap()
    );

    let mut upgraded = run(ReportDetail::Full, true);
    assert!(upgraded
        .timings
        .take()
        .unwrap()
        .resumed_components
        .is_empty());
    let mut full = run(ReportDetail::Full, false);
    full.timings = None;
    assert_eq!(
        serde_json::to_vec(&upgraded).unwrap(),
        serde_json::to_vec(&full).unwrap()
    );
    let mut projected = run(ReportDetail::Compact, true);
    assert_eq!(
        projected.timings.take().unwrap().resumed_components.len(),
        10
    );
    assert_eq!(
        serde_json::to_vec(&projected).unwrap(),
        serde_json::to_vec(&compact).unwrap()
    );
    assert_eq!(manifest, fs::read(dir.0.join("manifest.json")).unwrap());

    // Simulate an interrupted upgrade with one compact component among nine full ones.
    fs::write(&path, compact_component).unwrap();
    let mut mixed = run(ReportDetail::Compact, true);
    assert_eq!(mixed.timings.take().unwrap().resumed_components.len(), 10);
    assert_eq!(
        serde_json::to_vec(&mixed).unwrap(),
        serde_json::to_vec(&compact).unwrap()
    );
    let mut upgraded = run(ReportDetail::Full, true);
    let reused = upgraded.timings.take().unwrap().resumed_components;
    assert_eq!(reused.len(), 9);
    assert!(reused.iter().all(|component| component != name));
    assert_eq!(
        serde_json::to_vec(&upgraded).unwrap(),
        serde_json::to_vec(&full).unwrap()
    );
}

#[test]
fn stripping_only_the_compact_tag_invalidates_the_checksum() {
    let dir = Directory::create();
    let mut compact = input();
    compact.config.report_detail = ReportDetail::Compact;
    compact.run_with_options(&dir.options()).unwrap();
    let name = "shared_fold_0.json";
    let path = dir.0.join(name);
    let original = fs::read_to_string(&path).unwrap();
    // Preserve the raw payload bytes covered by the checksum.
    let stripped = original.replacen("\"report_detail\":\"compact\",", "", 1);
    assert_ne!(stripped, original);
    fs::write(path, stripped).unwrap();
    for detail in [ReportDetail::Full, ReportDetail::Compact] {
        let mut run = input();
        run.config.report_detail = detail;
        assert!(matches!(run.run_with_options(&dir.options()),
            Err(EngineError::Checkpoint { component, cause })
            if component == name && cause == "component checksum mismatch"));
    }
}

#[test]
fn partial_folds_and_partial_arms_resume_with_byte_identical_reports() {
    let clean_untimed = serde_json::to_vec(&input().run().unwrap()).unwrap();
    let dir = Directory::create();
    let mut timed = input();
    timed.config.record_timings = true;
    let mut clean = timed.run_with_options(&dir.options()).unwrap();
    assert!(clean.timings.take().unwrap().resumed_components.is_empty());

    // Leave one fold complete and interrupt the other just after its first stage-one arm.
    let kept = dir.0.join("stage_one_shift_fold_0.json");
    fs::File::options()
        .write(true)
        .open(&kept)
        .unwrap()
        .set_modified(SystemTime::UNIX_EPOCH)
        .unwrap();
    let missing = dir.0.join("stage_one_shift_fold_1.json");
    fs::remove_file(&missing).unwrap();
    let mut parallel = input();
    parallel.config.max_threads = 2;
    let report = parallel.run_with_options(&dir.options()).unwrap();
    assert_eq!(serde_json::to_vec(&report).unwrap(), clean_untimed);
    assert!(missing.is_file());
    assert_eq!(
        fs::metadata(kept).unwrap().modified().unwrap(),
        SystemTime::UNIX_EPOCH
    );

    // Also exercise missing shared fits, either terminal projection, and either stage-one arm.
    for prefix in [
        "shared",
        "terminal_natural",
        "terminal_shift",
        "stage_one_natural",
        "stage_one_shift",
    ] {
        fs::remove_file(dir.0.join(format!("{prefix}_fold_1.json"))).unwrap();
    }
    let mut timed = input();
    timed.config.record_timings = true;
    let mut partial = timed.run_with_options(&dir.options()).unwrap();
    assert_eq!(
        partial.timings.take().unwrap().resumed_components,
        [
            "shared_fold_0.json",
            "stage_one_natural_fold_0.json",
            "stage_one_shift_fold_0.json",
            "terminal_natural_fold_0.json",
            "terminal_shift_fold_0.json",
        ]
    );
    assert_eq!(
        serde_json::to_vec(&partial).unwrap(),
        serde_json::to_vec(&clean).unwrap()
    );
    fs::remove_file(dir.0.join("terminal_shift_fold_0.json")).unwrap();
    fs::remove_file(dir.0.join("stage_one_natural_fold_0.json")).unwrap();
    assert_eq!(
        serde_json::to_vec(&input().run_with_options(&dir.options()).unwrap()).unwrap(),
        clean_untimed
    );
}

#[test]
fn parallel_stage_one_checkpoints_resume_a_missing_arm_at_either_budget() {
    let dir = Directory::create();
    let mut parallel = input();
    parallel.config.max_threads = 10;
    let clean = parallel.run_with_options(&dir.options()).unwrap();
    let expected = serde_json::to_vec(&input().run().unwrap()).unwrap();
    assert!(serde_json::to_vec(&clean).unwrap() == expected);

    let missing = dir.0.join("stage_one_shift_fold_1.json");
    let original = fs::read(&missing).unwrap();
    for threads in [1, 10] {
        fs::remove_file(&missing).unwrap();
        let mut resume = input();
        resume.config.max_threads = threads;
        let report = resume.run_with_options(&dir.options()).unwrap();
        assert!(
            serde_json::to_vec(&report).unwrap() == expected,
            "resume at {threads} threads"
        );
        assert!(fs::read(&missing).unwrap() == original);
    }
}

#[test]
fn incompatible_cohort_policy_and_learner_settings_leave_the_manifest_intact() {
    let configured = || {
        let mut run = input();
        run.shift = PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]]);
        run.config.skip_identity_exposure_laws = true;
        run.config.observation_r3 = Some(run.config.observation.clone());
        run
    };
    let dir = Directory::create();
    let fresh = configured().run_with_options(&dir.options()).unwrap();
    let resumed = configured().run_with_options(&dir.options()).unwrap();
    assert_eq!(
        serde_json::to_vec(&fresh).unwrap(),
        serde_json::to_vec(&resumed).unwrap()
    );
    let path = dir.0.join("manifest.json");
    let original = fs::read(&path).unwrap();
    let shared = dir.0.join("shared_fold_0.json");
    let original_laws = fs::read(&shared).unwrap();
    for change in 0..7 {
        let mut changed = configured();
        match change {
            0 => *changed.cohort.outcome.iter_mut().flatten().next().unwrap() += 0.125,
            1 => changed.shift = changed.natural.clone(),
            2 => changed.config.terminal[0].controls.penalty += 0.01,
            3 => changed.shift = PolicyImages::ByOccasion([vec![1, 1], vec![0, 1]]),
            4 => changed.config.skip_identity_exposure_laws = false,
            5 => {
                changed.config.observation_r3.as_mut().unwrap()[0].algorithm =
                    margot_engine::ensemble::Algorithm::Logistic;
            }
            _ => changed.config.trim = margot_core::Trim::try_from(0.999).unwrap(),
        }
        assert!(
            matches!(changed.run_with_options(&dir.options()), Err(EngineError::IncompatibleCheckpoint { expected, found }) if expected != found)
        );
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read(&shared).unwrap(), original_laws);
    }
}

#[test]
fn manifest_binds_workspace_source_target_and_compiler() {
    use margot_core::encoding::ordered_digest;
    let dir = Directory::create();
    let run = input();
    let cohort = margot_data::PreparedCohort::new(run.cohort.clone())
        .unwrap()
        .canonical_content_digest();
    let report = run.run_with_options(&dir.options()).unwrap();
    // Neither occasion has a shared identity policy in this fixture.
    let mut equivalent = input();
    equivalent.config.skip_identity_exposure_laws = true;
    equivalent.config.record_timings = true;
    let reused = equivalent.run_with_options(&dir.options()).unwrap();
    assert_eq!(reused.timings.unwrap().resumed_components.len(), 10);
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(manifest["trim"], report.config.trim.value());
    let mut fit = serde_json::to_value(&report.config).unwrap();
    fit.as_object_mut().unwrap().retain(|k, _| {
        matches!(
            k.as_str(),
            "outer_folds"
                | "inner_folds"
                | "root_seed"
                | "exposure"
                | "observation"
                | "terminal"
                | "stage_one"
                | "outcome_kind"
                | "combiner"
                | "all_zero_policy"
                | "trim"
        )
    });
    assert_eq!(fit.as_object().unwrap().len(), 11);
    let source = env!("MARGOT_SOURCE_DIGEST");
    assert!(source.len() == 64 && source.bytes().all(|b| b.is_ascii_hexdigit()));
    let target = env!("MARGOT_TARGET");
    let rustc = env!("MARGOT_RUSTC_VERSION");
    assert!(!target.is_empty() && rustc.starts_with("rustc "));
    let digest = |s: &str, t: &str, r: &str| {
        ordered_digest(&(
            3_u32,
            report.schema_version,
            report.engine_version,
            s,
            t,
            r,
            &cohort,
            &report.policy_images,
            &report.fold_digest,
            [false; 2],
            &fit,
        ))
    };
    assert_eq!(
        manifest["compatibility_digest"].as_str(),
        Some(digest(source, target, rustc).as_str())
    );
    for (s, t, r) in [
        ("other-source", target, rustc),
        (source, "other-target", rustc),
        (source, target, "other-compiler"),
    ] {
        manifest["compatibility_digest"] = digest(s, t, r).into();
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(matches!(
            input().run_with_options(&dir.options()),
            Err(EngineError::IncompatibleCheckpoint { .. })
        ));
    }
}

#[test]
fn truncated_modified_and_swapped_components_fail_without_replacement() {
    let dir = Directory::create();
    input().run_with_options(&dir.options()).unwrap();
    let name = "terminal_shift_fold_0.json";
    let path = dir.0.join(name);
    let mut changed: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    *changed["payload"]["predictions"]
        .as_object_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap() = 0.123.into();
    for bad in [
        b"{".to_vec(),
        serde_json::to_vec(&changed).unwrap(),
        fs::read(dir.0.join("terminal_natural_fold_0.json")).unwrap(),
    ] {
        fs::write(&path, &bad).unwrap();
        assert!(
            matches!(input().run_with_options(&dir.options()), Err(EngineError::Checkpoint { component, .. }) if component == name)
        );
        assert_eq!(fs::read(&path).unwrap(), bad);
    }
}

#[test]
fn cli_resumes_from_checkpoint_directory_in_either_argument_order() {
    let dir = Directory::create();
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/lmtp-two-wave-synthetic.json"
    );
    for args in [
        [fixture, "--checkpoint-dir", dir.0.to_str().unwrap()],
        ["--checkpoint-dir", dir.0.to_str().unwrap(), fixture],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_margot-run"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stdout)
        );
        assert!(dir.0.join("manifest.json").is_file());
    }
}

#[test]
fn reordered_source_rows_reuse_verified_xbart_folds() {
    use margot_engine::ensemble::Algorithm;
    use margot_learners::XbartConfig;
    let configure = || {
        let mut input = input();
        input.config.terminal[0].algorithm = Algorithm::Xbart(XbartConfig {
            n_trees: 3,
            n_sweeps: 3,
            burn_in: 1,
            min_node_size: 1,
            ..Default::default()
        });
        input
    };
    let dir = Directory::create();
    let initial = configure().run_with_options(&dir.options()).unwrap();
    assert!(initial
        .learning
        .iter()
        .any(|record| record.candidates.iter().any(|c| c
            .fits
            .iter()
            .any(|fit| fit.diagnostics["algorithm"] == "weighted_xbart_v1"))));
    let reorder = || {
        let mut reordered = configure();
        let c = &mut reordered.cohort;
        c.participant_id.reverse();
        c.cluster_id.as_mut().unwrap().reverse();
        c.baseline_population_weight.reverse();
        c.exposure.iter_mut().for_each(|v| v.reverse());
        c.covariates.values_mut().for_each(|v| v.values.reverse());
        c.observation_masks.iter_mut().for_each(|v| v.reverse());
        c.original_missingness
            .values_mut()
            .for_each(|v| v.reverse());
        c.observation_reason.iter_mut().for_each(|v| v.reverse());
        c.outcome.reverse();
        reordered
    };
    // PreparedCohort sorts by participant ID before partitioning and fitting.
    fs::remove_file(dir.0.join("stage_one_shift_fold_1.json")).unwrap();
    let resumed = reorder().run_with_options(&dir.options()).unwrap();
    let clean = reorder().run().unwrap();
    assert_eq!(
        serde_json::to_vec(&resumed).unwrap(),
        serde_json::to_vec(&clean).unwrap()
    );
    assert_eq!(resumed.fold_digest, initial.fold_digest);
    assert_eq!(
        resumed.contrast.point.to_bits(),
        initial.contrast.point.to_bits()
    );
    assert_eq!(
        serde_json::to_vec(&resumed.learning).unwrap(),
        serde_json::to_vec(&initial.learning).unwrap()
    );
}

#[test]
fn rejected_inputs_leave_an_empty_directory_and_inference_upgrades_reuse_every_phase() {
    use margot_core::{InferenceRequest, OutcomeKind};
    let dir = Directory::create();
    for malformed in ["{}", "[0,[1]]", "[[0,1]]", "[[0],[1],[2]]"] {
        let error = serde_json::from_str::<PolicyImages>(malformed).unwrap_err();
        assert!(error
            .to_string()
            .contains("exactly two arrays of integers in occasion order"));
    }
    for (natural, shift) in [
        ([vec![1, 1], vec![0, 1]], [vec![0, 1], vec![1, 1]]),
        ([vec![0, 1], vec![1, 1]], [vec![0, 1], vec![1, 1]]),
        ([vec![0, 1], vec![0, 1]], [vec![0, 1], vec![2, 2]]),
    ] {
        let mut rejected = input();
        rejected.natural = PolicyImages::ByOccasion(natural);
        rejected.shift = PolicyImages::ByOccasion(shift);
        assert!(matches!(
            rejected.run_with_options(&dir.options()),
            Err(EngineError::Invalid(_))
        ));
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    }
    for binary in [false, true] {
        let mut rejected = input();
        if binary {
            rejected.config.outcome_kind = OutcomeKind::Binary;
            assert!(matches!(
                rejected.run_with_options(&dir.options()),
                Err(EngineError::Invalid(_))
            ));
        } else {
            rejected.config.weight_mechanism = None;
            assert!(matches!(
                rejected.run_with_options(&dir.options()),
                Err(EngineError::IntervalUnavailable(_))
            ));
        }
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    }
    let mut point = input();
    point.config.inference = InferenceRequest::PointOnly;
    point.config.weight_mechanism = None;
    assert!(point
        .run_with_options(&dir.options())
        .unwrap()
        .contrast
        .standard_error
        .is_none());
    let upgraded = || {
        let mut input = input();
        // Explicit copies of a shared policy have the same scientific identity.
        input.natural = PolicyImages::ByOccasion([vec![0, 1], vec![0, 1]]);
        input.config.request_risk_ratio = true;
        input.config.record_timings = true;
        input.config.max_threads = 2;
        input
    };
    let mut report = upgraded().run_with_options(&dir.options()).unwrap();
    let mut expected: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".json") && n != "manifest.json")
        .collect();
    expected.sort();
    assert_eq!(expected.len(), 10);
    assert_eq!(report.timings.take().unwrap().resumed_components, expected);
    assert!(report.contrast.standard_error.is_some() && report.risk_ratio.is_some());
    let mut clean = upgraded().run().unwrap();
    clean.timings = None;
    assert_eq!(
        serde_json::to_vec(&report).unwrap(),
        serde_json::to_vec(&clean).unwrap()
    );
}

#[test]
fn checkpoint_phases_roundtrip_finite_binary64_patterns_exactly() {
    // An ineligible candidate keeps its full requested grid in each learning record.
    // The other candidate fits normally, so the values pass through production save and load.
    let mut values = vec![
        0.0,
        -0.0,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits((1_u64 << 52) - 1),
        1.0 / 3.0,
    ];
    let fraction_mask = (1_u64 << 52) - 1;
    for exponent in 0..2047_u64 {
        let fraction = (exponent + 1).wrapping_mul(0x9e3779b97f4a7c15) & fraction_mask;
        let value = f64::from_bits((exponent << 52) | fraction);
        values.extend([value, -value]);
    }
    let configure = || {
        let mut input = input();
        input.config.record_timings = true;
        for library in [
            &mut input.config.exposure,
            &mut input.config.observation,
            &mut input.config.terminal,
            &mut input.config.stage_one,
        ] {
            let mut ineligible = library[0].clone();
            ineligible.penalty_grid = Some(margot_learners::CvPenaltyGrid {
                penalties: values.clone(),
                folds: 2,
            });
            library.push(ineligible);
        }
        input
    };
    let dir = Directory::create();
    configure().run_with_options(&dir.options()).unwrap();
    let loaded = configure().run_with_options(&dir.options()).unwrap();
    assert_eq!(loaded.timings.unwrap().resumed_components.len(), 10);
    assert!(!loaded.learning.is_empty());
    for record in loaded.learning {
        assert!(record.candidates[1].failure.is_some());
        let actual = &record.library[1].penalty_grid.as_ref().unwrap().penalties;
        assert_eq!(actual.len(), values.len());
        for (&original, &recovered) in values.iter().zip(actual) {
            assert_eq!(original.to_bits(), recovered.to_bits());
        }
    }
}

#[test]
fn checksummed_payloads_reject_unknown_fields_and_incorrect_validation_ids() {
    use margot_core::encoding::ordered_digest;
    use serde_json::Value;
    let dir = Directory::create();
    input().run_with_options(&dir.options()).unwrap();
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir.0.join("manifest.json")).unwrap()).unwrap();
    let digest = manifest["compatibility_digest"].as_str().unwrap();
    for (name, field) in [
        ("shared_fold_0.json", "laws"),
        ("terminal_shift_fold_0.json", "predictions"),
        ("stage_one_natural_fold_0.json", "predictions"),
    ] {
        let path = dir.0.join(name);
        let original = fs::read(&path).unwrap();
        let mut changes = vec!["unknown field", "extra row", "missing row"];
        if field == "laws" {
            changes.push("missing reached law");
        }
        for change in changes {
            let mut wrapper: Value = serde_json::from_slice(&original).unwrap();
            let payload = &mut wrapper["payload"];
            if change == "unknown field" {
                payload["unexpected"] = true.into();
            } else {
                let rows = payload[field].as_object_mut().unwrap();
                let first = rows.keys().next().unwrap().clone();
                if change == "extra row" {
                    rows.insert("outside-fold".into(), rows[&first].clone());
                } else if change == "missing reached law" {
                    rows.get_mut(&first).unwrap()[0] = Value::Null;
                } else {
                    rows.remove(&first);
                }
            }
            wrapper["checksum"] = ordered_digest(&(digest, name, &*payload)).into();
            fs::write(&path, serde_json::to_vec(&wrapper).unwrap()).unwrap();
            let expected = if change == "unknown field" {
                "unknown field"
            } else {
                "validation risk set"
            };
            assert!(
                matches!(input().run_with_options(&dir.options()), Err(EngineError::Checkpoint { component, cause })
                if component == name && cause.contains(expected))
            );
        }
        fs::write(path, original).unwrap();
    }
}
