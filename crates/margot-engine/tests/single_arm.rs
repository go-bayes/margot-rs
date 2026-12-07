#[allow(dead_code)]
mod common;

use margot_core::{InferenceRequest, OutcomeKind, Trim, WeightMechanism};
use margot_data::{
    Missingness, MultiWaveCohortColumns, MultiWaveCovariate, ObservationReason, PolicyDelta,
    PolicyInput,
};
use margot_engine::{
    report_export, MultiWaveBatchOutcomeSpec, MultiWaveBatchRunInput, MultiWaveBatchSharedCohort,
    MultiWavePolicyImages, MultiWaveRunConfig, MultiWaveSingleArmBatchRunInput,
    MultiWaveSingleArmRunConfig, MultiWaveSingleArmRunInput, MultiWaveSingleArmRunReport,
    PipelineOptions, ReportDetail,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    process::{Command, Stdio},
};

fn margot_rs_bin() -> &'static str {
    env!("CARGO_BIN_EXE_margot-rs")
}

fn single_arm_from_paired(
    paired: margot_engine::MultiWaveRunInput,
    policy: MultiWavePolicyImages,
    retain_stage_predictions: bool,
) -> MultiWaveSingleArmRunInput {
    MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: paired.cohort,
        policy,
        config: MultiWaveSingleArmRunConfig {
            retain_stage_predictions,
            base: paired.config,
        },
    }
}

fn censoring_only_one_wave_input(
    learners: Value,
    trim: f64,
    retain_stage_predictions: bool,
) -> MultiWaveSingleArmRunInput {
    // 12 baseline participants across 4 clusters, 1 occasion, constant exposure A1 = 0,
    // 1-level exposure domain [0], censoring at R2, continuous outcome Y = 2 + 3*W.
    let mut ids = Vec::new();
    let mut clusters = Vec::new();
    let mut weights = Vec::new();
    let mut a1 = Vec::new();
    let mut w_vals = Vec::new();
    let mut r1 = Vec::new();
    let mut r2 = Vec::new();
    let mut reason = Vec::new();
    let mut y = Vec::new();
    let mut y_miss = Vec::new();
    let mut a_miss = Vec::new();
    let mut w_miss = Vec::new();
    for i in 0..12usize {
        ids.push(format!("p{i:02}"));
        clusters.push(format!("c{}", i % 4));
        weights.push(if i % 2 == 0 { 1.0 } else { 2.0 });
        a1.push(Some(0));
        let w = (i % 3) as f64;
        w_vals.push(Some(w));
        r1.push(true);
        let obs = i % 3 != 0; // 8 observed, 4 censored
        r2.push(obs);
        reason.push(if obs {
            ObservationReason::Observed
        } else {
            ObservationReason::Lost
        });
        y.push(obs.then_some(2.0 + 3.0 * w + 0.5 * (i % 2) as f64));
        y_miss.push(if obs {
            Missingness::Recorded
        } else {
            Missingness::AfterDropout
        });
        a_miss.push(Missingness::Recorded);
        w_miss.push(Missingness::Recorded);
    }
    let mut covariates = BTreeMap::new();
    covariates.insert(
        "W".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w_vals,
        },
    );
    let mut original_missingness = BTreeMap::new();
    original_missingness.insert("A1".into(), a_miss);
    original_missingness.insert("W".into(), w_miss);
    original_missingness.insert("Y".into(), y_miss);
    let cohort = MultiWaveCohortColumns {
        participant_id: ids,
        cluster_id: Some(clusters),
        baseline_population_weight: weights,
        exposure_domain: vec![0],
        exposure: vec![a1],
        exposure_continuous: None,
        covariates,
        history_map: vec![vec!["W".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![r1, r2],
        original_missingness,
        observation_reason: vec![reason],
        outcome: y,
    };
    // Deliberately omit `stage_one` to verify T=1 omission works through serde!
    let cfg_json = json!({
        "outer_folds": 2,
        "inner_folds": 2,
        "root_seed": 17,
        "skip_identity_exposure_laws": true,
        "exposure": [],
        "observation": [{"algorithm": "mean"}, {"algorithm": "logistic"}],
        "terminal": learners,
        "outcome_kind": "continuous",
        "combiner": "simplex",
        "trim": trim,
        "inference": "interval_required",
        "weight_mechanism": "known_baseline_rule",
        "record_timings": false,
        "retain_stage_predictions": retain_stage_predictions
    });
    let config: MultiWaveSingleArmRunConfig = serde_json::from_value(cfg_json).unwrap();
    MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort,
        policy: MultiWavePolicyImages::Shared(vec![0]),
        config,
    }
}

#[test]
fn one_wave_censoring_only_stage_predictions_and_living_cohort_reconstruction() {
    // Test both linear and tree learners on constant A1=0, 1-level domain [0],
    // both untrimmed (trim = 1.0) and trimmed (trim = 0.99).
    let linear = json!([{"algorithm": "mean"}, {"algorithm": "ridge"}]);
    let tree = json!([
        {"algorithm": "mean"},
        {"algorithm": {"forest": {"n_trees": 6, "max_depth": 2, "min_node_size": 2}}}
    ]);
    for (learners, trim) in [(linear, 1.0), (tree, 0.99)] {
        let input = censoring_only_one_wave_input(learners, trim, true);
        let cohort_weights: BTreeMap<String, f64> = input
            .cohort
            .participant_id
            .iter()
            .zip(&input.cohort.baseline_population_weight)
            .map(|(id, &w)| (id.clone(), w))
            .collect();
        let observed_y: BTreeMap<String, Option<f64>> = input
            .cohort
            .participant_id
            .iter()
            .zip(&input.cohort.outcome)
            .map(|(id, &y)| (id.clone(), y))
            .collect();
        let report = input.run().unwrap();
        assert_eq!(report.estimation_mode, "single_arm");
        assert_eq!(report.occasions, 1);
        assert_eq!(report.effective_nesting_depth, 0);
        // At T = 1, no earlier regression exists so no training-side factors or caps are fitted.
        assert!(report.training_factors.is_empty());
        assert_eq!(report.policy_factors.support.len(), 1);
        assert!(report.policy_factors.support[0].skipped_identity_exposure_law);
        assert_eq!(report.stage_predictions.len(), 12);
        assert_eq!(report.outer_membership.len(), 12);
        assert!(report.policy.standard_error.is_some());

        // Verify hand-checked 1-wave AIPW formula from stage_predictions and raw_joint/threshold.
        let mut weighted_phi = 0.0;
        let mut total_w = 0.0;
        let mut living_recon_num = 0.0;
        let mut living_recon_den = 0.0;
        let cap = report.policy_factors.threshold;
        for (id, preds) in &report.stage_predictions {
            assert_eq!(preds.len(), 1);
            let sp = preds[0].as_ref().expect("baseline occasion reached");
            // Identity policy => observed == assigned
            assert_eq!(sp.observed.to_bits(), sp.assigned.to_bits());
            let raw_h = report.policy_factors.raw_joint[id][0];
            let h = cap.map_or(raw_h, |c| raw_h.min(c));
            let expected_phi = match observed_y[id] {
                Some(y) if h > 0.0 => sp.assigned + h * (y - sp.observed),
                _ => sp.assigned,
            };
            let actual_phi = report.policy.augmented_outcome[id];
            assert!((actual_phi - expected_phi).abs() < 1e-12);
            let w = cohort_weights[id];
            weighted_phi += w * actual_phi;
            total_w += w;
            // Downstream survival-weighted living-cohort reconstruction example:
            let surv = report.cross_fitted_laws[id][0].as_ref().unwrap().q;
            living_recon_num += w * surv * sp.assigned;
            living_recon_den += w * surv;
        }
        assert!((report.policy.point - weighted_phi / total_w).abs() < 1e-12);
        assert!((living_recon_num / living_recon_den).is_finite());

        // Round-trip through SingleArmReportWire JSON codec!
        let encoded = serde_json::to_vec(&report).unwrap();
        let decoded: MultiWaveSingleArmRunReport = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded.stage_predictions, report.stage_predictions);
        assert_eq!(decoded.policy.point.to_bits(), report.policy.point.to_bits());

        // Verify report_export never leaks stage_predictions into summary or CSVs.
        let summary = report_export::summary(&encoded).unwrap();
        let summary_val = serde_json::to_value(&summary).unwrap();
        assert_eq!(summary_val["estimation_mode"], "single_arm");
        assert!(summary_val.get("stage_predictions").is_none());
        assert_eq!(summary_val["estimates"].as_array().unwrap().len(), 1);
        assert_eq!(summary_val["estimates"][0]["estimand"], "policy");
        assert_eq!(summary_val["support"].as_array().unwrap().len(), 1);
        assert_eq!(summary_val["support"][0]["arm"], "policy");
    }
}

#[test]
fn single_arm_matches_paired_arms_across_two_and_three_waves_and_policies() {
    for (waves, binary) in [(2, false), (2, true), (3, false), (3, true)] {
        let clusters = if waves == 3 { 16 } else { 8 };
        let mut paired_in = common::multi_wave::input(waves, binary, clusters);
        paired_in.config.fitting.trim = Trim::try_from(0.99).unwrap();
        paired_in.config.fitting.skip_identity_exposure_laws = false;
        paired_in.config.nesting_depth_limit = Some(waves - 1);
        let paired_shift_policy = paired_in.shift.clone();
        let paired_nat_policy = paired_in.natural.clone();
        let single_shift_in = single_arm_from_paired(
            serde_json::from_value(serde_json::to_value(&paired_in).unwrap()).unwrap(),
            paired_shift_policy,
            true,
        );
        let single_nat_in = single_arm_from_paired(
            serde_json::from_value(serde_json::to_value(&paired_in).unwrap()).unwrap(),
            paired_nat_policy,
            false,
        );
        let paired = paired_in.run().unwrap();
        let single_shift = single_shift_in.run().unwrap();
        let single_nat = single_nat_in.run().unwrap();

        assert_eq!(single_shift.effective_nesting_depth, waves - 1);
        assert_eq!(single_shift.shared_law_digest, paired.shared_law_digest);
        assert_eq!(single_nat.shared_law_digest, paired.shared_law_digest);

        for (single, expected) in [
            (&single_shift.policy, &paired.shift),
            (&single_nat.policy, &paired.natural),
        ] {
            assert_eq!(single.point.to_bits(), expected.point.to_bits());
            assert_eq!(
                single.standard_error.map(f64::to_bits),
                expected.standard_error.map(f64::to_bits)
            );
            assert_eq!(
                single.confidence_interval.map(|v| v.map(f64::to_bits)),
                expected.confidence_interval.map(|v| v.map(f64::to_bits))
            );
            assert_eq!(single.augmented_outcome, expected.augmented_outcome);
            assert_eq!(single.unit_d, expected.unit_d);
        }

        // Verify 3-wave stage_predictions presence matches cross_fitted_laws (with dropout!).
        assert_eq!(
            single_shift.stage_predictions.len(),
            single_shift.outer_membership.len()
        );
        for (id, preds) in &single_shift.stage_predictions {
            let laws = &single_shift.cross_fitted_laws[id];
            assert_eq!(preds.len(), waves);
            for (p, l) in preds.iter().zip(laws.iter()) {
                assert_eq!(p.is_some(), l.is_some());
            }
        }
        // When retain_stage_predictions = false, stage_predictions is empty.
        assert!(single_nat.stage_predictions.is_empty());
    }

    // Also verify unified tagged policy kernel (risk-ratio IPSI) in single-arm mode matches paired shift arm!
    let mut paired_ipsi = common::multi_wave::input(2, false, 8);
    let ipsi = MultiWavePolicyImages::Tagged(PolicyInput::RiskRatioIpsi {
        treated_level: 1,
        delta: PolicyDelta::Shared(1.5),
    });
    paired_ipsi.shift = ipsi.clone();
    let single_ipsi = single_arm_from_paired(
        serde_json::from_value(serde_json::to_value(&paired_ipsi).unwrap()).unwrap(),
        ipsi,
        false,
    );
    let paired_rep = paired_ipsi.run().unwrap();
    let single_rep = single_ipsi.run().unwrap();
    assert_eq!(single_rep.policy_kind.get("policy").map(String::as_str), Some("risk_ratio_ipsi"));
    assert_eq!(
        single_rep.policy.point.to_bits(),
        paired_rep.shift.point.to_bits()
    );
    assert_eq!(
        single_rep.policy.standard_error.map(f64::to_bits),
        paired_rep.shift.standard_error.map(f64::to_bits)
    );
}

#[test]
fn single_arm_skip_identity_exposure_laws_and_mixed_by_occasion() {
    let mut paired = common::multi_wave::input(2, false, 8);
    paired.config.fitting.skip_identity_exposure_laws = true;
    // Identity single-arm run allows empty exposure library and matches paired natural arm!
    let mut single_id = single_arm_from_paired(
        serde_json::from_value(serde_json::to_value(&paired).unwrap()).unwrap(),
        MultiWavePolicyImages::Shared(vec![0, 1]),
        false,
    );
    single_id.config.base.fitting.exposure.clear();
    let paired_rep = paired.run().unwrap();
    let single_rep = single_id.run().unwrap();
    assert!(single_rep
        .policy_factors
        .support
        .iter()
        .all(|s| s.skipped_identity_exposure_law));
    assert_eq!(
        single_rep.policy.point.to_bits(),
        paired_rep.natural.point.to_bits()
    );

    // Mixed by-occasion policy: wave 1 identity (skipped), wave 2 shifted (fitted).
    let mut mixed = common::multi_wave::input(2, false, 8);
    mixed.config.fitting.skip_identity_exposure_laws = true;
    let mixed_single = single_arm_from_paired(
        mixed,
        MultiWavePolicyImages::ByOccasion(vec![vec![0, 1], vec![1, 1]]),
        false,
    );
    let mixed_rep = mixed_single.run().unwrap();
    assert!(mixed_rep.policy_factors.support[0].skipped_identity_exposure_law);
    assert!(!mixed_rep.policy_factors.support[1].skipped_identity_exposure_law);
}

#[test]
fn single_arm_eif_mode_and_wire_validation_errors() {
    let mut base = common::multi_wave::input(2, false, 8);
    base.config.fitting.report_detail = ReportDetail::Eif;
    let eif_in = single_arm_from_paired(base, MultiWavePolicyImages::Shared(vec![1, 1]), false);
    let report = eif_in.run().unwrap();
    assert_eq!(report.policy.unit_d.len(), 8);
    assert!(report.policy.augmented_outcome.is_empty());
    assert!(report.outer_membership.is_empty());
    let raw = serde_json::to_value(&report).unwrap();
    let decoded: MultiWaveSingleArmRunReport = serde_json::from_value(raw.clone()).unwrap();
    assert_eq!(decoded.policy.unit_d, report.policy.unit_d);

    // Reject retain_stage_predictions = true under compact/eif!
    let mut bad_cfg = common::multi_wave::input(2, false, 8);
    bad_cfg.config.fitting.report_detail = ReportDetail::Compact;
    let err = single_arm_from_paired(bad_cfg, MultiWavePolicyImages::Shared(vec![1, 1]), true)
        .run()
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("retain_stage_predictions requires report_detail = full"));

    // Wire validation on full report with stage_predictions: reject missing ID, null on reached, or compact!
    let full_rep = censoring_only_one_wave_input(json!([{"algorithm": "mean"}]), 1.0, true)
        .run()
        .unwrap();
    let full_val = serde_json::to_value(&full_rep).unwrap();

    let mut missing_id = full_val.clone();
    missing_id["stage_predictions"]
        .as_object_mut()
        .unwrap()
        .remove("p00");
    assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(missing_id).is_err());

    let mut null_reached = full_val.clone();
    null_reached["stage_predictions"]["p00"][0] = Value::Null;
    assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(null_reached).is_err());

    let mut compact_with_sp = full_val.clone();
    compact_with_sp["config"]["report_detail"] = json!("compact");
    assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(compact_with_sp).is_err());

    let mut extra_sp = full_val.clone();
    extra_sp["config"]["retain_stage_predictions"] = json!(false);
    assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(extra_sp).is_err());
}

#[test]
fn single_arm_batch_matches_standalone_supports_streaming_and_checkpoint_resume() {
    let base_cont = common::multi_wave::input(2, false, 8);
    let base_bin = common::multi_wave::input(2, true, 8);
    let policy = MultiWavePolicyImages::Shared(vec![1, 1]);

    // Standalone reports
    let mut stand_cont_in = single_arm_from_paired(
        serde_json::from_value(serde_json::to_value(&base_cont).unwrap()).unwrap(),
        policy.clone(),
        true,
    );
    stand_cont_in.config.base.fitting.max_threads = 1;
    let stand_cont = stand_cont_in.run().unwrap();

    let mut stand_bin_in = single_arm_from_paired(
        serde_json::from_value(serde_json::to_value(&base_bin).unwrap()).unwrap(),
        policy.clone(),
        true,
    );
    stand_bin_in.config.base.fitting.max_threads = 1;
    let stand_bin = stand_bin_in.run().unwrap();

    let mut shared_miss = base_cont.cohort.original_missingness.clone();
    let y_miss_cont = shared_miss.remove("Y").unwrap();
    let y_miss_bin = base_bin.cohort.original_missingness["Y"].clone();
    let shared = MultiWaveBatchSharedCohort {
        participant_id: base_cont.cohort.participant_id.clone(),
        cluster_id: base_cont.cohort.cluster_id.clone(),
        baseline_population_weight: base_cont.cohort.baseline_population_weight.clone(),
        exposure_domain: base_cont.cohort.exposure_domain.clone(),
        exposure: base_cont.cohort.exposure.clone(),
        exposure_continuous: None,
        covariates: base_cont.cohort.covariates.clone(),
        history_map: base_cont.cohort.history_map.clone(),
        weight_dependencies: base_cont.cohort.weight_dependencies.clone(),
        observation_masks: base_cont.cohort.observation_masks[..2].to_vec(),
        observation_reason: base_cont.cohort.observation_reason[..1].to_vec(),
        original_missingness: shared_miss,
    };
    let outcomes = vec![
        MultiWaveBatchOutcomeSpec {
            name: "cont".into(),
            outcome_kind: OutcomeKind::Continuous,
            request_risk_ratio: None,
            final_mask: base_cont.cohort.observation_masks[2].clone(),
            final_observation_reason: base_cont.cohort.observation_reason[1].clone(),
            outcome: base_cont.cohort.outcome.clone(),
            outcome_original_missingness: y_miss_cont,
            terminal: None,
            stage_one: None,
            observation_final: None,
        },
        MultiWaveBatchOutcomeSpec {
            name: "bin".into(),
            outcome_kind: OutcomeKind::Binary,
            request_risk_ratio: None,
            final_mask: base_bin.cohort.observation_masks[2].clone(),
            final_observation_reason: base_bin.cohort.observation_reason[1].clone(),
            outcome: base_bin.cohort.outcome.clone(),
            outcome_original_missingness: y_miss_bin,
            terminal: Some(base_bin.config.fitting.terminal.clone()),
            stage_one: None,
            observation_final: None,
        },
    ];

    let batch_in = MultiWaveSingleArmBatchRunInput {
        schema_version: 2,
        shared,
        policy: policy.clone(),
        config: MultiWaveSingleArmRunConfig {
            retain_stage_predictions: true,
            base: MultiWaveRunConfig {
                nesting_depth_limit: base_cont.config.nesting_depth_limit,
                fitting: base_cont.config.fitting.clone(),
            },
        },
        outcomes,
    };

    // Full-detail streaming matches in-memory batch JSON byte-for-byte!
    let tmp_dir = common::Directory::create();
    let tmp = &tmp_dir.0;
    let cp_dir = tmp.join("checkpoints");
    let opts = PipelineOptions {
        checkpoint_dir: Some(cp_dir.clone()),
        ..PipelineOptions::default()
    };
    let in_mem = batch_in.clone().run_with_options(&opts).unwrap();
    assert_eq!(in_mem.estimation_mode, "single_arm");
    assert_eq!(
        serde_json::to_value(&in_mem.outcomes["cont"]).unwrap(),
        serde_json::to_value(&stand_cont).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&in_mem.outcomes["bin"]).unwrap(),
        serde_json::to_value(&stand_bin).unwrap()
    );
    let in_mem_bytes = serde_json::to_vec(&in_mem).unwrap();

    let mut streamed = Vec::new();
    let partial = batch_in
        .clone()
        .run_streaming_to_writer(&opts, &mut streamed)
        .unwrap();
    assert!(!partial);
    assert_eq!(streamed, in_mem_bytes);

    // Toggling retain_stage_predictions against the same checkpoint dir must fail cleanly!
    let mut toggled = batch_in.clone();
    toggled.config.retain_stage_predictions = false;
    assert!(toggled.run_with_options(&opts).is_err());

    // Opening paired batch against single-arm checkpoint dir must fail!
    let paired_conflict = MultiWaveBatchRunInput {
        schema_version: 2,
        shared: batch_in.shared.clone(),
        natural: MultiWavePolicyImages::Shared(vec![0, 1]),
        shift: policy,
        config: batch_in.config.base.clone(),
        outcomes: batch_in.outcomes.clone(),
    };
    assert!(paired_conflict.run_with_options(&opts).is_err());

    // Reject request_risk_ratio on last endpoint BEFORE opening checkpoints!
    let fresh_cp = tmp.join("never-opened");
    let mut bad_rr = batch_in.clone();
    bad_rr.outcomes[1].request_risk_ratio = Some(true);
    let err = bad_rr
        .run_with_options(&PipelineOptions {
            checkpoint_dir: Some(fresh_cp.clone()),
            ..PipelineOptions::default()
        })
        .unwrap_err();
    assert!(err.to_string().contains("request_risk_ratio requires two arms"));
    assert!(!fresh_cp.exists());
}

#[test]
fn single_arm_cli_run_batch_inspect_export_and_malformed_rejections() {
    let tmp_dir = common::Directory::create();
    let tmp = &tmp_dir.0;
    let one_wave = censoring_only_one_wave_input(json!([{"algorithm": "mean"}]), 1.0, true);
    let in_path = tmp.join("one_wave.json");
    let rep_path = tmp.join("report.json");
    let out_dir = tmp.join("tables");
    fs::write(&in_path, serde_json::to_vec(&one_wave).unwrap()).unwrap();

    let run = Command::new(margot_rs_bin())
        .args([
            "run",
            in_path.to_str().unwrap(),
            "--out",
            rep_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stdout)
    );

    // inspect --format text
    let text = Command::new(margot_rs_bin())
        .args(["inspect", rep_path.to_str().unwrap(), "--format", "text"])
        .output()
        .unwrap();
    assert!(text.status.success());
    let text_str = String::from_utf8_lossy(&text.stdout);
    assert!(text_str.contains("Estimation mode: single_arm"));
    assert!(text_str.contains("Policy image:"));
    assert!(!text_str.contains("Ratio:"));

    // inspect --format json --include-eif (strips stage_predictions & keeps policy.unit_d)
    let eif = Command::new(margot_rs_bin())
        .args([
            "inspect",
            rep_path.to_str().unwrap(),
            "--format",
            "json",
            "--include-eif",
        ])
        .output()
        .unwrap();
    assert!(eif.status.success());
    let eif_val: Value = serde_json::from_slice(&eif.stdout).unwrap();
    assert_eq!(eif_val["estimation_mode"], "single_arm");
    assert!(eif_val.get("stage_predictions").is_none());
    assert!(!eif_val["policy"]["unit_d"].as_object().unwrap().is_empty());

    // export CSVs
    let exp = Command::new(margot_rs_bin())
        .args([
            "export",
            rep_path.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(exp.status.success());
    let est_csv = fs::read_to_string(out_dir.join("estimates.csv")).unwrap();
    let sup_csv = fs::read_to_string(out_dir.join("support.csv")).unwrap();
    assert!(est_csv.contains("\npolicy,"));
    assert!(sup_csv.contains("\npolicy,1,"));
    assert!(!est_csv.contains("stage_predictions"));

    // Late `policy` key over stdin works cleanly!
    let mut late_val = serde_json::to_value(&one_wave).unwrap();
    let policy_val = late_val.as_object_mut().unwrap().remove("policy").unwrap();
    let mut raw_late = serde_json::to_string(&late_val).unwrap();
    raw_late.pop(); // remove trailing '}'
    raw_late.push_str(&format!(",\"policy\":{policy_val}}}"));
    let mut child = Command::new(margot_rs_bin())
        .args(["run", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(raw_late.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdin_rep: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(stdin_rep["estimation_mode"], "single_arm");

    // Malformed CLI inputs:
    // 1. v1 input with `policy`
    let v1_policy = json!({"schema_version": 1, "policy": [0, 1]});
    let bad_path = tmp.join("bad.json");
    fs::write(&bad_path, serde_json::to_vec(&v1_policy).unwrap()).unwrap();
    let bad = Command::new(margot_rs_bin())
        .args(["run", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stdout)
        .contains("single-arm estimation requires schema_version 2"));

    // 2. hybrid policy: null alongside natural + shift
    let hybrid = json!({"schema_version": 2, "natural": [0, 1], "shift": [1, 1], "policy": null});
    fs::write(&bad_path, serde_json::to_vec(&hybrid).unwrap()).unwrap();
    let bad = Command::new(margot_rs_bin())
        .args(["run", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stdout).contains("supply either 'policy'"));

    // 3. paired T=1 rejected
    let mut paired_one = serde_json::to_value(&one_wave).unwrap();
    paired_one.as_object_mut().unwrap().remove("policy");
    paired_one["natural"] = json!([0]);
    paired_one["shift"] = json!([0]);
    paired_one["config"]
        .as_object_mut()
        .unwrap()
        .remove("retain_stage_predictions");
    fs::write(&bad_path, serde_json::to_vec(&paired_one).unwrap()).unwrap();
    let bad = Command::new(margot_rs_bin())
        .args(["run", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    // Malformed report_export rejections:
    let rep_val: Value = serde_json::from_slice(&fs::read(&rep_path).unwrap()).unwrap();

    // single-arm report containing `"contrast": null`
    let mut bad_rep = rep_val.clone();
    bad_rep["contrast"] = Value::Null;
    assert!(report_export::summary(&serde_json::to_vec(&bad_rep).unwrap()).is_err());

    // single-arm report with paired learning arm suffix
    let mut bad_learn = rep_val.clone();
    bad_learn["learning"][0]["task"] = json!("outer/0/m1/shift");
    assert!(report_export::summary(&serde_json::to_vec(&bad_learn).unwrap()).is_err());

    // paired report containing `stage_predictions`
    let paired_rep = common::multi_wave::input(2, false, 8).run().unwrap();
    let mut bad_paired = serde_json::to_value(&paired_rep).unwrap();
    bad_paired["stage_predictions"] = json!({});
    assert!(report_export::summary(&serde_json::to_vec(&bad_paired).unwrap()).is_err());

    // paired report containing `estimation_mode: "paired"`
    let mut bad_mode = serde_json::to_value(&paired_rep).unwrap();
    bad_mode["estimation_mode"] = json!("paired");
    assert!(report_export::summary(&serde_json::to_vec(&bad_mode).unwrap()).is_err());

    // paired report with single-arm learning suffix
    let mut bad_paired_learn = serde_json::to_value(&paired_rep).unwrap();
    bad_paired_learn["learning"][0]["task"] = json!("outer/0/m1/policy");
    assert!(report_export::summary(&serde_json::to_vec(&bad_paired_learn).unwrap()).is_err());
}

#[test]
fn single_arm_binary_out_of_range_flagged_in_report_and_inspect() {
    // Construct a 1-wave binary single-arm report and check out-of-range derivation in report_export!
    let mut input = censoring_only_one_wave_input(json!([{"algorithm": "mean"}]), 1.0, false);
    input.config.base.fitting.outcome_kind = OutcomeKind::Binary;
    for y in &mut input.cohort.outcome {
        if y.is_some() {
            *y = Some(1.0);
        }
    }
    let rep = input.run().unwrap();
    let mut val = serde_json::to_value(&rep).unwrap();
    // Simulate finite-sample binary point > 1.0 (retained unprojected per M14)
    val["policy"]["point"] = json!(1.25);
    val["estimate_out_of_range"] = json!(true);
    let summary = report_export::summary(&serde_json::to_vec(&val).unwrap()).unwrap();
    let summary_val = serde_json::to_value(&summary).unwrap();
    assert_eq!(summary_val["estimate_out_of_range"], true);
    let mut text = Vec::new();
    report_export::write_text(&mut text, &summary).unwrap();
    let text_str = String::from_utf8(text).unwrap();
    assert!(text_str.contains("outside [0, 1]"));
}

#[test]
fn single_arm_interval_required_unknown_weights_returns_interval_unavailable() {
    let mut input = censoring_only_one_wave_input(json!([{"algorithm": "mean"}]), 1.0, false);
    input.config.base.fitting.inference = InferenceRequest::IntervalRequired;
    input.config.base.fitting.weight_mechanism = Some(WeightMechanism::Unknown);
    let err = input.run().unwrap_err();
    assert!(matches!(err, margot_engine::EngineError::IntervalUnavailable(_)));
}

#[test]
fn single_arm_wire_and_projection_reject_schema_v1_and_support_stage_predictions() {
    let tmp_dir = common::Directory::create();
    let tmp = &tmp_dir.0;
    let mut one_wave = censoring_only_one_wave_input(json!([{"algorithm": "mean"}]), 1.0, true);
    one_wave.config.base.fitting.record_timings = true;
    let rep = one_wave.run().unwrap();
    let mut rep_val = serde_json::to_value(&rep).unwrap();

    // 1. SingleArmReportWire must reject schema_version = 1.
    let mut bad_v1 = rep_val.clone();
    bad_v1["schema_version"] = json!(1);
    let bad_v1_bytes = serde_json::to_vec(&bad_v1).unwrap();
    assert!(serde_json::from_slice::<MultiWaveSingleArmRunReport>(&bad_v1_bytes).is_err());

    // 2. write_eif_projection_from_reader must reject schema_version = 1 single-arm report.
    let mut out = Vec::new();
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(&bad_v1_bytes),
        &mut out,
    )
    .is_err());

    // 3. Reordered keys putting estimation_mode at the end of a schema-v1 report must also fail.
    let mut reordered_v1 = bad_v1.clone();
    let mode_val = reordered_v1
        .as_object_mut()
        .unwrap()
        .remove("estimation_mode")
        .unwrap();
    let mut raw_reordered = serde_json::to_string(&reordered_v1).unwrap();
    raw_reordered.pop();
    raw_reordered.push_str(&format!(",\"estimation_mode\":{mode_val}}}"));
    let mut out_reordered = Vec::new();
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(raw_reordered.as_bytes()),
        &mut out_reordered,
    )
    .is_err());

    // 4. Invalid estimation_mode must fail projection too.
    let mut bad_mode = rep_val.clone();
    bad_mode["estimation_mode"] = json!("paired");
    let bad_mode_bytes = serde_json::to_vec(&bad_mode).unwrap();
    let mut out_bad = Vec::new();
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(&bad_mode_bytes),
        &mut out_bad,
    )
    .is_err());

    // 5. CLI inspect --format json --include-stage-predictions keeps stage_predictions and
    //    outer_membership while stripping cross_fitted_laws.
    let rep_path = tmp.join("single_stage.json");
    fs::write(&rep_path, serde_json::to_vec(&rep).unwrap()).unwrap();
    let stage_out = Command::new(margot_rs_bin())
        .args([
            "inspect",
            rep_path.to_str().unwrap(),
            "--format",
            "json",
            "--include-stage-predictions",
        ])
        .output()
        .unwrap();
    assert!(
        stage_out.status.success(),
        "inspect --include-stage-predictions failed: {}",
        String::from_utf8_lossy(&stage_out.stdout)
    );
    let stage_val: Value = serde_json::from_slice(&stage_out.stdout).unwrap();
    assert_eq!(stage_val["estimation_mode"], "single_arm");
    assert_eq!(
        stage_val["stage_predictions"].as_object().unwrap().len(),
        rep.stage_predictions.len()
    );
    assert_eq!(
        stage_val["outer_membership"].as_object().unwrap().len(),
        rep.outer_membership.len()
    );
    assert!(stage_val.get("cross_fitted_laws").is_none());

    // 6. skipped_oversized_saves is omitted from timings.csv seconds and grouped under recovery in text.
    rep_val["timings"]["recovered_shared_laws"] = json!(1);
    rep_val["timings"]["recovered_terminal_observation_laws"] = json!(0);
    rep_val["timings"]["recovered_terminal_outcome_laws"] = json!(0);
    rep_val["timings"]["skipped_oversized_saves"] = json!(3);
    let sum = report_export::summary(&serde_json::to_vec(&rep_val).unwrap()).unwrap();
    let export_dir = tmp.join("timings_export");
    report_export::export(&export_dir, true, &sum).unwrap();
    let timings_csv = fs::read_to_string(export_dir.join("timings.csv")).unwrap();
    assert!(
        !timings_csv.contains("skipped_oversized_saves"),
        "counter leaked into timings.csv: {timings_csv}"
    );
    let mut text = Vec::new();
    report_export::write_text(&mut text, &sum).unwrap();
    let text_str = String::from_utf8(text).unwrap();
    let rec_pos = text_str.find("Checkpoint recovery (fits)").unwrap();
    let skip_pos = text_str.find("skipped_oversized_saves: 3").unwrap();
    assert!(skip_pos > rec_pos);

    // 7. S-03: Batch projection rejects a schema-v1 single-arm child outcome inside a v2 batch.
    let mut bad_batch = json!({
        "schema_version": 2,
        "estimation_mode": "single_arm",
        "report_format_version": 2,
        "status": "completed",
        "engine_version": "0.4.1",
        "trim": 1.0,
        "regularisation_status": "untrimmed",
        "regularisation_note": null,
        "waves": 1,
        "shared_laws_digest": "s",
        "exposure_law_digests": ["d"],
        "policy_kind": {"policy": "deterministic_map"},
        "outcomes": {
            "y1": bad_v1
        },
        "batch_timings": null
    });
    let mut bad_batch_out = Vec::new();
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(serde_json::to_vec(&bad_batch).unwrap()),
        &mut bad_batch_out,
    )
    .is_err());

    // 8. S-05: write_projection_from_reader_for_outcome filters batch to one outcome in O(1) RAM.
    bad_batch["outcomes"]["y1"] = rep_val.clone();
    bad_batch["outcomes"]["y2"] = rep_val.clone();
    let mut filtered_out = Vec::new();
    report_export::write_projection_from_reader_for_outcome(
        std::io::Cursor::new(serde_json::to_vec(&bad_batch).unwrap()),
        &mut filtered_out,
        false,
        true,
        Some("y2"),
    )
    .unwrap();
    let filtered_val: Value = serde_json::from_slice(&filtered_out).unwrap();
    let outcomes_obj = filtered_val["outcomes"].as_object().unwrap();
    assert_eq!(outcomes_obj.len(), 1);
    assert!(outcomes_obj.contains_key("y2"));
    assert!(outcomes_obj["y2"].get("stage_predictions").is_some());

    // 9. S-07: Escaped `"single_arm"` in schema-v2 report still succeeds via fallback header decode.
    let escaped_raw = serde_json::to_string(&rep_val)
        .unwrap()
        .replacen("\"single_arm\"", "\"\\u0073ingle_arm\"", 1);
    let mut escaped_out = Vec::new();
    report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(escaped_raw.as_bytes()),
        &mut escaped_out,
    )
    .unwrap();
    let escaped_val: Value = serde_json::from_slice(&escaped_out).unwrap();
    assert_eq!(escaped_val["estimation_mode"], "single_arm");

    // 10. S-03/S-05/S-07: Reject empty/non-object child outcomes in single-arm batch, and
    //     accept outcome names starting with `--` via CLI `--outcome=--dash`.
    let mut empty_child_batch = bad_batch.clone();
    empty_child_batch["outcomes"] = json!({"y1": {}});
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(serde_json::to_vec(&empty_child_batch).unwrap()),
        &mut Vec::new(),
    )
    .is_err());
    let mut nonobj_child_batch = bad_batch.clone();
    nonobj_child_batch["outcomes"] = json!({"y1": 123});
    assert!(report_export::write_eif_projection_from_reader(
        std::io::Cursor::new(serde_json::to_vec(&nonobj_child_batch).unwrap()),
        &mut Vec::new(),
    )
    .is_err());

    let mut dash_batch = bad_batch.clone();
    dash_batch["outcomes"] = json!({"--dash": rep_val.clone(), "other": rep_val.clone()});
    let dash_path = tmp.join("dash_batch.json");
    fs::write(&dash_path, serde_json::to_vec(&dash_batch).unwrap()).unwrap();
    let dash_out = Command::new(margot_rs_bin())
        .args([
            "inspect",
            dash_path.to_str().unwrap(),
            "--format",
            "json",
            "--include-stage-predictions",
            "--outcome=--dash",
        ])
        .output()
        .unwrap();
    assert!(
        dash_out.status.success(),
        "inspect --outcome=--dash failed: {}",
        String::from_utf8_lossy(&dash_out.stdout)
    );
    let dash_val: Value = serde_json::from_slice(&dash_out.stdout).unwrap();
    assert_eq!(dash_val["outcomes"].as_object().unwrap().len(), 1);
    assert!(dash_val["outcomes"].get("--dash").is_some());
}
