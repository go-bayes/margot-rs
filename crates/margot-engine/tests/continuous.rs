#![forbid(unsafe_code)]
use margot_core::OutcomeKind;
use margot_data::*;
use margot_engine::batch::{
    MultiWaveBatchOutcomeSpec, MultiWaveBatchRunInput, MultiWaveBatchSharedCohort,
    MultiWaveSingleArmBatchRunInput,
};
use margot_engine::multi_wave::{
    MultiWavePolicyImages, MultiWaveRunConfig, MultiWaveRunInput, MultiWaveSingleArmRunConfig,
    MultiWaveSingleArmRunInput,
};
use margot_engine::positivity::PositivityInput;
use margot_engine::{PipelineConfig, PipelineOptions};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "margot-continuous-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn synthetic_continuous_cohort(
    n: usize,
    seed: u64,
    clustered: bool,
) -> (MultiWaveCohortColumns, Vec<Option<f64>>, Vec<Option<f64>>) {
    let mut rng = Lcg(seed);
    let mut ids = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut l2 = Vec::with_capacity(n);
    let mut a1 = Vec::with_capacity(n);
    let mut a2 = Vec::with_capacity(n);
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut r1 = vec![true; n];
    let mut r2 = Vec::with_capacity(n);
    let mut r3 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        ids.push(format!("p{i:04}"));
        clusters.push(format!("c{:03}", i / 4));
        let wi = if rng.uniform() < 0.5 { 1.0 } else { 0.0 };
        weights.push(1.0 + wi);
        w.push(Some(wi));
        // Smooth continuous A1 in [0, 1]
        let u1 = rng.uniform();
        let a1_val = (0.1 + 0.8 * u1 + 0.05 * wi).clamp(0.0, 1.0);
        a1.push(Some(a1_val));
        // Guarded shift +0.15 if <= 1.0 else keep
        let s1_val = if a1_val + 0.15 <= 1.0 {
            a1_val + 0.15
        } else {
            a1_val
        };
        s1.push(Some(s1_val));

        let obs2 = rng.uniform() < (0.9 - 0.1 * wi - 0.05 * a1_val);
        r2.push(obs2);
        if obs2 {
            let l2_val = if rng.uniform() < (0.3 + 0.2 * wi + 0.2 * a1_val) {
                1.0
            } else {
                0.0
            };
            l2.push(Some(l2_val));
            let u2 = rng.uniform();
            let a2_val = (0.1 + 0.75 * u2 + 0.1 * l2_val).clamp(0.0, 1.0);
            a2.push(Some(a2_val));
            let delta2 = 0.12 + 0.05 * l2_val;
            let s2_val = if a2_val + delta2 <= 1.0 {
                a2_val + delta2
            } else {
                a2_val
            };
            s2.push(Some(s2_val));
            let obs3 = rng.uniform() < (0.9 - 0.1 * l2_val - 0.05 * a2_val);
            r3.push(obs3);
            if obs3 {
                let noise = (rng.uniform() - 0.5) * 0.4;
                y.push(Some(
                    0.3 * wi + 0.4 * l2_val + a1_val * a1_val + 0.5 * a2_val + noise,
                ));
            } else {
                y.push(None);
            }
        } else {
            l2.push(None);
            a2.push(None);
            s2.push(None);
            r3.push(false);
            y.push(None);
        }
    }
    r1[0] = true;
    let mut covariates = BTreeMap::new();
    covariates.insert(
        "W".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w,
        },
    );
    covariates.insert(
        "L2".into(),
        MultiWaveCovariate {
            available_occasion: 2,
            values: l2,
        },
    );
    let cohort = MultiWaveCohortColumns {
        participant_id: ids,
        cluster_id: clustered.then_some(clusters),
        baseline_population_weight: weights,
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![a1, a2]),
        covariates,
        history_map: vec![vec!["W".into()], vec!["W".into(), "A1".into(), "L2".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![r1, r2, r3],
        original_missingness: BTreeMap::new(),
        observation_reason: Vec::new(),
        outcome: y,
    };
    (cohort, s1, s2)
}

fn binary_config(trim: f64) -> PipelineConfig {
    serde_json::from_value(json!({
        "outer_folds": 2,
        "inner_folds": 2,
        "root_seed": 42,
        "trim": trim,
        "combiner": "simplex",
        "exposure": [
            {"algorithm": "mean"},
            {"algorithm": "logistic", "controls": {"penalty": 0.1, "tolerance": 1e-6, "max_iterations": 200, "standardize": true}},
            {"algorithm": {"hist_gbm": {"n_rounds": 15, "learning_rate": 0.1, "max_depth": 3, "max_bins": 32, "l2_leaf": 0.1, "min_child_weight": 0.01, "min_split_gain": 0.0}}}
        ],
        "observation": [
            {"algorithm": "mean"},
            {"algorithm": "logistic", "controls": {"penalty": 0.1, "tolerance": 1e-6, "max_iterations": 200, "standardize": true}}
        ],
        "terminal": [
            {"algorithm": "mean"},
            {"algorithm": "ridge"}
        ],
        "stage_one": [
            {"algorithm": "mean"},
            {"algorithm": "ridge"}
        ],
        "outcome_kind": "continuous",
        "weight_mechanism": "known_baseline_rule",
        "inference": "interval_required",
        "max_threads": 2,
        "report_detail": "compact"
    }))
    .unwrap()
}

#[test]
fn paired_exposure_view_preserves_cluster_and_copy_fold_isolation() {
    let (cols, s1, _s2) = synthetic_continuous_cohort(80, 101, true);
    let cohort = MultiWaveCohort::new(cols).unwrap();
    assert!(cohort.is_continuous());
    let folds = cohort.assign_folds(4, 7).unwrap();
    let part = folds.partition(0).unwrap();

    let train = part.paired_exposure_training(0, &s1).unwrap();
    let score = part.paired_exposure_scoring(0, &s1).unwrap();
    assert!(train.is_paired_exposure());
    assert_eq!(train.predictors().len(), train.response().len());
    assert_eq!(train.predictors().len(), train.weights().len());
    let half = train.predictors().len() / 2;
    assert!(train.response()[..half].iter().all(|&v| v == 0.0));
    assert!(train.response()[half..].iter().all(|&v| v == 1.0));
    // Equal weights on both copies of every participant.
    assert_eq!(&train.weights()[..half], &train.weights()[half..]);

    // Original participant IDs and clusters must be strictly disjoint between train and validation.
    let strip = |id: &str| id.split_once(':').unwrap().1.to_owned();
    let train_orig: BTreeSet<_> = train.predictors().row_ids().map(strip).collect();
    let score_orig: BTreeSet<_> = score.predictors().row_ids().map(strip).collect();
    assert!(train_orig.is_disjoint(&score_orig));
    // Every train participant appears as BOTH copy 0 and copy 1.
    let train_c0: BTreeSet<_> = (0..half)
        .map(|i| strip(train.predictors().row_id(i).unwrap()))
        .collect();
    let train_c1: BTreeSet<_> = (half..2 * half)
        .map(|i| strip(train.predictors().row_id(i).unwrap()))
        .collect();
    assert_eq!(train_c0, train_c1);

    // Checked FitRequest accepts Binary on paired continuous exposure view, rejects Categorical.
    let x = margot_learners::DesignMatrix::from_view(train.predictors()).unwrap();
    assert!(margot_learners::FitRequest::from_training(
        "g1",
        &margot_learners::ResponseKind::Binary,
        &x,
        &train,
    )
    .is_ok());
    assert!(margot_learners::FitRequest::from_training(
        "g1",
        &margot_learners::ResponseKind::Categorical(vec![0, 1]),
        &x,
        &train,
    )
    .is_err());
}

#[test]
fn continuous_paired_single_arm_parity_and_compact_reports() {
    let (cols, s1, s2) = synthetic_continuous_cohort(160, 202, false);
    let shift_policy = MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
        values: vec![Some(s1), Some(s2)],
        structural_zero: None,
        allow_singular_shift: false,
        label: Some("guarded_shift".into()),
    });
    let natural_policy = MultiWavePolicyImages::Tagged(PolicyInput::Natural);
    let cfg = MultiWaveRunConfig {
        nesting_depth_limit: Some(1),
        fitting: binary_config(1.0),
    };

    let paired = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: natural_policy.clone(),
        shift: shift_policy.clone(),
        config: cfg.clone(),
    }
    .run()
    .unwrap();
    assert!(paired.domain.is_empty());
    assert!(paired.shift.point.is_finite());
    assert!(paired.contrast.standard_error.is_some());
    assert!(paired.contrast.point > 0.0);

    // Compact reports must never echo participant shift vectors.
    let paired_json = serde_json::to_string(&paired).unwrap();
    assert!(!paired_json.contains("\"values\""));
    let roundtrip: margot_engine::multi_wave::MultiWaveRunReport =
        serde_json::from_str(&paired_json).unwrap();
    assert_eq!(
        roundtrip.contrast.point.to_bits(),
        paired.contrast.point.to_bits()
    );

    // Single-arm shift and natural must match paired arms bit-for-bit.
    let single_shift = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        policy: shift_policy,
        config: MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: cfg.clone(),
        },
    }
    .run()
    .unwrap();
    assert_eq!(
        single_shift.policy.point.to_bits(),
        paired.shift.point.to_bits()
    );
    assert_eq!(
        single_shift.policy.standard_error.map(f64::to_bits),
        paired.shift.standard_error.map(f64::to_bits)
    );

    let single_nat = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols,
        policy: natural_policy,
        config: MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: cfg,
        },
    }
    .run()
    .unwrap();
    assert_eq!(
        single_nat.policy.point.to_bits(),
        paired.natural.point.to_bits()
    );
    assert!(single_nat
        .policy_factors
        .support
        .iter()
        .all(|s| s.skipped_identity_exposure_law));

    // Export & inspect work cleanly on continuous reports.
    let summary = margot_engine::report_export::summary(paired_json.as_bytes()).unwrap();
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    assert!(!text.is_empty());
}

#[test]
fn singular_clamp_refused_by_default_while_occupied_atom_passes() {
    let n = 200;
    let mut rng = Lcg(303);
    let ids: Vec<_> = (0..n).map(|i| format!("p{i:04}")).collect();
    let w: Vec<_> = (0..n).map(|i| Some((i % 2) as f64)).collect();
    let a_atomless: Vec<_> = (0..n).map(|_| Some(rng.uniform())).collect();
    let clamp_atomless: Vec<_> = a_atomless
        .iter()
        .map(|a| a.map(|v| (v + 0.25).min(1.0)))
        .collect();
    let y: Vec<_> = a_atomless
        .iter()
        .map(|a| a.map(|v| 1.0 + 2.0 * v))
        .collect();
    let mut covariates = BTreeMap::new();
    covariates.insert(
        "W".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w.clone(),
        },
    );
    let atomless_cohort = MultiWaveCohortColumns {
        participant_id: ids.clone(),
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![a_atomless.clone()]),
        covariates: covariates.clone(),
        history_map: vec![vec!["W".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![vec![true; n], vec![true; n]],
        original_missingness: BTreeMap::new(),
        observation_reason: Vec::new(),
        outcome: y.clone(),
    };
    let cfg = MultiWaveSingleArmRunConfig {
        retain_stage_predictions: false,
        base: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: binary_config(1.0),
        },
    };
    // Refused by default on atomless hard clamp!
    let refused = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: atomless_cohort.clone(),
        policy: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(clamp_atomless.clone())],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("singular_clamp".into()),
        }),
        config: cfg.clone(),
    }
    .run();
    assert!(refused.is_err());

    // Explicit override succeeds and is recorded.
    let overridden = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: atomless_cohort,
        policy: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(clamp_atomless)],
            structural_zero: None,
            allow_singular_shift: true,
            label: Some("singular_clamp".into()),
        }),
        config: cfg.clone(),
    }
    .run()
    .unwrap();
    assert!(overridden.policy.point.is_finite());

    // Occupied natural atom (10% mass at 1.0, 90% uniform on [0, 1)): clamp +0.2 passes audit!
    let a_occupied: Vec<_> = (0..n)
        .map(|i| {
            if i < n / 10 {
                Some(1.0)
            } else {
                Some(rng.uniform() * 0.99)
            }
        })
        .collect();
    let clamp_occupied: Vec<_> = a_occupied
        .iter()
        .map(|a| a.map(|v| (v + 0.2).min(1.0)))
        .collect();
    let y_occ: Vec<_> = a_occupied
        .iter()
        .map(|a| a.map(|v| 1.0 + 2.0 * v))
        .collect();
    let occupied_cohort = MultiWaveCohortColumns {
        participant_id: ids,
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![a_occupied]),
        covariates,
        history_map: vec![vec!["W".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![vec![true; n], vec![true; n]],
        original_missingness: BTreeMap::new(),
        observation_reason: Vec::new(),
        outcome: y_occ,
    };
    let ok = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: occupied_cohort,
        policy: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(clamp_occupied)],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("occupied_clamp".into()),
        }),
        config: cfg,
    }
    .run()
    .unwrap();
    assert!(ok.policy.point.is_finite());
}

#[test]
fn continuous_structural_zero_and_saturation_semantics() {
    let observed = vec![vec![Some(0.1), Some(0.5), Some(0.8), Some(0.9)]];
    let masks = vec![vec![true; 4]];
    let weights = vec![1.0; 4];
    let canon = vec![0, 1, 2, 3];
    let policy = ContinuousPolicy::resolve(
        &observed,
        &masks,
        &weights,
        &canon,
        &PolicyInput::ShiftedExposure {
            values: vec![Some(vec![Some(0.4), Some(0.5), Some(0.8), Some(0.9)])],
            structural_zero: Some(vec![Some(vec![true, false, false, false])]),
            allow_singular_shift: true,
            label: None,
        },
    )
    .unwrap();
    let wave = &policy.waves()[0];
    // Structural zero overrides even a nonzero classifier probability.
    let r0 = wave.ratio(0, 0.7).unwrap();
    assert_eq!(r0.state(), PolicyRatioState::PolicyZero);
    assert_eq!(r0.value(), 0.0);
    // p = 0.0 -> EstimatedZero.
    let rz = wave.ratio(1, 0.0).unwrap();
    assert_eq!(rz.state(), PolicyRatioState::EstimatedZero);
    assert_eq!(rz.value(), 0.0);
    // Interior p = 0.75 -> odds = 3.0.
    let rp = wave.ratio(1, 0.75).unwrap();
    assert_eq!(rp.state(), PolicyRatioState::Positive);
    assert!((rp.value() - 3.0).abs() < 1e-14);
    // Saturation p = 1.0 -> ZeroDenominator and fails closed in ratio().
    let sat = wave.diagnostic_ratio(1, 1.0);
    assert_eq!(sat.state(), PolicyRatioState::ZeroDenominator);
    assert!(sat.observed_mass_zero());
    assert!(wave.ratio(1, 1.0).is_err());
}

#[test]
fn continuous_positivity_warms_law_store_and_batch_reorders_rows() {
    let (cols, s1, s2) = synthetic_continuous_cohort(160, 404, false);
    let law_dir = temp_dir("warm-store");
    let opts = PipelineOptions {
        law_store_dir: Some(law_dir.clone()),
        ..Default::default()
    };

    // 1. Run outcome-free positivity audit to populate law_store_dir.
    let pos_req = json!({
        "schema_version": 1,
        "cohort": {
            "participant_id": cols.participant_id,
            "cluster_id": cols.cluster_id,
            "baseline_population_weight": cols.baseline_population_weight,
            "exposure_continuous": cols.exposure_continuous,
            "covariates": cols.covariates,
            "history_map": cols.history_map,
            "weight_dependencies": cols.weight_dependencies,
            "observation_masks": {
                "kind": "explicit",
                "masks": [&cols.observation_masks[0], &cols.observation_masks[1]]
            }
        },
        "policies": {
            "guarded": {
                "kind": "shifted_exposure",
                "values": [s1, s2],
                "label": "guarded"
            },
            "natural": {
                "kind": "natural"
            }
        },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "exposure": [
                {"algorithm": "mean"},
                {"algorithm": "logistic", "controls": {"penalty": 0.1, "tolerance": 1e-6, "max_iterations": 200, "standardize": true}},
                {"algorithm": {"hist_gbm": {"n_rounds": 15, "learning_rate": 0.1, "max_depth": 3, "max_bins": 32, "l2_leaf": 0.1, "min_child_weight": 0.01, "min_split_gain": 0.0}}}
            ],
            "observation": [
                {"algorithm": "mean"},
                {"algorithm": "logistic", "controls": {"penalty": 0.1, "tolerance": 1e-6, "max_iterations": 200, "standardize": true}}
            ],
            "trim": 0.95,
            "max_threads": 2,
            "record_timings": true,
            "report_detail": "compact"
        }
    });
    let pos_in: PositivityInput = serde_json::from_value(pos_req).unwrap();
    let pos_rep = pos_in.run_with_options(&opts).unwrap();
    assert_eq!(pos_rep.exposure_type, Some("continuous"));
    assert!(pos_rep.policies["guarded"].blocking_reasons.is_empty());
    assert!(pos_rep.policies["guarded"].occasions[0]
        .weighted_mean_ratio
        .is_some_and(|m| (0.5..=1.5).contains(&m)));
    let pos_bytes = serde_json::to_vec(&pos_rep).unwrap();
    let pos_summary = margot_engine::report_export::summary(&pos_bytes).unwrap();
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &pos_summary).unwrap();
    assert!(!text.is_empty());

    // 2. Run estimation with same law_store_dir — must recover outer exposure + q1 laws!
    let mut cfg_warm = binary_config(1.0);
    cfg_warm.record_timings = true;
    let warm = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(s1.clone()), Some(s2.clone())],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("guarded".into()),
        }),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(1),
            fitting: cfg_warm.clone(),
        },
    }
    .run_with_options(&opts)
    .unwrap();
    let rec = warm
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    // 2 outer folds × (g1 + g2 + q1) = 6 shared laws recovered directly from positivity!
    assert_eq!(rec.recovered_shared_laws, 6);

    // Cold run must match warm run bit-for-bit.
    let cold = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(s1.clone()), Some(s2.clone())],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("guarded".into()),
        }),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(1),
            fitting: cfg_warm.clone(),
        },
    }
    .run()
    .unwrap();
    assert_eq!(warm.contrast.point.to_bits(), cold.contrast.point.to_bits());

    // 3. Batch run with reversed participant row order must match canonical order bit-for-bit!
    let n = cols.participant_id.len();
    let rev: Vec<usize> = (0..n).rev().collect();
    let perm_vec = |v: &[Option<f64>]| rev.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let shared_canon = MultiWaveBatchSharedCohort {
        participant_id: cols.participant_id.clone(),
        cluster_id: cols.cluster_id.clone(),
        baseline_population_weight: cols.baseline_population_weight.clone(),
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: cols.exposure_continuous.clone(),
        covariates: cols.covariates.clone(),
        history_map: cols.history_map.clone(),
        weight_dependencies: cols.weight_dependencies.clone(),
        observation_masks: cols.observation_masks[..2].to_vec(),
        observation_reason: Vec::new(),
        original_missingness: BTreeMap::new(),
    };
    let mut shared_rev = shared_canon.clone();
    shared_rev.participant_id = rev
        .iter()
        .map(|&i| cols.participant_id[i].clone())
        .collect();
    shared_rev.baseline_population_weight = rev
        .iter()
        .map(|&i| cols.baseline_population_weight[i])
        .collect();
    shared_rev.exposure_continuous = Some(
        cols.exposure_continuous
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| perm_vec(c))
            .collect(),
    );
    for col in shared_rev.covariates.values_mut() {
        col.values = perm_vec(&col.values);
    }
    shared_rev.observation_masks = shared_canon
        .observation_masks
        .iter()
        .map(|m| rev.iter().map(|&i| m[i]).collect())
        .collect();

    let y_bin: Vec<Option<f64>> = cols
        .outcome
        .iter()
        .map(|v| v.map(|x| if x > 1.0 { 1.0 } else { 0.0 }))
        .collect();
    let outcomes_canon = vec![
        MultiWaveBatchOutcomeSpec {
            name: "y_cont".into(),
            outcome_kind: OutcomeKind::Continuous,
            request_risk_ratio: None,
            final_mask: cols.observation_masks[2].clone(),
            final_observation_reason: Vec::new(),
            outcome: cols.outcome.clone(),
            outcome_original_missingness: Vec::new(),
            terminal: None,
            stage_one: None,
            observation_final: None,
        },
        MultiWaveBatchOutcomeSpec {
            name: "y_bin".into(),
            outcome_kind: OutcomeKind::Binary,
            request_risk_ratio: None,
            final_mask: cols.observation_masks[2].clone(),
            final_observation_reason: Vec::new(),
            outcome: y_bin.clone(),
            outcome_original_missingness: Vec::new(),
            terminal: Some(vec![
                serde_json::from_value(json!({"algorithm": "mean"})).unwrap(),
                serde_json::from_value(json!({"algorithm": "logistic"})).unwrap(),
            ]),
            stage_one: None,
            observation_final: None,
        },
    ];
    let outcomes_rev = vec![
        MultiWaveBatchOutcomeSpec {
            final_mask: rev.iter().map(|&i| cols.observation_masks[2][i]).collect(),
            outcome: perm_vec(&cols.outcome),
            ..outcomes_canon[0].clone()
        },
        MultiWaveBatchOutcomeSpec {
            final_mask: rev.iter().map(|&i| cols.observation_masks[2][i]).collect(),
            outcome: perm_vec(&y_bin),
            ..outcomes_canon[1].clone()
        },
    ];

    let batch_canon = MultiWaveBatchRunInput {
        schema_version: 2,
        shared: shared_canon.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(s1.clone()), Some(s2.clone())],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("guarded".into()),
        }),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(1),
            fitting: cfg_warm.clone(),
        },
        outcomes: outcomes_canon.clone(),
    }
    .run()
    .unwrap();

    let batch_rev = MultiWaveBatchRunInput {
        schema_version: 2,
        shared: shared_rev,
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(perm_vec(&s1)), Some(perm_vec(&s2))],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("guarded".into()),
        }),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(1),
            fitting: cfg_warm.clone(),
        },
        outcomes: outcomes_rev,
    }
    .run()
    .unwrap();

    assert_eq!(
        batch_canon.outcomes["y_cont"].contrast.point.to_bits(),
        batch_rev.outcomes["y_cont"].contrast.point.to_bits()
    );
    assert_eq!(
        batch_canon.outcomes["y_bin"].contrast.point.to_bits(),
        batch_rev.outcomes["y_bin"].contrast.point.to_bits()
    );
    assert_eq!(
        batch_canon.outcomes["y_cont"].contrast.point.to_bits(),
        cold.contrast.point.to_bits()
    );

    // Single-arm batch also succeeds and matches paired shift arm.
    let single_batch = MultiWaveSingleArmBatchRunInput {
        schema_version: 2,
        shared: shared_canon,
        policy: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(s1), Some(s2)],
            structural_zero: None,
            allow_singular_shift: false,
            label: Some("guarded".into()),
        }),
        config: MultiWaveSingleArmRunConfig {
            retain_stage_predictions: false,
            base: MultiWaveRunConfig {
                nesting_depth_limit: Some(1),
                fitting: cfg_warm,
            },
        },
        outcomes: outcomes_canon,
    }
    .run()
    .unwrap();
    assert_eq!(
        single_batch.outcomes["y_cont"].policy.point.to_bits(),
        batch_canon.outcomes["y_cont"].shift.point.to_bits()
    );

    // Categorical exposure learner must be rejected on continuous cohort.
    let mut bad_cfg = binary_config(1.0);
    bad_cfg.exposure =
        vec![serde_json::from_value(json!({"algorithm": "proportional_odds"})).unwrap()];
    let bad = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols,
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(vec![Some(0.5); n]), None],
            structural_zero: None,
            allow_singular_shift: true,
            label: None,
        }),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(1),
            fitting: bad_cfg,
        },
    }
    .run();
    assert!(bad.is_err());

    let _ = std::fs::remove_dir_all(&law_dir);
}

#[test]
fn continuous_positivity_reports_singular_shift_blocking_reason() {
    let n = 100;
    let mut rng = Lcg(505);
    let ids: Vec<_> = (0..n).map(|i| format!("p{i:04}")).collect();
    let w: Vec<_> = (0..n).map(|i| Some((i % 2) as f64)).collect();
    let a: Vec<_> = (0..n).map(|_| Some(rng.uniform())).collect();
    let clamped: Vec<_> = a.iter().map(|v| v.map(|x| (x + 0.3).min(1.0))).collect();
    let req: Value = json!({
        "schema_version": 1,
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": vec![1.0; n],
            "exposure_continuous": [a],
            "covariates": {"W": {"available_occasion": 1, "values": w}},
            "history_map": [["W"]],
            "weight_dependencies": ["W"],
            "observation_masks": {"kind": "complete"}
        },
        "policies": {
            "hard_clamp": {
                "kind": "shifted_exposure",
                "values": [clamped],
                "label": "hard_clamp"
            }
        },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "exposure": [
                {"algorithm": "mean"},
                {"algorithm": "logistic"}
            ],
            "observation": null,
            "trim": 0.95,
            "max_threads": 1,
            "report_detail": "compact"
        }
    });
    let rep = serde_json::from_value::<PositivityInput>(req)
        .unwrap()
        .run()
        .unwrap();
    assert!(rep.policies["hard_clamp"]
        .blocking_reasons
        .contains(&"singular_shift_mass"));
}

#[test]
fn continuous_review_regressions_api_guards_permutation_and_structural_zero_digest() {
    use margot_data::{
        ContinuousPolicy, ExposureCohort, ExposureCohortColumns, ObservationMasks, Role,
    };

    // 1. Small-sample unoccupied clamp (4 of 20 equally weighted rows -> 1.0) is flagged as singular,
    //    and reversing input row order leaves singular_shift_fraction bit-for-bit identical.
    let n = 20usize;
    let ids: Vec<String> = (0..n).map(|i| format!("p{i:03}")).collect();
    let obs: Vec<Option<f64>> = (0..n).map(|i| Some(0.02 + 0.045 * i as f64)).collect();
    let shifted: Vec<Option<f64>> = obs
        .iter()
        .map(|v| v.map(|x| if x >= 0.72 { 1.0 } else { x }))
        .collect();
    let weights: Vec<f64> = vec![1.0; n];
    let make_cohort = |rev: bool| {
        let mut p_ids = ids.clone();
        let mut p_obs = obs.clone();
        let mut p_w = weights.clone();
        let mut p_sh = shifted.clone();
        if rev {
            p_ids.reverse();
            p_obs.reverse();
            p_w.reverse();
            p_sh.reverse();
        }
        let cols = ExposureCohortColumns {
            participant_id: p_ids,
            cluster_id: None,
            baseline_population_weight: p_w,
            exposure: Vec::new(),
            exposure_continuous: Some(vec![p_obs]),
            exposure_domain: Vec::new(),
            covariates: BTreeMap::new(),
            history_map: vec![Vec::new()],
            weight_dependencies: Vec::new(),
            observation_masks: ObservationMasks::Complete,
            observation_reason: Vec::new(),
            original_missingness: BTreeMap::new(),
            final_mask: None,
            final_observation_reason: None,
        };
        let cohort = ExposureCohort::new(cols).unwrap();
        let pol = cohort
            .resolve_continuous_policy(&PolicyInput::ShiftedExposure {
                values: vec![Some(p_sh)],
                structural_zero: None,
                allow_singular_shift: false,
                label: None,
            })
            .unwrap();
        (cohort, pol)
    };
    let (cohort_fwd, pol_fwd) = make_cohort(false);
    let (_cohort_rev, pol_rev) = make_cohort(true);
    assert!(pol_fwd.has_singular_shift());
    assert_eq!(
        pol_fwd.waves()[0].audit().singular_shift_fraction.to_bits(),
        pol_rev.waves()[0].audit().singular_shift_fraction.to_bits()
    );

    // 1b. Boundary-weight permutation invariance (5 shifted w=1, 1 unchanged w=90, 50 unchanged w=0.1).
    let n_b = 56usize;
    let ids_b: Vec<String> = (0..n_b).map(|i| format!("b{i:03}")).collect();
    let obs_b: Vec<Option<f64>> = (0..n_b).map(|i| Some(0.01 * (i as f64 + 1.0))).collect();
    let sh_b: Vec<Option<f64>> = obs_b
        .iter()
        .enumerate()
        .map(|(i, v)| v.map(|x| if i < 5 { 1.0 } else { x }))
        .collect();
    let w_b: Vec<f64> = (0..n_b)
        .map(|i| {
            if i < 5 {
                1.0
            } else if i == 5 {
                90.0
            } else {
                0.1
            }
        })
        .collect();
    let resolve_b = |rev: bool| {
        let mut p_ids = ids_b.clone();
        let mut p_obs = obs_b.clone();
        let mut p_w = w_b.clone();
        let mut p_sh = sh_b.clone();
        if rev {
            p_ids.reverse();
            p_obs.reverse();
            p_w.reverse();
            p_sh.reverse();
        }
        let cohort = ExposureCohort::new(ExposureCohortColumns {
            participant_id: p_ids,
            cluster_id: None,
            baseline_population_weight: p_w,
            exposure: Vec::new(),
            exposure_continuous: Some(vec![p_obs]),
            exposure_domain: Vec::new(),
            covariates: BTreeMap::new(),
            history_map: vec![Vec::new()],
            weight_dependencies: Vec::new(),
            observation_masks: ObservationMasks::Complete,
            observation_reason: Vec::new(),
            original_missingness: BTreeMap::new(),
            final_mask: None,
            final_observation_reason: None,
        })
        .unwrap();
        cohort
            .resolve_continuous_policy(&PolicyInput::ShiftedExposure {
                values: vec![Some(p_sh)],
                structural_zero: None,
                allow_singular_shift: false,
                label: None,
            })
            .unwrap()
    };
    let pb_fwd = resolve_b(false);
    let pb_rev = resolve_b(true);
    assert_eq!(
        pb_fwd.waves()[0].audit().singular_shift_fraction.to_bits(),
        pb_rev.waves()[0].audit().singular_shift_fraction.to_bits()
    );
    assert_eq!(pb_fwd.has_singular_shift(), pb_rev.has_singular_shift());

    // 2. Ordinary discrete Role::Exposure training returns DataError instead of panicking.
    let folds = cohort_fwd.assign_folds(2, 42).unwrap();
    let part = folds.partition(0).unwrap();
    let err = part
        .training(Role::Exposure(0))
        .err()
        .expect("continuous Role::Exposure must return DataError");
    assert!(err.to_string().contains("paired density-ratio views"));

    // 3. Two policies differing only in structural_zero mask share wave_digests but differ in structural_zero_digests.
    let sz_a: Vec<bool> = (0..n).map(|i| i < 3).collect();
    let sz_b: Vec<bool> = (0..n).map(|i| i < 5).collect();
    let pa: ContinuousPolicy = cohort_fwd
        .resolve_continuous_policy(&PolicyInput::ShiftedExposure {
            values: vec![Some(shifted.clone())],
            structural_zero: Some(vec![Some(sz_a)]),
            allow_singular_shift: true,
            label: None,
        })
        .unwrap();
    let pb: ContinuousPolicy = cohort_fwd
        .resolve_continuous_policy(&PolicyInput::ShiftedExposure {
            values: vec![Some(shifted)],
            structural_zero: Some(vec![Some(sz_b)]),
            allow_singular_shift: true,
            label: None,
        })
        .unwrap();
    assert_eq!(pa.waves()[0].digest(), pb.waves()[0].digest());
    assert_ne!(
        pa.waves()[0].structural_zero_digest(),
        pb.waves()[0].structural_zero_digest()
    );
    assert_ne!(pa.to_report(), pb.to_report());
}

#[test]
fn continuous_estimation_rejects_empty_cumulative_positive_policy_support() {
    let n = 120usize;
    let mut rng = Lcg(909);
    let ids: Vec<String> = (0..n).map(|i| format!("z{i:04}")).collect();
    let w: Vec<Option<f64>> = (0..n).map(|i| Some((i % 2) as f64)).collect();
    // First half has structural zero at wave 1; second half has structural zero at wave 2.
    // Every wave has 60 supported rows, but ZERO rows have positive cumulative policy support.
    let a1: Vec<Option<f64>> = (0..n)
        .map(|i| {
            Some(if i < n / 2 {
                0.1 + 0.2 * rng.uniform()
            } else {
                0.5
            })
        })
        .collect();
    let a2: Vec<Option<f64>> = (0..n)
        .map(|i| {
            Some(if i >= n / 2 {
                0.1 + 0.2 * rng.uniform()
            } else {
                0.5
            })
        })
        .collect();
    let sh1: Vec<Option<f64>> = a1.iter().map(|v| v.map(|x| x.max(0.5))).collect();
    let sh2: Vec<Option<f64>> = a2.iter().map(|v| v.map(|x| x.max(0.5))).collect();
    let sz1: Vec<bool> = a1.iter().map(|v| v.unwrap() < 0.5).collect();
    let sz2: Vec<bool> = a2.iter().map(|v| v.unwrap() < 0.5).collect();
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| {
            Some(1.0 + 0.4 * a1[i].unwrap() + 0.3 * a2[i].unwrap() + 0.1 * (rng.uniform() - 0.5))
        })
        .collect();
    let mut covariates = BTreeMap::new();
    covariates.insert(
        "W".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w,
        },
    );
    let cols = MultiWaveCohortColumns {
        participant_id: ids,
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure: Vec::new(),
        exposure_continuous: Some(vec![a1, a2]),
        exposure_domain: Vec::new(),
        covariates,
        history_map: vec![vec!["W".into()], vec!["W".into(), "A1".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![vec![true; n]; 3],
        observation_reason: Vec::new(),
        outcome: y,
        original_missingness: BTreeMap::new(),
    };
    let err = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols,
        policy: MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(sh1), Some(sh2)],
            structural_zero: Some(vec![Some(sz1), Some(sz2)]),
            allow_singular_shift: true,
            label: Some("disjoint_threshold".into()),
        }),
        config: MultiWaveSingleArmRunConfig {
            base: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: binary_config(1.0),
            },
            retain_stage_predictions: false,
        },
    }
    .run()
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("empty cumulative positive policy support"),
        "unexpected error: {err}"
    );
}

#[test]
fn stage_one_shift_and_single_arm_law_store_recovery_and_invalidation() {
    let (cols, s1, s2) = synthetic_continuous_cohort(120, 9101, false);
    let law_dir = temp_dir("stage1-shift-cache");
    let opts = PipelineOptions {
        law_store_dir: Some(law_dir.clone()),
        ..Default::default()
    };
    let mut cfg = binary_config(1.0);
    cfg.record_timings = true;
    let shift_a = MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
        values: vec![Some(s1.clone()), Some(s2.clone())],
        structural_zero: None,
        allow_singular_shift: false,
        label: Some("shift_a".into()),
    });

    // 1. Cold paired run populates natural and shifted stage-one laws.
    let cold_paired = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_a.clone(),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg.clone(),
        },
    }
    .run_with_options(&opts)
    .unwrap();
    let rec_cold = cold_paired
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_cold.recovered_natural_stage_one_laws, 0);
    assert_eq!(rec_cold.recovered_shift_stage_one_laws, 0);

    // 2. Warm paired repeat recovers both natural and shifted stage-one laws bit-identically.
    let warm_paired = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_a.clone(),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg.clone(),
        },
    }
    .run_with_options(&opts)
    .unwrap();
    let rec_warm = warm_paired
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_warm.recovered_natural_stage_one_laws, 2);
    assert_eq!(rec_warm.recovered_shift_stage_one_laws, 2);
    assert_eq!(
        warm_paired.natural.point.to_bits(),
        cold_paired.natural.point.to_bits()
    );
    assert_eq!(
        warm_paired.shift.point.to_bits(),
        cold_paired.shift.point.to_bits()
    );
    assert_eq!(
        warm_paired.contrast.point.to_bits(),
        cold_paired.contrast.point.to_bits()
    );

    // 3. Changing wave-1 shift (same wave-2 shift) must miss m1/shift and match cold bit-for-bit.
    let s1_alt: Vec<Option<f64>> = s1
        .iter()
        .map(|v| v.map(|x| if x + 0.05 <= 0.90 { x + 0.05 } else { x }))
        .collect();
    let shift_b = MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
        values: vec![Some(s1_alt), Some(s2.clone())],
        structural_zero: None,
        allow_singular_shift: false,
        label: Some("shift_b".into()),
    });
    let warm_alt = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_b.clone(),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg.clone(),
        },
    }
    .run_with_options(&opts)
    .unwrap();
    let rec_alt = warm_alt
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_alt.recovered_natural_stage_one_laws, 2);
    assert_eq!(rec_alt.recovered_shift_stage_one_laws, 0);
    let cold_alt = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_b,
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg.clone(),
        },
    }
    .run()
    .unwrap();
    assert_eq!(
        warm_alt.shift.point.to_bits(),
        cold_alt.shift.point.to_bits()
    );

    // 4. Changing trim alters stage-one targets, so m1/shift must miss and match cold bit-for-bit.
    let mut cfg_trim = binary_config(0.80);
    cfg_trim.record_timings = true;
    let warm_trim = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_a.clone(),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg_trim.clone(),
        },
    }
    .run_with_options(&opts)
    .unwrap();
    let rec_trim = warm_trim
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_trim.recovered_shift_stage_one_laws, 0);
    let cold_trim = MultiWaveRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        natural: MultiWavePolicyImages::Tagged(PolicyInput::Natural),
        shift: shift_a.clone(),
        config: MultiWaveRunConfig {
            nesting_depth_limit: Some(0),
            fitting: cfg_trim,
        },
    }
    .run()
    .unwrap();
    assert_eq!(
        warm_trim.shift.point.to_bits(),
        cold_trim.shift.point.to_bits()
    );

    // 5. Single-arm continuous warm repeat recovers shifted stage-one laws and matches truly cold run.
    let sa_dir = temp_dir("stage1-single-arm");
    let sa_opts = PipelineOptions {
        law_store_dir: Some(sa_dir.clone()),
        ..Default::default()
    };
    let single_cold_nostore = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        policy: shift_a.clone(),
        config: MultiWaveSingleArmRunConfig {
            base: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: cfg.clone(),
            },
            retain_stage_predictions: false,
        },
    }
    .run()
    .unwrap();
    let single_populate = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols.clone(),
        policy: shift_a.clone(),
        config: MultiWaveSingleArmRunConfig {
            base: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: cfg.clone(),
            },
            retain_stage_predictions: false,
        },
    }
    .run_with_options(&sa_opts)
    .unwrap();
    assert_eq!(
        single_populate
            .timings
            .as_ref()
            .and_then(|t| t.law_recovery.as_ref())
            .unwrap()
            .recovered_shift_stage_one_laws,
        0
    );
    let single_warm = MultiWaveSingleArmRunInput {
        schema_version: 2,
        cohort: cols,
        policy: shift_a,
        config: MultiWaveSingleArmRunConfig {
            base: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: cfg,
            },
            retain_stage_predictions: false,
        },
    }
    .run_with_options(&sa_opts)
    .unwrap();
    let rec_single = single_warm
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_single.recovered_shift_stage_one_laws, 2);
    assert_eq!(
        single_warm.policy.point.to_bits(),
        single_cold_nostore.policy.point.to_bits()
    );
    let _ = std::fs::remove_dir_all(&law_dir);
    let _ = std::fs::remove_dir_all(&sa_dir);
}
