use margot_core::SamplingUnit;
use margot_data::{
    MultiWaveCohort, MultiWaveCohortColumns, MultiWaveCovariate, PolicyInput,
};
use margot_engine::{
    report_export, MultiWavePolicyImages, MultiWaveRunConfig, MultiWaveRunInput,
    MultiWaveSingleArmRunConfig, MultiWaveSingleArmRunInput, PipelineConfig,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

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

/// Build a stacked nested target-trial cohort with unequal person cluster sizes m_c in {1, 2, 3},
/// trial-origin baseline covariate, unequal trial-start standardisation weights, and correlated
/// person-level frailty across stacked rows.
fn stacked_unequal_cluster_cohort(
    n_persons: usize,
    seed: u64,
    continuous: bool,
) -> (
    MultiWaveCohortColumns,
    Vec<Option<f64>>,
    Vec<Option<f64>>,
    usize,
) {
    let mut rng = Lcg(seed);
    let mut ids = Vec::new();
    let mut clusters = Vec::new();
    let mut trial_ids = Vec::new();
    let mut w = Vec::new();
    let mut l2 = Vec::new();
    let mut a1_disc = Vec::new();
    let mut a2_disc = Vec::new();
    let mut a1_cont = Vec::new();
    let mut a2_cont = Vec::new();
    let mut s1_cont = Vec::new();
    let mut s2_cont = Vec::new();
    let mut r1 = Vec::new();
    let mut r2 = Vec::new();
    let mut r3 = Vec::new();
    let mut y = Vec::new();
    let mut trial_counts = [0usize; 3];

    for p in 0..n_persons {
        let frailty = rng.uniform() - 0.5;
        // Unequal cluster size m_c in {1, 2, 3} correlated with person frailty.
        let m_c = if p % 5 == 0 {
            1
        } else if p % 2 == 0 {
            2
        } else {
            3
        };
        let pid = format!("person_{p:03}");
        for (s, trial_count) in trial_counts.iter_mut().enumerate().take(m_c) {
            *trial_count += 1;
            ids.push(format!("{pid}__trial_{}", s + 1));
            clusters.push(pid.clone());
            trial_ids.push(Some((s + 1) as f64));
            let wi = if rng.uniform() < (0.5 + 0.25 * frailty) {
                1.0
            } else {
                0.0
            };
            w.push(Some(wi));
            r1.push(true);
            let obs2 = rng.uniform() < (0.88 - 0.08 * wi);
            r2.push(obs2);
            let obs3 = obs2 && rng.uniform() < 0.88;
            r3.push(obs3);
            if continuous {
                let a1 = (0.1 + 0.75 * rng.uniform() + 0.1 * wi + 0.1 * frailty).clamp(0.0, 1.0);
                let s1 = if a1 + 0.15 <= 1.0 { a1 + 0.15 } else { a1 };
                a1_cont.push(Some(a1));
                s1_cont.push(Some(s1));
                if obs2 {
                    let l2v = if rng.uniform() < (0.35 + 0.25 * a1) {
                        1.0
                    } else {
                        0.0
                    };
                    let a2 =
                        (0.1 + 0.7 * rng.uniform() + 0.1 * l2v + 0.1 * frailty).clamp(0.0, 1.0);
                    let s2 = if a2 + 0.12 <= 1.0 { a2 + 0.12 } else { a2 };
                    l2.push(Some(l2v));
                    a2_cont.push(Some(a2));
                    s2_cont.push(Some(s2));
                    if obs3 {
                        let tau_s = 0.5 + 0.25 * s as f64;
                        let noise = (rng.uniform() - 0.5) * 0.25;
                        y.push(Some(
                            1.0 + 0.4 * wi + 0.5 * frailty + tau_s * (a1 + a2) + 0.3 * l2v + noise,
                        ));
                    } else {
                        y.push(None);
                    }
                } else {
                    l2.push(None);
                    a2_cont.push(None);
                    s2_cont.push(None);
                    y.push(None);
                }
            } else {
                let a1 = i32::from(rng.uniform() < (0.45 + 0.2 * wi + 0.2 * frailty));
                a1_disc.push(Some(a1));
                if obs2 {
                    let l2v = if rng.uniform() < (0.3 + 0.3 * f64::from(a1)) {
                        1.0
                    } else {
                        0.0
                    };
                    let a2 = i32::from(rng.uniform() < (0.45 + 0.2 * l2v + 0.2 * frailty));
                    l2.push(Some(l2v));
                    a2_disc.push(Some(a2));
                    if obs3 {
                        let tau_s = 0.6 + 0.3 * s as f64;
                        let noise = (rng.uniform() - 0.5) * 0.25;
                        y.push(Some(
                            1.0 + 0.3 * wi
                                + 0.6 * frailty
                                + tau_s * f64::from(a1 + a2)
                                + 0.25 * l2v
                                + noise,
                        ));
                    } else {
                        y.push(None);
                    }
                } else {
                    l2.push(None);
                    a2_disc.push(None);
                    y.push(None);
                }
            }
        }
    }

    // Equal-per-trial-start mixture weights (pi_s = 1/3 normalised within each start).
    let n_rows = ids.len();
    let weights: Vec<f64> = trial_ids
        .iter()
        .map(|s| {
            let idx = (s.unwrap() as usize) - 1;
            (n_rows as f64) / (3.0 * trial_counts[idx] as f64)
        })
        .collect();

    let mut covariates = BTreeMap::new();
    covariates.insert(
        "trial_origin".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: trial_ids,
        },
    );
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
        cluster_id: Some(clusters),
        baseline_population_weight: weights,
        exposure_domain: if continuous { Vec::new() } else { vec![0, 1] },
        exposure: if continuous {
            Vec::new()
        } else {
            vec![a1_disc, a2_disc]
        },
        exposure_continuous: continuous.then_some(vec![a1_cont, a2_cont]),
        covariates,
        history_map: vec![
            vec!["trial_origin".into(), "W".into()],
            vec!["trial_origin".into(), "W".into(), "A1".into(), "L2".into()],
        ],
        weight_dependencies: vec!["trial_origin".into()],
        observation_masks: vec![r1, r2, r3],
        original_missingness: BTreeMap::new(),
        observation_reason: Vec::new(),
        outcome: y,
    };
    (cohort, s1_cont, s2_cont, n_persons)
}

fn fast_config() -> PipelineConfig {
    let exp_lib = json!([{"algorithm": "mean"}, {"algorithm": "logistic"}]);
    serde_json::from_value(json!({
        "outer_folds": 4,
        "inner_folds": 2,
        "root_seed": 42,
        "trim": 1.0,
        "combiner": "simplex",
        "exposure": exp_lib,
        "observation": [{"algorithm": "mean"}, {"algorithm": "logistic"}],
        "terminal": [{"algorithm": "mean"}, {"algorithm": "ridge"}],
        "stage_one": [{"algorithm": "mean"}, {"algorithm": "ridge"}],
        "outcome_kind": "continuous",
        "weight_mechanism": "known_baseline_rule",
        "inference": "interval_required",
        "max_threads": 2,
        "report_detail": "full"
    }))
    .unwrap()
}

#[test]
fn stacked_unequal_clusters_preserve_fold_isolation_exact_se_permutation_and_inspect_metadata() {
    for continuous in [false, true] {
        let (cols, s1, s2, k_persons) = stacked_unequal_cluster_cohort(90, 777, continuous);
        let n_rows = cols.participant_id.len();
        assert!(n_rows > k_persons, "stacked cohort must have repeated persons");

        // 1. Verify strict cluster isolation across outer and inner folds.
        let cohort = MultiWaveCohort::new(cols.clone()).unwrap();
        let folds = cohort.assign_folds(4, 42).unwrap();
        let mut person_fold = BTreeMap::new();
        for (id, f) in folds.membership() {
            let person = id.split("__trial_").next().unwrap().to_owned();
            assert!(
                person_fold.insert(person, f).is_none_or(|old| old == f),
                "cluster leaked across outer folds"
            );
        }
        let part0 = folds.partition(0).unwrap();
        let inner = part0.nested_folds(2, 42, "outer/0/m1").unwrap();
        let mut inner_person_fold = BTreeMap::new();
        for (id, f) in inner.membership() {
            let person = id.split("__trial_").next().unwrap().to_owned();
            assert!(
                inner_person_fold
                    .insert(person, f)
                    .is_none_or(|old| old == f),
                "cluster leaked across inner folds"
            );
        }

        // 2. Run paired & single-arm estimation with unequal clusters and inspect JSON metadata.
        let (nat_pol, shift_pol) = if continuous {
            (
                MultiWavePolicyImages::Tagged(PolicyInput::Natural),
                MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
                    values: vec![Some(s1.clone()), Some(s2.clone())],
                    structural_zero: None,
                    allow_singular_shift: false,
                    label: Some("stacked_shift".into()),
                }),
            )
        } else {
            (
                MultiWavePolicyImages::Shared(vec![0, 1]),
                MultiWavePolicyImages::Shared(vec![1, 1]),
            )
        };

        let paired = MultiWaveRunInput {
            schema_version: 2,
            cohort: cols.clone(),
            natural: nat_pol.clone(),
            shift: shift_pol.clone(),
            config: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: fast_config(),
            },
        }
        .run()
        .unwrap();
        assert_eq!(paired.sampling_unit, SamplingUnit::Cluster);
        assert_eq!(paired.independent_units, k_persons);

        // Verify report_export::summary exposes sampling_unit, independent_units, and n_participants.
        let paired_bytes = serde_json::to_vec(&paired).unwrap();
        let inspected =
            serde_json::to_value(report_export::summary(&paired_bytes).unwrap()).unwrap();
        assert_eq!(inspected["sampling_unit"], "cluster");
        assert_eq!(inspected["independent_units"], k_persons);
        assert_eq!(inspected["n_participants"], n_rows);

        // Verify exact Hajek cluster-summed EIF SE from emitted unit_d matches paired contrast SE.
        let unit_d_nat = &paired.natural.unit_d;
        let unit_d_shf = &paired.shift.unit_d;
        assert_eq!(unit_d_nat.len(), k_persons);
        assert_eq!(unit_d_shf.len(), k_persons);
        let kf = k_persons as f64;
        let diff_d: Vec<f64> = unit_d_shf
            .values()
            .zip(unit_d_nat.values())
            .map(|(a, b)| a - b)
            .collect();
        let mean_d = diff_d.iter().sum::<f64>() / kf;
        let hand_se = (diff_d
            .iter()
            .map(|d| (d - mean_d).powi(2))
            .sum::<f64>()
            / (kf * (kf - 1.0)))
            .sqrt();
        assert!(
            (hand_se - paired.contrast.standard_error.unwrap()).abs() < 1e-12,
            "cluster unit_d SE mismatch: hand={hand_se}, report={:?}",
            paired.contrast.standard_error
        );

        // Verify single-arm parity + inspect_report_json metadata on single-arm report.
        let single = MultiWaveSingleArmRunInput {
            schema_version: 2,
            cohort: cols.clone(),
            policy: shift_pol.clone(),
            config: MultiWaveSingleArmRunConfig {
                base: MultiWaveRunConfig {
                    nesting_depth_limit: Some(0),
                    fitting: fast_config(),
                },
                retain_stage_predictions: false,
            },
        }
        .run()
        .unwrap();
        assert_eq!(single.sampling_unit, SamplingUnit::Cluster);
        assert_eq!(single.independent_units, k_persons);
        assert!((single.policy.point - paired.shift.point).abs() < 1e-12);
        assert!(
            (single.policy.standard_error.unwrap() - paired.shift.standard_error.unwrap()).abs()
                < 1e-12
        );
        let single_inspected = serde_json::to_value(
            report_export::summary(&serde_json::to_vec(&single).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(single_inspected["sampling_unit"], "cluster");
        assert_eq!(single_inspected["independent_units"], k_persons);
        assert_eq!(single_inspected["n_participants"], n_rows);

        // 3. Verify row-order permutation leaves point, cluster SE, and unit_d bit-for-bit invariant.
        let mut rev_cols = cols.clone();
        rev_cols.participant_id.reverse();
        rev_cols.cluster_id.as_mut().unwrap().reverse();
        rev_cols.baseline_population_weight.reverse();
        for w in &mut rev_cols.exposure {
            w.reverse();
        }
        if let Some(cont) = rev_cols.exposure_continuous.as_mut() {
            for w in cont {
                w.reverse();
            }
        }
        for cov in rev_cols.covariates.values_mut() {
            cov.values.reverse();
        }
        for m in &mut rev_cols.observation_masks {
            m.reverse();
        }
        rev_cols.outcome.reverse();
        let rev_shift = if continuous {
            let mut rs1 = s1.clone();
            let mut rs2 = s2.clone();
            rs1.reverse();
            rs2.reverse();
            MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
                values: vec![Some(rs1), Some(rs2)],
                structural_zero: None,
                allow_singular_shift: false,
                label: Some("stacked_shift".into()),
            })
        } else {
            shift_pol.clone()
        };
        let paired_rev = MultiWaveRunInput {
            schema_version: 2,
            cohort: rev_cols,
            natural: nat_pol,
            shift: rev_shift,
            config: MultiWaveRunConfig {
                nesting_depth_limit: Some(0),
                fitting: fast_config(),
            },
        }
        .run()
        .unwrap();
        assert_eq!(paired.contrast.point.to_bits(), paired_rev.contrast.point.to_bits());
        assert_eq!(
            paired.contrast.standard_error.unwrap().to_bits(),
            paired_rev.contrast.standard_error.unwrap().to_bits()
        );
        assert_eq!(
            paired.shift.unit_d.keys().collect::<Vec<_>>(),
            paired_rev.shift.unit_d.keys().collect::<Vec<_>>()
        );
        for (k, v) in &paired.shift.unit_d {
            assert_eq!(
                v.to_bits(),
                paired_rev.shift.unit_d[k].to_bits(),
                "unit_d bit mismatch for cluster {k}"
            );
        }
        let uniq_clusters: BTreeSet<_> = cols.cluster_id.unwrap().into_iter().collect();
        assert_eq!(uniq_clusters.len(), k_persons);
    }
}
