#![forbid(unsafe_code)]
use margot_core::{InferenceRequest, OutcomeKind, Trim, TrimScope, WeightMechanism};
use margot_data::{MultiWaveCovariate, PolicyInput, SurvivalCohortColumns};
use margot_engine::{
    ensemble::{Algorithm, AllZeroPolicy, Candidate, Combiner},
    MultiWavePolicyImages, PipelineConfig, ReportDetail, SurvivalHorizonReport,
    SurvivalLinearSummary, SurvivalRunConfig, SurvivalRunInput, SURVIVAL_SCHEMA,
};
use margot_learners::Controls;
use std::collections::BTreeMap;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn cand(algorithm: Algorithm) -> Candidate {
    Candidate {
        algorithm,
        controls: Controls::default(),
        penalty_grid: None,
    }
}

fn base_config(trim: Trim, continuous_exposure: bool) -> SurvivalRunConfig {
    let exp_cand = if continuous_exposure {
        cand(Algorithm::Logistic)
    } else {
        cand(Algorithm::Multinomial)
    };
    SurvivalRunConfig {
        horizons: None,
        interval_widths: None,
        monotone_projection: true,
        nesting_depth_limit: Some(1),
        fitting: PipelineConfig {
            outer_folds: 3,
            report_detail: ReportDetail::Eif,
            max_threads: 2,
            all_zero_policy: AllZeroPolicy::default(),
            request_risk_ratio: true,
            skip_identity_exposure_laws: true,
            fail_on_degraded_exposure_law: false,
            fail_on_degraded_nuisance_law: false,
            inner_folds: 2,
            root_seed: 42,
            exposure: vec![exp_cand, cand(Algorithm::Mean)],
            observation: vec![cand(Algorithm::Logistic), cand(Algorithm::Mean)],
            observation_r3: None,
            terminal: vec![cand(Algorithm::Logistic), cand(Algorithm::Mean)],
            stage_one: vec![cand(Algorithm::Ridge), cand(Algorithm::Mean)],
            outcome_kind: OutcomeKind::Binary,
            combiner: Combiner::Simplex,
            trim,
            inference: InferenceRequest::IntervalRequired,
            weight_mechanism: Some(WeightMechanism::KnownBaselineRule),
            record_timings: true,
        },
    }
}

fn simulate_survival(
    n: usize,
    tau: usize,
    t_a: usize,
    with_competing: bool,
    rare_h1: bool,
    clustered: bool,
    seed: u64,
) -> SurvivalCohortColumns {
    let mut rng = Rng(seed);
    let mut participant_id = Vec::with_capacity(n);
    let mut cluster_id = clustered.then(|| Vec::with_capacity(n));
    let mut weights = Vec::with_capacity(n);
    let mut w1 = Vec::with_capacity(n);
    let mut tv: Vec<Vec<Option<f64>>> = (1..tau).map(|_| vec![None; n]).collect();
    let mut exposure: Vec<Vec<Option<i32>>> = (0..t_a).map(|_| vec![None; n]).collect();
    let mut censoring: Vec<Vec<Option<bool>>> = (0..tau).map(|_| vec![None; n]).collect();
    let mut events: Vec<Vec<Option<u8>>> = (0..tau).map(|_| vec![None; n]).collect();
    let mut competing: Option<Vec<Vec<Option<u8>>>> =
        with_competing.then(|| (0..tau).map(|_| vec![None; n]).collect());

    for i in 0..n {
        participant_id.push(format!("id_{i:04}"));
        if let Some(cl) = &mut cluster_id {
            cl.push(format!("cl_{:03}", i / 4));
        }
        let w = rng.normal();
        w1.push(Some(w));
        weights.push(if w > 0.0 { 1.4 } else { 0.8 });

        let mut active = true;
        let mut prev_a = 0i32;
        let mut prev_l = w;
        for t in 0..tau {
            if !active {
                continue;
            }
            if t > 0 {
                let l = 0.4 * prev_l + 0.3 * f64::from(prev_a) + 0.5 * rng.normal();
                tv[t - 1][i] = Some(l);
                prev_l = l;
            }
            let a_t = if t < t_a {
                let p_a = expit(-0.2 + 0.5 * prev_l + 0.3 * f64::from(prev_a));
                let a = i32::from(rng.uniform() < p_a);
                exposure[t][i] = Some(a);
                prev_a = a;
                a
            } else {
                prev_a
            };
            let p_obs = expit(1.8 - 0.3 * prev_l - 0.2 * f64::from(a_t));
            let obs = rng.uniform() < p_obs;
            censoring[t][i] = Some(obs);
            if !obs {
                active = false;
                continue;
            }
            let p_y = if rare_h1 && t == 0 {
                0.0
            } else {
                expit(-1.6 + 0.5 * prev_l - 0.6 * f64::from(a_t))
            };
            let p_d = if with_competing {
                expit(-2.0 + 0.4 * prev_l + 0.2 * f64::from(a_t))
            } else {
                0.0
            };
            let u = rng.uniform();
            let (y, d) = if u < p_y {
                (1u8, 0u8)
            } else if u < (p_y + p_d).min(0.95) {
                (0u8, 1u8)
            } else {
                (0u8, 0u8)
            };
            events[t][i] = Some(y);
            if let Some(comp) = &mut competing {
                comp[t][i] = Some(d);
            }
            if y == 1 || d == 1 {
                active = false;
            }
        }
    }

    let mut covariates = BTreeMap::new();
    covariates.insert(
        "W1".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w1,
        },
    );
    let mut history_map = Vec::with_capacity(tau);
    let mut running = vec!["W1".to_owned()];
    history_map.push(running.clone());
    for (idx, col) in tv.into_iter().enumerate() {
        let occ = idx + 2;
        if idx < t_a {
            running.push(format!("A{}", idx + 1));
        }
        let name = format!("L{occ}");
        covariates.insert(
            name.clone(),
            MultiWaveCovariate {
                available_occasion: occ,
                values: col,
            },
        );
        running.push(name);
        history_map.push(running.clone());
    }

    SurvivalCohortColumns {
        participant_id,
        cluster_id,
        baseline_population_weight: weights,
        exposure_domain: if t_a > 0 { vec![0, 1] } else { Vec::new() },
        exposure,
        exposure_continuous: None,
        covariates,
        history_map,
        weight_dependencies: vec!["W1".into()],
        censoring_masks: Some(censoring),
        events,
        competing,
    }
}

#[test]
fn paired_time_varying_survival_with_rmst_rmtl_and_clusters() {
    let cohort = simulate_survival(360, 3, 3, false, false, true, 101);
    let mut cfg = base_config(
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
        false,
    );
    // Exercise full default nesting depth (effective_depth = tau - 1 = 2) across shared nested tree.
    cfg.nesting_depth_limit = None;
    let input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: cfg,
    };
    let report = input.run().unwrap();
    assert_eq!(report.estimation_mode, "survival_paired");
    assert_eq!(report.horizons, vec![1, 2, 3]);
    assert!(!report.has_competing);
    assert!(report.rmtl.is_some());
    assert!(report.rmst.is_some());
    assert_eq!(report.horizon_results.len(), 3);
    // Treatment reduces hazard -> shifted cumulative incidence < natural cumulative incidence at h=3.
    let SurvivalHorizonReport::Paired(h3) = &report.horizon_results[2] else {
        panic!("expected paired horizon");
    };
    assert!(h3.shifted_ci.point < h3.natural_ci.point);
    assert!(h3.contrast_ci.standard_error.is_some());
    assert!(!h3.shifted_ci.unit_d.is_empty());
    // Right-endpoint RMST + RMTL = tau = 3.0 identically.
    let (Some(SurvivalLinearSummary::Paired { shifted: rmtl_s, .. }), Some(SurvivalLinearSummary::Paired { shifted: rmst_s, .. })) =
        (&report.rmtl, &report.rmst)
    else {
        panic!("expected paired rmtl and rmst");
    };
    assert!((rmtl_s.point + rmst_s.point - 3.0).abs() < 1e-10);
}

#[test]
fn competing_risks_withholds_rmst_and_handles_prefix_exposure_and_rare_h1() {
    let cohort = simulate_survival(320, 3, 2, true, true, false, 202);
    let input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: base_config(Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(), false),
    };
    let report = input.run().unwrap();
    assert!(report.has_competing);
    assert_eq!(report.exposure_waves, 2);
    assert!(report.rmtl.is_some());
    assert!(report.rmst.is_none());
    let SurvivalHorizonReport::Paired(h1) = &report.horizon_results[0] else {
        panic!("expected paired horizon");
    };
    // Constant Y_1 == 0 shortcut produces exact 0.0 cumulative incidence at h = 1.
    assert!(h1.shifted_ci.point.abs() < 1e-12);
    assert!(h1.natural_ci.point.abs() < 1e-12);
}

#[test]
fn censoring_only_survival_allows_single_arm_and_rejects_paired() {
    let cohort = simulate_survival(200, 3, 0, false, false, false, 303);
    let bad = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: cohort.clone(),
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: base_config(Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(), false),
    };
    assert!(bad.run().is_err());

    let ok = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: None,
        shift: None,
        policy: None,
        config: base_config(Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(), false),
    };
    let report = ok.run().unwrap();
    assert_eq!(report.estimation_mode, "survival_single_arm");
    assert_eq!(report.exposure_waves, 0);
    assert!(report.rmst.is_some());
}

#[test]
fn continuous_exposure_survival_runs_end_to_end() {
    let mut rng = Rng(404);
    let n = 240;
    let mut ids = Vec::with_capacity(n);
    let mut w1 = Vec::with_capacity(n);
    let mut l2 = vec![None; n];
    let mut a1 = Vec::with_capacity(n);
    let mut a2 = vec![None; n];
    let mut a1_shift = Vec::with_capacity(n);
    let mut a2_shift = vec![None; n];
    let mut y1 = Vec::with_capacity(n);
    let mut y2 = vec![None; n];
    for i in 0..n {
        ids.push(format!("c_{i:04}"));
        let w = rng.normal();
        w1.push(Some(w));
        let x1 = 0.4 * w + rng.normal();
        a1.push(Some(x1));
        a1_shift.push(Some(x1 + 0.5));
        let e1 = u8::from(rng.uniform() < expit(-1.5 + 0.4 * w - 0.5 * x1));
        y1.push(Some(e1));
        if e1 == 0 {
            let l = 0.5 * w + 0.3 * x1 + 0.5 * rng.normal();
            let x2 = 0.4 * l + rng.normal();
            l2[i] = Some(l);
            a2[i] = Some(x2);
            a2_shift[i] = Some(x2 + 0.5);
            y2[i] = Some(u8::from(rng.uniform() < expit(-1.3 + 0.4 * l - 0.5 * x2)));
        }
    }
    let cohort = SurvivalCohortColumns {
        participant_id: ids,
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![a1, a2]),
        covariates: BTreeMap::from([
            (
                "W1".into(),
                MultiWaveCovariate {
                    available_occasion: 1,
                    values: w1,
                },
            ),
            (
                "L2".into(),
                MultiWaveCovariate {
                    available_occasion: 2,
                    values: l2,
                },
            ),
        ]),
        history_map: vec![vec!["W1".into()], vec!["W1".into(), "A1".into(), "L2".into()]],
        weight_dependencies: vec!["W1".into()],
        censoring_masks: None,
        events: vec![y1, y2],
        competing: None,
    };
    let input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: Some(MultiWavePolicyImages::Tagged(PolicyInput::Natural)),
        shift: Some(MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(a1_shift), Some(a2_shift)],
            structural_zero: None,
            allow_singular_shift: false,
            label: None,
        })),
        policy: None,
        config: base_config(Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(), true),
    };
    let report = input.run().unwrap();
    assert_eq!(report.horizon_results.len(), 2);
    let SurvivalHorizonReport::Paired(h2) = &report.horizon_results[1] else {
        panic!("expected paired horizon");
    };
    assert!(h2.shifted_ci.point < h2.natural_ci.point);
    // Single-arm natural course on continuous cohort succeeds even when skip_identity_exposure_laws = false (CLI default).
    let mut nat_cfg = base_config(Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(), true);
    nat_cfg.fitting.skip_identity_exposure_laws = false;
    let nat_cohort = SurvivalCohortColumns {
        participant_id: (0..n).map(|i| format!("cn_{i:04}")).collect(),
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![
            (0..n).map(|i| Some((i as f64) / (n as f64))).collect(),
        ]),
        covariates: BTreeMap::from([(
            "W1".into(),
            MultiWaveCovariate {
                available_occasion: 1,
                values: (0..n).map(|i| Some((i as f64) * 0.01)).collect(),
            },
        )]),
        history_map: vec![vec!["W1".into()]],
        weight_dependencies: vec!["W1".into()],
        censoring_masks: None,
        events: vec![(0..n).map(|i| Some(u8::from(i % 4 == 0))).collect()],
        competing: None,
    };
    let nat_rep = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: nat_cohort,
        natural: None,
        shift: None,
        policy: Some(MultiWavePolicyImages::Tagged(PolicyInput::Natural)),
        config: nat_cfg,
    }
    .run()
    .unwrap();
    assert_eq!(nat_rep.estimation_mode, "survival_single_arm");
    // Hard clamp on continuous exposure must fail closed via check_singular().
    let clamped_a1: Vec<Option<f64>> = (0..n).map(|_| Some(1.0)).collect();
    let clamped_a2: Vec<Option<f64>> = (0..n).map(|_| Some(1.0)).collect();
    let singular_cohort = SurvivalCohortColumns {
        participant_id: (0..n).map(|i| format!("s_{i:04}")).collect(),
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: Vec::new(),
        exposure: Vec::new(),
        exposure_continuous: Some(vec![
            (0..n).map(|i| Some(i as f64 / n as f64)).collect(),
            (0..n).map(|i| Some(i as f64 / n as f64)).collect(),
        ]),
        covariates: BTreeMap::from([(
            "W1".into(),
            MultiWaveCovariate {
                available_occasion: 1,
                values: (0..n).map(|i| Some((i as f64) * 0.01)).collect(),
            },
        )]),
        history_map: vec![vec!["W1".into()], vec!["W1".into(), "A1".into()]],
        weight_dependencies: vec!["W1".into()],
        censoring_masks: None,
        events: vec![vec![Some(0u8); n], vec![Some(0u8); n]],
        competing: None,
    };
    let singular_input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: singular_cohort,
        natural: Some(MultiWavePolicyImages::Tagged(PolicyInput::Natural)),
        shift: Some(MultiWavePolicyImages::Tagged(PolicyInput::ShiftedExposure {
            values: vec![Some(clamped_a1), Some(clamped_a2)],
            structural_zero: None,
            allow_singular_shift: false,
            label: None,
        })),
        policy: None,
        config: base_config(Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(), true),
    };
    let err = singular_input.run().unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("singular"),
        "expected singular error, got: {err}"
    );
}

#[test]
fn omitted_weight_mechanism_non_unit_weights_withholds_intervals_and_inspect_works() {
    let cohort = simulate_survival(240, 3, 2, false, false, false, 505);
    let mut cfg = base_config(
        Trim::with_scope(0.95, TrimScope::PerOccasionPositive).unwrap(),
        false,
    );
    cfg.horizons = Some(vec![1, 2]);
    cfg.fitting.weight_mechanism = None;
    let req_input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: cohort.clone(),
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: cfg.clone(),
    };
    let req_err = req_input.run().unwrap_err().to_string();
    assert!(
        req_err.contains("weight_mechanism"),
        "expected fail-fast weight_mechanism error under IntervalRequired, got: {req_err}"
    );
    // observation_r3 is rejected for survival runs so q_t stays invariant across horizon sets.
    let mut r3_cfg = cfg.clone();
    r3_cfg.fitting.weight_mechanism = Some(WeightMechanism::KnownBaselineRule);
    r3_cfg.fitting.observation_r3 = Some(vec![cand(Algorithm::Mean)]);
    let r3_err = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: cohort.clone(),
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: r3_cfg,
    }
    .run()
    .unwrap_err()
    .to_string();
    assert!(r3_err.contains("observation_r3"));

    // True serde round-trip preserves explicit PooledAll when trim < 1; omitted scope defaults to PerOccasionPositive;
    // legacy trim_profile = "pooled_quantile99" without trim_scope stays PooledAll.
    let mut pooled_cfg = cfg.clone();
    pooled_cfg.fitting.trim = Trim::with_scope(0.95, TrimScope::PooledAll).unwrap();
    let pooled_json = serde_json::to_value(&pooled_cfg).unwrap();
    let pooled_rt: SurvivalRunConfig = serde_json::from_value(pooled_json).unwrap();
    assert_eq!(pooled_rt.fitting.trim.scope(), TrimScope::PooledAll);

    let mut omitted_json = serde_json::to_value(&cfg).unwrap();
    omitted_json.as_object_mut().unwrap().remove("trim_scope");
    let parsed_default: SurvivalRunConfig = serde_json::from_value(omitted_json.clone()).unwrap();
    assert_eq!(parsed_default.fitting.trim.scope(), TrimScope::PerOccasionPositive);
    let mut legacy_json = omitted_json;
    legacy_json.as_object_mut().unwrap().remove("trim");
    legacy_json
        .as_object_mut()
        .unwrap()
        .insert("profile".into(), serde_json::json!("pooled_quantile99"));
    let parsed_legacy: SurvivalRunConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(parsed_legacy.fitting.trim.scope(), TrimScope::PooledAll);

    cfg.fitting.inference = InferenceRequest::PointAllowed;
    cfg.fitting.report_detail = ReportDetail::Full;
    let input = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config: cfg,
    };
    let report = input.run().unwrap();
    // Header echoes config, policy provenance, and prefix horizons [1, 2] produce RMTL & RMST.
    assert_eq!(report.horizons, vec![1, 2]);
    assert_eq!(report.outer_folds, 3);
    assert_eq!(report.inner_folds, 2);
    assert_eq!(report.root_seed, 42);
    assert_eq!(report.trim_scope, TrimScope::PerOccasionPositive);
    assert!((report.trim - 0.95).abs() < 1e-12);
    assert_eq!(report.reference_is_natural, Some(true));
    assert_eq!(report.policy_descriptions.get("natural").map(String::as_str), Some("natural"));
    assert!(
        report
            .policy_descriptions
            .get("shift")
            .is_some_and(|d| d.contains("deterministic_map") && d.contains("[1,1]")),
        "expected concrete discrete policy description, got: {:?}",
        report.policy_descriptions
    );
    assert!(report.rmtl.is_some());
    assert!(report.rmst.is_some());
    // RMTL/RMST linear summaries must report None (not Some(0.0)) for max_cumulative_weight_*.
    if let Some(SurvivalLinearSummary::Paired { shifted, .. }) = &report.rmtl {
        assert!(shifted.diagnostics.max_cumulative_weight_unweighted.is_none());
        assert!(shifted.diagnostics.max_cumulative_weight_weighted.is_none());
    }
    let tim = report.timings.as_ref().expect("timings recorded");
    assert!(tim.stage_one_laws_seconds >= 0.0 && tim.backward_sdr_seconds >= 0.0);
    // Omitted weight_mechanism with non-unit weights must withhold intervals.
    let SurvivalHorizonReport::Paired(h2) = &report.horizon_results[1] else {
        panic!("expected paired horizon");
    };
    assert!(h2.shifted_ci.standard_error.is_none());
    assert!(!h2.interval_unavailable_reasons.is_empty());
    assert!(!h2.cap_thresholds.is_empty());
    assert!(h2.shifted_ci.diagnostics.max_cumulative_weight_unweighted.is_some_and(|w| w > 0.0));
    // Full report has augmented_outcome populated, and inspect summary strips ALL four per-unit maps.
    assert!(!h2.shifted_ci.augmented_outcome.is_empty());
    let bytes = serde_json::to_vec(&report).unwrap();
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let summary_json = serde_json::to_value(&summary).unwrap();
    assert_eq!(summary_json["report_type"], "survival");
    for field in ["unit_d", "participant_d", "augmented_outcome", "unit_u"] {
        assert!(
            summary_json["horizon_results"][0]["shifted_ci"][field].is_null(),
            "inspect summary leaked {field} in horizon_results"
        );
        assert!(
            summary_json["rmtl"]["shifted"][field].is_null(),
            "inspect summary leaked {field} in rmtl"
        );
    }
    assert!(summary_json["outer_membership"].is_null());
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    let rendered = String::from_utf8(text).unwrap();
    assert!(rendered.contains("survival_paired"));
    let tmp = std::env::temp_dir().join("margot_rs_surv_export_reject_test");
    assert!(margot_engine::report_export::export(&tmp, true, &summary).is_err());
}

#[test]
fn survival_report_detail_scores_retains_augmented_scores_and_projects() {
    let mut cfg_full = base_config(
        Trim::with_scope(1.0, TrimScope::PerOccasionPositive).unwrap(),
        false,
    );
    cfg_full.fitting.report_detail = ReportDetail::Full;
    let mut cfg_scores = cfg_full.clone();
    cfg_scores.fitting.report_detail = ReportDetail::Scores;

    let cohort = simulate_survival(60, 2, 2, false, false, false, 707);
    let rep_full = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        config: cfg_full,
        cohort: cohort.clone(),
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
    }
    .run()
    .expect("full survival run");
    let rep_scores = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        config: cfg_scores,
        cohort,
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
    }
    .run()
    .expect("scores survival run");

    assert_eq!(rep_scores.outer_membership, rep_full.outer_membership);
    assert_eq!(rep_scores.outer_membership.len(), 60);
    for (hf, hs) in rep_full
        .horizon_results
        .iter()
        .zip(&rep_scores.horizon_results)
    {
        match (hf, hs) {
            (SurvivalHorizonReport::Paired(f), SurvivalHorizonReport::Paired(s)) => {
                assert_eq!(s.shifted_ci.augmented_outcome, f.shifted_ci.augmented_outcome);
                assert_eq!(s.natural_ci.augmented_outcome, f.natural_ci.augmented_outcome);
                assert!(s.contrast_ci.augmented_outcome.is_empty());
                assert_eq!(s.shifted_ci.unit_d, f.shifted_ci.unit_d);
                assert!(s.shifted_ci.participant_d.is_empty());
                assert!(s.shifted_ci.unit_u.is_empty());
            }
            _ => panic!("expected paired horizon reports"),
        }
    }
    match (rep_full.rmtl.as_ref(), rep_scores.rmtl.as_ref()) {
        (
            Some(SurvivalLinearSummary::Paired { shifted: sf, natural: nf, .. }),
            Some(SurvivalLinearSummary::Paired { shifted: ss, natural: ns, contrast: cs, .. }),
        ) => {
            assert_eq!(ss.augmented_outcome, sf.augmented_outcome);
            assert_eq!(ns.augmented_outcome, nf.augmented_outcome);
            assert!(cs.augmented_outcome.is_empty());
            assert!(ss.participant_d.is_empty());
            assert!(ss.unit_u.is_empty());
        }
        _ => panic!("expected paired rmtl summaries"),
    }
    match (rep_full.rmst.as_ref(), rep_scores.rmst.as_ref()) {
        (
            Some(SurvivalLinearSummary::Paired { shifted: sf, natural: nf, .. }),
            Some(SurvivalLinearSummary::Paired { shifted: ss, natural: ns, contrast: cs, .. }),
        ) => {
            assert_eq!(ss.augmented_outcome, sf.augmented_outcome);
            assert_eq!(ns.augmented_outcome, nf.augmented_outcome);
            assert!(cs.augmented_outcome.is_empty());
            assert!(ss.participant_d.is_empty());
            assert!(ss.unit_u.is_empty());
        }
        _ => panic!("expected paired rmst summaries"),
    }

    // Verify streaming projection with include_scores = true preserves augmented_outcome + outer_membership
    // while stripping participant_d / unit_u / unit_d.
    let raw = serde_json::to_vec(&rep_scores).expect("serialize scores survival report");
    let mut projected = Vec::new();
    let mut proj_opts = margot_engine::report_export::ProjectionOptions::default();
    proj_opts.include_scores = true;
    margot_engine::report_export::write_projection_with_options(
        std::io::Cursor::new(&raw),
        &mut projected,
        proj_opts,
    )
    .expect("stream scores projection of survival report");
    let proj_rep: margot_engine::SurvivalRunReport =
        serde_json::from_slice(&projected).expect("parse projected survival report");
    assert_eq!(proj_rep.outer_membership, rep_scores.outer_membership);
    match &proj_rep.horizon_results[0] {
        SurvivalHorizonReport::Paired(p) => {
            assert_eq!(p.shifted_ci.augmented_outcome.len(), 60);
            assert!(p.shifted_ci.unit_d.is_empty());
        }
        _ => panic!("expected paired projected horizon"),
    }
}
