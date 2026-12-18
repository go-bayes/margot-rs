use super::*;
use crate::ensemble::{Algorithm, AllZeroPolicy, Candidate, Combiner, CompactFoldMap};
use crate::ReportDetail;
use margot_learners::{Controls, CvPenaltyGrid, ForestConfig};

fn cand(algorithm: Algorithm) -> Candidate {
    Candidate {
        algorithm,
        controls: Controls::default(),
        penalty_grid: None,
    }
}

fn base_config() -> SurvivalRunConfig {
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
            exposure: vec![cand(Algorithm::Multinomial), cand(Algorithm::Mean)],
            observation: vec![cand(Algorithm::Logistic), cand(Algorithm::Mean)],
            observation_r3: None,
            terminal: vec![cand(Algorithm::Logistic), cand(Algorithm::Mean)],
            stage_one: vec![cand(Algorithm::Ridge), cand(Algorithm::Mean)],
            outcome_kind: OutcomeKind::Binary,
            combiner: Combiner::Simplex,
            trim: Trim::UNTRIMMED,
            inference: InferenceRequest::IntervalRequired,
            weight_mechanism: Some(WeightMechanism::KnownBaselineRule),
            record_timings: true,
        },
    }
}

fn fixture() -> SurvivalCohortColumns {
    let n = 192;
    let observed: Vec<_> = (0..n).map(|i| Some(i % 7 != 0)).collect();
    let events = (0..n)
        .map(|i| (i % 7 != 0).then_some(u8::from(i % 5 == 1)))
        .collect();
    SurvivalCohortColumns {
        participant_id: (0..n).map(|i| i.to_string()).collect(),
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: vec![0, 1],
        exposure: vec![
            (0..n).map(|i| Some(i as i32 % 2)).collect(),
            (0..n).map(|i| Some((i / 2) as i32 % 2)).collect(),
        ],
        exposure_continuous: None,
        covariates: BTreeMap::from([(
            "W".to_owned(),
            MultiWaveCovariate {
                available_occasion: 1,
                values: (0..n).map(|i| Some((i % 11) as f64)).collect(),
            },
        )]),
        history_map: vec![vec!["W".into()], vec!["W".into(), "A1".into()]],
        weight_dependencies: vec!["W".into()],
        censoring_masks: Some(vec![vec![Some(true); n], observed]),
        events: vec![vec![Some(0); n], events],
        competing: None,
    }
}

fn trace_chain(
    c: SurvivalCohortColumns,
    tune: bool,
    horizon: usize,
    depth: usize,
) -> Vec<LearningRecord> {
    let cohort = SurvivalCohort::new(c).unwrap();
    let mut cfg = base_config().fitting;
    cfg.report_detail = ReportDetail::Full;
    cfg.terminal = vec![cand(Algorithm::Mean)];
    cfg.observation = vec![cand(Algorithm::Mean)];
    if tune {
        let mut lasso = cand(Algorithm::Lasso { standardize: true });
        lasso.penalty_grid = Some(CvPenaltyGrid {
            folds: 2,
            penalties: vec![0.1, 0.02],
        });
        cfg.stage_one[0] = lasso;
    }
    let opts = FitOptions {
        detail: ReportDetail::Full,
        threads: 1,
        outer_workers: 1,
        budget: None,
        cancel: None,
        recursive_targets: false,
    };
    let part = cohort
        .assign_folds(cfg.outer_folds, cfg.root_seed)
        .unwrap()
        .partition(0)
        .unwrap();
    let policies =
        [
            SurvivalPolicy::resolve(&cohort, Some(&MultiWavePolicyImages::Shared(vec![0, 1])))
                .unwrap(),
        ];
    let tree = build_nested_tree(
        &part, &cohort, &policies, horizon, depth, true, 0, "outer/0", &cfg, &opts,
    )
    .unwrap();
    let (preds, _) = run_horizon_chain(
        &part,
        &cohort,
        &policies,
        ARMS_SINGLE,
        horizon,
        depth,
        true,
        0,
        "outer/0",
        &tree,
        &cfg,
        &opts,
    )
    .unwrap();
    preds.learning
}

fn trace(c: SurvivalCohortColumns, tune: bool) -> LearningRecord {
    trace_chain(c, tune, 2, 1)
        .into_iter()
        .find(|r| r.task == "outer/0/h2/m1/policy")
        .unwrap()
}

fn change_validation_events(membership: &CompactFoldMap) -> SurvivalCohortColumns {
    let mut other = fixture();
    let mut changed = 0;
    for (id, fold) in membership {
        if *fold == 0 {
            let y = &mut other.events[1][id.parse::<usize>().unwrap()];
            if *y == Some(0) {
                *y = Some(1);
                changed += 1;
            }
        }
    }
    assert!(changed > 0);
    other
}

#[test]
fn unchanged_training_targets() {
    let first = trace(fixture(), false);
    let other = change_validation_events(&first.inner_membership);
    let second = trace(other, false);
    assert_eq!(first.inner_membership, second.inner_membership);
    // training digests include ids, predictors, targets and case weights
    assert_eq!(first.candidates.len(), 2);
    for (a, b) in first.candidates.iter().zip(&second.candidates) {
        assert_eq!(a.fits[0].training_digest, b.fits[0].training_digest);
        assert_ne!(a.fits[1].training_digest, b.fits[1].training_digest);
    }
}

#[test]
fn tuning_splits_have_their_own_targets() {
    let first = trace(fixture(), true);
    let lasso = &first.candidates[0];
    assert!(lasso.failure.is_none(), "{:?}", lasso.failure);
    assert!(!lasso.tuning.is_empty());
    let other = change_validation_events(&lasso.tuning[0].fold_membership);
    let second = trace(other, true);
    let candidate = &second.candidates[0];
    assert_eq!(
        lasso.tuning[0].fold_membership,
        candidate.tuning[0].fold_membership
    );
    assert_eq!(
        lasso.fits[0].training_digest,
        candidate.fits[0].training_digest
    );
}

#[test]
fn inner_penalty_splits_fit_only_consumed_targets() {
    let mut c = fixture();
    let n = c.participant_id.len();
    c.events.insert(1, vec![Some(0); n]);
    c.censoring_masks
        .as_mut()
        .unwrap()
        .insert(1, vec![Some(true); n]);
    c.exposure.push(c.exposure[0].clone());
    c.history_map
        .push(vec!["W".into(), "A1".into(), "A2".into()]);
    let learning = trace_chain(c, true, 3, 2);
    let tasks: Vec<_> = learning
        .iter()
        .filter_map(|r| {
            let (parent, _) = r.task.split_once("/penalty/")?;
            (parent.matches("/inner/").count() == 2).then_some(r.task.as_str())
        })
        .collect();
    assert!(tasks.iter().any(|s| s.contains("/h3/m3")), "{tasks:?}");
    assert!(!tasks.iter().any(|s| s.contains("/h3/m2/")), "{tasks:?}");
}

#[test]
fn equal_policy_forest() {
    let mut config = base_config();
    config.fitting.stage_one = vec![cand(Algorithm::Forest(ForestConfig {
        n_trees: 7,
        ..Default::default()
    }))];
    config.fitting.request_risk_ratio = false;
    let identical = Some(MultiWavePolicyImages::Shared(vec![1, 1]));
    let run = SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort: fixture(),
        natural: identical.clone(),
        shift: identical,
        policy: None,
        config,
    }
    .run()
    .unwrap();
    let SurvivalHorizonReport::Paired(h) = &run.horizon_results[1] else {
        unreachable!()
    };
    assert_eq!(h.contrast_ci.point, 0.0);
}

fn support_case() -> SurvivalRunInput {
    let mut cohort = fixture();
    let n = cohort.participant_id.len();
    cohort.cluster_id = Some((0..n).map(|i| (i / 4).to_string()).collect());
    cohort.exposure.truncate(1);
    // every cluster has both levels, but only level 0 completes interval 2.
    for (i, &a) in cohort.exposure[0].iter().enumerate() {
        let observed = a == Some(0);
        cohort.censoring_masks.as_mut().unwrap()[1][i] = Some(observed);
        cohort.events[1][i] = observed.then_some(0);
    }
    let mut config = base_config();
    config.fitting.trim = Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap();
    config.fitting.exposure = vec![cand(Algorithm::Mean)];
    config.fitting.observation = vec![cand(Algorithm::Mean)];
    config.fitting.terminal = vec![cand(Algorithm::Mean)];
    config.fitting.stage_one = vec![cand(Algorithm::Mean)];
    SurvivalRunInput {
        schema_version: SURVIVAL_SCHEMA,
        cohort,
        natural: Some(MultiWavePolicyImages::Shared(vec![0, 1])),
        shift: Some(MultiWavePolicyImages::Shared(vec![1, 1])),
        policy: None,
        config,
    }
}

#[test]
fn survival_needs_completed_rows_at_shifted_levels_even_for_constant_outcomes() {
    let mut run = support_case();
    run.cohort.history_map.truncate(1);
    run.cohort.censoring_masks.as_mut().unwrap().remove(0);
    run.cohort.events.remove(0);
    let expected = "policy-demanded level unseen in outcome training fold at interval 1";
    assert!(matches!(run.run(), Err(e) if e.to_string().contains(expected)));
}

#[test]
fn survival_paths_can_end_in_absorption_but_not_censoring() {
    let expected = "empty cumulative positive policy support through survival horizon 2";
    assert!(matches!(support_case().run(), Err(e) if e.to_string().contains(expected)));
    for event in [0, 1] {
        let mut run = support_case();
        run.policy = run.shift.take();
        run.natural = None;
        let c = &mut run.cohort;
        let mut competing = c.events.clone();
        for (i, &a) in c.exposure[0].iter().enumerate() {
            if a == Some(1) {
                c.events[0][i] = Some(event);
                competing[0][i] = Some(1 - event);
            }
        }
        c.competing = Some(competing);
        let report = run.run().unwrap();
        let SurvivalHorizonReport::SingleArm(h) = &report.horizon_results[1] else {
            unreachable!()
        };
        assert!((h.policy_ci.point - f64::from(event)).abs() < 1e-12);
    }
}

#[test]
fn early_event_cannot_mask_loss_of_every_remaining_survivor() {
    let mut run = support_case();
    run.cohort.events[0][1] = Some(1);
    let expected = "empty cumulative positive policy support through survival horizon 2";
    assert!(matches!(run.run(), Err(e) if e.to_string().contains(expected)));
}
