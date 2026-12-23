#![forbid(unsafe_code)]
use margot_data::*;
use std::collections::{BTreeMap, BTreeSet};

fn columns() -> CohortColumns {
    let n = 12;
    let ids: Vec<_> = (0..n).map(|i| format!("p{i:02}")).collect();
    let exposure: Vec<_> = (0..n).map(|i| Some((i % 3) as i32)).collect();
    let covariates = ["W", "late"]
        .into_iter()
        .zip([Stage::First, Stage::Second])
        .map(|(name, available)| {
            (
                name.to_owned(),
                Covariate {
                    available,
                    values: (0..n).map(|i| Some(i as f64)).collect(),
                },
            )
        })
        .collect();
    CohortColumns {
        participant_id: ids,
        cluster_id: Some((0..n).map(|i| format!("c{}", i / 2)).collect()),
        baseline_population_weight: vec![1.0; n],
        exposure_domain: vec![0, 1, 2],
        exposure: [exposure.clone(), exposure],
        covariates,
        history_map: [
            vec!["W".into()],
            vec!["W".into(), "A1".into(), "late".into()],
        ],
        weight_dependencies: vec!["W".into()],
        observation_masks: [vec![true; n], vec![true; n], vec![true; n]],
        original_missingness: ["W", "late", "A1", "A2", "Y"]
            .into_iter()
            .map(|s| (s.into(), vec![Missingness::Recorded; n]))
            .collect(),
        observation_reason: [
            vec![ObservationReason::Observed; n],
            vec![ObservationReason::Observed; n],
        ],
        outcome: (0..n).map(|i| Some(2.0 * i as f64)).collect(),
    }
}
fn snapshot(view: &TrainingView<'_>) -> Vec<(String, Vec<f64>, f64, f64)> {
    let p = view.predictors();
    (0..p.len())
        .map(|i| {
            (
                p.row_id(i).unwrap().into(),
                p.features(i).unwrap(),
                view.response()[i],
                view.weights()[i],
            )
        })
        .collect()
}
#[test]
fn split_identity_is_order_independent_cluster_safe_and_nested() {
    let c = PreparedCohort::new(columns()).unwrap();
    let s = assign_folds(&c, 3, 910).unwrap();
    assert_eq!(
        s.counts(),
        &[
            FoldCount { rows: 4, units: 2 },
            FoldCount { rows: 4, units: 2 },
            FoldCount { rows: 4, units: 2 }
        ]
    );
    let membership: BTreeMap<_, _> = s.membership().collect();
    for i in (0..12).step_by(2) {
        assert_eq!(
            membership[format!("p{i:02}").as_str()],
            membership[format!("p{:02}", i + 1).as_str()]
        );
    }
    let p = s.partition(0).unwrap();
    let inner = p.nested_folds(2, 910, "outer/0/inner").unwrap();
    assert_eq!(inner.membership().count(), 8);
    assert!(inner.membership().all(|(id, _)| membership[id] != 0));
    assert!(p.nested_folds(5, 910, "inner").is_err());
    assert!(s.partition(3).is_err());
    let mut reversed = columns();
    reversed.participant_id.reverse();
    reversed.cluster_id.as_mut().unwrap().reverse();
    // Measured values do not enter a split.
    let reversed = PreparedCohort::new(reversed).unwrap();
    assert_eq!(
        s.digest(),
        assign_folds(&reversed, 3, 910).unwrap().digest()
    );
}

#[test]
fn row_membership_digest_matches_the_canonical_digest() {
    use margot_core::encoding::{digest, ordered_digest};
    let mut raw = columns();
    raw.participant_id[0] = "ō\"2".into();
    for clustered in [true, false] {
        if !clustered {
            raw.cluster_id = None;
        }
        let cohort = PreparedCohort::new(raw.clone()).unwrap();
        let split = assign_folds(&cohort, 3, 910).unwrap();
        let membership: BTreeMap<_, _> = split.membership().collect();
        let mut rows: Vec<(&String, &str, u16)> = raw
            .participant_id
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let unit = raw
                    .cluster_id
                    .as_ref()
                    .map_or(id.as_str(), |v| v[i].as_str());
                (id, unit, membership[id.as_str()])
            })
            .collect();
        rows.sort_unstable_by_key(|row| row.0);
        assert_eq!(digest(&rows), ordered_digest(&rows));
        assert_eq!(split.row_digest(), digest(&rows));
    }
}

#[test]
fn stage_one_targets_require_the_same_ids_in_the_same_order() {
    use margot_core::encoding::ordered_digest;
    let cohort = PreparedCohort::new(columns()).unwrap();
    let split = assign_folds(&cohort, 3, 910).unwrap().partition(0).unwrap();
    let mut ids: Vec<_> = split
        .baseline_rows(Side::Training)
        .filter(|r| r.observed[1])
        .map(|r| r.id)
        .collect();
    let values: Vec<_> = (0..ids.len()).map(|i| i as f64).collect();
    let digest = ordered_digest(&ids);
    assert_eq!(
        split
            .stage_one_training(&values, &digest)
            .unwrap()
            .response(),
        values
    );
    assert!(split.stage_one_training(&values[1..], &digest).is_err());
    ids.swap(0, 1);
    assert!(split
        .stage_one_training(&values, &ordered_digest(&ids))
        .is_err());
}
#[test]
fn outer_holdout_and_post_decision_mutations_cannot_reach_training() {
    let c = PreparedCohort::new(columns()).unwrap();
    let f = assign_folds(&c, 3, 23).unwrap();
    let p = f.partition(1).unwrap();
    let role = Role::Exposure(Stage::First);
    let before = snapshot(&p.training(role, None).unwrap());
    let validation: BTreeSet<_> = f
        .membership()
        .filter(|(_, f)| *f == 1)
        .map(|(id, _)| id)
        .collect();
    let mut c2 = columns();
    for i in 0..c2.participant_id.len() {
        if validation.contains(c2.participant_id[i].as_str()) {
            c2.covariates.get_mut("W").unwrap().values[i] = Some(-999.0);
            c2.exposure[0][i] = Some(2);
            c2.baseline_population_weight[i] = 123.0;
            c2.observation_masks[1][i] = false;
            c2.observation_masks[2][i] = false;
            c2.observation_reason[0][i] = ObservationReason::Lost;
            c2.observation_reason[1][i] = ObservationReason::NotReached;
        }
        c2.covariates.get_mut("late").unwrap().values[i] = Some(88.0);
        c2.exposure[1][i] = Some(2);
        c2.outcome[i] = c2.observation_masks[2][i].then_some(-123.0);
    }
    let c2 = PreparedCohort::new(c2).unwrap();
    let f2 = assign_folds(&c2, 3, 23).unwrap();
    let p2 = f2.partition(1).unwrap();
    assert_eq!(f.digest(), f2.digest());
    let training = p2.training(role, None).unwrap();
    assert_eq!(before, snapshot(&training));
    let shared = training.predictors().shared_rows().unwrap();
    assert!(!format!("{shared:?}").contains("-999"));
    let held_out = p2.prediction(role).unwrap();
    assert_eq!(held_out.names(), &["W"]);
    assert_eq!(held_out.features(0).unwrap(), vec![-999.0]);
    assert!(held_out.features(held_out.len()).is_none());
    assert!(p2.prediction(Role::Exposure(Stage::Second)).is_err());
}
#[test]
fn censored_rows_are_retained_but_terminal_labels_require_r3() {
    let mut raw = columns();
    for i in (0..12).step_by(2) {
        raw.observation_masks[2][i] = false;
        raw.observation_reason[1][i] = ObservationReason::Lost;
        raw.outcome[i] = None;
        raw.original_missingness.get_mut("Y").unwrap()[i] = Missingness::AfterDropout;
    }
    let c = PreparedCohort::new(raw).unwrap();
    let p = assign_folds(&c, 3, 9).unwrap().partition(0).unwrap();
    let role = Role::Outcome(Stage::Second);
    let view = p.prediction(role).unwrap();
    assert_eq!(view.len(), 4);
    let policy = PolicySpec::new(vec![0, 1, 2], vec![0, 0, 1]).unwrap();
    for i in 0..view.len() {
        let observed = view.features(i).unwrap();
        let shifted = view.shifted_features(i, &policy).unwrap();
        assert_eq!(&observed[..3], &shifted[..3]);
        assert_eq!(shifted[3], (observed[3] - 1.0).max(0.0));
    }
    let score = p.scoring(role, None).unwrap();
    assert_eq!(score.response().len(), 2);
    assert_eq!(score.predictors().names(), &["W", "A1", "late", "A2"]);
    let q1 = Role::Outcome(Stage::First);
    assert!(p.training(q1, None).is_err());
    let targets = c.canonical_ids().map(|id| (id.to_owned(), -2.5)).collect();
    assert_eq!(
        p.training(q1, Some(&targets)).unwrap().response(),
        &[-2.5; 8]
    );
}
#[test]
fn check_cohort_contract_at_construction() {
    type Mutation = fn(&mut CohortColumns);
    let cases: &[Mutation] = &[
        |c| c.participant_id[0] = c.participant_id[1].clone(),
        |c| c.baseline_population_weight[0] = 0.0,
        |c| c.baseline_population_weight[0] = f64::INFINITY,
        |c| c.observation_masks[0][0] = false,
        |c| c.observation_masks[1][0] = false,
        |c| c.observation_reason[0][0] = ObservationReason::Death,
        |c| c.observation_reason[1][0] = ObservationReason::CompetingEvent,
        |c| c.history_map[0].push("late".into()),
        |c| c.history_map[0].push("Y".into()),
        |c| c.weight_dependencies.push("late".into()),
        |c| c.exposure_domain.push(1),
        |c| c.exposure[0][0] = Some(5),
        |c| c.outcome[0] = None,
        |c| c.covariates.get_mut("W").unwrap().values[0] = None,
        |c| {
            c.original_missingness.remove("W");
        },
        |c| {
            c.original_missingness.remove("Y");
        },
        |c| c.original_missingness.get_mut("Y").unwrap()[0] = Missingness::ItemMissing,
    ];
    for change in cases {
        let mut raw = columns();
        change(&mut raw);
        assert!(PreparedCohort::new(raw).is_err());
    }
}

#[test]
fn unreached_transition_has_its_own_reason() {
    let mut raw = columns();
    raw.observation_masks[1][0] = false;
    raw.observation_masks[2][0] = false;
    raw.outcome[0] = None;
    raw.observation_reason[0][0] = ObservationReason::Lost;
    for reason in [
        ObservationReason::Observed,
        ObservationReason::Lost,
        ObservationReason::Unknown,
    ] {
        raw.observation_reason[1][0] = reason;
        assert!(PreparedCohort::new(raw.clone()).is_err());
    }
    raw.observation_reason[1][0] = ObservationReason::NotReached;
    assert!(PreparedCohort::new(raw.clone()).is_ok());
    raw.observation_reason[0][0] = ObservationReason::NotReached;
    assert!(PreparedCohort::new(raw).is_err());
}
