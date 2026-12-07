#![forbid(unsafe_code)]
use margot_data::*;
use std::collections::BTreeMap;

fn complete(waves: usize) -> ExposureCohortColumns {
    let n = 4;
    ExposureCohortColumns {
        participant_id: ["d", "b", "a", "c"].map(str::to_owned).to_vec(),
        cluster_id: None,
        baseline_population_weight: vec![1.0; n],
        exposure_domain: vec![1, 0],
        exposure: vec![vec![Some(0), Some(1), Some(0), Some(1)]; waves],
        exposure_continuous: None,
        covariates: BTreeMap::new(),
        history_map: (0..waves)
            .map(|t| (1..=t).map(|j| format!("A{j}")).collect())
            .collect(),
        weight_dependencies: Vec::new(),
        observation_masks: ObservationMasks::Complete,
        original_missingness: (1..=waves)
            .map(|t| (format!("A{t}"), vec![Missingness::Recorded; n]))
            .collect(),
        observation_reason: Vec::new(),
        final_mask: None,
        final_observation_reason: None,
    }
}

#[test]
fn exposure_only_bounds_and_canonical_identity() {
    for waves in [1, MAX_OCCASIONS] {
        let c = ExposureCohort::new(complete(waves)).unwrap();
        let ids = c.baseline_rows().map(|row| row.id).collect::<Vec<_>>();
        assert_eq!(ids, ["a", "b", "c", "d"]);
        let folds = c.assign_folds(2, 42).unwrap();
        let part = folds.partition(0).unwrap();
        assert!(part
            .predict_on(Side::Validation, Role::Exposure(waves - 1))
            .is_ok());
        assert!(part
            .predict_on(Side::Validation, Role::Observation(waves - 1))
            .is_err());
        assert!(part.predict_on(Side::Validation, Role::Outcome(0)).is_err());
    }
    assert!(ExposureCohort::new(complete(0)).is_err());
    assert!(ExposureCohort::new(complete(MAX_OCCASIONS + 1)).is_err());
}

#[test]
fn exposure_complete_and_all_true_explicit_have_the_same_prefix_digest() {
    let c = complete(2);
    let expected = ExposureCohort::new(c.clone()).unwrap().content_digest();
    let mut explicit = c.clone();
    explicit.observation_masks = ObservationMasks::Explicit {
        masks: vec![vec![true; 4]; 2],
    };
    explicit.observation_reason = vec![vec![ObservationReason::Observed; 4]];
    assert_eq!(
        ExposureCohort::new(explicit.clone())
            .unwrap()
            .content_digest(),
        expected
    );
    explicit.observation_reason[0][0] = ObservationReason::Death;
    assert!(ExposureCohort::new(explicit.clone()).is_err());
    explicit.observation_reason[0][0] = ObservationReason::CompetingEvent;
    assert!(ExposureCohort::new(explicit).is_err());
    let mut missing = c;
    missing.exposure[1][0] = None;
    assert!(ExposureCohort::new(missing).is_err());
}

#[test]
fn omitted_missingness_and_observation_reason_match_explicit_defaults_bit_for_bit() {
    let mut explicit = complete(2);
    explicit.observation_masks = ObservationMasks::Explicit {
        masks: vec![vec![true; 4], vec![true, false, true, true]],
    };
    explicit.exposure[1][1] = None;
    explicit.original_missingness.get_mut("A2").unwrap()[1] = Missingness::Unknown;
    explicit.observation_reason = vec![vec![
        ObservationReason::Observed,
        ObservationReason::Unknown,
        ObservationReason::Observed,
        ObservationReason::Observed,
    ]];
    let expected = ExposureCohort::new(explicit.clone())
        .unwrap()
        .content_digest();

    let mut omitted = explicit;
    omitted.original_missingness = BTreeMap::new();
    omitted.observation_reason = Vec::new();
    assert_eq!(
        ExposureCohort::new(omitted).unwrap().content_digest(),
        expected
    );
}
