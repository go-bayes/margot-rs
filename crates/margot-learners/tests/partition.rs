#![forbid(unsafe_code)]
use margot_data::*;
use margot_learners::*;

#[test]
fn prediction_and_scoring_use_the_same_held_out_ids_and_training_feature_order() {
    let n = 9;
    let measures = [Stage::First, Stage::Second];
    let c = PreparedCohort::new(CohortColumns {
        participant_id: (0..n).map(|i| format!("p{i}")).collect(),
        cluster_id: None,
        baseline_population_weight: (1..=n).map(|w| w as f64).collect(),
        exposure_domain: vec![1, 0, 2],
        exposure: std::array::from_fn(|_| (0..n).map(|i| Some((i % 3) as i32)).collect()),
        covariates: ["baseline", "later"]
            .into_iter()
            .zip(measures)
            .map(|(name, available)| {
                (
                    name.into(),
                    Covariate {
                        available,
                        values: (0..n).map(|i| Some(i as f64)).collect(),
                    },
                )
            })
            .collect(),
        history_map: [
            vec!["baseline".into()],
            vec!["baseline".into(), "A1".into(), "later".into()],
        ],
        weight_dependencies: vec!["baseline".into()],
        observation_masks: std::array::from_fn(|_| vec![true; n]),
        observation_reason: std::array::from_fn(|_| vec![ObservationReason::Observed; n]),
        original_missingness: ["A1", "A2", "Y", "baseline", "later"]
            .into_iter()
            .map(|s| (s.into(), vec![Missingness::Recorded; n]))
            .collect(),
        outcome: (0..n).map(|i| Some(2.0 * i as f64 - 5.0)).collect(),
    })
    .unwrap();
    let p = assign_folds(&c, 3, 874).unwrap().partition(0).unwrap();
    let role = Role::Outcome(Stage::Second);
    let train = p.training(role, None).unwrap();
    let x = DesignMatrix::from_view(train.predictors()).unwrap();
    let again = DesignMatrix::from_view(train.predictors()).unwrap();
    for i in 0..x.rows() {
        assert_eq!(x.row(i), train.predictors().features(i).unwrap());
        // both designs read the cohort's one copy.
        assert!(std::ptr::eq(x.row(i), again.row(i)));
    }
    let model = WeightedRidgeLearner
        .fit(
            FitRequest::from_training("outer/0/Q2", &ResponseKind::Real, &x, &train)
                .unwrap()
                .with_random_stream(71),
        )
        .unwrap();
    assert_eq!(model.diagnostics.request_source, "training_view");
    assert_eq!(model.diagnostics.random_stream, 71);
    let query = DesignMatrix::from_view(&p.prediction(role).unwrap()).unwrap();
    assert!(FitRequest::from_training("outer/0/Q2", &ResponseKind::Real, &query, &train).is_err());
    let score = p.scoring(role, None).unwrap();
    let mut count = 0;
    model
        .predict_rows(PredictRequest { features: &query }, |id, value| {
            assert_eq!(Some(id), score.predictors().row_id(count));
            assert!(value[0].is_finite());
            count += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(count, 3);
    let g = p.training(Role::Exposure(Stage::First), None).unwrap();
    let x = DesignMatrix::from_view(g.predictors()).unwrap();
    assert!(FitRequest::from_training(
        "outer/0/g1",
        &ResponseKind::Categorical(vec![0, 1, 2]),
        &x,
        &g
    )
    .is_err());
}
