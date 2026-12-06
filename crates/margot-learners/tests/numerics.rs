#![forbid(unsafe_code)]
use margot_learners::*;
use std::sync::atomic::AtomicBool;

fn matrix(rows: &[&[f64]]) -> DesignMatrix {
    let p = rows.first().map_or(0, |r| r.len());
    DesignMatrix::new(
        (0..rows.len()).map(|i| i.to_string()).collect(),
        (0..p).map(|j| format!("x{j}")).collect(),
        rows.iter().flat_map(|row| row.iter().copied()).collect(),
    )
    .unwrap()
}
fn close(x: f64, y: f64, tolerance: f64) {
    assert!((x - y).abs() < tolerance, "{x} vs {y} at {tolerance}");
}

// Seven classes, with p coefficients per non-reference class including the intercept.
// The reference probabilities use a separate dense Newton solve of the class-centred
// ridge score in R. The raw-unit score below checks every coefficient on all 257 rows.
fn check_raw_multinomial(p: usize, algorithm: &str, reference: [f64; 7]) {
    let n = 257;
    let x = DesignMatrix::new(
        (0..n).map(|i| i.to_string()).collect(),
        (0..p - 1).map(|j| format!("x{j}")).collect(),
        (0..n)
            .flat_map(|i| {
                (0..p - 1).map(move |j| {
                    let code = (i * (j + 3).pow(2) + (i * i % 257) * (j + 1)) % 257;
                    match j {
                        0 => (34 + code % 41) as f64,
                        1 => (50_000 + 250 * (code % 241)) as f64,
                        _ => (1 + code % 7) as f64,
                    }
                })
            })
            .collect(),
    )
    .unwrap();
    let kind = ResponseKind::Categorical((0..7).collect());
    let y: Vec<_> = (0..n).map(|i| (i % 7) as f64).collect();
    let w: Vec<_> = (0..n).map(|i| (1 + i % 4) as f64).collect();
    let controls = Controls {
        penalty: 0.1,
        tolerance: 1e-14,
        max_iterations: 79,
        standardize: false,
    };
    let request =
        FitRequest::unchecked_for_benchmark("raw-scale", &kind, &x, &y, &w).with_controls(controls);
    let model = WeightedMultinomialRidgeLearner.fit(request).unwrap();
    assert_eq!(model.coefficients().len(), 6 * p);
    assert_eq!(model.diagnostics.algorithm, algorithm);
    assert!((1..80).contains(&model.diagnostics.iterations));
    let budget = model.diagnostics.workspace_bound_bytes;
    assert!(matches!(
        WeightedMultinomialRidgeLearner.fit(request.with_workspace_bytes(budget - 1)),
        Err(FitError {
            failure: Failure::WorkspaceExceeded,
            ..
        })
    ));
    let probabilities = values(&model, &x);
    for (&fit, want) in probabilities[0].iter().zip(reference) {
        close(fit, want, 1e-9);
    }
    let beta = model.coefficients();
    let total: f64 = w.iter().sum();
    for j in 0..p {
        let centre = beta.chunks_exact(p).map(|b| b[j]).sum::<f64>() / 7.0;
        for a in 0..6 {
            let mut score = if j == 0 {
                0.0
            } else {
                controls.penalty * (beta[a * p + j] - centre)
            };
            for i in 0..n {
                let feature = if j == 0 { 1.0 } else { x.row(i)[j - 1] };
                let observed = f64::from(u8::from(i % 7 == a));
                score += w[i] / total * (probabilities[i][a] - observed) * feature;
            }
            close(score, 0.0, 1e-9);
        }
    }
}

#[test]
fn raw_multinomial_newton_converges_at_30_coefficients() {
    check_raw_multinomial(
        5,
        "multinomial_ridge_v1",
        [
            0.1573765721173074,
            0.1445651813057498,
            0.0430265917678161,
            0.2364264626067893,
            0.1128465446669315,
            0.180363721847281,
            0.1253949256881249,
        ],
    );
}

#[test]
fn raw_multinomial_lbfgs_converges_at_72_coefficients() {
    check_raw_multinomial(
        12,
        "multinomial_ridge_lbfgs_v1",
        [
            0.1317531543435526,
            0.161431250656008,
            0.0394398340585048,
            0.2189270088813594,
            0.2078162269372618,
            0.0709589092483407,
            0.1696736158749729,
        ],
    );
}

#[test]
fn mean_is_invariant_for_each_response_kind_and_logits_tolerate_collinearity() {
    let x = matrix(&[&[-1.0, -1.0], &[0.0, 0.0], &[1.0, 1.0], &[2.0, 2.0]]);
    let w = [0.25, 3.0, 1.0, 7.0];
    for (kind, y) in [
        (ResponseKind::Real, [2.0, -8.0, 3.5, 12.0]),
        (ResponseKind::Binary, [0.0, 1.0, 0.0, 1.0]),
        (
            ResponseKind::Categorical(vec![2, 1, 0]),
            [0.0, 1.0, 2.0, 0.0],
        ),
    ] {
        let original = fit(&WeightedMeanLearner, &x, &kind, &y, &w);
        for c in [1e-3, 1e3] {
            let other = fit(&WeightedMeanLearner, &x, &kind, &y, &w.map(|v| v * c));
            for (&a, &b) in original.coefficients().iter().zip(other.coefficients()) {
                close(a, b, 1e-10);
            }
        }
        let learner: &dyn Learner = match kind {
            ResponseKind::Real => continue,
            ResponseKind::Binary => &WeightedLogisticRidgeLearner,
            ResponseKind::Categorical(_) => &WeightedMultinomialRidgeLearner,
        };
        let model = fit(learner, &x, &kind, &y, &w);
        for block in model.coefficients().as_chunks::<3>().0 {
            close(block[1], block[2], 1e-10);
        }
    }
}

#[test]
fn nnls_can_remove_an_initially_active_candidate() {
    let x = matrix(&[&[3.0, 1.0], &[1.0, 0.0]]);
    let result = NormalisedNnlsCombiner
        .fit(&x, &[1.0, -0.2], &[1.0, 1.0])
        .unwrap();
    // Column 0 enters first. At (0,1), the residual gradient is (0.1,0).
    close(result.optimised[0], 0.0, 1e-12);
    close(result.optimised[1], 1.0, 1e-12);
    assert!(result.kkt_residual < 1e-9);
}
fn values(model: &FittedModel, x: &DesignMatrix) -> Vec<Vec<f64>> {
    model
        .predict(PredictRequest { features: x })
        .unwrap()
        .values
}
fn fit(
    learner: &dyn Learner,
    x: &DesignMatrix,
    kind: &ResponseKind,
    y: &[f64],
    w: &[f64],
) -> FittedModel {
    let r = FitRequest::unchecked_for_benchmark("test/fold/train", kind, x, y, w).with_controls(
        Controls {
            penalty: 0.25,
            standardize: false,
            ..Controls::default()
        },
    );
    learner.fit(r).unwrap()
}

#[test]
fn weighted_mean_rates_domain_order_and_rank_deficient_ridge() {
    let x = matrix(&[&[-1.0], &[1.0]]);
    let y = [-2.0, 4.0];
    let w = [1.0, 3.0];
    let real = ResponseKind::Real;
    let mean = fit(&WeightedMeanLearner, &x, &real, &y, &w);
    assert_eq!(values(&mean, &x), [vec![2.5], vec![2.5]]);
    let binary = fit(
        &WeightedMeanLearner,
        &x,
        &ResponseKind::Binary,
        &[1.0, 0.0],
        &w,
    );
    assert_eq!(values(&binary, &x)[0], [0.25]);
    let cat = fit(
        &WeightedMeanLearner,
        &x,
        &ResponseKind::Categorical(vec![3, 1, 9]),
        &[3.0, 9.0],
        &w,
    );
    assert_eq!(values(&cat, &x)[0], [0.25, 0.0, 0.75]);
    assert_eq!(cat.diagnostics.missing_classes, [1]);
    let ridge = fit(&WeightedRidgeLearner, &x, &real, &y, &w);
    // Weighted covariance 2.25, variance .75, mean x=.5, mean y=2.5.
    close(ridge.coefficients()[1], 2.25, 1e-12);
    close(ridge.coefficients()[0], 1.375, 1e-12);
    let duplicate = matrix(&[&[-1.0, -1.0], &[1.0, 1.0]]);
    let fit = fit(&WeightedRidgeLearner, &duplicate, &real, &y, &w);
    close(fit.coefficients()[1], fit.coefficients()[2], 1e-12);
    close(fit.coefficients()[1], 2.25 / (1.5 + 0.25), 1e-12);
}

#[test]
fn first_order_conditions_from_held_model_predictions_and_weight_invariance() {
    let x = matrix(&[
        &[-2.0, 1.0],
        &[-1.0, 0.0],
        &[0.0, 1.0],
        &[0.5, 0.0],
        &[1.0, -1.0],
        &[2.0, 1.0],
        &[3.0, 0.5],
        &[3.0, -0.5],
    ]);
    let w = [1.0, 0.2, 1.5, 0.0, 7.0, 2.0, 0.3, 3.0];
    let sum: f64 = w.iter().sum();
    let yr = [-4.0, 0.0, 2.0, 9.0, 3.0, -1.0, 7.0, 0.0];
    let yb = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let yc = [1.0, 2.0, 3.0, 3.0, 2.0, 2.0, 3.0, 1.0];
    let cases: [(&dyn Learner, ResponseKind, &[f64]); 3] = [
        (&WeightedRidgeLearner, ResponseKind::Real, &yr),
        (&WeightedLogisticRidgeLearner, ResponseKind::Binary, &yb),
        (
            &WeightedMultinomialRidgeLearner,
            ResponseKind::Categorical(vec![3, 1, 2]),
            &yc,
        ),
    ];
    for (learner, kind, y) in cases {
        let model = fit(learner, &x, &kind, y, &w);
        let beta = model.coefficients();
        let prediction = values(&model, &x);
        let width = x.names().len() + 1;
        let blocks = beta.len() / width;
        for a in 0..blocks {
            for j in 0..width {
                let mut score = 0.0;
                for (i, &weight) in w.iter().enumerate() {
                    let y = match &kind {
                        ResponseKind::Categorical(domain) => {
                            f64::from(u8::from(y[i] == f64::from(domain[a])))
                        }
                        _ => y[i],
                    };
                    let feature = if j == 0 { 1.0 } else { x.row(i)[j - 1] };
                    score += (weight / sum) * (prediction[i][a] - y) * feature;
                }
                if j > 0 {
                    let centre = match &kind {
                        ResponseKind::Categorical(domain) => {
                            (0..blocks).map(|b| beta[b * width + j]).sum::<f64>()
                                / domain.len() as f64
                        }
                        _ => 0.0,
                    };
                    score += 0.25 * (beta[a * width + j] - centre);
                }
                close(score, 0.0, 1e-9);
            }
        }
        for c in [1e3, 1e-3] {
            let wc = w.map(|v| v * c);
            let other = fit(learner, &x, &kind, y, &wc);
            for (&a, &b) in beta.iter().zip(other.coefficients()) {
                close(a, b, 1e-10);
            }
            for (a, b) in prediction
                .iter()
                .flatten()
                .zip(values(&other, &x).into_iter().flatten())
            {
                close(*a, b, 1e-10);
            }
        }
        if let ResponseKind::Categorical(_) = kind {
            for row in prediction {
                assert!(row.iter().all(|v| (0.0..=1.0).contains(v)));
                close(row.iter().sum(), 1.0, 1e-12);
            }
        }
    }
}
#[test]
fn intercept_only_rare_class_extreme_weights_and_out_of_range_logits() {
    let x = matrix(&[&[], &[], &[], &[]]);
    let w = [1e308, 1e308, 1e307, 1e300];
    let kind = ResponseKind::Categorical(vec![2, 0, 1]);
    let model = fit(
        &WeightedMultinomialRidgeLearner,
        &x,
        &kind,
        &[2.0, 2.0, 0.0, 1.0],
        &w,
    );
    let total = 2.0 + 0.1 + 1e-8;
    for (actual, expected) in
        values(&model, &x)[0]
            .iter()
            .zip([2.0 / total, 0.1 / total, 1e-8 / total])
    {
        close(*actual, expected, 1e-14);
    }
    assert_eq!(model.diagnostics.class_counts, [2, 1, 1]);
    let x = matrix(&[&[-1.0], &[-1.0], &[1.0], &[1.0]]);
    let binary = fit(
        &WeightedLogisticRidgeLearner,
        &x,
        &ResponseKind::Binary,
        &[0.0, 0.0, 1.0, 1.0],
        &[1.0; 4],
    );
    assert_eq!(
        values(&binary, &matrix(&[&[-1e6], &[1e6]])),
        [vec![0.0], vec![1.0]]
    );
}
#[test]
fn fail_explicitly_on_bad_requests_single_class_and_exhausted_iterations() {
    let x = matrix(&[&[0.0], &[1.0]]);
    let cat = ResponseKind::Categorical(vec![5, 6, 7]);
    let r = FitRequest::unchecked_for_benchmark("one-class", &cat, &x, &[5.0, 6.0], &[0.0, 1.0]);
    let error = WeightedMultinomialRidgeLearner.fit(r).unwrap_err();
    assert_eq!(error.task_identity, "one-class");
    assert_eq!(
        error.failure,
        Failure::MissingClasses {
            domain: vec![5, 6, 7],
            counts: vec![0, 1, 0],
            missing: vec![5, 7]
        }
    );
    let binary =
        |y, w| FitRequest::unchecked_for_benchmark("binary", &ResponseKind::Binary, &x, y, w);
    let r = binary(&[1.0, 1.0], &[0.0, 1.0]);
    assert_eq!(
        WeightedLogisticRidgeLearner.fit(r).unwrap_err().failure,
        Failure::OneClassBinary { observed: 1 }
    );
    assert_eq!(values(&WeightedMeanLearner.fit(r).unwrap(), &x)[0], [1.0]);
    let r = binary(&[0.0, 1.0], &[1.0, 1.0]).with_controls(Controls {
        max_iterations: 1,
        tolerance: 1e-15,
        ..Controls::default()
    });
    assert_eq!(
        WeightedLogisticRidgeLearner.fit(r).unwrap_err().failure,
        Failure::DidNotConverge
    );
    let r = binary(&[0.0, 1.0], &[0.0, 0.0]);
    assert_eq!(
        WeightedMeanLearner.fit(r).unwrap_err().failure,
        Failure::InvalidWeights
    );
    let r = binary(&[0.0, 1.0], &[1.0, -1.0]);
    assert!(WeightedMeanLearner.fit(r).is_err());
    let r = binary(&[1.0, 0.4], &[1.0, 1.0]);
    assert!(WeightedMeanLearner.fit(r).is_err());
    let r = binary(&[0.0, 1.0], &[1.0, 1.0]).with_workspace_bytes(1);
    assert!(matches!(
        WeightedLogisticRidgeLearner.fit(r).unwrap_err().failure,
        Failure::WorkspaceExceeded
    ));
    let cancelled = AtomicBool::new(true);
    let r = r.with_cancellation(&cancelled);
    assert_eq!(
        WeightedLogisticRidgeLearner.fit(r).unwrap_err().failure,
        Failure::Cancelled
    );
}
#[test]
fn column_schema_predictions_and_unsupported_responses() {
    let x = matrix(&[&[1.0], &[2.0]]);
    let real = ResponseKind::Real;
    let r = FitRequest::unchecked_for_benchmark("schema", &real, &x, &[2.0, 3.0], &[1.0, 1.0]);
    assert_eq!(
        WeightedLogisticRidgeLearner.fit(r).unwrap_err().failure,
        Failure::UnsupportedResponse
    );
    let model = WeightedRidgeLearner.fit(r).unwrap();
    let bad = DesignMatrix::new(vec!["a".into()], vec!["other".into()], vec![0.0]).unwrap();
    assert_eq!(
        model
            .predict(PredictRequest { features: &bad })
            .unwrap_err(),
        Failure::FeatureSchemaMismatch
    );
}

#[test]
fn nnls_and_simplex_solve_different_weighted_problems() {
    let x = matrix(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let y = [0.5, 0.4];
    for scale in [1.0, 1e3, 1e-3] {
        let w = [scale, 3.0 * scale];
        let nnls = NormalisedNnlsCombiner.fit(&x, &y, &w).unwrap();
        let simplex = SimplexCombiner.fit(&x, &y, &w).unwrap();
        for j in 0..2 {
            close(nnls.optimised[j], y[j], 1e-12);
            close(nnls.weights[j], y[j] / 0.9, 1e-12);
            close(simplex.weights[j], [0.575, 0.425][j], 1e-10);
        }
        // Equal partial derivatives for both positive simplex coefficients.
        close(
            0.25 * (simplex.weights[0] - y[0]),
            0.75 * (simplex.weights[1] - y[1]),
            1e-9,
        );
        close(simplex.weights.iter().sum(), 1.0, 1e-12);
        let combined = simplex
            .combine_probabilities(&[&[0.1, 0.9], &[0.7, 0.3]])
            .unwrap();
        close(combined[0], 0.575 * 0.1 + 0.425 * 0.7, 1e-10);
        assert!(simplex
            .combine_probabilities(&[&[0.4, 0.9], &[0.7, 0.3]])
            .is_err());
    }
    let nnls = NormalisedNnlsCombiner
        .fit(&x, &[-1.0, 3.0], &[1.0, 1.0])
        .unwrap();
    assert_eq!(nnls.weights, [0.0, 1.0]);
    close(nnls.optimised[1], 3.0, 1e-12);
    let simplex = SimplexCombiner.fit(&x, &[-1.0, 3.0], &[1.0, 1.0]).unwrap();
    assert_eq!(simplex.weights, [0.0, 1.0]);
    assert_eq!(
        NormalisedNnlsCombiner
            .fit(&x, &[-1.0, -2.0], &[1.0, 1.0])
            .unwrap_err(),
        Failure::AllZeroSolution
    );
}

#[test]
fn raw_scale_covariates_have_componentwise_stationary_fits() {
    let n = 2304;
    let rows: Vec<_> = (0..n)
        .map(|i| {
            let age = 34.0 + (i % 41) as f64;
            let income = 50_000.0 + ((137 * i) % 100_001) as f64;
            [age, income]
        })
        .collect();
    let x = matrix(&rows.iter().map(|r| r.as_slice()).collect::<Vec<_>>());
    let w: Vec<_> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
    let y: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| 0.25 * r[0] + 0.75 * r[1] + ((71 * i) % 13) as f64 - 6.0)
        .collect();
    let binary: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| u8::from(((i * 811 % 101) as f64) < 10.0 + r[1] / 2000.0) as f64)
        .collect();
    let classes: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let draw = (i * 61 % 101) as f64;
            if draw < r[0] / 2.0 {
                0.0
            } else if draw < 52.0 + r[1] / 10_000.0 {
                1.0
            } else {
                2.0
            }
        })
        .collect();
    let earnings: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, y)| y + ((i * 47) % 101) as f64 * 50.0)
        .collect();
    for model in [
        fit(
            &WeightedRidgeLearner,
            &x,
            &ResponseKind::Real,
            &earnings,
            &w,
        ),
        fit(
            &WeightedLogisticRidgeLearner,
            &x,
            &ResponseKind::Binary,
            &binary,
            &w,
        ),
        fit(
            &WeightedMultinomialRidgeLearner,
            &x,
            &ResponseKind::Categorical(vec![0, 1, 2]),
            &classes,
            &w,
        ),
    ] {
        assert_eq!(model.diagnostics.request_source, "unchecked_benchmark");
        assert!(model.diagnostics.relative_gradient_norm <= 1e-12);
    }
    for combo in [
        NormalisedNnlsCombiner.fit(&x, &y, &w),
        SimplexCombiner.fit(&x, &y, &w),
    ] {
        let combo = combo.unwrap();
        assert!(combo.relative_kkt_residual < 1e-12);
        close(combo.weights[1], 0.75, 0.002);
    }
}

#[test]
fn correlated_and_duplicate_candidates_reach_the_optimum_on_a_small_face() {
    // Centred orthogonal sign contrasts separate four nearly identical 1–7 predictions.
    let rows: Vec<_> = (0..128)
        .map(|i| {
            let base = 1.1 + (i / 8) as f64 * 0.38;
            let signs = [1, 2, 4].map(|bit| if i & bit == 0 { -0.012 } else { 0.012 });
            [base, base + signs[0], base + signs[1], base + signs[2]]
        })
        .collect();
    let x = matrix(&rows.iter().map(|r| r.as_slice()).collect::<Vec<_>>());
    let target = [0.1, 0.2, 0.3, 0.4];
    let y: Vec<_> = rows
        .iter()
        .map(|r| r.iter().zip(target).map(|(x, b)| x * b).sum())
        .collect();
    let weights = vec![1.0; rows.len()];
    let combo = SimplexCombiner.fit(&x, &y, &weights).unwrap();
    for (b, want) in combo.weights.iter().zip(target) {
        close(*b, want, 1e-10);
    }
    assert!(combo.relative_kkt_residual < 1e-12 && combo.iterations <= 4);

    for eps in [0.0, 1e-13] {
        let duplicate: Vec<_> = rows
            .iter()
            .map(|r| [r[0], r[0] + eps * (r[2] - r[0]), r[1]])
            .collect();
        let x = matrix(&duplicate.iter().map(|r| r.as_slice()).collect::<Vec<_>>());
        let y: Vec<_> = rows.iter().map(|r| 0.3 * r[0] + 0.7 * r[1]).collect();
        for combo in [
            SimplexCombiner.fit(&x, &y, &weights),
            NormalisedNnlsCombiner.fit(&x, &y, &weights),
        ] {
            let combo = combo.unwrap();
            assert!(combo.relative_kkt_residual < 1e-12 && combo.iterations <= 5);
            close(combo.weights[2], 0.7, 1e-10);
        }
    }
}

#[test]
fn binary_combinations_validate_each_scalar_probability() {
    let x = matrix(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let combo = SimplexCombiner.fit(&x, &[0.25, 0.75], &[1.0, 1.0]).unwrap();
    close(
        combo.combine_probabilities(&[&[0.0], &[0.8]]).unwrap()[0],
        0.6,
        1e-12,
    );
    for invalid in [f64::NAN, 1.01, -0.01] {
        assert!(combo.combine_probabilities(&[&[invalid], &[0.5]]).is_err());
    }
    assert!(combo.combine_probabilities(&[&[0.3], &[0.4, 0.6]]).is_err());
}

#[test]
fn ordinal_score_in_cutpoint_coordinates_and_binary_equivalence() {
    let levels = [4, 1, 8];
    for p in [2, 25] {
        let n = 135;
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            (0..n)
                .flat_map(|i| (0..p).map(move |j| ((i * (j + 1) + j * j) as f64).cos()))
                .collect(),
        )
        .unwrap();
        let w: Vec<_> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
        let y: Vec<_> = (0..n)
            .map(|i| f64::from(levels[(i / 3 + i % 5) % 3]))
            .collect();
        let total = w.iter().sum::<f64>();
        let kind = ResponseKind::Categorical(levels.to_vec());
        let model = fit(&WeightedProportionalOddsLearner, &x, &kind, &y, &w);
        let b = model.coefficients();
        assert!(b[0] < b[1]);
        let probs = values(&model, &x);
        // Differentiate the observed category probability directly in physical cutpoints.
        let mut score = vec![0.0; p + 2];
        for (i, pr) in probs.iter().enumerate() {
            let c = levels.iter().position(|v| f64::from(*v) == y[i]).unwrap();
            assert!(pr.iter().all(|x| *x > 0.0));
            close(pr.iter().sum(), 1.0, 1e-12);
            let cdf = [pr[0], pr[0] + pr[1]];
            assert!(cdf[0] < cdf[1]);
            let mut location = 0.0;
            for j in 0..2 {
                let sign = if c == j {
                    -1.0
                } else if c == j + 1 {
                    1.0
                } else {
                    0.0
                };
                let term = w[i] / total * sign * cdf[j] * (1.0 - cdf[j]) / pr[c];
                score[j] += term;
                location -= term;
            }
            for (s, v) in score[2..].iter_mut().zip(x.row(i)) {
                *s += location * v;
            }
        }
        for (s, beta) in score[2..].iter_mut().zip(&b[2..]) {
            *s += 0.25 * beta;
        }
        assert!(score.iter().all(|g| g.abs() < 1e-10), "{score:?}");
        let scaled = fit(
            &WeightedProportionalOddsLearner,
            &x,
            &kind,
            &y,
            &w.iter().map(|v| 7.0 * v).collect::<Vec<_>>(),
        );
        for (&a, &b) in scaled.coefficients().iter().zip(b) {
            close(a, b, 1e-10);
        }
        let yb: Vec<_> = y.iter().map(|v| f64::from(u8::from(*v == 4.0))).collect();
        let binary = fit(
            &WeightedLogisticRidgeLearner,
            &x,
            &ResponseKind::Binary,
            &yb,
            &w,
        );
        let ordinal = fit(
            &WeightedProportionalOddsLearner,
            &x,
            &ResponseKind::Categorical(vec![0, 1]),
            &yb,
            &w,
        );
        for (a, b) in values(&binary, &x).iter().zip(values(&ordinal, &x)) {
            close(a[0], b[1], 1e-10);
        }
    }
}
#[test]
fn ordinal_handles_missing_classes_with_two_active_and_rejects_single_active() {
    let x = matrix(&[&[], &[], &[]]);
    let kind = ResponseKind::Categorical(vec![8, 3, 6, 9]);
    let r = FitRequest::unchecked_for_benchmark(
        "ordinal",
        &kind,
        &x,
        &[8.0, 3.0, 6.0],
        &[1.0, 0.0, 2.0],
    );
    let fitted = WeightedProportionalOddsLearner.fit(r).unwrap();
    assert_eq!(fitted.diagnostics.class_domain, vec![8, 3, 6, 9]);
    assert_eq!(fitted.diagnostics.class_counts, vec![1, 0, 1, 0]);
    assert_eq!(fitted.diagnostics.missing_classes, vec![3, 9]);
    for row in values(&fitted, &x) {
        assert_eq!(row.len(), 4);
        assert_eq!(row[1], 0.0);
        assert_eq!(row[3], 0.0);
        close(row[0], 1.0 / 3.0, 1e-10);
        close(row[2], 2.0 / 3.0, 1e-10);
    }
    // Fewer than two observed classes still fails closed with MissingClasses.
    let single = FitRequest::unchecked_for_benchmark(
        "ordinal-single",
        &kind,
        &x,
        &[8.0, 3.0, 6.0],
        &[1.0, 0.0, 0.0],
    );
    assert_eq!(
        WeightedProportionalOddsLearner
            .fit(single)
            .unwrap_err()
            .failure,
        Failure::MissingClasses {
            domain: vec![8, 3, 6, 9],
            counts: vec![1, 0, 0, 0],
            missing: vec![3, 6, 9],
        }
    );
}

#[test]
fn raw_ordinal_lbfgs_recovers_the_same_known_optimum_after_centring() {
    let p = 20;
    let cuts = [-1.6, -1.1, -0.4, 0.25, 0.8, 1.5];
    let kind = ResponseKind::Categorical((0..7).collect());
    let mut scales = vec![2.0; p];
    scales[..2].copy_from_slice(&[8000.0, 10.0]);
    let mut offsets = vec![4.0; p];
    offsets[..2].copy_from_slice(&[80000.0, 45.0]);
    let effects: Vec<_> = (0..p)
        .map(|j| if j % 2 == 0 { 0.3 } else { -0.25 })
        .collect();
    let mut centred = Vec::new();
    let mut raw = Vec::new();
    let mut labels = Vec::new();
    let mut weights = Vec::new();
    // At each design point the seven case weights equal the exact model probabilities.
    for j in 0..p {
        for sign in [-1.0, 1.0] {
            let mut row = vec![0.0; p];
            row[j] = sign * scales[j];
            let mut lower = 0.0;
            for (c, upper) in cuts
                .iter()
                .map(|cut| 1.0 / (1.0 + f64::exp(sign * effects[j] - cut)))
                .chain([1.0])
                .enumerate()
            {
                centred.extend_from_slice(&row);
                raw.extend(row.iter().zip(&offsets).map(|(x, offset)| x + offset));
                labels.push(c as f64);
                weights.push(upper - lower);
                lower = upper;
            }
        }
    }
    let location_shift: f64 = offsets
        .iter()
        .zip(&effects)
        .zip(&scales)
        .map(|((offset, effect), scale)| offset * effect / scale)
        .sum();
    assert!(location_shift.abs() > 1.0);
    for (data, shift) in [(centred, 0.0), (raw, location_shift)] {
        let x = DesignMatrix::new(
            (0..labels.len()).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            data,
        )
        .unwrap();
        let request =
            FitRequest::unchecked_for_benchmark("raw ordinal", &kind, &x, &labels, &weights)
                .with_controls(Controls {
                    penalty: 0.0,
                    tolerance: 1e-13,
                    max_iterations: 79,
                    standardize: false,
                });
        let fitted = WeightedProportionalOddsLearner.fit(request).unwrap();
        assert_eq!(fitted.diagnostics.algorithm, "proportional_odds_lbfgs_v1");
        for (cut, expected) in fitted.coefficients()[..6].iter().zip(cuts) {
            close(*cut, expected + shift, 1e-8);
        }
        for ((beta, scale), expected) in
            fitted.coefficients()[6..].iter().zip(&scales).zip(&effects)
        {
            close(beta * scale, *expected, 1e-8);
        }
    }
}

#[test]
fn unpenalised_lbfgs_ignores_constant_nonzero_columns() {
    // With three classes, 33 slopes put both solvers above their Newton limits.
    let p = 33;
    let mut data = Vec::new();
    let mut labels = Vec::new();
    let mut weights = Vec::new();
    for x in [-1.0, 1.0] {
        let mut lower = 0.0;
        for (c, upper) in [-0.7, 0.5]
            .iter()
            .map(|cut| 1.0 / (1.0 + f64::exp(0.4 * x - cut)))
            .chain([1.0])
            .enumerate()
        {
            data.push(x);
            data.extend(std::iter::repeat_n(7.0, p - 1));
            labels.push(c as f64);
            weights.push(upper - lower);
            lower = upper;
        }
    }
    let x = DesignMatrix::new(
        (0..labels.len()).map(|i| i.to_string()).collect(),
        (0..p).map(|j| format!("x{j}")).collect(),
        data,
    )
    .unwrap();
    let kind = ResponseKind::Categorical(vec![0, 1, 2]);
    let r = FitRequest::unchecked_for_benchmark("constant columns", &kind, &x, &labels, &weights)
        .with_controls(Controls {
            penalty: 0.0,
            ..Controls::default()
        });
    for learner in [
        &WeightedMultinomialRidgeLearner as &dyn Learner,
        &WeightedProportionalOddsLearner,
    ] {
        let model = learner.fit(r).unwrap();
        assert!(model.diagnostics.algorithm.contains("lbfgs"));
        for (i, row) in values(&model, &x).iter().enumerate() {
            for (&actual, &expected) in row.iter().zip(&weights[(i / 3) * 3..]) {
                close(actual, expected, 1e-9);
            }
        }
    }
}

#[test]
fn elastic_net_path_matches_independent_subgradient_and_ridge_limit() {
    let n = 64;
    // Orthogonal signed contrasts, unequal weights on an independent bit.
    let x = DesignMatrix::new(
        (0..n).map(|i| i.to_string()).collect(),
        (0..4).map(|j| format!("x{j}")).collect(),
        (0..n)
            .flat_map(|i| (0..4).map(move |j| if i & (1 << j) == 0 { -1.0 } else { 1.0 }))
            .collect(),
    )
    .unwrap();
    let w: Vec<_> = (0..n).map(|i| 1.0 + (i / 16) as f64).collect();
    let y: Vec<_> = (0..n)
        .map(|i| 7.0 + 3.0 * x.row(i)[1] - 2.0 * x.row(i)[3])
        .collect();
    let real = ResponseKind::Real;
    let req = FitRequest::unchecked_for_benchmark("sparse", &real, &x, &y, &w);
    for alpha in [0.4, 1.0] {
        let solver = WeightedElasticNetLearner {
            alpha,
            standardize: false,
        };
        let path = solver.fit_path(req, &[3.1, 0.75, 0.1]).unwrap();
        for (model, lambda) in path.iter().zip([3.1, 0.75, 0.1]) {
            let b = model.coefficients();
            let pred = values(model, &x);
            let total = w.iter().sum::<f64>();
            for (j, &coefficient) in b.iter().enumerate() {
                let grad: f64 = (0..n)
                    .map(|i| {
                        w[i] / total
                            * (pred[i][0] - y[i])
                            * if j == 0 { 1.0 } else { x.row(i)[j - 1] }
                    })
                    .sum();
                if j == 0 {
                    close(grad, 0.0, 1e-11);
                } else if coefficient == 0.0 {
                    assert!(grad.abs() <= lambda * alpha + 1e-11);
                } else {
                    close(
                        grad + lambda * (1.0 - alpha) * coefficient
                            + lambda * alpha * coefficient.signum(),
                        0.0,
                        1e-11,
                    );
                }
            }
        }
        let b = path.last().unwrap().coefficients();
        assert_eq!([b[1], b[3]], [0.0, 0.0]);
        assert!(b[2] > 0.0 && b[4] < 0.0);
        let scaled: Vec<_> = w.iter().map(|v| v * 19.5).collect();
        let rescaled = solver
            .fit(
                FitRequest::unchecked_for_benchmark("scaled", &real, &x, &y, &scaled)
                    .with_controls(Controls {
                        penalty: 0.1,
                        ..Controls::default()
                    }),
            )
            .unwrap();
        for (&a, &b) in rescaled.coefficients().iter().zip(b) {
            close(a, b, 1e-12);
        }
    }
    let ridge = WeightedRidgeLearner.fit(req).unwrap();
    let limit = WeightedElasticNetLearner {
        alpha: 1e-13,
        standardize: false,
    }
    .fit(req)
    .unwrap();
    for (&a, &b) in limit.coefficients().iter().zip(ridge.coefficients()) {
        close(a, b, 1e-11);
    }
}

#[test]
fn standardised_solution_maps_to_raw_features_and_uses_training_scale() {
    let x = matrix(&[&[8.0, 42.0], &[8.0, 42.0], &[14.0, 42.0], &[14.0, 42.0]]);
    // Weighted training mean 12.5, SD sqrt(6.75), signal slope 2.
    let y = [18.0, 18.0, 30.0, 30.0];
    let solver = WeightedElasticNetLearner {
        alpha: 1.0,
        standardize: true,
    };
    let model = fit(&solver, &x, &ResponseKind::Real, &y, &[1.0, 1.0, 3.0, 3.0]);
    let slope = 2.0 - 0.25 / 6.75_f64.sqrt();
    close(model.coefficients()[1], slope, 1e-11);
    close(model.coefficients()[0], 27.0 - 12.5 * slope, 1e-11);
    assert_eq!(model.coefficients()[2], 0.0);
    let one = values(&model, &matrix(&[&[16.0, 42.0]]));
    let extreme = values(&model, &matrix(&[&[16.0, 42.0], &[1e90, -1e99]]));
    assert_eq!(one[0], extreme[0]);
    close(one[0][0], 27.0 + 3.5 * slope, 1e-11);
}

#[test]
fn standardised_glm_solvers_are_affine_invariant_and_stable_at_light_penalty() {
    let n = 180;
    let mut base_data = Vec::with_capacity(n * 4);
    let mut scaled_data = Vec::with_capacity(n * 4);
    let scales = [1e-5, 1e6, 1.0, 1.0];
    let shifts = [-42.0, 1e7, 0.0, 9.5];
    let mut y_real = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut y_cat = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let u = ((i * 37 + 13) % 97) as f64 / 97.0 - 0.5;
        let v = ((i * 53 + 7) % 89) as f64 / 89.0 - 0.5;
        let rare_ind = if i % 20 == 0 { 1.0 } else { 0.0 };
        let constant = 3.25;
        let row = [u, v, rare_ind, constant];
        base_data.extend_from_slice(&row);
        for j in 0..4 {
            scaled_data.push(row[j] * scales[j] + shifts[j]);
        }
        let lin = 0.8 * u - 1.1 * v + 1.5 * rare_ind;
        let noise = ((i * 19 + 5) % 11) as f64 / 11.0 - 0.5;
        y_real.push(2.0 + lin + 0.4 * noise);
        y_bin.push(if lin + 0.9 * noise > 0.15 { 1.0 } else { 0.0 });
        y_cat.push(if lin + 0.7 * noise < -0.3 {
            0.0
        } else if lin + 0.7 * noise < 0.25 {
            1.0
        } else {
            2.0
        });
        w.push(1.0 + (i % 5) as f64 * 0.5);
    }
    let names: Vec<String> = (0..4).map(|j| format!("x{j}")).collect();
    let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
    let x_base = DesignMatrix::new(ids.clone(), names.clone(), base_data).unwrap();
    let x_scaled = DesignMatrix::new(ids, names, scaled_data).unwrap();
    let controls = Controls {
        penalty: 1e-4,
        tolerance: 1e-12,
        max_iterations: 150,
        standardize: true,
    };
    let cat_kind = ResponseKind::Categorical(vec![0, 1, 2]);
    for (learner, kind, y) in [
        (
            &WeightedRidgeLearner as &dyn Learner,
            &ResponseKind::Real,
            &y_real,
        ),
        (
            &WeightedLogisticRidgeLearner as &dyn Learner,
            &ResponseKind::Binary,
            &y_bin,
        ),
        (
            &WeightedMultinomialRidgeLearner as &dyn Learner,
            &cat_kind,
            &y_cat,
        ),
        (
            &WeightedProportionalOddsLearner as &dyn Learner,
            &cat_kind,
            &y_cat,
        ),
    ] {
        let m_base = learner
            .fit(
                FitRequest::unchecked_for_benchmark("base", kind, &x_base, y, &w)
                    .with_controls(controls),
            )
            .unwrap();
        let m_scaled = learner
            .fit(
                FitRequest::unchecked_for_benchmark("scaled", kind, &x_scaled, y, &w)
                    .with_controls(controls),
            )
            .unwrap();
        let p_base = values(&m_base, &x_base);
        let p_scaled = values(&m_scaled, &x_scaled);
        for (a, b) in p_base.iter().zip(&p_scaled) {
            for (&va, &vb) in a.iter().zip(b) {
                close(va, vb, 1e-8);
            }
        }
    }

    // Complete separation + exact collinearity remain finite and convergent at penalty = 1e-4.
    let mut sep_rows = Vec::with_capacity(60 * 3);
    let mut sep_y = Vec::with_capacity(60);
    for i in 0..60 {
        let z = (i as f64 - 29.5) / 10.0;
        sep_rows.extend_from_slice(&[z, 2.0 * z + 5.0, 1.0]);
        sep_y.push(if z > 0.0 { 1.0 } else { 0.0 });
    }
    let x_sep = DesignMatrix::new(
        (0..60).map(|i| i.to_string()).collect(),
        vec!["a".into(), "collinear".into(), "const".into()],
        sep_rows,
    )
    .unwrap();
    let sep_w = vec![1.0; 60];
    let sep_fit = WeightedLogisticRidgeLearner
        .fit(
            FitRequest::unchecked_for_benchmark(
                "sep",
                &ResponseKind::Binary,
                &x_sep,
                &sep_y,
                &sep_w,
            )
            .with_controls(controls),
        )
        .unwrap();
    assert!(sep_fit.coefficients().iter().all(|v| v.is_finite()));
    assert_eq!(sep_fit.coefficients()[3], 0.0);
}

#[test]
fn standardised_solvers_preserve_precision_under_extreme_shifts_and_scales() {
    let default_controls = Controls::default();
    assert_eq!(default_controls.penalty, 1e-4);
    assert!(default_controls.standardize);

    // Exact reproduction of extreme mean offset (1e16 + x, even integers are exact at ULP(1e16)=2)
    // and extreme scale (1e-200 * x, 1e200 * x) where raw unscaling would otherwise suffer
    // catastrophic cancellation or variance underflow.
    let xs = [-4.0_f64, -2.0, 0.0, 2.0, 4.0, -2.0, 2.0, 4.0, -4.0];
    let y_real = [-3.75_f64, -1.75, 0.25, 2.25, 4.25, -1.25, 1.75, 3.75, -4.25];
    let y_bin = [0.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let y_cat = [0.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 0.0];
    let w = [1.0, 1.5, 1.0, 0.8, 1.2, 1.0, 1.0, 0.9, 1.1];
    let cat_kind = ResponseKind::Categorical(vec![0, 1, 2]);
    let ids: Vec<String> = (0..xs.len()).map(|i| i.to_string()).collect();

    let x_base = DesignMatrix::new(ids.clone(), vec!["x".into()], xs.to_vec()).unwrap();
    // 1e16 + x shifts the predictor to 16 digits of offset while preserving exact differences on [-2, 2].
    let x_offset = DesignMatrix::new(
        ids.clone(),
        vec!["x".into()],
        xs.iter().map(|&v| 1e16_f64 + v).collect(),
    )
    .unwrap();
    let x_tiny = DesignMatrix::new(
        ids.clone(),
        vec!["x".into()],
        xs.iter().map(|&v| 1e-200_f64 * v).collect(),
    )
    .unwrap();
    let x_huge = DesignMatrix::new(
        ids,
        vec!["x".into()],
        xs.iter().map(|&v| 1e200_f64 * v).collect(),
    )
    .unwrap();

    let elastic = WeightedElasticNetLearner {
        alpha: 0.5,
        standardize: true,
    };
    let cases: [(&dyn Learner, &ResponseKind, &[f64]); 5] = [
        (&WeightedRidgeLearner, &ResponseKind::Real, &y_real),
        (&elastic, &ResponseKind::Real, &y_real),
        (&WeightedLogisticRidgeLearner, &ResponseKind::Binary, &y_bin),
        (&WeightedMultinomialRidgeLearner, &cat_kind, &y_cat),
        (&WeightedProportionalOddsLearner, &cat_kind, &y_cat),
    ];

    for (learner, kind, y) in cases {
        let base_model = learner
            .fit(
                FitRequest::unchecked_for_benchmark("base", kind, &x_base, y, &w)
                    .with_controls(default_controls),
            )
            .unwrap();
        let base_pred = values(&base_model, &x_base);
        for (label, x_alt) in [
            ("offset_1e16", &x_offset),
            ("tiny_1e-200", &x_tiny),
            ("huge_1e200", &x_huge),
        ] {
            let alt_model = learner
                .fit(
                    FitRequest::unchecked_for_benchmark(label, kind, x_alt, y, &w)
                        .with_controls(default_controls),
                )
                .unwrap();
            let alt_pred = values(&alt_model, x_alt);
            for (a, b) in base_pred.iter().zip(&alt_pred) {
                for (&va, &vb) in a.iter().zip(b) {
                    close(va, vb, 1e-10);
                }
            }
        }
    }
}

#[test]
fn ridge_and_elastic_preserve_precision_under_response_translation_and_mixed_columns() {
    let n = 16usize;
    let ids: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
    let w: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 7) % 11) as f64 * 0.3).collect();
    let mut base_rows = Vec::with_capacity(n * 4);
    let mut mixed_rows = Vec::with_capacity(n * 4);
    let mut y_base = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut y_cat = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) - 7.5;
        // Multiples of 2.0 are represented exactly at 1e16 (ULP(1e16) == 2.0).
        let x0 = ((i as i64) - 8) as f64 * 2.0;
        let x1 = (t * 0.7).sin();
        let x2 = if i % 3 == 0 { 1.0 } else { -0.5 };
        let x3 = (t * 0.3).cos() + 0.1 * t;
        base_rows.extend_from_slice(&[x0, x1, x2, x3]);
        mixed_rows.extend_from_slice(&[1e16_f64 + x0, 1e-100_f64 * x1, 1e100_f64 * x2, x3]);
        let y = 1.2 + 0.25 * x0 - 0.6 * x1 + 0.4 * x2 + 0.3 * x3;
        y_base.push(y);
        y_bin.push(if y > 1.0 { 1.0 } else { 0.0 });
        y_cat.push(if y < 0.0 {
            0.0
        } else if y < 2.2 {
            1.0
        } else {
            2.0
        });
    }
    let names: Vec<String> = (0..4).map(|j| format!("x{j}")).collect();
    let x_base = DesignMatrix::new(ids.clone(), names.clone(), base_rows).unwrap();
    let x_mixed = DesignMatrix::new(ids.clone(), names.clone(), mixed_rows).unwrap();
    let cat_kind = ResponseKind::Categorical(vec![0, 1, 2]);
    let default_controls = Controls::default();

    // All 5 GLM solvers on 4-column mixed-scale/offset design.
    let elastic = WeightedElasticNetLearner {
        alpha: 0.5,
        standardize: true,
    };
    let all_five: [(&dyn Learner, &ResponseKind, &[f64]); 5] = [
        (&WeightedRidgeLearner, &ResponseKind::Real, &y_base),
        (&elastic, &ResponseKind::Real, &y_base),
        (&WeightedLogisticRidgeLearner, &ResponseKind::Binary, &y_bin),
        (&WeightedMultinomialRidgeLearner, &cat_kind, &y_cat),
        (&WeightedProportionalOddsLearner, &cat_kind, &y_cat),
    ];
    for (learner, kind, y) in all_five {
        let base_m = learner
            .fit(
                FitRequest::unchecked_for_benchmark("m4_base", kind, &x_base, y, &w)
                    .with_controls(default_controls),
            )
            .unwrap();
        let alt_m = learner
            .fit(
                FitRequest::unchecked_for_benchmark("m4_mixed", kind, &x_mixed, y, &w)
                    .with_controls(default_controls),
            )
            .unwrap();
        for (a, b) in values(&base_m, &x_base)
            .iter()
            .zip(values(&alt_m, &x_mixed))
        {
            for (&va, &vb) in a.iter().zip(&b) {
                close(va, vb, 1e-10);
            }
        }
    }

    // Response translations (1e7 and 1e12) on both ridge (std & unstd) and elastic_net.
    let elastic_unstd = WeightedElasticNetLearner {
        alpha: 0.5,
        standardize: false,
    };
    let unstd_controls = Controls {
        standardize: false,
        ..default_controls
    };
    for (learner, ctrl, x_test) in [
        (
            &WeightedRidgeLearner as &dyn Learner,
            default_controls,
            &x_mixed,
        ),
        (
            &WeightedRidgeLearner as &dyn Learner,
            unstd_controls,
            &x_base,
        ),
        (&elastic as &dyn Learner, default_controls, &x_mixed),
        (&elastic_unstd as &dyn Learner, unstd_controls, &x_base),
    ] {
        let base_m = learner
            .fit(
                FitRequest::unchecked_for_benchmark(
                    "y_base",
                    &ResponseKind::Real,
                    x_test,
                    &y_base,
                    &w,
                )
                .with_controls(ctrl),
            )
            .unwrap();
        let base_pred = values(&base_m, x_test);
        for offset in [1e7_f64, 1e12_f64] {
            let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + offset).collect();
            let shifted_m = learner
                .fit(
                    FitRequest::unchecked_for_benchmark(
                        "y_shifted",
                        &ResponseKind::Real,
                        x_test,
                        &y_shifted,
                        &w,
                    )
                    .with_controls(ctrl),
                )
                .unwrap();
            let shifted_pred = values(&shifted_m, x_test);
            // At 1e12, f64 ULP is ~2e-4 so (pred - offset) preserves precision up to ~1e-3;
            // at 1e7, ULP is ~2e-9 so tolerance 1e-6 holds with huge margin.
            let tol = if offset > 1e9 { 1e-3 } else { 1e-7 };
            for (a, b) in base_pred.iter().zip(&shifted_pred) {
                close(a[0], b[0] - offset, tol);
            }
        }
    }

    // Partial Controls deserialization uses defaults for omitted fields.
    let partial: Controls = serde_json::from_str(r#"{"penalty": 1e-8}"#).unwrap();
    assert_eq!(partial.penalty, 1e-8);
    assert_eq!(partial.tolerance, Controls::default().tolerance);
    assert_eq!(partial.max_iterations, Controls::default().max_iterations);
    assert!(partial.standardize);
    let empty: Controls = serde_json::from_str("{}").unwrap();
    assert_eq!(empty.penalty, Controls::default().penalty);
    assert!(empty.standardize);
}

#[test]
fn simplex_combiner_and_tree_learners_are_translation_invariant_at_huge_origins() {
    // Two-row constant-vs-exact probe in both candidate orders across origins 0, 1e7, and 1e12.
    let w2 = [1.0, 1.0];
    for origin in [0.0_f64, 1e7_f64, 1e12_f64] {
        let y = [origin - 1.0, origin + 1.0];
        let p_mean_first = [origin, origin - 1.0, origin, origin + 1.0];
        let c1 = SimplexCombiner
            .fit_dense(&p_mean_first, 2, &y, &w2)
            .unwrap();
        assert!(!c1.combiner_fallback);
        assert!(
            (c1.weights[1] - 1.0).abs() < 1e-12 && c1.weights[0].abs() < 1e-12,
            "origin={origin} mean-first weights={:?}",
            c1.weights
        );
        let p_exact_first = [origin - 1.0, origin, origin + 1.0, origin];
        let c2 = SimplexCombiner
            .fit_dense(&p_exact_first, 2, &y, &w2)
            .unwrap();
        assert!(!c2.combiner_fallback);
        assert!(
            (c2.weights[0] - 1.0).abs() < 1e-12 && c2.weights[1].abs() < 1e-12,
            "origin={origin} exact-first weights={:?}",
            c2.weights
        );
    }

    // Noisy response translation invariance across forest, hist_gbm, xbart, and SimplexCombiner.
    let n = 120;
    let mut x_vals = Vec::with_capacity(n * 2);
    let mut y_base = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = ((i as f64) - 60.0) / 20.0;
        let x1 = ((i * 17 % 23) as f64 - 11.0) / 5.0;
        let noise = (((i * 31 % 19) as f64) - 9.0) * 0.08;
        x_vals.push(x0);
        x_vals.push(x1);
        y_base.push(0.5 + 1.2 * x0 - 0.6 * x1 + 0.25 * x0 * x1 + noise);
        w.push(1.0 + (i % 5) as f64 * 0.25);
    }
    let x = DesignMatrix::new(
        (0..n).map(|i| format!("r{i}")).collect(),
        vec!["x0".into(), "x1".into()],
        x_vals,
    )
    .unwrap();
    let forest = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 25,
            max_depth: 6,
            ..Default::default()
        },
    };
    let gbm = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 25,
            max_depth: 3,
            ..Default::default()
        },
    };
    let xbart = WeightedXbartLearner {
        config: XbartConfig {
            n_trees: 8,
            burn_in: 4,
            n_sweeps: 8,
            ..Default::default()
        },
    };
    let learners: Vec<(&str, Box<dyn Learner>)> = vec![
        ("mean", Box::new(WeightedMeanLearner)),
        ("ridge", Box::new(WeightedRidgeLearner)),
        ("forest", Box::new(forest)),
        ("gbm", Box::new(gbm)),
        ("xbart", Box::new(xbart)),
    ];
    let mut base_cols: Vec<Vec<f64>> = Vec::new();
    for (name, l) in &learners {
        let m = l
            .fit(FitRequest::unchecked_for_benchmark(
                name,
                &ResponseKind::Real,
                &x,
                &y_base,
                &w,
            ))
            .unwrap();
        base_cols.push(values(&m, &x).into_iter().map(|r| r[0]).collect());
    }
    let flatten = |cols: &[Vec<f64>]| -> Vec<f64> {
        let mut out = Vec::with_capacity(n * cols.len());
        for i in 0..n {
            for c in cols {
                out.push(c[i]);
            }
        }
        out
    };
    let base_comb = SimplexCombiner
        .fit_dense(&flatten(&base_cols), learners.len(), &y_base, &w)
        .unwrap();
    assert!(!base_comb.combiner_fallback);
    assert!(
        base_comb.weights[0] < 0.2,
        "mean should not dominate noisy signal: {:?}",
        base_comb.weights
    );

    for offset in [1e7_f64, 1e12_f64] {
        let y_sh: Vec<f64> = y_base.iter().map(|&v| v + offset).collect();
        let mut sh_cols: Vec<Vec<f64>> = Vec::new();
        for ((name, l), base_p) in learners.iter().zip(&base_cols) {
            let m = l
                .fit(FitRequest::unchecked_for_benchmark(
                    name,
                    &ResponseKind::Real,
                    &x,
                    &y_sh,
                    &w,
                ))
                .unwrap();
            let sh_p: Vec<f64> = values(&m, &x).into_iter().map(|r| r[0]).collect();
            let tol = if offset > 1e9 { 5e-3 } else { 1e-6 };
            for (a, b) in base_p.iter().zip(&sh_p) {
                close(*a, *b - offset, tol);
            }
            sh_cols.push(sh_p);
        }
        let sh_comb = SimplexCombiner
            .fit_dense(&flatten(&sh_cols), learners.len(), &y_sh, &w)
            .unwrap();
        assert!(!sh_comb.combiner_fallback);
        let w_tol = if offset > 1e9 { 1e-4 } else { 1e-8 };
        for (wa, wb) in base_comb.weights.iter().zip(&sh_comb.weights) {
            close(*wa, *wb, w_tol);
        }
    }
}

#[test]
fn simplex_and_nnls_are_scale_equivariant_and_order_independent_across_units() {
    // Small-scale 2-row probe (y = [0, 2e-8] and ±1e-7) in both candidate orders.
    let w2 = [1.0, 1.0];
    for (y, c0) in [
        ([0.0_f64, 2e-8_f64], 1e-8_f64),
        ([-1e-7_f64, 1e-7_f64], 0.0_f64),
        ([-1e-12_f64, 1e-12_f64], 0.0_f64),
    ] {
        let mean_first = [c0, y[0], c0, y[1]];
        let c1 = SimplexCombiner.fit_dense(&mean_first, 2, &y, &w2).unwrap();
        assert!(!c1.combiner_fallback);
        close(c1.weights[0], 0.0, 1e-12);
        close(c1.weights[1], 1.0, 1e-12);
        let exact_first = [y[0], c0, y[1], c0];
        let c2 = SimplexCombiner.fit_dense(&exact_first, 2, &y, &w2).unwrap();
        assert!(!c2.combiner_fallback);
        close(c2.weights[0], 1.0, 1e-12);
        close(c2.weights[1], 0.0, 1e-12);
    }

    // Multi-candidate scale equivariance across 1e-8, 1.0, and 1e8 for both Simplex and NNLS.
    let y_unit = [0.2, 0.9, 1.4, 2.1, 3.3, 4.0];
    let p_unit = [
        0.5, 0.25, 0.3, 0.7, 0.95, 1.1, 1.6, 1.35, 1.5, 1.9, 2.15, 2.0, 3.0, 3.35, 3.1, 4.4, 3.95,
        4.1,
    ];
    let w = [1.0, 1.5, 0.8, 1.2, 2.0, 0.9];
    let base_s = SimplexCombiner.fit_dense(&p_unit, 3, &y_unit, &w).unwrap();
    let base_n = NormalisedNnlsCombiner
        .fit_dense(&p_unit, 3, &y_unit, &w)
        .unwrap();
    for scale in [1e-8_f64, 1e8_f64] {
        let ys: Vec<f64> = y_unit.iter().map(|v| v * scale).collect();
        let ps: Vec<f64> = p_unit.iter().map(|v| v * scale).collect();
        let cs = SimplexCombiner.fit_dense(&ps, 3, &ys, &w).unwrap();
        let cn = NormalisedNnlsCombiner.fit_dense(&ps, 3, &ys, &w).unwrap();
        assert!(!cs.combiner_fallback);
        for (a, b) in base_s.weights.iter().zip(&cs.weights) {
            close(*a, *b, 1e-10);
        }
        for (a, b) in base_n.weights.iter().zip(&cn.weights) {
            close(*a, *b, 1e-10);
        }
    }

    // Pathological outlier candidate (1e7 residual) must not mask an exact candidate over a constant
    // candidate in either candidate order.
    let y_out = [-1.0_f64, 1.0_f64];
    let const_first = [0.0, -1.0, 1e7, 0.0, 1.0, -1e7];
    let exact_first = [-1.0, 0.0, 1e7, 1.0, 0.0, -1e7];
    let c_const = SimplexCombiner
        .fit_dense(&const_first, 3, &y_out, &w2)
        .unwrap();
    let c_exact = SimplexCombiner
        .fit_dense(&exact_first, 3, &y_out, &w2)
        .unwrap();
    assert!(!c_const.combiner_fallback);
    assert!(!c_exact.combiner_fallback);
    close(c_const.weights[0], 0.0, 1e-12);
    close(c_const.weights[1], 1.0, 1e-12);
    close(c_const.weights[2], 0.0, 1e-12);
    close(c_exact.weights[0], 1.0, 1e-12);
    close(c_exact.weights[1], 0.0, 1e-12);
    close(c_exact.weights[2], 0.0, 1e-12);

    // Normalised NNLS must likewise pick the exact candidate [0, 1] over an extreme [1e7, 1e7]
    // outlier in both candidate orders.
    let y_nnls = [0.0_f64, 1.0_f64];
    let nnls_exact_first = [0.0, 1e7, 1.0, 1e7];
    let nnls_outlier_first = [1e7, 0.0, 1e7, 1.0];
    let n1 = NormalisedNnlsCombiner
        .fit_dense(&nnls_exact_first, 2, &y_nnls, &w2)
        .unwrap();
    let n2 = NormalisedNnlsCombiner
        .fit_dense(&nnls_outlier_first, 2, &y_nnls, &w2)
        .unwrap();
    assert!(!n1.combiner_fallback && !n2.combiner_fallback);
    close(n1.weights[0], 1.0, 1e-12);
    close(n1.weights[1], 0.0, 1e-12);
    close(n2.weights[0], 0.0, 1e-12);
    close(n2.weights[1], 1.0, 1e-12);
}
