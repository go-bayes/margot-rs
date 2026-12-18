use margot_learners::*;

fn make_design(rows: Vec<Vec<f64>>, names: &[&str]) -> DesignMatrix {
    let ids: Vec<String> = (0..rows.len()).map(|i| format!("r{i}")).collect();
    let names: Vec<String> = names.iter().map(|s| (*s).to_owned()).collect();
    let data: Vec<f64> = rows.into_iter().flatten().collect();
    DesignMatrix::new(ids, names, data).unwrap()
}

fn predict_vec(model: &FittedModel, x: &DesignMatrix) -> Vec<f64> {
    model
        .predict(PredictRequest { features: x })
        .unwrap()
        .values
        .into_iter()
        .map(|v| v[0])
        .collect()
}

fn step_dataset(n: usize) -> (DesignMatrix, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rows = Vec::with_capacity(n);
    let mut y_real = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let u0 = ((i * 37 + 11) % n) as f64 / n as f64;
        let u1 = ((i * 73 + 29) % n) as f64 / n as f64;
        let u2 = ((i * 19 + 5) % n) as f64 / n as f64;
        let f = 1.0 + 2.0 * f64::from(u8::from(u0 >= 0.5)) - 1.5 * f64::from(u8::from(u1 >= 0.25))
            + 2.5 * f64::from(u8::from(u0 >= 0.5 && u1 >= 0.25));
        let noise = 0.05 * ((i as f64 * 1.7).sin());
        rows.push(vec![u0, u1, u2]);
        y_real.push(f + noise);
        let logit = -1.2
            + 1.8 * f64::from(u8::from(u0 >= 0.5))
            + 1.4 * f64::from(u8::from(u0 >= 0.5 && u1 >= 0.25));
        let prob = 1.0 / (1.0 + (-logit).exp());
        let cut = ((i * 53 + 7) % 100) as f64 / 100.0;
        y_bin.push(f64::from(u8::from(cut < prob)));
        weights.push(0.5 + (i % 5) as f64 * 0.25);
    }
    (
        make_design(rows, &["x0", "x1", "x2"]),
        y_real,
        y_bin,
        weights,
    )
}

#[test]
fn gaussian_recovers_step_and_2d_interaction_with_tight_kkt() {
    let (x, y, _, w) = step_dataset(240);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 15,
            max_knots_2d: 3,
            screen_features: 3,
            max_2d_basis: 64,
            min_support: 0.02,
            l2_stabilizer: 1e-8,
            n_lambda: 0,
            lambda_min_ratio: 1e-3,
        },
    };
    let req = FitRequest::unchecked_for_benchmark("hal_gauss", &ResponseKind::Real, &x, &y, &w)
        .with_controls(Controls {
            penalty: 1e-3,
            tolerance: 1e-10,
            max_iterations: 500,
            standardize: false,
        });
    let model = learner.fit(req).unwrap();
    let diag = model.diagnostics.hal.as_ref().expect("HAL diagnostics");
    assert_eq!(model.diagnostics.algorithm, "screened_hal_gaussian_v1");
    assert!(diag.basis_1d_count > 0);
    assert!(diag.basis_2d_count > 0);
    assert!(diag.active_terms > 0);
    assert!(diag.l1_norm > 0.0);
    assert!(model.diagnostics.relative_gradient_norm <= 1e-10);

    let preds = predict_vec(&model, &x);
    let mse: f64 = preds
        .iter()
        .zip(&y)
        .map(|(p, yi)| (p - yi).powi(2))
        .sum::<f64>()
        / y.len() as f64;
    assert!(mse.sqrt() < 0.20, "RMSE too large: {}", mse.sqrt());
}

#[test]
fn binary_logistic_beats_null_and_satisfies_kkt() {
    let (x, _, y, w) = step_dataset(300);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 10,
            max_knots_2d: 4,
            screen_features: 3,
            max_2d_basis: 48,
            min_support: 0.02,
            l2_stabilizer: 1e-6,
            n_lambda: 0,
            lambda_min_ratio: 1e-3,
        },
    };
    let req = FitRequest::unchecked_for_benchmark("hal_bin", &ResponseKind::Binary, &x, &y, &w)
        .with_controls(Controls {
            penalty: 2e-3,
            tolerance: 1e-8,
            max_iterations: 400,
            standardize: false,
        });
    let model = learner.fit(req).unwrap();
    assert_eq!(model.diagnostics.algorithm, "screened_hal_logistic_v1");
    assert!(model.diagnostics.relative_gradient_norm <= 1e-8);

    let preds = predict_vec(&model, &x);
    assert!(preds.iter().all(|&p| p > 0.0 && p < 1.0 && p.is_finite()));

    let w_sum: f64 = w.iter().sum();
    let p_bar: f64 = y.iter().zip(&w).map(|(&yi, &wi)| yi * wi).sum::<f64>() / w_sum;
    let null_ll: f64 = y
        .iter()
        .zip(&w)
        .map(|(&yi, &wi)| wi * (-(yi * p_bar.ln() + (1.0 - yi) * (1.0 - p_bar).ln())))
        .sum::<f64>()
        / w_sum;
    let hal_ll: f64 = y
        .iter()
        .zip(&w)
        .zip(&preds)
        .map(|((&yi, &wi), &pi)| wi * (-(yi * pi.ln() + (1.0 - yi) * (1.0 - pi).ln())))
        .sum::<f64>()
        / w_sum;
    assert!(
        hal_ll < null_ll - 0.05,
        "HAL log loss ({hal_ll}) did not meaningfully beat null ({null_ll})"
    );
}

#[test]
fn gaussian_is_translation_invariant_at_huge_origin() {
    let (x, y, _, w) = step_dataset(160);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 8,
            max_knots_2d: 3,
            max_2d_basis: 24,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let controls = Controls {
        penalty: 5e-3,
        tolerance: 1e-10,
        max_iterations: 400,
        standardize: false,
    };
    let m0 = learner
        .fit(
            FitRequest::unchecked_for_benchmark("base", &ResponseKind::Real, &x, &y, &w)
                .with_controls(controls),
        )
        .unwrap();
    let d0 = m0.diagnostics.hal.as_ref().unwrap();
    let base_preds = predict_vec(&m0, &x);
    for shift in [1e7_f64, 1e12_f64] {
        let y_shifted: Vec<f64> = y.iter().map(|&v| v + shift).collect();
        let m1 = learner
            .fit(
                FitRequest::unchecked_for_benchmark(
                    "shift",
                    &ResponseKind::Real,
                    &x,
                    &y_shifted,
                    &w,
                )
                .with_controls(controls),
            )
            .unwrap();
        let d1 = m1.diagnostics.hal.as_ref().unwrap();
        let tol = if shift > 1e9 { 5e-3 } else { 1e-5 };
        assert_eq!(d0.active_terms, d1.active_terms);
        assert!(
            (d0.l1_norm - d1.l1_norm).abs() < tol,
            "shift={shift}: {} vs {}",
            d0.l1_norm,
            d1.l1_norm
        );
        assert!(
            (m0.diagnostics.objective - m1.diagnostics.objective).abs() < tol,
            "shift={shift}: {} vs {}",
            m0.diagnostics.objective,
            m1.diagnostics.objective
        );
        for (&p0, p1) in base_preds.iter().zip(predict_vec(&m1, &x)) {
            assert!(
                ((p1 - shift) - p0).abs() < tol,
                "shift={shift}: p0={p0}, p1={p1}"
            );
        }
    }
}

#[test]
fn zero_weight_rows_do_not_influence_knots_or_coefficients() {
    let (x_base, y_base, _, w_base) = step_dataset(120);
    let mut rows = Vec::with_capacity(124);
    for i in 0..120 {
        rows.push(x_base.row(i).to_vec());
    }
    let mut y_ext = y_base.clone();
    let mut w_ext = w_base.clone();
    for k in 0..4 {
        rows.push(vec![1e9 * (k as f64 + 1.0), -1e9, 1e8]);
        y_ext.push(-1e9);
        w_ext.push(0.0);
    }
    let x_ext = make_design(rows, &["x0", "x1", "x2"]);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 8,
            max_knots_2d: 3,
            max_2d_basis: 24,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let controls = Controls {
        penalty: 5e-3,
        tolerance: 1e-10,
        max_iterations: 400,
        standardize: false,
    };
    let m_base = learner
        .fit(
            FitRequest::unchecked_for_benchmark(
                "b",
                &ResponseKind::Real,
                &x_base,
                &y_base,
                &w_base,
            )
            .with_controls(controls),
        )
        .unwrap();
    let m_ext = learner
        .fit(
            FitRequest::unchecked_for_benchmark("e", &ResponseKind::Real, &x_ext, &y_ext, &w_ext)
                .with_controls(controls),
        )
        .unwrap();
    assert_eq!(
        serde_json::to_string(&m_base.hal_parameters().unwrap()).unwrap(),
        serde_json::to_string(&m_ext.hal_parameters().unwrap()).unwrap()
    );
    assert_eq!(predict_vec(&m_base, &x_base), predict_vec(&m_ext, &x_base));
}

#[test]
fn warm_started_fit_path_matches_cold_single_penalty_fits() {
    let (x, y_real, y_bin, w) = step_dataset(160);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 8,
            max_knots_2d: 3,
            max_2d_basis: 24,
            l2_stabilizer: 1e-5,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let penalties = [0.2, 0.08, 0.03, 0.01, 0.003];
    for (kind, y) in [
        (ResponseKind::Real, &y_real),
        (ResponseKind::Binary, &y_bin),
    ] {
        let controls = Controls {
            penalty: penalties[0],
            tolerance: 1e-9,
            max_iterations: 500,
            standardize: false,
        };
        let req =
            FitRequest::unchecked_for_benchmark("path", &kind, &x, y, &w).with_controls(controls);
        let path_models = learner.fit_path(req, &penalties).unwrap();
        assert_eq!(path_models.len(), penalties.len());
        for (&lam, warm_model) in penalties.iter().zip(&path_models) {
            let cold_req = FitRequest::unchecked_for_benchmark("cold", &kind, &x, y, &w)
                .with_controls(Controls {
                    penalty: lam,
                    ..controls
                });
            let cold_model = learner.fit(cold_req).unwrap();
            let wp = predict_vec(warm_model, &x);
            let cp = predict_vec(&cold_model, &x);
            let max_diff = wp
                .iter()
                .zip(&cp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-5,
                "warm vs cold mismatch for {kind:?} at lambda={lam}: max_diff={max_diff}"
            );
        }
    }
}

#[test]
fn auto_penalty_grid_scales_to_lambda_max_and_handles_constant_response() {
    let (x, y, _, w) = step_dataset(120);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 1,
            max_knots_1d: 8,
            n_lambda: 10,
            lambda_min_ratio: 1e-3,
            ..Default::default()
        },
    };
    let req = FitRequest::unchecked_for_benchmark("auto", &ResponseKind::Real, &x, &y, &w);
    let grid = learner
        .auto_penalty_grid(req, 3)
        .unwrap()
        .expect("non-constant response produces a grid");
    assert_eq!(grid.folds, 3);
    assert_eq!(grid.penalties.len(), 10);
    assert!(grid.penalties.windows(2).all(|p| p[0] > p[1]));

    // At lambda_max, all penalised slopes must be exactly zero.
    let at_max = learner
        .fit(req.with_controls(Controls {
            penalty: grid.penalties[0],
            tolerance: 1e-10,
            max_iterations: 200,
            standardize: false,
        }))
        .unwrap();
    assert_eq!(at_max.diagnostics.hal.as_ref().unwrap().active_terms, 0);

    let y_const = vec![42.0; y.len()];
    let const_req =
        FitRequest::unchecked_for_benchmark("const", &ResponseKind::Real, &x, &y_const, &w);
    assert!(learner.auto_penalty_grid(const_req, 3).unwrap().is_none());
}

#[test]
fn rejects_invalid_configs_categorical_one_class_and_tiny_workspace() {
    let (x, y_real, _, w) = step_dataset(60);
    let base = HalConfig::default();
    for bad in [
        HalConfig {
            max_degree: 0,
            ..base
        },
        HalConfig {
            max_degree: 3,
            ..base
        },
        HalConfig {
            max_knots_1d: 0,
            ..base
        },
        HalConfig {
            max_knots_2d: 0,
            max_2d_basis: 10,
            ..base
        },
        HalConfig {
            min_support: 0.0,
            ..base
        },
        HalConfig {
            min_support: 0.5,
            ..base
        },
        HalConfig {
            l2_stabilizer: -1e-6,
            ..base
        },
        HalConfig {
            n_lambda: 1,
            ..base
        },
        HalConfig {
            lambda_min_ratio: 1.0,
            ..base
        },
    ] {
        assert_eq!(bad.validate(), Err(Failure::InvalidControls));
    }
    assert!(serde_json::from_str::<HalConfig>(r#"{"unknown": 1}"#).is_err());

    let learner = WeightedHalLearner { config: base };
    let y_cat = vec![0.0; 60];
    let cat_kind = ResponseKind::Categorical(vec![0, 1, 2]);
    let cat_req = FitRequest::unchecked_for_benchmark("cat", &cat_kind, &x, &y_cat, &w);
    assert_eq!(
        learner.fit(cat_req).unwrap_err().failure,
        Failure::UnsupportedResponse
    );

    let y_one = vec![1.0; 60];
    let one_req = FitRequest::unchecked_for_benchmark("one", &ResponseKind::Binary, &x, &y_one, &w);
    assert_eq!(
        learner.fit(one_req).unwrap_err().failure,
        Failure::OneClassBinary { observed: 1 }
    );

    let tiny_req =
        FitRequest::unchecked_for_benchmark("tiny", &ResponseKind::Real, &x, &y_real, &w)
            .with_workspace_bytes(64);
    assert_eq!(
        learner.fit(tiny_req).unwrap_err().failure,
        Failure::WorkspaceExceeded
    );
}

#[test]
fn distinct_collinear_predictors_remain_order_independent_under_shift() {
    let n = 80;
    let mut rows_az = Vec::with_capacity(n);
    let mut rows_za = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let w = vec![1.0; n];
    for i in 0..n {
        let v = f64::from(u8::from(i % 2 == 1));
        rows_az.push(vec![v, v]);
        rows_za.push(vec![v, v]);
        y.push(v);
    }
    let x_az = make_design(rows_az, &["A", "Z"]);
    let x_za = make_design(rows_za, &["Z", "A"]);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 1,
            max_knots_1d: 4,
            l2_stabilizer: 1e-4,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let controls = Controls {
        penalty: 0.05,
        tolerance: 1e-10,
        max_iterations: 400,
        standardize: false,
    };
    let m_az = learner
        .fit(
            FitRequest::unchecked_for_benchmark("az", &ResponseKind::Real, &x_az, &y, &w)
                .with_controls(controls),
        )
        .unwrap();
    let m_za = learner
        .fit(
            FitRequest::unchecked_for_benchmark("za", &ResponseKind::Real, &x_za, &y, &w)
                .with_controls(controls),
        )
        .unwrap();
    assert_eq!(m_az.diagnostics.hal.as_ref().unwrap().basis_1d_count, 2);
    assert_eq!(m_za.diagnostics.hal.as_ref().unwrap().basis_1d_count, 2);
    let p_az = predict_vec(&m_az, &make_design(vec![vec![1.0, 0.0]], &["A", "Z"]))[0];
    let p_za = predict_vec(&m_za, &make_design(vec![vec![0.0, 1.0]], &["Z", "A"]))[0];
    assert!((p_az - p_za).abs() < 1e-5, "p_az={p_az}, p_za={p_za}");
}

#[test]
fn zero_inflated_feature_retains_positive_indicator() {
    let n = 200;
    let mut rows = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let w = vec![1.0; n];
    for i in 0..n {
        let x0 = if i < 190 { 0.0 } else { (i - 189) as f64 };
        rows.push(vec![x0]);
        y.push(if x0 > 0.0 { 5.0 } else { 0.0 });
    }
    let x = make_design(rows, &["x0"]);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 1,
            max_knots_1d: 16,
            min_support: 0.01,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let model = learner
        .fit(
            FitRequest::unchecked_for_benchmark("zi", &ResponseKind::Real, &x, &y, &w)
                .with_controls(Controls {
                    penalty: 1e-3,
                    tolerance: 1e-9,
                    max_iterations: 400,
                    standardize: false,
                }),
        )
        .unwrap();
    let diag = model.diagnostics.hal.as_ref().unwrap();
    assert!(
        diag.basis_1d_count >= 1,
        "zero-inflated positive indicator should not be dropped"
    );
    let preds = predict_vec(&model, &x);
    assert!(preds[195] > 4.0 && preds[10] < 0.5);
}

#[test]
fn empty_basis_checks_finite_objective_and_exact_rare_binary_intercept() {
    let n = 20;
    let x = make_design(vec![vec![1.0]; n], &["const_x"]);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 1,
            n_lambda: 0,
            ..Default::default()
        },
    };
    let y_huge: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1e200 } else { -1e200 })
        .collect();
    let w = vec![1.0; n];
    let err = learner
        .fit(FitRequest::unchecked_for_benchmark(
            "huge",
            &ResponseKind::Real,
            &x,
            &y_huge,
            &w,
        ))
        .unwrap_err();
    assert_eq!(err.failure, Failure::NumericalFailure);

    let mut y_bin = vec![0.0; n];
    y_bin[0] = 1.0;
    let mut w_rare = vec![1.0; n];
    w_rare[0] = 1e-12;
    let m = learner
        .fit(
            FitRequest::unchecked_for_benchmark("rare", &ResponseKind::Binary, &x, &y_bin, &w_rare)
                .with_controls(Controls {
                    penalty: 1e-3,
                    tolerance: 1e-12,
                    max_iterations: 100,
                    standardize: false,
                }),
        )
        .unwrap();
    assert!(m.diagnostics.relative_gradient_norm < 1e-12);
    let p0 = predict_vec(&m, &x)[0];
    let expected = 1e-12 / (19.0 + 1e-12);
    assert!(
        (p0 - expected).abs() / expected < 1e-9,
        "p0={p0}, expected={expected}"
    );
}

#[test]
fn workspace_budget_bounds_reported_bytes_and_large_max_knots_2d_succeeds() {
    let (x, y, _, w) = step_dataset(120);
    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 10,
            max_knots_2d: 3,
            screen_features: 3,
            max_2d_basis: 64,
            min_support: 0.02,
            l2_stabilizer: 1e-6,
            n_lambda: 0,
            lambda_min_ratio: 1e-3,
        },
    };
    let controls = Controls {
        penalty: 1e-3,
        tolerance: 1e-8,
        max_iterations: 400,
        standardize: false,
    };
    let req = FitRequest::unchecked_for_benchmark("ws", &ResponseKind::Real, &x, &y, &w)
        .with_controls(controls);
    let baseline = learner.fit(req).unwrap();
    let bound = baseline.diagnostics.workspace_bound_bytes;
    assert!(bound > 0);

    // Exact bound succeeds and never exceeds the configured workspace budget.
    let exact = learner.fit(req.with_workspace_bytes(bound)).unwrap();
    assert!(exact.diagnostics.workspace_bound_bytes <= bound);

    // Strictly below the bound must fail with WorkspaceExceeded rather than reporting > budget.
    let under = learner
        .fit(req.with_workspace_bytes(bound.saturating_sub(8)))
        .unwrap_err();
    assert_eq!(under.failure, Failure::WorkspaceExceeded);

    // Configured max_knots_2d larger than the realised cut count should not spuriously exceed budget.
    let (x_small, y_small, _, w_small) = step_dataset(40);
    let huge_k2d = WeightedHalLearner {
        config: HalConfig {
            max_knots_2d: 2048,
            max_2d_basis: 16,
            ..learner.config
        },
    };
    let req_small = FitRequest::unchecked_for_benchmark(
        "ws_k2d",
        &ResponseKind::Real,
        &x_small,
        &y_small,
        &w_small,
    )
    .with_controls(Controls {
        penalty: 1e-2,
        tolerance: 1e-6,
        max_iterations: 400,
        standardize: false,
    });
    let ok = huge_k2d.fit(req_small).unwrap();
    assert!(ok.diagnostics.workspace_bound_bytes <= 256 * 1024 * 1024);

    // 8-feature 2D screening-dominated fit: build_peak_bytes strictly exceeds solver peak and
    // must be included in workspace_bound_bytes so rerunning with the exact bound succeeds.
    let n8 = 120;
    let rows8: Vec<Vec<f64>> = (0..n8)
        .map(|i| {
            (0..8)
                .map(|j| ((i * (17 + 6 * j) + 5 * j + 3) % n8) as f64 / n8 as f64)
                .collect()
        })
        .collect();
    let y8: Vec<f64> = rows8
        .iter()
        .map(|r| 1.0 + 2.0 * f64::from(u8::from(r[0] >= 0.5 && r[1] >= 0.4)) - r[2])
        .collect();
    let w8 = vec![1.0; n8];
    let x8 = make_design(rows8, &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]);
    let learner8 = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 8,
            max_knots_2d: 8,
            screen_features: 8,
            max_2d_basis: 1,
            min_support: 0.02,
            l2_stabilizer: 1e-6,
            n_lambda: 0,
            lambda_min_ratio: 1e-3,
        },
    };
    let req8 = FitRequest::unchecked_for_benchmark("ws8", &ResponseKind::Real, &x8, &y8, &w8)
        .with_controls(Controls {
            penalty: 1e-2,
            tolerance: 1e-7,
            max_iterations: 400,
            standardize: false,
        });
    let base8 = learner8.fit(req8).unwrap();
    let bound8 = base8.diagnostics.workspace_bound_bytes;
    let exact8 = learner8.fit(req8.with_workspace_bytes(bound8)).unwrap();
    assert!(exact8.diagnostics.workspace_bound_bytes <= bound8);
    let under8 = learner8
        .fit(req8.with_workspace_bytes(bound8.saturating_sub(8)))
        .unwrap_err();
    assert_eq!(under8.failure, Failure::WorkspaceExceeded);

    // subset_rows rejects mismatched response/weight slices as well as duplicate/out-of-range indices.
    let short_req =
        FitRequest::unchecked_for_benchmark("short", &ResponseKind::Real, &x8, &y8[..10], &w8);
    assert!(matches!(
        short_req.subset_rows(&[0, 1], true),
        Err(Failure::InvalidDesign)
    ));
    assert!(matches!(
        req8.subset_rows(&[0, 0], true),
        Err(Failure::InvalidDesign)
    ));
    assert!(matches!(
        req8.subset_rows(&[n8], true),
        Err(Failure::InvalidDesign)
    ));
}

#[test]
fn binary_logistic_is_bit_invariant_to_interleaved_zero_weight_rows_and_fallback_matches_gram() {
    let (x_base, _, y_base, _) = step_dataset(140);
    // Non-uniform positive IPW-style weights.
    let w_base: Vec<f64> = (0..140)
        .map(|i| 0.4 + 1.8 * (((i * 29 + 7) % 140) as f64 / 140.0))
        .collect();

    // Interleave zero-weight rows with extreme covariates/outcomes throughout the design.
    let mut rows_ext = Vec::with_capacity(160);
    let mut y_ext = Vec::with_capacity(160);
    let mut w_ext = Vec::with_capacity(160);
    for i in 0..140 {
        if i % 7 == 0 {
            rows_ext.push(vec![1e8 * (i as f64 + 1.0), -1e8, 1e7]);
            y_ext.push(f64::from(u8::from(i % 2 == 0)));
            w_ext.push(0.0);
        }
        rows_ext.push(x_base.row(i).to_vec());
        y_ext.push(y_base[i]);
        w_ext.push(w_base[i]);
    }
    let x_ext = make_design(rows_ext, &["x0", "x1", "x2"]);

    let learner = WeightedHalLearner {
        config: HalConfig {
            max_degree: 2,
            max_knots_1d: 8,
            max_knots_2d: 3,
            screen_features: 3,
            max_2d_basis: 32,
            min_support: 0.02,
            l2_stabilizer: 1e-6,
            n_lambda: 8,
            lambda_min_ratio: 1e-2,
        },
    };
    let controls = Controls {
        penalty: 5e-3,
        tolerance: 1e-8,
        max_iterations: 400,
        standardize: false,
    };
    let ratios = learner.config.ratio_grid().unwrap();
    let base_fits: Vec<_> = learner
        .auto_ratio_fits(
            FitRequest::unchecked_for_benchmark(
                "bin_base",
                &ResponseKind::Binary,
                &x_base,
                &y_base,
                &w_base,
            )
            .with_controls(controls),
            &ratios,
        )
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let ext_fits: Vec<_> = learner
        .auto_ratio_fits(
            FitRequest::unchecked_for_benchmark(
                "bin_ext",
                &ResponseKind::Binary,
                &x_ext,
                &y_ext,
                &w_ext,
            )
            .with_controls(controls),
            &ratios,
        )
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();

    assert_eq!(base_fits.len(), ratios.len());
    for (mb, me) in base_fits.iter().zip(&ext_fits) {
        assert!(mb.diagnostics.relative_gradient_norm <= controls.tolerance);
        assert_eq!(
            serde_json::to_string(&mb.hal_parameters().unwrap()).unwrap(),
            serde_json::to_string(&me.hal_parameters().unwrap()).unwrap()
        );
        assert_eq!(predict_vec(mb, &x_base), predict_vec(me, &x_base));
    }

    // Tight workspace budget must enforce the reported bound honestly and produce
    // bit-for-bit identical parameters independent of the memory budget.
    let single_req = FitRequest::unchecked_for_benchmark(
        "bin_single",
        &ResponseKind::Binary,
        &x_base,
        &y_base,
        &w_base,
    )
    .with_controls(Controls {
        penalty: 1e-2,
        tolerance: 1e-7,
        max_iterations: 400,
        standardize: false,
    });
    let default_model = learner.fit(single_req).unwrap();
    let exact_budget = default_model.diagnostics.workspace_bound_bytes;
    let exact_model = learner
        .fit(single_req.with_workspace_bytes(exact_budget))
        .unwrap();
    assert!(exact_model.diagnostics.workspace_bound_bytes <= exact_budget);
    assert!(exact_model.diagnostics.relative_gradient_norm <= 1e-7);
    assert_eq!(
        serde_json::to_string(&default_model.hal_parameters().unwrap()).unwrap(),
        serde_json::to_string(&exact_model.hal_parameters().unwrap()).unwrap()
    );
    let under_budget = learner
        .fit(single_req.with_workspace_bytes(exact_budget.saturating_sub(8)))
        .unwrap_err();
    assert_eq!(under_budget.failure, Failure::WorkspaceExceeded);

    // Coarse valid tolerance (> 0.025) must converge cleanly without panicking in clamp().
    let coarse_model = learner
        .fit(single_req.with_controls(Controls {
            penalty: 1e-2,
            tolerance: 0.05,
            max_iterations: 400,
            standardize: false,
        }))
        .unwrap();
    assert!(coarse_model.diagnostics.relative_gradient_norm <= 0.05);

    // Full-row normalised weight allocation must be budgeted even when n_pos is tiny.
    let big_n = 2000;
    let big_rows: Vec<Vec<f64>> = (0..big_n).map(|i| vec![(i % 2) as f64]).collect();
    let big_x = make_design(big_rows, &["x0"]);
    let big_y: Vec<f64> = (0..big_n).map(|i| (i % 2) as f64).collect();
    let mut big_w = vec![0.0; big_n];
    big_w[0] = 1.0;
    big_w[1] = 1.0;
    let tiny_ws_err = learner
        .fit(
            FitRequest::unchecked_for_benchmark(
                "tiny_ws_full_n",
                &ResponseKind::Real,
                &big_x,
                &big_y,
                &big_w,
            )
            .with_controls(Controls {
                penalty: 1e-2,
                tolerance: 1e-6,
                max_iterations: 100,
                standardize: false,
            })
            .with_workspace_bytes(4096),
        )
        .unwrap_err();
    assert_eq!(tiny_ws_err.failure, Failure::WorkspaceExceeded);
}
