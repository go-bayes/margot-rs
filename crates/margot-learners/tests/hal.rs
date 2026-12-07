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
