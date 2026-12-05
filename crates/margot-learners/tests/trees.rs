#![forbid(unsafe_code)]
use margot_learners::*;
use std::sync::atomic::AtomicBool;

fn matrix(width: usize, data: Vec<f64>) -> DesignMatrix {
    DesignMatrix::new(
        (0..data.len() / width).map(|i| i.to_string()).collect(),
        (0..width).map(|i| format!("x{i}")).collect(),
        data,
    )
    .unwrap()
}

fn predict(model: &FittedModel, x: &DesignMatrix) -> Vec<f64> {
    model
        .predict(PredictRequest { features: x })
        .unwrap()
        .values
        .into_iter()
        .map(|row| row[0])
        .collect()
}

fn forest() -> WeightedForestLearner {
    WeightedForestLearner {
        config: ForestConfig {
            n_trees: 24,
            mtry: Some(2),
            min_node_size: 3,
            max_bins: 32,
            ..Default::default()
        },
    }
}

fn gbm() -> WeightedHistGbmLearner {
    WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 40,
            learning_rate: 0.15,
            max_bins: 32,
            ..Default::default()
        },
    }
}

fn xbart() -> WeightedXbartLearner {
    WeightedXbartLearner {
        config: XbartConfig {
            n_trees: 8,
            burn_in: 5,
            n_sweeps: 8,
            max_bins: 32,
            leaf_prior_scale: 4.0,
            ..Default::default()
        },
    }
}

// The two grids cover the same population at distinct locations within each cell.
fn interaction(offset: f64, kind: &ResponseKind) -> (DesignMatrix, Vec<f64>, Vec<f64>) {
    let mut features = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..24 {
        for j in 0..24 {
            let a = (f64::from(i) + offset) / 24.0;
            let b = (f64::from(j) + offset) / 24.0;
            let step = f64::from(u8::from(a >= 0.375 && b >= 0.625));
            features.extend([a, b]);
            y.push(if *kind == ResponseKind::Binary {
                step
            } else {
                4.0 * step + a - 0.25 * b
            });
            w.push(0.37 + f64::from((3 * i + 7 * j) % 11) / 7.0);
        }
    }
    (matrix(2, features), y, w)
}

#[test]
fn shared_training_bins_preserve_tree_parameters_and_prediction_bits() {
    for kind in [ResponseKind::Real, ResponseKind::Binary] {
        let (x, y, mut w) = interaction(0.75, &kind);
        let (held, _, _) = interaction(0.25, &kind);
        w.iter_mut().step_by(5).for_each(|w| *w = 0.0);
        let request =
            FitRequest::unchecked_for_benchmark("shared", &kind, &x, &y, &w).with_random_stream(37);
        let mut forest = forest();
        forest.config.max_bins = 7;
        let mut boost = gbm();
        boost.config.max_bins = 13;
        let mut xbart = xbart();
        xbart.config.max_bins = 7;
        let bins = BinnedFeatures::with_bin_counts(&request, &[13, 7, 7]).unwrap();
        for (local, shared) in [
            (forest.fit(request), forest.fit_binned(request, &bins)),
            (boost.fit(request), boost.fit_binned(request, &bins)),
            (xbart.fit(request), xbart.fit_binned(request, &bins)),
        ] {
            let (local, shared) = (local.unwrap(), shared.unwrap());
            assert_eq!(
                local.diagnostics.objective.to_bits(),
                shared.diagnostics.objective.to_bits()
            );
            assert_eq!(
                local.diagnostics.gradient_inf_norm.to_bits(),
                shared.diagnostics.gradient_inf_norm.to_bits()
            );
            assert_eq!(
                serde_json::to_vec(&local.tree_parameters().unwrap()).unwrap(),
                serde_json::to_vec(&shared.tree_parameters().unwrap()).unwrap()
            );
            for design in [&x, &held] {
                let bits = |model| {
                    predict(model, design)
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&local), bits(&shared));
            }
        }
    }
}

#[test]
fn boosting_training_loss_matches_rescoring_the_finished_trees_bit_for_bit() {
    let (x, y, mut w) = interaction(0.75, &ResponseKind::Real);
    w.iter_mut().step_by(7).for_each(|w| *w = 0.0);
    let r = FitRequest::unchecked_for_benchmark("leaf margins", &ResponseKind::Real, &x, &y, &w);
    let model = gbm().fit(r).unwrap();
    let scale = w.iter().copied().fold(0.0, f64::max);
    let total = w.iter().map(|weight| weight / scale).sum::<f64>();
    let mut loss = 0.0_f64;
    let mut gradient = 0.0_f64;
    for ((p, y), weight) in predict(&model, &x).into_iter().zip(y).zip(w) {
        if weight > 0.0 {
            let weight = (weight / scale) / total;
            let error = p - y;
            loss += 0.5 * weight * error * error;
            gradient = gradient.max((weight * error).abs());
        }
    }
    assert_eq!(loss.to_bits(), model.diagnostics.objective.to_bits());
    assert_eq!(
        gradient.to_bits(),
        model.diagnostics.gradient_inf_norm.to_bits()
    );
}

#[test]
fn shared_bins_reject_another_design_weight_support_or_resolution() {
    let x = matrix(1, vec![0., 1., 2., 3.]);
    let y = [2., 1., 1., 0.];
    let w = [1., 1., 0., 1.];
    let request = FitRequest::unchecked_for_benchmark("train", &ResponseKind::Real, &x, &y, &w);
    let bins = BinnedFeatures::from_training(&request).unwrap();
    let forest = WeightedForestLearner::default();
    let other = matrix(1, vec![0., 1., 3., 2.]);
    for (design, weights) in [(&other, &w), (&x, &[1., 0., 1., 1.])] {
        let mismatch =
            FitRequest::unchecked_for_benchmark("other", &ResponseKind::Real, design, &y, weights);
        assert_eq!(
            forest.fit_binned(mismatch, &bins).unwrap_err().failure,
            Failure::InvalidDesign
        );
    }
    assert_eq!(
        gbm().fit_binned(request, &bins).unwrap_err().failure,
        Failure::InvalidControls
    );
    assert!(matches!(
        BinnedFeatures::from_training(&request.with_workspace_bytes(1)),
        Err(Failure::WorkspaceExceeded)
    ));
}

#[test]
fn tree_learners_reduce_held_out_interaction_loss_for_both_response_kinds() {
    for kind in [ResponseKind::Real, ResponseKind::Binary] {
        let (x, y, w) = interaction(0.75, &kind);
        let (held, truth, weights) = interaction(0.25, &kind);
        let r = FitRequest::unchecked_for_benchmark("interaction", &kind, &x, &y, &w)
            .with_random_stream(41);
        let weighted_loss = |model: FittedModel| {
            predict(&model, &held)
                .iter()
                .zip(&truth)
                .zip(&weights)
                .map(|((&p, &y), &w)| w * (p - y).powi(2))
                .sum::<f64>()
                / weights.iter().sum::<f64>()
        };
        let linear = if kind == ResponseKind::Binary {
            WeightedLogisticRidgeLearner.fit(r)
        } else {
            WeightedRidgeLearner.fit(r)
        };
        let reference = weighted_loss(linear.unwrap());
        for tree in [forest().fit(r), gbm().fit(r), xbart().fit(r)] {
            let loss = weighted_loss(tree.unwrap());
            assert!(
                loss < 0.35 * reference,
                "{kind:?}: tree {loss}, ridge {reference}"
            );
        }
    }
}

#[test]
fn normalised_case_weights_preserve_tree_splits_and_predictions() {
    // Compare every raw threshold as well as predictions at locations outside the training grid.
    fn splits(model: &FittedModel) -> Vec<(usize, u64, usize, usize)> {
        let v = serde_json::to_value(model.tree_parameters().unwrap()).unwrap();
        v["trees"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|tree| tree["nodes"].as_array().unwrap())
            .map(|node| match node.get("Split") {
                Some(s) => (
                    s["feature"].as_u64().unwrap() as usize,
                    s["threshold"].as_f64().unwrap().to_bits(),
                    s["left"].as_u64().unwrap() as usize,
                    s["right"].as_u64().unwrap() as usize,
                ),
                None => (usize::MAX, 0, 0, 0),
            })
            .collect()
    }
    for kind in [ResponseKind::Real, ResponseKind::Binary] {
        let (x, y, weights) = interaction(0.75, &kind);
        let (held, _, _) = interaction(0.25, &kind);
        for solver in [&forest() as &dyn Learner, &gbm(), &xbart()] {
            let fit = |w: &[f64]| {
                solver
                    .fit(
                        FitRequest::unchecked_for_benchmark("scale", &kind, &x, &y, w)
                            .with_random_stream(29),
                    )
                    .unwrap()
            };
            let base = fit(&weights);
            for scale in [1e-3, 1e3] {
                let w: Vec<_> = weights.iter().map(|v| v * scale).collect();
                let scaled = fit(&w);
                assert_eq!(splits(&base), splits(&scaled));
                for (a, b) in predict(&base, &held).iter().zip(predict(&scaled, &held)) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
    }
}

#[test]
fn seeded_bootstrap_uses_case_weights_once_in_each_drawn_leaf() {
    let x = matrix(1, vec![0.0; 6]);
    let w = [3.0, 2.0, 1.0, 4.0, 1.0, 2.0];
    let forest = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 1,
            ..Default::default()
        },
    };
    // SplitMix64 stream zero, tree zero, draws indices [3, 2, 5, 0, 5, 5].
    // Total drawn weight = 14. Only index 5 has a nonzero response.
    for (kind, value, expected) in [
        (ResponseKind::Real, -6.0, -18.0 / 7.0),
        (ResponseKind::Binary, 1.0, 3.0 / 7.0),
    ] {
        let y = [0., 0., 0., 0., 0., value];
        let r = FitRequest::unchecked_for_benchmark("bootstrap", &kind, &x, &y, &w);
        let model = forest.fit(r).unwrap();
        for p in predict(&model, &x) {
            assert!((p - expected).abs() < 1e-14);
        }
        let diag = model.diagnostics.trees.as_ref().unwrap();
        assert_eq!(
            (diag.rows_per_tree, diag.total_nodes, diag.resolved_mtry),
            (6, 1, 1)
        );
        assert_eq!(diag.thresholds_per_feature, [0]);
    }
}

#[test]
fn one_boosting_round_matches_newton_leaves_gain_and_child_hessian() {
    let x = matrix(1, vec![0., 0., 1., 1.]);
    let w = [1.; 4];
    for kind in [ResponseKind::Real, ResponseKind::Binary] {
        let binary = kind == ResponseKind::Binary;
        let y = if binary {
            [0., 0., 1., 1.]
        } else {
            [0., 0., 4., 4.]
        };
        let base = HistGbmConfig {
            n_rounds: 1,
            max_depth: 1,
            l2_leaf: if binary { 0.5 } else { 0.25 },
            learning_rate: if binary { 1.0 } else { 0.5 },
            ..Default::default()
        };
        let r = FitRequest::unchecked_for_benchmark("one-step", &kind, &x, &y, &w);
        let fit = |c| WeightedHistGbmLearner { config: c }.fit(r).unwrap();
        let model = fit(base);
        let p = predict(&model, &x);
        let expected = if binary {
            [1.0 / (1.0 + 1.0_f64.exp()), 1.0 / (1.0 + (-1.0_f64).exp())]
        } else {
            [4.0 / 3.0, 8.0 / 3.0]
        };
        assert!((p[0] - expected[0]).abs() < 1e-14 && (p[3] - expected[1]).abs() < 1e-14);
        if binary {
            let second = predict(
                &fit(HistGbmConfig {
                    n_rounds: 2,
                    ..base
                }),
                &x,
            );
            // The new root curvature is p(1-p). At the positive leaf the
            // second increment is 0.5*(1-p)/(0.5+0.5)/[p(1-p)].
            let second_logit = 1.0 + 0.5 / expected[1];
            let expected_second = 1.0 / (1.0 + (-second_logit).exp());
            assert!((second[3] - expected_second).abs() < 1e-14);
        }
        let gain = if binary { 0.25 } else { 4.0 / 3.0 };
        let h = 0.5;
        for c in [
            HistGbmConfig {
                min_split_gain: gain + 1e-6,
                ..base
            },
            HistGbmConfig {
                min_child_weight: h + 1e-6,
                ..base
            },
        ] {
            let model = fit(c);
            assert_eq!(model.diagnostics.trees.unwrap().total_nodes, 1);
        }
        assert_eq!(
            fit(HistGbmConfig {
                min_split_gain: gain - 1e-6,
                min_child_weight: h,
                ..base
            })
            .diagnostics
            .trees
            .unwrap()
            .total_nodes,
            3
        );
    }
}

#[test]
fn tree_streams_replay_and_break_ties_independently_of_row_scoring() {
    let x = matrix(2, vec![0., 0., 0., 0., 1., 1., 1., 1.]);
    let y = [0., 0., 1., 1.];
    let w = [1.; 4];
    let held = matrix(2, vec![0., 1., 1., 0.]);
    let r = FitRequest::unchecked_for_benchmark("streams", &ResponseKind::Binary, &x, &y, &w);
    let forest = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 1,
            mtry: Some(2),
            min_node_size: 1,
            ..Default::default()
        },
    };
    let gbm = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 1,
            ..Default::default()
        },
    };
    for solver in [&forest as &dyn Learner, &gbm] {
        let fit = |seed| solver.fit(r.with_random_stream(seed)).unwrap();
        let model = fit(0);
        let parameters =
            |m: &FittedModel| serde_json::to_vec(&m.tree_parameters().unwrap()).unwrap();
        assert_eq!(parameters(&model), parameters(&fit(0)));
        assert_eq!(predict(&model, &held), predict(&fit(0), &held));
        // Identical columns have exactly equal gain in every nonconstant bootstrap.
        // Ignore draws containing one class and compare the actual first split.
        let roots: std::collections::BTreeSet<_> = (0..32)
            .filter_map(|seed| {
                let m = fit(seed);
                let tree = serde_json::to_value(m.tree_parameters().unwrap()).unwrap();
                tree["trees"][0]["nodes"][0]["Split"]["feature"].as_u64()
            })
            .collect();
        assert_eq!(roots, [0, 1].into_iter().collect());
    }
}

#[test]
fn quantiles_exclude_zero_weight_rows_and_prediction_uses_raw_thresholds() {
    let w = [1., 2., 3., 4., 0., 0.];
    let y = [-3., 1., 6., 9., 1e80, -1e80];
    let make = |a, b| matrix(2, vec![0., 1., 1., 1., 2., 1., 3., 1., a, b, b, a]);
    let reference = make(1.5, 0.5);
    let modified = make(1e12, -1e12);
    let forest = WeightedForestLearner {
        config: ForestConfig {
            max_bins: 2,
            min_node_size: 1,
            ..forest().config
        },
    };
    let gbm = WeightedHistGbmLearner {
        config: HistGbmConfig {
            max_bins: 2,
            ..gbm().config
        },
    };
    for solver in [&forest as &dyn Learner, &gbm] {
        let fit = |x: &DesignMatrix| {
            solver
                .fit(FitRequest::unchecked_for_benchmark(
                    "training-only",
                    &ResponseKind::Real,
                    x,
                    &y,
                    &w,
                ))
                .unwrap()
        };
        let a = fit(&reference);
        let b = fit(&modified);
        assert_eq!(
            serde_json::to_vec(&a.tree_parameters().unwrap()).unwrap(),
            serde_json::to_vec(&b.tree_parameters().unwrap()).unwrap()
        );
        let diag = a.diagnostics.trees.as_ref().unwrap();
        assert_eq!(diag.thresholds_per_feature, [1, 0]);
        assert_eq!(diag.binned_bytes, 24);
        // Median threshold is 1, and x <= 1 follows the same branch as the training minimum.
        let p = predict(&a, &matrix(2, vec![-1e5, 0., 1., 4., 1.001, 0., 1e5, 4.]));
        assert_eq!(p[0], p[1]);
        assert_eq!(p[2], p[3]);
        assert!(p[0] < p[2]);
    }
}

#[test]
fn tree_controls_class_support_and_workspace_fail_explicitly() {
    let x = matrix(2, vec![0., 1., 1., 0., 2., 1.]);
    let y = [1., 0., 1.];
    let w = [1., 2., 3.];
    let r = FitRequest::unchecked_for_benchmark("contract", &ResponseKind::Binary, &x, &y, &w);
    for solver in [&forest() as &dyn Learner, &gbm(), &xbart()] {
        let bound = solver.fit(r).unwrap().diagnostics.workspace_bound_bytes;
        assert!(solver.fit(r.with_workspace_bytes(bound)).is_ok());
        assert_eq!(
            solver
                .fit(r.with_workspace_bytes(bound - 1))
                .unwrap_err()
                .failure,
            Failure::WorkspaceExceeded
        );
        let cancel = AtomicBool::new(true);
        assert_eq!(
            solver
                .fit(r.with_cancellation(&cancel))
                .unwrap_err()
                .failure,
            Failure::Cancelled
        );
        for (kind, weights, expected) in [
            (
                ResponseKind::Binary,
                [1., 0., 2.],
                Failure::OneClassBinary { observed: 1 },
            ),
            (
                ResponseKind::Binary,
                [0., 3., 0.],
                Failure::OneClassBinary { observed: 0 },
            ),
            (ResponseKind::Binary, [0.; 3], Failure::InvalidWeights),
        ] {
            let error = solver
                .fit(FitRequest::unchecked_for_benchmark(
                    "contract", &kind, &x, &y, &weights,
                ))
                .unwrap_err();
            assert_eq!(
                (error.task_identity.as_str(), error.failure),
                ("contract", expected)
            );
        }
    }
    let categorical = ResponseKind::Categorical(vec![0, 1]);
    let request = FitRequest::unchecked_for_benchmark("two classes", &categorical, &x, &y, &w);
    assert!(forest().fit(request).is_ok());
    assert!(gbm().fit(request).is_ok());
    assert_eq!(
        xbart().fit(request).unwrap_err().failure,
        Failure::UnsupportedResponse
    );
    let base = XbartConfig::default();
    for c in [
        XbartConfig { n_trees: 0, ..base },
        XbartConfig {
            n_sweeps: 0,
            ..base
        },
        XbartConfig {
            burn_in: usize::MAX,
            ..base
        },
        XbartConfig {
            max_depth: 0,
            ..base
        },
        XbartConfig {
            max_depth: 11,
            ..base
        },
        XbartConfig {
            min_node_size: 0,
            ..base
        },
        XbartConfig {
            max_bins: 1,
            ..base
        },
        XbartConfig {
            max_bins: 257,
            ..base
        },
        XbartConfig {
            prior_alpha: 0.0,
            ..base
        },
        XbartConfig {
            prior_alpha: 1.0,
            ..base
        },
        XbartConfig {
            prior_alpha: f64::NAN,
            ..base
        },
        XbartConfig {
            prior_beta: -0.1,
            ..base
        },
        XbartConfig {
            prior_beta: f64::INFINITY,
            ..base
        },
        XbartConfig {
            leaf_prior_scale: 0.0,
            ..base
        },
        XbartConfig {
            leaf_prior_scale: f64::NAN,
            ..base
        },
    ] {
        assert_eq!(
            WeightedXbartLearner { config: c }
                .fit(r)
                .unwrap_err()
                .failure,
            Failure::InvalidControls
        );
    }
    assert!(serde_json::from_str::<XbartConfig>(r#"{"sweeps":3}"#).is_err());
    let f = ForestConfig::default();
    for c in [
        ForestConfig { n_trees: 0, ..f },
        ForestConfig {
            min_node_size: 0,
            ..f
        },
        ForestConfig { max_depth: 0, ..f },
        ForestConfig { max_bins: 257, ..f },
        ForestConfig { mtry: Some(0), ..f },
        ForestConfig { mtry: Some(3), ..f },
        ForestConfig {
            sample_fraction: f64::NAN,
            ..f
        },
        ForestConfig {
            sample_fraction: 1.01,
            ..f
        },
    ] {
        assert_eq!(
            WeightedForestLearner { config: c }
                .fit(r)
                .unwrap_err()
                .failure,
            Failure::InvalidControls
        );
    }
    let g = HistGbmConfig::default();
    for c in [
        HistGbmConfig { n_rounds: 0, ..g },
        HistGbmConfig {
            learning_rate: 0.,
            ..g
        },
        HistGbmConfig {
            learning_rate: 1.1,
            ..g
        },
        HistGbmConfig { max_depth: 13, ..g },
        HistGbmConfig { max_bins: 1, ..g },
        HistGbmConfig { l2_leaf: -1., ..g },
        HistGbmConfig {
            min_split_gain: f64::INFINITY,
            ..g
        },
        HistGbmConfig {
            min_child_weight: -0.1,
            ..g
        },
    ] {
        assert_eq!(
            WeightedHistGbmLearner { config: c }
                .fit(r)
                .unwrap_err()
                .failure,
            Failure::InvalidControls
        );
    }
    assert_eq!(
        WeightedHistGbmLearner {
            config: HistGbmConfig {
                n_rounds: usize::MAX,
                ..g
            }
        }
        .fit(r)
        .unwrap_err()
        .failure,
        Failure::WorkspaceExceeded
    );
}

#[test]
fn sibling_histograms_recover_the_four_regularised_leaf_updates() {
    // The root separates the two negative outcomes from the two positive outcomes.
    // Each child then splits once. Independently compute every final Newton leaf
    // using its training mass, including the child reconstructed by subtraction.
    let x = matrix(1, vec![0., 1., 2., 3.]);
    let y = [-9., -5., 5., 12.];
    let w = [2., 2., 4., 8.];
    let l2 = 0.0001;
    let rate = 0.7;
    let learner = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 1,
            max_depth: 2,
            learning_rate: rate,
            l2_leaf: l2,
            ..Default::default()
        },
    };
    let model = learner
        .fit(FitRequest::unchecked_for_benchmark(
            "sibling",
            &ResponseKind::Real,
            &x,
            &y,
            &w,
        ))
        .unwrap();
    let base = y.iter().zip(w).map(|(y, w)| w / 16.0 * y).sum::<f64>();
    for ((p, y), w) in predict(&model, &x).into_iter().zip(y).zip(w) {
        let h = w / 16.0;
        let expected = base - rate * h * (base - y) / (h + l2);
        assert!((p - expected).abs() < 1e-13);
    }
    assert_eq!(model.diagnostics.trees.unwrap().total_nodes, 7);
}

#[test]
fn all_byte_bins_are_addressable_and_constant_columns_have_no_cuts() {
    let x = matrix(
        4,
        (0..256).flat_map(|i| [f64::from(i), 0., 1., 2.]).collect(),
    );
    let mut y = [0.; 256];
    y[255] = 256.0;
    let w = [1.; 256];
    let r = FitRequest::unchecked_for_benchmark("byte-bins", &ResponseKind::Real, &x, &y, &w);
    let model = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 1,
            max_depth: 1,
            learning_rate: 1.,
            max_bins: 256,
            l2_leaf: 0.,
            ..Default::default()
        },
    }
    .fit(r)
    .unwrap();
    assert_eq!(predict(&model, &x), y);
    let diag = model.diagnostics.trees.unwrap();
    assert_eq!(diag.thresholds_per_feature, [255, 0, 0, 0]);
    assert_eq!(diag.binned_bytes, 2048);
    let diag = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 1,
            sample_fraction: 0.333,
            ..Default::default()
        },
    }
    .fit(r)
    .unwrap()
    .diagnostics
    .trees
    .unwrap();
    assert_eq!((diag.resolved_mtry, diag.rows_per_tree), (2, 86));
}

#[test]
fn unsplit_binary_boost_predicts_weighted_prevalence() {
    let x = matrix(1, vec![0., 1., 2., 3.]);
    let y = [0., 0., 0., 1.];
    let w = [1., 1., 1., 7.];
    let learner = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 1,
            min_split_gain: 1e9,
            ..Default::default()
        },
    };
    let request =
        FitRequest::unchecked_for_benchmark("prevalence", &ResponseKind::Binary, &x, &y, &w);
    let fit = learner.fit(request).unwrap();
    let bins = BinnedFeatures::from_training(&request).unwrap();
    let shared = learner.fit_binned(request, &bins).unwrap();
    assert_eq!(fit.diagnostics.trees.as_ref().unwrap().total_nodes, 1);
    for (p, shared_p) in predict(&fit, &x).into_iter().zip(predict(&shared, &x)) {
        assert!((p - 0.7).abs() < 1e-14);
        assert_eq!(p.to_bits(), shared_p.to_bits());
    }
}

#[test]
fn rare_binary_boost_resolves_a_five_percent_subgroup() {
    let y: Vec<_> = (0..200).map(|i| f64::from(u8::from(i < 10))).collect();
    let x = matrix(1, y.clone());
    let fit = WeightedHistGbmLearner {
        config: HistGbmConfig {
            min_child_weight: 0.04,
            ..gbm().config
        },
    }
    .fit(FitRequest::unchecked_for_benchmark(
        "rare",
        &ResponseKind::Binary,
        &x,
        &y,
        &[1.; 200],
    ))
    .unwrap();
    let p = predict(&fit, &x);
    assert!(p[0] > 0.8 && p[199] < 0.02, "{}, {}", p[0], p[199]);
}

#[test]
fn xbart_replays_retained_sweeps_and_bins_only_positive_training_rows() {
    let c = XbartConfig {
        n_trees: 2,
        burn_in: 2,
        n_sweeps: 3,
        max_depth: 1,
        min_node_size: 1,
        max_bins: 2,
        ..Default::default()
    };
    let solver = WeightedXbartLearner { config: c };
    let w = [1., 2., 3., 4., 0.];
    let y = [0., 0., 1., 1., 0.];
    for kind in [ResponseKind::Real, ResponseKind::Binary] {
        let fit = |config: XbartConfig, extreme, seed| {
            let x = matrix(1, vec![0., 1., 2., 3., extreme]);
            WeightedXbartLearner { config }
                .fit(
                    FitRequest::unchecked_for_benchmark("sweeps", &kind, &x, &y, &w)
                        .with_random_stream(seed),
                )
                .unwrap()
        };
        let evaluate = matrix(1, vec![0.5, 1.5, 2.5, 100.]);
        let model = fit(c, -1e12, 31);
        let raw =
            |model: &FittedModel| serde_json::to_value(model.tree_parameters().unwrap()).unwrap();
        let parameters = raw(&model);
        assert_eq!(parameters, raw(&fit(c, 1e12, 31)));
        assert_eq!(parameters, raw(&fit(c, -1e12, 31)));
        assert_ne!(parameters, raw(&fit(c, -1e12, 32)));
        let trees = parameters["trees"].as_array().unwrap();
        assert_eq!(trees.len(), c.n_trees * c.n_sweeps);
        let mut expected = vec![0.0; evaluate.rows()];
        // Isolate the very same sweeps by retaining just the final draw of each prefix.
        for s in 0..c.n_sweeps {
            let single = fit(
                XbartConfig {
                    burn_in: c.burn_in + s,
                    n_sweeps: 1,
                    ..c
                },
                -1e12,
                31,
            );
            assert_eq!(
                raw(&single)["trees"].as_array().unwrap().as_slice(),
                &trees[s * c.n_trees..(s + 1) * c.n_trees]
            );
            for (sum, value) in expected.iter_mut().zip(predict(&single, &evaluate)) {
                *sum += value;
            }
        }
        for (sum, actual) in expected.into_iter().zip(predict(&model, &evaluate)) {
            let average = sum / c.n_sweeps as f64;
            assert!((actual - average).abs() < 1e-12);
        }
    }
    let x = matrix(1, vec![0.; 5]);
    let fit = solver
        .fit(FitRequest::unchecked_for_benchmark(
            "constant",
            &ResponseKind::Real,
            &x,
            &[3.7, 3.7, 3.7, 3.7, 999.],
            &w,
        ))
        .unwrap();
    assert_eq!(predict(&fit, &x), [3.7; 5]);
    assert_eq!(fit.diagnostics.iterations, 0);
}

#[test]
fn xbart_single_leaf_matches_hand_weighted_gaussian_and_logit_draws() {
    let x = matrix(1, vec![0., 1.]);
    let solver = WeightedXbartLearner {
        config: XbartConfig {
            n_trees: 1,
            burn_in: 0,
            n_sweeps: 1,
            min_node_size: 2,
            ..Default::default()
        },
    };
    // The effective sample size is 1.6. With variance 1 and leaf prior variance 1/4,
    // the posterior precision is 5.6 for squared error and 4.3 at prevalence 1/4.
    // The first Box–Muller draw in stream zero is -0.27887492258620455.
    for (kind, y, reference) in [
        (ResponseKind::Real, [0., 4.], 0.7958844570284549),
        (ResponseKind::Binary, [0., 1.], 0.22563971248671055),
    ] {
        let fit = solver
            .fit(FitRequest::unchecked_for_benchmark(
                "one leaf",
                &kind,
                &x,
                &y,
                &[3., 1.],
            ))
            .unwrap();
        assert!(predict(&fit, &x)
            .iter()
            .all(|p| (p - reference).abs() < 1e-14));
    }

    // In sweep two the old leaf enters the working response, then leaves the ensemble before the redraw.
    let p1 = 0.22563971248671055_f64;
    let centre = (1.0_f64 / 3.0).ln();
    let leaf = (p1 / (1.0 - p1)).ln() - centre;
    let precision = 1.6 * p1 * (1.0 - p1);
    let posterior_precision = 4.0 + precision;
    let second_leaf = (precision * leaf + 1.6 * (0.25 - p1)) / posterior_precision
        + 0.34136817510037776 / posterior_precision.sqrt();
    let p2 = 1.0 / (1.0 + (-centre - second_leaf).exp());
    let expected = (p1 + p2) / 2.0;
    let fit = WeightedXbartLearner {
        config: XbartConfig {
            n_sweeps: 2,
            ..solver.config
        },
    }
    .fit(FitRequest::unchecked_for_benchmark(
        "two draws",
        &ResponseKind::Binary,
        &x,
        &[0., 1.],
        &[3., 1.],
    ))
    .unwrap();
    assert!((predict(&fit, &x)[0] - expected).abs() < 1e-14);
    let loss = -0.25 * expected.ln() - 0.75 * (-expected).ln_1p();
    assert!((fit.diagnostics.objective - loss).abs() < 1e-14);
}

#[test]
fn xbart_rare_binary_prevalence_bounds_the_working_gradient() {
    let x = matrix(1, vec![0., 1.]);
    let y = [0., 1.];
    let w = [99_999_999., 1.];
    let request =
        FitRequest::unchecked_for_benchmark("rare binary", &ResponseKind::Binary, &x, &y, &w)
            .with_random_stream(243);
    let config = XbartConfig {
        n_trees: 1,
        burn_in: 0,
        n_sweeps: 1,
        min_node_size: 1,
        prior_alpha: 0.99,
        leaf_prior_scale: 1.0,
        ..Default::default()
    };
    let first = WeightedXbartLearner { config }.fit(request).unwrap();
    assert_eq!(first.diagnostics.trees.as_ref().unwrap().total_nodes, 3);
    // The minority leaf has one row. Its first score contribution is n_eff * w * (1 - p).
    let p = 1e-8_f64;
    let n_eff = 1.0 / (p.powi(2) + (1.0 - p).powi(2));
    let precision = 1.0 + n_eff * p * 1e-6;
    let leaf = n_eff * p * (1.0 - p) / precision + 0.6304322136131673 / precision.sqrt();
    let expected_logit = (p / (1.0 - p)).ln() + leaf;
    let prediction = predict(&first, &x)[1];
    assert!(((prediction / (1.0 - prediction)).ln() - expected_logit).abs() < 1e-12);

    let fit = WeightedXbartLearner {
        config: XbartConfig {
            n_trees: 3,
            burn_in: 4,
            n_sweeps: 8,
            ..config
        },
    }
    .fit(request)
    .unwrap();
    assert_eq!(fit.diagnostics.iterations, 12);
    assert!(fit.diagnostics.objective.is_finite());
    for probability in predict(&fit, &x) {
        assert!(probability > 0.0 && probability < 1.0);
        assert!((probability / (1.0 - probability)).ln().abs() < 30.0);
    }
}

#[test]
fn xbart_two_rows_choose_each_side_of_the_posterior_cut_boundary() {
    let x = matrix(1, vec![0., 1.]);
    let request = FitRequest::unchecked_for_benchmark(
        "one cut",
        &ResponseKind::Real,
        &x,
        &[-1., 1.],
        &[1., 1.],
    );
    let solver = WeightedXbartLearner {
        config: XbartConfig {
            n_trees: 1,
            burn_in: 0,
            n_sweeps: 1,
            min_node_size: 1,
            prior_alpha: 0.5,
            leaf_prior_scale: 1.0,
            ..Default::default()
        },
    };
    // Equal prior odds. The parent has (sum, precision) = (0, 2); each child has (±1, 1).
    let stop_mass = 0.5 / 3.0_f64.sqrt();
    let cut_mass = 0.5 * 0.5_f64.exp() / 2.0;
    let boundary = stop_mass / (stop_mass + cut_mass);
    for (seed, first_uniform) in [(348, 0.41064373502209384), (838, 0.41245411806530174)] {
        let expected_nodes = if first_uniform < boundary { 1 } else { 3 };
        let fit = solver.fit(request.with_random_stream(seed)).unwrap();
        assert_eq!(fit.diagnostics.trees.unwrap().total_nodes, expected_nodes);
    }
}

#[test]
fn xbart_second_sweep_uses_shrunk_residual_variance() {
    let x = matrix(1, vec![0., 1.]);
    let request = FitRequest::unchecked_for_benchmark(
        "variance",
        &ResponseKind::Real,
        &x,
        &[-1., 1.],
        &[1., 1.],
    )
    .with_random_stream(243);
    let config = XbartConfig {
        n_trees: 1,
        burn_in: 0,
        n_sweeps: 1,
        min_node_size: 1,
        prior_alpha: 0.99,
        leaf_prior_scale: 1.0,
        ..Default::default()
    };
    let first = predict(&WeightedXbartLearner { config }.fit(request).unwrap(), &x);
    let rss = ((first[0] + 1.0).powi(2) + (first[1] - 1.0).powi(2)) / 2.0;
    assert!((rss - 0.0020594352039557525).abs() < 1e-14);
    let variance = (3.0 + 2.0 * rss) / 5.0;
    let second = WeightedXbartLearner {
        config: XbartConfig {
            burn_in: 1,
            ..config
        },
    }
    .fit(request)
    .unwrap();
    // Each second-sweep leaf conditions on one observation and a unit prior variance.
    for ((y, normal), prediction) in [(-1.0, 0.8013751289762557), (1.0, -0.09828822455865688)]
        .into_iter()
        .zip(predict(&second, &x))
    {
        let expected = y / (1.0 + variance) + normal * (variance / (1.0 + variance)).sqrt();
        assert!((expected - prediction).abs() < 1e-14);
    }
}

fn categorical_predictions(model: &FittedModel, x: &DesignMatrix) -> Vec<Vec<f64>> {
    let rows = model
        .predict(PredictRequest { features: x })
        .unwrap()
        .values;
    for p in &rows {
        assert!(p.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(p.iter().sum::<f64>(), 1.0);
    }
    rows
}

#[test]
fn softmax_stumps_match_three_weighted_newton_steps_from_the_same_priors() {
    let kind = ResponseKind::Categorical(vec![7, -3, 2]);
    let x = matrix(1, vec![0., 0., 1., 1.]);
    let request = FitRequest::unchecked_for_benchmark(
        "Newton",
        &kind,
        &x,
        &[7., -3., -3., 2.],
        &[2., 1., 1., 4.],
    );
    let config = HistGbmConfig {
        n_rounds: 1,
        learning_rate: 0.5,
        max_depth: 1,
        l2_leaf: 0.25,
        min_child_weight: 3.0 / 8.0,
        ..Default::default()
    };
    let model = WeightedHistGbmLearner { config }.fit(request).unwrap();
    let params = serde_json::to_value(model.tree_parameters().unwrap()).unwrap();
    let boost = &params["SoftmaxBoost"];
    let prior = [0.25_f64, 0.25, 0.5];
    let centre = prior.iter().map(|p| p.ln()).sum::<f64>() / 3.0;
    let predictions = categorical_predictions(&model, &x);
    for (index, child, mass) in [(0usize, 1usize, [2., 1., 0.]), (2, 2, [0., 1., 4.])] {
        let fraction = mass.iter().sum::<f64>() / 8.0;
        let mut exp = [0.0; 3];
        for (k, &p) in prior.iter().enumerate() {
            let base = p.ln() - centre;
            assert!((boost["base_margins"][k].as_f64().unwrap() - base).abs() < 1e-14);
            let g = fraction * p - mass[k] / 8.0;
            let h_root = 2.0 * p * (1.0 - p);
            let step = -g / ((fraction + 0.25) * h_root);
            let nodes = &boost["trees"][k]["nodes"];
            assert_eq!(nodes[0]["Split"]["threshold"], 0.0);
            assert!((nodes[child]["Leaf"]["leaf_value"].as_f64().unwrap() - step).abs() < 1e-14);
            exp[k] = (base + 0.5 * step).exp();
        }
        let total: f64 = exp.iter().sum();
        for (&v, &p) in exp.iter().zip(&predictions[index]) {
            assert!((v / total - p).abs() < 1e-14);
        }
    }
    let blocked = WeightedHistGbmLearner {
        config: HistGbmConfig {
            min_child_weight: 0.376,
            ..config
        },
    }
    .fit(request)
    .unwrap();
    assert_eq!(blocked.diagnostics.trees.unwrap().total_nodes, 3);

    // With constant predictors the weighted prior is already stationary.
    let kind = ResponseKind::Categorical(vec![7, -3]);
    let x = matrix(1, vec![0., 0.]);
    let weights = [1.0, 2.0_f64.powi(-60)];
    let request =
        FitRequest::unchecked_for_benchmark("imbalanced prior", &kind, &x, &[7., -3.], &weights);
    let model = WeightedHistGbmLearner { config }.fit(request).unwrap();
    let params = serde_json::to_value(model.tree_parameters().unwrap()).unwrap();
    let common = &params["SoftmaxBoost"]["trees"][0]["nodes"];
    assert_eq!(common.as_array().unwrap().len(), 1);
    let step = common[0]["Leaf"]["leaf_value"].as_f64().unwrap();
    assert!(step.abs() < f64::EPSILON, "common-class Newton step {step}");
}

#[test]
fn probability_forest_chooses_the_larger_weighted_gini_gain() {
    let kind = ResponseKind::Categorical(vec![7, -3, 2]);
    let x = matrix(1, vec![0., 0., 0., 1., 1., 2.]);
    let r = FitRequest::unchecked_for_benchmark(
        "Gini",
        &kind,
        &x,
        &[7., 2., -3., 2., 7., -3.],
        &[3., 2., 1., 4., 1., 2.],
    );
    // Stream zero draws [3,2,5,0,5,5]. In domain order the three bins have
    // class weights (3,1,0), (0,0,4), (0,6,0), and the root has (3,7,4).
    let model = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 1,
            max_depth: 1,
            min_node_size: 1,
            ..Default::default()
        },
    }
    .fit(r)
    .unwrap();
    let params = serde_json::to_value(model.tree_parameters().unwrap()).unwrap();
    let tree = &params["ProbabilityForest"]["trees"][0];
    assert_eq!(tree["nodes"][0]["Split"]["threshold"], 1.0);
    let p = categorical_predictions(&model, &x);
    for (&actual, expected) in p[0].iter().zip([0.375, 0.125, 0.5]) {
        assert!((actual - expected).abs() < 1e-14);
    }
    assert_eq!(p[5], [0., 1., 0.]);
    assert_eq!(tree["leaf_probs"].as_array().unwrap().len(), 6);
    let root = 74.0 / 14.0;
    let gain_first = (10.0 / 4.0 + 52.0 / 10.0 - root) / 14.0;
    let gain_second = (26.0 / 8.0 + 6.0 - root) / 14.0;
    let squared = |row: &[f64]| row.iter().map(|p| p * p).sum::<f64>();
    let fitted_gain = (8.0 * squared(&p[0]) + 6.0 * squared(&p[5]) - root) / 14.0;
    assert!(fitted_gain > gain_first);
    assert!((fitted_gain - gain_second).abs() < 1e-14);
}

// Enumerate the conditional distribution at each cell. The favoured level has
// log odds ln(12) relative to each other level. Unequal W1 prevalence makes the
// interaction discoverable by a greedy root split without supplying the product.
fn seven_class_grid(held_out: bool) -> (DesignMatrix, Vec<f64>, Vec<f64>) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut weights = Vec::new();
    for a in [-1.0, 1.0] {
        for b in [-1.0, 1.0] {
            for z in [0.2, 0.8] {
                let favoured = 2 * usize::from(a * b > 0.0) + 4 * usize::from(z > 0.4);
                for class in 0..7 {
                    for _ in 0..if class == favoured { 24 } else { 2 } {
                        let offset = if held_out { -0.1 } else { 0.0 };
                        x.extend([a + offset, b + offset, z + offset]);
                        y.push(class as f64);
                        weights.push(if a > 0.0 { 2.0 } else { 1.0 });
                    }
                }
            }
        }
    }
    (matrix(3, x), y, weights)
}

#[test]
fn seven_class_trees_reduce_held_out_interaction_and_threshold_log_loss() {
    let kind = ResponseKind::Categorical((0..7).collect());
    let (x, y, w) = seven_class_grid(false);
    let (held, truth, weights) = seven_class_grid(true);
    let r =
        FitRequest::unchecked_for_benchmark("nonlinear", &kind, &x, &y, &w).with_random_stream(41);
    let loss = |m: FittedModel| {
        let p = m
            .predict(PredictRequest { features: &held })
            .unwrap()
            .values;
        p.iter()
            .zip(&truth)
            .zip(&weights)
            .map(|((p, &y), w)| -w * p[y as usize].ln())
            .sum::<f64>()
            / weights.iter().sum::<f64>()
    };
    let reference = loss(WeightedMultinomialRidgeLearner.fit(r).unwrap())
        .min(loss(WeightedProportionalOddsLearner.fit(r).unwrap()));
    let forest = WeightedForestLearner {
        config: ForestConfig {
            mtry: Some(3),
            ..forest().config
        },
    };
    for model in [forest.fit(r), gbm().fit(r)] {
        let held_loss = loss(model.unwrap());
        assert!(
            held_loss < 0.85 * reference,
            "tree {held_loss}, best linear {reference}"
        );
    }
}

#[test]
fn multiclass_bins_weights_support_and_workspace_follow_the_training_partition() {
    let kind = ResponseKind::Categorical(vec![2, 0, 1]);
    let x = matrix(
        2,
        vec![0., 0., 1., 1., 2., 0., 1., 0., 0., 1., 2., 1., 100., 99.],
    );
    let held = matrix(2, vec![-1., 0., 1., 1., 3., 0.]);
    let y = [0., 1., 2., 0., 1., 2., 1.];
    let weights = [1., 2., 3., 4., 1., 1., 0.];
    let r = FitRequest::unchecked_for_benchmark("ordered codes", &kind, &x, &y, &weights)
        .with_random_stream(17);
    let forest = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 5,
            min_node_size: 1,
            max_bins: 3,
            ..forest().config
        },
    };
    let boost = WeightedHistGbmLearner {
        config: HistGbmConfig {
            n_rounds: 5,
            max_bins: 4,
            ..gbm().config
        },
    };
    let bins = BinnedFeatures::with_bin_counts(&r, &[3, 4]).unwrap();
    let missing = [1., 0., 1., 1., 0., 1., 0.];
    let unsupported = FitRequest::unchecked_for_benchmark("missing", &kind, &x, &y, &missing);
    // Two observed classes plus one absent level fit on the active subset and emit exact zero
    // probability for the absent class while recording missing_classes in diagnostics.
    for solver in [
        &forest as &dyn Learner,
        &boost,
        &WeightedMultinomialRidgeLearner,
        &WeightedProportionalOddsLearner,
    ] {
        let model = solver.fit(unsupported).unwrap();
        assert_eq!(model.diagnostics.class_domain, vec![2, 0, 1]);
        assert_eq!(model.diagnostics.class_counts, vec![2, 2, 0]);
        assert_eq!(model.diagnostics.missing_classes, vec![1]);
        let pred = model.predict(PredictRequest { features: &x }).unwrap();
        for probs in &pred.values {
            assert_eq!(probs.len(), 3);
            assert_eq!(probs[2], 0.0);
            assert!((probs[0] + probs[1] - 1.0).abs() < 1e-12);
        }
    }
    for solver in [
        &forest as &dyn Learner,
        &boost,
        &WeightedMultinomialRidgeLearner,
    ] {
        // All levels have support. Normalising these weights would underflow.
        let extreme = [f64::MAX, f64::MIN_POSITIVE, 1., 1., 1., 1., 0.];
        let complete = FitRequest::unchecked_for_benchmark("complete", &kind, &x, &y, &extreme);
        assert_eq!(
            solver
                .fit(complete.with_workspace_bytes(1))
                .unwrap_err()
                .failure,
            Failure::WorkspaceExceeded
        );
        // Fewer than two observed classes still fails closed with MissingClasses before workspace rejection.
        let absent = [0., 1., 0., 0., 1., 0., 0.];
        let subset = FitRequest::unchecked_for_benchmark("two missing", &kind, &x, &y, &absent);
        assert_eq!(
            solver
                .fit(subset.with_workspace_bytes(1))
                .unwrap_err()
                .failure,
            Failure::MissingClasses {
                domain: vec![2, 0, 1],
                counts: vec![0, 0, 2],
                missing: vec![2, 0]
            }
        );
        let mut bad_label = y;
        bad_label[6] = 9.;
        let invalid =
            FitRequest::unchecked_for_benchmark("invalid label", &kind, &x, &bad_label, &absent);
        assert_eq!(
            solver
                .fit(invalid.with_workspace_bytes(1))
                .unwrap_err()
                .failure,
            Failure::InvalidResponse
        );
        assert_eq!(
            solver
                .fit(unsupported.with_workspace_bytes(1))
                .unwrap_err()
                .failure,
            Failure::WorkspaceExceeded
        );
        for domain in [vec![], vec![0], vec![0, 1, 1]] {
            let kind = ResponseKind::Categorical(domain);
            let invalid =
                FitRequest::unchecked_for_benchmark("invalid domain", &kind, &x, &y, &weights);
            assert_eq!(
                solver
                    .fit(invalid.with_workspace_bytes(1))
                    .unwrap_err()
                    .failure,
                Failure::InvalidResponse
            );
        }
    }
    for (solver, shared) in [
        (&forest as &dyn Learner, forest.fit_binned(r, &bins)),
        (&boost as &dyn Learner, boost.fit_binned(r, &bins)),
    ] {
        let model = solver.fit(r).unwrap();
        let shared = shared.unwrap();
        let params = |m: &FittedModel| serde_json::to_vec(&m.tree_parameters().unwrap()).unwrap();
        assert_eq!(params(&model), params(&shared));
        for design in [&x, &held] {
            let bits = |m| {
                categorical_predictions(m, design)
                    .into_iter()
                    .flatten()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&model), bits(&shared));
        }
        let absent_full = [0., 1., 0., 0., 1., 0., 0.];
        let single_class =
            FitRequest::unchecked_for_benchmark("single class", &kind, &x, &y, &absent_full);
        assert_eq!(
            solver.fit(single_class).unwrap_err().failure,
            Failure::MissingClasses {
                domain: vec![2, 0, 1],
                counts: vec![0, 0, 2],
                missing: vec![2, 0]
            }
        );
        let bound = model.diagnostics.workspace_bound_bytes;
        assert_eq!(
            solver
                .fit(r.with_workspace_bytes(bound - 1))
                .unwrap_err()
                .failure,
            Failure::WorkspaceExceeded
        );
        assert!(solver.fit(r.with_workspace_bytes(bound)).is_ok());
        let expected = categorical_predictions(&model, &held);
        for scale in [0.001, 8.0, 1000.0] {
            let scaled = weights.map(|w| w * scale);
            let req = FitRequest::unchecked_for_benchmark("rescaled", &kind, &x, &y, &scaled)
                .with_random_stream(17);
            let scaled_model = solver.fit(req).unwrap();
            for (a, b) in expected.iter().flatten().zip(
                categorical_predictions(&scaled_model, &held)
                    .into_iter()
                    .flatten(),
            ) {
                assert!((a - b).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn xbart_training_loss_matches_rescoring_bit_for_bit_at_huge_origin() {
    let x = matrix(2, vec![-1.0, 0.2, 0.0, 1.0, 0.5, -0.5, 1.2, 0.8]);
    let y = [1e12 - 0.8, 1e12 + 0.1, 1e12 + 0.4, 1e12 + 1.3];
    let w = [1.0, 2.0, 1.5, 0.5];
    let config = XbartConfig {
        n_trees: 6,
        burn_in: 2,
        n_sweeps: 4,
        ..Default::default()
    };
    let req = FitRequest::unchecked_for_benchmark("xbart_huge", &ResponseKind::Real, &x, &y, &w)
        .with_random_stream(42);
    let model = WeightedXbartLearner { config }.fit(req).unwrap();
    let preds = predict(&model, &x);
    let wsum: f64 = w.iter().sum();
    let rescored_loss: f64 = preds
        .iter()
        .zip(y.iter().zip(w.iter()))
        .map(|(&p, (&yi, &wi))| {
            let e = p - yi;
            (wi / wsum) * 0.5 * e * e
        })
        .sum();
    assert_eq!(
        model.diagnostics.objective.to_bits(),
        rescored_loss.to_bits()
    );
}

#[test]
fn small_forest_workspace_bound_admits_exact_bound_and_rejects_one_byte_below() {
    let x = matrix(2, vec![0.0, 1.0, 1.0, 0.0, 0.2, 0.8, 0.9, 0.1]);
    let y = [0.5, 1.5, 0.7, 1.3];
    let w = [1.0, 1.0, 1.0, 1.0];
    let learner = WeightedForestLearner {
        config: ForestConfig {
            n_trees: 4,
            max_depth: 3,
            max_bins: 16,
            ..Default::default()
        },
    };
    let base = FitRequest::unchecked_for_benchmark("ws", &ResponseKind::Real, &x, &y, &w)
        .with_random_stream(5);
    let model = learner.fit(base).unwrap();
    let bound = model.diagnostics.workspace_bound_bytes;
    assert_eq!(
        learner
            .fit(base.with_workspace_bytes(bound - 1))
            .unwrap_err()
            .failure,
        Failure::WorkspaceExceeded
    );
    assert!(learner.fit(base.with_workspace_bytes(bound)).is_ok());
}
