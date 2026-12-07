#![forbid(unsafe_code)]
use margot_data::{
    CapScope, MultiWaveCap, PolicySpec, PooledCap, RawExposureRatio, RawJointStepFactor,
};
use margot_sdr::*;

static FINAL: CapScope = CapScope::FinalCohort;
const SPEC: Specification<'static> = Specification {
    shifted_arm: "lower",
    natural_arm: "natural",
    trim: Trim::UNTRIMMED,
    sampling_unit: SamplingUnit::Cluster,
    weight_mechanism: WeightMechanism::KnownBaselineRule,
};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-12, "{x} vs {y}");
}

fn step(
    arm: &'static str,
    reached: bool,
    observed: bool,
    ratio: RawExposureRatio,
    q: f64,
) -> StepFactor<'static> {
    StepFactor::Uncapped(if !reached {
        RawJointStepFactor::unreached(arm, &FINAL)
    } else if !observed {
        RawJointStepFactor::censored(arm, &FINAL)
    } else {
        RawJointStepFactor::observed(arm, &FINAL, ratio, q).unwrap()
    })
}

fn example() -> Vec<Participant<'static>> {
    let identity = PolicySpec::new(vec![0, 1], vec![0, 1])
        .unwrap()
        .ratio(0, &[0.5, 0.5])
        .unwrap();
    let shifted_m1 = [3.0, 0.0, 3.0, 0.0];
    let natural_m1 = [0.0, 0.0, 1.0, 0.0];
    (0..4)
        .map(|i| {
            let r2 = i != 2;
            let r3 = i == 0 || i == 3;
            let predictions = |arm, m1_shift, m1_nat, m2_shift, m2_nat, q| ArmPredictions {
                factors: [
                    step(arm, true, r2, identity, q),
                    step(arm, r2, r3, identity, q),
                ],
                m1_shift,
                m1_nat: r2.then_some(m1_nat),
                m2_nat: r3.then_some(m2_nat),
                m2_shift: r2.then_some(m2_shift),
            };
            Participant {
                id: ["p1", "p2", "p3", "p4"][i],
                cluster: Some(if i < 2 { "a" } else { "b" }),
                baseline_population_weight: [1.0, 2.0, 1.0, 4.0][i],
                observed: [true, r2, r3],
                outcome: [Some(5.0), None, None, Some(4.0)][i],
                shifted: predictions(
                    "lower",
                    shifted_m1[i],
                    [2.0, 0.0, 0.0, 0.0][i],
                    [4.0, 4.0, 0.0, 1.0][i],
                    [4.0, 0.0, 0.0, 3.0][i],
                    if i == 0 { 0.5 } else { 1.0 },
                ),
                natural: predictions("natural", natural_m1[i], natural_m1[i], 2.0, 2.0, 1.0),
            }
        })
        .collect()
}

#[test]
fn hand_recursion_and_paired_cluster_and_participant_inference() {
    let rows = example();
    let result = estimate_paired(SPEC, &rows).unwrap();
    assert!(result.interval_unavailable_reasons.is_empty());
    assert_eq!(result.independent_units, 2);
    // First complete row: phi2 = 4 + 2(5-4) = 6, phi1 = 3 + 2(6-2) = 11.
    for (arm, point, phis, ds, ua) in [
        (
            &result.shifted,
            3.75,
            [11.0, 4.0, 3.0, 2.0],
            [3.625, 0.25, -0.375, -3.5],
            7.75,
        ),
        (
            &result.natural,
            3.25,
            [5.0, 2.0, 1.0, 4.0],
            [0.875, -1.25, -1.125, 1.5],
            -0.75,
        ),
        (
            &result.contrast,
            0.5,
            [6.0, 2.0, 2.0, -2.0],
            [2.75, 1.5, 0.75, -5.0],
            8.5,
        ),
    ] {
        close(arm.point, point);
        for (((c, row), phi), d) in arm.contributions.iter().zip(&rows).zip(phis).zip(ds) {
            assert_eq!(c.participant_id, row.id);
            close(c.phi, phi);
            close(c.d, d);
        }
        close(arm.unit_totals["a"], ua);
        close(arm.unit_totals["b"], -ua);
        close(arm.standard_error.unwrap(), ua.abs() / 4.0);
    }
    close(result.arm_covariance.unwrap(), -7.75 * 0.75 / 16.0);
    let ci = result.contrast.confidence_interval.unwrap();
    close(ci[0], 0.5 - NORMAL_975 * 2.125);
    close(ci[1], 0.5 + NORMAL_975 * 2.125);
    let iid = estimate_paired(
        Specification {
            sampling_unit: SamplingUnit::Participant,
            ..SPEC
        },
        &rows,
    )
    .unwrap();
    close(iid.contrast.standard_error.unwrap().powi(2), 35.375 / 12.0);
    close(
        iid.contrast.standard_error.unwrap().powi(2),
        iid.shifted.standard_error.unwrap().powi(2) + iid.natural.standard_error.unwrap().powi(2)
            - 2.0 * iid.arm_covariance.unwrap(),
    );
}

#[test]
fn rescaling_changes_only_unnormalised_totals() {
    let rows = example();
    let mut scaled = rows.clone();
    for row in &mut scaled {
        row.baseline_population_weight *= 1000.0;
    }
    for sampling_unit in [SamplingUnit::Participant, SamplingUnit::Cluster] {
        let spec = Specification {
            sampling_unit,
            ..SPEC
        };
        let a = estimate_paired(spec, &rows).unwrap();
        let b = estimate_paired(spec, &scaled).unwrap();
        close(a.arm_covariance.unwrap(), b.arm_covariance.unwrap());
        for (a, b) in [
            (&a.shifted, &b.shifted),
            (&a.natural, &b.natural),
            (&a.contrast, &b.contrast),
        ] {
            close(a.point, b.point);
            close(a.standard_error.unwrap(), b.standard_error.unwrap());
            for (a, b) in a.contributions.iter().zip(&b.contributions) {
                close(a.d, b.d);
            }
            for (id, u) in &a.unit_totals {
                close(1000.0 * u, b.unit_totals[id]);
            }
        }
    }
}

#[test]
fn tiny_weights_and_outcomes_preserve_standard_errors_and_variance_share() {
    let rows = example();
    let reference = estimate_paired(SPEC, &rows).unwrap();
    let reference_share = reference
        .contrast
        .diagnostics
        .top_1pct_contrast_variance_share
        .unwrap();
    for outcome_scale in [1e-25, 1e-175] {
        let mut small = rows.clone();
        for row in &mut small {
            row.outcome = row.outcome.map(|y| y * outcome_scale);
            for arm in [&mut row.shifted, &mut row.natural] {
                arm.m1_shift *= outcome_scale;
                for value in [&mut arm.m1_nat, &mut arm.m2_shift, &mut arm.m2_nat] {
                    *value = value.map(|m| m * outcome_scale);
                }
            }
        }
        for weight_scale in [1.0, 1e-300] {
            let mut scaled = small.clone();
            for row in &mut scaled {
                row.baseline_population_weight *= weight_scale;
            }
            let fit = estimate_paired(SPEC, &scaled).unwrap();
            for (actual, expected) in [
                (&fit.shifted, &reference.shifted),
                (&fit.natural, &reference.natural),
                (&fit.contrast, &reference.contrast),
            ] {
                let se = actual.standard_error.unwrap();
                assert!(se.is_finite() && se > 0.0);
                close(se / outcome_scale / expected.standard_error.unwrap(), 1.0);
            }
            close(
                fit.contrast
                    .diagnostics
                    .top_1pct_contrast_variance_share
                    .unwrap(),
                reference_share,
            );
        }
    }
}

#[test]
fn exact_regressions_or_exact_joint_factors_recover_intervention_truth() {
    // Enumerate independent equiprobable A1, A2, observation coins and +/-1 outcome noise.
    // Y = 1 + 2*A1 + 3*A2 + noise; setting both exposures to zero gives mean one.
    let ids: Vec<_> = (0..32).map(|i| format!("atom{i:02}")).collect();
    let lower = PolicySpec::new(vec![0, 1], vec![0, 0]).unwrap();
    let natural = PolicySpec::new(vec![0, 1], vec![0, 1]).unwrap();
    for exact_regressions in [true, false] {
        let rows: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let a1 = (i & 1) as i32;
                let a2 = ((i >> 1) & 1) as i32;
                let r2 = i & 4 != 0;
                let r3 = r2 && i & 8 != 0;
                let noise = if i & 16 == 0 { -1.0 } else { 1.0 };
                let y = 1.0 + 2.0 * f64::from(a1) + 3.0 * f64::from(a2) + noise;
                let predictions = |arm, policy: &PolicySpec| {
                    let assign = |a| f64::from(policy.assign(a).unwrap());
                    let masses = if exact_regressions {
                        [0.8, 0.2]
                    } else {
                        [0.5, 0.5]
                    };
                    let observation_probability = if exact_regressions { 0.8 } else { 0.5 };
                    let m2 = |a| {
                        if exact_regressions {
                            1.0 + 2.0 * f64::from(a1) + 3.0 * a
                        } else {
                            -1.0 + 0.5 * f64::from(a1) - 0.5 * a
                        }
                    };
                    let m1 = |a| {
                        if exact_regressions {
                            1.0 + 2.0 * a + 1.5 * assign(1)
                        } else {
                            4.0 - a
                        }
                    };
                    ArmPredictions {
                        factors: [
                            step(
                                arm,
                                true,
                                r2,
                                policy.ratio(a1, &masses).unwrap(),
                                observation_probability,
                            ),
                            step(
                                arm,
                                r2,
                                r3,
                                policy.ratio(a2, &masses).unwrap(),
                                observation_probability,
                            ),
                        ],
                        m1_nat: r2.then_some(m1(f64::from(a1))),
                        m1_shift: m1(assign(a1)),
                        m2_nat: r3.then_some(m2(f64::from(a2))),
                        m2_shift: r2.then_some(m2(assign(a2))),
                    }
                };
                Participant {
                    id,
                    cluster: None,
                    baseline_population_weight: 1.0,
                    observed: [true, r2, r3],
                    outcome: r3.then_some(y),
                    shifted: predictions("lower", &lower),
                    natural: predictions("natural", &natural),
                }
            })
            .collect();
        let result = estimate_paired(
            Specification {
                sampling_unit: SamplingUnit::Participant,
                ..SPEC
            },
            &rows,
        )
        .unwrap();
        close(result.shifted.point, 1.0);
        close(result.natural.point, 3.5);
        close(result.contrast.point, -2.5);
    }
}

fn apply_caps(rows: &mut [Participant<'_>], trim: f64) {
    for arm in ["lower", "natural"] {
        let raw: Vec<_> = rows
            .iter()
            .map(|row| {
                let p = if arm == "lower" {
                    row.shifted
                } else {
                    row.natural
                };
                p.factors.map(|f| match f {
                    StepFactor::Uncapped(v) => v,
                    StepFactor::Capped(_) => panic!("expected an uncapped fixture for {arm}"),
                })
            })
            .collect();
        let cap = PooledCap::fit(arm, FINAL.clone(), &raw, trim)
            .unwrap()
            .unwrap();
        for (row, raw) in rows.iter_mut().zip(raw) {
            let dest = if arm == "lower" {
                &mut row.shifted
            } else {
                &mut row.natural
            };
            dest.factors = raw.map(|f| StepFactor::Capped(cap.apply(f).unwrap()));
        }
    }
}

#[test]
fn rejects_factors_from_a_different_trim_probability() {
    let mut rows = example();
    apply_caps(&mut rows, 0.5);
    let spec = Specification {
        trim: Trim::try_from(0.99).unwrap(),
        ..SPEC
    };
    assert_eq!(
        estimate_paired(spec, &rows).unwrap_err().0,
        "step factor does not match requested trim",
    );
}

#[test]
fn unavailable_intervals_keep_the_point_and_all_applicable_reasons() {
    let rows = example();
    for mechanism in [WeightMechanism::Estimated, WeightMechanism::Unknown] {
        let result = estimate_paired(
            Specification {
                weight_mechanism: mechanism,
                ..SPEC
            },
            &rows,
        )
        .unwrap();
        assert_eq!(
            result.interval_unavailable_reasons,
            ["causal_interval_unavailable_weight_mechanism"]
        );
        assert!(result.contrast.standard_error.is_none());
        assert!(result.contrast.confidence_interval.is_none());
    }
    let mut one = rows.clone();
    for row in &mut one {
        row.cluster = Some("one");
    }
    let result = estimate_paired(SPEC, &one).unwrap();
    assert_eq!(
        result.interval_unavailable_reasons,
        ["causal_interval_unavailable_too_few_units"]
    );
    assert!(
        result.shifted.standard_error.is_none() && result.shifted.confidence_interval.is_none()
    );
    let mut capped = rows.clone();
    apply_caps(&mut capped, 0.99);
    let result = estimate_paired(
        Specification {
            trim: Trim::try_from(0.99).unwrap(),
            ..SPEC
        },
        &capped,
    )
    .unwrap();
    assert!(result.interval_unavailable_reasons.is_empty());
    assert!(result.arm_covariance.is_some());
    for arm in [&result.shifted, &result.natural, &result.contrast] {
        assert!(arm.standard_error.is_some() && arm.confidence_interval.is_some());
        assert!(arm.point.is_finite());
    }
    assert_eq!(result.shifted_threshold, Some(2.0));
    assert_eq!(result.natural_threshold, Some(1.0));
    assert!(estimate_paired(SPEC, &capped).is_err());
    for row in &mut capped {
        row.cluster = Some("one");
    }
    let result = estimate_paired(
        Specification {
            weight_mechanism: WeightMechanism::Unknown,
            trim: Trim::try_from(0.99).unwrap(),
            ..SPEC
        },
        &capped,
    )
    .unwrap();
    assert_eq!(result.interval_unavailable_reasons.len(), 2);
}

#[test]
fn rejects_misaligned_factors_invalid_rows_and_missing_required_predictions() {
    let changes: &[fn(&mut Participant<'static>)] = &[
        |r| r.id = "p2",
        |r| r.cluster = None,
        |r| r.baseline_population_weight = 0.0,
        |r| r.observed = [true, false, true],
        |r| r.shifted.factors = r.natural.factors,
        |r| {
            r.shifted.factors[1] =
                StepFactor::Uncapped(RawJointStepFactor::censored("lower", &FINAL))
        },
        |r| r.shifted.m1_nat = None,
        |r| r.shifted.m2_nat = Some(f64::NAN),
        |r| r.outcome = None,
    ];
    for change in changes {
        let mut rows = example();
        change(&mut rows[0]);
        assert!(estimate_paired(SPEC, &rows).is_err());
    }
    let mut rows = example();
    rows[2].shifted.m2_shift = Some(f64::NAN);
    rows[1].outcome = Some(f64::NAN);
    let result = estimate_paired(SPEC, &rows).unwrap();
    close(result.shifted.point, 3.75);
}

#[test]
fn externally_supplied_step_is_capped_before_backward_recursion() {
    let mut rows = example();
    let h2 = RawJointStepFactor::from_observed_value("lower", &FINAL, 4.0).unwrap();
    rows[0].shifted.factors[1] = StepFactor::Uncapped(h2);
    let raw = estimate_paired(SPEC, &rows).unwrap();
    close(raw.shifted.contributions[0].phi, 15.0);
    apply_caps(&mut rows, 0.99);
    let capped = estimate_paired(
        Specification {
            trim: Trim::try_from(0.99).unwrap(),
            ..SPEC
        },
        &rows,
    )
    .unwrap();
    // Eight entries; the top two are 2 and 4, so the pooled threshold is 3.86.
    close(capped.shifted_threshold.unwrap(), 3.86);
    close(
        capped.shifted.contributions[0].phi,
        3.0 + 2.0 * (4.0 + 3.86 - 2.0),
    );
    close(capped.shifted.point, (14.72 + 8.0 + 3.0 + 8.0) / 8.0);
    close(
        capped
            .shifted
            .diagnostics
            .untrimmed_correction_shift
            .unwrap(),
        raw.shifted.point - capped.shifted.point,
    );
    assert_eq!(
        capped.natural.diagnostics.untrimmed_correction_shift,
        Some(0.0)
    );
    assert_eq!(
        capped.natural.diagnostics.untrimmed_correction_shift_se,
        Some(0.0)
    );
    let trimmed_spec = Specification {
        trim: Trim::try_from(0.99).unwrap(),
        ..SPEC
    };
    let point_only = estimate_paired_sdr(trimmed_spec, &rows, InferenceRequest::PointOnly).unwrap();
    let est_weights = estimate_paired_sdr(
        Specification {
            weight_mechanism: WeightMechanism::Estimated,
            ..trimmed_spec
        },
        &rows,
        InferenceRequest::PointAllowed,
    )
    .unwrap();
    for withheld in [&point_only, &est_weights] {
        close(
            withheld
                .shifted
                .diagnostics
                .untrimmed_correction_shift
                .unwrap(),
            raw.shifted.point - capped.shifted.point,
        );
        for arm in [&withheld.shifted, &withheld.natural, &withheld.contrast] {
            assert!(arm.diagnostics.untrimmed_correction_shift.is_some());
            assert!(arm.diagnostics.untrimmed_correction_shift_se.is_none());
        }
    }
    for invalid in [-0.1, f64::INFINITY, f64::NAN] {
        assert!(RawJointStepFactor::from_observed_value("lower", &FINAL, invalid).is_err());
    }
}

#[test]
fn constant_augmented_outcome_has_zero_dispersion_with_unequal_weights() {
    let mut rows = example();
    for row in &mut rows {
        let [_, r2, r3] = row.observed;
        row.outcome = r3.then_some(0.1);
        for p in [&mut row.shifted, &mut row.natural] {
            p.m1_shift = 0.1;
            p.m1_nat = r2.then_some(0.1);
            p.m2_shift = r2.then_some(0.1);
            p.m2_nat = r3.then_some(0.1);
        }
    }
    for unit in [SamplingUnit::Participant, SamplingUnit::Cluster] {
        let result = estimate_paired(
            Specification {
                sampling_unit: unit,
                ..SPEC
            },
            &rows,
        )
        .unwrap();
        assert_eq!(result.shifted.standard_error, Some(0.0));
        assert_eq!(result.natural.standard_error, Some(0.0));
        assert_eq!(result.contrast.confidence_interval, Some([0.0, 0.0]));
        assert!(result.shifted.contributions.iter().all(|c| c.d == 0.0));
    }
}

fn binary_example() -> Vec<Participant<'static>> {
    let natural = PolicySpec::new(vec![0, 1], vec![0, 1]).unwrap();
    let shift = PolicySpec::new(vec![0, 1], vec![1, 1]).unwrap();
    let identity = natural.ratio(0, &[0.5, 0.5]).unwrap();
    let prediction = |arm, ratio| ArmPredictions {
        factors: [
            step(arm, true, true, ratio, 1.0),
            step(arm, true, true, identity, 1.0),
        ],
        m1_nat: Some(0.5),
        m1_shift: 0.5,
        m2_nat: Some(0.5),
        m2_shift: Some(0.5),
    };
    ["p0", "p1", "p2", "p3"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| Participant {
            id,
            cluster: Some(if i < 2 { "a" } else { "b" }),
            baseline_population_weight: [1.0, 2.0, 1.0, 4.0][i],
            observed: [true; 3],
            outcome: Some([0.0, 1.0, 1.0, 0.0][i]),
            natural: prediction("natural", identity),
            shifted: prediction("lower", shift.ratio((i % 2) as i32, &[0.5, 0.5]).unwrap()),
        })
        .collect()
}

#[test]
fn binary_risk_ratio_matches_hand_paired_influences_for_participants_and_clusters() {
    // Weighted arm means are 1/4 and 3/8. After division by total weight, the four
    // paired log influences are 1/4, 5/6, -1/12 and -1, giving cluster totals ±13/12.
    for (sampling_unit, variance) in [
        (SamplingUnit::Participant, 127.0_f64 / 54.0),
        (SamplingUnit::Cluster, 169.0 / 36.0),
    ] {
        for scale in [1e-320, 1.0, 1000.0, 1e150] {
            let mut rows = binary_example();
            for row in &mut rows {
                row.baseline_population_weight *= scale;
            }
            let result = estimate_paired_for_outcome(
                Specification {
                    sampling_unit,
                    ..SPEC
                },
                &rows,
                InferenceRequest::IntervalRequired,
                OutcomeScale::Binary,
                false,
            )
            .unwrap();
            let rr = result.risk_ratio.unwrap();
            close(result.shifted.point, 0.25);
            close(result.natural.point, 0.375);
            let ratio = 2.0_f64 / 3.0;
            close(rr.ratio.unwrap(), ratio);
            close(rr.log_ratio.unwrap(), ratio.ln());
            close(rr.log_variance.unwrap(), variance);
            close(rr.log_standard_error.unwrap(), variance.sqrt());
            let ci = rr.confidence_interval.unwrap();
            close(ci[0], ratio * (-NORMAL_975 * variance.sqrt()).exp());
            close(ci[1], ratio * (NORMAL_975 * variance.sqrt()).exp());
            assert!(rr.interval_unavailable_reasons.is_empty());
        }
    }
}

#[test]
fn risk_ratio_preserves_defined_points_and_reports_each_inference_gate() {
    let rows = binary_example();
    assert!(estimate_paired(SPEC, &rows).unwrap().risk_ratio.is_none());
    let explicit = estimate_paired_for_outcome(
        SPEC,
        &rows,
        InferenceRequest::PointOnly,
        OutcomeScale::Continuous,
        true,
    )
    .unwrap()
    .risk_ratio
    .unwrap();
    close(explicit.ratio.unwrap(), 2.0 / 3.0);
    assert_eq!(
        explicit.interval_unavailable_reasons,
        ["point_only_requested"]
    );
    assert!(explicit.confidence_interval.is_none());
    for (natural, shifted, ratio) in [
        (0.0, 0.5, None),
        (-0.5, 0.5, None),
        (0.5, 0.0, Some(0.0)),
        (0.5, -0.25, Some(-0.5)),
    ] {
        let mut rows = rows.clone();
        for row in &mut rows {
            // First-transition censoring makes the augmented outcomes exactly the supplied means.
            row.observed = [true, false, false];
            row.outcome = None;
            for (arm, value, p) in [
                ("lower", shifted, &mut row.shifted),
                ("natural", natural, &mut row.natural),
            ] {
                p.m1_shift = value;
                p.factors = [
                    StepFactor::Uncapped(RawJointStepFactor::censored(arm, &FINAL)),
                    StepFactor::Uncapped(RawJointStepFactor::unreached(arm, &FINAL)),
                ];
            }
        }
        let result = estimate_paired_for_outcome(
            SPEC,
            &rows,
            InferenceRequest::PointAllowed,
            OutcomeScale::Binary,
            false,
        )
        .unwrap();
        assert!(result.contrast.confidence_interval.is_some());
        let rr = result.risk_ratio.unwrap();
        assert_eq!(rr.ratio, ratio);
        assert!(
            rr.log_ratio.is_none()
                && rr.log_variance.is_none()
                && rr.log_standard_error.is_none()
                && rr.confidence_interval.is_none()
        );
        assert_eq!(
            rr.interval_unavailable_reasons,
            ["risk_ratio_nonpositive_arm_mean"]
        );
        assert!(estimate_paired_for_outcome(
            SPEC,
            &rows,
            InferenceRequest::IntervalRequired,
            OutcomeScale::Binary,
            false
        )
        .unwrap()
        .contrast
        .confidence_interval
        .is_some());
    }
    let mut gated = rows;
    apply_caps(&mut gated, 0.99);
    for row in &mut gated {
        row.cluster = Some("one");
    }
    let spec = Specification {
        trim: Trim::try_from(0.99).unwrap(),
        weight_mechanism: WeightMechanism::Unknown,
        ..SPEC
    };
    let result = estimate_paired_for_outcome(
        spec,
        &gated,
        InferenceRequest::PointAllowed,
        OutcomeScale::Binary,
        false,
    )
    .unwrap();
    let rr = result.risk_ratio.unwrap();
    assert!(rr.ratio.is_some() && rr.log_ratio.is_some());
    assert!(
        rr.log_variance.is_none()
            && rr.log_standard_error.is_none()
            && rr.confidence_interval.is_none()
    );
    assert_eq!(
        rr.interval_unavailable_reasons,
        [
            "causal_interval_unavailable_weight_mechanism",
            "causal_interval_unavailable_too_few_units"
        ]
    );
}

#[test]
fn indexed_two_wave_sdr_matches_paired_arithmetic() {
    for (rows, scale) in [
        (example(), OutcomeScale::Continuous),
        (binary_example(), OutcomeScale::Binary),
    ] {
        let convert = |p: ArmPredictions<'static>| MultiWaveArmPredictions {
            factors: p.factors.to_vec(),
            m_shifted: vec![Some(p.m1_shift), p.m2_shift],
            m_natural: vec![p.m1_nat, p.m2_nat],
        };
        let indexed: Vec<_> = rows
            .iter()
            .map(|r| MultiWaveParticipant {
                id: r.id,
                cluster: r.cluster,
                observed: r.observed.to_vec(),
                baseline_population_weight: r.baseline_population_weight,
                outcome: r.outcome,
                shifted: convert(r.shifted),
                natural: convert(r.natural),
            })
            .collect();
        let a =
            estimate_paired_for_outcome(SPEC, &rows, InferenceRequest::PointAllowed, scale, false)
                .unwrap();
        let b = evaluate_multi_wave(
            SPEC,
            &indexed,
            InferenceRequest::PointAllowed,
            scale,
            false,
            true,
        )
        .unwrap();
        for (x, y) in [
            (&a.shifted, &b.shifted),
            (&a.natural, &b.natural),
            (&a.contrast, &b.contrast),
        ] {
            assert_eq!(x.contributions.len(), rows.len());
            assert_eq!(y.contributions.len(), indexed.len());
            assert_eq!(x.point.to_bits(), y.point.to_bits());
            assert_eq!(
                x.standard_error.map(f64::to_bits),
                y.standard_error.map(f64::to_bits)
            );
            assert_eq!(
                x.confidence_interval.map(|v| v.map(f64::to_bits)),
                y.confidence_interval.map(|v| v.map(f64::to_bits))
            );
            assert_eq!(x.unit_totals, y.unit_totals);
            assert!(
                x.contributions
                    .iter()
                    .zip(&y.contributions)
                    .all(|(a, b)| a.phi.to_bits() == b.phi.to_bits()
                        && a.d.to_bits() == b.d.to_bits())
            );
        }
        assert_eq!(a.arm_covariance, b.arm_covariance);
        assert_eq!(
            a.risk_ratio.map(|r| r.confidence_interval),
            b.risk_ratio.map(|r| r.confidence_interval)
        );
    }
}

#[test]
fn three_and_four_wave_dropout_and_paired_log_influences() {
    // With shifted evaluations 1/2 and 1/4 and a positive step of 2,
    // each successful transition doubles the downstream response.
    for shifted in [&[0.5, 1., 2., 8.][..], &[0.5, 1., 2., 4., 16.][..]] {
        let waves = shifted.len() - 1;
        let mut rows = Vec::new();
        for d in 0..=waves {
            let observed: Vec<_> = (0..=waves).map(|t| t <= d).collect();
            let arm = |name, h, m| MultiWaveArmPredictions {
                factors: (0..waves)
                    .map(|t| {
                        StepFactor::Uncapped(if t > d {
                            RawJointStepFactor::unreached(name, &FINAL)
                        } else if t == d {
                            RawJointStepFactor::censored(name, &FINAL)
                        } else {
                            RawJointStepFactor::from_observed_value(name, &FINAL, h).unwrap()
                        })
                    })
                    .collect(),
                m_natural: (0..waves).map(|t| (t < d).then_some(m)).collect(),
                m_shifted: (0..waves).map(|t| (t <= d).then_some(0.5)).collect(),
            };
            rows.push(MultiWaveParticipant {
                id: ["a", "b", "c", "d", "e"][d],
                cluster: Some(if d % 2 == 0 { "even" } else { "odd" }),
                baseline_population_weight: (d + 1) as f64,
                observed,
                outcome: (d == waves).then_some(1.0),
                shifted: arm("lower", 2.0, 0.25),
                natural: arm("natural", 1.0, 0.5),
            });
        }
        let fit = evaluate_multi_wave(
            SPEC,
            &rows,
            InferenceRequest::IntervalRequired,
            OutcomeScale::Binary,
            false,
            true,
        )
        .unwrap();
        let natural: Vec<_> = (0..=waves)
            .map(|d| if d == waves { 1.0 } else { 0.5 })
            .collect();
        let (ws, wn, total) = if waves == 3 {
            (40.5, 7., 10.)
        } else {
            (104.5, 10., 15.)
        };
        for estimate in [&fit.shifted, &fit.natural, &fit.contrast] {
            assert_eq!(estimate.contributions.len(), rows.len());
        }
        for (i, c) in fit.shifted.contributions.iter().enumerate() {
            assert_eq!(c.phi, shifted[i]);
            assert_eq!(fit.natural.contributions[i].phi, natural[i]);
        }
        close(fit.contrast.point, (ws - wn) / total);
        let se = 2.0
            * (0..=waves)
                .step_by(2)
                .map(|d| (d + 1) as f64 * (shifted[d] / ws - natural[d] / wn))
                .sum::<f64>()
                .abs();
        let rr = fit.risk_ratio.unwrap();
        close(rr.ratio.unwrap(), ws / wn);
        close(rr.log_standard_error.unwrap(), se);
        let ci = rr.confidence_interval.unwrap();
        close(ci[0], ws / wn * (-NORMAL_975 * se).exp());
        close(ci[1], ws / wn * (NORMAL_975 * se).exp());
    }
}

fn check_zero_step(
    factors: &[f64],
    m_shifted: &[Option<f64>],
    m_natural: &[Option<f64>],
    expected: f64,
) {
    let arm = |name| MultiWaveArmPredictions {
        factors: factors
            .iter()
            .map(|&h| {
                StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value(name, &FINAL, h).unwrap(),
                )
            })
            .collect(),
        m_natural: m_natural.to_vec(),
        m_shifted: m_shifted.to_vec(),
    };
    let mut rows = [MultiWaveParticipant {
        id: "p",
        cluster: Some("unit"),
        baseline_population_weight: 1.0,
        observed: vec![true; factors.len() + 1],
        outcome: Some(1.0),
        shifted: arm("lower"),
        natural: arm("natural"),
    }];
    let evaluate = |rows: &[MultiWaveParticipant<'static>]| {
        evaluate_multi_wave(
            SPEC,
            rows,
            InferenceRequest::PointOnly,
            OutcomeScale::Continuous,
            false,
            true,
        )
    };
    let shifted = evaluate(&rows).unwrap().shifted;
    assert_eq!(shifted.point, expected);
    assert_eq!(shifted.contributions[0].phi, expected);
    let last = factors.len() - 1;
    rows[0].shifted.factors[last] = rows[0].natural.factors[last];
    assert_eq!(
        evaluate(&rows).unwrap_err().0,
        "step factor disagrees with arm, scope or observation transition"
    );
}

#[test]
fn zero_step_skips_later_arithmetic_but_checks_later_factors() {
    check_zero_step(&[0.0, 1.0], &[Some(3.0), None], &[None; 2], 3.0);
}

#[test]
fn first_zero_step_skips_overflow_between_two_zeros() {
    check_zero_step(
        &[0.0, 3.0, 0.0],
        &[Some(1.0), Some(0.0), Some(1e308)],
        &[Some(0.0); 3],
        1.0,
    );
}

#[test]
fn trimmed_three_wave_scores_use_the_same_regressions_for_the_zero_refit_shift() {
    let shift_raw = [[4., 3., 2.], [2., 8., 1.], [5., 0., 0.]];
    let natural_raw = [[1., 1., 10.], [2., 2., 1.], [1., 0., 0.]];
    let raw_steps = |arm: &'static str, values: [[f64; 3]; 3]| {
        values
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(t, factor)| match (i, t) {
                        (2, 1) => RawJointStepFactor::censored(arm, &FINAL),
                        (2, 2) => RawJointStepFactor::unreached(arm, &FINAL),
                        _ => RawJointStepFactor::from_observed_value(arm, &FINAL, factor).unwrap(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let shift_steps = raw_steps("lower", shift_raw);
    let natural_steps = raw_steps("natural", natural_raw);
    let build = |trim: Trim| {
        let fit_cap = |arm, steps| {
            MultiWaveCap::fit_multi_wave(arm, FINAL.clone(), steps, trim.value()).unwrap()
        };
        let shift_cap = fit_cap("lower", &shift_steps);
        let natural_cap = fit_cap("natural", &natural_steps);
        (0..3)
            .map(|i| {
                let dropout = i == 2;
                let arm = |steps: &[RawJointStepFactor<'static>],
                           cap: Option<&MultiWaveCap>,
                           shifted: [f64; 3],
                           natural: [f64; 3]| MultiWaveArmPredictions {
                    factors: steps
                        .iter()
                        .map(|&step| match cap {
                            Some(cap) => StepFactor::Capped(cap.apply(step).unwrap()),
                            None => StepFactor::Uncapped(step),
                        })
                        .collect(),
                    m_shifted: vec![
                        Some(shifted[0]),
                        Some(shifted[1]),
                        (!dropout).then_some(shifted[2]),
                    ],
                    m_natural: vec![
                        Some(natural[0]),
                        (!dropout).then_some(natural[1]),
                        (!dropout).then_some(natural[2]),
                    ],
                };
                MultiWaveParticipant {
                    id: ["p0", "p1", "p2"][i],
                    cluster: Some(["a", "a", "b"][i]),
                    baseline_population_weight: [2., 1., 3.][i],
                    observed: vec![true, true, !dropout, !dropout],
                    outcome: [Some(7.), Some(6.), None][i],
                    shifted: arm(
                        &shift_steps[i],
                        shift_cap.as_ref(),
                        [2., 3., 4.],
                        [1., 2., 3.],
                    ),
                    natural: arm(
                        &natural_steps[i],
                        natural_cap.as_ref(),
                        [1., 2., 3.],
                        [1.; 3],
                    ),
                }
            })
            .collect::<Vec<_>>()
    };
    let fit = |trim| {
        evaluate_multi_wave(
            Specification { trim, ..SPEC },
            &build(trim),
            InferenceRequest::IntervalRequired,
            OutcomeScale::Continuous,
            true,
            false,
        )
        .unwrap()
    };
    let raw = fit(Trim::UNTRIMMED);
    let trimmed = fit(Trim::try_from(0.75).unwrap());
    assert_eq!(trimmed.shifted_threshold, Some(4.0));
    assert_eq!(trimmed.natural_threshold, Some(2.0));
    for (arm, unweighted, weighted) in
        [(&trimmed.shifted, 24.0, 48.0), (&trimmed.natural, 4.0, 4.0)]
    {
        close(
            arm.diagnostics.max_cumulative_weight_unweighted.unwrap(),
            unweighted,
        );
        close(
            arm.diagnostics.max_cumulative_weight_weighted.unwrap(),
            weighted,
        );
    }
    // Row shifts are [0, 40, 2] and [48, 0, 0], with cluster units {p0,p1} and {p2}.
    for (uncapped, capped, shift, se) in [
        (&raw.shifted, &trimmed.shifted, 46. / 6., 34. / 6.),
        (&raw.natural, &trimmed.natural, 16., 16.),
        (&raw.contrast, &trimmed.contrast, -50. / 6., 62. / 6.),
    ] {
        close(
            capped.diagnostics.untrimmed_correction_shift.unwrap(),
            shift,
        );
        close(
            capped.diagnostics.untrimmed_correction_shift_se.unwrap(),
            se,
        );
        close(uncapped.point - capped.point, shift);
        assert!(uncapped.diagnostics.untrimmed_correction_shift.is_none());
        assert!(capped.confidence_interval.is_some());
    }
    assert!(trimmed.risk_ratio.unwrap().confidence_interval.is_some());
}

#[test]
fn nonbinding_cap_keeps_finite_final_products_and_zero_correction_shift() {
    let trim = Trim::try_from(0.99).unwrap();
    let arm = |name| {
        let raw = [1e200, 1e200, 1e-200]
            .map(|v| RawJointStepFactor::from_observed_value(name, &FINAL, v).unwrap())
            .to_vec();
        let cap = MultiWaveCap::fit_multi_wave(
            name,
            FINAL.clone(),
            std::slice::from_ref(&raw),
            trim.value(),
        )
        .unwrap()
        .unwrap();
        MultiWaveArmPredictions {
            factors: raw
                .into_iter()
                .map(|step| StepFactor::Capped(cap.apply(step).unwrap()))
                .collect(),
            m_natural: vec![Some(0.0); 3],
            m_shifted: vec![Some(0.0); 3],
        }
    };
    let rows =
        [("p1", 1.0), ("p2", 2.0)].map(|(id, baseline_population_weight)| MultiWaveParticipant {
            id,
            cluster: None,
            baseline_population_weight,
            observed: vec![true; 4],
            outcome: Some(0.0),
            shifted: arm("lower"),
            natural: arm("natural"),
        });
    let result = evaluate_multi_wave(
        Specification {
            trim,
            sampling_unit: SamplingUnit::Participant,
            ..SPEC
        },
        &rows,
        InferenceRequest::IntervalRequired,
        OutcomeScale::Continuous,
        false,
        false,
    )
    .unwrap();
    assert_eq!(result.shifted_threshold, Some(1e200));
    for estimate in [&result.shifted, &result.natural] {
        close(
            estimate
                .diagnostics
                .max_cumulative_weight_unweighted
                .unwrap()
                / 1e200,
            1.0,
        );
        close(
            estimate.diagnostics.max_cumulative_weight_weighted.unwrap() / 2e200,
            1.0,
        );
    }
    for estimate in [&result.shifted, &result.natural, &result.contrast] {
        assert_eq!(estimate.diagnostics.untrimmed_correction_shift, Some(0.0));
        assert_eq!(
            estimate.diagnostics.untrimmed_correction_shift_se,
            Some(0.0)
        );
    }
}

#[test]
fn top_one_percent_uses_paired_cluster_scores_and_rounds_up() {
    let clusters: Vec<_> = (0..101).map(|i| format!("cluster-{i:03}")).collect();
    let ids: Vec<_> = (0..202).map(|i| format!("p{i:03}")).collect();
    let make_rows = |constant| {
        ids.iter()
            .enumerate()
            .map(|(i, id)| {
                // Four non-zero cluster totals, with zero mean. Each cluster has two rows.
                let signal = if constant {
                    0.0
                } else {
                    [5.0, -5.0, 2.0, -2.0].get(i / 2).copied().unwrap_or(0.0)
                };
                let arm = |name, m1_shift| ArmPredictions {
                    factors: [
                        StepFactor::Uncapped(RawJointStepFactor::censored(name, &FINAL)),
                        StepFactor::Uncapped(RawJointStepFactor::unreached(name, &FINAL)),
                    ],
                    m1_shift,
                    m1_nat: None,
                    m2_shift: None,
                    m2_nat: None,
                };
                Participant {
                    id,
                    cluster: Some(&clusters[i / 2]),
                    baseline_population_weight: 1.0,
                    observed: [true, false, false],
                    outcome: None,
                    shifted: arm("lower", signal + 10.0),
                    natural: arm("natural", 10.0),
                }
            })
            .collect::<Vec<_>>()
    };
    let rows = make_rows(false);
    let fit = estimate_paired_sdr(SPEC, &rows, InferenceRequest::PointOnly).unwrap();
    close(
        fit.contrast
            .diagnostics
            .top_1pct_contrast_variance_share
            .unwrap(),
        200. / 232.,
    );
    // Four non-zero cluster totals (+10, -10, +4, -4):
    // s2 = 2 * 10^2 + 2 * 4^2 = 232, max^2 = 100 -> max_unit = 100 / 232,
    // s4 = 2 * 10^4 + 2 * 4^4 = 20512 -> n_var = 232^2 / 20512.
    close(
        fit.contrast
            .diagnostics
            .max_unit_contrast_variance_share
            .unwrap(),
        100. / 232.,
    );
    close(
        fit.contrast.diagnostics.contrast_n_var.unwrap(),
        (232.0 * 232.0) / 20512.0,
    );
    let two_units = estimate_paired(SPEC, &rows[..2]).unwrap();
    assert!(two_units
        .contrast
        .diagnostics
        .top_1pct_contrast_variance_share
        .is_none());
    assert!(two_units
        .contrast
        .diagnostics
        .max_unit_contrast_variance_share
        .is_none());
    assert!(two_units.contrast.diagnostics.contrast_n_var.is_none());
    let constant = estimate_paired(SPEC, &make_rows(true)).unwrap();
    assert!(constant
        .contrast
        .diagnostics
        .top_1pct_contrast_variance_share
        .is_none());
    assert!(constant
        .contrast
        .diagnostics
        .max_unit_contrast_variance_share
        .is_none());
    assert!(constant.contrast.diagnostics.contrast_n_var.is_none());
}

#[test]
fn unit_d_recovers_arm_contrast_and_log_rr_se_and_is_omitted_when_point_only() {
    let clusters = ["c0", "c0", "c0", "c1", "c2", "c2", "c3", "c3", "c3", "c3"];
    let weights = [1.0, 2.5, 0.5, 3.0, 1.2, 0.8, 1.5, 2.0, 0.7, 1.3];
    let ids = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"];
    let rows: Vec<_> = (0..10)
        .map(|i| {
            let arm = |name, h, m1, m2| MultiWaveArmPredictions {
                factors: vec![
                    StepFactor::Uncapped(
                        RawJointStepFactor::from_observed_value(name, &FINAL, h).unwrap(),
                    ),
                    StepFactor::Uncapped(
                        RawJointStepFactor::from_observed_value(name, &FINAL, 1.0).unwrap(),
                    ),
                ],
                m_natural: vec![Some(m1), Some(m2)],
                m_shifted: vec![Some(m1 + 0.1), Some(m2 + 0.1)],
            };
            MultiWaveParticipant {
                id: ids[i],
                cluster: Some(clusters[i]),
                baseline_population_weight: weights[i],
                observed: vec![true, true, true],
                outcome: Some(if i % 3 == 0 { 1.0 } else { 0.0 }),
                shifted: arm("lower", if i % 2 == 0 { 1.5 } else { 0.6 }, 0.3, 0.4),
                natural: arm("natural", 1.0, 0.25, 0.35),
            }
        })
        .collect();
    let fit = evaluate_multi_wave_with_detail(
        SPEC,
        &rows,
        InferenceRequest::IntervalRequired,
        OutcomeScale::Binary,
        true,
        false,
        true,
    )
    .unwrap();
    assert!(fit.shifted.contributions.is_empty());
    assert!(fit.natural.contributions.is_empty());
    assert!(fit.contrast.unit_d.is_empty());
    assert_eq!(fit.shifted.unit_d.len(), 4);
    assert_eq!(fit.natural.unit_d.len(), 4);
    let se_from_d = |vals: &[f64]| {
        let c = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / c;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (c - 1.0);
        (var / c).sqrt()
    };
    let ds: Vec<f64> = fit.shifted.unit_d.values().copied().collect();
    let dn: Vec<f64> = fit.natural.unit_d.values().copied().collect();
    let dd: Vec<f64> = ds.iter().zip(&dn).map(|(s, n)| s - n).collect();
    let a = fit.shifted.point;
    let b = fit.natural.point;
    let d_log_rr: Vec<f64> = ds.iter().zip(&dn).map(|(s, n)| s / a - n / b).collect();
    close(se_from_d(&ds), fit.shifted.standard_error.unwrap());
    close(se_from_d(&dn), fit.natural.standard_error.unwrap());
    close(se_from_d(&dd), fit.contrast.standard_error.unwrap());
    close(
        se_from_d(&d_log_rr),
        fit.risk_ratio.unwrap().log_standard_error.unwrap(),
    );

    let point_only = evaluate_multi_wave_with_detail(
        SPEC,
        &rows,
        InferenceRequest::PointOnly,
        OutcomeScale::Binary,
        true,
        false,
        true,
    )
    .unwrap();
    assert!(point_only.shifted.unit_d.is_empty());
    assert!(point_only.natural.unit_d.is_empty());
}

#[test]
fn single_arm_one_wave_aipw_matches_hand_arithmetic_and_unit_d() {
    let spec = SingleArmSpecification {
        arm: "policy",
        trim: Trim::try_from(1.0).unwrap(),
        sampling_unit: SamplingUnit::Cluster,
        weight_mechanism: WeightMechanism::KnownBaselineRule,
    };
    let rows = vec![
        MultiWaveSingleArmParticipant {
            id: "p1",
            cluster: Some("c1"),
            baseline_population_weight: 2.0,
            observed: vec![true, true],
            outcome: Some(10.0),
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value("policy", &FINAL, 2.0).unwrap(),
                )],
                m_natural: vec![Some(4.0)],
                m_shifted: vec![Some(5.0)],
            },
        },
        MultiWaveSingleArmParticipant {
            id: "p2",
            cluster: Some("c1"),
            baseline_population_weight: 1.0,
            observed: vec![true, false],
            outcome: None,
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(RawJointStepFactor::censored(
                    "policy", &FINAL,
                ))],
                m_natural: vec![Some(999.0)], // unused on censored row
                m_shifted: vec![Some(3.0)],
            },
        },
        MultiWaveSingleArmParticipant {
            id: "p3",
            cluster: Some("c2"),
            baseline_population_weight: 3.0,
            observed: vec![true, true],
            outcome: Some(6.0),
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                )],
                m_natural: vec![Some(999.0)], // unused when policy factor is 0
                m_shifted: vec![Some(2.0)],
            },
        },
        MultiWaveSingleArmParticipant {
            id: "p4",
            cluster: Some("c2"),
            baseline_population_weight: 2.0,
            observed: vec![true, true],
            outcome: Some(8.0),
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value("policy", &FINAL, 1.5).unwrap(),
                )],
                m_natural: vec![Some(6.0)],
                m_shifted: vec![Some(7.0)],
            },
        },
    ];
    // Hand phis:
    // p1: 5 + 2*(10 - 4) = 17, w=2 -> 34
    // p2: 3 (censored), w=1 -> 3
    // p3: 2 (policy zero), w=3 -> 6
    // p4: 7 + 1.5*(8 - 6) = 10, w=2 -> 20
    // Total weight Sw = 8, theta = 63 / 8 = 7.875
    // Cluster totals U_c = sum_{i in c} w_i * (phi_i - theta):
    // U_c1 = 2*(17 - 7.875) + 1*(3 - 7.875) = 18.25 - 4.875 = 13.375
    // U_c2 = 3*(2 - 7.875) + 2*(10 - 7.875) = -17.625 + 4.25 = -13.375
    // Var = (2/1) * (13.375^2 + (-13.375)^2) / 64 = 4 * 13.375^2 / 64 = (13.375 / 4)^2
    // SE = 13.375 / 4 = 3.34375
    let fit = evaluate_multi_wave_single_arm(
        spec,
        &rows,
        InferenceRequest::IntervalRequired,
        OutcomeScale::Continuous,
        true,
    )
    .unwrap();
    close(fit.estimate.point, 7.875);
    close(fit.estimate.standard_error.unwrap(), 3.34375);
    assert_eq!(fit.independent_units, 2);
    assert!(fit.interval_unavailable_reasons.is_empty());
    let expected_phis = [17.0, 3.0, 2.0, 10.0];
    for (c, exp) in fit.estimate.contributions.iter().zip(expected_phis) {
        close(c.phi, exp);
    }
    assert_eq!(fit.estimate.unit_d.len(), 2);
    let eif_only = evaluate_multi_wave_single_arm_with_detail(
        spec,
        &rows,
        InferenceRequest::PointAllowed,
        OutcomeScale::Continuous,
        false,
        true,
    )
    .unwrap();
    assert!(eif_only.estimate.contributions.is_empty());
    assert_eq!(eif_only.estimate.unit_d, fit.estimate.unit_d);
}

#[test]
fn single_arm_matches_paired_arms_bit_for_bit_across_waves_and_trims() {
    let rows = example();
    let convert = |p: ArmPredictions<'static>| MultiWaveArmPredictions {
        factors: p.factors.to_vec(),
        m_shifted: vec![Some(p.m1_shift), p.m2_shift],
        m_natural: vec![p.m1_nat, p.m2_nat],
    };
    let paired_rows: Vec<_> = rows
        .iter()
        .map(|r| MultiWaveParticipant {
            id: r.id,
            cluster: r.cluster,
            baseline_population_weight: r.baseline_population_weight,
            observed: r.observed.to_vec(),
            outcome: r.outcome,
            shifted: convert(r.shifted),
            natural: convert(r.natural),
        })
        .collect();
    let paired = evaluate_multi_wave(
        SPEC,
        &paired_rows,
        InferenceRequest::IntervalRequired,
        OutcomeScale::Continuous,
        false,
        true,
    )
    .unwrap();
    for (arm_name, expected, extract) in [
        (
            "lower",
            &paired.shifted,
            Box::new(|r: &Participant<'static>| convert(r.shifted))
                as Box<dyn Fn(&Participant<'static>) -> MultiWaveArmPredictions<'static>>,
        ),
        (
            "natural",
            &paired.natural,
            Box::new(|r: &Participant<'static>| convert(r.natural)),
        ),
    ] {
        let single_rows: Vec<_> = rows
            .iter()
            .map(|r| MultiWaveSingleArmParticipant {
                id: r.id,
                cluster: r.cluster,
                baseline_population_weight: r.baseline_population_weight,
                observed: r.observed.to_vec(),
                outcome: r.outcome,
                policy: extract(r),
            })
            .collect();
        let single = evaluate_multi_wave_single_arm(
            SingleArmSpecification {
                arm: arm_name,
                trim: SPEC.trim,
                sampling_unit: SPEC.sampling_unit,
                weight_mechanism: SPEC.weight_mechanism,
            },
            &single_rows,
            InferenceRequest::IntervalRequired,
            OutcomeScale::Continuous,
            true,
        )
        .unwrap();
        assert_eq!(single.estimate.point.to_bits(), expected.point.to_bits());
        assert_eq!(
            single.estimate.standard_error.map(f64::to_bits),
            expected.standard_error.map(f64::to_bits)
        );
        assert_eq!(
            single
                .estimate
                .confidence_interval
                .map(|v| v.map(f64::to_bits)),
            expected.confidence_interval.map(|v| v.map(f64::to_bits))
        );
        assert_eq!(single.estimate.unit_totals, expected.unit_totals);
        assert_eq!(single.estimate.unit_d, expected.unit_d);
    }
}

#[test]
fn single_arm_uncapped_sequential_robustness_oracle_all_four_cases() {
    // Exact 2-wave finite population (4 strata with equal probability 1/4):
    // True E[Y^{d, R=1}] under d_1(a)=1, d_2(a)=1 is 0.5 * (4.0 + 6.0) = 5.0.
    // Strata: (A1, R2, A2, R3, Y)
    // Exact true laws: P(A1=1)=0.5, P(R2=1|A1=1)=0.5, P(A2=1|A1=1,R2=1)=0.5, P(R3=1|A1=1,A2=1)=1.0.
    // Exact m2(A1=1, A2=1) = 5.0, m1(A1=1) = 5.0.
    let truth = 5.0;
    let cases = [
        // (h1_correct, h2_correct, m1_correct, m2_correct)
        (true, true, true, true),   // both correct
        (false, false, true, true), // regressions only
        (true, true, false, false), // mechanisms only
        (true, false, false, true), // mixed: wave-1 mechanism + wave-2 regression
        (false, true, true, false), // mixed: wave-1 regression + wave-2 mechanism
    ];
    for (h1_ok, h2_ok, m1_ok, m2_ok) in cases {
        let h1_val = if h1_ok { 4.0 } else { 1.3 }; // 1 / (0.5 * 0.5)
        let h2_val = if h2_ok { 2.0 } else { 0.7 }; // 1 / (0.5 * 1.0)
        let m1_val = if m1_ok { truth } else { 1.25 };
        let m2_val = if m2_ok { truth } else { 8.5 };
        // 8 rows representing exact probability cells:
        // 4 rows with A1=0 (policy zero at wave 1)
        // 2 rows with A1=1, R2=0 (censored at wave 1)
        // 1 row with A1=1, R2=1, A2=0 (policy zero at wave 2)
        // 1 row with A1=1, R2=1, A2=1, R3=1, Y=5.0
        let mk_row = |id: &'static str,
                      obs: [bool; 3],
                      f1: RawJointStepFactor<'static>,
                      f2: RawJointStepFactor<'static>,
                      y: Option<f64>| {
            MultiWaveSingleArmParticipant {
                id,
                cluster: None,
                baseline_population_weight: 1.0,
                observed: obs.to_vec(),
                outcome: y,
                policy: MultiWaveArmPredictions {
                    factors: vec![StepFactor::Uncapped(f1), StepFactor::Uncapped(f2)],
                    m_natural: vec![Some(m1_val), obs[1].then_some(m2_val)],
                    m_shifted: vec![Some(m1_val), obs[1].then_some(m2_val)],
                },
            }
        };
        let rows = vec![
            mk_row(
                "r0",
                [true, false, false],
                RawJointStepFactor::censored("policy", &FINAL),
                RawJointStepFactor::unreached("policy", &FINAL),
                None,
            ),
            mk_row(
                "r1",
                [true, false, false],
                RawJointStepFactor::censored("policy", &FINAL),
                RawJointStepFactor::unreached("policy", &FINAL),
                None,
            ),
            mk_row(
                "r2",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                Some(1.0),
            ),
            mk_row(
                "r3",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                Some(2.0),
            ),
            mk_row(
                "r4",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                Some(3.0),
            ),
            mk_row(
                "r5",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                Some(4.0),
            ),
            mk_row(
                "r6",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, h1_val).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap(),
                Some(2.0),
            ),
            mk_row(
                "r7",
                [true, true, true],
                RawJointStepFactor::from_observed_value("policy", &FINAL, h1_val).unwrap(),
                RawJointStepFactor::from_observed_value("policy", &FINAL, h2_val).unwrap(),
                Some(truth),
            ),
        ];
        let fit = evaluate_multi_wave_single_arm(
            SingleArmSpecification {
                arm: "policy",
                trim: Trim::try_from(1.0).unwrap(),
                sampling_unit: SamplingUnit::Participant,
                weight_mechanism: WeightMechanism::KnownBaselineRule,
            },
            &rows,
            InferenceRequest::PointAllowed,
            OutcomeScale::Continuous,
            false,
        )
        .unwrap();
        close(fit.estimate.point, truth);
    }
}

#[test]
fn single_arm_binary_out_of_range_and_interval_gates() {
    let rows = vec![
        MultiWaveSingleArmParticipant {
            id: "a",
            cluster: Some("only"),
            baseline_population_weight: 1.0,
            observed: vec![true, true],
            outcome: Some(1.0),
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value("policy", &FINAL, 3.0).unwrap(),
                )],
                m_natural: vec![Some(0.2)],
                m_shifted: vec![Some(0.6)],
            },
        },
        MultiWaveSingleArmParticipant {
            id: "b",
            cluster: Some("only"),
            baseline_population_weight: 1.0,
            observed: vec![true, true],
            outcome: Some(1.0),
            policy: MultiWaveArmPredictions {
                factors: vec![StepFactor::Uncapped(
                    RawJointStepFactor::from_observed_value("policy", &FINAL, 3.0).unwrap(),
                )],
                m_natural: vec![Some(0.2)],
                m_shifted: vec![Some(0.6)],
            },
        },
    ];
    let spec = SingleArmSpecification {
        arm: "policy",
        trim: Trim::try_from(1.0).unwrap(),
        sampling_unit: SamplingUnit::Cluster,
        weight_mechanism: WeightMechanism::KnownBaselineRule,
    };
    // phi = 0.6 + 3*(1.0 - 0.2) = 3.0 > 1.0, retained unprojected!
    let fit = evaluate_multi_wave_single_arm(
        spec,
        &rows,
        InferenceRequest::PointAllowed,
        OutcomeScale::Binary,
        false,
    )
    .unwrap();
    close(fit.estimate.point, 3.0);
    assert!(fit.estimate.standard_error.is_none());
    assert_eq!(
        fit.interval_unavailable_reasons,
        ["causal_interval_unavailable_too_few_units"]
    );
    assert!(evaluate_multi_wave_single_arm(
        spec,
        &rows,
        InferenceRequest::IntervalRequired,
        OutcomeScale::Binary,
        false,
    )
    .is_err());
}

#[test]
fn per_occasion_positive_thresholds_and_empty_slots_validate_and_match_explicit_shift() {
    use margot_data::MultiWaveCap;

    let trim = Trim::with_scope(0.5, TrimScope::PerOccasionPositive).unwrap();
    let pos = |v: f64| RawJointStepFactor::from_observed_value("policy", &FINAL, v).unwrap();
    let pzero = || RawJointStepFactor::from_observed_value("policy", &FINAL, 0.0).unwrap();

    // Two occasions with distinct thresholds: wave 1 median = 2.0, wave 2 median = 10.0.
    let raw_steps = vec![
        vec![pos(1.0), pos(6.0)],
        vec![pos(2.0), pos(10.0)],
        vec![pos(4.0), pos(20.0)],
    ];
    let cap = MultiWaveCap::fit_multi_wave_with_trim("policy", FINAL.clone(), &raw_steps, trim)
        .unwrap()
        .unwrap();
    assert_eq!(cap.threshold_at(0).unwrap(), Some(2.0));
    assert_eq!(cap.threshold_at(1).unwrap(), Some(10.0));

    let make_rows = |capped: bool| {
        raw_steps
            .iter()
            .enumerate()
            .map(|(i, s)| MultiWaveSingleArmParticipant {
                id: match i {
                    0 => "p0",
                    1 => "p1",
                    _ => "p2",
                },
                cluster: None,
                baseline_population_weight: 1.0,
                observed: vec![true, true, true],
                outcome: Some(10.0 + i as f64),
                policy: MultiWaveArmPredictions {
                    factors: s
                        .iter()
                        .enumerate()
                        .map(|(t, &step)| {
                            if capped {
                                StepFactor::Capped(cap.apply_at(t, step).unwrap())
                            } else {
                                StepFactor::Uncapped(step)
                            }
                        })
                        .collect(),
                    m_natural: vec![Some(1.0), Some(3.0)],
                    m_shifted: vec![Some(2.0), Some(4.0)],
                },
            })
            .collect::<Vec<_>>()
    };

    let spec_capped = SingleArmSpecification {
        arm: "policy",
        trim,
        sampling_unit: SamplingUnit::Participant,
        weight_mechanism: WeightMechanism::KnownBaselineRule,
    };
    let spec_raw = SingleArmSpecification {
        trim: Trim::UNTRIMMED,
        ..spec_capped
    };
    let est_capped = evaluate_multi_wave_single_arm(
        spec_capped,
        &make_rows(true),
        InferenceRequest::IntervalRequired,
        OutcomeScale::Continuous,
        true,
    )
    .unwrap();
    let est_raw = evaluate_multi_wave_single_arm(
        spec_raw,
        &make_rows(false),
        InferenceRequest::IntervalRequired,
        OutcomeScale::Continuous,
        true,
    )
    .unwrap();
    assert_eq!(est_capped.threshold, None);
    close(
        est_capped
            .estimate
            .diagnostics
            .untrimmed_correction_shift
            .unwrap(),
        est_raw.estimate.point - est_capped.estimate.point,
    );

    // Empty positive-only wave 2 accepts observed policy zeros, rejects a raw positive in that slot.
    let empty_w2 = vec![vec![pos(1.0), pzero()], vec![pos(3.0), pzero()]];
    let cap_empty =
        MultiWaveCap::fit_multi_wave_with_trim("policy", FINAL.clone(), &empty_w2, trim)
            .unwrap()
            .unwrap();
    assert_eq!(cap_empty.threshold_at(1).unwrap(), None);
    let ok_rows: Vec<_> = empty_w2
        .iter()
        .enumerate()
        .map(|(i, s)| MultiWaveSingleArmParticipant {
            id: if i == 0 { "a" } else { "b" },
            cluster: None,
            baseline_population_weight: 1.0,
            observed: vec![true, true, true],
            outcome: Some(5.0),
            policy: MultiWaveArmPredictions {
                factors: vec![
                    StepFactor::Capped(cap_empty.apply_at(0, s[0]).unwrap()),
                    StepFactor::Capped(cap_empty.apply_at(1, s[1]).unwrap()),
                ],
                m_natural: vec![Some(1.0), Some(2.0)],
                m_shifted: vec![Some(1.5), Some(2.5)],
            },
        })
        .collect();
    assert!(evaluate_multi_wave_single_arm(
        spec_capped,
        &ok_rows,
        InferenceRequest::PointAllowed,
        OutcomeScale::Continuous,
        false,
    )
    .is_ok());

    let mut bad_rows = ok_rows;
    bad_rows[0].policy.factors[1] = StepFactor::Capped(cap_empty.apply_at(1, pos(2.0)).unwrap());
    assert!(evaluate_multi_wave_single_arm(
        spec_capped,
        &bad_rows,
        InferenceRequest::PointAllowed,
        OutcomeScale::Continuous,
        false,
    )
    .is_err());

    // Swapping per-occasion cap indices between wave 0 and wave 1 must be rejected.
    let swapped: Vec<_> = raw_steps
        .iter()
        .enumerate()
        .map(|(i, s)| MultiWaveSingleArmParticipant {
            id: match i {
                0 => "p0",
                1 => "p1",
                _ => "p2",
            },
            cluster: None,
            baseline_population_weight: 1.0,
            observed: vec![true, true, true],
            outcome: Some(10.0 + i as f64),
            policy: MultiWaveArmPredictions {
                factors: vec![
                    StepFactor::Capped(cap.apply_at(1, s[0]).unwrap()),
                    StepFactor::Capped(cap.apply_at(0, s[1]).unwrap()),
                ],
                m_natural: vec![Some(1.0), Some(3.0)],
                m_shifted: vec![Some(2.0), Some(4.0)],
            },
        })
        .collect();
    assert!(evaluate_multi_wave_single_arm(
        spec_capped,
        &swapped,
        InferenceRequest::PointAllowed,
        OutcomeScale::Continuous,
        false,
    )
    .is_err());
}
