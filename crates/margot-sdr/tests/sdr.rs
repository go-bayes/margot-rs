#![forbid(unsafe_code)]
use margot_data::{CapScope, PolicySpec, PooledCap, RawExposureRatio, RawJointStepFactor};
use margot_sdr::*;

static FINAL: CapScope = CapScope::FinalCohort;
const SPEC: Specification<'static> = Specification {
    shifted_arm: "lower",
    natural_arm: "natural",
    profile: Profile::UncappedReference,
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

fn apply_caps(rows: &mut [Participant<'_>]) {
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
        let cap = PooledCap::fit(arm, FINAL.clone(), &raw).unwrap();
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
    apply_caps(&mut capped);
    let result = estimate_paired(
        Specification {
            profile: Profile::PooledQuantile99,
            ..SPEC
        },
        &capped,
    )
    .unwrap();
    assert_eq!(
        result.interval_unavailable_reasons,
        ["causal_interval_unavailable_regularisation"]
    );
    assert!(result.arm_covariance.is_none());
    for arm in [&result.shifted, &result.natural, &result.contrast] {
        assert!(arm.standard_error.is_none() && arm.confidence_interval.is_none());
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
            profile: Profile::PooledQuantile99,
            ..SPEC
        },
        &capped,
    )
    .unwrap();
    assert_eq!(result.interval_unavailable_reasons.len(), 3);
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
    apply_caps(&mut rows);
    let capped = estimate_paired(
        Specification {
            profile: Profile::PooledQuantile99,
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
    apply_caps(&mut gated);
    for row in &mut gated {
        row.cluster = Some("one");
    }
    let spec = Specification {
        profile: Profile::PooledQuantile99,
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
            "causal_interval_unavailable_regularisation",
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
