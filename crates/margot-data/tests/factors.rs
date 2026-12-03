#![forbid(unsafe_code)]
use margot_data::*;

static FINAL: CapScope = CapScope::FinalCohort;

#[test]
fn pooled_type_seven_retains_a_tiny_positive_rank() {
    let raw = |value| RawJointStepFactor::from_observed_value("lower", &FINAL, value).unwrap();
    let cap = PooledCap::fit("lower", FINAL.clone(), &[[raw(0.0), raw(1.0)]], 1e-18)
        .unwrap()
        .unwrap();
    assert_eq!(cap.threshold(), 1e-18);
}

#[test]
fn occasion_support_requires_positive_finite_baseline_weights() {
    let ratio = PolicySpec::new(vec![0, 1], vec![0, 1])
        .unwrap()
        .identity_ratio(0)
        .unwrap();
    let steps = [[RawJointStepFactor::observed("arm", &FINAL, ratio, 1.0).unwrap()]];
    let support = |weight| {
        occasion_support(
            [weight].into_iter(),
            &steps,
            &[[Some(ratio)]],
            &[true],
            None,
        )
    };
    for weight in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(support(weight).is_err(), "accepted weight {weight}");
    }
    assert_eq!(support(1.0).unwrap()[0].effective_sample_size, Some(1.0));
}

#[test]
fn multi_wave_factors_reject_duplicate_ids_even_when_law_count_matches() {
    let rows = ["p", "p"].map(|id| MultiWaveRow {
        id,
        cluster: None,
        weight: 1.0,
        observed: vec![true; 3],
        exposure: vec![Some(0); 2],
        outcome: Some(1.0),
    });
    let laws = ["p", "q"]
        .into_iter()
        .map(|id| (id.to_owned(), vec![Some(Law { g: vec![], q: 1.0 }); 2]))
        .collect();
    let policies = vec![PolicySpec::new(vec![0, 1], vec![0, 1]).unwrap(); 2];
    assert!(matches!(
        compute_multi_wave_factors(&rows, &laws, &policies, &[true; 2], "arm", &FINAL, 1.0),
        Err(DataError("duplicate factor participant ID"))
    ));
}

#[test]
fn complete_preimages_and_ordered_division() {
    let lower = PolicySpec::new(vec![0, 1, 2], vec![0, 0, 1]).unwrap();
    assert_eq!(lower.preimage(0).unwrap(), [0, 1]);
    let p = [0.2, 0.5, 0.3];
    for (observed, expected) in [(0, 3.5), (1, 0.6), (2, 0.0)] {
        assert!((lower.ratio(observed, &p).unwrap().value() - expected).abs() < 1e-14);
    }
    let empty = lower.ratio(2, &[0.5, 0.5, 0.0]).unwrap();
    assert!(empty.observed_mass_zero());
    assert_eq!(empty.state(), PolicyRatioState::PolicyZero);
    let identity = PolicySpec::new(vec![0, 1, 2], vec![0, 1, 2])
        .unwrap()
        .ratio(2, &[0.5, 0.5, 0.0])
        .unwrap();
    assert_eq!(identity.value(), 1.0);
    assert!(identity.observed_mass_zero());
    assert!(lower.ratio(1, &[1.0, 0.0, 0.0]).is_err());
    assert!(lower.ratio(0, &[0.0, 1.0, 0.0]).is_err());
    assert!(lower.ratio(0, &[0.1, 0.1, 0.1]).is_err());
    assert!(lower.ratio(2, &[f64::NAN, 0.5, 0.5]).is_err());
    assert!(RawJointStepFactor::observed("lower", &FINAL, identity, 0.0).is_err());
    assert_eq!(
        RawJointStepFactor::observed("lower", &FINAL, identity, 0.25)
            .unwrap()
            .value(),
        4.0
    );
}
#[test]
fn pooled_type7_includes_all_zeros_and_keeps_raw_factors() {
    let policy = PolicySpec::new(vec![0, 1], vec![0, 0]).unwrap();
    let mass = [1.0, 0.0];
    let one = policy.ratio(0, &mass).unwrap();
    let pos = |q| RawJointStepFactor::observed("lower", &FINAL, one, q).unwrap();
    let zero = RawJointStepFactor::observed("lower", &FINAL, policy.ratio(1, &mass).unwrap(), 0.5)
        .unwrap();
    let rows = [
        [
            RawJointStepFactor::censored("lower", &FINAL),
            RawJointStepFactor::unreached("lower", &FINAL),
        ],
        [zero, pos(0.5)],
        [pos(1.0), pos(0.1)],
    ];
    let cap = PooledCap::fit("lower", CapScope::FinalCohort, &rows, 0.99)
        .unwrap()
        .unwrap();
    // Sorted pool [0,0,0,1,2,10]. R type 7: h=5.95, 2 + .95*(10-2).
    assert_eq!(cap.threshold().to_bits(), 0x4023333333333334);
    assert_eq!(
        cap.counts(),
        &[
            FactorCounts {
                unreached: 0,
                reached_censored: 1,
                policy_zero: 1,
                positive: 1,
                above_cap: 0
            },
            FactorCounts {
                unreached: 1,
                reached_censored: 0,
                policy_zero: 0,
                positive: 2,
                above_cap: 1
            }
        ]
    );
    assert_eq!(rows[2][1].value(), 10.0);
    assert_eq!(cap.apply(rows[2][1]).unwrap().value(), cap.threshold());
    let scope = CapScope::Training("s".into());
    let train = RawJointStepFactor::observed("lower", &scope, one, 1.0).unwrap();
    let training = PooledCap::fit("lower", scope.clone(), &[[train, train]], 0.99)
        .unwrap()
        .unwrap();
    assert!(training.apply(rows[2][1]).is_err());
    assert!(cap.apply(train).is_err());
    let other_scope = CapScope::Training("another split".into());
    let other = RawJointStepFactor::observed("lower", &other_scope, one, 1.0).unwrap();
    assert!(training.apply(other).is_err());
    let wrong_arm = RawJointStepFactor::observed("other", &FINAL, one, 1.0).unwrap();
    assert!(cap.apply(wrong_arm).is_err());
    assert!(PooledCap::fit("lower", CapScope::FinalCohort, &[[train, train]], 0.99).is_err());
    assert!(PooledCap::fit("lower", CapScope::FinalCohort, &[[wrong_arm, train]], 0.99).is_err());
    assert!(PooledCap::fit("lower", CapScope::FinalCohort, &[[zero, zero]], 0.99).is_err());
    assert!(
        PooledCap::fit("lower", CapScope::FinalCohort, &[[zero, zero]], 1.0)
            .unwrap()
            .is_none()
    );
    for invalid in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        assert!(PooledCap::fit("lower", CapScope::FinalCohort, &rows, invalid).is_err());
    }
    let almost_uncapped = PooledCap::fit("lower", CapScope::FinalCohort, &rows, 0.999)
        .unwrap()
        .unwrap();
    assert!((almost_uncapped.threshold() - 9.96).abs() < 1e-14);
    let mut almost_all_zero = vec![[zero, zero]; 50];
    almost_all_zero[0][0] = pos(1.0);
    // Big-endian IEEE doubles from R's quantile(x, .99, type = 7).
    assert_eq!(
        PooledCap::fit("lower", CapScope::FinalCohort, &almost_all_zero, 0.99)
            .unwrap()
            .unwrap()
            .threshold()
            .to_bits(),
        0x3f847ae147ae2000
    );
    for (row, bits) in [
        ([pos(1.0), pos(0.5)], 0x3fffd70a3d70a3d7),
        ([pos(1.0), pos(1.0)], 0x3ff0000000000000),
    ] {
        assert_eq!(
            PooledCap::fit("lower", CapScope::FinalCohort, &[row], 0.99)
                .unwrap()
                .unwrap()
                .threshold()
                .to_bits(),
            bits
        );
    }
}

#[test]
fn multi_wave_type_seven_includes_structural_zeros_and_identity_mass() {
    let ids: Vec<_> = (0..33).map(|i| format!("p{i}")).collect();
    let rows: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| MultiWaveRow {
            id,
            cluster: None,
            weight: 1.0,
            observed: vec![true, i > 0, i > 0, i > 0],
            exposure: vec![Some(1), (i > 0).then_some(1), (i > 0).then_some(1)],
            outcome: (i > 0).then_some(1.),
        })
        .collect();
    let identity = PolicySpec::new(vec![0, 1], vec![0, 1]).unwrap();
    let policies = vec![identity; 3];
    let laws = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (
                r.id.to_owned(),
                (0..3)
                    .map(|t| {
                        r.observed[t].then(|| Law {
                            g: if t == 0 { vec![] } else { vec![1., 0.] },
                            q: match (i, t) {
                                (1, 1) => 0.25,
                                (1, 2) => 0.125,
                                _ => 1.0,
                            },
                        })
                    })
                    .collect(),
            )
        })
        .collect();
    let fit = compute_multi_wave_factors(
        &rows,
        &laws,
        &policies,
        &[true, false, false],
        "arm",
        &FINAL,
        0.99,
    )
    .unwrap();
    // The 98th and 99th order statistics are 4 and 8. R's type-7 index is
    // 1 + 98 * .99, including all three zero steps for the first participant.
    assert_eq!(
        fit.cap.unwrap().threshold().to_bits(),
        0x4010_51eb_851e_b840
    );
    assert_eq!(fit.raw_exposure_ratios[0], [Some(1.), None, None]);
    assert_eq!(fit.support[0].zero_observed_mass, 0);
    assert_eq!(fit.support[1].zero_observed_mass, 32);
    assert_eq!(fit.support[2].positive_above_cap, 1);
    let threshold = fit.support[2].cap_threshold.unwrap();
    assert_eq!(fit.support[0].retained_factor_mass_fraction, Some(1.0));
    assert_eq!(fit.support[1].retained_factor_mass_fraction, Some(1.0));
    assert!(
        (fit.support[2].retained_factor_mass_fraction.unwrap() - (31.0 + threshold) / 39.0).abs()
            < 1e-14
    );
}

#[test]
fn retained_mass_uses_positive_observed_factors_and_handles_large_sums() {
    let positive = RawJointStepFactor::from_observed_value("arm", &FINAL, f64::MAX).unwrap();
    let zero = RawJointStepFactor::from_observed_value("arm", &FINAL, 0.0).unwrap();
    let censored = RawJointStepFactor::censored("arm", &FINAL);
    let steps = [[positive, zero], [positive, censored]];
    for (cap, expected) in [(None, 1.0), (Some(f64::MAX / 4.0), 0.25)] {
        let support = occasion_support(
            [2.0, 3.0].into_iter(),
            &steps,
            &[[None; 2]; 2],
            &[false; 2],
            cap,
        )
        .unwrap();
        assert_eq!(support[0].retained_factor_mass_fraction, Some(expected));
        assert_eq!(support[1].retained_factor_mass_fraction, None);
        assert_eq!(support[0].cap_threshold, cap);
    }

    let empty = vec![vec![zero, zero]];
    assert!(
        MultiWaveCap::fit_multi_wave("arm", FINAL.clone(), &empty, 1.0)
            .unwrap()
            .is_none()
    );
    assert!(MultiWaveCap::fit_multi_wave("arm", FINAL.clone(), &empty, 0.999).is_err());
}
