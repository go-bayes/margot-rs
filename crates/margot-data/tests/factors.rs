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
        row_index: 0,
        id,
        cluster: None,
        weight: 1.0,
        observed: vec![true; 3],
        exposure: vec![Some(0); 2],
        exposure_continuous: Vec::new(),
        outcome: Some(1.0),
    });
    let laws = ["p", "q"]
        .into_iter()
        .map(|id| {
            (
                id.to_owned(),
                vec![
                    Some(Law {
                        g: vec![],
                        p_shift: None,
                        q: 1.0,
                    });
                    2
                ],
            )
        })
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
            row_index: i,
            id,
            cluster: None,
            weight: 1.0,
            observed: vec![true, i > 0, i > 0, i > 0],
            exposure: vec![Some(1), (i > 0).then_some(1), (i > 0).then_some(1)],
            exposure_continuous: Vec::new(),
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
                            p_shift: None,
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

#[test]
fn exact_clipping_fixture_and_invariance_across_trim_scopes() {
    use margot_core::{Trim, TrimScope};

    let pos = |v: f64| RawJointStepFactor::from_observed_value("arm", &FINAL, v).unwrap();
    let cens = || RawJointStepFactor::censored("arm", &FINAL);
    let unr = || RawJointStepFactor::unreached("arm", &FINAL);
    let pzero = || RawJointStepFactor::from_observed_value("arm", &FINAL, 0.0).unwrap();

    // 1,500 baseline rows:
    // Wave 1: 1,000 observed positive factors 1..=1000, 500 censored.
    // Wave 2: 500 observed positive factors 2001..=2500, 500 censored, 500 unreached.
    // Total steps = 3,000; exactly 1,500 positive and 1,500 zero.
    let mut rows: Vec<Vec<RawJointStepFactor<'_>>> = Vec::with_capacity(1500);
    for i in 0..500 {
        rows.push(vec![pos((i + 1) as f64), pos((2001 + i) as f64)]);
    }
    for i in 500..1000 {
        rows.push(vec![pos((i + 1) as f64), cens()]);
    }
    for _ in 1000..1500 {
        rows.push(vec![cens(), unr()]);
    }
    let ratios = vec![vec![None, None]; rows.len()];
    let weights = || std::iter::repeat_n(1.0, rows.len());

    let fit_scope = |scope: TrimScope| {
        let trim = Trim::with_scope(0.99, scope).unwrap();
        let cap = MultiWaveCap::fit_multi_wave_with_trim("arm", FINAL.clone(), &rows, trim)
            .unwrap()
            .unwrap();
        let caps = cap.thresholds_for_waves(2);
        let sup =
            occasion_support_with_caps(weights(), &rows, &ratios, &[false, false], &caps).unwrap();
        (cap, sup)
    };

    // Pooled-all: 3,000 steps -> rank = 2999 * 0.99 = 2969.01 -> 30 strict exceedances on wave 2.
    let (cap_all, sup_all) = fit_scope(TrimScope::PooledAll);
    assert_eq!(cap_all.counts()[0].above_cap, 0);
    assert_eq!(cap_all.counts()[1].above_cap, 30);
    assert_eq!(sup_all[0].positive_above_cap, 0);
    assert_eq!(sup_all[1].positive_above_cap, 30);
    assert!((sup_all[1].fraction_positive_above_cap.unwrap() - 30.0 / 500.0).abs() < 1e-14);
    assert!(cap_all.shared_threshold().is_some());

    // Pooled-positive: 1,500 positive steps -> rank = 1499 * 0.99 = 1484.01 -> 15 strict exceedances on wave 2.
    let (cap_pos, sup_pos) = fit_scope(TrimScope::PooledPositive);
    assert_eq!(cap_pos.counts()[0].above_cap, 0);
    assert_eq!(cap_pos.counts()[1].above_cap, 15);
    assert_eq!(sup_pos[0].positive_above_cap, 0);
    assert_eq!(sup_pos[1].positive_above_cap, 15);
    assert!((sup_pos[1].fraction_positive_above_cap.unwrap() - 15.0 / 500.0).abs() < 1e-14);
    assert!(cap_pos.shared_threshold().is_some());

    // Per-occasion-positive: wave 1 has 1,000 positives (10 above cap = 1.0%); wave 2 has 500 positives (5 above cap = 1.0%).
    let (cap_occ, sup_occ) = fit_scope(TrimScope::PerOccasionPositive);
    assert_eq!(cap_occ.counts()[0].above_cap, 10);
    assert_eq!(cap_occ.counts()[1].above_cap, 5);
    assert_eq!(sup_occ[0].positive_above_cap, 10);
    assert_eq!(sup_occ[1].positive_above_cap, 5);
    assert!((sup_occ[0].fraction_positive_above_cap.unwrap() - 0.01).abs() < 1e-14);
    assert!((sup_occ[1].fraction_positive_above_cap.unwrap() - 0.01).abs() < 1e-14);
    assert_eq!(cap_occ.shared_threshold(), None);
    assert!(cap_occ.apply(rows[0][0]).is_err());
    let t0 = cap_occ.threshold_at(0).unwrap().unwrap();
    let t1 = cap_occ.threshold_at(1).unwrap().unwrap();
    assert!((t0 - 990.01).abs() < 1e-12);
    assert!((t1 - 2495.01).abs() < 1e-12);
    assert_eq!(sup_occ[0].cap_threshold, Some(t0));
    assert_eq!(sup_occ[1].cap_threshold, Some(t1));
    // Verify retained mass independently on wave 1.
    let raw_sum_w1: f64 = (1..=1000).map(|v| v as f64).sum();
    let cap_sum_w1: f64 = (1..=1000).map(|v| (v as f64).min(t0)).sum();
    assert!(
        (sup_occ[0].retained_factor_mass_fraction.unwrap() - cap_sum_w1 / raw_sum_w1).abs() < 1e-14
    );

    // Zero-invariance: adding zero-only rows preserves both positive-only thresholds bit-for-bit.
    let mut with_zeros = rows.clone();
    for _ in 0..500 {
        with_zeros.push(vec![cens(), unr()]);
        with_zeros.push(vec![pzero(), pzero()]);
    }
    let cap_pos_z = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &with_zeros,
        Trim::with_scope(0.99, TrimScope::PooledPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        cap_pos_z.shared_threshold().unwrap().to_bits(),
        cap_pos.shared_threshold().unwrap().to_bits()
    );
    let cap_occ_z = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &with_zeros,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(cap_occ_z.thresholds_for_waves(2), cap_occ.thresholds_for_waves(2));

    // Wave-invariance: scaling wave 2 positives leaves wave 1 per-occasion threshold unchanged.
    let mut scaled_w2 = rows.clone();
    for row in &mut scaled_w2[..500] {
        row[1] = pos(row[1].value() * 10.0);
    }
    let cap_occ_w2 = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &scaled_w2,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        cap_occ_w2.threshold_at(0).unwrap().unwrap().to_bits(),
        t0.to_bits()
    );

    // Small-n, ties, singleton, observed policy-zero wave, wholly empty positive pool, trim = 1.
    let make_1w = |vals: &[f64]| vals.iter().map(|&v| vec![pos(v)]).collect::<Vec<_>>();
    let r50 = make_1w(&(1..=50).map(|i| i as f64).collect::<Vec<_>>());
    let c50 = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &r50,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert!((c50.threshold_at(0).unwrap().unwrap() - 49.51).abs() < 1e-12);
    assert_eq!(c50.counts()[0].above_cap, 1);

    let r100 = make_1w(&(1..=100).map(|i| i as f64).collect::<Vec<_>>());
    let c100 = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &r100,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert!((c100.threshold_at(0).unwrap().unwrap() - 99.01).abs() < 1e-12);
    assert_eq!(c100.counts()[0].above_cap, 1);

    let mut tied_vals = vec![1.0; 48];
    tied_vals.extend([2.0, 2.0]);
    let rtied = make_1w(&tied_vals);
    let ctied = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &rtied,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(ctied.threshold_at(0).unwrap(), Some(2.0));
    assert_eq!(ctied.counts()[0].above_cap, 0);

    let rsingle = make_1w(&[3.5]);
    let csingle = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &rsingle,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(csingle.threshold_at(0).unwrap(), Some(3.5));

    // Observed policy-zero wave 2: threshold_at(1) is None, wave 1 keeps its threshold.
    let zero_w2 = vec![vec![pos(2.0), pzero()], vec![pos(4.0), pzero()]];
    let czw2 = MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &zero_w2,
        Trim::with_scope(0.99, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .unwrap();
    assert!(czw2.threshold_at(0).unwrap().is_some());
    assert_eq!(czw2.threshold_at(1).unwrap(), None);
    // Applying empty occasion cap to a positive validation factor passes it through raw.
    assert_eq!(czw2.apply_at(1, pos(9.0)).unwrap().value(), 9.0);

    // Wholly empty positive pool: None threshold (no error) for positive-only scopes, error for pooled_all.
    let all_zero = vec![vec![pzero(), pzero()], vec![cens(), unr()]];
    for scope in [TrimScope::PooledPositive, TrimScope::PerOccasionPositive] {
        let trim = Trim::with_scope(0.99, scope).unwrap();
        let cap = MultiWaveCap::fit_multi_wave_with_trim("arm", FINAL.clone(), &all_zero, trim)
            .unwrap()
            .unwrap();
        assert_eq!(cap.shared_threshold(), None);
        assert_eq!(cap.threshold_at(0).unwrap(), None);
        assert_eq!(cap.threshold_at(1).unwrap(), None);
    }
    assert!(MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &all_zero,
        Trim::with_scope(0.99, TrimScope::PooledAll).unwrap(),
    )
    .is_err());
    assert!(MultiWaveCap::fit_multi_wave_with_trim(
        "arm",
        FINAL.clone(),
        &all_zero,
        Trim::with_scope(1.0, TrimScope::PerOccasionPositive).unwrap(),
    )
    .unwrap()
    .is_none());
}
