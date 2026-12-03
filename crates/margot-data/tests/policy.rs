#![forbid(unsafe_code)]
use margot_data::{kernel, PolicyInput, PolicyRatioState, PolicySpec, TransitionKernel};

#[test]
fn deterministic_kernel_preserves_legacy_ratio_bits_and_one_hot_rows() {
    let domain = vec![7, -3, 2];
    let map = vec![2, -3, 2];
    let old = PolicySpec::new(domain.clone(), map.clone()).unwrap();
    let new = TransitionKernel::deterministic(&domain, map).unwrap();
    let p = [0.15, 0.30, 0.55];
    for level in domain {
        let legacy = old.ratio(level, &p).unwrap();
        let resolved = new.ratio(level, &p).unwrap();
        assert_eq!(legacy.value().to_bits(), resolved.value().to_bits());
        assert_eq!(legacy.state(), resolved.state());
        assert_eq!(
            new.destinations(level).unwrap().collect::<Vec<_>>(),
            [(old.assign(level).unwrap(), 1.0)]
        );
    }
}

#[test]
fn estimated_zero_is_a_policy_zero_only_for_legacy_maps() {
    let domain = vec![0, 1, 2];
    let images = vec![1, 1, 0];
    let legacy = PolicySpec::new(domain.clone(), images.clone()).unwrap();
    let tagged = PolicyInput::DeterministicMap {
        images: Some(images),
        by_occasion: None,
    }
    .resolve(&domain, 1)
    .unwrap();
    let p = [0.4, 0.6, 0.0];
    assert_eq!(
        legacy.as_ref().ratio(0, &p).unwrap().state(),
        PolicyRatioState::PolicyZero
    );
    assert_eq!(
        tagged[0].ratio(0, &p).unwrap().state(),
        PolicyRatioState::EstimatedZero
    );
}

#[test]
fn risk_ratio_branches_use_treated_level_and_delta_in_domain_order() {
    let domain = [7, -3];
    let p = [0.25, 0.75];
    let up = TransitionKernel::risk_ratio_ipsi(&domain, 7, 2.0).unwrap();
    let down = TransitionKernel::risk_ratio_ipsi(&domain, 7, 0.5).unwrap();
    let identity = TransitionKernel::risk_ratio_ipsi(&domain, 7, 1.0).unwrap();
    assert!(identity.is_identity());
    assert_eq!(identity.ratio(7, &[0.0, 1.0]).unwrap().value(), 1.0);
    assert_eq!(up.shifted_mass(0, &p), 0.625);
    assert_eq!(down.shifted_mass(0, &p), 0.125);
    assert_eq!(up.ratio(7, &p).unwrap().value(), 2.5);
    assert_eq!(down.ratio(7, &p).unwrap().value(), 0.5);
    assert_eq!(
        down.ratio(7, &p).unwrap().state(),
        PolicyRatioState::Mechanical
    );
    assert_eq!(up.ratio(-3, &p).unwrap().value(), 0.5);
    assert_eq!(
        kernel(&[up.clone(), down.clone()], -3, 0)
            .unwrap()
            .collect::<Vec<_>>(),
        [(7, 0.5), (-3, 0.5)]
    );
    assert_eq!(up.unsupported_mass(0, &[0.0, 1.0]), Some(0.5));
    assert_eq!(down.unsupported_mass(1, &[1.0, 0.0]), Some(0.5));
    assert!(up.ratio(-3, &[0.0, 1.0]).is_err());
    assert!(down.ratio(7, &[1.0, 0.0]).is_err());
    for delta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(TransitionKernel::risk_ratio_ipsi(&domain, 7, delta).is_err());
    }
}

#[test]
fn generic_matrices_validate_and_normalise() {
    let domain = [0, 1];
    for matrix in [
        vec![vec![-0.1, 1.1], vec![0.0, 1.0]],
        vec![vec![0.4, 0.5], vec![0.0, 1.0]],
        vec![vec![0.4, 0.6]],
        vec![vec![1.0], vec![0.0, 1.0]],
        vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]],
    ] {
        assert!(TransitionKernel::matrix(&domain, matrix).is_err());
    }
    let near = TransitionKernel::matrix(&domain, vec![vec![0.4, 0.6000000000002], vec![0.0, 1.0]])
        .unwrap();
    assert!(
        (near.destinations(0).unwrap().map(|(_, w)| w).sum::<f64>() - 1.0).abs() <= f64::EPSILON
    );
    assert!(
        TransitionKernel::matrix(&domain, vec![vec![1.0, 0.0], vec![0.0, 1.0]])
            .unwrap()
            .is_identity()
    );
}
