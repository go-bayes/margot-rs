//! Tagged policy decoding and aggregate exposure-policy support for estimation.
use crate::Result;
use margot_data::{
    ContinuousPolicy, DataError, Law, MultiWaveRow, PolicyInput, PolicyRatioState, ResolvedPolicy,
    TransitionKernel,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn read_tagged_policy(value: serde_json::Value) -> serde_json::Result<PolicyInput> {
    use serde::de::Error;
    if !value.is_object() || !value["kind"].is_string() {
        return Err(serde_json::Error::custom(
            "expected an explicit policy object with a string kind",
        ));
    }
    serde_json::from_value(value)
}

pub(crate) fn tagged_policy<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<PolicyInput, D::Error> {
    read_tagged_policy(margot_core::encoding::deserialize_unique_json(de)?)
        .map_err(serde::de::Error::custom)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PolicyPrevalence {
    pub level: i32,
    pub observed_weighted_prevalence: Option<f64>,
    pub implied_shifted_prevalence: Option<f64>,
    pub zero_fitted_destination_mass_count: usize,
    pub weighted_unsupported_policy_mass: f64,
    pub unseen_demanded_level_in_training_fold_count: usize,
}

pub(crate) fn divide(a: f64, b: f64) -> Option<f64> {
    let result = a / b;
    (b > 0.0 && result.is_finite()).then_some(result)
}
pub(crate) fn fraction(a: usize, b: usize) -> Option<f64> {
    divide(a as f64, b as f64)
}
// Estimation reports retain the original support fields and add kernel-specific summaries.
#[derive(Debug, Serialize, Deserialize)]
pub struct RunPolicySummary {
    pub policy: ResolvedPolicy,
    pub occasions: Vec<RunPolicyOccasion>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct RunPolicyOccasion {
    pub occasion: usize,
    pub prevalence: Vec<PolicyPrevalence>,
    pub policy_zero_count: usize,
    pub mechanical_branch_count: usize,
    pub estimated_positive_count: usize,
    pub upper_tail_gt_10_fraction: Option<f64>,
    pub lower_tail_lt_0_1_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singular_shift_fraction: Option<f64>,
}

pub(crate) fn policy_kinds(
    policies: &BTreeMap<String, RunPolicySummary>,
) -> BTreeMap<String, String> {
    policies
        .iter()
        .map(|(arm, summary)| (arm.clone(), summary.policy.kind().into()))
        .collect()
}

pub(crate) fn run_policy_summaries<'a, K: std::borrow::Borrow<TransitionKernel>>(
    kernels: [impl AsRef<[K]>; 2],
    rows: impl Iterator<Item = (&'a str, f64, &'a [Option<i32>])> + Clone,
    laws: impl Fn(&str, usize) -> Option<&'a Law>,
    membership: impl Iterator<Item = (&'a str, u16)>,
) -> Result<BTreeMap<String, RunPolicySummary>> {
    run_policy_summaries_for_arms(["natural", "shift"], kernels, rows, laws, membership)
}

pub(crate) fn run_policy_summaries_for_arms<
    'a,
    K: std::borrow::Borrow<TransitionKernel>,
    const A: usize,
>(
    arms: [&str; A],
    kernels: [impl AsRef<[K]>; A],
    rows: impl Iterator<Item = (&'a str, f64, &'a [Option<i32>])> + Clone,
    laws: impl Fn(&str, usize) -> Option<&'a Law>,
    membership: impl Iterator<Item = (&'a str, u16)>,
) -> Result<BTreeMap<String, RunPolicySummary>> {
    let membership: BTreeMap<_, _> = membership.collect();
    arms.into_iter()
        .zip(kernels)
        .map(|(arm, kernels)| {
            let kernels = kernels.as_ref();
            let mut positive_paths = kernels
                .iter()
                .any(|kernel| {
                    let kernel = kernel.borrow();
                    kernel.is_tagged() && !kernel.is_identity()
                })
                .then(|| rows.clone().map(|(id, _, _)| id).collect::<BTreeSet<_>>());
            let mut occasions = Vec::new();
            for (t, kernel) in kernels.iter().map(std::borrow::Borrow::borrow).enumerate() {
                if let Some(paths) = &mut positive_paths {
                    paths.retain(|id| laws(id, t).is_some());
                }
                let width = kernel.domain().len();
                let mut totals = vec![(0.0, 0.0, 0, 0.0, 0); width];
                let mut weight_sum = 0.0;
                let mut zeros = 0;
                let mut mechanical = 0;
                let mut estimated = 0;
                let mut upper = 0;
                let mut lower = 0;
                let mut counts = vec![0; width];
                let mut held_out = BTreeMap::<_, Vec<_>>::new();
                let reached = || {
                    rows.clone().filter_map(|(id, weight, exposure)| {
                        exposure[t].map(|level| {
                            (id, weight, kernel.index(level).expect("validated exposure"))
                        })
                    })
                };
                for (id, _, level) in reached() {
                    counts[level] += 1;
                    held_out
                        .entry(membership[id])
                        .or_insert_with(|| vec![0; width])[level] += 1;
                }
                for (id, weight, observed) in reached() {
                    weight_sum += weight;
                    totals[observed].0 += weight;
                    let g = laws(id, t)
                        .map(|law| law.g.as_slice())
                        .filter(|g| !g.is_empty());
                    if let Some(g) = g {
                        let ratio = kernel.diagnostic_ratio(observed, g);
                        if let Some(paths) = &mut positive_paths {
                            if ratio.value() == 0.0 {
                                paths.remove(id);
                            }
                        }
                        match ratio.state() {
                            PolicyRatioState::PolicyZero => zeros += 1,
                            PolicyRatioState::Identity | PolicyRatioState::Mechanical => {
                                mechanical += 1
                            }
                            PolicyRatioState::Positive => {
                                estimated += 1;
                                upper += usize::from(ratio.value() > 10.0);
                                lower += usize::from(ratio.value() < 0.1);
                            }
                            _ => (),
                        }
                    } else if kernel.is_identity() {
                        mechanical += 1;
                    }
                    for (d, total) in totals.iter_mut().enumerate() {
                        total.1 += weight * kernel.probability(observed, d);
                        if let Some(g) = g {
                            if let Some(mass) = kernel.unsupported_mass(d, g) {
                                total.2 += 1;
                                total.3 += weight * mass;
                            }
                            if counts[d] == held_out[&membership[id]][d]
                                && g.iter().enumerate().any(|(source, &mass)| {
                                    source != d && mass > 0.0 && kernel.probability(source, d) > 0.0
                                })
                            {
                                total.4 += 1;
                            }
                        }
                    }
                }
                if kernel.is_tagged() && !kernel.is_identity() {
                    if totals.iter().any(|total| total.2 > 0) {
                        return Err(
                            DataError("zero fitted mass at policy-demanded destination").into()
                        );
                    }
                    if totals.iter().any(|total| total.4 > 0) {
                        return Err(DataError(
                            "policy-demanded level unseen in outer training fold",
                        )
                        .into());
                    }
                }
                if positive_paths.as_ref().is_some_and(BTreeSet::is_empty) {
                    return Err(DataError("empty cumulative positive policy support").into());
                }
                let prevalence = kernel
                    .domain()
                    .iter()
                    .zip(totals)
                    .map(
                        |(&level, (observed, shifted, zero, mass, unseen))| PolicyPrevalence {
                            level,
                            observed_weighted_prevalence: divide(observed, weight_sum),
                            implied_shifted_prevalence: divide(shifted, weight_sum),
                            zero_fitted_destination_mass_count: zero,
                            weighted_unsupported_policy_mass: mass,
                            unseen_demanded_level_in_training_fold_count: unseen,
                        },
                    )
                    .collect();
                occasions.push(RunPolicyOccasion {
                    occasion: t + 1,
                    prevalence,
                    policy_zero_count: zeros,
                    mechanical_branch_count: mechanical,
                    estimated_positive_count: estimated,
                    upper_tail_gt_10_fraction: fraction(upper, estimated),
                    lower_tail_lt_0_1_fraction: fraction(lower, estimated),
                    changed_fraction: None,
                    singular_shift_fraction: None,
                });
            }
            Ok((
                arm.to_owned(),
                RunPolicySummary {
                    policy: PolicyInput::resolved(kernels).into(),
                    occasions,
                },
            ))
        })
        .collect()
}

pub(crate) fn continuous_run_policy_summaries_for_arms<'a, const A: usize>(
    arms: [&str; A],
    policies: [&ContinuousPolicy; A],
    rows: &[MultiWaveRow<'a>],
    laws: impl Fn(&str, usize) -> Option<&'a Law>,
) -> Result<BTreeMap<String, RunPolicySummary>> {
    arms.into_iter()
        .zip(policies)
        .map(|(arm, policy)| {
            let mut occasions = Vec::with_capacity(policy.waves().len());
            for (t, wave) in policy.waves().iter().enumerate() {
                let mut zeros = 0usize;
                let mut mechanical = 0usize;
                let mut estimated = 0usize;
                let mut upper = 0usize;
                let mut lower = 0usize;
                for row in rows {
                    if !row.observed[t] {
                        continue;
                    }
                    let ratio = if wave.is_identity() {
                        wave.identity_ratio()
                    } else {
                        let law = laws(row.id, t).ok_or(DataError("missing reached law"))?;
                        let p = law
                            .p_shift
                            .ok_or(DataError("missing continuous density-ratio probability"))?;
                        wave.ratio(row.row_index, p)?
                    };
                    match ratio.state() {
                        PolicyRatioState::PolicyZero => zeros += 1,
                        PolicyRatioState::Identity | PolicyRatioState::Mechanical => {
                            mechanical += 1
                        }
                        PolicyRatioState::Positive => {
                            estimated += 1;
                            upper += usize::from(ratio.value() > 10.0);
                            lower += usize::from(ratio.value() < 0.1);
                        }
                        PolicyRatioState::EstimatedZero => {}
                        PolicyRatioState::ZeroDenominator | PolicyRatioState::NonFinite => {
                            return Err(DataError("invalid continuous exposure ratio").into())
                        }
                    }
                }
                let audit = wave.audit();
                occasions.push(RunPolicyOccasion {
                    occasion: t + 1,
                    prevalence: Vec::new(),
                    policy_zero_count: zeros,
                    mechanical_branch_count: mechanical,
                    estimated_positive_count: estimated,
                    upper_tail_gt_10_fraction: fraction(upper, estimated),
                    lower_tail_lt_0_1_fraction: fraction(lower, estimated),
                    changed_fraction: Some(audit.changed_fraction),
                    singular_shift_fraction: Some(audit.singular_shift_fraction),
                });
            }
            Ok((
                arm.to_owned(),
                RunPolicySummary {
                    policy: ResolvedPolicy::Continuous(policy.to_report()),
                    occasions,
                },
            ))
        })
        .collect()
}
