//! Outcome-free cross-fitted support diagnostics for fixed exposure kernels.
use crate::checkpoint::{resolve_single_law_store_dir, LawCohort, LawRequest, LawStore};
use crate::ensemble::{
    degraded_exposure_laws, degraded_nuisance_laws, fit_with, map_ordered, AllZeroPolicy,
    Candidate, Combiner, DegradedExposureLaw, EnsembleCombination, EnsembleSpec, FitOptions,
    LearningRecord, Views,
};
use crate::multi_wave::{exposure_law_digests, indexed_task, outer_path, CompactLearning};
use crate::pipeline::{predict, thread_budget};
use crate::policy_report::{divide, fraction, read_tagged_policy, PolicyPrevalence};
use crate::{EngineError, PipelineOptions, ReportDetail, Result};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence},
    SamplingUnit, Trim, TrimScope,
};
use margot_data::*;
use margot_learners::ResponseKind;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

pub struct PositivityConfig {
    pub outer_folds: u16,
    pub inner_folds: u16,
    pub root_seed: u64,
    pub combiner: Combiner,
    pub all_zero_policy: AllZeroPolicy,
    pub exposure: Vec<Candidate>,
    pub observation: Option<Vec<Candidate>>,
    pub observation_final: Option<Vec<Candidate>>,
    pub trim: Option<Trim>,
    pub max_threads: usize,
    pub record_timings: bool,
    pub report_detail: ReportDetail,
    pub fail_on_degraded_exposure_law: bool,
    pub fail_on_degraded_nuisance_law: bool,
}

impl PositivityConfig {
    fn has_observation(&self) -> bool {
        self.observation.is_some() || self.observation_final.is_some()
    }

    fn observation_library_for(&self, t: usize, waves: usize) -> Option<&[Candidate]> {
        if t + 1 == waves {
            self.observation_final
                .as_deref()
                .or(self.observation.as_deref())
        } else {
            self.observation.as_deref()
        }
    }
}

impl<'de> Deserialize<'de> for PositivityConfig {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            outer_folds: u16,
            inner_folds: u16,
            root_seed: u64,
            combiner: Combiner,
            #[serde(default)]
            all_zero_policy: AllZeroPolicy,
            exposure: Vec<Candidate>,
            observation: Option<Vec<Candidate>>,
            #[serde(default)]
            observation_final: Option<Vec<Candidate>>,
            #[serde(default)]
            trim: Option<f64>,
            #[serde(default)]
            trim_scope: TrimScope,
            #[serde(default = "one_thread")]
            max_threads: usize,
            #[serde(default)]
            record_timings: bool,
            #[serde(default = "compact")]
            report_detail: ReportDetail,
            #[serde(default)]
            fail_on_degraded_exposure_law: bool,
            #[serde(default)]
            fail_on_degraded_nuisance_law: bool,
        }
        let wire = Wire::deserialize(de)?;
        let trim = wire
            .trim
            .map(|t| Trim::with_scope(t, wire.trim_scope))
            .transpose()
            .map_err(serde::de::Error::custom)?;
        Ok(Self {
            outer_folds: wire.outer_folds,
            inner_folds: wire.inner_folds,
            root_seed: wire.root_seed,
            combiner: wire.combiner,
            all_zero_policy: wire.all_zero_policy,
            exposure: wire.exposure,
            observation: wire.observation,
            observation_final: wire.observation_final,
            trim,
            max_threads: wire.max_threads,
            record_timings: wire.record_timings,
            report_detail: wire.report_detail,
            fail_on_degraded_exposure_law: wire.fail_on_degraded_exposure_law,
            fail_on_degraded_nuisance_law: wire.fail_on_degraded_nuisance_law,
        })
    }
}

fn one_thread() -> usize {
    1
}
fn compact() -> ReportDetail {
    ReportDetail::Compact
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositivityInput {
    pub schema_version: u32,
    #[serde(deserialize_with = "blinded_cohort")]
    pub cohort: ExposureCohortColumns,
    #[serde(deserialize_with = "unique_policies")]
    pub policies: BTreeMap<String, PolicyInput>,
    pub config: PositivityConfig,
}

fn blinded_cohort<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ExposureCohortColumns, D::Error> {
    let cohort = ExposureCohortColumns::deserialize(de)?;
    cohort
        .validate_boundary()
        .map_err(serde::de::Error::custom)?;
    Ok(cohort)
}

fn unique_policies<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<BTreeMap<String, PolicyInput>, D::Error> {
    use serde::de::Error;
    let serde_json::Value::Object(policies) = margot_core::encoding::deserialize_unique_json(de)?
    else {
        return Err(D::Error::custom("expected a named policy object"));
    };
    policies
        .into_iter()
        .map(|(name, value)| {
            read_tagged_policy(value)
                .map(|policy| (name, policy))
                .map_err(D::Error::custom)
        })
        .collect()
}

#[derive(Serialize)]
pub struct PositivityReport {
    pub schema_version: u32,
    pub report_type: &'static str,
    pub status: &'static str,
    pub engine_version: &'static str,
    pub report_detail: ReportDetail,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_type: Option<&'static str>,
    pub cohort_digest: String,
    pub fold_digest: String,
    pub domain: Vec<i32>,
    pub baseline: BaselineSummary,
    pub exposure_law_digests: Vec<String>,
    pub exposure_laws: Vec<ExposureLawSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_laws: Option<Vec<ObservationLawSummary>>,
    pub policies: BTreeMap<String, PositivityPolicyReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    pub timings: Option<PositivityTimings>,
    #[serde(flatten)]
    audit: Audit,
}

#[derive(Serialize)]
struct Audit {
    #[serde(serialize_with = "write_learning")]
    learning: (ReportDetail, Vec<LearningRecord>),
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    outer_membership: BTreeMap<String, u16>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    cross_fitted_laws: AuditLaws,
}

fn write_learning<S: serde::Serializer>(
    value: &(ReportDetail, Vec<LearningRecord>),
    out: S,
) -> std::result::Result<S::Ok, S::Error> {
    if value.0.is_full() {
        value.1.serialize(out)
    } else {
        CompactLearning(&value.1).serialize(out)
    }
}

#[derive(Serialize)]
pub struct PositivityTimings {
    pub fitting_seconds: f64,
    pub scoring_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered_shared_laws: Option<usize>,
    pub total_seconds: f64,
}

#[derive(Serialize)]
pub struct BaselineSummary {
    pub n_participants: usize,
    pub independent_units: usize,
    pub sampling_unit: SamplingUnit,
    pub baseline_weight_sum: f64,
    pub baseline_ess: f64,
    pub baseline_cluster_ess: Option<f64>,
    pub censoring_mode: &'static str,
}

#[derive(Serialize)]
pub struct ExposureLawSummary {
    pub occasion: usize,
    pub reached: usize,
    pub unreached: usize,
    pub reached_weight_sum: f64,
    pub exposure_law_digest: String,
    pub zero_observed_mass: usize,
    pub missing_predictions: usize,
    pub min_positive_observed_mass: Option<f64>,
    pub observed_mass_quantiles: Quantiles,
    pub weighted_brier_score: Option<f64>,
    pub weighted_log_loss: Option<f64>,
    pub levels: Vec<ExposureLevelSummary>,
}

#[derive(Serialize)]
pub struct ExposureLevelSummary {
    pub level: i32,
    pub observed_count: usize,
    pub min_outer_train_count: usize,
    pub zero_count_train_folds: usize,
    pub observed_weighted_prevalence: Option<f64>,
    pub mean_predicted_prob: Option<f64>,
    pub predicted_prob_quantiles: Quantiles,
    pub zero_predicted_mass_count: usize,
    pub calibration: Vec<CalibrationBin>,
}

#[derive(Serialize)]
pub struct CalibrationBin {
    pub lower: f64,
    pub upper: f64,
    pub count: usize,
    pub weight_sum: f64,
    pub mean_predicted_prob: Option<f64>,
    pub observed_weighted_prevalence: Option<f64>,
}

#[derive(Serialize)]
pub struct ObservationLawSummary {
    pub occasion: usize,
    pub reached: usize,
    pub observed_next: usize,
    pub censored_next: usize,
    pub missing_predictions: usize,
    pub weighted_retention_rate: Option<f64>,
    pub zero_q_on_observed: usize,
    pub min_positive_q_on_observed: Option<f64>,
    pub observed_q_quantiles: Quantiles,
    pub weighted_brier_score: Option<f64>,
    pub weighted_log_loss: Option<f64>,
}

#[derive(Serialize)]
pub struct PositivityPolicyReport {
    pub policy: ResolvedPolicy,
    pub policy_kind: &'static str,
    pub blocking_reasons: Vec<&'static str>,
    pub occasions: Vec<PolicyOccasion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paired_contrast: Option<PairedContrastLeverage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_cap: Option<PreviewCap>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub raw_exposure_ratios: BTreeMap<String, Vec<Option<RatioDiagnostic>>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PairedContrastLeverage {
    pub basis: &'static str,
    pub d2_sum: f64,
    pub sqrt_d2_sum: f64,
    pub top_1pct_d2_share: Option<f64>,
    pub max_unit_d2_share: Option<f64>,
    pub n_var: Option<f64>,
}

#[derive(Serialize)]
pub struct ContinuousShiftSummary {
    pub changed_count: usize,
    pub changed_fraction: f64,
    pub singular_shift_fraction: f64,
    pub shift_quantiles: Quantiles,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum AuditRatioState {
    Evaluated(PolicyRatioState),
    Unavailable(&'static str),
}

#[derive(Serialize)]
pub struct RatioDiagnostic {
    pub state: AuditRatioState,
    pub value: Option<f64>,
}

#[derive(Default, Serialize)]
pub struct PolicyOccasion {
    pub occasion: usize,
    pub reached: usize,
    pub policy_zero_count: usize,
    pub policy_zero_fraction: Option<f64>,
    pub mechanical_branch_count: usize,
    pub mechanical_branch_fraction: Option<f64>,
    pub mechanical_constants: Vec<f64>,
    pub estimated_positive_count: usize,
    pub estimated_zero_count: usize,
    pub invalid_ratio_count: usize,
    pub upper_tail_gt_10_fraction: Option<f64>,
    pub lower_tail_lt_0_1_fraction: Option<f64>,
    pub ratio_quantiles: Quantiles,
    pub weighted_mean_ratio: Option<f64>,
    pub zero_fitted_destination_mass_count: usize,
    pub weighted_unsupported_policy_mass: f64,
    pub unseen_demanded_level_in_training_fold_count: usize,
    pub prevalence: Vec<PolicyPrevalence>,
    pub exposure_only: Concentration,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_outcome_retention_adjusted: Option<Concentration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classifier_prob_quantiles: Option<Quantiles>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shift_summary: Option<ContinuousShiftSummary>,
}

#[derive(Default, Serialize)]
pub struct Concentration {
    pub ess: Option<f64>,
    pub cluster_ess: Option<f64>,
    pub ess_ratio: Option<f64>,
    pub cluster_ess_ratio: Option<f64>,
}

#[derive(Serialize)]
pub struct PreviewCap {
    pub preview_basis: &'static str,
    pub trim: f64,
    #[serde(default, skip_serializing_if = "TrimScope::is_pooled_all")]
    pub trim_scope: TrimScope,
    pub threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thresholds_by_occasion: Option<Vec<Option<f64>>>,
    pub fraction_positive_above_cap: Option<f64>,
    pub retained_factor_mass_fraction: Option<f64>,
    pub capped_ess: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capped_paired_contrast: Option<PairedContrastLeverage>,
}

pub type Quantiles = BTreeMap<&'static str, Option<f64>>;

fn positive_min(values: &[f64]) -> Option<f64> {
    values
        .iter()
        .copied()
        .filter(|v| *v > 0.0)
        .min_by(f64::total_cmp)
}
fn quantile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = (sorted.len() - 1) as f64 * p;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let h = rank.fract();
    Some(if sorted[hi] == sorted[lo] {
        sorted[lo]
    } else {
        (1.0 - h) * sorted[lo] + h * sorted[hi]
    })
}

fn quantiles<const N: usize>(mut values: Vec<f64>, points: [(&'static str, f64); N]) -> Quantiles {
    values.sort_unstable_by(f64::total_cmp);
    points
        .into_iter()
        .map(|(name, p)| (name, quantile(&values, p)))
        .collect()
}
fn ess(values: impl Iterator<Item = f64> + Clone) -> Option<f64> {
    let max = values.clone().fold(0.0, f64::max);
    let (sum, squares) = values.fold((0.0, 0.0), |(sum, squares), value| {
        let scaled = value / max;
        (sum + scaled, squares + scaled * scaled)
    });
    divide(sum * sum, squares)
}

fn fits_observation_at(t: usize, waves: usize, complete: bool, has_final_mask: bool) -> bool {
    (t + 1 < waves && !complete) || (t + 1 == waves && has_final_mask)
}

fn preview_basis_label(fit_q: bool, has_final_mask: bool) -> &'static str {
    if fit_q && has_final_mask {
        "joint_through_q_T"
    } else if fit_q {
        "pre_outcome_joint_through_q_T_minus_1"
    } else {
        "exposure_only"
    }
}

fn paired_contrast_basis_label(fit_q: bool, has_final_mask: bool) -> &'static str {
    if fit_q && has_final_mask {
        "joint_through_q_T"
    } else if fit_q {
        "pre_outcome_exposure_through_T_q_through_T_minus_1"
    } else {
        "exposure_only"
    }
}

fn paired_contrast_leverage(
    rows: &[ExposureRow<'_>],
    pol_logs: &[f64],
    nc_logs: &[f64],
    basis: &'static str,
) -> Option<PairedContrastLeverage> {
    if pol_logs.iter().any(|l| l.is_nan() || *l == f64::INFINITY)
        || nc_logs.iter().any(|l| l.is_nan() || *l == f64::INFINITY)
    {
        return None;
    }
    let pol_max = pol_logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let nc_max = nc_logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !pol_max.is_finite() || !nc_max.is_finite() {
        return None;
    }
    let mut max_arm_mass = 0.0_f64;
    let diffs: Vec<f64> = if rows.first().is_some_and(|r| r.cluster.is_some()) {
        // Sum unnormalised scaled weights per cluster before normalising so identical
        // cluster totals across arms cancel exactly regardless of cluster size.
        let mut totals = BTreeMap::<&str, (f64, f64)>::new();
        for (i, row) in rows.iter().enumerate() {
            let entry = totals
                .entry(row.cluster.expect("clustered cohort"))
                .or_default();
            entry.0 += (pol_logs[i] - pol_max).exp();
            entry.1 += (nc_logs[i] - nc_max).exp();
        }
        let pol_sum: f64 = totals.values().map(|&(p, _)| p).sum();
        let nc_sum: f64 = totals.values().map(|&(_, n)| n).sum();
        if !pol_sum.is_finite() || !nc_sum.is_finite() || pol_sum <= 0.0 || nc_sum <= 0.0 {
            return None;
        }
        totals
            .into_values()
            .map(|(p_raw, n_raw)| {
                let p = p_raw / pol_sum;
                let n = n_raw / nc_sum;
                max_arm_mass = max_arm_mass.max(p).max(n);
                p - n
            })
            .collect()
    } else {
        let pol_sum: f64 = pol_logs.iter().map(|&l| (l - pol_max).exp()).sum();
        let nc_sum: f64 = nc_logs.iter().map(|&l| (l - nc_max).exp()).sum();
        if !pol_sum.is_finite() || !nc_sum.is_finite() || pol_sum <= 0.0 || nc_sum <= 0.0 {
            return None;
        }
        (0..rows.len())
            .map(|i| {
                let p = (pol_logs[i] - pol_max).exp() / pol_sum;
                let n = (nc_logs[i] - nc_max).exp() / nc_sum;
                max_arm_mass = max_arm_mass.max(p).max(n);
                p - n
            })
            .collect()
    };
    let units = diffs.len();
    let scale = diffs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale <= 64.0 * f64::EPSILON * max_arm_mass {
        return Some(PairedContrastLeverage {
            basis,
            d2_sum: 0.0,
            sqrt_d2_sum: 0.0,
            top_1pct_d2_share: None,
            max_unit_d2_share: None,
            n_var: None,
        });
    }
    let mut mags: Vec<f64> = diffs.iter().map(|x| (x / scale).abs()).collect();
    mags.sort_unstable_by(|a, b| b.total_cmp(a));
    let top_k = units.div_ceil(100);
    let mut top = 0.0;
    let mut s2 = 0.0;
    let mut s4 = 0.0;
    for (idx, &m) in mags.iter().enumerate() {
        let q = m * m;
        if idx < top_k {
            top += q;
        }
        s2 += q;
        s4 += q * q;
    }
    let d2_sum = s2 * scale * scale;
    let sqrt_d2_sum = s2.sqrt() * scale;
    let top_1pct_d2_share = (units >= 2).then_some(top / s2);
    let max_unit_d2_share = (units >= 2).then_some(1.0 / s2);
    let n_var = (units >= 2 && s4 > 0.0).then_some((s2 * s2) / s4);
    Some(PairedContrastLeverage {
        basis,
        d2_sum,
        sqrt_d2_sum,
        top_1pct_d2_share,
        max_unit_d2_share,
        n_var,
    })
}

struct ResolvedCaps {
    threshold: Option<f64>,
    thresholds_by_occasion: Option<Vec<Option<f64>>>,
    per_wave: Vec<Option<f64>>,
}

fn resolve_cap_thresholds(rows_len: usize, steps: &[Vec<f64>], trim: Trim) -> ResolvedCaps {
    match trim.scope() {
        TrimScope::PooledAll => {
            let mut values: Vec<_> = steps.iter().flatten().copied().collect();
            values.sort_unstable_by(f64::total_cmp);
            let t = quantile(&values, trim.value())
                .filter(|v| v.is_finite())
                .or_else(|| values.is_empty().then_some(0.0));
            ResolvedCaps {
                threshold: t,
                thresholds_by_occasion: None,
                per_wave: vec![t; steps.len()],
            }
        }
        TrimScope::PooledPositive => {
            let mut values: Vec<_> = steps
                .iter()
                .flatten()
                .copied()
                .filter(|&v| v > 0.0)
                .collect();
            values.sort_unstable_by(f64::total_cmp);
            let t = quantile(&values, trim.value()).filter(|v| v.is_finite());
            ResolvedCaps {
                threshold: t,
                thresholds_by_occasion: None,
                per_wave: vec![t; steps.len()],
            }
        }
        TrimScope::PerOccasionPositive => {
            let mut buf = Vec::with_capacity(rows_len);
            let mut per_wave = Vec::with_capacity(steps.len());
            for wave in steps {
                buf.clear();
                buf.extend(wave.iter().copied().filter(|&v| v > 0.0));
                buf.sort_unstable_by(f64::total_cmp);
                per_wave.push(quantile(&buf, trim.value()).filter(|v| v.is_finite()));
            }
            ResolvedCaps {
                threshold: None,
                thresholds_by_occasion: Some(per_wave.clone()),
                per_wave,
            }
        }
    }
}

fn apply_per_wave_caps(
    rows: &[ExposureRow<'_>],
    steps: &[Vec<f64>],
    per_wave: &[Option<f64>],
) -> Vec<f64> {
    rows.iter()
        .enumerate()
        .map(|(i, row)| {
            row.weight.ln()
                + steps
                    .iter()
                    .zip(per_wave)
                    .map(|(v, &cap)| match cap {
                        Some(c) => v[i].min(c).ln(),
                        None => v[i].ln(),
                    })
                    .sum::<f64>()
        })
        .collect()
}

fn concentration(
    rows: &[ExposureRow<'_>],
    logs: &[f64],
    baseline: Option<&BaselineSummary>,
) -> Concentration {
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return Concentration::default();
    }
    let values = || logs.iter().map(|log| (log - max).exp());
    let participant = ess(values());
    let cluster = if rows[0].cluster.is_some() {
        let mut totals = BTreeMap::<&str, f64>::new();
        for (row, value) in rows.iter().zip(values()) {
            *totals
                .entry(row.cluster.expect("clustered cohort"))
                .or_default() += value;
        }
        ess(totals.values().copied())
    } else {
        None
    };
    Concentration {
        ess: participant,
        cluster_ess: cluster,
        ess_ratio: baseline.and_then(|b| divide(participant?, b.baseline_ess)),
        cluster_ess_ratio: baseline.and_then(|b| divide(cluster?, b.baseline_cluster_ess?)),
    }
}

#[derive(Clone, Default, Serialize)]
struct AuditLaw {
    g: Option<Vec<f64>>,
    q: Option<f64>,
}

type AuditLaws = BTreeMap<String, Vec<Option<AuditLaw>>>;

struct FoldFit {
    laws: AuditLaws,
    learning: Vec<LearningRecord>,
    recovered_shared_laws: usize,
}

enum PositivityTaskStatus {
    Skipped,
    Failed(LearningRecord),
    Fitted {
        record: LearningRecord,
        recovered: bool,
    },
}

enum PositivityViews<'b> {
    Ordinary,
    ContinuousShift(usize, &'b [Option<f64>]),
}

#[allow(clippy::too_many_arguments)]
fn fit_positivity_task(
    part: &ExposurePartition<'_>,
    config: &PositivityConfig,
    role: MultiWaveRole,
    task: &str,
    kind: &ResponseKind,
    library: &[Candidate],
    width: usize,
    partition_digest: &str,
    context_digest: Option<&str>,
    threads: usize,
    store: Option<(&LawStore, &LawCohort)>,
    allow_all_failed: bool,
    views_mode: PositivityViews<'_>,
    on_predictions: impl FnOnce(&PredictionView<'_>, &[f64]),
) -> Result<PositivityTaskStatus> {
    // Preserve the fold split when a risk set has no available training response.
    if part.predict_on(Side::Training, role)?.is_empty() {
        return Ok(PositivityTaskStatus::Skipped);
    }
    let inner = part.nested_folds(config.inner_folds, config.root_seed, task)?;
    let mut empty = false;
    for f in 0..config.inner_folds {
        empty |= inner
            .partition(f)?
            .predict_on(Side::Training, role)?
            .is_empty();
    }
    if empty {
        return Ok(PositivityTaskStatus::Skipped);
    }
    let spec = EnsembleSpec {
        kind,
        library,
        combiner: config.combiner,
        all_zero_policy: config.all_zero_policy,
        inner_folds: config.inner_folds,
        root_seed: config.root_seed,
    };
    let train_view = store
        .is_some()
        .then(|| part.predict_on(Side::Training, role))
        .transpose()?;
    let valid_view = part.predict_on(Side::Validation, role)?;
    let request = LawRequest {
        role,
        task,
        spec,
        partition_digest,
        context_digest,
        shift_digest: None,
        row_digests: [None, None],
        views: [train_view.as_ref(), Some(&valid_view)],
    };
    let fit = || {
        let (model, record) = fit_with(
            part,
            spec,
            task,
            task,
            FitOptions {
                detail: config.report_detail,
                threads,
                outer_workers: 1,
                budget: None,
                cancel: None,
                recursive_targets: false,
            },
            &mut |p, _, score| match views_mode {
                PositivityViews::Ordinary => Ok(Views {
                    train: p.training(role)?,
                    score: score.then(|| p.score_rows(role)).transpose()?,
                }),
                PositivityViews::ContinuousShift(t, shifted) => Ok(Views {
                    train: p.paired_exposure_training(t, shifted)?,
                    score: score
                        .then(|| p.paired_exposure_scoring(t, shifted))
                        .transpose()?,
                }),
            },
        )?;
        if model.prediction_width() != width {
            return Err(DataError("positivity prediction width differs from the law role").into());
        }
        request.predict(record, |view| predict(&model, view, None))
    };
    let result = if let Some((store, cohort)) = store {
        store.get_or_fit(cohort, &request, config.report_detail, true, None, fit)
    } else {
        fit().map(|fit| (fit, false))
    };
    match result {
        Err(EngineError::AllCandidatesFailed { task, candidates }) if allow_all_failed => {
            Ok(PositivityTaskStatus::Failed(LearningRecord {
                task,
                skipped_identity_exposure_law: None,
                response_kind: kind.clone(),
                library: library.to_vec(),
                combiner: config.combiner,
                inner_membership: if config.report_detail.is_full() {
                    inner.membership().map(|(id, f)| (id.into(), f)).collect()
                } else {
                    crate::ensemble::CompactFoldMap::new()
                },
                candidates,
                combination: EnsembleCombination::AllCandidatesFailed,
                all_zero_fallback_reason: None,
                validation_metric: "weighted_brier_score",
            }))
        }
        Ok((fit, recovered)) => {
            let view = request.views[1].as_ref().expect("validation view");
            on_predictions(view, &fit.predictions[1].values);
            Ok(PositivityTaskStatus::Fitted {
                record: (*fit.record).clone(),
                recovered,
            })
        }
        Err(err) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_fold(
    part: &ExposurePartition<'_>,
    config: &PositivityConfig,
    waves: usize,
    complete: bool,
    has_final_mask: bool,
    domain: &[i32],
    fold: u16,
    threads: usize,
    store: Option<(&LawStore, &LawCohort)>,
) -> Result<FoldFit> {
    let mut laws: AuditLaws = part
        .row_ids(Side::Validation)
        .map(|id| (id.into(), vec![None; waves]))
        .collect();
    let mut learning = Vec::new();
    let mut recovered_shared_laws = 0;
    let partition_digest = ordered_digest(
        &[Side::Training, Side::Validation].map(|side| ordered_sequence(part.row_ids(side))),
    );
    let path = outer_path(waves, fold);
    let exposure_kind = ResponseKind::Categorical(domain.to_vec());
    for t in 0..waves {
        let tasks = [
            Some((
                Role::Exposure(t),
                "g",
                &exposure_kind,
                config.exposure.as_slice(),
            )),
            fits_observation_at(t, waves, complete, has_final_mask)
                .then(|| config.observation_library_for(t, waves))
                .flatten()
                .map(|library| (Role::Observation(t), "q", &ResponseKind::Binary, library)),
        ];
        for (role, code, kind, library) in tasks.into_iter().flatten() {
            let task = indexed_task(waves, &path, code, t);
            let width = if code == "g" { domain.len() } else { 1 };
            match fit_positivity_task(
                part,
                config,
                role,
                &task,
                kind,
                library,
                width,
                &partition_digest,
                None,
                threads,
                store,
                code == "g",
                PositivityViews::Ordinary,
                |view, values| {
                    for (id, prediction) in view.row_ids().zip(values.chunks_exact(width)) {
                        let entry = laws.get_mut(id).expect("held-out participant");
                        let law = entry[t].get_or_insert_with(AuditLaw::default);
                        if code == "g" {
                            law.g = Some(prediction.to_vec());
                        } else {
                            law.q = Some(prediction[0]);
                        }
                    }
                },
            )? {
                PositivityTaskStatus::Skipped => continue,
                PositivityTaskStatus::Failed(record) => learning.push(record),
                PositivityTaskStatus::Fitted { record, recovered } => {
                    recovered_shared_laws += usize::from(recovered);
                    learning.push(record);
                }
            }
        }
    }
    Ok(FoldFit {
        laws,
        learning,
        recovered_shared_laws,
    })
}

struct OccasionData<'a> {
    rows: &'a [ExposureRow<'a>],
    laws: &'a AuditLaws,
    exposure_fit_failed: bool,
    membership: &'a BTreeMap<String, u16>,
    domain: &'a [i32],
    /// Occasion, outer fold, then exposure level.
    training_counts: Vec<Vec<Vec<usize>>>,
}

impl OccasionData<'_> {
    fn g(&self, id: &str, t: usize) -> Option<&[f64]> {
        self.laws[id][t].as_ref()?.g.as_deref()
    }
    fn q(&self, id: &str, t: usize) -> Option<f64> {
        self.laws[id][t].as_ref()?.q
    }
    fn index(&self, level: i32) -> usize {
        self.domain
            .iter()
            .position(|&v| v == level)
            .expect("validated exposure")
    }
    fn reached(&self, t: usize) -> impl Iterator<Item = (usize, &ExposureRow<'_>, usize)> {
        self.rows
            .iter()
            .enumerate()
            .filter_map(move |(i, row)| row.exposure[t].map(|a| (i, row, self.index(a))))
    }
}

fn training_counts(
    rows: &[ExposureRow<'_>],
    domain: &[i32],
    waves: usize,
    folds: u16,
    membership: &BTreeMap<String, u16>,
) -> Vec<Vec<Vec<usize>>> {
    (0..waves)
        .map(|t| {
            let mut totals = vec![0; domain.len()];
            let mut held_out = vec![totals.clone(); usize::from(folds)];
            for row in rows {
                if let Some(a) = row.exposure[t] {
                    let j = domain
                        .iter()
                        .position(|&d| d == a)
                        .expect("validated exposure");
                    totals[j] += 1;
                    held_out[usize::from(membership[row.id])][j] += 1;
                }
            }
            held_out.iter_mut().for_each(|fold| {
                fold.iter_mut()
                    .zip(&totals)
                    .for_each(|(held, total)| *held = total - *held)
            });
            held_out
        })
        .collect()
}

fn exposure_summary(data: &OccasionData<'_>, t: usize, digest: &str) -> ExposureLawSummary {
    let reached = data.reached(t).count();
    let weight_sum = data.reached(t).map(|(_, row, _)| row.weight).sum();
    let mut brier = 0.0;
    let mut log_loss = 0.0;
    let mut masses = Vec::new();
    for (_, row, observed) in data.reached(t) {
        if let Some(g) = data.g(row.id, t) {
            masses.push(g[observed]);
            brier += row.weight
                * g.iter()
                    .enumerate()
                    .map(|(i, p)| (p - f64::from(u8::from(i == observed))).powi(2))
                    .sum::<f64>();
            log_loss -= row.weight * g[observed].ln();
        }
    }
    let complete = masses.len() == reached;
    ExposureLawSummary {
        occasion: t + 1,
        reached,
        unreached: data.rows.len() - reached,
        reached_weight_sum: weight_sum,
        exposure_law_digest: digest.into(),
        zero_observed_mass: masses.iter().filter(|&&p| p == 0.0).count(),
        missing_predictions: reached - masses.len(),
        min_positive_observed_mass: positive_min(&masses),
        observed_mass_quantiles: quantiles(
            masses,
            [
                ("p01", 0.01),
                ("p05", 0.05),
                ("p10", 0.10),
                ("p50", 0.50),
                ("p90", 0.90),
            ],
        ),
        weighted_brier_score: complete.then(|| divide(brier, weight_sum)).flatten(),
        weighted_log_loss: complete.then(|| divide(log_loss, weight_sum)).flatten(),
        levels: data
            .domain
            .iter()
            .enumerate()
            .map(|(level, &value)| {
                let mut observed_count = 0;
                let mut observed_weight = 0.0;
                let mut predictions = Vec::new();
                let mut predicted_sum = 0.0;
                let mut predicted_weight = 0.0;
                let mut calibration = [(0, 0.0, 0.0, 0.0); 10];
                for (_, row, observed) in data.reached(t) {
                    let actual = f64::from(u8::from(observed == level));
                    observed_count += usize::from(observed == level);
                    observed_weight += row.weight * actual;
                    if let Some(g) = data.g(row.id, t) {
                        let p = g[level];
                        predictions.push(p);
                        predicted_sum += row.weight * p;
                        predicted_weight += row.weight;
                        let bin = ((10.0 * p) as usize).min(9);
                        let (count, weight, fitted, seen) = &mut calibration[bin];
                        *count += 1;
                        *weight += row.weight;
                        *fitted += row.weight * p;
                        *seen += row.weight * actual;
                    }
                }
                let training = || data.training_counts[t].iter().map(|fold| fold[level]);
                ExposureLevelSummary {
                    level: value,
                    observed_count,
                    min_outer_train_count: training().min().unwrap_or(0),
                    zero_count_train_folds: training().filter(|&n| n == 0).count(),
                    observed_weighted_prevalence: divide(observed_weight, weight_sum),
                    mean_predicted_prob: divide(predicted_sum, predicted_weight),
                    zero_predicted_mass_count: predictions.iter().filter(|&&p| p == 0.0).count(),
                    predicted_prob_quantiles: quantiles(
                        predictions,
                        [
                            ("min", 0.0),
                            ("p01", 0.01),
                            ("p05", 0.05),
                            ("p50", 0.50),
                            ("p95", 0.95),
                            ("max", 1.0),
                        ],
                    ),
                    calibration: calibration
                        .into_iter()
                        .enumerate()
                        .map(|(i, (count, weight, fitted, observed))| CalibrationBin {
                            lower: i as f64 / 10.0,
                            upper: (i + 1) as f64 / 10.0,
                            count,
                            weight_sum: weight,
                            mean_predicted_prob: divide(fitted, weight),
                            observed_weighted_prevalence: divide(observed, weight),
                        })
                        .collect(),
                }
            })
            .collect(),
    }
}

fn observation_summary(data: &OccasionData<'_>, t: usize) -> ObservationLawSummary {
    let mut values = Vec::new();
    let mut reached = 0;
    let mut observed_next = 0;
    let mut missing_predictions = 0;
    let mut total = 0.0;
    let mut retained = 0.0;
    let mut brier = 0.0;
    let mut log_loss = 0.0;
    for row in data.rows.iter().filter(|row| row.observed[t]) {
        reached += 1;
        total += row.weight;
        let observed = row.observed[t + 1];
        if observed {
            observed_next += 1;
            retained += row.weight;
        }
        if let Some(q) = data.q(row.id, t) {
            if observed {
                values.push(q);
            }
            brier += row.weight * (q - f64::from(u8::from(observed))).powi(2);
            log_loss -= row.weight * if observed { q.ln() } else { (-q).ln_1p() };
        } else {
            missing_predictions += 1;
        }
    }
    ObservationLawSummary {
        occasion: t + 1,
        reached,
        observed_next,
        censored_next: reached - observed_next,
        missing_predictions,
        weighted_retention_rate: divide(retained, total),
        zero_q_on_observed: values.iter().filter(|&&q| q == 0.0).count(),
        min_positive_q_on_observed: positive_min(&values),
        observed_q_quantiles: quantiles(
            values,
            [("p01", 0.01), ("p05", 0.05), ("p50", 0.50), ("p95", 0.95)],
        ),
        weighted_brier_score: if missing_predictions == 0 {
            divide(brier, total)
        } else {
            None
        },
        weighted_log_loss: if missing_predictions == 0 {
            divide(log_loss, total)
        } else {
            None
        },
    }
}

struct PolicyScore<'a> {
    data: &'a OccasionData<'a>,
    baseline: &'a BaselineSummary,
    fit_q: bool,
    complete: bool,
    has_final_mask: bool,
    full: bool,
    any_invalid_ratio: bool,
    blocking: BTreeSet<&'static str>,
    exposure_logs: Vec<f64>,
    nc_exposure_logs: Vec<f64>,
    joint_logs: Vec<f64>,
    nc_joint_logs: Vec<f64>,
    last_adjusted: Vec<f64>,
    last_nc_adjusted: Vec<f64>,
    last_ratio_logs: Vec<f64>,
    ratios: BTreeMap<String, Vec<Option<RatioDiagnostic>>>,
    preview_steps: Option<Vec<Vec<f64>>>,
    nc_preview_steps: Option<Vec<Vec<f64>>>,
}

impl PolicyScore<'_> {
    fn occasion(&mut self, kernel: &TransitionKernel, t: usize) -> PolicyOccasion {
        let mut report = PolicyOccasion {
            occasion: t + 1,
            ..PolicyOccasion::default()
        };
        let waves = self.data.training_counts.len();
        let mut levels = vec![(0.0, 0.0, 0, 0.0, 0); self.data.domain.len()];
        let mut estimated = Vec::new();
        let mut weight_sum = 0.0;
        let mut weighted_ratio = 0.0;
        let fit_q_t =
            self.fit_q && fits_observation_at(t, waves, self.complete, self.has_final_mask);
        let transition = self.fit_q && (t + 1 < waves || self.has_final_mask);
        let mut adjusted = vec![f64::NEG_INFINITY; self.data.rows.len()];
        let mut nc_adjusted = vec![f64::NEG_INFINITY; self.data.rows.len()];
        let mut ratio_logs = vec![f64::NEG_INFINITY; self.data.rows.len()];
        let mut step = self
            .preview_steps
            .as_ref()
            .filter(|_| transition || !self.fit_q)
            .map(|_| vec![0.0; self.data.rows.len()]);
        let mut nc_step = self
            .nc_preview_steps
            .as_ref()
            .filter(|_| transition || !self.fit_q)
            .map(|_| vec![0.0; self.data.rows.len()]);

        for (i, row) in self.data.rows.iter().enumerate() {
            let Some(level) = row.exposure[t] else {
                self.exposure_logs[i] = f64::NEG_INFINITY;
                self.nc_exposure_logs[i] = f64::NEG_INFINITY;
                self.joint_logs[i] = f64::NEG_INFINITY;
                self.nc_joint_logs[i] = f64::NEG_INFINITY;
                continue;
            };
            let observed = self.data.index(level);
            report.reached += 1;
            weight_sum += row.weight;
            levels[observed].0 += row.weight;
            for (d, totals) in levels.iter_mut().enumerate() {
                totals.1 += row.weight * kernel.probability(observed, d);
            }
            let mut ratio = 0.0;
            if kernel.is_identity() {
                ratio = 1.0;
                report.mechanical_branch_count += 1;
                if !report.mechanical_constants.contains(&1.0) {
                    report.mechanical_constants.push(1.0);
                }
                if self.full {
                    self.ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Evaluated(PolicyRatioState::Identity),
                        value: Some(1.0),
                    });
                }
            } else if let Some(g) = self.data.g(row.id, t) {
                let diagnostic = kernel.diagnostic_ratio(observed, g);
                let state = diagnostic.state();
                ratio = diagnostic.value();
                let value = match state {
                    PolicyRatioState::PolicyZero => {
                        report.policy_zero_count += 1;
                        Some(ratio)
                    }
                    PolicyRatioState::Identity | PolicyRatioState::Mechanical => {
                        report.mechanical_branch_count += 1;
                        if !report.mechanical_constants.contains(&ratio) {
                            report.mechanical_constants.push(ratio);
                        }
                        Some(ratio)
                    }
                    PolicyRatioState::Positive => {
                        estimated.push(ratio);
                        Some(ratio)
                    }
                    PolicyRatioState::EstimatedZero => {
                        report.estimated_zero_count += 1;
                        Some(ratio)
                    }
                    PolicyRatioState::ZeroDenominator | PolicyRatioState::NonFinite => {
                        report.invalid_ratio_count += 1;
                        if state == PolicyRatioState::NonFinite {
                            self.blocking.insert("non_finite_ratio");
                        } else if kernel.shifted_mass(observed, g) == 0.0 {
                            self.blocking.insert("undefined_observed_ratio");
                        }
                        None
                    }
                };
                if self.full {
                    self.ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Evaluated(state),
                        value,
                    });
                }
                let mut unsupported = false;
                let mut unseen = false;
                for (d, totals) in levels.iter_mut().enumerate() {
                    if let Some(mass) = kernel.unsupported_mass(d, g).filter(|&mass| mass > 0.0) {
                        unsupported = true;
                        totals.2 += 1;
                        totals.3 += row.weight * mass;
                        report.weighted_unsupported_policy_mass += row.weight * mass;
                    }
                    let train =
                        &self.data.training_counts[t][usize::from(self.data.membership[row.id])];
                    if train[d] == 0
                        && g.iter().enumerate().any(|(source, &mass)| {
                            source != d && mass > 0.0 && kernel.probability(source, d) > 0.0
                        })
                    {
                        unseen = true;
                        totals.4 += 1;
                    }
                }
                report.zero_fitted_destination_mass_count += usize::from(unsupported);
                report.unseen_demanded_level_in_training_fold_count += usize::from(unseen);
            } else {
                report.invalid_ratio_count += 1;
                self.blocking.insert("empty_positive_support");
                if self.full {
                    self.ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Unavailable("unavailable"),
                        value: None,
                    });
                }
            }
            weighted_ratio += row.weight * ratio;
            ratio_logs[i] = ratio.ln();
            self.exposure_logs[i] += ratio_logs[i];
            adjusted[i] = self.joint_logs[i] + ratio_logs[i];
            nc_adjusted[i] = self.nc_joint_logs[i];
            if fit_q_t {
                if row.observed[t + 1] {
                    let q = self.data.q(row.id, t);
                    if let Some(q) = q.filter(|q| *q > 0.0) {
                        let joint = ratio / q;
                        let nc_joint = 1.0 / q;
                        if !joint.is_finite() {
                            self.blocking.insert("non_finite_ratio");
                        }
                        self.joint_logs[i] = adjusted[i] - q.ln();
                        if let Some(step) = &mut step {
                            step[i] = joint;
                        }
                        self.nc_joint_logs[i] = nc_adjusted[i] - q.ln();
                        if let Some(nc_step) = &mut nc_step {
                            nc_step[i] = nc_joint;
                        }
                    } else {
                        self.blocking.insert(if q.is_some() {
                            "zero_observation_denominator"
                        } else {
                            "empty_positive_support"
                        });
                        self.joint_logs[i] = f64::NEG_INFINITY;
                        self.nc_joint_logs[i] = f64::NEG_INFINITY;
                    }
                } else {
                    self.joint_logs[i] = f64::NEG_INFINITY;
                    self.nc_joint_logs[i] = f64::NEG_INFINITY;
                }
            } else if transition {
                self.joint_logs[i] = adjusted[i];
                self.nc_joint_logs[i] = nc_adjusted[i];
                if let Some(step) = &mut step {
                    step[i] = ratio;
                }
                if let Some(nc_step) = &mut nc_step {
                    nc_step[i] = 1.0;
                }
            } else if !self.fit_q {
                if let Some(step) = &mut step {
                    step[i] = ratio;
                }
                if let Some(nc_step) = &mut nc_step {
                    nc_step[i] = 1.0;
                }
            }
        }
        if let Some(step) = step {
            self.preview_steps
                .as_mut()
                .expect("requested preview")
                .push(step);
        }
        if let Some(nc_step) = nc_step {
            self.nc_preview_steps
                .as_mut()
                .expect("requested preview")
                .push(nc_step);
        }
        report.policy_zero_fraction = fraction(report.policy_zero_count, report.reached);
        report.mechanical_branch_fraction =
            fraction(report.mechanical_branch_count, report.reached);
        report.mechanical_constants.sort_unstable_by(f64::total_cmp);
        report.estimated_positive_count = estimated.len();
        report.upper_tail_gt_10_fraction = fraction(
            estimated.iter().filter(|&&r| r > 10.0).count(),
            estimated.len(),
        );
        report.lower_tail_lt_0_1_fraction = fraction(
            estimated.iter().filter(|&&r| r < 0.1).count(),
            estimated.len(),
        );
        report.ratio_quantiles = quantiles(
            estimated,
            [
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
                ("p99", 0.99),
                ("max", 1.0),
            ],
        );
        report.weighted_mean_ratio = (report.invalid_ratio_count == 0)
            .then(|| divide(weighted_ratio, weight_sum))
            .flatten();
        report.prevalence = self
            .data
            .domain
            .iter()
            .zip(levels)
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
        report.exposure_only =
            concentration(self.data.rows, &self.exposure_logs, Some(self.baseline));
        if self.fit_q {
            let ret_logs = if t + 1 == waves && self.has_final_mask {
                &self.joint_logs
            } else {
                &adjusted
            };
            report.pre_outcome_retention_adjusted =
                Some(concentration(self.data.rows, ret_logs, Some(self.baseline)));
        }
        self.last_adjusted = adjusted;
        self.last_nc_adjusted = nc_adjusted;
        self.last_ratio_logs = ratio_logs;
        if report.zero_fitted_destination_mass_count > 0 {
            self.blocking.insert("zero_fitted_destination_mass");
        }
        if report.unseen_demanded_level_in_training_fold_count > 0 {
            self.blocking
                .insert("unseen_demanded_level_in_training_fold");
        }
        if report.exposure_only.ess.is_none()
            || report
                .pre_outcome_retention_adjusted
                .as_ref()
                .is_some_and(|c| c.ess.is_none())
        {
            self.blocking.insert("empty_positive_support");
        }
        if report.invalid_ratio_count > 0 {
            self.any_invalid_ratio = true;
        }
        report
    }

    fn preview_cap(&mut self, trim: Trim) -> PreviewCap {
        let steps = self.preview_steps.as_ref().expect("requested preview");
        let nc_steps = self.nc_preview_steps.as_ref().expect("requested preview");
        let final_exposure_logs =
            (self.fit_q && !self.has_final_mask).then_some(self.last_ratio_logs.as_slice());
        compute_preview_cap(
            self.data.rows,
            self.baseline,
            self.fit_q,
            self.has_final_mask,
            !self.any_invalid_ratio,
            steps,
            nc_steps,
            final_exposure_logs,
            trim,
            &mut self.blocking,
        )
    }

    fn paired_contrast(&self) -> Option<PairedContrastLeverage> {
        if self.any_invalid_ratio {
            return None;
        }
        let basis = paired_contrast_basis_label(self.fit_q, self.has_final_mask);
        let (pol_logs, nc_logs) = if self.fit_q && self.has_final_mask {
            (&self.joint_logs, &self.nc_joint_logs)
        } else if self.fit_q {
            (&self.last_adjusted, &self.last_nc_adjusted)
        } else {
            (&self.exposure_logs, &self.nc_exposure_logs)
        };
        paired_contrast_leverage(self.data.rows, pol_logs, nc_logs, basis)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_preview_cap(
    rows: &[ExposureRow<'_>],
    baseline: &BaselineSummary,
    fit_q: bool,
    has_final_mask: bool,
    valid_ratios: bool,
    steps: &[Vec<f64>],
    nc_steps: &[Vec<f64>],
    final_exposure_logs: Option<&[f64]>,
    trim: Trim,
    blocking: &mut BTreeSet<&'static str>,
) -> PreviewCap {
    let preview_basis = preview_basis_label(fit_q, has_final_mask);
    let contrast_basis = paired_contrast_basis_label(fit_q, has_final_mask);
    let nc_caps = resolve_cap_thresholds(rows.len(), nc_steps, trim);
    let nc_capped_logs = apply_per_wave_caps(rows, nc_steps, &nc_caps.per_wave);
    // When fit_q && !has_final_mask, preview_steps covers 0..T-1 so capped_ess matches v0.5.0;
    // append the uncapped final-occasion exposure log-ratio to capped_paired_contrast so wave-T
    // shifts are never dropped from paired leverage.
    let with_final_exposure = |pol_logs: &[f64]| -> Vec<f64> {
        match final_exposure_logs {
            Some(extra) => pol_logs.iter().zip(extra).map(|(&l, &e)| l + e).collect(),
            None => pol_logs.to_vec(),
        }
    };
    if trim.scope().is_pooled_all() {
        // Preserve the exact v0.5.0 sorted summation order for default pooled_all previews.
        let mut values: Vec<_> = steps.iter().flatten().copied().collect();
        values.sort_unstable_by(f64::total_cmp);
        let threshold = quantile(&values, trim.value()).unwrap_or(0.0);
        if threshold == 0.0 {
            blocking.insert("empty_positive_support");
        }
        let positive = values.iter().filter(|&&v| v > 0.0).count();
        let above = values.iter().filter(|&&v| v > threshold).count();
        let max = values.last().copied().unwrap_or(0.0);
        let retained_mass = values.iter().map(|v| v.min(threshold) / max).sum();
        let total_mass = values.iter().map(|v| v / max).sum();
        let logs = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.weight.ln() + steps.iter().map(|v| v[i].min(threshold).ln()).sum::<f64>()
            })
            .collect::<Vec<_>>();
        let pol_contrast_logs = with_final_exposure(&logs);
        let capped_paired_contrast = valid_ratios
            .then(|| {
                paired_contrast_leverage(rows, &pol_contrast_logs, &nc_capped_logs, contrast_basis)
            })
            .flatten();
        return PreviewCap {
            preview_basis,
            trim: trim.value(),
            trim_scope: TrimScope::PooledAll,
            threshold: threshold.is_finite().then_some(threshold),
            thresholds_by_occasion: None,
            fraction_positive_above_cap: fraction(above, positive),
            retained_factor_mass_fraction: divide(retained_mass, total_mass),
            capped_ess: concentration(rows, &logs, Some(baseline)).ess,
            capped_paired_contrast,
        };
    }
    let ResolvedCaps {
        threshold,
        thresholds_by_occasion,
        per_wave,
    } = resolve_cap_thresholds(rows.len(), steps, trim);
    if per_wave.iter().all(Option::is_none) {
        blocking.insert("empty_positive_support");
    }
    let mut positive = 0usize;
    let mut above = 0usize;
    let max = steps.iter().flatten().copied().fold(0.0_f64, f64::max);
    let mut retained_mass = 0.0;
    let mut total_mass = 0.0;
    for (wave, &cap) in steps.iter().zip(&per_wave) {
        for &v in wave {
            if v > 0.0 {
                positive += 1;
            }
            if cap.is_some_and(|c| v > c) {
                above += 1;
            }
            if max > 0.0 {
                total_mass += v / max;
                retained_mass += match cap {
                    Some(c) => v.min(c) / max,
                    None => v / max,
                };
            }
        }
    }
    let logs = apply_per_wave_caps(rows, steps, &per_wave);
    let pol_contrast_logs = with_final_exposure(&logs);
    let capped_paired_contrast = valid_ratios
        .then(|| {
            paired_contrast_leverage(rows, &pol_contrast_logs, &nc_capped_logs, contrast_basis)
        })
        .flatten();
    PreviewCap {
        preview_basis,
        trim: trim.value(),
        trim_scope: trim.scope(),
        threshold,
        thresholds_by_occasion,
        fraction_positive_above_cap: fraction(above, positive),
        retained_factor_mass_fraction: divide(retained_mass, total_mass),
        capped_ess: concentration(rows, &logs, Some(baseline)).ess,
        capped_paired_contrast,
    }
}

fn score_policy(
    data: &OccasionData<'_>,
    baseline: &BaselineSummary,
    kernels: &[TransitionKernel],
    config: &PositivityConfig,
    complete: bool,
    has_final_mask: bool,
) -> PositivityPolicyReport {
    let full = config.report_detail.is_full();
    let trim = config.trim.filter(|trim| trim.is_trimmed());
    let logs: Vec<_> = data.rows.iter().map(|row| row.weight.ln()).collect();
    let mut score = PolicyScore {
        data,
        baseline,
        full,
        any_invalid_ratio: false,
        fit_q: config.has_observation(),
        complete,
        has_final_mask,
        blocking: data
            .exposure_fit_failed
            .then_some("exposure_law_fit_failed")
            .into_iter()
            .collect(),
        exposure_logs: logs.clone(),
        nc_exposure_logs: logs.clone(),
        joint_logs: logs.clone(),
        nc_joint_logs: logs,
        last_adjusted: vec![f64::NEG_INFINITY; data.rows.len()],
        last_nc_adjusted: vec![f64::NEG_INFINITY; data.rows.len()],
        last_ratio_logs: vec![f64::NEG_INFINITY; data.rows.len()],
        ratios: if full {
            data.rows
                .iter()
                .map(|row| (row.id.into(), (0..kernels.len()).map(|_| None).collect()))
                .collect()
        } else {
            BTreeMap::new()
        },
        preview_steps: trim.map(|_| Vec::new()),
        nc_preview_steps: trim.map(|_| Vec::new()),
    };
    let occasions = kernels
        .iter()
        .enumerate()
        .map(|(t, k)| score.occasion(k, t))
        .collect();
    let paired_contrast = score.paired_contrast();
    let preview_cap = trim.map(|trim| score.preview_cap(trim));
    let policy = PolicyInput::resolved(kernels);
    PositivityPolicyReport {
        policy_kind: policy.kind(),
        policy: policy.into(),
        occasions,
        paired_contrast,
        preview_cap,
        blocking_reasons: score.blocking.into_iter().collect(),
        raw_exposure_ratios: score.ratios,
    }
}

type FoldShiftProbs = BTreeMap<(usize, String), Vec<(usize, f64)>>;
type ContinuousShiftLaws = BTreeMap<(usize, String), Vec<Option<f64>>>;

struct ContinuousFoldFit {
    q_laws: AuditLaws,
    shift_probs: FoldShiftProbs,
    failed_shifts: BTreeSet<(usize, String)>,
    learning: Vec<LearningRecord>,
    recovered_shared_laws: usize,
}

#[allow(clippy::too_many_arguments)]
fn fit_fold_continuous(
    part: &ExposurePartition<'_>,
    config: &PositivityConfig,
    waves: usize,
    complete: bool,
    has_final_mask: bool,
    unique_shifts: &BTreeMap<(usize, String), &ShiftedWave>,
    fold: u16,
    threads: usize,
    store: Option<(&LawStore, &LawCohort)>,
) -> Result<ContinuousFoldFit> {
    let mut q_laws: AuditLaws = part
        .row_ids(Side::Validation)
        .map(|id| (id.into(), vec![None; waves]))
        .collect();
    let mut shift_probs: FoldShiftProbs = BTreeMap::new();
    let mut failed_shifts: BTreeSet<(usize, String)> = BTreeSet::new();
    let mut learning = Vec::new();
    let mut recovered_shared_laws = 0;
    let partition_digest = ordered_digest(
        &[Side::Training, Side::Validation].map(|side| ordered_sequence(part.row_ids(side))),
    );
    let path = outer_path(waves, fold);

    for t in (0..waves).filter(|&t| fits_observation_at(t, waves, complete, has_final_mask)) {
        let Some(obs_lib) = config.observation_library_for(t, waves) else {
            continue;
        };
        let role = Role::Observation(t);
        let task = indexed_task(waves, &path, "q", t);
        if let PositivityTaskStatus::Fitted { record, recovered } = fit_positivity_task(
            part,
            config,
            role,
            &task,
            &ResponseKind::Binary,
            obs_lib,
            1,
            &partition_digest,
            None,
            threads,
            store,
            false,
            PositivityViews::Ordinary,
            |view, values| {
                for (id, &prob) in view.row_ids().zip(values) {
                    let entry = q_laws.get_mut(id).expect("held-out participant");
                    let law = entry[t].get_or_insert_with(AuditLaw::default);
                    law.q = Some(prob);
                }
            },
        )? {
            recovered_shared_laws += usize::from(recovered);
            learning.push(record);
        }
    }

    for ((t, wave_digest), wave) in unique_shifts {
        let t = *t;
        let shifted = wave.values().expect("non-identity continuous wave");
        let role = Role::Exposure(t);
        let task = indexed_task(waves, &path, "g", t);
        match fit_positivity_task(
            part,
            config,
            role,
            &task,
            &ResponseKind::Binary,
            &config.exposure,
            1,
            &partition_digest,
            Some(wave_digest.as_str()),
            threads,
            store,
            true,
            PositivityViews::ContinuousShift(t, shifted),
            |view, values| {
                let entries = shift_probs.entry((t, wave_digest.clone())).or_default();
                let indices = view.row_indices();
                entries.reserve(indices.len());
                for (&row_idx, &prob) in indices.iter().zip(values) {
                    entries.push((row_idx, prob));
                }
            },
        )? {
            PositivityTaskStatus::Skipped => continue,
            PositivityTaskStatus::Failed(record) => {
                failed_shifts.insert((t, wave_digest.clone()));
                learning.push(record);
            }
            PositivityTaskStatus::Fitted { record, recovered } => {
                recovered_shared_laws += usize::from(recovered);
                learning.push(record);
            }
        }
    }

    Ok(ContinuousFoldFit {
        q_laws,
        shift_probs,
        failed_shifts,
        learning,
        recovered_shared_laws,
    })
}

#[allow(clippy::too_many_arguments)]
fn score_continuous_policy(
    rows: &[ExposureRow<'_>],
    q_laws: &AuditLaws,
    shift_probs: &ContinuousShiftLaws,
    failed_shifts: &BTreeSet<(usize, String)>,
    baseline: &BaselineSummary,
    policy: &ContinuousPolicy,
    config: &PositivityConfig,
    complete: bool,
    has_final_mask: bool,
) -> PositivityPolicyReport {
    let full = config.report_detail.is_full();
    let fit_q = config.has_observation();
    let trim = config.trim.filter(|trim| trim.is_trimmed());
    let waves = policy.waves().len();
    let mut exposure_logs: Vec<f64> = rows.iter().map(|r| r.weight.ln()).collect();
    let mut nc_exposure_logs = exposure_logs.clone();
    let mut joint_logs = exposure_logs.clone();
    let mut nc_joint_logs = exposure_logs.clone();
    let mut last_adjusted = vec![f64::NEG_INFINITY; rows.len()];
    let mut last_nc_adjusted = vec![f64::NEG_INFINITY; rows.len()];
    let mut last_ratio_logs = vec![f64::NEG_INFINITY; rows.len()];
    let mut blocking = BTreeSet::<&'static str>::new();
    let mut any_invalid_ratio = false;
    let mut ratios: BTreeMap<String, Vec<Option<RatioDiagnostic>>> = if full {
        rows.iter()
            .map(|r| (r.id.into(), (0..waves).map(|_| None).collect()))
            .collect()
    } else {
        BTreeMap::new()
    };
    let mut preview_steps: Option<Vec<Vec<f64>>> = trim.map(|_| Vec::new());
    let mut nc_preview_steps: Option<Vec<Vec<f64>>> = trim.map(|_| Vec::new());
    let mut occasions = Vec::with_capacity(waves);

    for (t, wave) in policy.waves().iter().enumerate() {
        let mut report = PolicyOccasion {
            occasion: t + 1,
            ..Default::default()
        };
        let audit = wave.audit();
        if audit.is_singular {
            blocking.insert("singular_shift_mass");
        }
        if let Some(digest) = wave.digest() {
            if failed_shifts.contains(&(t, digest.to_owned())) {
                blocking.insert("exposure_law_fit_failed");
            }
        }
        let prob_map = wave
            .digest()
            .and_then(|d| shift_probs.get(&(t, d.to_owned())));
        let mut estimated = Vec::new();
        let mut probs = Vec::new();
        let mut weight_sum = 0.0;
        let mut weighted_ratio = 0.0;
        let mut adjusted = vec![f64::NEG_INFINITY; rows.len()];
        let mut nc_adjusted = vec![f64::NEG_INFINITY; rows.len()];
        let mut ratio_logs = vec![f64::NEG_INFINITY; rows.len()];
        let fit_q_t = fit_q && fits_observation_at(t, waves, complete, has_final_mask);
        let transition = fit_q && (t + 1 < waves || has_final_mask);
        let mut step = preview_steps
            .is_some()
            .then(|| vec![0.0; rows.len()])
            .filter(|_| !fit_q || transition);
        let mut nc_step = nc_preview_steps
            .is_some()
            .then(|| vec![0.0; rows.len()])
            .filter(|_| !fit_q || transition);

        for (i, row) in rows.iter().enumerate() {
            if !row.observed[t] {
                exposure_logs[i] = f64::NEG_INFINITY;
                nc_exposure_logs[i] = f64::NEG_INFINITY;
                joint_logs[i] = f64::NEG_INFINITY;
                nc_joint_logs[i] = f64::NEG_INFINITY;
                continue;
            }
            report.reached += 1;
            weight_sum += row.weight;
            let mut ratio = 0.0;
            if wave.is_identity() {
                ratio = 1.0;
                report.mechanical_branch_count += 1;
                if !report.mechanical_constants.contains(&1.0) {
                    report.mechanical_constants.push(1.0);
                }
                if full {
                    ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Evaluated(PolicyRatioState::Identity),
                        value: Some(1.0),
                    });
                }
            } else if let Some(p) = prob_map.and_then(|v| v[row.row_index]) {
                probs.push(p);
                let diagnostic = wave.diagnostic_ratio(row.row_index, p);
                let state = diagnostic.state();
                ratio = diagnostic.value();
                let value = match state {
                    PolicyRatioState::PolicyZero => {
                        report.policy_zero_count += 1;
                        Some(ratio)
                    }
                    PolicyRatioState::Identity | PolicyRatioState::Mechanical => {
                        report.mechanical_branch_count += 1;
                        if !report.mechanical_constants.contains(&ratio) {
                            report.mechanical_constants.push(ratio);
                        }
                        Some(ratio)
                    }
                    PolicyRatioState::Positive => {
                        estimated.push(ratio);
                        Some(ratio)
                    }
                    PolicyRatioState::EstimatedZero => {
                        report.estimated_zero_count += 1;
                        Some(ratio)
                    }
                    PolicyRatioState::ZeroDenominator => {
                        report.invalid_ratio_count += 1;
                        blocking.insert("saturated_classifier_prob_one");
                        None
                    }
                    PolicyRatioState::NonFinite => {
                        report.invalid_ratio_count += 1;
                        blocking.insert("non_finite_ratio");
                        None
                    }
                };
                if full {
                    ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Evaluated(state),
                        value,
                    });
                }
            } else {
                report.invalid_ratio_count += 1;
                blocking.insert("empty_positive_support");
                if full {
                    ratios.get_mut(row.id).expect("audit row")[t] = Some(RatioDiagnostic {
                        state: AuditRatioState::Unavailable("unavailable"),
                        value: None,
                    });
                }
            }
            weighted_ratio += row.weight * ratio;
            ratio_logs[i] = ratio.ln();
            exposure_logs[i] += ratio_logs[i];
            adjusted[i] = joint_logs[i] + ratio_logs[i];
            nc_adjusted[i] = nc_joint_logs[i];
            if fit_q_t {
                if row.observed[t + 1] {
                    let q = q_laws[row.id][t].as_ref().and_then(|l| l.q);
                    if let Some(q) = q.filter(|q| *q > 0.0) {
                        let joint = ratio / q;
                        let nc_joint = 1.0 / q;
                        if !joint.is_finite() {
                            blocking.insert("non_finite_ratio");
                        }
                        joint_logs[i] = adjusted[i] - q.ln();
                        if let Some(step) = &mut step {
                            step[i] = joint;
                        }
                        nc_joint_logs[i] = nc_adjusted[i] - q.ln();
                        if let Some(nc_step) = &mut nc_step {
                            nc_step[i] = nc_joint;
                        }
                    } else {
                        blocking.insert(if q.is_some() {
                            "zero_observation_denominator"
                        } else {
                            "empty_positive_support"
                        });
                        joint_logs[i] = f64::NEG_INFINITY;
                        nc_joint_logs[i] = f64::NEG_INFINITY;
                    }
                } else {
                    joint_logs[i] = f64::NEG_INFINITY;
                    nc_joint_logs[i] = f64::NEG_INFINITY;
                }
            } else if transition {
                joint_logs[i] = adjusted[i];
                nc_joint_logs[i] = nc_adjusted[i];
                if let Some(step) = &mut step {
                    step[i] = ratio;
                }
                if let Some(nc_step) = &mut nc_step {
                    nc_step[i] = 1.0;
                }
            } else if !fit_q {
                if let Some(step) = &mut step {
                    step[i] = ratio;
                }
                if let Some(nc_step) = &mut nc_step {
                    nc_step[i] = 1.0;
                }
            }
        }
        if let Some(step) = step {
            preview_steps
                .as_mut()
                .expect("requested preview")
                .push(step);
        }
        if let Some(nc_step) = nc_step {
            nc_preview_steps
                .as_mut()
                .expect("requested preview")
                .push(nc_step);
        }
        report.policy_zero_fraction = fraction(report.policy_zero_count, report.reached);
        report.mechanical_branch_fraction =
            fraction(report.mechanical_branch_count, report.reached);
        report.mechanical_constants.sort_unstable_by(f64::total_cmp);
        report.estimated_positive_count = estimated.len();
        report.upper_tail_gt_10_fraction = fraction(
            estimated.iter().filter(|&&r| r > 10.0).count(),
            estimated.len(),
        );
        report.lower_tail_lt_0_1_fraction = fraction(
            estimated.iter().filter(|&&r| r < 0.1).count(),
            estimated.len(),
        );
        report.ratio_quantiles = quantiles(
            estimated,
            [
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
                ("p99", 0.99),
                ("max", 1.0),
            ],
        );
        report.weighted_mean_ratio = (report.invalid_ratio_count == 0)
            .then(|| divide(weighted_ratio, weight_sum))
            .flatten();
        report.exposure_only = concentration(rows, &exposure_logs, Some(baseline));
        if fit_q {
            let ret_logs = if t + 1 == waves && has_final_mask {
                &joint_logs
            } else {
                &adjusted
            };
            report.pre_outcome_retention_adjusted =
                Some(concentration(rows, ret_logs, Some(baseline)));
        }
        last_adjusted = adjusted;
        last_nc_adjusted = nc_adjusted;
        last_ratio_logs = ratio_logs;
        if !probs.is_empty() {
            report.classifier_prob_quantiles = Some(quantiles(
                probs,
                [
                    ("p01", 0.01),
                    ("p05", 0.05),
                    ("p50", 0.50),
                    ("p95", 0.95),
                    ("p99", 0.99),
                    ("max", 1.0),
                ],
            ));
        }
        report.shift_summary = Some(ContinuousShiftSummary {
            changed_count: audit.changed_count,
            changed_fraction: audit.changed_fraction,
            singular_shift_fraction: audit.singular_shift_fraction,
            shift_quantiles: quantiles(
                audit.shift_deltas.clone(),
                [
                    ("min", 0.0),
                    ("p05", 0.05),
                    ("p50", 0.50),
                    ("p95", 0.95),
                    ("max", 1.0),
                ],
            ),
        });
        if report.exposure_only.ess.is_none()
            || report
                .pre_outcome_retention_adjusted
                .as_ref()
                .is_some_and(|c| c.ess.is_none())
        {
            blocking.insert("empty_positive_support");
        }
        if report.invalid_ratio_count > 0 {
            any_invalid_ratio = true;
        }
        occasions.push(report);
    }

    let pc_basis = paired_contrast_basis_label(fit_q, has_final_mask);
    let (pc_pol, pc_nc) = if fit_q && has_final_mask {
        (&joint_logs, &nc_joint_logs)
    } else if fit_q {
        (&last_adjusted, &last_nc_adjusted)
    } else {
        (&exposure_logs, &nc_exposure_logs)
    };
    let paired_contrast = (!any_invalid_ratio)
        .then(|| paired_contrast_leverage(rows, pc_pol, pc_nc, pc_basis))
        .flatten();
    let preview_cap = trim.map(|trim| {
        let steps = preview_steps.as_ref().expect("requested preview");
        let nc_steps = nc_preview_steps.as_ref().expect("requested preview");
        let final_exposure_logs = (fit_q && !has_final_mask).then_some(last_ratio_logs.as_slice());
        compute_preview_cap(
            rows,
            baseline,
            fit_q,
            has_final_mask,
            !any_invalid_ratio,
            steps,
            nc_steps,
            final_exposure_logs,
            trim,
            &mut blocking,
        )
    });

    let report_policy = policy.to_report();
    PositivityPolicyReport {
        policy_kind: report_policy.kind(),
        policy: ResolvedPolicy::Continuous(report_policy),
        occasions,
        paired_contrast,
        preview_cap,
        blocking_reasons: blocking.into_iter().collect(),
        raw_exposure_ratios: ratios,
    }
}

impl PositivityInput {
    pub fn run(self) -> Result<PositivityReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(self, options: &PipelineOptions) -> Result<PositivityReport> {
        let started = Instant::now();
        let c = self.config;
        if self.schema_version != 1 {
            return Err(DataError("unsupported positivity schema").into());
        }
        if c.outer_folds < 2
            || c.inner_folds < 2
            || c.max_threads == 0
            || c.observation.as_ref().is_some_and(Vec::is_empty)
            || c.observation_final.as_ref().is_some_and(Vec::is_empty)
        {
            return Err(DataError("expected at least two folds, a positive thread budget and nonempty learner libraries").into());
        }
        let cohort = ExposureCohort::new(self.cohort)?;
        let waves = cohort.occasions();
        let complete = cohort.complete();
        let has_final_mask = cohort.has_final_mask();
        if c.observation_final.is_some() && !has_final_mask {
            return Err(DataError("observation_final requires final_mask").into());
        }
        if has_final_mask && c.observation_library_for(waves - 1, waves).is_none() {
            return Err(DataError(
                "final_mask requires an observation or observation_final learner library",
            )
            .into());
        }
        if !complete && waves >= 2 && has_final_mask && c.observation.is_none() {
            return Err(DataError(
                "explicit observation masks require an observation learner library",
            )
            .into());
        }
        if c.observation.is_some() && !((!complete && waves >= 2) || has_final_mask) {
            return Err(DataError(
                "observation fitting requires explicit masks with at least two exposure occasions or a final_mask",
            )
            .into());
        }
        if matches!(c.report_detail, ReportDetail::Eif | ReportDetail::Scores) {
            return Err(EngineError::Invalid(
                "report_detail = \"eif\" or \"scores\" is not supported for outcome-free positivity audits"
                    .into(),
            ));
        }
        if options.continue_on_outcome_error {
            return Err(EngineError::Invalid(
                "--continue-on-outcome-error applies only to schema version 2 batches".into(),
            ));
        }
        if cohort.is_continuous() {
            let cont_policies = self
                .policies
                .into_iter()
                .map(|(name, policy)| {
                    if name.is_empty() || name.trim() != name || name.chars().any(char::is_control)
                    {
                        return Err(EngineError::Invalid(
                            "policy names must be nonempty, trimmed and free of control characters"
                                .into(),
                        ));
                    }
                    Ok((name, cohort.resolve_continuous_policy(&policy)?))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            let mut unique_shifts = BTreeMap::<(usize, String), &ShiftedWave>::new();
            for policy in cont_policies.values() {
                for (t, wave) in policy.waves().iter().enumerate() {
                    if let Some(digest) = wave.digest() {
                        unique_shifts.entry((t, digest.to_owned())).or_insert(wave);
                    }
                }
            }
            if !unique_shifts.is_empty() {
                if c.exposure.is_empty() {
                    return Err(DataError(
                        "expected nonempty exposure learner library for non-identity continuous policies",
                    )
                    .into());
                }
                if c.exposure
                    .iter()
                    .any(|cand| cand.algorithm.is_categorical_only())
                {
                    return Err(DataError(
                        "continuous exposure density-ratio classification requires binary learners (multinomial and proportional_odds are unsupported)",
                    )
                    .into());
                }
            }
            let rows: Vec<_> = cohort.baseline_rows().collect();
            let folds = cohort.assign_folds(c.outer_folds, c.root_seed)?;
            let workers = c.max_threads.min(usize::from(c.outer_folds));
            let store = resolve_single_law_store_dir(
                options.checkpoint_dir.as_deref(),
                options.law_store_dir.as_deref(),
            )?
            .map(LawStore::open)
            .transpose()?;
            let law_cohort = store.as_ref().map(|_| LawCohort::positivity(&cohort));
            let mut recovered_shared_laws = 0;
            let mut q_laws = AuditLaws::new();
            let mut shift_probs: ContinuousShiftLaws = BTreeMap::new();
            let mut failed_shifts: BTreeSet<(usize, String)> = BTreeSet::new();
            let mut learning = Vec::new();
            let fold_indices: Vec<_> = (0..c.outer_folds).collect();
            for group in fold_indices.chunks(workers) {
                for result in map_ordered(group.to_vec(), group.len(), |f| {
                    fit_fold_continuous(
                        &folds.partition(f)?,
                        &c,
                        waves,
                        complete,
                        has_final_mask,
                        &unique_shifts,
                        f,
                        thread_budget(c.max_threads, group.len(), usize::from(f) % workers),
                        store.as_ref().zip(law_cohort.as_ref()),
                    )
                })? {
                    let mut fit = result?;
                    recovered_shared_laws += fit.recovered_shared_laws;
                    q_laws.append(&mut fit.q_laws);
                    for (key, vals) in fit.shift_probs {
                        let buf = shift_probs
                            .entry(key)
                            .or_insert_with(|| vec![None; rows.len()]);
                        for (row_idx, prob) in vals {
                            buf[row_idx] = Some(prob);
                        }
                    }
                    failed_shifts.extend(fit.failed_shifts);
                    learning.append(&mut fit.learning);
                }
            }
            let fitted = Instant::now();
            let degraded_exposure = degraded_exposure_laws(&learning);
            let degraded_nuisance = degraded_nuisance_laws(&learning);
            if c.fail_on_degraded_exposure_law && !degraded_exposure.is_empty() {
                let tasks: Vec<_> = degraded_exposure.iter().map(|d| d.task.clone()).collect();
                return Err(EngineError::DegradedExposureLaw {
                    tasks,
                    records: degraded_exposure,
                });
            }
            if c.fail_on_degraded_nuisance_law && !degraded_nuisance.is_empty() {
                let tasks: Vec<_> = degraded_nuisance.iter().map(|d| d.task.clone()).collect();
                return Err(EngineError::DegradedNuisanceLaw {
                    tasks,
                    records: degraded_nuisance,
                });
            }
            let membership: BTreeMap<String, u16> = folds
                .membership()
                .map(|(id, f)| (id.to_owned(), f))
                .collect();
            let baseline_logs = rows.iter().map(|row| row.weight.ln()).collect::<Vec<_>>();
            let baseline_concentration = concentration(&rows, &baseline_logs, None);
            let baseline = BaselineSummary {
                n_participants: rows.len(),
                independent_units: if cohort.cluster_ids().is_some() {
                    rows.iter()
                        .filter_map(|r| r.cluster)
                        .collect::<BTreeSet<_>>()
                        .len()
                } else {
                    rows.len()
                },
                sampling_unit: if cohort.cluster_ids().is_some() {
                    SamplingUnit::Cluster
                } else {
                    SamplingUnit::Participant
                },
                baseline_weight_sum: rows.iter().map(|row| row.weight).sum(),
                baseline_ess: baseline_concentration
                    .ess
                    .expect("positive baseline weights"),
                baseline_cluster_ess: baseline_concentration.cluster_ess,
                censoring_mode: if !complete {
                    "explicit"
                } else if has_final_mask {
                    "terminal_only"
                } else {
                    "complete"
                },
            };
            let obs_data = OccasionData {
                rows: &rows,
                laws: &q_laws,
                exposure_fit_failed: !failed_shifts.is_empty(),
                domain: &[],
                membership: &membership,
                training_counts: Vec::new(),
            };
            let observation_laws = c.has_observation().then(|| {
                (0..waves)
                    .filter(|&t| fits_observation_at(t, waves, complete, has_final_mask))
                    .map(|t| observation_summary(&obs_data, t))
                    .collect()
            });
            let policies = cont_policies
                .iter()
                .map(|(name, policy)| {
                    (
                        name.clone(),
                        score_continuous_policy(
                            &rows,
                            &q_laws,
                            &shift_probs,
                            &failed_shifts,
                            &baseline,
                            policy,
                            &c,
                            complete,
                            has_final_mask,
                        ),
                    )
                })
                .collect();
            let full = c.report_detail.is_full();
            return Ok(PositivityReport {
                schema_version: 1,
                report_type: "positivity",
                status: "completed",
                engine_version: env!("CARGO_PKG_VERSION"),
                report_detail: c.report_detail,
                exposure_type: Some("continuous"),
                cohort_digest: law_cohort
                    .map_or_else(|| cohort.content_digest(), LawCohort::into_exposure_digest),
                fold_digest: folds.row_digest().into(),
                domain: Vec::new(),
                baseline,
                exposure_law_digests: Vec::new(),
                exposure_laws: Vec::new(),
                observation_laws,
                policies,
                degraded_exposure_laws: degraded_exposure,
                degraded_nuisance_laws: degraded_nuisance,
                timings: c.record_timings.then(|| PositivityTimings {
                    fitting_seconds: fitted.duration_since(started).as_secs_f64(),
                    scoring_seconds: fitted.elapsed().as_secs_f64(),
                    recovered_shared_laws: store.as_ref().map(|_| recovered_shared_laws),
                    total_seconds: started.elapsed().as_secs_f64(),
                }),
                audit: Audit {
                    learning: (c.report_detail, learning),
                    outer_membership: if full { membership } else { BTreeMap::new() },
                    cross_fitted_laws: if full { q_laws } else { BTreeMap::new() },
                },
            });
        }
        if c.exposure.is_empty() {
            return Err(DataError("expected at least two folds, a positive thread budget and nonempty learner libraries").into());
        }
        let domain = cohort.exposure_domain();
        let policies = self
            .policies
            .into_iter()
            .map(|(name, policy)| {
                if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
                    return Err(EngineError::Invalid(
                        "policy names must be nonempty, trimmed and free of control characters"
                            .into(),
                    ));
                }
                Ok((name, policy.resolve(domain, waves)?))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let rows: Vec<_> = cohort.baseline_rows().collect();
        let folds = cohort.assign_folds(c.outer_folds, c.root_seed)?;
        let workers = c.max_threads.min(usize::from(c.outer_folds));
        let store = resolve_single_law_store_dir(
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        )?
        .map(LawStore::open)
        .transpose()?;
        let law_cohort = store.as_ref().map(|_| LawCohort::positivity(&cohort));
        let mut recovered_shared_laws = 0;
        let mut laws = AuditLaws::new();
        let mut learning = Vec::new();
        let fold_indices: Vec<_> = (0..c.outer_folds).collect();
        for group in fold_indices.chunks(workers) {
            for result in map_ordered(group.to_vec(), group.len(), |f| {
                fit_fold(
                    &folds.partition(f)?,
                    &c,
                    waves,
                    complete,
                    has_final_mask,
                    domain,
                    f,
                    thread_budget(c.max_threads, group.len(), usize::from(f) % workers),
                    store.as_ref().zip(law_cohort.as_ref()),
                )
            })? {
                let mut fit = result?;
                recovered_shared_laws += fit.recovered_shared_laws;
                laws.append(&mut fit.laws);
                learning.append(&mut fit.learning);
            }
        }
        let fitted = Instant::now();
        let degraded_exposure = degraded_exposure_laws(&learning);
        let degraded_nuisance = degraded_nuisance_laws(&learning);
        if c.fail_on_degraded_exposure_law && !degraded_exposure.is_empty() {
            let tasks: Vec<_> = degraded_exposure.iter().map(|d| d.task.clone()).collect();
            return Err(EngineError::DegradedExposureLaw {
                tasks,
                records: degraded_exposure,
            });
        }
        if c.fail_on_degraded_nuisance_law && !degraded_nuisance.is_empty() {
            let tasks: Vec<_> = degraded_nuisance.iter().map(|d| d.task.clone()).collect();
            return Err(EngineError::DegradedNuisanceLaw {
                tasks,
                records: degraded_nuisance,
            });
        }
        let membership = folds
            .membership()
            .map(|(id, f)| (id.to_owned(), f))
            .collect();
        let data = OccasionData {
            rows: &rows,
            laws: &laws,
            exposure_fit_failed: learning.iter().any(|record| {
                matches!(record.combination, EnsembleCombination::AllCandidatesFailed)
            }),
            domain,
            membership: &membership,
            training_counts: training_counts(&rows, domain, waves, c.outer_folds, &membership),
        };
        let baseline_logs = rows.iter().map(|row| row.weight.ln()).collect::<Vec<_>>();
        let baseline_concentration = concentration(&rows, &baseline_logs, None);
        let baseline = BaselineSummary {
            n_participants: rows.len(),
            independent_units: if cohort.cluster_ids().is_some() {
                rows.iter()
                    .filter_map(|r| r.cluster)
                    .collect::<BTreeSet<_>>()
                    .len()
            } else {
                rows.len()
            },
            sampling_unit: if cohort.cluster_ids().is_some() {
                SamplingUnit::Cluster
            } else {
                SamplingUnit::Participant
            },
            baseline_weight_sum: rows.iter().map(|row| row.weight).sum(),
            baseline_ess: baseline_concentration
                .ess
                .expect("positive baseline weights"),
            baseline_cluster_ess: baseline_concentration.cluster_ess,
            censoring_mode: if !complete {
                "explicit"
            } else if has_final_mask {
                "terminal_only"
            } else {
                "complete"
            },
        };
        let digests = exposure_law_digests(&laws, waves, |law| law.as_ref()?.g.as_deref());
        let exposure_laws = digests
            .iter()
            .enumerate()
            .map(|(t, digest)| exposure_summary(&data, t, digest))
            .collect();
        let observation_laws = c.has_observation().then(|| {
            (0..waves)
                .filter(|&t| fits_observation_at(t, waves, complete, has_final_mask))
                .map(|t| observation_summary(&data, t))
                .collect()
        });
        let policies = policies
            .into_iter()
            .map(|(name, kernels)| {
                (
                    name,
                    score_policy(&data, &baseline, &kernels, &c, complete, has_final_mask),
                )
            })
            .collect();
        let full = c.report_detail.is_full();
        Ok(PositivityReport {
            schema_version: 1,
            report_type: "positivity",
            status: "completed",
            engine_version: env!("CARGO_PKG_VERSION"),
            report_detail: c.report_detail,
            exposure_type: None,
            cohort_digest: law_cohort
                .map_or_else(|| cohort.content_digest(), LawCohort::into_exposure_digest),
            fold_digest: folds.row_digest().into(),
            domain: domain.to_vec(),
            baseline,
            exposure_law_digests: digests,
            exposure_laws,
            observation_laws,
            policies,
            degraded_exposure_laws: degraded_exposure,
            degraded_nuisance_laws: degraded_nuisance,
            timings: c.record_timings.then(|| PositivityTimings {
                fitting_seconds: fitted.duration_since(started).as_secs_f64(),
                scoring_seconds: fitted.elapsed().as_secs_f64(),
                recovered_shared_laws: store.as_ref().map(|_| recovered_shared_laws),
                total_seconds: started.elapsed().as_secs_f64(),
            }),
            audit: Audit {
                learning: (c.report_detail, learning),
                outer_membership: if full { membership } else { BTreeMap::new() },
                cross_fitted_laws: if full { laws } else { BTreeMap::new() },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_row<'a>(
        id: &'a str,
        cluster: Option<&'a str>,
        exposure: Vec<Option<i32>>,
        observed: Vec<bool>,
    ) -> ExposureRow<'a> {
        ExposureRow {
            id,
            cluster,
            row_index: 0,
            weight: 1.0,
            exposure,
            exposure_continuous: vec![],
            observed,
        }
    }

    fn test_config(observation: Option<Vec<Candidate>>, trim: f64) -> PositivityConfig {
        PositivityConfig {
            outer_folds: 2,
            inner_folds: 2,
            root_seed: 1,
            combiner: Combiner::Simplex,
            all_zero_policy: AllZeroPolicy::default(),
            exposure: vec![],
            observation,
            observation_final: None,
            trim: Some(Trim::with_scope(trim, TrimScope::PooledAll).unwrap()),
            max_threads: 1,
            record_timings: false,
            report_detail: ReportDetail::Compact,
            fail_on_degraded_exposure_law: false,
            fail_on_degraded_nuisance_law: false,
        }
    }

    #[test]
    fn clustered_zero_contrast_with_unequal_cluster_sizes_is_exact_zero() {
        let clusters = [
            "c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c4", "c4", "c4", "c4",
        ];
        let rows: Vec<_> = clusters
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let id = Box::leak(format!("id{i}").into_boxed_str());
                test_row(id, Some(c), vec![Some(0)], vec![true])
            })
            .collect();
        // Equal log weights across arms (plus a constant offset on one arm).
        let pol_logs = vec![0.3_f64; rows.len()];
        let nc_logs = vec![0.0_f64; rows.len()];
        let lev = paired_contrast_leverage(&rows, &pol_logs, &nc_logs, "exposure_only")
            .expect("zero contrast should return a defined zero leverage summary");
        assert_eq!(lev.d2_sum, 0.0);
        assert_eq!(lev.sqrt_d2_sum, 0.0);
        assert_eq!(lev.top_1pct_d2_share, None);
        assert_eq!(lev.max_unit_d2_share, None);
        assert_eq!(lev.n_var, None);
    }

    #[test]
    fn identity_policy_with_missing_g_has_zero_contrast_and_non_identity_suppresses_contrast() {
        let ids = ["r0", "r1", "r2", "r3"];
        let rows: Vec<_> = ids
            .iter()
            .map(|&id| test_row(id, None, vec![Some(0)], vec![true]))
            .collect();
        let mut laws: AuditLaws = BTreeMap::new();
        // First two rows have fitted g, last two rows have missing g (failed fold).
        for &id in &ids[..2] {
            laws.insert(
                id.to_owned(),
                vec![Some(AuditLaw {
                    g: Some(vec![0.5, 0.5]),
                    q: None,
                })],
            );
        }
        for &id in &ids[2..] {
            laws.insert(id.to_owned(), vec![None]);
        }
        let membership: BTreeMap<String, u16> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id.to_owned(), (i / 2) as u16))
            .collect();
        let domain = &[0_i32, 1_i32];
        let data = OccasionData {
            rows: &rows,
            laws: &laws,
            exposure_fit_failed: true,
            domain,
            membership: &membership,
            training_counts: vec![vec![vec![1, 1], vec![1, 1]]],
        };
        let baseline = BaselineSummary {
            n_participants: 4,
            independent_units: 4,
            sampling_unit: SamplingUnit::Participant,
            baseline_weight_sum: 4.0,
            baseline_ess: 4.0,
            baseline_cluster_ess: None,
            censoring_mode: "complete",
        };
        let cfg = test_config(None, 0.95);
        let identity = vec![TransitionKernel::deterministic(domain, vec![0, 1]).unwrap()];
        let id_rep = score_policy(&data, &baseline, &identity, &cfg, true, false);
        assert_eq!(id_rep.occasions[0].invalid_ratio_count, 0);
        let id_pc = id_rep
            .paired_contrast
            .expect("identity policy contrast is exact even if g failed");
        assert_eq!(id_pc.d2_sum, 0.0);
        assert_eq!(id_pc.max_unit_d2_share, None);

        let shift_up = vec![TransitionKernel::deterministic(domain, vec![1, 1]).unwrap()];
        let up_rep = score_policy(&data, &baseline, &shift_up, &cfg, true, false);
        assert_eq!(up_rep.occasions[0].invalid_ratio_count, 2);
        assert!(up_rep.paired_contrast.is_none());
        assert!(up_rep
            .preview_cap
            .as_ref()
            .unwrap()
            .capped_paired_contrast
            .is_none());
    }

    #[test]
    fn subnormal_observation_probability_preserves_dominant_natural_course_unit() {
        let ids: Vec<&'static str> = (0..10)
            .map(|i| Box::leak(format!("u{i}").into_boxed_str()) as &'static str)
            .collect();
        // Unit 0 has exposure 0 (static all-1 gives ratio 0 on unit 0, positive on units 1..9)
        // and subnormal retention probability q = 1e-310 where 1.0 / q overflows f64.
        let rows: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let a = if i == 0 { 0 } else { 1 };
                test_row(id, None, vec![Some(a)], vec![true, true])
            })
            .collect();
        let mut laws: AuditLaws = BTreeMap::new();
        for (i, &id) in ids.iter().enumerate() {
            let q = if i == 0 { 1e-310 } else { 0.8 };
            laws.insert(
                id.to_owned(),
                vec![Some(AuditLaw {
                    g: Some(vec![0.5, 0.5]),
                    q: Some(q),
                })],
            );
        }
        let membership: BTreeMap<String, u16> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id.to_owned(), (i % 2) as u16))
            .collect();
        let domain = &[0_i32, 1_i32];
        let data = OccasionData {
            rows: &rows,
            laws: &laws,
            exposure_fit_failed: false,
            domain,
            membership: &membership,
            training_counts: vec![vec![vec![1, 4], vec![1, 4]]],
        };
        let baseline = BaselineSummary {
            n_participants: 10,
            independent_units: 10,
            sampling_unit: SamplingUnit::Participant,
            baseline_weight_sum: 10.0,
            baseline_ess: 10.0,
            baseline_cluster_ess: None,
            censoring_mode: "terminal_only",
        };
        let cfg = test_config(Some(vec![]), 0.8);
        let static_one = vec![TransitionKernel::deterministic(domain, vec![1, 1]).unwrap()];
        let rep = score_policy(&data, &baseline, &static_one, &cfg, true, true);
        let pc = rep
            .paired_contrast
            .expect("log-space natural-course weight stays finite for q = 1e-310");
        // Unit 0 carries ~100% of NC arm (d_0 = -1) while units 1..9 each carry +1/9:
        // d2_sum = 1 + 9*(1/9)^2 = 10/9, max_unit_d2_share = 1 / (10/9) = 0.9.
        assert!(
            (pc.d2_sum - 10.0 / 9.0).abs() < 1e-12,
            "d2_sum={}",
            pc.d2_sum
        );
        assert!(
            (pc.max_unit_d2_share.unwrap() - 0.9).abs() < 1e-12,
            "max_unit_d2_share={:?}",
            pc.max_unit_d2_share
        );
        // With trim = 0.8 (below the single +inf outlier), capped preview clips +inf cleanly to 1.25.
        let capped = rep
            .preview_cap
            .as_ref()
            .unwrap()
            .capped_paired_contrast
            .as_ref()
            .expect("finite cap clips overflowing 1/q cleanly");
        assert!(capped.d2_sum.is_finite() && capped.d2_sum > 0.0);
    }
}
