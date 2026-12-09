//! Fixed exogenous policies over discrete and continuous exposures.
use crate::cohort::CanonicalColumn;
use crate::{reorder_column, DataError, Result};
use margot_core::encoding::ordered_digest;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PolicyDelta {
    Shared(f64),
    ByOccasion(Vec<f64>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PolicyInput {
    DeterministicMap {
        #[serde(
            default,
            deserialize_with = "policy_field",
            skip_serializing_if = "Option::is_none"
        )]
        images: Option<Vec<i32>>,
        #[serde(
            default,
            deserialize_with = "policy_field",
            skip_serializing_if = "Option::is_none"
        )]
        by_occasion: Option<Vec<Vec<i32>>>,
    },
    RiskRatioIpsi {
        treated_level: i32,
        delta: PolicyDelta,
    },
    Kernel {
        #[serde(
            default,
            deserialize_with = "policy_field",
            skip_serializing_if = "Option::is_none"
        )]
        matrix: Option<Vec<Vec<f64>>>,
        #[serde(
            default,
            deserialize_with = "policy_field",
            skip_serializing_if = "Option::is_none"
        )]
        by_occasion: Option<Vec<Vec<Vec<f64>>>>,
    },
    Natural,
    ShiftedExposure {
        values: Vec<Option<Vec<Option<f64>>>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        structural_zero: Option<Vec<Option<Vec<bool>>>>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_singular_shift: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContinuousPolicyReport {
    Natural,
    ShiftedExposure {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_singular_shift: bool,
        wave_digests: Vec<Option<String>>,
        identity_waves: Vec<bool>,
        changed_counts: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        structural_zero_counts: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        structural_zero_digests: Vec<Option<String>>,
    },
}

impl ContinuousPolicyReport {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::ShiftedExposure { .. } => "shifted_exposure",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResolvedPolicy {
    Continuous(ContinuousPolicyReport),
    Discrete(PolicyInput),
}

impl ResolvedPolicy {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Continuous(report) => report.kind(),
            Self::Discrete(policy) => policy.kind(),
        }
    }
}

impl From<PolicyInput> for ResolvedPolicy {
    fn from(policy: PolicyInput) -> Self {
        match policy {
            PolicyInput::Natural => Self::Continuous(ContinuousPolicyReport::Natural),
            other => Self::Discrete(other),
        }
    }
}

fn policy_field<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    de: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(de).map(Some)
}

fn occasions<T: Clone>(
    shared: &Option<T>,
    by_occasion: &Option<Vec<T>>,
    waves: usize,
) -> Result<Vec<T>> {
    match (shared, by_occasion) {
        (Some(value), None) => Ok(vec![value.clone(); waves]),
        (None, Some(values)) if values.len() == waves => Ok(values.clone()),
        _ => Err(DataError(
            "provide exactly one shared policy or one policy per occasion",
        )),
    }
}

impl PolicyInput {
    /// Create a wire description of the validated kernels in occasion order.
    pub fn resolved<K: std::borrow::Borrow<TransitionKernel>>(kernels: &[K]) -> Self {
        let mut entries = kernels.iter().map(std::borrow::Borrow::borrow);
        if let Some(KernelSource::RiskRatioIpsi { treated_level, .. }) =
            entries.next().map(|k| k.source)
        {
            let deltas = kernels
                .iter()
                .map(|k| match k.borrow().source {
                    KernelSource::RiskRatioIpsi {
                        treated_level: level,
                        delta,
                    } if level == treated_level => Some(delta),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            if let Some(deltas) = deltas {
                return Self::RiskRatioIpsi {
                    treated_level,
                    delta: PolicyDelta::ByOccasion(deltas),
                };
            }
        }
        if kernels.iter().all(|k| {
            matches!(
                k.borrow().source,
                KernelSource::Legacy | KernelSource::DeterministicMap
            )
        }) {
            return Self::DeterministicMap {
                images: None,
                by_occasion: Some(
                    kernels
                        .iter()
                        .map(|k| k.borrow().images().expect("deterministic map").to_vec())
                        .collect(),
                ),
            };
        }
        Self::Kernel {
            matrix: None,
            by_occasion: Some(kernels.iter().map(|k| k.borrow().dense()).collect()),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::DeterministicMap { .. } => "deterministic_map",
            Self::RiskRatioIpsi { .. } => "risk_ratio_ipsi",
            Self::Kernel { .. } => "kernel",
            Self::Natural => "natural",
            Self::ShiftedExposure { .. } => "shifted_exposure",
        }
    }

    pub fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        if let Self::ShiftedExposure {
            values,
            structural_zero,
            ..
        } = self
        {
            for wave in values.iter_mut().flatten() {
                reorder_column(wave, rows)?;
            }
            if let Some(masks) = structural_zero {
                for mask in masks.iter_mut().flatten() {
                    reorder_column(mask, rows)?;
                }
            }
        }
        Ok(())
    }

    pub fn resolve(&self, domain: &[i32], waves: usize) -> Result<Vec<TransitionKernel>> {
        match self {
            Self::DeterministicMap {
                images,
                by_occasion,
            } => occasions(images, by_occasion, waves)?
                .into_iter()
                .map(|map| {
                    let mut k = TransitionKernel::deterministic(domain, map)?;
                    k.source = KernelSource::DeterministicMap;
                    Ok(k)
                })
                .collect(),
            Self::Kernel {
                matrix,
                by_occasion,
            } => occasions(matrix, by_occasion, waves)?
                .into_iter()
                .map(|matrix| TransitionKernel::matrix(domain, matrix))
                .collect(),
            Self::RiskRatioIpsi {
                treated_level,
                delta,
            } => {
                let values = match delta {
                    PolicyDelta::Shared(value) => vec![*value; waves],
                    PolicyDelta::ByOccasion(values) if values.len() == waves => values.clone(),
                    _ => return Err(DataError("expected one delta per occasion")),
                };
                values
                    .into_iter()
                    .map(|d| TransitionKernel::risk_ratio_ipsi(domain, *treated_level, d))
                    .collect()
            }
            Self::Natural | Self::ShiftedExposure { .. } => Err(DataError(
                "continuous policy cannot be used with a discrete exposure cohort",
            )),
        }
    }
}

#[derive(Clone, Debug)]
enum KernelRows {
    OneHot(Vec<i32>),
    Probabilities(Vec<Vec<f64>>),
}

#[derive(Clone, Copy, Debug)]
enum KernelSource {
    Legacy,
    DeterministicMap,
    Matrix,
    RiskRatioIpsi { treated_level: i32, delta: f64 },
}

/// A row-stochastic kernel for one occasion. Indices follow the declared domain.
#[derive(Clone, Debug)]
pub struct TransitionKernel {
    domain: Vec<i32>,
    rows: KernelRows,
    source: KernelSource,
    identity: bool,
}

impl TransitionKernel {
    pub fn deterministic(domain: &[i32], images: Vec<i32>) -> Result<Self> {
        let levels: BTreeSet<_> = domain.iter().copied().collect();
        if levels.is_empty()
            || domain.len() != levels.len()
            || images.len() != domain.len()
            || images.iter().any(|v| !levels.contains(v))
        {
            return Err(DataError("invalid finite-domain policy"));
        }
        Ok(Self {
            domain: domain.to_vec(),
            identity: images == domain,
            rows: KernelRows::OneHot(images),
            source: KernelSource::Legacy,
        })
    }

    pub fn deterministic_map(domain: &[i32], images: Vec<i32>) -> Result<Self> {
        let mut kernel = Self::deterministic(domain, images)?;
        kernel.source = KernelSource::DeterministicMap;
        Ok(kernel)
    }

    pub fn matrix(domain: &[i32], mut matrix: Vec<Vec<f64>>) -> Result<Self> {
        if domain.is_empty()
            || domain.iter().collect::<BTreeSet<_>>().len() != domain.len()
            || matrix.len() != domain.len()
            || matrix.iter().any(|r| r.len() != domain.len())
        {
            return Err(DataError("kernel dimensions differ from the policy domain"));
        }
        for row in &mut matrix {
            check_probabilities(row)?;
            let sum: f64 = row.iter().sum();
            for probability in row {
                *probability = if *probability == 0.0 {
                    0.0
                } else {
                    *probability / sum
                };
            }
        }
        let images = matrix
            .iter()
            .map(|row| {
                row.iter()
                    .position(|p| *p == 1.0)
                    .filter(|_| row.iter().filter(|p| **p > 0.0).count() == 1)
                    .map(|i| domain[i])
            })
            .collect::<Option<Vec<_>>>();
        Ok(Self {
            domain: domain.to_vec(),
            identity: images.as_deref() == Some(domain),
            rows: images.map_or(KernelRows::Probabilities(matrix), KernelRows::OneHot),
            source: KernelSource::Matrix,
        })
    }

    pub fn risk_ratio_ipsi(domain: &[i32], treated: i32, delta: f64) -> Result<Self> {
        if domain.len() != 2 || domain[0] == domain[1] || !domain.contains(&treated) {
            return Err(DataError(
                "risk-ratio IPSI requires a binary domain containing treated_level",
            ));
        }
        if !delta.is_finite() || delta <= 0.0 {
            return Err(DataError("risk-ratio IPSI requires finite positive delta"));
        }
        let mut kernel = Self::deterministic(domain, domain.to_vec())?;
        if delta != 1.0 {
            let treated_index = usize::from(treated == domain[1]);
            let (source, keep) = if delta > 1.0 {
                (1 - treated_index, 1.0 / delta)
            } else {
                (treated_index, delta)
            };
            let mut matrix = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
            matrix[source][source] = keep;
            matrix[source][1 - source] = 1.0 - keep;
            kernel.rows = KernelRows::Probabilities(matrix);
            kernel.identity = false;
        }
        kernel.source = KernelSource::RiskRatioIpsi {
            treated_level: treated,
            delta,
        };
        Ok(kernel)
    }

    pub fn domain(&self) -> &[i32] {
        &self.domain
    }

    pub fn is_tagged(&self) -> bool {
        !matches!(self.source, KernelSource::Legacy)
    }

    fn dense(&self) -> Vec<Vec<f64>> {
        match &self.rows {
            KernelRows::OneHot(images) => images
                .iter()
                .map(|image| {
                    self.domain
                        .iter()
                        .map(|level| f64::from(u8::from(level == image)))
                        .collect()
                })
                .collect(),
            KernelRows::Probabilities(matrix) => matrix.clone(),
        }
    }

    pub fn assign(&self, natural: i32) -> Result<i32> {
        self.images()
            .map(|images| self.index(natural).map(|i| images[i]))
            .ok_or(DataError("assignment requires a deterministic kernel"))?
    }

    pub fn images(&self) -> Option<&[i32]> {
        match &self.rows {
            KernelRows::OneHot(images) => Some(images),
            KernelRows::Probabilities(_) => None,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    pub fn content_digest(&self) -> String {
        match &self.rows {
            KernelRows::OneHot(images) => ordered_digest(&("one_hot", &self.domain, images)),
            KernelRows::Probabilities(matrix) => ordered_digest(&(
                "probabilities",
                &self.domain,
                matrix
                    .iter()
                    .map(|row| {
                        row.iter()
                            .map(|v| canonical_f64(*v).to_bits())
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            )),
        }
    }

    pub fn index(&self, level: i32) -> Result<usize> {
        self.domain
            .iter()
            .position(|&x| x == level)
            .ok_or(DataError("unknown exposure level"))
    }

    /// Iterate over positive destinations for the natural exposure of this row.
    pub fn destinations(&self, natural: i32) -> Result<impl Iterator<Item = (i32, f64)> + '_> {
        let row = self.index(natural)?;
        let (one, probabilities) = match &self.rows {
            KernelRows::OneHot(images) => (Some((images[row], 1.0)), &[][..]),
            KernelRows::Probabilities(matrix) => (None, matrix[row].as_slice()),
        };
        Ok(one.into_iter().chain(
            self.domain
                .iter()
                .copied()
                .zip(probabilities.iter().copied())
                .filter(|&(_, p)| p > 0.0),
        ))
    }

    pub fn probability(&self, source: usize, destination: usize) -> f64 {
        match &self.rows {
            KernelRows::OneHot(images) => {
                f64::from(u8::from(images[source] == self.domain[destination]))
            }
            KernelRows::Probabilities(matrix) => matrix[source][destination],
        }
    }

    pub fn shifted_mass(&self, destination: usize, probabilities: &[f64]) -> f64 {
        probabilities
            .iter()
            .enumerate()
            .filter_map(|(source, &mass)| {
                let p = self.probability(source, destination);
                (p > 0.0).then_some(if p == 1.0 { mass } else { p * mass })
            })
            .sum()
    }

    /// A destination is unsupported even if its observed exposure differs from this history.
    pub fn unsupported_mass(&self, destination: usize, probabilities: &[f64]) -> Option<f64> {
        (probabilities[destination] == 0.0
            && probabilities
                .iter()
                .enumerate()
                .any(|(source, &mass)| mass > 0.0 && self.probability(source, destination) > 0.0))
        .then(|| self.shifted_mass(destination, probabilities))
    }

    pub fn identity_ratio(&self, observed: i32) -> Result<RawExposureRatio> {
        if !self.is_identity() || !self.domain.contains(&observed) {
            return Err(DataError(
                "identity ratio requires an identity map and a known level",
            ));
        }
        Ok(RawExposureRatio {
            value: 1.0,
            state: PolicyRatioState::Identity,
            observed_mass_zero: false,
        })
    }

    pub fn ratio(&self, observed: i32, probabilities: &[f64]) -> Result<RawExposureRatio> {
        if probabilities.len() != self.domain.len() {
            return Err(DataError("probability width differs from policy domain"));
        }
        check_probabilities(probabilities)?;
        let diagnostic = self.diagnostic_ratio(self.index(observed)?, probabilities);
        let value = match diagnostic.state {
            PolicyRatioState::ZeroDenominator => {
                return Err(DataError(
                    "nonidentity preimage requires positive denominator",
                ))
            }
            PolicyRatioState::NonFinite => return Err(DataError("nonfinite raw exposure ratio")),
            PolicyRatioState::EstimatedZero if matches!(self.source, KernelSource::Legacy) => {
                RawExposureRatio {
                    state: PolicyRatioState::PolicyZero,
                    ..diagnostic
                }
            }
            _ => diagnostic,
        };
        // Legacy deterministic estimands retain their observed-level support contract.
        if self.is_tagged()
            && !self.is_identity()
            && (0..self.domain.len()).any(|i| self.unsupported_mass(i, probabilities).is_some())
        {
            return Err(DataError("zero fitted mass at policy-demanded destination"));
        }
        Ok(value)
    }

    /// Classify a held-out row with a validated ordered probability vector.
    pub fn diagnostic_ratio(&self, destination: usize, probabilities: &[f64]) -> RawExposureRatio {
        let denominator = probabilities[destination];
        if self.is_identity() {
            return RawExposureRatio {
                value: 1.0,
                state: PolicyRatioState::Identity,
                observed_mass_zero: denominator == 0.0,
            };
        }
        let diagonal = self.probability(destination, destination);
        let incoming = (0..self.domain.len())
            .any(|source| source != destination && self.probability(source, destination) > 0.0);
        let (value, state) = if !incoming {
            match diagonal {
                0.0 => (0.0, PolicyRatioState::PolicyZero),
                1.0 => (1.0, PolicyRatioState::Identity),
                constant => (constant, PolicyRatioState::Mechanical),
            }
        } else if denominator == 0.0 {
            (0.0, PolicyRatioState::ZeroDenominator)
        } else {
            let ratio = self.shifted_mass(destination, probabilities) / denominator;
            if !ratio.is_finite() {
                (0.0, PolicyRatioState::NonFinite)
            } else if ratio == 0.0 {
                (0.0, PolicyRatioState::EstimatedZero)
            } else {
                (ratio, PolicyRatioState::Positive)
            }
        };
        RawExposureRatio {
            value,
            state,
            observed_mass_zero: denominator == 0.0,
        }
    }
}

/// The legacy deterministic constructor and view.
#[derive(Clone, Debug)]
pub struct PolicySpec(TransitionKernel);
impl PolicySpec {
    pub fn new(domain: Vec<i32>, images: Vec<i32>) -> Result<Self> {
        Ok(Self(TransitionKernel::deterministic(&domain, images)?))
    }
    pub fn images(&self) -> &[i32] {
        self.0.images().expect("deterministic map")
    }
    pub fn preimage(&self, value: i32) -> Result<Vec<i32>> {
        self.index(value)?;
        Ok(self
            .domain()
            .iter()
            .zip(self.images())
            .filter_map(|(&x, &y)| (y == value).then_some(x))
            .collect())
    }
    pub fn ratio(&self, observed: i32, probabilities: &[f64]) -> Result<RawExposureRatio> {
        self.0.ratio(observed, probabilities)
    }
}
impl std::ops::Deref for PolicySpec {
    type Target = TransitionKernel;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl AsRef<TransitionKernel> for PolicySpec {
    fn as_ref(&self) -> &TransitionKernel {
        self
    }
}
impl AsRef<TransitionKernel> for TransitionKernel {
    fn as_ref(&self) -> &TransitionKernel {
        self
    }
}

/// Resolve the row for a natural exposure at the indexed occasion.
pub fn kernel(
    policy: &[TransitionKernel],
    row: i32,
    wave: usize,
) -> Result<impl Iterator<Item = (i32, f64)> + '_> {
    policy
        .get(wave)
        .ok_or(DataError("unknown policy occasion"))?
        .destinations(row)
}

pub fn check_probabilities(p: &[f64]) -> Result<()> {
    if p.is_empty()
        || p.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        || (p.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(DataError("invalid ordered probability vector"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyRatioState {
    PolicyZero,
    Identity,
    Mechanical,
    Positive,
    EstimatedZero,
    ZeroDenominator,
    NonFinite,
}

#[derive(Clone, Copy, Debug)]
pub struct RawExposureRatio {
    value: f64,
    state: PolicyRatioState,
    observed_mass_zero: bool,
}

impl RawExposureRatio {
    pub fn identity() -> Self {
        Self {
            value: 1.0,
            state: PolicyRatioState::Identity,
            observed_mass_zero: false,
        }
    }
    pub fn value(self) -> f64 {
        self.value
    }
    pub fn state(self) -> PolicyRatioState {
        self.state
    }
    pub fn observed_mass_zero(self) -> bool {
        self.observed_mass_zero
    }
}

pub(crate) fn canonical_f64(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// Empirical O(n log n) audit for singular point masses created by a continuous shift.
#[derive(Clone, Debug, PartialEq)]
pub struct SingularShiftAudit {
    pub reached_count: usize,
    pub changed_count: usize,
    pub changed_fraction: f64,
    pub singular_shift_fraction: f64,
    pub is_singular: bool,
    pub shift_deltas: Vec<f64>,
}

fn collect_atoms(mut bits: Vec<u64>, min_count: usize) -> BTreeSet<u64> {
    bits.sort_unstable();
    let mut atoms = BTreeSet::new();
    let mut i = 0;
    while i < bits.len() {
        let mut j = i + 1;
        while j < bits.len() && bits[j] == bits[i] {
            j += 1;
        }
        if j - i >= min_count {
            atoms.insert(bits[i]);
        }
        i = j;
    }
    atoms
}

fn audit_continuous_wave(
    observed: &[Option<f64>],
    shifted: Option<&[Option<f64>]>,
    reached: &[bool],
    weights: &[f64],
    canonical_rows: &[usize],
) -> SingularShiftAudit {
    let mut reached_count = 0usize;
    let mut changed_count = 0usize;
    let mut total_w = 0.0;
    let mut changed_w = 0.0;
    let mut obs_bits = Vec::new();
    let mut shift_bits = Vec::new();
    let mut shift_deltas = Vec::new();
    for &i in canonical_rows {
        if !reached[i] {
            continue;
        }
        let a = canonical_f64(observed[i].expect("reached continuous exposure"));
        let d = shifted.map_or(a, |v| {
            canonical_f64(v[i].expect("reached shifted exposure"))
        });
        reached_count += 1;
        total_w += weights[i];
        obs_bits.push(a.to_bits());
        shift_bits.push(d.to_bits());
        shift_deltas.push(d - a);
        if d.to_bits() != a.to_bits() {
            changed_count += 1;
            changed_w += weights[i];
        }
    }
    let changed_fraction = if total_w > 0.0 {
        changed_w / total_w
    } else {
        0.0
    };
    let singular_shift_fraction = if changed_count == 0 || total_w == 0.0 {
        0.0
    } else {
        let obs_any: BTreeSet<u64> = obs_bits.iter().copied().collect();
        let shift_dups = collect_atoms(shift_bits.clone(), 2);
        let atom_min = reached_count.div_ceil(1000).max(5);
        let obs_atoms = collect_atoms(obs_bits, atom_min);
        let shift_atoms = collect_atoms(shift_bits, atom_min);
        let mut singular_w = 0.0;
        if let Some(shifted) = shifted {
            for &i in canonical_rows {
                if !reached[i] {
                    continue;
                }
                let a = canonical_f64(observed[i].expect("reached continuous exposure"));
                let d = canonical_f64(shifted[i].expect("reached shifted exposure"));
                let db = d.to_bits();
                let new_large_atom = shift_atoms.contains(&db) && !obs_atoms.contains(&db);
                let new_unoccupied_pileup = shift_dups.contains(&db) && !obs_any.contains(&db);
                if db != a.to_bits() && (new_large_atom || new_unoccupied_pileup) {
                    singular_w += weights[i];
                }
            }
        }
        singular_w / total_w
    };
    SingularShiftAudit {
        reached_count,
        changed_count,
        changed_fraction,
        singular_shift_fraction,
        is_singular: singular_shift_fraction > 0.05,
        shift_deltas,
    }
}

/// Validated continuous exposure policy for a single occasion.
#[derive(Clone, Debug)]
pub struct ShiftedWave {
    values: Option<Vec<Option<f64>>>,
    structural_zero: Option<Vec<bool>>,
    digest: Option<String>,
    structural_zero_digest: Option<String>,
    audit: SingularShiftAudit,
}

impl ShiftedWave {
    pub fn is_identity(&self) -> bool {
        self.values.is_none()
    }

    pub fn values(&self) -> Option<&[Option<f64>]> {
        self.values.as_deref()
    }

    pub fn structural_zero_at(&self, row_index: usize) -> bool {
        self.structural_zero
            .as_ref()
            .is_some_and(|mask| mask[row_index])
    }

    pub fn structural_zero_count(&self) -> usize {
        self.structural_zero
            .as_ref()
            .map_or(0, |mask| mask.iter().filter(|&&v| v).count())
    }

    pub fn digest(&self) -> Option<&str> {
        self.digest.as_deref()
    }

    pub fn structural_zero_digest(&self) -> Option<&str> {
        self.structural_zero_digest.as_deref()
    }

    pub fn audit(&self) -> &SingularShiftAudit {
        &self.audit
    }

    pub fn identity_ratio(&self) -> RawExposureRatio {
        RawExposureRatio {
            value: 1.0,
            state: PolicyRatioState::Identity,
            observed_mass_zero: false,
        }
    }

    /// Convert a held-out classifier probability `p = P(Lambda = 1 | H_t, A_t)` into a raw density ratio.
    pub fn diagnostic_ratio(&self, row_index: usize, p: f64) -> RawExposureRatio {
        if self.is_identity() {
            return self.identity_ratio();
        }
        if self.structural_zero_at(row_index) {
            return RawExposureRatio {
                value: 0.0,
                state: PolicyRatioState::PolicyZero,
                observed_mass_zero: false,
            };
        }
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return RawExposureRatio {
                value: 0.0,
                state: PolicyRatioState::NonFinite,
                observed_mass_zero: false,
            };
        }
        if p == 0.0 {
            return RawExposureRatio {
                value: 0.0,
                state: PolicyRatioState::EstimatedZero,
                observed_mass_zero: false,
            };
        }
        let denom = 1.0 - p;
        if denom <= 0.0 {
            return RawExposureRatio {
                value: 0.0,
                state: PolicyRatioState::ZeroDenominator,
                observed_mass_zero: true,
            };
        }
        let ratio = p / denom;
        if !ratio.is_finite() {
            RawExposureRatio {
                value: 0.0,
                state: PolicyRatioState::NonFinite,
                observed_mass_zero: false,
            }
        } else {
            RawExposureRatio {
                value: ratio,
                state: PolicyRatioState::Positive,
                observed_mass_zero: false,
            }
        }
    }

    pub fn ratio(&self, row_index: usize, p: f64) -> Result<RawExposureRatio> {
        let diag = self.diagnostic_ratio(row_index, p);
        match diag.state {
            PolicyRatioState::ZeroDenominator => Err(DataError(
                "saturated continuous density-ratio classifier probability (p = 1)",
            )),
            PolicyRatioState::NonFinite => Err(DataError("nonfinite continuous exposure ratio")),
            _ => Ok(diag),
        }
    }
}

/// Validated continuous policy across all occasions.
#[derive(Clone, Debug)]
pub struct ContinuousPolicy {
    waves: Vec<ShiftedWave>,
    natural: bool,
    allow_singular_shift: bool,
    label: Option<String>,
}

impl ContinuousPolicy {
    pub fn resolve(
        observed: &[Vec<Option<f64>>],
        masks: &[Vec<bool>],
        weights: &[f64],
        canonical_rows: &[usize],
        input: &PolicyInput,
    ) -> Result<Self> {
        let waves = observed.len();
        let n = weights.len();
        match input {
            PolicyInput::Natural => {
                let shifted_waves = (0..waves)
                    .map(|t| ShiftedWave {
                        values: None,
                        structural_zero: None,
                        digest: None,
                        structural_zero_digest: None,
                        audit: audit_continuous_wave(
                            &observed[t],
                            None,
                            &masks[t],
                            weights,
                            canonical_rows,
                        ),
                    })
                    .collect();
                Ok(Self {
                    waves: shifted_waves,
                    natural: true,
                    allow_singular_shift: false,
                    label: None,
                })
            }
            PolicyInput::ShiftedExposure {
                values,
                structural_zero,
                allow_singular_shift,
                label,
            } => {
                if values.len() != waves {
                    return Err(DataError(
                        "shifted_exposure values length differs from number of occasions",
                    ));
                }
                if let Some(sz) = structural_zero {
                    if sz.len() != waves {
                        return Err(DataError(
                            "structural_zero length differs from number of occasions",
                        ));
                    }
                }
                let mut resolved = Vec::with_capacity(waves);
                for t in 0..waves {
                    let sz_wave = structural_zero.as_ref().and_then(|s| s[t].as_ref());
                    match &values[t] {
                        None => {
                            if let Some(sz) = sz_wave {
                                if sz.len() != n {
                                    return Err(DataError(
                                        "structural_zero wave length differs from participant count",
                                    ));
                                }
                                if sz.iter().any(|&v| v) {
                                    return Err(DataError(
                                        "identity wave cannot specify structural_zero rows",
                                    ));
                                }
                            }
                            resolved.push(ShiftedWave {
                                values: None,
                                structural_zero: None,
                                digest: None,
                                structural_zero_digest: None,
                                audit: audit_continuous_wave(
                                    &observed[t],
                                    None,
                                    &masks[t],
                                    weights,
                                    canonical_rows,
                                ),
                            });
                        }
                        Some(raw_vals) => {
                            if raw_vals.len() != n {
                                return Err(DataError(
                                    "shifted_exposure wave length differs from participant count",
                                ));
                            }
                            if let Some(sz) = sz_wave {
                                if sz.len() != n {
                                    return Err(DataError(
                                        "structural_zero wave length differs from participant count",
                                    ));
                                }
                            }
                            let mut canon = Vec::with_capacity(n);
                            let mut any_change = false;
                            let mut any_sz = false;
                            let mut clean_sz = sz_wave.map(|_| vec![false; n]);
                            for i in 0..n {
                                let reached = masks[t][i];
                                match (reached, raw_vals[i]) {
                                    (true, Some(v)) if v.is_finite() => {
                                        let cv = canonical_f64(v);
                                        let obs = canonical_f64(
                                            observed[t][i].expect("reached continuous exposure"),
                                        );
                                        if cv.to_bits() != obs.to_bits() {
                                            any_change = true;
                                        }
                                        canon.push(Some(cv));
                                        if let (Some(sz), Some(dst)) = (sz_wave, clean_sz.as_mut())
                                        {
                                            if sz[i] {
                                                dst[i] = true;
                                                any_sz = true;
                                            }
                                        }
                                    }
                                    (false, None) => {
                                        canon.push(None);
                                    }
                                    (false, Some(_)) => {
                                        return Err(DataError(
                                            "shifted_exposure must be null on unreached rows",
                                        ));
                                    }
                                    (true, _) => {
                                        return Err(DataError(
                                            "shifted_exposure must be finite on all reached rows",
                                        ));
                                    }
                                }
                            }
                            let audit = audit_continuous_wave(
                                &observed[t],
                                Some(&canon),
                                &masks[t],
                                weights,
                                canonical_rows,
                            );
                            if !any_change && !any_sz {
                                resolved.push(ShiftedWave {
                                    values: None,
                                    structural_zero: None,
                                    digest: None,
                                    structural_zero_digest: None,
                                    audit,
                                });
                            } else {
                                let digest = ordered_digest(&(
                                    "continuous_shift_v1",
                                    t,
                                    CanonicalColumn(&canon, canonical_rows),
                                ));
                                let sz_vec = any_sz.then(|| clean_sz.unwrap());
                                let structural_zero_digest = sz_vec.as_ref().map(|mask| {
                                    ordered_digest(&(
                                        "continuous_structural_zero_v1",
                                        t,
                                        CanonicalColumn(mask, canonical_rows),
                                    ))
                                });
                                resolved.push(ShiftedWave {
                                    values: Some(canon),
                                    structural_zero: sz_vec,
                                    digest: Some(digest),
                                    structural_zero_digest,
                                    audit,
                                });
                            }
                        }
                    }
                }
                Ok(Self {
                    waves: resolved,
                    natural: false,
                    allow_singular_shift: *allow_singular_shift,
                    label: label.clone(),
                })
            }
            _ => Err(DataError(
                "continuous exposure cohort requires a natural or shifted_exposure policy",
            )),
        }
    }

    pub fn waves(&self) -> &[ShiftedWave] {
        &self.waves
    }

    pub fn is_natural(&self) -> bool {
        self.natural
    }

    pub fn is_all_identity(&self) -> bool {
        self.waves.iter().all(ShiftedWave::is_identity)
    }

    pub fn allow_singular_shift(&self) -> bool {
        self.allow_singular_shift
    }

    pub fn has_singular_shift(&self) -> bool {
        self.waves.iter().any(|w| w.audit.is_singular)
    }

    pub fn check_singular(&self) -> Result<()> {
        if !self.allow_singular_shift && self.has_singular_shift() {
            return Err(DataError(
                "singular continuous shift creates a new point mass absent from the natural exposure distribution; use a guarded shift or set allow_singular_shift = true explicitly",
            ));
        }
        Ok(())
    }

    pub fn to_report(&self) -> ContinuousPolicyReport {
        if self.natural {
            ContinuousPolicyReport::Natural
        } else {
            let sz_counts: Vec<usize> = self
                .waves
                .iter()
                .map(ShiftedWave::structural_zero_count)
                .collect();
            ContinuousPolicyReport::ShiftedExposure {
                label: self.label.clone(),
                allow_singular_shift: self.allow_singular_shift,
                wave_digests: self.waves.iter().map(|w| w.digest.clone()).collect(),
                identity_waves: self.waves.iter().map(ShiftedWave::is_identity).collect(),
                changed_counts: self.waves.iter().map(|w| w.audit.changed_count).collect(),
                structural_zero_counts: if sz_counts.iter().any(|&c| c > 0) {
                    sz_counts
                } else {
                    Vec::new()
                },
                structural_zero_digests: if self
                    .waves
                    .iter()
                    .any(|w| w.structural_zero_digest.is_some())
                {
                    self.waves
                        .iter()
                        .map(|w| w.structural_zero_digest.clone())
                        .collect()
                } else {
                    Vec::new()
                },
            }
        }
    }
}

/// Unified per-arm resolved policy for discrete or continuous cohorts.
#[derive(Clone, Debug)]
pub enum ArmPolicy {
    Discrete(Vec<TransitionKernel>),
    Continuous(ContinuousPolicy),
}

impl ArmPolicy {
    pub fn len(&self) -> usize {
        match self {
            Self::Discrete(k) => k.len(),
            Self::Continuous(c) => c.waves().len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_identity_at(&self, t: usize) -> bool {
        match self {
            Self::Discrete(k) => k[t].is_identity(),
            Self::Continuous(c) => c.waves()[t].is_identity(),
        }
    }

    pub fn is_all_identity(&self) -> bool {
        match self {
            Self::Discrete(k) => k.iter().all(TransitionKernel::is_identity),
            Self::Continuous(c) => c.is_all_identity(),
        }
    }

    pub fn as_discrete(&self) -> Option<&[TransitionKernel]> {
        match self {
            Self::Discrete(k) => Some(k),
            Self::Continuous(_) => None,
        }
    }

    pub fn as_continuous(&self) -> Option<&ContinuousPolicy> {
        match self {
            Self::Continuous(c) => Some(c),
            Self::Discrete(_) => None,
        }
    }
}
