//! Fixed exogenous policies over an ordered discrete exposure domain.
use crate::{DataError, Result};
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
        }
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
