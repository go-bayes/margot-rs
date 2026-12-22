//! Pool inner validation rows with their baseline weights. Penalty selection uses squared error
//! for real responses and log loss for probabilities. Stacking uses weighted least squares
//! (one-hot, unscaled multiclass Brier loss for ordered probability vectors). Each active
//! candidate is refitted, including its penalty selection, on the complete training split.
use crate::{
    checkpoint::{label, ReportLabel},
    EngineError, ReportDetail, Result,
};
use margot_core::encoding::{digest, ordered_digest, ordered_sequence, seed};
use margot_data::{
    assign_nested_folds, check_probabilities, CohortIdentity, DataError, Partition, PredictionView,
    PreparedCohort, Role, ScoringView, TrainingView, TransitionKernel,
};
use margot_learners::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Algorithm {
    Mean,
    Ridge,
    Logistic,
    Multinomial,
    ProportionalOdds,
    Forest(ForestConfig),
    HistGbm(HistGbmConfig),
    Xbart(XbartConfig),
    Hal(HalConfig),
    Lasso { standardize: bool },
    ElasticNet { alpha: f64, standardize: bool },
}
impl Algorithm {
    pub(crate) fn is_categorical_only(self) -> bool {
        matches!(self, Self::Multinomial | Self::ProportionalOdds)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Ridge => "ridge",
            Self::Logistic => "logistic",
            Self::Multinomial => "multinomial",
            Self::ProportionalOdds => "proportional_odds",
            Self::Forest(_) => "forest",
            Self::HistGbm(_) => "hist_gbm",
            Self::Xbart(_) => "xbart",
            Self::Hal(_) => "hal",
            Self::Lasso { .. } => "lasso",
            Self::ElasticNet { .. } => "elastic_net",
        }
    }

    /// Relative scheduling cost for longest-processing-time-first dispatch in parallel
    /// ensemble pools. Higher values start first so fast models backfill the tail.
    pub(crate) fn scheduling_priority(self, kind: &ResponseKind) -> u8 {
        match self {
            // boosting grows a tree per class in each round.
            Self::HistGbm(_) if matches!(kind, ResponseKind::Categorical(_)) => 5,
            Self::Mean => 0,
            Self::Ridge | Self::Logistic | Self::Multinomial | Self::ProportionalOdds => 1,
            Self::Lasso { .. } | Self::ElasticNet { .. } => 2,
            Self::HistGbm(_) => 3,
            Self::Forest(_) => 4,
            Self::Xbart(_) => 5,
            Self::Hal(_) => 6,
        }
    }

    fn elastic(self) -> Option<WeightedElasticNetLearner> {
        match self {
            Self::Lasso { standardize } => Some(WeightedElasticNetLearner {
                alpha: 1.0,
                standardize,
            }),
            Self::ElasticNet { alpha, standardize } => {
                Some(WeightedElasticNetLearner { alpha, standardize })
            }
            _ => None,
        }
    }
    fn hal(self) -> Option<WeightedHalLearner> {
        match self {
            Self::Hal(config) => Some(WeightedHalLearner { config }),
            _ => None,
        }
    }

    fn bin_count(self) -> Option<usize> {
        match self {
            Self::Forest(c) => Some(c.max_bins),
            Self::HistGbm(c) => Some(c.max_bins),
            Self::Xbart(c) => Some(c.max_bins),
            _ => None,
        }
    }

    fn fit(self, r: FitRequest<'_>, bins: Option<&BinnedFeatures<'_>>) -> FitOutcome {
        match self {
            Self::Mean => WeightedMeanLearner.fit(r),
            Self::Forest(config) => {
                let learner = WeightedForestLearner { config };
                match bins {
                    Some(b) => learner.fit_binned(r, b),
                    None => learner.fit(r),
                }
            }
            Self::HistGbm(config) => {
                let learner = WeightedHistGbmLearner { config };
                match bins {
                    Some(b) => learner.fit_binned(r, b),
                    None => learner.fit(r),
                }
            }
            Self::Xbart(config) => {
                let learner = WeightedXbartLearner { config };
                match bins {
                    Some(b) => learner.fit_binned(r, b),
                    None => learner.fit(r),
                }
            }
            Self::Hal(config) => (WeightedHalLearner { config }).fit(r),
            Self::Ridge => WeightedRidgeLearner.fit(r),
            Self::Logistic => WeightedLogisticRidgeLearner.fit(r),
            Self::Multinomial => WeightedMultinomialRidgeLearner.fit(r),
            Self::ProportionalOdds => WeightedProportionalOddsLearner.fit(r),
            Self::ElasticNet { .. } | Self::Lasso { .. } => self.elastic().unwrap().fit(r),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub algorithm: Algorithm,
    #[serde(default)]
    pub controls: Controls,
    pub penalty_grid: Option<CvPenaltyGrid>,
}
impl Candidate {
    pub(crate) fn uses_penalty_cv(&self) -> bool {
        self.penalty_grid.is_some()
    }

    pub(crate) fn uses_auto_hal_path(&self) -> bool {
        self.penalty_grid.is_none()
            && matches!(self.algorithm, Algorithm::Hal(cfg) if cfg.n_lambda >= 2)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Combiner {
    NormalisedNnls,
    Simplex,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllZeroPolicy {
    #[default]
    Fail,
    BestValidationLoss,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum EnsembleCombination {
    SingleCandidateDirect { weights: Vec<f64> },
    BestValidationLoss { weights: Vec<f64> },
    Optimised(Combination),
    AllCandidatesFailed,
}
impl EnsembleCombination {
    pub fn weights(&self) -> &[f64] {
        match self {
            Self::SingleCandidateDirect { weights } | Self::BestValidationLoss { weights } => {
                weights
            }
            Self::Optimised(c) => &c.weights,
            Self::AllCandidatesFailed => &[],
        }
    }
    pub fn combiner_fallback(&self) -> bool {
        matches!(self, Self::Optimised(c) if c.combiner_fallback)
    }
}

/// Compact sorted map from participant ID to flat prediction vector, sharing one `Arc<[Box<str>]>`
/// ID slice across all candidates in a `LearningRecord` while serialising as a byte-identical JSON
/// object `{id: [v0, ...]}`. Cuts `Full`-detail in-memory RAM by >10× compared to `BTreeMap<String, Vec<f64>>`.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactPredictionMap {
    ids: Arc<[Box<str>]>,
    values: Vec<f64>,
    width: usize,
}

impl Default for CompactPredictionMap {
    fn default() -> Self {
        Self {
            ids: Arc::from([] as [Box<str>; 0]),
            values: Vec::new(),
            width: 0,
        }
    }
}

impl CompactPredictionMap {
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn clear(&mut self) {
        self.ids = Arc::from([] as [Box<str>; 0]);
        self.values.clear();
        self.values.shrink_to_fit();
        self.width = 0;
    }
    pub fn contains_key(&self, id: &str) -> bool {
        self.ids.binary_search_by(|k| k.as_ref().cmp(id)).is_ok()
    }
    pub fn get(&self, id: &str) -> Option<&[f64]> {
        let idx = self.ids.binary_search_by(|k| k.as_ref().cmp(id)).ok()?;
        let start = idx * self.width;
        Some(&self.values[start..start + self.width])
    }
    pub fn values(&self) -> impl Iterator<Item = &[f64]> {
        let width = self.width.max(1);
        let count = self.ids.len();
        (0..count).map(move |i| {
            if self.width == 0 {
                &self.values[0..0]
            } else {
                &self.values[i * width..(i + 1) * width]
            }
        })
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[f64])> {
        let width = self.width;
        self.ids.iter().enumerate().map(move |(i, id)| {
            let slice = if width == 0 {
                &self.values[0..0]
            } else {
                &self.values[i * width..(i + 1) * width]
            };
            (id.as_ref(), slice)
        })
    }
    fn from_shared(ids: Arc<[Box<str>]>, values: Vec<f64>, width: usize) -> Self {
        debug_assert_eq!(ids.len() * width, values.len());
        Self { ids, values, width }
    }
}

impl std::ops::Index<&str> for CompactPredictionMap {
    type Output = [f64];
    fn index(&self, id: &str) -> &Self::Output {
        self.get(id)
            .expect("participant id not found in predictions")
    }
}

impl std::ops::Index<&String> for CompactPredictionMap {
    type Output = [f64];
    fn index(&self, id: &String) -> &Self::Output {
        self.get(id.as_str())
            .expect("participant id not found in predictions")
    }
}

impl<'a> IntoIterator for &'a CompactPredictionMap {
    type Item = (&'a str, &'a [f64]);
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter().collect::<Vec<_>>().into_iter()
    }
}

impl Serialize for CompactPredictionMap {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.ids.len()))?;
        for (id, slice) in self.iter() {
            map.serialize_entry(id, slice)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for CompactPredictionMap {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CompactPredictionMap;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of participant ids to prediction arrays")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut entries: Vec<(Box<str>, Vec<f64>)> =
                    Vec::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((k, v)) = access.next_entry::<Box<str>, Vec<f64>>()? {
                    entries.push((k, v));
                }
                if entries.is_empty() {
                    return Ok(CompactPredictionMap::default());
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let width = entries[0].1.len();
                let mut ids = Vec::with_capacity(entries.len());
                let mut values = Vec::with_capacity(entries.len() * width);
                for (k, v) in entries {
                    if v.len() != width {
                        return Err(serde::de::Error::custom(
                            "inconsistent validation prediction width",
                        ));
                    }
                    ids.push(k);
                    values.extend_from_slice(&v);
                }
                Ok(CompactPredictionMap {
                    ids: Arc::from(ids),
                    values,
                    width,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// Compact sorted map from participant ID to fold index (`u16`), serialising as a byte-identical
/// JSON object `{id: fold}` while using ~40× less RAM than `BTreeMap<String, u16>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactFoldMap {
    ids: Arc<[Box<str>]>,
    folds: Vec<u16>,
}

impl Default for CompactFoldMap {
    fn default() -> Self {
        Self {
            ids: Arc::from([] as [Box<str>; 0]),
            folds: Vec::new(),
        }
    }
}

impl CompactFoldMap {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn clear(&mut self) {
        self.ids = Arc::from([] as [Box<str>; 0]);
        self.folds.clear();
        self.folds.shrink_to_fit();
    }
    pub fn contains_key(&self, id: &str) -> bool {
        self.ids.binary_search_by(|k| k.as_ref().cmp(id)).is_ok()
    }
    pub fn get(&self, id: &str) -> Option<&u16> {
        let idx = self.ids.binary_search_by(|k| k.as_ref().cmp(id)).ok()?;
        self.folds.get(idx)
    }
    pub fn values(&self) -> std::slice::Iter<'_, u16> {
        self.folds.iter()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &u16)> {
        self.ids
            .iter()
            .zip(&self.folds)
            .map(|(k, f)| (k.as_ref(), f))
    }
}

impl FromIterator<(String, u16)> for CompactFoldMap {
    fn from_iter<I: IntoIterator<Item = (String, u16)>>(iter: I) -> Self {
        let mut pairs: Vec<(Box<str>, u16)> = iter
            .into_iter()
            .map(|(k, f)| (k.into_boxed_str(), f))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ids = Vec::with_capacity(pairs.len());
        let mut folds = Vec::with_capacity(pairs.len());
        for (k, f) in pairs {
            ids.push(k);
            folds.push(f);
        }
        Self {
            ids: Arc::from(ids),
            folds,
        }
    }
}

impl std::ops::Index<&str> for CompactFoldMap {
    type Output = u16;
    fn index(&self, id: &str) -> &Self::Output {
        self.get(id).expect("participant id not found in fold map")
    }
}

impl std::ops::Index<&String> for CompactFoldMap {
    type Output = u16;
    fn index(&self, id: &String) -> &Self::Output {
        self.get(id.as_str())
            .expect("participant id not found in fold map")
    }
}

impl<'a> IntoIterator for &'a CompactFoldMap {
    type Item = (&'a str, &'a u16);
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter().collect::<Vec<_>>().into_iter()
    }
}

impl Serialize for CompactFoldMap {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.ids.len()))?;
        for (id, &fold) in self.iter() {
            map.serialize_entry(id, &fold)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for CompactFoldMap {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CompactFoldMap;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of participant ids to fold indices")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut pairs: Vec<(Box<str>, u16)> =
                    Vec::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((k, v)) = access.next_entry::<Box<str>, u16>()? {
                    pairs.push((k, v));
                }
                if pairs.is_empty() {
                    return Ok(CompactFoldMap::default());
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                let mut ids = Vec::with_capacity(pairs.len());
                let mut folds = Vec::with_capacity(pairs.len());
                for (k, f) in pairs {
                    ids.push(k);
                    folds.push(f);
                }
                Ok(CompactFoldMap {
                    ids: Arc::from(ids),
                    folds,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateRecord {
    #[serde(deserialize_with = "crate::checkpoint::compact_prediction_map")]
    pub validation_predictions: CompactPredictionMap,
    pub validation_loss: Option<f64>,
    #[serde(deserialize_with = "crate::checkpoint::fit_records")]
    pub fits: Vec<FitRecord>,
    pub tuning: Vec<PenaltySelection>,
    pub failure: Option<String>,
    pub weight: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitRecord {
    /// Deterministic fit diagnostics; phase timings are stored in the execution record.
    pub diagnostics: serde_json::Value,
    pub training_digest: String,
    /// Linear coefficients or the complete tree ensemble, including its aggregation rule.
    pub coefficient_digest: String,
    pub feature_schema: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raw_coefficients_overflowed: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PenaltySelection {
    pub context: String,
    #[serde(deserialize_with = "crate::checkpoint::compact_fold_map")]
    pub fold_membership: CompactFoldMap,
    /// Optional explicit grid or auto-ratio values corresponding 1-to-1 with `losses`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalties: Option<Vec<f64>>,
    /// Grid order. A failed penalty has infinite loss (JSON null), with its cause below.
    #[serde(deserialize_with = "penalty_losses")]
    pub losses: Vec<f64>,
    pub selected: Option<f64>,
    pub failed_penalties: Vec<FailedPenalty>,
}
pub(crate) fn penalty_losses<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Vec<f64>, D::Error> {
    Ok(Vec::<Option<f64>>::deserialize(de)?
        .into_iter()
        .map(|loss| loss.unwrap_or(f64::INFINITY))
        .collect())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailedPenalty {
    pub penalty: f64,
    pub fold: u16,
    pub cause: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearningRecord {
    pub task: String,
    /// The companion exposure task omitted when both policies use the identity map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_identity_exposure_law: Option<String>,
    pub response_kind: ResponseKind,
    pub library: Vec<Candidate>,
    pub combiner: Combiner,
    #[serde(deserialize_with = "crate::checkpoint::compact_fold_map")]
    pub inner_membership: CompactFoldMap,
    pub candidates: Vec<CandidateRecord>,
    pub combination: EnsembleCombination,
    #[serde(deserialize_with = "fallback_reason")]
    pub all_zero_fallback_reason: Option<ReportLabel>,
    #[serde(deserialize_with = "validation_metric")]
    pub validation_metric: ReportLabel,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DegradedExposureLaw {
    pub task: String,
    pub failed_candidates: Vec<String>,
    pub failure_reasons: Vec<String>,
    pub surviving_candidates: Vec<String>,
}

/// Flag unskipped exposure laws where candidate failures collapsed the ensemble to mean-only.
/// Legitimate selection of `mean` when non-mean candidates succeeded is not flagged.
fn degraded_laws_matching(
    learning: &[LearningRecord],
    predicate: impl Fn(&LearningRecord) -> bool,
) -> Vec<DegradedExposureLaw> {
    let mut degraded = Vec::new();
    for record in learning {
        if !predicate(record) {
            continue;
        }
        let mut failed_candidates = Vec::new();
        let mut failure_reasons = Vec::new();
        let mut surviving_candidates = Vec::new();
        let mut has_non_mean_failure = false;
        let mut has_non_mean_survivor = false;
        let mut has_mean_positive_weight = false;

        for (index, (candidate, score)) in record
            .library
            .iter()
            .zip(record.candidates.iter())
            .enumerate()
        {
            let label = format!("{index}/{}", candidate.algorithm.name());
            if let Some(reason) = &score.failure {
                failed_candidates.push(label);
                failure_reasons.push(reason.clone());
                if !matches!(candidate.algorithm, Algorithm::Mean) {
                    has_non_mean_failure = true;
                }
            } else {
                surviving_candidates.push(label);
                if matches!(candidate.algorithm, Algorithm::Mean) {
                    if score.weight > 0.0 {
                        has_mean_positive_weight = true;
                    }
                } else {
                    has_non_mean_survivor = true;
                }
            }
        }
        if has_non_mean_failure && !has_non_mean_survivor && has_mean_positive_weight {
            degraded.push(DegradedExposureLaw {
                task: record.task.clone(),
                failed_candidates,
                failure_reasons,
                surviving_candidates,
            });
        }
    }
    degraded
}

/// Classify exposure laws explicitly by task role (`.../g1` for 2-wave, `.../g/1` for 3+-wave)
/// rather than response type so non-exposure categorical models are never misclassified.
pub(crate) fn is_exposure_task(task: &str) -> bool {
    let mut parts = task.rsplit('/');
    let Some(last) = parts.next() else {
        return false;
    };
    if last.starts_with('g') && last.len() > 1 && last[1..].bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()) {
        return parts.next() == Some("g");
    }
    false
}

pub(crate) fn degraded_exposure_laws(learning: &[LearningRecord]) -> Vec<DegradedExposureLaw> {
    degraded_laws_matching(learning, |record| is_exposure_task(&record.task))
}

pub(crate) fn degraded_nuisance_laws(learning: &[LearningRecord]) -> Vec<DegradedExposureLaw> {
    degraded_laws_matching(learning, |record| !is_exposure_task(&record.task))
}

/// Identify shared pre-terminal observation tasks (`q1` for 2-wave, `q/1..q/(T-1)` for 3+-wave)
/// so multi-outcome batches can treat their degradation as a fatal shared-law failure.
pub(crate) fn is_shared_observation_task(task: &str, waves: usize) -> bool {
    if waves <= 1 {
        return false;
    }
    let mut parts = task.rsplit('/');
    let Some(last) = parts.next() else {
        return false;
    };
    let idx = if let Some(rest) = last.strip_prefix('q') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            rest.parse::<usize>().ok()
        } else {
            None
        }
    } else if !last.is_empty()
        && last.bytes().all(|b| b.is_ascii_digit())
        && parts.next() == Some("q")
    {
        last.parse::<usize>().ok()
    } else {
        None
    };
    idx.is_some_and(|k| (1..waves).contains(&k))
}

pub(crate) fn format_degraded_records(records: &[DegradedExposureLaw]) -> String {
    records
        .iter()
        .map(|d| {
            let failed: Vec<String> = d
                .failed_candidates
                .iter()
                .enumerate()
                .map(|(i, cand)| {
                    if let Some(reason) = d.failure_reasons.get(i) {
                        format!("{cand} ({reason})")
                    } else {
                        cand.clone()
                    }
                })
                .collect();
            let surviving = if d.surviving_candidates.is_empty() {
                "none".to_owned()
            } else {
                d.surviving_candidates.join(", ")
            };
            format!(
                "{} [failed: {}; surviving: {}]",
                d.task,
                failed.join(", "),
                surviving
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

pub(crate) fn failed_candidate_count(learning: &[LearningRecord]) -> usize {
    learning
        .iter()
        .map(|record| {
            record
                .candidates
                .iter()
                .filter(|c| c.failure.is_some())
                .count()
        })
        .sum()
}
pub(crate) fn validation_metric<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ReportLabel, D::Error> {
    label(
        &String::deserialize(de)?,
        &["weighted_squared_error", "weighted_brier_score"],
    )
}
pub(crate) fn fallback_reason<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<ReportLabel>, D::Error> {
    Option::<String>::deserialize(de)?
        .as_deref()
        .map(|value| label(value, &["normalised_nnls_all_zero_solution"]))
        .transpose()
}
pub struct Ensemble {
    models: Vec<(FittedModel, f64)>,
    kind: ResponseKind,
}

// Scoring only needs the current rows. Limit the predictor matrix live alongside a fit.
pub(crate) fn prediction_batches<'a>(
    view: &'a PredictionView<'a>,
    policy: Option<&'a TransitionKernel>,
) -> impl Iterator<Item = Result<DesignMatrix>> + 'a {
    prediction_batches_of(view, policy, 1024)
}

fn prediction_batches_of<'a>(
    view: &'a PredictionView<'a>,
    policy: Option<&'a TransitionKernel>,
    batch_size: usize,
) -> impl Iterator<Item = Result<DesignMatrix>> + 'a {
    (0..view.len()).step_by(batch_size).map(move |start| {
        let end = (start + batch_size).min(view.len());
        let rows = end - start;
        let mut values = Vec::with_capacity(rows * view.names().len());
        for i in start..end {
            match policy {
                Some(p) => view.push_shifted_into(i, p, &mut values)?,
                None => view
                    .push_features_into(i, &mut values)
                    .ok_or(DataError("missing prediction row"))?,
            }
        }
        Ok(DesignMatrix::new_scoring(
            view.names().to_vec(),
            rows,
            values,
        )?)
    })
}

fn response_width(kind: &ResponseKind) -> usize {
    match kind {
        ResponseKind::Categorical(domain) => domain.len(),
        _ => 1,
    }
}

fn check_prediction_count(len: usize, start: usize, rows: usize, width: usize) -> Result<()> {
    if rows.checked_mul(width).and_then(|n| start.checked_add(n)) != Some(len) {
        return Err(EngineError::Invalid(
            "prediction count differs from the scoring rows".into(),
        ));
    }
    Ok(())
}

fn append_predictions(
    model: &FittedModel,
    x: &DesignMatrix,
    width: usize,
    values: &mut Vec<f64>,
) -> Result<()> {
    let start = values.len();
    values.reserve(x.rows() * width);
    model.predict_positional_slices(PredictRequest { features: x }, |_, row| {
        if row.len() != width {
            return Err(Failure::InvalidResponse);
        }
        values.extend_from_slice(row);
        Ok(())
    })?;
    check_prediction_count(values.len(), start, x.rows(), width)
}

impl Ensemble {
    pub(crate) fn prediction_width(&self) -> usize {
        response_width(&self.kind)
    }

    pub fn predict(&self, x: &DesignMatrix) -> Result<Vec<Vec<f64>>> {
        Ok(self
            .predict_dense(x)?
            .chunks_exact(self.prediction_width())
            .map(<[f64]>::to_vec)
            .collect())
    }

    pub(crate) fn predict_dense(&self, x: &DesignMatrix) -> Result<Vec<f64>> {
        let width = self.prediction_width();
        let mut result = vec![0.0; width * x.rows()];
        if self.kind == ResponseKind::Real && self.models.len() > 1 {
            // Anchor real-valued convex combinations at the first candidate prediction so
            // large-origin responses (e.g., 1e12 + O(1)) avoid catastrophic cancellation.
            let mut anchor = vec![0.0; x.rows()];
            let mut delta = vec![0.0; x.rows()];
            let mut weight_sum = 0.0;
            for (idx, (model, weight)) in self.models.iter().enumerate() {
                weight_sum += *weight;
                let mut row_idx = 0usize;
                model.predict_positional_slices(PredictRequest { features: x }, |_, values| {
                    if values.len() != 1 || row_idx >= x.rows() {
                        return Err(Failure::InvalidResponse);
                    }
                    let v = values[0];
                    if idx == 0 {
                        anchor[row_idx] = v;
                    } else {
                        delta[row_idx] += weight * (v - anchor[row_idx]);
                    }
                    row_idx += 1;
                    Ok(())
                })?;
                if row_idx != x.rows() {
                    return Err(Failure::InvalidResponse.into());
                }
            }
            for i in 0..x.rows() {
                result[i] = if (weight_sum - 1.0).abs() <= 1e-12 {
                    anchor[i] + delta[i]
                } else {
                    weight_sum * anchor[i] + delta[i]
                };
            }
        } else {
            for (model, weight) in &self.models {
                let mut rows = result.chunks_exact_mut(width);
                model.predict_positional_slices(PredictRequest { features: x }, |_, values| {
                    if values.len() != width {
                        return Err(Failure::InvalidResponse);
                    }
                    let row = rows.next().ok_or(Failure::InvalidResponse)?;
                    for (out, &v) in row.iter_mut().zip(values) {
                        *out += weight * v;
                    }
                    Ok(())
                })?;
                if rows.len() != 0 {
                    return Err(Failure::InvalidResponse.into());
                }
            }
        }
        for row in result.chunks_exact(width) {
            match &self.kind {
                ResponseKind::Categorical(_) => check_probabilities(row)?,
                ResponseKind::Real if !row[0].is_finite() => {
                    return Err(Failure::NumericalFailure.into())
                }
                ResponseKind::Binary if !(0.0..=1.0).contains(&row[0]) => {
                    return Err(Failure::InvalidProbability.into())
                }
                _ => {}
            }
        }
        Ok(result)
    }
}
#[derive(Clone, Copy, Serialize)]
pub struct EnsembleSpec<'a> {
    pub kind: &'a ResponseKind,
    pub library: &'a [Candidate],
    pub combiner: Combiner,
    pub all_zero_policy: AllZeroPolicy,
    pub inner_folds: u16,
    pub root_seed: u64,
}
pub(crate) struct Views<'a, S = margot_data::Stage> {
    pub train: TrainingView<'a, S>,
    pub score: Option<ScoringView<'a, S>>,
}
pub(crate) type Prepare<'s, 'a, C = PreparedCohort> = dyn FnMut(&Partition<'a, C>, &str, bool) -> Result<Views<'a, <C as CohortIdentity>::Occasion>>
    + 's;

/// Fit an ordinary exposure, observation or terminal-outcome ensemble. Recursive targets
/// use the same split-and-refit routine with partition-specific target construction.
pub fn fit_ensemble(
    part: &Partition<'_>,
    role: Role,
    spec: EnsembleSpec<'_>,
    task: &str,
) -> Result<(Ensemble, LearningRecord)> {
    fit_ensemble_budgeted(
        part,
        role,
        spec,
        task,
        FitOptions {
            detail: ReportDetail::Full,
            threads: 1,
            outer_workers: 1,
            budget: None,
            cancel: None,
            recursive_targets: false,
        },
    )
}

/// Lock-free pool of spare thread tokens shared across active outer folds so
/// idle cores help during warm-up and tail phases without oversubscription.
#[derive(Debug)]
pub(crate) struct ThreadBudget {
    extra: AtomicIsize,
}

/// RAII guard lending blocked or idle worker thread tokens back to the shared `ThreadBudget`.
/// Uses signed `AtomicIsize` so reclaiming tokens on wakeup can never leak or inflate total
/// concurrency even if a borrower is still finishing a short job.
pub(crate) struct LentPermit<'a> {
    budget: &'a ThreadBudget,
    count: AtomicUsize,
}

impl LentPermit<'_> {
    fn add_one(&self) {
        self.count.fetch_add(1, Ordering::AcqRel);
        self.budget.release(1);
    }
}

impl Drop for LentPermit<'_> {
    fn drop(&mut self) {
        self.budget
            .extra
            .fetch_sub(*self.count.get_mut() as isize, Ordering::AcqRel);
    }
}

/// Tree fits borrow threads. Each goes back after its current tree when a lender needs it.
impl SpareThreads for ThreadBudget {
    fn reserve(&self, wanted: usize) -> usize {
        self.take(wanted)
    }
    fn needed_back(&self) -> bool {
        self.is_in_debt()
    }
    fn release(&self, count: usize) {
        ThreadBudget::release(self, count);
    }
}

impl ThreadBudget {
    pub(crate) fn new(extra: usize) -> Self {
        Self {
            extra: AtomicIsize::new(extra as isize),
        }
    }

    pub(crate) fn available(&self) -> usize {
        self.extra.load(Ordering::Acquire).max(0) as usize
    }

    pub(crate) fn is_in_debt(&self) -> bool {
        self.extra.load(Ordering::Acquire) < 0
    }

    pub(crate) fn release(&self, count: usize) {
        if count > 0 {
            self.extra.fetch_add(count as isize, Ordering::Release);
        }
    }

    pub(crate) fn lend(&self, count: usize) -> LentPermit<'_> {
        self.release(count);
        LentPermit {
            budget: self,
            count: AtomicUsize::new(count),
        }
    }

    pub(crate) fn lend_one(&self) -> LentPermit<'_> {
        self.lend(1)
    }

    /// Borrow up to `max` threads and return how many were free. The caller releases them.
    fn take(&self, max: usize) -> usize {
        let mut free = self.extra.load(Ordering::Acquire);
        loop {
            let taken = (free.max(0) as usize).min(max);
            if taken == 0 {
                return 0;
            }
            match self.extra.compare_exchange_weak(
                free,
                free - taken as isize,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return taken,
                Err(now) => free = now,
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct FitOptions {
    pub detail: ReportDetail,
    pub threads: usize,
    pub outer_workers: usize,
    pub budget: Option<Arc<ThreadBudget>>,
    pub cancel: Option<Arc<AtomicBool>>,
    pub recursive_targets: bool,
}

pub(crate) fn fit_ensemble_budgeted(
    part: &Partition<'_>,
    role: Role,
    spec: EnsembleSpec<'_>,
    task: &str,
    options: FitOptions,
) -> Result<(Ensemble, LearningRecord)> {
    fit_with(part, spec, task, task, options, &mut |p, _, score| {
        Ok(Views {
            train: p.training(role, None)?,
            score: score.then(|| p.score_rows(role, None)).transpose()?,
        })
    })
}
/// At the in-sample depth boundary, a single fixed regression has no learner
/// weight or penalty to select. Fit it directly to that split's training targets.
pub(crate) fn fit_fixed_target(
    view: &TrainingView<'_, usize>,
    spec: EnsembleSpec<'_>,
    task: &str,
    detail: ReportDetail,
    cancel: Option<&AtomicBool>,
) -> Result<(Ensemble, LearningRecord)> {
    let [candidate] = spec.library else {
        return Err(DataError("expected one fixed target learner").into());
    };
    if candidate.uses_penalty_cv() || candidate.uses_auto_hal_path() {
        return Err(DataError(
            "a fixed target learner cannot select a penalty (set hal n_lambda = 0 or omit penalty_grid)",
        )
        .into());
    }
    let matrix = DesignMatrix::from_view(view.predictors())?;
    let id = format!("{task}/candidate/0");
    let keep_audit = detail.keeps_audit();
    let mut request = FitRequest::from_training(&id, spec.kind, &matrix, view)?
        .with_controls(candidate.controls)
        .with_random_stream(seed(&(spec.root_seed, &id)))
        .with_training_diagnostics(keep_audit);
    if let Some(flag) = cancel {
        request = request.with_cancellation(flag);
    }
    let model = candidate.algorithm.fit(request, None).map_err(|e| {
        if e.failure == Failure::Cancelled {
            EngineError::Cancelled
        } else {
            EngineError::Invalid(format!("{}: {}", e.task_identity, e.failure))
        }
    })?;
    let mut out = CandidateRecord {
        weight: 1.0,
        ..Default::default()
    };
    if keep_audit {
        record(&model, &training_digest(request), &mut out);
    }
    Ok((
        Ensemble {
            models: vec![(model, 1.0)],
            kind: spec.kind.clone(),
        },
        LearningRecord {
            task: task.into(),
            skipped_identity_exposure_law: None,
            response_kind: spec.kind.clone(),
            library: spec.library.to_vec(),
            combiner: spec.combiner,
            inner_membership: CompactFoldMap::new(),
            candidates: vec![out],
            combination: EnsembleCombination::SingleCandidateDirect { weights: vec![1.0] },
            all_zero_fallback_reason: None,
            validation_metric: "weighted_squared_error",
        },
    ))
}
/// None means the observed class had zero mass. Its log loss disqualifies this penalty.
fn penalty_loss(kind: &ResponseKind, y: f64, p: &[f64]) -> Result<Option<f64>> {
    let value = match kind {
        ResponseKind::Real => (p[0] - y).powi(2),
        ResponseKind::Binary if (y == 1.0 && p[0] == 0.0) || (y == 0.0 && p[0] == 1.0) => {
            return Ok(None);
        }
        ResponseKind::Binary if y == 1.0 => -p[0].ln(),
        ResponseKind::Binary if y == 0.0 => -(-p[0]).ln_1p(),
        ResponseKind::Binary => return Err(Failure::InvalidResponse.into()),
        ResponseKind::Categorical(levels) => {
            let k = levels
                .iter()
                .position(|&v| f64::from(v) == y)
                .ok_or(Failure::InvalidResponse)?;
            if p[k] == 0.0 {
                return Ok(None);
            }
            -p[k].ln()
        }
    };
    if value.is_finite() {
        Ok(Some(value))
    } else {
        Err(EngineError::Invalid("nonfinite validation loss".into()))
    }
}
fn stacking_loss(kind: &ResponseKind, y: f64, p: &[f64]) -> f64 {
    match kind {
        ResponseKind::Categorical(domain) => p
            .iter()
            .zip(domain)
            .map(|(prob, &level)| (prob - f64::from(u8::from(f64::from(level) == y))).powi(2))
            .sum(),
        _ => (y - p[0]).powi(2),
    }
}
fn training_digest(r: FitRequest<'_>) -> String {
    let x = r.features();
    ordered_digest(&(
        r.response_kind(),
        x.names(),
        x.row_ids(),
        ordered_sequence((0..x.rows()).map(|i| x.row(i))),
        r.response(),
        r.case_weights(),
    ))
}
fn make_fit_record(model: &FittedModel, training_digest: &str) -> FitRecord {
    let mut diagnostics =
        serde_json::to_value(&model.diagnostics).expect("serialisable fit diagnostics");
    diagnostics
        .as_object_mut()
        .unwrap()
        .remove("elapsed_seconds");
    FitRecord {
        diagnostics,
        training_digest: training_digest.into(),
        coefficient_digest: match model.tree_parameters() {
            Some(trees) => ordered_digest(&trees),
            None => match model.hal_parameters() {
                Some(hal) => ordered_digest(&hal),
                None if model.raw_coefficients_overflowed() => {
                    match model.standardized_parameters() {
                        Some(stdz) => ordered_digest(&stdz),
                        None => digest(&model.coefficients()),
                    }
                }
                None => digest(&model.coefficients()),
            },
        },
        feature_schema: model.feature_schema().to_vec(),
        raw_coefficients_overflowed: model.raw_coefficients_overflowed(),
    }
}
fn record(model: &FittedModel, training_digest: &str, out: &mut CandidateRecord) {
    out.fits.push(make_fit_record(model, training_digest));
}
fn is_fatal_control_error(err: &EngineError) -> bool {
    matches!(
        err,
        EngineError::Checkpoint { .. }
            | EngineError::IncompatibleCheckpoint { .. }
            | EngineError::SharedLaw(_)
            | EngineError::Panic { .. }
            | EngineError::Cancelled
    )
}
struct CandidateFit<'s> {
    spec: EnsembleSpec<'s>,
    detail: ReportDetail,
    candidate: &'s Candidate,
    index: usize,
}
impl CandidateFit<'_> {
    fn controls<'a, C: CohortIdentity>(
        &self,
        split: &TrainingSplit<'_, 'a, C>,
        identity: &str,
        prepare: &mut Prepare<'_, 'a, C>,
        out: &mut CandidateRecord,
    ) -> Result<(Controls, Option<usize>, Option<Vec<f64>>)> {
        let cand = self.candidate;
        let kind = self.spec.kind;
        let mut controls = cand.controls;
        let mut selected_index = None;
        let mut selected_ratios = None;

        enum PenaltySpec<'g> {
            Explicit(&'g margot_learners::CvPenaltyGrid),
            AutoHalRatio { folds: u16, ratios: Vec<f64> },
        }

        let tuning_spec = if let Some(grid) = &cand.penalty_grid {
            if matches!(
                cand.algorithm,
                Algorithm::Forest(_) | Algorithm::HistGbm(_) | Algorithm::Xbart(_)
            ) {
                return Err(EngineError::Invalid("tree candidates use their configured split and leaf controls; a regression penalty grid is unsupported".into()));
            }
            grid.validate()?;
            Some(PenaltySpec::Explicit(grid))
        } else if split.recursive_targets && cand.uses_auto_hal_path() {
            let hal = cand.algorithm.hal().expect("HAL candidate");
            let ratios = hal
                .config
                .ratio_grid()
                .map_err(|e| EngineError::Invalid(format!("{identity}: {e}")))?;
            Some(PenaltySpec::AutoHalRatio {
                folds: self.spec.inner_folds,
                ratios,
            })
        } else {
            None
        };

        if let Some(tuning_spec) = tuning_spec {
            let (folds, values_slice, is_auto_ratio) = match &tuning_spec {
                PenaltySpec::Explicit(grid) => (grid.folds, grid.penalties.as_slice(), false),
                PenaltySpec::AutoHalRatio { folds, ratios } => (*folds, ratios.as_slice(), true),
            };
            let context = format!("{}/penalty/{folds}", split.context);
            let splits = assign_nested_folds(split.part, folds, self.spec.root_seed, &context)?;
            let mut scores = vec![0.0; values_slice.len()];
            let mut failed_penalties = Vec::new();
            let mut total = 0.0;
            // Normalisation uses a common scale across folds, including unequally sized risk sets.
            let scale = split.train.weights().iter().copied().fold(0.0, f64::max);
            for fold in 0..folds {
                let penalty_split = splits.partition(fold)?;
                let label = format!("{context}/{fold}");
                let views = prepare(&penalty_split, &label, true)?;
                let scoring = views.score.unwrap();
                let x = DesignMatrix::from_view(views.train.predictors())?;
                let fit_id = format!("{identity}/penalty/{fold}");
                let keep_audit = self.detail.keeps_audit();
                let mut r = FitRequest::from_training(&fit_id, kind, &x, &views.train)?
                    .with_controls(controls)
                    .with_random_stream(seed(&(self.spec.root_seed, &fit_id)))
                    .with_training_diagnostics(keep_audit);
                if let Some(flag) = split.cancel {
                    r = r.with_cancellation(flag);
                }
                let training_digest = if keep_audit {
                    training_digest(r)
                } else {
                    String::new()
                };
                let path: Vec<FitOutcome> = if is_auto_ratio {
                    cand.algorithm
                        .hal()
                        .expect("HAL candidate")
                        .auto_ratio_fits(r, values_slice)
                        .map_err(|e| {
                            if e.failure == Failure::Cancelled {
                                EngineError::Cancelled
                            } else {
                                EngineError::Invalid(format!("{}: {}", e.task_identity, e.failure))
                            }
                        })?
                        .collect()
                } else if let Some(elastic) = cand.algorithm.elastic() {
                    elastic
                        .penalty_fits(r, values_slice)
                        .map_err(|e| {
                            if e.failure == Failure::Cancelled {
                                EngineError::Cancelled
                            } else {
                                EngineError::Invalid(e.failure.to_string())
                            }
                        })?
                        .collect()
                } else if let Some(hal) = cand.algorithm.hal() {
                    hal.penalty_fits(r, values_slice)
                        .map_err(|e| {
                            if e.failure == Failure::Cancelled {
                                EngineError::Cancelled
                            } else {
                                EngineError::Invalid(e.failure.to_string())
                            }
                        })?
                        .collect()
                } else {
                    values_slice
                        .iter()
                        .map(|&penalty| {
                            cand.algorithm.fit(
                                r.with_controls(Controls {
                                    penalty,
                                    ..controls
                                }),
                                None,
                            )
                        })
                        .collect()
                };
                if path.len() != values_slice.len() {
                    return Err(EngineError::Invalid(format!(
                        "penalty path returned {} fits for {} penalties",
                        path.len(),
                        values_slice.len()
                    )));
                }
                drop(x);
                let width = response_width(kind);
                let mut fitted = Vec::with_capacity(path.len());
                let mut fold_failures = vec![None; path.len()];
                for (index, (sum, model)) in scores.iter_mut().zip(path).enumerate() {
                    let model = match model {
                        Ok(model) => model,
                        Err(e)
                            if matches!(
                                e.failure,
                                Failure::DidNotConverge
                                    | Failure::LineSearchStalled
                                    | Failure::NumericalFailure
                            ) =>
                        {
                            *sum = f64::INFINITY;
                            fold_failures[index] = Some(e.failure.to_string());
                            continue;
                        }
                        Err(e) if e.failure == Failure::Cancelled => {
                            return Err(EngineError::Cancelled);
                        }
                        Err(e) => {
                            return Err(EngineError::Invalid(format!(
                                "{}: {}",
                                e.task_identity, e.failure
                            )))
                        }
                    };
                    if keep_audit {
                        record(&model, &training_digest, out);
                    }
                    fitted.push((index, model));
                }
                let mut values = Vec::new();
                let mut start = 0;
                for batch in prediction_batches(scoring.predictors(), None) {
                    let valid = batch?;
                    let end = start + valid.rows();
                    for (index, model) in &fitted {
                        if fold_failures[*index].is_some() {
                            continue;
                        }
                        values.clear();
                        append_predictions(model, &valid, width, &mut values)?;
                        for ((&y, &w), p) in scoring.response()[start..end]
                            .iter()
                            .zip(&scoring.weights()[start..end])
                            .zip(values.chunks_exact(width))
                        {
                            let Some(loss) = penalty_loss(kind, y, p)? else {
                                scores[*index] = f64::INFINITY;
                                fold_failures[*index] =
                                    Some("zero predicted probability for observed class".into());
                                break;
                            };
                            scores[*index] += w / scale * loss;
                        }
                    }
                    start = end;
                }
                check_prediction_count(start, 0, scoring.predictors().len(), 1)?;
                for (&penalty, failure) in values_slice.iter().zip(fold_failures) {
                    if let Some(cause) = failure {
                        failed_penalties.push(FailedPenalty {
                            penalty,
                            fold,
                            cause,
                        });
                    }
                }
                total += scoring.weights().iter().map(|w| w / scale).sum::<f64>();
            }
            for s in &mut scores {
                *s /= total;
            }
            let best = scores
                .iter()
                .enumerate()
                .filter(|(_, loss)| loss.is_finite())
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i);
            let selected = best.map(|i| values_slice[i]);
            out.tuning.push(PenaltySelection {
                context,
                fold_membership: membership(&splits, self.detail),
                penalties: is_auto_ratio.then(|| values_slice.to_vec()),
                losses: scores,
                selected,
                failed_penalties,
            });
            selected_index = best;
            if is_auto_ratio {
                let PenaltySpec::AutoHalRatio { ratios, .. } = tuning_spec else {
                    unreachable!();
                };
                if best.is_none() {
                    return Err(EngineError::Invalid(
                        "no HAL lambda ratio has finite validation loss across all folds".into(),
                    ));
                }
                selected_ratios = Some(ratios);
            } else {
                controls.penalty = selected.ok_or_else(|| {
                    EngineError::Invalid(
                        "no penalty has finite validation loss across all folds".into(),
                    )
                })?;
            }
        }
        Ok((controls, selected_index, selected_ratios))
    }
}

/// Like `map_ordered`, but assigns each outer worker its fair share of `total_threads`
/// (summing to `total_threads`) and releases that full share into `tail_budget` as soon
/// as the worker drains the queue so remaining workers can burst onto idle cores.
pub(crate) fn map_ordered_with_worker_shares<J: Send, T: Send>(
    jobs: Vec<J>,
    total_threads: usize,
    tail_budget: &ThreadBudget,
    run: impl Fn(J, usize) -> T + Sync,
) -> Result<Vec<T>> {
    let workers = total_threads.min(jobs.len()).max(1);
    if workers <= 1 {
        let share = total_threads.max(1);
        return Ok(jobs.into_iter().map(|job| run(job, share)).collect());
    }
    struct ReleaseOnDrop<'a> {
        budget: &'a ThreadBudget,
        share: usize,
    }
    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            self.budget.release(self.share);
        }
    }
    let queue = Mutex::new(jobs.into_iter().enumerate().rev());
    let work = |worker_idx: usize| {
        let share = crate::pipeline::thread_budget(total_threads, workers, worker_idx);
        let _release = ReleaseOnDrop {
            budget: tail_budget,
            share,
        };
        let mut results = Vec::new();
        loop {
            let job = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((i, job)) = job else { break };
            results.push((i, run(job, share)));
        }
        results
    };
    let work_ref = &work;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for worker_idx in 1..workers {
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || work_ref(worker_idx))
                    .map_err(|e| {
                        EngineError::Invalid(format!("could not start fit worker: {e}"))
                    })?,
            );
        }
        let mut results = work(0);
        for handle in handles {
            match handle.join() {
                Ok(batch) => results.extend(batch),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        results.sort_unstable_by_key(|(i, _)| *i);
        Ok(results.into_iter().map(|(_, result)| result).collect())
    })
}

/// Like `map_ordered`, but the pool also borrows threads from `budget`. Whenever a worker takes
/// a job and others wait, it starts one more worker if a thread is free, so the pool grows as
/// threads fall idle elsewhere. A borrowed thread goes back when the queue is empty, or after
/// its current job when a lender needs it. The pool's own threads (`base_threads`, including
/// the caller) are lent to `budget` while they have no job.
pub(crate) fn map_ordered_budgeted<J: Send, T: Send>(
    jobs: Vec<J>,
    base_threads: usize,
    budget: Option<&ThreadBudget>,
    run: impl Fn(J) -> T + Sync,
) -> Result<Vec<T>> {
    let Some(budget) = budget else {
        return map_ordered(jobs, base_threads, run);
    };
    let own = base_threads.min(jobs.len()).max(1);
    let pool = Pool {
        queue: Mutex::new(Queue {
            jobs: jobs.into_iter().enumerate().rev(),
            starting: own,
        }),
        done: Mutex::new((Vec::new(), None)),
        budget,
        lent: budget.lend(base_threads.max(1) - own),
        run,
    };
    let started = thread::scope(|scope| {
        let started = (1..own).try_for_each(|_| pool.start(scope, false));
        if started.is_err() {
            // no result will be used, so leave nothing for the workers that did start.
            pool.lock_queue().jobs.by_ref().for_each(drop);
        }
        pool.work(scope, false);
        started
    });
    let (mut results, panic) = pool
        .done
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(payload) = panic {
        std::panic::resume_unwind(payload);
    }
    started.map_err(|e| EngineError::Invalid(format!("could not start fit worker: {e}")))?;
    results.sort_unstable_by_key(|(i, _)| *i);
    Ok(results.into_iter().map(|(_, result)| result).collect())
}

struct Queue<J> {
    jobs: std::iter::Rev<std::iter::Enumerate<std::vec::IntoIter<J>>>,
    // workers that have yet to look for their first job.
    starting: usize,
}

type Done<T> = (Vec<(usize, T)>, Option<Box<dyn std::any::Any + Send>>);

struct Pool<'a, J, T, F> {
    queue: Mutex<Queue<J>>,
    done: Mutex<Done<T>>,
    budget: &'a ThreadBudget,
    lent: LentPermit<'a>,
    run: F,
}

impl<J: Send, T: Send, F: Fn(J) -> T + Sync> Pool<'_, J, T, F> {
    fn start<'s>(
        &'s self,
        scope: &'s thread::Scope<'s, '_>,
        borrowed: bool,
    ) -> std::io::Result<()> {
        let work = move || self.work(scope, borrowed);
        let started = thread::Builder::new().spawn_scoped(scope, work);
        started.map(drop).inspect_err(|_| {
            self.lock_queue().starting -= 1;
            self.stop(borrowed);
        })
    }

    fn work<'s>(&'s self, scope: &'s thread::Scope<'s, '_>, borrowed: bool) {
        let mut first = true;
        loop {
            let mut queue = self.lock_queue();
            queue.starting -= usize::from(std::mem::take(&mut first));
            if borrowed && self.budget.is_in_debt() {
                break;
            }
            let Some((i, job)) = queue.jobs.next() else {
                break;
            };
            let grow = queue.jobs.len() > queue.starting && self.budget.take(1) == 1;
            queue.starting += usize::from(grow);
            drop(queue);
            if grow {
                // the workers already running can finish the queue without this one.
                let _ = self.start(scope, true);
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.run)(job)));
            let mut done = self
                .done
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match result {
                Ok(result) => done.0.push((i, result)),
                Err(payload) => {
                    done.1.get_or_insert(payload);
                    break;
                }
            }
        }
        self.stop(borrowed);
    }

    /// Hand this worker's thread to the rest of the run.
    fn stop(&self, borrowed: bool) {
        if borrowed {
            self.budget.release(1);
        } else {
            self.lent.add_one();
        }
    }

    fn lock_queue(&self) -> std::sync::MutexGuard<'_, Queue<J>> {
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

// Each worker takes another independent fit as soon as it finishes. The calling
// thread is one worker, including when the caller is itself an outer-fold worker.
pub(crate) fn map_ordered<J: Send, T: Send>(
    jobs: Vec<J>,
    threads: usize,
    run: impl Fn(J) -> T + Sync,
) -> Result<Vec<T>> {
    let workers = threads.min(jobs.len());
    if workers <= 1 {
        return Ok(jobs.into_iter().map(run).collect());
    }
    let queue = Mutex::new(jobs.into_iter().enumerate().rev());
    let work = || {
        let mut results = Vec::new();
        loop {
            let job = queue.lock().unwrap().next();
            let Some((i, job)) = job else { break };
            results.push((i, run(job)));
        }
        results
    };
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for _ in 1..workers {
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, work)
                    .map_err(|e| {
                        EngineError::Invalid(format!("could not start fit worker: {e}"))
                    })?,
            );
        }
        let mut results = work();
        for handle in handles {
            match handle.join() {
                Ok(batch) => results.extend(batch),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        results.sort_unstable_by_key(|(i, _)| *i);
        Ok(results.into_iter().map(|(_, result)| result).collect())
    })
}

struct FitInputs<'s> {
    request: FitRequest<'s>,
    digest: String,
    counts: Vec<usize>,
    bins: OnceLock<Option<BinnedFeatures<'s>>>,
}

impl FitInputs<'_> {
    fn bins(&self, algorithm: Algorithm) -> Option<&BinnedFeatures<'_>> {
        if self.counts.len() < 2 || algorithm.bin_count().is_none() {
            return None;
        }
        // A refit may select only non-tree candidates. Allocate the layouts on the
        // first tree fit, falling back to individual fits if their combined size is too large.
        self.bins
            .get_or_init(|| BinnedFeatures::with_bin_counts(&self.request, &self.counts).ok())
            .as_ref()
    }
}

struct TrainingSplit<'s, 'a, C: CohortIdentity> {
    part: &'s Partition<'a, C>,
    train: &'s TrainingView<'a, C::Occasion>,
    task: &'s str,
    context: &'s str,
    matrix: &'s OnceLock<std::result::Result<DesignMatrix, Failure>>,
    spec: EnsembleSpec<'s>,
    detail: ReportDetail,
    cancel: Option<&'s AtomicBool>,
    budget: Option<&'s ThreadBudget>,
    recursive_targets: bool,
    inputs: OnceLock<std::result::Result<FitInputs<'s>, Failure>>,
}

impl<'s, 'a, C: CohortIdentity> TrainingSplit<'s, 'a, C> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        part: &'s Partition<'a, C>,
        train: &'s TrainingView<'a, C::Occasion>,
        matrix: &'s OnceLock<std::result::Result<DesignMatrix, Failure>>,
        spec: EnsembleSpec<'s>,
        detail: ReportDetail,
        task: &'s str,
        context: &'s str,
        cancel: Option<&'s AtomicBool>,
        budget: Option<&'s ThreadBudget>,
        recursive_targets: bool,
    ) -> Self {
        Self {
            part,
            train,
            task,
            context,
            matrix,
            spec,
            detail,
            cancel,
            budget,
            recursive_targets,
            inputs: OnceLock::new(),
        }
    }

    fn inputs(&self) -> std::result::Result<&FitInputs<'s>, Failure> {
        // Recursive penalty fits finish before the parent design and bin layouts are needed.
        self.inputs
            .get_or_init(|| {
                let x = self
                    .matrix
                    .get_or_init(|| DesignMatrix::from_view(self.train.predictors()))
                    .as_ref()
                    .map_err(Clone::clone)?;

                let keep_audit = self.detail.keeps_audit();
                let mut request =
                    FitRequest::from_training(self.task, self.spec.kind, x, self.train)?
                        .with_training_diagnostics(keep_audit);
                if let Some(flag) = self.cancel {
                    request = request.with_cancellation(flag);
                }
                if let Some(budget) = self.budget {
                    request = request.with_spare_threads(budget);
                }
                let counts: Vec<_> = self
                    .spec
                    .library
                    .iter()
                    .filter_map(|c| c.algorithm.bin_count())
                    .filter(|k| (2..=256).contains(k))
                    .collect();
                Ok(FitInputs {
                    request,
                    digest: if keep_audit {
                        training_digest(request)
                    } else {
                        String::new()
                    },
                    counts,
                    bins: OnceLock::new(),
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn fits<'b, T: Send>(
        &'b self,
        jobs: &mut [(&CandidateFit<'_>, &mut CandidateRecord)],
        prepare: &mut Prepare<'_, 'a, C>,
        threads: usize,
        budget: Option<&ThreadBudget>,
        finish: impl Fn(FittedModel, &'b str) -> Result<T> + Sync,
    ) -> Result<Vec<FitResult<T>>> {
        // Tuning may recursively prepare and record shared stage-one targets. Keep
        // those requests in candidate order before dispatching the independent fits.
        let mut prepared = Vec::with_capacity(jobs.len());
        for (orig_pos, (candidate, out)) in jobs.iter_mut().enumerate() {
            let identity = format!("{}/candidate/{}", self.task, candidate.index);
            let controls = match candidate.controls(self, &identity, prepare, out) {
                Err(e) if is_fatal_control_error(&e) => return Err(e),
                result => result,
            };
            prepared.push((orig_pos, *candidate, identity, controls));
        }
        let n_jobs = prepared.len();
        // Longest-processing-time-first: `map_ordered_budgeted` pops from the back (`.rev()`),
        // so ascending priority launches heavier learners first while fast models backfill tails.
        prepared.sort_by_key(|&(orig_pos, candidate, _, _)| {
            (
                candidate
                    .candidate
                    .algorithm
                    .scheduling_priority(self.spec.kind),
                orig_pos,
            )
        });
        let raw_results = map_ordered_budgeted(
            prepared,
            threads,
            budget,
            |(orig_pos, candidate, identity, controls)| match controls {
                Err(err) => (
                    orig_pos,
                    FitResult {
                        extra_fits: Vec::new(),
                        tuning: None,
                        outcome: Err(err),
                    },
                ),
                Ok((controls, selected_grid_idx, selected_ratios)) => {
                    if !self.recursive_targets && candidate.candidate.uses_auto_hal_path() {
                        let hal = candidate.candidate.algorithm.hal().expect("HAL candidate");
                        let auto = fit_auto_hal_nested(self, candidate, &identity, hal, budget);
                        let outcome = auto.result.and_then(|model| {
                            let inputs = self.inputs()?;
                            finish(model, &inputs.digest)
                        });
                        return (
                            orig_pos,
                            FitResult {
                                extra_fits: auto.fit_recs,
                                tuning: auto.tuning,
                                outcome,
                            },
                        );
                    }
                    let outcome = (|| -> Result<T> {
                        let inputs = self.inputs()?;
                        let r = inputs
                            .request
                            .with_task_identity(&identity)
                            .with_controls(controls)
                            .with_random_stream(seed(&(candidate.spec.root_seed, &identity)));
                        let algorithm = candidate.candidate.algorithm;
                        let outcome = if let Some(hal) = algorithm.hal() {
                            if let (Some(ratios), Some(idx)) =
                                (selected_ratios.as_deref(), selected_grid_idx)
                            {
                                hal.fit_to_ratio_index(r, ratios, idx)
                            } else if let (Some(grid), Some(idx)) =
                                (&candidate.candidate.penalty_grid, selected_grid_idx)
                            {
                                hal.fit_to_penalty_index(r, &grid.penalties, idx)
                            } else {
                                algorithm.fit(r, None)
                            }
                        } else {
                            algorithm.fit(r, inputs.bins(algorithm))
                        };
                        let model = outcome.map_err(|e| {
                            if e.failure == Failure::Cancelled {
                                EngineError::Cancelled
                            } else {
                                EngineError::Invalid(format!("{}: {}", e.task_identity, e.failure))
                            }
                        })?;
                        finish(model, &inputs.digest)
                    })();
                    (
                        orig_pos,
                        FitResult {
                            extra_fits: Vec::new(),
                            tuning: None,
                            outcome,
                        },
                    )
                }
            },
        )?;
        let mut ordered: Vec<Option<FitResult<T>>> = (0..n_jobs).map(|_| None).collect();
        for (orig_pos, res) in raw_results {
            ordered[orig_pos] = Some(res);
        }
        Ok(ordered
            .into_iter()
            .map(|res| res.expect("matching candidate fit result"))
            .collect())
    }
}

fn membership<C: CohortIdentity>(
    splits: &margot_data::FoldAssignment<'_, C>,
    detail: ReportDetail,
) -> CompactFoldMap {
    if detail.is_full() {
        splits.membership().map(|(id, f)| (id.into(), f)).collect()
    } else {
        CompactFoldMap::new()
    }
}

struct ValidationRow<'a> {
    id: &'a str,
    response: f64,
    weight: f64,
    offset: usize,
}

struct Validation<'a> {
    width: usize,
    rows: Vec<ValidationRow<'a>>,
    // Each candidate appends complete scoring folds. A failed candidate retains its prefix.
    predictions: Vec<Vec<f64>>,
}

impl Validation<'_> {
    fn finish(
        &self,
        mut records: Vec<CandidateRecord>,
        detail: ReportDetail,
    ) -> Vec<CandidateRecord> {
        if detail.is_full() && !self.rows.is_empty() {
            // self.rows is already sorted by participant id; share one Arc<[Box<str>]>
            // across all full-coverage candidates to eliminate per-candidate String clones.
            let full_ids: Arc<[Box<str>]> = self
                .rows
                .iter()
                .map(|r| Box::<str>::from(r.id))
                .collect::<Vec<_>>()
                .into();
            let full_len = self.rows.len() * self.width;
            for (record, values) in records.iter_mut().zip(&self.predictions) {
                if values.is_empty() {
                    continue;
                }
                if values.len() == full_len {
                    let mut packed = Vec::with_capacity(full_len);
                    for row in &self.rows {
                        packed.extend_from_slice(&values[row.offset..row.offset + self.width]);
                    }
                    record.validation_predictions = CompactPredictionMap::from_shared(
                        Arc::clone(&full_ids),
                        packed,
                        self.width,
                    );
                } else {
                    let mut sub_ids = Vec::new();
                    let mut packed = Vec::new();
                    for row in &self.rows {
                        if let Some(p) = values.get(row.offset..row.offset + self.width) {
                            sub_ids.push(Box::<str>::from(row.id));
                            packed.extend_from_slice(p);
                        }
                    }
                    record.validation_predictions =
                        CompactPredictionMap::from_shared(Arc::from(sub_ids), packed, self.width);
                }
            }
        }
        records
    }
}

fn select_combination(
    spec: EnsembleSpec<'_>,
    eligible: &[usize],
    records: &[CandidateRecord],
    validation: &Validation<'_>,
) -> std::result::Result<EnsembleCombination, Failure> {
    if eligible.len() == 1 {
        return Ok(EnsembleCombination::SingleCandidateDirect { weights: vec![1.0] });
    }
    let n = validation.rows.len() * validation.width;
    let mut values = Vec::with_capacity(n * eligible.len());
    let mut response = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for row in &validation.rows {
        for k in 0..validation.width {
            values.extend(
                eligible
                    .iter()
                    .map(|&j| validation.predictions[j][row.offset + k]),
            );
            response.push(match spec.kind {
                ResponseKind::Categorical(domain) => {
                    f64::from(u8::from(f64::from(domain[k]) == row.response))
                }
                _ => row.response,
            });
            weights.push(row.weight);
        }
    }
    let result = match spec.combiner {
        Combiner::NormalisedNnls => {
            NormalisedNnlsCombiner.fit_dense(&values, eligible.len(), &response, &weights)
        }
        Combiner::Simplex => {
            SimplexCombiner.fit_dense(&values, eligible.len(), &response, &weights)
        }
    };
    match result {
        Ok(c) => Ok(EnsembleCombination::Optimised(c)),
        Err(Failure::AllZeroSolution)
            if spec.all_zero_policy == AllZeroPolicy::BestValidationLoss =>
        {
            let (best, _) = eligible
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    records[**a]
                        .validation_loss
                        .unwrap()
                        .total_cmp(&records[**b].validation_loss.unwrap())
                })
                .expect("nonempty eligible library");
            let mut weights = vec![0.0; eligible.len()];
            weights[best] = 1.0;
            Ok(EnsembleCombination::BestValidationLoss { weights })
        }
        Err(e) => Err(e),
    }
}

struct FitResult<T> {
    extra_fits: Vec<FitRecord>,
    tuning: Option<PenaltySelection>,
    outcome: Result<T>,
}

struct AutoHalOutcome {
    fit_recs: Vec<FitRecord>,
    tuning: Option<PenaltySelection>,
    result: Result<FittedModel>,
}

/// Strictly nested cluster-disjoint ratio-path CV inside a single `TrainingSplit` for
/// observed-response tasks (`g`, `q`, terminal `m`). Earlier-stage recursive targets use
/// `CandidateFit::controls` so downstream targets are rebuilt inside each ratio split.
fn fit_auto_hal_nested<C: CohortIdentity>(
    training: &TrainingSplit<'_, '_, C>,
    candidate: &CandidateFit<'_>,
    identity: &str,
    hal: WeightedHalLearner,
    budget: Option<&ThreadBudget>,
) -> AutoHalOutcome {
    let keep_audit = training.detail.keeps_audit();
    let ratios = match hal.config.ratio_grid() {
        Ok(ratios) => ratios,
        Err(e) => {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(EngineError::Invalid(format!("{identity}: {e}"))),
            };
        }
    };
    let inputs = match training.inputs() {
        Ok(inputs) => inputs,
        Err(err) => {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(err.into()),
            };
        }
    };
    let sub_folds = training.spec.inner_folds;
    let ratio_context = format!("{}/hal_ratio/{sub_folds}", training.context);
    let splits = match assign_nested_folds(
        training.part,
        sub_folds,
        training.spec.root_seed,
        &ratio_context,
    ) {
        Ok(splits) => splits,
        Err(e) => {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(e.into()),
            };
        }
    };
    let x_full = inputs.request.features();
    let w_full = inputs.request.case_weights();
    let fold_by_pid: std::collections::HashMap<&str, u16> = splits.membership().collect();
    let predictors = training.train.predictors();
    let mut row_fold = Vec::with_capacity(x_full.rows());
    for i in 0..x_full.rows() {
        let Some(pid) = predictors.participant_id(i) else {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(DataError("missing training row participant id").into()),
            };
        };
        let Some(&fold) = fold_by_pid.get(pid) else {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(DataError("training participant absent from nested HAL split").into()),
            };
        };
        row_fold.push(fold);
    }
    let scale = w_full.iter().copied().fold(0.0, f64::max);
    let kind = training.spec.kind;
    let width = response_width(kind);
    let k = ratios.len();

    enum SubFoldRes {
        Ok {
            fit_recs: Vec<FitRecord>,
            fold_scores: Vec<f64>,
            failed: Vec<FailedPenalty>,
            weight_sum: f64,
        },
        Err(EngineError),
    }

    let fold_results = match map_ordered_budgeted(
        (0..sub_folds).collect::<Vec<_>>(),
        1,
        budget,
        |sub_fold| -> SubFoldRes {
            if training
                .cancel
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return SubFoldRes::Err(EngineError::Cancelled);
            }
            let mut tr_rows = Vec::with_capacity(x_full.rows());
            let mut va_rows = Vec::new();
            for (i, &f) in row_fold.iter().enumerate() {
                if f == sub_fold {
                    va_rows.push(i);
                } else {
                    tr_rows.push(i);
                }
            }
            if tr_rows.is_empty() {
                return SubFoldRes::Err(EngineError::Invalid(format!(
                    "{identity}/hal_ratio/{sub_fold}: empty nested training fold"
                )));
            }
            let tr_split = match inputs.request.subset_rows(&tr_rows, !keep_audit) {
                Ok(s) => s,
                Err(e) => return SubFoldRes::Err(e.into()),
            };
            let sub_id = format!("{identity}/hal_ratio/{sub_fold}");
            let sub_req = tr_split
                .request(&sub_id)
                .with_controls(candidate.candidate.controls)
                .with_random_stream(seed(&(candidate.spec.root_seed, &sub_id)));
            let sub_digest = if keep_audit {
                training_digest(sub_req)
            } else {
                String::new()
            };
            let path: Vec<FitOutcome> = match hal.auto_ratio_fits(sub_req, &ratios) {
                Ok(iter) => iter.collect(),
                Err(e) if e.failure == Failure::Cancelled => {
                    return SubFoldRes::Err(EngineError::Cancelled);
                }
                Err(e) => {
                    return SubFoldRes::Err(EngineError::Invalid(format!(
                        "{}: {}",
                        e.task_identity, e.failure
                    )));
                }
            };
            if path.len() != k {
                return SubFoldRes::Err(EngineError::Invalid(format!(
                    "HAL ratio path returned {} fits for {k} ratios",
                    path.len()
                )));
            }
            drop(tr_split);
            let mut fit_recs = Vec::new();
            let mut fitted = Vec::with_capacity(k);
            let mut fold_scores = vec![0.0; k];
            let mut failed = Vec::new();
            for (j, outcome) in path.into_iter().enumerate() {
                match outcome {
                    Ok(model) => {
                        if keep_audit {
                            fit_recs.push(make_fit_record(&model, &sub_digest));
                        }
                        fitted.push((j, model));
                    }
                    Err(e)
                        if matches!(
                            e.failure,
                            Failure::DidNotConverge
                                | Failure::LineSearchStalled
                                | Failure::NumericalFailure
                        ) =>
                    {
                        fold_scores[j] = f64::INFINITY;
                        failed.push(FailedPenalty {
                            penalty: ratios[j],
                            fold: sub_fold,
                            cause: e.failure.to_string(),
                        });
                    }
                    Err(e) if e.failure == Failure::Cancelled => {
                        return SubFoldRes::Err(EngineError::Cancelled);
                    }
                    Err(e) => {
                        return SubFoldRes::Err(EngineError::Invalid(format!(
                            "{}: {}",
                            e.task_identity, e.failure
                        )));
                    }
                }
            }
            let mut weight_sum = 0.0;
            if !va_rows.is_empty() && scale > 0.0 {
                let va_split = match inputs.request.subset_rows(&va_rows, true) {
                    Ok(s) => s,
                    Err(e) => return SubFoldRes::Err(e.into()),
                };
                let x_va = va_split.features();
                let y_va = va_split.response();
                let w_va = va_split.case_weights();
                weight_sum = w_va.iter().map(|&w| w / scale).sum();
                for (j, model) in &fitted {
                    let mut loss_sum = 0.0;
                    let mut zero_prob = false;
                    let mut bad_loss: Option<EngineError> = None;
                    let mut scored = 0usize;
                    let pred_res = model.predict_positional_slices(
                        PredictRequest { features: x_va },
                        |i, p| {
                            if p.len() != width {
                                return Err(Failure::InvalidResponse);
                            }
                            scored += 1;
                            if zero_prob || bad_loss.is_some() {
                                return Ok(());
                            }
                            match penalty_loss(kind, y_va[i], p) {
                                Ok(Some(loss)) => loss_sum += (w_va[i] / scale) * loss,
                                Ok(None) => zero_prob = true,
                                Err(e) => bad_loss = Some(e),
                            }
                            Ok(())
                        },
                    );
                    if let Err(e) = pred_res {
                        fold_scores[*j] = f64::INFINITY;
                        failed.push(FailedPenalty {
                            penalty: ratios[*j],
                            fold: sub_fold,
                            cause: e.to_string(),
                        });
                        continue;
                    }
                    if let Err(e) = check_prediction_count(scored, 0, va_rows.len(), 1) {
                        return SubFoldRes::Err(e);
                    }
                    if let Some(e) = bad_loss {
                        if is_fatal_control_error(&e) {
                            return SubFoldRes::Err(e);
                        }
                        fold_scores[*j] = f64::INFINITY;
                        failed.push(FailedPenalty {
                            penalty: ratios[*j],
                            fold: sub_fold,
                            cause: e.to_string(),
                        });
                    } else if zero_prob {
                        fold_scores[*j] = f64::INFINITY;
                        failed.push(FailedPenalty {
                            penalty: ratios[*j],
                            fold: sub_fold,
                            cause: "zero predicted probability for observed class".into(),
                        });
                    } else if loss_sum.is_finite() {
                        fold_scores[*j] = loss_sum;
                    } else {
                        fold_scores[*j] = f64::INFINITY;
                        failed.push(FailedPenalty {
                            penalty: ratios[*j],
                            fold: sub_fold,
                            cause: "nonfinite validation loss".into(),
                        });
                    }
                }
            }
            SubFoldRes::Ok {
                fit_recs,
                fold_scores,
                failed,
                weight_sum,
            }
        },
    ) {
        Ok(res) => res,
        Err(e) => {
            return AutoHalOutcome {
                fit_recs: Vec::new(),
                tuning: None,
                result: Err(e),
            };
        }
    };

    let mut fit_recs = Vec::new();
    let mut scores: Vec<f64> = vec![0.0; k];
    let mut failed_penalties = Vec::new();
    let mut total = 0.0;
    for res in fold_results {
        match res {
            SubFoldRes::Ok {
                fit_recs: recs,
                fold_scores,
                failed,
                weight_sum,
            } => {
                fit_recs.extend(recs);
                for (acc, s) in scores.iter_mut().zip(fold_scores) {
                    if acc.is_finite() && s.is_finite() {
                        *acc += s;
                    } else {
                        *acc = f64::INFINITY;
                    }
                }
                failed_penalties.extend(failed);
                total += weight_sum;
            }
            SubFoldRes::Err(e) => {
                return AutoHalOutcome {
                    fit_recs,
                    tuning: None,
                    result: Err(e),
                };
            }
        }
    }
    if total > 0.0 {
        for s in &mut scores {
            if s.is_finite() {
                *s /= total;
            }
        }
    } else {
        scores.fill(f64::INFINITY);
    }
    let best_idx = scores
        .iter()
        .enumerate()
        .filter(|(_, loss)| loss.is_finite())
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    let tuning = PenaltySelection {
        context: ratio_context,
        fold_membership: membership(&splits, training.detail),
        penalties: Some(ratios.clone()),
        losses: scores,
        selected: best_idx.map(|i| ratios[i]),
        failed_penalties,
    };
    let Some(best) = best_idx else {
        return AutoHalOutcome {
            fit_recs,
            tuning: Some(tuning),
            result: Err(EngineError::Invalid(
                "no HAL lambda ratio has finite validation loss across all folds".into(),
            )),
        };
    };
    let r = inputs
        .request
        .with_task_identity(identity)
        .with_controls(candidate.candidate.controls)
        .with_random_stream(seed(&(candidate.spec.root_seed, identity)));
    let model = match hal.fit_to_ratio_index(r, &ratios, best) {
        Ok(model) => model,
        Err(e) if e.failure == Failure::Cancelled => {
            return AutoHalOutcome {
                fit_recs,
                tuning: Some(tuning),
                result: Err(EngineError::Cancelled),
            };
        }
        Err(e) => {
            return AutoHalOutcome {
                fit_recs,
                tuning: Some(tuning),
                result: Err(EngineError::Invalid(format!(
                    "{}: {}",
                    e.task_identity, e.failure
                ))),
            };
        }
    };
    AutoHalOutcome {
        fit_recs,
        tuning: Some(tuning),
        result: Ok(model),
    }
}

pub(crate) fn fit_with<'a, C: CohortIdentity>(
    part: &Partition<'a, C>,
    spec: EnsembleSpec<'_>,
    split_context: &str,
    task: &str,
    options: FitOptions,
    prepare: &mut Prepare<'_, 'a, C>,
) -> Result<(Ensemble, LearningRecord)> {
    let FitOptions {
        detail,
        threads,
        outer_workers,
        budget,
        cancel,
        recursive_targets,
    } = options;
    let outer_workers = outer_workers.max(1) as u64;
    let cancel_ref = cancel.as_deref();
    let splits = assign_nested_folds(part, spec.inner_folds, spec.root_seed, split_context)?;
    let candidates: Vec<_> = spec
        .library
        .iter()
        .enumerate()
        .map(|(index, candidate)| CandidateFit {
            spec,
            detail,
            candidate,
            index,
        })
        .collect();
    let mut records: Vec<_> = candidates
        .iter()
        .map(|_| CandidateRecord::default())
        .collect();
    let width = response_width(spec.kind);
    let mut validation = Validation {
        width,
        rows: Vec::new(),
        predictions: vec![Vec::new(); candidates.len()],
    };
    let keep_audit = detail.keeps_audit();
    let can_flatten_inner = spec.inner_folds > 1
        && !candidates.iter().any(|c| {
            c.candidate.uses_penalty_cv() || (recursive_targets && c.candidate.uses_auto_hal_path())
        })
        && (threads > 1 || budget.as_deref().is_some_and(|b| b.available() > 0));
    if can_flatten_inner {
        // Prepare inner folds in memory-bounded chunks (<= 256 MiB ordinarily, or <= 128 MiB
        // for paired 2n continuous exposure stacks), dispatching all (chunk_fold × active_candidate)
        // fits + held-out scoring in one work-stealing pool. Results are replayed in exact
        // (fold, candidate) order with identical error, audit, and prediction semantics to the serial path.
        const MAX_FLATTENED_INNER_BYTES: u64 = 256 * 1024 * 1024;
        const MAX_FLATTENED_PAIRED_INNER_BYTES: u64 = 128 * 1024 * 1024;
        struct PreparedInner<'a, C: CohortIdentity> {
            split: Partition<'a, C>,
            label: String,
            child_context: String,
            train: TrainingView<'a, C::Occasion>,
            scoring: ScoringView<'a, C::Occasion>,
            matrix: OnceLock<std::result::Result<DesignMatrix, Failure>>,
        }
        enum FlatOutcome {
            Ok {
                fit_recs: Vec<FitRecord>,
                tuning: Option<PenaltySelection>,
                preds: Vec<f64>,
            },
            CandidateErr {
                fit_recs: Vec<FitRecord>,
                tuning: Option<PenaltySelection>,
                err: EngineError,
            },
            TaskErr(EngineError),
        }
        let flush_chunk = |prepared_folds: &mut Vec<PreparedInner<'a, C>>,
                           records: &mut [CandidateRecord],
                           validation: &mut Validation<'a>|
         -> Result<()> {
            if prepared_folds.is_empty() {
                return Ok(());
            }
            let trainings: Vec<TrainingSplit<'_, 'a, C>> = prepared_folds
                .iter()
                .map(|pf| {
                    TrainingSplit::new(
                        &pf.split,
                        &pf.train,
                        &pf.matrix,
                        spec,
                        detail,
                        &pf.label,
                        &pf.child_context,
                        cancel_ref,
                        budget.as_deref(),
                        false,
                    )
                })
                .collect();
            let active_candidates: Vec<usize> = records
                .iter()
                .enumerate()
                .filter_map(|(i, r)| r.failure.is_none().then_some(i))
                .collect();
            if active_candidates.is_empty() {
                prepared_folds.clear();
                return Ok(());
            }
            let n_cands = active_candidates.len();
            let mut flat_jobs = Vec::with_capacity(prepared_folds.len() * n_cands);
            for fold_idx in 0..prepared_folds.len() {
                for (cand_pos, &cand_idx) in active_candidates.iter().enumerate() {
                    flat_jobs.push((fold_idx, cand_pos, cand_idx));
                }
            }
            // Longest-processing-time-first: `map_ordered_budgeted` pops from the back (`.rev()`),
            // so ascending priority launches heavier candidates across all chunk folds first
            // while fast GLMs/Mean backfill the tail. Replay below restores exact `(fold, cand)` order.
            flat_jobs.sort_by_key(|&(fold_idx, cand_pos, cand_idx)| {
                (
                    candidates[cand_idx]
                        .candidate
                        .algorithm
                        .scheduling_priority(spec.kind),
                    fold_idx,
                    cand_pos,
                )
            });
            let flat_results = map_ordered_budgeted(
                flat_jobs,
                threads,
                budget.as_deref(),
                |(fold_idx, cand_pos, cand_idx)| -> (usize, usize, FlatOutcome) {
                    let training = &trainings[fold_idx];
                    let pf = &prepared_folds[fold_idx];
                    let candidate = &candidates[cand_idx];
                    let identity = format!("{}/candidate/{}", training.task, candidate.index);
                    let inputs = match training.inputs() {
                        Ok(inputs) => inputs,
                        Err(err) => {
                            let e: EngineError = err.into();
                            let out = if is_fatal_control_error(&e) {
                                FlatOutcome::TaskErr(e)
                            } else {
                                FlatOutcome::CandidateErr {
                                    fit_recs: Vec::new(),
                                    tuning: None,
                                    err: e,
                                }
                            };
                            return (fold_idx, cand_pos, out);
                        }
                    };
                    let (mut fit_recs, tuning, model) = if candidate.candidate.uses_auto_hal_path()
                    {
                        let hal = candidate.candidate.algorithm.hal().expect("HAL candidate");
                        let auto = fit_auto_hal_nested(
                            training,
                            candidate,
                            &identity,
                            hal,
                            budget.as_deref(),
                        );
                        match auto.result {
                            Ok(m) => (auto.fit_recs, auto.tuning, m),
                            Err(e) if is_fatal_control_error(&e) => {
                                return (fold_idx, cand_pos, FlatOutcome::TaskErr(e))
                            }
                            Err(e) => {
                                return (
                                    fold_idx,
                                    cand_pos,
                                    FlatOutcome::CandidateErr {
                                        fit_recs: auto.fit_recs,
                                        tuning: auto.tuning,
                                        err: e,
                                    },
                                )
                            }
                        }
                    } else {
                        let r = inputs
                            .request
                            .with_task_identity(&identity)
                            .with_controls(candidate.candidate.controls)
                            .with_random_stream(seed(&(candidate.spec.root_seed, &identity)));
                        let algorithm = candidate.candidate.algorithm;
                        match algorithm.fit(r, inputs.bins(algorithm)) {
                            Ok(m) => (Vec::new(), None, m),
                            Err(e) if e.failure == Failure::Cancelled => {
                                return (
                                    fold_idx,
                                    cand_pos,
                                    FlatOutcome::TaskErr(EngineError::Cancelled),
                                )
                            }
                            Err(e) => {
                                return (
                                    fold_idx,
                                    cand_pos,
                                    FlatOutcome::CandidateErr {
                                        fit_recs: Vec::new(),
                                        tuning: None,
                                        err: EngineError::Invalid(format!(
                                            "{}: {}",
                                            e.task_identity, e.failure
                                        )),
                                    },
                                )
                            }
                        }
                    };
                    if keep_audit {
                        fit_recs.push(make_fit_record(&model, &inputs.digest));
                    }
                    let mut preds = Vec::with_capacity(pf.scoring.predictors().len() * width);
                    for batch in prediction_batches(pf.scoring.predictors(), None) {
                        let valid = match batch {
                            Ok(v) => v,
                            Err(e) => return (fold_idx, cand_pos, FlatOutcome::TaskErr(e)),
                        };
                        if let Err(e) = append_predictions(&model, &valid, width, &mut preds) {
                            let out = if is_fatal_control_error(&e) {
                                FlatOutcome::TaskErr(e)
                            } else {
                                FlatOutcome::CandidateErr {
                                    fit_recs,
                                    tuning,
                                    err: e,
                                }
                            };
                            return (fold_idx, cand_pos, out);
                        }
                    }
                    if let Err(e) =
                        check_prediction_count(preds.len(), 0, pf.scoring.predictors().len(), width)
                    {
                        return (fold_idx, cand_pos, FlatOutcome::TaskErr(e));
                    }
                    (
                        fold_idx,
                        cand_pos,
                        FlatOutcome::Ok {
                            fit_recs,
                            tuning,
                            preds,
                        },
                    )
                },
            )?;
            let mut ordered: Vec<Option<FlatOutcome>> =
                (0..prepared_folds.len() * n_cands).map(|_| None).collect();
            for (fold_idx, cand_pos, out) in flat_results {
                ordered[fold_idx * n_cands + cand_pos] = Some(out);
            }
            let mut iter = ordered
                .into_iter()
                .map(|out| out.expect("matching flat result"));
            for pf in prepared_folds.iter() {
                for &cand_idx in &active_candidates {
                    let out = &mut records[cand_idx];
                    let res = iter.next().expect("matching flat result");
                    if out.failure.is_some() {
                        if let FlatOutcome::TaskErr(e) = res {
                            if is_fatal_control_error(&e) {
                                return Err(e);
                            }
                        }
                        continue;
                    }
                    match res {
                        FlatOutcome::Ok {
                            fit_recs,
                            tuning,
                            preds,
                        } => {
                            out.fits.extend(fit_recs);
                            if let Some(t) = tuning {
                                out.tuning.push(t);
                            }
                            validation.predictions[cand_idx].extend(preds);
                        }
                        FlatOutcome::CandidateErr {
                            fit_recs,
                            tuning,
                            err,
                        } => {
                            if is_fatal_control_error(&err) {
                                return Err(err);
                            }
                            out.fits.extend(fit_recs);
                            if let Some(t) = tuning {
                                out.tuning.push(t);
                            }
                            out.failure = Some(format!("{}: {err}", pf.label));
                        }
                        FlatOutcome::TaskErr(e) => return Err(e),
                    }
                }
            }
            drop(trainings);
            prepared_folds.clear();
            Ok(())
        };

        // Folds share one copy of the predictors, whatever the size of a chunk. For each number of
        // bins, a fold adds codes in two layouts, with a byte per value in each, and up to 12 bytes
        // per bin and 32 per feature for cut points and counts. It also keeps about 100 bytes per
        // row for the ID, response, weight and several lists of row positions.
        let bin_counts: BTreeSet<_> = spec
            .library
            .iter()
            .filter_map(|c| c.algorithm.bin_count())
            .filter(|k| (2..=256).contains(k))
            .collect();
        let fold_bytes = |rows: u64, features: u64| {
            let per_feature: u64 = bin_counts
                .iter()
                .map(|&bins| 2 * rows + 12 * bins as u64 + 32)
                .sum();
            features
                .saturating_mul(per_feature)
                .saturating_add(100 * rows)
        };
        let mut prepared_folds: Vec<PreparedInner<'a, C>> = Vec::new();
        let mut chunk_bytes = 0u64;
        let mut prepare_failed: Option<(String, String)> = None;
        for fold in 0..spec.inner_folds {
            let split = splits.partition(fold)?;
            let label = format!("{task}/inner/{fold}");
            let child_context = format!("{split_context}/inner/{fold}");
            let views = match prepare(&split, &child_context, true) {
                Ok(views) => views,
                Err(e)
                    if matches!(e, EngineError::AllCandidatesFailed { .. })
                        || is_fatal_control_error(&e) =>
                {
                    return Err(e)
                }
                Err(e) => {
                    prepare_failed = Some((label, e.to_string()));
                    break;
                }
            };
            let predictors = views.train.predictors();
            let est_bytes = fold_bytes(predictors.len() as u64, predictors.names().len() as u64);
            let max_chunk_bytes = if views.train.is_paired_exposure() {
                MAX_FLATTENED_PAIRED_INNER_BYTES / outer_workers
            } else {
                MAX_FLATTENED_INNER_BYTES / outer_workers
            };
            if !prepared_folds.is_empty() && chunk_bytes.saturating_add(est_bytes) > max_chunk_bytes
            {
                flush_chunk(&mut prepared_folds, &mut records, &mut validation)?;
                chunk_bytes = 0;
            }
            let scoring = views.score.unwrap();
            for (i, (&response, &weight)) in
                scoring.response().iter().zip(scoring.weights()).enumerate()
            {
                validation.rows.push(ValidationRow {
                    id: scoring.predictors().row_id(i).unwrap(),
                    response,
                    weight,
                    offset: validation.rows.len() * width,
                });
            }
            chunk_bytes = chunk_bytes.saturating_add(est_bytes);
            prepared_folds.push(PreparedInner {
                split,
                label,
                child_context,
                train: views.train,
                scoring,
                matrix: OnceLock::new(),
            });
        }
        flush_chunk(&mut prepared_folds, &mut records, &mut validation)?;
        if let Some((label, err)) = prepare_failed {
            for r in &mut records {
                if r.failure.is_none() {
                    r.failure = Some(format!("{label}: {err}"));
                }
            }
        }
    } else {
        for fold in 0..spec.inner_folds {
            let split = splits.partition(fold)?;
            let label = format!("{task}/inner/{fold}");
            let child_context = format!("{split_context}/inner/{fold}");
            let views = match prepare(&split, &child_context, true) {
                Ok(views) => views,
                Err(e)
                    if matches!(e, EngineError::AllCandidatesFailed { .. })
                        || is_fatal_control_error(&e) =>
                {
                    return Err(e)
                }
                Err(e) => {
                    for r in &mut records {
                        if r.failure.is_none() {
                            r.failure = Some(format!("{label}: {e}"));
                        }
                    }
                    break;
                }
            };
            let scoring = views.score.unwrap();
            let start = validation.rows.len() * width;
            for (i, (&response, &weight)) in
                scoring.response().iter().zip(scoring.weights()).enumerate()
            {
                validation.rows.push(ValidationRow {
                    id: scoring.predictors().row_id(i).unwrap(),
                    response,
                    weight,
                    offset: validation.rows.len() * width,
                });
            }
            let mut fitted = Vec::with_capacity(candidates.len());
            {
                let matrix = OnceLock::new();
                let training = TrainingSplit::new(
                    &split,
                    &views.train,
                    &matrix,
                    spec,
                    detail,
                    &label,
                    &child_context,
                    cancel_ref,
                    budget.as_deref(),
                    recursive_targets,
                );
                let mut jobs: Vec<_> = candidates
                    .iter()
                    .zip(&mut records)
                    .filter(|(_, r)| r.failure.is_none())
                    .collect();
                let fits = training.fits(
                    &mut jobs,
                    prepare,
                    threads,
                    budget.as_deref(),
                    |model, digest| Ok((model, digest)),
                )?;
                for ((candidate, out), res) in jobs.into_iter().zip(fits) {
                    out.fits.extend(res.extra_fits);
                    if let Some(t) = res.tuning {
                        out.tuning.push(t);
                    }
                    match res.outcome {
                        Ok((model, digest)) => {
                            if keep_audit {
                                record(&model, digest, out);
                            }
                            fitted.push((candidate.index, model));
                        }
                        Err(e) if is_fatal_control_error(&e) => return Err(e),
                        Err(e) => out.failure = Some(format!("{label}: {e}")),
                    }
                }
            }
            drop(views.train);
            for batch in prediction_batches(scoring.predictors(), None) {
                let valid = batch?;
                for (index, model) in &fitted {
                    let record = &mut records[*index];
                    if record.failure.is_some() {
                        continue;
                    }
                    let values = &mut validation.predictions[*index];
                    match append_predictions(model, &valid, width, values) {
                        Ok(()) => (),
                        Err(e) if is_fatal_control_error(&e) => return Err(e),
                        Err(e) => {
                            values.truncate(start);
                            record.failure = Some(format!("{label}: {e}"));
                        }
                    }
                }
            }
            for (index, _) in fitted
                .iter()
                .filter(|(index, _)| records[*index].failure.is_none())
            {
                check_prediction_count(
                    validation.predictions[*index].len(),
                    start,
                    scoring.predictors().len(),
                    width,
                )?;
            }
        }
    }
    // The schema-v1 reductions visit participant IDs in lexicographic order.
    validation.rows.sort_unstable_by_key(|row| row.id);
    if validation
        .rows
        .windows(2)
        .any(|pair| pair[0].id >= pair[1].id)
    {
        return Err(EngineError::Invalid(
            "duplicate validation participant ID".into(),
        ));
    }
    let scale = validation.rows.iter().map(|r| r.weight).fold(0.0, f64::max);
    let total = validation
        .rows
        .iter()
        .map(|r| r.weight / scale)
        .sum::<f64>();
    for (out, values) in records
        .iter_mut()
        .zip(&validation.predictions)
        .filter(|(r, _)| r.failure.is_none())
    {
        let risk: f64 = validation
            .rows
            .iter()
            .map(|r| {
                (r.weight / scale / total)
                    * stacking_loss(spec.kind, r.response, &values[r.offset..r.offset + width])
            })
            .sum();
        if risk.is_finite() && total > 0.0 {
            out.validation_loss = Some(risk);
        } else {
            out.failure = Some("empty or nonfinite validation risk".into());
        }
    }
    let mut refits: BTreeMap<usize, FittedModel> = BTreeMap::new();
    let select = |records: &mut Vec<CandidateRecord>| -> Result<_> {
        let eligible: Vec<_> = records
            .iter()
            .enumerate()
            .filter_map(|(j, r)| r.failure.is_none().then_some(j))
            .collect();
        if eligible.is_empty() {
            return Err(EngineError::AllCandidatesFailed {
                task: task.into(),
                candidates: validation.finish(std::mem::take(records), detail),
            });
        }
        let combination = match select_combination(spec, &eligible, records, &validation) {
            Ok(c) => c,
            Err(e) => {
                return Err(EngineError::CombinationFailed {
                    task: task.into(),
                    cause: e.to_string(),
                    candidates: validation.finish(std::mem::take(records), detail),
                })
            }
        };
        Ok((eligible, combination))
    };
    let (mut eligible, mut combination) = select(&mut records)?;
    let train = prepare(part, split_context, false)?.train;
    let matrix = OnceLock::new();
    let training = TrainingSplit::new(
        part,
        &train,
        &matrix,
        spec,
        detail,
        task,
        split_context,
        cancel_ref,
        budget.as_deref(),
        recursive_targets,
    );
    let keep_audit = detail.keeps_audit();
    loop {
        let mut all_zero_fallback_reason = None;
        if matches!(&combination, EnsembleCombination::BestValidationLoss { .. }) {
            all_zero_fallback_reason = Some("normalised_nnls_all_zero_solution");
        }
        let mut failed = false;
        let needed: std::collections::BTreeSet<_> = eligible
            .iter()
            .zip(combination.weights())
            .filter(|(j, w)| **w != 0.0 && !refits.contains_key(*j))
            .map(|(&j, _)| j)
            .collect();
        let mut jobs: Vec<_> = candidates
            .iter()
            .zip(&mut records)
            .filter(|(c, _)| needed.contains(&c.index))
            .collect();
        // Tuning can prepare recursive targets and append fits to the report.
        // Only speculate on untuned fits, and record results up to the first failure.
        let batch_size = if jobs.iter().any(|(c, _)| {
            c.candidate.uses_penalty_cv() || (recursive_targets && c.candidate.uses_auto_hal_path())
        }) {
            1
        } else if budget.is_some() {
            jobs.len().max(1)
        } else {
            threads
        };
        'refit: for batch in jobs.chunks_mut(batch_size) {
            let fits = training.fits(
                batch,
                prepare,
                threads,
                budget.as_deref(),
                |model, digest| Ok((model, digest)),
            )?;
            for ((candidate, out), res) in batch.iter_mut().zip(fits) {
                out.fits.extend(res.extra_fits);
                if let Some(t) = res.tuning {
                    out.tuning.push(t);
                }
                match res.outcome {
                    Ok((model, digest)) => {
                        if keep_audit {
                            record(&model, digest, out);
                        }
                        refits.insert(candidate.index, model);
                    }
                    Err(e) if is_fatal_control_error(&e) => return Err(e),
                    Err(e) => {
                        out.failure = Some(format!("refit: {e}"));
                        failed = true;
                        break 'refit;
                    }
                }
            }
        }
        if failed {
            (eligible, combination) = select(&mut records)?;
            continue;
        }
        let mut models = Vec::new();
        for (&j, &weight) in eligible.iter().zip(combination.weights()) {
            records[j].weight = weight;
            if weight > 0.0 {
                models.push((refits.remove(&j).unwrap(), weight));
            }
        }
        return Ok((
            Ensemble {
                models,
                kind: spec.kind.clone(),
            },
            LearningRecord {
                task: task.into(),
                skipped_identity_exposure_law: None,
                response_kind: spec.kind.clone(),
                library: spec.library.to_vec(),
                combiner: spec.combiner,
                inner_membership: membership(&splits, detail),
                candidates: validation.finish(records, detail),
                validation_metric: match spec.kind {
                    ResponseKind::Real => "weighted_squared_error",
                    _ => "weighted_brier_score",
                },
                all_zero_fallback_reason,
                combination,
            },
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_algorithm_predicts_the_same_bits_in_one_row_uneven_and_full_batches() {
        use margot_data::{assign_folds, PreparedCohort, Side, Stage};
        let input: crate::RunInput = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let cohort = PreparedCohort::new(input.cohort).unwrap();
        let part = assign_folds(&cohort, 2, 42).unwrap().partition(0).unwrap();
        for algorithm in [
            Algorithm::Mean,
            Algorithm::Ridge,
            Algorithm::Logistic,
            Algorithm::Multinomial,
            Algorithm::ProportionalOdds,
            Algorithm::Forest(ForestConfig {
                n_trees: 3,
                ..Default::default()
            }),
            Algorithm::HistGbm(HistGbmConfig {
                n_rounds: 3,
                ..Default::default()
            }),
            Algorithm::Xbart(XbartConfig {
                n_trees: 3,
                n_sweeps: 2,
                burn_in: 1,
                ..Default::default()
            }),
            Algorithm::Hal(HalConfig {
                max_knots_1d: 4,
                max_knots_2d: 2,
                max_2d_basis: 8,
                n_lambda: 0,
                ..Default::default()
            }),
            Algorithm::Lasso { standardize: true },
            Algorithm::ElasticNet {
                alpha: 0.5,
                standardize: true,
            },
        ] {
            let (role, kind) = match algorithm {
                Algorithm::Mean | Algorithm::Multinomial | Algorithm::ProportionalOdds => (
                    Role::Exposure(Stage::First),
                    ResponseKind::Categorical(vec![0, 1]),
                ),
                Algorithm::Logistic => (Role::Observation(Stage::First), ResponseKind::Binary),
                _ => (Role::Outcome(Stage::Second), ResponseKind::Real),
            };
            let train = part.training(role, None).unwrap();
            let x = DesignMatrix::from_view(train.predictors()).unwrap();
            let request = FitRequest::from_training("batch test", &kind, &x, &train)
                .unwrap()
                .with_random_stream(42);
            let model = algorithm.fit(request, None).unwrap();
            let view = part.predict_on(Side::Validation, role).unwrap();
            let reference = DesignMatrix::from_view(&view).unwrap();
            let expected: Vec<_> = model
                .predict(PredictRequest {
                    features: &reference,
                })
                .unwrap()
                .values
                .into_iter()
                .flatten()
                .map(f64::to_bits)
                .collect();
            assert!(view.len() > 7 && !view.len().is_multiple_of(7));
            for size in [1, 7, view.len()] {
                let mut actual = Vec::new();
                for batch in prediction_batches_of(&view, None, size) {
                    append_predictions(&model, &batch.unwrap(), response_width(&kind), &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                    expected,
                    "{algorithm:?}, batch size {size}"
                );
            }
        }
    }

    #[test]
    fn penalty_log_loss_distinguishes_zero_mass_from_a_small_positive_tail() {
        let kind = ResponseKind::Categorical(vec![7, -3, 2]);
        let p = [1.0, f64::from_bits(1), 0.0];
        assert_eq!(penalty_loss(&kind, 2.0, &p).unwrap(), None);
        assert_eq!(penalty_loss(&kind, -3.0, &p).unwrap(), Some(-p[1].ln()));
        assert_eq!(penalty_loss(&kind, 7.0, &p).unwrap(), Some(0.0));
        for (y, p) in [(1.0, 0.0), (0.0, 1.0)] {
            assert_eq!(penalty_loss(&ResponseKind::Binary, y, &[p]).unwrap(), None);
        }
    }

    #[test]
    fn refit_failure_reselects_before_recording_later_candidates() {
        use crate::RunInput;
        use margot_data::{assign_folds, PreparedCohort, Stage};

        let input: RunInput = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let cohort = PreparedCohort::new(input.cohort).unwrap();
        let folds = assign_folds(&cohort, 2, 42).unwrap();
        let part = folds.partition(0).unwrap();
        let library = [
            (Algorithm::Lasso { standardize: false }, 1.0),
            (Algorithm::Ridge, 0.3),
            (Algorithm::Ridge, 0.01),
        ]
        .map(|(algorithm, penalty)| Candidate {
            algorithm,
            controls: Controls {
                penalty,
                max_iterations: 1,
                standardize: false,
                ..Default::default()
            },
            penalty_grid: None,
        });
        let spec = EnsembleSpec {
            kind: &ResponseKind::Real,
            library: &library,
            combiner: Combiner::Simplex,
            all_zero_policy: AllZeroPolicy::Fail,
            inner_folds: 2,
            root_seed: 42,
        };
        let targets = |intercept: f64, slope: f64| {
            cohort
                .baseline_rows()
                .map(|row| {
                    (
                        row.id.to_owned(),
                        intercept + slope * f64::from(row.exposure[0].unwrap()),
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        // Compress the validation contrast so stacking mixes two predictions.
        // Amplifying only the refit contrast makes one lasso sweep insufficient.
        let train = targets(0.0, 1.0);
        let score = targets(0.375, 0.25);
        let full = targets(0.0, 100.0);
        let run = |threads, refit_targets| {
            let role = Role::Outcome(Stage::First);
            let (_, report) = fit_with(
                &part,
                spec,
                "refit",
                "refit",
                FitOptions {
                    detail: ReportDetail::Full,
                    threads,
                    outer_workers: 1,
                    budget: None,
                    cancel: None,
                    recursive_targets: false,
                },
                &mut |p, _, inner| {
                    Ok(Views {
                        train: p
                            .training(role, Some(if inner { &train } else { refit_targets }))?,
                        score: inner.then(|| p.scoring(role, Some(&score))).transpose()?,
                    })
                },
            )
            .unwrap();
            report
        };
        // The unperturbed library selects the intercept-only lasso and the lighter ridge.
        let initial = run(1, &train);
        assert!(initial.candidates[0].weight > 0.0 && initial.candidates[2].weight > 0.0);
        assert_eq!(initial.candidates[1].weight, 0.0);

        let serial = run(1, &full);
        let candidates = &serial.candidates;
        assert_eq!(
            candidates[0].failure.as_deref(),
            Some("refit: Invalid: refit/candidate/0: DidNotConverge")
        );
        assert_eq!(candidates[1].weight, 1.0);
        assert_eq!(candidates[2].weight, 0.0);
        assert!(candidates[2].failure.is_none());
        // Two validation fits each, plus exactly one refit for the reselected ridge.
        assert_eq!(
            candidates.iter().map(|c| c.fits.len()).collect::<Vec<_>>(),
            [2, 3, 2]
        );
        assert_eq!(
            serde_json::to_vec(&serial).unwrap(),
            serde_json::to_vec(&run(8, &full)).unwrap()
        );
    }

    #[test]
    fn all_zero_fallback_selects_lowest_validation_loss_for_signed_targets() {
        let validation = Validation {
            width: 1,
            rows: vec![
                ValidationRow {
                    id: "a",
                    response: -1.0,
                    weight: 1.0,
                    offset: 0,
                },
                ValidationRow {
                    id: "b",
                    response: 1.0,
                    weight: 1.0,
                    offset: 1,
                },
            ],
            predictions: vec![vec![1.0, -1.0], vec![0.25, -0.25]],
        };
        let records = [1.0_f64, 0.25].map(|p| CandidateRecord {
            validation_loss: Some((1.0 + p).powi(2)),
            ..Default::default()
        });
        let library = [Algorithm::Mean, Algorithm::Ridge].map(|algorithm| Candidate {
            algorithm,
            controls: Controls::default(),
            penalty_grid: None,
        });
        let spec = EnsembleSpec {
            kind: &ResponseKind::Real,
            library: &library,
            combiner: Combiner::NormalisedNnls,
            all_zero_policy: AllZeroPolicy::default(),
            inner_folds: 2,
            root_seed: 1,
        };
        assert_eq!(
            select_combination(spec, &[0], &records, &validation)
                .unwrap()
                .weights(),
            [1.0]
        );
        assert!(matches!(
            select_combination(spec, &[0, 1], &records, &validation),
            Err(Failure::AllZeroSolution)
        ));
        let selected = select_combination(
            EnsembleSpec {
                all_zero_policy: AllZeroPolicy::BestValidationLoss,
                ..spec
            },
            &[0, 1],
            &records,
            &validation,
        )
        .unwrap();
        assert_eq!(selected.weights(), [0.0, 1.0]);
    }

    #[test]
    fn map_ordered_with_worker_shares_balances_and_releases_full_shares() {
        for (n_jobs, total_threads) in [(5usize, 10usize), (5, 7), (5, 3), (1, 8), (0, 8)] {
            let budget = ThreadBudget::new(0);
            let out = map_ordered_with_worker_shares(
                (0..n_jobs).collect(),
                total_threads,
                &budget,
                |job, share| (job, share),
            )
            .unwrap();
            assert_eq!(out.len(), n_jobs);
            for (idx, &(job, share)) in out.iter().enumerate() {
                assert_eq!(job, idx);
                assert!(share >= 1);
            }
            if n_jobs > 1 && total_threads > 1 {
                assert_eq!(budget.available(), total_threads);
            } else {
                assert_eq!(budget.available(), 0);
            }
        }
    }

    #[test]
    fn a_pool_takes_up_threads_freed_while_it_runs() {
        use std::{sync::Condvar, time::Duration};
        let budget = ThreadBudget::new(0);
        let (running, changed) = (Mutex::new(0), Condvar::new());
        // jobs start from the last. it frees two threads, and no other ends until three run at once.
        let out = map_ordered_budgeted((0..4).collect(), 1, Some(&budget), |job| {
            if job == 3 {
                budget.release(2);
                return job;
            }
            let mut count = running.lock().unwrap();
            *count += 1;
            changed.notify_all();
            let (_count, wait) = changed
                .wait_timeout_while(count, Duration::from_secs(60), |count| *count < 3)
                .unwrap();
            assert!(!wait.timed_out(), "the pool did not grow");
            job
        })
        .unwrap();
        assert_eq!(out, [0, 1, 2, 3]);
        assert_eq!(budget.available(), 2);
    }

    #[test]
    fn a_pool_passes_on_a_panic_and_returns_its_threads() {
        for (base, extra) in [(1, 0), (1, 3), (4, 0), (2, 1)] {
            let budget = ThreadBudget::new(extra);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                map_ordered_budgeted((0..6).collect(), base, Some(&budget), |job| {
                    assert!(job != 3, "job three failed");
                    job
                })
            }));
            let payload = caught.unwrap_err();
            assert_eq!(payload.downcast_ref(), Some(&"job three failed"));
            assert_eq!(budget.available(), extra);
        }
    }

    #[test]
    fn map_ordered_budgeted_lends_idle_own_cores_and_reclaims_cleanly() {
        let budget = ThreadBudget::new(0);
        // Single job with base_threads = 3 should lend 2 unused cores inside the job
        // and reclaim them cleanly on exit.
        let seen = map_ordered_budgeted(vec![0usize], 3, Some(&budget), |_| budget.available())
            .unwrap();
        assert_eq!(seen, vec![2]);
        assert_eq!(budget.available(), 0);

        // Two jobs with base_threads = 4 should lend 2 unused cores immediately and reclaim all.
        let out = map_ordered_budgeted(vec![10usize, 20], 4, Some(&budget), |x| {
            assert!(budget.available() >= 2);
            x * 2
        })
        .unwrap();
        assert_eq!(out, vec![20, 40]);
        assert_eq!(budget.available(), 0);
    }
}
