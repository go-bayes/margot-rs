use crate::{rows::SharedRows, DataError, Result, TransitionKernel};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence},
    partitions::assign_units,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Missingness {
    Recorded,
    ItemMissing,
    AfterDropout,
    Administrative,
    Unknown,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationReason {
    NotReached,
    Observed,
    Lost,
    ItemMissing,
    Administrative,
    Death,
    CompetingEvent,
    Unknown,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    First,
    Second,
}
impl Stage {
    fn index(self) -> usize {
        match self {
            Self::First => 0,
            Self::Second => 1,
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role<S = Stage> {
    Exposure(S),
    Observation(S),
    Outcome(S),
}
impl Role {
    fn stage(self) -> usize {
        match self {
            Self::Exposure(t) | Self::Observation(t) | Self::Outcome(t) => t.index(),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Covariate {
    pub available: Stage,
    pub values: Vec<Option<f64>>,
}

/// A1, A2 and Y are reserved source names. Histories describe H_t, excluding A_t.
/// Observation and outcome views append the current exposure automatically.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CohortColumns {
    pub participant_id: Vec<String>,
    pub cluster_id: Option<Vec<String>>,
    pub baseline_population_weight: Vec<f64>,
    pub exposure_domain: Vec<i32>,
    pub exposure: [Vec<Option<i32>>; 2],
    pub covariates: BTreeMap<String, Covariate>,
    pub history_map: [Vec<String>; 2],
    pub weight_dependencies: Vec<String>,
    pub observation_masks: [Vec<bool>; 3],
    pub original_missingness: BTreeMap<String, Vec<Missingness>>,
    pub observation_reason: [Vec<ObservationReason>; 2],
    pub outcome: Vec<Option<f64>>,
}

#[derive(Clone)]
pub struct PreparedCohort {
    columns: CohortColumns,
    canonical_rows: Vec<usize>,
    shared_rows: SharedRows,
}

/// Baseline row indices in lexicographic participant-ID order.
pub fn canonical_participant_rows(ids: &[String]) -> Vec<usize> {
    let mut rows: Vec<_> = (0..ids.len()).collect();
    rows.sort_unstable_by_key(|&i| &ids[i]);
    rows
}

/// Permute a participant-aligned column using indices from the full cohort.
pub fn reorder_column<T: Clone>(column: &mut Vec<T>, rows: &[usize]) -> Result<()> {
    if column.len() != rows.len() || rows.iter().any(|&i| i >= column.len()) {
        return Err(DataError("incomplete participant-aligned column"));
    }
    *column = rows.iter().map(|&i| column[i].clone()).collect();
    Ok(())
}

pub(crate) struct CanonicalColumn<'a, T>(pub &'a [T], pub &'a [usize]);

impl<T: Serialize> Serialize for CanonicalColumn<'_, T> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let Self(values, rows) = self;
        serializer.collect_seq(rows.iter().map(|&i| &values[i]))
    }
}

pub(crate) fn canonical_columns<'a, T>(
    columns: &'a [Vec<T>],
    rows: &'a [usize],
) -> Vec<CanonicalColumn<'a, T>> {
    columns.iter().map(|v| CanonicalColumn(v, rows)).collect()
}

// Keep the declared field order of both input cohort schemas for existing report digests.
#[derive(Serialize)]
pub(crate) struct CanonicalCohortColumns<'a, C> {
    pub participant_id: CanonicalColumn<'a, String>,
    pub cluster_id: Option<CanonicalColumn<'a, String>>,
    pub baseline_population_weight: CanonicalColumn<'a, f64>,
    pub exposure_domain: &'a [i32],
    pub exposure: Vec<CanonicalColumn<'a, Option<i32>>>,
    pub covariates: BTreeMap<&'a str, C>,
    pub history_map: &'a [Vec<String>],
    pub weight_dependencies: &'a [String],
    pub observation_masks: Vec<CanonicalColumn<'a, bool>>,
    pub original_missingness: BTreeMap<&'a str, CanonicalColumn<'a, Missingness>>,
    pub observation_reason: Vec<CanonicalColumn<'a, ObservationReason>>,
    pub outcome: CanonicalColumn<'a, Option<f64>>,
}
const EXPOSURES: [&str; 2] = ["A1", "A2"];

pub fn default_missingness<T>(values: &[Option<T>]) -> Vec<Missingness> {
    values
        .iter()
        .map(|v| {
            if v.is_some() {
                Missingness::Recorded
            } else {
                Missingness::Unknown
            }
        })
        .collect()
}

pub fn default_observation_reason(reached: &[bool], observed: &[bool]) -> Vec<ObservationReason> {
    reached
        .iter()
        .zip(observed)
        .map(|(&r, &o)| {
            if !r {
                ObservationReason::NotReached
            } else if o {
                ObservationReason::Observed
            } else {
                ObservationReason::Unknown
            }
        })
        .collect()
}

pub(crate) fn check_transition(
    reached: bool,
    observed: bool,
    reason: ObservationReason,
) -> Result<()> {
    if matches!(
        reason,
        ObservationReason::Death | ObservationReason::CompetingEvent
    ) {
        return Err(DataError("death or competing event outside profile"));
    }
    if (reason == ObservationReason::NotReached) == reached
        || (reason == ObservationReason::Observed) != observed
    {
        return Err(DataError("observation reason conflicts with transition"));
    }
    Ok(())
}

/// Validate an endpoint against the shared second-occasion risk set before fitting.
pub fn validate_terminal_observations(
    r2: &[bool],
    r3: &[bool],
    reasons: &[ObservationReason],
    outcome: &[Option<f64>],
    missingness: &[Missingness],
) -> Result<()> {
    validate_endpoint(
        r2,
        r3,
        reasons,
        outcome,
        missingness,
        "outcome present on a row with R3 = 0",
    )
}

pub(crate) fn validate_endpoint(
    reached: &[bool],
    observed: &[bool],
    reasons: &[ObservationReason],
    outcome: &[Option<f64>],
    missingness: &[Missingness],
    masked_value_error: &'static str,
) -> Result<()> {
    if [
        observed.len(),
        reasons.len(),
        outcome.len(),
        missingness.len(),
    ]
    .iter()
    .any(|&n| n != reached.len())
    {
        return Err(DataError("incomplete columns or source missingness"));
    }
    for i in 0..reached.len() {
        if observed[i] && !reached[i] {
            return Err(DataError("non-monotone observation"));
        }
        check_transition(reached[i], observed[i], reasons[i])?;
        if !observed[i] && outcome[i].is_some() {
            return Err(DataError(masked_value_error));
        }
        if outcome[i].is_some_and(|v| !v.is_finite())
            || observed[i] && (outcome[i].is_none() || missingness[i] != Missingness::Recorded)
        {
            return Err(DataError("invalid or missing observed outcome"));
        }
    }
    Ok(())
}

impl PreparedCohort {
    pub fn new(c: CohortColumns) -> Result<Self> {
        let n = c.participant_id.len();
        let ids: BTreeSet<_> = c.participant_id.iter().collect();
        if n == 0 || ids.len() != n || ids.iter().any(|id| id.is_empty()) {
            return Err(DataError("empty or duplicate participant identity"));
        }
        if c.cluster_id
            .as_ref()
            .is_some_and(|v| v.len() != n || v.iter().any(String::is_empty))
        {
            return Err(DataError("invalid cluster identity"));
        }
        if c.baseline_population_weight.len() != n
            || c.baseline_population_weight
                .iter()
                .any(|w| !w.is_finite() || *w <= 0.0)
        {
            return Err(DataError("invalid baseline population weight"));
        }
        let domain: BTreeSet<_> = c.exposure_domain.iter().collect();
        if domain.len() != c.exposure_domain.len() || domain.is_empty() {
            return Err(DataError("empty or duplicated exposure domain"));
        }
        let mut sources = BTreeSet::from(["A1", "A2", "Y"]);
        for (name, column) in &c.covariates {
            if name.is_empty()
                || [
                    "R1",
                    "R2",
                    "R3",
                    "participant_id",
                    "cluster_id",
                    "baseline_population_weight",
                ]
                .contains(&name.as_str())
                || !sources.insert(name.as_str())
                || column.values.len() != n
                || column.values.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(DataError("invalid covariate column"));
            }
        }
        if c.original_missingness
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            != sources
            || c.original_missingness.values().any(|v| v.len() != n)
            || c.observation_masks.iter().any(|v| v.len() != n)
            || c.exposure.iter().any(|v| v.len() != n)
            || c.observation_reason.iter().any(|v| v.len() != n)
            || c.outcome.len() != n
        {
            return Err(DataError("incomplete columns or source missingness"));
        }
        for (t, history) in c.history_map.iter().enumerate() {
            if history.iter().collect::<BTreeSet<_>>().len() != history.len()
                || history.iter().any(|name| {
                    !(t == 1 && name == "A1"
                        || c.covariates
                            .get(name)
                            .is_some_and(|col| col.available.index() <= t))
                })
            {
                return Err(DataError("duplicate, future or unknown history column"));
            }
        }
        if !c.history_map[1].iter().any(|s| s == "A1")
            || c.history_map[0]
                .iter()
                .any(|s| !c.history_map[1].contains(s))
            || c.weight_dependencies
                .iter()
                .any(|name| !c.history_map[0].contains(name))
        {
            return Err(DataError(
                "prior exposure, baseline history or weight dependency missing",
            ));
        }
        validate_terminal_observations(
            &c.observation_masks[1],
            &c.observation_masks[2],
            &c.observation_reason[1],
            &c.outcome,
            c.original_missingness
                .get("Y")
                .ok_or(DataError("missing source missingness for Y"))?,
        )?;
        for i in 0..n {
            if !c.observation_masks[0][i] {
                return Err(DataError("non-monotone observation"));
            }
            check_transition(true, c.observation_masks[1][i], c.observation_reason[0][i])?;
            for (t, name) in EXPOSURES.iter().enumerate() {
                let value = c.exposure[t][i];
                if value.is_some_and(|v| !domain.contains(&v))
                    || c.observation_masks[t][i]
                        && (value.is_none()
                            || c.original_missingness[*name][i] != Missingness::Recorded)
                {
                    return Err(DataError("invalid or missing observed exposure"));
                }
                if c.observation_masks[t][i]
                    && c.history_map[t]
                        .iter()
                        .filter_map(|name| c.covariates.get(name))
                        .any(|col| col.values[i].is_none())
                {
                    return Err(DataError("missing reached history"));
                }
            }
        }
        let canonical_rows = canonical_participant_rows(&c.participant_id);
        Ok(Self {
            columns: c,
            canonical_rows,
            shared_rows: SharedRows::default(),
        })
    }
    /// Retain validated histories, row order and weights when advancing to another endpoint.
    pub fn with_terminal(
        mut self,
        observed: Vec<bool>,
        reasons: Vec<ObservationReason>,
        outcome: Vec<Option<f64>>,
        missingness: Vec<Missingness>,
    ) -> Result<Self> {
        validate_terminal_observations(
            &self.columns.observation_masks[1],
            &observed,
            &reasons,
            &outcome,
            &missingness,
        )?;
        self.columns.observation_masks[2] = observed;
        self.columns.observation_reason[1] = reasons;
        self.columns.outcome = outcome;
        self.columns
            .original_missingness
            .insert("Y".into(), missingness);
        Ok(self)
    }

    pub fn exposure_domain(&self) -> &[i32] {
        &self.columns.exposure_domain
    }
    pub fn canonical_ids(&self) -> impl Iterator<Item = &str> {
        self.canonical_rows
            .iter()
            .map(|&i| self.columns.participant_id[i].as_str())
    }
    pub fn original_missingness(&self) -> &BTreeMap<String, Vec<Missingness>> {
        &self.columns.original_missingness
    }
    pub fn observation_reason(&self) -> &[Vec<ObservationReason>; 2] {
        &self.columns.observation_reason
    }
}

/// Only participant and independent-unit identities enter a fold assignment.
pub trait CohortIdentity: Sync {
    type Occasion: Copy + Sync;
    fn participant_ids(&self) -> &[String];
    fn cluster_ids(&self) -> Option<&[String]>;
    fn unit(&self, i: usize) -> &str {
        &self.cluster_ids().unwrap_or(self.participant_ids())[i]
    }
}
impl CohortIdentity for PreparedCohort {
    type Occasion = Stage;
    fn participant_ids(&self) -> &[String] {
        &self.columns.participant_id
    }
    fn cluster_ids(&self) -> Option<&[String]> {
        self.columns.cluster_id.as_deref()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldCount {
    pub rows: usize,
    pub units: usize,
}
pub struct FoldAssignment<'a, C = PreparedCohort> {
    cohort: &'a C,
    rows: Vec<usize>,
    assignments: Vec<u16>,
    counts: Vec<FoldCount>,
    digest: String,
    row_digest: String,
    seed: u64,
}
pub fn assign_folds(cohort: &PreparedCohort, folds: u16, seed: u64) -> Result<FoldAssignment<'_>> {
    split(cohort, &cohort.canonical_rows, folds, seed, "outer")
}
pub(crate) fn split<'a, C: CohortIdentity>(
    cohort: &'a C,
    rows: &[usize],
    folds: u16,
    root_seed: u64,
    context: &str,
) -> Result<FoldAssignment<'a, C>> {
    let units: Vec<_> = rows
        .iter()
        .map(|&i| cohort.unit(i))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let (seed, labels, digest) = assign_units(&units, folds, root_seed, context)
        .map_err(|_| DataError("insufficient independent units for requested folds"))?;
    let mut counts: Vec<_> = (0..folds)
        .map(|_| FoldCount { rows: 0, units: 0 })
        .collect();
    for &label in &labels {
        counts[usize::from(label)].units += 1;
    }
    let lookup: BTreeMap<_, _> = units.into_iter().zip(labels).collect();
    let assignments: Vec<_> = rows
        .iter()
        .map(|&i| {
            let label = lookup[cohort.unit(i)];
            counts[usize::from(label)].rows += 1;
            label
        })
        .collect();
    let row_membership: Vec<_> = rows
        .iter()
        .zip(&assignments)
        .map(|(&i, &fold)| (&cohort.participant_ids()[i], cohort.unit(i), fold))
        .collect();
    // Tuples contain only ordered scalars, so streaming produces the canonical JSON bytes.
    let row_digest = ordered_digest(&row_membership);
    Ok(FoldAssignment {
        cohort,
        rows: rows.to_vec(),
        assignments,
        counts,
        digest,
        row_digest,
        seed,
    })
}
impl<'a, C: CohortIdentity> FoldAssignment<'a, C> {
    /// Reuse the realised split for another endpoint on the same ordered participants and units.
    pub fn for_cohort<'b>(&self, cohort: &'b C) -> Result<FoldAssignment<'b, C>> {
        if cohort.participant_ids() != self.cohort.participant_ids()
            || cohort.cluster_ids() != self.cohort.cluster_ids()
        {
            return Err(DataError(
                "fold reuse requires identical participant and cluster order",
            ));
        }
        Ok(FoldAssignment {
            cohort,
            rows: self.rows.clone(),
            assignments: self.assignments.clone(),
            counts: self.counts.clone(),
            digest: self.digest.clone(),
            row_digest: self.row_digest.clone(),
            seed: self.seed,
        })
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }
    /// Includes the mapping from participant to independent unit as well as each fold label.
    pub fn row_digest(&self) -> &str {
        &self.row_digest
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn counts(&self) -> &[FoldCount] {
        &self.counts
    }
    pub fn membership(&self) -> impl Iterator<Item = (&str, u16)> {
        self.rows
            .iter()
            .zip(&self.assignments)
            .map(|(&i, &f)| (self.cohort.participant_ids()[i].as_str(), f))
    }
    pub fn partition(&self, held_out: u16) -> Result<Partition<'a, C>> {
        if usize::from(held_out) >= self.counts.len() {
            return Err(DataError("unknown fold"));
        }
        let mut train = Vec::new();
        let mut validation = Vec::new();
        for (&i, &label) in self.rows.iter().zip(&self.assignments) {
            if held_out == label {
                validation.push(i);
            } else {
                train.push(i);
            }
        }
        Ok(Partition {
            cohort: self.cohort,
            train,
            validation,
        })
    }
}

pub struct Partition<'a, C = PreparedCohort> {
    pub(crate) cohort: &'a C,
    train: Vec<usize>,
    validation: Vec<usize>,
}
#[derive(Clone, Copy)]
pub(crate) enum Column<'a> {
    Real(&'a [Option<f64>]),
    Exposure(&'a [Option<i32>]),
}

#[derive(Clone, Copy)]
pub(crate) enum ViewMode<'a> {
    Standard,
    Paired {
        shifted: &'a [Option<f64>],
        copy0_ids: &'a [String],
        copy1_ids: &'a [String],
    },
}

#[derive(Clone)]
pub struct ViewRowIds<'v, 'a> {
    view: &'v PredictionView<'a>,
    pos: usize,
    end: usize,
}

impl<'a> Iterator for ViewRowIds<'_, 'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        let id = self.view.row_id(self.pos);
        self.pos += 1;
        id
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end - self.pos;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ViewRowIds<'_, '_> {}

/// Contains predictor columns and selected rows only.
/// ```compile_fail
/// fn leak(view: &margot_data::PredictionView<'_>) { let _ = view.response(0); }
/// ```
pub struct PredictionView<'a> {
    pub(crate) is_outcome: bool,
    pub(crate) domain: &'a [i32],
    pub(crate) ids: &'a [String],
    pub(crate) rows: Vec<usize>,
    pub(crate) columns: Vec<Column<'a>>,
    pub(crate) names: Vec<String>,
    pub(crate) mode: ViewMode<'a>,
    pub(crate) shared: Option<&'a SharedRows>,
}
impl<'a> PredictionView<'a> {
    pub fn row_indices(&self) -> &[usize] {
        &self.rows
    }

    pub fn is_paired(&self) -> bool {
        matches!(self.mode, ViewMode::Paired { .. })
    }

    /// Append Q features at a continuous shifted exposure directly into `out`.
    pub fn push_shifted_continuous_into(
        &self,
        position: usize,
        shifted: &[Option<f64>],
        out: &mut Vec<f64>,
    ) -> Result<()> {
        if !self.is_outcome || !self.domain.is_empty() {
            return Err(DataError(
                "continuous shift requires an outcome regression on a continuous exposure cohort",
            ));
        }
        let i = *self
            .rows
            .get(position)
            .ok_or(DataError("unknown prediction row"))?;
        let shifted_val = shifted
            .get(i)
            .copied()
            .flatten()
            .filter(|v| v.is_finite())
            .ok_or(DataError("missing or nonfinite shifted exposure"))?;
        self.push_features_into(position, out)
            .ok_or(DataError("unknown prediction row"))?;
        let current = out
            .last_mut()
            .expect("outcome history includes current exposure");
        *current = shifted_val;
        Ok(())
    }

    /// Evaluate Q at a continuous shifted exposure while retaining the observed history.
    pub fn shifted_continuous_features(
        &self,
        position: usize,
        shifted: &[Option<f64>],
    ) -> Result<Vec<f64>> {
        let mut features = Vec::with_capacity(self.columns.len());
        self.push_shifted_continuous_into(position, shifted, &mut features)?;
        Ok(features)
    }

    /// Append Q features at the shifted discrete exposure directly into `out`.
    pub fn push_shifted_into(
        &self,
        position: usize,
        policy: &TransitionKernel,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        if !self.is_outcome || self.domain != policy.domain() {
            return Err(DataError(
                "shift requires an outcome regression and a matching policy domain",
            ));
        }
        let start = out.len();
        self.push_features_into(position, out)
            .ok_or(DataError("unknown prediction row"))?;
        let current = out
            .last_mut()
            .expect("outcome history includes current exposure");
        match policy.assign(*current as i32) {
            Ok(assigned) => {
                *current = f64::from(assigned);
                Ok(())
            }
            Err(err) => {
                out.truncate(start);
                Err(err)
            }
        }
    }

    /// Evaluate Q at the shifted exposure while retaining the observed history.
    pub fn shifted_features(&self, position: usize, policy: &TransitionKernel) -> Result<Vec<f64>> {
        let mut features = Vec::with_capacity(self.columns.len());
        self.push_shifted_into(position, policy, &mut features)?;
        Ok(features)
    }
    pub fn kernel_features(&self, position: usize, policy: &TransitionKernel) -> Result<Vec<f64>> {
        if !self.is_outcome || self.domain != policy.domain() {
            return Err(DataError(
                "shift requires an outcome regression and a matching policy domain",
            ));
        }
        self.features(position)
            .ok_or(DataError("unknown prediction row"))
    }
    pub fn len(&self) -> usize {
        match self.mode {
            ViewMode::Standard => self.rows.len(),
            ViewMode::Paired { .. } => self.rows.len() * 2,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn row_id(&self, position: usize) -> Option<&'a str> {
        match self.mode {
            ViewMode::Standard => self.rows.get(position).map(|&i| self.ids[i].as_str()),
            ViewMode::Paired {
                copy0_ids,
                copy1_ids,
                ..
            } => {
                let m = self.rows.len();
                if position < m {
                    Some(copy0_ids[self.rows[position]].as_str())
                } else {
                    self.rows.get(position - m).map(|&i| copy1_ids[i].as_str())
                }
            }
        }
    }
    /// Underlying participant identifier for `position` (maps both copies of a paired view
    /// back to their shared participant ID so nested splits remain participant- and cluster-disjoint).
    pub fn participant_id(&self, position: usize) -> Option<&'a str> {
        match self.mode {
            ViewMode::Standard => self.rows.get(position).map(|&i| self.ids[i].as_str()),
            ViewMode::Paired { .. } => {
                let m = self.rows.len();
                if m == 0 || position >= 2 * m {
                    None
                } else {
                    Some(self.ids[self.rows[position % m]].as_str())
                }
            }
        }
    }
    pub fn row_ids(&self) -> ViewRowIds<'_, 'a> {
        ViewRowIds {
            view: self,
            pos: 0,
            end: self.len(),
        }
    }
    fn resolve(&self, position: usize) -> Option<(usize, Option<f64>)> {
        match self.mode {
            ViewMode::Standard => self.rows.get(position).map(|&i| (i, None)),
            ViewMode::Paired { shifted, .. } => {
                let m = self.rows.len();
                if position < m {
                    Some((self.rows[position], None))
                } else {
                    let i = *self.rows.get(position - m)?;
                    Some((i, Some(shifted.get(i).copied().flatten()?)))
                }
            }
        }
    }

    /// Append this row's predictor values into `out` without a per-row allocation.
    pub fn push_features_into(&self, position: usize, out: &mut Vec<f64>) -> Option<()> {
        let (i, override_last) = self.resolve(position)?;
        let p = self.columns.len();
        let start = out.len();
        for (idx, col) in self.columns.iter().enumerate() {
            let val = if idx + 1 == p && override_last.is_some() {
                override_last
            } else {
                match col {
                    Column::Real(v) => v[i],
                    Column::Exposure(v) => v[i].map(f64::from),
                }
            };
            let Some(val) = val else {
                out.truncate(start);
                return None;
            };
            out.push(val);
        }
        Some(())
    }

    /// Compare a materialised row slice against this view row without allocating.
    pub fn row_matches(&self, position: usize, row: &[f64]) -> bool {
        let p = self.columns.len();
        if row.len() != p {
            return false;
        }
        let Some((i, override_last)) = self.resolve(position) else {
            return false;
        };
        for (idx, (col, &expected)) in self.columns.iter().zip(row).enumerate() {
            let actual = if idx + 1 == p && override_last.is_some() {
                override_last
            } else {
                match col {
                    Column::Real(v) => v[i],
                    Column::Exposure(v) => v[i].map(f64::from),
                }
            };
            if actual != Some(expected) {
                return false;
            }
        }
        true
    }

    pub fn features(&self, position: usize) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(self.columns.len());
        self.push_features_into(position, &mut out)?;
        Some(out)
    }
}

pub struct TrainingView<'a, S = Stage> {
    pub(crate) role: Role<S>,
    pub(crate) terminal: bool,
    pub(crate) predictors: PredictionView<'a>,
    pub(crate) response: Vec<f64>,
    pub(crate) weights: Vec<f64>,
}
impl<'a, S: Copy> TrainingView<'a, S> {
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }
    pub fn role(&self) -> Role<S> {
        self.role
    }
    pub fn exposure_domain(&self) -> &[i32] {
        self.predictors.domain
    }
    pub fn is_paired_exposure(&self) -> bool {
        self.predictors.is_paired()
    }
    pub fn predictors(&self) -> &PredictionView<'a> {
        &self.predictors
    }
    pub fn response(&self) -> &[f64] {
        &self.response
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}
pub struct ScoringView<'a, S = Stage>(pub(crate) TrainingView<'a, S>);

#[derive(Clone, Copy)]
enum StageOneTargets<'a> {
    ById(&'a BTreeMap<String, f64>),
    Ordered(&'a [f64], &'a str),
}
impl<'a, S: Copy> ScoringView<'a, S> {
    pub fn predictors(&self) -> &PredictionView<'a> {
        self.0.predictors()
    }
    pub fn response(&self) -> &[f64] {
        self.0.response()
    }
    pub fn weights(&self) -> &[f64] {
        self.0.weights()
    }
}

impl<'a, C: CohortIdentity> Partition<'a, C> {
    pub fn nested_folds(
        &self,
        folds: u16,
        root_seed: u64,
        context: &str,
    ) -> Result<FoldAssignment<'a, C>> {
        split(self.cohort, &self.train, folds, root_seed, context)
    }
}
impl<'a> Partition<'a> {
    fn features(
        &self,
        rows: &[usize],
        role: Role,
        require_response: bool,
        allow_empty: bool,
    ) -> Result<PredictionView<'a>> {
        let c = &self.cohort.columns;
        let t = role.stage();
        let mut names = c.history_map[t].clone();
        if !matches!(role, Role::Exposure(_)) {
            names.push(EXPOSURES[t].into());
        }
        let cols = names
            .iter()
            .map(|name| match EXPOSURES.iter().position(|x| x == name) {
                Some(stage) => Column::Exposure(&c.exposure[stage]),
                None => Column::Real(&c.covariates[name].values),
            })
            .collect();
        let risk = t + usize::from(require_response && matches!(role, Role::Outcome(_)));
        let rows: Vec<_> = rows
            .iter()
            .copied()
            .filter(|&i| c.observation_masks[risk][i])
            .collect();
        if rows.is_empty() && !allow_empty {
            return Err(DataError("empty risk set in partition"));
        }
        Ok(PredictionView {
            is_outcome: matches!(role, Role::Outcome(_)),
            domain: &c.exposure_domain,
            ids: &c.participant_id,
            rows,
            columns: cols,
            names,
            mode: ViewMode::Standard,
            shared: Some(&self.cohort.shared_rows),
        })
    }
    pub fn prediction(&self, role: Role) -> Result<PredictionView<'a>> {
        self.features(&self.validation, role, false, false)
    }
    /// Q1 requires explicit downstream targets keyed by participant in this partition.
    fn labelled(
        &self,
        rows: &[usize],
        role: Role,
        targets: Option<StageOneTargets<'_>>,
        allow_empty: bool,
    ) -> Result<TrainingView<'a>> {
        if targets.is_some() != (role == Role::Outcome(Stage::First)) {
            return Err(DataError("wrong target source for role"));
        }
        let predictors = self.features(rows, role, true, allow_empty)?;
        if let Some(StageOneTargets::Ordered(values, row_id_digest)) = targets {
            if values.len() != predictors.len()
                || ordered_digest(&ordered_sequence(predictors.row_ids())) != row_id_digest
            {
                return Err(DataError(
                    "stage-one targets differ from the partition risk set",
                ));
            }
        }
        let c = &self.cohort.columns;
        let mut response = Vec::with_capacity(predictors.len());
        let mut weights = Vec::with_capacity(predictors.len());
        for (position, &i) in predictors.rows.iter().enumerate() {
            let value = match role {
                Role::Exposure(t) => c.exposure[t.index()][i].map(f64::from),
                Role::Observation(t) => Some(if c.observation_masks[t.index() + 1][i] {
                    1.0
                } else {
                    0.0
                }),
                Role::Outcome(Stage::Second) => c.outcome[i],
                Role::Outcome(Stage::First) => match targets {
                    Some(StageOneTargets::ById(v)) => v.get(&c.participant_id[i]).copied(),
                    Some(StageOneTargets::Ordered(v, _)) => Some(v[position]),
                    None => None,
                },
            }
            .filter(|x| x.is_finite())
            .ok_or(DataError("missing or nonfinite task response"))?;
            response.push(value);
            weights.push(c.baseline_population_weight[i]);
        }
        Ok(TrainingView {
            role,
            terminal: role == Role::Outcome(Stage::Second),
            predictors,
            response,
            weights,
        })
    }
    pub fn training(
        &self,
        role: Role,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<TrainingView<'a>> {
        self.labelled(&self.train, role, targets.map(StageOneTargets::ById), false)
    }
    /// Stage-one targets for this training partition, in canonical reached-row order.
    pub fn stage_one_training(
        &self,
        targets: &[f64],
        row_id_digest: &str,
    ) -> Result<TrainingView<'a>> {
        self.labelled(
            &self.train,
            Role::Outcome(Stage::First),
            Some(StageOneTargets::Ordered(targets, row_id_digest)),
            false,
        )
    }
    pub fn scoring(
        &self,
        role: Role,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<ScoringView<'a>> {
        self.labelled(
            &self.validation,
            role,
            targets.map(StageOneTargets::ById),
            false,
        )
        .map(ScoringView)
    }
}

/// Select a side of an already realised split for prediction or SDR assembly.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Training,
    Validation,
}

#[derive(Clone, Copy)]
pub struct BaselineRow<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub weight: f64,
    pub observed: [bool; 3],
    pub exposure: [Option<i32>; 2],
    pub outcome: Option<f64>,
}
impl PreparedCohort {
    fn baseline_row(&self, i: usize) -> BaselineRow<'_> {
        let c = &self.columns;
        let observed = c.observation_masks.each_ref().map(|m| m[i]);
        BaselineRow {
            id: &c.participant_id[i],
            cluster: c.cluster_id.as_ref().map(|v| v[i].as_str()),
            weight: c.baseline_population_weight[i],
            observed,
            exposure: std::array::from_fn(|t| if observed[t] { c.exposure[t][i] } else { None }),
            outcome: if observed[2] { c.outcome[i] } else { None },
        }
    }
    pub fn baseline_rows(&self) -> impl Iterator<Item = BaselineRow<'_>> {
        self.canonical_rows.iter().map(|&i| self.baseline_row(i))
    }
    /// Include even masked source values, with every column aligned by participant identity.
    pub fn canonical_content_digest(&self) -> String {
        fn column<T: Serialize>(values: &[T], order: &[usize]) -> String {
            ordered_digest(&CanonicalColumn(values, order))
        }
        let c = &self.columns;
        let order = &self.canonical_rows;
        ordered_digest(&(
            column(&c.participant_id, order),
            c.cluster_id.as_ref().map(|v| column(v, order)),
            column(&c.baseline_population_weight, order),
            &c.exposure_domain,
            c.exposure.each_ref().map(|v| column(v, order)),
            c.covariates
                .iter()
                .map(|(name, v)| (name, v.available, column(&v.values, order)))
                .collect::<Vec<_>>(),
            &c.history_map,
            &c.weight_dependencies,
            c.observation_masks.each_ref().map(|v| column(v, order)),
            c.original_missingness
                .iter()
                .map(|(name, v)| (name, column(v, order)))
                .collect::<Vec<_>>(),
            c.observation_reason.each_ref().map(|v| column(v, order)),
            column(&c.outcome, order),
        ))
    }

    pub fn content_digest(&self) -> String {
        #[derive(Serialize)]
        struct CanonicalCovariate<'a> {
            available: Stage,
            values: CanonicalColumn<'a, Option<f64>>,
        }

        let c = &self.columns;
        let rows = &self.canonical_rows;
        ordered_digest(&CanonicalCohortColumns {
            participant_id: CanonicalColumn(&c.participant_id, rows),
            cluster_id: c.cluster_id.as_ref().map(|v| CanonicalColumn(v, rows)),
            baseline_population_weight: CanonicalColumn(&c.baseline_population_weight, rows),
            exposure_domain: &c.exposure_domain,
            exposure: canonical_columns(&c.exposure, rows),
            covariates: c
                .covariates
                .iter()
                .map(|(name, v)| {
                    (
                        name.as_str(),
                        CanonicalCovariate {
                            available: v.available,
                            values: CanonicalColumn(&v.values, rows),
                        },
                    )
                })
                .collect(),
            history_map: &c.history_map,
            weight_dependencies: &c.weight_dependencies,
            observation_masks: canonical_columns(&c.observation_masks, rows),
            original_missingness: c
                .original_missingness
                .iter()
                .map(|(name, v)| (name.as_str(), CanonicalColumn(v, rows)))
                .collect(),
            observation_reason: canonical_columns(&c.observation_reason, rows),
            outcome: CanonicalColumn(&c.outcome, rows),
        })
    }
}
impl<'a, C: CohortIdentity> Partition<'a, C> {
    pub(crate) fn rows(&self, side: Side) -> &[usize] {
        match side {
            Side::Training => &self.train,
            Side::Validation => &self.validation,
        }
    }
    pub fn row_ids(&self, side: Side) -> impl ExactSizeIterator<Item = &'a str> + Clone + '_ {
        self.rows(side)
            .iter()
            .map(|&i| self.cohort.participant_ids()[i].as_str())
    }
}
impl<'a> Partition<'a> {
    pub fn baseline_rows(
        &self,
        side: Side,
    ) -> impl ExactSizeIterator<Item = BaselineRow<'a>> + Clone + '_ {
        self.rows(side).iter().map(|&i| self.cohort.baseline_row(i))
    }
    /// An empty prediction risk set emits zero rows. Training still requires a nonempty risk set.
    pub fn predict_on(&self, side: Side, role: Role) -> Result<PredictionView<'a>> {
        self.features(self.rows(side), role, false, true)
    }
    pub fn score_rows(
        &self,
        role: Role,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<ScoringView<'a>> {
        self.labelled(
            &self.validation,
            role,
            targets.map(StageOneTargets::ById),
            true,
        )
        .map(ScoringView)
    }
}
pub fn assign_nested_folds<'a, C: CohortIdentity>(
    partition: &Partition<'a, C>,
    folds: u16,
    seed: u64,
    context: &str,
) -> Result<FoldAssignment<'a, C>> {
    partition.nested_folds(folds, seed, context)
}
