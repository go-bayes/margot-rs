//! Discrete-time survival and competing-risks cohort representation and fold-local views.
use crate::cohort::{
    canonical_columns, split, CanonicalColumn, CohortIdentity, Column, ViewMode,
};
use crate::multi_wave::{
    build_paired_ids, canonicalise_continuous_exposures, reserved_exposure_name, MultiWaveCovariate,
    MultiWaveRole, MAX_OCCASIONS,
};
use crate::rows::SharedRows;
use crate::*;
use margot_core::encoding::ordered_digest;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurvivalExitState {
    Active,
    Censored,
    AbsorbedEvent,
    AbsorbedCompeting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurvivalIntervalState {
    AtRiskObserved,
    AtRiskCensored,
    UnreachedCensored,
    AbsorbedEvent,
    AbsorbedCompeting,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurvivalCohortColumns {
    pub participant_id: Vec<String>,
    pub cluster_id: Option<Vec<String>>,
    pub baseline_population_weight: Vec<f64>,
    #[serde(default)]
    pub exposure_domain: Vec<i32>,
    #[serde(default)]
    pub exposure: Vec<Vec<Option<i32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_continuous: Option<Vec<Vec<Option<f64>>>>,
    pub covariates: BTreeMap<String, MultiWaveCovariate>,
    pub history_map: Vec<Vec<String>>,
    pub weight_dependencies: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub censoring_masks: Option<Vec<Vec<Option<bool>>>>,
    pub events: Vec<Vec<Option<u8>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub competing: Option<Vec<Vec<Option<u8>>>>,
}

#[derive(Serialize)]
struct CanonicalCovariate<'a> {
    available_occasion: usize,
    values: CanonicalColumn<'a, Option<f64>>,
}

pub struct SurvivalCohort {
    columns: SurvivalCohortColumns,
    canonical_rows: Vec<usize>,
    exposure_index: BTreeMap<String, usize>,
    paired_ids: [Vec<String>; 2],
    /// Entering interval `t` at risk: E_t.
    at_risk: Vec<Vec<bool>>,
    /// Observed through end of interval `t` while at risk: F_t = E_t * R_{t+1}.
    completed: Vec<Vec<bool>>,
    /// Per-interval carried-forward state for zero-reason diagnostics.
    states: Vec<Vec<SurvivalIntervalState>>,
    /// Validated 0/1 event indicator on `completed[t]` (0 otherwise).
    event_observed: Vec<Vec<u8>>,
    /// Validated 0/1 competing-event indicator on `completed[t]` (0 otherwise).
    competing_observed: Vec<Vec<u8>>,
    shared_rows: SharedRows,
}

pub struct SurvivalRow<'a> {
    pub row_index: usize,
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub weight: f64,
    pub at_risk: Vec<bool>,
    pub completed: Vec<bool>,
    pub states: Vec<SurvivalIntervalState>,
    pub event: Vec<u8>,
    pub competing: Vec<u8>,
    pub exposure: Vec<Option<i32>>,
    pub exposure_continuous: Vec<Option<f64>>,
}

pub type SurvivalPartition<'a> = Partition<'a, SurvivalCohort>;

impl SurvivalCohortColumns {
    pub fn occasions(&self) -> usize {
        self.events.len()
    }

    pub fn exposure_waves(&self) -> usize {
        self.exposure_continuous
            .as_ref()
            .map_or(self.exposure.len(), Vec::len)
    }

    pub fn is_continuous(&self) -> bool {
        self.exposure_continuous.is_some()
    }
}

impl SurvivalCohort {
    pub fn new(mut c: SurvivalCohortColumns) -> Result<Self> {
        canonicalise_continuous_exposures(&mut c.exposure_continuous);
        let n = c.participant_id.len();
        let tau = c.occasions();
        if !(1..=MAX_OCCASIONS).contains(&tau) {
            return Err(DataError("expected 1 to 64 survival intervals"));
        }
        let canonical_rows = canonical_participant_rows(&c.participant_id);
        if n == 0
            || c.participant_id.iter().any(String::is_empty)
            || canonical_rows
                .windows(2)
                .any(|p| c.participant_id[p[0]] == c.participant_id[p[1]])
        {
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
        if c.history_map.len() != tau || c.events.iter().any(|v| v.len() != n) {
            return Err(DataError("incomplete survival events or history_map"));
        }
        if let Some(comp) = &c.competing {
            if comp.len() != tau || comp.iter().any(|v| v.len() != n) {
                return Err(DataError("incomplete competing-event columns"));
            }
        }
        if let Some(masks) = &c.censoring_masks {
            if masks.len() != tau || masks.iter().any(|v| v.len() != n) {
                return Err(DataError("incomplete survival censoring masks"));
            }
        }

        let exposure_waves = c.exposure_waves();
        if exposure_waves > tau {
            return Err(DataError("exposure occasions cannot exceed survival intervals"));
        }
        let domain: BTreeSet<i32> = c.exposure_domain.iter().copied().collect();
        if let Some(cont) = &c.exposure_continuous {
            if !c.exposure_domain.is_empty() || !c.exposure.is_empty() {
                return Err(DataError(
                    "continuous exposure survival cohort must omit discrete exposure and exposure_domain",
                ));
            }
            if cont.is_empty() || cont.iter().any(|v| v.len() != n) {
                return Err(DataError("incomplete continuous exposure columns"));
            }
        } else if exposure_waves == 0 {
            if !c.exposure_domain.is_empty() {
                return Err(DataError(
                    "censoring-only survival cohort must omit exposure_domain",
                ));
            }
        } else {
            if c.exposure.iter().any(|v| v.len() != n) {
                return Err(DataError("incomplete discrete exposure columns"));
            }
            if domain.len() != c.exposure_domain.len() || domain.len() < 2 {
                return Err(DataError("empty, singleton or duplicate exposure domain"));
            }
        }

        let exposure_index: BTreeMap<String, usize> = (0..exposure_waves)
            .map(|t| (format!("A{}", t + 1), t))
            .collect();
        let masks_reserved: BTreeSet<String> = (1..=tau + 1).map(|t| format!("R{t}")).collect();
        let mut sources: BTreeSet<String> = exposure_index.keys().cloned().collect();
        for (name, col) in &c.covariates {
            if name.is_empty()
                || masks_reserved.contains(name)
                || reserved_exposure_name(name)
                || !sources.insert(name.clone())
                || ["participant_id", "cluster_id", "baseline_population_weight"]
                    .contains(&name.as_str())
                || !(1..=tau).contains(&col.available_occasion)
                || col.values.len() != n
                || col.values.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(DataError("invalid covariate name, availability or values"));
            }
        }
        if c.weight_dependencies
            .iter()
            .any(|name| !c.history_map[0].contains(name))
        {
            return Err(DataError("weight dependency missing from baseline history"));
        }

        // Validate history_map ordering and retention across all tau intervals.
        for (t, history) in c.history_map.iter().enumerate() {
            let names: BTreeSet<&String> = history.iter().collect();
            if names.len() != history.len()
                || history.iter().any(|name| {
                    exposure_index.get(name).is_none_or(|&j| j >= t)
                        && c.covariates
                            .get(name)
                            .is_none_or(|col| col.available_occasion > t + 1)
                })
            {
                return Err(DataError("duplicate, future or unknown history column"));
            }
            if t > 0 {
                if c.history_map[t - 1]
                    .iter()
                    .any(|name| !names.contains(name))
                {
                    return Err(DataError("history must retain prior history"));
                }
                if t <= exposure_waves && !names.contains(&format!("A{t}")) {
                    return Err(DataError("history must retain prior exposure"));
                }
            }
        }

        // Inductive state transition validation per participant across t = 0..tau.
        let mut at_risk = vec![vec![false; n]; tau];
        let mut completed = vec![vec![false; n]; tau];
        let mut states = vec![vec![SurvivalIntervalState::UnreachedCensored; n]; tau];
        let mut event_observed = vec![vec![0u8; n]; tau];
        let mut competing_observed = vec![vec![0u8; n]; tau];
        let history_covs: Vec<Vec<&MultiWaveCovariate>> = c
            .history_map
            .iter()
            .map(|h| {
                h.iter()
                    .filter_map(|name| c.covariates.get(name))
                    .collect()
            })
            .collect();

        for i in 0..n {
            let mut exit = SurvivalExitState::Active;
            for t in 0..tau {
                match exit {
                    SurvivalExitState::Active => {
                        at_risk[t][i] = true;
                        if history_covs[t].iter().any(|col| col.values[i].is_none()) {
                            return Err(DataError("missing at-risk history covariate"));
                        }
                        if t < exposure_waves {
                            if let Some(cont) = &c.exposure_continuous {
                                if !cont[t][i].is_some_and(f64::is_finite) {
                                    return Err(DataError(
                                        "missing or nonfinite at-risk continuous exposure",
                                    ));
                                }
                            } else if !c.exposure[t][i].is_some_and(|v| domain.contains(&v)) {
                                return Err(DataError(
                                    "missing or out-of-domain at-risk discrete exposure",
                                ));
                            }
                        }
                        let r_next = match &c.censoring_masks {
                            None => true,
                            Some(masks) => masks[t][i].ok_or(DataError(
                                "missing censoring mask on at-risk interval",
                            ))?,
                        };
                        if !r_next {
                            if c.events[t][i].is_some()
                                || c.competing.as_ref().is_some_and(|comp| comp[t][i].is_some())
                            {
                                return Err(DataError(
                                    "event or competing indicator must be missing when censored at that interval",
                                ));
                            }
                            states[t][i] = SurvivalIntervalState::AtRiskCensored;
                            exit = SurvivalExitState::Censored;
                        } else {
                            let y = c.events[t][i]
                                .ok_or(DataError("missing event indicator on observed interval"))?;
                            if y > 1 {
                                return Err(DataError("event indicator must be 0 or 1"));
                            }
                            let d = match &c.competing {
                                None => 0u8,
                                Some(comp) => {
                                    let val = comp[t][i].ok_or(DataError(
                                        "missing competing-event indicator on observed interval",
                                    ))?;
                                    if val > 1 {
                                        return Err(DataError(
                                            "competing-event indicator must be 0 or 1",
                                        ));
                                    }
                                    val
                                }
                            };
                            if y == 1 && d == 1 {
                                return Err(DataError(
                                    "simultaneous event and competing event in the same interval",
                                ));
                            }
                            completed[t][i] = true;
                            states[t][i] = SurvivalIntervalState::AtRiskObserved;
                            event_observed[t][i] = y;
                            competing_observed[t][i] = d;
                            if y == 1 {
                                exit = SurvivalExitState::AbsorbedEvent;
                            } else if d == 1 {
                                exit = SurvivalExitState::AbsorbedCompeting;
                            }
                        }
                    }
                    SurvivalExitState::Censored => {
                        states[t][i] = SurvivalIntervalState::UnreachedCensored;
                        if c.censoring_masks
                            .as_ref()
                            .is_some_and(|masks| masks[t][i] == Some(true))
                        {
                            return Err(DataError("non-monotone censoring before absorption"));
                        }
                        if c.events[t][i].is_some_and(|v| v > 1)
                            || c.competing
                                .as_ref()
                                .is_some_and(|comp| comp[t][i].is_some_and(|v| v > 1))
                        {
                            return Err(DataError("event or competing indicator must be 0 or 1"));
                        }
                    }
                    SurvivalExitState::AbsorbedEvent => {
                        states[t][i] = SurvivalIntervalState::AbsorbedEvent;
                        if c.events[t][i].is_some_and(|v| v != 1) {
                            return Err(DataError(
                                "post-absorption event reversal or invalid indicator",
                            ));
                        }
                        if c.competing
                            .as_ref()
                            .is_some_and(|comp| comp[t][i].is_some_and(|v| v != 0))
                        {
                            return Err(DataError(
                                "post-absorption competing event contradicts prior event",
                            ));
                        }
                    }
                    SurvivalExitState::AbsorbedCompeting => {
                        states[t][i] = SurvivalIntervalState::AbsorbedCompeting;
                        if c.events[t][i].is_some_and(|v| v != 0) {
                            return Err(DataError(
                                "post-absorption event contradicts prior competing event",
                            ));
                        }
                        if c.competing
                            .as_ref()
                            .is_some_and(|comp| comp[t][i].is_some_and(|v| v != 1))
                        {
                            return Err(DataError(
                                "post-absorption competing-event reversal or invalid indicator",
                            ));
                        }
                    }
                }
            }
        }

        let paired_ids = build_paired_ids(&c.participant_id, c.exposure_continuous.is_some());
        Ok(Self {
            columns: c,
            canonical_rows,
            exposure_index,
            paired_ids,
            at_risk,
            completed,
            states,
            event_observed,
            competing_observed,
            shared_rows: SharedRows::default(),
        })
    }

    pub fn occasions(&self) -> usize {
        self.columns.occasions()
    }

    pub fn exposure_waves(&self) -> usize {
        self.columns.exposure_waves()
    }

    pub fn has_competing(&self) -> bool {
        self.columns.competing.is_some()
    }

    pub fn is_continuous(&self) -> bool {
        self.columns.is_continuous()
    }

    pub fn exposure_domain(&self) -> &[i32] {
        &self.columns.exposure_domain
    }

    pub fn has_any_at_risk(&self, t: usize) -> bool {
        self.at_risk.get(t).is_some_and(|m| m.iter().any(|&v| v))
    }

    pub fn resolve_continuous_policy(&self, input: &PolicyInput) -> Result<ContinuousPolicy> {
        let cont = self
            .columns
            .exposure_continuous
            .as_deref()
            .ok_or(DataError("survival cohort does not have continuous exposures"))?;
        ContinuousPolicy::resolve(
            cont,
            &self.at_risk[..cont.len()],
            &self.columns.baseline_population_weight,
            &self.canonical_rows,
            input,
        )
    }

    pub fn content_digest(&self) -> String {
        let c = &self.columns;
        let rows = &self.canonical_rows;
        let covariates: BTreeMap<&str, CanonicalCovariate<'_>> = c
            .covariates
            .iter()
            .map(|(name, v)| {
                (
                    name.as_str(),
                    CanonicalCovariate {
                        available_occasion: v.available_occasion,
                        values: CanonicalColumn(&v.values, rows),
                    },
                )
            })
            .collect();
        ordered_digest(&(
            "survival_cohort_v1",
            CanonicalColumn(&c.participant_id, rows),
            c.cluster_id.as_deref().map(|v| CanonicalColumn(v, rows)),
            CanonicalColumn(&c.baseline_population_weight, rows),
            &c.exposure_domain,
            canonical_columns(&c.exposure, rows),
            c.exposure_continuous
                .as_deref()
                .map(|v| canonical_columns(v, rows)),
            covariates,
            &c.history_map,
            &c.weight_dependencies,
            canonical_columns(&self.at_risk, rows),
            canonical_columns(&self.completed, rows),
            canonical_columns(&self.event_observed, rows),
            c.competing
                .is_some()
                .then(|| canonical_columns(&self.competing_observed, rows)),
        ))
    }

    pub fn assign_folds(&self, folds: u16, seed: u64) -> Result<FoldAssignment<'_, Self>> {
        split(self, &self.canonical_rows, folds, seed, "outer")
    }

    fn row(&self, i: usize) -> SurvivalRow<'_> {
        let c = &self.columns;
        let tau = self.occasions();
        let t_a = self.exposure_waves();
        SurvivalRow {
            row_index: i,
            id: &c.participant_id[i],
            cluster: c.cluster_id.as_deref().map(|v| v[i].as_str()),
            weight: c.baseline_population_weight[i],
            at_risk: (0..tau).map(|t| self.at_risk[t][i]).collect(),
            completed: (0..tau).map(|t| self.completed[t][i]).collect(),
            states: (0..tau).map(|t| self.states[t][i]).collect(),
            event: (0..tau).map(|t| self.event_observed[t][i]).collect(),
            competing: (0..tau).map(|t| self.competing_observed[t][i]).collect(),
            exposure: (0..t_a)
                .map(|t| {
                    if self.at_risk[t][i] && !self.is_continuous() {
                        c.exposure[t][i]
                    } else {
                        None
                    }
                })
                .collect(),
            exposure_continuous: (0..t_a)
                .map(|t| {
                    if self.at_risk[t][i] {
                        c.exposure_continuous.as_ref().and_then(|v| v[t][i])
                    } else {
                        None
                    }
                })
                .collect(),
        }
    }

    pub fn baseline_rows(&self) -> impl Iterator<Item = SurvivalRow<'_>> {
        self.canonical_rows.iter().map(|&i| self.row(i))
    }
}

impl CohortIdentity for SurvivalCohort {
    type Occasion = usize;

    fn participant_ids(&self) -> &[String] {
        &self.columns.participant_id
    }

    fn cluster_ids(&self) -> Option<&[String]> {
        self.columns.cluster_id.as_deref()
    }
}

impl<'a> Partition<'a, SurvivalCohort> {
    pub fn baseline_rows(&self, side: Side) -> impl Iterator<Item = SurvivalRow<'a>> + '_ {
        self.rows(side).iter().map(|&i| self.cohort.row(i))
    }

    pub fn has_at_risk(&self, side: Side, t: usize) -> bool {
        let risk = &self.cohort.at_risk[t];
        self.rows(side).iter().any(|&i| risk[i])
    }

    pub fn has_completed(&self, side: Side, t: usize) -> bool {
        let comp = &self.cohort.completed[t];
        self.rows(side).iter().any(|&i| comp[i])
    }

    fn view(&self, side: Side, role: MultiWaveRole, labelled: bool) -> Result<PredictionView<'a>> {
        let c = &self.cohort.columns;
        let t_a = self.cohort.exposure_waves();
        let t = match role {
            Role::Exposure(t) | Role::Observation(t) | Role::Outcome(t) => t,
        };
        if matches!(role, Role::Exposure(_)) && t >= t_a {
            return Err(DataError("exposure role requested beyond exposure_waves"));
        }
        let mut names = c
            .history_map
            .get(t)
            .ok_or(DataError("unknown survival interval"))?
            .clone();
        if t < t_a && (!matches!(role, Role::Exposure(_)) || self.cohort.is_continuous()) {
            names.push(format!("A{}", t + 1));
        }
        let columns = names
            .iter()
            .map(|name| match self.cohort.exposure_index.get(name) {
                Some(&j) => match &c.exposure_continuous {
                    Some(cont) => Column::Real(&cont[j]),
                    None => Column::Exposure(&c.exposure[j]),
                },
                None => Column::Real(&c.covariates[name].values),
            })
            .collect();
        let is_outcome = matches!(role, Role::Outcome(_));
        let risk = if labelled && is_outcome {
            &self.cohort.completed[t]
        } else {
            &self.cohort.at_risk[t]
        };
        let rows = self
            .rows(side)
            .iter()
            .copied()
            .filter(|&i| risk[i])
            .collect();
        Ok(PredictionView {
            is_outcome,
            domain: &c.exposure_domain,
            ids: &c.participant_id,
            names,
            columns,
            rows,
            mode: ViewMode::Standard,
            shared: Some(&self.cohort.shared_rows),
        })
    }

    pub fn predict_on(&self, side: Side, role: MultiWaveRole) -> Result<PredictionView<'a>> {
        self.view(side, role, false)
    }

    pub fn training_view(
        &self,
        side: Side,
        role: MultiWaveRole,
        targets: Option<&BTreeMap<String, f64>>,
        horizon_terminal: bool,
    ) -> Result<TrainingView<'a, usize>> {
        if matches!(role, Role::Exposure(_)) && self.cohort.is_continuous() {
            return Err(DataError(
                "continuous exposure cohorts require paired density-ratio views",
            ));
        }
        let predictors = self.view(side, role, true)?;
        if side == Side::Training && predictors.is_empty() {
            return Err(DataError("empty survival training risk set"));
        }
        let is_outcome = matches!(role, Role::Outcome(_));
        if targets.is_some() != (is_outcome && !horizon_terminal) {
            return Err(DataError("wrong target source for survival role"));
        }
        let c = &self.cohort.columns;
        let mut response = Vec::with_capacity(predictors.len());
        let mut weights = Vec::with_capacity(predictors.len());
        for &i in &predictors.rows {
            let value = match role {
                Role::Exposure(t) => c.exposure[t][i].map(f64::from),
                Role::Observation(t) => Some(if self.cohort.completed[t][i] { 1.0 } else { 0.0 }),
                Role::Outcome(t) if horizon_terminal => {
                    Some(f64::from(self.cohort.event_observed[t][i]))
                }
                Role::Outcome(_) => targets.and_then(|map| map.get(&c.participant_id[i]).copied()),
            }
            .filter(|x| x.is_finite())
            .ok_or(DataError("missing or nonfinite survival task response"))?;
            response.push(value);
            weights.push(c.baseline_population_weight[i]);
        }
        Ok(TrainingView {
            role,
            terminal: is_outcome && horizon_terminal,
            predictors,
            response,
            weights,
        })
    }

    pub fn scoring_view(
        &self,
        role: MultiWaveRole,
        targets: Option<&BTreeMap<String, f64>>,
        horizon_terminal: bool,
    ) -> Result<ScoringView<'a, usize>> {
        self.training_view(Side::Validation, role, targets, horizon_terminal)
            .map(ScoringView)
    }

    pub fn paired_exposure_scoring(
        &self,
        t: usize,
        shifted: &'a [Option<f64>],
    ) -> Result<ScoringView<'a, usize>> {
        self.paired_exposure_training(Side::Validation, t, shifted, false)
            .map(ScoringView)
    }

    pub fn paired_exposure_training(
        &self,
        side: Side,
        t: usize,
        shifted: &'a [Option<f64>],
        require_nonempty: bool,
    ) -> Result<TrainingView<'a, usize>> {
        if !self.cohort.is_continuous() {
            return Err(DataError(
                "paired exposure view requires a continuous exposure survival cohort",
            ));
        }
        if t >= self.cohort.exposure_waves() {
            return Err(DataError("exposure role requested beyond exposure_waves"));
        }
        if shifted.len() != self.cohort.columns.participant_id.len() {
            return Err(DataError(
                "shifted exposure length differs from participant count",
            ));
        }
        let mut predictors = self.view(side, Role::Exposure(t), false)?;
        if require_nonempty && predictors.is_empty() {
            return Err(DataError("empty survival training risk set"));
        }
        let m = predictors.rows.len();
        for &i in &predictors.rows {
            if !shifted[i].is_some_and(f64::is_finite) {
                return Err(DataError("missing or nonfinite shifted exposure"));
            }
        }
        predictors.mode = ViewMode::Paired {
            shifted,
            copy0_ids: &self.cohort.paired_ids[0],
            copy1_ids: &self.cohort.paired_ids[1],
        };
        let mut response = Vec::with_capacity(m * 2);
        response.resize(m, 0.0);
        response.resize(m * 2, 1.0);
        let mut weights = Vec::with_capacity(m * 2);
        for &i in &predictors.rows {
            weights.push(self.cohort.columns.baseline_population_weight[i]);
        }
        for &i in &predictors.rows {
            weights.push(self.cohort.columns.baseline_population_weight[i]);
        }
        Ok(TrainingView {
            role: Role::Exposure(t),
            terminal: false,
            predictors,
            response,
            weights,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cohort() -> SurvivalCohortColumns {
        SurvivalCohortColumns {
            participant_id: vec!["p1".into(), "p2".into(), "p3".into(), "p4".into()],
            cluster_id: None,
            baseline_population_weight: vec![1.0, 2.0, 1.5, 0.5],
            exposure_domain: vec![0, 1],
            exposure: vec![
                vec![Some(0), Some(1), Some(0), Some(1)],
                vec![Some(1), None, None, None],
            ],
            exposure_continuous: None,
            covariates: BTreeMap::from([
                (
                    "W1".into(),
                    MultiWaveCovariate {
                        available_occasion: 1,
                        values: vec![Some(0.1), Some(0.2), Some(0.3), Some(0.4)],
                    },
                ),
                (
                    "L2".into(),
                    MultiWaveCovariate {
                        available_occasion: 2,
                        values: vec![Some(1.0), None, None, None],
                    },
                ),
            ]),
            history_map: vec![
                vec!["W1".into()],
                vec!["W1".into(), "A1".into(), "L2".into()],
            ],
            weight_dependencies: vec!["W1".into()],
            censoring_masks: Some(vec![
                vec![Some(true), Some(true), Some(true), Some(false)],
                vec![Some(true), None, None, Some(false)],
            ]),
            events: vec![
                vec![Some(0), Some(1), Some(0), None],
                vec![Some(1), Some(1), None, None],
            ],
            competing: Some(vec![
                vec![Some(0), Some(0), Some(1), None],
                vec![Some(0), None, Some(1), None],
            ]),
        }
    }

    #[test]
    fn inductive_states_handle_event_competing_and_censoring_exits() {
        let cohort = SurvivalCohort::new(base_cohort()).unwrap();
        let rows: Vec<_> = cohort.baseline_rows().collect();
        // p1: survived interval 1, event at interval 2
        assert_eq!(rows[0].at_risk, vec![true, true]);
        assert_eq!(rows[0].completed, vec![true, true]);
        assert_eq!(rows[0].event, vec![0, 1]);
        // p2: event at interval 1 -> absorbed at interval 2 even with NA L2/A2/R3/D2
        assert_eq!(rows[1].at_risk, vec![true, false]);
        assert_eq!(rows[1].completed, vec![true, false]);
        assert_eq!(
            rows[1].states,
            vec![
                SurvivalIntervalState::AtRiskObserved,
                SurvivalIntervalState::AbsorbedEvent
            ]
        );
        // p3: competing event at interval 1 -> absorbed at interval 2
        assert_eq!(rows[2].at_risk, vec![true, false]);
        assert_eq!(
            rows[2].states,
            vec![
                SurvivalIntervalState::AtRiskObserved,
                SurvivalIntervalState::AbsorbedCompeting
            ]
        );
        // p4: censored at interval 1
        assert_eq!(rows[3].at_risk, vec![true, false]);
        assert_eq!(rows[3].completed, vec![false, false]);
        assert_eq!(
            rows[3].states,
            vec![
                SurvivalIntervalState::AtRiskCensored,
                SurvivalIntervalState::UnreachedCensored
            ]
        );
    }

    #[test]
    fn rejects_simultaneous_event_competing_and_death_coded_as_censoring() {
        let mut tie = base_cohort();
        tie.events[0][0] = Some(1);
        tie.competing.as_mut().unwrap()[0][0] = Some(1);
        assert!(SurvivalCohort::new(tie).is_err());

        let mut death_censored = base_cohort();
        death_censored.events[0][3] = Some(1);
        assert!(SurvivalCohort::new(death_censored).is_err());

        let mut reversal = base_cohort();
        reversal.events[1][1] = Some(0);
        assert!(SurvivalCohort::new(reversal).is_err());

        let mut reentry = base_cohort();
        reentry.censoring_masks.as_mut().unwrap()[1][3] = Some(true);
        assert!(SurvivalCohort::new(reentry).is_err());
    }
}
