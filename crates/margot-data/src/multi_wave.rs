//! Indexed cohort and fold-local views for schema version two.
use crate::cohort::{
    canonical_columns, check_transition, split, CanonicalCohortColumns, CanonicalColumn, Column,
};
use crate::*;
use margot_core::encoding::ordered_digest;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_OCCASIONS: usize = 64;
pub type MultiWaveRole = Role<usize>;
pub type MultiWavePartition<'a> = Partition<'a, MultiWaveCohort>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveCovariate {
    pub available_occasion: usize,
    pub values: Vec<Option<f64>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveCohortColumns {
    pub participant_id: Vec<String>,
    pub cluster_id: Option<Vec<String>>,
    pub baseline_population_weight: Vec<f64>,
    pub exposure_domain: Vec<i32>,
    pub exposure: Vec<Vec<Option<i32>>>,
    pub covariates: BTreeMap<String, MultiWaveCovariate>,
    pub history_map: Vec<Vec<String>>,
    pub weight_dependencies: Vec<String>,
    pub observation_masks: Vec<Vec<bool>>,
    pub original_missingness: BTreeMap<String, Vec<Missingness>>,
    pub observation_reason: Vec<Vec<ObservationReason>>,
    pub outcome: Vec<Option<f64>>,
}

#[derive(Clone)]
pub struct MultiWaveCohort {
    columns: MultiWaveCohortColumns,
    canonical_rows: Vec<usize>,
    exposure_index: BTreeMap<String, usize>,
}

impl CohortIdentity for MultiWaveCohort {
    type Occasion = usize;
    fn participant_ids(&self) -> &[String] {
        &self.columns.participant_id
    }
    fn cluster_ids(&self) -> Option<&[String]> {
        self.columns.cluster_id.as_deref()
    }
}

impl MultiWaveCohort {
    pub fn new(c: MultiWaveCohortColumns) -> Result<Self> {
        let waves = c.exposure.len();
        let n = c.participant_id.len();
        if !(2..=MAX_OCCASIONS).contains(&waves)
            || c.history_map.len() != waves
            || c.observation_masks.len() != waves + 1
            || c.observation_reason.len() != waves
        {
            return Err(DataError("expected 2 to 64 exposures, one history and reason per occasion, and one additional terminal mask"));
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
        let domain: BTreeSet<_> = c.exposure_domain.iter().collect();
        if domain.len() != c.exposure_domain.len() || domain.is_empty() {
            return Err(DataError("empty or duplicate exposure domain"));
        }
        let exposure_index: BTreeMap<_, _> =
            (0..waves).map(|t| (format!("A{}", t + 1), t)).collect();
        let mut sources: BTreeSet<_> = exposure_index.keys().cloned().collect();
        sources.insert("Y".into());
        let masks: BTreeSet<_> = (1..=waves + 1).map(|t| format!("R{t}")).collect();
        for (name, col) in &c.covariates {
            if name.is_empty()
                || masks.contains(name)
                || !sources.insert(name.clone())
                || ["participant_id", "cluster_id", "baseline_population_weight"]
                    .contains(&name.as_str())
                || !(1..=waves).contains(&col.available_occasion)
                || col.values.len() != n
                || col.values.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(DataError("invalid covariate name, availability or values"));
            }
        }
        if !sources.iter().eq(c.original_missingness.keys())
            || c.original_missingness.values().any(|v| v.len() != n)
            || c.exposure.iter().any(|v| v.len() != n)
            || c.observation_masks.iter().any(|v| v.len() != n)
            || c.observation_reason.iter().any(|v| v.len() != n)
            || c.outcome.len() != n
        {
            return Err(DataError("incomplete columns or source missingness"));
        }
        if c.weight_dependencies
            .iter()
            .any(|name| !c.history_map[0].contains(name))
        {
            return Err(DataError("weight dependency missing from baseline history"));
        }
        if c.observation_masks[0].contains(&false) {
            return Err(DataError("baseline mask must be true"));
        }
        for (t, history) in c.history_map.iter().enumerate() {
            let names: BTreeSet<_> = history.iter().collect();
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
            if t > 0
                && (!names.contains(&format!("A{t}"))
                    || c.history_map[t - 1]
                        .iter()
                        .any(|name| !names.contains(name)))
            {
                return Err(DataError("history must retain prior history and exposure"));
            }
            let covariates: Vec<_> = history
                .iter()
                .filter_map(|name| c.covariates.get(name))
                .collect();
            let missing = &c.original_missingness[&format!("A{}", t + 1)];
            for (i, &reached) in c.observation_masks[t].iter().enumerate() {
                let observed = c.observation_masks[t + 1][i];
                if observed && !reached {
                    return Err(DataError("non-monotone observation masks"));
                }
                check_transition(reached, observed, c.observation_reason[t][i])?;
                if c.exposure[t][i].is_some_and(|v| !domain.contains(&v))
                    || reached
                        && (c.exposure[t][i].is_none() || missing[i] != Missingness::Recorded)
                {
                    return Err(DataError("invalid or missing reached exposure"));
                }
                if reached && covariates.iter().any(|col| col.values[i].is_none()) {
                    return Err(DataError("missing reached history"));
                }
            }
        }
        for (i, &observed) in c.observation_masks[waves].iter().enumerate() {
            if c.outcome[i].is_some() != observed
                || c.outcome[i].is_some_and(|y| !y.is_finite())
                || observed && c.original_missingness["Y"][i] != Missingness::Recorded
            {
                return Err(DataError(
                    "outcome must be finite and present exactly on observed terminal rows",
                ));
            }
        }
        Ok(Self {
            columns: c,
            canonical_rows,
            exposure_index,
        })
    }

    pub fn validate_terminal(
        reached: &[bool],
        observed: &[bool],
        reasons: &[ObservationReason],
        outcome: &[Option<f64>],
        missingness: &[Missingness],
    ) -> Result<()> {
        crate::cohort::validate_endpoint(
            reached,
            observed,
            reasons,
            outcome,
            missingness,
            "outcome present on an unobserved terminal row",
        )
    }

    /// Replace only the endpoint columns, retaining shared histories and row order.
    pub fn with_terminal(
        mut self,
        observed: Vec<bool>,
        reasons: Vec<ObservationReason>,
        outcome: Vec<Option<f64>>,
        missingness: Vec<Missingness>,
    ) -> Result<Self> {
        let waves = self.occasions();
        Self::validate_terminal(
            &self.columns.observation_masks[waves - 1],
            &observed,
            &reasons,
            &outcome,
            &missingness,
        )?;
        self.columns.observation_masks[waves] = observed;
        self.columns.observation_reason[waves - 1] = reasons;
        self.columns.outcome = outcome;
        self.columns
            .original_missingness
            .insert("Y".into(), missingness);
        Ok(self)
    }

    pub fn occasions(&self) -> usize {
        self.columns.exposure.len()
    }
    pub fn exposure_domain(&self) -> &[i32] {
        &self.columns.exposure_domain
    }
    pub fn observed_outcomes(&self) -> impl Iterator<Item = f64> + '_ {
        self.columns.outcome.iter().flatten().copied()
    }
    pub fn content_digest(&self) -> String {
        #[derive(Serialize)]
        struct CanonicalCovariate<'a> {
            available_occasion: usize,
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
                            available_occasion: v.available_occasion,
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
    pub fn assign_folds(&self, folds: u16, seed: u64) -> Result<FoldAssignment<'_, Self>> {
        split(self, &self.canonical_rows, folds, seed, "outer")
    }
    fn row(&self, i: usize) -> MultiWaveRow<'_> {
        let c = &self.columns;
        MultiWaveRow {
            id: &c.participant_id[i],
            cluster: c.cluster_id.as_ref().map(|v| v[i].as_str()),
            weight: c.baseline_population_weight[i],
            observed: c.observation_masks.iter().map(|v| v[i]).collect(),
            exposure: c
                .exposure
                .iter()
                .zip(&c.observation_masks)
                .map(|(x, r)| x[i].filter(|_| r[i]))
                .collect(),
            outcome: c.outcome[i],
        }
    }
    pub fn baseline_rows(&self) -> impl Iterator<Item = MultiWaveRow<'_>> {
        self.canonical_rows.iter().map(|&i| self.row(i))
    }
}

pub struct MultiWaveRow<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub weight: f64,
    pub observed: Vec<bool>,
    pub exposure: Vec<Option<i32>>,
    pub outcome: Option<f64>,
}

impl<'a> Partition<'a, MultiWaveCohort> {
    /// All earlier fitting risk sets contain the observed terminal rows.
    pub fn has_terminal_response(&self, side: Side) -> bool {
        let terminal = &self.cohort.columns.observation_masks[self.cohort.occasions()];
        self.rows(side).iter().any(|&i| terminal[i])
    }
    pub fn has_terminal_training_response(&self) -> bool {
        self.has_terminal_response(Side::Training)
    }
    pub fn baseline_rows(&self, side: Side) -> impl Iterator<Item = MultiWaveRow<'a>> + '_ {
        self.rows(side).iter().map(|&i| self.cohort.row(i))
    }

    fn view(&self, side: Side, role: MultiWaveRole, labelled: bool) -> Result<PredictionView<'a>> {
        let t = match role {
            Role::Exposure(t) | Role::Observation(t) | Role::Outcome(t) => t,
        };
        let c = &self.cohort.columns;
        let mut names = c
            .history_map
            .get(t)
            .ok_or(DataError("unknown occasion"))?
            .clone();
        if !matches!(role, Role::Exposure(_)) {
            names.push(format!("A{}", t + 1));
        }
        let columns = names
            .iter()
            .map(|name| match self.cohort.exposure_index.get(name) {
                Some(&j) => Column::Exposure(&c.exposure[j]),
                None => Column::Real(&c.covariates[name].values),
            })
            .collect();
        let is_outcome = matches!(role, Role::Outcome(_));
        let risk = &c.observation_masks[t + usize::from(labelled && is_outcome)];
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
        })
    }

    pub fn predict_on(&self, side: Side, role: MultiWaveRole) -> Result<PredictionView<'a>> {
        self.view(side, role, false)
    }

    fn labels(
        &self,
        side: Side,
        role: MultiWaveRole,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<TrainingView<'a, usize>> {
        let predictors = self.view(side, role, true)?;
        if side == Side::Training && predictors.is_empty() {
            return Err(DataError("empty training risk set"));
        }
        let terminal = role == Role::Outcome(self.cohort.occasions() - 1);
        if targets.is_some() != (matches!(role, Role::Outcome(_)) && !terminal) {
            return Err(DataError("wrong target source for role"));
        }
        let c = &self.cohort.columns;
        let mut response = Vec::with_capacity(predictors.len());
        let mut weights = Vec::with_capacity(predictors.len());
        for &i in &predictors.rows {
            let value = match role {
                Role::Exposure(t) => c.exposure[t][i].map(f64::from),
                Role::Observation(t) => Some(f64::from(u8::from(c.observation_masks[t + 1][i]))),
                Role::Outcome(_) if terminal => c.outcome[i],
                Role::Outcome(_) => targets.and_then(|m| m.get(&c.participant_id[i]).copied()),
            };
            response.push(
                value
                    .filter(|v| v.is_finite())
                    .ok_or(DataError("missing or nonfinite task response"))?,
            );
            weights.push(c.baseline_population_weight[i]);
        }
        Ok(TrainingView {
            role,
            terminal,
            predictors,
            response,
            weights,
        })
    }

    pub fn training(
        &self,
        role: MultiWaveRole,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<TrainingView<'a, usize>> {
        self.labels(Side::Training, role, targets)
    }

    pub fn score_rows(
        &self,
        role: MultiWaveRole,
        targets: Option<&BTreeMap<String, f64>>,
    ) -> Result<ScoringView<'a, usize>> {
        self.labels(Side::Validation, role, targets)
            .map(ScoringView)
    }
}
