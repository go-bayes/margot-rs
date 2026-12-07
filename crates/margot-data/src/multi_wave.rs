//! Indexed cohort and fold-local views for schema version two.
use crate::cohort::{
    canonical_columns, check_transition, split, CanonicalCohortColumns, CanonicalColumn, Column,
    ViewMode,
};
use crate::policy::canonical_f64;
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
    #[serde(default)]
    pub exposure_domain: Vec<i32>,
    #[serde(default)]
    pub exposure: Vec<Vec<Option<i32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_continuous: Option<Vec<Vec<Option<f64>>>>,
    pub covariates: BTreeMap<String, MultiWaveCovariate>,
    pub history_map: Vec<Vec<String>>,
    pub weight_dependencies: Vec<String>,
    pub observation_masks: Vec<Vec<bool>>,
    #[serde(default)]
    pub original_missingness: BTreeMap<String, Vec<Missingness>>,
    #[serde(default)]
    pub observation_reason: Vec<Vec<ObservationReason>>,
    pub outcome: Vec<Option<f64>>,
}

pub(crate) struct ExposurePrefix<'a> {
    pub participant_id: &'a [String],
    pub cluster_id: Option<&'a [String]>,
    pub baseline_population_weight: &'a [f64],
    pub exposure_domain: &'a [i32],
    pub exposure: &'a [Vec<Option<i32>>],
    pub exposure_continuous: Option<&'a [Vec<Option<f64>>]>,
    pub covariates: &'a BTreeMap<String, MultiWaveCovariate>,
    pub history_map: &'a [Vec<String>],
    pub weight_dependencies: &'a [String],
    pub observation_masks: &'a [Vec<bool>],
    pub original_missingness: &'a BTreeMap<String, Vec<Missingness>>,
    pub observation_reason: &'a [Vec<ObservationReason>],
}

pub(crate) fn canonicalise_continuous_exposures(cols: &mut Option<Vec<Vec<Option<f64>>>>) {
    if let Some(waves) = cols.as_mut() {
        for wave in waves {
            for value in wave.iter_mut().flatten() {
                *value = canonical_f64(*value);
            }
        }
    }
}

pub(crate) fn build_paired_ids(ids: &[String], continuous: bool) -> [Vec<String>; 2] {
    if !continuous {
        return [Vec::new(), Vec::new()];
    }
    let copy0 = ids.iter().map(|id| format!("0:{id}")).collect();
    let copy1 = ids.iter().map(|id| format!("1:{id}")).collect();
    [copy0, copy1]
}

#[derive(Serialize)]
struct CanonicalCovariate<'a> {
    available_occasion: usize,
    values: CanonicalColumn<'a, Option<f64>>,
}

type ExposureIndex = BTreeMap<String, usize>;

pub(crate) fn reserved_exposure_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "y" | "outcome"
            | "outcome_kind"
            | "terminal"
            | "stage_one"
            | "final_mask"
            | "observation_final"
            | "final_observation_reason"
    ) || name
        .strip_prefix(['a', 'r'])
        .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
}

impl<'a> ExposurePrefix<'a> {
    pub fn waves(&self) -> usize {
        self.exposure_continuous
            .map_or(self.exposure.len(), |v| v.len())
    }

    pub fn is_continuous(&self) -> bool {
        self.exposure_continuous.is_some()
    }

    pub fn validate(&self, terminal: bool) -> Result<(Vec<usize>, ExposureIndex)> {
        let c = self;
        let waves = c.waves();
        let n = c.participant_id.len();
        let canonical_rows = canonical_participant_rows(c.participant_id);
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
        if let Some(cont) = c.exposure_continuous {
            if !c.exposure_domain.is_empty() || !c.exposure.is_empty() {
                return Err(DataError(
                    "continuous exposure cohort must omit discrete exposure and exposure_domain",
                ));
            }
            if !(1..=MAX_OCCASIONS).contains(&cont.len()) || cont.iter().any(|v| v.len() != n) {
                return Err(DataError("incomplete continuous exposure columns"));
            }
        } else if domain.len() != c.exposure_domain.len() || domain.len() < if terminal { 1 } else { 2 }
        {
            return Err(DataError("empty or duplicate exposure domain"));
        }
        let exposure_index: BTreeMap<_, _> =
            (0..waves).map(|t| (format!("A{}", t + 1), t)).collect();
        let mut sources: BTreeSet<_> = exposure_index.keys().cloned().collect();
        if terminal {
            sources.insert("Y".into());
        }
        let masks: BTreeSet<_> = (1..=waves + 1).map(|t| format!("R{t}")).collect();
        for (name, col) in c.covariates {
            if name.is_empty()
                || masks.contains(name)
                || !terminal && reserved_exposure_name(name)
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
            || (!c.is_continuous() && c.exposure.iter().any(|v| v.len() != n))
            || c.observation_masks.iter().any(|v| v.len() != n)
            || c.observation_reason.iter().any(|v| v.len() != n)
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
                if let Some(next) = c.observation_masks.get(t + 1) {
                    let observed = next[i];
                    if observed && !reached {
                        return Err(DataError("non-monotone observation masks"));
                    }
                    if let Some(reasons) = c.observation_reason.get(t) {
                        check_transition(reached, observed, reasons[i])?;
                    }
                }
                if let Some(cont) = c.exposure_continuous {
                    if cont[t][i].is_some_and(|v| !v.is_finite())
                        || reached
                            && (cont[t][i].is_none() || missing[i] != Missingness::Recorded)
                    {
                        return Err(DataError("invalid or missing reached continuous exposure"));
                    }
                } else if c.exposure[t][i].is_some_and(|v| !domain.contains(&v))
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

        Ok((canonical_rows, exposure_index))
    }

    pub fn digest(&self, rows: &[usize]) -> String {
        let waves = self.waves();
        let columns = self.canonical(rows);
        if let Some(cont) = self.exposure_continuous {
            return ordered_digest(&(
                "continuous_exposure_v1",
                columns.participant_id,
                columns.cluster_id,
                columns.baseline_population_weight,
                canonical_columns(cont, rows),
                columns.covariates,
                columns.history_map,
                columns.weight_dependencies,
                &columns.observation_masks[..waves],
                columns
                    .original_missingness
                    .into_iter()
                    .filter(|(name, _)| *name != "Y")
                    .collect::<BTreeMap<_, _>>(),
                &columns.observation_reason[..self.observation_reason.len().min(waves - 1)],
            ));
        }
        ordered_digest(&(
            columns.participant_id,
            columns.cluster_id,
            columns.baseline_population_weight,
            columns.exposure_domain,
            columns.exposure,
            columns.covariates,
            columns.history_map,
            columns.weight_dependencies,
            &columns.observation_masks[..waves],
            columns
                .original_missingness
                .into_iter()
                .filter(|(name, _)| *name != "Y")
                .collect::<BTreeMap<_, _>>(),
            &columns.observation_reason[..self.observation_reason.len().min(waves - 1)],
        ))
    }

    fn canonical<'b>(
        &'b self,
        rows: &'b [usize],
    ) -> CanonicalCohortColumns<'b, CanonicalCovariate<'b>> {
        let c = self;
        CanonicalCohortColumns {
            participant_id: CanonicalColumn(c.participant_id, rows),
            cluster_id: c.cluster_id.map(|v| CanonicalColumn(v, rows)),
            baseline_population_weight: CanonicalColumn(c.baseline_population_weight, rows),
            exposure_domain: c.exposure_domain,
            exposure: canonical_columns(c.exposure, rows),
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
            history_map: c.history_map,
            weight_dependencies: c.weight_dependencies,
            observation_masks: canonical_columns(c.observation_masks, rows),
            original_missingness: c
                .original_missingness
                .iter()
                .map(|(name, v)| (name.as_str(), CanonicalColumn(v, rows)))
                .collect(),
            observation_reason: canonical_columns(c.observation_reason, rows),
            outcome: CanonicalColumn(&[], &[]),
        }
    }

    pub fn view(
        &self,
        indices: &[usize],
        exposure_index: &ExposureIndex,
        role: MultiWaveRole,
        labelled: bool,
    ) -> Result<PredictionView<'a>> {
        let t = match role {
            Role::Exposure(t) | Role::Observation(t) | Role::Outcome(t) => t,
        };
        let mut names = self
            .history_map
            .get(t)
            .ok_or(DataError("unknown occasion"))?
            .clone();
        if !matches!(role, Role::Exposure(_)) || self.is_continuous() {
            names.push(format!("A{}", t + 1));
        }
        let columns = names
            .iter()
            .map(|name| match exposure_index.get(name) {
                Some(&j) => match self.exposure_continuous {
                    Some(cont) => Column::Real(&cont[j]),
                    None => Column::Exposure(&self.exposure[j]),
                },
                None => Column::Real(&self.covariates[name].values),
            })
            .collect();
        let is_outcome = matches!(role, Role::Outcome(_));
        let risk = &self.observation_masks[t + usize::from(labelled && is_outcome)];
        let rows = indices.iter().copied().filter(|&i| risk[i]).collect();
        Ok(PredictionView {
            is_outcome,
            domain: self.exposure_domain,
            ids: self.participant_id,
            names,
            columns,
            rows,
            mode: ViewMode::Standard,
        })
    }

    pub fn paired_exposure_view(
        &self,
        indices: &[usize],
        exposure_index: &ExposureIndex,
        t: usize,
        shifted: &'a [Option<f64>],
        paired_ids: &'a [Vec<String>; 2],
        require_nonempty: bool,
    ) -> Result<TrainingView<'a, usize>> {
        if !self.is_continuous() {
            return Err(DataError(
                "paired exposure view requires a continuous exposure cohort",
            ));
        }
        if shifted.len() != self.participant_id.len() {
            return Err(DataError(
                "shifted exposure length differs from participant count",
            ));
        }
        let mut predictors = self.view(indices, exposure_index, Role::Exposure(t), false)?;
        if require_nonempty && predictors.is_empty() {
            return Err(DataError("empty training risk set"));
        }
        let m = predictors.rows.len();
        for &i in &predictors.rows {
            if !shifted[i].is_some_and(f64::is_finite) {
                return Err(DataError("missing or nonfinite shifted exposure"));
            }
        }
        predictors.mode = ViewMode::Paired {
            shifted,
            copy0_ids: &paired_ids[0],
            copy1_ids: &paired_ids[1],
        };
        let mut response = Vec::with_capacity(m * 2);
        response.resize(m, 0.0);
        response.resize(m * 2, 1.0);
        let mut weights = Vec::with_capacity(m * 2);
        for &i in &predictors.rows {
            weights.push(self.baseline_population_weight[i]);
        }
        for &i in &predictors.rows {
            weights.push(self.baseline_population_weight[i]);
        }
        Ok(TrainingView {
            role: Role::Exposure(t),
            terminal: false,
            predictors,
            response,
            weights,
        })
    }

    pub fn row(&self, i: usize) -> ExposureRow<'a> {
        ExposureRow {
            row_index: i,
            id: &self.participant_id[i],
            cluster: self.cluster_id.map(|v| v[i].as_str()),
            weight: self.baseline_population_weight[i],
            observed: self.observation_masks.iter().map(|v| v[i]).collect(),
            exposure: self
                .exposure
                .iter()
                .zip(self.observation_masks)
                .map(|(x, r)| x[i].filter(|_| r[i]))
                .collect(),
            exposure_continuous: self
                .exposure_continuous
                .map(|cols| {
                    cols.iter()
                        .zip(self.observation_masks)
                        .map(|(x, r)| x[i].filter(|_| r[i]))
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}

impl MultiWaveCohortColumns {
    pub fn waves(&self) -> usize {
        self.exposure_continuous
            .as_ref()
            .map_or(self.exposure.len(), Vec::len)
    }

    fn prefix(&self) -> ExposurePrefix<'_> {
        ExposurePrefix {
            participant_id: &self.participant_id,
            cluster_id: self.cluster_id.as_deref(),
            baseline_population_weight: &self.baseline_population_weight,
            exposure_domain: &self.exposure_domain,
            exposure: &self.exposure,
            exposure_continuous: self.exposure_continuous.as_deref(),
            covariates: &self.covariates,
            history_map: &self.history_map,
            weight_dependencies: &self.weight_dependencies,
            observation_masks: &self.observation_masks,
            original_missingness: &self.original_missingness,
            observation_reason: &self.observation_reason,
        }
    }
}

#[derive(Clone)]
pub struct MultiWaveCohort {
    columns: MultiWaveCohortColumns,
    canonical_rows: Vec<usize>,
    exposure_index: BTreeMap<String, usize>,
    paired_ids: [Vec<String>; 2],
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
    pub fn new(mut c: MultiWaveCohortColumns) -> Result<Self> {
        canonicalise_continuous_exposures(&mut c.exposure_continuous);
        let waves = c.waves();
        let n = c.participant_id.len();
        if !(1..=MAX_OCCASIONS).contains(&waves)
            || c.history_map.len() != waves
            || c.observation_masks.len() != waves + 1
            || (!c.observation_reason.is_empty() && c.observation_reason.len() != waves)
        {
            return Err(DataError("expected 1 to 64 exposures, one history and reason per occasion, and one additional terminal mask"));
        }
        if c.observation_reason.is_empty() && c.observation_masks.iter().all(|m| m.len() == n) {
            c.observation_reason = (0..waves)
                .map(|t| {
                    default_observation_reason(&c.observation_masks[t], &c.observation_masks[t + 1])
                })
                .collect();
        }
        if c.original_missingness.is_empty() {
            if let Some(cont) = &c.exposure_continuous {
                for (t, col) in cont.iter().enumerate() {
                    c.original_missingness
                        .insert(format!("A{}", t + 1), default_missingness(col));
                }
            } else {
                for (t, col) in c.exposure.iter().enumerate() {
                    c.original_missingness
                        .insert(format!("A{}", t + 1), default_missingness(col));
                }
            }
            for (name, col) in &c.covariates {
                c.original_missingness
                    .insert(name.clone(), default_missingness(&col.values));
            }
            c.original_missingness
                .insert("Y".into(), default_missingness(&c.outcome));
        }
        let (canonical_rows, exposure_index) = c.prefix().validate(true)?;
        if c.outcome.len() != n {
            return Err(DataError("incomplete columns or source missingness"));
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
        let paired_ids = build_paired_ids(&c.participant_id, c.exposure_continuous.is_some());
        Ok(Self {
            columns: c,
            canonical_rows,
            exposure_index,
            paired_ids,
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
        self.columns.waves()
    }
    pub fn is_continuous(&self) -> bool {
        self.columns.exposure_continuous.is_some()
    }
    pub fn exposure_domain(&self) -> &[i32] {
        &self.columns.exposure_domain
    }
    pub fn exposure_continuous(&self) -> Option<&[Vec<Option<f64>>]> {
        self.columns.exposure_continuous.as_deref()
    }
    pub fn resolve_continuous_policy(&self, input: &PolicyInput) -> Result<ContinuousPolicy> {
        let cont = self
            .columns
            .exposure_continuous
            .as_deref()
            .ok_or(DataError("cohort does not have continuous exposures"))?;
        ContinuousPolicy::resolve(
            cont,
            &self.columns.observation_masks[..self.occasions()],
            &self.columns.baseline_population_weight,
            &self.canonical_rows,
            input,
        )
    }
    pub fn observed_outcomes(&self) -> impl Iterator<Item = f64> + '_ {
        self.columns.outcome.iter().flatten().copied()
    }
    pub fn content_digest(&self) -> String {
        let prefix = self.columns.prefix();
        let mut columns = prefix.canonical(&self.canonical_rows);
        columns.outcome = CanonicalColumn(&self.columns.outcome, &self.canonical_rows);
        if let Some(cont) = self.columns.exposure_continuous.as_deref() {
            return ordered_digest(&(
                "continuous_cohort_v1",
                columns.participant_id,
                columns.cluster_id,
                columns.baseline_population_weight,
                canonical_columns(cont, &self.canonical_rows),
                columns.covariates,
                columns.history_map,
                columns.weight_dependencies,
                columns.observation_masks,
                columns.original_missingness,
                columns.observation_reason,
                columns.outcome,
            ));
        }
        ordered_digest(&columns)
    }

    pub fn exposure_content_digest(&self) -> String {
        self.columns.prefix().digest(&self.canonical_rows)
    }

    /// Identity of the final observation response in canonical participant order.
    pub fn final_observation_digest(&self) -> String {
        let t = self.occasions();
        ordered_digest(&(
            CanonicalColumn(&self.columns.observation_masks[t], &self.canonical_rows),
            CanonicalColumn(
                &self.columns.observation_reason[t - 1],
                &self.canonical_rows,
            ),
        ))
    }

    /// Identity of the terminal regression response and its training mask.
    pub fn terminal_response_digest(&self) -> String {
        ordered_digest(&(
            CanonicalColumn(&self.columns.outcome, &self.canonical_rows),
            CanonicalColumn(
                &self.columns.observation_masks[self.occasions()],
                &self.canonical_rows,
            ),
        ))
    }
    pub fn assign_folds(&self, folds: u16, seed: u64) -> Result<FoldAssignment<'_, Self>> {
        split(self, &self.canonical_rows, folds, seed, "outer")
    }
    fn row(&self, i: usize) -> MultiWaveRow<'_> {
        let ExposureRow {
            row_index,
            id,
            cluster,
            weight,
            observed,
            exposure,
            exposure_continuous,
        } = self.columns.prefix().row(i);
        MultiWaveRow {
            row_index,
            id,
            cluster,
            weight,
            observed,
            exposure,
            exposure_continuous,
            outcome: self.columns.outcome[i],
        }
    }
    pub fn baseline_rows(&self) -> impl Iterator<Item = MultiWaveRow<'_>> {
        self.canonical_rows.iter().map(|&i| self.row(i))
    }
}

pub struct MultiWaveRow<'a> {
    pub row_index: usize,
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub weight: f64,
    pub observed: Vec<bool>,
    pub exposure: Vec<Option<i32>>,
    pub exposure_continuous: Vec<Option<f64>>,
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
        self.cohort.columns.prefix().view(
            self.rows(side),
            &self.cohort.exposure_index,
            role,
            labelled,
        )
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
        if matches!(role, Role::Exposure(_)) && self.cohort.is_continuous() {
            return Err(DataError(
                "continuous exposure cohorts require paired density-ratio views",
            ));
        }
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

    pub fn paired_exposure_training(
        &self,
        t: usize,
        shifted: &'a [Option<f64>],
    ) -> Result<TrainingView<'a, usize>> {
        self.cohort.columns.prefix().paired_exposure_view(
            self.rows(Side::Training),
            &self.cohort.exposure_index,
            t,
            shifted,
            &self.cohort.paired_ids,
            true,
        )
    }

    pub fn paired_exposure_scoring(
        &self,
        t: usize,
        shifted: &'a [Option<f64>],
    ) -> Result<ScoringView<'a, usize>> {
        self.cohort
            .columns
            .prefix()
            .paired_exposure_view(
                self.rows(Side::Validation),
                &self.cohort.exposure_index,
                t,
                shifted,
                &self.cohort.paired_ids,
                false,
            )
            .map(ScoringView)
    }
}
