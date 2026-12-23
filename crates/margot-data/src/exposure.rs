//! Outcome-free columns and fold views for pre-outcome positivity audits.
use crate::cohort::{check_transition, split, CanonicalColumn};
use crate::multi_wave::{
    build_paired_ids, canonicalise_continuous_exposures, reserved_exposure_name, ExposurePrefix,
};
use crate::rows::SharedRows;
use crate::*;
use margot_core::encoding::ordered_digest;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationMasks {
    Complete,
    Explicit { masks: Vec<Vec<bool>> },
}

impl<'de> Deserialize<'de> for ObservationMasks {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{value::MapAccessDeserializer, Error, MapAccess, Visitor};
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            kind: String,
            #[serde(default, deserialize_with = "mask_values")]
            masks: Option<Vec<Vec<bool>>>,
        }
        fn mask_values<'de, D: serde::Deserializer<'de>>(
            de: D,
        ) -> std::result::Result<Option<Vec<Vec<bool>>>, D::Error> {
            Vec::deserialize(de).map(Some)
        }
        struct MasksVisitor;
        impl<'de> Visitor<'de> for MasksVisitor {
            type Value = ObservationMasks;

            fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                out.write_str("a tagged pre-outcome observation masks object")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let wire = Wire::deserialize(MapAccessDeserializer::new(map))?;
                match (wire.kind.as_str(), wire.masks) {
                    ("complete", None) => Ok(ObservationMasks::Complete),
                    ("explicit", Some(masks)) => Ok(ObservationMasks::Explicit { masks }),
                    _ => Err(M::Error::custom(
                        "expected complete masks or explicit masks with vectors",
                    )),
                }
            }
        }
        de.deserialize_map(MasksVisitor)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureCohortColumns {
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
    pub observation_masks: ObservationMasks,
    #[serde(default)]
    pub original_missingness: BTreeMap<String, Vec<Missingness>>,
    #[serde(default)]
    pub observation_reason: Vec<Vec<ObservationReason>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_mask: Option<Vec<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_observation_reason: Option<Vec<ObservationReason>>,
}

impl ExposureCohortColumns {
    pub fn waves(&self) -> usize {
        self.exposure_continuous
            .as_ref()
            .map_or(self.exposure.len(), Vec::len)
    }

    /// Validate the pre-outcome boundary before any values are fitted.
    pub fn validate_boundary(&self) -> Result<()> {
        if self.exposure_continuous.is_some()
            && (!self.exposure_domain.is_empty() || !self.exposure.is_empty())
        {
            return Err(DataError(
                "continuous exposure cohort must omit discrete exposure and exposure_domain",
            ));
        }
        let waves = self.waves();
        if !(1..=MAX_OCCASIONS).contains(&waves) || self.history_map.len() != waves {
            return Err(DataError(
                "expected 1 to 64 exposures and one history per occasion",
            ));
        }
        if self.original_missingness.contains_key("Y")
            || self.covariates.iter().any(|(name, column)| {
                reserved_exposure_name(name) || !(1..=waves).contains(&column.available_occasion)
            })
        {
            return Err(DataError("outcome, reserved exposure or observation name, or future covariate in exposure cohort"));
        }
        if self.final_mask.is_none()
            && self
                .final_observation_reason
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        {
            return Err(DataError("final_observation_reason requires final_mask"));
        }
        match &self.observation_masks {
            ObservationMasks::Complete if self.observation_reason.is_empty() => Ok(()),
            ObservationMasks::Complete => Err(DataError(
                "complete masks require empty or omitted observation_reason",
            )),
            ObservationMasks::Explicit { masks }
                if masks.len() == waves
                    && (self.observation_reason.is_empty()
                        || self.observation_reason.len() == waves - 1) =>
            {
                Ok(())
            }
            ObservationMasks::Explicit { .. } => Err(DataError(
                "expected T exposure masks and T minus one observation reasons",
            )),
        }
    }
}

pub struct ExposureCohort {
    columns: ExposureCohortColumns,
    complete_masks: Vec<Vec<bool>>,
    complete_reasons: Vec<Vec<ObservationReason>>,
    canonical_rows: Vec<usize>,
    exposure_index: BTreeMap<String, usize>,
    paired_ids: [Vec<String>; 2],
    shared_rows: SharedRows,
}

pub struct ExposureRow<'a> {
    pub row_index: usize,
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub weight: f64,
    pub observed: Vec<bool>,
    pub exposure: Vec<Option<i32>>,
    pub exposure_continuous: Vec<Option<f64>>,
}

pub type ExposurePartition<'a> = Partition<'a, ExposureCohort>;

impl CohortIdentity for ExposureCohort {
    type Occasion = usize;
    fn participant_ids(&self) -> &[String] {
        &self.columns.participant_id
    }
    fn cluster_ids(&self) -> Option<&[String]> {
        self.columns.cluster_id.as_deref()
    }
}

impl ExposureCohort {
    pub fn new(mut columns: ExposureCohortColumns) -> Result<Self> {
        canonicalise_continuous_exposures(&mut columns.exposure_continuous);
        columns.validate_boundary()?;
        let waves = columns.waves();
        let n = columns.participant_id.len();
        if let ObservationMasks::Explicit { masks } = &columns.observation_masks {
            if columns.observation_reason.is_empty()
                && waves > 1
                && masks.iter().all(|m| m.len() == n)
            {
                columns.observation_reason = (0..waves - 1)
                    .map(|t| default_observation_reason(&masks[t], &masks[t + 1]))
                    .collect();
            }
        }
        if columns.original_missingness.is_empty() {
            if let Some(cont) = &columns.exposure_continuous {
                for (t, col) in cont.iter().enumerate() {
                    columns
                        .original_missingness
                        .insert(format!("A{}", t + 1), default_missingness(col));
                }
            } else {
                for (t, col) in columns.exposure.iter().enumerate() {
                    columns
                        .original_missingness
                        .insert(format!("A{}", t + 1), default_missingness(col));
                }
            }
            for (name, col) in &columns.covariates {
                columns
                    .original_missingness
                    .insert(name.clone(), default_missingness(&col.values));
            }
        }
        let (complete_masks, complete_reasons) = match &columns.observation_masks {
            ObservationMasks::Complete => (
                vec![vec![true; n]; waves],
                vec![vec![ObservationReason::Observed; n]; waves - 1],
            ),
            ObservationMasks::Explicit { .. } => (Vec::new(), Vec::new()),
        };
        if let Some(final_mask) = &columns.final_mask {
            let last_mask = match &columns.observation_masks {
                ObservationMasks::Complete => &complete_masks[waves - 1],
                ObservationMasks::Explicit { masks } => &masks[waves - 1],
            };
            if last_mask.len() != n {
                return Err(DataError("incomplete columns or source missingness"));
            }
            if final_mask.len() != n {
                return Err(DataError(
                    "final_mask length differs from participant count",
                ));
            }
            if columns
                .final_observation_reason
                .as_ref()
                .is_none_or(Vec::is_empty)
            {
                columns.final_observation_reason =
                    Some(default_observation_reason(last_mask, final_mask));
            }
            let reasons = columns
                .final_observation_reason
                .as_deref()
                .expect("final observation reasons");
            if reasons.len() != n {
                return Err(DataError(
                    "final_observation_reason length differs from participant count",
                ));
            }
            for i in 0..n {
                if final_mask[i] && !last_mask[i] {
                    return Err(DataError("non-monotone observation"));
                }
                check_transition(last_mask[i], final_mask[i], reasons[i])?;
            }
        }
        let paired_ids = build_paired_ids(
            &columns.participant_id,
            columns.exposure_continuous.is_some(),
        );
        let mut cohort = Self {
            columns,
            complete_masks,
            complete_reasons,
            canonical_rows: Vec::new(),
            exposure_index: BTreeMap::new(),
            paired_ids,
            shared_rows: SharedRows::default(),
        };
        (cohort.canonical_rows, cohort.exposure_index) = cohort.prefix().validate(false)?;
        Ok(cohort)
    }

    fn prefix(&self) -> ExposurePrefix<'_> {
        let c = &self.columns;
        let (observation_masks, observation_reason) = match &c.observation_masks {
            ObservationMasks::Complete => (&self.complete_masks, &self.complete_reasons),
            ObservationMasks::Explicit { masks } => (masks, &c.observation_reason),
        };
        ExposurePrefix {
            participant_id: &c.participant_id,
            cluster_id: c.cluster_id.as_deref(),
            baseline_population_weight: &c.baseline_population_weight,
            exposure_domain: &c.exposure_domain,
            exposure: &c.exposure,
            exposure_continuous: c.exposure_continuous.as_deref(),
            covariates: &c.covariates,
            history_map: &c.history_map,
            weight_dependencies: &c.weight_dependencies,
            observation_masks,
            terminal_mask: c.final_mask.as_deref(),
            original_missingness: &c.original_missingness,
            observation_reason,
            shared_rows: Some(&self.shared_rows),
        }
    }

    pub fn complete(&self) -> bool {
        matches!(self.columns.observation_masks, ObservationMasks::Complete)
    }
    pub fn has_final_mask(&self) -> bool {
        self.columns.final_mask.is_some()
    }
    pub fn final_mask(&self) -> Option<&[bool]> {
        self.columns.final_mask.as_deref()
    }
    pub fn final_observation_digest(&self) -> Option<String> {
        let mask = self.columns.final_mask.as_deref()?;
        let reason = self.columns.final_observation_reason.as_deref()?;
        Some(ordered_digest(&(
            CanonicalColumn(mask, &self.canonical_rows),
            CanonicalColumn(reason, &self.canonical_rows),
        )))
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
        let masks = match &self.columns.observation_masks {
            ObservationMasks::Complete => &self.complete_masks,
            ObservationMasks::Explicit { masks } => masks,
        };
        ContinuousPolicy::resolve(
            cont,
            masks,
            &self.columns.baseline_population_weight,
            &self.canonical_rows,
            input,
        )
    }
    pub fn content_digest(&self) -> String {
        self.prefix().digest(&self.canonical_rows)
    }
    pub fn assign_folds(&self, folds: u16, seed: u64) -> Result<FoldAssignment<'_, Self>> {
        split(self, &self.canonical_rows, folds, seed, "outer")
    }
    pub fn baseline_rows(&self) -> impl Iterator<Item = ExposureRow<'_>> {
        let prefix = self.prefix();
        self.canonical_rows.iter().map(move |&i| prefix.row(i))
    }
}

impl<'a> Partition<'a, ExposureCohort> {
    pub fn predict_on(&self, side: Side, role: MultiWaveRole) -> Result<PredictionView<'a>> {
        let waves = self.cohort.occasions();
        match role {
            Role::Exposure(t) if t < waves => (),
            Role::Observation(t) if t + 1 < waves => (),
            Role::Observation(t) if t + 1 == waves && self.cohort.has_final_mask() => (),
            _ => return Err(DataError("task is outside the pre-outcome exposure cohort")),
        };
        self.cohort
            .prefix()
            .view(self.rows(side), &self.cohort.exposure_index, role, false)
    }

    fn labels(&self, side: Side, role: MultiWaveRole) -> Result<TrainingView<'a, usize>> {
        if matches!(role, Role::Exposure(_)) && self.cohort.is_continuous() {
            return Err(DataError(
                "continuous exposure cohorts require paired density-ratio views",
            ));
        }
        let predictors = self.predict_on(side, role)?;
        if side == Side::Training && predictors.is_empty() {
            return Err(DataError("empty training risk set"));
        }
        let c = self.cohort.prefix();
        let waves = self.cohort.occasions();
        let response = predictors
            .rows
            .iter()
            .map(|&i| match role {
                Role::Exposure(t) => f64::from(c.exposure[t][i].expect("reached exposure")),
                Role::Observation(t) if t + 1 < waves => {
                    f64::from(u8::from(c.observation_masks[t + 1][i]))
                }
                Role::Observation(_) => {
                    f64::from(u8::from(c.terminal_mask.expect("final_mask")[i]))
                }
                Role::Outcome(_) => unreachable!("pre-outcome task"),
            })
            .collect();
        let weights = predictors
            .rows
            .iter()
            .map(|&i| c.baseline_population_weight[i])
            .collect();
        Ok(TrainingView {
            role,
            terminal: false,
            predictors,
            response,
            weights,
        })
    }

    pub fn training(&self, role: MultiWaveRole) -> Result<TrainingView<'a, usize>> {
        self.labels(Side::Training, role)
    }
    pub fn score_rows(&self, role: MultiWaveRole) -> Result<ScoringView<'a, usize>> {
        self.labels(Side::Validation, role).map(ScoringView)
    }

    pub fn paired_exposure_training(
        &self,
        t: usize,
        shifted: &'a [Option<f64>],
    ) -> Result<TrainingView<'a, usize>> {
        self.cohort.prefix().paired_exposure_view(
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
