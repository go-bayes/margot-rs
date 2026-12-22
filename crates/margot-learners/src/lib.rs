#![forbid(unsafe_code)]
//! Fixed-penalty learners on explicit training partitions. Tree learners may borrow idle
//! threads. Results never depend on how many they get.
mod combiner;
mod fit;
mod numeric;
pub use combiner::*;
pub use fit::trees::{
    BinnedFeatures, ForestConfig, HistGbmConfig, TreeDiagnostics, TreeSettings,
    WeightedForestLearner, WeightedHistGbmLearner, WeightedXbartLearner, XbartConfig,
};
pub use fit::{
    CvPenaltyGrid, HalConfig, HalDiagnostics, HalModel, HalTerm, WeightedElasticNetLearner,
    WeightedHalLearner, WeightedLogisticRidgeLearner, WeightedMeanLearner,
    WeightedMultinomialRidgeLearner, WeightedProportionalOddsLearner, WeightedRidgeLearner,
};
use margot_data::{check_probabilities, PredictionView, Role, TrainingView};
use numeric::{dot, softmax};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::BTreeSet,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseKind {
    Real,
    Binary,
    Categorical(Vec<i32>),
}

/// Dense row-major predictor values, which designs for different rows may share.
#[derive(Clone, Debug)]
pub struct DesignMatrix {
    ids: Vec<String>,
    names: Vec<String>,
    values: Arc<Vec<f64>>,
    // the row of `values` at each position, when several designs share them.
    index: Option<Vec<usize>>,
    rows: usize,
}
impl DesignMatrix {
    pub fn new(ids: Vec<String>, names: Vec<String>, data: Vec<f64>) -> Result<Self, Failure> {
        let rows = ids.len();
        if rows.checked_mul(names.len()) != Some(data.len()) || data.iter().any(|v| !v.is_finite())
        {
            return Err(Failure::InvalidDesign);
        }
        for values in [&ids, &names] {
            if values.iter().any(String::is_empty)
                || values.iter().collect::<BTreeSet<_>>().len() != values.len()
            {
                return Err(Failure::InvalidDesign);
            }
        }
        Ok(Self {
            ids,
            names,
            values: Arc::new(data),
            index: None,
            rows,
        })
    }
    /// Construct a scoring-only design matrix without cloning row IDs or building an ID set.
    pub fn new_scoring(names: Vec<String>, rows: usize, data: Vec<f64>) -> Result<Self, Failure> {
        if rows.checked_mul(names.len()) != Some(data.len())
            || data.iter().any(|v| !v.is_finite())
            || names.iter().any(String::is_empty)
            || names.iter().collect::<BTreeSet<_>>().len() != names.len()
        {
            return Err(Failure::InvalidDesign);
        }
        Ok(Self {
            ids: Vec::new(),
            names,
            values: Arc::new(data),
            index: None,
            rows,
        })
    }
    /// Rows of a cohort's shared values where it keeps them, and a copy otherwise.
    pub fn from_view(view: &PredictionView<'_>) -> Result<Self, Failure> {
        let rows = view.len();
        let names = view.names().to_vec();
        let ids = (0..rows)
            .map(|i| Some(view.row_id(i)?.to_owned()))
            .collect::<Option<Vec<_>>>()
            .ok_or(Failure::InvalidDesign)?;
        let (values, index) = match view.shared_values() {
            Some((values, index)) => (values, Some(index)),
            None => {
                let mut values = Vec::with_capacity(rows * names.len());
                for i in 0..rows {
                    view.push_features_into(i, &mut values)
                        .ok_or(Failure::InvalidDesign)?;
                }
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(Failure::InvalidDesign);
                }
                (Arc::new(values), None)
            }
        };
        debug_assert!(
            names.iter().all(|s| !s.is_empty())
                && names.iter().collect::<BTreeSet<_>>().len() == names.len()
        );
        debug_assert!(
            ids.iter().all(|s| !s.is_empty())
                && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
        );
        Ok(Self {
            ids,
            names,
            values,
            index,
            rows,
        })
    }
    pub fn row_ids(&self) -> &[String] {
        &self.ids
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn row(&self, i: usize) -> &[f64] {
        let p = self.names.len();
        let i = self.position(i);
        &self.values[i * p..(i + 1) * p]
    }
    fn position(&self, i: usize) -> usize {
        self.index.as_ref().map_or(i, |index| index[i])
    }
    /// The values in row order, copied only when this design shares them with others.
    fn dense(&self) -> Cow<'_, [f64]> {
        match &self.index {
            None => Cow::Borrowed(self.values.as_slice()),
            Some(_) => (0..self.rows).flat_map(|i| self.row(i)).copied().collect(),
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Controls {
    pub penalty: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub standardize: bool,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            penalty: 1e-4,
            tolerance: 1e-12,
            max_iterations: 150,
            standardize: true,
        }
    }
}
/// Threads that a fit may borrow while they would otherwise be idle.
///
/// A fit returns the same model, whatever it is granted.
pub trait SpareThreads: Sync {
    /// Reserve up to `wanted` threads and return how many were granted.
    fn reserve(&self, wanted: usize) -> usize;
    /// Return threads granted by [`SpareThreads::reserve`].
    fn release(&self, count: usize);
}
/// Training responses and weights remain bound to their validated design.
/// ```compile_fail
/// use margot_learners::FitRequest;
/// fn replace(mut request: FitRequest<'_>) { request.response = &[]; }
/// ```
#[derive(Clone, Copy)]
pub struct FitRequest<'a> {
    request_source: &'static str,
    task_identity: &'a str,
    response_kind: &'a ResponseKind,
    features: &'a DesignMatrix,
    response: &'a [f64],
    case_weights: &'a [f64],
    controls: Controls,
    random_stream: u64,
    /// Budget for the solver's numeric workspace, excluding caller-owned input.
    workspace_bytes: usize,
    cancel: Option<&'a AtomicBool>,
    spare: Option<&'a dyn SpareThreads>,
    compute_training_diagnostics: bool,
}
impl<'a> FitRequest<'a> {
    /// Construct a numeric fixture or benchmark request from caller-selected rows.
    pub fn unchecked_for_benchmark(
        task_identity: &'a str,
        kind: &'a ResponseKind,
        features: &'a DesignMatrix,
        response: &'a [f64],
        weights: &'a [f64],
    ) -> Self {
        Self {
            request_source: "unchecked_benchmark",
            task_identity,
            response_kind: kind,
            features,
            response,
            case_weights: weights,
            controls: Controls::default(),
            random_stream: 0,
            workspace_bytes: 256 * 1024 * 1024,
            cancel: None,
            spare: None,
            compute_training_diagnostics: true,
        }
    }
    /// Bind responses and weights to an exact materialisation of this training view.
    /// ```compile_fail
    /// use margot_data::ScoringView;
    /// use margot_learners::{DesignMatrix, FitRequest, ResponseKind};
    /// fn leak(x: &DesignMatrix, scored: &ScoringView<'_>) {
    ///     let _ = FitRequest::from_training("fit", &ResponseKind::Real, x, scored);
    /// }
    /// ```
    pub fn from_training<S: Copy>(
        task_identity: &'a str,
        kind: &'a ResponseKind,
        features: &'a DesignMatrix,
        view: &'a TrainingView<'_, S>,
    ) -> Result<Self, Failure> {
        match (view.role(), kind) {
            (Role::Exposure(_), ResponseKind::Categorical(domain))
                if !domain.is_empty() && domain == view.exposure_domain() => {}
            (Role::Exposure(_), ResponseKind::Binary) if view.is_paired_exposure() => {}
            (Role::Observation(_), ResponseKind::Binary)
            | (Role::Outcome(_), ResponseKind::Real) => {}
            (Role::Outcome(_), ResponseKind::Binary) if view.is_terminal() => {}
            _ => return Err(Failure::UnsupportedResponse),
        }
        let predictors = view.predictors();
        if features.names() != predictors.names()
            || features.rows() != predictors.len()
            || features.row_ids().len() != predictors.len()
            || (0..features.rows()).any(|i| {
                predictors.row_id(i) != Some(features.row_ids()[i].as_str())
                    || !predictors.row_matches(i, features.row(i))
            })
        {
            return Err(Failure::InvalidDesign);
        }
        Ok(Self {
            request_source: "training_view",
            ..Self::unchecked_for_benchmark(
                task_identity,
                kind,
                features,
                view.response(),
                view.weights(),
            )
        })
    }
    /// Name a candidate fit on the same validated training rows.
    pub fn with_task_identity(mut self, identity: &'a str) -> Self {
        self.task_identity = identity;
        self
    }
    /// Derive a validated row subset from checked parent-row indices while preserving
    /// provenance, response kind, controls, workspace budget, and cancellation state.
    pub fn subset_rows(
        &self,
        rows: &[usize],
        scoring_only: bool,
    ) -> Result<FitSubsplit<'a>, Failure> {
        let n = self.features.rows();
        if self.response.len() != n || self.case_weights.len() != n {
            return Err(Failure::InvalidDesign);
        }
        let mut seen = vec![false; n];
        for &i in rows {
            if i >= n || seen[i] {
                return Err(Failure::InvalidDesign);
            }
            seen[i] = true;
        }
        let parent = self.features;
        let ids = if scoring_only || parent.ids.len() != n {
            Vec::new()
        } else {
            rows.iter().map(|&i| parent.ids[i].clone()).collect()
        };
        Ok(FitSubsplit {
            parent: *self,
            features: DesignMatrix {
                ids,
                names: parent.names.clone(),
                values: Arc::clone(&parent.values),
                index: Some(rows.iter().map(|&i| parent.position(i)).collect()),
                rows: rows.len(),
            },
            response: rows.iter().map(|&i| self.response[i]).collect(),
            case_weights: rows.iter().map(|&i| self.case_weights[i]).collect(),
        })
    }
    pub fn with_controls(mut self, controls: Controls) -> Self {
        self.controls = controls;
        self
    }
    pub fn with_random_stream(mut self, random_stream: u64) -> Self {
        self.random_stream = random_stream;
        self
    }
    pub fn with_workspace_bytes(mut self, workspace_bytes: usize) -> Self {
        self.workspace_bytes = workspace_bytes;
        self
    }
    pub fn with_cancellation(mut self, cancellation: &'a AtomicBool) -> Self {
        self.cancel = Some(cancellation);
        self
    }
    /// Let learners that grow independent trees borrow idle threads. Their buffers stay
    /// within the request's workspace budget.
    pub fn with_spare_threads(mut self, spare: &'a dyn SpareThreads) -> Self {
        self.spare = Some(spare);
        self
    }
    /// Skip training-row diagnostic rescoring when the caller omits fit audit records.
    pub fn with_training_diagnostics(mut self, enabled: bool) -> Self {
        self.compute_training_diagnostics = enabled;
        self
    }
    pub fn compute_training_diagnostics(&self) -> bool {
        self.compute_training_diagnostics
    }
    pub fn task_identity(&self) -> &'a str {
        self.task_identity
    }
    pub fn response_kind(&self) -> &'a ResponseKind {
        self.response_kind
    }
    pub fn features(&self) -> &'a DesignMatrix {
        self.features
    }
    pub fn response(&self) -> &'a [f64] {
        self.response
    }
    pub fn case_weights(&self) -> &'a [f64] {
        self.case_weights
    }
    pub fn request_source(&self) -> &'static str {
        self.request_source
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    pub fn controls(&self) -> Controls {
        self.controls
    }
    pub fn random_stream(&self) -> u64 {
        self.random_stream
    }
    pub fn active(&self) -> Result<(), Failure> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            Err(Failure::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Owned row subset derived strictly from checked parent indices of a [`FitRequest`].
pub struct FitSubsplit<'a> {
    parent: FitRequest<'a>,
    features: DesignMatrix,
    response: Vec<f64>,
    case_weights: Vec<f64>,
}

impl<'a> FitSubsplit<'a> {
    pub fn request<'b>(&'b self, task_identity: &'b str) -> FitRequest<'b>
    where
        'a: 'b,
    {
        FitRequest {
            task_identity,
            response_kind: self.parent.response_kind,
            features: &self.features,
            response: &self.response,
            case_weights: &self.case_weights,
            controls: self.parent.controls,
            workspace_bytes: self.parent.workspace_bytes,
            request_source: self.parent.request_source,
            random_stream: self.parent.random_stream,
            cancel: self.parent.cancel,
            spare: self.parent.spare,
            compute_training_diagnostics: self.parent.compute_training_diagnostics,
        }
    }
    pub fn features(&self) -> &DesignMatrix {
        &self.features
    }
    pub fn response(&self) -> &[f64] {
        &self.response
    }
    pub fn case_weights(&self) -> &[f64] {
        &self.case_weights
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub enum Failure {
    InvalidDesign,
    InvalidResponse,
    InvalidWeights,
    EmptyRiskSet,
    InvalidControls,
    UnsupportedResponse,
    FeatureSchemaMismatch,
    NumericalFailure,
    SingularSystem,
    DidNotConverge,
    LineSearchStalled,
    InvalidProbability,
    MissingClasses {
        domain: Vec<i32>,
        counts: Vec<usize>,
        missing: Vec<i32>,
    },
    OneClassBinary {
        observed: u8,
    },
    AllZeroSolution,
    WorkspaceExceeded,
    Cancelled,
}
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Failure {}
#[derive(Debug, Serialize)]
pub struct FitError {
    pub task_identity: String,
    pub failure: Failure,
}
pub type FitOutcome = Result<FittedModel, FitError>;
pub trait Learner {
    fn fit(&self, request: FitRequest<'_>) -> FitOutcome;
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ElasticNetSettings {
    pub alpha: f64,
    pub standardize: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct FitDiagnostics {
    pub request_source: &'static str,
    pub task_identity: String,
    pub algorithm: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elastic_net: Option<ElasticNetSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trees: Option<TreeDiagnostics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hal: Option<HalDiagnostics>,
    pub objective_definition: &'static str,
    pub controls: Controls,
    pub iterations: usize,
    pub objective: f64,
    pub gradient_inf_norm: f64,
    pub relative_gradient_norm: f64,
    pub class_domain: Vec<i32>,
    pub class_counts: Vec<usize>,
    pub missing_classes: Vec<i32>,
    /// Original training weight total equals weight_scale times scaled_weight_total.
    pub weight_scale: f64,
    pub scaled_weight_total: f64,
    pub workspace_bound_bytes: usize,
    pub elapsed_seconds: f64,
    pub random_stream: u64,
    pub threads: usize,
}
#[derive(Debug)]
enum ModelForm {
    Constant,
    Linear,
    Softmax,
    Ordinal(usize),
    Trees(fit::trees::TreeModel),
    Hal(fit::HalModel),
}
#[derive(Debug)]
pub struct FittedModel {
    form: ModelForm,
    kind: ResponseKind,
    names: Vec<String>,
    coefficients: Vec<f64>,
    raw_coefficients_overflowed: bool,
    standardized: Option<fit::StandardizedPrediction>,
    linear_origin: Option<(f64, f64, f64)>,
    active_classes: Option<Vec<usize>>,
    pub diagnostics: FitDiagnostics,
}
impl FittedModel {
    /// For softmax each non-reference class has an intercept followed by slopes.
    /// Proportional odds stores K-1 increasing cutpoints followed by the shared slopes.
    /// Binary uses log odds of 1 vs 0. Categorical uses the last domain level as reference.
    /// Tree ensembles expose their parameters through `tree_parameters` and have no coefficients.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
    /// True when a standardised fit succeeded in scaled coordinates but raw-scale
    /// back-transformation overflowed IEEE-754 finite range for one or more display entries.
    pub fn raw_coefficients_overflowed(&self) -> bool {
        self.raw_coefficients_overflowed
    }
    /// Exact centred-and-scaled prediction parameters when the model predicts in standardised coordinates.
    pub fn standardized_parameters(&self) -> Option<impl Serialize + '_> {
        self.standardized.as_ref()
    }
    /// Raw split thresholds, child indices, leaves and aggregation parameters for model identity.
    pub fn tree_parameters(&self) -> Option<impl Serialize + '_> {
        match &self.form {
            ModelForm::Trees(trees) => Some(trees),
            _ => None,
        }
    }
    /// Active indicator basis knots and coefficients for screened HAL model identity.
    pub fn hal_parameters(&self) -> Option<impl Serialize + '_> {
        match &self.form {
            ModelForm::Hal(hal) => Some(hal),
            _ => None,
        }
    }
    pub fn feature_schema(&self) -> &[String] {
        &self.names
    }
    pub fn predict(&self, req: PredictRequest<'_>) -> Result<Prediction, Failure> {
        if req.features.ids.len() != req.features.rows() {
            return Err(Failure::InvalidDesign);
        }
        let mut values = Vec::with_capacity(req.features.rows());
        let row_ids = req.features.ids.clone();
        self.predict_rows(req, |_, prediction| {
            values.push(prediction);
            Ok(())
        })?;
        Ok(Prediction {
            task_identity: self.diagnostics.task_identity.clone(),
            response_kind: self.kind.clone(),
            row_ids,
            values,
        })
    }
    /// Emit one validated row at a time in the requested order.
    pub fn predict_rows(
        &self,
        req: PredictRequest<'_>,
        mut emit: impl FnMut(&str, Vec<f64>) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        self.predict_slices(req, |id, row| emit(id, row.to_vec()))
    }
    /// Emit one validated row slice at a time without per-row heap allocations.
    /// Rejects ID-free scoring matrices created with [`DesignMatrix::new_scoring`].
    pub fn predict_slices(
        &self,
        req: PredictRequest<'_>,
        mut emit: impl FnMut(&str, &[f64]) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let features = req.features;
        if features.ids.len() != features.rows() {
            return Err(Failure::InvalidDesign);
        }
        self.predict_positional_slices(PredictRequest { features }, |i, slice| {
            emit(&features.ids[i], slice)
        })
    }
    /// Emit one validated row slice at a time by row index, accepting both ID-bearing
    /// and ID-free [`DesignMatrix::new_scoring`] matrices.
    pub fn predict_positional_slices(
        &self,
        req: PredictRequest<'_>,
        mut emit: impl FnMut(usize, &[f64]) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        if req.features.names() != self.names {
            return Err(Failure::FeatureSchemaMismatch);
        }
        let width = match &self.kind {
            ResponseKind::Categorical(domain) => domain.len(),
            ResponseKind::Real | ResponseKind::Binary => 1,
        };
        let validate = |slice: &[f64]| -> Result<(), Failure> {
            match &self.kind {
                ResponseKind::Real if !slice[0].is_finite() => {
                    return Err(Failure::NumericalFailure)
                }
                ResponseKind::Binary if !(0.0..=1.0).contains(&slice[0]) => {
                    return Err(Failure::InvalidProbability)
                }
                ResponseKind::Categorical(domain) => {
                    if slice.len() != domain.len() {
                        return Err(Failure::InvalidProbability);
                    }
                    check_probabilities(slice).map_err(|_| Failure::InvalidProbability)?;
                }
                _ => {}
            }
            Ok(())
        };
        if let ModelForm::Trees(trees) = &self.form {
            return trees.predict_batch_slices(req.features, |i, slice| {
                validate(slice)?;
                emit(i, slice)
            });
        }
        let mut buf = Vec::with_capacity(width.max(2));
        let mut scratch = Vec::with_capacity(width.max(2));
        let mut expanded = vec![
            0.0;
            if self.active_classes.is_some() {
                width
            } else {
                0
            }
        ];
        let mut scaled_x = vec![
            0.0;
            if self.standardized.is_some() {
                self.names.len()
            } else {
                0
            }
        ];
        for i in 0..req.features.rows() {
            let raw_x = req.features.row(i);
            let (coef, x): (&[f64], &[f64]) = if let Some(stdz) = &self.standardized {
                stdz.scale_row(raw_x, &mut scaled_x);
                (stdz.coefficients(), &scaled_x)
            } else {
                (&self.coefficients, raw_x)
            };
            let raw_slice: &[f64] = match &self.form {
                ModelForm::Trees(_) => unreachable!(),
                ModelForm::Hal(hal) => {
                    buf.clear();
                    buf.push(hal.predict_row(raw_x)?);
                    &buf
                }
                ModelForm::Constant => &self.coefficients,
                ModelForm::Linear => {
                    buf.clear();
                    let pred = if let Some(stdz) = &self.standardized {
                        stdz.response_anchor() + (stdz.response_delta_mean() + dot(coef, x))
                    } else if let Some((ya, ydm, b0)) = self.linear_origin {
                        ya + (ydm + (b0 + numeric::inner(&coef[1..], x)))
                    } else {
                        dot(coef, x)
                    };
                    buf.push(pred);
                    &buf
                }
                ModelForm::Ordinal(cuts) => {
                    buf = fit::ordinal_probabilities(coef, *cuts, x)?;
                    &buf
                }
                ModelForm::Softmax => {
                    scratch.clear();
                    for beta in coef.chunks_exact(x.len() + 1) {
                        scratch.push(dot(beta, x));
                    }
                    scratch.push(0.0);
                    softmax(&mut scratch, 0)?;
                    if self.kind == ResponseKind::Binary {
                        buf.clear();
                        buf.push(scratch[0]);
                        &buf
                    } else {
                        &scratch
                    }
                }
            };
            let slice = if let Some(active) = &self.active_classes {
                expanded.fill(0.0);
                for (&index, &prob) in active.iter().zip(raw_slice) {
                    expanded[index] = prob;
                }
                expanded.as_slice()
            } else {
                raw_slice
            };
            validate(slice)?;
            emit(i, slice)?;
        }
        Ok(())
    }
}
pub struct PredictRequest<'a> {
    pub features: &'a DesignMatrix,
}
#[derive(Debug, Serialize)]
pub struct Prediction {
    pub task_identity: String,
    pub response_kind: ResponseKind,
    pub row_ids: Vec<String>,
    pub values: Vec<Vec<f64>>,
}
