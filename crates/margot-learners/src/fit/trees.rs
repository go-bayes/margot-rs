//! A probability forest minimises Brier impurity at each split. Boosting takes a
//! regularised Newton step within each leaf. Both retain the training weight scale
//! throughout a tree, including when comparing the Hessian to a child threshold.
mod arena;
mod categorical;
mod link;
mod xbart;
use self::arena::{
    FlatTree, Growth, HistogramBinner, ProbabilityTree, SplitMix64, Totals, TreeBuilder,
    TreeScratch,
};
use super::{admit_workspace, missing_classes, validate_request, Classes, Weights};
use crate::{
    Failure, FitDiagnostics, FitError, FitOutcome, FitRequest, FittedModel, Learner, ModelForm,
    ResponseKind, SpareThreads,
};
pub use arena::BinnedFeatures;
use serde::{Deserialize, Serialize};
use std::{
    sync::{Mutex, PoisonError},
    thread,
    time::Instant,
};
pub use xbart::{WeightedXbartLearner, XbartConfig};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ForestConfig {
    pub n_trees: usize,
    pub mtry: Option<usize>,
    /// Minimum number of draws in each child, counting repeated draws of one row.
    pub min_node_size: usize,
    /// Maximum number of splits on a root-to-leaf path (1 to 64).
    pub max_depth: usize,
    pub max_bins: usize,
    /// Draw ceil(fraction * positive rows) uniformly with replacement.
    pub sample_fraction: f64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            mtry: None,
            min_node_size: 5,
            max_depth: 12,
            max_bins: 64,
            sample_fraction: 1.0,
        }
    }
}

impl ForestConfig {
    pub fn validate(&self, p: usize) -> Result<(), Failure> {
        if self.n_trees == 0
            || self.min_node_size == 0
            || !(1..=64).contains(&self.max_depth)
            || !(2..=256).contains(&self.max_bins)
            || self.mtry.is_some_and(|m| m == 0 || m > p)
            || !(self.sample_fraction > 0.0 && self.sample_fraction <= 1.0)
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HistGbmConfig {
    pub n_rounds: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub max_bins: usize,
    /// Fraction of this round's root Hessian used as the leaf penalty.
    pub l2_leaf: f64,
    /// Minimum child Hessian as a fraction of this round's root Hessian.
    pub min_child_weight: f64,
    pub min_split_gain: f64,
}

impl Default for HistGbmConfig {
    fn default() -> Self {
        Self {
            n_rounds: 100,
            learning_rate: 0.05,
            max_depth: 4,
            max_bins: 64,
            l2_leaf: 1e-2,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        }
    }
}

impl HistGbmConfig {
    pub fn validate(&self) -> Result<(), Failure> {
        if self.n_rounds == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.learning_rate > 1.0
            || !(1..=12).contains(&self.max_depth)
            || !(2..=256).contains(&self.max_bins)
            || [self.l2_leaf, self.min_child_weight, self.min_split_gain]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct WeightedForestLearner {
    pub config: ForestConfig,
}
#[derive(Default)]
pub struct WeightedHistGbmLearner {
    pub config: HistGbmConfig,
}

impl Learner for WeightedForestLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::Forest(self.config), None)
    }
}

impl WeightedForestLearner {
    pub fn fit_binned(&self, r: FitRequest<'_>, binned: &BinnedFeatures<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::Forest(self.config), Some(binned))
    }
}

impl Learner for WeightedHistGbmLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::HistGbm(self.config), None)
    }
}

impl WeightedHistGbmLearner {
    pub fn fit_binned(&self, r: FitRequest<'_>, binned: &BinnedFeatures<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::HistGbm(self.config), Some(binned))
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeSettings {
    Forest(ForestConfig),
    HistGbm(HistGbmConfig),
    Xbart(XbartConfig),
}

/// For histogram boosting, `FitDiagnostics::iterations` counts boosting rounds.
/// Each categorical softmax round fits one tree per class. Its diagonal Hessian
/// approximation, `2 * p * (1 - p)`, has a floor of `1e-12` before case weighting.
#[derive(Clone, Debug, Serialize)]
pub struct TreeDiagnostics {
    pub settings: TreeSettings,
    pub sampling: &'static str,
    pub split_loss: &'static str,
    pub rows_per_tree: usize,
    pub resolved_mtry: usize,
    pub thresholds_per_feature: Vec<usize>,
    pub binned_bytes: usize,
    pub total_nodes: usize,
}

#[derive(Debug, Copy, Clone, Serialize)]
struct LearningRate(f64);

impl LearningRate {
    fn increment(self, leaf: f64) -> f64 {
        self.0 * leaf
    }
}

#[derive(Debug, Serialize)]
enum Aggregation {
    Average {
        anchor: f64,
        delta_mean: f64,
    },
    Posterior {
        centre: f64,
        delta_mean: f64,
        scale: f64,
        sweeps: usize,
        // The fitted parameters already encode sweep width in the tree count.
        #[serde(skip)]
        n_trees: usize,
        logistic: bool,
    },
    Boost {
        initial: f64,
        anchor: f64,
        delta_mean: f64,
        rate: LearningRate,
        logistic: bool,
    },
}
impl Aggregation {
    fn initial(&self) -> f64 {
        match self {
            Self::Average { .. } | Self::Posterior { .. } => 0.0,
            Self::Boost { initial, .. } => *initial,
        }
    }
    fn increment(&self, leaf: f64) -> f64 {
        match self {
            Self::Average { .. } | Self::Posterior { .. } => leaf,
            Self::Boost { rate, .. } => rate.increment(leaf),
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct TreeEnsemble {
    aggregation: Aggregation,
    trees: Vec<FlatTree>,
}
impl TreeEnsemble {
    #[cfg(test)]
    pub(crate) fn predict(&self, x: &[f64]) -> Result<f64, Failure> {
        let sum_trees = || -> Result<f64, Failure> {
            self.trees
                .iter()
                .try_fold(self.aggregation.initial(), |sum, tree| {
                    Ok(sum + self.aggregation.increment(tree.predict(x)?))
                })
        };
        let prediction = match self.aggregation {
            Aggregation::Posterior {
                centre,
                delta_mean,
                scale,
                sweeps,
                n_trees,
                logistic,
            } => {
                // A constant real response retains zero trees per sweep.
                if sweeps == 0
                    || sweeps.checked_mul(n_trees) != Some(self.trees.len())
                    || (n_trees == 0 && (logistic || scale != 0.0))
                {
                    return Err(Failure::NumericalFailure);
                }
                if logistic {
                    let mut probability_sum = 0.0;
                    for sweep in self.trees.chunks_exact(n_trees) {
                        let mut logit = centre;
                        for tree in sweep {
                            logit += tree.predict(x)?;
                        }
                        probability_sum += link::probabilities(logit).0;
                    }
                    probability_sum / sweeps as f64
                } else {
                    centre + (delta_mean + scale * (sum_trees()? / sweeps as f64))
                }
            }
            Aggregation::Average { anchor, delta_mean } => {
                anchor + (delta_mean + sum_trees()? / self.trees.len() as f64)
            }
            Aggregation::Boost {
                anchor,
                delta_mean,
                logistic,
                ..
            } => {
                let score = sum_trees()?;
                super::finite(&[score])?;
                if logistic {
                    link::probabilities(score).0
                } else {
                    anchor + (delta_mean + score)
                }
            }
        };
        super::finite(&[prediction])?;
        Ok(prediction)
    }
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum TreeModel {
    Scalar(TreeEnsemble),
    Categorical(categorical::CategoricalModel),
}

impl TreeModel {
    #[cfg(test)]
    pub(crate) fn predict_into(
        &self,
        x: &[f64],
        scratch: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Failure> {
        match self {
            Self::Scalar(model) => {
                out.clear();
                out.push(model.predict(x)?);
                Ok(())
            }
            Self::Categorical(model) => model.predict_into(x, scratch, out),
        }
    }

    /// Predict in tree-major 256-row blocks so each tree stays L1d-resident while
    /// preserving the exact 0..n_trees floating-point accumulation order per row.
    pub(crate) fn predict_batch_slices(
        &self,
        features: &crate::DesignMatrix,
        mut emit: impl FnMut(usize, &[f64]) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        const BLOCK: usize = 256;
        let n = features.rows();
        let p = features.names().len();
        match self {
            Self::Scalar(model) => {
                let valid_dags = n >= 4 && model.trees.iter().all(|t| t.is_valid_scalar_dag(p));
                match model.aggregation {
                    Aggregation::Average { anchor, delta_mean } => {
                        if model.trees.is_empty() {
                            return Err(Failure::NumericalFailure);
                        }
                        let inv_count = model.trees.len() as f64;
                        let mut sums = [0.0_f64; BLOCK];
                        for start in (0..n).step_by(BLOCK) {
                            let len = (n - start).min(BLOCK);
                            sums[..len].fill(0.0);
                            for tree in &model.trees {
                                tree.predict_add_block_validated(
                                    features,
                                    start,
                                    &mut sums[..len],
                                    valid_dags,
                                    |dst, v| {
                                        *dst += v;
                                    },
                                )?;
                            }
                            for (offset, &sum) in sums[..len].iter().enumerate() {
                                let pred = anchor + (delta_mean + sum / inv_count);
                                super::finite(&[pred])?;
                                emit(start + offset, &[pred])?;
                            }
                        }
                        Ok(())
                    }
                    Aggregation::Boost {
                        initial,
                        anchor,
                        delta_mean,
                        rate,
                        logistic,
                    } => {
                        let mut scores = [0.0_f64; BLOCK];
                        for start in (0..n).step_by(BLOCK) {
                            let len = (n - start).min(BLOCK);
                            scores[..len].fill(initial);
                            for tree in &model.trees {
                                tree.predict_add_block_validated(
                                    features,
                                    start,
                                    &mut scores[..len],
                                    valid_dags,
                                    |dst, v| {
                                        *dst += rate.increment(v);
                                    },
                                )?;
                            }
                            for (offset, &score) in scores[..len].iter().enumerate() {
                                super::finite(&[score])?;
                                let pred = if logistic {
                                    link::probabilities(score).0
                                } else {
                                    anchor + (delta_mean + score)
                                };
                                super::finite(&[pred])?;
                                emit(start + offset, &[pred])?;
                            }
                        }
                        Ok(())
                    }
                    Aggregation::Posterior {
                        centre,
                        delta_mean,
                        scale,
                        sweeps,
                        n_trees,
                        logistic,
                    } => {
                        if sweeps == 0
                            || sweeps.checked_mul(n_trees) != Some(model.trees.len())
                            || (n_trees == 0 && (logistic || scale != 0.0))
                        {
                            return Err(Failure::NumericalFailure);
                        }
                        if logistic {
                            let mut prob_sum = [0.0_f64; BLOCK];
                            let mut logits = [0.0_f64; BLOCK];
                            for start in (0..n).step_by(BLOCK) {
                                let len = (n - start).min(BLOCK);
                                prob_sum[..len].fill(0.0);
                                for sweep in model.trees.chunks_exact(n_trees) {
                                    logits[..len].fill(centre);
                                    for tree in sweep {
                                        tree.predict_add_block_validated(
                                            features,
                                            start,
                                            &mut logits[..len],
                                            valid_dags,
                                            |dst, v| {
                                                *dst += v;
                                            },
                                        )?;
                                    }
                                    for (p, &logit) in
                                        prob_sum[..len].iter_mut().zip(&logits[..len])
                                    {
                                        *p += link::probabilities(logit).0;
                                    }
                                }
                                for (offset, &p) in prob_sum[..len].iter().enumerate() {
                                    let pred = p / sweeps as f64;
                                    super::finite(&[pred])?;
                                    emit(start + offset, &[pred])?;
                                }
                            }
                        } else {
                            let mut sums = [0.0_f64; BLOCK];
                            for start in (0..n).step_by(BLOCK) {
                                let len = (n - start).min(BLOCK);
                                sums[..len].fill(0.0);
                                for tree in &model.trees {
                                    tree.predict_add_block_validated(
                                        features,
                                        start,
                                        &mut sums[..len],
                                        valid_dags,
                                        |dst, v| {
                                            *dst += v;
                                        },
                                    )?;
                                }
                                for (offset, &sum) in sums[..len].iter().enumerate() {
                                    let pred =
                                        centre + (delta_mean + scale * (sum / sweeps as f64));
                                    super::finite(&[pred])?;
                                    emit(start + offset, &[pred])?;
                                }
                            }
                        }
                        Ok(())
                    }
                }
            }
            Self::Categorical(model) => model.predict_batch_slices(features, emit),
        }
    }
}

fn training_rows(
    r: &FitRequest<'_>,
    binary: bool,
) -> Result<(Weights, Classes, Vec<usize>, Vec<i32>), Failure> {
    let weights = Weights::new(r.case_weights, r.features.rows())?;
    let classes = Classes::new(r, &weights)?;
    if binary && classes.counts.contains(&0) {
        return Err(Failure::OneClassBinary {
            observed: u8::from(classes.counts[0] > 0),
        });
    }
    let missing = if matches!(r.response_kind, ResponseKind::Categorical(_)) {
        let missing = missing_classes(&classes.domain, &classes.counts);
        if classes.observed_count() < 2 {
            return Err(classes.missing_error(missing));
        }
        missing
    } else {
        Vec::new()
    };
    let positive: Vec<_> = weights
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i))
        .collect();
    Ok((weights, classes, positive, missing))
}

fn fit_tree(
    r: FitRequest<'_>,
    settings: TreeSettings,
    binned: Option<&BinnedFeatures<'_>>,
) -> FitOutcome {
    fit(r, settings, binned).map_err(|failure| FitError {
        task_identity: r.task_identity.into(),
        failure,
    })
}

fn fit(
    r: FitRequest<'_>,
    settings: TreeSettings,
    binned: Option<&BinnedFeatures<'_>>,
) -> Result<FittedModel, Failure> {
    let start = Instant::now();
    validate_request(&r)?;
    let binary = match r.response_kind {
        ResponseKind::Real => false,
        ResponseKind::Binary => true,
        ResponseKind::Categorical(_) if matches!(settings, TreeSettings::Xbart(_)) => {
            return Err(Failure::UnsupportedResponse)
        }
        ResponseKind::Categorical(_) => false,
    };
    let n = r.features.rows();
    let p = r.features.names().len();
    let n_positive = r.case_weights.iter().filter(|&&w| w > 0.0).count();
    let (growth, count, max_bins, draws, sampling, algorithm) = match settings {
        TreeSettings::Xbart(c) => return xbart::fit(r, c, binary, n_positive, start, binned),
        TreeSettings::Forest(c) => {
            c.validate(p)?;
            let draws = (c.sample_fraction * n_positive as f64).ceil() as usize;
            (
                Growth {
                    depth: c.max_depth,
                    min_size: c.min_node_size,
                    mtry: c.mtry.unwrap_or_else(|| p.isqrt().max(1)),
                    l2: 0.0,
                    min_h: 0.0,
                    min_gain: 0.0,
                    forest: true,
                },
                c.n_trees,
                c.max_bins,
                draws,
                "uniform bootstrap of positive-weight rows with replacement",
                "weighted_histogram_forest_v1",
            )
        }
        TreeSettings::HistGbm(c) => {
            c.validate()?;
            (
                Growth {
                    depth: c.max_depth,
                    min_size: 1,
                    mtry: p,
                    l2: c.l2_leaf,
                    min_h: c.min_child_weight,
                    min_gain: c.min_split_gain,
                    forest: false,
                },
                c.n_rounds,
                c.max_bins,
                n_positive,
                "all positive-weight rows each round",
                "weighted_histogram_gbm_v2",
            )
        }
    };
    let domain = match r.response_kind {
        ResponseKind::Categorical(levels) => Some(levels.as_slice()),
        _ => None,
    };
    let bound = growth.workspace(
        n,
        p,
        max_bins,
        draws,
        count,
        domain.map(|levels| levels.len()),
    );
    let bound = admit_workspace(&r, bound, domain)?;
    let (weights, classes, positive, missing) = training_rows(&r, binary)?;
    let mut local = None;
    let binner = HistogramBinner::for_fit(&r, &positive, max_bins, binned, &mut local)?;
    let training = TreeTraining {
        // each thread's buffers are part of what one fit is admitted for.
        helpers: (r.workspace_bytes / bound.max(1)).saturating_sub(1),
        r: &r,
        weights: &weights,
        classes: &classes,
        positive: &positive,
        binner,
        growth,
        count,
        draws,
    };
    let fitted = match (r.response_kind, settings) {
        (ResponseKind::Categorical(_), TreeSettings::HistGbm(c)) => {
            training.softmax_boost(LearningRate(c.learning_rate))?
        }
        (ResponseKind::Categorical(_), TreeSettings::Forest(_)) => training.probability_forest()?,
        _ => training.scalar(settings, binary)?,
    };
    let loss = fitted.loss;
    let gradient = fitted.gradient;
    super::finite(&[loss, gradient])?;
    let diagnostics = TreeDiagnostics {
        settings,
        sampling,
        resolved_mtry: growth.mtry,
        rows_per_tree: draws,
        split_loss: match (growth.forest, r.response_kind) {
            (true, ResponseKind::Categorical(_)) => {
                "bag-normalised multiclass Brier impurity reduction"
            }
            (true, ResponseKind::Real) => "bag-normalised squared error reduction",
            (true, ResponseKind::Binary) => "bag-normalised Brier impurity reduction",
            (false, _) => {
                "training-normalised Newton gain with L2 leaf penalty and minimum split gain"
            }
        },
        thresholds_per_feature: binner.cuts.iter().map(Vec::len).collect(),
        binned_bytes: binner.binned_bytes(),
        total_nodes: fitted.nodes,
    };
    Ok(FittedModel {
        form: ModelForm::Trees(fitted.model),
        coefficients: Vec::new(),
        raw_coefficients_overflowed: false,
        standardized: None,
        linear_origin: None,
        active_classes: None,
        names: r.features.names.clone(),
        kind: r.response_kind.clone(),
        diagnostics: FitDiagnostics {
            request_source: r.request_source,
            task_identity: r.task_identity.into(),
            algorithm,
            elastic_net: None,
            trees: Some(diagnostics),
            hal: None,
            objective_definition: fitted.objective,
            controls: r.controls,
            iterations: count,
            objective: loss,
            // Gradients are with respect to the individual training predictions (logits for log loss).
            // Fixed-round tree growth has no coefficient convergence criterion.
            gradient_inf_norm: gradient,
            relative_gradient_norm: gradient / (1.0 + gradient),
            class_domain: classes.domain,
            class_counts: classes.counts,
            missing_classes: missing,
            weight_scale: weights.scale,
            scaled_weight_total: weights.scaled_total,
            workspace_bound_bytes: bound,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    })
}

struct TreeTraining<'a> {
    helpers: usize,
    r: &'a FitRequest<'a>,
    weights: &'a Weights,
    classes: &'a Classes,
    positive: &'a [usize],
    binner: &'a HistogramBinner,
    growth: Growth,
    count: usize,
    draws: usize,
}

/// The buffers one thread needs to grow trees.
struct Grower {
    scratch: TreeScratch,
    terms: Vec<Totals>,
    counts: Vec<u32>,
    rows: Vec<usize>,
    tree: FlatTree,
}

/// One helper's thread, returned when the helper ends.
struct Borrowed<'a>(&'a dyn SpareThreads);

impl Drop for Borrowed<'_> {
    fn drop(&mut self) {
        self.0.release(1);
    }
}

/// Take jobs until none is left or, on a helper, until its thread is needed elsewhere.
fn drain<J>(
    queue: &Mutex<impl Iterator<Item = (usize, J)>>,
    helper: Option<Borrowed<'_>>,
    mut work: impl FnMut(J) -> Result<(), Failure>,
) -> Result<(), (usize, Failure)> {
    loop {
        let mut jobs = queue.lock().unwrap_or_else(PoisonError::into_inner);
        // its thread can be recalled while a helper waits for the queue, so check after that.
        if helper.as_ref().is_some_and(|thread| thread.0.needed_back()) {
            return Ok(());
        }
        let Some((index, job)) = jobs.next() else {
            return Ok(());
        };
        drop(jobs);
        work(job).map_err(|failure| (index, failure))?;
    }
}

struct Trained {
    model: TreeModel,
    nodes: usize,
    objective: &'static str,
    loss: f64,
    gradient: f64,
}

impl TreeTraining<'_> {
    fn grower(&self) -> Grower {
        let n = self.weights.values.len();
        // admission allows a scalar tree this many nodes, and the last tree keeps the buffer. a
        // probability tree has storage of its own.
        let probabilities =
            self.growth.forest && matches!(self.r.response_kind, ResponseKind::Categorical(_));
        let nodes = if probabilities {
            0
        } else {
            self.growth.max_nodes(self.draws)
        };
        Grower {
            scratch: TreeScratch::default(),
            terms: vec![Totals::default(); n],
            counts: vec![0; if self.growth.forest { n } else { 0 }],
            rows: Vec::with_capacity(self.draws),
            tree: FlatTree::with_capacity(nodes),
        }
    }

    /// Run independent jobs on this thread and on any idle ones it can borrow. A helper stops
    /// between jobs when its thread is needed elsewhere. The jobs start in order, so the failure
    /// returned is the one that a serial run would meet first.
    fn run<J: Send>(
        &self,
        jobs: impl ExactSizeIterator<Item = J> + Send,
        growers: &mut Vec<Grower>,
        work: impl Fn(J, &mut Grower) -> Result<(), Failure> + Sync,
    ) -> Result<(), Failure> {
        // starting a thread costs about as much as scanning this many cells.
        const MIN_CELLS: usize = 1 << 17;
        let cells = self.positive.len() * self.r.features.names().len();
        let wanted = if cells < MIN_CELLS {
            0
        } else {
            self.helpers.min(jobs.len() - 1)
        };
        let mut borrowed = Vec::new();
        if let Some(spare) = self.r.spare.filter(|_| wanted > 0) {
            borrowed.extend((0..spare.reserve(wanted)).map(|_| Borrowed(spare)));
        }
        while growers.len() <= borrowed.len() {
            growers.push(self.grower());
        }
        let queue = Mutex::new(jobs.enumerate());
        let drain = |grower: &mut Grower, thread: Option<Borrowed<'_>>| {
            drain(&queue, thread, |job| {
                self.r.active()?;
                work(job, grower)
            })
        };
        let (own, others) = growers.split_first_mut().expect("this thread's grower");
        thread::scope(|scope| {
            let threads: Vec<_> = others
                .iter_mut()
                .zip(borrowed)
                .filter_map(|(grower, thread)| {
                    let drain = &drain;
                    thread::Builder::new()
                        .spawn_scoped(scope, move || drain(grower, Some(thread)))
                        .ok()
                })
                .collect();
            let mut first = drain(own, None).err();
            for thread in threads {
                match thread.join() {
                    Ok(Err(e)) if first.as_ref().is_none_or(|f| e.0 < f.0) => first = Some(e),
                    Ok(_) => (),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            first.map_or(Ok(()), |(_, failure)| Err(failure))
        })
    }

    /// O(n) bootstrap multiplicity collapse: draws `self.draws` indices with replacement
    /// in ascending row order, storing per-row multiplicities in `counts` and emitting each
    /// unique drawn row once in `rows` (~37% fewer rows to scan and partition, zero quicksort).
    fn bootstrap_collapsed(&self, counts: &mut [u32], rows: &mut Vec<usize>, rng: &mut SplitMix64) {
        for &i in rows.iter() {
            counts[i] = 0;
        }
        rows.clear();
        for _ in 0..self.draws {
            let idx = self.positive[rng.index(self.positive.len())];
            counts[idx] += 1;
        }
        for &i in self.positive {
            if counts[i] > 0 {
                rows.push(i);
            }
        }
    }

    /// Grow every tree of a forest. Each has its own random stream, so the trees do not depend
    /// on one another. `set_terms` fills the terms of the rows drawn for one tree.
    fn forest<T: Send>(
        &self,
        empty: impl Fn() -> T,
        set_terms: impl Fn(&[usize], &[u32], &mut [Totals]) + Sync,
        build: impl Fn(&mut TreeBuilder<'_>, &mut [usize], &mut FlatTree, bool) -> Result<T, Failure>
            + Sync,
    ) -> Result<Vec<T>, Failure> {
        // idle threads can join at the start of each batch.
        const BATCH: usize = 32;
        let classes = matches!(self.r.response_kind, ResponseKind::Categorical(_));
        let mut growers = Vec::new();
        let mut trees = Vec::with_capacity(self.count);
        while trees.len() < self.count {
            let first = trees.len();
            trees.resize_with(self.count.min(first + BATCH), &empty);
            self.run(
                trees[first..].iter_mut().enumerate(),
                &mut growers,
                |(offset, tree), grower| {
                    let t = first + offset;
                    let mut rng = SplitMix64::for_tree(self.r.random_stream, t);
                    // sampling is uniform. case weights act once in the empirical split loss.
                    // multiplicity collapse preserves exact draw counts and weighted sums in
                    // ascending row order while cutting per-node scans by ~37%.
                    self.bootstrap_collapsed(&mut grower.counts, &mut grower.rows, &mut rng);
                    set_terms(&grower.rows, &grower.counts, &mut grower.terms);
                    let mut builder = TreeBuilder {
                        scratch: &mut grower.scratch,
                        bins: self.binner,
                        terms: &grower.terms,
                        classes: classes.then_some(self.classes),
                        growth: &self.growth,
                        rng: &mut rng,
                        request: self.r,
                    };
                    *tree = build(
                        &mut builder,
                        &mut grower.rows,
                        &mut grower.tree,
                        t + 1 == self.count,
                    )?;
                    Ok(())
                },
            )?;
        }
        Ok(trees)
    }

    fn scalar(&self, settings: TreeSettings, binary: bool) -> Result<Trained, Failure> {
        let Self {
            r,
            weights,
            classes,
            positive,
            binner,
            growth,
            count,
            ..
        } = *self;
        let n = r.features.rows();
        let (y_anchor, y_delta_mean) = if binary {
            (0.0, 0.0)
        } else {
            super::anchored_response_moments(r.response, weights)?
        };
        let mut y_centred = if binary { Vec::new() } else { vec![0.0; n] };
        if !binary {
            for &i in positive {
                y_centred[i] = (r.response[i] - y_anchor) - y_delta_mean;
            }
        }
        let aggregation = if let TreeSettings::HistGbm(c) = settings {
            Aggregation::Boost {
                initial: if binary {
                    link::log_positive(classes.mass[0]) - link::log_positive(classes.mass[1])
                } else {
                    0.0
                },
                anchor: y_anchor,
                delta_mean: y_delta_mean,
                rate: LearningRate(c.learning_rate),
                logistic: binary,
            }
        } else {
            Aggregation::Average {
                anchor: y_anchor,
                delta_mean: y_delta_mean,
            }
        };
        let need_scores = !growth.forest || r.compute_training_diagnostics();
        let mut scores = if need_scores {
            vec![aggregation.initial(); n]
        } else {
            Vec::new()
        };
        let response = |i: usize| if binary { r.response[i] } else { y_centred[i] };
        let trees = if growth.forest {
            let trees = self.forest(
                || FlatTree::with_capacity(0),
                |rows, counts, terms| {
                    let mass: f64 = rows
                        .iter()
                        .map(|&i| f64::from(counts[i]) * weights.values[i])
                        .sum();
                    for &i in rows {
                        let w = f64::from(counts[i]) * weights.values[i] / mass;
                        terms[i] = Totals::weighted_row(-w * response(i), w, counts[i] as usize);
                    }
                },
                |builder, rows, tree, last| {
                    builder.build(rows, tree, |_, _| Ok(()))?;
                    Ok(tree.retain_nodes(last))
                },
            )?;
            if need_scores {
                for tree in &trees {
                    for &i in positive {
                        scores[i] += tree.predict(r.features.row(i))?;
                        super::finite(&[scores[i]])?;
                    }
                }
            }
            trees
        } else {
            let mut trees = Vec::with_capacity(count);
            let Grower {
                mut scratch,
                mut terms,
                mut rows,
                mut tree,
                ..
            } = self.grower();
            for t in 0..count {
                r.active()?;
                let mut rng = SplitMix64::for_tree(r.random_stream, t);
                rows.clear();
                rows.extend_from_slice(positive);
                for &i in &rows {
                    let w = weights.values[i];
                    let y = response(i);
                    terms[i] = if binary {
                        let (p, q) = link::probabilities(scores[i]);
                        Totals::row(w * if y == 1.0 { -q } else { p }, w * p * q)
                    } else {
                        Totals::row(w * (scores[i] - y), w)
                    };
                }
                let round_growth = growth.relative_to_root(rows.iter().map(|&i| terms[i].h).sum());
                let mut builder = TreeBuilder {
                    scratch: &mut scratch,
                    bins: binner,
                    terms: &terms,
                    classes: None,
                    growth: &round_growth,
                    rng: &mut rng,
                    request: r,
                };
                builder.build_from_all(&mut rows, &mut tree, |rows, value| {
                    let step = aggregation.increment(value);
                    for &i in rows {
                        scores[i] += step;
                        super::finite(&[scores[i]])?;
                    }
                    Ok(())
                })?;
                trees.push(tree.retain_nodes(t + 1 == count));
            }
            trees
        };
        let logistic = binary && !growth.forest;
        let mut loss = 0.0;
        let mut gradient = 0.0_f64;
        if need_scores {
            for &i in positive {
                let w = weights.values[i];
                let y = r.response[i];
                let residual = if logistic {
                    let (p, q) = link::probabilities(scores[i]);
                    if y == 1.0 {
                        -q
                    } else {
                        p
                    }
                } else if growth.forest {
                    let pred = y_anchor + (y_delta_mean + scores[i] / count as f64);
                    pred - y
                } else {
                    let pred = y_anchor + (y_delta_mean + scores[i]);
                    pred - y
                };
                loss += if logistic {
                    w * link::log_loss(scores[i], y)
                } else {
                    0.5 * w * residual * residual
                };
                gradient = gradient.max((w * residual).abs());
            }
        }

        Ok(Trained {
            nodes: trees.iter().map(FlatTree::node_count).sum(),
            model: TreeModel::Scalar(TreeEnsemble { aggregation, trees }),
            objective: if logistic {
                "normalised training log loss of the final ensemble"
            } else {
                "normalised training half squared error of the final ensemble"
            },
            loss,
            gradient,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn probability_leaf_sums_repeated_subnormal_draws_before_normalising() {
        let x = crate::DesignMatrix::new(
            (0..5).map(|i| i.to_string()).collect(),
            vec!["constant".into()],
            vec![0.0; 5],
        )
        .unwrap();
        let kind = ResponseKind::Categorical(vec![0, 1, 2]);
        let eps = f64::from_bits(1);
        let weights = [1.0, eps, eps, eps, eps];
        // stream 23 draws rows [0, 0, 0, 3, 3], giving class 1 mass 2 * eps in the only leaf.
        let request = FitRequest::unchecked_for_benchmark(
            "subnormal leaf",
            &kind,
            &x,
            &[0., 2., 2., 1., 2.],
            &weights,
        )
        .with_random_stream(23);
        let model = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 1,
                ..Default::default()
            },
        }
        .fit(request)
        .unwrap();
        let prediction = model
            .predict(crate::PredictRequest { features: &x })
            .unwrap();
        assert_eq!(prediction.values[0], [1.0, eps, 0.0]);
    }

    #[derive(Default)]
    struct Spare {
        limit: usize,
        lent: AtomicUsize,
        most: AtomicUsize,
        granted: AtomicUsize,
        cancel: Option<AtomicBool>,
        // helpers may take this many jobs before every thread is needed elsewhere.
        jobs: Option<AtomicUsize>,
        recalled: AtomicUsize,
    }

    impl SpareThreads for Spare {
        fn reserve(&self, wanted: usize) -> usize {
            if let Some(flag) = &self.cancel {
                flag.store(true, Ordering::SeqCst);
            }
            let count = wanted.min(self.limit);
            self.granted.fetch_add(count, Ordering::SeqCst);
            let lent = self.lent.fetch_add(count, Ordering::SeqCst) + count;
            self.most.fetch_max(lent, Ordering::SeqCst);
            count
        }
        fn needed_back(&self) -> bool {
            let needed = self.jobs.as_ref().is_some_and(|jobs| {
                let take = |left: usize| left.checked_sub(1);
                jobs.fetch_update(Ordering::SeqCst, Ordering::SeqCst, take)
                    .is_err()
            });
            self.recalled.fetch_add(needed.into(), Ordering::SeqCst);
            needed
        }
        fn release(&self, count: usize) {
            assert_eq!(count, 1, "each helper returns its own thread");
            self.lent.fetch_sub(count, Ordering::SeqCst);
        }
    }

    fn trees(learner: &dyn Learner, request: FitRequest<'_>) -> String {
        let crate::ModelForm::Trees(model) = learner.fit(request).unwrap().form else {
            panic!("expected trees");
        };
        serde_json::to_string(&model).unwrap()
    }

    #[test]
    fn borrowed_threads_change_no_tree_and_are_always_returned() {
        // just enough cells for a fit to ask for threads.
        let (n, p) = (4096, 32);
        let mut rng = SplitMix64::for_tree(5, 0);
        let x = crate::DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            (0..n * p).map(|_| rng.uniform()).collect(),
        )
        .unwrap();
        let score: Vec<_> = (0..n).map(|i| x.row(i)[0] + rng.uniform()).collect();
        let class: Vec<_> = score.iter().map(|s| (s * 1.5).floor()).collect();
        let weights = vec![1.0; n];
        let categorical = ResponseKind::Categorical(vec![0, 1, 2]);
        let forest = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 9,
                max_depth: 3,
                ..Default::default()
            },
        };
        let boosting = WeightedHistGbmLearner {
            config: HistGbmConfig {
                n_rounds: 3,
                max_depth: 3,
                ..Default::default()
            },
        };
        let fits: [(&dyn Learner, &ResponseKind, &[f64]); 3] = [
            (&forest, &ResponseKind::Real, &score),
            (&forest, &categorical, &class),
            (&boosting, &categorical, &class),
        ];
        for (learner, kind, y) in fits {
            let request = FitRequest::unchecked_for_benchmark("spare", kind, &x, y, &weights);
            let alone = trees(learner, request);
            for limit in [0, 1, 6] {
                let spare = Spare {
                    limit,
                    ..Default::default()
                };
                assert_eq!(trees(learner, request.with_spare_threads(&spare)), alone);
                assert_eq!(spare.lent.load(Ordering::SeqCst), 0);
                assert_eq!(spare.most.load(Ordering::SeqCst) > 0, limit > 0);
            }
            // helpers that must leave after a few jobs, or at once, also change nothing.
            for jobs in [0, 1, 4] {
                let spare = Spare {
                    limit: 3,
                    jobs: Some(AtomicUsize::new(jobs)),
                    ..Default::default()
                };
                assert_eq!(trees(learner, request.with_spare_threads(&spare)), alone);
                assert_eq!(spare.lent.load(Ordering::SeqCst), 0);
                let [granted, recalled] =
                    [&spare.granted, &spare.recalled].map(|n| n.load(Ordering::SeqCst));
                assert!(granted > 0 && (jobs > 0 || recalled == granted));
            }
            // cancel once threads are borrowed, so that every worker stops early.
            let spare = Spare {
                limit: 2,
                cancel: Some(AtomicBool::new(false)),
                ..Default::default()
            };
            let request = request
                .with_cancellation(spare.cancel.as_ref().unwrap())
                .with_spare_threads(&spare);
            assert_eq!(
                learner.fit(request).unwrap_err().failure,
                Failure::Cancelled
            );
            assert_eq!(spare.lent.load(Ordering::SeqCst), 0);
            assert!(spare.most.load(Ordering::SeqCst) > 0);
        }
    }

    #[test]
    fn a_recalled_helper_takes_no_further_job() {
        struct Recall<'a, I> {
            queue: &'a Mutex<I>,
            jobs: AtomicUsize,
            lent: AtomicUsize,
        }
        impl<I: Send> SpareThreads for Recall<'_, I> {
            fn reserve(&self, _: usize) -> usize {
                0
            }
            fn needed_back(&self) -> bool {
                // checked any earlier, it would miss a recall made while the helper waits.
                assert!(self.queue.try_lock().is_err(), "the helper has yet to wait");
                let take = |left: usize| left.checked_sub(1);
                let (set, fetch) = (Ordering::SeqCst, Ordering::SeqCst);
                self.jobs.fetch_update(set, fetch, take).is_err()
            }
            fn release(&self, count: usize) {
                self.lent.fetch_sub(count, Ordering::SeqCst);
            }
        }
        for jobs in 0..4 {
            let queue = Mutex::new((0..6).enumerate());
            let spare = Recall {
                queue: &queue,
                jobs: AtomicUsize::new(jobs),
                lent: AtomicUsize::new(1),
            };
            let mut done = Vec::new();
            let mut take = |helper| {
                let result = drain(&queue, helper, |job| {
                    done.push(job);
                    Ok(())
                });
                result.unwrap();
                done.len()
            };
            assert_eq!(take(Some(Borrowed(&spare))), jobs);
            assert_eq!(spare.lent.load(Ordering::SeqCst), 0);
            // the calling thread is never recalled, so it finishes the queue.
            assert_eq!(take(None), 6);
            assert_eq!(done, [0, 1, 2, 3, 4, 5]);
        }
    }

    #[test]
    fn xbart_rejects_malformed_retained_sweeps() {
        for (sweeps, n_trees, retained) in [
            (0, 2, 0),
            (2, 0, 0),
            (2, 2, 3),
            (2, 2, 2),
            (usize::MAX, 2, 0),
        ] {
            let model = TreeEnsemble {
                aggregation: Aggregation::Posterior {
                    centre: 0.0,
                    delta_mean: 0.0,
                    scale: 1.0,
                    sweeps,
                    n_trees,
                    logistic: true,
                },
                trees: (0..retained)
                    .map(|_| {
                        let mut tree = FlatTree::with_capacity(1);
                        tree.push_leaf(0.0);
                        tree
                    })
                    .collect(),
            };
            assert_eq!(model.predict(&[]), Err(Failure::NumericalFailure));
        }
    }

    #[test]
    fn tree_major_batch_prediction_matches_row_major_bit_for_bit() {
        let n = 300;
        let p = 6;
        let mut data = Vec::with_capacity(n * p);
        let mut y_real = Vec::with_capacity(n);
        let mut y_bin = Vec::with_capacity(n);
        let mut y_cat = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..p {
                let v = ((i * (j + 5) * 17 + j * 13) % 101) as f64 / 101.0 - 0.5;
                data.push(v);
                s += (j as f64 + 1.0) * v;
            }
            y_real.push(s);
            y_bin.push(if s > 0.0 { 1.0 } else { 0.0 });
            y_cat.push(if s < -1.0 {
                0.0
            } else if s < 1.0 {
                1.0
            } else {
                2.0
            });
            w.push(1.0 + (i % 3) as f64 * 0.5);
        }
        let x = crate::DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            data,
        )
        .unwrap();
        let cat = ResponseKind::Categorical(vec![0, 1, 2]);
        let f_real = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 8,
                max_depth: 6,
                ..Default::default()
            },
        };
        let g_bin = WeightedHistGbmLearner {
            config: HistGbmConfig {
                n_rounds: 8,
                max_depth: 3,
                ..Default::default()
            },
        };
        let xb_bin = WeightedXbartLearner {
            config: XbartConfig {
                n_trees: 5,
                burn_in: 2,
                n_sweeps: 4,
                ..Default::default()
            },
        };
        let g_real = WeightedHistGbmLearner {
            config: HistGbmConfig {
                n_rounds: 8,
                max_depth: 3,
                ..Default::default()
            },
        };
        let xb_real = WeightedXbartLearner {
            config: XbartConfig {
                n_trees: 5,
                burn_in: 2,
                n_sweeps: 4,
                ..Default::default()
            },
        };
        let f_bin = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 8,
                max_depth: 6,
                ..Default::default()
            },
        };
        let f_cat = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 8,
                max_depth: 5,
                ..Default::default()
            },
        };
        let g_cat = WeightedHistGbmLearner {
            config: HistGbmConfig {
                n_rounds: 6,
                max_depth: 3,
                ..Default::default()
            },
        };
        let learners: Vec<(&dyn crate::Learner, &ResponseKind, &[f64])> = vec![
            (&f_real, &ResponseKind::Real, &y_real),
            (&f_bin, &ResponseKind::Binary, &y_bin),
            (&g_real, &ResponseKind::Real, &y_real),
            (&g_bin, &ResponseKind::Binary, &y_bin),
            (&xb_real, &ResponseKind::Real, &y_real),
            (&xb_bin, &ResponseKind::Binary, &y_bin),
            (&f_cat, &cat, &y_cat),
            (&g_cat, &cat, &y_cat),
        ];
        for (learner, kind, y) in learners {
            let req = FitRequest::unchecked_for_benchmark("parity", kind, &x, y, &w);
            let fitted = learner.fit(req).unwrap();
            let crate::ModelForm::Trees(ref tree_model) = fitted.form else {
                panic!("expected tree model");
            };
            let mut batch_rows = Vec::with_capacity(n);
            tree_model
                .predict_batch_slices(&x, |_, row| {
                    batch_rows.push(row.to_vec());
                    Ok(())
                })
                .unwrap();
            let mut scratch = Vec::new();
            let mut row_out = Vec::new();
            assert_eq!(batch_rows.len(), n);
            for (i, batch_row) in batch_rows.iter().enumerate() {
                tree_model
                    .predict_into(x.row(i), &mut scratch, &mut row_out)
                    .unwrap();
                assert_eq!(batch_row.len(), row_out.len(), "row {i} width mismatch");
                for (a, b) in batch_row.iter().zip(&row_out) {
                    assert_eq!(a.to_bits(), b.to_bits(), "row {i} bit mismatch");
                }
            }
        }
    }
}
