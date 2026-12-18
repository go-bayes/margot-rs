//! Weighted grow-from-root backfitting. The Gaussian residual variance shrinks towards
//! one on the standardised scale. Binary predictions average the retained probabilities.
#![forbid(unsafe_code)]
use super::{
    arena::{subtract_totals_per_feature, FlatTree, Growth, HistogramBinner, SplitMix64, Totals},
    link, training_rows, Aggregation, BinnedFeatures, TreeDiagnostics, TreeEnsemble, TreeSettings,
};
use crate::{
    numeric::finite, Failure, FitDiagnostics, FitOutcome, FitRequest, FittedModel, Learner,
    ModelForm,
};
use serde::{Deserialize, Serialize};
use std::{f64::consts::TAU, mem::size_of, time::Instant};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct XbartConfig {
    pub n_trees: usize,
    pub burn_in: usize,
    /// Number of retained sweeps, each containing a complete ensemble.
    pub n_sweeps: usize,
    pub max_depth: usize,
    pub max_bins: usize,
    pub min_node_size: usize,
    pub prior_alpha: f64,
    pub prior_beta: f64,
    /// Variance of the ensemble prior on the standardised outcome or logit scale.
    pub leaf_prior_scale: f64,
}

impl Default for XbartConfig {
    fn default() -> Self {
        Self {
            n_trees: 30,
            burn_in: 8,
            n_sweeps: 15,
            max_depth: 5,
            max_bins: 64,
            min_node_size: 5,
            prior_alpha: 0.95,
            prior_beta: 1.25,
            leaf_prior_scale: 0.25,
        }
    }
}

impl XbartConfig {
    pub fn validate(&self) -> Result<(), Failure> {
        if self.n_trees == 0
            || self.n_sweeps == 0
            || self.min_node_size == 0
            || !(1..=10).contains(&self.max_depth)
            || !(2..=256).contains(&self.max_bins)
            || !(self.prior_alpha > 0.0 && self.prior_alpha < 1.0)
            || !self.prior_beta.is_finite()
            || self.prior_beta < 0.0
            || !self.leaf_prior_scale.is_finite()
            || self.leaf_prior_scale <= 0.0
            || self
                .burn_in
                .checked_add(self.n_sweeps)
                .and_then(|n| n.checked_mul(self.n_trees))
                .is_none()
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct WeightedXbartLearner {
    pub config: XbartConfig,
}

impl Learner for WeightedXbartLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        super::fit_tree(r, TreeSettings::Xbart(self.config), None)
    }
}

impl WeightedXbartLearner {
    pub fn fit_binned(&self, r: FitRequest<'_>, binned: &BinnedFeatures<'_>) -> FitOutcome {
        super::fit_tree(r, TreeSettings::Xbart(self.config), Some(binned))
    }
}

struct Gaussian {
    variance: f64,
    prior_variance: f64,
}

impl Gaussian {
    fn posterior(&self, total: Totals) -> (f64, f64) {
        let denominator = total.h + self.variance / self.prior_variance;
        (total.g / denominator, self.variance / denominator)
    }

    // Integrate the Gaussian likelihood against N(0, prior_variance).
    // The common sum of squared residuals cancels between the stop and cut options.
    fn log_marginal(&self, total: Totals) -> f64 {
        let (mean, _) = self.posterior(total);
        0.5 * (mean * total.g / self.variance
            - (total.h * self.prior_variance / self.variance).ln_1p())
    }

    fn draw(&self, total: Totals, rng: &mut SplitMix64) -> f64 {
        let (mean, variance) = self.posterior(total);
        let normal = (-2.0 * rng.uniform().ln()).sqrt() * (TAU * rng.uniform()).cos();
        mean + variance.sqrt() * normal
    }
}

struct Cut {
    feature: usize,
    bin: usize,
    log_weight: f64,
}

#[derive(Default)]
struct Scratch {
    histograms: Vec<Vec<Totals>>,
    recount_features: Vec<usize>,
    cuts: Vec<Cut>,
    suffix: Vec<Totals>,
    block_gh: Vec<Totals>,
}

struct Sampler<'a> {
    scratch: &'a mut Scratch,
    config: XbartConfig,
    request: &'a FitRequest<'a>,
    bins: &'a HistogramBinner,
    terms: &'a [Totals],
    gaussian: Gaussian,
    rng: &'a mut SplitMix64,
}

impl Sampler<'_> {
    fn choose_from_hist(
        &mut self,
        row_count: usize,
        hist: &[Totals],
        total: Totals,
        depth: usize,
    ) -> Result<Option<Cut>, Failure> {
        if depth == self.config.max_depth || row_count / 2 < self.config.min_node_size {
            return Ok(None);
        }
        let Scratch { cuts, suffix, .. } = &mut *self.scratch;
        cuts.clear();
        for (feature, offsets) in self.bins.offsets.windows(2).enumerate() {
            let bins = &hist[offsets[0]..offsets[1]];
            if bins.len() == 1 {
                continue;
            }
            let mut right = Totals::default();
            suffix.clear();
            for &bin in bins.iter().rev() {
                suffix.push(right);
                right.add(bin);
            }
            let mut left = Totals::default();
            for (bin, (&cell, &right)) in bins.iter().zip(suffix.iter().rev()).enumerate() {
                left.add(cell);
                if cell.count > 0
                    && left.count >= self.config.min_node_size
                    && right.count >= self.config.min_node_size
                {
                    cuts.push(Cut {
                        feature,
                        bin,
                        log_weight: self.gaussian.log_marginal(left)
                            + self.gaussian.log_marginal(right),
                    });
                }
            }
        }
        if cuts.is_empty() {
            return Ok(None);
        }

        // Split prior mass is shared uniformly among the admissible cuts at this node.
        let log_split =
            self.config.prior_alpha.ln() - self.config.prior_beta * (depth as f64).ln_1p();
        let stop = (-log_split.exp()).ln_1p() + self.gaussian.log_marginal(total);
        let log_prior_per_cut = log_split - (cuts.len() as f64).ln();
        let mut largest = stop;
        for cut in cuts.iter_mut() {
            cut.log_weight += log_prior_per_cut;
            largest = largest.max(cut.log_weight);
        }
        let stop_mass = (stop - largest).exp();
        let mut sum = stop_mass;
        for cut in cuts.iter_mut() {
            sum += (cut.log_weight - largest).exp();
            cut.log_weight = sum;
        }
        finite(&[sum])?;
        let draw = self.rng.uniform() * sum;
        if draw < stop_mass {
            return Ok(None);
        }
        let index = cuts
            .partition_point(|cut| cut.log_weight <= draw)
            .min(cuts.len() - 1);
        Ok(Some(cuts.swap_remove(index)))
    }

    fn draw_leaf(
        &mut self,
        tree: &mut FlatTree,
        rows: &[usize],
        total: Totals,
        fitted: &mut [f64],
    ) -> Result<usize, Failure> {
        let value = self.gaussian.draw(total, self.rng);
        finite(&[value])?;
        for &i in rows {
            fitted[i] = value;
        }
        Ok(tree.push_leaf(value))
    }

    fn sum_rows(&self, rows: &[usize]) -> Totals {
        let mut total = Totals::default();
        for &i in rows {
            total.add(self.terms[i]);
        }
        total
    }

    fn grow(
        &mut self,
        tree: &mut FlatTree,
        rows: &mut [usize],
        fitted: &mut [f64],
    ) -> Result<usize, Failure> {
        let total = self.sum_rows(rows);
        if self.config.max_depth == 0 || rows.len() / 2 < self.config.min_node_size {
            return self.draw_leaf(tree, rows, total, fitted);
        }
        let mut hist = self.scratch.histograms.pop().unwrap_or_default();
        self.bins.histogram_with_scratch(
            rows,
            self.terms,
            self.request,
            &mut hist,
            &mut self.scratch.block_gh,
        )?;
        let node = self.grow_with_hist(tree, rows, &mut hist, total, fitted, 0, total.h)?;
        self.scratch.histograms.push(hist);
        Ok(node)
    }

    #[allow(clippy::too_many_arguments)]
    fn grow_with_hist(
        &mut self,
        tree: &mut FlatTree,
        rows: &mut [usize],
        hist: &mut Vec<Totals>,
        total: Totals,
        fitted: &mut [f64],
        depth: usize,
        root_mass: f64,
    ) -> Result<usize, Failure> {
        self.request.active()?;
        let Some(cut) = self.choose_from_hist(rows.len(), hist, total, depth)? else {
            return self.draw_leaf(tree, rows, total, fitted);
        };
        let node = tree.push_leaf(0.0);
        let (left, right) = self.bins.partition(rows, cut.feature, cut.bin);
        let threshold = self.bins.cuts[cut.feature][cut.bin];
        let left_can_split =
            depth + 1 < self.config.max_depth && left.len() / 2 >= self.config.min_node_size;
        let right_can_split =
            depth + 1 < self.config.max_depth && right.len() / 2 >= self.config.min_node_size;
        let (l, r) = if !left_can_split && !right_can_split {
            let left_total = self.sum_rows(left);
            let right_total = self.sum_rows(right);
            let l = self.draw_leaf(tree, left, left_total, fitted)?;
            let r = self.draw_leaf(tree, right, right_total, fitted)?;
            (l, r)
        } else if left.len() <= right.len() {
            let mut small_hist = self.scratch.histograms.pop().unwrap_or_default();
            self.bins.histogram_with_scratch(
                left,
                self.terms,
                self.request,
                &mut small_hist,
                &mut self.scratch.block_gh,
            )?;
            subtract_totals_per_feature(
                hist,
                &small_hist,
                &self.bins.offsets,
                root_mass,
                &mut self.scratch.recount_features,
            );
            if !self.scratch.recount_features.is_empty() {
                let recount = std::mem::take(&mut self.scratch.recount_features);
                self.bins.histogram_features_with_scratch(
                    right,
                    &recount,
                    self.terms,
                    self.request,
                    hist,
                    &mut self.scratch.block_gh,
                )?;
                self.scratch.recount_features = recount;
            }
            let left_total = self.sum_rows(left);
            let right_total = self.sum_rows(right);
            // Always recurse left before right so RNG draws remain identical.
            let l = if left_can_split {
                self.grow_with_hist(
                    tree,
                    left,
                    &mut small_hist,
                    left_total,
                    fitted,
                    depth + 1,
                    root_mass,
                )?
            } else {
                self.draw_leaf(tree, left, left_total, fitted)?
            };
            self.scratch.histograms.push(small_hist);
            let r = if right_can_split {
                self.grow_with_hist(tree, right, hist, right_total, fitted, depth + 1, root_mass)?
            } else {
                self.draw_leaf(tree, right, right_total, fitted)?
            };
            (l, r)
        } else {
            let mut small_hist = self.scratch.histograms.pop().unwrap_or_default();
            self.bins.histogram_with_scratch(
                right,
                self.terms,
                self.request,
                &mut small_hist,
                &mut self.scratch.block_gh,
            )?;
            subtract_totals_per_feature(
                hist,
                &small_hist,
                &self.bins.offsets,
                root_mass,
                &mut self.scratch.recount_features,
            );
            if !self.scratch.recount_features.is_empty() {
                let recount = std::mem::take(&mut self.scratch.recount_features);
                self.bins.histogram_features_with_scratch(
                    left,
                    &recount,
                    self.terms,
                    self.request,
                    hist,
                    &mut self.scratch.block_gh,
                )?;
                self.scratch.recount_features = recount;
            }
            let left_total = self.sum_rows(left);
            let right_total = self.sum_rows(right);
            // Always recurse left before right so RNG draws remain identical.
            let l = if left_can_split {
                self.grow_with_hist(tree, left, hist, left_total, fitted, depth + 1, root_mass)?
            } else {
                self.draw_leaf(tree, left, left_total, fitted)?
            };
            let r = if right_can_split {
                self.grow_with_hist(
                    tree,
                    right,
                    &mut small_hist,
                    right_total,
                    fitted,
                    depth + 1,
                    root_mass,
                )?
            } else {
                self.draw_leaf(tree, right, right_total, fitted)?
            };
            self.scratch.histograms.push(small_hist);
            (l, r)
        };
        tree.set_split(node, cut.feature, threshold, l, r)?;
        Ok(node)
    }
}

pub(super) fn fit(
    r: FitRequest<'_>,
    c: XbartConfig,
    binary: bool,
    draws: usize,
    start: Instant,
    binned: Option<&BinnedFeatures<'_>>,
) -> Result<FittedModel, Failure> {
    c.validate()?;
    let n = r.features.rows();
    let p = r.features.names().len();
    let retained = c.n_sweeps * c.n_trees;
    let geometry = Growth {
        depth: c.max_depth,
        min_size: c.min_node_size,
        mtry: p,
        l2: 0.0,
        min_h: 0.0,
        min_gain: 0.0,
        forest: false,
    };
    let common = geometry.workspace(n, p, c.max_bins, draws, retained, None)?;
    // In addition to the arena bound, admit all current tree contributions, working
    // responses, sweep averages and the largest list of candidate cuts.
    let extra = (|| {
        let columns = c
            .n_trees
            .checked_add(8)?
            .checked_mul(n)?
            .checked_mul(size_of::<f64>())?;
        let vectors = c.n_trees.checked_mul(size_of::<Vec<f64>>())?;
        let cuts = p.checked_mul(c.max_bins)?.checked_mul(size_of::<Cut>())?;
        columns.checked_add(vectors)?.checked_add(cuts)
    })();
    let bound = extra
        .and_then(|b| b.checked_add(common))
        .filter(|&b| b <= r.workspace_bytes && b <= isize::MAX as usize)
        .ok_or(Failure::WorkspaceExceeded)?;
    let (weights, classes, positive, _missing) = training_rows(&r, binary)?;
    let mut local = None;
    let bins = HistogramBinner::for_fit(&r, &positive, c.max_bins, binned, &mut local)?;
    let w = &weights.values;
    let effective_n = 1.0 / w.iter().map(|w| w * w).sum::<f64>();
    let first = r.response[positive[0]];
    let (centre, delta_mean, scale) = if binary {
        (
            link::log_positive(classes.mass[0]) - link::log_positive(classes.mass[1]),
            0.0,
            1.0,
        )
    } else if positive.iter().all(|&i| r.response[i] == first) {
        (first, 0.0, 0.0)
    } else {
        let (y_anchor, y_delta_mean) =
            super::super::anchored_response_moments(r.response, &weights)?;
        let sd = positive
            .iter()
            .map(|&i| {
                let d = (r.response[i] - y_anchor) - y_delta_mean;
                w[i] * d * d
            })
            .sum::<f64>()
            .sqrt();
        (y_anchor, y_delta_mean, sd)
    };
    finite(&[centre, delta_mean, scale])?;
    let mut trees = Vec::with_capacity(retained);
    let compute_diag = r.compute_training_diagnostics();
    // Binary fits accumulate the log sum of the observed class probabilities.
    let mut posterior_sum = if compute_diag {
        vec![if binary { f64::NEG_INFINITY } else { 0.0 }; n]
    } else {
        Vec::new()
    };
    let mut iterations = 0;
    if scale > 0.0 {
        let sweeps = c.burn_in + c.n_sweeps;
        let mut contributions = vec![vec![0.0; n]; c.n_trees];
        let mut score = vec![if binary { centre } else { 0.0 }; n];
        let mut terms = vec![Totals::default(); n];
        let mut working = vec![0.0; n];
        let mut precision = vec![0.0; n];
        let mut rows = positive.clone();
        let mut tree = FlatTree::with_capacity(geometry.max_nodes(draws));
        let mut variance = 1.0;
        let prior_variance = c.leaf_prior_scale / c.n_trees as f64;
        let mut scratch = Scratch {
            cuts: Vec::with_capacity(bins.cuts.iter().map(Vec::len).sum()),
            suffix: Vec::with_capacity(c.max_bins),
            ..Default::default()
        };
        for sweep in 0..sweeps {
            r.active()?;
            for &i in &positive {
                let (z, curvature) = if binary {
                    let (p, q) = link::probabilities(score[i]);
                    let h = (p * q).max(1e-6);
                    let update = if r.response[i] == 1.0 { q / h } else { -p / h };
                    (score[i] + update, h)
                } else {
                    (((r.response[i] - centre) - delta_mean) / scale, 1.0)
                };
                finite(&[z])?;
                working[i] = z;
                precision[i] = effective_n * w[i] * curvature;
            }
            for (index, fitted) in contributions.iter_mut().enumerate() {
                r.active()?;
                for &i in &positive {
                    score[i] -= fitted[i];
                    terms[i] = Totals::row(precision[i] * (working[i] - score[i]), precision[i]);
                }
                let mut rng = SplitMix64::for_tree(r.random_stream, sweep * c.n_trees + index);
                tree.clear();
                rows.copy_from_slice(&positive);
                Sampler {
                    config: c,
                    request: &r,
                    scratch: &mut scratch,
                    bins,
                    terms: &terms,
                    gaussian: Gaussian {
                        variance,
                        prior_variance,
                    },
                    rng: &mut rng,
                }
                .grow(&mut tree, &mut rows, fitted)?;
                for &i in &positive {
                    score[i] += fitted[i];
                }
                if sweep >= c.burn_in {
                    trees.push(tree.retain_nodes(trees.len() + 1 == retained));
                }
            }
            if !binary {
                let rss = positive
                    .iter()
                    .map(|&i| w[i] * (working[i] - score[i]).powi(2))
                    .sum::<f64>();
                finite(&[rss])?;
                // Three prior observations at variance one on the standardised scale.
                variance = ((3.0 + effective_n * rss) / (3.0 + effective_n)).max(1e-4);
            }
            if compute_diag && sweep >= c.burn_in {
                for &i in &positive {
                    if binary {
                        let log_p = -link::log_loss(score[i], r.response[i]);
                        let previous = posterior_sum[i];
                        posterior_sum[i] =
                            log_p.max(previous) + (-(log_p - previous).abs()).exp().ln_1p();
                    } else {
                        posterior_sum[i] += score[i];
                    }
                }
            }
        }
        iterations = sweeps;
    }
    let aggregation = Aggregation::Posterior {
        centre,
        delta_mean,
        scale,
        sweeps: c.n_sweeps,
        n_trees: if scale > 0.0 { c.n_trees } else { 0 },
        logistic: binary,
    };
    let mut loss = 0.0;
    let mut gradient = 0.0_f64;
    if compute_diag {
        for &i in &positive {
            let (row_loss, error) = if binary {
                let log_p = (posterior_sum[i] - (c.n_sweeps as f64).ln()).min(0.0);
                (-log_p, log_p.exp_m1())
            } else {
                let pred = centre + (delta_mean + scale * (posterior_sum[i] / c.n_sweeps as f64));
                let error = pred - r.response[i];
                (0.5 * error * error, error)
            };
            loss += w[i] * row_loss;
            gradient = gradient.max((w[i] * error).abs());
        }
    }
    finite(&[loss, gradient])?;
    let diagnostics = TreeDiagnostics {
        settings: TreeSettings::Xbart(c),
        sampling: "Gaussian leaf draws and depth-dependent split sampling",
        split_loss: "Gaussian log marginal likelihood with effective-sample-size weights",
        rows_per_tree: draws,
        resolved_mtry: p,
        thresholds_per_feature: bins.cuts.iter().map(Vec::len).collect(),
        binned_bytes: bins.binned_bytes(),
        total_nodes: trees.iter().map(FlatTree::node_count).sum(),
    };
    Ok(FittedModel {
        form: ModelForm::Trees(super::TreeModel::Scalar(TreeEnsemble {
            aggregation,
            trees,
        })),
        coefficients: Vec::new(),
        raw_coefficients_overflowed: false,
        standardized: None,
        linear_origin: None,
        active_classes: None,
        names: r.features.names().to_vec(),
        kind: r.response_kind.clone(),
        diagnostics: FitDiagnostics {
            request_source: r.request_source,
            task_identity: r.task_identity.into(),
            algorithm: "weighted_xbart_v1",
            elastic_net: None,
            trees: Some(diagnostics),
            hal: None,
            objective_definition: if binary {
                "normalised training log loss at the average retained probability"
            } else {
                "normalised training half squared error at the average retained prediction"
            },
            controls: r.controls,
            iterations,
            objective: loss,
            gradient_inf_norm: gradient,
            relative_gradient_norm: gradient / (1.0 + gradient),
            class_domain: classes.domain,
            class_counts: classes.counts,
            missing_classes: vec![],
            weight_scale: weights.scale,
            scaled_weight_total: weights.scaled_total,
            workspace_bound_bytes: bound,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    })
}
