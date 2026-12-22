use super::*;
mod elastic;
mod hal;
mod ordinal;
mod rows;
pub(crate) mod trees;
use crate::numeric::{
    cholesky, factor_cholesky, finite, inner, norm, relative_norm, solve_factored, Weights,
};
pub use elastic::{CvPenaltyGrid, WeightedElasticNetLearner};
pub use hal::{HalConfig, HalDiagnostics, HalModel, HalTerm, WeightedHalLearner};
pub(crate) use ordinal::probabilities as ordinal_probabilities;
use rows::{RowBlock, ROWS};
use std::{collections::BTreeMap, time::Instant};

#[derive(Clone, Copy, Debug)]
enum Method<'a> {
    Ordinal,
    Elastic {
        alpha: f64,
        standardize: bool,
        start: Option<&'a [f64]>,
    },
    Mean,
    Ridge,
    Logistic,
    Multinomial,
}
macro_rules! learner {
    ($name:ident,$method:ident) => {
        pub struct $name;
        impl Learner for $name {
            fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
                fit(r, Method::$method).map_err(|failure| FitError {
                    task_identity: r.task_identity.into(),
                    failure,
                })
            }
        }
    };
}
learner!(WeightedProportionalOddsLearner, Ordinal);
learner!(WeightedMeanLearner, Mean);
learner!(WeightedRidgeLearner, Ridge);
learner!(WeightedLogisticRidgeLearner, Logistic);
learner!(WeightedMultinomialRidgeLearner, Multinomial);

struct Classes {
    labels: Vec<usize>,
    counts: Vec<usize>,
    mass: Vec<f64>,
    domain: Vec<i32>,
}
impl Classes {
    fn observed_count(&self) -> usize {
        self.counts.iter().filter(|&&c| c > 0).count()
    }

    fn compact_active(&self) -> (Self, Vec<usize>) {
        let mut active_indices = Vec::new();
        let mut remap = vec![usize::MAX; self.domain.len()];
        let mut counts = Vec::new();
        let mut mass = Vec::new();
        let mut domain = Vec::new();
        for (idx, (&level, (&count, &m))) in self
            .domain
            .iter()
            .zip(self.counts.iter().zip(&self.mass))
            .enumerate()
        {
            if count > 0 {
                remap[idx] = active_indices.len();
                active_indices.push(idx);
                counts.push(count);
                mass.push(m);
                domain.push(level);
            }
        }
        // Zero-weight rows carrying an absent class are skipped by every solver loop;
        // map them to active class 0 so label indices stay in bounds.
        let labels = self
            .labels
            .iter()
            .map(|&c| {
                let mapped = remap[c];
                if mapped == usize::MAX {
                    0
                } else {
                    mapped
                }
            })
            .collect();
        (
            Self {
                labels,
                counts,
                mass,
                domain,
            },
            active_indices,
        )
    }

    fn missing_error(self, missing: Vec<i32>) -> Failure {
        Failure::MissingClasses {
            domain: self.domain,
            counts: self.counts,
            missing,
        }
    }

    fn new(r: &FitRequest<'_>, w: &Weights) -> Result<Self, Failure> {
        // A binary success has the first logit and failure is its reference.
        let domain = match r.response_kind {
            ResponseKind::Real => Vec::new(),
            ResponseKind::Binary => vec![1, 0],
            ResponseKind::Categorical(levels) => levels.clone(),
        };
        let mut labels = Vec::new();
        let mut mass = vec![0.0; domain.len()];
        let counts = if matches!(r.response_kind, ResponseKind::Real) {
            Vec::new()
        } else {
            class_counts(&domain, r.response, &w.values, |class, weight| {
                labels.push(class);
                mass[class] += weight;
            })?
        };
        Ok(Self {
            labels,
            counts,
            mass,
            domain,
        })
    }
}

fn class_counts(
    domain: &[i32],
    response: &[f64],
    weights: &[f64],
    mut record: impl FnMut(usize, f64),
) -> Result<Vec<usize>, Failure> {
    let lookup: BTreeMap<_, _> = domain
        .iter()
        .copied()
        .enumerate()
        .map(|(i, x)| (x, i))
        .collect();
    if domain.len() < 2 || lookup.len() != domain.len() {
        return Err(Failure::InvalidResponse);
    }
    let mut counts = vec![0; domain.len()];
    for (&y, &weight) in response.iter().zip(weights) {
        let code = y as i32;
        if f64::from(code) != y {
            return Err(Failure::InvalidResponse);
        }
        let &class = lookup.get(&code).ok_or(Failure::InvalidResponse)?;
        counts[class] += usize::from(weight > 0.0);
        record(class, weight);
    }
    Ok(counts)
}

fn missing_classes(domain: &[i32], counts: &[usize]) -> Vec<i32> {
    domain
        .iter()
        .zip(counts)
        .filter_map(|(&level, &n)| (n == 0).then_some(level))
        .collect()
}

fn admit_workspace(
    r: &FitRequest<'_>,
    bound: Result<usize, Failure>,
    required_domain: Option<&[i32]>,
) -> Result<usize, Failure> {
    match bound {
        Ok(bytes) if bytes <= r.workspace_bytes => return Ok(bytes),
        Ok(_) | Err(Failure::WorkspaceExceeded) => {}
        Err(error) => return Err(error),
    }
    // On rejection, only the per-class counts are needed to report support errors.
    if let Some(domain) = required_domain {
        Weights::scale(r.case_weights, r.features.rows())?;
        let counts = class_counts(domain, r.response, r.case_weights, |_, _| {})?;
        let observed = counts.iter().filter(|&&c| c > 0).count();
        if observed < 2 {
            let missing = missing_classes(domain, &counts);
            return Err(Failure::MissingClasses {
                domain: domain.to_vec(),
                counts,
                missing,
            });
        }
    }
    Err(Failure::WorkspaceExceeded)
}

struct Solution {
    coefficients: Vec<f64>,
    standardized: Option<StandardizedPrediction>,
    linear_origin: Option<(f64, f64, f64)>,
    iterations: usize,
    loss: f64,
    gradient: f64,
    relative_gradient: f64,
}

fn validate_request(r: &FitRequest<'_>) -> Result<(), Failure> {
    r.active()?;
    let n = r.features.rows();
    if n == 0 {
        return Err(Failure::EmptyRiskSet);
    }
    if r.task_identity.is_empty()
        || r.response.len() != n
        || r.response.iter().any(|v| !v.is_finite())
    {
        return Err(Failure::InvalidResponse);
    }
    let controls = r.controls;
    if !controls.tolerance.is_finite()
        || controls.tolerance <= 0.0
        || controls.max_iterations == 0
        || !controls.penalty.is_finite()
        || controls.penalty < 0.0
    {
        return Err(Failure::InvalidControls);
    }
    Ok(())
}

fn fit(r: FitRequest<'_>, method: Method<'_>) -> Result<FittedModel, Failure> {
    let started = Instant::now();
    validate_request(&r)?;
    let n = r.features.rows();
    let controls = r.controls;
    if !matches!(method, Method::Mean | Method::Ordinal | Method::Multinomial)
        && controls.penalty == 0.0
    {
        return Err(Failure::InvalidControls);
    }
    let (form, algorithm, objective) = match (method, r.response_kind) {
        (Method::Ordinal, ResponseKind::Categorical(domain)) if domain.len() >= 2 => (
            ModelForm::Ordinal(domain.len() - 1),
            "proportional_odds_newton_v1",
            "normalised cumulative-logit negative log likelihood + lambda/2 times squared slopes",
        ),
        (Method::Elastic { alpha, .. }, ResponseKind::Real) => {
            if !(alpha > 0.0 && alpha <= 1.0) {
                return Err(Failure::InvalidControls);
            }
            (
                ModelForm::Linear,
                "elastic_net_coordinate_descent_v1",
                "normalised half squared error + elastic-net penalty on fitted-coordinate slopes",
            )
        }
        (Method::Mean, ResponseKind::Real) => (
            ModelForm::Constant,
            "weighted_mean_v1",
            "normalised weighted half squared error",
        ),
        (Method::Mean, _) => (
            ModelForm::Constant,
            "weighted_frequencies_v1",
            "normalised weighted log loss",
        ),
        (Method::Ridge, ResponseKind::Real) => (
            ModelForm::Linear,
            "weighted_ridge_v1",
            "normalised weighted half squared error + lambda/2 times squared slopes",
        ),
        (Method::Logistic, ResponseKind::Binary) => (
            ModelForm::Softmax,
            "binary_logistic_ridge_v1",
            "normalised weighted log loss + lambda/2 times squared log-odds slopes",
        ),
        (Method::Multinomial, ResponseKind::Categorical(_)) => (
            ModelForm::Softmax,
            "multinomial_ridge_v1",
            "normalised weighted log loss + lambda/2 times squared class-centred slopes",
        ),
        _ => return Err(Failure::UnsupportedResponse),
    };
    let k = match r.response_kind {
        ResponseKind::Categorical(domain) => domain.len(),
        ResponseKind::Binary => 2,
        _ => 1,
    };
    let p = r.features.names().len() + 1;
    let d = if matches!(method, Method::Ordinal) {
        (p - 1)
            .checked_add(k - 1)
            .ok_or(Failure::WorkspaceExceeded)?
    } else if matches!(method, Method::Mean) {
        0
    } else {
        p.saturating_mul(k.saturating_sub(1).max(1))
    };
    let limited_memory = match method {
        Method::Multinomial | Method::Logistic => d > CLASSIFICATION_NEWTON_LIMIT,
        Method::Ordinal => d > ORDINAL_NEWTON_LIMIT,
        _ => false,
    };
    // Both current and trial gradients, scales and the ten curvature pairs fit within this bound.
    let solver_words = if matches!(method, Method::Elastic { .. }) {
        n.checked_mul(p)
            .and_then(|v| v.checked_add(14usize.checked_mul(p)?))
    } else if limited_memory {
        d.checked_mul(2 * HISTORY + 18)
            .and_then(|v| v.checked_add(p))
    } else {
        d.checked_mul(d)
            .and_then(|v| {
                v.checked_mul(if matches!(method, Method::Ordinal) {
                    2
                } else {
                    1
                })
            })
            .and_then(|v| v.checked_add(d.checked_mul(14)?))
    };
    let std_words = if r.controls.standardize
        && matches!(
            method,
            Method::Ridge | Method::Logistic | Method::Multinomial | Method::Ordinal
        ) {
        p.checked_mul(3)
    } else {
        Some(0)
    };
    let bound = solver_words
        .and_then(|v| v.checked_add(std_words?))
        .and_then(|v| v.checked_add(n.checked_mul(3)?))
        .and_then(|v| v.checked_add(k.checked_mul(16)?))
        .and_then(|v| v.checked_mul(8))
        .ok_or(Failure::WorkspaceExceeded);
    let required_domain = match (method, r.response_kind) {
        (Method::Multinomial, ResponseKind::Categorical(domain)) => Some(domain.as_slice()),
        _ => None,
    };
    let bound = admit_workspace(&r, bound, required_domain)?;
    let weights = Weights::new(r.case_weights, n)?;
    let classes = Classes::new(&r, &weights)?;
    let missing = missing_classes(&classes.domain, &classes.counts);
    let mut form = form;
    let mut fit_k = k;
    let mut fit_d = d;
    let mut active_classes = None;
    let mut reduced_classes = None;
    if !missing.is_empty() {
        match method {
            Method::Multinomial | Method::Ordinal => {
                if classes.observed_count() < 2 {
                    return Err(classes.missing_error(missing));
                }
                let (active, active_indices) = classes.compact_active();
                fit_k = active_indices.len();
                fit_d = if matches!(method, Method::Ordinal) {
                    (p - 1) + (fit_k - 1)
                } else {
                    p * (fit_k - 1)
                };
                if matches!(method, Method::Ordinal) {
                    form = ModelForm::Ordinal(fit_k - 1);
                }
                reduced_classes = Some(active);
                active_classes = Some(active_indices);
            }
            Method::Logistic => {
                return Err(Failure::OneClassBinary {
                    observed: u8::from(classes.counts[0] > 0),
                })
            }
            _ => {}
        }
    }
    let solver_classes = reduced_classes.as_ref().unwrap_or(&classes);
    let mut solution = match method {
        Method::Mean => mean(&r, &weights, &classes)?,
        Method::Ordinal => ordinal::solve(&r, &weights, solver_classes, limited_memory)?,
        Method::Elastic {
            alpha,
            standardize,
            start,
        } => elastic::solve(&r, &weights, alpha, standardize, start)?,
        Method::Ridge => ridge(&r, &weights)?,
        _ => Classification::new(&r, &weights, solver_classes, p, fit_k, fit_d)?
            .solve(limited_memory)?,
    };
    let mut raw_coefficients_overflowed = false;
    if let Some(stdz) = &solution.standardized {
        finite(&stdz.coefficients)?;
        finite(&[stdz.response_anchor, stdz.response_delta_mean])?;
        for c in &mut solution.coefficients {
            if !c.is_finite() {
                *c = 0.0;
                raw_coefficients_overflowed = true;
            }
        }
    } else {
        finite(&solution.coefficients)?;
    }
    if let Some((ya, ydm, b0)) = solution.linear_origin {
        finite(&[ya, ydm, b0])?;
    }
    finite(&[solution.loss, solution.gradient, solution.relative_gradient])?;
    Ok(FittedModel {
        form,
        kind: r.response_kind.clone(),
        names: r.features.names.clone(),
        coefficients: solution.coefficients,
        raw_coefficients_overflowed,
        standardized: solution.standardized,
        linear_origin: solution.linear_origin,
        active_classes,
        diagnostics: FitDiagnostics {
            task_identity: r.task_identity.into(),
            request_source: r.request_source,
            algorithm: if limited_memory {
                match method {
                    Method::Ordinal => "proportional_odds_lbfgs_v1",
                    Method::Logistic => "binary_logistic_ridge_lbfgs_v1",
                    _ => "multinomial_ridge_lbfgs_v1",
                }
            } else {
                algorithm
            },
            trees: None,
            hal: None,
            elastic_net: match method {
                Method::Elastic {
                    alpha, standardize, ..
                } => Some(ElasticNetSettings { alpha, standardize }),
                _ => None,
            },
            objective_definition: objective,
            controls,
            iterations: solution.iterations,
            objective: solution.loss,
            gradient_inf_norm: solution.gradient,
            relative_gradient_norm: solution.relative_gradient,
            class_domain: classes.domain,
            class_counts: classes.counts,
            missing_classes: missing,
            weight_scale: weights.scale,
            scaled_weight_total: weights.scaled_total,
            workspace_bound_bytes: bound,
            elapsed_seconds: started.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    })
}
pub(super) fn anchored_response_moments(
    response: &[f64],
    w: &Weights,
) -> Result<(f64, f64), Failure> {
    let first = w
        .values
        .iter()
        .position(|&wi| wi > 0.0)
        .ok_or(Failure::InvalidWeights)?;
    let anchor = response[first];
    let delta_mean: f64 = response
        .iter()
        .zip(&w.values)
        .filter(|(_, &wi)| wi > 0.0)
        .map(|(&y, &wi)| wi * (y - anchor))
        .sum();
    finite(&[anchor, delta_mean])?;
    Ok((anchor, delta_mean))
}

fn mean(r: &FitRequest<'_>, w: &Weights, c: &Classes) -> Result<Solution, Failure> {
    let (coefficients, loss) = if *r.response_kind == ResponseKind::Real {
        let (y_anchor, y_delta_mean) = anchored_response_moments(r.response, w)?;
        let mean = y_anchor + y_delta_mean;
        let loss = r
            .response
            .iter()
            .zip(&w.values)
            .filter(|(_, w)| **w > 0.0)
            .map(|(&y, &wi)| {
                let d = (y - y_anchor) - y_delta_mean;
                0.5 * wi * d * d
            })
            .sum();
        (vec![mean], loss)
    } else {
        // Divide by the total in the same accumulation order as the class masses.
        let total: f64 = c.mass.iter().sum();
        let p: Vec<_> = c.mass.iter().map(|m| m / total).collect();
        check_probabilities(&p).map_err(|_| Failure::InvalidProbability)?;
        let loss = p
            .iter()
            .zip(&c.mass)
            .filter(|(_, m)| **m > 0.0)
            .map(|(p, m)| -m * p.ln())
            .sum();
        let coefficients = if *r.response_kind == ResponseKind::Binary {
            vec![p[0]]
        } else {
            p
        };
        (coefficients, loss)
    };
    Ok(Solution {
        coefficients,
        standardized: None,
        linear_origin: None,
        loss,
        iterations: 0,
        gradient: 0.0,
        relative_gradient: 0.0,
    })
}
#[derive(Clone, Debug, Serialize)]
pub(super) struct FeatureStandardizer {
    anchors: Vec<f64>,
    delta_means: Vec<f64>,
    scales: Vec<f64>,
    inv_scales: Vec<f64>,
    // some scale is so small that its reciprocal overflows.
    #[serde(skip)]
    divides: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct StandardizedPrediction {
    standardizer: FeatureStandardizer,
    coefficients: Vec<f64>,
    response_anchor: f64,
    response_delta_mean: f64,
}

impl StandardizedPrediction {
    pub(crate) fn scale_row(&self, raw: &[f64], out: &mut [f64]) {
        self.standardizer.scale_row(raw, out);
    }

    pub(crate) fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub(crate) fn response_anchor(&self) -> f64 {
        self.response_anchor
    }

    pub(crate) fn response_delta_mean(&self) -> f64 {
        self.response_delta_mean
    }

    pub(super) fn with_response_origin(mut self, anchor: f64, delta_mean: f64) -> Self {
        self.response_anchor = anchor;
        self.response_delta_mean = delta_mean;
        self
    }
}

impl FeatureStandardizer {
    pub(super) fn from_anchored_moments(
        anchors: Vec<f64>,
        delta_means: Vec<f64>,
        scales: Vec<f64>,
    ) -> Result<Self, Failure> {
        finite(&anchors)?;
        finite(&delta_means)?;
        finite(&scales)?;
        let inv_scales: Vec<f64> = scales
            .iter()
            .map(|&s| {
                if s > 0.0 {
                    let inv = s.recip();
                    if inv.is_finite() {
                        inv
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            })
            .collect();
        let divides = scales
            .iter()
            .zip(&inv_scales)
            .any(|(&s, &inv)| s > 0.0 && inv == 0.0);
        Ok(Self {
            anchors,
            delta_means,
            scales,
            inv_scales,
            divides,
        })
    }

    pub(super) fn from_request(r: &FitRequest<'_>, w: &Weights) -> Result<Option<Self>, Failure> {
        if !r.controls.standardize {
            return Ok(None);
        }
        let (anchors, delta_means, scales) = column_anchored_moments(r, w)?;
        Ok(Some(Self::from_anchored_moments(
            anchors,
            delta_means,
            scales,
        )?))
    }

    pub(super) fn into_prediction(self, scaled_coefficients: Vec<f64>) -> StandardizedPrediction {
        StandardizedPrediction {
            standardizer: self,
            coefficients: scaled_coefficients,
            response_anchor: 0.0,
            response_delta_mean: 0.0,
        }
    }

    pub(super) fn scale_row(&self, raw: &[f64], out: &mut [f64]) {
        let columns = out
            .iter_mut()
            .zip(raw)
            .zip(&self.anchors)
            .zip(&self.delta_means);
        for ((((dst, &x), &a), &dm), &inv) in columns.zip(&self.inv_scales) {
            // a mask, not a branch, so that the loop can take several features at once.
            let used = u64::from(inv > 0.0).wrapping_neg();
            *dst = f64::from_bits((((x - a) - dm) * inv).to_bits() & used);
        }
        if self.divides {
            for (j, (&s, &inv)) in self.scales.iter().zip(&self.inv_scales).enumerate() {
                if s > 0.0 && inv == 0.0 {
                    out[j] = ((raw[j] - self.anchors[j]) - self.delta_means[j]) / s;
                }
            }
        }
    }

    pub(super) fn scaled_squares(&self) -> Vec<f64> {
        self.scales
            .iter()
            .map(|&s| if s > 0.0 { 1.0 } else { 0.0 })
            .collect()
    }

    pub(super) fn unscale_linear_blocks(&self, beta: &mut [f64], p: usize) {
        for block in beta.chunks_exact_mut(p) {
            let mut shift = 0.0;
            for ((((slope, &a), &dm), &s), &inv) in block[1..]
                .iter_mut()
                .zip(&self.anchors)
                .zip(&self.delta_means)
                .zip(&self.scales)
                .zip(&self.inv_scales)
            {
                if inv > 0.0 {
                    *slope *= inv;
                } else if s > 0.0 {
                    *slope /= s;
                } else {
                    *slope = 0.0;
                }
                shift += (a + dm) * *slope;
            }
            block[0] -= shift;
        }
    }

    pub(super) fn unscale_ordinal(&self, theta: &mut [f64], m: usize) {
        let mut shift = 0.0;
        for ((((slope, &a), &dm), &s), &inv) in theta[m..]
            .iter_mut()
            .zip(&self.anchors)
            .zip(&self.delta_means)
            .zip(&self.scales)
            .zip(&self.inv_scales)
        {
            if inv > 0.0 {
                *slope *= inv;
            } else if s > 0.0 {
                *slope /= s;
            } else {
                *slope = 0.0;
            }
            shift += (a + dm) * *slope;
        }
        for cut in &mut theta[..m] {
            *cut += shift;
        }
    }
}

fn ridge(r: &FitRequest<'_>, w: &Weights) -> Result<Solution, Failure> {
    let stdz = FeatureStandardizer::from_request(r, w)?;
    let (y_anchor, y_delta_mean) = anchored_response_moments(r.response, w)?;
    let p = r.features.names.len() + 1;
    let mut gram = vec![0.0; p * p];
    let mut rhs = vec![0.0; p];
    let centred = |i: usize| (r.response[i] - y_anchor) - y_delta_mean;
    RowBlock::each(r, w, stdz.as_ref(), |block| {
        for (j, rhs) in rhs.iter_mut().enumerate() {
            let weights = block.weighted_column(j);
            for (&(i, _), wx) in block.rows().iter().zip(weights) {
                *rhs += wx * centred(i);
            }
            block.add(&mut gram[j * p..j * p + j + 1], &weights);
        }
        Ok(())
    })?;
    for j in 1..p {
        gram[j * p + j] += r.controls.penalty;
    }
    factor_cholesky(&mut gram, p)?;
    let mut beta = solve_factored(&gram, rhs)?;
    let evaluate = |beta: &[f64]| -> Result<_, Failure> {
        let mut gradient: Vec<_> = beta.iter().map(|b| b * r.controls.penalty).collect();
        gradient[0] = 0.0;
        let mut scales: Vec<_> = gradient.iter().map(|g| g.abs()).collect();
        let mut loss = 0.5 * r.controls.penalty * inner(&beta[1..], &beta[1..]);
        RowBlock::each(r, w, stdz.as_ref(), |block| {
            let scores = block.scores(&beta[1..]);
            let mut residuals = [[0.0]; ROWS];
            for (at, &(i, weight)) in block.rows().iter().enumerate() {
                let residual = (beta[0] + scores[at]) - centred(i);
                loss += 0.5 * weight * residual * residual;
                let wr = weight * residual;
                gradient[0] += wr;
                scales[0] += wr.abs();
                residuals[at] = [wr];
            }
            block.add_gradient(&mut gradient[1..], &mut scales[1..], &residuals);
            Ok(())
        })?;
        let relative = relative_norm(&gradient, &scales)?;
        Ok((gradient, loss, relative))
    };
    let (g, _, _) = evaluate(&beta)?;
    let correction = solve_factored(&gram, g)?;
    for (b, delta) in beta.iter_mut().zip(correction) {
        *b -= delta;
    }
    let (g, loss, relative_gradient) = evaluate(&beta)?;
    if relative_gradient > r.controls.tolerance {
        return Err(Failure::DidNotConverge);
    }
    let (standardized, linear_origin) = if let Some(s) = stdz {
        let scaled_beta = beta.clone();
        s.unscale_linear_blocks(&mut beta, p);
        beta[0] += y_anchor + y_delta_mean;
        (
            Some(
                s.into_prediction(scaled_beta)
                    .with_response_origin(y_anchor, y_delta_mean),
            ),
            None,
        )
    } else {
        let centred_b0 = beta[0];
        beta[0] = y_anchor + (y_delta_mean + centred_b0);
        (None, Some((y_anchor, y_delta_mean, centred_b0)))
    };
    Ok(Solution {
        coefficients: beta,
        standardized,
        linear_origin,
        iterations: 1,
        loss,
        gradient: norm(&g),
        relative_gradient,
    })
}

const CLASSIFICATION_NEWTON_LIMIT: usize = 64;
const ORDINAL_NEWTON_LIMIT: usize = 24;
const HISTORY: usize = 10;

struct Classification<'a> {
    r: &'a FitRequest<'a>,
    w: &'a Weights,
    classes: &'a Classes,
    p: usize,
    k: usize,
    d: usize,
    stdz: Option<FeatureStandardizer>,
}
struct Evaluation {
    loss: f64,
    gradient: Vec<f64>,
    relative_gradient: f64,
    hessian: Vec<f64>,
}
impl<'a> Classification<'a> {
    fn new(
        r: &'a FitRequest<'a>,
        w: &'a Weights,
        classes: &'a Classes,
        p: usize,
        k: usize,
        d: usize,
    ) -> Result<Self, Failure> {
        let stdz = FeatureStandardizer::from_request(r, w)?;
        Ok(Self {
            r,
            w,
            classes,
            p,
            k,
            d,
            stdz,
        })
    }

    fn evaluate(&self, beta: &[f64], with_hessian: bool) -> Result<Evaluation, Failure> {
        let r = self.r;
        let w = self.w;
        let classes = self.classes;
        let p = self.p;
        let k = self.k;
        let d = self.d;
        let mut loss = 0.0;
        let mut rounding = 0.0;
        let mut gradient = vec![0.0; d];
        let mut scales = vec![0.0; d];
        let mut hessian = vec![0.0; if with_hessian { d * d } else { 0 }];
        // one row of class probabilities for each row in the block.
        let mut probabilities = vec![0.0; ROWS * k];
        let mut covariance = vec![[0.0; ROWS]; if with_hessian { k - 1 } else { 0 }];
        RowBlock::each(r, w, self.stdz.as_ref(), |block| {
            for (a, beta) in beta.chunks_exact(p).enumerate() {
                for (at, score) in block.scores(&beta[1..]).into_iter().enumerate() {
                    probabilities[at * k + a] = beta[0] + score;
                }
            }
            for (&(i, weight), logits) in block.rows().iter().zip(probabilities.chunks_mut(k)) {
                logits[k - 1] = 0.0;
                let nll = softmax(logits, classes.labels[i])?;
                // Armijo compares losses near machine precision even on long training partitions.
                let increment = weight * nll - rounding;
                let next_loss = loss + increment;
                rounding = (next_loss - loss) - increment;
                loss = next_loss;
            }
            for a in 0..k - 1 {
                let offset = a * p;
                let mut residuals = [[0.0]; ROWS];
                for (at, &(i, weight)) in block.rows().iter().enumerate() {
                    let prob = &probabilities[at * k..(at + 1) * k];
                    let other_mass = if prob[a] > 0.5 {
                        prob.iter()
                            .enumerate()
                            .filter(|(j, _)| *j != a)
                            .map(|(_, v)| v)
                            .sum()
                    } else {
                        1.0 - prob[a]
                    };
                    let error = if a == classes.labels[i] {
                        -other_mass
                    } else {
                        prob[a]
                    };
                    let residual = weight * error;
                    gradient[offset] += residual;
                    scales[offset] += residual.abs();
                    residuals[at] = [residual];
                    for (b, covariance) in covariance.iter_mut().take(a + 1).enumerate() {
                        covariance[at] = if a == b {
                            prob[a] * other_mass
                        } else {
                            -prob[a] * prob[b]
                        };
                    }
                }
                block.add_gradient(
                    &mut gradient[offset + 1..offset + p],
                    &mut scales[offset + 1..offset + p],
                    &residuals,
                );
                if !with_hessian {
                    continue;
                }
                for j in 0..p {
                    let weights = block.weighted_column(j);
                    for (b, covariance) in covariance.iter().take(a + 1).enumerate() {
                        let terms = std::array::from_fn(|at| weights[at] * covariance[at]);
                        let start = (offset + j) * d + b * p;
                        let end = start + if b == a { j + 1 } else { p };
                        block.add(&mut hessian[start..end], &terms);
                    }
                }
            }
            Ok(())
        })?;
        let multinomial = matches!(r.response_kind, ResponseKind::Categorical(_));
        let lambda = r.controls.penalty;
        for j in 1..p {
            let centre = if multinomial {
                (0..k - 1).map(|a| beta[a * p + j]).sum::<f64>() / k as f64
            } else {
                0.0
            };
            // Include the reference class's centred slope as well.
            loss += 0.5 * lambda * centre * centre;
            for a in 0..k - 1 {
                let row = a * p + j;
                let deviation = beta[row] - centre;
                loss += 0.5 * lambda * deviation * deviation;
                gradient[row] += lambda * deviation;
                scales[row] += (lambda * deviation).abs();
                if with_hessian {
                    hessian[row * d + row] += lambda;
                    if multinomial {
                        for b in 0..=a {
                            hessian[row * d + b * p + j] -= lambda / k as f64;
                        }
                    }
                }
            }
        }
        finite(&[loss])?;
        let relative_gradient = relative_norm(&gradient, &scales)?;
        Ok(Evaluation {
            loss,
            gradient,
            hessian,
            relative_gradient,
        })
    }
    fn solve(&self, limited_memory: bool) -> Result<Solution, Failure> {
        let mut beta = vec![0.0; self.d];
        let reference = self.classes.mass[self.k - 1].ln();
        for (a, b) in beta.chunks_exact_mut(self.p).enumerate() {
            b[0] = self.classes.mass[a].ln() - reference;
        }
        let lbfgs = if limited_memory {
            Some(Lbfgs::new(self)?)
        } else {
            None
        };
        let mut solution = minimise(self.r, beta, lbfgs, false, |b, h| self.evaluate(b, h))?;
        if let Some(s) = self.stdz.clone() {
            let scaled_beta = solution.coefficients.clone();
            s.unscale_linear_blocks(&mut solution.coefficients, self.p);
            solution.standardized = Some(s.into_prediction(scaled_beta));
        }
        Ok(solution)
    }
}

fn newton_step(matrix: Vec<f64>, gradient: &[f64], damp: bool) -> Result<Vec<f64>, Failure> {
    if !damp {
        return cholesky(matrix, gradient.to_vec());
    }
    // Cutpoint reparameterisation can make the observed Hessian indefinite away from the solution.
    let d = gradient.len();
    let mut shift = 0.0;
    for _ in 0..20 {
        let mut trial = matrix.clone();
        for j in 0..d {
            trial[j * d + j] += shift;
        }
        if let Ok(step) = cholesky(trial, gradient.to_vec()) {
            return Ok(step);
        }
        shift = if shift == 0.0 {
            1e-8 * norm(&matrix).max(1.0)
        } else {
            10.0 * shift
        };
    }
    Err(Failure::SingularSystem)
}

fn minimise(
    request: &FitRequest<'_>,
    mut beta: Vec<f64>,
    mut lbfgs: Option<Lbfgs>,
    damp: bool,
    evaluate: impl Fn(&[f64], bool) -> Result<Evaluation, Failure>,
) -> Result<Solution, Failure> {
    let limited_memory = lbfgs.is_some();
    let mut state = evaluate(&beta, !limited_memory)?;
    for iteration in 0..=request.controls.max_iterations {
        request.active()?;
        if state.relative_gradient <= request.controls.tolerance {
            return Ok(Solution {
                coefficients: beta,
                standardized: None,
                linear_origin: None,
                iterations: iteration,
                loss: state.loss,
                gradient: norm(&state.gradient),
                relative_gradient: state.relative_gradient,
            });
        }
        if iteration == request.controls.max_iterations {
            break;
        }
        let step = match &lbfgs {
            Some(memory) => memory.step(&state.gradient),
            None => newton_step(std::mem::take(&mut state.hessian), &state.gradient, damp)?,
        };
        let descent = inner(&state.gradient, &step);
        if descent <= 0.0 || !descent.is_finite() {
            return Err(Failure::NumericalFailure);
        }
        let (trial, value) = line_search(
            &evaluate,
            &beta,
            &step,
            state.loss,
            descent,
            !limited_memory,
        )?;
        if let Some(memory) = &mut lbfgs {
            memory.update(&beta, &trial, &state.gradient, &value.gradient);
            state = value;
        } else if value.relative_gradient <= request.controls.tolerance || !value.hessian.is_empty()
        {
            state = value;
        } else {
            state = evaluate(&trial, true)?;
        }
        beta = trial;
    }
    Err(Failure::DidNotConverge)
}
fn line_search(
    evaluate: &impl Fn(&[f64], bool) -> Result<Evaluation, Failure>,
    beta: &[f64],
    step: &[f64],
    loss: f64,
    descent: f64,
    hessian_on_unit_step: bool,
) -> Result<(Vec<f64>, Evaluation), Failure> {
    let mut scale = 1.0;
    let slack = 8.0 * f64::EPSILON * loss.abs().max(1.0);
    for attempt in 0..50 {
        let trial: Vec<_> = beta.iter().zip(step).map(|(b, s)| b - scale * s).collect();
        match evaluate(&trial, hessian_on_unit_step && attempt == 0) {
            Ok(value) if value.loss <= loss - 1e-4 * scale * descent + slack => {
                return Ok((trial, value))
            }
            Err(Failure::Cancelled) => return Err(Failure::Cancelled),
            _ => scale *= 0.5,
        }
    }
    Err(Failure::LineSearchStalled)
}

struct Curvature {
    s: Vec<f64>,
    y: Vec<f64>,
    sy: f64,
}
struct Lbfgs {
    pairs: std::collections::VecDeque<Curvature>,
    // centred location = raw location + offsets · slopes. Log gaps are invariant.
    offsets: Vec<f64>,
    slope_start: usize,
    inverse_diag: Vec<f64>,
    gamma: f64,
}

type AnchoredMoments = (Vec<f64>, Vec<f64>, Vec<f64>);

fn column_anchored_moments(
    r: &FitRequest<'_>,
    weights: &Weights,
) -> Result<AnchoredMoments, Failure> {
    let total = weights.values.iter().sum::<f64>();
    // Storing (anchor, delta_mean) preserves full 53-bit centring precision even under 1e16+ offsets.
    let anchors = r
        .features
        .row(
            weights
                .values
                .iter()
                .position(|&w| w > 0.0)
                .expect("validated weights"),
        )
        .to_vec();
    let p = anchors.len();
    let mut delta_means = vec![0.0; p];
    for (i, &w) in weights.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        if i.is_multiple_of(256) {
            r.active()?;
        }
        for ((dm, &x), &base) in delta_means.iter_mut().zip(r.features.row(i)).zip(&anchors) {
            *dm += w * (x - base);
        }
    }
    for dm in &mut delta_means {
        *dm /= total;
    }
    // Max-abs prescaling prevents underflow/overflow across the full IEEE-754 exponent range.
    let mut max_abs = vec![0.0_f64; p];
    for (i, _) in weights.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        if i.is_multiple_of(256) {
            r.active()?;
        }
        for (((m, &base), &dm), &raw) in max_abs
            .iter_mut()
            .zip(&anchors)
            .zip(&delta_means)
            .zip(r.features.row(i))
        {
            *m = m.max(((raw - base) - dm).abs());
        }
    }
    let mut scaled_sq = vec![0.0_f64; p];
    for (i, &w) in weights.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        if i.is_multiple_of(256) {
            r.active()?;
        }
        for ((((s, &base), &dm), &m), &raw) in scaled_sq
            .iter_mut()
            .zip(&anchors)
            .zip(&delta_means)
            .zip(&max_abs)
            .zip(r.features.row(i))
        {
            if m > 0.0 {
                let z = ((raw - base) - dm) / m;
                *s += (w * z) * z;
            }
        }
    }
    let scales = max_abs
        .into_iter()
        .zip(scaled_sq)
        .map(|(m, s)| if m > 0.0 { m * s.sqrt() } else { 0.0 })
        .collect();
    Ok((anchors, delta_means, scales))
}

fn column_moments(r: &FitRequest<'_>, weights: &Weights) -> Result<(Vec<f64>, Vec<f64>), Failure> {
    let (anchors, delta_means, scales) = column_anchored_moments(r, weights)?;
    let means = anchors
        .into_iter()
        .zip(delta_means)
        .map(|(a, dm)| a + dm)
        .collect();
    let squares = scales.into_iter().map(|s| s * s).collect();
    Ok((means, squares))
}

fn inverse_curvature(diagonal: f64) -> f64 {
    // A flat, unpenalised direction needs no rescaling.
    if diagonal == 0.0 {
        1.0
    } else {
        diagonal.max(f64::EPSILON).recip()
    }
}

impl Lbfgs {
    fn new(model: &Classification<'_>) -> Result<Self, Failure> {
        let total = model.classes.mass.iter().sum::<f64>();
        let (means, squares) = if let Some(s) = &model.stdz {
            (vec![0.0; model.p - 1], s.scaled_squares())
        } else {
            column_moments(model.r, model.w)?
        };
        let penalty = if matches!(model.r.response_kind, ResponseKind::Binary) {
            model.r.controls.penalty
        } else {
            model.r.controls.penalty * (1.0 - 1.0 / model.k as f64)
        };
        let mut inverse_diag = Vec::with_capacity(model.d);
        for (a, &mass) in model.classes.mass[..model.k - 1].iter().enumerate() {
            let fraction = mass / total;
            let complement = if fraction > 0.5 {
                model
                    .classes
                    .mass
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != a)
                    .map(|(_, v)| v)
                    .sum::<f64>()
                    / total
            } else {
                1.0 - fraction
            };
            let curvature = fraction * complement;
            inverse_diag.push(inverse_curvature(curvature));
            inverse_diag.extend(
                squares
                    .iter()
                    .map(|s| inverse_curvature(curvature * s + penalty)),
            );
        }

        Ok(Self {
            pairs: Default::default(),
            offsets: means,
            slope_start: 1,
            inverse_diag,
            gamma: 1.0,
        })
    }
    fn centre_gradient(&self, gradient: &mut [f64]) {
        for block in gradient.chunks_exact_mut(self.offsets.len() + self.slope_start) {
            let intercept = block[0];
            for (slope, mean) in block[self.slope_start..].iter_mut().zip(&self.offsets) {
                *slope -= mean * intercept;
            }
        }
    }
    fn translate_intercepts(&self, step: &mut [f64], sign: f64) {
        for block in step.chunks_exact_mut(self.offsets.len() + self.slope_start) {
            let offset = inner(&self.offsets, &block[self.slope_start..]);
            block[0] += sign * offset;
        }
    }
    fn step(&self, gradient: &[f64]) -> Vec<f64> {
        let mut q = gradient.to_owned();
        self.centre_gradient(&mut q);
        let mut alphas = [0.0; HISTORY];
        for (i, pair) in self.pairs.iter().enumerate().rev() {
            alphas[i] = inner(&pair.s, &q) / pair.sy;
            for (v, y) in q.iter_mut().zip(&pair.y) {
                *v -= alphas[i] * y;
            }
        }
        for (v, h) in q.iter_mut().zip(&self.inverse_diag) {
            *v *= self.gamma * h;
        }
        for (i, pair) in self.pairs.iter().enumerate() {
            let factor = alphas[i] - inner(&pair.y, &q) / pair.sy;
            for (v, s) in q.iter_mut().zip(&pair.s) {
                *v += factor * s;
            }
        }
        self.translate_intercepts(&mut q, -1.0);
        q
    }
    fn update(&mut self, old: &[f64], new: &[f64], g_old: &[f64], g_new: &[f64]) {
        let mut s: Vec<_> = new.iter().zip(old).map(|(a, b)| a - b).collect();
        let mut y: Vec<_> = g_new.iter().zip(g_old).map(|(a, b)| a - b).collect();
        self.translate_intercepts(&mut s, 1.0);
        self.centre_gradient(&mut y);
        let sy = inner(&s, &y);
        let yhy: f64 = y
            .iter()
            .zip(&self.inverse_diag)
            .map(|(y, h)| y * h * y)
            .sum();
        let gamma = sy / yhy;
        if gamma.is_finite() && gamma > 0.0 {
            if self.pairs.len() == HISTORY {
                self.pairs.pop_front();
            }
            self.pairs.push_back(Curvature { s, y, sy });
            self.gamma = gamma;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_a_row_handles_constant_features_and_scales_without_a_finite_reciprocal() {
        let tiny = f64::from_bits(3);
        let scales = [2.0, 0.0, tiny, 0.3, 5.0];
        let anchors = [1.0, 7.0, 0.0, -0.5, 3.0];
        let delta_means = [0.25, 0.0, 0.0, 0.125, -1.0];
        let raw = [4.0, 7.5, 5.0 * tiny, -2.0, 3.0];
        let standardizer = FeatureStandardizer::from_anchored_moments(
            anchors.to_vec(),
            delta_means.to_vec(),
            scales.to_vec(),
        )
        .unwrap();
        let mut out = [f64::NAN; 5];
        standardizer.scale_row(&raw, &mut out);
        for j in 0..5 {
            let centred = (raw[j] - anchors[j]) - delta_means[j];
            let expected = if scales[j] == 0.0 {
                0.0
            } else if scales[j].recip().is_finite() {
                centred * scales[j].recip()
            } else {
                centred / scales[j]
            };
            assert_eq!(out[j].to_bits(), expected.to_bits(), "feature {j}");
        }
        assert_eq!(out[2], 5.0);
    }

    #[test]
    fn large_multinomial_matches_dense_newton_under_linear_workspace_budget() {
        let n = 210;
        let p = 12;
        let k = 7;
        let d = (k - 1) * p;
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (1..p).map(|j| format!("x{j}")).collect(),
            (0..n)
                // Two null columns retain the external reference predictions above the Newton limit.
                .flat_map(|i| {
                    (1..p).map(move |j| {
                        if j < 10 {
                            ((i * j + j * j + i / 7) as f64).sin()
                        } else {
                            0.0
                        }
                    })
                })
                .collect(),
        )
        .unwrap();
        let w: Vec<_> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
        let labels: Vec<_> = (0..n).map(|i| (i % k) as f64).collect();
        let kind = ResponseKind::Categorical((0..k as i32).collect());
        let r = FitRequest::unchecked_for_benchmark("comparison", &kind, &x, &labels, &w)
            .with_controls(Controls {
                penalty: 0.1,
                standardize: false,
                ..Controls::default()
            })
            .with_workspace_bytes(8 * (d * (2 * HISTORY + 18) + p + 3 * n + 16 * k));
        assert!(r.workspace_bytes < 8 * d * d);
        let model = WeightedMultinomialRidgeLearner.fit(r).unwrap();
        assert_eq!(model.diagnostics.algorithm, "multinomial_ridge_lbfgs_v1");
        let w = Weights::new(&w, n).unwrap();
        let classes = Classes::new(&r, &w).unwrap();
        let problem = Classification::new(&r, &w, &classes, p, k, d).unwrap();
        let reference = problem.solve(false).unwrap();
        let at_fit = problem.evaluate(model.coefficients(), false).unwrap();
        assert!(at_fit.hessian.is_empty());
        assert!(norm(&at_fit.gradient) < 1e-10);
        assert!((reference.loss - model.diagnostics.objective).abs() < 1e-10);
        let predictions = model.predict(PredictRequest { features: &x }).unwrap();
        // glmnet 5.2, alpha=0, lambda=.1, standardize=FALSE, control=list(thresh=1e-20).
        // Class order and weights match the fixture above. The largest score at the R fit was 8.0e-12.
        for (i, expected) in [
            (
                0,
                [
                    0.1762349129075745,
                    0.1707710496178924,
                    0.1374560546088733,
                    0.150452394786,
                    0.1289498203536922,
                    0.1016451494484863,
                    0.1344906182774814,
                ],
            ),
            (
                76,
                [
                    0.1512658693100193,
                    0.1249680109792596,
                    0.1569524702932997,
                    0.145842667193279,
                    0.1396169492420108,
                    0.1539742388161794,
                    0.1273797941659522,
                ],
            ),
            (
                209,
                [
                    0.1104492088217991,
                    0.1273924674250206,
                    0.1209856899083118,
                    0.1547055940219136,
                    0.1557922656299424,
                    0.1448872277793939,
                    0.1857875464136185,
                ],
            ),
        ] {
            for (actual, want) in predictions.values[i].iter().zip(expected) {
                assert!((actual - want).abs() < 1e-7);
            }
        }
        for (i, row) in predictions.values.iter().enumerate() {
            let mut logits: Vec<_> = reference
                .coefficients
                .chunks_exact(p)
                .map(|b| dot(b, x.row(i)))
                .collect();
            logits.push(0.0);
            softmax(&mut logits, 0).unwrap();
            for (&actual, want) in row.iter().zip(logits) {
                assert!((actual - want).abs() < 1e-10);
            }
        }
    }
}
