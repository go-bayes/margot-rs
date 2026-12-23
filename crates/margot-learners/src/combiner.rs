use crate::{
    check_probabilities,
    numeric::{finite, householder, inner, norm, relative_norm, Weights},
    DesignMatrix, Failure,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Combination {
    /// Coefficients of the optimisation problem, before the NNLS normalisation.
    pub optimised: Vec<f64>,
    pub weights: Vec<f64>,
    pub kkt_residual: f64,
    pub relative_kkt_residual: f64,
    pub iterations: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub combiner_fallback: bool,
}
impl Combination {
    pub fn combine_probabilities(&self, predictions: &[&[f64]]) -> Result<Vec<f64>, Failure> {
        let domain = predictions
            .first()
            .ok_or(Failure::InvalidProbability)?
            .len();
        if predictions.len() != self.weights.len() {
            return Err(Failure::InvalidDesign);
        }
        let mut result = vec![0.0; domain];
        for (p, &weight) in predictions.iter().zip(&self.weights) {
            if p.len() != domain {
                return Err(Failure::InvalidProbability);
            }
            check_prediction(p)?;
            for (sum, &v) in result.iter_mut().zip(*p) {
                *sum += weight * v;
            }
        }
        check_prediction(&result)?;
        Ok(result)
    }
}

fn check_prediction(p: &[f64]) -> Result<(), Failure> {
    if let [value] = p {
        if (0.0..=1.0).contains(value) {
            Ok(())
        } else {
            Err(Failure::InvalidProbability)
        }
    } else {
        check_probabilities(p).map_err(|_| Failure::InvalidProbability)
    }
}

struct LeastSquares {
    values: Vec<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    p: usize,
}
impl LeastSquares {
    fn new(
        raw_values: &[f64],
        p: usize,
        raw_y: &[f64],
        weights: &[f64],
        simplex: bool,
    ) -> Result<Self, Failure> {
        if p == 0
            || raw_y.len().checked_mul(p) != Some(raw_values.len())
            || raw_values.iter().chain(raw_y).any(|v| !v.is_finite())
        {
            return Err(Failure::InvalidDesign);
        }
        let w = Weights::new(weights, raw_y.len())?;
        let size = p
            .checked_mul(p)
            .filter(|v| *v <= 8_000_000)
            .ok_or(Failure::WorkspaceExceeded)?;
        // Under the simplex constraint sum_j beta_j == 1, shifting each row by y_i is
        // algebraically exact: sum_j beta_j p_ij - y_i == sum_j beta_j (p_ij - y_i).
        // Two-stage positive rescaling (first by max_abs to prevent overflow/underflow in
        // squaring, then by sqrt(max_j sum_i w_i r_{ij}^2) so max_j gram[j,j] == 1.0)
        // makes both simplex and NNLS invariant to arbitrary response units (1e-12..1e12)
        // and weight scaling while keeping KKT and objective tolerances dimensionless O(1).
        let (mut values, mut y) = if simplex {
            let mut residuals = Vec::with_capacity(raw_values.len());
            for (row, &yi) in raw_values.chunks_exact(p).zip(raw_y) {
                for &v in row {
                    residuals.push(v - yi);
                }
            }
            finite(&residuals)?;
            (residuals, vec![0.0; raw_y.len()])
        } else {
            (raw_values.to_vec(), raw_y.to_vec())
        };
        let mut max_abs = 0.0_f64;
        for (i, &weight) in w.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let _ = weight;
            for &v in &values[i * p..(i + 1) * p] {
                max_abs = max_abs.max(v.abs());
            }
            if !simplex {
                max_abs = max_abs.max(y[i].abs());
            }
        }
        if max_abs > 0.0 && max_abs.is_finite() {
            let inv_max = max_abs.recip();
            for v in &mut values {
                *v *= inv_max;
            }
            if !simplex {
                for yi in &mut y {
                    *yi *= inv_max;
                }
            }
            let mut max_diag = 0.0_f64;
            for j in 0..p {
                let mut diag = 0.0_f64;
                for (i, &weight) in w.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                    let v = values[i * p + j];
                    diag += weight * v * v;
                }
                max_diag = max_diag.max(diag);
            }
            if max_diag > 0.0 && max_diag.is_finite() {
                let inv_rms = max_diag.sqrt().recip();
                if inv_rms.is_finite() && inv_rms > 0.0 {
                    for v in &mut values {
                        *v *= inv_rms;
                    }
                    if !simplex {
                        for yi in &mut y {
                            *yi *= inv_rms;
                        }
                    }
                }
            }
        }
        finite(&values)?;
        finite(&y)?;
        let mut gram = vec![0.0; size];
        let mut rhs = vec![0.0; p];
        for (i, &weight) in w.values.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let row = &values[i * p..(i + 1) * p];
            let yi = y[i];
            for (j, &a) in row.iter().enumerate() {
                if !simplex {
                    rhs[j] += weight * a * yi;
                }
                for (l, &b) in row[..=j].iter().enumerate() {
                    gram[j * p + l] += weight * a * b;
                }
            }
        }
        for j in 0..p {
            for l in 0..j {
                gram[l * p + j] = gram[j * p + l];
            }
        }
        finite(&gram)?;
        finite(&rhs)?;
        Ok(Self {
            gram,
            rhs,
            p,
            values,
            y,
            weights: w.values,
        })
    }
    fn objective(&self, beta: &[f64]) -> Result<f64, Failure> {
        let mut loss = 0.0;
        for (i, &w) in self.weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let row = &self.values[i * self.p..(i + 1) * self.p];
            let err = inner(row, beta) - self.y[i];
            loss += w * err * err;
        }
        finite(&[loss])?;
        Ok(loss)
    }
    // Compute the signed gradient from residuals. G and b provide the componentwise scales.
    fn gradient(&self, beta: &[f64]) -> Result<Vec<f64>, Failure> {
        let mut gradient = vec![0.0; self.p];
        for (i, &w) in self.weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let row = &self.values[i * self.p..(i + 1) * self.p];
            let residual = w * (inner(row, beta) - self.y[i]);
            for (g, x) in gradient.iter_mut().zip(row) {
                *g += residual * x;
            }
        }
        finite(&gradient)?;
        Ok(gradient)
    }

    // On a simplex face eliminate the anchor coefficient via beta_a = 1 - sum(beta_j).
    // QR then solves on candidate differences, even if the uncentred Gram is singular.
    fn face_solution(&self, passive: &[bool], simplex: bool) -> Result<Vec<f64>, Failure> {
        let anchor = if simplex {
            passive.iter().position(|&v| v)
        } else {
            None
        };
        let free: Vec<_> = (0..self.p)
            .filter(|&j| passive[j] && Some(j) != anchor)
            .collect();
        let mut columns: Vec<_> = free
            .iter()
            .map(|_| Vec::with_capacity(self.y.len()))
            .collect();
        let mut rhs = Vec::with_capacity(self.y.len());
        for (i, &w) in self.weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let row = &self.values[i * self.p..(i + 1) * self.p];
            let offset = anchor.map_or(0.0, |j| row[j]);
            let root = w.sqrt();
            for (&j, col) in free.iter().zip(&mut columns) {
                col.push(root * (row[j] - offset));
            }
            rhs.push(root * (self.y[i] - offset));
        }
        let solution = householder(columns, rhs)?;
        let mut beta = vec![0.0; self.p];
        if let Some(a) = anchor {
            beta[a] = 1.0 - solution.iter().sum::<f64>();
        }
        for (j, v) in free.into_iter().zip(solution) {
            beta[j] = v;
        }
        Ok(beta)
    }

    fn solve(&self, simplex: bool) -> Result<Combination, Failure> {
        const TOL: f64 = 1e-12;
        let mut beta = vec![0.0; self.p];
        let mut passive = vec![false; self.p];
        if simplex {
            let mut best_j = 0;
            let mut best_diag = self.gram[0];
            for j in 1..self.p {
                let diag = self.gram[j * self.p + j];
                if diag < best_diag {
                    best_diag = diag;
                    best_j = j;
                }
            }
            beta[best_j] = 1.0;
            passive[best_j] = true;
        }
        let mut ineligible = vec![false; self.p];
        let mut iterations = 0;
        let limit = 10 * self.p * self.p + 10;
        loop {
            let gradient = self.gradient(&beta)?;
            let multiplier = if simplex {
                inner(&gradient, &beta)
            } else {
                0.0
            };
            let scales: Vec<_> = self
                .gram
                .chunks_exact(self.p)
                .zip(&self.rhs)
                .map(|(row, b)| {
                    b.abs()
                        + row
                            .iter()
                            .zip(&beta)
                            .map(|(g, v)| (g * v).abs())
                            .sum::<f64>()
                })
                .collect();
            let reduced: Vec<_> = gradient.iter().map(|g| g - multiplier).collect();
            let violation: Vec<_> = reduced
                .iter()
                .zip(&passive)
                .map(|(&g, &active)| if active { g.abs() } else { (-g).max(0.0) })
                .collect();
            let relative = relative_norm(&violation, &scales)?;
            let sum: f64 = beta.iter().sum();
            let entering = (0..self.p)
                .filter(|&j| {
                    let threshold = TOL * scales[j].max(multiplier.abs());
                    !passive[j]
                        && !ineligible[j]
                        && reduced[j] < 0.0
                        && (sum == 0.0 || violation[j] > threshold)
                })
                .min_by(|&j, &l| reduced[j].total_cmp(&reduced[l]));
            let Some(t) = entering else {
                if sum == 0.0 {
                    return Err(Failure::AllZeroSolution);
                }
                if relative > TOL {
                    return Err(Failure::DidNotConverge);
                }
                let mut weights = if simplex {
                    beta.clone()
                } else {
                    beta.iter().map(|v| v / sum).collect()
                };
                check_probabilities(&weights).map_err(|_| Failure::NumericalFailure)?;
                let mut combiner_fallback = false;
                if simplex {
                    // Hard optimality invariant: a simplex combination must never perform
                    // strictly worse than the best single candidate in residual coordinates.
                    let sol_obj = self.objective(&weights)?;
                    let mut best_j = 0;
                    let mut best_obj = self.gram[0];
                    for j in 1..self.p {
                        let diag = self.gram[j * self.p + j];
                        if diag < best_obj {
                            best_obj = diag;
                            best_j = j;
                        }
                    }
                    if sol_obj > best_obj + 1e-12 * best_obj.abs() {
                        beta.fill(0.0);
                        beta[best_j] = 1.0;
                        weights = beta.clone();
                        combiner_fallback = true;
                    }
                }
                return Ok(Combination {
                    weights,
                    optimised: beta,
                    iterations,
                    kkt_residual: norm(&violation),
                    relative_kkt_residual: relative,
                    combiner_fallback,
                });
            };
            passive[t] = true;
            let mut entering_face = true;
            loop {
                iterations += 1;
                if iterations > limit {
                    return Err(Failure::DidNotConverge);
                }
                let z = match self.face_solution(&passive, simplex) {
                    Ok(z) => Some(z),
                    Err(Failure::SingularSystem) if entering_face => None,
                    Err(e) => return Err(e),
                };
                // Reject the trial before changing beta or removing any existing passive column.
                let Some(z) = z.filter(|z| !entering_face || z[t] > 0.0) else {
                    passive[t] = false;
                    ineligible[t] = true;
                    break;
                };
                entering_face = false;
                ineligible.fill(false);
                let boundary = (0..self.p)
                    .filter(|&j| passive[j] && z[j] <= 0.0)
                    .map(|j| (j, beta[j] / (beta[j] - z[j])))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                let Some((leaving, alpha)) = boundary else {
                    beta = z;
                    break;
                };
                for j in 0..self.p {
                    beta[j] += alpha * (z[j] - beta[j]);
                    if j == leaving || beta[j] <= 0.0 {
                        beta[j] = 0.0;
                        passive[j] = false;
                    }
                }
            }
        }
    }
}

pub struct NormalisedNnlsCombiner;
impl NormalisedNnlsCombiner {
    /// Lawson–Hanson NNLS followed by normalisation of the nonnegative coefficients.
    pub fn fit(
        &self,
        x: &DesignMatrix,
        y: &[f64],
        weights: &[f64],
    ) -> Result<Combination, Failure> {
        self.fit_dense(&x.values.dense(), x.names().len(), y, weights)
    }
    /// Fit to row-major candidate predictions in the supplied validation order.
    pub fn fit_dense(
        &self,
        values: &[f64],
        columns: usize,
        y: &[f64],
        weights: &[f64],
    ) -> Result<Combination, Failure> {
        LeastSquares::new(values, columns, y, weights, false)?.solve(false)
    }
}

pub struct SimplexCombiner;
impl SimplexCombiner {
    /// Active-set least squares subject to nonnegative coefficients summing to one.
    pub fn fit(
        &self,
        x: &DesignMatrix,
        y: &[f64],
        weights: &[f64],
    ) -> Result<Combination, Failure> {
        self.fit_dense(&x.values.dense(), x.names().len(), y, weights)
    }
    /// Fit to row-major candidate predictions in the supplied validation order.
    pub fn fit_dense(
        &self,
        values: &[f64],
        columns: usize,
        y: &[f64],
        weights: &[f64],
    ) -> Result<Combination, Failure> {
        LeastSquares::new(values, columns, y, weights, true)?.solve(true)
    }
}
