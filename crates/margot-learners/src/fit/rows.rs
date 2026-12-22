//! Regression kernels that take a few rows at a time. Every sum still adds the rows in their
//! original order, so the results equal those of a row-at-a-time loop bit for bit.
use super::FeatureStandardizer;
use crate::{numeric::Weights, Failure, FitRequest};

pub(super) const ROWS: usize = 4;

/// Rows with positive weight, scaled when the fit standardises its features. There are `ROWS`
/// of them until fewer remain. Those come one at a time.
pub(super) struct RowBlock {
    rows: [(usize, f64); ROWS],
    len: usize,
    width: usize,
    values: Vec<f64>,
}

impl RowBlock {
    pub(super) fn each(
        r: &FitRequest<'_>,
        w: &Weights,
        stdz: Option<&FeatureStandardizer>,
        mut visit: impl FnMut(&Self) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let width = r.features.names().len();
        let mut block = Self {
            rows: [(0, 0.0); ROWS],
            len: ROWS,
            width,
            values: vec![0.0; ROWS * width],
        };
        let mut left = w.values.iter().filter(|&&v| v > 0.0).count();
        let mut active = w.values.iter().enumerate().filter(|(_, v)| **v > 0.0);
        while left > 0 {
            r.active()?;
            if left < ROWS {
                block.len = 1;
            }
            left -= block.len;
            for (at, (i, &weight)) in (0..block.len).zip(&mut active) {
                block.rows[at] = (i, weight);
                let x = &mut block.values[at * width..(at + 1) * width];
                match stdz {
                    Some(s) => s.scale_row(r.features.row(i), x),
                    None => x.copy_from_slice(r.features.row(i)),
                }
            }
            visit(&block)?;
        }
        Ok(())
    }

    /// Index and weight of each row.
    pub(super) fn rows(&self) -> &[(usize, f64)] {
        &self.rows[..self.len]
    }

    pub(super) fn x(&self, at: usize) -> &[f64] {
        &self.values[at * self.width..(at + 1) * self.width]
    }

    /// Each row's sum of slope times feature.
    pub(super) fn scores(&self, slopes: &[f64]) -> [f64; ROWS] {
        scores(slopes, std::array::from_fn(|at| self.x(at)))
    }

    /// Each row's weight times column `j` of the design, where column zero is the intercept.
    pub(super) fn weighted_column(&self, j: usize) -> [f64; ROWS] {
        std::array::from_fn(|at| {
            let weight = self.rows[at].1;
            if j == 0 {
                weight
            } else {
                weight * self.x(at)[j - 1]
            }
        })
    }

    /// Add each row's term times its leading design columns, the intercept first, to `sums`.
    pub(super) fn add(&self, sums: &mut [f64], terms: &[f64; ROWS]) {
        let (intercept, sums) = sums.split_first_mut().expect("an intercept column");
        for term in &terms[..self.len] {
            *intercept += term;
        }
        if self.len == ROWS {
            add(sums, std::array::from_fn(|at| self.x(at)), *terms);
        } else {
            add(sums, [self.x(0)], [terms[0]]);
        }
    }

    /// Add every term times its row's features to the gradient, and the size of each product
    /// to `scale`.
    pub(super) fn add_gradient<const TERMS: usize>(
        &self,
        gradient: &mut [f64],
        scale: &mut [f64],
        terms: &[[f64; TERMS]; ROWS],
    ) {
        if self.len == ROWS {
            let x = std::array::from_fn(|at| self.x(at));
            add_gradient(gradient, scale, x, *terms);
        } else {
            add_gradient(gradient, scale, [self.x(0)], [terms[0]]);
        }
    }
}

// out of line, these keep their coefficients in registers and their slices known to be distinct.
#[inline(never)]
fn scores(slopes: &[f64], x: [&[f64]; ROWS]) -> [f64; ROWS] {
    let x = x.map(|x| &x[..slopes.len()]);
    // an iterator's sum also starts here, which decides the sign of a zero.
    let mut sums = [-0.0; ROWS];
    for (j, slope) in slopes.iter().enumerate() {
        for (sum, x) in sums.iter_mut().zip(x) {
            *sum += slope * x[j];
        }
    }
    sums
}

#[inline(never)]
fn add<const N: usize>(sums: &mut [f64], x: [&[f64]; N], terms: [f64; N]) {
    let x = x.map(|x| &x[..sums.len()]);
    for (j, sum) in sums.iter_mut().enumerate() {
        for (x, term) in x.iter().zip(terms) {
            *sum += term * x[j];
        }
    }
}

#[inline(never)]
fn add_gradient<const N: usize, const TERMS: usize>(
    gradient: &mut [f64],
    scale: &mut [f64],
    x: [&[f64]; N],
    terms: [[f64; TERMS]; N],
) {
    let x = x.map(|x| &x[..gradient.len()]);
    for (j, (gradient, scale)) in gradient.iter_mut().zip(scale).enumerate() {
        let (mut g, mut s) = (*gradient, *scale);
        for (x, terms) in x.iter().zip(terms) {
            for term in terms {
                let product = term * x[j];
                g += product;
                s += product.abs();
            }
        }
        *gradient = g;
        *scale = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{numeric::inner, DesignMatrix, ResponseKind};

    // sums taken in another order round differently, so equal bits show that the order is kept.
    #[test]
    fn blocks_add_rows_in_the_order_of_a_plain_loop() {
        let value = |i: usize| ((i * 7919 + 13) % 1009) as f64 / 97.0 - 5.0;
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (n, p) in (1..12).flat_map(|n| [1, 2, 5, 9].map(|p| (n, p))) {
            let x = DesignMatrix::new(
                (0..n).map(|i| i.to_string()).collect(),
                (0..p).map(|j| format!("x{j}")).collect(),
                (0..n * p).map(value).collect(),
            )
            .unwrap();
            let weights: Vec<_> = (0..n).map(|i| [1.3, 0.7, 0.0, 0.1][i % 4]).collect();
            let response = vec![0.0; n];
            let r = FitRequest::unchecked_for_benchmark(
                "blocks",
                &ResponseKind::Real,
                &x,
                &response,
                &weights,
            );
            let w = Weights::new(&weights, n).unwrap();
            // slopes of zero give scores that are zero with either sign.
            let slopes: Vec<_> = (0..p).map(|j| value(j + 500) * (n % 3) as f64).collect();
            let terms_of = |i: usize| [value(i + 70), -value(i + 90)];

            let (mut order, mut scores) = (Vec::new(), Vec::new());
            let mut sums = vec![0.0; p + 1];
            let (mut gradient, mut scale) = (vec![0.0; p], vec![0.0; p]);
            RowBlock::each(&r, &w, None, |block| {
                let mut terms = [[f64::NAN; 2]; ROWS];
                for (terms, &(i, _)) in terms.iter_mut().zip(block.rows()) {
                    *terms = terms_of(i);
                }
                order.extend_from_slice(block.rows());
                scores.extend_from_slice(&block.scores(&slopes)[..block.rows().len()]);
                block.add(&mut sums, &terms.map(|[term, _]| term));
                block.add_gradient(&mut gradient, &mut scale, &terms);
                Ok(())
            })
            .unwrap();

            let expected: Vec<_> = (0..n)
                .filter(|&i| weights[i] > 0.0)
                .map(|i| (i, w.values[i]))
                .collect();
            assert_eq!(order, expected);
            let mut plain_sums = vec![0.0; p + 1];
            let (mut plain_gradient, mut plain_scale) = (vec![0.0; p], vec![0.0; p]);
            for (&(i, _), score) in expected.iter().zip(scores) {
                assert_eq!(score.to_bits(), inner(&slopes, x.row(i)).to_bits());
                plain_sums[0] += terms_of(i)[0];
                for (j, &x) in x.row(i).iter().enumerate() {
                    plain_sums[j + 1] += terms_of(i)[0] * x;
                    for term in terms_of(i) {
                        plain_gradient[j] += term * x;
                        plain_scale[j] += (term * x).abs();
                    }
                }
            }
            assert_eq!(bits(&sums), bits(&plain_sums));
            assert_eq!(bits(&gradient), bits(&plain_gradient));
            assert_eq!(bits(&scale), bits(&plain_scale));
        }
    }
}
