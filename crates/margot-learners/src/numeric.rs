use crate::Failure;

pub(crate) struct Weights {
    pub values: Vec<f64>,
    pub scale: f64,
    pub scaled_total: f64,
}
impl Weights {
    pub(super) fn scale(raw: &[f64], n: usize) -> Result<f64, Failure> {
        if n == 0 {
            return Err(Failure::EmptyRiskSet);
        }
        if raw.len() != n || raw.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(Failure::InvalidWeights);
        }
        let scale = raw.iter().copied().fold(0.0, f64::max);
        if scale == 0.0 {
            return Err(Failure::InvalidWeights);
        }
        Ok(scale)
    }

    pub fn new(raw: &[f64], n: usize) -> Result<Self, Failure> {
        let scale = Self::scale(raw, n)?;
        let mut values: Vec<_> = raw.iter().map(|&w| w / scale).collect();
        let scaled_total = values.iter().sum::<f64>();
        for w in &mut values {
            *w /= scaled_total;
        }
        if raw.iter().zip(&values).any(|(&w, &v)| w > 0.0 && v == 0.0) {
            return Err(Failure::NumericalFailure);
        }
        Ok(Self {
            values,
            scale,
            scaled_total,
        })
    }
}
pub(crate) fn dot(beta: &[f64], x: &[f64]) -> f64 {
    beta[0] + beta[1..].iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
}
pub(crate) fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |n, v| n.max(v.abs()))
}
pub(crate) fn finite(x: &[f64]) -> Result<(), Failure> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Failure::NumericalFailure)
    }
}
/// Replace logits with probabilities and return the negative log probability of the label.
pub(crate) fn softmax(logits: &mut [f64], label: usize) -> Result<f64, Failure> {
    finite(logits)?;
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gap = max - logits[label];
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
    }
    let sum = logits.iter().sum::<f64>();
    for v in logits {
        *v /= sum;
    }
    Ok(gap + sum.ln())
}
/// Factor a positive definite matrix in place from its lower triangle.
pub(crate) fn factor_cholesky(matrix: &mut [f64], n: usize) -> Result<(), Failure> {
    for i in 0..n {
        for j in 0..=i {
            let cross: f64 = (0..j).map(|k| matrix[i * n + k] * matrix[j * n + k]).sum();
            let value = matrix[i * n + j] - cross;
            matrix[i * n + j] = if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return Err(Failure::SingularSystem);
                }
                value.sqrt()
            } else {
                value / matrix[j * n + j]
            };
        }
    }
    Ok(())
}
pub(crate) fn solve_factored(matrix: &[f64], mut rhs: Vec<f64>) -> Result<Vec<f64>, Failure> {
    let n = rhs.len();
    for i in 0..n {
        rhs[i] =
            (rhs[i] - (0..i).map(|j| matrix[i * n + j] * rhs[j]).sum::<f64>()) / matrix[i * n + i];
    }
    for i in (0..n).rev() {
        rhs[i] = (rhs[i] - (i + 1..n).map(|j| matrix[j * n + i] * rhs[j]).sum::<f64>())
            / matrix[i * n + i];
    }
    finite(&rhs)?;
    Ok(rhs)
}

pub(crate) fn cholesky(mut matrix: Vec<f64>, rhs: Vec<f64>) -> Result<Vec<f64>, Failure> {
    factor_cholesky(&mut matrix, rhs.len())?;
    solve_factored(&matrix, rhs)
}

pub(crate) fn inner(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(crate) fn relative_norm(gradient: &[f64], scales: &[f64]) -> Result<f64, Failure> {
    finite(gradient)?;
    finite(scales)?;
    Ok(gradient
        .iter()
        .zip(scales)
        .map(|(g, s)| g.abs() / (1.0 + s))
        .fold(0.0, f64::max))
}

/// Least squares on the weighted columns themselves. Each Householder reflector
/// has an implicit leading one. The rank test is relative to that column's input norm.
pub(crate) fn householder(
    mut columns: Vec<Vec<f64>>,
    mut rhs: Vec<f64>,
) -> Result<Vec<f64>, Failure> {
    let n = rhs.len();
    let p = columns.len();
    if p > n {
        return Err(Failure::SingularSystem);
    }
    let lengths: Vec<_> = columns
        .iter()
        .map(|col| col.iter().copied().fold(0.0, f64::hypot))
        .collect();
    for (j, input_length) in lengths.into_iter().enumerate() {
        let (col, remaining) = columns[j..].split_first_mut().unwrap();
        let tail = &mut col[j..];
        let length = tail.iter().copied().fold(0.0, f64::hypot);
        if length <= f64::EPSILON * n.max(p) as f64 * input_length {
            return Err(Failure::SingularSystem);
        }
        let diagonal = -length.copysign(tail[0]);
        let tau = 1.0 - tail[0] / diagonal;
        for x in &mut tail[1..] {
            *x = (*x / diagonal) / -tau;
        }
        tail[0] = diagonal;
        for target in remaining.iter_mut().chain(std::iter::once(&mut rhs)) {
            let target = &mut target[j..];
            let shift = tau * (target[0] + inner(&tail[1..], &target[1..]));
            target[0] -= shift;
            for (x, v) in target[1..].iter_mut().zip(&tail[1..]) {
                *x -= shift * v;
            }
        }
    }
    rhs.truncate(p);
    for j in (0..p).rev() {
        rhs[j] /= columns[j][j];
        let coefficient = rhs[j];
        for (x, r) in rhs[..j].iter_mut().zip(&columns[j]) {
            *x -= r * coefficient;
        }
    }
    finite(&rhs)?;
    Ok(rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_positive_definite_system_from_lower_triangle() {
        // [[4, 2], [2, 3]] times [1, -2] is [0, -4].
        let x = cholesky(vec![4.0, 0.0, 2.0, 3.0], vec![0.0, -4.0]).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-14);
        assert!((x[1] + 2.0).abs() < 1e-14);
        assert_eq!(
            cholesky(vec![1.0; 4], vec![1.0; 2]).unwrap_err(),
            Failure::SingularSystem
        );
    }

    #[test]
    fn qr_resolves_a_direction_lost_by_forming_the_gram_matrix() {
        let delta = 2.0_f64.powi(-30);
        let first = vec![1.0; 3];
        let second = vec![1.0 + delta, 1.0, 1.0 - delta];
        let rhs = second.iter().map(|x| 1.0 + 2.0 * x).collect();
        let beta = householder(vec![first.clone(), second], rhs).unwrap();
        assert!((beta[0] - 1.0).abs() < 2e-6 && (beta[1] - 2.0).abs() < 2e-6);
        assert_eq!(
            householder(vec![first.clone(), first], vec![1.0; 3]),
            Err(Failure::SingularSystem)
        );
    }

    #[test]
    fn log_loss_uses_logits_even_if_a_probability_underflows() {
        let mut logits = [1000.0, -1000.0, 0.0];
        assert_eq!(softmax(&mut logits, 1).unwrap(), 2000.0);
        assert_eq!(logits, [1.0, 0.0, 0.0]);
    }
}
