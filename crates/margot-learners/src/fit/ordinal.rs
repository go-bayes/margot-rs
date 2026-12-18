use super::*;

// log(sigmoid(x)), including either tail without overflow.
fn log_cdf(x: f64) -> f64 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

fn cutpoints(params: &[f64], m: usize) -> Result<Vec<f64>, Failure> {
    let mut cuts = vec![params[0]];
    for &log_gap in &params[1..m] {
        let previous = *cuts.last().unwrap();
        let next = previous + log_gap.exp();
        if next <= previous || !next.is_finite() {
            return Err(Failure::NumericalFailure);
        }
        cuts.push(next);
    }
    Ok(cuts)
}

// The coefficients returned to callers are cutpoints followed by shared slopes.
pub(crate) fn probabilities(coef: &[f64], m: usize, x: &[f64]) -> Result<Vec<f64>, Failure> {
    let eta = inner(&coef[m..], x);
    let mut p = Vec::with_capacity(m + 1);
    p.push(log_cdf(coef[0] - eta).exp());
    for pair in coef[..m].windows(2) {
        p.push(
            (log_cdf(pair[1] - eta) + log_cdf(eta - pair[0])).exp()
                * (-(pair[0] - pair[1]).exp_m1()),
        );
    }
    p.push(log_cdf(eta - coef[m - 1]).exp());
    check_probabilities(&p).map_err(|_| Failure::InvalidProbability)?;
    Ok(p)
}

fn initial_memory(
    r: &FitRequest<'_>,
    w: &Weights,
    mass: &[f64],
    theta: &[f64],
    stdz: Option<&FeatureStandardizer>,
) -> Result<Lbfgs, Failure> {
    let m = mass.len() - 1;
    let cuts = cutpoints(theta, m)?;
    let (means, squares) = if let Some(s) = stdz {
        (vec![0.0; r.features.names().len()], s.scaled_squares())
    } else {
        column_moments(r, w)?
    };
    let total: f64 = mass.iter().sum();
    let mut inverse_diag = vec![0.0; m];
    // Fisher diagonal at the marginal cutpoints. Moving the location moves every cut.
    // A log gap moves its upper cut and all subsequent cuts by the size of the gap.
    let mut tail_information = 0.0;
    for c in (0..=m).rev() {
        let upper = if c == m { 1.0 } else { log_cdf(cuts[c]).exp() };
        let lower = if c == 0 {
            0.0
        } else {
            log_cdf(cuts[c - 1]).exp()
        };
        if c > 0 && c < m {
            let gap = theta[c].exp();
            let density = (log_cdf(cuts[c]) + log_cdf(-cuts[c])).exp();
            let score = gap * density / (mass[c] / total);
            inverse_diag[c] =
                inverse_curvature(mass[c] * score * score + gap * gap * tail_information);
        }
        tail_information += mass[c] * (1.0 - upper - lower).powi(2);
    }
    inverse_diag[0] = inverse_curvature(tail_information);
    inverse_diag.extend(
        squares
            .iter()
            .map(|s| inverse_curvature(tail_information / total * s + r.controls.penalty)),
    );
    Ok(Lbfgs {
        pairs: Default::default(),
        // c - x·b = (c - mean·b) - (x - mean)·b; add mean·b on return to raw units.
        offsets: means.into_iter().map(|v| -v).collect(),
        slope_start: m,
        inverse_diag,
        gamma: 1.0,
    })
}

pub(super) fn solve(
    r: &FitRequest<'_>,
    w: &Weights,
    classes: &Classes,
    limited: bool,
    admitted_bound: usize,
) -> Result<(Solution, usize), Failure> {
    let m = classes.mass.len() - 1;
    let d = m + r.features.names().len();
    let mut theta = vec![0.0; d];
    let mut above = classes
        .mass
        .iter()
        .rev()
        .scan(0.0, |s, v| {
            *s += v;
            Some(*s)
        })
        .collect::<Vec<_>>();
    above.reverse();
    let mut below = 0.0;
    let mut previous = 0.0;
    for j in 0..m {
        below += classes.mass[j];
        let cut = below.ln() - above[j + 1].ln();
        theta[j] = if j == 0 { cut } else { (cut - previous).ln() };
        previous = cut;
    }
    let stdz = FeatureStandardizer::from_request(r, w)?;
    let memory = limited
        .then(|| initial_memory(r, w, &classes.mass, &theta, stdz.as_ref()))
        .transpose()?;
    let p_cov = r.features.names().len();
    let active_count = w.values.iter().filter(|&&wi| wi > 0.0).count();
    // Pre-scale active rows once before Newton/L-BFGS iterations only when the buffer
    // fits within the remaining admitted workspace budget.
    let prescaled_bytes = active_count
        .checked_mul(p_cov)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()));
    let (prescaled, extra_bound): (Option<Vec<f64>>, usize) = match (&stdz, prescaled_bytes) {
        (Some(s), Some(bytes))
            if p_cov > 0
                && bytes <= r.workspace_bytes / 4
                && admitted_bound
                    .checked_add(bytes)
                    .is_some_and(|total| total <= r.workspace_bytes) =>
        {
            let mut buf = vec![0.0; active_count * p_cov];
            let mut pos = 0usize;
            for (i, &wi) in w.values.iter().enumerate() {
                if wi > 0.0 {
                    s.scale_row(r.features.row(i), &mut buf[pos * p_cov..(pos + 1) * p_cov]);
                    pos += 1;
                }
            }
            (Some(buf), bytes)
        }
        _ => (None, 0),
    };
    let mut solution = minimise(r, theta, memory, true, |params, dense| {
        let cuts = cutpoints(params, m)?;
        let gaps: Vec<_> = params[..m]
            .iter()
            .enumerate()
            .map(|(j, v)| if j == 0 { 1.0 } else { v.exp() })
            .collect();
        let mut grad = vec![0.0; d];
        let mut scale = vec![0.0; d];
        let mut hess = vec![0.0; if dense { d * d } else { 0 }];
        let mut jac = vec![0.0; d];
        let mut scaled = vec![0.0; if stdz.is_some() && prescaled.is_none() { p_cov } else { 0 }];
        let mut loss = 0.0;
        let mut correction = 0.0;
        let mut pos = 0usize;
        for (i, &wi) in w.values.iter().enumerate().filter(|(_, v)| **v > 0.0) {
            if i.is_multiple_of(256) {
                r.active()?;
            }
            let x = if let Some(buf) = &prescaled {
                let slice = &buf[pos * p_cov..(pos + 1) * p_cov];
                pos += 1;
                slice
            } else if let Some(s) = &stdz {
                s.scale_row(r.features.row(i), &mut scaled);
                scaled.as_slice()
            } else {
                r.features.row(i)
            };
            let eta = inner(&params[m..], x);
            let c = classes.labels[i];
            let mut nll = 0.0;
            // Middle-class NLL = softplus(-upper) + softplus(lower) - log(1-exp(-gap)).
            for (cut, sign) in [(Some(c).filter(|&j| j < m), -1.0), (c.checked_sub(1), 1.0)] {
                let Some(j) = cut else { continue };
                let z = sign * (cuts[j] - eta);
                let tail = (-z.abs()).exp();
                let denom = 1.0 + tail;
                nll += z.max(0.0) + tail.ln_1p();
                let first = wi * sign * if z >= 0.0 { 1.0 } else { tail } / denom;
                let second = wi * tail / (denom * denom);
                jac[..=j].copy_from_slice(&gaps[..=j]);
                for (a, &v) in jac[m..].iter_mut().zip(x) {
                    *a = -v;
                }
                // Active cut Jacobian entries live strictly in 0..=j and m..d (j+1..m are identically zero).
                for a in 0..=j {
                    let v = jac[a];
                    let fv = first * v;
                    grad[a] += fv;
                    scale[a] += fv.abs();
                    if dense {
                        let sv = second * v;
                        let row_off = a * d;
                        for b in 0..=a {
                            hess[row_off + b] += sv * jac[b];
                        }
                        if a > 0 {
                            hess[row_off + a] += fv;
                        }
                    }
                }
                for a in m..d {
                    let v = jac[a];
                    let fv = first * v;
                    grad[a] += fv;
                    scale[a] += fv.abs();
                    if dense {
                        let sv = second * v;
                        let row_off = a * d;
                        for b in 0..=j {
                            hess[row_off + b] += sv * jac[b];
                        }
                        for b in m..=a {
                            hess[row_off + b] += sv * jac[b];
                        }
                    }
                }
            }
            if c > 0 && c < m {
                let gap = gaps[c];
                let denom = -(-gap).exp_m1();
                nll -= denom.ln();
                let ratio = gap * (-gap).exp() / denom;
                grad[c] -= wi * ratio;
                scale[c] += wi * ratio;
                if dense {
                    hess[c * d + c] += wi * ratio * (gap / denom - 1.0);
                }
            }
            let increment = wi * nll - correction;
            let next = loss + increment;
            correction = (next - loss) - increment;
            loss = next;
        }
        for j in m..d {
            let term = r.controls.penalty * params[j];
            loss += 0.5 * params[j] * term;
            grad[j] += term;
            scale[j] += term.abs();
            if dense {
                hess[j * d + j] += r.controls.penalty;
            }
        }
        finite(&[loss])?;
        Ok(Evaluation {
            relative_gradient: relative_norm(&grad, &scale)?,
            gradient: grad,
            hessian: hess,
            loss,
        })
    })?;
    let cuts = cutpoints(&solution.coefficients, m)?;
    solution.coefficients[..m].copy_from_slice(&cuts);
    if let Some(s) = stdz {
        let scaled = solution.coefficients.clone();
        s.unscale_ordinal(&mut solution.coefficients, m);
        solution.standardized = Some(s.into_prediction(scaled));
    }
    Ok((solution, extra_bound))
}

#[cfg(test)]
mod tests {
    use super::probabilities;
    use margot_data::PolicySpec;

    #[test]
    fn ordinal_underflow_allows_zero_mass_away_from_the_observed_denominator() {
        let p = probabilities(&[-1.0, 1.0, 1.0], 2, &[1000.0]).unwrap();
        assert_eq!(p, [0.0, 0.0, 1.0]);
        let policy = PolicySpec::new(vec![0, 1, 2], vec![1, 2, 2]).unwrap();
        assert_eq!(policy.ratio(2, &p).unwrap().value(), 1.0);
        assert!(policy.ratio(1, &p).is_err());
    }
}
