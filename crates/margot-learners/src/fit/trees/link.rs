//! Binary boosting uses fixed IEEE-754 arithmetic for the link, including in the tails.
//! System exp/log implementations can round differently and break a later split tie.
use std::f64::consts::{LOG2_E, SQRT_2};

// ln(2) split into a high part with trailing zero bits and its remainder.
const LN2_HI: f64 = 6.931471803691238e-1;
const LN2_LO: f64 = 1.9082149292705877e-10;

pub(super) fn log_positive(mut x: f64) -> f64 {
    let mut adjust = 0;
    if x < f64::MIN_POSITIVE {
        x *= (1u64 << 52) as f64;
        adjust = -52;
    }
    let bits = x.to_bits();
    let mut exponent = (bits >> 52) as i32 - 1023 + adjust;
    let mut mantissa = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if mantissa > SQRT_2 {
        exponent += 1;
        mantissa *= 0.5;
    }
    // On this interval |z| < 0.172. The omitted atanh terms are below 1e-21.
    let z = (mantissa - 1.0) / (mantissa + 1.0);
    let z2 = z * z;
    let mut series = 0.0;
    for k in (0..14).rev() {
        series = 1.0 / f64::from(2 * k + 1) + z2 * series;
    }
    f64::from(exponent) * LN2_HI + (2.0 * z * series + f64::from(exponent) * LN2_LO)
}

#[inline]
fn exp_negative(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x < -746.0 {
        return 0.0;
    }
    let k = (x * LOG2_E).round() as i32;
    let r = (x - f64::from(k) * LN2_HI) - f64::from(k) * LN2_LO;
    // |r| <= ln(2)/2. Degree 14 has absolute truncation error below 2e-19.
    let mut poly = 1.0;
    for j in (1..=14).rev() {
        poly = 1.0 + (r / f64::from(j)) * poly;
    }
    let power = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    if k < -1022 {
        (poly * power(k + 1022)) * f64::MIN_POSITIVE
    } else {
        poly * power(k)
    }
}

/// Class-one and class-zero probabilities, retaining the small tail independently.
pub(super) fn probabilities(margin: f64) -> (f64, f64) {
    let tail = exp_negative(-margin.abs());
    let small = tail / (1.0 + tail);
    let large = 1.0 / (1.0 + tail);
    if margin >= 0.0 {
        (large, small)
    } else {
        (small, large)
    }
}

pub(super) fn log_loss(margin: f64, y: f64) -> f64 {
    let tail = exp_negative(-margin.abs());
    let sum = 1.0 + tail;
    let correction = if sum == 1.0 {
        tail
    } else {
        log_positive(sum) / (sum - 1.0) * tail
    };
    correction
        + if y == 1.0 {
            (-margin).max(0.0)
        } else {
            margin.max(0.0)
        }
}

/// Normalise in domain order, preserving structural zeros and an exact unit sum.
#[inline]
pub(super) fn normalise(values: &mut [f64]) -> Result<f64, crate::Failure> {
    let total: f64 = values.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err(crate::Failure::InvalidProbability);
    }
    for v in values.iter_mut() {
        *v /= total;
    }
    let sum: f64 = values.iter().sum();
    if sum != 1.0 {
        // First assign rounding error to the largest component to retain small tails.
        let largest = values.iter_mut().max_by(|a, b| a.total_cmp(b)).unwrap();
        let residual = 1.0 - sum;
        *largest += residual.clamp(-0.5 * *largest, *largest);
        if values.iter().sum::<f64>() != 1.0 {
            correct_unit_sum(values);
        }
    }
    Ok(total)
}

// Work backwards from the required domain-order sum. Leave tails that round away
// at the target untouched, and carry the correction back to a larger component.
fn correct_unit_sum(values: &mut [f64]) {
    let mut stack = [0.0_f64; 16];
    let mut heap = Vec::new();
    let prefixes: &mut [f64] = if values.len() <= stack.len() {
        &mut stack[..values.len()]
    } else {
        heap.resize(values.len(), 0.0);
        &mut heap
    };
    let mut sum = 0.0;
    for (slot, &p) in prefixes.iter_mut().zip(values.iter()) {
        *slot = sum;
        sum += p;
    }
    let mut target = 1.0;
    for (p, &prefix) in values.iter_mut().zip(prefixes.iter()).rev() {
        let uncorrected = prefix + *p;
        if uncorrected == target {
            break;
        }
        if target + *p == target {
            continue;
        }
        let corrected = target - prefix;
        if corrected > 0.0 && corrected >= 0.5 * *p && corrected <= 2.0 * *p {
            *p = corrected;
            target = rounding_preimage(target, corrected, prefix);
            if target == prefix {
                break;
            }
        } else {
            // Share the discrepancy in proportion to the mass on each side.
            let share = *p * (target / uncorrected);
            let before = target - share;
            *p = rounding_preimage(target, before, share);
            target = before;
        }
    }
}

// Subtracting one addend and adding it back can hit a halfway tie. Moving the
// other addend one representable step towards the target resolves that tie.
fn rounding_preimage(target: f64, fixed: f64, other: f64) -> f64 {
    let sum = fixed + other;
    if sum < target {
        other.next_up()
    } else if sum > target {
        other.next_down()
    } else {
        other
    }
}

/// Softmax with the same fixed exponential as the binary link. Return sum(exp(F-max))
/// separately so training log loss remains finite when a class probability underflows.
#[inline]
pub(super) fn softmax(margins: &[f64], probs: &mut [f64]) -> Result<f64, crate::Failure> {
    super::super::finite(margins)?;
    let max = margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (p, &margin) in probs.iter_mut().zip(margins) {
        *p = exp_negative(margin - max);
    }
    normalise(probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_correction_preserves_a_representable_tail() {
        let tail = 2.0_f64.powi(-80);
        for a in 1..=32 {
            for b in 1..=32 {
                for c in 1..=32 {
                    let mut mass = [f64::from(a), 0.0, f64::from(b), f64::from(c), tail, 0.0];
                    let expected = tail / f64::from(a + b + c);
                    normalise(&mut mass).unwrap();
                    assert_eq!(mass.iter().sum::<f64>(), 1.0);
                    assert_eq!((mass[1], mass[5]), (0.0, 0.0));
                    assert!(
                        (0.5 * expected..=2.0 * expected).contains(&mass[4]),
                        "bulk {a}, {b}, {c}: tail {}, expected {expected}",
                        mass[4]
                    );
                }
            }
        }
    }

    #[test]
    fn multiclass_link_retains_rare_tails_and_exact_unit_sums() {
        let mut p = [0.0; 4];
        for offset in [0.0, -5000.0, 5000.0] {
            let margins = [offset, offset - 40.0, offset - 710.0, offset - 800.0];
            softmax(&margins, &mut p).unwrap();
            assert_eq!(p.iter().sum::<f64>(), 1.0);
            assert!(p[1] > 0.0 && p[2] > 0.0);
            assert_eq!(p[3], 0.0);
        }
        for k in 2..150 {
            let mut mass: Vec<_> = (0..k).map(|i| ((i * 37) % 101) as f64).collect();
            normalise(&mut mass).unwrap();
            assert_eq!(mass[0], 0.0);
            assert!(mass.iter().all(|p| (0.0..=1.0).contains(p)));
            assert_eq!(mass.iter().sum::<f64>(), 1.0);
        }
    }

    #[test]
    fn binary_link_matches_reference_probabilities_and_retains_rare_tails() {
        for x in [f64::from_bits(1), 1e-307, 0.001, 0.3, 0.5, 1.0, 1.99] {
            assert!((log_positive(x) - x.ln()).abs() <= 2.0 * f64::EPSILON * x.ln().abs());
        }
        for x in [
            -740.0_f64, -710.0, -40.0, -1.0, 0.0, 0.5, 16.0, 40.0, 710.0, 1000.0,
        ] {
            let tail = (-x.abs()).exp();
            let small = tail / (1.0 + tail);
            let (p, q) = probabilities(x);
            let reference = if x >= 0.0 { q } else { p };
            assert!((reference - small).abs() <= 4.0 * f64::EPSILON * small + f64::from_bits(1));
            assert!((p + q - 1.0).abs() <= f64::EPSILON);
            for y in [0.0, 1.0] {
                let correct_tail = (y == 1.0) == (x >= 0.0);
                let loss = if correct_tail {
                    tail.ln_1p()
                } else {
                    x.abs() + tail.ln_1p()
                };
                assert!(
                    (log_loss(x, y) - loss).abs() <= 4.0 * f64::EPSILON * loss + f64::from_bits(1)
                );
            }
        }
    }
}
