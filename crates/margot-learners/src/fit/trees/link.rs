//! Binary boosting uses fixed IEEE-754 arithmetic for the link, including in the tails.
//! System exp/log implementations can round differently and break a later split tie.
use std::f64::consts::{LOG2_E, SQRT_2};

// ln(2) split into a high part with trailing zero bits and its remainder.
const LN2_HI: f64 = 6.931471803691238e-1;
const LN2_LO: f64 = 1.9082149292705877e-10;
// 1.5 * 2^52: adding it rounds to an integer held in the low mantissa bits.
const ROUND: f64 = 6_755_399_441_055_744.0;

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

/// a * b + c for sampling weights, fused where the target has the instruction. Without it,
/// `f64::mul_add` would call a slow library function.
#[inline(always)]
fn multiply_add(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// exp(x) for sampling weights at or just above zero, free of branches so that a loop
/// over a slice runs in vector lanes. Below -708 the weight cannot register in a sum
/// whose largest term is near one, so the result stops at exp(-708). NaN is retained.
#[inline(always)]
pub(super) fn exp_nonpositive(x: f64) -> f64 {
    // 1/j! for j = 13 down to 2. on |r| <= ln(2)/2 the omitted terms are below 5e-18.
    const COEFFICIENTS: [f64; 12] = [
        1.0 / 6_227_020_800.0,
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        1.0 / 2.0,
    ];
    let x = if x < -708.0 { -708.0 } else { x };
    let shifted = multiply_add(x, LOG2_E, ROUND);
    let k = shifted - ROUND;
    let r = multiply_add(k, -LN2_LO, multiply_add(k, -LN2_HI, x));
    let mut poly = COEFFICIENTS[0];
    for &c in &COEFFICIENTS[1..] {
        poly = multiply_add(r, poly, c);
    }
    let poly = 1.0 + multiply_add(r * r, poly, r);
    poly * f64::from_bits((shifted.to_bits() << 52).wrapping_add(1023 << 52))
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

/// exp(x) with the arithmetic of [`exp_negative`], for x = 0 or -708 <= x <= -1e-290. It has
/// no branches, so a loop over a slice runs in vector lanes.
#[inline(always)]
fn exp_plain(x: f64) -> f64 {
    let k = (x * LOG2_E).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // r is zero or far above the subnormal range, so halving is exact and r / 2j = (r / j) / 2.
    let [r3, r5, r7, r9, r11, r13] = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0].map(|j| r / j);
    let mut poly = 1.0;
    for term in [
        0.5 * r7,
        r13,
        0.25 * r3,
        r11,
        0.5 * r5,
        r9,
        0.125 * r,
        r7,
        0.5 * r3,
        r5,
        0.25 * r,
        r3,
        0.5 * r,
        r,
    ] {
        poly = 1.0 + term * poly;
    }
    poly * f64::from_bits(((k + ROUND).to_bits() << 52).wrapping_add(1023 << 52))
}

/// exp(margin - max) for one class.
fn exp_relative(margins: &[f64], max: &[f64], out: &mut [f64]) {
    let mut outside = 0;
    for ((out, margin), max) in out.iter_mut().zip(margins).zip(max) {
        let x = margin - max;
        outside |= u64::from(!(x == 0.0 || (-708.0..=-1e-290).contains(&x)));
        *out = x;
    }
    if outside == 0 {
        for x in out {
            *x = exp_plain(*x);
        }
    } else {
        for x in out {
            *x = exp_negative(*x);
        }
    }
}

/// Apply [`softmax`] to every row of a matrix stored by class, with the same bits. For each
/// row, `others` receives the summed probability of the classes other than its label.
pub(super) fn softmax_by_class(
    margins: &[f64],
    labels: &[usize],
    probabilities: &mut [f64],
    others: &mut [f64],
) -> Result<(), crate::Failure> {
    const ROWS: usize = 64;
    let n = labels.len();
    let mut row = vec![0.0; margins.len() / n];
    for start in (0..n).step_by(ROWS) {
        let rows = start..n.min(start + ROWS);
        let len = rows.len();
        let mut max = [f64::NEG_INFINITY; ROWS];
        for column in margins.chunks_exact(n) {
            super::super::finite(&column[rows.clone()])?;
            for (max, &margin) in max.iter_mut().zip(&column[rows.clone()]) {
                *max = max.max(margin);
            }
        }
        let mut total = [0.0; ROWS];
        for (column, p) in margins
            .chunks_exact(n)
            .zip(probabilities.chunks_exact_mut(n))
        {
            let p = &mut p[rows.clone()];
            exp_relative(&column[rows.clone()], &max[..len], p);
            for (total, &p) in total.iter_mut().zip(&*p) {
                *total += p;
            }
        }
        // the largest term is one, so every total is positive and finite. as in `normalise`,
        // the last of the largest components takes the rounding error of the sum.
        let mut sum = [0.0; ROWS];
        let mut largest = [(0.0, 0); ROWS];
        for (class, p) in probabilities.chunks_exact_mut(n).enumerate() {
            let p = &mut p[rows.clone()];
            for (((p, total), sum), largest) in
                p.iter_mut().zip(&total).zip(&mut sum).zip(&mut largest)
            {
                *p /= total;
                *sum += *p;
                *largest = if *p >= largest.0 {
                    (*p, class)
                } else {
                    *largest
                };
            }
        }
        let mut step = [0.0; ROWS];
        for ((step, sum), (largest, _)) in step.iter_mut().zip(&sum).zip(&largest) {
            *step = (1.0 - sum).max(-0.5 * largest).min(*largest);
        }
        let mut sum = [0.0; ROWS];
        for (class, p) in probabilities.chunks_exact_mut(n).enumerate() {
            let p = &mut p[rows.clone()];
            for (((p, step), sum), (_, largest)) in
                p.iter_mut().zip(&step).zip(&mut sum).zip(&largest)
            {
                *p += if class == *largest { *step } else { 0.0 };
                *sum += *p;
            }
        }
        for (i, _) in rows.clone().zip(&sum).filter(|(_, &sum)| sum != 1.0) {
            for (value, p) in row.iter_mut().zip(probabilities.chunks_exact(n)) {
                *value = p[i];
            }
            correct_unit_sum(&mut row);
            for (value, p) in row.iter().zip(probabilities.chunks_exact_mut(n)) {
                p[i] = *value;
            }
        }
        let others = &mut others[rows.clone()];
        others.fill(0.0);
        for (class, p) in probabilities.chunks_exact(n).enumerate() {
            for ((others, p), label) in others
                .iter_mut()
                .zip(&p[rows.clone()])
                .zip(&labels[rows.clone()])
            {
                *others += if *label == class { 0.0 } else { *p };
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_by_class_matches_each_row_bit_for_bit() {
        let mut rng = super::super::SplitMix64::for_tree(7, 0);
        for k in [2, 3, 7, 20] {
            for spread in [1e-300, 1e-16, 0.1, 3.0, 300.0, 1500.0] {
                let n = 131;
                let mut margins = vec![0.0; n * k];
                for margin in &mut margins {
                    // repeated values give ties for the largest component.
                    *margin = spread * (rng.index(9) as f64 - 4.0) / 3.0;
                    if rng.index(3) > 0 {
                        *margin += spread * rng.index(1 << 20) as f64 / (1 << 20) as f64;
                    }
                }
                let labels: Vec<_> = (0..n).map(|_| rng.index(k)).collect();
                let (mut by_class, mut others) = (vec![0.0; n * k], vec![9.0; n]);
                softmax_by_class(&margins, &labels, &mut by_class, &mut others).unwrap();
                for i in 0..n {
                    let row: Vec<_> = (0..k).map(|c| margins[c * n + i]).collect();
                    let mut expected = vec![0.0; k];
                    softmax(&row, &mut expected).unwrap();
                    for (c, p) in expected.iter().enumerate() {
                        assert_eq!(
                            by_class[c * n + i].to_bits(),
                            p.to_bits(),
                            "{k} {spread} {i}"
                        );
                    }
                    expected.remove(labels[i]);
                    assert_eq!(others[i], expected.iter().sum::<f64>());
                }
            }
        }
        let mut out = [0.0; 4];
        let margins = [0.0, f64::INFINITY, 1.0, 2.0];
        assert!(softmax_by_class(&margins, &[0, 1], &mut out, &mut [0.0; 2]).is_err());
    }

    #[test]
    fn sampling_exponential_is_accurate_and_stops_at_its_floor() {
        for i in 0..=70_800 {
            let x = f64::from(i) * -0.01;
            let (value, expected) = (exp_nonpositive(x), x.exp());
            assert!((value / expected - 1.0).abs() <= 4.0 * f64::EPSILON, "{x}");
        }
        assert_eq!(exp_nonpositive(0.0), 1.0);
        for x in [-709.0, -1e6, f64::NEG_INFINITY] {
            assert_eq!(exp_nonpositive(x), exp_nonpositive(-708.0));
        }
        assert!(exp_nonpositive(f64::NAN).is_nan());
    }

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
