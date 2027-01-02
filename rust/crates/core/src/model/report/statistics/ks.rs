// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-sided KS survival functions. The finite-sample one-sample distribution
//! follows Simard and L'Ecuyer (2011): Durbin's matrix, Pelz-Good, and Smirnov.

/// Probability of crossing the two-sample ECDF boundary, including equality.
/// Return `None` on numerical failure so the caller can use kstwo survival.
pub(super) fn exact(n: usize, m: usize, numerator: usize) -> Option<f64> {
    if numerator == 0 {
        return Some(1.0);
    }
    if n == m {
        // Reflection principle in factored form avoids subtracting a CDF near
        // one and costs O(n), including at the 10,000-observation auto seam.
        let h = numerator / n;
        let mut probability = 0.0;
        for k in (0..=n / h).rev() {
            let mut ratio = 1.0;
            for j in 0..h {
                ratio = (n as f64 - (k * h + j) as f64) * ratio / (n + k * h + j + 1) as f64;
            }
            probability = ratio * (1.0 - probability);
        }
        let probability = 2.0 * probability;
        return (0.0..=1.0).contains(&probability).then_some(probability);
    }
    // At (i,j), uniformly ordered paths arrive from the two predecessors with
    // weights i/(i+j), j/(i+j). Retain the crossed-boundary probability rather
    // than 1-P(inside), so small, meaningful tails do not cancel to zero.
    let (n, m) = (n.max(m), n.min(m));
    let mut row = vec![0.0; m + 1];
    for i in 0..=n {
        for j in 0..=m {
            if (i * m).abs_diff(j * n) >= numerator {
                row[j] = 1.0;
            } else if i + j > 0 {
                row[j] = (i as f64 * row[j] + if j > 0 { j as f64 * row[j - 1] } else { 0.0 })
                    / (i + j) as f64;
            }
        }
    }
    (0.0..=1.0).contains(&row[m]).then_some(row[m])
}

/// SciPy's two-sided `asymp` path uses kstwo.sf(D, round(n*m/(n+m))),
/// not the limiting Kolmogorov series with a Stephens correction.
pub(super) fn asymptotic(n: usize, m: usize, distance: f64) -> f64 {
    let effective = (n as f64 * m as f64 / (n as f64 + m as f64)).round_ties_even();
    one_sample_survival(effective as usize, distance)
}

pub(super) fn one_sample_survival(n: usize, d: f64) -> f64 {
    if d >= 1.0 {
        return 0.0;
    }
    let n_d = n as f64 * d;
    if n_d <= 0.5 {
        return 1.0;
    }
    if n_d <= 1.0 {
        let mut cdf = 1.0;
        for i in 1..=n {
            cdf *= i as f64 / n as f64 * (2.0 * n_d - 1.0);
        }
        return (1.0 - cdf).clamp(0.0, 1.0);
    }
    if n_d >= n as f64 - 1.0 {
        return (2.0 * (1.0 - d).powf(n as f64)).clamp(0.0, 1.0);
    }
    let n_d2 = n_d * d;
    let probability = if d >= 0.5 || (n <= 140 && n_d2 > 4.0) || (n > 140 && n_d2 >= 2.2) {
        if n_d2 >= 370.0 {
            0.0
        } else {
            2.0 * smirnov(n, d)
        }
    } else if n <= 140 || (n <= 100_000 && n as f64 * d.powf(1.5) <= 1.4) {
        1.0 - durbin_cdf(n, d)
    } else {
        1.0 - pelz_good_cdf(n, d)
    };
    probability.clamp(0.0, 1.0)
}

/// Exact one-sided survival, summed in log space to avoid overflowing binomials.
fn smirnov(n: usize, d: f64) -> f64 {
    let nf = n as f64;
    let mut log_binomial = 0.0;
    let mut probability = 0.0;
    for j in 0..=(nf * (1.0 - d)).floor() as usize {
        let jf = j as f64;
        if j > 0 {
            log_binomial += ((n - j + 1) as f64 / jf).ln();
        }
        let remaining = 1.0 - d - jf / nf;
        if remaining > 0.0 {
            probability += (d.ln()
                + log_binomial
                + (jf - 1.0) * (d + jf / nf).ln()
                + (nf - jf) * remaining.ln())
            .exp();
        }
    }
    probability
}

fn multiply(a: &[f64], b: &[f64], size: usize) -> Vec<f64> {
    let mut product = vec![0.0; size * size];
    for i in 0..size {
        for k in 0..size {
            let value = a[i * size + k];
            for j in 0..size {
                product[i * size + j] += value * b[k * size + j];
            }
        }
    }
    product
}

fn durbin_cdf(n: usize, d: f64) -> f64 {
    let k = (n as f64 * d).ceil() as usize;
    let h = k as f64 - n as f64 * d;
    let size = 2 * k - 1;
    let mut matrix = vec![0.0; size * size];
    let mut factorial_inverse = vec![1.0; size + 1];
    for i in 1..=size {
        factorial_inverse[i] = factorial_inverse[i - 1] / i as f64;
    }
    for i in 0..size {
        for j in 0..size.min(i + 2) {
            matrix[i * size + j] = factorial_inverse[i + 1 - j];
        }
    }
    for i in 0..size {
        let edge = (1.0 - h.powi((i + 1) as i32)) * factorial_inverse[i + 1];
        matrix[i * size] = edge;
        matrix[(size - 1) * size + size - 1 - i] = edge;
    }
    matrix[(size - 1) * size] = (1.0 + (2.0 * h - 1.0).max(0.0).powi(size as i32)
        - 2.0 * h.powi(size as i32))
        * factorial_inverse[size];
    let mut power = vec![0.0; size * size];
    for i in 0..size {
        power[i * size + i] = 1.0;
    }
    const SCALE: f64 = 3.402_823_669_209_385e38; // 2^128
    let center = (k - 1) * size + k - 1;
    let mut exponent = 0i32;
    let mut matrix_exponent = 0i32;
    let mut remaining = n;
    while remaining > 0 {
        if !remaining.is_multiple_of(2) {
            power = multiply(&power, &matrix, size);
            exponent += matrix_exponent;
        }
        remaining /= 2;
        if remaining == 0 {
            break;
        }
        matrix = multiply(&matrix, &matrix, size);
        matrix_exponent *= 2;
        if matrix[center] > SCALE {
            for value in &mut matrix {
                *value /= SCALE;
            }
            matrix_exponent += 128;
        }
    }
    let mut probability = power[center];
    for i in 1..=n {
        probability *= i as f64 / n as f64;
        if probability < 1.0 / SCALE {
            probability *= SCALE;
            exponent -= 128;
        }
    }
    probability * 2.0f64.powi(exponent)
}

fn pelz_good_cdf(n: usize, d: f64) -> f64 {
    let z = (n as f64).sqrt() * d;
    let z2 = z * z;
    let z4 = z2 * z2;
    let z6 = z4 * z2;
    let pi2 = std::f64::consts::PI.powi(2);
    let pi4 = pi2 * pi2;
    let pi6 = pi4 * pi2;
    let qlog = -pi2 / (8.0 * z2);
    if qlog < -708.0 {
        return 0.0;
    }
    let mut sums = [0.0; 4];
    let terms = (16.0 * z / std::f64::consts::PI).ceil() as usize;
    for k in (1..=terms).rev() {
        let odd2 = ((2 * k - 1) as f64).powi(2);
        let coefficients = [
            1.0,
            -z2 + pi2 / 4.0 * odd2,
            6.0 * z6
                + 2.0 * z4
                + (2.0 * z4 - 5.0 * z2) * pi2 / 4.0 * odd2
                + pi4 * (1.0 - 2.0 * z2) / 16.0 * odd2.powi(2),
            -30.0 * z6 - 90.0 * z4 * z4
                + pi2 * (135.0 * z4 - 96.0 * z6) / 4.0 * odd2
                + pi4 * (-60.0 * z2 + 212.0 * z4) / 16.0 * odd2.powi(2)
                + pi6 * (5.0 - 30.0 * z2) / 64.0 * odd2.powi(3),
        ];
        for (sum, coefficient) in sums.iter_mut().zip(coefficients) {
            *sum = *sum * (qlog * (8 * k) as f64).exp() + coefficient;
        }
    }
    let sqrt_two_pi = (2.0 * std::f64::consts::PI).sqrt();
    for (sum, denominator) in
        sums.iter_mut()
            .zip([z, 6.0 * z4, 72.0 * z.powi(7), 6480.0 * z.powi(10)])
    {
        *sum *= qlog.exp() * sqrt_two_pi / denominator;
    }
    let mut extra2 = 0.0;
    let mut extra3 = 0.0;
    for k in 1..=terms {
        let k2 = (k as f64).powi(2);
        let term = (-pi2 * k2 / (2.0 * z2)).exp() * k2;
        extra2 += term;
        extra3 += (3.0 * z2 - pi2 * k2) * term;
    }
    sums[2] -= extra2 * pi2 * sqrt_two_pi / (36.0 * z.powi(3));
    sums[3] += extra3 * pi2 * sqrt_two_pi / (216.0 * z6);
    sums.iter()
        .enumerate()
        .map(|(i, sum)| sum / (n as f64).powf(i as f64 / 2.0))
        .sum()
}
