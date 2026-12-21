// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable, IO-free statistical primitives for bounded profile trial sets.

mod ks;

/// Finite-sample summary computed with a stable one-pass update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleMoments {
    /// Number of finite samples.
    pub n: usize,
    /// Arithmetic mean, always finite.
    pub mean: f64,
    /// Sample standard deviation (`ddof = 1`), unavailable for one sample and
    /// when the accumulated squared deviation overflows on legal but extreme
    /// finite samples.
    pub sample_std: Option<f64>,
    /// Minimum finite sample.
    pub min: f64,
    /// Maximum finite sample.
    pub max: f64,
}

/// Rejected statistical input.
#[derive(Clone, Copy, Debug, thiserror::Error, Eq, PartialEq)]
pub enum StatisticsError {
    /// A confidence level was non-finite or outside the open unit interval.
    #[error("confidence level must be finite and strictly between 0 and 1")]
    InvalidConfidenceLevel,
    /// Student-t requires a positive number of degrees of freedom.
    #[error("Student-t degrees of freedom must be greater than zero")]
    InvalidDegreesOfFreedom,
    /// A KS sample included a non-finite observation.
    #[error("KS samples must contain only finite values")]
    NonFiniteKsSample,
}

/// Compute moments of the finite values in `values`, dropping non-finite input.
///
/// Every returned moment is finite. Legal but extreme finite samples
/// (`f64::MAX` followed by `-f64::MAX`) can overflow the accumulators, and the
/// overflow is reported as ABSENT, never as a plausible finite number: a
/// non-finite `mean` yields `None`, and an overflowed squared-deviation sum
/// yields `sample_std: None`. A `0.0` dispersion would be indistinguishable
/// from a genuinely constant series.
pub fn finite_sample_moments(values: impl IntoIterator<Item = f64>) -> Option<SampleMoments> {
    let mut n = 0usize;
    let mut mean = 0.0f64;
    let mut squared_deviation = 0.0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values.into_iter().filter(|value| value.is_finite()) {
        n += 1;
        let delta = value - mean;
        mean += delta / n as f64;
        squared_deviation += delta * (value - mean);
        min = min.min(value);
        max = max.max(value);
    }
    if n == 0 || !mean.is_finite() {
        return None;
    }
    // Every squared-deviation contribution is non-negative while the mean stays
    // finite, so the sum can only overflow, never go negative. An overflowed
    // sum is not a measurable variance: report it absent, never as `0.0`.
    let sample_std = (n > 1)
        .then(|| (squared_deviation / (n - 1) as f64).sqrt())
        .filter(|standard_deviation| standard_deviation.is_finite());
    Some(SampleMoments {
        n,
        mean,
        sample_std,
        min,
        max,
    })
}

/// Return the positive two-sided Student-t critical value for `confidence_level`.
pub fn student_t_critical(
    confidence_level: f64,
    degrees_of_freedom: usize,
) -> Result<f64, StatisticsError> {
    if !confidence_level.is_finite() || !(0.0..1.0).contains(&confidence_level) {
        return Err(StatisticsError::InvalidConfidenceLevel);
    }
    if degrees_of_freedom == 0 {
        return Err(StatisticsError::InvalidDegreesOfFreedom);
    }
    let probability = (1.0 + confidence_level) / 2.0;
    let mut low = 0.0;
    let mut high = 1.0;
    while student_t_cdf(high, degrees_of_freedom) < probability {
        high *= 2.0;
    }
    for _ in 0..80 {
        let midpoint = (low + high) / 2.0;
        if student_t_cdf(midpoint, degrees_of_freedom) < probability {
            low = midpoint;
        } else {
            high = midpoint;
        }
    }
    Ok((low + high) / 2.0)
}

/// Return the two-sided two-sample Kolmogorov-Smirnov p-value.
///
/// Samples smaller than two observations return `None`. Like SciPy 1.18.1's
/// `ks_2samp(method="auto")`, use the exact distribution when both sample sizes
/// are at most 10,000; otherwise use the finite-sample `kstwo` survival function.
/// Numerical failure in the exact calculation also falls back to `kstwo`.
/// The asymptotic path rounds the effective sample size ties-to-even and does
/// not apply Stephens' correction to the limiting distribution.
pub fn two_sample_ks_p_value(
    prior: &[f64],
    latest: &[f64],
) -> Result<Option<f64>, StatisticsError> {
    if prior.iter().chain(latest).any(|value| !value.is_finite()) {
        return Err(StatisticsError::NonFiniteKsSample);
    }
    if prior.len() < 2 || latest.len() < 2 {
        return Ok(None);
    }
    let mut prior = prior.to_vec();
    let mut latest = latest.to_vec();
    prior.sort_by(f64::total_cmp);
    latest.sort_by(f64::total_cmp);
    let (mut prior_index, mut latest_index) = (0usize, 0usize);
    let mut distance_numerator = 0usize;
    while prior_index < prior.len() && latest_index < latest.len() {
        let point = prior[prior_index].min(latest[latest_index]);
        while prior_index < prior.len() && prior[prior_index] <= point {
            prior_index += 1;
        }
        while latest_index < latest.len() && latest[latest_index] <= point {
            latest_index += 1;
        }
        distance_numerator = distance_numerator.max(
            prior_index
                .saturating_mul(latest.len())
                .abs_diff(latest_index.saturating_mul(prior.len())),
        );
    }
    distance_numerator = distance_numerator.max(
        prior_index
            .saturating_mul(latest.len())
            .abs_diff(latest_index.saturating_mul(prior.len())),
    );
    if distance_numerator == 0 {
        return Ok(Some(1.0));
    }
    let product = prior.len().saturating_mul(latest.len());
    if prior.len().max(latest.len()) <= 10_000
        && let Some(probability) = ks::exact(prior.len(), latest.len(), distance_numerator)
    {
        return Ok(Some(probability));
    }
    let distance = distance_numerator as f64 / product as f64;
    Ok(Some(ks::asymptotic(prior.len(), latest.len(), distance)))
}

fn student_t_cdf(value: f64, degrees_of_freedom: usize) -> f64 {
    let degrees = degrees_of_freedom as f64;
    let x = degrees / (degrees + value * value);
    let beta = regularized_incomplete_beta(x, degrees / 2.0, 0.5);
    if value >= 0.0 {
        1.0 - beta / 2.0
    } else {
        beta / 2.0
    }
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (a * x.ln() + b * (1.0 - x).ln() - log_beta(a, b)).exp() / a;
    if x < (a + 1.0) / (a + b + 2.0) {
        front * incomplete_beta_fraction(x, a, b)
    } else {
        1.0 - (b * (1.0 - x).ln() + a * x.ln() - log_beta(a, b)).exp() / b
            * incomplete_beta_fraction(1.0 - x, b, a)
    }
}

fn incomplete_beta_fraction(x: f64, a: f64, b: f64) -> f64 {
    const EPSILON: f64 = 3.0e-14;
    const MINIMUM: f64 = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < MINIMUM {
        d = MINIMUM;
    }
    d = 1.0 / d;
    let mut h = d;
    for step in 1..=200 {
        let m = step as f64;
        let m2 = 2.0 * m;
        let mut aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < MINIMUM {
            d = MINIMUM;
        }
        c = 1.0 + aa / c;
        if c.abs() < MINIMUM {
            c = MINIMUM;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < MINIMUM {
            d = MINIMUM;
        }
        c = 1.0 + aa / c;
        if c.abs() < MINIMUM {
            c = MINIMUM;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

fn log_beta(a: f64, b: f64) -> f64 {
    log_gamma(a) + log_gamma(b) - log_gamma(a + b)
}

fn log_gamma(value: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if value < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * value).sin().ln()
            - log_gamma(1.0 - value);
    }
    let shifted = value - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (shifted + index as f64);
    }
    let t = shifted + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (shifted + 0.5) * t.ln() - t + series.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle() -> serde_json::Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/statistics/scipy-1.18.1.json"
        )))
        .expect("pinned SciPy fixture")
    }

    fn sample(spec: &serde_json::Value) -> Vec<f64> {
        if let Some(values) = spec.as_array() {
            return values.iter().map(|v| v.as_f64().expect("sample")).collect();
        }
        let n = spec["n"].as_u64().expect("sample size") as usize;
        let shift = spec["shift"].as_f64().expect("shift");
        let bins = spec["bins"].as_u64().expect("bins") as f64;
        (0..n)
            .map(|i| {
                let value = i as f64 / n as f64 + shift;
                if bins == 0.0 {
                    value
                } else {
                    (value * bins).floor()
                }
            })
            .collect()
    }

    fn assert_probability(actual: f64, expected: f64, context: &str) {
        assert!(
            actual.is_finite() && (0.0..=1.0).contains(&actual),
            "{context}: {actual}"
        );
        assert!(
            (actual - expected).abs() <= 2e-9 * expected.max(1e-100),
            "{context}: native {actual:e}, SciPy {expected:e}"
        );
    }

    #[test]
    fn ks_auto_and_explicit_method_vectors_match_scipy_1_18_1() {
        let fixture = oracle();
        assert_eq!(fixture["oracle"]["scipy"], "1.18.1");
        for case in fixture["ks"].as_array().expect("KS vectors") {
            let prior = sample(&case["prior"]);
            let latest = sample(&case["latest"]);
            let name = case["name"].as_str().expect("name");
            let expected = &case["methods"];
            let actual = two_sample_ks_p_value(&prior, &latest)
                .expect("finite")
                .expect("samples");
            assert_probability(
                actual,
                expected["auto"]["p_value"].as_f64().expect("p-value"),
                name,
            );
            let distance = expected["exact"]["distance"].as_f64().expect("distance");
            let numerator = (distance * (prior.len() * latest.len()) as f64).round() as usize;
            assert_probability(
                ks::exact(prior.len(), latest.len(), numerator)
                    .unwrap_or_else(|| ks::asymptotic(prior.len(), latest.len(), distance)),
                expected["exact"]["p_value"].as_f64().expect("p-value"),
                name,
            );
            assert_probability(
                ks::asymptotic(prior.len(), latest.len(), distance),
                expected["asymp"]["p_value"].as_f64().expect("p-value"),
                name,
            );
            assert_probability(
                two_sample_ks_p_value(&latest, &prior)
                    .expect("finite")
                    .expect("samples"),
                actual,
                name,
            );
        }
    }

    #[test]
    fn kstwo_survival_matches_finite_sample_oracle_not_limiting_series() {
        for case in oracle()["kstwo_sf"].as_array().expect("kstwo vectors") {
            let n = case["n"].as_u64().expect("size") as usize;
            let distance = case["distance"].as_f64().expect("distance");
            assert_probability(
                ks::one_sample_survival(n, distance),
                case["p_value"].as_f64().expect("p-value"),
                &case.to_string(),
            );
        }
    }

    #[test]
    fn student_t_table_seam_matches_scipy() {
        for case in oracle()["student_t"].as_array().expect("t vectors") {
            let actual = student_t_critical(
                case["confidence"].as_f64().expect("confidence"),
                case["df"].as_u64().expect("df") as usize,
            )
            .expect("valid t input");
            let expected = case["value"].as_f64().expect("critical value");
            assert!(
                (actual - expected).abs() < 5e-9,
                "{case}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn moments_drop_nonfinite_values_and_use_sample_standard_deviation() {
        let moments = finite_sample_moments([f64::NAN, 1.0, 2.0, f64::INFINITY, 3.0])
            .expect("three finite samples");
        assert_eq!(moments.n, 3);
        assert_eq!(moments.mean, 2.0);
        assert_eq!(moments.sample_std, Some(1.0));
        assert_eq!((moments.min, moments.max), (1.0, 3.0));
        assert!(finite_sample_moments([f64::NAN]).is_none());
        assert_eq!(
            finite_sample_moments([2.0])
                .expect("one finite sample")
                .sample_std,
            None
        );
    }

    #[test]
    fn student_t_df_nine_and_ten_match_scipy_at_full_precision() {
        // Designated Python lock on Python >=3.12: SciPy 1.18.1 t.ppf(0.975, df).
        for (degrees_of_freedom, expected) in
            [(9, 2.262_157_162_798_205), (10, 2.228_138_851_986_274)]
        {
            let actual = student_t_critical(0.95, degrees_of_freedom).expect("valid");
            assert!(
                (actual - expected).abs() < 1e-12,
                "df={degrees_of_freedom}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn moments_report_overflowed_dispersion_as_absent() {
        // `f64::MAX` and `-f64::MAX` are both legal finite samples, so the
        // non-finite input filter keeps them, and their Welford mean and
        // squared-deviation sum overflow. Overflow must never become a measured
        // `sample_std == Some(0.0)`: that is indistinguishable from a constant
        // series and would make a maximally divergent trial set look converged.
        assert_eq!(
            finite_sample_moments([f64::MAX, -f64::MAX]).and_then(|moments| moments.sample_std),
            None,
            "an overflowed dispersion must be absent, not 0.0"
        );

        // A finite mean can still leave an overflowed squared-deviation sum.
        let overflowed = finite_sample_moments([1e200, -1e200, 0.0]).expect("finite mean");
        assert_eq!(overflowed.n, 3);
        assert!(overflowed.mean.is_finite());
        assert_eq!(
            overflowed.sample_std, None,
            "an overflowed squared deviation must be absent, not 0.0"
        );

        // A finite mean with an overflowed dispersion keeps its mean and range.
        let wide = finite_sample_moments([0.0, 1e200]).expect("finite mean");
        assert_eq!(wide.n, 2);
        assert_eq!(wide.mean, 5e199);
        assert_eq!((wide.min, wide.max), (0.0, 1e200));
        assert_eq!(wide.sample_std, None);

        // A genuinely constant series still reports zero dispersion.
        let constant = finite_sample_moments([5.0, 5.0, 5.0]).expect("three finite samples");
        assert_eq!(constant.sample_std, Some(0.0));
        // A normal series is unaffected.
        assert_eq!(
            finite_sample_moments([1.0, 2.0, 3.0])
                .expect("three finite samples")
                .sample_std,
            Some(1.0)
        );
    }

    #[test]
    fn moments_return_none_when_the_running_mean_overflows() {
        for values in [
            &[f64::MAX, -f64::MAX][..],
            &[f64::MAX, f64::MAX, -f64::MAX][..],
            &[f64::MAX, -f64::MAX, 0.0][..],
        ] {
            assert_eq!(
                finite_sample_moments(values.iter().copied()),
                None,
                "an overflowed running mean must be absent for {values:?}"
            );
        }
    }

    #[test]
    fn student_t_tables_and_nonstandard_inversion_are_stable() {
        // At df=2, F(t) = 1/2 + t/(2*sqrt(t²+2)), so the two-sided
        // critical value is c*sqrt(2/(1-c²)). Evaluated at c=0.95 with
        // 80-digit decimal arithmetic: 4.3026527297494638523... . The
        // rounded table entry 4.30265273 must not pass this check.
        assert!(
            (student_t_critical(0.95, 2).expect("valid") - 4.302_652_729_749_464).abs() < 1e-14
        );
        assert!((student_t_critical(0.95, 3).expect("valid") - 3.182_446_305).abs() < 1e-9);
        let lower = student_t_critical(0.92, 4).expect("valid");
        let upper = student_t_critical(0.96, 4).expect("valid");
        assert!(lower < upper);
        assert_eq!(
            student_t_critical(1.0, 1),
            Err(StatisticsError::InvalidConfidenceLevel)
        );
        assert_eq!(
            student_t_critical(0.95, 0),
            Err(StatisticsError::InvalidDegreesOfFreedom)
        );
    }

    fn shifted_samples(n: usize, m: usize, shift: f64) -> (Vec<f64>, Vec<f64>) {
        (
            (0..n).map(|index| (index % 100) as f64).collect(),
            (0..m).map(|index| (index % 100) as f64 + shift).collect(),
        )
    }

    #[test]
    fn ks_matches_scipy_exact_with_ties() {
        let actual = two_sample_ks_p_value(
            &[0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0],
            &[0.0, 1.0, 2.0, 2.0, 4.0, 6.0, 8.0, 13.0],
        )
        .expect("finite")
        .expect("enough samples");
        let expected = 0.947_785_547_785_547_8;
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn ks_uses_the_scipy_exact_gate_above_the_old_product_cutoff() {
        let (prior, latest) = shifted_samples(1001, 1000, 5.0);
        let actual = two_sample_ks_p_value(&prior, &latest)
            .expect("finite")
            .expect("enough samples");
        // SciPy 1.18.1 ks_2samp(method="auto") selects exact because
        // max(n, m) <= 10000 even though n*m > 1e6.
        let expected = 0.141_179_644_241_295_1;
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn exact_ks_preserves_representable_tiny_survival_above_the_old_cutoff() {
        let prior = vec![0.0; 1100];
        let latest: Vec<_> = std::iter::repeat_n(0.0, 550)
            .chain(std::iter::repeat_n(1.0, 550))
            .collect();
        let actual = two_sample_ks_p_value(&prior, &latest)
            .expect("finite")
            .expect("enough samples");
        // Reflection at the two +/-550 barriers gives the exact rational
        // 2 * (C(2200, 550) - 1) / C(2200, 1100). Evaluated with integer
        // binomials and 70-digit decimal division, not by a near-one CDF.
        let expected = 2.395_507_876_804_618e-125;
        assert!(
            actual > 0.0,
            "a representable survival tail must not collapse to zero"
        );
        assert!(
            (actual / expected - 1.0).abs() < 5e-12,
            "{actual:e} != {expected:e}"
        );
        // Sweep/controller convergence gates compare p > threshold: these
        // distinct decisions would both be false after CDF cancellation.
        assert!(actual > 1e-300);
        assert!(actual < 1e-20);
    }

    #[test]
    fn ks_matches_scipy_finite_sample_asymptotic_values() {
        for (shift, expected, tolerance) in [
            (1.0, 0.683_709_453_019_224, 1e-12),
            (5.0, 2.411_341_253_251_527_8e-11, 1e-20),
        ] {
            let (prior, latest) = shifted_samples(10001, 10000, shift);
            let actual = two_sample_ks_p_value(&prior, &latest)
                .expect("finite")
                .expect("enough samples");
            assert!(
                (actual - expected).abs() < tolerance,
                "shift {shift}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn ks_rounds_effective_sample_size_ties_to_even() {
        let prior = vec![0.0; 20301];
        let latest = [vec![1.0; 10], vec![0.0; 91]].concat();
        let actual = two_sample_ks_p_value(&prior, &latest)
            .expect("finite")
            .expect("enough samples");
        // en=100.5: SciPy rounds to 100, not 101.
        let expected = 0.262_981_056_385_637_3;
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn finite_kstwo_branch_values_match_scipy() {
        for (n, distance, expected) in [
            (2, 0.5, 0.5),
            (4, 0.5, 0.1875),
            (140, 0.05, 0.857_648_029_765_611_4),
            (5000, 0.005, 0.999_585_844_147_799_6),
        ] {
            let actual = ks::one_sample_survival(n, distance);
            assert!(
                (actual - expected).abs() < 1e-12,
                "n={n} d={distance}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn finite_kstwo_selects_survival_before_large_cdf_cutoffs() {
        // Both sides of the removed, unreachable n*x^2 >= 18 CDF branch
        // already select Smirnov survival at n*x^2 >= 2.2.
        // Twice the one-sided Smirnov sum, independently evaluated with
        // 80-digit decimal arithmetic; even the tiny tail must stay positive.
        for (distance, expected) in [
            (0.05, 0.013_012_074_781_090_338),
            (0.15, 4.164_248_022_430_765_3e-20),
        ] {
            let actual = ks::one_sample_survival(1_000, distance);
            assert_probability(actual, expected, "finite kstwo survival selection");
        }
    }

    #[test]
    fn ks_handles_identical_different_and_invalid_samples() {
        assert_eq!(
            two_sample_ks_p_value(&[1.0, 2.0], &[1.0, 2.0]).expect("finite"),
            Some(1.0)
        );
        let different = two_sample_ks_p_value(&[0.0; 8], &[1.0; 8])
            .expect("finite")
            .expect("enough samples");
        assert!(different < 0.001);
        assert_eq!(two_sample_ks_p_value(&[1.0], &[1.0, 2.0]), Ok(None));
        assert_eq!(
            two_sample_ks_p_value(&[f64::NAN, 1.0], &[1.0, 2.0]),
            Err(StatisticsError::NonFiniteKsSample)
        );
    }
}
