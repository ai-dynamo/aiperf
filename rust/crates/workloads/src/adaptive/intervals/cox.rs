// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stationary fixed-block Gamma Cox arrivals, with the latent multiplier
//! integrated out. Independent blocks have duration `interval` and intensity
//! `rate * Z`, where `Z ~ Gamma(shape, scale = 1/shape)`. A uniform initial
//! block residual makes the origin stationary.
//!
//! After `n` observed events over `t` seconds of a block, the multiplier's
//! posterior is Gamma(shape + n, rate = shape + rate*t). In units of seconds,
//! its rate parameter is `exposure = shape/rate + t`, so the predictive
//! integrated hazard over a further `s` seconds is
//! `(shape+n) * ln(1+s/exposure)`. This is not a Gamma renewal process: the
//! posterior persists until the block boundary.
//!
//! A full fresh block has constant negative-log void probability `H`.
//! Subtracting the current block's hazard and taking an exponential draw
//! modulo `H` skips a geometric number of empty blocks in constant work,
//! even when `rate * interval` is tiny. No latent Gamma variate is needed.

use aiperf_core::rng::namespace::TIMING_REQUEST_COX_INTERVAL;

use super::{
    ConfiguredRandomGenerator, IntervalError, IntervalGenerator, NsQuantizer, RandomGenerator,
    RngRoot, validate_rate, watch,
};

const GENERATOR: &str = "Cox";

/// Predictive block state and RNG for the fixed-block Gamma Cox process.
///
/// Numeric admission requires a representable positive `shape/rate`, a finite
/// maximum posterior exposure `shape/rate + interval`, and a positive finite
/// full-block hazard. These are floating-point representation constraints, not
/// traffic-rate, block-count, or duration quotas. Individual gaps beyond the
/// clock's integer range use the shared quantizer's saturating behavior.
pub(super) struct CoxProcess {
    rate: f64,
    shape: f64,
    interval: f64,
    prior_exposure: f64,
    block_hazard: f64,
    block_log_growth: f64,
    posterior_shape: f64,
    posterior_exposure: f64,
    remaining: f64,
    needs_restart: bool,
    rng: ConfiguredRandomGenerator,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
}

impl CoxProcess {
    /// Construct without sampling. The first draw initializes the stationary
    /// block residual; later successful distinct rate changes do the same
    /// lazily, preserving the RNG stream but clearing the old posterior and
    /// quantization remainder.
    pub(super) fn new(
        rate: f64,
        shape: f64,
        interval: f64,
        rng_root: RngRoot,
    ) -> Result<Self, IntervalError> {
        for (parameter, value) in [("shape", shape), ("interval", interval)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(IntervalError::InvalidProcessParameter {
                    generator: GENERATOR,
                    parameter,
                    value,
                });
            }
        }
        let (prior_exposure, block_hazard, block_log_growth) =
            Self::validated_scales(rate, shape, interval)?;
        Ok(Self {
            rate,
            shape,
            interval,
            prior_exposure,
            block_hazard,
            block_log_growth,
            posterior_shape: shape,
            posterior_exposure: prior_exposure,
            remaining: 0.0,
            needs_restart: true,
            rng: rng_root.derive_generator(TIMING_REQUEST_COX_INTERVAL),
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
        })
    }

    fn validated_scales(
        rate: f64,
        shape: f64,
        interval: f64,
    ) -> Result<(f64, f64, f64), IntervalError> {
        validate_rate(GENERATOR, rate)?;
        let prior_exposure = shape / rate;
        let (block_hazard, block_log_growth) = predictive_hazard(shape, prior_exposure, interval);
        if !prior_exposure.is_finite()
            || prior_exposure <= 0.0
            || !(prior_exposure + interval).is_finite()
            || !block_hazard.is_finite()
            || block_hazard <= 0.0
        {
            return Err(IntervalError::InvalidProcessScale {
                generator: GENERATOR,
                rate,
            });
        }
        Ok((prior_exposure, block_hazard, block_log_growth))
    }

    fn next_seconds(&mut self) -> f64 {
        if self.needs_restart {
            // Pre-origin time is unobserved, not exposure. In particular, do
            // not condition on an event-free block age of interval-remaining.
            self.remaining = self.interval * self.rng.random();
            self.posterior_shape = self.shape;
            self.posterior_exposure = self.prior_exposure;
            self.quantizer = NsQuantizer::default();
            self.needs_restart = false;
        }

        let mut hazard = self.rng.expovariate(1.0);
        let (remaining_hazard, log_growth) = predictive_hazard(
            self.posterior_shape,
            self.posterior_exposure,
            self.remaining,
        );
        if hazard < remaining_hazard || (hazard == 0.0 && self.remaining > 0.0) {
            let delay = invert_hazard(
                hazard,
                self.posterior_shape,
                self.posterior_exposure,
                self.remaining,
                remaining_hazard,
                log_growth,
            );
            self.posterior_shape += 1.0;
            self.posterior_exposure += delay;
            self.remaining = (self.remaining - delay).max(0.0);
            return delay;
        }

        let to_boundary = self.remaining;
        hazard -= remaining_hazard;
        // If H is a full block's negative-log void probability, the number
        // of empty blocks is floor(E/H). f64 remainder avoids requiring an
        // integer block count, or even a representable quotient E/H. Its
        // residual has exactly the truncated-exponential distribution needed
        // for the first event within the following productive block.
        let residual = hazard % self.block_hazard;
        let skipped = scaled_quotient(hazard - residual, self.interval, self.block_hazard);
        let delay = invert_hazard(
            residual,
            self.shape,
            self.prior_exposure,
            self.interval,
            self.block_hazard,
            self.block_log_growth,
        );
        self.posterior_shape = self.shape + 1.0;
        self.posterior_exposure = self.prior_exposure + delay;
        self.remaining = (self.interval - delay).max(0.0);
        to_boundary + skipped + delay
    }
}

impl IntervalGenerator for CoxProcess {
    fn next_interval_ns(&mut self) -> i64 {
        let seconds = self.next_seconds();
        self.quantizer.quantize(seconds)
    }

    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        // Validate every derived scale before mutating anything, notifying the
        // pacer, or discarding an old posterior. Equal rates consume no draws
        // and do not restart an established block.
        let (prior_exposure, block_hazard, block_log_growth) =
            Self::validated_scales(rate, self.shape, self.interval)?;
        if self.rate != rate {
            self.rate = rate;
            self.prior_exposure = prior_exposure;
            self.block_hazard = block_hazard;
            self.block_log_growth = block_log_growth;
            self.needs_restart = true;
            self.rate_changes.send_replace(());
        }
        Ok(())
    }

    fn rate(&self) -> f64 {
        self.rate
    }

    fn rate_changes(&self) -> Option<watch::Receiver<()>> {
        Some(self.rate_changes.subscribe())
    }
}

/// Return integrated predictive hazard and log posterior-exposure growth.
/// Log-domain fallbacks preserve products whose intermediate ratio underflows
/// or overflows although the hazard itself is representable.
fn predictive_hazard(shape: f64, exposure: f64, duration: f64) -> (f64, f64) {
    if duration == 0.0 {
        return (0.0, 0.0);
    }
    let ratio = duration / exposure;
    if ratio < f64::MIN_POSITIVE {
        // ln(1+x) = x to f64 precision here. Even a nonzero subnormal
        // ratio has already lost significant digits that a large shape
        // would amplify; reorder before multiplying, not only after zero.
        return (scaled_quotient(shape, duration, exposure), ratio);
    }
    let log_growth = if ratio.is_infinite() {
        duration.ln() - exposure.ln()
    } else {
        ratio.ln_1p()
    };
    (shape * log_growth, log_growth)
}

/// ln(expm1(x)/x), continuously extended to zero. The large-x form avoids
/// overflowing expm1 even when a conditional, in-block delay remains finite.
fn log_exprel(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if x > 50.0 {
        x + (-(-x).exp()).ln_1p() - x.ln()
    } else {
        (x.exp_m1() / x).ln()
    }
}

/// Invert a hazard already known to lie within this block. Roundoff at an
/// endpoint is contained within the block, never propagated as negative time.
fn invert_hazard(
    hazard: f64,
    shape: f64,
    exposure: f64,
    duration: f64,
    total_hazard: f64,
    log_growth: f64,
) -> f64 {
    if hazard == 0.0 {
        return 0.0;
    }
    let exponent = hazard / shape;
    if exponent < f64::MIN_POSITIVE {
        // expm1(x) = x to f64 precision. Multiplying a rounded subnormal
        // exponent by a large exposure would otherwise magnify its error.
        return scaled_quotient(hazard, exposure, shape).min(duration);
    }
    let delay = exposure * exponent.exp_m1();
    if delay.is_finite() && delay > 0.0 {
        return delay.min(duration);
    }
    // delay/duration = (E/H) * exprel(E/shape)/exprel(log_growth).
    // Unlike exposure*expm1(E/shape), this remains usable if either factor
    // overflows or underflows separately. It also covers exponent rounding
    // down to zero for an extremely large posterior shape.
    let log_delay = duration.ln() + hazard.ln() - total_hazard.ln() + log_exprel(exponent)
        - log_exprel(log_growth);
    log_delay.exp().min(duration)
}

/// value*scale/divisor without demanding a representable block count. A truly
/// overflowing final time is positive infinity, which NsQuantizer saturates.
fn scaled_quotient(value: f64, scale: f64, divisor: f64) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    let quotient = value / divisor;
    let result = quotient * scale;
    if quotient.is_normal() && result.is_finite() && result > 0.0 {
        return result;
    }
    // A subnormal quotient may be positive yet have far less precision than
    // the final scaled result. Try the other operation order before logs.
    let product = value * scale;
    let result = product / divisor;
    if product.is_normal() && result.is_finite() && result > 0.0 {
        return result;
    }
    (value.ln() + scale.ln() - divisor.ln()).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn process(rate: f64, shape: f64, interval: f64, seed: u64) -> CoxProcess {
        CoxProcess::new(rate, shape, interval, RngRoot::new(Some(seed))).unwrap()
    }

    fn assert_close(actual: f64, expected: f64, relative: f64) {
        assert!(
            (actual - expected).abs() <= relative * expected.abs(),
            "actual {actual}, expected {expected}, relative tolerance {relative}"
        );
    }

    #[test]
    fn seeded_streams_repeat_without_reusing_the_poisson_stream() {
        let mut first = process(20.0, 1.5, 0.7, 42);
        let mut repeat = process(20.0, 1.5, 0.7, 42);
        let mut other = process(20.0, 1.5, 0.7, 43);
        let first: Vec<_> = (0..2048).map(|_| first.next_interval_ns()).collect();
        let repeat: Vec<_> = (0..2048).map(|_| repeat.next_interval_ns()).collect();
        let other: Vec<_> = (0..2048).map(|_| other.next_interval_ns()).collect();
        assert_eq!(first, repeat);
        assert_ne!(first, other);
        assert!(first.iter().all(|gap| *gap >= 0));

        let root = RngRoot::new(Some(42));
        let mut cox: ConfiguredRandomGenerator = root.derive_generator(TIMING_REQUEST_COX_INTERVAL);
        let mut poisson: ConfiguredRandomGenerator =
            root.derive_generator(aiperf_core::rng::namespace::TIMING_REQUEST_POISSON_INTERVAL);
        assert_ne!(cox.random(), poisson.random());
    }

    #[test]
    fn construction_and_setters_do_not_draw_and_invalid_updates_are_atomic() {
        let root = RngRoot::new(Some(56));
        let mut generator = process(10.0, 2.0, 1.0, 56);
        let mut reference: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_COX_INTERVAL);
        assert_eq!(generator.rng.random(), reference.random());
        let mut changes = generator.rate_changes().unwrap();
        generator.set_rate(12.0).unwrap();
        generator.set_rate(10.0).unwrap();
        assert!(changes.has_changed().unwrap());
        changes.borrow_and_update();
        generator.set_rate(10.0).unwrap();
        for rate in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            assert!(generator.set_rate(rate).is_err());
        }
        assert_eq!(generator.rate(), 10.0);
        assert!(!changes.has_changed().unwrap());
        assert_eq!(generator.rng.random(), reference.random());

        let mut generator = process(10.0, 2.0, 1.0, 57);
        let mut untouched = process(10.0, 2.0, 1.0, 57);
        for _ in 0..100 {
            assert_eq!(generator.next_interval_ns(), untouched.next_interval_ns());
        }
        generator.set_rate(10.0).unwrap();
        assert!(generator.set_rate(f64::NAN).is_err());
        assert!(generator.set_rate(f64::from_bits(1)).is_err());
        for _ in 0..100 {
            assert_eq!(generator.next_interval_ns(), untouched.next_interval_ns());
        }
    }

    #[test]
    fn distinct_updates_restart_lazily_and_clear_the_quantizer() {
        let mut generator = process(10.0, 0.8, 0.4, 61);
        let mut reference = process(10.0, 0.8, 0.4, 61);
        for _ in 0..31 {
            assert_eq!(generator.next_interval_ns(), reference.next_interval_ns());
        }
        generator.quantizer.residual_secs = 0.4e-9;
        generator.set_rate(20.0).unwrap();
        generator.set_rate(10.0).unwrap();
        assert!(generator.needs_restart);
        // A direct latent restart with the same continuing RNG is the oracle
        // here: setters must not draw, reseed, or retain an old posterior.
        reference.needs_restart = true;
        reference.quantizer.residual_secs = -0.4e-9;
        for _ in 0..100 {
            assert_eq!(generator.next_interval_ns(), reference.next_interval_ns());
        }
        assert!(!generator.needs_restart);
    }

    #[test]
    fn rejects_nonpositive_nonfinite_and_unrepresentable_scales() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(CoxProcess::new(1.0, value, 1.0, RngRoot::new(Some(1))).is_err());
            assert!(CoxProcess::new(1.0, 1.0, value, RngRoot::new(Some(1))).is_err());
            assert!(CoxProcess::new(value, 1.0, 1.0, RngRoot::new(Some(1))).is_err());
        }
        assert!(CoxProcess::new(1e-300, 1e300, 1.0, RngRoot::new(Some(1))).is_err());
        assert!(CoxProcess::new(1e300, 1e-300, 1.0, RngRoot::new(Some(1))).is_err());
        assert!(CoxProcess::new(1.0, 1e308, 1e308, RngRoot::new(Some(1))).is_err());
    }

    #[test]
    fn sparse_blocks_use_one_exponential_per_arrival_not_one_draw_per_block() {
        let root = RngRoot::new(Some(71));
        let mut generator = process(1e-20, 0.7, 1.0, 71);
        let mut reference: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_COX_INTERVAL);
        reference.random();
        for _ in 0..2048 {
            let seconds = generator.next_seconds();
            assert!(seconds.is_finite() && seconds >= 0.0);
            reference.expovariate(1.0);
        }
        assert_eq!(generator.rng.random(), reference.random());
    }

    #[test]
    fn extreme_intermediates_do_not_require_a_representable_block_count() {
        assert_close(scaled_quotient(1.0, 1e-300, 1e-320), 1e20, 1e-4);
        let (hazard, growth) = predictive_hazard(1e308, 1e308, 1e-308);
        assert_close(hazard, 1e-308, 1e-12);
        assert_eq!(growth, 0.0);
        let delay = invert_hazard(hazard / 2.0, 1e308, 1e308, 1e-308, hazard, growth);
        assert_close(delay, 0.5e-308, 1e-12);
        let (hazard, growth) = predictive_hazard(1e-200, 1e-200, 1e200);
        assert!(hazard.is_finite() && hazard > 0.0);
        let delay = invert_hazard(0.9 * hazard, 1e-200, 1e-200, 1e200, hazard, growth);
        assert_close(delay, 1e160, 1e-12);

        let mut generator = process(1e-300, 1e-10, 1e-20, 73);
        for _ in 0..100 {
            assert!(generator.next_seconds().is_finite());
        }
    }

    #[test]
    fn positive_subnormal_intermediates_preserve_normal_hazards_and_delays() {
        let shape = 1e308;
        let rate = 1.0;
        let duration = 1e-15;
        let exposure = shape / rate;
        let generator = process(rate, shape, duration, 79);
        let ratio = duration / exposure;
        assert!(ratio > 0.0 && ratio < f64::MIN_POSITIVE);
        assert_close(generator.block_hazard, rate * duration, 1e-14);
        assert_close(scaled_quotient(duration, exposure, shape), duration, 1e-14);
        // This branch must not amplify the rounded positive-subnormal ratio
        // into about a 1.19% hazard error for otherwise valid finite inputs.
        let (hazard, growth) = predictive_hazard(shape, exposure, duration);
        for fraction in [0.1, 0.25, 0.5, 0.9] {
            let target = fraction * hazard;
            let exponent = target / shape;
            assert!(exponent < f64::MIN_POSITIVE);
            let delay = invert_hazard(target, shape, exposure, duration, hazard, growth);
            assert_close(delay, fraction * duration, 1e-14);
            let (round_trip, _) = predictive_hazard(shape, exposure, delay);
            assert_close(round_trip, target, 1e-14);
        }
    }

    fn void_in_segment(rate: f64, shape: f64, duration: f64) -> f64 {
        (-shape * (rate * duration / shape).ln_1p()).exp()
    }

    /// Independent phase average of conditional Poisson/Gamma void
    /// probabilities; numerical integration only concerns the uniform origin.
    fn stationary_void(rate: f64, shape: f64, interval: f64, time: f64) -> f64 {
        const STEPS: usize = 4096;
        let full_hazard = shape * (rate * interval / shape).ln_1p();
        (0..STEPS)
            .map(|index| {
                let residual = (index as f64 + 0.5) * interval / STEPS as f64;
                if time <= residual {
                    return void_in_segment(rate, shape, time);
                }
                let after = time - residual;
                let blocks = (after / interval).floor();
                let tail = after - blocks * interval;
                void_in_segment(rate, shape, residual)
                    * (-blocks * full_hazard).exp()
                    * void_in_segment(rate, shape, tail)
            })
            .sum::<f64>()
            / STEPS as f64
    }

    #[test]
    fn stationary_startup_matches_phase_averaged_predictive_void_probabilities() {
        const SAMPLES: usize = 40_000;
        let times = [0.25, 1.0, 2.5];
        for shape in [0.5, 1.0, 3.0] {
            let mut generator = process(3.0, shape, 1.0, 83);
            let mut empty = [0_usize; 3];
            for _ in 0..SAMPLES {
                generator.needs_restart = true;
                let first = generator.next_seconds();
                for (count, time) in empty.iter_mut().zip(times) {
                    *count += usize::from(first > time);
                }
            }
            for (count, time) in empty.into_iter().zip(times) {
                let expected = stationary_void(3.0, shape, 1.0, time);
                let actual = count as f64 / SAMPLES as f64;
                let standard_error = (expected * (1.0 - expected) / SAMPLES as f64).sqrt();
                assert!(
                    (actual - expected).abs() < 6.0 * standard_error + 0.001,
                    "shape {shape}, t {time}: empirical void {actual}, analytic {expected}"
                );
            }
        }
    }

    #[test]
    fn fixed_window_counts_match_analytic_variance_and_adjacent_covariance() {
        const PAIRS: usize = 30_000;
        let rate = 8.0;
        let shape = 2.0;
        let interval = 1.0;
        let mut generator = process(rate, shape, interval, 97);
        // Re-randomize the origin for each independent pair. Binning one
        // trajectory at exactly the block period preserves its single latent
        // phase: its conditional variance/covariance are not the phase-averaged
        // stationary ensemble moments checked here.
        let mut counts = vec![[0.0_f64; 2]; PAIRS];
        for pair in &mut counts {
            generator.needs_restart = true;
            let mut time = generator.next_seconds();
            while time < 2.0 * interval {
                pair[(time / interval).floor() as usize] += 1.0;
                time += generator.next_seconds();
            }
        }
        let mean = counts.iter().flatten().sum::<f64>() / (2 * PAIRS) as f64;
        let variance = counts
            .iter()
            .flatten()
            .map(|count| (count - mean).powi(2))
            .sum::<f64>()
            / (2 * PAIRS) as f64;
        let covariance = counts
            .iter()
            .map(|pair| (pair[0] - mean) * (pair[1] - mean))
            .sum::<f64>()
            / PAIRS as f64;
        // Stationary intensity covariance is r^2/k * (1-|lag|/d)+.
        // Integrating it over one d-wide window and two adjacent windows gives
        // these finite-window targets, not the long-window Fano limit.
        let mass = rate * interval;
        assert_close(mean, mass, 0.03);
        assert_close(variance, mass + (2.0 / 3.0) * mass * mass / shape, 0.10);
        assert_close(covariance, mass * mass / (6.0 * shape), 0.25);
    }

    #[test]
    fn interval_quantization_carries_remainders_from_the_same_raw_process() {
        let mut quantized = process(1234.0, 0.8, 0.3, 101);
        let mut raw = process(1234.0, 0.8, 0.3, 101);
        let mut reference_quantizer = NsQuantizer::default();
        for _ in 0..20_000 {
            let seconds = raw.next_seconds();
            assert_eq!(
                quantized.next_interval_ns(),
                reference_quantizer.quantize(seconds)
            );
        }
    }
}
