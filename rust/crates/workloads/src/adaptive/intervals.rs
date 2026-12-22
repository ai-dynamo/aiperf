// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inter-arrival interval generators.
//!
//! Each generator yields successive inter-arrival intervals in **integer
//! nanoseconds** (the `Clock`'s native unit). Jittered generators draw from a
//! stream derived off the run's [`RngRoot`] under the oracle's per-distribution
//! label (`timing.request.poisson_interval` / `timing.request.gamma_interval`),
//! so a seeded run is bit-reproducible and every
//! phase restarts the same sequence; a seedless root draws fresh entropy.
//!
//! The oracle returns float seconds and its pacer accumulates them directly
//! (`target += interval` in the oracle's request-rate strategy at ai-dynamo/aiperf @ 62510dc2b). Rounding each interval to whole nanoseconds
//! independently would let that quantization error random-walk across a
//! Poisson/Gamma schedule and accumulate linearly across a Constant one, whose
//! period is rarely a whole number of nanoseconds. Each generator therefore
//! carries its sub-nanosecond remainder forward (`NsQuantizer`), so the
//! cumulative emitted nanoseconds follow `round(sum of exact intervals)` to
//! within the residual's own floating-point error — about half a nanosecond in
//! the covered runs — instead of drifting.
//!
//! That is not bit-identical to the oracle's accumulated value: the oracle's
//! `+=` is itself a naive f64 sum whose error grows with run length (measured
//! +0.398ns after 10,000 Constant draws at 3 rps and -43.6ns after 100,000), so
//! the two schedules diverge by the oracle's own error. Native stays on the
//! exact grid while the oracle drifts off it.
//!
//! `rate` is the average requests/second; actual intervals
//! vary except for [`Constant`] (deterministic) and [`ConcurrencyBurst`] (always 0,
//! throughput bounded by concurrency, not rate).
//!
//! The pacer converts a `next_interval_ns()` into an absolute target time and
//! `clock.sleep`s to it — identical code on real and virtual clocks.

use std::error::Error;
use std::fmt::{Display, Formatter};

use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::rng::namespace::{TIMING_REQUEST_GAMMA_INTERVAL, TIMING_REQUEST_POISSON_INTERVAL};
use aiperf_core::rng::{ConfiguredRandomGenerator, RandomGenerator, RngRoot};
use tokio::sync::watch;

mod clustered;
mod cox;

/// Nanoseconds per second, as `f64`, for the seconds→nanoseconds conversions
/// below.
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// Convert a non-negative interval in seconds to integer nanoseconds with
/// ties-away-from-zero rounding. NaN and non-positive inputs clamp to 0;
/// positive overflow saturates at `i64::MAX` instead of becoming zero delay.
#[inline]
pub fn secs_to_ns(secs: f64) -> i64 {
    if secs.is_nan() || secs <= 0.0 {
        return 0;
    }
    (secs * NANOS_PER_SECOND).round() as i64
}

/// Quantizes successive float-second intervals to integer nanoseconds while
/// carrying the sub-nanosecond remainder forward.
///
/// The emitted nanoseconds telescope to `round(sum of exact intervals)` up to
/// the residual's own floating-point error, so a cumulative schedule does not
/// drift. A one-shot conversion of a single interval should use [`secs_to_ns`]
/// directly.
///
/// A draw that is consumed but not emitted (a rate-update replacement draw in
/// `request_rate.rs`) still advances the residual, so the next emitted interval
/// carries its sub-nanosecond fraction. The oracle restarts from
/// `now + interval` on those paths instead; the difference is at most one
/// nanosecond per discard and is accepted.
#[derive(Clone, Copy, Debug, Default)]
struct NsQuantizer {
    /// Remainder in seconds. About half a nanosecond in magnitude after a
    /// finite draw; the f64 rounding of `ns / 1e9` can push it slightly past a
    /// half.
    residual_secs: f64,
}

impl NsQuantizer {
    /// Quantize the next interval. Non-positive or NaN draws contribute no
    /// delay and leave the carried remainder untouched.
    fn quantize(&mut self, secs: f64) -> i64 {
        if secs.is_nan() || secs <= 0.0 {
            return 0;
        }
        let exact = self.residual_secs + secs;
        // A residual slightly past a half nanosecond (see the field doc) plus a
        // tiny draw can round to -1. An interval is never negative, so clamp;
        // the residual then carries the tiny deficit instead of moving the
        // target backwards.
        let ns = secs_to_ns(exact).max(0);
        if ns == i64::MAX {
            // Saturated: an infinite or overflowing remainder would poison
            // every later draw, so drop it.
            self.residual_secs = 0.0;
            return ns;
        }
        self.residual_secs = exact - ns as f64 / NANOS_PER_SECOND;
        ns
    }
}

/// Invalid interval-generator configuration or rate update.
#[derive(Clone, Debug, PartialEq)]
pub enum IntervalError {
    /// A rate-controlled arrival pattern was constructed without a rate.
    MissingRate(ArrivalPattern),
    /// A generator received a rate outside the positive finite range.
    InvalidRate { generator: &'static str, rate: f64 },
    /// Gamma shape must be positive and finite.
    InvalidSmoothness(f64),
    /// The derived Gamma scale cannot be sampled safely.
    InvalidGammaScale { rate: f64, smoothness: f64 },
    /// A clustered-process parameter is outside its supported numeric domain.
    InvalidProcessParameter {
        /// Arrival family receiving the parameter.
        generator: &'static str,
        /// Invalid parameter name.
        parameter: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// Derived process scales are not representable as positive finite values.
    InvalidProcessScale {
        /// Arrival family receiving the rate.
        generator: &'static str,
        /// Supplied mean rate.
        rate: f64,
    },
}

impl Display for IntervalError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingRate(pattern) => write!(f, "{pattern:?} arrival requires a rate"),
            Self::InvalidRate { generator, rate } => {
                write!(
                    f,
                    "{generator} rate must be positive and finite, got {rate}"
                )
            }
            Self::InvalidSmoothness(value) => {
                write!(
                    f,
                    "Gamma smoothness must be positive and finite, got {value}"
                )
            }
            Self::InvalidGammaScale { rate, smoothness } => write!(
                f,
                "Gamma rate {rate} and smoothness {smoothness} yield an invalid scale"
            ),
            Self::InvalidProcessParameter {
                generator,
                parameter,
                value,
            } => write!(
                f,
                "{generator} {parameter} is outside its supported finite domain, got {value}"
            ),
            Self::InvalidProcessScale { generator, rate } => write!(
                f,
                "{generator} rate {rate} and process parameters yield an unrepresentable scale"
            ),
        }
    }
}

impl Error for IntervalError {}

fn validate_rate(generator: &'static str, rate: f64) -> Result<(), IntervalError> {
    if !rate.is_finite() || rate <= 0.0 {
        return Err(IntervalError::InvalidRate { generator, rate });
    }
    Ok(())
}

/// Produces successive inter-arrival intervals in nanoseconds. Successful,
/// distinct rate updates notify pacers so they can retarget a pending arrival.
pub trait IntervalGenerator {
    /// Next inter-arrival interval in nanoseconds (`>= 0`).
    fn next_interval_ns(&mut self) -> i64;
    /// Update the average request rate (requests/second). No-op for burst.
    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError>;
    /// Current average request rate (0.0 for burst).
    fn rate(&self) -> f64;
    /// Subscribe to successful distinct rate updates. The watch revision retains
    /// unseen changes, including a coalesced return to the original rate. Prior
    /// updates are already reflected in the current rate at subscription.
    /// Rate-controlled generators return `Some`; burst generators return `None`.
    fn rate_changes(&self) -> Option<watch::Receiver<()>>;
    /// Whether this generator's pacing is governed by a rate at all. `false`
    /// for zero-delay burst generators, where throughput is bounded by the
    /// concurrency limit and `set_rate`/`rate` are structurally no-ops.
    fn supports_rate_control(&self) -> bool {
        true
    }
}

/// Poisson process: exponential inter-arrival times with mean `1/rate`.
pub struct Poisson {
    rate: f64,
    rng: ConfiguredRandomGenerator,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
}

impl Poisson {
    /// Reject non-positive or non-finite rates. Draws from `rng_root`'s
    /// `timing.request.poisson_interval` stream.
    pub fn new(rate: f64, rng_root: RngRoot) -> Result<Self, IntervalError> {
        validate_rate("Poisson", rate)?;
        Ok(Self {
            rate,
            rng: rng_root.derive_generator(TIMING_REQUEST_POISSON_INTERVAL),
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
        })
    }
}

impl IntervalGenerator for Poisson {
    fn next_interval_ns(&mut self) -> i64 {
        // Exp(λ) has mean 1/λ; λ = rate, so mean interval = 1/rate seconds.
        self.quantizer.quantize(self.rng.expovariate(self.rate))
    }
    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        validate_rate("Poisson", rate)?;
        if self.rate != rate {
            self.rate = rate;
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

/// Gamma inter-arrivals: generalizes Poisson with a smoothness (shape) knob while
/// holding the mean at `1/rate`.
pub struct GammaProcess {
    rate: f64,
    smoothness: f64,
    // Cached scale parameter (shape = smoothness), recomputed only on set_rate.
    // `RustRandomGenerator::gammavariate` reconstructs the Marsaglia-Tsang constants
    // internally per draw; caching the scale keeps the arithmetic off this hot
    // path, and arrival sampling is once-per-request so the rebuild is not a
    // measured bottleneck.
    scale: f64,
    rng: ConfiguredRandomGenerator,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
}

impl GammaProcess {
    /// Reject non-positive or non-finite rate and smoothness; `smoothness = 1` == Poisson.
    /// Draws from `rng_root`'s `timing.request.gamma_interval` stream.
    pub fn new(rate: f64, smoothness: f64, rng_root: RngRoot) -> Result<Self, IntervalError> {
        validate_rate("Gamma", rate)?;
        if !smoothness.is_finite() || smoothness <= 0.0 {
            return Err(IntervalError::InvalidSmoothness(smoothness));
        }
        let scale = Self::validated_scale(rate, smoothness)?;
        Ok(Self {
            rate,
            smoothness,
            scale,
            rng: rng_root.derive_generator(TIMING_REQUEST_GAMMA_INTERVAL),
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
        })
    }

    /// scale = 1/(rate*smoothness) so mean = shape*scale = 1/rate.
    fn validated_scale(rate: f64, smoothness: f64) -> Result<f64, IntervalError> {
        let scale = 1.0 / (rate * smoothness);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(IntervalError::InvalidGammaScale { rate, smoothness });
        }
        Ok(scale)
    }
}

impl IntervalGenerator for GammaProcess {
    #[expect(
        clippy::expect_used,
        reason = "invariant: construction and set_rate validate shape and scale > 0, the only gammavariate error"
    )]
    fn next_interval_ns(&mut self) -> i64 {
        self.quantizer.quantize(
            self.rng
                .gammavariate(self.smoothness, self.scale)
                .expect("shape and scale > 0 checked at construction/set_rate"),
        )
    }
    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        validate_rate("Gamma", rate)?;
        let scale = Self::validated_scale(rate, self.smoothness)?;
        if self.rate != rate {
            self.rate = rate;
            self.scale = scale;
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

/// Constant inter-arrivals: fixed period `1/rate`, evenly spaced.
///
/// The period is kept in seconds and quantized per draw, so a period that is
/// not a whole number of nanoseconds (for example `1/3 s`) alternates between
/// the two nearest integer nanoseconds and the cumulative grid stays on the
/// oracle's float period instead of drifting by a fraction of a nanosecond per
/// request.
///
/// Only this generator keeps the exact grid. The distributed
/// `PhasePacer::Fixed` still rounds the period once, so a controller-paced and
/// a locally paced run of the same non-integral-period config diverge linearly (about 3.3 µs after 10k fires at 3 rps). That
/// retained divergence is accepted, not an oversight.
pub struct Constant {
    rate: f64,
    period_secs: f64,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
}

impl Constant {
    /// Reject non-positive or non-finite rates.
    pub fn new(rate: f64) -> Result<Self, IntervalError> {
        validate_rate("Constant", rate)?;
        Ok(Self {
            rate,
            period_secs: 1.0 / rate,
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
        })
    }
}

impl IntervalGenerator for Constant {
    fn next_interval_ns(&mut self) -> i64 {
        self.quantizer.quantize(self.period_secs)
    }
    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        validate_rate("Constant", rate)?;
        if self.rate != rate {
            self.rate = rate;
            self.period_secs = 1.0 / rate;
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

/// Zero-delay burst: throughput is governed by the concurrency limit, not a rate.
pub struct ConcurrencyBurst;

impl IntervalGenerator for ConcurrencyBurst {
    fn next_interval_ns(&mut self) -> i64 {
        0
    }
    fn set_rate(&mut self, _rate: f64) -> Result<(), IntervalError> {
        Ok(())
    }
    fn rate(&self) -> f64 {
        0.0
    }
    fn rate_changes(&self) -> Option<watch::Receiver<()>> {
        None
    }
    fn supports_rate_control(&self) -> bool {
        false
    }
}

/// Build the interval generator for `pattern`. `rate` is required for every
/// pattern except [`ArrivalPattern::ConcurrencyBurst`]; `smoothness` defaults to
/// `1.0` (Poisson-equivalent) for [`ArrivalPattern::Gamma`] when `None`.
/// Invalid or missing required values return an error without constructing a generator.
/// Jittered patterns derive their stream from `rng_root` (see the module docs).
pub fn make_interval_generator(
    pattern: ArrivalPattern,
    rate: Option<f64>,
    smoothness: Option<f64>,
    rng_root: RngRoot,
) -> Result<Box<dyn IntervalGenerator>, IntervalError> {
    let required_rate = || rate.ok_or(IntervalError::MissingRate(pattern));
    Ok(match pattern {
        ArrivalPattern::ConcurrencyBurst => Box::new(ConcurrencyBurst),
        ArrivalPattern::Constant => Box::new(Constant::new(required_rate()?)?),
        ArrivalPattern::Poisson => Box::new(Poisson::new(required_rate()?, rng_root)?),
        ArrivalPattern::Gamma => Box::new(GammaProcess::new(
            required_rate()?,
            smoothness.unwrap_or(1.0),
            rng_root,
        )?),
        ArrivalPattern::NeymanScott {
            cluster_size,
            cluster_span,
        } => Box::new(clustered::NeymanScott::new(
            required_rate()?,
            cluster_size,
            cluster_span,
            rng_root,
        )?),
        ArrivalPattern::BartlettLewis {
            cluster_size,
            cluster_span,
        } => Box::new(clustered::BartlettLewis::new(
            required_rate()?,
            cluster_size,
            cluster_span,
            rng_root,
        )?),
        ArrivalPattern::Cox {
            intensity_shape,
            intensity_interval,
        } => Box::new(cox::CoxProcess::new(
            required_rate()?,
            intensity_shape,
            intensity_interval,
            rng_root,
        )?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Under the Python-compatible RNG backend the jittered streams are the
    /// oracle's own: `random.Random(sha256(f"{root}:timing.request.<dist>_interval"))`
    /// drawing `expovariate(rate)` / `gammavariate(smoothness, 1/(rate*smoothness))`.
    /// The oracle returns float seconds; the pinned integers are the carried
    /// quantization of those floats (see
    /// `cumulative_schedule_tracks_the_oracle_float_timeline_without_drift`).
    ///
    /// Oracle floats at root seed 42, `rate = 20`:
    /// - poisson: `[0.03657930566094416, 0.017888037435803382,
    ///   0.023438120606428154, 0.029503878608258715, 0.010284047200110715]`
    /// - gamma(smoothness 2.5): `[0.05949660841344279, 0.09874944708793891,
    ///   0.033389198075598044, 0.03380864197625144, 0.020505421803931535]`
    #[test]
    fn python_backend_streams_match_the_oracle_labels_and_distributions() {
        if aiperf_core::rng::configured_runtime_rng_backend()
            != aiperf_core::rng::RuntimeRngBackend::Python
        {
            return;
        }
        let root = RngRoot::new(Some(42));
        let mut poisson =
            make_interval_generator(ArrivalPattern::Poisson, Some(20.0), None, root).unwrap();
        let drawn: Vec<i64> = (0..5).map(|_| poisson.next_interval_ns()).collect();
        assert_eq!(drawn, [36579306, 17888037, 23438121, 29503878, 10284048]);
        let mut gamma =
            make_interval_generator(ArrivalPattern::Gamma, Some(20.0), Some(2.5), root).unwrap();
        let drawn: Vec<i64> = (0..5).map(|_| gamma.next_interval_ns()).collect();
        assert_eq!(drawn, [59496608, 98749448, 33389198, 33808642, 20505421]);
    }

    /// Compensated (Neumaier) summation, so the reference total is the exact
    /// sum of the draws rather than a second f64 accumulation with its own
    /// drift.
    fn exact_sum(values: impl IntoIterator<Item = f64>) -> f64 {
        let mut sum = 0.0;
        let mut compensation = 0.0;
        for value in values {
            let t = sum + value;
            compensation += if sum.abs() >= value.abs() {
                (sum - t) + value
            } else {
                (value - t) + sum
            };
            sum = t;
        }
        sum + compensation
    }

    /// The oracle's pacer accumulates float seconds (`target += interval` in
    /// its request-rate strategy at ai-dynamo/aiperf @ 62510dc2b). Rounding each interval to nanoseconds independently
    /// lets that sub-nanosecond quantization error random-walk across a
    /// Poisson/Gamma schedule and accumulate linearly across a Constant one,
    /// whose period is rarely a whole number of nanoseconds. Carrying the
    /// remainder forward keeps the cumulative emitted nanoseconds on the exact
    /// sum of the oracle's draws, within the residual's own floating-point
    /// error.
    ///
    /// The oracle's own repeated `+=` accumulation is not exact either, and its
    /// error grows with run length: over these runs it lands +0.398ns /
    /// -0.169ns from the exact sum for Constant at 3 / 7 rps and under 0.001ns
    /// for Poisson and Gamma, so the carried schedule is within 1ns of the
    /// oracle's accumulated value here. Over 100,000 Constant draws at 3 rps
    /// the oracle's own error reaches -43.6ns, so no run-length-independent
    /// bound against the oracle's accumulated value exists; the bound this test
    /// asserts is against the exact sum.
    ///
    /// Measured without the carry: -118ns after 60_000 Poisson draws at
    /// 1000 rps, +61ns after 6_000 Poisson draws at 100 rps, and -3333ns /
    /// +1429ns after 10_000 Constant draws at 3 / 7 rps. The Poisson and
    /// Constant cases below assert both sides of that: the carried schedule
    /// stays inside the bound and independent per-draw rounding does not.
    #[test]
    fn cumulative_schedule_tracks_the_oracle_float_timeline_without_drift() {
        /// Half a nanosecond, plus slack for the f64 arithmetic itself.
        const TOLERANCE_NS: f64 = 0.5 + 1e-3;

        fn drift_ns(exact_secs: f64, emitted_ns: i64) -> f64 {
            emitted_ns as f64 - (exact_secs * NANOS_PER_SECOND).round()
        }

        // Poisson: 60_000 draws at 1000 rps is a 60-second run.
        let root = RngRoot::new(Some(42));
        let mut oracle: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_POISSON_INTERVAL);
        let draws: Vec<f64> = (0..60_000).map(|_| oracle.expovariate(1000.0)).collect();
        let mut generator = Poisson::new(1000.0, root).unwrap();
        let carried_ns: i64 = draws.iter().map(|_| generator.next_interval_ns()).sum();
        let per_draw_ns: i64 = draws.iter().map(|draw| secs_to_ns(*draw)).sum();
        let exact = exact_sum(draws.iter().copied());
        let carried = drift_ns(exact, carried_ns);
        let per_draw = drift_ns(exact, per_draw_ns);
        assert!(
            carried.abs() <= TOLERANCE_NS,
            "poisson cumulative drift {carried} ns exceeds {TOLERANCE_NS} ns"
        );
        // This negative control is pinned to the oracle's stream. Another
        // backend's rounding errors can cancel (Rust seed 42 has zero net
        // drift); the carried-schedule invariant above applies to both.
        if aiperf_core::rng::configured_runtime_rng_backend()
            == aiperf_core::rng::RuntimeRngBackend::Python
        {
            assert!(
                per_draw.abs() > TOLERANCE_NS,
                "independent per-draw rounding was expected to drift, got {per_draw} ns"
            );
        }

        // Gamma: the same run length with a bursty shape.
        let root = RngRoot::new(Some(42));
        let mut oracle: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_GAMMA_INTERVAL);
        let draws: Vec<f64> = (0..60_000)
            .map(|_| {
                oracle
                    .gammavariate(2.5, 1.0 / (1000.0 * 2.5))
                    .expect("valid shape and scale")
            })
            .collect();
        let mut generator = GammaProcess::new(1000.0, 2.5, root).unwrap();
        let emitted_ns: i64 = draws.iter().map(|_| generator.next_interval_ns()).sum();
        let drift = drift_ns(exact_sum(draws.iter().copied()), emitted_ns);
        assert!(
            drift.abs() <= TOLERANCE_NS,
            "gamma cumulative drift {drift} ns exceeds {TOLERANCE_NS} ns"
        );

        // Constant: a period that is not a whole number of nanoseconds, where
        // independent rounding drifts linearly rather than as a random walk.
        for (rate, draws) in [(3.0, 10_000), (7.0, 10_000)] {
            let mut generator = Constant::new(rate).unwrap();
            let carried_ns: i64 = (0..draws).map(|_| generator.next_interval_ns()).sum();
            let per_draw_ns: i64 = (0..draws).map(|_| secs_to_ns(1.0 / rate)).sum();
            let exact = exact_sum(std::iter::repeat_n(1.0 / rate, draws));
            let carried = drift_ns(exact, carried_ns);
            let per_draw = drift_ns(exact, per_draw_ns);
            assert!(
                carried.abs() <= TOLERANCE_NS,
                "constant rate {rate} cumulative drift {carried} ns exceeds {TOLERANCE_NS} ns"
            );
            assert!(
                per_draw.abs() > TOLERANCE_NS,
                "constant rate {rate} independent per-draw rounding was expected to drift, got {per_draw} ns"
            );
        }
    }

    /// Every backend derives the stream under the per-distribution oracle
    /// label, never a phase-indexed one, so every phase restarts it.
    #[test]
    fn jittered_generators_derive_the_oracle_label_from_the_root() {
        let root = RngRoot::new(Some(42));
        let mut expected: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_POISSON_INTERVAL);
        let mut poisson = Poisson::new(20.0, root).unwrap();
        let mut expected_secs = 0.0;
        let mut emitted_ns = 0i64;
        for _ in 0..4 {
            expected_secs += expected.expovariate(20.0);
            emitted_ns += poisson.next_interval_ns();
        }
        assert_eq!(emitted_ns, secs_to_ns(expected_secs));
        let mut expected: ConfiguredRandomGenerator =
            root.derive_generator(TIMING_REQUEST_GAMMA_INTERVAL);
        let mut gamma = GammaProcess::new(20.0, 2.0, root).unwrap();
        let mut expected_secs = 0.0;
        let mut emitted_ns = 0i64;
        for _ in 0..4 {
            expected_secs += expected.gammavariate(2.0, 1.0 / 40.0).unwrap();
            emitted_ns += gamma.next_interval_ns();
        }
        assert_eq!(emitted_ns, secs_to_ns(expected_secs));
    }

    /// Fork-seam premise: a rate-controlled generator's future stream is
    /// fully determined by its construction seed and current rate/shape
    /// only before the first draw. A pre-draw fork therefore reproduces the
    /// original exactly, and a synchronized retune keeps replicas identical;
    /// construction after draws have been consumed starts at stream position
    /// zero and does not resync. This guards the pre-draw-only fork rule: if
    /// the stream ever gains hidden construction-time state or `set_rate`
    /// begins consuming draws, this pin fails.
    #[test]
    fn pre_draw_construction_reproduces_the_stream_post_draw_construction_does_not() {
        for pattern in [ArrivalPattern::Poisson, ArrivalPattern::Gamma] {
            let build = || {
                make_interval_generator(pattern, Some(10.0), Some(2.0), RngRoot::new(Some(7)))
                    .unwrap()
            };
            // Pre-draw fork: identical construction reproduces the stream.
            let mut original = build();
            let mut fork = build();
            let original_stream: Vec<i64> = (0..8).map(|_| original.next_interval_ns()).collect();
            let fork_stream: Vec<i64> = (0..8).map(|_| fork.next_interval_ns()).collect();
            assert_eq!(original_stream, fork_stream);
            // A synchronized retune keeps replicas identical: the post-retune
            // stream remains a function of (seed, draw count, current
            // rate/shape) alone.
            let mut retuned_a = build();
            let mut retuned_b = build();
            for _ in 0..3 {
                retuned_a.next_interval_ns();
                retuned_b.next_interval_ns();
            }
            retuned_a.set_rate(25.0).unwrap();
            retuned_b.set_rate(25.0).unwrap();
            let post_a: Vec<i64> = (0..4).map(|_| retuned_a.next_interval_ns()).collect();
            let post_b: Vec<i64> = (0..4).map(|_| retuned_b.next_interval_ns()).collect();
            assert_eq!(post_a, post_b);
            // A pre-draw rate update must not consume stream draws: a
            // generator constructed at the initial rate and updated BEFORE
            // its first draw produces the same stream as one constructed
            // directly at the new rate. A draw-consuming `set_rate` would
            // shift the updated replica off the fresh construction's stream
            // head and fail this check — the fork seam's "fork before any
            // draw using current rate/shape and construction seed" rule
            // depends on it.
            let mut retuned_early = build();
            retuned_early.set_rate(25.0).unwrap();
            let mut direct =
                make_interval_generator(pattern, Some(25.0), Some(2.0), RngRoot::new(Some(7)))
                    .unwrap();
            let early_stream: Vec<i64> = (0..4).map(|_| retuned_early.next_interval_ns()).collect();
            let direct_stream: Vec<i64> = (0..4).map(|_| direct.next_interval_ns()).collect();
            assert_eq!(
                early_stream, direct_stream,
                "a pre-draw retune must leave the stream at its head"
            );
            // Post-draw construction does not resync: a fresh generator at the
            // same rate restarts at the stream head, not at the consumed draw
            // count, so an after-the-fact fork would replay already-consumed
            // intervals.
            let mut late = build();
            let late_stream: Vec<i64> = (0..4).map(|_| late.next_interval_ns()).collect();
            assert_eq!(late_stream, original_stream[..4]);
            assert_ne!(late_stream, original_stream[3..7]);
        }
    }

    fn mean_ns(g: &mut dyn IntervalGenerator, n: usize) -> f64 {
        let sum: i128 = (0..n).map(|_| g.next_interval_ns() as i128).sum();
        sum as f64 / n as f64
    }

    #[test]
    fn rate_changes_retain_distinct_updates_but_ignore_equal_and_invalid_rates() {
        for pattern in [
            ArrivalPattern::Poisson,
            ArrivalPattern::Gamma,
            ArrivalPattern::Constant,
        ] {
            let mut generator =
                make_interval_generator(pattern, Some(10.0), None, RngRoot::new(Some(7))).unwrap();
            let mut changes = generator.rate_changes().unwrap();
            assert!(!changes.has_changed().unwrap());
            generator.set_rate(10.0).unwrap();
            assert!(!changes.has_changed().unwrap());
            generator.set_rate(20.0).unwrap();
            assert!(changes.has_changed().unwrap());
            drop(changes.borrow_and_update());
            for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                assert!(generator.set_rate(rate).is_err());
                assert_eq!(generator.rate(), 20.0);
                assert!(!changes.has_changed().unwrap());
            }
            generator.set_rate(10.0).unwrap();
            generator.set_rate(20.0).unwrap();
            assert_eq!(generator.rate(), 20.0);
            assert!(
                changes.has_changed().unwrap(),
                "coalesced return must retain its revision"
            );
        }
    }

    #[test]
    fn rate_changes_subscription_starts_at_the_current_rate() {
        let mut generator = Constant::new(10.0).unwrap();
        generator.set_rate(20.0).unwrap();
        let changes = generator.rate_changes().unwrap();
        assert!(!changes.has_changed().unwrap());
        assert_eq!(generator.next_interval_ns(), 50_000_000);
        generator.set_rate(10.0).unwrap();
        assert!(changes.has_changed().unwrap());
    }

    #[test]
    fn rate_changes_gamma_invalid_scale_keeps_state_and_revision() {
        let mut generator = GammaProcess::new(10.0, 2.0, RngRoot::new(Some(7))).unwrap();
        let mut reference = GammaProcess::new(10.0, 2.0, RngRoot::new(Some(7))).unwrap();
        let changes = generator.rate_changes().unwrap();
        assert!(matches!(
            generator.set_rate(f64::MAX),
            Err(IntervalError::InvalidGammaScale { .. })
        ));
        assert_eq!(generator.rate(), 10.0);
        assert!(!changes.has_changed().unwrap());
        assert_eq!(generator.next_interval_ns(), reference.next_interval_ns());
    }

    #[test]
    fn rate_changes_burst_has_no_rate_signal() {
        let mut generator = ConcurrencyBurst;
        assert!(generator.rate_changes().is_none());
        generator.set_rate(f64::NAN).unwrap();
        assert_eq!(generator.next_interval_ns(), 0);
        assert!(!generator.supports_rate_control());
    }

    #[test]
    fn constant_is_fixed_period() {
        let mut g = Constant::new(4.0).unwrap(); // 4 rps -> 250ms -> 250_000_000 ns
        assert_eq!(g.next_interval_ns(), 250_000_000);
        assert_eq!(g.next_interval_ns(), 250_000_000);
        g.set_rate(1000.0).unwrap(); // 1ms
        assert_eq!(g.next_interval_ns(), 1_000_000);
    }

    #[test]
    fn burst_is_always_zero_and_rate_is_a_noop() {
        let mut g = ConcurrencyBurst;
        assert_eq!(g.next_interval_ns(), 0);
        g.set_rate(999.0).unwrap();
        assert_eq!(g.next_interval_ns(), 0);
        assert_eq!(g.rate(), 0.0);
    }

    #[test]
    fn poisson_mean_approximates_inverse_rate() {
        // rate=100 rps -> mean interval 10ms = 10_000_000 ns. Law of large numbers.
        let mut g = Poisson::new(100.0, RngRoot::new(Some(42))).unwrap();
        let mean = mean_ns(&mut g, 200_000);
        let expected = 10_000_000.0;
        assert!(
            (mean - expected).abs() / expected < 0.02,
            "poisson mean {mean} not within 2% of {expected}"
        );
    }

    #[test]
    fn gamma_mean_approximates_inverse_rate_regardless_of_smoothness() {
        for smoothness in [0.5, 1.0, 3.0] {
            let mut g = GammaProcess::new(50.0, smoothness, RngRoot::new(Some(7))).unwrap();
            let mean = mean_ns(&mut g, 200_000);
            let expected = 20_000_000.0; // 50 rps -> 20ms
            assert!(
                (mean - expected).abs() / expected < 0.02,
                "gamma(smoothness={smoothness}) mean {mean} not within 2% of {expected}"
            );
        }
    }

    #[test]
    fn poisson_is_deterministic_for_a_given_seed() {
        let mut a = Poisson::new(100.0, RngRoot::new(Some(123))).unwrap();
        let mut b = Poisson::new(100.0, RngRoot::new(Some(123))).unwrap();
        let seq_a: Vec<i64> = (0..1000).map(|_| a.next_interval_ns()).collect();
        let seq_b: Vec<i64> = (0..1000).map(|_| b.next_interval_ns()).collect();
        assert_eq!(
            seq_a, seq_b,
            "same seed must reproduce the interval sequence"
        );
    }

    #[test]
    fn invalid_rates_return_errors_without_changing_live_generators() {
        for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Poisson::new(rate, RngRoot::new(Some(1))),
                Err(IntervalError::InvalidRate { .. })
            ));
            assert!(matches!(
                GammaProcess::new(rate, 1.0, RngRoot::new(Some(1))),
                Err(IntervalError::InvalidRate { .. })
            ));
            assert!(matches!(
                Constant::new(rate),
                Err(IntervalError::InvalidRate { .. })
            ));
            for mut generator in [
                Box::new(Poisson::new(10.0, RngRoot::new(Some(1))).unwrap())
                    as Box<dyn IntervalGenerator>,
                Box::new(GammaProcess::new(10.0, 1.0, RngRoot::new(Some(1))).unwrap()),
                Box::new(Constant::new(10.0).unwrap()),
            ] {
                assert!(matches!(
                    generator.set_rate(rate),
                    Err(IntervalError::InvalidRate { .. })
                ));
                assert_eq!(generator.rate(), 10.0);
            }
        }
    }

    #[test]
    fn factory_rejects_missing_rates_and_invalid_gamma_smoothness() {
        for pattern in [
            ArrivalPattern::Constant,
            ArrivalPattern::Poisson,
            ArrivalPattern::Gamma,
        ] {
            assert!(matches!(
                make_interval_generator(pattern, None, None, RngRoot::new(Some(1))),
                Err(IntervalError::MissingRate(found)) if found == pattern
            ));
        }
        for smoothness in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                make_interval_generator(
                    ArrivalPattern::Gamma,
                    Some(2.0),
                    Some(smoothness),
                    RngRoot::new(Some(1))
                ),
                Err(IntervalError::InvalidSmoothness(_))
            ));
        }
    }

    #[test]
    fn tiny_positive_rates_saturate_instead_of_issuing_without_delay() {
        assert_eq!(secs_to_ns(f64::INFINITY), i64::MAX);
        assert_eq!(secs_to_ns(f64::NAN), 0);
        assert_eq!(secs_to_ns(f64::NEG_INFINITY), 0);

        let mut constant = Constant::new(1e-310).unwrap();
        assert_eq!(constant.next_interval_ns(), i64::MAX);
        constant.set_rate(1e-320).unwrap();
        assert_eq!(constant.next_interval_ns(), i64::MAX);

        let mut poisson = Poisson::new(1e-310, RngRoot::new(Some(42))).unwrap();
        assert_eq!(poisson.next_interval_ns(), i64::MAX);
        poisson.set_rate(1e-320).unwrap();
        assert_eq!(poisson.next_interval_ns(), i64::MAX);

        assert_eq!(
            make_interval_generator(
                ArrivalPattern::Constant,
                Some(1e-310),
                None,
                RngRoot::new(Some(0))
            )
            .unwrap()
            .next_interval_ns(),
            i64::MAX
        );
    }

    #[test]
    fn gamma_rejects_unrepresentable_scale_before_sampling() {
        for rate in [f64::MAX, f64::from_bits(1)] {
            assert!(matches!(
                GammaProcess::new(rate, 2.0, RngRoot::new(Some(1))),
                Err(IntervalError::InvalidGammaScale { .. })
            ));
            let mut generator = GammaProcess::new(10.0, 2.0, RngRoot::new(Some(1))).unwrap();
            assert!(matches!(
                generator.set_rate(rate),
                Err(IntervalError::InvalidGammaScale { .. })
            ));
            assert_eq!(generator.rate(), 10.0);
            assert!(generator.next_interval_ns() >= 0);
        }
    }

    #[test]
    fn factory_selects_the_right_generator() {
        assert_eq!(
            make_interval_generator(
                ArrivalPattern::ConcurrencyBurst,
                None,
                None,
                RngRoot::new(Some(0))
            )
            .unwrap()
            .next_interval_ns(),
            0
        );
        assert_eq!(
            make_interval_generator(
                ArrivalPattern::Constant,
                Some(2.0),
                None,
                RngRoot::new(Some(0))
            )
            .unwrap()
            .next_interval_ns(),
            500_000_000
        );
        // Gamma with default smoothness (1.0) behaves Poisson-like: positive, finite.
        let mut g = make_interval_generator(
            ArrivalPattern::Gamma,
            Some(10.0),
            None,
            RngRoot::new(Some(1)),
        )
        .unwrap();
        assert!(g.next_interval_ns() >= 0);
    }
}
