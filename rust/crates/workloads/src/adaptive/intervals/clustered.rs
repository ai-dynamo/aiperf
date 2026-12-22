// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stationary temporal Poisson-cluster arrivals. Parents are latent in
//! Neyman–Scott; Bartlett–Lewis includes one initial offspring at each parent.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use aiperf_core::rng::RuntimeRandomGenerator;
use aiperf_core::rng::namespace::{
    TIMING_REQUEST_BARTLETT_LEWIS_INTERVAL, TIMING_REQUEST_NEYMAN_SCOTT_INTERVAL,
};
use rand::RngCore;
use rand_distr::{Distribution, Poisson};

use super::{
    ConfiguredRandomGenerator, IntervalError, IntervalGenerator, NsQuantizer, RandomGenerator,
    RngRoot, validate_rate, watch,
};

/// Adapt the configured backend's raw draws without introducing another RNG or
/// changing the existing Poisson/Gamma compatibility streams.
struct RawRng<'a>(&'a mut ConfiguredRandomGenerator);

impl RngCore for RawRng<'_> {
    fn next_u32(&mut self) -> u32 {
        self.0.random_u64() as u32
    }

    fn next_u64(&mut self) -> u64 {
        self.0.random_u64()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest);
    }
}

fn valid_occupancy(mean: f64) -> bool {
    // rand_distr's sampler has a documented representability bound; this is
    // not a traffic/cluster-size quota. usize must also retain a sampled count
    // on every supported target (all supported targets are 64-bit).
    mean.is_finite() && (0.0..=Poisson::<f64>::MAX_LAMBDA).contains(&mean)
}

#[expect(
    clippy::expect_used,
    reason = "invariant: callers validate a finite mean in Poisson's range at construction (`valid_occupancy`)"
)]
fn poisson_count(mean: f64, rng: &mut ConfiguredRandomGenerator) -> usize {
    if mean == 0.0 {
        return 0;
    }
    // All callers validate a finite positive mean before initializing state.
    Poisson::new(mean)
        .expect("positive finite stationary occupancy validated at construction")
        .sample(&mut RawRng(rng)) as usize
}

fn positive_parameter(
    generator: &'static str,
    parameter: &'static str,
    value: f64,
) -> Result<(), IntervalError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(IntervalError::InvalidProcessParameter {
            generator,
            parameter,
            value,
        })
    }
}

fn scale_error(generator: &'static str, rate: f64) -> IntervalError {
    IntervalError::InvalidProcessScale { generator, rate }
}

fn exponential(rng: &mut ConfiguredRandomGenerator, rate: f64) -> f64 {
    rng.expovariate(rate)
}

/// Compensated event time preserves tiny cluster gaps at large parent epochs.
#[derive(Clone, Copy, Debug, Default)]
struct EventTime {
    high: f64,
    low: f64,
}

impl EventTime {
    fn after(self, delay: f64) -> Self {
        if !delay.is_finite() || !self.high.is_finite() {
            return Self {
                high: f64::INFINITY,
                low: 0.0,
            };
        }
        let sum = self.high + delay;
        if !sum.is_finite() {
            return Self {
                high: sum,
                low: 0.0,
            };
        }
        let part = sum - self.high;
        let error = (self.high - (sum - part)) + (delay - part) + self.low;
        let high = sum + error;
        if !high.is_finite() {
            return Self { high, low: 0.0 };
        }
        Self {
            high,
            low: error - (high - sum),
        }
    }

    fn compare(self, other: Self) -> Ordering {
        self.high
            .total_cmp(&other.high)
            .then_with(|| self.low.total_cmp(&other.low))
    }

    fn since(self, earlier: Self) -> f64 {
        ((self.high - earlier.high) + (self.low - earlier.low)).max(0.0)
    }
}

/// One next offspring and remaining local support, independent of epoch scale.
#[derive(Clone, Copy, Debug)]
struct Cluster {
    next: EventTime,
    remaining: f64,
    id: usize,
}

impl PartialEq for Cluster {
    fn eq(&self, other: &Self) -> bool {
        self.next.compare(other.next) == Ordering::Equal && self.id == other.id
    }
}
impl Eq for Cluster {}
impl PartialOrd for Cluster {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Cluster {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max heap; earliest offspring and stable id win.
        other
            .next
            .compare(self.next)
            .then_with(|| other.id.cmp(&self.id))
    }
}

pub(super) struct NeymanScott {
    rate: f64,
    size: f64,
    span: f64,
    offspring_rate: f64,
    productive_rate: f64,
    occupancy: f64,
    rng: ConfiguredRandomGenerator,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
    clusters: BinaryHeap<Cluster>,
    next_parent: EventTime,
    now: EventTime,
    next_id: usize,
    needs_initialization: bool,
}

impl NeymanScott {
    pub(super) fn new(
        rate: f64,
        size: f64,
        span: f64,
        root: RngRoot,
    ) -> Result<Self, IntervalError> {
        positive_parameter("Neyman–Scott", "cluster_size", size)?;
        positive_parameter("Neyman–Scott", "cluster_span", span)?;
        let (offspring_rate, productive_rate, occupancy) = Self::scales(rate, size, span)?;
        Ok(Self {
            rate,
            size,
            span,
            offspring_rate,
            productive_rate,
            occupancy,
            rng: root.derive_generator(TIMING_REQUEST_NEYMAN_SCOTT_INTERVAL),
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
            clusters: BinaryHeap::new(),
            next_parent: EventTime::default(),
            now: EventTime::default(),
            next_id: 0,
            needs_initialization: true,
        })
    }

    fn scales(rate: f64, size: f64, span: f64) -> Result<(f64, f64, f64), IntervalError> {
        validate_rate("Neyman–Scott", rate)?;
        let probability = -(-size).exp_m1();
        let offspring_rate = size / span;
        // Thin parents with no offspring: this is exact and avoids 1/size work
        // per request for very small clusters.
        let productive_rate = rate * (probability / size);
        // Integral_0^span (1-exp(-size*s/span)) ds * rate/size.
        // The series avoids cancellation when size approaches zero.
        let occupancy_factor = if size < 1e-3 {
            0.5 - size / 6.0 + size * size / 24.0 - size.powi(3) / 120.0
        } else {
            (1.0 - probability / size) / size
        };
        let occupancy = rate * (span * occupancy_factor);
        if !offspring_rate.is_finite()
            || offspring_rate <= 0.0
            || !productive_rate.is_finite()
            || productive_rate <= 0.0
            || !valid_occupancy(occupancy)
        {
            return Err(scale_error("Neyman–Scott", rate));
        }
        Ok((offspring_rate, productive_rate, occupancy))
    }

    fn first_offspring(&mut self, remaining: f64) -> f64 {
        // Exp(alpha) conditioned on at least one event before remaining. A
        // Poisson count followed by IID uniform offsets has exactly this law.
        let mass = self.offspring_rate * remaining;
        let uniform = self.rng.random();
        if mass < 1e-6 {
            // Invert as a fraction of the support instead of dividing two
            // subnormal values. The cubic remainder is below f64 precision
            // at this threshold; as mass -> 0 this becomes Uniform(0,span).
            let fraction = uniform
                + 0.5 * mass * uniform * (uniform - 1.0)
                + mass * mass * uniform * (1.0 / 6.0 - uniform / 2.0 + uniform * uniform / 3.0);
            return remaining * fraction.clamp(0.0, 1.0);
        }
        let probability = -(-mass).exp_m1();
        (-(-uniform * probability).ln_1p() / self.offspring_rate).min(remaining)
    }

    fn insert_cluster(&mut self, start: EventTime, remaining: f64) {
        let delay = self.first_offspring(remaining);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.clusters.push(Cluster {
            next: start.after(delay),
            remaining: (remaining - delay).max(0.0),
            id,
        });
    }

    fn initialize(&mut self) {
        self.now = EventTime::default();
        self.next_id = 0;
        self.clusters.clear();
        let probability = -(-self.size).exp_m1();
        // Stationary pre-zero parents with any future offspring form a thinned
        // Poisson process. Their remaining spans have density proportional to
        // 1-exp(-alpha*s); uniform rejection acceptance is at least one half.
        for _ in 0..poisson_count(self.occupancy, &mut self.rng) {
            let remaining = loop {
                let fraction = self.rng.random();
                let remaining = fraction * self.span;
                // expm1(-m*f)/expm1(-m) loses the continuous density when
                // m is subnormal. The series preserves its linear acceptance limit.
                let acceptance = if self.size < 1e-6 {
                    fraction
                        * (1.0
                            + 0.5 * self.size * (1.0 - fraction)
                            + self.size
                                * self.size
                                * (1.0 / 12.0 - fraction / 4.0 + fraction * fraction / 6.0))
                } else {
                    -(-self.size * fraction).exp_m1() / probability
                };
                if self.rng.random() < acceptance {
                    break remaining;
                }
            };
            self.insert_cluster(EventTime::default(), remaining);
        }
        self.next_parent =
            EventTime::default().after(exponential(&mut self.rng, self.productive_rate));
        self.needs_initialization = false;
    }
}

impl IntervalGenerator for NeymanScott {
    fn next_interval_ns(&mut self) -> i64 {
        if self.needs_initialization {
            self.initialize();
        }
        if !self.now.high.is_finite() {
            return i64::MAX;
        }
        // Merge productive parent clusters globally, including overlap. One
        // pending offspring per cluster bounds memory by live clusters, not
        // cluster size or benchmark duration. There is no truncation ceiling.
        loop {
            if self
                .clusters
                .peek()
                .is_none_or(|cluster| self.next_parent.compare(cluster.next) == Ordering::Less)
            {
                if !self.next_parent.high.is_finite() {
                    self.now = self.next_parent;
                    return i64::MAX;
                }
                let parent = self.next_parent;
                self.insert_cluster(parent, self.span);
                self.next_parent = self
                    .next_parent
                    .after(exponential(&mut self.rng, self.productive_rate));
                continue;
            }
            let Some(mut cluster) = self.clusters.pop() else {
                continue;
            };
            let interval = cluster.next.since(self.now);
            self.now = cluster.next;
            let gap = exponential(&mut self.rng, self.offspring_rate);
            if gap < cluster.remaining {
                cluster.next = cluster.next.after(gap);
                cluster.remaining -= gap;
                self.clusters.push(cluster);
            }
            return self.quantizer.quantize(interval);
        }
    }

    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        let (offspring_rate, productive_rate, occupancy) =
            Self::scales(rate, self.size, self.span)?;
        if rate != self.rate {
            self.rate = rate;
            self.offspring_rate = offspring_rate;
            self.productive_rate = productive_rate;
            self.occupancy = occupancy;
            self.needs_initialization = true;
            self.quantizer = NsQuantizer::default();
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

pub(super) struct BartlettLewis {
    rate: f64,
    size: f64,
    span: f64,
    parent_rate: f64,
    offspring_rate: f64,
    death_rate: f64,
    occupancy: f64,
    active: usize,
    rng: ConfiguredRandomGenerator,
    quantizer: NsQuantizer,
    rate_changes: watch::Sender<()>,
    needs_initialization: bool,
}

impl BartlettLewis {
    pub(super) fn new(
        rate: f64,
        size: f64,
        span: f64,
        root: RngRoot,
    ) -> Result<Self, IntervalError> {
        positive_parameter("Bartlett–Lewis", "cluster_size", size)?;
        if size < 1.0 {
            return Err(IntervalError::InvalidProcessParameter {
                generator: "Bartlett–Lewis",
                parameter: "cluster_size (at least 1)",
                value: size,
            });
        }
        positive_parameter("Bartlett–Lewis", "cluster_span", span)?;
        let (parent_rate, offspring_rate, death_rate, occupancy) = Self::scales(rate, size, span)?;
        Ok(Self {
            rate,
            size,
            span,
            parent_rate,
            offspring_rate,
            death_rate,
            occupancy,
            active: 0,
            rng: root.derive_generator(TIMING_REQUEST_BARTLETT_LEWIS_INTERVAL),
            quantizer: NsQuantizer::default(),
            rate_changes: watch::channel(()).0,
            needs_initialization: true,
        })
    }

    fn scales(rate: f64, size: f64, span: f64) -> Result<(f64, f64, f64, f64), IntervalError> {
        validate_rate("Bartlett–Lewis", rate)?;
        if size == 1.0 {
            return Ok((rate, 0.0, 0.0, 0.0));
        }
        let parent_rate = rate / size;
        let offspring_rate = (size - 1.0) / span;
        let death_rate = 1.0 / span;
        let occupancy = parent_rate * span;
        if !parent_rate.is_finite()
            || parent_rate <= 0.0
            || !offspring_rate.is_finite()
            || !death_rate.is_finite()
            || death_rate <= 0.0
            || !valid_occupancy(occupancy)
        {
            return Err(scale_error("Bartlett–Lewis", rate));
        }
        Ok((parent_rate, offspring_rate, death_rate, occupancy))
    }
}

impl IntervalGenerator for BartlettLewis {
    fn next_interval_ns(&mut self) -> i64 {
        // At size=1 there are no later offspring: retain the exact Poisson
        // specialization and avoid simulating invisible parent deaths.
        if self.size == 1.0 {
            return self
                .quantizer
                .quantize(exponential(&mut self.rng, self.rate));
        }
        if self.needs_initialization {
            self.active = poisson_count(self.occupancy, &mut self.rng);
            self.needs_initialization = false;
        }
        let mut interval = 0.0;
        loop {
            // Exponential parent lifetimes make the active count Markovian;
            // cluster identities need not be stored. Each parent arrival is
            // observable (the first offspring), births don't activate parents.
            let active_log = (self.active as f64).ln();
            let parent_log = self.parent_rate.ln();
            let offspring_log = active_log + self.offspring_rate.ln();
            let death_log = active_log + self.death_rate.ln();
            // Log-scaled hazards avoid both n*beta and the total overflowing.
            // n=0 gives -infinity, correctly assigning zero birth/death weight.
            let scale_log = parent_log.max(offspring_log).max(death_log);
            let parent_weight = (parent_log - scale_log).exp();
            let offspring_weight = (offspring_log - scale_log).exp();
            let total_weight = parent_weight + offspring_weight + (death_log - scale_log).exp();
            interval += exponential(&mut self.rng, total_weight) * (-scale_log).exp();
            let event = self.rng.random() * total_weight;
            if event < parent_weight {
                self.active = self.active.saturating_add(1);
                return self.quantizer.quantize(interval);
            }
            if event < parent_weight + offspring_weight {
                return self.quantizer.quantize(interval);
            }
            self.active = self.active.saturating_sub(1);
        }
    }
    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        let (parent_rate, offspring_rate, death_rate, occupancy) =
            Self::scales(rate, self.size, self.span)?;
        if rate != self.rate {
            self.rate = rate;
            self.parent_rate = parent_rate;
            self.offspring_rate = offspring_rate;
            self.death_rate = death_rate;
            self.occupancy = occupancy;
            self.needs_initialization = true;
            self.quantizer = NsQuantizer::default();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisson_cluster_processes_reproduce_seed_and_retain_atomic_rate_updates() {
        for pattern in [
            super::super::ArrivalPattern::NeymanScott {
                cluster_size: 10.0,
                cluster_span: 1.0,
            },
            super::super::ArrivalPattern::BartlettLewis {
                cluster_size: 10.0,
                cluster_span: 1.0,
            },
        ] {
            let build = || {
                super::super::make_interval_generator(
                    pattern,
                    Some(100.0),
                    None,
                    RngRoot::new(Some(42)),
                )
                .unwrap()
            };
            let mut a = build();
            let mut b = build();
            let changes = a.rate_changes().unwrap();
            for _ in 0..1000 {
                assert_eq!(a.next_interval_ns(), b.next_interval_ns());
            }
            a.set_rate(100.0).unwrap();
            assert!(!changes.has_changed().unwrap());
            for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                assert!(a.set_rate(rate).is_err());
                assert_eq!(a.rate(), 100.0);
                assert!(!changes.has_changed().unwrap());
            }
            assert_eq!(a.next_interval_ns(), b.next_interval_ns());
            a.set_rate(200.0).unwrap();
            b.set_rate(200.0).unwrap();
            assert!(changes.has_changed().unwrap());
            for _ in 0..1000 {
                assert_eq!(a.next_interval_ns(), b.next_interval_ns());
            }
            let mut early = build();
            early.set_rate(200.0).unwrap();
            let mut direct = super::super::make_interval_generator(
                pattern,
                Some(200.0),
                None,
                RngRoot::new(Some(42)),
            )
            .unwrap();
            for _ in 0..20 {
                assert_eq!(early.next_interval_ns(), direct.next_interval_ns());
            }
        }
    }

    #[test]
    fn stationary_cluster_counts_have_target_mean_and_overdispersion() {
        for pattern in [
            super::super::ArrivalPattern::NeymanScott {
                cluster_size: 10.0,
                cluster_span: 0.1,
            },
            super::super::ArrivalPattern::BartlettLewis {
                cluster_size: 10.0,
                cluster_span: 0.1,
            },
        ] {
            let mut g = super::super::make_interval_generator(
                pattern,
                Some(100.0),
                None,
                RngRoot::new(Some(7)),
            )
            .unwrap();
            let mut bins = [0u64; 10_000];
            let mut elapsed = 0i64;
            loop {
                elapsed = elapsed.saturating_add(g.next_interval_ns());
                let bin = (elapsed / 1_000_000_000) as usize;
                if bin >= bins.len() {
                    break;
                }
                bins[bin] += 1;
            }
            let mean = bins.iter().sum::<u64>() as f64 / bins.len() as f64;
            let variance =
                bins.iter().map(|n| (*n as f64 - mean).powi(2)).sum::<f64>() / bins.len() as f64;
            assert!((mean - 100.0).abs() < 3.0, "{pattern:?}: mean={mean}");
            let expected_fano = match pattern {
                super::super::ArrivalPattern::NeymanScott {
                    cluster_size,
                    cluster_span,
                } => 1.0 + cluster_size * (1.0 - cluster_span / 3.0),
                super::super::ArrivalPattern::BartlettLewis {
                    cluster_size,
                    cluster_span,
                } => {
                    1.0 + 2.0
                        * (cluster_size - 1.0)
                        * (1.0 - cluster_span * (1.0 - (-1.0 / cluster_span).exp()))
                }
                _ => panic!("unexpected test case"),
            };
            assert!(
                (variance / mean - expected_fano).abs() < 0.12 * expected_fano,
                "{pattern:?}: Fano={} expected={expected_fano}",
                variance / mean
            );
        }
    }

    #[test]
    fn stationary_startup_matches_neyman_scott_void_probability() {
        // Independently integrate the probability-generating functional of
        // Poisson parents over [-span,t]. This catches empty-start transients
        // that long-run mean tests miss completely.
        let rate = 4.0;
        let size = 5.0;
        let span = 1.0;
        let t = 0.2;
        let steps = 20_000;
        let dx = (span + t) / steps as f64;
        let integral: f64 = (0..steps)
            .map(|i| {
                let parent = -span + (i as f64 + 0.5) * dx;
                let overlap = (parent + span).min(t) - parent.max(0.0);
                -(-size * overlap.max(0.0) / span).exp_m1() * dx
            })
            .sum();
        let expected = (-rate / size * integral).exp();
        let trials = 20_000;
        let empty = (0..trials)
            .filter(|seed| {
                let mut g = NeymanScott::new(rate, size, span, RngRoot::new(Some(*seed))).unwrap();
                g.next_interval_ns() > (t * 1e9) as i64
            })
            .count();
        let observed = empty as f64 / trials as f64;
        assert!(
            (observed - expected).abs() < 0.015,
            "void={observed} expected={expected}"
        );
    }

    #[test]
    fn stationary_bartlett_lewis_startup_matches_competing_risk_void_probability() {
        // No future parent may arrive before t. Each stationary old parent
        // independently either dies before emitting or remains silent through
        // t; its death/offspring exponential race gives the second exponent.
        let rate: f64 = 4.0;
        let size: f64 = 5.0;
        let span: f64 = 1.0;
        let time: f64 = 0.2;
        let parent_rate = rate / size;
        let beta = (size - 1.0) / span;
        let gamma = 1.0 / span;
        let silent_loss = beta / (beta + gamma) * -(-(beta + gamma) * time).exp_m1();
        let expected = (-parent_rate * time - parent_rate * span * silent_loss).exp();
        let mut generator = BartlettLewis::new(rate, size, span, RngRoot::new(Some(21))).unwrap();
        let trials = 30_000;
        let mut empty = 0;
        for _ in 0..trials {
            generator.needs_initialization = true;
            empty += usize::from(generator.next_interval_ns() > (time * 1e9) as i64);
        }
        let observed = empty as f64 / trials as f64;
        assert!(
            (observed - expected).abs() < 0.015,
            "void={observed} expected={expected}"
        );
    }

    #[test]
    fn neyman_scott_small_clusters_do_not_require_empty_parent_iteration() {
        let mut g = NeymanScott::new(100.0, 1e-12, 0.1, RngRoot::new(Some(4))).unwrap();
        let total: i128 = (0..100_000).map(|_| g.next_interval_ns() as i128).sum();
        assert!((total as f64 / 1e9 - 1000.0).abs() < 30.0);
    }

    #[test]
    fn compensated_time_overflow_saturates_instead_of_becoming_zero_delay() {
        let max = EventTime::default().after(f64::MAX);
        let gap = 4.989_600_773_836_8e291;
        let previous = max.after(gap);
        let overflowed = previous.after(gap);
        assert_eq!(overflowed.high, f64::INFINITY);
        assert_eq!(overflowed.low, 0.0);
        assert_eq!(overflowed.since(previous), f64::INFINITY);
        assert_eq!(
            NsQuantizer::default().quantize(overflowed.since(previous)),
            i64::MAX
        );
    }

    #[test]
    fn tiny_cluster_spans_preserve_all_offspring_at_large_parent_epochs() {
        let mut generator = NeymanScott::new(1.0, 10.0, 1e-20, RngRoot::new(Some(19))).unwrap();
        let total: i128 = (0..100_000)
            .map(|_| generator.next_interval_ns() as i128)
            .sum();
        let realized_rate = 100_000.0 / (total as f64 / 1e9);
        assert!(
            (realized_rate - 1.0).abs() < 0.05,
            "realized_rate={realized_rate}"
        );
        let epoch = EventTime::default().after(1e9);
        let later = epoch.after(1e-9);
        assert_eq!(later.high, epoch.high);
        assert!(later.compare(epoch) == Ordering::Greater);
        assert!((later.since(epoch) - 1e-9).abs() < 1e-24);
    }

    #[test]
    fn subnormal_neyman_scott_offsets_keep_their_support_and_uniform_limit() {
        let mut generator =
            NeymanScott::new(1.0, f64::from_bits(1), 1.0, RngRoot::new(Some(13))).unwrap();
        let samples: Vec<_> = (0..10_000)
            .map(|_| generator.first_offspring(0.75))
            .collect();
        assert!(samples.iter().all(|delay| *delay >= 0.0 && *delay <= 0.75));
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        assert!((mean - 0.375).abs() < 0.015, "uniform limiting mean={mean}");
        assert!(samples.iter().any(|delay| *delay > 0.2 && *delay < 0.5));
    }

    #[test]
    fn one_child_bartlett_lewis_accepts_inert_extreme_spans() {
        for span in [f64::from_bits(1), f64::MAX] {
            let mut generator =
                BartlettLewis::new(10.0, 1.0, span, RngRoot::new(Some(15))).unwrap();
            let mut reference = BartlettLewis::new(10.0, 1.0, 1.0, RngRoot::new(Some(15))).unwrap();
            for _ in 0..100 {
                assert_eq!(generator.next_interval_ns(), reference.next_interval_ns());
            }
            generator.set_rate(20.0).unwrap();
            reference.set_rate(20.0).unwrap();
            assert_eq!(generator.next_interval_ns(), reference.next_interval_ns());
            assert!(
                aiperf_core::config::model::phase::validate_bartlett_lewis_parameters(
                    10.0, 1.0, span
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn clustered_parameters_and_unrepresentable_updates_are_rejected_atomically() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(NeymanScott::new(10.0, value, 1.0, RngRoot::new(Some(1))).is_err());
            assert!(NeymanScott::new(10.0, 10.0, value, RngRoot::new(Some(1))).is_err());
            assert!(BartlettLewis::new(10.0, value, 1.0, RngRoot::new(Some(1))).is_err());
            assert!(BartlettLewis::new(10.0, 10.0, value, RngRoot::new(Some(1))).is_err());
        }
        assert!(BartlettLewis::new(10.0, 0.9, 1.0, RngRoot::new(Some(1))).is_err());
        let mut g = NeymanScott::new(10.0, 1.0, 10.0, RngRoot::new(Some(1))).unwrap();
        assert!(g.set_rate(f64::MAX).is_err());
        assert_eq!(g.rate(), 10.0);
        let mut bl = BartlettLewis::new(10.0, 10.0, 10.0, RngRoot::new(Some(1))).unwrap();
        assert!(bl.set_rate(f64::MAX).is_err());
        assert_eq!(bl.rate(), 10.0);
    }
}
