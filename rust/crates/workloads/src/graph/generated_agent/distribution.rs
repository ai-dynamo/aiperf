// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The oracle's `{kind = …}` integer distribution.
//!
//! This is deliberately not AIPerf's `Distribution` (`aiperf_core::config`), which
//! has no `kind` or `sigma` and derives sigma from `mean`/`median`. Converting
//! between the two would change the sampled values and break byte-exact plan
//! parity, so this shape is owned here.

use rand::Rng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, LogNormal};
use serde::{Deserialize, Serialize};

use crate::graph::generated_agent::error::{Error, Result};

/// A non-negative integer distribution in the oracle's schema shape.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UIntDistribution {
    /// Always the same value.
    Fixed {
        /// The value.
        value: u64,
    },
    /// Uniform over the inclusive range.
    Uniform {
        /// Inclusive lower bound.
        min: u64,
        /// Inclusive upper bound.
        max: u64,
    },
    /// Log-normal, rounded and clamped to the inclusive range.
    LogNormal {
        /// The distribution's median.
        median: f64,
        /// The distribution's sigma.
        sigma: f64,
        /// Inclusive lower clamp.
        min: u64,
        /// Inclusive upper clamp.
        max: u64,
    },
}

impl UIntDistribution {
    /// A fixed distribution.
    #[must_use]
    pub fn fixed(value: u64) -> Self {
        Self::Fixed { value }
    }

    /// A uniform distribution.
    #[must_use]
    pub fn uniform(min: u64, max: u64) -> Self {
        Self::Uniform { min, max }
    }

    /// A log-normal distribution.
    #[must_use]
    pub fn log_normal(median: f64, sigma: f64, min: u64, max: u64) -> Self {
        Self::LogNormal {
            median,
            sigma,
            min,
            max,
        }
    }

    /// Checks the distribution's own bounds, finiteness and magnitude.
    ///
    /// Every numeric field must be finite, and no sample may exceed `ceiling`:
    /// the profile is untrusted input, and a field the planner would only refuse
    /// *after* allocating for it is a field that aborts or hangs the process
    /// before the refusal can run. The caller supplies the ceiling because it is
    /// the cap that would refuse the value anyway, and that cap is owned by the
    /// profile, not by this shape.
    pub fn validate(&self, name: &str, ceiling: u64) -> Result<()> {
        match self {
            Self::Fixed { .. } => {}
            Self::Uniform { min, max } => {
                if min > max {
                    return Err(Error::Field {
                        field: name.to_owned(),
                        message: "uniform minimum exceeds its maximum".to_owned(),
                    });
                }
            }
            Self::LogNormal {
                median,
                sigma,
                min,
                max,
            } => {
                if !median.is_finite() || *median <= 0.0 {
                    return Err(Error::Field {
                        field: name.to_owned(),
                        message: "log-normal median must be positive and finite".to_owned(),
                    });
                }
                if !sigma.is_finite() || *sigma <= 0.0 {
                    return Err(Error::Field {
                        field: name.to_owned(),
                        message: "log-normal sigma must be positive and finite".to_owned(),
                    });
                }
                if min > max {
                    return Err(Error::Field {
                        field: name.to_owned(),
                        message: "log-normal minimum exceeds its maximum".to_owned(),
                    });
                }
            }
        }
        let (_, upper) = self.bounds();
        if upper > ceiling {
            return Err(Error::Limit {
                limit: name.to_owned(),
                cap: ceiling,
                declared: upper,
            });
        }
        Ok(())
    }

    /// Draws one sample.
    ///
    /// The draw order and the log-normal parameterization are the oracle's:
    /// `LogNormal::new(median.ln(), sigma)`, rounded, then clamped. Changing
    /// either changes every downstream plan.
    pub fn sample(&self, rng: &mut StdRng) -> Result<u64> {
        match self {
            Self::Fixed { value } => Ok(*value),
            Self::Uniform { min, max } => Ok(rng.random_range(*min..=*max)),
            Self::LogNormal {
                median,
                sigma,
                min,
                max,
            } => {
                let distribution =
                    LogNormal::new(median.ln(), *sigma).map_err(|error| Error::Field {
                        field: "log_normal".to_owned(),
                        message: format!("invalid log-normal distribution: {error}"),
                    })?;
                let value = distribution.sample(rng).round();
                Ok(value.clamp(*min as f64, *max as f64) as u64)
            }
        }
    }

    /// The distribution's inclusive bounds.
    #[must_use]
    pub fn bounds(&self) -> (u64, u64) {
        match self {
            Self::Fixed { value } => (*value, *value),
            Self::Uniform { min, max } | Self::LogNormal { min, max, .. } => (*min, *max),
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    /// A deterministic stream, so a draw sequence is reproducible in the test
    /// rather than observed once.
    fn seeded_rng() -> StdRng {
        StdRng::seed_from_u64(0x5eed_0042)
    }

    #[test]
    fn fixed_draws_its_value_and_reports_a_degenerate_range() {
        let distribution = UIntDistribution::fixed(7);
        let mut rng = seeded_rng();
        for _ in 0..32 {
            assert_eq!(distribution.sample(&mut rng).unwrap(), 7);
        }
        assert_eq!(distribution.bounds(), (7, 7));
        distribution.validate("turns", u64::MAX).unwrap();
    }

    /// `Uniform` is inclusive at both ends, so a profile that asks for a range
    /// gets every value in it — including the endpoints, which an exclusive
    /// range would silently drop.
    #[test]
    fn uniform_stays_inside_its_inclusive_range_and_reaches_both_ends() {
        let distribution = UIntDistribution::uniform(0, 3);
        let mut rng = seeded_rng();
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..4_096 {
            let value = distribution.sample(&mut rng).unwrap();
            assert!(value <= 3, "sampled {value}, above the inclusive maximum");
            seen.insert(value);
        }
        assert_eq!(
            seen.into_iter().collect::<Vec<_>>(),
            vec![0, 1, 2, 3],
            "every value in the inclusive range is reachable"
        );
        assert_eq!(distribution.bounds(), (0, 3));

        // A degenerate range is a fixed value, not a refusal.
        let mut rng = seeded_rng();
        assert_eq!(UIntDistribution::uniform(4, 4).sample(&mut rng).unwrap(), 4);
    }

    /// The oracle rounds the log-normal draw to the nearest integer rather
    /// than truncating it, so a median of 10.6 samples as 11.
    #[test]
    fn log_normal_rounds_to_the_nearest_integer() {
        let distribution = UIntDistribution::log_normal(10.6, 1e-9, 0, 1_000);
        let mut rng = seeded_rng();
        for _ in 0..64 {
            assert_eq!(
                distribution.sample(&mut rng).unwrap(),
                11,
                "a draw at 10.6 rounds up; truncation would give 10"
            );
        }
        assert_eq!(distribution.bounds(), (0, 1_000));
    }

    /// The clamp is the profile's declared range, so a draw outside it is
    /// pinned to the bound instead of escaping the profile's own limits.
    #[test]
    fn log_normal_clamps_to_the_declared_range() {
        // A median far above the maximum saturates at the maximum.
        let high = UIntDistribution::log_normal(1e6, 1e-9, 0, 5);
        let mut rng = seeded_rng();
        for _ in 0..64 {
            assert_eq!(high.sample(&mut rng).unwrap(), 5);
        }
        // A median far below the minimum saturates at the minimum, which is
        // what keeps a declared floor a floor.
        let low = UIntDistribution::log_normal(1e-6, 1e-9, 100, 200);
        let mut rng = seeded_rng();
        for _ in 0..64 {
            assert_eq!(low.sample(&mut rng).unwrap(), 100);
        }
        // A degenerate range is a fixed value.
        let fixed = UIntDistribution::log_normal(50.0, 1.0, 9, 9);
        let mut rng = seeded_rng();
        assert_eq!(fixed.sample(&mut rng).unwrap(), 9);
    }

    /// The draw is a pure function of the seed and the distribution, which is
    /// what makes a plan reproducible from a profile.
    #[test]
    fn the_draw_sequence_is_a_function_of_the_seed() {
        let distribution = UIntDistribution::log_normal(120.0, 0.6, 8, 4_096);
        let sequence = |seed: u64| {
            let mut rng = StdRng::seed_from_u64(seed);
            (0..32)
                .map(|_| distribution.sample(&mut rng).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(sequence(42), sequence(42), "the same seed replays");
        assert_ne!(sequence(42), sequence(43), "a different seed diverges");
        // The draws are spread rather than pinned to one value, so the
        // distribution is actually being sampled.
        let draws = sequence(42);
        assert!(
            draws
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                > 1,
            "a sigma of 0.6 must vary the draw: {draws:?}"
        );
        assert!(draws.iter().all(|value| (8..=4_096).contains(value)));
    }

    /// Every numeric field is untrusted profile input, so a non-finite or
    /// non-positive parameter is refused before any draw.
    #[test]
    fn validate_refuses_non_finite_and_inverted_ranges() {
        let refused = |distribution: UIntDistribution, name: &str| {
            let error = distribution
                .validate(name, u64::MAX)
                .expect_err("the distribution must be refused");
            assert!(
                error.to_string().contains(name),
                "the refusal names the field: {error}"
            );
        };

        refused(UIntDistribution::uniform(5, 4), "turns");
        refused(UIntDistribution::log_normal(10.0, 1.0, 5, 4), "turns");
        for median in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            refused(UIntDistribution::log_normal(median, 1.0, 0, 10), "turns");
        }
        for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            refused(UIntDistribution::log_normal(10.0, sigma, 0, 10), "turns");
        }

        // The accepted shapes pass, including the degenerate ones.
        UIntDistribution::fixed(0)
            .validate("turns", u64::MAX)
            .unwrap();
        UIntDistribution::uniform(4, 4)
            .validate("turns", u64::MAX)
            .unwrap();
        UIntDistribution::log_normal(10.0, 1.0, 4, 4)
            .validate("turns", u64::MAX)
            .unwrap();
    }

    /// The ceiling is the cap that would refuse the value anyway, and it is
    /// checked before any draw: a bound the planner only applies after
    /// allocating for the value is not a bound.
    #[test]
    fn validate_refuses_a_value_above_the_ceiling() {
        for distribution in [
            UIntDistribution::fixed(101),
            UIntDistribution::uniform(0, 101),
            UIntDistribution::log_normal(50.0, 1.0, 0, 101),
        ] {
            let error = distribution
                .validate("turns", 100)
                .expect_err("a value above the ceiling must be refused");
            let message = error.to_string();
            assert!(message.contains("turns"), "names the field: {message}");
            assert!(message.contains("101"), "names the value: {message}");
            assert!(message.contains("100"), "names the cap: {message}");
        }

        // A value exactly at the ceiling is accepted, so the comparison is not
        // off by one.
        UIntDistribution::fixed(100).validate("turns", 100).unwrap();
        UIntDistribution::uniform(0, 100)
            .validate("turns", 100)
            .unwrap();
    }

    /// Profile validation rejects non-positive sigma separately. Sampling
    /// propagates constructor errors rather than substituting a distribution;
    /// rand_distr rejects non-finite sigma but accepts finite negative sigma.
    #[test]
    fn sample_refuses_an_invalid_log_normal_rather_than_substituting_one() {
        for sigma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut rng = seeded_rng();
            let error = UIntDistribution::log_normal(10.0, sigma, 0, 10)
                .sample(&mut rng)
                .expect_err("a non-finite sigma cannot build a log-normal");
            assert!(error.to_string().contains("log_normal"), "{error}");
        }
    }
}
