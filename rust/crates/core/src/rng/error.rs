// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Errors for hash-derived random-number operations.

/// Result alias for RNG operations.
pub type Result<T> = std::result::Result<T, RngError>;

/// Validation and construction errors returned by RNG helpers.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum RngError {
    /// A range was empty or otherwise impossible to sample.
    #[error("empty range for {what}")]
    EmptyRange { what: &'static str },
    /// A sequence argument was empty.
    #[error("empty sequence for {what}")]
    EmptySequence { what: &'static str },
    /// A requested sample size is larger than the population.
    #[error("sample size {k} exceeds population length {len}")]
    SampleTooLarge { k: usize, len: usize },
    /// A numeric argument violated a required bound.
    #[error("invalid parameter {what}={value}")]
    InvalidParameter { what: &'static str, value: f64 },
    /// Lower and upper bounds are contradictory.
    #[error("invalid bounds: lower ({lower}) > upper ({upper})")]
    InvalidBounds { lower: f64, upper: f64 },
    /// Ordered bounds admit no positive integer once rounded inward, so an
    /// integer sample has no legal value (for example `[2.2, 2.8]`).
    #[error("no positive integer within bounds [{lower}, {upper}]")]
    NoIntegerInBounds { lower: f64, upper: f64 },
    /// A post-draw clamp's bounds admit no integer of at least `least`, the
    /// smallest authored value whose drawn value is legal (for example ISL
    /// `[4, 4]` when each request adds 8 overhead tokens to a 1-token body).
    #[error("no integer of at least {least} within bounds [{lower}, {upper}]")]
    NoDrawableIntegerInBounds { least: i64, lower: f64, upper: f64 },
    /// Weights were missing, negative, non-finite, or summed to zero.
    #[error("invalid weights: {reason}")]
    InvalidWeights { reason: &'static str },
    /// A sample drawn from an i64 range did not fit in i64. The range bounds
    /// are i64, so this indicates an internal arithmetic error.
    #[error("{what} does not fit in i64")]
    SampleOutOfRange { what: &'static str },
    /// Probabilities do not sum to the required total.
    #[error("probabilities must sum to 100.0, got {total}")]
    InvalidProbabilitySum { total: f64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_error_variant_has_an_informative_display() {
        let cases = [
            (
                RngError::EmptyRange { what: "integers" },
                "empty range for integers",
            ),
            (
                RngError::EmptySequence { what: "choice" },
                "empty sequence for choice",
            ),
            (
                RngError::SampleTooLarge { k: 3, len: 2 },
                "sample size 3 exceeds population length 2",
            ),
            (
                RngError::InvalidParameter {
                    what: "alpha",
                    value: -1.0,
                },
                "invalid parameter alpha=-1",
            ),
            (
                RngError::InvalidBounds {
                    lower: 2.0,
                    upper: 1.0,
                },
                "invalid bounds: lower (2) > upper (1)",
            ),
            (
                RngError::NoIntegerInBounds {
                    lower: 2.2,
                    upper: 2.8,
                },
                "no positive integer within bounds [2.2, 2.8]",
            ),
            (
                RngError::NoDrawableIntegerInBounds {
                    least: 9,
                    lower: 4.0,
                    upper: f64::INFINITY,
                },
                "no integer of at least 9 within bounds [4, inf]",
            ),
            (
                RngError::InvalidWeights { reason: "all zero" },
                "invalid weights: all zero",
            ),
            (
                RngError::InvalidProbabilitySum { total: 90.0 },
                "probabilities must sum to 100.0, got 90",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
