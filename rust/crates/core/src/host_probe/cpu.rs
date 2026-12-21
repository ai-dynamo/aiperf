// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Positive CPU quantities without globally quantizing fractional requests.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};

/// A finite positive CPU limit, retaining integer precision and authored fractions.
///
/// Whole-number floating inputs normalize to integers when representable as `u64`.
/// Backends that require a narrower unit must check that conversion explicitly;
/// an unrepresentable request is not an absent limit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct CpuLimit(CpuValue);

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum CpuValue {
    Whole(u64),
    Fractional(f64),
}

// The private representation excludes NaN, so equality is reflexive.
impl Eq for CpuLimit {}

/// A CPU quantity is zero, negative or non-finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidCpuLimit;

impl fmt::Display for InvalidCpuLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CPU limit must be finite and positive")
    }
}

impl std::error::Error for InvalidCpuLimit {}

impl TryFrom<u64> for CpuLimit {
    type Error = InvalidCpuLimit;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        if value == 0 {
            return Err(InvalidCpuLimit);
        }
        Ok(Self(CpuValue::Whole(value)))
    }
}

impl TryFrom<f64> for CpuLimit {
    type Error = InvalidCpuLimit;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if !value.is_finite() || value <= 0.0 {
            return Err(InvalidCpuLimit);
        }
        // u64::MAX rounds up to 2^64 as f64; that boundary is not convertible.
        if value.fract() == 0.0 && value < u64::MAX as f64 {
            Ok(Self(CpuValue::Whole(value as u64)))
        } else {
            Ok(Self(CpuValue::Fractional(value)))
        }
    }
}

impl<'de> Deserialize<'de> for CpuLimit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match CpuValue::deserialize(deserializer)? {
            CpuValue::Whole(value) => Self::try_from(value),
            CpuValue::Fractional(value) => Self::try_from(value),
        }
        .map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for CpuLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            CpuValue::Whole(value) => value.fmt(formatter),
            CpuValue::Fractional(value) => value.fmt(formatter),
        }
    }
}

impl CpuLimit {
    /// Converts a positive mill CPU configuration without a fallible narrowing step.
    pub fn from_millicores(value: std::num::NonZeroU32) -> Self {
        let value = value.get();
        if value.is_multiple_of(1000) {
            Self(CpuValue::Whole(u64::from(value / 1000)))
        } else {
            Self(CpuValue::Fractional(f64::from(value) / 1000.0))
        }
    }

    /// Returns the exact whole-count representation when it fits in `u64`.
    pub const fn whole_cpus(self) -> Option<u64> {
        match self.0 {
            CpuValue::Whole(value) => Some(value),
            CpuValue::Fractional(_) => None,
        }
    }

    /// Returns the floating quantity, potentially losing precision for large integers.
    ///
    /// Use [`Self::whole_cpus`] for integer identity encoding and [`fmt::Display`]
    /// for backend arguments so whole values retain all their digits.
    pub fn as_f64(self) -> f64 {
        match self.0 {
            CpuValue::Whole(value) => value as f64,
            CpuValue::Fractional(value) => value,
        }
    }

    /// Converts to exact integer millicores, or refuses precision/range loss.
    pub fn exact_millicores(self) -> Option<u64> {
        self.millicores(false)
    }

    /// Rounds a scheduler reservation up to millicores without changing the limit.
    ///
    /// This is capacity accounting only, not a backend enforcement conversion.
    pub fn reservation_millicores(self) -> Option<u64> {
        self.millicores(true)
    }

    fn millicores(self, round_up: bool) -> Option<u64> {
        if let CpuValue::Whole(value) = self.0 {
            return value.checked_mul(1000);
        }
        // Scale the same canonical decimal used in backend arguments: binary
        // multiplication turns ordinary 1.001 CPUs into 1000.9999999999999m.
        let rendered = self.to_string();
        let (whole, fraction) = rendered.split_once('.').unwrap_or((&rendered, ""));
        let mut millis = whole.parse::<u64>().ok()?.checked_mul(1000)?;
        let mut place = 100;
        for byte in fraction.bytes().take(3) {
            let digit = byte.checked_sub(b'0').filter(|digit| *digit <= 9)?;
            millis = millis.checked_add(u64::from(digit) * place)?;
            place /= 10;
        }
        let has_remainder = fraction.bytes().skip(3).any(|byte| byte != b'0');
        if has_remainder && !round_up {
            return None;
        }
        millis.checked_add(u64::from(has_remainder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_limits_roundtrip_without_millicore_quantization() {
        for value in [0.5, 1.5, 0.0001] {
            let limit = CpuLimit::try_from(value).unwrap();
            assert_eq!(limit.as_f64(), value);
            let bytes = serde_json::to_vec(&limit).unwrap();
            assert_eq!(serde_json::from_slice::<CpuLimit>(&bytes).unwrap(), limit);
        }
        let small = CpuLimit::try_from(0.0001).unwrap();
        assert_eq!(small.exact_millicores(), None);
        assert_eq!(small.reservation_millicores(), Some(1));
        assert_eq!(small.to_string(), "0.0001");
        assert_eq!(
            CpuLimit::try_from(0.5).unwrap().exact_millicores(),
            Some(500)
        );
    }

    #[test]
    fn decimal_backend_quantities_scale_without_binary_rounding() {
        for (value, millis) in [(0.001, 1), (1.001, 1001), (1.007, 1007), (2.015, 2015)] {
            let limit = CpuLimit::try_from(value).unwrap();
            assert_eq!(limit.exact_millicores(), Some(millis));
            assert_eq!(limit.reservation_millicores(), Some(millis));
        }
        let tiny = CpuLimit::try_from(f64::MIN_POSITIVE).unwrap();
        assert_eq!(tiny.exact_millicores(), None);
        assert_eq!(tiny.reservation_millicores(), Some(1));
    }

    #[test]
    fn whole_values_keep_integer_json_and_full_precision() {
        let integer = CpuLimit::try_from(2_u64).unwrap();
        assert_eq!(CpuLimit::try_from(2.0).unwrap(), integer);
        assert_eq!(serde_json::to_string(&integer).unwrap(), "2");
        assert_eq!(integer.whole_cpus(), Some(2));
        let largest = CpuLimit::try_from(u64::MAX).unwrap();
        assert_eq!(largest.to_string(), u64::MAX.to_string());
        assert_eq!(
            serde_json::to_string(&largest).unwrap(),
            u64::MAX.to_string()
        );
        assert_eq!(
            serde_json::from_str::<CpuLimit>(&u64::MAX.to_string()).unwrap(),
            largest
        );
        assert_eq!(largest.exact_millicores(), None);
        assert_eq!(largest.reservation_millicores(), None);
    }

    #[test]
    fn invalid_numbers_cannot_enter_the_value_boundary() {
        assert!(CpuLimit::try_from(0_u64).is_err());
        for value in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(CpuLimit::try_from(value).is_err());
        }
        for value in ["0", "-1", "null", "true", "\"0.5\""] {
            assert!(serde_json::from_str::<CpuLimit>(value).is_err(), "{value}");
        }
    }
}
