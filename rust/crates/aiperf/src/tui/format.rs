// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Number, duration, and byte formatting matching the oracle's Python formatting.
//!
//! Rust's fixed-precision float formatting rounds the exact binary value
//! half-to-even exactly like Python's `format()`, so only grouping and the
//! exponent spelling need explicit handling.

use aiperf_core::cpython_compat::round::round_digits;

/// Python `f"{value:,.{precision}f}"`.
#[must_use]
pub fn grouped(value: f64, precision: usize) -> String {
    let fixed = format!("{value:.precision$}");
    let (sign, digits) = fixed
        .strip_prefix('-')
        .map_or(("", fixed.as_str()), |rest| ("-", rest));
    let (int_part, frac_part) = digits
        .split_once('.')
        .map_or((digits, None), |(i, f)| (i, Some(f)));
    let mut out = String::with_capacity(fixed.len() + int_part.len() / 3);
    out.push_str(sign);
    for (i, ch) in int_part.chars().enumerate() {
        if i > 0 && (int_part.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if let Some(frac) = frac_part {
        out.push('.');
        out.push_str(frac);
    }
    out
}

/// Python `f"{value:,}"` for integers.
#[must_use]
pub fn grouped_int(value: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    grouped(value as f64, 0)
}

/// Python `f"{value:.{precision}e}"` (`8.59e+10`, `1.23e-04`).
#[must_use]
pub fn scientific(value: f64, precision: usize) -> String {
    let rust = format!("{value:.precision$e}");
    let Some((mantissa, exponent)) = rust.split_once('e') else {
        return rust;
    };
    let (sign, magnitude) = exponent
        .strip_prefix('-')
        .map_or(('+', exponent), |rest| ('-', rest));
    format!("{mantissa}e{sign}{magnitude:0>2}")
}

/// `format_elapsed_time` with whole-second rounding first.
#[must_use]
pub fn elapsed(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else {
        return "--".to_owned();
    };
    // Cheap pre-check: only the boundary needs the exact decimal path, and
    // `round_digits` allocates a string per call.
    if seconds < 59.95 {
        return format!("{seconds:.1}s");
    }
    if round_digits(seconds, 1) < 60.0 {
        return format!("{seconds:.1}s");
    }
    let mut total = whole_seconds(seconds);
    let mut parts = Vec::with_capacity(4);
    for (suffix, factor) in [("d", 86_400), ("h", 3_600), ("m", 60), ("s", 1)] {
        let amount = total / factor;
        total %= factor;
        if amount > 0 {
            parts.push(format!("{amount}{suffix}"));
        }
    }
    parts.join(" ")
}

/// `format_eta` with whole-second rounding first.
#[must_use]
pub fn eta(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else {
        return "--".to_owned();
    };
    // Cheap pre-check: only the boundary needs the exact decimal path, and
    // `round_digits` allocates a string per call.
    if seconds < 59.95 {
        return format!("{seconds:.1}s");
    }
    if round_digits(seconds, 1) < 60.0 {
        return format!("{seconds:.1}s");
    }
    let total = whole_seconds(seconds);
    let (minutes, secs) = (total / 60, total % 60);
    if minutes < 60 {
        return if secs > 0 {
            format!("{minutes}m {secs}s")
        } else {
            format!("{minutes}m")
        };
    }
    let (hours, minutes) = (minutes / 60, minutes % 60);
    if hours < 24 {
        return if minutes > 0 {
            format!("{hours}h {minutes}m")
        } else {
            format!("{hours}h")
        };
    }
    let (days, hours) = (hours / 24, hours % 24);
    if hours > 0 {
        format!("{days}d {hours}h")
    } else {
        format!("{days}d")
    }
}

/// `format_bytes` (base-1024 factors with the oracle's KB/MB labels).
#[must_use]
pub fn bytes(value: Option<u64>) -> String {
    let Some(value) = value else {
        return "--".to_owned();
    };
    if value < 1000 {
        return format!("{value} B");
    }
    #[allow(clippy::cast_precision_loss)]
    let value = value as f64;
    let mut factor = 1024.0_f64;
    for suffix in ["KB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB"] {
        let scaled = value / factor;
        if scaled < 100.0 {
            return format!("{scaled:.1} {suffix}");
        }
        if scaled < 1000.0 {
            return format!("{scaled:.0} {suffix}");
        }
        factor *= 1024.0;
    }
    // Above the yottabyte range the oracle raised; show the largest unit instead.
    format!("{:.0} YB", value / (factor / 1024.0))
}

/// Python `int(seconds + 0.5)` for non-negative durations.
fn whole_seconds(seconds: f64) -> u64 {
    // Durations are finite and non-negative; truncation after +0.5 rounds half up.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total = (seconds.max(0.0) + 0.5) as u64;
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouping_matches_python() {
        assert_eq!(grouped(1_234_567.891, 2), "1,234,567.89");
        assert_eq!(grouped(999.995, 2), "1,000.00");
        assert_eq!(grouped(-1234.5, 1), "-1,234.5");
        assert_eq!(grouped(0.0, 2), "0.00");
        assert_eq!(grouped_int(10_000), "10,000");
    }

    #[test]
    fn scientific_matches_python() {
        assert_eq!(scientific(85_899_345_920.0, 2), "8.59e+10");
        assert_eq!(scientific(0.000_123, 2), "1.23e-04");
        assert_eq!(scientific(1_234_567.0, 2), "1.23e+06");
    }

    #[test]
    fn elapsed_and_eta_fix_rounding_overflow() {
        // Oracle printed 60.0s, 1m 0s, 1m 60s, 59m 60s, 23h 59m 60s.
        assert_eq!(elapsed(Some(59.96)), "1m");
        assert_eq!(elapsed(Some(60.3)), "1m");
        assert_eq!(elapsed(Some(119.6)), "2m");
        assert_eq!(elapsed(Some(3599.7)), "1h");
        assert_eq!(elapsed(Some(86_399.8)), "1d");
        assert_eq!(elapsed(Some(3660.2)), "1h 1m");
        assert_eq!(elapsed(Some(90_061.0)), "1d 1h 1m 1s");
        assert_eq!(elapsed(Some(41.2)), "41.2s");
        assert_eq!(eta(Some(119.6)), "2m");
        assert_eq!(eta(Some(93.4)), "1m 33s");
        assert_eq!(eta(Some(3660.2)), "1h 1m");
        assert_eq!(eta(Some(90_061.0)), "1d 1h");
        assert_eq!(eta(Some(0.0)), "0.0s");
        assert_eq!(eta(None), "--");
    }

    #[test]
    fn bytes_match_oracle() {
        assert_eq!(bytes(Some(999)), "999 B");
        assert_eq!(bytes(Some(1000)), "1.0 KB");
        assert_eq!(bytes(Some(102_400)), "100 KB");
        assert_eq!(bytes(Some(512_000_000)), "488 MB");
        assert_eq!(bytes(Some(1_610_612_736)), "1.5 GB");
    }
}
