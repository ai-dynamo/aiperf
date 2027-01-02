// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python-compatible thousands grouping for console number rendering.
//!
//! Rust's `format!` has no `{:,.Nf}` grouping, so these helpers reproduce the
//! CPython `format` semantics the console surfaces inherited from the Python
//! implementation (pinned ai-dynamo/aiperf @ 62510dc2b). The sign is emitted
//! first and grouping applies to the absolute value's integer digits, so a
//! leading `-` never participates in comma placement. Callers pass finite
//! values; NaN and infinities render through ungrouped.

/// Insert thousands separators into a non-negative integer digit string.
pub fn group_thousands(digits: &str) -> String {
    let bytes = digits.as_bytes();
    let first = bytes.len() % 3;
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, byte) in bytes.iter().enumerate() {
        if index != 0 && index >= first && (index - first).is_multiple_of(3) {
            out.push(',');
        }
        out.push(*byte as char);
    }
    out
}

/// Format a signed integer with comma-grouped thousands (Python `{:,}`).
pub fn comma_int(n: i64) -> String {
    let sign = if n < 0 { "-" } else { "" };
    format!("{sign}{}", group_thousands(&n.unsigned_abs().to_string()))
}

/// Format an unsigned integer with comma-grouped thousands (Python `{:,}`).
pub fn comma_u64(n: u64) -> String {
    group_thousands(&n.to_string())
}

/// Format a number with comma-grouped thousands and fixed decimal precision
/// (Python `{:,.Nf}`).
///
/// The sign follows Python: every sign-negative value keeps its `-`, so `-0.0`
/// and negatives that round to zero render as `-0.00` at precision 2. At
/// `precision == 0` no decimal point is emitted (Python `{:,.0f}`).
pub fn comma_fixed(v: f64, precision: usize) -> String {
    let sign = if v.is_sign_negative() { "-" } else { "" };
    let rendered = format!("{:.*}", precision, v.abs());
    let (integer, fraction) = rendered.split_once('.').unwrap_or((rendered.as_str(), ""));
    let grouped = group_thousands(integer);
    if fraction.is_empty() {
        format!("{sign}{grouped}")
    } else {
        format!("{sign}{grouped}.{fraction}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_thousands_places_commas_every_three_digits() {
        assert_eq!(group_thousands("0"), "0");
        assert_eq!(group_thousands("1"), "1");
        assert_eq!(group_thousands("12"), "12");
        assert_eq!(group_thousands("123"), "123");
        assert_eq!(group_thousands("1234"), "1,234");
        assert_eq!(group_thousands("12345"), "12,345");
        assert_eq!(group_thousands("123456"), "123,456");
        assert_eq!(group_thousands("1234567"), "1,234,567");
        assert_eq!(group_thousands("123456789"), "123,456,789");
        assert_eq!(group_thousands("1234567890"), "1,234,567,890");
    }

    #[test]
    fn comma_int_matches_python_comma_format() {
        // Expected values probed from CPython `f"{n:,}"`.
        assert_eq!(comma_int(0), "0");
        assert_eq!(comma_int(-1), "-1");
        assert_eq!(comma_int(999), "999");
        assert_eq!(comma_int(1_000), "1,000");
        assert_eq!(comma_int(-1_000), "-1,000");
        assert_eq!(comma_int(999_999), "999,999");
        assert_eq!(comma_int(1_000_000), "1,000,000");
        assert_eq!(comma_int(-1_234_567), "-1,234,567");
        assert_eq!(comma_int(123_456_789_012), "123,456,789,012");
        assert_eq!(comma_int(i64::MIN), "-9,223,372,036,854,775,808");
    }

    #[test]
    fn comma_u64_matches_python_comma_format() {
        assert_eq!(comma_u64(0), "0");
        assert_eq!(comma_u64(40), "40");
        assert_eq!(comma_u64(1_000), "1,000");
        assert_eq!(comma_u64(u64::MAX), "18,446,744,073,709,551,615");
    }

    #[test]
    fn comma_fixed_two_decimals_matches_python() {
        // Expected values probed from CPython `f"{v:,.2f}"`.
        assert_eq!(comma_fixed(0.0, 2), "0.00");
        assert_eq!(comma_fixed(-0.0, 2), "-0.00");
        assert_eq!(comma_fixed(-0.0, 0), "-0");
        assert_eq!(comma_fixed(12.5, 2), "12.50");
        assert_eq!(comma_fixed(1_500.25, 2), "1,500.25");
        assert_eq!(comma_fixed(-2_345_678.9, 2), "-2,345,678.90");
        assert_eq!(comma_fixed(-0.004, 2), "-0.00");
        assert_eq!(comma_fixed(1_234_567.891, 2), "1,234,567.89");
        assert_eq!(comma_fixed(999.0, 2), "999.00");
        assert_eq!(comma_fixed(1_000.0, 2), "1,000.00");
        assert_eq!(comma_fixed(999_999.0, 2), "999,999.00");
        assert_eq!(comma_fixed(1_000_000.0, 2), "1,000,000.00");
        assert_eq!(comma_fixed(0.005, 2), "0.01");
        assert_eq!(comma_fixed(2.5, 2), "2.50");
        assert_eq!(comma_fixed(3.5, 2), "3.50");
    }

    #[test]
    fn comma_fixed_one_decimal_groups_the_absolute_value() {
        // Expected values probed from CPython `f"{v:,.1f}"`. The negative
        // six-digit case pins the sign-first contract: grouping the formatted
        // signed value instead would render `-,123,456.7`.
        assert_eq!(comma_fixed(0.0, 1), "0.0");
        assert_eq!(comma_fixed(-123_456.7, 1), "-123,456.7");
        assert_eq!(comma_fixed(123_456.7, 1), "123,456.7");
        assert_eq!(comma_fixed(-1_234_567.8, 1), "-1,234,567.8");
        assert_eq!(comma_fixed(1_000_000.0, 1), "1,000,000.0");
        assert_eq!(comma_fixed(-999_999.9, 1), "-999,999.9");
        assert_eq!(comma_fixed(5.05, 1), "5.0");
    }

    #[test]
    fn comma_fixed_zero_precision_emits_no_decimal_point() {
        // Expected values probed from CPython `f"{v:,.0f}"` (half-to-even).
        assert_eq!(comma_fixed(1_234.5, 0), "1,234");
        assert_eq!(comma_fixed(-1_234.5, 0), "-1,234");
        assert_eq!(comma_fixed(1_235.5, 0), "1,236");
        assert_eq!(comma_fixed(999.9, 0), "1,000");
        assert_eq!(comma_fixed(1_000.0, 0), "1,000");
    }
}
