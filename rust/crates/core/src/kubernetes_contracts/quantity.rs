// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small exact rational quantities for ResourceQuota arithmetic.
//!
//! No tolerance is involved: decimal/scientific CPU quantities and decimal or
//! binary memory quantities remain exact through addition, multiplication and
//! subtraction. Overflow or an unsupported spelling makes the affected check
//! unevaluable instead of silently rounding capacity.

use std::cmp::Ordering;

/// A normalized rational number with a positive denominator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Quantity {
    numerator: i128,
    denominator: i128,
}

impl Default for Quantity {
    fn default() -> Self {
        Self::zero()
    }
}

impl Quantity {
    /// Exact zero.
    pub const fn zero() -> Self {
        Self {
            numerator: 0,
            denominator: 1,
        }
    }

    /// Construct a normalized fraction, rejecting overflow-prone identities.
    fn new(numerator: i128, denominator: i128) -> Option<Self> {
        if denominator <= 0 || numerator == i128::MIN {
            return None;
        }
        if numerator == 0 {
            return Some(Self::zero());
        }
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128) as i128;
        Some(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    /// Whether this value is exactly zero.
    pub fn is_zero(self) -> bool {
        self.numerator == 0
    }

    /// Whether this value is negative.
    pub fn is_negative(self) -> bool {
        self.numerator < 0
    }

    /// Exact checked addition.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        let numerator = self
            .numerator
            .checked_mul(other.denominator)?
            .checked_add(other.numerator.checked_mul(self.denominator)?)?;
        let denominator = self.denominator.checked_mul(other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Exact checked subtraction.
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        let numerator = self
            .numerator
            .checked_mul(other.denominator)?
            .checked_sub(other.numerator.checked_mul(self.denominator)?)?;
        let denominator = self.denominator.checked_mul(other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Exact checked multiplication by an integer.
    pub fn checked_mul(self, factor: i128) -> Option<Self> {
        Self::new(self.numerator.checked_mul(factor)?, self.denominator)
    }

    /// Exact checked ordering.
    fn compare(self, other: Self) -> Option<Ordering> {
        Some(self.checked_sub(other)?.numerator.cmp(&0))
    }

    /// The smaller value, or `None` when comparison overflows.
    pub fn checked_min(self, other: Self) -> Option<Self> {
        Some(match self.compare(other)? {
            Ordering::Greater => other,
            Ordering::Equal | Ordering::Less => self,
        })
    }

    /// The larger value, or `None` when comparison overflows.
    pub fn checked_max(self, other: Self) -> Option<Self> {
        Some(match self.compare(other)? {
            Ordering::Less => other,
            Ordering::Equal | Ordering::Greater => self,
        })
    }

    /// Exact greater-than comparison.
    pub fn checked_gt(self, other: Self) -> Option<bool> {
        Some(self.compare(other)? == Ordering::Greater)
    }

    /// Construct from exact nanounits, refusing overflow.
    pub fn from_nanounits(value: i128) -> Option<Self> {
        Self::new(value, 1_000_000_000)
    }

    /// Convert to a signed 64-bit integer, refusing fractions or overflow.
    pub fn to_i64(self) -> Option<i64> {
        if self.denominator == 1 {
            i64::try_from(self.numerator).ok()
        } else {
            None
        }
    }

    /// Convert to exact nanounits, refusing sub-nanounit precision or overflow.
    pub fn to_nanounits(self) -> Option<i128> {
        let scaled = self.checked_mul(1_000_000_000)?;
        (scaled.denominator == 1).then_some(scaled.numerator)
    }

    /// Convert only for the established human-readable diagnostic, never for
    /// the quota decision itself.
    pub fn to_f64(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
}

/// Greatest common divisor for normalization.
fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

/// Ten to a bounded positive power.
fn pow10(exponent: u32) -> Option<i128> {
    let mut value = 1i128;
    for _ in 0..exponent {
        value = value.checked_mul(10)?;
    }
    Some(value)
}

/// Parse decimal/scientific notation.
fn decimal(value: &str) -> Option<Quantity> {
    let (negative, unsigned) = match value.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    let exponent_at = unsigned.find(['e', 'E']);
    let (mantissa, exponent) = match exponent_at {
        Some(index) => (
            &unsigned[..index],
            unsigned[index + 1..].parse::<i32>().ok()?,
        ),
        None => (unsigned, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if (whole.is_empty() && fraction.is_empty())
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let digits = format!("{whole}{fraction}");
    let unsigned_numerator = digits.parse::<i128>().ok()?;
    if unsigned_numerator == 0 {
        return Some(Quantity::zero());
    }
    // Beyond this range the corresponding power cannot fit i128. Bounding the
    // loop also keeps peer-supplied exponent strings from becoming CPU work.
    if exponent.unsigned_abs() > 38 {
        return None;
    }
    let numerator = if negative {
        unsigned_numerator.checked_neg()?
    } else {
        unsigned_numerator
    };
    let mut denominator = pow10(fraction.len().try_into().ok()?)?;
    let mut numerator = numerator;
    if exponent >= 0 {
        numerator = numerator.checked_mul(pow10(exponent as u32)?)?;
    } else {
        denominator = denominator.checked_mul(pow10(exponent.unsigned_abs())?)?;
    }
    Quantity::new(numerator, denominator)
}

/// Parse CPU cores exactly, including n/u/m suffixes.
pub fn cpu(value: &str) -> Option<Quantity> {
    if value.is_empty() {
        return Some(Quantity::zero());
    }
    for (suffix, denominator) in [("n", 1_000_000_000), ("u", 1_000_000), ("m", 1_000)] {
        if let Some(number) = value.strip_suffix(suffix) {
            return decimal(number)?.checked_div(denominator);
        }
    }
    decimal(value)
}

impl Quantity {
    /// Exact division by a positive integer.
    fn checked_div(self, divisor: i128) -> Option<Self> {
        if divisor <= 0 {
            return None;
        }
        Self::new(self.numerator, self.denominator.checked_mul(divisor)?)
    }
}

/// Parse memory bytes exactly, preserving binary and decimal suffixes.
pub fn memory_bytes(value: &str) -> Option<Quantity> {
    let value = value.trim();
    if value.is_empty() {
        return Some(Quantity::zero());
    }
    for (suffix, multiplier) in [
        ("Ki", 1i128 << 10),
        ("Mi", 1i128 << 20),
        ("Gi", 1i128 << 30),
        ("Ti", 1i128 << 40),
        ("Pi", 1i128 << 50),
        ("Ei", 1i128 << 60),
        ("k", 1_000),
        ("K", 1_000),
        ("M", 1_000_000),
        ("G", 1_000_000_000),
        ("T", 1_000_000_000_000),
        ("P", 1_000_000_000_000_000),
        ("E", 1_000_000_000_000_000_000),
    ] {
        if let Some(number) = value.strip_suffix(suffix) {
            return decimal(number)?.checked_mul(multiplier);
        }
    }
    for (suffix, denominator) in [("m", 1_000), ("u", 1_000_000), ("n", 1_000_000_000)] {
        if let Some(number) = value.strip_suffix(suffix) {
            return decimal(number)?.checked_div(denominator);
        }
    }
    decimal(value)
}

/// Parse any Kubernetes DecimalSI, BinarySI, or decimal-exponent quantity.
///
/// Unlike the CPU and memory convenience parsers, empty and surrounding-space
/// spellings are refused. This is the strict lexical boundary used by exact
/// canonical-resource comparisons.
pub fn parse(value: &str) -> Option<Quantity> {
    if value.is_empty() || value.len() > 80 || value.trim() != value {
        return None;
    }
    if let Some(prefix) = value.strip_suffix("Ei") {
        if prefix.contains(['e', 'E']) {
            return None;
        }
    } else if let Some(index) = value.find(['e', 'E']) {
        let exponent = &value[index + 1..];
        if !exponent.is_empty() {
            let digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
        }
    }
    memory_bytes(value)
}

/// Convert a quantity to exact nanounits, refusing sub-nanounit precision.
pub fn nanounits(value: &str) -> Option<i128> {
    parse(value)?.to_nanounits()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact accumulation is independent of multiplication/addition order.
    #[test]
    fn exact_full_cpu_has_no_residue() {
        let controller = cpu("75m")
            .unwrap()
            .checked_add(cpu("25m").unwrap())
            .unwrap();
        let worker = cpu("3350m").unwrap();
        let planned = controller
            .checked_add(worker.checked_mul(26).unwrap())
            .unwrap();
        let mut existing = controller;
        for _ in 0..26 {
            existing = existing.checked_add(worker).unwrap();
        }
        assert_eq!(planned, existing);
        assert!(!planned.checked_sub(existing).unwrap().is_negative());
        assert!(planned.checked_sub(existing).unwrap().is_zero());

        let tenth = cpu("100m").unwrap();
        let planned = tenth
            .checked_mul(2)
            .unwrap()
            .checked_add(tenth.checked_mul(10).unwrap())
            .unwrap();
        let mut existing = Quantity::zero();
        for _ in 0..12 {
            existing = existing.checked_add(tenth).unwrap();
        }
        assert_eq!(planned, existing);
    }

    /// API-canonical spellings agree at nanounit precision.
    #[test]
    fn exact_decimal_binary_and_exponent_forms_agree() {
        for (a, b) in [
            ("1000m", "1"),
            ("1500m", "1.5"),
            ("1000000000", "1G"),
            ("1073741824", "1Gi"),
            ("1.5Gi", "1610612736"),
            ("1e3", "1k"),
            ("1E3", "1k"),
            ("1E-3", "1m"),
            ("1E", "1000000000000000000"),
            ("1Ei", "1152921504606846976"),
            ("1u", "1000n"),
        ] {
            assert_eq!(nanounits(a), nanounits(b), "{a} != {b}");
            assert!(nanounits(a).is_some());
        }
        assert_ne!(nanounits("1G"), nanounits("1Gi"));
        assert_ne!(nanounits("1000m"), nanounits("1001m"));
    }

    /// Malformed, overflowing, and sub-nanounit values fail closed.
    #[test]
    fn malformed_overflow_and_subnanounit_values_refuse() {
        for value in [
            "",
            ".",
            "+",
            "1.2.3",
            "1m-extra",
            "1e3m",
            "1e3k",
            "1e3Ei",
            "1E3Ei",
            "1e-3Ei",
            "NaN",
            "1e100",
            "1e-100",
            "1e-10",
            "99999999999999999999999999999999999999999",
        ] {
            assert_eq!(nanounits(value), None, "{value}");
        }
    }

    /// Suffixes and scientific notation retain their exact values.
    #[test]
    fn quantity_spellings_are_exact() {
        assert_eq!(parse("1e3").unwrap().to_i64(), Some(1000));
        assert_eq!(parse("1000m").unwrap().to_i64(), Some(1));
        assert_eq!(parse("1.5").unwrap().to_i64(), None);
        assert_eq!(cpu("1e3m").unwrap(), cpu("1").unwrap());
        assert_eq!(
            cpu("1n").unwrap().checked_mul(1_000_000_000).unwrap(),
            cpu("1").unwrap()
        );
        assert_eq!(
            memory_bytes("512Mi").unwrap(),
            memory_bytes("536870912").unwrap()
        );
        assert_eq!(
            memory_bytes("1E").unwrap(),
            memory_bytes("1000000000000000000").unwrap()
        );
        assert_eq!(
            memory_bytes("1288490188800m").unwrap(),
            memory_bytes("1.2Gi").unwrap()
        );
        assert!(cpu("NaN").is_none());
        assert!(cpu("1e999999999").is_none());
    }
}
