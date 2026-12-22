// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact integers beyond `i128`, for closed integer expressions only.
//!
//! The rational evaluator in [`super::scalar`] abstains on `i128` overflow.
//! Answers such as `2^{127}` or `34!` are nevertheless exact integers whose
//! equality is decidable without approximation. This module re-evaluates the
//! same text over arbitrary-precision non-negative magnitudes with a sign,
//! accepting only integer literals, parentheses, `+`, `-`, `*`, exact
//! division (a nonzero remainder leaves the integers), powers with a
//! non-negative integer exponent, and factorial marks. Decimals, roots,
//! symbols, and everything else return `None`; so does exceeding the fixed
//! size bounds, so hostile input cannot force unbounded work.

use super::scalar::{FACTORIAL_LIMIT, Mode};

/// Largest magnitude, in 32-bit limbs (about 4,900 decimal digits).
const MAX_LIMBS: usize = 512;
/// Longest input the evaluator accepts.
const MAX_INPUT: usize = 4096;
/// Deepest nesting the evaluator accepts.
const MAX_DEPTH: usize = 64;

/// A signed integer with a little-endian base-2^32 magnitude. The magnitude
/// has no high zero limbs and zero is never negative, so derived equality is
/// numeric equality.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BigInt {
    negative: bool,
    magnitude: Vec<u32>,
}

impl BigInt {
    fn from_u64(value: u64) -> Self {
        let mut magnitude = vec![value as u32, (value >> 32) as u32];
        trim(&mut magnitude);
        Self {
            negative: false,
            magnitude,
        }
    }

    /// The value as an `i128`, when it fits.
    pub(super) fn to_i128(&self) -> Option<i128> {
        if self.magnitude.len() > 4 {
            return None;
        }
        let mut value: u128 = 0;
        for limb in self.magnitude.iter().rev() {
            value = (value << 32) | u128::from(*limb);
        }
        if self.negative {
            if value <= i128::MAX as u128 + 1 {
                Some((value as i128).wrapping_neg())
            } else {
                None
            }
        } else {
            i128::try_from(value).ok()
        }
    }

    fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    fn negate(mut self) -> Self {
        if !self.is_zero() {
            self.negative = !self.negative;
        }
        self
    }

    fn add(&self, other: &Self) -> Option<Self> {
        if self.negative == other.negative {
            let magnitude = add_magnitudes(&self.magnitude, &other.magnitude);
            return bounded(Self {
                negative: self.negative,
                magnitude,
            });
        }
        match compare_magnitudes(&self.magnitude, &other.magnitude) {
            std::cmp::Ordering::Equal => Some(Self::from_u64(0)),
            std::cmp::Ordering::Greater => Some(Self {
                negative: self.negative,
                magnitude: subtract_magnitudes(&self.magnitude, &other.magnitude),
            }),
            std::cmp::Ordering::Less => Some(Self {
                negative: other.negative,
                magnitude: subtract_magnitudes(&other.magnitude, &self.magnitude),
            }),
        }
    }

    fn multiply(&self, other: &Self) -> Option<Self> {
        if self.magnitude.len() + other.magnitude.len() > MAX_LIMBS + 1 {
            return None;
        }
        let mut product = vec![0u32; self.magnitude.len() + other.magnitude.len()];
        for (i, &left) in self.magnitude.iter().enumerate() {
            let mut carry: u64 = 0;
            for (j, &right) in other.magnitude.iter().enumerate() {
                let sum = u64::from(product[i + j]) + u64::from(left) * u64::from(right) + carry;
                product[i + j] = sum as u32;
                carry = sum >> 32;
            }
            let mut k = i + other.magnitude.len();
            while carry != 0 {
                let sum = u64::from(product[k]) + carry;
                product[k] = sum as u32;
                carry = sum >> 32;
                k += 1;
            }
        }
        trim(&mut product);
        bounded(Self {
            negative: self.negative != other.negative && !product.is_empty(),
            magnitude: product,
        })
    }

    fn power(&self, exponent: &Self) -> Option<Self> {
        if exponent.negative {
            return None;
        }
        // 0, 1 and -1 stay bounded under any exponent (`1^{10^{30}}`).
        if self.magnitude.len() <= 1 && self.magnitude.first().is_none_or(|&limb| limb <= 1) {
            if self.is_zero() {
                return Some(Self::from_u64(u64::from(exponent.is_zero())));
            }
            let odd = exponent
                .magnitude
                .first()
                .is_some_and(|&limb| limb & 1 == 1);
            let one = Self::from_u64(1);
            return Some(if self.negative && odd {
                one.negate()
            } else {
                one
            });
        }
        let exponent = u32::try_from(exponent.to_i128()?).ok()?;
        // |base|^e needs about e·bits(base) bits; refuse before computing.
        let bits = self.magnitude.len() as u64 * 32;
        if self.magnitude.len() > 1 && bits * u64::from(exponent) > (MAX_LIMBS as u64 + 1) * 32 {
            return None;
        }
        let mut result = Self::from_u64(1);
        let mut base = self.clone();
        let mut remaining = exponent;
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = result.multiply(&base)?;
            }
            remaining >>= 1;
            if remaining > 0 {
                base = base.multiply(&base)?;
            }
        }
        Some(result)
    }

    /// `self / divisor` when the division is exact; `None` for a zero
    /// divisor or a nonzero remainder.
    fn divide_exact(&self, divisor: &Self) -> Option<Self> {
        if divisor.is_zero() {
            return None;
        }
        // Binary long division over the bounded magnitude.
        let bits = self.magnitude.len() * 32;
        let mut quotient = vec![0u32; self.magnitude.len()];
        let mut remainder: Vec<u32> = Vec::new();
        for bit in (0..bits).rev() {
            // remainder = remainder * 2 + bit
            let mut carry = (self.magnitude[bit / 32] >> (bit % 32)) & 1;
            for limb in &mut remainder {
                let next = *limb >> 31;
                *limb = (*limb << 1) | carry;
                carry = next;
            }
            if carry != 0 {
                remainder.push(carry);
            }
            if compare_magnitudes(&remainder, &divisor.magnitude) != std::cmp::Ordering::Less {
                remainder = subtract_magnitudes(&remainder, &divisor.magnitude);
                quotient[bit / 32] |= 1 << (bit % 32);
            }
        }
        if !remainder.is_empty() {
            return None;
        }
        trim(&mut quotient);
        Some(Self {
            negative: self.negative != divisor.negative && !quotient.is_empty(),
            magnitude: quotient,
        })
    }

    fn multifactorial(&self, step: i128) -> Option<Self> {
        let n = self.to_i128()?;
        if !(0..=FACTORIAL_LIMIT).contains(&n) {
            return None;
        }
        let mut product = Self::from_u64(1);
        let mut term = n;
        while term >= 1 {
            product = product.multiply(&Self::from_u64(term as u64))?;
            term -= step;
        }
        Some(product)
    }

    fn from_decimal(digits: &str) -> Option<Self> {
        let mut value = Self::from_u64(0);
        let ten = Self::from_u64(10);
        for digit in digits.bytes() {
            value = value
                .multiply(&ten)?
                .add(&Self::from_u64(u64::from(digit - b'0')))?;
        }
        Some(value)
    }
}

fn trim(magnitude: &mut Vec<u32>) {
    while magnitude.last() == Some(&0) {
        magnitude.pop();
    }
}

fn bounded(value: BigInt) -> Option<BigInt> {
    (value.magnitude.len() <= MAX_LIMBS).then_some(value)
}

fn compare_magnitudes(left: &[u32], right: &[u32]) -> std::cmp::Ordering {
    left.len()
        .cmp(&right.len())
        .then_with(|| left.iter().rev().cmp(right.iter().rev()))
}

fn add_magnitudes(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut sum = Vec::with_capacity(left.len().max(right.len()) + 1);
    let mut carry: u64 = 0;
    for index in 0..left.len().max(right.len()) {
        let total = u64::from(*left.get(index).unwrap_or(&0))
            + u64::from(*right.get(index).unwrap_or(&0))
            + carry;
        sum.push(total as u32);
        carry = total >> 32;
    }
    if carry != 0 {
        sum.push(carry as u32);
    }
    trim(&mut sum);
    sum
}

/// `left - right` for `left >= right`.
fn subtract_magnitudes(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut difference = Vec::with_capacity(left.len());
    let mut borrow: i64 = 0;
    for (index, &limb) in left.iter().enumerate() {
        let mut value = i64::from(limb) - i64::from(*right.get(index).unwrap_or(&0)) - borrow;
        borrow = 0;
        if value < 0 {
            value += 1 << 32;
            borrow = 1;
        }
        difference.push(value as u32);
    }
    trim(&mut difference);
    difference
}

/// Evaluate a closed integer expression in the same text and mode syntax as
/// [`super::scalar::evaluate`]. Returns `None` for anything outside the
/// integer subset or the size bounds.
pub(super) fn evaluate(input: &str, mode: Mode) -> Option<BigInt> {
    if input.len() > MAX_INPUT || !input.is_ascii() {
        return None;
    }
    let mut parser = Parser {
        input: input.as_bytes(),
        cursor: 0,
        depth: 0,
        mode,
    };
    let value = parser.expression()?;
    parser.whitespace();
    (parser.cursor == parser.input.len()).then_some(value)
}

struct Parser<'a> {
    input: &'a [u8],
    cursor: usize,
    depth: usize,
    mode: Mode,
}

impl Parser<'_> {
    fn expression(&mut self) -> Option<BigInt> {
        let mut value = self.term()?;
        loop {
            self.whitespace();
            match self.peek() {
                Some(b'+') => {
                    self.cursor += 1;
                    value = value.add(&self.term()?)?;
                }
                Some(b'-') => {
                    self.cursor += 1;
                    value = value.add(&self.term()?.negate())?;
                }
                _ => return Some(value),
            }
        }
    }

    fn term(&mut self) -> Option<BigInt> {
        let mut value = self.unary()?;
        loop {
            self.whitespace();
            if self.peek() == Some(b'*') && !self.at(b"**") {
                self.cursor += 1;
                value = value.multiply(&self.unary()?)?;
            } else if self.peek() == Some(b'/') {
                // Exact division only: a remainder leaves the integers.
                self.cursor += 1;
                value = value.divide_exact(&self.unary()?)?;
            } else {
                return Some(value);
            }
        }
    }

    fn unary(&mut self) -> Option<BigInt> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        self.whitespace();
        let result = match self.peek() {
            Some(b'+') => {
                self.cursor += 1;
                self.unary()
            }
            Some(b'-') => {
                self.cursor += 1;
                self.unary().map(BigInt::negate)
            }
            _ => self.power(),
        };
        self.depth -= 1;
        result
    }

    fn factorials(&mut self, value: BigInt) -> Option<BigInt> {
        self.whitespace();
        let mut marks = 0;
        while self.peek() == Some(b'!') {
            self.cursor += 1;
            marks += 1;
        }
        if marks == 0 {
            Some(value)
        } else {
            value.multifactorial(marks)
        }
    }

    fn power(&mut self) -> Option<BigInt> {
        let atom = self.atom()?;
        let mut value = self.factorials(atom)?;
        loop {
            self.whitespace();
            if self.at(b"**") {
                if self.mode == Mode::LatexParse {
                    return None;
                }
                self.cursor += 2;
                return value.power(&self.unary()?);
            }
            if self.peek() != Some(b'^') {
                return Some(value);
            }
            self.cursor += 1;
            match self.mode {
                Mode::LatexParse => {
                    self.whitespace();
                    let exponent = if self.peek() == Some(b'(') {
                        self.atom()?
                    } else if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                        self.literal()?
                    } else {
                        return None;
                    };
                    value = self.factorials(value.power(&exponent)?)?;
                }
                Mode::ExprParse => return value.power(&self.unary()?),
                // parse_expr reads a bare `^` between integers as XOR.
                Mode::Math => return None,
            }
        }
    }

    fn atom(&mut self) -> Option<BigInt> {
        self.whitespace();
        if self.peek() == Some(b'(') {
            self.cursor += 1;
            let value = self.expression()?;
            self.whitespace();
            if self.peek() != Some(b')') {
                return None;
            }
            self.cursor += 1;
            return Some(value);
        }
        self.literal()
    }

    /// An unsigned decimal integer literal. Python spellings allow `_`
    /// separators between digits; LaTeX reads `_` as a subscript. A decimal
    /// point or exponent marker leaves the integers.
    fn literal(&mut self) -> Option<BigInt> {
        let mut digits = String::new();
        let mut last_digit = false;
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() {
                digits.push(char::from(byte));
                last_digit = true;
            } else if byte == b'_' && last_digit && self.mode != Mode::LatexParse {
                last_digit = false;
            } else {
                break;
            }
            self.cursor += 1;
        }
        if !last_digit || matches!(self.peek(), Some(b'.' | b'e' | b'E' | b'_')) {
            return None;
        }
        BigInt::from_decimal(digits.trim_start_matches('0'))
    }

    fn at(&self, token: &[u8]) -> bool {
        self.input
            .get(self.cursor..)
            .is_some_and(|rest| rest.starts_with(token))
    }

    fn whitespace(&mut self) {
        while self.peek().is_some_and(|b| b.is_ascii_whitespace()) {
            self.cursor += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.cursor).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decimal(text: &str) -> BigInt {
        BigInt::from_decimal(text).expect("decimal literal")
    }

    #[test]
    fn exact_integers_beyond_i128() {
        let two_127 = decimal("170141183460469231731687303715884105728");
        assert_eq!(evaluate("2^(127)", Mode::LatexParse), Some(two_127.clone()));
        assert_eq!(evaluate("2^127", Mode::LatexParse), Some(two_127.clone()));
        assert_eq!(evaluate("2**127", Mode::ExprParse), Some(two_127.clone()));
        assert_eq!(
            evaluate("170141183460469231731687303715884105728", Mode::LatexParse),
            Some(two_127.clone())
        );
        assert_eq!(evaluate("2^127", Mode::Math), None);
        assert_eq!(
            evaluate("34!", Mode::LatexParse),
            Some(decimal("295232799039604140847618609643520000000"))
        );
        assert_eq!(
            evaluate(
                "1361129467683753853853498429727072845824+0",
                Mode::LatexParse
            ),
            evaluate("2^(130)", Mode::LatexParse)
        );
        assert_eq!(
            evaluate("2^(130)-2^(130)+5", Mode::LatexParse).and_then(|v| v.to_i128()),
            Some(5)
        );
        assert_eq!(
            evaluate("-(2^(127))", Mode::LatexParse).and_then(|v| v.to_i128()),
            Some(i128::MIN)
        );
        assert_ne!(
            evaluate("2^(127)", Mode::LatexParse),
            evaluate("2^(127)+1", Mode::LatexParse)
        );
        // Exact division and bounded powers of 0, 1 and -1.
        assert_eq!(
            evaluate("2^(128)/2", Mode::LatexParse),
            Some(two_127.clone())
        );
        assert_eq!(
            evaluate("((2^(200))/(2^(73)))", Mode::LatexParse),
            Some(two_127.clone())
        );
        assert_eq!(
            evaluate("1^(10^(30))", Mode::LatexParse).and_then(|v| v.to_i128()),
            Some(1)
        );
        assert_eq!(
            evaluate("(-1)^(2^(127)+1)", Mode::LatexParse).and_then(|v| v.to_i128()),
            Some(-1)
        );
        assert_eq!(
            evaluate("0^(0)", Mode::LatexParse).and_then(|v| v.to_i128()),
            Some(1)
        );
        // Outside the integer subset or the bounds: abstain.
        for text in [
            "(2^(127)+1)/2",
            "2^(127)/0",
            "1.5*2^(127)",
            "2^(-1)",
            "2^(100000)",
            "1001!",
            "x",
        ] {
            assert_eq!(evaluate(text, Mode::LatexParse), None, "{text}");
        }
    }
}
