// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded exact scalar arithmetic. Overflow or unsupported expressions abstain;
//! neither floating-point approximation nor sampled symbolic identities prove equality.

use super::pystr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rational {
    pub(super) numerator: i128,
    pub(super) denominator: i128,
}

impl Rational {
    pub(super) fn new(numerator: i128, denominator: i128) -> Option<Self> {
        if denominator == 0 {
            return None;
        }
        let divisor = gcd(numerator.checked_abs()?, denominator.checked_abs()?);
        let mut numerator = numerator / divisor;
        let mut denominator = denominator / divisor;
        if denominator < 0 {
            numerator = numerator.checked_neg()?;
            denominator = denominator.checked_neg()?;
        }
        Some(Self {
            numerator,
            denominator,
        })
    }

    fn integer(value: i128) -> Self {
        Self {
            numerator: value,
            denominator: 1,
        }
    }

    fn negate(self) -> Option<Self> {
        Self::new(self.numerator.checked_neg()?, self.denominator)
    }

    fn add(self, other: Self) -> Option<Self> {
        let common = gcd(self.denominator, other.denominator);
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        Self::new(
            self.numerator
                .checked_mul(left_scale)?
                .checked_add(other.numerator.checked_mul(right_scale)?)?,
            self.denominator.checked_mul(left_scale)?,
        )
    }

    pub(super) fn multiply(self, other: Self) -> Option<Self> {
        let a = gcd(self.numerator.checked_abs()?, other.denominator);
        let b = gcd(other.numerator.checked_abs()?, self.denominator);
        Self::new(
            (self.numerator / a).checked_mul(other.numerator / b)?,
            (self.denominator / b).checked_mul(other.denominator / a)?,
        )
    }

    /// Whether `|self - other| <= tolerance`, computed exactly; `None` on
    /// overflow.
    pub(super) fn within(self, other: Self, tolerance: Self) -> Option<bool> {
        let difference = self.add(other.negate()?)?;
        let magnitude = if difference.numerator < 0 {
            difference.negate()?
        } else {
            difference
        };
        Some(magnitude.compare(&tolerance) != std::cmp::Ordering::Greater)
    }

    pub(super) fn divide(self, other: Self) -> Option<Self> {
        self.multiply(Self::new(other.denominator, other.numerator)?)
    }

    fn power(self, exponent: Self) -> Option<Self> {
        let power = u32::try_from(exponent.numerator.checked_abs()?).ok()?;
        let index = u32::try_from(exponent.denominator).ok()?;
        if power > 128 || index > 64 {
            return None;
        }
        let value = Self::new(
            self.numerator.checked_pow(power)?,
            self.denominator.checked_pow(power)?,
        )?;
        let value = if exponent.numerator < 0 {
            Self::new(value.denominator, value.numerator)?
        } else {
            value
        };
        if index == 1 {
            Some(value)
        } else {
            Self::new(
                exact_root(value.numerator, index)?,
                exact_root(value.denominator, index)?,
            )
        }
    }

    /// Exact total order without overflow (continued-fraction comparison).
    pub(super) fn compare(&self, other: &Self) -> std::cmp::Ordering {
        // Denominators are positive by construction.
        let (mut a, mut b, mut c, mut d) = (
            self.numerator,
            self.denominator,
            other.numerator,
            other.denominator,
        );
        let mut flipped = false;
        loop {
            let (left_floor, right_floor) = (a.div_euclid(b), c.div_euclid(d));
            if left_floor != right_floor {
                let order = left_floor.cmp(&right_floor);
                return if flipped { order.reverse() } else { order };
            }
            let (left_rest, right_rest) = (a.rem_euclid(b), c.rem_euclid(d));
            let order = match (left_rest == 0, right_rest == 0) {
                (true, true) => return std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => {
                    // a/b = q + r1/b; compare r1/b with r2/d via reciprocals.
                    (a, b, c, d) = (b, left_rest, d, right_rest);
                    flipped = !flipped;
                    continue;
                }
            };
            return if flipped { order.reverse() } else { order };
        }
    }

    // Lighteval rounds non-integral atomic decimal/rational operands at precision
    // five. Keep the computation exact; do not collapse integer-vs-float types.
    pub(super) fn rounded_five(self) -> Option<i128> {
        let scaled = self.numerator.checked_mul(100_000)?;
        let quotient = scaled / self.denominator;
        let remainder = (scaled % self.denominator).checked_abs()?;
        let comparison = remainder.checked_mul(2)?.cmp(&self.denominator);
        if comparison.is_gt() || (comparison.is_eq() && quotient % 2 != 0) {
            quotient.checked_add(if scaled < 0 { -1 } else { 1 })
        } else {
            Some(quotient)
        }
    }
}

impl Rational {
    /// Precision-five rounding of a value SymPy holds as a binary float: the
    /// exact value must sit clear of a rounding tie by a relative margin far
    /// above double-precision error, or the outcome is refused.
    pub(super) fn rounded_five_clear(self) -> Option<i128> {
        let scaled = self.numerator.checked_mul(100_000)?;
        let remainder = scaled.rem_euclid(self.denominator);
        let distance = remainder
            .checked_mul(2)?
            .checked_sub(self.denominator)?
            .checked_abs()?;
        let magnitude = scaled
            .div_euclid(self.denominator)
            .checked_abs()?
            .checked_add(1)?;
        let margin = self.denominator.checked_mul(2)?.checked_mul(magnitude)?;
        if distance.checked_mul(1_000_000_000)? < margin {
            return None;
        }
        self.rounded_five()
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The largest operand a factorial evaluates; beyond it the product is far
/// outside every bounded representation and the comparison abstains.
pub(super) const FACTORIAL_LIMIT: i128 = 1000;

/// The `step`-fold multifactorial `n!…!` = `n·(n-step)·(n-2·step)·…`, ending
/// at the last positive term, with `0!…! = 1`. One mark is the factorial, two
/// the double factorial (`3!! = 3`, SymPy's `factorial2`), and so on.
///
/// This is the mathematical reading in every mode. latex2sympy reads `n!!` as
/// the nested `(n!)!` (`3!! = 720`); that oracle reading is an adjudicated
/// oracle defect, not a parse this evaluator reproduces.
fn multifactorial(value: Rational, step: i128) -> Option<Rational> {
    if value.denominator != 1 || !(0..=FACTORIAL_LIMIT).contains(&value.numerator) {
        return None;
    }
    let mut product: i128 = 1;
    let mut term = value.numerator;
    while term >= 1 {
        product = product.checked_mul(term)?;
        term -= step;
    }
    Some(Rational::integer(product))
}

fn exact_root(value: i128, index: u32) -> Option<i128> {
    // The pinned latex parser's principal-root behavior rejects negative cube
    // roots as real -2. Zero/unsupported indices must never manufacture a value.
    if value < 0 || index == 0 || index > 64 {
        return None;
    }
    if value <= 1 || index == 1 {
        return Some(value);
    }
    let (mut low, mut high) = (0, value);
    while low <= high {
        let mid = low + (high - low) / 2;
        match mid.checked_pow(index) {
            Some(power) if power == value => return Some(mid),
            Some(power) if power < value => low = mid.checked_add(1)?,
            _ => high = mid.checked_sub(1)?,
        }
    }
    None
}

/// Which parser semantics the scalar evaluator mirrors. The oracle reads the
/// same syntax differently per comparison path; the caller names its owner.
/// In every mode a run of `k` factorial marks is the `k`-fold multifactorial.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// The oracle's `_sympy_parse`: `parse_expr` first. Bare `^` between
    /// integer operands is XOR; the evaluator abstains rather than implementing
    /// it. Pure Unicode numeric literals fold to ASCII; Unicode digits inside
    /// arithmetic are unparseable.
    Math,
    /// Lighteval `extract_expr`: `parse_expr` with `^` rewritten to `**`
    /// (power). No Unicode folding.
    ExprParse,
    /// Lighteval boxed/environment extraction: `latex2sympy`. `^` is power,
    /// and a factorial after a superscript applies to the power. No Unicode
    /// folding.
    LatexParse,
}

/// Evaluate a fully consumed closed expression within fixed size/depth bounds.
pub(super) fn evaluate(input: &str, mode: Mode) -> Option<Rational> {
    if input.len() > 4096 {
        return None;
    }
    let folded;
    let input = if mode == Mode::Math
        && input
            .chars()
            .any(|c| pystr::decimal(c).is_some() && !c.is_ascii_digit())
    {
        // The oracle parses pure Unicode numeric literals but fails Unicode
        // digits inside arithmetic; fold only the pure-literal shape.
        if !is_pure_numeric_literal(input) {
            return None;
        }
        folded = pystr::ascii_decimal_spelling(input);
        folded.as_str()
    } else if mode == Mode::Math || input.is_ascii() {
        input
    } else if input.chars().any(|c| pystr::decimal(c).is_some()) {
        // The lighteval parse paths reject non-ASCII digits.
        return None;
    } else {
        input
    };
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

/// Whether the input is a single numeric literal in CPython's float grammar:
/// optional sign, digits/underscores, at most one decimal point, at most one
/// exponent marker. Interior operators or constructs are rejected.
fn is_pure_numeric_literal(input: &str) -> bool {
    let rest = pystr::strip(input);
    let rest = rest.strip_prefix(['+', '-']).unwrap_or(rest);
    if rest.is_empty() {
        return false;
    }
    let mut seen_dot = false;
    let mut seen_exponent = false;
    let mut characters = rest.chars().peekable();
    while let Some(c) = characters.next() {
        if pystr::decimal(c).is_some() || c == '_' {
            continue;
        }
        if c == '.' && !seen_dot && !seen_exponent {
            seen_dot = true;
            continue;
        }
        if matches!(c, 'e' | 'E') && !seen_exponent {
            seen_exponent = true;
            if matches!(characters.peek(), Some('+' | '-')) {
                characters.next();
            }
            continue;
        }
        return false;
    }
    true
}

struct Parser<'a> {
    input: &'a [u8],
    cursor: usize,
    depth: usize,
    mode: Mode,
}

impl Parser<'_> {
    fn expression(&mut self) -> Option<Rational> {
        let mut value = self.term()?;
        loop {
            self.whitespace();
            match self.peek() {
                Some(b'+') => {
                    self.cursor += 1;
                    value = value.add(self.term()?)?;
                }
                Some(b'-') => {
                    self.cursor += 1;
                    value = value.add(self.term()?.negate()?)?;
                }
                _ => return Some(value),
            }
        }
    }

    fn term(&mut self) -> Option<Rational> {
        let mut value = self.unary()?;
        loop {
            self.whitespace();
            match self.peek() {
                Some(b'*') => {
                    self.cursor += 1;
                    value = value.multiply(self.unary()?)?;
                }
                Some(b'/') => {
                    self.cursor += 1;
                    value = value.divide(self.unary()?)?;
                }
                _ => return Some(value),
            }
        }
    }

    fn unary(&mut self) -> Option<Rational> {
        self.depth += 1;
        if self.depth > 64 {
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
                self.unary()?.negate()
            }
            _ => self.power(),
        };
        self.depth -= 1;
        result
    }

    /// A run of postfix factorial marks applied to `value` as one
    /// multifactorial (`n!!` is the double factorial, not `(n!)!`).
    fn factorials(&mut self, value: Rational) -> Option<Rational> {
        self.whitespace();
        let mut marks = 0;
        while self.peek() == Some(b'!') {
            self.cursor += 1;
            marks += 1;
        }
        if marks == 0 {
            Some(value)
        } else {
            multifactorial(value, marks)
        }
    }

    fn power(&mut self) -> Option<Rational> {
        let atom = self.atom()?;
        let mut value = self.factorials(atom)?;
        loop {
            self.whitespace();
            if self.input.get(self.cursor..)?.starts_with(b"**") {
                // latex2sympy has no `**` operator.
                if self.mode == Mode::LatexParse {
                    return None;
                }
                self.cursor += 2;
                return value.power(self.unary()?);
            }
            if self.peek() != Some(b'^') {
                return Some(value);
            }
            self.cursor += 1;
            match self.mode {
                // LaTeX superscripts bind one group or number and chain to the
                // left: `2^3^2` = (2^3)^2; `2^-1` and `2^(3)` do not parse. A
                // factorial after a superscript sits on the baseline and
                // applies to the power: `2^3!` = (2^3)!, `3!^2` = (3!)^2.
                Mode::LatexParse => {
                    let exponent = self.latex_exponent()?;
                    value = self.factorials(value.power(exponent)?)?;
                }
                // Lighteval rewrites `^` to Python's right-associative `**`.
                Mode::ExprParse => return value.power(self.unary()?),
                // parse_expr reads a bare `^` between integers as XOR; abstain.
                // Other operands fall to latex2sympy's power; chains abstain.
                Mode::Math => {
                    let exponent = self.unary()?;
                    if value.denominator == 1 && exponent.denominator == 1 {
                        return None;
                    }
                    self.whitespace();
                    if self.peek() == Some(b'^')
                        || self.input.get(self.cursor..)?.starts_with(b"**")
                    {
                        return None;
                    }
                    return value.power(exponent);
                }
            }
        }
    }

    /// A latex2sympy superscript: a braced group (rendered as parentheses by
    /// `latex_to_expression`) or an unsigned number literal.
    fn latex_exponent(&mut self) -> Option<Rational> {
        self.whitespace();
        if self.peek() == Some(b'(') {
            return self.atom();
        }
        if self.peek().is_some_and(|b| b.is_ascii_digit() || b == b'.') {
            return self.atom();
        }
        None
    }

    fn atom(&mut self) -> Option<Rational> {
        self.whitespace();
        if self.peek() == Some(b'(') {
            self.cursor += 1;
            let value = self.expression()?;
            self.consume(b')')?;
            return Some(value);
        }
        if self.input.get(self.cursor..)?.starts_with(b"sqrt(") {
            self.cursor += 5;
            let value = self.expression()?;
            self.consume(b')')?;
            return value.power(Rational::new(1, 2)?);
        }
        if self.input.get(self.cursor..)?.starts_with(b"root(") {
            self.cursor += 5;
            // SymPy `root(arg, n)`: the value comes first.
            let value = self.expression()?;
            self.consume(b',')?;
            let index = self.expression()?;
            self.consume(b')')?;
            return value.power(Rational::integer(1).divide(index)?);
        }
        let start = self.cursor;
        // Python literals allow `_` digit separators; in LaTeX `_` is a
        // subscript (`52_8` is not 528), so the LaTeX parse refuses it.
        let latex = self.mode == Mode::LatexParse;
        let separator = move |b: u8| b == b'_' && !latex;
        while self
            .peek()
            .is_some_and(|b| b.is_ascii_digit() || separator(b))
        {
            self.cursor += 1;
        }
        if self.peek() == Some(b'.') {
            self.cursor += 1;
            while self
                .peek()
                .is_some_and(|b| b.is_ascii_digit() || separator(b))
            {
                self.cursor += 1;
            }
        }
        let mantissa_end = self.cursor;
        let mut exponent = 0i32;
        // latex2sympy reads `e` as Euler's number, never an exponent marker.
        if self.mode != Mode::LatexParse && matches!(self.peek(), Some(b'e' | b'E')) {
            self.cursor += 1;
            let exp_start = self.cursor;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.cursor += 1;
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.cursor += 1;
            }
            exponent = std::str::from_utf8(&self.input[exp_start..self.cursor])
                .ok()?
                .parse()
                .ok()?;
        }
        let literal = std::str::from_utf8(&self.input[start..mantissa_end]).ok()?;
        let (integer, fractional) = literal.split_once('.').unwrap_or((literal, ""));
        if integer.is_empty() && fractional.is_empty() {
            return None;
        }
        let normalize = |digits: &str| -> Option<String> {
            if digits.is_empty() {
                Some(String::new())
            } else {
                pystr::integer_spelling(digits).map(|_| digits.replace('_', ""))
            }
        };
        let integer = normalize(integer)?;
        let fractional = normalize(fractional)?;
        let numerator: i128 = format!("{integer}{fractional}").parse().ok()?;
        let exponent = exponent.checked_sub(i32::try_from(fractional.len()).ok()?)?;
        if exponent >= 0 {
            Rational::new(
                numerator.checked_mul(10i128.checked_pow(exponent as u32)?)?,
                1,
            )
        } else {
            Rational::new(
                numerator,
                10i128.checked_pow(exponent.checked_neg()? as u32)?,
            )
        }
    }

    fn consume(&mut self, byte: u8) -> Option<()> {
        self.whitespace();
        if self.peek()? != byte {
            return None;
        }
        self.cursor += 1;
        Some(())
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

    #[test]
    fn exact_scalars_and_conservative_abstention() {
        for (expression, numerator, denominator) in [
            ("2+3", 5, 1),
            ("1/3+1/6", 1, 2),
            ("2^(1/2)", 0, 0),
            ("sqrt(4)", 2, 1),
            ("root(8,3)", 2, 1),
            ("root(16,4)", 2, 1),
            ("٤٢", 42, 1),
            ("1_0/2", 5, 1),
            ("2**(3)", 8, 1),
            ("3!!", 3, 1),
            ("4!!", 8, 1),
            ("5!", 120, 1),
            ("(3!)!", 720, 1),
            ("3!!!", 3, 1),
            ("7!!!", 28, 1),
            ("0!!!", 1, 1),
            ("33!", 8_683_317_618_811_886_495_518_194_401_280_000_000, 1),
            ("1.5^2", 9, 4),
        ] {
            assert_eq!(
                evaluate(expression, Mode::Math),
                Rational::new(numerator, denominator),
                "{expression}"
            );
        }
        for expression in [
            "1/0",
            "root(8,0)",
            "root(3,-8)",
            "x+x",
            "1__0",
            "1e2147483647",
            "1e-2147483648",
            "170141183460469231731687303715884105727+1",
            // Oracle parse_expr reads bare `^` between integers as XOR; abstain.
            "2^3",
            "-2^2",
            "2^3^2",
            // No implicit multiplication, whatever the oracle makes of it.
            "2(3)",
            // Unicode digits inside arithmetic are unparseable to the oracle.
            "٢+٣",
            "١/٢",
            // Beyond i128: the scalar evaluator abstains (see `bigint`).
            "34!",
        ] {
            assert_eq!(evaluate(expression, Mode::Math), None, "{expression}");
        }
        assert_eq!(evaluate(&"(".repeat(1000), Mode::Math), None);
    }

    #[test]
    fn lighteval_parse_modes_differ_from_math() {
        // Lighteval's extract_expr rewrites `^` to `**` (power); latex2sympy
        // reads power as well. Both reject Unicode digits.
        assert_eq!(
            evaluate("2^3", Mode::ExprParse),
            Rational::new(8, 1),
            "expr power"
        );
        assert_eq!(
            evaluate("2^3", Mode::LatexParse),
            Rational::new(8, 1),
            "latex power"
        );
        // `3!!` is the double factorial in every mode (latex2sympy's nested
        // `(3!)! = 720` is an adjudicated oracle defect).
        assert_eq!(evaluate("3!!", Mode::ExprParse), Rational::new(3, 1));
        assert_eq!(evaluate("3!!", Mode::LatexParse), Rational::new(3, 1));
        assert_eq!(evaluate("3!!^2", Mode::LatexParse), Rational::new(9, 1));
        // A baseline factorial after a superscript applies to the power.
        assert_eq!(evaluate("2^1!", Mode::LatexParse), Rational::new(2, 1));
        assert_eq!(evaluate("2^3!", Mode::LatexParse), Rational::new(40320, 1));
        assert_eq!(evaluate("3!^2", Mode::LatexParse), Rational::new(36, 1));
        assert_eq!(evaluate("2**3!", Mode::ExprParse), Rational::new(64, 1));
        // latex2sympy superscripts: one group or number, left-associative;
        // `**`, `^-1`, and `^(3)` do not parse.
        assert_eq!(evaluate("2^3^2", Mode::LatexParse), Rational::new(64, 1));
        assert_eq!(evaluate("2^3^2", Mode::ExprParse), Rational::new(512, 1));
        assert_eq!(evaluate("2^10", Mode::LatexParse), Rational::new(1024, 1));
        assert_eq!(evaluate("2^(-1)", Mode::LatexParse), Rational::new(1, 2));
        assert_eq!(evaluate("2^-1", Mode::LatexParse), None);
        assert_eq!(evaluate("2**3", Mode::LatexParse), None);
        assert_eq!(evaluate("1e3", Mode::LatexParse), None);
        assert_eq!(evaluate("52_8", Mode::LatexParse), None);
        assert_eq!(evaluate("1_0", Mode::ExprParse), Rational::new(10, 1));
        assert_eq!(evaluate("٤٢", Mode::ExprParse), None);
        assert_eq!(evaluate("٤٢", Mode::LatexParse), None);
    }
}
