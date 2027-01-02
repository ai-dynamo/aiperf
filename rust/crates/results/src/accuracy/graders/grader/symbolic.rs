// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded exact symbolic equivalence for stripped math answers.
//!
//! The pinned oracle decides symbolic equality with SymPy (`simplify(a - b) ==
//! 0` and `Expr.equals`). This module proves the same verdicts for the
//! *algebraic* fragment without a CAS dependency: each operand is normalized to
//! a canonical Laurent polynomial over `Q` times the free abelian group on
//! primes — a rational coefficient times a product of prime powers with
//! rational exponents — and two operands are equal exactly when their canonical
//! forms are identical.
//!
//! The fragment is deliberately closed. Transcendental identities (trigonometric,
//! logarithmic, exponential), function calls other than `sqrt`/`root`, and any
//! spelling this parser cannot read abstain (`None`). An abstention is never a
//! proved inequality, so an unreadable form can only withhold credit; it can
//! never award it.
//!
//! Parser semantics follow the oracle's `_sympy_parse` priority. SymPy's
//! `parse_expr` is tried first and only reads a Python-shaped expression, where a
//! run of letters is one symbol (`ab` is `Symbol("ab")`); when that raises — a
//! backslash, a brace, a symbolic `^` operand, or juxtaposition such as `2x` —
//! the oracle falls back to `latex2sympy`, which reads juxtaposition as
//! multiplication and a letter run as a product of single-letter symbols. A bare
//! caret between closed integers does *not* raise: Python evaluates it as XOR,
//! so those abstain here.
//!
//! Every cost is bounded so model-authored text cannot stall a run: input length
//! [`MAX_INPUT`], parser depth [`MAX_DEPTH`], canonical terms [`MAX_TERMS`],
//! exponent magnitude [`MAX_POWER`], factored radicand [`MAX_FACTOR`], and
//! long-division steps [`MAX_DIVISION_STEPS`]. A crafted answer near the input
//! bound can still drive a quadratic term product, which is why the term cap
//! abstains rather than expanding.

use std::collections::{BTreeMap, BTreeSet};

use super::scalar::Rational;

/// Largest integer radicand factored into primes. A larger radicand abstains
/// rather than being treated as an opaque atom, which could prove a false
/// inequality.
const MAX_FACTOR: u64 = 1_000_000_000;
/// Largest exponent materialized by repeated multiplication.
const MAX_POWER: i32 = 64;
/// Parser recursion bound.
const MAX_DEPTH: usize = 32;
/// Input length bound.
const MAX_INPUT: usize = 4096;
/// Canonical-form term bound; a wider product abstains instead of expanding.
const MAX_TERMS: usize = 4096;
/// Long-division step bound.
const MAX_DIVISION_STEPS: usize = 256;

/// Letter runs the oracle reads as a function or a named constant rather than as
/// a product of single-letter symbols.
const RESERVED_WORDS: &[&str] = &[
    "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "abs", "max", "min", "gcd",
    "lcm", "mod", "det", "lim", "pi", "oo", "inf", "infinity", "nan", "true", "false", "sqrt",
    "root",
    // Named SymPy objects with neither `e` nor `i`, so the transcendental-letter
    // check would not catch them: `zoo - zoo` is `nan` in SymPy, not 0, and a
    // bare `gamma` is the Euler-Mascheroni constant. Abstain instead of proving
    // an equality the oracle refuses.
    "zoo", "gamma",
];

/// A reduced rational exponent with a positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Exponent {
    numerator: i32,
    denominator: i32,
}

impl Exponent {
    fn new(numerator: i32, denominator: i32) -> Option<Self> {
        if denominator == 0 {
            return None;
        }
        let divisor = gcd(numerator.unsigned_abs(), denominator.unsigned_abs());
        let (mut numerator, mut denominator) = (
            numerator / i32::try_from(divisor).ok()?,
            denominator / i32::try_from(divisor).ok()?,
        );
        if denominator < 0 {
            numerator = numerator.checked_neg()?;
            denominator = denominator.checked_neg()?;
        }
        Some(Self {
            numerator,
            denominator,
        })
    }

    fn add(self, other: Self) -> Option<Self> {
        Self::new(
            self.numerator
                .checked_mul(other.denominator)?
                .checked_add(other.numerator.checked_mul(self.denominator)?)?,
            self.denominator.checked_mul(other.denominator)?,
        )
    }

    fn subtract(self, other: Self) -> Option<Self> {
        self.add(other.negate()?)
    }

    fn multiply(self, other: Self) -> Option<Self> {
        Self::new(
            self.numerator.checked_mul(other.numerator)?,
            self.denominator.checked_mul(other.denominator)?,
        )
    }

    fn negate(self) -> Option<Self> {
        Self::new(self.numerator.checked_neg()?, self.denominator)
    }

    /// The largest integer not greater than this exponent.
    fn floor(self) -> Option<i32> {
        Some(self.numerator.div_euclid(self.denominator))
    }

    fn is_zero(self) -> bool {
        self.numerator == 0
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// Variable name to exponent. Laurent form: exponents may be negative.
type Monomial = BTreeMap<String, i32>;
/// Prime to rational exponent, always with a fractional part in `[0, 1)`.
type Radicals = BTreeMap<u32, Exponent>;

/// One canonical term: a monomial and its radical part, both fully normalized.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TermKey {
    monomial: Monomial,
    radicals: Radicals,
}

/// A canonical Laurent polynomial with radical coefficients.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Polynomial {
    terms: BTreeMap<TermKey, Rational>,
}

fn rational_add(left: Rational, right: Rational) -> Option<Rational> {
    Rational::new(
        left.numerator
            .checked_mul(right.denominator)?
            .checked_add(right.numerator.checked_mul(left.denominator)?)?,
        left.denominator.checked_mul(right.denominator)?,
    )
}

fn rational_negate(value: Rational) -> Option<Rational> {
    Rational::new(value.numerator.checked_neg()?, value.denominator)
}

fn rational_one() -> Rational {
    Rational {
        numerator: 1,
        denominator: 1,
    }
}

fn is_zero(value: Rational) -> bool {
    value.numerator == 0
}

/// `prime^exponent` as an exact rational.
fn prime_power(prime: u32, exponent: i32) -> Option<Rational> {
    if exponent.unsigned_abs() > MAX_POWER as u32 {
        return None;
    }
    let base = Rational::new(i128::from(prime), 1)?;
    let mut result = rational_one();
    for _ in 0..exponent.unsigned_abs() {
        result = result.multiply(base)?;
    }
    if exponent < 0 {
        Rational::new(result.denominator, result.numerator)
    } else {
        Some(result)
    }
}

/// Folds every integer part of a radical exponent into the rational
/// coefficient, leaving only fractional exponents in `[0, 1)`.
fn normalize_term(coefficient: Rational, radicals: Radicals) -> Option<(Rational, Radicals)> {
    let mut coefficient = coefficient;
    let mut normalized = Radicals::new();
    for (prime, exponent) in radicals {
        let whole = exponent.floor()?;
        if whole != 0 {
            coefficient = coefficient.multiply(prime_power(prime, whole)?)?;
        }
        let fractional = exponent.subtract(Exponent::new(whole, 1)?)?;
        if !fractional.is_zero() {
            normalized.insert(prime, fractional);
        }
    }
    Some((coefficient, normalized))
}

/// Prime factorization of a positive integer at most [`MAX_FACTOR`].
fn factor_primes(mut value: u64) -> Option<Vec<(u32, i32)>> {
    if value == 0 || value > MAX_FACTOR {
        return None;
    }
    let mut factors = Vec::new();
    let mut divisor = 2u64;
    while divisor * divisor <= value {
        let mut exponent = 0i32;
        while value.is_multiple_of(divisor) {
            value /= divisor;
            exponent += 1;
        }
        if exponent > 0 {
            factors.push((u32::try_from(divisor).ok()?, exponent));
        }
        divisor += if divisor == 2 { 1 } else { 2 };
    }
    if value > 1 {
        factors.push((u32::try_from(value).ok()?, 1));
    }
    Some(factors)
}

/// Prime factorization of a positive rational, with denominator primes negative.
fn factor_rational(value: Rational) -> Option<Radicals> {
    if value.numerator <= 0 || value.denominator <= 0 {
        return None;
    }
    let mut radicals = Radicals::new();
    for (part, sign) in [(value.numerator, 1i32), (value.denominator, -1i32)] {
        let magnitude = u64::try_from(part.unsigned_abs()).ok()?;
        for (prime, exponent) in factor_primes(magnitude)? {
            radicals.insert(prime, Exponent::new(exponent.checked_mul(sign)?, 1)?);
        }
    }
    Some(radicals)
}

impl Polynomial {
    fn from_term(coefficient: Rational, monomial: Monomial, radicals: Radicals) -> Option<Self> {
        let (coefficient, radicals) = normalize_term(coefficient, radicals)?;
        if is_zero(coefficient) {
            return Some(Self::default());
        }
        let mut terms = BTreeMap::new();
        terms.insert(TermKey { monomial, radicals }, coefficient);
        Some(Self { terms })
    }

    fn constant(value: Rational) -> Self {
        if is_zero(value) {
            return Self::default();
        }
        let mut terms = BTreeMap::new();
        terms.insert(
            TermKey {
                monomial: Monomial::new(),
                radicals: Radicals::new(),
            },
            value,
        );
        Self { terms }
    }

    fn variable(name: &str) -> Self {
        let mut monomial = Monomial::new();
        monomial.insert(name.to_string(), 1);
        let mut terms = BTreeMap::new();
        terms.insert(
            TermKey {
                monomial,
                radicals: Radicals::new(),
            },
            rational_one(),
        );
        Self { terms }
    }

    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// The single term of a one-term polynomial.
    fn single_term(&self) -> Option<(Rational, &TermKey)> {
        if self.terms.len() != 1 {
            return None;
        }
        self.terms.iter().next().map(|(key, value)| (*value, key))
    }

    /// The exact rational value of a constant polynomial.
    fn as_rational(&self) -> Option<Rational> {
        let (coefficient, key) = self.single_term()?;
        (key.monomial.is_empty() && key.radicals.is_empty()).then_some(coefficient)
    }

    fn add(&self, other: &Self) -> Option<Self> {
        let mut terms = self.terms.clone();
        for (key, value) in &other.terms {
            let sum = match terms.get(key) {
                Some(existing) => rational_add(*existing, *value)?,
                None => *value,
            };
            if is_zero(sum) {
                terms.remove(key);
            } else {
                terms.insert(key.clone(), sum);
            }
        }
        (terms.len() <= MAX_TERMS).then_some(Self { terms })
    }

    fn negate(&self) -> Option<Self> {
        let mut terms = BTreeMap::new();
        for (key, value) in &self.terms {
            terms.insert(key.clone(), rational_negate(*value)?);
        }
        Some(Self { terms })
    }

    fn subtract(&self, other: &Self) -> Option<Self> {
        self.add(&other.negate()?)
    }

    fn multiply(&self, other: &Self) -> Option<Self> {
        let mut terms: BTreeMap<TermKey, Rational> = BTreeMap::new();
        for (left_key, left_value) in &self.terms {
            for (right_key, right_value) in &other.terms {
                let mut monomial = left_key.monomial.clone();
                for (name, exponent) in &right_key.monomial {
                    let slot = monomial.entry(name.clone()).or_insert(0);
                    *slot = slot.checked_add(*exponent)?;
                }
                let mut radicals = left_key.radicals.clone();
                for (prime, exponent) in &right_key.radicals {
                    let combined = match radicals.get(prime) {
                        Some(existing) => existing.add(*exponent)?,
                        None => *exponent,
                    };
                    radicals.insert(*prime, combined);
                }
                let (coefficient, radicals) =
                    normalize_term(left_value.multiply(*right_value)?, radicals)?;
                if is_zero(coefficient) {
                    continue;
                }
                let monomial = monomial.into_iter().filter(|(_, e)| *e != 0).collect();
                let key = TermKey { monomial, radicals };
                let sum = match terms.get(&key) {
                    Some(existing) => rational_add(*existing, coefficient)?,
                    None => coefficient,
                };
                if is_zero(sum) {
                    terms.remove(&key);
                } else {
                    terms.insert(key, sum);
                }
                if terms.len() > MAX_TERMS {
                    return None;
                }
            }
        }
        Some(Self { terms })
    }

    fn reciprocal(&self) -> Option<Self> {
        Self::constant(rational_one()).divide(self)
    }

    fn divide(&self, divisor: &Self) -> Option<Self> {
        if divisor.is_zero() {
            return None;
        }
        if let Some((divisor_value, divisor_key)) = divisor.single_term() {
            let mut terms = BTreeMap::new();
            for (key, value) in &self.terms {
                let mut monomial = key.monomial.clone();
                for (name, exponent) in &divisor_key.monomial {
                    let slot = monomial.entry(name.clone()).or_insert(0);
                    *slot = slot.checked_sub(*exponent)?;
                }
                let mut radicals = key.radicals.clone();
                for (prime, exponent) in &divisor_key.radicals {
                    let combined = match radicals.get(prime) {
                        Some(existing) => existing.subtract(*exponent)?,
                        None => exponent.negate()?,
                    };
                    radicals.insert(*prime, combined);
                }
                let (coefficient, radicals) =
                    normalize_term(value.divide(divisor_value)?, radicals)?;
                if is_zero(coefficient) {
                    continue;
                }
                let monomial = monomial.into_iter().filter(|(_, e)| *e != 0).collect();
                terms.insert(TermKey { monomial, radicals }, coefficient);
            }
            return Some(Self { terms });
        }
        self.divide_by_polynomial(divisor)
    }

    /// Univariate long division. A nonzero remainder means the quotient is not a
    /// polynomial, so the operand abstains rather than naming a rational
    /// function this representation cannot hold.
    fn divide_by_polynomial(&self, divisor: &Self) -> Option<Self> {
        let variable = univariate_variable(self, divisor)?;
        let mut remainder = self.clone();
        let mut quotient = Self::default();
        for _ in 0..MAX_DIVISION_STEPS {
            if remainder.is_zero() {
                return Some(quotient);
            }
            let (remainder_degree, remainder_value, remainder_key) =
                remainder.leading(&variable)?;
            let (divisor_degree, divisor_value, divisor_key) = divisor.leading(&variable)?;
            if remainder_degree < divisor_degree {
                return None;
            }
            let mut monomial = remainder_key.monomial.clone();
            for (name, exponent) in &divisor_key.monomial {
                let slot = monomial.entry(name.clone()).or_insert(0);
                *slot = slot.checked_sub(*exponent)?;
            }
            let mut radicals = remainder_key.radicals.clone();
            for (prime, exponent) in &divisor_key.radicals {
                let combined = match radicals.get(prime) {
                    Some(existing) => existing.subtract(*exponent)?,
                    None => exponent.negate()?,
                };
                radicals.insert(*prime, combined);
            }
            let (coefficient, radicals) =
                normalize_term(remainder_value.divide(divisor_value)?, radicals)?;
            let monomial = monomial.into_iter().filter(|(_, e)| *e != 0).collect();
            let term = Self::from_term(coefficient, monomial, radicals)?;
            quotient = quotient.add(&term)?;
            remainder = remainder.subtract(&term.multiply(divisor)?)?;
        }
        None
    }

    /// The highest-degree term in `variable`.
    fn leading(&self, variable: &str) -> Option<(i32, Rational, &TermKey)> {
        self.terms
            .iter()
            .map(|(key, value)| {
                (
                    key.monomial.get(variable).copied().unwrap_or(0),
                    *value,
                    key,
                )
            })
            .max_by_key(|(degree, _, _)| *degree)
    }

    fn pow(&self, exponent: Rational) -> Option<Self> {
        if exponent.denominator == 1 {
            let power = exponent.numerator;
            if power.unsigned_abs() > u128::from(MAX_POWER.unsigned_abs()) {
                return None;
            }
            if power == 0 {
                return Some(Self::constant(rational_one()));
            }
            let base = if power < 0 {
                self.reciprocal()?
            } else {
                self.clone()
            };
            let mut result = Self::constant(rational_one());
            for _ in 0..power.unsigned_abs() {
                result = result.multiply(&base)?;
            }
            return Some(result);
        }
        // A fractional exponent is representable only on a closed constant: the
        // radical part absorbs `p/q` of each prime exponent.
        let (coefficient, key) = self.single_term()?;
        if !key.monomial.is_empty() {
            return None;
        }
        let ratio = Exponent::new(
            i32::try_from(exponent.numerator).ok()?,
            i32::try_from(exponent.denominator).ok()?,
        )?;
        // Every existing radical exponent is scaled too: `(\sqrt{2})^{1/2}` is
        // `2^{1/4}`, not `2^{1/2}`.
        let mut radicals = Radicals::new();
        for (prime, prime_exponent) in key.radicals.iter() {
            radicals.insert(*prime, prime_exponent.multiply(ratio)?);
        }
        for (prime, prime_exponent) in factor_rational(coefficient)? {
            let scaled = prime_exponent.multiply(ratio)?;
            let combined = match radicals.get(&prime) {
                Some(existing) => existing.add(scaled)?,
                None => scaled,
            };
            radicals.insert(prime, combined);
        }
        Self::from_term(rational_one(), Monomial::new(), radicals)
    }
}

/// The single variable both polynomials use, or `None` when they disagree or use
/// none at all.
fn univariate_variable(left: &Polynomial, right: &Polynomial) -> Option<String> {
    let mut names = BTreeSet::new();
    for polynomial in [left, right] {
        for key in polynomial.terms.keys() {
            names.extend(key.monomial.keys().cloned());
        }
    }
    if names.len() != 1 {
        return None;
    }
    names.into_iter().next()
}

/// Whether `text` juxtaposes a whole number with a fraction (`2\frac{1}{2}`).
///
/// `latex2sympy` folds a trailing `2\frac{1}{2}` into the mixed number 5/2,
/// which this module does not model; the scalar evaluator owns the closed cases,
/// so the symbolic path abstains instead of reading the juxtaposition as a
/// product. (With a factor after the fraction — `2\frac{1}{2}x` — the oracle's
/// `convert_postfix_list` folds right-to-left and never forms the mixed number,
/// so it reads `2·(1/2)·x`; abstaining is still the parity-safe choice, since
/// this module models neither reading.)
fn has_mixed_number_adjacency(text: &str) -> bool {
    let characters: Vec<char> = text.chars().collect();
    for (index, window) in characters.windows(6).enumerate() {
        if !window[0].is_ascii_digit() && window[0] != '.' {
            continue;
        }
        let rest: String = characters[index + 1..].iter().collect();
        if rest.starts_with("\\frac") || rest.starts_with("\\dfrac") || rest.starts_with("\\tfrac")
        {
            return true;
        }
    }
    false
}

/// Whether the oracle's `parse_expr` would reject this spelling, sending it to
/// `latex2sympy` semantics.
fn is_latex_mode(input: &str) -> bool {
    let characters: Vec<char> = input.chars().collect();
    for (index, character) in characters.iter().enumerate() {
        match character {
            '^' | '\\' | '{' | '}' => return true,
            _ => {}
        }
        let next = characters[index + 1..]
            .iter()
            .copied()
            .find(|character| !character.is_whitespace());
        // Juxtaposition: `2x`, `2(`, `)(`, `x(`. A space between the two does
        // not break it: `parse_expr("2 xy")` raises `SyntaxError` and the oracle
        // falls back to `latex2sympy`, which reads `2*x*y`.
        let juxtaposes = match (character, next) {
            (c, Some(next)) if c.is_ascii_digit() || *c == ')' => {
                next.is_ascii_alphabetic() || next == '(' || next == '{' || next == '\\'
            }
            _ => false,
        };
        if juxtaposes {
            return true;
        }
    }
    false
}

/// Whether a letter is directly followed by a digit (`x2`).
///
/// `parse_expr` reads that as one identifier while `latex2sympy` reads it as
/// `x*2`; the two disagree, so the fragment abstains instead of picking one.
fn has_identifier_digit_adjacency(text: &str) -> bool {
    let characters: Vec<char> = text.chars().collect();
    characters
        .windows(2)
        .any(|pair| pair[0].is_ascii_alphabetic() && pair[1].is_ascii_digit())
}

/// Compares two stripped answers under the bounded exact algebraic fragment.
///
/// `Some(true)` proves equality, `Some(false)` proves inequality, and `None`
/// abstains because at least one side is outside the fragment.
pub(super) fn equivalent(left: &str, right: &str) -> Option<bool> {
    let left = parse(left)?;
    let right = parse(right)?;
    Some(left == right)
}

fn parse(input: &str) -> Option<Polynomial> {
    if input.is_empty() || input.len() > MAX_INPUT {
        return None;
    }
    if has_mixed_number_adjacency(input) || has_identifier_digit_adjacency(input) {
        return None;
    }
    let characters: Vec<char> = input.chars().collect();
    let mut parser = Parser {
        input: &characters,
        cursor: 0,
        depth: 0,
        latex: is_latex_mode(input),
    };
    let value = parser.expression()?;
    parser.skip_whitespace();
    (parser.cursor == parser.input.len()).then_some(value)
}

struct Parser<'a> {
    input: &'a [char],
    cursor: usize,
    depth: usize,
    latex: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.input.get(self.cursor).copied()
    }

    fn skip_whitespace(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.cursor += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Option<()> {
        self.skip_whitespace();
        (self.peek() == Some(expected)).then(|| self.cursor += 1)
    }

    fn expression(&mut self) -> Option<Polynomial> {
        let mut value = self.term()?;
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some('+') => {
                    self.cursor += 1;
                    value = value.add(&self.term()?)?;
                }
                Some('-') => {
                    self.cursor += 1;
                    value = value.subtract(&self.term()?)?;
                }
                _ => return Some(value),
            }
        }
    }

    fn term(&mut self) -> Option<Polynomial> {
        let mut value = self.unary()?;
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some('*') => {
                    self.cursor += 1;
                    value = value.multiply(&self.unary()?)?;
                }
                Some('/') => {
                    self.cursor += 1;
                    value = value.divide(&self.unary()?)?;
                }
                Some('\\') if self.at_command("\\cdot") || self.at_command("\\times") => {
                    let _ = self
                        .consume_command("\\cdot")
                        .or_else(|| self.consume_command("\\times"));
                    value = value.multiply(&self.unary()?)?;
                }
                Some('\\') if self.at_command("\\div") => {
                    let _ = self.consume_command("\\div");
                    value = value.divide(&self.unary()?)?;
                }
                Some(character) if self.starts_atom(character) => {
                    value = value.multiply(&self.unary()?)?;
                }
                _ => return Some(value),
            }
        }
    }

    fn starts_atom(&self, character: char) -> bool {
        character.is_ascii_digit()
            || character == '.'
            || character.is_ascii_alphabetic()
            || character == '('
            || character == '{'
            || character == '\\'
    }

    fn unary(&mut self) -> Option<Polynomial> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        self.skip_whitespace();
        let result = match self.peek() {
            Some('+') => {
                self.cursor += 1;
                self.unary()
            }
            Some('-') => {
                self.cursor += 1;
                self.unary().and_then(|value| value.negate())
            }
            _ => self.power(),
        };
        self.depth -= 1;
        result
    }

    fn power(&mut self) -> Option<Polynomial> {
        let base = self.atom()?;
        self.skip_whitespace();
        if self.peek() != Some('^') {
            return Some(base);
        }
        self.cursor += 1;
        self.skip_whitespace();
        let braced = self.peek() == Some('{');
        let exponent = self.exponent()?.as_rational()?;
        // Python's `^` binds looser than `*`, `/`, `+` and `-` and tighter than
        // `|`, so its right operand runs to the next closing delimiter at this
        // nesting level. `parse_expr` evaluates the caret as XOR whenever that
        // whole operand stays Python ints; a free variable anywhere in it raises
        // and sends the oracle to `latex2sympy`. This fragment does not
        // implement XOR, so it abstains in the XOR case rather than crediting a
        // power the oracle rejects.
        if !braced && base.as_rational().is_some() && self.right_operand_is_closed() {
            return None;
        }
        base.pow(exponent)
    }

    /// Whether the text from the cursor to the next closing delimiter at this
    /// nesting level contains no free variable.
    fn right_operand_is_closed(&self) -> bool {
        let mut depth = 0i32;
        for character in &self.input[self.cursor..] {
            match character {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => {
                    if depth == 0 {
                        return true;
                    }
                    depth -= 1;
                }
                ',' | '|' if depth == 0 => return true,
                character if character.is_ascii_alphabetic() => return false,
                _ => {}
            }
        }
        true
    }

    /// A superscript operand: one braced group or one atom, never a product.
    fn exponent(&mut self) -> Option<Polynomial> {
        self.skip_whitespace();
        match self.peek() {
            Some('{') => {
                self.cursor += 1;
                let value = self.expression()?;
                self.expect('}')?;
                Some(value)
            }
            Some('(') => {
                self.cursor += 1;
                let value = self.expression()?;
                self.expect(')')?;
                Some(value)
            }
            _ => self.unary(),
        }
    }

    fn atom(&mut self) -> Option<Polynomial> {
        self.skip_whitespace();
        match self.peek()? {
            '(' => {
                self.cursor += 1;
                let value = self.expression()?;
                self.expect(')')?;
                Some(value)
            }
            '{' => {
                self.cursor += 1;
                let value = self.expression()?;
                self.expect('}')?;
                Some(value)
            }
            '\\' => self.command(),
            character if character.is_ascii_digit() || character == '.' => self.number(),
            character if character.is_ascii_alphabetic() => self.letters(),
            _ => None,
        }
    }

    fn at_command(&self, command: &str) -> bool {
        let remaining: String = self.input[self.cursor..]
            .iter()
            .take(command.len())
            .collect();
        remaining == command
    }

    fn consume_command(&mut self, command: &str) -> Option<()> {
        self.at_command(command)
            .then(|| self.cursor += command.chars().count())
    }

    fn command(&mut self) -> Option<Polynomial> {
        if self.consume_command("\\frac").is_some()
            || self.consume_command("\\dfrac").is_some()
            || self.consume_command("\\tfrac").is_some()
        {
            let numerator = self.group()?;
            let denominator = self.group()?;
            return numerator.divide(&denominator);
        }
        if self.consume_command("\\sqrt").is_some() {
            let index = if self.peek() == Some('[') {
                self.cursor += 1;
                let value = self.expression()?.as_rational()?;
                self.expect(']')?;
                value
            } else {
                Rational {
                    numerator: 2,
                    denominator: 1,
                }
            };
            let radicand = self.group()?;
            let exponent = Rational::new(index.denominator, index.numerator)?;
            return radicand.pow(exponent);
        }
        None
    }

    fn group(&mut self) -> Option<Polynomial> {
        self.skip_whitespace();
        match self.peek() {
            Some('{') => {
                self.cursor += 1;
                let value = self.expression()?;
                self.expect('}')?;
                Some(value)
            }
            _ => self.atom(),
        }
    }

    fn number(&mut self) -> Option<Polynomial> {
        let start = self.cursor;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.cursor += 1;
        }
        let integer: String = self.input[start..self.cursor].iter().collect();
        let mut fraction = String::new();
        if self.peek() == Some('.') {
            self.cursor += 1;
            let start = self.cursor;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.cursor += 1;
            }
            fraction = self.input[start..self.cursor].iter().collect();
        }
        if integer.is_empty() && fraction.is_empty() {
            return None;
        }
        let digits = format!("{integer}{fraction}");
        let value: i128 = digits.parse().ok()?;
        let denominator = 10i128.checked_pow(u32::try_from(fraction.len()).ok()?)?;
        Some(Polynomial::constant(Rational::new(value, denominator)?))
    }

    fn letters(&mut self) -> Option<Polynomial> {
        let start = self.cursor;
        while self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
            self.cursor += 1;
        }
        let run: String = self.input[start..self.cursor].iter().collect();
        // A multi-letter run applied to arguments is a function call: `parse_expr`
        // resolves it through SymPy's namespace (`sqrt(2)` is `sqrt(2)`, not
        // `Symbol("sqrt") * 2`). Only `sqrt`/`root` are modelled; any other call
        // is outside the fragment and abstains. A *lowercase* single letter
        // before `(` is multiplication (`x(y+1)`), which both parsers agree on;
        // an uppercase one is a SymPy namespace name (`N(2)` is the numeric
        // evaluator), so it abstains.
        if self.peek() == Some('(') {
            if run.len() > 1 {
                let lowered = run.to_ascii_lowercase();
                if matches!(lowered.as_str(), "sqrt" | "root") {
                    return self.call(&lowered);
                }
                return None;
            }
            if run.chars().next().is_some_and(char::is_uppercase) {
                return None;
            }
        }
        if self.latex {
            // `latex2sympy` reads a letter run as a product of single-letter
            // symbols, except for the named functions and constants. Return
            // **one** letter and let the term loop's juxtaposition multiply in
            // the rest: the atom a following `^` applies to is the last letter,
            // so `xy^2` is `x*y**2`, not `(x*y)**2`.
            let lowered = run.to_ascii_lowercase();
            if RESERVED_WORDS.contains(&lowered.as_str()) {
                return None;
            }
            let first = run.chars().next()?;
            if is_transcendental(first) {
                return None;
            }
            // Leave the remaining letters unconsumed for the term loop.
            self.cursor = start + 1;
            return Some(Polynomial::variable(&first.to_string()));
        }
        // `parse_expr` reads the whole run as one symbol.
        if RESERVED_WORDS.contains(&run.to_ascii_lowercase().as_str())
            || run.chars().any(is_transcendental)
        {
            return None;
        }
        Some(Polynomial::variable(&run))
    }

    fn call(&mut self, name: &str) -> Option<Polynomial> {
        self.expect('(')?;
        let first = self.expression()?;
        match name {
            "sqrt" => {
                self.expect(')')?;
                first.pow(Rational {
                    numerator: 1,
                    denominator: 2,
                })
            }
            "root" => {
                self.expect(',')?;
                let index = self.expression()?.as_rational()?;
                self.expect(')')?;
                first.pow(Rational::new(index.denominator, index.numerator)?)
            }
            _ => None,
        }
    }
}

/// Letters the oracle reads as a named constant rather than a free variable.
fn is_transcendental(letter: char) -> bool {
    matches!(letter, 'e' | 'i' | 'E' | 'I')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_identities_are_proved_and_inequalities_decided() {
        for (left, right, expected) in [
            ("(x+1)^2", "x^2+2x+1", Some(true)),
            ("x+x", "2x", Some(true)),
            ("2(x+1)", "2x+2", Some(true)),
            ("x^2-1", "(x-1)(x+1)", Some(true)),
            ("(x-1)(x-2)(x-3)", "x^3-6x^2+11x-6", Some(true)),
            ("-(x+1)", "-x-1", Some(true)),
            ("\\frac{x^2-1}{x-1}", "x+1", Some(true)),
            ("\\frac{x}{x}", "1", Some(true)),
            ("\\frac{1}{x}", "x^{-1}", Some(true)),
            ("x^2", "x^3", Some(false)),
            ("(x+1)^2", "x^2+1", Some(false)),
            ("x+x", "3x", Some(false)),
        ] {
            assert_eq!(equivalent(left, right), expected, "{left} vs {right}");
        }
    }

    #[test]
    fn radical_forms_are_canonical() {
        for (left, right, expected) in [
            ("\\sqrt{2}", "2^{1/2}", Some(true)),
            ("3\\sqrt{2}", "\\sqrt{18}", Some(true)),
            ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}", Some(true)),
            ("\\sqrt[3]{8}", "2", Some(true)),
            ("\\sqrt{2}+\\sqrt{2}", "2\\sqrt{2}", Some(true)),
            ("\\sqrt{2}\\sqrt{3}", "\\sqrt{6}", Some(true)),
            ("\\sqrt{2}", "2", Some(false)),
            ("\\sqrt{2}", "\\sqrt{3}", Some(false)),
            // A fractional power scales the existing radical exponents:
            // `sqrt(sqrt(2))` is `2^{1/4}`, never `2^{1/2}`.
            ("\\sqrt{\\sqrt{2}}", "2^{1/4}", Some(true)),
            ("\\sqrt{\\sqrt{2}}", "\\sqrt{2}", Some(false)),
            ("\\sqrt{2}^{1/2}", "2^{1/4}", Some(true)),
        ] {
            assert_eq!(equivalent(left, right), expected, "{left} vs {right}");
        }
    }

    #[test]
    fn outside_the_fragment_abstains_rather_than_guessing() {
        for (left, right) in [
            ("\\sin^2x+\\cos^2x", "1"),
            ("\\lne", "1"),
            ("e^{i\\pi}", "-1"),
            ("\\sin(x)", "s*i*n*x"),
            ("2\\frac{1}{2}x", "2.5x"),
            ("x2", "2x"),
            // A closed integer caret is Python XOR to the oracle's `parse_expr`,
            // which this fragment does not implement.
            ("2^5", "32"),
            ("-2^2", "-4"),
            ("2^3^2", "512"),
            ("(2)^3", "8"),
            ("(x)+(2^3)", "x+8"),
            // A closed XOR sub-expression inside parentheses: Python evaluates
            // `2^(3+1)` before the surrounding `+`, so the oracle reads `6+x`.
            ("(2^3+1)+x", "9+x"),
            ("(2^3+1)+x", "6+x"),
            // A multi-letter run applied to arguments is a function call, and
            // only `sqrt`/`root` are modelled.
            ("gamma(5)", "24"),
            // An uppercase single letter applied to arguments is a SymPy
            // namespace name (`N` is the numeric evaluator).
            ("N(2)+x", "2+x"),
        ] {
            assert_eq!(equivalent(left, right), None, "{left} vs {right}");
        }
    }

    #[test]
    fn symbol_runs_follow_the_oracle_parser_priority() {
        // Python-shaped input keeps a letter run as one symbol, so it is a
        // different symbol from the product of its letters.
        assert_eq!(equivalent("ab", "ab"), Some(true));
        assert_eq!(equivalent("ab", "a*b"), Some(false));
        // Juxtaposition sends the whole input to latex2sympy semantics, where a
        // run is a product of single letters.
        assert_eq!(equivalent("2ab", "2*a*b"), Some(true));
        assert_eq!(equivalent("2x", "x*2"), Some(true));
        assert_eq!(equivalent("5^{1}1", "5"), Some(true));
        // A braced superscript makes `parse_expr` raise, so the caret keeps
        // latex2sympy power semantics even without a variable.
        assert_eq!(equivalent("2^{3}", "8"), Some(true));
        assert_eq!(equivalent("10^{-3}", "0.001"), Some(true));
        // A following `+` extends Python's `^` right operand over a symbolic
        // term, so `parse_expr` raises and latex2sympy reads the power.
        assert_eq!(equivalent("2^3+x", "8+x"), Some(true));
        assert_eq!(equivalent("2^3+x", "1+x"), Some(false));
        // A function call resolves through SymPy's namespace, not to a product.
        assert_eq!(equivalent("sqrt(2)", "\\sqrt{2}"), Some(true));
        assert_eq!(equivalent("root(8,3)", "2"), Some(true));
        // A lowercase single letter before `(` is multiplication in both parsers.
        assert_eq!(equivalent("x(y+1)", "x*y+x"), Some(true));
        // latex2sympy reads a multi-letter run as a product of single letters.
        assert_eq!(equivalent("2xy", "2*x*y"), Some(true));
        assert_eq!(equivalent("(x+y)^2", "x^2+2xy+y^2"), Some(true));
    }

    #[test]
    fn hostile_input_is_bounded() {
        let deep = "(".repeat(200) + "1" + &")".repeat(200);
        assert_eq!(equivalent(&deep, "1"), None);
        let long = "x".repeat(5000);
        assert_eq!(equivalent(&long, "x"), None);
        assert_eq!(equivalent("x^999999999", "1"), None);
        assert_eq!(equivalent("0/0", "1"), None);
    }
}
