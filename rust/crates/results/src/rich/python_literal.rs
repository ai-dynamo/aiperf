// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPython `ast.literal_eval` accept/reject parity for the shapes reachable
//! through console-markup `@`-tag metadata (rich 14.1.0 `markup.render`
//! validates `[@handler=parameters]` with `literal_eval` on close and raises
//! `MarkupError` on any failure). Only the verdict matters here — the parsed
//! value is a style span the plain-text sweep render never displays.
//!
//! Probe-locked against CPython 3.12.10 (`ast.literal_eval`):
//!
//! - Tuples, lists, dicts, sets nest; a trailing comma is allowed; `(x)` is a
//!   parenthesized value, `(x,)` a one-tuple, `()` the empty tuple.
//! - Constants: `None`, `True`, `False`, `...` (the name `Ellipsis` is
//!   REJECTED), strings, bytes, and numbers. Adjacent string literals
//!   concatenate at the parser level (`'a' 'b'` is accepted).
//! - String prefixes are any-case combos of `r`, `u`, `b` (with `rb`/`br`);
//!   `f` prefixes are rejected (joined strings). Bytes literals may only
//!   contain ASCII. Unknown backslash escapes are accepted, matching
//!   CPython's tokenizer.
//! - Numbers follow CPython's tokenizer: decimal ints reject leading zeros
//!   (`007` errors), underscores must sit between digits, `0x`/`0o`/`0b`
//!   forms, floats (`1.`, `.5`, `1e-3`), and a `j`/`J` suffix for complex.
//! - A single unary `+`/`-` applies to a number constant only (`--1`
//!   errors). One binary `+`/`-` is accepted ONLY to build a complex number:
//!   the left side must be a non-complex number and the right side complex
//!   (`1+2j` and `2-1j` accepted; `1+2`, `1j+2`, `1j+2j` rejected).
//! - `set()` (an argument-less call to `set`) yields the empty set — the one
//!   call CPython allows. Every other name or call is rejected.
//! - Set elements and dict keys must be hashable: a list, dict, or set in
//!   either position fails (`({{'a': 1}},)` raises `TypeError`).
//!
//! # Documented bound
//!
//! This evaluator reproduces CPython's accept/reject verdicts for the
//! standard literal forms above. Exotic lexical forms — raw strings whose
//! contents include quote escapes, mixed string/bytes implicit
//! concatenation, duplicate string prefixes, and nested-parenthesized unary
//! complex numbers — may render where the oracle poisons or poison where
//! the oracle renders. Those forms are reachable only through deliberately
//! crafted Rich handler tags inside authored sweep variation values, and a
//! full CPython tokenizer port is disproportionate to the risk.

/// Whitespace CPython's tokenizer skips between tokens.
const TOKEN_WHITESPACE: [char; 6] = [' ', '\t', '\n', '\r', '\x0b', '\x0c'];

/// Deepest container nesting accepted before erroring out. CPython's own
/// recursion limit raises well before pathological nesting matters; the cap
/// keeps this evaluator total.
const MAX_DEPTH: usize = 100;

/// True when `ast.literal_eval(text)` would succeed.
pub fn python_literal_ok(text: &str) -> bool {
    let mut parser = Parser {
        chars: text,
        position: 0,
    };
    parser.skip_whitespace();
    let ok = parser.parse_value(0).is_some();
    if !ok {
        return false;
    }
    parser.skip_whitespace();
    parser.is_done()
}

/// Whether a parsed value may sit in a dict-key or set-element position
/// (CPython hashes it and raises `TypeError` when it cannot).
#[derive(Clone, Copy, Eq, PartialEq)]
enum Hashable {
    /// Numbers, strings, bytes, booleans, `None`, `...`, and tuples whose
    /// elements are all hashable.
    Yes,
    /// Lists, dicts, sets, and tuples containing any of those.
    No,
}

impl Hashable {
    fn and(self, other: Hashable) -> Hashable {
        if self == Hashable::No || other == Hashable::No {
            Hashable::No
        } else {
            Hashable::Yes
        }
    }
}

struct Parser<'a> {
    chars: &'a str,
    position: usize,
}

impl Parser<'_> {
    fn is_done(&self) -> bool {
        self.position >= self.chars.len()
    }

    fn peek(&self) -> Option<char> {
        self.chars[self.position..].chars().next()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars[self.position..].chars().nth(offset)
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek()?;
        self.position += character.len_utf8();
        Some(character)
    }

    fn skip_whitespace(&mut self) {
        while let Some(character) = self.peek() {
            if TOKEN_WHITESPACE.contains(&character) {
                self.position += character.len_utf8();
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, expected: char) -> Option<()> {
        if self.peek() == Some(expected) {
            self.bump();
            Some(())
        } else {
            None
        }
    }

    /// Parse one value; `None` on any deviation from the grammar.
    fn parse_value(&mut self, depth: usize) -> Option<Hashable> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_whitespace();
        let character = self.peek()?;
        match character {
            '(' => self.parse_parenthesized(depth),
            '[' => self.parse_list(depth),
            '{' => self.parse_braced(depth),
            '\'' | '"' => self.parse_strings().map(|()| Hashable::Yes),
            '+' | '-' | '0'..='9' => self.parse_number_expr().map(|()| Hashable::Yes),
            '.' => {
                if self.peek_at(1) == Some('.') && self.peek_at(2) == Some('.') {
                    self.bump();
                    self.bump();
                    self.bump();
                    Some(Hashable::Yes)
                } else if self.peek_at(1).is_some_and(|next| next.is_ascii_digit()) {
                    self.parse_number_expr().map(|()| Hashable::Yes)
                } else {
                    None
                }
            }
            'r' | 'R' | 'u' | 'U' | 'b' | 'B' => {
                // A quote after the (up to two-letter) prefix means string.
                let quote_at = if matches!(self.peek_at(1), Some('\'' | '"')) {
                    Some(1)
                } else if matches!(self.peek_at(2), Some('\'' | '"')) {
                    Some(2)
                } else {
                    None
                };
                match quote_at {
                    Some(1) => self.parse_strings().map(|()| Hashable::Yes),
                    Some(2) => {
                        // Two-letter prefixes: only rb/br (any case) are valid.
                        let second = self.peek_at(1)?;
                        if matches!(second, 'r' | 'R' | 'b' | 'B') {
                            self.parse_strings().map(|()| Hashable::Yes)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            'N' => self.parse_name("None"),
            'T' => self.parse_name("True"),
            'F' if self.chars[self.position..].starts_with("False") => self.parse_name("False"),
            'f' | 'F' => None, // joined strings are rejected outright
            's' => self.parse_empty_set(),
            _ => None,
        }
    }

    /// Consume an exact keyword (`None`, `True`, `False`) — the only names
    /// `literal_eval` honors. A longer identifier tail is rejected because
    /// the keyword must terminate as a token (`Nonea` errors in CPython).
    fn parse_name(&mut self, name: &str) -> Option<Hashable> {
        let rest = &self.chars[self.position..];
        if !rest.starts_with(name) {
            return None;
        }
        let tail = rest[name.len()..].chars().next();
        if tail.is_some_and(|character| character == '_' || character.is_alphanumeric()) {
            return None;
        }
        self.position += name.len();
        Some(Hashable::Yes)
    }

    /// The one call `literal_eval` allows: `set()` for the empty set.
    fn parse_empty_set(&mut self) -> Option<Hashable> {
        let rest = &self.chars[self.position..];
        if !rest.starts_with("set") {
            return None;
        }
        self.position += 3;
        self.skip_whitespace();
        self.expect('(')?;
        self.skip_whitespace();
        self.expect(')')?;
        Some(Hashable::Yes)
    }

    /// `( ... )`: empty tuple, a parenthesized value, or a tuple.
    fn parse_parenthesized(&mut self, depth: usize) -> Option<Hashable> {
        self.expect('(')?;
        self.skip_whitespace();
        if self.expect(')').is_some() {
            return Some(Hashable::Yes);
        }
        let mut hashable = Hashable::Yes;
        let first = self.parse_value(depth + 1)?;
        hashable = hashable.and(first);
        let mut elements = 1usize;
        loop {
            self.skip_whitespace();
            if self.expect(',').is_none() {
                break;
            }
            self.skip_whitespace();
            if self.peek() == Some(')') {
                break;
            }
            let element = self.parse_value(depth + 1)?;
            hashable = hashable.and(element);
            elements += 1;
        }
        self.skip_whitespace();
        self.expect(')')?;
        let _ = elements; // arity does not change accept/reject
        Some(hashable)
    }

    /// `[ ... ]`: a list; elements do not affect hashability of the list
    /// itself (always unhashable), but must still parse.
    fn parse_list(&mut self, depth: usize) -> Option<Hashable> {
        self.expect('[')?;
        self.skip_whitespace();
        if self.expect(']').is_some() {
            return Some(Hashable::No);
        }
        self.parse_value(depth + 1)?;
        loop {
            self.skip_whitespace();
            if self.expect(',').is_none() {
                break;
            }
            self.skip_whitespace();
            if self.peek() == Some(']') {
                break;
            }
            self.parse_value(depth + 1)?;
        }
        self.skip_whitespace();
        self.expect(']')?;
        Some(Hashable::No)
    }

    /// `{ ... }`: a dict when entries are `key: value`, else a set. Keys and
    /// set elements must be hashable (CPython raises `TypeError` otherwise).
    fn parse_braced(&mut self, depth: usize) -> Option<Hashable> {
        self.expect('{')?;
        self.skip_whitespace();
        if self.expect('}').is_some() {
            return Some(Hashable::No); // empty dict
        }
        let first = self.parse_value(depth + 1)?;
        self.skip_whitespace();
        if self.expect(':').is_some() {
            // Dict: keys must be hashable.
            if first == Hashable::No {
                return None;
            }
            self.parse_value(depth + 1)?;
            loop {
                self.skip_whitespace();
                if self.expect(',').is_none() {
                    break;
                }
                self.skip_whitespace();
                if self.peek() == Some('}') {
                    break;
                }
                if self.parse_value(depth + 1)? == Hashable::No {
                    return None;
                }
                self.skip_whitespace();
                self.expect(':')?;
                self.parse_value(depth + 1)?;
            }
            self.skip_whitespace();
            self.expect('}')?;
            return Some(Hashable::No);
        }
        // Set: every element must be hashable.
        if first == Hashable::No {
            return None;
        }
        loop {
            self.skip_whitespace();
            if self.expect(',').is_none() {
                break;
            }
            self.skip_whitespace();
            if self.peek() == Some('}') {
                break;
            }
            if self.parse_value(depth + 1)? == Hashable::No {
                return None;
            }
        }
        self.skip_whitespace();
        self.expect('}')?;
        Some(Hashable::No)
    }

    /// One or more adjacent string literals (CPython concatenates them at
    /// parse time, and `literal_eval` accepts the result).
    fn parse_strings(&mut self) -> Option<()> {
        self.parse_string()?;
        loop {
            let saved = self.position;
            self.skip_whitespace();
            match self.peek() {
                Some('\'' | '"') => self.parse_string()?,
                Some('r' | 'R' | 'u' | 'U' | 'b' | 'B')
                    if matches!(self.peek_at(1), Some('\'' | '"'))
                        || (matches!(self.peek_at(1), Some('r' | 'R' | 'b' | 'B'))
                            && matches!(self.peek_at(2), Some('\'' | '"'))) =>
                {
                    self.parse_string()?
                }
                _ => {
                    self.position = saved;
                    return Some(());
                }
            }
        }
    }

    /// One string or bytes literal with any-case `r`/`u`/`b` (`rb`/`br`)
    /// prefixes. Unknown escapes are accepted (CPython warns but tokenizes);
    /// bytes content must be ASCII.
    fn parse_string(&mut self) -> Option<()> {
        let mut raw = false;
        let mut bytes = false;
        for _ in 0..2 {
            match self.peek() {
                Some('r' | 'R') => {
                    raw = true;
                    self.bump();
                }
                Some('u' | 'U') => {
                    self.bump();
                }
                Some('b' | 'B') => {
                    bytes = true;
                    self.bump();
                }
                _ => break,
            }
        }
        let quote = self.bump()?;
        if quote != '\'' && quote != '"' {
            return None;
        }
        let triple = self.peek() == Some(quote) && self.peek_at(1) == Some(quote);
        if triple {
            self.bump();
            self.bump();
        }
        loop {
            let character = self.bump()?;
            if bytes && !character.is_ascii() {
                return None;
            }
            if !raw && character == '\\' {
                let escaped = self.bump()?;
                if bytes && !escaped.is_ascii() {
                    return None;
                }
                continue;
            }
            if character == quote {
                if triple {
                    if self.peek() == Some(quote) && self.peek_at(1) == Some(quote) {
                        self.bump();
                        self.bump();
                        return Some(());
                    }
                    // A lone quote inside a triple-quoted string is content.
                } else {
                    return Some(());
                }
            }
            if !triple && character == '\n' {
                return None; // unterminated single-line string
            }
        }
    }

    /// Numbers with the one accepted binary shape (plain `+|-` complex) and
    /// single unary signs. Returns `Some(())` on accept.
    fn parse_number_expr(&mut self) -> Option<()> {
        self.skip_whitespace();
        let mut negative_left = false;
        if matches!(self.peek(), Some('+' | '-')) {
            negative_left = self.peek() == Some('-');
            self.bump();
        }
        let left_complex = self.parse_number()?;
        let _ = negative_left;
        self.skip_whitespace();
        if !matches!(self.peek(), Some('+' | '-')) {
            // A bare number (complex or not) is fine on its own.
            let _ = left_complex;
            return Some(());
        }
        // Binary +/-: accepted only as complex construction — a non-complex
        // left side and a complex (j-suffixed) right side.
        if left_complex {
            return None;
        }
        self.bump();
        self.skip_whitespace();
        if matches!(self.peek(), Some('+' | '-')) {
            self.bump();
        }
        let right_complex = self.parse_number()?;
        if !right_complex {
            return None;
        }
        Some(())
    }

    /// One numeric token per CPython's tokenizer; returns whether it is
    /// complex (`j`/`J` suffixed).
    fn parse_number(&mut self) -> Option<bool> {
        self.skip_whitespace();
        match self.peek()? {
            '0' => {
                self.bump();
                match self.peek() {
                    Some('x' | 'X') => {
                        self.bump();
                        self.parse_radix_digits(16)
                    }
                    Some('o' | 'O') => {
                        self.bump();
                        self.parse_radix_digits(8)
                    }
                    Some('b' | 'B') => {
                        self.bump();
                        self.parse_radix_digits(2)
                    }
                    Some(character) if character.is_ascii_digit() => {
                        // Leading zeros in decimal ints are a SyntaxError.
                        None
                    }
                    _ => self.parse_decimal_tail(true),
                }
            }
            '1'..='9' | '.' => self.parse_decimal_tail(false),
            _ => None,
        }
    }

    /// Digits with single underscores between them for bases 2/8/16 (the
    /// leading zero was already consumed).
    fn parse_radix_digits(&mut self, radix: u32) -> Option<bool> {
        let mut saw_digit = false;
        let mut last_was_underscore = true; // the prefix counts as a boundary
        while let Some(character) = self.peek() {
            if character == '_' {
                if last_was_underscore {
                    return None;
                }
                last_was_underscore = true;
                self.bump();
            } else if character.is_digit(radix) || (radix == 16 && character.is_ascii_hexdigit()) {
                saw_digit = true;
                last_was_underscore = false;
                self.bump();
            } else {
                break;
            }
        }
        if !saw_digit || last_was_underscore {
            return None;
        }
        // Radix ints are never complex and never have a fraction/exponent.
        Some(false)
    }

    /// After a leading `0` (not a radix prefix), `1`-`9`, or `.`: the decimal
    /// int/float/complex tail. `leading_digit` records a `0` the caller
    /// already consumed.
    fn parse_decimal_tail(&mut self, leading_digit: bool) -> Option<bool> {
        let mut saw_digit = leading_digit;
        let mut last_was_underscore = false;
        let digits = |parser: &mut Self, saw_digit: &mut bool, us: &mut bool| {
            while let Some(character) = parser.peek() {
                if character == '_' {
                    if *us || !*saw_digit {
                        return false;
                    }
                    *us = true;
                    parser.bump();
                } else if character.is_ascii_digit() {
                    *saw_digit = true;
                    *us = false;
                    parser.bump();
                } else {
                    break;
                }
            }
            !*us
        };
        // Integer part (may be absent for `.5`).
        if !digits(self, &mut saw_digit, &mut last_was_underscore) {
            return None;
        }
        let mut is_float = false;
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            // Fraction digits (may be absent for `1.`); the underscore state
            // resets at the dot per CPython's tokenizer (`1._1` errors).
            let mut fraction_digits = false;
            let mut fraction_underscore = false;
            if !digits(self, &mut fraction_digits, &mut fraction_underscore) {
                return None;
            }
            if !saw_digit && !fraction_digits {
                return None; // a bare `.` is not a number
            }
        }
        if !saw_digit && !is_float {
            return None;
        }
        // Exponent.
        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            let mut exponent_digits = false;
            let mut exponent_underscore = false;
            if !digits(self, &mut exponent_digits, &mut exponent_underscore) || !exponent_digits {
                return None;
            }
        }
        // Complex suffix.
        if matches!(self.peek(), Some('j' | 'J')) {
            self.bump();
            return Some(true);
        }
        let _ = is_float;
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use super::python_literal_ok;

    /// Accept/reject battery probed against CPython 3.12.10
    /// `ast.literal_eval`; every expectation below is the interpreter's
    /// actual verdict.
    #[test]
    fn literal_eval_verdicts_match_cpython() {
        let accept = [
            "()",
            "(1)",
            "(1,2)",
            "(1,)",
            "('a', \"b\")",
            "(None, True, False)",
            "(...,)",
            "((1,2),[3,4],{5:6},{7,8})",
            "(-1,)",
            "(+1,)",
            "(-1.5e3,)",
            "(1_000,)",
            "(0x1F,)",
            "(1+2j,)",
            "(1-2j,)",
            "(3j,)",
            "(-3j,)",
            "(b'x',)",
            "(rb'x',)",
            "(r'a\\n',)",
            "(u'a',)",
            "('''a''',)",
            // Implicit string concatenation is a parser feature.
            "('a' 'b',)",
            "('a')",
            "('💥',)",
            "(0b1_01,)",
            "(.5,)",
            "(5.,)",
            "(1e-3,)",
            "(0,)",
            "({1},)",
            // The one call CPython allows: the empty set.
            "(set(),)",
            "([],)",
            "('',)",
            "(0o17,)",
            "(0X1f,)",
            "(2-1j,)",
            "(1+2J,)",
            "({'a': 1},)",
            "(-0x1F,)",
            "(1e+10,)",
        ];
        for input in accept {
            assert!(python_literal_ok(input), "CPython accepts {input:?}");
        }
        let reject = [
            // Binary +/- only builds complex: plain numbers are rejected.
            "(1+2,)",
            "(2-1,)",
            "(1.5+2,)",
            // The Ellipsis NAME is rejected (only the `...` literal works).
            "(Ellipsis,)",
            // Joined strings (f-strings) are rejected.
            "(f'x',)",
            // Names and calls are rejected.
            "(a,)",
            "(foo(1),)",
            "(inf,)",
            "(nan,)",
            // Tokenizer errors.
            "(1,,2)",
            "(,)",
            "((1,2)",
            "(1,2))",
            "(1;2)",
            // Leading zeros in decimal ints are a SyntaxError.
            "(007,)",
            // A unary sign needs a number constant right after.
            "(--1,)",
            "(+-1,)",
            // Unterminated string.
            "('a",
            // Unhashable set element (dict inside a set).
            "({{'a':1}},)",
            // Complex construction requires a plain left side and a
            // complex right side.
            "(1j+2,)",
            "(1j+2j,)",
            "(1-2j-3,)",
            "(1j-2,)",
            // Bare garbage.
            "(",
            "foo(1,2",
            "foo(a)",
        ];
        for input in reject {
            assert!(!python_literal_ok(input), "CPython rejects {input:?}");
        }
    }
}
