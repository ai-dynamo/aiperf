// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Numeric algorithms adapted from pandas 2.3.3's vendored UltraJSON.
// Copyright (c) 2011-2013, ESN Social Software AB and Jonas Tarnstrom.
// Additional copyright notices, redistribution terms, and disclaimers are
// retained in ATTRIBUTIONS.md under "Pandas UltraJSON numeric algorithms".

//! The numeric load and precision-ten dump operations used by HF Json features.
//!
//! These operations deliberately differ from correctly rounded JSON parsing.
//! They are not a replacement for authored-file decoding or body serialization.

use std::fmt;

/// A number's Python type determines whether a dump uses integer or float syntax.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Number {
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Null,
}

#[derive(Debug)]
pub(crate) struct NumberError(&'static str);

impl fmt::Display for NumberError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for NumberError {}

/// Decode a JSON numeric token with the pinned pandas default (not precise) mode.
pub(crate) fn decode(token: &str) -> Result<Number, NumberError> {
    let raw: &serde_json::value::RawValue =
        serde_json::from_str(token).map_err(|_| NumberError("invalid JSON numeric token"))?;
    if raw.get() != "null" && !matches!(raw.get().as_bytes()[0], b'-' | b'0'..=b'9') {
        return Err(NumberError("expected a JSON number"));
    }
    decode_number(raw.get())
}

/// Decode numeric text preserved inside a Json feature, using pandas' grammar.
pub(crate) fn decode_encoded_number(token: &str) -> Result<Number, NumberError> {
    let token = token.trim_matches([' ', '\t', '\r', '\n']);
    match token {
        "null" | "NaN" => return Ok(Number::Null),
        "Infinity" => return Ok(Number::Float(f64::INFINITY)),
        "-Infinity" => return Ok(Number::Float(f64::NEG_INFINITY)),
        _ => {}
    }
    let mut bytes = token.bytes().peekable();
    if !matches!(bytes.peek(), Some(b'-' | b'0'..=b'9')) {
        return Err(NumberError("expected a pandas JSON number"));
    }
    if bytes.peek() == Some(&b'-') {
        bytes.next();
    }
    while bytes.peek().is_some_and(u8::is_ascii_digit) {
        bytes.next();
    }
    if bytes.peek() == Some(&b'.') {
        bytes.next();
        while bytes.peek().is_some_and(u8::is_ascii_digit) {
            bytes.next();
        }
    }
    if matches!(bytes.peek(), Some(b'e' | b'E')) {
        bytes.next();
        if matches!(bytes.peek(), Some(b'-' | b'+')) {
            bytes.next();
        }
        while bytes.peek().is_some_and(u8::is_ascii_digit) {
            bytes.next();
        }
    }
    if bytes.next().is_some() {
        return Err(NumberError("trailing data after a pandas JSON number"));
    }
    decode_number(token)
}

fn decode_number(token: &str) -> Result<Number, NumberError> {
    if token == "null" {
        return Ok(Number::Null);
    }
    let mut bytes = token.bytes().peekable();
    let negative = bytes.peek() == Some(&b'-');
    if negative {
        bytes.next();
    }
    let mut integer = 0_u64;
    while let Some(digit @ b'0'..=b'9') = bytes.peek().copied() {
        let previous = integer;
        integer = integer
            .wrapping_mul(10)
            .wrapping_add(u64::from(digit - b'0'));
        // Preserve the pinned decoder's actual overflow checks, including its
        // unsigned accumulator, rather than substituting a different parser.
        if (!negative && previous > integer) || (negative && integer > 1_u64 << 63) {
            return Err(NumberError("pandas JSON integer accumulator overflow"));
        }
        bytes.next();
    }
    if bytes.peek().is_none() {
        return Ok(if negative {
            Number::Signed(integer.wrapping_neg() as i64)
        } else if integer > i64::MAX as u64 {
            Number::Unsigned(integer)
        } else {
            Number::Signed(integer as i64)
        });
    }
    let mut fraction = 0.0;
    let mut decimals = 0;
    if bytes.peek() == Some(&b'.') {
        bytes.next();
        while let Some(digit @ b'0'..=b'9') = bytes.peek().copied() {
            if decimals < 15 {
                fraction = fraction * 10.0 + f64::from(digit - b'0');
                decimals += 1;
            }
            bytes.next();
        }
    }
    const RECIPROCALS: [f64; 16] = [
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001,
        0.00000000001,
        0.000000000001,
        0.0000000000001,
        0.00000000000001,
        0.000000000000001,
    ];
    // The multiply, add, and sign multiply must remain separate operations.
    let scaled_fraction = fraction * RECIPROCALS[decimals];
    let magnitude = integer as f64 + scaled_fraction;
    let mut value = magnitude * if negative { -1.0 } else { 1.0 };
    if matches!(bytes.peek(), Some(b'e' | b'E')) {
        bytes.next();
        let exponent_negative = bytes.peek() == Some(&b'-');
        if matches!(bytes.peek(), Some(b'-' | b'+')) {
            bytes.next();
        }
        let mut exponent = 0.0;
        for digit in bytes {
            exponent = exponent * 10.0 + f64::from(digit - b'0');
        }
        value *= 10.0_f64.powf(exponent * if exponent_negative { -1.0 } else { 1.0 });
    }
    Ok(Number::Float(value))
}

/// Encode with the pandas wrapper's default double precision of ten places.
#[expect(
    clippy::expect_used,
    reason = "invariant: non-finite values return `null` above, and `{:e}` emits an exponent separator for every finite value"
)]
pub(crate) fn encode(number: Number) -> String {
    let value = match number {
        Number::Signed(value) => return value.to_string(),
        Number::Unsigned(value) => return value.to_string(),
        Number::Null => return "null".to_owned(),
        Number::Float(value) if !value.is_finite() => return "null".to_owned(),
        Number::Float(value) => value,
    };
    let negative = value < 0.0;
    let magnitude = value.abs();
    if magnitude > 1e16 || (magnitude != 0.0 && magnitude < 1e-15) {
        let scientific = format!("{value:.9e}");
        // Rust's scientific formatter always emits the exponent separator.
        let (mantissa, exponent) = scientific
            .split_once('e')
            .expect("scientific float formatting contains an exponent");
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        let (sign, digits) = exponent
            .strip_prefix('-')
            .map_or(("+", exponent), |digits| ("-", digits));
        return format!("{mantissa}e{sign}{digits:0>2}");
    }
    let mut whole = magnitude as u64;
    let temporary = (magnitude - whole as f64) * 10_000_000_000.0;
    let mut fraction = temporary as u64;
    let difference = temporary - fraction as f64;
    if difference > 0.5 || (difference == 0.5 && (fraction == 0 || fraction & 1 != 0)) {
        fraction += 1;
    }
    if fraction >= 10_000_000_000 {
        fraction = 0;
        whole += 1;
    }
    let mut text = format!("{whole}.{fraction:010}");
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.push('0');
    }
    if negative {
        text.insert(0, '-');
    }
    text
}
