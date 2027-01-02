// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPython `str()`/`repr()`-compatible text rendering for oracle-parity
//! surfaces.
//!
//! These primitives exist so wire payloads and diagnostics match the pinned
//! Python oracle byte-for-byte: [`float_str`] reproduces CPython
//! `str(float)` (shared by the CLI's artifact naming and the runtime's
//! MLflow parameter spelling),
//! [`python_repr_str`] reproduces CPython `repr()` of a string from the
//! vendored CPython 3.13 printability table, and [`value_repr`] renders a JSON
//! value as the corresponding Python object graph for the multipart
//! form-data encoder.

use serde_json::Value;

/// Render an `f64` the way Python's `str(float)` does (which is also
/// `repr(float)` on Python 3).
///
/// Rust's `{:e}` yields CPython's shortest round-trip digits except on exact
/// decimal ties — values whose exact binary expansion terminates one digit
/// past the shortest length with a 5, making the value the precise midpoint
/// between the two shortest candidates — where CPython's dtoa rounds the
/// final digit to even and `{:e}` rounds away from zero.
/// `correct_decimal_ties` repairs those digits before placement, keeping
/// `{:e}`'s digits when the even candidate is not itself a round-trip (the
/// `2^-24` binade-floor case). CPython
/// (`float_repr_style` short) then places the decimal point via `decpt` — the
/// value equals `0.d1d2… × 10^decpt` — and switches to scientific notation
/// iff `decpt <= -4 || decpt > 16`, rendering `d[.ddd]e±XX` with a signed,
/// at-least-two-digit exponent. Fixed notation keeps a trailing `.0` for
/// integral values.
pub fn float_str(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            "inf"
        } else {
            "-inf"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}");
    #[expect(
        clippy::expect_used,
        reason = "invariant: Rust's `{:e}` for a finite f64 always emits `<mantissa>e<i32>`"
    )]
    let (mantissa, exponent): (&str, i32) = {
        let (mantissa, exponent) = scientific
            .split_once('e')
            .expect("{:e} always emits an exponent");
        (
            mantissa,
            exponent.parse().expect("{:e} exponent is an integer"),
        )
    };
    let negative = mantissa.starts_with('-');
    let mut digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exponent + 1;
    correct_decimal_ties(&mut digits, decpt, value);

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if decpt - 1 < 0 { '-' } else { '+' });
        let magnitude = (decpt - 1).unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..-decpt {
            out.push('0');
        }
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(decpt as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// Decompose a nonzero, positive, finite `f64` into odd mantissa `m` and
/// exponent `e` with `value == m × 2^e`.
fn decompose_to_odd_mantissa(value: f64) -> (u64, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let raw_exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & 0xF_FFFF_FFFF_FFFF;
    let (mut m, mut e) = if raw_exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), raw_exponent - 1075)
    };
    while m & 1 == 0 {
        m >>= 1;
        e += 1;
    }
    (m, e)
}

/// Repair the one digit-level divergence between Rust's `{:e}` and CPython's
/// `str(float)`: on an exact decimal tie — the value's exact binary expansion
/// terminates one digit past the shortest length with a 5, so the value is
/// the precise midpoint between the two `n`-digit candidates — CPython's dtoa
/// rounds the final digit to even while `{:e}` rounds away from zero. No-op
/// when `value` is not exactly such a midpoint.
///
/// With `value = m × 2^e` (m odd) and `j = decpt - n`, the value is exactly
/// the midpoint iff `e == j - 1` and `O = m / 5^j` (j ≥ 0) resp. `O = m ×
/// 5^-j` (j < 0) is an odd integer; the candidates are then `X = (O - 1) / 2`
/// and `X + 1`. The arithmetic is bounded because `O` must fit an `n`-digit
/// `X`: `O < 2×10^n ≤ 2×10^17`. Shortest digits never end in 0, so picking
/// `X` over `X + 1` never borrows past the final digit and `decpt` is
/// unaffected.
///
/// Being an exact decimal midpoint is necessary but not sufficient for both
/// candidates to be valid shortest reprs: each candidate must also round to
/// `value`, and at the bottom of a binade the lower neighbour is only half an
/// ulp away, so the lower candidate can fall outside `value`'s round-to-
/// nearest interval. `2^-24` is the counterexample — `…062` is the even
/// candidate but parses to the predecessor `0x1.fffffffffffffp-25`, so
/// CPython (whose dtoa only ever emits a round-tripping candidate) emits
/// `…063`. Apply the even candidate only when it parses back to `value`;
/// otherwise keep `{:e}`'s digits, which are already the unique round-tripping
/// candidate.
fn correct_decimal_ties(digits: &mut String, decpt: i32, value: f64) {
    if value == 0.0 {
        return;
    }
    let n = digits.len() as i32;
    let j = decpt - n;
    let (m, e) = decompose_to_odd_mantissa(value.abs());
    if e != j - 1 {
        return;
    }
    let bound: u128 = 2 * 10u128.pow(n as u32);
    let o: u128 = if j >= 0 {
        // O = m / 5^j, exact division required; 5^j > m makes it impossible.
        let mut divisor: u128 = 1;
        for _ in 0..j {
            divisor *= 5;
            if divisor > m as u128 {
                return;
            }
        }
        if !(m as u128).is_multiple_of(divisor) {
            return;
        }
        (m as u128) / divisor
    } else {
        // O = m × 5^-j, abandoned once it cannot equal any 2X + 1.
        let mut product: u128 = m as u128;
        for _ in 0..(-j) {
            product *= 5;
            if product > bound {
                return;
            }
        }
        product
    };
    if o.is_multiple_of(2) || o >= bound || o < 2 * 10u128.pow((n - 1) as u32) {
        return;
    }
    let x = (o - 1) / 2;
    let y = if x.is_multiple_of(2) { x } else { x + 1 };
    let corrected = format!("{:0>width$}", y, width = n as usize);
    if corrected.len() != digits.len() {
        return;
    }
    // A shortest representation must parse back to `value`. Two `n`-digit
    // candidates are equidistant from an exact decimal midpoint, but only one
    // can lie inside `value`'s round-to-nearest interval at a binade floor
    // (`2^-24`: `…062` parses to the predecessor). Keep `{:e}`'s digits when
    // the even candidate does not round-trip.
    let candidate = format!("{corrected}e{j}");
    if candidate
        .parse::<f64>()
        .is_ok_and(|parsed| parsed.to_bits() == value.abs().to_bits())
    {
        *digits = corrected;
    }
}

/// Render a JSON number the way Python's `str()`/`repr()` renders the
/// corresponding `int` or `float`: decimal digits for integers (i64/u64),
/// [`float_str`] for floats.
pub fn number_str(number: &serde_json::Number) -> String {
    if let Some(int) = number.as_i64() {
        int.to_string()
    } else if let Some(uint) = number.as_u64() {
        uint.to_string()
    } else if let Some(float) = number.as_f64() {
        float_str(float)
    } else {
        // Only reachable with serde_json's arbitrary-precision numbers.
        number.to_string()
    }
}

/// CPython `repr()` of a string: single quotes preferred, double quotes only
/// when the text contains a single quote and no double quote; backslash,
/// newline, tab, and carriage return are escaped by name; every code point
/// whose `str.isprintable()` is false (categories Cc, Cf, Cs, Co, Cn, Zl,
/// Zp, and Zs other than ASCII space — NBSP, soft hyphen, ZWJ, ideographic
/// space, PUA, unassigned, …) is escaped as `\\xNN` (< 0x100), `\\uNNNN`
/// (< 0x10000), or `\\UNNNNNNNN` with lowercase hex. Printable code points
/// pass through raw. The printability table is vendored from CPython 3.13.12
/// (`unicodedata` 15.1.0), the interpreter the sweep oracle's lockfile
/// resolves.
pub fn python_repr_str(text: &str) -> String {
    let quote = python_quote(text.contains('\''), text.contains('"'));
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if crate::cpython_compat::unicode_nonprintable::is_python_non_printable(c) => {
                let codepoint = c as u32;
                if codepoint < 0x100 {
                    out.push_str(&format!("\\x{codepoint:02x}"));
                } else if codepoint < 0x10000 {
                    out.push_str(&format!("\\u{codepoint:04x}"));
                } else {
                    out.push_str(&format!("\\U{codepoint:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Render a list of strings the way CPython's `repr(list[str])` does:
/// `['a', 'b']`, each element through [`python_repr_str`], `[]` when empty.
pub fn str_list_repr<S: AsRef<str>>(items: &[S]) -> String {
    let mut out = String::from("[");
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&python_repr_str(item.as_ref()));
    }
    out.push(']');
    out
}

/// Render an optional float the way a Python f-string renders
/// `float | None`: [`float_str`] for a value, `None` otherwise.
pub fn optional_float_str(value: Option<f64>) -> String {
    value.map_or_else(|| "None".to_owned(), float_str)
}

/// Python's `str.title()` narrowed to its ASCII alphabet: an ASCII cased
/// character following an uncased one is uppercased, every other ASCII cased
/// character lowercased; non-ASCII characters pass through unchanged.
///
/// This is exact for phase names, whose alphabet is ASCII
/// (`^[A-Za-z_][A-Za-z0-9_-]*$`). It is NOT Unicode
/// titlecasing: Python titlecases a leading `ß` to `Ss` and treats
/// titlecase-category characters as cased, neither of which fits this
/// helper's per-character lowercase/uppercase test.
pub fn ascii_title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous_cased = false;
    for ch in text.chars() {
        let cased = ch.is_ascii_lowercase() || ch.is_ascii_uppercase();
        if cased && !previous_cased {
            out.push(ch.to_ascii_uppercase());
        } else if cased {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
        previous_cased = cased;
    }
    out
}

/// Python's `format(value, "g")` (`f"{value:g}"`): six significant digits,
/// trailing zeros and a bare decimal point trimmed, scientific notation
/// (two-digit minimum exponent) outside `1e-4 <= |value| < 1e6`.
pub fn float_format_g(value: f64) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "nan"
        } else if value > 0.0 {
            "inf"
        } else {
            "-inf"
        }
        .to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |digits: &str| -> String {
        if digits.contains('.') {
            digits
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned()
        } else {
            digits.to_owned()
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        trim(&format!("{value:.decimals$}"))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.unsigned_abs())
    }
}

/// Python's `str(int)` for a setting the oracle types as an integer but the
/// native configuration carries as `f64`: an integral value renders without
/// a decimal point; a fractional one (which the oracle would have rejected)
/// falls back to [`float_format_g`].
pub fn integral_float_str(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 9.0e15 {
        format!("{}", value as i64)
    } else {
        float_format_g(value)
    }
}

/// Python truthiness of a JSON value: `null`, `false`, `0`/`0.0`/`-0.0`,
/// `""`, `[]`, and `{}` are falsy; everything else is truthy. The SSE
/// structured-error classifier and the multipart encoder's descriptor-default
/// rule share this one implementation.
pub fn value_is_falsy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// CPython truthiness of a JSON value read as the corresponding Python object
/// graph — the exact negation of [`value_is_falsy`].
///
/// Prefer this positive form at call sites that mirror a Python `if value:`
/// guard; use [`value_is_falsy`] where the Python source itself negates.
///
/// A JSON number is truthy unless it is exactly zero, so falsiness tests
/// `as_f64() == Some(0.0)` — deliberately *not*
/// `as_f64().is_some_and(|f| f != 0.0)` for truthiness. The latter reports a
/// number whose `as_f64()` is `None` as falsy, whereas CPython treats any
/// non-zero integer as truthy; the two spellings are not negations of each
/// other. Under `serde_json`'s `arbitrary_precision` feature a large integer
/// can have `as_f64() == None`, which would make the distinction reachable; no
/// crate in this workspace enables that feature, so it is latent today.
pub fn value_is_truthy(value: &Value) -> bool {
    !value_is_falsy(value)
}

/// CPython `repr()` of a JSON value read as the corresponding Python object
/// graph (the multipart encoder's nested-item rendering): lists
/// and dicts render their elements with repr — strings quoted per
/// [`python_repr_str`], bools `True`/`False`, null `None`, integers in decimal,
/// floats via [`float_str`] — with `, ` between items and `: ` between dict
/// keys and values. A bare scalar also renders its repr here (a string comes
/// back quoted); callers rendering Python `str()` of a top-level value want
/// [`value_str`] instead.
pub fn value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(boolean) => if *boolean { "True" } else { "False" }.to_owned(),
        Value::Number(number) => number_str(number),
        Value::String(text) => python_repr_str(text),
        Value::Array(items) => {
            let mut out = String::from("[");
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&value_repr(item));
            }
            out.push(']');
            out
        }
        Value::Object(map) => {
            let mut out = String::from("{");
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&python_repr_str(key));
                out.push_str(": ");
                out.push_str(&value_repr(item));
            }
            out.push('}');
            out
        }
    }
}

/// CPython `str()` of a JSON value read as the corresponding Python object:
/// a string renders itself, unquoted (`str` is the identity on `str`); every
/// other value renders its [`value_repr`], which coincides with CPython
/// `str()` for non-string scalars and containers.
#[must_use]
pub fn value_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => value_repr(other),
    }
}

/// CPython `repr()` of a `bytes` value: `b'...'` with the interpreter's quote
/// choice and escapes, so peer bytes are rendered inert and printable.
///
/// Every byte outside `0x20..=0x7e` becomes a lowercase `\xNN` escape, which
/// covers the high half of the range as well as the ASCII controls — CPython
/// does not treat a non-ASCII byte as printable in a `bytes` repr.
#[must_use]
pub fn python_bytes_repr(bytes: &[u8]) -> String {
    let quote = python_quote(bytes.contains(&b'\''), bytes.contains(&b'"'));
    let mut out = String::with_capacity(bytes.len() + 3);
    out.push('b');
    out.push(quote);
    for &byte in bytes {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            byte if char::from(byte) == quote => {
                out.push('\\');
                out.push(quote);
            }
            0x20..=0x7e => out.push(char::from(byte)),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(quote);
    out
}

/// Python prefers single quotes, switching to double quotes only when the
/// value holds a single quote and no double quote.
fn python_quote(has_single: bool, has_double: bool) -> char {
    if has_single && !has_double { '"' } else { '\'' }
}

/// CPython `bool(int)` truthiness for a JSON integer of any magnitude: zero is
/// false, anything else is true. `None` for a value that is not a JSON integer
/// — floats are not Python ints, so they are not conflated here.
///
/// Distinct from [`value_is_truthy`], which is total: this is the narrower
/// predicate for a caller that must first establish the value *is* an integer.
/// `as_i64` covers the signed range and `as_u64` the unsigned remainder
/// serde_json stores unsigned.
#[must_use]
pub fn python_int_truthiness(value: &Value) -> Option<bool> {
    if let Some(int) = value.as_i64() {
        Some(int != 0)
    } else {
        value.as_u64().map(|int| int != 0)
    }
}

/// CPython's whitespace class for `str.strip()` and friends: Unicode
/// `White_Space` plus the information separators `U+001C..=U+001F`, which
/// Rust's [`char::is_whitespace`] excludes.
#[must_use]
pub fn is_python_whitespace(character: char) -> bool {
    matches!(character, '\u{1c}'..='\u{1f}') || character.is_whitespace()
}

/// CPython `str.strip()`: trim [`is_python_whitespace`] from both ends.
///
/// The difference is observable: `"\u{1c}x\u{1f}".strip()` is `"x"` in CPython
/// but unchanged under `str::trim`.
#[must_use]
pub fn python_strip(value: &str) -> &str {
    value.trim_matches(is_python_whitespace)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn str_list_repr_matches_python_list_repr() {
        // Expected values probed from CPython `repr([...])`.
        let empty: [&str; 0] = [];
        assert_eq!(str_list_repr(&empty), "[]");
        assert_eq!(
            str_list_repr(&["http://127.0.0.1:8000/metrics"]),
            "['http://127.0.0.1:8000/metrics']"
        );
        assert_eq!(str_list_repr(&["a", "b"]), "['a', 'b']");
        assert_eq!(str_list_repr(&["it's"]), "[\"it's\"]");
    }

    #[test]
    fn optional_float_str_renders_python_none_and_float_repr() {
        assert_eq!(optional_float_str(None), "None");
        assert_eq!(optional_float_str(Some(20.0)), "20.0");
        assert_eq!(optional_float_str(Some(2.999773482)), "2.999773482");
        assert_eq!(
            optional_float_str(Some(1.9974663160000001)),
            "1.9974663160000001"
        );
    }

    #[test]
    fn ascii_title_matches_python_title_on_the_phase_alphabet() {
        // Expected values probed from CPython `str.title()`; phase names are
        // ASCII-validated by the oracle, where the two agree.
        assert_eq!(ascii_title("profiling"), "Profiling");
        assert_eq!(ascii_title("warmup 2"), "Warmup 2");
        assert_eq!(ascii_title("my PHASE name"), "My Phase Name");
        assert_eq!(ascii_title("2nd phase"), "2Nd Phase");
        // Outside the phase alphabet this is NOT Unicode titlecasing: CPython
        // renders "ß".title() as "Ss"; this helper passes non-ASCII through.
        assert_eq!(ascii_title("ß"), "ß");
    }

    #[test]
    fn float_format_g_and_integral_float_str_match_python() {
        // Expected values probed from CPython `f"{v:g}"` and `str(int)`.
        for (value, expected) in [
            (10.0, "10"),
            (12.5, "12.5"),
            (0.5, "0.5"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123_456.0, "123456"),
            (1_234_567.0, "1.23457e+06"),
            (33.333_333_3, "33.3333"),
            (0.0, "0"),
        ] {
            assert_eq!(float_format_g(value), expected, "{value}");
        }
        assert_eq!(integral_float_str(50.0), "50");
        assert_eq!(integral_float_str(12.5), "12.5");
    }

    #[test]
    fn float_str_matches_python_spellings() {
        let cases = &[
            (0.0, "0.0"),
            (3.0, "3.0"),
            (2.5, "2.5"),
            (10.0, "10.0"),
            (1.0, "1.0"),
            (300.0, "300.0"),
            (0.5, "0.5"),
            (-2.5, "-2.5"),
            (7.25, "7.25"),
            (1234.5, "1234.5"),
            (-0.0, "-0.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-5, "1.5e-05"),
            (1e-7, "1e-07"),
            (-2.5e-9, "-2.5e-09"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.23e16, "1.23e+16"),
            (1e20, "1e+20"),
            (1e-4, "0.0001"),
            (5e-4, "0.0005"),
            (123_456_789.125, "123456789.125"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (value, expected) in cases {
            assert_eq!(&float_str(*value), expected, "value {value}");
        }
    }

    #[test]
    fn float_str_rounds_exact_decimal_ties_to_even() {
        // Every literal below is an exact decimal midpoint: its exact binary
        // expansion terminates one digit past the shortest length with a 5.
        // CPython's dtoa rounds the final digit to even; Rust's `{:e}` rounds
        // away from zero (e.g. `1398641763891450.2` renders as
        // `1398641763891450.3` without the correction). Expected strings are
        // CPython `str(float)` output.
        let cases: &[(f64, &str)] = &[
            (32034816272.726562, "32034816272.726562"),
            (564663503923.1562, "564663503923.1562"),
            (-564663503923.1562, "-564663503923.1562"),
            (-215883251092.45312, "-215883251092.45312"),
            (75854663337401.12, "75854663337401.12"),
            (33528386927001.562, "33528386927001.562"),
            (830899908907357.2, "830899908907357.2"),
            (-830899908907357.2, "-830899908907357.2"),
            (151923925332164.12, "151923925332164.12"),
            (-151923925332164.12, "-151923925332164.12"),
            (1398641763891450.2, "1398641763891450.2"),
            (-1398641763891450.2, "-1398641763891450.2"),
        ];
        for (value, expected) in cases {
            assert_eq!(&float_str(*value), expected, "value {value:e}");
        }
    }

    #[test]
    fn float_str_keeps_the_only_round_tripping_candidate_at_a_binade_floor() {
        // `2^-24` is exactly the decimal midpoint between the two 16-digit
        // candidates `5.960464477539062e-08` and `5.960464477539063e-08`, so
        // a naive tie correction would round to the even lower one. But `2^-24`
        // sits at the bottom of its binade, where the predecessor is only half
        // an ulp below, and `…062` parses to that predecessor
        // (`0x1.fffffffffffffp-25`) rather than to `2^-24`
        // (`0x1.0000000000000p-24`). CPython therefore emits the upper
        // candidate. Assert the exact strings: Rust's parser accepts the wrong
        // value too, so a round-trip assertion would not pin the spelling.
        assert_eq!(float_str(2f64.powi(-24)), "5.960464477539063e-08");
        assert_eq!(float_str(-(2f64.powi(-24))), "-5.960464477539063e-08");
    }

    #[test]
    fn float_str_output_round_trips() {
        // Deterministic pseudo-random finite doubles: the rendered string
        // must parse back to the exact same value (shortest-repr property).
        let mut state = 0x243F_6A88_85A3_08D3u64;
        for _ in 0..10_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let value = f64::from_bits(state);
            if !value.is_finite() {
                continue;
            }
            let rendered = float_str(value);
            assert_eq!(rendered.parse::<f64>(), Ok(value), "value {value:e}");
        }
    }

    #[test]
    fn python_repr_str_escapes_cpython_full_nonprintable_set() {
        // Each expected string below is the pinned oracle's repr() output
        // for the input, verbatim: Cf soft hyphen, Cf zero-width
        // space, Zs en quad, Co private use, and the Cn noncharacter U+FFFF.
        assert_eq!(python_repr_str("a\u{ad}b"), "'a\\xadb'");
        assert_eq!(python_repr_str("a\u{200b}b"), "'a\\u200bb'");
        assert_eq!(python_repr_str("a\u{2000}b"), "'a\\u2000b'");
        assert_eq!(python_repr_str("a\u{e000}b"), "'a\\ue000b'");
        assert_eq!(python_repr_str("a\u{ffff}b"), "'a\\uffffb'");
        // Variant classes: C1 NEL and the wider Zs separators escape, a
        // supplementary-plane format char takes the \U width, and printable
        // non-ASCII (a ligature, an emoji) stays raw.
        assert_eq!(python_repr_str("\u{85}"), "'\\x85'");
        assert_eq!(python_repr_str("\u{205f}\u{3000}"), "'\\u205f\\u3000'");
        assert_eq!(python_repr_str("\u{e0001}"), "'\\U000e0001'");
        assert_eq!(python_repr_str("\u{fb00}\u{1f642}"), "'\u{fb00}\u{1f642}'");
    }

    #[test]
    fn value_repr_renders_python_container_syntax() {
        // The oracle's measured outputs for the multipart encoder's nested
        // items (aiohttp 3.14.4, verbatim).
        assert_eq!(value_repr(&json!(["a", true])), "['a', True]");
        assert_eq!(
            value_repr(&json!({"x": 1, "y": null})),
            "{'x': 1, 'y': None}"
        );
        assert_eq!(
            value_repr(&json!({"x": 1, "y": [true]})),
            "{'x': 1, 'y': [True]}"
        );
        assert_eq!(
            value_repr(&json!({"b64_data": "UE5H", "filename": "x.png"})),
            "{'b64_data': 'UE5H', 'filename': 'x.png'}"
        );
        // CPython's quote flip: a string holding a single quote (and no
        // double) renders double-quoted.
        assert_eq!(value_repr(&json!(["it's"])), "[\"it's\"]");
        // Scalars and empties.
        assert_eq!(value_repr(&json!([])), "[]");
        assert_eq!(value_repr(&json!({})), "{}");
        assert_eq!(value_repr(&json!(null)), "None");
        assert_eq!(value_repr(&json!(2.5)), "2.5");
        assert_eq!(value_repr(&json!(-5)), "-5");
        assert_eq!(
            value_repr(&json!(12345678901234567890_u64)),
            "12345678901234567890"
        );
    }

    #[test]
    fn value_str_matches_python_str() {
        // Expected values probed from CPython `str(...)`: identity on `str`
        // (unquoted, no quote flip), repr spelling for everything else.
        assert_eq!(value_str(&json!("plain")), "plain");
        assert_eq!(value_str(&json!("it's")), "it's");
        assert_eq!(value_str(&json!(true)), "True");
        assert_eq!(value_str(&json!(false)), "False");
        assert_eq!(value_str(&json!(null)), "None");
        assert_eq!(value_str(&json!(5)), "5");
        assert_eq!(value_str(&json!(2.5)), "2.5");
        assert_eq!(value_str(&json!(["a", 1])), "['a', 1]");
        assert_eq!(value_str(&json!({"x": null})), "{'x': None}");
    }

    #[test]
    fn python_repr_str_matches_python_quoting_rules() {
        assert_eq!(python_repr_str("latest"), "'latest'");
        assert_eq!(python_repr_str("../escaped"), "'../escaped'");
        assert_eq!(python_repr_str("it's"), "\"it's\"");
        assert_eq!(python_repr_str("both\"and'"), "'both\"and\\''");
        assert_eq!(python_repr_str("tab\there"), "'tab\\there'");
    }

    #[test]
    fn python_bytes_repr_matches_the_interpreter() {
        // Expectations follow Python's `repr` rules for `bytes`: single quotes
        // unless the value holds `'` and no `"`; `\\`, `\t`, `\n`, `\r` and
        // `\xNN` escapes for everything outside 0x20..=0x7e.
        assert_eq!(python_bytes_repr(b"XXX"), "b'XXX'");
        assert_eq!(python_bytes_repr(b"it's"), "b\"it's\"");
        assert_eq!(python_bytes_repr(b"a\"b'c"), "b'a\"b\\'c'");
        assert_eq!(
            python_bytes_repr(b"\x00\xff\\\r\n\t"),
            "b'\\x00\\xff\\\\\\r\\n\\t'"
        );
    }

    #[test]
    fn python_strip_removes_the_information_separators() {
        // CPython's `str.strip()` trims U+001C..=U+001F, which Rust's
        // `char::is_whitespace` does not.
        assert_eq!(python_strip("\u{1c}x\u{1f}"), "x");
        assert_eq!(python_strip("  x  "), "x");
        assert_eq!(python_strip("\u{a0}x\u{a0}"), "x");
        assert_eq!(python_strip("x"), "x");
        assert_eq!(python_strip(""), "");
    }

    /// The truthiness predicates decide roughly a hundred operator, CLI and
    /// endpoint branches, so the primitive itself is pinned here rather than
    /// only through its call sites. Expected values are CPython `bool(...)`.
    #[test]
    fn truthiness_matches_python_bool() {
        use serde_json::json;

        for (value, expected) in [
            (json!(null), false),
            (json!(false), false),
            (json!(true), true),
            (json!(0), false),
            (json!(1), true),
            (json!(-1), true),
            (json!(0.0), false),
            (json!(-0.0), false),
            (json!(0.5), true),
            (json!(""), false),
            (json!("0"), true),
            (json!([]), false),
            (json!([0]), true),
            (json!({}), false),
            (json!({"a": 0}), true),
            (json!(u64::MAX), true),
        ] {
            assert_eq!(value_is_falsy(&value), !expected, "falsy {value}");
            assert_eq!(value_is_truthy(&value), expected, "truthy {value}");
        }
    }

    /// The integer arm of CPython truthiness reads `int` values that are not
    /// representable as `f64`; the `f64` arm must not see them.
    #[test]
    fn python_int_truthiness_reads_integer_values_only() {
        use serde_json::json;

        assert_eq!(python_int_truthiness(&json!(0)), Some(false));
        assert_eq!(python_int_truthiness(&json!(7)), Some(true));
        assert_eq!(python_int_truthiness(&json!(u64::MAX)), Some(true));
        assert_eq!(python_int_truthiness(&json!(0.0)), None);
        assert_eq!(python_int_truthiness(&json!("0")), None);
        assert_eq!(python_int_truthiness(&json!(null)), None);
    }
}
