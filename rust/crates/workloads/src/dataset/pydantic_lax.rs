// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pydantic-2 lax-mode scalar coercion for trace-row numeric fields.
//!
//! The oracle's trace row models run under pydantic 2's default lax mode
//! (`AIPerfBaseModel`, ai-dynamo/aiperf @ 80662af4),
//! so their numeric fields
//! accept JSON strings, booleans, and integral floats in addition to JSON
//! numbers: `chat_id='1'`, `timestamp='1.5'`, `input_length='16.0'`,
//! `output_length=true`, and `hash_ids=['1']` are accepted.
//!
//! The string grammar here is pinned by probing the oracle's pinned pydantic
//! 2.13.4 (`tests` below encodes the full probe matrix):
//!
//! * integer fields accept an optionally signed run of ASCII digits with
//!   single underscores between digits (`'1_000'`), or — only when the
//!   pure-integer form fails — a decimal whose integer part carries those
//!   underscores exactly and whose fractional part is one or more ASCII
//!   zeros: the oracle checks integrality on the decimal text, so `'16.0'`
//!   and `'16.0000000000000000000000'` parse while `'1.0000000000000001'`
//!   rejects, and `'9007199254740993.0'` keeps its exact digits where an
//!   `f64` route would silently round; exponents (`'1e3'`), hex, infinities,
//!   fractional values (`'1.5'`), and misplaced underscores (`'_16'`,
//!   `'16_'`, `'1__6'`, `'16.0_0'`) are rejected;
//! * float fields accept Python-literal decimals with exponents
//!   (`'1e-3'`), `inf`/`infinity`/`nan` in any case with an optional sign,
//!   and underscores anywhere except leading, trailing, or doubled
//!   (`'1_5.5'`, `'1e1_0'`);
//! * both strip surrounding whitespace (`' 1 '`, `'\t7\n'`), but a float
//!   string mixing whitespace with underscores rejects (`' 1_5.5'`,
//!   `'1_5.5 '`); integer strings allow the mix (`' 1_5'`);
//! * integral JSON floats coerce only inside the open interval
//!   (-2^63, 2^63): the oracle's parser hands pydantic a float for any
//!   integer literal outside `[i64::MIN, u64::MAX]`, and its float-to-int
//!   conversion is i64-bounded, so a JSON `1e19` or `-9223372036854775809`
//!   rejects for every int field whatever its native type.
//!
//! Deliberate narrowings, each a fail-closed guard rather than a parity
//! claim: coerced values must fit the native field type (`i64`/`u64`/`u32`),
//! where the oracle's Python ints are unbounded and accept negatives for the
//! unsigned native fields; and `timestamp` keeps the loader's downstream
//! finite check, so `'nan'`/`'inf'` strings parse here but the row is still
//! rejected as non-finite where the oracle would silently carry the poisoned
//! value.
//!
//! [`lax_number_i64`] and [`lax_vec_number_i64`] are narrower still: they are
//! the number-only variants, sharing the numeric coercion but refusing the
//! string and boolean arms described above. Their callers own the
//! surface-specific restrictions (see each function's doc).

use serde::Deserialize;
use serde::de::Error as _;
use serde_json::Value;

/// `deserialize_with` for an `i64` row field under oracle lax coercion.
pub fn lax_i64<'de, D>(deserializer: D) -> std::result::Result<i64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    coerce_int(&Value::deserialize(deserializer)?)
        .and_then(i64_from_python_int)
        .map_err(D::Error::custom)
}

/// `deserialize_with` for a `u64` row field under oracle lax coercion.
pub fn lax_u64<'de, D>(deserializer: D) -> std::result::Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    coerce_int(&Value::deserialize(deserializer)?)
        .and_then(u64_from_python_int)
        .map_err(D::Error::custom)
}

/// `deserialize_with` for a `u32` row field under oracle lax coercion.
pub fn lax_u32<'de, D>(deserializer: D) -> std::result::Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    coerce_int(&Value::deserialize(deserializer)?)
        .and_then(u32_from_python_int)
        .map_err(D::Error::custom)
}

/// `deserialize_with` for an `f64` row field under oracle lax coercion.
///
/// Non-finite string forms (`'nan'`, `'inf'`) coerce successfully, matching
/// the oracle's parser; the row-level finite check stays with the caller.
pub fn lax_f64<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| D::Error::custom("number is not representable as a double")),
        Value::Bool(b) => Ok(if b { 1.0 } else { 0.0 }),
        Value::String(text) => python_float_str(&text)
            .ok_or_else(|| D::Error::custom("unable to parse string as a number")),
        other => Err(D::Error::custom(format!(
            "invalid type for a numeric field: {}",
            json_type_name(&other)
        ))),
    }
}

/// Nullable plain `float | None` under oracle-lax scalar coercion.
///
/// Unlike [`lax_option_f64`], this has no integer-first branch. In particular,
/// a string mixing surrounding whitespace with underscores is rejected just as
/// it is for the oracle's plain `float`, rather than accepted as an integer.
/// Missing and explicit null remain absent; row-level finite checks still apply.
pub fn lax_option_plain_f64<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<Value>::deserialize(deserializer)?
        .map(lax_f64)
        .transpose()
        .map_err(D::Error::custom)
}

/// Nullable `int | float` timing field under oracle-lax scalar coercion.
///
/// Integer-string parsing precedes float parsing, including the integer
/// grammar's whitespace/underscore combinations. Missing and explicit null
/// remain absent; native f64 representability and row finite checks still apply.
/// Integer strings stage their digit magnitude in i128 (at most i128::MAX).
/// Overflow falls back to the float grammar, which rejects whitespace combined
/// with underscores: `" 340_282_366_920_938_463_463_374_607_431_768_211_456 "`
/// (2^128) is finite in f64 and accepted by Pydantic, but refused here. The
/// same overflow + whitespace + underscore interaction rejects a space-padded
/// underscored 10^41 string on both single-turn and Mooncake rows even though
/// the oracle accepts it and f64 represents a finite value. This is an integer
/// staging/float-grammar limit, not just an f64 range limit, and belongs to the
/// documented arbitrary-precision exclusion.
pub fn lax_option_f64<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<Value>::deserialize(deserializer)?
        .map(|value| {
            if value.is_string()
                && let Ok(integer) = coerce_int(&value)
            {
                return Ok(match integer {
                    PythonInt::Exact(value) => value as f64,
                    PythonInt::Integral(value) => value,
                });
            }
            lax_f64(value)
        })
        .transpose()
        .map_err(D::Error::custom)
}

/// Nullable `int | None` row field under oracle-lax scalar coercion,
/// targeting `u64`. Missing and explicit null remain absent; row-level
/// bounds stay with the caller.
pub fn lax_option_u64<'de, D>(deserializer: D) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<Value>::deserialize(deserializer)?
        .map(|value| coerce_int(&value).and_then(u64_from_python_int))
        .transpose()
        .map_err(D::Error::custom)
}

/// Nullable `int | None` row field under oracle-lax scalar coercion,
/// targeting `u32`. Missing and explicit null remain absent; row-level
/// bounds (for example `gt=0`) stay with the caller.
pub fn lax_option_u32<'de, D>(deserializer: D) -> std::result::Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<Value>::deserialize(deserializer)?
        .map(|value| coerce_int(&value).and_then(u32_from_python_int))
        .transpose()
        .map_err(D::Error::custom)
}

/// `deserialize_with` for a `Vec<i64>` row field: the container must be a
/// JSON array (bare strings, numbers, and `null` are rejected, as the
/// oracle's `list[int]` does) and every element is coerced like a scalar
/// integer field.
pub fn lax_vec_i64<'de, D>(deserializer: D) -> std::result::Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Array(items) => items
            .iter()
            .map(|item| {
                coerce_int(item)
                    .and_then(i64_from_python_int)
                    .map_err(D::Error::custom)
            })
            .collect(),
        other => Err(D::Error::custom(format!(
            "invalid type for a list field: {}",
            json_type_name(&other)
        ))),
    }
}

/// `list[int] | None` stored as an empty vector when the whole member is null.
/// Null elements inside a present list retain the [`lax_vec_i64`] refusal.
pub fn lax_vec_i64_or_null<'de, D>(deserializer: D) -> std::result::Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(Vec::new()),
        value => lax_vec_i64(value).map_err(D::Error::custom),
    }
}

/// `deserialize_with` for an `i64` field accepting JSON numbers only.
///
/// Shares [`lax_i64`]'s numeric coercion, including the open float interval
/// `(-2^63, 2^63)`, but refuses its boolean and string arms. The analyzer
/// consumes raw lengths before pydantic (ai-dynamo/aiperf @ 62510dc2b,
/// `prefix_analyzer.py:97-99,199`),
/// so quoted lengths fail upstream. Refusing boolean
/// lengths is a deliberate narrowing: mixed boolean/numeric traces can analyze
/// upstream. This is not full analyzer parity; its opaque hash keys also have
/// no pydantic integer gate. Callers own those surface-specific restrictions.
pub fn lax_number_i64<'de, D>(deserializer: D) -> std::result::Result<i64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    number_i64(&Value::deserialize(deserializer)?).map_err(D::Error::custom)
}

/// `deserialize_with` for a `Vec<i64>` using [`lax_number_i64`]'s element
/// rule. The container must be a JSON array; explicit null is refused.
pub fn lax_vec_number_i64<'de, D>(deserializer: D) -> std::result::Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Array(items) => items
            .iter()
            .map(|item| number_i64(item).map_err(D::Error::custom))
            .collect(),
        other => Err(D::Error::custom(format!(
            "invalid type for a list field: {}",
            json_type_name(&other)
        ))),
    }
}

fn number_i64(value: &Value) -> std::result::Result<i64, String> {
    match value {
        Value::Number(_) => coerce_int(value).and_then(i64_from_python_int),
        other => Err(format!(
            "invalid type for an integer field: {}",
            json_type_name(other)
        )),
    }
}

/// An oracle-lax integer before the target range check: either an exact
/// integer (JSON integer, boolean, or pure-integer string) or an integral
/// float (JSON float or decimal string), mirroring pydantic's two-stage
/// coercion.
enum PythonInt {
    Exact(i128),
    Integral(f64),
}

/// Coerce one JSON value the way pydantic 2 lax mode coerces an `int`
/// field: numbers, booleans (`true` -> 1), and Python-grammar strings.
fn coerce_int(value: &Value) -> std::result::Result<PythonInt, String> {
    match value {
        Value::Number(number) => {
            if let Some(i) = number.as_i64() {
                return Ok(PythonInt::Exact(i128::from(i)));
            }
            if let Some(u) = number.as_u64() {
                return Ok(PythonInt::Exact(i128::from(u)));
            }
            let f = number
                .as_f64()
                .ok_or_else(|| "number is not representable as a double".to_string())?;
            if f.fract() != 0.0 {
                return Err("got a number with a fractional part".to_string());
            }
            // Pydantic's float-to-int conversion is i64-bounded for every
            // int field: an integral float outside the open interval
            // (-2^63, 2^63) fails with `int_parsing_size`. The oracle meets
            // such floats because orjson hands it one for any integer
            // literal outside [i64::MIN, u64::MAX] (a JSON
            // `-9223372036854775809` arrives as `-9.223372036854776e+18`
            // and rejects there), so mirror the bound before the target
            // range check — a value the oracle rejects must never round
            // into a native type's range.
            if !(f > -(2f64.powi(63)) && f < 2f64.powi(63)) {
                return Err("integer magnitude exceeds the i64 range".to_string());
            }
            Ok(PythonInt::Integral(f))
        }
        Value::Bool(b) => Ok(PythonInt::Exact(i128::from(*b))),
        Value::String(text) => match python_int_str(text) {
            IntString::Parsed(value) => Ok(value),
            IntString::OutOfRange => Err("integer string magnitude out of range".to_string()),
            IntString::Rejected => Err("unable to parse string as an integer".to_string()),
        },
        other => Err(format!(
            "invalid type for an integer field: {}",
            json_type_name(other)
        )),
    }
}

/// The integer string grammars' outcome: the parsed value, a syntactically
/// valid digit run whose magnitude overflows the i128 staging parse (the
/// oracle's unbounded Python ints accept it; the row fails either way, but
/// the message must name range, not a parse failure), or a form the oracle
/// also rejects.
enum IntString {
    Parsed(PythonInt),
    OutOfRange,
    Rejected,
}

/// Parse a Python-grammar integer string. Grammar A is an optionally signed
/// run of ASCII digits allowing single underscores between digits
/// (`'1_000'`). Grammar B, tried only when A fails, is a decimal whose
/// integer part follows the same underscore rule and whose fractional part
/// is one or more ASCII zeros: the oracle checks integrality on the decimal
/// text, so `'16.0'` and `'16.0000000000000000000000'` parse while
/// `'1.0000000000000001'` rejects, and the integer part parses exactly
/// (`'9007199254740993.0'` is not f64-rounded to `9007199254740992`,
/// `'9223372036854775807.0'` reaches `i64::MAX`).
fn python_int_str(raw: &str) -> IntString {
    let trimmed = raw.trim();
    let (negative, unsigned) = match trimmed.as_bytes().first() {
        Some(b'+') => (false, &trimmed[1..]),
        Some(b'-') => (true, &trimmed[1..]),
        _ => (false, trimmed),
    };
    if let Some(digits) = digits_with_underscores(unsigned) {
        return match digits.parse::<i128>() {
            Ok(magnitude) => IntString::Parsed(PythonInt::Exact(if negative {
                -magnitude
            } else {
                magnitude
            })),
            // `digits` is a valid digit run, so the only failure is i128
            // overflow.
            Err(_) => IntString::OutOfRange,
        };
    }
    let Some((int_part, frac_part)) = unsigned.split_once('.') else {
        return IntString::Rejected;
    };
    if frac_part.is_empty() || !frac_part.bytes().all(|b| b == b'0') {
        return IntString::Rejected;
    }
    let Some(int_digits) = digits_with_underscores(int_part) else {
        return IntString::Rejected;
    };
    match int_digits.parse::<i128>() {
        Ok(magnitude) => IntString::Parsed(PythonInt::Exact(if negative {
            -magnitude
        } else {
            magnitude
        })),
        Err(_) => IntString::OutOfRange,
    }
}

/// Parse a Python-grammar float string: a decimal with optional exponent,
/// `inf`/`infinity`/`nan` in any case with an optional sign, with
/// underscores allowed anywhere except leading, trailing, or doubled
/// (`'1_5.5'`, `'1_.5'`, `'1e1_0'` all parse upstream) — but not when the
/// string also carries surrounding whitespace: the oracle rejects
/// `' 1_5.5'`, `'1_5.5 '`, and `'\t1e1_0'` while accepting `' 1.5 '` and
/// `'1_5.5'`. (Integer strings have no such interaction: `' 1_5'` loads.)
/// Stripping the underscores and delegating to Rust's float parser
/// reproduces that grammar exactly on the probed matrix.
fn python_float_str(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('_')
        || trimmed.ends_with('_')
        || trimmed.contains("__")
    {
        return None;
    }
    if trimmed.len() != raw.len() && trimmed.contains('_') {
        return None;
    }
    trimmed
        .chars()
        .filter(|&c| c != '_')
        .collect::<String>()
        .parse()
        .ok()
}

/// Validate a run of ASCII digits with single underscores between digits
/// (`'1_000'`), returning the digit string with underscores removed.
fn digits_with_underscores(text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let bytes = text.as_bytes();
    if bytes[0] == b'_' || bytes[bytes.len() - 1] == b'_' {
        return None;
    }
    let mut digits = String::with_capacity(text.len());
    let mut prev_was_digit = false;
    for &b in bytes {
        match b {
            b'0'..=b'9' => {
                digits.push(b as char);
                prev_was_digit = true;
            }
            // A following underscore or the end of the run fails: the first
            // consumed underscore clears the flag, and a trailing underscore
            // was rejected above.
            b'_' if prev_was_digit => prev_was_digit = false,
            _ => return None,
        }
    }
    Some(digits)
}

/// Lossless conversion for integral floats: every integral `f64` below
/// 2^63 in magnitude is exactly representable, so the cast never rounds.
fn f64_to_i64_exact(value: f64) -> Option<i64> {
    if value.fract() == 0.0 && value >= -(2f64.powi(63)) && value < 2f64.powi(63) {
        Some(value as i64)
    } else {
        None
    }
}

fn f64_to_u64_exact(value: f64) -> Option<u64> {
    if value.fract() == 0.0 && value >= 0.0 && value < 2f64.powi(64) {
        Some(value as u64)
    } else {
        None
    }
}

fn i64_from_python_int(value: PythonInt) -> std::result::Result<i64, String> {
    match value {
        PythonInt::Exact(i) => i64::try_from(i).map_err(|_| "out of range for i64".to_string()),
        PythonInt::Integral(f) => {
            f64_to_i64_exact(f).ok_or_else(|| "out of range for i64".to_string())
        }
    }
}

fn u64_from_python_int(value: PythonInt) -> std::result::Result<u64, String> {
    match value {
        PythonInt::Exact(i) => u64::try_from(i).map_err(|_| "out of range for u64".to_string()),
        PythonInt::Integral(f) => {
            f64_to_u64_exact(f).ok_or_else(|| "out of range for u64".to_string())
        }
    }
}

fn u32_from_python_int(value: PythonInt) -> std::result::Result<u32, String> {
    match value {
        PythonInt::Exact(i) => u32::try_from(i).map_err(|_| "out of range for u32".to_string()),
        PythonInt::Integral(f) if f.fract() == 0.0 && f >= 0.0 && f <= f64::from(u32::MAX) => {
            Ok(f as u32)
        }
        PythonInt::Integral(_) => Err("out of range for u32".to_string()),
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    /// Row shape mirroring the oracle's `BailianTrace` fields under test.
    #[derive(Debug, Deserialize)]
    struct ProbeRow {
        #[serde(deserialize_with = "lax_i64")]
        chat_id: i64,
        #[serde(default = "minus_one", deserialize_with = "lax_i64")]
        parent_chat_id: i64,
        #[serde(deserialize_with = "lax_f64")]
        timestamp: f64,
        #[serde(deserialize_with = "lax_u64")]
        input_length: u64,
        #[serde(deserialize_with = "lax_u32")]
        output_length: u32,
        #[serde(default = "one", deserialize_with = "lax_i64")]
        turn: i64,
        #[serde(default, deserialize_with = "lax_vec_i64")]
        hash_ids: Vec<i64>,
    }

    const fn minus_one() -> i64 {
        -1
    }
    const fn one() -> i64 {
        1
    }

    fn parse_with(field: &str, value: Value) -> std::result::Result<ProbeRow, String> {
        let mut row = serde_json::json!({
            "chat_id": 1, "timestamp": 61.114, "input_length": 521, "output_length": 132,
        });
        row[field] = value;
        serde_json::from_value(row).map_err(|e| e.to_string())
    }

    fn accepts(field: &str, value: Value) -> ProbeRow {
        parse_with(field, value.clone())
            .unwrap_or_else(|e| panic!("oracle accepts {field}={value}: {e}"))
    }

    fn rejects(field: &str, value: Value) {
        assert!(
            parse_with(field, value.clone()).is_err(),
            "oracle rejects {field}={value}"
        );
    }

    /// The accepted half of the pydantic 2.13.4 probe matrix.
    #[test]
    fn lax_matrix_accepts_oracle_forms() {
        use serde_json::json;
        // chat_id: i64
        for (value, want) in [
            (json!("1"), 1),
            (json!(1), 1),
            (json!(1.0), 1),
            (json!(true), 1),
            (json!(-7), -7),
            (json!(" 1 "), 1),
            (json!("+16"), 16),
            (json!("-16.0"), -16),
            (json!("1_6"), 16),
            (json!("\t7\n"), 7),
            (json!("1_000"), 1000),
            (json!("1_6.0"), 16),
            (json!("0_1"), 1),
            (json!("0_1.0"), 1),
            (json!("0.0"), 0),
            (json!("00.00"), 0),
        ] {
            assert_eq!(accepts("chat_id", value).chat_id, want);
        }
        // timestamp: f64
        for (value, want) in [
            (json!("1.5"), 1.5),
            (json!(1.5), 1.5),
            (json!(1), 1.0),
            (json!(true), 1.0),
            (json!("1e3"), 1000.0),
            (json!(" 1.5 "), 1.5),
            (json!("1_5.5"), 15.5),
            (json!("1."), 1.0),
            (json!(".5"), 0.5),
            (json!("1e-3"), 0.001),
            (json!("1_5"), 15.0),
            (json!("+1_5e1_0"), 150_000_000_000.0),
            (json!("1_.5"), 1.5),
            (json!("._5"), 0.5),
            (json!("1e_5"), 100_000.0),
            (json!("1_e5"), 100_000.0),
            (json!("1e1_0"), 10_000_000_000.0),
            (json!("1_0.0_0e1_0"), 100_000_000_000.0),
            (json!("+_1.5"), 1.5),
            (json!("-_1"), -1.0),
            (json!("1_."), 1.0),
            (json!("+1_6"), 16.0),
        ] {
            assert_eq!(accepts("timestamp", value).timestamp, want);
        }
        // Non-finite strings coerce; the row-level finite check owns them.
        for value in [
            "nan", "inf", "-inf", "Infinity", "NaN", "+inf", "INFINITY", "iNf", "-NaN",
        ] {
            accepts("timestamp", json!(value));
        }
        // input_length: u64
        for (value, want) in [
            (json!("16.0"), 16),
            (json!(16.0), 16),
            (json!(true), 1),
            (json!("16.00"), 16),
        ] {
            assert_eq!(accepts("input_length", value).input_length, want);
        }
        // output_length: u32
        for (value, want) in [
            (json!(true), 1),
            (json!(false), 0),
            (json!("3"), 3),
            (json!(3.0), 3),
        ] {
            assert_eq!(accepts("output_length", value).output_length, want);
        }
        // turn / parent_chat_id: i64 with defaults
        assert_eq!(accepts("turn", json!("2")).turn, 2);
        assert_eq!(accepts("turn", json!(2.0)).turn, 2);
        assert_eq!(accepts("turn", json!(true)).turn, 1);
        assert_eq!(accepts("parent_chat_id", json!("5")).parent_chat_id, 5);
        assert_eq!(accepts("parent_chat_id", json!(5.0)).parent_chat_id, 5);
        // hash_ids: per-item coercion
        assert_eq!(accepts("hash_ids", json!(["1"])).hash_ids, [1]);
        assert_eq!(accepts("hash_ids", json!([1.0])).hash_ids, [1]);
        assert_eq!(accepts("hash_ids", json!([true])).hash_ids, [1]);
        assert_eq!(accepts("hash_ids", json!([])).hash_ids, Vec::<i64>::new());
    }

    /// The rejected half of the probe matrix.
    #[test]
    fn lax_matrix_rejects_oracle_rejected_forms() {
        use serde_json::json;
        for value in [
            json!(1.5),
            json!("1.5"),
            json!("abc"),
            json!("1e3"),
            json!("16e1"),
            json!("16."),
            json!("1__6"),
            json!("_16"),
            json!("16_"),
            json!("16.0_0"),
            json!("+ 1"),
            json!("1 6"),
            json!(".0"),
            json!("-.0"),
            json!("+"),
            json!("-"),
            json!(""),
            json!(" "),
            json!("0x10"),
            json!("1.0000001"),
            json!("16.000000000000004"),
            json!("+_16"),
            json!("0x_1"),
            json!("1_6.0_0"),
            json!("16.00_0"),
            json!("1_0_0.0_0"),
            json!("\u{ff11}\u{ff12}"),
            json!(null),
            json!([1]),
            json!({"a": 1}),
        ] {
            rejects("chat_id", value);
        }
        for value in [json!("16.5"), json!(16.5), json!("abc")] {
            rejects("input_length", value);
        }
        for value in [json!("3.5"), json!(3.5)] {
            rejects("output_length", value);
        }
        for value in [json!("2.5"), json!("5.5")] {
            rejects("turn", value.clone());
            rejects("parent_chat_id", value);
        }
        for value in [
            json!("abc"),
            json!(""),
            json!(" "),
            json!("0x1.8p1"),
            json!("_1.5"),
            json!("1.5_"),
            json!("1__5.5"),
            json!("1._"),
            json!("1e5_"),
            json!("1_"),
            json!("_"),
            json!("+_"),
            json!(null),
            json!([1.5]),
        ] {
            rejects("timestamp", value);
        }
        // hash_ids: container must be a list; per-item integer rules apply.
        for value in [json!("123"), json!(123), json!(null), json!(["1.5"])] {
            rejects("hash_ids", value);
        }
    }

    /// Grammar B checks integrality on the decimal text, not through `f64`.
    /// Digits survive exactly past 2^53, in-range `i64`
    /// boundary values accept, and fractional digits beyond `f64` precision
    /// still reject — every case probed against the oracle's model.
    #[test]
    fn lax_decimal_strings_are_exact_not_f64_rounded() {
        use serde_json::json;
        // (a) No silent rounding past 2^53, including list items.
        assert_eq!(
            accepts("chat_id", json!("9007199254740993.0")).chat_id,
            9007199254740993
        );
        assert_eq!(
            accepts("hash_ids", json!(["9007199254740993.0"])).hash_ids,
            [9007199254740993]
        );
        // (b) In-range i64 boundary values accept.
        assert_eq!(
            accepts("chat_id", json!("9223372036854775807.0")).chat_id,
            i64::MAX
        );
        assert_eq!(
            accepts("chat_id", json!("9223372036854775806.0")).chat_id,
            9223372036854775806
        );
        // (c) Nonzero fractional digits reject no matter how far past f64
        // precision; an all-zeros tail of any length accepts.
        rejects("chat_id", json!("16.00000000000000000000001"));
        rejects("chat_id", json!("1.0000000000000001"));
        assert_eq!(
            accepts("chat_id", json!("16.0000000000000000000000")).chat_id,
            16
        );
        // The oracle's unbounded int still meets the native range guard.
        rejects("chat_id", json!("9223372036854775808.0"));
        rejects("input_length", json!("10000000000000000000000000.0"));
    }

    /// The oracle rejects float strings that mix surrounding
    /// whitespace with underscores, while allowing either alone; integer
    /// strings allow the mix.
    #[test]
    fn lax_float_strings_reject_whitespace_underscore_mixes() {
        use serde_json::json;
        for value in [
            json!(" 1_5.5"),
            json!("1_5.5 "),
            json!("\t1e1_0"),
            json!("\u{a0}1_5.5\u{a0}"),
            json!(" 1_5 "),
            json!("1_5 "),
        ] {
            rejects("timestamp", value);
        }
        // Whitespace alone and underscores alone still parse, including
        // non-ASCII whitespace.
        assert_eq!(
            accepts("timestamp", json!("\u{a0}1.5\u{a0}")).timestamp,
            1.5
        );
        assert_eq!(accepts("timestamp", json!(" 1.5 ")).timestamp, 1.5);
        assert_eq!(accepts("timestamp", json!("1_5.5")).timestamp, 15.5);
        // The integer grammar has no such interaction.
        assert_eq!(accepts("chat_id", json!(" 1_5")).chat_id, 15);
        assert_eq!(accepts("chat_id", json!("1_5 ")).chat_id, 15);
    }

    /// Integral JSON floats coerce only inside the open
    /// interval (-2^63, 2^63), matching pydantic's i64-bounded float-to-int
    /// conversion (the oracle's orjson hands it a float for out-of-i64
    /// integer literals, so the bound applies to integer spellings too).
    #[test]
    fn lax_json_floats_respect_the_i64_open_interval() {
        use serde_json::json;
        // Inside: exact for every integral f64.
        assert_eq!(
            accepts("chat_id", json!(9007199254740992.0)).chat_id,
            9007199254740992
        );
        // At or beyond the endpoints: reject, never round into range.
        rejects("chat_id", json!(-9223372036854775808.0));
        rejects("chat_id", json!(-9223372036854775809.0));
        rejects("input_length", json!(1e19));
        rejects("output_length", json!(1e19));
        // Integer literals outside [i64::MIN, u64::MAX] overflow to f64 in
        // serde_json's number parser, so the real file path meets the same
        // bound (covered by the float spellings above).
        // u64-range positive integers still reach u64 fields exactly (the
        // oracle's unbounded int path accepts them too).
        assert_eq!(
            accepts("input_length", json!(18446744073709551615u64)).input_length,
            u64::MAX
        );
    }

    /// A digit run whose magnitude overflows the i128 staging parse names
    /// range, not a parse failure.
    #[test]
    fn lax_huge_integer_strings_report_out_of_range() {
        use serde_json::json;
        let error = parse_with("chat_id", json!("1".repeat(64))).expect_err("overflow");
        assert!(error.contains("out of range"), "unexpected error: {error}");
        let error =
            parse_with("chat_id", json!(format!("{}.0", "1".repeat(64)))).expect_err("overflow");
        assert!(error.contains("out of range"), "unexpected error: {error}");
    }

    /// Native range guards the oracle does not have: negative and
    /// overflowing values for unsigned fields fail closed.
    #[test]
    fn lax_unsigned_fields_fail_closed_on_negative_and_overflow() {
        use serde_json::json;
        for value in [json!(-5), json!("-5"), json!(-5.0)] {
            rejects("input_length", value.clone());
            rejects("output_length", value);
        }
        rejects("input_length", json!("18446744073709551616"));
        rejects("output_length", json!(4294967296u64));
        // The oracle's Python ints are unbounded; i64 fields stay bounded.
        rejects("chat_id", json!("9223372036854775808"));
        accepts("chat_id", json!("9223372036854775807"));
    }

    /// Absent defaulted fields keep their defaults; explicit null rejects.
    #[test]
    fn lax_defaults_apply_only_when_absent() {
        use serde_json::json;
        let row = parse_with("chat_id", json!(1)).expect("base row parses");
        assert_eq!(row.parent_chat_id, -1);
        assert_eq!(row.turn, 1);
        assert!(row.hash_ids.is_empty());
        rejects("parent_chat_id", json!(null));
        rejects("turn", json!(null));
        rejects("hash_ids", json!(null));
    }

    #[test]
    fn lax_number_fields_share_numeric_bounds_but_refuse_strings_and_booleans() {
        use serde_json::json;

        #[derive(Debug, Deserialize)]
        struct NumberRow {
            #[serde(deserialize_with = "lax_number_i64")]
            length: i64,
            #[serde(default, deserialize_with = "lax_vec_number_i64")]
            hash_ids: Vec<i64>,
        }
        let parse = |row: Value| serde_json::from_value::<NumberRow>(row);

        for value in [json!(2), json!(2.0), json!(i64::MIN), json!(i64::MAX)] {
            let expected = lax_i64(value.clone()).expect("shared numeric arm");
            let row = parse(json!({"length": value.clone(), "hash_ids": [value]}))
                .expect("number-only row");
            assert_eq!(row.length, expected);
            assert_eq!(row.hash_ids, vec![expected]);
        }
        assert!(parse(json!({"length": 1})).unwrap().hash_ids.is_empty());
        for value in [
            json!(1.5),
            json!(1e30),
            json!(-9223372036854775808.0),
            json!(9223372036854775808u64),
            json!(true),
            json!("2"),
            json!(null),
        ] {
            assert!(
                parse(json!({"length": value.clone()})).is_err(),
                "refuses length={value}"
            );
            assert!(
                parse(json!({"length": 1, "hash_ids": [value.clone()]})).is_err(),
                "refuses hash_ids=[{value}]"
            );
        }
        assert!(parse(json!({"length": 1, "hash_ids": null})).is_err());
    }
}
