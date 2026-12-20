// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pydantic-compatible scalar coercions shared by recorded wire schemas.

use num_bigint::BigInt;
use serde_json::Value;

use crate::graph::recorded_trace::RecordedTraceError;

/// Coerce `value` to a string, labelling any type mismatch with the calling
/// parser's `source` (e.g. `"Dynamo"`, `"WEKA"`) and field `label`. Shared by
/// the recorded-schema parsers so the strict "must be a string" accessor lives
/// in one place while each parser keeps its own source prefix and error wording.
pub fn string(value: &Value, source: &str, label: &str) -> Result<String, RecordedTraceError> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| RecordedTraceError(format!("{source} {label} must be a string")))
}

/// Coerce `value` to a `BigInt` through the Pydantic-compatible [`integer`]
/// path, labelling any failure with the calling parser's `source` and field
/// `label`. Shared by the recorded-schema parsers (see [`string`]).
pub fn integer_labeled(
    value: &Value,
    source: &str,
    label: &str,
) -> Result<BigInt, RecordedTraceError> {
    integer(value).ok_or_else(|| RecordedTraceError(format!("{source} {label} must be an integer")))
}

/// Parse a raw JSON number token (as emitted by a serde_json [`RawValue`]) into
/// an `i128` hash without ever coercing through `f64`.
///
/// Recorded WEKA/Dynamo cache-block hash ids routinely exceed `u64::MAX` (e.g.
/// `184467440737095516170`). Decoding the enclosing document into a plain
/// [`Value`] would round those tokens through `f64` and silently lose the low
/// digits unless `serde_json`'s global `arbitrary_precision` feature is on; that
/// feature has broad side effects (it turns every number into an internal map),
/// so instead callers capture the untouched hash token via [`RawValue`] and hand
/// its text here. Bare integer strings parse directly; Pydantic-compatible
/// integral decimal-float tokens (`"1.2e3"`, `"16.0"`) fall through
/// `decimal_integer` to stay byte-exact with the [`integer`] coercion path.
///
/// [`RawValue`]: serde_json::value::RawValue
pub fn hash_i128_from_raw_text(text: &str) -> Option<i128> {
    let text = text.trim();
    // Fast path for the shape every published hash array actually has: an
    // unsigned run of ASCII digits. The generic 128-bit checked multiply-add
    // loop below costs several times a short `u64` accumulation, and a hash
    // array is the dominant byte mass of a WEKA corpus (99.3% of the pinned
    // `cc-traces-weka-062126` file), so this loop runs once per block id.
    // Nineteen digits is the widest run that cannot overflow `u64`, and for
    // that shape the result is exactly what `i128::from_str` returns.
    if let Some(value) = short_unsigned_digits(text.as_bytes()) {
        return Some(i128::from(value));
    }
    if let Ok(value) = text.parse::<i128>() {
        return Some(value);
    }
    i128::try_from(decimal_integer(text)?).ok()
}

/// Accumulate an unsigned run of at most 19 ASCII digits, which cannot
/// overflow `u64`. Returns `None` for any other token so the caller keeps the
/// full Pydantic-compatible coercion path.
fn short_unsigned_digits(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || bytes.len() > 19 {
        return None;
    }
    let mut value = 0_u64;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u64::from(byte - b'0');
    }
    Some(value)
}

pub fn integer(value: &Value) -> Option<BigInt> {
    match value {
        Value::Bool(value) => Some(BigInt::from(u8::from(*value))),
        Value::String(value) => integer_from_text(value),
        Value::Number(number) => integer_from_number(number),
        _ => None,
    }
}

/// The [`integer`] coercion for a JSON string's decoded text.
///
/// Split out so a decoder that never builds a [`Value`] can apply the same
/// rule; [`integer`] is the only other caller and delegates here.
pub fn integer_from_text(text: &str) -> Option<BigInt> {
    let value = text.trim();
    value.parse().ok().or_else(|| {
        (!value.contains(['e', 'E']))
            .then(|| decimal_integer(value))
            .flatten()
    })
}

/// The [`integer`] coercion for a decoded JSON number.
///
/// `serde_json` retains whether a token was written as an integer or a float,
/// and the coercion depends on that rendering (`16.0` is integral, `1.25` is
/// not), so the number is rendered back to its token text exactly as
/// [`integer`] always did.
pub fn integer_from_number(number: &serde_json::Number) -> Option<BigInt> {
    let text = number.to_string();
    text.parse().ok().or_else(|| decimal_integer(&text))
}

/// The [`float`] coercion for a JSON string's decoded text.
pub fn float_from_text(text: &str) -> Option<f64> {
    text.trim().parse().ok()
}

pub fn float(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        Value::String(value) => float_from_text(value),
        Value::Number(number) => number.as_f64(),
        _ => None,
    }
}

fn decimal_integer(text: &str) -> Option<BigInt> {
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i64>().ok()?),
        None => (text, 0),
    };
    let (negative, mantissa) = match mantissa.as_bytes().first().copied() {
        Some(b'-') => (true, &mantissa[1..]),
        Some(b'+') => (false, &mantissa[1..]),
        _ => (false, mantissa),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if whole.is_empty() && fraction.is_empty()
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let mut digits = format!("{whole}{fraction}");
    let scale = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
    if scale >= 0 {
        let zeroes = usize::try_from(scale).ok()?;
        if zeroes > 100_000 {
            return None;
        }
        digits.extend(std::iter::repeat_n('0', zeroes));
    } else {
        let removed = usize::try_from(scale.checked_neg()?).ok()?;
        if removed > digits.len()
            || !digits[digits.len().saturating_sub(removed)..]
                .bytes()
                .all(|byte| byte == b'0')
        {
            return None;
        }
        digits.truncate(digits.len() - removed);
    }
    if digits.is_empty() {
        digits.push('0');
    }
    let magnitude = digits.parse::<BigInt>().ok()?;
    Some(if negative { -magnitude } else { magnitude })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn integer_accepts_integral_json_floats_strings_and_booleans() {
        assert_eq!(integer(&json!(1.0)), Some(BigInt::from(1)));
        assert_eq!(integer(&json!(1.25)), None);
        assert_eq!(integer(&json!(1.2e3)), Some(BigInt::from(1200)));
        assert_eq!(integer(&json!("42")), Some(BigInt::from(42)));
        assert_eq!(integer(&json!("42.0")), Some(BigInt::from(42)));
        assert_eq!(integer(&json!(" 42 ")), Some(BigInt::from(42)));
        assert_eq!(integer(&json!("1.2e3")), None);
        assert_eq!(integer(&json!(true)), Some(BigInt::from(1)));
    }

    #[test]
    fn hash_from_raw_text_preserves_wide_ids_without_f64_coercion() {
        assert_eq!(
            hash_i128_from_raw_text("184467440737095516170"),
            Some(184467440737095516170_i128)
        );
        assert_eq!(hash_i128_from_raw_text(" 42 "), Some(42));
        assert_eq!(hash_i128_from_raw_text("-1"), Some(-1));
        assert_eq!(hash_i128_from_raw_text("16.0"), Some(16));
        assert_eq!(hash_i128_from_raw_text("1.2e3"), Some(1200));
        assert_eq!(hash_i128_from_raw_text("1.25"), None);
        assert_eq!(hash_i128_from_raw_text("\"42\""), None);
    }

    #[test]
    fn short_digit_fast_path_agrees_with_the_generic_parse_at_its_boundary() {
        // The fast path covers unsigned runs of at most 19 digits; every one of
        // them must equal what the generic path returns, and the first length
        // it declines (20 digits) must still be handled by the generic path.
        for text in ["0", "007", "42", "9999999999999999999"] {
            assert_eq!(
                hash_i128_from_raw_text(text),
                Some(text.parse::<i128>().unwrap()),
                "{text}"
            );
        }
        assert_eq!(
            short_unsigned_digits(b"9999999999999999999"),
            Some(9_999_999_999_999_999_999)
        );
        assert_eq!(short_unsigned_digits(b"12345678901234567890"), None);
        assert_eq!(short_unsigned_digits(b"+1"), None);
        assert_eq!(short_unsigned_digits(b"-1"), None);
        assert_eq!(short_unsigned_digits(b"1.0"), None);
        assert_eq!(short_unsigned_digits(b""), None);
        // Twenty digits stays exact through the generic path.
        assert_eq!(
            hash_i128_from_raw_text("12345678901234567890"),
            Some(12345678901234567890_i128)
        );
    }

    // Guard: `serde_json`'s `arbitrary_precision` feature must NOT be enabled.
    //
    // With `arbitrary_precision` on, every JSON number is stored as a private
    // `{"$serde_json::private::Number":"..."}` map internally.  This breaks
    // direct `from_str` into any struct that has `f64` fields (the deserializer
    // sees a map where it expects a float and errors), corrupts minijinja template
    // rendering of numeric values, and makes `Value::Number::as_u64()` return
    // `None` for numbers that fit in u64. WEKA/Dynamo hash precision uses
    // `RawValue`-based parsing in `source.rs`; this test prevents accidental
    // enablement.
    #[test]
    fn serde_json_arbitrary_precision_not_enabled() {
        // 1. Direct from_str into a struct with an f64 field must succeed.
        //    With arbitrary_precision this fails: "invalid type: map, expected f64".
        #[derive(serde::Deserialize)]
        struct HasRate {
            #[allow(dead_code)]
            rate: f64,
        }
        serde_json::from_str::<HasRate>(r#"{"rate": 1.5}"#)
            .expect("arbitrary_precision is enabled: f64 field deserialization broken");

        // 2. A u64-range integer parsed from a JSON string must round-trip as u64.
        //    With arbitrary_precision, as_u64() returns None for all values.
        let v: serde_json::Value = serde_json::from_str("42").unwrap();
        assert_eq!(
            v.as_u64(),
            Some(42),
            "arbitrary_precision is enabled: as_u64() returned None"
        );

        // 3. A number that exceeds f64 precision is stored as f64 (not exact).
        //    This is the accepted trade-off: hash fields use RawValue instead.
        //    Verify the imprecise f64 path — if arbitrary_precision were on, this
        //    would be an exact-string object rather than a Number variant.
        let wide: serde_json::Value = serde_json::from_str("184467440737095516170").unwrap();
        assert!(
            wide.is_number(),
            "arbitrary_precision is enabled: wide integer parsed as an object, not a number"
        );
    }
}
