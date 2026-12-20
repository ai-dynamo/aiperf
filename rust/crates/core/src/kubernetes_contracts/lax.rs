// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pydantic-lax scalar decoding for the CR wrapper's scalar leaves.
//!
//! The oracle's CRD spec models (`aiperf.kubernetes.crd_models`) run on
//! pydantic v2 in the default LAX mode: `aiperf.config.base.BaseConfig` sets
//! only `alias_generator=to_camel, populate_by_name=True` — no `strict=True`.
//! Templated manifests (Helm/CI/Jinja) routinely emit quoted scalars or
//! always-float numbers where the CRD declares an integer or a boolean, and
//! the oracle coerces them; serde's concrete types rejected the same
//! documents, making the native admission boundary strictly narrower than the
//! oracle — the one divergence direction the operator contract forbids.
//!
//! These helpers reproduce the oracle's coercion rules exactly. Every rule
//! below was measured against the pinned oracle (pydantic 2.13.4 /
//! pydantic-core 2.46.4, Python-mode `model_validate` over JSON-parsed
//! input), not inferred from documentation:
//!
//! * **integer leaf** accepts a JSON integer; a JSON float that is integral
//!   and inside the i64 window (pydantic-core rejects larger float inputs
//!   with `int_parsing_size`); a JSON bool (`true` → 1, `false` → 0); and a
//!   string that — after trimming whitespace — is either an ASCII integer
//!   literal or an ASCII decimal `D+.D+` whose fractional digits are all
//!   zero. The decimal check is EXACT, not f64: `"9007199254740993.0"` is
//!   9007199254740993 but `"4.0000000000000001"` is rejected. Underscores
//!   follow the Python literal rule (single `_` between digits) and are
//!   allowed in the integer part only (`"4_0.0"` → 40, `"4.0_0"` rejected).
//!   An optional sign is accepted; exponent forms (`"1e3"`, `"4.0e0"`),
//!   radix prefixes (`"0x10"`), and non-ASCII digits are rejected.
//! * **float leaf** accepts a JSON number; a JSON bool (`true` → 1.0); and a
//!   string carrying a full float literal — optional sign, mantissa with an
//!   optional point (`"60."`, `".5"` both accepted), optional exponent, and
//!   underscores between digits in any digit run (`"1_0.5e1_0"` accepted) —
//!   with whitespace trimmed. Non-finite results are rejected because every
//!   wrapper float leaf is the oracle's `FiniteFloat`; this also matches the
//!   oracle's rejection of `"inf"`/`"nan"` strings and of a `1e400` JSON
//!   literal (serde_json already rejects the literal as out of range).
//! * **bool leaf** accepts a JSON bool; the integers `0`/`1`; the floats
//!   `0.0`/`1.0` (any other number rejected); and the strings `true`,
//!   `false`, `yes`, `no`, `on`, `off`, `t`, `f`, `y`, `n`, `1`, `0` in any
//!   ASCII case — with NO whitespace trimming (`" true"` is rejected).
//!
//! One deliberate divergence remains, in the stricter direction only for
//! values that cannot be represented at all: the Rust leaves are concrete
//! `u32`/`u64`/`i64` where the oracle's Python ints are unbounded, so a
//! literal or string above the leaf's range still rejects here (pydantic
//! itself rejects only over-window FLOAT inputs; a decimal STRING beyond the
//! leaf's range is the divergence). In-cluster this is unreachable for the
//! u32/i64 leaves at int64 scale (the apiserver bounds `type: integer` CRD
//! fields to int64, and no schedulable workload carries 2^32 connections per
//! worker); for `randomSeed`/`maxFailures` only values above 2^64-1 diverge.
//!
//! This module is the workspace's single lax implementation. The CR wrapper's
//! scalar leaves, the `podTemplate`/`scheduling` shape validation, the
//! placement models in `aiperf-operator-objects`, and the job-create
//! handler's raw spec reads all route through these visitors, so a document
//! the admission boundary accepts is never re-judged by a second, divergent
//! coercion downstream.

use std::fmt;

use serde::Deserialize;
use serde::de::{self, Deserializer, Visitor};
use serde_json::Value;

/// Split an optional leading `+`/`-` sign, returning `is_negative` and the
/// remainder. A sign separated from the digits by whitespace is rejected
/// later by the digit-run grammar, matching the oracle (`"+ 4"` rejected).
fn split_sign(s: &str) -> (bool, &str) {
    if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    }
}

/// Validate a Python-literal digit run — ASCII digits with single
/// underscores strictly between digits (`"1_000"` ok; `"_4"`, `"4_"`,
/// `"1__000"` rejected) — and return it with underscores removed.
fn clean_digit_run(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_digit() {
            out.push(b as char);
        } else if b == b'_' {
            let surrounded = i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit();
            if !surrounded {
                return None;
            }
        } else {
            return None;
        }
    }
    Some(out)
}

/// Parse a lax integer string: an integer literal, or an exact decimal
/// `D+.D+` whose fractional digits are all zero. Whitespace-trimmed first
/// (the oracle trims Unicode whitespace; `str::trim` matches).
fn parse_lax_int_str(raw: &str) -> Option<i128> {
    let trimmed = raw.trim();
    let (negative, body) = split_sign(trimmed);
    if let Some(digits) = clean_digit_run(body) {
        return digits
            .parse::<i128>()
            .ok()
            .map(|v| if negative { -v } else { v });
    }
    let (int_part, frac_part) = body.split_once('.')?;
    let int_digits = clean_digit_run(int_part)?;
    // The fractional part is plain digits only (no underscores), and the
    // value is integral only when every fractional digit is zero — an exact
    // decimal comparison, so 2^53+1 survives and 4.000...01 does not.
    if frac_part.is_empty() || !frac_part.bytes().all(|b| b == b'0') {
        return None;
    }
    int_digits
        .parse::<i128>()
        .ok()
        .map(|v| if negative { -v } else { v })
}

/// Consume one digit run with Python underscore rules, pushing the digits
/// onto `out`; return the digit count. Stops at the first byte that is not
/// part of the run.
fn take_digit_run(bytes: &[u8], i: &mut usize, out: &mut String) -> usize {
    let mut digits = 0;
    while *i < bytes.len() {
        let b = bytes[*i];
        if b.is_ascii_digit() {
            out.push(b as char);
            digits += 1;
            *i += 1;
        } else if b == b'_' && digits > 0 && *i + 1 < bytes.len() && bytes[*i + 1].is_ascii_digit()
        {
            *i += 1;
        } else {
            break;
        }
    }
    digits
}

/// Validate and normalize a full float literal (sign, mantissa with optional
/// point, optional exponent, underscores between digits). The normalized
/// form is parseable by Rust's `f64::from_str`; a trailing dot with an empty
/// fraction (`"60."`) is dropped so `"5.e2"` normalizes to `"5e2"`.
fn clean_float_literal(trimmed: &str) -> Option<String> {
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    let mut out = String::with_capacity(trimmed.len());
    if matches!(bytes.first(), Some(b'+') | Some(b'-')) {
        out.push(bytes[0] as char);
        i = 1;
    }
    let mut mantissa_digits = take_digit_run(bytes, &mut i, &mut out);
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let before = out.len();
        let frac_digits = take_digit_run(bytes, &mut i, &mut out);
        if frac_digits > 0 {
            out.insert(before, '.');
        }
        mantissa_digits += frac_digits;
    }
    if mantissa_digits == 0 {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        out.push('e');
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            out.push(bytes[i] as char);
            i += 1;
        }
        if take_digit_run(bytes, &mut i, &mut out) == 0 {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }
    Some(out)
}

/// Parse a lax float string, rejecting non-finite results (`FiniteFloat`
/// parity — the oracle accepts `"inf"`/`"nan"` as float text and then
/// rejects the non-finite value at the same boundary).
fn parse_lax_float_str(raw: &str) -> Option<f64> {
    let cleaned = clean_float_literal(raw.trim())?;
    cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// The pydantic-core bool string set: exact members, ASCII case-insensitive,
/// never whitespace-trimmed.
fn parse_lax_bool_str(raw: &str) -> Option<bool> {
    match raw.to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "on" | "1" => Some(true),
        "false" | "f" | "no" | "n" | "off" | "0" => Some(false),
        _ => None,
    }
}

/// pydantic-core's float→int size window: float inputs must fit i64
/// (`int_parsing_size` past it). The window is `[-2^63, 2^63)`; `2^63`
/// itself is rejected because `f64(i64::MAX)` rounds up to `2^63`.
const FLOAT_INT_WINDOW: std::ops::Range<f64> = -9223372036854775808.0..9223372036854775808.0;

/// Convert an integral f64 inside [`FLOAT_INT_WINDOW`] to i128.
fn int_from_f64(v: f64) -> Option<i128> {
    // IEEE equality is the oracle's semantic here: `-0.0` and `0.0` compare
    // equal, which is exactly how pydantic's float→int integrality check
    // treats negative zero.
    #[allow(clippy::float_cmp)]
    if !v.is_finite() || v.fract() != 0.0 || !FLOAT_INT_WINDOW.contains(&v) {
        return None;
    }
    Some(v as i128)
}

/// Shared visitor state for integer leaves; `[min, max]` is the leaf type's
/// range (`u32`/`u64`/`i64`).
struct LaxIntVisitor {
    min: i128,
    max: i128,
    type_name: &'static str,
}

impl LaxIntVisitor {
    fn finish<E: de::Error>(&self, value: i128) -> Result<i128, E> {
        if (self.min..=self.max).contains(&value) {
            Ok(value)
        } else {
            Err(de::Error::custom(self.expected()))
        }
    }

    fn expected(&self) -> String {
        format!(
            "invalid type: unsupported value, expected {} (an integer, an integral float, a boolean, or a numeric string)",
            self.type_name
        )
    }
}

impl Visitor<'_> for LaxIntVisitor {
    type Value = i128;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.expected())
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<i128, E> {
        // pydantic lax accepts bool→int (`True` → 1).
        Ok(i128::from(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<i128, E> {
        self.finish(i128::from(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<i128, E> {
        self.finish(i128::from(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<i128, E> {
        match int_from_f64(v) {
            Some(v) => self.finish(v),
            None => Err(de::Error::custom(self.expected())),
        }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<i128, E> {
        match parse_lax_int_str(v) {
            Some(v) => self.finish(v),
            None => Err(de::Error::custom(self.expected())),
        }
    }
}

struct LaxFloatVisitor;

impl LaxFloatVisitor {
    fn reject<E: de::Error>() -> Result<f64, E> {
        Err(de::Error::custom(
            "invalid type: unsupported value, expected a float (a number, a boolean, or a numeric string)",
        ))
    }
}

impl Visitor<'_> for LaxFloatVisitor {
    type Value = f64;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            "invalid type: unsupported value, expected a float (a number, a boolean, or a numeric string)",
        )
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<f64, E> {
        // pydantic lax accepts bool→float (`True` → 1.0).
        Ok(f64::from(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
        Ok(v as f64)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
        Ok(v as f64)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
        if v.is_finite() { Ok(v) } else { Self::reject() }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
        match parse_lax_float_str(v) {
            Some(v) => Ok(v),
            None => Self::reject(),
        }
    }
}

struct LaxBoolVisitor;

impl LaxBoolVisitor {
    fn reject<E: de::Error>() -> Result<bool, E> {
        Err(de::Error::custom(
            "invalid type: unsupported value, expected a boolean (a bool, 0/1, or a boolean string)",
        ))
    }
}

impl Visitor<'_> for LaxBoolVisitor {
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            "invalid type: unsupported value, expected a boolean (a bool, 0/1, or a boolean string)",
        )
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<bool, E> {
        Ok(v)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<bool, E> {
        match v {
            0 => Ok(false),
            1 => Ok(true),
            _ => Self::reject(),
        }
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<bool, E> {
        match v {
            0 => Ok(false),
            1 => Ok(true),
            _ => Self::reject(),
        }
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<bool, E> {
        // IEEE equality is the oracle's semantic: pydantic's float→bool
        // accepts exactly the values equal to 0.0 or 1.0, `-0.0` included.
        #[allow(clippy::float_cmp)]
        if v == 0.0 {
            Ok(false)
        } else if v == 1.0 {
            Ok(true)
        } else {
            Self::reject()
        }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<bool, E> {
        match parse_lax_bool_str(v) {
            Some(v) => Ok(v),
            None => Self::reject(),
        }
    }
}

macro_rules! lax_leaf {
    // An `Option` leaf: explicit `null` decodes to `None` (the wrapper's
    // `Option` is deliberately laxer than the oracle's non-optional leaf;
    // that gap is owned elsewhere). `$convert` maps the visitor's value onto
    // the leaf type — infallible because the visitor already range-checked.
    (opt $newtype:ident, $opt_fn:ident, $ty:ty, $visitor:expr, $convert:expr) => {
        struct $newtype($ty);

        impl<'de> Deserialize<'de> for $newtype {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                deserializer
                    .deserialize_any($visitor)
                    .map(|v| $newtype(($convert)(v)))
            }
        }

        /// `deserialize_with` adapter for an optional lax leaf: explicit
        /// `null` decodes to `None`.
        pub fn $opt_fn<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<$ty>, D::Error> {
            Ok(Option::<$newtype>::deserialize(deserializer)?.map(|v| v.0))
        }
    };
    // A required leaf with a serde default: explicit `null` rejects, exactly
    // like the oracle's non-optional field.
    (both $newtype:ident, $opt_fn:ident, $plain_fn:ident, $ty:ty, $visitor:expr, $convert:expr) => {
        lax_leaf!(opt $newtype, $opt_fn, $ty, $visitor, $convert);

        /// `deserialize_with` adapter for a required lax leaf: explicit
        /// `null` rejects, exactly like the oracle's non-optional field.
        pub fn $plain_fn<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<$ty, D::Error> {
            $newtype::deserialize(deserializer).map(|v| v.0)
        }
    };
}

lax_leaf!(opt LaxU32, lax_opt_u32, u32, LaxIntVisitor {
    min: 0,
    max: i128::from(u32::MAX),
    type_name: "an integer leaf",
}, |v: i128| v as u32);
lax_leaf!(both LaxU64, lax_opt_u64, lax_u64, u64, LaxIntVisitor {
    min: 0,
    max: i128::from(u64::MAX),
    type_name: "an integer leaf",
}, |v: i128| v as u64);
lax_leaf!(opt LaxI64, lax_opt_i64, i64, LaxIntVisitor {
    min: i128::from(i64::MIN),
    max: i128::from(i64::MAX),
    type_name: "an integer leaf",
}, |v: i128| v as i64);
lax_leaf!(opt LaxF64, lax_opt_f64, f64, LaxFloatVisitor, |v: f64| v);
lax_leaf!(both LaxBool, lax_opt_bool, lax_bool, bool, LaxBoolVisitor, |v: bool| v);

/// Read an already-decoded JSON value as a bool with the oracle's lax rules,
/// for the operator paths that hold an admitted CR as a [`Value`] rather than
/// a typed wrapper. `None` is exactly the value set the oracle's non-optional
/// `bool` field rejects (`null`, numbers other than 0/1, strings outside the
/// pydantic set); the caller maps it to its own refusal.
#[must_use]
pub fn bool_value(value: &Value) -> Option<bool> {
    lax_bool(value.clone()).ok()
}

/// Read an already-decoded JSON value as an integer in the i64 window with
/// the oracle's lax rules. `null` and non-coercible values both read as
/// `None`; a caller that treats an explicit `null` as an absent optional leaf
/// matches on the raw value before consulting this reader.
#[must_use]
pub fn i64_value(value: &Value) -> Option<i64> {
    lax_opt_i64(value.clone()).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_leaf_matches_pydantic_string_grammar() {
        for (raw, expected) in [
            ("4", Some(4i128)),
            ("+4", Some(4)),
            ("-5", Some(-5)),
            ("04", Some(4)),
            (" 4 ", Some(4)),
            ("\t4\n", Some(4)),
            (" 4", Some(4)), // the oracle trims Unicode whitespace
            ("1_000", Some(1000)),
            ("4_0", Some(40)),
            ("-0", Some(0)),
            ("4.0", Some(4)),
            ("4.000", Some(4)),
            ("+4.0", Some(4)),
            (" 4.0 ", Some(4)),
            ("1_0.0", Some(10)),
            ("4_0.0", Some(40)),
            ("04.00", Some(4)),
            ("9007199254740993.0", Some(9007199254740993)), // exact, not f64
            ("4.5", None),
            ("4.0000000000000001", None),
            ("4.", None),
            (".0", None),
            ("4e0", None),
            ("4.0e0", None),
            ("1e3", None),
            ("0x10", None),
            ("0b101", None),
            ("4.0_0", None),
            ("_4", None),
            ("4_", None),
            ("1__000", None),
            ("+ 4", None),
            ("", None),
            ("   ", None),
            ("abc", None),
            ("٤", None), // non-ASCII digits rejected
        ] {
            assert_eq!(parse_lax_int_str(raw), expected, "input {raw:?}");
        }
    }

    #[test]
    fn float_leaf_matches_pydantic_string_grammar() {
        for (raw, expected) in [
            ("60", Some(60.0)),
            ("60.5", Some(60.5)),
            ("-1.5", Some(-1.5)),
            ("+60", Some(60.0)),
            (" 60.5 ", Some(60.5)),
            ("60.", Some(60.0)),
            (".5", Some(0.5)),
            ("1e3", Some(1000.0)),
            ("1E3", Some(1000.0)),
            ("1e+3", Some(1000.0)),
            ("1_000", Some(1000.0)),
            ("60_000.5", Some(60000.5)),
            ("1_0.5e1_0", Some(105000000000.0)),
            ("5.e2", Some(500.0)),
            ("inf", None), // FiniteFloat parity
            ("-inf", None),
            ("nan", None),
            ("Infinity", None),
            ("0x10", None),
            ("_4.5", None),
            ("4.5_", None),
            ("4__5", None),
            ("", None),
            ("١.٥", None),
        ] {
            assert_eq!(parse_lax_float_str(raw), expected, "input {raw:?}");
        }
    }

    #[test]
    fn bool_leaf_matches_pydantic_string_set() {
        for accepted in [
            "true", "false", "yes", "no", "on", "off", "t", "f", "y", "n", "1", "0", "TRUE",
            "FALSE", "Yes", "ON", "oFf", "tRuE",
        ] {
            assert!(parse_lax_bool_str(accepted).is_some(), "input {accepted:?}");
        }
        for rejected in [
            " true", "true ", "y ", "\ty", "2", "01", "00", "-1", "+1", "1.0", "0.0", "", "tru",
            "onward", "nope",
        ] {
            assert!(parse_lax_bool_str(rejected).is_none(), "input {rejected:?}");
        }
    }

    #[test]
    fn int_leaf_applies_the_i64_window_to_float_inputs() {
        let visitor_finish = |v: f64| int_from_f64(v);
        assert_eq!(visitor_finish(9e18), Some(9000000000000000000));
        assert_eq!(visitor_finish(-9e18), Some(-9000000000000000000));
        assert_eq!(visitor_finish(9.223_372_036_854_776e18), None); // 2^63
        assert_eq!(visitor_finish(1e19), None);
        assert_eq!(visitor_finish(1e300), None);
        assert_eq!(visitor_finish(0.5), None);
        assert_eq!(visitor_finish(f64::NAN), None);
    }

    #[test]
    fn opt_leaf_maps_null_to_none_and_plain_leaf_rejects_it() {
        #[derive(Deserialize)]
        struct Holder {
            #[serde(default, deserialize_with = "lax_opt_u32")]
            opt: Option<u32>,
            #[serde(default, deserialize_with = "lax_bool")]
            plain: bool,
        }
        let holder: Holder = serde_json::from_str(r#"{"opt": null}"#).unwrap();
        assert_eq!(holder.opt, None);
        assert!(!holder.plain);
        assert!(serde_json::from_str::<Holder>(r#"{"plain": null}"#).is_err());
        let holder: Holder = serde_json::from_str(r#"{"opt": "4", "plain": "yes"}"#).unwrap();
        assert_eq!(holder.opt, Some(4));
        assert!(holder.plain);
    }

    #[test]
    fn i64_leaf_keeps_sign_and_applies_the_i64_range() {
        #[derive(Deserialize)]
        struct Holder {
            #[serde(default, deserialize_with = "lax_opt_i64")]
            leaf: Option<i64>,
        }
        for (raw, expected) in [
            (r#"{"leaf": "-30"}"#, Some(-30)),
            (r#"{"leaf": "30.0"}"#, Some(30)),
            (r#"{"leaf": "1_0"}"#, Some(10)),
            (r#"{"leaf": true}"#, Some(1)),
            (r#"{"leaf": 30.0}"#, Some(30)),
            (r#"{"leaf": null}"#, None),
            (r#"{"leaf": "-9223372036854775808"}"#, Some(i64::MIN)),
        ] {
            let holder: Holder = serde_json::from_str(raw).expect(raw);
            assert_eq!(holder.leaf, expected, "input {raw}");
        }
        for rejected in [
            r#"{"leaf": "30.5"}"#,
            r#"{"leaf": "9223372036854775808"}"#, // past i64::MAX
            r#"{"leaf": "-9223372036854775809"}"#,
        ] {
            assert!(
                serde_json::from_str::<Holder>(rejected).is_err(),
                "input {rejected}"
            );
        }
    }

    #[test]
    fn value_readers_apply_the_same_visitors() {
        use serde_json::json;
        assert_eq!(bool_value(&json!("true")), Some(true));
        assert_eq!(bool_value(&json!("t")), Some(true));
        assert_eq!(bool_value(&json!(1)), Some(true));
        assert_eq!(bool_value(&json!(0.0)), Some(false));
        assert_eq!(bool_value(&json!(" true")), None); // bool strings never trim
        assert_eq!(bool_value(&json!(2)), None);
        assert_eq!(bool_value(&Value::Null), None);
        assert_eq!(i64_value(&json!("30")), Some(30));
        assert_eq!(i64_value(&json!("1_0")), Some(10));
        assert_eq!(i64_value(&json!(30.0)), Some(30));
        assert_eq!(i64_value(&json!(true)), Some(1));
        assert_eq!(i64_value(&json!(-5)), Some(-5));
        assert_eq!(i64_value(&json!("30.5")), None);
        assert_eq!(i64_value(&Value::Null), None);
    }
}
