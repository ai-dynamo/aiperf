// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Numeric admission adapted from RapidJSON's reader.h.
// Copyright (C) 2015 THL A29 Limited, a Tencent company, and Milo Yip.
// Redistribution terms and disclaimers are retained in ATTRIBUTIONS.md.

//! Arrow's lexical nonfinite admission, kept distinct from pandas numeric loads.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Literals = BTreeMap<String, &'static str>;

/// Substitute collision-free numeric lexemes so strict JSON framing retains
/// Arrow literals without prematurely applying pandas' different semantics.
pub(super) fn normalize(text: &str) -> (Cow<'_, str>, Literals) {
    if !text.contains("Inf") && !text.contains("NaN") {
        return (Cow::Borrowed(text), Literals::new());
    }
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut used = BTreeSet::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'"' {
            index += 1;
            while index < bytes.len() {
                match bytes[index] {
                    b'\\' => index = (index + 2).min(bytes.len()),
                    b'"' => {
                        index += 1;
                        break;
                    }
                    _ => index += 1,
                }
            }
        } else if bytes[index].is_ascii_whitespace()
            || matches!(bytes[index], b'{' | b'}' | b'[' | b']' | b',' | b':')
        {
            index += 1;
        } else {
            let start = index;
            while index < bytes.len()
                && !bytes[index].is_ascii_whitespace()
                && !matches!(bytes[index], b'{' | b'}' | b'[' | b']' | b',' | b':' | b'"')
            {
                index += 1;
            }
            let token = &text[start..index];
            used.insert(token.to_owned());
            let spelling = match token {
                "Inf" => Some("Inf"),
                "Infinity" => Some("Infinity"),
                "-Inf" => Some("-Inf"),
                "-Infinity" => Some("-Infinity"),
                "NaN" => Some("NaN"),
                "-NaN" => Some("-NaN"),
                _ => None,
            };
            if let Some(spelling) = spelling {
                spans.push((start, index, spelling));
            }
        }
    }
    if spans.is_empty() {
        return (Cow::Borrowed(text), Literals::new());
    }
    let mut literals = Literals::new();
    let mut replacements = BTreeMap::new();
    let mut result = String::with_capacity(text.len());
    let mut position = 0;
    for (start, end, spelling) in spans {
        let alias = replacements.entry(spelling).or_insert_with(|| {
            let mut alias = format!(
                "{}{}e999",
                if spelling.starts_with('-') { "-" } else { "" },
                if spelling.ends_with("NaN") { "0" } else { "1" },
            );
            while !used.insert(alias.clone()) {
                alias.push('0');
            }
            literals.insert(alias.clone(), spelling);
            alias
        });
        result.push_str(&text[position..start]);
        result.push_str(alias);
        position = end;
    }
    result.push_str(&text[position..]);
    (Cow::Owned(result), literals)
}

/// Match Arrow's shortest-double string cast, whose fixed-notation window is
/// [-6, 10), unlike Rust Display. String casts retain signed zero and lowercase
/// nonfinite spellings; this formatting does not change numeric storage.
pub(super) fn float_string(value: f64) -> Result<String, String> {
    if value.is_nan() {
        return Ok("nan".to_owned());
    }
    if !value.is_finite() || value == 0.0 {
        return Ok(value.to_string());
    }
    let scientific = format!("{value:e}");
    let (digits, exponent) = scientific
        .split_once('e')
        .ok_or("native shortest float is missing its exponent")?;
    let exponent = exponent
        .parse::<i32>()
        .map_err(|_| "native shortest float has an invalid exponent")?;
    if (-6..10).contains(&exponent) {
        Ok(value.to_string())
    } else {
        Ok(format!("{digits}e{exponent:+}"))
    }
}

pub(super) fn literal_value(spelling: &str) -> f64 {
    match spelling {
        "Inf" | "Infinity" => f64::INFINITY,
        "-Inf" | "-Infinity" => f64::NEG_INFINITY,
        "-NaN" => -f64::NAN,
        _ => f64::NAN,
    }
}

/// Numbers-as-strings still traverses RapidJSON's positive-exponent admission.
/// Fractional digits incorporated by its bounded significand extend that limit;
/// a floating-point parse alone would wrongly admit zero with an oversized exp.
pub(super) fn validate_number(text: &str) -> Result<(), String> {
    let value = text
        .parse::<f64>()
        .map_err(|_| "invalid Arrow numeric scalar".to_owned())?;
    if !value.is_finite() {
        return Err("Arrow numeric scalar exceeds double range".to_owned());
    }
    let Some((mantissa, exponent)) = text.split_once(['e', 'E']) else {
        return Ok(());
    };
    if exponent.starts_with('-') {
        return Ok(());
    }
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.strip_prefix('-').unwrap_or(mantissa);
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut fractional_digits = 0;
    if let Ok(mut magnitude) = integer.parse::<u64>()
        && (!negative || magnitude <= 1_u64 << 63)
    {
        let mut significant_digits = integer.len().saturating_sub(1);
        for digit in fraction.bytes() {
            if magnitude <= 9_007_199_254_740_991 {
                magnitude = magnitude * 10 + u64::from(digit - b'0');
            } else if significant_digits >= 17 {
                break;
            }
            fractional_digits += 1;
            significant_digits += usize::from(magnitude != 0);
        }
    }
    let max_exponent = 308_usize.saturating_add(fractional_digits);
    let mut value = 0_usize;
    for digit in exponent.strip_prefix('+').unwrap_or(exponent).bytes() {
        value = value
            .saturating_mul(10)
            .saturating_add(usize::from(digit - b'0'));
        if value > max_exponent {
            return Err("Arrow numeric exponent exceeds double range".to_owned());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_do_not_collide_with_authored_numbers_or_strings() {
        let (text, literals) = normalize(r#"[NaN,NaN,Infinity,Inf,-NaN,0e999,"NaN","1e999"]"#);
        let rows: Vec<&serde_json::value::RawValue> = serde_json::from_str(&text).unwrap();
        assert_eq!(rows[0].get(), rows[1].get());
        assert_ne!(rows[0].get(), "0e999");
        assert_ne!(rows[2].get(), rows[3].get());
        assert_eq!(literals[rows[0].get()], "NaN");
        assert_eq!(literals[rows[3].get()], "Inf");
        assert_eq!(rows[5].get(), "0e999");
        assert_eq!(rows[6].get(), r#""NaN""#);
        assert_eq!(rows[7].get(), r#""1e999""#);
    }

    #[test]
    fn raw_numeric_overflow_is_not_literal_admission() {
        for text in ["1e999", "0e999", "0e309", "1e309"] {
            assert!(validate_number(text).is_err(), "{text}");
        }
        for text in ["1e308", "0e308", "1e-999", "0e-999"] {
            assert!(validate_number(text).is_ok(), "{text}");
        }
    }
}
