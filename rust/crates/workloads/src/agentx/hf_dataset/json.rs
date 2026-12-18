// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lexical pandas JSON admission without an intervening numeric dump.

use std::borrow::Cow;

use serde_json::value::RawValue;

/// Apply one pandas numeric load/dump before Arrow observes an array row.
/// Ordered fields and lexical strings avoid a floating-point Value tree.
pub(super) fn dump_loaded(raw: &RawValue) -> Result<String, String> {
    match raw.get().as_bytes()[0] {
        b'{' => {
            let mut output = String::from("{");
            for (index, (field, value)) in
                super::fields::object_fields(raw)?.into_iter().enumerate()
            {
                if index != 0 {
                    output.push(',');
                }
                output.push_str(&serde_json::to_string(&field).map_err(|error| error.to_string())?);
                output.push(':');
                output.push_str(&dump_loaded(value)?);
            }
            output.push('}');
            Ok(output)
        }
        b'[' => {
            let values: Vec<&RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            let mut output = String::from("[");
            for (index, value) in values.into_iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                output.push_str(&dump_loaded(value)?);
            }
            output.push(']');
            Ok(output)
        }
        b'-' | b'0'..=b'9' => crate::agentx::hf_numeric::decode(raw.get())
            .map(crate::agentx::hf_numeric::encode)
            .map_err(|error| error.to_string()),
        _ => Ok(raw.get().to_owned()),
    }
}

fn validate(text: &str) -> Result<(), String> {
    let raw: &RawValue = serde_json::from_str(text).map_err(|error| error.to_string())?;
    super::schema::validate_ujson(raw)
}

/// Make accepted pandas numeric spellings structurally readable by serde.
/// Decimal digits remain lexical until the source plan performs its numeric load.
pub(super) fn normalize(text: &str) -> Result<Cow<'_, str>, String> {
    if let Ok(raw) = serde_json::from_str::<&RawValue>(text) {
        super::schema::validate_ujson(raw)?;
        return Ok(Cow::Borrowed(text));
    }
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    while index < bytes.len() {
        let start = index;
        match bytes[index] {
            b'"' => {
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
                output.push_str(&text[start..index]);
            }
            b'{' | b'}' | b'[' | b']' | b':' | b',' | b' ' | b'\t' | b'\r' | b'\n' => {
                output.push(char::from(bytes[index]));
                index += 1;
            }
            _ => {
                while index < bytes.len()
                    && !matches!(
                        bytes[index],
                        b'{' | b'}'
                            | b'['
                            | b']'
                            | b':'
                            | b','
                            | b' '
                            | b'\t'
                            | b'\r'
                            | b'\n'
                            | b'"'
                    )
                {
                    index += 1;
                }
                let token = &text[start..index];
                match token {
                    "true" | "false" | "null" => output.push_str(token),
                    "NaN" => output.push_str("null"),
                    "Infinity" => output.push_str("1e999"),
                    "-Infinity" => output.push_str("-1e999"),
                    _ => {
                        crate::agentx::hf_numeric::decode_encoded_number(token)
                            .map_err(|error| error.to_string())?;
                        let unsigned = token.strip_prefix('-').unwrap_or(token);
                        let (mantissa, exponent) = unsigned
                            .split_once(['e', 'E'])
                            .map_or((unsigned, None), |(mantissa, exponent)| {
                                (mantissa, Some(exponent))
                            });
                        let (integer, fraction) = mantissa
                            .split_once('.')
                            .map_or((mantissa, None), |(integer, fraction)| {
                                (integer, Some(fraction))
                            });
                        if token.starts_with('-') {
                            output.push('-');
                        }
                        let integer = integer.trim_start_matches('0');
                        output.push_str(if integer.is_empty() { "0" } else { integer });
                        if let Some(fraction) = fraction {
                            output.push('.');
                            output.push_str(if fraction.is_empty() { "0" } else { fraction });
                        }
                        if let Some(exponent) = exponent {
                            output.push('e');
                            output.push_str(exponent);
                            if matches!(exponent, "" | "+" | "-") {
                                output.push('0');
                            }
                        }
                    }
                }
            }
        }
    }
    validate(&output)?;
    Ok(Cow::Owned(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_numbers_retain_digits_without_a_dump() {
        let normalized = normalize(r#"{"t":1e,"x":[NaN,01,-.,-e+,Infinity,-Infinity],"long":0.123456789012345678,"s":"NaN 1e \" -.","utf8":"λ"}"#).unwrap();
        assert_eq!(
            normalized,
            r#"{"t":1e0,"x":[null,1,-0.0,-0e+0,1e999,-1e999],"long":0.123456789012345678,"s":"NaN 1e \" -.","utf8":"λ"}"#
        );
        assert!(matches!(
            normalize(r#"{"t":0.123456789012345678}"#).unwrap(),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn invalid_structure_and_numeric_suffixes_are_not_repaired() {
        for text in [
            r#"{"x":1efoo}"#,
            "[+1]",
            "[nan]",
            "[-NaN]",
            "[1,,2]",
            "[1,]",
            "{unquoted:1}",
            r#"{"x":"unterminated}"#,
            "[18446744073709551616]",
        ] {
            assert!(normalize(text).is_err(), "{text}");
        }
    }
}
