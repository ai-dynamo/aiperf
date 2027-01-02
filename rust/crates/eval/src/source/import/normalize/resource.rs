// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor integer-MiB coercion and legacy float/unit migration.

use crate::model::wire::import::HarborImportError;

pub(super) fn resolve_size_mb(
    authored: Option<&toml::Value>,
    legacy: Option<&toml::Value>,
    section: &str,
    name: &str,
) -> Result<Option<i64>, HarborImportError> {
    let field = format!("{section}.{name}");
    if let Some(text) = legacy.and_then(toml::Value::as_str) {
        let legacy = legacy_mb(text, &field)?;
        if let Some(authored) = authored {
            let matches = match authored {
                toml::Value::Integer(value) => *value == legacy,
                toml::Value::Float(value) => value.is_finite() && *value == legacy as f64,
                toml::Value::Boolean(value) => i64::from(*value) == legacy,
                _ => false,
            };
            if !matches {
                return Err(invalid(&field, "conflicts with the explicit MiB value"));
            }
        }
        return Ok(Some(legacy));
    }
    authored
        .map(|value| integer_mb(value, &format!("{field}_mb")))
        .transpose()
}

fn integer_mb(value: &toml::Value, field: &str) -> Result<i64, HarborImportError> {
    match value {
        toml::Value::Integer(value) => Ok(*value),
        toml::Value::Boolean(value) => Ok(i64::from(*value)),
        toml::Value::Float(value) if value.fract() == 0.0 => checked_integer(*value, field),
        toml::Value::String(value) => {
            let value = numeric_text(value.trim(), field)?;
            let whole = if let Some((whole, fraction)) = value.split_once('.') {
                if fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0') {
                    return Err(invalid(field, "must be an integer MiB value"));
                }
                whole
            } else {
                &value
            };
            whole
                .parse()
                .map_err(|_| invalid(field, "must be an integer MiB value"))
        }
        _ => Err(invalid(field, "must be an integer MiB value")),
    }
}

fn legacy_mb(text: &str, field: &str) -> Result<i64, HarborImportError> {
    let text = text.trim().to_ascii_uppercase();
    let (number, unit) = text
        .char_indices()
        .last()
        .map_or(("", ""), |(index, _)| text.split_at(index));
    let number = numeric_text(number.trim(), field)?;
    let number = number
        .parse::<f64>()
        .map_err(|_| invalid(field, "must be a size in G, M or K units"))?;
    let mb = match unit {
        "G" => number * 1024.0,
        "M" => number,
        "K" => number / 1024.0,
        _ => return Err(invalid(field, "must be a size in G, M or K units")),
    };
    checked_integer(mb.trunc(), field)
}

fn checked_integer(value: f64, field: &str) -> Result<i64, HarborImportError> {
    if !value.is_finite() || value < i64::MIN as f64 || value >= -(i64::MIN as f64) {
        return Err(invalid(field, "exceeds the finite integer MiB range"));
    }
    Ok(value as i64)
}

fn numeric_text(text: &str, field: &str) -> Result<String, HarborImportError> {
    let bytes = text.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'_'
            && (index == 0
                || index + 1 == bytes.len()
                || !bytes[index - 1].is_ascii_digit()
                || !bytes[index + 1].is_ascii_digit())
        {
            return Err(invalid(field, "contains an invalid numeric separator"));
        }
    }
    Ok(text.replace('_', ""))
}

fn invalid(field: &str, reason: &str) -> HarborImportError {
    HarborImportError::InvalidPackage(format!("{field} {reason}"))
}
