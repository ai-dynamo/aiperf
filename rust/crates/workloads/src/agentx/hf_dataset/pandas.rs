// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! File-scoped pandas recovery after the physical Arrow reader fails.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Number, Value, value::RawValue};

use serde::Serializer as _;
use serde::ser::SerializeMap;

mod value;

fn raw_record(fields: &[(String, Box<RawValue>)]) -> Result<Box<RawValue>, String> {
    let mut output = Vec::new();
    let mut serializer = serde_json::Serializer::new(&mut output);
    let mut map = serializer
        .serialize_map(Some(fields.len()))
        .map_err(|error| error.to_string())?;
    for (key, value) in fields {
        map.serialize_entry(key, value)
            .map_err(|error| error.to_string())?;
    }
    SerializeMap::end(map).map_err(|error| error.to_string())?;
    serde_json::from_slice(&output).map_err(|error| error.to_string())
}

fn rows(raw: &RawValue) -> Result<Vec<Box<RawValue>>, String> {
    match raw.get().as_bytes()[0] {
        b'[' => {
            let values: Vec<&RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            Ok(values.into_iter().map(RawValue::to_owned).collect())
        }
        b'{' => {
            // Keep authored column/index order when aligning dictionary columns.
            let fields = super::fields::object_fields(raw)?;
            let mut index = Vec::new();
            let mut array_length = None;
            let mut has_dictionary = false;
            for (_, value) in &fields {
                match value.get().as_bytes()[0] {
                    b'[' => {
                        let values: Vec<&RawValue> =
                            serde_json::from_str(value.get()).map_err(|error| error.to_string())?;
                        if array_length.is_some_and(|length| length != values.len()) {
                            return Err("pandas columns have unequal array lengths".to_owned());
                        }
                        array_length = Some(values.len());
                    }
                    b'{' => {
                        has_dictionary = true;
                        for (key, _) in super::fields::object_fields(value)? {
                            if !index.contains(&key) {
                                index.push(key);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if has_dictionary && array_length.is_some() {
                return Err("pandas cannot mix dictionary and array columns".to_owned());
            }
            let count = if has_dictionary {
                index.len()
            } else {
                array_length.ok_or("pandas all-scalar object requires an index")?
            };
            let mut rows = vec![Vec::new(); count];
            for (key, value) in fields {
                let column = match value.get().as_bytes()[0] {
                    b'[' => {
                        let values: Vec<&RawValue> =
                            serde_json::from_str(value.get()).map_err(|error| error.to_string())?;
                        values
                            .into_iter()
                            .map(RawValue::to_owned)
                            .collect::<Vec<_>>()
                    }
                    b'{' => {
                        let fields: BTreeMap<String, &RawValue> =
                            serde_json::from_str(value.get()).map_err(|error| error.to_string())?;
                        index
                            .iter()
                            .map(|key| {
                                fields.get(key).map_or_else(
                                    || RawValue::from_string("null".to_owned()),
                                    |value| Ok((*value).to_owned()),
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|error| error.to_string())?
                    }
                    _ => vec![value.to_owned(); count],
                };
                for (row, value) in rows.iter_mut().zip(column) {
                    row.push((key.clone(), value));
                }
            }
            rows.iter().map(|row| raw_record(row)).collect()
        }
        _ => Err("pandas recovery expects an object or record array".to_owned()),
    }
}

fn primitive_column(values: &mut [&mut Value]) -> Result<(), String> {
    let numbers = values
        .iter()
        .filter_map(|value| value.as_number())
        .collect::<Vec<_>>();
    if numbers.is_empty()
        || values
            .iter()
            .any(|value| !value.is_null() && !value.is_number())
    {
        return Ok(());
    }
    let has_null = values.iter().any(|value| value.is_null());
    let has_float = numbers.iter().any(|number| number.is_f64());
    let has_unsigned = numbers
        .iter()
        .any(|number| number.as_u64().is_some_and(|value| value > i64::MAX as u64));
    if !has_float && !has_null {
        return Ok(());
    }
    // pandas first constructs a floating primitive column when nullable signed
    // integers or mixed numeric storage require it, then trials integer dtype.
    let can_integer = !(has_unsigned && has_null)
        && numbers.iter().all(|number| {
            number.as_f64().is_some_and(|value| {
                value.fract() == 0.0 && value >= i64::MIN as f64 && value < -(i64::MIN as f64)
            })
        });
    for value in values {
        if let Some(number) = value.as_number() {
            let number = number.as_f64();
            if let Some(number) = number {
                **value = if can_integer {
                    Value::Number((number as i64).into())
                } else {
                    Value::Number(
                        Number::from_f64(number).ok_or("non-finite pandas primitive column")?,
                    )
                };
            }
        }
    }
    Ok(())
}

fn validate_column(values: &[&Value], nested: bool) -> Result<(), String> {
    let values = values
        .iter()
        .copied()
        .filter(|value| !value.is_null())
        .collect::<Vec<_>>();
    let Some(first) = values.first() else {
        return Ok(());
    };
    if values.iter().all(|value| value.is_number()) {
        let has_float = values
            .iter()
            .any(|value| value.as_number().is_some_and(Number::is_f64));
        for value in values {
            if nested && value.as_u64().is_some_and(|value| value > i64::MAX as u64) {
                return Err("pandas nested integer exceeds Arrow int64".to_owned());
            }
            if nested
                && has_float
                && !value.as_number().is_some_and(Number::is_f64)
                && (value.as_i64().is_some_and(|value| {
                    !(-9_007_199_254_740_992..=9_007_199_254_740_992).contains(&value)
                }) || value
                    .as_u64()
                    .is_some_and(|value| value > 9_007_199_254_740_992))
            {
                return Err(
                    "pandas nested integer-to-float cast exceeds Arrow's exact integer range"
                        .to_owned(),
                );
            }
        }
        return Ok(());
    }
    if first.is_object() && values.iter().all(|value| value.is_object()) {
        let keys = values
            .iter()
            .flat_map(|value| {
                value
                    .as_object()
                    .into_iter()
                    .flat_map(|object| object.keys())
            })
            .collect::<BTreeSet<_>>();
        for key in keys {
            let children = values
                .iter()
                .filter_map(|value| value.get(key))
                .collect::<Vec<_>>();
            validate_column(&children, true)?;
        }
        return Ok(());
    }
    if first.is_array() && values.iter().all(|value| value.is_array()) {
        let children = values
            .iter()
            .flat_map(|value| value.as_array().into_iter().flatten())
            .collect::<Vec<_>>();
        return validate_column(&children, true);
    }
    if values.iter().all(|value| {
        (first.is_string() && value.is_string()) || (first.is_boolean() && value.is_boolean())
    }) {
        return Ok(());
    }
    Err("pandas recovery cannot convert mixed column types to Arrow".to_owned())
}

pub(super) fn recover(bytes: &[u8]) -> Result<Vec<Box<RawValue>>, String> {
    let text = std::str::from_utf8(bytes).map_err(|error| error.to_string())?;
    let normalized = super::json::normalize(text)?;
    let raw: &RawValue = serde_json::from_str(&normalized).map_err(|error| error.to_string())?;
    let authored = rows(raw)?;
    let mut keys = Vec::new();
    for row in &authored {
        for (key, _) in super::fields::object_fields(row)? {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    let mut rows = authored
        .into_iter()
        .map(value::Row::load)
        .collect::<Result<Vec<_>, _>>()?;
    for key in &keys {
        for row in &mut rows {
            if let Some(object) = row.value.as_object_mut() {
                object.entry(key.clone()).or_insert(Value::Null);
            }
        }
        let mut values = rows
            .iter_mut()
            .filter_map(|row| row.value.get_mut(key))
            .collect::<Vec<_>>();
        primitive_column(&mut values)?;
        let values = values.iter().map(|value| &**value).collect::<Vec<_>>();
        validate_column(&values, false)?;
    }
    rows.into_iter().map(|row| row.into_raw(&keys)).collect()
}
