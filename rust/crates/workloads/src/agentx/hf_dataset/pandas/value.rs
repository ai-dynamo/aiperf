// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recovered row values with ordered maps and nonfinite scalar provenance.

use std::collections::BTreeMap;

use serde::ser::{Error, SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};
use serde_json::{Number, Value, value::RawValue};

use crate::agentx::hf_numeric;

pub(super) struct Row {
    pub value: Value,
    authored: Box<RawValue>,
    infinities: BTreeMap<String, bool>,
}

fn child_pointer(pointer: &str, key: &str) -> String {
    format!("{pointer}/{}", key.replace('~', "~0").replace('/', "~1"))
}

fn load(
    raw: &RawValue,
    pointer: &str,
    infinities: &mut BTreeMap<String, bool>,
) -> Result<Value, String> {
    Ok(match raw.get().as_bytes()[0] {
        b'{' => {
            let fields = super::super::fields::object_fields(raw)?;
            Value::Object(
                fields
                    .into_iter()
                    .map(|(key, value)| {
                        let value = load(value, &child_pointer(pointer, &key), infinities)?;
                        Ok((key, value))
                    })
                    .collect::<Result<_, String>>()?,
            )
        }
        b'[' => {
            let values: Vec<&RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            Value::Array(
                values
                    .into_iter()
                    .enumerate()
                    .map(|(index, raw)| {
                        load(raw, &child_pointer(pointer, &index.to_string()), infinities)
                    })
                    .collect::<Result<_, _>>()?,
            )
        }
        b'-' | b'0'..=b'9' => {
            match hf_numeric::decode(raw.get()).map_err(|error| error.to_string())? {
                hf_numeric::Number::Signed(value) => Value::Number(value.into()),
                hf_numeric::Number::Unsigned(value) => Value::Number(value.into()),
                hf_numeric::Number::Float(value) if value.is_nan() => Value::Null,
                hf_numeric::Number::Float(value) => {
                    let value = if value.is_infinite() {
                        infinities.insert(pointer.to_owned(), value.is_sign_negative());
                        // This finite stand-in participates only in dtype inference.
                        // Pointer provenance restores the original numeric infinity
                        // before admission; authored MAX values are never replaced.
                        f64::MAX.copysign(value)
                    } else {
                        value
                    };
                    Value::Number(Number::from_f64(value).ok_or("invalid recovered numeric value")?)
                }
                hf_numeric::Number::Null => Value::Null,
            }
        }
        _ => serde_json::from_str(raw.get()).map_err(|error| error.to_string())?,
    })
}

struct OrderedValue<'a> {
    value: &'a Value,
    authored: Option<&'a RawValue>,
    columns: Option<&'a [String]>,
    pointer: String,
    infinities: &'a BTreeMap<String, bool>,
}

impl Serialize for OrderedValue<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(negative) = self.infinities.get(&self.pointer) {
            let raw = RawValue::from_string(if *negative { "-1e999" } else { "1e999" }.to_owned())
                .map_err(S::Error::custom)?;
            return raw.serialize(serializer);
        }
        match self.value {
            Value::Object(values) => {
                let authored = self
                    .authored
                    .map(super::super::fields::object_fields)
                    .transpose()
                    .map_err(S::Error::custom)?
                    .unwrap_or_default();
                let mut keys = self.columns.map(<[String]>::to_vec).unwrap_or_else(|| {
                    authored
                        .iter()
                        .map(|(key, _)| key.clone())
                        .collect::<Vec<_>>()
                });
                for key in values.keys() {
                    if !keys.contains(key) {
                        keys.push(key.clone());
                    }
                }
                let mut map = serializer.serialize_map(Some(keys.len()))?;
                for key in &keys {
                    let value = values.get(key).unwrap_or(&Value::Null);
                    map.serialize_entry(
                        key,
                        &OrderedValue {
                            value,
                            authored: authored
                                .iter()
                                .find(|(name, _)| name == key)
                                .map(|(_, value)| *value),
                            columns: None,
                            pointer: child_pointer(&self.pointer, key),
                            infinities: self.infinities,
                        },
                    )?;
                }
                SerializeMap::end(map)
            }
            Value::Array(values) => {
                let authored = self
                    .authored
                    .map(|raw| serde_json::from_str::<Vec<&RawValue>>(raw.get()))
                    .transpose()
                    .map_err(S::Error::custom)?
                    .unwrap_or_default();
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for (index, value) in values.iter().enumerate() {
                    sequence.serialize_element(&OrderedValue {
                        value,
                        authored: authored.get(index).copied(),
                        columns: None,
                        pointer: child_pointer(&self.pointer, &index.to_string()),
                        infinities: self.infinities,
                    })?;
                }
                SerializeSeq::end(sequence)
            }
            value => value.serialize(serializer),
        }
    }
}

impl Row {
    pub(super) fn load(authored: Box<RawValue>) -> Result<Self, String> {
        let mut infinities = BTreeMap::new();
        let value = load(&authored, "", &mut infinities)?;
        Ok(Self {
            value,
            authored,
            infinities,
        })
    }

    pub(super) fn into_raw(self, columns: &[String]) -> Result<Box<RawValue>, String> {
        serde_json::value::to_raw_value(&OrderedValue {
            value: &self.value,
            authored: Some(&self.authored),
            columns: Some(columns),
            pointer: String::new(),
            infinities: &self.infinities,
        })
        .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infinity_provenance_preserves_order_strings_and_finite_neighbors() {
        let raw = RawValue::from_string(
            r#"{"z":[1e999,1.7976931348623157e308],"a":{"x/~":-1e999},"s":"1e999"}"#.to_owned(),
        )
        .unwrap();
        let row = Row::load(raw).unwrap();
        let raw = row
            .into_raw(&["z".to_owned(), "a".to_owned(), "s".to_owned()])
            .unwrap();
        let fields = super::super::super::fields::object_fields(&raw).unwrap();
        assert_eq!(
            fields
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>(),
            ["z", "a", "s"]
        );
        let values: Vec<&RawValue> = serde_json::from_str(fields[0].1.get()).unwrap();
        assert_eq!(values[0].get(), "1e999");
        assert!(values[1].get().parse::<f64>().unwrap().is_finite());
        let object: BTreeMap<String, &RawValue> = serde_json::from_str(fields[1].1.get()).unwrap();
        assert_eq!(object["x/~"].get(), "-1e999");
        assert_eq!(fields[2].1.get(), r#""1e999""#);
    }
}
