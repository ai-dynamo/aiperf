// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Structural HF casts without converting body integers or timing lexemes.

use std::borrow::Cow;

use serde::de::{MapAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::value::RawValue;

use super::schema::{Feature, FrozenFeatures, Part, Path};

/// A JSON object key that borrows the source document when the key needs no
/// unescaping and owns it when it does.
///
/// `serde`'s blanket `Deserialize for Cow<'de, str>` always yields `Cow::Owned`
/// (`serde/src/core/de/impls.rs:1990`), and the `#[serde(borrow)]` attribute
/// that selects the borrowed path only exists for derived fields. This manual
/// impl restores it: `serde_json`'s map-key deserializer reports an unescaped
/// key through `visit_borrowed_str` and an escaped one through `visit_str`
/// (`serde_json/src/de.rs:2216-2224`). The common unescaped key therefore still
/// costs no allocation, while a key written with an escape sequence — which
/// cannot be borrowed — deserializes into owned storage instead of failing.
#[derive(PartialEq, Eq)]
struct Key<'de>(Cow<'de, str>);

impl Key<'_> {
    fn as_str(&self) -> &str {
        self.0.as_ref()
    }
}

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Key<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                value: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(Key(Cow::Borrowed(value)))
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(Key(Cow::Owned(value.to_owned())))
            }

            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(Key(Cow::Owned(value)))
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// One object's entries in authored order, with a duplicate key collapsed to
/// its last value at the first position.
///
/// Keys borrow the source document. The projection walk visits every object of
/// every row, and most objects come back unchanged, so owning a `String` per
/// key would allocate once per key per row for a result that is then dropped.
struct Fields<'a>(Vec<(Key<'a>, &'a RawValue)>, bool);

impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldVisitor;
        impl<'de> Visitor<'de> for FieldVisitor {
            type Value = Fields<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = Vec::<(Key<'de>, &'de RawValue)>::new();
                let mut duplicates = false;
                while let Some((key, value)) = map.next_entry::<Key<'de>, &'de RawValue>()? {
                    // Objects here are small (a handful of keys), so a linear
                    // scan costs less than the map node and key copy it replaces.
                    match fields.iter_mut().find(|(existing, _)| *existing == key) {
                        Some(entry) => {
                            entry.1 = value;
                            duplicates = true;
                        }
                        None => fields.push((key, value)),
                    }
                }
                Ok(Fields(fields, duplicates))
            }
        }
        deserializer.deserialize_map(FieldVisitor)
    }
}

pub(super) fn object_fields(raw: &RawValue) -> Result<Vec<(String, &RawValue)>, String> {
    serde_json::from_str::<Fields<'_>>(raw.get())
        .map(|fields| {
            fields
                .0
                .into_iter()
                .map(|(key, value)| (key.as_str().to_owned(), value))
                .collect()
        })
        .map_err(|error| error.to_string())
}

pub(super) type FieldOrder = Vec<(Path, Vec<String>)>;

pub(super) fn field_order(rows: &[&RawValue]) -> Result<FieldOrder, String> {
    fn collect(rows: &[&RawValue], path: &mut Path, result: &mut FieldOrder) -> Result<(), String> {
        let rows = rows
            .iter()
            .copied()
            .filter(|raw| raw.get() != "null")
            .collect::<Vec<_>>();
        if rows.is_empty() {
            return Ok(());
        }
        if rows.iter().all(|raw| raw.get().starts_with('{')) {
            let objects = rows
                .iter()
                .map(|raw| object_fields(raw))
                .collect::<Result<Vec<_>, _>>()?;
            let mut keys = Vec::new();
            for fields in &objects {
                for (key, _) in fields {
                    if !keys.contains(key) {
                        keys.push(key.clone());
                    }
                }
            }
            result.push((path.clone(), keys.clone()));
            for key in keys {
                let children = objects
                    .iter()
                    .filter_map(|fields| {
                        fields
                            .iter()
                            .find(|(name, _)| name == &key)
                            .map(|(_, value)| *value)
                    })
                    .collect::<Vec<_>>();
                path.push(Part::Field(key));
                collect(&children, path, result)?;
                path.pop();
            }
        } else if rows.iter().all(|raw| raw.get().starts_with('[')) {
            let children = rows
                .iter()
                .map(|raw| {
                    serde_json::from_str::<Vec<&RawValue>>(raw.get())
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            path.push(Part::Item);
            collect(&children, path, result)?;
            path.pop();
        }
        Ok(())
    }
    let mut result = Vec::new();
    collect(rows, &mut Vec::new(), &mut result)?;
    Ok(result)
}

enum Value<'a> {
    Original(&'a RawValue),
    Patched(Box<RawValue>),
    Null,
}

impl Serialize for Value<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Original(raw) => raw.serialize(serializer),
            Self::Patched(raw) => raw.serialize(serializer),
            Self::Null => serializer.serialize_none(),
        }
    }
}

pub(super) struct QuotedJsonOrigin {
    pub path: Path,
    pub indices: Vec<usize>,
}

pub(super) struct Projected {
    pub document: Option<Box<RawValue>>,
    pub quoted_origins: Vec<QuotedJsonOrigin>,
}

struct Projector<'a, F> {
    frozen: &'a FrozenFeatures,
    cast: &'a F,
    indices: Vec<usize>,
    quoted_origins: Vec<QuotedJsonOrigin>,
}

pub(super) fn project(
    raw: &RawValue,
    target: Option<&Feature>,
    path: &mut Path,
    frozen: &FrozenFeatures,
    cast: &impl Fn(&RawValue, Option<&Feature>, &Path, bool) -> Result<Option<Box<RawValue>>, String>,
) -> Result<Projected, String> {
    let mut projector = Projector {
        frozen,
        cast,
        indices: Vec::new(),
        quoted_origins: Vec::new(),
    };
    let document = projector.project(raw, target, path, false)?;
    Ok(Projected {
        document,
        quoted_origins: projector.quoted_origins,
    })
}

impl<F> Projector<'_, F>
where
    F: Fn(&RawValue, Option<&Feature>, &Path, bool) -> Result<Option<Box<RawValue>>, String>,
{
    fn project(
        &mut self,
        raw: &RawValue,
        target: Option<&Feature>,
        path: &mut Path,
        quoted: bool,
    ) -> Result<Option<Box<RawValue>>, String> {
        let frozen = self.frozen;
        let cast = self.cast;
        if frozen.json_paths.contains(path) && raw.get().starts_with('"') {
            let text: String =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            if matches!(text.trim_start().as_bytes().first(), Some(b'{' | b'['))
                && let Ok(normalized) = super::json::normalize(&text)
            {
                let decoded: Box<RawValue> =
                    serde_json::from_str(&normalized).map_err(|error| error.to_string())?;
                self.quoted_origins.push(QuotedJsonOrigin {
                    path: path.clone(),
                    indices: self.indices.clone(),
                });
                let projected = self.project(&decoded, None, path, true)?;
                return Ok(Some(projected.unwrap_or(decoded)));
            }
        }
        // Json features recover the authored object's field set, not the Arrow
        // union of struct fields. Duplicate keys still use last-key-wins there.
        let target = if frozen.json_paths.contains(path) {
            None
        } else {
            target
        };
        match raw.get().as_bytes()[0] {
            b'{' => {
                let Fields(entries, duplicates) =
                    serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
                let mut values = Vec::<(Key<'_>, Value<'_>)>::new();
                let mut changed = duplicates;
                let fields = match target {
                    Some(Feature::Struct(fields)) => Some(fields),
                    _ => None,
                };
                for (key, value) in entries {
                    let child_target = fields.and_then(|fields| fields.get(key.as_str()));
                    path.push(Part::Field(key.as_str().to_owned()));
                    let child = self.project(value, child_target, path, quoted)?;
                    path.pop();
                    changed |= child.is_some();
                    values.push((key, child.map_or(Value::Original(value), Value::Patched)));
                }
                if let Some(fields) = fields {
                    for key in fields.keys() {
                        if !values
                            .iter()
                            .any(|(existing, _)| existing.as_str() == key.as_str())
                        {
                            values.push((Key(Cow::Borrowed(key.as_str())), Value::Null));
                            changed = true;
                        }
                    }
                }
                if !changed {
                    return Ok(None);
                }
                let mut output = Vec::new();
                let mut serializer = serde_json::Serializer::new(&mut output);
                let mut map = serializer
                    .serialize_map(Some(values.len()))
                    .map_err(|error| error.to_string())?;
                for (key, value) in values {
                    map.serialize_entry(key.as_str(), &value)
                        .map_err(|error| error.to_string())?;
                }
                SerializeMap::end(map).map_err(|error| error.to_string())?;
                serde_json::from_slice(&output)
                    .map(Some)
                    .map_err(|error| error.to_string())
            }
            b'[' => {
                let values: Vec<&RawValue> =
                    serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
                let target = match target {
                    Some(Feature::List(feature)) => Some(feature.as_ref()),
                    _ => None,
                };
                let mut changed = false;
                let mut projected = Vec::with_capacity(values.len());
                path.push(Part::Item);
                for (index, value) in values.into_iter().enumerate() {
                    self.indices.push(index);
                    let child = self.project(value, target, path, quoted)?;
                    self.indices.pop();
                    changed |= child.is_some();
                    projected.push(child.map_or(Value::Original(value), Value::Patched));
                }
                path.pop();
                if !changed {
                    return Ok(None);
                }
                let mut output = Vec::new();
                let mut serializer = serde_json::Serializer::new(&mut output);
                let mut sequence = serializer
                    .serialize_seq(Some(projected.len()))
                    .map_err(|error| error.to_string())?;
                for value in projected {
                    sequence
                        .serialize_element(&value)
                        .map_err(|error| error.to_string())?;
                }
                SerializeSeq::end(sequence).map_err(|error| error.to_string())?;
                serde_json::from_slice(&output)
                    .map(Some)
                    .map_err(|error| error.to_string())
            }
            _ => cast(raw, target, path, quoted),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn ordered_schema_identity_is_separate_from_feature_lookup() {
        let first: &RawValue =
            serde_json::from_str(r#"{"requests":[{"t":0,"type":"n"}],"id":"a"}"#).unwrap();
        let second: &RawValue =
            serde_json::from_str(r#"{"requests":[{"type":"n","t":0}],"id":"b"}"#).unwrap();
        assert_eq!(
            super::super::schema::arrow_shape(&[first]).unwrap(),
            super::super::schema::arrow_shape(&[second]).unwrap()
        );
        assert_ne!(
            field_order(&[first]).unwrap(),
            field_order(&[second]).unwrap()
        );
    }

    #[test]
    fn quoted_containers_retain_lexemes_and_indexed_origin() {
        let request = r#"{"t":0.123456789012345678,"type":"n"}"#;
        let encoded = serde_json::to_string(request).unwrap();
        let raw =
            RawValue::from_string(format!(r#"{{"requests":[{request},{encoded}]}}"#)).unwrap();
        let path = vec![Part::Field("requests".to_owned()), Part::Item];
        let frozen = FrozenFeatures {
            shape: Feature::Struct(BTreeMap::from([(
                "requests".to_owned(),
                Feature::List(Box::new(Feature::String)),
            )])),
            json_paths: vec![path.clone()],
        };
        let projected = project(
            &raw,
            Some(&frozen.shape),
            &mut Vec::new(),
            &frozen,
            &|_, _, _, _| Ok(None),
        )
        .unwrap();
        assert_eq!(projected.quoted_origins.len(), 1);
        assert_eq!(projected.quoted_origins[0].path, path);
        assert_eq!(projected.quoted_origins[0].indices, [1]);
        let document = projected.document.unwrap();
        let root: BTreeMap<String, Box<RawValue>> = serde_json::from_str(document.get()).unwrap();
        let requests: Vec<BTreeMap<String, Box<RawValue>>> =
            serde_json::from_str(root["requests"].get()).unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests {
            assert_eq!(request["t"].get(), "0.123456789012345678");
        }
    }

    #[test]
    fn fills_declared_nulls_and_collapses_duplicates_without_numeric_conversion() {
        let raw: Box<RawValue> = serde_json::from_str(
            r#"{"id":"first","id":"last","hash_ids":[18446744073709551617],"t":3.139}"#,
        )
        .unwrap();
        let frozen = FrozenFeatures {
            shape: Feature::Struct(BTreeMap::from([
                ("id".to_owned(), Feature::String),
                (
                    "hash_ids".to_owned(),
                    Feature::List(Box::new(Feature::Float)),
                ),
                ("t".to_owned(), Feature::Float),
                ("api_time".to_owned(), Feature::Float),
            ])),
            json_paths: Vec::new(),
        };
        let patched = project(
            &raw,
            Some(&frozen.shape),
            &mut Vec::new(),
            &frozen,
            &|_, _, _, _| Ok(None),
        )
        .unwrap()
        .document
        .unwrap();
        let fields: BTreeMap<String, Box<RawValue>> = serde_json::from_str(patched.get()).unwrap();
        assert_eq!(fields["id"].get(), "\"last\"");
        assert_eq!(fields["hash_ids"].get(), "[18446744073709551617]");
        assert_eq!(fields["t"].get(), "3.139");
        assert_eq!(fields["api_time"].get(), "null");
    }

    #[test]
    fn json_objects_keep_authored_field_sets_but_still_collapse_duplicates() {
        let raw: Box<RawValue> =
            serde_json::from_str(r#"{"requests":[{"t":0,"t":3.139,"type":"n"}]}"#).unwrap();
        let frozen = FrozenFeatures {
            shape: Feature::Struct(BTreeMap::from([(
                "requests".to_owned(),
                Feature::List(Box::new(Feature::String)),
            )])),
            json_paths: vec![vec![Part::Field("requests".to_owned()), Part::Item]],
        };
        let patched = project(
            &raw,
            Some(&frozen.shape),
            &mut Vec::new(),
            &frozen,
            &|_, _, _, _| Ok(None),
        )
        .unwrap()
        .document
        .unwrap();
        assert_eq!(patched.get(), r#"{"requests":[{"t":3.139,"type":"n"}]}"#);
        assert!(
            project(
                &patched,
                Some(&frozen.shape),
                &mut Vec::new(),
                &frozen,
                &|_, _, _, _| Ok(None)
            )
            .unwrap()
            .document
            .is_none()
        );
    }

    /// The allocation win is the point of borrowing keys, so pin which variant
    /// the deserializer actually selects: an unescaped key must borrow, and a
    /// key that needs unescaping must fall back to owned storage rather than
    /// failing the load.
    #[test]
    fn unescaped_keys_borrow_and_escaped_keys_fall_back_to_owned() {
        let Fields(borrowed, _) = serde_json::from_str::<Fields<'_>>(r#"{"id":1}"#).unwrap();
        let Key(borrowed_key) = &borrowed[0].0;
        assert!(matches!(borrowed_key, Cow::Borrowed(_)));
        assert_eq!(borrowed[0].0.as_str(), "id");

        let Fields(owned, _) = serde_json::from_str::<Fields<'_>>(r#"{"\u0069d":1}"#).unwrap();
        let Key(owned_key) = &owned[0].0;
        assert!(matches!(owned_key, Cow::Owned(_)));
        assert_eq!(owned[0].0.as_str(), "id");
    }

    /// A JSONL trace that writes `"id"` as `"\u0069d"` is the same document as
    /// the unescaped form. Field discovery and projection must agree on both.
    #[test]
    fn escaped_object_keys_load_and_project_like_unescaped_ones() {
        let escaped: Box<RawValue> = serde_json::from_str(r#"{"\u0069d":"a","t":1}"#).unwrap();
        let plain: Box<RawValue> = serde_json::from_str(r#"{"id":"a","t":1}"#).unwrap();

        assert_eq!(
            field_order(&[escaped.as_ref()]).unwrap(),
            field_order(&[plain.as_ref()]).unwrap()
        );
        assert_eq!(
            object_fields(escaped.as_ref())
                .unwrap()
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>(),
            object_fields(plain.as_ref())
                .unwrap()
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>()
        );

        // Declaring a field the input omits forces the projector to emit a
        // document, so both forms are compared as serialized output.
        let frozen = FrozenFeatures {
            shape: Feature::Struct(BTreeMap::from([
                ("id".to_owned(), Feature::String),
                ("t".to_owned(), Feature::Float),
                ("api_time".to_owned(), Feature::Float),
            ])),
            json_paths: Vec::new(),
        };
        let project_document = |raw: &RawValue| {
            project(
                raw,
                Some(&frozen.shape),
                &mut Vec::new(),
                &frozen,
                &|_, _, _, _| Ok(None),
            )
            .unwrap()
            .document
            .map(|document| document.get().to_owned())
        };
        let escaped_document = project_document(escaped.as_ref()).unwrap();
        assert_eq!(escaped_document, project_document(plain.as_ref()).unwrap());
        assert_eq!(escaped_document, r#"{"id":"a","t":1,"api_time":null}"#);
    }
}
