// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The lossless Config-v2 authoring document tree.
//!
//! `ConfigYamlValue` is the normalized authoring document: YAML (or JSON flow)
//! source parses into it with exact wide-integer lexemes held as
//! [`ConfigYamlValue::WideInteger`] (serde_yaml's scalar parser visits
//! u128/i128 before falling back to f64), and every funnel, emission, and
//! typed-decode surface consumes the tree so recorded dataset identifiers
//! wider than the 64-bit JSON number domain survive authoring end to end.
//!
//! Invariants the rest of the crate relies on:
//!
//! - `Json` holds scalars only (`null`/bool/number/string); sequences and
//!   mappings are always the dedicated variants, so ordering and exact
//!   integer lexemes are never funneled through `serde_json::Value`.
//! - After [`ConfigYamlValue::normalize`], `WideInteger` nodes exist only
//!   below `benchmark.dataset.records` / `benchmark.datasets[N].records`
//!   (optionally `spec`-prefixed); every other wide integer is rejected with
//!   the documented wording, and `sweep.seed` is stringified.
//! - [`TreeDeserializer`] reports type mismatches with `serde_json`'s own
//!   `invalid_type` vocabulary (`Error = serde_json::Error`), so decode
//!   diagnostics use that vocabulary for scalar and structural shapes. A struct
//!   authored as a sequence is rejected rather than decoded positionally.
//! - Typed scalar decodes are pydantic-LAX, not serde-strict: the oracle
//!   validates every Config-v2 authoring leaf with pydantic v2's default lax
//!   mode (no `strict=True`), so
//!   the tree's `deserialize_bool`/`deserialize_f*`/`deserialize_i*`/
//!   `deserialize_u*` coerce exactly the inputs pydantic-core 2.46.4's lax
//!   rules accept (`input/shared.rs`, `input/input_python.rs`): integers from
//!   integral floats, numeric strings, and bools; floats from ints, numeric
//!   strings, and bools; bools from 0/1, 0.0/1.0, and the pydantic string
//!   set. Inputs lax rejects keep the byte-identical strict `invalid_type`
//!   diagnostic they had before. Strings stay strict (pydantic lax never
//!   coerces another kind to `str`).

use anyhow::{Context, Result, ensure};
use serde::de::{self, DeserializeOwned};
use serde::{Deserialize, Deserializer as _, Serialize, Serializer};
use std::borrow::Cow;

/// The raw-value handshake token (`"$serde_json::private::RawValue"`). Pinned
/// by text because serde_json's `raw` module is private (`lib.rs` declares
/// `mod raw;`) and only re-exports `RawValue`/`to_raw_value` through
/// `serde_json::value` — the constant itself is not importable. It has been
/// stable since the `raw_value` feature landed (serde_json 1.0.x).
const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";
use serde_json::Value;

/// One node of the lossless Config-v2 authoring document.
#[derive(Clone, Debug)]
pub enum ConfigYamlValue {
    /// A scalar in the 64-bit JSON value domain.
    Json(Value),
    /// An authored sequence, in authored order.
    Sequence(Vec<ConfigYamlValue>),
    /// An authored mapping, in authored order (post-normalize: sorted, except
    /// records subtrees which keep authored order).
    Mapping(Vec<(String, ConfigYamlValue)>),
    /// An integer literal outside the 64-bit JSON value domain, kept as its
    /// exact decimal lexeme (produced by serde_yaml's u128/i128 visits).
    WideInteger(String),
}

impl Default for ConfigYamlValue {
    fn default() -> Self {
        Self::Json(Value::Null)
    }
}

impl<'de> Deserialize<'de> for ConfigYamlValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ConfigYamlValueVisitor;

        impl<'de> serde::de::Visitor<'de> for ConfigYamlValueVisitor {
            type Value = ConfigYamlValue;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Config-v2 YAML value")
            }

            fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::Bool(value)))
            }

            fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::from(value)))
            }

            fn visit_i128<E>(self, value: i128) -> std::result::Result<Self::Value, E> {
                Ok(match i64::try_from(value) {
                    Ok(value) => ConfigYamlValue::Json(Value::from(value)),
                    Err(_) => ConfigYamlValue::WideInteger(value.to_string()),
                })
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::from(value)))
            }

            fn visit_u128<E>(self, value: u128) -> std::result::Result<Self::Value, E> {
                Ok(match u64::try_from(value) {
                    Ok(value) => ConfigYamlValue::Json(Value::from(value)),
                    Err(_) => ConfigYamlValue::WideInteger(value.to_string()),
                })
            }

            fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::Number::from_f64(value)
                    .map(Value::Number)
                    .map(ConfigYamlValue::Json)
                    .ok_or_else(|| E::custom("Config-v2 numbers must be finite"))
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::String(value.to_owned())))
            }

            fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::String(value)))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::Null))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(ConfigYamlValue::Json(Value::Null))
            }

            fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element()? {
                    values.push(value);
                }
                Ok(ConfigYamlValue::Sequence(values))
            }

            fn visit_map<A>(self, mut mapping: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut values = Vec::new();
                let mut keys = std::collections::BTreeSet::new();
                while let Some((key, value)) = mapping.next_entry::<String, ConfigYamlValue>()? {
                    if !keys.insert(key.clone()) {
                        return Err(serde::de::Error::custom("duplicate mapping key"));
                    }
                    values.push((key, value));
                }
                Ok(ConfigYamlValue::Mapping(values))
            }
        }

        deserializer.deserialize_any(ConfigYamlValueVisitor)
    }
}

/// Whether `path` (a normalized document path, optionally `spec`-prefixed for
/// CR-shaped documents) lies within a dataset `records` subtree. Records
/// mappings keep authored key order and exact integer lexemes; control maps
/// stay lexical (sweep axis order sets variation seeds).
pub(crate) fn is_dataset_records_path(path: &[String]) -> bool {
    let record_path = if path.first().is_some_and(|key| key == "spec") {
        &path[1..]
    } else {
        path
    };
    match record_path {
        [benchmark, dataset, records, ..] if dataset == "dataset" => {
            benchmark == "benchmark" && records == "records"
        }
        [benchmark, datasets, index, records, ..] => {
            benchmark == "benchmark"
                && datasets == "datasets"
                && index.parse::<usize>().is_ok()
                && records == "records"
        }
        _ => false,
    }
}

impl ConfigYamlValue {
    /// Normalize map ordering and `sweep.seed` stringification, rejecting wide
    /// integers outside records subtrees. The normalized document stays a tree
    /// so records integers keep every authored digit.
    pub fn normalize(self, path: &mut Vec<String>) -> Result<ConfigYamlValue> {
        match self {
            Self::Json(value) => Ok(Self::Json(value)),
            Self::Sequence(values) => values
                .into_iter()
                .enumerate()
                .map(|(index, value)| {
                    path.push(index.to_string());
                    let value = value.normalize(path);
                    path.pop();
                    value
                })
                .collect::<Result<Vec<_>>>()
                .map(Self::Sequence),
            Self::Mapping(mut values) => {
                // Record data retains authored order in bare configs and CR
                // specs; control maps stay lexical.
                if !is_dataset_records_path(path) {
                    values.sort_by(|(left, _), (right, _)| left.cmp(right));
                }
                values
                    .into_iter()
                    .map(|(key, value)| {
                        path.push(key.clone());
                        let value = value.normalize(path);
                        path.pop();
                        value.map(|value| (key, value))
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Self::Mapping)
            }
            Self::WideInteger(value) => {
                if is_dataset_records_path(path) {
                    return Ok(Self::WideInteger(value));
                }
                ensure!(
                    path.len() >= 2
                        && path[path.len() - 2] == "sweep"
                        && path[path.len() - 1] == "seed",
                    "Config-v2 integer at {} exceeds the 64-bit JSON value domain",
                    path.join(".")
                );
                Ok(Self::Json(Value::String(value)))
            }
        }
    }

    /// Mapping member lookup.
    pub fn get(&self, key: &str) -> Option<&ConfigYamlValue> {
        match self {
            Self::Mapping(values) => values.iter().find(|(name, _)| name == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Mutable mapping member lookup.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut ConfigYamlValue> {
        match self {
            Self::Mapping(values) => values
                .iter_mut()
                .find(|(name, _)| name == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    /// JSON-pointer descent (`/a/b/0`), mirroring `serde_json::Value::pointer`.
    pub fn pointer(&self, pointer: &str) -> Option<&ConfigYamlValue> {
        if pointer.is_empty() {
            return Some(self);
        }
        if !pointer.starts_with('/') {
            return None;
        }
        let mut current = self;
        for segment in pointer[1..].split('/') {
            let segment = decode_pointer_segment(segment);
            current = match current {
                Self::Mapping(values) => values
                    .iter()
                    .find(|(name, _)| name.as_str() == segment.as_ref())
                    .map(|(_, v)| v)?,
                Self::Sequence(values) => values.get(segment.parse::<usize>().ok()?)?,
                _ => return None,
            };
        }
        Some(current)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Json(Value::String(value)) => Some(value),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Json(Value::Bool(value)) => Some(*value),
            _ => None,
        }
    }

    pub fn as_sequence(&self) -> Option<&[ConfigYamlValue]> {
        match self {
            Self::Sequence(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_sequence_mut(&mut self) -> Option<&mut Vec<ConfigYamlValue>> {
        match self {
            Self::Sequence(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_mapping(&self) -> Option<&[(String, ConfigYamlValue)]> {
        match self {
            Self::Mapping(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_mapping_mut(&mut self) -> Option<&mut Vec<(String, ConfigYamlValue)>> {
        match self {
            Self::Mapping(values) => Some(values),
            _ => None,
        }
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Self::Mapping(_))
    }

    pub fn is_string(&self) -> bool {
        matches!(self, Self::Json(Value::String(_)))
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Json(Value::Null))
    }

    /// Insert or replace a mapping member. No-op on non-mapping nodes,
    /// mirroring the guarded call sites (they only mutate known mappings).
    pub fn mapping_insert(&mut self, key: String, value: ConfigYamlValue) {
        if let Self::Mapping(values) = self {
            match values.iter_mut().find(|(name, _)| *name == key) {
                Some((_, existing)) => *existing = value,
                None => values.push((key, value)),
            }
        }
    }

    /// Remove a mapping member, returning it when present.
    pub fn mapping_remove(&mut self, key: &str) -> Option<ConfigYamlValue> {
        match self {
            Self::Mapping(values) => values
                .iter()
                .position(|(name, _)| name == key)
                .map(|position| values.remove(position).1),
            _ => None,
        }
    }

    /// Find-or-insert a mapping member.
    pub fn mapping_get_or_insert(
        &mut self,
        key: &str,
        default: ConfigYamlValue,
    ) -> Option<&mut ConfigYamlValue> {
        match self {
            Self::Mapping(values) => {
                let position = match values.iter().position(|(name, _)| name == key) {
                    Some(position) => position,
                    None => {
                        values.push((key.to_owned(), default));
                        values.len() - 1
                    }
                };
                Some(&mut values[position].1)
            }
            _ => None,
        }
    }

    /// Convert a plain 64-bit-domain `serde_json::Value` into a tree (deep;
    /// infallible — `Value` cannot hold a wide integer).
    pub fn from_plain_value(value: Value) -> ConfigYamlValue {
        match value {
            Value::Array(values) => {
                Self::Sequence(values.into_iter().map(Self::from_plain_value).collect())
            }
            Value::Object(values) => Self::Mapping(
                values
                    .into_iter()
                    .map(|(key, value)| (key, Self::from_plain_value(value)))
                    .collect(),
            ),
            scalar => Self::Json(scalar),
        }
    }

    /// The records-confined observation view for input-config provenance ONLY
    /// (`crate::resolve::options::input_config_provenance::yaml_fields` / `config_datasets`).
    /// Post-normalize, every `WideInteger` lies strictly below a dataset
    /// `records` owner; those leaves are substituted with their exact decimal
    /// STRING so the provenance path-set/shape readers — which never inspect
    /// scalar payloads below a `.records` owner path — observe identical
    /// structure without the authored digits becoming config data. A wide
    /// integer anywhere else refuses: the view is never a fallback for
    /// undecodable or invalid data.
    ///
    /// The view is NOT a lossless or plain config value and has no other
    /// consumer: it must not feed typed lowering, template rendering, sweep
    /// selection, show-env resolved values, request serialization, expand
    /// output, fingerprints, or artifacts. The authoritative tree remains the
    /// sole source of config/request/artifact values — no authored identifier
    /// is quoted or rounded there.
    pub fn provenance_observation_value(&self) -> Result<Value> {
        self.provenance_view(&mut Vec::new())
    }

    fn provenance_view(&self, path: &mut Vec<String>) -> Result<Value> {
        match self {
            Self::Json(value) => Ok(value.clone()),
            Self::Sequence(values) => values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    path.push(index.to_string());
                    let value = value.provenance_view(path);
                    path.pop();
                    value
                })
                .collect::<Result<Vec<_>>>()
                .map(Value::Array),
            Self::Mapping(values) => values
                .iter()
                .map(|(key, value)| {
                    path.push(key.clone());
                    let value = value.provenance_view(path);
                    path.pop();
                    value.map(|value| (key.clone(), value))
                })
                .collect::<Result<serde_json::Map<_, _>>>()
                .map(Value::Object),
            Self::WideInteger(lexeme) => {
                ensure!(
                    is_dataset_records_path(path),
                    "Config-v2 integer at {} exceeds the 64-bit JSON value domain",
                    path.join(".")
                );
                Ok(Value::String(lexeme.clone()))
            }
        }
    }

    /// Convert the subtree to a plain `serde_json::Value`. Fails closed on a
    /// `WideInteger`: post-normalize those exist only below records subtrees,
    /// which must be carried as exact text instead of re-encoded through the
    /// 64-bit-domain `Value` (they round there). Callers apply this only to
    /// records-free subtrees (a documented invariant of the sweep sections).
    pub fn to_plain_value(&self) -> Result<Value> {
        match self {
            Self::Json(value) => Ok(value.clone()),
            Self::Sequence(values) => values
                .iter()
                .map(Self::to_plain_value)
                .collect::<Result<Vec<_>>>()
                .map(Value::Array),
            Self::Mapping(values) => values
                .iter()
                .map(|(key, value)| Ok((key.clone(), value.to_plain_value()?)))
                .collect::<Result<serde_json::Map<_, _>>>()
                .map(Value::Object),
            Self::WideInteger(_) => Err(anyhow::anyhow!(
                "Config-v2 wide integer cannot convert to the 64-bit JSON value domain"
            )),
        }
    }

    /// Whether the subtree contains any integer that does not fit the SIGNED
    /// 64-bit domain — the boundary the Kubernetes typed/unstructured envelope
    /// applies (k8s apimachinery decodes integers via i64, then f64, never
    /// u64). This covers a `WideInteger` (out of 64-bit entirely) AND an
    /// unsigned 64-bit value above i64::MAX, both of which narrow there. The
    /// client-side `serde_json::Value` holds u64 exactly; the narrowing is
    /// downstream at the apiserver's unstructured decode.
    pub fn contains_int_beyond_i64(&self) -> bool {
        match self {
            Self::WideInteger(_) => true,
            Self::Json(Value::Number(number)) => {
                number.as_u64().is_some_and(|value| value > i64::MAX as u64)
            }
            Self::Sequence(values) => values.iter().any(Self::contains_int_beyond_i64),
            Self::Mapping(entries) => entries
                .iter()
                .any(|(_, value)| value.contains_int_beyond_i64()),
            Self::Json(_) => false,
        }
    }

    /// Write the subtree as exact JSON text: scalars via `serde_json`'s own
    /// escaping, `WideInteger` as its bare decimal lexeme, mappings in tree
    /// order. Infallible (a `String` writer cannot fail).
    pub fn to_json_text(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Json(value) => {
                // `Value`'s `Display` is its compact JSON serialization.
                out.push_str(&value.to_string());
            }
            Self::Sequence(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    value.write_json(out);
                }
                out.push(']');
            }
            Self::Mapping(values) => {
                out.push('{');
                for (index, (key, value)) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_string_literal(key));
                    out.push(':');
                    value.write_json(out);
                }
                out.push('}');
            }
            Self::WideInteger(lexeme) => out.push_str(lexeme),
        }
    }
}

impl ConfigYamlValue {
    /// Pretty exact JSON text (2-space indent, `": "` after keys — the same
    /// shape `serde_json::to_string_pretty` writes, but `WideInteger` lexemes
    /// stay exact instead of erroring without `arbitrary_precision`).
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json_pretty(&mut out, 0);
        out
    }

    fn write_json_pretty(&self, out: &mut String, indent: usize) {
        let pad = "  ".repeat(indent);
        let child_pad = "  ".repeat(indent + 1);
        match self {
            Self::Json(_) | Self::WideInteger(_) => self.write_json(out),
            Self::Sequence(values) if values.is_empty() => out.push_str("[]"),
            Self::Sequence(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    out.push_str(&child_pad);
                    value.write_json_pretty(out, indent + 1);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push(']');
            }
            Self::Mapping(values) if values.is_empty() => out.push_str("{}"),
            Self::Mapping(values) => {
                out.push('{');
                for (index, (key, value)) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    out.push_str(&child_pad);
                    out.push_str(&json_string_literal(key));
                    out.push_str(": ");
                    value.write_json_pretty(out, indent + 1);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push('}');
            }
        }
    }
}

/// Compact exact JSON text (the same bytes `to_json_text` writes).
impl std::fmt::Display for ConfigYamlValue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.to_json_text())
    }
}

impl std::ops::Index<&str> for ConfigYamlValue {
    type Output = ConfigYamlValue;

    fn index(&self, index: &str) -> &ConfigYamlValue {
        static NULL: ConfigYamlValue = ConfigYamlValue::Json(Value::Null);
        self.get(index).unwrap_or(&NULL)
    }
}

impl std::ops::Index<usize> for ConfigYamlValue {
    type Output = ConfigYamlValue;

    fn index(&self, index: usize) -> &ConfigYamlValue {
        static NULL: ConfigYamlValue = ConfigYamlValue::Json(Value::Null);
        match self {
            Self::Sequence(values) => values.get(index).unwrap_or(&NULL),
            _ => &NULL,
        }
    }
}

impl PartialEq for ConfigYamlValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Json(left), Self::Json(right)) => left == right,
            (Self::Sequence(left), Self::Sequence(right)) => left == right,
            (Self::Mapping(left), Self::Mapping(right)) => left == right,
            (Self::WideInteger(left), Self::WideInteger(right)) => left == right,
            _ => false,
        }
    }
}

impl PartialEq<Value> for ConfigYamlValue {
    fn eq(&self, other: &Value) -> bool {
        match self {
            Self::Json(value) => value == other,
            _ => false,
        }
    }
}

macro_rules! impl_partial_eq_scalar {
    ($($t:ty),* $(,)?) => {$(
        impl PartialEq<$t> for ConfigYamlValue {
            fn eq(&self, other: &$t) -> bool {
                match self {
                    Self::Json(value) => value == other,
                    _ => false,
                }
            }
        }
        impl PartialEq<ConfigYamlValue> for $t {
            fn eq(&self, other: &ConfigYamlValue) -> bool {
                other == self
            }
        }
    )*};
}

impl_partial_eq_scalar! { bool, String, &str }
impl_partial_eq_scalar! { i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f64 }

/// A string as its quoted, escaped JSON literal.
fn json_string_literal(text: &str) -> String {
    Value::String(text.to_owned()).to_string()
}

impl std::ops::IndexMut<&str> for ConfigYamlValue {
    #[expect(
        clippy::panic,
        clippy::unreachable,
        reason = "`IndexMut` contract: indexing a non-mapping value panics, like `serde_json::Value`"
    )]
    fn index_mut(&mut self, index: &str) -> &mut ConfigYamlValue {
        if matches!(self, Self::Json(Value::Null)) {
            *self = Self::Mapping(Vec::new());
        }
        match self {
            Self::Mapping(_) => self
                .mapping_get_or_insert(index, Self::Json(Value::Null))
                .unwrap_or_else(|| unreachable!("mapping_get_or_insert on a mapping")),
            _ => panic!("cannot access key {index:?} of non-mapping Config-v2 value"),
        }
    }
}

/// YAML emission: the tree serializes mappings in tree order, and a
/// `WideInteger` writes its exact digits as a bare scalar (serde_yaml's
/// `serialize_i128`/`serialize_u128`, `ser.rs:224,264` — valid YAML, no
/// quoting, no string coercion). The lexeme parses back infallibly by
/// construction (it was produced by a u128/i128 visit).
impl Serialize for ConfigYamlValue {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Json(value) => value.serialize(serializer),
            Self::Sequence(values) => {
                use serde::ser::SerializeSeq;
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    sequence.serialize_element(value)?;
                }
                sequence.end()
            }
            Self::Mapping(values) => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(values.len()))?;
                for (key, value) in values {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
            Self::WideInteger(lexeme) => {
                if lexeme.starts_with('-') {
                    serializer.serialize_i128(lexeme.parse().map_err(serde::ser::Error::custom)?)
                } else {
                    serializer.serialize_u128(lexeme.parse().map_err(serde::ser::Error::custom)?)
                }
            }
        }
    }
}

/// The finite JSON nesting budget for the exact parse (serde_json's own
/// per-capture budget resets each recursion level, so the tree enforces its
/// own).
const MAX_JSON_DEPTH: usize = 128;

impl ConfigYamlValue {
    /// Parse exact JSON text into a tree without Config-v2 normalization —
    /// the wire-derived (typed-model re-encode) counterpart of the authoring
    /// parse.
    ///
    /// The parse is JSON-native: each container member is captured as exact
    /// text via `Box<RawValue>` (serde_json validates syntax without decoding
    /// numbers into the 64-bit domain) and recursed into, while scalar
    /// integer lexemes outside i64/u64 stay exact as `WideInteger`. (The
    /// prior serde_yaml decode folded or rejected legal-JSON codepoints —
    /// U+007F, C1, NEL, LS/PS, unpaired-surrogate escapes — altering or
    /// failing authored strings.) Duplicate mapping keys reject, matching the
    /// typed-decode tree's rule.
    pub fn parse_json_exact(text: &str) -> Result<ConfigYamlValue> {
        // Top-level strict-JSON validation (also the entry into the
        // per-node capture below).
        serde_json::from_str::<Box<serde_json::value::RawValue>>(text)
            .context("parse exact JSON document")?;
        parse_json_node(text, 0)
    }
}

/// Recursively parse one exact JSON value's text into the tree. Each member
/// re-enters through a fresh `serde_json` capture (which resets its own
/// recursion budget), so the tree applies its own explicit finite nesting
/// budget BEFORE descending — a deeply nested document fails closed instead
/// of recursing unboundedly.
fn parse_json_node(text: &str, depth: usize) -> Result<ConfigYamlValue> {
    ensure!(
        depth < MAX_JSON_DEPTH,
        "JSON document exceeds the nesting budget ({MAX_JSON_DEPTH})"
    );
    let trimmed = text.trim();
    match trimmed.as_bytes().first() {
        Some(b'{') => {
            let object: RawJsonObject =
                serde_json::from_str(trimmed).context("parse exact JSON object")?;
            let mut entries = Vec::with_capacity(object.0.len());
            for (key, value) in object.0 {
                entries.push((key, parse_json_node(value.get(), depth + 1)?));
            }
            Ok(ConfigYamlValue::Mapping(entries))
        }
        Some(b'[') => {
            let items: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_str(trimmed).context("parse exact JSON array")?;
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                values.push(parse_json_node(item.get(), depth + 1)?);
            }
            Ok(ConfigYamlValue::Sequence(values))
        }
        Some(b'"') => {
            let value: String = serde_json::from_str(trimmed).context("parse exact JSON string")?;
            Ok(ConfigYamlValue::Json(Value::String(value)))
        }
        Some(b't') | Some(b'f') => {
            let value: bool = serde_json::from_str(trimmed).context("parse exact JSON bool")?;
            Ok(ConfigYamlValue::Json(Value::Bool(value)))
        }
        Some(b'n') => {
            serde_json::from_str::<serde_json::Value>(trimmed).context("parse exact JSON null")?;
            Ok(ConfigYamlValue::Json(Value::Null))
        }
        _ => parse_json_number(trimmed),
    }
}

/// A JSON object whose member values are captured as exact raw text, with
/// duplicate-key rejection (matching the tree's typed-decode rule).
struct RawJsonObject(Vec<(String, Box<serde_json::value::RawValue>)>);

impl<'de> serde::Deserialize<'de> for RawJsonObject {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;
        impl<'de> serde::de::Visitor<'de> for ObjectVisitor {
            type Value = RawJsonObject;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                let mut keys = std::collections::BTreeSet::new();
                while let Some((key, value)) =
                    map.next_entry::<String, Box<serde_json::value::RawValue>>()?
                {
                    if !keys.insert(key.clone()) {
                        return Err(serde::de::Error::custom("duplicate mapping key"));
                    }
                    entries.push((key, value));
                }
                Ok(RawJsonObject(entries))
            }
        }
        deserializer.deserialize_map(ObjectVisitor)
    }
}

/// Classify a JSON number lexeme: integers inside i64/u64 become `Number`s;
/// integer lexemes outside the 64-bit domain stay exact as `WideInteger`;
/// floats must be finite (matching the strict-JSON contract).
fn parse_json_number(text: &str) -> Result<ConfigYamlValue> {
    let unsigned = text.strip_prefix('-').unwrap_or(text);
    let is_integer_lexeme = !unsigned.is_empty()
        && unsigned.bytes().all(|byte| byte.is_ascii_digit())
        && (unsigned.len() == 1 || !unsigned.starts_with('0'));
    if is_integer_lexeme {
        if let Ok(value) = text.parse::<i64>() {
            return Ok(ConfigYamlValue::Json(Value::Number(value.into())));
        }
        if let Ok(value) = text.parse::<u64>() {
            return Ok(ConfigYamlValue::Json(Value::Number(value.into())));
        }
        return Ok(ConfigYamlValue::WideInteger(text.to_owned()));
    }
    let value: f64 = text.parse().context("parse exact JSON number")?;
    let number = serde_json::Number::from_f64(value).context("non-finite JSON number")?;
    Ok(ConfigYamlValue::Json(Value::Number(number)))
}

/// The typed-decode deserializer over the tree.
///
/// Scalar reads on `Json` nodes mirror `serde_json`'s `&Value` deserializer
/// (same `Unexpected` vocabulary, `Error = serde_json::Error`), so
/// field-tracked decode diagnostics match the prior `Value` decode for the
/// scalar and structural shapes the typed configs actually use. (Known
/// intentional divergences: `deserialize_enum` reports the visitor's
/// `expected enum X` rather than `expected string or map`, variant payload
/// messages differ, and a struct authored as a sequence is now rejected
/// rather than accepted positionally.) `deserialize_newtype_struct` answers
/// `serde_json::raw::TOKEN` with a one-key map whose value is the subtree's
/// exact JSON text — the pattern serde_json's `OwnedRawDeserializer` uses
/// (`raw.rs:531-554`), expressed with only public serde pieces — which is how
/// a `Box<RawValue>` field (the file dataset's `records`) captures exact text.
pub struct TreeDeserializer<'de> {
    node: &'de ConfigYamlValue,
}

impl<'de> TreeDeserializer<'de> {
    pub fn new(node: &'de ConfigYamlValue) -> Self {
        Self { node }
    }
}

/// The `serde_json` vocabulary for a tree node's kind in `invalid_type`
/// diagnostics — byte-identical to the `&Value` deserializer's messages.
fn unexpected(node: &ConfigYamlValue) -> de::Unexpected<'_> {
    match node {
        ConfigYamlValue::Json(Value::Null) => de::Unexpected::Unit,
        ConfigYamlValue::Json(Value::Bool(value)) => de::Unexpected::Bool(*value),
        ConfigYamlValue::Json(Value::Number(value)) => {
            if let Some(value) = value.as_i64() {
                de::Unexpected::Signed(value)
            } else if let Some(value) = value.as_u64() {
                de::Unexpected::Unsigned(value)
            } else {
                de::Unexpected::Float(value.as_f64().unwrap_or_default())
            }
        }
        ConfigYamlValue::Json(Value::String(value)) => de::Unexpected::Str(value),
        // Composite `Json` nodes are unreachable by construction (sequences
        // and mappings are the dedicated variants); classify them rather than
        // panicking so an internal misuse still reports coherently.
        ConfigYamlValue::Json(Value::Array(_)) => de::Unexpected::Seq,
        ConfigYamlValue::Json(Value::Object(_)) => de::Unexpected::Map,
        ConfigYamlValue::Sequence(_) => de::Unexpected::Seq,
        ConfigYamlValue::Mapping(_) => de::Unexpected::Map,
        ConfigYamlValue::WideInteger(lexeme) => de::Unexpected::Str(lexeme),
    }
}

fn invalid_type<E: de::Error>(node: &ConfigYamlValue, visitor: &dyn de::Expected) -> E {
    E::invalid_type(unexpected(node), visitor)
}

// === pydantic-lax scalar coercion (oracle parity) ===
//
// The oracle's config models run pydantic v2 in LAX mode, so the Config-v2
// authoring decode
// accepts the coercions pydantic-core 2.46.4 implements for Python (i.e.
// YAML-loaded) inputs. The helpers below port those rules exactly — each
// names the pydantic-core source it mirrors (`src/input/shared.rs`,
// `src/input/input_python.rs`). A coercion failure is NOT the error: the
// typed deserializers fall back to the strict `invalid_type` diagnostic the
// node always produced, so a rejected input keeps its byte-identical
// pre-lax message.

/// pydantic-core `str_as_bool` (`input/shared.rs:25-45`): `"0"`/`"1"`
/// (exact) and ASCII-case-insensitive `f`/`n`/`no`/`off`/`false` /
/// `t`/`y`/`on`/`yes`/`true`; NO whitespace stripping (`" true "` rejects).
fn lax_str_as_bool(value: &str) -> Option<bool> {
    if value == "0"
        || value.eq_ignore_ascii_case("f")
        || value.eq_ignore_ascii_case("n")
        || value.eq_ignore_ascii_case("no")
        || value.eq_ignore_ascii_case("off")
        || value.eq_ignore_ascii_case("false")
    {
        Some(false)
    } else if value == "1"
        || value.eq_ignore_ascii_case("t")
        || value.eq_ignore_ascii_case("y")
        || value.eq_ignore_ascii_case("on")
        || value.eq_ignore_ascii_case("yes")
        || value.eq_ignore_ascii_case("true")
    {
        Some(true)
    } else {
        None
    }
}

/// pydantic-core `int_as_bool` (`input/shared.rs:47-55`): only 0 and 1.
fn lax_int_as_bool(value: i128) -> Option<bool> {
    match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// pydantic-core `float_as_int` (`input/shared.rs:202-212`): finite,
/// integral, and strictly inside the open i64 domain (a float at exactly
/// 2^63 rejects, matching the oracle).
fn lax_float_as_int(value: f64) -> Option<i64> {
    if !value.is_finite() || value % 1.0 != 0.0 {
        return None;
    }
    if (i64::MIN as f64) < value && value < (i64::MAX as f64) {
        Some(value as i64)
    } else {
        None
    }
}

/// pydantic-core `strip_underscores` (`input/shared.rs:60-71`): `None` when
/// there is nothing to strip or the placement is invalid (leading, trailing,
/// or doubled underscores), so the caller falls through to its own error.
fn lax_strip_underscores(value: &str) -> Option<String> {
    if value.starts_with('_')
        || value.ends_with('_')
        || !value.contains('_')
        || value.contains("__")
    {
        None
    } else {
        Some(value.replace('_', ""))
    }
}

/// pydantic-core `strip_leading_zeros` (`input/shared.rs:175-200`): strips
/// leading zeros (keeping one before a `.` so `00.0` becomes `0.0`) and
/// allows underscores within the leading-zero run; any other non-digit
/// rejects.
fn lax_strip_leading_zeros(value: &str) -> Option<&str> {
    let mut char_iter = value.char_indices();
    match char_iter.next() {
        Some((_, '0')) => (),
        Some((_, c)) if ('1'..='9').contains(&c) || c == '-' => return Some(value),
        _ => return None,
    }
    for (i, c) in char_iter {
        match c {
            '0' | '_' => (),
            '1'..='9' | '-' => return Some(&value[i..]),
            '.' => return Some(&value[i - 1..]),
            _ => return None,
        }
    }
    Some(&value[value.len() - 1..])
}

/// pydantic-core `clean_int_str` (`input/shared.rs:111-169`): trim, unary
/// sign (`+-`, `--`, `-+` reject), leading-zero strip, exact-`.0+` fraction
/// truncation (digits on both sides, all-zero fraction only), underscore
/// removal. `None` when nothing about the input cleaned up — the caller then
/// reports the strict parse failure.
fn lax_clean_int_str(value: &str) -> Option<String> {
    let len_before = value.len();
    let mut s = value.trim();
    if let Some(suffix) = s.strip_prefix('+') {
        if suffix.starts_with('-') {
            return None;
        }
        s = suffix;
    }
    let mut is_negative = false;
    if let Some(suffix) = s.strip_prefix('-') {
        if suffix.starts_with('-') || suffix.starts_with('+') {
            return None;
        }
        is_negative = true;
        s = suffix;
    }
    let mut s = lax_strip_leading_zeros(s)?;
    if let Some(i) = s.find('.') {
        let decimal_part = &s[i + 1..];
        if !decimal_part.is_empty() && decimal_part.bytes().all(|c| c == b'0') {
            s = &s[..i];
        }
    }
    if let Some(stripped) = lax_strip_underscores(s) {
        return Some(if is_negative {
            format!("-{stripped}")
        } else {
            stripped
        });
    }
    if len_before == s.len() {
        return None;
    }
    Some(if is_negative {
        format!("-{s}")
    } else {
        s.to_owned()
    })
}

/// pydantic-core `str_as_int` (`input/shared.rs:77-98`): a strict JSON
/// integer lexeme parses directly (jiter's `NumberInt::try_from` fast path);
/// anything else goes through `lax_clean_int_str` and parses again. jiter's
/// `BigInt` arm has no Rust leaf representation past i128, so integers wider
/// than i128 fail to parse and the caller reports the strict rejection (the
/// oracle accepts them as unbounded Python ints — a fixed-width departure,
/// not a coercion one).
fn lax_str_as_int(value: &str) -> Option<i128> {
    let digits = value.strip_prefix('-').unwrap_or(value);
    let is_json_int = !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 1 || !digits.starts_with('0'));
    if is_json_int {
        return value.parse::<i128>().ok();
    }
    lax_clean_int_str(value)?.parse::<i128>().ok()
}

/// pydantic-core `str_as_float` (`input/shared.rs:101-109`): the trimmed
/// string parses as a Rust f64 (the same parser pydantic-core uses: signs,
/// exponents, dot-free integers, `inf`/`infinity`/`nan` any case); on
/// failure the underscore-stripped form of the UNTRIMMED string parses
/// again, so `"1_000.5"` accepts but `" 1_0 "` rejects, exactly like the
/// oracle.
fn lax_str_as_float(value: &str) -> Option<f64> {
    if let Ok(float) = value.trim().parse::<f64>() {
        return Some(float);
    }
    lax_strip_underscores(value).and_then(|stripped| stripped.parse::<f64>().ok())
}

/// The node as a pydantic-lax integer (`input_python.rs` `validate_int` for
/// the YAML-reachable kinds): integers pass through, floats coerce
/// integrality-checked, bools count as 0/1 (a Python bool IS an int), and
/// strings parse through `lax_str_as_int`.
fn lax_node_as_i128(node: &ConfigYamlValue) -> Option<i128> {
    match node {
        ConfigYamlValue::Json(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Some(i128::from(value))
            } else if let Some(value) = number.as_i64() {
                Some(i128::from(value))
            } else {
                lax_float_as_int(number.as_f64()?).map(i128::from)
            }
        }
        ConfigYamlValue::Json(Value::Bool(value)) => Some(i128::from(*value as u8)),
        ConfigYamlValue::Json(Value::String(value)) => lax_str_as_int(value),
        _ => None,
    }
}

/// The node as a pydantic-lax float (`input_python.rs` `validate_float` for
/// the YAML-reachable kinds): numbers pass through, bools coerce to
/// 1.0/0.0, and strings parse through `lax_str_as_float`.
fn lax_node_as_f64(node: &ConfigYamlValue) -> Option<f64> {
    match node {
        ConfigYamlValue::Json(Value::Number(number)) => number.as_f64(),
        ConfigYamlValue::Json(Value::Bool(value)) => Some(if *value { 1.0 } else { 0.0 }),
        ConfigYamlValue::Json(Value::String(value)) => lax_str_as_float(value),
        _ => None,
    }
}

/// The node as a pydantic-lax bool (`input_python.rs` `validate_bool` for
/// the YAML-reachable kinds): bools pass through, integers accept only 0/1,
/// floats accept only integral 0.0/1.0 (via `float_as_int`, so NaN and
/// infinities reject), and strings accept only the `lax_str_as_bool` set.
fn lax_node_as_bool(node: &ConfigYamlValue) -> Option<bool> {
    match node {
        ConfigYamlValue::Json(Value::Bool(value)) => Some(*value),
        ConfigYamlValue::Json(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                lax_int_as_bool(i128::from(value))
            } else if let Some(value) = number.as_i64() {
                lax_int_as_bool(i128::from(value))
            } else {
                lax_float_as_int(number.as_f64()?).and_then(|value| lax_int_as_bool(value.into()))
            }
        }
        ConfigYamlValue::Json(Value::String(value)) => lax_str_as_bool(value),
        _ => None,
    }
}

/// The pydantic-lax bool coercion as a plain helper for hand-rolled reads
/// of the raw document (the typed deserializer uses the same rule).
pub fn lax_bool(node: &ConfigYamlValue) -> Option<bool> {
    lax_node_as_bool(node)
}

/// The pydantic-lax integer coercion as a plain helper for hand-rolled reads
/// of the raw document (the typed deserializer uses the same rule). A
/// `u32`-typed count authored as `"0"`, `false` or `0.0` decodes to `0`
/// through it, so a raw-tree preflight that compares against zero must use
/// this rather than the strict `serde_json` number accessors.
pub fn lax_int(node: &ConfigYamlValue) -> Option<i128> {
    lax_node_as_i128(node)
}

/// The pydantic-lax coercions over a plain 64-bit `serde_json::Value`, for
/// the hand-rolled reads that buffer document values outside the tree (the
/// sampling-sweep section's pre-validation). Scalars convert losslessly.
pub fn lax_bool_value(value: &Value) -> Option<bool> {
    lax_node_as_bool(&ConfigYamlValue::from_plain_value(value.clone()))
}

/// See [`lax_bool_value`].
pub fn lax_int_value(value: &Value) -> Option<i128> {
    lax_node_as_i128(&ConfigYamlValue::from_plain_value(value.clone()))
}

/// See [`lax_bool_value`].
pub fn lax_float_value(value: &Value) -> Option<f64> {
    lax_node_as_f64(&ConfigYamlValue::from_plain_value(value.clone()))
}

/// Deliver a lax-coerced integer to the visitor the way the equivalent
/// integer node would have arrived: u64-range values visit unsigned,
/// negative i64-range values visit signed (the target visitor's own range
/// check then rejects them for an unsigned target with serde's `invalid
/// value` vocabulary — identical to a literal `-5`), and wider values visit
/// i128 (only i128/u128 visitors accept those; narrower targets reject with
/// the trait-default `invalid type: integer ... as i128`).
fn visit_lax_int<'de, V>(
    visitor: V,
    value: i128,
) -> std::result::Result<V::Value, serde_json::Error>
where
    V: de::Visitor<'de>,
{
    if let Ok(value) = u64::try_from(value) {
        visitor.visit_u64(value)
    } else if let Ok(value) = i64::try_from(value) {
        visitor.visit_i64(value)
    } else {
        visitor.visit_i128(value)
    }
}

struct TreeSeqAccess<'de> {
    iter: std::slice::Iter<'de, ConfigYamlValue>,
}

impl<'de> de::SeqAccess<'de> for TreeSeqAccess<'de> {
    type Error = serde_json::Error;

    fn next_element_seed<T>(
        &mut self,
        seed: T,
    ) -> std::result::Result<Option<T::Value>, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        match self.iter.next() {
            Some(value) => seed.deserialize(TreeDeserializer::new(value)).map(Some),
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

struct TreeMapAccess<'de> {
    iter: std::slice::Iter<'de, (String, ConfigYamlValue)>,
    value: Option<&'de ConfigYamlValue>,
}

impl<'de> de::MapAccess<'de> for TreeMapAccess<'de> {
    type Error = serde_json::Error;

    fn next_key_seed<K>(&mut self, seed: K) -> std::result::Result<Option<K::Value>, Self::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        match self.iter.next() {
            Some((key, value)) => {
                self.value = Some(value);
                seed.deserialize(de::value::BorrowedStrDeserializer::new(key.as_str()))
                    .map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V>(&mut self, seed: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        match self.value.take() {
            Some(value) => seed.deserialize(TreeDeserializer::new(value)),
            None => Err(de::Error::custom("map value requested before its key")),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

/// The one-key map answering `serde_json::raw::TOKEN`: the key is the token,
/// the value is the subtree's exact JSON text. Mirrors serde_json's
/// `OwnedRawDeserializer` (`raw.rs:531-554`) with public serde pieces.
struct RawValueTokenMap {
    text: Option<String>,
}

impl<'de> de::MapAccess<'de> for RawValueTokenMap {
    type Error = serde_json::Error;

    fn next_key_seed<K>(&mut self, seed: K) -> std::result::Result<Option<K::Value>, Self::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        if self.text.is_none() {
            return Ok(None);
        }
        seed.deserialize(de::value::BorrowedStrDeserializer::new(RAW_VALUE_TOKEN))
            .map(Some)
    }

    fn next_value_seed<V>(&mut self, seed: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        match self.text.take() {
            Some(text) => seed.deserialize(de::value::StringDeserializer::new(text)),
            None => Err(de::Error::custom("raw value token map value without key")),
        }
    }
}

/// Variant access over a single-entry mapping (externally tagged enums).
struct TreeVariantAccess<'de> {
    value: &'de ConfigYamlValue,
}

impl<'de> de::VariantAccess<'de> for TreeVariantAccess<'de> {
    type Error = serde_json::Error;

    fn unit_variant(self) -> std::result::Result<(), Self::Error> {
        match self.value {
            ConfigYamlValue::Json(Value::Null) => Ok(()),
            other => Err(de::Error::invalid_type(
                unexpected(other),
                &"unit variant payload",
            )),
        }
    }

    fn newtype_variant_seed<T>(self, seed: T) -> std::result::Result<T::Value, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        seed.deserialize(TreeDeserializer::new(self.value))
    }

    fn tuple_variant<V>(self, _len: usize, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        TreeDeserializer::new(self.value).deserialize_seq(visitor)
    }

    fn struct_variant<V>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        TreeDeserializer::new(self.value).deserialize_map(visitor)
    }
}

struct TreeEnumAccess<'de> {
    iter: std::slice::Iter<'de, (String, ConfigYamlValue)>,
}

/// Pydantic-lax integer decode for the 8..64-bit targets: integers,
/// integral floats, bools, and integer strings coerce (delivered through
/// `visit_lax_int` so the target visitor's own range checks keep their
/// `invalid value` vocabulary); anything else keeps the strict
/// `invalid type` diagnostic. Wide integers keep the tree's own
/// u128/i128 visit, exactly as a `deserialize_any` forward would.
macro_rules! deserialize_lax_int {
    ($($method:ident),* $(,)?) => {$(
        fn $method<V>(self, visitor: V) -> std::result::Result<V::Value, serde_json::Error>
        where
            V: de::Visitor<'de>,
        {
            match self.node {
                ConfigYamlValue::WideInteger(_) => self.deserialize_any(visitor),
                node => match lax_node_as_i128(node) {
                    Some(value) => visit_lax_int(visitor, value),
                    None => Err(invalid_type(node, &visitor)),
                },
            }
        }
    )*};
}

impl<'de> de::EnumAccess<'de> for TreeEnumAccess<'de> {
    type Error = serde_json::Error;
    type Variant = TreeVariantAccess<'de>;

    fn variant_seed<V>(
        mut self,
        seed: V,
    ) -> std::result::Result<(V::Value, Self::Variant), Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        // Enums are encoded as maps with a single key:value pair; serde_json's
        // `&Value` deserializer rejects empty and multi-entry maps alike.
        let Some((key, value)) = self.iter.next() else {
            return Err(de::Error::invalid_value(
                de::Unexpected::Map,
                &"map with a single key",
            ));
        };
        if self.iter.next().is_some() {
            return Err(de::Error::invalid_value(
                de::Unexpected::Map,
                &"map with a single key",
            ));
        }
        let variant = seed.deserialize(de::value::BorrowedStrDeserializer::new(key.as_str()))?;
        Ok((variant, TreeVariantAccess { value }))
    }
}

impl<'de> de::Deserializer<'de> for TreeDeserializer<'de> {
    type Error = serde_json::Error;

    fn deserialize_any<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(value) => match value {
                Value::Null => visitor.visit_unit(),
                Value::Bool(value) => visitor.visit_bool(*value),
                Value::Number(value) => {
                    // serde_json's internal N: PosInt visits u64 first, then
                    // NegInt i64, then Float f64 (number.rs deserialize_any).
                    if let Some(value) = value.as_u64() {
                        visitor.visit_u64(value)
                    } else if let Some(value) = value.as_i64() {
                        visitor.visit_i64(value)
                    } else {
                        visitor.visit_f64(value.as_f64().unwrap_or_default())
                    }
                }
                Value::String(value) => visitor.visit_borrowed_str(value),
                // Unreachable by construction (see `unexpected`).
                Value::Array(_) | Value::Object(_) => Err(de::Error::custom(
                    "ConfigYamlValue::Json holds scalars only",
                )),
            },
            ConfigYamlValue::Sequence(values) => visitor.visit_seq(TreeSeqAccess {
                iter: values.iter(),
            }),
            ConfigYamlValue::Mapping(entries) => visitor.visit_map(TreeMapAccess {
                iter: entries.iter(),
                value: None,
            }),
            // Preserve the integer kind: the tree's own visitor rebuilds
            // `WideInteger` from the u128/i128 visit (tree-to-tree capture),
            // while a string visit would quote the lexeme and corrupt the
            // exact records text at the `RawValue` boundary. Post-normalize
            // a `WideInteger` exists only below records subtrees.
            ConfigYamlValue::WideInteger(lexeme) => {
                if lexeme.starts_with('-') {
                    visitor.visit_i128(lexeme.parse().map_err(de::Error::custom)?)
                } else {
                    visitor.visit_u128(lexeme.parse().map_err(de::Error::custom)?)
                }
            }
        }
    }

    fn deserialize_option<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::Null) => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_map<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Mapping(entries) => {
                // serde_json's map decode errors on trailing entries.
                let len = entries.len();
                let mut access = TreeMapAccess {
                    iter: entries.iter(),
                    value: None,
                };
                let result = visitor.visit_map(&mut access)?;
                if access.iter.len() != 0 {
                    return Err(de::Error::invalid_length(len, &"fewer elements in map"));
                }
                Ok(result)
            }
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_struct<V>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_map(visitor)
    }

    fn deserialize_seq<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Sequence(values) => {
                // serde_json's array decode errors on trailing elements.
                let len = values.len();
                let mut access = TreeSeqAccess {
                    iter: values.iter(),
                };
                let result = visitor.visit_seq(&mut access)?;
                if access.iter.len() != 0 {
                    return Err(de::Error::invalid_length(len, &"fewer elements in array"));
                }
                Ok(result)
            }
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_tuple<V>(
        self,
        _len: usize,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_seq(visitor)
    }

    fn deserialize_enum<V>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::String(value)) => {
                visitor.visit_enum(de::value::BorrowedStrDeserializer::new(value.as_str()))
            }
            ConfigYamlValue::Mapping(entries) => visitor.visit_enum(TreeEnumAccess {
                iter: entries.iter(),
            }),
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_identifier<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::String(value)) => visitor.visit_borrowed_str(value),
            ConfigYamlValue::Json(Value::Number(value)) => {
                if let Some(value) = value.as_u64() {
                    visitor.visit_u64(value)
                } else if let Some(value) = value.as_i64() {
                    visitor.visit_i64(value)
                } else {
                    visitor.visit_f64(value.as_f64().unwrap_or_default())
                }
            }
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_newtype_struct<V>(
        self,
        name: &'static str,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        if name == RAW_VALUE_TOKEN {
            return visitor.visit_map(RawValueTokenMap {
                text: Some(self.node.to_json_text()),
            });
        }
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_unit<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::Null) => visitor.visit_unit(),
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_unit_struct<V>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_unit(visitor)
    }

    fn deserialize_bool<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        // Pydantic-lax: bools, 0/1, 0.0/1.0, and the lax string set coerce;
        // anything else keeps the strict `invalid type` diagnostic.
        match lax_node_as_bool(self.node) {
            Some(value) => visitor.visit_bool(value),
            None => Err(invalid_type(self.node, &visitor)),
        }
    }

    fn deserialize_str<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::String(value)) => visitor.visit_borrowed_str(value),
            ConfigYamlValue::WideInteger(lexeme) => visitor.visit_borrowed_str(lexeme),
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_string<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_str(visitor)
    }

    fn deserialize_char<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_str(visitor)
    }

    fn deserialize_bytes<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            ConfigYamlValue::Json(Value::String(value)) => visitor.visit_borrowed_str(value),
            ConfigYamlValue::Sequence(_) => self.deserialize_seq(visitor),
            other => Err(invalid_type(other, &visitor)),
        }
    }

    fn deserialize_byte_buf<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_f64<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        match self.node {
            // Wide integers keep the tree's own u128/i128 visit (the target
            // visitor rejects them exactly as the `deserialize_any` forward
            // did); post-normalize they exist only below records subtrees.
            ConfigYamlValue::WideInteger(_) => self.deserialize_any(visitor),
            // Pydantic-lax: numbers, bools, and numeric strings coerce;
            // anything else keeps the strict `invalid type` diagnostic.
            node => match lax_node_as_f64(node) {
                Some(value) => visitor.visit_f64(value),
                None => Err(invalid_type(node, &visitor)),
            },
        }
    }

    fn deserialize_f32<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        // The serde f32 visitor accepts an f64 visit (it casts), so the lax
        // f64 coercion serves both widths.
        self.deserialize_f64(visitor)
    }

    fn deserialize_i128<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_any(visitor)
    }

    fn deserialize_u128<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.deserialize_any(visitor)
    }

    fn deserialize_ignored_any<V>(self, visitor: V) -> std::result::Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        visitor.visit_unit()
    }

    deserialize_lax_int! {
        deserialize_i8, deserialize_i16, deserialize_i32, deserialize_i64,
        deserialize_u8, deserialize_u16, deserialize_u32, deserialize_u64,
    }
}

/// Decode one RFC 6901 JSON-pointer reference token (`~1` -> `/`, then
/// `~0` -> `~`).
///
/// Probe pointers are declared option paths, so an escape is essentially
/// never present; the unescaped token is returned borrowed rather than
/// copied twice through `str::replace`.
fn decode_pointer_segment(segment: &str) -> Cow<'_, str> {
    if !segment.contains('~') {
        return Cow::Borrowed(segment);
    }
    Cow::Owned(segment.replace("~1", "/").replace("~0", "~"))
}

/// Decode a typed value from a tree subtree with a field-tracked error,
/// mirroring `serde_path_to_error::deserialize` over the prior `Value`.
pub fn decode_tree<T: DeserializeOwned>(
    node: &ConfigYamlValue,
) -> std::result::Result<T, serde_path_to_error::Error<serde_json::Error>> {
    serde_path_to_error::deserialize(TreeDeserializer::new(node))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `pointer` keeps RFC 6901 reference-token decoding: an unescaped token
    /// is matched as-is, `~1` decodes to `/` and `~0` to `~` (in that order,
    /// so `~01` is the literal `~1`), and a sequence index still parses.
    #[test]
    fn pointer_decodes_reference_tokens() {
        let tree = ConfigYamlValue::parse_json_exact(
            r#"{"a/b":"slash","a~b":"tilde","a~1b":"literal-escape","list":["x","y"]}"#,
        )
        .expect("parse");

        // `~1` decodes to `/`, reaching the literal `a/b` key.
        assert_eq!(
            tree.pointer("/a~1b").and_then(ConfigYamlValue::as_str),
            Some("slash")
        );
        // `~0` decodes to `~`, reaching the literal `a~b` key.
        assert_eq!(
            tree.pointer("/a~0b").and_then(ConfigYamlValue::as_str),
            Some("tilde")
        );
        // `~01` decodes to the literal `~1`, not to `/`.
        assert_eq!(
            tree.pointer("/a~01b").and_then(ConfigYamlValue::as_str),
            Some("literal-escape")
        );
        // An unescaped token is matched verbatim: `/a/b` is the nested path
        // `a` -> `b`, which this tree does not have.
        assert!(tree.pointer("/a/b").is_none());
        assert!(tree.pointer("/list").is_some());
        // Sequence index.
        assert_eq!(
            tree.pointer("/list/1").and_then(ConfigYamlValue::as_str),
            Some("y")
        );
        assert!(tree.pointer("/list/9").is_none());
        assert!(tree.pointer("no-leading-slash").is_none());
        assert!(tree.pointer("").is_some());
    }

    /// serde_json parity: a longer sequence must not decode into a shorter
    /// tuple — trailing elements reject with the same "fewer elements"
    /// wording (`visit_array`'s exhaustion check).
    #[test]
    fn tuple_decode_rejects_trailing_elements() {
        let tree = ConfigYamlValue::parse_json_exact("[1, 2, 3]").expect("parse");
        let error = <(u8, u8)>::deserialize(TreeDeserializer::new(&tree))
            .expect_err("trailing element must reject");
        assert!(error.to_string().contains("fewer elements"), "{error}");
    }

    /// The JSON-native exact parse keeps every legal-JSON codepoint intact
    /// (no libyaml folding/rejection) and keeps out-of-64-bit integer lexemes
    /// exact — while duplicate keys, non-finite floats, and over-deep nesting
    /// fail closed.
    #[test]
    fn parse_json_exact_is_json_native_and_bounded() {
        // Wide integers stay exact (no f64 narrowing).
        let tree = ConfigYamlValue::parse_json_exact(
            r#"{"a":[18446744073709551616,18446744073709551617]}"#,
        )
        .expect("wide integers parse");
        let text = tree.to_json_text();
        assert!(text.contains("18446744073709551616"), "{text}");
        assert!(text.contains("18446744073709551617"), "{text}");
        assert!(!text.contains("\"18446744073709551616\""), "{text}");
        // NEL / LS / DEL codepoints in a string survive (libyaml would fold or
        // reject them); a surrogate pair decodes to its scalar.
        let tree = ConfigYamlValue::parse_json_exact("\"a\\u0085b\\u2028c\\u007f\\ud83d\\ude00\"")
            .expect("hostile codepoints parse");
        let ConfigYamlValue::Json(Value::String(s)) = &tree else {
            panic!("string: {tree:?}")
        };
        assert_eq!(s, "a\u{0085}b\u{2028}c\u{007f}\u{1F600}");
        // A duplicate key rejects (not last-wins), with a format-neutral
        // diagnostic that carries no key payload (a credential-like key must
        // not echo into the message).
        let error = ConfigYamlValue::parse_json_exact(r#"{"k":1,"k":2}"#)
            .expect_err("duplicate keys must reject");
        let message = format!("{error:#}");
        assert!(message.contains("duplicate mapping key"), "{message}");
        assert!(!message.contains("\"k\""), "no key payload: {message}");
        // A non-finite float refuses (the strict-JSON number contract).
        assert!(
            ConfigYamlValue::parse_json_exact("1e999").is_err(),
            "non-finite number must reject"
        );
        // A document nested past the budget fails closed (the per-value
        // re-capture resets serde_json's own budget, so the tree enforces one).
        let deep = format!("{}{}{}", "[".repeat(200), "1", "]".repeat(200));
        assert!(
            ConfigYamlValue::parse_json_exact(&deep).is_err(),
            "over-deep nesting must reject"
        );
    }

    /// The tree-to-tree capture preserves the integer kind — a string visit
    /// would quote the lexeme and corrupt the exact records text at the
    /// `RawValue` boundary.
    #[test]
    fn wide_integer_round_trips_through_the_tree_deserializer() {
        let tree = ConfigYamlValue::parse_json_exact("[18446744073709551616]").expect("parse");
        let recaptured = ConfigYamlValue::deserialize(TreeDeserializer::new(&tree))
            .expect("tree-to-tree capture");
        assert_eq!(recaptured.to_json_text(), "[18446744073709551616]");
    }

    /// The typed scalar decodes are pydantic-LAX (the oracle runs pydantic v2
    /// without `strict=True`). These cases pin the
    /// pydantic-core 2.46.4 lax rules (`input/shared.rs`,
    /// `input/input_python.rs`) against the tree deserializer, probed
    /// against the oracle: bools take 0/1, 0.0/1.0, and the pydantic string
    /// set; integers take integral floats, bools, and cleaned integer
    /// strings; floats take integers, bools, and Rust-f64-parseable strings.
    /// Every input lax rejects keeps the strict `invalid type` diagnostic.
    #[test]
    fn lax_bool_decode_matches_pydantic() {
        let decode = |source: &str| {
            let tree = ConfigYamlValue::parse_json_exact(source).expect("parse");
            bool::deserialize(TreeDeserializer::new(&tree))
        };
        // The pydantic string set: "0"/"1" exact, the rest
        // ASCII-case-insensitive; no whitespace stripping.
        for (source, expected) in [
            ("true", true),
            ("false", false),
            (r#""yes""#, true),
            (r#""no""#, false),
            (r#""on""#, true),
            (r#""off""#, false),
            (r#""t""#, true),
            (r#""f""#, false),
            (r#""y""#, true),
            (r#""n""#, false),
            (r#""TRUE""#, true),
            (r#""False""#, false),
            (r#""0""#, false),
            (r#""1""#, true),
            ("1", true),
            ("0", false),
            ("1.0", true),
            ("0.0", false),
            ("-0.0", false),
        ] {
            assert_eq!(decode(source).ok(), Some(expected), "{source}");
        }
        for source in ["2", "-1", "0.5", r#""2""#, r#""""#, r#"" true ""#, "1.5"] {
            let error = decode(source).expect_err(&format!("{source} must reject"));
            assert!(
                error.to_string().starts_with("invalid type: "),
                "{source} keeps the strict diagnostic: {error}"
            );
        }
    }

    /// Integer leaves: pydantic-lax `int` coercion (`str_as_int`,
    /// `float_as_int`, bool-as-int), with the target visitor's own range
    /// check delivering the `invalid value` wording for out-of-domain
    /// integers.
    #[test]
    fn lax_int_decode_matches_pydantic() {
        let decode_u64 = |source: &str| {
            let tree = ConfigYamlValue::parse_json_exact(source).expect("parse");
            u64::deserialize(TreeDeserializer::new(&tree))
        };
        let decode_i64 = |source: &str| {
            let tree = ConfigYamlValue::parse_json_exact(source).expect("parse");
            i64::deserialize(TreeDeserializer::new(&tree))
        };
        for (source, expected) in [
            ("10", 10),
            ("10.0", 10),
            ("-0.0", 0),
            (r#""10""#, 10),
            (r#""10.0""#, 10),
            (r#""10.000""#, 10),
            (r#"" 10 ""#, 10),
            (r#"" 10.0 ""#, 10),
            (r#""+10""#, 10),
            (r#""+10.0""#, 10),
            (r#""1_000""#, 1000),
            (r#""1_0.0""#, 10),
            ("true", 1),
            ("false", 0),
        ] {
            assert_eq!(decode_u64(source).ok(), Some(expected), "{source}");
        }
        // Signed targets accept negative integers and their string forms.
        assert_eq!(decode_i64("-5").ok(), Some(-5));
        assert_eq!(decode_i64(r#""-5""#).ok(), Some(-5));
        // u64::MAX via string fits (pydantic's BigInt arm covers it in the
        // oracle; the Rust leaf range-accepts the same value).
        assert_eq!(decode_u64(r#""18446744073709551615""#).ok(), Some(u64::MAX));
        // Rejections keep the strict `invalid type` diagnostic...
        for source in [
            "10.5",
            r#""10.5""#,
            r#""1e3""#,
            r#""0x10""#,
            r#""abc""#,
            r#""""#,
            r#""5.""#,
            r#"".5""#,
            r#""nan""#,
            r#""inf""#,
        ] {
            let error = decode_u64(source).expect_err(&format!("{source} must reject"));
            assert!(
                error.to_string().starts_with("invalid type: "),
                "{source} keeps the strict diagnostic: {error}"
            );
        }
        // ...while an in-domain negative for an unsigned target keeps the
        // visitor's own `invalid value` range wording (byte-identical to the
        // literal `-5` today).
        let error = decode_u64("-5").expect_err("negative must range-reject");
        assert!(
            error.to_string().starts_with("invalid value: integer `-5`"),
            "{error}"
        );
        let error = decode_u64(r#""-5""#).expect_err("negative string must range-reject");
        assert!(
            error.to_string().starts_with("invalid value: integer `-5`"),
            "{error}"
        );
    }

    /// Float leaves: pydantic-lax `float` coercion (`str_as_float` trims and
    /// parses with the Rust f64 grammar — signs, exponents, dot-free
    /// integers, `inf`/`infinity`/`nan` — with the underscore-stripping
    /// fallback applied to the UNTRIMMED string, so `" 1_0 "` rejects).
    #[test]
    fn lax_float_decode_matches_pydantic() {
        let decode = |source: &str| {
            let tree = ConfigYamlValue::parse_json_exact(source).expect("parse");
            f64::deserialize(TreeDeserializer::new(&tree))
        };
        for (source, expected) in [
            ("1.5", 1.5),
            ("2", 2.0),
            (r#""1.5""#, 1.5),
            (r#""2""#, 2.0),
            (r#""1e3""#, 1000.0),
            (r#""1_000.5""#, 1000.5),
            (r#"" 1.5 ""#, 1.5),
            ("true", 1.0),
            ("false", 0.0),
            (r#""5.""#, 5.0),
            (r#"".5""#, 0.5),
            (r#""+1.5e-2""#, 0.015),
            (r#""1_0""#, 10.0),
            (r#""inf""#, f64::INFINITY),
            (r#""-inf""#, f64::NEG_INFINITY),
            (r#""infinity""#, f64::INFINITY),
        ] {
            assert_eq!(decode(source).ok(), Some(expected), "{source}");
        }
        // NaN parses (pydantic accepts the string); leaf bounds own the
        // greater-than rejection downstream, exactly as the oracle.
        assert!(decode(r#""nan""#).ok().is_some_and(f64::is_nan));
        for source in [r#""abc""#, r#""""#, r#"" 1_0 ""#] {
            let error = decode(source).expect_err(&format!("{source} must reject"));
            assert!(
                error.to_string().starts_with("invalid type: "),
                "{source} keeps the strict diagnostic: {error}"
            );
        }
    }

    /// serde_json parity: an externally tagged enum rejects a map with more
    /// than one entry instead of picking the first.
    #[test]
    fn enum_decode_rejects_multi_entry_maps() {
        #[derive(Deserialize, Debug, PartialEq)]
        enum Mode {
            #[serde(rename = "a")]
            A,
            #[serde(rename = "b")]
            B,
        }
        let tree = ConfigYamlValue::parse_json_exact(r#"{"a": null, "b": null}"#).expect("parse");
        let error = Mode::deserialize(TreeDeserializer::new(&tree))
            .expect_err("multi-entry variant map must reject");
        assert!(
            error.to_string().contains("map with a single key"),
            "{error}"
        );
    }

    /// The provenance observation view substitutes a wide integer with its
    /// exact decimal string ONLY below a dataset records owner (singular,
    /// plural, and `spec`-prefixed CR shapes), and refuses a wide integer
    /// anywhere else — it is never a fallback for out-of-domain control data.
    #[test]
    fn provenance_observation_value_substitutes_only_below_records_owners() {
        const WIDE: &str = "18446744073709551616";
        // Singular, plural, and CR (`spec`-prefixed) records owners.
        for source in [
            format!(r#"{{"benchmark":{{"dataset":{{"records":[{{"hash_ids":[{WIDE}]}}]}}}}}}"#),
            format!(r#"{{"benchmark":{{"datasets":[{{"records":[{{"hash_ids":[{WIDE}]}}]}}]}}}}"#),
            format!(
                r#"{{"spec":{{"benchmark":{{"dataset":{{"records":[{{"hash_ids":[{WIDE}]}}]}}}}}}}}"#
            ),
        ] {
            let tree = ConfigYamlValue::parse_json_exact(&source).expect("parse");
            let view = tree.provenance_observation_value().expect("records view");
            let rendered = serde_json::to_string(&view).expect("view renders");
            assert!(
                rendered.contains(&format!(r#""{WIDE}""#)),
                "the wide leaf is its exact decimal STRING in the view: {rendered}"
            );
            assert!(
                !rendered.contains(&format!(r#"[{WIDE}]"#)),
                "no bare wide integer survives into the view: {rendered}"
            );
        }
        // A wide integer outside the records owners refuses: below
        // `dataset.options`, below `variables`, and at a `records` key that is
        // not a dataset records owner.
        for source in [
            format!(r#"{{"benchmark":{{"dataset":{{"options":{{"wide":{WIDE}}}}}}}}}"#),
            format!(r#"{{"variables":{{"wide":{WIDE}}}}}"#),
            format!(r#"{{"benchmark":{{"records":[{WIDE}]}}}}"#),
        ] {
            let tree = ConfigYamlValue::parse_json_exact(&source).expect("parse");
            let error = tree
                .provenance_observation_value()
                .expect_err("wide integer outside records owners must refuse");
            assert!(
                format!("{error:#}").contains("exceeds the 64-bit JSON value domain"),
                "{error:#}"
            );
        }
    }

    /// The view preserves structure the provenance readers branch on: nested
    /// arrays and mappings, explicit nulls, empty containers, and strings that
    /// merely look like marker lexemes (no substitution tricks).
    #[test]
    fn provenance_observation_value_preserves_shape_and_literals() {
        const WIDE: &str = "18446744073709551617";
        let tree = ConfigYamlValue::parse_json_exact(&format!(
            r#"{{"benchmark":{{"dataset":{{"records":[{{"hash_ids":[{WIDE}],"note":"18446744073709551617","nested":{{"more":[null,[]]}}}}],"options":{{"ordered":true}},"name":"main","path":null}}}}}}"#
        ))
        .expect("parse");
        let view = tree.provenance_observation_value().expect("records view");
        let dataset = &view["benchmark"]["dataset"];
        // Shape preserved: arrays stay arrays, mappings stay mappings, nulls
        // stay null, empty containers stay empty.
        assert!(dataset["records"][0]["nested"]["more"][0].is_null());
        assert_eq!(
            dataset["records"][0]["nested"]["more"][1],
            Value::Array(vec![])
        );
        assert_eq!(dataset["options"]["ordered"], Value::Bool(true));
        assert_eq!(dataset["name"], Value::String("main".to_owned()));
        assert!(dataset["path"].is_null());
        // A string that looks like a wide lexeme is already a string — never
        // re-substituted — and the numeric leaf became the identical string.
        assert_eq!(
            dataset["records"][0]["note"],
            Value::String(WIDE.to_owned())
        );
        assert_eq!(
            dataset["records"][0]["hash_ids"][0],
            Value::String(WIDE.to_owned())
        );
    }
}
