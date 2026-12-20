// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mooncake, Bailian, BurstGPT, and SageMaker trace formats.
//!
//! Literal payload/message slices are
//! retained with [`RawValue`] rather than decoded and serialized again.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_core::endpoints::TurnMessageLowerer;
use aiperf_core::endpoints::{extract_payload, extract_payload_texts};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use chrono::{DateTime, NaiveDateTime};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use smallvec::smallvec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    AssistantResponseMode, BailianRow, BurstRow, DatasetLoader, DatasetProbe, DatasetSource,
    LoadConfig, MooncakeRow, RawRow, RowOrigin, SageMakerRow, SkipKey, TypedRowPayload,
    ValidatedSkip, comma_grouped, comma_grouped_f1, everything_filtered_message, jsonl_rows,
    offset_arg_display, trace_source_label, trim_jsonl_line, universal_jsonl_lines,
};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use crate::dataset::pydantic_lax::{lax_option_u32, lax_option_u64, lax_vec_i64_or_null};
use crate::dataset::synthesis::trace::{
    PrefixTraceSynthesizer, TraceSynthesisRecord, TraceSynthesizer,
};
use aiperf_core::cpython_compat::repr::float_str;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;

/// Mooncake JSONL loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct MooncakeTraceDatasetLoader;
/// Mooncake trace composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct MooncakeTraceComposer;
/// Alibaba Bailian JSONL loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct BailianTraceDatasetLoader;
/// Bailian trace composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BailianTraceComposer;
/// BurstGPT CSV loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct BurstGptTraceDatasetLoader;
/// BurstGPT trace composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BurstGptTraceComposer;
/// SageMaker Data Capture loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct SageMakerDataCaptureDatasetLoader;
/// SageMaker capture composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct SageMakerDataCaptureComposer;

/// Newest `mooncake_trace` format version this build implements. Traces are
/// cross-producer artifacts, so the check is reader-max: newer declared
/// versions fail closed, older ones keep loading.
const MOONCAKE_TRACE_FORMAT_VERSION: u32 = 1;

/// Reader capabilities this build implements for `mooncake_trace`.
const SUPPORTED_READER_CAPABILITIES: &[&str] = &["assistant_responses_live"];

/// Top-level row keys recognized by `mooncake_trace`, including
/// `message_mode`, which is refused with an `assistant_responses` hint.
/// Other keys are tolerated and warned about once per load.
const MOONCAKE_ROW_KEYS: &[&str] = &[
    "assistant_responses",
    "delay",
    "extra",
    "hash_ids",
    "input_length",
    "message_mode",
    "messages",
    "output_length",
    "payload",
    "session_id",
    "text_input",
    "timestamp",
    "tools",
];

/// The closed `_format` header record declaring a trace file's format
/// identity, format version, and required reader capabilities.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceFormatHeader {
    /// Registered dataset format id this file belongs to.
    id: String,
    /// Trace-family format version (1-based).
    format_version: u32,
    /// Named reader capabilities the file's rows depend on.
    #[serde(default)]
    required_reader_capabilities: Vec<String>,
}

/// Recognize the trace-format header record: a JSON object whose only
/// top-level key is `_format` (callers pass the first non-empty row). A
/// `_format` key alongside data keys, or anywhere later in the file, is
/// ordinary row data. `Some(Err(_))` is the strict-parse failure of a
/// recognized header shape.
fn trace_format_header(value: &Value) -> Option<std::result::Result<TraceFormatHeader, String>> {
    // The recognition rule (a lone `_format` key) is shared with the plan-time
    // probes that must skip this record, so it has one owner.
    let header = crate::dataset::loader::trace_format_header_value(value)?;
    Some(
        serde_json::from_value(header.clone())
            .map_err(|error| format!("invalid trace format header: {error}")),
    )
}

/// Enforce one recognized trace-format header's id, version, and required
/// reader capabilities. Called by the streaming mooncake reader's
/// first-record check.
fn check_trace_format_header(
    header: &TraceFormatHeader,
    origin: &impl std::fmt::Display,
    format_id: &str,
    max_format_version: u32,
    supported_capabilities: &[&str],
) -> Result<()> {
    if header.id != format_id {
        return Err(DatasetError::Validation(format!(
            "{origin}: trace format header declares id {:?}; the {format_id:?} loader cannot load it. Select the declared format explicitly or fix the header id",
            header.id
        )));
    }
    if header.format_version == 0 {
        return Err(DatasetError::Validation(format!(
            "{origin}: trace declares {format_id} format_version 0; format versions are 1-based"
        )));
    }
    if header.format_version > max_format_version {
        return Err(DatasetError::Validation(format!(
            "{origin}: trace declares {format_id} format_version {}; this build supports format_version <= {max_format_version}. Upgrade the runner to a build that supports this trace, or regenerate/pin the trace for this runner",
            header.format_version
        )));
    }
    let mut missing: Vec<&str> = header
        .required_reader_capabilities
        .iter()
        .map(String::as_str)
        .filter(|capability| !supported_capabilities.contains(capability))
        .collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        return Err(DatasetError::Validation(format!(
            "{origin}: trace requires reader capabilities {missing:?}; this build supports {supported_capabilities:?}. Upgrade the runner to a build that supports this trace, or pin the producer/runner pair"
        )));
    }
    Ok(())
}

/// Sorted set of top-level row keys the format does not know.
#[cfg(test)]
fn unknown_row_keys<'a>(rows: impl Iterator<Item = &'a RawRow>) -> Vec<&'a str> {
    let mut unknown: HashSet<&'a str> = HashSet::new();
    for row in rows {
        if let Some(object) = row.value.as_object() {
            unknown.extend(
                object
                    .keys()
                    .map(String::as_str)
                    .filter(|key| !MOONCAKE_ROW_KEYS.contains(key)),
            );
        }
    }
    let mut keys: Vec<&'a str> = unknown.into_iter().collect();
    keys.sort_unstable();
    keys
}

/// One authored `mooncake_trace` row.
///
/// The decoder is hand-written ([`decode_mooncake_row`]) rather than derived
/// because a record must yield two things in a single pass: these fields and
/// the top-level keys the format does not know. A derived `Deserialize` cannot
/// observe unknown keys, so one pass must yield both the fields and the
/// unknown-key set; a two-pass decode would pay a `HashMap` key scan per
/// record. The field semantics below are the ones
/// the derive produced; each `deserialize_with` adapter calls the same
/// function the derive called.
#[derive(Debug, Default)]
struct MooncakeRaw<'a> {
    /// Oracle-lax `int | None`: string decimals,
    /// integral floats, and booleans coerce.
    input_length: Option<u64>,
    text_input: Option<String>,
    messages: Option<&'a RawValue>,
    tools: Option<&'a RawValue>,
    payload: Option<&'a RawValue>,
    /// Row-authored assistant-response mode (`recorded`/`live`,
    /// case-insensitive). `None` means the key was absent and defaults to
    /// [`AssistantResponseMode::Recorded`]; an explicit `null` is rejected.
    assistant_responses: Option<Value>,
    /// Obsolete alias rejected with a rename hint whenever the key is present.
    message_mode: Option<Value>,
    /// Oracle-lax `int | None`, like `input_length`.
    output_length: Option<u32>,
    /// Hash-addressed prefix blocks — a signed 64-bit domain under
    /// oracle-lax element coercion: string, integral-float, and
    /// boolean members coerce; out-of-domain lexemes
    /// refuse on range before any f64 rounding.
    hash_ids: Vec<i64>,
    /// Presence is semantically distinct from both `null` and an empty list:
    /// the oracle rejects `[]` beside a non-`input_length` mode even though it
    /// flattens to the same vector as `null` afterward.
    hash_ids_present: bool,
    timestamp: Option<f64>,
    delay: Option<f64>,
    session_id: Option<String>,
    extra: Option<&'a RawValue>,
    /// Oracle row-type literal (`type: Literal["mooncake_trace"]`), enforced by
    /// [`check_row_type`]. Captured rather than ignored so the row-level
    /// validator shares the loader's check without a second parse; the
    /// unknown-key warning still reports a stray `type` key.
    type_field: Option<&'a RawValue>,
    hints: crate::dataset::loader::TraceSchedulingHints,
    hint_error: Option<crate::dataset::loader::TraceSchedulingHintError>,
}

/// Serialized field names of [`MooncakeRaw`], in declaration order. Passed to
/// `deserialize_struct` so a non-object record reports the same
/// `expected struct MooncakeRaw` error the derive produced.
const MOONCAKE_RAW_FIELDS: &[&str] = &[
    "input_length",
    "text_input",
    "messages",
    "tools",
    "payload",
    "assistant_responses",
    "message_mode",
    "output_length",
    "hash_ids",
    "timestamp",
    "delay",
    "session_id",
    "extra",
    "type",
    "priority",
    "strict_priority",
    "policy_class",
];

/// Runs one field's `deserialize_with` function inside the hand-driven map, so
/// the typed decode keeps the exact lax/presence semantics it had when serde
/// derive called them.
macro_rules! deserialize_with_adapter {
    ($name:ident, $function:path, $value:ty) => {
        struct $name($value);

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                $function(deserializer).map(Self)
            }
        }
    };
}

deserialize_with_adapter!(LaxOptionU64, lax_option_u64, Option<u64>);
deserialize_with_adapter!(LaxOptionU32, lax_option_u32, Option<u32>);
deserialize_with_adapter!(
    LaxOptionF64,
    crate::dataset::pydantic_lax::lax_option_f64,
    Option<f64>
);
deserialize_with_adapter!(PresenceValue, presence_value, Option<Value>);

/// Nullable hash-list decode that retains the oracle's `is not None`
/// presence bit separately from the flattened vector.
struct LaxVecI64(Vec<i64>, bool);

impl<'de> Deserialize<'de> for LaxVecI64 {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let present = !value.is_null();
        let values = lax_vec_i64_or_null(value).map_err(serde::de::Error::custom)?;
        Ok(Self(values, present))
    }
}

/// Deserializer that keeps explicit JSON `null` distinguishable from an
/// absent key: absence yields `None`, any present value (including `null`)
/// yields `Some(value)`.
fn presence_value<'de, D>(deserializer: D) -> std::result::Result<Option<Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Some(Value::deserialize(deserializer)?))
}

/// Decode one `mooncake_trace` record in a single pass, recording every
/// top-level key the format does not know into `unknown_keys`.
fn decode_mooncake_row<'de>(
    line: &'de [u8],
    unknown_keys: &mut HashSet<String>,
) -> std::result::Result<MooncakeRaw<'de>, serde_json::Error> {
    let mut deserializer = serde_json::Deserializer::from_slice(line);
    let raw = MooncakeRawSeed { unknown_keys }.deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(raw)
}

/// Seed that threads the caller's unknown-key set into the row visitor.
struct MooncakeRawSeed<'s> {
    unknown_keys: &'s mut HashSet<String>,
}

impl<'de> serde::de::DeserializeSeed<'de> for MooncakeRawSeed<'_> {
    type Value = MooncakeRaw<'de>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_struct(
            "MooncakeRaw",
            MOONCAKE_RAW_FIELDS,
            MooncakeRawVisitor {
                unknown_keys: Some(self.unknown_keys),
            },
        )
    }
}

/// The row decode without unknown-key reporting, for callers that already hold
/// a record and only need its fields (the row-level validator and the
/// composer's foreign-row fallback).
impl<'de> Deserialize<'de> for MooncakeRaw<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_struct(
            "MooncakeRaw",
            MOONCAKE_RAW_FIELDS,
            MooncakeRawVisitor { unknown_keys: None },
        )
    }
}

/// Tracks which known fields a record already authored, so a duplicate is
/// refused exactly as the derived decoder refused it.
#[derive(Default)]
struct SeenFields(u32);

impl SeenFields {
    fn mark<E: serde::de::Error>(
        &mut self,
        index: u32,
        name: &'static str,
    ) -> std::result::Result<(), E> {
        let flag = 1_u32 << index;
        if self.0 & flag != 0 {
            return Err(E::duplicate_field(name));
        }
        self.0 |= flag;
        Ok(())
    }
}

/// Record `name` in the caller's unknown-key set when `MOONCAKE_ROW_KEYS` does
/// not list it. The set is defined by that list, not by the decoder's field
/// list, so `type` — decoded, but unlisted — is reported too.
fn record_unknown_key(unknown_keys: &mut Option<&mut HashSet<String>>, name: &str) {
    if let Some(unknown_keys) = unknown_keys.as_mut()
        && !MOONCAKE_ROW_KEYS.contains(&name)
    {
        unknown_keys.insert(name.to_owned());
    }
}

/// Capture only nullable integer/string hint scalars. Other values are still
/// walked by the original generic validator, but cannot become typed hints
/// through serde_json's special raw-value object normalization.
struct SchedulingHintValue(Option<Value>);

impl<'de> Deserialize<'de> for SchedulingHintValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(Self(None))
    }
}

impl<'de> Visitor<'de> for SchedulingHintValue {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        ValidatedSkip.expecting(formatter)
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self, E> {
        Ok(Self(Some(Value::Null)))
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(Self(None))
    }

    fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<Self, E> {
        ValidatedSkip.visit_i64::<E>(value)?;
        Ok(Self(Some(value.into())))
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<Self, E> {
        ValidatedSkip.visit_u64::<E>(value)?;
        Ok(Self(Some(value.into())))
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<Self, E> {
        ValidatedSkip.visit_f64::<E>(value)?;
        Ok(Self(None))
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<Self, E> {
        Ok(Self(Some(value.into())))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        seq: A,
    ) -> std::result::Result<Self, A::Error> {
        ValidatedSkip.visit_seq(seq)?;
        Ok(Self(None))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<Self, A::Error> {
        ValidatedSkip.visit_map(map)?;
        Ok(Self(None))
    }
}

/// Single-pass `MooncakeRaw` map visitor. Known keys decode through the same
/// functions the derive's field attributes named; every other key is recorded
/// in the caller's set and skipped without building a value.
struct MooncakeRawVisitor<'s> {
    unknown_keys: Option<&'s mut HashSet<String>>,
}

impl<'de> Visitor<'de> for MooncakeRawVisitor<'_> {
    type Value = MooncakeRaw<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("struct MooncakeRaw")
    }

    fn visit_map<A>(mut self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut raw = MooncakeRaw::default();
        let mut seen = SeenFields::default();
        while let Some(key) = map.next_key::<BorrowedKey<'de>>()? {
            let name = key.as_ref();
            match name {
                "input_length" => {
                    seen.mark::<A::Error>(0, "input_length")?;
                    raw.input_length = map.next_value::<LaxOptionU64>()?.0;
                }
                "text_input" => {
                    seen.mark::<A::Error>(1, "text_input")?;
                    raw.text_input = map.next_value::<Option<String>>()?;
                }
                "messages" => {
                    seen.mark::<A::Error>(2, "messages")?;
                    raw.messages = map.next_value::<Option<&'de RawValue>>()?;
                }
                "tools" => {
                    seen.mark::<A::Error>(3, "tools")?;
                    raw.tools = map.next_value::<Option<&'de RawValue>>()?;
                }
                "payload" => {
                    seen.mark::<A::Error>(4, "payload")?;
                    raw.payload = map.next_value::<Option<&'de RawValue>>()?;
                }
                "assistant_responses" => {
                    seen.mark::<A::Error>(5, "assistant_responses")?;
                    raw.assistant_responses = map.next_value::<PresenceValue>()?.0;
                }
                "message_mode" => {
                    seen.mark::<A::Error>(6, "message_mode")?;
                    raw.message_mode = map.next_value::<PresenceValue>()?.0;
                }
                "output_length" => {
                    seen.mark::<A::Error>(7, "output_length")?;
                    raw.output_length = map.next_value::<LaxOptionU32>()?.0;
                }
                "hash_ids" => {
                    seen.mark::<A::Error>(8, "hash_ids")?;
                    let decoded = map.next_value::<LaxVecI64>()?;
                    raw.hash_ids_present = decoded.1;
                    raw.hash_ids = decoded.0;
                }
                "timestamp" => {
                    seen.mark::<A::Error>(9, "timestamp")?;
                    raw.timestamp = map.next_value::<LaxOptionF64>()?.0;
                }
                "delay" => {
                    seen.mark::<A::Error>(10, "delay")?;
                    raw.delay = map.next_value::<LaxOptionF64>()?.0;
                }
                "session_id" => {
                    seen.mark::<A::Error>(11, "session_id")?;
                    raw.session_id = map.next_value::<Option<String>>()?;
                }
                "extra" => {
                    seen.mark::<A::Error>(12, "extra")?;
                    raw.extra = map.next_value::<Option<&'de RawValue>>()?;
                }
                "priority" | "strict_priority" | "policy_class" => {
                    // These remain unknown live fields. Walk the original
                    // parser so generic validation keeps native error positions;
                    // only hosted preparation refuses a typed hint failure.
                    record_unknown_key(&mut self.unknown_keys, name);
                    let value = map.next_value::<SchedulingHintValue>()?.0;
                    let (index, field) = match name {
                        "priority" => (14, "priority"),
                        "strict_priority" => (15, "strict_priority"),
                        _ => (16, "policy_class"),
                    };
                    if seen.mark::<A::Error>(index, field).is_err() {
                        raw.hint_error.get_or_insert(
                            crate::dataset::loader::TraceSchedulingHintError::Duplicate(field),
                        );
                    }
                    let Some(value) = value else {
                        raw.hint_error.get_or_insert(
                            crate::dataset::loader::TraceSchedulingHintError::Invalid(field),
                        );
                        continue;
                    };
                    let valid = match field {
                        "priority" => {
                            serde_json::from_value(value).map(|value| raw.hints.priority = value)
                        }
                        "strict_priority" => serde_json::from_value(value)
                            .map(|value| raw.hints.strict_priority = value),
                        _ => serde_json::from_value(value)
                            .map(|value| raw.hints.policy_class = value),
                    };
                    if valid.is_err() {
                        raw.hint_error.get_or_insert(
                            crate::dataset::loader::TraceSchedulingHintError::Invalid(field),
                        );
                    }
                }
                "type" => {
                    seen.mark::<A::Error>(13, "type")?;
                    raw.type_field = map.next_value::<Option<&'de RawValue>>()?;
                    // `type` is decoded but is not a `MOONCAKE_ROW_KEYS`
                    // member, so the warning still reports it as a stray key.
                    record_unknown_key(&mut self.unknown_keys, name);
                }
                _ => {
                    record_unknown_key(&mut self.unknown_keys, name);
                    // Not `IgnoredAny`: that skip is lexical and accepts a
                    // number, string, or nesting the `Value` reader rejected.
                    map.next_value::<ValidatedSkip>()?;
                }
            }
        }
        Ok(raw)
    }
}

/// Own one validated borrowed parse, copying only the raw-content fields.
fn mooncake_row_from_raw(
    origin: RowOrigin,
    raw: MooncakeRaw<'_>,
    response_mode: Option<AssistantResponseMode>,
) -> MooncakeRow {
    MooncakeRow {
        origin,
        session_id: raw.session_id,
        timestamp: raw.timestamp,
        delay: raw.delay,
        input_length: raw.input_length,
        output_length: raw.output_length,
        hash_ids: raw.hash_ids,
        text_input: raw.text_input,
        messages: raw.messages.map(RawValue::to_owned),
        tools: raw.tools.map(RawValue::to_owned),
        payload: raw.payload.map(RawValue::to_owned),
        extra: raw.extra.map(RawValue::to_owned),
        scheduling_hints: raw.hint_error.map_or(Ok(raw.hints), Err),
        response_mode,
    }
}

/// Rebuild the authored row as a `Value` for the opt-in structural
/// synthesis path, which mutates rows as generic JSON. The guarantee is
/// semantic, not byte-level: content fields round-trip through their
/// retained raw bytes, and the synthesized rows re-parse to an equivalent
/// `MooncakeRow`, but tolerated unknown keys are dropped, lax scalars are
/// normalized (`"1000"`/`true` → numbers), empty `hash_ids` and explicit
/// nulls lose their keys, and `assistant_responses` lowercases. None of
/// that reaches a request body; the row object's own key order is
/// canonical field order and never observed downstream. An explicit-null
/// mode key (`"input_length": null`) remains null through synthesis rather
/// than becoming a zero-valued mode.
fn mooncake_row_to_value_row(row: &MooncakeRow, retain_scheduling_hints: bool) -> Result<RawRow> {
    let mut object = Map::new();
    if let Some(session_id) = &row.session_id {
        object.insert("session_id".into(), Value::from(session_id.clone()));
    }
    if let Some(timestamp) = row.timestamp {
        object.insert("timestamp".into(), Value::from(timestamp));
    }
    if let Some(delay) = row.delay {
        object.insert("delay".into(), Value::from(delay));
    }
    if let Some(input_length) = row.input_length {
        object.insert("input_length".into(), Value::from(input_length));
    }
    if let Some(output_length) = row.output_length {
        object.insert("output_length".into(), Value::from(output_length));
    }
    if !row.hash_ids.is_empty() {
        object.insert(
            "hash_ids".into(),
            Value::Array(row.hash_ids.iter().map(|id| Value::from(*id)).collect()),
        );
    }
    if let Some(text_input) = &row.text_input {
        object.insert("text_input".into(), Value::from(text_input.clone()));
    }
    for (key, raw) in [
        ("messages", &row.messages),
        ("tools", &row.tools),
        ("payload", &row.payload),
        ("extra", &row.extra),
    ] {
        if let Some(raw) = raw {
            object.insert(key.into(), serde_json::from_str(raw.get())?);
        }
    }
    if let Some(mode) = row.response_mode {
        object.insert(
            "assistant_responses".into(),
            Value::from(match mode {
                AssistantResponseMode::Recorded => "recorded",
                AssistantResponseMode::Live => "live",
            }),
        );
    }
    if retain_scheduling_hints && let Ok(hints) = &row.scheduling_hints {
        if let Some(priority) = hints.priority {
            object.insert("priority".into(), Value::from(priority));
        }
        if let Some(priority) = hints.strict_priority {
            object.insert("strict_priority".into(), Value::from(priority));
        }
        if let Some(class) = &hints.policy_class {
            object.insert("policy_class".into(), Value::from(class.clone()));
        }
    }
    let value = Value::Object(object);
    let wire = Bytes::from(serde_json::to_vec(&value)?);
    Ok(RawRow {
        source_scope: None,
        value,
        wire: Some(wire),
        session_id: None,
        group_key: None,
        typed: None,
        origin: row.origin.clone(),
    })
}

impl MooncakeRaw<'_> {
    /// Validate the row and return its assistant-response mode.
    fn validate(&self, origin: &impl std::fmt::Display) -> Result<AssistantResponseMode> {
        let modes = [
            self.input_length.is_some(),
            self.text_input.is_some(),
            self.messages.is_some(),
            self.payload.is_some(),
        ]
        .into_iter()
        .filter(|mode| *mode)
        .count();
        if modes != 1 {
            return Err(DatasetError::Validation(format!(
                "{origin}: mooncake requires exactly one of input_length, text_input, messages, or payload"
            )));
        }
        if self.hash_ids_present && self.input_length.is_none() {
            return Err(DatasetError::Validation(format!(
                "{origin}: mooncake hash_ids require input_length mode"
            )));
        }
        if self.message_mode.is_some() {
            return Err(DatasetError::Validation(format!(
                "{origin}: 'message_mode' has been renamed to 'assistant_responses'; use 'live' or 'recorded'"
            )));
        }
        if self.tools.is_some() && self.messages.is_none() {
            return Err(DatasetError::Validation(format!(
                "{origin}: mooncake tools require messages mode"
            )));
        }
        if self.input_length == Some(0) || self.output_length == Some(0) {
            return Err(DatasetError::Validation(format!(
                "{origin}: trace token lengths must be greater than zero"
            )));
        }
        validate_time(self.timestamp, "timestamp", origin)?;
        validate_nonnegative(self.delay, "delay", origin)?;
        validate_raw_array(self.messages, "messages", origin)?;
        // The oracle types tools `list[dict]`: beyond the shared
        // non-empty-array shape, every entry must be an object.
        if let Some(tools) = &self.tools
            && !tools_is_non_empty_object_array(tools.get())
        {
            // The structural scan only decides the accepted case. Every
            // refusal replays the `Value` decode so the diagnostic text is
            // exactly what it was, and so an input the tree decode rejects for
            // a reason the scan cannot see (a number outside `Value`'s range,
            // say) is still rejected here.
            let decoded: Value = serde_json::from_str(tools.get()).map_err(|error| {
                DatasetError::Validation(format!("{origin}: invalid tools JSON: {error}"))
            })?;
            let valid_tools = decoded
                .as_array()
                .is_some_and(|entries| !entries.is_empty() && entries.iter().all(Value::is_object));
            if !valid_tools {
                return Err(DatasetError::Validation(format!(
                    "{origin}: tools must be a non-empty array of objects"
                )));
            }
        }
        let _ = validate_raw_object(self.payload, "payload", origin, true)?;
        let extra_object = validate_raw_object(self.extra, "extra", origin, false)?;
        let mode = AssistantResponseMode::parse(self.assistant_responses.as_ref(), origin)?;
        if mode == AssistantResponseMode::Live {
            if self.messages.is_none() {
                return Err(DatasetError::Validation(format!(
                    "{origin}: assistant_responses='live' is only supported with 'messages'; 'payload', 'text_input', and 'input_length' (synthesized) entries cannot be delta turns"
                )));
            }
            if let Some(extra) = extra_object {
                let mut collisions: Vec<&str> = ["messages", "input"]
                    .into_iter()
                    .filter(|key| extra.contains_key(*key))
                    .collect();
                collisions.sort_unstable();
                if !collisions.is_empty() {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: assistant_responses='live': 'extra' must not contain conversation input keys {collisions:?}; it would overwrite the assembled conversation history at dispatch time"
                    )));
                }
            }
        }
        Ok(mode)
    }
}

/// Enforce the oracle row-type literal on one mooncake record: a row carrying
/// `type` must name this format, an absent field is accepted. The
/// probe path's `can_load` gates the literal for detection; this is the
/// explicit-format check shared by the streaming loader and the row-level
/// validator.
fn check_row_type(kind: Option<&RawValue>, origin: &impl std::fmt::Display) -> Result<()> {
    let Some(kind) = kind else {
        return Ok(());
    };
    if serde_json::from_str::<String>(kind.get()).ok().as_deref() != Some("mooncake_trace") {
        return Err(DatasetError::Validation(format!(
            "{origin}: row type {} is incompatible with the mooncake_trace loader",
            kind.get()
        )));
    }
    Ok(())
}

/// Validate one authored `mooncake_trace` JSONL record with the loader's own
/// decoding, so a caller (`aiperf validate mooncake-trace`) cannot accept a
/// record the streaming loader rejects. `line` is one trimmed
/// record; `origin` labels it in diagnostics.
///
/// `first_record_pending` mirrors the streaming loader's state: when it is
/// `true` and `line` is a lone `_format` header record, the header is validated
/// against this reader and consumed — exactly as the loader's first record does
/// — and the caller passes `false` for every later record. Any other record is
/// validated as a data row via `validate_mooncake_row`.
///
/// Returns `true` when `line` was a consumed `_format` header record (which is
/// metadata, not a data row) and `false` when it was validated as a data row.
///
/// Load-time concerns that are not row rules — the offset/max-isl filters and
/// the live-plus-offset refusal — stay with the loader.
pub fn validate_mooncake_record(
    line: &[u8],
    origin: &impl std::fmt::Display,
    first_record_pending: bool,
) -> Result<bool> {
    if first_record_pending
        && let Ok(value) = serde_json::from_slice::<Value>(line)
        && let Some(header) = trace_format_header(&value)
    {
        let header =
            header.map_err(|error| DatasetError::Validation(format!("{origin}: {error}")))?;
        check_trace_format_header(
            &header,
            origin,
            "mooncake_trace",
            MOONCAKE_TRACE_FORMAT_VERSION,
            SUPPORTED_READER_CAPABILITIES,
        )?;
        return Ok(true);
    }
    validate_mooncake_row(line, origin)?;
    Ok(false)
}

/// Validate one authored `mooncake_trace` data row: the typed decode, the
/// explicit-format `type` literal, and [`MooncakeRaw::validate`] — the loader's
/// own row decoding, so the accepted row set cannot drift from the loader's.
fn validate_mooncake_row(line: &[u8], origin: &impl std::fmt::Display) -> Result<()> {
    let parsed: MooncakeRaw<'_> = match serde_json::from_slice(line) {
        Ok(parsed) => parsed,
        Err(error) => {
            // Match the streaming loader's wording (`process_line`): a line that
            // is not valid JSON at all reports the raw parse error as
            // `invalid JSON`, while a syntactically valid row that fails the
            // typed decode reports `invalid mooncake row`. `Value`, not
            // `&RawValue`: the raw capture is lexical, so it would call an
            // out-of-range or over-nested row syntactically valid.
            return Err(match serde_json::from_slice::<Value>(line) {
                Err(syntax_error) => {
                    DatasetError::Validation(format!("{origin}: invalid JSON: {syntax_error}"))
                }
                Ok(_) => {
                    DatasetError::Validation(format!("{origin}: invalid mooncake row: {error}"))
                }
            });
        }
    };
    check_row_type(parsed.type_field, origin)?;
    parsed.validate(origin)?;
    Ok(())
}

#[async_trait]
impl DatasetLoader for MooncakeTraceDatasetLoader {
    fn name(&self) -> &str {
        "mooncake_trace"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        let Some(value) = &probe.value else {
            return false;
        };
        if value.get("chat_id").is_some()
            || value.get("captureData").is_some()
            || value.get("turns").is_some()
            || crate::dataset::loader::is_speed_bench_row(value)
        {
            return false;
        }
        match trace_format_header(value) {
            // A first-line format header identifies its trace family
            // directly; version and capability enforcement happens at load.
            Some(Ok(header)) => return header.id == "mooncake_trace",
            // A malformed header routes to the family its id still names, so
            // the load fails with the header error instead of a detection
            // failure.
            Some(Err(_)) => {
                return value
                    .get("_format")
                    .and_then(|header| header.get("id"))
                    .and_then(Value::as_str)
                    == Some("mooncake_trace");
            }
            None => {}
        }
        if value.get("assistant_responses").is_some() || value.get("message_mode").is_some() {
            // Explicit response-mode fields identify Mooncake before
            // validation, so malformed values reach Mooncake's validation
            // errors instead of selecting another loader.
            return true;
        }
        // Borrowed decode: detection only reads the probe's shape, so cloning
        // the probed row would deep-copy every authored payload for nothing.
        MooncakeProbe::deserialize(value)
            .ok()
            .is_some_and(|probe| probe.valid())
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // One pass over the source: each line is typed-parsed once, validated,
        // and filtered as it streams in; retained rows carry the owned typed
        // payload into the composer. No whole-file buffer, per-row `Value`
        // tree, or retained wire copy exists on this path.
        //
        // Records are framed into bounded batches so the per-row decode can
        // fan out over the shared pool. The batch is the only thing that
        // changes: every accumulator is still folded in source order by
        // `apply_mooncake_batch`, so row order, the first reported error, the
        // skip counters, and the unknown-key set are byte-identical to the
        // single-record loop.
        let mut load = MooncakeStreamLoad::new();
        let mut source_digest = None;
        match &config.source {
            DatasetSource::Path(path) => {
                let (mut lines, digest) =
                    crate::dataset::loader::file::JsonlLines::open_digesting(path)?;
                let mut line_buffer = Vec::new();
                let shared_path: std::sync::Arc<std::path::Path> =
                    std::sync::Arc::from(path.as_path());
                // The reader reuses `line_buffer`, so a batch owns its line
                // bytes: one memcpy per record, far below the typed decode it
                // lets run off the calling thread.
                let mut batch: Vec<Vec<u8>> = Vec::new();
                let mut origins: Vec<RowOrigin> = Vec::new();
                let mut batch_bytes = 0_usize;
                loop {
                    match lines.next_line(&mut line_buffer) {
                        Ok(Some(line)) => {
                            let record = crate::dataset::loader::trim_jsonl_line(&line_buffer);
                            batch_bytes += record.len();
                            batch.push(record.to_vec());
                            origins.push(RowOrigin::FileLine {
                                path: std::sync::Arc::clone(&shared_path),
                                line,
                            });
                            if batch.len() >= MOONCAKE_DECODE_BATCH_ROWS
                                || batch_bytes >= MOONCAKE_DECODE_BATCH_BYTES
                            {
                                let framed: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                                load.process_batch(&framed, &origins, config)?;
                                batch.clear();
                                origins.clear();
                                batch_bytes = 0;
                            }
                        }
                        Ok(None) => break,
                        Err(error) => {
                            // A read failure after records were already framed
                            // must not preempt a row error in those records:
                            // apply them first, then report the read failure —
                            // the order the single-record loop produced.
                            if !batch.is_empty() {
                                let framed: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                                load.process_batch(&framed, &origins, config)?;
                            }
                            return Err(error);
                        }
                    }
                }
                if !batch.is_empty() {
                    let framed: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                    load.process_batch(&framed, &origins, config)?;
                }
                source_digest = Some(digest.finalize());
            }
            DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
                // The split borrows the source buffer, so a batch is a window
                // of slices and costs no copy.
                let mut batch: Vec<&[u8]> = Vec::new();
                let mut origins: Vec<RowOrigin> = Vec::new();
                let mut batch_bytes = 0_usize;
                for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
                    let line = crate::dataset::loader::trim_jsonl_line(line);
                    if line.is_empty() {
                        continue;
                    }
                    batch_bytes += line.len();
                    batch.push(line);
                    origins.push(RowOrigin::Inline { index });
                    if batch.len() >= MOONCAKE_DECODE_BATCH_ROWS
                        || batch_bytes >= MOONCAKE_DECODE_BATCH_BYTES
                    {
                        load.process_batch(&batch, &origins, config)?;
                        batch.clear();
                        origins.clear();
                        batch_bytes = 0;
                    }
                }
                if !batch.is_empty() {
                    load.process_batch(&batch, &origins, config)?;
                }
            }
            DatasetSource::Inline(value) => {
                let values: &[Value] = match value {
                    Value::Array(values) => values,
                    other => std::slice::from_ref(other),
                };
                for (index, value) in values.iter().enumerate() {
                    let bytes = serde_json::to_vec(value)?;
                    load.process_line(&bytes, RowOrigin::Inline { index }, config)?;
                }
            }
            other => {
                let _ = other;
                return Err(DatasetError::Validation(
                    "remote sources must be consumed by a remote-capable loader".into(),
                ));
            }
        }
        let mut rows = load.finish(config)?;
        if let Some(digest) = source_digest {
            attach_source_scope(&mut rows, &digest);
        }
        Ok(rows)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "MooncakeTraceDatasetLoader",
        },
        id: "mooncake_trace",
        registration_order: 17,
        register: |registry| registry.register_declared(
            "mooncake_trace",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(MooncakeTraceDatasetLoader),
                ::std::sync::Arc::new(MooncakeTraceComposer),
            )
        ),
    }
);

/// One JSON object key that borrows the record unless the authored spelling
/// carries escapes.
///
/// `Cow<'a, str>`'s own `Deserialize` impl always ends up owning a `String`
/// (serde's generic `Cow` impl deserializes `T::Owned`), so a plain
/// `Cow<str>` key allocates once per key per record. The row decode only needs
/// the authored spelling for a match and a diagnostic, so borrowing removes
/// those allocations while an escaped key still decodes to an owned string and
/// stays visible under its decoded spelling.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BorrowedKey<'a>(std::borrow::Cow<'a, str>);

impl<'de: 'a, 'a> Deserialize<'de> for BorrowedKey<'a> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct KeyVisitor;

        impl<'a> serde::de::Visitor<'a> for KeyVisitor {
            type Value = std::borrow::Cow<'a, str>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_borrowed_str<E>(self, value: &'a str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(std::borrow::Cow::Borrowed(value))
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(std::borrow::Cow::Owned(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(std::borrow::Cow::Owned(value))
            }
        }

        deserializer.deserialize_str(KeyVisitor).map(BorrowedKey)
    }
}

impl std::borrow::Borrow<str> for BorrowedKey<'_> {
    fn borrow(&self) -> &str {
        self.0.as_ref()
    }
}

impl AsRef<str> for BorrowedKey<'_> {
    fn as_ref(&self) -> &str {
        self.0.as_ref()
    }
}

/// Records framed into one batch before the decode phase runs.
///
/// A batch must be large enough that the fan-out's fixed cost is amortized
/// over real work and small enough that the retained line bytes plus the
/// decoded rows stay a bounded addition to a load that already retains every
/// kept row. The row cap bounds a narrow corpus; the byte cap bounds a wide
/// one (`messages` carrying a long trajectory).
const MOONCAKE_DECODE_BATCH_ROWS: usize = 1024;

/// Byte ceiling for one batch's retained records.
const MOONCAKE_DECODE_BATCH_BYTES: usize = 32 * 1024 * 1024;

/// One record's outcome from the decode phase, before the ordered apply.
enum MooncakeRowOutcome {
    /// Retained: the owned typed row, ready to push.
    Row(Box<RawRow>),
    /// Dropped by the timestamp window; the apply phase counts it.
    SkippedOffset,
    /// Dropped by the max input-length cap; the apply phase counts it.
    SkippedMaxIsl,
}

/// One record's decode-phase result: its outcome and the unknown top-level
/// keys it authored. Both are folded into the load's accumulators by
/// [`MooncakeStreamLoad::apply_mooncake_batch`], in source order.
struct MooncakeDecodedRow {
    outcome: Result<MooncakeRowOutcome>,
    unknown_keys: HashSet<String>,
}

/// Decode, validate, and filter one record.
///
/// Pure with respect to the load's accumulators: it returns the row, the skip
/// decision, or the error, plus the unknown keys the record authored. This is
/// the whole per-record pipeline; the fan-out changes only which thread runs
/// it, never what it computes.
fn decode_mooncake_record(
    line: &[u8],
    origin: RowOrigin,
    config: &LoadConfig,
) -> MooncakeDecodedRow {
    let mut unknown_keys = HashSet::new();
    let outcome = decode_mooncake_record_outcome(line, origin, config, &mut unknown_keys);
    MooncakeDecodedRow {
        outcome,
        unknown_keys,
    }
}

/// The per-record pipeline body, writing unknown keys into `unknown_keys`.
fn decode_mooncake_record_outcome(
    line: &[u8],
    origin: RowOrigin,
    config: &LoadConfig,
    unknown_keys: &mut HashSet<String>,
) -> Result<MooncakeRowOutcome> {
    // One pass over the record: the typed decode fills the row and records
    // every unknown top-level key, so no second key scan, `HashMap`, or
    // per-row `Value` tree exists on this path.
    let parsed = match decode_mooncake_row(line, unknown_keys) {
        Ok(parsed) => parsed,
        Err(error) => {
            // A line that is not valid JSON at all reports the raw parse
            // error as `invalid JSON`, while a syntactically valid row that
            // fails the typed decode reports `invalid mooncake row`. The
            // extra parse runs only on the error path. `Value`, not
            // `&RawValue`: the raw capture is lexical, so it would call an
            // out-of-range or over-nested row syntactically valid.
            return Err(match serde_json::from_slice::<Value>(line) {
                Err(syntax_error) => {
                    DatasetError::Validation(format!("{origin}: invalid JSON: {syntax_error}"))
                }
                Ok(_) => {
                    DatasetError::Validation(format!("{origin}: invalid mooncake row: {error}"))
                }
            });
        }
    };
    // Explicit-format parity with the oracle's `type: Literal[...]` model:
    // the probe path's can_load gates the literal and this
    // shared check enforces it on the direct stream parse.
    check_row_type(parsed.type_field, &origin)?;
    let mode = parsed.validate(&origin)?;
    if mode == AssistantResponseMode::Live
        && (config.start_offset_ms.is_some() || config.end_offset_ms.is_some())
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: mooncake timestamp offset filtering (start_offset={}, end_offset={}) cannot be combined with assistant_responses='live' entries. Offsets drop individual rows before sessions are assembled, which would silently remove the initial history or preceding turns that later delta rows depend on. Remove the offsets and construct a trace file containing only the complete delta sessions to replay.",
            display_offset(config.start_offset_ms),
            display_offset(config.end_offset_ms)
        )));
    }
    // Oracle `_filter_and_cap_trace` ordering:
    // the offset window counts first, and an offset-skipped row never also
    // counts toward max_isl.
    if !parsed
        .timestamp
        .is_none_or(|timestamp| in_window(timestamp, config))
    {
        return Ok(MooncakeRowOutcome::SkippedOffset);
    }
    if config
        .max_input_tokens
        .is_some_and(|cap| parsed.input_length.is_some_and(|length| length > cap))
    {
        return Ok(MooncakeRowOutcome::SkippedMaxIsl);
    }
    let response_mode = parsed.assistant_responses.is_some().then_some(mode);
    let typed = mooncake_row_from_raw(origin.clone(), parsed, response_mode);
    Ok(MooncakeRowOutcome::Row(Box::new(RawRow {
        source_scope: None,
        value: Value::Null,
        wire: None,
        session_id: None,
        group_key: None,
        typed: Some(crate::dataset::loader::TypedRowPayload::Mooncake(Box::new(
            typed,
        ))),
        origin,
    })))
}

/// Decode one batch of records, preserving source order.
///
/// The parallel leg is an *indexed* `par_iter`, so `collect` reassembles in
/// input order regardless of completion order — the same guarantee
/// [`flush_mooncake_batch`] relies on for its prompt results. The serial leg is
/// the identical closure over `iter`.
fn decode_mooncake_batch(
    lines: &[&[u8]],
    origins: &[RowOrigin],
    config: &LoadConfig,
    parallel: bool,
) -> Vec<MooncakeDecodedRow> {
    debug_assert_eq!(lines.len(), origins.len());
    if parallel {
        use rayon::prelude::*;
        lines
            .par_iter()
            .zip(origins.par_iter())
            .map(|(line, origin)| decode_mooncake_record(line, origin.clone(), config))
            .collect()
    } else {
        lines
            .iter()
            .zip(origins.iter())
            .map(|(line, origin)| decode_mooncake_record(line, origin.clone(), config))
            .collect()
    }
}

/// In-flight state of one streaming mooncake load: the row-accounting report
/// the everything-filtered diagnostic and the filtering summary both read, the
/// unknown-key set, the retained rows with their typed payloads, and the
/// decode fan-out switch.
struct MooncakeStreamLoad {
    rows: Vec<RawRow>,
    accounting: TraceRowAccounting,
    unknown_keys: HashSet<String>,
    first_record_pending: bool,
    parallel_decode: bool,
}

impl MooncakeStreamLoad {
    fn new() -> Self {
        Self::with_fan_out(true)
    }

    /// Construct with an explicit fan-out decision — the seam the parity test
    /// uses to compare both legs in one process, since the environment switch
    /// is read once.
    fn with_fan_out(parallel_decode: bool) -> Self {
        Self {
            rows: Vec::new(),
            accounting: TraceRowAccounting::default(),
            unknown_keys: HashSet::new(),
            first_record_pending: true,
            parallel_decode,
        }
    }

    /// Parse, validate, and filter one record. Validation precedes the row's
    /// own filter decision, so malformed rows and live/offset
    /// misconfiguration fail the load even for rows a window would drop,
    /// matching the validate-all-then-filter contract.
    fn process_line(&mut self, line: &[u8], origin: RowOrigin, config: &LoadConfig) -> Result<()> {
        self.process_batch(&[line], std::slice::from_ref(&origin), config)
    }

    /// Parse, validate, and filter one framed batch in source order.
    ///
    /// The header is consumed on the calling thread before the fan-out: it is
    /// the file's first record only, and decoding it as a row would record
    /// `_format` as an unknown key.
    fn process_batch(
        &mut self,
        lines: &[&[u8]],
        origins: &[RowOrigin],
        config: &LoadConfig,
    ) -> Result<()> {
        debug_assert_eq!(lines.len(), origins.len());
        let mut start = 0;
        if let (Some(first), Some(origin)) = (lines.first(), origins.first())
            && self.consume_format_header(first, origin)?
        {
            start = 1;
        }
        if start == lines.len() {
            return Ok(());
        }
        let decoded = decode_mooncake_batch(
            &lines[start..],
            &origins[start..],
            config,
            self.parallel_decode,
        );
        self.apply_mooncake_batch(decoded)
    }

    /// Consume the first record when it is a lone `_format` header. Returns
    /// `true` when the record was the header and must not be decoded as a row.
    fn consume_format_header(&mut self, line: &[u8], origin: &RowOrigin) -> Result<bool> {
        if !self.first_record_pending {
            return Ok(false);
        }
        self.first_record_pending = false;
        // A first record whose only key is `_format` is the trace-format
        // header: enforce it and consume the record, as the whole-file
        // readers' strip pass does. This is the file's first record only,
        // so its extra `Value` parse never reaches the per-row path.
        if let Ok(value) = serde_json::from_slice::<Value>(line)
            && let Some(header) = trace_format_header(&value)
        {
            // Parse via Value like the probe path (`trace_format_header`)
            // so the error text carries no byte-position suffix.
            let header =
                header.map_err(|error| DatasetError::Validation(format!("{origin}: {error}")))?;
            check_trace_format_header(
                &header,
                origin,
                "mooncake_trace",
                MOONCAKE_TRACE_FORMAT_VERSION,
                SUPPORTED_READER_CAPABILITIES,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Fold one batch's decode results into the load's accumulators in source
    /// order: the first error in source order wins, the skip counters advance
    /// in the order the single-record loop advanced them, and retained rows
    /// keep the source's row order — which `inputs.json` and session grouping
    /// observe.
    fn apply_mooncake_batch(&mut self, decoded: Vec<MooncakeDecodedRow>) -> Result<()> {
        for row in decoded {
            self.unknown_keys.extend(row.unknown_keys);
            match row.outcome? {
                MooncakeRowOutcome::Row(row) => self.rows.push(*row),
                MooncakeRowOutcome::SkippedOffset => self.accounting.offset_skip(),
                MooncakeRowOutcome::SkippedMaxIsl => self.accounting.max_isl_skip(),
            }
        }
        Ok(())
    }

    /// Emit the load's diagnostics and terminal checks in this
    /// order: unknown-key warning, everything-filtered raise, the
    /// oracle's filtering summary, then the implicit-delta warning over
    /// retained rows.
    fn finish(self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let mut keys: Vec<&str> = self.unknown_keys.iter().map(String::as_str).collect();
        keys.sort_unstable();
        if !keys.is_empty() {
            tracing::warn!(
                "Mooncake trace: unrecognized top-level row key(s) {keys:?} are ignored. Check for misspellings of supported keys {MOONCAKE_ROW_KEYS:?}; a semantics-changing field requires the _format header's required_reader_capabilities."
            );
        }
        if self.rows.is_empty() && self.accounting.skipped_offsets() > 0 {
            return Err(trace_everything_filtered(
                config,
                self.accounting.skipped_offsets(),
                self.accounting.skipped_max_isl(),
            ));
        }
        self.accounting.log_filtering(config);
        warn_on_implicit_message_deltas(&self.rows);
        Ok(self.rows)
    }
}

#[derive(Debug, Deserialize)]
struct MooncakeProbe {
    /// Same oracle-lax coercion as the typed row, so auto-detection accepts
    /// what an explicit `mooncake_trace` load accepts.
    #[serde(default, deserialize_with = "lax_option_u64")]
    input_length: Option<u64>,
    #[serde(default)]
    text_input: Option<String>,
    #[serde(default)]
    messages: Option<Value>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    payload: Option<Value>,
    #[serde(default)]
    hash_ids: Option<Value>,
}

impl MooncakeProbe {
    /// Mirror the oracle's `MooncakeTrace.model_validate` probe scope
    /// (`can_load`): beyond exactly-one-mode, the schema refuses hash_ids
    /// without input_length, tools without messages, an empty/non-object
    /// payload, and an empty or role-less messages array — all cheap
    /// per-row shape invariants, so detection agrees with the refusal
    /// outcomes the load then reports.
    fn valid(&self) -> bool {
        let one_mode = [
            self.input_length.is_some(),
            self.text_input.is_some(),
            self.messages.is_some(),
            self.payload.is_some(),
        ]
        .into_iter()
        .filter(|mode| *mode)
        .count()
            == 1;
        if !one_mode {
            return false;
        }
        if self.hash_ids.is_some() && self.input_length.is_none() {
            return false;
        }
        // The oracle schema also requires `tools` to be a non-empty array
        // alongside `messages` (`validate_messages`), typed
        // `list[dict]`, so every entry must be an object (empty objects are
        // permitted).
        if let Some(tools) = &self.tools {
            let valid_tools = self.messages.is_some()
                && tools.as_array().is_some_and(|entries| {
                    !entries.is_empty() && entries.iter().all(Value::is_object)
                });
            if !valid_tools {
                return false;
            }
        }
        if let Some(messages) = &self.messages {
            let valid_messages = messages.as_array().is_some_and(|entries| {
                !entries.is_empty() && entries.iter().all(|entry| entry.get("role").is_some())
            });
            if !valid_messages {
                return false;
            }
        }
        if let Some(payload) = &self.payload {
            let valid_payload = payload.as_object().is_some_and(|object| !object.is_empty());
            if !valid_payload {
                return false;
            }
        }
        true
    }
}

impl Composer for MooncakeTraceComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let trace_scope = TraceScope::of_rows(&rows);
        // Structural synthesis rewrites rows through generic JSON. Rebuild that
        // input from typed rows to preserve the value/wire round trip, then parse
        // the synthesized wire below. Without structural synthesis, retain the
        // typed rows unchanged.
        let rows = if config
            .trace_synthesis
            .as_ref()
            .is_some_and(|synthesis| synthesis.has_structural_transform())
        {
            let rows = rows
                .into_iter()
                .map(|row| match row.typed {
                    Some(crate::dataset::loader::TypedRowPayload::Mooncake(typed)) => {
                        config
                            .trace_prompt_storage
                            .validate_scheduling_hints(&typed)?;
                        mooncake_row_to_value_row(
                            &typed,
                            config.trace_prompt_storage.captures_scheduling_hints(),
                        )
                    }
                    Some(crate::dataset::loader::TypedRowPayload::RawPayload(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received a raw-payload typed row",
                            row.origin
                        )))
                    }
                    Some(crate::dataset::loader::TypedRowPayload::Sharegpt(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received a sharegpt typed row",
                            row.origin
                        )))
                    }
                    Some(
                        crate::dataset::loader::TypedRowPayload::SpeedBench(_)
                        | crate::dataset::loader::TypedRowPayload::SpecBench(_)
                        | crate::dataset::loader::TypedRowPayload::MtBench(_),
                    ) => Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a public-benchmark typed row",
                        row.origin
                    ))),
                    Some(crate::dataset::loader::TypedRowPayload::Bailian(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received a bailian typed row",
                            row.origin
                        )))
                    }
                    Some(crate::dataset::loader::TypedRowPayload::Burst(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received a BurstGPT typed row",
                            row.origin
                        )))
                    }
                    Some(crate::dataset::loader::TypedRowPayload::HfInstruction(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received an hf_instruction_response typed row",
                            row.origin
                        )))
                    }
                    Some(crate::dataset::loader::TypedRowPayload::SageMaker(_))
                    | Some(crate::dataset::loader::TypedRowPayload::SingleTurn(_))
                    | Some(crate::dataset::loader::TypedRowPayload::Baseten(_)) => {
                        Err(DatasetError::Validation(format!(
                            "{}: Mooncake composer received another format's typed row",
                            row.origin
                        )))
                    }
                    None => {
                        let value_wire;
                        let wire = match row.wire.as_deref() {
                            Some(wire) => wire,
                            None => {
                                value_wire = serde_json::to_vec(&row.value)?;
                                &value_wire
                            }
                        };
                        let parsed: MooncakeRaw<'_> = serde_json::from_slice(wire)?;
                        let mode = parsed.validate(&row.origin)?;
                        if config.trace_prompt_storage.captures_scheduling_hints() {
                            let response_mode =
                                parsed.assistant_responses.is_some().then_some(mode);
                            let typed =
                                mooncake_row_from_raw(row.origin.clone(), parsed, response_mode);
                            config
                                .trace_prompt_storage
                                .validate_scheduling_hints(&typed)?;
                        }
                        Ok(row)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            synthesize_mooncake_rows(rows, config)?
        } else {
            rows
        };
        let block_size = format_usize(config, "block_size", 512)?;
        // `--inter-turn-delay-cap-seconds` clamps every recorded delay,
        // matching the oracle's `_delay_cap_tracker.clamp` in
        // `MooncakeTraceDatasetLoader._build_turn`;
        // the tracker also carries the oracle's always-on warning for absurd
        // uncapped delays and its per-load summaries.
        let mut delay_cap = DelayCapTracker::new(
            format_option_f64(config, "inter_turn_delay_cap_seconds")?
                .map(|seconds| seconds * 1000.0),
        );
        let mut prompt_generator = trace_scope.prompt_generator(config, tokenizer)?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::<Conversation>::new();
        let mut positions = HashMap::<SessionId, usize>::new();
        let mut modes = Vec::<Option<MooncakeMode>>::new();
        let mut live_sessions = Vec::<Option<bool>>::new();
        let mut trace_hash_parents =
            Vec::<Option<aiperf_core::segment_store::program::ProgramId>>::new();
        let mut session_turn_counts = Vec::<usize>::new();
        let mut plans = Vec::<MooncakeTurnPlan>::new();
        let mut accounting = TraceRowAccounting::default();

        // The oracle validates rows and assigns generated session ids in file
        // order, then groups them by session in first-appearance order and
        // synthesizes every prompt session by session
        // (`MooncakeTraceDatasetLoader._group_traces`,
        // `BaseTraceDatasetLoader.convert_to_conversations`), so shared
        // corpus-stream draws follow the grouped order, not the file order.
        // Each row is parsed once: the streaming loader's typed channel is
        // consumed here; foreign rows (inline values, synthesized rows) take
        // the generic wire parse.
        let mut grouped = Vec::<Vec<GroupedMooncakeRow>>::new();
        let mut group_index = HashMap::<SessionId, usize>::new();
        for row in rows {
            let row = match row.typed {
                Some(crate::dataset::loader::TypedRowPayload::Mooncake(typed)) => *typed,
                Some(crate::dataset::loader::TypedRowPayload::RawPayload(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a raw-payload typed row",
                        row.origin
                    )));
                }
                Some(crate::dataset::loader::TypedRowPayload::Sharegpt(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a sharegpt typed row",
                        row.origin
                    )));
                }
                Some(
                    crate::dataset::loader::TypedRowPayload::SpeedBench(_)
                    | crate::dataset::loader::TypedRowPayload::SpecBench(_)
                    | crate::dataset::loader::TypedRowPayload::MtBench(_),
                ) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a public-benchmark typed row",
                        row.origin
                    )));
                }
                Some(crate::dataset::loader::TypedRowPayload::Bailian(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a bailian typed row",
                        row.origin
                    )));
                }
                Some(crate::dataset::loader::TypedRowPayload::Burst(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received a BurstGPT typed row",
                        row.origin
                    )));
                }
                Some(crate::dataset::loader::TypedRowPayload::HfInstruction(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received an hf_instruction_response typed row",
                        row.origin
                    )));
                }
                Some(crate::dataset::loader::TypedRowPayload::SageMaker(_))
                | Some(crate::dataset::loader::TypedRowPayload::SingleTurn(_))
                | Some(crate::dataset::loader::TypedRowPayload::Baseten(_)) => {
                    return Err(DatasetError::Validation(format!(
                        "{}: Mooncake composer received another format's typed row",
                        row.origin
                    )));
                }
                None => {
                    let wire = row.wire.as_ref().ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "{}: trace wire bytes were not retained",
                            row.origin
                        ))
                    })?;
                    let parsed: MooncakeRaw<'_> = serde_json::from_slice(wire)?;
                    let mode = parsed.validate(&row.origin)?;
                    let response_mode = parsed.assistant_responses.is_some().then_some(mode);
                    mooncake_row_from_raw(row.origin.clone(), parsed, response_mode)
                }
            };
            let session_id = row
                .session_id
                .as_deref()
                .map(SessionId::from)
                .unwrap_or_else(|| session_ids.next_id());
            let grouped_row = GroupedMooncakeRow {
                row,
                session_id: session_id.clone(),
            };
            match group_index.get(&session_id).copied() {
                Some(index) => grouped[index].push(grouped_row),
                None => {
                    group_index.insert(session_id, grouped.len());
                    grouped.push(vec![grouped_row]);
                }
            }
        }

        for GroupedMooncakeRow {
            row: mut parsed,
            session_id,
        } in grouped.into_iter().flatten()
        {
            let position = match positions.get(&session_id).copied() {
                Some(position) => position,
                None => {
                    let position = conversations.len();
                    conversations.push(Conversation::new(session_id.clone()));
                    positions.insert(session_id, position);
                    modes.push(None);
                    live_sessions.push(None);
                    trace_hash_parents.push(None);
                    session_turn_counts.push(0);
                    position
                }
            };
            config
                .trace_prompt_storage
                .validate_scheduling_hints(&parsed)?;
            config.trace_prompt_storage.capture_scheduling_hints(
                &parsed,
                &conversations[position].session_id,
                session_turn_counts[position],
            )?;
            let mode = if parsed.payload.is_some() {
                MooncakeMode::Payload
            } else if parsed.messages.is_some() {
                MooncakeMode::Messages
            } else {
                MooncakeMode::Delta
            };
            if let Some(previous) = modes[position]
                && previous != mode
            {
                return Err(DatasetError::Validation(format!(
                    "mooncake session {:?} mixes {previous:?} and {mode:?} input modes",
                    conversations[position].session_id.as_str()
                )));
            }
            modes[position] = Some(mode);
            if mode == MooncakeMode::Messages {
                let live = parsed.response_mode == Some(AssistantResponseMode::Live);
                if let Some(previous) = live_sessions[position]
                    && previous != live
                {
                    return Err(DatasetError::Validation(format!(
                        "mooncake session {:?} mixes assistant_responses='live' and assistant_responses='recorded' rows (omitted assistant_responses defaults to 'recorded'); each session must use exactly one assistant_responses value. Mark every `messages` entry in the session with assistant_responses='live' or none of them.",
                        conversations[position].session_id.as_str()
                    )));
                }
                live_sessions[position] = Some(live);
            }
            // A row with `input_length` but no authored `hash_ids` has no trace
            // identity to defer token synthesis to. Under native materialized
            // storage, leaving `trace_hash_ids` `None` lets
            // `TraceHashAwareRequestMaterializer` use the real generated prompt
            // stored by the Delta-mode branch (`stores_generated_prompt` is
            // true for empty ids). Hosted storage instead retains lengths only.
            // Interning an empty-hash-ids handle would route the row into trace-
            // hash dispatch, where zero ids can synthesize zero tokens for a
            // positive `input_length`.
            // The intern itself defers to the apply phase so every store
            // mutation happens in row order there. The authored ids move into
            // the plan after the body is planned, so no clone is needed.
            let mut dedup_key = None;
            let mut turn = Turn {
                timestamp_ms: parsed.timestamp,
                delay_ms: delay_cap.clamp(parsed.delay),
                max_tokens: accounting
                    .cap_trace_output(parsed.output_length, config.max_output_tokens),
                ..Turn::default()
            };
            // Authored-input token counting is pure (it consumes no shared RNG
            // draw) and is the dominant cost of a `messages`/`payload` corpus:
            // a Mooncake HF trajectory records the whole prefix before every
            // assistant boundary, so counting each record inline re-encodes the
            // same prefix once per boundary on one thread. It therefore defers
            // to the parallel phase, exactly like generated prompt decode. The
            // apply pass installs the counts in row order before finalizing.
            // `mode` is derived from these same fields above: payload first,
            // then messages, otherwise delta.
            let (body, prompt) = match (parsed.payload, parsed.messages) {
                (Some(payload), _) => (MooncakeBodyPlan::Payload(payload), None),
                (None, Some(messages)) => {
                    if parsed.response_mode == Some(AssistantResponseMode::Live)
                        && session_turn_counts[position] > 0
                    {
                        let items: Vec<Value> = serde_json::from_str(messages.get())?;
                        if items.iter().any(|item| {
                            item.get("role").and_then(Value::as_str) == Some("assistant")
                        }) {
                            return Err(DatasetError::Validation(format!(
                                "mooncake live session {:?} has a recorded assistant in a delta row; only first-row history may contain recorded assistants",
                                conversations[position].session_id.as_str()
                            )));
                        }
                    }
                    let tools = parsed.tools;
                    (MooncakeBodyPlan::Messages { messages, tools }, None)
                }
                (None, None) => {
                    // `validate` admits a delta row only with `input_length`
                    // or `text_input`; only the numeric-length branches read it,
                    // so the refusal is built only there.
                    let delta_input_length = || {
                        parsed.input_length.ok_or_else(|| {
                            DatasetError::Validation(format!(
                                "{}: mooncake delta row has no input_length",
                                parsed.origin
                            ))
                        })
                    };
                    if parsed.text_input.is_some()
                        || config
                            .trace_prompt_storage
                            .stores_generated_prompt(&parsed.hash_ids)
                    {
                        // Shared tail draws and hash-size checks stay ordered;
                        // independent hash offsets, corpus token assembly, and
                        // decode/encode defer to the parallel phase.
                        // `input_length`-only rows keep their RNG-coupled
                        // decode-to-length correction inline.
                        let origin_wrap = |error: DatasetError| match error {
                            DatasetError::Validation(message) => {
                                DatasetError::Validation(format!("{}: {message}", parsed.origin))
                            }
                            other => other,
                        };
                        let work = match parsed.text_input {
                            Some(text) => PromptWork::Encode(text),
                            None if parsed.hash_ids.is_empty() => PromptWork::Ready(
                                prompt_generator
                                    .generate(
                                        delta_input_length()? as usize,
                                        &parsed.hash_ids,
                                        block_size,
                                    )
                                    .map_err(origin_wrap)?,
                            ),
                            // The text path keeps separator/special tokens, so
                            // the raw dispatch path's EOS-scrubbed
                            // `generate_token_ids` is never used here.
                            None => {
                                let input_length = delta_input_length()? as usize;
                                // Hash ids covering the whole input length mean
                                // no sampled tail, so the prompt consumes no
                                // shared RNG draw and is a pure function of the
                                // authored content. Identical rows in this
                                // batch can share one decode and one interned
                                // segment; the key only buckets candidates, and
                                // the batch pass compares the full id lists.
                                if input_length <= parsed.hash_ids.len().saturating_mul(block_size)
                                {
                                    dedup_key = Some((
                                        input_length,
                                        mooncake_hash_id_fingerprint(&parsed.hash_ids),
                                    ));
                                }
                                match prompt_generator
                                    .plan_text_generation(
                                        input_length,
                                        &parsed.hash_ids,
                                        block_size,
                                    )
                                    .map_err(origin_wrap)?
                                {
                                    Some(pending) => PromptWork::Decode(pending),
                                    None => PromptWork::Ready(
                                        prompt_generator
                                            .generate(input_length, &parsed.hash_ids, block_size)
                                            .map_err(origin_wrap)?,
                                    ),
                                }
                            }
                        };
                        (MooncakeBodyPlan::Delta, Some(work))
                    } else {
                        turn.input_tokens = Some(delta_input_length()?);
                        (MooncakeBodyPlan::Delta, None)
                    }
                }
            };
            // Move the authored hash ids into the plan (no clone): the body
            // planning above is their last read.
            let trace_hash_ids = if parsed.input_length.is_some() && !parsed.hash_ids.is_empty() {
                Some(std::mem::take(&mut parsed.hash_ids))
            } else {
                None
            };
            session_turn_counts[position] += 1;
            plans.push(MooncakeTurnPlan {
                position,
                origin: parsed.origin,
                turn,
                trace_hash_ids,
                body,
                prompt,
                dedup_key,
                reuse: None,
                extra: parsed.extra,
            });
            if plans.len() >= MOONCAKE_COMPOSE_BATCH_ROWS {
                flush_mooncake_batch(
                    &mut plans,
                    segments,
                    programs,
                    tokenizer,
                    &mut finalizer,
                    &mut conversations,
                    &mut trace_hash_parents,
                    block_size,
                    config.inline_message_lowerer.as_deref(),
                    config.trace_prompt_storage.measures_preparation_time(),
                )?;
            }
        }

        // Flush the tail batch.
        flush_mooncake_batch(
            &mut plans,
            segments,
            programs,
            tokenizer,
            &mut finalizer,
            &mut conversations,
            &mut trace_hash_parents,
            block_size,
            config.inline_message_lowerer.as_deref(),
            config.trace_prompt_storage.measures_preparation_time(),
        )?;
        // Row-authored response modes derive each session's stamp: live
        // messages sessions thread live replies between rows, while recorded
        // messages and payload sessions replay verbatim. An authored
        // run-level context mode that contradicts the row-derived mode is a
        // hard error rather than a silent override. Live sessions also carry
        // their delta lineage past mode resolution so fixed-schedule
        // timestamp-offset windows can reject them even when an identical
        // authored mode suppresses the per-conversation stamp below.
        for ((conversation, mode), live) in conversations.iter_mut().zip(modes).zip(live_sessions) {
            if live == Some(true) {
                conversation.has_live_delta_rows = true;
            }
            let derived = match (mode, live) {
                (Some(MooncakeMode::Messages), Some(true)) => {
                    Some(ConversationContextMode::DeltasWithoutResponses)
                }
                (Some(MooncakeMode::Messages | MooncakeMode::Payload), _) => {
                    Some(ConversationContextMode::MessageArrayWithResponses)
                }
                _ => None,
            };
            let Some(derived) = derived else {
                continue;
            };
            match config.authored_context_mode {
                Some(authored) if authored != derived => {
                    return Err(DatasetError::Validation(format!(
                        "mooncake session {:?} row content requires context mode {}, which conflicts with the authored context mode {}; remove --context-mode or adjust assistant_responses to match",
                        conversation.session_id.as_str(),
                        derived.wire_name(),
                        authored.wire_name(),
                    )));
                }
                // An identical authored mode already resolves at the dataset
                // level, so no per-conversation stamp is needed.
                Some(_) => {}
                None => conversation.context_mode = Some(derived),
            }
        }
        accounting.log_capping(config.max_output_tokens);
        delay_cap.log_summary();
        Ok(conversations)
    }
}

/// One validated mooncake row with its resolved session, kept in the
/// session-grouped order the oracle synthesizes prompts in.
struct GroupedMooncakeRow {
    row: MooncakeRow,
    session_id: SessionId,
}

/// Rows per compose flush. Bounds in-flight prompt material (assembled tokens
/// plus decoded text awaiting interning) to one batch instead of the whole
/// dataset. Plan, parallel decode, and apply all run in row order within and
/// across batches, so output is identical to an unbatched compose. Tests run
/// with a tiny batch so every multi-row case crosses batch boundaries.
const MOONCAKE_COMPOSE_BATCH_ROWS: usize = if cfg!(test) { 8 } else { 1024 };

struct PreparedMooncakePrompt {
    token_count: usize,
    text: String,
    wires: Option<smallvec::SmallVec<[Bytes; 1]>>,
}

/// Fingerprint of a row's authored hash identities, used only to bucket
/// candidate duplicates within one compose batch. A collision is resolved by
/// comparing the full id lists, so this is never the identity itself.
fn mooncake_hash_id_fingerprint(hash_ids: &[i64]) -> u64 {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hash_ids.hash(&mut hasher);
    hasher.finish()
}

// Match resolve_turn's stored-text projection before lowering, retaining only
// the exact dispatch wire. Failed lowering keeps text for the same dispatch error.
fn prepare_mooncake_prompt(
    generated: crate::dataset::synthesis::prompt::GeneratedPrompt,
    inline_message_lowerer: Option<&dyn TurnMessageLowerer>,
) -> PreparedMooncakePrompt {
    let token_count = generated.tokens.len();
    let mut text = generated.text;
    let mut wires = None;
    if let Some(lowerer) = inline_message_lowerer {
        let mut endpoint_turn = aiperf_core::endpoints::models::Turn {
            texts: vec![aiperf_core::endpoints::models::Media {
                name: "text".into(),
                contents: vec![std::mem::take(&mut text)],
                uuids: Vec::new(),
            }],
            ..Default::default()
        };
        match lowerer.lower_turn(&endpoint_turn) {
            Ok(lowered) => wires = Some(lowered),
            // Let dispatch retry the original text and report the lowering error.
            Err(_) => {
                text = endpoint_turn
                    .texts
                    .pop()
                    .and_then(|media| media.contents.into_iter().next())
                    .unwrap_or_default();
            }
        }
    }
    PreparedMooncakePrompt {
        token_count,
        text,
        wires,
    }
}

/// One plan's parallel-phase results, indexed by its position in the batch:
/// its prepared prompt (when it had deferred prompt work) and its
/// authored-body token counts (when it had a `messages`/`payload` body).
type MooncakeParallelResult = (
    usize,
    Option<Result<PreparedMooncakePrompt>>,
    Option<Result<MooncakeBodyCount>>,
);

/// One row of a parallel work item: its absolute index in the batch and the
/// plan it owns.
type MooncakeIndexedPlan = (usize, MooncakeTurnPlan);

/// One work item's output: the per-row results it produced and every plan it
/// took, each tagged with the row index it must be restored to.
type MooncakeGroupOutcome = (Vec<MooncakeParallelResult>, Vec<MooncakeIndexedPlan>);

/// Authored-input token counts for one `messages`/`payload` row.
struct MooncakeBodyCount {
    /// Tokens the extracted tool texts contribute.
    tool_tokens: u64,
    /// Tokens the extracted non-tool input texts contribute.
    input_tokens: u64,
}

/// Retained-entry and retained-byte bounds on one batch's session memos.
///
/// A memo entry is one distinct authored text and its count. The entry bound
/// alone is the wrong shape: the corpus that motivates this memo has short
/// texts, so a million entries retain far fewer bytes than the byte bound
/// allows, while a text-heavy corpus reaches the byte bound with far fewer
/// entries. Both are enforced, and the byte bound is the one that binds on the
/// measured corpus.
///
/// One budget is shared by every session memo in a batch, because concurrent
/// sessions would otherwise multiply the retained peak by the pool width.
/// Admission past saturation is refused, not fatal: the text is still encoded,
/// only not retained, so the count is unchanged and a large supported dataset
/// is never rejected for its size.
const MAX_MOONCAKE_MEMO_ENTRIES: usize = 1 << 20;
const MAX_MOONCAKE_MEMO_BYTES: usize = 64 * 1024 * 1024;

/// Batch-wide admission budget for the per-session token memos.
///
/// Groups run on rayon workers concurrently, so the counters are shared rather
/// than per group. A reservation is added before it is checked and released if
/// it overruns, which bounds the total to the limits plus at most one in-flight
/// reservation per worker — the overshoot is transient and never retained.
#[derive(Default)]
struct MooncakeMemoBudget {
    entries: AtomicUsize,
    retained_bytes: AtomicUsize,
}

impl MooncakeMemoBudget {
    /// Reserve one entry retaining `key_bytes` of key plus its count.
    ///
    /// Returns `false` when either bound would be exceeded, after releasing
    /// whatever it reserved.
    fn admit(&self, key_bytes: usize) -> bool {
        let entry_bytes = key_bytes.saturating_add(std::mem::size_of::<u64>());
        let entries = self.entries.fetch_add(1, Ordering::Relaxed) + 1;
        if entries > MAX_MOONCAKE_MEMO_ENTRIES {
            self.entries.fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        let retained = self
            .retained_bytes
            .fetch_add(entry_bytes, Ordering::Relaxed)
            + entry_bytes;
        if retained > MAX_MOONCAKE_MEMO_BYTES {
            self.retained_bytes
                .fetch_sub(entry_bytes, Ordering::Relaxed);
            self.entries.fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        true
    }
}

/// Per-session memo of one authored text's token count.
///
/// A `mooncake_hf` trajectory records the whole message prefix before every
/// assistant boundary, so a session's rows are nested prefixes: the same
/// message text is counted once per boundary that follows it. The count is a
/// pure function of the text, so a memo turns that quadratic re-encode into one
/// encode per distinct text.
///
/// The parallel phase hands one memo to each session's rows, so every text in
/// the trajectory is encoded once. A per-worker memo was measured to hit only
/// about a third of the re-encodes, because a worker's jobs are scattered
/// across sessions; grouping a session's rows onto one unit is what lets the
/// memo see the nested prefixes it exists for.
///
/// Only tokenizers that prove immutable, deterministic counts are admitted at
/// all — see [`mooncake_counts_are_memoizable`]. Insertion is additionally
/// bounded by the batch's [`MooncakeMemoBudget`], so a deep session cannot
/// retain an unbounded table.
struct MooncakeTokenCache<'a> {
    counts: HashMap<Box<str>, u64>,
    budget: &'a MooncakeMemoBudget,
}

impl<'a> MooncakeTokenCache<'a> {
    fn new(budget: &'a MooncakeMemoBudget) -> Self {
        Self {
            counts: HashMap::new(),
            budget,
        }
    }

    /// Retain `text`'s count when the batch budget admits it.
    ///
    /// A refused insertion costs one encode that a later identical text repeats,
    /// which is exactly the uncached behavior; it never changes a count.
    fn insert(&mut self, text: &str, tokens: u64) {
        if !self.budget.admit(text.len()) {
            return;
        }
        self.counts.insert(text.into(), tokens);
    }
}

/// Whether this tokenizer's counts may be memoized for one batch.
///
/// A cached count replaces an encoding that a stateful or stochastic tokenizer
/// could answer differently on a later call, so the memo is only sound for a
/// backend that proves immutable, deterministic counts. `TextTokenizer` already
/// carries that proof: [`TextTokenizer::create_preparation_counts`] returns
/// `Some` only for a concrete, immutable, deterministic count implementation,
/// and unknown, stateful, remote and count-override backends default to `None`.
/// Its contract is explicit that an encoding corpus key alone does not
/// authorize count reuse, so this is the signal to consult — not
/// `corpus_cache_key` or `create_encoder`.
///
/// Without the opt-in, every text is encoded directly on each request.
fn mooncake_counts_are_memoizable(tokenizer: &dyn TextTokenizer) -> bool {
    tokenizer.create_preparation_counts().is_some()
}

/// Split one batch's rows into parallel work items for the count phase.
///
/// `rows` is each row's `(session position, needs_token_count)`. The result is
/// one `(shares_session_memo, row_indices)` per work item, with absolute row
/// indices, so an item need not be a contiguous range.
///
/// A session's rows are nested prefixes, so the memo only pays off when one
/// unit sees all of them. Rows that consult the memo therefore share one item
/// per session, wherever they sit in the batch. A row that needs no count gains
/// nothing from the memo, so it stays its own item and keeps the per-row
/// parallelism grouping would otherwise take away — that is the whole point of
/// separating it. With `memoize_counts` false nothing is grouped, which is
/// exactly the one-work-item-per-row scheduling.
fn mooncake_parallel_groups(
    rows: &[(usize, bool)],
    memoize_counts: bool,
) -> Vec<(bool, Vec<usize>)> {
    let mut groups: Vec<(bool, Vec<usize>)> = Vec::new();
    let mut session_group: HashMap<usize, usize> = HashMap::new();
    for (index, &(position, needs_count)) in rows.iter().enumerate() {
        if !(memoize_counts && needs_count) {
            groups.push((false, vec![index]));
            continue;
        }
        match session_group.get(&position) {
            Some(&group) => groups[group].1.push(index),
            None => {
                session_group.insert(position, groups.len());
                groups.push((true, vec![index]));
            }
        }
    }
    groups
}

/// Count `text`, reusing the session memo's count when it has one.
///
/// The value is exactly `encode(text).len()`, so a hit and a miss produce the
/// same count. `cache` is `None` for a tokenizer without the deterministic-count
/// opt-in, and then every call encodes.
fn cached_token_count(
    text: &str,
    tokenizer: &dyn TextTokenizer,
    cache: &mut Option<MooncakeTokenCache<'_>>,
) -> Result<u64> {
    let Some(cache) = cache.as_mut() else {
        return Ok(tokenizer.count(text)? as u64);
    };
    if let Some(tokens) = cache.counts.get(text) {
        return Ok(*tokens);
    }
    let tokens = tokenizer.count(text)? as u64;
    cache.insert(text, tokens);
    Ok(tokens)
}

/// Count one authored `messages`/`payload` body's input tokens.
///
/// Pure: it consumes no shared RNG draw and reads only the row's own retained
/// bytes, so it runs on the parallel phase's workers. Row order determines
/// count order. `cache`
/// memoizes per-text counts across the rows of one session; it is `None` for a
/// tokenizer that has not opted into deterministic count reuse.
fn count_mooncake_body(
    body: &MooncakeBodyPlan,
    tokenizer: &dyn TextTokenizer,
    cache: &mut Option<MooncakeTokenCache<'_>>,
) -> Result<MooncakeBodyCount> {
    match body {
        MooncakeBodyPlan::Payload(payload) => {
            let value: Value = serde_json::from_str(payload.get())?;
            Ok(MooncakeBodyCount {
                tool_tokens: 0,
                input_tokens: input_tokens_cached(&value, tokenizer, cache)?,
            })
        }
        MooncakeBodyPlan::Messages { messages, tools } => {
            let body = message_payload(messages, tools.as_deref())?;
            // Only the token texts are read here, so the chat-template view
            // `extract_payload` also rebuilds is not built at all: a recorded
            // trajectory repeats its whole prefix once per assistant boundary,
            // and that discarded rebuild ran over every one of them.
            let extracted = extract_payload_texts(&body);
            let tool_tokens = extracted.tool_texts.iter().try_fold(0_u64, |count, text| {
                add_tokens_cached(count, text, tokenizer, cache)
            })?;
            Ok(MooncakeBodyCount {
                tool_tokens,
                input_tokens: input_tokens_excluding_tools_cached(&extracted, tokenizer, cache)?,
            })
        }
        MooncakeBodyPlan::Delta => Ok(MooncakeBodyCount {
            tool_tokens: 0,
            input_tokens: 0,
        }),
    }
}

/// Run the parallel-decode and apply phases for one batch of plans, in row
/// order, then drain it. All cross-row state (conversations, parent chains,
/// the finalizer's RNG streams) is shared across batches, so batched output
/// is identical to a single flush of the whole dataset.
#[allow(clippy::too_many_arguments)]
fn flush_mooncake_batch(
    plans: &mut Vec<MooncakeTurnPlan>,
    segments: &mut LayeredSegmentBuilder,
    programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
    tokenizer: &dyn TextTokenizer,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    conversations: &mut [Conversation],
    trace_hash_parents: &mut [Option<aiperf_core::segment_store::program::ProgramId>],
    block_size: usize,
    inline_message_lowerer: Option<&dyn TurnMessageLowerer>,
    measure_preparation_time: bool,
) -> Result<()> {
    // Native diagnostics retain their measured duration; hosted acquisition
    // explicitly opts out instead of depending on ambient logging filters.
    let started = measure_preparation_time.then(std::time::Instant::now);
    // Fold identical authored prompts within this batch onto one plan: a row
    // whose hash ids cover the whole input length has a prompt that is a pure
    // function of the authored content, so decoding it again only reproduces
    // bytes the segment store already content-addresses to one handle. The
    // duplicate's work is dropped here; it reuses the first plan's prepared
    // prompt in the apply phase.
    {
        let mut first_by_key = HashMap::<(usize, u64), Vec<usize>>::new();
        for index in 0..plans.len() {
            let Some(key) = plans[index].dedup_key else {
                continue;
            };
            let hash_ids = plans[index].trace_hash_ids.as_deref().unwrap_or_default();
            let bucket = first_by_key.entry(key).or_default();
            match bucket.iter().copied().find(|&first| {
                plans[first].trace_hash_ids.as_deref().unwrap_or_default() == hash_ids
            }) {
                Some(first) => {
                    plans[index].prompt = None;
                    plans[index].reuse = Some(first);
                }
                None => bucket.push(index),
            }
        }
    }
    // Resolve unique hash offsets once, off the ordered planning thread.
    crate::dataset::synthesis::prompt::PendingTextPrompt::prepare_batch(plans.iter().filter_map(
        |plan| match &plan.prompt {
            Some(PromptWork::Decode(pending)) => Some(pending),
            _ => None,
        },
    ))?;
    if let Some(started) = started {
        tracing::debug!(
            phase = "mooncake-hash-offset-stage",
            rows = plans.len(),
            seconds = started.elapsed().as_secs_f64(),
            "mooncake batch hash offsets prepared"
        );
    }
    // Parallel phase: generate prompts, render independent message wires, and
    // count authored `messages`/`payload` input tokens. Indexed collection
    // preserves row order, including the first error reported by the apply
    // phase.
    let mut prompt_results: Vec<Option<Result<PreparedMooncakePrompt>>> =
        std::iter::repeat_with(|| None).take(plans.len()).collect();
    let mut body_count_results: Vec<Option<Result<MooncakeBodyCount>>> =
        std::iter::repeat_with(|| None).take(plans.len()).collect();
    {
        use rayon::prelude::*;
        // State the authored encode total once, before the first encode, so a
        // cold build whose batch repays the tokenizer's one-time encode-path
        // preparation publishes it here instead of running every message text
        // on the unprepared path. The stated total is the authored JSON bytes
        // (plus literal `text_input` bytes), an upper bound on the text the
        // extraction encodes; the seam owns the break-even. The width is the
        // pool this phase actually uses.
        let encode_bytes: usize = plans
            .iter()
            .map(|plan| {
                plan.authored_body_bytes()
                    + match &plan.prompt {
                        Some(PromptWork::Encode(text)) => text.len(),
                        _ => 0,
                    }
            })
            .sum();
        if encode_bytes > 0 {
            tokenizer.prepare_batch_for(encode_bytes, rayon::current_num_threads());
        }
        // Group the batch's plans by session, but only the rows that actually
        // consult the token memo. A session's rows are nested prefixes, so the
        // memo only pays off when one unit sees all of them; a worker-scoped
        // memo hit only about a third of the re-encodes because rayon scatters a
        // worker's jobs across sessions. Grouping is worth that loss only for
        // rows it can memoize: a row whose body needs no count gains nothing
        // from the memo, so it stays its own work item and keeps the per-row
        // parallelism grouping would otherwise take away. Without the
        // deterministic-count opt-in no row is grouped at all.
        let memo_budget = MooncakeMemoBudget::default();
        let memoize_counts = mooncake_counts_are_memoizable(tokenizer);
        let taken = std::mem::take(plans);
        let batch_len = prompt_results.len();
        let layout: Vec<(usize, bool)> = taken
            .iter()
            .map(|plan| (plan.position, plan.body.needs_token_count()))
            .collect();
        let mut slots: Vec<Option<MooncakeTurnPlan>> = taken.into_iter().map(Some).collect();
        let groups: Vec<(bool, Vec<MooncakeIndexedPlan>)> =
            mooncake_parallel_groups(&layout, memoize_counts)
                .into_iter()
                .map(|(counted, indices)| {
                    let group = indices
                        .into_iter()
                        .map(|index| {
                            #[expect(
                                clippy::expect_used,
                                reason = "invariant: mooncake_parallel_groups partitions the row indices, so each slot is taken once"
                            )]
                            let plan = slots[index]
                                .take()
                                .expect("each row index appears in exactly one group");
                            (index, plan)
                        })
                        .collect();
                    (counted, group)
                })
                .collect();
        let processed: Vec<MooncakeGroupOutcome> = groups
            .into_par_iter()
            .map(|(counted, group)| {
                // One memo per session: every message text in the trajectory is
                // encoded once, however many later boundaries repeat it. A group
                // that cannot use the memo gets none.
                let mut cache = counted.then(|| MooncakeTokenCache::new(&memo_budget));
                let mut results = Vec::with_capacity(group.len());
                let mut plans_out = Vec::with_capacity(group.len());
                for (index, mut plan) in group {
                    let prompt = plan.prompt.take();
                    let count = plan
                        .body
                        .needs_token_count()
                        .then(|| count_mooncake_body(&plan.body, tokenizer, &mut cache));
                    if prompt.is_some() || count.is_some() {
                        let prompt = prompt.map(|work| match work {
                            PromptWork::Decode(pending) => {
                                pending.decode(tokenizer).map(|generated| {
                                    prepare_mooncake_prompt(generated, inline_message_lowerer)
                                })
                            }
                            PromptWork::Encode(text) => tokenizer
                                .encode(&text)
                                .map(
                                    |tokens| crate::dataset::synthesis::prompt::GeneratedPrompt {
                                        text,
                                        tokens,
                                    },
                                )
                                .map_err(DatasetError::from)
                                .map(|generated| {
                                    prepare_mooncake_prompt(generated, inline_message_lowerer)
                                }),
                            PromptWork::Ready(generated) => {
                                Ok(prepare_mooncake_prompt(generated, inline_message_lowerer))
                            }
                        });
                        results.push((index, prompt, count));
                    }
                    plans_out.push((index, plan));
                }
                (results, plans_out)
            })
            .collect();
        // Scatter each result and each plan back to its row index, so the apply
        // phase sees exactly the ungrouped batch in its original order. A group
        // need not be a contiguous range — an uncounted row splits
        // its session's range — so plans are restored by index, not by group
        // order.
        let mut restored: Vec<Option<MooncakeTurnPlan>> =
            std::iter::repeat_with(|| None).take(batch_len).collect();
        for (results, group_plans) in processed {
            for (index, prompt, count) in results {
                prompt_results[index] = prompt;
                body_count_results[index] = count;
            }
            for (index, plan) in group_plans {
                restored[index] = Some(plan);
            }
        }
        for plan in restored {
            plans.push(plan.ok_or_else(|| {
                internal_invariant("a Mooncake plan belongs to no parallel group")
            })?);
        }
    }

    // Apply phase: every segment-store intern in row order, then the
    // finalizer's own RNG consumers in row order — both identical to a
    // fully sequential compose. `applied` retains each row's prepared prompt
    // so a duplicate later in the batch can reuse it without a second decode.
    let plan_count = plans.len();
    let mut applied: Vec<Option<std::sync::Arc<PreparedMooncakePrompt>>> =
        std::iter::repeat_with(|| None).take(plan_count).collect();
    for (index, plan) in plans.drain(..).enumerate() {
        let MooncakeTurnPlan {
            position,
            origin,
            mut turn,
            trace_hash_ids,
            body,
            prompt: _,
            dedup_key: _,
            reuse,
            extra,
        } = plan;
        if let Some(hash_ids) = trace_hash_ids {
            let handle = segments.intern_trace_hash_ids(&hash_ids, block_size)?;
            let program = programs.node(
                trace_hash_parents[position],
                &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(handle)],
                0,
                0,
                segments,
            )?;
            trace_hash_parents[position] = Some(program);
            turn.trace_hash_ids = Some(program);
        }
        match body {
            MooncakeBodyPlan::Payload(payload) => {
                // `intern_raw` copies the bytes into the chunk arena, so the
                // borrowed `&str` is passed straight through instead of first
                // building an owned `Bytes` copy of the same body. The
                // `RawValue` outlives the call.
                let handle = segments.intern_raw(payload.get())?;
                turn.body = Turn::dispatch_body(Some(handle), None, &[]);
            }
            MooncakeBodyPlan::Messages { messages, tools } => {
                turn.raw_messages = Some(segments.intern_raw(messages.get())?);
                if let Some(tools) = tools {
                    turn.tools = Some(segments.intern_raw(tools.get())?);
                }
            }
            MooncakeBodyPlan::Delta => {
                let prepared = match reuse {
                    // The first occurrence precedes this row in apply order and
                    // succeeded, or the loop already returned its error.
                    Some(first) => Some(applied[first].clone().ok_or_else(|| {
                        internal_invariant("a reused prompt's first occurrence was not applied")
                    })?),
                    None => match prompt_results[index].take() {
                        Some(result) => {
                            // Name the trace row whose prompt failed,
                            // matching the load-time errors that already carry
                            // the row origin (`{origin}: invalid mooncake row`).
                            let generated = result.map_err(|error| match error {
                                DatasetError::Validation(message) => {
                                    DatasetError::Validation(format!("{}: {message}", origin))
                                }
                                other => other,
                            })?;
                            let prepared = std::sync::Arc::new(generated);
                            applied[index] = Some(std::sync::Arc::clone(&prepared));
                            Some(prepared)
                        }
                        None => None,
                    },
                };
                if let Some(prepared) = prepared {
                    let token_count = prepared.token_count;
                    turn.input_tokens = Some(token_count as u64);
                    if let Some(wires) = prepared.wires.as_ref() {
                        for wire in wires {
                            let handle =
                                segments.intern_message("user", wire, Vec::<u32>::new())?;
                            turn.body.push(handle);
                        }
                        turn.body_is_lowered = !turn.body.is_empty();
                        turn.lowered_from_text = turn.body_is_lowered;
                    } else {
                        let handle = segments.intern_text_str(
                            "user",
                            &prepared.text,
                            u32::try_from(token_count).map_err(|_| {
                                crate::dataset::error::DatasetError::Validation(
                                    "text token count exceeds u32".into(),
                                )
                            })?,
                        )?;
                        turn.content.push(crate::dataset::model::ContentGroup {
                            kind: aiperf_core::segment_store::segment::MediaKind::Text,
                            name: "text".into(),
                            handles: smallvec![handle],
                            uuids: smallvec![],
                            intentional_empty: false,
                        });
                    }
                }
            }
        }
        if let Some(count) = body_count_results[index].take() {
            // Name the trace row whose authored body failed to count, matching
            // the load-time errors that already carry the row origin.
            let count = count.map_err(|error| match error {
                DatasetError::Validation(message) => {
                    DatasetError::Validation(format!("{origin}: {message}"))
                }
                other => other,
            })?;
            turn.tool_tokens = count.tool_tokens;
            turn.input_tokens = Some(count.input_tokens);
        }
        if let Some(extra) = extra {
            // As above: `intern_raw` copies, so the borrow is passed through.
            turn.extra_body = Some(segments.intern_raw(extra.get())?);
        }
        finalizer.finalize_turn(&mut turn)?;
        conversations[position].turns.push(turn);
    }
    Ok(())
}

/// One row's turn under three-phase composition: the row loop (plan) owns shared
/// RNG draws and validation in oracle order, a rayon phase materializes and
/// decodes/encodes prompt content and lowers message wires. The apply pass
/// performs every segment-store intern plus the finalizer's stateful draws in
/// row order — identical output to a fully sequential compose.
struct MooncakeTurnPlan {
    /// Conversation table position of the row's session.
    position: usize,
    /// Row origin for error attribution.
    origin: RowOrigin,
    /// The turn under construction.
    turn: Turn,
    /// Hash-addressed prefix blocks to intern at apply time.
    trace_hash_ids: Option<Vec<i64>>,
    /// Verbatim body content plan. Its authored token counts are computed in
    /// the parallel phase (`count_mooncake_body`), not while planning.
    body: MooncakeBodyPlan,
    /// Prompt content computed in the parallel phase; `None` for verbatim
    /// bodies and hash-dimensioned rows with no stored prompt.
    prompt: Option<PromptWork>,
    /// Candidate identity of this row's generated prompt: its input length and
    /// a fingerprint of its hash ids. `None` when the prompt is not a pure
    /// function of the authored content (a sampled tail consumes a shared RNG
    /// draw per row, so repeats would differ).
    dedup_key: Option<(usize, u64)>,
    /// Index of an earlier plan in this batch whose prepared prompt this row
    /// reuses because its `dedup_key` and hash ids match.
    reuse: Option<usize>,
    /// Extra request body to intern at apply time.
    extra: Option<Box<RawValue>>,
}

/// Verbatim body content to intern at apply time.
enum MooncakeBodyPlan {
    /// Verbatim request payload.
    Payload(Box<RawValue>),
    /// Verbatim messages array plus optional tools.
    Messages {
        /// Verbatim messages array.
        messages: Box<RawValue>,
        /// Verbatim tools array.
        tools: Option<Box<RawValue>>,
    },
    /// Synthesized-prompt row.
    Delta,
}

impl MooncakeBodyPlan {
    /// Whether this body's authored tokens still need counting.
    fn needs_token_count(&self) -> bool {
        matches!(self, Self::Payload(_) | Self::Messages { .. })
    }
}

impl MooncakeTurnPlan {
    /// Authored body bytes this plan will hand to the tokenizer.
    ///
    /// The encoded text is a subset of the authored JSON, so this is an upper
    /// bound on the batch total stated to [`TextTokenizer::prepare_batch_for`].
    fn authored_body_bytes(&self) -> usize {
        match &self.body {
            MooncakeBodyPlan::Payload(payload) => payload.get().len(),
            MooncakeBodyPlan::Messages { messages, tools } => {
                messages.get().len() + tools.as_deref().map_or(0, |tools| tools.get().len())
            }
            MooncakeBodyPlan::Delta => 0,
        }
    }
}

/// Prompt work deferred out of the sequential plan loop. Shared RNG draws and
/// hash-size validation complete inline; pure corpus assembly runs in parallel.
enum PromptWork {
    /// Materialize and decode a planned text prompt (pure).
    Decode(crate::dataset::synthesis::prompt::PendingTextPrompt),
    /// Encode literal text input (pure).
    Encode(String),
    /// Fully generated at plan time (`input_length`-only rows keep the
    /// RNG-coupled decode-to-length correction on the sequential path) and
    /// lowered to message wires in the parallel phase without regenerating it.
    Ready(crate::dataset::synthesis::prompt::GeneratedPrompt),
}

/// The oracle's per-file trace scope: the first 16 hex digits of the SHA-256
/// of the trace file's raw bytes. An unreadable path
/// hashes its display string; inline records hash the string `"None"` (the
/// oracle's `str(None)` filename).
#[derive(Debug, Clone, PartialEq, Eq)]
struct TraceScope(String);

impl TraceScope {
    /// Scope of the trace source the rows were read from.
    ///
    /// A file-streaming loader records the scope it derived from the bytes it
    /// already read on the rows ([`RawRow::source_scope`]), which is the
    /// production path: no second pass over the corpus. Rows without it (other
    /// producers, direct construction, or a source whose bytes were not read
    /// as one file, such as Parquet) fall back to reopening and hashing the
    /// file here.
    fn of_rows(rows: &[RawRow]) -> Self {
        use sha2::{Digest, Sha256};

        if let Some(scope) = rows.iter().find_map(|row| row.source_scope.as_deref()) {
            return Self(scope.to_owned());
        }
        let path = rows.first().and_then(|row| match &row.origin {
            RowOrigin::FileLine { path, .. } => Some(path.as_ref()),
            RowOrigin::JsonPointer {
                path: Some(path), ..
            } => Some(path.as_ref()),
            RowOrigin::ParquetRow { path, .. } => Some(path.as_ref()),
            _ => None,
        });
        let hasher = match path {
            Some(path) => Self::hash_file(path).unwrap_or_else(|_| {
                Sha256::new().chain_update(path.display().to_string().as_bytes())
            }),
            None => Sha256::new().chain_update(b"None"),
        };
        Self::from_digest(&hasher.finalize())
    }

    /// The scope for a finalized whole-source digest: the first 16 hex digits.
    fn from_digest(digest: &[u8]) -> Self {
        Self(
            digest
                .iter()
                .take(8)
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        )
    }

    fn hash_file(path: &Path) -> std::io::Result<sha2::Sha256> {
        use sha2::Digest;
        use std::io::Read;

        #[cfg(test)]
        HASH_FILE_OPENS.with(|opens| opens.set(opens.get() + 1));
        let mut file = std::fs::File::open(path)?;
        let mut hasher = sha2::Sha256::new();
        let mut buffer = vec![0_u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 {
                return Ok(hasher);
            }
            hasher.update(&buffer[..read]);
        }
    }

    /// A prompt generator whose hash-id blocks are scoped to this trace.
    fn prompt_generator<'a>(
        &self,
        config: &ComposeConfig,
        tokenizer: &'a dyn TextTokenizer,
    ) -> Result<Box<dyn crate::dataset::synthesis::prompt::PromptGenerator + 'a>> {
        let mut generator = config.prompt_generator.create(tokenizer, config.rng_root)?;
        generator.set_trace_scope(&self.0);
        Ok(generator)
    }
}

/// Record a source scope the loader derived while streaming the file, so the
/// paired composer's [`TraceScope::of_rows`] does not reopen it.
///
/// The scope is written on every retained row; it describes the source, not
/// the row, and survives the loader's own filtering.
fn attach_source_scope(rows: &mut [RawRow], digest: &[u8]) {
    let scope: std::sync::Arc<str> = TraceScope::from_digest(digest).0.into();
    for row in rows {
        row.source_scope = Some(scope.clone());
    }
}

// Counts `TraceScope::hash_file` opens so a test can prove compose
// does not re-read a file source. Thread-local because synchronous
// loader reads run on the caller's task thread.
#[cfg(test)]
thread_local! {
    static HASH_FILE_OPENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A broken internal invariant of trace planning, reported as a load failure
/// rather than a panic.
fn internal_invariant(what: &str) -> DatasetError {
    DatasetError::Validation(format!("internal trace loader invariant violated: {what}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MooncakeMode {
    Delta,
    Messages,
    Payload,
}

#[async_trait]
impl DatasetLoader for BailianTraceDatasetLoader {
    fn name(&self) -> &str {
        "bailian_trace"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe.value.as_ref().is_some_and(|value| {
            value.get("chat_id").is_some() && BailianRow::parse_ref(value, &"probe").is_ok()
        })
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let mut rows = Vec::new();
        // Oracle `_filter_and_cap_trace` ordering: offset window first.
        let mut accounting = TraceRowAccounting::default();
        // A retained turn may precede a filtered ancestor in the file.
        // Keep only the parent links of excluded rows until all roots are known.
        let mut parents = HashMap::new();
        let mut record = |parsed: BailianRow, origin| {
            if retain_trace_row(
                parsed.timestamp * 1000.0,
                Some(parsed.input_length),
                config,
                &mut accounting,
            ) {
                rows.push(bailian_typed_row(parsed, origin));
            } else {
                parents.insert(parsed.chat_id, parsed.parent_chat_id);
            }
        };
        // Local JSONL is parsed from the same read that produces the digest;
        // Parquet stays `None` and the composer hashes the file itself.
        let mut source_digest: Option<[u8; 32]> = None;
        match &config.source {
            // One pass over a local JSONL source: each line is typed-parsed
            // once, validated, and filtered as it streams in; retained rows
            // carry the owned typed payload into the composer. No per-row
            // `Value` tree or retained wire copy exists on this path.
            DatasetSource::Path(path)
                if !crate::dataset::loader::parquet::is_parquet_input(path)? =>
            {
                let (mut lines, digest) =
                    crate::dataset::loader::file::JsonlLines::open_digesting(path)?;
                let mut line_buffer = Vec::new();
                // One shared path for the whole file: a per-line `Arc::from`
                // would allocate a fresh `Arc` for every row.
                let shared_path: std::sync::Arc<std::path::Path> =
                    std::sync::Arc::from(path.as_path());
                while let Some(line_number) = lines.next_line(&mut line_buffer)? {
                    let origin = RowOrigin::FileLine {
                        path: std::sync::Arc::clone(&shared_path),
                        line: line_number,
                    };
                    let parsed = BailianRow::parse_slice(
                        crate::dataset::loader::trim_jsonl_line(&line_buffer),
                        &origin,
                    )?;
                    record(parsed, origin);
                }
                source_digest = Some(digest.finalize());
            }
            // Parquet and in-memory sources keep the shared reader; the row is
            // still handed to the composer in typed form.
            _ => {
                for row in crate::dataset::loaders::streamed_jsonl_rows(&config.source)? {
                    let parsed = BailianRow::parse_ref(&row.value, &row.origin)?;
                    record(parsed, row.origin);
                }
            }
        }
        if rows.is_empty() {
            // The oracle's everything-filtered message replaces the generic
            // one only when the offset window excluded at least one row; that
            // message names every count itself, so it is not also logged.
            if accounting.skipped_offsets() > 0 {
                return Err(trace_everything_filtered(
                    config,
                    accounting.skipped_offsets(),
                    accounting.skipped_max_isl(),
                ));
            }
            // A max_isl-only empty load keeps its generic error, but the
            // oracle still emits the filtering summary before the empty
            // dataset fails, so report the count and the bound here too
            // instead of losing them with the error.
            accounting.log_filtering(config);
            return Err(DatasetError::Validation(
                "Bailian trace contains no rows after validation and filtering".into(),
            ));
        }
        accounting.log_filtering(config);
        if !parents.is_empty() {
            // Only retained children of filtered rows need a grouping hint.
            // Resolve them against the full trace before discarding the links.
            let mut affected = Vec::new();
            for (index, row) in rows.iter().enumerate() {
                if let Some(TypedRowPayload::Bailian(parsed)) = &row.typed
                    && parents.contains_key(&parsed.parent_chat_id)
                {
                    affected.push((index, parsed.chat_id));
                }
            }
            parents.extend(rows.iter().filter_map(|row| match &row.typed {
                Some(TypedRowPayload::Bailian(parsed)) => {
                    Some((parsed.chat_id, parsed.parent_chat_id))
                }
                _ => None,
            }));
            let mut roots = HashMap::new();
            for (index, chat_id) in affected {
                rows[index].group_key =
                    Some(bailian_root(chat_id, &parents, &mut roots).to_string());
            }
        }
        if let Some(digest) = source_digest {
            attach_source_scope(&mut rows, &digest);
        }
        Ok(rows)
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
    fn reads_parquet(&self) -> bool {
        true
    }
    /// Bailian rows are self-contained: `input_length` records the complete
    /// request size, including history, and `hash_ids` identify its prompt
    /// blocks. Each turn dispatches its own row's prompt.
    /// `MessageArrayWithResponses` prevents accumulating prior prompts or live
    /// responses in front of a request that already contains that history.
    ///
    /// This differs from the pinned oracle's Bailian loader (ai-dynamo/aiperf @ 62510dc2b), which declares no
    /// context mode and so falls through to `DELTAS_WITHOUT_RESPONSES`: there a
    /// follow-up turn is replayed with earlier prompts and live responses
    /// accumulated in front of a prompt already sized to contain them, so its
    /// request is larger than the row's `input_length`. Bailian request sizes
    /// and token counts are therefore not comparable with that oracle; the
    /// `5054ce82` reference (ai-dynamo/aiperf#1393) returns
    /// `MESSAGE_ARRAY_WITH_RESPONSES`, matching native.
    ///
    /// An authored `--context-mode` outranks this default through
    /// `ComposeConfig::resolve_context_mode`.
    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "BailianTraceDatasetLoader",
        },
        id: "bailian_trace",
        registration_order: 15,
        register: |registry| registry.register_declared(
            "bailian_trace",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(BailianTraceDatasetLoader),
                ::std::sync::Arc::new(BailianTraceComposer),
            )
        ),
    }
);

/// Apply the oracle's `_filter_and_cap_trace` decision to one parsed row.
///
/// The offset window counts first, and an offset-skipped row never also counts
/// toward the input-length cap. Returns whether the row is retained.
fn retain_trace_row(
    timestamp_ms: f64,
    input_length: Option<u64>,
    config: &LoadConfig,
    accounting: &mut TraceRowAccounting,
) -> bool {
    if !in_window(timestamp_ms, config) {
        accounting.offset_skip();
        return false;
    }
    if config
        .max_input_tokens
        .is_some_and(|cap| input_length.is_some_and(|length| length > cap))
    {
        accounting.max_isl_skip();
        return false;
    }
    true
}

/// Hand one validated row to the paired composer without a `Value` tree or a
/// retained copy of its authored bytes.
fn bailian_typed_row(parsed: BailianRow, origin: RowOrigin) -> RawRow {
    RawRow {
        source_scope: None,
        value: Value::Null,
        wire: None,
        session_id: None,
        group_key: None,
        typed: Some(TypedRowPayload::Bailian(Box::new(parsed))),
        origin,
    }
}

impl Composer for BailianTraceComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        _session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let trace_scope = TraceScope::of_rows(&rows);
        // Each row is parsed once: the streaming loader's typed channel is
        // consumed here, and foreign rows take the generic value parse.
        let mut root_cache = HashMap::new();
        let mut parsed = rows
            .into_iter()
            .map(|row| match row.typed {
                Some(TypedRowPayload::Bailian(typed)) => {
                    if let Some(key) = row.group_key {
                        let root = key.parse::<i64>().map_err(|_| {
                            DatasetError::Validation(format!(
                                "{}: invalid Bailian session root {key}",
                                row.origin
                            ))
                        })?;
                        root_cache.insert(typed.chat_id, root);
                    }
                    Ok(*typed)
                }
                Some(TypedRowPayload::Mooncake(_))
                | Some(TypedRowPayload::RawPayload(_))
                | Some(TypedRowPayload::Sharegpt(_))
                | Some(TypedRowPayload::SpeedBench(_))
                | Some(TypedRowPayload::SpecBench(_))
                | Some(TypedRowPayload::MtBench(_))
                | Some(TypedRowPayload::Burst(_))
                | Some(TypedRowPayload::HfInstruction(_))
                | Some(TypedRowPayload::SageMaker(_))
                | Some(TypedRowPayload::SingleTurn(_))
                | Some(TypedRowPayload::Baseten(_)) => Err(DatasetError::Validation(format!(
                    "{}: Bailian composer received another format's typed row",
                    row.origin
                ))),
                None => BailianRow::parse(row.value, &row.origin),
            })
            .collect::<Result<Vec<_>>>()?;
        let lookup = parsed
            .iter()
            .map(|row| (row.chat_id, row.parent_chat_id))
            .collect::<HashMap<_, _>>();
        let mut groups = Vec::<(i64, Vec<BailianRow>)>::new();
        let mut group_index = HashMap::new();
        for row in parsed.drain(..) {
            let root = bailian_root(row.chat_id, &lookup, &mut root_cache);
            let index = *group_index.entry(root).or_insert_with(|| {
                groups.push((root, Vec::new()));
                groups.len() - 1
            });
            groups[index].1.push(row);
        }
        for (_, rows) in &mut groups {
            rows.sort_by_key(|row| row.turn);
        }
        synthesize_bailian_groups(&mut groups, config)?;
        let block_size = format_usize(config, "block_size", 16)?;
        let mut generator = trace_scope.prompt_generator(config, tokenizer)?;
        let mut delay_cap = DelayCapTracker::new(
            format_option_f64(config, "inter_turn_delay_cap_seconds")?
                .map(|seconds| seconds * 1000.0),
        );
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(groups.len());
        let mut trace_hash_parents =
            Vec::<Option<aiperf_core::segment_store::program::ProgramId>>::with_capacity(
                groups.len(),
            );
        let mut plans = Vec::<BailianTurnPlan>::new();
        let mut accounting = TraceRowAccounting::default();
        for (root, rows) in groups {
            let conversation = conversations.len();
            conversations.push(Conversation::new(root.to_string()));
            trace_hash_parents.push(None);
            for row in rows {
                // The oracle admits a zero at row decode, filters it before
                // this point, and lets structural synthesis raise it to one.
                // Only a retained zero reaches this composer check, which
                // mirrors the oracle's `Turn(max_tokens=0)` refusal.
                if row.output_length == 0 {
                    return Err(DatasetError::Validation(format!(
                        "invalid Bailian row (chat_id {}): output_length must be greater than zero",
                        row.chat_id
                    )));
                }
                // Plan phase (serial, row order): hash-addressed prompts are
                // planned here so their independent hash-offset derivations can
                // be materialized in parallel; RNG-coupled plain prompts and
                // literal text stay in this order because they share the
                // generator's draw stream.
                let content = if row.text_input.is_some()
                    || config
                        .trace_prompt_storage
                        .stores_generated_prompt(&row.hash_ids)
                {
                    match row.text_input {
                        Some(text) => BailianContentPlan::Encode(text),
                        None if row.hash_ids.is_empty() => BailianContentPlan::Ready(
                            generator.generate(row.input_length as usize, &[], block_size)?,
                        ),
                        None => match generator.plan_text_generation(
                            row.input_length as usize,
                            &row.hash_ids,
                            block_size,
                        )? {
                            Some(pending) => BailianContentPlan::Decode(pending),
                            None => BailianContentPlan::Ready(generator.generate(
                                row.input_length as usize,
                                &row.hash_ids,
                                block_size,
                            )?),
                        },
                    }
                } else {
                    BailianContentPlan::None
                };
                // An empty `hash_ids` row has no trace identity to defer to.
                // Native materialized storage keeps the generated prompt from
                // `stores_generated_prompt` above; hosted storage retains only
                // lengths, as in the Mooncake loader.
                let trace_hash_ids = if row.hash_ids.is_empty() {
                    None
                } else {
                    Some(row.hash_ids)
                };
                let turn = Turn {
                    timestamp_ms: Some(row.timestamp * 1000.0),
                    delay_ms: delay_cap.clamp(row.delay),
                    max_tokens: accounting
                        .cap_trace_output(Some(row.output_length), config.max_output_tokens),
                    input_tokens: Some(row.input_length),
                    ..Turn::default()
                };
                plans.push(BailianTurnPlan {
                    conversation,
                    turn,
                    trace_hash_ids,
                    content,
                    extra: row.extra,
                });
                if plans.len() >= BAILIAN_COMPOSE_BATCH_ROWS {
                    flush_bailian_batch(
                        &mut plans,
                        segments,
                        programs,
                        tokenizer,
                        &mut finalizer,
                        &mut conversations,
                        &mut trace_hash_parents,
                        block_size,
                    )?;
                }
            }
        }
        flush_bailian_batch(
            &mut plans,
            segments,
            programs,
            tokenizer,
            &mut finalizer,
            &mut conversations,
            &mut trace_hash_parents,
            block_size,
        )?;
        accounting.log_capping(config.max_output_tokens);
        delay_cap.log_summary();
        Ok(conversations)
    }
}

/// Rows per bailian compose flush. Bounds in-flight prompt material (planned
/// hash blocks plus decoded text awaiting interning) to one batch instead of the
/// whole dataset. Plan, parallel decode, and apply all run in row order within
/// and across batches, so output is identical to an unbatched compose. Tests run
/// with a tiny batch so every multi-row case crosses batch boundaries.
const BAILIAN_COMPOSE_BATCH_ROWS: usize = if cfg!(test) { 8 } else { 1024 };

/// One bailian row under three-phase composition: the row loop (plan) owns
/// shared RNG draws and ordering, a rayon phase materializes and decodes/encodes
/// prompt content, and the apply pass performs every segment-store intern plus
/// the finalizer's stateful draws in row order.
struct BailianTurnPlan {
    /// Conversation table position of the row's session.
    conversation: usize,
    /// The turn under construction.
    turn: Turn,
    /// Hash-addressed prefix blocks to intern at apply time.
    trace_hash_ids: Option<Vec<i64>>,
    /// Prompt content computed in the parallel phase.
    content: BailianContentPlan,
    /// Per-row extra request body to intern at apply time.
    extra: Option<Value>,
}

/// Prompt work deferred out of the sequential plan loop.
enum BailianContentPlan {
    /// No generated content: the row keeps its authored `input_length`.
    None,
    /// Encode literal text input (pure).
    Encode(String),
    /// Materialize and decode a planned hash-addressed prompt (pure after the
    /// plan phase consumed any shared tail draw).
    Decode(crate::dataset::synthesis::prompt::PendingTextPrompt),
    /// Fully generated at plan time (`input_length`-only rows keep the
    /// RNG-coupled decode-to-length correction on the sequential path).
    Ready(crate::dataset::synthesis::prompt::GeneratedPrompt),
}

/// Extract work serially, then materialize prompts on the indexed Rayon iterator.
/// Collect results rather than short-circuiting so the ordered apply pass owns
/// error selection, regardless of worker completion order.
fn materialize_bailian_batch(
    plans: &mut [BailianTurnPlan],
    tokenizer: &dyn TextTokenizer,
) -> Vec<(
    usize,
    Result<crate::dataset::synthesis::prompt::GeneratedPrompt>,
)> {
    use rayon::prelude::*;
    plans
        .iter_mut()
        .enumerate()
        .filter_map(|(index, plan)| {
            match std::mem::replace(&mut plan.content, BailianContentPlan::None) {
                BailianContentPlan::None => None,
                work => Some((index, work)),
            }
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(index, work)| {
            let result = match work {
                BailianContentPlan::Encode(text) => tokenizer
                    .encode(&text)
                    .map(
                        |tokens| crate::dataset::synthesis::prompt::GeneratedPrompt {
                            text,
                            tokens,
                        },
                    )
                    .map_err(DatasetError::from),
                BailianContentPlan::Decode(pending) => pending.decode(tokenizer),
                BailianContentPlan::Ready(generated) => Ok(generated),
                BailianContentPlan::None => Err(internal_invariant(
                    "an empty Bailian content plan reached the parallel phase",
                )),
            };
            (index, result)
        })
        .collect()
}

/// Run the parallel-decode and apply phases for one batch of bailian plans, in
/// row order, then drain it. Store interning order (text, trace hash ids,
/// program node, extra body) matches the unbatched composer exactly, so the
/// frozen segment handles are identical.
#[allow(clippy::too_many_arguments)]
fn flush_bailian_batch(
    plans: &mut Vec<BailianTurnPlan>,
    segments: &mut LayeredSegmentBuilder,
    programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
    tokenizer: &dyn TextTokenizer,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    conversations: &mut [Conversation],
    trace_hash_parents: &mut [Option<aiperf_core::segment_store::program::ProgramId>],
    block_size: usize,
) -> Result<()> {
    // Resolve unique hash offsets once, off the ordered planning thread.
    crate::dataset::synthesis::prompt::PendingTextPrompt::prepare_batch(plans.iter().filter_map(
        |plan| match &plan.content {
            BailianContentPlan::Decode(pending) => Some(pending),
            _ => None,
        },
    ))?;
    // Parallel phase: generate and decode/encode independent prompt content.
    // Indexed collection preserves row order, including the first error
    // reported by the apply phase.
    let mut prepared: Vec<Option<Result<crate::dataset::synthesis::prompt::GeneratedPrompt>>> =
        std::iter::repeat_with(|| None).take(plans.len()).collect();
    for (index, result) in materialize_bailian_batch(plans, tokenizer) {
        prepared[index] = Some(result);
    }
    // Apply phase: every segment-store intern in row order.
    for (index, plan) in plans.drain(..).enumerate() {
        let BailianTurnPlan {
            conversation,
            mut turn,
            trace_hash_ids,
            content: _,
            extra,
        } = plan;
        if let Some(result) = prepared[index].take() {
            let generated = result?;
            let token_count = generated.tokens.len();
            turn.input_tokens = Some(token_count as u64);
            let handle = segments.intern_text_str(
                "user",
                &generated.text,
                u32::try_from(token_count).map_err(|_| {
                    crate::dataset::error::DatasetError::Validation(
                        "text token count exceeds u32".into(),
                    )
                })?,
            )?;
            turn.content = smallvec![crate::dataset::model::ContentGroup {
                kind: aiperf_core::segment_store::segment::MediaKind::Text,
                name: "text".into(),
                handles: smallvec![handle],
                uuids: smallvec![],
                intentional_empty: false,
            }];
        }
        if let Some(hash_ids) = trace_hash_ids {
            let handle = segments.intern_trace_hash_ids(&hash_ids, block_size)?;
            let program = programs.node(
                trace_hash_parents[conversation],
                &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(handle)],
                0,
                0,
                segments,
            )?;
            trace_hash_parents[conversation] = Some(program);
            turn.trace_hash_ids = Some(program);
        }
        if let Some(extra) = extra {
            turn.extra_body = Some(segments.intern_raw(Bytes::from(serde_json::to_vec(&extra)?))?);
        }
        finalizer.finalize_turn(&mut turn)?;
        conversations[conversation].turns.push(turn);
    }
    Ok(())
}

fn bailian_root(chat_id: i64, lookup: &HashMap<i64, i64>, cache: &mut HashMap<i64, i64>) -> i64 {
    let mut current = chat_id;
    let mut path = HashSet::new();
    while let Some(&parent) = lookup.get(&current) {
        if let Some(&root) = cache.get(&current) {
            current = root;
            break;
        }
        if parent == -1 || !lookup.contains_key(&parent) || !path.insert(current) {
            break;
        }
        current = parent;
    }
    for id in path {
        cache.insert(id, current);
    }
    current
}

type BurstCsvReader = csv::Reader<
    std::io::Chain<
        &'static [u8],
        std::io::BufReader<crate::dataset::loader::file::DigestingReader<std::fs::File>>,
    >,
>;

/// Preserve DictReader's first-header and BOM semantics over Rust CSV's defaults.
///
/// When `digest` is set, every raw file byte the CSV reader pulls feeds it, so
/// the caller obtains the file's SHA-256 from the parse pass itself.
fn burst_csv_reader(
    path: &std::path::Path,
    digest: Option<crate::dataset::loader::file::SourceDigest>,
) -> Result<BurstCsvReader> {
    use std::io::{BufRead as _, Read as _};
    let mut source = std::io::BufReader::new(crate::dataset::loader::file::DigestingReader::new(
        std::fs::File::open(path)?,
        digest,
    ));
    let prefix = source.fill_buf()?;
    if matches!(prefix.first(), None | Some(b'\n' | b'\r')) {
        return Err(DatasetError::Validation(format!(
            "{}: empty first CSV header record",
            path.display()
        )));
    }
    let has_leading_bom = prefix.starts_with(&[0xef, 0xbb, 0xbf]);
    // A temporary literal field prefix prevents Rust CSV from stripping the
    // authored BOM before lexing. This also preserves DictReader's behavior
    // when that BOM precedes a quote (the quote is then literal, not an opener).
    let guard: &'static [u8] = if has_leading_bom { b"\0" } else { b"" };
    // `csv::Reader`'s default `flexible(false)` rejects any record whose field
    // count differs from the header, which would abort the whole load. The
    // oracle reads this file with `csv.DictReader`, which tolerates both
    // shapes: a short row fills the missing keys with `restval=None`, so a
    // row missing a required cell is skipped while a short row missing only
    // an irrelevant trailing column is retained (every required cell is
    // present), and a long row keeps its required cells with the surplus
    // under `restkey`. `flexible(true)` plus the per-row `record.get(..)`
    // lookups below reproduce exactly that.
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(guard.chain(source));
    let headers = reader
        .headers()
        .map_err(|error| {
            DatasetError::Validation(format!("{}: invalid CSV header: {error}", path.display()))
        })?
        .clone();
    if has_leading_bom {
        // Remove only the generated prefix, leaving the authored BOM and quote
        // spelling intact for required-name subset detection and column lookup.
        let mut preserved = csv::StringRecord::new();
        for (index, header) in headers.iter().enumerate() {
            if index == 0 {
                let header = header.strip_prefix('\0').ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "{}: CSV probe prefix was not preserved",
                        path.display()
                    ))
                })?;
                preserved.push_field(header);
            } else {
                preserved.push_field(header);
            }
        }
        reader.set_headers(preserved);
    }
    Ok(reader)
}

#[async_trait]
impl DatasetLoader for BurstGptTraceDatasetLoader {
    fn name(&self) -> &str {
        "burst_gpt_trace"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        let Some(path) = &probe.path else {
            return false;
        };
        let Ok(mut reader) = burst_csv_reader(path, None) else {
            return false;
        };
        reader.headers().ok().is_some_and(|headers| {
            ["Timestamp", "Request tokens", "Response tokens"]
                .into_iter()
                .all(|required| headers.iter().any(|header| header == required))
        })
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let path = match &config.source {
            DatasetSource::Path(path) => path,
            _ => {
                return Err(DatasetError::Validation(
                    "BurstGPT requires a CSV path".into(),
                ));
            }
        };
        let source_digest = crate::dataset::loader::file::SourceDigest::new();
        let mut reader = burst_csv_reader(path, Some(source_digest.clone()))?;
        let headers = reader
            .headers()
            .map_err(|error| {
                DatasetError::Validation(format!("{}: invalid CSV header: {error}", path.display()))
            })?
            .clone();
        let column = |name: &str| {
            // DictReader overwrites duplicate names with their last value.
            headers
                .iter()
                .enumerate()
                .filter_map(|(index, header)| (header == name).then_some(index))
                .last()
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "{}: missing CSV column {name:?}",
                        path.display()
                    ))
                })
        };
        let timestamp_col = column("Timestamp")?;
        let input_col = column("Request tokens")?;
        let output_col = column("Response tokens")?;
        let mut rows = Vec::new();
        const MAX_INVALID_ROW_DETAILS: u64 = 10;
        let mut skipped_invalid = 0_u64;
        let mut floored_zero_osl = 0_u64;
        // Oracle `_filter_and_cap_trace` counts: the offset window counts
        // first, and an offset-skipped row never also counts toward max_isl.
        let mut accounting = TraceRowAccounting::default();
        // One shared path for the whole file: a per-row `Arc::from` would
        // allocate a fresh `Arc` for every row.
        let shared_path: std::sync::Arc<std::path::Path> = std::sync::Arc::from(path.as_path());
        for (index, record) in reader.records().enumerate() {
            let record = record.map_err(|error| {
                DatasetError::Validation(format!("{}:{}: {error}", path.display(), index + 2))
            })?;
            let parsed = (|| -> std::result::Result<BurstRow, &'static str> {
                let timestamp: f64 = record
                    .get(timestamp_col)
                    .and_then(|cell| cell.trim().parse().ok())
                    .ok_or("Timestamp must be a number")?;
                if !timestamp.is_finite() || !(timestamp * 1000.0).is_finite() {
                    return Err("Timestamp must be finite after conversion to milliseconds");
                }
                let input_length = record
                    .get(input_col)
                    .and_then(|cell| cell.trim().parse::<u64>().ok())
                    .ok_or("Request tokens must be a positive integer")?;
                if input_length == 0 {
                    return Err("Request tokens must be positive");
                }
                let output_length = record
                    .get(output_col)
                    .and_then(|cell| cell.trim().parse::<u32>().ok())
                    .ok_or("Response tokens must be a non-negative integer")?;
                Ok(BurstRow {
                    timestamp,
                    input_length,
                    output_length,
                })
            })();
            let mut parsed = match parsed {
                Ok(parsed) => parsed,
                Err(reason) => {
                    let line = record
                        .position()
                        .map_or(index as u64 + 2, csv::Position::line);
                    skipped_invalid += 1;
                    if skipped_invalid <= MAX_INVALID_ROW_DETAILS {
                        tracing::warn!(line, reason, "Skipping BurstGPT row");
                    }
                    continue;
                }
            };
            let timestamp_ms = parsed.timestamp * 1000.0;
            if !retain_trace_row(
                timestamp_ms,
                Some(parsed.input_length),
                config,
                &mut accounting,
            ) {
                continue;
            }
            // Preserve failed arrivals after filtering and before synthesis.
            if parsed.output_length == 0 {
                parsed.output_length = 1;
                floored_zero_osl += 1;
            }
            rows.push(RawRow {
                source_scope: None,
                // The paired composer consumes the typed row directly, so the
                // loader builds no `Value` tree for it to re-parse.
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::Burst(Box::new(parsed))),
                origin: RowOrigin::FileLine {
                    path: std::sync::Arc::clone(&shared_path),
                    line: index + 2,
                },
            });
        }
        if skipped_invalid > 0 {
            let detailed_rows = skipped_invalid.min(MAX_INVALID_ROW_DETAILS);
            tracing::warn!(
                skipped_rows = skipped_invalid,
                detailed_rows,
                suppressed_rows = skipped_invalid - detailed_rows,
                "Skipped invalid BurstGPT rows"
            );
            // A wholly malformed corpus fails after disclosing its skip counts.
            // Authored filters report their own accounting below.
            if rows.is_empty()
                && accounting.skipped_offsets() == 0
                && accounting.skipped_max_isl() == 0
            {
                return Err(DatasetError::Validation(
                    "BurstGPT trace contains no valid rows".into(),
                ));
            }
        }
        accounting.log_filtering(config);
        if rows.is_empty() && accounting.skipped_offsets() > 0 {
            return Err(trace_everything_filtered(
                config,
                accounting.skipped_offsets(),
                accounting.skipped_max_isl(),
            ));
        }
        if floored_zero_osl > 0 {
            tracing::info!(
                floored_rows = floored_zero_osl,
                "Floored BurstGPT failed requests to one output token"
            );
        }
        attach_source_scope(&mut rows, &source_digest.finalize());
        Ok(rows)
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "BurstGptTraceDatasetLoader",
        },
        id: "burst_gpt_trace",
        registration_order: 16,
        register: |registry| registry.register_declared(
            "burst_gpt_trace",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(BurstGptTraceDatasetLoader),
                ::std::sync::Arc::new(BurstGptTraceComposer),
            )
        ),
    }
);

impl Composer for BurstGptTraceComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            None,
        )
    }

    fn compose_timed(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            timing,
        )
    }
}

impl BurstGptTraceComposer {
    /// Compose one trace file, optionally reporting the stage split.
    ///
    /// The stages are the typed row reconstruction, the per-row prompt
    /// generation (which owns the tokenizer decode/encode round trip), and the
    /// serial intern/accumulate loop.
    #[allow(clippy::too_many_arguments)]
    fn compose_inner(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        let trace_scope = TraceScope::of_rows(&rows);
        let parsed = {
            let _span = timing.map(|timing| timing.span("compose_parse"));
            // Each row is parsed once: the CSV loader's typed channel is
            // consumed here, and foreign rows take the generic value parse.
            let mut parsed = rows
                .into_iter()
                .map(|row| match row.typed {
                    Some(TypedRowPayload::Burst(typed)) => Ok(*typed),
                    Some(other) => Err(DatasetError::Validation(format!(
                        "{}: BurstGPT composer received another format's typed row ({other:?})",
                        row.origin
                    ))),
                    None => serde_json::from_value::<BurstRow>(row.value).map_err(Into::into),
                })
                .collect::<Result<Vec<_>>>()?;
            synthesize_burst_rows(&mut parsed, config)?;
            parsed
        };
        let mut generator = trace_scope.prompt_generator(config, tokenizer)?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(parsed.len());
        let mut accounting = TraceRowAccounting::default();
        for row in parsed {
            let prompt = if config.trace_prompt_storage.stores_generated_prompt(&[]) {
                let _span = timing.map(|timing| timing.span("compose_generate"));
                Some(generator.generate(row.input_length as usize, &[], 1)?)
            } else {
                None
            };
            let _span = timing.map(|timing| timing.span("compose_intern"));
            let content = if let Some(prompt) = prompt {
                let handle = segments.intern_text_str(
                    "user",
                    &prompt.text,
                    u32::try_from(prompt.tokens.len()).map_err(|_| {
                        crate::dataset::error::DatasetError::Validation(
                            "text token count exceeds u32".into(),
                        )
                    })?,
                )?;
                smallvec![crate::dataset::model::ContentGroup {
                    kind: aiperf_core::segment_store::segment::MediaKind::Text,
                    name: "text".into(),
                    handles: smallvec![handle],
                    uuids: smallvec![],
                    intentional_empty: false,
                }]
            } else {
                smallvec![]
            };
            let mut turn = Turn {
                timestamp_ms: Some(row.timestamp * 1000.0),
                max_tokens: accounting
                    .cap_trace_output(Some(row.output_length), config.max_output_tokens),
                input_tokens: Some(row.input_length),
                content,
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(turn);
            conversations.push(conversation);
        }
        accounting.log_capping(config.max_output_tokens);
        Ok(conversations)
    }
}

fn synthesize_mooncake_rows(rows: Vec<RawRow>, config: &ComposeConfig) -> Result<Vec<RawRow>> {
    let Some(synthesis) = config
        .trace_synthesis
        .as_ref()
        .filter(|synthesis| synthesis.has_structural_transform())
    else {
        return Ok(rows);
    };
    let mut positions = HashMap::<String, usize>::new();
    let mut groups = Vec::<Vec<usize>>::new();
    for (index, row) in rows.iter().enumerate() {
        let key = row
            .value
            .get("session_id")
            .and_then(Value::as_str)
            .map_or_else(
                || format!("__aiperf_row_{index}"),
                |value| format!("session:{value}"),
            );
        let position = *positions.entry(key).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[position].push(index);
    }
    let order = groups.into_iter().flatten().collect::<Vec<_>>();
    let mut records = order
        .iter()
        .map(|index| synthesis_record(&rows[*index].value))
        .collect::<Result<Vec<_>>>()?;
    PrefixTraceSynthesizer::new(synthesis.clone(), config.rng_root)?.synthesize(&mut records)?;

    let mut slots = rows.into_iter().map(Some).collect::<Vec<_>>();
    order
        .into_iter()
        .zip(records)
        .map(|(index, synthesized)| {
            let mut row = slots[index]
                .take()
                .ok_or_else(|| internal_invariant("grouped Mooncake indices repeat a row"))?;
            apply_synthesis_record(&mut row.value, &synthesized)?;
            row.wire = Some(Bytes::from(serde_json::to_vec(&row.value)?));
            Ok(row)
        })
        .collect()
}

fn synthesize_bailian_groups(
    groups: &mut [(i64, Vec<BailianRow>)],
    config: &ComposeConfig,
) -> Result<()> {
    let Some(synthesis) = config
        .trace_synthesis
        .as_ref()
        .filter(|synthesis| synthesis.has_structural_transform())
    else {
        return Ok(());
    };
    let positions = groups
        .iter()
        .enumerate()
        .flat_map(|(group, (_, rows))| (0..rows.len()).map(move |row| (group, row)))
        .collect::<Vec<_>>();
    let mut records = positions
        .iter()
        .map(|(group, row)| {
            let row = &groups[*group].1[*row];
            TraceSynthesisRecord {
                hash_ids: row.hash_ids.clone(),
                input_length: row.input_length,
                timestamp_ms: Some(row.timestamp * 1_000.0),
                output_length: Some(row.output_length),
            }
        })
        .collect::<Vec<_>>();
    PrefixTraceSynthesizer::new(synthesis.clone(), config.rng_root)?.synthesize(&mut records)?;
    for ((group, row), synthesized) in positions.into_iter().zip(records) {
        let row = &mut groups[group].1[row];
        row.hash_ids = synthesized.hash_ids;
        row.input_length = synthesized.input_length;
        row.timestamp = synthesized
            .timestamp_ms
            .ok_or_else(|| internal_invariant("Bailian synthesis dropped a timestamp"))?
            / 1_000.0;
        row.output_length = synthesized
            .output_length
            .ok_or_else(|| internal_invariant("Bailian synthesis dropped an output length"))?;
    }
    Ok(())
}

fn synthesize_burst_rows(rows: &mut [BurstRow], config: &ComposeConfig) -> Result<()> {
    let Some(synthesis) = config
        .trace_synthesis
        .as_ref()
        .filter(|synthesis| synthesis.has_structural_transform())
    else {
        return Ok(());
    };
    let mut records = rows
        .iter()
        .map(|row| TraceSynthesisRecord {
            hash_ids: Vec::new(),
            input_length: row.input_length,
            timestamp_ms: Some(row.timestamp * 1_000.0),
            output_length: Some(row.output_length),
        })
        .collect::<Vec<_>>();
    PrefixTraceSynthesizer::new(synthesis.clone(), config.rng_root)?.synthesize(&mut records)?;
    for (row, synthesized) in rows.iter_mut().zip(records) {
        row.input_length = synthesized.input_length;
        row.timestamp = synthesized
            .timestamp_ms
            .ok_or_else(|| internal_invariant("BurstGPT synthesis dropped a timestamp"))?
            / 1_000.0;
        row.output_length = synthesized
            .output_length
            .ok_or_else(|| internal_invariant("BurstGPT synthesis dropped an output length"))?;
    }
    Ok(())
}

fn synthesis_record(value: &Value) -> Result<TraceSynthesisRecord> {
    let object = value.as_object().ok_or_else(|| {
        DatasetError::Validation("Mooncake synthesis row must be an object".into())
    })?;
    let hash_ids = object
        .get("hash_ids")
        .cloned()
        .map(lax_vec_i64_or_null)
        .transpose()?
        .unwrap_or_default();
    Ok(TraceSynthesisRecord {
        hash_ids,
        input_length: lax_option_u64(object.get("input_length").cloned().unwrap_or(Value::Null))?
            .unwrap_or(0),
        // Raw composer rows still need typed reconstruction after synthesis;
        // use the same nullable int|float coercion as the validated rows.
        timestamp_ms: crate::dataset::pydantic_lax::lax_option_f64(
            object.get("timestamp").cloned().unwrap_or(Value::Null),
        )?,
        output_length: lax_option_u32(object.get("output_length").cloned().unwrap_or(Value::Null))?,
    })
}

fn apply_synthesis_record(value: &mut Value, record: &TraceSynthesisRecord) -> Result<()> {
    let object = value.as_object_mut().ok_or_else(|| {
        DatasetError::Validation("Mooncake synthesis row must be an object".into())
    })?;
    if object
        .get("input_length")
        .is_some_and(|value| !value.is_null())
    {
        object.insert("input_length".into(), Value::from(record.input_length));
    } else {
        object.remove("input_length");
    }
    if record.hash_ids.is_empty() {
        object.remove("hash_ids");
    } else {
        object.insert(
            "hash_ids".into(),
            Value::Array(record.hash_ids.iter().copied().map(Value::from).collect()),
        );
    }
    if object.contains_key("timestamp") {
        object.insert(
            "timestamp".into(),
            record.timestamp_ms.map_or(Value::Null, Value::from),
        );
    }
    if object.contains_key("output_length") {
        object.insert(
            "output_length".into(),
            record.output_length.map_or(Value::Null, Value::from),
        );
    }
    Ok(())
}

#[async_trait]
impl DatasetLoader for SageMakerDataCaptureDatasetLoader {
    fn name(&self) -> &str {
        "sagemaker_data_capture"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe.value.as_ref().is_some_and(|value| {
            value.get("captureData").is_some() && value.get("eventMetadata").is_some()
        }) || probe
            .path
            .as_deref()
            .is_some_and(directory_starts_with_capture)
    }

    fn accepts_directory(&self) -> bool {
        true
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let mut decoded = match &config.source {
            DatasetSource::Path(path) if path.is_dir() => {
                let mut files = recursive_jsonl(path)?;
                files.sort();
                let mut decoded = Vec::new();
                for file in files {
                    decoded.extend(load_capture_file(&file)?);
                }
                decoded
            }
            DatasetSource::Path(path) => load_capture_file(path)?,
            DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
                load_capture_bytes(bytes, None)?
            }
            // Inline sources already hold a decoded document, so the `Value`
            // reader is the only path that has a tree to walk.
            source => {
                let mut decoded = Vec::new();
                for row in jsonl_rows(source)? {
                    let capture = parse_capture(&row.value, &row.origin)?;
                    decoded.push(capture_row(capture, row.origin));
                }
                decoded
            }
        };
        let start = decoded
            .iter()
            .map(|(timestamp, _)| *timestamp)
            .reduce(f64::min)
            .unwrap_or(0.0);
        for (timestamp, row) in &mut decoded {
            *timestamp -= start;
            // The typed channel is the row's only timestamp reader; a row
            // without it (never produced here) keeps the generic `value` read.
            match &mut row.typed {
                Some(TypedRowPayload::SageMaker(typed)) => typed.timestamp_ms = *timestamp,
                _ => {
                    row.value
                        .as_object_mut()
                        .ok_or_else(|| {
                            internal_invariant("a SageMaker capture row is not a JSON object")
                        })?
                        .insert("timestamp".into(), Value::from(*timestamp));
                }
            }
        }
        let mut accounting = TraceRowAccounting::default();
        decoded.retain(|(timestamp, row)| {
            let input_length = match &row.typed {
                Some(TypedRowPayload::SageMaker(typed)) => typed.input_length,
                _ => row.value.get("input_length").and_then(Value::as_u64),
            };
            retain_trace_row(*timestamp, input_length, config, &mut accounting)
        });
        accounting.log_filtering(config);
        decoded.sort_by(|left, right| left.0.total_cmp(&right.0));
        Ok(decoded.into_iter().map(|(_, row)| row).collect())
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SageMakerDataCaptureDatasetLoader",
        },
        id: "sagemaker_data_capture",
        registration_order: 14,
        register: |registry| registry.register_declared(
            "sagemaker_data_capture",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SageMakerDataCaptureDatasetLoader),
                ::std::sync::Arc::new(SageMakerDataCaptureComposer),
            )
        ),
    }
);
/// Apply the shared trace-synthesis transform to SageMaker capture rows.
///
/// The oracle runs the same `Synthesizer` over the captured
/// `timestamp`/`input_length`/`output_length` and rebuilds each trace with its
/// recorded `messages`/`tools` (`sagemaker_data_capture.py`), so only
/// those three scalars change. A capture carries no `hash_ids`, which makes the
/// prefix-shaping multipliers identity transforms here exactly as they are in
/// Python: the synthesizer falls back to the recorded `input_length` when it
/// produces no hash ids.
///
/// A capture that recorded no `prompt_tokens` keeps `input_length` absent. The
/// oracle's synthesizer substitutes its block size there, but that value is
/// only a scheduling/filter hint in Python — the ISL metric comes from the
/// record processor's own tokenization. Here the same field is the measurement
/// channel (`Turn::input_tokens`), so inventing a count would corrupt the
/// exported ISL; the recorded absence is preserved.
fn synthesize_sagemaker_rows(rows: &mut [RawRow], config: &ComposeConfig) -> Result<()> {
    let Some(synthesis) = config
        .trace_synthesis
        .as_ref()
        .filter(|synthesis| synthesis.has_structural_transform())
    else {
        return Ok(());
    };
    let mut records = rows
        .iter()
        .map(|row| match &row.typed {
            Some(TypedRowPayload::SageMaker(typed)) => TraceSynthesisRecord {
                hash_ids: Vec::new(),
                input_length: typed.input_length.unwrap_or_default(),
                timestamp_ms: Some(typed.timestamp_ms),
                output_length: typed
                    .output_length
                    .and_then(|value| u32::try_from(value).ok()),
            },
            _ => TraceSynthesisRecord {
                hash_ids: Vec::new(),
                input_length: row
                    .value
                    .get("input_length")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                timestamp_ms: row.value.get("timestamp").and_then(Value::as_f64),
                output_length: row
                    .value
                    .get("output_length")
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok()),
            },
        })
        .collect::<Vec<_>>();
    PrefixTraceSynthesizer::new(synthesis.clone(), config.rng_root)?.synthesize(&mut records)?;
    for (row, synthesized) in rows.iter_mut().zip(records) {
        match &mut row.typed {
            Some(TypedRowPayload::SageMaker(typed)) => {
                if let Some(timestamp) = synthesized.timestamp_ms {
                    typed.timestamp_ms = timestamp;
                }
                typed.input_length = typed.input_length.map(|_| synthesized.input_length);
                if let Some(output_length) = synthesized.output_length {
                    typed.output_length = Some(u64::from(output_length));
                }
            }
            _ => {
                let Some(object) = row.value.as_object_mut() else {
                    continue;
                };
                if let Some(timestamp) = synthesized.timestamp_ms {
                    object.insert("timestamp".into(), Value::from(timestamp));
                }
                if object.get("input_length").is_some_and(Value::is_u64) {
                    object.insert("input_length".into(), Value::from(synthesized.input_length));
                }
                if let Some(output_length) = synthesized.output_length {
                    object.insert("output_length".into(), Value::from(output_length));
                }
            }
        }
    }
    Ok(())
}

impl Composer for SageMakerDataCaptureComposer {
    fn compose(
        &self,
        mut rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        synthesize_sagemaker_rows(&mut rows, config)?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(rows.len());
        for row in rows {
            // The paired loader hands these three scalars over typed; a row
            // without that payload (a foreign or hand-built row) keeps the
            // generic `value` read.
            let (recorded_input_tokens, timestamp_ms, output_length) = match &row.typed {
                Some(TypedRowPayload::SageMaker(typed)) => (
                    typed.input_length,
                    Some(typed.timestamp_ms),
                    typed.output_length,
                ),
                _ => (
                    row.value.get("input_length").and_then(Value::as_u64),
                    row.value.get("timestamp").and_then(Value::as_f64),
                    row.value.get("output_length").and_then(Value::as_u64),
                ),
            };
            let wire = row.wire.ok_or_else(|| {
                DatasetError::Validation(format!("{}: missing captured input bytes", row.origin))
            })?;
            let raw: RawChatBody<'_> = serde_json::from_slice(&wire)?;
            let messages = raw.messages.ok_or_else(|| {
                DatasetError::Validation(format!("{}: captured input has no messages", row.origin))
            })?;
            // Validate the array fields against the borrowed slices. Decoding
            // the whole request into a `Value` here built a second full tree for
            // the messages array — the largest field in a capture — only to
            // re-serialize it as the same bytes.
            validate_raw_array(Some(messages), "messages", &row.origin)?;
            validate_raw_array(raw.tools, "tools", &row.origin)?;
            // Both slices point into `wire`, so interning them is a refcount
            // bump rather than a copy of the whole messages array.
            let messages_handle = segments.intern_raw(borrowed_slice(&wire, messages))?;
            let tools_handle = raw
                .tools
                .map(|tools| segments.intern_raw(borrowed_slice(&wire, tools)))
                .transpose()?;
            // A capture that recorded its prompt token count and carries no tool
            // definitions still needs the body's acceptance rules and its item
            // arrays: `extract_payload` prices `function_call` /
            // `function_call_output` items from `messages`/`input` regardless of
            // the top-level `tools` field, and the `Value` decode rejected
            // out-of-range numbers and excessive nesting that a lexical header
            // skip accepts. Validate the body through `ValidatedSkip` and read
            // the tool texts from the borrowed slices, so the stored `Turn`
            // matches the full-decode path without materializing its tree.
            //
            // `recorded_input_tokens` comes from the typed payload above, not
            // from `row.value`: this branch stores `Value::Null` on the typed
            // channel, so reading it here would always yield `None` and every
            // capture would silently re-tokenize.
            let (input_tokens, tool_tokens) = match (recorded_input_tokens, raw.tools) {
                (Some(tokens), None) => {
                    serde_json::from_slice::<ValidatedSkip>(&wire)?;
                    let tool_texts = borrowed_tool_texts(messages, raw.input)?;
                    let tool_tokens = tool_texts
                        .iter()
                        .try_fold(0_u64, |count, text| add_tokens(count, text, tokenizer))?;
                    (tokens, tool_tokens)
                }
                _ => {
                    // Read the token ledgers straight out of the captured bytes.
                    // Decoding the request into a `Value` here built a full tree
                    // over the largest field in a capture only to walk it once;
                    // the borrowed walk below reads the same fields and keeps the
                    // `Value` reader's acceptance rules.
                    let extracted = extract_chat_inputs_raw(&raw, recorded_input_tokens.is_none())?;
                    // `unwrap_or` evaluated the fallback eagerly, tokenizing the
                    // whole prompt on every row even when the capture already
                    // recorded its input token count.
                    let input_tokens = match recorded_input_tokens {
                        Some(tokens) => tokens,
                        None => input_tokens_excluding_tools_raw(&extracted, tokenizer)?,
                    };
                    let tool_tokens = extracted
                        .tool_texts
                        .iter()
                        .try_fold(0_u64, |count, text| add_tokens(count, text, tokenizer))?;
                    (input_tokens, tool_tokens)
                }
            };
            let mut turn = Turn {
                timestamp_ms,
                max_tokens: cap_output(
                    output_length.and_then(|value| u32::try_from(value).ok()),
                    config.max_output_tokens,
                ),
                input_tokens: Some(input_tokens),
                tool_tokens,
                raw_messages: Some(messages_handle),
                tools: tools_handle,
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.context_mode =
                config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
            conversation.turns.push(turn);
            conversations.push(conversation);
        }
        Ok(conversations)
    }
}

/// The token ledgers a captured chat request contributes, read from its raw
/// bytes.
///
/// [`extract_payload`] walks a decoded [`Value`] tree. The SageMaker composer
/// needs only these three ledgers, and the captured request is the largest
/// field in a capture, so this walks the message content out of the borrowed
/// bytes instead of materializing a tree over it. The small, rare fields
/// (`tools`, the flat fallbacks, and one item's `tool_calls`) are still decoded
/// as [`Value`], which is where their exact semantics live.
///
/// Acceptance is unchanged: every field the walk does not read is consumed
/// through [`ValidatedSkip`], which applies the same scalar, string, and
/// nesting validation the [`Value`] reader applied.
#[derive(Default)]
struct RawChatInputs {
    texts: Vec<String>,
    tool_texts: Vec<String>,
    pretokenised_token_count: u64,
}

/// The top-level fields [`extract_payload`] reads from a chat request.
///
/// This is the composer's one pass over the request body: the large fields are
/// captured as borrowed slices and every other field is validated through
/// [`ValidatedSkip`] instead of being skipped lexically. The small flat
/// fallbacks are decoded as [`Value`] here so they are validated even when the
/// message array means they are never read.
#[derive(Default)]
struct RawChatBody<'a> {
    messages: Option<&'a RawValue>,
    input: Option<&'a RawValue>,
    tools: Option<&'a RawValue>,
    prompt: Option<Value>,
    query: Option<Value>,
    passages: Option<Value>,
    inputs: Option<Value>,
}

impl<'de> Deserialize<'de> for RawChatBody<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct BodyVisitor;

        impl<'de> Visitor<'de> for BodyVisitor {
            type Value = RawChatBody<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON request body")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut body = RawChatBody::default();
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "messages" => body.messages = map.next_value()?,
                        "input" => body.input = map.next_value()?,
                        "tools" => body.tools = map.next_value()?,
                        "prompt" => body.prompt = map.next_value()?,
                        "query" => body.query = map.next_value()?,
                        "passages" => body.passages = map.next_value()?,
                        "inputs" => body.inputs = map.next_value()?,
                        _ => {
                            map.next_value::<ValidatedSkip>()?;
                        }
                    }
                }
                Ok(body)
            }

            // A non-object request has no fields; `Value::get` reports the
            // same. The document is still fully validated.
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<ValidatedSkip>()?.is_some() {}
                Ok(RawChatBody::default())
            }

            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_string<E: serde::de::Error>(
                self,
                _: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }

            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(RawChatBody::default())
            }
        }

        deserializer.deserialize_any(BodyVisitor)
    }
}

/// Read the token ledgers of a captured chat request from its borrowed body.
///
/// `want_texts` skips collecting [`RawChatInputs::texts`] when the caller
/// already has a recorded prompt token count and only needs the tool ledger.
/// Shapes that feed both ledgers still reach `tool_texts`.
fn extract_chat_inputs_raw(body: &RawChatBody<'_>, want_texts: bool) -> Result<RawChatInputs> {
    let mut inputs = RawChatInputs::default();
    let mut found_items_shape = false;
    for field in [body.messages, body.input] {
        if walk_items_array_raw(field, &mut inputs, want_texts)? {
            found_items_shape = true;
        }
    }
    if let Some(tools) = body.tools {
        let tools: Value = serde_json::from_str(tools.get())?;
        walk_tools_schema_value(&tools, &mut inputs, want_texts);
    }
    if !found_items_shape {
        walk_flat_fallbacks_raw(body, &mut inputs, want_texts)?;
    }
    Ok(inputs)
}

/// Validate a captured value the extraction does not read.
fn validate_raw(raw: &RawValue) -> Result<()> {
    serde_json::from_str::<ValidatedSkip>(raw.get())?;
    Ok(())
}

/// `Value::as_str` for a borrowed raw value: `None` unless it is a JSON string.
fn raw_as_str(raw: &RawValue) -> Option<Cow<'_, str>> {
    serde_json::from_str::<Cow<'_, str>>(raw.get()).ok()
}

fn raw_starts_with(raw: &RawValue, byte: u8) -> bool {
    raw.get().trim_start().as_bytes().first() == Some(&byte)
}

/// Walk one `messages`/`input` array, returning whether it qualified as an
/// items array.
///
/// Qualification mirrors `walk_items_arrays`: the array must be non-empty and
/// at least one item must be an object carrying `role` or `type`. A qualified
/// array is walked in full; a non-qualified one is left for the flat fallbacks.
fn walk_items_array_raw(
    field: Option<&RawValue>,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) -> Result<bool> {
    let Some(field) = field else {
        return Ok(false);
    };
    if !raw_starts_with(field, b'[') {
        validate_raw(field)?;
        return Ok(false);
    }
    let items: Vec<RawItem<'_>> = serde_json::from_str(field.get())?;
    if items.is_empty() {
        return Ok(false);
    }
    if !items.iter().any(|item| item.has_role_or_type) {
        return Ok(false);
    }
    for item in &items {
        if item.is_object {
            walk_item_raw(item, inputs, want_texts)?;
        }
    }
    Ok(true)
}

/// One `messages`/`input` item.
///
/// A non-object element validates and reports `is_object == false`, so a list
/// of mixed elements parses in one pass and the non-objects are skipped the way
/// `walk_items_arrays` skips them. `content` stays borrowed because it is the
/// bulk of a message; the small per-item fields are decoded as [`Value`].
#[derive(Default)]
struct RawItem<'a> {
    is_object: bool,
    has_role_or_type: bool,
    role_is_string: bool,
    content: Option<&'a RawValue>,
    tool_calls: Option<Value>,
    kind: Option<Value>,
    output: Option<Value>,
    name: Option<Value>,
    arguments: Option<Value>,
}

impl<'de: 'a, 'a> Deserialize<'de> for RawItem<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ItemVisitor<'a>(std::marker::PhantomData<&'a ()>);

        impl<'de: 'a, 'a> Visitor<'de> for ItemVisitor<'a> {
            type Value = RawItem<'a>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut item = RawItem {
                    is_object: true,
                    ..RawItem::default()
                };
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "role" => {
                            item.has_role_or_type = true;
                            let role: Value = map.next_value()?;
                            item.role_is_string = role.is_string();
                        }
                        "content" => item.content = Some(map.next_value()?),
                        "tool_calls" => item.tool_calls = Some(map.next_value()?),
                        "type" => {
                            item.has_role_or_type = true;
                            item.kind = Some(map.next_value()?);
                        }
                        "output" => item.output = Some(map.next_value()?),
                        "name" => item.name = Some(map.next_value()?),
                        "arguments" => item.arguments = Some(map.next_value()?),
                        _ => {
                            map.next_value::<ValidatedSkip>()?;
                        }
                    }
                }
                Ok(item)
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<ValidatedSkip>()?.is_some() {}
                Ok(RawItem::default())
            }

            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_string<E: serde::de::Error>(
                self,
                _: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }

            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(RawItem::default())
            }
        }

        deserializer.deserialize_any(ItemVisitor(std::marker::PhantomData))
    }
}

fn walk_item_raw(item: &RawItem<'_>, inputs: &mut RawChatInputs, want_texts: bool) -> Result<()> {
    walk_item_content_raw(item.content, inputs, want_texts)?;
    // A string `role` means the item rides in the rendered message array, which
    // routes its replayed `tool_calls` to `texts` only.
    if let Some(tool_calls) = &item.tool_calls {
        walk_item_tool_calls_value(tool_calls, inputs, item.role_is_string, want_texts);
    }
    walk_item_function_call_value(item, inputs, want_texts);
    Ok(())
}

fn walk_item_content_raw(
    content: Option<&RawValue>,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) -> Result<()> {
    let Some(content) = content else {
        return Ok(());
    };
    if raw_starts_with(content, b'"') {
        if want_texts && let Some(text) = raw_as_str(content) {
            inputs.texts.push(text.into_owned());
        }
    } else if raw_starts_with(content, b'[') {
        let parts: Vec<RawContentPart> = serde_json::from_str(content.get())?;
        for part in parts {
            if part.is_object {
                walk_content_part_raw(part, inputs, want_texts);
            }
        }
    } else {
        // `null` and every other shape contribute nothing, matching
        // `visit_item_content`'s `None | Some(Null)` and `Unknown` arms, but
        // they are still validated.
        validate_raw(content)?;
    }
    Ok(())
}

/// One content part. `text` is the bulk of a message and is decoded as a
/// [`Value`] string, which is the allocation the ledger would make anyway.
#[derive(Default)]
struct RawContentPart {
    is_object: bool,
    kind: Option<Value>,
    text: Option<Value>,
}

impl<'de> Deserialize<'de> for RawContentPart {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct PartVisitor;

        impl<'de> Visitor<'de> for PartVisitor {
            type Value = RawContentPart;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut part = RawContentPart {
                    is_object: true,
                    ..RawContentPart::default()
                };
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "type" => part.kind = Some(map.next_value()?),
                        "text" => part.text = Some(map.next_value()?),
                        _ => {
                            map.next_value::<ValidatedSkip>()?;
                        }
                    }
                }
                Ok(part)
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<ValidatedSkip>()?.is_some() {}
                Ok(RawContentPart::default())
            }

            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_string<E: serde::de::Error>(
                self,
                _: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }

            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(RawContentPart::default())
            }
        }

        deserializer.deserialize_any(PartVisitor)
    }
}

fn walk_content_part_raw(part: RawContentPart, inputs: &mut RawChatInputs, want_texts: bool) {
    let Some(kind) = part.kind.as_ref().and_then(Value::as_str) else {
        return;
    };
    // `PartTypes::chat()` names the text kind `text`; image, audio, and video
    // parts contribute no token ledger entry. The decoded string is moved, not
    // copied, because it is the message text itself.
    if kind == "text"
        && want_texts
        && let Some(Value::String(text)) = part.text
    {
        inputs.texts.push(text);
    }
}

fn walk_item_tool_calls_value(
    tool_calls: &Value,
    inputs: &mut RawChatInputs,
    in_messages: bool,
    want_texts: bool,
) {
    let Some(calls) = tool_calls.as_array() else {
        return;
    };
    for call in calls {
        let Some(function) = call
            .as_object()
            .and_then(|call| call.get("function"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        let mut collected = Vec::new();
        collect_str_fields_value(function, &["name", "arguments"], &mut collected);
        if in_messages {
            if want_texts {
                inputs.texts.extend(collected);
            }
        } else {
            append_tool_texts_raw(inputs, collected, want_texts);
        }
    }
}

fn walk_item_function_call_value(item: &RawItem<'_>, inputs: &mut RawChatInputs, want_texts: bool) {
    let mut collected = Vec::new();
    match item.kind.as_ref().and_then(Value::as_str) {
        Some("function_call") => {
            for value in [&item.name, &item.arguments] {
                if let Some(text) = value
                    .as_ref()
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                {
                    collected.push(text.to_string());
                }
            }
        }
        Some("function_call_output") => {
            if let Some(output) = item
                .output
                .as_ref()
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                collected.push(output.to_string());
            }
        }
        _ => {}
    }
    append_tool_texts_raw(inputs, collected, want_texts);
}

fn walk_tools_schema_value(tools: &Value, inputs: &mut RawChatInputs, want_texts: bool) {
    let Some(tools) = tools.as_array() else {
        return;
    };
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        if let Some(function) = tool.get("function").and_then(Value::as_object) {
            collect_tool_source_value(function, inputs, want_texts);
        }
        collect_tool_source_value(tool, inputs, want_texts);
    }
}

fn collect_tool_source_value(
    source: &Map<String, Value>,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) {
    let mut collected = Vec::new();
    collect_str_fields_value(source, &["name", "description"], &mut collected);
    if let Some(parameters) = source.get("parameters").and_then(Value::as_object)
        && let Ok(serialized) = serde_json::to_string(parameters)
    {
        collected.push(serialized);
    }
    append_tool_texts_raw(inputs, collected, want_texts);
}

fn collect_str_fields_value(source: &Map<String, Value>, keys: &[&str], out: &mut Vec<String>) {
    for key in keys {
        if let Some(value) = source
            .get(*key)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        {
            out.push(value.to_string());
        }
    }
}

fn append_tool_texts_raw(inputs: &mut RawChatInputs, collected: Vec<String>, want_texts: bool) {
    for text in collected {
        if want_texts {
            inputs.texts.push(text.clone());
        }
        inputs.tool_texts.push(text);
    }
}

fn walk_flat_fallbacks_raw(
    body: &RawChatBody<'_>,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) -> Result<()> {
    // `extract_payload` prices a top-level token-ID list only under `prompt`;
    // a generic top-level `token_ids` field is validated but not priced.
    if let Some(prompt) = &body.prompt
        && append_string_or_list_value(prompt, inputs, want_texts)
    {
        return Ok(());
    }
    if let Some(input) = body.input {
        let value: Value = serde_json::from_str(input.get())?;
        if append_string_or_list_value(&value, inputs, want_texts) {
            return Ok(());
        }
    }
    if let (Some(query), Some(passages)) = (&body.query, &body.passages)
        && append_query_passages_value(query, passages, inputs, want_texts)
    {
        return Ok(());
    }
    if let Some(inputs_value) = &body.inputs
        && let Some(text) = inputs_value.as_str()
        && want_texts
    {
        inputs.texts.push(text.to_string());
    }
    Ok(())
}

fn append_string_or_list_value(
    value: &Value,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) -> bool {
    if let Some(text) = value.as_str() {
        if want_texts {
            inputs.texts.push(text.to_string());
        }
        return true;
    }
    let Some(list) = value.as_array() else {
        return false;
    };
    if list.iter().all(Value::is_string) {
        if want_texts {
            inputs.texts.extend(
                list.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string),
            );
        }
        return true;
    }
    if !list.is_empty() && list.iter().all(|item| item.as_i64().is_some()) {
        inputs.pretokenised_token_count += list.len() as u64;
        return true;
    }
    if !list.is_empty()
        && list.iter().all(|item| {
            item.as_array()
                .is_some_and(|inner| inner.iter().all(|value| value.as_i64().is_some()))
        })
    {
        inputs.pretokenised_token_count += list
            .iter()
            .filter_map(Value::as_array)
            .map(|inner| inner.len() as u64)
            .sum::<u64>();
        return true;
    }
    false
}

fn append_query_passages_value(
    query: &Value,
    passages: &Value,
    inputs: &mut RawChatInputs,
    want_texts: bool,
) -> bool {
    let Some(query) = query.as_str() else {
        return false;
    };
    let Some(passages) = passages.as_array() else {
        return false;
    };
    if want_texts {
        inputs.texts.push(query.to_string());
    }
    for passage in passages {
        if let Some(text) = passage.as_str() {
            if want_texts {
                inputs.texts.push(text.to_string());
            }
        } else if let Some(text) = passage
            .as_object()
            .and_then(|object| object.get("text"))
            .and_then(Value::as_str)
            && want_texts
        {
            inputs.texts.push(text.to_string());
        }
    }
    true
}

/// Tool texts `extract_payload` derives from a captured request's item arrays.
///
/// The recorded-count shortcut skips the `Value` decode, but `Turn::tool_tokens`
/// must still match what that decode produced. `extract_payload` collects tool
/// text from `messages`/`input` items typed `function_call` or
/// `function_call_output`, and from role-less `tool_calls` items, independently
/// of the top-level `tools` field. This reads exactly those fields from the
/// borrowed slices, in the same order, without materializing a tree.
fn borrowed_tool_texts(messages: &RawValue, input: Option<&RawValue>) -> Result<Vec<String>> {
    let mut tool_texts = Vec::new();
    // `extract_payload::walk_items_arrays` visits the item arrays in this fixed
    // order and walks each one only when it is a non-empty array whose items
    // include an object carrying a `role` or `type` key.
    for raw in [Some(messages), input].into_iter().flatten() {
        if !raw_is_json_array(raw) {
            continue;
        }
        let items: Vec<LaxObject<CapturedItemToolTexts>> = serde_json::from_str(raw.get())?;
        if items.is_empty()
            || !items
                .iter()
                .filter_map(|item| item.0.as_ref())
                .any(CapturedItemToolTexts::has_role_or_type)
        {
            continue;
        }
        for item in items.iter().filter_map(|item| item.0.as_ref()) {
            item.collect_tool_texts(&mut tool_texts);
        }
    }
    Ok(tool_texts)
}

/// One `messages`/`input` item's tool-relevant fields.
#[derive(Default, Deserialize)]
struct CapturedItemToolTexts {
    /// Present whenever the item carries the key, including an explicit null.
    /// `role` or `type` presence is what makes `extract_payload` walk the array.
    #[serde(default)]
    role: Present<LaxStr>,
    #[serde(default, rename = "type")]
    item_type: Present<LaxStr>,
    #[serde(default)]
    name: LaxStr,
    #[serde(default)]
    arguments: LaxStr,
    #[serde(default)]
    output: LaxStr,
    #[serde(default)]
    tool_calls: LaxArray<LaxObject<CapturedToolCallToolTexts>>,
}

impl CapturedItemToolTexts {
    fn has_role_or_type(&self) -> bool {
        self.role.0.is_some() || self.item_type.0.is_some()
    }

    /// A string `role` routes `tool_calls` to the rendered message text instead
    /// of the tool ledger.
    fn role_is_string(&self) -> bool {
        self.role.0.as_ref().is_some_and(|role| role.0.is_some())
    }

    fn item_type(&self) -> Option<&str> {
        self.item_type.0.as_ref().and_then(|ty| ty.0.as_deref())
    }

    /// Append the tool texts `extract_payload::walk_item` collects from this
    /// item, in the same order.
    fn collect_tool_texts(&self, out: &mut Vec<String>) {
        // `walk_item_tool_calls`: role-less items contribute their function
        // name/arguments; a string role routes them to `texts` only, so they
        // are not tool text.
        if !self.role_is_string() {
            for call in self.tool_calls.0.iter().filter_map(|call| call.0.as_ref()) {
                if let Some(function) = call.function.0.as_ref() {
                    push_tool_text(out, function.name.0.as_deref());
                    push_tool_text(out, function.arguments.0.as_deref());
                }
            }
        }
        // `walk_item_function_call`.
        match self.item_type() {
            Some("function_call") => {
                push_tool_text(out, self.name.0.as_deref());
                push_tool_text(out, self.arguments.0.as_deref());
            }
            Some("function_call_output") => push_tool_text(out, self.output.0.as_deref()),
            _ => {}
        }
    }
}

/// Push a collected field the way `extract_payload::collect_str_fields` does:
/// only a non-empty JSON string contributes.
fn push_tool_text(out: &mut Vec<String>, value: Option<&str>) {
    if let Some(value) = value.filter(|value| !value.is_empty()) {
        out.push(value.to_owned());
    }
}

/// One replayed `tool_calls` entry.
#[derive(Default, Deserialize)]
struct CapturedToolCallToolTexts {
    #[serde(default)]
    function: LaxObject<CapturedFunctionToolTexts>,
}

/// One `tool_calls[].function` object.
#[derive(Default, Deserialize)]
struct CapturedFunctionToolTexts {
    #[serde(default)]
    name: LaxStr,
    #[serde(default)]
    arguments: LaxStr,
}

/// Distinguishes an absent field from a present one, including an explicit
/// `null`, so a key-presence check matches `Map::contains_key`.
#[derive(Default)]
struct Present<T>(Option<T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Present<T> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Present(Some(T::deserialize(deserializer)?)))
    }
}

/// A JSON value classified as a string or not, validated but not retained.
/// Mirrors `Value::as_str`: every non-string value yields `None`.
#[derive(Default)]
struct LaxStr(Option<String>);

impl<'de> Deserialize<'de> for LaxStr {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(LaxStrVisitor)
    }
}

struct LaxStrVisitor;

impl<'de> Visitor<'de> for LaxStrVisitor {
    type Value = LaxStr;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(Some(value.to_owned())))
    }

    fn visit_string<E: serde::de::Error>(
        self,
        value: String,
    ) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(Some(value)))
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(None))
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(None))
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(None))
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(None))
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(LaxStr(None))
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(LaxStr(None))
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while map.next_entry::<ValidatedSkip, ValidatedSkip>()?.is_some() {}
        Ok(LaxStr(None))
    }
}

/// A JSON array of `T`, or empty for any non-array value.
#[derive(Default)]
struct LaxArray<T>(Vec<T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for LaxArray<T> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(LaxArrayVisitor(std::marker::PhantomData))
    }
}

struct LaxArrayVisitor<T>(std::marker::PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for LaxArrayVisitor<T> {
    type Value = LaxArray<T>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element::<T>()? {
            values.push(value);
        }
        Ok(LaxArray(values))
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while map.next_entry::<ValidatedSkip, ValidatedSkip>()?.is_some() {}
        Ok(LaxArray(Vec::new()))
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(LaxArray(Vec::new()))
    }
}

/// A JSON object of `T`, or `None` for any non-object value.
#[derive(Default)]
struct LaxObject<T>(Option<T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for LaxObject<T> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(LaxObjectVisitor(std::marker::PhantomData))
    }
}

struct LaxObjectVisitor<T>(std::marker::PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for LaxObjectVisitor<T> {
    type Value = LaxObject<T>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
        Ok(LaxObject(Some(T::deserialize(
            serde::de::value::MapAccessDeserializer::new(map),
        )?)))
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(LaxObject(None))
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(LaxObject(None))
    }
}

/// The load side's borrowing view of a captured request.
///
/// `parse_capture` needs one array check and two integers out of a request, so
/// it reads those fields raw and leaves the document untouched for
/// [`SageMakerDataCaptureComposer::compose`], which owns the per-record full
/// decode.
///
/// The field rules match `serde_json::Value` exactly:
///
/// * A duplicate key takes its last value, the way repeated insertion into a
///   `Value` map does.
/// * A non-object document has no fields, the way `Value::get` reports for a
///   string, number, boolean, array, or null request.
/// * A value stays raw (explicit `null` included), so the caller can tell an
///   explicit null from an absent key.
#[derive(Default)]
struct CaptureRequestHeader<'a> {
    messages: Option<&'a RawValue>,
    max_tokens: Option<&'a RawValue>,
    max_completion_tokens: Option<&'a RawValue>,
}

impl<'de> Deserialize<'de> for CaptureRequestHeader<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = CaptureRequestHeader<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON request body")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut header = CaptureRequestHeader::default();
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    // Capturing every value as a borrowed `RawValue` retains
                    // the bytes without building a tree. That capture is a
                    // lexical scan, though, so validate the retained bytes
                    // under the rules the `Value` reader applied before the
                    // caller can rely on them.
                    let value: &RawValue = map.next_value()?;
                    validate_captured_member::<A::Error>(value)?;
                    match key.as_ref() {
                        "messages" => header.messages = Some(value),
                        "max_tokens" => header.max_tokens = Some(value),
                        "max_completion_tokens" => header.max_completion_tokens = Some(value),
                        _ => {}
                    }
                }
                Ok(header)
            }

            // An array request has no keys either; consume it so the document
            // is still fully validated under the `Value` reader's rules.
            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<ValidatedSkip>()?.is_some() {}
                Ok(CaptureRequestHeader::default())
            }

            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }

            fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }

            fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }

            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }

            fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(CaptureRequestHeader::default())
            }
        }

        deserializer.deserialize_any(HeaderVisitor)
    }
}

/// Validate one captured request member under the `Value` reader's rules.
///
/// A borrowed `RawValue` is filled by a lexical scan: it checks JSON syntax
/// and the value's UTF-8, but not number range, nesting depth, or escape
/// codepoints. Re-parse the retained bytes through [`ValidatedSkip`], which
/// drives `deserialize_any` and enforces exactly what `Value` did. The scan
/// allocates nothing and the bytes stay borrowed.
fn validate_captured_member<E: serde::de::Error>(value: &RawValue) -> std::result::Result<(), E> {
    serde_json::from_str::<ValidatedSkip>(value.get())
        .map(|_| ())
        .map_err(E::custom)
}

/// Whether a captured request's `messages` value is a JSON array.
///
/// A `RawValue` is one complete JSON value, so its first non-whitespace byte
/// identifies the type without decoding it.
fn raw_is_json_array(raw: &RawValue) -> bool {
    raw.get().trim_start().starts_with('[')
}

/// How one optional integer field of a captured request reads.
enum RequestInteger {
    /// The key is absent or explicitly null; the oracle treats both as absent.
    Absent,
    /// The key is present and not null. `None` means the value is not a
    /// non-negative JSON integer, which ends the precedence chain rather than
    /// falling through to the next key.
    Present(Option<u64>),
}

fn request_integer(raw: Option<&RawValue>) -> RequestInteger {
    let Some(raw) = raw else {
        return RequestInteger::Absent;
    };
    match serde_json::from_str::<Option<u64>>(raw.get()) {
        Ok(None) => RequestInteger::Absent,
        Ok(Some(value)) => RequestInteger::Present(Some(value)),
        Err(_) => RequestInteger::Present(None),
    }
}

struct ParsedCapture {
    timestamp_ms: f64,
    input_wire: Bytes,
    /// The three scalars the composer reads, handed over typed instead of as a
    /// three-key `Value` map the composer would look up again.
    typed: SageMakerRow,
}

fn capture_row(capture: ParsedCapture, origin: RowOrigin) -> (f64, RawRow) {
    (
        capture.timestamp_ms,
        RawRow {
            source_scope: None,
            value: Value::Null,
            wire: Some(capture.input_wire),
            session_id: None,
            group_key: None,
            typed: Some(TypedRowPayload::SageMaker(Box::new(capture.typed))),
            origin,
        },
    )
}

/// Load one capture shard without materializing a `serde_json::Value` tree per
/// record.
///
/// A capture line is dominated by the base64 `endpointInput` body, and the
/// loader only ever needs three scalars from it plus `usage.prompt_tokens` from
/// the response. The tree reader built a `Value` over the whole encoded line,
/// then a second over the decoded request, then a third over the decoded
/// response — all three discarded immediately. The borrowed views below read
/// the same fields straight from the line's bytes.
fn load_capture_file(path: &Path) -> Result<Vec<(f64, RawRow)>> {
    let bytes = Bytes::from(read_plain_file(path)?);
    load_capture_bytes(&bytes, Some(path))
}

/// [`load_capture_file`] over an owned buffer, sharing the caller's framing.
fn load_capture_bytes(bytes: &Bytes, path: Option<&Path>) -> Result<Vec<(f64, RawRow)>> {
    let shared_path: Option<Arc<Path>> = path.map(Arc::from);
    let mut decoded = Vec::new();
    for (line_index, line) in universal_jsonl_lines(bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let origin = match &shared_path {
            Some(path) => RowOrigin::FileLine {
                path: Arc::clone(path),
                line: line_index + 1,
            },
            None => RowOrigin::Inline { index: line_index },
        };
        let capture = parse_capture_line(line, &origin)?;
        decoded.push(capture_row(capture, origin));
    }
    Ok(decoded)
}

/// Borrowed shape of one capture line.
///
/// Every field is a [`RawValue`] so a wrong nested type falls through to the
/// same validation error the `Value` reader produced, rather than surfacing a
/// serde message: the typed view must not accept or reject anything the tree
/// reader did not.
#[derive(Debug, Deserialize)]
struct CaptureLineRaw<'a> {
    #[serde(rename = "eventMetadata", default, borrow)]
    event_metadata: Option<&'a RawValue>,
    #[serde(rename = "captureData", default, borrow)]
    capture_data: Option<&'a RawValue>,
}

#[derive(Debug, Deserialize)]
struct CaptureEventRaw<'a> {
    #[serde(rename = "inferenceTime", default, borrow)]
    inference_time: Option<&'a RawValue>,
}

#[derive(Debug, Deserialize)]
struct CaptureDataRaw<'a> {
    #[serde(rename = "endpointInput", default, borrow)]
    endpoint_input: Option<&'a RawValue>,
    #[serde(rename = "endpointOutput", default, borrow)]
    endpoint_output: Option<&'a RawValue>,
}

#[derive(Debug, Deserialize)]
struct CaptureEntryRaw<'a> {
    #[serde(default, borrow)]
    data: Option<&'a RawValue>,
    #[serde(default, borrow)]
    encoding: Option<&'a RawValue>,
}

/// The three scalars the loader reads out of a decoded capture request.
#[derive(Debug, Deserialize)]
struct CapturedRequestScalars<'a> {
    #[serde(default, borrow)]
    messages: Option<&'a RawValue>,
    #[serde(rename = "max_tokens", default, borrow)]
    max_tokens: Option<&'a RawValue>,
    #[serde(rename = "max_completion_tokens", default, borrow)]
    max_completion_tokens: Option<&'a RawValue>,
}

#[derive(Debug, Deserialize)]
struct CapturedOutputScalars<'a> {
    #[serde(default, borrow)]
    usage: Option<&'a RawValue>,
}

#[derive(Debug, Deserialize)]
struct CapturedUsageScalars<'a> {
    #[serde(rename = "prompt_tokens", default, borrow)]
    prompt_tokens: Option<&'a RawValue>,
}

/// A JSON string field, borrowed when the authored text has no escapes.
fn json_str(value: &RawValue) -> Option<Cow<'_, str>> {
    let parsed: Cow<'_, str> = serde_json::from_str(value.get()).ok()?;
    Some(parsed)
}

/// `Value::as_u64` semantics over raw text: only an unsigned integer literal
/// qualifies, so `"9"`, `9.0`, `-1`, and `null` all read as absent.
fn json_u64(value: &RawValue) -> Option<u64> {
    serde_json::from_str::<u64>(value.get()).ok()
}

fn is_json_null(value: &RawValue) -> bool {
    value.get() == "null"
}

/// [`parse_capture`] over one authored line, without a `Value` tree.
fn parse_capture_line(line: &[u8], origin: &RowOrigin) -> Result<ParsedCapture> {
    let raw: &RawValue = serde_json::from_slice(line)
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
    // A non-object line has no `eventMetadata`, which is the reader's error.
    let row = serde_json::from_str::<CaptureLineRaw<'_>>(raw.get()).ok();
    let row = row.ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: missing eventMetadata object"))
    })?;
    let event = row
        .event_metadata
        .and_then(|raw| serde_json::from_str::<CaptureEventRaw<'_>>(raw.get()).ok())
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: missing eventMetadata object"))
        })?;
    let timestamp_value = event
        .inference_time
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: missing inferenceTime")))?;
    let timestamp = json_str(timestamp_value).ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: invalid inferenceTime: expected string"))
    })?;
    let timestamp_ms = parse_iso8601_ms(timestamp.as_ref()).map_err(|message| {
        DatasetError::Validation(format!("{origin}: invalid inferenceTime: {message}"))
    })?;
    let capture = row
        .capture_data
        .and_then(|raw| serde_json::from_str::<CaptureDataRaw<'_>>(raw.get()).ok())
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: missing captureData object")))?;
    let input_wire = decode_capture_entry_raw(capture.endpoint_input, origin, "endpointInput")?
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: unsupported endpointInput")))?;
    let input_raw: &RawValue = serde_json::from_slice(&input_wire).map_err(|error| {
        DatasetError::Validation(format!("{origin}: invalid captured request JSON: {error}"))
    })?;
    let input = serde_json::from_str::<CapturedRequestScalars<'_>>(input_raw.get()).ok();
    let is_messages_array = input
        .as_ref()
        .and_then(|input| input.messages)
        // `RawValue` is validated JSON, so a leading `[` is exactly `is_array`.
        .is_some_and(|messages| messages.get().trim_start().starts_with('['));
    if !is_messages_array {
        return Err(DatasetError::Validation(format!(
            "{origin}: captured request has no messages array"
        )));
    }
    let input_length = decode_capture_entry_raw(capture.endpoint_output, origin, "endpointOutput")?
        .and_then(|wire| {
            let raw: &RawValue = serde_json::from_slice(&wire).ok()?;
            let output: CapturedOutputScalars<'_> = serde_json::from_str(raw.get()).ok()?;
            let usage: CapturedUsageScalars<'_> = serde_json::from_str(output.usage?.get()).ok()?;
            json_u64(usage.prompt_tokens?)
        });
    // The oracle reads a present JSON null as absent
    // (`input_data.get("max_tokens")` returns None for an explicit null and
    // falls back to `max_completion_tokens`); filter nulls before the fallback
    // so the precedence chain matches exactly.
    let output_length = input
        .as_ref()
        .and_then(|input| input.max_tokens.filter(|value| !is_json_null(value)))
        .or_else(|| input.as_ref().and_then(|input| input.max_completion_tokens))
        .and_then(json_u64);
    Ok(ParsedCapture {
        timestamp_ms,
        input_wire,
        typed: SageMakerRow {
            timestamp_ms,
            input_length,
            output_length,
        },
    })
}

fn parse_capture(value: &Value, origin: &impl std::fmt::Display) -> Result<ParsedCapture> {
    let event = value
        .get("eventMetadata")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: missing eventMetadata object"))
        })?;
    let timestamp_value = event
        .get("inferenceTime")
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: missing inferenceTime")))?;
    let timestamp = timestamp_value.as_str().ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: invalid inferenceTime: expected string"))
    })?;
    let timestamp_ms = parse_iso8601_ms(timestamp).map_err(|message| {
        DatasetError::Validation(format!("{origin}: invalid inferenceTime: {message}"))
    })?;
    let capture = value
        .get("captureData")
        .and_then(Value::as_object)
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: missing captureData object")))?;
    let input_wire = decode_capture_entry(capture.get("endpointInput"), origin, "endpointInput")?
        .ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: unsupported endpointInput"))
    })?;
    // Read only the fields the load side uses. Decoding the whole request here
    // built a full `Value` tree per record for one array check and two
    // integers; the composer decodes the same bytes for its own composition
    // pass, and that is now the only full decode per record.
    let header: CaptureRequestHeader<'_> =
        serde_json::from_slice(&input_wire).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid captured request JSON: {error}"))
        })?;
    if !header.messages.is_some_and(raw_is_json_array) {
        return Err(DatasetError::Validation(format!(
            "{origin}: captured request has no messages array"
        )));
    }
    let output = decode_capture_entry(capture.get("endpointOutput"), origin, "endpointOutput")?
        .and_then(|wire| serde_json::from_slice::<Value>(&wire).ok());
    let input_length = output
        .as_ref()
        .and_then(|value| value.get("usage"))
        .and_then(|usage| usage.get("prompt_tokens"))
        .and_then(Value::as_u64);
    // The oracle reads a present JSON null as absent
    // (`input_data.get("max_tokens")` returns None for an explicit null and
    // falls back to `max_completion_tokens`); a present non-null value that is
    // not a non-negative integer stops the chain instead of falling through.
    let output_length = match request_integer(header.max_tokens) {
        RequestInteger::Present(value) => value,
        RequestInteger::Absent => match request_integer(header.max_completion_tokens) {
            RequestInteger::Present(value) => value,
            RequestInteger::Absent => None,
        },
    };
    Ok(ParsedCapture {
        timestamp_ms,
        input_wire,
        typed: SageMakerRow {
            timestamp_ms,
            input_length,
            output_length,
        },
    })
}

fn decode_capture_entry(
    entry: Option<&Value>,
    origin: &impl std::fmt::Display,
    field: &str,
) -> Result<Option<Bytes>> {
    let Some(entry) = entry.and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(data) = entry.get("data").and_then(Value::as_str) else {
        return Ok(None);
    };
    match entry
        .get("encoding")
        .and_then(Value::as_str)
        .unwrap_or("BASE64")
    {
        "JSON" => Ok(Some(Bytes::copy_from_slice(data.as_bytes()))),
        "BASE64" => STANDARD
            .decode(data)
            .map(Bytes::from)
            .map(Some)
            .map_err(|error| {
                DatasetError::Validation(format!("{origin}: invalid {field} base64: {error}"))
            }),
        _ => Ok(None),
    }
}

/// [`decode_capture_entry`] over a borrowed entry, without a `Value` tree.
fn decode_capture_entry_raw(
    entry: Option<&RawValue>,
    origin: &impl std::fmt::Display,
    field: &str,
) -> Result<Option<Bytes>> {
    let Some(entry) =
        entry.and_then(|raw| serde_json::from_str::<CaptureEntryRaw<'_>>(raw.get()).ok())
    else {
        return Ok(None);
    };
    let Some(data) = entry.data.and_then(json_str) else {
        return Ok(None);
    };
    match entry
        .encoding
        .and_then(json_str)
        .as_deref()
        .unwrap_or("BASE64")
    {
        "JSON" => Ok(Some(Bytes::copy_from_slice(data.as_bytes()))),
        "BASE64" => STANDARD
            .decode(data.as_ref())
            .map(Bytes::from)
            .map(Some)
            .map_err(|error| {
                DatasetError::Validation(format!("{origin}: invalid {field} base64: {error}"))
            }),
        _ => Ok(None),
    }
}

fn parse_iso8601_ms(value: &str) -> std::result::Result<f64, String> {
    if let Ok(datetime) = DateTime::parse_from_rfc3339(value) {
        return Ok(datetime.timestamp_micros() as f64 / 1_000.0);
    }
    let naive = NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f")
        .map_err(|error| error.to_string())?;
    Ok(naive.and_utc().timestamp_micros() as f64 / 1_000.0)
}

fn directory_starts_with_capture(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let Some(file) = recursive_jsonl(path)
        .ok()
        .and_then(|files| files.into_iter().min())
    else {
        return false;
    };
    // Detection inspects one record: reading the whole shard into memory to
    // shape-check its first line costs the corpus size on every probe.
    let framing = crate::dataset::loader::JsonlFraming::Universal;
    let Some(line) = crate::dataset::loaders::first_record_line(&file, framing) else {
        return false;
    };
    serde_json::from_slice::<Value>(&line)
        .ok()
        .is_some_and(|value| {
            value.get("captureData").is_some() && value.get("eventMetadata").is_some()
        })
}

/// Collect every `.jsonl` file under `path`, matching the oracle's
/// `sorted(path.rglob("*.jsonl"))`.
///
/// The authored root is followed even when it is a symlink, but a symlinked
/// *subdirectory* is not descended: `rglob` never enters one and the plan-time
/// trace counter and format probe do not either, so no directory cycle is
/// reachable and a symlinked directory cannot add rows the planner never
/// counted. Symlinked files are matched by extension like `rglob` does; the
/// no-follow plan-time counter does not count them, so a corpus with a
/// symlinked `.jsonl` leaf still loads more rows than planned (inherited, see
/// the dataset selection semantics this loader follows).
fn recursive_jsonl(path: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(path) = stack.pop() {
        // `read_dir` order is filesystem-defined. Visit children in path order
        // so the discovered paths, the equal-timestamp row order and the
        // positional session identities never depend on enumeration order.
        // `DirEntry::file_type` does not follow symlinks; a failure to
        // classify an entry falls through to the extension test, as the
        // followed `is_dir` probe this replaces did.
        let mut children = std::fs::read_dir(&path)?
            .map(|entry| entry.map(|entry| (entry.path(), entry.file_type().ok())))
            .collect::<std::io::Result<Vec<_>>>()?;
        children.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
        let mut directories = Vec::new();
        for (child, file_type) in children {
            match file_type {
                Some(file_type) if file_type.is_dir() => directories.push(child),
                Some(file_type) if file_type.is_symlink() && child.is_dir() => {
                    tracing::warn!(
                        path = %child.display(),
                        "SageMaker capture directories do not follow symlinked directories; \
                         skipping this link and any captures behind it"
                    );
                }
                _ if child.extension().and_then(|extension| extension.to_str())
                    == Some("jsonl") =>
                {
                    files.push(child);
                }
                _ => {}
            }
        }
        // The stack pops last-in first; reverse so directories are visited in
        // ascending path order.
        stack.extend(directories.into_iter().rev());
    }
    Ok(files)
}

fn message_payload(messages: &RawValue, tools: Option<&RawValue>) -> Result<Value> {
    let messages: Value = serde_json::from_str(messages.get())?;
    let mut object = Map::new();
    object.insert("messages".into(), messages);
    if let Some(tools) = tools {
        object.insert("tools".into(), serde_json::from_str(tools.get())?);
    }
    Ok(Value::Object(object))
}

/// Count a payload's input tokens with a per-session memo of each text's count.
fn input_tokens_cached(
    value: &Value,
    tokenizer: &dyn TextTokenizer,
    cache: &mut Option<MooncakeTokenCache<'_>>,
) -> Result<u64> {
    let extracted = extract_payload(value);
    let mut count = extracted.pretokenised_token_count;
    for text in extracted.texts {
        count = add_tokens_cached(count, &text, tokenizer, cache)?;
    }
    Ok(count)
}

fn input_tokens_excluding_tools_raw(
    extracted: &RawChatInputs,
    tokenizer: &dyn TextTokenizer,
) -> Result<u64> {
    input_tokens_excluding_tool_texts(
        extracted.pretokenised_token_count,
        &extracted.texts,
        &extracted.tool_texts,
        tokenizer,
    )
}

/// Count the prompt without the tool texts that `tool_tokens` already priced.
fn input_tokens_excluding_tool_texts(
    pretokenised_token_count: u64,
    texts: &[String],
    tool_texts: &[String],
    tokenizer: &dyn TextTokenizer,
) -> Result<u64> {
    let mut tool_counts = HashMap::<&str, usize>::new();
    for text in tool_texts {
        *tool_counts.entry(text).or_default() += 1;
    }
    let mut count = pretokenised_token_count;
    for text in texts {
        if let Some(remaining) = tool_counts.get_mut(text.as_str())
            && *remaining > 0
        {
            *remaining -= 1;
            continue;
        }
        count = add_tokens(count, text, tokenizer)?;
    }
    Ok(count)
}

/// The prompt count without the tool texts `tool_tokens` already priced, with a
/// per-session memo of each text's count.
fn input_tokens_excluding_tools_cached(
    extracted: &aiperf_core::endpoints::models::ExtractedPayload,
    tokenizer: &dyn TextTokenizer,
    cache: &mut Option<MooncakeTokenCache<'_>>,
) -> Result<u64> {
    let mut tool_counts = HashMap::<&str, usize>::new();
    for text in &extracted.tool_texts {
        *tool_counts.entry(text).or_default() += 1;
    }
    let mut count = extracted.pretokenised_token_count;
    for text in &extracted.texts {
        if let Some(remaining) = tool_counts.get_mut(text.as_str())
            && *remaining > 0
        {
            *remaining -= 1;
            continue;
        }
        count = add_tokens_cached(count, text, tokenizer, cache)?;
    }
    Ok(count)
}

fn add_tokens(count: u64, text: &str, tokenizer: &dyn TextTokenizer) -> Result<u64> {
    count
        .checked_add(tokenizer.count(text)? as u64)
        .ok_or_else(|| DatasetError::Validation("trace token count overflowed u64".into()))
}

/// [`add_tokens`] that reuses this session's memoized count for a text it
/// already counted. The count is exactly `encode(text).len()`, so a hit and a
/// miss produce the same total.
fn add_tokens_cached(
    count: u64,
    text: &str,
    tokenizer: &dyn TextTokenizer,
    cache: &mut Option<MooncakeTokenCache<'_>>,
) -> Result<u64> {
    count
        .checked_add(cached_token_count(text, tokenizer, cache)?)
        .ok_or_else(|| DatasetError::Validation("trace token count overflowed u64".into()))
}

/// Retain a borrowed JSON slice as a subslice of the buffer it was decoded from.
///
/// `raw` was decoded from `wire`, so its text is a subslice of `wire`'s
/// allocation and retaining it costs a refcount bump instead of a copy of the
/// whole field. The range is checked rather than assumed: a decoder that ever
/// hands back an owned view falls back to a copy instead of panicking.
fn borrowed_slice(wire: &Bytes, raw: &RawValue) -> Bytes {
    let bytes = raw.get().as_bytes();
    let base = wire.as_ptr() as usize;
    let start = bytes.as_ptr() as usize;
    let end = start.saturating_add(bytes.len());
    if start >= base && end <= base.saturating_add(wire.len()) {
        wire.slice(start - base..end - base)
    } else {
        Bytes::copy_from_slice(bytes)
    }
}

/// Check a retained raw field is a non-empty JSON array.
///
/// The retained bytes are re-read with the same validation the discarded
/// `Value` decode applied — number range, Unicode, and nesting depth — but
/// without keeping the tree. A lexical shape check (first byte `[`, last byte
/// `]`) skipped that validation, so a member the `Value` reader rejected as
/// out of range or too deeply nested passed here and failed later, in a
/// different phase and with a different message. The validating pass allocates
/// no per-element nodes, which is what the discarded tree cost on a `messages`
/// array that is the bulk of a trace row: for `h_cua_perf`'s 557 MB of authored
/// rows it dominated the load's allocation count.
///
/// A top-level JSON array always begins with `[`, and `Value`'s raw-value
/// sentinel special case applies only to an object, which begins with `{`. So
/// this dispatch is exact: the array path walks and counts elements with the
/// shared [`ValidatedSkip`], and every other root — including a sentinel-wrapped
/// document whose shape only `Value` can decide — is decoded by `Value` itself.
/// Both paths apply the same acceptance rules; the dispatch only chooses which
/// reader runs.
fn validate_raw_array(
    value: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    let raw = value.get();
    let non_empty_array = if raw.trim_start().starts_with('[') {
        let shape: RawArrayShape = serde_json::from_str(raw).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid {field} JSON: {error}"))
        })?;
        shape.non_empty_array
    } else {
        let decoded: Value = serde_json::from_str(raw).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid {field} JSON: {error}"))
        })?;
        decoded
            .as_array()
            .is_some_and(|entries| !entries.is_empty())
    };
    if !non_empty_array {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be a non-empty array"
        )));
    }
    Ok(())
}

/// The one fact [`validate_raw_array`] needs from an array root.
///
/// Elements are walked with the shared [`ValidatedSkip`], so a member the
/// `Value` reader rejected — an out-of-range number, an invalid escape, a value
/// past the recursion limit, or a map whose first key is serde_json's
/// raw-value sentinel — is rejected here with the same acceptance rules.
struct RawArrayShape {
    non_empty_array: bool,
}

impl<'de> Deserialize<'de> for RawArrayShape {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_seq(RawArrayShapeVisitor)
    }
}

struct RawArrayShapeVisitor;

impl<'de> Visitor<'de> for RawArrayShapeVisitor {
    type Value = RawArrayShape;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON array")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut non_empty_array = false;
        while seq.next_element::<ValidatedSkip>()?.is_some() {
            non_empty_array = true;
        }
        Ok(RawArrayShape { non_empty_array })
    }
}

/// Whether a retained `tools` field is a non-empty JSON array of objects.
///
/// The oracle types `tools` `list[dict]`, so the row rule is about shape, not
/// content. Walking the tokens with [`ValidatedSkip`] proves the same shape the
/// discarded `Value` tree proved — number range, string escapes, and nesting
/// depth included — without allocating a map per tool, a vector per array, or a
/// string per key. A `mooncake_hf` trajectory repeats one `tools` block on
/// every assistant boundary, so that discarded tree was built once per record
/// over a per-trajectory invariant.
///
/// This only ever answers the accepted case: a `false` sends the caller back
/// through the `Value` decode, so the refusal text and the accepted row set
/// stay exactly what they were.
fn tools_is_non_empty_object_array(raw: &str) -> bool {
    let mut deserializer = serde_json::Deserializer::from_str(raw);
    match ToolsArray::deserialize(&mut deserializer) {
        Ok(ToolsArray { entries }) => entries > 0 && deserializer.end().is_ok(),
        Err(_) => false,
    }
}

/// A decoded `tools` array: how many entries it held.
struct ToolsArray {
    entries: usize,
}

impl<'de> Deserialize<'de> for ToolsArray {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_seq(ToolsArrayVisitor)
    }
}

struct ToolsArrayVisitor;

impl<'de> Visitor<'de> for ToolsArrayVisitor {
    type Value = ToolsArray;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an array of JSON objects")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut sequence: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut entries = 0_usize;
        while sequence.next_element::<JsonObject>()?.is_some() {
            entries += 1;
        }
        Ok(ToolsArray { entries })
    }
}

/// One `tools` entry, accepted only when it decodes as a JSON object.
struct JsonObject;

impl<'de> Deserialize<'de> for JsonObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_map(JsonObjectVisitor)
    }
}

struct JsonObjectVisitor;

impl<'de> Visitor<'de> for JsonObjectVisitor {
    type Value = JsonObject;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        // `Value`'s decoder reparses a map whose first key is the raw-value
        // sentinel, so an entry that starts with it is not the plain object
        // this scan claims: the payload may reparse to a non-object, or fail
        // to parse at all. Refuse the entry here; the caller then replays the
        // `Value` decode, which is what decided the accepted set before this
        // scan existed.
        if let Some(key) = map.next_key::<SkipKey<'de>>()? {
            if key.is_raw_value() {
                return Err(<A::Error as serde::de::Error>::custom(
                    "a tools entry whose first key is the raw-value sentinel",
                ));
            }
            map.next_value::<ValidatedSkip>()?;
        }
        while map.next_entry::<ValidatedSkip, ValidatedSkip>()?.is_some() {}
        Ok(JsonObject)
    }
}

/// Parse an optional raw JSON object field, validating its shape and
/// returning the parsed map so callers can inspect keys without re-parsing.
fn validate_raw_object(
    value: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
    nonempty: bool,
) -> Result<Option<Map<String, Value>>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let decoded: Value = serde_json::from_str(value.get()).map_err(|error| {
        DatasetError::Validation(format!("{origin}: invalid {field} JSON: {error}"))
    })?;
    let Value::Object(map) = decoded else {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be {}JSON object",
            if nonempty { "a non-empty " } else { "a " }
        )));
    };
    if nonempty && map.is_empty() {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be a non-empty JSON object"
        )));
    }
    Ok(Some(map))
}

fn validate_time(value: Option<f64>, field: &str, origin: &impl std::fmt::Display) -> Result<()> {
    if value.is_some_and(|value| !value.is_finite()) {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be finite"
        )));
    }
    Ok(())
}

fn validate_nonnegative(
    value: Option<f64>,
    field: &str,
    origin: &impl std::fmt::Display,
) -> Result<()> {
    if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be finite and non-negative"
        )));
    }
    Ok(())
}

/// User-facing rendering of an optional millisecond offset.
fn display_offset(offset: Option<f64>) -> String {
    offset.map_or_else(|| "none".to_string(), |value| value.to_string())
}

fn in_window(timestamp: f64, config: &LoadConfig) -> bool {
    config
        .start_offset_ms
        .is_none_or(|start| timestamp >= start)
        && config.end_offset_ms.is_none_or(|end| timestamp <= end)
}

/// The everything-filtered error for one trace loader's configured filters,
/// in the oracle's message shape (see `crate::dataset::loader::everything_filtered_message`).
fn trace_everything_filtered(
    config: &LoadConfig,
    skipped_offsets: u64,
    skipped_max_isl: u64,
) -> DatasetError {
    DatasetError::Validation(everything_filtered_message(
        &trace_source_label(&config.source),
        skipped_offsets,
        skipped_max_isl,
        config.start_offset_ms,
        config.end_offset_ms,
        config.max_input_tokens,
    ))
}

/// One trace pipeline's row-accounting report: rows filtered or capped
/// during loading and composition, with their reasons.
///
/// Offset-window skips and `max_isl` filtering are counted during load;
/// `max_osl` capping is counted during composition. The three INFO lines keep
/// the oracle's documented wording and level (`_log_filtering_summary` at ai-dynamo/aiperf @ a22c1ae83a^), and each is emitted only for a
/// positive count. This shared owner holds their counters; the load site
/// emits the two filter lines (`log_filtering`) and the compose site emits the
/// cap line (`log_capping`). Unlike the oracle, which emits all three together
/// after its load, the cap line therefore appears after composition rather
/// than immediately after the two filter lines, and unrelated output can sit
/// between them. Neither site reports a count the other owns.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TraceRowAccounting {
    /// Rows outside the `--start-offset`/`--end-offset` window.
    skipped_offsets: u64,
    /// Rows whose recorded input length exceeded `--synthesis-max-isl`.
    skipped_max_isl: u64,
    /// Rows whose recorded output length exceeded `--synthesis-max-osl`.
    capped_max_osl: u64,
}

impl TraceRowAccounting {
    /// Record one row the offset window excluded.
    fn offset_skip(&mut self) {
        self.skipped_offsets += 1;
    }

    /// Record one row whose recorded input length exceeded the `max_isl` cap.
    fn max_isl_skip(&mut self) {
        self.skipped_max_isl += 1;
    }

    /// The rows the offset window excluded; the everything-filtered message is
    /// gated on this count.
    fn skipped_offsets(&self) -> u64 {
        self.skipped_offsets
    }

    /// The rows the `max_isl` cap excluded.
    fn skipped_max_isl(&self) -> u64 {
        self.skipped_max_isl
    }

    /// Apply `--synthesis-max-osl` to one trace turn and count recorded output
    /// lengths above the cap. `log_capping` reports a positive total at INFO (oracle `_cap_grouped_traces_max_osl` at ai-dynamo/aiperf @ a22c1ae83a^).
    /// The count describes these recorded lengths, not a later finalizer's
    /// independently sampled output limit.
    pub fn cap_trace_output(&mut self, value: Option<u32>, cap: Option<u32>) -> Option<u32> {
        if let (Some(value), Some(cap)) = (value, cap)
            && value > cap
        {
            self.capped_max_osl += 1;
        }
        cap_output(value, cap)
    }

    /// Emit the load-phase filter lines: the offset window first, then the
    /// input-length cap, each only for a positive count.
    ///
    /// The oracle calls `_log_filtering_summary()` on every load, empty or not.
    /// Mooncake and Bailian skip it only on the everything-filtered raise,
    /// whose own message names the counts; both still summarize a max_isl-only
    /// empty load, Bailian immediately before its generic no-rows error so the
    /// count survives the failure. Burst and SageMaker also summarize empty
    /// loads and never raise that error.
    /// Positive counts imply their corresponding filter was configured.
    fn log_filtering(&self, config: &LoadConfig) {
        if self.skipped_offsets > 0 {
            tracing::info!(
                "Skipped {} traces because they were before the start offset of {} or after the end offset of {}",
                comma_grouped(self.skipped_offsets),
                offset_arg_display(config.start_offset_ms),
                offset_arg_display(config.end_offset_ms),
            );
        }
        if self.skipped_max_isl > 0
            && let Some(cap) = config.max_input_tokens
        {
            tracing::info!(
                "Skipped {} traces because input_length exceeded max_isl of {}",
                comma_grouped(self.skipped_max_isl),
                cap,
            );
        }
    }

    /// Emit the compose-phase capping line only for a positive count,
    /// using the external `_log_filtering_summary` wording and INFO level (ai-dynamo/aiperf @ a22c1ae83a^).
    pub fn log_capping(&self, cap: Option<u32>) {
        let Some(cap) = cap else {
            return;
        };
        if self.capped_max_osl == 0 {
            return;
        }
        tracing::info!(
            "{} traces exceeded max_osl of {cap} and were capped to {cap}",
            aiperf_core::fsio::number_format::comma_u64(self.capped_max_osl)
        );
    }
}

/// Warn once per load about multi-row `messages` sessions that omit
/// `assistant_responses` and look incremental: they replay each row
/// independently under the recorded default, which is likely not the intent.
fn warn_on_implicit_message_deltas(rows: &[RawRow]) {
    // Only an explicit session id can group rows; rows without one are
    // singletons, and the heuristic never fires below two rows. Session order
    // is tracked separately so the reported first session is deterministic
    // (file order), not HashMap iteration order.
    let mut order: Vec<&str> = Vec::new();
    let mut sessions: HashMap<&str, Vec<&MooncakeRow>> = HashMap::new();
    for typed in rows.iter().filter_map(|row| {
        row.typed.as_ref().and_then(|typed| match typed {
            crate::dataset::loader::TypedRowPayload::Mooncake(row) => Some(row.as_ref()),
            crate::dataset::loader::TypedRowPayload::RawPayload(_)
            | crate::dataset::loader::TypedRowPayload::Sharegpt(_)
            | crate::dataset::loader::TypedRowPayload::SpeedBench(_)
            | crate::dataset::loader::TypedRowPayload::SpecBench(_)
            | crate::dataset::loader::TypedRowPayload::MtBench(_)
            | crate::dataset::loader::TypedRowPayload::Bailian(_)
            | crate::dataset::loader::TypedRowPayload::Burst(_)
            | crate::dataset::loader::TypedRowPayload::HfInstruction(_)
            | crate::dataset::loader::TypedRowPayload::SageMaker(_)
            | crate::dataset::loader::TypedRowPayload::SingleTurn(_)
            | crate::dataset::loader::TypedRowPayload::Baseten(_) => None,
        })
    }) {
        if let Some(session) = typed.session_id.as_deref() {
            sessions
                .entry(session)
                .or_insert_with(|| {
                    order.push(session);
                    Vec::new()
                })
                .push(typed);
        }
    }
    let mut suspicious = 0_usize;
    let mut first: Option<&str> = None;
    for session in order {
        if looks_like_implicit_message_deltas(&sessions[session]) {
            suspicious += 1;
            first = first.or(Some(session));
        }
    }
    if suspicious > 0 {
        let first_session = first.unwrap_or("");
        tracing::warn!(
            first_session,
            "Mooncake trace: {suspicious} multi-row messages session(s), including '{first_session}', omit assistant_responses and may contain incremental rows. Defaulting to recorded replays each row independently; live replies and preceding rows are not accumulated. Set assistant_responses='live' on every row for incremental replay, or explicitly set 'recorded' for intentional self-contained requests."
        );
    }
}

/// True when a session's rows are all `messages` rows that omit
/// `assistant_responses` and the message arrays look incremental rather than
/// self-contained: no row carries an assistant message, or some row is not a
/// prefix-preserving extension of the row before it.
///
/// Candidate sessions' message arrays are decoded for the comparison; the
/// retained raw bytes keep this the only *content* read of them at load past
/// validation's shape checks.
fn looks_like_implicit_message_deltas(rows: &[&MooncakeRow]) -> bool {
    if rows.len() < 2 {
        return false;
    }
    let mut message_rows: Vec<Vec<Value>> = Vec::with_capacity(rows.len());
    for row in rows {
        // An explicit mode (even 'recorded') is a deliberate authoring choice.
        if row.response_mode.is_some() {
            return false;
        }
        let Some(messages) = row.messages.as_deref() else {
            return false;
        };
        let Ok(messages) = serde_json::from_str::<Vec<Value>>(messages.get()) else {
            return false;
        };
        message_rows.push(messages);
    }
    let has_assistant = message_rows
        .iter()
        .flatten()
        .any(|message| message.get("role").and_then(Value::as_str) == Some("assistant"));
    if !has_assistant {
        return true;
    }
    message_rows.windows(2).any(|pair| {
        let [previous, current] = pair else {
            return false;
        };
        current.len() < previous.len()
            || previous
                .iter()
                .zip(current.iter())
                .any(|(before, after)| before != after)
    })
}

fn cap_output(value: Option<u32>, cap: Option<u32>) -> Option<u32> {
    match (value, cap) {
        (Some(value), Some(cap)) => Some(value.min(cap)),
        (value, _) => value,
    }
}

fn format_usize(config: &ComposeConfig, key: &str, default: usize) -> Result<usize> {
    config
        .format_options
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| {
                    DatasetError::Validation(format!("trace option {key} must be positive usize"))
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

/// Read an optional finite non-negative f64 format option (seconds-style
/// knobs like `inter_turn_delay_cap_seconds`).
pub(super) fn format_option_f64(config: &ComposeConfig, key: &str) -> Result<Option<f64>> {
    config
        .format_options
        .get(key)
        .map(|value| {
            value
                .as_f64()
                .filter(|value| value.is_finite() && *value >= 0.0)
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "trace option {key} must be finite and non-negative"
                    ))
                })
        })
        .transpose()
}

/// Threshold (ms) above which an *uncapped* recorded delay triggers a
/// load-time warning (oracle `_delay_cap.UNCAPPED_DELAY_WARN_MS`): anything
/// longer than a minute almost certainly is not what the author meant on a
/// per-turn basis, and silently sleeping that long with no cap set is a known
/// footgun.
const UNCAPPED_DELAY_WARN_MS: f64 = 60_000.0;

/// Per-compose recorded-delay clamp with the oracle's `DelayCapTracker`
/// surface: clamps to the optional cap, scrubs non-finite
/// values to absent, and counts so `log_summary` can emit at most one line
/// per compose — a warning for scrubbed non-finite delays, an info summary
/// when the cap fired, or a warning when an absurd delay slipped through
/// with no cap set. Shared by the trace composers and the multi_turn file
/// composer (`loader::simple`), the loaders the oracle equips with a
/// tracker.
pub(super) struct DelayCapTracker {
    cap_ms: Option<f64>,
    capped_count: u64,
    max_observed_ms: f64,
    non_finite_count: u64,
    uncapped_huge_count: u64,
}

impl DelayCapTracker {
    pub(super) fn new(cap_ms: Option<f64>) -> Self {
        Self {
            cap_ms,
            capped_count: 0,
            max_observed_ms: 0.0,
            non_finite_count: 0,
            uncapped_huge_count: 0,
        }
    }

    /// Clamp one authored delay, updating the counters (oracle
    /// `DelayCapTracker.clamp`): non-finite values map to absent; negative
    /// values pass through unchanged and count toward nothing; with no cap,
    /// delays above `UNCAPPED_DELAY_WARN_MS` pass through but are counted for
    /// the warning.
    pub(super) fn clamp(&mut self, delay_ms: Option<f64>) -> Option<f64> {
        let delay = delay_ms?;
        if !delay.is_finite() {
            self.non_finite_count += 1;
            return None;
        }
        if delay < 0.0 {
            return Some(delay);
        }
        if delay > self.max_observed_ms {
            self.max_observed_ms = delay;
        }
        match self.cap_ms {
            Some(cap_ms) if delay > cap_ms => {
                self.capped_count += 1;
                Some(cap_ms)
            }
            None if delay > UNCAPPED_DELAY_WARN_MS => {
                self.uncapped_huge_count += 1;
                Some(delay)
            }
            _ => Some(delay),
        }
    }

    /// Emit the per-compose summary lines, if any (oracle
    /// `DelayCapTracker.log_summary`): the capped summary suppresses the
    /// uncapped-huge warning, as in the oracle.
    pub(super) fn log_summary(&self) {
        if self.non_finite_count > 0 {
            tracing::warn!(
                "Scrubbed {} non-finite inter-turn delay(s) to None (NaN/Inf)",
                comma_grouped(self.non_finite_count),
            );
        }
        match self.cap_ms {
            Some(cap_ms) if self.capped_count > 0 => {
                tracing::info!(
                    "Capped {} inter-turn delays exceeding {}s (max observed: {} ms)",
                    comma_grouped(self.capped_count),
                    float_str(cap_ms / 1000.0),
                    comma_grouped_f1(self.max_observed_ms),
                );
            }
            Some(_) => {}
            None if self.uncapped_huge_count > 0 => {
                tracing::warn!(
                    "Authored inter-turn delay exceeds {:.0}s on {} turn(s) (max observed: {} ms). \
                     The benchmark will sleep for that long before dispatching. \
                     Pass --inter-turn-delay-cap-seconds to clamp, or fix the authored delay.",
                    UNCAPPED_DELAY_WARN_MS / 1000.0,
                    comma_grouped(self.uncapped_huge_count),
                    comma_grouped_f1(self.max_observed_ms),
                );
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    struct HostedHintPolicy;

    impl crate::dataset::loaders::compose::TracePromptStoragePolicy for HostedHintPolicy {
        fn stores_generated_prompt(&self, _hash_ids: &[i64]) -> bool {
            false
        }

        fn captures_scheduling_hints(&self) -> bool {
            true
        }

        fn measures_preparation_time(&self) -> bool {
            false
        }

        fn validate_scheduling_hints(&self, row: &MooncakeRow) -> Result<()> {
            row.scheduling_hints
                .as_ref()
                .map(|_| ())
                .map_err(|error| DatasetError::Validation(error.to_string()))
        }
    }

    #[test]
    fn trace_storage_defaults_preserve_native_metadata_and_timing_policy() {
        use crate::dataset::loaders::compose::{
            HashIdentityTracePromptStorage, TracePromptStoragePolicy,
        };
        for policy in [
            &crate::dataset::loaders::compose::MaterializedTracePromptStorage
                as &dyn TracePromptStoragePolicy,
            &HashIdentityTracePromptStorage,
        ] {
            assert!(!policy.captures_scheduling_hints());
            assert!(policy.measures_preparation_time());
        }
        assert!(HostedHintPolicy.captures_scheduling_hints());
        assert!(!HostedHintPolicy.measures_preparation_time());
    }

    #[test]
    fn structural_hint_retention_requires_explicit_opt_in() {
        let raw = decode_mooncake_row(
            br#"{"input_length":4,"priority":-3,"extra":{"priority":9}}"#,
            &mut HashSet::new(),
        )
        .unwrap();
        let row = mooncake_row_from_raw(RowOrigin::Inline { index: 0 }, raw, None);
        let native = mooncake_row_to_value_row(&row, false).unwrap();
        let hosted = mooncake_row_to_value_row(&row, true).unwrap();
        assert!(native.value.get("priority").is_none());
        assert_eq!(hosted.value["priority"], -3);
        assert_eq!(native.value["extra"], hosted.value["extra"]);
        assert_eq!(native.value["extra"]["priority"], 9);
    }

    #[tokio::test]
    async fn structural_hint_errors_are_hosted_only_and_redacted() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = LoadConfig::new(DatasetSource::Inline(json!([
            {"input_length":4,"output_length":1,"priority":"private-hint-value"}
        ])));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            speedup_ratio: 2.0,
            ..Default::default()
        });
        registry
            .build_dataset(
                Some("mooncake_trace"),
                &source,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        compose.trace_prompt_storage = Arc::new(HostedHintPolicy);
        let error = registry
            .build_dataset(
                Some("mooncake_trace"),
                &source,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("invalid hosted scheduling hint priority")
        );
        assert!(!error.to_string().contains("private-hint-value"));
    }

    #[tokio::test]
    async fn hosted_mooncake_retains_literal_text_exactly_like_native_storage() {
        let literal = "authored literal\nwith trailing spaces  ";
        let source = LoadConfig::new(DatasetSource::Inline(json!([
            {"text_input":literal,"output_length":3}
        ])));
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        for hosted in [false, true] {
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
            if hosted {
                compose.trace_prompt_storage = Arc::new(HostedHintPolicy);
            }
            let dataset = registry
                .build_dataset(Some("mooncake_trace"), &source, &compose, &tokenizer)
                .await
                .unwrap();
            let turn = &dataset.conversations()[0].turns[0];
            assert_eq!(
                turn.input_tokens,
                Some(tokenizer.encode(literal).unwrap().len() as u64)
            );
            assert_eq!(turn.content.len(), 1);
            let handle = turn.content[0].handles[0];
            let node = dataset.segments().required_node(handle).unwrap();
            let bytes = dataset.segments().bytes(node.bytes.unwrap()).unwrap();
            assert_eq!(bytes, literal.as_bytes(), "hosted={hosted}");
        }
    }

    #[tokio::test]
    async fn hosted_burst_gpt_keeps_lengths_without_generated_prompt_content() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens\n1.5,4,3\n2.25,7,5\n",
        )
        .unwrap();
        let source = LoadConfig::new(DatasetSource::Path(path));
        let registry = LoaderRegistry::with_core_formats().unwrap();
        for hosted in [false, true] {
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
            if hosted {
                compose.trace_prompt_storage = Arc::new(HostedHintPolicy);
            }
            let dataset = registry
                .build_dataset(
                    Some("burst_gpt_trace"),
                    &source,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let turns = dataset
                .conversations()
                .iter()
                .flat_map(|conversation| &conversation.turns)
                .collect::<Vec<_>>();
            assert_eq!(turns.len(), 2);
            for (turn, expected) in turns.iter().zip([(1500.0, 4, 3), (2250.0, 7, 5)]) {
                assert_eq!(turn.timestamp_ms, Some(expected.0));
                assert_eq!(turn.input_tokens, Some(expected.1));
                assert_eq!(turn.max_tokens, Some(expected.2));
                assert_eq!(turn.content.is_empty(), hosted);
            }
        }
    }

    #[test]
    fn mooncake_top_level_hints_preserve_unrelated_extra_bytes() {
        let row = br#"{"input_length":6,"priority":-3,"strict_priority":7,"policy_class":"gold","extra":{ "vendor" : [ 1, "kept" ], "flag" : true }}"#;
        let parsed = decode_mooncake_row(row, &mut HashSet::new()).unwrap();
        assert_eq!(
            parsed.extra.unwrap().get(),
            r#"{ "vendor" : [ 1, "kept" ], "flag" : true }"#
        );
        assert_eq!(parsed.hints.priority, Some(-3));
        assert_eq!(parsed.hints.strict_priority, Some(7));
        assert_eq!(parsed.hints.policy_class.as_deref(), Some("gold"));
        assert!(parsed.hint_error.is_none());
        let plain = br#"{"input_length":6,"extra":{ "vendor" : 1.00 }}"#;
        let parsed = decode_mooncake_row(plain, &mut HashSet::new()).unwrap();
        assert_eq!(parsed.hints, Default::default());
        assert_eq!(parsed.extra.unwrap().get(), r#"{ "vendor" : 1.00 }"#);
    }

    #[test]
    fn mooncake_top_level_hint_errors_are_deferred_and_extra_is_untouched() {
        let conflict = br#"{"input_length":6,"priority":-3,"extra":{"priority":5}}"#;
        let parsed = decode_mooncake_row(conflict, &mut HashSet::new()).unwrap();
        assert_eq!(parsed.hints.priority, Some(-3));
        assert_eq!(parsed.extra.unwrap().get(), r#"{"priority":5}"#);
        for row in [
            br#"{"input_length":6,"priority":2147483648}"#.as_slice(),
            br#"{"input_length":6,"strict_priority":-1}"#.as_slice(),
            br#"{"input_length":6,"policy_class":7}"#.as_slice(),
            br#"{"input_length":6,"priority":1.0}"#.as_slice(),
            br#"{"input_length":6,"priority":true}"#.as_slice(),
            br#"{"input_length":6,"priority":[]}"#.as_slice(),
            br#"{"input_length":6,"priority":{"$serde_json::private::RawValue":"1"}}"#.as_slice(),
            br#"{"input_length":6,"policy_class":{"$serde_json::private::RawValue":"\"gold\""}}"#
                .as_slice(),
        ] {
            assert!(
                decode_mooncake_row(row, &mut HashSet::new())
                    .unwrap()
                    .hint_error
                    .is_some()
            );
        }
        let duplicate = br#"{"input_length":6,"priority":1,"priority":2}"#;
        assert!(matches!(
            decode_mooncake_row(duplicate, &mut HashSet::new())
                .unwrap()
                .hint_error,
            Some(crate::dataset::loader::TraceSchedulingHintError::Duplicate(
                "priority"
            ))
        ));
        let same = br#"{"input_length":6,"priority":-3,"extra":{ "priority" : -3 }}"#;
        let parsed = decode_mooncake_row(same, &mut HashSet::new()).unwrap();
        assert_eq!(parsed.extra.unwrap().get(), r#"{ "priority" : -3 }"#);
    }

    #[test]
    fn mooncake_hint_generic_json_admission_and_errors_match_unknown_fields() {
        fn assert_equivalent(field: &str, value: &str) {
            // Equal-width unknown keys exercise the original ValidatedSkip
            // branch at the identical byte, line, and column coordinates.
            let unknown = "x".repeat(field.len());
            for newline in ["", "\n  "] {
                let hint = format!("{{\"input_length\":6,{newline}\"{field}\":{value}}}");
                let unknown_key_row =
                    format!("{{\"input_length\":6,{newline}\"{unknown}\":{value}}}");
                let outcome = |row: &str| {
                    decode_mooncake_row(row.as_bytes(), &mut HashSet::new())
                        .map(|_| ())
                        .map_err(|error| error.to_string())
                };
                assert_eq!(
                    outcome(&hint),
                    outcome(&unknown_key_row),
                    "{field}: {value}"
                );
            }
        }

        for field in ["priority", "strict_priority", "policy_class"] {
            for value in [
                "1e400",
                "-1e400",
                "1e+",
                "null",
                "1.0",
                "tru",
                "[1,]",
                r#""\uD800""#,
                r#""\q""#,
                r#"{"nested":[1,true]}"#,
                r#"{"nested":1e400}"#,
                r#"{"x":1,"x":1e400}"#,
                r#"{"$serde_json::private::RawValue":"[1e400]"}"#,
                r#"{"$serde_json::private::RawValue":"invalid"}"#,
                r#"{"$serde_json::private::RawValue":null}"#,
                r#"{"$serde_json::private::RawValue":"1","tail":2}"#,
            ] {
                assert_equivalent(field, value);
            }
            for depth in 120..132 {
                let value = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
                assert_equivalent(field, &value);
            }
        }
    }

    /// The mooncake stream enforces the oracle's
    /// `type: Literal[mooncake_trace]` on explicit selection — a later
    /// mismatched row in a mixed file rejects; absent/matching pass.
    #[test]
    fn mooncake_stream_rejects_a_mismatched_row_type_literal() {
        let config = LoadConfig::new(DatasetSource::Inline(serde_json::json!([])));
        let mut load = MooncakeStreamLoad::new();
        // Absent type: accepted.
        load.process_line(
            br#"{"input_length":3}"#,
            RowOrigin::Inline { index: 0 },
            &config,
        )
        .expect("absent type");
        // Matching literal: accepted.
        load.process_line(
            br#"{"type":"mooncake_trace","input_length":3}"#,
            RowOrigin::Inline { index: 1 },
            &config,
        )
        .expect("matching literal");
        // A later mismatched row rejects.
        let err = load
            .process_line(
                br#"{"type":"single_turn","input_length":3}"#,
                RowOrigin::Inline { index: 2 },
                &config,
            )
            .expect_err("mismatched literal must reject");
        assert!(err.to_string().contains("incompatible"), "{err}");
    }

    /// The decode fan-out must be observationally identical to the serial
    /// loop: same retained rows in the same order, same skip counters, same
    /// unknown-key set. This pins the ordered-apply contract that keeps
    /// `inputs.json` row order and session grouping stable.
    #[test]
    fn mooncake_parallel_decode_matches_the_serial_loop() {
        let config = LoadConfig::new(DatasetSource::Inline(serde_json::json!([])));
        let corpus = [
            r#"{"_format":{"id":"mooncake_trace","format_version":1}}"#,
            r#"{"input_length":128,"output_length":32,"session_id":"a"}"#,
            r#"{"text_input":"hello","output_length":4,"unknown_one":1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"output_length":8,"session_id":"b"}"#,
            r#"{"input_length":64,"output_length":8,"timestamp":5.0,"session_id":"c"}"#,
            r#"{"payload":{"model":"m"},"output_length":2}"#,
        ]
        .join("\n")
        .into_bytes();
        let framed: Vec<&[u8]> = corpus
            .split(|byte| *byte == b'\n')
            .map(crate::dataset::loader::trim_jsonl_line)
            .filter(|line| !line.is_empty())
            .collect();
        let origins: Vec<RowOrigin> = (0..framed.len())
            .map(|index| RowOrigin::Inline { index })
            .collect();

        let mut parallel = MooncakeStreamLoad::with_fan_out(true);
        parallel
            .process_batch(&framed, &origins, &config)
            .expect("parallel leg");
        let mut serial = MooncakeStreamLoad::with_fan_out(false);
        serial
            .process_batch(&framed, &origins, &config)
            .expect("serial leg");

        assert_eq!(
            format!("{:?}", parallel.rows),
            format!("{:?}", serial.rows),
            "row order and content must match"
        );
        assert_eq!(parallel.accounting, serial.accounting);
        assert_eq!(parallel.unknown_keys, serial.unknown_keys);
        assert!(parallel.unknown_keys.contains("unknown_one"));
        // The leading `_format` header was consumed, not decoded as a row.
        assert_eq!(parallel.rows.len(), 5);
    }

    /// The first error in source order wins even though the fan-out may
    /// complete a later record first, and the header is consumed only at the
    /// file's first record.
    #[test]
    fn mooncake_parallel_decode_reports_the_first_error_in_source_order() {
        let config = LoadConfig::new(DatasetSource::Inline(serde_json::json!([])));
        let framed: &[&[u8]] = &[
            br#"{"input_length":8,"output_length":1}"#,
            br#"{"input_length":8,"output_length":1,"type":"single_turn"}"#,
            br#"{"input_length":8,"output_length":1,"type":"bailian_trace"}"#,
        ];
        let origins: Vec<RowOrigin> = (0..framed.len())
            .map(|index| RowOrigin::Inline { index })
            .collect();
        let mut parallel = MooncakeStreamLoad::with_fan_out(true);
        let error = parallel
            .process_batch(framed, &origins, &config)
            .expect_err("the mismatched literal must reject");
        assert!(error.to_string().contains("single_turn"), "{error}");
        // One row was retained before the error, exactly as the serial loop
        // would have retained it.
        assert_eq!(parallel.rows.len(), 1);
    }

    /// The retained-array check reads the authored bytes directly; it must
    /// accept and refuse exactly what the decoded `is_array() && !is_empty()`
    /// test did, including an array padded with whitespace.
    #[test]
    fn validate_raw_array_matches_the_decoded_shape_rules() {
        let raw = |text: &str| serde_json::value::RawValue::from_string(text.to_owned()).unwrap();
        let check = |text: &str| {
            let owned = raw(text);
            validate_raw_array(Some(owned.as_ref()), "messages", &"row")
        };

        assert!(check("[1]").is_ok());
        assert!(check("[{\"role\":\"user\"}]").is_ok());
        assert!(check("[\n 1 \n]").is_ok());
        assert!(check("[]").is_err());
        assert!(check("[ ]").is_err());
        assert!(check("{}").is_err());
        assert!(check("null").is_err());
        assert!(check("\"text\"").is_err());
        assert_eq!(
            check("[]").unwrap_err().to_string(),
            "invalid dataset: row: messages must be a non-empty array"
        );
    }

    /// The retained-array check must keep the number-range and nesting-depth
    /// validation the decoded `Value` reader applied. A lexical shape check
    /// accepts both rows here and leaves the failure to a later phase; the
    /// `Value` reader and this check reject them at load.
    #[test]
    fn validate_raw_array_keeps_the_value_readers_number_and_depth_checks() {
        let raw = |text: &str| serde_json::value::RawValue::from_string(text.to_owned()).unwrap();
        let check = |text: &str| {
            let owned = raw(text);
            validate_raw_array(Some(owned.as_ref()), "messages", &"row")
        };

        let out_of_range = r#"[{"role":"user","content":1e400}]"#;
        assert!(serde_json::from_str::<Value>(out_of_range).is_err());
        let error = check(out_of_range).unwrap_err().to_string();
        assert!(
            error.contains("invalid messages JSON: number out of range"),
            "{error}"
        );

        let deep = format!("[{}]", "[".repeat(200) + &"]".repeat(200));
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        assert!(check(&deep).is_err());
    }

    /// The retained-array check must reproduce `Value`'s raw-value sentinel
    /// special case in both directions.
    ///
    /// `serde_json`'s `raw_value` feature makes `Value` reparse a map whose
    /// first key is `$serde_json::private::RawValue`, so a nested sentinel is
    /// not an ordinary member: `Value` rejects a payload it cannot parse (and
    /// one that reparses out of range), while a sentinel-wrapped root document
    /// is seen as whatever it reparses to. A skip that treats the sentinel as
    /// an ordinary key accepts the first class and rejects the second.
    #[test]
    fn validate_raw_array_matches_the_value_reader_on_the_raw_value_sentinel() {
        const SENTINEL: &str = "$serde_json::private::RawValue";
        let raw = |text: &str| serde_json::value::RawValue::from_string(text.to_owned()).unwrap();
        let check = |text: &str| {
            let owned = raw(text);
            validate_raw_array(Some(owned.as_ref()), "messages", &"row")
        };
        // `validate_raw_array` accepts exactly a non-empty array, so the
        // reference answer is the `Value` reader's own shape rule.
        let value_accepts = |text: &str| {
            serde_json::from_str::<Value>(text)
                .ok()
                .and_then(|value| value.as_array().map(|entries| !entries.is_empty()))
                .unwrap_or(false)
        };

        let cases: Vec<String> = vec![
            // Nested sentinel: `Value` reparses the payload, so a null,
            // malformed, or out-of-range payload is a decode error rather than
            // an ordinary member.
            format!(r#"[{{"{SENTINEL}":null}}]"#),
            format!(r#"[{{"{SENTINEL}":"not json"}}]"#),
            format!(r#"[{{"{SENTINEL}":"1e999"}}]"#),
            // A payload that reparses to a valid non-array value is accepted by
            // `Value` as an element; the array is still non-empty.
            format!(r#"[{{"{SENTINEL}":"5"}}]"#),
            // A sentinel key after the first position is an ordinary member.
            format!(r#"[{{"a":1,"{SENTINEL}":"5"}}]"#),
            // Root sentinel: `Value` reparses the whole document, so the shape
            // is the reparsed value's shape.
            format!(r#"{{"{SENTINEL}":"[1]"}}"#),
            format!(r#"{{"{SENTINEL}":"[]"}}"#),
            format!(r#"{{"{SENTINEL}":"not json"}}"#),
            // Trailing entries after a sentinel-first map are rejected by
            // `Value`; the sentinel arm does not consume them.
            format!(r#"[{{"{SENTINEL}":"{{}}","x":1}}]"#),
        ];
        for case in &cases {
            assert_eq!(
                check(case).is_ok(),
                value_accepts(case),
                "the retained-array check and the Value reader disagree on {case}"
            );
        }
    }

    /// The structural `tools` scan answers exactly what the `Value` decode it
    /// short-circuits answers, so the accepted row set cannot drift. The
    /// out-of-range number and the over-nested value are the cases a byte-level
    /// scan would have got wrong: `Value` refuses both, so the scan must too.
    ///
    /// A map whose first key is serde_json's raw-value sentinel is the one
    /// entry the scan declines to judge: `Value` reparses the sentinel's
    /// payload, so the entry's shape is not visible to a structural walk. The
    /// scan answers `false` and the caller replays the `Value` decode, which
    /// keeps the effective acceptance identical to that decode.
    #[test]
    fn tools_scan_agrees_with_the_value_decode() {
        let decoded_accepts = |text: &str| {
            serde_json::from_str::<Value>(text)
                .ok()
                .and_then(|value| {
                    value
                        .as_array()
                        .map(|entries| !entries.is_empty() && entries.iter().all(Value::is_object))
                })
                .unwrap_or(false)
        };
        let deep = format!("[{}1{}]", "[".repeat(200), "]".repeat(200));
        // 200 nested objects: the scan descends through maps, so this reaches
        // the recursion limit instead of failing on the element's type first.
        let deep_object = format!("[{}1{}]", r#"{"a":"#.repeat(200), "}".repeat(200));
        let cases: Vec<String> = vec![
            r#"[{"type":"function"}]"#.to_owned(),
            r#"[{"a":{"b":[1,2,{"c":null}]}},{"d":true}]"#.to_owned(),
            r#"[ {"a" : 1} , {"b" : "x"} ]"#.to_owned(),
            r#"[{}]"#.to_owned(),
            r#"[{"a":1.5e10},{"b":-3}]"#.to_owned(),
            r#"[{"a":"é and \"quotes\""}]"#.to_owned(),
            "[]".to_owned(),
            "[ ]".to_owned(),
            "[1]".to_owned(),
            r#"["text"]"#.to_owned(),
            "[null]".to_owned(),
            r#"[{"a":1},2]"#.to_owned(),
            "{}".to_owned(),
            "null".to_owned(),
            r#""text""#.to_owned(),
            "[".to_owned(),
            r#"[{"a":1}] trailing"#.to_owned(),
            // `Value` refuses an out-of-range number; the scan must not accept
            // it just because it never kept the value.
            r#"[{"a":1e999}]"#.to_owned(),
            // A sentinel key after the first position is an ordinary member in
            // both readers, so this entry stays an object.
            r#"[{"a":1,"$serde_json::private::RawValue":"5"}]"#.to_owned(),
            deep,
            deep_object,
        ];
        for case in &cases {
            assert_eq!(
                tools_is_non_empty_object_array(case),
                decoded_accepts(case),
                "the tools scan and the Value decode disagree on {case}"
            );
        }

        // The raw-value sentinel as an entry's first key: `Value` reparses the
        // payload, so the entry's shape is decided there, not by a structural
        // walk. The scan must defer (answer false) and the caller's fallback
        // must match the `Value` reader's answer.
        let sentinel_entry =
            |payload: &str| format!(r#"[{{"$serde_json::private::RawValue":{payload}}}]"#);
        let sentinel_cases: Vec<(String, bool)> = vec![
            (sentinel_entry(r#""5""#), false),
            (sentinel_entry(r#""\"hello\"""#), false),
            (sentinel_entry(r#""not json""#), false),
            (sentinel_entry(r#""{\"a\":1}""#), true),
        ];
        for (case, expected) in &sentinel_cases {
            assert!(
                !tools_is_non_empty_object_array(case),
                "the scan must defer a sentinel-first entry to the Value decode: {case}"
            );
            assert_eq!(
                decoded_accepts(case),
                *expected,
                "the Value decode changed on a sentinel-first entry: {case}"
            );
            assert_eq!(
                tools_is_non_empty_object_array(case) || decoded_accepts(case),
                *expected,
                "the caller accepts a different set than the Value decode on {case}"
            );
        }
    }

    /// The public `validate_mooncake_record` seam pins the loader's
    /// own row decoding at its owner — including the captured `type_field`
    /// decode path — so the accepted row set cannot drift from the loader's.
    #[test]
    fn validate_mooncake_record_pins_the_loader_row_rules() {
        let accepted: &[&[u8]] = &[
            br#"{"timestamp":0,"input_length":128,"output_length":32}"#,
            // Oracle-lax coercion: the widened acceptance the CLI
            // now shares with the loader.
            br#"{"timestamp":0,"input_length":"128","output_length":32}"#,
            // Absent, null, and empty lists are equivalent in input-length
            // mode. Only null is equivalent to absence in the other modes.
            br#"{"input_length":128,"hash_ids":null,"output_length":32}"#,
            br#"{"input_length":128,"hash_ids":[],"output_length":32}"#,
            br#"{"text_input":"x","output_length":4}"#,
            br#"{"text_input":"x","hash_ids":null,"output_length":4}"#,
        ];
        for line in accepted {
            validate_mooncake_record(line, &"Line 1", false)
                .unwrap_or_else(|error| panic!("{}: {error}", String::from_utf8_lossy(line)));
        }
        let rejected: &[(&[u8], &str)] = &[
            (
                br#"{"text_input":"x","hash_ids":[],"output_length":4}"#,
                "hash_ids require input_length mode",
            ),
            (
                br#"{"messages":[{"role":"user"}],"assistant_responses":"bogus"}"#,
                "must be the string 'recorded' or 'live'",
            ),
            (
                br#"{"input_length":4,"output_length":4,"type":"single_turn"}"#,
                "incompatible",
            ),
            // A duplicate `type` key is refused by the typed decode once
            // `type_field` is declared (recorded divergence (e)).
            (
                br#"{"timestamp":0,"input_length":4,"output_length":4,"type":"mooncake_trace","type":"mooncake_trace"}"#,
                "duplicate field",
            ),
        ];
        for (line, expected) in rejected {
            let error =
                validate_mooncake_record(line, &"Line 1", false).expect_err("row must be refused");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    /// The seam consumes a leading `_format` header record the way
    /// the streaming loader's first record does, so `aiperf validate` accepts a
    /// header-carrying trace the loader loads.
    #[test]
    fn validate_mooncake_record_consumes_a_leading_format_header() {
        validate_mooncake_record(
            br#"{"_format":{"id":"mooncake_trace","format_version":1}}"#,
            &"Line 1",
            true,
        )
        .expect("a supported header is consumed");
        // The same record is not a header once the first record has passed: it
        // is validated as a data row and refused for having no input mode.
        let error = validate_mooncake_record(
            br#"{"_format":{"id":"mooncake_trace","format_version":1}}"#,
            &"Line 1",
            false,
        )
        .expect_err("a header shape is not a data row");
        assert!(error.to_string().contains("exactly one of"), "{error}");
        let unsupported: &[(&[u8], &str)] = &[
            (
                br#"{"_format":{"id":"mooncake_trace","format_version":2}}"#,
                "format_version",
            ),
            (
                br#"{"_format":{"id":"bailian_trace","format_version":1}}"#,
                "declares id",
            ),
        ];
        for (line, expected) in unsupported {
            let error = validate_mooncake_record(line, &"Line 1", true)
                .expect_err("an unsupported header must be refused");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    /// The seam reports a JSON-syntax error with the streaming
    /// loader's `invalid JSON` wording, not the typed decode's `invalid
    /// mooncake row`, so the two aligned paths agree on the message too.
    #[test]
    fn validate_mooncake_record_reports_syntax_errors_like_the_loader() {
        let error = validate_mooncake_record(br#"{"input_length": 4"#, &"Line 1", false)
            .expect_err("a truncated row must be refused");
        assert!(error.to_string().contains("invalid JSON"), "{error}");
        // A syntactically valid row that fails the typed decode keeps the
        // `invalid mooncake row` wording.
        let error = validate_mooncake_record(br#"{"input_length":"x"}"#, &"Line 1", false)
            .expect_err("a bad scalar must be refused");
        assert!(
            error.to_string().contains("invalid mooncake row"),
            "{error}"
        );
    }

    /// Mooncake `input_length`/`output_length`/`hash_ids` are plain
    /// pydantic-lax int fields in the oracle: string decimals, integral
    /// floats, booleans, and string list items all coerce, exactly like the
    /// sibling bailian row.
    #[test]
    fn mooncake_row_scalars_accept_oracle_lax_forms() {
        let raw: MooncakeRaw<'_> = serde_json::from_slice(
            br#"{"input_length":"8.0","output_length":2.0,"hash_ids":["3"],"timestamp":"1000"}"#,
        )
        .expect("oracle-lax forms coerce");
        assert_eq!(raw.input_length, Some(8));
        assert_eq!(raw.output_length, Some(2));
        assert_eq!(raw.hash_ids, [3]);
        assert_eq!(raw.timestamp, Some(1000.0));
        // Fractional and non-numeric forms keep the oracle's refusals.
        assert!(serde_json::from_slice::<MooncakeRaw>(br#"{"input_length":"8.5"}"#).is_err());
        assert!(serde_json::from_slice::<MooncakeRaw>(br#"{"input_length":8.5}"#).is_err());
        assert!(serde_json::from_slice::<MooncakeRaw>(br#"{"output_length":"x"}"#).is_err());
        assert!(serde_json::from_slice::<MooncakeRaw>(br#"{"hash_ids":["1.5"]}"#).is_err());
    }

    /// The single-pass row decode must still report every unknown top-level
    /// key the two-pass key scan reported, and must still decode the known
    /// fields in the same pass.
    #[test]
    fn mooncake_single_pass_decode_reports_unknown_keys_and_fields() {
        let mut unknown = HashSet::new();
        let raw = decode_mooncake_row(
            br#"{"session_id":"s","input_length":512,"output_length":64,"hash_ids":[7],"zebra":1,"assistant_response":"live","type":"mooncake_trace"}"#,
            &mut unknown,
        )
        .expect("row decodes");
        assert_eq!(raw.session_id.as_deref(), Some("s"));
        assert_eq!(raw.input_length, Some(512));
        assert_eq!(raw.output_length, Some(64));
        assert_eq!(raw.hash_ids, [7]);
        assert_eq!(
            raw.type_field.map(RawValue::get),
            Some(r#""mooncake_trace""#)
        );
        let mut keys: Vec<&str> = unknown.iter().map(String::as_str).collect();
        keys.sort_unstable();
        // `type` is not in `MOONCAKE_ROW_KEYS`, so the warning still names it.
        assert_eq!(keys, vec!["assistant_response", "type", "zebra"]);

        // Known keys stay silent, and a second record accumulates into the
        // same set instead of replacing it.
        decode_mooncake_row(br#"{"text_input":"hi","output_length":4}"#, &mut unknown)
            .expect("second row decodes");
        let mut keys: Vec<&str> = unknown.iter().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, vec!["assistant_response", "type", "zebra"]);
    }

    /// An unknown top-level member is still validated exactly as the whole-row
    /// `Value` decode validated it. `IgnoredAny` skips it lexically, so it
    /// accepts a row the `Value` reader rejected — a silent divergence between
    /// two readers of the same input.
    #[test]
    fn mooncake_unknown_members_are_validated_like_the_value_reader() {
        // A number the `Value` reader refuses as out of range.
        let out_of_range = br#"{"text_input":"hi","output_length":4,"meta":1e400}"#;
        assert!(
            serde_json::from_slice::<Value>(out_of_range).is_err(),
            "the oracle rejects an out-of-range number"
        );
        let error = decode_mooncake_row(out_of_range, &mut HashSet::new())
            .expect_err("an out-of-range unknown member must reject");
        assert!(error.to_string().contains("number out of range"), "{error}");

        // Past serde_json's recursion limit: `Value` refuses, a lexical skip
        // does not.
        let deep = format!(
            r#"{{"text_input":"hi","output_length":4,"meta":{}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        );
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        assert!(decode_mooncake_row(deep.as_bytes(), &mut HashSet::new()).is_err());

        // Invalid UTF-8 inside an unknown string: `Value`'s `parse_str`
        // validates it, while `ignore_str` only scans to the closing quote.
        let mut invalid_utf8 = br#"{"text_input":"hi","output_length":4,"meta":""#.to_vec();
        invalid_utf8.push(0xFF);
        invalid_utf8.extend_from_slice(br#""}"#);
        assert!(serde_json::from_slice::<Value>(&invalid_utf8).is_err());
        assert!(decode_mooncake_row(&invalid_utf8, &mut HashSet::new()).is_err());
    }

    /// Validating an unknown member must stay allocation-free: the skip decodes
    /// scalars and containers through `deserialize_any` and discards them, so a
    /// large unknown member costs the same heap as a `null` one. This is the
    /// property that makes `ValidatedSkip` usable on the per-row path.
    #[cfg(not(windows))]
    #[test]
    fn mooncake_unknown_member_validation_allocates_nothing() {
        use aiperf_core::host_probe::allocation_probe::AllocationProbe;

        let small = r#"{"text_input":"hi","output_length":4,"meta":null}"#;
        let big = format!(
            r#"{{"text_input":"hi","output_length":4,"meta":"{}"}}"#,
            "x".repeat(64 * 1024)
        );
        let mut unknown = HashSet::new();
        // Warm the unknown-key set so the key's own `String` is not charged to
        // whichever leg runs first.
        let _ = decode_mooncake_row(small.as_bytes(), &mut unknown);

        let probe = AllocationProbe::start();
        let _ = decode_mooncake_row(small.as_bytes(), &mut unknown);
        let baseline = probe.finish();

        let probe = AllocationProbe::start();
        let _ = decode_mooncake_row(big.as_bytes(), &mut unknown);
        let validated = probe.finish();

        println!("unknown-member skip: baseline={baseline:?} validated={validated:?}");
        assert_eq!(
            (validated.allocation_count, validated.allocated_bytes),
            (baseline.allocation_count, baseline.allocated_bytes),
            "validating a 64 KiB unknown member must not allocate: \
             validated={validated:?} baseline={baseline:?}"
        );
    }

    /// The divergence reaches the load: a row whose only defect is an unknown
    /// member is refused, not accepted into the typed channel.
    #[tokio::test]
    async fn mooncake_load_rejects_an_out_of_range_unknown_member() {
        let wire = Bytes::from_static(br#"{"text_input":"hi","output_length":4,"meta":1e400}"#);
        let error = try_build_mooncake(DatasetSource::Bytes(wire))
            .await
            .err()
            .unwrap_or_else(|| panic!("an out-of-range unknown member must reject at load"));
        assert!(error.to_string().contains("number out of range"), "{error}");
    }

    /// The hand-written single-pass decode must agree with an independent
    /// `Value` reading of the same record on every field it exposes,
    /// including the raw-content slices and the presence-not-value
    /// `assistant_responses`/`message_mode` semantics.
    #[test]
    fn mooncake_single_pass_decode_matches_a_value_oracle() {
        let records: &[&[u8]] = &[
            br#"{"session_id":"s","timestamp":1000.0,"delay":5.0,"input_length":512,"output_length":64,"hash_ids":[1,2]}"#,
            br#"{"text_input":"hello","output_length":4}"#,
            br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"t"}],"assistant_responses":"live","session_id":"m"}"#,
            br#"{"payload":{"model":"m"},"extra":{"a":1},"output_length":1}"#,
            br#"{"input_length":1,"type":"mooncake_trace"}"#,
            br#"{"messages":null,"assistant_responses":null,"message_mode":null}"#,
            br#"{}"#,
        ];
        let decoded = |raw: Option<&RawValue>| {
            raw.map(|raw| serde_json::from_str::<Value>(raw.get()).expect("raw member is JSON"))
        };
        for line in records {
            let value: Value = serde_json::from_slice(line).expect("record is JSON");
            let mut unknown = HashSet::new();
            let raw = decode_mooncake_row(line, &mut unknown).expect("row decodes");
            let field = |name: &str| value.get(name);
            // `Option<&RawValue>` decodes an explicit `null` to `None`, while a
            // `Value` keeps it as `Value::Null`; the oracle applies the same
            // rule to the raw-content members.
            let raw_member = |name: &str| field(name).filter(|member| !member.is_null()).cloned();
            assert_eq!(
                raw.session_id.as_deref(),
                field("session_id").and_then(Value::as_str),
                "{}",
                String::from_utf8_lossy(line)
            );
            assert_eq!(
                raw.input_length,
                field("input_length").and_then(Value::as_u64)
            );
            assert_eq!(
                raw.output_length,
                field("output_length")
                    .and_then(Value::as_u64)
                    .map(|length| length as u32)
            );
            assert_eq!(raw.timestamp, field("timestamp").and_then(Value::as_f64));
            assert_eq!(raw.delay, field("delay").and_then(Value::as_f64));
            assert_eq!(
                raw.text_input.as_deref(),
                field("text_input").and_then(Value::as_str)
            );
            assert_eq!(
                raw.hash_ids,
                field("hash_ids")
                    .and_then(Value::as_array)
                    .map(|ids| ids.iter().filter_map(Value::as_i64).collect::<Vec<_>>())
                    .unwrap_or_default()
            );
            assert_eq!(decoded(raw.messages), raw_member("messages"));
            assert_eq!(decoded(raw.tools), raw_member("tools"));
            assert_eq!(decoded(raw.payload), raw_member("payload"));
            assert_eq!(decoded(raw.extra), raw_member("extra"));
            assert_eq!(decoded(raw.type_field), raw_member("type"));
            // Presence, not value: an explicit `null` is `Some(Value::Null)`
            // and an absent key is `None`.
            assert_eq!(
                raw.assistant_responses,
                field("assistant_responses").cloned()
            );
            assert_eq!(raw.message_mode, field("message_mode").cloned());
            // The unknown-key set is defined by `MOONCAKE_ROW_KEYS`, so `type`
            // is reported even though the decoder reads it.
            let mut expected: Vec<String> = value
                .as_object()
                .map(|object| {
                    object
                        .keys()
                        .filter(|key| !MOONCAKE_ROW_KEYS.contains(&key.as_str()))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            expected.sort_unstable();
            let mut actual: Vec<String> = unknown.into_iter().collect();
            actual.sort_unstable();
            assert_eq!(actual, expected, "{}", String::from_utf8_lossy(line));
        }
    }

    /// The two-pass reference shape (a per-row `HashMap` key scan followed by
    /// the typed decode), kept only as the allocation control for
    /// [`mooncake_row_decode_allocates_no_per_row_key_map`].
    ///
    /// Gated with its only caller: the counting allocator is unavailable on
    /// Windows, so the test is compiled out there and this helper would be
    /// dead code under `-D warnings`.
    #[cfg(not(windows))]
    fn two_pass_decode(line: &[u8]) -> (MooncakeRaw<'_>, Vec<String>) {
        let object: HashMap<BorrowedKey<'_>, &RawValue> =
            serde_json::from_slice(line).expect("key scan");
        let unknown = object
            .keys()
            .filter(|key| !MOONCAKE_ROW_KEYS.contains(&key.as_ref()))
            .map(|key| key.as_ref().to_string())
            .collect();
        let raw: MooncakeRaw<'_> = serde_json::from_slice(line).expect("typed decode");
        (raw, unknown)
    }

    /// The single-pass decode must not build the per-row key map the two-pass
    /// shape built. That map was one heap allocation per record, paid 1.28M
    /// times on a full trace, and is what this change removes.
    #[cfg(not(windows))]
    #[test]
    fn mooncake_row_decode_allocates_no_per_row_key_map() {
        use aiperf_core::host_probe::allocation_probe::AllocationProbe;

        const ROWS: usize = 64;
        let lines: Vec<String> = (0..ROWS)
            .map(|index| {
                format!(
                    r#"{{"session_id":"s-{index}","timestamp":{}.0,"input_length":512,"output_length":64,"hash_ids":[{index}]}}"#,
                    1000 + index
                )
            })
            .collect();

        // Warm any lazy one-time state so it is not charged to whichever leg
        // runs first, and keep the unknown-key set out of the measured region.
        let mut unknown = HashSet::new();
        for line in &lines {
            let _ = decode_mooncake_row(line.as_bytes(), &mut unknown);
        }

        let probe = AllocationProbe::start();
        for line in &lines {
            let _ = decode_mooncake_row(line.as_bytes(), &mut unknown);
        }
        let single_pass = probe.finish();

        let probe = AllocationProbe::start();
        for line in &lines {
            let _ = two_pass_decode(line.as_bytes());
        }
        let two_pass = probe.finish();

        assert!(
            single_pass.allocation_count + ROWS as u64 <= two_pass.allocation_count,
            "the single-pass decode must not build a per-row key map: \
             single={single_pass:?} two_pass={two_pass:?}"
        );
    }

    /// Mooncake hash IDs are a signed 64-bit domain: an out-of-domain lexeme
    /// is refused by the typed row decode, never rounded through `f64` first
    /// (the WEKA/Dynamo graph formats accept nonnegative i128; this control
    /// pins the Mooncake boundary only).
    #[test]
    fn mooncake_hash_ids_beyond_i64_refuse_at_row_decode() {
        let line = br#"{"hash_ids":[9223372036854775808]}"#;
        assert!(
            serde_json::from_slice::<MooncakeRaw>(line).is_err(),
            "out-of-domain hash id must refuse, not round"
        );
    }

    /// Under oracle-lax element coercion (`pydantic_lax::lax_vec_i64`), the
    /// signed-64-bit domain still refuses out-of-domain lexemes before any
    /// f64 rounding: i64::MAX passes; i64::MAX+1, u64::MAX, a >u64 lexeme,
    /// and below-i64::MIN all refuse on range. Lax members the oracle
    /// coerces — strings, integral floats, booleans — accept; fractional
    /// values and null members keep their refusals, while a null list is absent.
    #[test]
    fn mooncake_hash_ids_lax_elements_with_i64_domain() {
        // Map inside the closure so the decoded row never borrows the
        // temporary formatted buffer (MooncakeRaw borrows raw members).
        let row = |hash_ids: &str| {
            let text = format!(r#"{{"hash_ids":{hash_ids}}}"#);
            serde_json::from_slice::<MooncakeRaw>(text.as_bytes())
                .map(|raw| raw.hash_ids)
                .map_err(|error| error.to_string())
        };
        assert_eq!(
            row("[9223372036854775807]").expect("i64::MAX is in domain"),
            [i64::MAX]
        );
        for lexeme in [
            "9223372036854775808",  // i64::MAX + 1
            "18446744073709551615", // u64::MAX
            "18446744073709551616", // beyond the 64-bit domain
            "-9223372036854775809", // below i64::MIN
        ] {
            let message = row(&format!("[{lexeme}]")).expect_err("out-of-domain refuses");
            assert!(
                message.contains("range"),
                "the refusal names the integer range: {message}"
            );
        }
        // Oracle-lax members coerce.
        assert_eq!(row(r#"["1"]"#).expect("string element coerces"), [1]);
        assert_eq!(row("[1.0]").expect("integral float coerces"), [1]);
        assert_eq!(row("[true]").expect("boolean element coerces"), [1]);
        // Oracle-rejected members keep their refusals.
        assert!(row("[1.5]").is_err(), "float element refuses");
        assert!(row("[null]").is_err(), "null element refuses");
        // The oracle's `list[int] | None` accepts a null whole member as absent;
        // null elements inside a present list remain invalid.
        assert_eq!(
            row("null").expect("null hash_ids member is absent"),
            Vec::<i64>::new()
        );
    }

    use aiperf_core::rng::RngRoot;
    use aiperf_test_support::tracing_capture::capture_logs;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use crate::dataset::request::{
        ConversationSession, EndpointRequestMaterializer, RequestMaterializer,
    };
    use aiperf_core::endpoints::models::ModelEndpoint;
    use aiperf_core::endpoints::{ChatEndpoint, EndpointConfig};
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    #[test]
    fn preparation_keeps_the_serial_lowerers_exact_wire() {
        let text = "quotes: \"; unicode: 雪; newline:\n";
        for dialect in ["chat", "messages", "responses"] {
            let lowerer = aiperf_core::endpoints::ShapeLowerer::for_descriptor_id(dialect).unwrap();
            let mut builder = LayeredSegmentBuilder::new();
            let handle = builder.intern_text("user", text.as_bytes(), 3).unwrap();
            let store = builder.freeze().unwrap();
            let turn = Turn {
                content: smallvec::smallvec![crate::dataset::model::ContentGroup {
                    kind: aiperf_core::segment_store::segment::MediaKind::Text,
                    name: "text".into(),
                    handles: smallvec::smallvec![handle],
                    uuids: smallvec::SmallVec::new(),
                    intentional_empty: false,
                }],
                ..Default::default()
            };
            let resolved = crate::dataset::request::resolve_turn(&store, &turn).unwrap();
            let expected = lowerer.lower_turn(&resolved).unwrap();
            let actual = prepare_mooncake_prompt(
                crate::dataset::synthesis::prompt::GeneratedPrompt {
                    text: text.into(),
                    tokens: vec![1, 2, 3],
                },
                Some(&lowerer),
            );
            assert_eq!(actual.token_count, 3);
            assert_eq!(actual.wires, Some(expected));
            assert!(actual.text.is_empty());
        }
    }

    #[test]
    fn preparation_keeps_original_text_when_lowering_is_unavailable_or_fails() {
        struct Reject;
        impl TurnMessageLowerer for Reject {
            fn lower_turn(
                &self,
                _: &aiperf_core::endpoints::models::Turn,
            ) -> aiperf_core::endpoints::models::EndpointResult<smallvec::SmallVec<[Bytes; 1]>>
            {
                Err(
                    aiperf_core::endpoints::models::EndpointError::InvalidRequest(
                        "rejected".into(),
                    ),
                )
            }
        }
        for lowerer in [None, Some(&Reject as &dyn TurnMessageLowerer)] {
            let actual = prepare_mooncake_prompt(
                crate::dataset::synthesis::prompt::GeneratedPrompt {
                    text: "original 雪\n".into(),
                    tokens: vec![1, 2, 3],
                },
                lowerer,
            );
            assert_eq!(actual.token_count, 3);
            assert_eq!(actual.text, "original 雪\n");
            assert!(actual.wires.is_none());
        }
    }

    fn trace_hashes(
        dataset: &crate::dataset::Dataset,
        root: aiperf_core::segment_store::program::ProgramId,
    ) -> (Vec<i64>, usize) {
        use aiperf_core::segment_store::program::{ByteView, TranscriptVisitor, visit_transcript};
        struct Hashes(Vec<i64>, Option<usize>);
        impl TranscriptVisitor for Hashes {
            fn wire(
                &mut self,
                _: aiperf_core::segment_store::ContentKind,
                _: ByteView,
            ) -> aiperf_core::segment_store::error::SegmentResult<()> {
                panic!("trace identities must not contain wire items");
            }
            fn trace_hash_ids(
                &mut self,
                ids: &[i64],
                block_size: usize,
            ) -> aiperf_core::segment_store::error::SegmentResult<()> {
                if let Some(previous) = self.1 {
                    assert_eq!(previous, block_size);
                }
                self.1 = Some(block_size);
                self.0.extend_from_slice(ids);
                Ok(())
            }
        }
        let mut hashes = Hashes(Vec::new(), None);
        visit_transcript(
            dataset.programs(),
            root,
            dataset.segments().as_ref(),
            &mut hashes,
        )
        .unwrap();
        (hashes.0, hashes.1.unwrap())
    }

    async fn mooncake_live_serialized_body(
        row: Value,
        dialect: &str,
    ) -> (Vec<u8>, Option<Vec<u8>>) {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.requires_raw_token_ids = dialect == "sglang_generate";
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &LoadConfig::new(DatasetSource::Inline(json!([row]))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let conversation = &dataset.conversations()[0];
        let extra = conversation.turns[0].extra_body.map(|handle| {
            dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap()
                .to_vec()
        });
        // Mooncake does not install raw_token_ids, so a pure Mooncake row
        // cannot reach SGLang. Keep Mooncake's exact extra bytes while supplying
        // token IDs through the native endpoint-ready single_turn loader.
        let dataset = if dialect == "sglang_generate" {
            let extra_member = extra
                .as_ref()
                .map(|bytes| format!(",\"extra\":{}", std::str::from_utf8(bytes).unwrap()))
                .unwrap_or_default();
            let wire = format!(
                "{{\"session_id\":\"live\",\"raw_token_ids\":[15339,1917],\"output_length\":1{extra_member}}}"
            );
            let hybrid = registry
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(DatasetSource::Bytes(Bytes::from(wire))),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let hybrid_extra = hybrid.conversations()[0].turns[0].extra_body.map(|handle| {
                hybrid
                    .segments()
                    .bytes(hybrid.segments().view(handle).unwrap())
                    .unwrap()
                    .to_vec()
            });
            assert_eq!(
                hybrid_extra, extra,
                "hybrid must retain Mooncake-authored extra bytes"
            );
            hybrid
        } else {
            dataset
        };
        let id = dataset.conversations()[0].session_id.clone();
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &dialect.parse().unwrap(),
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut session = ConversationSession::new(Arc::new(dataset), id).unwrap();
        session.advance_to(0).unwrap();
        let request = EndpointRequestMaterializer
            .materialize_prepared(
                &session,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        (request.body.to_wire().unwrap().to_vec(), extra)
    }

    #[tokio::test]
    async fn mooncake_live_openai_and_sglang_wire_ignore_top_level_scheduler_hints() {
        let base = json!({"session_id":"live","text_input":"hello world","output_length":1,
            "extra":{"vendor_flag":true}});
        for dialect in ["chat", "sglang_generate"] {
            let expected = mooncake_live_serialized_body(base.clone(), dialect).await;
            let mut hinted = base.clone();
            hinted["priority"] = json!(-3);
            hinted["strict_priority"] = json!(7);
            hinted["policy_class"] = json!("gold");
            let actual = mooncake_live_serialized_body(hinted, dialect).await;
            assert_eq!(
                actual.0, expected.0,
                "{dialect}: serialized live body changed"
            );
            assert_eq!(
                actual.1, expected.1,
                "{dialect}: raw turn.extra_body changed"
            );
            let payload: Value = serde_json::from_slice(&actual.0).unwrap();
            for field in ["priority", "strict_priority", "policy_class"] {
                assert!(
                    payload.get(field).is_none(),
                    "{dialect}: {field} leaked into {payload}"
                );
            }
        }
    }

    #[tokio::test]
    async fn mooncake_live_row_admission_ignores_invalid_null_and_conflicting_scheduler_hints() {
        let base = json!({"session_id":"live","text_input":"hello world","output_length":1});
        for dialect in ["chat", "sglang_generate"] {
            let expected = mooncake_live_serialized_body(base.clone(), dialect).await;
            for fields in [
                json!({"priority":null}),
                json!({"strict_priority":null}),
                json!({"policy_class":null}),
                json!({"priority":1.0}),
                json!({"priority":"abc"}),
                json!({"strict_priority":-1}),
                json!({"policy_class":7}),
            ] {
                let mut row = base.clone();
                row.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                let actual = mooncake_live_serialized_body(row, dialect).await;
                assert_eq!(
                    actual, expected,
                    "{dialect}: ignored live metadata changed admission/body"
                );
            }
        }
        for dialect in ["chat", "sglang_generate"] {
            let mut extra_only = base.clone();
            extra_only["extra"] = json!({"priority":5,"vendor_flag":true});
            let expected = mooncake_live_serialized_body(extra_only.clone(), dialect).await;
            extra_only["priority"] = json!(-3);
            let actual = mooncake_live_serialized_body(extra_only, dialect).await;
            assert_eq!(
                actual, expected,
                "{dialect}: live extra priority must retain prior semantics"
            );
            let body: Value = serde_json::from_slice(&actual.0).unwrap();
            assert_eq!(body["priority"], 5);
        }
    }

    async fn build(
        loader: Arc<dyn DatasetLoader>,
        composer: Arc<dyn Composer>,
        source: DatasetSource,
    ) -> crate::dataset::Dataset {
        build_with_context_mode(loader, composer, source, None).await
    }

    async fn build_with_context_mode(
        loader: Arc<dyn DatasetLoader>,
        composer: Arc<dyn Composer>,
        source: DatasetSource,
        authored: Option<ConversationContextMode>,
    ) -> crate::dataset::Dataset {
        try_build_with_context_mode(loader, composer, source, authored)
            .await
            .unwrap()
    }

    async fn try_build_with_context_mode(
        loader: Arc<dyn DatasetLoader>,
        composer: Arc<dyn Composer>,
        source: DatasetSource,
        authored: Option<ConversationContextMode>,
    ) -> Result<crate::dataset::Dataset> {
        let mut registry = LoaderRegistry::new();
        let name = loader.name().to_string();
        registry
            .register(DatasetFormatRegistration::new(loader, composer))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.authored_context_mode = authored;
        registry
            .build_dataset(
                Some(&name),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    /// Auto-detection path: probe and detect across every built-in format
    /// instead of selecting mooncake_trace explicitly.
    async fn try_build_auto(source: DatasetSource) -> Result<crate::dataset::Dataset> {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        registry
            .build_dataset(
                None,
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    async fn try_build_mooncake(source: DatasetSource) -> Result<crate::dataset::Dataset> {
        try_build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            source,
            None,
        )
        .await
    }

    /// [`try_build_mooncake`] with an injected tokenizer, so a test can observe
    /// how many `encode` calls the composition actually makes.
    async fn try_build_mooncake_with_tokenizer(
        source: DatasetSource,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<crate::dataset::Dataset> {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        registry
            .build_dataset(
                Some("mooncake_trace"),
                &LoadConfig::new(source),
                &compose,
                tokenizer,
            )
            .await
    }

    /// A supported v1 header is stripped rather than replayed as a data row,
    /// with and without the supported capability declared.
    #[tokio::test]
    async fn supported_format_header_loads_under_explicit_selection() {
        for header in [
            "{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}",
            "{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1,\"required_reader_capabilities\":[\"assistant_responses_live\"]}}",
        ] {
            let wire = format!(
                "{header}\n{{\"session_id\":\"s\",\"assistant_responses\":\"live\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"output_length\":2}}\n"
            );
            let dataset = try_build_mooncake(DatasetSource::Bytes(Bytes::from(wire)))
                .await
                .unwrap();
            assert_eq!(
                dataset.conversations().len(),
                1,
                "the header must not become a data row"
            );
            assert_eq!(
                dataset.conversations()[0].context_mode,
                Some(ConversationContextMode::DeltasWithoutResponses),
                "the live data row still derives its context mode"
            );
        }
    }

    /// A header newer than this build fails closed, naming the declared
    /// version and the reader maximum, under explicit selection and
    /// auto-detection alike.
    #[tokio::test]
    async fn newer_format_version_is_rejected_before_dispatch() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":2,\"required_reader_capabilities\":[\"assistant_responses_live\"]}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";

        let error = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("format_version 2") && message.contains("format_version <= 1"),
            "explicit selection must name declared and supported versions: {message}"
        );

        let error = try_build_auto(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("format_version 2") && message.contains("format_version <= 1"),
            "auto-detection must reach the same enforcement: {message}"
        );
    }

    /// Format versions are 1-based; zero fails closed with its own hint.
    #[tokio::test]
    async fn zero_format_version_is_rejected() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":0}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let error = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("format_version 0") && error.to_string().contains("1-based"),
            "unexpected error: {error:#}"
        );
    }

    /// A header requiring capabilities this build lacks fails closed, naming
    /// the missing capabilities and the supported set, under both selection
    /// paths.
    #[tokio::test]
    async fn unsupported_reader_capabilities_are_rejected_before_dispatch() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1,\"required_reader_capabilities\":[\"some_future_mode\"]}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";

        for (label, error) in [
            (
                "explicit",
                try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire))).await,
            ),
            (
                "auto-detect",
                try_build_auto(DatasetSource::Bytes(Bytes::from_static(wire))).await,
            ),
        ] {
            let message = error.unwrap_err().to_string();
            assert!(
                message.contains("[\"some_future_mode\"]")
                    && message.contains("[\"assistant_responses_live\"]"),
                "{label}: error must name the missing and supported capabilities: {message}"
            );
        }
    }

    /// The header record is closed: unknown header keys and a missing `id`
    /// fail with the strict header error, not a row-validation error.
    #[tokio::test]
    async fn malformed_headers_fail_with_the_strict_header_error() {
        for wire in [
            &b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1,\"bogus_key\":2}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n"[..],
            &b"{\"_format\":{\"format_version\":1}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n"[..],
        ] {
            let error = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("invalid trace format header"),
                "expected the strict header error, got: {error:#}"
            );
        }
    }

    /// A header naming another format id fails closed under explicit
    /// mooncake selection instead of being silently loaded.
    #[tokio::test]
    async fn header_id_mismatch_is_rejected_under_explicit_selection() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"bailian_trace\",\"format_version\":1}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let error = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("declares id \"bailian_trace\"") && message.contains("mooncake_trace"),
            "error must name both ids: {message}"
        );
    }

    /// Auto-detection claims a headered mooncake file through the header id
    /// and enforces it, with no ambiguous-loader regression.
    #[tokio::test]
    async fn auto_detection_claims_and_loads_a_supported_headered_file() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\n{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let dataset = try_build_auto(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 1);
    }

    /// Headerless files treat every line as a data row; live delta sessions
    /// derive their context mode from the row content.
    #[tokio::test]
    async fn legacy_headerless_files_load_unchanged() {
        let wire: &'static [u8] = b"{\"session_id\":\"s\",\"assistant_responses\":\"live\",\"messages\":[{\"role\":\"user\",\"content\":\"one\"}],\"output_length\":2}\n{\"session_id\":\"s\",\"assistant_responses\":\"live\",\"messages\":[{\"role\":\"user\",\"content\":\"two\"}],\"output_length\":2}\n";
        let dataset = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(
            dataset.conversations()[0].context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses)
        );
    }

    /// A `_format` object anywhere after the first non-empty line is row
    /// data and fails the row contract like any other mode-less row.
    #[tokio::test]
    async fn format_header_is_only_recognized_on_the_first_line() {
        let wire: &'static [u8] = b"{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\n";
        let error = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires exactly one of input_length, text_input, messages, or payload"),
            "a later _format line must fail as a data row: {error:#}"
        );
    }

    /// A `_format` key beside data keys stays a data row: the file loads and
    /// the key is flagged by the unknown-key pass rather than parsed as a
    /// header.
    #[tokio::test]
    async fn format_key_beside_data_keys_is_row_data() {
        let wire: &'static [u8] = b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1},\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let dataset = try_build_mooncake(DatasetSource::Bytes(Bytes::from_static(wire)))
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 1);

        let rows = crate::dataset::loader::rows_from_bytes(wire, None).unwrap();
        assert_eq!(unknown_row_keys(rows.iter()), vec!["_format"]);
    }

    #[test]
    fn trace_scope_hashes_file_bytes_or_oracle_none_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        std::fs::write(&path, b"abc").unwrap();
        let row = |origin| RawRow {
            source_scope: None,
            value: Value::Null,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin,
        };
        // sha256(b"abc") and sha256(b"None"), first 16 hex digits.
        assert_eq!(
            TraceScope::of_rows(&[row(RowOrigin::FileLine {
                path: std::sync::Arc::from(path.as_path()),
                line: 1
            })])
            .0,
            "ba7816bf8f01cfea"
        );
        assert_eq!(
            TraceScope::of_rows(&[row(RowOrigin::Inline { index: 0 })]).0,
            "dc937b59892604f5"
        );
    }

    #[test]
    fn trace_scope_prefers_the_scope_recorded_by_the_loader() {
        let row = |scope: Option<&str>| RawRow {
            source_scope: scope.map(std::sync::Arc::from),
            value: Value::Null,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        };
        // The recorded scope short-circuits the source lookup entirely: this
        // row has no file origin, so the fallback would hash the `"None"` name.
        assert_eq!(
            TraceScope::of_rows(&[row(Some("0123456789abcdef"))]).0,
            "0123456789abcdef"
        );
        assert_eq!(
            TraceScope::of_rows(&[row(None), row(Some("fedcba9876543210"))]).0,
            "fedcba9876543210"
        );
    }

    /// A loader that discards the scope recorded by its inner loader,
    /// forcing the composer to reopen and hash the file.
    struct SourceScopeStrippingLoader(Arc<dyn DatasetLoader>);

    #[async_trait]
    impl DatasetLoader for SourceScopeStrippingLoader {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn can_load(&self, probe: &DatasetProbe) -> bool {
            self.0.can_load(probe)
        }
        fn accepts_directory(&self) -> bool {
            self.0.accepts_directory()
        }
        fn default_context_mode(&self) -> Option<ConversationContextMode> {
            self.0.default_context_mode()
        }
        async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
            let mut rows = self.0.load(config).await?;
            for row in &mut rows {
                row.source_scope = None;
            }
            Ok(rows)
        }
        fn preferred_sampling_strategy(&self) -> &str {
            self.0.preferred_sampling_strategy()
        }
        fn session_planned(&self) -> bool {
            self.0.session_planned()
        }
        fn reads_parquet(&self) -> bool {
            self.0.reads_parquet()
        }
        fn reads_parquet_directories(&self) -> bool {
            self.0.reads_parquet_directories()
        }
    }

    /// Supplies the composer with raw rows, as a foreign loader or another
    /// in-process producer can, instead of the native loader's typed channel.
    struct RawMooncakeRowLoader;

    #[async_trait]
    impl DatasetLoader for RawMooncakeRowLoader {
        fn name(&self) -> &str {
            "mooncake_trace"
        }
        fn default_context_mode(&self) -> Option<ConversationContextMode> {
            Some(ConversationContextMode::MessageArrayWithResponses)
        }
        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            false
        }
        async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
            crate::dataset::loaders::streamed_jsonl_rows(&config.source)
        }
        fn session_planned(&self) -> bool {
            true
        }
    }

    /// Content checksum of a composed dataset: every interned segment in
    /// insertion order plus the conversation skeleton. Prompt text generated
    /// from the trace scope is interned, so a changed scope changes this.
    fn composed_content_checksum(dataset: &crate::dataset::Dataset) -> String {
        let store = dataset.segments();
        let mut hasher = Sha256::new();
        for handle in store.handles() {
            let Some(node) = store.node(handle) else {
                continue;
            };
            hasher.update(node.kind_name().as_bytes());
            if let Some(view) = node.bytes {
                hasher.update(store.bytes(view).expect("stored segment bytes"));
            }
            if let Some(token_ids) = node.token_ids() {
                for token in token_ids {
                    hasher.update(token.to_le_bytes());
                }
            }
        }
        for conversation in dataset.conversations() {
            hasher.update(conversation.session_id.as_str().as_bytes());
            for turn in &conversation.turns {
                hasher.update(turn.input_tokens.unwrap_or(u64::MAX).to_le_bytes());
                if let Some(timestamp) = turn.timestamp_ms {
                    hasher.update(timestamp.to_bits().to_le_bytes());
                }
            }
        }
        format!("{:x}", hasher.finalize())
    }

    /// Proves the loader-derived scope removes the second whole-file pass: the
    /// only code that opens the trace file for hashing is `hash_file`, and a
    /// file-source compose must not reach it.
    #[tokio::test]
    async fn file_trace_compose_does_not_reopen_the_file_for_its_scope() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("mooncake.jsonl");
        std::fs::write(
            &path,
            b"{\"timestamp\":0,\"input_length\":128,\"output_length\":32}\n\
              {\"timestamp\":10,\"input_length\":600,\"output_length\":16,\"hash_ids\":[1,2]}\n",
        )
        .unwrap();

        HASH_FILE_OPENS.with(|opens| opens.set(0));
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Path(path),
        )
        .await;
        assert!(!dataset.conversations().is_empty());
        assert_eq!(
            HASH_FILE_OPENS.with(std::cell::Cell::get),
            0,
            "the composer reopened the source instead of using the scope the loader recorded"
        );
    }

    /// Streaming-derived scope is byte-identical to reopening and hashing
    /// the same source, and both produce identical Mooncake and Bailian
    /// composed content.
    #[tokio::test]
    async fn streamed_trace_scope_matches_the_reread_scope_and_content() {
        let directory = tempfile::tempdir().unwrap();
        let mooncake_path = directory.path().join("mooncake.jsonl");
        std::fs::write(
            &mooncake_path,
            b"{\"timestamp\":0,\"input_length\":128,\"output_length\":32}\n\
              {\"timestamp\":10,\"input_length\":600,\"output_length\":16,\"hash_ids\":[1,2]}\n",
        )
        .unwrap();
        // sha256 of the exact bytes above, first 16 hex digits.
        assert_trace_scope_matches_reread(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Path(mooncake_path),
            "9d2218c157bf1696",
        )
        .await;
        // sha256 of fixtures/bailian-format-contract/valid.data.
        assert_trace_scope_matches_reread(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Path(bailian_fixture("valid.data")),
            "76008146c5271082",
        )
        .await;
    }

    async fn assert_trace_scope_matches_reread(
        loader: Arc<dyn DatasetLoader>,
        composer: Arc<dyn Composer>,
        source: DatasetSource,
        expected_scope: &str,
    ) {
        let load_config = LoadConfig::new(source.clone());
        let rows = loader.load(&load_config).await.unwrap();
        assert_eq!(
            TraceScope::of_rows(&rows).0,
            expected_scope,
            "the streamed scope must equal sha256(file bytes)[..8]"
        );
        // Independent reopen-and-hash computation on the same rows.
        let mut reread_rows = rows.clone();
        for row in &mut reread_rows {
            row.source_scope = None;
        }
        assert_eq!(
            TraceScope::of_rows(&reread_rows).0,
            expected_scope,
            "reopening and hashing the file must derive the same scope"
        );
        let streamed = build(loader.clone(), composer.clone(), source.clone()).await;

        HASH_FILE_OPENS.with(|opens| opens.set(0));
        let reread = build(
            Arc::new(SourceScopeStrippingLoader(loader)),
            composer,
            source,
        )
        .await;
        assert!(
            HASH_FILE_OPENS.with(std::cell::Cell::get) > 0,
            "the reference build must exercise the reopen-and-hash fallback"
        );
        assert_eq!(
            composed_content_checksum(&streamed),
            composed_content_checksum(&reread),
            "streamed and reread scopes must compose identical content"
        );
        eprintln!(
            "composed content checksum {expected_scope}: {}",
            composed_content_checksum(&streamed)
        );
    }

    /// The unknown-key computation names misspelled and foreign keys in
    /// sorted order while known keys stay silent.
    #[test]
    fn unknown_row_keys_are_sorted_and_known_keys_are_silent() {
        let wire: &'static [u8] = b"{\"session_id\":\"s\",\"assistant_response\":\"live\",\"zebra\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n{\"session_id\":\"t\",\"text_input\":\"hi\",\"aaa\":true}\n";
        let rows = crate::dataset::loader::rows_from_bytes(wire, None).unwrap();
        assert_eq!(
            unknown_row_keys(rows.iter()),
            vec!["aaa", "assistant_response", "zebra"]
        );

        let known: &'static [u8] = b"{\"input_length\":1,\"text_input\":\"hi\",\"messages\":[],\"tools\":[],\"payload\":{},\"assistant_responses\":\"recorded\",\"output_length\":2,\"hash_ids\":[1],\"timestamp\":1.0,\"delay\":0.5,\"session_id\":\"s\",\"extra\":{}}\n";
        let rows = crate::dataset::loader::rows_from_bytes(known, None).unwrap();
        assert!(unknown_row_keys(rows.iter()).is_empty());
    }

    /// Row content derives the Mooncake stamp: recorded `messages` rows pin
    /// verbatim replay, while rows authored `assistant_responses: "live"`
    /// derive live-reply threading without any run-level flag.
    #[tokio::test]
    async fn mooncake_row_content_derives_the_context_mode_stamp() {
        let recorded_wire: &'static [u8] =
            b"{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";

        let derived = build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(recorded_wire)),
            None,
        )
        .await;
        let conversation = &derived.conversations()[0];
        assert_eq!(
            derived.context_mode(conversation),
            ConversationContextMode::MessageArrayWithResponses,
            "unauthored messages rows stay verbatim"
        );

        let live_wire: &'static [u8] = b"{\"session_id\":\"s\",\"assistant_responses\":\"live\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let live = build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(live_wire)),
            None,
        )
        .await;
        let conversation = &live.conversations()[0];
        assert_eq!(
            conversation.context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses),
            "live rows derive live-reply threading from row content"
        );
        assert_eq!(
            live.context_mode(conversation),
            ConversationContextMode::DeltasWithoutResponses
        );
    }

    /// An authored run-level context mode may restate the row-derived mode,
    /// but a contradicting one is a hard error instead of a silent override.
    #[tokio::test]
    async fn authored_context_mode_must_match_the_mooncake_row_intent() {
        let recorded_wire: &'static [u8] =
            b"{\"session_id\":\"s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";

        let matching = build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(recorded_wire)),
            Some(ConversationContextMode::MessageArrayWithResponses),
        )
        .await;
        let conversation = &matching.conversations()[0];
        assert!(
            conversation.context_mode.is_none(),
            "an identical authored mode needs no per-conversation stamp"
        );
        assert_eq!(
            matching.context_mode(conversation),
            ConversationContextMode::MessageArrayWithResponses
        );

        let conflicting = try_build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(recorded_wire)),
            Some(ConversationContextMode::DeltasWithoutResponses),
        )
        .await;
        let error = conflicting.unwrap_err().to_string();
        assert!(
            error.contains(
                "requires context mode message_array_with_responses, which conflicts with the authored context mode deltas_without_responses"
            ),
            "unexpected error: {error}"
        );

        let live_wire: &'static [u8] = b"{\"session_id\":\"s\",\"assistant_responses\":\"live\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_length\":2}\n";
        let live_matching = build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(live_wire)),
            Some(ConversationContextMode::DeltasWithoutResponses),
        )
        .await;
        assert_eq!(
            live_matching.context_mode(&live_matching.conversations()[0]),
            ConversationContextMode::DeltasWithoutResponses
        );

        let live_conflicting = try_build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(live_wire)),
            Some(ConversationContextMode::MessageArrayWithResponses),
        )
        .await;
        let error = live_conflicting.unwrap_err().to_string();
        assert!(
            error.contains(
                "requires context mode deltas_without_responses, which conflicts with the authored context mode message_array_with_responses"
            ),
            "unexpected error: {error}"
        );
    }

    async fn build_error(source: DatasetSource) -> String {
        try_build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            source,
            None,
        )
        .await
        .unwrap_err()
        .to_string()
    }

    #[tokio::test]
    async fn mooncake_refuses_message_mode_with_the_oracle_message() {
        let error = build_error(DatasetSource::Inline(json!([
            {"session_id":"s","message_mode":"live","messages":[{"role":"user","content":"hi"}]}
        ])))
        .await;
        assert!(
            error.contains(
                "'message_mode' has been renamed to 'assistant_responses'; use 'live' or 'recorded'"
            ),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn mooncake_rejects_invalid_assistant_responses_values() {
        for value in [
            json!("lives"),
            json!("delta"),
            json!("message_array"),
            json!(""),
            json!(1),
            json!(null),
        ] {
            let error = build_error(DatasetSource::Inline(json!([
                {"session_id":"s","assistant_responses":value,"messages":[{"role":"user","content":"hi"}]}
            ])))
            .await;
            assert!(
                error.contains("assistant_responses must be the string 'recorded' or 'live'"),
                "value {value}: unexpected error: {error}"
            );
        }
    }

    #[tokio::test]
    async fn mooncake_assistant_responses_values_are_case_insensitive() {
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"live","assistant_responses":"LiVe","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"rec","assistant_responses":"RECORDED","messages":[{"role":"user","content":"hi"}]}
            ])),
        )
        .await;
        assert_eq!(
            dataset.conversations()[0].context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses)
        );
        assert_eq!(
            dataset.conversations()[1].context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
    }

    #[tokio::test]
    async fn mooncake_live_requires_messages_input() {
        for row in [
            json!({"session_id":"s","assistant_responses":"live","payload":{"prompt":"x"}}),
            json!({"session_id":"s","assistant_responses":"live","text_input":"hello"}),
            json!({"session_id":"s","assistant_responses":"live","input_length":10}),
        ] {
            let error = build_error(DatasetSource::Inline(json!([row]))).await;
            assert!(
                error.contains("assistant_responses='live' is only supported with 'messages'"),
                "unexpected error: {error}"
            );
        }
    }

    #[tokio::test]
    async fn mooncake_live_rejects_extra_conversation_input_keys() {
        for extra in [
            json!({"messages": []}),
            json!({"input": "x"}),
            json!({"input": "x", "messages": []}),
        ] {
            let error = build_error(DatasetSource::Inline(json!([
                {"session_id":"s","assistant_responses":"live","messages":[{"role":"user","content":"hi"}],"extra":extra}
            ])))
            .await;
            assert!(
                error.contains("'extra' must not contain conversation input keys"),
                "extra {extra}: unexpected error: {error}"
            );
        }
        // Unrelated extra keys stay legal for live rows, and the same
        // collision keys stay legal for recorded verbatim replay.
        build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"live","assistant_responses":"live","messages":[{"role":"user","content":"hi"}],"extra":{"temperature":0.5}},
                {"session_id":"rec","messages":[{"role":"user","content":"hi"}],"extra":{"messages":[]}}
            ])),
        )
        .await;
    }

    #[tokio::test]
    async fn mooncake_rejects_mixed_assistant_response_modes_in_a_session() {
        for rows in [
            json!([
                {"session_id":"s","assistant_responses":"live","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"s","messages":[{"role":"user","content":"next"}]}
            ]),
            json!([
                {"session_id":"s","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"s","assistant_responses":"live","messages":[{"role":"user","content":"next"}]}
            ]),
            json!([
                {"session_id":"s","assistant_responses":"recorded","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"s","assistant_responses":"live","messages":[{"role":"user","content":"next"}]}
            ]),
        ] {
            let error = build_error(DatasetSource::Inline(rows)).await;
            assert!(
                error.contains(
                    "mixes assistant_responses='live' and assistant_responses='recorded'"
                ),
                "unexpected error: {error}"
            );
        }
    }

    #[tokio::test]
    async fn mooncake_live_delta_refuses_recorded_assistant_after_first_row() {
        let error = build_error(DatasetSource::Inline(json!([
            {"session_id":"s","assistant_responses":"live","messages":[
                {"role":"assistant","content":"prior history"},
                {"role":"user","content":"first"}
            ]},
            {"session_id":"s","assistant_responses":"live","messages":[
                {"role":"assistant","content":"stale reply"},
                {"role":"user","content":"second"}
            ]}
        ])))
        .await;
        assert!(
            error.contains("only first-row history may contain recorded assistants"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn mooncake_independent_sessions_choose_independent_modes() {
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"live","assistant_responses":"live","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"rec","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"live","assistant_responses":"live","messages":[{"role":"user","content":"next"}]}
            ])),
        )
        .await;
        assert_eq!(dataset.conversations().len(), 2);
        let live = &dataset.conversations()[0];
        let recorded = &dataset.conversations()[1];
        assert_eq!(live.session_id.as_str(), "live");
        assert_eq!(live.turns.len(), 2);
        assert_eq!(
            live.context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses)
        );
        assert_eq!(recorded.session_id.as_str(), "rec");
        assert_eq!(
            recorded.context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
    }

    /// Fixed-schedule windows filter trace rows before grouping sessions.
    /// A crossing multi-turn session retains exactly its in-window rows;
    /// expected session/timestamp groups follow the oracle loader's
    /// fixed-schedule offset semantics (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[tokio::test]
    async fn trace_window_filters_rows_before_grouping_like_the_oracle() {
        let source = || {
            DatasetSource::Inline(json!([
                {"session_id":"s1","timestamp":0,"text_input":"a","output_length":4},
                {"session_id":"s1","timestamp":15,"text_input":"b","output_length":4},
                {"session_id":"s2","timestamp":20,"text_input":"c","output_length":4},
                {"session_id":"s1","timestamp":30,"text_input":"d","output_length":4},
                {"session_id":"s3","timestamp":5,"text_input":"e","output_length":4},
                {"session_id":"s3","timestamp":25,"text_input":"f","output_length":4},
                {"session_id":"s4","timestamp":12,"text_input":"g","output_length":4}
            ]))
        };
        /// `(session id, retained row timestamps)` in grouped order.
        type Groups = &'static [(&'static str, &'static [f64])];
        let cases: [(Option<f64>, Option<f64>, Groups); 5] = [
            (
                None,
                None,
                &[
                    ("s1", &[0.0, 15.0, 30.0]),
                    ("s2", &[20.0]),
                    ("s3", &[5.0, 25.0]),
                    ("s4", &[12.0]),
                ],
            ),
            (
                Some(10.0),
                None,
                &[
                    ("s1", &[15.0, 30.0]),
                    ("s2", &[20.0]),
                    ("s3", &[25.0]),
                    ("s4", &[12.0]),
                ],
            ),
            (
                None,
                Some(20.0),
                &[
                    ("s1", &[0.0, 15.0]),
                    ("s2", &[20.0]),
                    ("s3", &[5.0]),
                    ("s4", &[12.0]),
                ],
            ),
            (
                Some(10.0),
                Some(20.0),
                &[("s1", &[15.0]), ("s2", &[20.0]), ("s4", &[12.0])],
            ),
            (
                Some(14.0),
                Some(26.0),
                &[("s1", &[15.0]), ("s2", &[20.0]), ("s3", &[25.0])],
            ),
        ];
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        for (start_ms, end_ms, expected) in cases {
            let load = LoadConfig::new(source())
                .with_trace_window(crate::dataset::loader::TraceWindow { start_ms, end_ms });
            let dataset = registry
                .build_dataset(
                    Some("mooncake_trace"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let groups: Vec<(String, Vec<f64>)> = dataset
                .conversations()
                .iter()
                .map(|conversation| {
                    (
                        conversation.session_id.as_str().to_owned(),
                        conversation
                            .turns
                            .iter()
                            .map(|turn| turn.timestamp_ms.unwrap())
                            .collect(),
                    )
                })
                .collect();
            let expected: Vec<(String, Vec<f64>)> = expected
                .iter()
                .map(|(session, timestamps)| ((*session).to_owned(), timestamps.to_vec()))
                .collect();
            assert_eq!(groups, expected, "window {start_ms:?}..{end_ms:?}");
        }
    }

    #[tokio::test]
    async fn mooncake_live_rows_reject_timestamp_offset_filtering() {
        let live = || {
            DatasetSource::Inline(json!([
                {"session_id":"s","assistant_responses":"live","timestamp":50.0,"messages":[{"role":"user","content":"hi"}]},
                {"session_id":"s","assistant_responses":"live","timestamp":150.0,"messages":[{"role":"user","content":"next"}]}
            ]))
        };
        // An offset of zero still counts as configured.
        let mut config = LoadConfig::new(live());
        config.start_offset_ms = Some(0.0);
        let error = MooncakeTraceDatasetLoader
            .load(&config)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("cannot be combined with assistant_responses='live' entries"),
            "unexpected error: {error}"
        );

        // The rejection fires even when every live row falls outside the
        // window: rows are parsed and validated before filtering.
        let mut config = LoadConfig::new(live());
        config.start_offset_ms = Some(1000.0);
        let error = MooncakeTraceDatasetLoader
            .load(&config)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("cannot be combined with assistant_responses='live' entries"),
            "unexpected error: {error}"
        );

        // Recorded rows keep ordinary offset filtering, including rows a
        // live-mode session would depend on being dropped here.
        let mut config = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"s","timestamp":50.0,"messages":[{"role":"user","content":"hi"}]},
            {"session_id":"s","timestamp":150.0,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"user","content":"next"}]}
        ])));
        config.start_offset_ms = Some(100.0);
        let rows = MooncakeTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(rows.len(), 1);
    }

    /// The unknown-key warning is part of the load contract, not a side effect
    /// of decoding bytes: the inline source must detect the same key set and
    /// emit the same message as the byte source.
    #[test]
    fn inline_source_emits_the_same_unknown_key_warning() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(inline_source_emits_the_same_unknown_key_warning)
            ),
            &[],
        ) {
            return;
        }
        let rows = json!([
            {"messages": [{"role": "user", "content": "a"}], "bogus_key": 1, "another": true},
            {"messages": [{"role": "user", "content": "b"}], "bogus_key": 2}
        ]);
        let jsonl: Vec<String> = rows
            .as_array()
            .expect("an array of rows")
            .iter()
            .map(|row| serde_json::to_string(row).expect("row serializes"))
            .collect();
        let byte_config = LoadConfig::new(DatasetSource::Bytes(Bytes::from(jsonl.join("\n"))));
        let inline_config = LoadConfig::new(DatasetSource::Inline(rows));

        let (byte_result, byte_logs) = capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(MooncakeTraceDatasetLoader.load(&byte_config))
        });
        let (inline_result, inline_logs) = capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(MooncakeTraceDatasetLoader.load(&inline_config))
        });
        assert_eq!(
            byte_result.expect("byte load").len(),
            inline_result.expect("inline load").len()
        );

        let warning = |logs: &str| {
            logs.lines()
                .filter(|line| line.contains("unrecognized top-level row key"))
                .filter_map(|line| line.split_once("Mooncake trace: "))
                .map(|(_, message)| format!("Mooncake trace: {message}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(warning(&inline_logs), warning(&byte_logs));
        assert_eq!(
            warning(&inline_logs),
            [format!(
                "Mooncake trace: unrecognized top-level row key(s) [\"another\", \"bogus_key\"] are ignored. Check for misspellings of supported keys {MOONCAKE_ROW_KEYS:?}; a semantics-changing field requires the _format header's required_reader_capabilities."
            )]
        );
    }

    /// A record the byte path refuses must be refused from an inline source
    /// with the same message — including the byte-position suffix, which the
    /// fast path inherits by replaying the refused record through the byte
    /// path rather than inventing its own wording.
    #[tokio::test]
    async fn inline_rejections_match_the_byte_path_message() {
        for record in [
            json!({"messages": []}),
            json!({"input_length": 0}),
            json!({"hash_ids": [1]}),
            json!({"messages": [{"role": "user", "content": "a"}], "tools": [1]}),
            json!({"messages": [{"role": "user", "content": "a"}], "message_mode": "live"}),
            json!({"messages": [{"role": "user", "content": "a"}], "input_length": 4}),
            json!({"payload": {}}),
            json!({"messages": [{"role": "user", "content": "a"}], "type": "other"}),
            json!("not an object"),
        ] {
            let line = serde_json::to_vec(&record).expect("record serializes");
            let byte_error = MooncakeTraceDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from(line))))
                .await
                .expect_err("the byte path refuses this record")
                .to_string();
            let inline_error = MooncakeTraceDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Inline(record.clone())))
                .await
                .expect_err("the inline path refuses this record")
                .to_string();
            assert_eq!(inline_error, byte_error, "record {record}");
        }
    }

    /// The byte path is also the wide-integer path: an integer above 2^53 is
    /// exact in JSON and in `serde_json::Number`, and only an `f64` detour
    /// would round it. The inline path must land the authored magnitude in the
    /// typed row exactly as the byte path does.
    #[tokio::test]
    async fn inline_source_preserves_wide_integers_exactly() {
        const WIDE: u64 = 9_007_199_254_740_993; // 2^53 + 1, not an f64 value
        let record = json!({
            "input_length": WIDE,
            "output_length": 4,
            "hash_ids": [9_007_199_254_740_993i64, i64::MAX],
        });
        let load = |source: DatasetSource| {
            let config = LoadConfig::new(source);
            async move {
                let rows = MooncakeTraceDatasetLoader
                    .load(&config)
                    .await
                    .expect("the record loads");
                let typed = rows
                    .into_iter()
                    .next()
                    .expect("one row")
                    .typed
                    .expect("typed row");
                let crate::dataset::loader::TypedRowPayload::Mooncake(row) = typed else {
                    panic!("the record decodes as a mooncake row");
                };
                *row
            }
        };
        let line = serde_json::to_vec(&record).expect("record serializes");
        let byte_row = load(DatasetSource::Bytes(Bytes::from(line))).await;
        let inline_row = load(DatasetSource::Inline(record)).await;
        assert_eq!(inline_row.input_length, Some(WIDE));
        assert_eq!(inline_row.hash_ids, [9_007_199_254_740_993i64, i64::MAX]);
        assert_eq!(inline_row.input_length, byte_row.input_length);
        assert_eq!(inline_row.hash_ids, byte_row.hash_ids);
        assert_eq!(inline_row.output_length, byte_row.output_length);
    }

    /// An offset window with no trace entries fails at load time, naming
    /// the offsets and filter skip counts in order: offset skips, then
    /// max_isl skips (Python oracle at `0787354a`). It does not defer to an
    /// unrelated empty-benchmark error.
    #[tokio::test]
    async fn mooncake_empty_window_fails_naming_offsets_and_comma_grouped_skips() {
        let rows: Vec<Value> = (0..1001)
            .map(|index| {
                json!({"session_id": format!("s{index}"), "timestamp": 50.0 + f64::from(index), "messages":[{"role":"user","content":"hi"}]})
            })
            .collect();
        let mut config = LoadConfig::new(DatasetSource::Inline(Value::Array(rows)));
        config.start_offset_ms = Some(2000.0);
        config.end_offset_ms = Some(4000.0);
        let error = MooncakeTraceDatasetLoader
            .load(&config)
            .await
            .unwrap_err()
            .to_string();
        // `DatasetError::Validation` displays with an `invalid dataset: ` prefix.
        assert_eq!(
            error,
            "invalid dataset: No trace entries remain in <inline records> after filtering: 1,001 outside the \
             fixed-schedule offset window (start 2000 ms, end 4000 ms); check \
             --fixed-schedule-start-offset and --fixed-schedule-end-offset against the \
             trace's timestamps.",
            "unexpected error: {error}"
        );
    }

    /// Offset and max_isl skips compose in oracle order — the offset reason
    /// first — and an unset bound renders as the oracle's `None`.
    #[tokio::test]
    async fn mooncake_empty_window_lists_offset_then_max_isl_reasons() {
        let mut rows: Vec<Value> = (0..5)
            .map(|index| {
                json!({"session_id": format!("s{index}"), "timestamp": 50.0, "messages":[{"role":"user","content":"hi"}]})
            })
            .collect();
        // Three more rows pass the window but exceed max_isl. Mooncake rows
        // carry exactly one content field, so these use bare `input_length`.
        for index in 0..3 {
            rows.push(json!({"session_id": format!("big{index}"), "timestamp": 150.0, "input_length": 4096}));
        }
        let mut config = LoadConfig::new(DatasetSource::Inline(Value::Array(rows)));
        config.start_offset_ms = Some(100.0);
        config.max_input_tokens = Some(1024);
        let error = MooncakeTraceDatasetLoader
            .load(&config)
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "invalid dataset: No trace entries remain in <inline records> after filtering: 5 outside the \
             fixed-schedule offset window (start 100 ms, end None ms); check \
             --fixed-schedule-start-offset and --fixed-schedule-end-offset against the \
             trace's timestamps; 3 over max_isl of 1024.",
            "unexpected error: {error}"
        );
    }

    /// A max_isl-only empty result is not the offset-window case: the oracle
    /// gates the raise on `_skipped_traces`, so the load returns empty.
    #[tokio::test]
    async fn mooncake_max_isl_only_filtering_does_not_raise() {
        let mut config = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"s","timestamp":50.0,"input_length":4096}
        ])));
        config.max_input_tokens = Some(1024);
        let rows = MooncakeTraceDatasetLoader.load(&config).await.unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn bailian_empty_window_replaces_the_generic_empty_error() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(bailian_empty_window_replaces_the_generic_empty_error)
            ),
            &[],
        ) {
            return;
        }
        let source = || {
            DatasetSource::Inline(json!([
                {"chat_id":1,"timestamp":1.25,"input_length":32,"output_length":3,"hash_ids":[10]},
                {"chat_id":2,"timestamp":2.5,"input_length":16,"output_length":2,"hash_ids":[11]}
            ]))
        };
        let load = |config: &LoadConfig| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(BailianTraceDatasetLoader.load(config))
        };
        let mut config = LoadConfig::new(source());
        config.start_offset_ms = Some(10_000.0);
        let (result, logs) = capture_logs(|| load(&config));
        let error = result.unwrap_err().to_string();
        assert_eq!(
            error,
            "invalid dataset: No trace entries remain in <inline records> after filtering: 2 outside the \
             fixed-schedule offset window (start 10000 ms, end None ms); check \
             --fixed-schedule-start-offset and --fixed-schedule-end-offset against the \
             trace's timestamps.",
            "unexpected error: {error}"
        );
        assert!(
            !logs.contains("Skipped "),
            "the everything-filtered message owns the counts, so it is not logged twice: {logs:?}"
        );

        // Without an offset-window skip the pre-existing empty error stands —
        // but the oracle still reports the max_isl count, so the summary is
        // emitted before the error rather than lost with it.
        let mut config = LoadConfig::new(source());
        config.max_input_tokens = Some(1);
        let (result, logs) = capture_logs(|| load(&config));
        let error = result.unwrap_err().to_string();
        assert_eq!(
            error, "invalid dataset: Bailian trace contains no rows after validation and filtering",
            "unexpected error: {error}"
        );
        let summaries: Vec<_> = logs
            .lines()
            .filter(|line| line.contains("Skipped "))
            .collect();
        assert_eq!(
            summaries.len(),
            1,
            "a max_isl-only empty load reports its skip count once and adds no zero-count \
             offset line: {logs:?}"
        );
        assert!(
            summaries[0].contains("Skipped 2 traces because input_length exceeded max_isl of 1"),
            "the count must survive the generic empty error: {logs:?}"
        );
    }

    /// An offset-exhausted BurstGPT corpus reports its filtering counts before
    /// raising, matching the upstream failed-arrival loader contract.
    #[test]
    fn burst_gpt_empty_window_reports_filtering_before_error() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(burst_gpt_empty_window_reports_filtering_before_error)
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens,Model\n1.5,4,3,gpt\n2.0,5,2,gpt\n",
        )
        .unwrap();
        let mut config = LoadConfig::new(DatasetSource::Path(path.clone()));
        config.end_offset_ms = Some(1_000.0);
        let (result, logs) = capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(BurstGptTraceDatasetLoader.load(&config))
        });
        let error = result.expect_err("an offset-exhausted BurstGPT corpus must fail");
        assert!(error.to_string().contains("offset window"), "{error}");
        let summaries: Vec<_> = logs
            .lines()
            .filter(|line| line.contains("Skipped "))
            .collect();
        assert_eq!(
            summaries.len(),
            1,
            "an empty load reports its offset skips once and nothing for the unconfigured \
             max_isl filter (no zero-count line): {logs:?}"
        );
        assert!(
            summaries[0].contains(
                "Skipped 2 traces because they were before the start offset of None or after \
                 the end offset of 1000"
            ),
            "the zero-rows-survive summary must name the real count: {logs:?}"
        );
    }

    /// Same shape at the sagemaker_data_capture loader: the oracle's override
    /// never raises the everything-filtered message, so the window filters and
    /// an empty result stays an empty load.
    ///
    /// As at burst_gpt, the skip summary must be emitted when no row survives,
    /// counting the rows the offset window removed and adding nothing for the
    /// unconfigured `max_isl` filter.
    #[test]
    fn sagemaker_capture_empty_window_filters_without_the_everything_filtered_raise() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    sagemaker_capture_empty_window_filters_without_the_everything_filtered_raise
                )
            ),
            &[],
        ) {
            return;
        }
        let request = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":9}"#;
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let capture = |id: &str, time: &str| {
            json!({
                "captureData": {
                    "endpointInput": {"data": STANDARD.encode(request), "encoding":"BASE64"},
                    "endpointOutput": {"data": response, "encoding":"JSON"}
                },
                "eventMetadata": {"eventId": id, "inferenceTime": time}
            })
        };
        // Timestamps zero-align to the earliest row, so the two land at 0 ms
        // and 1000 ms, both below a 60 s start offset, which skips them.
        let source = DatasetSource::Inline(json!([
            capture("a", "2026-04-29T00:03:18Z"),
            capture("b", "2026-04-29T00:03:19Z")
        ]));
        let mut config = LoadConfig::new(source);
        config.start_offset_ms = Some(60_000.0);
        let (result, logs) = capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(SageMakerDataCaptureDatasetLoader.load(&config))
        });
        let rows = result.expect("a sagemaker_capture empty window is an empty load, not an error");
        assert!(
            rows.is_empty(),
            "the window excludes both rows without raising: {rows:?}"
        );
        let summaries: Vec<_> = logs
            .lines()
            .filter(|line| line.contains("Skipped "))
            .collect();
        assert_eq!(
            summaries.len(),
            1,
            "an empty load reports its offset skips once and nothing for the unconfigured \
             max_isl filter (no zero-count line): {logs:?}"
        );
        assert!(
            summaries[0].contains(
                "Skipped 2 traces because they were before the start offset of 60000 or after \
                 the end offset of None"
            ),
            "the zero-rows-survive summary must name the real count: {logs:?}"
        );
    }

    /// The fail-closed offset rejection also fires where fixed-schedule windows
    /// actually apply: at the phase-plan seam, keyed on the live delta lineage
    /// each session carries rather than on context-mode stamps.
    #[tokio::test]
    async fn mooncake_live_sessions_reject_first_turn_windows() {
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"live","assistant_responses":"live","timestamp":50.0,"messages":[{"role":"user","content":"hi"}],"output_length":2},
                {"session_id":"live","assistant_responses":"live","timestamp":150.0,"messages":[{"role":"user","content":"next"}],"output_length":2},
                {"session_id":"rec","timestamp":500.0,"messages":[{"role":"user","content":"hi"}],"output_length":2}
            ])),
        )
        .await;

        let live = &dataset.conversations()[0];
        let recorded = &dataset.conversations()[1];
        assert!(live.has_live_delta_rows);
        assert!(!recorded.has_live_delta_rows);

        let error = dataset
            .filter_first_turn_window(Some(100.0), None)
            .expect_err("a fixed-schedule offset over live delta sessions must fail closed")
            .to_string();
        assert!(
            error.contains("cannot be combined with assistant_responses='live' entries"),
            "unexpected error: {error}"
        );

        dataset
            .filter_first_turn_window(None, None)
            .expect("live sessions are valid when no offset window is configured");
    }

    /// An authored context mode identical to the row-derived one suppresses the
    /// per-conversation stamp but never the lineage marker: the offset
    /// rejection still fires.
    #[tokio::test]
    async fn mooncake_live_sessions_reject_first_turn_windows_under_matching_authored_mode() {
        let dataset = build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"live","assistant_responses":"live","timestamp":50.0,"messages":[{"role":"user","content":"hi"}],"output_length":2},
                {"session_id":"live","assistant_responses":"live","timestamp":150.0,"messages":[{"role":"user","content":"next"}],"output_length":2}
            ])),
            Some(ConversationContextMode::DeltasWithoutResponses),
        )
        .await;

        let conversation = &dataset.conversations()[0];
        assert!(
            conversation.context_mode.is_none(),
            "an identical authored mode needs no per-conversation stamp"
        );
        assert!(conversation.has_live_delta_rows);

        dataset
            .filter_first_turn_window(None, Some(100.0))
            .expect_err("the rejection survives identical authored context modes");
    }

    /// Recorded mooncake sessions keep ordinary session-aware windowing.
    #[tokio::test]
    async fn mooncake_recorded_sessions_accept_first_turn_windows() {
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"a","timestamp":50.0,"messages":[{"role":"user","content":"hi"}],"output_length":2},
                {"session_id":"b","timestamp":150.0,"messages":[{"role":"user","content":"hi"}],"output_length":2}
            ])),
        )
        .await;

        let filtered = dataset
            .filter_first_turn_window(Some(100.0), None)
            .expect("recorded sessions accept timestamp windows");

        assert_eq!(filtered.conversations().len(), 1);
        assert_eq!(filtered.conversations()[0].session_id.as_str(), "b");
    }

    #[test]
    fn mooncake_can_load_claims_explicit_response_mode_keys() {
        let probe = |value: Value| DatasetProbe {
            value: Some(value),
            path: None,
        };
        // Even invalid values are claimed so Mooncake validation reports them
        // instead of another loader replaying the row.
        assert!(MooncakeTraceDatasetLoader.can_load(&probe(
            json!({"messages": [{"role": "user", "content": "hi"}], "assistant_responses": "lives"})
        )));
        assert!(MooncakeTraceDatasetLoader.can_load(&probe(
            json!({"messages": [{"role": "user", "content": "hi"}], "message_mode": "live"})
        )));
        assert!(MooncakeTraceDatasetLoader.can_load(&probe(
            json!({"messages": [{"role": "user", "content": "hi"}], "assistant_responses": "live"})
        )));
        // Rows without explicit keys still probe by schema shape.
        assert!(MooncakeTraceDatasetLoader.can_load(&probe(
            json!({"messages": [{"role": "user", "content": "hi"}]})
        )));
        assert!(!MooncakeTraceDatasetLoader.can_load(&probe(json!({"foo": 1}))));
    }

    #[test]
    fn implicit_message_delta_heuristic_cases() {
        let user = |content: &str| json!({"role": "user", "content": content});
        let assistant = |content: &str| json!({"role": "assistant", "content": content});
        // Rows arrive through the production parse so the heuristic sees the
        // same typed shape the streaming loader produces.
        let row = |value: Value| {
            let bytes = serde_json::to_vec(&value).unwrap();
            let origin = RowOrigin::Inline { index: 0 };
            let parsed: MooncakeRaw<'_> = serde_json::from_slice(&bytes).unwrap();
            let mode = parsed.validate(&origin).unwrap();
            let response_mode = parsed.assistant_responses.is_some().then_some(mode);
            mooncake_row_from_raw(origin, parsed, response_mode)
        };
        let looks = |rows: &[&MooncakeRow]| looks_like_implicit_message_deltas(rows);

        // Single rows are never suspicious.
        assert!(!looks(&[&row(json!({"messages": [user("a")]}))]));
        // A non-messages row clears the whole session.
        assert!(!looks(&[
            &row(json!({"messages": [user("a")]})),
            &row(json!({"input_length": 5}))
        ]));
        // An explicit mode anywhere (even 'recorded') is a deliberate choice.
        assert!(!looks(&[
            &row(json!({"messages": [user("a")]})),
            &row(json!({"messages": [user("a"), user("b")], "assistant_responses": "recorded"}))
        ]));
        assert!(!looks(&[
            &row(json!({"messages": [user("a")], "assistant_responses": "live"})),
            &row(json!({"messages": [user("b")]}))
        ]));
        // No assistant message in any row reads as incremental input.
        assert!(looks(&[
            &row(json!({"messages": [user("a")]})),
            &row(json!({"messages": [user("a"), user("b")]}))
        ]));
        // Prefix-preserving growth through recorded assistant replies is the
        // intentional full-history shape.
        assert!(!looks(&[
            &row(json!({"messages": [user("a"), assistant("r")]})),
            &row(json!({"messages": [user("a"), assistant("r"), user("b")]}))
        ]));
        // Identical complete histories are self-contained.
        assert!(!looks(&[
            &row(json!({"messages": [user("a"), assistant("r")]})),
            &row(json!({"messages": [user("a"), assistant("r")]}))
        ]));
        // A shorter follow-up row drops authored history.
        assert!(looks(&[
            &row(json!({"messages": [user("a"), assistant("r"), user("b")]})),
            &row(json!({"messages": [user("a"), assistant("r")]}))
        ]));
        // Same-length rows whose overlapping prefix differs are not history.
        assert!(looks(&[
            &row(json!({"messages": [user("a"), assistant("r")]})),
            &row(json!({"messages": [user("a"), assistant("different")]}))
        ]));
    }

    #[tokio::test]
    async fn mooncake_suspicious_unmarked_sessions_still_load_as_recorded() {
        // The implicit-delta heuristic warns but never fails the load.
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"s","messages":[{"role":"user","content":"hi"}]},
                {"session_id":"s","messages":[{"role":"user","content":"next"}]}
            ])),
        )
        .await;
        let conversation = &dataset.conversations()[0];
        assert_eq!(conversation.turns.len(), 2);
        assert_eq!(
            conversation.context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
    }

    /// Sessions spanning several compose batches (tests flush every
    /// `MOONCAKE_COMPOSE_BATCH_ROWS` = 8 rows) keep their parent chains and
    /// compose byte-identically across runs.
    #[tokio::test]
    async fn mooncake_multi_batch_sessions_stay_deterministic_and_chained() {
        let mut rows = Vec::new();
        for index in 0..25 {
            rows.push(json!({"session_id":"a","timestamp":index*10,"input_length":640,"output_length":2,"hash_ids":[index % 7, 42]}));
            if index % 3 == 0 {
                rows.push(json!({"session_id":"b","timestamp":index*10+5,"text_input":format!("row {index}"),"output_length":2}));
            }
        }
        let first = try_build_mooncake(DatasetSource::Inline(Value::Array(rows.clone())))
            .await
            .unwrap();
        let second = try_build_mooncake(DatasetSource::Inline(Value::Array(rows)))
            .await
            .unwrap();
        assert_eq!(first.conversations().len(), 2);
        let project = |dataset: &crate::dataset::Dataset| -> Vec<_> {
            dataset
                .conversations()
                .iter()
                .map(|conversation| {
                    (
                        conversation.session_id.as_str().to_string(),
                        conversation
                            .turns
                            .iter()
                            .map(|turn| {
                                (
                                    turn.timestamp_ms,
                                    turn.delay_ms,
                                    turn.max_tokens,
                                    turn.input_tokens,
                                    turn.content.len(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        };
        let (first_projected, second_projected) = (project(&first), project(&second));
        assert_eq!(first_projected, second_projected);
        // The crossing actually happened: 25 + 9 rows at a batch size of 8.
        assert_eq!(first_projected[0].1.len(), 25);
        assert_eq!(first_projected[1].1.len(), 9);
    }

    /// The authored `messages`/`payload` token counts the parallel phase
    /// computes are installed on the turn that owns them, with `messages` tool
    /// texts landing in `tool_tokens` rather than `input_tokens`.
    ///
    /// The test batch size is 8 (`MOONCAKE_COMPOSE_BATCH_ROWS`), so these 12
    /// rows flush a full batch through the parallel phase before the tail
    /// batch. Every row's authored text has a distinct length, so a count that
    /// is dropped, attached to the wrong turn, or off by one changes an
    /// asserted value. `inputs.json` hashes request bodies only, so this is the
    /// only assertion on the counts themselves.
    #[tokio::test]
    async fn mooncake_authored_body_counts_are_exact_across_the_batch_boundary() {
        let mut rows = Vec::new();
        // `messages` rows with tools: message contents count toward
        // `input_tokens`, tool name/description/parameters toward `tool_tokens`.
        for index in 0..6 {
            rows.push(json!({
                "session_id": "msg",
                "timestamp": index * 10,
                "messages": [
                    {"role": "user", "content": format!("user prompt {index}")},
                    {"role": "assistant", "content": format!("reply {index} {}", "x".repeat(index))},
                    {"role": "user", "content": format!("follow up {index}")}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": format!("tool_{index}"),
                        "description": format!("tool description {index}"),
                        "parameters": {"unit": format!("unit_{index}")}
                    }
                }],
                "output_length": 2
            }));
        }
        // Verbatim `payload` rows count their payload's extracted texts.
        for index in 0..3 {
            rows.push(json!({
                "session_id": "payload",
                "timestamp": index * 10,
                "payload": {
                    "messages": [
                        {"role": "user", "content": format!("payload prompt {index} {}", "y".repeat(index))}
                    ],
                    "temperature": 0.2
                },
                "output_length": 2
            }));
        }
        // Delta rows keep their existing count path (`text_input` encode).
        for index in 0..3 {
            rows.push(json!({
                "session_id": "delta",
                "timestamp": index * 10,
                "text_input": format!("delta text {index} {}", "z".repeat(index)),
                "output_length": 2
            }));
        }

        let dataset = try_build_mooncake(DatasetSource::Inline(Value::Array(rows)))
            .await
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let tokens = |text: &str| tokenizer.encode(text).unwrap().len() as u64;

        // Sessions group in first-appearance order: msg, payload, delta.
        let conversations = dataset.conversations();
        assert_eq!(conversations.len(), 3);
        let projected = |conversation: &Conversation| -> Vec<(Option<u64>, u64)> {
            conversation
                .turns
                .iter()
                .map(|turn| (turn.input_tokens, turn.tool_tokens))
                .collect()
        };

        let mut expected_msg = Vec::new();
        for index in 0..6 {
            let contents = [
                format!("user prompt {index}"),
                format!("reply {index} {}", "x".repeat(index)),
                format!("follow up {index}"),
            ];
            let input = contents.iter().map(|text| tokens(text)).sum::<u64>();
            let parameters =
                serde_json::to_string(&json!({"unit": format!("unit_{index}")})).unwrap();
            let tool = tokens(&format!("tool_{index}"))
                + tokens(&format!("tool description {index}"))
                + tokens(&parameters);
            expected_msg.push((Some(input), tool));
        }
        assert_eq!(projected(&conversations[0]), expected_msg);

        let mut expected_payload = Vec::new();
        for index in 0..3 {
            let content = format!("payload prompt {index} {}", "y".repeat(index));
            expected_payload.push((Some(tokens(&content)), 0));
        }
        assert_eq!(projected(&conversations[1]), expected_payload);

        let mut expected_delta = Vec::new();
        for index in 0..3 {
            let text = format!("delta text {index} {}", "z".repeat(index));
            expected_delta.push((Some(tokens(&text)), 0));
        }
        assert_eq!(projected(&conversations[2]), expected_delta);

        // All 12 rows produced a turn; the messages/payload counts above came
        // from a full batch that crossed the 8-row boundary.
        assert_eq!(
            conversations
                .iter()
                .map(|conversation| conversation.turns.len())
                .sum::<usize>(),
            12
        );
    }

    /// The per-session token memo turns a trajectory's quadratic re-encode into
    /// one encode per distinct authored text.
    ///
    /// A `mooncake_hf` trajectory records the whole message prefix before every
    /// assistant boundary, so a session's rows are nested prefixes. Grouping a
    /// session's rows onto one parallel unit lets one memo see all of them; the
    /// same rows split into one session each cannot share a memo. This asserts
    /// the grouping is what produces the saving, and that it changes no count.
    #[tokio::test]
    async fn mooncake_session_grouping_encodes_each_distinct_text_once() {
        use aiperf_core::model::exchange::TokenizerResult;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct CountingTokenizer {
            inner: TiktokenTokenizer,
            calls: AtomicU64,
        }
        impl TextTokenizer for CountingTokenizer {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.encode(text)
            }
            fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
                self.inner.decode(token_ids)
            }
            fn bos_token_id(&self) -> Option<u32> {
                self.inner.bos_token_id()
            }
            fn eos_token_id(&self) -> Option<u32> {
                self.inner.eos_token_id()
            }
            fn name(&self) -> &str {
                self.inner.name()
            }
            // Forwarded because `count` is not overridden: the wrapper observes
            // how many encodes happen but never changes a count. Without the
            // forward the memo would correctly refuse to cache, and the test
            // would be asserting the absence of the behavior it exists to prove.
            fn create_preparation_counts(
                &self,
            ) -> Option<aiperf_core::model::exchange::PreparedContentCounts<'_>> {
                self.inner.create_preparation_counts()
            }
        }

        // Row `turn` records the prefix before its own assistant boundary:
        // `user 0, assistant 0, ..., user turn`. Four rows in one session repeat
        // every earlier text, so the naive path encodes 1 + 3 + 5 + 7 = 16
        // texts while only 7 are distinct.
        let rows = |session_for: &dyn Fn(usize) -> String| -> Vec<Value> {
            (0..4)
                .map(|turn| {
                    let mut messages = Vec::new();
                    for index in 0..=turn {
                        messages.push(json!({"role": "user", "content": format!("user {index}")}));
                        if index < turn {
                            messages.push(
                                json!({"role": "assistant", "content": format!("assistant {index}")}),
                            );
                        }
                    }
                    json!({
                        "session_id": session_for(turn),
                        "timestamp": turn * 10,
                        "messages": messages,
                        "output_length": 2,
                    })
                })
                .collect()
        };

        let grouped = CountingTokenizer {
            inner: TiktokenTokenizer::builtin(),
            calls: AtomicU64::new(0),
        };
        let grouped_dataset = try_build_mooncake_with_tokenizer(
            DatasetSource::Inline(Value::Array(rows(&|_| "s".to_owned()))),
            &grouped,
        )
        .await
        .unwrap();
        let grouped_calls = grouped.calls.load(Ordering::Relaxed);

        let split = CountingTokenizer {
            inner: TiktokenTokenizer::builtin(),
            calls: AtomicU64::new(0),
        };
        let split_dataset = try_build_mooncake_with_tokenizer(
            DatasetSource::Inline(Value::Array(rows(&|turn| format!("s{turn}")))),
            &split,
        )
        .await
        .unwrap();
        let split_calls = split.calls.load(Ordering::Relaxed);

        // Grouping is a pure saving: the same rows in one session must encode
        // strictly fewer texts than the same rows in four sessions.
        assert!(
            grouped_calls < split_calls,
            "one session encoded {grouped_calls} texts, split sessions {split_calls}; \
             the per-session memo did not collapse the nested prefixes"
        );

        // And the authored counts are identical either way: the memo returns
        // exactly `encode(text).len()`, so a hit and a miss agree.
        let counts = |dataset: &crate::dataset::Dataset| -> Vec<(Option<u64>, u64)> {
            dataset
                .conversations()
                .iter()
                .flat_map(|conversation| conversation.turns.iter())
                .map(|turn| (turn.input_tokens, turn.tool_tokens))
                .collect()
        };
        assert_eq!(counts(&grouped_dataset).len(), 4);
        assert_eq!(counts(&split_dataset).len(), 4);
        assert_eq!(counts(&grouped_dataset), counts(&split_dataset));
    }

    /// A tokenizer that has not opted into deterministic count reuse is never
    /// memoized, and its counts are unchanged by that.
    ///
    /// `TextTokenizer::create_preparation_counts` is the opt-in: a backend that
    /// does not override it may return a different length for the same text on a
    /// later call, so a cached count would freeze a first-seen value. The wrapper
    /// here delegates `encode` unchanged but withholds the opt-in, which is
    /// exactly the shape of an unknown or stateful backend. It must therefore
    /// encode every occurrence — strictly more calls than the memoizing builtin
    /// on the same nested-prefix rows — while producing the same counts.
    #[tokio::test]
    async fn mooncake_memo_is_disabled_without_a_deterministic_count_opt_in() {
        use aiperf_core::model::exchange::TokenizerResult;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct NoOptInTokenizer {
            inner: TiktokenTokenizer,
            calls: AtomicU64,
        }
        impl TextTokenizer for NoOptInTokenizer {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.encode(text)
            }
            fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
                self.inner.decode(token_ids)
            }
            fn bos_token_id(&self) -> Option<u32> {
                self.inner.bos_token_id()
            }
            fn eos_token_id(&self) -> Option<u32> {
                self.inner.eos_token_id()
            }
            fn name(&self) -> &str {
                self.inner.name()
            }
            // Deliberately not forwarded: this backend has not proven immutable,
            // deterministic counts, so the memo must refuse it.
        }

        // Four rows in one session, each recording the prefix before its own
        // assistant boundary: 1 + 3 + 5 + 7 = 16 authored texts, 7 distinct.
        let rows: Vec<Value> = (0..4)
            .map(|turn| {
                let mut messages = Vec::new();
                for index in 0..=turn {
                    messages.push(json!({"role": "user", "content": format!("user {index}")}));
                    if index < turn {
                        messages.push(
                            json!({"role": "assistant", "content": format!("assistant {index}")}),
                        );
                    }
                }
                json!({
                    "session_id": "s",
                    "timestamp": turn * 10,
                    "messages": messages,
                    "output_length": 2,
                })
            })
            .collect();

        let plain = TiktokenTokenizer::builtin();
        let memoized_dataset = try_build_mooncake_with_tokenizer(
            DatasetSource::Inline(Value::Array(rows.clone())),
            &plain,
        )
        .await
        .unwrap();

        let gated = NoOptInTokenizer {
            inner: TiktokenTokenizer::builtin(),
            calls: AtomicU64::new(0),
        };
        let gated_dataset =
            try_build_mooncake_with_tokenizer(DatasetSource::Inline(Value::Array(rows)), &gated)
                .await
                .unwrap();
        let gated_calls = gated.calls.load(Ordering::Relaxed);

        // The builtin opts in, so its 16 authored texts cost 7 encodes plus the
        // prompt work; the gated backend must encode every occurrence.
        assert!(
            gated_calls > 16,
            "the gated tokenizer encoded {gated_calls} texts; a memoizeable \
             backend would have collapsed the 16 occurrences to 7"
        );

        let counts = |dataset: &crate::dataset::Dataset| -> Vec<(Option<u64>, u64)> {
            dataset
                .conversations()
                .iter()
                .flat_map(|conversation| conversation.turns.iter())
                .map(|turn| (turn.input_tokens, turn.tool_tokens))
                .collect()
        };
        assert_eq!(counts(&gated_dataset), counts(&memoized_dataset));
    }

    /// Uncounted rows stay their own work item, and counted rows of one session
    /// share exactly one.
    #[test]
    fn mooncake_parallel_groups_keep_uncounted_rows_independent() {
        // One session whose rows alternate counted / uncounted. The counted
        // rows share one memo-bearing item; each uncounted row keeps its own.
        let interleaved = [(0, true), (0, false), (0, true), (0, false)];
        assert_eq!(
            mooncake_parallel_groups(&interleaved, true),
            vec![(true, vec![0, 2]), (false, vec![1]), (false, vec![3])]
        );

        // Distinct sessions never share a memo.
        let two_sessions = [(0, true), (1, true)];
        assert_eq!(
            mooncake_parallel_groups(&two_sessions, true),
            vec![(true, vec![0]), (true, vec![1])]
        );

        // Without the count opt-in nothing is grouped, which is the
        // one-work-item-per-row scheduling.
        let counted = [(0, true), (0, true), (0, true)];
        assert_eq!(
            mooncake_parallel_groups(&counted, false),
            vec![(false, vec![0]), (false, vec![1]), (false, vec![2])]
        );
        assert_eq!(
            mooncake_parallel_groups(&counted, true),
            vec![(true, vec![0, 1, 2])]
        );
    }

    /// The memo's retained bytes and entries are bounded, and a refused
    /// insertion changes no count.
    #[test]
    fn mooncake_memo_budget_refuses_past_saturation_without_changing_counts() {
        let tokenizer = TiktokenTokenizer::builtin();
        let text = "a text the saturated memo must still count";
        let expected = tokenizer.encode(text).unwrap().len() as u64;

        // Saturate the entry bound; the next admission must be refused.
        let budget = MooncakeMemoBudget::default();
        budget
            .entries
            .store(MAX_MOONCAKE_MEMO_ENTRIES, Ordering::Relaxed);
        let mut cache = Some(MooncakeTokenCache::new(&budget));
        assert_eq!(
            cached_token_count(text, &tokenizer, &mut cache).unwrap(),
            expected
        );
        assert!(
            cache.as_ref().unwrap().counts.is_empty(),
            "a refused insertion must retain nothing"
        );
        // It stays refused and keeps answering correctly.
        assert_eq!(
            cached_token_count(text, &tokenizer, &mut cache).unwrap(),
            expected
        );
        assert!(cache.as_ref().unwrap().counts.is_empty());
    }

    /// Admission counts the retained key plus its count, and a refusal releases
    /// both reservations.
    #[test]
    fn mooncake_memo_budget_counts_entries_and_retained_bytes() {
        let budget = MooncakeMemoBudget::default();
        assert!(budget.admit(0));
        assert_eq!(budget.entries.load(Ordering::Relaxed), 1);
        assert_eq!(
            budget.retained_bytes.load(Ordering::Relaxed),
            std::mem::size_of::<u64>()
        );

        // A key that cannot fit the remaining byte budget is refused, and the
        // entry it reserved is released with it.
        assert!(!budget.admit(MAX_MOONCAKE_MEMO_BYTES));
        assert_eq!(budget.entries.load(Ordering::Relaxed), 1);
        assert_eq!(
            budget.retained_bytes.load(Ordering::Relaxed),
            std::mem::size_of::<u64>()
        );

        // A key that fits is admitted and its bytes are retained.
        assert!(budget.admit(1024));
        assert_eq!(budget.entries.load(Ordering::Relaxed), 2);
        assert_eq!(
            budget.retained_bytes.load(Ordering::Relaxed),
            2 * std::mem::size_of::<u64>() + 1024
        );
    }

    #[tokio::test]
    async fn mooncake_live_session_preserves_turn_metadata_and_first_authored_history() {
        let wire: &'static [u8] = br#"{"session_id":"s","assistant_responses":"live","timestamp":1000.0,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"recorded answer"},{"role":"user","content":"next"}],"tools":[{"type":"function","function":{"name":"get"}}],"output_length":5,"extra":{"temperature":0.1}}
{"session_id":"s","assistant_responses":"live","delay":50.0,"messages":[{"role":"user","content":"followup"}],"output_length":3}
"#;
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(wire)),
        )
        .await;
        let conversation = &dataset.conversations()[0];
        assert_eq!(
            conversation.context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses)
        );
        assert_eq!(conversation.turns.len(), 2);

        let raw_wire = |handle| match dataset.segments().required_node(handle).unwrap().metadata {
            aiperf_core::segment_store::ContentMetadata::Raw => dataset
                .segments()
                .shared(dataset.segments().view(handle).unwrap())
                .unwrap(),
            other => panic!("expected raw payload, got {other:?}"),
        };
        let first = &conversation.turns[0];
        assert_eq!(first.timestamp_ms, Some(1000.0));
        assert_eq!(first.max_tokens, Some(5));
        let first_messages = String::from_utf8(raw_wire(first.raw_messages.unwrap()).to_vec())
            .expect("messages are utf8");
        assert!(
            first_messages.contains("recorded answer"),
            "the first authored turn keeps its full history, including recorded assistant messages: {first_messages}"
        );
        let tools =
            String::from_utf8(raw_wire(first.tools.unwrap()).to_vec()).expect("tools are utf8");
        assert!(tools.contains("get"), "tools stay attached: {tools}");
        let extra =
            String::from_utf8(raw_wire(first.extra_body.unwrap()).to_vec()).expect("extra is utf8");
        assert!(extra.contains("temperature"), "extra is preserved: {extra}");

        let second = &conversation.turns[1];
        assert_eq!(second.delay_ms, Some(50.0));
        assert_eq!(second.max_tokens, Some(3));
        let second_messages = String::from_utf8(raw_wire(second.raw_messages.unwrap()).to_vec())
            .expect("messages are utf8");
        assert!(second_messages.contains("followup"));
        assert!(
            !second_messages.contains("recorded answer"),
            "later delta rows carry only their new messages: {second_messages}"
        );
    }

    /// `--inter-turn-delay-cap-seconds` clamps every recorded delay,
    /// including delays in the verbatim-payload branch, matching the Python
    /// oracle's `DelayCapTracker.clamp` at `30e1005d6`.
    #[tokio::test]
    async fn mooncake_inter_turn_delay_cap_clamps_recorded_delays() {
        let wire: &'static [u8] =
            br#"{"session_id":"s","messages":[{"role":"user","content":"hi"}],"output_length":2}
{"session_id":"s","delay":5000.0,"messages":[{"role":"user","content":"next"}],"output_length":3}
{"session_id":"s","delay":250.0,"messages":[{"role":"user","content":"last"}],"output_length":4}
"#;
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose
            .format_options
            .insert("inter_turn_delay_cap_seconds".into(), json!(1.5));
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &LoadConfig::new(DatasetSource::Bytes(Bytes::copy_from_slice(wire))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[0].delay_ms, None);
        assert_eq!(turns[1].delay_ms, Some(1500.0), "5000 ms clamps to the cap");
        assert_eq!(
            turns[2].delay_ms,
            Some(250.0),
            "below the cap passes through"
        );

        // Without the option the recorded delays replay untouched.
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &LoadConfig::new(DatasetSource::Bytes(Bytes::copy_from_slice(wire))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[1].delay_ms, Some(5000.0));
        assert_eq!(turns[2].delay_ms, Some(250.0));
    }

    /// The tracker itself, against the oracle's `DelayCapTracker` semantics:
    /// pass-through, clamp, negative pass-through,
    /// non-finite scrub, and the counters that drive the summaries.
    #[test]
    fn delay_cap_tracker_matches_the_oracle_surface() {
        // No cap: everything passes through; only absurd delays count.
        let mut tracker = DelayCapTracker::new(None);
        assert_eq!(tracker.clamp(None), None);
        assert_eq!(tracker.clamp(Some(250.0)), Some(250.0));
        assert_eq!(
            tracker.clamp(Some(-5.0)),
            Some(-5.0),
            "negatives pass through"
        );
        assert_eq!(tracker.clamp(Some(120_000.0)), Some(120_000.0));
        assert_eq!(
            tracker.clamp(Some(f64::NAN)),
            None,
            "non-finite scrubs to absent"
        );
        assert_eq!(tracker.clamp(Some(f64::INFINITY)), None);
        assert_eq!(tracker.capped_count, 0);
        assert_eq!(tracker.uncapped_huge_count, 1);
        assert_eq!(tracker.non_finite_count, 2);
        assert_eq!(tracker.max_observed_ms, 120_000.0);

        // With a cap: strictly-over-cap clamps and counts; equal stays; a
        // huge delay counts as capped, not uncapped-huge.
        let mut tracker = DelayCapTracker::new(Some(1500.0));
        assert_eq!(
            tracker.clamp(Some(1500.0)),
            Some(1500.0),
            "at the cap stays"
        );
        assert_eq!(tracker.clamp(Some(5000.0)), Some(1500.0));
        assert_eq!(tracker.clamp(Some(120_000.0)), Some(1500.0));
        assert_eq!(tracker.clamp(Some(-1.0)), Some(-1.0));
        assert_eq!(tracker.capped_count, 2);
        assert_eq!(tracker.max_observed_ms, 120_000.0);
        assert_eq!(tracker.uncapped_huge_count, 0);
        // Both summaries render without panicking.
        tracker.log_summary();
        DelayCapTracker::new(None).log_summary();
    }

    #[test]
    fn delay_summary_numbers_render_like_cpython() {
        assert_eq!(comma_grouped(0), "0");
        assert_eq!(comma_grouped(12), "12");
        assert_eq!(comma_grouped(1234), "1,234");
        assert_eq!(comma_grouped(1234567), "1,234,567");
        assert_eq!(comma_grouped_f1(2000.0), "2,000.0");
        assert_eq!(comma_grouped_f1(60_000.0), "60,000.0");
    }

    #[tokio::test]
    async fn mooncake_preserves_raw_payload_and_message_mode_and_hash_prefixes() {
        let payload_wire =
            b"{\"session_id\":\"raw\",\"payload\":{ \"prompt\" : \"x\", \"max_tokens\":2 }}\n";
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Bytes(Bytes::copy_from_slice(payload_wire)),
        )
        .await;
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("raw")).unwrap();
        session.advance_to(0).unwrap();
        let request = EndpointRequestMaterializer
            .materialize(
                &session,
                &ChatEndpoint,
                &ModelEndpoint {
                    primary_model_name: "m".into(),
                    endpoint: EndpointConfig::default(),
                },
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        assert_eq!(
            request.body.to_wire().unwrap(),
            b"{ \"prompt\" : \"x\", \"max_tokens\":2 }"[..]
        );

        let synthetic = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"session_id":"a","input_length":1023,"hash_ids":[1,2],"output_length":2},
                {"session_id":"b","input_length":1024,"hash_ids":[1,3],"output_length":2}
            ])),
        )
        .await;
        let first = synthetic.conversations()[0].turns[0].content[0].handles[0];
        let second = synthetic.conversations()[1].turns[0].content[0].handles[0];
        assert_ne!(
            synthetic.segments().canonical_id(first).unwrap(),
            synthetic.segments().canonical_id(second).unwrap()
        );
        let first_turn = &synthetic.conversations()[0].turns[0];
        assert_eq!(first_turn.input_tokens, Some(1023));
        assert_eq!(
            trace_hashes(&synthetic, first_turn.trace_hash_ids.unwrap()),
            (vec![1, 2], 512)
        );
    }

    #[tokio::test]
    async fn mooncake_can_store_hash_identity_without_generated_prompt_material() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.trace_prompt_storage =
            Arc::new(crate::dataset::loaders::compose::HashIdentityTracePromptStorage);
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"input_length":128,"hash_ids":[11],"output_length":4}
                ]))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(128));
        assert!(turn.content.is_empty());
        assert_eq!(
            trace_hashes(&dataset, turn.trace_hash_ids.unwrap()),
            (vec![11], 512)
        );
    }

    #[tokio::test]
    async fn mooncake_undershot_hash_prefix_pads_the_tail() {
        // Oracle behavior: a mooncake
        // row whose hashed prefix undershoots input_length pads the
        // un-hashed tail with sampled tokens instead of failing the run.
        // 1 hash id at the default 512 block size covers 512 tokens; the
        // remaining 88 are padded.
        let dataset = build(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"input_length":600,"hash_ids":[11],"output_length":4}
            ])),
        )
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(600));
    }

    #[tokio::test]
    async fn mooncake_incompatible_hash_geometry_names_the_row_origin() {
        // Composer-phase prompt-generation failures carry the
        // row's source coordinate, like the load-time
        // `{origin}: invalid mooncake row` errors. input_length 4 with two
        // 512-token hash blocks implies a zero/negative final block, which
        // stays an error after the tail padding.
        let error = try_build_with_context_mode(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
            DatasetSource::Inline(json!([
                {"input_length":4,"hash_ids":[11,12],"output_length":4}
            ])),
            None,
        )
        .await
        .expect_err("incompatible hash geometry must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "inline record 0: input length 4, 2 hash ids, and block size 512 are incompatible"
            ),
            "the failure must name the row origin verbatim: {message}"
        );
        // The oracle's valid-range clause
        // survives the row-origin wrapping; 4 - (2 - 1) * 512 == -508.
        assert!(
            message.contains(
                "the final hash block size -508 must be greater than 0 and less than or equal to 512"
            ),
            "the failure must carry the oracle's valid-range clause: {message}"
        );
    }

    #[tokio::test]
    async fn mooncake_synthesis_preserves_lax_timestamps_before_scaling() {
        // Actual pinned composer witnesses: strings -> [[500], [1500]],
        // booleans -> [[0], [0]] under speedup_ratio=2 (integer truncation).
        for (authored, expected) in [
            ([json!("1000"), json!("3000")], [500.0, 1500.0]),
            ([json!(false), json!(true)], [0.0, 0.0]),
        ] {
            let mut registry = LoaderRegistry::new();
            registry
                .register(DatasetFormatRegistration::new(
                    Arc::new(MooncakeTraceDatasetLoader),
                    Arc::new(MooncakeTraceComposer),
                ))
                .unwrap();
            let load = LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"a", "timestamp":authored[0], "text_input":"hello", "output_length":1},
                {"session_id":"b", "timestamp":authored[1], "text_input":"world", "output_length":1}
            ])));
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
            compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
                speedup_ratio: 2.0,
                ..crate::dataset::synthesis::TraceSynthesisConfig::default()
            });
            let dataset = registry
                .build_dataset(
                    Some("mooncake_trace"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let actual = dataset
                .conversations()
                .iter()
                .map(|conversation| conversation.turns[0].timestamp_ms)
                .collect::<Vec<_>>();
            assert_eq!(actual, expected.map(Some), "authored={authored:?}");
        }
    }

    #[tokio::test]
    async fn mooncake_registry_synthesis_preserves_lax_token_counts() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            output_len_multiplier: 2.0,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });
        let load = LoadConfig::new(DatasetSource::Inline(json!([{
            "input_length": "256",
            "output_length": "32",
            "hash_ids": []
        }])));
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("production typed decode retains numeric strings before synthesis");
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(256));
        assert_eq!(turn.max_tokens, Some(64));

        let malformed = LoadConfig::new(DatasetSource::Inline(json!([{
            "input_length": "not-a-number",
            "output_length": "32"
        }])));
        let error = registry
            .build_dataset(
                Some("mooncake_trace"),
                &malformed,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("production typed decode rejects malformed input before synthesis");
        assert!(error.to_string().contains("integer"), "{error}");
    }

    #[tokio::test]
    async fn mooncake_registry_synthesis_validates_composer_supplied_raw_rows() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawMooncakeRowLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            output_len_multiplier: 2.0,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });
        let load = LoadConfig::new(DatasetSource::Inline(json!([{
            "input_length": "256",
            "output_length": "32",
            "hash_ids": ["1"]
        }])));
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("raw numeric strings survive validation and staged reconstruction");
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(256));
        assert_eq!(turn.max_tokens, Some(64));

        for value in [
            json!({"text_input":"x","hash_ids":[],"output_length":4}),
            json!({"messages":[{"role":"user","content":"x"}],"hash_ids":[],"output_length":4}),
            json!({"payload":{"prompt":"x"},"hash_ids":[],"output_length":4}),
        ] {
            let load = LoadConfig::new(DatasetSource::Inline(json!([value])));
            let error = registry
                .build_dataset(
                    Some("mooncake_trace"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect_err("hash presence is refused before synthesis can erase it");
            assert!(
                error
                    .to_string()
                    .contains("hash_ids require input_length mode"),
                "{error}"
            );
        }

        let nullable_input_modes = LoadConfig::new(DatasetSource::Inline(json!([
            {"input_length":null,"text_input":"x","output_length":4},
            {"input_length":null,"messages":[{"role":"user","content":"x"}],"output_length":4},
            {"input_length":null,"payload":{"prompt":"x"},"output_length":4}
        ])));
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &nullable_input_modes,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("null input_length stays absent in every non-hash input mode");
        assert_eq!(dataset.conversations().len(), 3);
        assert!(
            dataset
                .conversations()
                .iter()
                .all(|conversation| conversation.turns[0].max_tokens == Some(8))
        );
    }

    #[tokio::test]
    async fn mooncake_applies_native_prefix_time_and_length_synthesis() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"a","timestamp":100.0,"input_length":10,"hash_ids":[1,2],"output_length":2},
            {"session_id":"b","timestamp":201.0,"input_length":10,"hash_ids":[1,3],"output_length":3}
        ])));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("block_size".into(), Value::from(4));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            speedup_ratio: 2.0,
            prefix_len_multiplier: 2.0,
            prompt_len_multiplier: 1.5,
            output_len_multiplier: 1.5,
            block_size: 4,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        assert_eq!(dataset.conversations().len(), 2);
        let first = &dataset.conversations()[0].turns[0];
        let second = &dataset.conversations()[1].turns[0];
        assert_eq!(first.input_tokens, Some(17));
        assert_eq!(second.input_tokens, Some(17));
        assert_eq!(first.timestamp_ms, Some(50.0));
        assert_eq!(second.timestamp_ms, Some(100.0));
        assert_eq!(first.max_tokens, Some(3));
        assert_eq!(second.max_tokens, Some(4));
        assert_eq!(trace_hashes(&dataset, first.trace_hash_ids.unwrap()).1, 4);
    }

    /// A trace whose shared prefix overshoots its authored `input_length` by
    /// less than one block is a final partial block: the oracle clamps and
    /// loads it, so the loader must not refuse the whole dataset.
    #[tokio::test]
    async fn mooncake_synthesis_clamps_a_partial_final_prefix_block() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"a","timestamp":0.0,"input_length":1000,"hash_ids":[1,2],"output_length":2},
            {"session_id":"b","timestamp":1000.0,"input_length":1000,"hash_ids":[1,2],"output_length":2}
        ])));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("block_size".into(), Value::from(512));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            speedup_ratio: 2.0,
            block_size: 512,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        assert_eq!(dataset.conversations().len(), 2);
        let first = &dataset.conversations()[0].turns[0];
        let second = &dataset.conversations()[1].turns[0];
        // 2 shared blocks = 1024 tokens against a 1000-token trace: clamped,
        // with no unique prompt remainder to synthesize.
        assert_eq!(first.input_tokens, Some(1000));
        assert_eq!(second.input_tokens, Some(1000));
        assert_eq!(first.timestamp_ms, Some(0.0));
        assert_eq!(second.timestamp_ms, Some(500.0));
        let (hash_ids, block_size) = trace_hashes(&dataset, first.trace_hash_ids.unwrap());
        assert_eq!(hash_ids, vec![1, 2]);
        assert_eq!(block_size, 512);
    }

    /// The clamp is bounded: an overshoot of a whole block or more still means
    /// the trace claims fewer tokens than its complete shared-prefix blocks.
    #[tokio::test]
    async fn mooncake_synthesis_refuses_a_full_block_prefix_overshoot() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MooncakeTraceDatasetLoader),
                Arc::new(MooncakeTraceComposer),
            ))
            .unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"a","timestamp":0.0,"input_length":512,"hash_ids":[1,2],"output_length":2},
            {"session_id":"b","timestamp":1000.0,"input_length":512,"hash_ids":[1,2],"output_length":2}
        ])));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("block_size".into(), Value::from(512));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            speedup_ratio: 2.0,
            block_size: 512,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });

        let error = match registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
        {
            Ok(_) => panic!("a full-block prefix overshoot must fail closed"),
            Err(error) => error,
        };

        assert!(
            error
                .to_string()
                .contains("trace has fewer tokens than its shared prefix blocks"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn bailian_groups_parent_chain_and_sorts_turns() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([
                {"chat_id":2,"parent_chat_id":1,"timestamp":2.0,"input_length":4,"output_length":2,"turn":2,"hash_ids":[4]},
                {"chat_id":1,"parent_chat_id":-1,"timestamp":1.0,"input_length":4,"output_length":2,"turn":1,"hash_ids":[3]}
            ])),
        )
        .await;
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].session_id.as_str(), "1");
        assert_eq!(
            dataset.conversations()[0].turns[0].timestamp_ms,
            Some(1000.0)
        );
    }

    #[tokio::test]
    async fn bailian_retains_session_across_filtered_ancestors() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([
            {"chat_id":104,"parent_chat_id":103,"timestamp":5,"input_length":48,"output_length":4,"turn":5},
            {"chat_id":103,"parent_chat_id":101,"timestamp":4,"input_length":48,"output_length":4,"turn":4},
            {"chat_id":101,"parent_chat_id":100,"timestamp":2,"input_length":96,"output_length":4,"turn":2},
            {"chat_id":102,"parent_chat_id":101,"timestamp":3,"input_length":48,"output_length":4,"turn":3},
            {"chat_id":100,"parent_chat_id":-1,"timestamp":1,"input_length":16,"output_length":4,"turn":1}
        ])));
        load.start_offset_ms = Some(1500.0);
        load.max_input_tokens = Some(64);
        let dataset = registry
            .build_dataset(
                Some("bailian_trace"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let [session] = dataset.conversations() else {
            panic!("the retained siblings must share one session");
        };
        assert_eq!(session.session_id.as_str(), "100");
        assert_eq!(session.turns.len(), 3);
        assert_eq!(session.turns[0].timestamp_ms, Some(3000.0));
        assert_eq!(session.turns[1].timestamp_ms, Some(4000.0));
        assert_eq!(session.turns[2].timestamp_ms, Some(5000.0));
    }

    fn bailian_fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/dataset_loaders")
            .join("bailian-format-contract")
            .join(name)
    }

    #[tokio::test]
    async fn bailian_format_contract_accepts_valid_fixture() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Path(bailian_fixture("valid.data")),
        )
        .await;
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].turns.len(), 2);
        let first = &dataset.conversations()[0].turns[0];
        assert_eq!(first.timestamp_ms, Some(1250.0));
        assert_eq!(first.input_tokens, Some(32));
        assert_eq!(first.max_tokens, Some(3));
        assert_eq!(
            trace_hashes(&dataset, first.trace_hash_ids.unwrap()),
            (vec![10, 11], 16)
        );
        let second = &dataset.conversations()[0].turns[1];
        assert_eq!(second.timestamp_ms, Some(2500.0));
        assert_eq!(second.input_tokens, Some(16));
        assert_eq!(second.max_tokens, Some(2));
    }

    /// The local JSONL loader decodes each line once into the typed channel, so
    /// a retained row carries no `Value` tree and no copy of its authored
    /// bytes. Reintroducing the `Value` path (the mutant) fails here: `value`
    /// would be the decoded object and `wire` its retained line.
    #[tokio::test]
    async fn bailian_jsonl_load_retains_typed_rows_without_value_or_wire() {
        let rows = BailianTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(bailian_fixture(
                "valid.data",
            ))))
            .await
            .expect("load bailian fixture");
        assert!(!rows.is_empty());
        for row in &rows {
            assert!(row.value.is_null(), "typed rows keep no Value tree");
            assert!(row.wire.is_none(), "typed rows keep no wire copy");
            assert!(
                matches!(row.typed, Some(TypedRowPayload::Bailian(_))),
                "every loaded row carries its typed payload"
            );
        }
    }

    /// A line that is not JSON at all keeps the JSONL reader's `invalid JSON`
    /// wording; a syntactically valid line that fails the typed decode reports
    /// `invalid Bailian row`.
    #[test]
    fn bailian_parse_slice_reports_syntax_errors_like_the_jsonl_reader() {
        let error = BailianRow::parse_slice(br#"{"chat_id": 1"#, &"Line 1")
            .expect_err("a truncated row must be refused");
        assert!(error.to_string().contains("invalid JSON"), "{error}");
        let error = BailianRow::parse_slice(
            br#"{"chat_id":1,"timestamp":1.0,"input_length":4}"#,
            &"Line 1",
        )
        .expect_err("a missing output_length must be refused");
        assert!(error.to_string().contains("invalid Bailian row"), "{error}");
    }

    /// A member the typed row does not read is still validated exactly as the
    /// whole-row `Value` decode validated it. A derived decode drops it through
    /// `IgnoredAny` and accepts the row; the reader rejected it at load.
    #[test]
    fn bailian_parse_slice_validates_dropped_members_like_the_value_reader() {
        let out_of_range =
            br#"{"chat_id":1,"timestamp":1.0,"input_length":10,"output_length":5,"meta":1e400}"#;
        assert!(serde_json::from_slice::<Value>(out_of_range).is_err());
        let error = BailianRow::parse_slice(out_of_range, &"Line 1")
            .expect_err("an out-of-range dropped member must reject");
        assert!(error.to_string().contains("number out of range"), "{error}");

        let deep = format!(
            r#"{{"chat_id":1,"timestamp":1.0,"input_length":10,"output_length":5,"meta":{}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        );
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        assert!(BailianRow::parse_slice(deep.as_bytes(), &"Line 1").is_err());
    }

    /// The row is rejected during the load, not accepted into the typed
    /// channel and left for a later phase.
    #[tokio::test]
    async fn bailian_jsonl_load_rejects_an_out_of_range_dropped_member() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("bailian.data");
        std::fs::write(
            &path,
            br#"{"chat_id":1,"timestamp":1.0,"input_length":10,"output_length":5,"meta":1e400}"#,
        )
        .unwrap();
        let error = BailianTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .expect_err("an out-of-range dropped member must reject at load");
        assert!(error.to_string().contains("number out of range"), "{error}");
    }

    #[tokio::test]
    async fn bailian_format_contract_rejects_malformed_fixture_before_composition() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(BailianTraceDatasetLoader),
                Arc::new(BailianTraceComposer),
            ))
            .unwrap();
        let error = registry
            .build_dataset(
                Some("bailian_trace"),
                &LoadConfig::new(DatasetSource::Path(bailian_fixture("malformed.data"))),
                &ComposeConfig::new("model", RngRoot::new(Some(9))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("malformed Bailian must fail during load");
        assert!(
            error.to_string().contains("invalid Bailian row"),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("output"),
            "error should identify the malformed field: {error}"
        );
    }

    #[tokio::test]
    async fn bailian_format_contract_rejects_empty_fixture_before_execution() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(BailianTraceDatasetLoader),
                Arc::new(BailianTraceComposer),
            ))
            .unwrap();
        let error = registry
            .build_dataset(
                Some("bailian_trace"),
                &LoadConfig::new(DatasetSource::Path(bailian_fixture("empty.data"))),
                &ComposeConfig::new("model", RngRoot::new(Some(9))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("an empty Bailian trace cannot execute");
        assert!(
            error.to_string().contains("Bailian trace contains no rows"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn trace_file_scope_hashes_bytes_and_falls_back_for_inline_or_unreadable_paths() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, b"abc").unwrap();
        let row = |origin| RawRow {
            source_scope: None,
            value: json!({}),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin,
        };
        assert_eq!(
            TraceScope::of_rows(&[row(RowOrigin::FileLine {
                path: std::sync::Arc::from(path.as_path()),
                line: 1
            })])
            .0,
            "ba7816bf8f01cfea"
        );
        assert_eq!(
            TraceScope::of_rows(&[row(RowOrigin::Inline { index: 0 })]).0,
            "dc937b59892604f5"
        );
        std::fs::remove_file(&path).unwrap();
        let expected =
            format!("{:x}", Sha256::digest(path.to_string_lossy().as_bytes()))[..16].to_owned();
        assert_eq!(
            TraceScope::of_rows(&[row(RowOrigin::FileLine {
                path: std::sync::Arc::from(path.as_path()),
                line: 1
            })])
            .0,
            expected
        );
    }

    #[tokio::test]
    async fn bailian_literal_extra_and_delay_are_honored_without_hash_synthesis() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([{
                "chat_id": 401, "timestamp": 1.0, "input_length": 0,
                "output_length": 1, "hash_ids": [7, 8, 9],
                "text_input": "literal trace input", "extra": {"temperature": 0.25}, "delay": 7.0
            }])),
        )
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.delay_ms, Some(7.0));
        assert_eq!(turn.timestamp_ms, Some(1000.0));
        assert_eq!(
            turn.input_tokens,
            Some(
                TiktokenTokenizer::builtin()
                    .encode("literal trace input")
                    .unwrap()
                    .len() as u64
            )
        );
        let extra = match dataset
            .segments()
            .required_node(turn.extra_body.unwrap())
            .unwrap()
            .metadata
        {
            aiperf_core::segment_store::ContentMetadata::Raw => serde_json::from_slice::<Value>(
                dataset
                    .segments()
                    .bytes(dataset.segments().view(turn.extra_body.unwrap()).unwrap())
                    .unwrap(),
            )
            .unwrap(),
            other => panic!("expected raw extra, got {other:?}"),
        };
        assert_eq!(extra, json!({"temperature":0.25}));
        assert!(
            !turn.content.is_empty(),
            "literal prompt must bypass incompatible hash geometry"
        );
    }

    #[tokio::test]
    async fn bailian_format_contract_preserves_parent_order_from_fixture() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Path(bailian_fixture("order.data")),
        )
        .await;
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].timestamp_ms, Some(1000.0));
        assert_eq!(turns[1].timestamp_ms, Some(3000.0));
    }

    #[test]
    fn bailian_can_load_accepts_defaulted_parent_and_turn_fields() {
        assert!(BailianTraceDatasetLoader.can_load(&DatasetProbe {
            value: Some(json!({
                "chat_id": 401,
                "timestamp": 1.0,
                "input_length": 4,
                "output_length": 2
            })),
            path: None,
        }));
    }

    #[tokio::test]
    async fn bailian_default_turn_is_one_for_omitted_turn_rows() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([
                {"chat_id":401,"timestamp":1.0,"input_length":16,"output_length":2,"turn":1},
                {"chat_id":402,"parent_chat_id":401,"timestamp":2.0,"input_length":16,"output_length":2}
            ])),
        )
        .await;
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].timestamp_ms, Some(1000.0));
        assert_eq!(turns[1].timestamp_ms, Some(2000.0));
    }

    #[tokio::test]
    async fn bailian_zero_lengths_remain_decodable_before_filtering() {
        let rows = BailianTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!([{
                "chat_id":403,
                "timestamp":1.0,
                "input_length":0,
                "output_length":0,
                "turn":1
            }]))))
            .await
            .expect("the oracle decodes a zero output before filtering and synthesis");
        assert_eq!(rows.len(), 1);
        let Some(TypedRowPayload::Bailian(typed)) = &rows[0].typed else {
            panic!("expected a typed bailian row, got {:?}", rows[0].typed);
        };
        assert_eq!(typed.input_length, 0);
        assert_eq!(typed.output_length, 0);
    }

    #[tokio::test]
    async fn bailian_zero_output_is_filtered_before_retained_turn_refusal() {
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([
            {"chat_id":403,"timestamp":1.0,"input_length":1,"output_length":0,"turn":1},
            {"chat_id":404,"timestamp":3.0,"input_length":1,"output_length":2,"turn":1}
        ])));
        load.start_offset_ms = Some(2_000.0);
        let rows = BailianTraceDatasetLoader
            .load(&load)
            .await
            .expect("an offset-filtered zero output never reaches Turn construction");
        assert_eq!(rows.len(), 1);
        let Some(TypedRowPayload::Bailian(typed)) = &rows[0].typed else {
            panic!("expected a typed bailian row, got {:?}", rows[0].typed);
        };
        assert_eq!(typed.chat_id, 404);
        assert_eq!(typed.output_length, 2);

        let error = try_build_with_context_mode(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([{
                "chat_id":403,"timestamp":1.0,"input_length":1,"output_length":0,"turn":1
            }])),
            None,
        )
        .await
        .expect_err("a retained zero output fails at the Turn boundary");
        assert!(
            error
                .to_string()
                .contains("output_length must be greater than zero"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn bailian_synthesis_raises_zero_output_before_turn_validation() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(BailianTraceDatasetLoader),
                Arc::new(BailianTraceComposer),
            ))
            .unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!([{
            "chat_id":403,"timestamp":1.0,"input_length":1,"output_length":0,"turn":1
        }])));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        compose.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
            output_len_multiplier: 2.0,
            ..crate::dataset::synthesis::TraceSynthesisConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("bailian_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("synthesis clamps the decoded zero to one before Turn construction");
        assert_eq!(dataset.conversations()[0].turns[0].max_tokens, Some(1));
    }

    /// A Bailian row records `input_length` as the full request size
    /// with history included, and its `hash_ids` name the prompt blocks that
    /// realize that history, so every row is already a complete description of
    /// its own request. Sessions resolve to `MessageArrayWithResponses`: each
    /// turn dispatches its own row's prompt instead of accumulating prior
    /// prompts and live responses in front of a prompt already sized to
    /// contain them.
    #[tokio::test]
    async fn bailian_sessions_resolve_message_array_with_responses() {
        let dataset = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([
                {"chat_id":1001,"parent_chat_id":-1,"timestamp":0.0,"input_length":60,"output_length":8,"turn":1,"hash_ids":[10,11,12,13]},
                {"chat_id":1002,"parent_chat_id":1001,"timestamp":1.0,"input_length":76,"output_length":8,"turn":2,"hash_ids":[10,11,12,20,21]},
                {"chat_id":1003,"parent_chat_id":1002,"timestamp":2.0,"input_length":92,"output_length":8,"turn":3,"hash_ids":[10,11,12,20,30,31]}
            ])),
        )
        .await;
        let conversation = &dataset.conversations()[0];
        assert_eq!(conversation.turns.len(), 3);
        assert_eq!(
            dataset.context_mode(conversation),
            ConversationContextMode::MessageArrayWithResponses,
            "bailian rows are self-contained: a follow-up's input_length \
             already counts the full history-included request"
        );
        // Every turn's composed prompt is sized by its own row alone.
        let input_tokens: Vec<_> = conversation
            .turns
            .iter()
            .map(|turn| turn.input_tokens)
            .collect();
        assert_eq!(input_tokens, vec![Some(60), Some(76), Some(92)]);
    }

    #[test]
    fn bailian_parallel_materialization_preserves_error_order() {
        use aiperf_core::model::exchange::{TokenizerError, TokenizerResult};
        struct RejectText;
        impl TextTokenizer for RejectText {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                Err(TokenizerError::Encode(text.into()))
            }
            fn decode(&self, _: &[u32]) -> TokenizerResult<String> {
                panic!("encode-only test")
            }
            fn bos_token_id(&self) -> Option<u32> {
                None
            }
            fn eos_token_id(&self) -> Option<u32> {
                None
            }
            fn name(&self) -> &str {
                "reject-text"
            }
        }
        let mut plans = (0..32)
            .map(|index| BailianTurnPlan {
                conversation: 0,
                turn: Turn::default(),
                trace_hash_ids: None,
                content: if index % 3 == 0 {
                    BailianContentPlan::None
                } else {
                    BailianContentPlan::Encode(format!("failure-{index}"))
                },
                extra: None,
            })
            .collect::<Vec<_>>();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let results = pool.install(|| materialize_bailian_batch(&mut plans, &RejectText));
        let errors = results
            .into_iter()
            .map(|(index, result)| (index, result.expect_err("each encode fails").to_string()))
            .collect::<Vec<_>>();
        assert_eq!(
            errors.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
            (0..32).filter(|index| index % 3 != 0).collect::<Vec<_>>()
        );
        for (index, error) in &errors {
            assert!(error.contains(&format!("failure-{index}")), "{error}");
        }
        assert_eq!(
            errors[0].0, 1,
            "the apply pass observes row 1's error first"
        );
    }

    #[test]
    fn bailian_parallel_materialization_matches_serial_bytes_tokens_and_order() {
        use crate::dataset::synthesis::prompt::{GeneratedPrompt, PendingTextPrompt};

        let tokenizer = TiktokenTokenizer::builtin();
        let make_plans = || {
            let config = ComposeConfig::new("model", RngRoot::new(Some(9)));
            let mut generator = config
                .prompt_generator
                .create(&tokenizer, config.rng_root)
                .unwrap();
            (0..40)
                .map(|index| BailianTurnPlan {
                    conversation: 0,
                    turn: Turn::default(),
                    trace_hash_ids: None,
                    content: match index % 4 {
                        0 => BailianContentPlan::None,
                        1 => BailianContentPlan::Encode(format!("literal {index}: café 世界")),
                        2 => BailianContentPlan::Decode(
                            generator
                                .plan_text_generation(60, &[index, 11, 12, 13], 16)
                                .unwrap()
                                .expect("hash-addressed work is deferred"),
                        ),
                        _ => BailianContentPlan::Ready(generator.generate(23, &[], 16).unwrap()),
                    },
                    extra: None,
                })
                .collect::<Vec<_>>()
        };
        let mut serial = make_plans();
        let mut parallel = make_plans();
        PendingTextPrompt::prepare_batch(parallel.iter().filter_map(|plan| match &plan.content {
            BailianContentPlan::Decode(pending) => Some(pending),
            _ => None,
        }))
        .unwrap();
        // Independent serial reference without Rayon dispatch.
        let expected = serial
            .iter_mut()
            .enumerate()
            .filter_map(|(index, plan)| {
                let generated = match std::mem::replace(&mut plan.content, BailianContentPlan::None)
                {
                    BailianContentPlan::None => return None,
                    BailianContentPlan::Encode(text) => GeneratedPrompt {
                        tokens: tokenizer.encode(&text).unwrap(),
                        text,
                    },
                    BailianContentPlan::Decode(pending) => pending.decode(&tokenizer).unwrap(),
                    BailianContentPlan::Ready(generated) => generated,
                };
                Some((index, generated.text, generated.tokens))
            })
            .collect::<Vec<_>>();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool
                .install(|| materialize_bailian_batch(&mut parallel, &tokenizer))
                .into_iter()
                .map(|(index, result)| {
                    let generated = result.unwrap();
                    (index, generated.text, generated.tokens)
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            parallel = make_plans();
        }
    }

    /// The prefix structure the self-contained mode relies on: identical
    /// `hash_ids` materialize identical block tokens, so a follow-up's prompt
    /// replays every full parent block the trace says it shares — all of them
    /// except the parent's last, partial block — before diverging into its new
    /// blocks. This is the property that keeps the trace's recorded
    /// prefix-cache structure intact when follow-ups dispatch alone.
    #[test]
    fn bailian_follow_up_prompt_replays_shared_parent_blocks() {
        let tokenizer = TiktokenTokenizer::builtin();
        let config = ComposeConfig::new("model", RngRoot::new(Some(9)));
        let mut generator = config
            .prompt_generator
            .create(&tokenizer, config.rng_root)
            .unwrap();
        // The composer runs one generator per pass; block memoization across
        // the two calls is what reproduces the parent's blocks in the child.
        let parent = generator.generate(60, &[10, 11, 12, 13], 16).unwrap();
        let child = generator.generate(76, &[10, 11, 12, 20, 21], 16).unwrap();
        assert_eq!(parent.tokens.len(), 60);
        assert_eq!(child.tokens.len(), 76);
        let shared = 3 * 16;
        assert_eq!(
            &child.tokens[..shared],
            &parent.tokens[..shared],
            "identical hash_ids must materialize identical block tokens"
        );
    }

    /// Oracle lax scalar coercion: the pydantic-2 lax forms the
    /// oracle's `BailianTrace` accepts — string integers, decimal strings,
    /// booleans, string list items — parse to the same row as the strict
    /// forms, so a trace authored with either spelling replays identically.
    /// The full string-grammar matrix lives in `pydantic_lax`'s tests.
    #[test]
    fn bailian_row_accepts_oracle_lax_scalar_forms() {
        let lax = BailianRow::parse(
            json!({
                "chat_id": "1001", "parent_chat_id": "-1", "timestamp": "1.5",
                "input_length": "16.0", "output_length": true, "turn": "2",
                "hash_ids": ["10", "11"]
            }),
            &"test",
        )
        .expect("oracle accepts these lax forms");
        assert_eq!(lax.chat_id, 1001);
        assert_eq!(lax.parent_chat_id, -1);
        assert_eq!(lax.timestamp, 1.5);
        assert_eq!(lax.input_length, 16);
        assert_eq!(lax.output_length, 1);
        assert_eq!(lax.turn, 2);
        assert_eq!(lax.hash_ids, [10, 11]);
    }

    /// The forms the oracle's model also rejects stay rejected: fractional
    /// integers, non-numeric strings, non-list `hash_ids`, and explicit nulls.
    #[test]
    fn bailian_row_rejects_oracle_rejected_scalar_forms() {
        let base = json!({
            "chat_id": 1001, "timestamp": 1.5, "input_length": 16, "output_length": 8,
        });
        for (field, value) in [
            ("chat_id", json!("1.5")),
            ("chat_id", json!(1.5)),
            ("timestamp", json!("abc")),
            ("timestamp", json!(null)),
            ("input_length", json!("16.5")),
            ("input_length", json!(16.5)),
            ("input_length", json!(-5)),
            ("output_length", json!("3.5")),
            ("hash_ids", json!("123")),
            ("hash_ids", json!(null)),
            ("hash_ids", json!(["1.5"])),
            ("turn", json!(null)),
            ("parent_chat_id", json!(null)),
        ] {
            let mut row = base.clone();
            row[field] = value.clone();
            assert!(
                BailianRow::parse(row, &"test").is_err(),
                "oracle rejects {field}={value}"
            );
        }
        // Non-finite timestamps keep the row-level guard even though the
        // oracle's parser accepts 'nan'/'inf' strings: fail closed. (JSON
        // itself carries no non-finite numbers — `json!(f64::INFINITY)`
        // degrades to null — so the string forms are the real coverage.)
        for value in [json!("nan"), json!("inf"), json!("-inf")] {
            let mut row = base.clone();
            row["timestamp"] = value.clone();
            assert!(
                BailianRow::parse(row, &"test").is_err(),
                "non-finite timestamp {value} is rejected"
            );
        }
    }

    /// The loader probe accepts the lax spelling: format auto-detection sees
    /// the same rows the oracle sees.
    #[test]
    fn bailian_can_load_accepts_lax_scalar_forms() {
        let probe = DatasetProbe {
            value: Some(json!({
                "chat_id": "1001", "timestamp": "0.0", "input_length": "60.0",
                "output_length": true,
            })),
            path: None,
        };
        assert!(BailianTraceDatasetLoader.can_load(&probe));
    }

    /// Load-to-compose equivalence: a session authored in lax forms produces
    /// the same turns as the strict spelling (same grouping, sizes, order).
    #[tokio::test]
    async fn bailian_lax_scalar_forms_compose_identical_turns() {
        let strict = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([
                {"chat_id":1001,"parent_chat_id":-1,"timestamp":0.0,"input_length":60,"output_length":8,"turn":1,"hash_ids":[10,11,12,13]},
                {"chat_id":1002,"parent_chat_id":1001,"timestamp":1.0,"input_length":76,"output_length":8,"turn":2,"hash_ids":[10,11,12,20,21]}
            ])),
        )
        .await;
        let lax = build(
            Arc::new(BailianTraceDatasetLoader),
            Arc::new(BailianTraceComposer),
            DatasetSource::Inline(json!([
                {"chat_id":"1001","parent_chat_id":"-1","timestamp":"0.0","input_length":"60.0","output_length":8,"turn":"1","hash_ids":["10","11","12","13"]},
                {"chat_id":"1002","parent_chat_id":"1001","timestamp":"1.0","input_length":"76.0","output_length":8,"turn":"2","hash_ids":["10","11","12","20","21"]}
            ])),
        )
        .await;
        let turn_sizes = |dataset: &crate::dataset::Dataset| {
            dataset.conversations()[0]
                .turns
                .iter()
                .map(|turn| (turn.input_tokens, turn.max_tokens))
                .collect::<Vec<_>>()
        };
        assert_eq!(turn_sizes(&strict), turn_sizes(&lax));
    }

    #[test]
    fn burst_gpt_can_load_detects_csv_header_not_json() {
        // Structural detection must key on the CSV header columns, never on
        // JSON-parsing the first line (the CSV header is not JSON). A canonical
        // BurstGPT header with extra columns is recognized; a JSONL file, a CSV
        // missing a required column, and a probe carrying no path are all
        // rejected.
        let directory = tempfile::tempdir().unwrap();
        let burst = directory.path().join("burst_gpt.csv");
        std::fs::write(
            &burst,
            "Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n0.0,ChatGPT,472,18,490,Conversation log\n",
        )
        .unwrap();
        let probe = DatasetProbe {
            value: None,
            path: Some(burst.clone()),
        };
        assert!(BurstGptTraceDatasetLoader.can_load(&probe));

        let missing_column = directory.path().join("partial.csv");
        std::fs::write(&missing_column, "Timestamp,Request tokens\n0.0,472\n").unwrap();
        assert!(!BurstGptTraceDatasetLoader.can_load(&DatasetProbe {
            value: None,
            path: Some(missing_column),
        }));

        let jsonl = directory.path().join("prompts.jsonl");
        std::fs::write(&jsonl, "{\"text\":\"hi\"}\n").unwrap();
        assert!(!BurstGptTraceDatasetLoader.can_load(&DatasetProbe {
            value: None,
            path: Some(jsonl),
        }));

        assert!(!BurstGptTraceDatasetLoader.can_load(&DatasetProbe {
            value: Some(json!({"timestamp": 1.0})),
            path: None,
        }));
    }

    #[tokio::test]
    async fn burst_gpt_parses_csv_skips_invalid_rows_and_converts_seconds() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens,Model\n1.5,4,3,gpt\nbad,row,data,gpt\n2.0,0,2,gpt\n",
        )
        .unwrap();
        let dataset = build(
            Arc::new(BurstGptTraceDatasetLoader),
            Arc::new(BurstGptTraceComposer),
            DatasetSource::Path(path),
        )
        .await;
        assert_eq!(dataset.conversations().len(), 1);
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.timestamp_ms, Some(1500.0));
        assert_eq!(turn.input_tokens, Some(4));
        assert_eq!(turn.max_tokens, Some(3));
        assert_eq!(
            dataset
                .segments()
                .required_node(turn.content[0].handles[0])
                .unwrap()
                .token_count(),
            Some(4)
        );
    }

    /// A trace load that filters rows by `max_isl` must say how many it
    /// dropped, matching the oracle's `_log_filtering_summary` info line.
    ///
    /// The counts already existed for the empty-result diagnostic; they were
    /// never surfaced when rows survived, so a user applying
    /// `--synthesis-max-isl` saw a smaller conversation count with no reason.
    #[test]
    fn burst_max_isl_skip_is_reported_when_rows_survive() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(burst_max_isl_skip_is_reported_when_rows_survive)
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        // Row 1 (4 tokens) is kept, row 2 (9 tokens) exceeds max_isl of 5.
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens\n1.5,4,3\n2.5,9,2\n",
        )
        .unwrap();
        let mut config = LoadConfig::new(DatasetSource::Path(path));
        config.max_input_tokens = Some(5);

        let (result, logs) = capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(BurstGptTraceDatasetLoader.load(&config))
        });
        let rows = result.expect("one row survives the max_isl filter");
        assert_eq!(rows.len(), 1, "the over-cap row must be dropped");
        assert!(
            logs.contains("Skipped 1 traces because input_length exceeded max_isl of 5"),
            "the dropped row must be reported; captured logs: {logs:?}"
        );
    }

    #[test]
    fn every_trace_summary_call_site_reports_window_then_input_skips() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(every_trace_summary_call_site_reports_window_then_input_skips)
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("summary.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens\n0,9,2\n1,9,2\n2,4,2\n3,9,2\n",
        )
        .unwrap();
        for loader in 0..4 {
            let source = match loader {
                0 => DatasetSource::Inline(json!([
                    {"timestamp":0,"input_length":9,"output_length":2},
                    {"timestamp":1000,"input_length":9,"output_length":2},
                    {"timestamp":2000,"input_length":4,"output_length":2},
                    {"timestamp":3000,"input_length":9,"output_length":2}
                ])),
                1 => DatasetSource::Inline(json!([
                    {"chat_id":1,"timestamp":0,"input_length":9,"output_length":2,"hash_ids":[1]},
                    {"chat_id":2,"timestamp":1,"input_length":9,"output_length":2,"hash_ids":[2]},
                    {"chat_id":3,"timestamp":2,"input_length":4,"output_length":2,"hash_ids":[3]},
                    {"chat_id":4,"timestamp":3,"input_length":9,"output_length":2,"hash_ids":[4]}
                ])),
                2 => DatasetSource::Path(path.clone()),
                _ => DatasetSource::Inline(Value::Array(
                    [9, 9, 4, 9]
                        .into_iter()
                        .enumerate()
                        .map(|(index, tokens)| {
                            json!({
                                "captureData": {
                                    "endpointInput": {
                                        "data": "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}",
                                        "encoding": "JSON"
                                    },
                                    "endpointOutput": {
                                        "data": format!("{{\"usage\":{{\"prompt_tokens\":{tokens}}}}}"),
                                        "encoding": "JSON"
                                    }
                                },
                                "eventMetadata": {
                                    "eventId": index.to_string(),
                                    "inferenceTime": format!("2026-04-29T00:00:0{index}Z")
                                }
                            })
                        })
                        .collect(),
                )),
            };
            for (start, end, cap, offsets, inputs, retained) in [
                (Some(1000.0), Some(2000.0), Some(5), 2, 1, 1),
                (Some(1000.0), None, Some(5), 1, 2, 1),
                (None, None, None, 0, 0, 4),
            ] {
                let mut config = LoadConfig::new(source.clone());
                config.start_offset_ms = start;
                config.end_offset_ms = end;
                config.max_input_tokens = cap;
                let (result, logs) = capture_logs(|| {
                    tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap()
                        .block_on(async {
                            match loader {
                                0 => MooncakeTraceDatasetLoader.load(&config).await,
                                1 => BailianTraceDatasetLoader.load(&config).await,
                                2 => BurstGptTraceDatasetLoader.load(&config).await,
                                _ => SageMakerDataCaptureDatasetLoader.load(&config).await,
                            }
                        })
                });
                assert_eq!(result.unwrap().len(), retained, "loader {loader}: {logs}");
                let summaries: Vec<_> = logs
                    .lines()
                    .filter(|line| line.contains("Skipped "))
                    .collect();
                if offsets == 0 {
                    assert!(summaries.is_empty(), "loader {loader}: {logs}");
                } else {
                    assert_eq!(summaries.len(), 2, "loader {loader}: {logs}");
                    let end = if end.is_some() { "2000" } else { "None" };
                    assert!(
                        summaries[0].contains(&format!(
                            "Skipped {offsets} traces because they were before the start offset of 1000 or after the end offset of {end}"
                        )),
                        "loader {loader}: {logs}"
                    );
                    assert!(
                        summaries[1].contains(&format!(
                            "Skipped {inputs} traces because input_length exceeded max_isl of 5"
                        )),
                        "loader {loader}: {logs}"
                    );
                }
            }
        }
    }

    /// Exercise each admitted trace composer's own emission site synchronously
    /// under a capture subscriber. Baseten's Parquet test covers its owner.
    fn compose_trace_cap_rows(
        composer: &dyn Composer,
        cap: Option<u32>,
    ) -> Result<Vec<Conversation>> {
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.max_output_tokens = cap;
        compose
            .format_options
            .insert("inter_turn_delay_cap_seconds".into(), json!(0.001));
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let rows = [40, 10, 20]
            .into_iter()
            .enumerate()
            .map(|(index, output)| {
                // Mooncake's untyped handoff consumes retained JSON bytes;
                // Bailian and Burst decode the equivalent Value. Supply both
                // representations rather than relying on a format-specific
                // typed payload another composer would reject.
                let value = json!({
                    "session_id": "cap-session",
                    "chat_id": index + 1,
                    "parent_chat_id": if index == 0 { -1 } else { index as i64 },
                    "turn": index + 1,
                    "timestamp": (index + 1) as f64,
                    "input_length": 4,
                    "output_length": output,
                    "hash_ids": [],
                    // The root has no inter-turn delay. Both continuation
                    // delays exceed the 1 ms cap, so ordering is non-vacuous
                    // without depending on how a first turn is scheduled.
                    "delay": if index == 0 { None } else { Some(5000.0) }
                });
                let wire = Bytes::from(serde_json::to_vec(&value)?);
                Ok(RawRow {
                    source_scope: None,
                    value,
                    wire: Some(wire),
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin: RowOrigin::Inline { index },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        composer.compose(
            rows,
            &compose,
            &TiktokenTokenizer::builtin(),
            &mut store,
            &mut programs,
            &mut session_ids,
        )
    }

    #[test]
    fn trace_max_osl_summaries_are_exact_and_precede_delay_summaries() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(trace_max_osl_summaries_are_exact_and_precede_delay_summaries)
            ),
            &[],
        ) {
            return;
        }
        for (name, composer) in [
            ("mooncake", &MooncakeTraceComposer as &dyn Composer),
            ("bailian", &BailianTraceComposer as &dyn Composer),
            ("burst", &BurstGptTraceComposer as &dyn Composer),
        ] {
            for cap in [Some(15), Some(40), None] {
                let (result, logs) = capture_logs(|| compose_trace_cap_rows(composer, cap));
                let conversations = result.unwrap_or_else(|error| panic!("{name}: {error}"));
                let limits: Vec<_> = conversations
                    .iter()
                    .flat_map(|conversation| conversation.turns.iter())
                    .map(|turn| turn.max_tokens)
                    .collect();
                let expected = if cap == Some(15) {
                    [Some(15), Some(10), Some(15)]
                } else {
                    [Some(40), Some(10), Some(20)]
                };
                assert_eq!(limits, expected, "{name}");
                let delays: Vec<_> = conversations
                    .iter()
                    .flat_map(|conversation| conversation.turns.iter())
                    .map(|turn| turn.delay_ms)
                    .collect();
                let delay_reports: Vec<_> = logs
                    .lines()
                    .filter(|line| line.contains("inter-turn delays exceeding"))
                    .collect();
                if name == "burst" {
                    // Burst's three-scalar decoder ignores the shared fixture's
                    // delay field; it has no recorded inter-turn delay path.
                    assert_eq!(delays, [None, None, None], "{name}");
                    assert!(delay_reports.is_empty(), "{name}: {logs}");
                } else {
                    assert_eq!(delays, [None, Some(1.0), Some(1.0)], "{name}");
                    assert_eq!(delay_reports.len(), 1, "{name}: {logs}");
                }
                let reports: Vec<_> = logs
                    .lines()
                    .filter(|line| line.contains("traces exceeded max_osl"))
                    .map(|line| {
                        line.split_once("INFO ")
                            .expect("cap summary is INFO")
                            .1
                            .trim()
                    })
                    .collect();
                if cap == Some(15) {
                    let expected = "2 traces exceeded max_osl of 15 and were capped to 15";
                    assert_eq!(reports, [expected], "{name}: {logs}");
                    if name != "burst" {
                        let cap_line = logs
                            .lines()
                            .position(|line| line.ends_with(expected))
                            .unwrap();
                        let delay_line = logs
                            .lines()
                            .position(|line| line.contains("inter-turn delays exceeding"))
                            .expect("fixture must exercise the delay summary too");
                        assert!(cap_line < delay_line, "{name}: {logs}");
                    }
                } else {
                    assert!(
                        reports.is_empty(),
                        "{name}: no changed row means no summary: {logs}"
                    );
                }
            }
        }
    }

    /// A row whose field count differs from the header follows the oracle's
    /// `csv.DictReader`: missing required cells skip a short row; surplus
    /// cells do not discard a long row's valid required cells.
    #[tokio::test]
    async fn burst_gpt_ragged_rows_follow_dictreader_instead_of_aborting() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ragged.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens\n\
             1.5,4,3\n\
             2.5,5\n\
             3.5,6,7,extra\n\
             4.5,8,9\n",
        )
        .unwrap();
        let rows = BurstGptTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .expect("a ragged row must not abort the whole CSV load");
        let parsed: Vec<(f64, u64, u32)> = rows
            .iter()
            .map(|row| match &row.typed {
                Some(TypedRowPayload::Burst(row)) => {
                    (row.timestamp, row.input_length, row.output_length)
                }
                other => panic!("expected a typed BurstGPT row, got {other:?}"),
            })
            .collect();
        assert_eq!(
            parsed,
            vec![(1.5, 4, 3), (3.5, 6, 7), (4.5, 8, 9)],
            "the short row is skipped and the long row keeps its required cells"
        );
    }

    /// The oracle reads these cells with Python `float()`/`int()`, which strip
    /// surrounding whitespace, so a CSV whose data cells are space-padded after
    /// the delimiter loads upstream. Rust's `str::parse` rejects the padding, so
    /// without a trim every such row was silently dropped and the run failed
    /// with only "scheduled phase contains no sampleable conversations".
    ///
    /// Without trimming, only the unpadded control row is retained.
    #[tokio::test]
    async fn burst_gpt_csv_accepts_whitespace_padded_numeric_cells() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("padded.csv");
        std::fs::write(
            &path,
            concat!(
                "Timestamp,Request tokens,Response tokens\n",
                " 0.5, 8, 16\n",
                " 1.0 , 4 , 3 \n",
                "2.0,7,5\n",
            ),
        )
        .unwrap();
        let rows = BurstGptTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .expect("space-padded cells must load, not be silently dropped");
        let parsed: Vec<(f64, u64, u32)> = rows
            .iter()
            .map(|row| match &row.typed {
                Some(TypedRowPayload::Burst(row)) => {
                    (row.timestamp, row.input_length, row.output_length)
                }
                other => panic!("expected a typed BurstGPT row, got {other:?}"),
            })
            .collect();
        assert_eq!(
            parsed,
            vec![(0.5, 8, 16), (1.0, 4, 3), (2.0, 7, 5)],
            "a padded cell parses like the oracle's int()/float(), not as a skipped row"
        );
    }

    #[tokio::test]
    async fn burst_gpt_padded_fractional_token_cells_are_still_skipped() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("fractional.csv");
        std::fs::write(
            &path,
            concat!(
                "Timestamp,Request tokens,Response tokens\n",
                "0.5, 8.0 ,16\n",
                "1.0,8, 16.0 \n",
                "2.0,7,5\n",
            ),
        )
        .unwrap();
        let rows = BurstGptTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "fractional token counts must not be coerced");
        let Some(TypedRowPayload::Burst(row)) = &rows[0].typed else {
            panic!("expected a typed BurstGPT row");
        };
        assert_eq!(
            (row.timestamp, row.input_length, row.output_length),
            (2.0, 7, 5)
        );
    }

    #[tokio::test]
    async fn burst_gpt_padded_required_headers_are_still_refused() {
        let directory = tempfile::tempdir().unwrap();
        for header in [
            " Timestamp ,Request tokens,Response tokens",
            "Timestamp, Request tokens ,Response tokens",
            "Timestamp,Request tokens, Response tokens ",
        ] {
            let path = directory.path().join("header.csv");
            std::fs::write(&path, format!("{header}\n0.5,8,16\n")).unwrap();
            assert!(!BurstGptTraceDatasetLoader.can_load(&DatasetProbe {
                value: None,
                path: Some(path.clone()),
            }));
            assert!(
                BurstGptTraceDatasetLoader
                    .load(&LoadConfig::new(DatasetSource::Path(path)))
                    .await
                    .is_err(),
                "required header names must remain exact: {header}"
            );
        }
    }

    /// The CSV reader passes retained rows to its paired composer through
    /// the typed channel, with no `Value` tree or retained wire copy.
    #[tokio::test]
    async fn burst_gpt_hands_csv_rows_to_the_composer_through_the_typed_channel() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens,Model\n1.5,4,3,gpt\nbad,row,data,gpt\n2.0,0,2,gpt\n",
        )
        .unwrap();
        let rows = BurstGptTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].value.is_null(), "typed rows keep no Value tree");
        assert!(rows[0].wire.is_none(), "typed rows keep no wire copy");
        let Some(TypedRowPayload::Burst(row)) = &rows[0].typed else {
            panic!("expected a typed BurstGPT row, got {:?}", rows[0].typed);
        };
        assert_eq!(
            row.as_ref(),
            &BurstRow {
                timestamp: 1.5,
                input_length: 4,
                output_length: 3,
            }
        );
    }

    /// Typed `BurstRow` composition matches decoding the explicit
    /// `{timestamp, input_length, output_length}` reference representation.
    #[tokio::test]
    async fn burst_gpt_typed_row_matches_the_reference_value_round_trip() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("burst.csv");
        std::fs::write(
            &path,
            "Timestamp,Request tokens,Response tokens\n1.5,4,3\n2.25,7,5\n",
        )
        .unwrap();
        let rows = BurstGptTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        for row in &rows {
            let Some(TypedRowPayload::Burst(typed)) = &row.typed else {
                panic!("expected a typed BurstGPT row, got {:?}", row.typed);
            };
            let row_value = serde_json::json!({
                "timestamp": typed.timestamp,
                "input_length": typed.input_length,
                "output_length": typed.output_length,
            });
            let json_decoded: BurstRow = serde_json::from_value(row_value).unwrap();
            assert_eq!(&json_decoded, typed.as_ref());
        }
    }

    #[tokio::test]
    async fn sagemaker_decodes_base64_zero_aligns_and_keeps_messages() {
        let request = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":9}"#;
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let source = DatasetSource::Inline(json!([{
            "captureData": {
                "endpointInput": {"data": STANDARD.encode(request), "encoding":"BASE64"},
                "endpointOutput": {"data": response, "encoding":"JSON"}
            },
            "eventMetadata": {"eventId":"e", "inferenceTime":"2026-04-29T00:03:18Z"}
        }]));
        let dataset = build(
            Arc::new(SageMakerDataCaptureDatasetLoader),
            Arc::new(SageMakerDataCaptureComposer),
            source,
        )
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.timestamp_ms, Some(0.0));
        assert_eq!(turn.input_tokens, Some(4));
        assert_eq!(turn.max_tokens, Some(9));
        assert!(turn.raw_messages.is_some());
    }

    /// The loader passes the three scalar values the composer needs through
    /// the typed channel, without building a per-row `Value` lookup map.
    #[tokio::test]
    async fn sagemaker_load_leaves_no_per_row_value_tree() {
        let request = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":9}"#;
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let source = DatasetSource::Inline(json!([{
            "captureData": {
                "endpointInput": {"data": request, "encoding":"JSON"},
                "endpointOutput": {"data": response, "encoding":"JSON"}
            },
            "eventMetadata": {"eventId":"e", "inferenceTime":"2026-04-29T00:03:18Z"}
        }]));
        let rows = SageMakerDataCaptureDatasetLoader
            .load(&LoadConfig::new(source))
            .await
            .expect("load");
        assert_eq!(rows.len(), 1);
        assert!(
            rows[0].value.is_null(),
            "a typed sagemaker row must not also retain a Value tree: {:?}",
            rows[0].value
        );
        let Some(TypedRowPayload::SageMaker(typed)) = &rows[0].typed else {
            panic!("sagemaker row must carry its typed payload");
        };
        assert_eq!(typed.timestamp_ms, 0.0);
        assert_eq!(typed.input_length, Some(4));
        assert_eq!(typed.output_length, Some(9));
    }

    /// The typed handoff must compose exactly what the `Value` map did: two
    /// captures zero-align to the earliest timestamp and keep their own
    /// input/output lengths. This pins the output across the loader change.
    #[tokio::test]
    async fn sagemaker_typed_handoff_preserves_zero_alignment_and_lengths() {
        let capture = |id: &str, time: &str, max_tokens: u64, prompt_tokens: u64| {
            json!({
                "captureData": {
                    "endpointInput": {
                        "data": format!(
                            r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":{max_tokens}}}"#
                        ),
                        "encoding": "JSON",
                    },
                    "endpointOutput": {
                        "data": format!(r#"{{"usage":{{"prompt_tokens":{prompt_tokens}}}}}"#),
                        "encoding": "JSON",
                    },
                },
                "eventMetadata": {"eventId": id, "inferenceTime": time},
            })
        };
        let source = DatasetSource::Inline(json!([
            capture("a", "2026-04-29T00:03:18Z", 9, 4),
            capture("b", "2026-04-29T00:03:19Z", 12, 7),
        ]));
        let dataset = build(
            Arc::new(SageMakerDataCaptureDatasetLoader),
            Arc::new(SageMakerDataCaptureComposer),
            source,
        )
        .await;
        let turns: Vec<_> = dataset
            .conversations()
            .iter()
            .map(|conversation| &conversation.turns[0])
            .collect();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].timestamp_ms, Some(0.0));
        assert_eq!(turns[1].timestamp_ms, Some(1_000.0));
        assert_eq!(turns[0].input_tokens, Some(4));
        assert_eq!(turns[1].input_tokens, Some(7));
        assert_eq!(turns[0].max_tokens, Some(9));
        assert_eq!(turns[1].max_tokens, Some(12));
    }

    /// A capture that recorded its prompt token count and carries no tool
    /// definitions must not decode the request body at all, and the interned
    /// messages segment must be the authored bytes rather than a copy of them.
    #[tokio::test]
    async fn sagemaker_composer_reads_a_recorded_capture_without_decoding_the_body() {
        let messages = r#"[{"role":"user","content":"hello there"}]"#;
        let request = format!(r#"{{"messages":{messages},"max_tokens":9}}"#);
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let source = DatasetSource::Inline(json!([{
            "captureData": {
                "endpointInput": {"data": request, "encoding":"JSON"},
                "endpointOutput": {"data": response, "encoding":"JSON"}
            },
            "eventMetadata": {"eventId":"e", "inferenceTime":"2026-04-29T00:03:18Z"}
        }]));
        let dataset = build(
            Arc::new(SageMakerDataCaptureDatasetLoader),
            Arc::new(SageMakerDataCaptureComposer),
            source,
        )
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(
            turn.input_tokens,
            Some(4),
            "the recorded count is used as-is"
        );
        assert_eq!(
            turn.tool_tokens, 0,
            "no tool definitions means no tool cost"
        );
        let handle = turn.raw_messages.expect("messages are interned");
        let node = dataset.segments().required_node(handle).unwrap();
        let view = node.bytes.expect("messages segment retains its bytes");
        assert_eq!(
            dataset.segments().bytes(view).unwrap(),
            messages.as_bytes(),
            "the interned messages are the authored slice"
        );
    }

    /// The tool-token path still runs when the capture carries tool
    /// definitions, which is the shape the recorded-count shortcut must not
    /// swallow.
    #[tokio::test]
    async fn sagemaker_composer_counts_tool_tokens_when_the_capture_has_tools() {
        let request = r#"{"messages":[{"role":"user","content":"hello"}],
            "tools":[{"type":"function","function":{"name":"lookup","description":"look something up","parameters":{"type":"object","properties":{}}}}],
            "max_tokens":9}"#;
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let source = DatasetSource::Inline(json!([{
            "captureData": {
                "endpointInput": {"data": request, "encoding":"JSON"},
                "endpointOutput": {"data": response, "encoding":"JSON"}
            },
            "eventMetadata": {"eventId":"e", "inferenceTime":"2026-04-29T00:03:18Z"}
        }]));
        let dataset = build(
            Arc::new(SageMakerDataCaptureDatasetLoader),
            Arc::new(SageMakerDataCaptureComposer),
            source,
        )
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(4));
        assert!(
            turn.tool_tokens > 0,
            "a capture carrying tools must still price them, got {}",
            turn.tool_tokens
        );
        assert!(turn.tools.is_some(), "the tool definitions are interned");
    }

    /// An admitted capture carrying a generic top-level `token_ids` field
    /// keeps it as validated-but-unpriced context: with no recorded usage,
    /// the composed ledger prices the flat prompt text alone, matching the
    /// Value walk. A paired capture differing only by the field must compose
    /// the identical ledger, and the ID-list length must never leak in.
    #[tokio::test]
    async fn sagemaker_admitted_capture_with_generic_token_ids_composes_the_value_walk_ledger() {
        let capture = |request: String| {
            json!({
                "captureData": {
                    "endpointInput": {"data": request, "encoding": "JSON"},
                    "endpointOutput": {
                        "data": "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}",
                        "encoding": "JSON"
                    }
                },
                "eventMetadata": {"eventId": "e", "inferenceTime": "2026-04-29T00:03:18Z"}
            })
        };
        let expected = {
            use aiperf_core::model::exchange::TextTokenizer;
            TiktokenTokenizer::builtin().count("hello").unwrap() as u64
        };
        // `[{}]` carries no `role`/`type` item, so the item walk declines it
        // and the changed flat fallback (prompt priced, generic token_ids
        // skipped) is the path that prices this request.
        for request in [
            r#"{"messages":[{}],"prompt":"hello","token_ids":[1,2,3],"max_tokens":9}"#,
            r#"{"messages":[{}],"prompt":"hello","max_tokens":9}"#,
        ] {
            let dataset = build(
                Arc::new(SageMakerDataCaptureDatasetLoader),
                Arc::new(SageMakerDataCaptureComposer),
                DatasetSource::Inline(json!([capture(request.to_owned())])),
            )
            .await;
            let turn = &dataset.conversations()[0].turns[0];
            assert_eq!(
                turn.input_tokens,
                Some(expected),
                "the admitted ledger prices the flat prompt text only: {request}"
            );
            assert_ne!(
                turn.input_tokens,
                Some(3),
                "the generic token_ids field must not leak into the ledger: {request}"
            );
        }
    }

    /// The borrowed token-ledger read must reproduce the `Value` walk exactly,
    /// and must keep the same acceptance rules. `Turn` is serialized, so a
    /// divergence in any ledger is a content defect even when the request bytes
    /// are unchanged.
    #[test]
    fn sagemaker_raw_token_inputs_match_the_value_walk() {
        let accepted = [
            r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":9}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"b"}]}]}"#,
            r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}]}"#,
            r#"{"messages":[{"type":"function_call","name":"f","arguments":"{\"a\":1}"},{"type":"function_call_output","output":"ok"}]}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"n","description":"d","parameters":{"b":1,"a":2}}}]}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"n","description":"d","parameters":{"a":1}}]}"#,
            r#"{"prompt":"p"}"#,
            r#"{"prompt":["a","b"]}"#,
            r#"{"token_ids":[1,2,3]}"#,
            r#"{"token_ids":[[1,2],[3]]}"#,
            r#"{"token_ids":[]}"#,
            r#"{"query":"q","passages":["a",{"text":"b"}]}"#,
            r#"{"inputs":"i"}"#,
            r#"{"input":["a","b"]}"#,
            r#"{"messages":[],"prompt":"p"}"#,
            r#"[]"#,
            r#""s""#,
            r#"null"#,
            r#"{"messages":[{"role":null,"content":"hi"}]}"#,
            r#"{"messages":[{"role":"user","content":"a\nb"}]}"#,
            r#"{"messages":[{"role":"user","content":"a"}],"messages":[{"role":"user","content":"b"}]}"#,
            r#"{"messages":[{"role":7,"content":"hi"}]}"#,
            r#"{"messages":[{"role":"user","content":{"x":1}}]}"#,
            r#"{"messages":[{"role":"user","content":7}]}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"n":3}"#,
        ];
        for request in accepted {
            let value: Value = serde_json::from_str(request).expect("valid JSON");
            let expected = extract_payload(&value);
            let body: RawChatBody<'_> = serde_json::from_str(request)
                .unwrap_or_else(|error| panic!("{request} must be accepted: {error}"));
            let actual = extract_chat_inputs_raw(&body, true)
                .unwrap_or_else(|error| panic!("{request} must be accepted: {error}"));
            assert_eq!(actual.texts, expected.texts, "texts for {request}");
            assert_eq!(
                actual.tool_texts, expected.tool_texts,
                "tool_texts for {request}"
            );
            assert_eq!(
                actual.pretokenised_token_count, expected.pretokenised_token_count,
                "pretokenised count for {request}"
            );
            // The recorded-count mode skips message text but must keep the tool
            // ledger the composer prices.
            let tools_only = extract_chat_inputs_raw(&body, false)
                .unwrap_or_else(|error| panic!("{request} must be accepted: {error}"));
            assert_eq!(
                tools_only.tool_texts, expected.tool_texts,
                "tool_texts (recorded count) for {request}"
            );
            assert_eq!(
                tools_only.pretokenised_token_count, expected.pretokenised_token_count,
                "pretokenised count (recorded count) for {request}"
            );
        }

        // Out-of-range numbers and excessive nesting are rejected by the `Value`
        // reader; the borrowed read must reject them too rather than skip them.
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        let rejected = [
            r#"{"messages":[{"role":"user"}],"x":1e400}"#.to_string(),
            r#"{"messages":[{"role":"user","content":"hi","x":-1e400}]}"#.to_string(),
            // A flat fallback the message array makes unreachable is still
            // validated, as the `Value` reader validated it.
            r#"{"messages":[{"role":"user","content":"hi"}],"token_ids":1e400}"#.to_string(),
            format!(r#"{{"messages":[{{"role":"user"}}],"x":{deep}}}"#),
        ];
        for request in rejected {
            assert!(
                serde_json::from_str::<Value>(&request).is_err(),
                "{request} must be invalid for the Value reader"
            );
            // `RawChatBody` captures the large fields without validating their
            // contents; the item walk is what validates them, so the rejection
            // is the whole read, not the capture alone.
            let outcome = serde_json::from_str::<RawChatBody<'_>>(&request)
                .map_err(|_| ())
                .and_then(|body| {
                    extract_chat_inputs_raw(&body, true)
                        .map(|_| ())
                        .map_err(|_| ())
                });
            assert!(
                outcome.is_err(),
                "{request} must be rejected by the borrowed read"
            );
        }
    }

    #[test]
    fn sagemaker_generic_synthesis_preserves_absent_input_length() {
        let mut compose = ComposeConfig::new("model", aiperf_core::rng::RngRoot::new(Some(9)));
        compose.trace_synthesis = Some(crate::dataset::synthesis::trace::TraceSynthesisConfig {
            output_len_multiplier: 2.0,
            ..Default::default()
        });
        let mut rows = vec![RawRow {
            source_scope: None,
            value: json!({"timestamp": 0.0, "input_length": null, "output_length": 9}),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        }];

        synthesize_sagemaker_rows(&mut rows, &compose).unwrap();

        assert_eq!(rows[0].value["input_length"], Value::Null);
        assert_eq!(rows[0].value["output_length"], json!(18));
    }

    /// Compose one SageMaker row directly, bypassing the loader, so a test can
    /// pin the composer's own acceptance rules.
    fn compose_sagemaker_rows(request: &str) -> Result<Vec<Conversation>> {
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::with_chunk_target(
            aiperf_core::segment_store::layered::MAX_CHUNK_BYTES,
        )
        .expect("segment builder");
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let row = RawRow {
            source_scope: None,
            value: json!({"timestamp": 0.0, "input_length": 4, "output_length": 9}),
            wire: Some(Bytes::from(request.to_owned())),
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        };
        SageMakerDataCaptureComposer.compose(
            vec![row],
            &compose,
            &tokenizer,
            &mut store,
            &mut programs,
            &mut session_ids,
        )
    }

    /// A recorded capture can carry `function_call` / `function_call_output`
    /// items in `messages` with no top-level `tools`. `extract_payload` prices
    /// those items from the item array alone, so the recorded-count shortcut
    /// must not report zero tool tokens for them. The expected value comes from
    /// the full-decode path the shortcut replaces.
    #[tokio::test]
    async fn sagemaker_recorded_capture_prices_function_call_items_without_tools() {
        let request = r#"{"messages":[
            {"role":"user","content":"look it up"},
            {"type":"function_call","name":"lookup","arguments":"{\"q\":\"x\"}"},
            {"type":"function_call_output","output":"the answer"}
        ],"max_tokens":9}"#;
        let response = r#"{"usage":{"prompt_tokens":4}}"#;
        let source = DatasetSource::Inline(json!([{
            "captureData": {
                "endpointInput": {"data": request, "encoding":"JSON"},
                "endpointOutput": {"data": response, "encoding":"JSON"}
            },
            "eventMetadata": {"eventId":"e", "inferenceTime":"2026-04-29T00:03:18Z"}
        }]));
        let dataset = build(
            Arc::new(SageMakerDataCaptureDatasetLoader),
            Arc::new(SageMakerDataCaptureComposer),
            source,
        )
        .await;
        let body: Value = serde_json::from_str(request).unwrap();
        let extracted = extract_payload(&body);
        let tokenizer = TiktokenTokenizer::builtin();
        let expected = extracted
            .tool_texts
            .iter()
            .try_fold(0_u64, |count, text| add_tokens(count, text, &tokenizer))
            .unwrap();
        assert!(expected > 0, "the fixture must exercise the tool path");
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(4));
        assert_eq!(
            turn.tool_tokens, expected,
            "the shortcut must price function_call items exactly as the full decode does"
        );
    }

    /// The recorded-count shortcut must keep the `Value` decode's acceptance
    /// rules for the rest of the body. `serde_json` rejects a float that
    /// overflows `f64` (`NumberOutOfRange`); the lexical header skip does not,
    /// so the shortcut validates the body before trusting it.
    #[tokio::test]
    async fn sagemaker_recorded_capture_rejects_out_of_range_numbers() {
        let request = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1e400}"#;
        let error =
            compose_sagemaker_rows(request).expect_err("an out-of-range number must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("number out of range"),
            "unexpected error: {message}"
        );
    }

    /// The load side reads a captured request through a borrowing header
    /// instead of a full `Value` tree. These cases pin the semantics the
    /// `Value` decode had: which `messages` shapes are accepted, how an
    /// explicit null and a non-integer value interact with the
    /// `max_tokens`/`max_completion_tokens` precedence chain, and that a
    /// duplicate key takes its last value.
    #[test]
    fn sagemaker_parse_capture_keeps_value_decode_semantics() {
        let row = |request: &str| {
            json!({
                "captureData": {
                    "endpointInput": {"data": request, "encoding": "JSON"},
                    "endpointOutput": {
                        "data": "{\"usage\":{\"prompt_tokens\":4}}",
                        "encoding": "JSON",
                    },
                },
                "eventMetadata": {"inferenceTime": "2026-04-29T00:03:18Z"},
            })
        };
        // Absent, explicit null, present-but-not-an-array, and non-object
        // requests all fail the same way they did against a decoded tree.
        let no_messages_array = "invalid dataset: case: captured request has no messages array";
        let rejected = [
            r#"{"inputs":"plain text"}"#,
            r#"{"messages":null}"#,
            r#"{"messages":{"role":"user"}}"#,
            r#"{"messages":"user"}"#,
            r#"{"messages":7}"#,
            r#""plain text""#,
            r#"7"#,
            r#"[]"#,
            r#"null"#,
            // The last duplicate wins, as it did for `Value`.
            r#"{"messages":[{"role":"user"}],"messages":{}}"#,
        ];
        for request in rejected {
            let error = parse_capture(&row(request), &"case")
                .err()
                .unwrap_or_else(|| panic!("{request} must be rejected"));
            assert_eq!(error.to_string(), no_messages_array, "request {request}");
        }

        let accepted = [
            // `Value::is_array` accepted an empty array at this stage; the
            // composer is what requires a non-empty one.
            (r#"{"messages":[]}"#, None),
            (r#"{"messages":[{"role":"user"}]}"#, None),
            (r#"{"messages":[{"role":"user"}],"max_tokens":9}"#, Some(9)),
            (
                r#"{"messages":[],"max_tokens":null,"max_completion_tokens":7}"#,
                Some(7),
            ),
            (r#"{"messages":[],"max_completion_tokens":7}"#, Some(7)),
            (
                r#"{"messages":[],"max_tokens":5,"max_completion_tokens":7}"#,
                Some(5),
            ),
            // Present, non-null, and not a non-negative integer: the chain
            // stops here instead of falling through to the fallback key.
            (
                r#"{"messages":[],"max_tokens":"5","max_completion_tokens":7}"#,
                None,
            ),
            (
                r#"{"messages":[],"max_tokens":5.0,"max_completion_tokens":7}"#,
                None,
            ),
            (
                r#"{"messages":[],"max_tokens":-5,"max_completion_tokens":7}"#,
                None,
            ),
            (r#"{"messages":[],"max_completion_tokens":null}"#, None),
            // Last duplicate wins.
            (r#"{"messages":[],"max_tokens":5,"max_tokens":9}"#, Some(9)),
            (
                r#"{"messages":[],"messages":[{"role":"user"}],"max_tokens":3}"#,
                Some(3),
            ),
        ];
        for (request, expected) in accepted {
            let capture = parse_capture(&row(request), &"case")
                .unwrap_or_else(|error| panic!("{request}: {error}"));
            assert_eq!(capture.typed.output_length, expected, "request {request}");
        }

        // Malformed JSON keeps the message text the `Value` decode produced for
        // the same bytes.
        let malformed = r#"{"messages":[}"#;
        let expected = format!(
            "invalid dataset: case: invalid captured request JSON: {}",
            serde_json::from_slice::<Value>(malformed.as_bytes()).expect_err("malformed")
        );
        let error = parse_capture(&row(malformed), &"case")
            .err()
            .unwrap_or_else(|| panic!("{malformed} must be rejected"));
        assert_eq!(error.to_string(), expected);
    }

    /// A captured-request member the load side does not read is still validated
    /// exactly as the `Value` reader validated it. Capturing it as a borrowed
    /// `RawValue` only scans it lexically, so it accepts a request the `Value`
    /// reader rejected.
    #[test]
    fn sagemaker_parse_capture_validates_unread_members_like_the_value_reader() {
        let row = |body: &[u8]| {
            json!({
                "captureData": {
                    "endpointInput": {
                        "data": STANDARD.encode(body),
                        "encoding": "BASE64",
                    },
                    "endpointOutput": {
                        "data": "{\"usage\":{\"prompt_tokens\":4}}",
                        "encoding": "JSON",
                    },
                },
                "eventMetadata": {"inferenceTime": "2026-04-29T00:03:18Z"},
            })
        };

        // A number the `Value` reader refuses as out of range.
        let out_of_range = br#"{"messages":[],"meta":1e400}"#;
        assert!(serde_json::from_slice::<Value>(out_of_range).is_err());
        let error = parse_capture(&row(out_of_range), &"case")
            .err()
            .unwrap_or_else(|| panic!("an out-of-range unread member must reject"));
        assert!(error.to_string().contains("number out of range"), "{error}");

        // Past serde_json's recursion limit: `Value` refuses, a lexical skip
        // does not.
        let deep = format!(
            r#"{{"messages":[],"meta":{}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        );
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        assert!(parse_capture(&row(deep.as_bytes()), &"case").is_err());

        // A lone surrogate escape: `Value`'s `parse_str` validates surrogate
        // pairing, while the lexical skip only consumes the hex escape.
        let lone_surrogate = br#"{"messages":[],"meta":"\ud800"}"#;
        assert!(serde_json::from_slice::<Value>(lone_surrogate).is_err());
        assert!(parse_capture(&row(lone_surrogate), &"case").is_err());
    }

    /// Validating a captured member must stay allocation-free: the header
    /// borrows the raw bytes and the validation scan discards the value, so a
    /// large unread member costs the same heap as a `null` one of equal length.
    #[cfg(not(windows))]
    #[test]
    fn sagemaker_capture_header_validation_allocates_nothing() {
        use aiperf_core::host_probe::allocation_probe::AllocationProbe;

        let big = format!(r#"{{"messages":[],"meta":"{}"}}"#, "x".repeat(64 * 1024));
        // Same length, so any per-byte copy would show up as a difference.
        let small = format!(
            r#"{{"messages":[],"meta":null{}}}"#,
            " ".repeat(big.len() - 27)
        );
        assert_eq!(big.len(), small.len());

        let probe = AllocationProbe::start();
        let _: CaptureRequestHeader<'_> = serde_json::from_str(&small).expect("small header");
        let baseline = probe.finish();

        let probe = AllocationProbe::start();
        let _: CaptureRequestHeader<'_> = serde_json::from_str(&big).expect("big header");
        let validated = probe.finish();

        println!("captured-member validation: baseline={baseline:?} validated={validated:?}");
        assert_eq!(
            (validated.allocation_count, validated.allocated_bytes),
            (baseline.allocation_count, baseline.allocated_bytes),
            "validating a 64 KiB unread member must not allocate: \
             validated={validated:?} baseline={baseline:?}"
        );
    }

    #[tokio::test]
    async fn sagemaker_rejects_malformed_inference_time_with_validation_error() {
        let source = DatasetSource::Inline(json!([{
            "captureData": {},
            "eventMetadata": {"eventId":"bad-time", "inferenceTime": 123}
        }]));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SageMakerDataCaptureDatasetLoader),
                Arc::new(SageMakerDataCaptureComposer),
            ))
            .unwrap();
        let error = registry
            .build_dataset(
                Some("sagemaker_data_capture"),
                &LoadConfig::new(source),
                &ComposeConfig::new("model", RngRoot::new(Some(9))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("non-string inferenceTime must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("invalid inferenceTime"),
            "unexpected error: {message}"
        );
    }

    /// One authored capture line, with the request base64-encoded the way the
    /// product writes it.
    fn capture_line(time: &str, request: &str, response: &str) -> String {
        json!({
            "captureData": {
                "endpointInput": {"data": STANDARD.encode(request), "encoding": "BASE64"},
                "endpointOutput": {"data": response, "encoding": "JSON"}
            },
            "eventMetadata": {"eventId": "e", "inferenceTime": time}
        })
        .to_string()
    }

    async fn load_capture_lines(lines: &[String]) -> Result<Vec<RawRow>> {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("captures.jsonl");
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        SageMakerDataCaptureDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
    }

    async fn load_capture_values(lines: &[String]) -> Result<Vec<RawRow>> {
        let values = lines
            .iter()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect();
        SageMakerDataCaptureDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(Value::Array(
                values,
            ))))
            .await
    }

    #[cfg(unix)]
    fn write_sagemaker_capture(path: &Path) {
        let capture = capture_line(
            "2026-04-29T00:03:18Z",
            r#"{"messages":[{"role":"user","content":"hello"}]}"#,
            r#"{"usage":{"prompt_tokens":4}}"#,
        );
        std::fs::write(path, capture + "\n").unwrap();
    }

    #[cfg(unix)]
    async fn load_sagemaker_directory(path: &Path) -> Vec<RawRow> {
        SageMakerDataCaptureDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.to_path_buf())))
            .await
            .unwrap()
    }

    /// The corpus-relative source file of each loaded row, in load order. The
    /// rows share one timestamp, so the stable timestamp sort leaves exactly
    /// the discovery order.
    #[cfg(unix)]
    async fn sagemaker_row_sources(root: &Path) -> Vec<String> {
        load_sagemaker_directory(root)
            .await
            .iter()
            .map(|row| match &row.origin {
                RowOrigin::FileLine { path, .. } => path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                other => panic!("expected a file row, got {other:?}"),
            })
            .collect()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_symlinked_directory_inside_corpus_is_skipped() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        std::fs::create_dir(&real).unwrap();
        write_sagemaker_capture(&real.join("capture.jsonl"));
        std::os::unix::fs::symlink(&real, directory.path().join("alias")).unwrap();

        // Like the oracle's `rglob`, only the real directory is walked.
        assert_eq!(
            sagemaker_row_sources(directory.path()).await,
            ["real/capture.jsonl"]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_load_order_is_path_order_independent_of_alias_names() {
        // Symlinked directories are skipped, so an alias spelled before or
        // after the real directories in path order never changes which
        // captures load or in what order.
        for alias in ["alias", "zalias"] {
            let directory = tempfile::tempdir().unwrap();
            for dir in ["real", "m"] {
                std::fs::create_dir(directory.path().join(dir)).unwrap();
            }
            write_sagemaker_capture(&directory.path().join("real/x.jsonl"));
            write_sagemaker_capture(&directory.path().join("m/y.jsonl"));
            std::os::unix::fs::symlink(directory.path().join("real"), directory.path().join(alias))
                .unwrap();
            assert_eq!(
                sagemaker_row_sources(directory.path()).await,
                ["m/y.jsonl", "real/x.jsonl"],
                "alias {alias}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_back_symlink_to_corpus_root_is_skipped() {
        let directory = tempfile::tempdir().unwrap();
        let sub = directory.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        write_sagemaker_capture(&sub.join("capture.jsonl"));
        std::os::unix::fs::symlink(directory.path(), sub.join("loop")).unwrap();

        // The link is never descended, so the walk terminates by construction.
        assert_eq!(
            sagemaker_row_sources(directory.path()).await,
            ["sub/capture.jsonl"]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_dangling_directory_alias_is_ignored() {
        let directory = tempfile::tempdir().unwrap();
        write_sagemaker_capture(&directory.path().join("capture.jsonl"));
        std::os::unix::fs::symlink(
            directory.path().join("missing"),
            directory.path().join("dangling"),
        )
        .unwrap();

        let rows = load_sagemaker_directory(directory.path()).await;
        assert_eq!(rows.len(), 1, "a dangling directory alias is not a file");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_hardlinked_capture_files_load_through_both_paths() {
        let directory = tempfile::tempdir().unwrap();
        let capture = directory.path().join("capture.jsonl");
        write_sagemaker_capture(&capture);
        std::fs::hard_link(&capture, directory.path().join("hardlink.jsonl")).unwrap();

        let rows = load_sagemaker_directory(directory.path()).await;
        assert_eq!(
            rows.len(),
            2,
            "hardlinked files are matched by name like rglob, not deduped"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_symlinked_capture_leaf_loads_through_both_paths() {
        let directory = tempfile::tempdir().unwrap();
        let capture = directory.path().join("capture.jsonl");
        write_sagemaker_capture(&capture);
        std::os::unix::fs::symlink(&capture, directory.path().join("alias.jsonl")).unwrap();

        let rows = load_sagemaker_directory(directory.path()).await;
        assert_eq!(
            rows.len(),
            2,
            "a symlinked capture file is matched by name like rglob"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_pure_symlink_loop_is_ignored() {
        let directory = tempfile::tempdir().unwrap();
        write_sagemaker_capture(&directory.path().join("capture.jsonl"));
        std::os::unix::fs::symlink(directory.path().join("b"), directory.path().join("a")).unwrap();
        std::os::unix::fs::symlink(directory.path().join("a"), directory.path().join("b")).unwrap();

        let rows = load_sagemaker_directory(directory.path()).await;
        assert_eq!(
            rows.len(),
            1,
            "a symlink loop is neither a directory nor a capture"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_symlinked_directory_outside_corpus_is_not_followed() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        std::fs::create_dir(&real).unwrap();
        write_sagemaker_capture(&real.join("capture.jsonl"));
        write_sagemaker_capture(&outside.path().join("capture.jsonl"));
        std::os::unix::fs::symlink(outside.path(), directory.path().join("external")).unwrap();

        // Only the corpus's own capture loads; the external one is never read.
        assert_eq!(
            sagemaker_row_sources(directory.path()).await,
            ["real/capture.jsonl"]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sagemaker_symlinked_corpus_root_still_loads() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        std::fs::create_dir(&real).unwrap();
        write_sagemaker_capture(&real.join("capture.jsonl"));
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        // The authored root is followed; only symlinks below it are not.
        assert_eq!(sagemaker_row_sources(&link).await, ["capture.jsonl"]);
    }

    /// The typed line reader must project exactly what the `Value` reader
    /// projected: the same authored rows loaded from a file (typed path) and
    /// from an inline array (tree path) must produce identical rows.
    ///
    /// The rows below are the cases where a naive typed struct diverges —
    /// `max_tokens` authored as a string, an explicit-null `max_tokens` with a
    /// `max_completion_tokens` fallback, a missing `usage`, and an escaped
    /// `inferenceTime` — so a decoder that tightened acceptance would fail here
    /// instead of silently rejecting records the oracle accepts.
    #[tokio::test]
    async fn sagemaker_typed_file_load_matches_the_value_path() {
        let request = |content: &str, extra: &str| {
            format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]{extra}}}"#)
        };
        let lines = vec![
            capture_line(
                "2026-04-29T00:03:18Z",
                &request("hello", r#","max_tokens":9"#),
                r#"{"usage":{"prompt_tokens":4}}"#,
            ),
            capture_line(
                "2026-04-29T00:03:19Z",
                &request("a", r#","max_tokens":"9""#),
                r#"{"usage":{"prompt_tokens":5}}"#,
            ),
            capture_line(
                "2026-04-29T00:03:20Z",
                &request("b", r#","max_tokens":null,"max_completion_tokens":11"#),
                r#"{"usage":{"prompt_tokens":6}}"#,
            ),
            capture_line("2026-04-29T00:03:21Z", &request("c", ""), "{}"),
            // An escaped `Z` in the timestamp: the borrowed string view must
            // still read it, so the reader cannot demand unescaped text.
            // `char::from(92)` spells the backslash without a source escape.
            capture_line(
                "2026-04-29T00:03:22Z",
                &request("d", ""),
                r#"{"usage":{"prompt_tokens":8}}"#,
            )
            .replace("22Z", &format!("22{}u005a", char::from(92))),
        ];
        let typed = load_capture_lines(&lines).await.unwrap();
        let tree = load_capture_values(&lines).await.unwrap();
        assert_eq!(typed.len(), lines.len());
        assert_eq!(tree.len(), lines.len());
        // Both readers hand the three load-side scalars over the typed channel
        // and deliberately leave `value` null, so the projection this test pins
        // and compares lives there — reading `value` would compare two nulls.
        let sage = |row: &RawRow| match &row.typed {
            Some(TypedRowPayload::SageMaker(typed)) => **typed,
            other => panic!("expected a typed SageMaker row, got {other:?}"),
        };
        for (index, (typed_row, tree_row)) in typed.iter().zip(&tree).enumerate() {
            let (typed_payload, tree_payload) = (sage(typed_row), sage(tree_row));
            assert_eq!(
                typed_payload.input_length, tree_payload.input_length,
                "row {index} input_length diverged"
            );
            assert_eq!(
                typed_payload.output_length, tree_payload.output_length,
                "row {index} output_length diverged"
            );
            assert_eq!(
                typed_payload.timestamp_ms, tree_payload.timestamp_ms,
                "row {index} timestamp diverged"
            );
            assert_eq!(typed_row.wire, tree_row.wire, "row {index} wire diverged");
        }
        // Pin the projection itself so the parity check cannot pass on two
        // identically wrong readers.
        assert_eq!(sage(&typed[0]).output_length, Some(9));
        assert_eq!(sage(&typed[1]).output_length, None);
        assert_eq!(sage(&typed[2]).output_length, Some(11));
        assert_eq!(sage(&typed[3]).input_length, None);
        assert_eq!(sage(&typed[4]).input_length, Some(8));
    }

    /// The typed reader must reject with the same message the `Value` reader
    /// produced for the same authored bytes.
    #[tokio::test]
    async fn sagemaker_typed_file_errors_match_the_value_path() {
        let request = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let time = r#""inferenceTime":"2026-04-29T00:03:18Z""#;
        let entry =
            |data: &str, encoding: &str| format!(r#"{{"data":"{data}","encoding":"{encoding}"}}"#);
        let line = |capture: &str, event: &str| {
            format!(r#"{{"captureData":{capture},"eventMetadata":{{{event}}}}}"#)
        };
        let cases = vec![
            (r#"[1,2]"#.to_string(), "missing eventMetadata object"),
            (
                r#"{"eventMetadata":"x"}"#.to_string(),
                "missing eventMetadata object",
            ),
            (
                r#"{"eventMetadata":{}}"#.to_string(),
                "missing inferenceTime",
            ),
            (
                r#"{"eventMetadata":{"inferenceTime":123}}"#.to_string(),
                "invalid inferenceTime: expected string",
            ),
            (
                r#"{"eventMetadata":{"inferenceTime":"not a time"}}"#.to_string(),
                "invalid inferenceTime",
            ),
            (
                r#"{"eventMetadata":{"inferenceTime":"2026-04-29T00:03:18Z"}}"#.to_string(),
                "missing captureData object",
            ),
            (line("{}", time), "unsupported endpointInput"),
            (
                line(
                    &format!(
                        r#"{{"endpointInput":{}}}"#,
                        entry(&STANDARD.encode(request), "GZIP")
                    ),
                    time,
                ),
                "unsupported endpointInput",
            ),
            (
                line(
                    &format!(r#"{{"endpointInput":{}}}"#, entry("!!!", "BASE64")),
                    time,
                ),
                "invalid endpointInput base64",
            ),
            (
                line(
                    &format!(r#"{{"endpointInput":{}}}"#, entry("not json", "JSON")),
                    time,
                ),
                "invalid captured request JSON",
            ),
            (
                line(
                    &format!(
                        r#"{{"endpointInput":{}}}"#,
                        entry(&STANDARD.encode(r#"{"max_tokens":9}"#), "BASE64")
                    ),
                    time,
                ),
                "captured request has no messages array",
            ),
            (
                line(
                    &format!(
                        r#"{{"endpointInput":{}}}"#,
                        entry(
                            &STANDARD.encode(r#"{"messages":{"role":"user"}}"#),
                            "BASE64"
                        )
                    ),
                    time,
                ),
                "captured request has no messages array",
            ),
        ];
        for (authored, expected) in cases {
            let typed = load_capture_lines(std::slice::from_ref(&authored))
                .await
                .expect_err("typed path must reject");
            assert!(
                typed.to_string().contains(expected),
                "typed path rejected {authored} with {typed}, expected {expected}"
            );
            let tree = load_capture_values(std::slice::from_ref(&authored))
                .await
                .expect_err("tree path must reject");
            assert!(
                tree.to_string().contains(expected),
                "tree path rejected {authored} with {tree}, expected {expected}"
            );
        }
        // A malformed line has no inline `Value` counterpart; the typed reader
        // keeps the shared JSONL message.
        let typed = load_capture_lines(&["{not json".to_string()])
            .await
            .expect_err("malformed line must reject");
        assert!(
            typed.to_string().contains("invalid JSON"),
            "unexpected error: {typed}"
        );
    }
}
