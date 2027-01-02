// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `mooncake_hf` public dataset maps Hugging Face agent trajectories
//! into recorded Mooncake replay.
//!
//! The loader selects and maps Hugging Face rows into recorded Mooncake
//! requests, then delegates grouping and conversation construction to the
//! Mooncake loader. Each assistant message produces one request containing
//! the complete preceding recorded prefix; its target reply and trailing
//! tool results are not sent separately (ai-dynamo/aiperf @ a4627193).

use std::collections::HashSet;
use std::sync::Mutex;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::{load_public_rows, load_public_rows_windowed};
use crate::dataset::loader::{DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow};
use crate::dataset::loaders::MooncakeTraceDatasetLoader;
use crate::dataset::loaders::compose::MAX_CONVERSATIONS_KEY;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Map, Value};

/// `config.options` key carrying the Mooncake-target → dotted-source mapping
/// (the oracle's `mooncake_trace_to_hf_mapping`).
const MAPPING_KEY: &str = "mooncake_trace_to_hf_mapping";

/// Canonical target fields an explicit mapping may name.
const MAPPING_TARGETS: &[&str] = &["session_id", "messages", "tools", "output_length", "extra"];

/// Rows requested per Dataset Viewer page while a conversation cap is in
/// force. The oracle streams the split and stops after the cap is reached, so
/// no page beyond the one that fills it is ever fetched.
const ACQUISITION_PAGE: usize = 100;

/// Replay a Hugging Face trajectory corpus as Mooncake.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MooncakeHfDatasetLoader;

impl MooncakeHfDatasetLoader {
    /// Read, filter, and map the source rows into Mooncake records — one JSON
    /// record per line — then hand them to the Mooncake loader for validation
    /// and grouping.
    async fn load_records(config: &LoadConfig) -> Result<Bytes> {
        let mapping = parse_mapping(config)?;
        let filters = parse_filters(config)?;
        let max_conversations = match config.options.get(MAX_CONVERSATIONS_KEY) {
            None => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "mooncake_hf: {MAX_CONVERSATIONS_KEY} must be a positive integer"
                        ))
                    })?,
            ),
        };
        // `finish` renders this label in its no-match refusal, so a remote
        // source must not carry its userinfo or credential query parameters
        // into that diagnostic. Non-URL variants are byte-identical.
        let source_label = match &config.source {
            DatasetSource::HuggingFace { dataset, .. } => dataset.clone(),
            other => other.redacted_label(),
        };
        let mut mapper = RowMapper::new(&mapping, &filters, max_conversations, &source_label);
        if max_conversations.is_none() || !is_pageable(config) {
            let rows = load_public_rows(config).await?;
            mapper.push(rows.into_iter().map(|row| row.value))?;
            return mapper.finish();
        }
        // On the Viewer route the oracle streams the split and stops the read
        // once the conversation cap is reached, so filtered-out rows never
        // consume the budget and the corpus is never materialized whole. A
        // pinned source, and an unpinned text-only source that `auto` routed to
        // the artifacts, have no Dataset Viewer cursor: the windowed call
        // returns the whole split in one unbounded batch (bounded only by
        // `max_rows`), so the corpus *is* materialized whole on those routes.
        let cursor = Mutex::new(None);
        loop {
            let rows = load_public_rows_windowed(&cursor, config, ACQUISITION_PAGE).await?;
            if rows.is_empty() {
                break;
            }
            if mapper.push(rows.into_iter().map(|row| row.value))? {
                break;
            }
            // The windowed reader signals end-of-source by returning an empty
            // batch on the next call: the split is exhausted, the last page was
            // short, or the total-row probe failed and the first page is the
            // whole corpus. It records that as `HfLoadCursor::Exhausted` rather
            // than leaving the cursor unset, so the empty batch above is the
            // loop's terminator. The cursor check below is a belt-and-braces
            // early exit for a source the reader never windows at all.
            let exhausted = cursor
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_none();
            if exhausted {
                break;
            }
        }
        mapper.finish()
    }
}

/// Whether the source takes the windowed path at all: an unpinned Hugging Face
/// source with resolved coordinates. This is a config-shape test, not a route
/// test — it does not consult `hf_route`, so an unpinned text-only source that
/// `auto` routed to the repository artifacts still returns `true` here. That is
/// sound because the windowed reader marks such a cursor `Exhausted` after its
/// single unbounded artifact read, and the loop above terminates on it. A
/// revision-pinned source reads its repository files directly and has no
/// cursor, so it is excluded.
///
/// Empty coordinates are excluded on purpose. The windowed reader can serve
/// them — it resolves them on its first call, stores the *resolved* strings in
/// its cursor, and continues from that cursor when the authored config is
/// empty — so this is a bounded-memory choice, not a correctness requirement:
/// the full read resolves coordinates up front and is the established path for
/// them.
fn is_pageable(config: &LoadConfig) -> bool {
    matches!(
        &config.source,
        DatasetSource::HuggingFace {
            config: subset,
            split,
            revision: None,
            ..
        } if !subset.is_empty() && !split.is_empty()
    )
}

/// Parse the ordered target → source-path mapping from the options bag.
fn parse_mapping(config: &LoadConfig) -> Result<Vec<(String, String)>> {
    let Some(value) = config.options.get(MAPPING_KEY) else {
        return Ok(Vec::new());
    };
    let object = value.as_object().ok_or_else(|| {
        DatasetError::Validation(format!(
            "mooncake_hf: {MAPPING_KEY} must be a map of Mooncake target fields to source paths"
        ))
    })?;
    let mut mapping = Vec::with_capacity(object.len());
    for (target, source) in object {
        let extra_parameter = target
            .strip_prefix("extra.")
            .is_some_and(|parameter| !parameter.is_empty() && !parameter.contains('.'));
        if !MAPPING_TARGETS.contains(&target.as_str()) && !extra_parameter {
            return Err(DatasetError::Validation(format!(
                "--mooncake-trace-to-hf-mapping target '{target}' is unsupported; use session_id, \
                 messages, tools, output_length, extra, or extra.PARAMETER"
            )));
        }
        let source = source.as_str().ok_or_else(|| {
            DatasetError::Validation(format!(
                "mooncake_hf: {MAPPING_KEY} source for {target:?} must be a string path"
            ))
        })?;
        if source.is_empty() || source.split('.').any(str::is_empty) {
            return Err(DatasetError::Validation(format!(
                "--mooncake-trace-to-hf-mapping {target}: invalid source path '{source}'"
            )));
        }
        mapping.push((target.clone(), source.to_owned()));
    }
    Ok(mapping)
}

/// Every remaining option is a row filter (the oracle's `filters` bag).
fn parse_filters(config: &LoadConfig) -> Result<Vec<(String, String)>> {
    let mut filters = Vec::new();
    for (key, value) in &config.options {
        if key == MAPPING_KEY || key == MAX_CONVERSATIONS_KEY {
            continue;
        }
        let value = value.as_str().ok_or_else(|| {
            DatasetError::Validation(format!(
                "mooncake_hf: filter {key:?} must be a string value"
            ))
        })?;
        filters.push((key.clone(), value.to_owned()));
    }
    Ok(filters)
}

/// Incremental row mapper: filters, maps, and expands source rows into
/// Mooncake records, enforcing the oracle's order and stopping at the
/// conversation cap. Rows arrive one acquisition window at a time so a capped
/// run never reads past the window that fills it.
struct RowMapper<'a> {
    mapping: &'a [(String, String)],
    filters: &'a [(String, String)],
    /// Top-level row fields any mapping source path reads. A canonical target
    /// that no mapping overrides is moved out of the row, except when a
    /// mapping reads that same field: the source path is resolved against the
    /// row, so the field must still be there.
    mapped_sources: Vec<&'a str>,
    max_conversations: Option<usize>,
    source_label: &'a str,
    /// Accumulated records as newline-delimited JSON, the form the Mooncake
    /// loader consumes, so no record is ever materialized as a `Value` tree.
    records: Vec<u8>,
    seen: HashSet<String>,
    /// Source-row index across windows; the oracle numbers rows over the whole
    /// stream, so it must not restart per page.
    index: usize,
}

impl<'a> RowMapper<'a> {
    fn new(
        mapping: &'a [(String, String)],
        filters: &'a [(String, String)],
        max_conversations: Option<usize>,
        source_label: &'a str,
    ) -> Self {
        Self {
            mapping,
            filters,
            mapped_sources: mapping
                .iter()
                .filter_map(|(_, source)| source.split('.').next())
                .collect(),
            max_conversations,
            source_label,
            records: Vec::new(),
            seen: HashSet::new(),
            index: 0,
        }
    }

    /// Map one window of rows. Returns `true` once the conversation cap is
    /// reached, so the caller stops acquiring.
    fn push(&mut self, rows: impl IntoIterator<Item = Value>) -> Result<bool> {
        for row in rows {
            let index = self.index;
            self.index += 1;
            let Value::Object(mut object) = row else {
                return Err(DatasetError::Validation(format!(
                    "mooncake_hf row {index}: source row must be a JSON object"
                )));
            };
            if !matches_all_filters(&object, self.filters).map_err(|message| {
                DatasetError::Validation(format!("mooncake_hf row {index}: {message}"))
            })? {
                continue;
            }
            let mut mapped =
                map_row(&mut object, self.mapping, &self.mapped_sources).map_err(|message| {
                    DatasetError::Validation(format!("mooncake_hf row {index}: {message}"))
                })?;
            let session_id = session_identity(&mut mapped, index).map_err(|message| {
                DatasetError::Validation(format!("mooncake_hf row {index}: {message}"))
            })?;
            if !self.seen.insert(session_id.clone()) {
                return Err(DatasetError::Validation(format!(
                    "mooncake_hf row {index}: session '{session_id}': duplicate session_id"
                )));
            }
            // The id is passed alongside the row rather than re-inserted into
            // it: the row is consumed by the trace builder, so a second owned
            // copy would only be cloned once per assistant boundary.
            //
            // Records are appended only once the whole trajectory has been
            // built, so a refused row leaves the accumulated records untouched.
            trajectory_to_mooncake(&session_id, mapped, &mut self.records).map_err(|message| {
                DatasetError::Validation(format!("session '{session_id}': {message}"))
            })?;
            if self
                .max_conversations
                .is_some_and(|cap| self.seen.len() >= cap)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The accumulated records, or the oracle's no-match refusal.
    fn finish(self) -> Result<Bytes> {
        if self.records.is_empty() {
            return Err(DatasetError::Validation(format!(
                "mooncake_hf: no trajectories matched filters {} in '{}'",
                python_repr_map(self.filters),
                self.source_label
            )));
        }
        Ok(Bytes::from(self.records))
    }
}

/// Resolve the conversation identity for one row, defaulting to the row index.
///
/// The field is taken out of `mapped`: the caller passes the id alongside the
/// row, so keeping a second owned copy in the map would only clone it again.
fn session_identity(
    mapped: &mut Map<String, Value>,
    index: usize,
) -> std::result::Result<String, String> {
    let raw = mapped.remove("session_id");
    match raw {
        None | Some(Value::Null) => Ok(format!("hf-row-{index}")),
        Some(Value::Number(number)) if number.is_i64() || number.is_u64() => Ok(number.to_string()),
        Some(Value::String(text)) if !text.is_empty() => Ok(text),
        Some(_) => Err("session_id must be a nonempty string or integer".to_owned()),
    }
}

/// Apply every filter to the row; a missing source path is an error.
fn matches_all_filters(
    row: &Map<String, Value>,
    filters: &[(String, String)],
) -> std::result::Result<bool, String> {
    for (path, expected) in filters {
        let value = source_value(row, path)?;
        if !matches_filter(&value, expected) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The oracle's `_matches_filter`: the Python `str()` spelling or the compact
/// JSON spelling of the value.
fn matches_filter(value: &Value, expected: &str) -> bool {
    python_str(value) == expected || compact_json(value) == expected
}

/// Python `str()` for the scalar shapes a filter value takes.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Null => "None".to_owned(),
        Value::Number(number) => number.to_string(),
        other => compact_json(other),
    }
}

/// `orjson.dumps(value)` spelling: compact separators, insertion order.
fn compact_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// Python `repr()` of the filter dict, used in the no-match diagnostic.
fn python_repr_map(filters: &[(String, String)]) -> String {
    let entries: Vec<String> = filters
        .iter()
        .map(|(key, value)| format!("'{key}': '{value}'"))
        .collect();
    format!("{{{}}}", entries.join(", "))
}

/// Resolve a dotted source path, decoding JSON objects while traversing them
/// (the oracle's `_source_value`).
fn source_value(row: &Map<String, Value>, path: &str) -> std::result::Result<Value, String> {
    // Resolve the first segment directly instead of cloning the whole row into
    // a `Value` just to look it up; a mapping with five targets would deep-copy
    // the row five times.
    let mut parts = path.split('.');
    let first = parts.next().unwrap_or_default();
    let mut current = row
        .get(first)
        .cloned()
        .ok_or_else(|| format!("source path '{path}' does not exist"))?;
    for part in parts {
        current = decode_json(current);
        let Value::Object(object) = &current else {
            return Err(format!("source path '{path}' does not exist"));
        };
        let Some(next) = object.get(part) else {
            return Err(format!("source path '{path}' does not exist"));
        };
        current = next.clone();
    }
    Ok(current)
}

/// Decode a JSON string into its value; every other shape is returned as-is.
fn decode_json(value: Value) -> Value {
    match value {
        Value::String(text) => serde_json::from_str(&text).unwrap_or(Value::String(text)),
        other => other,
    }
}

/// Decode a list-valued column the way Hugging Face's `datasets` library
/// decodes a `Json` feature before the oracle's loader sees a row.
///
/// `datasets` parses a `Json` feature into the value it encodes, so the
/// oracle's `_decode_json` only ever has to unwrap a whole-column string. The
/// Parquet acquisition path instead yields the feature's encoded form — a
/// string for the whole column, or, when the column is stored as a sequence,
/// an array whose items are each a JSON string. Decoding an item that encodes
/// an object reproduces what `datasets` would have produced; every other item
/// is left untouched, so the loader's own per-item refusal still reports the
/// same message.
///
/// This is deliberately *more permissive* than the oracle for two narrow input
/// classes: a plain sequence column whose items happen to be object-encoding
/// JSON strings, and a double-encoded scalar `Json` column. The oracle refuses
/// both with `message N: expected an object`; this accepts the object the
/// string encodes. The accepted payload is exactly what the string contains,
/// so the tolerance cannot corrupt a request — it only stops refusing a corpus
/// the Dataset Viewer path cannot distinguish from a real `Json` feature.
fn decode_json_items(value: Value) -> Value {
    match decode_json(value) {
        // Decode in place: collecting a new array copied every item of every
        // row even when no item was a JSON string.
        Value::Array(mut items) => {
            for item in &mut items {
                if let Value::String(text) = item
                    && let Ok(decoded @ Value::Object(_)) =
                        serde_json::from_str::<Value>(text.as_str())
                {
                    *item = decoded;
                }
            }
            Value::Array(items)
        }
        other => other,
    }
}

/// Omit null object fields, preserving null list items and JSON strings.
fn drop_null_fields(value: Value) -> Value {
    // Rebuilding an object or array that carries no droppable null copied
    // every message of every row for nothing.
    if !has_null_object_field(&value) {
        return value;
    }
    match value {
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .filter(|(_, value)| !value.is_null())
                .map(|(key, value)| (key, drop_null_fields(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(drop_null_fields).collect()),
        other => other,
    }
}

/// Whether [`drop_null_fields`] would rewrite `value`: a null object field
/// anywhere, including inside an array element. A null array item is kept, so
/// it alone does not count.
fn has_null_object_field(value: &Value) -> bool {
    match value {
        Value::Object(object) => object
            .values()
            .any(|value| value.is_null() || has_null_object_field(value)),
        Value::Array(items) => items.iter().any(has_null_object_field),
        _ => false,
    }
}

/// Map one source row onto the canonical Mooncake field names, applying any
/// explicit target → source overrides (the oracle's `_map_row`).
fn map_row(
    row: &mut Map<String, Value>,
    mapping: &[(String, String)],
    mapped_sources: &[&str],
) -> std::result::Result<Map<String, Value>, String> {
    let mut mapped = Map::new();
    for target in ["session_id", "messages", "tools", "output_length", "extra"] {
        let value = match mapping.iter().find(|(name, _)| name == target) {
            Some((_, source)) => source_value(row, source)?,
            // No mapping reads this field, so move it out rather than cloning
            // the row's message array (and every other canonical field).
            None if !mapped_sources.contains(&target) => row.remove(target).unwrap_or(Value::Null),
            None => row.get(target).cloned().unwrap_or(Value::Null),
        };
        mapped.insert(target.to_owned(), value);
    }
    let extra = decode_json(mapped.remove("extra").unwrap_or(Value::Null));
    let mut extra = match extra {
        Value::Null => Map::new(),
        Value::Object(object) => object,
        _ => return Err("extra must decode to an object".to_owned()),
    };
    for (target, source) in mapping {
        let Some(parameter) = target.strip_prefix("extra.") else {
            continue;
        };
        let value = source_value(row, source)?;
        if !value.is_null() {
            extra.insert(parameter.to_owned(), value);
        }
    }
    mapped.insert("extra".to_owned(), Value::Object(extra));
    Ok(mapped)
}

/// One mapped row's resolved request parameters (the oracle's `_parameters`).
struct RequestParameters {
    /// Decoded `tools` array, when the row carries one.
    tools: Option<Value>,
    /// Resolved output length, when the row or its extra body names one.
    output_length: Option<u64>,
    /// Per-request extra body with the length/streaming keys removed.
    extra: Map<String, Value>,
}

/// Split one mapped row into its request parameters (the oracle's
/// `_parameters`): tools, the resolved output length, and the per-request
/// extra body with the length/streaming keys removed.
fn parameters(row: &mut Map<String, Value>) -> std::result::Result<RequestParameters, String> {
    let params = decode_json(row.remove("extra").unwrap_or(Value::Null));
    let params = match params {
        Value::Null => Map::new(),
        Value::Object(object) => object,
        _ => return Err("extra must decode to an object".to_owned()),
    };
    let mut params = match drop_null_fields(Value::Object(params)) {
        Value::Object(object) => object,
        _ => Map::new(),
    };
    let mut collisions: Vec<&str> = ["messages", "input", "model", "tools"]
        .into_iter()
        .filter(|key| params.contains_key(*key))
        .collect();
    if !collisions.is_empty() {
        collisions.sort_unstable();
        // `sorted(keys)` is a Python list of single-quoted strings;
        // `{:?}` would print a Rust debug list with double quotes.
        let rendered: Vec<String> = collisions.iter().map(|key| format!("'{key}'")).collect();
        return Err(format!("extra must not override [{}]", rendered.join(", ")));
    }
    let output_length = match row.remove("output_length") {
        Some(value) if !value.is_null() => Some(positive_integer(&value)?),
        _ => match params.get("max_tokens") {
            Some(value) if !value.is_null() => Some(positive_integer(value)?),
            _ => match params.get("max_completion_tokens") {
                Some(value) if !value.is_null() => Some(positive_integer(value)?),
                _ => None,
            },
        },
    };
    for key in [
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
    ] {
        params.remove(key);
    }
    let tools = decode_json_items(row.remove("tools").unwrap_or(Value::Null));
    let tools = match tools {
        Value::Null => None,
        other => Some(drop_null_fields(other)),
    };
    Ok(RequestParameters {
        tools,
        output_length,
        extra: params,
    })
}

/// Accept only a positive JSON integer (Python `isinstance(x, int)` and `> 0`).
fn positive_integer(value: &Value) -> std::result::Result<u64, String> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .filter(|value| *value > 0)
            .ok_or_else(|| "output_length must be a positive integer".to_owned()),
        _ => Err("output_length must be a positive integer".to_owned()),
    }
}

/// Validate and normalize one trajectory's messages (the oracle's `_messages`).
fn messages(value: Value) -> std::result::Result<Vec<Value>, String> {
    let Value::Array(items) = value else {
        return Err("messages must be a nonempty list of messages".to_owned());
    };
    if items.is_empty() {
        return Err("messages must be a nonempty list of messages".to_owned());
    }
    let mut messages = Vec::with_capacity(items.len());
    for (index, raw) in items.into_iter().enumerate() {
        let Value::Object(object) = raw else {
            return Err(format!("message {index}: expected an object"));
        };
        let Value::Object(mut message) = drop_null_fields(Value::Object(object)) else {
            return Err(format!("message {index}: expected an object"));
        };
        if let Some(slot) = message.get_mut("tool_calls")
            && truthy(slot)
        {
            // Take the array out in place: cloning it only to move it back
            // copied every tool call of every message. `mem::take` leaves the
            // key in its position, so the wire order is unchanged.
            let calls = std::mem::take(slot);
            let Value::Array(calls) = calls else {
                return Err(format!(
                    "message {index}: tool_calls must be an array of objects"
                ));
            };
            let mut stripped = Vec::with_capacity(calls.len());
            for call in calls {
                let Value::Object(call) = call else {
                    return Err(format!(
                        "message {index}: tool_calls must be an array of objects"
                    ));
                };
                let call = call
                    .into_iter()
                    .filter(|(key, _)| key != "index")
                    .collect::<Map<_, _>>();
                stripped.push(Value::Object(call));
            }
            message.insert("tool_calls".to_owned(), Value::Array(stripped));
        }
        messages.push(Value::Object(message));
    }
    // The oracle validates the full trajectory through `MooncakeTrace`, so a
    // role-less message fails even when it trails the last assistant boundary
    // and enters no request prefix.
    for (index, message) in messages.iter().enumerate() {
        if message.get("role").is_none() {
            return Err(format!(
                "Each message must have a 'role' key, but message at index {index} does not"
            ));
        }
    }
    Ok(messages)
}

/// Python truthiness for the shapes `tool_calls` takes.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// Build the recorded Mooncake requests for one trajectory: one complete
/// input prefix before each assistant message (the oracle's
/// `trajectory_to_mooncake`), appended to `out` as one JSON record per line.
///
/// Every assistant boundary records the whole message prefix before it, so
/// keeping the trajectory as `Value` trees and cloning `messages[..index]` per
/// boundary deep-cloned every preceding message again at every assistant turn:
/// O(T²) message clones, and O(T²) freshly allocated trees that the Mooncake
/// loader only re-serialized. Instead each message is serialized exactly once
/// into `prefix` and every record copies those bytes, so message serialization
/// is O(T). The emitted bytes remain Θ(T²) — a full prefix per boundary is what
/// this format records — but no message is cloned, and because each record owns
/// its own bytes no two records can observe a shared value.
///
/// `out` receives complete records only when the whole trajectory builds, so a
/// refused row leaves the caller's accumulated records untouched.
fn trajectory_to_mooncake(
    session_id: &str,
    mut row: Map<String, Value>,
    out: &mut Vec<u8>,
) -> std::result::Result<(), String> {
    let messages = messages(decode_json_items(
        row.remove("messages").unwrap_or(Value::Null),
    ))?;
    let RequestParameters {
        tools,
        output_length,
        extra,
    } = parameters(&mut row)?;
    if let Some(Value::Array(items)) = &tools
        && items.is_empty()
    {
        return Err("'tools' must be a non-empty list".to_owned());
    }
    let boundaries: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, message)| message.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|(index, _)| index)
        .collect();
    if boundaries.is_empty() {
        return Err("messages contains no assistant generation boundaries".to_owned());
    }
    if boundaries[0] == 0 {
        return Err("message 0: assistant has an empty input prefix".to_owned());
    }
    // Fields every boundary repeats, serialized once for the whole trajectory
    // instead of being cloned into each record. The bytes are copied per
    // record, so the records never share a buffer.
    let tools = match &tools {
        Some(tools) => Some(serialized_field(tools)?),
        None => None,
    };
    let extra = if extra.is_empty() {
        None
    } else {
        Some(serialized_field(&Value::Object(extra))?)
    };
    let mut records = Vec::new();
    let mut prefix = Vec::new();
    let mut emitted = 0_usize;
    for index in boundaries {
        // Grow the shared prefix with the messages this boundary adds. It only
        // ever extends, so each message is serialized once per trajectory.
        while emitted < index {
            if emitted > 0 {
                prefix.push(b',');
            }
            compact_into(&mut prefix, &messages[emitted])?;
            emitted += 1;
        }
        // No `type` key: the Mooncake row-type literal is optional on input,
        // and the loader's unknown-key scan would warn on it.
        //
        // `session_identity` always resolves a non-empty id, so every record
        // carries it (the oracle's `setdefault` on a mapped row).
        records.extend_from_slice(b"{\"session_id\":");
        compact_into(&mut records, session_id)?;
        records.extend_from_slice(b",\"messages\":[");
        records.extend_from_slice(&prefix);
        records.push(b']');
        if let Some(tools) = &tools {
            records.extend_from_slice(b",\"tools\":");
            records.extend_from_slice(tools);
        }
        if let Some(output_length) = output_length {
            records.extend_from_slice(b",\"output_length\":");
            compact_into(&mut records, &output_length)?;
        }
        if let Some(extra) = &extra {
            records.extend_from_slice(b",\"extra\":");
            records.extend_from_slice(extra);
        }
        records.extend_from_slice(b",\"assistant_responses\":\"recorded\"}\n");
    }
    out.extend_from_slice(&records);
    Ok(())
}

/// One field's compact JSON spelling, for reuse across a trajectory's records.
fn serialized_field(value: &Value) -> std::result::Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    compact_into(&mut bytes, value)?;
    Ok(bytes)
}

/// Append `value`'s compact JSON spelling to `out`.
///
/// Writing into a `Vec<u8>` cannot fail, so the error arm exists only to keep
/// the serializer's result handled rather than discarded.
fn compact_into<T>(out: &mut Vec<u8>, value: &T) -> std::result::Result<(), String>
where
    T: serde::Serialize + ?Sized,
{
    serde_json::to_writer(out, value)
        .map_err(|error| format!("record field could not be serialized: {error}"))
}

#[async_trait]
impl DatasetLoader for MooncakeHfDatasetLoader {
    fn name(&self) -> &str {
        "mooncake_hf"
    }

    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        // Selected only by name (`--public-dataset mooncake_hf` /
        // `--hf-mooncake-dataset`); a Hugging Face row is never auto-detected
        // as this format.
        false
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let records = Self::load_records(config).await?;
        let mut delegated = config.clone();
        // The mapped records are already the newline-delimited JSON the
        // Mooncake loader frames, so they are handed over as bytes. Wrapping
        // them in an inline `Value` array would rebuild every record's tree
        // only for the loader to serialize it again.
        delegated.source = DatasetSource::Bytes(records);
        MooncakeTraceDatasetLoader.load(&delegated).await
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn session_planned(&self) -> bool {
        // The loader owns selection: it caps whole trajectories by distinct
        // session during mapping, so a trailing row cap must never cut one
        // mid-trajectory.
        true
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "MooncakeHfDatasetLoader",
        },
        id: "mooncake_hf",
        registration_order: 32,
        register: |registry| registry.register_declared(
            "mooncake_hf",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(MooncakeHfDatasetLoader),
                ::std::sync::Arc::new(crate::dataset::loaders::MooncakeTraceComposer),
            )
        ),
    }
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::loader::LoadConfig;
    use aiperf_core::host_probe::allocation_probe::AllocationProbe;
    use std::sync::Arc;

    fn row(value: Value) -> Map<String, Value> {
        value.as_object().expect("object").clone()
    }

    fn config_with(rows: Vec<Value>, options: Value) -> LoadConfig {
        let mut config = LoadConfig::new(DatasetSource::Inline(Value::Array(rows)));
        config.options = options.as_object().expect("options object").clone();
        config
    }

    /// The no-match refusal names the source, so a remote source must not
    /// carry its credentials into that label.
    #[tokio::test]
    async fn no_match_refusal_redacts_url_credentials() {
        struct StaticBodyFetcher(Bytes);

        #[async_trait::async_trait]
        impl crate::dataset::DatasetFetcher for StaticBodyFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(self.0.clone())
            }

            async fn fetch_uncached(
                &self,
                _url: &str,
                _bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(self.0.clone())
            }
        }

        let mut config = LoadConfig::new(DatasetSource::Url(
            "https://user:password@example.invalid/data?token=secret&api_key=secret".to_owned(),
        ));
        config.fetcher = Arc::new(StaticBodyFetcher(Bytes::from_static(
            br#"[{"category":"drop"}]"#,
        )));
        config.options = serde_json::json!({"category": "keep"})
            .as_object()
            .expect("options object")
            .clone();
        let error = MooncakeHfDatasetLoader::load_records(&config)
            .await
            .expect_err("the only row is filtered out");
        let rendered = error.to_string();
        assert!(rendered.contains("example.invalid"), "{rendered}");
        for secret in ["user", "password", "secret"] {
            assert!(
                !rendered.contains(secret),
                "credential {secret:?} leaked into {rendered}"
            );
        }
    }

    #[tokio::test]
    async fn maps_one_request_per_assistant_boundary() {
        let rows = vec![serde_json::json!({
            "session_id": "s1",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "ok"}
            ],
            "output_length": 4
        })];
        let config = config_with(rows, serde_json::json!({}));
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 2);
        let first = loaded[0].typed.as_ref().expect("typed");
        let crate::dataset::loader::TypedRowPayload::Mooncake(first) = first else {
            panic!("expected typed mooncake row, got {first:?}")
        };
        assert_eq!(first.session_id.as_deref(), Some("s1"));
        assert_eq!(first.output_length, Some(4));
        assert_eq!(
            first.response_mode,
            Some(crate::dataset::loader::AssistantResponseMode::Recorded)
        );
    }

    #[tokio::test]
    async fn decodes_json_string_columns_and_strips_tool_call_index() {
        let rows = vec![serde_json::json!({
            "session_id": 7,
            "messages": "[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]},{\"role\":\"tool\",\"content\":\"r\"},{\"role\":\"assistant\",\"content\":\"y\"}]",
            "tools": "[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]",
            "extra": "{\"temperature\":0.5,\"max_tokens\":9}"
        })];
        let config = config_with(rows, serde_json::json!({}));
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 2);
        let typed = loaded[1].typed.as_ref().expect("typed");
        let crate::dataset::loader::TypedRowPayload::Mooncake(typed) = typed else {
            panic!("expected typed mooncake row, got {typed:?}")
        };
        assert_eq!(typed.session_id.as_deref(), Some("7"));
        assert_eq!(typed.output_length, Some(9));
        let messages = typed.messages.as_ref().expect("messages").get();
        assert!(!messages.contains("\"index\""), "{messages}");
        assert!(messages.contains("\"tool_calls\""), "{messages}");
        let extra = typed.extra.as_ref().expect("extra").get();
        assert!(!extra.contains("max_tokens"));
        assert!(extra.contains("temperature"));
    }

    #[tokio::test]
    async fn applies_filters_and_mapping() {
        let rows = vec![
            serde_json::json!({"keep": "yes", "traj": {"msgs": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "x"}
            ]}}),
            serde_json::json!({"keep": "no", "traj": {"msgs": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "x"}
            ]}}),
        ];
        let config = config_with(
            rows,
            serde_json::json!({
                "keep": "yes",
                "mooncake_trace_to_hf_mapping": {"messages": "traj.msgs"}
            }),
        );
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 1);
    }

    #[tokio::test]
    async fn caps_distinct_sessions() {
        let trajectory = |session: &str| {
            serde_json::json!({
                "session_id": session,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "x"}
                ]
            })
        };
        let rows = vec![trajectory("a"), trajectory("b"), trajectory("c")];
        let config = config_with(rows, serde_json::json!({"max_conversations": 2}));
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 2);
    }

    #[tokio::test]
    async fn rejects_duplicate_session_and_empty_trajectory() {
        let duplicate = vec![
            serde_json::json!({"session_id": "a", "messages": [
                {"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}),
            serde_json::json!({"session_id": "a", "messages": [
                {"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}),
        ];
        let error = MooncakeHfDatasetLoader
            .load(&config_with(duplicate, serde_json::json!({})))
            .await
            .expect_err("duplicate session");
        assert!(
            error.to_string().contains("duplicate session_id"),
            "{error}"
        );

        let no_assistant = vec![serde_json::json!({
            "session_id": "a",
            "messages": [{"role": "user", "content": "hi"}]
        })];
        let error = MooncakeHfDatasetLoader
            .load(&config_with(no_assistant, serde_json::json!({})))
            .await
            .expect_err("no assistant boundary");
        assert!(
            error
                .to_string()
                .contains("no assistant generation boundaries"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn rejects_role_less_trailing_message() {
        // The oracle validates the full trajectory, so a message after the
        // last assistant boundary still needs a `role`.
        let rows = vec![serde_json::json!({
            "session_id": "a",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "x"},
                {"content": "trailing without a role"}
            ]
        })];
        let error = MooncakeHfDatasetLoader
            .load(&config_with(rows, serde_json::json!({})))
            .await
            .expect_err("role-less trailing message");
        assert!(
            error
                .to_string()
                .contains("Each message must have a 'role' key"),
            "{error}"
        );
    }

    #[test]
    fn filter_matches_python_str_and_compact_json() {
        assert!(matches_filter(&Value::String("yes".into()), "yes"));
        assert!(matches_filter(&Value::from(12), "12"));
        assert!(matches_filter(&Value::Bool(true), "True"));
        assert!(matches_filter(&serde_json::json!({"a": 1}), "{\"a\":1}"));
        assert!(!matches_filter(&Value::String("no".into()), "yes"));
    }

    #[test]
    fn source_value_decodes_json_objects_while_traversing() {
        let row = row(serde_json::json!({"traj": "{\"msgs\": [1, 2]}"}));
        let value = source_value(&row, "traj.msgs").expect("path");
        assert_eq!(value, serde_json::json!([1, 2]));
        assert!(source_value(&row, "traj.missing").is_err());
    }

    /// A Hugging Face `Json` feature stored as a sequence reaches the loader as
    /// an array of JSON strings. `datasets` decodes it before the oracle's
    /// loader sees the row, so the native loader must decode it too rather than
    /// refusing with "message 0: expected an object".
    #[tokio::test]
    async fn decodes_json_feature_items_in_messages_and_tools() {
        let rows = vec![serde_json::json!({
            "session_id": "jf",
            "messages": [
                "{\"role\":\"user\",\"content\":\"hi\"}",
                "{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}"
            ],
            "tools": ["{\"type\":\"function\",\"function\":{\"name\":\"f\"}}"]
        })];
        let loaded = MooncakeHfDatasetLoader
            .load(&config_with(rows, serde_json::json!({})))
            .await
            .expect("load");
        assert_eq!(loaded.len(), 1);
        let typed = loaded[0].typed.as_ref().expect("typed");
        let crate::dataset::loader::TypedRowPayload::Mooncake(typed) = typed else {
            panic!("expected typed mooncake row, got {typed:?}")
        };
        let messages = typed.messages.as_ref().expect("messages").get();
        assert!(messages.contains("\"role\":\"user\""), "{messages}");
        assert!(!messages.contains("\"index\""), "{messages}");
        let tools = typed.tools.as_ref().expect("tools").get();
        assert!(tools.contains("\"name\":\"f\""), "{tools}");
    }

    /// An item that is a JSON string but not an object keeps the oracle's own
    /// refusal, so decoding never turns a refusal into an acceptance.
    #[tokio::test]
    async fn a_non_object_json_feature_item_keeps_the_oracle_refusal() {
        let rows = vec![serde_json::json!({
            "session_id": "jf",
            "messages": ["\"just a string\"", "{\"role\":\"assistant\"}"]
        })];
        let error = MooncakeHfDatasetLoader
            .load(&config_with(rows, serde_json::json!({})))
            .await
            .expect_err("non-object message");
        assert!(
            error.to_string().contains("message 0: expected an object"),
            "{error}"
        );
    }

    /// A capped run reads one Dataset Viewer page at a time and stops as soon
    /// as the cap is filled, exactly as the oracle stops its stream. The second
    /// page must never be requested.
    #[tokio::test]
    async fn paged_acquisition_stops_at_the_conversation_cap() {
        let fetcher = Arc::new(PagingFetcher::new(3));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "owner/trajectories".into(),
            config: "default".into(),
            split: "test".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        config.options = serde_json::json!({
            "max_conversations": 1,
            "keep": "yes"
        })
        .as_object()
        .expect("options object")
        .clone();
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 1);
        let urls = fetcher.rows_urls();
        // Page 0 holds the single matching trajectory; the cap is reached
        // before any later page is requested.
        assert!(urls.iter().all(|url| !url.contains("offset=1")), "{urls:?}");
        assert!(urls[0].contains("offset=0"), "{urls:?}");
    }

    /// A cap that is only filled on a later page keeps paging: the loop must
    /// carry the row index and the distinct-session set across windows, and
    /// must stop at the page that fills the cap rather than reading the split.
    #[tokio::test]
    async fn paged_acquisition_continues_until_a_later_page_fills_the_cap() {
        let fetcher = Arc::new(PagingFetcher::matching_at(4, 2));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "owner/trajectories".into(),
            config: "default".into(),
            split: "test".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        // No `session_id` column: the default id is `hf-row-<stream index>`, so
        // a per-window index restart would collide on `hf-row-0`.
        config.options = serde_json::json!({
            "max_conversations": 1,
            "keep": "yes"
        })
        .as_object()
        .expect("options object")
        .clone();
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 1);
        let typed = loaded[0].typed.as_ref().expect("typed");
        let crate::dataset::loader::TypedRowPayload::Mooncake(typed) = typed else {
            panic!("expected typed mooncake row, got {typed:?}")
        };
        // Rows carry no `session_id`, so the default id proves the row index
        // kept counting across windows: a per-window restart would yield
        // `hf-row-0` instead of `hf-row-2`.
        assert_eq!(typed.session_id.as_deref(), Some("hf-row-2"));
        let urls = fetcher.rows_urls();
        for offset in ["offset=0", "offset=1", "offset=2"] {
            assert!(
                urls.iter().any(|url| url.contains(offset)),
                "{offset} missing from {urls:?}"
            );
        }
        assert!(urls.iter().all(|url| !url.contains("offset=3")), "{urls:?}");
    }

    /// Without a cap the whole split is read, and it is still read page by
    /// page, so a large corpus is never requested in one response.
    #[tokio::test]
    async fn uncapped_acquisition_reads_every_page() {
        let fetcher = Arc::new(PagingFetcher::new(3));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "owner/trajectories".into(),
            config: "default".into(),
            split: "test".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let loaded = MooncakeHfDatasetLoader.load(&config).await.expect("load");
        assert_eq!(loaded.len(), 3);
        let urls = fetcher.rows_urls();
        for offset in ["offset=0", "offset=1", "offset=2"] {
            assert!(
                urls.iter().any(|url| url.contains(offset)),
                "{offset} missing from {urls:?}"
            );
        }
        assert!(urls.iter().all(|url| !url.contains("offset=3")), "{urls:?}");
    }

    /// Serves a Dataset Viewer split one row per page and records the `/rows`
    /// URLs it was asked for. Only the row at `matching_offset` carries
    /// `keep: "yes"`; every other row is filtered out.
    struct PagingFetcher {
        total: usize,
        matching_offset: usize,
        urls: Mutex<Vec<String>>,
    }

    impl PagingFetcher {
        fn new(total: usize) -> Self {
            Self::matching_at(total, 0)
        }

        fn matching_at(total: usize, matching_offset: usize) -> Self {
            Self {
                total,
                matching_offset,
                urls: Mutex::new(Vec::new()),
            }
        }

        fn rows_urls(&self) -> Vec<String> {
            self.urls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }
    }

    #[async_trait]
    impl crate::dataset::fetch::DatasetFetcher for PagingFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes> {
            let offset: usize = url
                .split("offset=")
                .nth(1)
                .and_then(|rest| rest.split('&').next())
                .and_then(|value| value.parse().ok())
                .expect("offset query parameter");
            self.urls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            let row = serde_json::json!({
                "keep": if offset == self.matching_offset { "yes" } else { "no" },
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "x"}
                ]
            });
            let body = serde_json::json!({
                "num_rows_total": self.total,
                "rows": [{"row": row}]
            });
            Ok(bytes::Bytes::from(serde_json::to_vec(&body).expect("body")))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes> {
            self.fetch(url, "", bearer_token).await
        }
    }

    /// A canonical field a mapping reads must survive the pass that moves the
    /// other canonical fields out of the row.
    #[test]
    fn map_row_keeps_a_field_another_mapping_reads() {
        let mut source = row(serde_json::json!({
            "session_id": "s",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": null,
            "output_length": 4,
            "extra": {"a": 1},
            "unused": {"big": [1, 2, 3]},
        }));
        let mapping = vec![("tools".to_owned(), "messages".to_owned())];
        let mapped = map_row(&mut source, &mapping, &["messages"]).expect("map");
        // `tools` resolves from `messages`, which the canonical pass must not
        // have moved out first.
        assert_eq!(
            mapped["tools"],
            serde_json::json!([{"role": "user", "content": "hi"}])
        );
        assert_eq!(mapped["session_id"], serde_json::json!("s"));
        assert_eq!(mapped["output_length"], serde_json::json!(4));
        assert_eq!(mapped["extra"], serde_json::json!({"a": 1}));
        // Fields outside the canonical set never reach the mapped row.
        assert!(!mapped.contains_key("unused"));
    }

    /// The first path segment is resolved directly; a single-segment path
    /// returns the raw value without decoding it, exactly as before.
    #[test]
    fn source_value_resolves_the_first_segment_without_cloning_the_row() {
        let source = row(serde_json::json!({
            "traj": "{\"msgs\": [1, 2]}",
            "plain": {"a": {"b": 3}},
        }));
        assert_eq!(
            source_value(&source, "traj.msgs").expect("path"),
            serde_json::json!([1, 2])
        );
        assert_eq!(
            source_value(&source, "plain.a.b").expect("path"),
            serde_json::json!(3)
        );
        assert_eq!(
            source_value(&source, "traj").expect("path"),
            serde_json::json!("{\"msgs\": [1, 2]}")
        );
        assert!(source_value(&source, "missing").is_err());
    }

    /// A tree with no droppable null is returned untouched; a null object
    /// field is still dropped, including inside an array element, while a null
    /// array item is kept.
    #[test]
    fn drop_null_fields_leaves_a_null_free_tree_untouched() {
        let clean = serde_json::json!({"a": 1, "b": [{"c": 2}, null], "d": "x"});
        assert_eq!(drop_null_fields(clean.clone()), clean);
        assert_eq!(
            drop_null_fields(serde_json::json!({
                "a": null,
                "b": [{"c": null, "d": 1}],
                "e": [null],
            })),
            serde_json::json!({"b": [{"d": 1}], "e": [null]})
        );
    }

    /// Only a JSON string that encodes an object is decoded; every other item
    /// is left in place.
    #[test]
    fn decode_json_items_decodes_object_strings_only() {
        assert_eq!(
            decode_json_items(serde_json::json!([
                "{\"role\":\"user\"}",
                "not json",
                "\"just a string\"",
                {"already": "object"},
                7,
            ])),
            serde_json::json!([
                {"role": "user"},
                "not json",
                "\"just a string\"",
                {"already": "object"},
                7,
            ])
        );
    }

    /// The mapped records exactly as the Mooncake loader receives them:
    /// newline-delimited compact JSON.
    async fn mapped_records(config: &LoadConfig) -> Vec<u8> {
        MooncakeHfDatasetLoader::load_records(config)
            .await
            .expect("mapping")
            .to_vec()
    }

    /// The mapped records parsed back into rows, for content assertions.
    async fn parsed_records(config: &LoadConfig) -> Vec<Value> {
        mapped_records(config)
            .await
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).expect("record is JSON"))
            .collect()
    }

    /// A realistic agent trajectory: a system prompt, two tool-using assistant
    /// turns separated by recorded tool results, the request's tool schemas,
    /// and an extra body. The `max_tokens` in `extra` resolves the output
    /// length, as it does for a real corpus.
    fn agent_trajectory_fixture() -> Vec<Value> {
        vec![serde_json::json!({
            "session_id": "agent-7f3c",
            "messages": [
                {"role": "system", "content": "You are a filesystem agent."},
                {"role": "user", "content": "List /etc and read the hostname."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "ls", "arguments": "{\"path\":\"/etc\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "hostname\nhosts"},
                {"role": "assistant", "content": "The directory holds hostname and hosts."},
                {"role": "user", "content": "read the hostname"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_2", "type": "function",
                     "function": {"name": "cat", "arguments": "{\"path\":\"/etc/hostname\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_2", "content": "bench-node-01"},
                {"role": "assistant", "content": "The hostname is bench-node-01."}
            ],
            "tools": [
                {"type": "function", "function": {"name": "ls", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "cat", "parameters": {"type": "object"}}}
            ],
            "extra": {"temperature": 0.0, "max_tokens": 256}
        })]
    }

    /// Every boundary sits the same distance from the previous one and every
    /// message has the same serialized length, so all records carry prefixes
    /// that differ only in content. A prefix that is reused across records,
    /// advanced one boundary early, or advanced one boundary late therefore
    /// shows up as the wrong messages rather than as a length difference.
    fn equal_length_trajectory() -> Vec<Value> {
        let roles = [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
        ];
        let messages: Vec<Value> = roles
            .iter()
            .enumerate()
            .map(|(index, role)| {
                serde_json::json!({"role": role, "content": format!("m{index:05}")})
            })
            .collect();
        vec![serde_json::json!({
            "session_id": "even-depth",
            "messages": messages,
            "output_length": 8,
        })]
    }

    /// Each record carries exactly its own boundary's prefix: the same
    /// messages, in the same order, and nothing after the boundary.
    #[tokio::test]
    async fn each_record_carries_its_own_prefix() {
        for rows in [agent_trajectory_fixture(), equal_length_trajectory()] {
            let config = config_with(rows.clone(), serde_json::json!({}));
            let records = parsed_records(&config).await;
            let trajectory = rows[0]["messages"].as_array().expect("messages").clone();
            let boundaries: Vec<usize> = trajectory
                .iter()
                .enumerate()
                .filter(|(_, message)| message["role"] == "assistant")
                .map(|(index, _)| index)
                .collect();
            assert_eq!(records.len(), boundaries.len());
            for (record, boundary) in records.iter().zip(&boundaries) {
                assert_eq!(
                    record["messages"],
                    Value::Array(trajectory[..*boundary].to_vec()),
                    "record for boundary {boundary} carries the wrong prefix"
                );
                assert_eq!(record["session_id"], rows[0]["session_id"]);
                assert_eq!(record["assistant_responses"], "recorded");
            }
        }
    }

    /// Digest of the records the agent fixture maps to.
    const AGENT_TRAJECTORY_DIGEST: &str =
        "f4aabcd992a4cb2a7a78cc2246340f95bdf82cd1880dff593a483cf61d203800";
    /// Digest of the records the equal-depth fixture maps to.
    const EQUAL_LENGTH_DIGEST: &str =
        "3c72e8334fa7b04c154aa3eac34643366d7e279a0d91ae6dda99ac971ba9bb3a";

    /// The mapped bytes — content, ordering, and field order — are pinned for
    /// both fixtures. The digests pin the mapped bytes (content, ordering and
    /// field order), not how they are built, so a change here means the
    /// per-boundary content moved.
    #[tokio::test]
    async fn mapped_record_digests_are_pinned() {
        let agent = mapped_records(&config_with(
            agent_trajectory_fixture(),
            serde_json::json!({}),
        ))
        .await;
        let equal = mapped_records(&config_with(
            equal_length_trajectory(),
            serde_json::json!({}),
        ))
        .await;
        assert_eq!(
            (
                blake3::hash(&agent).to_hex().to_string(),
                blake3::hash(&equal).to_hex().to_string()
            ),
            (
                AGENT_TRAJECTORY_DIGEST.to_owned(),
                EQUAL_LENGTH_DIGEST.to_owned()
            ),
            "mapped record digests moved"
        );
    }

    /// One trajectory of `message_count` messages, every second one an
    /// assistant boundary, each message the same size.
    fn long_trajectory(message_count: usize) -> Vec<Value> {
        let messages: Vec<Value> = (0..message_count)
            .map(|index| {
                let role = if index % 2 == 0 { "user" } else { "assistant" };
                serde_json::json!({
                    "role": role,
                    "content": format!("{index:06}:{}", "x".repeat(56)),
                })
            })
            .collect();
        vec![serde_json::json!({
            "session_id": "long-trajectory",
            "messages": messages,
            "output_length": 32,
        })]
    }

    /// Allocations the mapping stage makes for one `message_count` trajectory.
    async fn mapping_allocations(message_count: usize) -> u64 {
        let config = config_with(long_trajectory(message_count), serde_json::json!({}));
        let probe = AllocationProbe::start();
        let records = MooncakeHfDatasetLoader::load_records(&config)
            .await
            .expect("mapping");
        let sample = probe.finish();
        assert!(!records.is_empty(), "the mapping must produce records");
        sample.allocation_count
    }

    /// One long trajectory is where a per-boundary prefix copy dominates: the
    /// A per-boundary `messages[..index].to_vec()` would deep-clone every preceding
    /// message at every assistant turn, allocating quadratically in
    /// trajectory length. Four times the messages must not approach sixteen
    /// times the allocations — a quadratic prefix copy lands near 16x, while
    /// serializing each message once lands near 4x.
    #[tokio::test]
    async fn a_long_trajectory_does_not_copy_its_prefix_quadratically() {
        let short = mapping_allocations(128).await;
        let long = mapping_allocations(512).await;
        // The allocation receipt, visible under `--nocapture`: the ratio, not
        // either count, is what this test asserts.
        eprintln!("mooncake_hf mapping allocations: {short} at 128 messages, {long} at 512");
        assert!(
            short > 0,
            "the allocation probe must actually count allocations"
        );
        assert!(
            long < short * 6,
            "mapping allocations grew from {short} to {long} for 4x the messages: \
             the per-boundary prefix is being copied again"
        );
    }
}
