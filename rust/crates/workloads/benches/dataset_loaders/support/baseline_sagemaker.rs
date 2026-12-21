// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference `SageMakerDataCaptureComposer::compose` and
//! `SageMakerDataCaptureDatasetLoader::load`, kept verbatim so one bench binary
//! can run the baseline and the shipped path in the same process and alternate
//! them per iteration.
//!
//! [`compose`] is a copy of `aiperf-workloads`'s dataset trace loader's
//! `SageMakerDataCaptureComposer::compose` as it stood before the
//! single-decode/validate change; [`load_rows`] is a copy of the loader's `load`
//! as it stood before the typed-line decode. A copy is only trustworthy if it
//! reproduces the shipped output exactly, so the bench asserts on every measured
//! iteration that both legs produce the same dataset checksum. A mis-copied
//! baseline therefore fails the run instead of silently reporting a fabricated
//! delta.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use aiperf_core::endpoints::extract_payload;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::loader::{DatasetSource, RawRow, TypedRowPayload, jsonl_rows};
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, Turn};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use chrono::{DateTime, NaiveDateTime};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use aiperf_workloads::dataset::loaders::compose::{ComposeConfig, SessionIdGenerator};

/// Reference loader: decode every capture line into a `Value`, then
/// decode the captured request into a second `Value`.
///
/// The offset window, `max_input_tokens` cap, and the sort are omitted: the
/// bench loads with a default `LoadConfig`, where all three are no-ops. The
/// checksum assertion covers the omission.
pub fn load_rows(source: &DatasetSource) -> Result<Vec<RawRow>> {
    let raw_rows = match source {
        DatasetSource::Path(path) if path.is_dir() => {
            let mut files = recursive_jsonl(path)?;
            files.sort();
            let mut rows = Vec::new();
            for file in files {
                rows.extend(jsonl_rows(&DatasetSource::Path(file))?);
            }
            rows
        }
        source => jsonl_rows(source)?,
    };
    let mut decoded = Vec::<(f64, RawRow)>::new();
    for row in raw_rows {
        let capture = parse_capture(&row.value, &row.origin)?;
        decoded.push((
            capture.timestamp_ms,
            RawRow {
                source_scope: None,
                value: capture.value,
                wire: Some(capture.input_wire),
                session_id: None,
                group_key: None,
                typed: None,
                origin: row.origin,
            },
        ));
    }
    let start = decoded
        .iter()
        .map(|(timestamp, _)| *timestamp)
        .reduce(f64::min)
        .unwrap_or(0.0);
    for (timestamp, row) in &mut decoded {
        *timestamp -= start;
        row.value
            .as_object_mut()
            .expect("capture parser returns object")
            .insert("timestamp".into(), Value::from(*timestamp));
    }
    decoded.sort_by(|left, right| left.0.total_cmp(&right.0));
    Ok(decoded.into_iter().map(|(_, row)| row).collect())
}

fn recursive_jsonl(path: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in std::fs::read_dir(path)? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("jsonl") {
                files.push(path);
            }
        }
    }
    Ok(files)
}

struct ParsedCapture {
    timestamp_ms: f64,
    input_wire: Bytes,
    value: Value,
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
    let input: Value = serde_json::from_slice(&input_wire).map_err(|error| {
        DatasetError::Validation(format!("{origin}: invalid captured request JSON: {error}"))
    })?;
    if !input.get("messages").is_some_and(Value::is_array) {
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
    let output_length = input
        .get("max_tokens")
        .filter(|value| !value.is_null())
        .or_else(|| input.get("max_completion_tokens"))
        .and_then(Value::as_u64);
    Ok(ParsedCapture {
        timestamp_ms,
        input_wire,
        value: serde_json::json!({
            "timestamp": timestamp_ms,
            "input_length": input_length,
            "output_length": output_length,
        }),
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

fn parse_iso8601_ms(value: &str) -> std::result::Result<f64, String> {
    if let Ok(datetime) = DateTime::parse_from_rfc3339(value) {
        return Ok(datetime.timestamp_micros() as f64 / 1_000.0);
    }
    let naive = NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f")
        .map_err(|error| error.to_string())?;
    Ok(naive.and_utc().timestamp_micros() as f64 / 1_000.0)
}

/// Reference composer: decode each borrowed `RawValue` into its own
/// validation `Value` and evaluate the token-count fallback eagerly.
pub fn compose(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::with_capacity(rows.len());
    for row in rows {
        // The loader hands the three capture scalars over typed; a row without
        // that payload keeps the generic `value` read. This is the reference for
        // the composer's token ledger, not the loader handoff.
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
        let raw: CapturedInputRaw<'_> = serde_json::from_slice(&wire)?;
        let messages = raw.messages.ok_or_else(|| {
            DatasetError::Validation(format!("{}: captured input has no messages", row.origin))
        })?;
        validate_raw_array(Some(messages), "messages", &row.origin)?;
        validate_raw_array(raw.tools, "tools", &row.origin)?;
        let messages_handle =
            segments.intern_raw(Bytes::copy_from_slice(messages.get().as_bytes()))?;
        let tools_handle = raw
            .tools
            .map(|tools| segments.intern_raw(Bytes::copy_from_slice(tools.get().as_bytes())))
            .transpose()?;
        let body: Value = serde_json::from_slice(&wire)?;
        let extracted = extract_payload(&body);
        let input_tokens =
            recorded_input_tokens.unwrap_or(input_tokens_excluding_tools(&extracted, tokenizer)?);
        let tool_tokens = extracted
            .tool_texts
            .iter()
            .try_fold(0_u64, |count, text| add_tokens(count, text, tokenizer))?;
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

#[derive(Debug, Deserialize)]
struct CapturedInputRaw<'a> {
    #[serde(default, borrow)]
    messages: Option<&'a RawValue>,
    #[serde(default, borrow)]
    tools: Option<&'a RawValue>,
}

fn validate_raw_array(
    value: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
) -> Result<()> {
    if let Some(value) = value {
        let decoded: Value = serde_json::from_str(value.get()).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid {field} JSON: {error}"))
        })?;
        if !decoded.is_array() || decoded.as_array().is_some_and(Vec::is_empty) {
            return Err(DatasetError::Validation(format!(
                "{origin}: {field} must be a non-empty array"
            )));
        }
    }
    Ok(())
}

fn input_tokens_excluding_tools(
    extracted: &aiperf_core::endpoints::models::ExtractedPayload,
    tokenizer: &dyn TextTokenizer,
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
        count = add_tokens(count, text, tokenizer)?;
    }
    Ok(count)
}

fn add_tokens(count: u64, text: &str, tokenizer: &dyn TextTokenizer) -> Result<u64> {
    count
        .checked_add(tokenizer.encode(text)?.len() as u64)
        .ok_or_else(|| DatasetError::Validation("trace token count overflowed u64".into()))
}

fn cap_output(value: Option<u32>, cap: Option<u32>) -> Option<u32> {
    match (value, cap) {
        (Some(value), Some(cap)) => Some(value.min(cap)),
        (value, _) => value,
    }
}
