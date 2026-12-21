// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-exact serde schema for the Weka KV-cache-tester agentic coding trace
//! format.
//!
//! Each trace file is one JSON object; `requests` is an ordered list interleaving
//! normal API calls (`type: "n"`), streaming API calls (`type: "s"`), and
//! subagent markers (`type: "subagent"`) with their own nested request lists.
//! The Python models use `extra="forbid"`, mirrored here with
//! `deny_unknown_fields`. Python's `populate_by_name=True` accepts either the
//! short wire alias (`in`/`out`) or the long field name
//! (`input_length`/`output_length`); both are accepted here too via
//! `#[serde(rename = ..., alias = ...)]`.

use serde::{Deserialize, Deserializer};

/// Apply model float admission after any source-format transformations.
pub(crate) fn parse_authored_timing(token: &str) -> Result<f64, &'static str> {
    if token.starts_with('"') {
        let value: String = serde_json::from_str(token).map_err(|_| "invalid timing string")?;
        let value = value.trim();
        if value.starts_with('_') || value.ends_with('_') || value.contains("__") {
            return Err("invalid timing string");
        }
        return if value.contains('_') {
            value.replace('_', "").parse::<f64>()
        } else {
            value.parse::<f64>()
        }
        .map_err(|_| "invalid timing string");
    }
    match token {
        "true" => return Ok(1.0),
        "false" | "-0" => return Ok(0.0),
        _ => {}
    }
    let value = token
        .parse::<f64>()
        .map_err(|_| "expected a timing number")?;
    // Strict authored JSON rejects overflowing numeric tokens. Quoted Pydantic
    // scalars have different admission rules; existing timeline/duration owners
    // retain responsibility for rejecting or normalizing non-finite values.
    if !value.is_finite() {
        return Err("timing JSON number is outside the finite range");
    }
    Ok(value)
}

fn deserialize_timing_float<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let raw = Box::<serde_json::value::RawValue>::deserialize(deserializer)?;
    parse_authored_timing(raw.get()).map_err(serde::de::Error::custom)
}

fn deserialize_optional_timing_float<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    Option::<Box<serde_json::value::RawValue>>::deserialize(deserializer)?
        .map(|raw| parse_authored_timing(raw.get()))
        .transpose()
        .map_err(serde::de::Error::custom)
}

/// Request coordinates and field within one source trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimingFieldPath {
    pub(crate) outer_index: usize,
    pub(crate) inner_index: Option<usize>,
    pub(crate) field: &'static str,
}

type TimingDecoder<'a> = dyn FnMut(TimingFieldPath, &str) -> Result<Option<f64>, String> + 'a;

fn decode_authored_timing(_: TimingFieldPath, token: &str) -> Result<Option<f64>, String> {
    if token == "null" {
        Ok(None)
    } else {
        parse_authored_timing(token)
            .map(Some)
            .map_err(str::to_owned)
    }
}

fn decode_optional_timing(
    value: Present<Option<Box<serde_json::value::RawValue>>>,
    path: TimingFieldPath,
    decode: &mut TimingDecoder<'_>,
) -> Option<Option<f64>> {
    match value.0.flatten() {
        Some(raw) => decode(path, raw.get()).ok(),
        None => Some(None),
    }
}

fn validate_nonnegative_input_length(value: i64) -> Result<i64, String> {
    if value < 0 {
        return Err(format!("input_length must be >= 0, got {value}"));
    }
    Ok(value)
}

fn deserialize_input_length<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
    validate_nonnegative_input_length(i64::deserialize(deserializer)?)
        .map_err(serde::de::Error::custom)
}

/// One normal (`type: "n"`) API call in a Weka trace.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WekaNormalRequest {
    /// Request timestamp in seconds from conversation start.
    #[serde(deserialize_with = "deserialize_timing_float")]
    pub t: f64,
    /// Model identifier for this request.
    pub model: String,
    /// Input token count (wire key `in`, also accepted as `input_length`; must be nonnegative).
    #[serde(
        rename = "in",
        alias = "input_length",
        deserialize_with = "deserialize_input_length"
    )]
    pub input_length: i64,
    /// Output token count (wire key `out`, also accepted as `output_length`).
    #[serde(rename = "out", alias = "output_length")]
    pub output_length: i64,
    /// KV-cache block hash IDs.
    #[serde(default)]
    pub hash_ids: Vec<i128>,
    /// Content-type annotations for input.
    #[serde(default)]
    pub input_types: Vec<String>,
    /// Content-type annotations for output.
    #[serde(default)]
    pub output_types: Vec<String>,
    /// Stop reason: `""`, `"tool_use"`, `"end_turn"`.
    #[serde(default)]
    pub stop: String,
    /// Server processing time in seconds.
    #[serde(default, deserialize_with = "deserialize_optional_timing_float")]
    pub api_time: Option<f64>,
    /// Client delay in seconds before this request.
    #[serde(default, deserialize_with = "deserialize_optional_timing_float")]
    pub think_time: Option<f64>,
}

/// One streaming (`type: "s"`) API call. Structurally identical to
/// [`WekaNormalRequest`] plus an optional recorded time-to-first-token.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WekaStreamingRequest {
    /// Request timestamp in seconds from conversation start.
    #[serde(deserialize_with = "deserialize_timing_float")]
    pub t: f64,
    /// Model identifier for this request.
    pub model: String,
    /// Input token count (wire key `in`, also accepted as `input_length`; must be nonnegative).
    #[serde(
        rename = "in",
        alias = "input_length",
        deserialize_with = "deserialize_input_length"
    )]
    pub input_length: i64,
    /// Output token count (wire key `out`, also accepted as `output_length`).
    #[serde(rename = "out", alias = "output_length")]
    pub output_length: i64,
    /// KV-cache block hash IDs.
    #[serde(default)]
    pub hash_ids: Vec<i128>,
    /// Content-type annotations for input.
    #[serde(default)]
    pub input_types: Vec<String>,
    /// Content-type annotations for output.
    #[serde(default)]
    pub output_types: Vec<String>,
    /// Stop reason: `""`, `"tool_use"`, `"end_turn"`.
    #[serde(default)]
    pub stop: String,
    /// Server processing time in seconds.
    #[serde(default, deserialize_with = "deserialize_optional_timing_float")]
    pub api_time: Option<f64>,
    /// Client delay in seconds before this request.
    #[serde(default, deserialize_with = "deserialize_optional_timing_float")]
    pub think_time: Option<f64>,
    /// Recorded time-to-first-token in seconds.
    #[serde(default, deserialize_with = "deserialize_optional_timing_float")]
    pub ttft: Option<f64>,
}

/// An inner request of a subagent: a normal or streaming API call (never a
/// nested subagent).
#[derive(Debug, Clone)]
pub enum WekaInnerRequest {
    /// Normal inner call.
    Normal(WekaNormalRequest),
    /// Streaming inner call.
    Streaming(WekaStreamingRequest),
}

impl<'de> Deserialize<'de> for WekaInnerRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (tag, json) = deserialize_tagged_request(deserializer)?;
        match tag.as_str() {
            "n" => serde_json::from_str(&json)
                .map(WekaInnerRequest::Normal)
                .map_err(serde::de::Error::custom),
            "s" => serde_json::from_str(&json)
                .map(WekaInnerRequest::Streaming)
                .map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::unknown_variant(other, &["n", "s"])),
        }
    }
}

/// A `type: "subagent"` marker with its nested inner requests. The parent's next
/// request in the outer list is understood to occur after this subagent
/// completes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WekaSubagentEntry {
    /// Spawn timestamp in seconds from conversation start.
    #[serde(deserialize_with = "deserialize_timing_float")]
    pub t: f64,
    /// Opaque subagent identifier, e.g. `"agent_001"`.
    pub agent_id: String,
    /// Subagent type, e.g. `"Explore"`.
    pub subagent_type: String,
    /// Wall-clock duration; `None` for `status = "async_launched"`.
    #[serde(default)]
    pub duration_ms: Option<i64>,
    /// Total tokens across inner requests; `None` for `async_launched`.
    #[serde(default)]
    pub total_tokens: Option<i64>,
    /// Tool calls made by the subagent; `None` for `async_launched`.
    #[serde(default)]
    pub tool_use_count: Option<i64>,
    /// `"completed"` or another terminal status.
    pub status: String,
    /// Inner requests (normal or streaming API calls).
    pub requests: Vec<WekaInnerRequest>,
    /// Models used by the subagent.
    pub models: Vec<String>,
    /// Subagent's tools prefix token count.
    #[serde(default)]
    pub tool_tokens: i64,
    /// Subagent's system prefix token count.
    #[serde(default)]
    pub system_tokens: i64,
}

/// An entry in a trace's top-level `requests` list.
#[derive(Debug, Clone)]
pub enum WekaRequest {
    /// Normal top-level API call.
    Normal(WekaNormalRequest),
    /// Streaming top-level API call.
    Streaming(WekaStreamingRequest),
    /// Subagent marker with nested inner requests.
    Subagent(WekaSubagentEntry),
}

impl<'de> Deserialize<'de> for WekaRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (tag, json) = deserialize_tagged_request(deserializer)?;
        match tag.as_str() {
            "n" => serde_json::from_str(&json)
                .map(WekaRequest::Normal)
                .map_err(serde::de::Error::custom),
            "s" => serde_json::from_str(&json)
                .map(WekaRequest::Streaming)
                .map_err(serde::de::Error::custom),
            "subagent" => serde_json::from_str(&json)
                .map(WekaRequest::Subagent)
                .map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["n", "s", "subagent"],
            )),
        }
    }
}

/// Read a `type`-tagged Weka request object and split off its discriminant,
/// returning the remaining fields re-encoded as a standalone JSON object.
///
/// The derived `#[serde(tag = "type")]` implementation buffers the object
/// through serde's private `Content` type before re-dispatching to the named
/// variant, and that buffer has no `i128` support --
/// every variant here carries a `Vec<i128>` hash-ids field. Buffering through
/// `serde_json::Value` instead would decode `i128` too, but `Value::Number`
/// itself caps at `u64`/`f64` and silently rounds a genuinely 128-bit hash id
/// to a float. Buffering each field as a [`RawValue`](serde_json::value::RawValue)
/// keeps its exact source bytes untouched -- including the digits of a hash id
/// past `u64::MAX` -- so precision survives the round trip through this
/// function and the caller's direct re-parse of the returned JSON text.
fn deserialize_tagged_request<'de, D>(deserializer: D) -> Result<(String, String), D::Error>
where
    D: Deserializer<'de>,
{
    let mut fields: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
        Deserialize::deserialize(deserializer)?;
    let tag = match fields.remove("type") {
        Some(raw) => serde_json::from_str::<String>(raw.get())
            .map_err(|error| serde::de::Error::custom(format!("field `type`: {error}")))?,
        None => return Err(serde::de::Error::missing_field("type")),
    };
    let json = serde_json::to_string(&fields).map_err(serde::de::Error::custom)?;
    Ok((tag, json))
}

/// Hash-ID namespace scope. The v1 loader supports only `"local"` (per-trace
/// hashes); `"global"` cross-trace sharing is rejected at schema level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HashIdScope {
    /// Per-trace hash namespace.
    Local,
}

/// A single Weka trace file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WekaTrace {
    /// Trace identifier (session ID).
    pub id: String,
    /// Models used in the trace.
    pub models: Vec<String>,
    /// Cache block size in tokens (must be `> 0`).
    #[serde(deserialize_with = "deserialize_positive_block_size")]
    pub block_size: i64,
    /// Hash-ID namespace scope (`"local"` only).
    pub hash_id_scope: HashIdScope,
    /// Tools prefix token count.
    #[serde(default)]
    pub tool_tokens: i64,
    /// System prefix token count.
    #[serde(default)]
    pub system_tokens: i64,
    /// Interleaved normal/streaming requests and subagent markers.
    pub requests: Vec<WekaRequest>,
    /// Optional trace-level summary; opaque.
    #[serde(default)]
    pub totals: Option<serde_json::Value>,
}

/// Rejects non-positive `block_size`, matching the Python `Field(gt=0, ...)`
/// constraint on `WekaTrace.block_size`.
fn deserialize_positive_block_size<'de, D>(deserializer: D) -> Result<i64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = i64::deserialize(deserializer)?;
    if value <= 0 {
        return Err(serde::de::Error::custom(format!(
            "block_size must be > 0, got {value}"
        )));
    }
    Ok(value)
}

// Successful JSON input can decode hash vectors directly, without serde's
// internally tagged Content buffer or a field-wise RawValue map. Presence is
// retained even for null optional values so variant-only fields stay forbidden.
struct Present<T>(Option<T>);

impl<T> Default for Present<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Present<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        T::deserialize(deserializer).map(|value| Self(Some(value)))
    }
}

fn validate_present_input_length(value: Present<i64>) -> Result<Present<i64>, String> {
    if let Some(raw) = value.0 {
        validate_nonnegative_input_length(raw)?;
    }
    Ok(value)
}

fn deserialize_present_input_length<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Present<i64>, D::Error> {
    validate_present_input_length(Present::deserialize(deserializer)?)
        .map_err(serde::de::Error::custom)
}

// deserialize_map is essential here: derived struct Deserialize also accepts
// positional arrays, but the established request decoder requires an object.
struct DirectRequest(DirectRequestFields);

impl<'de> Deserialize<'de> for DirectRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = DirectRequest;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a WEKA request object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                DirectRequestFields::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(DirectRequest)
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

impl DirectRequest {
    fn into_request(
        self,
        outer_index: usize,
        inner_index: Option<usize>,
        decode: &mut TimingDecoder<'_>,
    ) -> Option<WekaRequest> {
        self.0.into_request(outer_index, inner_index, decode)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DirectRequestFields {
    #[serde(rename = "type")]
    kind: String,
    t: Box<serde_json::value::RawValue>,
    #[serde(default)]
    model: Present<String>,
    #[serde(
        default,
        rename = "in",
        alias = "input_length",
        deserialize_with = "deserialize_present_input_length"
    )]
    input_length: Present<i64>,
    #[serde(default, rename = "out", alias = "output_length")]
    output_length: Present<i64>,
    #[serde(default)]
    hash_ids: Present<Vec<i128>>,
    #[serde(default)]
    input_types: Present<Vec<String>>,
    #[serde(default)]
    output_types: Present<Vec<String>>,
    #[serde(default)]
    stop: Present<String>,
    #[serde(default)]
    api_time: Present<Option<Box<serde_json::value::RawValue>>>,
    #[serde(default)]
    think_time: Present<Option<Box<serde_json::value::RawValue>>>,
    #[serde(default)]
    ttft: Present<Option<Box<serde_json::value::RawValue>>>,
    #[serde(default)]
    agent_id: Present<String>,
    #[serde(default)]
    subagent_type: Present<String>,
    #[serde(default)]
    duration_ms: Present<Option<i64>>,
    #[serde(default)]
    total_tokens: Present<Option<i64>>,
    #[serde(default)]
    tool_use_count: Present<Option<i64>>,
    #[serde(default)]
    status: Present<String>,
    #[serde(default)]
    requests: Present<Vec<DirectRequest>>,
    #[serde(default)]
    models: Present<Vec<String>>,
    #[serde(default)]
    tool_tokens: Present<i64>,
    #[serde(default)]
    system_tokens: Present<i64>,
}

impl DirectRequestFields {
    fn into_request(
        self,
        outer_index: usize,
        inner_index: Option<usize>,
        decode: &mut TimingDecoder<'_>,
    ) -> Option<WekaRequest> {
        let allow_subagent = inner_index.is_none();
        let path = |field| TimingFieldPath {
            outer_index,
            inner_index,
            field,
        };
        let t = decode(path("t"), self.t.get()).ok()??;
        if self.kind == "subagent" {
            if !allow_subagent
                || self.model.0.is_some()
                || self.input_length.0.is_some()
                || self.output_length.0.is_some()
                || self.hash_ids.0.is_some()
                || self.input_types.0.is_some()
                || self.output_types.0.is_some()
                || self.stop.0.is_some()
                || self.api_time.0.is_some()
                || self.think_time.0.is_some()
                || self.ttft.0.is_some()
            {
                return None;
            }
            let requests = self
                .requests
                .0?
                .into_iter()
                .enumerate()
                .map(|(inner_index, request)| {
                    match request.into_request(outer_index, Some(inner_index), decode)? {
                        WekaRequest::Normal(request) => Some(WekaInnerRequest::Normal(request)),
                        WekaRequest::Streaming(request) => {
                            Some(WekaInnerRequest::Streaming(request))
                        }
                        WekaRequest::Subagent(_) => None,
                    }
                })
                .collect::<Option<Vec<_>>>()?;
            return Some(WekaRequest::Subagent(WekaSubagentEntry {
                t,
                agent_id: self.agent_id.0?,
                subagent_type: self.subagent_type.0?,
                duration_ms: self.duration_ms.0.unwrap_or_default(),
                total_tokens: self.total_tokens.0.unwrap_or_default(),
                tool_use_count: self.tool_use_count.0.unwrap_or_default(),
                status: self.status.0?,
                requests,
                models: self.models.0?,
                tool_tokens: self.tool_tokens.0.unwrap_or_default(),
                system_tokens: self.system_tokens.0.unwrap_or_default(),
            }));
        }
        let streaming = match self.kind.as_str() {
            "n" if self.ttft.0.is_none() => false,
            "s" => true,
            _ => return None,
        };
        if self.agent_id.0.is_some()
            || self.subagent_type.0.is_some()
            || self.duration_ms.0.is_some()
            || self.total_tokens.0.is_some()
            || self.tool_use_count.0.is_some()
            || self.status.0.is_some()
            || self.requests.0.is_some()
            || self.models.0.is_some()
            || self.tool_tokens.0.is_some()
            || self.system_tokens.0.is_some()
        {
            return None;
        }
        let model = self.model.0?;
        let input_length = self.input_length.0?;
        let output_length = self.output_length.0?;
        let hash_ids = self.hash_ids.0.unwrap_or_default();
        let input_types = self.input_types.0.unwrap_or_default();
        let output_types = self.output_types.0.unwrap_or_default();
        let stop = self.stop.0.unwrap_or_default();
        let api_time = decode_optional_timing(self.api_time, path("api_time"), decode)?;
        let think_time = decode_optional_timing(self.think_time, path("think_time"), decode)?;
        if streaming {
            Some(WekaRequest::Streaming(WekaStreamingRequest {
                t,
                model,
                input_length,
                output_length,
                hash_ids,
                input_types,
                output_types,
                stop,
                api_time,
                think_time,
                ttft: decode_optional_timing(self.ttft, path("ttft"), decode)?,
            }))
        } else {
            Some(WekaRequest::Normal(WekaNormalRequest {
                t,
                model,
                input_length,
                output_length,
                hash_ids,
                input_types,
                output_types,
                stop,
                api_time,
                think_time,
            }))
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DirectTrace {
    id: String,
    models: Vec<String>,
    #[serde(deserialize_with = "deserialize_positive_block_size")]
    block_size: i64,
    hash_id_scope: HashIdScope,
    #[serde(default)]
    tool_tokens: i64,
    #[serde(default)]
    system_tokens: i64,
    requests: Vec<DirectRequest>,
    #[serde(default)]
    totals: Option<serde_json::Value>,
}

impl DirectTrace {
    fn into_trace(self, decode: &mut TimingDecoder<'_>) -> Option<WekaTrace> {
        let requests = self
            .requests
            .into_iter()
            .enumerate()
            .map(|(outer_index, request)| request.into_request(outer_index, None, decode))
            .collect::<Option<Vec<_>>>()?;
        Some(WekaTrace {
            id: self.id,
            models: self.models,
            block_size: self.block_size,
            hash_id_scope: self.hash_id_scope,
            tool_tokens: self.tool_tokens,
            system_tokens: self.system_tokens,
            requests,
            totals: self.totals,
        })
    }
}

impl WekaTrace {
    /// Parse a trace from JSON bytes, rejecting unknown fields and non-`local`
    /// hash scope (matching the Python pydantic `extra="forbid"` contract).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        if let Ok(trace) = Self::from_json_bytes_with_timing(bytes, &mut decode_authored_timing) {
            return Ok(trace);
        }
        // Preserve the established strict decoder's diagnostics, field ordering,
        // duplicate-key behavior, and source columns for every unsupported or
        // rejected shape. Nothing is admitted on a failed direct parse.
        serde_json::from_slice(bytes)
    }

    /// Resolve original timing tokens directly into typed values, retaining
    /// strict non-timing decoding and integer hash precision. Source preparation
    /// must finish before invoking this source-sensitive decoder.
    pub(crate) fn from_json_bytes_with_timing(
        bytes: &[u8],
        decode: &mut TimingDecoder<'_>,
    ) -> Result<Self, serde_json::Error> {
        let direct = serde_json::from_slice::<DirectTrace>(bytes)?;
        let mut error = None;
        let trace = direct.into_trace(&mut |path, token| {
            decode(path, token).inspect_err(|message| error = Some(message.clone()))
        });
        trace.ok_or_else(|| {
            <serde_json::Error as serde::de::Error>::custom(
                error.unwrap_or_else(|| "invalid WEKA request shape or required timing".to_owned()),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL_MARKER: &str = "model-value-must-not-be-echoed";

    fn trace_json(kind: &str, input_length: &str, output_length: &str) -> Vec<u8> {
        format!(
            r#"{{"id":"trace","models":["{MODEL_MARKER}"],"block_size":16,"hash_id_scope":"local","requests":[{{"type":"{kind}","t":0,"model":"{MODEL_MARKER}","in":{input_length},"out":{output_length},"hash_ids":[]}}]}}"#
        )
        .into_bytes()
    }

    fn decode_both(bytes: &[u8]) -> [Result<WekaTrace, serde_json::Error>; 2] {
        [
            WekaTrace::from_json_bytes(bytes),
            WekaTrace::from_json_bytes_with_timing(bytes, &mut decode_authored_timing),
        ]
    }

    fn assert_request_lengths(trace: &WekaTrace, input_length: i64, output_length: i64) {
        let actual = match &trace.requests[0] {
            WekaRequest::Normal(request) => (request.input_length, request.output_length),
            WekaRequest::Streaming(request) => (request.input_length, request.output_length),
            WekaRequest::Subagent(_) => panic!("expected a leaf request"),
        };
        assert_eq!(actual, (input_length, output_length));
    }

    #[test]
    fn negative_input_lengths_fail_closed_in_both_decoders() {
        let min = i64::MIN.to_string();
        for kind in ["n", "s"] {
            for rejected in ["-17", min.as_str()] {
                let bytes = trace_json(kind, rejected, "1");
                let expected = format!("input_length must be >= 0, got {rejected}");
                for result in decode_both(&bytes) {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains(&expected),
                        "{kind}: expected {expected:?} in {error:?}"
                    );
                    assert!(
                        !error.contains(MODEL_MARKER),
                        "diagnostic echoed unrelated source content: {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn out_of_range_input_lengths_fail_closed_in_both_decoders() {
        for kind in ["n", "s"] {
            for rejected in ["9223372036854775808", "-9223372036854775809"] {
                let bytes = trace_json(kind, rejected, "1");
                for result in decode_both(&bytes) {
                    assert!(
                        result.is_err(),
                        "{kind} accepted out-of-range input length {rejected}"
                    );
                }
            }
        }
    }

    #[test]
    fn nonnegative_input_length_boundaries_remain_valid() {
        let max = i64::MAX.to_string();
        for kind in ["n", "s"] {
            for (input, output) in [
                ("0", "0"),
                ("15", "1"),
                ("16", max.as_str()),
                (max.as_str(), max.as_str()),
            ] {
                let bytes = trace_json(kind, input, output);
                let expected_input = input.parse::<i64>().unwrap();
                let expected_output = output.parse::<i64>().unwrap();
                for trace in decode_both(&bytes) {
                    let trace = trace.unwrap();
                    assert_request_lengths(&trace, expected_input, expected_output);
                }
            }
        }
    }
}
