// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed Dynamo request-trace record schema with ignored forward fields.

use std::borrow::Cow;
use std::fmt;

use num_bigint::BigInt;
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::graph::recorded_trace::RecordedTraceError;
use crate::graph::recorded_trace::scalar;

/// One trace line captured in a single decode: the tolerant [`Value`] tree plus
/// the untouched `input_sequence_hashes` tokens.
///
/// Dynamo `input_sequence_hashes` routinely exceed `u64::MAX`, so they are kept
/// as raw JSON tokens and coerced through
/// `scalar::hash_i128_from_raw_text` rather than the lossy `Value` number path.
/// Capturing them in the same decode that builds the tree means a line is never
/// tokenized twice, and the tokens borrow the line text, so a replay costs one
/// `Vec` instead of one boxed [`RawValue`] per hash. The hash array itself is
/// never rebuilt into the tree: typed validation only observes its length, which
/// the capture records as a count. Every field outside the
/// hash path decodes exactly as [`Value`]'s own visitor does; a shape this
/// capture does not model (a non-object line, or a `request`/`event`/`replay`/
/// `input_sequence_hashes` that is neither an object nor null) fails the decode
/// and [`capture_record`] falls back to the two-step path, so those diagnostics
/// and their precedence are unchanged.
struct CapturedRecord<'a> {
    value: Value,
    hashes: Vec<&'a RawValue>,
}

impl<'de: 'a, 'a> Deserialize<'de> for CapturedRecord<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(CapturedRecordVisitor)
    }
}

struct CapturedRecordVisitor;

impl<'de> Visitor<'de> for CapturedRecordVisitor {
    type Value = CapturedRecord<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo trace record object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut object = Map::new();
        // `Some(None)` is a `request` that carries no replay. The envelope
        // fallback applies only when `request` is absent, matching
        // `request.or_else(event.request).and_then(replay)`.
        let mut request: Option<Option<Vec<&'de RawValue>>> = None;
        let mut event_request: Option<Vec<&'de RawValue>> = None;
        // The structural fallback decodes these through derived structs, which
        // reject a repeated modeled field. Failing the capture on the same
        // keys routes the line back through that decode, so a duplicate keeps
        // base's `invalid structure: duplicate field ...` diagnostic instead
        // of silently letting the last occurrence win.
        let mut request_seen = false;
        let mut event_seen = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "request" {
                if request_seen {
                    return Err(de::Error::duplicate_field("request"));
                }
                request_seen = true;
                match map.next_value::<Option<CapturedRequest<'de>>>()? {
                    Some(captured) => {
                        object.insert(key, captured.value);
                        request = Some(captured.hashes);
                    }
                    None => {
                        object.insert(key, Value::Null);
                        request = None;
                    }
                }
            } else if key == "event" {
                if event_seen {
                    return Err(de::Error::duplicate_field("event"));
                }
                event_seen = true;
                match map.next_value::<Option<CapturedEvent<'de>>>()? {
                    Some(captured) => {
                        object.insert(key, captured.value);
                        event_request = captured.request;
                    }
                    None => {
                        object.insert(key, Value::Null);
                        event_request = None;
                    }
                }
            } else {
                object.insert(key, map.next_value::<Value>()?);
            }
        }
        let hashes = match request {
            Some(hashes) => hashes,
            None => event_request,
        }
        .unwrap_or_default();
        Ok(CapturedRecord {
            value: Value::Object(object),
            hashes,
        })
    }
}

struct CapturedRequest<'a> {
    value: Value,
    /// `None` when the request carries no replay.
    hashes: Option<Vec<&'a RawValue>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for CapturedRequest<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(CapturedRequestVisitor)
    }
}

struct CapturedRequestVisitor;

impl<'de> Visitor<'de> for CapturedRequestVisitor {
    type Value = CapturedRequest<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo request object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut object = Map::new();
        let mut hashes = None;
        let mut replay_seen = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "replay" {
                if replay_seen {
                    return Err(de::Error::duplicate_field("replay"));
                }
                replay_seen = true;
                match map.next_value::<Option<CapturedReplay<'de>>>()? {
                    Some(captured) => {
                        object.insert(key, captured.value);
                        hashes = Some(captured.hashes);
                    }
                    None => {
                        object.insert(key, Value::Null);
                        hashes = None;
                    }
                }
            } else {
                object.insert(key, map.next_value::<Value>()?);
            }
        }
        Ok(CapturedRequest {
            value: Value::Object(object),
            hashes,
        })
    }
}

/// Private marker the single-pass capture writes into a decoded replay object:
/// the length of the `input_sequence_hashes` array it deliberately does not
/// rebuild.
///
/// Typed validation only observes that length, so recording the count avoids
/// re-parsing every borrowed token into a `Value` tree. The marker rides inside
/// the replay object, so it follows the object through
/// [`unwrap_sink_envelope`] and always names the array the typed parse is
/// looking at. It never escapes [`parse_record`], and the leading NUL keeps it
/// out of the namespace of fields a capture publishes.
const CAPTURED_HASH_COUNT_KEY: &str = "\0input_sequence_hashes_len";

struct CapturedReplay<'a> {
    value: Value,
    hashes: Vec<&'a RawValue>,
}

impl<'de: 'a, 'a> Deserialize<'de> for CapturedReplay<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(CapturedReplayVisitor)
    }
}

struct CapturedReplayVisitor;

impl<'de> Visitor<'de> for CapturedReplayVisitor {
    type Value = CapturedReplay<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo replay object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut object = Map::new();
        let mut hashes = Vec::new();
        let mut hashes_seen = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "input_sequence_hashes" {
                if hashes_seen {
                    return Err(de::Error::duplicate_field("input_sequence_hashes"));
                }
                hashes_seen = true;
                hashes = map.next_value::<Vec<&'de RawValue>>()?;
            } else {
                object.insert(key, map.next_value::<Value>()?);
            }
        }
        // Typed validation only observes the hash array's length, and the
        // borrowed tokens are the exact JSON text the hash parser re-reads.
        // Record the count instead of rebuilding a `Value` array from every
        // token, which would parse each hash twice. The marker is written after
        // the map is consumed so a record cannot shadow it.
        if hashes_seen {
            object.insert(CAPTURED_HASH_COUNT_KEY.into(), Value::from(hashes.len()));
        }
        Ok(CapturedReplay {
            value: Value::Object(object),
            hashes,
        })
    }
}

struct CapturedEvent<'a> {
    value: Value,
    /// Replay hashes of `event.request`, when that request carries a replay.
    request: Option<Vec<&'a RawValue>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for CapturedEvent<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(CapturedEventVisitor)
    }
}

struct CapturedEventVisitor;

impl<'de> Visitor<'de> for CapturedEventVisitor {
    type Value = CapturedEvent<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo sink envelope object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut object = Map::new();
        let mut request = None;
        let mut request_seen = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "request" {
                if request_seen {
                    return Err(de::Error::duplicate_field("request"));
                }
                request_seen = true;
                match map.next_value::<Option<CapturedRequest<'de>>>()? {
                    Some(captured) => {
                        object.insert(key, captured.value);
                        request = captured.hashes;
                    }
                    None => {
                        object.insert(key, Value::Null);
                        request = None;
                    }
                }
            } else {
                object.insert(key, map.next_value::<Value>()?);
            }
        }
        Ok(CapturedEvent {
            value: Value::Object(object),
            request,
        })
    }
}

/// Untouched `input_sequence_hashes` tokens of one record.
enum RecordHashes<'a> {
    /// Borrowed from the line text during the single decode. The decoded replay
    /// object carries the array's length under [`CAPTURED_HASH_COUNT_KEY`]
    /// rather than a rebuilt array.
    Borrowed(Vec<&'a RawValue>),
    /// Re-read by the structural fallback in [`capture_record`], whose decoded
    /// `Value` tree carries the real array.
    Owned(Vec<Box<RawValue>>),
}

impl<'a> RecordHashes<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Borrowed(hashes) => hashes.len(),
            Self::Owned(hashes) => hashes.len(),
        }
    }

    fn text(&self, index: usize) -> &str {
        match self {
            Self::Borrowed(hashes) => hashes[index].get(),
            Self::Owned(hashes) => hashes[index].get(),
        }
    }
}

/// Decode one record line into its [`Value`] tree and hash tokens.
///
/// The single-pass capture handles every shape the schema accepts. The
/// two-step path is retained for the structural shapes the capture rejects, so
/// its `invalid structure` diagnostic and its precedence over the typed field
/// errors stay exactly as they were.
fn capture_record<'a>(
    raw: &'a RawValue,
    source_order: usize,
) -> Result<(Value, RecordHashes<'a>), RecordedTraceError> {
    if let Ok(captured) = serde_json::from_str::<CapturedRecord<'a>>(raw.get()) {
        return Ok((captured.value, RecordHashes::Borrowed(captured.hashes)));
    }
    let value: Value = serde_json::from_str(raw.get()).map_err(|error| {
        RecordedTraceError(format!(
            "Dynamo trace line {} is invalid JSON: {error}",
            source_order + 1
        ))
    })?;
    Ok((value, RecordHashes::Owned(extract_raw_hashes(raw)?)))
}

/// Calibration-only view of [`capture_record`] so the load-speed bench can
/// separate the generic-tree build from the typed read. Not part of the
/// supported API; remove with the bench that uses it.
#[doc(hidden)]
pub fn capture_record_for_bench(
    raw: &RawValue,
    source_order: usize,
) -> Result<(Value, usize), RecordedTraceError> {
    let (value, hashes) = capture_record(raw, source_order)?;
    Ok((value, hashes.len()))
}

/// Pull the raw `input_sequence_hashes` tokens out of an untouched record,
/// preferring the direct `request` and falling back to the sink-envelope's
/// `event.request` exactly as [`unwrap_sink_envelope`] resolves the `Value` side.
fn extract_raw_hashes(raw: &RawValue) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    #[derive(Deserialize)]
    struct DynamoReplayRaw {
        #[serde(default, rename = "input_sequence_hashes")]
        hashes: Vec<Box<RawValue>>,
    }

    #[derive(Deserialize)]
    struct DynamoRequestRaw {
        replay: Option<DynamoReplayRaw>,
    }

    #[derive(Deserialize)]
    struct DynamoEventRaw {
        request: Option<DynamoRequestRaw>,
    }

    #[derive(Deserialize)]
    struct DynamoRecordRaw {
        request: Option<DynamoRequestRaw>,
        event: Option<DynamoEventRaw>,
    }

    let record: DynamoRecordRaw = serde_json::from_str(raw.get()).map_err(|error| {
        RecordedTraceError(format!(
            "Dynamo trace record has invalid structure: {error}"
        ))
    })?;
    let replay = record
        .request
        .or_else(|| record.event.and_then(|event| event.request))
        .and_then(|request| request.replay);
    Ok(replay.map(|replay| replay.hashes).unwrap_or_default())
}

#[derive(Debug, Clone)]
pub struct TraceRecord {
    pub source_order: usize,
    pub event_type: EventType,
    pub event_time_ms: i64,
    pub context: Option<AgentContext>,
    pub request: Option<RequestMetrics>,
    pub tool: Option<ToolEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventType {
    RequestEnd,
    ToolStart,
    ToolEnd,
    ToolError,
}

#[derive(Debug, Clone)]
pub struct AgentContext {
    pub session_id: String,
    pub parent_session_id: Option<String>,
    pub parent_trajectory_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RequestMetrics {
    pub request_id: String,
    pub model: Option<String>,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub request_received_ms: Option<i64>,
    pub total_time_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub replay: Option<ReplayMetrics>,
}

#[derive(Debug, Clone)]
pub struct ReplayMetrics {
    pub block_size: usize,
    pub input_length: i64,
    pub hashes: Vec<i128>,
}

#[derive(Debug, Clone)]
pub struct ToolEvent {
    pub tool_call_id: String,
    pub status: Option<String>,
}

pub(super) fn unwrap_sink_envelope(value: Value) -> Value {
    match value {
        Value::Object(mut object) if !object.contains_key("schema") => object
            .remove("event")
            .filter(Value::is_object)
            .unwrap_or(Value::Object(object)),
        value => value,
    }
}

pub fn parse_record(
    raw: &RawValue,
    source_order: usize,
) -> Result<Option<TraceRecord>, RecordedTraceError> {
    // The typed path never reports a diagnostic: on any doubt it declines and
    // the generic path below decides the line, so every error message and its
    // precedence stay exactly what the `Value` reader produced.
    if let Ok(captured) = serde_json::from_str::<TypedRecord<'_>>(raw.get())
        && let Ok(record) = captured.into_record(source_order)
    {
        return Ok(record);
    }
    parse_record_value(raw, source_order)
}

/// The generic path: decode the line into a [`Value`] tree and read it.
fn parse_record_value(
    raw: &RawValue,
    source_order: usize,
) -> Result<Option<TraceRecord>, RecordedTraceError> {
    let (value, hashes) = capture_record(raw, source_order)?;
    let value = unwrap_sink_envelope(value);
    let Some(object) = value.as_object() else {
        return Err(RecordedTraceError(format!(
            "Dynamo trace line {} must be an object",
            source_order + 1
        )));
    };
    let Some(schema) = object.get("schema") else {
        return Ok(None);
    };
    if string(schema, "schema")? != "dynamo.request.trace.v1" {
        return Err(RecordedTraceError(format!(
            "Dynamo trace line {} has unsupported schema {:?}",
            source_order + 1,
            schema
        )));
    }
    let event_type = match string(required(object, "event_type")?, "event_type")?.as_str() {
        "request_end" => EventType::RequestEnd,
        "tool_start" => EventType::ToolStart,
        "tool_end" => EventType::ToolEnd,
        "tool_error" => EventType::ToolError,
        other => {
            return Err(RecordedTraceError(format!(
                "Dynamo event_type {other:?} is not supported"
            )));
        }
    };
    if let Some(source) = object.get("event_source")
        && !source.is_null()
    {
        let source = string(source, "event_source")?;
        if source != "dynamo" && source != "harness" {
            return Err(RecordedTraceError(format!(
                "Dynamo event_source must be dynamo or harness, got {source:?}"
            )));
        }
    }
    let context = object
        .get("agent_context")
        .filter(|value| !value.is_null())
        .map(parse_context)
        .transpose()?;
    let request = object
        .get("request")
        .filter(|value| !value.is_null())
        .map(|value| parse_request(value, hashes))
        .transpose()?;
    let tool = object
        .get("tool")
        .filter(|value| !value.is_null())
        .map(parse_tool)
        .transpose()?;
    Ok(Some(TraceRecord {
        source_order,
        event_type,
        event_time_ms: integer_i64(
            required(object, "event_time_unix_ms")?,
            "event_time_unix_ms",
        )?,
        context,
        request,
        tool,
    }))
}

// ---------------------------------------------------------------------------
// Typed fast path
//
// The generic path builds a `Value` tree for a record and then reads the typed
// fields back out of it. For the shape a capture actually publishes, that tree
// is a pure intermediate: it never escapes `parse_record`. This path decodes
// the same fields straight into the typed record.
//
// It is deliberately a *subset* of the generic path. Every accessor applies the
// identical coercion, and anything it cannot decide — an unmodelled container,
// a value whose rendering it cannot reproduce, a duplicate modelled key, a
// shape the structural fallback owns — returns [`Decline`] so the generic path
// re-reads the line and produces the canonical record or diagnostic. The typed
// path therefore never widens what a capture may contain.
// ---------------------------------------------------------------------------

/// The typed fast path declined the line; the generic path decides it.
#[derive(Debug)]
struct Decline;

type Typed<T> = Result<T, Decline>;

/// Adapt a typed-path decline into the deserializer's error, so `from_str`
/// fails and the line is handed to the generic path.
trait OrDecline<T> {
    fn or_decline<E: de::Error>(self) -> Result<T, E>;
}

impl<T> OrDecline<T> for Typed<T> {
    fn or_decline<E: de::Error>(self) -> Result<T, E> {
        self.map_err(|_| E::custom("typed capture declined"))
    }
}

/// A borrowed, validating JSON scalar.
///
/// Decoding goes through `deserialize_any`, exactly as [`Value`]'s own visitor
/// does, so every acceptance rule the generic reader enforced — number range,
/// UTF-8 validity, nesting depth — still holds. A container is consumed and
/// validated but reported only as [`Scalar::Other`], which is the validating
/// skip an unmodelled member needs; `IgnoredAny` would be cheaper and would
/// widen the accepted input.
#[derive(Clone)]
enum Scalar<'de> {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(Cow<'de, str>),
    Other,
}

impl<'de> Deserialize<'de> for Scalar<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ScalarVisitor)
    }
}

struct ScalarVisitor;

impl<'de> Visitor<'de> for ScalarVisitor {
    type Value = Scalar<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Scalar::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Scalar::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        Scalar::deserialize(deserializer)
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(Scalar::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        Ok(Scalar::I64(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        Ok(Scalar::U64(value))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        Ok(Scalar::F64(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Scalar::Str(Cow::Owned(value.to_string())))
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Scalar::Str(Cow::Borrowed(value)))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Scalar::Str(Cow::Owned(value)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<Scalar<'de>>()?.is_some() {}
        Ok(Scalar::Other)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_key::<Cow<'de, str>>()?.is_some() {
            map.next_value::<Scalar<'de>>()?;
        }
        Ok(Scalar::Other)
    }
}

impl<'de> Scalar<'de> {
    /// The [`scalar::string`] rule: only a JSON string is accepted.
    fn into_string(self) -> Typed<String> {
        match self {
            Self::Str(value) => Ok(value.into_owned()),
            _ => Err(Decline),
        }
    }

    /// The optional-field form: absent and `null` are both `None`.
    fn into_opt_string(self) -> Typed<Option<String>> {
        match self {
            Self::Null => Ok(None),
            Self::Str(value) => Ok(Some(value.into_owned())),
            _ => Err(Decline),
        }
    }

    /// The [`scalar::integer`] rule.
    fn into_bigint(self) -> Typed<BigInt> {
        match self {
            Self::Bool(value) => Ok(BigInt::from(u8::from(value))),
            Self::I64(value) => Ok(BigInt::from(value)),
            Self::U64(value) => Ok(BigInt::from(value)),
            Self::F64(value) => serde_json::Number::from_f64(value)
                .and_then(|number| scalar::integer_from_number(&number))
                .ok_or(Decline),
            Self::Str(value) => scalar::integer_from_text(&value).ok_or(Decline),
            Self::Null | Self::Other => Err(Decline),
        }
    }

    fn into_opt_bigint(self) -> Typed<Option<BigInt>> {
        match self {
            Self::Null => Ok(None),
            value => value.into_bigint().map(Some),
        }
    }

    fn into_i64(self) -> Typed<i64> {
        self.into_bigint()?.try_into().map_err(|_| Decline)
    }

    fn into_opt_i64(self) -> Typed<Option<i64>> {
        match self {
            Self::Null => Ok(None),
            value => value.into_i64().map(Some),
        }
    }

    fn into_usize(self) -> Typed<usize> {
        self.into_bigint()?.try_into().map_err(|_| Decline)
    }

    /// The [`scalar::float`] rule; `require_finite` mirrors the generic
    /// `optional_float` flag.
    fn into_float(self, require_finite: bool) -> Typed<Option<f64>> {
        let value = match self {
            Self::Null => return Ok(None),
            Self::Bool(value) => {
                if value {
                    1.0
                } else {
                    0.0
                }
            }
            Self::I64(value) => value as f64,
            Self::U64(value) => value as f64,
            Self::F64(value) => value,
            Self::Str(value) => scalar::float_from_text(&value).ok_or(Decline)?,
            Self::Other => return Err(Decline),
        };
        if require_finite && !value.is_finite() {
            return Err(Decline);
        }
        Ok(Some(value))
    }
}

/// One decoded record, before the envelope choice is applied.
struct TypedRecord<'de> {
    has_schema: bool,
    schema: Option<Scalar<'de>>,
    event_type: Option<Scalar<'de>>,
    event_source: Option<Scalar<'de>>,
    event_time_unix_ms: Option<Scalar<'de>>,
    agent_context: Option<TypedContext>,
    request: Option<TypedRequest<'de>>,
    tool: Option<TypedTool>,
    event: Option<Box<TypedRecord<'de>>>,
}

impl<'de> Deserialize<'de> for TypedRecord<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedRecordVisitor)
    }
}

struct TypedRecordVisitor;

impl<'de> Visitor<'de> for TypedRecordVisitor {
    type Value = TypedRecord<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo trace record object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut record = TypedRecord {
            has_schema: false,
            schema: None,
            event_type: None,
            event_source: None,
            event_time_unix_ms: None,
            agent_context: None,
            request: None,
            tool: None,
            event: None,
        };
        let mut seen = [false; 8];
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let (slot, index) = match &*key {
                "schema" => (&mut record.schema, 0),
                "event_type" => (&mut record.event_type, 1),
                "event_source" => (&mut record.event_source, 2),
                "event_time_unix_ms" => (&mut record.event_time_unix_ms, 3),
                "agent_context" => {
                    if std::mem::replace(&mut seen[4], true) {
                        return Err(de::Error::duplicate_field("agent_context"));
                    }
                    record.agent_context = map.next_value::<Option<TypedContext>>()?;
                    continue;
                }
                "request" => {
                    if std::mem::replace(&mut seen[5], true) {
                        return Err(de::Error::duplicate_field("request"));
                    }
                    record.request = map.next_value::<Option<TypedRequest<'de>>>()?;
                    continue;
                }
                "tool" => {
                    if std::mem::replace(&mut seen[6], true) {
                        return Err(de::Error::duplicate_field("tool"));
                    }
                    record.tool = map.next_value::<Option<TypedTool>>()?;
                    continue;
                }
                "event" => {
                    if std::mem::replace(&mut seen[7], true) {
                        return Err(de::Error::duplicate_field("event"));
                    }
                    record.event = map.next_value::<Option<Box<TypedRecord<'de>>>>()?;
                    continue;
                }
                _ => {
                    // An unmodelled member is validated and discarded, exactly
                    // as the generic reader validated it.
                    map.next_value::<Scalar<'de>>()?;
                    continue;
                }
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(de::Error::duplicate_field(match index {
                    0 => "schema",
                    1 => "event_type",
                    2 => "event_source",
                    _ => "event_time_unix_ms",
                }));
            }
            *slot = Some(map.next_value::<Scalar<'de>>()?);
        }
        record.has_schema = seen[0];
        Ok(record)
    }
}

struct TypedContext {
    session_id: String,
    parent_session_id: Option<String>,
    parent_trajectory_id: Option<String>,
}

impl<'de> Deserialize<'de> for TypedContext {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedContextVisitor)
    }
}

struct TypedContextVisitor;

impl<'de> Visitor<'de> for TypedContextVisitor {
    type Value = TypedContext;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo agent_context object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut session_id = None;
        let mut parent_session_id = None;
        let mut parent_trajectory_id = None;
        let mut seen = [false; 3];
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let slot = match &*key {
                "session_id" => (&mut session_id, 0),
                "parent_session_id" => (&mut parent_session_id, 1),
                "parent_trajectory_id" => (&mut parent_trajectory_id, 2),
                // Declared but not retained: the generic parser still requires
                // them to be strings, so a non-string declines.
                "trajectory_id" | "session_type_id" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_opt_string()
                        .or_decline()?;
                    continue;
                }
                _ => {
                    map.next_value::<Scalar<'de>>()?;
                    continue;
                }
            };
            if std::mem::replace(&mut seen[slot.1], true) {
                return Err(de::Error::custom("duplicate modelled field"));
            }
            *slot.0 = Some(map.next_value::<Scalar<'de>>()?);
        }
        Ok(TypedContext {
            session_id: session_id
                .ok_or_else(|| de::Error::custom("missing session_id"))?
                .into_string()
                .or_decline()?,
            parent_session_id: parent_session_id
                .map(Scalar::into_opt_string)
                .transpose()
                .or_decline()?
                .flatten(),
            parent_trajectory_id: parent_trajectory_id
                .map(Scalar::into_opt_string)
                .transpose()
                .or_decline()?
                .flatten(),
        })
    }
}

struct TypedTool {
    tool_call_id: String,
    status: Option<String>,
}

impl<'de> Deserialize<'de> for TypedTool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedToolVisitor)
    }
}

struct TypedToolVisitor;

impl<'de> Visitor<'de> for TypedToolVisitor {
    type Value = TypedTool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo tool object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut tool_call_id = None;
        let mut status = None;
        let mut tool_class_seen = false;
        let mut seen = [false; 2];
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let slot = match &*key {
                "tool_call_id" => (&mut tool_call_id, 0),
                "status" => (&mut status, 1),
                // Required by the generic parser, not retained.
                "tool_class" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_string()
                        .or_decline()?;
                    tool_class_seen = true;
                    continue;
                }
                // Validated, not retained.
                "duration_ms" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_float(false)
                        .or_decline()?;
                    continue;
                }
                _ => {
                    map.next_value::<Scalar<'de>>()?;
                    continue;
                }
            };
            if std::mem::replace(&mut seen[slot.1], true) {
                return Err(de::Error::custom("duplicate modelled field"));
            }
            *slot.0 = Some(map.next_value::<Scalar<'de>>()?);
        }
        let status = status
            .map(Scalar::into_opt_string)
            .transpose()
            .or_decline()?
            .flatten();
        if let Some(status) = status.as_deref()
            && !matches!(
                status,
                "running"
                    | "succeeded"
                    | "ok"
                    | "success"
                    | "error"
                    | "failed"
                    | "cancelled"
                    | "canceled"
                    | "timeout"
            )
        {
            return Err(de::Error::custom("unsupported tool.status"));
        }
        if !tool_class_seen {
            return Err(de::Error::custom("missing tool_class"));
        }
        Ok(TypedTool {
            tool_call_id: tool_call_id
                .ok_or_else(|| de::Error::custom("missing tool_call_id"))?
                .into_string()
                .or_decline()?,
            status,
        })
    }
}

struct TypedRequest<'de> {
    request_id: String,
    model: Option<String>,
    input_tokens: Option<i64>,
    output_tokens: Option<i64>,
    cached_tokens: Option<i64>,
    request_received_ms: Option<i64>,
    total_time_ms: Option<f64>,
    ttft_ms: Option<f64>,
    replay: Option<TypedReplay<'de>>,
}

impl<'de> Deserialize<'de> for TypedRequest<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedRequestVisitor)
    }
}

struct TypedRequestVisitor;

impl<'de> Visitor<'de> for TypedRequestVisitor {
    type Value = TypedRequest<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo request object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut request_id = None;
        let mut model = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut cached_tokens = None;
        let mut request_received_ms = None;
        let mut total_time_ms = None;
        let mut ttft_ms = None;
        let mut replay = None;
        let mut seen = [false; 9];
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let slot = match &*key {
                "request_id" => (&mut request_id, 0),
                "model" => (&mut model, 1),
                "input_tokens" => (&mut input_tokens, 2),
                "output_tokens" => (&mut output_tokens, 3),
                "cached_tokens" => (&mut cached_tokens, 4),
                "request_received_ms" => (&mut request_received_ms, 5),
                "total_time_ms" => (&mut total_time_ms, 6),
                "ttft_ms" => (&mut ttft_ms, 7),
                "replay" => {
                    if std::mem::replace(&mut seen[8], true) {
                        return Err(de::Error::duplicate_field("replay"));
                    }
                    replay = map.next_value::<Option<TypedReplay<'de>>>()?;
                    continue;
                }
                // Declared and validated by the generic parser, never retained.
                "x_request_id" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_opt_string()
                        .or_decline()?;
                    continue;
                }
                "prefill_wait_time_ms" | "prefill_time_ms" | "kv_hit_rate" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_float(false)
                        .or_decline()?;
                    continue;
                }
                "avg_itl_ms" | "kv_transfer_estimated_latency_ms" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_float(true)
                        .or_decline()?;
                    continue;
                }
                "queue_depth" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_opt_bigint()
                        .or_decline()?;
                    continue;
                }
                "worker" => {
                    map.next_value::<Option<TypedWorker>>()?;
                    continue;
                }
                _ => {
                    map.next_value::<Scalar<'de>>()?;
                    continue;
                }
            };
            if std::mem::replace(&mut seen[slot.1], true) {
                return Err(de::Error::custom("duplicate modelled field"));
            }
            *slot.0 = Some(map.next_value::<Scalar<'de>>()?);
        }
        Ok(TypedRequest {
            request_id: request_id
                .ok_or_else(|| de::Error::custom("missing request_id"))?
                .into_string()
                .or_decline()?,
            model: model
                .map(Scalar::into_opt_string)
                .transpose()
                .or_decline()?
                .flatten(),
            input_tokens: input_tokens
                .map(Scalar::into_opt_i64)
                .transpose()
                .or_decline()?
                .flatten(),
            output_tokens: output_tokens
                .map(Scalar::into_opt_i64)
                .transpose()
                .or_decline()?
                .flatten(),
            cached_tokens: cached_tokens
                .map(Scalar::into_opt_i64)
                .transpose()
                .or_decline()?
                .flatten(),
            request_received_ms: request_received_ms
                .map(Scalar::into_opt_i64)
                .transpose()
                .or_decline()?
                .flatten(),
            total_time_ms: total_time_ms
                .map(|value| value.into_float(false))
                .transpose()
                .or_decline()?
                .flatten(),
            ttft_ms: ttft_ms
                .map(|value| value.into_float(true))
                .transpose()
                .or_decline()?
                .flatten(),
            replay,
        })
    }
}

/// The `request.worker` block: every member is validated as an integer and
/// none is retained, so the whole object is decoded and dropped.
struct TypedWorker;

impl<'de> Deserialize<'de> for TypedWorker {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedWorkerVisitor)
    }
}

struct TypedWorkerVisitor;

impl<'de> Visitor<'de> for TypedWorkerVisitor {
    type Value = TypedWorker;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo request.worker object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match &*key {
                "prefill_worker_id" | "prefill_dp_rank" | "decode_worker_id" | "decode_dp_rank" => {
                    map.next_value::<Scalar<'de>>()?
                        .into_opt_bigint()
                        .or_decline()?;
                }
                _ => {
                    map.next_value::<Scalar<'de>>()?;
                }
            }
        }
        Ok(TypedWorker)
    }
}

struct TypedReplay<'de> {
    block_size: usize,
    input_length: i64,
    hashes: Vec<&'de RawValue>,
}

impl<'de> Deserialize<'de> for TypedReplay<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TypedReplayVisitor)
    }
}

struct TypedReplayVisitor;

impl<'de> Visitor<'de> for TypedReplayVisitor {
    type Value = TypedReplay<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Dynamo replay object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut block_size = None;
        let mut input_length = None;
        let mut hashes = None;
        let mut seen = [false; 3];
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let slot = match &*key {
                "trace_block_size" => (&mut block_size, 0),
                "input_length" => (&mut input_length, 1),
                "input_sequence_hashes" => {
                    if std::mem::replace(&mut seen[2], true) {
                        return Err(de::Error::duplicate_field("input_sequence_hashes"));
                    }
                    hashes = Some(map.next_value::<Vec<&'de RawValue>>()?);
                    continue;
                }
                _ => {
                    map.next_value::<Scalar<'de>>()?;
                    continue;
                }
            };
            if std::mem::replace(&mut seen[slot.1], true) {
                return Err(de::Error::custom("duplicate modelled field"));
            }
            *slot.0 = Some(map.next_value::<Scalar<'de>>()?);
        }
        let block_size = block_size
            .ok_or_else(|| de::Error::custom("missing trace_block_size"))?
            .into_usize()
            .or_decline()?;
        if block_size == 0 {
            return Err(de::Error::custom("trace_block_size must be positive"));
        }
        Ok(TypedReplay {
            block_size,
            input_length: input_length
                .ok_or_else(|| de::Error::custom("missing input_length"))?
                .into_i64()
                .or_decline()?,
            hashes: hashes.ok_or_else(|| de::Error::custom("missing input_sequence_hashes"))?,
        })
    }
}

impl<'de> TypedRecord<'de> {
    /// Apply the envelope choice and assemble the record.
    ///
    /// The hash tokens follow `unwrap_sink_envelope`'s resolution: the direct
    /// `request` first, then the sink envelope's `event.request`. The record
    /// fields come from the object the envelope choice selects, so a capture
    /// that publishes both keeps the divergence the generic path reports.
    fn into_record(self, source_order: usize) -> Typed<Option<TraceRecord>> {
        let hashes = match self.request.as_ref() {
            Some(request) => request
                .replay
                .as_ref()
                .map(|replay| replay.hashes.clone())
                .unwrap_or_default(),
            None => self
                .event
                .as_ref()
                .and_then(|event| event.request.as_ref())
                .and_then(|request| request.replay.as_ref())
                .map(|replay| replay.hashes.clone())
                .unwrap_or_default(),
        };
        // `unwrap_sink_envelope`: without a top-level `schema`, an object
        // `event` replaces the whole record.
        let chosen = if !self.has_schema {
            match self.event {
                Some(event) => *event,
                None => self,
            }
        } else {
            self
        };
        let Some(schema) = chosen.schema else {
            return Ok(None);
        };
        match schema {
            Scalar::Str(value) if &*value == "dynamo.request.trace.v1" => {}
            _ => return Err(Decline),
        }
        let event_type = match chosen.event_type {
            Some(Scalar::Str(value)) => match &*value {
                "request_end" => EventType::RequestEnd,
                "tool_start" => EventType::ToolStart,
                "tool_end" => EventType::ToolEnd,
                "tool_error" => EventType::ToolError,
                _ => return Err(Decline),
            },
            _ => return Err(Decline),
        };
        match chosen.event_source {
            None | Some(Scalar::Null) => {}
            Some(Scalar::Str(value)) if &*value == "dynamo" || &*value == "harness" => {}
            _ => return Err(Decline),
        }
        let event_time_ms = chosen.event_time_unix_ms.ok_or(Decline)?.into_i64()?;
        let context = match chosen.agent_context {
            None => None,
            Some(context) => Some(AgentContext {
                session_id: context.session_id,
                parent_session_id: context.parent_session_id,
                parent_trajectory_id: context.parent_trajectory_id,
            }),
        };
        let request = match chosen.request {
            None => None,
            Some(request) => Some(request.into_metrics(hashes)?),
        };
        let tool = chosen.tool.map(|tool| ToolEvent {
            tool_call_id: tool.tool_call_id,
            status: tool.status,
        });
        Ok(Some(TraceRecord {
            source_order,
            event_type,
            event_time_ms,
            context,
            request,
            tool,
        }))
    }
}

impl<'de> TypedRequest<'de> {
    fn into_metrics(self, hashes: Vec<&'de RawValue>) -> Typed<RequestMetrics> {
        let replay = match self.replay {
            None => None,
            Some(replay) => {
                // The tokens and the replay object describe the same array;
                // the generic path refuses a divergence rather than indexing
                // blindly, and so does this one.
                if replay.hashes.len() != hashes.len() {
                    return Err(Decline);
                }
                let mut converted = Vec::with_capacity(hashes.len());
                for token in &hashes {
                    let hash = scalar::hash_i128_from_raw_text(token.get()).ok_or(Decline)?;
                    if hash < 0 {
                        return Err(Decline);
                    }
                    converted.push(hash);
                }
                Some(ReplayMetrics {
                    block_size: replay.block_size,
                    input_length: replay.input_length,
                    hashes: converted,
                })
            }
        };
        Ok(RequestMetrics {
            request_id: self.request_id,
            model: self.model,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cached_tokens: self.cached_tokens,
            request_received_ms: self.request_received_ms,
            total_time_ms: self.total_time_ms,
            ttft_ms: self.ttft_ms,
            replay,
        })
    }
}

fn parse_context(value: &Value) -> Result<AgentContext, RecordedTraceError> {
    let object = value
        .as_object()
        .ok_or_else(|| RecordedTraceError("Dynamo agent_context must be an object".into()))?;
    optional_string(object, "trajectory_id")?;
    optional_string(object, "session_type_id")?;
    Ok(AgentContext {
        session_id: string(required(object, "session_id")?, "agent_context.session_id")?,
        parent_session_id: optional_string(object, "parent_session_id")?,
        parent_trajectory_id: optional_string(object, "parent_trajectory_id")?,
    })
}

fn parse_request(
    value: &Value,
    hashes: RecordHashes<'_>,
) -> Result<RequestMetrics, RecordedTraceError> {
    let object = value
        .as_object()
        .ok_or_else(|| RecordedTraceError("Dynamo request must be an object".into()))?;
    optional_string(object, "x_request_id")?;
    optional_float(object, "prefill_wait_time_ms", false)?;
    optional_float(object, "prefill_time_ms", false)?;
    let total_time_ms = optional_float(object, "total_time_ms", false)?;
    let ttft_ms = optional_float(object, "ttft_ms", true)?;
    optional_float(object, "avg_itl_ms", true)?;
    optional_float(object, "kv_hit_rate", false)?;
    optional_float(object, "kv_transfer_estimated_latency_ms", true)?;
    optional_integer(object, "queue_depth")?;
    if let Some(worker) = object.get("worker").filter(|value| !value.is_null()) {
        parse_worker(worker)?;
    }
    Ok(RequestMetrics {
        request_id: string(required(object, "request_id")?, "request.request_id")?,
        model: optional_string(object, "model")?,
        input_tokens: optional_i64(object, "input_tokens")?,
        output_tokens: optional_i64(object, "output_tokens")?,
        cached_tokens: optional_i64(object, "cached_tokens")?,
        request_received_ms: optional_i64(object, "request_received_ms")?,
        total_time_ms,
        ttft_ms,
        replay: object
            .get("replay")
            .filter(|value| !value.is_null())
            .map(|value| parse_replay(value, hashes))
            .transpose()?,
    })
}

fn parse_replay(
    value: &Value,
    hashes: RecordHashes<'_>,
) -> Result<ReplayMetrics, RecordedTraceError> {
    let object = value
        .as_object()
        .ok_or_else(|| RecordedTraceError("Dynamo request.replay must be an object".into()))?;
    let block_size = usize_value(
        required(object, "trace_block_size")?,
        "request.replay.trace_block_size",
    )?;
    if block_size == 0 {
        return Err(RecordedTraceError(
            "Dynamo replay trace_block_size must be positive".into(),
        ));
    }
    let input_length = integer_i64(
        required(object, "input_length")?,
        "request.replay.input_length",
    )?;
    let values_len = match &hashes {
        // The single-pass capture records the array's length instead of
        // rebuilding it; the marker travels with the replay object, so it names
        // the array this typed parse is looking at.
        RecordHashes::Borrowed(_) => {
            let count = object
                .get(CAPTURED_HASH_COUNT_KEY)
                .and_then(Value::as_u64)
                .ok_or_else(|| missing_field("input_sequence_hashes"))?;
            usize::try_from(count).map_err(|_| {
                RecordedTraceError(
                    "Dynamo replay input_sequence_hashes count is outside usize range".into(),
                )
            })?
        }
        // The structural fallback decodes the `Value` tree and the raw tokens
        // separately, so it still carries the real array to compare against.
        RecordHashes::Owned(_) => required(object, "input_sequence_hashes")?
            .as_array()
            .ok_or_else(|| {
                RecordedTraceError("Dynamo replay input_sequence_hashes must be a list".into())
            })?
            .len(),
    };
    // The captured tokens and the decoded `Value` array describe the same
    // `input_sequence_hashes`, so lengths match; guard rather than index
    // blindly. The raw tokens preserve digits past `u64::MAX` that the `Value`
    // array has already coerced through `f64`.
    if values_len != hashes.len() {
        return Err(RecordedTraceError(format!(
            "Dynamo replay input_sequence_hashes raw/value counts diverged ({} vs {})",
            hashes.len(),
            values_len
        )));
    }
    let raw = hashes;
    let hashes = (0..raw.len())
        .map(|index| {
            let hash = scalar::hash_i128_from_raw_text(raw.text(index)).ok_or_else(|| {
                RecordedTraceError(format!(
                    "Dynamo request.replay.input_sequence_hashes[{index}] must be an integer"
                ))
            })?;
            if hash < 0 {
                return Err(RecordedTraceError(
                    "Dynamo recorded replay hashes must be non-negative".into(),
                ));
            }
            Ok(hash)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ReplayMetrics {
        block_size,
        input_length,
        hashes,
    })
}

fn parse_tool(value: &Value) -> Result<ToolEvent, RecordedTraceError> {
    let object = value
        .as_object()
        .ok_or_else(|| RecordedTraceError("Dynamo tool must be an object".into()))?;
    let tool_call_id = string(required(object, "tool_call_id")?, "tool.tool_call_id")?;
    string(required(object, "tool_class")?, "tool.tool_class")?;
    let status = optional_string(object, "status")?;
    if status.as_deref().is_some_and(|status| {
        !matches!(
            status,
            "running"
                | "succeeded"
                | "ok"
                | "success"
                | "error"
                | "failed"
                | "cancelled"
                | "canceled"
                | "timeout"
        )
    }) {
        return Err(RecordedTraceError(format!(
            "Dynamo tool.status has unsupported value {:?}",
            status.as_deref().unwrap_or_default()
        )));
    }
    optional_float(object, "duration_ms", false)?;
    Ok(ToolEvent {
        tool_call_id,
        status,
    })
}

fn parse_worker(value: &Value) -> Result<(), RecordedTraceError> {
    let object = value
        .as_object()
        .ok_or_else(|| RecordedTraceError("Dynamo request.worker must be an object".into()))?;
    for field in [
        "prefill_worker_id",
        "prefill_dp_rank",
        "decode_worker_id",
        "decode_dp_rank",
    ] {
        optional_integer(object, field)?;
    }
    Ok(())
}

fn required<'a>(
    object: &'a Map<String, Value>,
    field: &str,
) -> Result<&'a Value, RecordedTraceError> {
    object.get(field).ok_or_else(|| missing_field(field))
}

/// The diagnostic for an absent modeled field, shared by [`required`] and by
/// the captured hash-count marker so both report the same missing field.
fn missing_field(field: &str) -> RecordedTraceError {
    RecordedTraceError(format!("Dynamo record is missing {field:?}"))
}

fn string(value: &Value, label: &str) -> Result<String, RecordedTraceError> {
    scalar::string(value, "Dynamo", label)
}

fn optional_string(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<String>, RecordedTraceError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => string(value, field).map(Some),
    }
}

fn optional_i64(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<i64>, RecordedTraceError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => integer_i64(value, field).map(Some),
    }
}

fn optional_integer(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<BigInt>, RecordedTraceError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => bigint(value, field).map(Some),
    }
}

fn optional_float(
    object: &Map<String, Value>,
    field: &str,
    require_finite: bool,
) -> Result<Option<f64>, RecordedTraceError> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let value = scalar::float(value)
        .ok_or_else(|| RecordedTraceError(format!("Dynamo {field} must be a number")))?;
    if require_finite && !value.is_finite() {
        return Err(RecordedTraceError(format!("Dynamo {field} must be finite")));
    }
    Ok(Some(value))
}

fn usize_value(value: &Value, label: &str) -> Result<usize, RecordedTraceError> {
    bigint(value, label)?
        .try_into()
        .map_err(|_| RecordedTraceError(format!("Dynamo {label} is outside usize range")))
}

fn integer_i64(value: &Value, label: &str) -> Result<i64, RecordedTraceError> {
    let integer = bigint(value, label)?;
    integer
        .try_into()
        .map_err(|_| RecordedTraceError(format!("Dynamo {label} is outside i64 range")))
}

fn bigint(value: &Value, label: &str) -> Result<BigInt, RecordedTraceError> {
    scalar::integer_labeled(value, "Dynamo", label)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Re-serialize a `json!`-built `Value` into a raw token for `parse_record`.
    /// Only safe for fixtures whose hashes already fit through `Value` decoding.
    fn raw(value: &Value) -> Box<RawValue> {
        serde_json::value::to_raw_value(value).unwrap()
    }

    #[test]
    fn current_schema_accepts_envelopes_extras_coercions_and_u64_hash_domain() {
        // Build the RawValue from text so the >u64::MAX hash keeps every digit.
        let raw = RawValue::from_string(
            r#"{
                "timestamp": 1,
                "event": {
                    "schema":"dynamo.request.trace.v1",
                    "event_type":"request_end",
                    "event_time_unix_ms":"1000.0",
                    "event_source":"dynamo",
                    "forward_compatible": {"ignored": true},
                    "agent_context":{"session_id":"s","future":"ok"},
                    "request":{
                        "request_id":"r","input_tokens":"16.0","output_tokens":true,
                        "queue_depth":184467440737095516170,
                        "worker":{"decode_worker_id":184467440737095516170},
                        "replay":{
                            "trace_block_size":"16.0","input_length":"16.0",
                            "input_sequence_hashes":[184467440737095516170],
                            "future":"ok"
                        }
                    }
                }
            }"#
            .to_string(),
        )
        .unwrap();
        let record = parse_record(&raw, 0).unwrap().unwrap();
        assert_eq!(record.event_time_ms, 1000);
        let request = record.request.unwrap();
        assert_eq!(request.input_tokens, Some(16));
        assert_eq!(request.output_tokens, Some(1));
        assert_eq!(request.replay.as_ref().unwrap().block_size, 16);
        assert_eq!(
            request.replay.unwrap().hashes,
            ["184467440737095516170".parse::<i128>().unwrap()]
        );
    }

    #[test]
    fn marker_lines_skip_and_replay_only_records_remain_typed() {
        assert!(
            parse_record(&raw(&json!({"verification": "trace-s3-uploader"})), 0)
                .unwrap()
                .is_none()
        );
        let record = parse_record(
            &raw(&json!({
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": 1,
                "request": {
                    "request_id": "r",
                    "replay": {
                        "trace_block_size": 2,
                        "input_length": 4,
                        "input_sequence_hashes": [1, 2]
                    }
                }
            })),
            1,
        )
        .unwrap()
        .unwrap();
        assert!(record.context.is_none());
        assert!(record.request.is_some());
    }

    #[test]
    fn tool_status_aliases_are_lossless_and_invalid_status_fails() {
        for status in [
            "running",
            "succeeded",
            "ok",
            "success",
            "error",
            "failed",
            "cancelled",
            "canceled",
            "timeout",
        ] {
            let record = parse_record(
                &raw(&json!({
                    "schema": "dynamo.request.trace.v1",
                    "event_type": "tool_end",
                    "event_time_unix_ms": 1,
                    "agent_context": {"session_id": "s"},
                    "tool": {"tool_call_id": "c", "tool_class": "shell", "status": status}
                })),
                0,
            )
            .unwrap()
            .unwrap();
            assert_eq!(record.tool.unwrap().status.as_deref(), Some(status));
        }
        let error = parse_record(
            &raw(&json!({
                "schema": "dynamo.request.trace.v1",
                "event_type": "tool_error",
                "event_time_unix_ms": 1,
                "tool": {"tool_call_id": "c", "tool_class": "shell", "status": "unknown"}
            })),
            0,
        )
        .unwrap_err();
        assert!(error.to_string().contains("unsupported value"));
    }

    #[test]
    fn finite_metric_fields_and_recorded_hash_namespace_fail_closed() {
        let invalid_ttft = json!({
            "schema": "dynamo.request.trace.v1", "event_type": "request_end",
            "event_time_unix_ms": 1,
            "request": {"request_id": "r", "ttft_ms": "nan"}
        });
        assert!(
            parse_record(&raw(&invalid_ttft), 0)
                .unwrap_err()
                .to_string()
                .contains("finite")
        );

        let negative_hash = json!({
            "schema": "dynamo.request.trace.v1", "event_type": "request_end",
            "event_time_unix_ms": 1,
            "request": {"request_id": "r", "replay": {
                "trace_block_size": 16, "input_length": 1,
                "input_sequence_hashes": [-1]
            }}
        });
        assert!(
            parse_record(&raw(&negative_hash), 0)
                .unwrap_err()
                .to_string()
                .contains("non-negative")
        );
    }

    #[test]
    fn declared_optional_context_fields_are_validated_even_when_not_retained() {
        let invalid = json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 1,
            "agent_context": {
                "session_id": "s",
                "trajectory_id": 7,
                "session_type_id": "agent"
            }
        });
        assert!(
            parse_record(&raw(&invalid), 0)
                .unwrap_err()
                .to_string()
                .contains("trajectory_id must be a string")
        );
    }

    #[test]
    fn duplicate_modeled_keys_reject_with_the_structural_diagnostic() {
        // A repeated modeled field is rejected with `invalid structure: duplicate
        // field ...`, which the single-pass capture falls back to, so last-wins
        // cannot change which replay hashes a record contributes.
        for (line, field) in [
            (
                r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r"},"request":{"request_id":"s"}}"#,
                "request",
            ),
            (
                r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"event":{"request":{"request_id":"r"}},"event":{"request":{"request_id":"s"}}}"#,
                "event",
            ),
            (
                r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":2,"input_length":1,"input_sequence_hashes":[1]},"replay":{"trace_block_size":2,"input_length":1,"input_sequence_hashes":[2]}}}"#,
                "replay",
            ),
            (
                r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":2,"input_length":1,"input_sequence_hashes":[1],"input_sequence_hashes":[2]}}}"#,
                "input_sequence_hashes",
            ),
            (
                r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"event":{"request":{"request_id":"r"},"request":{"request_id":"s"}}}"#,
                "request",
            ),
        ] {
            let raw = RawValue::from_string(line.to_string()).unwrap();
            let error = parse_record(&raw, 0).unwrap_err().to_string();
            assert!(
                error.contains(&format!("invalid structure: duplicate field `{field}`")),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn duplicate_unmodeled_keys_stay_tolerated() {
        // Base's derived skeleton ignores fields it does not model, so a
        // repeated forward-compatible key still decodes last-wins.
        let raw = RawValue::from_string(
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"forward":"a","forward":"b"}"#
                .to_string(),
        )
        .unwrap();
        let record = parse_record(&raw, 0).unwrap().unwrap();
        assert_eq!(record.event_time_ms, 1);
    }

    #[test]
    fn replay_hash_tokens_are_not_rebuilt_into_a_value_array() {
        // Typed validation observes only the array's length, so the single-pass
        // capture must record a count rather than re-parse every borrowed token
        // into a `Value` array.
        let raw = RawValue::from_string(
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":32,"input_sequence_hashes":[170141183460469231731687303715884105727,2]}}}"#
                .to_string(),
        )
        .unwrap();
        let (value, hashes) = capture_record(&raw, 0).unwrap();
        let replay = value["request"]["replay"].as_object().unwrap();
        assert!(
            !matches!(replay.get("input_sequence_hashes"), Some(Value::Array(_))),
            "the hash array must not be rebuilt from the borrowed tokens"
        );
        assert_eq!(hashes.len(), 2);
        assert_eq!(hashes.text(0), "170141183460469231731687303715884105727");
        let record = parse_record(&raw, 0).unwrap().unwrap();
        assert_eq!(
            record.request.unwrap().replay.unwrap().hashes,
            [170141183460469231731687303715884105727_i128, 2]
        );
    }

    #[test]
    fn replay_hash_array_shape_errors_are_unchanged() {
        // A replay without the array keeps the missing-field diagnostic.
        let missing = RawValue::from_string(
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16}}}"#
                .to_string(),
        )
        .unwrap();
        assert_eq!(
            parse_record(&missing, 0).unwrap_err().to_string(),
            "Dynamo record is missing \"input_sequence_hashes\""
        );
        // A non-array keeps failing through the structural decode.
        let not_a_list = RawValue::from_string(
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":null}}}"#
                .to_string(),
        )
        .unwrap();
        let error = parse_record(&not_a_list, 0).unwrap_err().to_string();
        assert!(error.contains("invalid structure"), "{error}");
    }

    #[test]
    fn envelope_precedence_divergence_still_fails_closed() {
        // Without a top-level `schema`, the typed parse reads `event.request`
        // while the captured tokens come from the top-level `request`. The
        // recorded hash count must follow the replay object the typed parse
        // reads, so this mismatch still refuses instead of dropping the event's
        // hashes.
        let raw = RawValue::from_string(
            r#"{"request":{"request_id":"r"},"event":{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":[1]}}}}"#
                .to_string(),
        )
        .unwrap();
        let error = parse_record(&raw, 0).unwrap_err().to_string();
        assert!(
            error.contains("raw/value counts diverged (0 vs 1)"),
            "{error}"
        );
    }

    /// FNV-1a fold over one parsed record's deterministic `Debug` rendering.
    fn fold_record(hash: u64, record: &Option<TraceRecord>) -> u64 {
        let mut hash = hash;
        for byte in format!("{record:?}").bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }

    /// `Some(outcome)` when the typed fast path handled the line, `None` when
    /// it declined and the generic path owns it.
    fn typed_outcome(raw: &RawValue, source_order: usize) -> Option<Option<TraceRecord>> {
        serde_json::from_str::<TypedRecord<'_>>(raw.get())
            .ok()?
            .into_record(source_order)
            .ok()
    }

    /// Every accepted shape, folded into one checksum: the single-pass
    /// capture must produce exactly the records the plain `Value` path
    /// produced, including hashes past `u64::MAX`.
    const PINNED_LINES: [&str; 5] = [
        r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":"1000.0","event_source":"dynamo","forward_compatible":{"ignored":true},"agent_context":{"session_id":"s","future":"ok"},"request":{"request_id":"r","input_tokens":"16.0","output_tokens":true,"queue_depth":184467440737095516170,"worker":{"decode_worker_id":184467440737095516170},"replay":{"trace_block_size":"16.0","input_length":"16.0","input_sequence_hashes":[184467440737095516170],"future":"ok"}}}"#,
        r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":2,"input_length":4,"input_sequence_hashes":[1,2]}}}"#,
        r#"{"timestamp":1,"event":{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":2,"agent_context":{"session_id":"s"},"request":{"request_id":"e","model":"m","replay":{"trace_block_size":16,"input_length":32,"input_sequence_hashes":[170141183460469231731687303715884105727,0]}}}}"#,
        r#"{"schema":"dynamo.request.trace.v1","event_type":"tool_end","event_time_unix_ms":3,"agent_context":{"session_id":"s"},"tool":{"tool_call_id":"c","tool_class":"shell","status":"ok"}}"#,
        r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":4,"agent_context":{"session_id":"s"},"request":{"request_id":"empty","replay":{"trace_block_size":16,"input_length":0,"input_sequence_hashes":[]}}}"#,
    ];

    #[test]
    fn parsed_record_content_is_pinned() {
        let mut checksum = 0xcbf2_9ce4_8422_2325_u64;
        for line in PINNED_LINES {
            let raw = RawValue::from_string(line.to_string()).unwrap();
            let record = parse_record(&raw, 0).unwrap();
            checksum = fold_record(checksum, &record);
        }
        assert_eq!(checksum, 16147147043678543559, "parsed-record checksum");
    }

    #[test]
    fn typed_path_accepts_and_rejects_exactly_what_the_generic_path_does() {
        // Every line is read through the shipped entry point and through the
        // retained generic path. Whenever the typed path handled the line its
        // result must be byte-identical to the generic one; a line it declined
        // must still be decided by the generic path alone, so the typed path
        // can never widen or narrow what a capture may contain.
        let mut fast_pathed = 0_usize;
        for line in typed_path_shapes() {
            let raw = RawValue::from_string(line.to_string()).unwrap();
            let generic = parse_record_value(&raw, 7);
            let typed = typed_outcome(&raw, 7);
            let shipped = parse_record(&raw, 7);
            if let Some(outcome) = &typed {
                fast_pathed += 1;
                match (&outcome, &generic) {
                    (Some(a), Ok(Some(b))) => {
                        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{line}")
                    }
                    (None, Ok(None)) => {}
                    _ => panic!("{line}: typed={outcome:?} generic={generic:?}"),
                }
            }
            match (&shipped, &generic) {
                (Ok(Some(a)), Ok(Some(b))) => {
                    assert_eq!(format!("{a:?}"), format!("{b:?}"), "{line}")
                }
                (Ok(None), Ok(None)) => {}
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{line}"),
                _ => panic!("{line}: shipped={shipped:?} generic={generic:?}"),
            }
        }
        // The shapes a capture actually publishes must take the fast path, or
        // this test proves nothing about the shipped route.
        assert!(
            fast_pathed >= 12,
            "only {fast_pathed} shapes reached the typed path"
        );
    }

    /// Shapes a capture publishes plus the edge cases the generic path owns.
    fn typed_path_shapes() -> Vec<&'static str> {
        let mut lines: Vec<&'static str> = PINNED_LINES.to_vec();
        lines.extend([
            // A published request_end record with every retained field.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1700000000900,"event_source":"dynamo","agent_context":{"session_id":"agent-000","parent_session_id":null,"trajectory_id":"agent-000"},"request":{"request_id":"agent-000/turn-0","model":"meta-llama/Llama-3.3-70B-Instruct","input_tokens":520,"output_tokens":128,"cached_tokens":448,"request_received_ms":1700000000000,"total_time_ms":900.0,"ttft_ms":42.5,"avg_itl_ms":6.75,"kv_hit_rate":0.8615384615384616,"worker":{"decode_worker_id":3,"decode_dp_rank":0},"replay":{"trace_block_size":16,"input_length":520,"input_sequence_hashes":[1,2,3]}}}"#,
            // A published tool record.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"tool_start","event_time_unix_ms":1700000000000,"event_source":"dynamo","agent_context":{"session_id":"agent-000","parent_session_id":null,"trajectory_id":"agent-000"},"tool":{"tool_call_id":"agent-000/tool-0","tool_class":"shell","status":"running","duration_ms":500.0}}"#,
            // A marker line, and a marker line inside a sink envelope.
            r#"{"verification":"trace-s3-uploader"}"#,
            r#"{"timestamp":1,"event":{"verification":"trace-s3-uploader"}}"#,
            // Null optional members.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"event_source":null,"agent_context":null,"request":null,"tool":null}"#,
            // Unknown members of every container kind.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"forward":{"a":[1,{"b":null}]},"agent_context":{"session_id":"s","deep":{"x":[[[]]]}},"request":{"request_id":"r","extra":[true,false]}}"#,
            // Duplicate unmodelled keys stay last-wins.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"forward":"a","forward":"b"}"#,
            // Validation-only members, accepted.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"agent_context":{"session_id":"s","trajectory_id":"t","session_type_id":"agent"},"request":{"request_id":"r","x_request_id":"x","prefill_wait_time_ms":1.5,"prefill_time_ms":2,"kv_hit_rate":0.5,"kv_transfer_estimated_latency_ms":3,"queue_depth":7,"worker":{"prefill_worker_id":1,"prefill_dp_rank":2,"decode_worker_id":3,"decode_dp_rank":4}}}"#,
            // Coercions the generic path accepts.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":true,"request":{"request_id":"r","input_tokens":" 42 ","output_tokens":1.0,"cached_tokens":1.2e3}}"#,
            // Rejected: a negative hash.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":1,"input_sequence_hashes":[-1]}}}"#,
            // Rejected: a non-finite metric.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","ttft_ms":"nan"}}"#,
            // Rejected: an unsupported event_type and an unsupported schema.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"nope","event_time_unix_ms":1}"#,
            r#"{"schema":"other.v1","event_type":"request_end","event_time_unix_ms":1}"#,
            r#"{"schema":null,"event_type":"request_end","event_time_unix_ms":1}"#,
            // Rejected: a declared optional field of the wrong type.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"agent_context":{"session_id":"s","trajectory_id":7}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","queue_depth":1.25}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","worker":{"decode_worker_id":"x"}}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"tool_end","event_time_unix_ms":1,"tool":{"tool_call_id":"c","tool_class":"shell","status":"unknown"}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"tool_end","event_time_unix_ms":1,"tool":{"tool_call_id":"c"}}"#,
            // Rejected: missing required members.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end"}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16}}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":0,"input_length":16,"input_sequence_hashes":[]}}}"#,
            // Rejected: the structural shapes the fallback owns.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":5}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":null}}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r"},"request":{"request_id":"s"}}"#,
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":2,"input_length":1,"input_sequence_hashes":[1]},"replay":{"trace_block_size":2,"input_length":1,"input_sequence_hashes":[2]}}}"#,
            // Rejected: the envelope precedence divergence.
            r#"{"request":{"request_id":"r"},"event":{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"request":{"request_id":"r","replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":[1]}}}}"#,
            // Rejected: not an object.
            r#"[1,2,3]"#,
            // Escaped strings, which the borrowed scalar keeps exact.
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":1,"agent_context":{"session_id":"a\nb"},"request":{"request_id":"ré"}}"#,
        ]);
        lines
    }
}
