// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict `aiperf.trace.v1` schema.
//!
//! One object per session: a content-addressed **segment pool** (`segments`,
//! each a message with an explicit `role` and its block `hash_ids`) plus
//! **`inference_calls`** that reference pooled segments by index and carry
//! timing, usage, and the conversation graph (`previous_ref`, `compaction`,
//! hashed agent ids). The block ids are opaque prefix-encoded rolling ids.

use bytes::Bytes;
use serde::Deserialize;
use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use serde_json::error::Category;
use serde_json::value::RawValue;

use crate::graph::recorded_trace::RecordedTraceError;

const SCHEMA_TAG: &str = "aiperf.trace.v1";

/// One parsed session trace.
#[derive(Debug)]
pub(crate) struct AIPerfTrace {
    pub id: String,
    /// Numeric session identity [`Self::id`] was formatted from.
    ///
    /// Per-chain turn counters key on this identity rather than on the formatted
    /// `id`, so a subagent whose hashed id equals the session id continues the
    /// session's chain instead of starting a second one.
    pub session: u64,
    pub block_size: usize,
    pub segments: Vec<AIPerfSegment>,
    pub calls: Vec<AIPerfCall>,
}

/// A pooled message segment: its role and the opaque block ids it covers.
#[derive(Debug)]
pub(crate) struct AIPerfSegment {
    pub role: String,
    /// Opaque wire block ids, kept at wire width. The lowering widens each id to
    /// `BlockHash` as it fills a call's prompt, so the pool never holds a second,
    /// wider copy of every id.
    pub hash_ids: Vec<u64>,
    pub tokens: usize,
}

/// One model call: pooled prompt segments + response, timing, usage, and graph.
#[derive(Debug)]
pub(crate) struct AIPerfCall {
    pub segment_refs: Vec<usize>,
    /// Pooled segments that make up the response. A response may span multiple
    /// segments (e.g. an assistant turn plus its tool-call segments), so this is a
    /// list; a single-segment response is just a one-element list.
    pub response_refs: Vec<usize>,
    pub ts_ms: f64,
    pub ttft_ms: Option<f64>,
    pub e2e_latency_ms: Option<f64>,
    pub model: Option<String>,
    pub request_kind: Option<String>,
    pub agent_id: Option<u64>,
    pub parent_agent_id: Option<u64>,
    pub previous_ref: Option<usize>,
    pub compaction: Option<AIPerfCompaction>,
    pub output_tokens: Option<usize>,
}

/// A compaction edge: this turn reset (summarized) the context of `prior_ref`.
#[derive(Debug)]
pub(crate) struct AIPerfCompaction {
    pub prior_ref: Option<usize>,
    pub prior_segments: Option<usize>,
}

// --- wire (serde) structs; deny unknown top-level keys for a strict parse ---

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TraceWire {
    schema: String,
    block_size: usize,
    session_id: u64,
    segments: Vec<SegWire>,
    inference_calls: Vec<CallWire>,
    // Source-wide ValidatedSkip validation precedes this lexical skip, retaining
    // Value's acceptance rules without materializing unused metadata subtrees.
    #[serde(default, rename = "source_metadata")]
    _source_metadata: Option<IgnoredAny>,
    #[serde(default, rename = "hash_id_salt")]
    _hash_id_salt: Option<IgnoredAny>,
    #[serde(default, rename = "time_anchor_ms")]
    _time_anchor_ms: Option<IgnoredAny>,
    #[serde(default, rename = "role_counts")]
    _role_counts: Option<IgnoredAny>,
    #[serde(default, rename = "meta")]
    _meta: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct SegWire {
    role: String,
    hash_ids: Vec<u64>,
    tokens: usize,
    // `kind` / `tool_calls` present in the format but not needed by lowering; the
    // struct is non-strict, so serde ignores them.
}

#[derive(Deserialize)]
struct CallWire {
    #[serde(default)]
    ts: f64,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    request_kind: Option<String>,
    #[serde(default)]
    agent_id: Option<u64>,
    #[serde(default)]
    parent_agent_id: Option<u64>,
    #[serde(default)]
    ttft_ms: Option<f64>,
    #[serde(default)]
    e2e_latency_ms: Option<f64>,
    #[serde(default)]
    previous_ref: Option<usize>,
    #[serde(default)]
    compaction: Option<CompactionWire>,
    #[serde(default)]
    segment_refs: Vec<usize>,
    // A response may cover several pooled segments. `response_refs` is the
    // canonical list; `response_ref` is accepted as a single-segment shorthand
    // and folded in when the list form is absent.
    #[serde(default)]
    response_refs: Vec<usize>,
    #[serde(default)]
    response_ref: Option<usize>,
    #[serde(default)]
    usage: UsageWire,
}

#[derive(Deserialize, Default)]
struct UsageWire {
    #[serde(default)]
    output_tokens: Option<usize>,
    // `input_tokens` / `cache_read_input_tokens` / `tool_usage` are ignored — the
    // adapter derives input length from the referenced segments' exact `tokens`.
}

#[derive(Deserialize)]
struct CompactionWire {
    #[serde(default)]
    prior_ref: Option<usize>,
    #[serde(default)]
    prior_segments: Option<usize>,
}

/// Strictly parse one `aiperf.trace.v1` object that is already a [`Value`].
pub(crate) fn parse_trace(value: Value) -> Result<AIPerfTrace, RecordedTraceError> {
    let wire: TraceWire = serde_json::from_value(value).map_err(invalid_object)?;
    trace_from_wire(wire)
}

/// One `aiperf.trace.v1` session document that has not been decoded yet.
///
/// A document is decoded straight from its own bytes, so the loader never
/// materializes an intermediate [`Value`] tree for the sources it can reach as
/// exact bytes.
pub(crate) enum RawDocument {
    /// The whole source was a single session object, already decoded.
    Wire(TraceWire),
    /// One compact JSONL line, kept as a slice of the source buffer.
    Line { bytes: Bytes, line: usize },
    /// One element of a top-level JSON array.
    Element(Box<RawValue>),
}

impl RawDocument {
    /// Strictly decode this document into one session trace.
    pub(crate) fn parse(self, label: &str) -> Result<AIPerfTrace, RecordedTraceError> {
        match self {
            Self::Wire(wire) => trace_from_wire(wire),
            Self::Line { bytes, line } => {
                let text = std::str::from_utf8(&bytes).map_err(|error| {
                    RecordedTraceError(format!("{label}: not valid UTF-8 JSONL: {error}"))
                })?;
                let wire = decode_wire(text.trim().as_bytes())
                    .map_err(|error| line_error(label, line, error))?;
                trace_from_wire(wire)
            }
            Self::Element(raw) => {
                let wire = decode_wire(raw.get().as_bytes()).map_err(invalid_object)?;
                trace_from_wire(wire)
            }
        }
    }
}

/// Discard a JSON value through the same scalar/container decoding as `Value`.
///
/// Unlike `IgnoredAny`/`RawValue`, `deserialize_any` validates finite JSON
/// numbers, Unicode escapes (including map keys), and the recursion limit.
/// Strings borrow the input or serde's reusable escape buffer; containers retain
/// no children, so validation does not allocate a document tree.
struct ValidatedSkip;

impl<'de> Deserialize<'de> for ValidatedSkip {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> Visitor<'de> for ValidatedSkip {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
        while map.next_key::<Self>()?.is_some() {
            map.next_value::<Self>()?;
        }
        Ok(Self)
    }
}

/// Split one exact `aiperf.trace.v1` source buffer into undecoded documents.
///
/// The framing is the format's own: one session object, an array of them, or one
/// compact object per line (JSONL). A whole-document object is decoded in place
/// while this runs; array elements and JSONL lines stay undecoded so the caller
/// can stop at `root_limit` without parsing documents it will not use.
///
/// JSONL is the fallback for a buffer that is **not one well-formed JSON value**.
/// A schema failure on a well-formed document is a diagnostic about that object,
/// never a re-framing: splitting a pretty-printed object into lines would report
/// its first `{` as `invalid JSON line 1: EOF`.
pub(crate) fn parse_documents(
    bytes: Bytes,
    label: &str,
) -> Result<Vec<RawDocument>, RecordedTraceError> {
    // Every framing must reject the same invalid UTF-8. The whole-object decode
    // skips ignored strings lexically, so a stray byte inside one would
    // otherwise be accepted while the JSONL and array framings reject it.
    std::str::from_utf8(bytes.as_ref())
        .map_err(|error| RecordedTraceError(format!("{label}: not valid UTF-8 JSONL: {error}")))?;
    let Some(first) = bytes
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
    else {
        return Ok(Vec::new());
    };
    // Finish Value-equivalent validation before any schema conversion. On a
    // framing failure the base reader falls back to JSONL, validating every line
    // before schema/duplicate checks, including lines beyond root_limit.
    if serde_json::from_slice::<ValidatedSkip>(bytes.as_ref()).is_err() {
        return jsonl_documents(&bytes, label);
    }
    if first == b'[' {
        if let Ok(elements) = serde_json::from_slice::<Vec<Box<RawValue>>>(bytes.as_ref()) {
            return Ok(elements.into_iter().map(RawDocument::Element).collect());
        }
        return jsonl_documents(&bytes, label);
    }
    match decode_wire(bytes.as_ref()) {
        Ok(wire) => Ok(vec![RawDocument::Wire(wire)]),
        // The strict decode failed. It is a framing failure only if the buffer is
        // not one well-formed JSON value; otherwise the failure is the document's
        // own schema diagnostic and must be reported as one.
        Err(_) if serde_json::from_slice::<&RawValue>(bytes.as_ref()).is_err() => {
            jsonl_documents(&bytes, label)
        }
        Err(error) => Err(invalid_object(error)),
    }
}

/// Split a JSONL buffer into one undecoded document per non-blank line.
///
/// JSONL escapes interior newlines, so a raw `\n` split is a safe record
/// boundary. UTF-8 and blank-line handling happen here, in file order, so a
/// malformed line is reported before any later line is considered.
fn jsonl_documents(bytes: &Bytes, label: &str) -> Result<Vec<RawDocument>, RecordedTraceError> {
    let all: &[u8] = bytes.as_ref();
    let mut documents = Vec::new();
    let mut start = 0_usize;
    let mut line = 0_usize;
    loop {
        line += 1;
        let end = all[start..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(all.len(), |offset| start + offset);
        let text = std::str::from_utf8(&all[start..end]).map_err(|error| {
            RecordedTraceError(format!("{label}: not valid UTF-8 JSONL: {error}"))
        })?;
        if !text.trim().is_empty() {
            serde_json::from_str::<ValidatedSkip>(text.trim())
                .map_err(|error| line_error(label, line, error))?;
            documents.push(RawDocument::Line {
                bytes: bytes.slice(start..end),
                line,
            });
        }
        if end == all.len() {
            return Ok(documents);
        }
        start = end + 1;
    }
}

/// Decode one document's exact JSON text into the wire schema.
///
/// A repeated key is rejected by the derived decoder, but the format has always
/// accepted it with the last occurrence winning: its [`Value`] projection
/// collapses duplicates before decoding, so acceptance never depended on how the
/// source was supplied. Retrying a failed strict decode through that same
/// projection restores exactly that acceptance set. The retry runs only on the
/// error path, so the hot path still never materializes a `Value` tree.
fn decode_wire(bytes: &[u8]) -> Result<TraceWire, serde_json::Error> {
    match serde_json::from_slice::<TraceWire>(bytes) {
        Ok(wire) => Ok(wire),
        Err(strict) if matches!(strict.classify(), Category::Data) => {
            match serde_json::from_slice::<Value>(bytes) {
                Ok(value) => serde_json::from_value::<TraceWire>(value),
                // Not a well-formed value after all; report the strict failure.
                Err(_) => Err(strict),
            }
        }
        Err(strict) => Err(strict),
    }
}

/// Map a wire decode failure onto the loader's diagnostic.
fn invalid_object(error: serde_json::Error) -> RecordedTraceError {
    RecordedTraceError(format!("invalid aiperf.trace.v1 object: {error}"))
}

/// Map one JSONL line's failure onto the loader's diagnostic.
///
/// A syntax failure is a framing failure of that line. Every other failure is a
/// schema failure on the object the line carries, so it keeps the same
/// `invalid aiperf.trace.v1 object` diagnostic the other framings report.
fn line_error(label: &str, line: usize, error: serde_json::Error) -> RecordedTraceError {
    if matches!(error.classify(), Category::Data) {
        invalid_object(error)
    } else {
        RecordedTraceError(format!("{label}: invalid JSON line {line}: {error}"))
    }
}

/// Validate one decoded document and project it onto the adapter's trace model.
fn trace_from_wire(wire: TraceWire) -> Result<AIPerfTrace, RecordedTraceError> {
    if wire.schema != SCHEMA_TAG {
        return Err(RecordedTraceError(format!(
            "aiperf trace schema must be {SCHEMA_TAG:?}, got {:?}",
            wire.schema
        )));
    }
    if wire.block_size == 0 {
        return Err(RecordedTraceError(
            "aiperf trace block_size must be > 0".into(),
        ));
    }

    let segments = wire
        .segments
        .into_iter()
        .map(|seg| AIPerfSegment {
            role: seg.role,
            hash_ids: seg.hash_ids,
            tokens: seg.tokens,
        })
        .collect();

    let calls = wire
        .inference_calls
        .into_iter()
        .map(|call| AIPerfCall {
            segment_refs: call.segment_refs,
            response_refs: if call.response_refs.is_empty() {
                call.response_ref.into_iter().collect()
            } else {
                call.response_refs
            },
            ts_ms: call.ts,
            ttft_ms: call.ttft_ms,
            e2e_latency_ms: call.e2e_latency_ms,
            model: call.model,
            request_kind: call.request_kind,
            agent_id: call.agent_id,
            parent_agent_id: call.parent_agent_id,
            previous_ref: call.previous_ref,
            compaction: call.compaction.map(|c| AIPerfCompaction {
                prior_ref: c.prior_ref,
                prior_segments: c.prior_segments,
            }),
            output_tokens: call.usage.output_tokens,
        })
        .collect();

    Ok(AIPerfTrace {
        id: wire.session_id.to_string(),
        session: wire.session_id,
        block_size: wire.block_size,
        segments,
        calls,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn minimal() -> Value {
        json!({
            "schema": SCHEMA_TAG,
            "session_id": 1,
            "block_size": 16,
            "segments": [{"role": "user", "hash_ids": [1], "tokens": 4}],
            "inference_calls": [{"ts": 0.0, "segment_refs": [0], "usage": {}}]
        })
    }

    #[test]
    fn parses_minimal_session() {
        let trace = parse_trace(minimal()).unwrap();
        assert_eq!(trace.id, "1");
        assert_eq!(trace.block_size, 16);
        assert_eq!(trace.segments.len(), 1);
        assert_eq!(trace.calls.len(), 1);
    }

    #[test]
    fn rejects_wrong_schema_tag() {
        let mut value = minimal();
        value["schema"] = json!("weka.trace.v1");
        assert!(parse_trace(value).is_err());
    }

    #[test]
    fn rejects_zero_block_size() {
        let mut value = minimal();
        value["block_size"] = json!(0);
        assert!(parse_trace(value).is_err());
    }

    #[test]
    fn rejects_unknown_top_level_key() {
        let mut value = minimal();
        value["surprise"] = json!(true);
        assert!(parse_trace(value).is_err());
    }

    #[test]
    fn pretty_printed_schema_error_is_not_reframed_as_jsonl() {
        // Framing is decided by syntax alone: a well-formed document with a
        // schema failure stays one object and reports the object diagnostic.
        let mut value = minimal();
        value["block_size"] = json!("sixteen");
        let bytes = Bytes::from(serde_json::to_vec_pretty(&value).unwrap());
        let error = parse_documents(bytes, "test")
            .err()
            .expect("a schema error must be rejected while framing");
        let message = error.to_string();
        assert!(
            message.contains("invalid aiperf.trace.v1 object"),
            "{message}"
        );
        assert!(!message.contains("invalid JSON line"), "{message}");
    }

    #[test]
    fn repeated_keys_keep_the_last_value() {
        // The `Value` projection this format has always accepted collapses a
        // repeated key to its last occurrence; decoding straight from the wire
        // must accept the same document.
        let bytes = Bytes::from_static(
            br#"{"schema":"aiperf.trace.v1","session_id":1,"block_size":16,
                 "segments":[{"role":"user","hash_ids":[1],"tokens":4}],
                 "session_id":2,
                 "inference_calls":[{"ts":0.0,"segment_refs":[0],"usage":{}}]}"#,
        );
        let documents = parse_documents(bytes, "test").unwrap();
        assert_eq!(documents.len(), 1);
        let trace = documents.into_iter().next().unwrap().parse("test").unwrap();
        assert_eq!(trace.id, "2");
    }

    #[test]
    fn ignored_fields_keep_value_validation_in_every_framing() {
        let deep = format!("{}0{}", "[".repeat(128), "]".repeat(128));
        let invalid = [
            r#"{"huge":1e400}"#,
            r#""\uD800""#,
            r#"{"\uDC00":0}"#,
            deep.as_str(),
        ];
        let base = serde_json::to_string(&minimal()).unwrap();
        for field in [
            "source_metadata",
            "hash_id_salt",
            "time_anchor_ms",
            "role_counts",
            "meta",
        ] {
            for value in invalid {
                let object = format!("{},\"{field}\":{value}}}", &base[..base.len() - 1]);
                assert!(serde_json::from_str::<Value>(&object).is_err(), "{object}");
                for source in [
                    object.clone(),
                    format!("[{object}]"),
                    format!("{base}\n{object}\n"),
                ] {
                    assert!(
                        parse_documents(Bytes::from(source.clone()), "test").is_err(),
                        "{source}"
                    );
                }
            }
        }
    }

    #[test]
    fn validating_skip_matches_value_for_valid_scalars_and_containers() {
        for source in [
            r#"{"key":[null,true,false,-1,18446744073709551615,1e300,"text"],"123":0}"#,
            r#"{"repeated":1,"repeated":2}"#,
            "[]",
            "{}",
        ] {
            assert!(serde_json::from_str::<Value>(source).is_ok(), "{source}");
            assert!(
                serde_json::from_str::<ValidatedSkip>(source).is_ok(),
                "{source}"
            );
        }
    }

    /// `ValidatedSkip` retains nothing, so there is no decoded value to compare.
    /// What it must match is `Value`'s accept/reject decision, input by input.
    #[test]
    fn validating_skip_agrees_with_value_on_rejected_inputs() {
        let too_deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        for source in [
            r#"{"key":"\ud800"}"#,
            r#"{"\ud800":1}"#,
            r#"{"key":1e999}"#,
            r#"{"key":"bad \q escape"}"#,
            r#"{"key":1,}"#,
            r#"{"key":"#,
            "[1,2",
            "nul",
            "{} {}",
            too_deep.as_str(),
        ] {
            let value = serde_json::from_str::<Value>(source);
            let skip = serde_json::from_str::<ValidatedSkip>(source);
            assert!(value.is_err(), "Value must reject {source}");
            assert!(
                skip.is_err(),
                "ValidatedSkip must reject what Value rejects: {source}"
            );
        }
    }

    #[test]
    fn invalid_utf8_in_an_ignored_field_is_rejected_by_every_framing() {
        // A 0xFF byte inside an ignored string was skipped lexically by the
        // whole-object decode, so that framing accepted it while the JSONL and
        // array framings rejected it. Acceptance must not depend on framing.
        let base = serde_json::to_vec(&minimal()).unwrap();
        let close = base.iter().rposition(|byte| *byte == b'}').unwrap();
        let mut object = base[..close].to_vec();
        object.extend_from_slice(b",\"meta\":{\"note\":\"");
        object.push(0xFF);
        object.extend_from_slice(b"\"}}");

        let mut array = vec![b'['];
        array.extend_from_slice(&object);
        array.push(b']');

        let mut jsonl = object.clone();
        jsonl.push(b'\n');

        for (framing, payload) in [("whole object", object), ("array", array), ("JSONL", jsonl)] {
            let error = parse_documents(Bytes::from(payload), "test")
                .err()
                .unwrap_or_else(|| panic!("{framing} must reject invalid UTF-8"));
            assert!(
                error.to_string().contains("not valid UTF-8"),
                "{framing}: {error}"
            );
        }
    }
}
