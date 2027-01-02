// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral SSE message model and parser.
//!
//! These are the SSE *data* types (the parsed message and its fields), not the
//! streaming reader. They are boundary-owned here so
//! [`super::response::Response`] can hold an [`SseMessage`] without a dependency
//! on the HTTP transport; the SSE *reader* that produces them lives in the
//! `crate::transport_http_wire::sse` module.

use std::borrow::Cow;

use crate::cpython_compat::repr::{python_repr_str, value_is_falsy};
use smallvec::SmallVec;

/// Inline capacity for an SSE message's fields. Almost every frame carries a
/// single `data:` field; `event`/`id`/comment stay inline too, so the common
/// per-token frame parses without a heap allocation for the field list.
type SseFields = SmallVec<[SseField; 4]>;

/// Request-failing SSE message classification selected by execution semantics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SseErrorPolicy {
    /// Native contract: named errors and truthy structured data envelopes fail.
    #[default]
    StructuredEnvelopes,
    /// Named-events-only contract: only named error events fail transport admission.
    NamedEventsOnly,
}

/// A named SSE field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseFieldName {
    Data,
    Event,
    Id,
    Retry,
    Comment,
    Other(String),
}

impl SseFieldName {
    fn from_str(s: &str) -> Self {
        match s {
            "data" => Self::Data,
            "event" => Self::Event,
            "id" => Self::Id,
            "retry" => Self::Retry,
            // The oracle names the empty-name (`:`) field "comment", so a
            // literal `comment:` field lands on the same name there; map both
            // spellings here. Exact match only: `Comment:` is not a comment.
            "" | "comment" => Self::Comment,
            other => Self::Other(other.to_string()),
        }
    }

    // The field's raw wire spelling, for callers that need a case-insensitive
    // comparison against the original field name.
    fn raw(&self) -> &str {
        match self {
            Self::Data => "data",
            Self::Event => "event",
            Self::Id => "id",
            Self::Retry => "retry",
            Self::Comment => "",
            Self::Other(name) => name,
        }
    }
}

/// A single field within an SSE message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseField {
    pub name: SseFieldName,
    pub value: Option<String>,
}

/// One SSE message (delimited by a blank line), timestamped at arrival.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseMessage {
    /// Clock-nanoseconds when this message arrived.
    pub perf_ns: i64,
    /// Parsed fields, in order.
    pub packets: SseFields,
}

/// An error classified from an SSE message: either a named `event: error`
/// signal or an OpenAI-compatible structured `{"error": ...}` data envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseError {
    /// The detail text. Readers wrap it as `Error occurred in SSE response:
    /// <detail>` when raising the transport error — except the
    /// recursion-limit escape, which propagates bare like the oracle's
    /// uncaught `TypeError`.
    pub message: String,
    /// Pseudo-status code: a structured envelope's own integer `code` when it
    /// is in 400..=599, otherwise 502 (the oracle's `SSEResponseError`
    /// default). `None` for the recursion-limit escape: the oracle's
    /// `orjson.dumps` raises an uncaught `TypeError`, which carries no code.
    pub code: Option<u16>,
}

/// The oracle's uncaught-`TypeError` message when `orjson.dumps` hits its
/// recursion limit (orjson 3.x, probed at the pinned oracle).
const RECURSION_LIMIT_MESSAGE: &str = "Recursion limit reached";

/// The substring marker that gates the structured-envelope JSON decode,
/// mirroring the oracle PR ai-dynamo/aiperf#1330's cheap prefilter: normal
/// per-token frames never pay for the decode.
const STRUCTURED_ERROR_MARKER: &str = "\"error\"";

/// Classify a candidate SSE `data:` payload as a structured error envelope,
/// mirroring ai-dynamo/aiperf#1330's `_raise_for_data_error`, with shared behavior
/// pinned by the corpus (ai-dynamo/aiperf @ 30e1005d6).
///
/// Returns `None` for payloads that are not JSON objects with a truthy
/// top-level `error` key. A structured error's `code` is preserved only when
/// it is an integer in 400..=599 (JSON booleans are a distinct type, so the
/// oracle's bool exclusion is structural here); anything else falls back to
/// the oracle's 502 default. The message is the envelope's string `message`
/// when present, else a compact JSON re-serialization of the error value —
/// byte-identical to the oracle's `orjson.dumps` fallback because this crate
/// declares serde_json's `preserve_order` (insertion order and duplicate-key
/// position) and `float_roundtrip` (correctly-rounded parsing; the
/// shortest-roundtrip spelling itself is serde_json's zmij backend either
/// way) features rather than relying on the binary's feature unification.
/// One disclosed residual: serde_json parses the integer literal
/// `-0` as the float -0.0 where orjson keeps the integer 0, so an error
/// value carrying `-0` renders `-0.0` here versus `0` from the oracle
/// (`-0.0` and `-0e0` render `-0.0` on both engines) — classification and
/// code are unaffected.
///
/// Nesting-depth parity with the oracle's orjson (probed at the pin):
/// the envelope decodes to a depth of 1024 (`orjson.loads` fails past that —
/// the oracle treats the payload as a non-error), and an error value deeper
/// than 254 on a `dumps` path surfaces the oracle's uncaught
/// `TypeError("Recursion limit reached")` — a code-less escape, not an
/// `SSEResponseError`. The envelope depth is measured by an iterative
/// pre-scan, and serde_json's recursion limit is lifted only under that
/// bound, so a hostile payload never reaches a recursive parser.
fn structured_data_error(data: &str) -> Option<SseError> {
    if !data.contains(STRUCTURED_ERROR_MARKER) {
        return None;
    }
    let depth = json_envelope_depth(data);
    if depth > 1024 {
        // orjson.loads raises past 1024 levels; the oracle's
        // `_raise_for_data_error` returns on that decode error, so a
        // too-deep envelope is content, not an error.
        return None;
    }
    if depth <= 127 {
        // serde_json's default recursion limit rejects an envelope at depth
        // 128, so shallow envelopes take the plain parser.
        let payload: serde_json::Value = serde_json::from_str(data).ok()?;
        return classify_envelope(&payload);
    }
    // Deep padding around an absent or falsy `error` is ordinary content and
    // can repeat on every frame, so it must not reach the large-stack decode.
    if !deep_envelope_has_truthy_error(data) {
        return None;
    }
    decode_deep_envelope(data)
}

/// The top-level `error` member of an envelope, located without building the
/// rest of the document.
struct TopLevelError<'a>(Option<&'a serde_json::value::RawValue>);

impl<'de> serde::Deserialize<'de> for TopLevelError<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Members;
        impl<'de> serde::de::Visitor<'de> for Members {
            type Value = TopLevelError<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                // Like `serde_json::Map`, the last duplicate key wins.
                let mut error = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "error" {
                        error = Some(map.next_value::<&'de serde_json::value::RawValue>()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(TopLevelError(error))
            }
        }
        deserializer.deserialize_map(Members)
    }
}

/// Whether a deep envelope can classify as an error at all.
///
/// serde_json skips `IgnoredAny` and `RawValue` members with an iterative
/// scanner that is no stricter than its `Value` parser, so a document this
/// pass rejects also fails the full decode, and an absent or falsy `error`
/// classifies as content either way. Only a truthy `error` needs the full
/// decode, and that frame fails its request.
fn deep_envelope_has_truthy_error(data: &str) -> bool {
    let Ok(TopLevelError(Some(error))) = serde_json::from_str::<TopLevelError<'_>>(data) else {
        return false;
    };
    let text = error.get();
    // A container this deep is non-empty, hence truthy; a shallower value
    // parses safely with the default recursion limit.
    json_envelope_depth(text) > 127
        || serde_json::from_str::<serde_json::Value>(text)
            .is_ok_and(|value| !value_is_falsy(&value))
}

/// Decode and classify a deep envelope on a dedicated large-stack thread.
/// serde_json's parser and a `Value`'s drop both recurse per nesting level,
/// and debug frames are fat enough that ~1000 levels overflow a default
/// 2 MiB worker stack; the pre-scan has already bounded the input at 1024
/// levels, and the parsed value is consumed AND dropped inside the thread,
/// so no input-driven recursion ever touches a caller's stack. The blocking `join` parks the caller for the parse — the
/// same O(bytes) work the inline parser would do on the shallow path; the
/// thread exists for stack headroom, not latency, and runs only for frames
/// the pre-scan measured at 128..=1024 levels whose top-level `error` is
/// truthy ([`deep_envelope_has_truthy_error`]). Such a frame fails its
/// request, so repeated content frames never reach it. The one residual:
/// a value the iterative pass accepts but the full parse rejects (an
/// out-of-range number or a lone surrogate escape beside a truthy error)
/// decodes as content and does not end the request.
fn decode_deep_envelope(data: &str) -> Option<SseError> {
    #[cfg(test)]
    DEEP_DECODES.with(|count| count.set(count.get() + 1));
    let data = data.to_owned();
    let spawned = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let mut deserializer = serde_json::Deserializer::from_str(&data);
            deserializer.disable_recursion_limit();
            let payload =
                <serde_json::Value as serde::Deserialize>::deserialize(&mut deserializer).ok()?;
            // Match `serde_json::from_str`'s trailing-content check (and
            // orjson's "unexpected content after document"): a valid document
            // followed by trailing text is a decode failure, hence content.
            deserializer.end().ok()?;
            classify_envelope(&payload)
        });
    // A classify panic would be a bug; a pathological envelope must still
    // not crash the run, so join/spawn failures degrade the frame to content.
    spawned
        .ok()
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default()
}

#[cfg(test)]
thread_local! {
    /// Large-stack decodes started from this thread.
    static DEEP_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Classify the decoded envelope: the top-level truthy `error` key's message
/// and code, per the oracle's `_raise_for_data_error`.
fn classify_envelope(payload: &serde_json::Value) -> Option<SseError> {
    let error = payload.get("error")?;
    if value_is_falsy(error) {
        return None;
    }
    // orjson.dumps raises past depth 254. The oracle calls it only on these
    // two paths (a string error, and an object with a string message, never
    // reach it), so the depth gate fires exactly there.
    let too_deep = || json_value_depth(error) > 254;
    let recursion_limit = || SseError {
        message: RECURSION_LIMIT_MESSAGE.to_owned(),
        code: None,
    };
    let mut code = 502_u16;
    let message = match error {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::Number(n)) = map.get("code")
                && let Some(c) = n.as_i64()
                && (400..=599).contains(&c)
            {
                code = c as u16;
            }
            match map.get("message") {
                Some(serde_json::Value::String(s)) => s.clone(),
                _ => {
                    if too_deep() {
                        return Some(recursion_limit());
                    }
                    serde_json::to_string(error)
                        .unwrap_or_else(|_| "unserializable SSE error envelope".to_string())
                }
            }
        }
        serde_json::Value::String(s) => s.clone(),
        other => {
            if too_deep() {
                return Some(recursion_limit());
            }
            serde_json::to_string(other)
                .unwrap_or_else(|_| "unserializable SSE error envelope".to_string())
        }
    };
    Some(SseError {
        message,
        code: Some(code),
    })
}

/// Maximum JSON container nesting in `text`, scanned iteratively with string
/// contents and escapes skipped — byte iteration is safe because the
/// significant characters (`"`, `\`, brackets) are ASCII and UTF-8
/// continuation bytes never alias them. A scalar or non-JSON text measures 0.
fn json_envelope_depth(text: &str) -> usize {
    let mut depth = 0_usize;
    let mut max_depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    for byte in text.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max_depth
}

/// Nesting depth of a parsed JSON value: a container is one level plus its
/// deepest child, a scalar is 0 (so `[]` is 1). Iterative because it must
/// also measure values past serde_json's default recursion limit — it runs
/// on every dumps-path error value, shallow ones included.
fn json_value_depth(value: &serde_json::Value) -> usize {
    let mut max_depth = 0_usize;
    let mut stack = vec![(value, 0_usize)];
    while let Some((value, depth)) = stack.pop() {
        let child_depth = depth + 1;
        match value {
            serde_json::Value::Array(items) => {
                max_depth = max_depth.max(child_depth);
                for item in items {
                    stack.push((item, child_depth));
                }
            }
            serde_json::Value::Object(map) => {
                max_depth = max_depth.max(child_depth);
                for item in map.values() {
                    stack.push((item, child_depth));
                }
            }
            _ => {}
        }
    }
    max_depth
}

impl SseMessage {
    /// Parse a raw (already delimiter-stripped) SSE message.
    ///
    /// Mirrors the oracle's `SSEMessage.parse`. Fast path:
    /// a message with no `\n` and no `\r` that starts with `data:` is a single
    /// data field, so it parses without the line loop. Otherwise the message is
    /// normalized (`\r\n` and a lone `\r` become `\n`) and split on `\n` alone,
    /// each line splits at its first colon, an empty name denotes a comment,
    /// and a colon-less line is name-only. A continuation after an unterminated
    /// `data: {` value is appended with an escaped `\n`.
    ///
    /// Only ASCII space and tab are trimmed at field edges. Every other
    /// separator — U+0085, U+2028, U+2029, `\x0b`, `\x0c`, `\x1c`-`\x1f` — is
    /// data, matching the oracle's `str.strip(" \t")` and its `split("\n")`
    /// field boundary set (ai-dynamo/aiperf#1535, ai-dynamo/aiperf#1571).
    pub fn parse(raw: &str, perf_ns: i64) -> Self {
        if !raw.contains('\n') && !raw.contains('\r') && raw.starts_with("data:") {
            let mut packets = SseFields::new();
            packets.push(SseField {
                name: SseFieldName::Data,
                value: Some(strip_sse_padding(&raw["data:".len()..]).to_string()),
            });
            return Self { perf_ns, packets };
        }

        // SSE fields end at CR/LF; Unicode line separators belong to the data.
        // One pass allocates the normalized text once; the previous chained
        // `str::replace` allocated an intermediate `String` for the `\r\n` pass
        // and then a second for the lone-`\r` pass.
        let normalized: Cow<'_, str> = if raw.contains('\r') {
            Cow::Owned(normalize_line_endings(raw))
        } else {
            Cow::Borrowed(raw)
        };

        let mut packets: SseFields = SmallVec::new();
        for line in normalized.split('\n') {
            let line = strip_sse_padding(line);
            if line.is_empty() {
                continue;
            }

            if let Some(last) = packets.last_mut()
                && let Some(prev) = &last.value
                && prev.starts_with('{')
                && !prev.ends_with('}')
                && !line.starts_with("data:")
            {
                last.value = Some(format!("{prev}\\n{line}"));
                continue;
            }

            match line.split_once(':') {
                None => packets.push(SseField {
                    name: SseFieldName::from_str(strip_sse_padding(line)),
                    value: None,
                }),
                Some((name, value)) => {
                    let name = SseFieldName::from_str(strip_sse_padding(name));
                    packets.push(SseField {
                        name,
                        value: Some(strip_sse_padding(value).to_string()),
                    });
                }
            }
        }
        Self { perf_ns, packets }
    }

    /// Build the single-`data:` message a newline-delimited line maps to.
    ///
    /// Byte-identical to `parse(&format!("data: {value}"), perf_ns)`, without
    /// the intermediate framed `String` and its re-parse. That equivalence
    /// holds whenever `value` carries neither `\n` nor `\r` — the shape every
    /// NDJSON and AWS eventstream line has once its framing newline is
    /// stripped, and the shape `parse`'s own fast path recognizes. A value
    /// carrying a bare `\r` still routes through `parse`, whose `\r`-to-`\n`
    /// normalization would split it into further fields.
    ///
    /// Padding is `" \t"` only, like `parse`. The NDJSON reader pre-trims with
    /// Rust `str::trim()`, which does not strip `\x1c`-`\x1f`, so an NDJSON line
    /// edged with those bytes keeps them in the `data` value.
    #[must_use]
    pub fn from_data_line(value: &str, perf_ns: i64) -> Self {
        if value.contains(['\n', '\r']) {
            return Self::parse(&format!("data: {value}"), perf_ns);
        }
        let mut packets = SseFields::new();
        packets.push(SseField {
            name: SseFieldName::Data,
            value: Some(strip_sse_padding(value).to_string()),
        });
        Self { perf_ns, packets }
    }

    /// True if any `data:` field is the `[DONE]` sentinel.
    pub fn is_done(&self) -> bool {
        self.packets
            .iter()
            .any(|p| p.name == SseFieldName::Data && p.value.as_deref() == Some("[DONE]"))
    }

    /// Classify this message as a request-failing error, if it is one.
    ///
    /// Two error shapes are recognized:
    ///
    /// - A named `event: error` field (matched case-insensitively, ASCII only,
    ///   mirroring Python's `casefold()` in `inspect_message_for_error` --
    ///   full-Unicode folding vs. ASCII-only is a
    ///   distinction without a difference for the literal ASCII strings
    ///   compared here). Its first comment field supplies the message; without
    ///   a comment, a structured data error supplies message and code before
    ///   the unknown-error fallback. This is the only case-insensitive
    ///   comparison in SSE handling -- general field classification (`data()`,
    ///   `is_done()`) stays exact-match, matching Python's
    ///   `extract_data_content`/`get_json`.
    /// - An OpenAI-compatible structured `{"error": ...}` envelope in the
    ///   `data:` payload (`structured_data_error`), which fails the request
    ///   even when the HTTP status is 200 and the stream later terminates
    ///   with `[DONE]`. This mirrors ai-dynamo/aiperf#1330: behavior shared with
    ///   the oracle (oracle pin 30e1005d6) and pinned by the `single_data_structured_error_envelope` case
    ///   in `conformance.json`.
    ///
    /// Precedence mirrors `inspect_message_for_error`: a named
    /// error's comment wins; then a structured data error; then the
    /// unknown-error fallback for a comment-less named error.
    pub fn error(&self) -> Option<SseError> {
        self.error_with_policy(SseErrorPolicy::StructuredEnvelopes)
    }

    /// Classify an error under the execution-selected response contract.
    ///
    /// Named-event-only admission deliberately ignores structured data, including
    /// its precedence over a comment-less named error's unknown-error fallback.
    /// Endpoint parsing and inference validity remain independent of admission.
    pub fn error_with_policy(&self, policy: SseErrorPolicy) -> Option<SseError> {
        // A lone data field cannot be a named error. Only the Native
        // structured-envelope policy inspects its payload.
        if self.packets.len() == 1 && self.packets[0].name == SseFieldName::Data {
            return match policy {
                SseErrorPolicy::StructuredEnvelopes => self.packets[0]
                    .value
                    .as_deref()
                    .and_then(structured_data_error),
                SseErrorPolicy::NamedEventsOnly => None,
            };
        }

        let mut has_error_event = false;
        let mut has_data_error_candidate = false;
        for packet in &self.packets {
            if packet.name == SseFieldName::Data {
                if policy == SseErrorPolicy::StructuredEnvelopes
                    && packet
                        .value
                        .as_deref()
                        .is_some_and(|v| v.contains(STRUCTURED_ERROR_MARKER))
                {
                    has_data_error_candidate = true;
                }
                continue;
            }
            if packet.name.raw().eq_ignore_ascii_case("event")
                && packet
                    .value
                    .as_deref()
                    .is_some_and(|v| v.eq_ignore_ascii_case("error"))
            {
                has_error_event = true;
            }
        }

        if has_error_event {
            let comment = self
                .packets
                .iter()
                .find(|p| p.name == SseFieldName::Comment)
                .and_then(|p| p.value.clone());
            if let Some(comment) = comment {
                return Some(SseError {
                    message: comment,
                    code: Some(502),
                });
            }
        }

        if has_data_error_candidate
            && let Some(data) = self.data()
            && let Some(error) = structured_data_error(&data)
        {
            return Some(error);
        }

        if has_error_event {
            // Python's fallback interpolates the SSEMessage itself
            // (`f"Unknown error in SSE response: {message}"`),
            // which embeds its packets via the dataclass repr, rather than a
            // fixed string -- so a comment-less error event still surfaces its
            // other fields (e.g. a `data:` payload) to the caller.
            return Some(SseError {
                message: format!(
                    "Unknown error in SSE response: {}",
                    python_message_repr(self)
                ),
                code: Some(502),
            });
        }
        None
    }

    /// The combined `data:` payload (used to extract JSON chunks).
    ///
    /// Per the SSE spec, and matching Python's `SSEMessage.get_json`,
    /// multiple `data:` fields in one message are
    /// combined newline-joined, skipping empty values; an empty or `[DONE]`
    /// result is treated as absent.
    ///
    /// Returns a borrowed `Cow` whenever the message carries exactly one
    /// `data:` field, regardless of how many sibling fields (e.g. `event:`)
    /// it has alongside it -- the join over a single element always
    /// reproduces that element's value, so this is a value-preserving
    /// optimization, not a parity divergence from Python's own
    /// `len(self.packets) == 1` fast path: Python's condition additionally
    /// requires the `data:` field be the message's *only* field, but for a
    /// lone `data:` field with any number of sibling fields the join branch
    /// (`extract_data_content`/`get_json`) provably computes the identical
    /// string, so widening the borrowed
    /// path here changes only allocation behavior. This matters for every
    /// dialect that sends an `event:` line alongside each `data:` frame
    /// (Anthropic Messages, Responses API) -- without this, every streamed
    /// token from those dialects would fall into the allocating join path.
    /// Only a genuine multi-`data:`-field message still allocates.
    pub fn data(&self) -> Option<Cow<'_, str>> {
        let mut data_fields = self.packets.iter().filter(|p| p.name == SseFieldName::Data);
        let data_content: Option<Cow<'_, str>> = match (data_fields.next(), data_fields.next()) {
            (Some(only), None) => only.value.as_deref().map(Cow::Borrowed),
            _ => {
                let joined = self
                    .packets
                    .iter()
                    .filter(|p| p.name == SseFieldName::Data)
                    .filter_map(|p| p.value.as_deref())
                    .filter(|value| !value.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if joined.is_empty() {
                    None
                } else {
                    Some(Cow::Owned(joined))
                }
            }
        };
        match data_content.as_deref() {
            None | Some("") | Some("[DONE]") => None,
            _ => data_content,
        }
    }
}

/// Trim the oracle's SSE message-edge padding: ASCII space, tab, CR and LF.
///
/// The oracle strips these *bytes* before decoding
/// (`bytearray.strip(b" \t\r\n")`), so a message edge made of anything else —
/// U+0085, U+2028, U+2029, `\x0b`, `\x0c`, `\x1c`-`\x1f` — is data and reaches
/// the field parser intact (ai-dynamo/aiperf#1571).
pub fn strip_sse_message_padding(bytes: &[u8]) -> &[u8] {
    fn is_padding(byte: &u8) -> bool {
        matches!(*byte, b' ' | b'\t' | b'\r' | b'\n')
    }
    let Some(first) = bytes.iter().position(|byte| !is_padding(byte)) else {
        return &bytes[bytes.len()..];
    };
    let last = bytes
        .iter()
        .rposition(|byte| !is_padding(byte))
        .unwrap_or(first);
    &bytes[first..=last]
}

/// Trim the oracle's SSE field padding: ASCII space and tab only
/// (`str.strip(" \t")`), so a Unicode or C0 separator at a field or value edge
/// stays part of the data (ai-dynamo/aiperf#1571).
fn strip_sse_padding(value: &str) -> &str {
    value.trim_matches(|c: char| matches!(c, ' ' | '\t'))
}

/// Normalize `\r\n` and a lone `\r` to `\n` in a single allocation.
///
/// Byte-identical to `raw.replace("\r\n", "\n").replace('\r', "\n")`, which
/// allocated twice. Byte-level is safe because `\r` (`0x0D`) never occurs inside
/// a UTF-8 multi-byte sequence, so every slice boundary taken here is a char
/// boundary.
fn normalize_line_endings(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut start = 0;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'\r' {
            out.push_str(&raw[start..index]);
            out.push('\n');
            index += if bytes.get(index + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            start = index;
        } else {
            index += 1;
        }
    }
    out.push_str(&raw[start..]);
    out
}

/// The oracle's dataclass repr for a message:
/// `SSEMessage(perf_ns=123, packets=[SSEField(name='event', value='error')])`.
/// Field names render as Python string reprs of the oracle's name spellings —
/// `'comment'` for both `:` and `comment:` lines, the raw wire name for
/// unmodeled fields — and a value-less field is Python `None`.
fn python_message_repr(message: &SseMessage) -> String {
    let packets = message
        .packets
        .iter()
        .map(|packet| {
            let name = match &packet.name {
                SseFieldName::Data => "data",
                SseFieldName::Event => "event",
                SseFieldName::Id => "id",
                SseFieldName::Retry => "retry",
                SseFieldName::Comment => "comment",
                SseFieldName::Other(name) => name.as_str(),
            };
            let value = match packet.value.as_deref() {
                Some(value) => python_repr_str(value),
                None => "None".to_owned(),
            };
            format!("SSEField(name={}, value={value})", python_repr_str(name))
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "SSEMessage(perf_ns={}, packets=[{packets}])",
        message.perf_ns
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_ending_normalization_matches_chained_replace() {
        for raw in [
            "",
            "a",
            "\r",
            "\n",
            "\r\n",
            "\r\r",
            "\r\r\n",
            "\r\n\r\n",
            "a\rb",
            "a\r\nb",
            "a\r\n\r\nb",
            "data: a\r\ndata: b",
            "data: {\"x\":\"a\rb\"}",
            "data: a\rdata: b",
        ] {
            assert_eq!(
                normalize_line_endings(raw),
                raw.replace("\r\n", "\n").replace('\r', "\n"),
                "normalization of {raw:?}"
            );
        }
    }

    #[test]
    fn parses_data_field() {
        let m = SseMessage::parse("data: {\"a\":1}", 100);
        assert_eq!(m.perf_ns, 100);
        assert_eq!(m.packets.len(), 1);
        assert_eq!(m.packets[0].name, SseFieldName::Data);
        assert_eq!(m.packets[0].value.as_deref(), Some("{\"a\":1}"));
    }

    #[test]
    fn unicode_separators_at_value_edges_are_data() {
        // Only ASCII space and tab are field padding; every other separator
        // the oracle's `str.strip()` would eat is content
        // (ai-dynamo/aiperf#1571).
        for separator in [
            '\u{85}', '\u{a0}', '\u{2028}', '\u{2029}', '\u{b}', '\u{c}', '\u{1c}', '\u{1f}',
        ] {
            let raw = format!("data: {separator}a{separator}");
            let expected = format!("{separator}a{separator}");
            let message = SseMessage::parse(&raw, 1);
            assert_eq!(
                message.packets[0].value.as_deref(),
                Some(expected.as_str()),
                "value edge {separator:?}"
            );
        }
    }

    #[test]
    fn only_lf_ends_a_field_line() {
        // SSE fields end at CR/LF; Unicode line separators and the C0 record
        // separators belong to the data (ai-dynamo/aiperf#1535).
        for separator in [
            '\u{85}', '\u{2028}', '\u{2029}', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}',
        ] {
            let raw = format!("data: a{separator}data: b\ndata: c");
            let expected = format!("a{separator}data: b");
            let message = SseMessage::parse(&raw, 1);
            assert_eq!(message.packets.len(), 2, "line boundary {separator:?}");
            assert_eq!(
                message.packets[0].value.as_deref(),
                Some(expected.as_str()),
                "first field {separator:?}"
            );
            assert_eq!(
                message.packets[1].value.as_deref(),
                Some("c"),
                "second field {separator:?}"
            );
        }
    }

    #[test]
    fn cr_and_crlf_still_end_a_field_line() {
        for raw in ["data: a\rdata: b", "data: a\r\ndata: b"] {
            let message = SseMessage::parse(raw, 1);
            assert_eq!(message.packets.len(), 2, "{raw:?}");
            assert_eq!(message.packets[0].value.as_deref(), Some("a"), "{raw:?}");
            assert_eq!(message.packets[1].value.as_deref(), Some("b"), "{raw:?}");
        }
    }

    #[test]
    fn from_data_line_matches_the_framed_parse() {
        // The direct constructor must be indistinguishable from formatting the
        // line as an SSE `data:` field and parsing it, for every line shape an
        // NDJSON or eventstream reader can hand it.
        for value in [
            "{\"a\":1}",
            "[DONE]",
            "  {\"a\":1}  ",
            "",
            "   ",
            "data: nested",
            "event: not-a-field",
            "{\"a\":\"line\\nbreak\"}",
            "a\rb",
            "\r\n",
            "{\"a\":1}\r",
            "\u{1c}",
        ] {
            let framed = format!("data: {value}");
            assert_eq!(
                SseMessage::from_data_line(value, 7),
                SseMessage::parse(&framed, 7),
                "from_data_line({value:?}) must equal parse({framed:?})"
            );
        }
    }

    #[test]
    fn multiple_data_fields_are_newline_joined() {
        // Per the SSE spec, and matching Python's SSEMessage.extract_data_content,
        // multiple `data:` fields in one message combine
        // into one payload joined by `\n`, skipping any empty `data:` value.
        let raw = "data: line1\ndata: line2\ndata: \ndata: line3";
        let m = SseMessage::parse(raw, 1);
        assert_eq!(m.data().as_deref(), Some("line1\nline2\nline3"));
    }

    #[test]
    fn single_data_field_alongside_other_fields_is_returned_unjoined() {
        // `event:`+`data:` per frame is how Anthropic Messages and the
        // Responses API stream every token, so this must stay on the
        // borrowed (no-allocation) path, not just return the right value.
        let raw = "event: message\ndata: {\"a\":1}";
        let m = SseMessage::parse(raw, 1);
        let data = m.data().expect("data present");
        assert_eq!(data.as_ref(), "{\"a\":1}");
        assert!(matches!(data, Cow::Borrowed(_)), "must not allocate");
    }

    #[test]
    fn field_without_colon_has_no_value() {
        let m = SseMessage::parse("data", 1);
        assert_eq!(m.packets[0].name, SseFieldName::Data);
        assert_eq!(m.packets[0].value, None);
    }

    #[test]
    fn empty_field_name_is_comment() {
        let m = SseMessage::parse(": this is a comment", 1);
        assert_eq!(m.packets[0].name, SseFieldName::Comment);
        assert_eq!(m.packets[0].value.as_deref(), Some("this is a comment"));
    }

    #[test]
    fn json_continuation_line_is_appended_with_escaped_newline() {
        let m = SseMessage::parse("data: {\"x\":\n1}", 1);
        assert_eq!(m.packets.len(), 1);
        assert_eq!(m.packets[0].value.as_deref(), Some("{\"x\":\\n1}"));
    }

    #[test]
    fn done_sentinel_detected() {
        let m = SseMessage::parse("data: [DONE]", 1);
        assert!(m.is_done());
    }

    #[test]
    fn named_event_policy_admits_structured_envelopes_without_changing_native() {
        for raw in [
            "data: {\"error\":\"overloaded\"}",
            "id: 7\ndata: {\"error\":\"overloaded\"}",
            "event: message\ndata: {\"error\":\"overloaded\"}",
        ] {
            let message = SseMessage::parse(raw, 1);
            assert!(message.error().is_some(), "{raw}");
            assert_eq!(
                message.error_with_policy(SseErrorPolicy::NamedEventsOnly),
                None,
                "{raw}"
            );
        }
    }

    #[test]
    fn named_event_policy_keeps_comment_and_unknown_error_precedence() {
        let message = SseMessage::parse(
            "EVENT: ERROR\n: first\n: second\ndata: {\"error\":{\"message\":\"overloaded\",\"code\":429}}",
            1,
        );
        let error = message
            .error_with_policy(SseErrorPolicy::NamedEventsOnly)
            .unwrap();
        assert_eq!(error.message, "first");
        assert_eq!(error.code, Some(502));
        let message = SseMessage::parse("event: error\ndata: {\"error\":\"overloaded\"}", 1);
        let error = message
            .error_with_policy(SseErrorPolicy::NamedEventsOnly)
            .unwrap();
        assert_eq!(
            error.message,
            "Unknown error in SSE response: SSEMessage(perf_ns=1, \
             packets=[SSEField(name='event', value='error'), \
             SSEField(name='data', value='{\"error\":\"overloaded\"}')])"
        );
        assert_eq!(error.code, Some(502));
        assert_eq!(message.error().unwrap().message, "overloaded");
    }

    #[test]
    fn named_event_policy_keeps_healthy_and_malformed_data_admissible() {
        for raw in ["data: [DONE]", "data: {\"error\":false}", "data: not-json"] {
            let message = SseMessage::parse(raw, 1);
            assert_eq!(message.error(), None);
            assert_eq!(
                message.error_with_policy(SseErrorPolicy::NamedEventsOnly),
                None
            );
        }
    }

    #[test]
    fn error_event_message_extracted_from_comment() {
        let raw = "event: error\n: boom";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("error event should be detected");
        assert_eq!(error.message, "boom");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn error_event_without_comment_falls_back_to_full_message_content() {
        // Python's inspect_message_for_error falls back to
        // `f"Unknown error in SSE response: {message}"`, embedding the
        // SSEMessage's dataclass repr (its packets) rather than a bare fixed
        // string, so an error event with no `comment` field still surfaces
        // its other fields (e.g. a `data:` payload) to the caller.
        // `{"reason":"boom"}` carries no top-level `error` key, so the
        // structured check does not fire first. The renderer matches the
        // oracle's repr byte-for-byte (probed against the pinned
        // oracle): note the data value's double quotes stay raw inside the
        // single-quoted Python repr.
        let raw = "event: error\ndata: {\"reason\":\"boom\"}";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("error event should be detected");
        assert_eq!(
            error.message,
            "Unknown error in SSE response: SSEMessage(perf_ns=1, \
             packets=[SSEField(name='event', value='error'), \
             SSEField(name='data', value='{\"reason\":\"boom\"}')])"
        );
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn fallback_repr_matches_python_dataclass_repr() {
        // Every spelling rule, pinned against the pinned oracle's repr()
        // output (the expected string below is the oracle's actual
        // output for this input, verbatim):
        // - a string holding a single quote (and no double) flips to double
        //   quotes ("it's");
        // - a colon-less field renders Python None;
        // - a bare `comment` line is the oracle's name='comment' spelling;
        // - an unmodeled field keeps its raw wire name;
        // - printable non-ASCII stays raw while C0 controls escape as \xNN.
        // The bare `comment` line is value-less, so the comment precedence
        // does not fire and the fallback embeds it.
        let raw = "event: error\ndata: it's\ndata:\ncomment\nX-Custom: é\u{7}";
        let m = SseMessage::parse(raw, 7);
        let error = m.error().expect("error event should be detected");
        assert_eq!(
            error.message,
            "Unknown error in SSE response: SSEMessage(perf_ns=7, \
             packets=[SSEField(name='event', value='error'), \
             SSEField(name='data', value=\"it's\"), \
             SSEField(name='data', value=''), \
             SSEField(name='comment', value=None), \
             SSEField(name='X-Custom', value='é\\x07')])"
        );
    }

    #[test]
    fn fallback_repr_escapes_nonprintable_wire_chars() {
        // End-to-end through the message parser, mirroring the corpus case
        // `error_event_fallback_escapes_nonprintable_chars`;
        // the expected text is the oracle's measured message for
        // this input, verbatim.
        let raw = "event: error\nx-mark: a\u{ad}b\u{200b}c\u{2000}d\u{e000}e\u{ffff}f";
        let m = SseMessage::parse(raw, 7);
        let error = m.error().expect("error event should be detected");
        assert_eq!(
            error.message,
            "Unknown error in SSE response: SSEMessage(perf_ns=7, \
             packets=[SSEField(name='event', value='error'), \
             SSEField(name='x-mark', value='a\\xadb\\u200bc\\u2000d\\ue000e\\ufffff')])"
        );
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn error_event_without_comment_uses_structured_data_error() {
        // ai-dynamo/aiperf#1330: a structured envelope supplies the message
        // and code when a named error has no comment, ahead of the
        // unknown-error fallback.
        let raw = "event: error\ndata: {\"error\":{\"message\":\"Overloaded\",\"code\":429}}";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("error event should be detected");
        assert_eq!(error.message, "Overloaded");
        assert_eq!(error.code, Some(429));
    }

    #[test]
    fn error_event_comment_takes_precedence_over_structured_data_error() {
        let raw = "event: error\n: named boom\ndata: {\"error\":{\"message\":\"Overloaded\",\"code\":429}}";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("error event should be detected");
        assert_eq!(error.message, "named boom");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn error_event_detection_is_case_insensitive() {
        // Python's inspect_message_for_error casefolds both
        // the field name and the "error" value before comparing, so
        // `Event: Error` and `EVENT: ERROR` are still recognized as an error
        // event even though `SseFieldName::from_str` only classifies the
        // exact-lowercase "event" spelling.
        let raw = "Event: Error\n: boom";
        let m = SseMessage::parse(raw, 1);
        assert_eq!(m.error().map(|e| e.message).as_deref(), Some("boom"));

        let raw = "EVENT: ERROR\n: boom";
        let m = SseMessage::parse(raw, 1);
        assert_eq!(m.error().map(|e| e.message).as_deref(), Some("boom"));
    }

    #[test]
    fn lone_data_structured_error_envelope_fails_with_its_own_code() {
        // The GPT-OSS/Harmony mid-stream failure shape — an
        // OpenAI-compatible structured error envelope in a lone data field of
        // an HTTP-200 stream, matching the oracle's ai-dynamo/aiperf#1330 handling.
        let raw = "data: {\"error\":{\"message\":\"Internal server error\",\"type\":\"internal_server_error\",\"param\":null,\"code\":500}}";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("structured envelope is an error");
        assert_eq!(error.message, "Internal server error");
        assert_eq!(error.code, Some(500));
    }

    #[test]
    fn lone_data_structured_error_string_uses_502() {
        let m = SseMessage::parse("data: {\"error\":\"Rate limit exceeded\"}", 1);
        let error = m.error().expect("string error is an error");
        assert_eq!(error.message, "Rate limit exceeded");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn lone_data_structured_error_non_object_non_string_serializes_compactly() {
        // Mirrors the `orjson.dumps(error).decode()` fallback.
        let m = SseMessage::parse("data: {\"error\":42}", 1);
        let error = m.error().expect("numeric error is an error");
        assert_eq!(error.message, "42");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn lone_data_structured_error_object_without_string_message_serializes() {
        let m = SseMessage::parse("data: {\"error\":{\"code\":503}}", 1);
        let error = m.error().expect("object error without message is an error");
        assert_eq!(error.message, "{\"code\":503}");
        assert_eq!(error.code, Some(503));
    }

    #[test]
    fn structured_error_code_range_is_400_to_599() {
        for (code, expected) in [
            (399, Some(502)),
            (400, Some(400)),
            (599, Some(599)),
            (600, Some(502)),
        ] {
            let raw = format!("data: {{\"error\":{{\"message\":\"boom\",\"code\":{code}}}}}");
            let m = SseMessage::parse(&raw, 1);
            let error = m.error().expect("structured envelope is an error");
            assert_eq!(error.code, expected, "code {code}");
        }
    }

    #[test]
    fn structured_error_boolean_code_uses_502() {
        // Python excludes bool from int explicitly; in serde_json booleans are
        // a distinct variant, so the exclusion is structural.
        let m = SseMessage::parse("data: {\"error\":{\"message\":\"boom\",\"code\":true}}", 1);
        let error = m.error().expect("structured envelope is an error");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn structured_error_float_code_uses_502() {
        // Python's isinstance(code, int) rejects floats; serde_json stores
        // 500.0 as f64, for which as_i64() is None.
        let m = SseMessage::parse("data: {\"error\":{\"message\":\"boom\",\"code\":500.0}}", 1);
        let error = m.error().expect("structured envelope is an error");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn falsy_error_values_are_not_errors() {
        // Python truthiness (`if not error: return`): null, false, "", {},
        // [], and 0 do not fail a request.
        for raw in [
            "data: {\"error\": null}",
            "data: {\"error\": false}",
            "data: {\"error\": \"\"}",
            "data: {\"error\": {}}",
            "data: {\"error\": []}",
            "data: {\"error\": 0}",
            "data: {\"error\": 0.0}",
        ] {
            let m = SseMessage::parse(raw, 1);
            assert!(m.error().is_none(), "{raw} must not classify as an error");
        }
    }

    #[test]
    fn non_object_payloads_and_nested_error_keys_are_not_errors() {
        for raw in [
            // Invalid JSON: the decode fails, the frame is content.
            "data: {\"error\":",
            // A nested error key is not a top-level response error.
            "data: {\"metadata\": {\"error\": \"not a response error\"}}",
            // A bare string value equal to "error" is not an envelope.
            "data: \"error\"",
            // The marker substring inside another key name does not decode to
            // a top-level error key.
            "data: {\"error_code\": 500}",
        ] {
            let m = SseMessage::parse(raw, 1);
            assert!(m.error().is_none(), "{raw} must not classify as an error");
        }
    }

    #[test]
    fn done_sentinel_is_not_an_error() {
        let m = SseMessage::parse("data: [DONE]", 1);
        assert!(m.error().is_none());
    }

    #[test]
    fn multi_packet_structured_error_uses_joined_data_content() {
        // The multi-packet path: the structured check decodes the
        // newline-joined data content, so an envelope split across two data
        // fields of one message still classifies.
        let raw = "event: message\ndata: {\"error\":\ndata: {\"message\":\"Service unavailable\",\"code\":503}}";
        let m = SseMessage::parse(raw, 1);
        let error = m.error().expect("joined data content carries the error");
        assert_eq!(error.message, "Service unavailable");
        assert_eq!(error.code, Some(503));
    }

    #[test]
    fn structured_error_fallback_preserves_insertion_order() {
        // The oracle's orjson.dumps fallback preserves insertion order. This
        // crate declares serde_json's preserve_order feature so the text
        // matches even in isolated builds, not just under the binary's
        // feature unification.
        let m = SseMessage::parse("data: {\"error\":{\"z\":1,\"a\":2}}", 1);
        let error = m.error().expect("object error without message");
        assert_eq!(error.message, "{\"z\":1,\"a\":2}");
    }

    #[test]
    fn structured_error_fallback_keeps_first_position_for_duplicate_keys() {
        // orjson keeps a duplicate key's first position with its last value.
        let m = SseMessage::parse("data: {\"error\":{\"b\":1,\"a\":2,\"b\":3}}", 1);
        let error = m.error().expect("duplicate keys");
        assert_eq!(error.message, "{\"b\":3,\"a\":2}");
    }

    #[test]
    fn structured_error_fallback_renders_floats_like_orjson() {
        // Ryu's shortest-roundtrip spelling only lands with the
        // float_roundtrip feature declared here.
        let m = SseMessage::parse("data: {\"error\":12345678901234567.0}", 1);
        let error = m.error().expect("float error value");
        assert_eq!(error.message, "1.2345678901234568e+16");
    }

    /// An envelope whose `error` value is a list nested `depth` levels deep
    /// (the whole envelope nests one level deeper).
    fn nested_error_envelope(depth: usize) -> String {
        format!(
            "data: {{\"error\":{}1{}}}",
            "[".repeat(depth),
            "]".repeat(depth)
        )
    }

    #[test]
    fn error_value_depth_boundaries_match_orjson() {
        // Probed against the pinned oracle's orjson: loads fails
        // past envelope depth 1024 (error-value depth 1024) and dumps raises
        // TypeError("Recursion limit reached") past error-value depth 254.
        // Depths 126/127 sit at serde_json's default recursion cap (envelope
        // 127/128): both classify natively.
        for depth in [126, 127, 254] {
            let m = SseMessage::parse(&nested_error_envelope(depth), 1);
            let error = m
                .error()
                .unwrap_or_else(|| panic!("depth {depth} classifies"));
            assert_eq!(error.code, Some(502), "depth {depth}");
            assert!(error.message.starts_with('['), "depth {depth}");
        }
        for depth in [255, 1023] {
            let m = SseMessage::parse(&nested_error_envelope(depth), 1);
            let error = m
                .error()
                .unwrap_or_else(|| panic!("depth {depth} is the recursion-limit escape"));
            assert_eq!(error.code, None, "depth {depth}");
            assert_eq!(error.message, "Recursion limit reached", "depth {depth}");
        }
        let m = SseMessage::parse(&nested_error_envelope(1024), 1);
        assert!(m.error().is_none(), "envelope depth 1025 never decodes");
    }

    #[test]
    fn hostile_deep_envelope_is_bounded_before_decoding() {
        // The iterative pre-scan rejects a far-deeper envelope before any
        // recursive parser runs — no stack risk.
        let m = SseMessage::parse(&nested_error_envelope(100_000), 1);
        assert!(m.error().is_none());
    }

    #[test]
    fn deep_envelope_with_trailing_garbage_is_not_an_error() {
        // The deep path must keep serde_json's
        // trailing-content check (`from_str` has it; the lifted-recursion
        // deserializer needs an explicit `.end()`) — a valid deep document
        // followed by trailing text is a decode failure on the oracle too
        // (orjson: "unexpected content after document"), so the frame is
        // content on both engines. Error-value depth 130 routes through the
        // deep path and would classify without the check.
        let raw = format!(
            "data: {{\"error\":{}1{}}} trailing",
            "[".repeat(130),
            "]".repeat(130)
        );
        let m = SseMessage::parse(&raw, 1);
        assert!(
            m.error().is_none(),
            "trailing garbage after a deep document is content, not an error"
        );
    }

    #[test]
    fn joined_deep_envelope_with_trailing_second_data_line_is_not_an_error() {
        // The multi-packet path newline-joins the data fields before
        // classification; the trailing-content check must hold there too.
        // Line 1 is the deep envelope without its
        // closing brace; line 2 supplies it and then trailing text.
        let raw = format!(
            "data: {{\"error\":{}1{}\ndata: }} trailing",
            "[".repeat(130),
            "]".repeat(130)
        );
        let m = SseMessage::parse(&raw, 1);
        assert!(
            m.error().is_none(),
            "a joined document with trailing content is content, not an error"
        );
    }

    #[test]
    fn deep_error_object_with_string_message_still_classifies() {
        // The oracle calls orjson.dumps only when the object error lacks a
        // string message: a deep sibling field never triggers the recursion
        // escape when `message` is present.
        let raw = format!(
            "data: {{\"error\":{{\"message\":\"boom\",\"extra\":{}1{}}}}}",
            "[".repeat(300),
            "]".repeat(300)
        );
        let m = SseMessage::parse(&raw, 1);
        let error = m.error().expect("string message classifies at any depth");
        assert_eq!(error.message, "boom");
        assert_eq!(error.code, Some(502));
    }

    #[test]
    fn deep_error_object_without_message_hits_the_recursion_escape() {
        // The dumps path gates on the error value's own depth: this object
        // (one level) wrapping a 254-deep list is depth 255.
        let raw = format!(
            "data: {{\"error\":{{\"a\":{}1{}}}}}",
            "[".repeat(254),
            "]".repeat(254)
        );
        let m = SseMessage::parse(&raw, 1);
        let error = m.error().expect("the dumps path escapes");
        assert_eq!(error.code, None);
        assert_eq!(error.message, "Recursion limit reached");
    }

    /// `{"error":<error>,"pad":<depth-deep list>}` as one SSE data line.
    fn padded_envelope(error: &str, depth: usize) -> String {
        format!(
            "data: {{\"error\":{error},\"pad\":{}1{}}}",
            "[".repeat(depth),
            "]".repeat(depth)
        )
    }

    fn deep_decodes() -> usize {
        super::DEEP_DECODES.with(std::cell::Cell::get)
    }

    #[test]
    fn deep_padding_around_a_falsy_error_never_starts_the_deep_decode() {
        // Such frames are content and may repeat on every chunk; each one
        // used to spawn and join a 16 MiB-stack thread on the request worker.
        let before = deep_decodes();
        for error in ["null", "false", "0", "0.0", "\"\"", "[]", "{}"] {
            for depth in [128, 500, 1023] {
                let m = SseMessage::parse(&padded_envelope(error, depth), 1);
                assert!(m.error().is_none(), "{error} at padding depth {depth}");
            }
        }
        // The marker appears only on a nested object, so no top-level error.
        let absent = format!(
            "data: {{\"pad\":{}{{\"error\":\"x\"}}{}}}",
            "[".repeat(500),
            "]".repeat(500)
        );
        assert!(SseMessage::parse(&absent, 1).error().is_none());
        let not_an_object = format!("data: [\"error\",{}1{}]", "[".repeat(500), "]".repeat(500));
        assert!(SseMessage::parse(&not_an_object, 1).error().is_none());
        assert_eq!(deep_decodes(), before, "no large-stack decode for content");
    }

    #[test]
    fn deep_padding_around_a_truthy_error_still_classifies() {
        let before = deep_decodes();
        let m = SseMessage::parse(&padded_envelope("\"boom\"", 500), 1);
        let error = m.error().expect("a truthy error classifies");
        assert_eq!(error.message, "boom");
        assert_eq!(error.code, Some(502));
        assert_eq!(deep_decodes(), before + 1);
    }

    #[test]
    fn deep_envelope_prepass_keeps_the_last_duplicate_error() {
        // serde_json's map (and the oracle's dict) keep the last value.
        let pad = format!("{}1{}", "[".repeat(300), "]".repeat(300));
        let falsy_last = format!("data: {{\"error\":\"boom\",\"pad\":{pad},\"error\":null}}");
        assert!(SseMessage::parse(&falsy_last, 1).error().is_none());
        let truthy_last = format!("data: {{\"error\":null,\"pad\":{pad},\"error\":\"boom\"}}");
        let error = SseMessage::parse(&truthy_last, 1)
            .error()
            .expect("the last duplicate is truthy");
        assert_eq!(error.message, "boom");
        // The literal marker appears only on a nested key, so the escaped
        // top-level key must be found after unescaping, as the full decode does.
        let escaped_key = format!(
            "data: {{\"\\u0065rror\":\"boom\",\"pad\":{}{{\"error\":0}}{}}}",
            "[".repeat(300),
            "]".repeat(300)
        );
        assert_eq!(
            SseMessage::parse(&escaped_key, 1)
                .error()
                .map(|e| e.message),
            Some("boom".to_owned()),
            "keys compare after unescaping, as the full decode does"
        );
    }
}
