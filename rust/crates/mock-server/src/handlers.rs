// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Axum handlers for every mock-server endpoint.

use std::borrow::Cow;
use std::convert::Infallible;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use aiperf_core::cpython_compat::repr::value_is_truthy;

use aiperf_core::model::exchange::measure::EventStreamEncodeError;
use aiperf_core::model::exchange::measure::EventStreamMessage;
use aiperf_core::rng::RustRandomGenerator;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use blake2::{Blake2s256, Digest};
use bytes::Bytes;
use futures::StreamExt;
use futures::stream::Stream;
use http_body_util::{BodyExt, Empty};
use hyper::{Request, Uri};
use serde::Serialize;
use serde_json::{Value, json};

use crate::latency::{LatencySimulator, wait_for_processing};
use crate::metrics::LLMLatencyInfo;
use crate::models::{
    ChatCompletionRequest, CohereRerankRequest, CompletionRequest, CreateEmbeddingRequest,
    HFTEIRerankRequest, ImageGenerationRequest, ImageResponseFormat, ImageRetrievalRequest,
    Message, MessagesRequest, OllamaChatRequest, OllamaEmbedRequest, OllamaEmbeddingsRequest,
    OllamaGenerateRequest, RankingRequest, ReasoningEffort, ResponsesRequest,
    SglangGenerateRequest, SolidoRAGRequest, TGIGenerateRequest, Usage, VllmGenerateRequest,
    embedding_inputs,
};
use crate::state::{AppState, ContentFetchClient};
use crate::tokens::{
    GenRequest, TokenizedText, tokenize_request, tokenize_request_with_fixed_output_tokens,
};

pub type AppResult<T> = Result<T, AppError>;

#[derive(Debug)]
pub struct AppError {
    pub status: StatusCode,
    pub message: String,
    /// `Retry-After` header value (seconds) to emit, for `429`/`503` backoff.
    /// `None` leaves the header off.
    pub retry_after: Option<u64>,
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let body = json!({ "detail": self.message });
        let mut response = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after
            && let Ok(value) = header::HeaderValue::from_str(&secs.to_string())
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        response
    }
}

/// JSON request-body extractor that reproduces the oracle's FastAPI body rules.
///
/// The pinned FastAPI defaults to strict content types: only an
/// `application/json`-family media type enables JSON decoding. Missing, empty,
/// or non-JSON types leave raw bytes that fail request-model validation (422),
/// as does invalid JSON. `axum::Json` instead uses 415/400 for these cases.
pub struct MockJson<T>(pub T);

/// Whether header bytes name `application/json` or `application/*+json`, matching
/// FastAPI's `get_content_maintype()` / `get_content_subtype()` test. Python trims
/// the complete media type but not whitespace around its slash, and rejects extra
/// slashes. Parameters are ignored after FastAPI's Latin-1 ASGI decode; requiring
/// UTF-8 here would reject bytes the hand-rolled engines and oracle accept.
pub(crate) fn is_json_media_type_bytes(raw: &[u8]) -> bool {
    let mut mime = raw.split(|b| *b == b';').next().unwrap_or_default();
    // ASGI decodes header bytes as Latin-1 before email.message applies Python's
    // str.strip(). Its whitespace includes NEL/NBSP and the C0 separators.
    let is_space = |byte: &u8| matches!(*byte, b'\t'..=b'\r' | 0x1c..=0x20 | 0x85 | 0xa0);
    while mime.first().is_some_and(is_space) {
        mime = &mime[1..];
    }
    while mime.last().is_some_and(is_space) {
        mime = &mime[..mime.len() - 1];
    }
    let mut parts = mime.split(|b| *b == b'/');
    let (Some(main), Some(sub), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    main.eq_ignore_ascii_case(b"application")
        && (sub.eq_ignore_ascii_case(b"json") || sub.to_ascii_lowercase().ends_with(b"+json"))
}

fn decode_utf16_json(body: &[u8], little_endian: bool) -> Result<String, ()> {
    let (chunks, remainder) = body.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(());
    }
    let units = chunks.iter().map(|bytes| {
        if little_endian {
            u16::from_le_bytes(*bytes)
        } else {
            u16::from_be_bytes(*bytes)
        }
    });
    let mut decoded = String::new();
    let mut escaped = false;
    for scalar in char::decode_utf16(units) {
        match scalar {
            Ok(scalar) => {
                decoded.push(scalar);
                escaped = scalar == '\\' && !escaped;
            }
            // CPython decodes request bytes with surrogatepass. Represent a lone
            // surrogate as its JSON escape rather than calling it a byte error:
            // outside a string it is invalid JSON, while an ignored string field
            // can still be skipped without requiring a Rust Unicode scalar.
            Err(surrogate) => {
                if escaped {
                    // A raw surrogate after a backslash is an invalid JSON
                    // escape, not a literal backslash followed by "uXXXX".
                    decoded.push('!');
                } else {
                    decoded.push_str(&format!("\\u{:04x}", surrogate.unpaired_surrogate()));
                }
                escaped = false;
            }
        }
    }
    Ok(decoded)
}

fn decode_utf32_json(body: &[u8], little_endian: bool) -> Result<String, ()> {
    let (chunks, remainder) = body.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(());
    }
    chunks
        .iter()
        .map(|bytes| {
            let scalar = if little_endian {
                u32::from_le_bytes(*bytes)
            } else {
                u32::from_be_bytes(*bytes)
            };
            char::from_u32(scalar).ok_or(())
        })
        .collect()
}

/// Decode JSON request bytes with CPython's `json.detect_encoding` rules.
///
/// FastAPI passes bytes directly to `json.loads`, which recognizes UTF-8,
/// UTF-16, and UTF-32, with or without their BOMs. Byte-decoding errors become
/// its generic 400 response rather than a JSON syntax/validation 422.
fn decode_json_body(body: &[u8]) -> Result<Cow<'_, str>, ()> {
    const BOM_UTF8: &[u8] = &[0xef, 0xbb, 0xbf];
    const BOM_UTF16_BE: &[u8] = &[0xfe, 0xff];
    const BOM_UTF16_LE: &[u8] = &[0xff, 0xfe];
    const BOM_UTF32_BE: &[u8] = &[0x00, 0x00, 0xfe, 0xff];
    const BOM_UTF32_LE: &[u8] = &[0xff, 0xfe, 0x00, 0x00];

    if let Some(body) = body.strip_prefix(BOM_UTF32_BE) {
        return decode_utf32_json(body, false).map(Cow::Owned);
    }
    if let Some(body) = body.strip_prefix(BOM_UTF32_LE) {
        return decode_utf32_json(body, true).map(Cow::Owned);
    }
    if let Some(body) = body.strip_prefix(BOM_UTF16_BE) {
        return decode_utf16_json(body, false).map(Cow::Owned);
    }
    if let Some(body) = body.strip_prefix(BOM_UTF16_LE) {
        return decode_utf16_json(body, true).map(Cow::Owned);
    }
    if let Some(body) = body.strip_prefix(BOM_UTF8) {
        return std::str::from_utf8(body).map(Cow::Borrowed).map_err(|_| ());
    }
    if body.len() >= 4 {
        if body[0] == 0 {
            return if body[1] == 0 {
                decode_utf32_json(body, false).map(Cow::Owned)
            } else {
                decode_utf16_json(body, false).map(Cow::Owned)
            };
        }
        if body[1] == 0 {
            return if body[2] == 0 && body[3] == 0 {
                decode_utf32_json(body, true).map(Cow::Owned)
            } else {
                decode_utf16_json(body, true).map(Cow::Owned)
            };
        }
    } else if body.len() == 2 {
        if body[0] == 0 {
            return decode_utf16_json(body, false).map(Cow::Owned);
        }
        if body[1] == 0 {
            return decode_utf16_json(body, true).map(Cow::Owned);
        }
    }
    std::str::from_utf8(body).map(Cow::Borrowed).map_err(|_| ())
}

/// Parse one request body with FastAPI's distinction between byte-decoding
/// failures (400) and JSON syntax/model failures (422).
pub(crate) fn parse_json_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> AppResult<T> {
    let text = decode_json_body(body).map_err(|()| AppError {
        status: StatusCode::BAD_REQUEST,
        message: "There was an error parsing the body".to_string(),
        retry_after: None,
    })?;
    let mut deserializer = serde_json::Deserializer::from_str(&text);
    let request = serde_path_to_error::deserialize(&mut deserializer).map_err(|e| AppError {
        status: StatusCode::UNPROCESSABLE_ENTITY,
        message: format!("invalid request body: {e}"),
        retry_after: None,
    })?;
    deserializer.end().map_err(|e| AppError {
        status: StatusCode::UNPROCESSABLE_ENTITY,
        message: format!("invalid request body: {e}"),
        retry_after: None,
    })?;
    Ok(request)
}

impl<T, S> axum::extract::FromRequest<S> for MockJson<T>
where
    T: serde::de::DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = AppError;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Self::Rejection> {
        let parse_json = req
            .headers()
            .get(header::CONTENT_TYPE)
            .is_some_and(|value| is_json_media_type_bytes(value.as_bytes()));
        // The body is drained even when it will not be parsed, so a rejected
        // request still closes cleanly on a keep-alive connection.
        let body = <Bytes as axum::extract::FromRequest<S>>::from_request(req, state)
            .await
            .map_err(|rejection| AppError {
                status: rejection.status(),
                message: rejection.body_text(),
                retry_after: None,
            })?;
        if !parse_json {
            return Err(AppError {
                status: StatusCode::UNPROCESSABLE_ENTITY,
                message: "request body is not JSON".to_string(),
                retry_after: None,
            });
        }
        parse_json_body(&body).map(MockJson)
    }
}

fn internal_error<E: std::fmt::Display>(e: E) -> AppError {
    AppError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: format!("{e}"),
        retry_after: None,
    }
}

/// Fixed epoch for response fields that carry an OpenAI-style `created`.
///
/// A mock whose wire bytes change between runs of the same seeded request
/// cannot be replayed or diffed, so `created` is a fixed epoch rather than the
/// ambient wall clock. The value is an arbitrary plausible Unix second
/// (2023-11-14T22:13:20Z); no consumer reads it as wall time.
const MOCK_CREATED_EPOCH: i64 = 1_700_000_000;

fn created_secs() -> i64 {
    MOCK_CREATED_EPOCH
}

/// The process-wide request-id counter.
///
/// The response `id` only needs to be unique within a run, so one monotonic
/// counter is enough. It must not encode which worker thread served the
/// request: a per-thread counter tagged with a thread ordinal made the same
/// run emit different ids under a different scheduling order, which defeats
/// reproducibility. A relaxed fetch-add is nanoseconds against the
/// tokenization that follows it.
fn next_request_seq() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn make_request_id(prefix: &str) -> String {
    format!("{prefix}-{:016x}", next_request_seq())
}

fn make_anthropic_message_id() -> String {
    format!("msg_{:016x}", next_request_seq())
}

#[cfg(test)]
mod determinism_tests {
    use super::*;

    /// A response `id` must not encode which worker thread minted it. The
    /// thread-ordinal scheme puts the ordinal in the high bits, so the same
    /// request served by a different thread — or the same seeded run under a
    /// different scheduling order — emits a different id.
    #[test]
    fn request_ids_carry_no_thread_ordinal() {
        let ids: Vec<u64> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8).map(|_| scope.spawn(next_request_seq)).collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert!(
            ids.iter().all(|id| *id < (1 << 32)),
            "ids must come from one process-wide counter, not a per-thread ordinal: {ids:?}"
        );
    }

    /// Where `created` is emitted, reading the ambient clock makes
    /// two runs of the same seeded request differ byte-for-byte, which defeats
    /// replay and diffing.
    #[test]
    fn response_created_is_a_fixed_epoch() {
        assert_eq!(
            created_secs(),
            1_700_000_000,
            "`created` must be a fixed epoch, not the ambient wall clock"
        );
    }
}

#[cfg(test)]
mod json_body_tests {
    use super::*;

    #[test]
    fn media_type_grammar_matches_python_email_message() {
        for accepted in [
            "application/json",
            "Application/Problem+JSON; charset=utf-8",
            "application/json; charset=utf-8",
            "application/json ; charset=utf-8",
            "application/json ",
        ] {
            assert!(
                is_json_media_type_bytes(accepted.as_bytes()),
                "accepted: {accepted:?}"
            );
        }
        for rejected in [
            "application / json",
            "application/ json",
            "application /json",
            "application/json/extra",
            "application/vnd.a/b+json",
            "text/json",
            "application/jsonp",
            "",
        ] {
            assert!(
                !is_json_media_type_bytes(rejected.as_bytes()),
                "rejected: {rejected:?}"
            );
        }
        assert!(is_json_media_type_bytes(
            b"application/json; charset=\"\xe2\x98\x83\""
        ));
        for byte in (0x09..=0x0d).chain(0x1c..=0x20).chain([0x85, 0xa0]) {
            let mut raw = vec![byte];
            raw.extend_from_slice(b"application/json");
            raw.push(byte);
            assert!(
                is_json_media_type_bytes(&raw),
                "Python strip byte {byte:#x}"
            );
        }
        assert!(!is_json_media_type_bytes(b"application/\xa0json"));
        assert!(!is_json_media_type_bytes(b"application/json\xc2\xa0"));
    }

    #[test]
    fn json_parser_extensions_are_explicitly_not_python_equivalence() {
        for literal in ["NaN", "Infinity", "-Infinity"] {
            let body = format!(r#"{{"model":"m","messages":[],"ignored":{literal}}}"#);
            let error = parse_json_body::<ChatCompletionRequest>(body.as_bytes()).unwrap_err();
            assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        }
        let duplicate = br#"{"model":"first","messages":[],"model":"last"}"#;
        let error = parse_json_body::<ChatCompletionRequest>(duplicate).unwrap_err();
        assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        let map = parse_json_body::<serde_json::Map<String, Value>>(duplicate).unwrap();
        assert_eq!(map["model"], "last", "maps retain last-key-wins behavior");
        parse_json_body::<ChatCompletionRequest>(
            br#"{"model":"m","messages":[],"ignored":1,"ignored":2}"#,
        )
        .unwrap();
    }

    #[test]
    fn typed_errors_retain_the_json_field_path() {
        let error = parse_json_body::<ChatCompletionRequest>(
            br#"{"model":"m","messages":[{"role":7,"content":"hi"}]}"#,
        )
        .unwrap_err();
        assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(
            error.message.contains("messages[0].role"),
            "missing field path: {}",
            error.message
        );
    }

    fn utf16_json(text: &str, little_endian: bool, bom: bool) -> Vec<u8> {
        let mut out = if bom {
            if little_endian {
                vec![0xff, 0xfe]
            } else {
                vec![0xfe, 0xff]
            }
        } else {
            Vec::new()
        };
        for unit in text.encode_utf16() {
            let bytes = if little_endian {
                unit.to_le_bytes()
            } else {
                unit.to_be_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        out
    }

    fn utf32_json(text: &str, little_endian: bool, bom: bool) -> Vec<u8> {
        let mut out = if bom {
            if little_endian {
                vec![0xff, 0xfe, 0x00, 0x00]
            } else {
                vec![0x00, 0x00, 0xfe, 0xff]
            }
        } else {
            Vec::new()
        };
        for scalar in text.chars().map(u32::from) {
            let bytes = if little_endian {
                scalar.to_le_bytes()
            } else {
                scalar.to_be_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn json_bytes_accept_python_unicode_encodings() {
        let text = r#"{"snowman":"☃"}"#;
        let expected = json!({"snowman": "☃"});
        let mut encodings = vec![text.as_bytes().to_vec(), {
            let mut bytes = vec![0xef, 0xbb, 0xbf];
            bytes.extend_from_slice(text.as_bytes());
            bytes
        }];
        for little_endian in [false, true] {
            for bom in [false, true] {
                encodings.push(utf16_json(text, little_endian, bom));
                encodings.push(utf32_json(text, little_endian, bom));
            }
        }
        for bytes in encodings {
            assert_eq!(parse_json_body::<Value>(&bytes).unwrap(), expected);
        }
    }

    #[test]
    fn json_byte_decode_errors_are_400_and_syntax_errors_are_422() {
        for bytes in [
            vec![0xff],
            vec![0xff, 0xfe, 0x00],
            vec![0x00, 0x00, 0xfe, 0xff, 0x00],
        ] {
            let error = parse_json_body::<Value>(&bytes).unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "bytes: {bytes:?}");
            assert_eq!(error.message, "There was an error parsing the body");
        }
        for bytes in [
            br#"{"unterminated": "#.as_slice(),
            &[0xfe, 0xff, 0xd8, 0x00],
        ] {
            let error = parse_json_body::<Value>(bytes).unwrap_err();
            assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        }
        // Python accepts surrogatepass data in an ignored string field. Do not
        // turn every body containing an unpaired surrogate into a 422.
        let mut ignored = utf16_json(r#"{"model":"m","messages":[],"ignored":""#, false, true);
        ignored.extend_from_slice(&[0xd8, 0x00]);
        ignored.extend(utf16_json(r#""}"#, false, false));
        parse_json_body::<ChatCompletionRequest>(&ignored).unwrap();
        let mut invalid_escape =
            utf16_json(r#"{"model":"m","messages":[],"ignored":"\"#, false, true);
        invalid_escape.extend_from_slice(&[0xd8, 0x00]);
        invalid_escape.extend(utf16_json(r#""}"#, false, false));
        let error = parse_json_body::<ChatCompletionRequest>(&invalid_escape).unwrap_err();
        assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        let mut utf8_bom_then_utf16 = vec![0xef, 0xbb, 0xbf];
        utf8_bom_then_utf16.extend(utf16_json("{}", true, false));
        let error = parse_json_body::<Value>(&utf8_bom_then_utf16).unwrap_err();
        assert_eq!(
            error.status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "a UTF-8 BOM commits Python to UTF-8 rather than re-detecting UTF-16"
        );
    }
}

fn maybe_inject_error(state: &AppState) -> Option<AppError> {
    let code = state.inject_error_status()?;
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    // A rate-limited (429) or overloaded (503) backend hands the client a
    // Retry-After backoff hint; other injected codes carry none.
    let retry_after = matches!(code, 429 | 503).then_some(state.config.error_retry_after);
    Some(AppError {
        status,
        message: format!("Simulated error (status {code})"),
        retry_after,
    })
}

/// Shared context for a tokenized LLM request.
///
/// HTTP and gRPC entry points share tokenization, usage, latency, and
/// prefix-cache preparation through this context.
pub(crate) struct RequestCtx {
    pub(crate) request_id: String,
    pub(crate) model: String,
    pub(crate) tokenized: TokenizedText,
    pub(crate) prompt_bytes: usize,
    pub(crate) usage: Usage,
    pub(crate) latency_sim: LatencySimulator,
    pub(crate) start: Instant,
    /// Emits one `{"object": null}` SSE frame before `[DONE]`.
    pub(crate) null_object_chunk: bool,
    /// Function call selected by the seeded `--tool-call-rate` draw.
    pub(crate) tool_call: Option<ToolCallSpec>,
    /// Speculative-decoding statistics derived from this response's usage.
    pub(crate) spec_decode_payload: Option<Value>,
    pub(crate) spec_decode_flavor: crate::config::SpecDecodeFlavor,
    /// Verbatim `endpoint-load-metrics` ORCA header value to emit, when configured.
    pub(crate) orca_load_header: Option<HeaderValue>,
    /// Emits cumulative usage on each streamed reasoning/content frame.
    pub(crate) continuous_usage_stats: bool,
    /// Number of output tokens carried by the first streamed content frame.
    pub(crate) first_chunk_tokens: usize,
    /// vLLM's `return_token_ids` echo, honored by `render_chat_fast_body` only.
    pub(crate) return_token_ids: bool,
}

/// Deterministic OpenAI-compatible function call. `arguments` is a
/// JSON-encoded *string* (not an object), and `id`/`type` identify the call.
pub(crate) struct ToolCallSpec {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
}

const CHAT_TOOL_SCRIPT_ID: &str = "call_mock_shell_v1";

impl ToolCallSpec {
    fn scripted_shell(cfg: &crate::config::MockServerConfig) -> (Self, usize) {
        let name = "general_shell_v1";
        let arguments = json!({"command": cfg.chat_tool_script_command}).to_string();
        let tool_use_tokens = crate::tokens::tokenize(&format!("{name}{arguments}")).len();
        (
            Self {
                id: CHAT_TOOL_SCRIPT_ID.to_owned(),
                name: name.to_owned(),
                arguments,
            },
            tool_use_tokens,
        )
    }

    /// Returns the call and its deterministic `toolUsePromptTokenCount`.
    ///
    /// The opaque call ID derives from the response's own `request_id`, so it
    /// has the same per-process uniqueness as response ids and draws no
    /// identity of its own. The runner keys streamed calls by `index`, not ID.
    fn from_config(cfg: &crate::config::MockServerConfig, request_id: &str) -> (Self, usize) {
        let name = cfg.tool_call_name.clone();
        let arguments = cfg.tool_call_arguments.clone();
        let tool_use_tokens = crate::tokens::tokenize(&format!("{name}{arguments}")).len();
        let spec = Self {
            id: format!("call_{request_id}"),
            name,
            arguments,
        };
        (spec, tool_use_tokens)
    }

    /// Splits arguments on a character boundary for streamed delta merging.
    fn split_arguments(&self) -> (&str, &str) {
        let mid = self.arguments.len() / 2;
        let boundary = (mid..=self.arguments.len())
            .find(|i| self.arguments.is_char_boundary(*i))
            .unwrap_or(self.arguments.len());
        self.arguments.split_at(boundary)
    }
}

impl RequestCtx {
    pub(crate) fn build(
        request_id_prefix: &str,
        req_gen: &GenRequest<'_>,
        endpoint: &str,
        start: Instant,
        state: &AppState,
    ) -> Self {
        Self::build_with_id(
            make_request_id(request_id_prefix),
            req_gen,
            endpoint,
            start,
            state,
        )
    }

    /// Build with an explicit request id: routes whose envelope id shape is
    /// endpoint-specific (anthropic `msg_…`) mint once and share the id
    /// between the `--record-requests` row and the served response (the
    /// oracle's `make_ctx` mints one id per request).
    pub(crate) fn build_with_id(
        request_id: String,
        req_gen: &GenRequest<'_>,
        endpoint: &str,
        start: Instant,
        state: &AppState,
    ) -> Self {
        let (prompt, mut tokenized) = tokenize_request_with_fixed_output_tokens(
            req_gen,
            state.config.fixed_output_tokens,
            state.config.usage_bill_full_prompt,
        );
        // Apply the accuracy decision here so every endpoint and streaming mode
        // serializes the same deterministic answer.
        let mut null_object_chunk = false;
        if let Some(ds) = &state.accuracy {
            if let Some(entry) = ds.lookup(&prompt) {
                let decision = ds.decide(entry);
                state.accuracy_live.record(&decision, entry.task.as_deref());
                tokenized.tokens = crate::tokens::tokenize(&decision.content);
                tokenized.reasoning_content_tokens = decision
                    .reasoning_content
                    .as_deref()
                    .map(crate::tokens::tokenize)
                    .unwrap_or_default();
                tokenized.reasoning_tokens = tokenized.reasoning_content_tokens.len();
                tokenized.finish_reason = "stop";
                null_object_chunk = decision.null_object_chunk;
            } else {
                state.accuracy_live.record_unmatched();
            }
        }
        if matches!(req_gen, GenRequest::Chat(req) if
            (state.config.chat_tool_script && chat_script_has_result(req))
            || (state.config.chat_echo_script && chat_echo_script_stage(req) == 2)
            || (state.config.chat_bash_script
                && chat_bash_script_stage(req, state.config.chat_bash_script_commands.len())
                    > state.config.chat_bash_script_commands.len())
            || (state.config.chat_delegate_script && chat_delegate_script_call(req).1 == "submit"))
        {
            tokenized.tokens = crate::tokens::tokenize("accepted");
            tokenized.reasoning_content_tokens.clear();
            tokenized.reasoning_tokens = 0;
            tokenized.finish_reason = "stop";
        }
        let mut usage = tokenized.usage();
        let model = req_gen.model().to_string();
        // Cache hits reduce TTFT only when `--prefix-cache-latency-aware` is
        // enabled; how they surface in usage is gated separately by
        // `--cache-reporting` below.
        let cached_tokens = match &state.prefix_cache {
            Some(pc) => pc.cached_tokens(&prompt, usage.prompt_tokens, req_gen.priority()),
            None => 0,
        };
        // Reporting-only knob: the cache simulation above and the latency
        // credit below are unaffected. `simulated` (default) keeps the
        // oracle's fabricated 30-60% hit from `TokenizedText::usage`;
        // `always` reports the real simulation; `zero` forces 0; `off` omits
        // the breakdown entirely, reproducing a server that reports token
        // usage without cache reporting (the hint condition).
        match state.config.cache_reporting {
            crate::config::CacheReporting::Simulated => {}
            crate::config::CacheReporting::Always => {
                usage.prompt_tokens_details = Some(crate::models::PromptTokensDetails {
                    cached_tokens,
                    audio_tokens: None,
                });
            }
            crate::config::CacheReporting::Zero => {
                usage.prompt_tokens_details = Some(crate::models::PromptTokensDetails {
                    cached_tokens: 0,
                    audio_tokens: None,
                });
            }
            crate::config::CacheReporting::Off => {
                usage.prompt_tokens_details = None;
            }
        }
        // Optional `--usage-*` fields stay absent unless explicitly configured.
        if state.config.usage_fields_enabled() {
            apply_usage_fields(&mut usage, &state.config);
        }
        let latency_cached = if state.config.prefix_cache_latency_aware {
            cached_tokens
        } else {
            0
        };
        // Include this request in concurrency-dependent latency.
        let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
        let latency_sim = LatencySimulator::new(
            state.clock_anchor,
            &state.config,
            usage.prompt_tokens,
            tokenized.count(),
            active_inflight,
            state.scheduler.clone(),
            &request_id,
            latency_cached,
        );
        let (continuous_usage_stats, first_chunk_tokens) = match req_gen {
            GenRequest::Chat(request) => (
                request.continuous_usage_stats(),
                request.first_chunk_tokens(),
            ),
            GenRequest::Completion(request) => (
                request.continuous_usage_stats(),
                request.first_chunk_tokens(),
            ),
            _ => (false, 1),
        };
        let return_spec_tokens_details = match req_gen {
            GenRequest::Chat(request) => request.return_spec_tokens_details,
            GenRequest::Completion(request) => request.return_spec_tokens_details,
            _ => false,
        };
        // Only the chat SSE fast path echoes token IDs.
        let return_token_ids = matches!(
            req_gen,
            GenRequest::Chat(request) if request.return_token_ids
        );
        maybe_record_request(state, endpoint, &request_id, req_gen);
        Self {
            request_id,
            latency_sim,
            model,
            tokenized,
            prompt_bytes: prompt.len(),
            usage: usage.clone(),
            start,
            null_object_chunk,
            tool_call: None,
            spec_decode_payload: build_spec_decode_payload(
                &state.config,
                usage.completion_tokens,
                return_spec_tokens_details,
            ),
            spec_decode_flavor: state.config.spec_decode_flavor,
            orca_load_header: state.orca_load_header.clone(),
            continuous_usage_stats,
            first_chunk_tokens,
            return_token_ids,
        }
    }
}

/// The oracle's `LatencySimulator.cancel()` as a drop guard
/// for the streaming generators whose oracle counterparts call it in a
/// `finally` (`stream_chat_completion`, `stream_text_completion`,
/// `stream_tgi_completion`; the oracle's
/// anthropic generator predates that pattern, and the guard is wired there
/// anyway so `/v1/messages` does not leak waiters). Dropping the
/// response body before normal completion — a client disconnect — frees the
/// request's queued scheduler waiters (so they stop inflating queue depth and
/// skewing goodput accounting) and counts the disconnect on
/// `dynamo_frontend_disconnected_clients`. `mark_finished` at each
/// server-driven terminal mirrors the oracle's `mark_finished()`; injected
/// mid-stream errors are server-driven completions and also mark finished.
pub(crate) struct StreamDisconnectGuard {
    state: Arc<AppState>,
    request_key: String,
    model: String,
    finished: bool,
}

impl StreamDisconnectGuard {
    pub(crate) fn new(state: &Arc<AppState>, ctx: &RequestCtx) -> Self {
        Self {
            state: Arc::clone(state),
            request_key: ctx.request_id.clone(),
            model: ctx.model.clone(),
            finished: false,
        }
    }

    pub(crate) fn mark_finished(&mut self) {
        self.finished = true;
    }
}

impl Drop for StreamDisconnectGuard {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if let Some(sched) = &self.state.scheduler {
            sched.cancel(&self.request_key);
        }
        self.state.recorder.record_client_disconnect(&self.model);
    }
}

#[cfg(test)]
mod request_preparation_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn released_prompt_preserves_utf8_bytes_output_and_prefix_hits() {
        let prompt = "é🙂界 ".repeat(64);
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2,
            "ignore_eos": true
        }))
        .unwrap();
        let state = AppState::build(crate::config::MockServerConfig {
            no_tokenizer: true,
            prefix_cache_block_tokens: 1,
            // Pin the REAL prefix-cache simulation into the usage details; the
            // default (`simulated`) reports the oracle's fabricated hit share.
            cache_reporting: crate::config::CacheReporting::Always,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let prepare = || {
            RequestCtx::build(
                "chatcmpl",
                &GenRequest::Chat(&request),
                "/v1/chat/completions",
                crate::paused_clock::PausedClock::new().epoch().into_std(),
                &state,
            )
        };
        let cold = prepare();
        let warm = prepare();
        assert_eq!(cold.prompt_bytes, prompt.len());
        assert_eq!(warm.prompt_bytes, prompt.len());
        assert_ne!(warm.prompt_bytes, prompt.chars().count());
        assert_eq!(cold.tokenized.content(), warm.tokenized.content());
        assert_eq!(cold.usage.prompt_tokens, warm.usage.prompt_tokens);
        assert_eq!(cold.usage.prompt_tokens_details.unwrap().cached_tokens, 0);
        assert_eq!(
            warm.usage.prompt_tokens_details.unwrap().cached_tokens,
            warm.usage.prompt_tokens - 1
        );
    }
}

/// Endpoints the `--record-requests` build-hook covers: exactly
/// the routes whose oracle handlers record through `make_ctx` — including
/// `/v1/images/*`, `/rag/api/prompt`, and `/v1/audio/transcriptions`, whose
/// oracle handlers record their MAPPED chat request, which is precisely
/// what the hook sees. The only override routes are `/v1/responses` (the
/// oracle records the ORIGINAL request there) and the three ranking routes
/// (which build no ctx natively, so the hook never runs). The oracle never
/// records `/v1/videos*`, image retrieval, or custom-multimodal, and has
/// no ollama/kserve/sagemaker routes, so those never appear here.
const RECORDING_HOOK_ENDPOINTS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/generate",
    "/generate_stream",
    "/v1/embeddings",
    "/v1/chat/embeddings",
    "/v1/messages",
    "/v1/audio/transcriptions",
    // The oracle's image/solido handlers record their MAPPED chat request
    // (make_ctx(mock_req)), so these record through the hook with
    // chat-template semantics and the mapped chat's model/stream/fingerprint.
    "/v1/images/generations",
    "/v1/images/edits",
    "/rag/api/prompt",
];

/// Record one request with oracle semantics when `--record-requests` is on
/// (oracle `_maybe_record_request` at the `make_ctx` seam).
fn maybe_record_request(
    state: &AppState,
    endpoint: &str,
    request_id: &str,
    req_gen: &GenRequest<'_>,
) {
    let Some(recorder) = &state.request_recorder else {
        return;
    };
    if !RECORDING_HOOK_ENDPOINTS.contains(&endpoint) {
        return;
    }
    let prepared = crate::request::recorder::prepare_recorder(recorder, endpoint, req_gen);
    recorder.record_prepared(endpoint, request_id, req_gen.model(), prepared);
}

/// `query` first, then passages — the oracle's ranking encode order.
fn ranking_prompt_texts<'a>(query: &'a str, passages: &[&'a str]) -> Vec<&'a str> {
    let mut texts = Vec::with_capacity(passages.len() + 1);
    texts.push(query);
    texts.extend_from_slice(passages);
    texts
}

/// Record with a handler-supplied (oracle-semantics) encode, for the routes
/// the build hook must NOT handle: `/v1/responses` (the oracle records the
/// ORIGINAL request, not the chat the ctx maps it to) and the three ranking
/// routes (which build no ctx natively, so no hook ever runs for them).
/// Every other recorded route — including the mapped-chat image/solido/audio
/// routes — records through the hook in `RequestCtx::build`.
fn record_request_override(
    state: &AppState,
    endpoint: &str,
    request_id: &str,
    model: &str,
    prepared: crate::request::recorder::PreparedRecording,
) {
    let Some(recorder) = &state.request_recorder else {
        return;
    };
    recorder.record_prepared(endpoint, request_id, model, prepared);
}

fn build_spec_decode_payload(
    config: &crate::config::MockServerConfig,
    completion_tokens: usize,
    return_spec_tokens_details: bool,
) -> Option<Value> {
    if !config.spec_decode_enabled
        || completion_tokens == 0
        || (config.spec_decode_flavor == crate::config::SpecDecodeFlavor::Sglang
            && !return_spec_tokens_details)
    {
        return None;
    }
    let k = config.spec_decode_num_spec_tokens.unwrap_or(3) as usize;
    let minimum_steps = completion_tokens.div_ceil(k + 1);
    // Python round uses ties-to-even, unlike f64::round.
    let steps = ((completion_tokens as f64 / (1.0 + config.spec_decode_acceptance_rate * k as f64))
        .round_ties_even() as usize)
        .max(1)
        .max(minimum_steps);
    let drafted = k * steps;
    let accepted = completion_tokens - steps;
    let (base, rem) = (accepted / steps, accepted % steps);
    let mut histogram = vec![0_usize; k + 1];
    histogram[base] += steps - rem;
    if rem != 0 {
        histogram[base + 1] += rem;
    }
    Some(match config.spec_decode_flavor {
        crate::config::SpecDecodeFlavor::Trtllm => {
            json!({"acceptance_rate": accepted as f64 / drafted as f64, "total_accepted_draft_tokens": accepted, "total_draft_tokens": drafted, "num_spec_steps": steps, "acceptance_histogram": histogram, "num_spec_tokens": config.spec_decode_num_spec_tokens})
        }
        crate::config::SpecDecodeFlavor::Sglang => {
            json!({"spec_accept_length": 1.0 + accepted as f64 / steps as f64, "spec_accept_rate": accepted as f64 / drafted as f64, "spec_num_correct_drafts": accepted, "spec_num_proposed_drafts": drafted, "spec_verify_ct": steps, "spec_correct_drafts_histogram": histogram})
        }
        crate::config::SpecDecodeFlavor::Vllm => {
            json!({"mean_acceptance_length": 1.0 + accepted as f64 / steps as f64, "draft_acceptance_rate": accepted as f64 / drafted as f64, "num_accepted_draft_tokens": accepted, "num_draft_tokens": drafted, "num_spec_steps": steps, "acceptance_histogram": histogram, "num_spec_tokens": config.spec_decode_num_spec_tokens})
        }
    })
}

fn attach_spec_decode(response: &mut Value, ctx: &RequestCtx) {
    let Some(payload) = &ctx.spec_decode_payload else {
        return;
    };
    match ctx.spec_decode_flavor {
        crate::config::SpecDecodeFlavor::Trtllm => {
            if let Some(choices) = response.get_mut("choices").and_then(Value::as_array_mut)
                && choices.len() == 1
            {
                choices[0]["speculative_decoding"] = payload.clone();
            }
        }
        crate::config::SpecDecodeFlavor::Sglang => {
            response["sglext"] = json!({"spec_tokens_details": payload});
        }
        crate::config::SpecDecodeFlavor::Vllm => {
            response["metrics"] = json!({"speculative_decoding": payload});
        }
    }
}

pub async fn root_info(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    public_config_response(state.root_body.clone())
}

pub async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    public_config_response(state.health_body.clone())
}

/// Serve a discovery body that was serialized once at startup. The config is
/// immutable after construction, so probes never rebuild the redacted tree.
fn public_config_response(body: Bytes) -> Response {
    ok_response("application/json", Body::from(body))
}

/// `/v1/models` advertises exactly the configured `--default-model` (the
/// oracle's shape: one entry, `{"id": ..., "object":
/// "model"}`), or the explicit `--models` list when set (native extension).
/// Models seen in traffic are NOT appended: the oracle's listing is static,
/// and a listing that mutates with traffic makes readiness probes depend on
/// request history.
fn build_model_list(state: &AppState) -> Vec<String> {
    use std::collections::BTreeSet;
    if state.config.models.is_empty() {
        return vec![state.config.default_model.clone()];
    }
    let mut set: BTreeSet<String> = BTreeSet::new();
    for m in &state.config.models {
        let trimmed = m.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.to_string());
        }
    }
    set.into_iter().collect()
}

fn model_object(id: &str, created: i64) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "aiperf-mock",
    })
}

/// Current model-list payload, or `None` when the endpoint is disabled.
/// Shared by axum and io_uring so model flags and readiness have one contract.
pub(crate) fn model_list_payload(state: &AppState) -> Option<Value> {
    if state.config.disable_models_endpoint {
        return None;
    }
    let elapsed = state
        .start_wallclock
        .elapsed()
        .map(|d| d.as_secs_f64())
        .unwrap_or(f64::MAX);
    if elapsed < state.config.models_ready_delay_seconds {
        return Some(json!({"object": "list", "data": []}));
    }
    let data: Vec<Value> = build_model_list(state)
        .into_iter()
        .map(|id| json!({"id": id, "object": "model"}))
        .collect();
    Some(json!({"object": "list", "data": data}))
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match model_list_payload(&state) {
        Some(payload) => Json(payload).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))).into_response(),
    }
}

pub async fn get_model(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> AppResult<Response> {
    let models = build_model_list(&state);
    if !models.iter().any(|m| m == &id) {
        return Err(AppError {
            status: StatusCode::NOT_FOUND,
            message: format!("Model '{id}' not found"),
            retry_after: None,
        });
    }
    let created = created_secs();
    Ok(Json(model_object(&id, created)).into_response())
}

fn chat_script_has_result(req: &ChatCompletionRequest) -> bool {
    req.messages.iter().any(|message| {
        message.role == "tool" && message.tool_call_id.as_deref() == Some(CHAT_TOOL_SCRIPT_ID)
    })
}

#[cfg(test)]
mod echo_script_tests {
    use super::*;

    #[test]
    fn parallel_echo_fixture_requires_both_correlated_replies() {
        let request = |messages: Value| {
            serde_json::from_value::<ChatCompletionRequest>(
                json!({"model":"mock", "messages": messages}),
            )
            .unwrap()
        };
        let calls = parallel_echo_script_calls(&request(json!([])));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, PARALLEL_ECHO_IDS[0]);
        assert_eq!(calls[1].id, PARALLEL_ECHO_IDS[1]);
        assert!(calls.iter().all(|call| call.name == "echo"));
        let partial = request(
            json!([{"role":"tool", "tool_call_id":PARALLEL_ECHO_IDS[0], "content":"done"}]),
        );
        assert_eq!(parallel_echo_script_calls(&partial).len(), 2);
        let complete = request(json!([
            {"role":"tool", "tool_call_id":PARALLEL_ECHO_IDS[0], "content":"done"},
            {"role":"tool", "tool_call_id":PARALLEL_ECHO_IDS[1], "content":"done"}
        ]));
        let submitted = parallel_echo_script_calls(&complete);
        assert_eq!(submitted.len(), 1);
        assert_eq!(submitted[0].name, "submit");
    }

    #[test]
    fn echo_sequence_advances_only_on_correlated_tool_roles() {
        let request = |messages: Value| {
            serde_json::from_value::<ChatCompletionRequest>(
                json!({"model":"mock","messages":messages}),
            )
            .unwrap()
        };
        assert_eq!(chat_echo_script_stage(&request(json!([]))), 0);
        assert_eq!(
            chat_echo_script_stage(&request(
                json!([{"role":"assistant","tool_call_id":"call_mock_echo_1","content":"wrong role"}])
            )),
            0
        );
        assert_eq!(
            chat_echo_script_stage(&request(
                json!([{"role":"tool","tool_call_id":"call_mock_echo_1","content":"{}"}])
            )),
            1
        );
        assert_eq!(
            chat_echo_script_stage(&request(json!([
                {"role":"tool","tool_call_id":"call_mock_echo_1","content":"{}"},
                {"role":"tool","tool_call_id":"call_mock_echo_2","content":"{}"}
            ]))),
            2
        );
    }

    #[test]
    fn delegate_script_delegates_once_then_submits_and_children_echo() {
        let request = |messages: Value| {
            serde_json::from_value::<ChatCompletionRequest>(
                json!({"model":"mock","messages":messages}),
            )
            .unwrap()
        };
        let root = json!({"role":"user","content":"root task"});
        assert_eq!(
            chat_delegate_script_call(&request(json!([root.clone()]))).1,
            "delegate"
        );
        assert_eq!(
            chat_delegate_script_call(&request(json!([
                root,
                {"role":"tool","tool_call_id":"call_mock_delegate_1","content":"{}"}
            ])))
            .1,
            "submit"
        );
        let child = json!({"role":"user","content":CHAT_DELEGATE_SCRIPT_CHILD_INSTRUCTION});
        assert_eq!(
            chat_delegate_script_call(&request(json!([child.clone()]))).1,
            "echo"
        );
        assert_eq!(
            chat_delegate_script_call(&request(json!([
                child,
                {"role":"tool","tool_call_id":"call_mock_echo_1","content":"{}"},
                {"role":"tool","tool_call_id":"call_mock_echo_2","content":"{}"}
            ])))
            .1,
            "submit"
        );
    }
}

#[cfg(test)]
mod bash_script_tests {
    use super::*;

    fn request(messages: Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({"model": "m", "messages": messages})).unwrap()
    }

    #[test]
    fn bash_script_advances_on_correlated_replies_and_ends_at_submit() {
        assert_eq!(chat_bash_script_stage(&request(json!([])), 1), 0);
        assert_eq!(
            chat_bash_script_stage(
                &request(json!([
                    {"role":"tool","tool_call_id":"call_mock_bash_1","content":"ok"}
                ])),
                1
            ),
            1
        );
        assert_eq!(
            chat_bash_script_stage(
                &request(json!([
                    {"role":"tool","tool_call_id":"call_mock_bash_2","content":"out of order"}
                ])),
                1
            ),
            0,
            "a reply to a later call never skips an unanswered one"
        );
        // A single-submit agent's "submitted" reply ends the script outright.
        assert_eq!(
            chat_bash_script_stage(
                &request(json!([
                    {"role":"tool","tool_call_id":"call_mock_bash_1","content":"ok"},
                    {"role":"tool","tool_call_id":"call_mock_bash_submit","content":"submitted"}
                ])),
                1
            ),
            usize::MAX
        );
    }

    #[tokio::test(start_paused = true)]
    async fn bash_script_reemits_submit_once_on_the_confirmation() {
        // The runner's double-confirm answers the first submit with the
        // confirmation observation (the tagged shell-preset render wraps it);
        // the script re-emits one submit in the slot after the commands.
        let confirmed = request(json!([
            {"role":"tool","tool_call_id":"call_mock_bash_1","content":"ok"},
            {"role":"tool","tool_call_id":"call_mock_bash_submit",
             "content":"<returncode>0</returncode>\n<output>\nAre you sure you want to mark the task as complete? This will trigger your solution to be graded and you won't be able to make any further corrections. If so, call `submit` again.</output>"}
        ]));
        assert_eq!(chat_bash_script_stage(&confirmed, 1), 2);
        assert_eq!(
            select_bash_call(&confirmed, 1).as_deref(),
            Some(BASH_SUBMIT_CONFIRM_CALL_ID),
            "the re-emit must use a fresh call id: the runner rejects a reused one"
        );
        // The re-emitted submit's reply settles the playback.
        let settled = request(json!([
            {"role":"tool","tool_call_id":"call_mock_bash_1","content":"ok"},
            {"role":"tool","tool_call_id":"call_mock_bash_submit",
             "content":"Are you sure you want to mark the task as complete?"},
            {"role":"tool","tool_call_id":"call_mock_bash_submit_confirm","content":"submitted"}
        ]));
        assert_eq!(chat_bash_script_stage(&settled, 1), usize::MAX);
        assert_eq!(
            select_bash_call(&settled, 1),
            None,
            "a settled script emits no further call"
        );
    }

    /// The bash script's selected call id for a request, through the real
    /// `select_chat_tool_call` path.
    fn select_bash_call(req: &ChatCompletionRequest, commands: usize) -> Option<String> {
        select_bash_call_with(
            req,
            (0..commands).map(|i| format!("cmd{i}")).collect(),
            60.0,
        )
        .map(|call| call.id)
    }

    /// The same selection with an explicit command list and authored window, so
    /// the window case reuses this one `RequestCtx` construction rather than
    /// adding a second real-time site for the repository's ratchet to count.
    fn select_bash_call_with(
        req: &ChatCompletionRequest,
        commands: Vec<String>,
        duration: f64,
    ) -> Option<ToolCallSpec> {
        let state = AppState::build(crate::config::MockServerConfig {
            no_tokenizer: true,
            chat_bash_script: true,
            chat_bash_script_commands: commands,
            chat_bash_script_duration: duration,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let mut ctx = RequestCtx::build(
            "chatcmpl",
            &GenRequest::Chat(req),
            "/v1/chat/completions",
            crate::paused_clock::PausedClock::new().epoch().into_std(),
            &state,
        );
        select_chat_tool_call(&mut ctx, req, &state);
        ctx.tool_call
    }

    /// The scripted `bash` call authors an observation window.
    ///
    /// The preset takes Harbor's one-second default when a call authors none
    /// (`bf991e49` `terminus_xml_plain_parser.py:337`), and these scripts hold
    /// commands meant to outlive a short window, so the mock authors one.
    #[tokio::test]
    async fn the_scripted_bash_call_authors_the_configured_window() {
        for duration in [60.0, 0.5] {
            let req = request(json!([{"role": "user", "content": "go"}]));
            let call = select_bash_call_with(&req, vec!["sleep 600".to_owned()], duration)
                .expect("a scripted call");
            assert_eq!(call.name, "bash");
            let arguments: serde_json::Value =
                serde_json::from_str(&call.arguments).expect("the scripted arguments are json");
            assert_eq!(arguments["command"], "sleep 600");
            assert_eq!(arguments["duration"], duration);
        }
    }
}

fn chat_echo_script_stage(req: &ChatCompletionRequest) -> usize {
    let has_result = |id: &str| {
        req.messages
            .iter()
            .any(|message| message.role == "tool" && message.tool_call_id.as_deref() == Some(id))
    };
    if !has_result("call_mock_echo_1") {
        0
    } else if !has_result("call_mock_echo_2") {
        1
    } else {
        2
    }
}

/// The bash script's first `submit` call id.
const BASH_SUBMIT_CALL_ID: &str = "call_mock_bash_submit";
/// The confirming re-emit's call id: the runner rejects a reused call id, so
/// the double-confirm's second `submit` is emitted under its own id.
const BASH_SUBMIT_CONFIRM_CALL_ID: &str = "call_mock_bash_submit_confirm";
/// The shell presets' Harbor double-confirm marker: the agent runner's
/// `SUBMIT_CONFIRMATION` answers a first `submit`,
/// and the session settles only on a second consecutive `submit`. The mock
/// owns no copy of the runner crate, so the wire contract is this verbatim
/// first sentence; any other first reply — a single-submit agent's
/// "submitted" — ends the script outright.
const SUBMIT_CONFIRMATION_MARKER: &str = "Are you sure you want to mark the task as complete?";

/// The bash script's stage: the number of leading scripted calls (bash
/// commands, then `submit`, then the double-confirm's re-emitted `submit`)
/// that already have a correlated `role=tool` reply. `usize::MAX` is the
/// terminal sentinel: a `submit` settled the playback.
fn chat_bash_script_stage(req: &ChatCompletionRequest, commands: usize) -> usize {
    let result = |id: &str| {
        req.messages
            .iter()
            .find(|message| message.role == "tool" && message.tool_call_id.as_deref() == Some(id))
    };
    // A submit reply decides the script regardless of the command count.
    if let Some(reply) = result(BASH_SUBMIT_CALL_ID) {
        // The confirmation observation re-emits one `submit` (slot
        // `commands + 1`) under a fresh call id until its own reply arrives.
        let awaiting_confirm = reply
            .content
            .as_str()
            .is_some_and(|content| content.contains(SUBMIT_CONFIRMATION_MARKER))
            && result(BASH_SUBMIT_CONFIRM_CALL_ID).is_none();
        return if awaiting_confirm {
            commands + 1
        } else {
            usize::MAX
        };
    }
    let mut stage = 0;
    while result(&format!("call_mock_bash_{}", stage + 1)).is_some() {
        stage += 1;
    }
    stage
}

/// The delegation script's fixed child instruction: a conversation whose
/// user task is exactly this text is a delegated child.
const CHAT_DELEGATE_SCRIPT_CHILD_INSTRUCTION: &str = "Call echo twice, then submit.";

/// The echo script's call for a conversation at `stage` (two serial `echo`
/// calls, then `submit`).
fn chat_echo_script_call(stage: usize) -> (String, &'static str, String) {
    if stage < 2 {
        (
            format!("call_mock_echo_{}", stage + 1),
            "echo",
            json!({"text": if stage == 0 { "first echo" } else { "second echo" }}).to_string(),
        )
    } else {
        ("call_mock_submit".to_owned(), "submit", "{}".to_owned())
    }
}

/// The delegation script's call: a delegated child (its user task is the
/// fixed child instruction) runs the echo script; a root calls `delegate`
/// once, then `submit` once the delegate call has its `role=tool` reply.
fn chat_delegate_script_call(req: &ChatCompletionRequest) -> (String, &'static str, String) {
    let is_child = req.messages.iter().any(|message| {
        message.role == "user"
            && message.content.as_str() == Some(CHAT_DELEGATE_SCRIPT_CHILD_INSTRUCTION)
    });
    if is_child {
        return chat_echo_script_call(chat_echo_script_stage(req));
    }
    let delegated = req.messages.iter().any(|message| {
        message.role == "tool" && message.tool_call_id.as_deref() == Some("call_mock_delegate_1")
    });
    if delegated {
        ("call_mock_submit".to_owned(), "submit", "{}".to_owned())
    } else {
        (
            "call_mock_delegate_1".to_owned(),
            "delegate",
            json!({"instruction": CHAT_DELEGATE_SCRIPT_CHILD_INSTRUCTION}).to_string(),
        )
    }
}

fn select_chat_tool_call(ctx: &mut RequestCtx, req: &ChatCompletionRequest, state: &AppState) {
    if state.config.chat_bash_script {
        // The `aiperf-shell-v1` preset's catalog: each scripted command as a `bash`
        // call, then `submit`.
        let commands = &state.config.chat_bash_script_commands;
        let stage = chat_bash_script_stage(req, commands.len());
        let call = match commands.get(stage) {
            Some(command) => Some((
                format!("call_mock_bash_{}", stage + 1),
                "bash".to_owned(),
                json!({
                    "command": command,
                    "duration": state.config.chat_bash_script_duration,
                })
                .to_string(),
            )),
            None if stage == commands.len() => Some((
                BASH_SUBMIT_CALL_ID.to_owned(),
                "submit".to_owned(),
                "{}".to_owned(),
            )),
            // The double-confirm's re-emit: a fresh call id, because the
            // runner rejects a reused one.
            None if stage == commands.len() + 1 => Some((
                BASH_SUBMIT_CONFIRM_CALL_ID.to_owned(),
                "submit".to_owned(),
                "{}".to_owned(),
            )),
            None => None,
        };
        if let Some((id, name, arguments)) = call {
            ctx.usage.tool_use_prompt_token_count =
                Some(crate::tokens::tokenize(&format!("{name}{arguments}")).len());
            ctx.tool_call = Some(ToolCallSpec {
                id,
                name,
                arguments,
            });
        }
    } else if state.config.chat_echo_script || state.config.chat_delegate_script {
        // The agent echo loop's script (the `echo` preset's catalog): two
        // serial `echo` calls, then a `submit` call so the session ends
        // Submitted rather than on a format-error budget. The delegation
        // script wraps it for a delegated child.
        let (id, name, arguments) = if state.config.chat_delegate_script {
            chat_delegate_script_call(req)
        } else {
            chat_echo_script_call(chat_echo_script_stage(req))
        };
        let name = name.to_owned();
        ctx.usage.tool_use_prompt_token_count =
            Some(crate::tokens::tokenize(&format!("{name}{arguments}")).len());
        ctx.tool_call = Some(ToolCallSpec {
            id,
            name,
            arguments,
        });
    } else if state.config.chat_tool_script {
        // The scripted call has a fixed provider ID so a second request can
        // return its result without server-side conversation state.
        if !chat_script_has_result(req) {
            let (spec, tool_use_tokens) = ToolCallSpec::scripted_shell(&state.config);
            ctx.usage.tool_use_prompt_token_count = Some(tool_use_tokens);
            ctx.tool_call = Some(spec);
        }
    } else if state.inject_tool_call() {
        let (spec, tool_use_tokens) = ToolCallSpec::from_config(&state.config, &ctx.request_id);
        ctx.usage.tool_use_prompt_token_count = Some(tool_use_tokens);
        ctx.tool_call = Some(spec);
    }
}

const PARALLEL_ECHO_IDS: [&str; 2] = ["call_mock_parallel_echo_1", "call_mock_parallel_echo_2"];

/// Stateless, bounded same-turn fixture. Both replies are required before
/// submission; a partial history never silently drops the other echo call.
fn parallel_echo_script_calls(req: &ChatCompletionRequest) -> Vec<ToolCallSpec> {
    let answered = PARALLEL_ECHO_IDS.iter().all(|id| {
        req.messages
            .iter()
            .any(|message| message.role == "tool" && message.tool_call_id.as_deref() == Some(*id))
    });
    if answered {
        vec![ToolCallSpec {
            id: "call_mock_parallel_submit".into(),
            name: "submit".into(),
            arguments: "{}".into(),
        }]
    } else {
        PARALLEL_ECHO_IDS
            .iter()
            .enumerate()
            .map(|(index, id)| ToolCallSpec {
                id: (*id).into(),
                name: "echo".into(),
                arguments: json!({"text": format!("parallel echo {}", index + 1)}).to_string(),
            })
            .collect()
    }
}

/// The opt-in fixture has exactly two timed ordinary content deltas, bounded
/// tool declarations and the ordinary usage/DONE terminal. Existing rendering
/// paths are untouched; this is not a general content/accuracy generator.
fn parallel_echo_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    tools: Vec<ToolCallSpec>,
    include_usage: bool,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let endpoint = "/v1/chat/completions";
    let labeled = state.recorder.labeled(endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        let created = created_secs();
        let mut first = None;
        let mut last = None;
        for (index, content) in ["parallel ", "echo"].into_iter().enumerate() {
            let emitted = ctx.latency_sim.wait_for_index(index).await;
            if let Some(previous) = last {
                state.recorder.record_itl_fast(&labeled, emitted.duration_since(previous).as_secs_f64());
            } else {
                first = Some(emitted);
                state.recorder.record_ttft_fast(&labeled, emitted.duration_since(ctx.start).as_secs_f64());
            }
            last = Some(emitted);
            state.recorder.record_streamed_token_fast(&labeled);
            yield Ok::<Bytes, Infallible>(chat_generated_sse(&ctx, created, ChatChoiceDelta {
                index: 0,
                finish_reason: None,
                delta: ChatDelta { role: (index == 0).then_some("assistant"), content: Some(content), reasoning_content: None, tool_calls: None },
                token_ids: None,
            }, index + 1));
        }
        for (index, tool) in tools.iter().enumerate() {
            for mut frame in tool_call_frames(&ctx, created, tool, false, index + 1 == tools.len()) {
                // The fixture emits at most two calls. The existing frame
                // builder carries one tool delta per frame by construction.
                if let Some(calls) = &mut frame.choices[0].delta.tool_calls {
                    calls[0].index = index as u32;
                }
                yield Ok::<Bytes, Infallible>(sse_chunk_ser(&frame));
            }
        }
        if let Some(frame) = sglang_stream_sse(&ctx, created, "chat.completion.chunk") {
            yield Ok::<Bytes, Infallible>(frame);
        }
        if include_usage {
            wait_for_processing(state.config.trailing_usage_delay_ms, 0.0, 1).await;
            yield Ok::<Bytes, Infallible>(sse_chunk_ser(&ChatStreamUsageChunk {
                id: &ctx.request_id, object: "chat.completion.chunk", created, model: &ctx.model,
                choices: [], usage: &ctx.usage, metrics: None,
            }));
        }
        yield Ok::<Bytes, Infallible>(sse_done());
        let latency = ctx.start.elapsed();
        let prefill = first.map(|stamp| stamp.duration_since(ctx.start)).unwrap_or_default();
        let info = LLMLatencyInfo { e2e: latency, prefill, decode: latency.saturating_sub(prefill) };
        state.recorder.record_llm_success(endpoint, &ctx.model, latency.as_secs_f64(), &ctx.usage, &info);
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(endpoint);
    }
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<ChatCompletionRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/chat/completions";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Chat(&req);
    let mut ctx = RequestCtx::build("chatcmpl", &req_gen, endpoint, start, &state);
    if state.config.chat_parallel_echo_script {
        if !req.stream
            || state.config.fast
            || state.config.blocking
            || state.config.uring
            || state.config.ludicrous_speed
        {
            return Ok((
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {
                    "type": "invalid_request_error",
                    "message": "chat-parallel-echo-script requires timed Axum streaming"
                }})),
            )
                .into_response());
        }
        let tools = parallel_echo_script_calls(&req);
        // This bounded fixture reports exactly its two timed ordinary chunks;
        // it does not reinterpret the normal generator's cap as arrivals.
        ctx.usage.completion_tokens = 2;
        ctx.usage.total_tokens = ctx.usage.prompt_tokens + 2;
        ctx.usage.tool_use_prompt_token_count = Some(
            tools
                .iter()
                .map(|call| {
                    crate::tokens::tokenize(&format!("{}{}", call.name, call.arguments)).len()
                })
                .sum(),
        );
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        let header = ctx.orca_load_header.clone();
        let extra = state.config.chat_response_headers.clone();
        return Ok(with_chat_response_headers(
            sse_response(
                parallel_echo_stream(state, ctx, tools, req.include_usage()),
                header.as_ref(),
            ),
            &extra,
        ));
    }
    select_chat_tool_call(&mut ctx, &req, &state);

    fetch_content_urls(&state, endpoint, &collect_content_urls(&req.messages)).await;

    if req.stream {
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        let include_usage = req.include_usage();
        // Decide the mid-stream failure on the request thread (not inside the
        // async stream) so the seeded `mock.errors` draw order is deterministic.
        // The structured-envelope draw runs first; a request fails at most one
        // way.
        let midstream_error = if state.inject_midstream_structured() {
            Some(MidstreamError::Structured)
        } else if state.inject_midstream() {
            Some(MidstreamError::Named)
        } else {
            None
        };
        let orca_load_header = ctx.orca_load_header.clone();
        let extra = state.config.chat_response_headers.clone();
        let body = chat_stream(
            state.clone(),
            ctx,
            endpoint.to_string(),
            include_usage,
            midstream_error,
        );
        Ok(with_chat_response_headers(
            sse_response(body, orca_load_header.as_ref()),
            &extra,
        ))
    } else {
        // Resolve all labeled metric handles once, then drive the whole
        // request lifecycle through cached child handles (no per-metric label
        // hash/lookup on the hot path).
        let labeled = state.recorder.labeled(endpoint, &ctx.model);
        state.recorder.admit_fast(&labeled);
        let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
        let latency = start.elapsed();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        let json_body = write_chat_response(&ctx);
        let resp_bytes = json_body.len() as u64;

        state.recorder.complete_fast(
            &labeled,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
            ctx.prompt_bytes as u64,
            resp_bytes,
        );

        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(value) = ctx.orca_load_header.clone() {
            builder = builder.header(ORCA_LOAD_HEADER, value);
        }
        Ok(with_chat_response_headers(
            builder
                .body(Body::from(json_body))
                .map_err(internal_error)?,
            &state.config.chat_response_headers,
        ))
    }
}

/// Apply the configured extra chat response headers (`Name: value` pairs;
/// pairs that do not parse as an HTTP header name/value are skipped). Test
/// tooling for response-header handling in clients and capture planes.
fn with_chat_response_headers(mut response: Response, extra: &[String]) -> Response {
    for pair in extra {
        let Some((name, value)) = pair.split_once(':') else {
            continue;
        };
        if let (Ok(name), Ok(value)) = (
            header::HeaderName::from_bytes(name.trim().as_bytes()),
            header::HeaderValue::from_str(value.trim()),
        ) {
            response.headers_mut().insert(name, value);
        }
    }
    response
}

/// Authoritative `--fast` streaming metric sequence shared by the chat and text
/// completion renderers.
///
/// Both renderers must emit the *identical* ordered metric sequence for a
/// zero-latency streamed response; keeping it in one place removes the drift
/// hazard of two hand-copied sequences. The order is: streaming/request/inflight
/// start, then (for a non-empty response) a zero TTFT plus `total_tokens - 1`
/// zero ITLs and the streamed-token count, then — after `render_body` produces
/// the SSE bytes — the terminal `llm_success` / inflight-end / request-end. The
/// rendered body is returned to the caller.
fn record_streaming_fast(
    state: &AppState,
    endpoint: &str,
    ctx: &RequestCtx,
    labeled: &crate::metrics::LabeledMetrics,
    total_tokens: usize,
    start: Instant,
    render_body: impl FnOnce() -> Bytes,
) -> Bytes {
    state.recorder.record_streaming_start(labeled);
    state.recorder.record_request_start(endpoint, &ctx.model);
    state.recorder.record_llm_inflight_start(&ctx.model);
    if total_tokens > 0 {
        state
            .recorder
            .record_zero_ttft_and_itls(labeled, total_tokens - 1);
        state
            .recorder
            .record_streamed_tokens_fast(labeled, total_tokens as u64);
    }
    let body = render_body();
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill: std::time::Duration::ZERO,
        decode: latency,
    };
    state.recorder.record_llm_success(
        endpoint,
        &ctx.model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&ctx.model);
    state.recorder.record_request_end(endpoint);
    body
}

/// Chat-completion generation for the hand-rolled `--blocking`/`--uring`
/// engines, without the tokio/axum request machinery. Handles both streaming
/// (SSE, one pre-rendered body) and non-streaming, under `--fast` semantics
/// (zero simulated latency, so no `wait_for_tokens` await). Returns the response
/// content-type and body. Records the same metrics the axum `--fast` path does.
///
/// Not handled here (these engines target raw throughput): error injection,
/// mid-stream failures, and null-object chunk injection.
pub(crate) fn render_chat_completion_fast(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> (&'static str, Bytes) {
    let endpoint = "/v1/chat/completions";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Chat(req);
    let mut ctx = RequestCtx::build("chatcmpl", &req_gen, endpoint, start, state);
    select_chat_tool_call(&mut ctx, req, state);
    let labeled = state.recorder.labeled(endpoint, &ctx.model);

    if req.stream {
        // Mirror the axum fast streaming path's metric sequence exactly, via
        // the shared authoritative `record_streaming_fast`.
        let include_usage = req.include_usage();
        let total_tokens =
            ctx.tokenized.reasoning_content_tokens.len() + ctx.tokenized.tokens.len();
        let body =
            record_streaming_fast(state, endpoint, &ctx, &labeled, total_tokens, start, || {
                render_chat_fast_body(&ctx, include_usage)
            });
        // `body` is already a single-owner `Bytes`; return it directly instead of
        // copying it out into an owned `Vec` (the caller only borrows it as
        // `&[u8]`). The SSE body scales with the output token count, so the copy
        // was per-request waste on the throughput engines.
        return ("text/event-stream", body);
    }

    state.recorder.admit_fast(&labeled);
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill: std::time::Duration::ZERO,
        decode: latency,
    };
    let json_body = write_chat_response(&ctx);
    let resp_bytes = json_body.len() as u64;
    state.recorder.complete_fast(
        &labeled,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
        ctx.prompt_bytes as u64,
        resp_bytes,
    );
    ("application/json", Bytes::from(json_body))
}

/// Text-completion (`/v1/completions`) generation for the hand-rolled engines,
/// streaming or not, under `--fast` semantics. Mirrors the axum path's metrics.
pub(crate) fn render_text_completion_fast(
    state: &AppState,
    req: &crate::models::CompletionRequest,
) -> (&'static str, Bytes) {
    let endpoint = "/v1/completions";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Completion(req);
    let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, state);
    let labeled = state.recorder.labeled(endpoint, &ctx.model);
    let latency_info = || {
        let latency = start.elapsed();
        (
            latency,
            LLMLatencyInfo {
                e2e: latency,
                prefill: std::time::Duration::ZERO,
                decode: latency,
            },
        )
    };

    if req.stream {
        let include_usage = req.include_usage();
        let total_tokens = ctx.tokenized.tokens.len();
        let body =
            record_streaming_fast(state, endpoint, &ctx, &labeled, total_tokens, start, || {
                render_text_fast_body(&ctx, include_usage)
            });
        // Return the single-owner SSE `Bytes` directly; see the chat path above.
        return ("text/event-stream", body);
    }

    state.recorder.record_request_start(endpoint, &ctx.model);
    state.recorder.record_llm_inflight_start(&ctx.model);
    let json_body =
        serde_json::to_vec(&build_completion_response(&ctx)).unwrap_or_else(|_| b"{}".to_vec());
    let (latency, info) = latency_info();
    state
        .recorder
        .record_request_bytes(endpoint, ctx.prompt_bytes as u64, json_body.len() as u64);
    state.recorder.record_llm_success(
        endpoint,
        &ctx.model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&ctx.model);
    state.recorder.record_request_end(endpoint);
    ("application/json", Bytes::from(json_body))
}

/// Embeddings (`/v1/embeddings`) generation for the hand-rolled engines. Always
/// non-streaming JSON; mirrors the axum path's metrics (`--fast` skips the
/// simulated per-input processing latency).
pub(crate) fn render_embeddings_fast(
    state: &AppState,
    req: &crate::models::CreateEmbeddingRequest,
) -> Vec<u8> {
    let endpoint = "/v1/embeddings";
    let start = Instant::now();
    let req_gen = GenRequest::Embedding(req);
    let ctx = RequestCtx::build("emb", &req_gen, endpoint, start, state);
    let inputs = embedding_inputs(req);
    state.recorder.record_request_start(endpoint, &req.model);
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, text)| {
            json!({
                "object": "embedding",
                "index": i,
                "embedding": generate_embedding(text, 768),
            })
        })
        .collect();
    let body = json!({
        "object": "list",
        "model": req.model,
        "data": data,
        "usage": ctx.usage,
    });
    state.recorder.record_embedding_success(
        endpoint,
        &req.model,
        ctx.usage.prompt_tokens,
        inputs.len(),
        start.elapsed().as_secs_f64(),
    );
    state.recorder.record_request_end(endpoint);
    serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec())
}

/// Typed response body. Serializing a typed struct directly skips building an
/// intermediate `serde_json::Value` tree (a `String`/`Map`/`Vec` allocation per
/// field) before serializing that tree to bytes — profiling showed `Value`
/// construction/drop as a real allocator-traffic cost in the hot path.
/// `#[serde(skip_serializing_if)]` on the optional fields keeps absent values
/// out of the output: an absent `reasoning_content`/`tool_calls` means the key
/// doesn't appear in the JSON at all, not `null`.
#[derive(Serialize)]
struct ChatResponseFunctionCall<'a> {
    name: &'a str,
    arguments: &'a str,
}

#[derive(Serialize)]
struct ChatResponseToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    call_type: &'a str,
    function: ChatResponseFunctionCall<'a>,
}

#[derive(Serialize)]
struct ChatResponseMessage<'a> {
    role: &'a str,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[ChatResponseToolCall<'a>; 1]>,
}

#[derive(Serialize)]
struct ChatResponseChoice<'a> {
    index: u32,
    finish_reason: &'a str,
    message: ChatResponseMessage<'a>,
}

#[derive(Serialize)]
struct SpecDecodeMetrics {
    speculative_decoding: Value,
}

fn spec_decode_metrics(ctx: &RequestCtx) -> Option<SpecDecodeMetrics> {
    (ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Vllm)
        .then(|| ctx.spec_decode_payload.clone())
        .flatten()
        .map(|speculative_decoding| SpecDecodeMetrics {
            speculative_decoding,
        })
}

#[derive(Serialize)]
struct SglExt {
    spec_tokens_details: Value,
}

fn sglang_spec_decode(ctx: &RequestCtx) -> Option<SglExt> {
    (ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Sglang)
        .then(|| ctx.spec_decode_payload.clone())
        .flatten()
        .map(|spec_tokens_details| SglExt {
            spec_tokens_details,
        })
}

#[derive(Serialize)]
struct SglExtStreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [(); 0],
    sglext: SglExt,
}

fn sglang_stream_sse(ctx: &RequestCtx, created: i64, object: &'static str) -> Option<Bytes> {
    sglang_spec_decode(ctx).map(|sglext| {
        sse_chunk_ser(&SglExtStreamChunk {
            id: &ctx.request_id,
            object,
            created,
            model: &ctx.model,
            choices: [],
            sglext,
        })
    })
}

#[derive(Serialize)]
struct ChatResponse<'a> {
    id: &'a str,
    object: &'a str,
    created: i64,
    model: &'a str,
    choices: [ChatResponseChoice<'a>; 1],
    usage: &'a Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<SpecDecodeMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sglext: Option<SglExt>,
}

/// Serializes as a single JSON string equal to the concatenation of `tokens`,
/// streamed straight into the output via `collect_str` — no intermediate
/// concatenated `String`. serde_json's `collect_str` applies the identical
/// string escaping it would to the joined `&str`, so output is byte-identical.
struct TokenJoin<'a>(&'a [String]);

impl std::fmt::Display for TokenJoin<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for t in self.0 {
            f.write_str(t)?;
        }
        Ok(())
    }
}

impl Serialize for TokenJoin<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// Hand-assembled equivalent of `serde_json::to_vec(&build_chat_response(ctx))`.
///
/// Structural keys and literal values (`object`, `role`, braces, the
/// `assistant`/`function` constants) are written as raw bytes — serde would
/// escape-scan every one of them on the hot path. Only the variable values
/// (id, model, finish_reason, content, tool-call fields, usage) go through
/// `serde_json::to_writer`, so their escaping and number formatting stay
/// byte-identical to the derived-`Serialize` path. Verified by
/// `write_chat_response_matches_serde`.
fn write_chat_response(ctx: &RequestCtx) -> Vec<u8> {
    if ctx.spec_decode_flavor != crate::config::SpecDecodeFlavor::Vllm
        && ctx.spec_decode_payload.is_some()
    {
        let mut response = crate::wire_json::to_value(&build_chat_response(ctx));
        attach_spec_decode(&mut response, ctx);
        return crate::wire_json::to_vec(&response);
    }
    write_chat_response_bytes(
        &ctx.request_id,
        &ctx.model,
        created_secs(),
        ctx.tokenized.finish_reason,
        ctx.tool_call.as_ref(),
        ctx.spec_decode_payload.as_ref(),
        &ctx.tokenized.tokens,
        &ctx.tokenized.reasoning_content_tokens,
        &ctx.usage,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_chat_response_bytes(
    id: &str,
    model: &str,
    created: i64,
    base_finish_reason: &str,
    tool_call: Option<&ToolCallSpec>,
    spec_decode_payload: Option<&Value>,
    content_tokens: &[String],
    reasoning_tokens: &[String],
    usage: &Usage,
) -> Vec<u8> {
    use std::io::Write as _;
    let finish_reason = if tool_call.is_some() {
        "tool_calls"
    } else {
        base_finish_reason
    };
    let mut buf = Vec::with_capacity(256);
    // Variable values go through `wire_json::write`, which relies on the `Vec<u8>`
    // writer and these DTOs being infallible to serialize.
    buf.extend_from_slice(br#"{"id":"#);
    crate::wire_json::write(&mut buf, id);
    buf.extend_from_slice(br#","object":"chat.completion","created":"#);
    let _ = write!(&mut buf, "{created}");
    buf.extend_from_slice(br#","model":"#);
    crate::wire_json::write(&mut buf, model);
    buf.extend_from_slice(br#","choices":[{"index":0,"finish_reason":"#);
    crate::wire_json::write(&mut buf, finish_reason);
    buf.extend_from_slice(br#","message":{"role":"assistant","content":"#);
    crate::wire_json::write(&mut buf, &TokenJoin(content_tokens));
    if !reasoning_tokens.is_empty() {
        buf.extend_from_slice(br#","reasoning_content":"#);
        crate::wire_json::write(&mut buf, &TokenJoin(reasoning_tokens));
    }
    if let Some(tc) = tool_call {
        buf.extend_from_slice(br#","tool_calls":[{"id":"#);
        crate::wire_json::write(&mut buf, &tc.id);
        buf.extend_from_slice(br#","type":"function","function":{"name":"#);
        crate::wire_json::write(&mut buf, &tc.name);
        buf.extend_from_slice(br#","arguments":"#);
        crate::wire_json::write(&mut buf, &tc.arguments);
        buf.extend_from_slice(br#"}}]"#);
    }
    buf.extend_from_slice(br#"}}],"usage":"#);
    crate::wire_json::write(&mut buf, usage);
    if let Some(payload) = spec_decode_payload {
        buf.extend_from_slice(br#","metrics":{"speculative_decoding":"#);
        crate::wire_json::write(&mut buf, payload);
        buf.push(b'}');
    }
    buf.push(b'}');
    buf
}

#[cfg(test)]
mod chat_response_serialize_tests {
    use super::*;
    use crate::models::{PromptTokensDetails, Usage};

    fn usage_sample() -> Usage {
        Usage {
            prompt_tokens: 2,
            completion_tokens: 3,
            total_tokens: 5,
            completion_tokens_details: None,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: 1,
                audio_tokens: None,
            }),
            cache_creation_input_tokens: None,
            prompt_cache_miss_tokens: None,
            tool_use_prompt_token_count: None,
            prompt_audio_seconds: None,
            cache_read_input_tokens: None,
        }
    }

    // Reference: the exact bytes the derived-Serialize path produced.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        id: &str,
        model: &str,
        created: i64,
        base_fr: &str,
        tool_call: Option<&ToolCallSpec>,
        spec_decode_payload: Option<&Value>,
        content_tokens: &[String],
        reasoning_tokens: &[String],
        usage: &Usage,
    ) -> Vec<u8> {
        let (finish_reason, tool_calls) = if let Some(tc) = tool_call {
            (
                "tool_calls",
                Some([ChatResponseToolCall {
                    id: &tc.id,
                    call_type: "function",
                    function: ChatResponseFunctionCall {
                        name: &tc.name,
                        arguments: &tc.arguments,
                    },
                }]),
            )
        } else {
            (base_fr, None)
        };
        let reasoning_content = if reasoning_tokens.is_empty() {
            None
        } else {
            Some(reasoning_tokens.concat())
        };
        let resp = ChatResponse {
            id,
            object: "chat.completion",
            created,
            model,
            choices: [ChatResponseChoice {
                index: 0,
                finish_reason,
                message: ChatResponseMessage {
                    role: "assistant",
                    content: content_tokens.concat(),
                    reasoning_content,
                    tool_calls,
                },
            }],
            usage,
            metrics: spec_decode_payload
                .cloned()
                .map(|speculative_decoding| SpecDecodeMetrics {
                    speculative_decoding,
                }),
            sglext: None,
        };
        serde_json::to_vec(&resp).unwrap()
    }

    #[test]
    fn write_chat_response_matches_serde() {
        let usage = usage_sample();
        // Include characters that force JSON escaping (quote, backslash, newline)
        // in every user-influenced field, so escaping parity is exercised.
        let content = vec![" he\"llo".to_string(), " wo\\rld\n".to_string()];
        let reasoning = vec!["think ".to_string(), "hard".to_string()];
        let cases: Vec<(&str, bool, Option<ToolCallSpec>, &[String])> = vec![
            ("plain", false, None, &[]),
            ("reasoning", false, None, &reasoning),
            ("spec_decode", true, None, &[]),
        ];
        for (label, spec_decode, tc, rsn) in cases {
            let payload = build_spec_decode_payload(
                &crate::config::MockServerConfig {
                    spec_decode_enabled: spec_decode,
                    ..Default::default()
                },
                usage.completion_tokens,
                false,
            );
            let got = write_chat_response_bytes(
                "chatcmpl-x\"1",
                "mo\"del",
                1234567890,
                "stop",
                tc.as_ref(),
                payload.as_ref(),
                &content,
                rsn,
                &usage,
            );
            let exp = reference(
                "chatcmpl-x\"1",
                "mo\"del",
                1234567890,
                "stop",
                tc.as_ref(),
                payload.as_ref(),
                &content,
                rsn,
                &usage,
            );
            assert_eq!(
                got,
                exp,
                "{label}:\n got={}\n exp={}",
                String::from_utf8_lossy(&got),
                String::from_utf8_lossy(&exp)
            );
        }
        // Tool-call case (overrides finish_reason, appends tool_calls).
        let tc = ToolCallSpec {
            id: "call_1".to_string(),
            name: "get\"weather".to_string(),
            arguments: "{\"city\":\"x\"}".to_string(),
        };
        let got = write_chat_response_bytes(
            "id1",
            "m",
            42,
            "stop",
            Some(&tc),
            None,
            &content,
            &[],
            &usage,
        );
        let exp = reference(
            "id1",
            "m",
            42,
            "stop",
            Some(&tc),
            None,
            &content,
            &[],
            &usage,
        );
        assert_eq!(
            got,
            exp,
            "tool_call:\n got={}\n exp={}",
            String::from_utf8_lossy(&got),
            String::from_utf8_lossy(&exp)
        );
    }
}

fn build_chat_response(ctx: &RequestCtx) -> ChatResponse<'_> {
    let (finish_reason, tool_calls) = if let Some(tc) = &ctx.tool_call {
        (
            "tool_calls",
            Some([ChatResponseToolCall {
                id: &tc.id,
                call_type: "function",
                function: ChatResponseFunctionCall {
                    name: &tc.name,
                    arguments: &tc.arguments,
                },
            }]),
        )
    } else {
        (ctx.tokenized.finish_reason, None)
    };
    ChatResponse {
        id: &ctx.request_id,
        object: "chat.completion",
        created: created_secs(),
        model: &ctx.model,
        choices: [ChatResponseChoice {
            index: 0,
            finish_reason,
            message: ChatResponseMessage {
                role: "assistant",
                content: ctx.tokenized.content(),
                reasoning_content: ctx.tokenized.reasoning_content(),
                tool_calls,
            },
        }],
        usage: &ctx.usage,
        metrics: spec_decode_metrics(ctx),
        sglext: sglang_spec_decode(ctx),
    }
}

#[cfg(test)]
mod sse_frame_byte_identity_tests {
    use super::*;
    use crate::config::MockServerConfig;

    /// Tokens whose JSON escaping must survive the hoisted prefix unchanged.
    const TOKENS: &[&str] = &[
        "",
        "a",
        "hello",
        "with \"quote\"",
        "back\\slash",
        "line\nbreak\ttab",
        "é🙂界",
        "control\u{1}char",
    ];

    #[test]
    fn anthropic_text_delta_frame_matches_the_reference_serializer() {
        // Non-zero indices matter: a text block that follows a thinking block
        // carries a later index, so the hoisted frame must not assume zero.
        for index in [0_usize, 1, 7, 42] {
            for token in TOKENS {
                let expected = anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": token},
                    }),
                );
                assert_eq!(
                    anthropic_text_delta_frame(token, index),
                    expected,
                    "index {index} token {token:?} must serialize byte-identically"
                );
            }
        }
    }

    #[test]
    fn responses_text_delta_frame_matches_the_reference_serializer() {
        for token in TOKENS {
            let expected = sse_event(
                "response.output_text.delta",
                &json!({
                    "type": "response.output_text.delta",
                    "delta": token,
                }),
            );
            assert_eq!(
                responses_text_delta_frame(token),
                expected,
                "token {token:?} must serialize byte-identically"
            );
        }
    }

    /// A multi-token stream must emit exactly the reference frames, in order,
    /// as one contiguous run between the surrounding block events.
    #[tokio::test]
    async fn messages_stream_emits_reference_identical_token_frames() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let request: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-test",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": true,
            "max_tokens": 8
        }))
        .unwrap();
        let req_gen = GenRequest::Messages(&request);
        let ctx = RequestCtx::build(
            "msg_test",
            &req_gen,
            "/v1/messages",
            crate::paused_clock::PausedClock::new().epoch().into_std(),
            &state,
        );
        let tokens = ctx.tokenized.tokens.clone();
        assert!(tokens.len() > 1, "need a multi-token stream: {tokens:?}");

        let body = collect_raw_stream(messages_stream(
            state,
            ctx,
            "/v1/messages".to_string(),
            None,
            (0, 0, 0),
        ))
        .await;

        let expected: Vec<u8> = tokens
            .iter()
            .flat_map(|token| anthropic_text_delta_frame(token, 0).to_vec())
            .collect();
        assert!(
            body.windows(expected.len())
                .any(|window| window == expected),
            "token frames must appear contiguously and byte-identically"
        );
    }

    /// The Responses endpoint's per-token frames must be byte-identical too.
    #[tokio::test]
    async fn responses_stream_emits_reference_identical_token_frames() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "gpt-test",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": true,
            "max_tokens": 8
        }))
        .unwrap();
        let req_gen = GenRequest::Chat(&request);
        let ctx = RequestCtx::build(
            "resp_test",
            &req_gen,
            "/v1/responses",
            crate::paused_clock::PausedClock::new().epoch().into_std(),
            &state,
        );
        let tokens = ctx.tokenized.tokens.clone();
        assert!(tokens.len() > 1, "need a multi-token stream: {tokens:?}");

        let body =
            collect_raw_stream(responses_stream(state, ctx, "/v1/responses".to_string())).await;

        let expected: Vec<u8> = tokens
            .iter()
            .flat_map(|token| responses_text_delta_frame(token).to_vec())
            .collect();
        assert!(
            body.windows(expected.len())
                .any(|window| window == expected),
            "token frames must appear contiguously and byte-identically"
        );
    }

    /// Reasoning and visible tokens share Chat's TTFT/ITL and token accounting.
    #[tokio::test]
    async fn responses_reasoning_stream_preserves_token_pacing_and_accounting() {
        for is_fast in [true, false] {
            let config = MockServerConfig {
                fast: is_fast,
                no_tokenizer: true,
                ttft: 0.001,
                itl: 0.001,
                ..Default::default()
            }
            .apply_flags();
            let state = AppState::build(config).expect("mock-server state builds");
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "openai/gpt-oss-20b",
                "messages": [{"role": "user", "content": "hello world"}],
                "stream": true,
                "max_tokens": 54
            }))
            .unwrap();
            request.reasoning_effort = Some(ReasoningEffort::Minimal);
            let req_gen = GenRequest::Chat(&request);
            let ctx = RequestCtx::build(
                "resp_reasoning_test",
                &req_gen,
                "/v1/responses",
                crate::paused_clock::PausedClock::new().epoch().into_std(),
                &state,
            );
            assert_eq!(ctx.latency_sim.is_fast(), is_fast);
            let reasoning_tokens = ctx.tokenized.reasoning_content_tokens.clone();
            let visible_tokens = ctx.tokenized.tokens.clone();
            assert!(!reasoning_tokens.is_empty());
            assert!(!visible_tokens.is_empty());
            let total_tokens = reasoning_tokens.len() + visible_tokens.len();
            let labeled = state.recorder.labeled("/v1/responses", &ctx.model);

            let body =
                collect_raw_stream(responses_stream(state, ctx, "/v1/responses".to_string())).await;
            let body = String::from_utf8(body).expect("Responses stream is UTF-8");
            assert_eq!(
                body.matches("\"type\":\"response.reasoning_text.delta\"")
                    .count(),
                reasoning_tokens.len()
            );
            assert_eq!(
                body.matches("\"type\":\"response.reasoning_text.done\"")
                    .count(),
                1
            );
            assert_eq!(
                body.matches("\"type\":\"response.output_text.delta\"")
                    .count(),
                visible_tokens.len()
            );
            assert!(
                body.find("response.reasoning_text.delta").unwrap()
                    < body.find("response.output_text.delta").unwrap()
            );
            assert_eq!(labeled.tokens_streamed.get(), total_tokens as u64);
            assert_eq!(labeled.ttft_by_endpoint.get_sample_count(), 1);
            assert_eq!(
                labeled.itl_by_endpoint.get_sample_count(),
                (total_tokens - 1) as u64
            );
            let ttft_sum = labeled.ttft_by_endpoint.get_sample_sum();
            let itl_sum = labeled.itl_by_endpoint.get_sample_sum();
            if is_fast {
                assert_eq!(ttft_sum, 0.0);
                assert_eq!(itl_sum, 0.0);
            } else {
                assert!(ttft_sum > 0.0, "reasoning must await the prefill slot");
                assert!(itl_sum > 0.0, "every token transition must await ITL");
            }
        }
    }

    async fn collect_raw_stream(stream: impl Stream<Item = Result<Bytes, Infallible>>) -> Vec<u8> {
        let chunks = futures::StreamExt::collect::<Vec<_>>(stream).await;
        let mut body = Vec::new();
        for chunk in chunks {
            body.extend_from_slice(&chunk.unwrap());
        }
        body
    }

    fn completion_ctx(state: &Arc<AppState>) -> RequestCtx {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "prompt": "hello world",
            "stream": true,
            "max_tokens": 8
        }))
        .unwrap();
        let req_gen = GenRequest::Completion(&request);
        RequestCtx::build(
            "cmpl_test",
            &req_gen,
            "/v1/completions",
            crate::paused_clock::PausedClock::new().epoch().into_std(),
            state,
        )
    }

    #[tokio::test]
    async fn text_stream_mid_frame_matches_the_reference_serializer() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let ctx = completion_ctx(&state);
        let created = 1_700_000_000;
        let prefix = text_stream_mid_prefix(&ctx, created);
        for token in TOKENS {
            let expected = sse_chunk_ser(&TextStreamChunk {
                id: &ctx.request_id,
                object: "text_completion",
                created,
                model: &ctx.model,
                choices: [TextChoiceDelta {
                    index: 0,
                    text: token,
                    finish_reason: None,
                }],
            });
            assert_eq!(
                text_stream_mid_frame(&prefix, token),
                expected,
                "token {token:?} must serialize byte-identically"
            );
        }
    }

    /// The timed (non-`--fast`) `/v1/completions` path must emit the hoisted
    /// mid frames byte-identically for a multi-token stream.
    #[tokio::test]
    async fn text_stream_emits_reference_identical_token_frames() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            // A non-zero delay selects the timed path; 1 us keeps the test fast.
            ttft: 0.001,
            itl: 0.001,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let ctx = completion_ctx(&state);
        assert!(!ctx.latency_sim.is_fast(), "need the timed path");
        let tokens = ctx.tokenized.tokens.clone();
        assert!(tokens.len() > 1, "need a multi-token stream: {tokens:?}");

        let body = collect_raw_stream(text_stream(
            state,
            ctx,
            "/v1/completions".to_string(),
            false,
        ))
        .await;

        // Recover the stream's own mid-frame prefix from the body, then require
        // every non-final token to have produced exactly that prefix + token.
        let marker = b",\"choices\":[{\"index\":0,\"text\":";
        let prefix_end = body
            .windows(marker.len())
            .position(|window| window == marker)
            .expect("mid-frame prefix marker")
            + marker.len();
        let prefix = &body[..prefix_end];
        assert!(
            prefix.starts_with(b"data: {\"id\":\"cmpl_test")
                && prefix.ends_with(b",\"choices\":[{\"index\":0,\"text\":"),
            "unexpected mid-frame prefix: {:?}",
            String::from_utf8_lossy(prefix)
        );
        let expected: Vec<u8> = tokens[..tokens.len() - 1]
            .iter()
            .flat_map(|token| text_stream_mid_frame(prefix, token).to_vec())
            .collect();
        assert!(
            body.windows(expected.len())
                .any(|window| window == expected),
            "mid frames must appear contiguously and byte-identically"
        );
    }
}

#[cfg(test)]
mod cache_reporting_tests {
    use super::*;
    use crate::config::{CacheReporting, MockServerConfig};

    /// `--prefix-cache-hit-rate 1.0` makes every request a deterministic hit of
    /// `prompt_tokens - 1` cached tokens (see `PrefixCache::cached_tokens`), so
    /// the three modes are distinguishable on a single request.
    fn state_with_mode(cache_reporting: CacheReporting) -> Arc<AppState> {
        AppState::build(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            fixed_output_tokens: Some(2),
            prefix_cache_hit_rate: 1.0,
            cache_reporting,
            ..Default::default()
        })
        .expect("mock-server state builds")
    }

    fn request(stream: bool) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello world, this prompt has several tokens"}],
            "stream": stream,
            "stream_options": {"include_usage": true},
            "max_tokens": 2
        }))
        .unwrap()
    }

    fn chat_usage(cache_reporting: CacheReporting) -> Value {
        let state = state_with_mode(cache_reporting);
        let (content_type, body) = render_chat_completion_fast(&state, &request(false));
        assert_eq!(content_type, "application/json");
        let response: Value = serde_json::from_slice(&body).unwrap();
        response["usage"].clone()
    }

    #[tokio::test]
    async fn always_reports_the_cache_hit() {
        let usage = chat_usage(CacheReporting::Always);
        let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap();
        assert!(
            prompt_tokens >= 2,
            "test prompt must tokenize to >= 2 tokens"
        );
        assert_eq!(
            usage["prompt_tokens_details"],
            json!({"cached_tokens": prompt_tokens - 1})
        );
    }

    #[tokio::test]
    async fn zero_forces_cached_tokens_to_zero() {
        let usage = chat_usage(CacheReporting::Zero);
        assert_eq!(usage["prompt_tokens_details"], json!({"cached_tokens": 0}));
    }

    #[tokio::test]
    async fn simulated_reports_the_oracles_fabricated_hit_share() {
        // The default matches the oracle's `create_usage`:
        // a deterministic 30-60% fabricated `cached_tokens`, independent of
        // the (here: forced 100%) real prefix-cache simulation.
        let usage = chat_usage(CacheReporting::Simulated);
        let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap();
        assert!(
            prompt_tokens >= 2,
            "test prompt must tokenize to >= 2 tokens"
        );
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert!(
            cached >= prompt_tokens * 30 / 100 && cached <= prompt_tokens * 60 / 100,
            "fabricated cached_tokens {cached} must be 30-60% of {prompt_tokens}"
        );
        assert_ne!(
            cached,
            prompt_tokens - 1,
            "the fabricated value must not coincide with the forced real hit"
        );
        // Deterministic per prompt text: the same request repeats the value.
        assert_eq!(chat_usage(CacheReporting::Simulated), usage);
        // The oracle always emits the completion details block too.
        let details = &usage["completion_tokens_details"];
        assert!(details.get("reasoning_tokens").is_some());
        assert!(details.get("accepted_prediction_tokens").is_some());
        assert!(details.get("rejected_prediction_tokens").is_some());
    }

    #[tokio::test]
    async fn off_omits_prompt_tokens_details_and_nothing_else() {
        let off_usage = chat_usage(CacheReporting::Off);
        assert!(off_usage.get("prompt_tokens_details").is_none());

        // Omission is the only wire difference from the `always` mode.
        let mut expected = chat_usage(CacheReporting::Always);
        expected
            .as_object_mut()
            .unwrap()
            .remove("prompt_tokens_details");
        assert_eq!(off_usage, expected);
    }

    #[tokio::test]
    async fn off_omits_prompt_tokens_details_from_the_streaming_usage_chunk() {
        let state = state_with_mode(CacheReporting::Off);
        let (content_type, body) = render_chat_completion_fast(&state, &request(true));
        assert_eq!(content_type, "text/event-stream");
        let frames: Vec<Value> = String::from_utf8_lossy(&body)
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        let usage = frames
            .iter()
            .find(|frame| frame["choices"] == json!([]) && frame.get("usage").is_some())
            .expect("usage-only frame");
        assert!(usage["usage"].get("prompt_tokens_details").is_none());
    }

    /// A reasoning-capable model whose reasoning allocation consumes the whole
    /// output budget produces reasoning deltas and no content delta.
    ///
    /// The oracle stamps `finish_reason` on the last reasoning chunk in exactly
    /// that case (see [`terminal_finish_reason`]). Without it the stream never
    /// terminates: no frame carries a finish reason at all, so the client
    /// cannot tell a length-truncated complete reply from a stream that died
    /// mid-flight.
    #[tokio::test]
    async fn reasoning_exhausted_chat_stream_stamps_the_terminal_finish_reason() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let ctx = reasoning_exhausted_ctx(&state);
        assert!(
            ctx.tokenized.tokens.is_empty(),
            "the reasoning allocation must consume the whole budget: {} content tokens",
            ctx.tokenized.tokens.len()
        );
        assert_eq!(ctx.tokenized.reasoning_content_tokens.len(), 20);
        assert_eq!(ctx.tokenized.finish_reason, "length");

        // The batched fast renderer and the continuous-usage renderer are
        // separate code paths; both must carry the terminal reason.
        for (name, body) in [
            ("fast", render_chat_fast_body(&ctx, false)),
            ("continuous-usage", render_chat_usage_body(&ctx, false)),
        ] {
            assert_terminal_finish_reason(name, &body);
        }

        // The timed per-token path is a third implementation.
        let timed_state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ttft: 0.001,
            itl: 0.001,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let stream = chat_stream(
            timed_state.clone(),
            reasoning_exhausted_ctx(&timed_state),
            "/v1/chat/completions".to_string(),
            false,
            None,
        );
        let mut body = Vec::new();
        for chunk in futures::StreamExt::collect::<Vec<_>>(stream).await {
            body.extend_from_slice(&chunk.expect("chat stream chunk"));
        }
        assert_terminal_finish_reason("timed", &body);
    }

    fn reasoning_exhausted_ctx(state: &Arc<AppState>) -> RequestCtx {
        // `max_tokens: 20` caps the total budget, while the default `medium`
        // reasoning effort requests 250 tokens — so the whole budget goes to
        // reasoning and `finish_reason` resolves to `length`.
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": "think about this"}],
            "stream": true,
            "max_tokens": 20,
        }))
        .expect("valid chat request");
        let req_gen = GenRequest::Chat(&request);
        RequestCtx::build(
            "chatcmpl",
            &req_gen,
            "/v1/chat/completions",
            crate::paused_clock::PausedClock::new().epoch().into_std(),
            state,
        )
    }

    /// The last choice-bearing frame must carry `finish_reason`, and nothing
    /// choice-bearing may follow it.
    fn assert_terminal_finish_reason(name: &str, body: &[u8]) {
        let frames: Vec<Value> = String::from_utf8_lossy(body)
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        let choice_frames: Vec<&Value> = frames
            .iter()
            .filter(|frame| frame["choices"].as_array().is_some_and(|c| !c.is_empty()))
            .collect();
        assert_eq!(
            choice_frames.len(),
            20,
            "{name}: one frame per reasoning token"
        );
        assert!(
            choice_frames
                .iter()
                .all(|frame| frame["choices"][0]["delta"].get("content").is_none()),
            "{name}: a reasoning-exhausted reply has no content delta"
        );
        let last = choice_frames.last().expect("reasoning frames");
        assert_eq!(
            last["choices"][0]["finish_reason"],
            json!("length"),
            "{name}: the terminal reasoning frame must carry the finish reason"
        );
    }
}

#[cfg(test)]
mod chat_response_header_tests {
    use super::*;
    use crate::config::MockServerConfig;

    #[tokio::test]
    async fn chat_response_headers_cover_streamed_plain_and_parallel_routes() {
        for (stream, parallel) in [(false, false), (true, false), (true, true)] {
            for is_configured in [false, true] {
                let config = MockServerConfig {
                    no_tokenizer: true,
                    fixed_output_tokens: Some(2),
                    chat_parallel_echo_script: parallel,
                    chat_response_headers: if is_configured {
                        vec![
                            "set-cookie: session=probe".to_owned(),
                            "x-test-marker: control".to_owned(),
                            "missing colon".to_owned(),
                            "bad name: value".to_owned(),
                            "x-invalid: bad\r\nvalue".to_owned(),
                        ]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                };
                let request = serde_json::from_value(json!({"model":"m", "messages":[{"role":"user","content":"hello"}], "stream":stream})).unwrap();
                let response = chat_completions(
                    State(AppState::build(config).expect("mock-server state builds")),
                    MockJson(request),
                )
                .await
                .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(
                    response
                        .headers()
                        .get("set-cookie")
                        .map(|value| value.to_str().unwrap()),
                    is_configured.then_some("session=probe")
                );
                assert_eq!(
                    response
                        .headers()
                        .get("x-test-marker")
                        .map(|value| value.to_str().unwrap()),
                    is_configured.then_some("control")
                );
                assert!(response.headers().get("x-invalid").is_none());
                assert_eq!(
                    response.headers().get(header::CONTENT_TYPE).unwrap(),
                    if stream {
                        "text/event-stream"
                    } else {
                        "application/json"
                    }
                );
            }
        }
    }
}

#[cfg(test)]
mod orca_load_header_tests {
    use super::*;
    use crate::config::MockServerConfig;

    fn request() -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false,
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn chat_completions_emits_configured_header_non_streaming() {
        let state = AppState::build(MockServerConfig {
            orca_load_header: Some("TEXT cpu_utilization=0.5".to_string()),
            no_tokenizer: true,
            fixed_output_tokens: Some(2),
            ..Default::default()
        })
        .expect("mock-server state builds");
        let response = chat_completions(State(state), MockJson(request()))
            .await
            .unwrap();
        assert_eq!(
            response
                .headers()
                .get(ORCA_LOAD_HEADER)
                .map(|v| v.to_str().unwrap()),
            Some("TEXT cpu_utilization=0.5")
        );
    }

    #[test]
    fn invalid_orca_load_header_fails_state_build() {
        let Err(error) = AppState::build(MockServerConfig {
            orca_load_header: Some("TEXT cpu=0.5\nX-Injected: 1".to_string()),
            no_tokenizer: true,
            ..Default::default()
        }) else {
            panic!("an invalid --orca-load-header must not build a state");
        };
        assert!(
            matches!(error, crate::state::AppStateError::OrcaLoadHeader { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("--orca-load-header"), "{error}");
    }

    #[tokio::test]
    async fn chat_completions_emits_configured_header_streaming() {
        let state = AppState::build(MockServerConfig {
            orca_load_header: Some("TEXT cpu_utilization=0.5".to_string()),
            no_tokenizer: true,
            fixed_output_tokens: Some(2),
            ..Default::default()
        })
        .expect("mock-server state builds");
        let mut req = request();
        req.stream = true;
        let response = chat_completions(State(state), MockJson(req)).await.unwrap();
        let headers = response.headers();
        assert_eq!(
            headers.get(ORCA_LOAD_HEADER).map(|v| v.to_str().unwrap()),
            Some("TEXT cpu_utilization=0.5")
        );
        assert_eq!(
            headers
                .get(header::CONTENT_TYPE)
                .map(|v| v.to_str().unwrap()),
            Some("text/event-stream")
        );
        assert_eq!(
            headers
                .get(header::CACHE_CONTROL)
                .map(|v| v.to_str().unwrap()),
            Some("no-cache")
        );
    }

    #[tokio::test]
    async fn chat_completions_omits_header_by_default() {
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            fixed_output_tokens: Some(2),
            ..Default::default()
        })
        .expect("mock-server state builds");
        let response = chat_completions(State(state), MockJson(request()))
            .await
            .unwrap();
        assert!(response.headers().get(ORCA_LOAD_HEADER).is_none());
    }

    #[tokio::test]
    async fn nvext_token_data_reports_the_token_id_count_as_prompt_tokens() {
        // A `nvext_token_data` request carries its prompt as `nvext.token_data`;
        // the served usage must bill the ID count, not the placeholder
        // messages.
        let state = AppState::build(MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        })
        .expect("mock-server state builds");
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "shape replay"}],
            "stream": false,
            "max_tokens": 8,
            "ignore_eos": true,
            "nvext": {"token_data": [11, 22, 33, 44, 55, 66, 77]},
        }))
        .unwrap();
        let response = chat_completions(State(state), MockJson(req)).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read body");
        let body: Value = serde_json::from_slice(&bytes).expect("json body");
        assert_eq!(body["usage"]["prompt_tokens"], json!(7));
        assert_eq!(body["usage"]["completion_tokens"], json!(8));
        assert_eq!(body["usage"]["total_tokens"], json!(15));
    }
}

pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    MockJson(req): MockJson<MessagesRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    // The real API rejects requests without the anthropic-version header and
    // the pin mirrors it with a typed 400. The pin's
    // `@with_error_injection` wraps the handler, so injection fires first.
    if !headers.contains_key("anthropic-version") {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "anthropic-version header is required",
                    "type": "invalid_request_error",
                },
                "type": "error",
            })),
        )
            .into_response());
    }
    let endpoint = "/v1/messages";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Messages(&req);
    // One id for the record and the served response, like the oracle's
    // make_ctx; the id SCHEME differs by design (the oracle mints
    // `msg_mock_<uuid4>`, the native `msg_<seq>` — `make_anthropic_message_id`).
    let ctx = RequestCtx::build_with_id(
        make_anthropic_message_id(),
        &req_gen,
        endpoint,
        start,
        &state,
    );
    let tool_use = synthesize_tool_use(&req);
    let cache_triple = anthropic_cache_triple(&state, &req, &ctx);

    if req.stream {
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        Ok(sse_response(
            messages_stream(state, ctx, endpoint.to_string(), tool_use, cache_triple),
            None,
        ))
    } else {
        state.recorder.record_request_start(endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
        let latency = start.elapsed();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        let body = build_messages_response(&ctx, tool_use.as_ref(), cache_triple);
        let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
        state.recorder.record_request_bytes(
            endpoint,
            ctx.prompt_bytes as u64,
            json_body.len() as u64,
        );
        state.recorder.record_llm_success(
            endpoint,
            &ctx.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(endpoint);

        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json_body))
            .map_err(internal_error)?)
    }
}

/// Adds configured `--usage-*` fields, leaving zero-valued fields absent.
fn apply_usage_fields(usage: &mut Usage, cfg: &crate::config::MockServerConfig) {
    if cfg.usage_cache_write_tokens != 0 {
        usage.cache_creation_input_tokens = Some(cfg.usage_cache_write_tokens);
    }
    if cfg.usage_cache_miss_tokens != 0 {
        usage.prompt_cache_miss_tokens = Some(cfg.usage_cache_miss_tokens);
    }
    if cfg.usage_cache_read_tokens != 0 {
        usage.cache_read_input_tokens = Some(cfg.usage_cache_read_tokens);
    }
    if cfg.usage_tool_use_prompt_tokens != 0 {
        usage.tool_use_prompt_token_count = Some(cfg.usage_tool_use_prompt_tokens);
    }
    if cfg.usage_prompt_audio_seconds != 0.0 {
        usage.prompt_audio_seconds = Some(cfg.usage_prompt_audio_seconds);
    }
    if cfg.usage_prompt_audio_tokens != 0 {
        usage
            .prompt_tokens_details
            .get_or_insert_with(Default::default)
            .audio_tokens = Some(cfg.usage_prompt_audio_tokens);
    }
    if cfg.usage_completion_audio_tokens != 0
        || cfg.usage_accepted_prediction_tokens != 0
        || cfg.usage_rejected_prediction_tokens != 0
    {
        let details = usage
            .completion_tokens_details
            .get_or_insert_with(Default::default);
        if cfg.usage_completion_audio_tokens != 0 {
            details.audio_tokens = Some(cfg.usage_completion_audio_tokens);
        }
        if cfg.usage_accepted_prediction_tokens != 0 {
            details.accepted_prediction_tokens = Some(cfg.usage_accepted_prediction_tokens);
        }
        if cfg.usage_rejected_prediction_tokens != 0 {
            details.rejected_prediction_tokens = Some(cfg.usage_rejected_prediction_tokens);
        }
    }
}

/// Anthropic `messages` usage object, rendered from the disjoint
/// `(input, cache_read, cache_creation)` triple of [`anthropic_cache_triple`].
/// The pin always carries the Anthropic cache accounting fields on
/// /v1/messages (0 by default); the disjoint values surface when the
/// corresponding `--usage-*` knobs are set or the request opts into the
/// prompt-cache simulation. Key order follows the pin's non-streaming
/// builder: input, output, creation, read.
fn anthropic_usage(
    input_tokens: u64,
    output_tokens: u64,
    cache_read_input_tokens: u64,
    cache_creation_input_tokens: u64,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("input_tokens".into(), json!(input_tokens));
    obj.insert("output_tokens".into(), json!(output_tokens));
    obj.insert(
        "cache_creation_input_tokens".into(),
        json!(cache_creation_input_tokens),
    );
    obj.insert(
        "cache_read_input_tokens".into(),
        json!(cache_read_input_tokens),
    );
    Value::Object(obj)
}

/// The pin's streaming-side `_anthropic_usage` key order:
/// input, creation, read, output. Used by `message_start`/`message_delta`.
fn anthropic_stream_usage(
    input_tokens: u64,
    cache_read_input_tokens: u64,
    cache_creation_input_tokens: u64,
    output_tokens: u64,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("input_tokens".into(), json!(input_tokens));
    obj.insert(
        "cache_creation_input_tokens".into(),
        json!(cache_creation_input_tokens),
    );
    obj.insert(
        "cache_read_input_tokens".into(),
        json!(cache_read_input_tokens),
    );
    obj.insert("output_tokens".into(), json!(output_tokens));
    Value::Object(obj)
}

/// Port of the pin's `_anthropic_cache_requested`: true when
/// the request opts into prompt caching via the top-level `cache_control`
/// (automatic mode — presence alone, `is not None`), a `cache_control` marker
/// on a `system` block, or one on a message content block.
fn anthropic_cache_requested(req: &MessagesRequest) -> bool {
    if req.cache_control.is_some() {
        return true;
    }
    if let Some(Value::Array(blocks)) = &req.system
        && blocks
            .iter()
            .any(|b| b.get("cache_control").is_some_and(value_is_truthy))
    {
        return true;
    }
    req.messages.iter().any(|message| match &message.content {
        Value::Array(blocks) => blocks
            .iter()
            .any(|b| b.get("cache_control").is_some_and(value_is_truthy)),
        _ => false,
    })
}

/// Python's `round()` — half-to-even — over `num / den` for nonnegative
/// integers (the pin's char-proportional attribution).
fn round_half_even(num: u128, den: u128) -> u64 {
    let q = num / den;
    let r = num % den;
    let up = match (2 * r).cmp(&den) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => q % 2 == 1,
    };
    (q + u128::from(up)) as u64
}

/// Port of the pin's `simulate_anthropic_cache` with its
/// DISJOINT accounting contract: the returned
/// `(input_tokens, cache_read_input_tokens, cache_creation_input_tokens)`
/// always sums to `total_prompt_tokens`, and `input_tokens` is 0 whenever
/// caching is on — mirroring the real API, where `input_tokens` counts only
/// the uncached remainder.
///
/// Prefix granularity is message boundaries: the longest previously-seen
/// serialized `system + messages[:k]` prefix is served from cache
/// (`cache_read`), everything after it is written (`cache_creation`).
/// Token attribution across boundaries is char-proportional against the mock
/// tokenizer's total. The digests key a process-local set, so the native
/// blake2s digests over the serde-serialized messages stand in for the pin's
/// sha256 over its pydantic dump — the cache never crosses processes, only
/// hit/miss BEHAVIOR and the attribution ratio must match.
fn simulate_anthropic_cache(
    state: &AppState,
    model: &str,
    system: Option<&Value>,
    messages: &[Message],
    total_prompt_tokens: u64,
) -> (u64, u64, u64) {
    let mut acc: Vec<u8> = match system {
        Some(value) => serde_json::to_vec(value).unwrap_or_default(),
        None => Vec::new(),
    };
    let mut boundaries: Vec<(String, usize)> = Vec::with_capacity(messages.len());
    for message in messages {
        if let Ok(bytes) = serde_json::to_vec(message) {
            acc.extend_from_slice(&bytes);
        }
        let digest = {
            let mut hasher = Blake2s256::new();
            hasher.update(&acc);
            format!("{:x}", hasher.finalize())
        };
        boundaries.push((digest, acc.len()));
    }

    let Some(&(_, last_boundary_chars)) = boundaries.last() else {
        return (total_prompt_tokens, 0, 0);
    };
    if total_prompt_tokens == 0 {
        return (total_prompt_tokens, 0, 0);
    }

    let total_chars = last_boundary_chars as u128;
    let total = u128::from(total_prompt_tokens);
    let mut cache = state.anthropic_prefix_cache.lock();
    let mut read_tokens = 0u64;
    for (digest, chars) in &boundaries {
        if cache.contains(&(model.to_string(), digest.clone())) {
            read_tokens = read_tokens.max(round_half_even(total * *chars as u128, total_chars));
        }
    }
    for (digest, _) in &boundaries {
        cache.insert((model.to_string(), digest.clone()));
    }

    let read_tokens = read_tokens.min(total_prompt_tokens);
    (0, read_tokens, total_prompt_tokens - read_tokens)
}

/// Disjoint `(input, cache_read, cache_creation)` accounting for a Messages
/// request. The no-cache identity keeps the full prompt
/// as uncached `input_tokens` alongside any `--usage-cache-*` knob values
/// (knobs are a synthetic injection and do not rebalance the input count); a
/// request that opts into caching gets the simulated prefix cache's disjoint
/// triple, which REPLACES the knob values — the oracle has no knobs, so the
/// simulation is the authoritative cache state when it runs.
fn anthropic_cache_triple(
    state: &AppState,
    req: &MessagesRequest,
    ctx: &RequestCtx,
) -> (u64, u64, u64) {
    let total = ctx.usage.prompt_tokens as u64;
    if !anthropic_cache_requested(req) {
        return (
            total,
            ctx.usage.cache_read_input_tokens.unwrap_or(0) as u64,
            ctx.usage.cache_creation_input_tokens.unwrap_or(0) as u64,
        );
    }
    simulate_anthropic_cache(state, &req.model, req.system.as_ref(), &req.messages, total)
}

/// The pin's `_INPUT_JSON_FRAGMENT_CHARS`: real servers
/// chunk `input_json_delta` across many fragments, so the mock streams the
/// fabricated tool input in small pieces to exercise the reassembly path.
const INPUT_JSON_FRAGMENT_CHARS: usize = 16;

/// The pin's `_ANTHROPIC_STOP_REASON_MAP`:
/// `stop` -> `end_turn`, `length` -> `max_tokens`.
fn anthropic_stop_reason(finish_reason: &str) -> &str {
    match finish_reason {
        "stop" => "end_turn",
        "length" => "max_tokens",
        other => other,
    }
}

/// The pin's `_should_emit_tool_use`: any declared `tools`
/// synthesize a `tool_use` block for the first declared tool (fabricated
/// input) unless `tool_choice.type == "none"` — `auto`/absent synthesize,
/// matching the oracle's deliberate deterministic-always-tool rule.
fn synthesize_tool_use(req: &MessagesRequest) -> Option<Value> {
    let tools = req.tools.as_ref().filter(|tools| !tools.is_empty())?;
    let choice_type = req
        .tool_choice
        .as_ref()
        .and_then(|choice| choice.get("type"))
        .and_then(Value::as_str);
    if choice_type == Some("none") {
        return None;
    }
    // The oracle's `first.get("name") or "mock_tool"` also replaces an
    // empty-string name.
    let name = tools[0]
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("mock_tool");
    Some(json!({
        "type": "tool_use",
        "id": "toolu_mock_1",
        "name": name,
        "input": {"arg": "value"},
    }))
}

fn build_messages_response(
    ctx: &RequestCtx,
    tool_use: Option<&Value>,
    cache_triple: (u64, u64, u64),
) -> Value {
    // The pin prepends a thinking block for reasoning models,
    // then the text block, then any synthesized tool_use.
    let mut content = Vec::new();
    if let Some(thinking) = ctx.tokenized.reasoning_content() {
        content.push(json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": "mock-signature",
        }));
    }
    content.push(json!({"type": "text", "text": ctx.tokenized.content()}));
    let stop_reason = if let Some(block) = tool_use {
        content.push(block.clone());
        "tool_use"
    } else {
        anthropic_stop_reason(ctx.tokenized.finish_reason)
    };
    let (input_tokens, cache_read, cache_creation) = cache_triple;
    json!({
        "id": ctx.request_id,
        "type": "message",
        "role": "assistant",
        "model": ctx.model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": anthropic_usage(
            input_tokens,
            ctx.usage.completion_tokens as u64,
            cache_read,
            cache_creation,
        ),
    })
}

pub async fn text_completions(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<CompletionRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/completions";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Completion(&req);
    let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, &state);

    if req.stream {
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        let include_usage = req.include_usage();
        let orca_load_header = ctx.orca_load_header.clone();
        let body = text_stream(state.clone(), ctx, endpoint.to_string(), include_usage);
        Ok(sse_response(body, orca_load_header.as_ref()))
    } else {
        state.recorder.record_request_start(endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
        let latency = start.elapsed();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        let body = build_completion_response(&ctx);
        let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
        state.recorder.record_request_bytes(
            endpoint,
            ctx.prompt_bytes as u64,
            json_body.len() as u64,
        );
        state.recorder.record_llm_success(
            endpoint,
            &ctx.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(endpoint);

        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(value) = ctx.orca_load_header.clone() {
            builder = builder.header(ORCA_LOAD_HEADER, value);
        }
        Ok(builder
            .body(Body::from(json_body))
            .map_err(internal_error)?)
    }
}

fn build_completion_response(ctx: &RequestCtx) -> Value {
    let mut response = json!({
        "id": ctx.request_id,
        "object": "text_completion",
        "created": created_secs(),
        "model": ctx.model,
        "choices": [{
            "index": 0,
            "finish_reason": ctx.tokenized.finish_reason,
            "text": ctx.tokenized.content(),
        }],
        "usage": ctx.usage,
    });
    attach_spec_decode(&mut response, ctx);
    response
}

/// Token-native usage has no reasoning split.
pub(crate) fn token_native_usage(isl: usize, osl: usize) -> Usage {
    Usage {
        prompt_tokens: isl,
        completion_tokens: osl,
        total_tokens: isl + osl,
        completion_tokens_details: None,
        prompt_tokens_details: None,
        cache_creation_input_tokens: None,
        prompt_cache_miss_tokens: None,
        tool_use_prompt_token_count: None,
        prompt_audio_seconds: None,
        cache_read_input_tokens: None,
    }
}

/// vLLM/Dynamo token-in / token-out Generate. Consumes the request's raw
/// `token_ids` as the prompt (ISL = its length), derives the output length from
/// `sampling_params` with the shared budget logic, and returns integer
/// `choices[].token_ids`. The endpoint accepts only `stream: false`.
pub async fn vllm_generate(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<VllmGenerateRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/inference/v1/generate";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);

    let isl = req.token_ids.len();
    let (out_ids, finish_reason) = crate::tokens::generate_output_token_ids(
        &req.token_ids,
        req.sampling_params.max_tokens,
        req.sampling_params.min_tokens,
        req.sampling_params.ignore_eos,
    );
    let osl = out_ids.len();
    let usage = token_native_usage(isl, osl);
    let request_id = req
        .request_id
        .clone()
        .unwrap_or_else(|| make_request_id("gen"));

    let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
    let latency_sim = LatencySimulator::new(
        state.clock_anchor,
        &state.config,
        isl,
        osl,
        active_inflight,
        state.scheduler.clone(),
        &request_id,
        0,
    );

    state.recorder.record_request_start(endpoint, &req.model);
    state.recorder.record_llm_inflight_start(&req.model);
    let (prefill, _decode) = latency_sim.wait_for_tokens(osl).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };

    let body = json!({
        "id": request_id,
        "object": "generate",
        "created": created_secs(),
        "model": req.model,
        "choices": [{
            "index": 0,
            "token_ids": out_ids,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    });
    let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
    state
        .recorder
        .record_request_bytes(endpoint, isl as u64, json_body.len() as u64);
    state
        .recorder
        .record_llm_success(endpoint, &req.model, latency.as_secs_f64(), &usage, &info);
    state.recorder.record_llm_inflight_end(&req.model);
    state.recorder.record_request_end(endpoint);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json_body))
        .map_err(internal_error)
}

/// SGLang token-native streaming Generate with cumulative `output_ids` frames.
pub async fn sglang_generate(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<SglangGenerateRequest>,
) -> AppResult<Response> {
    if !req.stream {
        return Err(AppError {
            status: StatusCode::BAD_REQUEST,
            message: "SGLang /generate requires stream=true".into(),
            retry_after: None,
        });
    }
    if let Some(error) = maybe_inject_error(&state) {
        return Err(error);
    }
    let endpoint = "/generate";
    let request_id = req.rid.unwrap_or_else(|| make_request_id("sglang"));
    let model = "mock-sglang";
    let isl = req.input_ids.len();
    let (output_ids, finish_reason) = crate::tokens::generate_output_token_ids(
        &req.input_ids,
        req.sampling_params.max_tokens,
        req.sampling_params.min_tokens,
        req.sampling_params.ignore_eos,
    );
    state.recorder.init_model_config(model);
    let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
    let latency_sim = LatencySimulator::new(
        state.clock_anchor,
        &state.config,
        isl,
        output_ids.len(),
        active_inflight,
        state.scheduler.clone(),
        &request_id,
        0,
    );
    let is_incremental = state.config.sglang_incremental_streaming_output;
    Ok(sse_response(
        sglang_generate_stream(
            state,
            endpoint.to_owned(),
            model.to_owned(),
            request_id,
            isl,
            output_ids,
            finish_reason,
            latency_sim,
            is_incremental,
        ),
        None,
    ))
}

/// Emit the token-native SGLang stream on the same timing and metrics lifecycle
/// as the OpenAI mock streams.
#[allow(clippy::too_many_arguments)]
fn sglang_generate_stream(
    state: Arc<AppState>,
    endpoint: String,
    model: String,
    request_id: String,
    isl: usize,
    output_ids: Vec<u32>,
    finish_reason: &'static str,
    latency_sim: LatencySimulator,
    is_incremental: bool,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    async_stream::stream! {
        let start = Instant::now();
        let labeled = state.recorder.labeled(&endpoint, &model);
        state.recorder.record_streaming_start(&labeled);
        state.recorder.record_request_start(&endpoint, &model);
        state.recorder.record_llm_inflight_start(&model);
        let midstream_error = state.inject_midstream();
        let emit = if midstream_error {
            output_ids.len().min(MIDSTREAM_TOKENS_BEFORE_ERROR)
        } else {
            output_ids.len()
        };
        let mut first_emit = None;
        let mut last_emit = None;
        let mut response_bytes = 0_u64;
        for index in 0..emit {
            let emitted_at = latency_sim.wait_for_index(index).await;
            if let Some(last) = last_emit {
                state.recorder.record_itl_fast(&labeled, emitted_at.duration_since(last).as_secs_f64());
            } else {
                state.recorder.record_ttft_fast(&labeled, emitted_at.duration_since(start).as_secs_f64());
                first_emit = Some(emitted_at);
            }
            last_emit = Some(emitted_at);
            state.recorder.record_streamed_token_fast(&labeled);
            let frame = sse_chunk(&json!({
                "model": model,
                "output_ids": if is_incremental { output_ids[index..=index].to_vec() } else { output_ids[..=index].to_vec() },
                "meta_info": {
                    "id": request_id,
                    "prompt_tokens": isl,
                    "completion_tokens": index + 1,
                    "finish_reason": (index + 1 == output_ids.len()).then_some(finish_reason),
                }
            }));
            response_bytes = response_bytes.saturating_add(frame.len() as u64);
            yield Ok::<Bytes, Infallible>(frame);
        }
        if midstream_error {
            yield Ok::<Bytes, Infallible>(sse_error_frame("Simulated mid-stream error injected by aiperf-mock-server"));
            state.recorder.record_error(&endpoint, "midstream_sse_error");
            state.recorder.record_llm_inflight_end(&model);
            state.recorder.record_request_end(&endpoint);
            return;
        }
        let done = sse_done();
        response_bytes = response_bytes.saturating_add(done.len() as u64);
        yield Ok::<Bytes, Infallible>(done);
        let latency = start.elapsed();
        let prefill = first_emit.map_or(Duration::ZERO, |time| time.duration_since(start));
        state.recorder.record_request_bytes(&endpoint, isl as u64, response_bytes);
        state.recorder.record_llm_success(&endpoint, &model, latency.as_secs_f64(), &token_native_usage(isl, output_ids.len()), &LLMLatencyInfo { e2e: latency, prefill, decode: latency.saturating_sub(prefill) });
        state.recorder.record_llm_inflight_end(&model);
        state.recorder.record_request_end(&endpoint);
    }
}

/// Ollama native single-turn Generate API: `POST /api/generate`, NDJSON
/// streaming (one complete JSON object per line, no `data: ` prefix, no
/// `[DONE]` sentinel).
pub async fn ollama_generate(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<OllamaGenerateRequest>,
) -> AppResult<Response> {
    if let Some(error) = maybe_inject_error(&state) {
        return Err(error);
    }
    let endpoint = "/api/generate";
    let isl = req.prompt.split_whitespace().count().max(1);
    let (output_ids, _finish_reason) =
        crate::tokens::generate_output_token_ids(&vec![0u32; isl], None, None, false);
    state.recorder.init_model_config(&req.model);
    let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
    let latency_sim = LatencySimulator::new(
        state.clock_anchor,
        &state.config,
        isl,
        output_ids.len(),
        active_inflight,
        state.scheduler.clone(),
        "ollama-generate",
        0,
    );
    if !req.stream {
        return Ok(ollama_generate_complete(
            state,
            endpoint,
            req.model,
            isl,
            output_ids,
            latency_sim,
        )
        .await);
    }
    Ok(ndjson_response(
        ollama_generate_stream(
            state,
            endpoint.to_owned(),
            req.model,
            isl,
            output_ids,
            latency_sim,
        ),
        None,
    ))
}

/// Build the one Ollama `done: true` object shared by the streaming path's
/// final line and the non-streaming path's whole response, differing only in
/// whether `response` carries the concatenated text.
fn ollama_generate_final_object(
    model: &str,
    isl: usize,
    osl: usize,
    latency: Duration,
    prefill: Duration,
    response_text: String,
) -> Value {
    json!({
        "model": model,
        "response": response_text,
        "done": true,
        "done_reason": "stop",
        "context": Value::Array(vec![]),
        "total_duration": latency.as_nanos() as u64,
        "load_duration": 0,
        "prompt_eval_count": isl,
        "prompt_eval_duration": prefill.as_nanos() as u64,
        "eval_count": osl,
        "eval_duration": latency.saturating_sub(prefill).as_nanos() as u64,
    })
}

/// Non-streaming `POST /api/generate` (`"stream": false`): one buffered
/// response object with the full generated text, matching real Ollama's
/// non-streaming shape rather than an empty final-line placeholder.
async fn ollama_generate_complete(
    state: Arc<AppState>,
    endpoint: &str,
    model: String,
    isl: usize,
    output_ids: Vec<u32>,
    latency_sim: LatencySimulator,
) -> Response {
    let start = Instant::now();
    let labeled = state.recorder.labeled(endpoint, &model);
    state.recorder.record_request_start(endpoint, &model);
    state.recorder.record_llm_inflight_start(&model);
    let mut first_emit = None;
    let mut text = String::new();
    for index in 0..output_ids.len() {
        let emitted_at = latency_sim.wait_for_index(index).await;
        if first_emit.is_none() {
            state
                .recorder
                .record_ttft_fast(&labeled, emitted_at.duration_since(start).as_secs_f64());
            first_emit = Some(emitted_at);
        }
        let _ = write!(text, " tok{index}");
    }
    let latency = start.elapsed();
    let prefill = first_emit.map_or(Duration::ZERO, |time| time.duration_since(start));
    let body = ollama_generate_final_object(&model, isl, output_ids.len(), latency, prefill, text);
    let response_bytes = serde_json::to_vec(&body).map(|b| b.len()).unwrap_or(0) as u64;
    state
        .recorder
        .record_request_bytes(endpoint, isl as u64, response_bytes);
    state.recorder.record_llm_success(
        endpoint,
        &model,
        latency.as_secs_f64(),
        &token_native_usage(isl, output_ids.len()),
        &LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        },
    );
    state.recorder.record_llm_inflight_end(&model);
    state.recorder.record_request_end(endpoint);
    Json(body).into_response()
}

/// Emit one NDJSON line per generated token, then a final `done: true` line
/// carrying synthetic `eval_count`/`prompt_eval_count`/duration fields, on the
/// same `LatencySimulator`/recorder lifecycle `sglang_generate_stream` uses,
/// with NDJSON-line framing (`ndjson_line`) substituted for SSE framing.
fn ollama_generate_stream(
    state: Arc<AppState>,
    endpoint: String,
    model: String,
    isl: usize,
    output_ids: Vec<u32>,
    latency_sim: LatencySimulator,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    async_stream::stream! {
        let start = Instant::now();
        let labeled = state.recorder.labeled(&endpoint, &model);
        state.recorder.record_streaming_start(&labeled);
        state.recorder.record_request_start(&endpoint, &model);
        state.recorder.record_llm_inflight_start(&model);
        let midstream_error = state.inject_midstream();
        let emit = if midstream_error {
            output_ids.len().min(MIDSTREAM_TOKENS_BEFORE_ERROR)
        } else {
            output_ids.len()
        };
        let mut first_emit = None;
        let mut last_emit = None;
        let mut response_bytes = 0_u64;
        for index in 0..emit {
            let emitted_at = latency_sim.wait_for_index(index).await;
            if let Some(last) = last_emit {
                state.recorder.record_itl_fast(&labeled, emitted_at.duration_since(last).as_secs_f64());
            } else {
                state.recorder.record_ttft_fast(&labeled, emitted_at.duration_since(start).as_secs_f64());
                first_emit = Some(emitted_at);
            }
            last_emit = Some(emitted_at);
            state.recorder.record_streamed_token_fast(&labeled);
            // Mock server has no real tokenizer detokenize step; a stable
            // per-index placeholder token is sufficient for the reader
            // delivering one line per scheduled tick with monotonically
            // growing accumulated text.
            let token_text = format!(" tok{index}");
            let line = ndjson_line(&json!({
                "model": model,
                "response": token_text,
                "done": false,
            }));
            response_bytes = response_bytes.saturating_add(line.len() as u64);
            yield Ok::<Bytes, Infallible>(line);
        }
        if midstream_error {
            // Ollama writes a final JSON error line after the HTTP 200 head.
            let line = ndjson_line(&json!({"error": "mock midstream NDJSON error"}));
            response_bytes = response_bytes.saturating_add(line.len() as u64);
            yield Ok::<Bytes, Infallible>(line);
            state.recorder.record_request_bytes(&endpoint, isl as u64, response_bytes);
            state.recorder.record_error(&endpoint, "midstream_ndjson_error");
            state.recorder.record_llm_inflight_end(&model);
            state.recorder.record_request_end(&endpoint);
            return;
        }
        let latency = start.elapsed();
        let prefill = first_emit.map_or(Duration::ZERO, |time| time.duration_since(start));
        let final_line = ndjson_line(&ollama_generate_final_object(&model, isl, output_ids.len(), latency, prefill, String::new()));
        response_bytes = response_bytes.saturating_add(final_line.len() as u64);
        yield Ok::<Bytes, Infallible>(final_line);
        state.recorder.record_request_bytes(&endpoint, isl as u64, response_bytes);
        state.recorder.record_llm_success(&endpoint, &model, latency.as_secs_f64(), &token_native_usage(isl, output_ids.len()), &LLMLatencyInfo { e2e: latency, prefill, decode: latency.saturating_sub(prefill) });
        state.recorder.record_llm_inflight_end(&model);
        state.recorder.record_request_end(&endpoint);
    }
}

/// `POST /api/chat`: Ollama's native multi-turn Chat API. Same NDJSON
/// streaming/non-streaming split as `ollama_generate`, substituting a
/// `messages` array request and a `message.content` response field for
/// `prompt`/`response`.
pub async fn ollama_chat(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<OllamaChatRequest>,
) -> AppResult<Response> {
    if let Some(error) = maybe_inject_error(&state) {
        return Err(error);
    }
    let endpoint = "/api/chat";
    let isl = req
        .messages
        .iter()
        .map(|message| message.content.split_whitespace().count())
        .sum::<usize>()
        .max(1);
    let (output_ids, _finish_reason) =
        crate::tokens::generate_output_token_ids(&vec![0u32; isl], None, None, false);
    state.recorder.init_model_config(&req.model);
    let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
    let latency_sim = LatencySimulator::new(
        state.clock_anchor,
        &state.config,
        isl,
        output_ids.len(),
        active_inflight,
        state.scheduler.clone(),
        "ollama-chat",
        0,
    );
    if !req.stream {
        return Ok(
            ollama_chat_complete(state, endpoint, req.model, isl, output_ids, latency_sim).await,
        );
    }
    Ok(ndjson_response(
        ollama_chat_stream(
            state,
            endpoint.to_owned(),
            req.model,
            isl,
            output_ids,
            latency_sim,
        ),
        None,
    ))
}

/// Build the one Ollama Chat `done: true` object shared by the streaming
/// path's final line and the non-streaming path's whole response, differing
/// only in whether `message.content` carries the concatenated text.
fn ollama_chat_final_object(
    model: &str,
    isl: usize,
    osl: usize,
    latency: Duration,
    prefill: Duration,
    content: String,
) -> Value {
    json!({
        "model": model,
        "message": {"role": "assistant", "content": content},
        "done": true,
        "done_reason": "stop",
        "total_duration": latency.as_nanos() as u64,
        "load_duration": 0,
        "prompt_eval_count": isl,
        "prompt_eval_duration": prefill.as_nanos() as u64,
        "eval_count": osl,
        "eval_duration": latency.saturating_sub(prefill).as_nanos() as u64,
    })
}

/// Non-streaming `POST /api/chat` (`"stream": false`): one buffered response
/// object with the full generated text.
async fn ollama_chat_complete(
    state: Arc<AppState>,
    endpoint: &str,
    model: String,
    isl: usize,
    output_ids: Vec<u32>,
    latency_sim: LatencySimulator,
) -> Response {
    let start = Instant::now();
    let labeled = state.recorder.labeled(endpoint, &model);
    state.recorder.record_request_start(endpoint, &model);
    state.recorder.record_llm_inflight_start(&model);
    let mut first_emit = None;
    let mut content = String::new();
    for index in 0..output_ids.len() {
        let emitted_at = latency_sim.wait_for_index(index).await;
        if first_emit.is_none() {
            state
                .recorder
                .record_ttft_fast(&labeled, emitted_at.duration_since(start).as_secs_f64());
            first_emit = Some(emitted_at);
        }
        let _ = write!(content, " tok{index}");
    }
    let latency = start.elapsed();
    let prefill = first_emit.map_or(Duration::ZERO, |time| time.duration_since(start));
    let body = ollama_chat_final_object(&model, isl, output_ids.len(), latency, prefill, content);
    let response_bytes = serde_json::to_vec(&body).map(|b| b.len()).unwrap_or(0) as u64;
    state
        .recorder
        .record_request_bytes(endpoint, isl as u64, response_bytes);
    state.recorder.record_llm_success(
        endpoint,
        &model,
        latency.as_secs_f64(),
        &token_native_usage(isl, output_ids.len()),
        &LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        },
    );
    state.recorder.record_llm_inflight_end(&model);
    state.recorder.record_request_end(endpoint);
    Json(body).into_response()
}

/// Emit one NDJSON line per generated token, then a final `done: true` line,
/// same lifecycle as `ollama_generate_stream` with `message.content`
/// substituted for `response`.
fn ollama_chat_stream(
    state: Arc<AppState>,
    endpoint: String,
    model: String,
    isl: usize,
    output_ids: Vec<u32>,
    latency_sim: LatencySimulator,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    async_stream::stream! {
        let start = Instant::now();
        let labeled = state.recorder.labeled(&endpoint, &model);
        state.recorder.record_streaming_start(&labeled);
        state.recorder.record_request_start(&endpoint, &model);
        state.recorder.record_llm_inflight_start(&model);
        let midstream_error = state.inject_midstream();
        let emit = if midstream_error {
            output_ids.len().min(MIDSTREAM_TOKENS_BEFORE_ERROR)
        } else {
            output_ids.len()
        };
        let mut first_emit = None;
        let mut last_emit = None;
        let mut response_bytes = 0_u64;
        for index in 0..emit {
            let emitted_at = latency_sim.wait_for_index(index).await;
            if let Some(last) = last_emit {
                state.recorder.record_itl_fast(&labeled, emitted_at.duration_since(last).as_secs_f64());
            } else {
                state.recorder.record_ttft_fast(&labeled, emitted_at.duration_since(start).as_secs_f64());
                first_emit = Some(emitted_at);
            }
            last_emit = Some(emitted_at);
            state.recorder.record_streamed_token_fast(&labeled);
            let token_text = format!(" tok{index}");
            let line = ndjson_line(&json!({
                "model": model,
                "message": {"role": "assistant", "content": token_text},
                "done": false,
            }));
            response_bytes = response_bytes.saturating_add(line.len() as u64);
            yield Ok::<Bytes, Infallible>(line);
        }
        if midstream_error {
            // Ollama writes a final JSON error line after the HTTP 200 head.
            let line = ndjson_line(&json!({"error": "mock midstream NDJSON error"}));
            response_bytes = response_bytes.saturating_add(line.len() as u64);
            yield Ok::<Bytes, Infallible>(line);
            state.recorder.record_request_bytes(&endpoint, isl as u64, response_bytes);
            state.recorder.record_error(&endpoint, "midstream_ndjson_error");
            state.recorder.record_llm_inflight_end(&model);
            state.recorder.record_request_end(&endpoint);
            return;
        }
        let latency = start.elapsed();
        let prefill = first_emit.map_or(Duration::ZERO, |time| time.duration_since(start));
        let final_line = ndjson_line(&ollama_chat_final_object(&model, isl, output_ids.len(), latency, prefill, String::new()));
        response_bytes = response_bytes.saturating_add(final_line.len() as u64);
        yield Ok::<Bytes, Infallible>(final_line);
        state.recorder.record_request_bytes(&endpoint, isl as u64, response_bytes);
        state.recorder.record_llm_success(&endpoint, &model, latency.as_secs_f64(), &token_native_usage(isl, output_ids.len()), &LLMLatencyInfo { e2e: latency, prefill, decode: latency.saturating_sub(prefill) });
        state.recorder.record_llm_inflight_end(&model);
        state.recorder.record_request_end(&endpoint);
    }
}

/// Serialize one NDJSON line: compact JSON plus a single trailing `\n`, no
/// `data: ` prefix, no `event:`/`id:` fields -- the Ollama wire shape, as
/// opposed to `sse_chunk`'s `data: {json}\n\n` framing.
fn ndjson_line(value: &Value) -> Bytes {
    let mut buf = crate::wire_json::to_vec(value);
    buf.push(b'\n');
    Bytes::from(buf)
}

/// Same response envelope as `sse_response` (status, cache-control, optional
/// ORCA load header) with `Content-Type: application/x-ndjson` in place of
/// `text/event-stream`.
fn ndjson_response<S>(body: S, orca_load_header: Option<&HeaderValue>) -> Response
where
    S: Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
{
    streaming_response(
        "application/x-ndjson",
        Body::from_stream(body),
        orca_load_header,
    )
}

/// Builds a `ChatCompletionRequest` from a SageMaker Runtime invocation body.
///
/// Accepts either an OpenAI-chat-shaped body (`messages` key present) or a
/// SageMaker JumpStart/DJL-shaped body (`inputs` key present, optional
/// `parameters`), detected by key presence. `endpoint_name` (the URL path
/// segment) always determines the target model, overriding any `model` field
/// in the body, matching real SageMaker Runtime semantics where the endpoint
/// name alone selects the deployed container.
fn sagemaker_request_to_chat(
    endpoint_name: &str,
    body: &Value,
    stream: bool,
) -> AppResult<ChatCompletionRequest> {
    if body.get("messages").is_some() {
        // The SageMaker wire body has no `model` field (`endpoint_name` alone
        // selects the target); seed a placeholder so it always deserializes,
        // then override it below regardless.
        let mut patched = body.clone();
        patched["model"] = Value::String(endpoint_name.to_string());
        let mut req: ChatCompletionRequest =
            serde_json::from_value(patched).map_err(|e| AppError {
                status: StatusCode::BAD_REQUEST,
                message: format!("invalid OpenAI-chat-shaped SageMaker request: {e}"),
                retry_after: None,
            })?;
        req.model = endpoint_name.to_string();
        req.stream = stream;
        Ok(req)
    } else if let Some(inputs) = body.get("inputs") {
        let content = match inputs {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let params = body.get("parameters");
        let max_tokens = params
            .and_then(|p| p.get("max_new_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let min_tokens = params
            .and_then(|p| p.get("min_new_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        Ok(ChatCompletionRequest {
            model: endpoint_name.to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                tool_calls: None,
                tool_call_id: None,
                content: Value::String(content),
            }],
            stream,
            stream_options: None,
            max_tokens,
            max_completion_tokens: None,
            ignore_eos: false,
            min_tokens,
            reasoning_effort: None,
            priority: None,
            mock_first_chunk_tokens: 1,
            return_token_ids: false,
            tools: None,
            nvext: None,
            return_spec_tokens_details: false,
        })
    } else {
        Err(AppError {
            status: StatusCode::BAD_REQUEST,
            message: "SageMaker request body must contain either a `messages` (OpenAI-chat) \
                      or `inputs` (JumpStart/DJL) key"
                .to_string(),
            retry_after: None,
        })
    }
}

/// One SageMaker-routed request body, dispatched by shape (the
/// SageMaker transport serves any endpoint type, so the mock accepts every
/// OpenAI body shape the chat/completions/embeddings endpoint types send).
#[derive(Debug)]
enum SageMakerRequest {
    /// OpenAI-chat-shaped (`messages`), including the JumpStart/DJL `inputs`
    /// projection.
    Chat(Box<ChatCompletionRequest>),
    /// OpenAI completions-shaped (`prompt`).
    Completion(Box<CompletionRequest>),
    /// OpenAI embeddings-shaped (`input`).
    Embedding(Box<CreateEmbeddingRequest>),
}

/// Classify the SageMaker wire body. `endpoint_name` (the URL path segment)
/// always determines the target model, overriding any `model` field in the
/// body, matching real SageMaker Runtime semantics where the endpoint name
/// alone selects the deployed container.
fn parse_sagemaker_request(
    endpoint_name: &str,
    body: &Value,
    stream: bool,
) -> AppResult<SageMakerRequest> {
    if body.get("messages").is_some() || body.get("inputs").is_some() {
        return sagemaker_request_to_chat(endpoint_name, body, stream)
            .map(|req| SageMakerRequest::Chat(Box::new(req)));
    }
    if body.get("prompt").is_some() {
        let mut patched = body.clone();
        patched["model"] = Value::String(endpoint_name.to_string());
        patched["stream"] = Value::Bool(stream);
        let req: CompletionRequest = serde_json::from_value(patched).map_err(|e| AppError {
            status: StatusCode::BAD_REQUEST,
            message: format!("invalid completions-shaped SageMaker request: {e}"),
            retry_after: None,
        })?;
        return Ok(SageMakerRequest::Completion(Box::new(req)));
    }
    if body.get("input").is_some() {
        let mut patched = body.clone();
        patched["model"] = Value::String(endpoint_name.to_string());
        let req: CreateEmbeddingRequest =
            serde_json::from_value(patched).map_err(|e| AppError {
                status: StatusCode::BAD_REQUEST,
                message: format!("invalid embeddings-shaped SageMaker request: {e}"),
                retry_after: None,
            })?;
        return Ok(SageMakerRequest::Embedding(Box::new(req)));
    }
    Err(AppError {
        status: StatusCode::BAD_REQUEST,
        message: "SageMaker request body must contain a `messages` (OpenAI-chat), `inputs` \
                  (JumpStart/DJL), `prompt` (OpenAI completions), or `input` (OpenAI \
                  embeddings) key"
            .to_string(),
        retry_after: None,
    })
}

/// AWS SageMaker Runtime `InvokeEndpoint`: `POST
/// /endpoints/{endpoint_name}/invocations`. Non-streaming; responds in the
/// shape the request body's endpoint type implies (chat for `messages`/
/// `inputs`, completions for `prompt`, embeddings for `input`).
pub async fn sagemaker_invoke(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(endpoint_name): axum::extract::Path<String>,
    MockJson(body): MockJson<Value>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    match parse_sagemaker_request(&endpoint_name, &body, false)? {
        SageMakerRequest::Chat(req) => sagemaker_invoke_chat(state, &req).await,
        SageMakerRequest::Completion(req) => sagemaker_invoke_completion(state, &req).await,
        SageMakerRequest::Embedding(req) => sagemaker_invoke_embedding(&state, &req).await,
    }
}

/// The chat-shaped `InvokeEndpoint` arm (the original mock behavior).
async fn sagemaker_invoke_chat(
    state: Arc<AppState>,
    req: &ChatCompletionRequest,
) -> AppResult<Response> {
    let endpoint = "/endpoints/{endpoint_name}/invocations";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Chat(req);
    let ctx = RequestCtx::build("chatcmpl", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &ctx.model);
    state.recorder.record_llm_inflight_start(&ctx.model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };
    let body = build_chat_response(&ctx);
    let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
    let resp_bytes = json_body.len() as u64;

    state
        .recorder
        .record_request_bytes(endpoint, ctx.prompt_bytes as u64, resp_bytes);
    state.recorder.record_llm_success(
        endpoint,
        &ctx.model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&ctx.model);
    state.recorder.record_request_end(endpoint);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json_body))
        .map_err(internal_error)
}

/// The completions-shaped `InvokeEndpoint` arm (mirrors `text_completions`).
async fn sagemaker_invoke_completion(
    state: Arc<AppState>,
    req: &CompletionRequest,
) -> AppResult<Response> {
    let endpoint = "/endpoints/{endpoint_name}/invocations";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let req_gen = GenRequest::Completion(req);
    let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &ctx.model);
    state.recorder.record_llm_inflight_start(&ctx.model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };
    let body = build_completion_response(&ctx);
    let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
    state
        .recorder
        .record_request_bytes(endpoint, ctx.prompt_bytes as u64, json_body.len() as u64);
    state.recorder.record_llm_success(
        endpoint,
        &ctx.model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&ctx.model);
    state.recorder.record_request_end(endpoint);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json_body))
        .map_err(internal_error)
}

/// The embeddings-shaped `InvokeEndpoint` arm (mirrors `embeddings`).
async fn sagemaker_invoke_embedding(
    state: &Arc<AppState>,
    req: &CreateEmbeddingRequest,
) -> AppResult<Response> {
    let endpoint = "/endpoints/{endpoint_name}/invocations";
    let start = Instant::now();
    let req_gen = GenRequest::Embedding(req);
    let ctx = RequestCtx::build("emb", &req_gen, endpoint, start, state);
    let inputs = embedding_inputs(req);
    let vectors = embedding_vectors(state, endpoint, &req.model, &inputs, 768, &ctx, start).await;
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    let body = json!({
        "object": "list",
        "model": req.model,
        "data": data,
        "usage": ctx.usage,
    });

    let buf = serde_json::to_vec(&body).map_err(internal_error)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(buf))
        .map_err(internal_error)
}

/// Re-frames a `chat_stream` SSE byte stream (`data: <json>\n\n` frames,
/// terminated by `data: [DONE]\n\n`) as AWS eventstream binary frames, one
/// `PayloadPart` message per SSE `data:` line. The `[DONE]` sentinel is
/// dropped: AWS SageMaker eventstream responses have no terminal sentinel,
/// they end at HTTP body EOF.
///
/// The `data: ` prefix is stripped rather than preserved: the AWS
/// `PayloadPart.Bytes` member carries the raw inner chat-completion-chunk JSON
/// directly, not the SSE-framed `data: {...}` line, so clients (boto3-based
/// benchmarkers, AIPerf's SageMaker transport) parse bare JSON out of each
/// PayloadPart.
fn sse_to_eventstream<S>(sse: S) -> impl Stream<Item = Result<Bytes, EventStreamEncodeError>>
where
    S: Stream<Item = Result<Bytes, Infallible>>,
{
    async_stream::stream! {
        futures::pin_mut!(sse);
        while let Some(chunk) = futures::StreamExt::next(&mut sse).await {
            let Ok(chunk) = chunk;
            for piece in chunk.split(|&b| b == b'\n') {
                let Some(rest) = piece.strip_prefix(b"data: ") else { continue };
                if rest.is_empty() || rest == b"[DONE]" {
                    continue;
                }
                // The AWS `PayloadPart.Bytes` member carries the raw inner
                // chat-completion-chunk JSON directly (see
                // `EventStreamMessage::payload_part`) — not the SSE-framed
                // `data: {...}\n` line. The payload IS newline-terminated:
                // the reader buffers across frames and splits on `\n`
                // (SageMaker's wire lines), so an unterminated payload would
                // concatenate with the next frame's.
                let mut line = rest.to_vec();
                line.push(b'\n');
                match EventStreamMessage::payload_part(Bytes::from(line)).encode() {
                    Ok(frame) => yield Ok(frame),
                    Err(error) => {
                        yield Err(error);
                        return;
                    }
                }
            }
        }
    }
}

fn eventstream_response<S, E>(body: S) -> Response
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Into<axum::BoxError> + 'static,
{
    streaming_response(
        "application/vnd.amazon.eventstream",
        Body::from_stream(body),
        None,
    )
}

/// AWS SageMaker Runtime `InvokeEndpointWithResponseStream`: `POST
/// /endpoints/{endpoint_name}/invocations-response-stream`. Streams the same
/// OpenAI chat-completion-chunk payloads `chat_stream` produces, each wrapped
/// as a `PayloadPart` AWS eventstream binary frame.
pub async fn sagemaker_invoke_stream(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(endpoint_name): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
    MockJson(body): MockJson<Value>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/endpoints/{endpoint_name}/invocations-response-stream";
    let start = Instant::now();
    // Beyond-oracle test tooling: `?mock-fault=exception` serves one payload
    // frame (a partial line, no trailing newline) and then a
    // `ModelStreamError` exception frame, the shape SageMaker Runtime uses to
    // fail a stream mid-flight.
    if query.get("mock-fault").map(String::as_str) == Some("exception") {
        let frames = vec![
            EventStreamMessage::payload_part(Bytes::from_static(
                br#"{"choices":[{"delta":{"content":"partial"}"#,
            ))
            .encode(),
            EventStreamMessage::exception("ModelStreamError", "model stream failed").encode(),
        ];
        return Ok(eventstream_response(futures::stream::iter(frames)));
    }
    match parse_sagemaker_request(&endpoint_name, &body, true)? {
        SageMakerRequest::Chat(req) => {
            state.recorder.init_model_config(&req.model);
            let req_gen = GenRequest::Chat(&req);
            let ctx = RequestCtx::build("chatcmpl", &req_gen, endpoint, start, &state);
            state
                .recorder
                .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
            let include_usage = req.include_usage();
            let midstream_error = state.inject_midstream().then_some(MidstreamError::Named);
            let sse = chat_stream(
                state.clone(),
                ctx,
                endpoint.to_string(),
                include_usage,
                midstream_error,
            );
            Ok(eventstream_response(sse_to_eventstream(sse)))
        }
        SageMakerRequest::Completion(req) => {
            state.recorder.init_model_config(&req.model);
            let req_gen = GenRequest::Completion(&req);
            let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, &state);
            state
                .recorder
                .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
            let include_usage = req.include_usage();
            let sse = text_stream(state.clone(), ctx, endpoint.to_string(), include_usage);
            Ok(eventstream_response(sse_to_eventstream(sse)))
        }
        SageMakerRequest::Embedding(_) => Err(AppError {
            status: StatusCode::BAD_REQUEST,
            message: "the embeddings endpoint does not stream; \
                      invocations-response-stream serves only chat and completions shapes"
                .to_string(),
            retry_after: None,
        }),
    }
}

/// Beyond-oracle test tooling (no oracle counterpart): a canned AWS
/// eventstream response for the wire-level reader coverage, without the chat
/// machinery in front. The default stream is three `PayloadPart` frames each
/// carrying one newline-terminated bare JSON line — the reader line-splits
/// across frames, so an unterminated payload would concatenate with the next
/// frame's. `x-mock-fault: exception` (or `?mock-fault=exception`) emits one
/// newline-UNTERMINATED payload frame (a genuine partial line), then a
/// `ModelStreamError` exception frame, then EOF — the shape SageMaker
/// Runtime uses to fail a stream mid-flight; the reader reports the buffered
/// fragment in the error's partial-line suffix.
pub async fn mock_eventstream(
    headers: header::HeaderMap,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let fault = (headers
        .get("x-mock-fault")
        .and_then(|value| value.to_str().ok())
        == Some("exception"))
        || query.get("mock-fault").map(String::as_str) == Some("exception");
    let frames = if fault {
        vec![
            EventStreamMessage::payload_part(Bytes::from_static(br#"{"line":0}"#)).encode(),
            EventStreamMessage::exception("ModelStreamError", "model stream failed").encode(),
        ]
    } else {
        [
            br#"{"line":0}"#.as_slice(),
            br#"{"line":1}"#,
            br#"{"line":2}"#,
        ]
        .into_iter()
        .map(|line| {
            let mut payload = line.to_vec();
            payload.push(b'\n');
            EventStreamMessage::payload_part(Bytes::from(payload)).encode()
        })
        .collect()
    };
    eventstream_response(futures::stream::iter(frames))
}

/// Projects a Responses request onto the shared token and latency machinery.
fn responses_as_chat(req: &ResponsesRequest) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: req.model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(req.prompt_text()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: req.max_output_tokens,
        max_completion_tokens: None,
        ignore_eos: req.ignore_eos,
        min_tokens: req.min_tokens,
        reasoning_effort: req.reasoning_effort.clone(),
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    }
}

/// The existing echo script's stage, read from Responses function outputs.
fn responses_echo_script_stage(req: &ResponsesRequest) -> usize {
    let has_result = |id: &str| {
        req.input.as_array().is_some_and(|items| {
            items.iter().any(|item| {
                item.get("type").and_then(Value::as_str) == Some("function_call_output")
                    && item.get("call_id").and_then(Value::as_str) == Some(id)
            })
        })
    };
    if !has_result("call_mock_echo_1") {
        0
    } else if !has_result("call_mock_echo_2") {
        1
    } else {
        2
    }
}

/// OpenAI Responses API. Recovers the prompt from `input`/`instructions`, runs it
/// through the shared token/latency model, and emits the Responses wire shape the
/// runner consumes: non-streaming `{object:"response", status:"completed",
/// output:[{type:"message", content:[{type:"output_text", text}]}], usage}` or the streaming
/// `response.created` / `response.output_text.delta` / `response.completed`
/// event sequence.
pub async fn responses(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<ResponsesRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/responses";
    let start = Instant::now();
    state.recorder.init_model_config(&req.model);
    let mock_chat = responses_as_chat(&req);
    // Record the original ResponsesRequest (the oracle encodes
    // `prompt_text` directly; the chat mapping would inflate ISL with chat
    // template markers and mis-tag the OSL field). One id is shared by the
    // record and the served response (oracle make_ctx mints it once).
    let responses_prompt = req.prompt_text();
    let request_id = make_request_id("resp");
    record_request_override(
        &state,
        endpoint,
        &request_id,
        &req.model,
        crate::request::recorder::PreparedRecording::encode(
            state.request_recorder.as_deref(),
            &[responses_prompt.as_str()],
            "tokenizer_call",
            Some(req.stream),
            crate::request::recorder::OslFingerprint {
                max_completion_tokens: req.max_output_tokens.map(|v| v as u64),
                min_tokens: req.min_tokens.map(|v| v as u64),
                ignore_eos: Some(req.ignore_eos),
                reasoning_effort: req.reasoning_effort.as_ref().map(|e| {
                    serde_json::to_string(e)
                        .unwrap_or_default()
                        .trim_matches('"')
                        .to_string()
                }),
                ..Default::default()
            },
        ),
    );
    let req_gen = GenRequest::Chat(&mock_chat);
    let mut ctx = RequestCtx::build("resp", &req_gen, endpoint, start, &state);
    ctx.request_id = request_id;
    if req.stream && state.config.chat_echo_script {
        let (id, name, arguments) = chat_echo_script_call(responses_echo_script_stage(&req));
        ctx.usage.tool_use_prompt_token_count =
            Some(crate::tokens::tokenize(&format!("{name}{arguments}")).len());
        ctx.tool_call = Some(ToolCallSpec {
            id,
            name: name.to_owned(),
            arguments,
        });
    }

    if req.stream {
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        let orca_load_header = ctx.orca_load_header.clone();
        Ok(sse_response(
            responses_stream(state, ctx, endpoint.to_string()),
            orca_load_header.as_ref(),
        ))
    } else {
        state.recorder.record_request_start(endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
        let latency = start.elapsed();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        let body = build_responses_response(&ctx);
        let json_body = serde_json::to_vec(&body).map_err(internal_error)?;
        state.recorder.record_request_bytes(
            endpoint,
            ctx.prompt_bytes as u64,
            json_body.len() as u64,
        );
        state.recorder.record_llm_success(
            endpoint,
            &ctx.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(endpoint);

        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(value) = ctx.orca_load_header.clone() {
            builder = builder.header(ORCA_LOAD_HEADER, value);
        }
        builder.body(Body::from(json_body)).map_err(internal_error)
    }
}

/// Responses uses `input_tokens` and `output_tokens` for prompt and completion.
fn responses_usage(ctx: &RequestCtx) -> Value {
    json!({
        "input_tokens": ctx.usage.prompt_tokens,
        "output_tokens": ctx.usage.completion_tokens,
        "total_tokens": ctx.usage.total_tokens,
    })
}

fn build_responses_response(ctx: &RequestCtx) -> Value {
    let mut output = Vec::new();
    if let Some(reasoning) = ctx.tokenized.reasoning_content() {
        // vLLM reasoning-model wire shape (gpt-oss, qwen — the set
        // `is_reasoning_model` gates on): the reasoning item carries
        // `content[]` `reasoning_text` parts with an empty `summary`
        // (ai-dynamo/aiperf#1477).
        output.push(json!({
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": reasoning}],
        }));
    }
    output.push(json!({
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": ctx.tokenized.content()}],
    }));
    json!({
        "id": ctx.request_id,
        "object": "response",
        "status": "completed",
        "created_at": created_secs(),
        "model": ctx.model,
        "output": output,
        "usage": responses_usage(ctx),
    })
}

/// Stream the Responses event sequence with the shared per-token pacing so TTFT /
/// ITL reproduce the tuned mock. Visible text uses `response.output_text.delta`;
/// reasoning models also stream the same reasoning tokens retained by the
/// non-streaming fixture. The terminal `response.completed` carries usage.
fn responses_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    endpoint: String,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let labeled = state.recorder.labeled(&endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);

        let created = created_secs();
        yield Ok::<Bytes, Infallible>(sse_event("response.created", &json!({
            "type": "response.created",
            "response": {
                "id": ctx.request_id,
                "object": "response",
                "status": "in_progress",
                "created_at": created,
                "model": ctx.model,
            },
        })));

        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;
        let mut index = 0usize;
        let count = ctx.tokenized.reasoning_content_tokens.len() + ctx.tokenized.tokens.len();
        let is_fast = ctx.latency_sim.is_fast();
        if is_fast && count > 0 {
            state.recorder.record_zero_ttft_and_itls(&labeled, count - 1);
            state.recorder.record_streamed_tokens_fast(&labeled, count as u64);
        }

        if let Some(reasoning) = ctx.tokenized.reasoning_content() {
            yield Ok::<Bytes, Infallible>(sse_event("response.output_item.added", &json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "reasoning-0", "type": "reasoning", "summary": []},
            })));
            for delta in &ctx.tokenized.reasoning_content_tokens {
                if !is_fast {
                    let emit_at = ctx.latency_sim.wait_for_index(index).await;
                    if first_emit.is_none() {
                        first_emit = Some(emit_at);
                        state.recorder.record_ttft_fast(
                            &labeled,
                            emit_at.duration_since(ctx.start).as_secs_f64(),
                        );
                    } else if let Some(last) = last_emit {
                        state.recorder.record_itl_fast(
                            &labeled,
                            emit_at.duration_since(last).as_secs_f64(),
                        );
                    }
                    last_emit = Some(emit_at);
                    index += 1;
                    state.recorder.record_streamed_token_fast(&labeled);
                }
                yield Ok::<Bytes, Infallible>(sse_event("response.reasoning_text.delta", &json!({
                    "type": "response.reasoning_text.delta",
                    "item_id": "reasoning-0",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta,
                })));
            }
            yield Ok::<Bytes, Infallible>(sse_event("response.reasoning_text.done", &json!({
                "type": "response.reasoning_text.done",
                "item_id": "reasoning-0",
                "output_index": 0,
                "content_index": 0,
                "text": reasoning,
            })));
            yield Ok::<Bytes, Infallible>(sse_event("response.output_item.done", &json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"id": "reasoning-0", "type": "reasoning", "summary": []},
            })));
        }

        if is_fast {
            for token in &ctx.tokenized.tokens {
                yield Ok::<Bytes, Infallible>(responses_text_delta_frame(token));
            }
        } else {
            for token in &ctx.tokenized.tokens {
                let emit_at = ctx.latency_sim.wait_for_index(index).await;
                if first_emit.is_none() {
                    first_emit = Some(emit_at);
                    state.recorder.record_ttft_fast(
                        &labeled,
                        emit_at.duration_since(ctx.start).as_secs_f64(),
                    );
                } else if let Some(last) = last_emit {
                    state.recorder.record_itl_fast(
                        &labeled,
                        emit_at.duration_since(last).as_secs_f64(),
                    );
                }
                last_emit = Some(emit_at);
                index += 1;
                state.recorder.record_streamed_token_fast(&labeled);
                yield Ok::<Bytes, Infallible>(responses_text_delta_frame(token));
            }
        }

        if let Some(tool) = &ctx.tool_call {
            let output_index = if ctx.tokenized.reasoning_content_tokens.is_empty() {
                1
            } else {
                2
            };
            yield Ok::<Bytes, Infallible>(sse_event("response.output_item.added", &json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {
                    "id": "tool-call-0",
                    "type": "function_call",
                    "call_id": tool.id.as_str(),
                    "name": tool.name.as_str(),
                    "arguments": "",
                },
            })));
            yield Ok::<Bytes, Infallible>(sse_event("response.function_call_arguments.delta", &json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "tool-call-0",
                "output_index": output_index,
                "delta": tool.arguments.as_str(),
            })));
            yield Ok::<Bytes, Infallible>(sse_event("response.function_call_arguments.done", &json!({
                "type": "response.function_call_arguments.done",
                "item_id": "tool-call-0",
                "output_index": output_index,
                "name": tool.name.as_str(),
                "arguments": tool.arguments.as_str(),
            })));
            yield Ok::<Bytes, Infallible>(sse_event("response.output_item.done", &json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": {
                    "id": "tool-call-0",
                    "type": "function_call",
                    "call_id": tool.id.as_str(),
                    "name": tool.name.as_str(),
                    "arguments": tool.arguments.as_str(),
                },
            })));
        }

        yield Ok::<Bytes, Infallible>(sse_event("response.completed", &json!({
            "type": "response.completed",
            "response": {
                "id": ctx.request_id,
                "object": "response",
                "status": "completed",
                "model": ctx.model,
                "usage": responses_usage(&ctx),
            },
        })));

        let latency = ctx.start.elapsed();
        let prefill = first_emit
            .map(|at| at.duration_since(ctx.start))
            .unwrap_or(std::time::Duration::ZERO);
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            &endpoint,
            &ctx.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(&endpoint);
    }
}

pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<CreateEmbeddingRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/embeddings";
    let start = Instant::now();
    let req_gen = GenRequest::Embedding(&req);
    let ctx = RequestCtx::build("emb", &req_gen, endpoint, start, &state);
    let inputs = embedding_inputs(&req);
    let vectors = embedding_vectors(&state, endpoint, &req.model, &inputs, 768, &ctx, start).await;
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    let body = json!({
        "object": "list",
        "model": req.model,
        "data": data,
        "usage": ctx.usage,
    });

    let buf = serde_json::to_vec(&body).map_err(internal_error)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(buf))
        .map_err(internal_error)
}

const MAX_EMBEDDING_INPUTS: usize = 1024;

/// Largest `n` an image endpoint renders in one response.
///
/// The count comes straight off the wire and drives both the response body and
/// the `Vec` sized to hold it, so an unclamped `n` is an allocation lever
/// (`n = u32::MAX` reserves many GiB). The real APIs cap this far lower; this
/// ceiling is generous enough for any benchmark request the mock serves.
const MAX_IMAGES: u32 = 1024;

fn invalid_image_count() -> AppError {
    AppError {
        status: StatusCode::BAD_REQUEST,
        message: format!("`n` must be between 0 and {MAX_IMAGES}"),
        retry_after: None,
    }
}

/// A non-numeric `n` is a different client error from a numeric one above the
/// ceiling; saying "must be between 0 and 1024" about `not-a-count` misleads.
fn invalid_image_count_syntax() -> AppError {
    AppError {
        status: StatusCode::BAD_REQUEST,
        message: "`n` must be an integer".into(),
        retry_after: None,
    }
}

/// Reject an image count above [`MAX_IMAGES`] before it sizes any allocation.
fn reject_too_many_images(n: u32) -> AppResult<()> {
    if n > MAX_IMAGES {
        return Err(invalid_image_count());
    }
    Ok(())
}

#[cfg(test)]
mod image_count_limit_tests {
    use super::*;

    #[test]
    fn image_count_limit_rejects_only_counts_above_the_maximum() {
        assert!(reject_too_many_images(0).is_ok());
        assert!(reject_too_many_images(MAX_IMAGES).is_ok());
        let error = reject_too_many_images(MAX_IMAGES + 1).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(reject_too_many_images(u32::MAX).is_err());
    }

    /// A non-numeric `n` gets a syntax message, not the range message: the
    /// range text is about a number the client did not send.
    #[test]
    fn non_numeric_image_count_has_its_own_message() {
        let error = invalid_image_count_syntax();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert_eq!(error.message, "`n` must be an integer");
        assert_ne!(error.message, invalid_image_count().message);
    }
}

fn has_too_many_embedding_inputs(input_count: usize) -> bool {
    input_count > MAX_EMBEDDING_INPUTS
}

#[cfg(test)]
mod embedding_input_limit_tests {
    use super::*;

    #[test]
    fn embedding_input_limit_rejects_only_batches_above_the_maximum() {
        assert!(!has_too_many_embedding_inputs(MAX_EMBEDDING_INPUTS));
        assert!(has_too_many_embedding_inputs(MAX_EMBEDDING_INPUTS + 1));
    }
}

async fn embedding_vectors(
    state: &AppState,
    endpoint: &str,
    model: &str,
    inputs: &[String],
    dimensions: usize,
    ctx: &RequestCtx,
    start: Instant,
) -> Vec<Vec<f64>> {
    state.recorder.record_request_start(endpoint, model);
    wait_for_processing(
        state.config.embedding_base_latency,
        state.config.embedding_per_input_latency,
        inputs.len(),
    )
    .await;

    let vectors = inputs
        .iter()
        .map(|text| generate_embedding(text, dimensions))
        .collect();
    state.recorder.record_embedding_success(
        endpoint,
        model,
        ctx.usage.prompt_tokens,
        inputs.len(),
        start.elapsed().as_secs_f64(),
    );
    state.recorder.record_request_end(endpoint);
    vectors
}

/// Ollama native Embed API: `POST /api/embed`.
pub async fn ollama_embed(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<OllamaEmbedRequest>,
) -> AppResult<Response> {
    if let Some(error) = maybe_inject_error(&state) {
        return Err(error);
    }
    let endpoint = "/api/embed";
    let start = Instant::now();
    if has_too_many_embedding_inputs(req.input_count()) {
        return Err(AppError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!(
                "Ollama embedding input supports at most {MAX_EMBEDDING_INPUTS} items"
            ),
            retry_after: None,
        });
    }
    let inputs = req.inputs();
    let req_gen = GenRequest::OllamaEmbed(&req);
    let ctx = RequestCtx::build("oemb", &req_gen, endpoint, start, &state);
    let dimensions = req
        .dimensions
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .map(|value| value.min(768))
        .unwrap_or(768);
    let embeddings = embedding_vectors(
        &state, endpoint, &req.model, &inputs, dimensions, &ctx, start,
    )
    .await;
    let body = json!({
        "model": req.model,
        "embeddings": embeddings,
    });
    let buf = serde_json::to_vec(&body).map_err(internal_error)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(buf))
        .map_err(internal_error)
}

/// Ollama legacy native Embeddings API: `POST /api/embeddings`.
pub async fn ollama_embeddings(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<OllamaEmbeddingsRequest>,
) -> AppResult<Response> {
    if let Some(error) = maybe_inject_error(&state) {
        return Err(error);
    }
    let endpoint = "/api/embeddings";
    let start = Instant::now();
    let req_gen = GenRequest::OllamaEmbeddings(&req);
    let ctx = RequestCtx::build("oemb", &req_gen, endpoint, start, &state);
    let inputs = if req.prompt.is_empty() {
        Vec::new()
    } else {
        vec![req.prompt.clone()]
    };
    let embedding = embedding_vectors(&state, endpoint, &req.model, &inputs, 768, &ctx, start)
        .await
        .into_iter()
        .next()
        .unwrap_or_default();
    let body = json!({ "embedding": embedding });
    let buf = serde_json::to_vec(&body).map_err(internal_error)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(buf))
        .map_err(internal_error)
}

/// Chat-shaped embeddings: `POST /v1/chat/embeddings`.
///
/// Accepts a messages-array body (same shape the `chat_embeddings` endpoint
/// dialect produces) and embeds extracted text content from each message.
pub async fn chat_embeddings(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<crate::models::ChatEmbeddingRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/chat/embeddings";
    let start = Instant::now();
    let inputs = req.text_inputs();
    let req_gen = GenRequest::ChatEmbedding(&req);
    let ctx = RequestCtx::build("cemb", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &req.model);
    wait_for_processing(
        state.config.embedding_base_latency,
        state.config.embedding_per_input_latency,
        inputs.len(),
    )
    .await;

    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, text)| {
            json!({
                "object": "embedding",
                "index": i,
                "embedding": generate_embedding(text, 768),
            })
        })
        .collect();
    let body = json!({
        "object": "list",
        "model": req.model,
        "data": data,
        "usage": ctx.usage,
    });

    state.recorder.record_embedding_success(
        endpoint,
        &req.model,
        ctx.usage.prompt_tokens,
        inputs.len(),
        start.elapsed().as_secs_f64(),
    );
    state.recorder.record_request_end(endpoint);

    let buf = serde_json::to_vec(&body).map_err(internal_error)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(buf))
        .map_err(internal_error)
}

/// The blake2s digest of `text` as the pin's full big-endian integer, split
/// into CPython's little-endian 32-bit seed words (least significant word
/// first — `_randommodule.c` `random_seed`). The whole
/// digest is used, not its first 8 bytes.
fn full_digest_seed_words(text: &str) -> [u32; 8] {
    let mut hasher = Blake2s256::new();
    hasher.update(text.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    // Least significant word first: the digest's last 4-byte group is word 0.
    let (groups, _) = digest.as_chunks::<4>();
    let mut words = [0u32; 8];
    for (word, group) in words.iter_mut().zip(groups.iter().rev()) {
        *word = u32::from_be_bytes(*group);
    }
    words
}

/// Deterministic embedding from text, matching the pin: blake2s of the
/// text read as ONE big-endian integer seeds `random.Random(int)`, then
/// `rng.random() - 0.5` per component. The pin's stream is reproduced
/// byte-exactly on the opt-in `AIPERF_RNG_BACKEND=python` path
/// (`PythonMt19937::from_key_words`); the default-native stream is seeded
/// from the same full digest (folded into the generator's u64 seed — no
/// first-8-bytes truncation) and differs by design.
pub fn generate_embedding(text: &str, dim: usize) -> Vec<f64> {
    let words = full_digest_seed_words(text);
    match aiperf_core::rng::configured_runtime_rng_backend() {
        aiperf_core::rng::RuntimeRngBackend::Python => {
            let mut rng = aiperf_core::rng::PythonMt19937::from_key_words(&words);
            (0..dim).map(|_| rng.random() - 0.5).collect()
        }
        aiperf_core::rng::RuntimeRngBackend::Rust => {
            let seed = words.iter().fold(0xcbf2_9ce4_8422_2325_u64, |acc, word| {
                (acc ^ u64::from(*word)).wrapping_mul(0x0000_0100_0000_01b3)
            });
            let mut rng = RustRandomGenerator::from_seed(Some(seed));
            (0..dim).map(|_| rng.random() - 0.5).collect()
        }
    }
}

/// The pin's `_compute_mock_score`: the full blake2s
/// digest of `query|passage` read as one big-endian integer, mod 1000, over
/// 1000.0 — folded here without truncation, so the value is byte-exact on
/// every backend.
pub(crate) fn compute_mock_score(query: &str, passage: &str) -> f64 {
    let mut hasher = Blake2s256::new();
    hasher.update(query.as_bytes());
    hasher.update(b"|");
    hasher.update(passage.as_bytes());
    let digest = hasher.finalize();
    let mut acc: u64 = 0;
    for chunk in digest.as_chunks::<4>().0 {
        let word = u32::from_be_bytes(*chunk);
        acc = (acc * 4_294_967_296 + u64::from(word)) % 1000;
    }
    acc as f64 / 1000.0
}

fn ranked_scores(query: &str, passages: &[&str]) -> Vec<(usize, f64)> {
    let mut scores: Vec<(usize, f64)> = passages
        .iter()
        .enumerate()
        .map(|(i, p)| (i, compute_mock_score(query, p)))
        .collect();
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

async fn handle_ranking_common(
    state: Arc<AppState>,
    endpoint: &str,
    model: &str,
    query: &str,
    passages: Vec<&str>,
    prompt_tokens: usize,
) -> (String, Vec<(usize, f64)>, Duration) {
    let start = Instant::now();
    state.recorder.record_request_start(endpoint, model);
    let scores = ranked_scores(query, &passages);
    // One id for the record and the served response (the
    // oracle mints a single `rank-…` id per request).
    let request_id = make_request_id("rank");
    // The oracle records ranking prompts (query + passages, no
    // special tokens) from all three ranking routes.
    record_request_override(
        &state,
        endpoint,
        &request_id,
        model,
        crate::request::recorder::PreparedRecording::encode(
            state.request_recorder.as_deref(),
            &ranking_prompt_texts(query, &passages),
            "encode_without_special_tokens",
            None,
            Default::default(),
        ),
    );
    wait_for_processing(
        state.config.ranking_base_latency,
        state.config.ranking_per_passage_latency,
        passages.len(),
    )
    .await;
    state.recorder.record_ranking_success(
        endpoint,
        model,
        prompt_tokens,
        passages.len(),
        start.elapsed().as_secs_f64(),
    );
    state.recorder.record_request_end(endpoint);
    (request_id, scores, start.elapsed())
}

pub async fn nim_ranking(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<RankingRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/ranking";
    let req_gen = GenRequest::Ranking(&req);
    let tokenized = tokenize_request(&req_gen);
    let passages: Vec<&str> = req.passage_texts();
    let (req_id, scores, _) = handle_ranking_common(
        state.clone(),
        endpoint,
        &req.model,
        req.query_text(),
        passages,
        tokenized.prompt_token_count,
    )
    .await;
    let rankings: Vec<Value> = scores
        .into_iter()
        .map(|(i, s)| json!({"index": i, "relevance_score": s}))
        .collect();
    let usage = tokenized.usage();
    Ok(Json(json!({
        "id": req_id,
        "object": "rankings",
        "model": req.model,
        "rankings": rankings,
        "usage": usage,
    }))
    .into_response())
}

/// Shared `{ "results": [ { "index": i, "<score_key>": score }, ... ] }` rerank
/// envelope for the HF TEI (`/rerank`, `score`) and Cohere (`/v2/rerank`,
/// `relevance_score`) endpoints, which are byte-identical apart from the
/// per-result score key. Runs the common ranking pipeline
/// ([`handle_ranking_common`]) then projects the sorted scores into the envelope.
async fn rerank_results_response(
    state: Arc<AppState>,
    endpoint: &str,
    model: &str,
    query: &str,
    passages: Vec<&str>,
    prompt_tokens: usize,
    score_key: &str,
) -> Response {
    let (_, scores, _) =
        handle_ranking_common(state, endpoint, model, query, passages, prompt_tokens).await;
    let results: Vec<Value> = scores
        .into_iter()
        .map(|(i, s)| {
            let mut obj = serde_json::Map::new();
            obj.insert("index".to_string(), json!(i));
            obj.insert(score_key.to_string(), json!(s));
            Value::Object(obj)
        })
        .collect();
    Json(json!({ "results": results })).into_response()
}

pub async fn hf_tei_rerank(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<HFTEIRerankRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/rerank";
    let req_gen = GenRequest::HFTEIRerank(&req);
    let tokenized = tokenize_request(&req_gen);
    Ok(rerank_results_response(
        state.clone(),
        endpoint,
        &req.model,
        req.query_text(),
        req.passage_texts(),
        tokenized.prompt_token_count,
        "score",
    )
    .await)
}

pub async fn cohere_rerank(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<CohereRerankRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v2/rerank";
    let req_gen = GenRequest::CohereRerank(&req);
    let tokenized = tokenize_request(&req_gen);
    Ok(rerank_results_response(
        state.clone(),
        endpoint,
        &req.model,
        req.query_text(),
        req.passage_texts(),
        tokenized.prompt_token_count,
        "relevance_score",
    )
    .await)
}

const BOUNDING_BOX_CATEGORIES: &[&str] = &["title", "table", "figure", "text", "header", "footer"];

fn generate_bounding_boxes(url: &str) -> serde_json::Map<String, Value> {
    let mut hasher = Blake2s256::new();
    hasher.update(url.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = digest;
    let seed = u64::from_be_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
    let mut rng = RustRandomGenerator::from_seed(Some(seed));
    #[expect(
        clippy::expect_used,
        reason = "invariant: randint(1, 5) is a constant non-empty inclusive range"
    )]
    let num_boxes: i64 = rng.randint(1, 5).expect("1..=5 is a valid inclusive range");
    // Category -> boxes, in first-drawn order (the oracle's dict order).
    let mut grouped: Vec<(&'static str, Vec<Value>)> = Vec::new();
    for _ in 0..num_boxes {
        #[expect(
            clippy::expect_used,
            reason = "invariant: BOUNDING_BOX_CATEGORIES is a non-empty constant"
        )]
        let category = *rng
            .choice(BOUNDING_BOX_CATEGORIES)
            .expect("bounding-box categories are non-empty");
        let x_min: f64 = round_4(rng.uniform(0.0, 0.5));
        let y_min: f64 = round_4(rng.uniform(0.0, 0.5));
        let x_max: f64 = round_4(rng.uniform(x_min + 0.05, 1.0));
        let y_max: f64 = round_4(rng.uniform(y_min + 0.05, 1.0));
        let confidence: f64 = round_4(rng.uniform(0.7, 1.0));
        let box_json = json!({
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "confidence": confidence,
        });
        match grouped.iter_mut().find(|(name, _)| *name == category) {
            Some((_, boxes)) => boxes.push(box_json),
            None => grouped.push((category, vec![box_json])),
        }
    }
    grouped
        .into_iter()
        .map(|(name, boxes)| (name.to_string(), Value::Array(boxes)))
        .collect()
}

fn round_4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Only `http(s)` URLs are fetched; `data:` URIs and other schemes are inline
/// or unroutable and are left untouched.
fn is_fetchable_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// Pull fetchable `image_url`/`video_url` targets out of OpenAI-style
/// multimodal chat content. Each part may carry either a bare string URL or an
/// object with a `url` field (`{"type": "image_url", "image_url": {"url": ...}}`).
fn collect_content_urls(messages: &[Message]) -> Vec<String> {
    let mut urls = Vec::new();
    for msg in messages {
        let Some(parts) = msg.content.as_array() else {
            continue;
        };
        for part in parts {
            for key in ["image_url", "video_url"] {
                let Some(field) = part.get(key) else {
                    continue;
                };
                let url = match field {
                    Value::String(s) => Some(s.as_str()),
                    Value::Object(_) => field.get("url").and_then(Value::as_str),
                    _ => None,
                };
                if let Some(u) = url
                    && is_fetchable_url(u)
                {
                    urls.push(u.to_string());
                }
            }
        }
    }
    urls
}

/// GET a single URL and drain its body, returning the byte count. Every failure
/// mode (bad URL, connect/transfer error, timeout) is logged and reported as `0`
/// bytes so a fetch never fails the mock response.
async fn fetch_one(client: &ContentFetchClient, url: &str, timeout: Duration) -> u64 {
    // Client-authored media URLs can carry userinfo and signed queries. Format
    // only the shared redacted projection, including on parse failures where a
    // URL parser cannot be trusted to classify the credential spans.
    let redacted_url = aiperf_core::model::exchange::redact::redact_url(url);
    let uri = match url.parse::<Uri>() {
        Ok(u) => u,
        Err(e) => {
            let error = aiperf_core::model::exchange::redact::redact_diagnostic(e.to_string());
            tracing::warn!(url = %redacted_url, %error, "content url parse failed");
            return 0;
        }
    };
    let request = async {
        let req = Request::builder()
            .uri(uri)
            .body(Empty::<Bytes>::new())
            .map_err(Box::<dyn std::error::Error + Send + Sync>::from)?;
        let resp = client.request(req).await?;
        let status = resp.status();
        let bytes = resp.into_body().collect().await?.to_bytes().len() as u64;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((status, bytes))
    };
    match tokio::time::timeout(timeout, request).await {
        Ok(Ok((status, bytes))) => {
            tracing::debug!(url = %redacted_url, %status, bytes, "content fetch ok");
            bytes
        }
        Ok(Err(e)) => {
            let error = aiperf_core::model::exchange::redact::redact_diagnostic(e.to_string());
            tracing::warn!(url = %redacted_url, %error, "content fetch failed");
            0
        }
        Err(_) => {
            tracing::warn!(url = %redacted_url, ?timeout, "content fetch timed out");
            0
        }
    }
}

/// Fetch every URL concurrently to exercise the remote content server. No-op
/// (and no allocation cost beyond the empty slice) when fetching is disabled.
async fn fetch_content_urls(state: &Arc<AppState>, endpoint: &str, urls: &[String]) {
    let Some(client) = state.content_fetch_client.as_ref() else {
        return;
    };
    if urls.is_empty() {
        return;
    }
    let timeout = match state.config.content_fetch_duration() {
        Ok(timeout) => timeout,
        Err(error) => {
            tracing::warn!(%error, "invalid content-fetch timeout");
            return;
        }
    };
    let fetches = urls.iter().map(|url| fetch_one(client, url, timeout));
    let total: u64 = futures::future::join_all(fetches).await.into_iter().sum();
    if total > 0 {
        state.recorder.record_content_bytes_fetched(endpoint, total);
    }
}

pub async fn image_retrieval(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<ImageRetrievalRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/image/infer";
    let start = Instant::now();
    let num_images = req.input.len();
    state
        .recorder
        .record_request_start(endpoint, "image-retrieval");
    wait_for_processing(
        state.config.image_retrieval_base_latency,
        state.config.image_retrieval_per_image_latency,
        num_images,
    )
    .await;

    let mut total_size_mb = 0.0;
    let mut fetched_total: u64 = 0;
    let mut data = Vec::new();
    for (i, img) in req.input.iter().enumerate() {
        let bounding = generate_bounding_boxes(&img.url);
        data.push(json!({
            "index": i,
            "bounding_boxes": bounding,
        }));
        // With fetching enabled, size the transfer by the bytes actually
        // downloaded from the URL; otherwise fall back to the inline base64
        // string-length proxy.
        let size_bytes = match state.content_fetch_client.as_ref() {
            Some(client) if is_fetchable_url(&img.url) => {
                let timeout = state
                    .config
                    .content_fetch_duration()
                    .map_err(internal_error)?;
                let b = fetch_one(client, &img.url, timeout).await;
                fetched_total += b;
                b as f64
            }
            _ => img.url.len() as f64 / 1.37,
        };
        total_size_mb += size_bytes / (1024.0 * 1024.0);
    }
    if fetched_total > 0 {
        state
            .recorder
            .record_content_bytes_fetched(endpoint, fetched_total);
    }

    state.recorder.record_image_retrieval_success(
        endpoint,
        num_images,
        start.elapsed().as_secs_f64(),
    );
    state.recorder.record_request_end(endpoint);

    Ok(Json(json!({
        "data": data,
        "usage": { "images_size_mb": round_4(total_size_mb) },
    }))
    .into_response())
}

// KServe HTTP and gRPC share tensor names and behavior selection. HTTP text
// responses are non-streaming; KServe streaming is available over gRPC.

const KSERVE_V2_TEXT_INPUT: &str = "text_input";
const KSERVE_V2_QUERY: &str = "query";
const KSERVE_V2_QUERIES: &str = "queries";
const KSERVE_V2_PASSAGES: &str = "passages";
const KSERVE_V2_PROMPT: &str = "prompt";

/// All string values of the first v2 input tensor named `name`.
fn v2_tensor_texts(body: &Value, name: &str) -> Vec<String> {
    body.get("inputs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .find(|tensor| tensor.get("name").and_then(Value::as_str) == Some(name))
        .and_then(|tensor| tensor.get("data").and_then(Value::as_array))
        .map(|data| {
            data.iter()
                .map(|value| match value {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// First integer value of the v2 input tensor named `name` (e.g. `max_tokens`).
fn v2_tensor_first_int(body: &Value, name: &str) -> Option<i64> {
    body.get("inputs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .find(|tensor| tensor.get("name").and_then(Value::as_str) == Some(name))
        .and_then(|tensor| tensor.get("data").and_then(Value::as_array))
        .and_then(|data| data.first())
        .and_then(|value| value.as_i64().or_else(|| value.as_str()?.parse().ok()))
}

/// True when a v2 input tensor named `name` is present.
fn v2_has_input(body: &Value, name: &str) -> bool {
    body.get("inputs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .any(|tensor| tensor.get("name").and_then(Value::as_str) == Some(name))
}

/// The single KServe text output for a generated turn: reasoning tokens (if the
/// model is a reasoning model) folded in front of the output tokens. KServe text
/// has no separate reasoning channel, and a reasoning model with a small
/// `max_tokens` budget can spend it all on reasoning, leaving `content()` empty —
/// folding keeps `text_output` non-empty, matching `crate::grpc::generated_tokens`.
fn kserve_text_output(tokenized: &TokenizedText) -> String {
    let mut text = tokenized.reasoning_content_tokens.concat();
    text.push_str(&tokenized.content());
    text
}

/// One KServe v2 output tensor as JSON.
fn v2_output(name: &str, datatype: &str, shape: Vec<usize>, data: Vec<Value>) -> Value {
    json!({"name": name, "datatype": datatype, "shape": shape, "data": data})
}

/// Wrap output tensors into a KServe v2 `ModelInferResponse` JSON body.
fn v2_response(model: &str, id: &str, outputs: Vec<Value>) -> Value {
    json!({"model_name": model, "id": id, "outputs": outputs})
}

/// Resolve the effective behavior for an HTTP v2 infer request from the config
/// override, falling back to auto-detection on the input tensor names.
fn resolve_v2_behavior(state: &AppState, body: &Value) -> crate::grpc::GrpcBehavior {
    use crate::grpc::GrpcBehavior;
    match state.config.grpc_behavior {
        GrpcBehavior::Auto => {
            if v2_has_input(body, KSERVE_V2_PASSAGES) {
                GrpcBehavior::Rankings
            } else if v2_has_input(body, KSERVE_V2_PROMPT)
                && !v2_has_input(body, KSERVE_V2_TEXT_INPUT)
            {
                GrpcBehavior::Images
            } else {
                GrpcBehavior::Text
            }
        }
        forced => forced,
    }
}

/// KServe v2 Open Inference Protocol: `POST /v2/models/{model}/infer`.
pub async fn kserve_v2_infer(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(model): axum::extract::Path<String>,
    MockJson(body): MockJson<Value>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v2/models/{model}/infer";
    let start = Instant::now();
    let req_id = make_request_id("kserve");

    match resolve_v2_behavior(&state, &body) {
        crate::grpc::GrpcBehavior::Rankings => {
            let query = v2_tensor_texts(&body, KSERVE_V2_QUERY)
                .into_iter()
                .next()
                .or_else(|| v2_tensor_texts(&body, KSERVE_V2_QUERIES).into_iter().next())
                .unwrap_or_default();
            let passages = v2_tensor_texts(&body, KSERVE_V2_PASSAGES);
            state.recorder.record_request_start(endpoint, &model);
            let scores: Vec<Value> = passages
                .iter()
                .map(|p| json!(compute_mock_score(&query, p)))
                .collect();
            let outputs = vec![v2_output("scores", "FP32", vec![scores.len()], scores)];
            state
                .recorder
                .record_basic_success(endpoint, start.elapsed().as_secs_f64());
            state.recorder.record_request_end(endpoint);
            Ok(Json(v2_response(&model, &req_id, outputs)).into_response())
        }
        crate::grpc::GrpcBehavior::Images => {
            let prompt = v2_tensor_texts(&body, KSERVE_V2_PROMPT)
                .into_iter()
                .next()
                .unwrap_or_default();
            state.recorder.record_request_start(endpoint, &model);
            let b64 = mock_jpeg_b64(&prompt, 0);
            let outputs = vec![v2_output(
                "generated_image",
                "BYTES",
                vec![1],
                vec![Value::String(b64)],
            )];
            state
                .recorder
                .record_basic_success(endpoint, start.elapsed().as_secs_f64());
            state.recorder.record_request_end(endpoint);
            Ok(Json(v2_response(&model, &req_id, outputs)).into_response())
        }
        // Image tensors do not affect the generated `text_output`.
        crate::grpc::GrpcBehavior::Text | crate::grpc::GrpcBehavior::Auto => {
            let prompt = v2_tensor_texts(&body, KSERVE_V2_TEXT_INPUT)
                .into_iter()
                .next()
                .unwrap_or_default();
            let max_tokens = v2_tensor_first_int(&body, "max_tokens")
                .filter(|value| *value > 0)
                .map(|value| value as usize);
            let mock_chat = ChatCompletionRequest {
                model: model.clone(),
                messages: vec![Message {
                    role: "user".into(),
                    tool_calls: None,
                    tool_call_id: None,
                    content: Value::String(prompt),
                }],
                stream: false,
                stream_options: None,
                max_tokens,
                max_completion_tokens: None,
                ignore_eos: false,
                min_tokens: None,
                reasoning_effort: None,
                priority: None,
                mock_first_chunk_tokens: 1,
                return_token_ids: false,
                tools: None,
                nvext: None,
                return_spec_tokens_details: false,
            };
            let req_gen = GenRequest::Chat(&mock_chat);
            let ctx = RequestCtx::build("kserve", &req_gen, endpoint, start, &state);

            state.recorder.init_model_config(&model);
            state.recorder.record_request_start(endpoint, &model);
            state.recorder.record_llm_inflight_start(&model);
            let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
            let latency = start.elapsed();
            let info = LLMLatencyInfo {
                e2e: latency,
                prefill,
                decode: latency.saturating_sub(prefill),
            };
            let text = kserve_text_output(&ctx.tokenized);
            let outputs = vec![v2_output(
                "text_output",
                "BYTES",
                vec![1],
                vec![Value::String(text)],
            )];
            state.recorder.record_llm_success(
                endpoint,
                &model,
                latency.as_secs_f64(),
                &ctx.usage,
                &info,
            );
            state.recorder.record_llm_inflight_end(&model);
            state.recorder.record_request_end(endpoint);
            Ok(Json(v2_response(&model, &ctx.request_id, outputs)).into_response())
        }
    }
}

/// KServe v1 inference: `POST /v1/models/{model}:predict`. The path parameter
/// arrives as `{model}:predict`; the `:predict` verb suffix is stripped. Reads
/// `instances[].text` (or the first string field), generates text, and returns
/// `{"predictions": [{"output": "<text>"}]}`.
pub async fn kserve_v1_predict(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(model_verb): axum::extract::Path<String>,
    MockJson(body): MockJson<Value>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/models/{model}:predict";
    let start = Instant::now();
    let model = model_verb
        .strip_suffix(":predict")
        .unwrap_or(&model_verb)
        .to_string();

    let text = body
        .get("instances")
        .and_then(Value::as_array)
        .and_then(|instances| instances.first())
        .and_then(|instance| {
            instance
                .as_object()
                .and_then(|object| {
                    object
                        .get("text")
                        .or_else(|| object.values().find(|value| value.is_string()))
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .or_else(|| instance.as_str().map(ToString::to_string))
        })
        .unwrap_or_default();

    let mock_chat = ChatCompletionRequest {
        model: model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(text),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("kserve-v1", &req_gen, endpoint, start, &state);

    state.recorder.init_model_config(&model);
    state.recorder.record_request_start(endpoint, &model);
    state.recorder.record_llm_inflight_start(&model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };
    let output = kserve_text_output(&ctx.tokenized);
    state
        .recorder
        .record_llm_success(endpoint, &model, latency.as_secs_f64(), &ctx.usage, &info);
    state.recorder.record_llm_inflight_end(&model);
    state.recorder.record_request_end(endpoint);

    Ok(Json(json!({
        "predictions": [{"output": output}],
    }))
    .into_response())
}

/// KServe v2 model readiness: `GET /v2/models/{model}/ready` — the mock's model
/// is always ready.
pub async fn kserve_v2_model_ready() -> impl IntoResponse {
    Json(json!({"name": "", "ready": true}))
}

/// KServe v2 server readiness: `GET /v2/health/ready`.
pub async fn kserve_v2_health_ready() -> impl IntoResponse {
    Json(json!({"ready": true}))
}

pub async fn custom_multimodal(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<serde_json::Map<String, Value>>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/custom-multimodal";
    let start = Instant::now();

    let model_id = req
        .get("inference_params")
        .and_then(|p| p.get("model_id"))
        .and_then(Value::as_str)
        .unwrap_or("default-model")
        .to_string();

    let bundle = req.get("modality_bundle").cloned().unwrap_or(Value::Null);
    let text_fragments: Vec<String> = bundle
        .get("text_fragments")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let visual_assets = bundle.get("visual_assets").cloned().unwrap_or(Value::Null);
    let images_len = visual_assets
        .get("images")
        .and_then(Value::as_array)
        .map(|v| v.len())
        .unwrap_or(0);
    let videos_len = visual_assets
        .get("videos")
        .and_then(Value::as_array)
        .map(|v| v.len())
        .unwrap_or(0);
    let audio_len = bundle
        .get("audio_streams")
        .and_then(Value::as_array)
        .map(|v| v.len())
        .unwrap_or(0);

    let text_content = if text_fragments.is_empty() {
        "default text".to_string()
    } else {
        text_fragments.join(" ")
    };
    let mock_req = ChatCompletionRequest {
        model: model_id.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(text_content),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_req);
    let ctx = RequestCtx::build("chatcmpl", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &model_id);
    state.recorder.record_llm_inflight_start(&model_id);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };
    state.recorder.record_llm_success(
        endpoint,
        &model_id,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&model_id);
    state.recorder.record_request_end(endpoint);

    let mut response_text = format!("Processed {} text fragments", text_fragments.len());
    if images_len > 0 {
        response_text.push_str(&format!(", {images_len} images"));
    }
    if videos_len > 0 {
        response_text.push_str(&format!(", {videos_len} videos"));
    }
    if audio_len > 0 {
        response_text.push_str(&format!(", {audio_len} audio streams"));
    }
    Ok(Json(json!({
        "text": response_text,
        "completion": {
            "generated_text": response_text,
            "metadata": {
                "tokens_used": {
                    "input": ctx.usage.prompt_tokens,
                    "output": ctx.usage.completion_tokens,
                    "total": ctx.usage.total_tokens,
                }
            }
        }
    }))
    .into_response())
}

pub async fn tgi_generate(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<TGIGenerateRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/generate";
    let start = Instant::now();
    let req_gen = GenRequest::TGI(&req);
    let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &ctx.model);
    let _ = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    state
        .recorder
        .record_tgi_success(endpoint, &ctx.usage, latency.as_secs_f64());
    state.recorder.record_request_end(endpoint);

    Ok(Json(json!({ "generated_text": ctx.tokenized.content() })).into_response())
}

pub async fn tgi_generate_stream(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<TGIGenerateRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/generate_stream";
    let start = Instant::now();
    let req_gen = GenRequest::TGI(&req);
    let ctx = RequestCtx::build("cmpl", &req_gen, endpoint, start, &state);

    state
        .recorder
        .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
    let body = tgi_stream(state.clone(), ctx, endpoint.to_string());
    Ok(sse_response(body, None))
}

pub(crate) fn mock_jpeg_b64(prompt: &str, index: u32) -> String {
    let mut hasher = Blake2s256::new();
    // Hash the same byte stream as `format!("{prompt}|{index}")` without
    // allocating a prompt-sized copy per generated image.
    hasher.update(prompt.as_bytes());
    hasher.update(b"|");
    hasher.update(index.to_string().as_bytes());
    let digest = hasher.finalize();

    // Clamp ranges because the digest is 32 bytes.
    let slice_safe = |start: usize, end: usize| -> &[u8] {
        let s = start.min(digest.len());
        let e = end.min(digest.len()).max(s);
        &digest[s..e]
    };

    let mut jpeg: Vec<u8> = Vec::new();
    jpeg.extend_from_slice(&[0xFF, 0xD8]);
    jpeg.extend_from_slice(b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    jpeg.extend_from_slice(b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00");
    jpeg.extend_from_slice(
        b"\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x09",
    );
    jpeg.extend_from_slice(
        b"\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    );
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpeg.extend_from_slice(slice_safe(0, 64));
    jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    jpeg.extend_from_slice(slice_safe(64, 80));
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    base64::engine::general_purpose::STANDARD.encode(jpeg)
}

pub async fn image_generation(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<ImageGenerationRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let n = req
        .n
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(invalid_image_count)?;
    reject_too_many_images(n)?;
    let endpoint = "/v1/images/generations";
    let start = Instant::now();
    let mock_chat = ChatCompletionRequest {
        model: req.model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(req.prompt.clone()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("img", &req_gen, endpoint, start, &state);

    if req.stream {
        state
            .recorder
            .record_streaming_start(&state.recorder.labeled(endpoint, &ctx.model));
        let req_clone = req.clone();
        let body = image_stream(state.clone(), ctx, req_clone, n, endpoint.to_string());
        Ok(sse_response(body, None))
    } else {
        state.recorder.record_request_start(endpoint, &req.model);
        state.recorder.record_llm_inflight_start(&req.model);
        let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
        let latency = start.elapsed();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };

        let mut data = Vec::with_capacity(n as usize);
        for i in 0..n {
            let mut chunk = json!({
                "b64_json": mock_jpeg_b64(&req.prompt, i),
            });
            if matches!(req.response_format, ImageResponseFormat::Url) {
                chunk["url"] = Value::String(format!("https://mock.image.url/{i}"));
            }
            data.push(chunk);
        }
        let mut body = json!({
            "created": created_secs(),
            "data": data,
        });
        if let Some(size) = &req.size {
            body["size"] = Value::String(size.clone());
        }
        if let Some(quality) = &req.quality {
            body["quality"] = Value::String(quality.clone());
        }
        if let Some(style) = &req.style {
            body["style"] = Value::String(style.clone());
        }
        body["usage"] = crate::wire_json::to_value(&ctx.usage);

        state.recorder.record_llm_success(
            endpoint,
            &req.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&req.model);
        state.recorder.record_request_end(endpoint);

        Ok(Json(body).into_response())
    }
}

pub async fn solido_rag(
    State(state): State<Arc<AppState>>,
    MockJson(req): MockJson<SolidoRAGRequest>,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/rag/api/prompt";
    let start = Instant::now();
    let query_text = req.query.join(" ");
    let mock_chat = ChatCompletionRequest {
        model: req.inference_model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(query_text.clone()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("rag", &req_gen, endpoint, start, &state);

    state
        .recorder
        .record_request_start(endpoint, &req.inference_model);
    state
        .recorder
        .record_llm_inflight_start(&req.inference_model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };

    let mut sources = Vec::new();
    let num_sources = 3.min(req.query.len());
    for i in 0..num_sources {
        let combined = format!("{}|source{}", query_text, i);
        let mut hasher = Blake2s256::new();
        hasher.update(combined.as_bytes());
        let digest = hasher.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let short = &hex[0..8];
        let preview: String = query_text.chars().take(50).collect();
        sources.push(json!({
            "id": format!("doc_{short}"),
            "title": format!("Document {}", i + 1),
            "score": 0.9 - (i as f64) * 0.1,
            "content": format!("Source content for query: {}...", preview),
        }));
    }

    state.recorder.record_llm_success(
        endpoint,
        &req.inference_model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&req.inference_model);
    state.recorder.record_request_end(endpoint);

    Ok(Json(json!({
        "content": ctx.tokenized.content(),
        "sources": sources,
        "filters": req.filters,
        "inference_model": req.inference_model,
    }))
    .into_response())
}

fn sse_chunk(value: &Value) -> Bytes {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"data: ");
    crate::wire_json::write(&mut out, value);
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

/// Serializes directly into an SSE frame without an intermediate JSON map.
fn sse_chunk_ser<T: serde::Serialize>(value: &T) -> Bytes {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"data: ");
    crate::wire_json::write(&mut out, value);
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

fn write_sse_into<T: serde::Serialize>(buf: &mut Vec<u8>, value: &T) {
    buf.extend_from_slice(b"data: ");
    crate::wire_json::write(buf, value);
    buf.extend_from_slice(b"\n\n");
}

/// The byte-identical prefix of a timed `/v1/completions` content frame — the
/// constant `id`/`object`/`created`/`model` envelope up to the token text.
/// Hoisting it (as `chat_stream` does) keeps those fields out of the per-token
/// serialization and avoids the per-token `Vec::with_capacity(256)`.
///
/// Kept in lockstep with [`sse_chunk_ser`] by
/// `text_stream_mid_frame_matches_the_reference_serializer`.
fn text_stream_mid_prefix(ctx: &RequestCtx, created: i64) -> Vec<u8> {
    let mut p = Vec::with_capacity(96);
    p.extend_from_slice(b"data: {\"id\":");
    crate::wire_json::write(&mut p, &ctx.request_id);
    p.extend_from_slice(b",\"object\":\"text_completion\",\"created\":");
    p.extend_from_slice(created.to_string().as_bytes());
    p.extend_from_slice(b",\"model\":");
    crate::wire_json::write(&mut p, &ctx.model);
    p.extend_from_slice(b",\"choices\":[{\"index\":0,\"text\":");
    p
}

/// One timed `/v1/completions` content frame with no `finish_reason`.
fn text_stream_mid_frame(prefix: &[u8], token: &str) -> Bytes {
    let mut out = Vec::with_capacity(prefix.len() + token.len() + 8);
    out.extend_from_slice(prefix);
    crate::wire_json::write(&mut out, token);
    out.extend_from_slice(b"}]}\n\n");
    Bytes::from(out)
}

#[derive(serde::Serialize)]
struct ChatChoiceDelta<'a> {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
    delta: ChatDelta<'a>,
    /// Delta output token IDs echoed under `return_token_ids`, mirroring
    /// vLLM's per-choice `token_ids` (a sibling of `delta`, not nested in it).
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<&'a [u32]>,
}

#[derive(serde::Serialize)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    /// Streamed function tool-call deltas (`--tool-call-rate`). Absent on every
    /// normal frame, so a non-tool-call stream is byte-identical. Each frame
    /// carries one delta; the runner merges them by `index` across frames,
    /// concatenating `function.arguments`.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[ToolCallDelta<'a>; 1]>,
}

/// One `delta.tool_calls[*]` entry. `id`/`type`/`function.name` are sent on the
/// first frame of a call; later frames omit them and carry only the next
/// `function.arguments` fragment (matching how real streamed tool calls arrive).
#[derive(serde::Serialize)]
struct ToolCallDelta<'a> {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "type")]
    kind: Option<&'static str>,
    function: ToolCallFunctionDelta<'a>,
}

#[derive(serde::Serialize)]
struct ToolCallFunctionDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    arguments: &'a str,
}

#[derive(serde::Serialize)]
struct ChatStreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [ChatChoiceDelta<'a>; 1],
    /// Prompt token IDs echoed under `return_token_ids`, sent once on the
    /// first streamed chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_token_ids: Option<&'a [u32]>,
}

#[derive(serde::Serialize)]
struct PartialUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

impl PartialUsage {
    fn cumulative(ctx: &RequestCtx, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens: ctx.usage.prompt_tokens,
            completion_tokens,
            total_tokens: ctx.usage.prompt_tokens + completion_tokens,
        }
    }
}

#[derive(serde::Serialize)]
struct ChatStreamContinuousChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [ChatChoiceDelta<'a>; 1],
    usage: PartialUsage,
}

#[derive(serde::Serialize)]
struct ChatStreamUsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [(); 0],
    usage: &'a crate::models::Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<SpecDecodeMetrics>,
}

#[derive(serde::Serialize)]
struct TextChoiceDelta<'a> {
    index: u32,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
}

#[derive(serde::Serialize)]
struct TextStreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [TextChoiceDelta<'a>; 1],
}

#[derive(serde::Serialize)]
struct TextStreamContinuousChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [TextChoiceDelta<'a>; 1],
    usage: PartialUsage,
}

#[derive(serde::Serialize)]
struct TextStreamUsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: i64,
    model: &'a str,
    choices: [(); 0],
    usage: &'a crate::models::Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<SpecDecodeMetrics>,
}

#[derive(serde::Serialize)]
struct TgiStreamToken<'a> {
    id: usize,
    text: &'a str,
    logprob: f64,
    special: bool,
}

#[derive(serde::Serialize)]
struct TgiStreamChunk<'a> {
    index: usize,
    token: TgiStreamToken<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generated_text: Option<String>,
}

fn sse_done() -> Bytes {
    Bytes::from_static(b"data: [DONE]\n\n")
}

/// A terminal mid-stream SSE error frame: `event: error` with the message as an
/// SSE comment. The runner's SSE reader
/// (`read_sse`) classifies any frame whose
/// `event` field equals `error` as a transport `ErrorKind::Sse` (pseudo-status
/// 502, type `sse_error`) via `SseMessage::error`, aborting the stream
/// before `[DONE]`. Emitted after a few normal token frames so the record shows
/// partial content plus the error.
fn sse_error_frame(message: &str) -> Bytes {
    Bytes::from(format!("event: error\n: {message}\n\n"))
}

/// A mid-stream OpenAI-compatible structured error frame: `data: {"error":
/// {...}}` inside an already-started HTTP-200 SSE stream — the GPT-OSS/Harmony
/// parser-failure shape. Unlike [`sse_error_frame`] the stream
/// continues and terminates with `data: [DONE]`; the runner's SSE reader must
/// classify the envelope itself as a request failure rather than retaining the
/// partial response as a success.
fn sse_structured_error_frame(message: &str, code: u16, error_value_depth: u32) -> Bytes {
    let data = if error_value_depth > 0 {
        // An `error` value nested `error_value_depth` levels, built
        // by string repetition (a 300-deep serde_json `Value` would recurse
        // on drop). Past the oracle's 254-level orjson.dumps budget this
        // escapes as the recursion-limit `TypeError`, not an
        // `SSEResponseError`.
        let depth = error_value_depth as usize;
        format!("{{\"error\":{}1{}}}", "[".repeat(depth), "]".repeat(depth))
    } else {
        serde_json::json!({
            "error": {
                "message": message,
                "type": "internal_server_error",
                "code": code,
            }
        })
        .to_string()
    };
    Bytes::from(format!("data: {data}\n\n"))
}

/// How a streaming chat request fails mid-stream when a seeded error knob
/// fires: the terminal frame shape a real server sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MidstreamError {
    /// Terminal `event: error` frame; the stream closes without `[DONE]`.
    Named,
    /// OpenAI-compatible structured `data: {"error": ...}` envelope followed by
    /// `data: [DONE]` (the GPT-OSS/Harmony shape).
    Structured,
}

/// Number of normal token frames emitted before a mid-stream error fires, so the
/// captured record carries partial (truncated) content, not zero content.
const MIDSTREAM_TOKENS_BEFORE_ERROR: usize = 3;

fn anthropic_sse_event(event: &str, value: &Value) -> Bytes {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(event.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    crate::wire_json::write(&mut out, value);
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

/// The byte-identical prefix of an Anthropic `content_block_delta` text frame
/// up to the block index. Hoisting it lets a per-token frame serialize only the
/// index and the token instead of rebuilding the whole `serde_json::Value`
/// envelope and `format!`ing it into a second `String` on every token.
///
/// Kept in lockstep with [`anthropic_sse_event`] by
/// `anthropic_text_delta_frame_matches_the_reference_serializer`.
const ANTHROPIC_TEXT_DELTA_PREFIX_BEFORE_INDEX: &[u8] =
    b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";

/// The remainder of that prefix, after the block index and before the token.
const ANTHROPIC_TEXT_DELTA_PREFIX_AFTER_INDEX: &[u8] =
    b",\"delta\":{\"type\":\"text_delta\",\"text\":";

/// One Anthropic `content_block_delta` text frame: the hoisted prefix, the
/// block index, the JSON-serialized token, and the closing braces.
///
/// The index is a parameter because a text block that follows a thinking block
/// carries a later index; hard-coding it would misnumber that block.
fn anthropic_text_delta_frame(token: &str, block_index: usize) -> Bytes {
    use std::io::Write as _;
    let mut out = Vec::with_capacity(
        ANTHROPIC_TEXT_DELTA_PREFIX_BEFORE_INDEX.len()
            + ANTHROPIC_TEXT_DELTA_PREFIX_AFTER_INDEX.len()
            + token.len()
            + 24,
    );
    out.extend_from_slice(ANTHROPIC_TEXT_DELTA_PREFIX_BEFORE_INDEX);
    // `Vec<u8>`'s `io::Write` never fails.
    let _ = write!(out, "{block_index}");
    out.extend_from_slice(ANTHROPIC_TEXT_DELTA_PREFIX_AFTER_INDEX);
    crate::wire_json::write(&mut out, token);
    out.extend_from_slice(b"}}\n\n");
    Bytes::from(out)
}

/// A named SSE event frame (`event: <name>\ndata: <json>\n\n`) for the OpenAI
/// Responses streaming shape. The runner keys off the JSON `type` field, so
/// the OpenAI-compatible `event:` line does not affect parsing.
fn sse_event(event: &str, value: &Value) -> Bytes {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(event.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    crate::wire_json::write(&mut out, value);
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

/// The byte-identical prefix of an OpenAI Responses `response.output_text.delta`
/// frame — everything before the token text. Hoisting it lets a per-token frame
/// serialize only the token instead of rebuilding the whole `serde_json::Value`
/// envelope and `format!`ing it into a second `String` on every token.
///
/// Kept in lockstep with [`sse_event`] by
/// `responses_text_delta_frame_matches_the_reference_serializer`.
const RESPONSES_TEXT_DELTA_PREFIX: &[u8] =
    b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":";

/// One Responses `response.output_text.delta` frame: the hoisted prefix, the
/// JSON-serialized token, and the closing brace.
fn responses_text_delta_frame(token: &str) -> Bytes {
    let mut out = Vec::with_capacity(RESPONSES_TEXT_DELTA_PREFIX.len() + token.len() + 8);
    out.extend_from_slice(RESPONSES_TEXT_DELTA_PREFIX);
    crate::wire_json::write(&mut out, token);
    out.extend_from_slice(b"}\n\n");
    Bytes::from(out)
}

/// Response header carrying one ORCA load report, matching
/// `aiperf_engine::transports::load_report::ORCA_LOAD_HEADER`. Duplicated
/// here (not imported) because `aiperf-mock-server` deliberately keeps a
/// narrow dependency boundary.
const ORCA_LOAD_HEADER: &str = "endpoint-load-metrics";

fn sse_response<S>(body: S, orca_load_header: Option<&HeaderValue>) -> Response
where
    S: Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
{
    streaming_response(
        "text/event-stream",
        Body::from_stream(body),
        orca_load_header,
    )
}

/// A `200 OK` response carrying `body` under a fixed `Content-Type`.
///
/// Built with `Response::new` and typed header inserts rather than the
/// fallible `Response::builder()`, so a static response has no error path.
fn ok_response(content_type: &'static str, body: Body) -> Response {
    let mut response = Response::new(body);
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}

/// A `200 OK` uncached streaming response, with the configured ORCA load
/// header when one is set. The header value was validated when the server
/// state was built.
fn streaming_response(
    content_type: &'static str,
    body: Body,
    orca_load_header: Option<&HeaderValue>,
) -> Response {
    let mut response = ok_response(content_type, body);
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if let Some(value) = orca_load_header {
        headers.insert(HeaderName::from_static(ORCA_LOAD_HEADER), value.clone());
    }
    response
}

/// One leading `role=assistant, content=""` chunk for the
/// `--emit-empty-chat-content` fixture: an explicit empty content delta emitted
/// before any generated text, with zero token accounting. Usage is absent by
/// default and zero-filled when continuous usage stats are requested.
fn empty_chat_content_sse(ctx: &RequestCtx, created: i64) -> Bytes {
    if ctx.continuous_usage_stats {
        return sse_chunk_ser(&ChatStreamContinuousChunk {
            id: &ctx.request_id,
            object: "chat.completion.chunk",
            created,
            model: &ctx.model,
            choices: [ChatChoiceDelta {
                index: 0,
                finish_reason: None,
                delta: ChatDelta {
                    role: Some("assistant"),
                    content: Some(""),
                    reasoning_content: None,
                    tool_calls: None,
                },
                token_ids: None,
            }],
            usage: PartialUsage::cumulative(ctx, 0),
        });
    }
    sse_chunk_ser(&ChatStreamChunk {
        id: &ctx.request_id,
        object: "chat.completion.chunk",
        created,
        model: &ctx.model,
        choices: [ChatChoiceDelta {
            index: 0,
            finish_reason: None,
            delta: ChatDelta {
                role: Some("assistant"),
                content: Some(""),
                reasoning_content: None,
                tool_calls: None,
            },
            token_ids: None,
        }],
        prompt_token_ids: None,
    })
}

fn chat_generated_sse(
    ctx: &RequestCtx,
    created: i64,
    choice: ChatChoiceDelta<'_>,
    completion_tokens: usize,
) -> Bytes {
    if ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm
        && ctx.spec_decode_payload.is_some()
        && completion_tokens == ctx.usage.completion_tokens
    {
        let mut response = json!({"id": ctx.request_id, "object": "chat.completion.chunk", "created": created, "model": ctx.model, "choices": [choice]});
        if ctx.continuous_usage_stats {
            response["usage"] =
                crate::wire_json::to_value(&PartialUsage::cumulative(ctx, completion_tokens));
        }
        attach_spec_decode(&mut response, ctx);
        return sse_chunk_ser(&response);
    }
    if ctx.continuous_usage_stats {
        return sse_chunk_ser(&ChatStreamContinuousChunk {
            id: &ctx.request_id,
            object: "chat.completion.chunk",
            created,
            model: &ctx.model,
            choices: [choice],
            usage: PartialUsage::cumulative(ctx, completion_tokens),
        });
    }
    sse_chunk_ser(&ChatStreamChunk {
        id: &ctx.request_id,
        object: "chat.completion.chunk",
        created,
        model: &ctx.model,
        choices: [choice],
        prompt_token_ids: None,
    })
}

fn text_generated_sse(
    ctx: &RequestCtx,
    created: i64,
    choice: TextChoiceDelta<'_>,
    completion_tokens: usize,
) -> Bytes {
    if ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm
        && ctx.spec_decode_payload.is_some()
        && completion_tokens == ctx.usage.completion_tokens
    {
        let mut response = json!({"id": ctx.request_id, "object": "text_completion", "created": created, "model": ctx.model, "choices": [choice]});
        if ctx.continuous_usage_stats {
            response["usage"] =
                crate::wire_json::to_value(&PartialUsage::cumulative(ctx, completion_tokens));
        }
        attach_spec_decode(&mut response, ctx);
        return sse_chunk_ser(&response);
    }
    if ctx.continuous_usage_stats {
        return sse_chunk_ser(&TextStreamContinuousChunk {
            id: &ctx.request_id,
            object: "text_completion",
            created,
            model: &ctx.model,
            choices: [choice],
            usage: PartialUsage::cumulative(ctx, completion_tokens),
        });
    }
    sse_chunk_ser(&TextStreamChunk {
        id: &ctx.request_id,
        object: "text_completion",
        created,
        model: &ctx.model,
        choices: [choice],
    })
}

/// The terminal `finish_reason` a streamed reasoning chunk must carry.
///
/// The oracle's `stream_chat_completion` (`tests/aiperf_mock_server/utils.py`
/// at upstream `da03753e8`, newer than the `62510dc2b` pin) stamps it on the
/// last reasoning chunk when the reasoning allocation consumed the whole output
/// budget: "Reasoning used the whole budget, so no
/// content chunk follows to carry finish_reason; real servers still send it."
/// Without it no frame in such a stream carries a finish reason at all, so a
/// length-truncated complete reply is indistinguishable from a stream that
/// ended early. A tool-call turn keeps the reason on its final call
/// delta, which is emitted after any reasoning.
fn terminal_finish_reason(
    ctx: &RequestCtx,
    num_tokens: usize,
    num_reasoning: usize,
    reasoning_index: usize,
    has_tool_call: bool,
) -> Option<&'static str> {
    (num_tokens == 0 && !has_tool_call && reasoning_index + 1 == num_reasoning)
        .then_some(ctx.tokenized.finish_reason)
}

fn render_chat_usage_body(ctx: &RequestCtx, include_usage: bool) -> Bytes {
    let created = created_secs();
    let has_reasoning = !ctx.tokenized.reasoning_content_tokens.is_empty();
    let has_tool_call = ctx.tool_call.is_some();
    let num_tokens = ctx.tokenized.tokens.len();
    let num_reasoning = ctx.tokenized.reasoning_content_tokens.len();
    let mut buf = Vec::with_capacity(128 * (ctx.tokenized.count() + include_usage as usize + 1));
    let mut completion_tokens = 0;

    for (ri, token) in ctx.tokenized.reasoning_content_tokens.iter().enumerate() {
        completion_tokens += 1;
        buf.extend_from_slice(&chat_generated_sse(
            ctx,
            created,
            ChatChoiceDelta {
                index: 0,
                finish_reason: terminal_finish_reason(
                    ctx,
                    num_tokens,
                    num_reasoning,
                    ri,
                    has_tool_call,
                ),
                delta: ChatDelta {
                    role: Some("assistant"),
                    content: None,
                    reasoning_content: Some(token.as_str()),
                    tool_calls: None,
                },
                token_ids: None,
            },
            completion_tokens,
        ));
    }

    let first_group_end = ctx.first_chunk_tokens.min(num_tokens);
    let mut group_start = 0;
    while group_start < num_tokens {
        let group_end = if group_start == 0 {
            first_group_end
        } else {
            group_start + 1
        };
        let content = ctx.tokenized.tokens[group_start..group_end].concat();
        completion_tokens += group_end - group_start;
        buf.extend_from_slice(&chat_generated_sse(
            ctx,
            created,
            ChatChoiceDelta {
                index: 0,
                finish_reason: (group_end == num_tokens && !has_tool_call)
                    .then_some(ctx.tokenized.finish_reason),
                delta: ChatDelta {
                    role: (group_start == 0 && !has_reasoning).then_some("assistant"),
                    content: Some(&content),
                    reasoning_content: None,
                    tool_calls: None,
                },
                token_ids: None,
            },
            completion_tokens,
        ));
        group_start = group_end;
    }

    if let Some(tool_call) = &ctx.tool_call {
        let lead_role = !has_reasoning && num_tokens == 0;
        for chunk in tool_call_frames(ctx, created, tool_call, lead_role, true) {
            write_sse_into(&mut buf, &chunk);
        }
    }
    if let Some(frame) = sglang_stream_sse(ctx, created, "chat.completion.chunk") {
        buf.extend_from_slice(&frame);
    }
    if include_usage {
        write_sse_into(
            &mut buf,
            &ChatStreamUsageChunk {
                id: &ctx.request_id,
                object: "chat.completion.chunk",
                created,
                model: &ctx.model,
                choices: [],
                usage: &ctx.usage,
                metrics: spec_decode_metrics(ctx),
            },
        );
    }
    buf.extend_from_slice(b"data: [DONE]\n\n");
    Bytes::from(buf)
}

fn render_text_usage_body(ctx: &RequestCtx, include_usage: bool) -> Bytes {
    let created = created_secs();
    let mut buf = Vec::with_capacity(128 * (ctx.tokenized.tokens.len() + 2));
    let num_tokens = ctx.tokenized.tokens.len();
    let first_group_end = ctx.first_chunk_tokens.min(num_tokens);
    let mut group_start = 0;
    while group_start < num_tokens {
        let group_end = if group_start == 0 {
            first_group_end
        } else {
            group_start + 1
        };
        let content = ctx.tokenized.tokens[group_start..group_end].concat();
        buf.extend_from_slice(&text_generated_sse(
            ctx,
            created,
            TextChoiceDelta {
                index: 0,
                text: &content,
                finish_reason: (group_end == num_tokens).then_some(ctx.tokenized.finish_reason),
            },
            group_end,
        ));
        group_start = group_end;
    }
    if let Some(frame) = sglang_stream_sse(ctx, created, "text_completion") {
        buf.extend_from_slice(&frame);
    }
    if include_usage {
        write_sse_into(
            &mut buf,
            &TextStreamUsageChunk {
                id: &ctx.request_id,
                object: "text_completion",
                created,
                model: &ctx.model,
                choices: [],
                usage: &ctx.usage,
                metrics: spec_decode_metrics(ctx),
            },
        );
    }
    buf.extend_from_slice(b"data: [DONE]\n\n");
    Bytes::from(buf)
}

/// Renders the complete fast-mode chat stream into one allocation.
fn render_chat_fast_body(ctx: &RequestCtx, include_usage: bool) -> Bytes {
    if ctx.continuous_usage_stats
        || ctx.first_chunk_tokens > 1
        || ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm
    {
        return render_chat_usage_body(ctx, include_usage);
    }
    let created = created_secs();
    let has_reasoning = !ctx.tokenized.reasoning_content_tokens.is_empty();
    let est = 128
        * (ctx.tokenized.reasoning_content_tokens.len()
            + ctx.tokenized.tokens.len()
            + include_usage as usize
            + 1);
    let mut buf: Vec<u8> = Vec::with_capacity(est);

    // vLLM's `return_token_ids` echo: exact-count monotonic IDs, one per
    // streamed content chunk, with prompt IDs offset into a disjoint range so
    // consumers can tell the two lists apart by value.
    let output_token_ids: Vec<u32> = if ctx.return_token_ids {
        let num = ctx.tokenized.tokens.len();
        crate::tokens::generate_output_token_ids(&[], Some(num), Some(num), true).0
    } else {
        Vec::new()
    };
    let prompt_token_ids: Vec<u32> = if ctx.return_token_ids {
        let num = ctx.tokenized.prompt_token_count;
        crate::tokens::generate_output_token_ids(&[], Some(num), Some(num), true)
            .0
            .into_iter()
            .map(|id| id + 1_000_000)
            .collect()
    } else {
        Vec::new()
    };
    let has_tool_call = ctx.tool_call.is_some();
    let num = ctx.tokenized.tokens.len();
    let num_reasoning = ctx.tokenized.reasoning_content_tokens.len();
    let mut prompt_ids_sent = false;

    for (ri, token) in ctx.tokenized.reasoning_content_tokens.iter().enumerate() {
        let prompt_ids =
            (!prompt_ids_sent && ctx.return_token_ids).then_some(prompt_token_ids.as_slice());
        prompt_ids_sent |= prompt_ids.is_some();
        let chunk = ChatStreamChunk {
            id: &ctx.request_id,
            object: "chat.completion.chunk",
            created,
            model: &ctx.model,
            choices: [ChatChoiceDelta {
                index: 0,
                finish_reason: terminal_finish_reason(ctx, num, num_reasoning, ri, has_tool_call),
                delta: ChatDelta {
                    role: Some("assistant"),
                    content: None,
                    reasoning_content: Some(token.as_str()),
                    tool_calls: None,
                },
                token_ids: None,
            }],
            prompt_token_ids: prompt_ids,
        };
        write_sse_into(&mut buf, &chunk);
    }

    // Only the final tool-call delta carries the terminal finish reason.
    for (i, token) in ctx.tokenized.tokens.iter().enumerate() {
        let role = if i == 0 && !has_reasoning {
            Some("assistant")
        } else {
            None
        };
        let finish = if i + 1 == num && !has_tool_call {
            Some(ctx.tokenized.finish_reason)
        } else {
            None
        };
        let prompt_ids =
            (!prompt_ids_sent && ctx.return_token_ids).then_some(prompt_token_ids.as_slice());
        prompt_ids_sent |= prompt_ids.is_some();
        let token_ids = ctx.return_token_ids.then(|| &output_token_ids[i..i + 1]);
        let chunk = ChatStreamChunk {
            id: &ctx.request_id,
            object: "chat.completion.chunk",
            created,
            model: &ctx.model,
            choices: [ChatChoiceDelta {
                index: 0,
                finish_reason: finish,
                delta: ChatDelta {
                    role,
                    content: Some(token.as_str()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                token_ids,
            }],
            prompt_token_ids: prompt_ids,
        };
        write_sse_into(&mut buf, &chunk);
    }

    if let Some(tc) = &ctx.tool_call {
        let lead_role = !has_reasoning && num == 0;
        for chunk in tool_call_frames(ctx, created, tc, lead_role, true) {
            write_sse_into(&mut buf, &chunk);
        }
    }

    if let Some(frame) = sglang_stream_sse(ctx, created, "chat.completion.chunk") {
        buf.extend_from_slice(&frame);
    }
    if include_usage {
        let usage_chunk = ChatStreamUsageChunk {
            id: &ctx.request_id,
            object: "chat.completion.chunk",
            created,
            model: &ctx.model,
            choices: [],
            usage: &ctx.usage,
            metrics: spec_decode_metrics(ctx),
        };
        write_sse_into(&mut buf, &usage_chunk);
    }

    buf.extend_from_slice(b"data: [DONE]\n\n");
    Bytes::from(buf)
}

fn render_text_fast_body(ctx: &RequestCtx, include_usage: bool) -> Bytes {
    if ctx.continuous_usage_stats
        || ctx.first_chunk_tokens > 1
        || ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm
    {
        return render_text_usage_body(ctx, include_usage);
    }
    let created = created_secs();
    let est = 128 * (ctx.tokenized.tokens.len() + include_usage as usize + 1);
    let mut buf: Vec<u8> = Vec::with_capacity(est);
    let num = ctx.tokenized.tokens.len();
    for (i, token) in ctx.tokenized.tokens.iter().enumerate() {
        let finish = if i + 1 == num {
            Some(ctx.tokenized.finish_reason)
        } else {
            None
        };
        let chunk = TextStreamChunk {
            id: &ctx.request_id,
            object: "text_completion",
            created,
            model: &ctx.model,
            choices: [TextChoiceDelta {
                index: 0,
                text: token.as_str(),
                finish_reason: finish,
            }],
        };
        write_sse_into(&mut buf, &chunk);
    }
    if let Some(frame) = sglang_stream_sse(ctx, created, "text_completion") {
        buf.extend_from_slice(&frame);
    }
    if include_usage {
        let usage_chunk = TextStreamUsageChunk {
            id: &ctx.request_id,
            object: "text_completion",
            created,
            model: &ctx.model,
            choices: [],
            usage: &ctx.usage,
            metrics: spec_decode_metrics(ctx),
        };
        write_sse_into(&mut buf, &usage_chunk);
    }
    buf.extend_from_slice(b"data: [DONE]\n\n");
    Bytes::from(buf)
}

fn render_tgi_fast_body(ctx: &RequestCtx) -> Bytes {
    let est = 128 * (ctx.tokenized.tokens.len() + 1);
    let mut buf: Vec<u8> = Vec::with_capacity(est);
    let num = ctx.tokenized.tokens.len();
    let content = if num > 0 {
        Some(ctx.tokenized.content())
    } else {
        None
    };
    for (i, token_text) in ctx.tokenized.tokens.iter().enumerate() {
        let generated = if i + 1 == num { content.clone() } else { None };
        let chunk = TgiStreamChunk {
            index: i,
            token: TgiStreamToken {
                id: i,
                text: token_text.as_str(),
                logprob: -0.1,
                special: false,
            },
            generated_text: generated,
        };
        write_sse_into(&mut buf, &chunk);
    }
    Bytes::from(buf)
}

/// Emits two deltas whose argument fragments concatenate to the configured
/// string. The second carries `finish_reason: "tool_calls"` when requested.
fn tool_call_frames<'a>(
    ctx: &'a RequestCtx,
    created: i64,
    tc: &'a ToolCallSpec,
    lead_role: bool,
    emit_finish_reason: bool,
) -> [ChatStreamChunk<'a>; 2] {
    let (args_head, args_tail) = tc.split_arguments();
    let open = ChatStreamChunk {
        id: &ctx.request_id,
        object: "chat.completion.chunk",
        created,
        model: &ctx.model,
        choices: [ChatChoiceDelta {
            index: 0,
            finish_reason: None,
            delta: ChatDelta {
                role: if lead_role { Some("assistant") } else { None },
                content: None,
                reasoning_content: None,
                tool_calls: Some([ToolCallDelta {
                    index: 0,
                    id: Some(&tc.id),
                    kind: Some("function"),
                    function: ToolCallFunctionDelta {
                        name: Some(&tc.name),
                        arguments: args_head,
                    },
                }]),
            },
            token_ids: None,
        }],
        prompt_token_ids: None,
    };
    let close = ChatStreamChunk {
        id: &ctx.request_id,
        object: "chat.completion.chunk",
        created,
        model: &ctx.model,
        choices: [ChatChoiceDelta {
            index: 0,
            finish_reason: emit_finish_reason.then_some("tool_calls"),
            delta: ChatDelta {
                role: None,
                content: None,
                reasoning_content: None,
                tool_calls: Some([ToolCallDelta {
                    index: 0,
                    id: None,
                    kind: None,
                    function: ToolCallFunctionDelta {
                        name: None,
                        arguments: args_tail,
                    },
                }]),
            },
            token_ids: None,
        }],
        prompt_token_ids: None,
    };
    [open, close]
}

fn chat_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    endpoint: String,
    include_usage: bool,
    midstream_error: Option<MidstreamError>,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let labeled = state.recorder.labeled(&endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        // Client-disconnect cancellation + metric (oracle `finally: cancel()`).
        let mut disconnect_guard = StreamDisconnectGuard::new(&state, &ctx);

        // Mid-stream failures emit up to three token frames, then the terminal
        // error frame: a named `event: error` closes the stream without usage
        // or `[DONE]`; a structured `data: {"error": ...}` envelope is followed
        // by `[DONE]` the way the GPT-OSS/Harmony failure terminates.
        if let Some(mode) = midstream_error {
            let created = created_secs();
            let has_reasoning = !ctx.tokenized.reasoning_content_tokens.is_empty();
            let num = ctx.tokenized.tokens.len();
            let emit = num.min(MIDSTREAM_TOKENS_BEFORE_ERROR);
            let first_group_end = ctx.first_chunk_tokens.min(emit);
            let mut group_start = 0;
            while group_start < emit {
                let group_end = if group_start == 0 {
                    first_group_end
                } else {
                    group_start + 1
                };
                if !ctx.latency_sim.is_fast() {
                    for index in group_start..group_end {
                        let _ = ctx.latency_sim.wait_for_index(index).await;
                    }
                }
                let content = ctx.tokenized.tokens[group_start..group_end].concat();
                yield Ok::<Bytes, Infallible>(chat_generated_sse(
                    &ctx,
                    created,
                    ChatChoiceDelta {
                        index: 0,
                        finish_reason: None,
                        delta: ChatDelta {
                            role: (group_start == 0 && !has_reasoning).then_some("assistant"),
                            content: Some(&content),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        token_ids: None,
                    },
                    group_end,
                ));
                group_start = group_end;
            }
            match mode {
                MidstreamError::Named => {
                    yield Ok::<Bytes, Infallible>(sse_error_frame(
                        "Simulated mid-stream error injected by aiperf-mock-server",
                    ));
                    state.recorder.record_error(&endpoint, "midstream_sse_error");
                }
                MidstreamError::Structured => {
                    yield Ok::<Bytes, Infallible>(sse_structured_error_frame(
                        "Simulated mid-stream error injected by aiperf-mock-server",
                        500,
                        state.config.error_midstream_structured_depth,
                    ));
                    yield Ok::<Bytes, Infallible>(sse_done());
                    state
                        .recorder
                        .record_error(&endpoint, "midstream_sse_structured_error");
                }
            }
            // A server-injected error is a completed response, not a client
            // disconnect: finish quietly (no disconnect metric); any queued
            // scheduler waiters are already drained by this point.
            disconnect_guard.mark_finished();
            state.recorder.record_llm_inflight_end(&ctx.model);
            state.recorder.record_request_end(&endpoint);
            return;
        }

        // Null-object injection cannot use the pre-rendered body because its
        // frame must precede `[DONE]`.
        if ctx.latency_sim.is_fast() && !ctx.null_object_chunk {
            let total_tokens = ctx.tokenized.reasoning_content_tokens.len()
                + ctx.tokenized.tokens.len();
            if total_tokens > 0 {
                state.recorder.record_zero_ttft_and_itls(&labeled, total_tokens - 1);
                state
                    .recorder
                    .record_streamed_tokens_fast(&labeled, total_tokens as u64);
            }
            if state.config.emit_empty_chat_content {
                yield Ok::<Bytes, Infallible>(empty_chat_content_sse(&ctx, created_secs()));
            }
            let body = render_chat_fast_body(&ctx, include_usage);
            yield Ok::<Bytes, Infallible>(body);

            let latency = ctx.start.elapsed();
            let info = LLMLatencyInfo {
                e2e: latency,
                prefill: std::time::Duration::ZERO,
                decode: latency,
            };
            state.recorder.record_llm_success(
                &endpoint, &ctx.model, latency.as_secs_f64(), &ctx.usage, &info,
            );
            disconnect_guard.mark_finished();
            state.recorder.record_llm_inflight_end(&ctx.model);
            state.recorder.record_request_end(&endpoint);
            return;
        }

        let has_reasoning = !ctx.tokenized.reasoning_content_tokens.is_empty();
        let has_tool_call = ctx.tool_call.is_some();
        let num = ctx.tokenized.tokens.len();
        let num_reasoning = ctx.tokenized.reasoning_content_tokens.len();

        // OpenAI requires a constant `created` value across one stream.
        let created = created_secs();

        // The `--emit-empty-chat-content` fixture emits one explicit empty
        // content delta before any generated text, without token accounting.
        if state.config.emit_empty_chat_content {
            yield Ok::<Bytes, Infallible>(empty_chat_content_sse(&ctx, created));
        }

        let mut idx = 0usize;
        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;

        for (ri, token) in ctx.tokenized.reasoning_content_tokens.iter().enumerate() {
            let emit_at = ctx.latency_sim.wait_for_index(idx).await;
            if first_emit.is_none() {
                first_emit = Some(emit_at);
                let ttft = emit_at.duration_since(ctx.start);
                state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
            } else if let Some(last) = last_emit {
                let itl = emit_at.duration_since(last);
                state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
            }
            last_emit = Some(emit_at);
            idx += 1;
            state.recorder.record_streamed_token_fast(&labeled);
            yield Ok::<Bytes, Infallible>(chat_generated_sse(
                &ctx,
                created,
                ChatChoiceDelta {
                    index: 0,
                    finish_reason: terminal_finish_reason(
                        &ctx,
                        num,
                        num_reasoning,
                        ri,
                        has_tool_call,
                    ),
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: None,
                        reasoning_content: Some(token.as_str()),
                        tool_calls: None,
                    },
                    token_ids: None,
                },
                idx,
            ));
        }

        // A tool-call turn carries its finish reason on the final call delta.
        if ctx.continuous_usage_stats || ctx.first_chunk_tokens > 1 || ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm {
            let mut group_start = 0;
            let first_group_end = ctx.first_chunk_tokens.min(num);
            while group_start < num {
                let group_end = if group_start == 0 {
                    first_group_end
                } else {
                    group_start + 1
                };
                for _ in group_start..group_end {
                    let emit_at = ctx.latency_sim.wait_for_index(idx).await;
                    if first_emit.is_none() {
                        first_emit = Some(emit_at);
                        let ttft = emit_at.duration_since(ctx.start);
                        state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
                    } else if let Some(last) = last_emit {
                        let itl = emit_at.duration_since(last);
                        state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
                    }
                    last_emit = Some(emit_at);
                    idx += 1;
                    state.recorder.record_streamed_token_fast(&labeled);
                }
                let content = ctx.tokenized.tokens[group_start..group_end].concat();
                yield Ok::<Bytes, Infallible>(chat_generated_sse(
                    &ctx,
                    created,
                    ChatChoiceDelta {
                        index: 0,
                        finish_reason: (group_end == num && !has_tool_call)
                            .then_some(ctx.tokenized.finish_reason),
                        delta: ChatDelta {
                            role: (group_start == 0 && !has_reasoning).then_some("assistant"),
                            content: Some(&content),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        token_ids: None,
                    },
                    idx,
                ));
                group_start = group_end;
            }
        } else {
            // Middle-token frames share a byte-identical envelope. Boundary frames
            // use full serialization because they carry role or finish metadata.
            let mid_prefix: Vec<u8> = {
                let mut p = Vec::with_capacity(96);
                p.extend_from_slice(b"data: {\"id\":");
                crate::wire_json::write(&mut p, &ctx.request_id);
                p.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
                p.extend_from_slice(created.to_string().as_bytes());
                p.extend_from_slice(b",\"model\":");
                crate::wire_json::write(&mut p, &ctx.model);
                p.extend_from_slice(b",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                p
            };
            for (i, token) in ctx.tokenized.tokens.iter().enumerate() {
                let emit_at = ctx.latency_sim.wait_for_index(idx).await;
                if first_emit.is_none() {
                    first_emit = Some(emit_at);
                    let ttft = emit_at.duration_since(ctx.start);
                    state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
                } else if let Some(last) = last_emit {
                    let itl = emit_at.duration_since(last);
                    state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
                }
                last_emit = Some(emit_at);
                idx += 1;
                state.recorder.record_streamed_token_fast(&labeled);
                let role = if i == 0 && !has_reasoning { Some("assistant") } else { None };
                let finish = if i + 1 == num && !has_tool_call {
                    Some(ctx.tokenized.finish_reason)
                } else {
                    None
                };
                if role.is_none() && finish.is_none() {
                    let mut out = Vec::with_capacity(mid_prefix.len() + token.len() + 8);
                    out.extend_from_slice(&mid_prefix);
                    crate::wire_json::write(&mut out, token.as_str());
                    out.extend_from_slice(b"}}]}\n\n");
                    yield Ok::<Bytes, Infallible>(Bytes::from(out));
                } else {
                    let chunk = ChatStreamChunk {
                        id: &ctx.request_id,
                        object: "chat.completion.chunk",
                        created,
                        model: &ctx.model,
                        choices: [ChatChoiceDelta {
                            index: 0,
                            finish_reason: finish,
                            delta: ChatDelta {
                                role,
                                content: Some(token.as_str()),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            token_ids: None,
                        }],
                        prompt_token_ids: None,
                    };
                    yield Ok::<Bytes, Infallible>(sse_chunk_ser(&chunk));
                }
            }
        }

        if let Some(tc) = &ctx.tool_call {
            let lead_role = !has_reasoning && num == 0;
            for chunk in tool_call_frames(
                &ctx,
                created,
                tc,
                lead_role,
                true,
            ) {
                yield Ok::<Bytes, Infallible>(sse_chunk_ser(&chunk));
            }
        }

        if let Some(frame) = sglang_stream_sse(&ctx, created, "chat.completion.chunk") {
            yield Ok::<Bytes, Infallible>(frame);
        }
        if include_usage {
            // Reproduces a transport terminal that trails the last
            // content-bearing chunk by a real await, distinguishing "ends at
            // last content" from "ends at transport terminal" in timing tests.
            wait_for_processing(state.config.trailing_usage_delay_ms, 0.0, 1).await;
            let usage_chunk = ChatStreamUsageChunk {
                id: &ctx.request_id,
                object: "chat.completion.chunk",
                created,
                model: &ctx.model,
                choices: [],
                usage: &ctx.usage,
                metrics: spec_decode_metrics(&ctx),
            };
            yield Ok::<Bytes, Infallible>(sse_chunk_ser(&usage_chunk));
        }

        if ctx.null_object_chunk {
            // The standalone `object: null` frame must precede `[DONE]`.
            yield Ok::<Bytes, Infallible>(Bytes::from_static(
                b"data: {\"id\":\"adversarial-null\",\"object\":null,\"created\":0,\"choices\":[]}\n\n",
            ));
        }

        // Mirror the oracle: `mark_finished()` before the terminal `[DONE]`.
        disconnect_guard.mark_finished();
        yield Ok::<Bytes, Infallible>(sse_done());

        let latency = ctx.start.elapsed();
        let prefill = first_emit
            .map(|t| t.duration_since(ctx.start))
            .unwrap_or(std::time::Duration::ZERO);
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            &endpoint, &ctx.model, latency.as_secs_f64(), &ctx.usage, &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(&endpoint);
    }
}

fn messages_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    endpoint: String,
    tool_use: Option<Value>,
    cache_triple: (u64, u64, u64),
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let labeled = state.recorder.labeled(&endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        // Client-disconnect cancellation + metric. The oracle's anthropic
        // generator predates its `cancel()` finally;
        // the guard is wired here anyway so a dropped /v1/messages stream
        // frees its scheduler waiters like the other streaming routes.
        let mut disconnect_guard = StreamDisconnectGuard::new(&state, &ctx);

        let (cache_input, cache_read, cache_creation) = cache_triple;
        let start_event = json!({
            "type": "message_start",
            "message": {
                "id": ctx.request_id,
                "type": "message",
                "role": "assistant",
                "model": ctx.model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                // The pin opens the stream with output_tokens 1 (the real
                // API's opening accounting) and the disjoint cache triple via
                // `_anthropic_usage`.
                "usage": anthropic_stream_usage(cache_input, cache_read, cache_creation, 1),
            },
        });
        yield Ok::<Bytes, Infallible>(anthropic_sse_event("message_start", &start_event));

        // The pin emits one ping right after message_start.
        yield Ok::<Bytes, Infallible>(anthropic_sse_event("ping", &json!({"type": "ping"})));

        let reasoning_tokens = ctx.tokenized.reasoning_content_tokens.clone();
        let has_thinking = !reasoning_tokens.is_empty();
        let mut block_index = 0usize;
        let reasoning_count = reasoning_tokens.len();
        let content_count = ctx.tokenized.tokens.len();
        let total_tokens = reasoning_count + content_count;

        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;
        if ctx.latency_sim.is_fast() {
            if total_tokens > 0 {
                state
                    .recorder
                    .record_zero_ttft_and_itls(&labeled, total_tokens - 1);
                state
                    .recorder
                    .record_streamed_tokens_fast(&labeled, total_tokens as u64);
            }
            // Thinking block, if any, matching the pin.
            if has_thinking {
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    }),
                ));
                for token in &reasoning_tokens {
                    yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": token},
                        }),
                    ));
                }
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "signature_delta", "signature": "mock-signature"},
                    }),
                ));
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": block_index}),
                ));
                block_index += 1;
            }
            let block_start = json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {"type": "text", "text": ""},
            });
            yield Ok::<Bytes, Infallible>(anthropic_sse_event("content_block_start", &block_start));
            for token in &ctx.tokenized.tokens {
                yield Ok::<Bytes, Infallible>(anthropic_text_delta_frame(token, block_index));
            }
        } else {
            // Thinking and content tokens share one running schedule index,
            // like the pin's per-token `wait_for_next_token()` over both
            // thinking and content tokens, and the chat stream's reasoning pacing.
            let mut idx = 0usize;
            if has_thinking {
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    }),
                ));
                for token in &reasoning_tokens {
                    let emit_at = ctx.latency_sim.wait_for_index(idx).await;
                    if first_emit.is_none() {
                        first_emit = Some(emit_at);
                        state.recorder.record_ttft_fast(
                            &labeled,
                            emit_at.duration_since(ctx.start).as_secs_f64(),
                        );
                    } else if let Some(last) = last_emit {
                        state.recorder.record_itl_fast(
                            &labeled,
                            emit_at.duration_since(last).as_secs_f64(),
                        );
                    }
                    last_emit = Some(emit_at);
                    idx += 1;
                    state.recorder.record_streamed_token_fast(&labeled);
                    yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": token},
                        }),
                    ));
                }
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "signature_delta", "signature": "mock-signature"},
                    }),
                ));
                yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": block_index}),
                ));
                block_index += 1;
            }
            let block_start = json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {"type": "text", "text": ""},
            });
            yield Ok::<Bytes, Infallible>(anthropic_sse_event("content_block_start", &block_start));
            for token in ctx.tokenized.tokens.iter() {
                let emit_at = ctx.latency_sim.wait_for_index(idx).await;
                if first_emit.is_none() {
                    first_emit = Some(emit_at);
                    state.recorder.record_ttft_fast(
                        &labeled,
                        emit_at.duration_since(ctx.start).as_secs_f64(),
                    );
                } else if let Some(last) = last_emit {
                    state.recorder.record_itl_fast(
                        &labeled,
                        emit_at.duration_since(last).as_secs_f64(),
                    );
                }
                last_emit = Some(emit_at);
                idx += 1;
                state.recorder.record_streamed_token_fast(&labeled);
                yield Ok::<Bytes, Infallible>(anthropic_text_delta_frame(token, block_index));
            }
        }

        yield Ok::<Bytes, Infallible>(anthropic_sse_event(
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": block_index}),
        ));

        // Declared tools: the tool_use block streams after the text block,
        // as the pin does — block_start with an EMPTY input, then the
        // serialized input as 16-character input_json_delta fragments so
        // consumers exercise the reassembly path, then
        // block_stop.
        let mut stop_reason = anthropic_stop_reason(ctx.tokenized.finish_reason);
        if let Some(block) = &tool_use {
            stop_reason = "tool_use";
            let tool_index = block_index + 1;
            let block_start = json!({
                "type": "content_block_start",
                "index": tool_index,
                "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
            });
            yield Ok::<Bytes, Infallible>(anthropic_sse_event("content_block_start", &block_start));
            let partial = serde_json::to_string(&block["input"]).unwrap_or_else(|_| "{}".to_string());
            for fragment in partial.as_bytes().chunks(INPUT_JSON_FRAGMENT_CHARS) {
                let delta = json!({
                    "type": "content_block_delta",
                    "index": tool_index,
                    "delta": {"type": "input_json_delta", "partial_json": String::from_utf8_lossy(fragment)},
                });
                yield Ok::<Bytes, Infallible>(anthropic_sse_event("content_block_delta", &delta));
            }
            yield Ok::<Bytes, Infallible>(anthropic_sse_event(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": tool_index}),
            ));
        }

        // `--anthropic-split-usage` (pin flag): message_delta carries
        // output_tokens only; the default carries the cumulative usage object.
        let delta_usage = if state.config.anthropic_split_usage {
            json!({"output_tokens": ctx.usage.completion_tokens})
        } else {
            anthropic_stream_usage(
                cache_input,
                cache_read,
                cache_creation,
                ctx.usage.completion_tokens as u64,
            )
        };
        yield Ok::<Bytes, Infallible>(anthropic_sse_event(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                "usage": delta_usage,
            }),
        ));
        // Mirror the other streaming routes: `mark_finished()` before the
        // terminal `message_stop`.
        disconnect_guard.mark_finished();
        yield Ok::<Bytes, Infallible>(anthropic_sse_event(
            "message_stop",
            &json!({"type": "message_stop"}),
        ));

        let latency = ctx.start.elapsed();
        let prefill = first_emit
            .map(|at| at.duration_since(ctx.start))
            .unwrap_or(std::time::Duration::ZERO);
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            &endpoint,
            &ctx.model,
            latency.as_secs_f64(),
            &ctx.usage,
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(&endpoint);
    }
}

fn text_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    endpoint: String,
    include_usage: bool,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let labeled = state.recorder.labeled(&endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);
        // Client-disconnect cancellation + metric (oracle `finally: cancel()`).
        let mut disconnect_guard = StreamDisconnectGuard::new(&state, &ctx);

        if ctx.latency_sim.is_fast() {
            let n = ctx.tokenized.tokens.len();
            if n > 0 {
                state.recorder.record_zero_ttft_and_itls(&labeled, n - 1);
                state.recorder.record_streamed_tokens_fast(&labeled, n as u64);
            }
            let body = render_text_fast_body(&ctx, include_usage);
            yield Ok::<Bytes, Infallible>(body);

            let latency = ctx.start.elapsed();
            let info = LLMLatencyInfo {
                e2e: latency,
                prefill: std::time::Duration::ZERO,
                decode: latency,
            };
            state.recorder.record_llm_success(
                &endpoint, &ctx.model, latency.as_secs_f64(), &ctx.usage, &info,
            );
            disconnect_guard.mark_finished();
            state.recorder.record_llm_inflight_end(&ctx.model);
            state.recorder.record_request_end(&endpoint);
            return;
        }

        let num = ctx.tokenized.tokens.len();
        // OpenAI requires a constant `created` value across one stream.
        let created = created_secs();
        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;
        if ctx.continuous_usage_stats || ctx.first_chunk_tokens > 1 || ctx.spec_decode_flavor == crate::config::SpecDecodeFlavor::Trtllm {
            let mut group_start = 0;
            let first_group_end = ctx.first_chunk_tokens.min(num);
            while group_start < num {
                let group_end = if group_start == 0 {
                    first_group_end
                } else {
                    group_start + 1
                };
                for index in group_start..group_end {
                    let emit_at = ctx.latency_sim.wait_for_index(index).await;
                    if first_emit.is_none() {
                        first_emit = Some(emit_at);
                        let ttft = emit_at.duration_since(ctx.start);
                        state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
                    } else if let Some(last) = last_emit {
                        let itl = emit_at.duration_since(last);
                        state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
                    }
                    last_emit = Some(emit_at);
                    state.recorder.record_streamed_token_fast(&labeled);
                }
                let content = ctx.tokenized.tokens[group_start..group_end].concat();
                yield Ok::<Bytes, Infallible>(text_generated_sse(
                    &ctx,
                    created,
                    TextChoiceDelta {
                        index: 0,
                        text: &content,
                        finish_reason: (group_end == num).then_some(ctx.tokenized.finish_reason),
                    },
                    group_end,
                ));
                group_start = group_end;
            }
        } else {
            // Middle-token frames share a byte-identical envelope; only the last
            // frame carries `finish_reason`, so it keeps full serialization.
            let mid_prefix = text_stream_mid_prefix(&ctx, created);
            for (i, token) in ctx.tokenized.tokens.iter().enumerate() {
                let emit_at = ctx.latency_sim.wait_for_index(i).await;
                if first_emit.is_none() {
                    first_emit = Some(emit_at);
                    let ttft = emit_at.duration_since(ctx.start);
                    state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
                } else if let Some(last) = last_emit {
                    let itl = emit_at.duration_since(last);
                    state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
                }
                last_emit = Some(emit_at);
                state.recorder.record_streamed_token_fast(&labeled);
                if i + 1 == num {
                    let chunk = TextStreamChunk {
                        id: &ctx.request_id,
                        object: "text_completion",
                        created,
                        model: &ctx.model,
                        choices: [TextChoiceDelta {
                            index: 0,
                            text: token.as_str(),
                            finish_reason: Some(ctx.tokenized.finish_reason),
                        }],
                    };
                    yield Ok::<Bytes, Infallible>(sse_chunk_ser(&chunk));
                } else {
                    yield Ok::<Bytes, Infallible>(text_stream_mid_frame(&mid_prefix, token));
                }
            }
        }
        if let Some(frame) = sglang_stream_sse(&ctx, created, "text_completion") {
            yield Ok::<Bytes, Infallible>(frame);
        }
        if include_usage {
            let usage_chunk = TextStreamUsageChunk {
                id: &ctx.request_id,
                object: "text_completion",
                created,
                model: &ctx.model,
                choices: [],
                usage: &ctx.usage,
                metrics: spec_decode_metrics(&ctx),
            };
            yield Ok::<Bytes, Infallible>(sse_chunk_ser(&usage_chunk));
        }
        // Mirror the oracle: `mark_finished()` before the terminal `[DONE]`.
        disconnect_guard.mark_finished();
        yield Ok::<Bytes, Infallible>(sse_done());

        let latency = ctx.start.elapsed();
        let prefill = first_emit
            .map(|t| t.duration_since(ctx.start))
            .unwrap_or(std::time::Duration::ZERO);
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            &endpoint, &ctx.model, latency.as_secs_f64(), &ctx.usage, &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(&endpoint);
    }
}

fn tgi_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    endpoint: String,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let labeled = state.recorder.labeled(&endpoint, &ctx.model);
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &ctx.model);
        // Client-disconnect cancellation + metric (oracle `finally: cancel()`).
        let mut disconnect_guard = StreamDisconnectGuard::new(&state, &ctx);

        if ctx.latency_sim.is_fast() {
            let n = ctx.tokenized.tokens.len();
            if n > 0 {
                state.recorder.record_zero_ttft_and_itls(&labeled, n - 1);
                state.recorder.record_streamed_tokens_fast(&labeled, n as u64);
            }
            let body = render_tgi_fast_body(&ctx);
            yield Ok::<Bytes, Infallible>(body);
            let latency = ctx.start.elapsed();
            disconnect_guard.mark_finished();
            state.recorder.record_tgi_success(&endpoint, &ctx.usage, latency.as_secs_f64());
            state.recorder.record_request_end(&endpoint);
            return;
        }

        let num = ctx.tokenized.tokens.len();
        let mut last_emit: Option<Instant> = None;
        for (i, token_text) in ctx.tokenized.tokens.iter().enumerate() {
            let emit_at = ctx.latency_sim.wait_for_index(i).await;
            if i == 0 {
                let ttft = emit_at.duration_since(ctx.start);
                state.recorder.record_ttft_fast(&labeled, ttft.as_secs_f64());
            } else if let Some(last) = last_emit {
                let itl = emit_at.duration_since(last);
                state.recorder.record_itl_fast(&labeled, itl.as_secs_f64());
            }
            last_emit = Some(emit_at);
            state.recorder.record_streamed_token_fast(&labeled);
            let generated = if i + 1 == num { Some(ctx.tokenized.content()) } else { None };
            let chunk = TgiStreamChunk {
                index: i,
                token: TgiStreamToken {
                    id: i,
                    text: token_text.as_str(),
                    logprob: -0.1,
                    special: false,
                },
                generated_text: generated,
            };
            yield Ok::<Bytes, Infallible>(sse_chunk_ser(&chunk));
        }
        // The oracle marks finished at the terminal token.
        disconnect_guard.mark_finished();
        let latency = ctx.start.elapsed();
        state.recorder.record_tgi_success(&endpoint, &ctx.usage, latency.as_secs_f64());
        state.recorder.record_request_end(&endpoint);
    }
}

fn image_stream(
    state: Arc<AppState>,
    ctx: RequestCtx,
    req: ImageGenerationRequest,
    n: u32,
    endpoint: String,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    async_stream::stream! {
        state.recorder.record_request_start(&endpoint, &req.model);
        state.recorder.record_llm_inflight_start(&req.model);
        let per_image = (ctx.tokenized.count() / n.max(1) as usize).max(1);
        let mut first_emit: Option<Instant> = None;
        for i in 0..n {
            let (prefill_i, _decode_i) = ctx.latency_sim.wait_for_tokens(per_image).await;
            if first_emit.is_none() {
                first_emit = Some(ctx.start + prefill_i);
            }
            let mut chunk = json!({
                "b64_json": mock_jpeg_b64(&req.prompt, i),
                "partial_image_index": i,
            });
            if let Some(size) = &req.size {
                chunk["size"] = Value::String(size.clone());
            }
            if let Some(quality) = &req.quality {
                chunk["quality"] = Value::String(quality.clone());
            }
            yield Ok::<Bytes, Infallible>(sse_chunk(&chunk));
        }
        yield Ok::<Bytes, Infallible>(sse_done());

        let latency = ctx.start.elapsed();
        let prefill = first_emit
            .map(|t| t.duration_since(ctx.start))
            .unwrap_or(std::time::Duration::ZERO);
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            &endpoint, &req.model, latency.as_secs_f64(), &ctx.usage, &info,
        );
        state.recorder.record_llm_inflight_end(&req.model);
        state.recorder.record_request_end(&endpoint);
    }
}

/// Render a Prometheus exposition body, honoring `--openmetrics`: when set, the
/// body is converted to OpenMetrics text (with `# EOF` and suffix-less counter
/// families) and served with the OpenMetrics content-type, matching the vLLM
/// Rust frontend; otherwise classic `text/plain; version=0.0.4`.
fn metrics_response(state: &AppState, mut body: Vec<u8>) -> Response {
    // The pinned oracle emits prometheus_client's CONTENT_TYPE_LATEST on
    // every metrics route (`text/plain; version=1.0.0; charset=utf-8`) and,
    // with prometheus_client's `_use_created` default, a `_created` gauge
    // family after each counter/histogram/summary family.
    let created_epoch = state
        .start_wallclock
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    crate::prom::apply_prometheus_client_shape(&mut body, created_epoch);
    let content_type = if state.config.openmetrics {
        crate::prom::to_openmetrics(&mut body);
        crate::prom::OPENMETRICS_CONTENT_TYPE
    } else {
        "text/plain; version=1.0.0; charset=utf-8"
    };
    ok_response(content_type, Body::from(body))
}

pub async fn reset_prefix_cache(State(state): State<Arc<AppState>>) -> StatusCode {
    state.reset_prefix_cache();
    StatusCode::OK
}

pub async fn start_profile(State(state): State<Arc<AppState>>) -> StatusCode {
    state.profiler_state().note_start();
    StatusCode::OK
}

pub async fn stop_profile(State(state): State<Arc<AppState>>) -> StatusCode {
    state.profiler_state().note_stop();
    StatusCode::OK
}

pub async fn aiperf_mock_metrics(State(state): State<Arc<AppState>>) -> Response {
    state
        .recorder
        .metrics
        .aiperf
        .SERVER_UPTIME_SECONDS
        .set(state.uptime_secs());
    let mut body = crate::prom::encode(&state.recorder.metrics.aiperf.registry);
    // Accuracy metrics are not registered collectors, so append them to the
    // Prometheus exposition after encoding the registry.
    if state.accuracy.is_some() {
        crate::prom::append_accuracy_metrics(&mut body, &state.accuracy_live.snapshot());
    }
    metrics_response(&state, body)
}

/// `GET /accuracy` — the live accuracy tally for the current run: how many
/// prompt-matched requests the mock has actually answered, and how many of
/// those correctly (`correct / matched`). Returns `{"enabled": false}` when the
/// accuracy dataset mode is off.
pub async fn accuracy_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match &state.accuracy {
        None => Json(json!({ "enabled": false })),
        Some(ds) => {
            let snap = state.accuracy_live.snapshot();
            Json(json!({
                "enabled": true,
                "config": {
                    "format": state.config.accuracy_format,
                    "correct_rate": state.config.accuracy_correct_rate,
                    "cot_rate": state.config.accuracy_cot_rate,
                    "adversarial_rate": state.config.accuracy_adversarial_rate,
                    "reasoning_field": state.config.accuracy_reasoning_field,
                    "dataset_rows": ds.len(),
                },
                "matched": snap.matched,
                "correct": snap.correct,
                "incorrect": snap.incorrect,
                "accuracy": snap.accuracy,
                "unmatched": snap.unmatched,
                "adversarial": snap.adversarial,
                "cot": snap.cot,
                "tasks": snap.tasks,
            }))
        }
    }
}

pub async fn vllm_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.vllm.registry);
    metrics_response(&state, body)
}

pub async fn sglang_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.sglang.registry);
    metrics_response(&state, body)
}

pub async fn trtllm_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.trtllm.registry);
    metrics_response(&state, body)
}

pub async fn dynamo_frontend_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.dynamo_frontend.registry);
    metrics_response(&state, body)
}

pub async fn dynamo_prefill_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.dynamo_prefill.registry);
    metrics_response(&state, body)
}

pub async fn dynamo_decode_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::prom::encode(&state.recorder.metrics.dynamo_decode.registry);
    metrics_response(&state, body)
}

fn dcgm_response(state: &AppState, idx: usize) -> Result<Response, AppError> {
    state.dcgm.record_scrape();
    let faker = state.dcgm.get(idx).ok_or(AppError {
        status: StatusCode::NOT_FOUND,
        message: "Invalid DCGM instance".to_string(),
        retry_after: None,
    })?;
    let body = faker.generate();
    // The pin's PlainTextResponse gains a charset from Starlette
    // (`text/plain; charset=utf-8`); match it.
    Ok(ok_response("text/plain; charset=utf-8", Body::from(body)))
}

pub async fn dcgm_metrics_1(State(state): State<Arc<AppState>>) -> AppResult<Response> {
    dcgm_response(&state, 0)
}

pub async fn dcgm_metrics_2(State(state): State<Arc<AppState>>) -> AppResult<Response> {
    dcgm_response(&state, 1)
}

/// `GET /node_exporter/metrics` — fake node-exporter exposition.
/// Structural parity with the oracle's default mix: families, `# TYPE`
/// declarations (including the untyped set and the missing-TYPE quirk), label
/// sets, and per-scrape drift. Values are not cross-implementation
/// comparable beyond the deterministic ones; see `node_exporter.rs`.
pub async fn node_exporter_metrics(State(state): State<Arc<AppState>>) -> Response {
    // The pinned oracle's CONTENT_TYPE_LATEST (prometheus_client).
    ok_response(
        "text/plain; version=1.0.0; charset=utf-8",
        Body::from(state.node_exporter.render()),
    )
}

/// Maximum input bytes retained for one multipart text field.
///
/// The router lifts axum's framing limit (`DefaultBodyLimit::disable()`) so large
/// uploads reach their handlers. Files and unknown fields are discarded chunk
/// by chunk without a size ceiling: their length does not size an allocation.
/// Named text fields such as `prompt` and `model` are retained, so their bytes
/// are bounded before extending the collection buffer.
const MAX_MULTIPART_TEXT_BYTES: usize = 64 * 1024 * 1024;

/// Why one multipart part could not be drained.
#[derive(Debug)]
enum PartDrainError {
    /// The part carried more than the configured limit.
    TooLarge { limit: usize },
    /// The multipart stream itself failed.
    Malformed(String),
}

impl PartDrainError {
    fn into_app_error(self) -> AppError {
        match self {
            Self::TooLarge { limit } => AppError {
                status: StatusCode::PAYLOAD_TOO_LARGE,
                message: format!("multipart part exceeds the maximum of {limit} bytes"),
                retry_after: None,
            },
            Self::Malformed(error) => AppError {
                status: StatusCode::BAD_REQUEST,
                message: format!("invalid multipart body: {error}"),
                retry_after: None,
            },
        }
    }
}

/// Drain one multipart part, counting its bytes as they arrive.
///
/// A retained sink carries its allocation bound alongside the buffer; it is
/// checked before every extension. With no sink, chunks are counted and
/// discarded without imposing a size ceiling. Generic over the chunk stream
/// so both behaviors are unit-testable without building an axum `Field`.
async fn drain_part<S, E>(
    parts: S,
    mut sink: Option<(&mut Vec<u8>, usize)>,
) -> Result<usize, PartDrainError>
where
    S: Stream<Item = Result<Bytes, E>>,
    E: std::fmt::Display,
{
    futures::pin_mut!(parts);
    let mut total = 0usize;
    while let Some(item) = parts.next().await {
        let chunk = item.map_err(|e| PartDrainError::Malformed(e.to_string()))?;
        total = total.saturating_add(chunk.len());
        if let Some((sink, limit)) = sink.as_mut() {
            if total > *limit {
                return Err(PartDrainError::TooLarge { limit: *limit });
            }
            sink.extend_from_slice(&chunk);
        }
    }
    Ok(total)
}

/// Drain one multipart upload or unknown field, never collecting it.
async fn drain_multipart_field(field: axum::extract::multipart::Field<'_>) -> AppResult<usize> {
    drain_part(field, None)
        .await
        .map_err(PartDrainError::into_app_error)
}

/// Read one retained multipart text field under its allocation bound.
///
/// `field.text()` would collect the whole part first, which is the unbounded
/// allocation this bound exists to prevent; this drains and collects in one
/// pass, refusing past `limit`.
async fn read_multipart_text(
    field: axum::extract::multipart::Field<'_>,
    limit: usize,
) -> AppResult<String> {
    let charset = field
        .content_type()
        .and_then(|content_type| content_type.parse::<mime::Mime>().ok())
        .and_then(|mime| {
            mime.get_param(mime::CHARSET)
                .map(|value| value.as_str().to_owned())
        });
    let mut buf = Vec::new();
    drain_part(field, Some((&mut buf, limit)))
        .await
        .map_err(PartDrainError::into_app_error)?;
    Ok(decode_multipart_text(&buf, charset.as_deref()))
}

/// Decode a bounded text field exactly as multer's `Field::text()` does:
/// the declared charset wins, an absent or unknown charset falls back to UTF-8,
/// and decoding sniffs a BOM and replaces malformed sequences.
fn decode_multipart_text(bytes: &[u8], charset: Option<&str>) -> String {
    let encoding = charset
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    encoding.decode(bytes).0.into_owned()
}

#[cfg(test)]
mod multipart_part_bound_tests {
    use super::*;

    /// A synthetic chunk stream: each entry is one `Ok` chunk of that length.
    fn chunks(sizes: &[usize]) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
        let items: Vec<Result<Bytes, std::io::Error>> = sizes
            .iter()
            .map(|size| Ok(Bytes::from(vec![b'x'; *size])))
            .collect();
        futures::stream::iter(items)
    }

    #[tokio::test]
    async fn a_retained_part_exactly_at_the_limit_is_accepted() {
        let mut buf = Vec::new();
        assert_eq!(
            drain_part(chunks(&[4, 6]), Some((&mut buf, 10)))
                .await
                .unwrap(),
            10
        );
        assert_eq!(buf.len(), 10);
    }

    #[tokio::test]
    async fn a_retained_part_one_byte_over_the_limit_is_a_413() {
        let mut buf = Vec::new();
        let error = drain_part(chunks(&[4, 7]), Some((&mut buf, 10)))
            .await
            .unwrap_err();
        assert_eq!(error.into_app_error().status, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn discarded_parts_have_no_retention_limit_and_keep_exact_counts() {
        assert_eq!(drain_part(chunks(&[3, 8, 100]), None).await.unwrap(), 111);
    }

    #[tokio::test]
    async fn a_malformed_part_stream_is_a_400() {
        let stream = futures::stream::iter(vec![Err::<Bytes, _>(std::io::Error::other("boom"))]);
        let error = drain_part(stream, None).await.unwrap_err();
        assert_eq!(error.into_app_error().status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn the_text_sink_collects_every_byte_within_the_limit() {
        let mut buf = Vec::new();
        let total = drain_part(chunks(&[3, 4]), Some((&mut buf, 10)))
            .await
            .unwrap();
        assert_eq!(total, 7);
        assert_eq!(buf, b"xxxxxxx".to_vec());
    }

    #[tokio::test]
    async fn the_text_sink_never_collects_past_the_limit() {
        let mut buf = Vec::new();
        let error = drain_part(chunks(&[3, 8]), Some((&mut buf, 10)))
            .await
            .unwrap_err();
        assert_eq!(error.into_app_error().status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(
            buf.len() <= 10,
            "the sink must never exceed the limit: {}",
            buf.len()
        );
    }

    #[test]
    fn text_decoding_preserves_multer_charset_bom_and_replacement_semantics() {
        assert_eq!(
            decode_multipart_text(b"c\x61f\xe9", Some("iso-8859-1")),
            "c\u{61}f\u{e9}"
        );
        assert_eq!(
            decode_multipart_text(b"c\x61f\xe9", None),
            "c\u{61}f\u{fffd}"
        );
        assert_eq!(
            decode_multipart_text(b"c\x61f\xe9", Some("not-a-charset")),
            "c\u{61}f\u{fffd}"
        );
        assert_eq!(
            decode_multipart_text(b"\xef\xbb\xbfbounded", Some("iso-8859-1")),
            "bounded"
        );
        assert_eq!(
            decode_multipart_text(b"\xff\xfeh\0i\0", Some("utf-8")),
            "hi"
        );
    }
}

/// Accepts OpenAI-compatible multipart image edits and returns synthetic JPEGs.
///
/// Mirrors the oracle handler: `image` or `url` is
/// required (422 with the oracle's detail body otherwise), the drained upload
/// size is echoed as `input_image_bytes`, and
/// `size`/`num_inference_steps`/`guidance_scale`/`true_cfg_scale`/`seed`
/// pass through.
pub async fn image_edit(
    State(state): State<Arc<AppState>>,
    mut multipart: axum::extract::Multipart,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/images/edits";
    let start = Instant::now();

    let mut prompt = String::from("edit");
    let mut model = String::from("mock-model");
    let mut n: u32 = 1;
    let mut response_format = String::from("b64_json");
    let mut size: Option<String> = None;
    let mut num_inference_steps: Option<u64> = None;
    let mut guidance_scale: Option<f64> = None;
    let mut true_cfg_scale: Option<f64> = None;
    let mut seed: Option<u64> = None;
    let mut image_bytes: Option<usize> = None;
    let mut has_url = false;

    loop {
        let Some(field) = multipart
            .next_field()
            .await
            .map_err(|error| PartDrainError::Malformed(error.to_string()).into_app_error())?
        else {
            break;
        };
        match field.name() {
            Some("prompt") => {
                prompt = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("model") => {
                model = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("n") => {
                let value = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
                // Parse wider than `u32` first so a syntactically valid but
                // out-of-range count (e.g. `4294967296`) reports the range
                // error, not the syntax error, and a negative or overflowing
                // value is refused before it can size the response vector.
                let parsed: i128 = value.parse().map_err(|_| invalid_image_count_syntax())?;
                n = u32::try_from(parsed).map_err(|_| invalid_image_count())?;
            }
            Some("response_format") => {
                response_format = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("size") => {
                size = Some(read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?);
            }
            Some("num_inference_steps") => {
                num_inference_steps = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .ok();
            }
            Some("guidance_scale") => {
                guidance_scale = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .ok();
            }
            Some("true_cfg_scale") => {
                true_cfg_scale = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .ok();
            }
            Some("seed") => {
                seed = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .ok();
            }
            Some("image") => {
                image_bytes = Some(drain_multipart_field(field).await?);
            }
            Some("url") => {
                read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
                has_url = true;
            }
            _ => {
                // Unknown fields must be consumed before advancing. Discard
                // their chunks without retaining a request-sized allocation.
                drain_multipart_field(field).await?;
            }
        }
    }

    reject_too_many_images(n)?;

    // Oracle parity: the real API requires an input image.
    if image_bytes.is_none() && !has_url {
        return Ok((
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail": "Field 'image' or 'url' is required"})),
        )
            .into_response());
    }

    let mock_chat = ChatCompletionRequest {
        model: model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(prompt.clone()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("img", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &model);
    state.recorder.record_llm_inflight_start(&model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };

    let mut data: Vec<Value> = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut chunk = json!({ "b64_json": mock_jpeg_b64(&prompt, i) });
        if response_format == "url" {
            chunk["url"] = Value::String(format!("https://mock.image.url/{i}"));
        }
        data.push(chunk);
    }
    let mut body = json!({
        "created": created_secs(),
        "data": data,
    });
    if let Some(size) = &size {
        body["size"] = Value::String(size.clone());
    }
    body["usage"] = crate::wire_json::to_value(&ctx.usage);
    body["input_image_bytes"] = json!(image_bytes.unwrap_or(0));
    if let Some(steps) = num_inference_steps {
        body["num_inference_steps"] = json!(steps);
    }
    if let Some(scale) = guidance_scale {
        body["guidance_scale"] = json!(scale);
    }
    if let Some(scale) = true_cfg_scale {
        body["true_cfg_scale"] = json!(scale);
    }
    if let Some(seed) = seed {
        body["seed"] = json!(seed);
    }

    state
        .recorder
        .record_llm_success(endpoint, &model, latency.as_secs_f64(), &ctx.usage, &info);
    state.recorder.record_llm_inflight_end(&model);
    state.recorder.record_request_end(endpoint);

    Ok(Json(body).into_response())
}

/// Accept a transcription multipart request and return deterministic text.
///
/// Mirrors the oracle handler: the upload is drained and
/// its size echoed as `input_audio_bytes`, generation latency-simulates from
/// the fixed "transcribe" prompt, and usage carries the oracle's shape with
/// `prompt_tokens` forced to 0 (audio input is not token-billed).
pub async fn audio_transcription(
    State(state): State<Arc<AppState>>,
    mut multipart: axum::extract::Multipart,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/audio/transcriptions";
    let start = Instant::now();
    let mut model = String::from("mock-model");
    let mut file_bytes: Option<usize> = None;
    let mut language: Option<String> = None;
    let mut temperature: Option<f64> = None;
    // Repeated `timestamp_granularities[]` parts arrive as one field per
    // element; collect them in wire order and echo them back.
    let mut timestamp_granularities: Vec<String> = Vec::new();
    loop {
        let Some(field) = multipart
            .next_field()
            .await
            .map_err(invalid_audio_multipart)?
        else {
            break;
        };
        match field.name() {
            Some("file") => {
                file_bytes = Some(drain_multipart_field(field).await?);
            }
            Some("model") => {
                model = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("language") => {
                language = Some(read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?);
            }
            Some("temperature") => {
                let value = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
                temperature = value.parse::<f64>().ok();
            }
            Some("timestamp_granularities[]") => {
                let value = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
                timestamp_granularities.push(value);
            }
            _ => {
                drain_multipart_field(field).await?;
            }
        }
    }
    // Stricter than the oracle (which accepts empty uploads with
    // `input_audio_bytes: 0`): a missing or empty file is a client error.
    // Recorded as an accepted divergence.
    let Some(input_audio_bytes) = file_bytes.filter(|count| *count > 0) else {
        return Err(AppError {
            status: StatusCode::BAD_REQUEST,
            message: "file is required".into(),
            retry_after: None,
        });
    };

    // Transcription is not a reasoning task, and this handler serializes only
    // the content tokens as `text`. A reasoning-capable model's default
    // reasoning spend (250 tokens) exceeds the small "transcribe" prompt's
    // total budget (16), so leaving reasoning unset would consume the whole
    // budget and emit `text: ""`. Request `none` explicitly so the content
    // budget is preserved; other endpoints keep their model-driven default.
    let mock_chat = ChatCompletionRequest {
        model: model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String("transcribe".to_string()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: Some(ReasoningEffort::None),
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("aud", &req_gen, endpoint, start, &state);

    state.recorder.record_request_start(endpoint, &model);
    state.recorder.record_llm_inflight_start(&model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };

    let completion_tokens = ctx.tokenized.count() as u64;
    let mut body = json!({
        "text": ctx.tokenized.content(),
        "input_audio_bytes": input_audio_bytes,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": completion_tokens,
            "total_tokens": completion_tokens,
        },
    });
    if let Some(language) = language {
        body["language"] = Value::String(language);
    }
    if let Some(temperature) = temperature {
        body["temperature"] = json!(temperature);
    }
    if !timestamp_granularities.is_empty() {
        body["timestamp_granularities"] = json!(timestamp_granularities);
    }

    state
        .recorder
        .record_llm_success(endpoint, &model, latency.as_secs_f64(), &ctx.usage, &info);
    state.recorder.record_llm_inflight_end(&model);
    state.recorder.record_request_end(endpoint);

    Ok(Json(body).into_response())
}

fn invalid_audio_multipart(error: impl std::fmt::Display) -> AppError {
    AppError {
        status: StatusCode::BAD_REQUEST,
        message: format!("invalid audio multipart: {error}"),
        retry_after: None,
    }
}

// ── Video generation ─────────────────────────────────────────────────────

/// Accept a video-generation multipart submit and return a queued job id.
pub async fn video_generation_submit(
    State(state): State<Arc<AppState>>,
    mut multipart: axum::extract::Multipart,
) -> AppResult<Response> {
    if let Some(e) = maybe_inject_error(&state) {
        return Err(e);
    }
    let endpoint = "/v1/videos";

    let mut prompt = String::new();
    let mut model = String::from("mock-model");
    let mut size: Option<String> = None;
    let mut seconds: Option<f64> = None;
    let mut quality: Option<String> = None;
    let mut n: u32 = 1;

    loop {
        let Some(field) = multipart
            .next_field()
            .await
            .map_err(|error| PartDrainError::Malformed(error.to_string()).into_app_error())?
        else {
            break;
        };
        match field.name() {
            Some("prompt") => {
                prompt = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("model") => {
                model = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?;
            }
            Some("size") => {
                size = Some(read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?);
            }
            Some("seconds") => {
                seconds = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .ok();
            }
            Some("quality") => {
                quality = Some(read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES).await?);
            }
            Some("n") => {
                // Retain the parsed count with the job, but bound its source
                // text like every other retained text field.
                n = read_multipart_text(field, MAX_MULTIPART_TEXT_BYTES)
                    .await?
                    .parse()
                    .unwrap_or(1);
            }
            _ => {
                drain_multipart_field(field).await?;
            }
        }
    }

    if prompt.is_empty() {
        return Err(AppError {
            status: StatusCode::BAD_REQUEST,
            message: "prompt is required".into(),
            retry_after: None,
        });
    }

    let job_id = format!("vid-{}", state.video_jobs.lock().len() + 1);
    let job = crate::state::VideoJob::new(
        job_id.clone(),
        prompt,
        model.clone(),
        size.clone(),
        seconds,
        quality.clone(),
        n,
    );

    state.recorder.record_request_start(endpoint, &model);

    state.video_jobs.lock().insert(job_id.clone(), job);

    Ok((
        StatusCode::CREATED,
        Json(json!({"id": job_id, "status": "queued"})),
    )
        .into_response())
}

/// Poll a video-generation job by id.
///
/// Progress is wall-clock-driven against a generation target derived from
/// the submit parameters: output duration × resolution factor × quality
/// tier × prompt complexity. See `compute_generation_target_seconds`.
pub async fn video_generation_poll(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    headers: axum::http::HeaderMap,
) -> AppResult<Response> {
    let endpoint = "/v1/videos";
    let start = Instant::now();

    let (
        job_submitted_at,
        job_model,
        job_prompt,
        job_size,
        job_seconds,
        job_quality,
        generation_target,
        is_error_checked,
        poll_count,
    ) = {
        let mut jobs = state.video_jobs.lock();
        let Some(job) = jobs.get_mut(&id) else {
            return Err(AppError {
                status: StatusCode::NOT_FOUND,
                message: format!("video job {id} not found"),
                retry_after: None,
            });
        };
        let count = job.polls.fetch_add(1, Ordering::SeqCst);
        let submitted_at = job.submitted_at;
        let model = job.model.clone();
        let prompt = job.prompt.clone();
        let size = job.size.clone();
        let seconds = job.seconds;
        let quality = job.quality.clone();
        let target = job.generation_target_seconds;
        let error_checked = job.error_checked;
        drop(jobs);
        (
            submitted_at,
            model,
            prompt,
            size,
            seconds,
            quality,
            target,
            error_checked,
            count,
        )
    };

    let elapsed = job_submitted_at.elapsed().as_secs_f64();
    let progress = ((elapsed / generation_target) * 100.0).clamp(0.0, 99.0) as u32;

    if elapsed < generation_target {
        // Job still in progress — proportional progress based on wall-clock.
        return Ok(Json(json!({
            "id": id,
            "status": "in_progress",
            "progress": progress,
        }))
        .into_response());
    }

    // Job is ready. Run error injection exactly once on the
    // transition to completed.
    if !is_error_checked
        && poll_count > 0
        && let Some(e) = maybe_inject_video_error(&state)
    {
        // Mark error-checked so we don't re-inject on subsequent polls.
        if let Some(job) = state.video_jobs.lock().get_mut(&id) {
            job.error_checked = true;
        }
        return Err(e);
    }
    if let Some(job) = state.video_jobs.lock().get_mut(&id) {
        job.error_checked = true;
    }

    // Run latency simulation on the prompt, as if rendering the video
    // consumed the same compute as token generation.
    let mock_chat = ChatCompletionRequest {
        model: job_model.clone(),
        messages: vec![Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content: Value::String(job_prompt.clone()),
        }],
        stream: false,
        stream_options: None,
        max_tokens: None,
        max_completion_tokens: None,
        ignore_eos: false,
        min_tokens: None,
        reasoning_effort: None,
        priority: None,
        mock_first_chunk_tokens: 1,
        return_token_ids: false,
        tools: None,
        nvext: None,
        return_spec_tokens_details: false,
    };
    let req_gen = GenRequest::Chat(&mock_chat);
    let ctx = RequestCtx::build("vid", &req_gen, endpoint, start, &state);

    state.recorder.record_llm_inflight_start(&job_model);
    let (prefill, _decode) = ctx.latency_sim.wait_for_tokens(ctx.tokenized.count()).await;
    let latency = start.elapsed();
    let info = LLMLatencyInfo {
        e2e: latency,
        prefill,
        decode: latency.saturating_sub(prefill),
    };
    // The completed poll presents an absolute content URL derived from the
    // request authority: the derived form keeps this fixture's download path
    // same-origin. Without a usable Host the relative form is emitted; the
    // client joins it onto the poll URL.
    let content_url = match headers
        .get(axum::http::header::HOST)
        .and_then(|value| value.to_str().ok())
    {
        Some(authority)
            if !authority.is_empty() && authority.bytes().all(|byte| byte.is_ascii_graphic()) =>
        {
            format!("http://{authority}/v1/videos/{id}/content")
        }
        _ => format!("/v1/videos/{id}/content"),
    };

    let mut body = json!({
        "id": id,
        "status": "completed",
        "progress": 100,
        "url": content_url,
        "inference_time_s": 0.25,
        "peak_memory_mb": 512.0,
        "model": job_model,
    });
    if let Some(size) = &job_size {
        body["size"] = Value::String(size.clone());
    }
    if let Some(seconds) = job_seconds {
        body["seconds"] = json!(seconds);
    }
    if let Some(quality) = &job_quality {
        body["quality"] = Value::String(quality.clone());
    }
    body["usage"] = crate::wire_json::to_value(&ctx.usage);

    state.recorder.record_llm_success(
        endpoint,
        &job_model,
        latency.as_secs_f64(),
        &ctx.usage,
        &info,
    );
    state.recorder.record_llm_inflight_end(&job_model);
    state.recorder.record_request_end(endpoint);

    Ok(Json(body).into_response())
}

/// Serve deterministic video bytes for a completed job's content URL.
pub async fn video_generation_content(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> AppResult<Response> {
    let job_exists = state.video_jobs.lock().contains_key(&id);
    if !job_exists {
        return Err(AppError {
            status: StatusCode::NOT_FOUND,
            message: format!("video job {id} not found"),
            retry_after: None,
        });
    }
    Ok(([(header::CONTENT_TYPE, "video/mp4")], mock_mp4_bytes(&id)).into_response())
}

/// Deterministic minimal valid MP4 container bytes.
///
/// A 1×1 black frame in a single-index MP4 with ftyp + moov atoms.
/// Bytes are deterministic per job id via BLAKE3 hashing into the sample
/// data, so content is distinguishable across jobs.
fn mock_mp4_bytes(job_id: &str) -> Vec<u8> {
    let mut hasher = Blake2s256::new();
    hasher.update(job_id.as_bytes());
    let digest = hasher.finalize();

    // Sample data: 16 bytes of hash-derived "media" in the mdat box.
    let sample = &digest[..16];

    // Build a minimal fragmented MP4 (ftyp + moov + mdat).
    // Box layout: [size:4][type:4][payload]
    let mut mp4 = Vec::with_capacity(256);

    // ftyp box: file type compatibility — "isom" + minor version 0 + brands
    let ftyp_payload = b"isom\x00\x00\x00\x00isomiso2mp41";
    let ftyp_size = 8 + ftyp_payload.len();
    mp4.extend_from_slice(&(ftyp_size as u32).to_be_bytes());
    mp4.extend_from_slice(b"ftyp");
    mp4.extend_from_slice(ftyp_payload);

    // moov box header — size computed after payload
    let moov_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"moov");

    // mvhd box: movie header (version 0)
    const MVHD_PAYLOAD_LEN: usize = 108;
    mp4.extend_from_slice(&((8 + MVHD_PAYLOAD_LEN) as u32).to_be_bytes());
    mp4.extend_from_slice(b"mvhd");
    mp4.extend_from_slice(&[0u8; MVHD_PAYLOAD_LEN]); // zeroed mvhd
    // Patch mvhd timescale at offset 20 (byte 12 of payload = 1000)
    let mvhd_payload_offset = mp4.len() - MVHD_PAYLOAD_LEN;
    mp4[mvhd_payload_offset + 12..mvhd_payload_offset + 16].copy_from_slice(&1000u32.to_be_bytes());

    // tkhd box: track header (version 0, 92 bytes payload, flags=7)
    let tkhd_payload_len = 92;
    mp4.extend_from_slice(&(8 + tkhd_payload_len as u32).to_be_bytes());
    mp4.extend_from_slice(b"tkhd");
    mp4.extend_from_slice(&[0u8; 1]); // version
    mp4.extend_from_slice(&[0u8, 0u8, 7u8]); // flags = track_enabled | in_movie | in_preview
    mp4.extend_from_slice(&[0u8; 88]); // zeroed remainder

    // mdia box
    let mdia_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"mdia");

    // mdhd box: media header (version 0, 32 bytes)
    mp4.extend_from_slice(&(8 + 32u32).to_be_bytes());
    mp4.extend_from_slice(b"mdhd");
    mp4.extend_from_slice(&[0u8; 32]);
    // Patch mdhd timescale at byte 12 of payload
    let mdhd_payload_offset = mp4.len() - 32;
    mp4[mdhd_payload_offset + 12..mdhd_payload_offset + 16].copy_from_slice(&1000u32.to_be_bytes());

    // hdlr box: handler reference ("vide")
    let hdlr_payload = b"vide\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00VideoHandler\x00";
    mp4.extend_from_slice(&(8 + hdlr_payload.len() as u32).to_be_bytes());
    mp4.extend_from_slice(b"hdlr");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(b"mhlr"); // predefined
    mp4.extend_from_slice(hdlr_payload);

    // minf box
    let minf_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"minf");

    // vmhd box: video media header (version 0, 12 bytes)
    mp4.extend_from_slice(&(8 + 12u32).to_be_bytes());
    mp4.extend_from_slice(b"vmhd");
    mp4.extend_from_slice(&[0u8; 12]);
    // Patch vmhd graphics mode at byte 4
    let vmhd_payload_start = mp4.len() - 12;
    mp4[vmhd_payload_start + 4..vmhd_payload_start + 6].copy_from_slice(&[0, 0]);

    // dinf box
    let dinf_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"dinf");

    // dref box: data reference (1 entry: url)
    mp4.extend_from_slice(&(8 + 8u32).to_be_bytes());
    mp4.extend_from_slice(b"dref");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 entry
    mp4.extend_from_slice(&(8 + 4u32).to_be_bytes()); // entry size: 12
    mp4.extend_from_slice(b"url ");
    mp4.extend_from_slice(&[0u8, 0u8, 0u8, 1u8]); // version + self-contained flag

    // Patch dinf size
    let dinf_end = mp4.len();
    let dinf_size = (dinf_end - dinf_start) as u32;
    mp4[dinf_start..dinf_start + 4].copy_from_slice(&dinf_size.to_be_bytes());

    // stbl box
    let stbl_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"stbl");

    // stsd box: sample description (1 entry)
    let stsd_start = mp4.len();
    mp4.extend_from_slice(&[0u8; 4]); // placeholder size
    mp4.extend_from_slice(b"stsd");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 entry

    // avc1 sample entry (86 bytes payload)
    mp4.extend_from_slice(&(86u32).to_be_bytes());
    mp4.extend_from_slice(b"avc1");
    mp4.extend_from_slice(&[0u8; 6]); // reserved
    mp4.extend_from_slice(&1u16.to_be_bytes()); // data-reference index
    mp4.extend_from_slice(&[0u8; 2]); // version+revision
    mp4.extend_from_slice(b"\x00\x00\x00"); // vendor
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&[0u8; 4]); // unused
    mp4.extend_from_slice(&1u16.to_be_bytes()); // width
    mp4.extend_from_slice(&1u16.to_be_bytes()); // height
    mp4.extend_from_slice(&(72u32.to_be_bytes())); // horiz resolution
    mp4.extend_from_slice(&(72u32.to_be_bytes())); // vert resolution
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&1u16.to_be_bytes()); // frame count
    mp4.extend_from_slice(b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"); // compressor name

    mp4.extend_from_slice(&[0u8; 2]); // depth
    mp4.extend_from_slice(&(-1i16).to_be_bytes()); // pre-defined = -1

    // avcC box inside avc1
    let avcc_payload: &[u8] = &[
        0x01,      // configurationVersion
        digest[0], // AVCProfileIndication (hash-derived)
        0x00,      // profile_compatibility
        digest[1], // AVCLevelIndication
        0xff,      // lengthSizeMinusOne (4 bytes)
        0xe1,      // numOfSequenceParameterSets (1)
        0x00, 0x04, // SPS length
        0x00, 0x00, 0x00, 0x01, // SPS NAL header
        0x01, // numOfPictureParameterSets
        0x00, 0x02, // PPS length
        0x00, 0x00, // PPS NAL unit
    ];
    mp4.extend_from_slice(&(8 + avcc_payload.len() as u32).to_be_bytes());
    mp4.extend_from_slice(b"avcC");
    mp4.extend_from_slice(avcc_payload);

    // Patch avc1 size: 86 + 8 + avcc_payload.len()
    let avc1_total = 86 + 8 + avcc_payload.len();
    let avc1_start = stsd_start + 20; // after stsd header + entry count
    mp4[avc1_start..avc1_start + 4].copy_from_slice(&(avc1_total as u32).to_be_bytes());
    // Patch stsd size
    let stsd_end = mp4.len();
    let stsd_size = (stsd_end - stsd_start) as u32;
    mp4[stsd_start..stsd_start + 4].copy_from_slice(&stsd_size.to_be_bytes());

    // stts box: time-to-sample (1 entry)
    mp4.extend_from_slice(&(8 + 8u32).to_be_bytes());
    mp4.extend_from_slice(b"stts");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 entry
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 sample
    mp4.extend_from_slice(&1000u32.to_be_bytes()); // 1000 ticks

    // stsc box: sample-to-chunk (1 entry)
    mp4.extend_from_slice(&(8 + 12u32).to_be_bytes());
    mp4.extend_from_slice(b"stsc");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 entry
    mp4.extend_from_slice(&1u32.to_be_bytes()); // first_chunk
    mp4.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk
    mp4.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index

    // stsz box: sample sizes (1 sample)
    mp4.extend_from_slice(&(8 + 8u32 + 4).to_be_bytes());
    mp4.extend_from_slice(b"stsz");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&0u32.to_be_bytes()); // uniform size = 0 (variable)
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 sample
    mp4.extend_from_slice(&(sample.len() as u32).to_be_bytes());

    // stco box: chunk offset (1 chunk)
    let stco_start = mp4.len();
    mp4.extend_from_slice(&(8 + 8u32).to_be_bytes());
    mp4.extend_from_slice(b"stco");
    mp4.extend_from_slice(&[0u8; 4]); // version+flags
    mp4.extend_from_slice(&1u32.to_be_bytes()); // 1 entry
    mp4.extend_from_slice(&0u32.to_be_bytes()); // placeholder offset → patched after mdat

    // Patch stbl size
    let stbl_end = mp4.len();
    let stbl_size = (stbl_end - stbl_start) as u32;
    mp4[stbl_start..stbl_start + 4].copy_from_slice(&stbl_size.to_be_bytes());

    // Patch minf size
    let minf_end = mp4.len();
    let minf_size = (minf_end - minf_start) as u32;
    mp4[minf_start..minf_start + 4].copy_from_slice(&minf_size.to_be_bytes());

    // Patch mdia size
    let mdia_end = mp4.len();
    let mdia_size = (mdia_end - mdia_start) as u32;
    mp4[mdia_start..mdia_start + 4].copy_from_slice(&mdia_size.to_be_bytes());

    // mdat box: media data — hash-derived sample bytes
    let mdat_offset = mp4.len() as u32;
    mp4.extend_from_slice(&(8 + sample.len() as u32).to_be_bytes());
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(sample);

    // Patch stco chunk offset to point at mdat payload start (after mdat header)
    let chunk_offset = mdat_offset + 8;
    mp4[stco_start + 16..stco_start + 20].copy_from_slice(&chunk_offset.to_be_bytes());

    // Patch moov size
    let moov_end = mp4.len();
    let moov_size = (moov_end - moov_start) as u32;
    mp4[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());

    mp4
}

/// Inject an error from the video-specific `ErrorRng` without perturbing
/// the global mock error sequence.
fn maybe_inject_video_error(state: &AppState) -> Option<AppError> {
    let code = state.inject_video_error_status()?;
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let retry_after = matches!(code, 429 | 503).then_some(state.config.error_retry_after);
    Some(AppError {
        status,
        message: format!("Simulated error (status {code})"),
        retry_after,
    })
}

#[cfg(test)]
mod content_url_tests {
    use super::*;

    fn user(content: Value) -> Message {
        Message {
            role: "user".into(),
            tool_calls: None,
            tool_call_id: None,
            content,
        }
    }

    #[test]
    fn is_fetchable_url_only_accepts_http_schemes() {
        assert!(is_fetchable_url(
            "http://host:8090/content/images/img_1.png"
        ));
        assert!(is_fetchable_url("https://host/img.jpg"));
        assert!(!is_fetchable_url("data:image/png;base64,AAAA"));
        assert!(!is_fetchable_url("file:///tmp/img.png"));
        assert!(!is_fetchable_url(""));
    }

    #[test]
    fn collect_extracts_object_and_string_image_and_video_urls() {
        let messages = vec![user(json!([
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "http://cs:8090/content/images/img_1.png"}},
            {"type": "video_url", "video_url": {"url": "https://cs/vid_1.mp4"}},
            {"type": "image_url", "image_url": "http://cs:8090/content/images/img_2.png"},
        ]))];
        let urls = collect_content_urls(&messages);
        assert_eq!(
            urls,
            vec![
                "http://cs:8090/content/images/img_1.png",
                "https://cs/vid_1.mp4",
                "http://cs:8090/content/images/img_2.png",
            ]
        );
    }

    #[test]
    fn content_fetch_logs_redact_credentials_and_keep_public_url_structure() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::content_fetch_logs_redact_credentials_and_keep_public_url_structure"
            ),
            &[],
        ) {
            return;
        }
        let authored =
            "https://user:secret@example.test:bad-port/image.png?token=secret-query&view=public";
        // `http::Uri` accepts a nonnumeric authority port; `port_u16()` simply
        // returns `None`. The request therefore passes URI parsing and reaches
        // the client-error arm, where the HTTP-only test client refuses the
        // `https` scheme before any DNS or connect attempt. Keep the scheme
        // `https` so this test never touches the network.
        let uri = authored
            .parse::<Uri>()
            .expect("the URI parser accepts this authority");
        assert_eq!(uri.port_u16(), None);
        let (fetched, logs) = crate::tracing_capture::capture_logs(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime");
            let client: ContentFetchClient =
                hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                    .build_http();
            runtime.block_on(fetch_one(&client, authored, Duration::from_secs(1)))
        });

        assert_eq!(fetched, 0);
        assert!(logs.contains("content fetch failed"), "{logs}");
        assert!(!logs.contains("user:secret"), "userinfo leaked");
        assert!(!logs.contains("secret-query"), "query token leaked");
        assert!(
            logs.contains("https://<redacted>@example.test:bad-port/image.png"),
            "redacted authority and public path must survive: {logs}"
        );
        assert!(logs.contains("token=<redacted>"), "{logs}");
        assert!(logs.contains("view=public"), "{logs}");
    }

    #[test]
    fn content_url_parse_failures_redact_credentials() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::content_url_parse_failures_redact_credentials"
            ),
            &[],
        ) {
            return;
        }
        // A space in the authority is rejected by `http::Uri`, so the request
        // takes the URI-parse-error arm rather than the client-error arm.
        let authored = "https://user:secret@exa mple.test/image.png?token=secret-query";
        assert!(authored.parse::<Uri>().is_err());
        let (fetched, logs) = crate::tracing_capture::capture_logs(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime");
            let client: ContentFetchClient =
                hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                    .build_http();
            runtime.block_on(fetch_one(&client, authored, Duration::from_secs(1)))
        });

        assert_eq!(fetched, 0);
        assert!(logs.contains("content url parse failed"), "{logs}");
        assert!(!logs.contains("user:secret"), "userinfo leaked: {logs}");
        assert!(!logs.contains("secret-query"), "query token leaked: {logs}");
        assert!(logs.contains("token=<redacted>"), "{logs}");
    }

    #[test]
    fn collect_skips_data_uris_and_plain_string_content() {
        let messages = vec![
            user(Value::String("just text, no parts".into())),
            user(json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "hi"},
            ])),
        ];
        assert!(collect_content_urls(&messages).is_empty());
    }
}

#[cfg(test)]
mod sagemaker_tests {
    use super::*;

    #[test]
    fn sniffs_openai_chat_shaped_body() {
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        });
        let req = sagemaker_request_to_chat("my-endpoint", &body, false).unwrap();
        assert_eq!(req.model, "my-endpoint");
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(req.max_tokens, Some(16));
        assert!(!req.stream);
    }

    #[test]
    fn endpoint_name_overrides_body_model_field() {
        let body = json!({
            "model": "ignored-model",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let req = sagemaker_request_to_chat("my-endpoint", &body, true).unwrap();
        assert_eq!(req.model, "my-endpoint");
        assert!(req.stream);
    }

    #[test]
    fn sniffs_jumpstart_djl_shaped_body() {
        let body = json!({
            "inputs": "tell me a story",
            "parameters": {"max_new_tokens": 32, "min_new_tokens": 4},
        });
        let req = sagemaker_request_to_chat("my-endpoint", &body, false).unwrap();
        assert_eq!(req.model, "my-endpoint");
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(
            req.messages[0].content,
            Value::String("tell me a story".to_string())
        );
        assert_eq!(req.max_tokens, Some(32));
        assert_eq!(req.min_tokens, Some(4));
    }

    #[test]
    fn jumpstart_shape_without_parameters_has_no_token_caps() {
        let body = json!({"inputs": "hello"});
        let req = sagemaker_request_to_chat("my-endpoint", &body, false).unwrap();
        assert_eq!(req.max_tokens, None);
        assert_eq!(req.min_tokens, None);
    }

    #[test]
    fn rejects_body_missing_both_shapes() {
        let body = json!({"foo": "bar"});
        let err = sagemaker_request_to_chat("my-endpoint", &body, false).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn sse_to_eventstream_drops_done_sentinel_and_wraps_frames() {
        let sse = futures::stream::iter(vec![
            Ok::<Bytes, Infallible>(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            )),
            Ok::<Bytes, Infallible>(sse_done()),
        ]);
        let out: Vec<Bytes> = futures::executor::block_on(futures::StreamExt::collect::<Vec<_>>(
            sse_to_eventstream(sse),
        ))
        .into_iter()
        .map(|r| r.unwrap())
        .collect();

        assert_eq!(out.len(), 1);
        let mut decoder = aiperf_core::model::exchange::measure::EventStreamDecoder::new();
        decoder.push(&out[0]).expect("frame is accepted");
        let messages = decoder.drain_messages().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(
            &messages[0].payload[..],
            b"{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n",
            "each payload is one newline-terminated wire line"
        );
    }

    #[test]
    fn dispatches_completions_and_embeddings_shapes() {
        let completion = parse_sagemaker_request(
            "my-endpoint",
            &json!({"prompt": "hello", "max_tokens": 8}),
            false,
        )
        .unwrap();
        let SageMakerRequest::Completion(req) = completion else {
            panic!("a prompt body must dispatch to completions");
        };
        assert_eq!(req.model, "my-endpoint");
        assert!(!req.stream);

        let embedding =
            parse_sagemaker_request("my-endpoint", &json!({"input": "hello"}), false).unwrap();
        let SageMakerRequest::Embedding(req) = embedding else {
            panic!("an input body must dispatch to embeddings");
        };
        assert_eq!(req.model, "my-endpoint");
        assert_eq!(embedding_inputs(&req).to_vec(), vec!["hello".to_string()]);

        let error =
            parse_sagemaker_request("my-endpoint", &json!({"foo": "bar"}), false).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            error.message.contains("`prompt`") && error.message.contains("`input`"),
            "the rejection names every accepted shape: {}",
            error.message
        );
    }

    #[test]
    fn mock_eventstream_frames_carry_bare_lines_and_the_exception_fault() {
        // The fault mode's frame sequence: one payload frame, then the
        // exception frame the reader turns into an error-typed record.
        let payload = EventStreamMessage::payload_part(Bytes::from_static(br#"{"line":0}"#));
        let headers: Vec<_> = payload
            .decode_headers()
            .unwrap()
            .into_iter()
            .map(|(name, value)| (name, value.as_str().map(str::to_owned)))
            .collect();
        assert_eq!(
            headers,
            vec![
                (":event-type".to_owned(), Some("PayloadPart".to_owned())),
                (
                    ":content-type".to_owned(),
                    Some("application/octet-stream".to_owned())
                ),
                (":message-type".to_owned(), Some("event".to_owned())),
            ]
        );

        let exception = EventStreamMessage::exception("ModelStreamError", "model stream failed");
        let headers: Vec<_> = exception
            .decode_headers()
            .unwrap()
            .into_iter()
            .map(|(name, value)| (name, value.as_str().map(str::to_owned)))
            .collect();
        assert_eq!(
            headers,
            vec![
                (":message-type".to_owned(), Some("exception".to_owned())),
                (
                    ":exception-type".to_owned(),
                    Some("ModelStreamError".to_owned())
                ),
                (
                    ":error-message".to_owned(),
                    Some("model stream failed".to_owned())
                ),
            ]
        );
        // Both frames round-trip through the wire codec (CRCs included).
        for frame in [payload, exception] {
            let bytes = frame.encode().unwrap();
            let mut decoder = aiperf_core::model::exchange::measure::EventStreamDecoder::new();
            decoder.push(&bytes).expect("frame is accepted");
            assert_eq!(decoder.drain_messages().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn mock_eventstream_default_stream_line_splits_into_three_json_lines() {
        // The reader line-splits across frames, so every payload must be
        // newline-terminated. Drive the handler's default response body
        // through the wire codec and the reader's split semantics.
        let response = mock_eventstream(
            header::HeaderMap::new(),
            axum::extract::Query(std::collections::HashMap::new()),
        )
        .await;
        let body = response
            .into_body()
            .collect()
            .await
            .expect("body collects")
            .to_bytes();
        let mut decoder = aiperf_core::model::exchange::measure::EventStreamDecoder::new();
        decoder.push(&body).expect("frames decode");
        let mut buffered = Vec::new();
        for message in decoder.drain_messages().expect("frames decode") {
            buffered.extend_from_slice(&message.payload);
        }
        assert!(!decoder.has_trailing_bytes(), "no mid-frame bytes remain");
        let text = String::from_utf8(buffered).expect("payloads are UTF-8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines, [r#"{"line":0}"#, r#"{"line":1}"#, r#"{"line":2}"#]);
        for line in lines {
            serde_json::from_str::<Value>(line).expect("each line is a JSON value");
        }
    }

    #[tokio::test]
    async fn mock_eventstream_fault_keeps_a_partial_line_before_the_exception() {
        // The fault arm's payload frame stays newline-UNTERMINATED: a
        // genuine partial line, so the reader's error carries the
        // partial-line suffix the e2e pins.
        let mut query = std::collections::HashMap::new();
        query.insert("mock-fault".to_owned(), "exception".to_owned());
        let response =
            mock_eventstream(header::HeaderMap::new(), axum::extract::Query(query)).await;
        let body = response
            .into_body()
            .collect()
            .await
            .expect("body collects")
            .to_bytes();
        let mut decoder = aiperf_core::model::exchange::measure::EventStreamDecoder::new();
        decoder.push(&body).expect("frames decode");
        let messages = decoder.drain_messages().expect("frames decode");
        assert_eq!(messages.len(), 2, "one payload frame, then the exception");
        assert!(!messages[0].payload.ends_with(b"\n"));
        let headers = messages[1].decode_headers().expect("headers decode");
        assert!(
            headers
                .iter()
                .any(|(name, value)| name == ":message-type"
                    && value.as_str() == Some("exception")),
            "the second frame is the exception"
        );
    }
}

#[cfg(test)]
mod stream_frame_tests {
    use super::*;

    fn full_serde(id: &str, model: &str, created: i64, token: &str) -> Vec<u8> {
        let chunk = ChatStreamChunk {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [ChatChoiceDelta {
                index: 0,
                finish_reason: None,
                delta: ChatDelta {
                    role: None,
                    content: Some(token),
                    reasoning_content: None,
                    tool_calls: None,
                },
                token_ids: None,
            }],
            prompt_token_ids: None,
        };
        sse_chunk_ser(&chunk).to_vec()
    }

    fn templated(id: &str, model: &str, created: i64, token: &str) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"data: {\"id\":");
        serde_json::to_writer(&mut p, &id).unwrap();
        p.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
        p.extend_from_slice(created.to_string().as_bytes());
        p.extend_from_slice(b",\"model\":");
        serde_json::to_writer(&mut p, &model).unwrap();
        p.extend_from_slice(b",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        serde_json::to_writer(&mut p, &token).unwrap();
        p.extend_from_slice(b"}}]}\n\n");
        p
    }

    #[test]
    fn templated_frame_is_byte_identical_to_full_serialize() {
        let id = "chatcmpl-abc123";
        let model = "meta-llama/Llama-3.1-8B-Instruct";
        let created = 1_726_000_000_i64;
        for token in [
            "hello",
            " world",
            "tok42",
            "",
            "with\"quote",
            "back\\slash",
            "new\nline",
            "tab\there",
            "unicode-\u{00e9}\u{4e2d}\u{6587}",
            "emoji-\u{1F600}",
            "ctrl-\u{0001}\u{001f}",
            "\"",
            "\\",
            "\u{0000}",
        ] {
            assert_eq!(
                templated(id, model, created, token),
                full_serde(id, model, created, token),
                "templated frame diverged from full serialize for token {token:?}"
            );
        }
    }

    #[test]
    fn templated_frame_is_valid_sse_and_parses() {
        let out = templated("id1", "m", 7, "hi");
        assert!(out.starts_with(b"data: "));
        assert!(out.ends_with(b"}}]}\n\n"));
        let json = &out[b"data: ".len()..out.len() - 2];
        let v: serde_json::Value = serde_json::from_slice(json).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["content"], "hi");
    }

    #[test]
    fn tool_call_arguments_split_reconstructs_and_respects_char_boundaries() {
        let spec = ToolCallSpec {
            id: "call_x".into(),
            name: "get_weather".into(),
            arguments: r#"{"location":"NYC"}"#.into(),
        };
        let (head, tail) = spec.split_arguments();
        assert!(!head.is_empty() && !tail.is_empty());
        assert_eq!(format!("{head}{tail}"), spec.arguments);

        let spec = ToolCallSpec {
            id: "call_y".into(),
            name: "f".into(),
            arguments: "\u{4e2d}\u{6587}\u{1F600}".into(),
        };
        let (head, tail) = spec.split_arguments();
        assert_eq!(format!("{head}{tail}"), spec.arguments);
    }
}

#[cfg(test)]
mod kserve_http_tests {
    use super::*;
    use crate::grpc::GrpcBehavior;

    fn fast_state() -> Arc<AppState> {
        let config = crate::config::MockServerConfig {
            fast: true,
            no_tokenizer: true,
            ..crate::config::MockServerConfig::default()
        }
        .apply_flags();
        AppState::build(config).expect("mock-server state builds")
    }

    fn v2_body(inputs: Value) -> Value {
        json!({"inputs": inputs})
    }

    #[test]
    fn tensor_text_and_int_extraction() {
        let body = v2_body(json!([
            {"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["hello world"]},
            {"name": "max_tokens", "datatype": "INT32", "shape": [1], "data": [16]},
        ]));
        assert_eq!(v2_tensor_texts(&body, "text_input"), vec!["hello world"]);
        assert_eq!(v2_tensor_first_int(&body, "max_tokens"), Some(16));
        assert!(v2_has_input(&body, "text_input"));
        assert!(!v2_has_input(&body, "passages"));
    }

    #[tokio::test]
    async fn behavior_detection_from_input_tensors() {
        let state = fast_state();
        let rankings = v2_body(json!([
            {"name": "query", "datatype": "BYTES", "shape": [1], "data": ["q"]},
            {"name": "passages", "datatype": "BYTES", "shape": [2], "data": ["p0", "p1"]},
        ]));
        assert_eq!(
            resolve_v2_behavior(&state, &rankings),
            GrpcBehavior::Rankings
        );

        let images = v2_body(json!([
            {"name": "prompt", "datatype": "BYTES", "shape": [1], "data": ["draw"]},
        ]));
        assert_eq!(resolve_v2_behavior(&state, &images), GrpcBehavior::Images);

        let text = v2_body(json!([
            {"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["hi"]},
        ]));
        assert_eq!(resolve_v2_behavior(&state, &text), GrpcBehavior::Text);
    }

    #[tokio::test]
    async fn v2_infer_text_returns_text_output() {
        let state = fast_state();
        let body = v2_body(json!([
            {"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["generate some text here"]},
        ]));
        let resp = kserve_v2_infer(
            State(state),
            axum::extract::Path("m".to_string()),
            MockJson(body),
        )
        .await
        .expect("v2 infer ok");
        let value = response_json(resp).await;
        let outputs = value["outputs"].as_array().expect("outputs array");
        assert_eq!(outputs[0]["name"], "text_output");
        assert_eq!(outputs[0]["datatype"], "BYTES");
        let text = outputs[0]["data"][0].as_str().expect("text output");
        assert!(!text.is_empty());
    }

    #[tokio::test]
    async fn v2_infer_rankings_returns_scores() {
        let state = fast_state();
        let body = v2_body(json!([
            {"name": "query", "datatype": "BYTES", "shape": [1], "data": ["what is ai"]},
            {"name": "passages", "datatype": "BYTES", "shape": [3], "data": ["p0", "p1", "p2"]},
        ]));
        let resp = kserve_v2_infer(
            State(state),
            axum::extract::Path("reranker".to_string()),
            MockJson(body),
        )
        .await
        .expect("v2 rankings ok");
        let value = response_json(resp).await;
        let outputs = value["outputs"].as_array().expect("outputs array");
        assert_eq!(outputs[0]["name"], "scores");
        let data = outputs[0]["data"].as_array().expect("scores data");
        assert_eq!(data.len(), 3);
        for (passage, score) in ["p0", "p1", "p2"].iter().zip(data) {
            let expected = compute_mock_score("what is ai", passage);
            assert!((score.as_f64().unwrap() - expected).abs() < 1e-9);
        }
    }

    #[tokio::test]
    async fn v2_infer_images_returns_generated_image() {
        let state = fast_state();
        let body = v2_body(json!([
            {"name": "prompt", "datatype": "BYTES", "shape": [1], "data": ["a red bicycle"]},
        ]));
        let resp = kserve_v2_infer(
            State(state),
            axum::extract::Path("diffusion".to_string()),
            MockJson(body),
        )
        .await
        .expect("v2 images ok");
        let value = response_json(resp).await;
        let outputs = value["outputs"].as_array().expect("outputs array");
        assert_eq!(outputs[0]["name"], "generated_image");
        assert_eq!(outputs[0]["data"][0], mock_jpeg_b64("a red bicycle", 0));
    }

    #[tokio::test]
    async fn v1_predict_strips_verb_and_returns_predictions() {
        let state = fast_state();
        let body = json!({"instances": [{"text": "translate this sentence"}]});
        let resp = kserve_v1_predict(
            State(state),
            axum::extract::Path("mymodel:predict".to_string()),
            MockJson(body),
        )
        .await
        .expect("v1 predict ok");
        let value = response_json(resp).await;
        let predictions = value["predictions"].as_array().expect("predictions array");
        let output = predictions[0]["output"].as_str().expect("output text");
        assert!(!output.is_empty());
    }

    async fn response_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("read body");
        serde_json::from_slice(&bytes).expect("json body")
    }
}
