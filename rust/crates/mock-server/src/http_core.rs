// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-agnostic HTTP/1.1 request framing and routing for the hand-rolled
//! `--blocking` and `--uring` engines.
//!
//! These engines bypass axum/hyper to serve the real request hot path with the
//! least per-request machinery. Parsing, routing, and response assembly are pure
//! functions here so both the blocking std-thread loop and the io_uring monoio
//! loop share identical behavior; each engine supplies only its own I/O.
//!
//! The OpenAI chat-completions, text-completions, and embeddings paths are served
//! with full real behavior (via `crate::handlers::render_chat_completion_fast`
//! and its siblings), streaming included; these engines imply `--fast` semantics.
//! A few GET routes get minimal handlers.

use crate::state::AppState;

/// A parsed request head: byte length of the head, body length, method, the
/// path span within the buffer, and whether to keep the connection alive.
#[derive(Debug)]
pub struct Head {
    pub head_len: usize,
    pub body_len: usize,
    pub is_post: bool,
    /// Method span within the buffer, so access logs report the real method
    /// rather than a GET/POST guess.
    pub method_start: usize,
    pub method_end: usize,
    pub path_start: usize,
    pub path_end: usize,
    pub keep_alive: bool,
    /// Whether the first Content-Type names a JSON-family media type.
    pub has_json_content_type: bool,
}

/// Largest request the hand-rolled engines buffer before answering.
///
/// `--blocking` and `--uring` accumulate a whole request in memory rather than
/// streaming a body to the router, so a client-declared `Content-Length` is a
/// memory-exhaustion lever. The cap is far above any payload the served
/// endpoints legitimately accept (the axum router's
/// `DefaultBodyLimit::disable()` exists for large *prompts*) while keeping one
/// hostile request from reserving an unbounded buffer. Requests above it are
/// answered with a framed `413` and the connection is closed instead of
/// growing the buffer.
pub(crate) const MAX_REQUEST_BYTES: usize = 256 * 1024 * 1024;

/// How many of the client's unread request bytes a refusal drains before
/// closing.
///
/// Writing a refusal and closing immediately can make the kernel answer the
/// still-in-flight request body with `RST`, discarding the response before the
/// client reads it. Half-closing the write side and draining a bounded amount
/// lets the refusal usually arrive; a client that keeps sending past the cap is
/// still closed, so delivery remains best-effort rather than guaranteed.
pub(crate) const MAX_REFUSAL_DRAIN_BYTES: usize = 1024 * 1024;

/// Framed `413` for a request that exceeds [`MAX_REQUEST_BYTES`].
///
/// `declared` is the `Content-Length` only when the body alone exceeds the
/// ceiling. An individually in-bound body whose complete head pushes the sum
/// over the ceiling uses the generic whole-request message instead. Always
/// emitted with `Connection: close`: the body was never buffered, so the
/// remaining request bytes cannot be consumed to resynchronize the pipeline.
pub(crate) fn request_too_large(declared: Option<usize>) -> Vec<u8> {
    let error = match declared {
        Some(declared) => format!(
            "request declares {declared} body bytes, above the engine's maximum buffered request size of {MAX_REQUEST_BYTES} bytes"
        ),
        None => format!(
            "request exceeds the engine's maximum buffered request size of {MAX_REQUEST_BYTES} bytes"
        ),
    };
    let msg = serde_json::json!({ "error": error }).to_string();
    http_response(
        "413 Payload Too Large",
        "application/json",
        msg.as_bytes(),
        false,
    )
}

/// Framed `400` for a request whose head could not be framed.
///
/// Always `Connection: close`: the engines de-frame by length only, so once the
/// framing headers are unusable the stream cannot be resynchronized.
pub(crate) fn bad_request_framing(message: &str) -> Vec<u8> {
    let msg =
        serde_json::json!({ "error": format!("invalid request framing: {message}") }).to_string();
    http_response("400 Bad Request", "application/json", msg.as_bytes(), false)
}

/// Why a request head could not be framed.
///
/// Carries the offending header (and its value where one exists) so the engines
/// can answer with a framed `400` that names the problem instead of silently
/// closing the connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadError {
    message: String,
}

impl HeadError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable description of the rejected framing.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for HeadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Parse one HTTP/1.1 request head out of `buf`. `Ok(None)` means more bytes are
/// needed; `Err(HeadError)` means the framing is unusable (answer `400` and
/// close the connection).
///
/// A `Content-Length` that is not a plain `usize`, one that overflows, any
/// repeated `Content-Length`, and any `Transfer-Encoding` are all errors: the
/// engines de-frame bodies by length only, so a chunked or ambiguous request
/// cannot be served without either desynchronizing the pipeline or treating a
/// real body as "no body".
pub fn parse_head(buf: &[u8]) -> Result<Option<Head>, HeadError> {
    let mut headers = [httparse::EMPTY_HEADER; 48];
    let mut req = httparse::Request::new(&mut headers);
    match req.parse(buf) {
        Ok(httparse::Status::Complete(head_len)) => {
            let is_post = req.method.is_some_and(|m| m.eq_ignore_ascii_case("POST"));
            let method = req.method.unwrap_or("GET");
            let method_start = method.as_ptr() as usize - buf.as_ptr() as usize;
            let method_end = method_start + method.len();
            let path = req.path.unwrap_or("/");
            let path_start = path.as_ptr() as usize - buf.as_ptr() as usize;
            let path_end = path_start + path.len();
            let mut body_len: Option<usize> = None;
            let mut keep_alive = true; // HTTP/1.1 default
            let mut has_json_content_type = None;
            for h in req.headers.iter() {
                if h.name.eq_ignore_ascii_case("content-type") && has_json_content_type.is_none() {
                    has_json_content_type =
                        Some(crate::handlers::is_json_media_type_bytes(h.value));
                }
                if h.name.eq_ignore_ascii_case("content-length") {
                    let declared = std::str::from_utf8(h.value)
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .ok_or_else(|| {
                            HeadError::new(format!(
                                "invalid Content-Length: {:?}",
                                String::from_utf8_lossy(h.value)
                            ))
                        })?;
                    if body_len.replace(declared).is_some() {
                        return Err(HeadError::new("repeated Content-Length"));
                    }
                } else if h.name.eq_ignore_ascii_case("transfer-encoding") {
                    // No de-chunking here: a chunked body would be reparsed as
                    // further requests.
                    return Err(HeadError::new(format!(
                        "unsupported Transfer-Encoding: {:?}",
                        String::from_utf8_lossy(h.value)
                    )));
                } else if h.name.eq_ignore_ascii_case("connection")
                    && h.value.eq_ignore_ascii_case(b"close")
                {
                    keep_alive = false;
                }
            }
            let body_len = body_len.unwrap_or(0);
            Ok(Some(Head {
                head_len,
                body_len,
                is_post,
                method_start,
                method_end,
                path_start,
                path_end,
                keep_alive,
                has_json_content_type: has_json_content_type.unwrap_or(false),
            }))
        }
        Ok(httparse::Status::Partial) => Ok(None),
        Err(_) => Err(HeadError::new("malformed request head")),
    }
}

const CHAT_PATHS: &[&str] = &["/v1/chat/completions", "/openai/v1/chat/completions"];
const TEXT_PATHS: &[&str] = &["/v1/completions", "/openai/v1/completions"];
const EMBED_PATHS: &[&str] = &["/v1/embeddings", "/openai/v1/embeddings"];

/// Assemble an HTTP/1.1 response with the given status line, content type, and body.
pub fn http_response(status: &str, content_type: &str, body: &[u8], keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut out = Vec::with_capacity(body.len() + 160);
    out.extend_from_slice(b"HTTP/1.1 ");
    out.extend_from_slice(status.as_bytes());
    out.extend_from_slice(b"\r\nContent-Type: ");
    out.extend_from_slice(content_type.as_bytes());
    out.extend_from_slice(b"\r\nContent-Length: ");
    out.extend_from_slice(body.len().to_string().as_bytes());
    out.extend_from_slice(b"\r\nConnection: ");
    out.extend_from_slice(conn.as_bytes());
    out.extend_from_slice(b"\r\n\r\n");
    out.extend_from_slice(body);
    out
}

/// Whether the engine must close the connection after writing `response` for
/// the request described by `head`: the client asked to close, or the response
/// itself says `Connection: close` (a framing refusal on a keep-alive request
/// cannot leave the pipeline open).
pub(crate) fn closes_after(head: &Head, response: &[u8]) -> bool {
    !head.keep_alive || response_closes_connection(response)
}

/// Whether a framed response's header block carries `Connection: close`.
fn response_closes_connection(response: &[u8]) -> bool {
    let head_end = response
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .unwrap_or(response.len());
    response
        .get(..head_end)
        .unwrap_or(response)
        .split(|byte| *byte == b'\n')
        .filter_map(|line| {
            let colon = line.iter().position(|byte| *byte == b':')?;
            let (name, value) = line.split_at_checked(colon)?;
            Some((name.trim_ascii(), value.strip_prefix(b":")?.trim_ascii()))
        })
        .any(|(name, value)| {
            name.eq_ignore_ascii_case(b"connection") && value.eq_ignore_ascii_case(b"close")
        })
}

/// Emit one `--access-logs` line for a served request. Shared by every engine
/// so the line format is identical across the axum router and the hand-rolled
/// `--blocking` / `--uring` fast paths.
pub(crate) fn log_access(method: &str, path: &str, status: u16) {
    tracing::info!(%method, path = %path, status, "access");
}

/// Status code of a framed response produced by [`http_response`], read back
/// from its `HTTP/1.1 <code> ...` status line.
fn response_status(response: &[u8]) -> u16 {
    response
        .split(|b| *b == b' ')
        .nth(1)
        .and_then(|code| std::str::from_utf8(code).ok())
        .and_then(|code| code.parse().ok())
        .unwrap_or(0)
}

/// Request method for an access-log line, read back from the parsed span so a
/// `PUT`/`DELETE`/`HEAD` is reported as itself rather than as `GET`/`POST`.
fn method_of<'a>(head: &Head, buf: &'a [u8]) -> &'a str {
    buf.get(head.method_start..head.method_end)
        .and_then(|method| std::str::from_utf8(method).ok())
        .unwrap_or("?")
}

/// Request target for an access-log line, with the query string dropped so the
/// hand-rolled engines match the axum middleware's `uri().path()`.
pub(crate) fn logged_path(raw: &[u8]) -> std::borrow::Cow<'_, str> {
    let end = raw.iter().position(|b| *b == b'?').unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end])
}

/// Raw request target (path and query). Empty when the span is not inside
/// `buf`, so a `Head` paired with the wrong buffer routes to "not found"
/// instead of panicking.
fn request_target<'a>(head: &Head, buf: &'a [u8]) -> &'a [u8] {
    buf.get(head.path_start..head.path_end).unwrap_or_default()
}

/// Path component of the request target. Routing never includes the query.
fn request_path<'a>(head: &Head, buf: &'a [u8]) -> &'a [u8] {
    let target = request_target(head, buf);
    target.split(|b| *b == b'?').next().unwrap_or_default()
}

/// The declared body bytes, or `None` when `head_len + body_len` overflows or
/// runs past `buf`: the client-controlled `Content-Length` is never trusted to
/// index the buffer.
fn request_body<'a>(head: &Head, buf: &'a [u8]) -> Option<&'a [u8]> {
    let end = head.head_len.checked_add(head.body_len)?;
    buf.get(head.head_len..end)
}

fn json_error(error: &crate::handlers::AppError, keep_alive: bool) -> Vec<u8> {
    let msg = serde_json::json!({ "error": &error.message }).to_string();
    let status = format!(
        "{} {}",
        error.status.as_u16(),
        error.status.canonical_reason().unwrap_or("Error")
    );
    http_response(&status, "application/json", msg.as_bytes(), keep_alive)
}

/// Fast path: serve the throughput-critical endpoints (chat/text completions,
/// embeddings) with the hand-rolled synchronous renderers. Returns `None` for
/// any other request so the caller can fall back to the full axum `Router`
/// (`--blocking`) or a minimal handler (`--uring`).
pub fn route_fast(state: &AppState, head: &Head, buf: &[u8]) -> Option<Vec<u8>> {
    let response = route_fast_inner(state, head, buf)?;
    if state.config.access_logs {
        log_access(
            method_of(head, buf),
            &logged_path(request_target(head, buf)),
            response_status(&response),
        );
    }
    Some(response)
}

fn route_fast_inner(state: &AppState, head: &Head, buf: &[u8]) -> Option<Vec<u8>> {
    // Authenticated blocking requests must traverse the full router's gate;
    // bypassing it through a synchronous renderer would silently disable auth.
    if state.config.api_key.is_some() || !head.is_post {
        return None;
    }
    let path = request_path(head, buf);
    // Every other path falls back before the body is read, so a span problem is
    // only ever answered by a route that would slice the body.
    if !CHAT_PATHS
        .iter()
        .chain(TEXT_PATHS)
        .chain(EMBED_PATHS)
        .any(|p| path == p.as_bytes())
    {
        return None;
    }
    let ka = head.keep_alive;
    // The engines check the declared length before calling in, but this is a
    // public entry point over client-declared framing: answer a body span that
    // is not inside `buf` with a closing 400 rather than an out-of-bounds slice.
    // The engines honour its `Connection: close` (see `closes_after`).
    let Some(body) = request_body(head, buf) else {
        return Some(bad_request_framing(
            "Content-Length exceeds the buffered request",
        ));
    };
    // Match the router's strict JSON extractor before rendering. Both engines
    // have buffered the complete body, so rejecting here preserves framing and
    // keep-alive without bypassing auth or changing fallback-route statuses.
    if !head.has_json_content_type {
        return Some(http_response(
            "422 Unprocessable Entity",
            "application/json",
            b"{\"error\":\"request body is not JSON\"}",
            ka,
        ));
    }
    if CHAT_PATHS.iter().any(|p| path == p.as_bytes()) {
        return Some(
            match crate::handlers::parse_json_body::<crate::models::ChatCompletionRequest>(body) {
                Ok(req) => {
                    let (ct, out) = crate::handlers::render_chat_completion_fast(state, &req);
                    http_response("200 OK", ct, &out, ka)
                }
                Err(e) => json_error(&e, ka),
            },
        );
    }
    if TEXT_PATHS.iter().any(|p| path == p.as_bytes()) {
        return Some(
            match crate::handlers::parse_json_body::<crate::models::CompletionRequest>(body) {
                Ok(req) => {
                    let (ct, out) = crate::handlers::render_text_completion_fast(state, &req);
                    http_response("200 OK", ct, &out, ka)
                }
                Err(e) => json_error(&e, ka),
            },
        );
    }
    if EMBED_PATHS.iter().any(|p| path == p.as_bytes()) {
        return Some(
            match crate::handlers::parse_json_body::<crate::models::CreateEmbeddingRequest>(body) {
                Ok(req) => {
                    let out = crate::handlers::render_embeddings_fast(state, &req);
                    http_response("200 OK", "application/json", &out, ka)
                }
                Err(e) => json_error(&e, ka),
            },
        );
    }
    None
}

/// Minimal fallback for engines without an axum fallback (`--uring`): a few GET
/// routes, otherwise 404.
pub fn route_minimal(state: &AppState, head: &Head, buf: &[u8]) -> Vec<u8> {
    let path = request_path(head, buf);
    let ka = head.keep_alive;
    let response = match path {
        b"/health" => http_response("200 OK", "application/json", b"{\"status\":\"healthy\"}", ka),
        b"/v1/models" | b"/openai/v1/models" => match crate::handlers::model_list_payload(state) {
            Some(payload) => {
                let body = payload.to_string();
                http_response("200 OK", "application/json", body.as_bytes(), ka)
            }
            None => http_response(
                "404 Not Found",
                "application/json",
                b"{\"detail\":\"Not Found\"}",
                ka,
            ),
        },
        b"/metrics" => {
            let body = crate::prom::encode(&state.recorder.metrics.aiperf.registry);
            http_response("200 OK", "text/plain; version=0.0.4", &body, ka)
        }
        _ => http_response(
            "404 Not Found",
            "application/json",
            b"{\"error\":\"path not served by --uring engine (use --blocking for full endpoint coverage)\"}",
            ka,
        ),
    };
    if state.config.access_logs {
        log_access(
            method_of(head, buf),
            &logged_path(path),
            response_status(&response),
        );
    }
    response
}

/// Prepare the shared `AppState` for a hand-rolled engine. Disables the
/// DCGM throughput sampler and batch scheduler, which spawn Tokio tasks during
/// build and have no runtime under these engines (and are irrelevant to the
/// `--fast` raw-throughput path they serve).
pub fn build_engine_state(
    config: &crate::config::MockServerConfig,
) -> Result<std::sync::Arc<AppState>, crate::state::AppStateError> {
    if !config.no_tokenizer {
        crate::tokens::load_corpus();
    }
    let mut cfg = config.clone();
    cfg.dcgm_auto_load = false;
    cfg.scheduler_enabled = false;
    crate::app::build_state(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MockServerConfig;

    fn fast_state() -> std::sync::Arc<AppState> {
        let config = MockServerConfig {
            fast: true,
            no_tokenizer: true,
            ..MockServerConfig::default()
        }
        .apply_flags();
        build_engine_state(&config).expect("mock-server state builds")
    }

    /// Drive `route_fast` end-to-end for one POST body and return the framed
    /// HTTP/1.1 response bytes (the same bytes the hand-rolled `--blocking`/
    /// `--uring` engines write to the socket).
    fn route_post(state: &AppState, path: &str, json: &str) -> Vec<u8> {
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{json}",
            json.len(),
        );
        let buf = request.into_bytes();
        let head = parse_head(&buf).unwrap().unwrap();
        route_fast(state, &head, &buf).expect("fast path serves this route")
    }

    /// A state whose config has `--access-logs` enabled.
    fn access_log_state() -> std::sync::Arc<AppState> {
        let config = MockServerConfig {
            fast: true,
            no_tokenizer: true,
            access_logs: true,
            ..MockServerConfig::default()
        }
        .apply_flags();
        build_engine_state(&config).expect("mock-server state builds")
    }

    #[test]
    fn log_access_emits_method_path_and_status() {
        let (_, logs) =
            crate::tracing_capture::capture_logs(|| log_access("POST", "/reset_prefix_cache", 200));
        assert!(logs.contains("POST"), "{logs}");
        assert!(logs.contains("/reset_prefix_cache"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
    }

    #[test]
    fn route_fast_logs_access_when_enabled() {
        let state = access_log_state();
        let (out, logs) = crate::tracing_capture::capture_logs(|| {
            route_post(
                &state,
                "/v1/chat/completions",
                r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#,
            )
        });
        assert!(
            !out.is_empty(),
            "the fast path must still serve the request"
        );
        assert!(logs.contains("method=POST"), "{logs}");
        assert!(logs.contains("/v1/chat/completions"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
    }

    /// Drive `route_minimal` (the `--uring` fallback) for one raw request.
    fn route_minimal_request(state: &AppState, request: &str) -> Vec<u8> {
        let buf = request.as_bytes().to_vec();
        let head = parse_head(&buf).unwrap().unwrap();
        route_minimal(state, &head, &buf)
    }

    #[test]
    fn route_minimal_logs_access_when_enabled() {
        let state = access_log_state();
        let (out, logs) = crate::tracing_capture::capture_logs(|| {
            route_minimal_request(&state, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        });
        assert!(
            String::from_utf8_lossy(&out).starts_with("HTTP/1.1 200 OK"),
            "route_minimal must still serve the request"
        );
        assert!(logs.contains("method=GET"), "{logs}");
        assert!(logs.contains("path=/health"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
    }

    #[test]
    fn route_minimal_is_silent_without_access_logs() {
        let state = fast_state();
        let (_, logs) = crate::tracing_capture::capture_logs(|| {
            route_minimal_request(&state, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        });
        assert!(!logs.contains("access"), "{logs}");
    }

    #[test]
    fn access_log_reports_the_real_method_and_strips_the_query() {
        let state = access_log_state();
        let (_, logs) = crate::tracing_capture::capture_logs(|| {
            route_minimal_request(&state, "PUT /health?verbose=1 HTTP/1.1\r\nHost: x\r\n\r\n")
        });
        assert!(logs.contains("method=PUT"), "{logs}");
        assert!(logs.contains("path=/health"), "{logs}");
        assert!(!logs.contains("verbose=1"), "{logs}");
    }

    #[test]
    fn route_fast_is_silent_without_access_logs() {
        let state = fast_state();
        let (_, logs) = crate::tracing_capture::capture_logs(|| {
            route_post(
                &state,
                "/v1/chat/completions",
                r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#,
            )
        });
        assert!(!logs.contains("access"), "{logs}");
    }

    #[test]
    fn route_fast_streaming_chat_emits_sse_frames() {
        let state = fast_state();
        let out = route_post(
            &state,
            "/v1/chat/completions",
            r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("Content-Type: text/event-stream"),
            "streaming chat must set the SSE content type: {text:?}"
        );
        assert!(text.contains("data: "), "missing SSE data frames");
        assert!(
            text.contains("chat.completion.chunk"),
            "missing chunk object"
        );
        assert!(text.contains("[DONE]"), "missing terminal [DONE] frame");
        assert!(text.contains("\"usage\""), "missing usage frame");
    }

    #[test]
    fn route_fast_streaming_completions_emits_sse_frames() {
        let state = fast_state();
        let out = route_post(
            &state,
            "/v1/completions",
            r#"{"model":"gpt-4","prompt":"hi","stream":true}"#,
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("Content-Type: text/event-stream"),
            "streaming completions must set the SSE content type: {text:?}"
        );
        assert!(text.contains("data: "), "missing SSE data frames");
        assert!(text.contains("[DONE]"), "missing terminal [DONE] frame");
    }

    #[test]
    fn route_fast_non_streaming_chat_emits_json() {
        let state = fast_state();
        let out = route_post(
            &state,
            "/v1/chat/completions",
            r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#,
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("Content-Type: application/json"),
            "non-streaming chat must be JSON: {text:?}"
        );
        assert!(
            text.contains("chat.completion"),
            "missing completion object"
        );
        // Body must be well-formed JSON after the header/body split.
        let body = text.split("\r\n\r\n").nth(1).expect("has a body");
        let value: serde_json::Value = serde_json::from_str(body).expect("valid JSON body");
        assert_eq!(value["object"], "chat.completion");
    }

    /// A malformed or overflowing `Content-Length` must be refused at parse
    /// time; wrapping into an in-bounds slice later is what turned this into a
    /// panic. The error names the offending header so the engine can answer
    /// `400` instead of closing silently.
    #[test]
    fn malformed_content_length_is_rejected() {
        for value in [
            "18446744073709551616",
            "99999999999999999999999999",
            "abc",
            "-1",
        ] {
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {value}\r\n\r\n"
            );
            let error = parse_head(request.as_bytes())
                .expect_err("Content-Length: {value} must be refused");
            assert!(
                error.message().contains("Content-Length"),
                "the refusal must name the header: {error}"
            );
            assert!(
                error.message().contains(value),
                "the refusal must show the offending value: {error}"
            );
        }
    }

    /// Every duplicate is rejected, including two copies of the same value:
    /// these minimal parsers fail closed rather than defining a special case
    /// for request-smuggling-sensitive framing headers.
    #[test]
    fn duplicate_content_length_is_rejected() {
        for (first, second) in [(4, 5), (4, 4)] {
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {first}\r\nContent-Length: {second}\r\n\r\nabcd"
            );
            let error = parse_head(request.as_bytes()).expect_err("duplicate must be refused");
            assert!(error.message().contains("Content-Length"), "{error}");
        }
    }

    /// These engines have no de-chunking path; a chunked body would be
    /// reparsed as further requests.
    #[test]
    fn transfer_encoding_is_rejected() {
        let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let error = parse_head(chunked).expect_err("chunked must be refused");
        assert!(error.message().contains("Transfer-Encoding"), "{error}");
    }

    #[test]
    fn a_valid_request_still_parses_with_its_body_length() {
        let request =
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}";
        let head = parse_head(request).unwrap().unwrap();
        assert_eq!(head.body_len, 2);
        assert_eq!(head.head_len + head.body_len, request.len());
        assert!(head.is_post);
    }

    /// Fuzz-style edge: a `Content-Length` near `usize::MAX` parses (the engines
    /// refuse it by size), but `route_fast` must not trust it to slice the
    /// buffer. Overflowing and merely-too-long spans both get a closing 400.
    #[test]
    fn route_fast_refuses_a_body_span_outside_the_buffer() {
        let state = fast_state();
        for declared in [usize::MAX, usize::MAX - 1, usize::MAX / 2, 3] {
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {declared}\r\n\r\n{{}}"
            );
            let buf = request.into_bytes();
            let head = parse_head(&buf).unwrap().unwrap();
            assert_eq!(head.body_len, declared);
            let response = route_fast(&state, &head, &buf).expect("POST to a fast route answers");
            let text = String::from_utf8_lossy(&response);
            assert!(text.starts_with("HTTP/1.1 400 "), "{declared}: {text}");
            assert!(text.contains("Connection: close"), "{declared}: {text}");
        }
    }

    /// Fuzz-style edge: a fast-route POST `Head` paired with every truncation
    /// of its buffer. Method, path and body spans must not index past the
    /// buffer: a cut path routes as unknown (fallback / 404), a cut body is a
    /// closing framing 400, and the complete buffer is served.
    #[test]
    fn spans_outside_the_buffer_never_panic() {
        let state = fast_state();
        let body = r#"{"model":"m","input":"hi"}"#;
        let request = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let request = request.as_bytes();
        let head = parse_head(request).unwrap().unwrap();
        for len in 0..request.len() {
            let truncated = &request[..len];
            assert!(matches!(method_of(&head, truncated), "POST" | "?"));
            match route_fast(&state, &head, truncated) {
                None => {
                    assert!(
                        len < head.path_end,
                        "len {len}: a complete path is a fast route"
                    );
                    let response = route_minimal(&state, &head, truncated);
                    assert_eq!(response_status(&response), 404, "len {len}");
                }
                Some(response) => {
                    assert!(len >= head.path_end, "len {len}");
                    assert_eq!(response_status(&response), 400, "len {len}");
                    assert!(closes_after(&head, &response), "len {len}");
                }
            }
        }
        let served = route_fast(&state, &head, request).expect("complete request is served");
        assert_eq!(response_status(&served), 200);
        assert!(!closes_after(&head, &served));
    }

    /// A POST to a path the fast path does not serve must reach the engine's
    /// fallback (axum router / `route_minimal`) even when its declared body
    /// span is outside the buffer: only routes that slice the body judge it.
    #[test]
    fn non_fast_post_with_an_out_of_range_span_reaches_the_fallback() {
        let state = fast_state();
        for declared in [usize::MAX, 3] {
            let request = format!(
                "POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {declared}\r\n\r\n{{}}"
            );
            let buf = request.into_bytes();
            let head = parse_head(&buf).unwrap().unwrap();
            assert!(route_fast(&state, &head, &buf).is_none(), "{declared}");
            let response = route_minimal(&state, &head, &buf);
            assert_eq!(response_status(&response), 404, "{declared}");
        }
    }

    /// The engines' close decision honours a framing refusal's
    /// `Connection: close` even when the request asked for keep-alive.
    #[test]
    fn connection_closes_after_a_framing_400_on_a_keep_alive_request() {
        let state = fast_state();
        let request = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 99\r\n\r\n{}";
        let head = parse_head(request).unwrap().unwrap();
        assert!(head.keep_alive);
        let response = route_fast(&state, &head, request).expect("fast route answers");
        assert_eq!(response_status(&response), 400);
        assert!(closes_after(&head, &response));
        // A keep-alive success keeps the connection; a client close still closes.
        let ok = http_response("200 OK", "application/json", b"{}", true);
        assert!(!closes_after(&head, &ok));
        let close_request =
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}";
        let close_head = parse_head(close_request).unwrap().unwrap();
        assert!(closes_after(&close_head, &ok));
        // The header is matched case-insensitively in the head only, never in the body.
        assert!(response_closes_connection(
            b"HTTP/1.1 400 X\r\nconnection:  CLOSE \r\n\r\n"
        ));
        assert!(!response_closes_connection(
            b"HTTP/1.1 200 OK\r\nConnection: keep-alive\r\n\r\nConnection: close"
        ));
    }

    #[test]
    fn request_too_large_is_a_closed_413_naming_the_declared_length() {
        let response = request_too_large(Some(usize::MAX));
        let text = String::from_utf8(response).unwrap();
        assert!(text.starts_with("HTTP/1.1 413 "), "{text}");
        assert!(text.contains("Connection: close"), "{text}");
        assert_eq!(response_status(text.as_bytes()), 413);
        assert!(
            text.contains(&usize::MAX.to_string()),
            "the 413 must name the declared length: {text}"
        );
    }

    #[test]
    fn bad_request_framing_is_a_closed_400_naming_the_header() {
        let response = bad_request_framing("repeated Content-Length");
        let text = String::from_utf8(response).unwrap();
        assert!(text.starts_with("HTTP/1.1 400 "), "{text}");
        assert!(text.contains("Connection: close"), "{text}");
        assert_eq!(response_status(text.as_bytes()), 400);
        assert!(text.contains("Content-Length"), "{text}");
    }
}
