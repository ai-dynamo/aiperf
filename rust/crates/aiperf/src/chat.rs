// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! OpenAI-compatible interactive and single-shot chat client.
//!
//! Token counting uses the runtime tokenizer and streaming uses the shared SSE
//! reader so split UTF-8 and continued JSON frames follow the runtime contract.
//! All measurements use one injected [`aiperf_core::clock::Clock`].

use std::io::Write as _;
use std::sync::Arc;

use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::usage::UsageView;
use aiperf_core::transport_http_wire::sse::reader::read_sse;
use aiperf_core::transport_http_wire::transport::url::{append_url_path_suffix, split_url_query};
use aiperf_workloads::resolve::options::config::env::host_ssl_verify;
use anyhow::Context as _;
use futures::StreamExt as _;
use http_body_util::BodyExt as _;
use hyper::Request;
use serde_json::{Value, json};

const NANOS_PER_MILLIS: f64 = 1_000_000.0;
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

struct Chunk {
    perf_ns: u128,
    content: String,
    reasoning: String,
}

/// @env type: f64 seconds
/// @env default: const
/// @env description: Seconds to wait to establish a connection to the endpoint before a chat turn fails (Python AIPerf's Environment.CHAT.CONNECT_TIMEOUT). Kept short so an unreachable URL fails fast. Validated at startup: a non-numeric, non-finite, non-positive, or out-of-range duration value is an error naming this variable, showing the offending value, and stating the bound. The maximum rounded duration is 9223372036.854775807 seconds (i64::MAX nanoseconds).
const CHAT_CONNECT_TIMEOUT_ENV: &str = "AIPERF_CHAT_CONNECT_TIMEOUT";
const DEFAULT_CHAT_CONNECT_TIMEOUT_SECONDS: f64 = 10.0;
/// @env type: f64 seconds
/// @env default: const
/// @env description: Seconds to wait for the response head and for each subsequent streamed chunk before a chat turn fails (Python AIPerf's Environment.CHAT.READ_TIMEOUT). No overall cap, so long generations are never truncated mid-reply; fires only when the server stalls. Validated at startup: a non-numeric, non-finite, non-positive, or out-of-range duration value is an error naming this variable, showing the offending value, and stating the bound. The maximum rounded duration is 9223372036.854775807 seconds (i64::MAX nanoseconds).
const CHAT_READ_TIMEOUT_ENV: &str = "AIPERF_CHAT_READ_TIMEOUT";
const DEFAULT_CHAT_READ_TIMEOUT_SECONDS: f64 = 300.0;

/// Bound on a JSON response body read only to classify it as an error
/// envelope. An envelope is small; anything larger is not one, and the read
/// must stay bounded at this input boundary.
const MAX_JSON_BODY_BYTES: usize = 64 * 1024;

/// Resolve one chat timeout env knob: unset applies the oracle's
/// default; set values must round to at most 9223372036.854775807 seconds
/// (`i64::MAX` nanoseconds), with invalid values naming the variable.
fn chat_timeout(var: &'static str, default_seconds: f64) -> anyhow::Result<std::time::Duration> {
    let Some(raw) = aiperf_core::env::read_raw(var)? else {
        return Ok(std::time::Duration::from_secs_f64(default_seconds));
    };
    let seconds: f64 = raw.parse().map_err(|_| {
        anyhow::anyhow!(
            "{var} must be finite and within the supported duration range (0, 9223372036.854775807] seconds (got {raw:?})"
        )
    })?;
    anyhow::ensure!(
        seconds.is_finite() && seconds > 0.0,
        "{var} must be finite and within the supported duration range (0, 9223372036.854775807] seconds (got {raw:?})"
    );
    let duration = std::time::Duration::try_from_secs_f64(seconds)
        .with_context(|| format!("{var} must be finite and within the supported duration range (0, 9223372036.854775807] seconds (got {raw:?})"))?;
    anyhow::ensure!(
        duration.as_nanos() <= i64::MAX as u128,
        "{var} must be finite and within the supported duration range (0, 9223372036.854775807] seconds (got {raw:?})"
    );
    Ok(duration)
}

fn chat_completions_url(url: &str) -> String {
    // `normalize_http_url` is the shared authoring contract `profile` uses
    // (oracle `_FOREIGN_URI_SCHEMES`). A
    // scheme-less URL gets `http://`, but a bare foreign `scheme:opaque` form
    // (`data:8000`, `ws:8000`, `mailto:…`) is left intact so the scheme gate
    // refuses it instead of silently rewriting it to `http://data:8000` and
    // dialing it.
    let with_scheme = aiperf_workloads::resolve::options::config::values::normalize_http_url(url);
    // A base URL may carry a query string — Azure OpenAI requires
    // `?api-version=…` on every request. The shared
    // [`append_url_path_suffix`] puts the endpoint path in the path and
    // re-attaches the query verbatim; appending after the `?` would bury the
    // path inside the query.
    //
    // Chat and `profile` both keep the base query, but the bytes are not
    // identical, and this is not claimed as byte parity. `profile` dispatches
    // through `build_url_parsed`, which re-encodes every ordered pair with
    // Python `urlencode`, preserving repeats and blanks, so `?a=1&a=2` remains
    // `a=1&a=2`, `?x=a/b` becomes `x=a%2Fb`, `?flag` becomes `flag=`, and `%7e` becomes
    // `~`; and its `dedup_path_overlap` would turn
    // `…/deployments/d/chat/completions?…` into
    // `…/d/chat/completions/v1/chat/completions`. Chat sends the operator's
    // query verbatim and keeps the pasted path, which is the narrower choice
    // for a benchmarking tool: the endpoint receives exactly the query string
    // the operator supplied instead of a re-spelling of it.
    let (base, _) = split_url_query(&with_scheme);
    let base = base.trim_end_matches('/');
    // The suffix is this endpoint's own path policy; only the split/attach
    // mechanics are shared.
    let suffix = if base.ends_with("/chat/completions") {
        ""
    } else if base.ends_with("/v1") {
        "/chat/completions"
    } else {
        "/v1/chat/completions"
    };
    append_url_path_suffix(&with_scheme, suffix)
}

/// Resolve the transport scheme for a chat URL, refusing anything that is not
/// http/https. [`chat_completions_url`] leaves a foreign scheme intact (it
/// never rewrites `data:`/`ws:`/… to `http://`), so the refusal happens here —
/// before any socket is dialed — matching the oracle's "missing scheme or
/// host" rejection of a foreign-scheme URL.
fn chat_url_https(uri: &hyper::Uri) -> anyhow::Result<bool> {
    // An exact match is sufficient: `hyper::Uri` resolves `http://`/`https://`
    // case-insensitively at parse time and reports the canonical lower-case
    // spelling (`Scheme2::parse`, `http-1.5.0/src/uri/scheme.rs:266-284`), so
    // `HTTP://host` already arrives here as `Some("http")`.
    match uri.scheme_str() {
        Some("http") => Ok(false),
        Some("https") => Ok(true),
        other => anyhow::bail!("chat url must be http/https (got {other:?})"),
    }
}

/// The response `Content-Type`, when the server sent a valid header value.
fn response_content_type(headers: &hyper::HeaderMap) -> Option<&str> {
    headers
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
}

/// Whether a response says its body is JSON rather than an SSE stream.
///
/// Only an explicit JSON media type is admitted: a missing, empty, or
/// unparsable header keeps the SSE path, and a server that labels
/// its stream `text/plain` must not be misread as a JSON envelope.
fn is_json_content_type(content_type: Option<&str>) -> bool {
    let Some(content_type) = content_type else {
        return false;
    };
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    media_type == "application/json" || media_type.ends_with("+json")
}

/// The request target sent on the wire: the path **and** the query string. A
/// base URL may carry a query (Azure OpenAI requires `?api-version=…`), so
/// building the target from `uri.path()` alone would silently request a
/// different URL than the operator supplied.
fn request_target(uri: &hyper::Uri) -> &str {
    uri.path_and_query().map_or("/", |target| target.as_str())
}

/// Read a whole response body under the chat read deadline and a byte cap.
///
/// Every socket read in a turn is bounded by `CHAT_READ_TIMEOUT`: the oracle's
/// `sock_read` covers `resp.text()` on a non-2xx response and a JSON body
/// exactly as it covers the SSE stream, so a body read that is not raced
/// against the clock waits forever on a server that sends its response head and
/// then stalls — the turn hangs instead of failing at the deadline the user
/// configured. The SSE path below already races each frame; these two body
/// reads are the remaining socket reads in a turn.
///
/// The cap keeps the read bounded at this input boundary (an error envelope is
/// small, and [`MAX_JSON_BODY_BYTES`] is the same bound the envelope classifier
/// uses). Unlike `Limited`, which discards everything on overflow, the leading
/// bytes are kept: the caller prints only the first 500 characters of a
/// diagnostic, so a large proxy error page still yields its message instead of
/// an empty one. `truncated` reports that the cap was reached, so a caller that
/// must distinguish "the whole body" from "a prefix" can.
///
/// The third element reports a body-stream error observed before retention
/// stopped: the peer closed before the declared length, or framing was malformed.
/// A caller must not report an unparsable incomplete prefix as a successful empty
/// reply. A complete error envelope can still supply its diagnostic.
///
/// Once the body exceeds [`MAX_JSON_BODY_BYTES`], this reader stops without
/// draining the remainder. A later framing error is therefore not observed: an
/// over-cap non-envelope JSON reply retains the existing successful-empty result,
/// not a guarantee that its entire HTTP body completed.
async fn read_capped_body<B>(
    body: B,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    read_timeout_ns: i64,
    read_timeout_seconds: f64,
    what: &str,
) -> anyhow::Result<(bytes::Bytes, bool, Option<String>)>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::error::Error,
{
    read_capped_body_from(
        body,
        Vec::new(),
        clock,
        read_timeout_ns,
        read_timeout_seconds,
        what,
    )
    .await
}

/// [`read_capped_body`] continuing from bytes a caller has already buffered.
///
/// The JSON branch reads a prefix first to identify an object or array. The
/// prefix counts toward the cap, and its caller passes only the remaining
/// body-read budget so sniffing does not buy a second full timeout.
async fn read_capped_body_from<B>(
    body: B,
    collected: Vec<u8>,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    read_timeout_ns: i64,
    read_timeout_seconds: f64,
    what: &str,
) -> anyhow::Result<(bytes::Bytes, bool, Option<String>)>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::error::Error,
{
    let read = async {
        let mut body = body;
        let mut collected: Vec<u8> = collected;
        let mut truncated = collected.len() > MAX_JSON_BODY_BYTES;
        collected.truncate(MAX_JSON_BODY_BYTES);
        if truncated {
            return (bytes::Bytes::from(collected), true, None);
        }
        let mut read_error: Option<String> = None;
        while let Some(frame) = body.frame().await {
            // A read error keeps the collected prefix, unlike
            // `collect().unwrap_or_default()`, which discards every frame on
            // error. Also retain the cause so callers can reject an incomplete
            // reply rather than treating the prefix as a complete body.
            let frame = match frame {
                Ok(frame) => frame,
                Err(error) => {
                    // The body is incomplete. Keep the bytes already collected
                    // (a diagnostic prefix is still useful) and record why the
                    // read stopped, so a caller can tell a complete body from a
                    // prefix.
                    let mut message = error.to_string();
                    let mut source = std::error::Error::source(&error);
                    while let Some(cause) = source {
                        message.push_str(": ");
                        message.push_str(&cause.to_string());
                        source = cause.source();
                    }
                    read_error = Some(message);
                    break;
                }
            };
            let Ok(data) = frame.into_data() else {
                continue;
            };
            if data.is_empty() {
                continue;
            }
            let room = MAX_JSON_BODY_BYTES.saturating_sub(collected.len());
            if data.len() > room {
                collected.extend_from_slice(&data[..room]);
                truncated = true;
                break;
            }
            collected.extend_from_slice(&data);
        }
        (bytes::Bytes::from(collected), truncated, read_error)
    };
    tokio::select! {
        body = read => Ok(body),
        () = clock.clone().sleep(read_timeout_ns) => anyhow::bail!(
            "chat read timed out after {read_timeout_seconds}s waiting for the {what} (set by {CHAT_READ_TIMEOUT_ENV})"
        ),
    }
}

/// The leading bytes of a response body plus the unread remainder.
struct BodyPrefix<B> {
    bytes: Vec<u8>,
    rest: B,
    read_deadline_ns: i64,
}

/// Complete an object/array body within the prefix read's original budget.
async fn read_json_remainder<B>(
    prefix: BodyPrefix<B>,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    read_timeout_seconds: f64,
) -> anyhow::Result<(bytes::Bytes, bool, Option<String>)>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::error::Error,
{
    let remaining_ns = prefix
        .read_deadline_ns
        .saturating_sub(clock.now_ns())
        .max(0);
    read_capped_body_from(
        prefix.rest,
        prefix.bytes,
        clock,
        remaining_ns,
        read_timeout_seconds,
        "JSON response body",
    )
    .await
}

/// Read a response body under the chat read deadline until its first
/// non-whitespace byte, keeping the unread remainder.
///
/// `Content-Type` is a hint, not a contract. A server that labels its SSE
/// stream `application/json` is still streaming SSE, and the oracle reads the
/// body as framed events regardless of the header — `chat.py` hands
/// `resp.content` straight to `AsyncSSEStreamReader` with no content-type
/// branch. Deciding from the body instead — a JSON document starts with `{` or
/// `[`, an SSE stream with a field name such as `data:` or a `:` comment —
/// keeps a mislabeled stream flowing instead of reporting a successful empty
/// reply.
async fn read_body_prefix<B>(
    body: B,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    read_timeout_ns: i64,
    read_timeout_seconds: f64,
) -> anyhow::Result<BodyPrefix<B>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    let read_deadline_ns = clock.now_ns().saturating_add(read_timeout_ns);
    let read = async {
        let mut body = body;
        let mut bytes: Vec<u8> = Vec::new();
        let mut saw_content = false;
        while !saw_content {
            match body.frame().await {
                Some(Ok(frame)) => {
                    let Ok(data) = frame.into_data() else {
                        continue;
                    };
                    if data.is_empty() {
                        continue;
                    }
                    saw_content = data.iter().any(|byte| !byte.is_ascii_whitespace());
                    bytes.extend_from_slice(&data);
                    // A body that is nothing but whitespace is neither a JSON
                    // document nor a framed event; stop growing the prefix at
                    // the same bound the envelope classifier uses.
                    if bytes.len() > MAX_JSON_BODY_BYTES {
                        break;
                    }
                }
                Some(Err(error)) => anyhow::bail!("read body: {error}"),
                None => break,
            }
        }
        Ok(BodyPrefix {
            bytes,
            rest: body,
            read_deadline_ns,
        })
    };
    tokio::select! {
        prefix = read => prefix,
        () = clock.clone().sleep(read_timeout_ns) => anyhow::bail!(
            "chat read timed out after {read_timeout_seconds}s waiting for the response body (set by {CHAT_READ_TIMEOUT_ENV})"
        ),
    }
}

/// Whether a body's leading bytes begin a JSON document.
fn is_json_document(bytes: &[u8]) -> bool {
    matches!(
        bytes.iter().find(|byte| !byte.is_ascii_whitespace()),
        Some(b'{') | Some(b'[')
    )
}

/// One response body as the framed reader's byte source, mapping a body read
/// error to the transport error the SSE reader propagates.
fn framed_frames<B>(
    body: B,
) -> futures::stream::LocalBoxStream<'static, Result<bytes::Bytes, ErrorDetails>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin + 'static,
    B::Error: std::fmt::Display,
{
    http_body_util::BodyStream::new(body)
        .filter_map(|frame| async move {
            match frame {
                Ok(f) => f.into_data().ok().map(Ok),
                Err(e) => Some(Err(ErrorDetails::other(format!("read body: {e}")))),
            }
        })
        .boxed_local()
}

/// A framed byte source that replays an already-read prefix and then continues
/// with the unread remainder of the body.
fn framed_frames_from_prefix<B>(
    prefix: BodyPrefix<B>,
) -> futures::stream::LocalBoxStream<'static, Result<bytes::Bytes, ErrorDetails>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin + 'static,
    B::Error: std::fmt::Display,
{
    let BodyPrefix { bytes, rest, .. } = prefix;
    let head =
        futures::stream::once(async move { Ok::<_, ErrorDetails>(bytes::Bytes::from(bytes)) });
    head.chain(framed_frames(rest)).boxed_local()
}

/// Resolve the chat tokenizer through the shared local resolver
/// (`aiperf_engine::kernel::preparation::load_local_tokenizer`) that `profile` also
/// uses, so chat and profile agree on every local form: a directory holding
/// `tokenizer.json`, a directory holding a native tiktoken model file, and the
/// six built-in tiktoken encodings (`builtin` included;
/// `TiktokenEncoding::from_str`, the oracle's `TIKTOKEN_ENCODING_NAMES`). A
/// local path must be an existing directory: a bare tokenizer file is refused
/// rather than loaded, matching the oracle. Only a name that is
/// none of those falls through to a Hugging Face download, which is then
/// loaded through the same resolver.
async fn load_tokenizer(
    name: &str,
) -> anyhow::Result<Arc<dyn aiperf_core::model::exchange::TextTokenizer>> {
    use aiperf_engine::kernel::preparation::load_local_tokenizer;
    use aiperf_workloads::input::local_tokenizer::LocalTokenizerError;
    match load_local_tokenizer(Some(name)) {
        Ok(tokenizer) => Ok(tokenizer),
        Err(error @ LocalTokenizerError::Load { .. }) => Err(error.into()),
        Err(LocalTokenizerError::Unsupported { spec }) => {
            let dir = aiperf_core::tokenizers::download_hugging_face_tokenizer(&spec)
                .await
                .with_context(|| tokenizer_resolution_guidance(&spec))?;
            // The shared resolver addresses tokenizers by `&str`, so a
            // non-UTF-8 cache directory cannot be handed to it; fail closed
            // rather than lossily re-encoding the path to a different one.
            let directory = dir.to_str().with_context(|| {
                format!("resolved tokenizer directory for {spec:?} is not valid UTF-8")
            })?;
            load_local_tokenizer(Some(directory)).map_err(anyhow::Error::from)
        }
    }
}

/// Guidance attached to a Hugging Face tokenizer resolution failure (e.g. a
/// 404 for a name that is not a repository): tell the user how to escape the
/// lookup instead of leaving them at a raw download error.
fn tokenizer_resolution_guidance(name: &str) -> String {
    format!(
        "could not resolve tokenizer {name:?} from Hugging Face. \
         If {name:?} is not a Hugging Face repository, pass \
         --tokenizer <name> (e.g. --tokenizer builtin for a \
         zero-network tokenizer)"
    )
}

/// Provider usage-field normalization is a shared rule with one owner:
/// `aiperf_core::model::exchange::usage::UsageView`, the same type `profile` reads endpoint
/// usage through. Chat must not carry a second copy of the key-synonym lists
/// or the vendor envelope unwrapping — a narrower copy here is exactly how
/// chat drifted from the oracle's `Usage` model (Gemini `usageMetadata`,
/// Cohere `tokens`/`meta.tokens`, Bedrock `cacheReadInputTokens`, and the
/// Anthropic/Bedrock disjoint-input re-totalization).
///
/// `UsageView` reports `u64`; chat's stats block is rendered from `i64`, so a
/// count above `i64::MAX` is treated as absent, and a **negative** count is
/// absent too: `as_u64` (hence `UsageView`) rejects it.
fn prompt_tokens(usage: &Value) -> Option<i64> {
    usage_count(usage, |view| view.prompt_tokens())
}

fn cache_read_tokens(usage: &Value) -> Option<i64> {
    usage_count(usage, |view| view.prompt_cache_read_tokens())
}

fn usage_count(usage: &Value, read: impl Fn(UsageView<'_>) -> Option<u64>) -> Option<i64> {
    i64::try_from(read(UsageView::from_value(usage)?)?).ok()
}

fn format_stats(
    ttft_ns: Option<u128>,
    latency_ns: Option<u128>,
    osl: Option<usize>,
    reasoning_tokens: Option<usize>,
    isl: Option<i64>,
    cache_read: Option<i64>,
    token_count_failed: bool,
) -> String {
    // Distinguish three OSL states: tokens were generated and counted (the
    // full stats block), the reply was genuinely empty (no tokens), and
    // tokens were streamed but the local count failed (partial data — never
    // conflated with an empty reply).
    if token_count_failed {
        return "(token count unavailable)".to_string();
    }
    let (Some(ttft_ns), Some(latency_ns), Some(osl)) = (ttft_ns, latency_ns, osl) else {
        return "(no tokens received)".to_string();
    };
    if osl == 0 {
        return "(no tokens received)".to_string();
    }
    let latency_s = latency_ns as f64 / NANOS_PER_SECOND;
    let tps = if latency_s > 0.0 {
        osl as f64 / latency_s
    } else {
        0.0
    };
    let mut tokens_desc = format!("{osl} tokens");
    if let Some(r) = reasoning_tokens.filter(|&r| r > 0) {
        tokens_desc += &format!(", {r} reasoning");
    }
    let mut lines = vec![
        format!("TTFT: {:.2} ms", ttft_ns as f64 / NANOS_PER_MILLIS),
        format!("TPS:  {tps:.2} tokens/s ({tokens_desc} in {latency_s:.2}s)"),
    ];
    // ITL = (latency − ttft)/(osl−1), defined for osl ≥ 2.
    if osl >= 2 {
        let itl_ns = (latency_ns - ttft_ns) as f64 / (osl - 1) as f64;
        if itl_ns > 0.0 {
            let decode_tps = NANOS_PER_SECOND / itl_ns;
            lines.push(format!(
                "ITL:  {:.2} ms/token (decode {decode_tps:.2} tokens/s)",
                itl_ns / NANOS_PER_MILLIS
            ));
        }
    }
    if let (Some(isl), Some(cache_read)) = (isl, cache_read)
        && isl > 0
    {
        let rate = 100.0 * cache_read as f64 / isl as f64;
        lines.push(format!(
            "Cache: {cache_read}/{isl} prompt tokens cached ({rate:.1}%)"
        ));
    }
    lines.join("\n")
}

/// Build the TLS connector for one turn from the shared transport policy.
///
/// `chat` speaks HTTP/1.1 only, so it offers no ALPN protocol. Verification
/// comes from [`host_ssl_verify`] and the shared
/// `aiperf_core::transport_sdk::tls::client_config`, which `grpc-wire` also calls;
/// HTTP-wire's non-prepared policy consumes the same native root owner, so
/// without an authored CA bundle or client identity (which `chat` does not
/// offer) `chat` and `profile` agree about trust and verification.
fn tls_connector(ssl_verify: bool) -> tokio_rustls::TlsConnector {
    tokio_rustls::TlsConnector::from(aiperf_core::transport_sdk::tls::client_config(
        ssl_verify,
        Vec::new(),
    ))
}

/// Python truthiness for a streamed `usage` field, matching the oracle's
/// `if chunk.get("usage")` in `_consume_stream`: `null`, `false`, `0`, `""`,
/// `[]` and `{}` are falsy and never replace an earlier usage record; every
/// other JSON value is truthy.
fn is_truthy_usage(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn split_delta(delta: &Value) -> (String, String) {
    let content = delta
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    // The oracle selects the reasoning field with Python truthiness —
    // `delta.get("reasoning_content") or delta.get("reasoning")`
    // (`src/aiperf/cli_commands/_chat_stats.py:64-66` at oracle `a56e9873`) —
    // so a falsy `reasoning_content` falls through to the `reasoning` alias.
    // Selecting on key *presence* instead drops the alias entirely for a server
    // that pads every chunk with `"reasoning_content": null` (or `""`) beside a
    // populated `reasoning`, silently losing the reply's reasoning text, its
    // OSL contribution, and the history entry built from it.
    let reasoning = delta
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .or_else(|| delta.get("reasoning").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    (content, reasoning)
}

async fn stream_turn(
    url: &str,
    headers: &[(String, hyper::header::HeaderValue)],
    body: Vec<u8>,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
) -> anyhow::Result<(Vec<Chunk>, Option<Value>)> {
    let uri: hyper::Uri = url.parse().with_context(|| format!("bad url {url}"))?;
    let https = chat_url_https(&uri)?;
    // One conversion owns the two host spellings: the bracketed authority for
    // the `Host` header and the bare literal for `getaddrinfo`/TLS SNI
    // (`aiperf_core::transport_sdk::uri_target`, the same rule `profile`'s resolver
    // applies at `aiperf_core::transport_sdk::resolver`).
    let target =
        aiperf_core::transport_sdk::uri_target::uri_dial_target(&uri, if https { 443 } else { 80 })
            .context("url has no host")?;
    let authority = target.authority;
    let dial_host = target.dial_host;
    let port = target.port;

    // Load the native trust store before the TTFT window opens: its first load
    // is blocking file I/O, not connection setup.
    if https && host_ssl_verify()? {
        aiperf_core::transport_sdk::tls::native_root_cert_store();
    }

    // Include connection setup in TTFT and timestamp SSE arrivals on this clock.
    let start_ns = clock.now_ns();

    // Connect fails fast on an unreachable endpoint. Framed events
    // re-arm the read watchdog per chunk, never imposing a generation deadline.
    // Error bodies and JSON prefix/envelope reads have a cumulative body budget,
    // separate from the response-head budget; whitespace-only prefix drips count.
    let connect_timeout = chat_timeout(
        CHAT_CONNECT_TIMEOUT_ENV,
        DEFAULT_CHAT_CONNECT_TIMEOUT_SECONDS,
    )?;
    let read_timeout = chat_timeout(CHAT_READ_TIMEOUT_ENV, DEFAULT_CHAT_READ_TIMEOUT_SECONDS)?;

    let connect = async {
        let tcp = tokio::net::TcpStream::connect((dial_host.as_str(), port))
            .await
            .with_context(|| format!("connect {authority}"))?;
        if https {
            let connector = tls_connector(host_ssl_verify()?);
            let dnsname = rustls::pki_types::ServerName::try_from(dial_host.clone())
                .with_context(|| format!("invalid TLS server name {dial_host:?}"))?;
            let tls = connector
                .connect(dnsname, tcp)
                .await
                .context("TLS handshake")?;
            let (sender, conn) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tls))
                    .await
                    .context("https handshake")?;
            tokio::spawn(async move {
                let _ = conn.await;
            });
            Ok::<_, anyhow::Error>(sender)
        } else {
            let (sender, conn) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tcp))
                    .await
                    .context("http handshake")?;
            tokio::spawn(async move {
                let _ = conn.await;
            });
            Ok::<_, anyhow::Error>(sender)
        }
    };
    let mut sender = tokio::select! {
        result = connect => result?,
        () = clock.clone().sleep(connect_timeout.as_nanos() as i64) => {
            anyhow::bail!(
                "connect {authority} timed out after {}s (set by {CHAT_CONNECT_TIMEOUT_ENV})",
                connect_timeout.as_secs_f64()
            )
        }
    };

    let mut req = Request::builder()
        .method("POST")
        .uri(request_target(&uri))
        .header("Host", &authority)
        .header("Content-Type", "application/json");
    for (k, v) in headers {
        req = req.header(k, v);
    }
    // A URL may carry credentials (`http://user:pass@host:8000`). `profile`
    // derives `Authorization: Basic …` from exactly that userinfo, per
    // request, through the shared owner
    // (`aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic`
    // — the pinned oracle's yarl/aiohttp pipeline). Chat dials the same
    // operator-supplied URL, so it must send the same credential instead of
    // silently requesting an unauthenticated URL; without this the endpoint
    // answers 401 and the user sees a bare status with no hint that the
    // credential they pasted was dropped.
    //
    // An explicit `--api-key`/`OPENAI_API_KEY` is an authored credential
    // source and keeps today's behavior: it wins, and the URL's userinfo is
    // not also sent. (Profile refuses that combination outright; chat does
    // not, because the invocation works today and refusing it would be new
    // friction for no concrete harm.)
    let has_authored_authorization = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("authorization"));
    if !has_authored_authorization
        && let Some(credential) = aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(url)
            .map_err(|error| anyhow::anyhow!("{}", error.message))?
    {
        // The derivation yields `Basic <base64>`; base64 and the scheme are
        // ASCII, so this cannot fail in practice, but it is a header
        // boundary and stays checked.
        let mut value = hyper::header::HeaderValue::from_bytes(credential.as_bytes())
            .context("URL credentials cannot form a valid Authorization header")?;
        value.set_sensitive(true);
        req = req.header("Authorization", value);
    }
    let req = req.body(http_body_util::Full::new(bytes::Bytes::from(body)))?;
    // The oracle's sock_read covers waiting for the response head as well as
    // stalls between chunks, so the read deadline arms here.
    let read_timeout_ns = read_timeout.as_nanos() as i64;
    let read_timeout_seconds = read_timeout.as_secs_f64();
    let resp = tokio::select! {
        result = sender.send_request(req) => result.context("send request")?,
        () = clock.clone().sleep(read_timeout_ns) => {
            anyhow::bail!(
                "chat read timed out after {read_timeout_seconds}s waiting for the response (set by {CHAT_READ_TIMEOUT_ENV})"
            )
        }
    };
    let status = resp.status();
    if !status.is_success() {
        // OpenAI-compatible servers put the real diagnostic in the body. A
        // partial body is still the best diagnostic available, so the read
        // error is not surfaced here: the HTTP status already fails the turn.
        let (detail, _, _) = read_capped_body(
            resp.into_body(),
            clock,
            read_timeout_ns,
            read_timeout_seconds,
            "error response body",
        )
        .await?;
        let text = String::from_utf8_lossy(&detail);
        anyhow::bail!(
            "HTTP {status}: {}",
            text.trim().chars().take(500).collect::<String>()
        );
    }

    // A 200 does not mean the request succeeded. OpenAI-compatible servers
    // answer a rejected request with `{"error": …}` and HTTP 200, and that
    // body carries no SSE `data:` field, so the stream reader below delivers
    // nothing and the turn returns an empty reply — reporting a failed
    // request as a successful one, with the quick-command path exiting 0.
    // Only an explicitly JSON response takes this path: a server that labels
    // its stream `text/plain` (some do) must keep reaching the SSE reader,
    // and a genuinely empty `text/event-stream` completion is not an error.
    //
    // The header alone does not decide. A server that labels its SSE stream
    // `application/json` is still streaming SSE, and the oracle reads the body
    // as framed events whatever the header says (`chat.py` hands
    // `resp.content` straight to `AsyncSSEStreamReader`). The body's own first
    // non-whitespace byte does decide, so a mislabeled stream keeps flowing
    // instead of being reported as a successful empty reply.
    let body_stream = if is_json_content_type(response_content_type(resp.headers())) {
        let prefix = read_body_prefix(
            resp.into_body(),
            clock,
            read_timeout_ns,
            read_timeout_seconds,
        )
        .await?;
        if is_json_document(&prefix.bytes) {
            let (body, truncated, read_error) =
                read_json_remainder(prefix, clock, read_timeout_seconds).await?;
            // Re-serialize compactly so a pretty-printed envelope reaches the
            // classifier as one `data` payload; the envelope rule itself stays
            // in the shared owner the framed path uses. A body past the cap is
            // not an envelope — the bound this read replaced rejected it
            // outright.
            let envelope = (!truncated)
                .then(|| serde_json::from_slice::<Value>(&body).ok())
                .flatten()
                .and_then(|value| serde_json::to_string(&value).ok());
            if let Some(error) = envelope.as_deref().and_then(|payload| {
                aiperf_core::model::exchange::measure::SseMessage::from_data_line(payload, 0)
                    .error()
            }) {
                anyhow::bail!("HTTP {status}: {}", error.message);
            }
            // A complete error envelope retains precedence over framing errors.
            if let Some(error) = read_error {
                anyhow::bail!("HTTP {status}: incomplete response body: {error}");
            }
            // Not an error envelope: a non-SSE body yields no chunks, exactly
            // as it did before this check existed.
            return Ok((Vec::new(), None));
        }
        // Not a JSON document despite the header: read the rest as framed
        // events, starting with the bytes already buffered. The envelope cap
        // is not an SSE frame/total limit; the owning CLI spec's chat resource
        // decision records the ordinary reader's delimiter-less buffer risk.
        framed_frames_from_prefix(prefix)
    } else {
        framed_frames(resp.into_body())
    };
    // Per-chunk stall watchdog (the oracle's sock_read timeout): races each
    // next frame against the injected clock's sleep; a stall surfaces as one
    // error frame that aborts the turn, never a total cap.
    let body_stream = futures::stream::unfold(
        (body_stream, clock.clone()),
        move |(mut stream, clock)| async move {
            tokio::select! {
                item = stream.next() => item.map(|item| (item, (stream, clock))),
                () = clock.clone().sleep(read_timeout_ns) => Some((
                    Err(ErrorDetails::other(format!(
                        "chat read timed out after {read_timeout_seconds}s waiting for the next chunk (set by {CHAT_READ_TIMEOUT_ENV})"
                    ))),
                    (stream, clock),
                )),
            }
        },
    )
    .boxed_local();

    let mut chunks = Vec::new();
    let mut last_usage = None;
    // The shared reader deliberately drains through transport EOF, including
    // after a `[DONE]` sentinel, so an HTTP/1 connection can return to the
    // pool. Everything it delivers after the sentinel is transport drain, not
    // answer content: latching here keeps later deltas out of the printed
    // reply, the collected chunks, and the recorded conversation history.
    let mut completed = false;
    let stdout = std::io::stdout();
    read_sse(
        body_stream,
        clock.clone(),
        aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
        |msg| {
            if msg.is_done() {
                completed = true;
                return;
            }
            let Some(data) = msg.data() else { return };
            let Ok(chunk): Result<Value, _> = serde_json::from_str(&data) else {
                return;
            };
            // The usage record is a field of the stream, not answer content,
            // so it is latched even after the `[DONE]` sentinel: the oracle's
            // `_consume_stream` reads every frame the reader delivers and does
            // not stop at `[DONE]`, so a server that emits its usage chunk
            // last still supplies ISL and the prompt-cache line. The content
            // latch below keeps post-sentinel deltas out of the reply without
            // discarding the usage that arrived beside them.
            //
            // Only a truthy usage replaces an earlier one — the oracle's
            // `if chunk.get("usage")`, where an empty `{}` is falsy — so a
            // server that pads chunks with `"usage": {}` cannot erase the real
            // usage frame that arrived before it.
            if let Some(u) = chunk.get("usage").filter(|u| is_truthy_usage(u)) {
                last_usage = Some(u.clone());
            }
            if completed {
                return;
            }
            let Some(delta) = chunk
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
                .and_then(|c| c.get("delta"))
            else {
                return;
            };
            let (content, reasoning) = split_delta(delta);
            if content.is_empty() && reasoning.is_empty() {
                return;
            }
            let perf_ns = (msg.perf_ns - start_ns).max(0) as u128;
            {
                let mut h = stdout.lock();
                let _ = h.write_all(reasoning.as_bytes());
                let _ = h.write_all(content.as_bytes());
                let _ = h.flush();
            }
            chunks.push(Chunk {
                perf_ns,
                content,
                reasoning,
            });
        },
    )
    .await
    .map_err(|e| anyhow::anyhow!("sse stream error: {}", e.message))?;

    Ok((chunks, last_usage))
}

/// Tri-state token count for one generated text side: `None` = no text of
/// that kind was generated; `Some(None)` = text exists but the tokenizer
/// count failed; `Some(Some(n))` = counted. A failed count must not
/// masquerade as zero tokens, or a real reply would read as
/// "(no tokens received)".
fn count_generated_side(
    tok: &dyn aiperf_core::model::exchange::TextTokenizer,
    text: &str,
) -> Option<Option<usize>> {
    if text.is_empty() {
        None
    } else {
        Some(aiperf_core::model::exchange::TextTokenizer::count(tok, text).ok())
    }
}

/// Combine the two tri-state sides into the turn OSL. Returns the OSL and a
/// failure flag: any counting failure voids the whole OSL (a partial sum
/// would silently understate the sequence, so the stats block says so
/// instead); with both sides counted, oracle parity is `(None, None) ->
/// None`, otherwise the sum with each absent side treated as 0.
fn combine_osl(
    output_tokens: Option<Option<usize>>,
    reasoning_tokens: Option<Option<usize>>,
) -> (Option<usize>, bool) {
    let token_count_failed =
        matches!(output_tokens, Some(None)) || matches!(reasoning_tokens, Some(None));
    let osl = if token_count_failed {
        None
    } else {
        match (output_tokens, reasoning_tokens) {
            (None, None) => None,
            (o, r) => Some(o.flatten().unwrap_or(0) + r.flatten().unwrap_or(0)),
        }
    };
    (osl, token_count_failed)
}

/// Marks presentation failure separately from endpoint and transport failures.
#[derive(Debug)]
struct ChatOutputError(std::io::Error);

impl std::fmt::Display for ChatOutputError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, formatter)
    }
}

impl std::error::Error for ChatOutputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

/// Write a presentation line without panicking on a closed reader.
///
/// `BrokenPipe` is quiet success, not a termination signal: a REPL with live
/// stdin still waits for input until EOF. Other failures abort the command,
/// including when a completed turn's stats cannot be delivered.
fn emit_line(text: &str) -> Result<(), ChatOutputError> {
    aiperf_core::terminal::output::emit(&format!("{text}\n")).map_err(ChatOutputError)
}

/// Deliver the prompt before accepting input for a request.
///
/// The emitter retains its quiet-EPIPE policy, but any genuine output failure
/// must leave the next turn unread and propagate out of the REPL.
fn read_repl_line(
    input: &mut impl std::io::BufRead,
    emit_prompt: impl FnOnce() -> std::io::Result<()>,
) -> std::io::Result<Option<String>> {
    emit_prompt()?;
    let mut line = String::new();
    let read = input.read_line(&mut line)?;
    Ok((read != 0).then_some(line))
}

async fn run_turn(
    url: &str,
    headers: &[(String, hyper::header::HeaderValue)],
    model: &str,
    conversation: &Value,
    tok: &dyn aiperf_core::model::exchange::TextTokenizer,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
) -> anyhow::Result<String> {
    let payload = json!({
        "messages": conversation,
        "model": model,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let body = serde_json::to_vec(&payload)?;
    let (chunks, last_usage) = stream_turn(url, headers, body, clock).await?;
    emit_line("")?;
    let (block, assistant_text) = turn_stats_and_assistant_text(&chunks, last_usage.as_ref(), tok);
    emit_line(&block)?;
    Ok(assistant_text)
}

/// The per-turn stats block plus the assistant text the REPL records,
/// computed from the production stream output. Shared by `run_turn` (which
/// prints the block) and the golden replay (which asserts it), so a
/// regression in the stats computation cannot pass the replay.
fn turn_stats_and_assistant_text(
    chunks: &[Chunk],
    last_usage: Option<&Value>,
    tok: &dyn aiperf_core::model::exchange::TextTokenizer,
) -> (String, String) {
    let output: String = chunks.iter().map(|c| c.content.as_str()).collect();
    let reasoning: String = chunks.iter().map(|c| c.reasoning.as_str()).collect();
    let output_tokens = count_generated_side(tok, &output);
    let reasoning_tokens = count_generated_side(tok, &reasoning);
    // OSL counts the whole generated sequence — content + reasoning — matching
    // the oracle's OutputSequenceLengthMetric (output + reasoning, each treated
    // as 0 when absent). A reasoning-only reply (e.g. a thinking model whose
    // streamed deltas carry only `reasoning_content`) still has tokens, so
    // content-only counting must not drive the "(no tokens received)" branch.
    let (osl, token_count_failed) = combine_osl(output_tokens, reasoning_tokens);

    let content_ts: Vec<u128> = chunks.iter().map(|c| c.perf_ns).collect();
    let ttft_ns = content_ts.first().copied();
    let latency_ns = content_ts.last().copied();
    let isl = last_usage.and_then(prompt_tokens);
    let cache_read = last_usage.and_then(cache_read_tokens);

    let block = format_stats(
        ttft_ns,
        latency_ns,
        osl,
        reasoning_tokens.flatten(),
        isl,
        cache_read,
        token_count_failed,
    );
    (
        block,
        if !output.is_empty() {
            output
        } else {
            reasoning
        },
    )
}

/// Run `aiperf chat [--model M] [--url U] [--quick MSG] [--no-history]
/// [--system-prompt S] [--api-key K] [--tokenizer T]`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalChatArgs,
    >("aiperf chat", args)?
    else {
        return Ok(0);
    };
    let model = args.model;
    let url = args
        .url
        .unwrap_or_else(|| "http://localhost:8000".to_string());
    let system_prompt = args.system_prompt;
    let quick = args.quick;
    let history = !args.no_history;
    let api_key = args.api_key;
    let tokenizer = args.tokenizer;
    let model =
        model.ok_or_else(|| aiperf_core::terminal::output::usage_error("chat requires --model"))?;
    let url = chat_completions_url(&url);
    let mut headers: Vec<(String, hyper::header::HeaderValue)> = Vec::new();
    let credential = api_key
        .filter(|key| !key.is_empty())
        .map(|key| (std::ffi::OsString::from(key), "--api-key"))
        .or_else(|| std::env::var_os("OPENAI_API_KEY").map(|key| (key, "OPENAI_API_KEY")))
        .filter(|(key, _)| !key.is_empty());
    if let Some((key, source)) = credential {
        let mut value = b"Bearer ".to_vec();
        value.extend_from_slice(key.as_encoded_bytes());
        let mut value = hyper::header::HeaderValue::from_bytes(&value)
            .map_err(|_| anyhow::anyhow!("{source} cannot form a valid Authorization header"))?;
        value.set_sensitive(true);
        headers.push(("Authorization".into(), value));
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("tokio runtime")?;

    rt.block_on(async move {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            aiperf_core::clock::RealClock::new();
        // Refuse invalid chat timeout knobs at startup in every mode; an
        // immediate-EOF interactive session never resolves them per turn.
        chat_timeout(
            CHAT_CONNECT_TIMEOUT_ENV,
            DEFAULT_CHAT_CONNECT_TIMEOUT_SECONDS,
        )?;
        chat_timeout(CHAT_READ_TIMEOUT_ENV, DEFAULT_CHAT_READ_TIMEOUT_SECONDS)?;
        // Refuse an invalid `AIPERF_HTTP_SSL_VERIFY` at startup in every mode,
        // for the same reason as the timeouts: an immediate-EOF interactive
        // session never resolves it per turn, and a typo must not be reported
        // only after the user has typed a message. The warning below is the
        // policy warning `profile` emits for the same variable, from its one
        // owner next to the variable name; it describes the configured policy,
        // so it is printed for an `http://` session too.
        if !host_ssl_verify()? {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "WARNING: {}\n",
                aiperf_workloads::resolve::options::config::env::SSL_VERIFY_DISABLED_WARNING
            ));
        }
        // Tokenizer resolution matches profile's policy: an
        // explicit --tokenizer always wins; otherwise the model name is used,
        // except placeholder-looking model names fall back to the builtin
        // tokenizer with the oracle's warning instead of failing an offline
        // HuggingFace lookup (ported in
        // aiperf_core::config::model::tokenizer::is_placeholder_model_name).
        let tokenizer_name = match tokenizer.as_deref() {
            Some(explicit) => explicit.to_string(),
            None if aiperf_core::config::model::tokenizer::is_placeholder_model_name(&model) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "WARNING: {}\n",
                    aiperf_workloads::resolve::options::config::values::placeholder_tokenizer_warning(&model)
                ));
                "builtin".to_string()
            }
            None => model.clone(),
        };
        let tok = load_tokenizer(&tokenizer_name).await?;
        let mut system_messages: Vec<Value> = Vec::new();
        // The oracle composes the system message only for a truthy
        // `--system-prompt` (`[...] if system_prompt else []`), so an empty
        // value means "no system message" rather than an empty one. This is
        // command-specific oracle parity: the oracle's `profile` validator
        // rejects an empty prompt outright
        // (`config/dataset/system_prompt.py`), so the two commands legitimately
        // differ here and neither is being reconciled to the other.
        if let Some(sp) = system_prompt.as_deref().filter(|sp| !sp.is_empty()) {
            system_messages.push(json!({"role": "system", "content": sp}));
        }

        if let Some(q) = quick {
            let conv = build_messages(&system_messages, &[], &q);
            run_turn(&url, &headers, &model, &conv, tok.as_ref(), &clock).await?;
            return Ok(0);
        }

        let mut hist: Vec<Value> = Vec::new();
        emit_line("Please enter a message for the chat model (Ctrl-D to exit):")?;
        loop {
            let Some(line) = read_repl_line(&mut std::io::stdin().lock(), || {
                aiperf_core::terminal::output::emit("> ")
            })?
            else {
                emit_line("")?;
                break;
            };
            let msg = line.trim_end_matches(['\n', '\r']).to_string();
            let conv = build_messages(&system_messages, &hist, &msg);
            match run_turn(&url, &headers, &model, &conv, tok.as_ref(), &clock).await {
                Ok(assistant) => {
                    if history {
                        hist.push(json!({"role": "user", "content": msg}));
                        hist.push(json!({"role": "assistant", "content": assistant}));
                    }
                }
                // A delivered endpoint response followed by failed presentation
                // is an output failure, not a request failure we can retry.
                Err(error) if error.is::<ChatOutputError>() => return Err(error),
                Err(e) => {
                    // This arm renders the raw `anyhow` chain
                    // directly, bypassing both top-level renderers, and the
                    // loop keeps going after a failed turn — so a per-turn
                    // failure carrying an operator-supplied URL (for example
                    // `stream_turn`'s `bad url {url}`) would otherwise print
                    // the credential once per turn. Redact through the same
                    // process-boundary primitive the top-level renderers use.
                    let _ = aiperf_core::terminal::output::emit_err(
                        &crate::error_report::redact_rendered(format!("request failed: {e:#}\n")),
                    );
                }
            }
        }
        Ok::<i32, anyhow::Error>(0)
    })
}

fn build_messages(system: &[Value], history: &[Value], user: &str) -> Value {
    let mut msgs: Vec<Value> = system.to_vec();
    msgs.extend(history.iter().cloned());
    msgs.push(json!({"role": "user", "content": user}));
    Value::Array(msgs)
}

/// Thin access to actual private chat owners for native integration controls.
#[cfg(feature = "test-util")]
pub mod integration_support;

#[cfg(test)]
mod tests {
    // The env-serialization guard is held across `.await` deliberately:
    // every test runs its own `current_thread` runtime on its own thread,
    // so a blocked contender parks its thread without starving the holder's
    // single task — the std Mutex cannot deadlock here.
    #![allow(clippy::await_holding_lock)]
    use super::*;

    #[test]
    fn genuine_prompt_write_and_flush_errors_leave_the_next_turn_unread() {
        struct FailedPrompt {
            kind: std::io::ErrorKind,
            fail_on_flush: bool,
            written: Vec<u8>,
        }

        impl std::io::Write for FailedPrompt {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if !self.fail_on_flush {
                    return Err(self.kind.into());
                }
                self.written.extend_from_slice(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                if self.fail_on_flush {
                    Err(self.kind.into())
                } else {
                    Ok(())
                }
            }
        }

        for kind in [
            std::io::ErrorKind::StorageFull,
            std::io::ErrorKind::WouldBlock,
        ] {
            for fail_on_flush in [false, true] {
                let mut sink = FailedPrompt {
                    kind,
                    fail_on_flush,
                    written: Vec::new(),
                };
                let mut input = std::io::Cursor::new(b"must not dispatch\n");
                let error = read_repl_line(&mut input, || {
                    aiperf_core::terminal::output::emit_into(&mut sink, "> ")
                })
                .expect_err("a genuine prompt failure must propagate before reading input");
                assert_eq!(error.kind(), kind);
                assert_eq!(input.position(), 0, "failed prompt must not consume a turn");
                let expected = if fail_on_flush { &b"> "[..] } else { &b""[..] };
                assert_eq!(sink.written.as_slice(), expected);
            }
        }
    }

    #[test]
    fn a_delivered_prompt_preserves_line_and_eof_results() {
        for (source, expected) in [(&b"hello\n"[..], Some("hello\n")), (&b""[..], None)] {
            let mut input = std::io::Cursor::new(source);
            let mut sink = Vec::new();
            let line = read_repl_line(&mut input, || {
                aiperf_core::terminal::output::emit_into(&mut sink, "> ")
            })
            .expect("a delivered prompt permits the read");
            assert_eq!(line.as_deref(), expected);
            assert_eq!(sink, b"> ");
        }
    }

    #[path = "oracle_golden.rs"]
    mod oracle_golden;

    #[path = "../../../tests/support/chat_env.rs"]
    mod chat_env;
    use chat_env::{CHAT_ENV_GUARD, ChatEnvRestore};
    #[path = "../../../tests/support/chat_oracle_fixture.rs"]
    mod oracle_fixture;
    use oracle_fixture::*;

    #[test]
    fn cli_key_control_bytes_are_refused_before_connecting() {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("bind credential guard fixture");
        listener
            .set_nonblocking(true)
            .expect("nonblocking credential fixture");
        let url = format!(
            "http://{}",
            listener.local_addr().expect("credential fixture address")
        );
        // NUL cannot cross OS argv; invoke the same native argument-vector path.
        for key in ["fixture-cli-\r", "fixture-cli-\n", "fixture-cli-\0"] {
            let args: Vec<String> = [
                "--model",
                "mock-model",
                "--url",
                &url,
                "--tokenizer",
                "builtin",
                "--quick",
                "hello",
                "--api-key",
                key,
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            let error = run(&args).expect_err("invalid CLI key must refuse");
            let diagnostic = format!("{error:#}");
            assert!(diagnostic.contains("--api-key cannot form a valid Authorization header"));
            assert!(
                !diagnostic.contains("fixture-cli-"),
                "credential value reached diagnostic"
            );
            assert!(
                matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
                "invalid credential attempted a network connection"
            );
        }
    }

    /// Unset applies the oracle default; set values must be
    /// positive finite seconds, with invalid values naming the variable
    /// (the oracle's `gt=0.0` field rule).
    #[test]
    fn chat_timeout_defaults_and_validates() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::remove_var(CHAT_CONNECT_TIMEOUT_ENV) };
        assert_eq!(
            chat_timeout(CHAT_CONNECT_TIMEOUT_ENV, 10.0).expect("default applies"),
            std::time::Duration::from_secs_f64(10.0)
        );
        {
            let _env = ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "2.5");
            assert_eq!(
                chat_timeout(CHAT_CONNECT_TIMEOUT_ENV, 10.0).expect("valid float parses"),
                std::time::Duration::from_secs_f64(2.5)
            );
        }
        for bad in ["banana", "0", "-1", "inf"] {
            let _env = ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, bad);
            let error = chat_timeout(CHAT_CONNECT_TIMEOUT_ENV, 10.0)
                .expect_err("invalid values must refuse");
            let message = format!("{error:#}");
            assert!(
                message.contains(CHAT_CONNECT_TIMEOUT_ENV),
                "{bad}: the refusal must name the variable: {message}"
            );
            assert!(
                message.contains("9223372036.854775807"),
                "{bad}: the refusal must state the bound: {message}"
            );
            assert!(
                message.contains(&format!("{bad:?}")),
                "{bad}: the refusal must show the offending value: {message}"
            );
        }
    }

    #[test]
    fn chat_timeout_accepts_the_last_whole_second_in_range() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for var in [CHAT_CONNECT_TIMEOUT_ENV, CHAT_READ_TIMEOUT_ENV] {
            let _env = ChatEnvRestore::set(var, "9223372036");
            assert_eq!(
                chat_timeout(var, 10.0).expect("in-range duration"),
                std::time::Duration::from_secs(9_223_372_036)
            );
        }
    }

    #[test]
    fn chat_timeout_fractional_nanosecond_range_boundary() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ceiling = i64::MAX as f64 / 1_000_000_000.0;
        let below = f64::from_bits(ceiling.to_bits() - 1);
        for var in [CHAT_CONNECT_TIMEOUT_ENV, CHAT_READ_TIMEOUT_ENV] {
            let _env = ChatEnvRestore::set(var, &below.to_string());
            let duration = chat_timeout(var, 10.0).expect("adjacent in-range float");
            assert!(duration.as_nanos() <= i64::MAX as u128);
            assert_eq!(
                duration,
                std::time::Duration::try_from_secs_f64(below).expect("duration")
            );
            let _env = ChatEnvRestore::set(var, &ceiling.to_string());
            let message = format!(
                "{:#}",
                chat_timeout(var, 10.0).expect_err("adjacent out-of-range float")
            );
            assert!(message.contains(var), "{message}");
            assert!(message.contains("(0, 9223372036.854775807]"), "{message}");
        }
    }

    #[test]
    fn chat_timeout_overflow_names_the_variable() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for var in [CHAT_CONNECT_TIMEOUT_ENV, CHAT_READ_TIMEOUT_ENV] {
            for value in ["1e300", "18446744073709551616", "9223372037", "1e10"] {
                let _env = ChatEnvRestore::set(var, value);
                let error = chat_timeout(var, 10.0).expect_err("overflow must refuse");
                let message = format!("{error:#}");
                assert!(message.contains(var), "{message}");
                assert!(message.contains("duration range"), "{message}");
                assert!(
                    message.contains("9223372036.854775807"),
                    "{value}: the refusal must state the bound: {message}"
                );
                assert!(
                    message.contains(&format!("{value:?}")),
                    "{value}: the refusal must show the offending value: {message}"
                );
            }
        }
    }

    #[test]
    fn hf_download_failure_message_guides_to_the_tokenizer_override() {
        // When the tokenizer name is not a Hugging Face repository
        // (e.g. a 404), the error must tell the user how to escape the lookup
        // instead of leaving them at a raw download failure. The guidance is
        // attached as anyhow context on the download error; assert the full
        // message chain carries it without hitting the network.
        let name = "definitely/not-a-real-repo";
        let error = anyhow::anyhow!("request failed with status 404")
            .context(tokenizer_resolution_guidance(name));
        let message = format!("{error:#}");
        assert!(
            message.contains("could not resolve tokenizer \"definitely/not-a-real-repo\""),
            "{message}"
        );
        assert!(message.contains("--tokenizer <name>"), "{message}");
        assert!(message.contains("--tokenizer builtin"), "{message}");
        assert!(
            message.contains("request failed with status 404"),
            "{message}"
        );
    }

    #[test]
    fn resolves_chat_completion_urls() {
        assert_eq!(
            chat_completions_url("localhost:8000"),
            "http://localhost:8000/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://h:8000/"),
            "http://h:8000/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://h:8000/v1"),
            "http://h:8000/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://h/openai/v1/chat/completions"),
            "http://h/openai/v1/chat/completions"
        );
        // A query string stays a query string: the endpoint path is appended to
        // the path, not to the query.
        assert_eq!(
            chat_completions_url("http://h/openai?api-version=2024-02-01"),
            "http://h/openai/v1/chat/completions?api-version=2024-02-01"
        );
        assert_eq!(
            chat_completions_url("http://h/v1?api-version=2024-02-01"),
            "http://h/v1/chat/completions?api-version=2024-02-01"
        );
        assert_eq!(
            chat_completions_url(
                "http://h/openai/deployments/d/chat/completions?api-version=2024-02-01"
            ),
            "http://h/openai/deployments/d/chat/completions?api-version=2024-02-01"
        );
        // A fragment is never sent, so it is dropped rather than re-attached.
        assert_eq!(
            chat_completions_url("http://h/openai?api-version=1#frag"),
            "http://h/openai/v1/chat/completions?api-version=1"
        );
    }

    #[test]
    fn request_target_keeps_the_query_string() {
        let with_query: hyper::Uri = "http://h/openai/v1/chat/completions?api-version=2024-02-01"
            .parse()
            .expect("query-bearing url");
        assert_eq!(
            request_target(&with_query),
            "/openai/v1/chat/completions?api-version=2024-02-01"
        );
        let bare: hyper::Uri = "http://h/v1/chat/completions".parse().expect("plain url");
        assert_eq!(request_target(&bare), "/v1/chat/completions");
    }

    /// A base URL may carry a query string: Azure OpenAI requires
    /// `?api-version=…` on every request. The request target on the wire must
    /// keep it, because `profile` keeps the base URL's query too: the plain-HTTP
    /// builder it dispatches through, `build_url_parsed`
    /// (`aiperf_core::transport_http_wire::transport::url`), carries
    /// every parsed base-query pair into the request URL, and
    /// `inference_url_matches_final_dispatch_normalization` in that module
    /// pins `http://h/proxy/?tenant=blue` resolving to
    /// `http://h/proxy/q8-custom?tenant=blue`. (That is the plain-HTTP
    /// contract, not `sagemaker_url`'s "Query and fragment are preserved"
    /// in `url.rs`, which is a different builder.) Sending only
    /// `uri.path()` silently requests a different URL than the operator
    /// supplied.
    #[test]
    fn stream_turn_sends_the_base_url_query_string() {
        use std::io::{BufRead as _, BufReader, Write as _};

        // `stream_turn` reads both timeout knobs through `chat_timeout`, and
        // `cargo test --lib` runs the whole module in one process on many
        // threads. Without this guard the sibling timeout tests can be midway
        // through writing `"banana"`/`"0"`/`"-1"`/`"inf"` when this test reads,
        // which turns the turn into an `Err` and panics the `expect` below —
        // and reading the environment while another thread writes it is
        // unsound. Take the guard and pin both knobs to the production
        // defaults, as the golden replay does.
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _knobs = [
            ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
            ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
        ];

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind query fixture");
        let address = listener.local_addr().expect("query fixture address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept query fixture");
            let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
            let mut request_line = String::new();
            reader
                .read_line(&mut request_line)
                .expect("read the request line");
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).expect("read a header") == 0 || header == "\r\n" {
                    break;
                }
            }
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n";
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .expect("write the fixture response");
            stream.flush().expect("flush the fixture response");
            request_line
        });

        let url = chat_completions_url(&format!("http://{address}/openai?api-version=2024-02-01"));
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime
            .block_on(stream_turn(&url, &[], b"{}".to_vec(), &clock))
            .expect("the fixture turn completes");

        let request_line = server.join().expect("fixture server thread");
        assert_eq!(
            request_line.trim_end(),
            "POST /openai/v1/chat/completions?api-version=2024-02-01 HTTP/1.1",
            "resolved url: {url}"
        );
    }

    /// Serve one SSE turn on `listener` and return the request head lines.
    fn serve_one_turn(listener: std::net::TcpListener) -> std::thread::JoinHandle<Vec<String>> {
        use std::io::{BufRead as _, BufReader, Write as _};
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept fixture connection");
            let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
            let mut lines = Vec::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).expect("read a head line") == 0 || line == "\r\n" {
                    break;
                }
                lines.push(line.trim_end().to_string());
            }
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n";
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .expect("write the fixture response");
            stream.flush().expect("flush the fixture response");
            lines
        })
    }

    /// Pin both timeout knobs to the production defaults and take the env
    /// guard, exactly as the query-string test does.
    fn pin_chat_timeouts() -> (std::sync::MutexGuard<'static, ()>, [ChatEnvRestore; 2]) {
        let guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let knobs = [
            ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
            ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
        ];
        (guard, knobs)
    }

    fn run_fixture_turn(url: &str, headers: &[(String, hyper::header::HeaderValue)]) {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime
            .block_on(stream_turn(url, headers, b"{}".to_vec(), &clock))
            .expect("the fixture turn completes");
    }

    /// Run `read_capped_body` over `body` on a virtual clock that the test
    /// advances past `read_timeout_ns` once the read has parked.
    ///
    /// The error bound preserves the body failure's diagnostic source chain.
    fn read_body_under_deadline<B>(
        body: B,
        read_timeout_ns: i64,
        read_timeout_seconds: f64,
    ) -> anyhow::Result<(bytes::Bytes, bool, Option<String>)>
    where
        B: hyper::body::Body<Data = bytes::Bytes> + Unpin + 'static,
        B::Error: std::error::Error,
    {
        let sim = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = sim.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async move {
            let advance = sim;
            tokio::task::spawn_local(async move {
                // The read parks on the clock before this task is polled, so
                // the deadline is registered by the time it fires.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                advance.advance_to(2 * read_timeout_ns);
            });
            read_capped_body(
                body,
                &clock,
                read_timeout_ns,
                read_timeout_seconds,
                "error response body",
            )
            .await
        })
    }

    /// A response body that never completes must fail at `CHAT_READ_TIMEOUT`.
    ///
    /// The oracle's `sock_read` bounds `resp.text()` on a non-2xx response and a
    /// JSON body exactly as it bounds the SSE stream, so a server that sends its
    /// response head and then stalls fails the oracle at the deadline. Reading
    /// the body without racing the clock made the native turn wait forever
    /// instead: it was the one socket read in a turn that no deadline covered.
    #[test]
    fn a_stalled_response_body_fails_at_the_read_deadline() {
        let body = http_body_util::StreamBody::new(futures::stream::poll_fn(
            |_| -> std::task::Poll<
                Option<Result<hyper::body::Frame<bytes::Bytes>, std::convert::Infallible>>,
            > { std::task::Poll::Pending },
        ));
        let error = read_body_under_deadline(body, 500_000_000, 0.5)
            .expect_err("a body that never completes must time out");
        assert!(
            error.to_string().contains(
                "chat read timed out after 0.5s waiting for the error response body \
                 (set by AIPERF_CHAT_READ_TIMEOUT)"
            ),
            "unexpected error: {error:#}"
        );
    }

    /// The byte cap keeps the *leading* bytes: the caller prints only the first
    /// 500 characters of a diagnostic, so a large proxy error page must still
    /// yield its message instead of being discarded whole.
    #[test]
    fn a_body_past_the_cap_keeps_its_leading_bytes() {
        for (len, expected_truncated) in [
            (MAX_JSON_BODY_BYTES - 1, false),
            (MAX_JSON_BODY_BYTES, false),
        ] {
            let payload = vec![b'd'; len];
            let body =
                http_body_util::StreamBody::new(futures::stream::iter(std::iter::once(Ok::<
                    _,
                    std::convert::Infallible,
                >(
                    hyper::body::Frame::data(bytes::Bytes::from(payload)),
                ))));
            let (collected, truncated, read_error) =
                read_body_under_deadline(body, 500_000_000, 0.5)
                    .expect("a complete body reads before the deadline");
            assert_eq!(collected.len(), len, "len={len}");
            assert_eq!(truncated, expected_truncated, "len={len}");
            assert_eq!(read_error, None, "a complete body has no read error");
        }

        // A body larger than the cap is cut at the cap, keeping the prefix.
        let body = http_body_util::StreamBody::new(futures::stream::iter(std::iter::once(Ok::<
            _,
            std::convert::Infallible,
        >(
            hyper::body::Frame::data(bytes::Bytes::from(vec![b'e'; MAX_JSON_BODY_BYTES + 32])),
        ))));
        let (collected, truncated, read_error) =
            read_body_under_deadline(body, 500_000_000, 0.5).expect("an oversized body reads");
        assert_eq!(collected.len(), MAX_JSON_BODY_BYTES);
        assert!(truncated);
        assert_eq!(read_error, None, "the cap is not a read error");
        assert!(
            collected.iter().all(|&byte| byte == b'e'),
            "prefix preserved"
        );
    }

    #[test]
    fn a_buffered_body_obeys_the_cap_even_at_eof() {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime.block_on(async {
            for len in [
                MAX_JSON_BODY_BYTES - 1,
                MAX_JSON_BODY_BYTES,
                MAX_JSON_BODY_BYTES + 32,
            ] {
                let (body, truncated, read_error) = read_capped_body_from(
                    http_body_util::Empty::<bytes::Bytes>::new(),
                    vec![b' '; len],
                    &clock,
                    500_000_000,
                    0.5,
                    "JSON response body",
                )
                .await
                .expect("buffered bytes need no further reads");
                assert_eq!(read_error, None);
                assert_eq!(body.len(), len.min(MAX_JSON_BODY_BYTES), "len={len}");
                assert_eq!(truncated, len > MAX_JSON_BODY_BYTES, "len={len}");
            }

            let mut payload = vec![b' '; MAX_JSON_BODY_BYTES - 16];
            payload.extend_from_slice(br#"{"error":{"message":"past cap"}}"#);
            for frame_size in [payload.len(), MAX_JSON_BODY_BYTES - 1] {
                let frames: Vec<_> = payload
                    .chunks(frame_size)
                    .map(|chunk| {
                        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(
                            bytes::Bytes::copy_from_slice(chunk),
                        ))
                    })
                    .collect();
                let prefix = read_body_prefix(
                    http_body_util::StreamBody::new(futures::stream::iter(frames)),
                    &clock,
                    500_000_000,
                    0.5,
                )
                .await
                .expect("read whitespace-padded prefix");
                assert!(is_json_document(&prefix.bytes));
                let (body, truncated, read_error) = read_capped_body_from(
                    prefix.rest,
                    prefix.bytes,
                    &clock,
                    500_000_000,
                    0.5,
                    "JSON response body",
                )
                .await
                .expect("read remainder");
                assert_eq!(read_error, None);
                assert_eq!(body.len(), MAX_JSON_BODY_BYTES);
                assert!(truncated, "frame_size={frame_size}");
            }
        });
    }

    #[test]
    fn json_prefix_and_remainder_share_one_read_budget() {
        let sim = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = sim.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async move {
            let advance = sim.clone();
            let mut sent_prefix = false;
            let body = http_body_util::StreamBody::new(futures::stream::poll_fn(move |_| {
                if sent_prefix {
                    return std::task::Poll::Pending;
                }
                sent_prefix = true;
                advance.advance_to(400_000_000);
                std::task::Poll::Ready(Some(Ok::<_, std::convert::Infallible>(
                    hyper::body::Frame::data(bytes::Bytes::from_static(b" {")),
                )))
            }));
            let prefix = read_body_prefix(body, &clock, 500_000_000, 0.5)
                .await
                .expect("the prefix arrives before the deadline");
            assert!(is_json_document(&prefix.bytes));
            let advance = sim.clone();
            tokio::task::spawn_local(async move {
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                advance.advance_to(500_000_000);
                // A replenished timeout must fail this assertion, not hang.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                advance.advance_to(1_000_000_000);
            });
            let error = read_json_remainder(prefix, &clock, 0.5)
                .await
                .expect_err("the remainder must retain only the unspent 0.1s");
            assert_eq!(clock.now_ns(), 500_000_000);
            assert!(error.to_string().contains("after 0.5s"), "{error:#}");
            assert!(
                error.to_string().contains("JSON response body"),
                "{error:#}"
            );
        });
    }

    /// A body read error keeps the frames already collected.
    ///
    /// This is the error path `collect().unwrap_or_default()` got wrong: on
    /// error it returns `Bytes::default()` — empty — discarding every frame
    /// read before the failure. A proxy that streams part of its error page and
    /// then resets the connection would therefore yield no diagnostic at all,
    /// which is the case this read exists to make legible. The assertion is on
    /// the collected prefix, so restoring the discard fails here rather than
    /// silently degrading the message.
    #[test]
    fn a_body_read_error_keeps_the_bytes_already_collected() {
        let body = http_body_util::StreamBody::new(futures::stream::iter(vec![
            Ok(hyper::body::Frame::data(bytes::Bytes::from_static(
                b"{\"error\":\"upstream unavailable",
            ))),
            Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "peer reset mid-body",
            )),
        ]));
        let (collected, truncated, read_error) = read_body_under_deadline(body, 500_000_000, 0.5)
            .expect("a read error retains the bytes already collected");
        assert_eq!(
            collected.as_ref(),
            b"{\"error\":\"upstream unavailable",
            "the frames read before the error must survive it"
        );
        assert!(!truncated, "an error is not the cap being reached");
        assert!(
            read_error.is_some_and(|error| error.contains("peer reset mid-body")),
            "the framing cause must survive with the prefix"
        );
    }

    /// A 200 JSON body below the retention cap that ends before its declared
    /// length is an incomplete exchange, not an empty completion.
    ///
    /// `read_capped_body` keeps the bytes it collected when the body stream
    /// errors, and the JSON branch must not treat that unparsable prefix as
    /// "not an error envelope" and return an empty reply (which would print
    /// "(no tokens received)" and exit 0 for a truncated response). The oracle's
    /// `AsyncSSEStreamReader` over `resp.content` raises `ClientPayloadError` for the same wire, so the
    /// turn must fail instead. Drives the quick-command surface so the
    /// assertion is on what a user actually sees.
    #[test]
    fn a_truncated_json_body_is_not_a_successful_empty_reply() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_truncated_json_body_is_not_a_successful_empty_reply"
            ),
            &[],
        ) {
            return;
        }
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let address = listener.local_addr().expect("fixture address");
        let server = std::thread::spawn(move || {
            use std::io::{BufRead as _, BufReader, Write as _};
            let (mut stream, _) = listener.accept().expect("accept fixture connection");
            let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).expect("read a head line") == 0 || line == "\r\n" {
                    break;
                }
            }
            // Declare 200 bytes, deliver an incomplete JSON envelope, then close.
            let response = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                 Content-Length: 200\r\nConnection: close\r\n\r\n\
                 {\"error\": {\"message\": \"boom\"";
            stream
                .write_all(response)
                .expect("write the truncated fixture response");
            stream.flush().expect("flush the fixture response");
        });

        let error = run_quick_against(address).expect_err("a truncated JSON body must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("incomplete response body"),
            "the refusal must name the incomplete body: {message}"
        );
        assert!(
            message.contains("end of file before message length reached"),
            "the framing cause must reach the user: {message}"
        );
        server.join().expect("fixture server thread");
    }

    /// A URL may carry credentials. `profile` derives `Authorization: Basic …`
    /// from that userinfo per request through
    /// `aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic`
    /// (`aiperf_engine::transports::endpoint_binding`);
    /// chat dials the same operator-supplied URL, so it must send the same
    /// credential. Dropping it silently requests a different (unauthenticated)
    /// URL than the operator supplied.
    #[test]
    fn stream_turn_sends_url_userinfo_credentials() {
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind userinfo fixture");
        let address = listener.local_addr().expect("userinfo fixture address");
        let server = serve_one_turn(listener);
        let url = chat_completions_url(&format!("http://user:pass@{address}/v1"));
        run_fixture_turn(&url, &[]);
        let lines = server.join().expect("fixture server thread");
        assert!(
            lines
                .iter()
                .any(|line| line == "authorization: Basic dXNlcjpwYXNz"),
            "resolved url: {url}\nhead: {lines:#?}"
        );
    }

    /// An explicit `--api-key`/`OPENAI_API_KEY` is an authored credential
    /// source and keeps today's behavior: it wins, and the URL's userinfo is
    /// not also sent.
    #[test]
    fn explicit_authorization_wins_over_url_userinfo() {
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind precedence fixture");
        let address = listener.local_addr().expect("precedence fixture address");
        let server = serve_one_turn(listener);
        let url = chat_completions_url(&format!("http://user:pass@{address}/v1"));
        let mut bearer = hyper::header::HeaderValue::from_static("Bearer explicit");
        bearer.set_sensitive(true);
        run_fixture_turn(&url, &[("Authorization".to_string(), bearer)]);
        let lines = server.join().expect("fixture server thread");
        let authorizations: Vec<&String> = lines
            .iter()
            .filter(|line| line.to_ascii_lowercase().starts_with("authorization:"))
            .collect();
        assert_eq!(
            authorizations,
            vec!["authorization: Bearer explicit"],
            "{lines:#?}"
        );
    }

    /// An IPv6 literal endpoint must be dialable. `hyper::Uri::host()` keeps
    /// the literal's brackets (`[::1]`), which is the form the `Host` header
    /// needs but not the form `getaddrinfo` accepts: `TcpStream::connect`
    /// resolves the host string, and `getaddrinfo("[::1]")` fails with
    /// `EAI_NONAME`. `profile`'s resolver strips the brackets before its
    /// lookup (`aiperf_core::transport_sdk::resolver`), so the
    /// same endpoint works there — chat must dial the same host.
    ///
    /// The conversion assertions run on **every** host and are the regression
    /// guard; the loopback dial below is the end-to-end proof and needs an
    /// IPv6 loopback, which some sandboxes and CI images disable. That part
    /// says so out loud when it cannot run instead of passing silently.
    #[test]
    fn stream_turn_dials_an_ipv6_loopback_literal() {
        use std::io::{BufRead as _, BufReader, Write as _};

        let url = "http://[::1]:8080/v1/chat/completions";
        let uri: hyper::Uri = url.parse().expect("test URL parses");
        let dial = aiperf_core::transport_sdk::uri_target::uri_dial_target(&uri, 80)
            .expect("test URL has a host");
        assert_eq!(dial.dial_host, "::1", "the dial host must be bare");
        assert_eq!(
            dial.authority, "[::1]:8080",
            "the Host header must keep the brackets"
        );

        let Ok(listener) = std::net::TcpListener::bind("[::1]:0") else {
            eprintln!(
                "note: no IPv6 loopback on this host; the conversion assertions above ran, \
                 the end-to-end dial did not"
            );
            return;
        };
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _knobs = [
            ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
            ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
        ];
        let address = listener.local_addr().expect("ipv6 fixture address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept ipv6 fixture");
            let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
            let mut request_line = String::new();
            reader
                .read_line(&mut request_line)
                .expect("read the request line");
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).expect("read a header") == 0 || header == "\r\n" {
                    break;
                }
            }
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"v6\"}}]}\n\ndata: [DONE]\n\n";
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .expect("write the fixture response");
            stream.flush().expect("flush the fixture response");
            request_line
        });

        let url = format!("http://[::1]:{}/v1/chat/completions", address.port());
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime
            .block_on(stream_turn(&url, &[], b"{}".to_vec(), &clock))
            .unwrap_or_else(|error| {
                panic!("an IPv6 literal endpoint must be dialable ({url}): {error:#}")
            });

        let request_line = server.join().expect("fixture server thread");
        assert_eq!(
            request_line.trim_end(),
            "POST /v1/chat/completions HTTP/1.1",
            "resolved url: {url}"
        );
    }

    /// Serve one `200 OK` with the given content type and body, returning the
    /// request head lines. Shared by the non-SSE and post-sentinel fixtures.
    fn serve_response(
        listener: std::net::TcpListener,
        content_type: &'static str,
        body: &'static str,
    ) -> std::thread::JoinHandle<Vec<String>> {
        serve_response_with_length(listener, content_type, body.to_owned(), body.len())
    }

    fn serve_response_with_length(
        listener: std::net::TcpListener,
        content_type: &'static str,
        body: String,
        declared_length: usize,
    ) -> std::thread::JoinHandle<Vec<String>> {
        use std::io::{BufRead as _, BufReader, Write as _};
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept fixture connection");
            let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
            let mut lines = Vec::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).expect("read a head line") == 0 || line == "\r\n" {
                    break;
                }
                lines.push(line.trim_end().to_string());
            }
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {declared_length}\r\n\r\n{body}"
            )
            .expect("write the fixture response");
            stream.flush().expect("flush the fixture response");
            lines
        })
    }

    /// The oracle selects the reasoning field with Python truthiness —
    /// `delta.get("reasoning_content") or delta.get("reasoning")`
    /// (`src/aiperf/cli_commands/_chat_stats.py:64-66` at oracle `a56e9873`) —
    /// so a falsy `reasoning_content` falls through to the `reasoning` alias.
    /// Selecting on key presence instead returned nothing for every falsy
    /// spelling, and a server that pads each chunk with
    /// `"reasoning_content": null` lost its whole reasoning stream.
    #[test]
    fn split_delta_falls_through_a_falsy_reasoning_content_to_the_alias() {
        for delta in [
            json!({"reasoning_content": null, "reasoning": "thinking"}),
            json!({"reasoning_content": "", "reasoning": "thinking"}),
            json!({"reasoning_content": 0, "reasoning": "thinking"}),
            json!({"reasoning_content": false, "reasoning": "thinking"}),
        ] {
            assert_eq!(
                split_delta(&delta),
                (String::new(), "thinking".to_string()),
                "a falsy reasoning_content must fall through to the alias: {delta}"
            );
        }
        // A populated `reasoning_content` still wins over the alias, and the
        // content side is untouched by the fall-through.
        assert_eq!(
            split_delta(&json!({
                "content": "answer",
                "reasoning_content": "primary",
                "reasoning": "alias",
            })),
            ("answer".to_string(), "primary".to_string())
        );
        // Both sides falsy: no reasoning, exactly as the oracle's `or` chain
        // yields `None`.
        assert_eq!(
            split_delta(&json!({"reasoning_content": null, "reasoning": null})),
            (String::new(), String::new())
        );
    }

    /// The same fall-through on the production stream path: a server that pads
    /// every chunk with `"reasoning_content": null` and carries the reasoning
    /// in the `reasoning` alias must still have it recorded, because that text
    /// feeds the printed reply, the OSL count, and the conversation history.
    #[test]
    fn stream_turn_reads_the_reasoning_alias_past_a_null_reasoning_content() {
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind alias fixture");
        let address = listener.local_addr().expect("alias fixture address");
        let server = serve_response(
            listener,
            "text/event-stream",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":null,\"reasoning\":\"think\"}}]}\n\n\
             data: [DONE]\n\n",
        );
        let url = chat_completions_url(&format!("http://{address}/v1"));
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let (chunks, _) = runtime
            .block_on(stream_turn(&url, &[], b"{}".to_vec(), &clock))
            .expect("the fixture turn completes");
        server.join().expect("fixture server thread");
        let reasoning: String = chunks
            .iter()
            .map(|chunk| chunk.reasoning.as_str())
            .collect();
        assert_eq!(
            reasoning, "think",
            "a falsy reasoning_content must fall through to the reasoning alias"
        );
    }

    /// Run the quick-command surface against `address` and return its exit
    /// code, so the tests below assert what a user actually sees.
    fn run_quick_against(address: std::net::SocketAddr) -> anyhow::Result<i32> {
        let url = format!("http://{address}");
        let args: Vec<String> = [
            "--model",
            "mock-model",
            "--url",
            &url,
            "--tokenizer",
            "builtin",
            "--quick",
            "hello",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        run(&args)
    }

    /// A 200 with a JSON error envelope is a failed request. Its body carries
    /// no SSE `data:` field, so without this check the turn would return an empty
    /// reply and the quick command would exit 0 — a failed request reported as
    /// success. The envelope is classified by the same shared owner the
    /// framed path uses (`SseMessage::error`).
    #[test]
    fn a_json_error_envelope_on_200_fails_the_quick_command() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _knobs = [
            ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
            ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
        ];
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind envelope fixture");
        let address = listener.local_addr().expect("envelope fixture address");
        let server = serve_response(
            listener,
            "application/json",
            " \t\r\n{\"error\":{\"message\":\"model not found\",\"code\":404}}",
        );
        let error = run_quick_against(address).expect_err("a JSON error envelope must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("model not found"),
            "the server's diagnostic must reach the user: {message}"
        );
        assert!(message.contains("200"), "{message}");
        server.join().expect("fixture server thread");
    }

    #[test]
    fn a_truncated_json_response_fails_the_quick_command() {
        use std::io::{BufRead as _, BufReader, Read as _, Write as _};

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_truncated_json_response_fails_the_quick_command)
            ),
            &[],
        ) {
            return;
        }
        let (_guard, _knobs) = pin_chat_timeouts();
        for content_type in ["application/json", "text/event-stream"] {
            for body in ["", " \n"] {
                let listener = std::net::TcpListener::bind("127.0.0.1:0")
                    .expect("bind incomplete-body fixture");
                let address = listener.local_addr().expect("fixture address");
                let server = std::thread::spawn(move || {
                    let (mut stream, _) = listener.accept().expect("accept fixture");
                    let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                    let mut content_length = 0;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).expect("read head") == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("content-length")
                        {
                            content_length = value.trim().parse().expect("request content length");
                        }
                    }
                    let mut request_body = vec![0; content_length];
                    reader
                        .read_exact(&mut request_body)
                        .expect("read request body");
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: 40\r\n\r\n{body}"
                    )
                    .expect("write incomplete response");
                    stream.flush().expect("flush response");
                });
                let result = run_quick_against(address);
                server.join().expect("fixture server thread");
                let error = result.expect_err("an incomplete response must fail");
                assert!(
                    format!("{error:#}").contains("read body:"),
                    "content_type={content_type}, body={body:?}: {error:#}"
                );
            }
        }
    }

    /// Empty, complete non-envelope and capped JSON bodies retain the existing
    /// successful-empty behavior; a cap is not a transport read failure.
    #[test]
    fn complete_and_capped_non_envelope_json_bodies_still_exit_zero() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::complete_and_capped_non_envelope_json_bodies_still_exit_zero"
            ),
            &[],
        ) {
            return;
        }
        let (_guard, _knobs) = pin_chat_timeouts();
        for body in [
            String::new(),
            r#"{"choices":[{"message":{"content":"hello"}}]}"#.to_owned(),
            format!(r#"{{"reply":"{}"}}"#, "x".repeat(MAX_JSON_BODY_BYTES)),
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind JSON fixture");
            let address = listener.local_addr().expect("JSON fixture address");
            let declared_length = body.len();
            let server =
                serve_response_with_length(listener, "application/json", body, declared_length);
            let code = run_quick_against(address).expect("a non-envelope JSON body still succeeds");
            assert_eq!(code, 0, "declared_length={declared_length}");
            server.join().expect("fixture server thread");
        }
    }

    /// A complete error envelope keeps its diagnostic even when a proxy
    /// over-declares the response length and the framing then fails at EOF.
    #[test]
    fn a_complete_json_error_envelope_precedes_a_body_framing_failure() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_complete_json_error_envelope_precedes_a_body_framing_failure"
            ),
            &[],
        ) {
            return;
        }
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind envelope fixture");
        let address = listener.local_addr().expect("envelope fixture address");
        let body = r#"{"error":{"message":"quota exhausted"}}"#.to_owned();
        let declared_length = body.len() + 64;
        let server =
            serve_response_with_length(listener, "application/json", body, declared_length);
        let error = run_quick_against(address).expect_err("the server error must fail the turn");
        let message = format!("{error:#}");
        assert!(message.contains("quota exhausted"), "{message}");
        assert!(!message.contains("incomplete response body"), "{message}");
        server.join().expect("fixture server thread");
    }

    /// Negative control for the check above: a genuinely empty completion is
    /// not an error. A `text/event-stream` reply whose only frame is the
    /// `[DONE]` sentinel carries no answer and must still exit 0.
    #[test]
    fn an_empty_completion_still_exits_zero() {
        let _guard = CHAT_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _knobs = [
            ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
            ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
        ];
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind empty fixture");
        let address = listener.local_addr().expect("empty fixture address");
        let server = serve_response(listener, "text/event-stream", "data: [DONE]\n\n");
        let code = run_quick_against(address).expect("an empty completion is not an error");
        assert_eq!(code, 0);
        server.join().expect("fixture server thread");
    }

    #[test]
    fn a_body_prefix_replays_head_and_unread_frames() {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime.block_on(async {
            let chunks = [
                bytes::Bytes::from_static(b" \n"),
                bytes::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
                ),
                bytes::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
                ),
                bytes::Bytes::from_static(b"data: [DONE]\n\n"),
            ];
            let frames: Vec<_> = chunks
                .iter()
                .cloned()
                .map(|chunk| Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(chunk)))
                .collect();
            let prefix = read_body_prefix(
                http_body_util::StreamBody::new(futures::stream::iter(frames)),
                &clock,
                500_000_000,
                0.5,
            )
            .await
            .expect("read the first content-bearing frame");
            assert_eq!(
                prefix.bytes,
                [chunks[0].as_ref(), chunks[1].as_ref()].concat()
            );
            assert!(!is_json_document(&prefix.bytes));
            let mut stream = framed_frames_from_prefix(prefix);
            let mut replayed = Vec::new();
            while let Some(frame) = stream.next().await {
                replayed.extend_from_slice(&frame.expect("fixture frame"));
            }
            assert_eq!(
                replayed,
                chunks.concat(),
                "neither head nor rest may be dropped"
            );
        });
    }

    /// A server that labels its SSE stream `application/json` is still
    /// streaming SSE. The oracle reads the body as framed events whatever the
    /// header says — `chat.py` hands `resp.content` straight to
    /// `AsyncSSEStreamReader` with no content-type branch — so the reply is
    /// printed there. Before the body-based decision this body was diverted to
    /// the JSON envelope classifier, failed to parse, and the turn returned no
    /// chunks: the quick command printed `(no tokens received)` and exited 0
    /// for a working endpoint.
    #[test]
    fn an_sse_stream_labeled_json_is_still_read_as_sse() {
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mislabeled fixture");
        let address = listener.local_addr().expect("mislabeled fixture address");
        let server = serve_response(
            listener,
            "application/json",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n\
             data: [DONE]\n\n",
        );
        let url = chat_completions_url(&format!("http://{address}/v1"));
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let (chunks, _) = runtime
            .block_on(stream_turn(&url, &[], b"{}".to_vec(), &clock))
            .expect("the fixture turn completes");
        let answer: String = chunks.iter().map(|chunk| chunk.content.as_str()).collect();
        assert_eq!(
            answer, "Hello",
            "a mislabeled SSE stream must still be read as framed events"
        );
        server.join().expect("fixture server thread");
    }

    /// The shared reader drains through transport EOF after `[DONE]` so the
    /// connection can return to the pool, but nothing it delivers afterwards
    /// is answer content. Before the latch those deltas were printed,
    /// collected into the reply, and recorded in conversation history.
    #[test]
    fn content_after_the_completion_sentinel_is_not_part_of_the_answer() {
        let (_guard, _knobs) = pin_chat_timeouts();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind sentinel fixture");
        let address = listener.local_addr().expect("sentinel fixture address");
        let server = serve_response(
            listener,
            "text/event-stream",
            "data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}\n\n\
             data: [DONE]\n\n\
             data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"content\":\"later\"}}]}\n\n",
        );
        let url = chat_completions_url(&format!("http://{address}/v1"));
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let (chunks, _) = runtime
            .block_on(stream_turn(&url, &[], b"{}".to_vec(), &clock))
            .expect("the fixture turn completes");
        server.join().expect("fixture server thread");
        let answer: String = chunks.iter().map(|chunk| chunk.content.as_str()).collect();
        assert_eq!(
            answer, "before",
            "content after the sentinel must not join the answer"
        );
    }

    #[test]
    fn formats_stats_block() {
        // TTFT 21.00 ms, latency 31.00 ms, osl 2 → ITL = (31−21)/1 = 10.00 ms.
        let s = format_stats(
            Some(21_000_000),
            Some(31_000_000),
            Some(2),
            None,
            Some(3),
            Some(0),
            false,
        );
        assert_eq!(
            s,
            "TTFT: 21.00 ms\n\
             TPS:  64.52 tokens/s (2 tokens in 0.03s)\n\
             ITL:  10.00 ms/token (decode 100.00 tokens/s)\n\
             Cache: 0/3 prompt tokens cached (0.0%)"
        );
    }

    #[test]
    fn stats_block_omits_itl_and_cache_when_absent() {
        let s = format_stats(
            Some(20_000_000),
            Some(20_000_000),
            Some(1),
            None,
            None,
            None,
            false,
        );
        assert_eq!(
            s,
            "TTFT: 20.00 ms\nTPS:  50.00 tokens/s (1 tokens in 0.02s)"
        );
    }

    #[test]
    fn stats_no_tokens_placeholder() {
        assert_eq!(
            format_stats(None, None, None, None, None, None, false),
            "(no tokens received)"
        );
    }

    #[test]
    fn stats_render_reasoning_only_turn_with_token_counts() {
        // A reasoning-only streamed reply (all deltas carry
        // `reasoning_content`, none carry `content`) still has generated
        // tokens. OSL = output + reasoning (oracle OutputSequenceLengthMetric),
        // so the stats block renders TTFT/TPS with the reasoning breakdown
        // instead of the "(no tokens received)" placeholder.
        let s = format_stats(
            Some(21_350_000),
            Some(101_000_000),
            Some(17),
            Some(17),
            None,
            None,
            false,
        );
        assert_eq!(
            s,
            "TTFT: 21.35 ms\n\
             TPS:  168.32 tokens/s (17 tokens, 17 reasoning in 0.10s)\n\
             ITL:  4.98 ms/token (decode 200.88 tokens/s)"
        );
    }

    #[test]
    fn stats_token_count_failure_is_distinct_from_an_empty_reply() {
        // A streamed reply whose local token count failed must not read as
        // "(no tokens received)" — the tokens exist, only the count is
        // missing.
        assert_eq!(
            format_stats(
                Some(21_000_000),
                Some(31_000_000),
                None,
                None,
                None,
                None,
                true,
            ),
            "(token count unavailable)"
        );
        // The failure flag wins even over a fully populated stats line.
        assert_eq!(
            format_stats(
                Some(21_000_000),
                Some(31_000_000),
                Some(2),
                None,
                None,
                None,
                true,
            ),
            "(token count unavailable)"
        );
        // Without the flag, missing OSL still means an empty reply.
        assert_eq!(
            format_stats(
                Some(21_000_000),
                Some(31_000_000),
                None,
                None,
                None,
                None,
                false,
            ),
            "(no tokens received)"
        );
    }

    #[test]
    fn osl_counting_is_tri_state_per_side() {
        // Pin the counting contract behind the tri-state OSL: absent text
        // counts as nothing, a failed count is flagged (never zero), and the
        // oracle parity rule (None, None) -> None / otherwise sum of present
        // sides is preserved when both counts succeed.
        use aiperf_core::model::exchange::TextTokenizer;
        use aiperf_core::model::exchange::TokenizerError;
        use aiperf_core::model::exchange::TokenizerResult;

        struct FlakyTokenizer;
        impl TextTokenizer for FlakyTokenizer {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                if text.contains("boom") {
                    Err(TokenizerError::Encode("tokenizer exploded".into()))
                } else {
                    Ok(text.split_whitespace().map(|_| 1u32).collect())
                }
            }

            fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
                Err(TokenizerError::Decode(
                    "decode is not used by this test".into(),
                ))
            }

            fn bos_token_id(&self) -> Option<u32> {
                None
            }

            fn eos_token_id(&self) -> Option<u32> {
                None
            }

            fn name(&self) -> &str {
                "flaky"
            }
        }

        let tok = FlakyTokenizer;
        // Exercise the production helpers — the test pins their contract,
        // not a copy of it.
        let count = |text: &str| count_generated_side(&tok, text);

        // Absent text -> None (no counting attempted).
        assert_eq!(count(""), None);
        // Countable text -> Some(Some(n)).
        assert_eq!(count("one two three"), Some(Some(3)));
        // Failing count on real text -> Some(None): flagged, never zero.
        assert_eq!(count("boom goes the dynamite"), Some(None));

        // Oracle parity with both sides counted: (None, None) -> None, else
        // sum of the present sides with the absent side treated as 0.
        assert_eq!(combine_osl(count(""), count("")), (None, false));
        assert_eq!(combine_osl(count("one two"), count("")), (Some(2), false));
        assert_eq!(
            combine_osl(count(""), count("one two three")),
            (Some(3), false)
        );
        assert_eq!(
            combine_osl(count("one two"), count("three")),
            (Some(3), false)
        );
        // Any counting failure voids the whole OSL and raises the flag.
        assert_eq!(combine_osl(count("one two"), count("boom")), (None, true));
        assert_eq!(combine_osl(count("boom"), count("one two")), (None, true));
        assert_eq!(combine_osl(count("boom"), count("")), (None, true));
    }

    #[test]
    fn usage_extraction_matches_the_shared_usage_view() {
        // OpenAI shape: flat prompt tokens plus the nested details cache read.
        let u = json!({"prompt_tokens": 42, "prompt_tokens_details": {"cached_tokens": 7}});
        assert_eq!(prompt_tokens(&u), Some(42));
        assert_eq!(cache_read_tokens(&u), Some(7));
        // Anthropic/Bedrock disjoint accounting: the flat input field is only
        // the uncached remainder, so the shared view re-totalizes it with the
        // cache-read key, exactly as the oracle's `Usage.prompt_tokens` does.
        let a = json!({"input_tokens": 10, "cache_read_input_tokens": 4});
        assert_eq!(prompt_tokens(&a), Some(14));
        assert_eq!(cache_read_tokens(&a), Some(4));
        // Vendor envelopes the shared view unwraps: Gemini `usageMetadata`,
        // Cohere v1 `meta.tokens` (+ `meta.cached_tokens`).
        let gemini = json!({"usageMetadata": {"promptTokenCount": 30}});
        assert_eq!(prompt_tokens(&gemini), Some(30));
        let cohere_v1 = json!({"meta": {"tokens": {"input_tokens": 11}, "cached_tokens": 3}});
        assert_eq!(prompt_tokens(&cohere_v1), Some(11));
        assert_eq!(cache_read_tokens(&cohere_v1), Some(3));
        // A non-object usage payload carries no provider fact.
        assert_eq!(prompt_tokens(&json!(null)), None);
        assert_eq!(cache_read_tokens(&json!([])), None);
    }

    /// Chat must resolve the same six built-in tiktoken encodings
    /// `profile` accepts (`TiktokenEncoding::from_str`) instead of only
    /// `builtin`/`o200k_base`. The encoding must be accepted *and used* — the
    /// resolved tokenizer reports the requested encoding and round-trips text
    /// through it, so a silent fallback to the builtin encoding cannot pass.
    #[test]
    fn load_tokenizer_accepts_every_builtin_tiktoken_encoding() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        for (name, expected) in [
            ("builtin", "o200k_base"),
            ("o200k_base", "o200k_base"),
            ("o200k_harmony", "o200k_harmony"),
            ("cl100k_base", "cl100k_base"),
            ("p50k_base", "p50k_base"),
            ("p50k_edit", "p50k_edit"),
            ("r50k_base", "r50k_base"),
        ] {
            let tok = rt.block_on(load_tokenizer(name)).unwrap_or_else(|error| {
                panic!("{name} must resolve without a network lookup: {error:#}")
            });
            assert_eq!(tok.name(), expected, "{name} resolved the wrong encoding");
            let ids = tok.encode("hello, world").expect("encode");
            assert!(!ids.is_empty(), "{name} produced no tokens");
            assert_eq!(tok.decode(&ids).expect("decode"), "hello, world", "{name}");
        }
        // The encodings are genuinely distinct, not all aliases of builtin.
        let cl100k = rt.block_on(load_tokenizer("cl100k_base")).expect("cl100k");
        let builtin = rt.block_on(load_tokenizer("builtin")).expect("builtin");
        assert_ne!(
            cl100k.encode("hello, world").expect("encode"),
            builtin.encode("hello, world").expect("encode"),
            "cl100k_base must not silently fall back to the builtin encoding"
        );
    }

    /// A foreign-scheme URL must not be rewritten to `http://…` and
    /// dialed. A bare `scheme:opaque` form (`data:8000`, `ws:8000`,
    /// `mailto:…`) is left intact and refused before any connection — it is not
    /// even a parseable URI (`http::Uri` requires `scheme://`), so
    /// `stream_turn`'s `url.parse()` fails first. A foreign scheme that carries
    /// an authority (`ws://host`) survives to the `chat_url_https` gate, which
    /// refuses it. This mirrors the oracle's `_FOREIGN_URI_SCHEMES` handling.
    #[test]
    fn chat_urls_refuse_foreign_schemes_instead_of_rewriting_them() {
        for url in [
            "data:8000",
            "ws:8000",
            "wss:8000",
            "mailto:user@example.test",
        ] {
            let resolved = chat_completions_url(url);
            assert!(
                !resolved.starts_with("http://") && !resolved.starts_with("https://"),
                "{url} was rewritten to an HTTP URL: {resolved}"
            );
            let dialable_as_http = resolved
                .parse::<hyper::Uri>()
                .map(|uri| matches!(uri.scheme_str(), Some("http") | Some("https")))
                .unwrap_or(false);
            assert!(
                !dialable_as_http,
                "{url} resolved to a dialable HTTP URL: {resolved}"
            );
        }
        // A foreign scheme carrying an authority reaches the scheme gate.
        for url in ["ftp://h:8000", "ws://h:8000"] {
            let resolved = chat_completions_url(url);
            let uri: hyper::Uri = resolved.parse().expect("authority-form foreign URL parses");
            assert_ne!(uri.scheme_str(), Some("http"), "{url}");
            assert_ne!(uri.scheme_str(), Some("https"), "{url}");
            let error = chat_url_https(&uri).expect_err("foreign scheme must be refused");
            assert!(
                error.to_string().contains("must be http/https"),
                "{url}: {error}"
            );
        }
        // A scheme-less host still normalizes to http, exactly as before.
        assert_eq!(
            chat_completions_url("localhost:8000"),
            "http://localhost:8000/v1/chat/completions"
        );
        assert!(!chat_url_https(&"http://h:8000/v1/chat/completions".parse().unwrap()).unwrap());
        assert!(chat_url_https(&"https://api.example.test".parse().unwrap()).unwrap());
    }

    /// Cohere v2 reports the cache-hit count as a top-level
    /// `usage.cached_tokens` (oracle `CACHE_READ_TOP_LEVEL_KEYS`). The
    /// OpenAI-nested details path still wins when both are present, matching
    /// the oracle's precedence.
    #[test]
    fn cache_read_tokens_counts_cohere_v2_top_level_cached_tokens() {
        let cohere = json!({"input_tokens": 100, "cached_tokens": 25});
        assert_eq!(cache_read_tokens(&cohere), Some(25));
        let top_only = json!({"cached_tokens": 7});
        assert_eq!(cache_read_tokens(&top_only), Some(7));
        let nested_wins =
            json!({"cached_tokens": 9, "prompt_tokens_details": {"cached_tokens": 5}});
        assert_eq!(cache_read_tokens(&nested_wins), Some(5));
        // The real Cohere v2 envelope: the raw counts live under a top-level
        // `tokens` sub-dict, so the ISL must be unwrapped from it too — a
        // recognized cache read with no ISL renders no Cache line.
        let cohere_v2 = json!({
            "tokens": {"input_tokens": 100, "output_tokens": 20},
            "cached_tokens": 25,
        });
        assert_eq!(prompt_tokens(&cohere_v2), Some(100));
        assert_eq!(cache_read_tokens(&cohere_v2), Some(25));
    }

    /// Chat must resolve tokenizers through the shared local
    /// resolver, not a narrower copy. The concrete divergence the copy had was
    /// a directory holding a native tiktoken model file (no `tokenizer.json`):
    /// `profile` resolves it via `NativeTiktokenTokenizer::from_directory`,
    /// while chat's own directory branch went straight to
    /// `HuggingFaceTokenizer::from_directory`, which requires `tokenizer.json`
    /// and therefore failed. Delegating to the shared resolver fixes it.
    #[test]
    fn load_tokenizer_resolves_a_native_tiktoken_directory_like_profile() {
        use base64::Engine as _;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = base64::engine::general_purpose::STANDARD;
        let mut model = String::new();
        for byte in 0u8..=255 {
            model.push_str(&format!("{} {byte}\n", engine.encode([byte])));
        }
        std::fs::write(dir.path().join("tiktoken.model"), model).expect("write model");
        assert!(
            !dir.path().join("tokenizer.json").exists(),
            "the divergence only exists without tokenizer.json"
        );

        let tok = rt
            .block_on(load_tokenizer(dir.path().to_str().expect("utf-8 tempdir")))
            .expect("a native tiktoken directory must resolve, as it does in profile");
        let ids = tok.encode("hello world").expect("encode");
        assert_eq!(tok.decode(&ids).expect("decode"), "hello world");
    }

    /// A loopback HTTPS server with an in-memory self-signed certificate, so a
    /// client that verifies against the ambient native roots must refuse it.
    struct SelfSignedSseServer {
        url: String,
        runtime: Option<tokio::runtime::Runtime>,
    }

    impl SelfSignedSseServer {
        fn start() -> Self {
            use aiperf_mock_server::{AppState, MockServerConfig, build_router, tls};

            let cfg = MockServerConfig {
                no_tokenizer: true,
                ttft: 0.0,
                itl: 0.0,
                ttft_jitter_cv: 0.0,
                itl_jitter_cv: 0.0,
                scheduler_enabled: false,
                fast: false,
                ..MockServerConfig::default()
            }
            .apply_flags();

            // Bind before the runtime starts, so the client's connect succeeds
            // from the listen backlog without a wait-for-readiness sleep.
            let listener =
                std::net::TcpListener::bind("127.0.0.1:0").expect("bind self-signed listener");
            let port = listener.local_addr().expect("listener addr").port();
            listener
                .set_nonblocking(true)
                .expect("set listener nonblocking");

            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("build self-signed runtime");
            // `AppState::build` starts the throughput sampler with
            // `tokio::spawn`, so it needs the runtime it will live on.
            let _entered = runtime.enter();
            let state = AppState::build(cfg).expect("mock-server state builds");
            let router = build_router(state);
            let acceptor = tls::self_signed_acceptor().expect("build self-signed acceptor");
            let listener =
                tokio::net::TcpListener::from_std(listener).expect("adopt std listener into tokio");
            drop(_entered);
            runtime.spawn(async move {
                let _ = tls::serve_http(listener, router, Some(acceptor), 0).await;
            });
            Self {
                url: format!("https://127.0.0.1:{port}"),
                runtime: Some(runtime),
            }
        }
    }

    impl Drop for SelfSignedSseServer {
        fn drop(&mut self) {
            if let Some(rt) = self.runtime.take() {
                rt.shutdown_background();
            }
        }
    }

    /// `chat` and `profile` must agree about which endpoints are reachable.
    /// `chat` has no Config-v2 endpoint, so `AIPERF_HTTP_SSL_VERIFY` is the one
    /// TLS knob it shares with `profile`; before this it built its own
    /// WebPKI-only connector and ignored the variable, so a self-signed
    /// development endpoint that `profile` reaches was unreachable from the
    /// command a user runs to sanity-check it.
    ///
    /// Both legs are asserted: unset keeps native-root verification and refuses
    /// the peer, so the pass is attributable to the knob rather than to blanket
    /// acceptance.
    #[test]
    fn chat_honours_http_ssl_verify_for_a_self_signed_endpoint() {
        use aiperf_workloads::resolve::options::config::env::SSL_VERIFY_ENV;

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::chat_honours_http_ssl_verify_for_a_self_signed_endpoint"
            ),
            &[],
        ) {
            return;
        }
        let _config_guard = crate::test_env::CONFIG_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (_guard, _knobs) = pin_chat_timeouts();
        let server = SelfSignedSseServer::start();
        let args: Vec<String> = [
            "--model",
            "mock-model",
            "--url",
            server.url.as_str(),
            "--tokenizer",
            "builtin",
            "--quick",
            "hello",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let _inherited = ChatEnvRestore::set(SSL_VERIFY_ENV, "true");
        {
            let _default = ChatEnvRestore::unset(SSL_VERIFY_ENV);
            let refused = run(&args).expect_err("a self-signed peer must be refused by default");
            assert!(
                format!("{refused:#}").contains("UnknownIssuer"),
                "the default refusal must name the trust failure, got: {refused:#}"
            );

            {
                let _env = ChatEnvRestore::set(SSL_VERIFY_ENV, "false");
                run(&args).expect("AIPERF_HTTP_SSL_VERIFY=false must reach a self-signed endpoint");
            }
            assert!(std::env::var_os(SSL_VERIFY_ENV).is_none());
        }
        assert_eq!(std::env::var(SSL_VERIFY_ENV).unwrap(), "true");
    }
}
