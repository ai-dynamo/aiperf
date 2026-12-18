// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-side tokenizer: `/tokenize` and `/detokenize` over shared HTTP transport.
//!
//! This variant lets a run be tokenized by the exact vocabulary the server uses
//! even when that tokenizer is not available locally: composition asks the
//! server for the token ids of each segment and, where a decode is required,
//! asks it to reconstruct text from ids.
//!
//! Every call goes through AIPerf's shared native [`HttpTransport`] — the same
//! Clock-injected client the dataset/hub loader and server-metrics scraper use
//! for control-plane HTTP — so it inherits that stack's direct, proxy-free
//! connections (loopback benchmarking must never route through an ambient
//! proxy) and its Clock-enforced connect/request deadlines.
//!
//! `HttpTransport` is `!Send` and drives on a current-thread `LocalSet`, but
//! this tokenizer is wrapped in a `Send + Sync` `Arc<dyn TextTokenizer>` and is
//! exercised on the online hot path (per-response `count`, per-request chat
//! templating). So a single long-lived worker thread owns one runtime, one
//! `LocalSet`, and one `HttpTransport` — its connection pool and keep-alive
//! persist across calls — and this handle holds only the channel sender. Each
//! synchronous `encode`/`decode` hands one request to that worker and blocks on
//! a reply channel: this cannot re-enter the ambient composition runtime or
//! nested-`block_on`-panic, and the worker's own reactor drives the I/O while
//! the caller waits the network round-trip. That wait blocks the calling
//! thread, so [`TextTokenizer::has_blocking_io`] reports it and post-response
//! client token counts through it, response or input, always run on the
//! request-execution tokenize pool.
//! Multi-turn reply capture still counts inline on the materializing reactor
//! when a response carries no completion usage, which with this tokenizer
//! stalls that reactor for one round-trip. Calls are serviced serially — the
//! worker processes one request to completion before the next — so a stalled
//! request delays any others queued behind it, each bounded by the per-round-trip
//! deadline. The worker shuts down cleanly when this handle drops (the request
//! channel closes and the loop exits).
//!
//! Only `http`/`https` origins with a host and without userinfo or a query are
//! accepted; any other URL is rejected at construction. BOS/EOS and vocabulary
//! size are not exposed by the two endpoints, so they resolve to `None` and raw
//! prompt generation falls back to a corpus token.
//!
//! Corpus and piece caching remain disabled: these endpoints expose neither an
//! immutable vocabulary/configuration digest nor a pre-tokenizer boundary
//! contract. A model name or URL does not pin remote state across requests;
//! even whole-input memoization could silently reuse IDs after a server reload.

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::clock::Clock;
use crate::clock::RealClock;
use crate::model::exchange::measure::Response;
use crate::model::exchange::redact::redact_url;
use crate::transport_http_wire::config::ClientConfig;
use crate::transport_http_wire::models::RequestConfig;
use crate::transport_http_wire::transport::http_transport::HttpTransport;

use crate::model::exchange::TextTokenizer;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;

/// Tokenizer that offloads encoding and decoding to an inference server's own
/// `/tokenize` and `/detokenize` HTTP endpoints.
pub struct ServerTokenizer {
    /// Absolute URL of the tokenize endpoint (default `<base>/tokenize`).
    tokenize_url: String,
    /// Absolute URL of the detokenize endpoint (default `<base>/detokenize`).
    detokenize_url: String,
    /// Model identity forwarded so the server selects the matching tokenizer.
    ///
    /// Absent when the server hosts a single tokenizer and needs no selector.
    model: Option<String>,
    /// Stable diagnostic name (`server:<redacted-base-url>`).
    name: String,
    /// Sender to the long-lived transport worker. `None` only transiently during
    /// [`Drop`], which closes the channel to signal shutdown.
    request_tx: Option<tokio::sync::mpsc::UnboundedSender<TransportRequest>>,
    /// Join handle for the worker thread, taken and joined on [`Drop`].
    worker_handle: Option<std::thread::JoinHandle<()>>,
    /// Whether the unknown server-added special count was already disclosed.
    has_warned_special_count: AtomicBool,
    /// Whether the unavailable hash-block separator was already disclosed.
    has_warned_hash_separator: AtomicBool,
}

/// One POST job handed to the transport worker with a channel for its reply.
struct TransportRequest {
    /// Absolute endpoint URL to POST to.
    url: String,
    /// Serialized JSON request body.
    payload: Vec<u8>,
    /// One-shot reply channel carrying the response body bytes or an error.
    reply: std::sync::mpsc::Sender<TokenizerResult<Vec<u8>>>,
}

fn diagnostic_name(base_url: &str) -> String {
    format!("server:{}", redact_url(base_url))
}

/// Append an endpoint without replacing the base's final path segment.
fn endpoint_url(base: &url::Url, endpoint: &str) -> TokenizerResult<String> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|_| {
            TokenizerError::Load(format!(
                "server tokenizer URL {base} cannot accept path segments"
            ))
        })?
        .pop_if_empty()
        .push(endpoint);
    Ok(url.to_string())
}

impl ServerTokenizer {
    /// Default Clock-enforced connect/request/total deadline per round-trip.
    const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

    /// Build a server tokenizer targeting `base_url` (e.g. `http://host:8000`).
    ///
    /// `model` is forwarded verbatim in every request body when present. The
    /// tokenize and detokenize endpoints default to `<base>/tokenize` and
    /// `<base>/detokenize`; fragments are ignored, while userinfo and queries
    /// are rejected before normalization. The long-lived transport worker
    /// thread is spawned here and lives until this handle drops.
    pub fn new(base_url: &str, model: Option<String>) -> TokenizerResult<Self> {
        crate::config::model::tokenizer::validate_server_url(base_url)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        // Validation has already parsed the URL and rejected userinfo and every
        // query before normalization can discard either. Fragment removal and
        // path-segment endpoint appending must not weaken that credential boundary.
        let mut base = url::Url::parse(base_url).map_err(|error| {
            TokenizerError::Load(format!("invalid server tokenizer URL: {error}"))
        })?;
        base.set_fragment(None);
        let tokenize_url = endpoint_url(&base, "tokenize")?;
        let detokenize_url = endpoint_url(&base, "detokenize")?;
        let timeout_ns = i64::try_from(Self::DEFAULT_TIMEOUT.as_nanos()).unwrap_or(i64::MAX);
        let (request_tx, worker_handle) = spawn_transport_worker(timeout_ns)?;
        Ok(Self {
            tokenize_url,
            detokenize_url,
            model,
            name: diagnostic_name(base_url),
            request_tx: Some(request_tx),
            worker_handle: Some(worker_handle),
            has_warned_special_count: AtomicBool::new(false),
            has_warned_hash_separator: AtomicBool::new(false),
        })
    }

    /// POST a JSON body to `url` and decode the reply.
    fn post_json<B: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: &B,
    ) -> TokenizerResult<R> {
        let payload = serde_json::to_vec(body)?;
        let raw = self.exchange(url, payload)?;
        serde_json::from_slice(&raw).map_err(|error| {
            TokenizerError::Load(format!(
                "server tokenizer {} returned undecodable JSON: {error}",
                redact_url(url)
            ))
        })
    }

    /// Hand one POST to the long-lived transport worker and block on its reply.
    ///
    /// Blocking is on a plain channel (not `block_on`), so it is safe from
    /// within the ambient composition runtime and never re-enters it; the
    /// worker's own reactor drives the request while this thread waits the
    /// network round-trip.
    fn exchange(&self, url: &str, payload: Vec<u8>) -> TokenizerResult<Vec<u8>> {
        let (reply, reply_rx) = std::sync::mpsc::channel();
        let request_tx = self.request_tx.as_ref().ok_or_else(|| {
            TokenizerError::Load("server tokenizer worker is shutting down".to_string())
        })?;
        request_tx
            .send(TransportRequest {
                url: url.to_string(),
                payload,
                reply,
            })
            .map_err(|_| {
                TokenizerError::Load("server tokenizer worker is not running".to_string())
            })?;
        reply_rx.recv().map_err(|_| {
            TokenizerError::Load(
                "server tokenizer worker dropped the request before replying".to_string(),
            )
        })?
    }
}

impl Drop for ServerTokenizer {
    fn drop(&mut self) {
        // Close the request channel so the worker's `recv().await` yields `None`
        // and its runtime tears down, then join the now-exiting thread.
        self.request_tx = None;
        if let Some(worker_handle) = self.worker_handle.take() {
            let _ = worker_handle.join();
        }
    }
}

/// Spawn the long-lived transport worker: one thread owning one current-thread
/// runtime, one `LocalSet`, and one [`HttpTransport`] whose connection pool and
/// keep-alive persist for the tokenizer's lifetime.
///
/// Returns the request sender and the thread's join handle. Construction blocks
/// until the worker signals that its runtime built successfully, so a runtime
/// failure surfaces as a clear construction error rather than a later send error.
fn spawn_transport_worker(
    timeout_ns: i64,
) -> TokenizerResult<(
    tokio::sync::mpsc::UnboundedSender<TransportRequest>,
    std::thread::JoinHandle<()>,
)> {
    // Unbounded is safe despite no backpressure: each caller blocks on its own
    // reply channel before it can enqueue another job, so the queue depth is
    // capped by the number of concurrent callers, not by producer speed.
    let (request_tx, mut request_rx) = tokio::sync::mpsc::unbounded_channel::<TransportRequest>();
    let (ready, ready_rx) = std::sync::mpsc::channel::<std::result::Result<(), String>>();
    let worker = std::thread::Builder::new()
        .name("aiperf-server-tokenizer".to_string())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = ready.send(Err(error.to_string()));
                    return;
                }
            };
            let _ = ready.send(Ok(()));
            let local = tokio::task::LocalSet::new();
            runtime.block_on(local.run_until(async move {
                let clock: Rc<dyn Clock> = RealClock::new();
                let client = ClientConfig {
                    connect_timeout_ns: Some(timeout_ns),
                    request_timeout_ns: Some(timeout_ns),
                    total_timeout_ns: Some(timeout_ns),
                    ..ClientConfig::default()
                };
                let transport =
                    HttpTransport::new(clock, client).with_user_agent("aiperf-tokenizer/0");
                // Await requests on the async channel so the reactor keeps
                // polling the connection pool (keep-alive) between jobs; a
                // blocking `recv` would park the reactor and stall idle sockets.
                // The loop exits when the sender drops (tokenizer shutdown).
                while let Some(request) = request_rx.recv().await {
                    let result = dispatch_once(&transport, &request.url, request.payload).await;
                    let _ = request.reply.send(result);
                }
            }));
        })
        .map_err(TokenizerError::Io)?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok((request_tx, worker)),
        Ok(Err(message)) => Err(TokenizerError::Load(format!(
            "server tokenizer worker failed to start: {message}"
        ))),
        Err(_) => Err(TokenizerError::Load(
            "server tokenizer worker exited before signaling readiness".to_string(),
        )),
    }
}

/// Dispatch one POST over the shared transport and classify the terminal record.
///
/// A non-2xx status is surfaced with a bounded body snippet; a missing status
/// (connect failure or Clock-enforced deadline) is surfaced as a transport error.
async fn dispatch_once(
    transport: &HttpTransport,
    url: &str,
    payload: Vec<u8>,
) -> TokenizerResult<Vec<u8>> {
    let record = transport
        .send_request_bytes(
            &RequestConfig::new(url.to_string()),
            Bytes::from(payload),
            false,
            |_| {},
        )
        .await;

    let body = record
        .responses
        .into_iter()
        .find_map(|response| match response {
            Response::Text(text) => Some(text.body.to_vec()),
            Response::Binary(binary) => Some(binary.raw_bytes.to_vec()),
            Response::Sse(_) | Response::AwsEventStream(_) => None,
        });

    match record.status {
        Some(status) if (200..300).contains(&status) => Ok(body.unwrap_or_default()),
        Some(status) => {
            let bytes = body.unwrap_or_default();
            let snippet: String = String::from_utf8_lossy(&bytes).chars().take(200).collect();
            Err(TokenizerError::Load(format!(
                "server tokenizer {} returned HTTP {status}: {snippet}",
                redact_url(url)
            )))
        }
        None => {
            let detail = record
                .error
                .map(|error| error.message)
                .unwrap_or_else(|| "no response".to_string());
            Err(TokenizerError::Load(format!(
                "server tokenizer request to {} failed: {detail}",
                redact_url(url)
            )))
        }
    }
}

impl TextTokenizer for ServerTokenizer {
    fn has_blocking_io(&self) -> bool {
        true
    }

    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let reply: EncodeReply = self.post_json(
            &self.tokenize_url,
            &EncodeQuery {
                model: self.model.as_deref(),
                prompt: text,
                add_special_tokens: false,
            },
        )?;
        reply
            .tokens
            .into_iter()
            .map(|id| {
                u32::try_from(id).map_err(|_| {
                    TokenizerError::Encode(format!(
                        "server tokenizer returned out-of-range token id {id}"
                    ))
                })
            })
            .collect()
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        let reply: DecodeReply = self.post_json(
            &self.detokenize_url,
            &DecodeQuery {
                model: self.model.as_deref(),
                tokens: token_ids,
            },
        )?;
        reply.text().ok_or_else(|| {
            TokenizerError::Decode(
                "server detokenize reply had neither a `prompt` nor `text` field".to_string(),
            )
        })
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn num_special_tokens_to_add(&self) -> usize {
        if !self.has_warned_special_count.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                tokenizer = %self.name,
                "server tokenizer special-token count is unknown; using 0 for ISL budgeting"
            );
        }
        0
    }

    fn block_separation_token_id(&self) -> TokenizerResult<Option<u32>> {
        if !self.has_warned_hash_separator.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                tokenizer = %self.name,
                "server tokenizer hash-block separator is unavailable; hash blocks will not include a separator"
            );
        }
        Ok(None)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Tokenize request body sent to `/tokenize`.
///
/// Field names follow the server's wire contract; `add_special_tokens` is fixed
/// to `false` so the counts mirror [`TextTokenizer::encode`]'s no-special-token
/// contract used everywhere else in composition.
#[derive(Serialize)]
struct EncodeQuery<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    prompt: &'a str,
    add_special_tokens: bool,
}

/// Tokenize reply parsed from `/tokenize`.
#[derive(Deserialize)]
struct EncodeReply {
    tokens: Vec<u64>,
}

/// Detokenize request body sent to `/detokenize`.
#[derive(Serialize)]
struct DecodeQuery<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    tokens: &'a [u32],
}

/// Detokenize reply parsed from `/detokenize`.
///
/// Servers name the reconstructed text either `prompt` or `text`; accept both.
#[derive(Deserialize)]
struct DecodeReply {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

impl DecodeReply {
    /// The reconstructed text under whichever field the server populated.
    fn text(self) -> Option<String> {
        self.prompt.or(self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use serde_json::Value;

    /// Deterministic in-process keep-alive `/tokenize` + `/detokenize` server for
    /// the [`ServerTokenizer`] tests.
    ///
    /// Maps each Unicode scalar to its code point as a token id and back, so a
    /// round-trip is byte-exact and token counts come verifiably from the server,
    /// not a local encoding. Serves `requests` keep-alive requests total
    /// (responses omit `Connection: close`), accepting connections in a loop until
    /// every expected request has been served. A client that reuses one pooled
    /// connection is accepted exactly once; a regression that opens a fresh socket
    /// per call is accepted again, so the returned counter distinguishes the two
    /// crisply. Each accepted socket carries a short read timeout, so a regressed
    /// client whose first socket goes idle after one request trips a fast timeout
    /// and re-enters `accept()` (incrementing the counter) instead of hanging until
    /// the transport's 30s deadline. Binds `127.0.0.1` explicitly (never
    /// `localhost`) so the client's direct connection cannot resolve to an IPv6
    /// loopback the listener does not own.
    fn spawn_keepalive_tokenize_server(
        requests: usize,
    ) -> (String, Arc<AtomicUsize>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let base_url = format!("http://127.0.0.1:{}", address.port());
        let connections = Arc::new(AtomicUsize::new(0));
        let counter = connections.clone();
        let handle = thread::spawn(move || {
            let mut served = 0usize;
            while served < requests {
                let (stream, _) = listener.accept().unwrap();
                counter.fetch_add(1, Ordering::SeqCst);
                // Bound the idle wait so a client that fails to reuse this socket
                // trips a fast timeout and falls back to accept() rather than
                // stalling the join() until the 30s transport deadline.
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut writer = stream.try_clone().unwrap();
                let mut reader = BufReader::new(stream);

                while served < requests {
                    let mut request_line = String::new();
                    match reader.read_line(&mut request_line) {
                        Ok(0) => break, // client closed this socket
                        Ok(_) => {}
                        Err(_) => break, // idle read timeout: re-enter accept()
                    }
                    let path = request_line.split_whitespace().nth(1).unwrap().to_string();

                    let mut content_length = 0usize;
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        if header == "\r\n" || header.is_empty() {
                            break;
                        }
                        if let Some(value) =
                            header.to_ascii_lowercase().strip_prefix("content-length:")
                        {
                            content_length = value.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0u8; content_length];
                    reader.read_exact(&mut body).unwrap();
                    let request: Value = serde_json::from_slice(&body).unwrap();

                    let reply = if path == "/tokenize" {
                        let prompt = request["prompt"].as_str().unwrap();
                        let tokens: Vec<u32> = prompt.chars().map(|c| c as u32).collect();
                        serde_json::json!({ "count": tokens.len(), "tokens": tokens })
                    } else if path == "/detokenize" {
                        let text: String = request["tokens"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|id| char::from_u32(id.as_u64().unwrap() as u32).unwrap())
                            .collect();
                        serde_json::json!({ "prompt": text })
                    } else {
                        serde_json::json!({ "error": "unknown path" })
                    };

                    let payload = serde_json::to_vec(&reply).unwrap();
                    // No `Connection: close`: the connection stays keep-alive so a
                    // pooling client reuses it for every subsequent request.
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        payload.len()
                    );
                    writer.write_all(response.as_bytes()).unwrap();
                    writer.write_all(&payload).unwrap();
                    writer.flush().unwrap();
                    served += 1;
                }
            }
        });
        (base_url, connections, handle)
    }

    // End-to-end: the server tokenizer must round-trip text through the live
    // `/tokenize` and `/detokenize` endpoints, and its token count must be the
    // one the server reports (never a local encoding). The three calls must be
    // served over a SINGLE accepted connection, proving the long-lived worker's
    // HttpTransport (and its pool/keep-alive) is reused across calls rather than
    // rebuilt per call.
    #[test]
    fn server_tokenizer_round_trips_and_reuses_one_connection() {
        let (base_url, connections, handle) = spawn_keepalive_tokenize_server(3);
        let tokenizer = ServerTokenizer::new(&base_url, Some("test-model".to_string())).unwrap();

        let text = "abc\u{20AC}";
        let tokens = tokenizer.encode(text).unwrap();
        // 'a','b','c' are one scalar each; '€' is U+20AC.
        assert_eq!(tokens, vec![97, 98, 99, 0x20AC]);
        // `count` re-encodes (second request); `decode` is the third — all three
        // over the one pooled connection.
        assert_eq!(tokenizer.count(text).unwrap(), 4);
        assert_eq!(tokenizer.decode(&tokens).unwrap(), text);
        assert_eq!(tokenizer.name(), format!("server:{base_url}"));

        handle.join().unwrap();
        assert_eq!(
            connections.load(Ordering::SeqCst),
            1,
            "three tokenizer calls must reuse a single transport connection"
        );

        // Dropping the tokenizer shuts the worker down cleanly.
        drop(tokenizer);
    }

    // An unsupported scheme is rejected at construction with a clear message.
    #[test]
    fn server_tokenizer_rejects_unsupported_scheme() {
        let error = match ServerTokenizer::new("ftp://host:21", None) {
            Ok(_) => panic!("non-http/https origin must be rejected"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("only http/https origins"));
    }

    #[test]
    fn server_tokenizer_unknown_special_count_and_separator_emit_diagnostics() {
        // Neither capability query needs network I/O: the current defaults answer
        // locally. They must disclose the resulting ISL/hash-block degradation.
        let ((special_count, separator), logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| {
                let tokenizer = ServerTokenizer::new("http://127.0.0.1:9", None).unwrap();
                (
                    tokenizer.num_special_tokens_to_add(),
                    tokenizer.block_separation_token_id().unwrap(),
                )
            });
        assert_eq!(special_count, 0);
        assert_eq!(separator, None);
        assert!(
            logs.contains("special-token count is unknown") && logs.contains("ISL"),
            "unknown server-added special tokens need an ISL diagnostic: {logs}"
        );
        assert!(
            logs.contains("hash-block separator") && logs.contains("unavailable"),
            "a disabled server hash-block separator needs a diagnostic: {logs}"
        );
    }

    #[test]
    fn server_tokenizer_rejects_url_credentials_without_echoing_them() {
        for (raw, secret) in [
            ("http://user:url-password@example.test", "url-password"),
            ("http://example.test?api_key=query-secret", "query-secret"),
        ] {
            let error = match ServerTokenizer::new(raw, None) {
                Ok(_) => panic!("credential-bearing origin must be rejected"),
                Err(error) => error,
            };
            assert!(!error.to_string().contains(secret), "{error}");
        }
    }

    #[test]
    fn server_tokenizer_appends_endpoints_to_normalized_base_paths() {
        for (base, prefix) in [
            ("http://host", "http://host"),
            ("http://host/", "http://host"),
            ("http://host/v1", "http://host/v1"),
            ("http://host/v1/", "http://host/v1"),
            ("http://host/v1#fragment", "http://host/v1"),
            ("http://host/prefix/v1/#fragment", "http://host/prefix/v1"),
        ] {
            let tokenizer = ServerTokenizer::new(base, None).unwrap();
            assert_eq!(tokenizer.tokenize_url, format!("{prefix}/tokenize"));
            assert_eq!(tokenizer.detokenize_url, format!("{prefix}/detokenize"));
        }

        // Normalization must not turn a rejected query into an accepted URL,
        // even when the query carries no recognizable credential key.
        assert!(ServerTokenizer::new("http://host/v1?x=y#fragment", None).is_err());
    }

    /// One-shot HTTP server that captures the request body and answers with a
    /// canned status/JSON payload, for wire-shape and error-mapping pins.
    fn spawn_canned_server(
        status: &str,
        reply: &str,
    ) -> (
        String,
        std::sync::mpsc::Receiver<String>,
        thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let base_url = format!("http://127.0.0.1:{}", address.port());
        let (body_tx, body_rx) = std::sync::mpsc::channel();
        let status = status.to_string();
        let reply = reply.to_string();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            let path = request_line.split_whitespace().nth(1).unwrap().to_string();
            let mut content_length = 0usize;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some(value) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; content_length];
            reader.read_exact(&mut body).unwrap();
            body_tx
                .send(format!("{path} {}", String::from_utf8_lossy(&body)))
                .unwrap();
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            writer.write_all(response.as_bytes()).unwrap();
            writer.flush().unwrap();
        });
        (base_url, body_rx, handle)
    }

    #[test]
    fn server_tokenizer_accepts_headerless_json() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let mut chunk = [0; 1024];
                let read = stream.read(&mut chunk).unwrap();
                assert!(read > 0);
                request.extend_from_slice(&chunk[..read]);
            }
            let body = r#"{"count":2,"tokens":[104,105]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        assert_eq!(tokenizer.encode("hi").unwrap(), vec![104, 105]);
        handle.join().unwrap();
    }

    // The model selector is forwarded in both endpoint bodies and the tokenize
    // request fixes `add_special_tokens: false` (the composition-wide
    // no-special-token contract).
    #[test]
    fn server_tokenizer_wire_shape_forwards_model_and_disables_specials() {
        let (base_url, body_rx, handle) =
            spawn_canned_server("200 OK", r#"{"count": 2, "tokens": [104, 105]}"#);
        let tokenizer = ServerTokenizer::new(&base_url, Some("org/model".to_string())).unwrap();
        assert_eq!(tokenizer.encode("hi").unwrap(), vec![104, 105]);
        let body = body_rx.recv().unwrap();
        let (path, json) = body.split_once(' ').unwrap();
        assert_eq!(path, "/tokenize");
        let body: Value = serde_json::from_str(json).unwrap();
        assert_eq!(body["model"], "org/model");
        assert_eq!(body["prompt"], "hi");
        assert_eq!(body["add_special_tokens"], false);
        handle.join().unwrap();
    }

    // A detokenize reply may name the reconstructed text `text` instead of
    // `prompt`; both spellings are accepted.
    #[test]
    fn server_tokenizer_detokenize_accepts_the_text_field_variant() {
        let (base_url, body_rx, handle) = spawn_canned_server("200 OK", r#"{"text": "hi"}"#);
        let tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        assert_eq!(tokenizer.decode(&[104, 105]).unwrap(), "hi");
        let body = body_rx.recv().unwrap();
        let (path, json) = body.split_once(' ').unwrap();
        assert_eq!(path, "/detokenize");
        let body: Value = serde_json::from_str(json).unwrap();
        assert_eq!(body["tokens"], serde_json::json!([104, 105]));
        // No model configured: the field is omitted from the wire body.
        assert!(body.get("model").is_none());
        handle.join().unwrap();
    }

    // A detokenize reply with neither `prompt` nor `text` is a decode error.
    #[test]
    fn server_tokenizer_detokenize_without_text_fields_is_a_decode_error() {
        let (base_url, _body_rx, handle) = spawn_canned_server("200 OK", r#"{"other": 1}"#);
        let tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        let error = tokenizer.decode(&[1]).unwrap_err();
        assert!(
            error.to_string().contains("neither a `prompt` nor `text`"),
            "unexpected error: {error}"
        );
        handle.join().unwrap();
    }

    // A non-2xx status surfaces the status code and a bounded body snippet.
    #[test]
    fn server_tokenizer_non_2xx_is_a_status_error_with_snippet() {
        let long_body = "x".repeat(400);
        let (base_url, _body_rx, handle) =
            spawn_canned_server("500 Internal Server Error", &long_body);
        let tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        let error = tokenizer.encode("hi").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("HTTP 500"), "unexpected error: {message}");
        assert!(
            message.len() < 300,
            "snippet must be bounded, got {} bytes",
            message.len()
        );
        handle.join().unwrap();
    }

    #[test]
    fn server_tokenizer_runtime_errors_and_name_redact_url_credentials() {
        let (base_url, _body_rx, handle) =
            spawn_canned_server("500 Internal Server Error", "failed");
        let mut tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        // Bypass validation inside this private-field test to prove the diagnostic
        // boundary remains safe if a raw credentialed URL reaches it anyway.
        let raw_url = format!(
            "http://user:url-password@{}/tokenize?api_key=query-secret",
            base_url.trim_start_matches("http://")
        );
        tokenizer.tokenize_url = raw_url.clone();
        tokenizer.name = diagnostic_name(&raw_url);

        let error = tokenizer.encode("hi").unwrap_err().to_string();
        let name = tokenizer.name();
        for secret in ["url-password", "query-secret"] {
            assert!(!error.contains(secret), "error leaked {secret}: {error}");
            assert!(!name.contains(secret), "name leaked {secret}: {name}");
        }
        handle.join().unwrap();
    }

    // An undecodable JSON reply is a typed load error, not a panic.
    #[test]
    fn server_tokenizer_malformed_json_is_a_typed_error() {
        let (base_url, _body_rx, handle) = spawn_canned_server("200 OK", "not json");
        let tokenizer = ServerTokenizer::new(&base_url, None).unwrap();
        let error = tokenizer.encode("hi").unwrap_err();
        assert!(
            error.to_string().contains("undecodable JSON"),
            "unexpected error: {error}"
        );
        handle.join().unwrap();
    }
}
