// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--ludicrous-speed`: a minimal, fixed-response server that replaces the
//! real mock server entirely.
//!
//! This is the standalone `fastmock.rs` binary's serving logic,
//! unchanged, wired to run from inside the `aiperf-mock-server` process
//! instead of a separate `rustc -O` build. It intentionally does NOT use
//! tokio/async: raw blocking `std::net` + thread-per-accept-loop is what
//! makes the standalone tool fast, so bringing it in as an async task on the
//! shared tokio runtime would reintroduce the scheduling overhead this
//! bypass exists to avoid. Every request gets the same pre-built static
//! payload — one fixed SSE stream in the `--plaid-endpoint` shape for anything
//! other than a bare `GET`, and a static model list for `GET`. There is no
//! latency simulation, routing, token rendering, or endpoint dispatch.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;

use crate::MockServerConfig;
use crate::config::PlaidEndpoint;

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Separate carry-over bound while the head is incomplete. Unlike the
/// blocking/io_uring engines, ludicrous speed retains its body-only declared
/// length ceiling after the head parses.
const MAX_CARRY_OVER: usize = crate::http_core::MAX_REQUEST_BYTES + 64 * 1024;

/// Byte-level, allocation-free header scan for the declared body length. A
/// lossy-decode lowercase scan would allocate two Strings on every request —
/// at millions of req/s, millions of heap allocations/sec of pure overhead that
/// this zero-alloc version avoids.
///
/// `Err(message)` for a length that is not a plain `usize` (unparsable or
/// overflowing), any repeated `Content-Length`, or any `Transfer-Encoding` —
/// this server de-frames by length only, so a chunked or ambiguous request
/// would desynchronize the pipeline. The message names the offending header so
/// the caller can answer `400` instead of closing silently.
fn content_length(head: &[u8]) -> Result<usize, String> {
    let mut declared: Option<usize> = None;
    for line in head.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            continue;
        };
        let (name, val) = line.split_at(colon);
        if name.eq_ignore_ascii_case(b"content-length") {
            let raw = String::from_utf8_lossy(&val[1..]);
            let parsed = raw
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid Content-Length: {:?}", raw.trim()))?;
            if declared.replace(parsed).is_some() {
                return Err("repeated Content-Length".to_string());
            }
        } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
            return Err(format!(
                "unsupported Transfer-Encoding: {:?}",
                String::from_utf8_lossy(&val[1..]).trim()
            ));
        }
    }
    Ok(declared.unwrap_or(0))
}

/// The single reply this process serves, chosen once at startup.
///
/// Selecting per request would put a path scan on the hot path, which is the
/// one thing this server exists to avoid; the shape is a property of the run,
/// so it is resolved from `--plaid-endpoint` before the first accept.
struct Responses {
    body: Arc<Vec<u8>>,
    models: Arc<Vec<u8>>,
}

fn build_responses(endpoint: PlaidEndpoint) -> Responses {
    let body = b"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"x\"}}]}\n\ndata: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        body.len()
    );
    let chat: Vec<u8> = [head.as_bytes(), body].concat();

    // Completions streams `choices[].text` under `object: text_completion`,
    // not `choices[].delta.content` -- the runtime's CompletionsEndpoint
    // refuses any other `object`, and an empty `text` parses to no response
    // data at all.
    let completions_body = b"data: {\"id\":\"x\",\"object\":\"text_completion\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"text\":\"x\",\"finish_reason\":null}]}\n\ndata: {\"id\":\"x\",\"object\":\"text_completion\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let chead = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        completions_body.len()
    );
    let completions: Vec<u8> = [chead.as_bytes(), completions_body].concat();

    let models = b"{\"object\":\"list\",\"data\":[{\"id\":\"mock-model\",\"object\":\"model\"}]}";
    let mhead = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        models.len()
    );
    let models_resp: Arc<Vec<u8>> = Arc::new([mhead.as_bytes(), models.as_ref()].concat());

    Responses {
        body: Arc::new(match endpoint {
            PlaidEndpoint::Chat => chat,
            PlaidEndpoint::Completions => completions,
        }),
        models: models_resp,
    }
}

/// Parses and answers every complete request found in `chunk` starting at
/// offset 0. Returns the byte offset past the last complete request handled
/// (== chunk.len() when nothing is left over).
fn drain_requests<S: Write>(
    chunk: &[u8],
    stream: &mut S,
    resp: &Responses,
    access_logs: bool,
) -> Result<usize, ()> {
    let mut off = 0usize;
    loop {
        let rest = &chunk[off..];
        let Some(hpos) = find(rest, b"\r\n\r\n") else {
            break;
        };
        let head = &rest[..hpos];
        // Validate framing on every method, including GET: skipping the header
        // scan for GET would let a malformed length or Transfer-Encoding
        // through as a zero-body request.
        let cl = match content_length(head) {
            Ok(cl) => cl,
            Err(message) => {
                // Answer the malformed framing rather than dropping the
                // connection with no status. This stream is generic over
                // `Write` (so tests can drive it with a `Vec`), so it cannot
                // half-close and drain like the concrete-engine refusals; the
                // refusal is best-effort here.
                let _ = stream.write_all(&crate::http_core::bad_request_framing(&message));
                return Err(());
            }
        };
        if cl > crate::http_core::MAX_REQUEST_BYTES {
            let _ = stream.write_all(&crate::http_core::request_too_large(Some(cl)));
            return Err(());
        }
        let total = (hpos + 4).saturating_add(cl);
        if rest.len() < total {
            break;
        }
        let reply = if head.starts_with(b"GET") {
            &resp.models
        } else {
            &resp.body
        };
        // Log after the write so a failed delivery is not recorded as served.
        let written = stream.write_all(reply);
        if access_logs {
            let method = head
                .split(|b| *b == b' ')
                .next()
                .map(String::from_utf8_lossy)
                .unwrap_or_default();
            let path = crate::http_core::logged_path(
                head.split(|b| *b == b' ').nth(1).unwrap_or_default(),
            );
            if written.is_ok() {
                crate::http_core::log_access(&method, &path, 200);
            } else {
                tracing::warn!(method = %method, path = %path, "access: response write failed");
            }
        }
        if written.is_err() {
            return Err(());
        }
        off += total;
    }
    Ok(off)
}

fn handle<S: Read + Write>(mut stream: S, resp: Arc<Responses>, access_logs: bool) {
    let mut buf = vec![0u8; 65536];
    // Only populated when a request spans more than one `read()` call (rare
    // at pipeline depth 1: the client waits for a response before sending
    // its next request, so a read almost always contains exactly one
    // complete request already). Keeping the fast path copy-free avoids a
    // Vec extend + drain per request in the overwhelmingly common case.
    let mut acc: Vec<u8> = Vec::new();
    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let leftover = if acc.is_empty() {
            let off = match drain_requests(&buf[..n], &mut stream, &resp, access_logs) {
                Ok(off) => off,
                Err(()) => return,
            };
            if off < n {
                acc.extend_from_slice(&buf[off..n]);
            }
            n - off
        } else {
            acc.extend_from_slice(&buf[..n]);
            let off = match drain_requests(&acc, &mut stream, &resp, access_logs) {
                Ok(off) => off,
                Err(()) => return,
            };
            acc.drain(..off);
            acc.len()
        };
        // Bytes left over belong to a request whose head or body is still
        // incomplete. Framing accepts at most `MAX_REQUEST_BYTES` of body plus
        // one head, so a larger carry-over means the head will never complete;
        // close rather than buffer without bound.
        if leftover > MAX_CARRY_OVER {
            let _ = stream.write_all(&crate::http_core::request_too_large(None));
            return;
        }
    }
}

/// A blocking stream listener the fastmock accept loop can run over, abstracting
/// `TcpListener`/`UnixListener` so the accept and serve logic is written once.
/// Each implementation applies its own transport tuning (TCP sets
/// `TCP_NODELAY`; the Unix socket has no such knob) inside [`accept_conn`].
///
/// [`accept_conn`]: FastListener::accept_conn
trait FastListener: Send + Sync + 'static {
    /// The accepted connection stream type (`TcpStream` / `UnixStream`).
    type Stream: Read + Write + Send + 'static;

    /// Accept the next connection, applying transport tuning. Errors are
    /// returned so the caller can skip a failed accept and keep looping, exactly
    /// as `Incoming` iteration did.
    fn accept_conn(&self) -> std::io::Result<Self::Stream>;
}

impl FastListener for TcpListener {
    type Stream = std::net::TcpStream;

    fn accept_conn(&self) -> std::io::Result<Self::Stream> {
        let (stream, _peer) = self.accept()?;
        stream.set_nodelay(true).ok();
        Ok(stream)
    }
}

#[cfg(unix)]
impl FastListener for std::os::unix::net::UnixListener {
    type Stream = std::os::unix::net::UnixStream;

    fn accept_conn(&self) -> std::io::Result<Self::Stream> {
        let (stream, _peer) = self.accept()?;
        Ok(stream)
    }
}

/// The kernel serializes concurrent `accept` calls on the shared listener.
fn accept_loop<L: FastListener>(listener: Arc<L>, resp: Arc<Responses>, access_logs: bool) {
    loop {
        let Ok(stream) = listener.accept_conn() else {
            continue;
        };
        let resp = resp.clone();
        // Thread exhaustion sheds this connection; the accept loop survives.
        if let Err(error) = thread::Builder::new().spawn(move || handle(stream, resp, access_logs))
        {
            tracing::warn!(%error, "fastmock: dropping connection, no thread to serve it");
        }
    }
}

fn serve<L: FastListener>(
    listener: L,
    threads: usize,
    endpoint: PlaidEndpoint,
    access_logs: bool,
) -> std::io::Result<()> {
    let listener = Arc::new(listener);
    let resp = Arc::new(build_responses(endpoint));
    let threads = threads.max(1);
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let l = listener.clone();
        let r = resp.clone();
        handles.push(
            thread::Builder::new()
                .name("aiperf-fastmock-accept".to_owned())
                .spawn(move || accept_loop(l, r, access_logs))?,
        );
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

fn auto_parallelism() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Warn loudly on every startup path: this mode trades every behavioral
/// guarantee the real mock server makes for raw socket throughput, and a
/// quiet one-line log is easy to miss/forget once a session is scrolled past.
fn print_warning_banner() {
    tracing::warn!(
        "\n\
         \x1b[1;31m########################################################################\x1b[0m\n\
         \x1b[1;31m#\x1b[0m \x1b[1;33m⚠ WARNING: --ludicrous-speed / --plaid is NOT a realistic mock server\x1b[0m\n\
         \x1b[1;31m#\x1b[0m\n\
         \x1b[1;31m#\x1b[0m This is a RAW THROUGHPUT / EXTREME LOAD TEST ONLY.\n\
         \x1b[1;31m#\x1b[0m Every response is a single HARD-CODED payload:\n\
         \x1b[1;31m#\x1b[0m   - no latency simulation, no routing, no token rendering\n\
         \x1b[1;31m#\x1b[0m   - no endpoint dispatch, no per-request behavior of any kind\n\
         \x1b[1;31m#\x1b[0m   - request contents are ignored entirely\n\
         \x1b[1;31m#\x1b[0m\n\
         \x1b[1;31m#\x1b[0m Do NOT use this for behavioral, correctness, or benchmark-accuracy\n\
         \x1b[1;31m#\x1b[0m testing. Use it ONLY to saturate a transport/client path at the\n\
         \x1b[1;31m#\x1b[0m absolute ceiling of what the wire can carry.\n\
         \x1b[1;31m########################################################################\x1b[0m\n"
    );
}

/// Bind `--host:--port` (and `--uds`, if set) and serve the static fastmock
/// payload until the process exits, ignoring every other configured
/// behavior. Blocking — call from `main` before any tokio runtime is built;
/// this never touches async.
pub fn run(config: &MockServerConfig) -> anyhow::Result<()> {
    print_warning_banner();
    let threads = auto_parallelism();

    #[cfg(unix)]
    if let Some(uds_path) = config.uds.clone() {
        use std::os::unix::fs::FileTypeExt;
        match std::fs::symlink_metadata(&uds_path) {
            Ok(meta) if meta.file_type().is_socket() => {
                std::fs::remove_file(&uds_path)?;
            }
            Ok(_) => {
                anyhow::bail!(
                    "--uds path {uds_path} exists and is not a socket; refusing to remove it"
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let listener = std::os::unix::net::UnixListener::bind(&uds_path)?;
        tracing::info!("fastmock listening on uds:{uds_path} ({threads} accept threads)");
        serve(listener, threads, config.plaid_endpoint, config.access_logs)?;
        return Ok(());
    }

    let listener = TcpListener::bind(format!("{}:{}", config.host, config.port))?;
    let bound = listener.local_addr()?;
    tracing::info!("fastmock listening on {bound} ({threads} accept threads)");
    crate::listener::announce_listening(bound);
    serve(listener, threads, config.plaid_endpoint, config.access_logs)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each payload must carry the `object` its runtime parser demands:
    /// CompletionsEndpoint accepts only `completion`/`text_completion` and
    /// reads `choices[].text`, while chat reads `choices[].delta.content`.
    /// A swapped discriminator parses to zero response data, and the run
    /// aborts with "All N inference request(s) failed" -- verified against a
    /// live mismatched run, not inferred.
    #[test]
    fn each_endpoint_serves_the_object_its_parser_requires() {
        let completions =
            String::from_utf8_lossy(&build_responses(PlaidEndpoint::Completions).body).into_owned();
        assert!(completions.contains(r#""object":"text_completion""#));
        assert!(completions.contains(r#""text":"x""#));

        let chat = String::from_utf8_lossy(&build_responses(PlaidEndpoint::Chat).body).into_owned();
        assert!(chat.contains(r#""object":"chat.completion.chunk""#));
        assert!(chat.contains(r#""content":"x""#));
    }

    /// The model list is served for `GET` regardless of the selected endpoint,
    /// since readiness probes hit it on every run.
    #[test]
    fn model_list_is_served_for_either_endpoint() {
        for endpoint in [PlaidEndpoint::Chat, PlaidEndpoint::Completions] {
            let models = String::from_utf8_lossy(&build_responses(endpoint).models).into_owned();
            assert!(models.contains("mock-model"));
        }
    }

    #[test]
    fn content_length_rejects_malformed_duplicate_and_transfer_encoding() {
        for head in [
            &b"POST / HTTP/1.1\r\nContent-Length: nope\r\n"[..],
            &b"POST / HTTP/1.1\r\nContent-Length: 18446744073709551616\r\n"[..],
            &b"POST / HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 5\r\n"[..],
            &b"POST / HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 4\r\n"[..],
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n"[..],
        ] {
            assert!(content_length(head).is_err(), "accepted {head:?}");
        }
    }

    #[test]
    fn drain_requests_answers_a_closed_413_before_buffering_a_huge_body() {
        let resp = build_responses(PlaidEndpoint::Chat);
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            usize::MAX
        );
        let mut out = Vec::new();
        assert!(drain_requests(request.as_bytes(), &mut out, &resp, false).is_err());
        let response = String::from_utf8(out).unwrap();
        assert!(response.starts_with("HTTP/1.1 413 "), "{response}");
        assert!(response.contains("Connection: close"), "{response}");
        assert!(
            response.contains(&usize::MAX.to_string()),
            "the 413 must name the declared length: {response}"
        );
    }

    #[test]
    fn get_requests_cannot_bypass_framing_validation() {
        let resp = build_responses(PlaidEndpoint::Chat);
        let request = b"GET /v1/models HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        let mut out = Vec::new();
        assert!(drain_requests(request, &mut out, &resp, false).is_err());
        let response = String::from_utf8(out).unwrap();
        assert!(
            response.starts_with("HTTP/1.1 400 "),
            "malformed GET must be answered, not silently dropped: {response}"
        );
        assert!(response.contains("Transfer-Encoding"), "{response}");
    }

    /// A writer that rejects every write, so the access log can be shown not to
    /// report an undelivered response.
    struct FailingWriter;

    impl std::io::Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("write refused"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn drain_requests_logs_access_after_a_successful_write() {
        let resp = build_responses(PlaidEndpoint::Chat);
        let request = b"GET /v1/models?verbose=1 HTTP/1.1\r\nHost: x\r\n\r\n";
        let mut out: Vec<u8> = Vec::new();
        let (written, logs) =
            crate::tracing_capture::capture_logs(|| drain_requests(request, &mut out, &resp, true));
        assert_eq!(written.expect("request drained"), request.len());
        assert!(!out.is_empty(), "the reply must reach the stream");
        assert!(logs.contains("method=GET"), "{logs}");
        assert!(logs.contains("path=/v1/models"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
        assert!(!logs.contains("verbose=1"), "{logs}");
    }

    #[test]
    fn drain_requests_does_not_log_delivery_when_the_write_fails() {
        let resp = build_responses(PlaidEndpoint::Chat);
        let request = b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n";
        let mut sink = FailingWriter;
        let (result, logs) = crate::tracing_capture::capture_logs(|| {
            drain_requests(request, &mut sink, &resp, true)
        });
        assert!(result.is_err(), "a refused write must fail the drain");
        assert!(!logs.contains("status=200"), "{logs}");
        assert!(logs.contains("write failed"), "{logs}");
    }

    #[test]
    fn drain_requests_is_silent_without_access_logs() {
        let resp = build_responses(PlaidEndpoint::Chat);
        let request = b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n";
        let mut out: Vec<u8> = Vec::new();
        let (_, logs) = crate::tracing_capture::capture_logs(|| {
            drain_requests(request, &mut out, &resp, false)
        });
        assert!(!logs.contains("access"), "{logs}");
    }
}
