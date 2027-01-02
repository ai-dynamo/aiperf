// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// io_uring thread-per-core fixed-response server for I/O microbenchmarks.
//
// Each monoio runtime owns an SO_REUSEPORT listener on the same port, isolating
// the I/O engine as the benchmark variable.
//
// Usage: fastmock-uring [PORT] [--cores N]   (N default = available parallelism)
use bytes::Bytes;
use monoio::io::{
    AsyncReadRent, AsyncWriteRent, AsyncWriteRentExt, CancelableAsyncReadRent, Canceller,
};
use monoio::net::{ListenerOpts, TcpListener, TcpStream};

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Most bytes one complete request (head plus body) may occupy before the
/// connection is closed. The whole request is buffered here, so an unbounded
/// `Content-Length` would reserve memory without limit.
const MAX_REQUEST_BYTES: usize = 256 * 1024 * 1024;

/// Separate carry-over bound for a head that has not completed. Once the head
/// parses, the tighter whole-request ceiling applies instead.
const MAX_CARRY_OVER: usize = MAX_REQUEST_BYTES + 64 * 1024;

/// How many of the client's unread request bytes a refusal drains before
/// closing. See [`refuse`].
const MAX_REFUSAL_DRAIN_BYTES: usize = 1024 * 1024;

/// Declared body length for one request head.
///
/// `Err(message)` for a length that is not a plain `usize` (unparsable or
/// overflowing), any repeated `Content-Length`, or any `Transfer-Encoding` —
/// this server de-frames by length only, so a chunked or ambiguous request
/// would desynchronize the pipeline. The message names the offending header so
/// the caller can answer `400` instead of closing silently.
fn content_length(head: &[u8]) -> Result<usize, &'static str> {
    let mut declared: Option<usize> = None;
    let s = String::from_utf8_lossy(head);
    for line in s.split("\r\n") {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            let parsed: usize = value.trim().parse().map_err(|_| "invalid Content-Length")?;
            if declared.replace(parsed).is_some() {
                return Err("repeated Content-Length");
            }
        } else if name.trim().eq_ignore_ascii_case("transfer-encoding") {
            return Err("unsupported Transfer-Encoding");
        }
    }
    Ok(declared.unwrap_or(0))
}

/// Framed `413` for a request that exceeds [`MAX_REQUEST_BYTES`], always with
/// `Connection: close` because the body was never buffered. `declared` is used
/// only when the body alone exceeds the ceiling; a combined head-plus-body
/// overflow uses the generic whole-request message.
fn too_large(declared: Option<usize>) -> Bytes {
    let error = match declared {
        Some(declared) => format!(
            "request declares {declared} body bytes, above the engine's maximum buffered request size of {MAX_REQUEST_BYTES} bytes"
        ),
        None => format!(
            "request exceeds the engine's maximum buffered request size of {MAX_REQUEST_BYTES} bytes"
        ),
    };
    Bytes::from(format!(
        "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{{\"error\":\"{error}\"}}",
        error.len() + 12
    ))
}

/// Framed `400` for a request whose head could not be framed, always with
/// `Connection: close`. `message` is a fixed ASCII phrase, so it needs no JSON
/// escaping.
fn bad_request(message: &str) -> Bytes {
    let body = format!("{{\"error\":\"invalid request framing: {message}\"}}");
    Bytes::from(format!(
        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    ))
}

fn build_responses() -> (Bytes, Bytes) {
    let body = b"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"x\"}}]}\n\ndata: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        body.len()
    );
    let chat = Bytes::from([head.as_bytes(), body].concat());

    let models = b"{\"object\":\"list\",\"data\":[{\"id\":\"mock-model\",\"object\":\"model\"}]}";
    let mhead = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        models.len()
    );
    let models_resp = Bytes::from([mhead.as_bytes(), models.as_ref()].concat());
    (chat, models_resp)
}

/// Use monoio-owned buffers so io_uring retains buffer ownership across I/O.
async fn handle(mut stream: TcpStream, chat: Bytes, models: Bytes) {
    let mut acc: Vec<u8> = Vec::with_capacity(65536);
    let mut buf: Vec<u8> = vec![0u8; 65536];
    loop {
        let (res, b) = stream.read(buf).await;
        buf = b;
        let n = match res {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        acc.extend_from_slice(&buf[..n]);
        loop {
            let Some(hpos) = find(&acc, b"\r\n\r\n") else {
                // Head still incomplete; refuse to buffer without bound.
                if acc.len() > MAX_CARRY_OVER {
                    refuse(&mut stream, too_large(None)).await;
                    return;
                }
                break;
            };
            let head = &acc[..hpos];
            // Validate framing on every method, including GET: skipping the
            // header scan would turn malformed framing into a zero-body GET.
            let cl = match content_length(head) {
                Ok(cl) => cl,
                Err(message) => {
                    // Answer the malformed framing rather than dropping the
                    // connection with no status.
                    refuse(&mut stream, bad_request(message)).await;
                    return;
                }
            };
            if cl > MAX_REQUEST_BYTES {
                refuse(&mut stream, too_large(Some(cl))).await;
                return;
            }
            // The complete head occupies the same buffer as the body. Include
            // it before waiting for an individually in-bound body, and fail
            // closed if the length addition itself overflows.
            let total = match (hpos + 4).checked_add(cl) {
                Some(total) if total <= MAX_REQUEST_BYTES => total,
                _ => {
                    refuse(&mut stream, too_large(None)).await;
                    return;
                }
            };
            if acc.len() < total {
                break;
            }
            let resp = if head.starts_with(b"GET") {
                models.clone()
            } else {
                chat.clone()
            };
            let (wres, _) = stream.write_all(resp).await;
            if wres.is_err() {
                return;
            }
            acc.drain(..total);
        }
    }
}

/// Best-effort delivery of a refusal, then close.
///
/// The refused request was never buffered, so the client may still be sending
/// it. Writing the response and closing immediately can make the kernel answer
/// those unread bytes with `RST`, discarding the response before the client
/// reads it; half-close the write side and drain a bounded amount so the status
/// usually arrives. A client that keeps sending past [`MAX_REFUSAL_DRAIN_BYTES`]
/// is still closed, so this is best-effort rather than a delivery guarantee.
async fn refuse(stream: &mut TcpStream, response: Bytes) {
    let _ = stream.write_all(response).await;
    let _ = stream.shutdown().await;
    let canceller = Canceller::new();
    let cancel_handle = canceller.handle();
    let mut drain = std::pin::pin!(drain_refusal_bytes(stream, cancel_handle));
    // Keep the read future alive until cancellation completes: dropping an
    // io_uring read alone can leave its operation holding the socket and buffer.
    if monoio::time::timeout(std::time::Duration::from_millis(100), drain.as_mut())
        .await
        .is_err()
    {
        let _ = canceller.cancel();
        drain.await;
    }
}

async fn drain_refusal_bytes<R: CancelableAsyncReadRent>(
    stream: &mut R,
    cancel_handle: monoio::io::CancelHandle,
) -> usize {
    use monoio::buf::IoBufMut;

    let mut sink = vec![0u8; 8192];
    let mut drained = 0usize;
    while drained < MAX_REFUSAL_DRAIN_BYTES {
        let wanted = (MAX_REFUSAL_DRAIN_BYTES - drained).min(8192);
        let (res, buf) = stream
            .cancelable_read(sink.slice_mut(..wanted), cancel_handle.clone())
            .await;
        sink = buf.into_inner();
        match res {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
    drained
}

#[cfg(test)]
#[path = "../../../src/uring_drain_tests.rs"]
mod refusal_drain_boundary_tests;

async fn serve(port: u16, chat: Bytes, models: Bytes) {
    let addr = format!("127.0.0.1:{port}");
    let opts = ListenerOpts::default().reuse_port(true).reuse_addr(true);
    let listener = TcpListener::bind_with_config(addr.as_str(), &opts)
        .unwrap_or_else(|e| panic!("bind {addr}: {e}"));
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let _ = stream.set_nodelay(true);
                monoio::spawn(handle(stream, chat.clone(), models.clone()));
            }
            Err(_) => continue,
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut port: u16 = 8131;
    let mut cores: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cores" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse().ok()) {
                    cores = v;
                }
            }
            p if !p.starts_with("--") => {
                if let Ok(v) = p.parse() {
                    port = v;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let cores = cores.max(1);
    let (chat, models) = build_responses();
    println!("fastmock-uring: {cores} io_uring runtimes (SO_REUSEPORT) on {port}");

    let mut handles = Vec::with_capacity(cores);
    for _ in 0..cores {
        let chat = chat.clone();
        let models = models.clone();
        handles.push(std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::IoUringDriver>::new()
                .with_entries(4096)
                .enable_timer()
                .build()
                .expect("build io_uring runtime");
            rt.block_on(serve(port, chat, models));
        }));
    }
    for h in handles {
        let _ = h.join();
    }
}
