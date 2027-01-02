// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation cost of one HTTP inference request/response.
//!
//! Each sample is exactly one complete client-side exchange through the
//! production entry point the benchmark hot path uses:
//! `HttpTransport::send_prepared_request_bytes_with_sse_filter` over a pooled
//! loopback connection. That call composes the per-request headers, builds the
//! hyper request, sends the body, reads the response head, and consumes every
//! response frame to EOF. Nothing is measured per stage, so a saving that only
//! moves work between request construction and response parsing cannot register
//! here.
//!
//! Raw capture is disabled, which is the default for a benchmark run: no
//! canonical request or response projection is retained, so any projection work
//! still performed is pure waste and shows up directly in the sample.
//!
//! The server runs on its own thread, so the thread-local allocation counters
//! see only the client side of the exchange.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-core --bench transport_http_wire_http_operation_bench
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::io::{Read, Write};
use std::rc::Rc;
use std::task::{Context, Poll};
use std::time::Instant;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::measure::{ErrorDetails, RequestRecord, SseMessage};
use aiperf_core::transport_http_wire::client::http_client::SseMessageFilter;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

/// Response frames per streamed operation.
const SSE_FRAMES: usize = 16;
/// Measured operations per case.
const ITERATIONS: usize = 2_000;
/// Discarded operations before measuring.
const WARMUP: usize = 32;

// ---------------------------------------------------------------------------
// Allocation accounting, scoped to the measuring thread.
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

impl CountingAlloc {
    #[inline]
    fn record(size: usize) {
        let _ = TRACK.try_with(|track| {
            if track.get() {
                let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
                let _ = BYTES.try_with(|bytes| bytes.set(bytes.get() + size as u64));
            }
        });
    }
}

// SAFETY: every operation delegates unchanged to `System` with its original
// pointer/layout contract. The counters only touch thread-local cells and never
// allocate or unwind.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// ---------------------------------------------------------------------------
// Loopback HTTP/1.1 server: one keep-alive connection, canned response.
// ---------------------------------------------------------------------------

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn response_head(content_type: &str, length: usize) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {length}\r\nconnection: keep-alive\r\n\r\n"
    )
    .into_bytes()
}

fn sse_response() -> Vec<u8> {
    let mut body = Vec::new();
    for index in 0..SSE_FRAMES {
        body.extend_from_slice(
            format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"tok{index}\"}}}}]}}\n\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(b"data: {\"choices\":[],\"usage\":{\"total_tokens\":32}}\n\n");
    body.extend_from_slice(b"data: [DONE]\n\n");
    let mut response = response_head("text/event-stream", body.len());
    response.extend_from_slice(&body);
    response
}

fn json_response() -> Vec<u8> {
    let body = br#"{"choices":[{"message":{"role":"assistant","content":"hello there"}}],"usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14}}"#;
    let mut response = response_head("application/json", body.len());
    response.extend_from_slice(body);
    response
}

/// Serve `response` for every request on every accepted connection.
fn spawn_server(response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let address = listener.local_addr().expect("loopback address");
    let handle = std::thread::spawn(move || {
        'connections: for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let _ = stream.set_nodelay(true);
            let mut buffer = Vec::new();
            loop {
                let head_end = loop {
                    if let Some(position) = find(&buffer, b"\r\n\r\n") {
                        break position + 4;
                    }
                    let mut chunk = [0_u8; 8192];
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => continue 'connections,
                        Ok(count) => buffer.extend_from_slice(&chunk[..count]),
                    }
                };
                let head = String::from_utf8_lossy(&buffer[..head_end]).into_owned();
                let body_len = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())?
                    })
                    .unwrap_or(0);
                while buffer.len() < head_end + body_len {
                    let mut chunk = [0_u8; 8192];
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => continue 'connections,
                        Ok(count) => buffer.extend_from_slice(&chunk[..count]),
                    }
                }
                buffer.drain(..head_end + body_len);
                if stream.write_all(&response).is_err() {
                    continue 'connections;
                }
            }
        }
    });
    (format!("http://{address}/"), handle)
}

// ---------------------------------------------------------------------------
// The measured operation.
// ---------------------------------------------------------------------------

/// Counts decoded frames without retaining them, like a run with raw capture off.
struct CountFrames<'a>(&'a Cell<usize>);

impl SseMessageFilter for CountFrames<'_> {
    fn is_backpressured(&self) -> bool {
        false
    }

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, _ttft_ns: i64, _message: &SseMessage) -> Result<bool, ErrorDetails> {
        self.0.set(self.0.get() + 1);
        Ok(false)
    }
}

struct Fixture {
    transport: HttpTransport,
    cfg: RequestConfig,
    url: url::Url,
    authored: HeaderDict,
    body: bytes::Bytes,
}

impl Fixture {
    fn new(base: &str) -> Self {
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default()).with_raw_capture(false);
        let cfg = RequestConfig::new(base)
            .request_id("req-fixed")
            .correlation_id("sess-fixed")
            .header("Authorization", "Bearer fixture-token")
            .header("X-Api-Key", "fixture-key");
        let url = url::Url::parse(base).expect("prepared url");
        let authored = HeaderDict::from_header_list(&HeaderList::from([
            ("Authorization", "Bearer fixture-token"),
            ("X-Api-Key", "fixture-key"),
        ]))
        .expect("authored headers");
        let body = bytes::Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "fixture-model",
                "stream": true,
                "stream_options": {"include_usage": true},
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello"}],
            }))
            .expect("request body"),
        );
        Self {
            transport,
            cfg,
            url,
            authored,
            body,
        }
    }

    async fn run(&self, streaming: bool, frames: &Cell<usize>) {
        let mut record = RequestRecord::started(0);
        let mut filter = CountFrames(frames);
        self.transport
            .send_prepared_request_bytes_with_sse_filter(
                &self.cfg,
                (&self.url, &self.authored),
                self.body.clone(),
                streaming,
                &mut filter,
                &mut record,
            )
            .await;
        black_box(&record);
    }

    /// The unprepared entry point: the transport builds the URL and parses the
    /// authored headers itself on every request.
    async fn run_unprepared(&self, streaming: bool) {
        let mut record = RequestRecord::started(0);
        self.transport
            .send_request_bytes_into(&self.cfg, self.body.clone(), streaming, &mut record)
            .await;
        black_box(&record);
    }
}

struct Sample {
    allocs: u64,
    bytes: u64,
    ns: u64,
}

async fn measure(
    iterations: usize,
    fixture: &Fixture,
    streaming: bool,
    frames: &Cell<usize>,
) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        frames.set(0);
        TRACK.with(|track| track.set(true));
        ALLOCS.with(|count| count.set(0));
        BYTES.with(|bytes| bytes.set(0));
        let started = Instant::now();
        fixture.run(streaming, frames).await;
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TRACK.with(|track| track.set(false));
        samples.push(Sample {
            allocs: ALLOCS.with(Cell::get),
            bytes: BYTES.with(Cell::get),
            ns,
        });
    }
    samples
}

async fn measure_unprepared(iterations: usize, fixture: &Fixture) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        TRACK.with(|track| track.set(true));
        ALLOCS.with(|count| count.set(0));
        BYTES.with(|bytes| bytes.set(0));
        let started = Instant::now();
        fixture.run_unprepared(true).await;
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TRACK.with(|track| track.set(false));
        samples.push(Sample {
            allocs: ALLOCS.with(Cell::get),
            bytes: BYTES.with(Cell::get),
            ns,
        });
    }
    samples
}

fn percentile(sorted: &[u64], percentile: usize) -> u64 {
    let index = sorted.len().saturating_sub(1) * percentile / 100;
    sorted[index]
}

fn report(case: &str, samples: &[Sample]) {
    let mut allocs: Vec<u64> = samples.iter().map(|sample| sample.allocs).collect();
    let mut bytes: Vec<u64> = samples.iter().map(|sample| sample.bytes).collect();
    let mut ns: Vec<u64> = samples.iter().map(|sample| sample.ns).collect();
    allocs.sort_unstable();
    bytes.sort_unstable();
    ns.sort_unstable();
    println!(
        "{{\"case\":\"{case}\",\"iterations\":{},\"alloc_calls_median\":{},\"alloc_calls_p90\":{},\"alloc_bytes_median\":{},\"alloc_bytes_p90\":{},\"ns_median\":{},\"ns_p50\":{},\"ns_p90\":{},\"ns_max\":{}}}",
        samples.len(),
        percentile(&allocs, 50),
        percentile(&allocs, 90),
        percentile(&bytes, 50),
        percentile(&bytes, 90),
        percentile(&ns, 50),
        percentile(&ns, 50),
        percentile(&ns, 90),
        ns.last().copied().unwrap_or(0),
    );
}

fn main() {
    let iterations = std::env::var("HTTP_OPERATION_BENCH_ITERATIONS").map_or(ITERATIONS, |raw| {
        raw.parse::<usize>().expect("positive integer iterations")
    });
    assert!(iterations > 0);

    let (sse_base, sse_server) = spawn_server(sse_response());
    let (json_base, json_server) = spawn_server(json_response());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        let sse = Fixture::new(&sse_base);
        let json = Fixture::new(&json_base);
        let frames = Cell::new(0_usize);
        for _ in 0..WARMUP {
            sse.run(true, &frames).await;
            json.run(false, &frames).await;
            sse.run_unprepared(true).await;
        }
        assert_eq!(frames.get(), WARMUP * (SSE_FRAMES + 2), "warmup frames");

        let samples = measure(iterations, &sse, true, &frames).await;
        assert_eq!(
            frames.get(),
            SSE_FRAMES + 2,
            "streamed frames per operation"
        );
        report("streaming_sse_16_frames", &samples);

        let samples = measure(iterations, &json, false, &frames).await;
        report("non_streaming_json", &samples);

        let samples = measure_unprepared(iterations, &sse).await;
        report("unprepared_streaming_sse_16_frames", &samples);
    });

    drop(sse_server);
    drop(json_server);
}
