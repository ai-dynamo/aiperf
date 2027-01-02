// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native media fetch socket proof.

use aiperf_core::segment_store::segment::MediaKind;
use aiperf_workloads::dataset::media::PREFETCH_CONCURRENCY;
use aiperf_workloads::dataset::{MediaResolver, PrefetchMediaResolver};
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header;
use axum::response::IntoResponse;
use bytes::Bytes;
use image::{ImageBuffer, ImageFormat, Rgb};
use std::io::Cursor;
use std::sync::mpsc;

#[test]
fn prefetch_resolver_downloads_dedups_and_delegates() {
    use std::sync::atomic::Ordering;

    let server = spawn_counting_media_server(std::time::Duration::ZERO, 200);
    let url = format!("http://{}/asset.png", server.address);
    let resolver = PrefetchMediaResolver::new();

    // Remote http(s) image URLs are fetched and encoded to data URLs.
    let first = resolver.resolve(MediaKind::Image, &url).unwrap();
    assert!(first.starts_with(b"data:image/png;base64,"));
    // A repeated URL is served from the dedup cache: still one download.
    let second = resolver.resolve(MediaKind::Image, &url).unwrap();
    assert_eq!(first, second);
    assert_eq!(server.hits.load(Ordering::SeqCst), 1);

    // Already-encoded data URLs and non-image media pass through unfetched.
    let data_url = "data:image/png;base64,AA==";
    assert_eq!(
        resolver.resolve(MediaKind::Image, data_url).unwrap(),
        data_url.as_bytes()
    );
    assert_eq!(
        resolver.resolve(MediaKind::Text, "hello").unwrap(),
        b"hello".as_slice()
    );
    assert_eq!(server.hits.load(Ordering::SeqCst), 1);
}

#[test]
fn prefetched_mpo_is_resolved_as_single_frame_primary_jpeg_from_cache() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use std::sync::atomic::Ordering;

    let server = spawn_gated_media_server(
        std::time::Duration::ZERO,
        200,
        0,
        Bytes::from(aiperf_test_support::media::two_frame_mpo()),
        "image/jpeg",
    );
    let url = format!("http://{}/photo.mpo", server.address);
    let resolver = PrefetchMediaResolver::new();
    resolver.prefetch(&[url.as_str()]);
    assert_eq!(
        server.hits.load(Ordering::SeqCst),
        1,
        "prefetch must fetch and cache the MPO before composition"
    );

    let encoded = resolver.resolve(MediaKind::Image, &url).unwrap();
    let data_url = std::str::from_utf8(&encoded).unwrap();
    let payload = data_url
        .strip_prefix("data:image/jpeg;base64,")
        .expect("prefetched MPO must be emitted as a JPEG data URL");
    let decoded = STANDARD.decode(payload).unwrap();
    aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
    assert_eq!(
        server.hits.load(Ordering::SeqCst),
        1,
        "composition must consume the prefetched normalized value"
    );
}

/// Counters and address for the delayed media server below.
struct CountingMediaServer {
    address: std::net::SocketAddr,
    hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    max_in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for CountingMediaServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(worker) = self.worker.take() {
            worker.join().unwrap();
        }
    }
}

/// State shared with the delayed media handler.
#[derive(Clone)]
struct CountingMediaState {
    body: Bytes,
    content_type: &'static str,
    gate: Option<std::sync::Arc<tokio::sync::Barrier>>,
    gate_width: usize,
    delay: std::time::Duration,
    status: u16,
    hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    max_in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

async fn serve(State(state): State<CountingMediaState>) -> impl IntoResponse {
    use std::sync::atomic::Ordering;

    let ordinal = state.hits.fetch_add(1, Ordering::SeqCst);
    let current = state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    state.max_in_flight.fetch_max(current, Ordering::SeqCst);
    if ordinal < state.gate_width {
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            state.gate.as_ref().unwrap().wait(),
        )
        .await
        .expect("the production prefetch window must fill the gate");
    }
    if !state.delay.is_zero() {
        tokio::time::sleep(state.delay).await;
    }
    state.in_flight.fetch_sub(1, Ordering::SeqCst);
    (
        StatusCode::from_u16(state.status).unwrap_or(StatusCode::OK),
        [(header::CONTENT_TYPE, state.content_type)],
        state.body.clone(),
    )
}

/// Serve the test PNG on every path after `delay`, recording how many requests
/// overlap. The multi-threaded runtime lets concurrent prefetch tasks be served
/// simultaneously, which is what makes the overlap observable.
fn spawn_counting_media_server(delay: std::time::Duration, status: u16) -> CountingMediaServer {
    spawn_gated_png_server(delay, status, 0)
}

/// Hold the first window until every slot arrives. The timeout is a defensive
/// deadlock watchdog, not a throughput or elapsed-time correctness assertion.
fn spawn_gated_png_server(
    delay: std::time::Duration,
    status: u16,
    gate_width: usize,
) -> CountingMediaServer {
    let mut png = Cursor::new(Vec::new());
    ImageBuffer::<Rgb<u8>, _>::from_pixel(1, 1, Rgb([7, 8, 9]))
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    spawn_gated_media_server(
        delay,
        status,
        gate_width,
        Bytes::from(png.into_inner()),
        "image/png",
    )
}

/// Serve arbitrary media bytes as `content_type` on every path after `delay`,
/// recording request overlap. The multi-threaded runtime lets concurrent
/// prefetch tasks be served simultaneously.
fn spawn_gated_media_server(
    delay: std::time::Duration,
    status: u16,
    gate_width: usize,
    body: Bytes,
    content_type: &'static str,
) -> CountingMediaServer {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    let hits = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let state = CountingMediaState {
        body,
        content_type,
        gate: (gate_width > 0).then(|| Arc::new(tokio::sync::Barrier::new(gate_width))),
        gate_width,
        delay,
        status,
        hits: hits.clone(),
        in_flight: Arc::new(AtomicUsize::new(0)),
        max_in_flight: max_in_flight.clone(),
    };

    let (address_tx, address_rx) = mpsc::channel();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let worker = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let app = Router::new().fallback(serve).with_state(state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            address_tx.send(listener.local_addr().unwrap()).unwrap();
            tokio::select! {
                result = async { axum::serve(listener, app).await } => result.unwrap(),
                _ = shutdown_rx => {}
            }
        });
    });
    CountingMediaServer {
        address: address_rx.recv().unwrap(),
        hits,
        max_in_flight,
        shutdown: Some(shutdown_tx),
        worker: Some(worker),
    }
}

/// The prefetch pass fetches each distinct remote URL exactly once, overlaps
/// them, and leaves composition reading the cache.
///
/// The corpus is deliberately larger than the 16-request window
/// (`PREFETCH_CONCURRENCY`, the dataset `media` module), so the
/// observable peak proves both halves of the bound: a serial pass would never
/// overlap, and an unbounded pass would put every URL in flight at once.
#[test]
fn prefetch_fetches_distinct_urls_concurrently_and_composition_reads_the_cache() {
    use std::sync::atomic::Ordering;

    const URL_COUNT: usize = PREFETCH_CONCURRENCY * 3;

    let server = spawn_gated_png_server(std::time::Duration::ZERO, 200, PREFETCH_CONCURRENCY);
    let urls: Vec<String> = (0..URL_COUNT)
        .map(|index| format!("http://{}/asset-{index}.png", server.address))
        .collect();
    let mut references: Vec<&str> = urls.iter().map(String::as_str).collect();
    // Repeat every reference: dedup must collapse them before any request.
    references.extend(urls.iter().map(String::as_str));
    // References `resolve` would not fetch remotely must not reach the server.
    references.push("data:image/png;base64,AA==");
    references.push("/local/missing.png");

    let resolver = PrefetchMediaResolver::new();
    resolver.prefetch(&references);

    assert_eq!(
        server.hits.load(Ordering::SeqCst),
        urls.len(),
        "each distinct remote URL must be fetched exactly once"
    );
    let peak = server.max_in_flight.load(Ordering::SeqCst);
    assert_eq!(
        peak, PREFETCH_CONCURRENCY,
        "the server gate must fill the shared production window, without exceeding it"
    );

    for url in &urls {
        let bytes = resolver.resolve(MediaKind::Image, url).unwrap();
        assert!(bytes.starts_with(b"data:image/png;base64,"));
    }
    assert_eq!(
        server.hits.load(Ordering::SeqCst),
        urls.len(),
        "composition must read the prefetched cache instead of refetching"
    );
}

/// A URL that fails to prefetch must not be cached: `resolve` reports exactly
/// the error it reports without a prefetch.
///
/// The server hit count is the discriminating evidence. The baseline resolver
/// fetches once, the prefetch pass fetches once, and the post-prefetch `resolve`
/// must fetch a third time — a cached failure would be re-reported from the
/// cache and leave the count at two, which the error-string comparison alone
/// cannot tell apart.
#[test]
fn prefetch_failure_leaves_resolve_reporting_the_same_error() {
    use std::sync::atomic::Ordering;

    let server = spawn_counting_media_server(std::time::Duration::ZERO, 404);
    let url = format!("http://{}/missing.png", server.address);

    let without_prefetch = PrefetchMediaResolver::new();
    let expected = without_prefetch
        .resolve(MediaKind::Image, &url)
        .unwrap_err()
        .to_string();

    let with_prefetch = PrefetchMediaResolver::new();
    with_prefetch.prefetch(&[url.as_str()]);
    let actual = with_prefetch
        .resolve(MediaKind::Image, &url)
        .unwrap_err()
        .to_string();

    assert_eq!(
        actual, expected,
        "a prefetch failure must not change resolve's error"
    );
    assert_eq!(
        server.hits.load(Ordering::SeqCst),
        3,
        "the prefetch must attempt the URL and must not cache its failure, so \
         resolve has to reach the server again (baseline 1 + prefetch 1 + \
         resolve 1)"
    );
}

/// A failed first wave must not fan out over the remainder of the corpus.
#[test]
fn prefetch_stops_scheduling_after_failure() {
    use std::sync::atomic::Ordering;

    let server = spawn_counting_media_server(std::time::Duration::ZERO, 404);
    let urls: Vec<String> = (0..PREFETCH_CONCURRENCY * 8)
        .map(|index| format!("http://{}/missing-{index}.png", server.address))
        .collect();
    let references: Vec<&str> = urls.iter().map(String::as_str).collect();
    PrefetchMediaResolver::new().prefetch(&references);
    let hits = server.hits.load(Ordering::SeqCst);
    assert!(hits > 0);
    assert!(
        hits <= PREFETCH_CONCURRENCY,
        "scheduled beyond the failed wave: {hits}"
    );
}

/// Even successful waves must stop once the aggregate warm-up budget expires.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn prefetch_pass_budget_does_not_restart_for_each_wave() {
    use std::sync::atomic::Ordering;

    let server = spawn_counting_media_server(std::time::Duration::from_millis(20), 200);
    let urls: Vec<String> = (0..PREFETCH_CONCURRENCY * 32)
        .map(|index| format!("http://{}/asset-{index}.png", server.address))
        .collect();
    let references: Vec<&str> = urls.iter().map(String::as_str).collect();
    let resolver = PrefetchMediaResolver::probe_with_fetch_timeout(100_000_000);
    resolver.prefetch(&references);
    assert!(
        server.hits.load(Ordering::SeqCst) < urls.len(),
        "a pass-level budget must stop a corpus of otherwise-successful waves"
    );
    // Unscheduled/cancelled references are still resolved normally, not cached
    // as failures or silently omitted from the dataset.
    let last = resolver
        .resolve(MediaKind::Image, urls.last().unwrap())
        .unwrap();
    assert!(last.starts_with(b"data:image/png;base64,"));
}

/// Accept every connection and never reply: the fetch must fail at the
/// configured bound instead of hanging the dataset build.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn prefetch_fetch_times_out_on_hung_server() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        // Hold every accepted connection open without ever responding.
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept() {
            held.push(stream);
        }
    });
    let url = format!("http://{address}/asset.png");
    // 200 ms: the env knob's 1 s floor applies to configuration, not to
    // this direct constructor, and the test must not pay a full second.
    let resolver = PrefetchMediaResolver::probe_with_fetch_timeout(200_000_000);

    let started = std::time::Instant::now();
    let error = resolver.resolve(MediaKind::Image, &url).unwrap_err();
    let elapsed = started.elapsed();

    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "hung-server fetch was not bounded: {elapsed:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains(&url),
        "error must name the fetched URL: {message}"
    );
    assert!(
        message.contains("TimeoutError()"),
        "error must distinguish the timeout from other fetch failures: {message}"
    );
    assert!(
        !message.contains("request timeout after"),
        "generic control-plane budget text must not replace the oracle's media timeout repr: {message}"
    );
}

/// `AIPERF_HTTP_TRUST_ENV=true` routes media prefetch through the ambient
/// proxy, matching the oracle's `trust_env=AioHttpDefaults.TRUST_ENV` media
/// session (`dataset_manager.py`). The proxy fixture is the only responder, so
/// a successful encode proves the fetch traversed it.
///
/// The proxy decision reads the process environment, so this runs in a fresh
/// child with every proxy variable controlled.
#[test]
fn prefetch_honours_trust_env_through_the_ambient_proxy() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::prefetch_honours_trust_env_through_the_ambient_proxy"
        ),
        &[
            ("AIPERF_HTTP_TRUST_ENV", None),
            ("HTTP_PROXY", None),
            ("HTTPS_PROXY", None),
            ("ALL_PROXY", None),
            ("NO_PROXY", None),
            ("http_proxy", None),
            ("https_proxy", None),
            ("all_proxy", None),
            ("no_proxy", None),
        ],
    ) {
        return;
    }

    let mut png = Cursor::new(Vec::new());
    ImageBuffer::<Rgb<u8>, _>::from_pixel(1, 1, Rgb([7, 8, 9]))
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    let png = Bytes::from(png.into_inner());

    // A CONNECT proxy that answers the tunnel and serves the PNG itself, so
    // the synthetic target host never has to resolve.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_port = listener.local_addr().unwrap().port();
    let hits = Arc::new(AtomicUsize::new(0));
    let proxy_hits = hits.clone();
    let body = png.clone();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let read_head = |stream: &mut std::net::TcpStream| {
            let mut head = Vec::new();
            let mut byte = [0_u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                stream.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            String::from_utf8(head).unwrap()
        };
        let connect = read_head(&mut stream);
        assert!(connect.starts_with("CONNECT "), "not a CONNECT: {connect}");
        proxy_hits.fetch_add(1, Ordering::SeqCst);
        stream
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .unwrap();
        let request = read_head(&mut stream);
        assert!(request.starts_with("GET "), "not a GET: {request}");
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(wire.as_bytes()).unwrap();
        stream.write_all(&body).unwrap();
    });

    let _trust =
        aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
    let _proxy = aiperf_test_support::env_guard::EnvVarRestore::set(
        "HTTP_PROXY",
        format!("http://127.0.0.1:{proxy_port}"),
    );
    let _no_proxy = aiperf_test_support::env_guard::EnvVarRestore::unset("NO_PROXY");

    let resolver = PrefetchMediaResolver::new();
    let data_url = resolver
        .resolve(MediaKind::Image, "http://media-fixture.invalid/asset.png")
        .expect("the proxied media fetch must succeed");
    assert!(data_url.starts_with(b"data:image/png;base64,"));
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the media fetch must traverse the ambient proxy exactly once"
    );
}
