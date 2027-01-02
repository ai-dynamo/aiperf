// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measure the shared dial seam's receive throughput under both
//! `ReceiveBufferPolicy` values through `HttpTransport::get`.
//!
//! `get` is the control-plane GET path. The dataset fetcher uses its sibling
//! `get_dataset`; both funnel into `get_with_redirects`. Inference dispatch is
//! `send_request`. They share the same socket policy, so this measures the
//! socket seam, not inference-path throughput or identical redirect policy.
//! Run it against a large object on a host whose `net.core.rmem_max` is below
//! the oracle's 10 MiB request to see the pinned-buffer cap:
//!
//! ```text
//! cargo run --release -p aiperf-core --example transport_http_wire_bench_receive_buffer -- <url> auto
//! cargo run --release -p aiperf-core --example transport_http_wire_bench_receive_buffer -- <url> oracle
//! ```
//!
//! Arguments are `<url> <auto|oracle>` pairs, and more than one pair may be
//! given: each pair is measured in turn against the same host, which is how a
//! size series (the buffer-policy crossover) is produced in one invocation.
//!
//! It prints one JSON line per pair: policy, status, bytes, seconds, MB/s, and
//! error. Invalid elapsed time and undefined/non-finite throughput are `null`,
//! not invented zeroes. Nothing is asserted; this is a measurement tool, not a
//! test.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use aiperf_core::transport_sdk::socket::ReceiveBufferPolicy;

/// Build the exact JSON row emitted by the example; invalid measurements stay
/// absent rather than being reported as a finite throughput result.
pub(crate) fn measurement_json(
    policy: ReceiveBufferPolicy,
    status: Option<u16>,
    bytes: usize,
    elapsed: f64,
    error: Option<&str>,
) -> serde_json::Value {
    let seconds = (elapsed.is_finite() && elapsed >= 0.0).then_some(elapsed);
    let mb_s = seconds
        .filter(|seconds| *seconds > 0.0)
        .map(|seconds| bytes as f64 / 1e6 / seconds)
        .filter(|rate| rate.is_finite());
    let policy = match policy {
        ReceiveBufferPolicy::Auto => "Auto".to_owned(),
        ReceiveBufferPolicy::Oracle => "Oracle".to_owned(),
        ReceiveBufferPolicy::Explicit(size) => format!("Explicit({size})"),
    };
    serde_json::json!({
        "policy": policy,
        "status": status,
        "bytes": bytes,
        "seconds": seconds,
        "mb_s": mb_s,
        "error": error,
    })
}

#[cfg(not(test))]
fn main() {
    use std::rc::Rc;

    use aiperf_core::clock::Clock;
    use aiperf_core::clock::RealClock;
    use aiperf_core::model::exchange::measure::Response;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    use aiperf_core::transport_http_wire::models::RequestConfig;
    use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

    let mut args = std::env::args().skip(1);
    let mut targets = Vec::new();
    while let Some(url) = args.next() {
        let policy = match args.next().as_deref() {
            Some("oracle") => ReceiveBufferPolicy::Oracle,
            Some("auto") | None => ReceiveBufferPolicy::Auto,
            Some(other) => panic!("unknown policy {other:?}; expected auto or oracle"),
        };
        targets.push((url, policy));
    }
    assert!(
        !targets.is_empty(),
        "usage: bench_receive_buffer <url> <auto|oracle> [<url> <auto|oracle> ...]"
    );

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build a current-thread runtime");
    let local = tokio::task::LocalSet::new();
    runtime.block_on(local.run_until(async move {
        let clock: Rc<dyn Clock> = RealClock::new();
        for (url, policy) in targets {
            let config = ClientConfig {
                socket: aiperf_core::transport_sdk::socket::SocketConfig {
                    receive_buffer: policy,
                    ..aiperf_core::transport_sdk::socket::SocketConfig::default()
                },
                ..ClientConfig::default()
            };
            let transport = HttpTransport::new(Rc::clone(&clock), config);
            let started = std::time::Instant::now();
            let record = transport.get(&RequestConfig::new(url)).await;
            let elapsed = started.elapsed().as_secs_f64();
            let bytes = record
                .responses
                .iter()
                .map(|response| match response {
                    Response::Text(text) => text.body.len(),
                    Response::Binary(binary) => binary.raw_bytes.len(),
                    Response::Sse(_) | Response::AwsEventStream(_) => 0,
                })
                .sum();
            println!(
                "{}",
                measurement_json(
                    policy,
                    record.status,
                    bytes,
                    elapsed,
                    record.error.as_ref().map(|error| error.message.as_str()),
                )
            );
        }
    }));
}
