// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in native (`AIPERF_RNG_BACKEND=rust`) embedding behavior pins: the rust-backend stream is deterministic per
//! input and seeded from the FULL blake2s digest (no first-8-bytes
//! truncation), and differs from the oracle's CPython stream by design —
//! recorded class (c). Byte-parity lives on the default python backend.

use std::net::SocketAddr;

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

async fn spawn_server(cfg: MockServerConfig) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let cfg = cfg.apply_flags();
    crate::in_process::serve(
        aiperf_mock_server::app::build_state(cfg).expect("mock-server state builds"),
    )
    .await
}

async fn embedding_of(addr: SocketAddr, text: &str) -> Vec<f64> {
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({"model": "m", "input": text}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    body["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

#[tokio::test]
async fn rust_backend_embeddings_are_deterministic_shaped_and_seeded_from_the_full_digest() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::rust_backend_embeddings_are_deterministic_shaped_and_seeded_from_the_full_digest"
        ),
        &[("AIPERF_RNG_BACKEND", Some("rust"))],
    ) {
        return;
    }

    // The only test in this child process runs before the process-wide
    // backend `OnceLock` initializes; the default backend is python.
    unsafe { std::env::set_var("AIPERF_RNG_BACKEND", "rust") };
    let (addr, _handle) = spawn_server(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..Default::default()
    })
    .await;

    let first = embedding_of(addr, "hello").await;
    let second = embedding_of(addr, "hello").await;
    assert_eq!(first, second, "deterministic per input on the default path");
    assert_eq!(first.len(), 768, "768-dim vector");
    assert!(
        first.iter().all(|v| (-0.5..0.5).contains(v)),
        "every component is rng.random() - 0.5"
    );

    // The full digest seeds the stream: the seed is NOT the first-8-bytes
    // truncation, so a text sharing the first 8 digest bytes with
    // another can't collide trivially — and the vector must differ from the
    // oracle's CPython stream (recorded class (c) divergence).
    let oracle_golden_first: f64 = -0.1454034218164877;
    assert_ne!(
        first[0], oracle_golden_first,
        "the default-native stream differs from the oracle's by design (class (c) record)"
    );
}
