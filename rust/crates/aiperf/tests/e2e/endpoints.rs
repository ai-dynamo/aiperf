// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint dialects registered by the stock application registry.
//!
//! The endpoint registry is the run's dialect authority: it resolves a canonical
//! id or a compatibility alias to exactly one factory, and rejects everything
//! else before a socket, dataset, or stream is opened.

use crate::common::{AIPerfHarness, MockServer, MockServerConfig};
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory,
};

fn stock_registry() -> AIPerfRegistry {
    BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes")
}

#[test]
fn core_endpoint_dialects_are_registered() {
    let registry = stock_registry();
    let ids: Vec<&str> = registry
        .endpoints()
        .canonical_ids()
        .map(|id| id.as_str())
        .collect();
    for id in [
        "chat",
        "completions",
        "responses",
        "messages",
        "embeddings",
        "chat_embeddings",
        "raw",
        "template",
    ] {
        assert!(
            ids.contains(&id),
            "endpoint dialect {id:?} must be registered, got {ids:?}"
        );
    }
}

#[test]
fn every_declared_alias_resolves_to_its_canonical_id() {
    let registry = stock_registry();
    let endpoints = registry.endpoints();
    let mut alias_count = 0usize;
    for descriptor in endpoints.descriptors() {
        for alias in descriptor.aliases {
            alias_count += 1;
            let alias_id = EndpointId::new(*alias).expect("well-formed alias id");
            let canonical = endpoints
                .canonical_id(&alias_id)
                .unwrap_or_else(|error| panic!("alias {alias:?} must resolve: {error}"));
            assert_eq!(
                canonical.as_str(),
                descriptor.id,
                "alias {alias:?} must resolve to its own canonical id"
            );
        }
    }
    assert!(
        alias_count > 0,
        "the built-in dialects declare compatibility aliases; none were found"
    );
}

/// Execute the tutorial's single-worker, single-turn benchmark
/// against distinct loopback listeners. This proves URL acceptance and local
/// round-robin distribution, not multi-turn session stickiness.
#[tokio::test]
async fn repeated_urls_load_balance_two_distinct_local_endpoints() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(cfg.clone()).await;
    let second = MockServer::start_with(cfg);
    assert_ne!(harness.mock.url, second.url);

    let result = harness.run_timeout(
        &format!(
            "--model mock-model --url {} --url {} --url-strategy round_robin \
             --endpoint-type chat --streaming --tokenizer builtin \
             --request-rate 20 --request-count 10 --concurrency 1 --workers-max 1 \
             --isl 8 --isl-stddev 0 --osl 4 --osl-stddev 0 --random-seed 42 \
             --export-level raw --no-gpu-telemetry --no-server-metrics \
             --no-auto-plot --ui none",
            harness.mock.url, second.url,
        ),
        30,
    );
    assert!(result.success(), "{}", result.stderr);
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 10);
    assert!(records.iter().all(|row| row["error"].is_null()));

    let mut arrivals = Vec::new();
    for (index, server) in [&harness.mock, &second].into_iter().enumerate() {
        let captures: Vec<_> = server
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .collect();
        assert_eq!(
            captures.len(),
            5,
            "endpoint {index} must receive five requests"
        );
        for capture in captures {
            let payload: serde_json::Value =
                serde_json::from_slice(&capture.body).expect("captured chat body");
            assert_eq!(payload["model"], "mock-model");
            assert_eq!(payload["stream"], true);
            arrivals.push((capture.received_at, index));
        }
    }
    arrivals.sort_by_key(|(received_at, _)| *received_at);
    assert_eq!(
        arrivals.iter().map(|(_, index)| *index).collect::<Vec<_>>(),
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "one worker's single-turn credits must cycle URLs",
    );
}

#[test]
fn an_unregistered_endpoint_id_fails_closed() {
    let registry = stock_registry();
    let unknown = EndpointId::new("definitely_not_an_endpoint").expect("well-formed id");
    assert!(
        registry.endpoints().canonical_id(&unknown).is_err(),
        "an unregistered endpoint id must be rejected, not resolved"
    );
}
