// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen-registry admissibility coverage.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory,
};
use aiperf_workloads::planning::RegistryOptionValidator;

fn run(endpoint: &str, dataset: serde_json::Value, streaming: bool) -> BenchmarkRun {
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "registry-validation",
        "artifact_dir": "/tmp/registry-validation",
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": {
                "urls": ["http://localhost:8000"],
                "type": endpoint,
                "streaming": streaming,
                "url_strategy": "round_robin",
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0,
                "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false
            },
            "transport": {"type": "http"},
            "datasets": [dataset]
        },
        "cli_command": null,
        "label": "",
        "random_seed": 1,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .expect("test run decodes")
}

fn synthetic(extra: serde_json::Value) -> serde_json::Value {
    let mut dataset = serde_json::json!({"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic"});
    dataset
        .as_object_mut()
        .expect("synthetic dataset is an object")
        .extend(
            extra
                .as_object()
                .expect("synthetic additions are an object")
                .clone(),
        );
    dataset
}

fn frozen_registry() -> AIPerfRegistry {
    BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes")
}

#[test]
fn frozen_endpoint_registry_canonicalizes_aliases_and_rejects_unsupported_cache_bust() {
    let registry = frozen_registry();
    let run = run(
        "vllm_token_generate",
        synthetic(serde_json::json!({
            "prompts": {
                "batch_size": 1,
                "isl": {"mean": 550.0, "stddev": 0.0},
                "random_corpus_style": "vllm",
                "cache_bust": {"target": "first_turn_prefix"}
            }
        })),
        false,
    );

    let error = RegistryOptionValidator::new(&registry)
        .expect("registry metadata is valid")
        .validate(&run)
        .expect_err("vLLM token generation does not support cache bust");

    assert_eq!(error.option().as_str(), "dataset.cache_bust");
    assert_eq!(error.subject().component_id().as_str(), "vllm_generate");
    assert_eq!(error.rule_id().as_str(), "endpoint.cache_bust.v1");
}

#[test]
fn named_profile_streaming_is_checked_without_broadcasting_dataset_facts() {
    let registry = frozen_registry();
    let mut value = serde_json::to_value(run(
        "chat",
        synthetic(serde_json::json!({"system_prompt": "default-owned"})),
        false,
    ))
    .expect("run serializes");
    value["cfg"]["endpoint_profiles"] = serde_json::json!({
        "graph_embeddings": {"type": "embeddings", "streaming": false}
    });
    let run: BenchmarkRun = serde_json::from_value(value).expect("profile run decodes");

    RegistryOptionValidator::new(&registry)
        .expect("registry metadata is valid")
        .validate(&run)
        .expect("loaded graph ownership remains a deferral");
}
