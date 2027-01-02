// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable typed-run fixtures for runtime unit tests.
//!
//! These build a strict `BenchmarkRun` directly rather than round-tripping a
//! config document, so a test can start from a real typed run without owning a
//! private copy of the same JSON. Production code never sees this module.

use aiperf_core::config::model::BenchmarkRun;
use serde_json::Value;

/// A synthetic-dataset HTTP run with endpoint overrides applied.
pub(crate) fn endpoint_run(overrides: Value) -> BenchmarkRun {
    endpoint_run_with_transport(overrides, serde_json::json!({"type": "http"}))
}

/// A synthetic-dataset run with endpoint and transport overrides applied.
pub(crate) fn endpoint_run_with_transport(overrides: Value, transport: Value) -> BenchmarkRun {
    let mut endpoint = serde_json::json!({
        "type": "chat", "urls": ["https://example.test"], "url_strategy": "round_robin",
        "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
        "proxy_from_env": false,
        "use_legacy_max_tokens": false, "use_server_token_count": false,
        "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
        "connection_limit": 2500, "keepalive_timeout": 300.0,
        "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
        "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
        "wait_for_model_mode": "inference"
    });
    endpoint.as_object_mut().expect("endpoint object").extend(
        overrides
            .as_object()
            .expect("endpoint overrides object")
            .clone(),
    );
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "http-policy", "artifact_dir": "/tmp/http-policy",
        "cli_command": null, "label": "http-policy", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": endpoint, "transport": transport,
            "datasets": [{"type": "synthetic", "entries": 1,
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"mean": 1.0, "stddev": 0.0}},
                "sampling": "sequential", "turn_delay_ratio": 1.0}],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}]
        }
    }))
    .expect("typed endpoint run")
}
