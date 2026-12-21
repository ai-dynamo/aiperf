// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded three-node document shared by local and controller-credit publication tests.

use std::{fs, path::Path};

use serde_json::{Value, json};

pub(crate) fn seeded_document(root: &Path) -> Value {
    let dataset = root.join("graph.jsonl");
    let fixture = json!({
        "session_id": "deterministic-chain",
        "turns": [
            {"messages": [{"role": "user", "content": "first node"}], "max_tokens": 2},
            {"messages": [{"role": "user", "content": "second node"}], "max_tokens": 2},
            {"messages": [{"role": "user", "content": "third node"}], "max_tokens": 2}
        ]
    });
    fs::write(&dataset, format!("{fixture}\n")).unwrap();
    json!({
        "benchmark_id": "native-graph-determinism",
        "artifact_dir": null,
        "cli_command": null,
        "label": "native-graph-determinism",
        "random_seed": 17,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
            "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9/v1"],
                "url_strategy": "round_robin", "streaming": true,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false,
                "timeout_seconds": 0.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false},
            "tokenizer": {"name": "builtin", "revision": "main",
                "trust_remote_code": false, "apply_chat_template": false},
            // The production transport binding selects SimClock and inline
            // graph placement, with no server, socket traffic or authored waits.
            "transport": {"type": "dry_run", "clock": "sim",
                "ttft_ms": 1.0, "itl_ms": 1.0,
                "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "datasets": [{"type": "file", "path": dataset, "format": "dag_jsonl",
                "sampling": "sequential", "options": {}}],
            "phases": [{"type": "concurrency", "name": "profiling", "concurrency": 1,
                "sessions": 1, "exclude_from_results": false, "seamless": false}],
            "artifacts": {"trace": false, "inputs_path": "inputs.json",
                "records_path": "records.jsonl", "raw_path": "raw.jsonl",
                "profile_contract": "agentx-1.0.12", "outputs_path": "outputs.json"}
        }
    })
}
