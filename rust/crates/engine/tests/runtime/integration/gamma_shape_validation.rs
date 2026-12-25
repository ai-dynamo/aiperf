// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gamma shape admission through the strict native run boundary.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_engine::runtime::application::Application;
use aiperf_workloads::static_validation::RunRole;

#[test]
fn strict_gamma_run_rejects_nonpositive_shape_before_artifacts() {
    let application =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    for smoothness in [0.0, -1.0] {
        let dir = tempfile::tempdir().expect("temporary root");
        let artifacts = dir.path().join("artifacts");
        let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "gamma-shape",
            "artifact_dir": artifacts,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:9"],
                    "url_strategy": "round_robin", "streaming": true,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "per_chunk_usage": false, "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "polling_interval_seconds": 0.1,
                    "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference", "proxy_from_env": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic"}],
                "phases": [{"exclude_from_results": false, "seamless": false,
                    "name": "profiling", "kind": "profiling", "type": "gamma",
                    "rate": 5.0, "requests": 2, "smoothness": smoothness
                }]
            },
            "cli_command": null, "label": "", "random_seed": 1,
            "planned_replay_traces": [], "sweep_id": null,
            "trial": 0, "variation": null, "variables": {}
        }))
        .expect("strict run decodes");
        let error = application
            .validate_run_static(&run, RunRole::InitialPython)
            .expect_err("nonpositive gamma shape must refuse");
        assert!(
            error
                .to_string()
                .contains("smoothness must be finite and greater than 0"),
            "{error:#}"
        );
        assert!(!artifacts.exists(), "invalid run created artifacts");
    }
}
