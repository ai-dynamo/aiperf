// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content-server receipt accounting through real HTTP and admitted transports.

use aiperf_engine::distributed::controller::receipt_probe::{
    ContentServerGates, DistributedProfilerCoordinator, controller_phase_signal_inventory,
};
use aiperf_engine::distributed::transport::WorkerGroupPhaseSignal;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn content_server_phase_receipts_follow_the_armed_inventory() {
    use crate::distributed_integration::control_transport::exercise_phase_signal_inventory;
    use aiperf_engine::kernel::distributed_hooks::{
        CONTENT_SERVER_DRAIN_GATE, CONTENT_SERVER_PUBLICATION_GATE,
    };
    use axum::{Router, http::StatusCode, routing::post};

    tokio::task::LocalSet::new()
        .run_until(async {
            let calls = Arc::new(AtomicUsize::new(0));
            let hook_calls = Arc::clone(&calls);
            let app = Router::new().route(
                "/{action}",
                post(move || {
                    let calls = Arc::clone(&hook_calls);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        StatusCode::NO_CONTENT
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });

            for (enabled, content_dir) in [
                (true, Some("/tmp/publication-gate-content")),
                (true, None),
                (false, Some("/tmp/publication-gate-content")),
            ] {
                for trust in [
                    aiperf_core::protocol::controller::join::TrustMode::Token,
                    aiperf_core::protocol::controller::join::TrustMode::Mac,
                ] {
                    let mut run = publication_run(content_dir);
                    run.cfg.content_server.as_mut().unwrap().enabled = enabled;
                    let mut gates = ContentServerGates::armed(&run).unwrap();
                    let armed = gates.is_some();
                    let phaser =
                        aiperf_engine::distributed::phaser::Phaser::with_planned_membership(2);
                    let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
                        "chat",
                        vec![format!("http://{address}")],
                    );
                    endpoint.server_profiler =
                        Some(aiperf_core::config::model::endpoint::ServerProfilerConfig {
                            urls: None,
                            start_body: None,
                            timeout_seconds: Some(1.0),
                            start_path: Some("/start".into()),
                            stop_path: Some("/stop".into()),
                        });
                    run.cfg.endpoint = Some(endpoint);
                    let mut profiler = DistributedProfilerCoordinator::prepare(
                        &run,
                        &phaser,
                        ["profiling".to_owned()],
                    )
                    .unwrap();
                    let inventory =
                        controller_phase_signal_inventory(profiler.phase_names(), gates.as_ref());
                    let unknown_publication = format!("{CONTENT_SERVER_PUBLICATION_GATE}-unknown");
                    let unknown_drain = format!("{CONTENT_SERVER_DRAIN_GATE}-unknown");
                    // Admission and successful accounting are independent expectations.
                    // Complete is checked after both Ready gates have already released.
                    let signals = [
                        ("profiling", WorkerGroupPhaseSignal::Ready, true, true),
                        ("profiling", WorkerGroupPhaseSignal::Complete, true, true),
                        (
                            CONTENT_SERVER_PUBLICATION_GATE,
                            WorkerGroupPhaseSignal::Ready,
                            armed,
                            armed,
                        ),
                        (
                            CONTENT_SERVER_DRAIN_GATE,
                            WorkerGroupPhaseSignal::Ready,
                            armed,
                            armed,
                        ),
                        (
                            CONTENT_SERVER_PUBLICATION_GATE,
                            WorkerGroupPhaseSignal::Complete,
                            armed,
                            false,
                        ),
                        (
                            CONTENT_SERVER_DRAIN_GATE,
                            WorkerGroupPhaseSignal::Complete,
                            armed,
                            false,
                        ),
                        (
                            unknown_publication.as_str(),
                            WorkerGroupPhaseSignal::Ready,
                            false,
                            false,
                        ),
                        (
                            unknown_drain.as_str(),
                            WorkerGroupPhaseSignal::Ready,
                            false,
                            false,
                        ),
                    ];
                    exercise_phase_signal_inventory(
                        trust,
                        inventory,
                        &signals,
                        async |group, phase, signal| {
                            if phase == "profiling" {
                                return profiler.on_signal(&phaser, 2, group, phase, signal).await;
                            }
                            let gates = gates.as_mut().expect("only armed gates reach accounting");
                            if signal == WorkerGroupPhaseSignal::Complete {
                                assert!(gates.publication_released() && gates.drain_released());
                            }
                            let result = gates.on_signal(&phaser, 2, group, phase, signal);
                            if signal == WorkerGroupPhaseSignal::Ready {
                                let gate = if phase == CONTENT_SERVER_PUBLICATION_GATE {
                                    gates.publication_released()
                                } else {
                                    gates.drain_released()
                                };
                                assert_eq!(gate, group == 1);
                            }
                            result
                        },
                    )
                    .await;
                    assert!(!profiler.needs_stop());
                    assert_eq!(phaser.current_generation(), if armed { 3 } else { 1 });
                }
            }
            assert_eq!(calls.load(Ordering::SeqCst), 12, "one start/stop per run");
            server.abort();
            let _ = server.await;
        })
        .await;
}

fn publication_run(content_dir: Option<&str>) -> aiperf_core::config::model::BenchmarkRun {
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "publication-gate",
        "artifact_dir": "/tmp/publication-gate-artifacts",
        "cfg": {
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 2, "ui": "none"},
            "content_server": {
                "enabled": true,
                "host": "127.0.0.1",
                "port": 8090,
                "content_dir": content_dir,
                "max_tracked_records": 100
            },
            "phases": [{
                "name": "profiling", "type": "constant", "rate": 1.0,
                "exclude_from_results": false, "seamless": false, "duration": 1.0
            }]
        },
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .expect("publication gate fixture run")
}
