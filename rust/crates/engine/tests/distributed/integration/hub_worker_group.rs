// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual hub admission, heartbeat and recorded-corpus digest fencing proof.

use aiperf_engine::distributed::hub::Hub;
use aiperf_engine::distributed::hub::WorkerGroupControllerHubPlugin;
use aiperf_engine::distributed::transport::WorkerGroupClient;
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use aiperf_engine::distributed::transport::velo_transport::VeloWorkerGroupClient;
use aiperf_engine::distributed::{ControllerTransport, WorkerGroupMessage};
use std::sync::Arc;

fn hermes_trace(content: &str) -> serde_json::Value {
    serde_json::json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": "sanitized-task",
        "trial": 1,
        "tools": [],
        "turns": [{
            "prompt_tokens": 1,
            "uncached_prompt_tokens": 1,
            "completion_tokens": 1,
            "input_messages": [{"role": "user", "content": content}],
            "output_message": {"role": "assistant", "content": "recorded"},
            "prefill_s": 0.1,
            "decode_s": 0.1
        }],
        "totals": {
            "prompt_tokens_peak": 1,
            "uncached_prompt_tokens": 1,
            "completion_tokens": 1,
            "prefill_s": 0.1,
            "decode_s": 0.1,
            "total_s": 0.2
        }
    })
}

/// The plugin mounts on a hub, registers the control-plane velo handlers, and the
/// captured transport serves a real worker group register + partition round-trip — proving
/// the hub is the connect anchor the standalone controller is today. The controller's
/// planned recorded-corpus digest rides the actual admission; the worker preflights the
/// unchanged corpus, then refuses the same corpus changed after planning, and that real
/// refusal fences the controller barrier.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plugin_mounts_serves_register_and_fences_a_changed_recorded_corpus() {
    let temporary = tempfile::tempdir().expect("request replay source");
    let source = temporary.path().join("trace.json");
    std::fs::write(
        &source,
        serde_json::to_vec(&hermes_trace("controller")).unwrap(),
    )
    .unwrap();
    let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "distributed-request-replay",
        "artifact_dir": temporary.path().join("artifacts"),
        "cfg": {"datasets": [{
            "type": "file",
            "format": "agent_recording",
            "path": source,
            "sampling": "sequential",
            "options": {},
            "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
        }]},
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .expect("typed worker run");
    let dataset = serde_json::to_value(&run.cfg.datasets.as_ref().unwrap()[0]).unwrap();
    let planned_digest = aiperf_workloads::input::graph_input::recorded_corpus_digest(&dataset)
        .unwrap()
        .expect("the controller plans a Hermès corpus digest");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("hub velo");
    let controller_peer = velo.messenger().peer_info();
    let (projection, slots) =
        aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract(&run).unwrap();
    let material = aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
        aiperf_core::protocol::controller::join::TrustMode::Token,
        slots.clone(),
    )
    .unwrap();
    let worker_material = material.for_worker(slots).unwrap();
    let guard = aiperf_engine::distributed::admitted_session::AdmittedSessionGuard::controller(
        material.trust(),
        1,
    )
    .unwrap();
    let admission = aiperf_engine::distributed::admission_probe::Admission::prepare(
        &material,
        &projection,
        vec![projection.clone()],
        guard,
        aiperf_engine::distributed::phaser::Phaser::with_planned_membership(1),
        Some(planned_digest),
    )
    .unwrap();
    let phaser = admission.phaser().clone();
    let plugin = WorkerGroupControllerHubPlugin::new_for_probe(admission);
    let slot = plugin.transport_slot();

    let mut hub = Hub::new(velo);
    hub.register(Box::new(plugin))
        .expect("register worker group plugin");
    // The plugin's HTTP prefix is mounted.
    assert_eq!(hub.prefixes().collect::<Vec<_>>(), vec!["/worker-group"]);
    // The transport was captured at registration.
    let mut transport = slot
        .lock()
        .unwrap()
        .take()
        .expect("transport captured by registration");

    // A real worker group connects to the hub's velo by PeerInfo, registers, and ships a
    // heartbeat that the hub-mounted handler surfaces on the captured transport.
    let worker_group_velo = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker group velo");
    let connected =
        aiperf_engine::distributed::transport::connect::probe::connect_controller_until(
            &worker_group_velo,
            &format!("tcp://{addr}"),
            aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::after(
                std::time::Duration::from_secs(3),
            ),
        )
        .await
        .unwrap();
    let worker_guard = aiperf_engine::distributed::admitted_session::AdmittedSessionGuard::worker(
        material.trust(),
        0,
    )
    .unwrap();
    let mut worker_group = VeloWorkerGroupClient::new(
        Arc::clone(&worker_group_velo),
        controller_peer,
        Arc::clone(&worker_guard),
    )
    .unwrap();
    let reply = aiperf_engine::distributed::admission_probe::join_worker(
        &worker_group_velo,
        &connected,
        &worker_material,
        &worker_guard,
        None,
        aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::after(
            std::time::Duration::from_secs(3),
        ),
        &mut aiperf_engine::distributed::admission_probe::Startup::default(),
    )
    .await
    .unwrap();
    assert_eq!(reply.run.benchmark_id, run.benchmark_id);
    assert_eq!(reply.recorded_corpus_digest, Some(planned_digest));

    // The admitted digest verifies the unchanged corpus.
    let mut source_overrides =
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
            .with_expected_recorded_corpus_digest(reply.recorded_corpus_digest);
    aiperf_engine::distributed::worker_group::probe::preflight_worker_group_run(
        &reply.run,
        &mut source_overrides,
    )
    .await
    .expect("the planned corpus preflights through the graph route");

    // The same-host corpus changes between controller planning and worker start.
    std::fs::write(
        &source,
        serde_json::to_vec(&hermes_trace("worker changed")).unwrap(),
    )
    .unwrap();
    let error = aiperf_engine::distributed::worker_group::probe::preflight_worker_group_run(
        &reply.run,
        &mut source_overrides,
    )
    .await
    .expect_err("a corpus changed after planning must fail before START");
    assert!(
        error.contains("changed after controller planning"),
        "{error}"
    );
    assert!(error.contains(&planned_digest.to_string()), "{error}");
    assert!(!error.contains("worker changed"), "{error}");
    worker_group
        .send(&WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Err(error),
        })
        .await
        .unwrap();
    assert!(
        tokio::time::timeout(
            std::time::Duration::from_secs(3),
            transport.await_all_preflight()
        )
        .await
        .unwrap()
        .is_err(),
        "a changed recorded corpus must refuse the actual controller barrier"
    );
    assert!(
        phaser
            .complete_gate(aiperf_engine::distributed::admission_probe::START_GATE_ID)
            .is_none()
    );
    assert!(!phaser.is_started());

    use aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator;
    let mut acc = HeartbeatAccumulator::new();
    acc.observe(Some(20.0), Some(5.0), Some(50.0));
    let hb = acc.snapshot(1, Default::default(), Default::default());
    worker_group
        .send(&WorkerGroupMessage::Heartbeat {
            worker_group_id: 0,
            heartbeat: Box::new(hb),
        })
        .await
        .expect("ship heartbeat");

    match transport
        .recv()
        .await
        .expect("recv")
        .expect("some")
        .payload()
        .clone()
    {
        WorkerGroupMessage::Heartbeat {
            worker_group_id, ..
        } => assert_eq!(worker_group_id, 0),
        other => panic!("expected heartbeat, got {other:?}"),
    }
    let _ = addr;
}
