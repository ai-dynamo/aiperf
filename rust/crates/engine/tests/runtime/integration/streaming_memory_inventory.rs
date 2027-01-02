// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production streaming assembly, raw census artifacts, and graph-drain ordering.
#![cfg(feature = "streaming")]

use super::streaming_inventory::{DEADLINE, Fixture};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};

fn artifact(directory: &Path, point: &str) -> Value {
    serde_json::from_slice(
        &std::fs::read(directory.join(format!("memory_inventory_{point}.json"))).unwrap(),
    )
    .unwrap()
}

fn root(artifact: &Value) -> &Value {
    artifact["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scope| scope["scope"]["kind"] == "root")
        .expect("real root census")
}

fn assert_partial(artifact: &Value) {
    assert_eq!(artifact["event"], "memory_inventory");
    assert_eq!(artifact["artifact_version"], 1);
    assert_eq!(artifact["benchmark_id"], "streaming-inventory");
    assert!(artifact.get("sequence").is_none());
    let coverage = &artifact["coverage"];
    assert_eq!(coverage["workers_observed"], 0);
    assert_eq!(coverage["workers_expected"], 0);
    assert_eq!(coverage["workers_unavailable"], json!([]));
    assert_eq!(coverage["classes_present"], json!([]));
    for class in [
        "plans_arenas",
        "shared_store",
        "worker_statics",
        "active_sinks",
        "pins",
    ] {
        assert!(
            coverage["classes_absent"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value == class)
        );
    }
    let note = coverage["residency_note"].as_str().unwrap();
    assert!(note.contains("declared census targets=0"), "{note}");
    assert!(note.contains("topology unobserved"), "{note}");
    assert!(
        note.contains("unknown sentinel, NOT a zero-worker claim"),
        "{note}"
    );
    assert!(
        !artifact["scopes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|scope| scope["scope"]["kind"] == "worker")
    );
    let footprint = &root(artifact)["footprint"];
    assert_eq!(footprint["overflowed"], false);
    assert_eq!(footprint["diagnostic_allocations_included"], false);
    for owner in [
        "streaming.assembly.shared_content_writer_backing",
        "streaming.assembly.shared_program_writer_backing",
        "streaming.assembly.worker_topology_unobserved",
    ] {
        assert!(
            footprint["untracked_owners"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value == owner)
        );
    }
    for owner in [
        "streaming.assembly.content_writer_cell",
        "streaming.assembly.program_writer_cell",
    ] {
        let rows = footprint["components"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["name"] == owner)
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["elements"], 1);
    }
}

#[test]
fn production_streaming_artifacts_bracket_source_and_outlive_graph_drain() {
    let (fixture, source_dropped) = Fixture::new(true);
    let artifacts = fixture.probe.artifacts.clone();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let shutdown = Arc::new(tokio::sync::Notify::new());
            let notify = shutdown.clone();
            let receiver = Arc::new(Mutex::new(source_dropped));
            let router = axum::Router::new().fallback(move |body: axum::body::Bytes| {
                let receiver = receiver.clone();
                let artifacts = artifacts.clone();
                let shutdown = shutdown.clone();
                async move {
                    let request: Value = serde_json::from_slice(&body).unwrap();
                    assert!(!request["messages"].as_array().unwrap().is_empty());
                    // A real source Drop proves the consumed pipeline has gone
                    // away while this graph request still lacks its terminal.
                    tokio::task::spawn_blocking(move || receiver.lock().unwrap().recv_timeout(DEADLINE).unwrap())
                        .await.unwrap();
                    assert_partial(&artifact(&artifacts, "admission"));
                    assert!(!artifacts.join("memory_inventory_final.json").exists(),
                        "pipeline shutdown must not impersonate whole-run graph Final");
                    shutdown.notify_one();
                    ([("content-type", "text/event-stream")], concat!(
                        "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    ))
                }
            });
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            tokio::time::timeout(DEADLINE, async move {
                axum::serve(listener, router)
                    .with_graceful_shutdown(async move { notify.notified().await })
                    .await
            }).await.unwrap().unwrap();
        });
    });
    let events = fixture.execute(
        &format!("http://{address}/v1"),
        true,
        json!({"type": "http"}),
    );
    server.join().unwrap();
    let admission = artifact(&fixture.probe.artifacts, "admission");
    let final_census = artifact(&fixture.probe.artifacts, "final");
    assert_partial(&admission);
    assert_partial(&final_census);
    assert_eq!(admission["revision"], 0);
    assert_eq!(final_census["revision"], 1);
    assert!(
        final_census["observed_at_ns"].as_i64().unwrap()
            >= admission["observed_at_ns"].as_i64().unwrap()
    );
    let rows = |value: &Value| {
        root(value)["footprint"]["components"]
            .as_array()
            .unwrap()
            .clone()
    };
    assert!(
        rows(&admission)
            .iter()
            .any(|row| row["name"] == "streaming.trie.pending")
    );
    assert!(!rows(&final_census).iter().any(|row| {
        row["name"]
            .as_str()
            .unwrap()
            .starts_with("streaming.pipeline")
            || row["name"].as_str().unwrap().starts_with("streaming.trie")
    }));
    assert!(
        final_census["coverage"]["residency_note"]
            .as_str()
            .unwrap()
            .contains("pipeline consumed and dropped")
    );
    let memory_events = events
        .iter()
        .filter(|event| event["event"] == "memory_inventory")
        .collect::<Vec<_>>();
    assert_eq!(memory_events.len(), 2);
    for (event, census) in memory_events.iter().zip([&admission, &final_census]) {
        assert_eq!(event["point"], census["point"]);
        assert_eq!(event["revision"], census["revision"]);
        assert_eq!(event["coverage"], census["coverage"]);
    }
    assert!(
        events
            .windows(2)
            .all(|pair| pair[0]["sequence"].as_u64().unwrap()
                < pair[1]["sequence"].as_u64().unwrap())
    );
    let report: Value = serde_json::from_slice(
        &std::fs::read(fixture.probe.artifacts.join("aiperf-v2.json")).unwrap(),
    )
    .unwrap();
    let request_counts = report["metrics"]["request_count"]["series"]
        .as_array()
        .expect("completed requests have counter series");
    assert_eq!(
        request_counts
            .iter()
            .filter(|series| series.get("labels").is_none_or(Value::is_null))
            .count(),
        1,
        "the completion counter has one unambiguous unlabeled aggregate: {report:#}"
    );
    let model_count = request_counts
        .iter()
        .find(|series| series["labels"]["model"] == "mock")
        .expect("the graph counter carries its resolved model label");
    assert!(
        model_count["endpoint_url"]
            .as_str()
            .is_some_and(|url| url.starts_with(&format!("http://{address}/"))),
        "the graph counter carries its resolved endpoint: {model_count:#}"
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );
    assert_eq!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"],
        1
    );
}

#[test]
fn production_streaming_without_live_inputs_emits_no_inventory_artifacts() {
    let (fixture, source_dropped) = Fixture::new(false);
    let events = fixture.execute(
        "http://127.0.0.1:8000/v1",
        false,
        json!({"type": "dry_run", "clock": "real", "ttft_ms": 1, "itl_ms": 1}),
    );
    source_dropped.recv_timeout(DEADLINE).unwrap();
    assert!(
        !fixture
            .probe
            .artifacts
            .join("memory_inventory_admission.json")
            .exists()
    );
    assert!(
        !fixture
            .probe
            .artifacts
            .join("memory_inventory_final.json")
            .exists()
    );
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "memory_inventory")
    );
}
