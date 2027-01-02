// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native listener and threaded selected-output progress proofs.

use crate::graph_integration::graph_selected_fixture::*;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_core::model::graph::{
    input::GraphInputBundle,
    model::{GraphRecord, GraphTracePlan, GraphTraceProgram},
};
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::captured::CapturedModelOutput;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::{
    LayeredSegmentBuilder, SegmentStore,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_workloads::graph::sink::TraceSubphase;
use bytes::Bytes;
use std::{cell::Cell, collections::BTreeMap, rc::Rc, sync::Arc};
use {
    aiperf_engine::graph::phase_runtime::run_graph_phases,
    aiperf_workloads::graph::tstar::TStarWindow,
};

/// An armed listener must release its orchestrator clone before the shard
/// census, including under the real-clock reactor.
#[tokio::test(flavor = "current_thread")]
async fn armed_cancellation_listener_does_not_deadlock_shard_join() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();
    let dropped = Rc::new(Cell::new(0));
    let factory = ShardDropBackendFactory {
        processor: worker,
        dropped: dropped.clone(),
    };

    let mut pool = LayeredSegmentBuilder::new();
    let handle = pool
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"selected witness"}"#,
        ))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let root_node = programs
        .node(
            None,
            &[PromptItem::Seg(pool.view(handle).unwrap())],
            1,
            0,
            &pool,
        )
        .unwrap();
    let mut node = empty_node();
    node.program = root_node;
    node.max_tokens = Some(1);
    let plan = GraphTracePlan {
        graph: GraphRecord {
            nodes: BTreeMap::from([("same-node".into(), node.into())]).into(),
            state: BTreeMap::from([("out".into(), Default::default())]).into(),
            edges: vec![
                serde_json::from_value(serde_json::json!({"source":"START","target":"same-node"}))
                    .unwrap(),
            ],
            programs: programs.finish(),
            ..GraphRecord::default()
        },
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: "selected-trace".into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    };
    let input = GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(plan)],
        segments: Arc::new(pool.freeze().unwrap()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: vec![],
        },
        concurrent_windows: None,
    };
    let phases = [serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false, "concurrency": 1, "sessions": 1,
    }))
    .unwrap()];
    // An armed (never-fired) external cancellation source makes the phase
    // driver spawn its listener exactly as a wall-clock profile run does.
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let mut output = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tokio::task::LocalSet::new().run_until(run_graph_phases(
            &phases,
            "benchmark",
            dir.path(),
            &input,
            aiperf_core::clock::RealClock::new(),
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![vec![]],
            &factory,
            OnFailure::Abort,
            None,
            None,
            Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
            Some(cancellation),
            None,
            None,
        )),
    )
    .await
    .expect("the shard join must not deadlock behind the queued listener abort")
    .expect("the phase run completes");

    assert_eq!(
        dropped.get(),
        1,
        "placement teardown precedes intake return"
    );
    let mut spools = output.take_selected_outputs_for_probe();
    assert_eq!(spools.len(), 1, "one admitted worker, one handoff");
    for spool in spools.drain(..) {
        coordinator.capture.absorb_shard(spool).await.unwrap();
    }
    assert!(
        coordinator.capture.finish().await.unwrap().is_none(),
        "no profiling rows means no selected document"
    );
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn stalled_real_writer_does_not_delay_graph_successor_or_loopback_io() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator_with_output(
        &root,
        aiperf_engine::kernel::output_worker::OutputWorker::start().unwrap(),
    );
    let worker = coordinator.worker_input().prepare_processor().unwrap();
    let handle = coordinator.output.as_ref().unwrap().handle();
    let (writer_thread, release) = wait_output(handle.gate_for_test()).unwrap();
    assert_ne!(writer_thread, std::thread::current().id());

    let driven = drive_flat_trace_on_clock(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        None,
        aiperf_core::clock::RealClock::new(),
    );
    driven.result.unwrap();
    assert!(driven.playback_failure.is_none());
    assert_eq!(
        driven.records.len(),
        2,
        "the dependent graph node completed while writing was gated"
    );
    assert_eq!(handle.backlog().pending_records, 2);
    assert!(
        driven.records.iter().all(
            |record| record.output == CapturedModelOutput::from_parts("R1C1R2C2", Some("R1R2"))
        )
    );
    release.send(false).unwrap();
    let drained = drain_selected(&worker);
    assert_eq!(drained.receipt.accepted_records, 2);
    assert_eq!(drained.receipt.processed_records, 2);
    coordinator.absorb(drained).unwrap();
    coordinator.publish().unwrap().unwrap();
    let rows = published_rows(&root);
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row["response_text"] == "R1C1R2C2"));
}
