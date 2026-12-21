// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native held-report census through original final report receipt.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::graph::model::{ExecutableGraphNode, GraphTracePlan, GraphTraceProgram};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::segment_store::{SegmentStore, layered::LayeredSegmentStore};
use aiperf_engine::graph::execution::integration_support::GraphWorkerProbe;
use serde_json::Value;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
};

use crate::graph_integration::graph_report_fixtures::{
    DiscardGraphExecutionEvents, HeldGraphReportCounts, ReleaseGraphReportCounts, empty_node,
    spawn_mock, worker_parts,
};

#[test]
fn native_http_held_report_sink_remains_in_census_until_final_receipt() {
    let clock = RealClock::new();
    let driven = clock.clone();
    let outcome = driven.drive(Box::pin(async move {
        let url = spawn_mock().await;
        let origin = clock.now_ns();
        let (entered, counting) = tokio::sync::oneshot::channel();
        let counts = Arc::new(HeldGraphReportCounts {
            released: Mutex::new(false),
            changed: std::sync::Condvar::new(),
            entered: Mutex::new(Some(entered)),
        });
        let release = ReleaseGraphReportCounts(counts.clone());
        let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![url],
                    streaming: true,
                    use_server_token_count: false,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
            Some(RecordTokenAccounting::new(
                counts,
                Arc::new(AuthoredInputTokenCounter),
            )),
            Arc::new(
                aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                    aiperf_engine::request::turn_execution::HttpExecutionFactory,
                )),
            ),
            None,
            GraphCaptureSwitches {
                raw_enabled: true,
                ..GraphCaptureSwitches::default()
            },
        )
        .unwrap();
        let endpoint_runtime = factory.prepare_worker(clock.clone(), origin, "m").unwrap();
        let segments: Arc<dyn SegmentStore> = Arc::new(LayeredSegmentStore::default());
        let mut parts = worker_parts(
            clock,
            endpoint_runtime,
            segments,
            origin,
            Arc::new(DiscardGraphExecutionEvents),
        );
        parts.raw_enabled = true;
        let worker = GraphWorkerProbe::new(parts);
        let execution = worker
            .execute_trace(branch_tally_program("held-report-census"), None)
            .await;
        assert!(
            execution.is_ok(),
            "original execution must not wait for report counts: {execution:?}"
        );
        counting.await.unwrap();
        assert!(worker.active_trace_count() == 0);
        let census = || {
            let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
            worker.record_worker_scope_memory(&mut tracker);
            tracker.finish()
        };
        let pending = census();
        assert!(pending.components.iter().any(|row| row.name
            == "graph.runtime.worker.reporting_sink_owner"
            && row.elements == 1));
        assert!(
            pending
                .untracked_owners
                .iter()
                .any(|name| name == "graph.runtime.reports.pending_task_payloads")
        );
        let finishing = worker.finish_trace_reports("held-report-census", execution);
        tokio::pin!(finishing);
        std::future::poll_fn(|cx| {
            assert!(finishing.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        let finalizing = census();
        assert!(finalizing.components.iter().any(|row| row.name
            == "graph.runtime.worker.reporting_sink_owner"
            && row.elements == 1));
        drop(release);
        let finalized = finishing.await;
        finalized.execution.unwrap();
        finalized.reporting.unwrap();
        finalized.retirement.unwrap();
        assert!(worker.pending_trace_count() == 0);
        let completed = census();
        assert!(
            !completed
                .components
                .iter()
                .any(|row| row.name == "graph.runtime.worker.reporting_sink_owner")
        );
        assert!(
            !completed
                .untracked_owners
                .iter()
                .any(|name| name == "graph.runtime.reports.pending_task_payloads")
        );
    }));
    assert!(!outcome.deadlocked);
}

fn branch_tally_program(trace_id: &str) -> GraphTraceProgram {
    let mut node = empty_node();
    node.metadata
        .insert("lineage_session".into(), Value::from("child"));
    node.metadata.insert("agent_depth".into(), Value::from(1));
    node.metadata.insert("turn_index".into(), Value::from(0));
    let mut graph = aiperf_core::model::graph::model::GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert("child-turn-0".into(), ExecutableGraphNode::Llm(node));
    graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: aiperf_core::model::graph::model::START_NODE_ID.into(),
            target: "child-turn-0".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    })
}
