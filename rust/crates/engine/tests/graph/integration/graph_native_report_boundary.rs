// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual HTTP graph progress and required playback evidence boundaries.

use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::policy::{DagChildTruncationLedger, StopConditionNodePolicy};
use aiperf_workloads::graph::tools::{
    RecordedReplayTraceProgramDriverFactory, StaticGraphTraceProgramDriverFactory,
    TraceProgramDriverFactory,
};
use aiperf_workloads::timing::{RunState, StopChecker, StopConfig};
use anyhow::Result;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::events::GraphExecutionEventSink,
    aiperf_workloads::graph::events::GraphNodeFinished,
};
use {
    aiperf_engine::graph::execution::integration_support::GraphWorkerProbe,
    aiperf_engine::graph::execution::integration_support::node_issue_observer_for_probe,
};

use crate::graph_integration::graph_report_fixtures::{
    HeldGraphReportCounts, ReleaseGraphReportCounts, spawn_mock, two_node_program, worker_parts,
};

#[derive(Default)]
struct BoundaryState {
    issued: Vec<String>,
    finished: BTreeMap<String, GraphNodeFinished>,
    records: Vec<(String, CapturedRecord)>,
}

#[derive(Default)]
struct BoundaryEvents(Mutex<BoundaryState>);

impl GraphExecutionEventSink for BoundaryEvents {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        let mut state = self.0.lock().unwrap();
        match event {
            GraphExecutionEvent::NodeIssued { node_id, .. } => state.issued.push(node_id),
            GraphExecutionEvent::NodeFinished {
                node_id, finished, ..
            } => {
                assert!(
                    state.finished.insert(node_id.unwrap(), finished).is_none(),
                    "one original terminal per node"
                );
            }
            GraphExecutionEvent::Record {
                node_id, record, ..
            } => state.records.push((node_id.unwrap(), *record)),
            GraphExecutionEvent::ReportFailure { error, .. } => {
                panic!("unexpected graph report failure: {error}")
            }
            _ => {}
        }
        Ok(())
    }
}

fn drive_boundary(raw_enabled: bool, required_trial: bool) {
    let clock = RealClock::new();
    let driven = clock.clone();
    let outcome = driven.drive(Box::pin(async move {
        let clock: Rc<dyn Clock> = clock;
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
                raw_enabled,
                ..GraphCaptureSwitches::default()
            },
        )
        .unwrap();
        let driver: Arc<dyn TraceProgramDriverFactory> = if required_trial {
            Arc::new(RecordedReplayTraceProgramDriverFactory::recorded_only())
        } else {
            Arc::new(StaticGraphTraceProgramDriverFactory)
        };
        let endpoint_runtime = factory.prepare_worker(clock.clone(), origin, "m").unwrap();
        let events = Arc::new(BoundaryEvents::default());
        let trace_id = if required_trial {
            "required-http-boundary"
        } else {
            "ordinary-http-boundary"
        };
        let (program, segments) = two_node_program(trace_id, required_trial);
        let mut parts = worker_parts(
            clock.clone(),
            endpoint_runtime,
            segments,
            origin,
            events.clone(),
        );
        parts.raw_enabled = raw_enabled;
        parts.trace_driver = driver;
        parts.node_policy = Some(Rc::new(StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig::default())),
            RunState::default().into_shared(),
            clock.clone(),
            DagChildTruncationLedger::default(),
            None,
            Some(node_issue_observer_for_probe(events.clone(), 7)),
        )));
        let output = tempfile::tempdir().unwrap();
        if required_trial {
            parts.playback_output = Some(output.path().to_path_buf());
        }
        let worker = GraphWorkerProbe::new(parts);
        let executing = tokio::task::spawn_local({
            let worker = worker.clone();
            async move { worker.execute_trace(program, None).await }
        });
        timeout(&clock, 10_000_000_000, counting)
            .await
            .unwrap()
            .unwrap();
        let (sentinel, progressed) = tokio::sync::oneshot::channel();
        tokio::task::spawn_local(async move {
            tokio::task::yield_now().await;
            sentinel.send(()).unwrap();
        });
        timeout(&clock, 10_000_000_000, progressed)
            .await
            .unwrap()
            .unwrap();
        let execution = if required_trial {
            assert!(
                !executing.is_finished(),
                "required evidence must keep its causal reply pending"
            );
            {
                let state = events.0.lock().unwrap();
                assert_eq!(state.issued, ["first"]);
                assert_eq!(
                    state.finished.len(),
                    1,
                    "original control precedes required counts"
                );
                assert!(state.records.is_empty());
            }
            let sink = worker.active_graph_sink().unwrap();
            {
                let capture = sink.playback_capture().unwrap();
                let (reserved, parent) = capture.model_terminal_cursor();
                assert_eq!(
                    reserved, 1,
                    "producer already reserved the original model event"
                );
                assert_eq!(parent, "model-call-0");
            }
            assert_eq!(
                std::fs::read_dir(output.path()).unwrap().count(),
                0,
                "no terminal bundle before required evidence"
            );
            drop(release);
            timeout(&clock, 10_000_000_000, executing)
                .await
                .unwrap()
                .unwrap()
        } else {
            let execution = timeout(&clock, 10_000_000_000, executing)
                .await
                .unwrap()
                .unwrap();
            {
                let state = events.0.lock().unwrap();
                assert_eq!(
                    state.issued,
                    ["first", "second"],
                    "nonfinal graph successor dispatches while counts are held"
                );
                assert_eq!(state.finished.len(), 2);
                assert!(state.finished.values().all(|finished| finished.has_response
                    && finished.settlement.terminal == ReplayTerminalStatus::Completed));
                assert!(
                    state.records.is_empty(),
                    "no early report snapshot or fabricated Ready row"
                );
            }
            assert_eq!(worker.pending_report_count(trace_id).unwrap(), 2);
            let finishing = worker.finish_trace_reports(trace_id, execution.clone());
            tokio::pin!(finishing);
            std::future::poll_fn(|cx| {
                assert!(
                    finishing.as_mut().poll(cx).is_pending(),
                    "report barrier must retain real count custody"
                );
                std::task::Poll::Ready(())
            })
            .await;
            drop(release);
            let completion = timeout(&clock, 10_000_000_000, finishing).await.unwrap();
            completion.reporting.unwrap();
            completion.retirement.unwrap();
            assert_eq!(completion.execution, execution);
            execution
        };
        assert!(
            execution.is_ok(),
            "original HTTP graph execution: {execution:?}"
        );
        if required_trial {
            let completion = timeout(
                &clock,
                10_000_000_000,
                worker.finish_trace_reports(trace_id, execution.clone()),
            )
            .await
            .unwrap();
            completion.reporting.unwrap();
            completion.retirement.unwrap();
            assert_eq!(completion.execution, execution);
            let bundle =
                aiperf_results::playback::decode::read_bundle(&output.path().join(trace_id))
                    .unwrap();
            let terminals = bundle
                .events
                .iter()
                .filter_map(|event| match &event.detail {
                    aiperf_results::playback::bundle::EventDetail::ModelCallTerminal(detail) => {
                        Some(detail)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(terminals.len(), 2);
            let state = events.0.lock().unwrap();
            for terminal in terminals {
                let original = state.finished.get(&terminal.trace_id).unwrap();
                assert_eq!(
                    terminal.elapsed_ns,
                    Some(
                        (original.settlement.at_ns + origin).abs_diff(original.request_started_ns)
                    )
                );
                assert_eq!(terminal.output_tokens, Some(2));
            }
            for pair in bundle.events.windows(2) {
                assert!(pair[1].offset_ns >= pair[0].offset_ns);
                assert_eq!(pair[1].parent_event_ids, [pair[0].event_id.clone()]);
            }
        }
        let state = events.0.lock().unwrap();
        assert_eq!(state.records.len(), 2);
        assert_eq!(
            state.finished.len(),
            2,
            "late records do not emit another operation return"
        );
        let rows = state
            .records
            .iter()
            .map(|(_, record)| record.uuid)
            .collect::<HashSet<_>>();
        assert_eq!(
            rows.len(),
            2,
            "each original operation must have exactly one native row"
        );
        assert_eq!(
            rows,
            state
                .finished
                .values()
                .map(|finished| finished.uuid)
                .collect::<HashSet<_>>()
        );
        for (node_id, record) in &state.records {
            let original = state.finished.get(node_id).unwrap();
            assert_eq!(record.uuid, original.uuid);
            assert_eq!(
                record.ingest.end_ns, original.settlement.at_ns,
                "count completion cannot retime the original terminal"
            );
            assert_eq!(record.output.response_text.as_deref(), Some("ab"));
            assert_eq!(record.ingest.tokens.output_sequence_length(), Some(2));
            assert_eq!(
                record.raw.is_some(),
                raw_enabled,
                "artifact raw toggle does not change ordinary data authority"
            );
        }
        assert!(worker.pending_trace_count() == 0);
    }));
    assert!(!outcome.deadlocked);
}

#[test]
fn ordinary_two_node_http_advances_before_held_counts_with_raw_off() {
    drive_boundary(false, false);
}

#[test]
fn ordinary_two_node_http_advances_before_held_counts_with_raw_on() {
    drive_boundary(true, false);
}

#[test]
fn required_trial_counts_hold_successor_after_original_http_terminal_reservation() {
    drive_boundary(false, true);
}
