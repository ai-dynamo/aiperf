// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use crate::kernel::shutdown::ShutdownFailures;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;

use crate::runtime::execute::sidecars::PreparedNativeSidecarResources;
use std::cell::RefCell;
use std::ffi::OsString;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::*;

use crate::readiness::{ReadinessReport, ReadinessTransport};
use crate::runtime::application::DockerPreflightRuntimeFactory;
use crate::runtime::extensions::AIPerfRegistryFactory;
use crate::runtime::registry::{PreparedRunnerOperation, RunContext, TestPreparedRunTransaction};
use aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver as _;
use aiperf_core::rng::os_entropy::{EntropySource, OsEntropy};
use aiperf_workloads::graph::tools::{
    ContainerCreateSpec, ContainerId, ContainerLifecycleBounds, ContainerRuntime,
    EnvironmentRecipe, FramedCommandIo, ResolvedTraceEnvironment, ToolExecutionBackend,
    ToolSandboxError, WorkspaceSpec,
};
use uuid::Uuid;
use {
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeWorkloadPlan, aiperf_workloads::plan::CanonicalSidecarPlan,
    aiperf_workloads::plan::GraphDatasetPlan,
};

#[test]
fn shutdown_context_preserves_primary_and_distinct_typed_secondary_obligations() {
    #[derive(Debug, thiserror::Error)]
    #[error("primary fixture")]
    struct Primary;
    #[derive(Debug, thiserror::Error)]
    #[error("redacted report failure")]
    struct ReportFailure;
    #[derive(Debug, thiserror::Error)]
    #[error("executor fixture")]
    struct ExecutorFailure;

    let result = finish_with_shutdown::<()>(
        Err(Primary.into()),
        Err(ReportFailure.into()),
        "report seal",
    );
    let error = finish_with_shutdown(result, Err(ExecutorFailure.into()), "executor").unwrap_err();
    assert!(error.downcast_ref::<Primary>().is_some());
    let context = error.downcast_ref::<ShutdownFailures>().unwrap();
    assert_eq!(context.failures.len(), 2);
    assert_eq!(context.failures[0].stage, "report seal");
    assert!(
        context.failures[0]
            .error
            .downcast_ref::<ReportFailure>()
            .is_some()
    );
    assert_eq!(context.failures[1].stage, "executor");
    assert!(
        context.failures[1]
            .error
            .downcast_ref::<ExecutorFailure>()
            .is_some()
    );
    assert_eq!(
        format!("{error:#}"),
        "executor also failed during shutdown: executor fixture: report seal also failed during shutdown: redacted report failure: primary fixture"
    );
    assert!(!format!("{context:?}").contains("redacted report failure"));
    assert!(error.downcast::<Primary>().is_ok());
}

#[test]
fn shutdown_only_error_keeps_its_type_and_success_remains_unchanged() {
    #[derive(Debug, thiserror::Error)]
    #[error("shutdown fixture")]
    struct Shutdown;
    let error = finish_with_shutdown(Ok(7), Err(Shutdown.into()), "backend").unwrap_err();
    assert!(error.downcast_ref::<Shutdown>().is_some());
    assert!(error.downcast_ref::<ShutdownFailures>().is_none());
    assert_eq!(
        format!("{error:#}"),
        "shutting down backend: shutdown fixture"
    );
    assert_eq!(finish_with_shutdown(Ok(7), Ok(()), "backend").unwrap(), 7);
}

fn native_outcome_for_cleanup(
    was_cancelled: bool,
    has_deferred_failure: bool,
) -> NativeExecutionOutcome {
    use aiperf_core::model::metrics::report::{NativeReportInput, NativeReporter, Reporter as _};

    let mut outcome = RunOutcome::default();
    outcome.summary.was_cancelled = was_cancelled;
    let report = NativeReporter.report(NativeReportInput {
        metrics: &AccumulatorSummary::default(),
        outcome: &outcome,
    });
    NativeExecutionOutcome {
        report,
        deferred_execution_failure: has_deferred_failure.then(|| {
            crate::kernel::prepared_run::DeferredExecutionFailure {
                message: "deferred execution failure".into(),
            }
        }),
        graph_sessions_started: None,
        recorded_replay_complete: None,
    }
}

#[test]
fn shard_sources_are_retained_only_for_outputs_publication_failure() {
    #[derive(Clone, Copy, Debug)]
    enum Terminal {
        MergeFailure,
        CancelledAfterPublication,
        OtherArtifactFailure,
        DeferredFailure,
    }

    for terminal in [
        Terminal::MergeFailure,
        Terminal::CancelledAfterPublication,
        Terminal::OtherArtifactFailure,
        Terminal::DeferredFailure,
    ] {
        let directory = tempfile::tempdir().unwrap();
        let mut owned = crate::capture::shard_artifacts::ShardArtifactDirectories::default();
        owned.reserve(directory.path(), 1).unwrap();
        let source =
            crate::capture::shard_artifacts::shard_dir(directory.path(), 0).join("outputs.json");
        let source_bytes: &[u8] = if matches!(terminal, Terminal::MergeFailure) {
            b"not valid outputs JSON\n"
        } else {
            b"{\"schema_version\":\"1.1\",\"data\":[],\"warmup\":[]}"
        };
        std::fs::write(&source, source_bytes).unwrap();
        let final_path = directory.path().join("outputs.json");
        std::fs::write(&final_path, b"previous outputs").unwrap();
        let artifacts = aiperf_core::protocol::protocol_dto::ArtifactSpec {
            outputs_path: Some("outputs.json".into()),
            records_path: matches!(terminal, Terminal::OtherArtifactFailure)
                .then(|| "records.jsonl".into()),
            ..Default::default()
        };
        if matches!(terminal, Terminal::OtherArtifactFailure) {
            std::fs::write(source.with_file_name("records.jsonl"), b"not JSON\n").unwrap();
            std::fs::create_dir(directory.path().join("records.jsonl")).unwrap();
        }
        let result = match terminal {
            Terminal::MergeFailure
            | Terminal::CancelledAfterPublication
            | Terminal::OtherArtifactFailure => {
                crate::capture::shard_artifacts::concatenate_shard_artifacts(
                    directory.path(),
                    &artifacts,
                    1,
                    &owned,
                )
                .map(|()| {
                    native_outcome_for_cleanup(
                        matches!(terminal, Terminal::CancelledAfterPublication),
                        false,
                    )
                })
            }
            Terminal::DeferredFailure => Ok(native_outcome_for_cleanup(false, true)),
        };
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            finish_native_shard_cleanup(result, &mut owned)
        });
        assert_eq!(
            result.is_err(),
            matches!(
                terminal,
                Terminal::MergeFailure | Terminal::OtherArtifactFailure
            )
        );
        if matches!(terminal, Terminal::MergeFailure) {
            assert!(logs.contains("remove it before rerunning"), "{logs}");
            assert!(
                logs.contains(&source.parent().unwrap().display().to_string()),
                "{logs}"
            );
            assert_eq!(
                std::fs::read(&source).unwrap(),
                b"not valid outputs JSON\n",
                "the recovery source survives outputs publication failure"
            );
            assert_eq!(std::fs::read(&final_path).unwrap(), b"previous outputs");
        } else {
            assert!(
                !source.exists(),
                "non-publication outcome releases shard scratch for {terminal:?}"
            );
            if matches!(
                terminal,
                Terminal::CancelledAfterPublication | Terminal::OtherArtifactFailure
            ) {
                let published: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&final_path).unwrap()).unwrap();
                assert_eq!(published["schema_version"], "1.1");
            }
        }
    }
}

#[test]
fn graph_live_callbacks_preserve_observed_lifecycle_on_reliable_queue() {
    use aiperf_core::protocol::runner_v2::{
        PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseStateV2, RunEventV2,
    };
    use aiperf_workloads::timing::{
        PhaseCompletionReason, PhaseConfig, PhaseKind, PhaseLifecycle, PhaseProgress, PhaseStats,
    };

    for reason in [
        PhaseCompletionReason::Completed,
        PhaseCompletionReason::Failed,
        PhaseCompletionReason::Cancelled,
    ] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (events, receiver) = crate::kernel::event_writer::test_support::recording_handle();
        let publisher = crate::capture::execute::live_publisher::LivePublisherHandle::new(
            events,
            clock.clone(),
            None,
            std::time::Duration::from_secs(30),
            "graph-live".into(),
            Arc::new(crate::kernel::event_writer::Sequencer::new()),
            MetricsConfig::default(),
        );
        let (records, observer, _) =
            graph_live_callbacks(None, Some(publisher), None, None, clock.clone(), 0);
        assert!(records.is_some());
        assert!(receiver.is_empty(), "preparation alone publishes no phase");
        let mut terminal = Vec::new();
        for (index, (name, kind)) in [
            ("warmup", PhaseKind::Warmup),
            ("profiling", PhaseKind::Profiling),
        ]
        .into_iter()
        .enumerate()
        {
            let mut config =
                PhaseConfig::new(name, kind, aiperf_workloads::timing::StopConfig::default());
            config.phase_index = index;
            let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
            let progress = PhaseProgress::new(config.stop);
            clock.advance_to(clock.now_ns() + 10);
            lifecycle.start().unwrap();
            let stats = PhaseStats::snapshot(&config, &lifecycle, &progress);
            observer.on_phase_start(&config, stats.clone());
            for _ in 0..8 {
                observer.on_progress(stats.clone());
            }
            clock.advance_to(clock.now_ns() + 10);
            lifecycle.mark_sending_complete(false).unwrap();
            observer.on_sending_complete(PhaseStats::snapshot(&config, &lifecycle, &progress));
            if reason == PhaseCompletionReason::Cancelled {
                lifecycle.cancel();
            }
            clock.advance_to(clock.now_ns() + 10);
            lifecycle.mark_complete(reason).unwrap();
            let stats = PhaseStats::snapshot(&config, &lifecycle, &progress);
            observer.on_phase_complete(stats.clone(), None);
            observer.on_phase_complete(stats.clone(), None);
            terminal.push(stats);
        }
        observer.on_phases_complete(terminal.clone());
        let transitions: Vec<PhaseStateV2> = receiver
            .try_iter()
            .map(|event| {
                let RunEventV2::PhaseState(state) = event else {
                    panic!("non-lifecycle reliable event: {event:?}");
                };
                serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap()
            })
            .collect();
        assert_eq!(transitions.len(), 8, "duplicates never republish lifecycle");
        assert!(
            transitions
                .windows(2)
                .all(|pair| pair[0].sequence < pair[1].sequence)
        );
        let expected_reason = match reason {
            PhaseCompletionReason::Completed => PhaseCompletionReasonV2::Completed,
            PhaseCompletionReason::Failed => PhaseCompletionReasonV2::Failed,
            PhaseCompletionReason::Cancelled => PhaseCompletionReasonV2::Cancelled,
            _ => panic!("unexpected test case"),
        };
        for (index, phase) in transitions.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                phase.iter().map(|state| state.state).collect::<Vec<_>>(),
                [
                    PhaseLifecycleStateV2::Created,
                    PhaseLifecycleStateV2::Started,
                    PhaseLifecycleStateV2::SendingComplete,
                    PhaseLifecycleStateV2::Complete,
                ]
            );
            for (revision, state) in phase.iter().enumerate() {
                assert_eq!(state.phase_index as usize, index);
                assert_eq!(state.phase_name, terminal[index].phase_id);
                assert_eq!(
                    state.phase_kind,
                    if index == 0 {
                        PhaseKindV2::Warmup
                    } else {
                        PhaseKindV2::Profiling
                    }
                );
                assert_eq!(state.revision, revision as u64);
                assert_eq!(
                    state.completion_reason,
                    (revision == 3).then_some(expected_reason)
                );
            }
            assert_eq!(terminal[index].completion_reason, Some(reason));
        }
    }
}

#[test]
fn graph_live_snapshots_share_clock_domain_and_preserve_relative_telemetry() {
    use crate::kernel::event_writer::{CoalescedEvent, Sequencer, test_support};
    use aiperf_core::clock::UtcMonotonicAnchor;
    use aiperf_core::protocol::runner_v2::{
        LiveMetricsV2, MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2, RunEventV2,
        SnapshotScopeV2,
    };
    use aiperf_workloads::timing::{
        PhaseConfig, PhaseKind, PhaseLifecycle, PhaseProgress, PhaseStats,
    };

    #[derive(Default)]
    struct Sink {
        records: RefCell<Vec<Uuid>>,
        observations: RefCell<Vec<(i64, i64)>>,
    }
    impl crate::capture::live_streaming::LiveResultsSink for Sink {
        fn emit_record(&self, record: &CapturedRecord) {
            self.records.borrow_mut().push(record.uuid);
        }
        fn emit_phase(&self, _: &PhaseStats, observed_at_ns: i64, origin_ns: i64) {
            self.observations
                .borrow_mut()
                .push((observed_at_ns, origin_ns));
        }
    }
    const ORIGIN: i64 = 900_000_000;
    const FIRST: i64 = 1_000_000_000;
    const NEXT: i64 = 1_250_000_000;
    const UTC: i64 = 1_700_000_000_000_000_000;
    for anchored in [false, true] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(FIRST);
        let anchor = anchored.then(|| UtcMonotonicAnchor::new(UTC, ORIGIN, 0).unwrap());
        let project = |now| if anchored { UTC + now - ORIGIN } else { now };
        let (events, receiver) = test_support::recording_handle();
        let publisher = crate::capture::execute::live_publisher::LivePublisherHandle::new(
            events.clone(),
            clock.clone(),
            anchor,
            std::time::Duration::from_millis(100),
            "graph-clock".into(),
            Arc::new(Sequencer::new()),
            MetricsConfig::default(),
        );
        let sink = Rc::new(Sink::default());
        let (callback, observer, _) = graph_live_callbacks(
            Some(sink.clone()),
            Some(publisher),
            None,
            None,
            clock.clone(),
            ORIGIN,
        );
        let mut config = PhaseConfig::new(
            "profiling",
            PhaseKind::Profiling,
            aiperf_workloads::timing::StopConfig::default(),
        );
        config.phase_index = 7;
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        let progress = PhaseProgress::new(config.stop);
        lifecycle.start().unwrap();
        observer.on_phase_start(
            &config,
            PhaseStats::snapshot(&config, &lifecycle, &progress),
        );
        let initial = test_support::drain_coalesced(&events);
        assert!(
            initial.iter().all(|event| !matches!(
                event,
                CoalescedEvent::MetricsSnapshot(_) | CoalescedEvent::LiveMetrics(_)
            )),
            "first observation only establishes cadence"
        );
        let states: Vec<PhaseStateV2> = receiver
            .try_iter()
            .map(|event| {
                let RunEventV2::PhaseState(state) = event else {
                    panic!("unexpected reliable event: {event:?}");
                };
                serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap()
            })
            .collect();
        assert_eq!(states.len(), 2);
        assert!(
            states
                .iter()
                .all(|state| state.observed_at_ns == project(FIRST))
        );

        clock.advance_to(NEXT);
        let record = CapturedRecord {
            uuid: Uuid::from_u128(17),
            x_correlation_id: "graph-clock-root".into(),
            output: CapturedModelOutput::from_parts("completed clock record", None),
            raw: None,
            ingest: RecordIngest {
                phase_index: Some(3),
                phase_name: Some("profiling".into()),
                phase_kind: Some("profiling".into()),
                dimensions: ModelEndpoint {
                    endpoint_url: None,
                    model: Some("fixture".into()),
                },
                last_content_ns: Some(NEXT),
                ..RecordIngest::minimal(FIRST, NEXT, aiperf_core::model::metrics::Phase::Profiling)
            },
        };
        callback.unwrap()(&record, Some(config.phase_index));
        assert_eq!(
            record.ingest.phase_index,
            Some(3),
            "authored artifact identity is unchanged"
        );
        observer.on_progress(PhaseStats::snapshot(&config, &lifecycle, &progress));
        // Inspect the real coalescing slots now: finish intentionally
        // discards pending live events, so a terminal is not this oracle.
        let mut snapshots: Vec<MetricsSnapshotV2> = Vec::new();
        let mut metrics: Vec<LiveMetricsV2> = Vec::new();
        let mut phase_progress: Vec<PhaseProgressV2> = Vec::new();
        for event in test_support::drain_coalesced(&events) {
            match event {
                CoalescedEvent::MetricsSnapshot(value) => snapshots
                    .push(serde_json::from_value(serde_json::to_value(value).unwrap()).unwrap()),
                CoalescedEvent::LiveMetrics(value) => metrics
                    .push(serde_json::from_value(serde_json::to_value(value).unwrap()).unwrap()),
                CoalescedEvent::PhaseProgress(value) => phase_progress
                    .push(serde_json::from_value(serde_json::to_value(value).unwrap()).unwrap()),
                _ => {}
            }
        }
        assert_eq!(snapshots.len(), 2);
        assert_eq!(metrics.len(), 2);
        for scope in [
            SnapshotScopeV2::Run,
            SnapshotScopeV2::Phase {
                phase_index: 7,
                phase_name: "profiling".into(),
            },
        ] {
            let snapshots: Vec<_> = snapshots
                .iter()
                .filter(|event| event.scope == scope)
                .collect();
            let metrics: Vec<_> = metrics
                .iter()
                .filter(|event| event.scope == scope)
                .collect();
            assert_eq!(snapshots.len(), 1);
            assert_eq!(metrics.len(), 1);
            assert_eq!(snapshots[0].observed_at_ns, project(NEXT));
            assert_eq!(metrics[0].observed_at_ns, project(NEXT));
            assert_eq!(snapshots[0].observed_at_ns, metrics[0].observed_at_ns);
            assert_eq!(snapshots[0].benchmark_id, "graph-clock");
            assert_eq!(metrics[0].benchmark_id, "graph-clock");
            assert_eq!(snapshots[0].revision, metrics[0].revision);
            assert_eq!(snapshots[0].revision, 0);
        }
        assert_eq!(phase_progress.len(), 1);
        assert_eq!(phase_progress[0].phase_index, 7);
        assert_eq!(phase_progress[0].stats.success_records, 1);
        assert_eq!(phase_progress[0].stats.error_records, 0);
        assert_eq!(phase_progress[0].observed_at_ns, project(NEXT));
        assert_eq!(phase_progress[0].stats.start_ns, Some(project(FIRST)));
        assert_eq!(*sink.records.borrow(), vec![record.uuid]);
        assert_eq!(
            *sink.observations.borrow(),
            vec![(FIRST - ORIGIN, ORIGIN), (NEXT - ORIGIN, ORIGIN)]
        );
        assert!(test_support::drain_coalesced(&events).is_empty());
    }
}

#[test]
fn graph_live_callbacks_keep_telemetry_and_real_record_forwarding() {
    use aiperf_workloads::timing::{
        PhaseConfig, PhaseKind, PhaseLifecycle, PhaseProgress, PhaseStats,
    };

    #[derive(Default)]
    struct Sink {
        records: RefCell<Vec<Uuid>>,
        phases: RefCell<Vec<(PhaseStats, i64, i64)>>,
    }
    impl crate::capture::live_streaming::LiveResultsSink for Sink {
        fn emit_record(&self, record: &CapturedRecord) {
            self.records.borrow_mut().push(record.uuid);
        }
        fn emit_phase(&self, stats: &PhaseStats, observed_at_ns: i64, origin_ns: i64) {
            self.phases
                .borrow_mut()
                .push((stats.clone(), observed_at_ns, origin_ns));
        }
    }
    for telemetry in [false, true] {
        for protocol in [false, true] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            clock.advance_to(20);
            let sink = Rc::new(Sink::default());
            let (events, receiver) = crate::kernel::event_writer::test_support::recording_handle();
            let publisher = protocol.then(|| {
                crate::capture::execute::live_publisher::LivePublisherHandle::new(
                    events,
                    clock.clone(),
                    None,
                    std::time::Duration::from_secs(30),
                    "graph-live".into(),
                    Arc::new(crate::kernel::event_writer::Sequencer::new()),
                    MetricsConfig::default(),
                )
            });
            let live_sink: Option<Rc<dyn crate::capture::live_streaming::LiveResultsSink>> =
                telemetry.then(|| {
                    sink.clone() as Rc<dyn crate::capture::live_streaming::LiveResultsSink>
                });
            let (callback, observer, _) =
                graph_live_callbacks(live_sink, publisher, None, None, clock.clone(), 10);
            assert_eq!(callback.is_some(), telemetry || protocol);
            assert!(
                !observer.wants_live_counters(),
                "no worker heartbeat ownership added"
            );
            let record = CapturedRecord {
                uuid: Uuid::from_u128(7),
                x_correlation_id: "graph-root".into(),
                output: CapturedModelOutput::from_parts("real record", None),
                raw: None,
                ingest: RecordIngest {
                    phase_index: Some(0),
                    dimensions: ModelEndpoint {
                        endpoint_url: None,
                        model: Some("fixture".into()),
                    },
                    last_content_ns: Some(20),
                    ..RecordIngest::minimal(10, 20, aiperf_core::model::metrics::Phase::Profiling)
                },
            };
            if let Some(callback) = callback {
                callback(&record, None);
            }
            let config = PhaseConfig::new(
                "profiling",
                PhaseKind::Profiling,
                aiperf_workloads::timing::StopConfig::default(),
            );
            let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
            lifecycle.start().unwrap();
            let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
            observer.on_phase_start(&config, stats.clone());
            assert_eq!(
                *sink.records.borrow(),
                if telemetry { vec![record.uuid] } else { vec![] }
            );
            assert_eq!(
                *sink.phases.borrow(),
                if telemetry {
                    vec![(stats, 10, 10)]
                } else {
                    vec![]
                }
            );
            assert_eq!(receiver.len(), if protocol { 2 } else { 0 });
        }
    }
}

fn graph_partial_fixture() -> crate::graph::phase_runtime::phase_ownership::GraphPhaseRunFailure {
    crate::graph::phase_runtime::phase_ownership::GraphPhaseRunFailure {
        source: anyhow!("second node materialization refused"),
        phase_index: 1,
        partial: Box::new(crate::graph::phase_runtime::GraphPhaseRunOutput {
            allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)
                .unwrap(),
            captured: Vec::new(),
            record_trace_ids: BTreeMap::new(),
            phases: Vec::new(),
            workload: Default::default(),
            measured: Default::default(),
            branch_stats: None,
            supplement: aiperf_workloads::graph::supplement::GraphPhaseSupplement::new(),
            selected_outputs: Vec::new(),
        }),
    }
}

#[test]
fn graph_partial_is_local_ordinary_only_and_never_relabels_other_errors() {
    for worker in [false, true] {
        for ordinary in [false, true] {
            let (result, failure) = take_local_graph_partial(
                Err(anyhow::Error::new(graph_partial_fixture())),
                worker,
                ordinary,
            );
            assert_eq!(result.is_ok(), !worker && ordinary);
            assert_eq!(failure.is_some(), !worker && ordinary);
            if let Some(failure) = failure {
                assert_eq!(failure.phase_index, 1);
                assert!(
                    failure
                        .cause
                        .message
                        .contains("second node materialization refused")
                );
            }
        }
    }
    let (result, failure) =
        take_local_graph_partial(Err(anyhow!("preparation refused")), false, true);
    assert_eq!(result.err().unwrap().to_string(), "preparation refused");
    assert!(failure.is_none());
    let failure =
        crate::kernel::prepared_run::DeferredExecutionFailure::new(&anyhow!("execution refused"));
    let message = format!(
        "{:#}",
        failure.with_secondary(anyhow!("raw export blocked"))
    );
    assert!(message.starts_with("execution refused"));
    assert!(message.contains("raw export blocked"));
}

#[test]
fn graph_partial_record_lane_and_retain_writers_preserve_identical_single_a() {
    let root = tempfile::tempdir().unwrap();
    let config = MetricsConfig::default();
    let record = CapturedRecord {
        uuid: uuid::Uuid::from_u128(1),
        x_correlation_id: "root:a".into(),
        output: aiperf_core::model::metrics::captured::CapturedModelOutput::from_parts(
            "completed A",
            None,
        ),
        raw: Some(CapturedHttpExchange {
            request_payload: bytes::Bytes::from_static(b"{\"model\":\"a\"}"),
            record: aiperf_core::model::exchange::measure::RequestRecord {
                status: Some(200),
                start_ns: 10,
                end_ns: Some(20),
                responses: vec![aiperf_core::model::exchange::measure::Response::Text(
                    aiperf_core::model::exchange::measure::TextResponse {
                        perf_ns: 20,
                        text: "{\"text\":\"completed A\"}".into(),
                        body: bytes::Bytes::from_static(b"{\"text\":\"completed A\"}"),
                        content_type: Some("application/json".into()),
                    },
                )],
                ..Default::default()
            },
        }),
        ingest: RecordIngest {
            last_content_ns: Some(20),
            ..RecordIngest::minimal(10, 20, MetricsPhase::Profiling)
        },
    };
    assert_eq!(
        aiperf_core::model::metrics::outcome::Outcome::of_record(&record.ingest),
        aiperf_core::model::metrics::outcome::Outcome::Complete,
    );
    let mut accumulator = MetricsAccumulator::with_config(config.clone());
    accumulator.process_record(&record.ingest);
    let latency = accumulator
        .summarize()
        .finite_value(MetricTagId::RequestLatency)
        .expect("completed non-token response has latency");
    assert!(latency.is_finite() && latency > 0.0);
    let batch = root.path().join("batch.jsonl");
    let batch_raw = root.path().join("batch-raw.jsonl");
    write_records_jsonl(
        &batch,
        std::slice::from_ref(&record),
        &config,
        false,
        &OutputsWallClock::Virtual,
    )
    .unwrap();
    write_raw_records_jsonl(
        &batch_raw,
        std::slice::from_ref(&record),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &OutputsWallClock::Virtual,
    )
    .unwrap();
    let stream = root.path().join("stream.jsonl");
    let stream_raw = root.path().join("stream-raw.jsonl");
    let lane = RecordArtifactLane::new(
        Some(aiperf_results::records::RecordArtifact {
            path: stream.clone(),
            wall_clock: OutputsWallClock::Virtual,
        }),
        Some(aiperf_results::records::RecordArtifact {
            path: stream_raw.clone(),
            wall_clock: OutputsWallClock::Virtual,
        }),
        None,
        None,
        None,
        false,
        aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
    )
    .unwrap()
    .unwrap();
    lane.write(&record, &config).unwrap();
    lane.finish().unwrap();
    assert_eq!(
        std::fs::read(&batch).unwrap(),
        std::fs::read(&stream).unwrap()
    );
    assert_eq!(
        std::fs::read(&batch_raw).unwrap(),
        std::fs::read(&stream_raw).unwrap()
    );
    for path in [batch, batch_raw] {
        let text = std::fs::read_to_string(path).unwrap();
        assert_eq!(text.lines().count(), 1, "only completed A is exported");
        assert!(text.contains(&record.uuid.to_string()));
    }
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(stream_raw).unwrap()).unwrap();
    assert_eq!(raw["status"], 200);
}

#[test]
fn merge_terminal_replay_task_unions_fidelity_annotations() {
    let existing = CompletedReplayTask {
        fidelity_annotations: vec!["serialized_async".to_owned()],
        ..CompletedReplayTask::successful(1, "src", "profile", "env", 3)
    };
    let mut incoming = CompletedReplayTask {
        fidelity_annotations: vec!["unknown_think_time".to_owned()],
        ..CompletedReplayTask::partial(1, "src", "profile", "env", 2)
    };
    let merged = merge_terminal_replay_task(Some(&existing), incoming.clone(), 3).unwrap();
    // The verified successful instance wins the terminal facts; the
    // fidelity labels are the union of every observed instance.
    assert_eq!(merged.classification, ReplayTaskClassification::Successful);
    assert_eq!(
        merged.fidelity_annotations,
        vec![
            "serialized_async".to_owned(),
            "unknown_think_time".to_owned()
        ]
    );
    // Neither side keeps a label the other observed, and duplicates are
    // not repeated.
    incoming.fidelity_annotations = existing.fidelity_annotations.clone();
    let merged = merge_terminal_replay_task(Some(&existing), incoming, 3).unwrap();
    assert_eq!(
        merged.fidelity_annotations,
        vec!["serialized_async".to_owned()]
    );
}

#[test]
fn dynamic_rate_single_issuer_policy_includes_accuracy_excludes_steady_and_centralized() {
    // The policy inspects only dataset topology; it must not spawn the evaluator.
    struct NeverEvaluatorFactory;

    #[async_trait(?Send)]
    impl StaticAccuracyEvaluatorFactory for NeverEvaluatorFactory {
        async fn spawn(
            &self,
            _process: &StaticAccuracyEvaluatorProcessSpec,
        ) -> Result<Box<dyn AccuracyEvaluator>> {
            panic!("issuer policy must not spawn the evaluator")
        }
    }

    let accuracy =
        NativeDatasetPlan::StaticAccuracy(crate::phase::execute::plan::NativeStaticAccuracyPlan {
            benchmark: "policy-only".into(),
            tasks: None,
            n_shots: None,
            enable_cot: None,
            grader: None,
            system_prompt: None,
            verbose: false,
            process: crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec {
                python_executable: "/usr/bin/python".into(),
                worker_module: "not-spawned".into(),
                grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
                grader_pool_start: crate::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
            evaluator_factory: Arc::new(NeverEvaluatorFactory),
            prepared: None,
        });
    let phase = |extra: serde_json::Value| {
        let mut common = serde_json::json!({"name": "profiling", "exclude_from_results": false});
        common
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        PhaseSpec::Constant {
            common: serde_json::from_value(common).unwrap(),
            rate: 30.0,
            concurrency: None,
        }
    };
    let steady = phase(serde_json::json!({}));
    let ramp = phase(serde_json::json!({"rate_ramp": {"duration": 4.0}}));
    let series = phase(serde_json::json!({"rate_series": {"points": [
        {"time_s": 0.0, "qps": 1.0}, {"time_s": 4.0, "qps": 30.0}
    ]}}));
    {
        let dispatch = DispatchMode::Independent;
        assert!(!dynamic_rate_needs_single_issuer(
            &accuracy,
            std::slice::from_ref(&steady),
            dispatch
        ));
        for dynamic in [&ramp, &series] {
            assert!(dynamic_rate_needs_single_issuer(
                &accuracy,
                std::slice::from_ref(dynamic),
                dispatch
            ));
        }
    }
    for dynamic in [ramp, series] {
        assert!(!dynamic_rate_needs_single_issuer(
            &accuracy,
            &[dynamic],
            DispatchMode::Centralized
        ));
    }
}

#[test]
fn local_graph_dates_only_successful_content() {
    for mode in [
        aiperf_core::model::metrics::MetricsStorageMode::Exact,
        aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            storage_mode: mode,
            ..MetricsConfig::default()
        });
        let mut failed = RecordIngest::minimal(10, 900, MetricsPhase::Profiling);
        failed.errored = true;
        accumulator.process_record(&failed);
        let mut succeeded = RecordIngest::minimal(100, 300, MetricsPhase::Profiling);
        succeeded.last_content_ns = Some(200);
        accumulator.process_record(&succeeded);
        accumulator.process_record(&RecordIngest::minimal(0, 950, MetricsPhase::Warmup));

        let mut summary = ReportSummary {
            start_time: Some(10),
            end_time: Some(900),
            duration_s: Some(890.0 / 1_000_000_000.0),
            run_origin_utc_ns: Some(1_700_000_000_000_000_000),
            ..ReportSummary::default()
        };
        date_local_profiling_summary(&mut summary, &accumulator);
        assert_eq!(summary.start_time.zip(summary.end_time), Some((100, 200)));
        assert_eq!(summary.duration_s, Some(890.0 / 1_000_000_000.0));
        assert_eq!(summary.run_origin_utc_ns, Some(1_700_000_000_000_000_000));
    }
}

#[test]
fn local_profiling_dates_fall_back_to_all_records_if_every_request_failed() {
    let mut accumulator = MetricsAccumulator::default();
    let mut failed = RecordIngest::minimal(10, 900, MetricsPhase::Profiling);
    failed.errored = true;
    accumulator.process_record(&failed);
    let mut cancelled = RecordIngest::minimal(100, 300, MetricsPhase::Profiling);
    cancelled.canceled = true;
    accumulator.process_record(&cancelled);
    let mut summary = ReportSummary {
        start_time: Some(10),
        end_time: Some(900),
        duration_s: Some(890.0 / 1_000_000_000.0),
        ..ReportSummary::default()
    };
    date_local_profiling_summary(&mut summary, &accumulator);
    assert_eq!(summary.start_time.zip(summary.end_time), Some((10, 900)));
    assert_eq!(summary.duration_s, Some(890.0 / 1_000_000_000.0));
}

#[tokio::test(flavor = "current_thread")]
async fn telemetry_finalization_flushes_and_writes_before_shipping() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("telemetry.jsonl");
    let events = Rc::new(RefCell::new(Vec::new()));

    let finish_events = events.clone();
    let finish_path = path.clone();
    let finish = async move {
        finish_events.borrow_mut().push("finish");
        std::fs::write(&finish_path, "{\"live\":true}\n").unwrap();
    };
    let write_events = events.clone();
    let write_path = path.clone();
    let write = move || -> Result<&'static str> {
        write_events.borrow_mut().push("write");
        std::fs::write(&write_path, "{\"final\":true}\n")?;
        Ok("report")
    };
    let ship_events = events.clone();
    let ship_path = path.clone();
    let ship = async move {
        ship_events.borrow_mut().push("ship");
        ensure!(
            std::fs::read_to_string(&ship_path)? == "{\"final\":true}\n",
            "shipping observed telemetry before canonical finalization"
        );
        Ok(())
    };

    assert_eq!(
        finish_write_before_shipping(finish, write, ship)
            .await
            .unwrap(),
        "report"
    );
    assert_eq!(&*events.borrow(), &["finish", "write", "ship"]);
}

#[derive(Debug)]
struct FailingDockerPreflightRuntime {
    inspections: Arc<AtomicUsize>,
}

#[async_trait(?Send)]
impl ContainerRuntime for FailingDockerPreflightRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        self.inspections.fetch_add(1, Ordering::SeqCst);
        Err(ToolSandboxError::new("scripted Docker preflight failure"))
    }

    async fn create(&self, _spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        panic!("Docker preflight must fail before container creation")
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        panic!("Docker preflight must fail before container start")
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        _argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        panic!("Docker preflight must fail before container exec")
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        panic!("Docker preflight must fail before cleanup")
    }

    fn force_remove_on_drop(&self, _id: &ContainerId) {
        panic!("Docker preflight must fail before cleanup")
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        panic!("Docker preflight must fail before cleanup")
    }
}

#[derive(Debug)]
struct FailingDockerPreflightFactory {
    inspections: Arc<AtomicUsize>,
}

impl DockerPreflightRuntimeFactory for FailingDockerPreflightFactory {
    fn build(&self, _clock: Rc<dyn Clock>) -> Rc<dyn ContainerRuntime> {
        Rc::new(FailingDockerPreflightRuntime {
            inspections: self.inspections.clone(),
        })
    }
}

#[derive(Debug)]
struct CountingSidecarFactory(Arc<AtomicUsize>);

#[async_trait(?Send)]
impl NativeSidecarResourceFactory for CountingSidecarFactory {
    async fn prepare(
        &self,
        _run: &NativeWorkloadPlan,
        _clock: Rc<dyn Clock>,
        _real_clock_anchor: RealClockAnchor,
        _registry: &AIPerfRegistry,
    ) -> Result<PreparedNativeSidecarResources> {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("Docker preflight must precede sidecar preparation")
    }
}

#[derive(Debug)]
struct CountingTransportFactory(Arc<AtomicUsize>);

impl RequestExecutorFactory for CountingTransportFactory {
    fn build(&self, _config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("Docker preflight must precede endpoint transport construction")
    }
}

#[derive(Debug)]
struct NonemptyReadiness;

#[async_trait(?Send)]
impl PreparedOnlineReadiness for NonemptyReadiness {
    fn is_empty(&self) -> bool {
        false
    }

    fn target_count(&self) -> usize {
        1
    }

    async fn wait(
        &self,
        _clock: Rc<dyn Clock>,
        _transport: Rc<dyn ReadinessTransport>,
        _cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    ) -> Result<ReadinessReport> {
        panic!("Docker preflight must precede readiness")
    }
}

#[derive(Debug)]
struct CountingReadinessTransportFactory(Arc<AtomicUsize>);

impl ReadinessTransportFactory for CountingReadinessTransportFactory {
    fn build(&self, _clock: Rc<dyn Clock>) -> Rc<dyn ReadinessTransport> {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("Docker preflight must precede readiness transport construction")
    }
}

fn recorded_replay_input() -> Arc<aiperf_core::model::graph::input::GraphInputBundle> {
    recorded_replay_input_with_expected_calls(0)
}

fn recorded_replay_input_with_expected_calls(
    expected_llm_node_count: u64,
) -> Arc<aiperf_core::model::graph::input::GraphInputBundle> {
    recorded_replay_input_with_trace_id("trace-1", expected_llm_node_count)
}

fn recorded_replay_input_with_trace_id(
    trace_id: &str,
    expected_llm_node_count: u64,
) -> Arc<aiperf_core::model::graph::input::GraphInputBundle> {
    let plan = aiperf_core::model::graph::model::GraphTracePlan {
        graph: aiperf_core::model::graph::model::GraphRecord::default(),
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    };
    let mut program = aiperf_core::model::graph::model::GraphTraceProgram::static_graph(plan);
    program.driver = aiperf_core::model::graph::driver::TraceDriverSpec::recorded_replay();
    program.replay = Some(aiperf_core::model::graph::driver::ReplayTraceMetadata {
        manifest_ordinal: 0,
        identity: aiperf_core::model::graph::driver::ReplayTaskIdentity {
            adapter: "pinchbench".into(),
            family: "pinchbench".into(),
            task_id: "task-1".into(),
            primary_role: None,
        },
        source_digest: "source-digest".into(),
        normalization_target_digest: None,
        target_output_tokens: Vec::new(),
        expected_llm_node_count,
        expected_tool_node_count: 0,
        request_profile_identity: "profile-id".into(),
        comparability_annotations: BTreeMap::new(),
    });
    Arc::new(aiperf_core::model::graph::input::GraphInputBundle {
        programs: vec![program],
        segments: Arc::new(aiperf_core::segment_store::layered::LayeredSegmentStore::default()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 1,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    })
}

fn submitted_replay_terminal(
    trace_id: &str,
    call_count: usize,
) -> aiperf_workloads::graph::supplement::TraceTerminalSupplement {
    let mut terminal = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        format!("{trace_id}::trajectory"),
        trace_id.into(),
        0,
        "recorded_replay",
    )
    .with_completion(
        aiperf_workloads::graph::execution::TraceCompletion::completed_by_node_with(
            aiperf_workloads::graph::tools::OPENLAB_SUBMISSION_COMPLETION_EVIDENCE,
        ),
    );
    terminal.calls = (0..call_count)
        .map(|call_index| {
            aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
                trace_id, call_index,
            )
        })
        .collect();
    terminal
}

#[tokio::test(flavor = "current_thread")]
async fn direct_docker_preflight_failure_precedes_sidecars_readiness_and_transport() {
    let inspections = Arc::new(AtomicUsize::new(0));
    let sidecars = Arc::new(AtomicUsize::new(0));
    let readiness_transports = Arc::new(AtomicUsize::new(0));
    let endpoint_transports = Arc::new(AtomicUsize::new(0));
    let artifact_dir = tempfile::tempdir().expect("temporary artifact root");

    let plan = aiperf_core::model::graph::model::GraphTracePlan {
        graph: aiperf_core::model::graph::model::GraphRecord::default(),
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: "preflight-failure".into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    };
    let mut program = aiperf_core::model::graph::model::GraphTraceProgram::static_graph(plan);
    program.driver = aiperf_core::model::graph::driver::TraceDriverSpec::recorded_replay();
    program.environment = Some(
        ResolvedTraceEnvironment {
            kind: EnvironmentRecipe::PinchBench,
            backend: ToolExecutionBackend::Docker,
            image: "scripted-preflight-image".into(),
            platform: None,
            workspace: WorkspaceSpec {
                files: Vec::new(),
                workdir: "/workspace".into(),
                interpreter: vec!["bash".into(), "-lc".into()],
                mount_workspace: true,
                command_timeout_ns: 1_000_000_000,
            },
            lifecycle: ContainerLifecycleBounds::default(),
            user: None,
            environment: std::collections::BTreeMap::new(),
            resources: None,
            network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
        }
        .to_spec()
        .expect("resolved environment persists into graph"),
    );
    let input = Arc::new(aiperf_core::model::graph::input::GraphInputBundle {
        programs: vec![program],
        segments: Arc::new(aiperf_core::segment_store::layered::LayeredSegmentStore::default()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 1,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    });
    let request = direct_preflight_plan(input, artifact_dir.path());
    let registry = AIPerfRegistry::builtin().expect("builtin registry");
    let factories = crate::runtime::execution_factories::native_execution_factories();
    let sidecar_factory = CountingSidecarFactory(sidecars.clone());
    let readiness_factory = CountingReadinessTransportFactory(readiness_transports.clone());
    let docker_factory = FailingDockerPreflightFactory {
        inspections: inspections.clone(),
    };
    let mut transaction = TestPreparedRunTransaction::new();

    let error = prepare_and_execute_native(
        request,
        PreparedNativeExecution {
            clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            real_clock_anchor: RealClockAnchor::now(),
            transport_factory: Arc::new(CountingTransportFactory(endpoint_transports.clone())),
            graph_placement: factories.graph(),
            trace_driver: factories.trace_driver_handle(),
            endpoint_control_http: factories.endpoint_control_http_handle(),
            registry: &registry,
            sidecar_factory: &sidecar_factory,
            readiness: Some((Box::new(NonemptyReadiness), &readiness_factory)),
            cancellation: None,
            live_publisher: None,
            results_root: None,
            docker_preflight_runtime_factory: &docker_factory,
        },
        &mut transaction,
        ReportPairRunFacts::new(),
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .await
    .expect_err("Docker preflight must refuse direct replay startup");

    assert!(
        format!("{error:#}").contains("scripted Docker preflight failure"),
        "unexpected direct preflight error: {error:#}"
    );
    assert_eq!(inspections.load(Ordering::SeqCst), 1);
    assert_eq!(sidecars.load(Ordering::SeqCst), 0);
    assert_eq!(readiness_transports.load(Ordering::SeqCst), 0);
    assert_eq!(endpoint_transports.load(Ordering::SeqCst), 0);
}

/// Shared canonical-plan fixture; retain the existing owned plan fields here.
fn direct_preflight_plan(
    input: Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    artifact_dir: &std::path::Path,
) -> NativeWorkloadPlan {
    let sidecar_inputs =
        aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[])
            .expect("empty sidecar inputs prepare");
    NativeWorkloadPlan {
        benchmark_id: "direct-preflight".into(),
        random_seed: Some(1),
        planned_replay_traces: BTreeSet::new(),
        workers: 1,
        artifact_dir: artifact_dir.to_path_buf(),
        models: serde_json::from_value(serde_json::json!({
            "strategy": "round_robin",
            "items": [{"name": "fixture-model"}],
        }))
        .expect("models decode"),
        endpoint: aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            Arc::new(Vec::new()),
        ),
        dataset: NativeDatasetPlan::Graph(Box::new(GraphDatasetPlan {
            input,
            remote_provenance: None,
            random_seed: Some(1),
            default_output_tokens: 16,
            bind_default_output_tokens: false,
            allow_dataset_wrap: false,
            t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
            cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
            cache_bust_media_uuids: false,
            system_prompt: None,
            ignore_trace_delays: false,
            system_idle_gap_cap_seconds: None,
            trace_idle_gap_cap_seconds: None,
            replay_resume: false,
            playback_output: None,
            plan_fidelity_gate: false,
            catalog: None,
            lazy_recipe: None,
            loop_plan: None,
        })),
        tokenizer: aiperf_core::protocol::protocol_dto::TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        prepared_tokenizer: None,
        phases: vec![PhaseSpec::Concurrency {
            common: serde_json::from_value(serde_json::json!({
                "name": "profiling",
                "requests": 1,
                "exclude_from_results": false,
            }))
            .expect("phase common decodes"),
            concurrency: 1,
        }],
        authored_phase_indices: vec![Some(0)],
        metrics: MetricsSpec::default(),
        live_stats_interval: std::time::Duration::from_secs(30),
        artifacts: aiperf_core::protocol::protocol_dto::ArtifactSpec::default(),
        export: Default::default(),
        sidecars: CanonicalSidecarPlan::Prepared(Arc::new(sidecar_inputs)),
        user_files: Vec::new(),
        failure_policy: None,
        ignore_trace_delays: false,
        native: Default::default(),
        dispatch_mode: DispatchMode::Independent,
        virtual_worker_width: None,
        scenario: None,
        requested_workers: 1,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        live_sweeps: true,
    }
}

#[test]
fn mixed_origin_native_admission_precedes_artifacts_sidecars_and_checkpoint_writes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::mixed_origin_native_admission_precedes_artifacts_sidecars_and_checkpoint_writes"
        ),
        &[(
            crate::kernel::worker_group_origin::DISTRIBUTED_SHARED_ORIGIN_ENV,
            Some("1"),
        )],
    ) {
        return;
    }
    crate::kernel::worker_group_origin::capture_worker_group_shared_origin();

    let root = tempfile::tempdir().expect("temporary native admission root");
    let artifact_dir = root.path().join("must-not-be-created");
    let input = recorded_replay_input();
    let transport_config: crate::request::transport::dry_run::DryRunTransportConfigV2 =
        serde_json::from_value(serde_json::json!({})).expect("default dry-run config");
    let mixed_origin_request = |artifact_dir: &Path| {
        let mut request = direct_preflight_plan(input.clone(), artifact_dir);
        request.native.transport = Some(
            crate::request::transport::dry_run::dry_run_native_execution(&transport_config)
                .expect("virtual dry-run transport"),
        );
        if let NativeDatasetPlan::Graph(graph) = &mut request.dataset {
            graph.replay_resume = true;
        }
        request
    };
    let registry = AIPerfRegistry::builtin().expect("builtin registry");
    let factories = crate::runtime::execution_factories::native_execution_factories();
    let sidecars = Arc::new(AtomicUsize::new(0));
    let endpoint_transports = Arc::new(AtomicUsize::new(0));
    let sidecar_factory = CountingSidecarFactory(sidecars.clone());
    let docker_factory = FailingDockerPreflightFactory {
        inspections: Arc::new(AtomicUsize::new(0)),
    };
    let mut transaction = TestPreparedRunTransaction::new();
    let execute = |request, transaction: &mut TestPreparedRunTransaction| {
        execute_prepared_native_plan_uncommitted_with_runtime_factories(
            request,
            NativeExecutionDependencies {
                transport_factory: Arc::new(CountingTransportFactory(endpoint_transports.clone())),
                graph_placement: factories.graph(),
                trace_driver: factories.trace_driver_handle(),
                endpoint_control_http: factories.endpoint_control_http_handle(),
                registry: &registry,
                sidecar_factory: &sidecar_factory,
                docker_preflight_runtime_factory: &docker_factory,
                readiness: None,
                cancellation: None,
                live_publisher: None,
                results_root: None,
            },
            transaction,
            ReportPairRunFacts::new(),
            BTreeMap::new(),
        )
    };
    let error = execute(mixed_origin_request(&artifact_dir), &mut transaction)
        .expect_err("the captured real barrier and virtual clock must refuse native admission");
    assert!(error.to_string().contains("real-clock"), "{error:#}");
    assert!(error.to_string().contains("virtual clock"), "{error:#}");
    assert!(
        !artifact_dir.exists(),
        "native admission created the artifact directory before rejecting the mixed origin"
    );
    assert_eq!(sidecars.load(Ordering::SeqCst), 0);
    assert_eq!(endpoint_transports.load(Ordering::SeqCst), 0);

    std::fs::create_dir(&artifact_dir).expect("create existing resumed-run directory");
    let checkpoint = artifact_dir.join("replay-checkpoint.json");
    std::fs::write(&checkpoint, b"prior-checkpoint-must-survive")
        .expect("seed prior replay checkpoint");
    let error = execute(mixed_origin_request(&artifact_dir), &mut transaction)
        .expect_err("an existing resumed run must reject at the same admission boundary");
    assert!(error.to_string().contains("virtual clock"), "{error:#}");
    assert_eq!(
        std::fs::read(&checkpoint).expect("read preserved replay checkpoint"),
        b"prior-checkpoint-must-survive"
    );
    assert_eq!(
        std::fs::read_dir(&artifact_dir)
            .expect("list resumed-run directory")
            .count(),
        1,
        "mixed-origin refusal added a persistent artifact beside the checkpoint"
    );

    for workers in [1, 2] {
        let artifact_dir = root.path().join(format!("scheduled-workers-{workers}"));
        let mut request = mixed_origin_request(&artifact_dir);
        let dataset = Dataset::new(
            Vec::new(),
            Arc::new(
                aiperf_core::segment_store::layered::LayeredSegmentBuilder::new()
                    .freeze()
                    .expect("seal empty scheduled dataset"),
            ),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            aiperf_workloads::dataset::model::ConversationContextMode::default(),
        )
        .expect("empty scheduled dataset constructs");
        request.dataset = NativeDatasetPlan::PreparedLinear(
            aiperf_workloads::input::dataset_input::PreparedDatasetInput {
                dataset: Arc::new(dataset),
                resident_endpoint_binding: None,
                detected_input_format: None,
                random_seed: None,
                default_output_tokens: 1,
                skip_inputs_json: false,
                cache_bust_target: None,
                cache_bust_media_uuids: false,
                agentic_cache_bust_target: None,
                agentic_trees: Arc::default(),
                agentic_lanes: Arc::default(),
                warmup_handoff:
                    aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
                remote_provenance: None,
                end_conversation_on_truncation: false,
            },
        );
        request.workers = workers;
        request.requested_workers = workers;
        request.user_files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
            path: "must-not-exist.json".into(),
            format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
            content: "{\"mixed_origin\":true}".into(),
        }];
        let error = execute(request, &mut transaction).expect_err(
            "scheduled single- and multi-worker plans share mixed-origin native admission",
        );
        assert!(error.to_string().contains("virtual clock"), "{error:#}");
        assert!(
            !artifact_dir.exists(),
            "scheduled workers={workers} created artifacts before mixed-origin rejection"
        );
    }
    assert_eq!(sidecars.load(Ordering::SeqCst), 0);
    assert_eq!(endpoint_transports.load(Ordering::SeqCst), 0);
}

/// A resumed run restores its label; drawing a new one would orphan the
/// containers the persisted label already selects.
struct ResumeNeverMints;

impl EntropySource for ResumeNeverMints {
    type Error = std::convert::Infallible;

    fn fill(&mut self, _: &mut [u8]) -> std::result::Result<(), Self::Error> {
        panic!("a resumed recorded replay run must restore its label, not mint one")
    }
}

/// The OS CSPRNG, observed: it checks that the checkpoint does not exist yet
/// whenever it is asked, and keeps every buffer it supplied.
struct BeforeCheckpoint<'a> {
    checkpoint: &'a Path,
    supplied: Vec<Vec<u8>>,
}

impl EntropySource for BeforeCheckpoint<'_> {
    type Error = <OsEntropy as EntropySource>::Error;

    fn fill(&mut self, dest: &mut [u8]) -> std::result::Result<(), Self::Error> {
        assert!(
            !self.checkpoint.exists(),
            "the label is minted before its checkpoint exists"
        );
        OsEntropy.fill(dest)?;
        self.supplied.push(dest.to_vec());
        Ok(())
    }
}

/// An OS CSPRNG that cannot supply bytes.
struct UnavailableEntropy;

impl EntropySource for UnavailableEntropy {
    type Error = &'static str;

    fn fill(&mut self, _: &mut [u8]) -> std::result::Result<(), Self::Error> {
        Err("injected entropy failure")
    }
}

#[test]
fn new_recorded_replay_checkpoints_get_distinct_resume_stable_run_ids() {
    let first_dir = tempfile::tempdir().unwrap();
    let second_dir = tempfile::tempdir().unwrap();
    let first_path = first_dir.path().join("replay-checkpoint.json");
    let second_path = second_dir.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let prepare = |path: &Path| {
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap()
    };

    // Concurrent runs with identical inputs, as two runs reusing one authored
    // benchmark id with one manifest and seed are: only the OS incarnation
    // tells them apart, and it must.
    let first = prepare(&first_path);
    let second = prepare(&second_path);
    assert_ne!(
        first.run.label(),
        second.run.label(),
        "concurrent same-manifest runs need disjoint Docker cleanup labels"
    );
    assert_ne!(
        first.run.cache_namespace_digest(),
        second.run.cache_namespace_digest(),
        "different runs use different profiling cache markers"
    );

    // A restart restores the persisted label and namespace verbatim.
    let resumed = prepare_recorded_replay_checkpoint_with(
        &input,
        true,
        &first_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
        &mut ResumeNeverMints,
    )
    .unwrap()
    .unwrap();
    assert_eq!(resumed.run.label(), first.run.label());
    assert_eq!(
        resumed.run.cache_namespace_digest(),
        first.run.cache_namespace_digest()
    );
}

#[test]
fn recorded_replay_run_labels_never_collide_and_keep_their_shape() {
    let dir = tempfile::tempdir().unwrap();
    let input = recorded_replay_input();
    let runs = 64;
    let labels = (0..runs)
        .map(|run| {
            let checkpoint = prepare_recorded_replay_checkpoint(
                &input,
                false,
                &dir.path().join(format!("run-{run}.json")),
                RngRoot::new(Some(7)),
                "first_message_prefix",
            )
            .unwrap()
            .unwrap();
            let manifest_prefix: String = checkpoint
                .run
                .manifest_digest()
                .unwrap()
                .chars()
                .take(12)
                .collect();
            let label = checkpoint.run.label().to_owned();
            let fields: Vec<&str> = label.split(':').collect();
            assert_eq!(fields.len(), 3, "{label}");
            assert_eq!(fields[0], "recorded-agent-replay");
            assert_eq!(fields[1], manifest_prefix, "{label}");
            assert_eq!(fields[2].len(), 32, "{label}");
            assert!(
                fields[2]
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                "{label}"
            );
            label
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        labels.len(),
        runs,
        "identical new runs never share a cleanup label"
    );
}

/// Cleanup custody starts with the first effect: the label is minted before the
/// checkpoint that persists it exists, that checkpoint carries exactly the
/// minted label, and a restart restores it from disk.
#[test]
fn recorded_replay_run_label_is_minted_before_its_checkpoint_and_restored_verbatim() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let mut entropy = BeforeCheckpoint {
        checkpoint: &path,
        supplied: Vec::new(),
    };
    let checkpoint = prepare_recorded_replay_checkpoint_with(
        &input,
        false,
        &path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
        &mut entropy,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        entropy.supplied.len(),
        1,
        "a new run asks for entropy exactly once"
    );
    assert_eq!(entropy.supplied[0].len(), 16, "a 128-bit incarnation");
    let suffix: String = entropy.supplied[0]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert!(
        checkpoint.run.label().ends_with(&format!(":{suffix}")),
        "{}",
        checkpoint.run.label()
    );
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(persisted["run_id"], checkpoint.run.label());

    let restored = prepare_recorded_replay_checkpoint_with(
        &input,
        true,
        &path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
        &mut ResumeNeverMints,
    )
    .unwrap()
    .unwrap();
    assert_eq!(restored.run.label(), checkpoint.run.label());
    assert_eq!(
        restored.run.cache_namespace_digest(),
        checkpoint.run.cache_namespace_digest()
    );
}

/// An unavailable OS CSPRNG refuses the run before any effect: no checkpoint
/// is written, so no label exists for a sandbox to carry, and nothing weaker
/// is consulted in its place.
#[test]
fn recorded_replay_run_label_mint_failure_refuses_before_any_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let error = prepare_recorded_replay_checkpoint_with(
        &input,
        false,
        &path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
        &mut UnavailableEntropy,
    )
    .expect_err("an entropy failure refuses the run");
    let message = format!("{error:#}");
    assert!(
        message.contains("minting the recorded replay run label")
            && message.contains("injected entropy failure"),
        "{message}"
    );
    assert!(!path.exists(), "a refused run writes no checkpoint");
}

/// `--resume` without the interrupted run's checkpoint is refused by name: it
/// never falls through to a new run that mints a fresh label and cache
/// namespace, replays every trial, and writes a new checkpoint.
#[test]
fn recorded_replay_resume_without_a_checkpoint_refuses_instead_of_minting() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let error = prepare_recorded_replay_checkpoint_with(
        &input,
        true,
        &path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
        &mut ResumeNeverMints,
    )
    .expect_err("a resume with no checkpoint is refused");
    let message = format!("{error:#}");
    assert!(
        message.contains("recorded-agent resume has no replay checkpoint")
            && message.contains(&path.display().to_string()),
        "{message}"
    );
    assert!(
        !path.exists(),
        "a refused resume writes no fresh checkpoint"
    );
}

#[test]
fn unsafe_scenario_facts_override_complete_replay_comparability() {
    let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "manifest".into(),
        recording_digests: BTreeMap::new(),
        request_profile_digests: BTreeMap::new(),
        environment_digests: BTreeMap::new(),
        hardware_description: Some("unknown".into()),
        submission_valid: false,
        debug_overrides: vec!["unsafe_override".into(), "non_comparable".into()],
    };

    let (comparable, debug_overrides) =
        crate::kernel::distributed_hooks::recorded_replay_provenance_comparability(
            true,
            &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
                None,
                Some(&facts),
            ),
        );

    assert!(!comparable);
    assert_eq!(debug_overrides, facts.debug_overrides);
}

#[test]
fn unsafe_corpus_mismatch_writes_noncomparable_direct_replay_provenance() {
    let artifact_dir = tempfile::tempdir().expect("temporary artifact directory");
    let checkpoint_path = artifact_dir.path().join("replay-checkpoint.json");
    let provenance_path = artifact_dir.path().join("replay-provenance.json");
    let input = recorded_replay_input();
    let mut checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        false,
        &checkpoint_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
    )
    .expect("checkpoint preparation succeeds")
    .expect("recorded replay has a checkpoint");
    let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "canonical-manifest".into(),
        recording_digests: BTreeMap::from([(
            "pinchbench:task-1".into(),
            "unsafe-corpus-digest-mismatch".into(),
        )]),
        request_profile_digests: BTreeMap::new(),
        environment_digests: BTreeMap::new(),
        hardware_description: Some("unknown".into()),
        submission_valid: false,
        debug_overrides: vec!["unsafe_override".into(), "non_comparable".into()],
    };
    let trace = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        "trace-1::trajectory".into(),
        "trace-1".into(),
        0,
        "recorded_replay",
    );

    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[trace],
        &checkpoint_path,
        None,
        Some(provenance_path.clone()),
        Some(&facts),
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
            None,
            Some(&facts),
        ),
        "first_message_prefix",
    )
    .expect("complete unsafe replay writes provenance");

    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(provenance_path).expect("direct replay provenance exists"),
    )
    .expect("direct replay provenance is json");
    assert_eq!(provenance["comparable"], false);
    assert_eq!(
        provenance["debug_overrides"],
        serde_json::json!(["unsafe_override", "non_comparable"])
    );
    assert_eq!(
        provenance["recording_digests"]["pinchbench:task-1"],
        "unsafe-corpus-digest-mismatch"
    );
}

#[test]
fn recorded_replay_terminal_callback_maps_runtime_instance_to_authored_task() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    callback(
        &aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            "trace-1::instance-0::trajectory".into(),
            "trace-1::instance-0".into(),
            0,
            "recorded_replay",
        ),
    )
    .expect("runtime instance maps back to the authored replay task");

    assert_eq!(checkpoint.borrow().completed.len(), 1);
}

#[test]
fn recorded_replay_phase_instances_preserve_successful_checkpoint_and_finalization() {
    for (template_id, instance_id) in [
        ("trace-1", "trace-1"),
        ("phase-2::trace-1", "phase-2::trace-1"),
        ("trace-1", "trace-1::instance-0"),
        ("trace-1", "phase-0::trace-1::instance-0"),
        ("trace-1", "phase-2::trace-1::instance-0"),
        (
            "phase-7::trace-1::instance-9",
            "phase-2::phase-7::trace-1::instance-9::instance-0",
        ),
    ] {
        let output = tempfile::tempdir().unwrap();
        let checkpoint_path = output.path().join("replay-checkpoint.json");
        let input = recorded_replay_input_with_trace_id(template_id, 2);
        let checkpoint = Rc::new(RefCell::new(
            prepare_recorded_replay_checkpoint(
                &input,
                false,
                &checkpoint_path,
                RngRoot::new(Some(7)),
                "first_message_prefix",
            )
            .unwrap()
            .unwrap(),
        ));
        let callback =
            recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path.clone())
                .unwrap();
        let mut terminal = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            format!("{instance_id}::trajectory"),
            instance_id.into(),
            0,
            "recorded_replay",
        );
        terminal.completed = true;
        terminal.calls = (0..2)
            .map(|ordinal| {
                aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
                    instance_id,
                    ordinal,
                )
            })
            .collect();
        callback(&terminal).expect("runtime terminal resolves its original template task");
        assert_eq!(
            checkpoint
                .borrow()
                .completed
                .values()
                .next()
                .unwrap()
                .classification,
            ReplayTaskClassification::Successful,
            "callback classification for {instance_id}"
        );
        finalize_recorded_replay_checkpoint(
            &mut checkpoint.borrow_mut(),
            &input,
            &[terminal],
            &checkpoint_path,
            None,
            None,
            None,
            &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, None),
            "first_message_prefix",
        )
        .expect("finalization retains the phase-scoped terminal facts");
        let run = checkpoint.borrow().run.clone();
        let topology_facts = replay_topology_facts(&input, "first_message_prefix");
        let persisted = ReplayCheckpoint::read_for_resume(&checkpoint_path, &run, &topology_facts)
            .expect("successful task survives checkpoint persistence");
        let (task, completed) = persisted.completed.iter().next().unwrap();
        assert_eq!(completed.successful_call_count, 2, "{instance_id}");
        assert_eq!(
            completed.classification,
            ReplayTaskClassification::Successful,
            "{instance_id}"
        );
        assert!(persisted.should_skip(task, 0, "source-digest", "profile-id", 2));
    }
}

#[test]
fn recorded_replay_terminal_callback_keeps_repeated_runtime_partials_partial() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_expected_calls(5);
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    let mut first = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        "trace-1::instance-0::trajectory".into(),
        "trace-1::instance-0".into(),
        0,
        "recorded_replay",
    );
    first.completed = true;
    first.calls = vec![
        aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
            "trace-1::instance-0",
            0,
        ),
        aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
            "trace-1::instance-0",
            1,
        ),
    ];
    callback(&first).expect("first runtime instance updates the checkpoint");

    let mut second = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        "trace-1::instance-1::trajectory".into(),
        "trace-1::instance-1".into(),
        0,
        "recorded_replay",
    );
    second.completed = true;
    second.calls = vec![
        aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
            "trace-1::instance-1",
            0,
        ),
        aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
            "trace-1::instance-1",
            1,
        ),
        aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
            "trace-1::instance-1",
            2,
        ),
    ];
    callback(&second).expect("second runtime instance accumulates without promoting to success");

    let completed = checkpoint
        .borrow()
        .completed
        .values()
        .next()
        .cloned()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 3);
    assert_eq!(completed.classification, ReplayTaskClassification::Partial);
}

#[test]
fn recorded_replay_terminal_callback_labels_diverged_tool_evidence() {
    // An executed command whose live outcome diverged from
    // the recorded expectation must label the trial's fidelity
    // annotations at the terminal callback (the binding-evidence union in
    // `read_checkpoint_run_facts` then carries it to the run) — a
    // divergence is never concealed.
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input();
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    let mut trace = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        "trace-1::trajectory".into(),
        "trace-1".into(),
        0,
        "recorded_replay",
    );
    trace.completed = true;
    trace.tools = vec![
        aiperf_workloads::graph::supplement::TraceToolMeasurement::new(0.001, "docker:local")
            .with_call_index(0)
            .with_disposition(
                aiperf_core::model::graph::model::ToolDisposition::Execute,
                false,
                true,
            ),
    ];
    callback(&trace).expect("diverged tool evidence folds into the checkpoint");

    let completed = checkpoint
        .borrow()
        .completed
        .values()
        .next()
        .cloned()
        .expect("task checkpoint entry exists");
    assert!(
        completed
            .fidelity_annotations
            .iter()
            .any(|annotation| annotation == "diverged_tool"),
        "a diverged executed command labels the attempt: {:?}",
        completed.fidelity_annotations
    );
}

#[test]
fn recorded_replay_terminal_callback_accepts_registered_openlab_submission_prefix() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path.clone())
            .unwrap();

    callback(&submitted_replay_terminal("trace-1", 1))
        .expect("registered OpenLAB submission completes a strict replay prefix");

    let run = checkpoint.borrow().run.clone();
    let topology_facts = replay_topology_facts(&input, "first_message_prefix");
    let checkpoint = ReplayCheckpoint::read_for_resume(&checkpoint_path, &run, &topology_facts)
        .expect("submitted completion evidence persists in the checkpoint");
    let completed = checkpoint
        .completed
        .values()
        .next()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 1);
    assert_eq!(
        completed.classification,
        ReplayTaskClassification::Successful
    );
    assert_eq!(
        completed.terminal_reason,
        TraceTerminalReason::Submitted,
        "resume eligibility must be backed by persisted submission evidence"
    );
    let task = checkpoint
        .completed
        .keys()
        .next()
        .expect("task checkpoint identity exists");
    assert!(
        checkpoint.should_skip(task, 0, "source-digest", "profile-id", 2),
        "a verified submitted prefix must skip the completed task on resume"
    );
}

#[test]
fn recorded_replay_terminal_callback_rejects_overlong_openlab_submission() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    callback(&submitted_replay_terminal("trace-1", 3))
        .expect("overlong OpenLAB submission remains a terminal replay result");

    let completed = checkpoint
        .borrow()
        .completed
        .values()
        .next()
        .cloned()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 3);
    assert_eq!(completed.classification, ReplayTaskClassification::Partial);
}

#[test]
fn recorded_replay_terminal_callback_rejects_foreign_node_completion_at_exact_count() {
    for completion in [
        aiperf_workloads::graph::execution::TraceCompletion::completed_by_node(),
        aiperf_workloads::graph::execution::TraceCompletion::completed_by_node_with(
            aiperf_workloads::graph::execution::TraceCompletionEvidence::registered(
                "test/foreign-terminal-evidence/v1",
            ),
        ),
    ] {
        let output = tempfile::tempdir().unwrap();
        let checkpoint_path = output.path().join("replay-checkpoint.json");
        let input = recorded_replay_input_with_expected_calls(2);
        let checkpoint = Rc::new(RefCell::new(
            prepare_recorded_replay_checkpoint(
                &input,
                false,
                &checkpoint_path,
                RngRoot::new(Some(7)),
                "first_message_prefix",
            )
            .unwrap()
            .unwrap(),
        ));
        let callback =
            recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();
        let mut terminal = submitted_replay_terminal("trace-1", 2);
        terminal.completion = completion;

        callback(&terminal).expect("foreign node completion remains a terminal replay fact");

        let completed = checkpoint
            .borrow()
            .completed
            .values()
            .next()
            .cloned()
            .expect("task checkpoint entry exists");
        assert_eq!(completed.successful_call_count, 2);
        assert_eq!(completed.classification, ReplayTaskClassification::Partial);
    }
}

#[test]
fn recorded_replay_finalization_accepts_registered_openlab_submission_prefix() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let provenance_path = output.path().join("replay-provenance.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let mut checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        false,
        &checkpoint_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
    )
    .unwrap()
    .unwrap();
    let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "manifest".into(),
        recording_digests: BTreeMap::new(),
        request_profile_digests: BTreeMap::new(),
        environment_digests: BTreeMap::new(),
        hardware_description: None,
        submission_valid: true,
        debug_overrides: Vec::new(),
    };

    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[submitted_replay_terminal("trace-1", 1)],
        &checkpoint_path,
        None,
        Some(provenance_path.clone()),
        Some(&facts),
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
            None,
            Some(&facts),
        ),
        "first_message_prefix",
    )
    .expect("registered OpenLAB submission finalizes a strict replay prefix");

    let completed = checkpoint
        .completed
        .values()
        .next()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 1);
    assert_eq!(
        completed.classification,
        ReplayTaskClassification::Successful
    );
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(provenance_path).expect("direct replay provenance exists"),
    )
    .expect("direct replay provenance is json");
    assert_eq!(provenance["comparable"], true);
    let (distributed_comparable, _) =
        crate::kernel::distributed_hooks::recorded_replay_provenance_comparability(
            true,
            &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
                None,
                Some(&facts),
            ),
        );
    assert_eq!(
        provenance["comparable"].as_bool(),
        Some(distributed_comparable),
        "direct and distributed final artifact owners must share the comparability gate"
    );
}

#[test]
fn complete_replay_provenance_keeps_generic_timing_override_with_clean_corpus_facts() {
    use crate::kernel::distributed_hooks::ReplayScenarioOutcome;
    use aiperf_core::model::report::aggregate_output::ScenarioSubmission;
    for has_timing_override in [false, true] {
        let output = tempfile::tempdir().unwrap();
        let checkpoint_path = output.path().join("replay-checkpoint.json");
        let provenance_path = output.path().join("replay-provenance.json");
        let input = recorded_replay_input_with_expected_calls(2);
        let mut checkpoint = prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap();
        let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
            manifest_digest: "canonical-manifest".into(),
            recording_digests: BTreeMap::new(),
            request_profile_digests: BTreeMap::new(),
            environment_digests: BTreeMap::new(),
            hardware_description: None,
            submission_valid: true,
            debug_overrides: Vec::new(),
        };
        let mut generic = ScenarioSubmission {
            scenario: "recorded-agent-default".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        };
        if has_timing_override {
            for reason in ["unsafe_override", "non_comparable", "ignore_trace_delays"] {
                generic.invalidate(reason);
            }
        }
        let outcome = ReplayScenarioOutcome::from_admission(Some(&generic), Some(&facts));
        let complete = finalize_recorded_replay_checkpoint(
            &mut checkpoint,
            &input,
            &[submitted_replay_terminal("trace-1", 2)],
            &checkpoint_path,
            None,
            Some(provenance_path.clone()),
            Some(&facts),
            &outcome,
            "first_message_prefix",
        )
        .unwrap();
        assert!(
            complete,
            "this regression requires successful terminal evidence for every task"
        );
        let provenance: serde_json::Value =
            serde_json::from_slice(&std::fs::read(provenance_path).unwrap()).unwrap();
        assert_eq!(provenance["comparable"], !has_timing_override);
        assert_eq!(
            provenance["debug_overrides"],
            serde_json::to_value(&generic.submission_invalid_reasons).unwrap()
        );
        outcome.apply_to_submission(&mut generic);
        assert_eq!(provenance["comparable"], generic.submission_valid);
    }
}

#[test]
fn recorded_replay_finalization_rejects_overlong_openlab_submission() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let provenance_path = output.path().join("replay-provenance.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let mut checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        false,
        &checkpoint_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
    )
    .unwrap()
    .unwrap();
    let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "manifest".into(),
        recording_digests: BTreeMap::new(),
        request_profile_digests: BTreeMap::new(),
        environment_digests: BTreeMap::new(),
        hardware_description: None,
        submission_valid: true,
        debug_overrides: Vec::new(),
    };

    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[submitted_replay_terminal("trace-1", 3)],
        &checkpoint_path,
        None,
        Some(provenance_path.clone()),
        Some(&facts),
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
            None,
            Some(&facts),
        ),
        "first_message_prefix",
    )
    .expect("overlong OpenLAB submission finalizes as incomplete");

    let completed = checkpoint
        .completed
        .values()
        .next()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 3);
    assert_eq!(completed.classification, ReplayTaskClassification::Partial);
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(provenance_path).expect("direct replay provenance exists"),
    )
    .expect("direct replay provenance is json");
    assert_eq!(provenance["comparable"], false);
}

#[test]
fn recorded_replay_finalization_preserves_diverged_tool_evidence() {
    // Finalization re-inserts every task row; a genuinely divergent
    // live outcome must survive that rewrite into the persisted
    // checkpoint — the binding evidence's run-level union
    // (`read_checkpoint_run_facts`) reads exactly this field. A
    // divergence is never concealed.
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let mut checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        false,
        &checkpoint_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
    )
    .unwrap()
    .unwrap();

    let mut diverged_terminal = submitted_replay_terminal("trace-1", 1);
    diverged_terminal.tools = vec![
        aiperf_workloads::graph::supplement::TraceToolMeasurement::new(0.001, "docker:local")
            .with_call_index(0)
            .with_disposition(
                aiperf_core::model::graph::model::ToolDisposition::Execute,
                false,
                true,
            ),
    ];
    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[diverged_terminal],
        &checkpoint_path,
        None,
        None,
        None,
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, None),
        "first_message_prefix",
    )
    .expect("a diverged terminal finalizes");

    let completed = checkpoint
        .completed
        .values()
        .next()
        .expect("task checkpoint entry exists");
    assert_eq!(
        completed.classification,
        ReplayTaskClassification::Successful,
        "a prefix submission with a diverged tool still classifies"
    );
    assert!(
        completed
            .fidelity_annotations
            .iter()
            .any(|annotation| annotation == "diverged_tool"),
        "finalization keeps the divergence label: {:?}",
        completed.fidelity_annotations
    );

    // A later finalize over terminals without the diverged row (another
    // instance set) still cannot erase the label once it was folded in.
    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[submitted_replay_terminal("trace-1", 1)],
        &checkpoint_path,
        None,
        None,
        None,
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, None),
        "first_message_prefix",
    )
    .expect("the second finalization rewrites the task row");
    let completed = checkpoint
        .completed
        .values()
        .next()
        .expect("task checkpoint entry exists");
    assert!(
        completed
            .fidelity_annotations
            .iter()
            .any(|annotation| annotation == "diverged_tool"),
        "a label once true of the task stays true: {:?}",
        completed.fidelity_annotations
    );

    // The persisted checkpoint — what the binding-evidence union reads —
    // carries the label.
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint_path).expect("the checkpoint persists"))
            .expect("the checkpoint is json");
    let annotations = persisted["completed"]
        .as_array()
        .and_then(|entries| entries.first())
        .and_then(|entry| entry.get("completed"))
        .and_then(|completed| completed.get("fidelity_annotations"))
        .cloned()
        .expect("the persisted entry carries fidelity annotations");
    assert!(
        annotations
            .as_array()
            .expect("annotations are an array")
            .iter()
            .any(|annotation| annotation.as_str() == Some("diverged_tool")),
        "the persisted checkpoint labels the divergence: {annotations}"
    );
}

#[test]
fn recorded_replay_terminal_callback_keeps_any_completed_runtime_instance_successful() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_expected_calls(2);
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    for ordinal in 0..2 {
        let trace_id = format!("trace-1::instance-{ordinal}");
        let mut terminal = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            format!("{trace_id}::trajectory"),
            trace_id.clone(),
            0,
            "recorded_replay",
        );
        terminal.completed = true;
        terminal.calls = vec![
            aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(&trace_id, 0),
            aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(&trace_id, 1),
        ];
        callback(&terminal).expect("completed runtime instance updates the checkpoint");
    }

    let completed = checkpoint
        .borrow()
        .completed
        .values()
        .next()
        .cloned()
        .expect("task checkpoint entry exists");
    assert_eq!(completed.successful_call_count, 2);
    assert_eq!(
        completed.classification,
        ReplayTaskClassification::Successful
    );
}

#[test]
fn recorded_replay_terminal_callback_prefers_an_exact_authored_instance_suffix() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let input = recorded_replay_input_with_trace_id("trace-1::instance-0", 0);
    let checkpoint = Rc::new(RefCell::new(
        prepare_recorded_replay_checkpoint(
            &input,
            false,
            &checkpoint_path,
            RngRoot::new(Some(7)),
            "first_message_prefix",
        )
        .unwrap()
        .unwrap(),
    ));
    let callback =
        recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path).unwrap();

    callback(
        &aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            "trace-1::instance-0::trajectory".into(),
            "trace-1::instance-0".into(),
            0,
            "recorded_replay",
        ),
    )
    .expect("exact authored trace id must not be normalized away");

    assert_eq!(checkpoint.borrow().completed.len(), 1);
}

#[test]
fn recorded_replay_finalization_prefers_exact_authored_ids_over_instance_extraction() {
    let output = tempfile::tempdir().unwrap();
    let checkpoint_path = output.path().join("replay-checkpoint.json");
    let mut input = recorded_replay_input_with_expected_calls(2);
    let bundle = Arc::get_mut(&mut input).unwrap();
    let mut authored = bundle.programs[0].clone();
    authored.profiling.trace.id = "trace-1::instance-0".into();
    let replay = authored.replay.as_mut().unwrap();
    replay.manifest_ordinal = 1;
    replay.identity.task_id = "task-2".into();
    bundle.programs.push(authored);
    bundle.metadata.root_count = 2;
    let mut checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        false,
        &checkpoint_path,
        RngRoot::new(Some(7)),
        "first_message_prefix",
    )
    .unwrap()
    .unwrap();
    let mut terminal = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        "trace-1::instance-0::trajectory".into(),
        "trace-1::instance-0".into(),
        0,
        "recorded_replay",
    );
    terminal.completed = true;
    terminal.calls = (0..2)
        .map(|ordinal| {
            aiperf_workloads::graph::supplement::TraceCallMeasurement::completed(
                "trace-1::instance-0",
                ordinal,
            )
        })
        .collect();
    finalize_recorded_replay_checkpoint(
        &mut checkpoint,
        &input,
        &[terminal],
        &checkpoint_path,
        None,
        None,
        None,
        &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, None),
        "first_message_prefix",
    )
    .expect("authored instance-shaped ids finalize without assigning their calls twice");
    assert_eq!(checkpoint.completed.len(), 2);
    for (task, completed) in &checkpoint.completed {
        if task.task_id == "task-2" {
            assert_eq!(completed.successful_call_count, 2);
            assert_eq!(
                completed.classification,
                ReplayTaskClassification::Successful
            );
        } else {
            assert_eq!(task.task_id, "task-1");
            assert_eq!(completed.successful_call_count, 0);
            assert_ne!(
                completed.classification,
                ReplayTaskClassification::Successful
            );
        }
    }
}

#[test]
fn identity_worker_group_partition_is_not_multi_worker_group() {
    assert!(!spans_multiple_worker_groups(None));
    assert!(!spans_multiple_worker_groups(Some(
        ModuloWorkerGroupPartition::new(0, 1).expect("identity worker group partition"),
    )));
    assert!(spans_multiple_worker_groups(Some(
        ModuloWorkerGroupPartition::new(0, 2).expect("multi-worker-group partition"),
    )));
}

#[test]
fn user_files_write_exact_pre_rendered_utf8_after_artifact_creation() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "nested/run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "{\n  \"count\": 7\n}".into(),
    }];

    materialize_user_files(artifact_dir.path(), &files).unwrap();

    assert_eq!(
        std::fs::read(artifact_dir.path().join("nested/run.json")).unwrap(),
        b"{\n  \"count\": 7\n}"
    );
}

#[test]
fn user_files_reject_trailing_current_directory_without_creating_or_overwriting() {
    let existing = tempfile::tempdir().unwrap();
    let target = existing.path().join("nested");
    std::fs::write(&target, b"planted-target").unwrap();
    let absent = tempfile::tempdir().unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "nested/.".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Text,
        content: "must-not-write".into(),
    }];

    let existing_error = materialize_user_files(existing.path(), &files).unwrap_err();
    let absent_error = materialize_user_files(absent.path(), &files).unwrap_err();

    assert!(
        existing_error
            .to_string()
            .contains("lexical current-directory")
    );
    assert!(
        absent_error
            .to_string()
            .contains("lexical current-directory")
    );
    assert_eq!(std::fs::read(&target).unwrap(), b"planted-target");
    assert!(!absent.path().join("nested").exists());
}

#[cfg(unix)]
#[test]
fn user_files_reject_symlinked_parent_escape() {
    use std::os::unix::fs::symlink;

    let artifact_dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    symlink(outside.path(), artifact_dir.path().join("escape")).unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "escape/owned.txt".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Text,
        content: "must-not-write".into(),
    }];

    let error = materialize_user_files(artifact_dir.path(), &files)
        .unwrap_err()
        .to_string();

    assert!(error.contains("symlink"), "{error}");
    assert!(!outside.path().join("owned.txt").exists());
}

#[cfg(any(unix, windows))]
#[test]
fn user_files_pre_write_leaf_symlink_swap_cannot_touch_the_target() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_target = outside.path().join("owned.txt");
    std::fs::write(&outside_target, b"planted-target").unwrap();
    std::fs::write(artifact_dir.path().join("run.json"), b"original").unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "must-not-write".into(),
    }];

    let hook_target = outside_target.clone();
    USER_FILE_PRE_WRITE_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move |root, relative| {
            let target = root.join(relative);
            std::fs::remove_file(&target).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(&hook_target, &target).unwrap();
            #[cfg(windows)]
            std::os::windows::fs::symlink_file(&hook_target, &target).unwrap();
        }));
    });
    let error = materialize_user_files(artifact_dir.path(), &files)
        .unwrap_err()
        .to_string();

    assert!(error.contains("symlink"), "{error}");
    assert_eq!(std::fs::read(&outside_target).unwrap(), b"planted-target");
    assert!(
        std::fs::symlink_metadata(artifact_dir.path().join("run.json"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(any(unix, windows))]
#[test]
fn user_files_pre_write_parent_symlink_swap_cannot_escape() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::create_dir(artifact_dir.path().join("nested")).unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "nested/run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "inside-only".into(),
    }];

    let hook_outside = outside.path().to_path_buf();
    USER_FILE_PRE_WRITE_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move |root, _relative| {
            std::fs::rename(root.join("nested"), root.join("retained")).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(&hook_outside, root.join("nested")).unwrap();
            #[cfg(windows)]
            std::os::windows::fs::symlink_dir(&hook_outside, root.join("nested")).unwrap();
        }));
    });
    materialize_user_files(artifact_dir.path(), &files).unwrap();

    assert!(!outside.path().join("run.json").exists());
    assert_eq!(
        std::fs::read(artifact_dir.path().join("retained/run.json")).unwrap(),
        b"inside-only"
    );
}

#[test]
fn user_files_overwrite_regular_files_without_changing_their_permissions() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let target = artifact_dir.path().join("run.json");
    std::fs::write(&target, b"old contents that are longer").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "new".into(),
    }];

    materialize_user_files(artifact_dir.path(), &files).unwrap();

    assert_eq!(std::fs::read(&target).unwrap(), b"new");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn user_files_write_through_write_search_only_directories() {
    use std::os::unix::fs::PermissionsExt;

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(user_files_write_through_write_search_only_directories)
        ),
        &[],
    ) {
        return;
    }
    if unsafe { libc::geteuid() } == 0 {
        // SAFETY: this exact-filtered child runs only this test. Drop the group
        // before the user so the fixture exercises real non-root permission checks.
        assert_eq!(unsafe { libc::setgid(65_534) }, 0, "drop child gid");
        assert_eq!(unsafe { libc::setuid(65_534) }, 0, "drop child uid");
    }
    let fixture = tempfile::tempdir().unwrap();
    let artifact_dir = fixture.path().join("artifacts");
    let nested = artifact_dir.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::set_permissions(&artifact_dir, std::fs::Permissions::from_mode(0o333)).unwrap();
    std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o333)).unwrap();
    assert_eq!(
        std::fs::read_dir(&artifact_dir).unwrap_err().kind(),
        std::io::ErrorKind::PermissionDenied
    );
    assert_eq!(
        std::fs::read_dir(&nested).unwrap_err().kind(),
        std::io::ErrorKind::PermissionDenied
    );
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "nested/run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "search-only".into(),
    }];

    materialize_user_files(&artifact_dir, &files).unwrap();

    assert_eq!(
        std::fs::read(nested.join("run.json")).unwrap(),
        b"search-only"
    );
    std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::set_permissions(&artifact_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
}

#[cfg(windows)]
fn set_windows_acl(path: &std::path::Path, user: &str, permissions: &str) {
    let inherited = std::process::Command::new("icacls")
        .arg(path)
        .arg("/inheritance:r")
        .output()
        .expect("remove inherited ACL entries");
    assert!(
        inherited.status.success(),
        "icacls inheritance failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&inherited.stdout),
        String::from_utf8_lossy(&inherited.stderr)
    );
    let granted = std::process::Command::new("icacls")
        .arg(path)
        .arg("/grant:r")
        .arg(format!("{user}:{permissions}"))
        .output()
        .expect("set directory ACL");
    assert!(
        granted.status.success(),
        "icacls grant failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&granted.stdout),
        String::from_utf8_lossy(&granted.stderr)
    );
}

#[cfg(windows)]
#[test]
fn user_files_windows_write_only_root_and_nested_acls_allow_child_writes() {
    let identity = std::process::Command::new("whoami")
        .output()
        .expect("read Windows identity");
    assert!(identity.status.success(), "whoami failed");
    let user = String::from_utf8(identity.stdout)
        .expect("Windows identity is UTF-8")
        .trim()
        .to_owned();
    assert!(!user.is_empty(), "whoami returned an empty identity");
    let fixture = tempfile::tempdir().unwrap();
    let artifact_dir = fixture.path().join("artifacts");
    let nested = artifact_dir.join("nested");
    std::fs::create_dir_all(&nested).unwrap();

    // Traverse, read control, write/add file, append/add subdirectory, read and
    // write attributes, and synchronize: the rights an ordinary
    // `std::fs::write` requests of the target (its `GENERIC_WRITE` maps to
    // read-control plus the write and attribute-write rights) and a superset of
    // what AIPerf's own directory handles request. Deliberately no list/read-data,
    // delete, or delete-child right, so the created file and directories stay
    // unreadable through this ACE.
    // `(OI)(CI)` makes the write-only ACE inheritable, so the directories and
    // files created below inherit it and the new-file create must not request
    // a delete right the parent ACL does not grant.
    for directory in [&artifact_dir, &nested] {
        set_windows_acl(directory, &user, "(OI)(CI)(X,RC,WD,AD,WA,WEA,RA,S)");
        assert_eq!(
            std::fs::read_dir(directory).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
    }
    std::fs::write(nested.join("pathname-control"), b"control").unwrap();
    let files = vec![aiperf_core::model::report::run_export::UserFileSpecV2 {
        path: "nested/created/run.json".into(),
        format: aiperf_core::model::report::run_export::UserFileFormatV2::Json,
        content: "write-only-acl".into(),
    }];

    materialize_user_files(&artifact_dir, &files).unwrap();

    let created = nested.join("created");
    // The created file inherits the same write-only ACE: it is writable but not
    // readable, which is the compatibility claim this control exists to prove.
    assert_eq!(
        std::fs::read(created.join("run.json")).unwrap_err().kind(),
        std::io::ErrorKind::PermissionDenied,
        "the created file must inherit the write-only ACE, not a readable one"
    );
    set_windows_acl(&created, &user, "(F)");
    set_windows_acl(&nested, &user, "(F)");
    set_windows_acl(&artifact_dir, &user, "(F)");
    assert_eq!(
        std::fs::read(created.join("run.json")).unwrap(),
        b"write-only-acl"
    );
}

/// Driving a record slice through the [`RecordArtifactLane`]
/// (the graph fold-drop pass's per-record streaming writer) produces the same rows as
/// the batch `write_graph_artifacts` (which delegates to `write_records_jsonl` /
/// `write_raw_records_jsonl` / `write_records_csv` / `write_outputs_json`). Completion-
/// order streaming ⇒ the JSONL/raw row SET equals the batch row SET, the CSV data-row
/// SET matches (shared header), and the `outputs.json` `data` arrays are set-equal.
#[test]
fn graph_lane_matches_batch_write_graph_artifacts_row_set() {
    use aiperf_core::model::metrics::{Phase, RecordIngest, TokenCounts};
    use std::collections::BTreeSet;

    let config = MetricsConfig::default();

    // A representative graph slice: profiling successes with output text (out of
    // completion order), one profiling cancel (HTTP 499), and a warmup record that
    // `outputs.json` must exclude.
    let make = |session: u64, turn: u32, text: &str, phase: Phase, canceled: bool| {
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, phase);
        ingest.session_num = session;
        ingest.turn_index = turn;
        ingest.conversation_id = Some(format!("conversation-{session}"));
        ingest.canceled = canceled;
        if !canceled {
            ingest.first_token_ns = Some(6_000_000);
            ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
            ingest.tokens = TokenCounts {
                input: Some(8),
                output: Some(3),
                requested_output: Some(3),
                ..TokenCounts::default()
            };
        }
        CapturedRecord {
            uuid: Uuid::from_u128(u128::from(session) * 10 + u128::from(turn)),
            x_correlation_id: format!("session-{session}"),
            output: CapturedModelOutput::from_parts(text, None),
            raw: None,
            ingest,
        }
    };
    let records = vec![
        make(2, 1, "second answer", Phase::Profiling, false),
        make(1, 0, "first answer", Phase::Profiling, false),
        make(3, 0, "", Phase::Profiling, true),
        make(2, 0, "middle answer", Phase::Profiling, false),
        make(9, 0, "warmup answer", Phase::Warmup, false),
    ];

    // Lane path: one write per completed record then finish, writing into dir A.
    let lane_dir = tempfile::tempdir().unwrap();
    let lane = RecordArtifactLane::new(
        Some(aiperf_results::records::RecordArtifact {
            path: lane_dir.path().join("profile_export.jsonl"),
            wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
        }),
        Some(aiperf_results::records::RecordArtifact {
            path: lane_dir.path().join("profile_export_raw.jsonl"),
            wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
        }),
        Some(lane_dir.path().join("profile_export_records.csv")),
        None,
        Some(aiperf_results::records::OutputsArtifact {
            path: lane_dir.path().join("outputs.json"),
            wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
        }),
        false,
        Default::default(),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
    )
    .unwrap()
    .expect("lane requested four artifacts");
    for record in &records {
        lane.write(record, &config).unwrap();
    }
    lane.finish().unwrap();

    // Batch path: the exact writers `write_graph_artifacts` invokes, into dir B.
    let batch_dir = tempfile::tempdir().unwrap();
    write_records_jsonl(
        &batch_dir.path().join("profile_export.jsonl"),
        &records,
        &config,
        false,
        &aiperf_results::records::OutputsWallClock::Virtual,
    )
    .unwrap();
    write_raw_records_jsonl(
        &batch_dir.path().join("profile_export_raw.jsonl"),
        &records,
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &aiperf_results::records::OutputsWallClock::Virtual,
    )
    .unwrap();
    write_records_csv(
        &batch_dir.path().join("profile_export_records.csv"),
        &records,
        &config,
        false,
    )
    .unwrap();
    write_outputs_json(
        &batch_dir.path().join("outputs.json"),
        &records,
        &config,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();

    let line_set = |dir: &Path, name: &str| -> BTreeSet<String> {
        std::fs::read_to_string(dir.join(name))
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    };
    for name in ["profile_export.jsonl", "profile_export_raw.jsonl"] {
        assert_eq!(
            line_set(lane_dir.path(), name),
            line_set(batch_dir.path(), name),
            "lane vs batch JSONL row SET mismatch for {name}"
        );
    }
    // CSV: same header line, same data-row SET.
    assert_eq!(
        line_set(lane_dir.path(), "profile_export_records.csv"),
        line_set(batch_dir.path(), "profile_export_records.csv"),
        "lane vs batch CSV row SET mismatch"
    );
    // outputs.json: set-equal `data` arrays (sorted by session/turn).
    let outputs_data = |dir: &Path| -> serde_json::Value {
        let mut doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("outputs.json")).unwrap()).unwrap();
        let data = doc["data"].as_array_mut().unwrap();
        data.sort_by_key(|row| {
            (
                row["session_num"].as_u64().unwrap_or(0),
                row["turn_index"].as_u64().unwrap_or(0),
            )
        });
        doc
    };
    assert_eq!(
        outputs_data(lane_dir.path()),
        outputs_data(batch_dir.path()),
        "lane vs batch outputs.json data SET mismatch"
    );
}

#[tokio::test]
async fn full_pass_uses_its_own_centralized_phase_view() {
    let conversations = (0..17)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("session_{index:04}"),
                "turns": [{
                    "text": format!("prompt {index}"),
                    "output_length": 1, "timestamp": index * 1_000,
                }],
            })
        })
        .collect::<Vec<_>>();
    let mut load = aiperf_workloads::dataset::LoadConfig::new(
        aiperf_workloads::dataset::DatasetSource::Inline(serde_json::json!(conversations)),
    );
    load.sampling_strategy = Some("sequential".into());
    let dataset = aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &load,
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                "test-model",
                RngRoot::new(Some(1)),
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let input = aiperf_workloads::input::dataset_input::PreparedDatasetInput {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: Some(1),
        default_output_tokens: 4,
        skip_inputs_json: false,
        cache_bust_target: None,
        cache_bust_media_uuids: false,
        agentic_cache_bust_target: None,
        agentic_trees: Arc::new(Vec::new()),
        agentic_lanes: Arc::new(
            aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan::default(),
        ),
        warmup_handoff: aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
        end_conversation_on_truncation: false,
        remote_provenance: None,
    };
    let common = |name: &str, sessions: serde_json::Value| {
        serde_json::from_value(serde_json::json!({
            "name": name, "exclude_from_results": false, "sessions": sessions,
        }))
        .unwrap()
    };
    let fixed = PhaseSpec::FixedSchedule {
        common: common("warmup", serde_json::json!(1)),
        auto_offset: true,
        start_offset: None,
        end_offset: Some(5_000.0),
        concurrency: Some(1),
    };
    let profiling = PhaseSpec::Concurrency {
        common: common("profiling", serde_json::json!("all")),
        concurrency: 1,
    };
    let mut phases = vec![fixed, profiling];
    crate::runtime::execute::entrypoints::normalize_full_pass_targets(
        &input.full_view(),
        &mut phases,
        true,
    )
    .unwrap();
    assert_eq!(
        phases[1].common().sessions,
        Some(PhaseSessions::Count(17)),
        "a centralized full pass uses every root, not the one-root admission probe"
    );
    assert!(phases[1].common().sessions_from_dataset);

    let mut independent = vec![phases[1].clone()];
    crate::runtime::execute::entrypoints::normalize_full_pass_targets(
        &input.full_view(),
        &mut independent,
        false,
    )
    .unwrap();
    let first = crate::phase::sharded_scheduled::slice_phase_for_thread(
        &independent[0],
        0,
        2,
        DispatchMode::Independent,
    );
    let second = crate::phase::sharded_scheduled::slice_phase_for_thread(
        &independent[0],
        1,
        2,
        DispatchMode::Independent,
    );
    assert_eq!(first.common().sessions, Some(PhaseSessions::Count(9)));
    assert_eq!(second.common().sessions, Some(PhaseSessions::Count(8)));
}

#[tokio::test]
async fn controller_marker_facts_preserve_authored_sampleable_ids_only_when_enabled() {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    let mut input = aiperf_workloads::input::dataset_input::PreparedDatasetInput {
        dataset: Arc::new(sequential_dataset("test-model").await),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: Some(1),
        default_output_tokens: 4,
        skip_inputs_json: false,
        cache_bust_target: None,
        cache_bust_media_uuids: false,
        agentic_cache_bust_target: None,
        agentic_trees: Arc::new(Vec::new()),
        agentic_lanes: Arc::new(
            aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan::default(),
        ),
        warmup_handoff: aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
        remote_provenance: None,
        end_conversation_on_truncation: false,
    };
    for target in [
        None,
        Some(CacheBustTarget::None),
        Some(CacheBustTarget::SystemPrefix),
        Some(CacheBustTarget::WarmupIsolationFirstTurn),
    ] {
        input.cache_bust_target = target;
        let facts = crate::runtime::execute::entrypoints::scheduled_distributed_corpus_facts(
            &input,
            &[],
            "cache-probe",
            RngRoot::new(Some(1)),
            false,
        )
        .unwrap();
        assert_eq!(facts.sampleable_capacity, 17);
        if let Some(target) = target.filter(|target| *target != CacheBustTarget::None) {
            let markers = facts.cache_bust.unwrap();
            assert_eq!(markers.benchmark_id, "cache-probe");
            assert_eq!(markers.target, target);
            assert_eq!(
                markers.conversation_ids,
                (0..17)
                    .map(|index| format!("session_{index:04}"))
                    .collect::<Vec<_>>()
            );
        } else {
            assert!(facts.cache_bust.is_none());
        }
    }
    input.agentic_cache_bust_target = Some(CacheBustTarget::SystemPrefix);
    input.cache_bust_target = None;
    assert!(
        crate::runtime::execute::entrypoints::scheduled_distributed_corpus_facts(
            &input,
            &[],
            "cache-probe",
            RngRoot::new(Some(1)),
            false,
        )
        .unwrap()
        .cache_bust
        .is_none()
    );
}

/// A deterministically-ordered corpus, so the sampler exposes a closed-form
/// `at_position` and the source selects `DrawMode::Position`.
async fn sequential_dataset(model: &str) -> Dataset {
    // 17, not 16: with a 4-wide shard stride, a 16-conversation corpus
    // makes every phase's owned-position cycle land back on the same
    // four sessions regardless of whether the cursor continues or
    // restarts, so `Owned`, `Position`, and a hypothetically-fixed
    // `Position` all draw the identical sequence -- the equality below
    // would pass even if `Position` addressing were never selected. A
    // corpus size coprime with the stride breaks that coincidence.
    let conversations = (0..17)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("session_{index:04}"),
                "turns": [{"text": format!("prompt {index}"), "output_length": 1}],
            })
        })
        .collect::<Vec<_>>();
    let mut load = aiperf_workloads::dataset::LoadConfig::new(
        aiperf_workloads::dataset::DatasetSource::Inline(serde_json::json!(conversations)),
    );
    load.sampling_strategy = Some("sequential".into());
    aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &load,
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                model,
                RngRoot::new(Some(1)),
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

// ---------------------------------------------------------------------------
// The production execution clock consumes the anchor it created,
// after the overlapped readiness probe has been joined.
// ---------------------------------------------------------------------------

/// Sample the process-wide monotonic timeline through the production anchor
/// type.
///
/// The subject of these tests is `RealClockAnchor`, and its documented
/// `instant()` contract is exactly "two anchors are directly comparable on the
/// one process-wide monotonic timeline" (`aiperf_core::clock::real_clock`).
/// Sampling the bounds through the same seam keeps the assertion on that one
/// timeline instead of introducing a second wall-clock read.
fn monotonic_instant() -> Instant {
    aiperf_core::clock::RealClockAnchor::now().instant()
}

/// What one prepared overlapped run observed around `prepare_with_context`.
struct OverlappedRunPreparation {
    prepared: Box<dyn PreparedRunnerOperation>,
    before_prepare: Instant,
    after_prepare: Instant,
    probe_started: Instant,
    probe_finished: Instant,
    /// Keeps the run's artifact root alive for the duration of the test.
    _artifacts: tempfile::TempDir,
}

/// A readiness plan that occupies the overlapped probe thread for one
/// controlled delay and records exactly when it started and finished.
///
/// The delay is what makes the production ordering observable: if the
/// execution anchor were captured before preparation returned, it would land
/// inside this window and fail the driver deterministically.
#[derive(Debug)]
struct ControlledReadinessPlan {
    started: Arc<Mutex<Option<Instant>>>,
    finished: Arc<Mutex<Option<Instant>>>,
    delay_ns: i64,
}

#[async_trait::async_trait(?Send)]
impl crate::readiness::PreparedOnlineReadiness for ControlledReadinessPlan {
    fn is_empty(&self) -> bool {
        false
    }

    fn target_count(&self) -> usize {
        1
    }

    async fn wait(
        &self,
        clock: Rc<dyn Clock>,
        _transport: Rc<dyn crate::readiness::ReadinessTransport>,
        _cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    ) -> anyhow::Result<crate::readiness::ReadinessReport> {
        *self.started.lock().expect("probe start lock") = Some(monotonic_instant());
        clock.sleep(self.delay_ns).await;
        *self.finished.lock().expect("probe finish lock") = Some(monotonic_instant());
        Ok(crate::readiness::ReadinessReport::default())
    }
}

#[derive(Debug)]
struct ControlledReadinessPlanFactory {
    started: Arc<Mutex<Option<Instant>>>,
    finished: Arc<Mutex<Option<Instant>>>,
    delay_ns: i64,
}

impl crate::readiness::OnlineReadinessPlanFactory for ControlledReadinessPlanFactory {
    fn prepare(
        &self,
        _input: crate::readiness::ReadinessPlanInput<'_>,
    ) -> anyhow::Result<Box<dyn crate::readiness::PreparedOnlineReadiness>> {
        Ok(Box::new(ControlledReadinessPlan {
            started: self.started.clone(),
            finished: self.finished.clone(),
            delay_ns: self.delay_ns,
        }))
    }
}

/// The controlled plan never issues a request, so the transport is inert.
#[derive(Debug)]
struct InertReadinessTransport;

#[async_trait::async_trait(?Send)]
impl crate::readiness::ReadinessTransport for InertReadinessTransport {
    async fn execute(
        &self,
        _request: crate::readiness::ReadinessAttemptRequest,
    ) -> crate::readiness::ReadinessAttemptResponse {
        panic!("the controlled readiness plan never executes a request")
    }
}

#[derive(Debug)]
struct InertReadinessTransportFactory;

impl crate::readiness::ReadinessTransportFactory for InertReadinessTransportFactory {
    fn build(&self, _clock: Rc<dyn Clock>) -> Rc<dyn crate::readiness::ReadinessTransport> {
        Rc::new(InertReadinessTransport)
    }
}

/// Run the PRODUCTION prepare half of one HTTP run with an injected readiness
/// plan, and return the prepared operation plus the instants that bound it.
///
/// `prepare_with_context` runs the overlapped probe on a scoped worker thread
/// and joins it inside `std::thread::scope` before returning
/// (`ScheduledWorkloadFactoryV2::prepare_with_context`,
/// online_execution.rs:359-364): it calls `worker.join()` after
/// `lower_scheduled` and propagates the result before constructing the
/// prepared operation. `after_prepare` is therefore a conservative upper bound
/// on the probe's finish: it is captured on the caller immediately after the
/// join has completed.
fn prepare_overlapped_run(probe_delay: Duration) -> OverlappedRunPreparation {
    let registry = Arc::new(
        crate::runtime::extensions::BuiltinAIPerfRegistryFactory
            .build()
            .expect("builtin product registry"),
    );
    let artifacts = tempfile::tempdir().expect("temporary artifact root");
    let mut run = crate::runtime::registry::fixtures::endpoint_run_with_transport(
        // Nothing listens here, so the run is expected to fail at dispatch.
        // The clock announcement this driver observes happens before dispatch.
        serde_json::json!({"urls": ["http://127.0.0.1:1"]}),
        serde_json::json!({"type": "http"}),
    );
    run.artifact_dir = artifacts.path().to_path_buf();
    // The fixture model name would otherwise resolve a Hugging Face tokenizer
    // over the network; pin the builtin tokenizer so preparation stays offline
    // and deterministic.
    run.cfg.tokenizer = Some(
        serde_json::from_value(serde_json::json!({
            "name": "builtin",
            "revision": "builtin",
            "trust_remote_code": false,
            "apply_chat_template": false,
        }))
        .expect("builtin tokenizer policy decodes"),
    );

    let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
        &run,
        registry.endpoints(),
    )
    .expect("the fixture endpoint is a valid endpoint profile");

    let probe_started = Arc::new(Mutex::new(None));
    let probe_finished = Arc::new(Mutex::new(None));
    let native = crate::runtime::execution_factories::native_execution_factories();
    let factories = ExecutionFactories::new(
        native.http_handle(),
        native.graph_handle(),
        Arc::new(ControlledReadinessPlanFactory {
            started: probe_started.clone(),
            finished: probe_finished.clone(),
            delay_ns: i64::try_from(probe_delay.as_nanos()).expect("probe delay fits in i64"),
        }),
        Arc::new(InertReadinessTransportFactory),
        native.endpoint_control_http_handle(),
    );
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        registry.clone(),
        factories,
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        profiles,
    )
    .expect("run context");

    let selection = registry
        .validate_selection_for_run(&run)
        .expect("the fixture run selects a workload and transport");
    let before_prepare = monotonic_instant();
    let prepared = registry
        .prepare_with_context(&run, &context, selection)
        .expect("overlapped preparation succeeds");
    let after_prepare = monotonic_instant();

    let probe_started = probe_started
        .lock()
        .expect("probe start lock")
        .expect("preparation must run the overlapped readiness probe");
    let probe_finished = probe_finished
        .lock()
        .expect("probe finish lock")
        .expect("the overlapped readiness probe must finish before preparation returns");
    OverlappedRunPreparation {
        prepared,
        before_prepare,
        after_prepare,
        probe_started,
        probe_finished,
        _artifacts: artifacts,
    }
}

/// The production execution clock creates exactly one `RealClockAnchor`, that
/// exact anchor is the one `announce_runtime_configured` consumes (the value
/// behind `NativeResourcesConfigured.seconds`), and it is captured only after
/// `prepare_with_context` returned — hence after the overlapped readiness probe
/// was joined.
///
/// Thread locality is a real constraint, not an assumption: `RealClock::drive`
/// delegates to `drive_local` (`aiperf_core::clock`),
/// which runs the whole body on a current-thread `LocalSet` blocked on by the
/// caller. The creation site, the execution body, and the announcement therefore
/// all run on this test's OS thread, which is what makes the thread-local
/// capture a faithful observation. If that ever stops holding, `consumed()`
/// returns `None` here and this test fails instead of silently passing.
///
/// MUTATION CONTROL: move `let real_clock_anchor = RealClockAnchor::now();`
/// and its `record_created` call in
/// `execute_prepared_native_plan_uncommitted_with_runtime_factories`
/// (the `aiperf_engine` execute entrypoints) above the point
/// where preparation is invoked. The anchor would then be captured inside the
/// probe's controlled delay window, so `created >= after_prepare` fails
/// deterministically — `after_prepare` cannot precede a probe that preparation
/// joins before returning.
#[test]
fn production_execution_consumes_the_anchor_created_after_the_overlapped_probe_is_joined() {
    execution_anchor_capture::reset();
    let preparation = prepare_overlapped_run(Duration::from_millis(150));

    // The probe genuinely ran: the fake plan records both instants, and
    // `prepare_overlapped_run` fails if either is missing. This is ordering-only:
    // the probe uses a real clock, but no elapsed-time speed limit is asserted.
    assert!(
        preparation.probe_started <= preparation.probe_finished,
        "the probe must record a start before its finish"
    );
    // Preparation waited for it: the join happens inside its scoped thread block.
    assert!(
        preparation.after_prepare >= preparation.probe_finished,
        "prepare_with_context must return after the overlapped probe finishes: \
         after_prepare={:?}, probe_finished={:?}",
        preparation.after_prepare,
        preparation.probe_finished
    );

    assert_eq!(execution_anchor_capture::created_count(), 0);
    assert_eq!(execution_anchor_capture::consumed_count(), 0);
    let execution_thread = std::thread::current().id();
    let mut transaction = TestPreparedRunTransaction::new();
    // The fixture points at a closed port, so the run itself is expected to
    // fail at dispatch. The clock announcement under test happens before
    // dispatch, so the production ordering is still fully observed.
    let _ = preparation.prepared.execute(&mut transaction);
    assert_eq!(std::thread::current().id(), execution_thread);
    // Both exact-one assertions below read this OS thread's TLS. If either
    // production site migrates off the caller's LocalSet, its count is zero.

    let created = execution_anchor_capture::created()
        .expect("production execution must create its RealClockAnchor on this test thread");
    let consumed = execution_anchor_capture::consumed()
        .expect("announce_runtime_configured must consume the anchor on this test thread");

    assert_eq!(
        created, consumed,
        "the consumed anchor must be the exact anchor production execution created"
    );
    assert_execution_anchor_follows_prepare(created, preparation.after_prepare);
    assert_eq!(
        execution_anchor_capture::created_count(),
        1,
        "exactly one RealClockAnchor must be created per run"
    );
    assert_eq!(
        execution_anchor_capture::consumed_count(),
        1,
        "exactly one anchor must be consumed per run"
    );
}

fn assert_execution_anchor_follows_prepare(created: Instant, after_prepare: Instant) {
    assert!(
        created >= after_prepare,
        "execution anchor must follow preparation: created={created:?}, after_prepare={after_prepare:?}"
    );
}

/// Negative control for the exact assertion used by the production driver.
/// Sampling before production preparation models hoisting the creation site
/// above the probe. The joined probe's real-clock delay strictly separates the
/// instants without imposing a load-sensitive maximum execution time.
#[test]
#[should_panic(expected = "execution anchor must follow preparation")]
fn production_execution_anchor_order_rejects_a_pre_probe_creation() {
    let hoisted_anchor = RealClockAnchor::now();
    let preparation = prepare_overlapped_run(Duration::from_millis(150));
    assert_execution_anchor_follows_prepare(hoisted_anchor.instant(), preparation.after_prepare);
}

/// Direct ordering invariant behind the driver's `after_prepare` bound: the
/// readiness probe truly starts during preparation and preparation truly
/// returns only after the probe finished, so `after_prepare >= probe_finished`
/// is a sound conservative bound rather than a coincidence of the driver.
#[test]
fn overlapped_preparation_returns_only_after_the_probe_is_joined() {
    let preparation = prepare_overlapped_run(Duration::from_millis(150));
    assert!(
        preparation.before_prepare <= preparation.probe_started,
        "the readiness probe must start during preparation: before={:?}, \
         probe_started={:?}",
        preparation.before_prepare,
        preparation.probe_started
    );
    assert!(
        preparation.after_prepare >= preparation.probe_finished,
        "preparation must return after the probe is joined: probe_finished={:?}, \
         after_prepare={:?}",
        preparation.probe_finished,
        preparation.after_prepare
    );
}

/// A distributed graph worker group with no protocol-v2 live event
/// channel (a Kubernetes or SLURM worker group) must still report its phase
/// lifecycle and progress to the controller. A graph-arm live fan-out without
/// the worker-group observer would leave the controller short of full live
/// coverage, its progress-stall watchdog unarmed, and the run looking
/// `Initializing` for as long as it ran.
#[test]
fn graph_live_callbacks_report_worker_group_progress_without_a_live_event_channel() {
    use crate::kernel::distributed_hooks::{
        DistributedWorkerGroupLiveObservation, DistributedWorkerGroupLiveSink,
        DistributedWorkerGroupPhaseState,
    };
    use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
    use aiperf_workloads::timing::{
        PhaseConfig, PhaseKind, PhaseLifecycle, PhaseProgress, PhaseStats,
    };

    #[derive(Debug, Default)]
    struct RecordingSink {
        offers: Mutex<Vec<Vec<DistributedWorkerGroupPhaseState>>>,
        finishes: Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
    }
    impl DistributedWorkerGroupLiveSink for RecordingSink {
        fn offer(
            &self,
            _observed_at_ns: i64,
            phases: Vec<DistributedWorkerGroupPhaseState>,
            _records_folded: u64,
            heartbeat: &mut dyn FnMut() -> MetricsHeartbeat,
        ) {
            let _ = heartbeat();
            self.offers.lock().unwrap().push(phases);
        }
        fn finish(&self, observation: DistributedWorkerGroupLiveObservation) {
            self.finishes.lock().unwrap().push(observation);
        }
        fn offer_memory_inventory(
            &self,
            _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
        ) {
        }
    }

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let sink = Arc::new(RecordingSink::default());
    let worker_group_live =
        crate::capture::execute::worker_group_live::WorkerGroupLiveObserver::new(
            sink.clone(),
            crate::capture::execute::live_presentation::LiveTimeline::default(),
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
        );
    // No telemetry sink and no protocol-v2 publisher: exactly a cluster worker
    // group's graph arm.
    let (records, observer, _) = graph_live_callbacks(
        None,
        None,
        Some(worker_group_live.clone()),
        None,
        clock.clone(),
        0,
    );
    assert!(
        records.is_some(),
        "the worker-group observer must receive the graph arm's records"
    );
    let mut config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        aiperf_workloads::timing::StopConfig::default(),
    );
    config.phase_index = 0;
    let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
    let progress = PhaseProgress::new(config.stop);
    clock.advance_to(10);
    lifecycle.start().unwrap();
    observer.on_phase_start(
        &config,
        PhaseStats::snapshot(&config, &lifecycle, &progress),
    );
    let offers = sink.offers.lock().unwrap().clone();
    assert!(
        offers.iter().any(|phases| phases
            .iter()
            .any(|phase| phase.phase_index == 0 && phase.progress.is_some())),
        "a started graph phase must reach the worker-group live sink: {offers:?}"
    );
    worker_group_live.finish(20);
    assert_eq!(sink.finishes.lock().unwrap().len(), 1);
}

#[cfg(test)]
async fn timestamped_dag_input()
-> std::sync::Arc<aiperf_core::model::graph::input::GraphInputBundle> {
    let records = serde_json::json!([
        {"session_id":"early","turns":[{"messages":[{"role":"user","content":"e0"}],"timestamp":0,"max_tokens":4}]},
        {"session_id":"late","turns":[{"messages":[{"role":"user","content":"l0"}],"timestamp":1000,"max_tokens":4}]},
    ]);
    std::sync::Arc::new(
        aiperf_workloads::graph::input::compile_dag_jsonl_input(
            aiperf_workloads::dataset::graph_input_config::GraphInputConfig {
                load: aiperf_workloads::dataset::LoadConfig::new(
                    aiperf_workloads::dataset::DatasetSource::Inline(records),
                ),
                root_limit: None,
            },
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .expect("compile timestamped DAG"),
    )
}

#[cfg(test)]
fn mixed_fixed_phase_plan(
    input: std::sync::Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    artifact_dir: &std::path::Path,
) -> NativeWorkloadPlan {
    let mut plan = direct_preflight_plan(input, artifact_dir);
    plan.phases = vec![
        serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": "ordinary", "concurrency": 1,
            "exclude_from_results": false, "seamless": false,
        }))
        .expect("ordinary phase"),
        serde_json::from_value(serde_json::json!({
            "type": "fixed_schedule", "name": "recorded",
            "auto_offset": true, "seamless": false, "exclude_from_results": false,
        }))
        .expect("fixed phase"),
    ];
    plan
}

#[tokio::test(flavor = "current_thread")]
async fn multiworker_group_dag_fixed_schedule_is_refused_before_placement() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::multiworker_group_dag_fixed_schedule_is_refused_before_placement"
        ),
        &[
            ("AIPERF_WORKER_GROUP_COUNT", Some("2")),
            ("AIPERF_WORKER_GROUP_ID", Some("0")),
        ],
    ) {
        return;
    }
    let artifact_dir = tempfile::tempdir().expect("artifact root");
    let plan = mixed_fixed_phase_plan(timestamped_dag_input().await, artifact_dir.path());
    let error = crate::runtime::execute::entrypoints::validate_graph_request(&plan)
        .expect_err("two worker groups must refuse before placement or credits");
    assert_eq!(
        error.to_string(),
        aiperf_core::config::validate::DAG_DISTRIBUTED_FIXED_SCHEDULE_REFUSAL
    );
}

#[tokio::test(flavor = "current_thread")]
async fn one_worker_group_and_local_multiworker_dag_fixed_schedule_are_admitted() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::one_worker_group_and_local_multiworker_dag_fixed_schedule_are_admitted"
        ),
        &[
            ("AIPERF_WORKER_GROUP_COUNT", Some("1")),
            ("AIPERF_WORKER_GROUP_ID", Some("0")),
        ],
    ) {
        return;
    }
    let artifact_dir = tempfile::tempdir().expect("artifact root");
    let mut plan = mixed_fixed_phase_plan(timestamped_dag_input().await, artifact_dir.path());
    plan.workers = 4;
    crate::runtime::execute::entrypoints::validate_graph_request(&plan)
        .expect("one controller-owned group and local worker threads remain supported");
}
