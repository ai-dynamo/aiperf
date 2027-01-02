// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The production pipeline/cleanup seam with an actually parked HTTP request.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::pool::ConnectionManager;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::request::streaming_session_lifecycle::StreamingSessionLifecycle;
use aiperf_workloads::streaming::{
    action::{ActionExecutionEvent, canonical_action_schema},
    identity::{ContentDigest, ImmutableObjectIdentity, StableOrderKey, StableSessionKey},
    unit::{DatasetActionKind, SourcePosition, UnitProvenance},
};
use async_trait::async_trait;
use url::Url;
use {
    aiperf_engine::request::turn_execution::integration_support::StreamingSessionRunGuardProbe as StreamingSessionRunGuard,
    aiperf_engine::request::turn_execution::integration_support::streaming_session_identity_for_probe,
    aiperf_engine::request::turn_execution::integration_support::with_streaming_drain_observer_for_probe,
};

use crate::request_integration::flat_streaming_session_fixtures::{
    Actions, ObservedPool, bindings, budget, composition, finish_session_reports, server,
};
use aiperf_workloads::streaming::{
    action::{
        ActionDrainReceipt, StreamingActionBindingSet, StreamingActionDriver, StreamingActionHost,
    },
    failure::{SourceFailureCode, StreamFormatError, StreamSourceError},
    format::{
        DecodeBatchBudget, DecoderCheckpoint, FormatEvent, FormatEventSink, FormatProjection,
        FormatSealReceipt, FormatStateRetention, StreamingDatasetFormat, StreamingFormatDescriptor,
        StreamingPartitionDecoder,
    },
    identity::{LogicalReplayRunId, StableRecordId},
    placement::local_placement_binding,
    progress::StreamRunIdentity,
    reliability::{
        BudgetOwnedStreamingIssueReporter, OrdinaryStreamingIssue, PreparedStreamingIssuePolicy,
        StreamingIssueReportError, StreamingIssueReportStatus, StreamingIssueReporterEndpoint,
        StreamingIssueReporterHandle,
    },
    session::{
        StreamingSessionPrepareContext,
        conversation::{ConversationProgramConfig, StreamingConversationCoordinator},
    },
    source::{
        AcquiredPartition, AcquisitionBudget, PartitionAccessKind, SourceEvent, SourceFrontier,
        SourceSeal, SourceSnapshotReceipt, StreamingDatasetSource, StreamingStopReceiver,
        streaming_stop_channel,
    },
    unit::{
        ConversationTurnFragment, SessionFragmentLease, SessionMutationV1, StreamingSessionFragment,
    },
};
use {
    aiperf_engine::request::streaming_pipeline::DrainReason,
    aiperf_engine::request::streaming_pipeline::PreparedStreamingComponents,
    aiperf_engine::request::streaming_pipeline::StreamingPhaseContext,
    aiperf_engine::request::streaming_pipeline::StreamingPipeline,
    aiperf_engine::request::streaming_pipeline::StreamingPipelineError,
    aiperf_engine::request::streaming_pipeline::StreamingPipelineLimits,
    aiperf_engine::request::streaming_pipeline::StreamingTerminalReason,
};

#[derive(Debug)]
struct SilentReporter;

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for SilentReporter {
    async fn report(
        &self,
        _: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

struct ExitSource {
    snapshot: SourceSnapshotReceipt,
    has_emitted: bool,
    started: Arc<tokio::sync::Notify>,
    stop: StreamingStopReceiver,
    is_error: bool,
    is_finite: bool,
    on_parked: Box<dyn Fn()>,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for ExitSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        &self.snapshot
    }
    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        if !self.has_emitted {
            self.has_emitted = true;
            return Ok(SourceEvent::Frontier(SourceFrontier {
                through: SourcePosition::new(0),
            }));
        }
        if self.is_finite {
            (self.on_parked)();
            return Ok(SourceEvent::Seal(SourceSeal {
                final_position: Some(SourcePosition::new(0)),
                digest: self.snapshot.digest,
            }));
        }
        self.started.notified().await;
        (self.on_parked)();
        if self.is_error {
            Err(StreamSourceError::source(
                SourceFailureCode::SourceUnavailable,
            ))
        } else {
            self.stop.control().stop();
            self.stop.stopped().await?;
            unreachable!("stop returns its opaque controlled outcome")
        }
    }
}

static FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "parked_request",
    description: "one request before controlled source exit",
    semantic_digest: ContentDigest::from_bytes([1; 32]),
    media_types: &[],
    input_schemas: &[],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.stream.session-fragment.v1",
    has_event_time: false,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: false,
};

struct RequestFormat {
    retires_before_seal: bool,
}

#[async_trait(?Send)]
impl StreamingDatasetFormat for RequestFormat {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        &FORMAT
    }
    async fn begin_partition(
        &mut self,
        _: AcquiredPartition,
        _: Option<DecoderCheckpoint>,
    ) -> Result<Box<dyn StreamingPartitionDecoder>, StreamFormatError> {
        unreachable!("frontier-only source")
    }
    async fn advance_source_frontier(
        &mut self,
        frontier: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        output
            .send(FormatEvent::Fragment(StreamingSessionFragment {
                record_id: StableRecordId::from_bytes([1; 32]),
                session_key: StableSessionKey::from_bytes([10; 32]),
                source_position: frontier.through,
                source_partition: ImmutableObjectIdentity::from_bytes([1; 32]),
                event_time: Some(aiperf_workloads::streaming::unit::EventTimeUtc::new(0).unwrap()),
                stable_tie_break: StableOrderKey::from_bytes([1; 32]),
                predecessors: Default::default(),
                mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                    role: "user".into(),
                    content: b"park".to_vec(),
                    turn_ordinal: 0,
                    request_token_limits: None,
                }),
                provenance: UnitProvenance {
                    source_partition: ImmutableObjectIdentity::from_bytes([1; 32]),
                    source_position: frontier.through,
                    format_semantic_digest: FORMAT.semantic_digest,
                },
                lease: SessionFragmentLease::try_from(budget(2).try_acquire(1, 4).unwrap())
                    .unwrap(),
            }))
            .await?;
        if self.retires_before_seal {
            output
                .send(FormatEvent::SessionFrontier(
                    aiperf_workloads::streaming::format::SessionWatermark {
                        through: aiperf_workloads::streaming::unit::EventTimeUtc::new(1).unwrap(),
                        digest: FORMAT.semantic_digest,
                    },
                ))
                .await?;
        }
        Ok(())
    }
    async fn seal(
        &mut self,
        _: SourceSeal,
        _: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        Ok(FormatSealReceipt {
            digest: FORMAT.semantic_digest,
            partition_count: 0,
        })
    }
}

struct ObservedDriver {
    inner: Option<Box<dyn StreamingActionDriver>>,
    retired: Rc<RefCell<Option<Box<dyn StreamingActionDriver>>>>,
}

impl Drop for ObservedDriver {
    fn drop(&mut self) {
        *self.retired.borrow_mut() = self.inner.take();
    }
}

#[async_trait(?Send)]
impl StreamingActionDriver for ObservedDriver {
    async fn next_event(
        &mut self,
    ) -> Result<ActionExecutionEvent, aiperf_workloads::streaming::action::ActionExecutionError>
    {
        self.inner.as_mut().unwrap().next_event().await
    }
    async fn drain(
        &mut self,
    ) -> Result<ActionDrainReceipt, aiperf_workloads::streaming::action::ActionExecutionError> {
        self.inner.as_mut().unwrap().drain().await
    }
}

#[derive(Clone, Copy)]
enum PipelineExit {
    StopWhilePulling,
    SourceError,
    StopAfterSeal,
    StopAfterActionLimit,
    NaturalSeal,
    NaturalRetirement,
}

impl PipelineExit {
    fn natural_drain(self) -> Option<DrainReason> {
        match self {
            Self::StopAfterSeal => Some(DrainReason::Sealed),
            Self::StopAfterActionLimit => Some(DrainReason::ActionLimit),
            Self::StopWhilePulling
            | Self::SourceError
            | Self::NaturalSeal
            | Self::NaturalRetirement => None,
        }
    }
}

#[tokio::test]
async fn flat_streaming_pipeline_stop_and_source_error_join_and_release_once() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for exit in [PipelineExit::StopWhilePulling, PipelineExit::SourceError] {
                pipeline_exit_case(exit).await;
            }
        })
        .await;
}

#[tokio::test]
async fn flat_streaming_pipeline_late_stop_cancels_sealed_and_action_limit_drains() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for exit in [
                PipelineExit::StopAfterSeal,
                PipelineExit::StopAfterActionLimit,
            ] {
                pipeline_exit_case(exit).await;
            }
        })
        .await;
}

#[tokio::test]
async fn flat_streaming_receipts_wake_natural_drain_and_retirement_without_clock_ticks() {
    tokio::task::LocalSet::new()
        .run_until(async {
            pipeline_exit_case(PipelineExit::NaturalSeal).await;
            pipeline_exit_case(PipelineExit::NaturalRetirement).await;
        })
        .await;
}

async fn pipeline_exit_case(exit: PipelineExit) {
    use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
    let is_error = matches!(exit, PipelineExit::SourceError);
    let natural_drain = exit.natural_drain();
    let is_natural = matches!(
        exit,
        PipelineExit::NaturalSeal | PipelineExit::NaturalRetirement
    );
    let retires_before_seal = matches!(exit, PipelineExit::NaturalRetirement);
    let reply = Arc::new(tokio::sync::Notify::new());
    let release_reply = reply.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let first = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let started = Arc::new(tokio::sync::Notify::new());
    let entered = started.clone();
    let app = axum::Router::new().fallback(move |body: axum::body::Bytes| {
        let entered = entered.clone();
        let reply = reply.clone();
        async move {
            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(request["messages"][0]["content"], "park");
            entered.notify_one();
            reply.notified().await;
            axum::Json(serde_json::json!({"id":"test","object":"chat.completion","model":"m",
                "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}))
        }
    });
    let serving =
        tokio::task::spawn_local(async move { axum::serve(listener, app).await.unwrap() });
    let (second, second_server) = server().await;
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let pool = Rc::new(ObservedPool::default());
    let (dispatcher, executor) = composition(
        clock.clone(),
        pool.clone(),
        ConnectionReuseStrategy::StickyUserSessions,
        first.as_str(),
    );
    let reports = dispatcher;
    let measured = aiperf_engine::kernel::native_measurement::native_measured_runtime(
        clock.clone(),
        clock.now_ns(),
        reports.dispatcher(),
        aiperf_workloads::timing::StopConfig::default(),
        false,
        aiperf_core::model::metrics::MetricsConfig::default(),
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    let runtime = measured.runtime.clone();
    let state_budget = budget(32);
    let owner = StreamingSessionLifecycle::new(executor.clone(), state_budget.clone());
    let mut cleanup = StreamingSessionRunGuard::new(owner.clone(), runtime.scheduler());
    let actions = Actions::new();
    let (mut requests, terminals) = bindings(runtime.clone(), owner.clone(), &actions);
    let request_driver = Rc::new(RefCell::new(None));
    requests.driver = Box::new(ObservedDriver {
        inner: Some(requests.driver),
        retired: request_driver.clone(),
    });
    let mut set = StreamingActionBindingSet::new();
    set.insert(requests).unwrap();
    set.insert(terminals).unwrap();
    let schemas = [
        DatasetActionKind::Request,
        DatasetActionKind::SessionTerminal,
    ]
    .into_iter()
    .map(canonical_action_schema)
    .collect();
    let active_budget = budget(8);
    let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([9; 32]));
    let (action, _) = StreamingActionHost::new(run, &schemas, set, active_budget.clone()).unwrap();
    let context = StreamingSessionPrepareContext {
        program_semantic_digest: ContentDigest::from_bytes([2; 32]),
        run,
        stream_semantic_digest: ContentDigest::from_bytes([3; 32]),
        source_identity: ImmutableObjectIdentity::from_bytes([1; 32]),
        session_state_budget: state_budget.clone(),
        issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
        builder: actions.builder.clone(),
        programs: actions.programs.clone(),
        tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        graph_window_sink: None,
        graph_node_metadata: None,
    };
    let session = StreamingConversationCoordinator::new(
        ConversationProgramConfig::default(),
        &context,
        actions.builder.clone(),
        actions.programs.clone(),
    );
    let (stop, receiver) = streaming_stop_channel();
    let parked_owner = owner.clone();
    let parked_pool = pool.clone();
    let components = PreparedStreamingComponents {
        source: Box::new(ExitSource {
            snapshot: SourceSnapshotReceipt {
                digest: ContentDigest::from_bytes([4; 32]),
            },
            has_emitted: false,
            started: started.clone(),
            stop: receiver.clone(),
            is_error,
            is_finite: matches!(exit, PipelineExit::StopAfterSeal) || is_natural,
            on_parked: Box::new(move || {
                assert_eq!(
                    parked_owner.retained_sessions(),
                    usize::from(!retires_before_seal)
                );
                assert_eq!(
                    parked_pool.released.borrow().len(),
                    usize::from(retires_before_seal)
                );
            }),
        }),
        format: Box::new(RequestFormat {
            retires_before_seal,
        }),
        session: Box::new(session),
        action,
        placement: local_placement_binding(2, budget(8)),
        acquisition: AcquisitionBudget::new(budget(8), budget(8)),
    };
    let (pipeline, _) = StreamingPipeline::prepare(
        run,
        StreamingPipelineLimits {
            decode_batch: DecodeBatchBudget {
                max_fragments: 4,
                max_bytes: 4096,
            },
            max_actions: matches!(exit, PipelineExit::StopAfterActionLimit).then_some(1),
            max_pending_actions: 4,
            report_drain_interval_ns: 1_000_000_000,
            freeze_interval_ns: 2_000_000_000,
        },
        components,
        stop,
    )
    .unwrap();
    let reporter = BudgetOwnedStreamingIssueReporter::new(
        run,
        PreparedStreamingIssuePolicy::new([]).unwrap(),
        budget(8),
    )
    .unwrap();
    let entered_drain = Rc::new(tokio::sync::Notify::new());
    let observed_drain = Rc::new(std::cell::Cell::new(None));
    let observed = observed_drain.clone();
    let entered = entered_drain.clone();
    let pipeline = with_streaming_drain_observer_for_probe(
        pipeline,
        Rc::new(move |reason| {
            observed.set(Some(reason));
            entered.notify_one();
        }),
    );
    let late_stop = receiver.control();
    let stop_after_drain = async {
        if is_natural {
            started.notified().await;
            if !retires_before_seal {
                entered_drain.notified().await;
            }
            tokio::task::yield_now().await;
            release_reply.notify_one();
        } else if let Some(expected) = natural_drain {
            entered_drain.notified().await;
            started.notified().await;
            assert_eq!(observed_drain.get(), Some(expected));
            assert_eq!(owner.retained_sessions(), 1);
            assert_eq!(runtime.scheduler().task_count(), 1);
            assert!(pool.released.borrow().is_empty());
            late_stop.stop();
        }
    };
    // Observe the real loop's natural-drain transition and the real
    // HTTP handler before requesting a late phase stop.
    let result = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let (result, ()) = tokio::join!(
            cleanup.run(
                pipeline
                    .with_measurement_source(measured)
                    .with_store_builders(actions.builder.clone(), actions.programs.clone()),
                StreamingPhaseContext {
                    clock: clock.clone(),
                    reporter: Box::new(reporter),
                    stop: receiver
                },
            ),
            stop_after_drain
        );
        result
    })
    .await
    .expect("natural pipeline completion before safety timeout");
    if is_error {
        assert!(
            matches!(result, Err(StreamingPipelineError::Source(error)) if error == StreamSourceError::source(SourceFailureCode::SourceUnavailable))
        );
    } else {
        assert_eq!(
            result.unwrap().terminal_reason,
            if is_natural {
                StreamingTerminalReason::Sealed
            } else {
                StreamingTerminalReason::Cancelled
            }
        );
    }
    assert_eq!(
        sim.now_ns(),
        0,
        "no report/freeze tick may drive receipt progress"
    );
    assert_eq!(runtime.scheduler().task_count(), 0);
    assert_eq!(owner.retained_sessions(), 0);
    let mut request_driver = request_driver.borrow_mut().take().unwrap();
    let drained = request_driver.drain().await.unwrap();
    assert_eq!((drained.submitted, drained.terminal), (1, 1));
    assert_eq!(pool.released.borrow().len(), 1);
    assert_eq!(state_budget.snapshot().used_items, 0);
    assert_eq!(state_budget.snapshot().used_bytes, 0);
    assert_eq!(active_budget.snapshot().used_items, 0);
    let session = streaming_session_identity_for_probe(&[10; 32]);
    assert!(
        pool.acquire(
            &second,
            &ClientConfig::default(),
            clock,
            ConnectionReuseStrategy::StickyUserSessions,
            Some(&session),
            &mut TraceData::default()
        )
        .await
        .is_ok()
    );
    finish_session_reports(&runtime, &reports, executor.as_ref()).await;
    serving.abort();
    second_server.abort();
    let _ = serving.await;
    let _ = second_server.await;
}
