// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real pipeline freeze ticks over pending and graph-owned trie windows.
#![cfg(feature = "streaming")]

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
    sync::Arc,
};

use async_trait::async_trait;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim_body;
use aiperf_core::model::graph::model::{ChannelSpec, ExecutableGraphNode, StaticEdge};
use aiperf_core::segment_store::{
    ContentKind, LayeredSegmentBuilder, LayeredSegmentStore, SegmentStore,
    program::{
        ByteView, ProgramArena, ProgramBuilder, ProgramId, PromptItem, TranscriptVisitor,
        visit_transcript,
    },
};
use aiperf_workloads::streaming::graph_dispatch::{GraphWindowError, GraphWindowSink};
use aiperf_workloads::streaming::{
    action::{
        ActionCancelReceipt, ActionDrainReceipt, ActionEventIdentity,
        ActionExecutionCancelReceiver, ActionExecutionError, ActionExecutionEvent, ActionHandleId,
        ActionTerminalDisposition, ActionTerminalReceipt, DatasetActionSchema,
        OrderedDatasetAction, PreparedStreamingActionBinding, StreamingActionBindingSet,
        StreamingActionDriver, StreamingActionDriverControl, StreamingActionDriverControlOps,
        StreamingActionHost, StreamingActionSubmitter, SubmittedAction, action_execution_control,
        canonical_action_schema,
    },
    budget::{BudgetLimits, StreamingResourceBudget},
    eviction::RetainedFrontierError,
    failure::StreamingIssueClass,
    format::{
        DecodeBatchBudget, DecoderCheckpoint, FormatEvent, FormatEventSink, FormatProjection,
        FormatSealReceipt, FormatStateRetention, SessionWatermark, StreamFormatError,
        StreamingDatasetFormat, StreamingFormatDescriptor, StreamingPartitionDecoder,
    },
    identity::{
        ActionAttemptId, ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId,
        SessionOwnershipEpoch, StableActionId, StableOrderKey, StableRecordId, StableSessionKey,
    },
    placement::local_placement_binding,
    progress::StreamRunIdentity,
    reliability::{
        BudgetOwnedStreamingIssueReporter, OrdinaryStreamingIssue, PreparedStreamingIssuePolicy,
        StreamingIssueComponentId, StreamingIssueDisposition, StreamingIssueReportError,
        StreamingIssueReportStatus, StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
        StreamingIssueScopeKind, StreamingIssueThresholdRule, submission_queue_charge_bytes,
    },
    session::{
        DatasetActionSink, SessionCoordinatorError, SessionSealReceipt,
        StreamingSessionCoordinator, StreamingSessionPrepareContext,
        StreamingSessionProgramFactory, trie::StreamingTrieProgramFactory,
    },
    source::{
        AcquiredPartition, AcquisitionBudget, PartitionAccessKind, SourceEvent, SourceFrontier,
        SourceSeal, SourceSnapshotReceipt, StreamSourceError, StreamingDatasetSource,
        streaming_stop_channel,
    },
    unit::{
        DatasetActionKind, DeferredRecordedRequestFragment, DeferredReplayGeometry,
        RecordedBlockHash, RecordedRequestFacts, SessionFragmentLease, SessionMutationV1,
        SourcePosition, StreamingSessionFragment, UnitProvenance,
    },
};
use {
    aiperf_engine::request::streaming_pipeline::PreparedStreamingComponents,
    aiperf_engine::request::streaming_pipeline::StreamingPhaseContext,
    aiperf_engine::request::streaming_pipeline::StreamingPipeline,
    aiperf_engine::request::streaming_pipeline::StreamingPipelineLimits,
    aiperf_engine::request::streaming_pipeline::StreamingTerminalReason,
};

mod live_lifecycle {
    //! A live source cannot seal until actual inferred terminal actions progress.

    use super::*;
    use aiperf_workloads::streaming::action::StreamingActionSinkFactory;
    use aiperf_workloads::streaming::identity::GlobalSequence;
    use aiperf_workloads::streaming::placement::{
        PlacementDecision, PlacementError, PlacementHandle, PlacementHandleId,
        StreamingPlacementSubmitter,
    };
    use aiperf_workloads::streaming::session::conversation::{
        ConversationProgramConfig, StreamingConversationCoordinator,
    };
    use aiperf_workloads::streaming::unit::{
        ConversationTurnFragment, EventTimeUtc, ExecutableDatasetAction,
    };

    const CYCLES: usize = 12;
    const TURNS_PER_SESSION: usize = 3;

    struct LiveSource {
        snapshot: SourceSnapshotReceipt,
        cycle: usize,
        closed: Rc<Cell<usize>>,
        polls: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl StreamingDatasetSource for LiveSource {
        fn snapshot(&self) -> &SourceSnapshotReceipt {
            &self.snapshot
        }

        async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
            self.polls.set(self.polls.get() + 1);
            // The producer has the replacement ready immediately. Only the host's
            // causal-retirement barrier may postpone this next admission cycle.
            assert_eq!(
                self.closed.get(),
                self.cycle * 2,
                "source pulled ahead of checked retirement"
            );
            if self.cycle == CYCLES {
                return Ok(SourceEvent::Seal(SourceSeal {
                    final_position: Some(SourcePosition::new(CYCLES as u64)),
                    digest: ContentDigest::from_bytes([70; 32]),
                }));
            }
            let through = SourcePosition::new(self.cycle as u64);
            self.cycle += 1;
            Ok(SourceEvent::Frontier(SourceFrontier { through }))
        }
    }

    struct ConversationFormat;

    #[async_trait(?Send)]
    impl StreamingDatasetFormat for ConversationFormat {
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
            let cycle = frontier.through.get();
            // A continuing ordinal stays in its healthy session; the other key is
            // already decoded after its frontier while old receipts are still live.
            for (index, key) in [72u8, 79].into_iter().enumerate() {
                for ordinal in 0..TURNS_PER_SESSION as u64 {
                    let id = (cycle * 2 * TURNS_PER_SESSION as u64
                        + index as u64 * TURNS_PER_SESSION as u64
                        + ordinal
                        + 1) as u8;
                    let partition = ImmutableObjectIdentity::from_bytes([71; 32]);
                    output
                        .send(FormatEvent::Fragment(StreamingSessionFragment {
                            record_id: StableRecordId::from_bytes([id; 32]),
                            session_key: StableSessionKey::from_bytes([key; 32]),
                            source_position: frontier.through,
                            source_partition: partition,
                            event_time: Some(
                                EventTimeUtc::new((cycle as i64) * 100 + i64::from(key)).unwrap(),
                            ),
                            stable_tie_break: StableOrderKey::from_bytes([id; 32]),
                            predecessors: Default::default(),
                            mutation: SessionMutationV1::ConversationTurn(
                                ConversationTurnFragment {
                                    role: "user".into(),
                                    content: b"hi".to_vec(),
                                    turn_ordinal: ordinal,
                                    request_token_limits: None,
                                },
                            ),
                            provenance: UnitProvenance {
                                source_partition: partition,
                                source_position: frontier.through,
                                format_semantic_digest: FORMAT.semantic_digest,
                            },
                            lease: SessionFragmentLease::try_from(
                                budget().try_acquire(1, 2).unwrap(),
                            )
                            .unwrap(),
                        }))
                        .await?;
                }
                output
                    .send(FormatEvent::SessionFrontier(SessionWatermark {
                        through: EventTimeUtc::new((cycle as i64) * 100 + i64::from(key) + 1)
                            .unwrap(),
                        digest: ContentDigest::from_bytes([73; 32]),
                    }))
                    .await?;
            }
            Ok(())
        }
        async fn seal(
            &mut self,
            seal: SourceSeal,
            _: &mut dyn FormatEventSink,
        ) -> Result<FormatSealReceipt, StreamFormatError> {
            Ok(FormatSealReceipt {
                digest: seal.digest,
                partition_count: 0,
            })
        }
    }

    struct DelayedReceipts {
        inner: Box<dyn StreamingActionDriver>,
        pending: Option<(ActionExecutionEvent, i64)>,
        clock: Rc<dyn Clock>,
    }

    #[async_trait(?Send)]
    impl StreamingActionDriver for DelayedReceipts {
        async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
            if self.pending.is_none() {
                let event = self.inner.next_event().await?;
                let delay = if matches!(event, ActionExecutionEvent::Terminal(_)) {
                    3 * TICK_NS
                } else {
                    0
                };
                self.pending = Some((event, self.clock.now_ns() + delay));
            }
            let deadline = self.pending.as_ref().unwrap().1;
            let remaining = deadline.saturating_sub(self.clock.now_ns());
            if remaining > 0 {
                self.clock.clone().sleep(remaining).await;
            }
            Ok(self.pending.take().unwrap().0)
        }

        async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
            assert!(self.pending.is_none());
            self.inner.drain().await
        }
    }

    struct CountClose {
        inner: Box<dyn StreamingActionSubmitter>,
        closed: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl StreamingActionSubmitter for CountClose {
        fn accepted_schema(&self) -> DatasetActionSchema {
            self.inner.accepted_schema()
        }
        async fn submit(
            &mut self,
            action: OrderedDatasetAction,
        ) -> Result<SubmittedAction, ActionExecutionError> {
            let result = self.inner.submit(action).await?;
            self.closed.set(self.closed.get() + 1);
            Ok(result)
        }
    }

    #[derive(Debug, Default)]
    struct PlacementCounts {
        prepared: Cell<usize>,
        released: Cell<usize>,
        live: Cell<usize>,
        high_water: Cell<usize>,
    }

    struct ObservedPlacement {
        inner: Box<dyn StreamingPlacementSubmitter>,
        counts: Rc<PlacementCounts>,
    }

    #[async_trait(?Send)]
    impl StreamingPlacementSubmitter for ObservedPlacement {
        async fn prepare(
            &mut self,
            decision: PlacementDecision,
            action: &ExecutableDatasetAction,
        ) -> Result<PlacementHandle, PlacementError> {
            let handle = self.inner.prepare(decision, action).await?;
            let live = self.inner.prepared_count();
            self.counts.prepared.set(self.counts.prepared.get() + 1);
            self.counts.live.set(live);
            self.counts
                .high_water
                .set(self.counts.high_water.get().max(live));
            Ok(handle)
        }

        fn bind_sequence(
            &mut self,
            handle: PlacementHandleId,
            sequence: GlobalSequence,
        ) -> Result<(), PlacementError> {
            self.inner.bind_sequence(handle, sequence)
        }

        async fn release(&mut self, handle: PlacementHandleId) -> Result<(), PlacementError> {
            self.inner.release(handle).await?;
            self.counts.released.set(self.counts.released.get() + 1);
            self.counts.live.set(self.inner.prepared_count());
            Ok(())
        }

        fn prepared_count(&self) -> usize {
            self.inner.prepared_count()
        }
    }

    #[test]
    fn live_inferred_close_reopens_below_capacity_without_cancelling_source_pull() {
        let clock = Rc::new(SimClock::new());
        let clock_handle: Rc<dyn Clock> = clock.clone();
        let closed = Rc::new(Cell::new(0));
        let polls = Rc::new(Cell::new(0));
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let state_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 12,
            max_bytes: 1 << 20,
        })
        .unwrap();
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([74; 32]),
            run: run_identity(),
            stream_semantic_digest: ContentDigest::from_bytes([75; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([76; 32]),
            session_state_budget: state_budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: programs.clone(),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let session = StreamingConversationCoordinator::new(
            ConversationProgramConfig {
                max_active_sessions: 1,
                ..Default::default()
            },
            &context,
            builder.clone(),
            programs.clone(),
        );
        let registry = aiperf_engine::runtime::extensions::AIPerfRegistryFactory::build(
            &aiperf_engine::runtime::extensions::BuiltinAIPerfRegistryFactory,
        )
        .unwrap();
        let factory =
            aiperf_workloads::streaming::action::session_state::SessionStateActionSinkFactory;
        let mut set = StreamingActionBindingSet::new();
        let schemas: BTreeSet<_> = [
            DatasetActionKind::Request,
            DatasetActionKind::SessionTerminal,
        ]
        .into_iter()
        .map(canonical_action_schema)
        .collect();
        for kind in [
            DatasetActionKind::Request,
            DatasetActionKind::SessionTerminal,
        ] {
            let config = factory
                .validate_binding(
                    &serde_json::value::RawValue::from_string("{}".into()).unwrap(),
                    &canonical_action_schema(kind),
                    registry.transport_factory("http").unwrap().descriptor(),
                    registry
                        .endpoints()
                        .resolve_factory(&aiperf_core::registry::EndpointId::new("chat").unwrap())
                        .unwrap()
                        .descriptor(),
                )
                .unwrap();
            let mut binding = factory
                .prepare(
                    config,
                    &aiperf_workloads::streaming::action::StreamingActionSinkPrepareContext {
                        binding_semantic_digest: ContentDigest::from_bytes([77; 32]),
                    },
                )
                .unwrap();
            if kind == DatasetActionKind::Request {
                binding.driver = Box::new(DelayedReceipts {
                    inner: binding.driver,
                    pending: None,
                    clock: clock_handle.clone(),
                });
            }
            if kind == DatasetActionKind::SessionTerminal {
                binding.submitter = Box::new(CountClose {
                    inner: binding.submitter,
                    closed: closed.clone(),
                });
            }
            set.insert(binding).unwrap();
        }
        let active_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 6,
            max_bytes: 1 << 20,
        })
        .unwrap();
        let (action, _) =
            StreamingActionHost::new(run_identity(), &schemas, set, active_budget.clone()).unwrap();
        // All continuing turns are prepared before the watermark can retire their
        // session; delayed receipts deliberately keep that whole burst live.
        let placement_counts = Rc::new(PlacementCounts::default());
        let mut placement = local_placement_binding(TURNS_PER_SESSION, budget());
        placement.submitter = Box::new(ObservedPlacement {
            inner: placement.submitter,
            counts: placement_counts.clone(),
        });
        let components = PreparedStreamingComponents {
            source: Box::new(LiveSource {
                snapshot: SourceSnapshotReceipt {
                    digest: ContentDigest::from_bytes([78; 32]),
                },
                cycle: 0,
                closed: closed.clone(),
                polls: polls.clone(),
            }),
            format: Box::new(ConversationFormat),
            session: Box::new(session),
            action,
            placement,
            acquisition: AcquisitionBudget::new(budget(), budget()),
        };
        let (stop, receiver) = streaming_stop_channel();
        let (pipeline, _) = StreamingPipeline::prepare(
            run_identity(),
            StreamingPipelineLimits {
                decode_batch: DecodeBatchBudget {
                    max_fragments: 4,
                    max_bytes: 4096,
                },
                max_actions: None,
                max_pending_actions: 4,
                report_drain_interval_ns: TICK_NS,
                freeze_interval_ns: TICK_NS,
            },
            components,
            stop,
        )
        .unwrap();
        let outcome = drive_sim_body(
            clock,
            pipeline
                .with_store_builders(builder, programs)
                .run(StreamingPhaseContext {
                    clock: clock_handle,
                    reporter: Box::new(reporter()),
                    stop: receiver,
                }),
        )
        .unwrap_or_else(|error| panic!("live lifecycle failed: {error:?}; {placement_counts:?}"));
        assert_eq!(outcome.terminal_reason, StreamingTerminalReason::Sealed);
        assert_eq!(
            closed.get(),
            CYCLES * 2,
            "all closes preceded the only finite seal"
        );
        assert_eq!(
            polls.get(),
            CYCLES + 1,
            "no cancelled/restarted or doubled source pulls"
        );
        assert_eq!(active_budget.snapshot().used_items, 0);
        assert_eq!(state_budget.snapshot().used_items, 0);
        assert!(active_budget.snapshot().high_water_items <= 6);
        assert_eq!(placement_counts.high_water.get(), TURNS_PER_SESSION);
        assert_eq!(placement_counts.live.get(), 0);
        let expected_placements = CYCLES * 2 * (TURNS_PER_SESSION + 1);
        assert_eq!(placement_counts.prepared.get(), expected_placements);
        assert_eq!(placement_counts.released.get(), expected_placements);
    }
}

const TICK_NS: i64 = 1_000_000;

fn budget() -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: 1 << 22,
    })
    .expect("bounded budget")
}

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32]))
}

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

fn reporter() -> BudgetOwnedStreamingIssueReporter {
    let policy = PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_default").expect("component"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        None,
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .expect("threshold")])
    .expect("policy");
    let budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: submission_queue_charge_bytes() + (1 << 20),
    })
    .expect("report budget");
    BudgetOwnedStreamingIssueReporter::new(run_identity(), policy, budget).expect("reporter")
}

#[derive(Default)]
struct Observations {
    frontiers: RefCell<Vec<Option<u32>>>,
    graph_roots: RefCell<Vec<ProgramId>>,
    submitted: Cell<usize>,
    checked_after_ticks: Cell<bool>,
}

/// Records roots only: deliberately does not retain a snapshot that could mask
/// a missing coordinator pin. No flat action or graph dispatch has happened.
struct HoldingGraphSink(Rc<Observations>);

impl GraphWindowSink for HoldingGraphSink {
    fn extend_window(
        &self,
        nodes: BTreeMap<String, ExecutableGraphNode>,
        _: Vec<StaticEdge>,
        _: BTreeMap<String, ChannelSpec>,
        _: BTreeMap<String, i64>,
        _: Arc<ProgramArena>,
        _: Arc<Vec<String>>,
    ) -> Result<(), GraphWindowError> {
        for node in nodes.values() {
            if let Some(node) = node.as_llm() {
                self.0.graph_roots.borrow_mut().push(node.program);
            }
        }
        Ok(())
    }
}

/// Delegates every lifecycle operation to the real trie. Only pricing results
/// are observed; no independent retained-root cache exists in the fixture.
struct ObservedTrie {
    inner: Box<dyn StreamingSessionCoordinator>,
    observed: Rc<Observations>,
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for ObservedTrie {
    fn retained_program_frontier(
        &mut self,
        arena: &ProgramArena,
    ) -> Result<Option<u32>, RetainedFrontierError> {
        let frontier = self.inner.retained_program_frontier(arena)?;
        self.observed.frontiers.borrow_mut().push(frontier);
        Ok(frontier)
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        sink: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner.ingest(fragment, sink).await
    }

    async fn advance_watermark(
        &mut self,
        watermark: SessionWatermark,
        sink: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner.advance_watermark(watermark, sink).await
    }

    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        sink: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner.observe_execution(event, sink).await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        sink: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.inner.seal(seal, sink).await
    }
}

struct WireBytes {
    store: Arc<LayeredSegmentStore>,
    bytes: usize,
}

impl TranscriptVisitor for WireBytes {
    fn wire(
        &mut self,
        _: ContentKind,
        view: ByteView,
    ) -> aiperf_core::segment_store::error::SegmentResult<()> {
        self.bytes += self.store.bytes(view)?.len();
        Ok(())
    }

    fn trace_hash_ids(
        &mut self,
        _: &[i64],
        _: usize,
    ) -> aiperf_core::segment_store::error::SegmentResult<()> {
        Ok(())
    }
}

fn assert_resolvable(
    builder: &Rc<RefCell<LayeredSegmentBuilder>>,
    programs: &Rc<RefCell<ProgramBuilder>>,
    root: ProgramId,
) {
    let pair = builder
        .borrow_mut()
        .freeze_with_programs(&mut programs.borrow_mut())
        .expect("paired publication");
    let mut visitor = WireBytes {
        store: pair.store.clone(),
        bytes: 0,
    };
    visit_transcript(&pair.programs, root, pair.store.as_ref(), &mut visitor)
        .expect("published transcript resolves");
    assert!(
        visitor.bytes > 0,
        "request resolves actual content bytes, not merely root metadata"
    );
}

struct DelayedSealSource {
    snapshot: SourceSnapshotReceipt,
    emitted: bool,
    clock: Rc<dyn Clock>,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
    observed: Rc<Observations>,
    graph_dispatch: bool,
    unretained_root: Option<ProgramId>,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for DelayedSealSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        &self.snapshot
    }

    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        if !self.emitted {
            self.emitted = true;
            return Ok(SourceEvent::Frontier(SourceFrontier {
                through: SourcePosition::new(0),
            }));
        }
        // Strictly beyond three deadlines, never tied with the FreezeTick arm.
        Rc::clone(&self.clock).sleep(3 * TICK_NS + 1).await;
        let frontiers = self.observed.frontiers.borrow();
        assert!(
            frontiers.len() >= 3,
            "the real FreezeTick arm priced each tick"
        );
        assert_eq!(self.observed.submitted.get(), 0);
        if self.graph_dispatch {
            let roots = self.observed.graph_roots.borrow();
            assert_eq!(roots.len(), 1, "the window is already graph-owned");
            assert!(frontiers.iter().all(Option::is_some));
            let root = roots[0];
            drop(roots);
            drop(frontiers);
            assert_resolvable(&self.builder, &self.programs, root);
        } else {
            assert!(
                frontiers.iter().all(Option::is_none),
                "pending geometry has no program root yet"
            );
            assert!(self.observed.graph_roots.borrow().is_empty());
            let root = self.unretained_root.expect("unretained eviction witness");
            assert!(
                self.programs.borrow().arena().node(root).is_err(),
                "empty watermark really evicted an unretained old program"
            );
        }
        self.observed.checked_after_ticks.set(true);
        Ok(SourceEvent::Seal(SourceSeal {
            final_position: Some(SourcePosition::new(0)),
            digest: ContentDigest::from_bytes([0x12; 32]),
        }))
    }
}

static FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "frontier_witness",
    description: "one recorded request before a delayed seal",
    semantic_digest: ContentDigest::from_bytes([0x13; 32]),
    media_types: &["application/x-ndjson"],
    input_schemas: &["frontier.test.v1"],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.stream.session-fragment.v1",
    has_event_time: true,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

struct OneRequestFormat;

#[async_trait(?Send)]
impl StreamingDatasetFormat for OneRequestFormat {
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
        _: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        let partition = ImmutableObjectIdentity::from_bytes([0x14; 32]);
        let lease =
            SessionFragmentLease::try_from(budget().try_acquire(1, 0).expect("fragment charge"))
                .expect("one item");
        output
            .send(FormatEvent::Fragment(StreamingSessionFragment {
                record_id: StableRecordId::from_bytes([0x15; 32]),
                session_key: StableSessionKey::from_bytes([0x16; 32]),
                source_position: SourcePosition::new(0),
                source_partition: partition,
                event_time: None,
                stable_tie_break: StableOrderKey::from_bytes([0x17; 32]),
                predecessors: Default::default(),
                mutation: SessionMutationV1::DeferredRecordedRequest(
                    DeferredRecordedRequestFragment {
                        producer_session_id: "session".to_owned(),
                        parent_producer_session_id: None,
                        producer_request_id: "request".to_owned(),
                        replay: DeferredReplayGeometry {
                            block_size: 16,
                            input_length: 32,
                            complete_block_hashes: vec![
                                RecordedBlockHash::new(10).expect("hash"),
                                RecordedBlockHash::new(11).expect("hash"),
                            ],
                            tail_tokens: 0,
                        },
                        recorded: RecordedRequestFacts {
                            model: None,
                            event_time_unix_ms: 1_000,
                            request_received_ms: None,
                            total_time_ms: Some(1_000.0),
                            ttft_ms: None,
                            input_tokens: Some(32),
                            output_tokens: Some(8),
                            cached_tokens: None,
                        },
                    },
                ),
                provenance: UnitProvenance {
                    source_partition: partition,
                    source_position: SourcePosition::new(0),
                    format_semantic_digest: FORMAT.semantic_digest,
                },
                lease,
            }))
            .await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        _: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        Ok(FormatSealReceipt {
            digest: seal.digest,
            partition_count: 0,
        })
    }
}

#[derive(Default)]
struct ActionShared {
    queue: RefCell<VecDeque<StableActionId>>,
    receivers: RefCell<Vec<ActionExecutionCancelReceiver>>,
    wake: tokio::sync::Notify,
    observed: Rc<Observations>,
}

struct CheckingSubmitter {
    shared: Rc<ActionShared>,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for CheckingSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        canonical_action_schema(DatasetActionKind::Request)
    }

    async fn submit(
        &mut self,
        action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        assert!(
            self.shared.observed.checked_after_ticks.get(),
            "no action before the delayed seal"
        );
        let root = action
            .action()
            .payload()
            .content_program()
            .expect("request root");
        assert_resolvable(&self.builder, &self.programs, root);
        let count = self.shared.observed.submitted.get();
        self.shared.observed.submitted.set(count + 1);
        self.shared
            .queue
            .borrow_mut()
            .push_back(action.action().action_id());
        self.shared.wake.notify_one();
        let (control, receiver) = action_execution_control();
        self.shared.receivers.borrow_mut().push(receiver);
        Ok(SubmittedAction {
            handle_id: ActionHandleId::new(count as u64),
            control,
        })
    }
}

struct ImmediateDriver(Rc<ActionShared>);

#[async_trait(?Send)]
impl StreamingActionDriver for ImmediateDriver {
    async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
        loop {
            let action = self.0.queue.borrow_mut().pop_front();
            if let Some(action_id) = action {
                return Ok(ActionExecutionEvent::Terminal(ActionTerminalReceipt {
                    event: ActionEventIdentity {
                        action_id,
                        attempt_id: ActionAttemptId::from_bytes([0x18; 32]),
                        ownership_epoch: SessionOwnershipEpoch::new(0),
                        event_ordinal: 0,
                    },
                    disposition: ActionTerminalDisposition::Completed,
                }));
            }
            self.0.wake.notified().await;
        }
    }

    async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
        let count = self.0.observed.submitted.get() as u64;
        Ok(ActionDrainReceipt {
            submitted: count,
            terminal: count,
            digest: ContentDigest::from_bytes([0x19; 32]),
        })
    }
}

struct ActionControl;

#[async_trait(?Send)]
impl StreamingActionDriverControlOps for ActionControl {
    fn stop_issuing(&self) {}
    fn cancel_pending(&self) {}
    async fn cancel_inflight(&self) -> Result<ActionCancelReceipt, ActionExecutionError> {
        Ok(ActionCancelReceipt {
            cancelled: 0,
            digest: ContentDigest::from_bytes([0x1a; 32]),
        })
    }
}

fn run_case(graph_dispatch: bool) -> Rc<Observations> {
    let clock = Rc::new(SimClock::new());
    let clock_handle: Rc<dyn Clock> = clock.clone();
    let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
    let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
    let unretained_root = if graph_dispatch {
        None
    } else {
        let wire = builder
            .borrow_mut()
            .intern_raw(b"unretained")
            .expect("orphan content");
        Some(
            programs
                .borrow_mut()
                .node(
                    None,
                    &[PromptItem::Transcript(wire)],
                    0,
                    0,
                    &*builder.borrow(),
                )
                .expect("orphan root"),
        )
    };
    let observed = Rc::new(Observations::default());
    let graph_window_sink = graph_dispatch
        .then(|| Rc::new(HoldingGraphSink(observed.clone())) as Rc<dyn GraphWindowSink>);
    let context = StreamingSessionPrepareContext {
        program_semantic_digest: ContentDigest::from_bytes([0x21; 32]),
        run: run_identity(),
        stream_semantic_digest: ContentDigest::from_bytes([0x22; 32]),
        source_identity: ImmutableObjectIdentity::from_bytes([0x14; 32]),
        session_state_budget: budget(),
        issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
        builder: builder.clone(),
        programs: programs.clone(),
        tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        graph_window_sink,
        graph_node_metadata: None,
    };
    let validated = StreamingTrieProgramFactory
        .validate(
            &serde_json::value::to_raw_value(&serde_json::json!({
                "window_size": graph_dispatch.then_some(1),
                "graph_dispatch": graph_dispatch,
            }))
            .expect("trie config encodes"),
            &FORMAT,
            &aiperf_engine::runtime::streaming_execution::SHADOW_REPLAY_WORKLOAD_DESCRIPTOR,
        )
        .expect("trie config validates");
    let session = ObservedTrie {
        inner: StreamingTrieProgramFactory
            .prepare(validated, &context)
            .expect("trie coordinator prepares"),
        observed: observed.clone(),
    };
    let shared = Rc::new(ActionShared {
        observed: observed.clone(),
        ..ActionShared::default()
    });
    let mut bindings = StreamingActionBindingSet::new();
    bindings
        .insert(PreparedStreamingActionBinding {
            submitter: Box::new(CheckingSubmitter {
                shared: shared.clone(),
                builder: builder.clone(),
                programs: programs.clone(),
            }),
            driver: Box::new(ImmediateDriver(shared)),
            control: StreamingActionDriverControl::new(ActionControl),
        })
        .expect("one action binding");
    let schemas: BTreeSet<_> = [canonical_action_schema(DatasetActionKind::Request)]
        .into_iter()
        .collect();
    let (action, _controls) =
        StreamingActionHost::new(run_identity(), &schemas, bindings, budget())
            .expect("action host");
    let components = PreparedStreamingComponents {
        source: Box::new(DelayedSealSource {
            snapshot: SourceSnapshotReceipt {
                digest: ContentDigest::from_bytes([0x23; 32]),
            },
            emitted: false,
            clock: clock_handle.clone(),
            builder: builder.clone(),
            programs: programs.clone(),
            observed: observed.clone(),
            graph_dispatch,
            unretained_root,
        }),
        format: Box::new(OneRequestFormat),
        session: Box::new(session),
        action,
        placement: local_placement_binding(8, budget()),
        acquisition: AcquisitionBudget::new(budget(), budget()),
    };
    let (stop, receiver) = streaming_stop_channel();
    let (pipeline, _control) = StreamingPipeline::prepare(
        run_identity(),
        StreamingPipelineLimits {
            decode_batch: DecodeBatchBudget {
                max_fragments: 4,
                max_bytes: 4096,
            },
            max_actions: None,
            max_pending_actions: 8,
            report_drain_interval_ns: 1_000_000_000,
            freeze_interval_ns: TICK_NS,
        },
        components,
        stop,
    )
    .expect("pipeline");
    let pipeline = pipeline.with_store_builders(builder, programs);
    let outcome = drive_sim_body(
        clock,
        pipeline.run(StreamingPhaseContext {
            clock: clock_handle,
            reporter: Box::new(reporter()),
            stop: receiver,
        }),
    )
    .expect("pipeline seals and drains");
    assert_eq!(outcome.terminal_reason, StreamingTerminalReason::Sealed);
    assert!(observed.checked_after_ticks.get());
    observed
}

#[test]
fn pending_unwindowed_trie_survives_empty_frontier_ticks_and_resolves_at_seal() {
    let observed = run_case(false);
    assert_eq!(
        observed.submitted.get(),
        1,
        "the pending request lowers exactly once at seal"
    );
}

#[test]
fn graph_owned_undispatched_root_survives_freeze_ticks_without_a_flat_action() {
    let observed = run_case(true);
    assert_eq!(observed.graph_roots.borrow().len(), 1);
    assert_eq!(
        observed.submitted.get(),
        0,
        "graph ownership never emits a duplicate flat request"
    );
}
