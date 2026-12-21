// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end freeze/eviction race test for the streaming pipeline.
//!
//! Drives the real [`StreamingPipeline::run`] loop — real `FreezeScheduler`,
//! real [`LayeredSegmentBuilder`] eviction, real placement admission — through
//! the exact interleaving the `OpenLayerWatermark` protocol exists to make
//! safe:
//!
//! 1. An action whose request content lives in segment layer 0 is drained out
//!    of the session sink and stalls inside `admit_action` on a genuinely
//!    pending `reserve_route` await, because the test holds the only route
//!    permit.
//! 2. Many `FreezeTick`s fire while it is stalled. Each one calls
//!    `evict_below(watermark)`. The watermark must already be open at layer 0,
//!    so every tick is a no-op and the action's content survives. Opening the
//!    watermark only *after* that await would let the ticks observe an empty
//!    watermark, evict with `u32::MAX`, and strand layer 0.
//! 3. Once the stall releases, a second action pins a *later* layer. When the
//!    first action reaches terminal its watermark entry closes, the run-wide
//!    watermark advances to the second action's layer, and the next tick
//!    genuinely evicts layer 0 — so the test also proves eviction still makes
//!    progress rather than being trivially disabled.
#![cfg(feature = "streaming")]

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeSet, VecDeque},
    rc::Rc,
};

use async_trait::async_trait;
use bytes::Bytes;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim_body;
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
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
    failure::StreamingIssueClass,
    format::{
        DecoderCheckpoint, FormatEvent, FormatEventSink, FormatProjection, FormatSealReceipt,
        FormatStateRetention, SessionWatermark, StreamFormatError, StreamingDatasetFormat,
        StreamingFormatDescriptor, StreamingPartitionDecoder,
    },
    identity::{
        ActionAttemptId, ContentDigest, GlobalSequence, ImmutableObjectIdentity,
        LogicalReplayRunId, SessionCausalFrontier, SessionOwnershipEpoch, StableActionId,
        StableOrderKey, StableRecordId, StableSessionKey,
    },
    placement::{
        LocalStreamingPlacement, PlacementDecision, PlacementError, PlacementRouteCharge,
        PlacementRouteReservation, StreamingPlacementPolicy, local_placement_binding,
    },
    progress::StreamRunIdentity,
    reliability::{
        BudgetOwnedStreamingIssueReporter, PreparedStreamingIssuePolicy, StreamingIssueComponentId,
        StreamingIssueDisposition, StreamingIssueScopeKind, StreamingIssueThresholdRule,
        submission_queue_charge_bytes,
    },
    session::{
        DatasetActionSink, SessionCoordinatorError, SessionSealReceipt, StreamingSessionCoordinator,
    },
    source::{
        AcquiredPartition, AcquisitionBudget, PartitionAccessKind, SourceEvent, SourceFrontier,
        SourceSeal, SourceSnapshotReceipt, StreamSourceError, StreamingDatasetSource,
        streaming_stop_channel,
    },
    unit::{
        ActionContentLeaseSet, ConversationTurnFragment, DatasetActionKind, DatasetActionV1,
        ExecutableDatasetAction, SessionFragmentLease, SessionMutationV1, SessionRequestAction,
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

/// Freeze-scheduler cadence, in virtual nanoseconds. Small enough that the
/// stall below spans many ticks.
const FREEZE_INTERVAL_NS: i64 = 1_000_000;
/// Moves a controller checkpoint strictly past a freeze-tick deadline without
/// reaching the next action terminal deadline.
const POST_FREEZE_TICK_EPSILON_NS: i64 = 1;

/// The stalled action, whose content is interned into layer 0 before the run.
const ACTION_A: StableActionId = StableActionId::from_bytes([0xa1; 32]);
/// The follow-on action, whose content is interned into a later layer and
/// which keeps the run alive while layer 0 becomes evictable.
const ACTION_B: StableActionId = StableActionId::from_bytes([0xb2; 32]);
const SESSION: StableSessionKey = StableSessionKey::from_bytes([0x2c; 32]);
const ORDER_KEY: StableOrderKey = StableOrderKey::from_bytes([0x3d; 32]);

/// Virtual delay from submission to terminal for the first submitted action.
const FIRST_TERMINAL_DELAY_NS: i64 = 2 * FREEZE_INTERVAL_NS;
/// Virtual delay from submission to terminal for the second submitted action,
/// leaving many freeze ticks between the two terminals.
const SECOND_TERMINAL_DELAY_NS: i64 = 10 * FREEZE_INTERVAL_NS;

fn budget(max_items: usize, max_bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items,
        max_bytes,
    })
    .expect("valid budget limits")
}

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x5e; 32]))
}

fn provenance() -> UnitProvenance {
    UnitProvenance {
        source_partition: ImmutableObjectIdentity::from_bytes([0x6f; 32]),
        source_position: SourcePosition::new(0),
        format_semantic_digest: ContentDigest::from_bytes([0x7a; 32]),
    }
}

fn reporter() -> BudgetOwnedStreamingIssueReporter {
    let policy = PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_default").expect("component id"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        None,
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .expect("threshold rule")])
    .expect("issue policy");
    BudgetOwnedStreamingIssueReporter::new(
        run_identity(),
        policy,
        budget(64, submission_queue_charge_bytes() + 64 * 1024),
    )
    .expect("reporter")
}

// ---------------------------------------------------------------------------
// Source: two frontiers, then nothing. The phase action limit fences
// admission, so no seal is needed to reach the drain.
// ---------------------------------------------------------------------------

struct FakeSource {
    snapshot: SourceSnapshotReceipt,
    emitted: u32,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for FakeSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        &self.snapshot
    }

    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        let ordinal = self.emitted;
        self.emitted = self.emitted.saturating_add(1);
        if ordinal < 2 {
            return Ok(SourceEvent::Frontier(SourceFrontier {
                through: SourcePosition::new(u64::from(ordinal)),
            }));
        }
        // The action limit fences admission before this can be reached; parking
        // is truthful (a live source with nothing new) rather than fabricating
        // a seal the test never needs.
        std::future::pending().await
    }
}

// ---------------------------------------------------------------------------
// Format: one fragment per source frontier.
// ---------------------------------------------------------------------------

static FAKE_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "eviction_regression_format",
    description: "test format emitting one fragment per source frontier",
    semantic_digest: ContentDigest::from_bytes([0x7a; 32]),
    media_types: &["application/x-ndjson"],
    input_schemas: &["aiperf.streaming.test.fragment.v1"],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.streaming.test.fragment.v1",
    has_event_time: false,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

struct FakeFormat {
    fragment_budget: StreamingResourceBudget,
    emitted: u64,
}

#[async_trait(?Send)]
impl StreamingDatasetFormat for FakeFormat {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        &FAKE_FORMAT
    }

    async fn begin_partition(
        &mut self,
        _partition: AcquiredPartition,
        _resume: Option<DecoderCheckpoint>,
    ) -> Result<Box<dyn StreamingPartitionDecoder>, StreamFormatError> {
        unimplemented!("the fake source emits no partitions")
    }

    async fn advance_source_frontier(
        &mut self,
        _frontier: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        let ordinal = self.emitted;
        self.emitted = self.emitted.saturating_add(1);
        let lease = SessionFragmentLease::try_from(
            self.fragment_budget
                .acquire(1, 64)
                .await
                .expect("fragment capacity"),
        )
        .expect("one-item fragment lease");
        let fragment = StreamingSessionFragment {
            record_id: StableRecordId::from_bytes([u8::try_from(ordinal).unwrap_or(0); 32]),
            session_key: SESSION,
            source_position: SourcePosition::new(ordinal),
            source_partition: ImmutableObjectIdentity::from_bytes([0x6f; 32]),
            event_time: None,
            stable_tie_break: ORDER_KEY,
            predecessors: Default::default(),
            mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                role: "user".to_owned(),
                content: b"hello".to_vec(),
                turn_ordinal: ordinal,
                request_token_limits: None,
            }),
            provenance: provenance(),
            lease,
        };
        output.send(FormatEvent::Fragment(fragment)).await
    }

    async fn seal(
        &mut self,
        _seal: SourceSeal,
        _output: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        unimplemented!("the fake source never seals")
    }
}

// ---------------------------------------------------------------------------
// Session: one request action per fragment. The second action's content is
// interned at ingest time, which is after several freeze ticks have already
// advanced the builder's current layer past the first action's.
// ---------------------------------------------------------------------------

struct FakeSession {
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
    request_a: ProgramId,
    request_b: Rc<Cell<Option<ProgramId>>>,
    ingested: u64,
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for FakeSession {
    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let ordinal = self.ingested;
        self.ingested = self.ingested.saturating_add(1);
        let (action_id, request) = if ordinal == 0 {
            (ACTION_A, self.request_a)
        } else {
            let handle = {
                let mut builder = self.builder.borrow_mut();
                let content = builder.intern_raw(b"action-b-request-body").unwrap();
                self.programs
                    .borrow_mut()
                    .node(None, &[PromptItem::Transcript(content)], 0, 0, &*builder)
                    .unwrap()
            };
            self.request_b.set(Some(handle));
            (ACTION_B, handle)
        };
        let StreamingSessionFragment { lease, .. } = fragment;
        let action = ExecutableDatasetAction::new(
            action_id,
            SESSION,
            Default::default(),
            None,
            ORDER_KEY,
            SourcePosition::new(ordinal),
            provenance(),
            DatasetActionV1::Request(SessionRequestAction {
                request,
                request_token_limits: None,
            }),
            ActionContentLeaseSet::from_retained(lease.into_retained()),
        )
        .expect("fully charged action");
        // A non-None route charge is only released at the session's causal
        // terminal, which the pipeline reaches only with a causal frontier in
        // hand -- so publish one with every action.
        output
            .advance_causal_frontier(SessionCausalFrontier {
                through_sequence: GlobalSequence::new(ordinal),
                event_time: None,
                digest: ContentDigest::from_bytes([0x8b; 32]),
            })
            .await?;
        output.send_action(action).await
    }

    async fn advance_watermark(
        &mut self,
        _watermark: SessionWatermark,
        _output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        Ok(())
    }

    async fn observe_execution(
        &mut self,
        _event: ActionExecutionEvent,
        _output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        Ok(())
    }

    async fn seal(
        &mut self,
        _seal: SourceSeal,
        _output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        Ok(SessionSealReceipt {
            digest: ContentDigest::from_bytes([0x9c; 32]),
            causal_frontier: SessionCausalFrontier {
                through_sequence: GlobalSequence::new(self.ingested),
                event_time: None,
                digest: ContentDigest::from_bytes([0x8b; 32]),
            },
        })
    }
}

// ---------------------------------------------------------------------------
// Action binding: terminals fire on the run clock at an absolute deadline
// recorded when the action was submitted, so the pipeline's `select_biased!`
// can drop and re-create the event future without shifting the schedule.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeActionShared {
    pending: RefCell<VecDeque<(StableActionId, i64)>>,
    submitted: Cell<u64>,
    receivers: RefCell<Vec<ActionExecutionCancelReceiver>>,
    is_issuing_stopped: Cell<bool>,
    wake: tokio::sync::Notify,
    /// Accepted action submissions, recorded before the submitter returns so
    /// the controller can prove the terminal deadline has been installed.
    submitted_actions: RefCell<Vec<StableActionId>>,
    submission_wake: tokio::sync::Notify,
    /// Terminal receipts emitted by the driver, recorded before the receipt is
    /// returned to the pipeline so the test can synchronize a lifecycle cut.
    terminal_actions: RefCell<Vec<StableActionId>>,
    terminal_wake: tokio::sync::Notify,
}

struct FakeActionSubmitter {
    schema: DatasetActionSchema,
    shared: Rc<FakeActionShared>,
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for FakeActionSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        self.schema.clone()
    }

    async fn submit(
        &mut self,
        action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        let count = self.shared.submitted.get();
        let delay = if count == 0 {
            FIRST_TERMINAL_DELAY_NS
        } else {
            SECOND_TERMINAL_DELAY_NS
        };
        self.shared.submitted.set(count.saturating_add(1));
        let deadline = self.clock.now_ns().saturating_add(delay);
        let action_id = action.action().action_id();
        self.shared
            .pending
            .borrow_mut()
            .push_back((action_id, deadline));
        let (control, receiver) = action_execution_control();
        self.shared.receivers.borrow_mut().push(receiver);
        self.shared.submitted_actions.borrow_mut().push(action_id);
        self.shared.submission_wake.notify_waiters();
        self.shared.wake.notify_one();
        Ok(SubmittedAction {
            handle_id: ActionHandleId::new(count),
            control,
        })
    }
}

struct FakeActionDriver {
    shared: Rc<FakeActionShared>,
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl StreamingActionDriver for FakeActionDriver {
    async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
        loop {
            let front = self.shared.pending.borrow().front().copied();
            let Some((action_id, deadline)) = front else {
                self.shared.wake.notified().await;
                continue;
            };
            let remaining = deadline.saturating_sub(self.clock.now_ns());
            if remaining > 0 {
                // The entry stays queued across the wait, so a cancelled poll
                // resumes on the same absolute deadline.
                Rc::clone(&self.clock).sleep(remaining).await;
                continue;
            }
            self.shared.pending.borrow_mut().pop_front();
            self.shared.terminal_actions.borrow_mut().push(action_id);
            self.shared.terminal_wake.notify_waiters();
            return Ok(ActionExecutionEvent::Terminal(ActionTerminalReceipt {
                event: ActionEventIdentity {
                    action_id,
                    attempt_id: ActionAttemptId::from_bytes([0xad; 32]),
                    ownership_epoch: SessionOwnershipEpoch::new(0),
                    event_ordinal: 0,
                },
                disposition: ActionTerminalDisposition::Completed,
            }));
        }
    }

    async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
        let submitted = self.shared.submitted.get();
        Ok(ActionDrainReceipt {
            submitted,
            terminal: submitted,
            digest: ContentDigest::from_bytes([0xae; 32]),
        })
    }
}

struct FakeActionControl {
    shared: Rc<FakeActionShared>,
}

#[async_trait(?Send)]
impl StreamingActionDriverControlOps for FakeActionControl {
    fn stop_issuing(&self) {
        self.shared.is_issuing_stopped.set(true);
        self.shared.wake.notify_one();
    }

    fn cancel_pending(&self) {
        self.shared.wake.notify_one();
    }

    async fn cancel_inflight(&self) -> Result<ActionCancelReceipt, ActionExecutionError> {
        Ok(ActionCancelReceipt {
            cancelled: 0,
            digest: ContentDigest::from_bytes([0xaf; 32]),
        })
    }
}

fn fake_action_host(clock: &Rc<dyn Clock>) -> (StreamingActionHost, Rc<FakeActionShared>) {
    let schema = canonical_action_schema(DatasetActionKind::Request);
    let shared = Rc::new(FakeActionShared::default());
    let binding = PreparedStreamingActionBinding {
        submitter: Box::new(FakeActionSubmitter {
            schema: schema.clone(),
            shared: Rc::clone(&shared),
            clock: Rc::clone(clock),
        }),
        driver: Box::new(FakeActionDriver {
            shared: Rc::clone(&shared),
            clock: Rc::clone(clock),
        }),
        control: StreamingActionDriverControl::new(FakeActionControl {
            shared: Rc::clone(&shared),
        }),
    };
    let mut set = StreamingActionBindingSet::new();
    set.insert(binding).expect("single binding");
    let mut schemas = BTreeSet::new();
    schemas.insert(schema);
    let (host, _controls) =
        StreamingActionHost::new(run_identity(), &schemas, set, budget(8, 8192))
            .expect("bound action host");
    (host, shared)
}

// ---------------------------------------------------------------------------
// Placement: the real local policy, wrapped so the first action's admission
// must wait on a real route permit the test is holding.
// ---------------------------------------------------------------------------

struct ForcedRoutePlacement {
    inner: LocalStreamingPlacement,
}

impl StreamingPlacementPolicy for ForcedRoutePlacement {
    fn route_admission(
        &self,
        action: &ExecutableDatasetAction,
    ) -> Result<Option<PlacementRouteCharge>, PlacementError> {
        if action.action_id() != ACTION_A {
            return self.inner.route_admission(action);
        }
        Ok(Some(PlacementRouteCharge {
            session: action.session_key(),
            items: 1,
            bytes: 1,
        }))
    }

    fn install_route_reservation(
        &mut self,
        reservation: PlacementRouteReservation,
    ) -> Result<(), PlacementError> {
        self.inner.install_route_reservation(reservation)
    }

    fn place(
        &mut self,
        action: &ExecutableDatasetAction,
    ) -> Result<PlacementDecision, PlacementError> {
        self.inner.place(action)
    }

    fn observe_session_terminal(
        &mut self,
        session: StableSessionKey,
        ownership_epoch: SessionOwnershipEpoch,
        causal_frontier: &SessionCausalFrontier,
    ) -> Result<(), PlacementError> {
        self.inner
            .observe_session_terminal(session, ownership_epoch, causal_frontier)
    }

    fn installed_route_count(&self) -> usize {
        self.inner.installed_route_count()
    }
}

/// What the concurrent controller observed at each virtual-time checkpoint.
#[derive(Default)]
struct Observations {
    /// Whether the stalled action's content and its cross-layer parent were still
    /// resolvable at each check.
    is_present_while_stalled: Vec<bool>,
    is_parent_reachable_while_stalled: Vec<bool>,
    /// Builder layer a probe segment landed in at each check; strictly
    /// increasing proves freeze ticks fired between checks.
    probe_layers: Vec<u32>,
    /// Whether the first action and its cross-layer parent remained resolvable
    /// after admission was released but before its terminal receipt.
    is_action_a_submission_observed: Option<bool>,
    is_present_after_release_before_terminal: Option<bool>,
    is_parent_reachable_after_release_before_terminal: Option<bool>,
    /// Whether the action driver explicitly reported action A terminal before
    /// the post-terminal eviction checkpoint.
    is_action_a_terminal_observed: Option<bool>,
    /// Whether the first action and its cross-layer parent remained resolvable
    /// after its terminal receipt and a subsequent freeze tick.
    is_present_after_terminal: Option<bool>,
    is_parent_reachable_after_terminal: Option<bool>,
}

#[test]
fn open_streaming_action_retains_cross_layer_parent_until_terminal_before_eviction() {
    let clock = Rc::new(SimClock::new());
    let clock_handle: Rc<dyn Clock> = Rc::clone(&clock) as Rc<dyn Clock>;
    let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
    let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
    let parent_content = builder.borrow_mut().intern_raw(b"action-a-parent").unwrap();
    let parent = programs
        .borrow_mut()
        .node(
            None,
            &[PromptItem::Transcript(parent_content)],
            0,
            0,
            &*builder.borrow(),
        )
        .unwrap();
    let old_pair = builder
        .borrow_mut()
        .freeze_with_programs(&mut programs.borrow_mut())
        .unwrap();
    let child_content = builder
        .borrow_mut()
        .intern_raw(b"action-a-request-body")
        .unwrap();
    let request_a = programs
        .borrow_mut()
        .node(
            Some(parent),
            &[PromptItem::Transcript(child_content)],
            0,
            0,
            &*builder.borrow(),
        )
        .unwrap();
    assert_eq!(parent.layer(), 0);
    assert_eq!(request_a.layer(), 1);
    assert_eq!(
        programs.borrow().arena().node(request_a).unwrap().prefix,
        Some(parent)
    );
    assert_eq!(
        programs
            .borrow()
            .arena()
            .min_reachable_layer(request_a)
            .unwrap(),
        0
    );

    let route_budget = budget(1, 1);
    let request_b = Rc::new(Cell::new(None));
    let observations = Rc::new(RefCell::new(Observations::default()));

    let mut placement = local_placement_binding(8, route_budget.clone());
    placement.policy = Box::new(ForcedRoutePlacement {
        inner: LocalStreamingPlacement::new(),
    });

    let (action, action_shared) = fake_action_host(&clock_handle);
    let components = PreparedStreamingComponents {
        source: Box::new(FakeSource {
            snapshot: SourceSnapshotReceipt {
                digest: ContentDigest::from_bytes([0xbc; 32]),
            },
            emitted: 0,
        }),
        format: Box::new(FakeFormat {
            fragment_budget: budget(8, 8192),
            emitted: 0,
        }),
        session: Box::new(FakeSession {
            builder: Rc::clone(&builder),
            programs: Rc::clone(&programs),
            request_a,
            request_b: Rc::clone(&request_b),
            ingested: 0,
        }),
        action,
        placement,
        acquisition: AcquisitionBudget::new(budget(8, 8192), budget(8, 8192)),
    };

    let limits = StreamingPipelineLimits {
        decode_batch: aiperf_workloads::streaming::format::DecodeBatchBudget {
            max_fragments: 4,
            max_bytes: 4096,
        },
        max_actions: Some(2),
        max_pending_actions: 8,
        report_drain_interval_ns: 1_000_000_000,
        freeze_interval_ns: FREEZE_INTERVAL_NS,
    };

    let (stop_control, stop_receiver) = streaming_stop_channel();
    let (pipeline, _control) =
        StreamingPipeline::prepare(run_identity(), limits, components, stop_control)
            .expect("prepared pipeline");
    let pipeline = pipeline.with_store_builders(Rc::clone(&builder), Rc::clone(&programs));

    let controller_builder = Rc::clone(&builder);
    let controller_programs = Rc::clone(&programs);
    let controller_observations = Rc::clone(&observations);
    let controller_clock = Rc::clone(&clock_handle);

    let outcome = drive_sim_body(Rc::clone(&clock), async move {
        // Hold the run's only route permit, so the first action's
        // `reserve_route` is genuinely pending rather than merely slow.
        let held = route_budget
            .acquire(1, 1)
            .await
            .expect("test holds the only route permit");

        let controller = async move {
            for probe in 0..3u32 {
                Rc::clone(&controller_clock)
                    .sleep(2 * FREEZE_INTERVAL_NS)
                    .await;
                let handle = controller_builder
                    .borrow_mut()
                    .intern_raw(Bytes::from(format!("probe-{probe}")))
                    .expect("intern probe");
                let is_present = controller_programs.borrow().arena().node(request_a).is_ok();
                let action_parent = controller_programs
                    .borrow()
                    .arena()
                    .node(request_a)
                    .ok()
                    .and_then(|node| node.prefix);
                let is_parent_reachable = action_parent.is_some_and(|parent| {
                    controller_programs.borrow().arena().node(parent).is_ok()
                });
                let mut observed = controller_observations.borrow_mut();
                observed.probe_layers.push(handle.layer());
                observed.is_present_while_stalled.push(is_present);
                observed
                    .is_parent_reachable_while_stalled
                    .push(is_parent_reachable);
            }
            // Release the route permit, then wait for action A's successful
            // submission. `FakeActionSubmitter::submit` installs A's absolute
            // terminal deadline before it records this receipt, so the one-tick
            // liveness checkpoint below is unambiguously post-admission and
            // pre-terminal.
            drop(held);
            if !action_shared.submitted_actions.borrow().contains(&ACTION_A) {
                action_shared.submission_wake.notified().await;
            }
            controller_observations
                .borrow_mut()
                .is_action_a_submission_observed =
                Some(action_shared.submitted_actions.borrow().contains(&ACTION_A));
            // `FREEZE_INTERVAL_NS + POST_FREEZE_TICK_EPSILON_NS` places this
            // checkpoint strictly after the scheduler's next tick, rather than
            // racing it at the same virtual deadline, and before A's two-tick
            // terminal deadline.
            Rc::clone(&controller_clock)
                .sleep(FREEZE_INTERVAL_NS + POST_FREEZE_TICK_EPSILON_NS)
                .await;
            let pre_terminal_parent = controller_programs
                .borrow()
                .arena()
                .node(request_a)
                .ok()
                .and_then(|node| node.prefix);
            let pre_terminal_is_present = pre_terminal_parent.is_some();
            let pre_terminal_parent_is_reachable = pre_terminal_parent
                .is_some_and(|parent| controller_programs.borrow().arena().node(parent).is_ok());
            {
                let mut observed = controller_observations.borrow_mut();
                observed.is_present_after_release_before_terminal = Some(pre_terminal_is_present);
                observed.is_parent_reachable_after_release_before_terminal =
                    Some(pre_terminal_parent_is_reachable);
            }

            // The driver records a terminal receipt before it wakes this
            // checkpoint, making the lifecycle boundary explicit rather than
            // inferring it from elapsed virtual time.
            if !action_shared.terminal_actions.borrow().contains(&ACTION_A) {
                action_shared.terminal_wake.notified().await;
            }
            controller_observations
                .borrow_mut()
                .is_action_a_terminal_observed =
                Some(action_shared.terminal_actions.borrow().contains(&ACTION_A));

            // One further interval gives the post-terminal freeze tick a chance
            // to consume the watermark entry that the terminal receipt closed.
            Rc::clone(&controller_clock).sleep(FREEZE_INTERVAL_NS).await;
            let post_terminal_parent = controller_programs
                .borrow()
                .arena()
                .node(request_a)
                .ok()
                .and_then(|node| node.prefix);
            let post_terminal_is_present = post_terminal_parent.is_some();
            let post_terminal_parent_is_reachable = post_terminal_parent
                .is_some_and(|parent| controller_programs.borrow().arena().node(parent).is_ok());
            let mut observed = controller_observations.borrow_mut();
            observed.is_present_after_terminal = Some(post_terminal_is_present);
            observed.is_parent_reachable_after_terminal = Some(post_terminal_parent_is_reachable);
        };

        let phase = StreamingPhaseContext {
            clock: Rc::clone(&clock_handle),
            reporter: Box::new(reporter()),
            stop: stop_receiver,
        };
        let (outcome, ()) = futures::future::join(pipeline.run(phase), controller).await;
        outcome.expect("pipeline ran to a terminal outcome")
    });

    assert_eq!(
        outcome.terminal_reason,
        StreamingTerminalReason::ActionLimitReached,
        "both actions were admitted under the phase action limit"
    );

    let observed = observations.borrow();
    assert_eq!(
        observed.is_present_while_stalled.len(),
        3,
        "the controller must have completed every stalled-state check"
    );
    assert!(
        observed.is_present_while_stalled.iter().all(|is| *is),
        "an open action's cross-layer content must survive every freeze tick that \
         fires while its admission is stalled; observed {:?}",
        observed.is_present_while_stalled
    );
    assert!(
        observed
            .is_parent_reachable_while_stalled
            .iter()
            .all(|is| *is),
        "an open action must retain the cross-layer parent its content reaches \
         through every freeze tick; observed {:?}",
        observed.is_parent_reachable_while_stalled
    );
    assert!(
        observed
            .probe_layers
            .windows(2)
            .all(|pair| pair[0] < pair[1]),
        "freeze ticks must have fired between checks (probe layers advance); \
         observed {:?}",
        observed.probe_layers
    );
    assert_eq!(
        observed.is_action_a_submission_observed,
        Some(true),
        "action A must submit before the post-admission liveness checkpoint"
    );
    assert_eq!(
        observed.is_present_after_release_before_terminal,
        Some(true),
        "the post-release, pre-terminal freeze tick must retain action A's content"
    );
    assert_eq!(
        observed.is_parent_reachable_after_release_before_terminal,
        Some(true),
        "the post-release, pre-terminal freeze tick must retain action A's cross-layer parent"
    );
    assert_eq!(
        observed.is_action_a_terminal_observed,
        Some(true),
        "the action driver must explicitly report A terminal before eviction is checked"
    );
    assert_eq!(
        observed.is_present_after_terminal,
        Some(false),
        "the freeze tick after A terminal must evict action A's content"
    );
    assert_eq!(
        observed.is_parent_reachable_after_terminal,
        Some(false),
        "the freeze tick after A terminal must evict its cross-layer parent"
    );

    assert!(old_pair.programs.node(parent).is_ok());
    assert!(old_pair.store.node(parent_content).is_some());
    let request_b = request_b.get().expect("action B interned its content");
    assert!(
        request_b.layer() > request_a.layer(),
        "action B must pin a later layer than action A for the watermark to advance"
    );
    assert!(
        programs.borrow().arena().node(request_a).is_err(),
        "action A's content layer stays evicted after the run"
    );
    assert!(
        programs.borrow().arena().node(parent).is_err(),
        "the terminal action's cross-layer parent is evicted only after terminal"
    );
    assert!(
        programs.borrow().arena().node(request_b).is_ok(),
        "the layer that was pinned when eviction ran must not have been evicted"
    );
}
