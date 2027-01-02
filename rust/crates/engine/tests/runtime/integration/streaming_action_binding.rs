// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multiplexed action-host binding, ordering, and terminal-membership tests.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeSet,
    collections::VecDeque,
    rc::Rc,
};

use aiperf_core::segment_store::{
    LayeredSegmentBuilder,
    layered::StoreProgramSnapshot,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_workloads::streaming::{
    action::{
        ActionAdmissionReceipt, ActionCancelReceipt, ActionDrainReceipt, ActionEventIdentity,
        ActionExecutionCancelReceiver, ActionExecutionError, ActionExecutionEvent,
        ActionFailureCode, ActionFirstTokenReceipt, ActionHandleId, ActionTerminalDisposition,
        ActionTerminalReceipt, ActiveExecutionSet, DatasetActionSchema, OrderedDatasetAction,
        PreparedStreamingActionBinding, StreamingActionBindingSet, StreamingActionDriver,
        StreamingActionDriverControl, StreamingActionDriverControlOps, StreamingActionHost,
        StreamingActionSubmitter, SubmittedAction, action_execution_control,
        canonical_action_schema, session_state::SESSION_STATE_ACTION_SINK,
    },
    budget::{BudgetLimits, StreamingResourceBudget},
    identity::{
        ActionAttemptId, ContentDigest, GlobalSequence, ImmutableObjectIdentity,
        LogicalReplayRunId, SessionOwnershipEpoch, StableActionId, StableOrderKey,
        StableSessionKey,
    },
    progress::StreamRunIdentity,
    unit::{
        ActionContentLeaseSet, DatasetActionKind, DatasetActionV1, ExecutableDatasetAction,
        SessionFragmentLease, SessionRequestAction, SourcePosition, StateBudgetFailureCode,
        UnitProvenance,
    },
};
use async_trait::async_trait;

fn budget(max_items: usize, max_bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items,
        max_bytes,
    })
    .expect("valid limits")
}

fn run() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x31; 32]))
}

async fn request_action(
    content_budget: &StreamingResourceBudget,
    action_id: StableActionId,
) -> (ExecutableDatasetAction, StoreProgramSnapshot) {
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::default();
    let wire = segments
        .intern_raw(br#"{"role":"user","content":"request"}"#)
        .unwrap();
    let request = programs
        .node(None, &[PromptItem::Transcript(wire)], 0, 0, &segments)
        .unwrap();
    let pair = segments.freeze_with_programs(&mut programs).unwrap();
    // ProgramId is Copy and retained_allocation_bytes returns 0 for Request.
    let charge = 64;
    let fragment = SessionFragmentLease::try_from(
        content_budget
            .acquire(1, charge)
            .await
            .expect("content charge"),
    )
    .expect("one-item fragment");
    let action = ExecutableDatasetAction::new(
        action_id,
        StableSessionKey::from_bytes([2; 32]),
        Default::default(),
        None,
        StableOrderKey::from_bytes([3; 32]),
        SourcePosition::new(4),
        UnitProvenance {
            source_partition: ImmutableObjectIdentity::from_bytes([5; 32]),
            source_position: SourcePosition::new(4),
            format_semantic_digest: ContentDigest::from_bytes([6; 32]),
        },
        DatasetActionV1::Request(SessionRequestAction {
            request,
            request_token_limits: None,
        }),
        ActionContentLeaseSet::from_retained(fragment.into_retained()),
    )
    .expect("fully charged action");
    (action, pair)
}

/// Event queue shared by the fake submitter, driver, control, and test emitter.
#[derive(Debug, Default)]
struct FakeShared {
    events: RefCell<VecDeque<ActionExecutionEvent>>,
    submitted: RefCell<Vec<StableActionId>>,
    receivers: RefCell<Vec<ActionExecutionCancelReceiver>>,
    is_issuing_stopped: RefCell<bool>,
    submission_error: Cell<Option<ActionExecutionError>>,
    pause_next_submission: Cell<bool>,
    wake: tokio::sync::Notify,
}

#[derive(Debug)]
struct FakeSubmitter {
    schema: DatasetActionSchema,
    shared: Rc<FakeShared>,
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for FakeSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        self.schema.clone()
    }

    async fn submit(
        &mut self,
        action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        if *self.shared.is_issuing_stopped.borrow() {
            return Err(ActionExecutionError::action(ActionFailureCode::Cancelled));
        }
        if let Some(error) = self.shared.submission_error.take() {
            return Err(error);
        }
        if self.shared.pause_next_submission.replace(false) {
            std::future::pending::<()>().await;
        }
        let action_id = action.action().action_id();
        self.shared.submitted.borrow_mut().push(action_id);
        let (control, receiver) = action_execution_control();
        self.shared.receivers.borrow_mut().push(receiver);
        Ok(SubmittedAction {
            handle_id: ActionHandleId::new(self.shared.submitted.borrow().len() as u64),
            control,
        })
    }
}

#[derive(Debug)]
struct FakeDriver {
    shared: Rc<FakeShared>,
}

#[async_trait(?Send)]
impl StreamingActionDriver for FakeDriver {
    async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
        loop {
            if let Some(event) = self.shared.events.borrow_mut().pop_front() {
                return Ok(event);
            }
            self.shared.wake.notified().await;
        }
    }

    async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
        Ok(ActionDrainReceipt {
            submitted: self.shared.submitted.borrow().len() as u64,
            terminal: self.shared.submitted.borrow().len() as u64,
            digest: ContentDigest::from_bytes([0x7a; 32]),
        })
    }
}

#[derive(Debug)]
struct FakeControl {
    shared: Rc<FakeShared>,
}

#[async_trait(?Send)]
impl StreamingActionDriverControlOps for FakeControl {
    fn stop_issuing(&self) {
        *self.shared.is_issuing_stopped.borrow_mut() = true;
        self.shared.wake.notify_one();
    }

    fn cancel_pending(&self) {
        self.shared.events.borrow_mut().clear();
        self.shared.wake.notify_one();
    }

    async fn cancel_inflight(&self) -> Result<ActionCancelReceipt, ActionExecutionError> {
        Ok(ActionCancelReceipt {
            cancelled: 0,
            digest: ContentDigest::from_bytes([0x7b; 32]),
        })
    }
}

/// Test-side handle that drives the fake binding's event stream.
struct FakeEmitter {
    shared: Rc<FakeShared>,
}

impl FakeEmitter {
    fn identity(action_id: StableActionId, event_ordinal: u64) -> ActionEventIdentity {
        ActionEventIdentity {
            action_id,
            attempt_id: ActionAttemptId::from_bytes([0x41; 32]),
            ownership_epoch: SessionOwnershipEpoch::new(0),
            event_ordinal,
        }
    }

    fn emit(&self, event: ActionExecutionEvent) {
        self.shared.events.borrow_mut().push_back(event);
        self.shared.wake.notify_one();
    }

    fn admitted(&self, action_id: StableActionId, ordinal: u64) {
        self.emit(ActionExecutionEvent::Admitted(ActionAdmissionReceipt {
            event: Self::identity(action_id, ordinal),
        }));
    }

    fn first_token(&self, action_id: StableActionId, ordinal: u64) {
        self.emit(ActionExecutionEvent::FirstToken(ActionFirstTokenReceipt {
            event: Self::identity(action_id, ordinal),
        }));
    }

    fn terminal(&self, action_id: StableActionId, ordinal: u64) {
        self.emit(ActionExecutionEvent::Terminal(ActionTerminalReceipt {
            event: Self::identity(action_id, ordinal),
            disposition: ActionTerminalDisposition::Completed,
        }));
    }
}

fn fake_binding(schema: DatasetActionSchema) -> (PreparedStreamingActionBinding, FakeEmitter) {
    let shared = Rc::new(FakeShared::default());
    let binding = PreparedStreamingActionBinding {
        submitter: Box::new(FakeSubmitter {
            schema,
            shared: Rc::clone(&shared),
        }),
        driver: Box::new(FakeDriver {
            shared: Rc::clone(&shared),
        }),
        control: StreamingActionDriverControl::new(FakeControl {
            shared: Rc::clone(&shared),
        }),
    };
    (binding, FakeEmitter { shared })
}

fn request_schema_set() -> BTreeSet<DatasetActionSchema> {
    let mut schemas = BTreeSet::new();
    schemas.insert(canonical_action_schema(DatasetActionKind::Request));
    schemas
}

fn fake_action_host(
    active: StreamingResourceBudget,
) -> (
    StreamingActionHost,
    FakeEmitter,
    StreamingActionDriverControl,
) {
    let schema = canonical_action_schema(DatasetActionKind::Request);
    let (binding, emitter) = fake_binding(schema.clone());
    let mut set = StreamingActionBindingSet::new();
    set.insert(binding).expect("first binding");
    let (host, controls) =
        StreamingActionHost::new(run(), &request_schema_set(), set, active).expect("bound host");
    let control = controls.get(&schema).expect("control for schema").clone();
    (host, emitter, control)
}

#[tokio::test(flavor = "current_thread")]
async fn accepted_actions_have_one_terminal_receipt_in_event_order() {
    let content = budget(4, 4096);
    let (mut host, emitter, _control) = fake_action_host(budget(8, 8192));
    let action_id = StableActionId::from_bytes([0x11; 32]);
    let (action, _snapshot_pin) = request_action(&content, action_id).await;

    let sequence = host.submit(action).await.expect("submitted");
    assert_eq!(sequence, GlobalSequence::new(0));

    emitter.admitted(action_id, 0);
    emitter.first_token(action_id, 1);
    emitter.terminal(action_id, 2);

    let batch = host.drain_events().await.expect("drained");
    assert_eq!(batch.ordinals(), vec![0, 1, 2]);
    assert_eq!(host.terminal_membership(action_id), 1);
    assert!(host.active().is_empty());

    let membership = host
        .checked_terminal_membership(action_id)
        .expect("finalized membership");
    assert_eq!(membership.sequence(), GlobalSequence::new(0));
    assert_eq!(membership.action_id(), action_id);

    let mut finalized = host.take_finalized(action_id).expect("finalized execution");
    let receipt = finalized
        .take_terminal_receipt()
        .expect("terminal receipt moves with its charge");
    assert_eq!(receipt.receipt().event.event_ordinal, 2);
    assert!(finalized.take_terminal_receipt().is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn capacity_refusal_happens_before_binding_submission() {
    let content = budget(4, 4096);
    let active = budget(3, 8192);
    let (mut host, emitter, _control) = fake_action_host(active.clone());
    let first_id = StableActionId::from_bytes([0x21; 32]);
    let second_id = StableActionId::from_bytes([0x22; 32]);
    let refused_id = StableActionId::from_bytes([0x23; 32]);
    let (first_action, _first_snapshot) = request_action(&content, first_id).await;
    let (second_action, _second_snapshot) = request_action(&content, second_id).await;
    let (refused_action, _refused_snapshot) = request_action(&content, refused_id).await;
    let (retry_action, _retry_snapshot) = request_action(&content, refused_id).await;

    assert_eq!(
        host.submit(first_action).await.expect("first submission"),
        GlobalSequence::new(0)
    );
    assert_eq!(
        host.submit(second_action).await.expect("second submission"),
        GlobalSequence::new(1)
    );
    let capacity_blocker = active.try_acquire(1, 1).expect("fill final active slot");
    assert_eq!(
        host.submit(refused_action)
            .await
            .expect_err("active capacity is full"),
        ActionExecutionError::StateBudget(StateBudgetFailureCode::ItemCapacity)
    );

    assert_eq!(
        emitter.shared.submitted.borrow().as_slice(),
        &[first_id, second_id],
        "a refused action must not reach the endpoint binding"
    );
    assert_eq!(host.active().len(), 2);

    drop(capacity_blocker);
    assert_eq!(
        host.submit(retry_action).await.expect("retry submission"),
        GlobalSequence::new(2),
        "a refused action must not consume its sequence"
    );
    assert_eq!(
        emitter.shared.submitted.borrow().as_slice(),
        &[first_id, second_id, refused_id],
        "the retry must reach the endpoint binding exactly once"
    );
    assert_eq!(host.active().len(), 3);
    host.cancel_and_join().await.expect("binding cleanup");
}

#[tokio::test(flavor = "current_thread")]
async fn submission_error_releases_reservation_and_sequence() {
    let content = budget(4, 4096);
    let active = budget(1, 8192);
    let (mut host, emitter, _control) = fake_action_host(active.clone());
    let action_id = StableActionId::from_bytes([0x24; 32]);
    let (failed_action, _failed_snapshot) = request_action(&content, action_id).await;
    let (retry_action, _retry_snapshot) = request_action(&content, action_id).await;
    emitter
        .shared
        .submission_error
        .set(Some(ActionExecutionError::action(
            ActionFailureCode::Dispatch,
        )));

    assert_eq!(
        host.submit(failed_action)
            .await
            .expect_err("injected submission failure"),
        ActionExecutionError::Action(ActionFailureCode::Dispatch)
    );
    assert!(host.active().is_empty());
    assert_eq!(active.snapshot().used_items, 0);
    assert!(emitter.shared.submitted.borrow().is_empty());

    assert_eq!(
        host.submit(retry_action).await.expect("retry submission"),
        GlobalSequence::new(0),
        "a failed submission must release capacity and preserve its sequence"
    );
    assert_eq!(host.active().len(), 1);
    assert_eq!(active.snapshot().used_items, 1);
    assert_eq!(emitter.shared.submitted.borrow().as_slice(), &[action_id]);
    host.cancel_and_join().await.expect("binding cleanup");
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_submission_releases_reservation_and_sequence() {
    let content = budget(4, 4096);
    let active = budget(1, 8192);
    let (mut host, emitter, _control) = fake_action_host(active.clone());
    let action_id = StableActionId::from_bytes([0x25; 32]);
    let (cancelled_action, _cancelled_snapshot) = request_action(&content, action_id).await;
    let (retry_action, _retry_snapshot) = request_action(&content, action_id).await;
    emitter.shared.pause_next_submission.set(true);

    let mut submission = Box::pin(host.submit(cancelled_action));
    assert!(futures::poll!(submission.as_mut()).is_pending());
    assert_eq!(
        active.snapshot().used_items,
        1,
        "the pending submission holds its active reservation"
    );
    drop(submission);

    assert!(host.active().is_empty());
    assert_eq!(
        active.snapshot().used_items,
        0,
        "dropping the submission future must release its reservation"
    );
    assert!(emitter.shared.submitted.borrow().is_empty());
    assert_eq!(
        host.submit(retry_action).await.expect("retry submission"),
        GlobalSequence::new(0),
        "a cancelled submission must release capacity and preserve its sequence"
    );
    assert_eq!(host.active().len(), 1);
    assert_eq!(active.snapshot().used_items, 1);
    assert_eq!(emitter.shared.submitted.borrow().as_slice(), &[action_id]);
    host.cancel_and_join().await.expect("binding cleanup");
}

#[tokio::test(flavor = "current_thread")]
async fn binding_map_must_cover_every_emitted_schema_exactly_once() {
    let missing = StreamingActionHost::new(
        run(),
        &request_schema_set(),
        StreamingActionBindingSet::new(),
        budget(4, 4096),
    );
    assert!(matches!(
        missing.err(),
        Some(ActionExecutionError::Action(
            ActionFailureCode::MissingBinding
        ))
    ));

    let schema = canonical_action_schema(DatasetActionKind::Request);
    let mut set = StreamingActionBindingSet::new();
    set.insert(fake_binding(schema.clone()).0).expect("first");
    let duplicate = set.insert(fake_binding(schema).0);
    assert!(matches!(
        duplicate.err(),
        Some(ActionExecutionError::Action(
            ActionFailureCode::DuplicateBinding
        ))
    ));

    let mut unexpected = StreamingActionBindingSet::new();
    unexpected
        .insert(fake_binding(canonical_action_schema(DatasetActionKind::Request)).0)
        .expect("request binding");
    unexpected
        .insert(fake_binding(canonical_action_schema(DatasetActionKind::GraphNode)).0)
        .expect("graph binding");
    let error = StreamingActionHost::new(run(), &request_schema_set(), unexpected, budget(4, 4096));
    assert!(matches!(
        error.err(),
        Some(ActionExecutionError::Action(
            ActionFailureCode::UnexpectedBinding
        ))
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn active_set_refuses_replayed_ordinals_and_second_terminals() {
    let mut active = ActiveExecutionSet::new(budget(8, 8192));
    let action_id = StableActionId::from_bytes([0x12; 32]);
    let (control, _receiver) = action_execution_control();
    active.reserve(action_id).expect("reserved").admit(
        GlobalSequence::new(0),
        SubmittedAction {
            handle_id: ActionHandleId::new(0),
            control,
        },
    );

    active.observe_event(action_id, 0).expect("first event");
    assert!(matches!(
        active.observe_event(action_id, 0).err(),
        Some(ActionExecutionError::Action(ActionFailureCode::EventOrder))
    ));
    assert!(matches!(
        active
            .observe_event(StableActionId::from_bytes([0x99; 32]), 0)
            .err(),
        Some(ActionExecutionError::Action(
            ActionFailureCode::UnknownAction
        ))
    ));

    let terminal = ActionTerminalReceipt {
        event: FakeEmitter::identity(action_id, 1),
        disposition: ActionTerminalDisposition::Completed,
    };
    active
        .finish(action_id, terminal.clone())
        .expect("one terminal");
    assert!(matches!(
        active.finish(action_id, terminal).err(),
        Some(ActionExecutionError::Action(
            ActionFailureCode::DuplicateTerminal
        ))
    ));
}

#[test]
fn session_state_sink_executes_no_endpoint() {
    assert_eq!(SESSION_STATE_ACTION_SINK.id, "session_state");
    assert!(SESSION_STATE_ACTION_SINK.transport_ids.is_empty());
    assert!(SESSION_STATE_ACTION_SINK.endpoint_kinds.is_empty());
    assert!(SESSION_STATE_ACTION_SINK.supports_virtual_clock);
    for kind in [
        DatasetActionKind::Request,
        DatasetActionKind::GraphNode,
        DatasetActionKind::SessionTerminal,
    ] {
        assert!(
            SESSION_STATE_ACTION_SINK
                .accepted_schemas
                .contains(&canonical_action_schema(kind).as_str()),
            "descriptor must advertise every canonical schema"
        );
    }
}
