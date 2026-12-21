// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint-executing streaming action binding over the scheduled issuer.
//!
//! One `aiperf.action.request.v1` action becomes one request submitted through
//! [`ScheduledRuntime`]. This is the binding that makes the streaming plane
//! actually reach an inference endpoint; every other registered binding either
//! resolves state locally or refuses.
//!
//! The dispatch lifecycle is translated into `ActionExecutionEvent`s at the
//! callbacks the scheduled runtime already exposes — the first-token hook and
//! the completion handler — so no per-token hook, allocation, or lock is added
//! to the hot path. TTFT is the first token observation, exactly as the
//! transport-neutral dispatch seam defines it.
//!
//! Three facts drive the shape of this module:
//!
//! - `issue_turn_internal` applies no concurrency ceiling of its own, so the
//!   bound belongs to whoever drives the runtime. This binding uses the same
//!   awaiting [`SlotPool`] every other workload uses rather than a private
//!   ceiling, so a saturated bound parks the caller instead of failing the run,
//!   and admission stays observable and resizable through the shared primitive.
//! - `issue_turn_*` returning `false` is an ordinary *drop*, not an error. It
//!   becomes [`ActionTerminalDisposition::Dropped`] so every accepted action
//!   still has exactly one terminal receipt and an ordinary stop condition
//!   never becomes a workload failure.
//! - The event queue is a `VecDeque` whose capacity is bounded by construction:
//!   each accepted action emits at most admitted, first-token, and terminal, so
//!   the queue can never exceed `max_active_actions * MAX_EVENTS_PER_ACTION`.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::value::RawValue;

use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::segment_store::materialize::build_message_body_from_wires;
use aiperf_workloads::adaptive::SlotPool;
use bytes::Bytes;
use {
    aiperf_core::segment_store::ContentKind, aiperf_core::segment_store::LayeredSegmentBuilder,
    aiperf_core::segment_store::SegmentStore,
};
use {
    aiperf_core::segment_store::program::ByteView,
    aiperf_core::segment_store::program::ProgramArena,
    aiperf_core::segment_store::program::ProgramId,
    aiperf_core::segment_store::program::TranscriptVisitor,
    aiperf_core::segment_store::program::visit_transcript,
};
use {
    aiperf_workloads::streaming::action::ActionAdmissionReceipt,
    aiperf_workloads::streaming::action::ActionCancelReceipt,
    aiperf_workloads::streaming::action::ActionDrainReceipt,
    aiperf_workloads::streaming::action::ActionEventIdentity,
    aiperf_workloads::streaming::action::ActionExecutionError,
    aiperf_workloads::streaming::action::ActionExecutionEvent,
    aiperf_workloads::streaming::action::ActionFailureCode,
    aiperf_workloads::streaming::action::ActionFirstTokenReceipt,
    aiperf_workloads::streaming::action::ActionHandleId,
    aiperf_workloads::streaming::action::ActionPlacement,
    aiperf_workloads::streaming::action::ActionResultRetention,
    aiperf_workloads::streaming::action::ActionTerminalDisposition,
    aiperf_workloads::streaming::action::ActionTerminalReceipt,
    aiperf_workloads::streaming::action::DatasetActionSchema,
    aiperf_workloads::streaming::action::EndpointRetrySafety,
    aiperf_workloads::streaming::action::OrderedDatasetAction,
    aiperf_workloads::streaming::action::PreparedStreamingActionBinding,
    aiperf_workloads::streaming::action::StreamingActionDriver,
    aiperf_workloads::streaming::action::StreamingActionDriverControl,
    aiperf_workloads::streaming::action::StreamingActionDriverControlOps,
    aiperf_workloads::streaming::action::StreamingActionSinkDescriptor,
    aiperf_workloads::streaming::action::StreamingActionSinkFactory,
    aiperf_workloads::streaming::action::StreamingActionSinkPrepareContext,
    aiperf_workloads::streaming::action::StreamingActionSubmitter,
    aiperf_workloads::streaming::action::SubmittedAction,
    aiperf_workloads::streaming::action::ValidatedStreamingActionSinkConfig,
    aiperf_workloads::streaming::action::action_execution_control,
    aiperf_workloads::streaming::action::canonical_action_schema,
};
use {
    aiperf_workloads::streaming::identity::ActionAttemptId,
    aiperf_workloads::streaming::identity::ContentDigest,
    aiperf_workloads::streaming::identity::RunIncarnationId,
    aiperf_workloads::streaming::identity::SessionOwnershipEpoch,
    aiperf_workloads::streaming::identity::StableActionId,
};
use {
    aiperf_workloads::streaming::unit::DatasetActionKind,
    aiperf_workloads::streaming::unit::DatasetActionV1,
    aiperf_workloads::streaming::unit::EventTimeUtc,
};

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use {
    aiperf_workloads::multiturn::AuthoredTurn, aiperf_workloads::multiturn::AuthoredTurnStamp,
    aiperf_workloads::multiturn::authored_turn,
};

/// Maximum events one accepted action can emit: admitted, first token, terminal.
const MAX_EVENTS_PER_ACTION: usize = 3;

/// Fallback output-token cap for shadow-replay actions without recorded limits,
/// applied identically to the wire body and the measured turn. Recorded limits
/// use the same pairing: a transport that honors the measured request (dry_run
/// fabricates exactly `requested_output_length` tokens) must produce the content
/// the wire body permits. A zero cap completes contentless, which the metrics
/// contract classifies as `Outcome::Empty` — an error, not a success.
const SHADOW_REPLAY_MAX_OUTPUT_TOKENS: usize = 100;

fn is_before_deadline(now_ns: i64, deadline_ns: Option<i64>) -> bool {
    deadline_ns.is_none_or(|deadline_ns| now_ns < deadline_ns)
}

/// Mapping from recorded event time onto the issuer's monotonic timeline.
#[derive(Clone, Copy, Debug)]
pub enum ReplaySchedule {
    /// Preserve offsets from the first emitted action within an optional duration.
    Relative { duration_ns: Option<i64> },
    /// Preserve recorded UTC instants through one run-local UTC anchor.
    Absolute(UtcMonotonicAnchor),
}

/// Registry metadata for the endpoint-executing action binding.
pub static SCHEDULED_REQUEST_ACTION_SINK: StreamingActionSinkDescriptor =
    StreamingActionSinkDescriptor {
        id: "scheduled_request",
        description: "Issue one streaming action through the scheduled request issuer",
        accepted_schemas: &["aiperf.action.request.v1", "aiperf.action.graph_node.v1"],
        transport_ids: &["http", "grpc", "dry_run"],
        endpoint_kinds: &["llm", "kserve"],
        retention: ActionResultRetention::StreamingTerminal,
        placement: ActionPlacement::WorkerLocal,
        supports_virtual_clock: true,
        // Reaching a real endpoint means a retry duplicates measured load. The
        // binding proves nothing about duplicate rejection at the target, so a
        // nonzero authored endpoint retry limit is refused.
        endpoint_retry_safety: EndpointRetrySafety::Unproven,
    };

/// Authored configuration accepted by the endpoint-executing sink.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct AuthoredScheduledRequestConfig {
    /// Maximum concurrently in-flight actions this binding admits.
    max_active_actions: usize,
    /// Maximum bytes of normalized endpoint reply retained per action.
    max_update_bytes: usize,
    /// Whether the endpoint should stream its response.
    is_streaming: bool,
}

impl Default for AuthoredScheduledRequestConfig {
    fn default() -> Self {
        Self {
            max_active_actions: 64,
            max_update_bytes: 1 << 16,
            is_streaming: true,
        }
    }
}

/// Startup-validated configuration bound to one exact schema.
///
/// Public because it is the factory's validate/prepare boundary type; its
/// fields stay private so the only way to obtain one is to pass validation.
#[derive(Clone, Debug)]
pub struct ValidatedScheduledRequestConfig {
    schema: DatasetActionSchema,
    max_active_actions: usize,
    is_streaming: bool,
}

/// Per-action state retained between submit and terminal.
#[derive(Debug)]
struct ActiveScheduledAction {
    attempt_id: ActionAttemptId,
    ownership_epoch: SessionOwnershipEpoch,
    next_event_ordinal: u64,
    cancellation: tokio_util::sync::CancellationToken,
}

/// Bounded event queue and in-flight map shared by the three binding halves.
///
/// Single-threaded on purpose: the binding runs inside one worker's `LocalSet`,
/// so `Cell`/`RefCell` are the correct primitives and a lock would be overhead
/// on the request path.
#[derive(Debug)]
struct ScheduledRequestShared {
    binding_digest: ContentDigest,
    incarnation: RunIncarnationId,
    events: RefCell<VecDeque<ActionExecutionEvent>>,
    inflight: RefCell<BTreeMap<StableActionId, ActiveScheduledAction>>,
    submitted: Cell<u64>,
    terminal: Cell<u64>,
    cancelled: Cell<u64>,
    is_issuing_stopped: Cell<bool>,
    wake: tokio::sync::Notify,
    // A worker-local registration survives cancellation of `next_event`'s
    // borrowing future. Notify remains separate for drain/cancel joiners.
    event_waker: RefCell<Option<std::task::Waker>>,
}

impl ScheduledRequestShared {
    fn new(
        binding_digest: ContentDigest,
        incarnation: RunIncarnationId,
        max_active_actions: usize,
    ) -> Self {
        Self {
            binding_digest,
            incarnation,
            events: RefCell::new(VecDeque::with_capacity(
                max_active_actions.saturating_mul(MAX_EVENTS_PER_ACTION),
            )),
            inflight: RefCell::new(BTreeMap::new()),
            submitted: Cell::new(0),
            terminal: Cell::new(0),
            cancelled: Cell::new(0),
            is_issuing_stopped: Cell::new(false),
            wake: tokio::sync::Notify::new(),
            event_waker: RefCell::new(None),
        }
    }

    /// Reserve the next event ordinal for an action still in flight.
    ///
    /// Returns the identity the event must carry, or `None` when the action is
    /// already terminal — a late hook firing after terminal is dropped rather
    /// than emitted out of order.
    fn next_identity(&self, action_id: StableActionId) -> Option<ActionEventIdentity> {
        let mut inflight = self.inflight.borrow_mut();
        let active = inflight.get_mut(&action_id)?;
        let event_ordinal = active.next_event_ordinal;
        active.next_event_ordinal = event_ordinal.checked_add(1)?;
        Some(ActionEventIdentity {
            action_id,
            attempt_id: active.attempt_id,
            ownership_epoch: active.ownership_epoch,
            event_ordinal,
        })
    }

    fn push_event(&self, event: ActionExecutionEvent) {
        self.events.borrow_mut().push_back(event);
        if let Some(waker) = self.event_waker.borrow_mut().take() {
            waker.wake();
        }
        self.wake.notify_one();
    }

    /// Emit the unique terminal receipt for `action_id`, if it is still live.
    fn push_terminal(&self, action_id: StableActionId, disposition: ActionTerminalDisposition) {
        let Some(event) = self.next_identity(action_id) else {
            return;
        };
        self.inflight.borrow_mut().remove(&action_id);
        self.push_event(ActionExecutionEvent::Terminal(ActionTerminalReceipt {
            event,
            disposition,
        }));
    }

    fn attempt_id(&self, action_id: StableActionId) -> ActionAttemptId {
        aiperf_workloads::streaming::identity::attempt_id(action_id, self.incarnation, 0)
    }

    fn digest(&self, domain: &[u8]) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain);
        hasher.update(self.binding_digest.as_bytes());
        hasher.update(&self.submitted.get().to_le_bytes());
        hasher.update(&self.terminal.get().to_le_bytes());
        ContentDigest::from_bytes(*hasher.finalize().as_bytes())
    }
}

/// Submission half: wrap one action's request bytes and issue them.
struct ScheduledRequestSubmitter {
    schema: DatasetActionSchema,
    shared: Rc<ScheduledRequestShared>,
    runtime: Rc<ScheduledRuntime>,
    endpoint: TurnEndpoint,
    /// The bound prepared endpoint's request headers.
    request_headers: aiperf_core::model::exchange::headers::HeaderList,
    model: Option<String>,
    is_streaming: bool,
    next_handle: u64,
    /// Content writer paired with the shared transcript-program writer.
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    /// Concurrency bound for in-flight actions.
    ///
    /// This is the same awaiting limiter every other workload uses (see
    /// `SingleTurnDatasetWorkload::execute`), not a binding-private ceiling: a
    /// saturated pool parks the caller until a dispatch completes and drops its
    /// guard. `issue_turn_internal` applies no ceiling of its own, so the bound
    /// belongs to whoever drives the runtime — but it belongs to the *shared*
    /// primitive, so admission is observable through `ConcurrencyStats` and
    /// resizable by the adaptive actuators.
    slots: Rc<SlotPool>,
    session_lifecycle:
        Option<Rc<crate::request::streaming_session_lifecycle::StreamingSessionLifecycle>>,
    replay_schedule: ReplaySchedule,
    relative_origin: Cell<Option<EventTimeUtc>>,
    relative_start_ns: Cell<Option<i64>>,
}

impl std::fmt::Debug for ScheduledRequestSubmitter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ScheduledRequestSubmitter")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl ScheduledRequestSubmitter {
    fn scheduled_ns(&self, event_time: Option<EventTimeUtc>) -> (i64, Option<i64>) {
        match self.replay_schedule {
            ReplaySchedule::Relative { duration_ns } => {
                let start_ns = self.relative_start_ns.get().unwrap_or_else(|| {
                    let start_ns = self.runtime.now_ns();
                    self.relative_start_ns.set(Some(start_ns));
                    start_ns
                });
                let offset_ns = event_time.map_or(0, |event_time| {
                    let origin = self.relative_origin.get().unwrap_or_else(|| {
                        self.relative_origin.set(Some(event_time));
                        event_time
                    });
                    event_time.get().saturating_sub(origin.get())
                });
                (
                    start_ns.saturating_add(offset_ns),
                    duration_ns.map(|duration_ns| start_ns.saturating_add(duration_ns)),
                )
            }
            ReplaySchedule::Absolute(anchor) => (
                event_time.map_or_else(
                    || self.runtime.now_ns(),
                    |event_time| {
                        anchor
                            .monotonic_ns
                            .saturating_add(event_time.get().saturating_sub(anchor.utc_ns))
                    },
                ),
                None,
            ),
        }
    }
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for ScheduledRequestSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        self.schema.clone()
    }

    async fn submit(
        &mut self,
        action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        if self.shared.is_issuing_stopped.get() {
            return Err(ActionExecutionError::action(ActionFailureCode::Cancelled));
        }
        let (scheduled_ns, deadline_ns) = self.scheduled_ns(action.action().event_time());
        let is_due = self
            .runtime
            .wait_until_or_stop_before(scheduled_ns, deadline_ns)
            .await;
        // Park until a slot frees rather than refusing. Refusing would return
        // `Dispatch`, which the pipeline `?`-propagates, so saturating the bound
        // would terminate the whole run instead of applying the backpressure
        // `overload.mode` declares. The guard is released in the completion
        // handler, so a dispatch task frees the slot without needing the
        // pipeline loop to make progress.
        let slot = if is_due {
            let slot = self.slots.acquire().await;
            is_before_deadline(self.runtime.now_ns(), deadline_ns).then_some(slot)
        } else {
            None
        };
        let should_issue = is_due && slot.is_some();

        let action_id = action.action().action_id();
        let session_key = *action.action().session_key().as_bytes();
        let session_id = hex_identity(action.action().session_key().as_bytes());
        // GraphNode carries the same program-root semantics as Request;
        // node_key is bookkeeping for
        // agent_graph's own readiness tracking and plays no role here.
        let (request_handle, request_token_limits) = match action.action().payload() {
            DatasetActionV1::Request(request) => (request.request, request.request_token_limits),
            DatasetActionV1::GraphNode(node) => (node.request, None),
            _ => {
                return Err(ActionExecutionError::action(
                    ActionFailureCode::MissingBinding,
                ));
            }
        };
        let snapshot = self
            .builder
            .borrow_mut()
            .freeze_with_programs(&mut self.programs.borrow_mut())
            .map_err(|_| ActionExecutionError::action(ActionFailureCode::Dispatch))?;
        let (messages, input_length) =
            resolve_transcript(snapshot.store.as_ref(), &snapshot.programs, request_handle)
                .map_err(|_| ActionExecutionError::action(ActionFailureCode::Dispatch))?;
        let max_output_tokens = request_token_limits
            .and_then(|limits| limits.max_tokens)
            .map_or(SHADOW_REPLAY_MAX_OUTPUT_TOKENS, |max_tokens| {
                max_tokens as usize
            });
        let mut overrides = Overrides::new();
        overrides.set_stream(self.is_streaming);
        overrides.set_max_tokens("max_tokens", max_output_tokens as u32);
        if let Some(min_tokens) = request_token_limits.and_then(|limits| limits.min_tokens) {
            overrides.insert("min_tokens", serde_json::Value::from(min_tokens));
        }
        if let Some(ref model) = self.model {
            overrides.set_model(model.clone());
        }
        let request_body = Some(RequestBody::Wire(
            build_message_body_from_wires(&messages, &overrides)
                .map_err(|_| ActionExecutionError::action(ActionFailureCode::Dispatch))?,
        ));

        let session_request = if should_issue {
            self.session_lifecycle
                .as_ref()
                .map(|owner| owner.begin(action.action().session_key(), action_id))
                .transpose()?
        } else {
            None
        };
        let is_issued = session_request
            .as_ref()
            .map(|request| request.is_issued.clone());
        let cancellation = session_request
            .as_ref()
            .map_or_else(tokio_util::sync::CancellationToken::new, |request| {
                request.cancellation.clone()
            });
        let attempt_id = self.shared.attempt_id(action_id);
        let identity_mint = self.runtime.identity_mint();
        let request_uuid = identity_mint
            .borrow_mut()
            .mint_streaming_action(action_id.as_bytes(), attempt_id.as_bytes(), &session_key)
            .map_err(|error| {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                ActionExecutionError::action(ActionFailureCode::DuplicateTerminal)
            })?;
        if self
            .shared
            .inflight
            .borrow_mut()
            .insert(
                action_id,
                ActiveScheduledAction {
                    attempt_id,
                    ownership_epoch: SessionOwnershipEpoch::new(0),
                    next_event_ordinal: 0,
                    cancellation: cancellation.clone(),
                },
            )
            .is_some()
        {
            return Err(ActionExecutionError::action(
                ActionFailureCode::DuplicateTerminal,
            ));
        }
        // The action's content leases are released once its bytes are copied
        // into the turn, which now owns the retained capacity.
        drop(action);

        self.shared.submitted.set(
            self.shared
                .submitted
                .get()
                .checked_add(1)
                .ok_or_else(|| ActionExecutionError::action(ActionFailureCode::Dispatch))?,
        );

        if let Some(event) = self.shared.next_identity(action_id) {
            self.shared
                .push_event(ActionExecutionEvent::Admitted(ActionAdmissionReceipt {
                    event,
                }));
        }

        let turn = authored_turn(
            AuthoredTurnStamp {
                session_id: session_id.clone(),
                correlation_id: session_id,
                turn_index: 0,
                planned_turns: 1,
                is_owner_managed: self.session_lifecycle.is_some(),
            },
            AuthoredTurn {
                endpoint: self.endpoint.clone(),
                request_body,
                request_headers: self.request_headers.clone(),
                effective_model: self.model.clone(),
                input_length,
                max_output_tokens,
                is_streaming: self.is_streaming,
                // A replayed action retains exactly what the endpoint's default
                // policy retains; typed chat capture is the agent path's.
                response_capture: ResponseCapture::Auto,
            },
            self.runtime.credit_phase(),
            request_uuid,
        );

        let first_token_shared = Rc::clone(&self.shared);
        let on_first_token: aiperf_workloads::scheduling::scheduled::FirstTokenHandler =
            Box::new(move |_ttft_ns| {
                if let Some(event) = first_token_shared.next_identity(action_id) {
                    first_token_shared.push_event(ActionExecutionEvent::FirstToken(
                        ActionFirstTokenReceipt { event },
                    ));
                }
            });

        let dropped_disposition = Rc::new(Cell::new(ActionTerminalDisposition::Dropped));
        let guard = ScheduledActionGuard {
            shared: self.shared.clone(),
            action_id,
            disposition: dropped_disposition.clone(),
            _session: session_request,
        };
        let on_complete: aiperf_workloads::scheduling::scheduled::CompletionHandler =
            Box::new(move |_credit, outcome| {
                guard
                    .shared
                    .push_terminal(action_id, terminal_disposition(&outcome.terminal));
                Box::pin(async move {
                    // Physical dispatch has returned before either guard is released.
                    drop(slot);
                    drop(guard);
                })
            });

        let (control, _receiver) = action_execution_control();
        let cancel = cancellation.clone();
        let control = control.with_cancel_hook(Rc::new(move || cancel.cancel()));
        if should_issue {
            if self.runtime.issue_turn_with_hooks_and_cancellation(
                turn,
                scheduled_ns,
                None,
                on_first_token,
                on_complete,
                Some(cancellation),
            ) {
                dropped_disposition.set(ActionTerminalDisposition::Cancelled);
                if let Some(is_issued) = is_issued {
                    is_issued.set(true);
                }
            }
        } else {
            self.shared
                .push_terminal(action_id, ActionTerminalDisposition::Dropped);
        }

        let handle_id = ActionHandleId::new(self.next_handle);
        self.next_handle = self
            .next_handle
            .checked_add(1)
            .ok_or_else(|| ActionExecutionError::action(ActionFailureCode::Dispatch))?;
        Ok(SubmittedAction { handle_id, control })
    }
}

/// A scheduler abort still settles the logical action and physical lease.
struct ScheduledActionGuard {
    shared: Rc<ScheduledRequestShared>,
    action_id: StableActionId,
    disposition: Rc<Cell<ActionTerminalDisposition>>,
    _session: Option<crate::request::streaming_session_lifecycle::StreamingSessionRequest>,
}

impl Drop for ScheduledActionGuard {
    fn drop(&mut self) {
        self.shared
            .push_terminal(self.action_id, self.disposition.get());
    }
}

/// Map one dispatch terminal status onto a stable action disposition.
fn terminal_disposition(
    terminal: &aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
) -> ActionTerminalDisposition {
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    match terminal {
        ReplayTerminalStatus::Completed => ActionTerminalDisposition::Completed,
        ReplayTerminalStatus::Canceled => ActionTerminalDisposition::Cancelled,
        // An admission refusal never reached the endpoint, so it is a drop
        // rather than a failure of the action itself.
        ReplayTerminalStatus::Rejected => ActionTerminalDisposition::Dropped,
        ReplayTerminalStatus::Failed => ActionTerminalDisposition::Failed,
    }
}

/// Lowercase hex digits, indexed by nibble.
const HEX_DIGITS: [u8; 16] = *b"0123456789abcdef";

/// Render a 32-byte identity as stable lowercase hex.
pub fn hex_identity(bytes: &[u8; 32]) -> String {
    // One byte pair per input byte, without a `core::fmt` trip per byte.
    let mut text = String::with_capacity(64);
    for byte in bytes {
        text.push(HEX_DIGITS[usize::from(byte >> 4)] as char);
        text.push(HEX_DIGITS[usize::from(byte & 0x0f)] as char);
    }
    text
}

/// Resolve only complete static wire transcripts. Typed trace geometry is not HTTP content.
fn resolve_transcript(
    store: &dyn SegmentStore,
    arena: &ProgramArena,
    root: ProgramId,
) -> aiperf_core::segment_store::error::SegmentResult<(Vec<Bytes>, usize)> {
    struct Visitor<'a> {
        store: &'a dyn SegmentStore,
        wires: Vec<Bytes>,
        total: usize,
    }
    impl TranscriptVisitor for Visitor<'_> {
        fn wire(
            &mut self,
            kind: ContentKind,
            view: ByteView,
        ) -> aiperf_core::segment_store::error::SegmentResult<()> {
            if !matches!(
                kind,
                ContentKind::Message | ContentKind::Raw | ContentKind::Text | ContentKind::TokenIds
            ) {
                return Err(aiperf_core::segment_store::SegmentError::InvalidWire(
                    "unsupported HTTP transcript content".into(),
                ));
            }
            let wire = self.store.shared(view)?;
            self.total = self.total.checked_add(wire.len()).ok_or_else(|| {
                aiperf_core::segment_store::SegmentError::InvalidWire(
                    "transcript length overflow".into(),
                )
            })?;
            self.wires.push(wire);
            Ok(())
        }
        fn trace_hash_ids(
            &mut self,
            _: &[i64],
            _: usize,
        ) -> aiperf_core::segment_store::error::SegmentResult<()> {
            Err(aiperf_core::segment_store::SegmentError::InvalidWire(
                "typed trace program cannot be dispatched over HTTP".into(),
            ))
        }
    }
    let mut visitor = Visitor {
        store,
        wires: Vec::new(),
        total: 0,
    };
    visit_transcript(arena, root, store, &mut visitor)?;
    Ok((visitor.wires, visitor.total))
}

/// Sole mutable event stream, and a stable checkpoint participant.
#[derive(Debug)]
struct ScheduledRequestDriver {
    shared: Rc<ScheduledRequestShared>,
}

impl ScheduledRequestDriver {
    /// Take the next queued event, releasing the borrow before returning.
    fn pop_front_event(&self) -> Option<ActionExecutionEvent> {
        self.shared.events.borrow_mut().pop_front()
    }

    /// Count one terminal receipt as it leaves the queue.
    fn observe(&self, event: &ActionExecutionEvent) -> Result<(), ActionExecutionError> {
        if matches!(event, ActionExecutionEvent::Terminal(_)) {
            self.shared.terminal.set(
                self.shared
                    .terminal
                    .get()
                    .checked_add(1)
                    .ok_or_else(|| ActionExecutionError::action(ActionFailureCode::Dispatch))?,
            );
        }
        Ok(())
    }
}

#[async_trait(?Send)]
impl StreamingActionDriver for ScheduledRequestDriver {
    async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
        std::future::poll_fn(|cx| {
            // Register before checking the queue; both operations are synchronous
            // on this LocalSet. Dropping the future leaves the registration in
            // shared state, without retaining the action host's mutable borrow.
            self.shared
                .event_waker
                .borrow_mut()
                .replace(cx.waker().clone());
            if let Some(event) = self.pop_front_event() {
                self.shared.event_waker.borrow_mut().take();
                std::task::Poll::Ready(self.observe(&event).map(|()| event))
            } else {
                std::task::Poll::Pending
            }
        })
        .await
    }

    async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
        // Every accepted action must reach terminal before the receipt is
        // truthful, so wait for the in-flight map to empty rather than
        // reporting whatever happens to be queued right now.
        loop {
            // The borrow is taken and released inside `pop_front_event` so it is
            // never held across the `observe` call or the await below.
            while let Some(event) = self.pop_front_event() {
                self.observe(&event)?;
            }
            if self.shared.inflight.borrow().is_empty() {
                break;
            }
            self.shared.wake.notified().await;
        }
        Ok(ActionDrainReceipt {
            submitted: self.shared.submitted.get(),
            terminal: self.shared.terminal.get(),
            digest: self
                .shared
                .digest(b"aiperf.stream.action.scheduled_request.drain.v1"),
        })
    }
}

/// Separately borrowable control for the endpoint-executing binding.
#[derive(Debug)]
struct ScheduledRequestControl {
    shared: Rc<ScheduledRequestShared>,
}

#[async_trait(?Send)]
impl StreamingActionDriverControlOps for ScheduledRequestControl {
    fn stop_issuing(&self) {
        self.shared.is_issuing_stopped.set(true);
        self.shared.wake.notify_one();
    }

    fn cancel_pending(&self) {
        self.shared.is_issuing_stopped.set(true);
        self.shared.wake.notify_one();
    }

    async fn cancel_inflight(&self) -> Result<ActionCancelReceipt, ActionExecutionError> {
        self.shared.is_issuing_stopped.set(true);
        // Receipts follow actual dispatch settlement, never replace it.
        let live: Vec<_> = self
            .shared
            .inflight
            .borrow()
            .values()
            .map(|active| active.cancellation.clone())
            .collect();
        let cancelled = self
            .shared
            .cancelled
            .get()
            .saturating_add(live.len() as u64);
        for cancellation in live {
            cancellation.cancel();
        }
        while !self.shared.inflight.borrow().is_empty() {
            self.shared.wake.notified().await;
        }
        self.shared.cancelled.set(cancelled);
        Ok(ActionCancelReceipt {
            cancelled,
            digest: self
                .shared
                .digest(b"aiperf.stream.action.scheduled_request.cancel.v1"),
        })
    }
}

/// Startup factory for the endpoint-executing action sink.
pub struct ScheduledRequestActionSinkFactory {
    runtime: Rc<ScheduledRuntime>,
    endpoint: TurnEndpoint,
    request_headers: aiperf_core::model::exchange::headers::HeaderList,
    model: Option<String>,
    incarnation: RunIncarnationId,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    replay_schedule: ReplaySchedule,
    session_lifecycle:
        Option<Rc<crate::request::streaming_session_lifecycle::StreamingSessionLifecycle>>,
}

impl std::fmt::Debug for ScheduledRequestActionSinkFactory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ScheduledRequestActionSinkFactory")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl ScheduledRequestActionSinkFactory {
    /// Bind the factory to one worker's prepared endpoint and scheduled issuer.
    /// The worker context carries that endpoint's own request headers.
    #[must_use]
    pub fn new(worker: ScheduledRequestWorkerContext) -> Self {
        Self {
            runtime: worker.runtime,
            endpoint: worker.endpoint,
            request_headers: worker.request_headers,
            model: worker.model,
            incarnation: worker.incarnation,
            builder: worker.builder,
            programs: worker.programs,
            replay_schedule: worker.replay_schedule,
            session_lifecycle: worker.session_lifecycle,
        }
    }
}

// The factory holds worker-local `Rc` handles, so it is neither `Send` nor
// `Sync` and is constructed on the worker that will run it rather than being
// registered globally.
impl ScheduledRequestActionSinkFactory {
    /// Prepare the split submitter, driver, and independent control handle.
    pub fn prepare(
        &self,
        config: ValidatedScheduledRequestConfig,
        context: &StreamingActionSinkPrepareContext,
    ) -> Result<PreparedStreamingActionBinding, ActionExecutionError> {
        let shared = Rc::new(ScheduledRequestShared::new(
            context.binding_semantic_digest,
            self.incarnation,
            config.max_active_actions,
        ));
        Ok(PreparedStreamingActionBinding {
            submitter: Box::new(ScheduledRequestSubmitter {
                schema: config.schema,
                shared: Rc::clone(&shared),
                runtime: Rc::clone(&self.runtime),
                endpoint: self.endpoint.clone(),
                request_headers: self.request_headers.clone(),
                model: self.model.clone(),
                is_streaming: config.is_streaming,
                next_handle: 0,
                slots: Rc::new(SlotPool::new(config.max_active_actions)),
                session_lifecycle: self.session_lifecycle.clone(),
                builder: self.builder.clone(),
                programs: self.programs.clone(),
                replay_schedule: self.replay_schedule,
                relative_origin: Cell::new(None),
                relative_start_ns: Cell::new(None),
            }),
            driver: Box::new(ScheduledRequestDriver {
                shared: Rc::clone(&shared),
            }),
            control: StreamingActionDriverControl::new(ScheduledRequestControl { shared }),
        })
    }

    /// Strictly validate one authored binding for this sink.
    ///
    /// Mirrors [`StreamingActionSinkFactory::validate_binding`] without the
    /// `Send + Sync` bound that trait requires.
    pub fn validate_binding(
        &self,
        authored: &RawValue,
        action: &DatasetActionSchema,
    ) -> Result<ValidatedScheduledRequestConfig, ActionExecutionError> {
        validate_scheduled_request_binding(authored, action)
    }
}

/// Strictly validate one authored binding against this sink's accepted schemas.
///
/// Shared by the `Send + Sync` registry descriptor and the worker-local factory
/// so both surfaces refuse exactly the same authored documents.
fn validate_scheduled_request_binding(
    authored: &RawValue,
    action: &DatasetActionSchema,
) -> Result<ValidatedScheduledRequestConfig, ActionExecutionError> {
    let authored: AuthoredScheduledRequestConfig = serde_json::from_str(authored.get())
        .map_err(|_| ActionExecutionError::action(ActionFailureCode::MissingBinding))?;
    // Request and GraphNode both dispatch a live turn from the same program root
    // shape; an unknown schema is refused before preparation, not discovered
    // at submit time.
    if action != &canonical_action_schema(DatasetActionKind::Request)
        && action != &canonical_action_schema(DatasetActionKind::GraphNode)
    {
        return Err(ActionExecutionError::action(
            ActionFailureCode::MissingBinding,
        ));
    }
    if authored.max_active_actions == 0 || authored.max_update_bytes == 0 {
        return Err(ActionExecutionError::state_budget(
            aiperf_workloads::streaming::unit::StateBudgetFailureCode::PermanentError,
        ));
    }
    Ok(ValidatedScheduledRequestConfig {
        schema: action.clone(),
        max_active_actions: authored.max_active_actions,
        is_streaming: authored.is_streaming,
    })
}

/// Worker-local handles this binding needs before it can execute.
///
/// These are the exact values that keep the live binding off the global
/// registry: `ScheduledRuntime` and the prepared endpoint are `Rc`-rooted and
/// worker-owned, so they are supplied on the worker that will drive them.
pub struct ScheduledRequestWorkerContext {
    /// Worker-local scheduled issuer that admits and drives each request.
    pub runtime: Rc<ScheduledRuntime>,
    /// Worker-local prepared endpoint the action is issued against.
    pub endpoint: TurnEndpoint,
    /// That prepared endpoint's request headers, sent with every action.
    pub request_headers: aiperf_core::model::exchange::headers::HeaderList,
    /// Model name projected into each issued request, when authored.
    pub model: Option<String>,
    /// Identity of this run incarnation, stamped into event identities.
    pub incarnation: RunIncarnationId,
    /// Content writer for publishing transcript snapshots.
    pub builder: Rc<RefCell<LayeredSegmentBuilder>>,
    /// Shared program writer paired with the content writer.
    pub programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    /// Authored mapping from event timestamps onto this run's monotonic clock.
    pub replay_schedule: ReplaySchedule,
    /// Run-owned flat-session cleanup; absent only for stand-alone action use.
    pub session_lifecycle:
        Option<Rc<crate::request::streaming_session_lifecycle::StreamingSessionLifecycle>>,
}

impl std::fmt::Debug for ScheduledRequestWorkerContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ScheduledRequestWorkerContext")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// Registry-side `Send + Sync` half of the endpoint-executing action sink.
///
/// The descriptor carries no live handle at all, so it can be registered once
/// in the global [`crate::runtime::extensions::AIPerfRegistry`]. It answers the
/// descriptor and validation halves of [`StreamingActionSinkFactory`]; the
/// `!Send` binding is produced per worker by [`Self::build`], which is the only
/// place the worker-local issuer and endpoint enter.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScheduledRequestActionSinkDescriptor;

impl StreamingActionSinkFactory for ScheduledRequestActionSinkDescriptor {
    fn descriptor(&self) -> &'static StreamingActionSinkDescriptor {
        &SCHEDULED_REQUEST_ACTION_SINK
    }

    fn validate_binding(
        &self,
        authored: &RawValue,
        action: &DatasetActionSchema,
        transport: &aiperf_core::model::exchange::catalog::TransportDescriptor,
        endpoint: &aiperf_core::endpoints::EndpointDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingActionSinkConfig>, ActionExecutionError> {
        // The registry declares which transports and endpoint families this
        // binding can reach; an unlisted selection is refused here rather than
        // discovered when the first request is issued.  `endpoint_kinds` stores
        // `service_kind` values (e.g. "llm", "kserve"), not endpoint IDs, so
        // compare against `endpoint.service_kind` rather than `endpoint.id`.
        if !SCHEDULED_REQUEST_ACTION_SINK
            .transport_ids
            .contains(&transport.id)
            || !SCHEDULED_REQUEST_ACTION_SINK
                .endpoint_kinds
                .contains(&endpoint.service_kind)
        {
            return Err(ActionExecutionError::action(
                ActionFailureCode::MissingBinding,
            ));
        }
        Ok(Box::new(validate_scheduled_request_binding(
            authored, action,
        )?))
    }

    fn prepare(
        &self,
        _config: Box<dyn ValidatedStreamingActionSinkConfig>,
        _context: &StreamingActionSinkPrepareContext,
    ) -> Result<PreparedStreamingActionBinding, ActionExecutionError> {
        // A prepared binding owns `Rc<ScheduledRuntime>` and a prepared
        // endpoint, neither of which exists at the `Send + Sync` registry
        // boundary. The worker preparation entrypoint below supplies both.
        Err(ActionExecutionError::action(
            ActionFailureCode::MissingBinding,
        ))
    }

    fn prepare_on_worker(
        &self,
        config: Box<dyn ValidatedStreamingActionSinkConfig>,
        context: &StreamingActionSinkPrepareContext,
        worker: &dyn std::any::Any,
    ) -> Result<PreparedStreamingActionBinding, ActionExecutionError> {
        let worker = worker
            .downcast_ref::<ScheduledRequestWorkerContext>()
            .ok_or_else(|| ActionExecutionError::action(ActionFailureCode::MissingBinding))?;
        self.build(
            config,
            context,
            ScheduledRequestWorkerContext {
                runtime: Rc::clone(&worker.runtime),
                endpoint: worker.endpoint.clone(),
                request_headers: worker.request_headers.clone(),
                model: worker.model.clone(),
                incarnation: worker.incarnation,
                builder: Rc::clone(&worker.builder),
                programs: Rc::clone(&worker.programs),
                replay_schedule: worker.replay_schedule,
                session_lifecycle: worker.session_lifecycle.clone(),
            },
        )
    }
}

impl ScheduledRequestActionSinkDescriptor {
    /// Build the live worker-local binding from a validated configuration.
    ///
    /// This is the descriptor's worker-side counterpart to
    /// [`StreamingActionSinkFactory::prepare`]: the composition root calls it
    /// once per worker with that worker's issuer and prepared endpoint.
    pub fn build(
        &self,
        config: Box<dyn ValidatedStreamingActionSinkConfig>,
        context: &StreamingActionSinkPrepareContext,
        worker: ScheduledRequestWorkerContext,
    ) -> Result<PreparedStreamingActionBinding, ActionExecutionError> {
        let config_any = config.into_any();
        let config = match config_any.downcast::<ValidatedScheduledRequestConfig>() {
            Ok(boxed) => *boxed,
            Err(b) => {
                tracing::error!(
                    actual_type_id = ?b.type_id(),
                    expected_type_id = ?std::any::TypeId::of::<ValidatedScheduledRequestConfig>(),
                    "scheduled request build: type-id mismatch — validate_binding returned an unexpected config type"
                );
                return Err(ActionExecutionError::action(
                    ActionFailureCode::MissingBinding,
                ));
            }
        };
        ScheduledRequestActionSinkFactory::new(worker).prepare(config, context)
    }
}

#[linkme::distributed_slice(
    aiperf_workloads::streaming::declaration::STREAMING_ACTION_SINK_REGISTRATIONS
)]
static SCHEDULED_REQUEST_ACTION_SINK_DECLARATION:
    aiperf_workloads::streaming::declaration::StreamingActionSinkRegistration =
    aiperf_workloads::streaming::declaration::StreamingActionSinkRegistration {
        bundle_type_id:
            aiperf_workloads::streaming::declaration::builtin_streaming_action_sinks_bundle_type_id,
        origin: aiperf_workloads::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(ScheduledRequestActionSinkDescriptor),
        },
        id: "scheduled_request",
        factory: || {
            ::std::sync::Arc::new(ScheduledRequestActionSinkDescriptor)
                as ::std::sync::Arc<
                    dyn aiperf_workloads::streaming::action::StreamingActionSinkFactory,
                >
        },
    };

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_wake_survives_dropping_a_pending_driver_future() {
        use std::future::Future as _;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use std::task::{Context, Wake};
        struct Counter(AtomicUsize);
        impl Wake for Counter {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let counter = Arc::new(Counter(AtomicUsize::new(0)));
        let waker = std::task::Waker::from(counter.clone());
        let mut cx = Context::from_waker(&waker);
        let shared = Rc::new(ScheduledRequestShared::new(
            ContentDigest::from_bytes([1; 32]),
            RunIncarnationId::from_bytes([2; 32]),
            1,
        ));
        let mut driver = ScheduledRequestDriver {
            shared: shared.clone(),
        };
        let mut pending = Box::pin(driver.next_event());
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        drop(pending);
        let event = ActionTerminalReceipt {
            event: ActionEventIdentity {
                action_id: StableActionId::from_bytes([3; 32]),
                attempt_id: shared.attempt_id(StableActionId::from_bytes([3; 32])),
                ownership_epoch: SessionOwnershipEpoch::new(0),
                event_ordinal: 0,
            },
            disposition: ActionTerminalDisposition::Completed,
        };
        shared.push_event(ActionExecutionEvent::Terminal(event.clone()));
        assert_eq!(counter.0.load(Ordering::SeqCst), 1);
        let mut next = Box::pin(driver.next_event());
        assert!(
            matches!(next.as_mut().poll(&mut cx), std::task::Poll::Ready(Ok(ActionExecutionEvent::Terminal(received))) if received == event)
        );
        drop(next);
        assert_eq!(shared.terminal.get(), 1);
    }

    #[test]
    fn relative_duration_rejects_slot_acquired_at_deadline() {
        assert!(!is_before_deadline(2_500, Some(2_500)));
    }

    #[test]
    fn cross_window_transcript_keeps_reused_prefix_ancestry() {
        let mut builder = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::default();
        let root_wire = Bytes::from_static(br#"{"role":"user","content":"prefix"}"#);
        let root_content = builder.intern_raw(&root_wire).unwrap();
        let root = programs
            .node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::Transcript(
                    root_content,
                )],
                0,
                0,
                &builder,
            )
            .unwrap();
        let old = builder.freeze_with_programs(&mut programs).unwrap();
        let child_wire = Bytes::from_static(br#"{"role":"assistant","content":"suffix"}"#);
        let child_content = builder.intern_raw(&child_wire).unwrap();
        let child = programs
            .node(
                Some(root),
                &[aiperf_core::segment_store::program::PromptItem::Transcript(
                    child_content,
                )],
                0,
                0,
                &builder,
            )
            .unwrap();
        let pair = builder.freeze_with_programs(&mut programs).unwrap();
        let (wires, _) = resolve_transcript(pair.store.as_ref(), &pair.programs, child).unwrap();
        assert_eq!(wires, [root_wire, child_wire]);
        assert_eq!(pair.programs.node(child).unwrap().prefix, Some(root));
        assert!(resolve_transcript(old.store.as_ref(), &old.programs, child).is_err());
    }

    #[test]
    fn typed_trace_program_is_refused_by_http_binding() {
        let mut builder = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::default();
        let content = builder.intern_trace_hash_ids([-1, 2], 16).unwrap();
        let root = programs
            .node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(content)],
                0,
                0,
                &builder,
            )
            .unwrap();
        let pair = builder.freeze_with_programs(&mut programs).unwrap();
        assert!(resolve_transcript(pair.store.as_ref(), &pair.programs, root).is_err());
    }

    /// Both transcript/trace prefix orders are refused before a mixed program
    /// can be published or passed to the HTTP body builder. A rejected extension
    /// leaves the already-admitted pure prefix intact.
    #[test]
    fn mixed_transcript_and_trace_hash_ids_are_refused_before_publication() {
        let mut builder = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::default();
        let wire = Bytes::from_static(br#"{"role":"user","content":"authored follow-up"}"#);

        // Trial an authored transcript extension over a typed trace prefix.
        let trace_content = builder.intern_trace_hash_ids([-1, 2], 16).unwrap();
        let trace_root = programs
            .node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(trace_content)],
                0,
                0,
                &builder,
            )
            .unwrap();
        let first_wire_content = builder.intern_raw(&wire).unwrap();
        let admitted_programs = programs.arena().len();
        let outcome = programs.node(
            Some(trace_root),
            &[aiperf_core::segment_store::program::PromptItem::Transcript(
                first_wire_content,
            )],
            0,
            0,
            &builder,
        );
        assert!(
            matches!(
                &outcome,
                Err(aiperf_core::segment_store::SegmentError::Validation(message))
                    if message == "trace identities cannot mix with wire messages"
            ),
            "mixed transcript extension must be refused before publication, got {outcome:?}"
        );
        assert_eq!(programs.arena().len(), admitted_programs);
        let pair = builder.freeze_with_programs(&mut programs).unwrap();
        assert!(resolve_transcript(pair.store.as_ref(), &pair.programs, trace_root).is_err());

        // The reversed prefix order is also rejected without admitting a child;
        // its existing pure transcript prefix must still resolve normally.
        let mut builder = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::default();
        let second_wire_content = builder.intern_raw(&wire).unwrap();
        let transcript_root = programs
            .node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::Transcript(
                    second_wire_content,
                )],
                0,
                0,
                &builder,
            )
            .unwrap();
        let second_trace_content = builder.intern_trace_hash_ids([-1, 2], 16).unwrap();
        let admitted_programs = programs.arena().len();
        let outcome = programs.node(
            Some(transcript_root),
            &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(second_trace_content)],
            0,
            0,
            &builder,
        );
        assert!(
            matches!(
                &outcome,
                Err(aiperf_core::segment_store::SegmentError::Validation(message))
                    if message == "trace identities cannot mix with wire messages"
            ),
            "mixed trace extension must be refused before publication, got {outcome:?}"
        );
        assert_eq!(programs.arena().len(), admitted_programs);
        let pair = builder.freeze_with_programs(&mut programs).unwrap();
        let (wires, _) = resolve_transcript(pair.store.as_ref(), &pair.programs, transcript_root)
            .expect("a pure transcript program resolves over HTTP");
        assert_eq!(wires, [wire]);
    }

    #[test]
    fn descriptor_accepts_the_request_and_graph_node_schemas() {
        assert_eq!(SCHEDULED_REQUEST_ACTION_SINK.accepted_schemas.len(), 2);
        assert!(
            SCHEDULED_REQUEST_ACTION_SINK
                .accepted_schemas
                .contains(&canonical_action_schema(DatasetActionKind::Request).as_str())
        );
        assert!(
            SCHEDULED_REQUEST_ACTION_SINK
                .accepted_schemas
                .contains(&canonical_action_schema(DatasetActionKind::GraphNode).as_str())
        );
    }

    #[test]
    fn endpoint_retries_are_refused_without_a_duplicate_proof() {
        assert_eq!(
            SCHEDULED_REQUEST_ACTION_SINK.endpoint_retry_safety,
            EndpointRetrySafety::Unproven
        );
    }

    #[test]
    fn authored_defaults_bound_admission_and_retained_reply_bytes() {
        let authored = AuthoredScheduledRequestConfig::default();
        assert!(authored.max_active_actions > 0);
        assert!(authored.max_update_bytes > 0);
    }

    #[test]
    fn the_registry_descriptor_is_send_and_sync() {
        fn assert_registrable<T: Send + Sync + 'static>() {}
        assert_registrable::<ScheduledRequestActionSinkDescriptor>();
    }

    /// Look up one built-in endpoint descriptor by its canonical ID.
    fn builtin_endpoint(id: &str) -> &'static aiperf_core::endpoints::EndpointDescriptor {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin()
            .expect("the built-in endpoint registry always freezes");
        registry
            .descriptors()
            .find(|descriptor| descriptor.id == id)
            .unwrap_or_else(|| panic!("built-in endpoint {id} is registered"))
    }

    /// Build a transport descriptor carrying only the ID `validate_binding` reads.
    fn transport(id: &'static str) -> aiperf_core::model::exchange::catalog::TransportDescriptor {
        aiperf_core::model::exchange::catalog::TransportDescriptor {
            id,
            description: "test transport",
            clock: aiperf_core::model::exchange::catalog::ClockKind::Real,
            features: &[],
            url_schemes: &[],
        }
    }

    /// Authored document that passes the schema-and-bounds half of validation.
    fn default_authored() -> Box<RawValue> {
        RawValue::from_string("{}".to_owned()).expect("`{}` is valid JSON")
    }

    /// Validate one binding, discarding the opaque config so the outcome is
    /// comparable (the boxed trait object is neither `Debug` nor `PartialEq`).
    fn validate(transport_id: &'static str, endpoint_id: &str) -> Result<(), ActionExecutionError> {
        ScheduledRequestActionSinkDescriptor
            .validate_binding(
                &default_authored(),
                &canonical_action_schema(DatasetActionKind::Request),
                &transport(transport_id),
                builtin_endpoint(endpoint_id),
            )
            .map(|_| ())
    }

    /// Binding is matched on `service_kind`, never on `endpoint.id`: the
    /// admitted cases below are exactly the ones an ID-based comparison would
    /// reject, because `endpoint_kinds` stores `service_kind` values and no
    /// built-in endpoint has the ID "llm" or "kserve". Comparing against
    /// `endpoint.id` would refuse *every* endpoint with `MissingBinding`.
    #[test]
    fn worker_preparation_refuses_an_unrelated_worker_context() {
        let config = ScheduledRequestActionSinkDescriptor
            .validate_binding(
                &default_authored(),
                &canonical_action_schema(DatasetActionKind::Request),
                &transport("http"),
                builtin_endpoint("chat"),
            )
            .expect("valid scheduled-request binding configuration");

        let outcome = ScheduledRequestActionSinkDescriptor.prepare_on_worker(
            config,
            &StreamingActionSinkPrepareContext {
                binding_semantic_digest: ContentDigest::from_bytes([0; 32]),
            },
            &(),
        );

        assert!(matches!(
            outcome,
            Err(ActionExecutionError::Action(
                ActionFailureCode::MissingBinding
            ))
        ));
    }

    #[test]
    fn binding_admits_endpoints_by_service_kind_not_by_id() {
        for kind in SCHEDULED_REQUEST_ACTION_SINK.endpoint_kinds {
            assert!(
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .expect("the built-in endpoint registry always freezes")
                    .descriptors()
                    .all(|descriptor| descriptor.id != *kind),
                "no built-in endpoint ID equals the service kind {kind}"
            );
        }

        let chat = builtin_endpoint("chat");
        assert_eq!(chat.service_kind, "llm");
        assert_ne!(chat.id, "llm");
        assert_eq!(validate("http", "chat"), Ok(()));

        let kserve_chat = builtin_endpoint("kserve_chat");
        assert_eq!(kserve_chat.service_kind, "kserve");
        assert_ne!(kserve_chat.id, "kserve");
        assert_eq!(validate("http", "kserve_chat"), Ok(()));
    }

    #[test]
    fn binding_refuses_an_unlisted_service_kind_or_transport() {
        let embeddings = builtin_endpoint("embeddings");
        assert_eq!(embeddings.service_kind, "embeddings");
        assert_eq!(
            validate("http", "embeddings"),
            Err(ActionExecutionError::action(
                ActionFailureCode::MissingBinding
            ))
        );
        assert_eq!(
            validate("websocket", "chat"),
            Err(ActionExecutionError::action(
                ActionFailureCode::MissingBinding
            ))
        );
    }

    #[test]
    fn binding_admits_the_graph_node_schema_alongside_request() {
        let outcome = ScheduledRequestActionSinkDescriptor.validate_binding(
            &default_authored(),
            &canonical_action_schema(DatasetActionKind::GraphNode),
            &transport("http"),
            builtin_endpoint("chat"),
        );
        assert!(outcome.is_ok());
    }
}
