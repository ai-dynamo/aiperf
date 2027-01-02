// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The trial-level span translator and the run's span-capability
//! honesty.
//!
//! [`TrialSpanObserver`] consumes the agent runner's trajectory-record tap
//! ([`aiperf_results::agent::observe::TrajectoryRecordObserver`]) for ONE trial and
//! translates every record into the live span envelopes of
//! `aiperf-eval-model::observe`: session open/stop, per-call model
//! started/first-token/settled, and per-invocation tool started/settled
//! against [`EntityId::Session`], [`EntityId::ModelCall`] and
//! [`EntityId::ToolInvocation`]. The trial-wide tap sees the root session
//! and every delegated child on the trial's shared sink, so child spans
//! arrive through this one observer keyed by their own delegation path.
//!
//! Identities are the deterministic delegation path, joinable to every
//! trajectory record's `path`: a session entity is the [`AgentPath`](aiperf_core::model::agent::trajectory::AgentPath) display
//! (`"[]"` root, `"[0.2]"`), a model call adds its dense per-session
//! [`ModelCallIndex`], and a tool invocation adds its dense per-session
//! ordinal (`"t1"`, `"t2"`, …) in first-seen order. The provider-authored
//! `ToolCallId` never enters an envelope — not as an entity key, not as
//! metadata: the tap sees records pre-redaction, and a tool-call id is
//! provider text that can carry a secret (the persistence writer redacts
//! exactly these ids from its own copy; the sealed trajectory remains the
//! join path through record identity, served by the permissioned
//! eval-inspect surface). The ordinal is stable and unique within the
//! session — the fold enforces per-session id uniqueness, so first-seen
//! order is the invocation's position in the session's tool-record stream —
//! bounded in length, and content-free. The request-plane session UUID and
//! a call's `record_uuid` ride as payload metadata for joining capture and
//! standard records — never as entity keys (they are random per execution).
//!
//! The translator mirrors the tap's discipline (see
//! `aiperf_results::agent::observe`): infallible, synchronous, I/O-free, and
//! projection-only. It reads the record through
//! [`RecordObservation::from_record`], the content-safe projection, so no
//! payload bytes can escape onto the general stream even though the tap
//! sees records pre-redaction. It never reads a clock: envelopes carry the
//! documented unstamped `observed_at_ns = 0` sentinel (the serving edge
//! stamps receipt time), and producer timing carries only monotonic
//! DURATIONS derived between two instants of the trajectory's one injected
//! clock — the record `at_ns` is monotonic, never wall time, so it is never
//! reported as `wall_started_at_ns`.
//!
//! Envelopes are provisional observations drawing revisions from the
//! trial's adapter-shared live counter (one monotone space with the
//! adapter's own live facts). Terminals are never coalescable in the
//! observation sink: a settle dropped under queue pressure surfaces as the
//! typed `ObservationDropped` gap, and the committed
//! `AgentStageSealed`/`TrialFinished` lifecycle records bound any span a
//! drop left open — a dropped settle never leaves a silently-running row.
//!
//! Settle rules the record stream makes necessary:
//!
//! - Usage is reported ONLY when the record establishes the provider
//!   reported it. The request plane defaults missing usage to zero
//!   (`runtime/agent/client.rs` — an upstream loss),
//!   so an all-zero record cannot distinguish provider-reported zeros from
//!   that default: its usage stays UNKNOWN, never a known zero. Any nonzero
//!   field establishes presence — the zero default cannot manufacture a
//!   nonzero — but field-level presence within a reported call is not
//!   recoverable from the record, so a zero field beside a nonzero one
//!   reads as reported.
//! - A `FormatError` record settles its call as issued-but-not-completed.
//!   A plan-level rejection (no finish frame) records zero usage for a call
//!   whose usage is unknown; a settled-then-rejected reply (a finish frame
//!   exists) carries the provider-reported usage under the record's
//!   contract — still absent when all-zero, per the presence rule above.
//! - A `ContextCompaction` record whose `call` is present (the
//!   provider-overflow trigger only) settles that issued call. The record is
//!   stamped after the recovery's summarization work and its usage is the
//!   sub-calls', so the settle reports no timing and no usage rather than
//!   inventing either.
//! - A call whose outcome ends the session without a record (cancellation,
//!   refusal, abort) keeps an open span until the session's own `Stopped`
//!   and the trial's committed lifecycle bound it; no phantom settle is
//!   emitted.
//! - `Waited` is a harness wait, not a span; `ChildStarted`/`ChildStopped`
//!   are the parent's view of a delegation whose child session writes its
//!   own `Started`/`Stopped` records — emitting here would double the rows.
//!
//! Tool settlement classes preserve the invariant that a nonzero exit
//! is NOT automatically a failure: any `Exited` code is `Completed` (the
//! status itself is evidence, not a settlement class), and the harness's
//! confirmation and still-running answers are ordinary completions whose
//! detail stays in the paged output evidence.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::model::observe::authority::Authority;
use crate::model::observe::capability::{CapabilityStatus, ReasonCode, TypedReason};
use crate::model::observe::envelope::{EnvelopeDraft, ProducerTiming};
use crate::model::observe::identity::{EntityId, EntityRevision, ObservationEpoch};
use crate::model::observe::payload::{ObservationPayload, SettledUsage, ToolTermination};
use crate::model::observe::sink::ObservationSink;
use crate::model::wire::trial::identity::TrialKey;
use aiperf_core::model::agent::tool::ToolTermination as RecordedTermination;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_results::agent::observe::{ObservedEvent, RecordObservation, TrajectoryRecordObserver};

/// One session's live span state: in-flight call instants (for latency and
/// TTFT derivation at settlement) and the settled counters a
/// `SessionStopped` payload reports. Entries are removed at settlement and
/// at session stop, so the map is bounded by what is genuinely in flight.
#[derive(Default)]
struct SessionSpans {
    /// Planned instant (the write-ahead record's `at_ns`, immediately before
    /// dispatch) per in-flight call index.
    planned_at_ns: HashMap<u32, i64>,
    /// First-token instant per call, recorded at settlement with the true
    /// mid-stream instant.
    first_token_at_ns: HashMap<u32, i64>,
    /// Settled model calls observed in this session (completed, failed,
    /// format-rejected, or compaction-settled) — the session's OWN settles,
    /// never the fold's subtree-charged counters.
    settled_model_calls: u64,
    /// Settled tool invocations observed in this session.
    settled_tool_calls: u64,
    /// Provider-authored tool-call ids seen in this session, each mapped to
    /// its dense per-session ordinal (first-seen order) — the live stream's
    /// invocation identity. The raw ids are pre-redaction provider text and
    /// can carry secrets, so they never enter an envelope (see the module
    /// documentation). Entries are never removed within the session, so the
    /// map's length at first sight is the next ordinal.
    tool_ordinals: HashMap<String, u64>,
}

/// The span observer for one trial: translates the trial's
/// trajectory records into provisional span envelopes on the run's shared
/// observation sink.
///
/// One observer is built per trial at the session-runner attach site (see
/// [`super::observe::ObservationAdapter::trial_span_observer`]) and moves
/// into the record tap's callback, so its state lives exactly as long as the
/// trial's sessions. The tap fires synchronously on the session runner's
/// single thread, so the span state needs no synchronization beyond
/// `RefCell`; the shared pieces (sink, revision counter) are `Arc` because
/// the adapter that owns them is itself shared across worker threads.
pub struct TrialSpanObserver {
    sink: Arc<dyn ObservationSink>,
    run_id: String,
    epoch: ObservationEpoch,
    /// The adapter's live revision counter: span envelopes interleave with
    /// the adapter's own provisional facts in one monotone revision space
    /// (the contract requires per-entity monotonicity; the shared counter's
    /// per-entity subsequence is monotone).
    live_revisions: Arc<AtomicU64>,
    /// The trial every span entity belongs to.
    trial: TrialKey,
    /// Per-session span state, keyed by the session's delegation-path
    /// identity string (the entity key).
    sessions: RefCell<HashMap<String, SessionSpans>>,
}

impl TrialSpanObserver {
    /// An observer emitting into `sink` for `run_id` under `epoch`, drawing
    /// provisional revisions from `live_revisions`. Constructed by
    /// [`super::observe::ObservationAdapter::trial_span_observer`] so the
    /// observer always shares its adapter's emission context.
    pub(crate) fn new(
        sink: Arc<dyn ObservationSink>,
        run_id: String,
        epoch: ObservationEpoch,
        live_revisions: Arc<AtomicU64>,
        trial: TrialKey,
    ) -> Self {
        Self {
            sink,
            run_id,
            epoch,
            live_revisions,
            trial,
            sessions: RefCell::new(HashMap::new()),
        }
    }

    /// The producer tap's callback form: every record the trial's sessions
    /// submit, synchronously after the fold applies it.
    #[must_use]
    pub fn into_record_callback(self) -> TrajectoryRecordObserver {
        Rc::new(move |record: &TrajectoryRecord| self.observe(record))
    }

    /// Translates one submitted record into its span envelope, when the
    /// event carries one. Infallible, I/O-free, projection-only (see the
    /// module documentation).
    pub fn observe(&self, record: &TrajectoryRecord) {
        let observation = RecordObservation::from_record(record);
        let session = observation.path.to_string();
        match observation.event {
            ObservedEvent::Started(started) => {
                self.sessions
                    .borrow_mut()
                    .entry(session.clone())
                    .or_default();
                self.emit(
                    EntityId::Session {
                        trial: self.trial.clone(),
                        session,
                    },
                    None,
                    ObservationPayload::SessionStarted {
                        parent: observation.path.parent().map(|parent| parent.to_string()),
                        session_uuid: Some(started.session_id.clone()),
                    },
                );
            }
            ObservedEvent::Stopped(stopped) => {
                let spans = self
                    .sessions
                    .borrow_mut()
                    .remove(&session)
                    .unwrap_or_default();
                self.emit(
                    EntityId::Session {
                        trial: self.trial.clone(),
                        session,
                    },
                    None,
                    ObservationPayload::SessionStopped {
                        stop: Some(stopped.stop),
                        model_calls: spans.settled_model_calls,
                        tool_calls: spans.settled_tool_calls,
                    },
                );
            }
            ObservedEvent::ModelCallPlanned {
                call,
                max_output_tokens,
            } => {
                self.sessions
                    .borrow_mut()
                    .entry(session.clone())
                    .or_default()
                    .planned_at_ns
                    .insert(call.get(), observation.at_ns);
                self.emit(
                    self.model_call(&session, call),
                    None,
                    ObservationPayload::ModelCallStarted { max_output_tokens },
                );
            }
            ObservedEvent::ModelCallFirstToken(first_token) => {
                let planned_at_ns = {
                    let mut sessions = self.sessions.borrow_mut();
                    let spans = sessions.entry(session.clone()).or_default();
                    spans
                        .first_token_at_ns
                        .insert(first_token.call.get(), observation.at_ns);
                    spans.planned_at_ns.get(&first_token.call.get()).copied()
                };
                // The record's `at_ns` is the true mid-stream instant on the
                // trajectory's monotonic clock. That instant is not wall time
                // and the envelope has no honest field for it, so the
                // observation rides as the measured issue-to-first-token
                // duration; the settle that follows carries the same TTFT.
                self.emit(
                    self.model_call(&session, first_token.call),
                    Some(ProducerTiming {
                        wall_started_at_ns: None,
                        monotonic_duration_ns: planned_at_ns
                            .map(|planned| duration_between(planned, observation.at_ns)),
                    }),
                    ObservationPayload::ModelCallFirstTokenObserved {},
                );
            }
            ObservedEvent::ModelCallCompleted {
                call,
                usage,
                record_uuid,
                ..
            } => {
                let (planned_at_ns, first_token_at_ns) = self.settle_call(&session, call.get());
                self.emit(
                    self.model_call(&session, call),
                    None,
                    ObservationPayload::ModelCallSettled {
                        is_issued: true,
                        is_completed: true,
                        latency_ns: planned_at_ns
                            .map(|planned| duration_between(planned, observation.at_ns)),
                        time_to_first_token_ns: planned_at_ns
                            .zip(first_token_at_ns)
                            .map(|(planned, first_token)| duration_between(planned, first_token)),
                        // Usage only when the record establishes the
                        // provider reported it; an all-zero record cannot
                        // (see `present_usage`), and unknown is never
                        // reported as a known zero.
                        usage: present_usage(&usage),
                        record_uuid: Some(record_uuid.to_string()),
                    },
                );
            }
            ObservedEvent::ModelCallFailed(failed) => {
                self.settle_call(&session, failed.call.get());
                // A typed provider failure after issue. Latency and TTFT are
                // reported on completion only (the trial-level
                // observation's convention), never invented for a failure.
                self.emit(
                    self.model_call(&session, failed.call),
                    None,
                    ObservationPayload::ModelCallSettled {
                        is_issued: true,
                        is_completed: false,
                        latency_ns: None,
                        time_to_first_token_ns: None,
                        usage: None,
                        record_uuid: None,
                    },
                );
            }
            ObservedEvent::FormatError {
                call,
                usage,
                finish,
                record_uuid,
                ..
            } => {
                self.settle_call(&session, call.get());
                // The request was issued (its record UUID joins the raw
                // capture), but the rejected output is never a valid
                // completion. A plan-level rejection (no finish frame)
                // records zero usage for a call whose usage is UNKNOWN; a
                // settled-then-rejected reply carries the provider-reported
                // usage — still absent when all-zero (see `present_usage`).
                let usage = finish.and_then(|_| present_usage(&usage));
                self.emit(
                    self.model_call(&session, call),
                    None,
                    ObservationPayload::ModelCallSettled {
                        is_issued: true,
                        is_completed: false,
                        latency_ns: None,
                        time_to_first_token_ns: None,
                        usage,
                        record_uuid: record_uuid.map(|uuid| uuid.to_string()),
                    },
                );
            }
            ObservedEvent::ContextCompaction { call, .. } => {
                // Only the provider-overflow trigger settles an issued call
                // (the projected/proactive triggers fire before the next
                // call is planned). The record is stamped after the
                // recovery's summarization work and its usage is the
                // sub-calls', so the settle claims no timing and no usage.
                if let Some(call) = call {
                    self.settle_call(&session, call.get());
                    self.emit(
                        self.model_call(&session, call),
                        None,
                        ObservationPayload::ModelCallSettled {
                            is_issued: true,
                            is_completed: false,
                            latency_ns: None,
                            time_to_first_token_ns: None,
                            usage: None,
                            record_uuid: None,
                        },
                    );
                }
            }
            ObservedEvent::ToolCallPlanned { call_id, tool } => {
                self.emit(
                    self.tool_invocation(&session, &call_id),
                    None,
                    ObservationPayload::ToolInvocationStarted { tool },
                );
            }
            ObservedEvent::ToolCallCompleted {
                call_id,
                termination,
                raw_output_bytes,
                duration_ns,
            } => {
                {
                    let mut sessions = self.sessions.borrow_mut();
                    let spans = sessions.entry(session.clone()).or_default();
                    spans.settled_tool_calls = spans.settled_tool_calls.saturating_add(1);
                }
                self.emit(
                    self.tool_invocation(&session, &call_id),
                    None,
                    ObservationPayload::ToolInvocationSettled {
                        termination: tool_termination(termination),
                        duration_ns: Some(duration_ns),
                        output_bytes: Some(raw_output_bytes),
                    },
                );
            }
            // A budget refusal is diagnostic only, a harness wait is not a
            // span, and a delegation's child session writes its own
            // Started/Stopped records on its own path — emitting for the
            // parent's view would double the session rows.
            ObservedEvent::BudgetRefused(_)
            | ObservedEvent::Waited(_)
            | ObservedEvent::ChildStarted(_)
            | ObservedEvent::ChildStopped(_) => {}
        }
    }

    /// Marks one call settled in its session's span state, returning its
    /// planned and first-token instants when they were observed. Unknown
    /// instants stay absent — a settle without a plan reports unknown
    /// timing, never a zero duration.
    fn settle_call(&self, session: &str, call: u32) -> (Option<i64>, Option<i64>) {
        let mut sessions = self.sessions.borrow_mut();
        let spans = sessions.entry(session.to_owned()).or_default();
        spans.settled_model_calls = spans.settled_model_calls.saturating_add(1);
        (
            spans.planned_at_ns.remove(&call),
            spans.first_token_at_ns.remove(&call),
        )
    }

    /// The model-call entity for `call` in `session`.
    fn model_call(&self, session: &str, call: ModelCallIndex) -> EntityId {
        EntityId::ModelCall {
            trial: self.trial.clone(),
            session: session.to_owned(),
            call_index: u64::from(call.get()),
        }
    }

    /// The tool-invocation entity for `call_id` in `session`: the raw
    /// provider-authored id maps to the session's dense first-seen ordinal
    /// (`"t1"`, `"t2"`, …) — stable and unique within the session, bounded
    /// in length, and content-free. The raw id never enters an envelope:
    /// the tap sees records pre-redaction and a provider id can carry a
    /// secret (see the module documentation); the sealed trajectory remains
    /// the join path through record identity.
    fn tool_invocation(&self, session: &str, call_id: &ToolCallId) -> EntityId {
        let mut sessions = self.sessions.borrow_mut();
        let spans = sessions.entry(session.to_owned()).or_default();
        let next = u64::try_from(spans.tool_ordinals.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let ordinal = *spans
            .tool_ordinals
            .entry(call_id.as_str().to_owned())
            .or_insert(next);
        EntityId::ToolInvocation {
            trial: self.trial.clone(),
            session: session.to_owned(),
            invocation: format!("t{ordinal}"),
        }
    }

    /// Queues one provisional span envelope with the next shared live
    /// revision. A sink disabled mid-flight is never emitted into;
    /// [`ObservationSink::is_enabled`] is required to be cheap.
    /// `observed_at_ns` is the documented unstamped sentinel: the serving
    /// edge stamps receipt time.
    fn emit(
        &self,
        entity_id: EntityId,
        producer: Option<ProducerTiming>,
        payload: ObservationPayload,
    ) {
        if !self.sink.is_enabled() {
            return;
        }
        self.sink.emit(EnvelopeDraft {
            run_id: self.run_id.clone(),
            observation_epoch: self.epoch,
            entity_id,
            entity_revision: EntityRevision(self.live_revisions.fetch_add(1, Ordering::Relaxed)),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer,
            journal: None,
            payload,
        });
    }
}

/// The invocation's settlement class, in observation vocabulary. A nonzero
/// exit is NOT a failure — the exit status itself is evidence, never a
/// settlement class. The harness's confirmation and
/// still-running answers are ordinary completions: the invocation was
/// answered, and the detail stays in the paged output evidence. Denial
/// before execution and sandbox loss are the invocation's own failures;
/// interruption by the session's stop latch is cancellation.
fn tool_termination(termination: RecordedTermination) -> ToolTermination {
    match termination {
        RecordedTermination::Exited { .. }
        | RecordedTermination::Running { .. }
        | RecordedTermination::ConfirmationAnswered => ToolTermination::Completed,
        RecordedTermination::TimedOut { .. } => ToolTermination::Timeout,
        RecordedTermination::Denied { .. } | RecordedTermination::SandboxLost => {
            ToolTermination::Failed
        }
        RecordedTermination::Interrupted => ToolTermination::Cancelled,
    }
}

/// A saturating duration between two instants on the trajectory's one clock
/// timeline. A settle never precedes its plan on that clock; saturate rather
/// than wrap if a corrupt stream ever violated it.
fn duration_between(start_ns: i64, end_ns: i64) -> u64 {
    u64::try_from(end_ns.saturating_sub(start_ns)).unwrap_or(0)
}

/// The provider-reported usage of a settled call, present ONLY when the
/// record establishes the provider reported usage: the request plane
/// defaults missing usage to zero (an upstream loss,
/// see the module documentation), so an all-zero record cannot distinguish
/// reported zeros from that default and stays unknown. Any nonzero field
/// establishes presence — the default cannot manufacture a nonzero;
/// field-level presence within a reported call is not recoverable from the
/// record.
fn present_usage(usage: &Usage) -> Option<SettledUsage> {
    (*usage != Usage::default()).then_some(SettledUsage {
        prompt_tokens: u64::from(usage.prompt_tokens),
        cached_prompt_tokens: u64::from(usage.cached_prompt_tokens),
        completion_tokens: u64::from(usage.completion_tokens),
    })
}

/// The `LiveModelToolSpans` capability a run's agent driver can truthfully
/// provide (the model-start / live tool spans row): the native endpoint driver attaches the trajectory-record tap
/// per trial, so spans are available; an external agent's model route is
/// its provider's own environment and never produces live spans.
///
/// `Available` asserts the record tap is attached at the trial worker (the
/// attach seam in `trial_worker::open_session`): wire this
/// decision into the run's capability map only together with that attach.
#[must_use]
pub fn live_span_capability(
    kind: &crate::runs::scheduler::run_config::AgentKind,
) -> CapabilityStatus {
    match kind {
        crate::runs::scheduler::run_config::AgentKind::Native => CapabilityStatus::Available,
        crate::runs::scheduler::run_config::AgentKind::External => CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::AgentKindUnsupported,
                Some(
                    "an external agent's model evidence is finalized after the agent phase; \
                     it never produces live model/tool spans",
                ),
            ),
        },
    }
}

/// The `SettledModelCalls` capability for an EXTERNAL-agent run.
///
/// Unconditionally `Unavailable`: an external agent's model client runs in the
/// task container, off AIPerf's request plane, so nothing can produce settled
/// model evidence for this agent kind, in any configuration; the capability never reads `Available`.
#[must_use]
pub fn external_settled_capability() -> CapabilityStatus {
    CapabilityStatus::Unavailable {
        reason: TypedReason::new(
            ReasonCode::NotConfigured,
            Some(
                "the external agent's model client runs in the task container, off AIPerf's \
                 request plane, so this run produces no settled model evidence",
            ),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::observe::sink::recording::RecordingSink;
    use crate::model::wire::trial::identity::RepetitionKey;
    use aiperf_core::model::agent::limits::AgentCounters;
    use aiperf_core::model::agent::limits::AgentTimeLedger;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    use aiperf_core::model::agent::tool::DenyReason;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::Blob;
    use aiperf_core::model::agent::trajectory::ChildStartedEvent;
    use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
    use aiperf_core::model::agent::trajectory::CompactionTier;
    use aiperf_core::model::agent::trajectory::CompactionTrigger;
    use aiperf_core::model::agent::trajectory::ContextCompactionEvent;
    use aiperf_core::model::agent::trajectory::FormatErrorEvent;
    use aiperf_core::model::agent::trajectory::FormatErrorKind;
    use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallFailedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::StartedEvent;
    use aiperf_core::model::agent::trajectory::StoppedEvent;
    use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::TrajectoryEvent;
    use aiperf_core::model::agent::trajectory::Usage;
    use aiperf_core::model::agent::trajectory::WaitKind;
    use aiperf_core::model::agent::trajectory::WaitedEvent;
    use aiperf_core::model::exchange::measure::FinishReason;
    use aiperf_core::model::exchange::wire::ToolCallId;
    use bytes::Bytes;
    use uuid::Uuid;

    fn trial() -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "profile-a".to_owned(),
                task_id: "task-1".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        }
    }

    fn blob(payload: &'static [u8]) -> Blob {
        Blob::stored(0, Bytes::from_static(payload))
    }

    fn record(path: &AgentPath, seq: u64, at_ns: i64, event: TrajectoryEvent) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq,
            path: path.clone(),
            at_ns,
            event,
        }
    }

    fn started(path: &AgentPath, session_id: &str, parent: Option<ToolCallId>) -> TrajectoryRecord {
        let spec =
            aiperf_workloads::agent::presets::echo_spec(4, "task").expect("the echo spec resolves");
        record(
            path,
            0,
            1_000,
            TrajectoryEvent::Started(Box::new(StartedEvent {
                program: spec.definition_digest.clone(),
                limits: spec.limits.clone(),
                parent_call: parent,
                session_id: session_id.to_owned(),
            })),
        )
    }

    fn planned(path: &AgentPath, call: u32, at_ns: i64) -> TrajectoryRecord {
        record(
            path,
            1,
            at_ns,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(call),
                appended: vec![blob(b"appended")],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(b"sampling"),
                max_output_tokens: Some(64),
            }),
        )
    }

    fn first_token(path: &AgentPath, call: u32, at_ns: i64) -> TrajectoryRecord {
        record(
            path,
            2,
            at_ns,
            TrajectoryEvent::ModelCallFirstToken(ModelCallFirstTokenEvent {
                call: ModelCallIndex::new(call),
            }),
        )
    }

    fn completed(path: &AgentPath, call: u32, at_ns: i64, usage: Usage) -> TrajectoryRecord {
        record(
            path,
            3,
            at_ns,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(call),
                message: blob(b"message"),
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage,
                record_uuid: Uuid::from_u128(0xabcd),
            }),
        )
    }

    fn stopped(path: &AgentPath, stop: AgentStopReason) -> TrajectoryRecord {
        record(
            path,
            9,
            9_000,
            TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop,
                ledger: AgentTimeLedger {
                    wall_time_ns: 8_000,
                    queue_ns: 0,
                    provision_ns: 0,
                    backoff_ns: 0,
                    sink_ns: 0,
                },
                counters: AgentCounters {
                    model_calls: 7,
                    tool_calls: 5,
                    uncached_input_tokens: 0,
                    cached_input_tokens: 0,
                    output_tokens: 0,
                    format_errors: 0,
                },
            })),
        )
    }

    fn tool_planned(path: &AgentPath, call_id: &str, tool: &str) -> TrajectoryRecord {
        record(
            path,
            4,
            4_000,
            TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new(call_id).expect("valid call id"),
                tool: tool.to_owned(),
                args: blob(b"args"),
            }),
        )
    }

    fn tool_completed(
        path: &AgentPath,
        call_id: &str,
        termination: RecordedTermination,
    ) -> TrajectoryRecord {
        record(
            path,
            5,
            5_000,
            TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: ToolCallId::new(call_id).expect("valid call id"),
                termination,
                output: blob(b"output"),
                raw_output_bytes: 23,
                duration_ns: 55_000,
            }),
        )
    }

    fn observer() -> (Arc<RecordingSink>, TrialSpanObserver) {
        let sink = Arc::new(RecordingSink::default());
        let observer = TrialSpanObserver::new(
            sink.clone(),
            "run-1".to_owned(),
            ObservationEpoch(3),
            Arc::new(AtomicU64::new(0)),
            trial(),
        );
        (sink, observer)
    }

    fn session_entity(session: &str) -> EntityId {
        EntityId::Session {
            trial: trial(),
            session: session.to_owned(),
        }
    }

    fn call_entity(session: &str, call_index: u64) -> EntityId {
        EntityId::ModelCall {
            trial: trial(),
            session: session.to_owned(),
            call_index,
        }
    }

    fn invocation_entity(session: &str, invocation: &str) -> EntityId {
        EntityId::ToolInvocation {
            trial: trial(),
            session: session.to_owned(),
            invocation: invocation.to_owned(),
        }
    }

    #[test]
    fn session_open_and_stop_project_against_the_delegation_path() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        let child = root.child(2);
        observer.observe(&started(&root, "root-uuid", None));
        observer.observe(&started(
            &child,
            "child-uuid",
            Some(ToolCallId::new("delegate-0").expect("valid call id")),
        ));
        observer.observe(&stopped(&child, AgentStopReason::Submitted));
        observer.observe(&stopped(&root, AgentStopReason::Submitted));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 4);
        for envelope in &envelopes {
            assert_eq!(envelope.run_id, "run-1");
            assert_eq!(envelope.observation_epoch, ObservationEpoch(3));
            assert_eq!(envelope.authority, Authority::ProvisionalObservation);
            assert_eq!(envelope.observed_at_ns, 0);
            assert_eq!(envelope.journal, None);
            assert_eq!(envelope.producer, None);
        }
        assert_eq!(envelopes[0].entity_id, session_entity("[]"));
        assert_eq!(
            envelopes[0].payload,
            ObservationPayload::SessionStarted {
                parent: None,
                session_uuid: Some("root-uuid".to_owned()),
            }
        );
        // A delegated child's parent edge is its delegation path's parent —
        // the entity-identity space, not the request-plane UUID.
        assert_eq!(envelopes[1].entity_id, session_entity("[2]"));
        assert_eq!(
            envelopes[1].payload,
            ObservationPayload::SessionStarted {
                parent: Some("[]".to_owned()),
                session_uuid: Some("child-uuid".to_owned()),
            }
        );
        assert_eq!(envelopes[2].entity_id, session_entity("[2]"));
        assert_eq!(
            envelopes[2].payload,
            ObservationPayload::SessionStopped {
                stop: Some(AgentStopReason::Submitted),
                model_calls: 0,
                tool_calls: 0,
            }
        );
        assert_eq!(envelopes[3].entity_id, session_entity("[]"));
    }

    #[test]
    fn model_call_lifecycle_projects_started_first_token_and_settled() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        observer.observe(&planned(&root, 0, 1_000));
        observer.observe(&first_token(&root, 0, 1_600));
        observer.observe(&completed(
            &root,
            0,
            5_000,
            Usage {
                prompt_tokens: 120,
                cached_prompt_tokens: 100,
                completion_tokens: 7,
            },
        ));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 3);
        assert_eq!(envelopes[0].entity_id, call_entity("[]", 0));
        assert_eq!(
            envelopes[0].payload,
            ObservationPayload::ModelCallStarted {
                max_output_tokens: Some(64),
            }
        );
        assert_eq!(envelopes[1].entity_id, call_entity("[]", 0));
        assert_eq!(
            envelopes[1].payload,
            ObservationPayload::ModelCallFirstTokenObserved {}
        );
        // The true first-token instant is monotonic, never wall time: it
        // rides as the measured issue-to-first-token duration.
        assert_eq!(
            envelopes[1].producer,
            Some(ProducerTiming {
                wall_started_at_ns: None,
                monotonic_duration_ns: Some(600),
            })
        );
        assert_eq!(envelopes[2].entity_id, call_entity("[]", 0));
        assert_eq!(
            envelopes[2].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: Some(4_000),
                time_to_first_token_ns: Some(600),
                usage: Some(SettledUsage {
                    prompt_tokens: 120,
                    cached_prompt_tokens: 100,
                    completion_tokens: 7,
                }),
                record_uuid: Some(Uuid::from_u128(0xabcd).to_string()),
            }
        );
    }

    #[test]
    fn unknown_timing_and_usage_stay_absent_never_zero() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        // A completion whose planned record was never observed reports
        // unknown timing, not a zero duration; a zero-carrying completion
        // cannot establish the provider reported usage (the request plane
        // defaults missing usage to zero), so usage stays absent, never a
        // known zero.
        observer.observe(&completed(&root, 4, 5_000, Usage::default()));
        // An issued provider failure carries no completion facts.
        observer.observe(&planned(&root, 5, 6_000));
        observer.observe(&record(
            &root,
            6,
            6_500,
            TrajectoryEvent::ModelCallFailed(ModelCallFailedEvent {
                call: ModelCallIndex::new(5),
                class: ProviderFailureClass::Unavailable,
            }),
        ));
        // A plan-level rejection (no finish frame) has UNKNOWN usage; its
        // record's zero is the artifact's fill, never a measurement.
        observer.observe(&planned(&root, 6, 7_000));
        observer.observe(&record(
            &root,
            7,
            7_500,
            TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(6),
                kind: FormatErrorKind::NoToolCall,
                usage: Usage::default(),
                message: None,
                tool_calls: Vec::new(),
                finish: None,
                record_uuid: Some(Uuid::from_u128(0x1234)),
            }),
        ));
        // A settled-then-rejected reply carries the genuine reported usage.
        observer.observe(&planned(&root, 7, 8_000));
        observer.observe(&record(
            &root,
            8,
            8_500,
            TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(7),
                kind: FormatErrorKind::Length,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 2,
                    completion_tokens: 3,
                },
                message: Some(blob(b"rejected")),
                tool_calls: Vec::new(),
                finish: Some(FinishReason::Length),
                record_uuid: Some(Uuid::from_u128(0x5678)),
            }),
        ));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 7);
        assert_eq!(
            envelopes[0].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: Some(Uuid::from_u128(0xabcd).to_string()),
            }
        );
        assert_eq!(
            envelopes[2].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            }
        );
        assert_eq!(
            envelopes[4].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: Some(Uuid::from_u128(0x1234).to_string()),
            }
        );
        assert_eq!(
            envelopes[6].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: Some(SettledUsage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 2,
                    completion_tokens: 3,
                }),
                record_uuid: Some(Uuid::from_u128(0x5678).to_string()),
            }
        );
    }

    #[test]
    fn a_provider_overflow_compaction_settles_the_issued_call() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        observer.observe(&planned(&root, 0, 1_000));
        // The provider-overflow trigger settles the issued call; the record's
        // usage is the summarization sub-calls', never the rejected call's.
        observer.observe(&record(
            &root,
            2,
            9_000,
            TrajectoryEvent::ContextCompaction(ContextCompactionEvent {
                call: Some(ModelCallIndex::new(0)),
                trigger: CompactionTrigger::ProviderOverflow,
                tier: CompactionTier::Summarized,
                retained: 1,
                dropped: 2,
                history: vec![blob(b"history")],
                policy_records: vec![],
                usage: Usage {
                    prompt_tokens: 999,
                    cached_prompt_tokens: 0,
                    completion_tokens: 88,
                },
            }),
        ));
        // Projected/proactive triggers settle no call.
        observer.observe(&record(
            &root,
            3,
            9_500,
            TrajectoryEvent::ContextCompaction(ContextCompactionEvent {
                call: None,
                trigger: CompactionTrigger::ProactiveThreshold,
                tier: CompactionTier::ShortSummary,
                retained: 0,
                dropped: 0,
                history: vec![blob(b"history")],
                policy_records: vec![],
                usage: Usage::default(),
            }),
        ));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 2);
        assert_eq!(envelopes[1].entity_id, call_entity("[]", 0));
        assert_eq!(
            envelopes[1].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            }
        );
    }

    #[test]
    fn tool_invocations_project_with_their_own_settlement_class() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        observer.observe(&tool_planned(&root, "call_1", "bash"));
        // A nonzero exit is NOT a failure: the status itself is evidence.
        let terminations = [
            (
                RecordedTermination::Exited { code: 0 },
                ToolTermination::Completed,
            ),
            (
                RecordedTermination::Exited { code: 1 },
                ToolTermination::Completed,
            ),
            (
                RecordedTermination::Running { after_ns: 5 },
                ToolTermination::Completed,
            ),
            (
                RecordedTermination::ConfirmationAnswered,
                ToolTermination::Completed,
            ),
            (
                RecordedTermination::TimedOut { after_ns: 9 },
                ToolTermination::Timeout,
            ),
            (
                RecordedTermination::Denied {
                    reason: DenyReason::AfterSubmit,
                },
                ToolTermination::Failed,
            ),
            (RecordedTermination::SandboxLost, ToolTermination::Failed),
            (RecordedTermination::Interrupted, ToolTermination::Cancelled),
        ];
        for (recorded, _expected) in &terminations {
            observer.observe(&tool_completed(&root, "call_1", *recorded));
        }

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 1 + terminations.len());
        // The invocation identity is the session's dense first-seen ordinal,
        // never the raw provider id.
        assert_eq!(envelopes[0].entity_id, invocation_entity("[]", "t1"));
        assert_eq!(
            envelopes[0].payload,
            ObservationPayload::ToolInvocationStarted {
                tool: "bash".to_owned(),
            }
        );
        for (envelope, (recorded, expected)) in envelopes[1..].iter().zip(terminations) {
            assert_eq!(envelope.entity_id, invocation_entity("[]", "t1"));
            assert_eq!(
                envelope.payload,
                ObservationPayload::ToolInvocationSettled {
                    termination: expected,
                    duration_ns: Some(55_000),
                    output_bytes: Some(23),
                },
                "recorded termination {recorded:?}",
            );
        }
    }

    #[test]
    fn session_stop_reports_the_sessions_own_settled_counts() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        let child = root.child(0);
        observer.observe(&started(&root, "root-uuid", None));
        observer.observe(&started(
            &child,
            "child-uuid",
            Some(ToolCallId::new("delegate-0").expect("valid call id")),
        ));
        // Two root model settles and one root tool settle.
        observer.observe(&planned(&root, 0, 1_000));
        observer.observe(&completed(&root, 0, 2_000, Usage::default()));
        observer.observe(&planned(&root, 1, 3_000));
        observer.observe(&record(
            &root,
            5,
            4_000,
            TrajectoryEvent::ModelCallFailed(ModelCallFailedEvent {
                call: ModelCallIndex::new(1),
                class: ProviderFailureClass::Unavailable,
            }),
        ));
        observer.observe(&tool_planned(&root, "call_1", "bash"));
        observer.observe(&tool_completed(
            &root,
            "call_1",
            RecordedTermination::Exited { code: 3 },
        ));
        // One child model settle: it must not fold into the root's counts.
        observer.observe(&planned(&child, 0, 5_000));
        observer.observe(&completed(&child, 0, 6_000, Usage::default()));
        observer.observe(&stopped(&child, AgentStopReason::Submitted));
        observer.observe(&stopped(&root, AgentStopReason::Submitted));

        let envelopes = sink.envelopes();
        let session_stops: Vec<&ObservationPayload> = envelopes
            .iter()
            .filter_map(|envelope| match &envelope.payload {
                ObservationPayload::SessionStopped { .. } => Some(&envelope.payload),
                _ => None,
            })
            .collect();
        assert_eq!(
            session_stops,
            [
                &ObservationPayload::SessionStopped {
                    stop: Some(AgentStopReason::Submitted),
                    model_calls: 1,
                    tool_calls: 0,
                },
                &ObservationPayload::SessionStopped {
                    stop: Some(AgentStopReason::Submitted),
                    model_calls: 2,
                    tool_calls: 1,
                },
            ]
        );
    }

    #[test]
    fn waits_and_the_parents_delegation_view_emit_no_span() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        let spec =
            aiperf_workloads::agent::presets::echo_spec(4, "task").expect("the echo spec resolves");
        observer.observe(&record(
            &root,
            1,
            1_000,
            TrajectoryEvent::Waited(WaitedEvent {
                kind: WaitKind::Queue,
                ns: 5,
            }),
        ));
        observer.observe(&record(
            &root,
            2,
            2_000,
            TrajectoryEvent::ChildStarted(Box::new(ChildStartedEvent {
                child: root.child(0),
                program: spec.definition_digest.clone(),
                limits: spec.limits.clone(),
            })),
        ));
        observer.observe(&record(
            &root,
            3,
            3_000,
            TrajectoryEvent::ChildStopped(ChildStoppedEvent {
                child: root.child(0),
                stop: AgentStopReason::Submitted,
                counters: AgentCounters {
                    model_calls: 3,
                    tool_calls: 2,
                    uncached_input_tokens: 0,
                    cached_input_tokens: 0,
                    output_tokens: 0,
                    format_errors: 0,
                },
            }),
        ));
        assert!(sink.envelopes().is_empty());
    }

    #[test]
    fn child_identities_stay_in_the_delegation_path_space() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        let child = root.child(0);
        // The same call index and the same wire call id under two sessions
        // are distinct entities.
        observer.observe(&planned(&root, 0, 1_000));
        observer.observe(&planned(&child, 0, 2_000));
        observer.observe(&tool_planned(&root, "call_1", "bash"));
        observer.observe(&tool_planned(&child, "call_1", "bash"));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 4);
        assert_eq!(envelopes[0].entity_id, call_entity("[]", 0));
        assert_eq!(envelopes[1].entity_id, call_entity("[0]", 0));
        // Invocation ordinals are per-session: the same raw id under two
        // sessions is each session's first-seen ordinal, and the entities
        // stay distinct through the session segment.
        assert_eq!(envelopes[2].entity_id, invocation_entity("[]", "t1"));
        assert_eq!(envelopes[3].entity_id, invocation_entity("[0]", "t1"));
    }

    #[test]
    fn provider_tool_call_ids_never_reach_the_stream() {
        let (sink, observer) = observer();
        let root = AgentPath::root();
        // A provider-authored id carrying a credential-shaped value: the tap
        // sees records pre-redaction, so the id must never reach the stream —
        // the persistence writer redacts exactly these ids from its own copy.
        let secret = "call_sk-live-9f8e7d6c5b4a";
        observer.observe(&tool_planned(&root, secret, "bash"));
        observer.observe(&tool_planned(&root, "call_2", "read"));
        observer.observe(&tool_completed(
            &root,
            secret,
            RecordedTermination::Exited { code: 0 },
        ));
        observer.observe(&tool_completed(
            &root,
            "call_2",
            RecordedTermination::Exited { code: 1 },
        ));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 4);
        // First-seen order assigns the dense per-session ordinals, and the
        // same raw id keeps its ordinal across its plan and settle.
        assert_eq!(envelopes[0].entity_id, invocation_entity("[]", "t1"));
        assert_eq!(envelopes[1].entity_id, invocation_entity("[]", "t2"));
        assert_eq!(envelopes[2].entity_id, invocation_entity("[]", "t1"));
        assert_eq!(envelopes[3].entity_id, invocation_entity("[]", "t2"));
        // The raw provider id appears nowhere: not as an entity key, not in
        // any payload. The sealed trajectory remains the join path through
        // record identity.
        for envelope in &envelopes {
            let serialized = serde_json::to_string(envelope).expect("serializes");
            assert!(
                !serialized.contains(secret),
                "the provider-authored id never reaches the stream: {serialized}"
            );
        }
    }

    #[test]
    fn the_observer_shares_the_adapters_revision_space() {
        use crate::runs::scheduler::live::EvalRunLive as _;
        use crate::runs::scheduler::observe::ObservationAdapter;

        let sink = Arc::new(RecordingSink::default());
        let adapter =
            ObservationAdapter::new(sink.clone(), "run-9".to_owned(), ObservationEpoch(4));
        let observer = adapter.trial_span_observer(&trial());
        let key = trial();
        adapter.stage(&key, crate::model::wire::trial::stage::TrialStage::Agent);
        observer.observe(&planned(&AgentPath::root(), 0, 1_000));
        observer.observe(&completed(&AgentPath::root(), 0, 2_000, Usage::default()));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 3);
        for envelope in &envelopes {
            assert_eq!(envelope.run_id, "run-9");
            assert_eq!(envelope.observation_epoch, ObservationEpoch(4));
        }
        let revisions: Vec<u64> = envelopes
            .iter()
            .map(|envelope| envelope.entity_revision.0)
            .collect();
        assert_eq!(revisions, [0, 1, 2]);
    }

    #[test]
    fn a_disabled_sink_is_never_emitted_into() {
        struct DisabledSink;
        impl ObservationSink for DisabledSink {
            fn is_enabled(&self) -> bool {
                false
            }
            fn emit(&self, _draft: EnvelopeDraft) {
                panic!("a disabled sink must not be emitted into");
            }
        }
        let observer = TrialSpanObserver::new(
            Arc::new(DisabledSink),
            "run-1".to_owned(),
            ObservationEpoch(0),
            Arc::new(AtomicU64::new(0)),
            trial(),
        );
        let root = AgentPath::root();
        observer.observe(&started(&root, "root-uuid", None));
        observer.observe(&planned(&root, 0, 1_000));
        observer.observe(&completed(&root, 0, 2_000, Usage::default()));
        observer.observe(&stopped(&root, AgentStopReason::Submitted));
    }

    #[test]
    fn into_record_callback_adapts_to_the_producer_tap() {
        let (sink, observer) = observer();
        let callback = observer.into_record_callback();
        callback(&planned(&AgentPath::root(), 0, 1_000));
        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 1);
        assert!(matches!(
            envelopes[0].payload,
            ObservationPayload::ModelCallStarted {
                max_output_tokens: Some(64)
            }
        ));
    }

    #[test]
    fn capability_decisions_follow_the_driver_honestly() {
        assert_eq!(
            live_span_capability(&crate::runs::scheduler::run_config::AgentKind::Native),
            CapabilityStatus::Available
        );
        let external =
            live_span_capability(&crate::runs::scheduler::run_config::AgentKind::External);
        assert!(
            matches!(
                external,
                CapabilityStatus::Unsupported {
                    reason: TypedReason {
                        code: ReasonCode::AgentKindUnsupported,
                        ..
                    }
                }
            ),
            "external agents never produce live spans: {external:?}"
        );
        let external = external_settled_capability();
        assert!(
            matches!(
                external,
                CapabilityStatus::Unavailable {
                    reason: TypedReason {
                        code: ReasonCode::NotConfigured,
                        ..
                    }
                }
            ),
            "an external agent never produces settled evidence: {external:?}"
        );
    }

    #[test]
    fn payload_kinds_match_the_contract_tags() {
        // The envelope's wire `kind` tag is the payload's snake-case variant
        // name; the span payloads' tags are the contract's.
        let (sink, observer) = observer();
        let root = AgentPath::root();
        observer.observe(&planned(&root, 0, 1_000));
        let envelopes = sink.envelopes();
        let serialized = serde_json::to_value(&envelopes[0].payload).expect("serializes");
        assert_eq!(serialized["kind"], "model_call_started");
    }
}
