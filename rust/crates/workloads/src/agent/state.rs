// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pure agent state machine: its state is exactly the fold of the
//! trajectory records it has applied.
//!
//! Purity contract: no I/O, no clock reads, no task spawning, and no
//! randomness. `open`, `decide`, `record` and `apply` are deterministic
//! functions of the spec and the record stream, so a replayed log reproduces
//! the live state at every prefix.
//!
//! Fold discipline enforced on apply (the trajectory may be imported as
//! hostile input): `seq` strictly increases within the session (the
//! trial-wide dense sequence is the shared sink's, and a delegated child's
//! records interleave into it) and a root session's `started` record is the
//! trial's first (seq zero), every record's path is the session's own,
//! timestamps never regress, nothing follows the terminal
//! `stopped` record, calls are planned before they settle and settle at most
//! once, a new model call is never planned while the previous call is
//! unsettled or while tool calls are pending, a completion never redeclares
//! a tool-call id, a tool plan must answer a declaration of the latest
//! completed model call with the same name and argument bytes, the terminal
//! record's ledger and counters must equal the fold's, and every stored blob
//! carries its in-memory payload (records
//! reloaded from disk are rehydrated through the
//! [`BlobResolver`] before they reach `apply`).
//! A rejected `apply` leaves the state untouched, so the fold property holds
//! at the rejection edge too.

use std::collections::HashMap;
use std::sync::Arc;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::ToolConcurrency;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::ChildStartedEvent;
use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
use aiperf_core::model::agent::trajectory::FormatErrorEvent;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallFailedEvent;
use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::agent::trajectory::WaitedEvent;
use aiperf_core::model::exchange::wire::ToolCallId;
use smallvec::SmallVec;

use crate::agent::action::{
    AgentAction, AgentActionResult, ChildSpec, ModelCall, RecordBatch, ToolBatch,
};
use crate::agent::blobs::{BlobResolveError, BlobResolver};
use crate::agent::delegation::DELEGATE_TOOL;

/// Errors from folding a trajectory record into the state machine.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentStateError {
    /// `replay` was given no records.
    #[error("trajectory log is empty")]
    EmptyLog,
    /// The first record was not `started`.
    #[error("first trajectory record must be started, found {actual}")]
    MissingStarted {
        /// The actual first event's wire name.
        actual: &'static str,
    },
    /// A second `started` record arrived.
    #[error("duplicate started record at seq {seq}")]
    DuplicateStarted {
        /// The offending record's sequence number.
        seq: u64,
    },
    /// A record's `seq` did not advance past the session's previous record.
    #[error("sequence regression: expected seq at least {minimum}, found {actual}")]
    SequenceRegression {
        /// The lowest admissible sequence number.
        minimum: u64,
        /// The record's actual sequence number.
        actual: u64,
    },
    /// A root session's `started` record was not the trial's first record.
    #[error("root session started at seq {seq}; the root is the trial's first record")]
    RootStartedLate {
        /// The `started` record's sequence number.
        seq: u64,
    },
    /// `sequence_started` was called on a machine that has folded more than
    /// its `started` record.
    #[error("the started record can be sequenced only before any other record ({folded} folded)")]
    StartedAlreadyFollowed {
        /// How many records the machine has folded.
        folded: u64,
    },
    /// A record's path was not the session's own path.
    #[error("record path {actual} does not match the session path {expected}")]
    PathMismatch {
        /// The session's path.
        expected: AgentPath,
        /// The record's path.
        actual: AgentPath,
    },
    /// A record's timestamp regressed.
    #[error("record timestamp regressed: {previous} then {actual}")]
    ClockRegression {
        /// The previous record's timestamp.
        previous: i64,
        /// The offending record's timestamp.
        actual: i64,
    },
    /// An event arrived after the terminal `stopped` record.
    #[error("event at seq {seq} arrived after the terminal stopped record")]
    AfterStop {
        /// The offending record's sequence number.
        seq: u64,
    },
    /// A model call was planned out of dense order.
    #[error("model call {actual} planned out of order; the next index is {expected}")]
    ModelCallOrder {
        /// The next expected call index.
        expected: u32,
        /// The record's call index.
        actual: u32,
    },
    /// A settlement named a call that was never planned.
    #[error("model call {0} was never planned")]
    ModelCallNotPlanned(u32),
    /// A second settlement arrived for a call.
    #[error("model call {0} is already settled")]
    ModelCallAlreadySettled(u32),
    /// A duplicate first-token observation.
    #[error("first token for model call {0} was already recorded")]
    FirstTokenAlreadyRecorded(u32),
    /// A first-token observation arrived after the call settled.
    #[error("first token for model call {0} arrived after the call settled")]
    FirstTokenAfterSettle(u32),
    /// A new model call was planned while tool calls were still pending.
    #[error("model call planned while {pending} tool call(s) are pending")]
    ToolsPending {
        /// How many tool calls are still unanswered.
        pending: usize,
    },
    /// A new model call was planned while the previous call had not settled.
    #[error("model call {0} has not settled; cannot plan the next call")]
    ModelCallNotSettled(u32),
    /// A completed call declared a tool-call id that was already declared.
    #[error("tool call id {0} was already declared")]
    ToolCallIdReused(String),
    /// A tool call was planned twice.
    #[error("tool call {0} was already planned")]
    ToolCallAlreadyPlanned(String),
    /// A tool plan named no declaration of the latest completed model call.
    #[error("tool call {0} was never declared by the latest completed model call")]
    ToolCallNotDeclared(String),
    /// A tool plan's name or argument payload differs from its declaration.
    #[error("tool call {0} does not match its declaration")]
    ToolCallPlanMismatch(String),
    /// A tool settlement named an unplanned call.
    #[error("tool call {0} was never planned")]
    ToolCallNotPlanned(String),
    /// A second settlement arrived for a tool call.
    #[error("tool call {0} is already settled")]
    ToolCallAlreadySettled(String),
    /// A child's path did not extend the session's path by one segment.
    #[error("child path {child} is not a direct child of session path {parent}")]
    InvalidChildPath {
        /// The session's path.
        parent: AgentPath,
        /// The offending child path.
        child: AgentPath,
    },
    /// A child started twice.
    #[error("child {0} was already started")]
    ChildAlreadyStarted(AgentPath),
    /// A child stop named an unknown child.
    #[error("child {0} was never started")]
    ChildNotStarted(AgentPath),
    /// A child stopped twice.
    #[error("child {0} is already stopped")]
    ChildAlreadyStopped(AgentPath),
    /// A stored blob reached `apply` without its in-memory payload.
    #[error("stored blob {reference:?} carries no in-memory payload")]
    MissingPayload {
        /// The reference lacking a payload.
        reference: BlobRef,
    },
    /// An elided blob cannot be folded (a redacted export is not replayable).
    #[error("elided blob of {len} bytes cannot be folded into the state machine")]
    BlobElided {
        /// The elided payload's declared length.
        len: u64,
    },
    /// A resolved payload's length did not match its reference.
    #[error("blob payload length {actual} does not match reference length {expected}")]
    BlobLengthMismatch {
        /// The reference's declared length.
        expected: u64,
        /// The resolved payload's length.
        actual: u64,
    },
    /// The terminal record's ledger disagreed with the folded waits.
    #[error("stopped record's ledger {actual:?} does not match the fold's {expected:?}")]
    TerminalLedgerMismatch {
        /// The ledger derived from the fold.
        expected: AgentTimeLedger,
        /// The ledger the record carried.
        actual: AgentTimeLedger,
    },
    /// The terminal record's counters disagreed with the folded counters.
    #[error("stopped record's counters {actual:?} do not match the fold's {expected:?}")]
    TerminalCountersMismatch {
        /// The counters derived from the fold.
        expected: AgentCounters,
        /// The counters the record carried.
        actual: AgentCounters,
    },
    /// Blob resolution failed during replay.
    #[error("blob resolution failed: {0}")]
    Resolve(#[from] BlobResolveError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelSettlement {
    Completed(Box<ModelCallCompletedEvent>),
    Failed(ProviderFailureClass),
    FormatError(FormatErrorKind),
    /// The provider rejected the call for context length and the session
    /// recovered by compaction (`context_compaction` settles the issued call;
    /// Harbor continues the same playback).
    ContextOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelCallFold {
    planned: ModelCallPlannedEvent,
    has_first_token: bool,
    settlement: Option<ModelSettlement>,
}

impl ModelCallFold {
    fn is_settled(&self) -> bool {
        self.settlement.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ToolCallFold {
    planned: ToolCallPlannedEvent,
    outcome: Option<Box<ToolCallCompletedEvent>>,
}

impl ToolCallFold {
    fn is_settled(&self) -> bool {
        self.outcome.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChildFold {
    path: AgentPath,
    program: AgentDefinitionDigest,
    limits: AgentLimits,
    stop: Option<AgentStopReason>,
}

/// The folded state of one agent session: exactly a function of the records
/// applied so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentState {
    is_started: bool,
    session_id: String,
    path: AgentPath,
    started_at_ns: i64,
    definition_digest: Option<AgentDefinitionDigest>,
    parent_call: Option<ToolCallId>,
    next_seq: u64,
    folded_records: u64,
    last_at_ns: i64,
    calls: Vec<ModelCallFold>,
    tools: Vec<ToolCallFold>,
    tool_index: HashMap<ToolCallId, usize>,
    children: Vec<ChildFold>,
    stop: Option<StoppedEvent>,
    queue_ns: u64,
    provision_ns: u64,
    backoff_ns: u64,
    sink_ns: u64,
    counters: AgentCounters,
}

impl AgentState {
    fn new() -> Self {
        Self {
            is_started: false,
            session_id: String::new(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: None,
            parent_call: None,
            next_seq: 0,
            folded_records: 0,
            last_at_ns: i64::MIN,
            calls: Vec::new(),
            tools: Vec::new(),
            tool_index: HashMap::new(),
            children: Vec::new(),
            stop: None,
            queue_ns: 0,
            provision_ns: 0,
            backoff_ns: 0,
            sink_ns: 0,
            counters: AgentCounters::default(),
        }
    }

    /// Whether the `started` record has been folded.
    pub fn is_started(&self) -> bool {
        self.is_started
    }

    /// The request-plane session identity.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The session's delegation path.
    pub fn path(&self) -> &AgentPath {
        &self.path
    }

    /// Session start timestamp in nanoseconds.
    pub fn started_at_ns(&self) -> i64 {
        self.started_at_ns
    }

    /// The resolved program digest.
    pub fn definition_digest(&self) -> Option<&AgentDefinitionDigest> {
        self.definition_digest.as_ref()
    }

    /// The parent tool call that delegated this session, when a child.
    pub fn parent_call(&self) -> Option<&ToolCallId> {
        self.parent_call.as_ref()
    }

    /// The lowest sequence number this session's next record may carry: one
    /// past its previous record. A sink the session owns alone assigns exactly
    /// this; the trial's shared sink assigns at least this.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// The number of model calls planned so far.
    pub fn model_call_count(&self) -> usize {
        self.calls.len()
    }

    /// The number of tool calls planned so far.
    pub fn tool_call_count(&self) -> usize {
        self.tools.len()
    }

    /// The number of children started so far.
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Whether the terminal `stopped` record has been folded.
    pub fn is_stopped(&self) -> bool {
        self.stop.is_some()
    }

    /// The terminal stop, once folded.
    pub fn stop(&self) -> Option<&StoppedEvent> {
        self.stop.as_ref()
    }

    /// The folded counters so far.
    pub fn counters(&self) -> &AgentCounters {
        &self.counters
    }

    /// The folded wait-time buckets so far (wall time is only known at stop).
    pub fn wait_totals(&self) -> (u64, u64, u64, u64) {
        (
            self.queue_ns,
            self.provision_ns,
            self.backoff_ns,
            self.sink_ns,
        )
    }

    /// Whether a model call's first-token observation has been folded.
    pub fn model_call_has_first_token(&self, call: ModelCallIndex) -> bool {
        self.calls
            .get(call.get() as usize)
            .is_some_and(|fold| fold.has_first_token)
    }

    /// One tool call's plan, when it exists.
    pub fn tool_call_plan(&self, call_id: &ToolCallId) -> Option<&ToolCallPlannedEvent> {
        self.tool_index
            .get(call_id)
            .map(|index| &self.tools[*index].planned)
    }

    /// One started child's folded record: its program digest, granted limits,
    /// and its stop once folded.
    pub fn child(
        &self,
        path: &AgentPath,
    ) -> Option<(
        &AgentDefinitionDigest,
        &AgentLimits,
        Option<AgentStopReason>,
    )> {
        self.children
            .iter()
            .find(|child| &child.path == path)
            .map(|child| (&child.program, &child.limits, child.stop))
    }

    /// The latest completed model call, when any.
    fn latest_completed(&self) -> Option<&ModelCallCompletedEvent> {
        self.calls
            .iter()
            .rev()
            .find_map(|call| match &call.settlement {
                Some(ModelSettlement::Completed(event)) => Some(&**event),
                _ => None,
            })
    }

    fn pending_tool_count(&self) -> usize {
        let unsettled_planned = self.tools.iter().filter(|tool| !tool.is_settled()).count();
        let unplanned = self.latest_completed().map_or(0, |completed| {
            completed
                .tool_calls
                .iter()
                .filter(|header| !self.tool_index.contains_key(&header.call_id))
                .count()
        });
        unsettled_planned + unplanned
    }
}

/// The pure agent state machine: the agent-model vocabulary's first consumer.
///
/// Construct with [`Self::open`] (live) or [`Self::replay`] (from a log);
/// drive with [`Self::decide`] / [`Self::record`] / [`Self::apply`]. All four
/// are pure: the machine holds no clock, sink, or dispatcher.
#[derive(Debug)]
pub struct AgentStateMachine {
    spec: Arc<AgentSpec>,
    state: AgentState,
}

impl AgentStateMachine {
    /// Open a session: returns the machine with the `started` record already
    /// folded, plus that record for the caller to submit to the sink.
    pub fn open(spec: Arc<AgentSpec>, header: AgentHeader) -> (Self, TrajectoryRecord) {
        let AgentHeader {
            session_id,
            path,
            started_at_ns,
            definition_digest,
            parent_call,
        } = header;
        let event = Box::new(StartedEvent {
            program: definition_digest,
            limits: spec.limits.clone(),
            parent_call,
            session_id,
        });
        let mut machine = Self {
            spec,
            state: AgentState::new(),
        };
        machine.fold_started(&path, 0, started_at_ns, &event);
        let record = TrajectoryRecord {
            persistence: None,
            seq: 0,
            path,
            at_ns: started_at_ns,
            event: TrajectoryEvent::Started(event),
        };
        (machine, record)
    }

    /// Rebuild a machine from its recorded log, rehydrating each stored
    /// blob's payload through `blobs`. The log's first record must be
    /// `started`; the caller filters a shared trial log down to this
    /// session's path first (a foreign path is an error, never skipped).
    pub fn replay(
        spec: Arc<AgentSpec>,
        log: impl Iterator<Item = TrajectoryRecord>,
        blobs: &dyn BlobResolver,
    ) -> Result<Self, AgentStateError> {
        let mut machine = Self {
            spec,
            state: AgentState::new(),
        };
        let mut has_records = false;
        for record in log {
            let record = rehydrate(record, blobs)?;
            machine.apply(&record)?;
            has_records = true;
        }
        if !has_records {
            return Err(AgentStateError::EmptyLog);
        }
        Ok(machine)
    }

    /// The resolved spec this session runs.
    pub fn spec(&self) -> &Arc<AgentSpec> {
        &self.spec
    }

    /// The folded state.
    pub fn state(&self) -> &AgentState {
        &self.state
    }

    /// The next action, pure over the folded state.
    ///
    /// Once a terminal `stopped` record is folded this returns
    /// [`AgentAction::Finish`] forever. Otherwise, unanswered tool calls from
    /// the latest completed model call are batched (consecutive shared calls
    /// together; an exclusive or unknown call is a barrier; enabled built-in
    /// `delegate` calls form their own [`AgentAction::Delegate`] batch of at
    /// most `children.max_live`, or one when that bound is zero). Then a
    /// planned but unsettled call — possible at the tail of a replayed prefix
    /// — is re-driven rather than re-planned, and with nothing pending the
    /// next model call is issued. Limit checks,
    /// argument validation, the child carve, and stop decisions are the
    /// runner's: it records `stopped` instead of consulting `decide` again.
    pub fn decide(&self) -> AgentAction {
        debug_assert!(self.state.is_started, "decide before started is folded");
        if let Some(stop) = &self.state.stop {
            return AgentAction::Finish(stop.stop);
        }
        if let Some(action) = self.pending_action() {
            return action;
        }
        if let Some(in_flight) = self.state.calls.last().filter(|call| !call.is_settled()) {
            return AgentAction::CallModel(ModelCall {
                call: ModelCallIndex::new(self.state.calls.len() as u32 - 1),
                max_output_tokens: in_flight.planned.max_output_tokens,
            });
        }
        AgentAction::CallModel(ModelCall {
            call: ModelCallIndex::new(self.state.calls.len() as u32),
            max_output_tokens: self.spec.sampling.max_output_tokens,
        })
    }

    /// Translate one performed action's result into its trajectory records,
    /// stamped with the session's path and the session's `seq` lower bound
    /// from the fold.
    ///
    /// Pure: the machine is unchanged. Callers submit the returned records
    /// (the trial's sink assigns the final `seq`, never below the stamped
    /// bound) and then apply them before calling `record` again; `apply`
    /// enforces the strictly increasing order that makes that discipline fail
    /// closed.
    ///
    /// The `stopped` record's ledger and counters are derived from the fold:
    /// wall time is `at_ns` minus the session start, the wait buckets are the
    /// folded `waited` sums, and the counters are the folded counts — the
    /// recorded terminal snapshot is the fold, not a second accounting.
    pub fn record(&self, at_ns: i64, result: AgentActionResult) -> RecordBatch {
        let seq = self.state.next_seq;
        let path = self.state.path.clone();
        let event = match result {
            AgentActionResult::ModelPlanned {
                call,
                appended,
                policy_records,
                tools,
                sampling,
                max_output_tokens,
            } => TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call,
                appended,
                policy_records,
                tools,
                sampling,
                max_output_tokens,
            }),
            AgentActionResult::ModelFirstToken { call } => {
                TrajectoryEvent::ModelCallFirstToken(ModelCallFirstTokenEvent { call })
            }
            AgentActionResult::ModelCompleted {
                call,
                message,
                tool_calls,
                finish,
                usage,
                record_uuid,
            } => TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call,
                message,
                tool_calls,
                finish,
                usage,
                record_uuid,
            }),
            AgentActionResult::ModelFailed { call, class } => {
                TrajectoryEvent::ModelCallFailed(ModelCallFailedEvent { call, class })
            }
            AgentActionResult::ModelFormatError {
                call,
                kind,
                usage,
                message,
                tool_calls,
                finish,
                record_uuid,
            } => TrajectoryEvent::FormatError(FormatErrorEvent {
                call,
                kind,
                usage,
                message,
                tool_calls,
                finish,
                // The action boundary proves the linkage; the event keeps
                // `Option` solely to decode artifacts.
                record_uuid: Some(record_uuid),
            }),
            AgentActionResult::ContextCompaction {
                call,
                trigger,
                tier,
                retained,
                dropped,
                history,
                policy_records,
                usage,
            } => TrajectoryEvent::ContextCompaction(
                aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                    call,
                    trigger,
                    tier,
                    retained,
                    dropped,
                    history,
                    policy_records,
                    usage,
                },
            ),
            AgentActionResult::ToolPlanned {
                call_id,
                tool,
                args,
            } => TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id,
                tool,
                args,
            }),
            AgentActionResult::ToolCompleted {
                call_id,
                termination,
                output,
                raw_output_bytes,
                duration_ns,
            } => TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id,
                termination,
                output,
                raw_output_bytes,
                duration_ns,
            }),
            AgentActionResult::Waited { kind, ns } => {
                TrajectoryEvent::Waited(WaitedEvent { kind, ns })
            }
            AgentActionResult::ChildStarted {
                child,
                program,
                limits,
            } => TrajectoryEvent::ChildStarted(Box::new(ChildStartedEvent {
                child,
                program,
                limits,
            })),
            AgentActionResult::ChildStopped {
                child,
                stop,
                counters,
            } => TrajectoryEvent::ChildStopped(ChildStoppedEvent {
                child,
                stop,
                counters,
            }),
            AgentActionResult::Stopped { stop } => {
                let (queue_ns, provision_ns, backoff_ns, sink_ns) = self.state.wait_totals();
                TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                    stop,
                    ledger: AgentTimeLedger {
                        wall_time_ns: at_ns.saturating_sub(self.state.started_at_ns).max(0) as u64,
                        queue_ns,
                        provision_ns,
                        backoff_ns,
                        sink_ns,
                    },
                    counters: self.state.counters,
                }))
            }
        };
        let mut batch = SmallVec::new();
        batch.push(TrajectoryRecord {
            persistence: None,
            seq,
            path,
            at_ns,
            event,
        });
        batch
    }

    /// Fold one record into the state. See the module documentation for the
    /// enforced discipline; every violation is a typed error.
    pub fn apply(&mut self, rec: &TrajectoryRecord) -> Result<(), AgentStateError> {
        if self.state.is_started && rec.seq < self.state.next_seq {
            return Err(AgentStateError::SequenceRegression {
                minimum: self.state.next_seq,
                actual: rec.seq,
            });
        }
        if self.state.is_started && rec.path != self.state.path {
            return Err(AgentStateError::PathMismatch {
                expected: self.state.path.clone(),
                actual: rec.path.clone(),
            });
        }
        if rec.at_ns < self.state.last_at_ns {
            return Err(AgentStateError::ClockRegression {
                previous: self.state.last_at_ns,
                actual: rec.at_ns,
            });
        }
        if self.state.stop.is_some() {
            return Err(AgentStateError::AfterStop { seq: rec.seq });
        }
        check_payloads(&rec.event)?;
        if !self.state.is_started {
            return match &rec.event {
                TrajectoryEvent::Started(_) if rec.path.is_root() && rec.seq != 0 => {
                    Err(AgentStateError::RootStartedLate { seq: rec.seq })
                }
                TrajectoryEvent::Started(event) => {
                    self.fold_started(&rec.path, rec.seq, rec.at_ns, event);
                    Ok(())
                }
                other => Err(AgentStateError::MissingStarted {
                    actual: other.kind_name(),
                }),
            };
        }
        match &rec.event {
            TrajectoryEvent::Started(_) => Err(AgentStateError::DuplicateStarted { seq: rec.seq }),
            TrajectoryEvent::ModelCallPlanned(event) => self.fold_model_planned(event),
            TrajectoryEvent::ModelCallFirstToken(event) => self.fold_first_token(event.call.get()),
            TrajectoryEvent::ModelCallCompleted(event) => self.fold_model_completed(event),
            TrajectoryEvent::ModelCallFailed(event) => {
                self.fold_model_settled(event.call.get(), ModelSettlement::Failed(event.class))
            }
            TrajectoryEvent::FormatError(event) => {
                // Validate before any mutation (the fold's atomic fail-closed
                // rule): a rejected format_error leaves the counters untouched.
                self.check_model_settleable(event.call.get())?;
                // A rejected output still consumed the reported tokens: charge
                // them exactly like a completion, then settle as a format error.
                let counters = &mut self.state.counters;
                counters.uncached_input_tokens = counters
                    .uncached_input_tokens
                    .saturating_add(u64::from(event.usage.uncached_prompt_tokens()));
                counters.cached_input_tokens = counters
                    .cached_input_tokens
                    .saturating_add(u64::from(event.usage.cached_prompt_tokens));
                counters.output_tokens = counters
                    .output_tokens
                    .saturating_add(u64::from(event.usage.completion_tokens));
                self.fold_model_settled(event.call.get(), ModelSettlement::FormatError(event.kind))
            }
            // No request was issued and no reservation was made: retain the
            // observation without charging counters or changing the session.
            TrajectoryEvent::BudgetRefused(_) => Ok(()),
            TrajectoryEvent::ContextCompaction(event) => {
                // Validate before any mutation (the fold's atomic fail-closed
                // rule), exactly like the format_error arm. A compaction lands
                // only between settled work: unanswered tool calls of the
                // latest completion would be dropped from the model-visible
                // history it rewrites, so a replay carrying both is refused.
                if let Some(call) = event.call {
                    self.check_model_settleable(call.get())?;
                }
                let pending = self.state.pending_tool_count();
                if pending > 0 {
                    return Err(AgentStateError::ToolsPending { pending });
                }
                // Harbor folds the summarization sub-calls' tokens into the
                // session's reported totals; charge them exactly like a
                // completion's usage.
                let counters = &mut self.state.counters;
                counters.uncached_input_tokens = counters
                    .uncached_input_tokens
                    .saturating_add(u64::from(event.usage.uncached_prompt_tokens()));
                counters.cached_input_tokens = counters
                    .cached_input_tokens
                    .saturating_add(u64::from(event.usage.cached_prompt_tokens));
                counters.output_tokens = counters
                    .output_tokens
                    .saturating_add(u64::from(event.usage.completion_tokens));
                if let Some(call) = event.call {
                    self.fold_model_settled(call.get(), ModelSettlement::ContextOverflow)?;
                }
                Ok(())
            }
            TrajectoryEvent::ToolCallPlanned(event) => self.fold_tool_planned(event),
            TrajectoryEvent::ToolCallCompleted(event) => self.fold_tool_completed(event),
            TrajectoryEvent::Waited(event) => {
                match event.kind {
                    WaitKind::Queue => {
                        self.state.queue_ns = self.state.queue_ns.saturating_add(event.ns);
                    }
                    WaitKind::Provision => {
                        self.state.provision_ns = self.state.provision_ns.saturating_add(event.ns);
                    }
                    WaitKind::Backoff => {
                        self.state.backoff_ns = self.state.backoff_ns.saturating_add(event.ns);
                    }
                    WaitKind::Sink => {
                        self.state.sink_ns = self.state.sink_ns.saturating_add(event.ns);
                    }
                }
                Ok(())
            }
            TrajectoryEvent::ChildStarted(event) => self.fold_child_started(event),
            TrajectoryEvent::ChildStopped(event) => self.fold_child_stopped(event),
            TrajectoryEvent::Stopped(event) => {
                // The terminal snapshot is the fold's own accounting, not a
                // second source of truth: a record that disagrees with the
                // folded ledger or counters is rejected.
                let (queue_ns, provision_ns, backoff_ns, sink_ns) = self.state.wait_totals();
                let expected_ledger = AgentTimeLedger {
                    wall_time_ns: rec.at_ns.saturating_sub(self.state.started_at_ns).max(0) as u64,
                    queue_ns,
                    provision_ns,
                    backoff_ns,
                    sink_ns,
                };
                if event.ledger != expected_ledger {
                    return Err(AgentStateError::TerminalLedgerMismatch {
                        expected: expected_ledger,
                        actual: event.ledger,
                    });
                }
                if event.counters != self.state.counters {
                    return Err(AgentStateError::TerminalCountersMismatch {
                        expected: self.state.counters,
                        actual: event.counters,
                    });
                }
                self.state.stop = Some((**event).clone());
                Ok(())
            }
        }?;
        self.state.next_seq = rec.seq.saturating_add(1);
        self.state.folded_records += 1;
        self.state.last_at_ns = rec.at_ns;
        Ok(())
    }

    /// Re-sequence a freshly opened machine's `started` record onto the
    /// sequence number the trial's sink assigned it.
    ///
    /// [`Self::open`] folds `started` before submission, when its
    /// trial-wide `seq` is not yet known; a delegated child's `started`
    /// lands mid-trial. This moves the session's lower bound past the
    /// assigned number, so the live state equals the fold of the submitted
    /// records exactly as a replay of them would rebuild it. Valid only while
    /// `started` is the one folded record; a root session's `started` is the
    /// trial's first record and must keep seq zero.
    pub fn sequence_started(&mut self, seq: u64) -> Result<(), AgentStateError> {
        if self.state.folded_records != 1 {
            return Err(AgentStateError::StartedAlreadyFollowed {
                folded: self.state.folded_records,
            });
        }
        if self.state.path.is_root() && seq != 0 {
            return Err(AgentStateError::RootStartedLate { seq });
        }
        self.state.next_seq = seq.saturating_add(1);
        Ok(())
    }

    /// The infallible fold of the `started` record, shared by `open` and
    /// `apply`'s first-record path.
    fn fold_started(&mut self, path: &AgentPath, seq: u64, at_ns: i64, event: &StartedEvent) {
        self.state.is_started = true;
        self.state.session_id = event.session_id.clone();
        self.state.path = path.clone();
        self.state.started_at_ns = at_ns;
        self.state.definition_digest = Some(event.program.clone());
        self.state.parent_call = event.parent_call.clone();
        self.state.next_seq = seq.saturating_add(1);
        self.state.folded_records = 1;
        self.state.last_at_ns = at_ns;
    }

    fn fold_model_planned(&mut self, event: &ModelCallPlannedEvent) -> Result<(), AgentStateError> {
        let expected = self.state.calls.len() as u32;
        if event.call.get() != expected {
            return Err(AgentStateError::ModelCallOrder {
                expected,
                actual: event.call.get(),
            });
        }
        if let Some(last) = self.state.calls.last()
            && !last.is_settled()
        {
            return Err(AgentStateError::ModelCallNotSettled(expected - 1));
        }
        let pending = self.state.pending_tool_count();
        if pending > 0 {
            return Err(AgentStateError::ToolsPending { pending });
        }
        self.state.counters.model_calls = self.state.counters.model_calls.saturating_add(1);
        self.state.calls.push(ModelCallFold {
            planned: event.clone(),
            has_first_token: false,
            settlement: None,
        });
        Ok(())
    }

    fn fold_first_token(&mut self, call: u32) -> Result<(), AgentStateError> {
        let fold = self
            .state
            .calls
            .get_mut(call as usize)
            .ok_or(AgentStateError::ModelCallNotPlanned(call))?;
        if fold.is_settled() {
            return Err(AgentStateError::FirstTokenAfterSettle(call));
        }
        if fold.has_first_token {
            return Err(AgentStateError::FirstTokenAlreadyRecorded(call));
        }
        fold.has_first_token = true;
        Ok(())
    }

    /// Reject a settlement for an unplanned or already-settled call.
    fn check_model_settleable(&self, call: u32) -> Result<(), AgentStateError> {
        let fold = self
            .state
            .calls
            .get(call as usize)
            .ok_or(AgentStateError::ModelCallNotPlanned(call))?;
        if fold.is_settled() {
            return Err(AgentStateError::ModelCallAlreadySettled(call));
        }
        Ok(())
    }

    fn fold_model_settled(
        &mut self,
        call: u32,
        settlement: ModelSettlement,
    ) -> Result<(), AgentStateError> {
        self.check_model_settleable(call)?;
        if let ModelSettlement::FormatError(_) = &settlement {
            self.state.counters.format_errors = self.state.counters.format_errors.saturating_add(1);
        }
        // The check above proved the index exists.
        self.state.calls[call as usize].settlement = Some(settlement);
        Ok(())
    }

    fn fold_model_completed(
        &mut self,
        event: &ModelCallCompletedEvent,
    ) -> Result<(), AgentStateError> {
        // Validate before any mutation: a rejected completion must leave the
        // fold untouched.
        self.check_model_settleable(event.call.get())?;
        // Declared tool-call ids are session-unique: reusing one would let
        // the pending scan treat the new declaration as answered by the old
        // settlement.
        let mut declared = std::collections::HashSet::with_capacity(event.tool_calls.len());
        for header in &event.tool_calls {
            if self.state.tool_index.contains_key(&header.call_id)
                || !declared.insert(&header.call_id)
            {
                return Err(AgentStateError::ToolCallIdReused(
                    header.call_id.as_str().to_string(),
                ));
            }
        }
        let counters = &mut self.state.counters;
        counters.uncached_input_tokens = counters
            .uncached_input_tokens
            .saturating_add(u64::from(event.usage.uncached_prompt_tokens()));
        counters.cached_input_tokens = counters
            .cached_input_tokens
            .saturating_add(u64::from(event.usage.cached_prompt_tokens));
        counters.output_tokens = counters
            .output_tokens
            .saturating_add(u64::from(event.usage.completion_tokens));
        self.fold_model_settled(
            event.call.get(),
            ModelSettlement::Completed(Box::new(event.clone())),
        )
    }

    fn fold_tool_planned(&mut self, event: &ToolCallPlannedEvent) -> Result<(), AgentStateError> {
        if self.state.tool_index.contains_key(&event.call_id) {
            return Err(AgentStateError::ToolCallAlreadyPlanned(
                event.call_id.as_str().to_string(),
            ));
        }
        // The write-ahead plan must answer a declaration of the latest
        // completed model call, with the same name and argument bytes: an
        // orphan plan would leave decide's next action inapplicable, and a
        // mismatched plan would record a different invocation than the one
        // dispatched.
        let declaration = self
            .state
            .latest_completed()
            .and_then(|completed| {
                completed
                    .tool_calls
                    .iter()
                    .find(|header| header.call_id == event.call_id)
            })
            .ok_or_else(|| {
                AgentStateError::ToolCallNotDeclared(event.call_id.as_str().to_string())
            })?;
        if declaration.name != event.tool || declaration.args.payload() != event.args.payload() {
            return Err(AgentStateError::ToolCallPlanMismatch(
                event.call_id.as_str().to_string(),
            ));
        }
        self.state.counters.tool_calls = self.state.counters.tool_calls.saturating_add(1);
        self.state
            .tool_index
            .insert(event.call_id.clone(), self.state.tools.len());
        self.state.tools.push(ToolCallFold {
            planned: event.clone(),
            outcome: None,
        });
        Ok(())
    }

    fn fold_tool_completed(
        &mut self,
        event: &ToolCallCompletedEvent,
    ) -> Result<(), AgentStateError> {
        let index = *self.state.tool_index.get(&event.call_id).ok_or_else(|| {
            AgentStateError::ToolCallNotPlanned(event.call_id.as_str().to_string())
        })?;
        let fold = &mut self.state.tools[index];
        if fold.is_settled() {
            return Err(AgentStateError::ToolCallAlreadySettled(
                event.call_id.as_str().to_string(),
            ));
        }
        fold.outcome = Some(Box::new(event.clone()));
        Ok(())
    }

    fn fold_child_started(&mut self, event: &ChildStartedEvent) -> Result<(), AgentStateError> {
        if !event.child.is_direct_child_of(&self.state.path) {
            return Err(AgentStateError::InvalidChildPath {
                parent: self.state.path.clone(),
                child: event.child.clone(),
            });
        }
        if self.state.children.iter().any(|c| c.path == event.child) {
            return Err(AgentStateError::ChildAlreadyStarted(event.child.clone()));
        }
        self.state.children.push(ChildFold {
            path: event.child.clone(),
            program: event.program.clone(),
            limits: event.limits.clone(),
            stop: None,
        });
        Ok(())
    }

    fn fold_child_stopped(&mut self, event: &ChildStoppedEvent) -> Result<(), AgentStateError> {
        let child = self
            .state
            .children
            .iter_mut()
            .find(|c| c.path == event.child)
            .ok_or_else(|| AgentStateError::ChildNotStarted(event.child.clone()))?;
        if child.stop.is_some() {
            return Err(AgentStateError::ChildAlreadyStopped(event.child.clone()));
        }
        child.stop = Some(event.stop);
        // Charges propagate upward: the child's subtree counters charge this
        // session's budgets, so `remaining()` and the terminal snapshot both
        // see the delegated work.
        let counters = &mut self.state.counters;
        let child = &event.counters;
        counters.model_calls = counters.model_calls.saturating_add(child.model_calls);
        counters.tool_calls = counters.tool_calls.saturating_add(child.tool_calls);
        counters.uncached_input_tokens = counters
            .uncached_input_tokens
            .saturating_add(child.uncached_input_tokens);
        counters.cached_input_tokens = counters
            .cached_input_tokens
            .saturating_add(child.cached_input_tokens);
        counters.output_tokens = counters.output_tokens.saturating_add(child.output_tokens);
        counters.format_errors = counters.format_errors.saturating_add(child.format_errors);
        Ok(())
    }

    /// The next barrier-bounded batch of pending tool calls, in declared
    /// order: a [`AgentAction::Delegate`] batch when the first pending call
    /// is the enabled built-in `delegate`, otherwise a
    /// [`AgentAction::RunTools`] batch.
    ///
    /// Batching rules: enabled built-in `submit` is a barrier; an exclusive or
    /// unknown tool is a barrier; a run of shared calls stops at the session's
    /// `max_parallel_tool_calls` policy (one by default, which serializes every
    /// call); with delegation enabled, `delegate` calls never share a batch
    /// with other tools, and a delegate batch holds at most `children.max_live`
    /// calls (at least one, so a zero bound still surfaces the call for the
    /// runner to deny).
    fn pending_action(&self) -> Option<AgentAction> {
        let AgentProgram::ToolLoop(program) = &self.spec.program;
        let catalog = &program.tools;
        let is_delegate = |name: &str| program.delegation.is_some() && name == DELEGATE_TOOL;
        let mut pending = self
            .state
            .latest_completed()
            .into_iter()
            .flat_map(|completed| completed.tool_calls.iter())
            .filter(|header| {
                self.state
                    .tool_index
                    .get(&header.call_id)
                    .is_none_or(|index| !self.state.tools[*index].is_settled())
            })
            .peekable();
        let to_call = |header: &ToolCallHeader| ToolCall {
            call_id: header.call_id.clone(),
            name: header.name.clone(),
            args: header.args.payload().cloned().unwrap_or_default(),
        };
        let first = pending.peek()?;
        if is_delegate(&first.name) {
            let delegation = program.delegation.as_ref()?;
            let cap = match catalog.concurrency_of(DELEGATE_TOOL) {
                ToolConcurrency::Exclusive => 1,
                ToolConcurrency::Shared => (self.spec.limits.children.max_live as usize).max(1),
            };
            let children = pending
                .take_while(|header| is_delegate(&header.name))
                .take(cap)
                .map(|header| ChildSpec {
                    call: to_call(header),
                    requested_limits: Box::new(delegation.child_limits.clone()),
                })
                .collect();
            return Some(AgentAction::Delegate(children));
        }
        let mut calls: Vec<ToolCall> = Vec::new();
        for header in pending {
            if is_delegate(&header.name) {
                break;
            }
            // Built-in submission is always a barrier, even if a catalog
            // incorrectly marks it Shared; later calls must never start first.
            let concurrency = if header.name == "submit"
                && program.completion
                    == aiperf_core::model::agent::spec::CompletionPolicy::SubmitTool
            {
                ToolConcurrency::Exclusive
            } else {
                catalog.concurrency_of(&header.name)
            };
            if !calls.is_empty() && concurrency == ToolConcurrency::Exclusive {
                break;
            }
            calls.push(to_call(header));
            // A shared run stops at the session's configured concurrency
            // policy; the remaining shared calls form the next batch rather
            // than being refused by an executor that cannot admit them all at
            // once. The policy defaults to one, which reproduces the reference
            // harness's strictly-sequential command semantics.
            if concurrency == ToolConcurrency::Exclusive
                || calls.len() >= self.spec.limits.parallel_tool_call_limit().get()
            {
                break;
            }
        }
        Some(AgentAction::RunTools(ToolBatch { calls }))
    }
}

/// Enforce the in-memory payload contract: every stored blob carries its
/// payload, and elided blobs never fold.
fn check_payloads(event: &TrajectoryEvent) -> Result<(), AgentStateError> {
    fn check(blob: &Blob) -> Result<(), AgentStateError> {
        match blob.reference() {
            BlobRef::Stored { .. } if blob.payload().is_none() => {
                Err(AgentStateError::MissingPayload {
                    reference: blob.reference(),
                })
            }
            BlobRef::Elided { len } => Err(AgentStateError::BlobElided { len }),
            _ => Ok(()),
        }
    }
    match event {
        TrajectoryEvent::Started(_)
        | TrajectoryEvent::ModelCallFirstToken(_)
        | TrajectoryEvent::ModelCallFailed(_)
        | TrajectoryEvent::BudgetRefused(_)
        | TrajectoryEvent::Waited(_)
        | TrajectoryEvent::ChildStarted(_)
        | TrajectoryEvent::ChildStopped(_)
        | TrajectoryEvent::Stopped(_) => Ok(()),
        TrajectoryEvent::ModelCallPlanned(event) => {
            for blob in event
                .appended
                .iter()
                .chain(&event.policy_records)
                .chain(event.tools.iter())
                .chain([&event.sampling])
            {
                check(blob)?;
            }
            Ok(())
        }
        TrajectoryEvent::ModelCallCompleted(event) => {
            check(&event.message)?;
            for header in &event.tool_calls {
                check(&header.args)?;
            }
            Ok(())
        }
        TrajectoryEvent::FormatError(event) => {
            if let Some(message) = &event.message {
                check(message)?;
            }
            for header in &event.tool_calls {
                check(&header.args)?;
            }
            Ok(())
        }
        TrajectoryEvent::ContextCompaction(event) => {
            // The compaction's history messages are the post-compaction
            // request window's evidence; elided payloads fail closed exactly
            // like a planned call's appended window.
            for blob in event.history.iter().chain(&event.policy_records) {
                check(blob)?;
            }
            Ok(())
        }
        TrajectoryEvent::ToolCallPlanned(event) => check(&event.args),
        TrajectoryEvent::ToolCallCompleted(event) => check(&event.output),
    }
}

/// Rehydrate a deserialized record's payloads through the resolver.
fn rehydrate(
    mut record: TrajectoryRecord,
    blobs: &dyn BlobResolver,
) -> Result<TrajectoryRecord, AgentStateError> {
    fn fill(blob: &Blob, blobs: &dyn BlobResolver) -> Result<Blob, AgentStateError> {
        match blob.reference() {
            BlobRef::Stored { .. } if blob.payload().is_none() => {
                let reference = blob.reference();
                let payload = blobs.resolve(&reference)?;
                blob.with_payload(payload)
                    .map_err(|mismatch| AgentStateError::BlobLengthMismatch {
                        expected: mismatch.expected,
                        actual: mismatch.actual,
                    })
            }
            BlobRef::Elided { len } => Err(AgentStateError::BlobElided { len }),
            _ => Ok(blob.clone()),
        }
    }

    match &mut record.event {
        TrajectoryEvent::ModelCallPlanned(event) => {
            for blob in event.appended.iter_mut().chain(&mut event.policy_records) {
                *blob = fill(blob, blobs)?;
            }
            if let Some(tools) = &mut event.tools {
                *tools = fill(tools, blobs)?;
            }
            event.sampling = fill(&event.sampling, blobs)?;
        }
        TrajectoryEvent::ModelCallCompleted(event) => {
            event.message = fill(&event.message, blobs)?;
            for header in &mut event.tool_calls {
                header.args = fill(&header.args, blobs)?;
            }
        }
        TrajectoryEvent::FormatError(event) => {
            if let Some(message) = &mut event.message {
                *message = fill(message, blobs)?;
            }
            for header in &mut event.tool_calls {
                header.args = fill(&header.args, blobs)?;
            }
        }
        TrajectoryEvent::ContextCompaction(event) => {
            for blob in event.history.iter_mut().chain(&mut event.policy_records) {
                *blob = fill(blob, blobs)?;
            }
        }
        TrajectoryEvent::ToolCallPlanned(event) => {
            event.args = fill(&event.args, blobs)?;
        }
        TrajectoryEvent::ToolCallCompleted(event) => {
            event.output = fill(&event.output, blobs)?;
        }
        TrajectoryEvent::Started(_)
        | TrajectoryEvent::ModelCallFirstToken(_)
        | TrajectoryEvent::ModelCallFailed(_)
        | TrajectoryEvent::BudgetRefused(_)
        | TrajectoryEvent::Waited(_)
        | TrajectoryEvent::ChildStarted(_)
        | TrajectoryEvent::ChildStopped(_)
        | TrajectoryEvent::Stopped(_) => {}
    }
    Ok(record)
}
