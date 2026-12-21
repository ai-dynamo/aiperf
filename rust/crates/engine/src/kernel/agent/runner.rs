// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker-local async driver. Model futures are always awaited to settlement;
//! shared tools drain in call order and unknown/exclusive tools form barriers.

use crate::kernel::agent::delegation::{
    ChildSession, ChildSessions, Reserved, carve, child_observation, child_spec,
    delegate_instruction,
};
use crate::kernel::agent::history::{
    ChatHistory, ContextCompactionPolicy, HistoryInputError, HistoryReplacementError,
};
use crate::kernel::agent::model::{ModelCallOutcome, ModelClient};
use aiperf_core::clock::Clock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::spec::ToolLoopSpec;
use aiperf_core::model::agent::spec::{AgentProgram, CompletionPolicy};
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::DenyReason;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::CompactionTier;
use aiperf_core::model::agent::trajectory::CompactionTrigger;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::TrajectoryError;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::measure::CaptureOverflowKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::redact::PersistenceDisposition;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_results::agent::observe::TrajectoryRecordObserver;
use aiperf_workloads::agent::action::{
    AgentAction, AgentActionResult, ChildSpec, ModelCall, ToolBatch,
};
use aiperf_workloads::agent::allowance::SessionAllowance;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::{SessionCancel, SessionMode};
use aiperf_workloads::agent::completion::is_final_reply;
use aiperf_workloads::agent::delegation::DELEGATE_TOOL;
use aiperf_workloads::agent::observation::ObservationRenderer;
use aiperf_workloads::agent::recovery;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use aiperf_workloads::agent::validation::ToolValidators;
use bytes::Bytes;
use futures::{
    FutureExt,
    future::{Either, join_all, select},
};
use std::cell::Cell;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

/// The infallible driver result, separating transient admission from an agent
/// terminal. Only `Stopped` carries the classifier's `AgentOutcome` snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentRunResult {
    /// An admitted run terminated (including cancellation or a harness fault).
    Stopped(AgentOutcome),
    /// Turn zero was refused transiently before the request-plane session began.
    /// No latch is fired and no trajectory Stopped event is emitted. The runtime
    /// workload owns slot release and the next admission recheck, not the runner.
    NotStarted {
        /// The transient request-plane admission refusal.
        refusal: TurnIssueRefusal,
    },
}

impl AgentRunResult {
    /// The outcome where no transient admission exists (an eval trial, a
    /// delegated child): `NotStarted` is the impossible refusal there, so it
    /// is `HarnessFault{UnexpectedRefusal}` with empty counters.
    pub fn into_outcome_without_admission(self) -> AgentOutcome {
        match self {
            Self::Stopped(outcome) => outcome,
            Self::NotStarted { .. } => AgentOutcome {
                stop: AgentStopReason::HarnessFault {
                    code: HarnessFaultCode::UnexpectedRefusal,
                },
                ledger: AgentTimeLedger::default(),
                counters: Default::default(),
                trajectory: None,
                submit_call: None,
                child_fault: None,
            },
        }
    }
}

enum DriverEnd {
    Stop(AgentStopReason),
    NotStarted(TurnIssueRefusal),
}

/// The per-session settlement tally threaded through model settlement: the
/// consecutive format-error budget and the context projection's token base.
/// (Named apart from the request plane's `aiperf_core::model::exchange::credit::TurnAccounting`,
/// the issuance-counter class, which is a different concept.)
#[derive(Default)]
struct SettlementTally {
    consecutive: u8,
    previous_tokens: u64,
}

/// A session-scoped async driver. Its owner retains both latches until all
/// calls settle, as required by standalone latch-token propagation.
pub struct AgentRunner<'a> {
    clock: Rc<dyn Clock>,
    model: &'a dyn ModelClient,
    tools: Option<&'a dyn ToolDispatcher>,
    sink: Rc<TrajectorySink>,
    cancel: SessionCancel,
    children: Option<&'a dyn ChildSessions>,
    compaction_policy: Option<&'a dyn ContextCompactionPolicy>,
    allowance: Option<SessionAllowance>,
    allowance_queue_ns: Cell<u64>,
    /// The trial-local persistence-provenance scope, bound by the composer
    /// from the trajectory store. The runner registers its actual producer
    /// identities and record dispositions into it; it is never client authority.
    persistence: Option<PersistenceSecrets>,
    /// This session's history carries an observed cut's output: every later
    /// request body contains it (the history is append-only).
    cut_in_history: Cell<bool>,
    /// A cut observation was appended since the last model intent: the next
    /// planned record's appended window holds it and is elided at persistence.
    pending_cut: Cell<bool>,
    /// The optional record tap (`aiperf_results::agent::observe`): sees every record this
    /// session submits — with its final trial-wide `seq` — right after the
    /// fold applies it, including `Started`, which bypasses `emit_at`.
    /// Infallible and I/O-free; observation can never fail the run.
    record_observer: Option<TrajectoryRecordObserver>,
}
impl<'a> AgentRunner<'a> {
    /// Compose already-prepared session-local resources; no file I/O or hash.
    pub fn new(
        clock: Rc<dyn Clock>,
        model: &'a dyn ModelClient,
        tools: Option<&'a dyn ToolDispatcher>,
        sink: Rc<TrajectorySink>,
        cancel: SessionCancel,
    ) -> Self {
        Self {
            clock,
            model,
            tools,
            sink,
            cancel,
            children: None,
            compaction_policy: None,
            allowance: None,
            allowance_queue_ns: Cell::new(0),
            persistence: None,
            cut_in_history: Cell::new(false),
            pending_cut: Cell::new(false),
            record_observer: None,
        }
    }
    /// Retain a native session admission and outer deadline independently of real event time.
    pub fn with_allowance(mut self, allowance: SessionAllowance) -> Self {
        self.allowance = Some(allowance);
        self
    }
    fn session_allowance(&self, machine: &AgentStateMachine) -> SessionAllowance {
        self.allowance.clone().unwrap_or_else(|| {
            SessionAllowance::from_started(self.clock.clone(), machine.state().started_at_ns())
        })
    }
    fn allowance_ledger(&self, machine: &AgentStateMachine) -> AgentTimeLedger {
        AgentTimeLedger {
            wall_time_ns: self.session_allowance(machine).elapsed_ns(),
            queue_ns: self.allowance_queue_ns.get(),
            ..AgentTimeLedger::default()
        }
    }
    /// Attach the child-session runner the built-in `delegate` tool runs
    /// children on. A program with delegation enabled and no child runner is
    /// refused at session open (`HarnessFault{UnsupportedTool}`).
    pub fn with_children(mut self, children: &'a dyn ChildSessions) -> Self {
        self.children = Some(children);
        self
    }
    /// Replace all summarization tiers with a host-owned compaction policy.
    /// The policy also enables recovery when `enable_summarize` is false.
    pub fn with_context_compaction_policy(
        mut self,
        policy: &'a dyn ContextCompactionPolicy,
    ) -> Self {
        self.compaction_policy = Some(policy);
        self
    }
    /// Bind the trial-local persistence-provenance scope. Without one the
    /// runner registers nothing and dispatches carry no fabricated identity.
    pub fn with_persistence_scope(mut self, scope: Option<PersistenceSecrets>) -> Self {
        self.persistence = scope;
        self
    }
    /// Attach the record observer (`aiperf_results::agent::observe`): it sees every record
    /// this session and its delegated children submit, synchronously after
    /// the fold applies it, with the record's final trial-wide `seq` —
    /// including `Started`, which bypasses `emit_at`. Observation can never
    /// fail the run; the observer is infallible, I/O-free and
    /// projection-only by contract.
    #[must_use]
    pub fn with_record_observer(mut self, observer: Option<TrajectoryRecordObserver>) -> Self {
        self.record_observer = observer;
        self
    }
    /// Deliver one applied record to the record observer, when attached. The
    /// record carries its final trial-wide `seq`; delivery cannot fail the
    /// run (`observe::notify` contains observer panics).
    fn observe(&self, record: &TrajectoryRecord) {
        aiperf_results::agent::observe::notify(&self.record_observer, record);
    }
    /// Run a freshly opened machine, including its Started record. The caller
    /// closes the request-plane guard then the trajectory sink and attaches its
    /// ack to the outcome; a close failure becomes HarnessFault{TrajectoryWrite}.
    /// In-flight prefix replay remains separate from conversational continuation.
    pub async fn run(&self, machine: AgentStateMachine) -> AgentRunResult {
        self.run_with_history(machine, &mut ChatHistory::default())
            .await
    }

    /// Run one fresh execution turn seeded by a complete conversation prefix.
    /// The prefix must match the program's system instruction. The program's
    /// task is appended as a new user message. The caller retains the final
    /// history, including native tool settlements, for a later user turn.
    /// This never reopens a terminal machine or repeats an unsettled effect.
    /// `NotStarted` restores the exact input checkpoint. Persistence withholding
    /// travels with the history, including across fresh runners and scopes.
    pub async fn run_with_history(
        &self,
        mut machine: AgentStateMachine,
        history: &mut ChatHistory,
    ) -> AgentRunResult {
        let mut checkpoint = Some(history.clone());
        let mut submit_call = None;
        // The shell presets' submit double-confirm streak state (Harbor
        // bf991e49 `_pending_completion`): set by the first
        // submit of a streak, cleared by any settled turn without a submit.
        let mut submit_pending = false;
        // The session's delegated-subtree fault tally: the first
        // infrastructure death among its descendants, accumulated as delegate
        // batches settle and attached to the terminal outcome so the trial
        // classifier sees a child's infra death even when this session's own
        // stop stays ordinary (for example `Submitted`).
        let mut child_fault = None;
        // A machine that is not freshly opened (next_seq != 1) has already
        // folded records elsewhere: the settlement this run would drive does
        // not exist, and prefix replay/resume is the later slice's
        // orchestration. SettlementLost names exactly that missing settlement;
        // the run is refused rather than silently continued.
        let end = if machine.state().next_seq() != 1 {
            DriverEnd::Stop(fault(HarnessFaultCode::SettlementLost))
        } else {
            self.model.set_retry_policy(machine.spec().model_retry);
            let allowance = self.session_allowance(&machine);
            let wall =
                allowance.deadline(machine.spec().limits.wall_time_ns.map(|wall| wall.get()));
            self.model.set_allowance_clock(allowance.clock().clone());
            self.model.set_deadline(wall.clone());
            let drive = self
                .drive(
                    &mut machine,
                    &mut submit_call,
                    &mut submit_pending,
                    &mut child_fault,
                    history,
                    &mut checkpoint,
                )
                .boxed_local();
            if let Some(wall) = wall {
                match select(wall.timer(), drive).await {
                    Either::Left(((), drive)) => {
                        self.cancel.abort.fire(CancelSource::WallTime);
                        // Never drop the drive/model future: request cleanup settles first.
                        drive.await
                    }
                    Either::Right((stop, _deadline)) => stop,
                }
            } else {
                drive.await
            }
        };
        let mut stop = match end {
            DriverEnd::NotStarted(refusal) => {
                let Some(checkpoint) = checkpoint else {
                    return AgentRunResult::Stopped(AgentOutcome {
                        stop: fault(HarnessFaultCode::SettlementLost),
                        ledger: ledger(&machine, self.clock.now_ns()),
                        counters: *machine.state().counters(),
                        trajectory: None,
                        submit_call,
                        child_fault,
                    });
                };
                *history = checkpoint;
                return AgentRunResult::NotStarted { refusal };
            }
            DriverEnd::Stop(stop) => stop,
        };
        if !machine.state().is_stopped()
            && self
                .emit(&mut machine, AgentActionResult::Stopped { stop })
                .await
                .is_err()
        {
            stop = fault(HarnessFaultCode::TrajectoryWrite);
        }
        AgentRunResult::Stopped(AgentOutcome {
            stop,
            ledger: ledger(&machine, self.clock.now_ns()),
            counters: *machine.state().counters(),
            trajectory: None,
            submit_call,
            child_fault,
        })
    }
    async fn drive(
        &self,
        machine: &mut AgentStateMachine,
        submit_call: &mut Option<ModelCallIndex>,
        submit_pending: &mut bool,
        child_fault: &mut Option<ChildFault>,
        history: &mut ChatHistory,
        checkpoint: &mut Option<ChatHistory>,
    ) -> DriverEnd {
        let spec = machine.spec().clone();
        let AgentProgram::ToolLoop(program) = &spec.program;
        let started = TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: machine.state().path().clone(),
            at_ns: machine.state().started_at_ns(),
            event: TrajectoryEvent::Started(Box::new(StartedEvent {
                program: spec.definition_digest.clone(),
                limits: spec.limits.clone(),
                parent_call: machine.state().parent_call().cloned(),
                session_id: machine.state().session_id().to_owned(),
            })),
        };
        // The trial's sink assigns Started its trial-wide seq (a delegated
        // child's lands mid-trial); the machine is re-sequenced onto it so
        // the live fold equals the submitted records'.
        // `submit` consumes the record; the observer's copy is cloned only
        // when a tap is attached, then stamped with the assigned seq.
        let observed = self.record_observer.is_some().then(|| started.clone());
        match self.sink.submit(started).await {
            Ok(seq) => {
                if machine.sequence_started(seq).is_err() {
                    return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                }
                // Started bypasses `emit_at`: observe it here, once the fold
                // accepted the re-sequencing, with its final trial-wide seq.
                if let Some(mut record) = observed {
                    record.seq = seq;
                    self.observe(&record);
                }
            }
            Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
        }
        // Session-open validation refuses programs the driver cannot execute
        // as authored. UnsupportedTool is the named refusal for every such
        // case, not only a missing dispatcher entry: a non-finite sampling
        // temperature or zero output cap is an unexecutable tool-plane request,
        // rejected here rather than issued as a malformed model call. An authored
        // per-turn tool cap (the aiperf-shell presets carry none; echo and explicit policies
        // may set one) is never inspected here — it is enforced per response
        // as the `TooManyToolCalls` format error below.
        // The built-in `delegate` is enabled exactly when the program carries
        // a delegation policy: then the catalog must name it (the model only
        // sees catalog tools) and a child runner must be attached; without a
        // policy it remains reserved for benchmark submission programs. An
        // ordinary conversational program may register that name as a tool.
        let names_delegate = program.tools.get(DELEGATE_TOOL).is_some();
        let delegation_unexecutable = match &program.delegation {
            Some(_) => !names_delegate || self.children.is_none(),
            None => names_delegate && program.completion == CompletionPolicy::SubmitTool,
        };
        if spec
            .sampling
            .temperature
            .is_some_and(|value| !value.is_finite())
            || spec.sampling.max_output_tokens == Some(0)
            || delegation_unexecutable
            || program.tools.entries().iter().any(|tool| {
                let built_in = (tool.name == "submit"
                    && program.completion == CompletionPolicy::SubmitTool)
                    || (tool.name == DELEGATE_TOOL && program.delegation.is_some());
                !built_in && !self.tools.is_some_and(|d| d.supports(&tool.name))
            })
        {
            return DriverEnd::Stop(fault(HarnessFaultCode::UnsupportedTool));
        }
        // Compile the catalog's argument schemas once here; per-turn dispatch
        // then validates with cheap is_valid calls against these validators.
        let validators = match ToolValidators::compile(&program.tools) {
            Ok(validators) => validators,
            Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::UnsupportedTool)),
        };
        if let Err(error) = history.begin_turn(
            &program.prompt.system,
            &program.prompt.task,
            spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
        ) {
            return DriverEnd::Stop(match error {
                HistoryInputError::Full => limit(AgentLimitKind::HistoryBytes),
                HistoryInputError::InvalidPrefix => fault(HarnessFaultCode::SettlementLost),
            });
        }
        // The seed may come from another runner, session or persistence scope.
        // Register its posture before any model/history record can be queued.
        if let Some(scope) = &self.persistence {
            let session = machine.state().session_id();
            if history.persistence_withheld() && scope.withhold_session(session).is_err() {
                return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
            }
            match scope.session_withheld(session) {
                Ok(true) => history.withhold_persistence(),
                Ok(false) => {}
                Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
            }
        }
        self.cut_in_history.set(history.persistence_withheld());
        self.pending_cut.set(history.persistence_withheld());
        let tools = match aiperf_core::model::agent::request_wire::tools_wire(&program.tools) {
            Ok(wire) => match self.sink.blob(wire) {
                Ok(blob) => Some(blob),
                Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
            },
            Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::UnsupportedTool)),
        };
        let sampling = match aiperf_core::model::agent::request_wire::sampling_wire(&spec.sampling)
        {
            Ok(bytes) => match self.sink.blob(bytes) {
                Ok(blob) => blob,
                Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
            },
            Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::UnsupportedTool)),
        };
        let mut accounting = SettlementTally::default();
        loop {
            if let Some(stop) = self.cancel_reason() {
                return DriverEnd::Stop(stop);
            }
            let action = machine.decide();
            // Limits settle before the submit barrier each iteration: a turn
            // whose submit exactly consumed the tool cap ends Limit
            // {ToolCalls} rather than Submitted, and its trailing calls
            // receive no Denied{AfterSubmit}. The fold's accounting is the
            // same either way; the precedence is deliberate.
            if let Some(stop) = self.check_limits(machine, &action, history) {
                return DriverEnd::Stop(stop);
            }
            match action {
                AgentAction::Finish(stop) => return DriverEnd::Stop(stop),
                AgentAction::Delegate(mut children) => {
                    // A delegate call is a tool call: the batch is cut at the
                    // remaining tool-call budget exactly as a tool batch is.
                    if let Some(cap) = spec.limits.tool_calls {
                        let remaining = cap
                            .get()
                            .saturating_sub(machine.state().counters().tool_calls)
                            as usize;
                        children.truncate(remaining);
                    }
                    match self
                        .run_children(
                            machine,
                            children,
                            program,
                            history,
                            submit_call,
                            &validators,
                            child_fault,
                        )
                        .await
                    {
                        Ok(Some(stop)) => return DriverEnd::Stop(stop),
                        Ok(None) => {}
                        Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
                    }
                }
                AgentAction::CallModel(call) => {
                    // Harbor bfc6c005: at each playback
                    // top, when the estimated free context drops below the
                    // authored proactive threshold, summarize and continue —
                    // the recovery's handoff replaces the pending observation
                    // exactly as the oracle replaces the playback's prompt. The
                    // estimate is the history's charged bytes at
                    // `ESTIMATED_CHARS_PER_TOKEN` (the oracle's litellm
                    // token_counter class) against the effective context
                    // window (the oracle's litellm fallback is 1,000,000
                    // tokens). At most one recovery runs per
                    // call — the oracle's one-per-playback shape.
                    let mut recovered = false;
                    if (spec.limits.enable_summarize || self.compaction_policy.is_some())
                        && let Some(threshold) = spec.limits.proactive_summarization_threshold
                    {
                        let effective_limit = spec
                            .limits
                            .context_tokens
                            .map_or(1_000_000, |c| u64::from(c.get()));
                        if effective_limit.saturating_sub(history.estimated_tokens())
                            < u64::from(threshold.get())
                        {
                            match self
                                .recover_context(
                                    machine,
                                    history,
                                    &mut accounting,
                                    CompactionTrigger::ProactiveThreshold,
                                    call,
                                )
                                .await
                            {
                                Ok(Some(stop)) => return DriverEnd::Stop(stop),
                                Ok(None) => recovered = true,
                                Err(_) => {
                                    return DriverEnd::Stop(fault(
                                        HarnessFaultCode::TrajectoryWrite,
                                    ));
                                }
                            }
                        }
                    }
                    if !recovered
                        && call.max_output_tokens.is_some_and(|output_cap| {
                            spec.limits.context_tokens.is_some_and(|cap| {
                                accounting
                                    .previous_tokens
                                    .saturating_add(u64::from(output_cap))
                                    > u64::from(cap.get())
                            })
                        })
                    {
                        // The pre-issue projection stays armed: with
                        // summarization enabled the known-doomed call is never
                        // issued — the session recovers by the same path a
                        // provider rejection takes (Harbor reaches this state
                        // only reactively; the projected trigger is the native
                        // strengthening). Without either recovery policy the
                        // session stops, exactly as the oracle does with
                        // `enable_summarize` off.
                        if !spec.limits.enable_summarize && self.compaction_policy.is_none() {
                            return DriverEnd::Stop(AgentStopReason::ContextOverflow);
                        }
                        match self
                            .recover_context(
                                machine,
                                history,
                                &mut accounting,
                                CompactionTrigger::ProjectedOverflow,
                                call,
                            )
                            .await
                        {
                            Ok(Some(stop)) => return DriverEnd::Stop(stop),
                            Ok(None) => recovered = true,
                            Err(_) => {
                                return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                            }
                        }
                    }
                    if recovered
                        && let Some(stop) =
                            self.check_limits(machine, &AgentAction::CallModel(call), history)
                    {
                        // The recovery's sub-calls charged the session's
                        // budgets (the fold charges the compaction's recorded
                        // usage): re-check before issuing so an exhausted
                        // budget stops the session now rather than after
                        // another doomed request.
                        return DriverEnd::Stop(stop);
                    }
                    let mut appended = Vec::new();
                    for wire in history.take_appended() {
                        match self.sink.blob(wire) {
                            Ok(blob) => appended.push(blob),
                            Err(_) => {
                                return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                            }
                        }
                    }
                    // A fresh turn's standalone trajectory must carry the host
                    // sidecars inherited with its history, even when this turn
                    // never compacts. Later plans already have that snapshot.
                    let mut policy_records = Vec::new();
                    if call.call.get() == 0 {
                        for record in history.compaction_records() {
                            match self.sink.blob(record.clone()) {
                                Ok(blob) => policy_records.push(blob),
                                Err(_) => {
                                    return DriverEnd::Stop(fault(
                                        HarnessFaultCode::TrajectoryWrite,
                                    ));
                                }
                            }
                        }
                    }
                    // The producer registers this call's persistence posture
                    // before queueing: its request body carries every cut the
                    // append-only history holds, and a session marked dependent
                    // at issuance is withheld outright. A dependent session's
                    // first planned record carries its seeding instruction in
                    // this appended window, so it is elided like a cut's.
                    let mut history_cut = self.pending_cut.replace(false);
                    let mut dependent = false;
                    if let Some(scope) = &self.persistence {
                        let session = machine.state().session_id();
                        dependent = match scope.session_withheld(session) {
                            Ok(dependent) => dependent,
                            Err(_) => {
                                return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                            }
                        };
                        let withheld = self.cut_in_history.get() || dependent;
                        if scope
                            .register_model(session, call.call.get(), withheld)
                            .is_err()
                        {
                            return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                        }
                        history_cut |= dependent && call.call.get() == 0;
                    }
                    // Recovery may already have consumed pending_cut. Carried
                    // sidecars still derive from the monotonically withheld
                    // history and must not become a fresh persistence leak.
                    history_cut |=
                        !policy_records.is_empty() && (self.cut_in_history.get() || dependent);
                    if self
                        .emit_marked(
                            machine,
                            AgentActionResult::ModelPlanned {
                                call: call.call,
                                appended,
                                policy_records,
                                tools: tools.clone(),
                                sampling: sampling.clone(),
                                max_output_tokens: call.max_output_tokens,
                            },
                            history_cut.then_some(PersistenceDisposition::History),
                        )
                        .await
                        .is_err()
                    {
                        return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                    }
                    if let Some(stop) = self.cancel_reason() {
                        return DriverEnd::Stop(stop);
                    }
                    let admitted_at = self.clock.now_ns();
                    let allowance = self.session_allowance(machine);
                    let allowance_admitted_at = allowance.clock().now_ns();
                    let outcome = self.model.call(&call, history).await;
                    let allowance_started_at = self.model.allowance_admitted_ns();
                    if call.call.get() == 0
                        && machine.state().path().is_root()
                        && let ModelCallOutcome::Refused { reason } = &outcome
                    {
                        // A root's turn-zero IssuanceGate refusal is transient
                        // in every mode. Under profile, every root turn-zero
                        // refusal is a transient no-session admission (plan
                        // rows 866/868/876); under eval a non-gate refusal is
                        // the impossible case and stays HarnessFault
                        // {UnexpectedRefusal} via the settlement path below.
                        // A delegated child is never an admission: its
                        // turn-zero refusal settles as a continuation's.
                        if matches!(reason, TurnIssueRefusal::IssuanceGate)
                            || self.cancel.mode == SessionMode::Profile
                        {
                            return DriverEnd::NotStarted(*reason);
                        }
                    }
                    // No later call can return transient turn-zero refusal.
                    // Release the old prefix before admitted-turn compaction.
                    drop(checkpoint.take());
                    // The queue wait is measured now but recorded only after
                    // `model_result`: the record is stamped at emission time,
                    // which would land ahead of the first-token record — whose
                    // truthful stamp (the client's mid-stream `first_token_ns`)
                    // predates settlement — and the fold rejects an `at_ns`
                    // regression.
                    let queue_wait_ns =
                        if let ModelCallOutcome::Completed { start_ns, .. } = &outcome {
                            let ns = start_ns.saturating_sub(admitted_at).max(0) as u64;
                            (ns > 0).then_some(ns)
                        } else {
                            None
                        };
                    if let Some(real_queue_ns) = queue_wait_ns {
                        let logical_queue_ns = allowance_started_at
                            .map(|start| start.saturating_sub(allowance_admitted_at).max(0) as u64)
                            .unwrap_or_else(|| {
                                if Rc::ptr_eq(allowance.clock(), &self.clock) {
                                    real_queue_ns
                                } else {
                                    0
                                }
                            });
                        self.allowance_queue_ns.set(
                            self.allowance_queue_ns
                                .get()
                                .saturating_add(logical_queue_ns),
                        );
                    }
                    // A soft stop leaves model settlement recordable; cancellation
                    // is considered only after processing the settled outcome.
                    let result = self
                        .model_result(
                            machine,
                            call,
                            outcome,
                            history,
                            &mut accounting,
                            submit_pending,
                            &validators,
                        )
                        .await;
                    if result.is_ok()
                        && let Some(ns) = queue_wait_ns
                        && self
                            .emit(
                                machine,
                                AgentActionResult::Waited {
                                    kind: WaitKind::Queue,
                                    ns,
                                },
                            )
                            .await
                            .is_err()
                    {
                        return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite));
                    }
                    match result {
                        Ok(Some(stop)) => {
                            return DriverEnd::Stop(self.cancel_reason().unwrap_or(stop));
                        }
                        Ok(None) => {}
                        Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
                    }
                    // Settlement is recorded first; a pending soft phase stop
                    // takes precedence over the model's format-error budget.
                    if let Some(stop) = self.cancel_reason() {
                        return DriverEnd::Stop(stop);
                    }
                    if spec
                        .limits
                        .consecutive_format_errors
                        .is_some_and(|cap| accounting.consecutive >= cap.get())
                    {
                        return DriverEnd::Stop(AgentStopReason::FormatErrors {
                            consecutive: accounting.consecutive,
                        });
                    }
                }
                AgentAction::RunTools(mut batch) => {
                    if let Some(cap) = spec.limits.tool_calls {
                        let remaining = cap
                            .get()
                            .saturating_sub(machine.state().counters().tool_calls)
                            as usize;
                        batch.calls.truncate(remaining);
                    }
                    match self
                        .run_tools(
                            machine,
                            batch,
                            program,
                            history,
                            submit_call,
                            submit_pending,
                            &validators,
                        )
                        .await
                    {
                        Ok(Some(stop)) => return DriverEnd::Stop(stop),
                        Ok(None) => {}
                        Err(_) => return DriverEnd::Stop(fault(HarnessFaultCode::TrajectoryWrite)),
                    }
                }
            }
        }
    }
    fn cancel_reason(&self) -> Option<AgentStopReason> {
        self.cancel.abort.source().map(cancel_stop).or_else(|| {
            // The stop-only Parent stamp is the phase parent's soft stop.
            // Abort propagation is already caught above, preserving its source.
            self.cancel.stop.source().map(|source| {
                cancel_stop(match source {
                    CancelSource::Parent => CancelSource::PhaseEnd,
                    other => other,
                })
            })
        })
    }
    fn check_limits(
        &self,
        machine: &AgentStateMachine,
        action: &AgentAction,
        history: &ChatHistory,
    ) -> Option<AgentStopReason> {
        aiperf_workloads::agent::limits::check_agent_limits(
            &machine.spec().limits,
            machine.state().counters(),
            &self.allowance_ledger(machine),
            history.content_bytes(),
            self.session_allowance(machine).inherited_remaining_ns() == Some(0),
            action,
        )
        .map(limit)
    }
    async fn emit(
        &self,
        machine: &mut AgentStateMachine,
        result: AgentActionResult,
    ) -> Result<u64, TrajectoryError> {
        self.emit_at(machine, None, result, None).await
    }
    /// Emit one result whose persistence disposition the producer has already
    /// decided. The immutable mark is registered against the record's actual
    /// assigned sequence after the record is built and strictly before it is
    /// sent, so the writer's append-time decision can never race it.
    async fn emit_marked(
        &self,
        machine: &mut AgentStateMachine,
        result: AgentActionResult,
        mark: Option<PersistenceDisposition>,
    ) -> Result<u64, TrajectoryError> {
        self.emit_at(machine, None, result, mark).await
    }
    /// Send the freshly built record, registering the producer's immutable
    /// writer action against its final trial-wide sequence in the same
    /// synchronous reservation step (an interleaved session's records renumber
    /// it; the provisional machine sequence is never marked).
    fn send_record(
        &self,
        reservation: &mut aiperf_workloads::agent::trajectory::Reservation<'_>,
        record: &mut TrajectoryRecord,
        mark: Option<PersistenceDisposition>,
    ) -> Result<(), TrajectoryError> {
        match mark {
            Some(action) => reservation.send_marked(record, self.persistence.as_ref(), action),
            None => reservation.send(record),
        }
    }
    /// Emit one result with an explicit event-time stamp, or the
    /// processing-time clock read when `at_ns` is `None`.
    ///
    /// The first-token record uses this: the runner learns the client's
    /// first-token instant only from the settled outcome, but that instant
    /// predates settlement on the run's one clock timeline, so the record is
    /// stamped with the true observation rather than the emission time.
    ///
    /// The fold applies records in submission order and rejects an `at_ns`
    /// regression. Unbounded sink submission emits only the actual record;
    /// current runners produce no sink-stall wait records. Each record is built
    /// from the fold at its submission position. `at_ns` must not exceed the
    /// emission-time read; a later stamp is refused before anything is sent.
    async fn emit_at(
        &self,
        machine: &mut AgentStateMachine,
        at_ns: Option<i64>,
        result: AgentActionResult,
        mark: Option<PersistenceDisposition>,
    ) -> Result<u64, TrajectoryError> {
        let mut reservation = self.sink.reserve()?;
        let now = self.clock.now_ns();
        let at_ns = at_ns.unwrap_or(now);
        // A restamped instant after the emission read is a buggy client, not
        // a clock reading. Refuse before anything reaches the writer; the
        // fold's regression check would fail closed one emission later, with
        // the marker already on disk.
        if at_ns > now {
            return Err(TrajectoryError::Io(std::io::ErrorKind::InvalidData));
        }
        let mut record = machine
            .record(at_ns, result)
            .pop()
            .ok_or(TrajectoryError::Closed)?;
        self.send_record(&mut reservation, &mut record, mark)?;
        machine
            .apply(&record)
            .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
        self.observe(&record);
        Ok(record.seq)
    }
    #[allow(clippy::too_many_arguments)]
    async fn model_result(
        &self,
        machine: &mut AgentStateMachine,
        call: ModelCall,
        outcome: ModelCallOutcome,
        history: &mut ChatHistory,
        accounting: &mut SettlementTally,
        submit_pending: &mut bool,
        validators: &ToolValidators,
    ) -> Result<Option<AgentStopReason>, TrajectoryError> {
        let spec = machine.spec().clone();
        let AgentProgram::ToolLoop(program) = &spec.program;
        match outcome {
            ModelCallOutcome::Completed {
                message,
                finish,
                usage,
                record_uuid,
                first_token_ns,
                ..
            } => {
                // The fold holds declared tool-call ids session-unique (a
                // reused id would let the pending scan read the new
                // declaration as answered by the old settlement), so a
                // completion redeclaring one can never fold. That is the
                // provider's ambiguous reply — the same class as a
                // schema-invalid call — not a trajectory storage fault:
                // settle it as a format error the model can answer. The check
                // precedes even the content-filter bypass: a refused reply
                // that also redeclares a known id can no more reach
                // ModelCompleted than any other (the fold backstop would
                // reject it there), and its refusal survives on the
                // format-error record's `finish` field.
                let mut declared =
                    std::collections::HashSet::with_capacity(message.tool_calls.len());
                let has_duplicate_id = message.tool_calls.iter().any(|c| {
                    machine.state().tool_call_plan(&c.id).is_some() || !declared.insert(&c.id)
                });
                let completes_turn = is_final_reply(program.completion, finish, &message);
                let kind = if has_duplicate_id {
                    Some(FormatErrorKind::DuplicateToolCallId)
                } else if finish == FinishReason::ContentFilter {
                    None
                } else if finish == FinishReason::Length {
                    Some(FormatErrorKind::Length)
                } else if machine
                    .spec()
                    .limits
                    .max_tool_calls_per_turn
                    .is_some_and(|cap| message.tool_calls.len() as u64 > u64::from(cap.get()))
                {
                    Some(FormatErrorKind::TooManyToolCalls)
                } else if completes_turn {
                    None
                } else if !message.tool_calls.iter().any(|c| {
                    valid_call(
                        &c.function.name,
                        c.function.arguments.as_bytes(),
                        program,
                        validators,
                    )
                }) {
                    // Harbor bf991e49's terminus-json-plain dialect accepts a
                    // parsed `"commands": []` as a legal no-op wait. The shell
                    // presets' native tool-call dialect carries no commands
                    // array, so the allowance is scoped to the one completion
                    // shape that unambiguously encodes that deliberate no-op:
                    // no tool calls and no text. Prose without a call, or a
                    // call list whose every entry is invalid, stays
                    // `NoToolCall` — the dialect cannot distinguish those
                    // from a malformed reply.
                    if is_empty_wait_turn(program, &message) {
                        None
                    } else {
                        Some(FormatErrorKind::NoToolCall)
                    }
                } else {
                    None
                };
                // The rejected output's bytes are retained exactly as a valid
                // completion's are: the record plane's default is
                // losslessness, and the `format_error` record's kind honestly
                // labels them as the partial (length) or malformed assembly.
                // The blob sequence assignment is synchronous and carries no
                // record, so the first-token gate below is unaffected.
                let blob = self
                    .sink
                    .blob(Bytes::from(serde_json::to_vec(&message).map_err(|_| {
                        TrajectoryError::Io(std::io::ErrorKind::InvalidData)
                    })?))?;
                let mut headers = Vec::with_capacity(message.tool_calls.len());
                for tool in &message.tool_calls {
                    headers.push(ToolCallHeader {
                        call_id: tool.id.clone(),
                        name: tool.function.name.clone(),
                        args: self
                            .sink
                            .blob(Bytes::copy_from_slice(tool.function.arguments.as_bytes()))?,
                    });
                }
                if let Some(kind) = kind {
                    accounting.consecutive = accounting.consecutive.saturating_add(1);
                    // The rejected output consumed the reported tokens: the
                    // record carries them so the fold charges limits and
                    // counters. The projection charges only the prompt — the
                    // rejected completion never enters the history, so the
                    // next request resends roughly this call's prompt plus the
                    // feedback observation appended below.
                    accounting.previous_tokens = u64::from(usage.prompt_tokens);
                    self.emit(
                        machine,
                        AgentActionResult::ModelFormatError {
                            call: call.call,
                            kind,
                            usage,
                            message: Some(blob),
                            tool_calls: headers,
                            finish: Some(finish),
                            record_uuid,
                        },
                    )
                    .await?;
                    // Harbor bf991e49: the
                    // rejection goes back to the model as the next observation
                    // (the oracle has no error-streak terminal either). An
                    // unchanged prompt — at the preset's temperature 0 a
                    // byte-identical one — would deterministically repeat the
                    // failure and burn the model-call budget blind.
                    let feedback = format_feedback(
                        kind,
                        Some(message.tool_calls.len()),
                        program,
                        spec.limits.max_tool_calls_per_turn,
                        spec.sampling.max_output_tokens,
                    );
                    if history
                        .append(
                            &feedback,
                            spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
                        )
                        .is_err()
                    {
                        return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
                    }
                    return Ok(None);
                }
                if let Some(first_token_ns) = first_token_ns {
                    // The record is written at settlement — the instant is
                    // known only from the settled outcome — but it is stamped
                    // with the client's mid-stream first-token observation on
                    // the run's one clock timeline, not the emission time.
                    self.emit_at(
                        machine,
                        Some(first_token_ns),
                        AgentActionResult::ModelFirstToken { call: call.call },
                        None,
                    )
                    .await?;
                }
                self.emit(
                    machine,
                    AgentActionResult::ModelCompleted {
                        call: call.call,
                        message: blob,
                        tool_calls: headers,
                        finish,
                        usage,
                        record_uuid,
                    },
                )
                .await?;
                accounting.consecutive = 0;
                accounting.previous_tokens =
                    u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens);
                if finish == FinishReason::ContentFilter {
                    return Ok(Some(AgentStopReason::ProviderFailed {
                        class: ProviderFailureClass::Refused,
                    }));
                }
                // A settled turn whose completion carries no submit call ends
                // the shell presets' submit-confirmation streak (Harbor
                // bf991e49 resets _pending_completion
                // on any non-complete response). The format-rejected path
                // above returns before this point and does not reset it,
                // matching the oracle's parse-error `continue`.
                if !message
                    .tool_calls
                    .iter()
                    .any(|c| c.function.name == "submit")
                {
                    *submit_pending = false;
                }
                // The wait turn's empty assembly never enters history:
                // strict chat dialects reject an assistant message with
                // neither content nor tool calls (the format-error path
                // applies the same rule), and the completion's bytes stay
                // lossless on its model_completed record. The appended
                // observation answers the wait so the next request is not
                // the byte-identical prompt that would deterministically
                // repeat the empty reply at the presets' temperature 0; the
                // settled completion still charged the model-call budget, so
                // a waiting agent converges on it.
                let observation;
                let appended = if is_empty_wait_turn(program, &message) {
                    observation = wait_observation();
                    &observation
                } else {
                    &message
                };
                if history
                    .append(
                        appended,
                        machine
                            .spec()
                            .limits
                            .history_bytes
                            .map(|cap| u64::from(cap.get())),
                    )
                    .is_err()
                {
                    return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
                }
                Ok(completes_turn.then_some(AgentStopReason::Submitted))
            }
            ModelCallOutcome::ModelOutputRejected { kind, record_uuid } => {
                accounting.consecutive = accounting.consecutive.saturating_add(1);
                // The plan-level rejection carries no usage; the record
                // charges zero rather than dropping the accounting field. It
                // carries no assembly either: the endpoint refused the stream
                // before a finish frame, so no native assembled output exists
                // to retain — the raw capture lane's bytes are its lossless record,
                // and the issued request's record UUID joins them.
                self.emit(
                    machine,
                    AgentActionResult::ModelFormatError {
                        call: call.call,
                        kind,
                        usage: aiperf_core::model::agent::trajectory::Usage::default(),
                        message: None,
                        tool_calls: Vec::new(),
                        finish: None,
                        record_uuid,
                    },
                )
                .await?;
                // The same feedback obligation as the completed rejection
                // above (Harbor bf991e49): the next
                // call must see the rejection, here without a tool-call count
                // because no assembly survived to count.
                let feedback = format_feedback(
                    kind,
                    None,
                    program,
                    spec.limits.max_tool_calls_per_turn,
                    spec.sampling.max_output_tokens,
                );
                if history
                    .append(
                        &feedback,
                        spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
                    )
                    .is_err()
                {
                    return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
                }
                Ok(None)
            }
            ModelCallOutcome::Failed { class } => {
                self.emit(
                    machine,
                    AgentActionResult::ModelFailed {
                        call: call.call,
                        class,
                    },
                )
                .await?;
                Ok(Some(AgentStopReason::ProviderFailed { class }))
            }
            ModelCallOutcome::ContextOverflow => {
                // An installed host policy replaces the oracle tiers. Otherwise
                // `enable_summarize` retains the original unwind/summarize path,
                // and disabling it stops on provider overflow as before.
                if !spec.limits.enable_summarize && self.compaction_policy.is_none() {
                    return Ok(Some(AgentStopReason::ContextOverflow));
                }
                self.recover_context(
                    machine,
                    history,
                    accounting,
                    CompactionTrigger::ProviderOverflow,
                    call,
                )
                .await
            }
            ModelCallOutcome::Cancelled { source } => Ok(Some(cancel_stop(source))),
            ModelCallOutcome::Overflow {
                kind: CaptureOverflowKind::HistoryBudget,
            } => Ok(Some(limit(AgentLimitKind::HistoryBytes))),
            ModelCallOutcome::Overflow {
                kind: CaptureOverflowKind::ResponseBytes | CaptureOverflowKind::Frames,
            } => Ok(Some(AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Malformed,
            })),
            ModelCallOutcome::Refused { reason } => Ok(Some(match (call.call.get(), reason) {
                (0, _) if machine.state().path().is_root() => {
                    fault(HarnessFaultCode::UnexpectedRefusal)
                }
                (_, TurnIssueRefusal::StopCondition) => cancel_stop(CancelSource::StopCondition),
                (_, TurnIssueRefusal::LifecycleRejected) => cancel_stop(CancelSource::PhaseEnd),
                (_, TurnIssueRefusal::IssuanceGate) => cancel_stop(CancelSource::PhaseEnd),
            })),
            ModelCallOutcome::Aborted => Ok(Some(cancel_stop(CancelSource::PhaseEnd))),
            ModelCallOutcome::SettlementLost => Ok(Some(fault(HarnessFaultCode::SettlementLost))),
        }
    }
    /// One summarization sub-call of a context recovery (the oracle's
    /// `_run_subagent`, bfc6c005): not a session model
    /// call — never planned, never settled in the fold; the compaction record
    /// carries the sub-calls' combined usage and the request plane keeps
    /// every request lossless. The sub-call issues under the triggering
    /// call's registered producer identity: its history content is the same
    /// possibly-cut conversation, so the registered disposition is unchanged
    /// (the registration is idempotent on agreement).
    ///
    /// `Ok((None, _))` is a failed, refused, cancelled, truncated or blank
    /// sub-call — the tier falls back, exactly as the oracle's exception
    /// catch does — but the completion's
    /// reported usage is still returned and charged (the session spent those
    /// tokens). A provenance registration failure is the one fail-closed
    /// error.
    async fn summarize_sub_call(
        &self,
        machine: &AgentStateMachine,
        index: ModelCallIndex,
        scratch: &ChatHistory,
        max_output_tokens: Option<u32>,
    ) -> Result<(Option<String>, Usage), TrajectoryError> {
        if let Some(scope) = &self.persistence {
            let session = machine.state().session_id();
            let dependent = scope
                .session_withheld(session)
                .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
            let withheld = self.cut_in_history.get() || dependent;
            scope
                .register_model(session, index.get(), withheld)
                .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
        }
        let call = ModelCall {
            call: index,
            max_output_tokens,
        };
        match self.model.call(&call, scratch).await {
            ModelCallOutcome::Completed {
                message,
                finish,
                usage,
                ..
            } => {
                // The oracle's subagent call raises OutputLengthExceededError
                // on a length finish (its fallback chain catches that as a
                // tier failure); an empty reply
                // carries no summary text either (a tool-only or blank
                // completion). Both fail the tier; the usage still counts.
                if finish == FinishReason::Length {
                    return Ok((None, usage));
                }
                Ok((message.content.filter(|c| !c.trim().is_empty()), usage))
            }
            _ => Ok((None, Usage::default())),
        }
    }
    /// Harbor bfc6c005 context-overflow recovery: unwind, then the three-tier
    /// summarization fallback chain, then continue the session with the
    /// handoff (the reactive path; the proactive check enters the same
    /// summarization). An installed host policy instead selects the replacement
    /// directly: no unwind, no summarization sub-calls, and refusal is the
    /// existing `ContextOverflow` stop. With no policy, the original oracle
    /// behavior is unchanged.
    ///
    /// The history is replaced atomically before the `context_compaction`
    /// record is emitted; the record still lands before any request carries
    /// the new history (the fold settles the overflowed call when one
    /// triggered the recovery). The record's persistence mark withholds the
    /// whole post-compaction window whenever the history may carry a cut:
    /// the summary exchange derives from the same possibly-cut content, so
    /// it is elided exactly like a planned call's appended window.
    async fn recover_context(
        &self,
        machine: &mut AgentStateMachine,
        history: &mut ChatHistory,
        accounting: &mut SettlementTally,
        trigger: CompactionTrigger,
        call: ModelCall,
    ) -> Result<Option<AgentStopReason>, TrajectoryError> {
        let spec = machine.spec().clone();
        let AgentProgram::ToolLoop(program) = &spec.program;
        let task = program.prompt.task.as_str();
        // The reactive trigger unwinds first;
        // the proactive trigger summarizes without unwinding (the history
        // still fits). The projected trigger is the native
        // pre-issue form of the reactive one, so it unwinds too. Without an
        // authored context window the oracle falls back to litellm's
        // 1,000,000-token default, which this port mirrors
        // — the unwind usually no-ops there and the full-summary tier is
        // still attempted (its sub-calls resend the history and fall through
        // to the short tier if the provider rejects them).
        let effective_limit = spec
            .limits
            .context_tokens
            .map_or(1_000_000, |c| u64::from(c.get()));
        let before = history.len();
        let mut selected = None;
        // Prior sidecars remain replay-visible even if a continued history
        // later uses an oracle recovery instead of another host compaction.
        let mut policy_records = history.compaction_records().to_vec();
        let mut recovered = if let Some(policy) = self.compaction_policy {
            let messages = (0..before)
                .map(|index| {
                    history
                        .message(index)
                        .ok_or(TrajectoryError::Io(std::io::ErrorKind::InvalidData))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let Ok(replacement) = policy.compact(
                &messages,
                history.compaction_records(),
                effective_limit,
                spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
            ) else {
                return Ok(Some(AgentStopReason::ContextOverflow));
            };
            if replacement.retained.iter().any(|&index| index >= before)
                || replacement
                    .retained
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
            {
                return Ok(Some(AgentStopReason::ContextOverflow));
            }
            let retained = replacement.retained.len();
            selected = Some(replacement.retained);
            policy_records = replacement.records;
            Some((CompactionTier::ScreenOnly, retained, replacement.appended))
        } else {
            None
        };
        // The model-visible "current terminal screen": the newest tool
        // observation. The oracle captures the
        // live terminal, whose content the chat-history unwind does not
        // change — so the screen is read BEFORE the unwind, keeping the
        // newest observation available to the recovery prompts.
        let screen = history.last_tool_content().unwrap_or_default();
        let unwind = self.compaction_policy.is_none()
            && !matches!(trigger, CompactionTrigger::ProactiveThreshold);
        if unwind {
            history.unwind_to_free(effective_limit, recovery::UNWIND_TARGET_FREE_TOKENS);
        }
        let mut usage = Usage::default();
        // Tier 1: the full three-step summarization:
        // a summary over the (unwound) history, questions from a fresh agent
        // given the task, summary and screen, then answers over the history
        // plus the summary exchange.
        if recovered.is_none() {
            let summary_prompt = recovery::substitute(
                recovery::SUMMARY_PROMPT_TEMPLATE,
                &[("{original_instruction}", task)],
            );
            let mut scratch = history.fork();
            // No byte budget applies to a scratch history; appends cannot
            // fail here.
            let _ = scratch.append(&recovery::user_message(summary_prompt.clone()), None);
            let (summary, step_usage) = self
                .summarize_sub_call(
                    machine,
                    call.call,
                    &scratch,
                    spec.sampling.max_output_tokens,
                )
                .await?;
            usage = accumulate_usage(usage, step_usage);
            if let Some(summary) = summary {
                let question_prompt = recovery::substitute(
                    recovery::QUESTION_PROMPT_TEMPLATE,
                    &[
                        ("{original_instruction}", task),
                        ("{summary}", &summary),
                        ("{screen}", &screen),
                    ],
                );
                let mut scratch = ChatHistory::default();
                let _ = scratch.append(&recovery::user_message(question_prompt.clone()), None);
                let (questions, step_usage) = self
                    .summarize_sub_call(
                        machine,
                        call.call,
                        &scratch,
                        spec.sampling.max_output_tokens,
                    )
                    .await?;
                usage = accumulate_usage(usage, step_usage);
                if let Some(questions) = questions {
                    let mut scratch = history.fork();
                    let _ = scratch.append(&recovery::user_message(summary_prompt), None);
                    let _ = scratch.append(&recovery::assistant_message(summary), None);
                    let answer_request =
                        format!("{}{}", recovery::ANSWER_REQUEST_PREFIX, questions);
                    let _ = scratch.append(&recovery::user_message(answer_request), None);
                    let (answers, step_usage) = self
                        .summarize_sub_call(
                            machine,
                            call.call,
                            &scratch,
                            spec.sampling.max_output_tokens,
                        )
                        .await?;
                    usage = accumulate_usage(usage, step_usage);
                    if let Some(answers) = answers {
                        let handoff = format!(
                            "{}{}{}",
                            recovery::HANDOFF_PREFIX,
                            answers,
                            recovery::HANDOFF_SUFFIX
                        );
                        // The replacement keeps the
                        // first message and adds the question exchange; the
                        // handoff is the next user message.
                        recovered = Some((
                            CompactionTier::Summarized,
                            1,
                            vec![
                                recovery::user_message(question_prompt),
                                recovery::assistant_message(questions),
                                recovery::user_message(handoff),
                            ],
                        ));
                    }
                }
            }
        }
        if recovered.is_none() {
            // Tier 2: a brief continuation summary
            // from the task and the last 1000 screen characters, with no
            // history; the unwound history is kept.
            let short_prompt = recovery::substitute(
                recovery::SHORT_PROMPT_TEMPLATE,
                &[
                    ("{original_instruction}", task),
                    ("{screen}", recovery::tail_chars(&screen, 1000)),
                ],
            );
            let mut scratch = ChatHistory::default();
            let _ = scratch.append(&recovery::user_message(short_prompt), None);
            let (summary, step_usage) = self
                .summarize_sub_call(
                    machine,
                    call.call,
                    &scratch,
                    spec.sampling.max_output_tokens,
                )
                .await?;
            usage = accumulate_usage(usage, step_usage);
            if let Some(summary) = summary {
                let handoff = format!("{task}\n\nSummary: {summary}");
                recovered = Some((
                    CompactionTier::ShortSummary,
                    history.len(),
                    vec![recovery::user_message(handoff)],
                ));
            }
        }
        let (tier, retained, appended) = recovered.unwrap_or_else(|| {
            // Tier 3: no model call — the task and
            // the last 1000 screen characters; the unwound history is kept.
            let handoff = recovery::substitute(
                recovery::SCREEN_ONLY_TEMPLATE,
                &[
                    ("{original_instruction}", task),
                    ("{screen}", recovery::tail_chars(&screen, 1000)),
                ],
            );
            (
                CompactionTier::ScreenOnly,
                history.len(),
                vec![recovery::user_message(handoff)],
            )
        });
        // The record carries the complete post-compaction native history:
        // retained request wires decoded losslessly plus any appended messages.
        let mut new_history: Vec<ChatMessage> = Vec::with_capacity(retained + appended.len());
        if let Some(selected) = &selected {
            for &index in selected {
                let Some(message) = history.message(index) else {
                    return Ok(Some(AgentStopReason::ContextOverflow));
                };
                new_history.push(message);
            }
        } else {
            for index in 0..retained {
                let Some(message) = history.message(index) else {
                    return Err(TrajectoryError::Io(std::io::ErrorKind::InvalidData));
                };
                new_history.push(message);
            }
        }
        new_history.extend(appended.iter().cloned());
        let mut blobs = Vec::with_capacity(new_history.len());
        for message in &new_history {
            blobs.push(
                self.sink
                    .blob(crate::kernel::agent::history::message_wire(message))?,
            );
        }
        let mut record_blobs = Vec::with_capacity(policy_records.len());
        for record in &policy_records {
            record_blobs.push(self.sink.blob(record.clone())?);
        }
        let dropped = before.saturating_sub(retained) as u32;
        // Replace first (atomic: invalid retention or a byte-budget rejection
        // mutates nothing) and stop without emitting. The record then lands
        // before any request carries the new history.
        if let Some(selected) = selected {
            match history.replace_selected(
                &selected,
                &appended,
                &policy_records,
                spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
            ) {
                Ok(()) => {}
                Err(HistoryReplacementError::InvalidRetention) => {
                    return Ok(Some(AgentStopReason::ContextOverflow));
                }
                Err(HistoryReplacementError::Full) => {
                    return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
                }
            }
        } else if history
            .replace(
                retained,
                &appended,
                spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
            )
            .is_err()
        {
            return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
        }
        let mut history_cut = self.pending_cut.replace(false);
        if let Some(scope) = &self.persistence {
            let dependent = scope
                .session_withheld(machine.state().session_id())
                .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
            history_cut |= dependent;
        }
        history_cut |= self.cut_in_history.get();
        let mark = history_cut.then_some(PersistenceDisposition::History);
        self.emit_marked(
            machine,
            AgentActionResult::ContextCompaction {
                call: matches!(trigger, CompactionTrigger::ProviderOverflow).then_some(call.call),
                trigger,
                tier,
                retained: retained as u32,
                dropped,
                history: blobs,
                policy_records: record_blobs,
                usage,
            },
            mark,
        )
        .await?;
        // The projection's server-reported base described the pre-compaction
        // history; re-base it on the compacted estimate until the next
        // settled call reports usage.
        accounting.previous_tokens = history.estimated_tokens();
        Ok(None)
    }
    /// Run one delegate batch: plan every call (write-ahead), grant or refuse
    /// each in call order, record every granted child's `child_started`,
    /// run the granted children concurrently on the child runner, then
    /// record each `child_stopped` (its counters charge this session) and
    /// each call's completion in call order.
    ///
    /// The parent's own records are therefore in deterministic call order;
    /// the children's records interleave into the trial's one dense `seq`
    /// as they are submitted. A refused call (interrupted, after `submit`,
    /// invalid arguments, or a child bound) is an observation on its own
    /// call id, never a session stop.
    ///
    /// A settled child's infrastructure death (its own non-attributable stop,
    /// or one it carries from its own subtree) folds into `child_fault`: the
    /// session's tally keeps the earliest fault, a child's carried fault
    /// preceding its own terminal stop. The parent loop itself is unchanged —
    /// the faulting child's call is still answered `Exited{1}` and the parent
    /// may recover; the tally is what lets the trial classifier see the
    /// death.
    #[allow(clippy::too_many_arguments)]
    async fn run_children(
        &self,
        machine: &mut AgentStateMachine,
        children: Vec<ChildSpec>,
        program: &ToolLoopSpec,
        history: &mut ChatHistory,
        submit_call: &Option<ModelCallIndex>,
        validators: &ToolValidators,
        child_fault: &mut Option<ChildFault>,
    ) -> Result<Option<AgentStopReason>, TrajectoryError> {
        // Session open refuses delegation without a child runner; this is
        // that invariant's fail-closed stand-in, before anything is recorded.
        let Some(runner) = self.children else {
            return Ok(Some(fault(HarnessFaultCode::UnsupportedTool)));
        };
        for child in &children {
            self.emit(
                machine,
                AgentActionResult::ToolPlanned {
                    call_id: child.call.call_id.clone(),
                    tool: child.call.name.clone(),
                    args: self.sink.blob(child.call.args.clone())?,
                },
            )
            .await?;
        }
        let spec = machine.spec().clone();
        let bounds = spec.limits.children;
        let allowance = self.session_allowance(machine);
        let child_allowance = allowance.child(spec.limits.wall_time_ns.map(|wall| wall.get()));
        let elapsed = self.allowance_ledger(machine);
        let mut parent_limits = spec.limits.clone();
        if let Some(remaining) = allowance.inherited_remaining_ns() {
            let inherited_cap = elapsed.wall_time_ns.saturating_add(remaining);
            parent_limits.wall_time_ns = std::num::NonZeroU64::new(
                parent_limits
                    .wall_time_ns
                    .map_or(inherited_cap, |wall| wall.get().min(inherited_cap)),
            );
            if remaining == 0 {
                return Ok(Some(limit(AgentLimitKind::WallTime)));
            }
        }
        let mut reserved = Reserved::default();
        let mut granted = 0u32;
        // Decide every call before any child starts, so each grant is carved
        // from what the earlier siblings left.
        let mut plans = Vec::with_capacity(children.len());
        for child in &children {
            let instruction = delegate_instruction(&child.call.args);
            // The loop checks for a stop before every action; a soft stop can
            // still land while the write-ahead plans above await the sink.
            let refusal = if self.cancel.stop.source().is_some() {
                Some((ToolTermination::Interrupted, "interrupted"))
            } else if submit_call.is_some() {
                Some((
                    ToolTermination::Denied {
                        reason: DenyReason::AfterSubmit,
                    },
                    "after submit",
                ))
            } else if instruction.is_none()
                || !valid_call(&child.call.name, &child.call.args, program, validators)
            {
                Some((
                    ToolTermination::Exited { code: 2 },
                    "invalid or unknown tool call",
                ))
            } else if bounds.max_live == 0 {
                Some((deny(DenyReason::ChildLive), "child limit"))
            } else if (machine.state().child_count() as u64) + u64::from(granted)
                >= u64::from(bounds.max_total)
            {
                Some((deny(DenyReason::ChildTotal), "child limit"))
            } else {
                None
            };
            let plan = match refusal {
                Some((termination, text)) => Err(synthetic(&child.call, termination, text)),
                None => match carve(
                    &parent_limits,
                    machine.state().counters(),
                    &elapsed,
                    &reserved,
                    &child.requested_limits,
                ) {
                    Ok(limits) => {
                        reserved.add(&limits);
                        granted += 1;
                        Ok((limits, instruction.unwrap_or_default()))
                    }
                    Err(reason) => Err(synthetic(&child.call, deny(reason), "child limit")),
                },
            };
            plans.push(plan);
        }
        // Record every granted child's start in call order; the dense child
        // index is the session's folded child count.
        let mut sessions = Vec::with_capacity(plans.len());
        for (child, plan) in children.iter().zip(plans) {
            sessions.push(match plan {
                Err(outcome) => Err(outcome),
                Ok((limits, instruction)) => {
                    let path = machine
                        .state()
                        .path()
                        .child(machine.state().child_count() as u32);
                    self.emit(
                        machine,
                        AgentActionResult::ChildStarted {
                            child: path.clone(),
                            program: spec.definition_digest.clone(),
                            limits: limits.clone(),
                        },
                    )
                    .await?;
                    Ok(ChildSession {
                        spec: Arc::new(child_spec(&spec, instruction, limits)),
                        path,
                        parent_call: child.call.call_id.clone(),
                        parent_session_id: machine.state().session_id().to_owned(),
                        cancel: self.cancel.child(),
                        allowance: child_allowance.clone(),
                    })
                }
            });
        }
        let settled = join_all(sessions.into_iter().map(|session| async move {
            match session {
                Err(outcome) => Err(outcome),
                Ok(session) => {
                    let path = session.path.clone();
                    Ok((path, runner.run_child(session).await))
                }
            }
        }))
        .await;
        let mut sandbox_lost = false;
        let mut history_full = false;
        for (child, result) in children.iter().zip(settled) {
            let outcome = match result {
                Err(outcome) => outcome,
                Ok((path, child_outcome)) => {
                    self.emit(
                        machine,
                        AgentActionResult::ChildStopped {
                            child: path.clone(),
                            stop: child_outcome.stop,
                            counters: child_outcome.counters,
                        },
                    )
                    .await?;
                    // A child's carried subtree fault precedes its own
                    // terminal stop; the session keeps the earliest fault, in
                    // deterministic settlement (call) order.
                    if child_fault.is_none() {
                        *child_fault = child_outcome
                            .child_fault
                            .or_else(|| child_outcome.stop.as_child_fault());
                    }
                    let (termination, output) = child_observation(&path, &child_outcome.stop);
                    ToolOutcome {
                        call_id: child.call.call_id.clone(),
                        termination,
                        raw_output_bytes: output.len() as u64,
                        output,
                        duration_ns: child_outcome.ledger.wall_time_ns,
                    }
                }
            };
            sandbox_lost |= outcome.termination == ToolTermination::SandboxLost;
            self.emit(
                machine,
                AgentActionResult::ToolCompleted {
                    call_id: outcome.call_id.clone(),
                    termination: outcome.termination,
                    output: self.sink.blob(outcome.output.clone())?,
                    raw_output_bytes: outcome.raw_output_bytes,
                    duration_ns: outcome.duration_ns,
                },
            )
            .await?;
            history_full |= history
                .append(
                    &ObservationRenderer(program.observation).render(&outcome),
                    spec.limits.history_bytes.map(|cap| u64::from(cap.get())),
                )
                .is_err();
        }
        if sandbox_lost {
            return Ok(Some(AgentStopReason::SandboxLost));
        }
        if let Some(stop) = self.cancel_reason() {
            return Ok(Some(stop));
        }
        if history_full {
            return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
        }
        // A delegate batch that trailed `submit` was answered
        // `Denied{AfterSubmit}` above; with nothing else pending the session
        // ends `Submitted`, as after a tool batch.
        if submit_call.is_some()
            && !matches!(
                machine.decide(),
                AgentAction::RunTools(_) | AgentAction::Delegate(_)
            )
        {
            return Ok(Some(AgentStopReason::Submitted));
        }
        Ok(None)
    }
    #[allow(clippy::too_many_arguments)]
    async fn run_tools(
        &self,
        machine: &mut AgentStateMachine,
        batch: ToolBatch,
        program: &ToolLoopSpec,
        history: &mut ChatHistory,
        submit_call: &mut Option<ModelCallIndex>,
        submit_pending: &mut bool,
        validators: &ToolValidators,
    ) -> Result<Option<AgentStopReason>, TrajectoryError> {
        // Write-ahead plan, then bind the producer identity: each call's actual
        // planned-record sequence is registered to this session and wire call id
        // before dispatch, so an observation cut can bind only its own record.
        let mut planned = Vec::with_capacity(batch.calls.len());
        for call in &batch.calls {
            let seq = self
                .emit(
                    machine,
                    AgentActionResult::ToolPlanned {
                        call_id: call.call_id.clone(),
                        tool: call.name.clone(),
                        args: self.sink.blob(call.args.clone())?,
                    },
                )
                .await?;
            if let Some(scope) = &self.persistence {
                scope
                    .register_tool_owner(seq, machine.state().session_id(), call.call_id.as_str())
                    .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
            }
            planned.push(seq);
        }
        let batch_stop = self.cancel.stop.child();
        let submitted = Cell::new(submit_call.is_some());
        // The shell presets' submit double-confirm (Harbor bf991e49):
        // the first submit of a streak is
        // answered with the confirmation observation and the playback
        // continues; only a later turn's submit — the model has seen the
        // confirmation — settles the session Submitted. The flag is captured
        // before the batch: a first submit inside this batch must not
        // confirm itself.
        let submit_was_pending = *submit_pending;
        let outcomes = join_all(batch.calls.iter().zip(&planned).map(|(call, seq)| async {
            // Static native settlements have no upstream bounding. Keep that
            // producer proof separate from arbitrary dispatcher outcomes.
            let native = |termination, text| (synthetic(call, termination, text), true);
            // `seq` reborrows the shared `planned` vec (not this call frame),
            // so the returned future may outlive the closure call.
            if batch_stop.source().is_some() {
                return native(ToolTermination::Interrupted, "interrupted");
            }
            if submitted.get() {
                return native(
                    ToolTermination::Denied {
                        reason: DenyReason::AfterSubmit,
                    },
                    "after submit",
                );
            }
            if !valid_call(&call.name, &call.args, program, validators) {
                return native(
                    ToolTermination::Exited { code: 2 },
                    "invalid or unknown tool call",
                );
            }
            if call.name == "submit" && program.completion == CompletionPolicy::SubmitTool {
                // First submit of a streak (shell presets only): answer with
                // the confirmation observation and let the playback continue.
                // `submitted` stays unset so the turn's later batches still
                // execute — the oracle runs the completion's commands before
                // the confirmation check, and the
                // batching barrier keeps `submit` alone in its batch, so they
                // follow in this turn's later batches. A confirmed submit
                // keeps the barrier: its trailing calls are answered
                // Denied{AfterSubmit}. The record's ConfirmationAnswered
                // termination (never Exited{0}) is what lets replay/import
                // distinguish this answer from a settling submit.
                if aiperf_workloads::agent::presets::shell_turn_protocol(program.preset)
                    && !submit_was_pending
                {
                    return native(ToolTermination::ConfirmationAnswered, SUBMIT_CONFIRMATION);
                }
                submitted.set(true);
                return native(ToolTermination::Exited { code: 0 }, "submitted");
            }
            let Some(dispatcher) = self.tools else {
                return native(ToolTermination::Exited { code: 2 }, "unsupported tool");
            };
            let producer_exact_output = dispatcher.has_producer_exact_output();
            let outcome = dispatcher
                .dispatch(
                    call,
                    &ToolCallContext {
                        planned_seq: Some(*seq),
                        stop: &batch_stop,
                        timeout_ns: Some(machine.spec().limits.command_timeout_ns.get()),
                        max_parallel_tool_calls: machine.spec().limits.parallel_tool_call_limit(),
                    },
                )
                .await;
            if outcome.termination == ToolTermination::SandboxLost {
                batch_stop.fire(CancelSource::Parent);
            }
            (outcome, producer_exact_output)
        }))
        .await;
        let mut sandbox_lost = false;
        let mut history_full = false;
        for ((call, &seq), (outcome, native_output)) in
            batch.calls.iter().zip(&planned).zip(outcomes)
        {
            if outcome.call_id != call.call_id {
                return Ok(Some(fault(HarnessFaultCode::SettlementLost)));
            }
            sandbox_lost |= outcome.termination == ToolTermination::SandboxLost;
            if call.name == "submit" && program.completion == CompletionPolicy::SubmitTool {
                match outcome.termination {
                    // The confirmation entered history with this batch; only a
                    // later turn's submit settles the session, so the model
                    // always sees the confirmation first (Harbor bf991e49).
                    ToolTermination::ConfirmationAnswered => *submit_pending = true,
                    // The settling submit. The session's own latest call: the
                    // counters also carry delegated children's propagated
                    // charges.
                    ToolTermination::Exited { code: 0 } => {
                        *submit_call = Some(ModelCallIndex::new(
                            (machine.state().model_call_count() as u32).saturating_sub(1),
                        ));
                    }
                    _ => {}
                }
            }
            // The rendered observation is a second truncation surface: its
            // head/tail boundary can split a private value the dispatcher's
            // merge kept whole (the model codec expands bytes). Register an
            // actual render cut against this record's own planned identity —
            // never the reusable wire id — before any persistence decision
            // reads it; an untruncated render has no cut and registers
            // nothing.
            let (rendered, render_cuts) =
                ObservationRenderer(program.observation).render_with_cuts(&outcome);
            if let (Some(scope), false) = (&self.persistence, render_cuts.is_empty()) {
                let content = rendered.content.as_deref().unwrap_or("").as_bytes();
                scope
                    .retain_render_cut(seq, content, &render_cuts)
                    .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
            }
            // The observation's cuts registered during dispatch and render;
            // only this exact producer record's proven session owns them.
            let cut = match &self.persistence {
                Some(scope) => {
                    let session = machine.state().session_id();
                    // Final output may include annotations or replacements;
                    // even equal/larger payloads cannot prove absence of cuts.
                    let unknown_bounding = !native_output
                        && !scope
                            .observed_tool_output(seq, session)
                            .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
                    if unknown_bounding {
                        scope
                            .withhold_session(session)
                            .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
                    }
                    unknown_bounding
                        || scope
                            .withholds_tool(seq, session)
                            .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?
                }
                None => !native_output || !render_cuts.is_empty(),
            };
            if cut {
                self.cut_in_history.set(true);
                self.pending_cut.set(true);
                history.withhold_persistence();
            }
            self.emit_marked(
                machine,
                AgentActionResult::ToolCompleted {
                    call_id: outcome.call_id.clone(),
                    termination: outcome.termination,
                    output: self.sink.blob(outcome.output.clone())?,
                    raw_output_bytes: outcome.raw_output_bytes,
                    duration_ns: outcome.duration_ns,
                },
                cut.then_some(PersistenceDisposition::ToolOutput),
            )
            .await?;
            history_full |= history
                .append(
                    &rendered,
                    machine
                        .spec()
                        .limits
                        .history_bytes
                        .map(|cap| u64::from(cap.get())),
                )
                .is_err();
        }
        if sandbox_lost {
            return Ok(Some(AgentStopReason::SandboxLost));
        }
        if let Some(stop) = self.cancel_reason() {
            return Ok(Some(stop));
        }
        if history_full {
            return Ok(Some(limit(AgentLimitKind::HistoryBytes)));
        }
        // Calls that trail a confirmed `submit` in the same turn, tool or
        // delegate, are still answered (`Denied{AfterSubmit}`) before the
        // session ends. An unconfirmed first submit never reaches this:
        // `submit_call` stays unset and the playback continues.
        if submit_call.is_some()
            && !matches!(
                machine.decide(),
                AgentAction::RunTools(_) | AgentAction::Delegate(_)
            )
        {
            return Ok(Some(AgentStopReason::Submitted));
        }
        Ok(None)
    }
}
/// Sum one summarization sub-call's usage into the recovery's running total
/// (saturating, like the fold's own counter charging).
fn accumulate_usage(mut total: Usage, extra: Usage) -> Usage {
    total.prompt_tokens = total.prompt_tokens.saturating_add(extra.prompt_tokens);
    total.cached_prompt_tokens = total
        .cached_prompt_tokens
        .saturating_add(extra.cached_prompt_tokens);
    total.completion_tokens = total
        .completion_tokens
        .saturating_add(extra.completion_tokens);
    total
}

/// The synthetic user observation a format-rejected model call leaves in
/// history, so the next call is issued against a prompt that names the
/// rejection instead of an unchanged one.
///
/// Harbor parity (oracle bf991e49): a parse failure is handed back to the
/// model as the next user message — the oracle builds
/// `"Previous response had parsing errors:\n{feedback}\n\nPlease fix these
/// issues and provide a proper {response type}."` and continues the playback —
/// and a truncated completion is answered with the oracle's
/// `"ERROR!! NONE of the actions you just requested were performed because
/// you exceeded {limit}. … Re-issue this request, breaking it into chunks
/// each of which is less than {limit}."`, also continuing. Neither path
/// terminates on an error streak, matching this port's
/// `consecutive_format_errors: None` preset policy.
///
/// One deliberate divergence: the rejected assistant assembly itself never
/// enters history. Its tool calls never dispatched, so an assistant
/// `tool_calls` message would have no matching tool responses and strict chat
/// dialects reject such a request outright; the `format_error` trajectory
/// record retains the assembly's bytes losslessly instead. (The oracle keeps
/// the text because its protocol is parsed text, not native tool calls.) For
/// Length the oracle's `limit_str` is the model's own output limit when
/// known; the runner knows only the session's configured output cap.
fn format_feedback(
    kind: FormatErrorKind,
    rejected_tool_calls: Option<usize>,
    program: &ToolLoopSpec,
    max_tool_calls_per_turn: Option<NonZeroU32>,
    max_output_tokens: Option<u32>,
) -> ChatMessage {
    let content = match kind {
        FormatErrorKind::Length => {
            let limit_str = match max_output_tokens {
                Some(limit) => format!("{limit} tokens"),
                None => "the maximum output length".to_owned(),
            };
            format!(
                "ERROR!! NONE of the actions you just requested were performed \
                 because you exceeded {limit_str}. Your outputs must be less \
                 than {limit_str}. Re-issue this request, breaking it into \
                 chunks each of which is less than {limit_str}."
            )
        }
        FormatErrorKind::NoToolCall => {
            let mut names: Vec<&str> = program
                .tools
                .entries()
                .iter()
                .map(|tool| tool.name.as_str())
                .collect();
            match program.completion {
                CompletionPolicy::AssistantText => {
                    let tools = if names.is_empty() {
                        "No tools are available.".to_owned()
                    } else {
                        format!(
                            "Alternatively, call an available tool ({}) with JSON object arguments valid against its schema.",
                            names.join(", ")
                        )
                    };
                    format!(
                        "Previous response had format errors:\n\
                         Provide a nonempty ordinary final answer without tool calls. {tools}"
                    )
                }
                CompletionPolicy::SubmitTool => {
                    // Only benchmark completion grants an implicit submit.
                    if !names.contains(&"submit") {
                        names.push("submit");
                    }
                    format!(
                        "Previous response had format errors:\n\
                         ERROR: the response contained no valid tool call; every \
                         response must call at least one of the available tools ({}) \
                         with arguments that are a JSON object valid against that \
                         tool's schema.\n\n\
                         Please fix these issues and provide a proper response.",
                        names.join(", ")
                    )
                }
            }
        }
        FormatErrorKind::TooManyToolCalls => {
            let cap = max_tool_calls_per_turn.map(|cap| cap.get());
            let detail = match (rejected_tool_calls, cap) {
                (Some(count), Some(cap)) => format!(
                    "the response contained {count} tool calls, exceeding the \
                     per-response limit of {cap}"
                ),
                (None, Some(cap)) => {
                    format!(
                        "the response carried more tool calls than the per-response limit of {cap}"
                    )
                }
                (_, None) => {
                    "the response carried more tool calls than the per-response limit".to_owned()
                }
            };
            format!(
                "Previous response had format errors:\n\
                 ERROR: {detail}; none of the requested actions were performed.\n\n\
                 Please fix these issues and provide a proper response."
            )
        }
        FormatErrorKind::DuplicateToolCallId => "Previous response had format errors:\n\
             ERROR: the response reused a tool call id that an earlier response in this \
             session already declared (or declared the same id twice); tool call ids must \
             be unique per response within a session, and none of the requested actions \
             were performed.\n\n\
             Please fix these issues and provide a proper response, calling each tool with \
             a fresh unique id."
            .to_owned(),
    };
    ChatMessage {
        role: ChatRole::User,
        content: Some(content),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    }
}

/// The first submit's confirmation observation (Harbor bf991e49
/// `_get_completion_confirmation_message`, the
/// terminal-state wrapper is the trailing calls' own observations in this
/// native dialect), worded for the shell presets' tool-call dialect: the
/// oracle asks for `"task_complete": true` again; here the confirming act is
/// calling `submit` again.
const SUBMIT_CONFIRMATION: &str = "Are you sure you want to mark the task as complete? \
     This will trigger your solution to be graded and you won't be able to make any \
     further corrections. If so, call `submit` again.";

/// Whether a valid-call-less completion is the shell presets' legal no-op
/// wait rather than a format error. Harbor bf991e49's terminus-json-plain
/// dialect accepts a parsed `"commands": []` with at most a warning.
/// The native tool-call dialect carries no commands array, so the
/// allowance exists only where the distinction does: a completion with no
/// tool calls AND no text is the deliberate empty batch. Prose without a
/// call is a malformed reply (`NoToolCall`), and non-JSON-text dialects
/// cannot make the distinction at all — the allowance is scoped to the
/// aiperf-shell presets.
fn is_empty_wait_turn(program: &ToolLoopSpec, message: &ChatMessage) -> bool {
    aiperf_workloads::agent::presets::shell_turn_protocol(program.preset)
        && message.tool_calls.is_empty()
        && message
            .content
            .as_deref()
            .is_none_or(|content| content.trim().is_empty())
}

/// The shell presets' no-op wait observation. The oracle answers an empty
/// command batch with the current terminal state; the native runner holds no
/// terminal handle, so the observation
/// states the no-op and points at the preset's own observe tool — the same
/// loop shape as an answered `bash_poll` wait — and names the budget the
/// turn spent.
fn wait_observation() -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: Some(
            "No command ran: the response contained no tool call, which is accepted as a \
             no-op wait. Use bash_poll to observe a still-running command, bash to run a \
             new command, or submit when the change is complete. Each response spends one \
             model call from the session's budget."
                .into(),
        ),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    }
}

/// A call is dispatchable when the catalog names the tool, its arguments are a
/// JSON object, and the arguments validate against the tool's compiled schema.
/// A schema-invalid call is the model's format error: it settles on its own
/// call_id through the invalid-call observation and never reaches the
/// dispatcher, where it would otherwise surface as an infrastructure fault.
fn valid_call(
    name: &str,
    args: &[u8],
    program: &ToolLoopSpec,
    validators: &ToolValidators,
) -> bool {
    // Native submit without an authored schema is existing runner policy,
    // never an implicit allowance in the generic catalog validator.
    if name == "submit"
        && program.completion == CompletionPolicy::SubmitTool
        && program.tools.get(name).is_none()
    {
        return serde_json::from_slice::<serde_json::Value>(args)
            .is_ok_and(|value| value.is_object());
    }
    validators.validate(name, args).is_ok()
}
fn synthetic(call: &ToolCall, termination: ToolTermination, text: &'static str) -> ToolOutcome {
    ToolOutcome {
        call_id: call.call_id.clone(),
        termination,
        output: Bytes::from_static(text.as_bytes()),
        raw_output_bytes: text.len() as u64,
        duration_ns: 0,
    }
}
fn ledger(machine: &AgentStateMachine, at_ns: i64) -> AgentTimeLedger {
    if let Some(stop) = machine.state().stop() {
        return stop.ledger;
    }
    let (queue_ns, provision_ns, backoff_ns, sink_ns) = machine.state().wait_totals();
    AgentTimeLedger {
        wall_time_ns: at_ns.saturating_sub(machine.state().started_at_ns()).max(0) as u64,
        queue_ns,
        provision_ns,
        backoff_ns,
        sink_ns,
    }
}
fn deny(reason: DenyReason) -> ToolTermination {
    ToolTermination::Denied { reason }
}
fn fault(code: HarnessFaultCode) -> AgentStopReason {
    AgentStopReason::HarnessFault { code }
}
fn limit(kind: AgentLimitKind) -> AgentStopReason {
    AgentStopReason::Limit { limit: kind }
}
fn cancel_stop(source: CancelSource) -> AgentStopReason {
    if source == CancelSource::WallTime {
        limit(AgentLimitKind::WallTime)
    } else {
        AgentStopReason::Cancelled { source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;
    use aiperf_core::model::agent::trajectory::{AgentHeader, AgentPath};

    async fn memory_machine() -> (AgentStateMachine, Rc<TrajectorySink>, Rc<SimClock>) {
        let spec = aiperf_workloads::agent::presets::echo_spec(4, "task").unwrap();
        let (mut machine, started) = AgentStateMachine::open(
            spec.clone(),
            AgentHeader {
                session_id: "unbounded-emission".into(),
                path: AgentPath::root(),
                started_at_ns: 0,
                definition_digest: spec.definition_digest.clone(),
                parent_call: None,
            },
        );
        let sink = TrajectorySink::memory();
        let seq = sink.submit(started).await.unwrap();
        machine.sequence_started(seq).unwrap();
        (machine, sink, Rc::new(SimClock::new()))
    }

    fn records(sink: &TrajectorySink) -> Vec<TrajectoryRecord> {
        let TrajectorySink::Memory(memory) = sink else {
            panic!("expected memory sink");
        };
        memory.records()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unbounded_emit_preserves_restamped_events_and_zero_sink_ledger() {
        let (mut machine, sink, clock) = memory_machine().await;
        let model = crate::kernel::agent::model::ScriptedModelClient::new([]);
        let runner = AgentRunner::new(
            clock.clone(),
            &model,
            None,
            sink.clone(),
            SessionCancel::eval(),
        );
        let sampling = sink
            .blob(Bytes::from_static(br#"{"temperature":0.0}"#))
            .unwrap();
        runner
            .emit(
                &mut machine,
                AgentActionResult::ModelPlanned {
                    call: ModelCallIndex::new(0),
                    appended: Vec::new(),
                    policy_records: Vec::new(),
                    tools: None,
                    sampling,
                    max_output_tokens: Some(128),
                },
            )
            .await
            .unwrap();
        clock.advance_to(100);
        runner
            .emit_at(
                &mut machine,
                Some(40),
                AgentActionResult::ModelFirstToken {
                    call: ModelCallIndex::new(0),
                },
                None,
            )
            .now_or_never()
            .expect("unbounded submission is immediately ready")
            .unwrap();
        runner
            .emit(
                &mut machine,
                AgentActionResult::Stopped {
                    stop: cancel_stop(CancelSource::PhaseEnd),
                },
            )
            .now_or_never()
            .expect("terminal submission is immediately ready")
            .unwrap();
        let recorded = records(&sink);
        assert_eq!(
            recorded.iter().map(|record| record.seq).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(recorded[2].at_ns, 40);
        assert!(matches!(
            &recorded[2].event,
            TrajectoryEvent::ModelCallFirstToken(_)
        ));
        assert!(recorded.iter().all(|record| !matches!(
            &record.event,
            TrajectoryEvent::Waited(waited) if waited.kind == WaitKind::Sink
        )));
        let TrajectoryEvent::Stopped(stopped) = &recorded[3].event else {
            panic!("expected terminal record");
        };
        assert_eq!(stopped.ledger.sink_ns, 0);
        assert_eq!(runner.allowance_ledger(&machine).sink_ns, 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn future_restamp_refuses_before_assigning_or_appending_a_record() {
        let (mut machine, sink, clock) = memory_machine().await;
        let model = crate::kernel::agent::model::ScriptedModelClient::new([]);
        let runner = AgentRunner::new(
            clock.clone(),
            &model,
            None,
            sink.clone(),
            SessionCancel::eval(),
        );
        clock.advance_to(100);
        let result = runner
            .emit_at(
                &mut machine,
                Some(101),
                AgentActionResult::Stopped {
                    stop: cancel_stop(CancelSource::PhaseEnd),
                },
                None,
            )
            .now_or_never()
            .expect("refusal is immediate");
        assert!(matches!(
            result,
            Err(TrajectoryError::Io(std::io::ErrorKind::InvalidData))
        ));
        assert_eq!(records(&sink).len(), 1);
        let seq = runner
            .emit(
                &mut machine,
                AgentActionResult::Stopped {
                    stop: cancel_stop(CancelSource::PhaseEnd),
                },
            )
            .await
            .unwrap();
        assert_eq!(
            seq, 1,
            "refused future timestamps do not consume a sequence"
        );
    }

    /// The shell `bash` schema bounds the model-authored observation window.
    ///
    /// The dispatchers resolve an absent `duration` to Harbor's one-second
    /// default and clamp an authored value to the 60 s ceiling; this compiled
    /// validator is what refuses a value outside the schema *before* dispatch,
    /// so a malformed duration is a format error rather than a silently
    /// defaulted window. An over-large value is deliberately accepted and
    /// clamped, which is Harbor's `min(parsed_cmd.duration, 60)`
    /// (pin bf991e49, terminus_2.py:1310).
    #[test]
    fn the_shell_bash_schema_bounds_the_authored_duration() {
        let spec = aiperf_workloads::agent::presets::resolve(
            aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
            10,
            "task",
            false,
        )
        .expect("the shell preset resolves");
        // `AgentProgram` has one variant, so this is an irrefutable binding and
        // needs no `else` (which would be unreachable and fail `-D warnings`).
        let AgentProgram::ToolLoop(program) = &spec.program;
        let validators = ToolValidators::compile(&program.tools).expect("the catalog compiles");
        for (args, expected) in [
            (r#"{"command":"ls"}"#, true),
            (r#"{"command":"ls","duration":0}"#, true),
            (r#"{"command":"ls","duration":0.1}"#, true),
            (r#"{"command":"ls","duration":60}"#, true),
            // Accepted and clamped by the dispatcher, never refused here.
            (r#"{"command":"ls","duration":600}"#, true),
            (r#"{"command":"ls","duration":-5}"#, false),
            (r#"{"command":"ls","duration":"30"}"#, false),
            (r#"{"command":"ls","duration":null}"#, false),
            (r#"{"command":"ls","unknown":1}"#, false),
        ] {
            assert_eq!(
                validators.validate("bash", args.as_bytes()).is_ok(),
                expected,
                "{args}"
            );
        }
    }
}
