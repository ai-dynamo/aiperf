// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local binding. Ledger custody outlives every request waiter.

use crate::adaptive::AdaptiveTerminalRecordSource;
use crate::hosted::{
    binding::{TerminalFreezeError, freeze_client_outcome, freeze_terminal},
    *,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::metrics::observer_metadata::NativeReportObserver;
use aiperf_core::model::metrics::observer_metadata::NativeReportObserverFactory;
use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use aiperf_core::request_execution::{
    dispatch::{MeasuredContext, MeasuredOutcome, PendingRequestReport},
    measure::{begin_measured_request, complete_request_report},
};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};
use tokio::sync::oneshot;
use uuid::Uuid;

pub struct Record {
    pub(crate) lifecycle: crate::hosted::lifecycle::ClientLifecycle,
    pub input_tokens: u32,
    /// Suppressed inference must never produce an engine token observation.
    pub is_prewarm: bool,
    pub registration: u64,
    pub withdrawn: bool,
    /// Marked only when the reactor returns this submission to the host.
    pub crossed_seam: bool,
    /// Physical engine settlement only; never a client-only failure.
    pub terminal: Option<(TerminalStatus, SimInstant)>,
    /// A started client attempt that never reached the engine.
    pub client_terminal: Option<(ClientOutcome, SimInstant)>,
    /// Native status after configured/workload cancellation normalization.
    pub normalized_terminal: Option<aiperf_core::model::exchange::dispatch::ReplayTerminalStatus>,
    pub tokens: Vec<u32>,
    pub first_token: Option<SimInstant>,
    pub last_token: Option<SimInstant>,
    pub echo: Option<TerminalEcho>,
    pub canceled: bool,
    /// First reason AIPerf cancelled; `None` when it never did.
    pub cancel_reason: Option<crate::hosted::binding::CancelReason>,
    /// Observed token/deadline firing time; absent for untimed teardown.
    pub cancellation_at: Option<SimInstant>,
    /// The instant AIPerf decided the cancel, for every cancel including
    /// untimed teardown and halts. The engine applies a cancel decided at `t`
    /// before it settles work at `t`, so a token or non-`Canceled` terminal
    /// stamped at or after this instant contradicts the cancel; only one
    /// stamped strictly before it supersedes the cancel.
    pub canceled_at: Option<SimInstant>,
    pub pending: Option<PendingRequestReport>,
    pub waiter: Option<oneshot::Sender<MeasuredOutcome>>,
    pub native_row: Option<serde_json::Value>,
    /// Whether this request contributes to benchmark results.
    pub in_results: bool,
    /// The AgentPerf v2 loop lane whose measured slice holds this request.
    pub slice_lane: Option<u32>,
    /// Whether this request belongs to an adaptive phase and must retain its
    /// original terminal sample for the window sampler.
    pub collect_adaptive: bool,
    /// Original terminal sample for the adaptive window, consumed once by the
    /// scheduled runtime's record processor.
    pub adaptive_sample: Option<(i64, Option<crate::adaptive::RequestSample>)>,
}

impl Record {
    /// Every legitimate client settlement retires the logical obligation.
    pub fn is_settled(&self) -> bool {
        self.withdrawn || self.terminal.is_some() || self.client_terminal.is_some()
    }

    pub fn terminal_at(&self) -> Option<SimInstant> {
        self.terminal
            .map(|(_, at)| at)
            .or(self.client_terminal.map(|(_, at)| at))
    }
}

/// Phase-owned classification captured synchronously at scheduler issuance,
/// before a dispatch future can be delayed across a seamless boundary.
#[derive(Clone)]
pub struct IssuedScope {
    /// Source issuance, in native run-relative nanoseconds.
    pub issued_ns: i64,
    /// Whether source issuance represents a policy credit.
    pub has_credit_timestamp: bool,
    /// Genuine source worker scheduling/drop, if observed, run-relative.
    /// Readiness and engine admission are not evidence for this optional hop.
    pub worker_drop_ns: Option<i64>,
    /// Raw authored schedule coordinate; independent of readiness and credit.
    pub authored_schedule_ns: Option<i64>,
    /// Source-mapped authored schedule on the absolute host clock, when known.
    pub authored_schedule_at_ns: Option<i64>,
    pub in_results: bool,
    pub collect_adaptive: bool,
    /// The issuing scheduled phase's record labels. A graph sink stamps its
    /// requests' metadata itself and leaves this absent; a scheduled turn
    /// without it is a composition defect.
    pub scheduled_phase: Option<ScheduledRecordPhase>,
}

/// The phase columns a scheduled request's record exports, as the live
/// capture stamps them: the issuing phase's binary phase and its record
/// identity. Shared by every request the phase issues.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledRecordPhase {
    pub phase: aiperf_core::model::metrics::Phase,
    pub identity: Rc<aiperf_core::model::metrics::ingest::RecordPhaseIdentity>,
    /// Fixed replay's source-owned mapping, shared by the issuing phase.
    pub schedule_clock: Option<Rc<ScheduledClock>>,
}

/// Diagnostic mapping from a raw trace timestamp to its real fixed-schedule
/// deadline. The workload owns the trace zero; the phase sidecar supplies the
/// same epoch used by the scheduled runtime. This never schedules work itself.
#[derive(Debug, PartialEq)]
pub struct ScheduledClock {
    pub schedule_zero_ms: f64,
    pub phase_start_ns: Cell<Option<i64>>,
}

impl ScheduledClock {
    fn map_timestamp(&self, timestamp_ms: f64) -> anyhow::Result<Option<i64>> {
        let Some(epoch) = self.phase_start_ns.get() else {
            return Ok(None);
        };
        let offset = crate::scheduling::fixed_schedule::milliseconds_to_ns(
            timestamp_ms - self.schedule_zero_ms,
        )?;
        Ok(Some(epoch.checked_add(offset).ok_or_else(|| {
            anyhow::anyhow!("fixed schedule clock mapping overflow")
        })?))
    }
}

/// Local custody failures, never facts emitted by the engine.
#[derive(Debug, thiserror::Error)]
pub enum LocalRequestFailure {
    #[error("duplicate local submission for {0:?}")]
    DuplicateSubmission(RequestId),
    #[error("duplicate local prepared request for {0:?}")]
    DuplicatePreparedRequest(RequestId),
    #[error("request {0:?} withdrawn before crossing to the engine; no terminal exists")]
    Withdrawn(RequestId),
}

/// Source diagnostics for AIPerf's report path, never a host contract fault.
/// Serialization messages can include record values or paths; retain only their
/// structured category, location and I/O kind. Report errors and their token-count
/// sources are closed enums with payload-free diagnostics.
#[derive(Clone, Debug, thiserror::Error)]
pub enum ReportFailure {
    #[error(
        "native row serialization: {category} at line {line} column {column} (I/O kind: {io_kind:?}); message redacted"
    )]
    Serialization {
        category: &'static str,
        line: usize,
        column: usize,
        io_kind: Option<std::io::ErrorKind>,
    },
    #[error("native report completion")]
    Completion(#[source] aiperf_core::request_execution::dispatch::RequestReportError),
}

pub fn serialization_failure(error: serde_json::Error) -> ReportFailure {
    ReportFailure::Serialization {
        category: match error.classify() {
            serde_json::error::Category::Io => "I/O",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "end of input",
        },
        line: error.line(),
        column: error.column(),
        io_kind: error.io_error_kind(),
    }
}

#[derive(Default)]
pub struct State {
    pub issued_scopes: BTreeMap<RequestId, IssuedScope>,
    pub records: BTreeMap<RequestId, Record>,
    pub submits: Vec<SubmitRequest>,
    pub cancels: Vec<RequestId>,
    pub scrape: bool,
    pub error: Option<ContractViolation>,
    pub report_error: Option<ReportFailure>,
    /// Why the host stopped the run; `None` until a halt arrives.
    pub halt: Option<crate::hosted::HaltCause>,
    /// The instant of the first halt. Every request ends at or before it, so
    /// a token or terminal stamped after it is refused on every later step.
    pub halted_at: Option<SimInstant>,
    pub pending_reports: usize,
    pub superseded_cancels: u64,
    /// Scheduled-phase diagnostics recorded by the scheduled composition.
    pub summary: Option<crate::hosted::SimulationSummary>,
}
impl State {
    pub fn failure(&self) -> Option<EmbedError> {
        self.error.clone().map(EmbedError::Contract).or_else(|| {
            self.report_error
                .clone()
                .map(|error| EmbedError::Execution(Box::new(error)))
        })
    }

    pub fn live(&self) -> u64 {
        self.records.values().filter(|r| !r.is_settled()).count() as u64
    }
    /// Cancel `id`, decided at `decided`; `at` is the observed firing time
    /// the report records, absent for untimed teardown.
    fn cancel(
        &mut self,
        id: RequestId,
        reason: crate::hosted::binding::CancelReason,
        decided: SimInstant,
        at: Option<SimInstant>,
    ) {
        if let Some(record) = self.records.get_mut(&id)
            && !record.is_settled()
            && !record.canceled
        {
            record.canceled = true;
            record.cancel_reason = Some(reason);
            record.cancellation_at = at;
            record.canceled_at = Some(decided);
            self.cancels.push(id);
        }
    }
    /// Halt the run at `at`, cancelling every live request at that instant.
    pub fn halt(&mut self, cause: crate::hosted::HaltCause, at: SimInstant) {
        // The first cause is the one that stopped the run; a later time-limit
        // tick during the drain must not relabel an operator stop.
        self.halt.get_or_insert(cause);
        self.halted_at.get_or_insert(at);
        let mut ids: Vec<_> = self
            .records
            .iter()
            .map(|(id, r)| (r.registration, *id))
            .collect();
        ids.sort_unstable();
        for (_, id) in ids {
            self.cancel(id, crate::hosted::binding::CancelReason::Workload, at, None);
        }
    }
    /// Retire local-only obligations before the reactor's final park. Dropping
    /// their senders can wake awaited dispatches and enable more workload work.
    pub fn withdraw_batch(&mut self) -> bool {
        let submitted: BTreeSet<_> = self.submits.iter().map(|s| s.id).collect();
        let withdrawn: BTreeSet<_> = self
            .cancels
            .iter()
            .filter(|id| submitted.contains(id))
            .copied()
            .collect();
        for id in &withdrawn {
            if let Some(record) = self.records.get_mut(id) {
                record.withdrawn = true;
                record.lifecycle.withdrawn_at = record.canceled_at;
                // No transport or engine obligation ever existed. Drop only the waiter;
                // never synthesize a terminal or feed the digest builder.
                record.waiter.take();
                record.pending.take();
            }
        }
        self.cancels.retain(|id| !withdrawn.contains(id));
        self.submits
            .retain(|submit| !withdrawn.contains(&submit.id));
        !withdrawn.is_empty()
    }

    /// Extract effects only after withdrawal and ready work have both settled.
    /// Unlike withdrawal, this operation must not wake any task.
    pub fn batch(&mut self, next_wakeup: Option<SimInstant>) -> StepOutput {
        for submit in &self.submits {
            if let Some(record) = self.records.get_mut(&submit.id) {
                record.crossed_seam = true;
            }
        }
        StepOutput {
            cancels: std::mem::take(&mut self.cancels),
            submits: std::mem::take(&mut self.submits),
            next_wakeup,
            scrape: std::mem::take(&mut self.scrape),
        }
    }
}

/// The two authorities that can finish a real transport attempt. A withdrawal
/// is deliberately not one: it has no native latency or report to complete.
#[derive(Clone, Copy)]
enum AttemptSettlement {
    Engine {
        status: TerminalStatus,
        echo: TerminalEcho,
        cause: Option<RejectionCause>,
        usage: Usage,
    },
    Client(ClientOutcome),
}

struct DispatchFeedback<'a> {
    on_first_token: &'a dyn Fn(i64),
    on_transport_start: Option<&'a dyn Fn(i64)>,
}

/// Preserve the workload's selected deadline authority through the send wait.
/// A planned graph abort and configured cancellation can share the same anchor
/// without sharing their native outcome classification.
#[derive(Clone, Copy)]
struct PostSendCancellation {
    delay_ns: i64,
    reason: crate::hosted::binding::CancelReason,
}

pub struct EmbedExecutor {
    pub state: Rc<RefCell<State>>,
    pub clock: Rc<SimClock>,
    pub observer: Rc<dyn NativeReportObserver>,
    pub native_results: &'static dyn NativeReportObserverFactory,
    pub server_metrics: Rc<RefCell<crate::hosted::server_metrics::HostedServerMetrics>>,
    pub origin: i64,
    pub staged: RefCell<BTreeMap<RequestId, SubmitRequest>>,
    pub prompts: RefCell<Option<std::sync::Arc<crate::hosted::corpus::PreparedPrompts>>>,
    marked_prompts: RefCell<crate::hosted::corpus::MarkedPromptCache>,
    pub token_wakeup: tokio::sync::Notify,
    pub report_wakeup: Rc<tokio::sync::Notify>,
    /// Monotonic count of finished units of workload work: processed engine
    /// observations and retired report tasks.
    ///
    /// The reactor hands this to the same-instant pump as its completed-work
    /// witness, so a long zero-delay burst that keeps finishing work is not
    /// mistaken for a body spinning on itself.
    pub completed: Rc<Cell<u64>>,
}
impl EmbedExecutor {
    pub fn new(
        clock: Rc<SimClock>,
        origin: i64,
        native_results: &'static dyn NativeReportObserverFactory,
        server_metrics: &'static dyn aiperf_core::model::metrics::NativeServerMetricsAccumulatorFactory,
    ) -> Self {
        let state = Rc::new(RefCell::new(State::default()));
        Self {
            observer: native_results.create(
                clock.clone(),
                origin,
                aiperf_core::model::metrics::MetricsConfig::default(),
                true,
            ),
            native_results,
            state,
            clock,
            origin,
            server_metrics: Rc::new(RefCell::new(
                crate::hosted::server_metrics::HostedServerMetrics::new(server_metrics.create()),
            )),
            staged: RefCell::new(BTreeMap::new()),
            prompts: RefCell::new(None),
            marked_prompts: RefCell::default(),
            token_wakeup: tokio::sync::Notify::new(),
            report_wakeup: Rc::new(tokio::sync::Notify::new()),
            completed: Rc::new(Cell::new(0)),
        }
    }

    /// Monotonic witness of finished workload work, for the pump's same-instant
    /// progress accounting.
    pub fn completed_work(&self) -> Rc<Cell<u64>> {
        self.completed.clone()
    }

    fn note_completed_work(&self) {
        self.completed.set(self.completed.get() + 1);
    }
    pub fn install_prompts(&self, prompts: std::sync::Arc<crate::hosted::corpus::PreparedPrompts>) {
        *self.prompts.borrow_mut() = Some(prompts);
    }
    pub fn request_scrape(&self) {
        self.state.borrow_mut().scrape = true;
    }

    fn first_token_ttft_ns(&self, id: RequestId) -> Option<i64> {
        let state = self.state.borrow();
        let record = state.records.get(&id)?;
        // Observation admission validates token ordering and the run-relative
        // timestamp range; the request-relative span therefore fits too.
        record
            .first_token
            .zip(record.lifecycle.transport_started_at)
            .and_then(|(first, start)| first.as_nanos().checked_sub(start.as_nanos()))
    }

    fn relative(&self, at: SimInstant, id: RequestId) -> Result<i64, EmbedError> {
        at.as_nanos()
            .checked_sub(self.origin)
            .filter(|relative| *relative >= 0)
            .ok_or_else(|| {
                ContractViolation::Lifecycle {
                    id,
                    rule: "timestamp before run origin or relative timestamp overflow",
                }
                .into()
            })
    }
    #[cfg(any(test, feature = "test-util"))]
    pub async fn execute_request(
        &self,
        request: SubmitRequest,
        context: MeasuredContext,
    ) -> Result<MeasuredOutcome, EmbedError> {
        let id = request.id;
        self.execute_request_classified(request, context, true)
            .await?
            .ok_or_else(|| EmbedError::Execution(Box::new(LocalRequestFailure::Withdrawn(id))))
    }

    /// Register source facts once and wait for legitimate client settlement.
    /// `None` is a withdrawal without a transport attempt, not an engine terminal.
    pub async fn execute_request_classified(
        &self,
        mut request: SubmitRequest,
        mut context: MeasuredContext,
        in_results: bool,
    ) -> Result<Option<MeasuredOutcome>, EmbedError> {
        let id = request.id;
        let uuid = Uuid::from_bytes(id.as_uuid_bytes());
        let ready_at = SimInstant::from_nanos(self.clock.now_ns());
        self.relative(ready_at, id)?;
        // Staging and prompt preparation are not host handoff. Every emitted
        // request is stamped here, at the current parked reactor instant.
        request.ready_at = ready_at;
        let input_tokens = u32::try_from(request.prompt.ids.len()).map_err(|_| {
            ContractViolation::EchoMismatch {
                id,
                field: "input token count overflow",
            }
        })?;
        // The authored prefix is the cross-request KV identity a host may key a
        // prefix cache on; one reaching past the prompt, or claimed for
        // length-only tokens, would let that key span tokens with no authored
        // identity.
        if request.prompt.provenance.authored_prefix_tokens > input_tokens
            || (request.prompt.provenance.identity == crate::hosted::PromptIdentity::LengthOnly
                && request.prompt.provenance.authored_prefix_tokens != 0)
        {
            return Err(ContractViolation::EchoMismatch {
                id,
                field: "authored prompt prefix",
            }
            .into());
        }
        if context.input_length != request.prompt.ids.len()
            || context.requested_output_length != request.max_output_tokens as usize
        {
            return Err(ContractViolation::EchoMismatch {
                id,
                field: "measured request lengths",
            }
            .into());
        }
        let (sender, receiver) = oneshot::channel();
        {
            let mut state = self.state.borrow_mut();
            if let Some(error) = state.failure() {
                return Err(error);
            }
            if state.halt.is_some() {
                return Err(ContractViolation::Poisoned.into());
            }
            if state.records.contains_key(&id) {
                return Err(EmbedError::Execution(Box::new(
                    LocalRequestFailure::DuplicateSubmission(id),
                )));
            }
            let registration = state.records.len() as u64;
            let scope = state.issued_scopes.remove(&id);
            if let Some(scope) = &scope {
                context.arrival_ns = scope.issued_ns;
                context.metadata.has_credit_timestamp = scope.has_credit_timestamp;
            }
            let in_results = scope.as_ref().map_or(in_results, |scope| scope.in_results);
            let collect_adaptive = scope.as_ref().is_some_and(|scope| scope.collect_adaptive);
            let worker_drop_ns = scope.as_ref().and_then(|scope| scope.worker_drop_ns);
            let mut lifecycle = crate::hosted::lifecycle::ClientLifecycle::new(
                id,
                ready_at,
                self.origin,
                context.arrival_ns,
                context.metadata.has_credit_timestamp,
                worker_drop_ns,
                scope.as_ref().and_then(|scope| scope.authored_schedule_ns),
            )?;
            lifecycle.authored_schedule_at_ns = scope
                .as_ref()
                .and_then(|scope| scope.authored_schedule_at_ns);
            begin_measured_request(self.observer.as_ref(), uuid, &context);
            if let Some(drop_ns) = worker_drop_ns {
                // This is a source-owned worker fact, not the host's engine
                // scheduler admission and not an inferred zero-cost queue.
                self.observer.on_admit(uuid, drop_ns, 0);
            }
            state.records.insert(
                id,
                Record {
                    lifecycle,
                    input_tokens,
                    is_prewarm: request.is_prewarm,
                    registration,
                    withdrawn: false,
                    crossed_seam: false,
                    terminal: None,
                    client_terminal: None,
                    normalized_terminal: None,
                    tokens: Vec::new(),
                    first_token: None,
                    last_token: None,
                    echo: None,
                    canceled: false,
                    cancel_reason: None,
                    cancellation_at: None,
                    canceled_at: None,
                    native_row: None,
                    in_results,
                    slice_lane: context.metadata.slice_lane,
                    collect_adaptive,
                    adaptive_sample: None,
                    pending: Some(PendingRequestReport::new(
                        uuid,
                        context.report,
                        context.control_policy,
                    )),
                    waiter: Some(sender),
                },
            );
            state.submits.push(request);
        }
        let _guard = CancelOnDrop {
            state: self.state.clone(),
            clock: self.clock.clone(),
            id,
        };
        match receiver.await {
            Ok(outcome) => Ok(Some(outcome)),
            Err(_)
                if self
                    .state
                    .borrow()
                    .records
                    .get(&id)
                    .is_some_and(|record| record.withdrawn) =>
            {
                Ok(None)
            }
            Err(_) => Err(ContractViolation::Poisoned.into()),
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub async fn execute(&self, request: SubmitRequest) -> Result<MeasuredOutcome, EmbedError> {
        self.execute_with_policy(
            request,
            aiperf_core::request_execution::dispatch::OperationControlPolicy {
                context_overflow_substrings: std::sync::Arc::from([
                    "maximum context length".to_owned()
                ]),
                classify_context_overflow: crate::agentx::scenario::is_context_overflow_response,
            },
        )
        .await
    }
    #[cfg(any(test, feature = "test-util"))]
    pub async fn execute_with_policy(
        &self,
        request: SubmitRequest,
        policy: aiperf_core::request_execution::dispatch::OperationControlPolicy,
    ) -> Result<MeasuredOutcome, EmbedError> {
        use aiperf_core::request_execution::dispatch::{IngestDemand, ReportDemand};
        let context = MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: self.relative(SimInstant::from_nanos(self.clock.now_ns()), request.id)?,
            input_length: request.prompt.ids.len(),
            requested_output_length: request.max_output_tokens as usize,
            metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                use_server_token_count: Some(false),
                ..Default::default()
            },
            report: ReportDemand {
                ingest: IngestDemand::Consume,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: policy,
        };
        self.execute_request(request, context).await
    }

    pub fn observe(
        &self,
        observation: &Observation,
        now: SimInstant,
        local: &tokio::task::LocalSet,
    ) -> Result<(), EmbedError> {
        // An observation is an engine effect that has already happened: taking
        // it in is finished work, and the pump's progress accounting counts it.
        self.note_completed_work();
        let (id, at) = match observation {
            Observation::TransportStarted { id, at }
            | Observation::RequestSent { id, at }
            | Observation::EngineArrived { id, at }
            | Observation::WithdrawnBeforeDispatch { id, at }
            | Observation::TerminalBeforeEngine { id, at, .. }
            | Observation::Admitted { id, at, .. }
            | Observation::Token { id, at, .. }
            | Observation::Terminal { id, at, .. } => (*id, *at),
            Observation::EngineMetrics { at, families } => {
                if *at > now || at.as_nanos() < self.origin {
                    return Err(ContractViolation::MetricsTimestampOutsideRun {
                        at: *at,
                        origin: SimInstant::from_nanos(self.origin),
                        now,
                    }
                    .into());
                }
                return self.server_metrics.borrow_mut().observe(*at, families);
            }
        };
        if at > now {
            return Err(ContractViolation::FromFuture { id, at, now }.into());
        }
        let relative = self.relative(at, id)?;
        let mut state = self.state.borrow_mut();
        let halted_at = state.halted_at;
        let record = state
            .records
            .get_mut(&id)
            .ok_or(ContractViolation::UnknownRequest(id))?;
        if !record.crossed_seam {
            return Err(ContractViolation::BeforeHandoff(id).into());
        }
        if record.is_settled() {
            return Err(if matches!(
                observation,
                Observation::Terminal { .. }
                    | Observation::TerminalBeforeEngine { .. }
                    | Observation::WithdrawnBeforeDispatch { .. }
            ) {
                ContractViolation::DuplicateTerminal(id)
            } else {
                ContractViolation::AfterTerminal(id)
            }
            .into());
        }
        refuse_past_cancellation(observation, record.canceled_at, halted_at)?;
        if matches!(
            observation,
            Observation::WithdrawnBeforeDispatch { .. }
                | Observation::TerminalBeforeEngine {
                    outcome: ClientOutcome::Canceled,
                    ..
                }
        ) && !record.canceled
        {
            return Err(ContractViolation::UnrequestedCancel(id).into());
        }
        record.lifecycle.observe(id, at, now, observation)?;
        let uuid = Uuid::from_bytes(id.as_uuid_bytes());
        match observation {
            Observation::TransportStarted { .. } | Observation::RequestSent { .. } => {
                // The execution owner delivers start feedback and arms send-
                // anchored cancellation before this feedback round can park.
                self.token_wakeup.notify_waiters();
            }
            Observation::EngineArrived { .. } | Observation::Admitted { .. } => {}
            Observation::WithdrawnBeforeDispatch { .. } => {
                record.withdrawn = true;
                record.waiter.take();
                record.pending.take();
                self.report_wakeup.notify_waiters();
                self.token_wakeup.notify_waiters();
            }
            Observation::TerminalBeforeEngine { outcome, .. } => {
                self.complete_attempt(
                    &mut state,
                    id,
                    at,
                    AttemptSettlement::Client(*outcome),
                    local,
                )?;
            }
            Observation::Token { token_id, .. } => {
                // Refuse contradictory generated work before measuring it or
                // waking a continuation for a non-generating submission.
                if record.is_prewarm {
                    return Err(ContractViolation::EchoMismatch {
                        id,
                        field: "token for a prewarm request",
                    }
                    .into());
                }
                // Observations arrive in engine emission order, so a token
                // stamped before this request's previous token contradicts the
                // stream. Accepting it would report the later instant as TTFT
                // and the earlier one as the last content, so refuse it.
                if let Some(previous) = record.last_token
                    && at < previous
                {
                    return Err(ContractViolation::EchoMismatch {
                        id,
                        field: "token before the previous token",
                    }
                    .into());
                }
                record.tokens.push(*token_id);
                record.first_token.get_or_insert(at);
                record.last_token = Some(at);
                self.observer.on_token(uuid, relative);
                self.token_wakeup.notify_waiters();
            }
            Observation::Terminal {
                status,
                echo,
                cause,
                usage,
                ..
            } => {
                if let Some(previous) = record.last_token
                    && at < previous
                {
                    return Err(ContractViolation::EchoMismatch {
                        id,
                        field: "terminal before the last token",
                    }
                    .into());
                }
                if Some(echo.arrival) != record.lifecycle.engine_arrived_at {
                    return Err(ContractViolation::EchoMismatch {
                        id,
                        field: "arrival",
                    }
                    .into());
                }
                if echo.input_tokens != record.input_tokens {
                    return Err(ContractViolation::EchoMismatch {
                        id,
                        field: "input_tokens",
                    }
                    .into());
                }
                if *status == TerminalStatus::Canceled && !record.canceled {
                    return Err(ContractViolation::UnrequestedCancel(id).into());
                }
                if let Some(cause) = cause
                    && matches!(status, TerminalStatus::Completed | TerminalStatus::Canceled)
                {
                    return Err(ContractViolation::InvalidTerminal {
                        id,
                        status: *status,
                        cause: *cause,
                    }
                    .into());
                }
                self.complete_attempt(
                    &mut state,
                    id,
                    at,
                    AttemptSettlement::Engine {
                        status: *status,
                        echo: *echo,
                        cause: *cause,
                        usage: *usage,
                    },
                    local,
                )?;
            }
            // Engine metrics were fully observed by the early return above.
            Observation::EngineMetrics { .. } => return Ok(()),
        }
        Ok(())
    }

    /// Complete native report custody independently of a request waiter. A
    /// dropped workload future cannot strand an accepted client or engine result.
    fn complete_attempt(
        &self,
        state: &mut State,
        id: RequestId,
        at: SimInstant,
        authority: AttemptSettlement,
        local: &tokio::task::LocalSet,
    ) -> Result<(), EmbedError> {
        let relative = self.relative(at, id)?;
        let uuid = Uuid::from_bytes(id.as_uuid_bytes());
        let record = state
            .records
            .get_mut(&id)
            .ok_or(ContractViolation::UnknownRequest(id))?;
        let start = record
            .lifecycle
            .transport_started_at
            .ok_or(ContractViolation::Lifecycle {
                id,
                rule: "transport start is required for native completion",
            })?;
        let mut pending = record
            .pending
            .take()
            .ok_or(ContractViolation::AfterTerminal(id))?;
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(start.as_nanos()),
            end_ns: Some(at.as_nanos()),
            last_content_ns: record.last_token.map(SimInstant::as_nanos),
            // The observed cancellation is independent of terminal time, even
            // when an earlier physical completion supersedes the cancellation.
            cancellation_ns: record.cancellation_at.map(SimInstant::as_nanos),
            ..Default::default()
        });
        let frozen = match authority {
            AttemptSettlement::Engine {
                status,
                cause,
                usage,
                ..
            } => {
                // Engine usage retains its own optional authority. A client-only
                // failure cannot produce engine usage, rejection or an echo.
                if let Some(cached) = usage.cached_tokens {
                    self.observer.on_usage(
                        uuid,
                        aiperf_core::model::exchange::dispatch::ObservedUsage {
                            prompt_cache_read_tokens: Some(cached as usize),
                            ..Default::default()
                        },
                    );
                }
                freeze_terminal(
                    self.observer.as_ref(),
                    &mut pending,
                    status,
                    cause,
                    record.cancel_reason,
                    SimInstant::from_nanos(relative),
                )
            }
            AttemptSettlement::Client(outcome) => freeze_client_outcome(
                self.observer.as_ref(),
                &mut pending,
                outcome,
                record.cancel_reason,
                SimInstant::from_nanos(relative),
            ),
        };
        let observations = match frozen {
            Ok(facts) => facts,
            Err(TerminalFreezeError::ControlMismatch { expected, actual }) => {
                return Err(ContractViolation::ControlPolicyDisagreement {
                    id,
                    typed: expected,
                    policy: actual,
                }
                .into());
            }
            Err(TerminalFreezeError::Report(error)) => {
                return Err(EmbedError::Execution(Box::new(error)));
            }
            Err(TerminalFreezeError::InvalidTerminal { status, cause }) => {
                return Err(ContractViolation::InvalidTerminal { id, status, cause }.into());
            }
        };
        let settlement = pending
            .settlement
            .ok_or(ContractViolation::AfterTerminal(id))?;
        let control = pending
            .control
            .ok_or(ContractViolation::AfterTerminal(id))?;
        let is_canceled = match authority {
            AttemptSettlement::Engine { status, echo, .. } => {
                record.terminal = Some((status, at));
                record.echo = Some(echo);
                status == TerminalStatus::Canceled
            }
            AttemptSettlement::Client(outcome) => {
                record.client_terminal = Some((outcome, at));
                outcome == ClientOutcome::Canceled
            }
        };
        record.normalized_terminal = Some(settlement.terminal);
        if record.collect_adaptive {
            // Preserve hosted window membership at logical handoff. Only the
            // scalar projection's explicit latency anchor changes to actual start.
            record.adaptive_sample = Some((
                record.lifecycle.ready_at.as_nanos(),
                observations.as_ref().and_then(|observed| {
                    crate::adaptive::RequestSample::from_request_scalars(
                        start.as_nanos(),
                        self.origin,
                        observed,
                    )
                }),
            ));
        }
        let superseded = record.canceled && !is_canceled;
        if let Some(waiter) = record.waiter.take() {
            let _ = waiter.send(MeasuredOutcome {
                uuid, settlement, observations, control,
                result: Ok(aiperf_core::request_execution::dispatch::DispatchResult {
                    grpc_commit: None, provider_origin: None,
                    outcome: aiperf_core::model::exchange::measure::TurnDispatchOutcome {
                        completion_error: aiperf_core::model::exchange::measure::CompletionError::from_error_presence(pending.error_details.is_some()),
                        start_ns: start.as_nanos(), end_ns: at.as_nanos(),
                        last_content_ns: record.last_token.map(SimInstant::as_nanos), terminal: settlement.terminal,
                        response_text: String::new(), model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
                            output_token_ids: Some(record.tokens.clone()), context_overflow: control.context_overflow, ..Default::default()
                        }, chat_capture: None, prompt_tokens: None, completion_tokens: None, http: Default::default(),
                    },
                }),
            });
        }
        if superseded {
            state.superseded_cancels += 1;
        }
        state.pending_reports += 1;
        self.report_wakeup.notify_waiters();
        self.token_wakeup.notify_waiters();
        let observer = self.observer.clone();
        let shared = self.state.clone();
        let report_wakeup = self.report_wakeup.clone();
        let completed = self.completed.clone();
        local.spawn_local(async move {
            let ready = complete_request_report(observer.as_ref(), &mut pending).await;
            let mut state = shared.borrow_mut();
            state.pending_reports -= 1;
            completed.set(completed.get() + 1);
            report_wakeup.notify_waiters();
            match ready {
                Ok(ready) => {
                    if let Some(ingest) = ready.ingest {
                        match serde_json::to_value(ingest).map_err(serialization_failure) {
                            Ok(row) => {
                                if let Some(record) = state.records.get_mut(&id) {
                                    record.native_row = Some(row);
                                }
                            }
                            Err(error) => {
                                state.report_error.get_or_insert(error);
                            }
                        }
                    }
                }
                Err(error) => {
                    state
                        .report_error
                        .get_or_insert(ReportFailure::Completion(error));
                }
            }
        });
        Ok(())
    }
}

/// Refuse client or engine work that a cancel or halt already ruled out.
/// Only an older engine observation or completion can supersede cancellation;
/// introducing a new client boundary afterwards would resurrect custody.
/// Cancellation acknowledgements follow their decision, and a halt requires
/// all remaining acknowledgements at the halt instant.
fn refuse_past_cancellation(
    observation: &Observation,
    canceled_at: Option<SimInstant>,
    halted_at: Option<SimInstant>,
) -> Result<(), ContractViolation> {
    let (id, at, kind, is_canceled) = match observation {
        Observation::TransportStarted { id, at } => (*id, *at, "transport start", false),
        Observation::RequestSent { id, at } => (*id, *at, "request sent", false),
        Observation::EngineArrived { id, at } => (*id, *at, "engine arrival", false),
        Observation::WithdrawnBeforeDispatch { id, at } => {
            (*id, *at, "pre-dispatch withdrawal", true)
        }
        Observation::TerminalBeforeEngine { id, at, outcome } => (
            *id,
            *at,
            "client-only terminal",
            *outcome == ClientOutcome::Canceled,
        ),
        Observation::Admitted { id, at, .. } => (*id, *at, "engine admission", false),
        Observation::Token { id, at, .. } => (*id, *at, "token", false),
        Observation::Terminal { id, at, status, .. } => {
            (*id, *at, "terminal", *status == TerminalStatus::Canceled)
        }
        Observation::EngineMetrics { .. } => return Ok(()),
    };
    let is_new_boundary = matches!(
        observation,
        Observation::TransportStarted { .. }
            | Observation::RequestSent { .. }
            | Observation::EngineArrived { .. }
    );
    // A halt ends every obligation at `halted_at`: nothing may be stamped
    // after it, and a cancellation acknowledgment may not be stamped before
    // the decision it acknowledges.
    if let Some(halted_at) = halted_at
        && (at > halted_at || (is_canceled && at < halted_at))
    {
        return Err(ContractViolation::PastCancellation {
            id,
            at,
            canceled_at: halted_at,
            kind,
        });
    }
    // A cancel decided at `canceled_at` is acknowledged by a `Canceled`
    // terminal stamped at or after it. A non-`Canceled` terminal at or after
    // the cancel is engine work past the cancel; a `Canceled` stamped before
    // it acknowledges a decision that had not been made yet.
    if let Some(canceled_at) = canceled_at
        && ((at >= canceled_at) != is_canceled || is_new_boundary)
    {
        return Err(ContractViolation::PastCancellation {
            id,
            at,
            canceled_at,
            kind,
        });
    }
    Ok(())
}

/// The control-policy classification a scheduled run applies to engine
/// terminals. The typed engine cause remains authority; this text policy exists
/// only so a mismatch is detected and refused.
pub fn scheduled_control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy
{
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: std::sync::Arc::from(["maximum context length".to_owned()]),
        classify_context_overflow: crate::agentx::scenario::is_context_overflow_response,
    }
}

/// The measurement metadata one scheduled turn registers before dispatch.
///
/// The hosted report exports the observer's record as it stands, so this
/// mirrors the native capture mapping: every authored measurement fact the
/// native path preserves (identity, lineage, prewarm suppression, the authored
/// output-length flag and the fixed-schedule send offset) must be carried here,
/// and a fact the workload never authored must stay absent rather than fall
/// back to the record defaults.
fn scheduled_turn_metadata(
    turn: &aiperf_core::dispatch::turn::TurnToSend,
    scheduled_phase: &ScheduledRecordPhase,
    issued_ns: i64,
    emitted_input_length: usize,
) -> aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
    let schedule_offset_ns = turn
        .timestamp_ms
        .and_then(crate::scheduling::scheduled::schedule_timestamp_ns)
        .map(|scheduled_ns| issued_ns.saturating_sub(scheduled_ns));
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
        use_server_token_count: Some(false),
        // The source-owned issue scope supplies eligibility explicitly. Never
        // let this type's credit-enabled default fabricate fixed-schedule credit.
        has_credit_timestamp: false,
        // The hosted report exports the observer's record as is, so the
        // request carries the phase columns the live capture stamps.
        phase: scheduled_phase.phase,
        phase_identity: Some(scheduled_phase.identity.as_ref().clone()),
        turn_index: u32::try_from(turn.turn_index).unwrap_or(u32::MAX),
        // The dataset count precedes rendering and can be absent or differ
        // from the exact token-native prompt the hosted engine receives.
        client_input_tokens: Some(Some(emitted_input_length as u64)),
        conversation_id: Some(turn.conversation_id.clone()),
        audio_duration_s: turn.audio_duration_seconds,
        is_prewarm: turn.generate == Some(false),
        requested_output_tokens_authored: turn.max_output_tokens_authored,
        schedule_offset_ns,
        source_kind: turn.source_kind.clone(),
        replay_source: turn.replay_source.clone(),
        agent_depth: turn.agent_depth,
        parent_correlation_id: turn.parent_correlation_id.clone(),
        root_correlation_id: turn.root_correlation_id.clone(),
        cache_bust_marker: turn.cache_bust_marker.clone(),
        cache_bust_target: turn.cache_bust_target.clone(),
        outside_slice: turn.outside_slice,
        slice_lane: turn.slice_lane,
        asked_for_one_token: turn.asks_for_one_token(),
        ..aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default()
    }
}

pub struct CancelOnDrop {
    pub state: Rc<RefCell<State>>,
    pub clock: Rc<SimClock>,
    pub id: RequestId,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.state.borrow_mut().cancel(
            self.id,
            crate::hosted::binding::CancelReason::Workload,
            SimInstant::from_nanos(self.clock.now_ns()),
            None,
        );
    }
}

impl AdaptiveTerminalRecordSource for EmbedExecutor {
    fn on_adaptive_issue(&self, _credit: &aiperf_core::model::exchange::credit::IssuedCredit) {
        // Issue-time selection is unnecessary: the sample is taken from the
        // original terminal observation and consumed once by the processor.
    }

    fn take_terminal_sample(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        _outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) -> Option<(i64, Option<crate::adaptive::RequestSample>)> {
        self.take_adaptive_sample(credit.turn_uuid)
    }
}

// Prepared token-native submissions are staged before dispatch; execution never
// reconstructs or tokenizes a prompt from an HTTP body.
impl EmbedExecutor {
    pub fn stage(&self, request: SubmitRequest) -> Result<(), EmbedError> {
        let id = request.id;
        let mut staged = self.staged.borrow_mut();
        if staged.contains_key(&id) || self.state.borrow().records.contains_key(&id) {
            return Err(EmbedError::Execution(Box::new(
                LocalRequestFailure::DuplicatePreparedRequest(id),
            )));
        }
        staged.insert(id, request);
        Ok(())
    }

    /// Record the scheduled composition's phase diagnostics for the report.
    pub fn set_summary(&self, summary: crate::hosted::SimulationSummary) {
        self.state.borrow_mut().summary = Some(summary);
    }

    /// Wait until every accepted terminal report has parked, then verify its
    /// completion. Report tasks run in the reactor's report LocalSet, so a
    /// same-instant wake is the only correct wait; spinning would starve the
    /// clock watchdog.
    pub async fn wait_for_reports(&self) -> Result<(), EmbedError> {
        loop {
            let notified = self.report_wakeup.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.state.borrow().pending_reports == 0 {
                break;
            }
            notified.await;
        }
        let state = self.state.borrow();
        if let Some(error) = state.failure() {
            return Err(error);
        }
        Ok(())
    }

    /// Phase finalization retains handed-off client custody even if scheduler
    /// cancellation dropped the dispatch future. Engine terminals, client-only
    /// outcomes and acknowledged withdrawals all legitimately settle that custody.
    pub async fn wait_for_terminals(
        &self,
        issued: &std::collections::BTreeSet<RequestId>,
    ) -> Result<(), EmbedError> {
        let submitted: Vec<_> = {
            let state = self.state.borrow();
            issued
                .iter()
                .copied()
                .filter(|id| {
                    state
                        .records
                        .get(id)
                        .is_some_and(|record| record.crossed_seam)
                })
                .collect()
        };
        loop {
            let notified = self.report_wakeup.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self.state.borrow();
                if let Some(error) = state.failure() {
                    return Err(error);
                }
                if submitted.iter().all(|id| state.records[id].is_settled()) {
                    return Ok(());
                }
            }
            notified.await;
        }
    }

    /// Execute one scheduled turn and report actual transport/first-token
    /// feedback before its return. `None` is a no-transport withdrawal.
    pub async fn execute_scheduled_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        on_first_token: &dyn Fn(i64),
        on_transport_start: Option<&dyn Fn(i64)>,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<Option<MeasuredOutcome>> {
        let id = RequestId::from_uuid_bytes(*turn.uuid.as_bytes());
        let model = turn.effective_model.clone().ok_or_else(|| {
            anyhow::anyhow!("scheduled turn {id:?} has no effective model identity")
        })?;
        let (prompt, hints) = if let Some(prepared) = self.prompts.borrow().as_ref() {
            let payload = prepared.get(&turn.conversation_id, turn.turn_index)?;
            prepared.inventory.validate(&payload.hints)?;
            let materialized_body = turn
                .request_body
                .as_ref()
                .filter(|_| payload.prefer_materialized_body)
                .map(|body| body.to_wire())
                .transpose()?;
            (
                prepared.emitted_prompt(
                    (&turn.conversation_id, turn.turn_index),
                    materialized_body.as_deref(),
                    turn.cache_bust_marker.as_deref(),
                    turn.credit_phase,
                    &mut self.marked_prompts.borrow_mut(),
                )?,
                payload.hints.clone(),
            )
        } else {
            // Internal scripted sources have no authored corpus. Never claim
            // their length-only fixture tokens establish cross-request identity.
            let ids: std::sync::Arc<[u32]> = match &turn.raw_token_ids {
                Some(stored) => std::sync::Arc::from(stored.resolve()?.to_vec()),
                None => std::sync::Arc::from(vec![0_u32; turn.input_length]),
            };
            (
                crate::hosted::PromptProgram {
                    ids,
                    provenance: crate::hosted::PromptProvenance::length_only(
                        crate::hosted::PromptSource::Synthesized {
                            scheme: "embed-scripted-length".into(),
                        },
                    ),
                },
                crate::hosted::RequestHints::default(),
            )
        };
        let input_length = prompt.ids.len();
        let max_output_tokens = u32::try_from(turn.max_output_tokens)
            .map_err(|_| anyhow::anyhow!("scheduled turn {id:?} output length overflow"))?;
        let issued_ns = self.clock.now_ns();
        // The scheduler's phase-local arrival observer captured membership at
        // issue time. A later phase starting before this future is polled must
        // not relabel this request or enable adaptive retention for it. A loop
        // request sent for load (`outside_slice`) is exported but never
        // measured, whatever its phase. The same issue-time scope names the
        // phase whose columns the record exports.
        let (in_results, metadata, source_issued_ns) = {
            let mut state = self.state.borrow_mut();
            let scope =
                state
                    .issued_scopes
                    .get_mut(&id)
                    .ok_or(ContractViolation::EchoMismatch {
                        id,
                        field: "missing scheduled issue scope",
                    })?;
            let scheduled_phase =
                scope
                    .scheduled_phase
                    .clone()
                    .ok_or(ContractViolation::EchoMismatch {
                        id,
                        field: "missing scheduled issue phase",
                    })?;
            let mut metadata =
                scheduled_turn_metadata(&turn, &scheduled_phase, issued_ns, input_length);
            metadata.has_credit_timestamp = scope.has_credit_timestamp;
            scope.authored_schedule_ns = turn
                .timestamp_ms
                .and_then(crate::scheduling::scheduled::schedule_timestamp_ns);
            if let (Some(timestamp_ms), Some(clock)) =
                (turn.timestamp_ms, &scheduled_phase.schedule_clock)
            {
                scope.authored_schedule_at_ns = clock.map_timestamp(timestamp_ms)?;
            }
            // A prewarm retains its authored budget and ledger obligation, but
            // never contributes result credit, like native metric ingestion.
            scope.in_results &= !turn.outside_slice && !metadata.is_prewarm;
            (scope.in_results, metadata, scope.issued_ns)
        };
        let session_position = u32::try_from(turn.turn_index)
            .map_err(|_| anyhow::anyhow!("scheduled turn {id:?} turn index overflow"))?;
        let request = SubmitRequest {
            id,
            ready_at: SimInstant::from_nanos(issued_ns),
            model: crate::hosted::ModelKey::new(model),
            prompt,
            max_output_tokens,
            output_plan: None,
            media: std::sync::Arc::from([]),
            session: Some(crate::hosted::SessionRef {
                key: crate::hosted::SessionKey::new(turn.x_correlation_id.clone()),
                position: session_position,
            }),
            cache_salt: turn.cache_bust_marker.as_deref().map(std::sync::Arc::from),
            hints,
            is_prewarm: metadata.is_prewarm,
        };
        let context = MeasuredContext {
            credit_phase: turn.credit_phase,
            arrival_ns: source_issued_ns,
            input_length,
            requested_output_length: turn.max_output_tokens,
            metadata,
            report: aiperf_core::request_execution::dispatch::ReportDemand {
                ingest: aiperf_core::request_execution::dispatch::IngestDemand::Consume,
                // The simulated engine produces no wire exchange; demanding one
                // would fail report completion with MissingRequestedExchange.
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: scheduled_control_policy(),
        };
        self.execute_with_feedback(
            request,
            context,
            in_results,
            DispatchFeedback {
                on_first_token,
                on_transport_start,
            },
            cancellation,
            turn.cancel_after_ns.map(|delay_ns| PostSendCancellation {
                delay_ns,
                reason: crate::hosted::binding::CancelReason::Configured,
            }),
        )
        .await
        .map_err(Into::into)
    }

    /// Consume the adaptive operation sample for one terminal, once.
    pub fn take_adaptive_sample(
        &self,
        uuid: Uuid,
    ) -> Option<(i64, Option<crate::adaptive::RequestSample>)> {
        self.state
            .borrow_mut()
            .records
            .get_mut(&RequestId::from_uuid_bytes(*uuid.as_bytes()))
            .and_then(|record| record.adaptive_sample.take())
    }

    /// Execute a staged native request with the source-selected authority for
    /// its send-anchored deadline. Graph planned aborts are workload decisions;
    /// ordinary request-executor callers use configured cancellation.
    pub(super) async fn execute_native(
        &self,
        turn: aiperf_core::request_execution::dispatch::PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
        cancel_reason: crate::hosted::binding::CancelReason,
    ) -> anyhow::Result<MeasuredOutcome> {
        let id = RequestId::from_uuid_bytes(*turn.request.uuid.as_bytes());
        let cancel_after_ns = turn.request.cancel_after_ns;
        let request = self
            .staged
            .borrow_mut()
            .remove(&id)
            .ok_or(ContractViolation::UnknownRequest(id))?;
        if request.model.as_str() != turn.model
            || request.prompt.ids.len() != turn.request.input_length
            || request.max_output_tokens as usize != turn.request.max_output_tokens
        {
            return Err(ContractViolation::EchoMismatch {
                id,
                field: "prepared turn",
            }
            .into());
        }
        self.execute_with_feedback(
            request,
            context,
            true,
            DispatchFeedback {
                on_first_token,
                on_transport_start: None,
            },
            cancellation,
            cancel_after_ns.map(|delay_ns| PostSendCancellation {
                delay_ns,
                reason: cancel_reason,
            }),
        )
        .await?
        .ok_or_else(|| EmbedError::Execution(Box::new(LocalRequestFailure::Withdrawn(id))).into())
    }

    /// Wait for actual body completion before creating a clock deadline. Early
    /// settlement simply drops this future; no send or transport start is inferred.
    async fn wait_for_sent_deadline(
        &self,
        id: RequestId,
        cancellation: PostSendCancellation,
    ) -> Result<crate::hosted::binding::CancelReason, EmbedError> {
        loop {
            let changed = self.token_wakeup.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let sent = self
                .state
                .borrow()
                .records
                .get(&id)
                .filter(|record| !record.is_settled())
                .and_then(|record| record.lifecycle.request_sent_at);
            if let Some(sent) = sent {
                let deadline = sent.as_nanos().checked_add(cancellation.delay_ns).ok_or(
                    ContractViolation::Lifecycle {
                        id,
                        rule: "post-send cancellation deadline overflow",
                    },
                )?;
                self.clock.clone().sleep_until(deadline).await;
                return Ok(cancellation.reason);
            }
            changed.await;
        }
    }

    fn deliver_feedback(
        &self,
        id: RequestId,
        feedback: &DispatchFeedback<'_>,
        reported_first: &mut bool,
    ) {
        if let Some(on_start) = feedback.on_transport_start {
            let start = {
                let mut state = self.state.borrow_mut();
                state.records.get_mut(&id).and_then(|record| {
                    if record.lifecycle.start_feedback_delivered {
                        return None;
                    }
                    let start = record.lifecycle.transport_started_at?;
                    record.lifecycle.start_feedback_delivered = true;
                    Some(start)
                })
            };
            // Callback re-entry may inspect state or release a child. Never
            // retain a state borrow while calling a workload-owned closure.
            if let Some(start) = start {
                on_start(start.as_nanos());
            }
        }
        if !*reported_first && let Some(ttft) = self.first_token_ttft_ns(id) {
            *reported_first = true;
            (feedback.on_first_token)(ttft);
        }
    }

    async fn execute_with_feedback(
        &self,
        request: SubmitRequest,
        context: MeasuredContext,
        in_results: bool,
        feedback: DispatchFeedback<'_>,
        cancellation: tokio_util::sync::CancellationToken,
        post_send_cancellation: Option<PostSendCancellation>,
    ) -> Result<Option<MeasuredOutcome>, EmbedError> {
        let id = request.id;
        if post_send_cancellation.is_some_and(|cancellation| cancellation.delay_ns < 0) {
            return Err(ContractViolation::Lifecycle {
                id,
                rule: "negative configured cancellation delay",
            }
            .into());
        }
        let mut timer = post_send_cancellation
            .map(|cancellation| Box::pin(self.wait_for_sent_deadline(id, cancellation)));
        let execution = self.execute_request_classified(request, context, in_results);
        tokio::pin!(execution);
        let mut reported_first = false;
        let mut canceled = false;
        loop {
            let changed = self.token_wakeup.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            self.deliver_feedback(id, &feedback, &mut reported_first);
            tokio::select! {
                biased;
                result = &mut execution => {
                    // Start always precedes first-token feedback, which precedes
                    // return even when token and terminal share a feedback batch.
                    self.deliver_feedback(id, &feedback, &mut reported_first);
                    return result;
                }
                () = cancellation.cancelled(), if !canceled => {
                    canceled = true;
                    timer.take();
                    let now = SimInstant::from_nanos(self.clock.now_ns());
                    self.state.borrow_mut().cancel(id, crate::hosted::binding::CancelReason::Workload, now, Some(now));
                }
                result = async {
                    match timer.as_mut() {
                        Some(timer) => timer.await,
                        None => std::future::pending().await,
                    }
                }, if !canceled => {
                    let reason = result?;
                    canceled = true;
                    timer.take();
                    let now = SimInstant::from_nanos(self.clock.now_ns());
                    self.state.borrow_mut().cancel(id, reason, now, Some(now));
                }
                () = &mut changed => {}
            }
        }
    }
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::request_execution::dispatch::RequestExecutor for EmbedExecutor {
    fn set_run_origin(&self, start_ns: i64) -> anyhow::Result<()> {
        anyhow::ensure!(
            start_ns == self.origin,
            "request origin differs from start(now)"
        );
        Ok(())
    }
    fn inference_dimensions(
        &self,
        _turn: &aiperf_core::dispatch::turn::TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }
    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.state
            .borrow()
            .records
            .get(&RequestId::from_uuid_bytes(*uuid.as_bytes()))
            .is_some_and(Record::is_settled)
    }
    async fn execute_measured(
        &self,
        turn: aiperf_core::request_execution::dispatch::PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<MeasuredOutcome> {
        self.execute_native(
            turn,
            context,
            on_first_token,
            tokio_util::sync::CancellationToken::new(),
            crate::hosted::binding::CancelReason::Configured,
        )
        .await
    }
    async fn execute_turn_measured_cancellable(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<MeasuredOutcome> {
        self.execute_native(
            aiperf_core::request_execution::dispatch::PreparedTurn::from_turn(turn, model),
            context,
            on_first_token,
            cancellation,
            crate::hosted::binding::CancelReason::Configured,
        )
        .await
    }
    async fn execute_measured_cancellable(
        &self,
        turn: aiperf_core::request_execution::dispatch::PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<MeasuredOutcome> {
        self.execute_native(
            turn,
            context,
            on_first_token,
            cancellation,
            crate::hosted::binding::CancelReason::Configured,
        )
        .await
    }
    async fn execute_measured_streaming_cancellable(
        &self,
        _turn: aiperf_core::request_execution::dispatch::PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
        _responses: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
        _cancellation: tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<MeasuredOutcome> {
        anyhow::bail!("token-native embedding does not provide text response streaming")
    }
    async fn finish_reports(&self) -> anyhow::Result<()> {
        let state = self.state.borrow();
        anyhow::ensure!(
            state.pending_reports == 0,
            "embedding reports have not parked"
        );
        if let Some(error) = state.failure() {
            return Err(error.into());
        }
        Ok(())
    }
    async fn seal_reports(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.state.borrow().live() == 0,
            "client request settlements are still outstanding"
        );
        self.finish_reports().await
    }
}

#[cfg(test)]
mod report_failure_tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn serialization_retains_structured_cause_but_not_secret_message() {
        let error =
            serde_json::to_value(BTreeMap::from([(vec![1_u8, 2], "secret-prompt")])).unwrap_err();
        let cause = serialization_failure(error);
        let diagnostic = cause.to_string();
        // serde_json classifies an invalid object key as Syntax, not Data.
        assert!(
            diagnostic.contains("native row serialization: syntax"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("line 0 column 0"));
        assert!(diagnostic.contains("message redacted"));
        assert!(!format!("{cause:?} {cause}").contains("secret"));
        let state = State {
            report_error: Some(cause),
            ..Default::default()
        };
        let error = state.failure().unwrap();
        assert!(matches!(error, EmbedError::Execution(_)));
        assert_eq!(error.source().unwrap().to_string(), diagnostic);

        let error = serde_json::from_str::<u32>("\"secret-prompt\"").unwrap_err();
        let line = error.line();
        let column = error.column();
        let cause = serialization_failure(error);
        let diagnostic = format!("{cause:?} {cause}");
        assert!(diagnostic.contains("native row serialization: data"));
        assert!(diagnostic.contains(&format!("line {line} column {column}")));
        assert!(!diagnostic.contains("secret"));

        let error = serde_json::Error::io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "secret-prompt /private/path sk-secret",
        ));
        let cause = serialization_failure(error);
        let diagnostic = format!("{cause:?} {cause}");
        assert!(diagnostic.contains("I/O"));
        assert!(diagnostic.contains("PermissionDenied"));
        assert!(!diagnostic.contains("secret"));
        assert!(!diagnostic.contains("/private/path"));
    }

    #[test]
    fn completion_retains_distinct_typed_cause_and_nested_source() {
        use aiperf_core::request_execution::{
            dispatch::RequestReportError, token_accounting::TokenCountProcessingError,
        };
        for cause in [
            RequestReportError::MissingRequestedExchange,
            RequestReportError::InvalidLifecycle,
            RequestReportError::TokenCounts(TokenCountProcessingError::PoolUnavailable),
        ] {
            let failure = ReportFailure::Completion(cause.clone());
            let source = failure.source().unwrap();
            assert_eq!(source.to_string(), cause.to_string());
            assert!(source.downcast_ref::<RequestReportError>().is_some());
            if matches!(cause, RequestReportError::TokenCounts(_)) {
                assert!(
                    source
                        .source()
                        .unwrap()
                        .to_string()
                        .contains("pool is unavailable")
                );
            }
        }
    }
}

/// The scheduled handoff must carry the measurement facts the native capture
/// mapping carries, and must not invent the ones a workload never authored.
#[cfg(test)]
mod scheduled_metadata_tests {
    use super::*;
    use aiperf_core::model::exchange::credit::{
        CreditPhase, PreparedEndpointReference, TurnEndpoint,
    };
    use aiperf_core::model::exchange::endpoint_models::EndpointKey;
    use aiperf_core::model::exchange::headers::HeaderList;
    use aiperf_core::model::exchange::transport::ResponseCapture;
    use aiperf_core::model::metrics::Phase;
    use aiperf_core::registry::registry_id::RegistryId;
    use uuid::Uuid;

    fn turn(max_output_tokens: usize) -> aiperf_core::dispatch::turn::TurnToSend {
        crate::multiturn::authored_turn(
            crate::multiturn::AuthoredTurnStamp {
                session_id: "conversation".to_string(),
                correlation_id: "correlation".to_string(),
                turn_index: 3,
                planned_turns: 4,
                is_owner_managed: false,
            },
            crate::multiturn::AuthoredTurn {
                endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
                    key: EndpointKey::from_index(0),
                    endpoint_id: RegistryId::new("chat").expect("chat endpoint id"),
                }),
                request_body: None,
                request_headers: HeaderList::new(),
                effective_model: Some("model".into()),
                input_length: 4,
                max_output_tokens,
                is_streaming: false,
                response_capture: ResponseCapture::Auto,
            },
            CreditPhase::Profiling,
            Uuid::from_u128(7),
        )
    }

    fn phase() -> ScheduledRecordPhase {
        ScheduledRecordPhase {
            phase: Phase::Profiling,
            schedule_clock: None,
            identity: Rc::new(aiperf_core::model::metrics::ingest::RecordPhaseIdentity {
                phase_index: Some(0),
                phase_name: Some("profiling".to_string()),
                phase_kind: Some("profiling".into()),
                profiling_index: Some(0),
            }),
        }
    }

    #[test]
    fn a_generate_false_turn_is_marked_prewarm_and_keeps_its_measurement_facts() {
        let mut turn = turn(2);
        turn.generate = Some(false);
        turn.audio_duration_seconds = Some(1.5);
        turn.source_kind = Some("weka".into());
        turn.agent_depth = 2;
        turn.parent_correlation_id = Some("parent".into());
        turn.root_correlation_id = Some("root".into());
        turn.cache_bust_marker = Some("marker".into());
        turn.cache_bust_target = Some("session".into());
        turn.timestamp_ms = Some(10.0);
        let metadata = scheduled_turn_metadata(&turn, &phase(), 12_000_000, 4);
        assert!(
            metadata.is_prewarm,
            "an authored generate: false is a prewarm"
        );
        assert_eq!(
            metadata.turn_index, 3,
            "the continuation's turn index survives"
        );
        assert_eq!(metadata.client_input_tokens, Some(Some(4)));
        assert_eq!(metadata.conversation_id.as_deref(), Some("conversation"));
        assert_eq!(
            metadata.correlation_id, None,
            "native uses the UUID fallback"
        );
        assert_eq!(metadata.audio_duration_s, Some(1.5));
        assert!(metadata.requested_output_tokens_authored);
        assert_eq!(
            metadata.schedule_offset_ns,
            Some(2_000_000),
            "the fixed-schedule send offset is the issued time minus the authored one"
        );
        assert_eq!(metadata.source_kind.as_deref(), Some("weka"));
        assert_eq!(metadata.agent_depth, 2);
        assert_eq!(metadata.parent_correlation_id.as_deref(), Some("parent"));
        assert_eq!(metadata.root_correlation_id.as_deref(), Some("root"));
        assert_eq!(metadata.cache_bust_marker.as_deref(), Some("marker"));
        assert_eq!(metadata.cache_bust_target.as_deref(), Some("session"));
        assert_eq!(metadata.phase, Phase::Profiling);
        assert_eq!(
            metadata
                .phase_identity
                .as_ref()
                .and_then(|identity| identity.phase_index),
            Some(0)
        );
    }

    #[test]
    fn emitted_input_count_overrides_absent_or_pre_render_dataset_accounting() {
        let mut turn = turn(2);
        for authored in [None, Some(0), Some(4)] {
            turn.input_tokens = authored;
            let metadata = scheduled_turn_metadata(&turn, &phase(), 0, 9);
            assert_eq!(metadata.client_input_tokens, Some(Some(9)));
        }
    }

    #[test]
    fn a_generating_turn_is_not_a_prewarm() {
        let mut turn = turn(2);
        turn.generate = Some(true);
        assert!(!scheduled_turn_metadata(&turn, &phase(), 0, 4).is_prewarm);
        turn.generate = None;
        assert!(!scheduled_turn_metadata(&turn, &phase(), 0, 4).is_prewarm);
    }

    #[test]
    fn an_unauthored_output_length_stays_unauthored() {
        // Zero is the accounting plane's "no authored cap"; the internal
        // sizing default must never be reported as an authored OSL target.
        let metadata = scheduled_turn_metadata(&turn(0), &phase(), 0, 4);
        assert!(!metadata.requested_output_tokens_authored);
        assert_eq!(metadata.schedule_offset_ns, None);
    }
}
