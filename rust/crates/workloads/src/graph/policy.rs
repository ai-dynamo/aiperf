// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trait-injected graph admission, ancillary timing, and failure policy.
//!
//! Resilient mode treats an
//! errored child as completed for join accounting; fail-fast aborts the trace
//! and tells the phase to stop admitting unrelated roots. Here those choices
//! are independent traits around the one [`crate::graph::executor::TraceExecutor`]
//! dispatch path—never a second scheduler.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fmt::{self, Display};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::adaptive::{SlotGuard, SlotPool};
use crate::timing::{CancellationPolicy, Phase, SharedRunState, StopChecker};
use async_trait::async_trait;

use crate::graph::errors::{StalledNode, TraceError};
use crate::graph::execution::TraceCompletion;
use crate::graph::sink::{GraphDispatchOptions, GraphNodeIssueObservation, GraphReplyStatus};

/// Immutable context supplied before one node enters backend admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDispatchInfo {
    /// Trace identifier shared from the per-trace context; node issue events
    /// clone the `Arc` instead of reallocating the id per node.
    pub trace_id: Arc<str>,
    /// Graph node identifier.
    pub node_id: String,
    /// Authored output-token limit.
    pub max_tokens: Option<usize>,
    /// Whether this node is gated on a declared input rather than being a bare
    /// trace-root turn — normally another node's output, though inputs may also
    /// be satisfied from the trace's `initial_state`. Stop conditions filtered by
    /// [`crate::timing::StopCondition::applies_to_dag_children`] gate only these.
    pub is_dag_child: bool,
}

/// A permit held from node admission through terminal completion.
pub trait NodeDispatchPermit {
    /// Directives consumed by supporting sinks.
    fn options(&self) -> GraphDispatchOptions {
        GraphDispatchOptions::default()
    }

    /// First output token was observed. Prefill permits normally release here.
    fn on_first_token(&self) {}

    /// Dispatch reached a terminal classification. Implementations must provide
    /// first-token fallback release when no first token was observed.
    fn on_terminal(&self, _status: GraphReplyStatus) {}
}

/// Object-safe node admission and ancillary-policy seam.
#[async_trait(?Send)]
pub trait NodeDispatchPolicy {
    /// Acquire policy resources and derive per-request directives.
    async fn admit(
        &self,
        info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError>;

    /// Wait until the phase request cap forbids further scheduling. Policies
    /// without a phase cap never resolve; trace-local warmup quotas are separate.
    async fn await_request_budget_spent(&self) {
        std::future::pending().await
    }

    /// Refuse unscheduled work at a spent phase cap and retain its truncation
    /// accounting, exactly as admission would. Timing warmup remains exempt.
    fn truncate_if_budget_spent(&self, _trace_id: &str) -> bool {
        false
    }

    /// A cutoff truncated `trace_id` and found these parked nodes already
    /// deadlocked. Policies that keep the truncation record note them there.
    fn note_stalled_at_cutoff(&self, _trace_id: &str, _stalled: &[StalledNode]) {}
}

/// Policy that adds no admission or timing behavior.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopNodeDispatchPolicy;

struct NoopNodeDispatchPermit;

impl NodeDispatchPermit for NoopNodeDispatchPermit {}

#[async_trait(?Send)]
impl NodeDispatchPolicy for NoopNodeDispatchPolicy {
    async fn admit(
        &self,
        _info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        Ok(Box::new(NoopNodeDispatchPermit))
    }
}

/// Trace-local turn allowance for quota-driven warmup.
///
/// Refused turns remain unexecuted in the retained graph and resume in profiling.
pub struct RequestLimitNodePolicy {
    budget: GraphRequestBudget,
}

impl RequestLimitNodePolicy {
    /// Create an allowance shared by all nodes of one static trace.
    pub fn new(limit: u64) -> Self {
        Self {
            budget: GraphRequestBudget::new(limit),
        }
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for RequestLimitNodePolicy {
    async fn admit(
        &self,
        _info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        if !self.budget.try_issue() {
            return Err(GraphPolicyError::StoppedByCondition);
        }
        Ok(Box::new(NoopNodeDispatchPermit))
    }
}

/// Prefill admission over the shared dynamic [`SlotPool`].
///
/// The pool is intentionally exposed so the existing ramp and adaptive
/// actuators mutate the same live capacity consumed by graph nodes.
pub struct PrefillSlotNodePolicy {
    pool: Rc<SlotPool>,
}

impl PrefillSlotNodePolicy {
    /// Bind node prefill admission to a live slot pool.
    pub fn new(pool: Rc<SlotPool>) -> Self {
        Self { pool }
    }
}

struct PrefillSlotPermit {
    guard: RefCell<Option<SlotGuard>>,
}

impl NodeDispatchPermit for PrefillSlotPermit {
    fn on_first_token(&self) {
        self.guard.borrow_mut().take();
    }

    fn on_terminal(&self, _status: GraphReplyStatus) {
        self.guard.borrow_mut().take();
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for PrefillSlotNodePolicy {
    async fn admit(
        &self,
        _info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        Ok(Box::new(PrefillSlotPermit {
            guard: RefCell::new(Some(self.pool.acquire().await)),
        }))
    }
}

/// Cancellation decisions delegated to the shared timing policy.
pub struct CancellationNodePolicy {
    policy: RefCell<Box<dyn CancellationPolicy>>,
    phase: Cell<Phase>,
}

impl CancellationNodePolicy {
    /// Construct from one stateful cancellation policy and current phase.
    pub fn new(policy: Box<dyn CancellationPolicy>, phase: Phase) -> Self {
        Self {
            policy: RefCell::new(policy),
            phase: Cell::new(phase),
        }
    }
}

struct CancellationPermit {
    delay_ns: Option<i64>,
}

impl NodeDispatchPermit for CancellationPermit {
    fn options(&self) -> GraphDispatchOptions {
        GraphDispatchOptions {
            cancel_after_ns: self.delay_ns,
            issue: None,
        }
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for CancellationNodePolicy {
    async fn admit(
        &self,
        _info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        Ok(Box::new(CancellationPermit {
            delay_ns: self
                .policy
                .borrow_mut()
                .next_cancel_delay_ns(self.phase.get()),
        }))
    }
}

/// Per-child-turn stop-condition admission for reactively dispatched DAG nodes.
///
/// The phase coordinator batches a whole trace's node budget when it admits the
/// root, so without this gate a duration or request-count bound reached
/// mid-trace still lets every remaining child of that trace dispatch. This
/// policy re-checks the DAG-applicable subset of the run's stop conditions at
/// every individual child dispatch, including at every hop of a multi-hop
/// chain, matching Python's `StopConditionChecker`.
///
/// The checker and atomic [`SharedRunState`] mirror are the coordinator's,
/// reached from the DAG worker OS thread; the clock is this worker's own.
pub struct StopConditionNodePolicy {
    stop_checker: Arc<StopChecker>,
    run_state: SharedRunState,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    truncations: DagChildTruncationLedger,
    request_budget: Option<GraphRequestBudget>,
    issue_observer: Option<Arc<dyn GraphNodeIssueObserver>>,
    issue_ordinal: Cell<u64>,
}

struct IssuedNodeDispatchPermit(GraphNodeIssueObservation);

impl NodeDispatchPermit for IssuedNodeDispatchPermit {
    fn options(&self) -> GraphDispatchOptions {
        GraphDispatchOptions {
            issue: Some(self.0),
            ..GraphDispatchOptions::default()
        }
    }
}

/// Observe one accepted wire node before it reaches the backend.
pub trait GraphNodeIssueObserver: Send + Sync {
    /// Queue the ordered issue fact for phase accounting.
    fn on_issue(
        &self,
        info: &NodeDispatchInfo,
        issue: GraphNodeIssueObservation,
    ) -> Result<(), GraphPolicyError>;
}

impl StopConditionNodePolicy {
    /// Gate DAG child dispatch on `stop_checker` evaluated against the live
    /// coordinator-written `run_state` mirror, noting each refusal in
    /// `truncations` for the phase coordinator.
    pub fn new(
        stop_checker: Arc<StopChecker>,
        run_state: SharedRunState,
        clock: Rc<dyn aiperf_core::clock::Clock>,
        truncations: DagChildTruncationLedger,
        request_budget: Option<GraphRequestBudget>,
        issue_observer: Option<Arc<dyn GraphNodeIssueObserver>>,
    ) -> Self {
        Self {
            stop_checker,
            run_state,
            clock,
            truncations,
            request_budget,
            issue_observer,
            issue_ordinal: Cell::new(0),
        }
    }
}

/// Phase-wide actual wire-request counter shared by graph workers.
///
/// Each graph node, including independent roots, claims exactly one request
/// slot before entering the backend. The phase coordinator receives a matching
/// ordered issue event; no static-node budget is spent at trace admission.
#[derive(Clone)]
pub struct GraphRequestBudget {
    inner: Arc<GraphRequestBudgetInner>,
}

/// Per-trace timing-warmup trace id suffix (`graph_input` builds
/// `<trace_id>::warmup`). Timing-warmup traces are excluded from measured
/// metrics, so they never claim request-budget slots and never trip the
/// coordinator's admission accounting.
pub fn is_timing_warmup_trace(trace_id: &str) -> bool {
    trace_id.ends_with("::warmup")
}

struct GraphRequestBudgetInner {
    limit: u64,
    issued: AtomicU64,
    exhausted: tokio::sync::Notify,
}

impl GraphRequestBudget {
    /// Create a phase-local wire-request cap.
    pub fn new(limit: u64) -> Self {
        Self {
            inner: Arc::new(GraphRequestBudgetInner {
                limit,
                issued: AtomicU64::new(0),
                exhausted: tokio::sync::Notify::new(),
            }),
        }
    }

    /// Authored maximum number of wire requests for this phase.
    pub fn limit(&self) -> u64 {
        self.inner.limit
    }

    /// Number of graph nodes already accepted for dispatch.
    pub fn issued(&self) -> u64 {
        self.inner.issued.load(Ordering::Acquire)
    }

    /// True once every authored request has been admitted.
    pub fn exhausted(&self) -> bool {
        self.issued() >= self.inner.limit
    }

    /// Atomically admit one node while the request budget has capacity.
    pub fn try_issue(&self) -> bool {
        let previous =
            self.inner
                .issued
                .try_update(Ordering::AcqRel, Ordering::Acquire, |issued| {
                    (issued < self.inner.limit).then_some(issued + 1)
                });
        if previous.is_ok_and(|issued| issued + 1 == self.inner.limit) {
            self.inner.exhausted.notify_waiters();
        }
        previous.is_ok()
    }

    async fn await_exhausted(&self) {
        loop {
            let notified = self.inner.exhausted.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.exhausted() {
                return;
            }
            notified.await;
        }
    }
}

/// Per-trace record of whether a stop condition refused any of a trace's DAG
/// child turns.
///
/// A refusal truncates the whole downstream subtree, so the phase coordinator
/// ends up with fewer node records than the batch it reserved when it admitted
/// the trace. That shortfall is expected here and must not be reported as a
/// trace that silently dropped records, so the refusing policy — which runs on
/// a worker OS thread — leaves a mark the coordinator reads at completion.
///
/// Refusals are rare (at most one per truncated trace), so the map's mutex is
/// never on a dispatch hot path.
#[derive(Clone, Default)]
pub struct DagChildTruncationLedger {
    truncated_trace_ids: Arc<parking_lot::Mutex<HashSet<String>>>,
    stalled_at_cutoff: Arc<parking_lot::Mutex<std::collections::HashMap<String, Vec<StalledNode>>>>,
}

impl DagChildTruncationLedger {
    /// Mark `trace_id` as truncated by a stop condition or the sending cutoff.
    ///
    /// A proactive cutoff truncation (the fixed-schedule sending deadline)
    /// bypasses the per-node stop checker, so the phase must record the same
    /// mark here; otherwise the trace ends `Ok` with a short node count and the
    /// phase reports it as an accounting failure.
    pub fn note(&self, trace_id: &str) {
        self.truncated_trace_ids.lock().insert(trace_id.to_owned());
    }

    /// Take this trace's truncation mark, clearing it. True if a graph node
    /// was refused by a stop condition or its wire-request cap.
    pub fn take(&self, trace_id: &str) -> bool {
        self.truncated_trace_ids.lock().remove(trace_id)
    }

    /// Record the parked nodes a cutoff found already deadlocked in `trace_id`
    /// (the exact criterion is `TraceExecutor::stalled_at_cutoff`). A valid
    /// cutoff stays a success; this only names what it found. An empty list is
    /// not recorded, so the entry is absent when nothing was stalled.
    pub fn note_stalled(&self, trace_id: &str, stalled: Vec<StalledNode>) {
        if !stalled.is_empty() {
            self.stalled_at_cutoff
                .lock()
                .insert(trace_id.to_owned(), stalled);
        }
    }

    /// Take this trace's stalled-at-cutoff nodes, clearing them. `None` when
    /// the trace had none.
    pub fn take_stalled(&self, trace_id: &str) -> Option<Vec<StalledNode>> {
        self.stalled_at_cutoff.lock().remove(trace_id)
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for StopConditionNodePolicy {
    fn note_stalled_at_cutoff(&self, trace_id: &str, stalled: &[StalledNode]) {
        self.truncations.note_stalled(trace_id, stalled.to_vec());
    }

    async fn await_request_budget_spent(&self) {
        match &self.request_budget {
            Some(budget) => budget.await_exhausted().await,
            None => std::future::pending().await,
        }
    }

    fn truncate_if_budget_spent(&self, trace_id: &str) -> bool {
        let stopped = !is_timing_warmup_trace(trace_id)
            && self
                .request_budget
                .as_ref()
                .is_some_and(GraphRequestBudget::exhausted);
        if stopped {
            self.truncations.note(trace_id);
        }
        stopped
    }

    async fn admit(
        &self,
        info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        if info.is_dag_child {
            let mut state = self.run_state.snapshot();
            if let Some(budget) = &self.request_budget {
                // The worker's atomic admission may precede publication into the
                // coordinator mirror. Never check an older sent count.
                state.requests_sent = state.requests_sent.max(budget.issued());
            }
            if !self
                .stop_checker
                .can_send_dag_child_turn(&state, self.clock.now_ns())
            {
                self.truncations.note(&info.trace_id);
                return Err(GraphPolicyError::StoppedByCondition);
            }
        }
        // Bare graph roots skip DAG-child lifecycle/session gates, but each
        // independent root still consumes one wire-request permit. Timing
        // warmups are excluded from measurement and never consume a permit.
        if !is_timing_warmup_trace(&info.trace_id)
            && self
                .request_budget
                .as_ref()
                .is_some_and(|budget| !budget.try_issue())
        {
            self.truncations.note(&info.trace_id);
            return Err(GraphPolicyError::StoppedByCondition);
        }
        let ordinal = self.issue_ordinal.get().checked_add(1).ok_or_else(|| {
            GraphPolicyError::Other("native graph issue ordinal exhausted".into())
        })?;
        self.issue_ordinal.set(ordinal);
        // Accepted issuance is after every admission gate, including prefill in
        // the enclosing composite. Uncapped policies observe it too, without
        // adding the budgeted phase's optional accounting event.
        let issue = GraphNodeIssueObservation {
            clock_ns: self.clock.now_ns(),
            ordinal,
        };
        if let Some(observer) = &self.issue_observer {
            observer.on_issue(info, issue)?;
        }
        Ok(Box::new(IssuedNodeDispatchPermit(issue)))
    }
}

/// Wire-request cap for backends that model dispatch instead of live-gating it.
///
/// This is the budget-only arm of [`StopConditionNodePolicy`]: the online chain
/// re-checks the run's stop conditions against the coordinator mirror at every
/// node, while an offline backend deliberately skips that live gating. The
/// shared [`GraphRequestBudget`] must still bind there — the phase coordinator
/// counts the backend's ordered issue events against the authored request bound
/// and freezes its send mirror at it, so a node admitted past the cap would be
/// recorded after the freeze and fail the phase. Every node, roots included,
/// claims one slot; a refusal truncates the trace's downstream subtree and is
/// noted in `truncations` exactly as in the online arm, so the coordinator
/// excuses the truncated record count instead of reading it as dropped records.
pub struct RequestBudgetNodePolicy {
    request_budget: GraphRequestBudget,
    truncations: DagChildTruncationLedger,
}

impl RequestBudgetNodePolicy {
    /// Gate every node dispatch on the shared phase `request_budget`, noting
    /// each refusal in `truncations` for the phase coordinator.
    pub fn new(request_budget: GraphRequestBudget, truncations: DagChildTruncationLedger) -> Self {
        Self {
            request_budget,
            truncations,
        }
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for RequestBudgetNodePolicy {
    fn note_stalled_at_cutoff(&self, trace_id: &str, stalled: &[StalledNode]) {
        self.truncations.note_stalled(trace_id, stalled.to_vec());
    }

    async fn await_request_budget_spent(&self) {
        self.request_budget.await_exhausted().await;
    }

    fn truncate_if_budget_spent(&self, trace_id: &str) -> bool {
        let stopped = !is_timing_warmup_trace(trace_id) && self.request_budget.exhausted();
        if stopped {
            self.truncations.note(trace_id);
        }
        stopped
    }

    async fn admit(
        &self,
        info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        if !is_timing_warmup_trace(&info.trace_id) && !self.request_budget.try_issue() {
            self.truncations.note(&info.trace_id);
            return Err(GraphPolicyError::StoppedByCondition);
        }
        Ok(Box::new(NoopNodeDispatchPermit))
    }
}

/// Ordered composition of independent node policies.
pub struct CompositeNodeDispatchPolicy {
    policies: Vec<Rc<dyn NodeDispatchPolicy>>,
}

impl CompositeNodeDispatchPolicy {
    /// Construct an ordered policy fanout.
    pub fn new(policies: Vec<Rc<dyn NodeDispatchPolicy>>) -> Self {
        Self { policies }
    }
}

struct CompositeNodeDispatchPermit {
    permits: Vec<Box<dyn NodeDispatchPermit>>,
    options: GraphDispatchOptions,
}

impl NodeDispatchPermit for CompositeNodeDispatchPermit {
    fn options(&self) -> GraphDispatchOptions {
        self.options
    }

    fn on_first_token(&self) {
        for permit in &self.permits {
            permit.on_first_token();
        }
    }

    fn on_terminal(&self, status: GraphReplyStatus) {
        for permit in &self.permits {
            permit.on_terminal(status);
        }
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for CompositeNodeDispatchPolicy {
    async fn await_request_budget_spent(&self) {
        use futures::StreamExt;
        let mut waits: futures::stream::FuturesUnordered<_> = self
            .policies
            .iter()
            .map(|policy| policy.await_request_budget_spent())
            .collect();
        if waits.next().await.is_none() {
            std::future::pending::<()>().await;
        }
    }

    fn truncate_if_budget_spent(&self, trace_id: &str) -> bool {
        self.policies
            .iter()
            .any(|policy| policy.truncate_if_budget_spent(trace_id))
    }

    fn note_stalled_at_cutoff(&self, trace_id: &str, stalled: &[StalledNode]) {
        for policy in &self.policies {
            policy.note_stalled_at_cutoff(trace_id, stalled);
        }
    }

    async fn admit(
        &self,
        info: &NodeDispatchInfo,
    ) -> Result<Box<dyn NodeDispatchPermit>, GraphPolicyError> {
        let mut permits = Vec::with_capacity(self.policies.len());
        for policy in &self.policies {
            permits.push(policy.admit(info).await?);
        }
        let mut options = GraphDispatchOptions::default();
        for permit in &permits {
            let child = permit.options();
            options.cancel_after_ns = match (options.cancel_after_ns, child.cancel_after_ns) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (left, right) => left.or(right),
            };
            if let Some(issue) = child.issue {
                // Equal ticks/ordinals from independent policy instances do not
                // prove common provenance. Accept only one issue-bearing permit.
                if options.issue.is_some() {
                    return Err(GraphPolicyError::Other(
                        "multiple graph issue-bearing permits in one admission".into(),
                    ));
                }
                options.issue = Some(issue);
            }
        }
        Ok(Box::new(CompositeNodeDispatchPermit { permits, options }))
    }
}

/// Failure observed at the node/backend boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeFailure {
    /// Trace identifier shared from the per-trace context.
    pub trace_id: Arc<str>,
    /// Node identifier.
    pub node_id: String,
    /// Stable failure classification.
    pub kind: NodeFailureKind,
    /// Backend or policy detail.
    pub message: String,
}

/// Stable node failure classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeFailureKind {
    /// The sink returned an error rather than a terminal reply.
    Sink,
    /// The sink returned a failed terminal reply.
    FailedReply,
    /// The sink returned a cancelled terminal reply.
    CancelledReply,
    /// Node admission policy rejected the dispatch.
    Admission,
}

/// Per-node decision after a dispatch failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeFailureDisposition {
    /// Publish a type-correct empty value and let successors/join gates drain.
    ContinueWithEmpty,
    /// Abort the trace; sibling tasks observe the trace abort latch.
    AbortTrace,
}

/// Injectable per-node failure semantics.
pub trait NodeFailurePolicy {
    /// Choose how the executor handles one observed failure.
    fn on_failure(&self, failure: &NodeFailure) -> NodeFailureDisposition;
}

/// Failed children count as done and the DAG drains.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResilientNodeFailurePolicy;

impl NodeFailurePolicy for ResilientNodeFailurePolicy {
    fn on_failure(&self, _failure: &NodeFailure) -> NodeFailureDisposition {
        NodeFailureDisposition::ContinueWithEmpty
    }
}

/// Trace-aborting node policy used by whole-run fail-fast execution.
#[derive(Debug, Clone, Copy, Default)]
pub struct AbortTraceNodeFailurePolicy;

impl NodeFailurePolicy for AbortTraceNodeFailurePolicy {
    fn on_failure(&self, _failure: &NodeFailure) -> NodeFailureDisposition {
        NodeFailureDisposition::AbortTrace
    }
}

/// Run-level admission policy updated after every trace result.
pub trait RunFailurePolicy {
    /// Whether a new root trace may be admitted.
    fn may_admit(&self) -> bool;

    /// Observe a drained trace result before the next admission decision.
    fn on_trace_result(&self, trace_id: &str, result: &Result<TraceCompletion, TraceError>);

    /// Whether a latched run failure also cancels the traces still in
    /// flight, instead of letting them run to their own terminals.
    fn cancels_inflight_on_failure(&self) -> bool {
        false
    }
}

/// Keep admitting unrelated roots after trace failures.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinueRunFailurePolicy;

impl RunFailurePolicy for ContinueRunFailurePolicy {
    fn may_admit(&self) -> bool {
        true
    }

    fn on_trace_result(&self, _trace_id: &str, _result: &Result<TraceCompletion, TraceError>) {}
}

/// Stop admitting new roots after the first trace failure.
#[derive(Debug, Default)]
pub struct FailFastRunFailurePolicy {
    failed: Cell<bool>,
    first_failure: RefCell<Option<(String, TraceError)>>,
    cancels_inflight: bool,
}

impl FailFastRunFailurePolicy {
    /// A fail-fast policy that also cancels every trace still in flight when
    /// the first failure latches, so a hung peer cannot outlive the failure.
    #[must_use]
    pub fn cancelling_inflight() -> Self {
        Self {
            cancels_inflight: true,
            ..Self::default()
        }
    }

    /// First failing trace and error, if any.
    #[cfg(any(test, feature = "test-util"))]
    pub fn first_failure(&self) -> Option<(String, TraceError)> {
        self.first_failure.borrow().clone()
    }
}

impl RunFailurePolicy for FailFastRunFailurePolicy {
    fn may_admit(&self) -> bool {
        !self.failed.get()
    }

    fn on_trace_result(&self, trace_id: &str, result: &Result<TraceCompletion, TraceError>) {
        let Err(error) = result else { return };
        if matches!(error, TraceError::Cancelled(_)) {
            return;
        }
        if !self.failed.replace(true) {
            *self.first_failure.borrow_mut() = Some((trace_id.to_string(), error.clone()));
        }
    }

    fn cancels_inflight_on_failure(&self) -> bool {
        self.cancels_inflight
    }
}

/// Cross-thread stop-condition inputs for per-node DAG child gating.
#[derive(Clone)]
pub struct DagChildStopConfig {
    /// Shared with every worker thread; `StopChecker` is immutable after
    /// construction and its conditions are `Send + Sync`.
    pub checker: Arc<StopChecker>,
    /// The same `Arc` the owning phase runner republishes into.
    pub run_state: SharedRunState,
    /// Where a worker thread marks a trace whose chain a refusal truncated, so
    /// the coordinator does not read the resulting short node-record count as a
    /// trace that silently dropped records.
    pub truncations: DagChildTruncationLedger,
    /// Phase-wide node reservations not yet consumed by graph wire dispatch.
    pub request_budget: Option<GraphRequestBudget>,
}

/// Graph node cancellation inputs.
#[derive(Debug, Clone, Copy)]
pub struct GraphCancellationConfig {
    pub rate: f64,
    pub delay_seconds: f64,
    /// Cancellation root. A phase config carries the phase-local root; each
    /// driver decides which root its chain draws from before calling
    /// [`build_node_policy_chain`] (the live thread-per-core driver derives an
    /// independent indexed root per worker, the hosted driver draws from the
    /// phase root directly).
    pub rng_root: aiperf_core::rng::RngRoot,
    pub phase: Phase,
}

/// How [`build_node_policy_chain`] treats an authored `prefill_concurrency`
/// of zero.
///
/// The live driver refuses a zero pool at worker construction; the hosted
/// driver has always accepted it and builds an empty pool. Each driver states
/// its own acceptance explicitly rather than inheriting the other's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillConcurrencyValidation {
    /// Refuse `Some(0)` with [`NodePolicyChainError::NonPositivePrefillConcurrency`].
    RejectZero,
    /// Build a zero-capacity pool for `Some(0)`.
    AcceptZero,
}

/// Inputs for the one graph node-policy chain constructor.
pub struct NodePolicyChainInputs {
    pub prefill_concurrency: Option<usize>,
    pub prefill_validation: PrefillConcurrencyValidation,
    /// Cancellation with the already-derived root the chain draws from.
    pub cancellation: Option<GraphCancellationConfig>,
    pub dag_child_stop: Option<DagChildStopConfig>,
    /// Ordered issue-event sink for the stop-condition link, when the driver
    /// reports wire issuance through the native policy.
    pub issue_observer: Option<Arc<dyn GraphNodeIssueObserver>>,
    /// Clock the stop-condition link reads.
    pub clock: Rc<dyn aiperf_core::clock::Clock>,
}

/// One link of a built node-policy chain, in chain order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodePolicyLink {
    PrefillSlots {
        limit: usize,
    },
    Cancellation {
        rate: f64,
        delay_seconds: f64,
        rng_root: aiperf_core::rng::RngRoot,
        phase: Phase,
    },
    StopCondition {
        has_request_budget: bool,
        has_issue_observer: bool,
    },
}

/// A graph node-policy chain built by [`build_node_policy_chain`].
///
/// Only that constructor creates one, so a driver holding a chain built it
/// through the shared constructor.
pub struct NodePolicyChain {
    policies: Vec<Rc<dyn NodeDispatchPolicy>>,
    prefill_slots: Option<Rc<SlotPool>>,
    links: Vec<NodePolicyLink>,
}

impl NodePolicyChain {
    /// The chain's links in dispatch order.
    pub fn links(&self) -> &[NodePolicyLink] {
        &self.links
    }

    /// Split into the ordered policies and the prefill pool the placement
    /// must share with the prefill link.
    pub fn into_parts(self) -> (Vec<Rc<dyn NodeDispatchPolicy>>, Option<Rc<SlotPool>>) {
        (self.policies, self.prefill_slots)
    }
}

/// Failure building a graph node-policy chain.
#[derive(Debug)]
pub enum NodePolicyChainError {
    /// `prefill_concurrency` was zero under [`PrefillConcurrencyValidation::RejectZero`].
    NonPositivePrefillConcurrency,
    /// The cancellation policy rejected its rate or delay.
    Cancellation(crate::timing::CancellationPolicyError),
}

impl Display for NodePolicyChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositivePrefillConcurrency => {
                f.write_str("graph prefill_concurrency must be positive")
            }
            Self::Cancellation(error) => Display::fmt(error, f),
        }
    }
}

impl std::error::Error for NodePolicyChainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NonPositivePrefillConcurrency => None,
            Self::Cancellation(error) => Some(error),
        }
    }
}

/// Build the graph node-policy chain shared by the live and hosted drivers.
///
/// Order is prefill admission, then cancellation, then stop-condition gating
/// last, so an admitted trace's remaining children are re-checked against the
/// live run state at every hop and a duration or request-count bound reached
/// mid-trace truncates the chain instead of riding the root's batched budget
/// to completion. The cancellation root is used as given; root derivation is
/// the caller's, which keeps each driver's cancellation draws unchanged.
pub fn build_node_policy_chain(
    inputs: NodePolicyChainInputs,
) -> Result<NodePolicyChain, NodePolicyChainError> {
    let NodePolicyChainInputs {
        prefill_concurrency,
        prefill_validation,
        cancellation,
        dag_child_stop,
        issue_observer,
        clock,
    } = inputs;
    let mut policies = Vec::<Rc<dyn NodeDispatchPolicy>>::new();
    let mut links = Vec::new();
    let prefill_slots = match prefill_concurrency {
        Some(0) if prefill_validation == PrefillConcurrencyValidation::RejectZero => {
            return Err(NodePolicyChainError::NonPositivePrefillConcurrency);
        }
        Some(limit) => {
            let slots = Rc::new(SlotPool::new(limit));
            policies.push(Rc::new(PrefillSlotNodePolicy::new(slots.clone())));
            links.push(NodePolicyLink::PrefillSlots { limit });
            Some(slots)
        }
        None => None,
    };
    if let Some(cancellation) = cancellation {
        let policy = crate::timing::BernoulliFixedDelay::new(
            Some(cancellation.rate),
            cancellation.delay_seconds,
            cancellation.rng_root,
        )
        .map_err(NodePolicyChainError::Cancellation)?;
        policies.push(Rc::new(CancellationNodePolicy::new(
            Box::new(policy),
            cancellation.phase,
        )));
        links.push(NodePolicyLink::Cancellation {
            rate: cancellation.rate,
            delay_seconds: cancellation.delay_seconds,
            rng_root: cancellation.rng_root,
            phase: cancellation.phase,
        });
    }
    if let Some(stop) = dag_child_stop {
        links.push(NodePolicyLink::StopCondition {
            has_request_budget: stop.request_budget.is_some(),
            has_issue_observer: issue_observer.is_some(),
        });
        policies.push(Rc::new(StopConditionNodePolicy::new(
            stop.checker,
            stop.run_state,
            clock,
            stop.truncations,
            stop.request_budget,
            issue_observer,
        )));
    }
    Ok(NodePolicyChain {
        policies,
        prefill_slots,
        links,
    })
}

/// Graph policy construction/admission failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphPolicyError {
    /// A stop condition filtered for DAG applicability refused this child turn.
    /// Distinct from a backend failure: the child was never dispatched because
    /// the run's budget ran out, not because anything went wrong.
    StoppedByCondition,
    /// Any other policy construction or admission failure.
    Other(String),
}

impl Display for GraphPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StoppedByCondition => f.write_str("stop condition refused DAG child dispatch"),
            Self::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for GraphPolicyError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{BernoulliFixedDelay, RunState, StopConfig};
    use aiperf_core::rng::RngRoot;

    #[derive(Default)]
    struct IssueClock {
        tick: Cell<i64>,
        reads: Cell<u64>,
    }

    impl aiperf_core::clock::Clock for IssueClock {
        fn now_ns(&self) -> i64 {
            self.reads.set(self.reads.get() + 1);
            self.tick.get()
        }

        fn sleep(
            self: Rc<Self>,
            _duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            Box::pin(async {})
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    #[derive(Default)]
    struct IssueCapture {
        events: std::sync::Mutex<Vec<(String, String, GraphNodeIssueObservation)>>,
        fail: bool,
    }

    impl GraphNodeIssueObserver for IssueCapture {
        fn on_issue(
            &self,
            info: &NodeDispatchInfo,
            issue: GraphNodeIssueObservation,
        ) -> Result<(), GraphPolicyError> {
            if self.fail {
                return Err(GraphPolicyError::Other("closed issue receiver".into()));
            }
            self.events.lock().unwrap().push((
                info.trace_id.to_string(),
                info.node_id.clone(),
                issue,
            ));
            Ok(())
        }
    }

    fn issue_info() -> NodeDispatchInfo {
        NodeDispatchInfo {
            trace_id: "instance-a".into(),
            node_id: "reused-node".into(),
            max_tokens: Some(1),
            is_dag_child: false,
        }
    }

    fn issue_policy(
        clock: Rc<IssueClock>,
        budget: Option<GraphRequestBudget>,
        observer: Option<Arc<dyn GraphNodeIssueObserver>>,
    ) -> StopConditionNodePolicy {
        StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig::default())),
            RunState::default().into_shared(),
            clock,
            DagChildTruncationLedger::default(),
            budget,
            observer,
        )
    }

    #[tokio::test]
    async fn native_issue_observation_budgeted_uncapped_and_real_zero() {
        for budgeted in [false, true] {
            let clock = Rc::new(IssueClock::default());
            let capture = Arc::new(IssueCapture::default());
            let budget = budgeted.then(|| GraphRequestBudget::new(2));
            let policy = issue_policy(
                clock.clone(),
                budget.clone(),
                budgeted.then(|| capture.clone() as Arc<dyn GraphNodeIssueObserver>),
            );
            let mut info = issue_info();
            for ordinal in 1..=2 {
                // A reused node in a later stage, then another trace, can have
                // exactly the same Clock tick without sharing occurrence identity.
                let permit = policy.admit(&info).await.unwrap();
                let expected = GraphNodeIssueObservation {
                    clock_ns: 0,
                    ordinal,
                };
                assert_eq!(permit.options().issue, Some(expected));
                assert_eq!(permit.options().issue, Some(expected));
                assert_eq!(clock.reads.get(), ordinal);
                info.trace_id = "instance-b".into();
            }
            assert_eq!(
                capture.events.lock().unwrap().len(),
                if budgeted { 2 } else { 0 }
            );
            if let Some(budget) = budget {
                assert_eq!(budget.issued(), 2);
                assert!(matches!(
                    policy.admit(&info).await,
                    Err(GraphPolicyError::StoppedByCondition)
                ));
                assert_eq!(clock.reads.get(), 2, "refusal never samples an issue");
                assert_eq!(capture.events.lock().unwrap().len(), 2);
            }
        }
        assert!(
            NoopNodeDispatchPolicy
                .admit(&issue_info())
                .await
                .unwrap()
                .options()
                .issue
                .is_none()
        );
        assert!(
            RequestLimitNodePolicy::new(1)
                .admit(&issue_info())
                .await
                .unwrap()
                .options()
                .issue
                .is_none()
        );
        assert!(
            RequestBudgetNodePolicy::new(
                GraphRequestBudget::new(1),
                DagChildTruncationLedger::default()
            )
            .admit(&issue_info())
            .await
            .unwrap()
            .options()
            .issue
            .is_none()
        );
    }

    #[tokio::test]
    async fn native_issue_observation_prefill_wait_and_pending_cancellation() {
        let clock = Rc::new(IssueClock::default());
        let slots = Rc::new(SlotPool::new(1));
        let held = slots.acquire().await;
        let composite = CompositeNodeDispatchPolicy::new(vec![
            Rc::new(PrefillSlotNodePolicy::new(slots.clone())),
            Rc::new(issue_policy(clock.clone(), None, None)),
        ]);
        let info = issue_info();
        {
            let mut cancelled = std::pin::pin!(composite.admit(&info));
            assert!(futures::poll!(&mut cancelled).is_pending());
            assert_eq!(clock.reads.get(), 0);
            // Dropping while waiting must not fabricate an accepted issue.
        }
        let mut pending = std::pin::pin!(composite.admit(&info));
        assert!(futures::poll!(&mut pending).is_pending());
        clock.tick.set(23);
        drop(held);
        let permit = pending.await.unwrap();
        assert_eq!(permit.options().issue.unwrap().clock_ns, 23);
        assert_eq!(clock.reads.get(), 1);
        assert!(slots.locked());
        // An accepted-then-aborted dispatch can drop without any terminal record.
        drop(permit);
        assert!(!slots.locked());
    }

    #[tokio::test]
    async fn native_issue_observation_composite_rejects_equal_independent_origins() {
        let clock = Rc::new(IssueClock::default());
        let slots = Rc::new(SlotPool::new(1));
        let first = Rc::new(issue_policy(clock.clone(), None, None));
        let second = Rc::new(issue_policy(clock.clone(), None, None));
        let composite = CompositeNodeDispatchPolicy::new(vec![
            Rc::new(PrefillSlotNodePolicy::new(slots.clone())),
            first.clone(),
            second.clone(),
        ]);
        assert!(matches!(composite.admit(&issue_info()).await,
            Err(GraphPolicyError::Other(message)) if message.contains("multiple graph issue-bearing")));
        assert_eq!(first.issue_ordinal.get(), 1);
        assert_eq!(second.issue_ordinal.get(), 1);
        assert_eq!(clock.reads.get(), 2);
        assert!(!slots.locked(), "conflict drops all acquired permits");

        let composite = CompositeNodeDispatchPolicy::new(vec![
            Rc::new(issue_policy(clock.clone(), None, None)),
            Rc::new(CancellationNodePolicy::new(
                Box::new(
                    BernoulliFixedDelay::new(Some(100.0), 0.25, RngRoot::new(Some(1))).unwrap(),
                ),
                Phase::Profiling,
            )),
        ]);
        let permit = composite.admit(&issue_info()).await.unwrap();
        assert_eq!(permit.options().cancel_after_ns, Some(250_000_000));
        assert_eq!(
            permit.options().issue.unwrap(),
            GraphNodeIssueObservation {
                clock_ns: 0,
                ordinal: 1
            }
        );
        assert_eq!(permit.options(), permit.options());
        assert_eq!(clock.reads.get(), 3);
    }

    #[tokio::test]
    async fn native_issue_observation_refusal_delivery_failure_and_exhaustion() {
        let clock = Rc::new(IssueClock::default());
        let capture = Arc::new(IssueCapture::default());
        let budget = GraphRequestBudget::new(2);
        let policy = issue_policy(clock.clone(), Some(budget.clone()), Some(capture.clone()));
        policy.run_state.publish(RunState {
            cancelled: true,
            ..RunState::default()
        });
        let child = NodeDispatchInfo {
            is_dag_child: true,
            ..issue_info()
        };
        assert!(matches!(
            policy.admit(&child).await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        assert_eq!(budget.issued(), 0);
        assert_eq!(policy.issue_ordinal.get(), 0);
        assert!(capture.events.lock().unwrap().is_empty());
        let reads_before_exhaustion = clock.reads.get();
        policy.issue_ordinal.set(u64::MAX);
        assert!(matches!(policy.admit(&issue_info()).await,
            Err(GraphPolicyError::Other(message)) if message.contains("ordinal exhausted")));
        assert_eq!(clock.reads.get(), reads_before_exhaustion);
        assert!(capture.events.lock().unwrap().is_empty());

        let failed = issue_policy(
            clock.clone(),
            Some(budget.clone()),
            Some(Arc::new(IssueCapture {
                fail: true,
                ..IssueCapture::default()
            })),
        );
        assert!(matches!(failed.admit(&issue_info()).await,
            Err(GraphPolicyError::Other(message)) if message == "closed issue receiver"));
        assert_eq!(
            budget.issued(),
            2,
            "neither failure refunds the existing accepted budget claim"
        );
        assert_eq!(failed.issue_ordinal.get(), 1);
    }

    #[tokio::test]
    async fn warmup_request_limit_admits_individual_turns_before_deferring() {
        let policy = RequestLimitNodePolicy::new(3);
        for index in 0..4 {
            let turn = NodeDispatchInfo {
                trace_id: "warmup-lane".into(),
                node_id: format!("turn-{index}"),
                max_tokens: Some(1),
                is_dag_child: index != 0,
            };
            let admission = policy.admit(&turn).await;
            if index < 3 {
                assert!(admission.is_ok());
            } else {
                assert!(matches!(
                    admission,
                    Err(GraphPolicyError::StoppedByCondition)
                ));
            }
        }
    }

    #[tokio::test]
    async fn independent_graph_roots_share_the_wire_request_cap() {
        let budget = GraphRequestBudget::new(1);
        let truncations = DagChildTruncationLedger::default();
        let policy = StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig {
                total_expected_requests: Some(1),
                ..StopConfig::default()
            })),
            RunState {
                requests_sent: 1,
                ..RunState::default()
            }
            .into_shared(),
            Rc::new(aiperf_core::clock::SimClock::new()),
            truncations.clone(),
            Some(budget),
            None,
        );
        let root = NodeDispatchInfo {
            trace_id: "parallel-roots".into(),
            node_id: "root-a".into(),
            max_tokens: None,
            is_dag_child: false,
        };
        assert!(policy.admit(&root).await.is_ok());
        assert!(matches!(
            policy
                .admit(&NodeDispatchInfo {
                    node_id: "root-b".into(),
                    ..root
                })
                .await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        assert!(truncations.take("parallel-roots"));
    }

    #[tokio::test]
    async fn issued_children_stop_at_the_actual_wire_cap() {
        let budget = GraphRequestBudget::new(3);
        let truncations = DagChildTruncationLedger::default();
        let state = RunState {
            requests_sent: 0,
            sending_complete: true,
            ..RunState::default()
        }
        .into_shared();
        let policy = StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig {
                total_expected_requests: Some(3),
                ..StopConfig::default()
            })),
            state,
            Rc::new(aiperf_core::clock::SimClock::new()),
            truncations.clone(),
            Some(budget.clone()),
            None,
        );
        let child = NodeDispatchInfo {
            trace_id: "partial-trace".into(),
            node_id: "child".into(),
            max_tokens: None,
            is_dag_child: true,
        };

        assert!(
            policy
                .admit(&NodeDispatchInfo {
                    is_dag_child: false,
                    ..child.clone()
                })
                .await
                .is_ok()
        );
        assert!(policy.admit(&child).await.is_ok());
        assert!(policy.admit(&child).await.is_ok());
        assert_eq!(budget.issued(), 3);
        assert!(matches!(
            policy.admit(&child).await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        assert!(truncations.take("partial-trace"));
    }

    #[test]
    fn interleaved_worker_traces_claim_only_the_shared_wire_cap() {
        let budget = GraphRequestBudget::new(3);
        let checker = Arc::new(StopChecker::new(&StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        }));
        let state = RunState::default().into_shared();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let handles = ["trace-a", "trace-b"]
            .into_iter()
            .map(|id| {
                let budget = budget.clone();
                let checker = checker.clone();
                let state = state.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap();
                    let truncations = DagChildTruncationLedger::default();
                    let policy = StopConditionNodePolicy::new(
                        checker,
                        state,
                        Rc::new(aiperf_core::clock::SimClock::new()),
                        truncations.clone(),
                        Some(budget),
                        None,
                    );
                    let root = NodeDispatchInfo {
                        trace_id: id.into(),
                        node_id: "root".into(),
                        max_tokens: None,
                        is_dag_child: false,
                    };
                    assert!(runtime.block_on(policy.admit(&root)).is_ok());
                    barrier.wait();
                    let child = NodeDispatchInfo {
                        node_id: "child".into(),
                        is_dag_child: true,
                        ..root
                    };
                    let accepted = runtime.block_on(policy.admit(&child)).is_ok();
                    (accepted, truncations.take(id))
                })
            })
            .collect::<Vec<_>>();
        let results = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(results.iter().filter(|(accepted, _)| *accepted).count(), 1);
        assert_eq!(results.iter().filter(|(_, stopped)| *stopped).count(), 1);
        assert_eq!(budget.issued(), 3);
    }

    #[tokio::test]
    async fn cancellation_stops_child_without_spending_available_wire_budget() {
        let budget = GraphRequestBudget::new(3);
        let state = RunState::default().into_shared();
        let policy = StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig {
                total_expected_requests: Some(3),
                ..StopConfig::default()
            })),
            state.clone(),
            Rc::new(aiperf_core::clock::SimClock::new()),
            DagChildTruncationLedger::default(),
            Some(budget.clone()),
            None,
        );
        let root = NodeDispatchInfo {
            trace_id: "cancelled-trace".into(),
            node_id: "root".into(),
            max_tokens: None,
            is_dag_child: false,
        };
        assert!(policy.admit(&root).await.is_ok());
        state.publish(RunState {
            cancelled: true,
            ..RunState::default()
        });
        assert!(matches!(
            policy
                .admit(&NodeDispatchInfo {
                    node_id: "child".into(),
                    is_dag_child: true,
                    ..root
                })
                .await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        assert_eq!(budget.issued(), 1);
    }

    #[tokio::test]
    async fn composite_consumes_prefill_and_cancellation_on_the_same_node() {
        let slots = Rc::new(SlotPool::new(1));
        let prefill = Rc::new(PrefillSlotNodePolicy::new(slots.clone()));
        let cancellation = Rc::new(CancellationNodePolicy::new(
            Box::new(BernoulliFixedDelay::new(Some(100.0), 0.25, RngRoot::new(Some(1))).unwrap()),
            Phase::Profiling,
        ));
        let composite = CompositeNodeDispatchPolicy::new(vec![prefill, cancellation]);
        let permit = composite
            .admit(&NodeDispatchInfo {
                trace_id: "t".into(),
                node_id: "n".into(),
                max_tokens: Some(4),
                is_dag_child: false,
            })
            .await
            .unwrap();

        assert!(slots.locked());
        assert_eq!(permit.options().cancel_after_ns, Some(250_000_000));
        permit.on_first_token();
        assert!(!slots.locked());
        permit.on_terminal(GraphReplyStatus::Completed);
        assert_eq!(
            slots.stats().release_count,
            1,
            "terminal fallback is idempotent"
        );
    }

    #[tokio::test]
    async fn budget_only_policy_caps_every_node_at_the_wire_limit() {
        let budget = GraphRequestBudget::new(2);
        let truncations = DagChildTruncationLedger::default();
        let policy = RequestBudgetNodePolicy::new(budget.clone(), truncations.clone());
        let node = |trace_id: &str, node_id: &str, is_dag_child: bool| NodeDispatchInfo {
            trace_id: trace_id.into(),
            node_id: node_id.into(),
            max_tokens: None,
            is_dag_child,
        };

        // Roots and DAG children draw from the same cap; there is no
        // stop-check arm to skip the budget for either.
        assert!(policy.admit(&node("trace-a", "root", false)).await.is_ok());
        assert!(policy.admit(&node("trace-a", "child", true)).await.is_ok());
        assert_eq!(budget.issued(), 2);
        assert!(matches!(
            policy.admit(&node("trace-a", "grandchild", true)).await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        assert!(matches!(
            policy.admit(&node("trace-b", "root", false)).await,
            Err(GraphPolicyError::StoppedByCondition)
        ));
        // Every refusal is noted so the coordinator excuses each truncated
        // trace's short record count.
        assert!(truncations.take("trace-a"));
        assert!(truncations.take("trace-b"));
        assert_eq!(budget.issued(), 2);
    }

    #[test]
    fn budget_only_policy_shares_one_cap_across_worker_threads() {
        let budget = GraphRequestBudget::new(1);
        let truncations = DagChildTruncationLedger::default();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let handles = ["trace-a", "trace-b"]
            .into_iter()
            .map(|id| {
                let policy = RequestBudgetNodePolicy::new(budget.clone(), truncations.clone());
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap();
                    barrier.wait();
                    runtime
                        .block_on(policy.admit(&NodeDispatchInfo {
                            trace_id: id.into(),
                            node_id: "root".into(),
                            max_tokens: None,
                            is_dag_child: false,
                        }))
                        .is_ok()
                })
            })
            .collect::<Vec<_>>();
        let accepted = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|accepted| *accepted)
            .count();
        assert_eq!(accepted, 1);
        assert_eq!(budget.issued(), 1);
    }

    /// Only the cancelling fail-fast policy asks the workload to cancel the
    /// traces still in flight when its failure latches.
    #[test]
    fn only_the_cancelling_fail_fast_policy_cancels_inflight_traces() {
        assert!(!FailFastRunFailurePolicy::default().cancels_inflight_on_failure());
        assert!(!ContinueRunFailurePolicy.cancels_inflight_on_failure());
        let policy = FailFastRunFailurePolicy::cancelling_inflight();
        assert!(policy.cancels_inflight_on_failure());
        policy.on_trace_result("a", &Err(TraceError::Other("first".into())));
        assert!(!policy.may_admit());
    }

    #[test]
    fn fail_fast_latches_only_the_first_trace_failure() {
        let policy = FailFastRunFailurePolicy::default();
        let first = Err(TraceError::Other("first".into()));
        policy.on_trace_result("a", &first);
        policy.on_trace_result("b", &Err(TraceError::Other("second".into())));

        assert!(!policy.may_admit());
        assert_eq!(
            policy.first_failure(),
            Some(("a".into(), TraceError::Other("first".into())))
        );
    }

    #[test]
    fn fail_fast_does_not_turn_configured_cancellation_into_run_failure() {
        let policy = FailFastRunFailurePolicy::default();
        policy.on_trace_result(
            "cancelled",
            &Err(TraceError::Cancelled("configured cancellation".into())),
        );

        assert!(policy.may_admit());
        assert_eq!(policy.first_failure(), None);
    }
}
