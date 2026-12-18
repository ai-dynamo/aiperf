// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic SimClock e2e for the canonical AgentX instance scheduler's
//! warmup phase: baseline snapshot primers, accelerated cache pressure (quota
//! and duration), and the pure logical warmup→profiling handoff.
//!
//! Drives the REAL [`AgenticReplayWorkload`] through the shared phase runner
//! (`run_scheduled_phases`) against a virtual clock and a recording dispatcher,
//! then asserts from the raw per-request dispatch stream and the published
//! [`aiperf_workloads::agentx::handoff::WarmupHandoff`] DTO that:
//!
//! (a) baseline primers are each mid-flight member's turn `cursor - 1` under
//!     the cap-1 warmup representation, fired at globally aligned
//!     `max_lead - lead` offsets with only the system idle cap applied to
//!     leads, never advancing a cursor (`BaselinePrimers` mode);
//! (b) pressure replays the live lanes at ZERO idle with cap-1 bodies: the
//!     per-lane quota admits exactly n additional requests across the lane's
//!     members and recycles, and over-quota work keeps its exact unissued
//!     cursor in the DTO (`Pressure` mode);
//! (c) duration pressure runs until the drain latch, then only in-flight work
//!     drains; a lane whose tree drains recycles mid-warmup under a fresh UUID
//!     graph and the next cache-bust pass (visible in `recycle_pass`);
//! (d) PROFILING resumes from the carrier: same root/session UUIDs, marker
//!     digests, and origins; each member fires at
//!     `max(0, original_ts[cursor] - origin)` (fallback: recorded `delay_ms`)
//!     with the RECORDED output cap, and a lane whose tree fully drained
//!     starts a fresh root at original turn 0 under a fresh UUID;
//! (e) a non-Completed WARMUP root return is a fatal phase error: the run
//!     surfaces Err and profiling never dispatches.
//!
//! Identity is occurrence-keyed minted UUID4 (asserted structurally, never as
//! literals).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::{
    PreparedTurnResponse, ReplyCapturePreparation, RuntimeSessionBackend, SampledSession,
    SessionValueBinding, TurnBuildOptions, TurnMetadata, TurnToSend,
};
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnResponse;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::handoff::{WarmupHandoff, WarmupHandoffMode};
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{
    AgenticLanePlan, AgenticTreeError, TreeSpec, build_tree_specs, validate_agentic_plan,
};
use aiperf_workloads::scheduling::phase_report::PhasedScheduledRunReport;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRunReport, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    GracePeriod, NoopPhaseObserver, PhaseConfig, PhaseKind, PhaseObserver, StopConfig,
};
use async_trait::async_trait;
use {
    aiperf_engine::phase::phase_runtime::run_scheduled_workload,
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::WarmupHandoffCarrier,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};

/// One observed dispatch: minted identity, turn cursor, output caps, the
/// virtual dispatch instant, and the first message's rendered content.
#[derive(Clone, Debug)]
struct Seen {
    request_id: uuid::Uuid,
    conversation_id: String,
    /// Runtime session identity (`x_correlation_id`): the member's minted UUIDv8.
    correlation_id: String,
    root_id: Option<String>,
    parent_id: Option<String>,
    turn_index: usize,
    max_output_tokens: usize,
    /// The `max_tokens` value in the dispatched request body.
    body_max_tokens: Option<u64>,
    dispatch_ms: f64,
    agent_depth: u32,
    first_content: String,
    request_wire: Vec<u8>,
    source_kind: Option<String>,
    replay_source: Option<aiperf_core::model::exchange::replay_source::ReplaySource>,
    cache_bust_marker: Option<String>,
    cache_bust_target: Option<String>,
}

#[derive(Default)]
struct EnrollmentProbe {
    first_before_armed: Cell<Option<bool>>,
    /// Observation channel: the driver's arming latch, read through the
    /// workload. The latch — not the log event — is reliable here because the
    /// event macro gates on the callsite's process-global interest cache,
    /// which the in-suite interleaving left unserved for the thread-local
    /// observer.
    workload: RefCell<Option<Weak<AgenticReplayWorkload>>>,
}

/// Recording dispatcher: every turn completes after TTFT + per-token ITL, with
/// an optional terminal override for one (conversation, turn index) and an
/// optional extra pre-dispatch sleep for one conversation's turn 0 (used to
/// permute member return order).
struct SimDispatcher {
    clock: Rc<dyn Clock>,
    ttft_ns: i64,
    itl_ns: i64,
    fail_turn: Option<(String, usize, ReplayTerminalStatus)>,
    delay_turn0: Option<(String, i64)>,
    primer_completion_barrier: Option<Rc<tokio::sync::Notify>>,
    enrollment_probe: Option<Rc<EnrollmentProbe>>,
    closed_sessions: RefCell<Vec<String>>,
    seen: RefCell<Vec<Seen>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for SimDispatcher {
    fn close_session(&self, session_id: &str) {
        self.closed_sessions
            .borrow_mut()
            .push(session_id.to_owned());
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        if let Some((conversation, delay_ns)) = &self.delay_turn0
            && turn.turn_index == 0
            && turn.conversation_id == *conversation
        {
            self.clock.clone().sleep(*delay_ns).await;
        }
        if let Some(probe) = &self.enrollment_probe
            && probe.first_before_armed.get().is_none()
        {
            let armed = probe
                .workload
                .borrow()
                .as_ref()
                .and_then(Weak::upgrade)
                .is_some_and(|workload| workload.profiling_frontier_armed());
            probe.first_before_armed.set(Some(!armed));
        }
        let start_ns = self.clock.now_ns();
        let request_wire = turn
            .request_body
            .as_ref()
            .unwrap()
            .to_wire()
            .unwrap()
            .to_vec();
        let body: serde_json::Value = serde_json::from_slice(&request_wire).unwrap();
        self.seen.borrow_mut().push(Seen {
            request_id: turn.uuid,
            conversation_id: turn.conversation_id.clone(),
            correlation_id: turn.x_correlation_id.clone(),
            root_id: turn.root_correlation_id.clone(),
            parent_id: turn.parent_correlation_id.clone(),
            turn_index: turn.turn_index,
            max_output_tokens: turn.max_output_tokens,
            body_max_tokens: body["max_completion_tokens"].as_u64(),
            dispatch_ms: start_ns as f64 / 1_000_000.0,
            agent_depth: turn.agent_depth,
            first_content: body["messages"][0]["content"].as_str().unwrap().to_string(),
            request_wire,
            source_kind: turn.source_kind.clone(),
            replay_source: turn.replay_source.clone(),
            cache_bust_marker: turn.cache_bust_marker.clone(),
            cache_bust_target: turn.cache_bust_target.clone(),
        });
        observer.on_admit(turn.uuid, start_ns, 0);
        if let Some(barrier) = &self.primer_completion_barrier {
            let dispatched = self.seen.borrow().len();
            if dispatched == 2 {
                barrier.notify_waiters();
            } else {
                barrier.notified().await;
            }
        }
        self.clock.clone().sleep(self.ttft_ns).await;
        on_first_token(self.ttft_ns);
        observer.on_token(turn.uuid, self.clock.now_ns());
        for _ in 1..turn.max_output_tokens {
            self.clock.clone().sleep(self.itl_ns).await;
            observer.on_token(turn.uuid, self.clock.now_ns());
        }
        let terminal = match &self.fail_turn {
            Some((conversation, index, terminal))
                if turn.conversation_id == *conversation && turn.turn_index == *index =>
            {
                *terminal
            }
            _ => ReplayTerminalStatus::Completed,
        };
        observer.on_terminal(turn.uuid, terminal);
        Ok(TurnDispatchOutcome {
            completion_error: if terminal == ReplayTerminalStatus::Completed {
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent
            } else {
                aiperf_core::model::exchange::measure::observe::CompletionError::Present
            },
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: Some(self.clock.now_ns()),
            terminal,
            response_text: format!("reply-{}", turn.turn_index),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

/// Observe the synchronous production credit boundary, not the later async
/// dispatcher poll, so a ready batch cannot hide eager construction.
struct BuildCountingCreditTransport {
    clock: Rc<SimClock>,
    builds: Rc<RefCell<Vec<usize>>>,
    credits: RefCell<Vec<(String, usize, i64)>>,
    closed: RefCell<Vec<String>>,
    reports_tx: tokio::sync::mpsc::UnboundedSender<
        aiperf_workloads::scheduling::scheduled::TurnCreditReport,
    >,
    reports_rx: RefCell<
        tokio::sync::mpsc::UnboundedReceiver<
            aiperf_workloads::scheduling::scheduled::TurnCreditReport,
        >,
    >,
}

#[async_trait(?Send)]
impl TurnDispatcher for BuildCountingCreditTransport {
    fn close_session(&self, id: &str) {
        self.closed.borrow_mut().push(id.to_owned());
    }

    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("fixture requires synchronous credit dispatch")
    }

    fn credit_transport(
        &self,
    ) -> Option<&dyn aiperf_workloads::scheduling::scheduled::TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnCreditTransport for BuildCountingCreditTransport {
    fn send_credit(
        &self,
        turn: TurnToSend,
        _cancellation: aiperf_core::request_execution::credit::CreditCancellation,
        _responses: aiperf_core::request_execution::credit::CreditResponses,
    ) -> anyhow::Result<()> {
        assert!(turn.request_body.is_some());
        self.credits.borrow_mut().push((
            turn.conversation_id.clone(),
            self.builds.borrow().len(),
            self.clock.now_ns(),
        ));
        let clock = self.clock.clone();
        let reports = self.reports_tx.clone();
        tokio::task::spawn_local(async move {
            let start_ns = clock.now_ns();
            clock.clone().sleep(10_000_000_000).await;
            let outcome = TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
                start_ns,
                end_ns: clock.now_ns(),
                last_content_ns: Some(clock.now_ns()),
                terminal: ReplayTerminalStatus::Completed,
                response_text: "ok".into(),
                model_response: ModelResponseMetadata::default(),
                prompt_tokens: None,
                completion_tokens: None,
                http: RequestTrace::default(),
                chat_capture: None,
            };
            let _ = reports.send(aiperf_workloads::scheduling::scheduled::TurnCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid: turn.uuid,
                kind: aiperf_workloads::scheduling::scheduled::TurnCreditReportKind::CreditReturn(
                    Box::new(Ok(outcome)),
                ),
            });
        });
        Ok(())
    }

    async fn next_credit_report(
        &self,
    ) -> Option<aiperf_workloads::scheduling::scheduled::TurnCreditReport> {
        std::future::poll_fn(|context| self.reports_rx.borrow_mut().poll_recv(context)).await
    }

    fn cancel_credits(&self) {}

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

#[derive(Clone, Copy, Debug)]
enum PrimerPreparationFailure {
    Mint,
    Build,
}

/// Delegate real construction, with optional clock cost or final-lane failure.
struct PrimerCostSource {
    inner: Box<dyn ConversationSource>,
    clock: Rc<SimClock>,
    cost_ns: i64,
    builds: Rc<RefCell<Vec<usize>>>,
    failure: Option<PrimerPreparationFailure>,
}

impl PrimerCostSource {
    fn wrap(&self, session: SampledSession) -> SampledSession {
        let fail_build = session.conversation_id == "b"
            && matches!(self.failure, Some(PrimerPreparationFailure::Build));
        SampledSession {
            backend: Rc::new(PrimerCostBackend {
                inner: session.backend,
                clock: self.clock.clone(),
                cost_ns: self.cost_ns,
                builds: self.builds.clone(),
                fail_build,
            }),
            ..session
        }
    }
}

impl ConversationSource for PrimerCostSource {
    // Direct SimClock fault fixture; it never enters hosted run-wide composition.
    fn identity_basis(&self) -> Option<aiperf_workloads::multiturn::IdentityBasis> {
        Some(aiperf_workloads::multiturn::IdentityBasis::LocalDeclared)
    }
    fn cache_bust_phase(
        &self,
    ) -> Option<aiperf_workloads::multiturn::cache_bust::RunScopedMarkers> {
        self.inner.cache_bust_phase()
    }
    fn conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        self.inner.conversations()
    }
    fn sampled_conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        self.inner.sampled_conversations()
    }
    fn next(&mut self, id: Option<String>) -> anyhow::Result<SampledSession> {
        let session = self.inner.next(id)?;
        Ok(self.wrap(session))
    }
    fn session_for(&self, template: &str, id: String) -> anyhow::Result<SampledSession> {
        if template == "b" && matches!(self.failure, Some(PrimerPreparationFailure::Mint)) {
            anyhow::bail!("fixture final primer mint failed");
        }
        Ok(self.wrap(self.inner.session_for(template, id)?))
    }
    fn root_session_for(&self, template: &str, id: String) -> anyhow::Result<SampledSession> {
        if template == "b" && matches!(self.failure, Some(PrimerPreparationFailure::Mint)) {
            anyhow::bail!("fixture final primer mint failed");
        }
        Ok(self.wrap(self.inner.root_session_for(template, id)?))
    }
    fn release_marker(&self, id: &str) {
        self.inner.release_marker(id);
    }
}

struct PrimerCostBackend {
    inner: Rc<dyn RuntimeSessionBackend>,
    clock: Rc<SimClock>,
    cost_ns: i64,
    builds: Rc<RefCell<Vec<usize>>>,
    fail_build: bool,
}

impl std::fmt::Debug for PrimerCostBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrimerCostBackend")
            .field("cost_ns", &self.cost_ns)
            .finish_non_exhaustive()
    }
}

impl RuntimeSessionBackend for PrimerCostBackend {
    fn allows_response_chaining(&self) -> bool {
        self.inner.allows_response_chaining()
    }
    fn is_owner_managed(&self) -> bool {
        self.inner.is_owner_managed()
    }
    fn has_walking_state(&self) -> bool {
        self.inner.has_walking_state()
    }
    fn bind_session_value(
        &self,
        key: aiperf_core::segment_store::program::SpliceKey,
        value: &[u8],
    ) -> anyhow::Result<SessionValueBinding> {
        self.inner.bind_session_value(key, value)
    }
    fn available_turns(&self) -> usize {
        self.inner.available_turns()
    }
    fn reformat_current_turn(
        &self,
        turn: &mut TurnToSend,
        options: TurnBuildOptions,
    ) -> anyhow::Result<()> {
        self.inner.reformat_current_turn(turn, options)
    }
    fn build_first_turn(
        &self,
        owner: &SampledSession,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner.build_first_turn(owner, max_turns, options)
    }
    fn build_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.builds.borrow_mut().push(index);
        if self.fail_build {
            anyhow::bail!("fixture final primer build failed");
        }
        let turn = self.inner.build_turn_at(owner, index, max_turns, options)?;
        self.clock
            .advance_to(self.clock.now_ns().saturating_add(self.cost_ns));
        Ok(turn)
    }
    fn next_metadata(&self, index: usize) -> anyhow::Result<TurnMetadata> {
        self.inner.next_metadata(index)
    }
    fn prepare_reply_capture(&self, response: TurnResponse) -> ReplyCapturePreparation {
        self.inner.prepare_reply_capture(response)
    }
    fn build_next_turn(
        &self,
        owner: &SampledSession,
        current: &TurnToSend,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn(owner, current, response, options)
    }
    fn build_next_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        count: usize,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn_at(owner, index, count, response, options)
    }
}

/// One recorded turn: absolute timestamp, recorded inter-turn delay, recorded
/// output cap 4, single user message.
fn turn(timestamp_ms: Option<f64>, delay_ms: Option<f64>, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms,
        delay_ms,
        api_time_ms: None,
        source_trace_id: "trace".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "test-model".into(),
        max_tokens: 4,
        raw_messages: vec![ChatMessage::plain("user", content)],
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

/// A linear conversation: turn `i` at `timestamps[i]` with `delay_ms` recorded
/// on turns 1.. (`replay_scope_id` is the tree root id).
fn conversation(
    root: &str,
    id: &str,
    parent: Option<&str>,
    timestamps: &[Option<f64>],
    delay_ms: Option<f64>,
) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: root.into(),
        parent_conversation_id: parent.map(str::to_string),
        turns: timestamps
            .iter()
            .enumerate()
            .map(|(index, timestamp_ms)| {
                turn(
                    *timestamp_ms,
                    if index == 0 { None } else { delay_ms },
                    &format!("{id} q{index}"),
                )
            })
            .collect(),
    }
}

#[test]
fn shared_recorded_content_compiles_restores_and_materializes_original_windows() {
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::segment_store::body_plan::RequestBody;
    use aiperf_workloads::dataset::model::SessionId;
    use aiperf_workloads::dataset::request::{ConversationSession, EndpointRequestMaterializer};
    use aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot;

    let mut source = conversation("trace", "trace", None, &[Some(0.0); 5], None);
    let first = vec![
        ChatMessage::plain("system", "sys"),
        ChatMessage::plain("user", "one"),
    ];
    source.turns[0].raw_messages = first.clone();
    source.turns[1].raw_messages = vec![ChatMessage::plain("assistant", "recorded")];
    source.turns[2].raw_messages = first.clone();
    source.turns[2].reset_context = true;
    source.turns[3].raw_messages = first;
    source.turns[3]
        .raw_messages
        .push(ChatMessage::plain("user", "next"));
    source.turns[3].reset_context = true;
    source.turns[4].raw_messages.clear();
    for (index, turn) in source.turns.iter_mut().enumerate() {
        turn.source_outer_idx = 17 + index as i64;
    }
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &[source],
        true,
        false,
        CacheBustTarget::WarmupIsolationFirstTurn,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns[0].message_program, turns[2].message_program);
    assert_eq!(turns[0].message_window.unwrap().first_turn, 0);
    assert_eq!(turns[2].message_window.unwrap().first_turn, 2);
    assert_eq!(turns[3].message_window, turns[4].message_window);
    assert_eq!(
        turns
            .iter()
            .map(|turn| turn.input_tokens.unwrap())
            .collect::<Vec<_>>(),
        [6, 14, 6, 10, 10],
    );
    assert_eq!(dataset.programs().len(), 4);
    let encoded = PreparedDatasetSnapshot::from_dataset(&dataset)
        .unwrap()
        .encode()
        .unwrap();
    let mut restored = PreparedDatasetSnapshot::decode(&encoded)
        .unwrap()
        .restore()
        .unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    restored
        .lower_programs(endpoint.as_ref(), "test-model")
        .unwrap();
    for (index, turn) in restored.conversations()[0].turns.iter().enumerate() {
        assert_eq!(
            turn.replay_source.as_ref().unwrap().outer_index,
            17 + index as i64
        );
    }
    let mut session =
        ConversationSession::new(Arc::new(restored), SessionId::from("trace")).unwrap();
    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
        for (index, expected) in [
            (0, vec!["sys", "one"]),
            (1, vec!["sys", "one", "recorded"]),
            (2, vec!["sys", "one"]),
            (3, vec!["sys", "one", "next"]),
            (4, vec!["sys", "one", "next"]),
        ] {
            session.seek_to(index).unwrap();
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "test-model",
                    phase,
                    &aiperf_core::model::exchange::endpoint::Overrides::new(),
                    None,
                )
                .unwrap();
            assert!(matches!(request.body, RequestBody::Views(_)));
            let body: serde_json::Value =
                serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            let actual: Vec<_> = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| message["content"].as_str().unwrap().to_owned())
                .collect();
            let mut expected: Vec<_> = expected.into_iter().map(str::to_owned).collect();
            if phase == CreditPhase::Warmup {
                expected[1] = format!("[warmup]\n\n{}", expected[1]);
            }
            assert_eq!(actual, expected);
        }
    }
}

/// Declare an overlap-SPAWN branch with an explicit recorded start on a turn.
fn spawn_overlap(turn: &mut ReconstructedTurn, branch_id: &str, child: &str, start_ms: f64) {
    turn.spawn_branch.push(SpawnBranch {
        branch_id: branch_id.into(),
        source_order: 0,
        child_session_ids: vec![child.into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(start_ms),
        overlaps_parent_issue: true,
    });
}

/// Gate a parent turn on a branch's children.
fn join_on(turn: &mut ReconstructedTurn, branch_id: &str, child: &str) {
    turn.join_prerequisite.push(JoinPrerequisite {
        branch_id: branch_id.into(),
        child_session_ids: vec![child.into()],
    });
}

/// Per-phase drive knobs for the harness.
#[derive(Clone, Default)]
struct Knobs {
    quota: Option<u32>,
    duration_s: Option<f64>,
    idle_cap_ms: Option<f64>,
    deadline_ms: Option<f64>,
    /// Phase request budget (production `total_expected_requests` stop).
    request_budget: Option<u64>,
    endpoint_cap: Option<u32>,
    ttft_ns: i64,
    itl_ns: i64,
    fail_turn: Option<(String, usize, ReplayTerminalStatus)>,
    delay_turn0: Option<(String, i64)>,
}

impl Knobs {
    /// 1 ms TTFT / 1 ms ITL warmup drive (cap-1 bodies complete in 1 ms).
    fn warmup() -> Self {
        Self {
            ttft_ns: 1_000_000,
            itl_ns: 1_000_000,
            ..Self::default()
        }
    }

    /// 10 s TTFT profiling: no resumed turn completes inside the window, so
    /// the duration deadline cancels pending issuance (the production agentic
    /// termination path) with exactly the initial resume dispatches observed.
    fn profiling(deadline_ms: f64) -> Self {
        Self {
            deadline_ms: Some(deadline_ms),
            ttft_ns: 10_000_000_000,
            itl_ns: 1_000_000_000,
            ..Self::default()
        }
    }
}

/// A canonical source fixture: full reconstructed conversations plus the
/// initial lane snapshot instant and the root draw order.
struct Fixture {
    conversations: Vec<ReconstructedConversation>,
    roots: Vec<String>,
    t_star_ms: f64,
}

impl Fixture {
    fn new(conversations: Vec<ReconstructedConversation>, roots: &[&str], t_star_ms: f64) -> Self {
        Self {
            conversations,
            roots: roots.iter().map(|root| (*root).to_string()).collect(),
            t_star_ms,
        }
    }

    /// Canonical tree specs plus the initial lane plan at `t_star_ms` (one
    /// lane per root; the recycle sampler continues past the initial draws).
    fn plan(&self) -> (Rc<Vec<TreeSpec>>, Arc<AgenticLanePlan>) {
        let trees = Rc::new(build_tree_specs(&self.conversations).unwrap());
        let index = CanonicalTraceIndex::build(&self.conversations).unwrap();
        let lanes = Arc::new(AgenticLanePlan {
            lanes: self
                .roots
                .iter()
                .map(|root| index.snapshot_at(root, self.t_star_ms).unwrap().unwrap())
                .collect(),
            recycle_roots: self.roots.clone(),
            sampler_draws: self.roots.len() as u64,
            loop_layout: None,
        });
        (trees, lanes)
    }

    /// A phase workload over a freshly compiled resident source.
    fn workload(
        &self,
        phase: AgenticPhase,
        target: CacheBustTarget,
        carrier: WarmupHandoffCarrier,
        knobs: &Knobs,
    ) -> Rc<AgenticReplayWorkload> {
        let (trees, lanes) = self.plan();
        let source = source(
            &self.conversations,
            target,
            &trees,
            &lanes,
            knobs.endpoint_cap,
        );
        Rc::new(
            AgenticReplayWorkload::new(
                source,
                AgenticReplayConfig {
                    phase,
                    system_idle_gap_cap_ms: knobs.idle_cap_ms,
                    burst_phase_starts: false,
                    benchmark_id: "bench".into(),
                    cache_bust_target: target,
                    trees,
                    concurrency: lanes.lanes.len(),
                    lanes,
                    cache_warmup_duration_s: knobs.duration_s,
                    warmup_requests_per_lane: knobs.quota,
                    max_tokens_override: (phase == AgenticPhase::Warmup).then_some(1),
                    warmup_handoff: carrier,
                    root_idle_gap_cap_seconds: None,
                },
            )
            .unwrap(),
        )
    }
}

/// Compile the canonical resident source for a fixture, validated against the
/// tree specs and lane plan it will drive.
fn source(
    conversations: &[ReconstructedConversation],
    target: CacheBustTarget,
    trees: &[TreeSpec],
    lanes: &AgenticLanePlan,
    endpoint_cap: Option<u32>,
) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
        true,
        false,
        target,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    validate_agentic_plan(&dataset, trees, lanes).unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                extra: endpoint_cap.map(|cap| {
                    serde_json::Map::from_iter([(
                        "max_completion_tokens".into(),
                        serde_json::json!(cap),
                    )])
                }),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

/// One scheduled phase plan: duration-bounded phases disable grace so the
/// deadline cancels pending issuance; unbounded phases drain under infinite
/// grace. Agentic phases own their dispatch timing (`enforce_stop = false`,
/// exactly as the lowering emits), and the workload's system-idle observer is
/// attached whenever the phase configures a cap.
fn phase_plan(
    workload: &Rc<AgenticReplayWorkload>,
    phase: AgenticPhase,
    knobs: &Knobs,
) -> ScheduledPhasePlan {
    let warmup = phase == AgenticPhase::Warmup;
    let deadline_ms = knobs.deadline_ms;
    let config = PhaseConfig::new(
        if warmup { "warmup" } else { "profiling" },
        if warmup {
            PhaseKind::Warmup
        } else {
            PhaseKind::Profiling
        },
        StopConfig {
            expected_duration_ns: deadline_ms.map(|ms| (ms * 1_000_000.0) as i64),
            total_expected_requests: knobs.request_budget,
            ..StopConfig::default()
        },
    )
    .with_grace_period(if deadline_ms.is_some() {
        GracePeriod::Disabled
    } else {
        GracePeriod::Infinite
    })
    .with_runtime_intervals(1_000_000, 1_000_000);
    let additional: Vec<Rc<dyn RequestObserver>> = Vec::new();
    let workload_handle: Rc<dyn Workload> = workload.clone();
    ScheduledPhasePlan::new(
        config,
        workload_handle,
        ScheduledAncillaryPolicies::default(),
    )
    .with_additional_observers(additional)
    // Production stop enforcement is REQUIRED for request-budgeted plans (the
    // budget must actually refuse issuance); timing-driven agentic phases keep
    // the lowering's enforce_stop=false.
    .with_enforce_stop(knobs.request_budget.is_some())
}

/// One SimClock + recording dispatcher pair driving phases to quiescence.
struct Harness {
    clock: Rc<SimClock>,
    dispatcher: Rc<SimDispatcher>,
}

impl Harness {
    fn new(knobs: &Knobs) -> Self {
        let clock = Rc::new(SimClock::new());
        let dispatcher = Rc::new(SimDispatcher {
            clock: clock.clone(),
            ttft_ns: knobs.ttft_ns,
            itl_ns: knobs.itl_ns,
            fail_turn: knobs.fail_turn.clone(),
            delay_turn0: knobs.delay_turn0.clone(),
            primer_completion_barrier: None,
            enrollment_probe: None,
            closed_sessions: RefCell::new(Vec::new()),
            seen: RefCell::new(Vec::new()),
        });
        Self { clock, dispatcher }
    }

    fn run(&self, plans: Vec<ScheduledPhasePlan>) -> Result<PhasedScheduledRunReport, String> {
        let clock = self.clock.clone();
        let clock_for_body = self.clock.clone();
        let dispatcher: Rc<dyn TurnDispatcher> = self.dispatcher.clone();
        let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
        let result = Rc::new(RefCell::new(None));
        let slot = result.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let run = run_scheduled_phases(
                plans,
                clock_for_body,
                dispatcher,
                observer,
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await;
            *slot.borrow_mut() = Some(run.map_err(|error| format!("{error:#}")));
        });
        assert!(!outcome.deadlocked, "agentic phase run must drain");
        Rc::try_unwrap(result).ok().unwrap().into_inner().unwrap()
    }

    /// Drive one real warmup-configured workload through the single-workload
    /// lifecycle wrapper (`run_scheduled_workload`). A warmup-only scenario is
    /// not a benchmark — the orchestrator requires a profiling phase — so the
    /// wrapper supplies one profiling-kind lifecycle around the workload while
    /// the workload keeps its warmup configuration (primers, quota pressure,
    /// handoff publish are unchanged). Its infinite grace matches the warmup
    /// knobs' policy (warmup runs here never set a duration deadline).
    ///
    /// Restricted fixture scope, documented honestly: the wrapper exposes no
    /// request-observer hook, so the workload's `SystemIdleObserver` is not
    /// attached to the phase on this path even though its arrival/terminal
    /// callbacks feed the live idle gate in production. No current scenario's
    /// dispatch depends on that gate: baseline primers take the system idle
    /// cap from the workload config at schedule build, and the pressure/quota
    /// scenarios dispatch back-to-back with no idle window to release. A
    /// scenario that needs live idle enforcement belongs on the phased runner
    /// with a valid multi-phase plan.
    fn run_warmup_workload(
        &self,
        workload: &Rc<AgenticReplayWorkload>,
        knobs: &Knobs,
    ) -> Result<ScheduledRunReport, String> {
        let clock_for_body = self.clock.clone();
        let dispatcher: Rc<dyn TurnDispatcher> = self.dispatcher.clone();
        let stop = StopConfig {
            expected_duration_ns: knobs.deadline_ms.map(|ms| (ms * 1_000_000.0) as i64),
            total_expected_requests: knobs.request_budget,
            ..StopConfig::default()
        };
        let enforce_stop = knobs.request_budget.is_some();
        let result = Rc::new(RefCell::new(None));
        let slot = result.clone();
        let outcome = drive_sim(self.clock.clone(), move |_handle| async move {
            let run = run_scheduled_workload(
                workload.clone(),
                clock_for_body,
                0,
                dispatcher,
                stop,
                enforce_stop,
            )
            .await;
            *slot.borrow_mut() = Some(run.map_err(|error| format!("{error:#}")));
        });
        assert!(!outcome.deadlocked, "agentic warmup run must drain");
        Rc::try_unwrap(result).ok().unwrap().into_inner().unwrap()
    }

    fn seen(&self) -> Vec<Seen> {
        self.dispatcher.seen.borrow().clone()
    }
}

/// Drive one real phase of the canonical workload under a fresh SimClock and
/// return the raw dispatch stream plus the phase-run result.
fn run_phase(
    fixture: &Fixture,
    phase: AgenticPhase,
    target: CacheBustTarget,
    carrier: WarmupHandoffCarrier,
    knobs: &Knobs,
) -> (Vec<Seen>, Result<ScheduledRunReport, String>) {
    let workload = fixture.workload(phase, target, carrier, knobs);
    let harness = Harness::new(knobs);
    let result = if phase == AgenticPhase::Warmup {
        harness.run_warmup_workload(&workload, knobs)
    } else {
        let report = harness.run(vec![phase_plan(&workload, phase, knobs)]);
        if let Ok(report) = &report {
            // Aggregate report assertions (production surface): exactly one
            // phase report for the single-phase run.
            assert_eq!(report.reports.len(), 1, "one phase report per run");
        }
        report.map(|mut report| {
            report
                .reports
                .pop()
                .expect("one phase report per run")
                .report
        })
    };
    if let Ok(report) = &result {
        assert!(
            !report.turns.is_empty(),
            "the {phase:?} phase produced timing records"
        );
    }
    (harness.seen(), result)
}

/// Native identity fixture: raw request/session/root identities are retained.
/// On an intentional change, inspect the printed JSON, update the owning fixture,
/// commit it, and rerun. No UUID normalization or oracle-equivalence is claimed.
fn assert_identity_golden(name: &str, warmup: &[Seen], profiling: &[Seen], expected: &str) {
    let rows = |seen: &[Seen]| {
        seen.iter().map(|s| serde_json::json!({
        "request_id": s.request_id,
        "conversation_id": s.conversation_id,
        "session_id": s.correlation_id,
        "root_id": s.root_id,
        "parent_id": s.parent_id,
        "turn_index": s.turn_index,
        "dispatch_ms": s.dispatch_ms,
        "max_output_tokens": s.max_output_tokens,
        "request_body": serde_json::from_slice::<serde_json::Value>(&s.request_wire).unwrap(),
    })).collect::<Vec<_>>()
    };
    let actual = serde_json::json!({
        "_copyright": "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "_license": "SPDX-License-Identifier: Apache-2.0",
        "fixture_kind": "native-identity-golden",
        "warmup": rows(warmup),
        "profiling": rows(profiling),
    });
    let expected: serde_json::Value = serde_json::from_str(expected).unwrap();
    if actual != expected {
        eprintln!("IDENTITY_GOLDEN_{name}={actual}");
    }
    assert_eq!(actual, expected, "native identity fixture {name}");
}

/// Authored extras survive pressure caps and the profiling handoff on real wires.
#[test]
fn extra_owned_output_caps_survive_pressure_and_profiling_dispatch() {
    for cap in [3, 4] {
        for target in [
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::WarmupIsolationFirstTurn,
        ] {
            let fixture = Fixture::new(
                vec![conversation(
                    "extra-cap",
                    "extra-cap",
                    None,
                    &[Some(0.0), Some(100.0), Some(200.0), Some(300.0)],
                    Some(100.0),
                )],
                &["extra-cap"],
                0.0,
            );
            let carrier = new_warmup_handoff_carrier();
            let warmup = Knobs {
                quota: Some(2),
                endpoint_cap: Some(cap),
                ..Knobs::warmup()
            };
            let (pressure, result) = run_phase(
                &fixture,
                AgenticPhase::Warmup,
                target,
                carrier.clone(),
                &warmup,
            );
            result.unwrap();
            assert_eq!(pressure.len(), 2, "cap={cap}, target={target:?}");
            for (index, request) in pressure.iter().enumerate() {
                assert_eq!(request.turn_index, index);
                assert_eq!(request.body_max_tokens, Some(u64::from(cap)));
                assert_eq!(request.max_output_tokens, cap as usize);
                let wire: serde_json::Value =
                    serde_json::from_slice(&request.request_wire).unwrap();
                assert_eq!(wire["max_completion_tokens"], cap);
                assert!(!wire["messages"].as_array().unwrap().is_empty());
            }
            let profiling = Knobs {
                endpoint_cap: Some(cap),
                request_budget: Some(1),
                ..Knobs::profiling(20.0)
            };
            let (resumed, result) = run_phase(
                &fixture,
                AgenticPhase::Profiling,
                target,
                carrier,
                &profiling,
            );
            result.unwrap();
            assert_eq!(resumed.len(), 1, "cap={cap}, target={target:?}");
            assert_eq!(resumed[0].turn_index, 2);
            assert_eq!(resumed[0].correlation_id, pressure[0].correlation_id);
            assert_eq!(resumed[0].body_max_tokens, Some(u64::from(cap)));
            assert_eq!(resumed[0].max_output_tokens, cap as usize);
        }
    }
}

/// Read the published warmup handoff (between phases, before profiling
/// consumes it).
fn published_handoff(carrier: &WarmupHandoffCarrier) -> WarmupHandoff {
    carrier
        .lock()
        .unwrap()
        .clone()
        .expect("warmup published the handoff")
}

/// One batched-enrollment scenario: a request-budget stop interrupts real
/// enrollment with a wholly unarmed tail join, while a due ready request
/// already progresses before the tail. With `observe`, the enrollment probe is
/// bound to the workload's arming latch and the first-dispatch ordering is
/// returned (true = the first issue preceded arming completion).
fn batch_enrollment_case(ready_roots: usize, observe: bool) -> Option<bool> {
    let mut roots = (0..ready_roots)
        .map(|index| format!("ready-{index:04}"))
        .collect::<Vec<_>>();
    let mut conversations = roots
        .iter()
        .map(|id| conversation(id, id, None, &[Some(0.0), Some(10.0)], Some(10.0)))
        .collect::<Vec<_>>();
    let mut parent = conversation(
        "joined-root",
        "joined-root",
        None,
        &[Some(0.0), Some(50.0)],
        Some(10.0),
    );
    spawn_overlap(&mut parent.turns[0], "tail-branch", "tail-child", 0.0);
    join_on(&mut parent.turns[1], "tail-branch", "tail-child");
    conversations.push(parent);
    conversations.push(conversation(
        "joined-root",
        "tail-child",
        Some("joined-root"),
        &[Some(0.0), Some(100.0)],
        Some(10.0),
    ));
    roots.push("joined-root".into());
    let root_refs = roots.iter().map(String::as_str).collect::<Vec<_>>();
    let fixture = Fixture::new(conversations, &root_refs, 5.0);
    let knobs = Knobs {
        request_budget: Some(1),
        ..Knobs::warmup()
    };
    let mut harness = Harness::new(&knobs);
    let probe = Rc::new(EnrollmentProbe::default());
    if observe {
        Rc::get_mut(&mut harness.dispatcher)
            .unwrap()
            .enrollment_probe = Some(probe.clone());
    }
    let builds = Rc::new(RefCell::new(Vec::new()));
    let (trees, lanes) = fixture.plan();
    let workload = Rc::new(
        AgenticReplayWorkload::new(
            Box::new(PrimerCostSource {
                inner: source(
                    &fixture.conversations,
                    CacheBustTarget::None,
                    &trees,
                    &lanes,
                    None,
                ),
                clock: harness.clock.clone(),
                cost_ns: 0,
                builds: builds.clone(),
                failure: None,
            }),
            AgenticReplayConfig {
                phase: AgenticPhase::Profiling,
                system_idle_gap_cap_ms: None,
                burst_phase_starts: false,
                benchmark_id: "batch-boundary".into(),
                cache_bust_target: CacheBustTarget::None,
                trees,
                concurrency: lanes.lanes.len(),
                lanes,
                cache_warmup_duration_s: None,
                warmup_requests_per_lane: None,
                max_tokens_override: None,
                warmup_handoff: new_warmup_handoff_carrier(),
                root_idle_gap_cap_seconds: None,
            },
        )
        .unwrap(),
    );
    if observe {
        *probe.workload.borrow_mut() = Some(Rc::downgrade(&workload));
    }
    harness
        .run(vec![phase_plan(&workload, AgenticPhase::Profiling, &knobs)])
        .unwrap();
    assert_eq!(harness.seen().len(), 1);
    assert!(harness.seen()[0].conversation_id.starts_with("ready-"));
    assert_eq!(*builds.borrow(), vec![1], "unenrolled tail never builds");
    let stats = workload.branch_stats_snapshot().unwrap();
    assert_eq!(stats.children_truncated, 1);
    assert_eq!(stats.children_completed, 0);
    assert_eq!(stats.parents_suspended, 1);
    assert_eq!(stats.parents_resumed, 0);
    assert_eq!(stats.joins_suppressed, 1);
    observe.then(|| probe.first_before_armed.get().unwrap())
}

/// The ordering observation reads the driver's frontier-armed latch through the
/// workload, not the log event: the latch is set by the driver itself, so the
/// observation does not depend on tracing delivery at all.
#[test]
fn profiling_batch_enrollment_stops_with_cutoff_custody() {
    for ready_roots in [1, 4096] {
        assert_eq!(
            batch_enrollment_case(ready_roots, true),
            Some(false),
            "due members issue inline, but budget=1 stops arming at index 1 before any cooperative yield; backend dispatch is observed after the frontier latch"
        );
    }
}

/// Child-isolated for a fresh callsite registry:
/// with tracing's global default set to a never-interested dispatcher (the
/// frontier-armed event is then dropped at the callsite's cached interest), the
/// latch-based ordering observation must still read the single-root arm as
/// armed-before-first-issue. Registering a dispatch rebuilds the cache and
/// `Interest::and` heals a poisoned entry, so the drop cannot be reproduced
/// deterministically: this pin proves channel independence, not a specific
/// scheduling interleaving.
#[test]
fn profiling_frontier_ordering_observation_ignores_callsite_poisoning() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::profiling_frontier_ordering_observation_ignores_callsite_poisoning"
        ),
        &[],
    ) {
        return;
    }
    // No usable dispatcher: registering the no-op global rebuilds the
    // callsite interest cache with Interest::never, so the armed event is
    // dropped at the macro gate — a log-event-based observation would see
    // nothing at all. A plain run exercises the armed event in that state…
    let _dark = tracing::subscriber::set_global_default(tracing::subscriber::NoSubscriber::new());
    assert_eq!(batch_enrollment_case(1, false), None);
    // …and the latch observation still reads arming-before-first-issue.
    assert_eq!(batch_enrollment_case(1, true), Some(false));
}

/// Initial and live joins retain recorded windows and phase-local body bindings
/// through real warmup handoff, child completion, and same-session continuation.
#[test]
fn waiting_joins_preserve_dispatched_recorded_bodies_after_warmup() {
    use aiperf_workloads::agentx::replay_dependencies::{
        RecordedTurnInterval, ReplayTurnKey, infer_cross_stream_predecessors,
        weka_replay_dependency_scope,
    };

    for (target, live_continuation) in [
        (CacheBustTarget::FirstTurnPrefix, false),
        (CacheBustTarget::FirstTurnPrefix, true),
        (CacheBustTarget::WarmupIsolationFirstTurn, false),
        (CacheBustTarget::WarmupIsolationFirstTurn, true),
    ] {
        let mut root = conversation(
            "root",
            "root",
            None,
            &[Some(0.0), Some(50.0), Some(60.0)],
            Some(10.0),
        );
        root.turns[0].raw_messages = vec![
            ChatMessage::plain("system", "SYS"),
            ChatMessage::plain("user", "Q0"),
        ];
        root.turns[1].raw_messages = vec![
            ChatMessage::plain("system", "SYS"),
            ChatMessage::plain("user", "Q0"),
            ChatMessage::plain("assistant", "RECORDED_A0"),
            ChatMessage::plain("user", "Q1"),
        ];
        root.turns[1].reset_context = true;
        root.turns[2].raw_messages = vec![
            ChatMessage::plain("assistant", "RECORDED_A1"),
            ChatMessage::plain("user", "Q2"),
        ];
        for (turn, (outer, cap)) in root.turns.iter_mut().zip([(401, 4), (409, 7), (417, 9)]) {
            turn.source_outer_idx = outer;
            turn.max_tokens = cap;
        }
        spawn_overlap(&mut root.turns[0], "branch", "child", 0.0);
        let joined_index = if live_continuation { 2 } else { 1 };
        if live_continuation {
            // The joined parent follows the child's recorded completion; the
            // reverse order would infer a dependency cycle, not a live join.
            root.turns[2].timestamp_ms = Some(120.0);
        }
        join_on(&mut root.turns[joined_index], "branch", "child");
        let mut child = conversation(
            "root",
            "child",
            Some("root"),
            &[
                Some(0.0),
                Some(if live_continuation { 100.0 } else { 20.0 }),
            ],
            Some(10.0),
        );
        child.turns[1].max_tokens = 5;
        child.turns[1].source_outer_idx = 509;
        let fixture = Fixture::new(vec![root, child], &["root"], 5.0);
        if live_continuation {
            let (trees, _) = fixture.plan();
            let tree = &trees[0];
            assert_eq!(
                weka_replay_dependency_scope("root", &tree.root),
                weka_replay_dependency_scope("child", &tree.root)
            );
            let intervals: Vec<_> = tree
                .recorded_intervals
                .iter()
                .map(|interval| RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: interval.template_id.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: interval.template_id.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                })
                .collect();
            let predecessors = infer_cross_stream_predecessors(&intervals);
            let parent = ReplayTurnKey {
                conversation_id: "root".into(),
                turn_index: 2,
            };
            let child = ReplayTurnKey {
                conversation_id: "child".into(),
                turn_index: 1,
            };
            assert!(predecessors[&parent].contains(&child));
            assert!(!predecessors[&child].contains(&parent));
        }
        let carrier = new_warmup_handoff_carrier();
        let (warmup, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            target,
            carrier.clone(),
            &Knobs::warmup(),
        );
        result.unwrap();
        assert_eq!(warmup.len(), 2);
        assert!(
            warmup
                .iter()
                .all(|turn| { turn.max_output_tokens == 1 && turn.body_max_tokens == Some(1) })
        );
        let handoff = published_handoff(&carrier);
        let tree = &handoff.lanes[&0];
        assert_eq!(tree.members[0].next_turn_index, 1);
        assert_eq!(tree.members[1].next_turn_index, 1);
        assert_eq!(tree.members[0].waiting_on_children, !live_continuation);
        let (seen, result) = run_phase(
            &fixture,
            AgenticPhase::Profiling,
            target,
            carrier,
            &Knobs {
                request_budget: Some(3),
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(
            seen.len(),
            3,
            "{target:?}, live={live_continuation}: {seen:?}"
        );
        let (child_index, first_root_index) = if live_continuation { (1, 0) } else { (0, 1) };
        let child = &seen[child_index];
        assert_eq!(child.conversation_id, "child");
        assert_eq!(child.turn_index, 1);
        assert_eq!(child.max_output_tokens, 5);
        assert_eq!(child.body_max_tokens, Some(5));
        assert_eq!(child.correlation_id, tree.members[1].session_uuid);
        assert_eq!(
            child.parent_id.as_deref(),
            Some(tree.members[0].session_uuid.as_str())
        );
        assert_eq!(child.root_id.as_deref(), Some(tree.root_uuid.as_str()));
        assert_eq!(child.agent_depth, 1);
        let prefix = match target {
            CacheBustTarget::FirstTurnPrefix => {
                format!("[rid:{}]\n\n", tree.marker_hex.as_ref().unwrap())
            }
            CacheBustTarget::WarmupIsolationFirstTurn => String::new(),
            _ => unreachable!(),
        };
        for (turn, index, outer, cap) in
            [(&seen[first_root_index], 1, 409, 7), (&seen[2], 2, 417, 9)]
        {
            assert_eq!(turn.conversation_id, "root");
            assert_eq!(turn.turn_index, index);
            assert_eq!(turn.correlation_id, tree.members[0].session_uuid);
            assert_eq!(turn.root_id.as_deref(), Some(tree.root_uuid.as_str()));
            assert!(turn.parent_id.is_none());
            assert_eq!(turn.agent_depth, 0);
            assert_eq!(turn.max_output_tokens, cap);
            assert_eq!(turn.body_max_tokens, Some(cap as u64));
            assert_eq!(turn.source_kind.as_deref(), Some("weka_main"));
            assert_eq!(
                turn.replay_source,
                Some(aiperf_core::model::exchange::replay_source::ReplaySource {
                    trace_id: "trace".into(),
                    outer_index: outer,
                    inner_index: None,
                    kind: "weka_main".into(),
                })
            );
            let body: serde_json::Value = serde_json::from_slice(&turn.request_wire).unwrap();
            let mut expected = vec![
                serde_json::json!({"role": "system", "content": "SYS"}),
                serde_json::json!({"role": "user", "content": format!("{prefix}Q0")}),
                serde_json::json!({"role": "assistant", "content": "RECORDED_A0"}),
                serde_json::json!({"role": "user", "content": "Q1"}),
            ];
            if index == 2 {
                expected.extend([
                    serde_json::json!({"role": "assistant", "content": "RECORDED_A1"}),
                    serde_json::json!({"role": "user", "content": "Q2"}),
                ]);
            }
            assert_eq!(body["messages"], serde_json::Value::Array(expected));
            let wire = std::str::from_utf8(&turn.request_wire).unwrap();
            assert!(
                !wire.contains("reply-"),
                "generated replies must not replace recorded history"
            );
            assert!(!wire.contains("[warmup]"));
            match target {
                CacheBustTarget::FirstTurnPrefix => {
                    assert_eq!(turn.cache_bust_marker.as_deref(), Some(prefix.as_str()));
                    assert_eq!(turn.cache_bust_target.as_deref(), Some("first_turn_prefix"));
                    assert_eq!(wire.matches("[rid:").count(), 1);
                }
                CacheBustTarget::WarmupIsolationFirstTurn => {
                    assert!(turn.cache_bust_marker.is_none());
                    assert!(turn.cache_bust_target.is_none());
                }
                _ => unreachable!(),
            }
        }
        if live_continuation {
            assert!(child.dispatch_ms > seen[first_root_index].dispatch_ms + 5.0);
            // Cap5 at TTFT1ms/ITL1ms completes exactly five milliseconds
            // after dispatch; releasing at that same instant is valid.
            assert!(seen[2].dispatch_ms >= child.dispatch_ms + 5.0);
        } else {
            assert!(seen[first_root_index].dispatch_ms > child.dispatch_ms + 5.0);
            assert!(seen[2].dispatch_ms > seen[first_root_index].dispatch_ms);
        }
    }
}

/// Profiling setup consumes the logical handoff once, without opening the
/// runtime ledger or issuing a request; execute retains the resumed cursor.
#[test]
fn profiling_setup_prepares_handoff_before_phase_execution() {
    let fixture = Fixture::new(
        vec![conversation(
            "trace",
            "trace",
            None,
            &[Some(0.0), Some(10.0), Some(20.0), Some(30.0)],
            None,
        )],
        &["trace"],
        5.0,
    );
    let carrier = new_warmup_handoff_carrier();
    let (_, warmup) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            quota: Some(1),
            ..Knobs::warmup()
        },
    );
    warmup.unwrap();
    assert!(carrier.lock().unwrap().is_some());
    let knobs = Knobs::profiling(5.0);
    let workload = fixture.workload(
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &knobs,
    );
    let setup_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    setup_runtime.block_on(workload.setup()).unwrap();
    assert!(carrier.lock().unwrap().is_none());
    assert!(workload.branch_stats_snapshot().is_none());
    setup_runtime.block_on(workload.setup()).unwrap();
    assert!(carrier.lock().unwrap().is_none());
    drop(setup_runtime);

    let harness = Harness::new(&knobs);
    assert!(harness.seen().is_empty());
    harness
        .run(vec![phase_plan(&workload, AgenticPhase::Profiling, &knobs)])
        .unwrap();
    let seen = harness.seen();
    assert!(!seen.is_empty());
    assert_eq!(seen[0].turn_index, 2);
    assert_dispatch_ms(seen[0].dispatch_ms, 0.0, "prepared profiling frontier");
}

/// Initial requests after cutoff must not consume the earlier lane's sending
/// window through eager construction, even with an expensive native backend.
#[test]
fn profiling_does_not_construct_initial_requests_beyond_cutoff() {
    for cost_ns in [0, 3_908_000_000] {
        let fixture = Fixture::new(
            vec![
                conversation("a", "a", None, &[Some(0.0), Some(100.0), Some(200.0)], None),
                conversation(
                    "b",
                    "b",
                    None,
                    &[Some(0.0), Some(50.0), Some(6_200.0)],
                    None,
                ),
            ],
            &["a", "b"],
            150.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let (_, warmup) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs::warmup(),
        );
        warmup.unwrap();
        let knobs = Knobs::profiling(5_000.0);
        let harness = Harness::new(&knobs);
        let (trees, lanes) = fixture.plan();
        let builds = Rc::new(RefCell::new(Vec::new()));
        let prepared_source = PrimerCostSource {
            inner: source(
                &fixture.conversations,
                CacheBustTarget::FirstTurnPrefix,
                &trees,
                &lanes,
                None,
            ),
            clock: harness.clock.clone(),
            cost_ns,
            builds: builds.clone(),
            failure: None,
        };
        let workload = Rc::new(
            AgenticReplayWorkload::new(
                Box::new(prepared_source),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "bench".into(),
                    cache_bust_target: CacheBustTarget::FirstTurnPrefix,
                    trees,
                    concurrency: lanes.lanes.len(),
                    lanes,
                    cache_warmup_duration_s: None,
                    warmup_requests_per_lane: None,
                    max_tokens_override: None,
                    warmup_handoff: carrier,
                    root_idle_gap_cap_seconds: None,
                },
            )
            .unwrap(),
        );
        let report = harness
            .run(vec![phase_plan(&workload, AgenticPhase::Profiling, &knobs)])
            .unwrap();
        assert_eq!(report.phases[0].start_ns, Some(0));
        assert_eq!(report.phases[0].sent_end_ns, Some(5_000_000_000));
        assert_eq!(
            *builds.borrow(),
            vec![2],
            "only the due lane may construct a body"
        );
        let seen = harness.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].conversation_id, "a");
        assert_eq!(seen[0].turn_index, 2);
        assert_dispatch_ms(
            seen[0].dispatch_ms,
            cost_ns as f64 / 1_000_000.0,
            "initial body cost only",
        );
        assert_eq!(harness.dispatcher.closed_sessions.borrow().len(), 2);
    }
}

/// The first synchronous credit must not wait for another lane's request
/// construction, even when both initial timers have the same target.
#[test]
fn profiling_initial_credit_precedes_peer_body_construction() {
    for (late_ms, cost_ns, expected_credits, expected_builds) in [
        (200.0, 0, 2, 2),
        (6_200.0, 3_908_000_000, 1, 1),
        (201.0, 6_000_000_000, 0, 1),
    ] {
        let fixture = Fixture::new(
            vec![
                conversation("a", "a", None, &[Some(0.0), Some(100.0), Some(200.0)], None),
                conversation(
                    "b",
                    "b",
                    None,
                    &[Some(0.0), Some(50.0), Some(late_ms)],
                    None,
                ),
            ],
            &["a", "b"],
            150.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let (_, warmup) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs::warmup(),
        );
        warmup.unwrap();
        let clock = Rc::new(SimClock::new());
        let builds = Rc::new(RefCell::new(Vec::new()));
        let (trees, lanes) = fixture.plan();
        let prepared_source = PrimerCostSource {
            inner: source(
                &fixture.conversations,
                CacheBustTarget::FirstTurnPrefix,
                &trees,
                &lanes,
                None,
            ),
            clock: clock.clone(),
            cost_ns,
            builds: builds.clone(),
            failure: (expected_credits == 0).then_some(PrimerPreparationFailure::Build),
        };
        let workload = Rc::new(
            AgenticReplayWorkload::new(
                Box::new(prepared_source),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "bench".into(),
                    cache_bust_target: CacheBustTarget::FirstTurnPrefix,
                    trees,
                    concurrency: lanes.lanes.len(),
                    lanes,
                    cache_warmup_duration_s: None,
                    warmup_requests_per_lane: None,
                    max_tokens_override: None,
                    warmup_handoff: carrier,
                    root_idle_gap_cap_seconds: None,
                },
            )
            .unwrap(),
        );
        let (reports_tx, reports_rx) = tokio::sync::mpsc::unbounded_channel();
        let dispatcher = Rc::new(BuildCountingCreditTransport {
            clock: clock.clone(),
            builds: builds.clone(),
            credits: RefCell::new(Vec::new()),
            closed: RefCell::new(Vec::new()),
            reports_tx,
            reports_rx: RefCell::new(reports_rx),
        });
        let plans = vec![
            phase_plan(
                &workload,
                AgenticPhase::Profiling,
                &Knobs::profiling(5_000.0),
            )
            .with_credit_dispatch(true),
        ];
        let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher.clone();
        let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
        let result = Rc::new(RefCell::new(None));
        let result_slot = result.clone();
        let clock_for_run = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            *result_slot.borrow_mut() = Some(
                run_scheduled_phases(
                    plans,
                    clock_for_run,
                    dispatcher_dyn,
                    observer,
                    aiperf_results::metrics::native_report_observer_factory(),
                )
                .await,
            );
        });
        assert!(!outcome.deadlocked);
        let report = result.borrow_mut().take().unwrap().unwrap();
        assert_eq!(report.phases[0].start_ns, Some(0));
        assert_eq!(report.phases[0].expected_duration_ns, Some(5_000_000_000));
        if cost_ns < 5_000_000_000 {
            assert_eq!(report.phases[0].sent_end_ns, Some(5_000_000_000));
        }
        let credits = dispatcher.credits.borrow();
        assert_eq!(credits.len(), expected_credits);
        if let Some(first) = credits.first() {
            assert_eq!(first.1, 1, "first credit precedes every peer build");
            assert_eq!(first.2, cost_ns);
        }
        assert_eq!(builds.borrow().len(), expected_builds);
        assert_eq!(dispatcher.closed.borrow().len(), 2);
    }
}

/// Slow logical setup must precede the actual phase epoch, without shortening
/// its five-second budget or compressing the resumed lanes' authored offsets.
#[test]
fn profiling_setup_delay_preserves_full_duration_and_dispatch_offsets() {
    struct DelayedSetup {
        inner: Rc<AgenticReplayWorkload>,
        clock: Rc<SimClock>,
        carrier: WarmupHandoffCarrier,
    }

    #[async_trait(?Send)]
    impl Workload for DelayedSetup {
        fn name(&self) -> &'static str {
            self.inner.name()
        }

        async fn setup(&self) -> anyhow::Result<()> {
            self.inner.setup().await?;
            assert!(self.carrier.lock().unwrap().is_none());
            assert!(self.inner.branch_stats_snapshot().is_none());
            self.clock.clone().sleep(3_908_000_000).await;
            Ok(())
        }

        fn session_stats_contract(&self) -> aiperf_workloads::timing::phase::SessionStatsContract {
            self.inner.session_stats_contract()
        }

        async fn execute(
            &self,
            runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
        ) -> anyhow::Result<()> {
            self.inner.execute(runtime).await
        }

        fn on_sending_complete(&self) {
            self.inner.on_sending_complete();
        }

        fn on_phase_complete(&self) {
            self.inner.on_phase_complete();
        }

        fn branch_stats_snapshot(
            &self,
        ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
            self.inner.branch_stats_snapshot()
        }
    }

    let fixture = Fixture::new(
        vec![
            conversation(
                "early",
                "early",
                None,
                &[Some(0.0), Some(10.0), Some(20.0), Some(30.0)],
                None,
            ),
            conversation(
                "late",
                "late",
                None,
                &[Some(0.0), Some(40.0), Some(80.0), Some(120.0)],
                None,
            ),
        ],
        &["early", "late"],
        5.0,
    );
    let carrier = new_warmup_handoff_carrier();
    let (_, warmup) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            quota: Some(1),
            ..Knobs::warmup()
        },
    );
    warmup.unwrap();
    let knobs = Knobs::profiling(5_000.0);
    let workload = fixture.workload(
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &knobs,
    );
    let harness = Harness::new(&knobs);
    let mut plan = phase_plan(&workload, AgenticPhase::Profiling, &knobs);
    plan.workload = Rc::new(DelayedSetup {
        inner: workload,
        clock: harness.clock.clone(),
        carrier,
    });
    let report = harness.run(vec![plan]).unwrap();
    let phase = &report.phases[0];
    assert_eq!(phase.start_ns, Some(3_908_000_000));
    assert_eq!(phase.expected_duration_ns, Some(5_000_000_000));
    assert_eq!(phase.sent_end_ns, Some(8_908_000_000));
    let seen = harness.seen();
    assert_eq!(seen.len(), 2);
    for (id, expected_ms) in [("early", 3_908.0), ("late", 3_968.0)] {
        let turn = seen.iter().find(|turn| turn.conversation_id == id).unwrap();
        assert_dispatch_ms(turn.dispatch_ms, expected_ms, "uncompressed resumed offset");
        assert_eq!(turn.turn_index, 2);
        assert_eq!(turn.max_output_tokens, 4);
        assert_eq!(turn.body_max_tokens, Some(4));
    }
}

/// The 12-hex session digest inside a rendered `[rid:<hex>]` marker.
fn rid_digest(content: &str) -> Option<&str> {
    let start = content.find("[rid:")? + "[rid:".len();
    content.get(start..start + 12)
}

#[track_caller]
fn assert_dispatch_ms(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "{what}: expected dispatch at {expected} ms, got {actual}"
    );
}

/// Rootless pressure must issue admitted subagent starts at zero idle without
/// waiting for future turns of the main trace or another captured subagent.
/// The negative control uses genuine main-worker identities and must retain
/// those same interval barriers. Tree ownership is identical in both cases.
#[test]
fn pressure_rootless_admitted_starts_use_captured_agent_interval_scopes() {
    for independent_agents in [false, true] {
        let flat_id = "trace::fa:009";
        let a_id = if independent_agents {
            "trace::sa:a"
        } else {
            "trace::fa:100"
        };
        let b_id = if independent_agents {
            "trace::sa:b"
        } else {
            "trace::fa:101"
        };
        let mut root = conversation("trace", "trace", None, &[Some(0.0)], None);
        for (source_order, (id, start_ms)) in [(flat_id, 1.0), (a_id, 35.0), (b_id, 37.0)]
            .into_iter()
            .enumerate()
        {
            root.turns[0].spawn_branch.push(SpawnBranch {
                branch_id: format!("trace:spawn:{source_order}"),
                source_order,
                child_session_ids: vec![id.into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(start_ms),
                overlaps_parent_issue: false,
            });
        }
        let fixture = Fixture::new(
            vec![
                root,
                conversation(
                    "trace",
                    flat_id,
                    Some("trace"),
                    &[Some(1.0), Some(10.0), Some(20.0), Some(30.0), Some(40.0)],
                    Some(10.0),
                ),
                conversation(
                    "trace",
                    a_id,
                    Some("trace"),
                    &[Some(35.0), Some(50.0)],
                    Some(15.0),
                ),
                conversation(
                    "trace",
                    b_id,
                    Some("trace"),
                    &[Some(37.0), Some(60.0)],
                    Some(23.0),
                ),
            ],
            &["trace"],
            5.0,
        );
        let (_, lanes) = fixture.plan();
        let snapshot = &lanes.lanes[0];
        assert_eq!(snapshot.completed_prefixes["trace"], 1);
        assert_eq!(snapshot.members.len(), 3, "rootless live member set");
        assert!(
            snapshot
                .members
                .iter()
                .all(|member| member.agent_depth == 1)
        );
        for id in [a_id, b_id] {
            assert_eq!(
                snapshot
                    .members
                    .iter()
                    .find(|member| member.template_id == id)
                    .unwrap()
                    .next_turn_index,
                0,
                "future child admitted by its completed root declaration"
            );
        }
        let (seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            new_warmup_handoff_carrier(),
            &Knobs {
                quota: Some(3),
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(seen.len(), 4, "one primer plus three pressure requests");
        let primer = seen
            .iter()
            .find(|turn| turn.conversation_id == flat_id && turn.turn_index == 0)
            .unwrap();
        let first_pressure = seen
            .iter()
            .find(|turn| turn.conversation_id == flat_id && turn.turn_index == 1)
            .unwrap();
        assert_dispatch_ms(
            first_pressure.dispatch_ms,
            primer.dispatch_ms + 1.0,
            "pressure begins after the primer returns",
        );
        if independent_agents {
            for id in [a_id, b_id] {
                let start = seen
                    .iter()
                    .find(|turn| turn.conversation_id == id && turn.turn_index == 0)
                    .unwrap();
                assert_dispatch_ms(
                    start.dispatch_ms,
                    first_pressure.dispatch_ms,
                    "independent captured agent starts at pressure activation",
                );
                assert_eq!(start.root_id, first_pressure.root_id);
            }
            assert!(
                !seen
                    .iter()
                    .any(|turn| { turn.conversation_id == flat_id && turn.turn_index > 1 })
            );
        } else {
            assert!(seen.iter().all(|turn| turn.conversation_id == flat_id));
            assert_eq!(
                seen.iter().map(|turn| turn.turn_index).collect::<Vec<_>>(),
                [0, 1, 2, 3],
                "main-worker starts still wait for flat turn 3 to complete"
            );
        }
    }
}

/// Splitting captured agents must not split worker chains belonging to ONE
/// subagent: its worker's first turn still waits for that agent's frontier.
#[test]
fn pressure_keeps_subagent_worker_interval_barriers() {
    let agent_id = "trace::sa:a";
    let worker_id = "trace::sa:a:fa:000";
    let mut root = conversation("trace", "trace", None, &[Some(0.0)], None);
    for (source_order, (id, start_ms)) in [(agent_id, 10.0), (worker_id, 30.0)]
        .into_iter()
        .enumerate()
    {
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: format!("trace:spawn:{source_order}"),
            source_order,
            child_session_ids: vec![id.into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(start_ms),
            overlaps_parent_issue: false,
        });
    }
    let fixture = Fixture::new(
        vec![
            root,
            conversation(
                "trace",
                agent_id,
                Some("trace"),
                &[Some(10.0), Some(20.0), Some(40.0)],
                Some(10.0),
            ),
            conversation(
                "trace",
                worker_id,
                Some("trace"),
                &[Some(30.0), Some(50.0)],
                Some(20.0),
            ),
        ],
        &["trace"],
        15.0,
    );
    let (seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        new_warmup_handoff_carrier(),
        &Knobs {
            quota: Some(2),
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert_eq!(seen.len(), 3, "one primer plus two pressure requests");
    let agent = seen
        .iter()
        .find(|turn| turn.conversation_id == agent_id && turn.turn_index == 1)
        .unwrap();
    let worker = seen
        .iter()
        .find(|turn| turn.conversation_id == worker_id && turn.turn_index == 0)
        .unwrap();
    assert_dispatch_ms(
        worker.dispatch_ms,
        agent.dispatch_ms + 1.0,
        "same-agent worker waits for its predecessor's terminal return",
    );
    assert_eq!(worker.root_id, agent.root_id);
}

/// A cross-scope explicit join remains mandatory even though the recorded
/// parent turn predates every child request (so no interval edge can gate it).
#[test]
fn pressure_keeps_explicit_cross_scope_joins_after_zeroing_deadlines() {
    let child_id = "trace::sa:a";
    let mut root = conversation("trace", "trace", None, &[Some(0.0), Some(10.0)], None);
    spawn_overlap(&mut root.turns[0], "trace:spawn:a", child_id, 20.0);
    root.turns[0].spawn_branch[0].overlaps_parent_issue = false;
    join_on(&mut root.turns[1], "trace:spawn:a", child_id);
    let fixture = Fixture::new(
        vec![
            root,
            conversation(
                "trace",
                child_id,
                Some("trace"),
                &[Some(20.0), Some(30.0)],
                Some(10.0),
            ),
        ],
        &["trace"],
        5.0,
    );
    let (_, lanes) = fixture.plan();
    assert!(lanes.lanes[0].members[0].waiting_on_children);
    let (seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        new_warmup_handoff_carrier(),
        &Knobs {
            quota: Some(3),
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert_eq!(seen.len(), 4, "root primer, two child turns, released join");
    let child_final = seen
        .iter()
        .find(|turn| turn.conversation_id == child_id && turn.turn_index == 1)
        .unwrap();
    let parent_join = seen
        .iter()
        .find(|turn| turn.conversation_id == "trace" && turn.turn_index == 1)
        .unwrap();
    assert_dispatch_ms(
        parent_join.dispatch_ms,
        child_final.dispatch_ms + 1.0,
        "explicit join waits for the child, not its zeroed deadline",
    );
    assert!(
        parent_join.dispatch_ms < 10.0,
        "recorded idle is compressed"
    );
}

/// Body preparation must not consume the globally authored primer spread.
/// This injects virtual preparation cost, not a claim about measured build cost.
#[test]
fn baseline_primer_spread_survives_synchronous_body_preparation() {
    let mut failures = Vec::new();
    for cost_ns in [0, 100_000_000] {
        for idle_cap_ms in [None, Some(30.0)] {
            for burst in [false, true] {
                let fixture = Fixture::new(
                    vec![
                        conversation(
                            "a",
                            "a",
                            None,
                            &[Some(0.0), Some(100.0), Some(200.0)],
                            Some(100.0),
                        ),
                        conversation(
                            "b",
                            "b",
                            None,
                            &[Some(0.0), Some(50.0), Some(150.0)],
                            Some(100.0),
                        ),
                    ],
                    &["a", "b"],
                    150.0,
                );
                let carrier = new_warmup_handoff_carrier();
                let knobs = Knobs {
                    idle_cap_ms,
                    ..Knobs::warmup()
                };
                let mut harness = Harness::new(&knobs);
                Rc::get_mut(&mut harness.dispatcher)
                    .unwrap()
                    .primer_completion_barrier = Some(Rc::new(tokio::sync::Notify::new()));
                let (trees, lanes) = fixture.plan();
                let builds = Rc::new(RefCell::new(Vec::new()));
                let prepared_source = PrimerCostSource {
                    inner: source(
                        &fixture.conversations,
                        CacheBustTarget::FirstTurnPrefix,
                        &trees,
                        &lanes,
                        None,
                    ),
                    clock: harness.clock.clone(),
                    cost_ns,
                    builds: builds.clone(),
                    failure: None,
                };
                let workload = Rc::new(
                    AgenticReplayWorkload::new(
                        Box::new(prepared_source),
                        AgenticReplayConfig {
                            phase: AgenticPhase::Warmup,
                            system_idle_gap_cap_ms: idle_cap_ms,
                            burst_phase_starts: burst,
                            benchmark_id: "bench".into(),
                            cache_bust_target: CacheBustTarget::FirstTurnPrefix,
                            trees,
                            concurrency: lanes.lanes.len(),
                            lanes,
                            cache_warmup_duration_s: None,
                            warmup_requests_per_lane: None,
                            max_tokens_override: Some(1),
                            warmup_handoff: carrier.clone(),
                            root_idle_gap_cap_seconds: None,
                        },
                    )
                    .unwrap(),
                );
                harness.run_warmup_workload(&workload, &knobs).unwrap();
                assert_eq!(*builds.borrow(), vec![1, 1]);
                let seen = harness.seen();
                assert_eq!(seen.len(), 2);
                let a = seen
                    .iter()
                    .find(|turn| turn.conversation_id == "a")
                    .unwrap();
                let b = seen
                    .iter()
                    .find(|turn| turn.conversation_id == "b")
                    .unwrap();
                let expected_spread_ms = if !burst && idle_cap_ms.is_none() {
                    50.0
                } else {
                    0.0
                };
                let actual_spread_ms = a.dispatch_ms - b.dispatch_ms;
                eprintln!(
                    "PRIMER_PREPARATION_CONTROL {}",
                    serde_json::json!({
                        "cost_ns":cost_ns, "idle_cap_ms":idle_cap_ms, "burst":burst,
                        "a_ms":a.dispatch_ms, "b_ms":b.dispatch_ms,
                        "actual_spread_ms":actual_spread_ms, "expected_spread_ms":expected_spread_ms,
                    })
                );
                if (actual_spread_ms - expected_spread_ms).abs() > 1e-6 {
                    failures.push(format!("cost={cost_ns} cap={idle_cap_ms:?} burst={burst}: spread={actual_spread_ms}, expected={expected_spread_ms}"));
                }
                let handoff = published_handoff(&carrier);
                assert_eq!(handoff.mode, WarmupHandoffMode::BaselinePrimers);
                assert_eq!(handoff.recycle_draws, 0);
                for (lane, primer) in [(0, a), (1, b)] {
                    assert_eq!(primer.turn_index, 1);
                    assert_eq!(primer.max_output_tokens, 1);
                    assert_eq!(primer.body_max_tokens, Some(1));
                    let tree = &handoff.lanes[&lane];
                    assert_eq!(tree.members[0].next_turn_index, 2);
                    assert_eq!(tree.members[0].session_uuid, primer.correlation_id);
                    assert_eq!(
                        rid_digest(&primer.first_content),
                        tree.marker_hex.as_deref()
                    );
                }
                let (resumed, result) = run_phase(
                    &fixture,
                    AgenticPhase::Profiling,
                    CacheBustTarget::FirstTurnPrefix,
                    carrier,
                    &Knobs::profiling(70.0),
                );
                result.unwrap();
                assert_eq!(resumed.len(), 2);
                for (lane, id) in [(0, "a"), (1, "b")] {
                    let member = &handoff.lanes[&lane].members[0];
                    let turn = resumed
                        .iter()
                        .find(|turn| turn.correlation_id == member.session_uuid)
                        .unwrap();
                    assert_eq!(turn.conversation_id, id);
                    assert_eq!(turn.turn_index, 2);
                    assert_eq!(turn.body_max_tokens, Some(4));
                    assert_eq!(
                        rid_digest(&turn.first_content),
                        handoff.lanes[&lane].marker_hex.as_deref()
                    );
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "primer preparation consumed authored spread: {failures:?}"
    );
}

/// A final preparation failure must not re-enrol an earlier positive-offset
/// primer after fatal cancellation, nor enter pressure or publish a handoff.
#[test]
fn final_primer_preparation_failure_drains_without_waiting_for_spread() {
    for failure in [
        PrimerPreparationFailure::Mint,
        PrimerPreparationFailure::Build,
    ] {
        let fixture = Fixture::new(
            vec![
                conversation(
                    "a",
                    "a",
                    None,
                    &[Some(0.0), Some(100.0), Some(200.0)],
                    Some(100.0),
                ),
                conversation(
                    "b",
                    "b",
                    None,
                    &[Some(0.0), Some(50.0), Some(150.0)],
                    Some(100.0),
                ),
            ],
            &["a", "b"],
            150.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let knobs = Knobs {
            quota: Some(1),
            ..Knobs::warmup()
        };
        let harness = Harness::new(&knobs);
        let (trees, lanes) = fixture.plan();
        let builds = Rc::new(RefCell::new(Vec::new()));
        let prepared_source = PrimerCostSource {
            inner: source(
                &fixture.conversations,
                CacheBustTarget::FirstTurnPrefix,
                &trees,
                &lanes,
                None,
            ),
            clock: harness.clock.clone(),
            cost_ns: 0,
            builds: builds.clone(),
            failure: Some(failure),
        };
        let workload = Rc::new(
            AgenticReplayWorkload::new(
                Box::new(prepared_source),
                AgenticReplayConfig {
                    phase: AgenticPhase::Warmup,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "bench".into(),
                    cache_bust_target: CacheBustTarget::FirstTurnPrefix,
                    trees,
                    concurrency: lanes.lanes.len(),
                    lanes,
                    cache_warmup_duration_s: None,
                    warmup_requests_per_lane: Some(1),
                    max_tokens_override: Some(1),
                    warmup_handoff: carrier.clone(),
                    root_idle_gap_cap_seconds: None,
                },
            )
            .unwrap(),
        );
        let error = harness.run_warmup_workload(&workload, &knobs).unwrap_err();
        assert!(error.contains("primer"), "{failure:?}: {error}");
        assert_eq!(
            harness.clock.now_ns(),
            0,
            "{failure:?}: an earlier primer must not wait50ms after fatal"
        );
        assert!(
            harness.seen().is_empty(),
            "{failure:?}: no primer/pressure dispatch after fatal"
        );
        assert!(
            carrier.lock().unwrap().is_none(),
            "{failure:?}: failed warmup must not publish handoff"
        );
        assert_eq!(
            *builds.borrow(),
            match failure {
                PrimerPreparationFailure::Mint => vec![1],
                PrimerPreparationFailure::Build => vec![1, 1],
            }
        );
        let closed = harness.dispatcher.closed_sessions.borrow();
        let unique: std::collections::BTreeSet<_> = closed.iter().collect();
        assert_eq!(
            unique.len(),
            2,
            "{failure:?}: both opened tree leases must close"
        );
        assert!(closed.iter().all(|id| uuid::Uuid::parse_str(id).is_ok()));
    }
}

/// Baseline warmup (contract 1): with no pressure flags, every mid-flight
/// member's primer is its turn `cursor - 1` under the warmup representation
/// (the DISPATCHED BODY carries `max_tokens: 1`), fired at the globally
/// aligned `max_lead - lead` offset with only the system idle cap applied to
/// leads. Primers never advance a cursor: the published handoff is
/// `BaselinePrimers`, every member sits at its snapshot `next_turn_index`, and
/// profiling resumes under the SAME session UUIDs and marker digests.
#[test]
fn baseline_warmup_primers_align_globally_and_resume_under_same_identity() {
    for idle_cap_ms in [None, Some(30.0)] {
        // t* = 150: both lanes are mid-flight at original cursor 2, so the
        // primer is turn 1. Leads: a = 150-100 = 50 ms, b = 150-50 = 100 ms;
        // the global alignment fires b at 0 and a at 50. With a 30 ms system
        // idle cap both leads cap to 30 and both primers fire at 0.
        let fixture = Fixture::new(
            vec![
                conversation(
                    "a",
                    "a",
                    None,
                    &[Some(0.0), Some(100.0), Some(200.0)],
                    Some(100.0),
                ),
                conversation(
                    "b",
                    "b",
                    None,
                    &[Some(0.0), Some(50.0), Some(150.0)],
                    Some(100.0),
                ),
            ],
            &["a", "b"],
            150.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let (warmup_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs {
                idle_cap_ms,
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(
            warmup_seen.len(),
            2,
            "one primer per mid-flight member: {warmup_seen:?}"
        );
        let (expected_a, expected_b) = if idle_cap_ms.is_none() {
            (50.0, 0.0)
        } else {
            (0.0, 0.0)
        };
        let primer_a = warmup_seen
            .iter()
            .find(|s| s.conversation_id == "a")
            .unwrap();
        let primer_b = warmup_seen
            .iter()
            .find(|s| s.conversation_id == "b")
            .unwrap();
        for primer in [primer_a, primer_b] {
            assert_eq!(primer.turn_index, 1, "the primer is turn cursor-1");
            assert_eq!(primer.max_output_tokens, 1);
            assert_eq!(
                primer.body_max_tokens,
                Some(1),
                "the dispatched body carries the warmup cap"
            );
        }
        assert_dispatch_ms(primer_a.dispatch_ms, expected_a, "lane a primer alignment");
        assert_dispatch_ms(primer_b.dispatch_ms, expected_b, "lane b primer alignment");

        let handoff = published_handoff(&carrier);
        assert_eq!(handoff.mode, WarmupHandoffMode::BaselinePrimers);
        assert_eq!(handoff.recycle_draws, 0);
        for (lane, primer) in [(0, primer_a), (1, primer_b)] {
            let tree = &handoff.lanes[&lane];
            assert_eq!(tree.members.len(), 1);
            let member = &tree.members[0];
            assert_eq!(
                member.next_turn_index, 2,
                "primers never advance the cursor"
            );
            assert_eq!(
                member.session_uuid, primer.correlation_id,
                "wire identity is the DTO session"
            );
            assert!(uuid::Uuid::parse_str(&member.session_uuid).is_ok());
            assert_eq!(
                rid_digest(&primer.first_content),
                tree.marker_hex.as_deref(),
                "the primer body binds the tree's marker digest"
            );
        }

        // Profiling resumes at the snapshot cursors under the same identity
        // graph: a at ts[2]-t* = 50, b at 0 (the global anchor).
        let (profiling_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Profiling,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs::profiling(70.0),
        );
        result.unwrap();
        assert_eq!(
            profiling_seen.len(),
            2,
            "each member resumed exactly once: {profiling_seen:?}"
        );
        for (lane, id, expected_ms) in [(0, "a", 50.0), (1, "b", 0.0)] {
            let member = &handoff.lanes[&lane].members[0];
            let resume = profiling_seen
                .iter()
                .find(|s| s.correlation_id == member.session_uuid)
                .unwrap_or_else(|| panic!("lane {lane} resumed under its warmup session"));
            assert_eq!(resume.conversation_id, id);
            assert_eq!(
                resume.turn_index, 2,
                "lane {id} resumes at its snapshot cursor"
            );
            assert_dispatch_ms(resume.dispatch_ms, expected_ms, "lane {id} resume offset");
            assert_eq!(
                resume.max_output_tokens, 4,
                "profiling rebuilds at the recorded cap"
            );
            assert_eq!(resume.body_max_tokens, Some(4));
            assert_eq!(
                rid_digest(&resume.first_content),
                handoff.lanes[&lane].marker_hex.as_deref(),
                "marker continuity across the phase boundary"
            );
        }
    }
}

/// Warmup-isolation cache busting (contract 5): the isolation targets compile
/// a CONSTANT `[warmup]` marker with WarmupOnly scope — no session value is
/// ever bound (the DTO carries `marker_hex: None` while the recycle-pass
/// ledger still advances), and profiling bodies never contain the marker.
#[test]
fn warmup_isolation_marker_is_constant_and_never_session_bound() {
    let fixture = Fixture::new(
        vec![conversation(
            "root",
            "root",
            None,
            &[Some(0.0), Some(100.0)],
            Some(100.0),
        )],
        &["root"],
        50.0,
    );
    let carrier = new_warmup_handoff_carrier();
    // t* = 50: the root is mid-flight at cursor 1; the primer is turn 0.
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::WarmupIsolationFirstTurn,
        carrier.clone(),
        &Knobs::warmup(),
    );
    result.unwrap();
    assert_eq!(warmup_seen.len(), 1);
    let primer = &warmup_seen[0];
    assert_eq!(primer.turn_index, 0);
    assert_eq!(primer.max_output_tokens, 1);
    assert!(
        primer.first_content.starts_with("[warmup]\n\n"),
        "the constant compiled marker: {primer:?}"
    );
    assert!(
        !primer.first_content.contains("[rid:"),
        "isolation binds no session digest"
    );

    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::BaselinePrimers);
    assert_eq!(
        handoff.lanes[&0].marker_hex, None,
        "no session scalar is bound"
    );
    assert_eq!(handoff.lanes[&0].members[0].next_turn_index, 1);
    assert_eq!(
        handoff.recycle_pass,
        BTreeMap::from([("root".to_string(), 0)]),
        "the pass ledger still advances for isolation targets"
    );

    let (profiling_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::WarmupIsolationFirstTurn,
        carrier.clone(),
        &Knobs::profiling(20.0),
    );
    result.unwrap();
    assert_eq!(profiling_seen.len(), 1);
    let resume = &profiling_seen[0];
    assert_eq!(resume.turn_index, 1);
    assert_eq!(
        resume.correlation_id,
        handoff.lanes[&0].members[0].session_uuid
    );
    assert_eq!(resume.max_output_tokens, 4);
    assert!(
        !resume.first_content.contains("[warmup]"),
        "the WarmupOnly scope never ships in profiling: {resume:?}"
    );
}

/// Warmup root-failure boundary: a non-Completed root (depth-0) return records
/// a fatal phase error (`drive.rs` `on_return` → `record_fatal_error`), so the
/// phase run surfaces Err and the PROFILING phase NEVER runs. The pinned
/// observable is the dispatch stream — the failed cap-1 primer and nothing
/// else — not a specific error string.
#[test]
fn warmup_root_failure_surfaces_and_never_reaches_profiling() {
    for terminal in [
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Canceled,
        ReplayTerminalStatus::Rejected,
    ] {
        // t* = 150: the root is mid-flight at cursor 2; its primer is turn 1.
        let fixture = Fixture::new(
            vec![conversation(
                "root",
                "root",
                None,
                &[Some(0.0), Some(100.0), Some(200.0)],
                Some(100.0),
            )],
            &["root"],
            150.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let warmup = fixture.workload(
            AgenticPhase::Warmup,
            CacheBustTarget::None,
            carrier.clone(),
            &Knobs {
                quota: Some(2),
                ..Knobs::warmup()
            },
        );
        let profiling = fixture.workload(
            AgenticPhase::Profiling,
            CacheBustTarget::None,
            carrier.clone(),
            &Knobs::profiling(120.0),
        );
        let plans = vec![
            phase_plan(&warmup, AgenticPhase::Warmup, &Knobs::warmup()),
            phase_plan(
                &profiling,
                AgenticPhase::Profiling,
                &Knobs::profiling(120.0),
            ),
        ];
        let harness = Harness::new(&Knobs {
            fail_turn: Some(("root".to_string(), 1, terminal)),
            ..Knobs::warmup()
        });
        let result = harness.run(plans);
        assert!(
            result.is_err(),
            "{terminal:?} root primer failure must fail the run"
        );
        let seen = harness.seen();
        assert_eq!(
            seen.len(),
            1,
            "only the failed warmup primer dispatched: {seen:?}"
        );
        assert_eq!(seen[0].conversation_id, "root");
        assert_eq!(seen[0].turn_index, 1);
        assert_eq!(seen[0].max_output_tokens, 1);
        // The fatal error gates the pressure substage, the handoff
        // publication, and the profiling phase: the carrier stays EMPTY and
        // no profiling dispatch ever occurs.
        let guard = carrier.lock().unwrap();
        assert!(
            guard.is_none(),
            "a failed warmup publishes no handoff: {guard:?}"
        );
    }
}

/// Pressure recycle + marker continuity: quota {3, 4, 6}
/// (per-lane additional-request budgets) plus the duration variant, across
/// both first-turn marker placements. A tree that drains recycles IMMEDIATELY
/// while its lane quota remains (oracle `_on_tree_drained`/`_dispatch_recycled_on_lane`),
/// minting a fresh UUID graph and the next cache-bust pass; a lane at budget
/// stops BEFORE drawing. The DTO carries the live instance's cursor plus the
/// shared `recycle_draws`/`recycle_pass` ledger, and profiling resumes that
/// instance under the same identity, plays it to completion (marker
/// continuity), and recycles again under its own budget.
#[test]
fn recycled_phase_handoff_preserves_marker_and_pass_counter() {
    for quota in [None, Some(3), Some(4), Some(6)] {
        for target in [
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            let fixture = Fixture::new(
                vec![conversation(
                    "root",
                    "root",
                    None,
                    &[Some(0.0), Some(100.0), Some(200.0)],
                    Some(100.0),
                )],
                &["root"],
                0.0,
            );
            let carrier = new_warmup_handoff_carrier();
            // Quota arms: admit exactly `quota` additional requests. Duration
            // arm: 3.5 ms of pressure at 1 ms per cap-1 turn — the first
            // instance drains at t=3 (before the latch) and the recycled
            // root's turn 0 fires at t=3.
            let (warmup_seen, result) = run_phase(
                &fixture,
                AgenticPhase::Warmup,
                target,
                carrier.clone(),
                &Knobs {
                    quota,
                    duration_s: quota.is_none().then_some(0.0035),
                    ..Knobs::warmup()
                },
            );
            result.unwrap();
            for s in &warmup_seen {
                assert_eq!(s.max_output_tokens, 1);
                assert_eq!(s.body_max_tokens, Some(1));
            }
            // The first instance always plays turns 0,1,2 at a 1 ms cadence
            // under one session uuid and one marker digest.
            let first_instance = &warmup_seen[..3];
            assert_eq!(first_instance[0].turn_index, 0);
            assert_eq!(first_instance[1].turn_index, 1);
            assert_eq!(first_instance[2].turn_index, 2);
            assert!(
                first_instance
                    .iter()
                    .all(|s| s.correlation_id == first_instance[0].correlation_id),
                "one instance, one session uuid"
            );
            let first_marker = rid_digest(&first_instance[0].first_content)
                .unwrap()
                .to_string();
            // Byte-exact marker witness: the compiled source program's first
            // message is ALWAYS the retained first turn (`root q0`, no
            // reset_context), so every row's first content is exactly
            // `[rid:{hex}]\n\nroot q0` (prefix) or `root q0\n\n[rid:{hex}]`
            // (suffix) — no delimiter or payload corruption passes.
            let expected_content = |digest: &str| {
                if target == CacheBustTarget::FirstTurnPrefix {
                    format!("[rid:{digest}]\n\nroot q0")
                } else {
                    format!("root q0\n\n[rid:{digest}]")
                }
            };
            for s in first_instance {
                assert_eq!(
                    s.first_content,
                    expected_content(&first_marker),
                    "byte-exact marker + payload on every first-instance row"
                );
            }

            let handoff = published_handoff(&carrier);
            assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
            assert_eq!(handoff.lanes.len(), 1);
            let tree = &handoff.lanes[&0];
            assert_eq!(tree.root_template, "root");
            assert_eq!(tree.origin_ms, 0.0);
            // The identity of the instance the DTO carries (when it carries a
            // live member): the recycled instance for the quota-4/duration
            // arms.
            let mut resumed_uuid = None;
            match quota {
                Some(3) => {
                    assert_eq!(
                        warmup_seen.len(),
                        3,
                        "budget spent exactly at the drain: no recycle: {warmup_seen:?}"
                    );
                    assert_eq!(handoff.recycle_draws, 0);
                    assert_eq!(
                        handoff.recycle_pass,
                        BTreeMap::from([("root".to_string(), 0)])
                    );
                    assert!(tree.members.is_empty());
                    assert_eq!(
                        tree.completed_prefixes,
                        BTreeMap::from([("root".to_string(), 3)])
                    );
                }
                Some(4) => {
                    assert_eq!(
                        warmup_seen.len(),
                        4,
                        "three drained turns plus the recycled turn 0: {warmup_seen:?}"
                    );
                    let recycled = &warmup_seen[3];
                    assert_eq!(recycled.turn_index, 0);
                    assert_ne!(
                        recycled.correlation_id, first_instance[0].correlation_id,
                        "a recycle mints a fresh root uuid"
                    );
                    let recycled_marker = rid_digest(&recycled.first_content).unwrap().to_string();
                    assert_ne!(
                        recycled_marker, first_marker,
                        "a recycled tree binds the next pass digest"
                    );
                    assert_eq!(
                        recycled.first_content,
                        expected_content(&recycled_marker),
                        "the recycled row binds its instance digest"
                    );
                    assert_eq!(handoff.recycle_draws, 1);
                    assert_eq!(
                        handoff.recycle_pass,
                        BTreeMap::from([("root".to_string(), 1)])
                    );
                    assert_eq!(tree.root_uuid, recycled.correlation_id);
                    assert_eq!(tree.marker_hex.as_deref(), Some(recycled_marker.as_str()));
                    assert_eq!(
                        tree.completed_prefixes,
                        BTreeMap::from([("root".to_string(), 1)])
                    );
                    assert_eq!(tree.members.len(), 1);
                    assert_eq!(
                        tree.members[0].next_turn_index, 1,
                        "the recycled instance's unissued cursor"
                    );
                    assert_eq!(tree.members[0].session_uuid, recycled.correlation_id);
                    resumed_uuid = Some(recycled.correlation_id.clone());
                }
                Some(6) => {
                    assert_eq!(
                        warmup_seen.len(),
                        6,
                        "both instances play out inside budget: {warmup_seen:?}"
                    );
                    let second_instance = &warmup_seen[3..6];
                    assert_eq!(second_instance[0].turn_index, 0);
                    assert_eq!(second_instance[2].turn_index, 2);
                    assert!(
                        second_instance
                            .iter()
                            .all(|s| s.correlation_id == second_instance[0].correlation_id)
                    );
                    assert_ne!(
                        second_instance[0].correlation_id, first_instance[0].correlation_id,
                        "a recycle mints a fresh root uuid"
                    );
                    let second_marker = rid_digest(&second_instance[0].first_content)
                        .unwrap()
                        .to_string();
                    assert_ne!(second_marker, first_marker);
                    for s in second_instance {
                        assert_eq!(
                            s.first_content,
                            expected_content(&second_marker),
                            "every recycled-instance row binds the instance digest"
                        );
                    }
                    assert_eq!(handoff.recycle_draws, 1);
                    assert_eq!(
                        handoff.recycle_pass,
                        BTreeMap::from([("root".to_string(), 1)])
                    );
                    assert!(tree.members.is_empty());
                    assert_eq!(
                        tree.completed_prefixes,
                        BTreeMap::from([("root".to_string(), 3)])
                    );
                }
                None => {
                    assert_eq!(
                        warmup_seen.len(),
                        4,
                        "three drained turns plus the recycled turn 0: {warmup_seen:?}"
                    );
                    let recycled = &warmup_seen[3];
                    assert_eq!(recycled.turn_index, 0);
                    assert_dispatch_ms(
                        recycled.dispatch_ms,
                        3.0,
                        "the recycled root fires at the drain instant",
                    );
                    assert_ne!(recycled.correlation_id, first_instance[0].correlation_id);
                    let recycled_marker = rid_digest(&recycled.first_content).unwrap().to_string();
                    assert_ne!(recycled_marker, first_marker);
                    assert_eq!(
                        recycled.first_content,
                        expected_content(&recycled_marker),
                        "the recycled row binds its instance digest"
                    );
                    assert_eq!(handoff.recycle_draws, 1);
                    assert_eq!(
                        handoff.recycle_pass,
                        BTreeMap::from([("root".to_string(), 1)])
                    );
                    assert_eq!(tree.root_uuid, recycled.correlation_id);
                    assert_eq!(tree.marker_hex.as_deref(), Some(recycled_marker.as_str()));
                    assert_eq!(
                        tree.completed_prefixes,
                        BTreeMap::from([("root".to_string(), 1)])
                    );
                    assert_eq!(tree.members.len(), 1);
                    assert_eq!(tree.members[0].next_turn_index, 1);
                    assert_eq!(tree.members[0].session_uuid, recycled.correlation_id);
                    resumed_uuid = Some(recycled.correlation_id.clone());
                }
                _ => unreachable!(),
            }

            // Byte-exact witness over EVERY warmup row (any instance): each
            // carries exactly its instance digest plus the retained first-turn
            // payload.
            for s in &warmup_seen {
                let digest = rid_digest(&s.first_content).unwrap().to_string();
                assert_eq!(s.first_content, expected_content(&digest));
            }

            // Profiling (finite 1 ms token latency): the lane resumes/plays to
            // completion with marker continuity, then recycles ONCE more under
            // the phase's own request budget.
            //
            // Resume arms (quota 4 / duration): the DTO instance resumes at
            // cursor 1 under its warmup uuid+digest (turns 1, 2), then a fresh
            // recycle plays turn 0. Empty-lane arms (quota 3 / 6): a fresh
            // turn-0 tree completes (turns 0,1,2), then recycles once.
            let (budget, expected_turns): (u64, Vec<usize>) = match quota {
                Some(3) | Some(6) => (4, vec![0, 1, 2, 0]),
                _ => (3, vec![1, 2, 0]),
            };
            let (profiling_seen, result) = run_phase(
                &fixture,
                AgenticPhase::Profiling,
                target,
                carrier.clone(),
                &Knobs {
                    request_budget: Some(budget),
                    ttft_ns: 1_000_000,
                    itl_ns: 1_000_000,
                    ..Knobs::default()
                },
            );
            result.unwrap();
            let profiling_turns: Vec<usize> = profiling_seen.iter().map(|s| s.turn_index).collect();
            assert_eq!(
                profiling_turns, expected_turns,
                "complete continuation then one recycle (quota {quota:?}): {profiling_seen:?}"
            );
            let resumed_digest = rid_digest(&profiling_seen[0].first_content)
                .unwrap()
                .to_string();
            let recycle_row = profiling_seen.last().unwrap();
            let recycle_digest = rid_digest(&recycle_row.first_content).unwrap().to_string();
            match resumed_uuid {
                Some(uuid) => {
                    // The resumed instance keeps its warmup identity.
                    assert_eq!(profiling_seen[0].correlation_id, uuid);
                    assert_eq!(profiling_seen[1].correlation_id, uuid);
                    assert_eq!(
                        handoff.lanes[&0].marker_hex.as_deref(),
                        Some(resumed_digest.as_str())
                    );
                }
                None => {
                    // The empty lane drew a fresh tree: EVERY profiling row
                    // (resumed instance AND its later recycle) carries a uuid
                    // and digest absent from ALL warmup traffic.
                    for row in &profiling_seen {
                        assert!(
                            !warmup_seen
                                .iter()
                                .any(|w| w.correlation_id == row.correlation_id),
                            "a fresh profile instance never reuses a warmup uuid"
                        );
                        assert!(
                            !warmup_seen
                                .iter()
                                .any(|w| rid_digest(&w.first_content).map(str::to_string)
                                    == Some(rid_digest(&row.first_content).unwrap().to_string())),
                            "a fresh profile instance never reuses a warmup digest"
                        );
                    }
                }
            }
            // Every member turn of the resumed/completed instance shares one
            // uuid; the later recycle mints a fresh pair. Freshness of the
            // recycle's uuid AND digest against ALL warmup traffic is
            // unconditional (both arms); only the intentionally resumed DTO
            // instance keeps its warmup identity.
            let completed = &profiling_seen[..profiling_seen.len() - 1];
            assert!(
                completed
                    .iter()
                    .all(|s| s.correlation_id == completed[0].correlation_id)
            );
            // Fixed per-instance digest comparisons: one instance, one digest.
            for s in completed {
                assert_eq!(
                    s.first_content,
                    expected_content(&resumed_digest),
                    "every completed row binds the resumed instance digest"
                );
            }
            assert_eq!(
                recycle_row.first_content,
                expected_content(&recycle_digest),
                "the recycle row binds its own digest"
            );
            assert!(
                !warmup_seen
                    .iter()
                    .any(|w| w.correlation_id == recycle_row.correlation_id),
                "the profiling recycle mints a fresh uuid"
            );
            assert!(
                !warmup_seen
                    .iter()
                    .any(|w| rid_digest(&w.first_content) == Some(recycle_digest.as_str())),
                "the profiling recycle mints a fresh digest"
            );
            // Byte-exact witness over EVERY profiling row.
            for s in &profiling_seen {
                let digest = rid_digest(&s.first_content).unwrap().to_string();
                assert_eq!(s.first_content, expected_content(&digest));
            }
            assert_ne!(recycle_row.correlation_id, completed[0].correlation_id);
            assert_ne!(recycle_digest, resumed_digest);
            assert_eq!(recycle_row.turn_index, 0);
            assert!(
                profiling_seen.iter().all(|s| s.max_output_tokens == 4),
                "profiling rebuilds at the recorded cap"
            );
        }
    }
}

/// Quota pressure on a branched tree (contract 2): the per-lane quota admits
/// EXACTLY n additional requests across the lane's members and its recycles
/// (charged only on admitted issue); over-quota work keeps its exact unissued
/// original cursor in the DTO and stays Live, so a lane at budget never
/// recycles. Identity is occurrence-keyed with minted UUIDs; the resumed child
/// stamps the parent's live session UUID, identically in both return orders.
#[test]
fn quota_warmup_branched_frontier_preserves_identity_in_both_return_orders() {
    for (quota, expected_dispatches, recycled) in [(2, 2, false), (4, 4, false), (6, 6, true)] {
        // Return-order control: exactly one member's turn 0 is delayed, so the
        // OTHER member returns first — covering both orders for real.
        for delay_root in [false, true] {
            let mut root =
                conversation("root", "root", None, &[Some(0.0), Some(100.0)], Some(100.0));
            spawn_overlap(&mut root.turns[0], "root:spawn:child", "root::fa:000", 0.0);
            let child = conversation(
                "root",
                "root::fa:000",
                Some("root"),
                &[Some(0.0), Some(100.0)],
                Some(100.0),
            );
            let fixture = Fixture::new(vec![root, child], &["root"], 0.0);
            let carrier = new_warmup_handoff_carrier();
            let delayed = if delay_root { "root" } else { "root::fa:000" };
            let (warmup_seen, result) = run_phase(
                &fixture,
                AgenticPhase::Warmup,
                CacheBustTarget::FirstTurnPrefix,
                carrier.clone(),
                &Knobs {
                    quota: Some(quota),
                    delay_turn0: Some((delayed.to_string(), 1_000_000)),
                    ..Knobs::warmup()
                },
            );
            result.unwrap();
            assert_eq!(
                warmup_seen.len(),
                expected_dispatches,
                "the quota admits exactly {quota} requests across the lane: {warmup_seen:?}"
            );
            // The non-delayed member's turn 0 dispatches first (the delayed
            // member's dispatch record carries its injected 1 ms).
            assert_eq!(
                warmup_seen[0].conversation_id,
                if delay_root { "root::fa:000" } else { "root" },
                "first dispatch follows the non-delayed member (delay_root={delay_root})"
            );
            assert!(
                warmup_seen
                    .iter()
                    .all(|s| s.max_output_tokens == 1 && s.body_max_tokens == Some(1))
            );
            let handoff = published_handoff(&carrier);
            assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
            assert_eq!(handoff.lanes.len(), 1, "one trajectory lane per tree");
            let tree = &handoff.lanes[&0];
            let dto_root_uuid = tree.root_uuid.clone();
            let dto_members: Vec<(String, usize, String)> = tree
                .members
                .iter()
                .map(|member| {
                    (
                        member.template_id.clone(),
                        member.next_turn_index,
                        member.session_uuid.clone(),
                    )
                })
                .collect();
            if recycled {
                assert_eq!(handoff.recycle_draws, 1);
                assert_eq!(
                    handoff.recycle_pass,
                    BTreeMap::from([("root".to_string(), 1)])
                );
                // The lane recycled at 4 of 6 admitted and played the fresh
                // tree's turn 0s: the DTO holds the RECYCLED instance.
                assert_eq!(dto_members.len(), 2);
                assert_eq!(
                    tree.completed_prefixes,
                    BTreeMap::from([("root".to_string(), 1), ("root::fa:000".to_string(), 1)])
                );
                let first_play = &warmup_seen[..4];
                let second_play = &warmup_seen[4..];
                assert_eq!(second_play.len(), 2);
                // Locate the recycled instance's root/child turn 0 by identity,
                // not position: a delayed root records AFTER its child (the
                // overlap child fires at the root's admitted issue).
                let second_root = second_play
                    .iter()
                    .find(|s| s.conversation_id == "root")
                    .expect("recycled root turn 0");
                let second_child = second_play
                    .iter()
                    .find(|s| s.conversation_id == "root::fa:000")
                    .expect("recycled child turn 0");
                assert_eq!(second_root.turn_index, 0);
                assert_eq!(second_child.turn_index, 0);
                assert!(
                    first_play.iter().all(|s| s.correlation_id != dto_root_uuid),
                    "the recycled tree is a fresh instance"
                );
                assert_eq!(second_root.correlation_id, dto_root_uuid);
                assert_ne!(second_child.correlation_id, dto_root_uuid);
                let first_digest = rid_digest(&first_play[0].first_content).unwrap();
                let second_digest = rid_digest(&second_root.first_content).unwrap();
                assert_ne!(
                    first_digest, second_digest,
                    "the recycle binds the next pass"
                );
                assert_eq!(tree.marker_hex.as_deref(), Some(second_digest));
            } else if quota == 2 {
                // Both members deferred their turn 1: exact unissued cursors.
                assert_eq!(handoff.recycle_draws, 0);
                assert_eq!(dto_members.len(), 2);
                assert_eq!(dto_members[0].0, "root");
                assert_eq!(dto_members[1].0, "root::fa:000");
                assert_eq!(dto_members[0].1, 1, "the root's exact unissued cursor");
                assert_eq!(dto_members[1].1, 1, "the child's exact unissued cursor");
                assert_eq!(
                    dto_members[0].2, dto_root_uuid,
                    "the root's session is the root uuid"
                );
                let child_wire = warmup_seen
                    .iter()
                    .find(|s| s.conversation_id == "root::fa:000")
                    .unwrap();
                assert_eq!(dto_members[1].2, child_wire.correlation_id);
                assert_ne!(dto_members[1].2, dto_root_uuid);
                assert!(uuid::Uuid::parse_str(&dto_members[1].2).is_ok());
                assert_eq!(
                    tree.completed_prefixes,
                    BTreeMap::from([("root".to_string(), 1), ("root::fa:000".to_string(), 1)])
                );
            } else {
                // quota == 4: both members played out; the lane retained its
                // drained frontier and never recycled.
                assert_eq!(handoff.recycle_draws, 0);
                assert!(
                    dto_members.is_empty(),
                    "fully played-out members hand off only via prefixes"
                );
                assert_eq!(
                    tree.completed_prefixes,
                    BTreeMap::from([("root".to_string(), 2), ("root::fa:000".to_string(), 2)])
                );
            }

            // Profiling resumes the DTO frontier: deferred members resume at
            // their exact cursor under the same UUIDs; a fully drained lane
            // draws a FRESH root at original turn 0.
            let (profiling_seen, result) = run_phase(
                &fixture,
                AgenticPhase::Profiling,
                CacheBustTarget::FirstTurnPrefix,
                carrier.clone(),
                &Knobs::profiling(20.0),
            );
            result.unwrap();
            assert_eq!(
                profiling_seen.len(),
                2,
                "each live member (or the fresh tree) dispatched exactly once: {profiling_seen:?}"
            );
            let resumed_root = profiling_seen
                .iter()
                .find(|s| s.conversation_id == "root")
                .unwrap();
            let resumed_child = profiling_seen
                .iter()
                .find(|s| s.conversation_id == "root::fa:000")
                .unwrap();
            assert_eq!(resumed_root.agent_depth, 0);
            assert_eq!(resumed_root.parent_id, None);
            assert_eq!(
                resumed_root.root_id.as_deref(),
                Some(resumed_root.correlation_id.as_str())
            );
            assert_eq!(resumed_child.agent_depth, 1);
            assert_eq!(
                resumed_child.parent_id.as_deref(),
                Some(resumed_root.correlation_id.as_str()),
                "the child stamps the parent's live session uuid"
            );
            assert_eq!(
                resumed_child.root_id.as_deref(),
                Some(resumed_root.correlation_id.as_str())
            );
            assert_eq!(resumed_root.max_output_tokens, 4);
            assert_eq!(resumed_child.max_output_tokens, 4);
            if quota == 4 {
                assert_eq!(
                    resumed_root.turn_index, 0,
                    "the drained lane starts a fresh root at turn 0"
                );
                assert_eq!(resumed_child.turn_index, 0);
                assert_ne!(
                    resumed_root.correlation_id, dto_root_uuid,
                    "the refill is a fresh uuid"
                );
                assert_dispatch_ms(
                    resumed_root.dispatch_ms,
                    0.0,
                    "the fresh root fires at zero offset",
                );
                assert_dispatch_ms(
                    resumed_child.dispatch_ms,
                    0.0,
                    "an overlap child fires with its root",
                );
                let fresh_digest = rid_digest(&resumed_root.first_content).unwrap();
                assert_eq!(rid_digest(&resumed_child.first_content), Some(fresh_digest));
                assert_ne!(Some(fresh_digest), tree.marker_hex.as_deref());
            } else {
                assert_eq!(resumed_root.turn_index, 1);
                assert_eq!(resumed_child.turn_index, 1);
                assert_eq!(resumed_root.correlation_id, dto_root_uuid);
                assert_eq!(resumed_child.correlation_id, dto_members[1].2);
                assert_dispatch_ms(
                    resumed_root.dispatch_ms,
                    0.0,
                    "both resume at the lane anchor",
                );
                assert_eq!(
                    rid_digest(&resumed_root.first_content),
                    tree.marker_hex.as_deref(),
                    "marker continuity across the phase boundary"
                );
            }

            // Bounded-budget completion witness: republish the same DTO on a
            // fresh carrier, then run a finite-latency profiling phase budgeted
            // at remaining + 1 —
            // beyond the quota-2/4 warmup budgets (no quota carryover), and
            // separately completing the quota-6 arm's recycled residual
            // frontier. The extra dispatch is one post-drain recycle turn 0.
            let (remaining, expected_child_turns): (u64, Vec<usize>) = match quota {
                2 => (2, vec![1]),
                4 => (4, vec![0, 1]),
                _ => (2, vec![1]),
            };
            let completion_carrier = new_warmup_handoff_carrier();
            *completion_carrier.lock().unwrap() = Some(handoff.clone());
            let (completion_seen, result) = run_phase(
                &fixture,
                AgenticPhase::Profiling,
                CacheBustTarget::FirstTurnPrefix,
                completion_carrier,
                &Knobs {
                    request_budget: Some(remaining + 1),
                    ttft_ns: 1_000_000,
                    itl_ns: 1_000_000,
                    ..Knobs::default()
                },
            );
            result.unwrap();
            assert_eq!(
                completion_seen.len(),
                (remaining + 1) as usize,
                "profiling plays the remaining turns plus one recycle (quota {quota}): {completion_seen:?}"
            );
            let played = &completion_seen[..remaining as usize];
            let recycled_rows = &completion_seen[remaining as usize..];
            assert_eq!(recycled_rows.len(), 1);
            assert_eq!(recycled_rows[0].turn_index, 0, "the recycle is turn 0");
            assert!(
                !played
                    .iter()
                    .any(|s| s.correlation_id == recycled_rows[0].correlation_id),
                "the post-completion recycle is a fresh instance"
            );
            assert_ne!(
                rid_digest(&recycled_rows[0].first_content),
                rid_digest(&played[0].first_content),
                "the post-completion recycle binds the next pass"
            );
            let completion_root = played
                .iter()
                .find(|s| s.conversation_id == "root")
                .expect("the root played in the completion run");
            let completion_child: Vec<usize> = played
                .iter()
                .filter(|s| s.conversation_id == "root::fa:000")
                .map(|s| s.turn_index)
                .collect();
            assert_eq!(
                completion_child, expected_child_turns,
                "the child continues its exact cursor through completion (quota {quota})"
            );
            let completion_root_turns: Vec<usize> = played
                .iter()
                .filter(|s| s.conversation_id == "root")
                .map(|s| s.turn_index)
                .collect();
            assert_eq!(completion_root_turns, expected_child_turns);
            for s in played
                .iter()
                .filter(|s| s.conversation_id == "root::fa:000")
            {
                assert_eq!(
                    s.parent_id.as_deref(),
                    Some(completion_root.correlation_id.as_str()),
                    "the completed child stamps its parent's live session uuid"
                );
            }
        }
    }
}

/// Baseline primers never gate (contract 1, join aspect): a parent whose
/// snapshot cursor sits AT a consuming join with a live child still fires its
/// primer (turn cursor-1) at its globally aligned offset — the replay gate is
/// inactive during the primer pass and primers never spawn, chain, or park.
/// Under the subsequent pressure pass the quota admits exactly one additional
/// request (the child's final turn); the parent's join turn is quota-deferred
/// and its exact unissued cursor survives in the DTO. The canonical scheduler
/// has no separate warmup sessions — primers are the live members' own turns.
#[test]
fn quota_warmup_static_primers_ignore_join_gates() {
    let mut root = conversation("root", "root", None, &[Some(0.0), Some(100.0)], Some(100.0));
    spawn_overlap(&mut root.turns[0], "root:spawn:child", "child", 0.0);
    join_on(&mut root.turns[1], "root:spawn:child", "child");
    let child = conversation(
        "root",
        "child",
        Some("root"),
        &[Some(0.0), Some(100.0)],
        Some(100.0),
    );
    // t* = 50: the root is mid-flight at cursor 1 — its NEXT turn is the join
    // turn — and the child is live at cursor 1. Both primers are turn 0.
    let fixture = Fixture::new(vec![root, child], &["root"], 50.0);
    let carrier = new_warmup_handoff_carrier();
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::None,
        carrier.clone(),
        &Knobs {
            quota: Some(1),
            delay_turn0: Some(("child".to_string(), 1_000_000)),
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    // Two quota-free primers (turn cursor-1 = 0) plus ONE quota-admitted
    // pressure request (the child's final turn); the root's join turn is
    // quota-deferred and never dispatched.
    assert_eq!(warmup_seen.len(), 3, "{warmup_seen:?}");
    assert!(warmup_seen.iter().all(|s| s.max_output_tokens == 1));
    let root_primer = warmup_seen
        .iter()
        .find(|s| s.conversation_id == "root")
        .expect("the root primer issued");
    assert_eq!(root_primer.turn_index, 0);
    assert_dispatch_ms(
        root_primer.dispatch_ms,
        0.0,
        "the join-gated parent's primer does not wait for its child",
    );
    let child_primer = warmup_seen
        .iter()
        .find(|s| s.conversation_id == "child" && s.turn_index == 0)
        .expect("the child primer issued");
    assert_dispatch_ms(
        child_primer.dispatch_ms,
        1.0,
        "the child primer carries only its injected delay",
    );
    let pressure = warmup_seen
        .iter()
        .find(|s| s.conversation_id == "child" && s.turn_index == 1)
        .expect("the quota admitted exactly the child's final turn");
    assert_eq!(pressure.max_output_tokens, 1, "pressure bodies are cap-1");
    assert!(
        pressure.dispatch_ms >= 2.0,
        "pressure fires only after the delayed child primer returns (1 ms delay + 1 ms return): {pressure:?}"
    );
    assert!(
        !warmup_seen
            .iter()
            .any(|s| s.conversation_id == "root" && s.turn_index == 1),
        "the root's join turn is quota-deferred, never dispatched"
    );

    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
    let tree = &handoff.lanes[&0];
    assert_eq!(
        tree.members.len(),
        1,
        "the completed child hands off only via prefixes"
    );
    let root_member = &tree.members[0];
    assert_eq!(root_member.template_id, "root");
    assert_eq!(
        root_member.next_turn_index, 1,
        "the deferred join turn keeps its exact unissued cursor"
    );
    assert!(
        !root_member.waiting_on_children,
        "the child's terminal settled the gate"
    );
    assert_eq!(
        tree.completed_prefixes,
        BTreeMap::from([("root".to_string(), 1), ("child".to_string(), 2)])
    );
}

/// Duration pressure then profiling resume (contracts 3 and 4): lanes replay
/// at ZERO idle with cap-1 bodies until the drain latch stops issuance;
/// in-flight work drains, a drained lane recycles mid-warmup, and the DTO
/// carries every live cursor with the shared recycle ledger. PROFILING resumes
/// from the carrier: same root/session UUIDs, marker digests, and origins;
/// each member fires at `max(0, ts[cursor] - origin)` against the phase anchor
/// with the RECORDED output cap (bodies are rebuilt — never the warmup cap-1).
#[test]
fn accelerated_warmup_pressure_then_profiling_resumes_at_residual_frontier() {
    let fixture = Fixture::new(
        vec![
            conversation(
                "a",
                "a",
                None,
                &[
                    Some(0.0),
                    Some(100.0),
                    Some(200.0),
                    Some(300.0),
                    Some(400.0),
                ],
                Some(100.0),
            ),
            conversation(
                "b",
                "b",
                None,
                &[
                    Some(0.0),
                    Some(100.0),
                    Some(200.0),
                    Some(300.0),
                    Some(400.0),
                ],
                Some(100.0),
            ),
            conversation("c", "c", None, &[Some(0.0)], None),
        ],
        &["a", "b", "c"],
        0.0,
    );
    let carrier = new_warmup_handoff_carrier();
    // 15 ms of pressure at 10 ms per cap-1 turn: turns 0 fire at t=0, the
    // zero-idle chained turns 1 at t=10; the drain latch at t=15 stops further
    // issuance; the drained single-turn lane c recycles at t=10 and the fresh
    // root's turn 0 fires inside the window. All in-flight work drains at t=20.
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            duration_s: Some(0.015),
            ttft_ns: 10_000_000,
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert_eq!(
        warmup_seen.len(),
        6,
        "compressed pressure traffic: {warmup_seen:?}"
    );
    for s in &warmup_seen {
        assert_eq!(
            s.max_output_tokens, 1,
            "every pressure body is the cap-1 warmup representation"
        );
        assert_eq!(s.body_max_tokens, Some(1));
        assert!(
            s.turn_index < 2,
            "the drain latch stopped issuance before turn 2"
        );
    }
    for id in ["a", "b", "c"] {
        let first = warmup_seen
            .iter()
            .find(|s| s.conversation_id == id)
            .unwrap();
        assert_eq!(first.turn_index, 0, "lane {id} pressure starts at turn 0");
        assert_dispatch_ms(
            first.dispatch_ms,
            0.0,
            "lane {id} first pressure turn at zero idle",
        );
    }
    assert!(
        warmup_seen
            .iter()
            .any(|s| s.conversation_id == "a" && s.turn_index == 1)
    );
    assert!(
        warmup_seen
            .iter()
            .any(|s| s.conversation_id == "b" && s.turn_index == 1)
    );

    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
    assert_eq!(
        handoff.lanes.len(),
        3,
        "one handoff lane per live trajectory"
    );
    assert_eq!(handoff.recycle_draws, 1);
    assert_eq!(
        handoff.recycle_pass,
        BTreeMap::from([
            ("a".to_string(), 0),
            ("b".to_string(), 0),
            ("c".to_string(), 1),
        ])
    );
    let lane0 = &handoff.lanes[&0];
    assert_eq!(lane0.root_template, "a");
    assert_eq!(lane0.members.len(), 1);
    assert_eq!(
        lane0.members[0].next_turn_index, 2,
        "lane a drained past turn 1 at the latch"
    );
    assert_eq!(
        lane0.completed_prefixes,
        BTreeMap::from([("a".to_string(), 2)])
    );
    let lane1 = &handoff.lanes[&1];
    assert_eq!(lane1.members[0].next_turn_index, 2);
    let lane2 = &handoff.lanes[&2];
    assert_eq!(
        lane2.root_template, "c",
        "per-lane recycling draws c again, independently of peer completion order"
    );
    assert_ne!(
        lane2.root_uuid,
        warmup_seen
            .iter()
            .find(|s| s.conversation_id == "c")
            .unwrap()
            .correlation_id,
        "the recycle minted a fresh root uuid for the same template"
    );
    assert!(
        lane2.members.is_empty(),
        "the recycled one-turn c also drained"
    );
    assert_eq!(
        lane2.completed_prefixes,
        BTreeMap::from([("c".to_string(), 1)])
    );
    assert_ne!(
        lane2.marker_hex.as_deref(),
        rid_digest(
            &warmup_seen
                .iter()
                .find(|s| s.conversation_id == "c")
                .unwrap()
                .first_content
        ),
        "a recycled tree binds the next pass digest"
    );

    // PROFILING: real resume dispatch off the carrier (10 s virtual TTFT so no
    // resumed turn completes inside the window; the deadline just past the
    // largest scheduled offset cancels pending issuance).
    let (profiling_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs::profiling(220.0),
    );
    result.unwrap();
    // Declared per-lane results: drained c refills with fresh a0 at anchor 0;
    // surviving a/b resume at 200. The observation window is 220ms, retaining
    // all three dispatches without changing the warmup cutoff or recorded
    // timestamps.
    assert_eq!(
        profiling_seen.len(),
        3,
        "each handoff member resumed exactly once: {profiling_seen:?}"
    );
    for (lane, id, cursor, expected_ms) in [(0, "a", 2, 200.0), (1, "b", 2, 200.0)] {
        let member = &handoff.lanes[&lane].members[0];
        let resume = profiling_seen
            .iter()
            .find(|s| s.correlation_id == member.session_uuid)
            .unwrap_or_else(|| panic!("lane {lane} resumed under its warmup session"));
        assert_eq!(resume.conversation_id, id);
        assert_eq!(
            resume.turn_index, cursor,
            "lane {lane} resumes at its true next turn index"
        );
        assert_dispatch_ms(
            resume.dispatch_ms,
            expected_ms,
            "lane {lane} residual offset",
        );
        assert_eq!(
            resume.max_output_tokens, 4,
            "profiling restores the recorded output cap"
        );
        assert_eq!(resume.body_max_tokens, Some(4));
        assert_eq!(
            rid_digest(&resume.first_content),
            handoff.lanes[&lane].marker_hex.as_deref(),
            "marker continuity across the phase boundary"
        );
    }
    let fresh = profiling_seen.iter().find(|s| s.turn_index == 0).unwrap();
    assert_eq!(fresh.conversation_id, "a");
    assert_dispatch_ms(
        fresh.dispatch_ms,
        0.0,
        "drained lane refills at anchor zero",
    );
    assert!(
        warmup_seen
            .iter()
            .all(|s| s.correlation_id != fresh.correlation_id)
    );
    assert_eq!(fresh.max_output_tokens, 4);
    assert_eq!(fresh.body_max_tokens, Some(4));
    assert_identity_golden(
        "pressure-handoff",
        &warmup_seen,
        &profiling_seen,
        include_str!("../fixtures/identity_pressure_handoff.json"),
    );
}

/// With NO accelerated warmup and an EMPTY carrier, the
/// profiling path realizes the initial snapshots directly — every lane starts
/// at original turn 0 (and a drained lane's recycle is also a turn-0 root).
#[test]
fn non_accelerated_profiling_is_unchanged_starts_at_turn_zero() {
    let fixture = Fixture::new(
        vec![
            conversation(
                "a",
                "a",
                None,
                &[
                    Some(0.0),
                    Some(100.0),
                    Some(200.0),
                    Some(300.0),
                    Some(400.0),
                ],
                Some(100.0),
            ),
            conversation(
                "b",
                "b",
                None,
                &[
                    Some(0.0),
                    Some(100.0),
                    Some(200.0),
                    Some(300.0),
                    Some(400.0),
                ],
                Some(100.0),
            ),
            conversation("c", "c", None, &[Some(0.0)], None),
        ],
        &["a", "b", "c"],
        0.0,
    );
    let carrier = new_warmup_handoff_carrier();
    let (seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::None,
        carrier.clone(),
        &Knobs {
            deadline_ms: Some(40.0),
            ttft_ns: 10_000_000,
            itl_ns: 5_000_000,
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert!(!seen.is_empty());
    for id in ["a", "b", "c"] {
        let first = seen
            .iter()
            .find(|s| s.conversation_id == id)
            .unwrap_or_else(|| panic!("lane {id} dispatched"));
        assert_eq!(
            first.turn_index, 0,
            "non-accelerated lane {id} starts at turn 0"
        );
    }
    assert!(
        seen.iter().all(|s| s.turn_index == 0),
        "no residual frontier without a carrier: {seen:?}"
    );
    assert!(
        carrier.lock().unwrap().is_none(),
        "profiling never publishes the carrier"
    );
}

/// Branched tree under duration pressure: one trajectory lane
/// holds the WHOLE tree — the partially drained root and child hand off on the
/// same lane with the same root UUID, marker digest, and origin — and
/// profiling resumes each conversation exactly once at its true cursor with
/// its stamped DAG identity (the child stamps the parent's live session UUID,
/// never a template id).
#[test]
fn accelerated_warmup_branched_tree_finalize_keeps_tree_in_one_lane() {
    let mut root = conversation(
        "a",
        "a",
        None,
        &[
            Some(0.0),
            Some(100.0),
            Some(200.0),
            Some(300.0),
            Some(400.0),
        ],
        Some(100.0),
    );
    spawn_overlap(&mut root.turns[0], "a:spawn:c", "a::sa:c", 0.0);
    let child = conversation(
        "a",
        "a::sa:c",
        Some("a"),
        &[
            Some(0.0),
            Some(100.0),
            Some(200.0),
            Some(300.0),
            Some(400.0),
        ],
        Some(100.0),
    );
    let fixture = Fixture::new(vec![root, child], &["a"], 0.0);
    let carrier = new_warmup_handoff_carrier();
    // 15 ms of pressure at 10 ms per cap-1 turn: both members fire turn 0 at
    // t=0 and their chained turn 1 at t=10; the latch stops turn 2.
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            duration_s: Some(0.015),
            ttft_ns: 10_000_000,
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert_eq!(warmup_seen.len(), 4, "{warmup_seen:?}");
    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.lanes.len(), 1, "one trajectory lane per tree");
    let tree = &handoff.lanes[&0];
    assert_eq!(
        tree.members.len(),
        2,
        "the tree lane resumes root and child"
    );
    assert_eq!(
        tree.completed_prefixes,
        BTreeMap::from([("a".to_string(), 2), ("a::sa:c".to_string(), 2)])
    );
    let root_member = tree.members.iter().find(|m| m.template_id == "a").unwrap();
    let child_member = tree
        .members
        .iter()
        .find(|m| m.template_id == "a::sa:c")
        .unwrap();
    assert_eq!(
        root_member.next_turn_index, 2,
        "the root resumes past turn 0"
    );
    assert_eq!(
        child_member.next_turn_index, 2,
        "the child resumes past turn 0"
    );
    assert_eq!(child_member.occurrence, 1);
    let dto_root_uuid = tree.root_uuid.clone();
    let dto_child_uuid = child_member.session_uuid.clone();
    let dto_marker = tree.marker_hex.clone();

    // Both resume at offset ts[2]-origin = 200, the lane anchor: t=0.
    let (profiling_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs::profiling(20.0),
    );
    result.unwrap();
    assert_eq!(
        profiling_seen.len(),
        2,
        "each conversation resumed exactly once: {profiling_seen:?}"
    );
    let root = profiling_seen
        .iter()
        .find(|s| s.conversation_id == "a")
        .unwrap();
    let child = profiling_seen
        .iter()
        .find(|s| s.conversation_id == "a::sa:c")
        .unwrap();
    assert_eq!(root.correlation_id, dto_root_uuid);
    assert_eq!(root.turn_index, 2);
    assert_eq!(root.agent_depth, 0);
    assert_eq!(root.parent_id, None);
    assert_eq!(root.root_id.as_deref(), Some(dto_root_uuid.as_str()));
    assert_dispatch_ms(root.dispatch_ms, 0.0, "the root resumes at the lane anchor");
    assert_eq!(child.correlation_id, dto_child_uuid);
    assert_eq!(child.turn_index, 2);
    assert_eq!(child.agent_depth, 1);
    assert_eq!(child.parent_id.as_deref(), Some(dto_root_uuid.as_str()));
    assert_eq!(child.root_id.as_deref(), Some(dto_root_uuid.as_str()));
    assert_eq!(rid_digest(&root.first_content), dto_marker.as_deref());
    assert_eq!(rid_digest(&child.first_content), dto_marker.as_deref());
}

/// Drained-tree resume: when the whole tree drains during
/// pressure, the lane recycles mid-warmup (fresh UUID graph, next marker
/// pass); when that recycled tree ALSO drains, its handoff carries only
/// completed prefixes, and PROFILING draws the next fresh root at original
/// turn 0 under a fresh UUID. The replayed child rides the same instance and
/// stamps the root's LIVE mint, never a template id (oracle
/// `parent_corr = credit.x_correlation_id`).
#[test]
fn accelerated_warmup_drained_tree_resume_replays_the_whole_tree() {
    let mut root = conversation("a", "a", None, &[Some(0.0)], None);
    spawn_overlap(&mut root.turns[0], "a:spawn:c", "a::sa:c", 0.0);
    let child = conversation("a", "a::sa:c", Some("a"), &[Some(0.0)], None);
    let fixture = Fixture::new(vec![root, child], &["a"], 0.0);
    let carrier = new_warmup_handoff_carrier();
    // 15 ms of pressure at 10 ms per turn: the single-turn tree completes at
    // t=10 and recycles; the recycled tree's turns complete at t=20, after the
    // latch, so no second recycle is admitted.
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            duration_s: Some(0.015),
            ttft_ns: 10_000_000,
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    assert_eq!(
        warmup_seen.len(),
        4,
        "two full single-turn trees: {warmup_seen:?}"
    );
    assert!(warmup_seen.iter().all(|s| s.turn_index == 0));
    let first_root = warmup_seen
        .iter()
        .find(|s| s.conversation_id == "a")
        .unwrap();
    let recycled_root = warmup_seen
        .iter()
        .filter(|s| s.conversation_id == "a")
        .nth(1)
        .expect("the recycled root replayed");
    assert_ne!(recycled_root.correlation_id, first_root.correlation_id);

    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
    assert_eq!(handoff.recycle_draws, 1);
    assert_eq!(handoff.recycle_pass, BTreeMap::from([("a".to_string(), 1)]));
    let tree = &handoff.lanes[&0];
    assert_eq!(tree.root_uuid, recycled_root.correlation_id);
    assert!(
        tree.members.is_empty(),
        "a fully drained tree hands off only its completed prefixes"
    );
    assert_eq!(
        tree.completed_prefixes,
        BTreeMap::from([("a".to_string(), 1), ("a::sa:c".to_string(), 1)])
    );
    let recycled_marker = tree.marker_hex.clone();

    // PROFILING: the lane has no live members, so it draws the sampler's next
    // root and replays the whole tree from original turn 0 under a FRESH uuid.
    let (profiling_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs::profiling(20.0),
    );
    result.unwrap();
    assert_eq!(
        profiling_seen.len(),
        2,
        "the refilled root replays its whole tree: {profiling_seen:?}"
    );
    let root = profiling_seen
        .iter()
        .find(|s| s.conversation_id == "a")
        .unwrap();
    let child = profiling_seen
        .iter()
        .find(|s| s.conversation_id == "a::sa:c")
        .unwrap();
    assert_eq!(root.turn_index, 0);
    assert_eq!(root.agent_depth, 0);
    assert_eq!(root.parent_id, None);
    assert_ne!(
        root.correlation_id, tree.root_uuid,
        "profiling draws a fresh root for the drained lane"
    );
    assert_dispatch_ms(root.dispatch_ms, 0.0, "the fresh root fires at zero offset");
    assert_eq!(child.turn_index, 0);
    assert_eq!(child.agent_depth, 1);
    assert_eq!(
        child.parent_id.as_deref(),
        Some(root.correlation_id.as_str()),
        "the replayed child stamps the parent's live mint, never a template id"
    );
    assert_eq!(child.root_id.as_deref(), Some(root.correlation_id.as_str()));
    let fresh_marker = rid_digest(&root.first_content).unwrap();
    assert_eq!(
        rid_digest(&child.first_content),
        Some(fresh_marker),
        "the whole tree binds the fresh instance's digest"
    );
    assert_ne!(
        Some(fresh_marker),
        recycled_marker.as_deref(),
        "the profiling refill mints the next pass"
    );
}

/// public outcome contract, pinned end-to-end over one recorded trace
/// with a fixed 15 ms warmup cutoff (SimClock virtual time, cap-1 warmup
/// bodies). The canonical handoff is the pure logical
/// [`aiperf_workloads::agentx::handoff::WarmupHandoff`] DTO: minted UUID identity,
/// per-member ORIGINAL cursors, exclusive completed prefixes, the shared
/// recycle ledger, and the warmup mode. Dispatch offsets are NOT DTO fields —
/// they are recomputed at
/// resume (`offset_from_origin_ms`: the origin-anchored primary path
/// `max(0, ts[next] - origin)`, else the recorded end-to-start fallback where
/// `delay_ms` wins) and pinned here on the wire in the profiling phase.
/// Oracle citations (pinned ai-dynamo/aiperf @ e4bb2f83): returned-credit cursor
/// (`_returned_credit_handoff_state`), pending unissued cursor
/// (`_pending_turn_handoff_state`), origin-anchored offset +
/// fallback (`_handoff_replay_offset_ms`/`_handoff_delay_ms`),
/// drain-at-latch (`_finish_accelerated_warmup`), recycle
/// at drain (`_on_tree_drained`/`_dispatch_recycled_on_lane`).
#[test]
fn warmup_handoff_public_contract_exact_over_fixed_cutoff() {
    // Lanes a/b carry a recorded 100 ms inter-turn delay; lane b's turns 2..
    // have NO recorded timestamp, so its resume offset pins the delay-wins
    // fallback (100 ms). Lane d's absolute timestamps 0/100/250 pin the
    // origin-anchored primary path: the promised offset is the next turn's
    // rebased timestamp 250.0, NOT the end-to-start fallback 250-100-0 = 150.
    // Lane c is single-turn and drains inside the cutoff.
    let fixture = Fixture::new(
        vec![
            conversation(
                "a",
                "a",
                None,
                &[
                    Some(0.0),
                    Some(100.0),
                    Some(200.0),
                    Some(300.0),
                    Some(400.0),
                ],
                Some(100.0),
            ),
            conversation(
                "b",
                "b",
                None,
                &[Some(0.0), Some(100.0), None, None, None],
                Some(100.0),
            ),
            conversation("c", "c", None, &[Some(0.0)], None),
            conversation("d", "d", None, &[Some(0.0), Some(100.0), Some(250.0)], None),
        ],
        &["a", "b", "c", "d"],
        0.0,
    );
    let carrier = new_warmup_handoff_carrier();

    // ---- WARMUP: 15 ms of pressure at 10 ms per cap-1 turn. ----
    let (warmup_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            duration_s: Some(0.015),
            ttft_ns: 10_000_000,
            ..Knobs::warmup()
        },
    );
    result.unwrap();
    // Compressed pressure traffic, pinned exactly: every multi-turn lane fires
    // turn 0 at t=0 and its zero-idle chained turn 1 at t=10; the drain latch
    // at t=15 stops further issuance, so no turn 2 reaches the wire; the
    // single-turn lane c fires twice: its lane recycles c at t=10, independently
    // of peer completion order, then drains again. Total: 8 dispatches.
    assert_eq!(
        warmup_seen.len(),
        8,
        "warmup dispatch stream: {warmup_seen:?}"
    );
    for s in &warmup_seen {
        assert_eq!(
            s.max_output_tokens, 1,
            "every pressure body is the cap-1 warmup representation"
        );
        assert_eq!(s.body_max_tokens, Some(1));
        assert!(
            s.turn_index < 2,
            "the drain latch stopped issuance before turn 2: {s:?}"
        );
    }

    // ---- CARRIER: the finalize projection, pinned as exact per-lane state. ----
    // Cursors: lanes a/b/d returned turn 1 in flight at the latch (cursor 2);
    // lane c drained at t=10, recycled c via its lane-local cursor, and the
    // recycled instance also drained at t=20 (no live handoff members).
    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
    assert_eq!(handoff.recycle_draws, 1);
    assert_eq!(
        handoff.recycle_pass,
        BTreeMap::from([
            ("a".to_string(), 0),
            ("b".to_string(), 0),
            ("c".to_string(), 1),
            ("d".to_string(), 0),
        ])
    );
    assert_eq!(handoff.lanes.len(), 4);
    for (lane, template, cursor, prefix) in [
        (0_usize, "a", 2_usize, 2_usize),
        (1, "b", 2, 2),
        (3, "d", 2, 2),
    ] {
        let tree = &handoff.lanes[&lane];
        assert_eq!(tree.root_template, template);
        assert_eq!(tree.origin_ms, 0.0);
        assert_eq!(tree.members.len(), 1);
        let member = &tree.members[0];
        assert_eq!(member.template_id, template);
        assert_eq!(member.occurrence, 0);
        assert_eq!(member.next_turn_index, cursor);
        assert!(!member.waiting_on_children);
        assert_eq!(
            member.session_uuid, tree.root_uuid,
            "a root-only tree's session is the root uuid"
        );
        assert!(
            uuid::Uuid::parse_str(&tree.root_uuid).is_ok(),
            "identity is a minted UUIDv8"
        );
        assert!(tree.marker_hex.is_some());
        assert_eq!(
            tree.completed_prefixes,
            BTreeMap::from([(template.to_string(), prefix)])
        );
    }
    let recycled = &handoff.lanes[&2];
    assert_eq!(recycled.root_template, "c");
    assert!(recycled.members.is_empty());
    assert_eq!(
        recycled.completed_prefixes,
        BTreeMap::from([("c".to_string(), 1)])
    );
    let initial_c = warmup_seen
        .iter()
        .find(|s| s.conversation_id == "c")
        .unwrap();
    assert_ne!(
        recycled.root_uuid, initial_c.correlation_id,
        "the recycled tree is a fresh instance of the same template"
    );
    assert_ne!(
        recycled.marker_hex.as_deref(),
        rid_digest(&initial_c.first_content),
        "the recycled tree binds the next pass digest"
    );

    // Wire instants, attributed by the DTO identity graph: turn 0s at zero
    // idle, chained turn 1s at t=10, the recycled root at the drain instant.
    let at = |lane: usize, turn_index: usize| {
        let uuid = &handoff.lanes[&lane].root_uuid;
        warmup_seen
            .iter()
            .find(|s| &s.correlation_id == uuid && s.turn_index == turn_index)
            .unwrap_or_else(|| panic!("lane {lane} turn {turn_index} dispatched"))
            .dispatch_ms
    };
    for lane in [0, 1, 3] {
        assert_dispatch_ms(at(lane, 0), 0.0, "lane turn 0 fires at zero idle");
        assert_dispatch_ms(
            at(lane, 1),
            10.0,
            "lane turn 1 is the zero-idle chained continuation",
        );
    }
    assert_dispatch_ms(
        at(2, 0),
        10.0,
        "the recycled root fires at the drain instant",
    );
    let c_dispatches: Vec<&Seen> = warmup_seen
        .iter()
        .filter(|s| s.conversation_id == "c")
        .collect();
    assert_eq!(
        c_dispatches.len(),
        2,
        "single-turn lane c fires once in each lane lifetime"
    );
    assert_dispatch_ms(
        c_dispatches[0].dispatch_ms,
        0.0,
        "lane c turn 0 at zero idle",
    );

    // ---- PROFILING: real resume dispatch off the carrier (10 s virtual TTFT
    // so no resumed turn completes inside the 270ms observation window).
    // Declared per-lane results: drained c refills with fresh d0 at 0; the
    // minimum offset is 0. The 270ms window retains the full frontier
    // coverage. ----
    let (profiling_seen, result) = run_phase(
        &fixture,
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs::profiling(270.0),
    );
    result.unwrap();
    // Marker continuity on the wire: each handoff member resumes EXACTLY once —
    // surviving lanes retain session UUIDs at their frontier turn and offsets
    // a=200, d=250, b=100 (delay fallback). The drained lane refills separately
    // with fresh d0 at the zero anchor; it must not inherit c's identity.
    assert_eq!(
        profiling_seen.len(),
        4,
        "each handoff member resumed exactly once: {profiling_seen:?}"
    );
    for (lane, id, cursor, expected_ms) in [
        (0_usize, "a", 2_usize, 200.0),
        (1, "b", 2, 100.0),
        (3, "d", 2, 250.0),
    ] {
        let member = &handoff.lanes[&lane].members[0];
        let resume = profiling_seen
            .iter()
            .find(|s| s.correlation_id == member.session_uuid)
            .unwrap_or_else(|| panic!("lane {lane} resumed under its warmup session"));
        assert_eq!(resume.conversation_id, id);
        assert_eq!(
            resume.turn_index, cursor,
            "lane {lane} resumes at its frontier turn"
        );
        assert_dispatch_ms(
            resume.dispatch_ms,
            expected_ms,
            "lane {lane} residual offset",
        );
        assert_eq!(
            resume.max_output_tokens, 4,
            "profiling restores the recorded output cap"
        );
        assert_eq!(resume.body_max_tokens, Some(4));
        assert_eq!(resume.agent_depth, 0);
        assert_eq!(resume.parent_id, None);
        assert_eq!(
            resume.root_id.as_deref(),
            Some(member.session_uuid.as_str())
        );
        assert_eq!(
            rid_digest(&resume.first_content),
            handoff.lanes[&lane].marker_hex.as_deref(),
            "marker continuity across the phase boundary"
        );
    }
    let fresh = profiling_seen.iter().find(|s| s.turn_index == 0).unwrap();
    assert_eq!(fresh.conversation_id, "d");
    assert_dispatch_ms(
        fresh.dispatch_ms,
        0.0,
        "drained lane refills at anchor zero",
    );
    assert!(
        warmup_seen
            .iter()
            .all(|s| s.correlation_id != fresh.correlation_id)
    );
    assert_eq!(fresh.max_output_tokens, 4);
    assert_eq!(fresh.body_max_tokens, Some(4));
    assert_identity_golden(
        "fixed-cutoff",
        &warmup_seen,
        &profiling_seen,
        include_str!("../fixtures/identity_fixed_cutoff.json"),
    );
}

// ---------------------------------------------------------------------------
// acceptance evidence on the canonical instance scheduler. Each
// control asserts its semantics from the raw dispatch stream and the published
// `WarmupHandoff` DTO.
//
// SCOPE: this section covers only the native-side canonical-harness controls.
// The audit-named five-strict/three-overlap ORACLE comparison matrix is NOT
// re-derived here: it needs the pinned oracle executed and is deferred to the
// run-gated matched full-corpus comparison stage.
// ---------------------------------------------------------------------------

/// Item 1 — delayed-child ordering: a child whose
/// terminal return lands after its injected dispatch delay still releases the
/// parent's join at the correct frontier — under pressure the parent's join
/// deadline is pre-elapsed (zero idle), so the release rides child terminality
/// alone. Adjacent existing coverage:
/// `pressure_keeps_explicit_cross_scope_joins_after_zeroing_deadlines` proves
/// the zeroed-deadline half with recorded-time spacing; this control injects
/// the dispatcher-side return-order permutation in both limiter modes.
#[test]
fn pressure_join_release_rides_delayed_child_terminal() {
    for (limiter, quota, duration_s) in [("quota", Some(4), None), ("duration", None, Some(0.050))]
    {
        let mut root = conversation("root", "root", None, &[Some(0.0), Some(100.0)], Some(100.0));
        spawn_overlap(&mut root.turns[0], "root:spawn:child", "child", 0.0);
        join_on(&mut root.turns[1], "root:spawn:child", "child");
        let child = conversation(
            "root",
            "child",
            Some("root"),
            &[Some(0.0), Some(100.0)],
            Some(100.0),
        );
        let fixture = Fixture::new(vec![root, child], &["root"], 0.0);
        let carrier = new_warmup_handoff_carrier();
        // The child's turn 0 dispatch is delayed 5 ms: at cap-1/1 ms per turn
        // the child final terminals at t=7 while the parent's own frontier has
        // been ready since t=1.
        let (seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs {
                quota,
                duration_s,
                delay_turn0: Some(("child".to_string(), 5_000_000)),
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        // First pass only (duration mode recycles the drained lane).
        let child_final = seen
            .iter()
            .find(|s| s.conversation_id == "child" && s.turn_index == 1)
            .expect("child final turn dispatched");
        let join = seen
            .iter()
            .find(|s| s.conversation_id == "root" && s.turn_index == 1)
            .expect("parent join resumed during pressure");
        assert_dispatch_ms(
            child_final.dispatch_ms,
            6.0,
            "delayed child final dispatch (5 ms delay + 1 ms first turn)",
        );
        assert_dispatch_ms(
            join.dispatch_ms,
            7.0,
            "the parent resume rides the delayed child's terminal return, not its own ready frontier (t=1)",
        );
        assert_eq!(join.max_output_tokens, 1, "pressure bodies are cap-1");
        assert_eq!(join.agent_depth, 0);
        assert_eq!(
            join.root_id.as_deref(),
            Some(join.correlation_id.as_str()),
            "the resumed parent is its own root session"
        );
        if limiter == "quota" {
            assert_eq!(seen.len(), 4, "{limiter}: the whole tree plays once");
            let handoff = published_handoff(&carrier);
            assert!(
                handoff.lanes[&0].members.is_empty(),
                "{limiter}: fully played-out members hand off only via prefixes"
            );
            assert_eq!(
                join.correlation_id, handoff.lanes[&0].root_uuid,
                "{limiter}: the join issued under the lane's root identity"
            );
        }
    }
}

/// Items 2+3 — duration/quota frontier handoff and exact-once resumed parent
/// completion: every cutoff shape carries the correct join state into
/// profiling — a parent
/// blocked on a live child hands off `waiting_on_children` with its exact
/// unissued cursor; a parent whose final child drained hands off settled — and
/// profiling issues the parent's join turn EXACTLY ONCE after the children
/// complete. Existing coverage this complements (no duplication):
/// `quota_warmup_static_primers_ignore_join_gates` pins one quota-deferred
/// join without a profiling resume;
/// `accelerated_warmup_pressure_then_profiling_resumes_at_residual_frontier`
/// pins duration resume without any join gate.
#[test]
fn join_frontier_survives_quota_and_duration_cutoff_into_profiling() {
    for (name, duration_s, quota, expected_warm, expected_resume) in [
        // Latch at 0.5 ms: turn 0s drain, the child's chained final turn is
        // gate-retained unissued — the child is LIVE at the boundary.
        ("duration_child_live", Some(0.0005), None, 2_usize, 2_u64),
        // Latch at 1.5 ms: the child's final turn (issued at t=1) drains at
        // t=2; the released join is gate-retained under the drain latch.
        ("duration_child_final_drains", Some(0.0015), None, 3, 1),
        // Quota 1 admits only the root's first turn; the fired child and the
        // join are quota-deferred.
        ("quota_first_turn", None, Some(1), 1, 3),
        // Quota 2 additionally admits the child's first turn.
        ("quota_mid_tree", None, Some(2), 2, 2),
        // Quota 4 plays the whole tree; the drained lane hands off no member
        // and profiling replays a FRESH tree from turn 0.
        ("quota_whole_tree", None, Some(4), 4, 4),
        // Quota 5 plays the whole tree plus the recycled lane's first root
        // turn; the recycled child is fired but quota-deferred.
        ("quota_recycled_mid_tree", None, Some(5), 5, 3),
    ] {
        let mut root = conversation("root", "root", None, &[Some(0.0), Some(100.0)], Some(100.0));
        spawn_overlap(&mut root.turns[0], "root:spawn:child", "child", 0.0);
        join_on(&mut root.turns[1], "root:spawn:child", "child");
        let child = conversation(
            "root",
            "child",
            Some("root"),
            &[Some(0.0), Some(100.0)],
            Some(100.0),
        );
        let fixture = Fixture::new(vec![root, child], &["root"], 0.0);
        let carrier = new_warmup_handoff_carrier();
        let (warmup_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs {
                quota,
                duration_s,
                ..Knobs::warmup()
            },
        );
        let report = result.unwrap();
        assert_eq!(warmup_seen.len(), expected_warm, "{name}: warmup stream");
        assert!(
            report
                .turns
                .iter()
                .all(|turn| turn.terminal_status == Some(ReplayTerminalStatus::Completed)),
            "{name}: no lost final completions"
        );
        assert!(
            warmup_seen
                .iter()
                .all(|s| s.max_output_tokens == 1 && s.body_max_tokens == Some(1)),
            "{name}: pressure bodies are cap-1"
        );

        // The carrier pins the join state each cutoff must hand off.
        let handoff = published_handoff(&carrier);
        assert_eq!(handoff.mode, WarmupHandoffMode::Pressure, "{name}");
        let tree = &handoff.lanes[&0];
        let member = |template: &str| {
            tree.members
                .iter()
                .find(|member| member.template_id == template)
        };
        match name {
            "duration_child_live" => {
                let root = member("root").expect("root live at the boundary");
                assert_eq!(
                    root.next_turn_index, 1,
                    "{name}: exact unissued join cursor"
                );
                assert!(root.waiting_on_children, "{name}: the child is live");
                let child = member("child").expect("child live at the boundary");
                assert_eq!(
                    child.next_turn_index, 1,
                    "{name}: retained final keeps its cursor"
                );
            }
            "duration_child_final_drains" => {
                let root = member("root").expect("root live at the boundary");
                assert_eq!(
                    root.next_turn_index, 1,
                    "{name}: exact unissued join cursor"
                );
                assert!(
                    !root.waiting_on_children,
                    "{name}: the drained child's terminal settled the gate"
                );
                assert!(
                    member("child").is_none(),
                    "{name}: the completed child hands off only via prefixes"
                );
                assert_eq!(tree.completed_prefixes.get("child"), Some(&2), "{name}");
            }
            "quota_first_turn" => {
                let root = member("root").unwrap();
                assert_eq!(root.next_turn_index, 1, "{name}");
                assert!(root.waiting_on_children, "{name}");
                assert_eq!(member("child").unwrap().next_turn_index, 0, "{name}");
            }
            "quota_mid_tree" => {
                let root = member("root").unwrap();
                assert_eq!(root.next_turn_index, 1, "{name}");
                assert!(root.waiting_on_children, "{name}");
                assert_eq!(member("child").unwrap().next_turn_index, 1, "{name}");
            }
            "quota_whole_tree" => {
                assert!(
                    tree.members.is_empty(),
                    "{name}: fully played-out members hand off only via prefixes"
                );
                assert_eq!(
                    tree.completed_prefixes,
                    BTreeMap::from([("root".to_string(), 2), ("child".to_string(), 2)]),
                    "{name}"
                );
                assert_eq!(
                    handoff.recycle_draws, 0,
                    "{name}: no recycle at the quota boundary"
                );
            }
            "quota_recycled_mid_tree" => {
                assert_eq!(handoff.recycle_draws, 1, "{name}");
                let root = member("root").unwrap();
                assert_eq!(
                    root.next_turn_index, 1,
                    "{name}: recycled root played turn 0"
                );
                assert!(
                    root.waiting_on_children,
                    "{name}: the recycled child is fired but quota-deferred"
                );
                assert_eq!(member("child").unwrap().next_turn_index, 0, "{name}");
                assert_ne!(
                    tree.root_uuid, warmup_seen[0].correlation_id,
                    "{name}: the recycled tree is a fresh instance"
                );
            }
            _ => unreachable!(),
        }

        // PROFILING: finite-latency budgeted resume so every resumed turn
        // completes and the parent join releases for real.
        let (profiling_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Profiling,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs {
                request_budget: Some(expected_resume),
                ..Knobs::warmup()
            },
        );
        let report = result.unwrap();
        assert_eq!(
            profiling_seen.len() as u64,
            expected_resume,
            "{name}: profiling resumes exactly the handed-off frontier: {profiling_seen:?}"
        );
        assert!(
            report
                .turns
                .iter()
                .all(|turn| turn.terminal_status == Some(ReplayTerminalStatus::Completed)),
            "{name}: profiling drains"
        );
        // Item 3: the parent issues its join turn exactly once.
        let parent_joins: Vec<&Seen> = profiling_seen
            .iter()
            .filter(|s| s.conversation_id == "root" && s.turn_index == 1)
            .collect();
        assert_eq!(
            parent_joins.len(),
            1,
            "{name}: parent final exactly once: {profiling_seen:?}"
        );
        let join = parent_joins[0];
        assert_eq!(join.agent_depth, 0, "{name}");
        assert_eq!(join.parent_id, None, "{name}");
        // Profiling restores the recorded output cap on every resumed body.
        assert!(
            profiling_seen
                .iter()
                .all(|s| s.max_output_tokens == 4 && s.body_max_tokens == Some(4)),
            "{name}: profiling restores the recorded cap"
        );
        // Identity continuity and ordering: each resumed child stamps its
        // instance's live root session, and the parent resume rides the child
        // final's terminal (cap-4 at 1 ms TTFT/ITL completes 4 ms after
        // dispatch).
        for child_turn in profiling_seen
            .iter()
            .filter(|s| s.conversation_id == "child")
        {
            assert_eq!(child_turn.agent_depth, 1, "{name}");
            assert_eq!(
                child_turn.parent_id.as_deref(),
                Some(join.correlation_id.as_str()),
                "{name}: the child stamps the parent's live session uuid"
            );
            assert_eq!(
                child_turn.root_id.as_deref(),
                Some(join.correlation_id.as_str()),
                "{name}"
            );
        }
        if let Some(child_final) = profiling_seen
            .iter()
            .find(|s| s.conversation_id == "child" && s.turn_index == 1)
        {
            assert!(
                join.dispatch_ms >= child_final.dispatch_ms + 4.0,
                "{name}: join at {} precedes the child final's terminal at {}",
                join.dispatch_ms,
                child_final.dispatch_ms + 4.0
            );
        }
        // Frontier identity: surviving instances resume under the warmup
        // session; the drained lane's replay is a fresh uuid.
        match name {
            "duration_child_live"
            | "duration_child_final_drains"
            | "quota_first_turn"
            | "quota_mid_tree" => {
                assert_eq!(
                    join.correlation_id,
                    member("root").unwrap().session_uuid,
                    "{name}: the parent resumes under its warmup session"
                );
            }
            "quota_whole_tree" => {
                let root0 = profiling_seen
                    .iter()
                    .find(|s| s.conversation_id == "root" && s.turn_index == 0)
                    .expect("the drained lane replays from turn 0");
                assert_eq!(root0.correlation_id, join.correlation_id, "{name}");
                assert_ne!(
                    join.correlation_id, tree.root_uuid,
                    "{name}: the replay is a fresh instance"
                );
            }
            "quota_recycled_mid_tree" => {
                assert_eq!(
                    join.correlation_id,
                    member("root").unwrap().session_uuid,
                    "{name}: the recycled frontier resumes under its own session"
                );
                assert!(
                    profiling_seen
                        .iter()
                        .all(|s| s.conversation_id != "root" || s.turn_index != 0),
                    "{name}: the recycled root's turn 0 already played in warmup"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// Item 4a — overlap at a shared timestamp preserves source order and cutoff
/// behavior: two children recorded at the SAME instant as their declaring turn
/// issue in
/// child-list (source) order with the parent's issue — ahead of its return —
/// and a quota of one admits the parent alone, retaining both children at
/// their exact cursor 0.
#[test]
fn shared_timestamp_overlap_children_keep_source_order_and_cutoff() {
    for (quota, expected_dispatches) in [(Some(1), 1_usize), (Some(3), 3)] {
        let mut root = conversation("root", "root", None, &[Some(0.0)], None);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "root:spawn:pair".into(),
            source_order: 0,
            child_session_ids: vec!["c1".into(), "c2".into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(0.0),
            overlaps_parent_issue: true,
        });
        let fixture = Fixture::new(
            vec![
                root,
                conversation("root", "c1", Some("root"), &[Some(0.0)], None),
                conversation("root", "c2", Some("root"), &[Some(0.0)], None),
            ],
            &["root"],
            0.0,
        );
        let carrier = new_warmup_handoff_carrier();
        let (seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            carrier.clone(),
            &Knobs {
                quota,
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(seen.len(), expected_dispatches, "quota {quota:?}: {seen:?}");
        assert_eq!(seen[0].conversation_id, "root", "the parent issues first");
        if quota == Some(3) {
            let position = |id: &str| {
                seen.iter()
                    .position(|s| s.conversation_id == id)
                    .unwrap_or_else(|| panic!("{id} dispatched"))
            };
            let (p1, p2) = (position("c1"), position("c2"));
            assert!(p1 < p2, "shared-timestamp children keep child-list order");
            for s in &seen[1..] {
                assert_dispatch_ms(
                    s.dispatch_ms,
                    0.0,
                    "an overlap child at the shared timestamp issues with the parent, ahead of its 1 ms return",
                );
                assert_eq!(s.agent_depth, 1);
                assert_eq!(
                    s.parent_id.as_deref(),
                    Some(seen[0].correlation_id.as_str())
                );
            }
        } else {
            let handoff = published_handoff(&carrier);
            let tree = &handoff.lanes[&0];
            for id in ["c1", "c2"] {
                let child = tree
                    .members
                    .iter()
                    .find(|member| member.template_id == id)
                    .unwrap_or_else(|| panic!("{id} retained live at the boundary"));
                assert_eq!(
                    child.next_turn_index, 0,
                    "the cutoff child keeps its exact unissued cursor"
                );
            }
        }
    }
}

/// Item 4b — overlap/FORK timing: an overlap child issues with its declaring
/// turn (ahead of the parent's
/// return); a FORK child dispatches at the declaring return and never at its
/// recorded offset — in warmup pressure AND on the profiling path, where the
/// overlap child's recorded 50 ms offset from the parent's start applies but
/// the fork child's does not. The join still rides the child's terminal. The
/// child is recorded INSIDE the parent's recorded interval (overlap), so the
/// replay barrier gate adds no predecessor edge that would hold it to the
/// parent's terminal.
#[test]
fn fork_spawn_waits_for_declaring_return_while_overlap_issues_ahead() {
    for mode_fork in [false, true] {
        let mut root = conversation("root", "root", None, &[Some(0.0), Some(100.0)], Some(100.0));
        // The declaring turn's recorded interval covers the child's start.
        root.turns[0].api_time_ms = Some(100.0);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "root:spawn:child".into(),
            source_order: 0,
            child_session_ids: vec!["child".into()],
            background: false,
            mode_fork,
            // A FUTURE recorded start keeps the child unborn at the t*=0 cut,
            // so both modes fire causally (issue vs return) instead of the
            // child being snapshot-admitted.
            start_timestamp_ms: Some(50.0),
            overlaps_parent_issue: !mode_fork,
        });
        join_on(&mut root.turns[1], "root:spawn:child", "child");
        // A POSITIVE recorded offset from the parent's start: honored for
        // overlap in profiling, never applied to a fork.
        let child = conversation("root", "child", Some("root"), &[Some(50.0)], None);
        let fixture = Fixture::new(vec![root, child], &["root"], 0.0);

        // Warmup pressure (zero idle): quota room for the parent turn and the
        // spawned child; the join is quota-deferred.
        let (warmup_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Warmup,
            CacheBustTarget::FirstTurnPrefix,
            new_warmup_handoff_carrier(),
            &Knobs {
                quota: Some(2),
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(warmup_seen.len(), 2, "fork={mode_fork}: {warmup_seen:?}");
        let child0 = warmup_seen
            .iter()
            .find(|s| s.conversation_id == "child")
            .unwrap();
        if mode_fork {
            assert_dispatch_ms(
                child0.dispatch_ms,
                1.0,
                "FORK dispatches at the declaring return (1 ms cap-1 terminal)",
            );
        } else {
            assert_dispatch_ms(
                child0.dispatch_ms,
                0.0,
                "overlap issues with the declaring turn, ahead of its return",
            );
        }

        // Profiling from a fresh carrier: recorded offsets apply. The root's
        // cap-4 turn 0 terminals 4 ms after its t=0 dispatch.
        let (profiling_seen, result) = run_phase(
            &fixture,
            AgenticPhase::Profiling,
            CacheBustTarget::FirstTurnPrefix,
            new_warmup_handoff_carrier(),
            &Knobs {
                request_budget: Some(3),
                ..Knobs::warmup()
            },
        );
        result.unwrap();
        assert_eq!(
            profiling_seen.len(),
            3,
            "fork={mode_fork}: root, child, join: {profiling_seen:?}"
        );
        let child0 = profiling_seen
            .iter()
            .find(|s| s.conversation_id == "child")
            .unwrap();
        let join = profiling_seen
            .iter()
            .find(|s| s.conversation_id == "root" && s.turn_index == 1)
            .unwrap();
        if mode_fork {
            assert_dispatch_ms(
                child0.dispatch_ms,
                4.0,
                "FORK dispatches at the actual declaring return, not its recorded 50 ms offset",
            );
        } else {
            assert_dispatch_ms(
                child0.dispatch_ms,
                50.0,
                "overlap keeps its recorded offset from the parent's start",
            );
        }
        assert!(
            join.dispatch_ms >= child0.dispatch_ms + 4.0,
            "fork={mode_fork}: join at {} precedes the child terminal at {}",
            join.dispatch_ms,
            child0.dispatch_ms + 4.0
        );
        assert_eq!(
            child0.parent_id.as_deref(),
            Some(join.correlation_id.as_str()),
            "fork={mode_fork}: the child stamps the parent's live session"
        );
    }
}

/// Item 5 — refusal ownership: a causally fired child whose gate release is
/// processed AFTER the lane's quota latch is refused without an admission —
/// no dispatch, no callback, no timing record, no quota credit, no handoff
/// state — and the phase still finalizes and publishes.
///
/// Scenario (the deterministic ordering the release-refusal arm requires —
/// the release must enter the gate log BEFORE the latch's `pause_releases`
/// yet be processed after it, and released live children are queued behind
/// the return batch's already-ready continuations, `drive.rs`
/// `drain_released`): the root and a snapshot-admitted middle member dispatch
/// turn 0 together; the middle member's single turn is the retained child's
/// recorded predecessor. Both return in one batch, root first (member order):
/// the root's chained continuation is queued, then the middle member's
/// completion releases the child behind it. The continuation takes the FINAL
/// quota credit (3) and latches the budget; the child's queued release then
/// lands on the latched budget and takes the refusal arm (Fired + Live +
/// cursor 0 after `quota_budget_latched` → `settle_member_refusal` with
/// identity rollback). The child's future branch start (11 ms) keeps it
/// unborn at the t*=0 cut, so it is a causal (Fired) registration.
///
/// Discrimination: the root's continuation dispatches at the final quota
/// position — had the gate-retained child consumed a credit, the latch would
/// have fired one admission earlier and that continuation would never reach
/// the wire. The refusal arm itself returns before `issue_parked`/
/// `charge_quota` (structural non-charge), and the member-absence half under
/// a credit shortfall is pinned one level down at
/// `drive/quota_recycle_handoff_tests.rs`.
#[test]
fn refused_spawn_child_leaves_no_dispatch_callback_owner_or_forged_cursor() {
    let mut root = conversation("root", "root", None, &[Some(0.0), Some(10.0)], Some(10.0));
    for turn in &mut root.turns {
        turn.api_time_ms = Some(5.0);
    }
    // The middle member: snapshot-admitted (start 0 <= t*), one turn whose
    // recorded interval [0, 10] makes it the child's gate predecessor.
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "root:spawn:mid".into(),
        source_order: 0,
        child_session_ids: vec!["mid".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
    });
    // The refused child: unborn at the cut (start 11 > t*), recorded after
    // the middle member's completion (10) and before the root continuation's
    // (15), so ONLY the middle member's return releases it.
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "root:spawn:child".into(),
        source_order: 1,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(11.0),
        overlaps_parent_issue: true,
    });
    let mut mid = conversation("root", "mid", Some("root"), &[Some(0.0)], None);
    mid.turns[0].api_time_ms = Some(10.0);
    let child = conversation("root", "child", Some("root"), &[Some(11.0)], None);
    let fixture = Fixture::new(vec![root, mid, child], &["root"], 0.0);
    let carrier = new_warmup_handoff_carrier();
    let (seen, result) = run_phase(
        &fixture,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
        carrier.clone(),
        &Knobs {
            quota: Some(3),
            ..Knobs::warmup()
        },
    );
    let report = result.unwrap();
    // The sim drove to quiescence (the harness asserts no scheduler
    // deadlock): the complete dispatch stream holds exactly the three
    // legitimately admitted turns — the refused child produced no dispatch,
    // and no late callback can exist after full drain.
    assert_eq!(
        seen.len(),
        3,
        "the refused child never dispatched: {seen:?}"
    );
    assert!(
        seen.iter().all(|s| s.conversation_id != "child"),
        "no dispatch for the refused child: {seen:?}"
    );
    let root_continuation = seen
        .iter()
        .find(|s| s.conversation_id == "root" && s.turn_index == 1)
        .expect("the root continuation took the final quota credit");
    assert_dispatch_ms(
        root_continuation.dispatch_ms,
        1.0,
        "the continuation dispatches at the final quota position",
    );
    assert_eq!(report.turns.len(), 3, "no fabricated timing record");
    assert!(
        report
            .turns
            .iter()
            .all(|turn| turn.terminal_status == Some(ReplayTerminalStatus::Completed))
    );
    // The phase finalized and published: the refused child leaves no live
    // member, no owner identity, and no forged cursor or completed prefix.
    let handoff = published_handoff(&carrier);
    assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
    let tree = &handoff.lanes[&0];
    assert!(
        tree.members
            .iter()
            .all(|member| member.template_id != "child"),
        "no issued owner: {:?}",
        tree.members
    );
    assert_eq!(tree.completed_prefixes.get("root"), Some(&2));
    assert_eq!(tree.completed_prefixes.get("mid"), Some(&1));
    assert_eq!(
        tree.completed_prefixes.get("child").copied().unwrap_or(0),
        0,
        "no forged cursor advance or completion: {:?}",
        tree.completed_prefixes
    );
    assert_eq!(handoff.recycle_draws, 0, "the latched lane never recycled");
}

/// Join-order validation: a join must be referenced strictly after its
/// required branch declaration.
///
/// The ordering is UNREACHABLE FROM CANONICAL INPUT: the loader anchors every
/// join strictly after its branch declaration — `branch_join_index`
/// (`aiperf_workloads::agentx::loader`) selects the first parent source
/// row AFTER the child's first row, while the spawn anchors at/before it
/// (loader.rs), so join_idx > spawn_idx by construction;
/// the handoff round-trip carries resolved `JoinShape`s verbatim. Part (a)
/// executes that invariant over real loader output (subagent and
/// zero-duration-tied flat-chain traces).
///
/// The public static builders fail closed at the builder boundary:
/// `validate_join_declaration_order`
/// (`aiperf_workloads::scheduling::agentic_tree`) runs in `build_tree_specs`
/// and `TreeShape::build`, rejecting any join whose requirement binds to a
/// branch object that does not strictly precede it — a same-turn declaration
/// is equally unreleasable, since the driver parks the unsatisfied join before
/// dispatching that turn (a parked join whose required children can never fire
/// is unreleasable: `release_ready_joins` requires `join_satisfied`,
/// drive.rs, while the declaring turn sits behind the gate,
/// instance.rs). Part (b) is the negative control: both public
/// builders reject hand-authored mis-orderings with `InvalidJoinOrder`, naming
/// the join and declaration positions.
#[test]
fn join_before_declaration_is_unreachable_from_canonical_construction() {
    use aiperf_workloads::agentx::config::WekaConfig;
    use aiperf_workloads::agentx::loader::{
        MainReconstructOptions, convert_trace_to_conversations,
    };
    use aiperf_workloads::agentx::synth::TokenSynth;
    use aiperf_workloads::agentx::trace::{
        HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry, WekaTrace,
    };
    use aiperf_workloads::phase_decision::agentic_replay::instance::TreeShape;
    use std::collections::HashMap;

    struct StubSynth;
    impl TokenSynth for StubSynth {
        fn decode_block_tokens(&mut self, hashes: &[i128]) -> Vec<u32> {
            vec![1; hashes.len() * 4]
        }
        fn sample_partial_tail_tokens(&mut self, count: usize, _: &str) -> Vec<u32> {
            vec![1; count]
        }
        fn decode_tokens_to_text(&self, _: &[u32]) -> String {
            "recorded".into()
        }
    }
    #[allow(clippy::type_complexity)]
    let norm = |t: f64, hashes: &[i128], api_time: f64| {
        WekaRequest::Normal(WekaNormalRequest {
            t,
            model: "test-model".into(),
            input_length: hashes.len() as i64 * 4,
            output_length: 1,
            hash_ids: hashes.to_vec(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(api_time),
            think_time: None,
        })
    };
    let trace = |requests: Vec<WekaRequest>| WekaTrace {
        id: "trace".into(),
        models: vec!["test-model".into()],
        block_size: 4,
        hash_id_scope: HashIdScope::Local,
        tool_tokens: 0,
        system_tokens: 0,
        requests,
        totals: None,
    };
    /// Every join must sit strictly after its branch's declaring turn.
    fn assert_joins_follow_declarations(convs: &[ReconstructedConversation]) {
        for conv in convs {
            for (join_pos, turn) in conv.turns.iter().enumerate() {
                for join in &turn.join_prerequisite {
                    let (decl_pos, _) = conv
                        .turns
                        .iter()
                        .enumerate()
                        .find(|(_, candidate)| {
                            candidate
                                .spawn_branch
                                .iter()
                                .any(|branch| branch.branch_id == join.branch_id)
                        })
                        .unwrap_or_else(|| panic!("join {:?} has no declaration", join.branch_id));
                    assert!(
                        decl_pos < join_pos,
                        "{}: join at turn {join_pos} must follow its declaration at turn {decl_pos}",
                        conv.session_id
                    );
                }
            }
        }
    }

    // (a) Canonical construction never emits the ordering.
    let subagent_trace = trace(vec![
        norm(0.0, &[1, 2], 2.0),
        WekaRequest::Subagent(WekaSubagentEntry {
            t: 1.0,
            agent_id: "a".into(),
            subagent_type: "Explore".into(),
            duration_ms: Some(1500),
            total_tokens: None,
            tool_use_count: None,
            status: "completed".into(),
            requests: vec![WekaInnerRequest::Normal(WekaNormalRequest {
                t: 1.0,
                model: "test-model".into(),
                input_length: 8,
                output_length: 1,
                hash_ids: vec![5, 6],
                input_types: vec![],
                output_types: vec![],
                stop: String::new(),
                api_time: Some(1.5),
                think_time: None,
            })],
            models: vec!["test-model".into()],
            tool_tokens: 0,
            system_tokens: 0,
        }),
        norm(3.0, &[1, 2, 3], 0.5),
        norm(4.0, &[1, 2], 0.1),
    ]);
    let convs = convert_trace_to_conversations(
        "trace",
        &subagent_trace,
        &mut StubSynth,
        &HashMap::new(),
        &WekaConfig::default(),
        &MainReconstructOptions::default(),
    )
    .unwrap();
    let root = convs
        .iter()
        .find(|conv| conv.session_id == "trace")
        .unwrap();
    let join_pos = root
        .turns
        .iter()
        .position(|turn| !turn.join_prerequisite.is_empty())
        .expect("the subagent trace produces a join");
    let decl_pos = root
        .turns
        .iter()
        .position(|turn| !turn.spawn_branch.is_empty())
        .expect("the subagent trace produces a declaration");
    assert!(
        decl_pos < join_pos,
        "subagent join at {join_pos} follows its declaration at {decl_pos}"
    );
    assert_joins_follow_declarations(&convs);

    // A zero-duration flat child TIED at its joining parent's timestamp:
    // source order keeps declaration and join distinct.
    let tied_flat_trace = trace(vec![
        norm(0.0, &[1, 2], 0.0),
        norm(1.0, &[1, 9], 0.0),
        norm(1.0, &[1, 2, 3], 0.0),
        norm(2.0, &[1, 2, 3, 4], 0.0),
    ]);
    let convs = convert_trace_to_conversations(
        "trace",
        &tied_flat_trace,
        &mut StubSynth,
        &HashMap::new(),
        &WekaConfig {
            split_flattened_agents: true,
            ..WekaConfig::default()
        },
        &MainReconstructOptions::default(),
    )
    .unwrap();
    let root = convs
        .iter()
        .find(|conv| conv.session_id == "trace")
        .unwrap();
    let join_pos = root
        .turns
        .iter()
        .position(|turn| !turn.join_prerequisite.is_empty())
        .expect("the tied flat trace produces a join");
    let decl_pos = root
        .turns
        .iter()
        .position(|turn| !turn.spawn_branch.is_empty())
        .expect("the tied flat trace produces a declaration");
    assert_eq!(decl_pos, 0, "the flat chain declares at the preceding turn");
    assert_eq!(
        join_pos, 1,
        "the zero-duration child joins at the next source row despite the tied timestamp"
    );
    assert_joins_follow_declarations(&convs);

    // (b) The reachable negative control: a hand-authored join at turn 0 whose
    // declaration sits at turn 1 is rejected explicitly at the static builder
    // boundary — `InvalidJoinOrder` naming the join and declaration positions —
    // instead of constructing a tree whose parked join could never release.
    let mut root = conversation("trace", "trace", None, &[Some(0.0), Some(10.0)], None);
    join_on(&mut root.turns[0], "trace:spawn:a", "trace::sa:a");
    spawn_overlap(&mut root.turns[1], "trace:spawn:a", "trace::sa:a", 10.0);
    let child = conversation("trace", "trace::sa:a", Some("trace"), &[Some(10.0)], None);
    let error = build_tree_specs(&[root, child])
        .expect_err("the static builder rejects a join before its declaration");
    assert!(
        matches!(
            &error,
            AgenticTreeError::InvalidJoinOrder {
                join_turn: 0,
                declaration_turn: 1,
                ..
            }
        ),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("turn 0") && message.contains("turn 1"),
        "the error names the join and declaration positions: {message}"
    );
    // A SAME-turn bound declaration is equally unreleasable (the join parks
    // its own turn before the branch's declaring turn can issue) and is
    // rejected with the same explicit error.
    let mut root = conversation("trace", "trace", None, &[Some(0.0), Some(10.0)], None);
    spawn_overlap(&mut root.turns[0], "trace:spawn:a", "trace::sa:a", 0.0);
    join_on(&mut root.turns[0], "trace:spawn:a", "trace::sa:a");
    let child = conversation("trace", "trace::sa:a", Some("trace"), &[Some(10.0)], None);
    let error = build_tree_specs(&[root, child])
        .expect_err("the static builder rejects a same-turn join/declaration");
    assert!(
        matches!(
            &error,
            AgenticTreeError::InvalidJoinOrder {
                join_turn: 0,
                declaration_turn: 0,
                ..
            }
        ),
        "unexpected error: {error}"
    );
    // Shape resolution fails closed on the same mis-ordering carried by a
    // hand-authored (forged) TreeSpec: the boundary never realizes the
    // unreleasable parked join.
    let mut root = conversation(
        "trace",
        "trace",
        None,
        &[Some(0.0), Some(10.0), Some(20.0)],
        None,
    );
    spawn_overlap(&mut root.turns[0], "trace:spawn:a", "trace::sa:a", 0.0);
    join_on(&mut root.turns[1], "trace:spawn:a", "trace::sa:a");
    let child = conversation("trace", "trace::sa:a", Some("trace"), &[Some(10.0)], None);
    let mut forged = build_tree_specs(&[root, child]).unwrap();
    forged[0].branches[0].declaring_turn_index = 2;
    let error = TreeShape::build(&forged[0])
        .expect_err("shape resolution rejects a join before its declaration");
    assert!(
        matches!(
            &error,
            AgenticTreeError::InvalidJoinOrder {
                join_turn: 1,
                declaration_turn: 2,
                ..
            }
        ),
        "unexpected error: {error}"
    );
}
