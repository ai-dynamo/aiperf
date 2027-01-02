// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Branch counters at actual driver dispatch, callback, gate, cutoff and phase sites.

#[path = "warmup_overflow_tests.rs"]
mod warmup_overflow_tests;

#[path = "return_child_gather_tests.rs"]
mod return_child_gather_tests;

#[path = "return_child_oracle_checkpoint_tests.rs"]
mod return_child_oracle_checkpoint_tests;

#[path = "late_parent_interception_tests.rs"]
mod late_parent_interception_tests;

#[path = "fail_fast_tests.rs"]
mod fail_fast_tests;

#[path = "branch_root_identity_tests.rs"]
mod branch_root_identity_tests;

use crate::agentx::synth::ChatMessage;
use crate::agentx::trajectory_snapshot::CanonicalTraceIndex;
use crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger;
use crate::timing::StopConfig;
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::registry::EndpointId;
use async_trait::async_trait;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use {
    crate::agentx::loader::JoinPrerequisite, crate::agentx::loader::ReconstructedConversation,
    crate::agentx::loader::ReconstructedTurn, crate::agentx::loader::SpawnBranch,
};
use {
    crate::multiturn::ConversationSource, crate::multiturn::NativeDatasetConversationSource,
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::prepare_resident_dataset,
};
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    crate::phase_decision::agentic_replay::drive::DispatchKind,
    crate::phase_decision::agentic_replay::drive::DriveConfig,
    crate::phase_decision::agentic_replay::drive::Driver,
};
use {
    crate::phase_decision::agentic_replay::instance::FirstDisposition,
    crate::phase_decision::agentic_replay::instance::InstanceBook,
    crate::phase_decision::agentic_replay::instance::MemberState,
    crate::phase_decision::agentic_replay::instance::ParkedTurn,
    crate::phase_decision::agentic_replay::instance::RegistrationOrigin,
};
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};
use {
    crate::scheduling::scheduled::ScheduledRuntime, crate::scheduling::scheduled::TurnDispatcher,
};
use {
    aiperf_core::dispatch::turn::PreparedTurnResponse,
    aiperf_core::dispatch::turn::RuntimeSessionBackend,
    aiperf_core::dispatch::turn::SampledSession, aiperf_core::dispatch::turn::TurnBuildOptions,
    aiperf_core::dispatch::turn::TurnMetadata, aiperf_core::dispatch::turn::TurnToSend,
};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};
const MS: i64 = 1_000_000;

struct Dispatch {
    clock: Rc<dyn Clock>,
    state: CompletionError,
    calls: Cell<usize>,
}

#[async_trait(?Send)]
impl TurnDispatcher for Dispatch {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.calls.set(self.calls.get() + 1);
        let start = self.clock.now_ns();
        // The nested fixture must park its parent's continuation before the
        // grandchild finishes. Root/direct-child fixtures keep their 1ms delay.
        let delay = if turn.agent_depth > 1 { 2 * MS } else { MS };
        self.clock.clone().sleep(delay).await;
        Ok(outcome(start, self.clock.now_ns(), self.state))
    }
}

/// `(conversation_id, turn_index, entry_ns, start_ns)` per dispatch.
type TimingDispatchLog = Rc<RefCell<Vec<(String, usize, i64, i64)>>>;

/// A dispatcher that reports the captured client HTTP start after a modeled
/// materialization gap and logs each dispatch entry and start.
struct TimingDispatch {
    clock: Rc<dyn Clock>,
    start_gap_ns: i64,
    /// Dispatch log shared with the test.
    log: TimingDispatchLog,
}

#[async_trait(?Send)]
impl TurnDispatcher for TimingDispatch {
    fn supports_transport_start(&self) -> bool {
        true
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.dispatch_turn_with_start(turn, observer, on_first_token, &|_| {})
            .await
    }

    async fn dispatch_turn_with_start(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let entry_ns = self.clock.now_ns();
        self.clock.clone().sleep(self.start_gap_ns).await;
        let start_ns = self.clock.now_ns();
        self.log.borrow_mut().push((
            turn.conversation_id.clone(),
            turn.turn_index,
            entry_ns,
            start_ns,
        ));
        on_transport_start(start_ns);
        self.clock.clone().sleep(MS).await;
        Ok(outcome(
            start_ns,
            self.clock.now_ns(),
            CompletionError::Absent,
        ))
    }
}

fn outcome(start_ns: i64, end_ns: i64, state: CompletionError) -> TurnDispatchOutcome {
    // Both outcomes intentionally share Canceled and misleading diagnostics.
    // Only the actual record's error presence distinguishes clean from 499.
    let mut record = RequestRecord::started(start_ns);
    record.end_ns = Some(end_ns);
    if state == CompletionError::Present {
        record.error = Some(ErrorDetails::cancelled("request policy cancellation"));
    }
    TurnDispatchOutcome {
        completion_error: CompletionError::from_record(&record),
        start_ns,
        end_ns,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Canceled,
        response_text: String::new(),
        model_response: ModelResponseMetadata {
            error_kind: Some("not-authoritative".into()),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: Some(0),
        http: Default::default(),
    }
}

fn no_record_cancellation(start_ns: i64, end_ns: i64) -> TurnDispatchOutcome {
    TurnDispatchOutcome {
        completion_error: CompletionError::Absent,
        start_ns,
        end_ns,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Canceled,
        response_text: String::new(),
        model_response: ModelResponseMetadata {
            error_kind: Some("dispatch_cancelled".into()),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    }
}

fn turn(timestamp_ms: f64, delay_ms: Option<f64>, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(0.0),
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

/// A linear conversation at `id` with the given recorded turn timestamps.
fn conversation(
    root: &str,
    id: &str,
    parent: Option<&str>,
    timestamps: &[f64],
) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: root.into(),
        parent_conversation_id: parent.map(str::to_string),
        turns: timestamps
            .iter()
            .enumerate()
            .map(|(index, ts)| turn(*ts, (index > 0).then_some(10.0), &format!("{id} q{index}")))
            .collect(),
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

fn source(conversations: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = crate::agentx::source_programs::compile_dataset(
        conversations,
        true,
        false,
        CacheBustTarget::None,
        crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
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
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

struct FaultSource {
    inner: Box<dyn ConversationSource>,
    fail_mint: bool,
    mints: Rc<Cell<usize>>,
    builds: Rc<Cell<usize>>,
}

impl ConversationSource for FaultSource {
    // Fault-injection fixture uses an explicitly local, direct-only scope.
    fn identity_basis(&self) -> Option<crate::multiturn::IdentityBasis> {
        Some(crate::multiturn::IdentityBasis::LocalDeclared)
    }

    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.inner.conversations()
    }

    fn next(&mut self, _: Option<String>) -> anyhow::Result<SampledSession> {
        anyhow::bail!("fixed replay must not draw from the sampler")
    }

    fn session_for(&self, id: &str, correlation: String) -> anyhow::Result<SampledSession> {
        if id != "root" {
            return self.inner.session_for(id, correlation);
        }
        self.mints.set(self.mints.get() + 1);
        if self.fail_mint {
            anyhow::bail!("injected initial join mint failure");
        }
        let mut session = self.inner.session_for(id, correlation)?;
        session.backend = Rc::new(FaultBackend::new(
            session.backend.clone(),
            self.builds.clone(),
        ));
        Ok(session)
    }
}

struct FaultBackend {
    inner: Rc<dyn RuntimeSessionBackend>,
    builds: Rc<Cell<usize>>,
    clock: Option<Rc<dyn Clock>>,
    build_times: Rc<RefCell<Vec<i64>>>,
    responses: Rc<RefCell<Vec<aiperf_core::model::exchange::credit::TurnResponse>>>,
    captures: Rc<Cell<usize>>,
    capture_delay_ns: i64,
    fail_continuation: bool,
}

impl FaultBackend {
    fn new(inner: Rc<dyn RuntimeSessionBackend>, builds: Rc<Cell<usize>>) -> Self {
        Self {
            inner,
            builds,
            clock: None,
            build_times: Rc::new(RefCell::new(Vec::new())),
            responses: Rc::new(RefCell::new(Vec::new())),
            captures: Rc::new(Cell::new(0)),
            capture_delay_ns: 0,
            fail_continuation: false,
        }
    }
}

impl std::fmt::Debug for FaultBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FaultBackend")
            .field("builds", &self.builds)
            .field("capture_delay_ns", &self.capture_delay_ns)
            .field("fail_continuation", &self.fail_continuation)
            .finish_non_exhaustive()
    }
}

impl RuntimeSessionBackend for FaultBackend {
    fn prepare_reply_capture(
        &self,
        response: aiperf_core::model::exchange::credit::TurnResponse,
    ) -> aiperf_core::dispatch::turn::ReplyCapturePreparation {
        self.captures.set(self.captures.get() + 1);
        let preparation = self.inner.prepare_reply_capture(response);
        let Some(clock) = self.clock.clone().filter(|_| self.capture_delay_ns > 0) else {
            return preparation;
        };
        let delay_ns = self.capture_delay_ns;
        aiperf_core::dispatch::turn::ReplyCapturePreparation::pending(async move {
            clock.sleep(delay_ns).await;
            Ok(preparation.await?.into_response())
        })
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
        _: &SampledSession,
        index: usize,
        _: Option<usize>,
        _: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        assert_eq!(index, 1);
        self.builds.set(self.builds.get() + 1);
        anyhow::bail!("injected initial join build failure")
    }

    fn next_metadata(&self, index: usize) -> anyhow::Result<TurnMetadata> {
        self.inner.next_metadata(index)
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
        num_turns: usize,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.builds.set(self.builds.get() + 1);
        if let Some(clock) = &self.clock {
            self.build_times.borrow_mut().push(clock.now_ns());
        }
        self.responses
            .borrow_mut()
            .push(response.response().clone());
        if self.fail_continuation {
            anyhow::bail!("injected live continuation build failure");
        }
        self.inner
            .build_next_turn_at(owner, index, num_turns, response, options)
    }
}

fn rows() -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0]);
    spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
    join_on(&mut root.turns[1], "b", "child");
    vec![
        root,
        conversation("root", "child", Some("root"), &[0.0, 100.0]),
    ]
}

fn fixture_config(
    rows: &[ReconstructedConversation],
    t_star: f64,
    phase: AgenticPhase,
) -> AgenticReplayConfig {
    let trees = Rc::new(build_tree_specs(rows).unwrap());
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", t_star)
        .unwrap()
        .unwrap();
    AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "event-regression".into(),
        cache_bust_target: CacheBustTarget::None,
        trees,
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: vec!["root".into()],
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: None,
    }
}

fn setup(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    t_star: f64,
    phase: AgenticPhase,
    gate_active: bool,
    stop_at_ms: Option<i64>,
) -> Rc<Driver> {
    setup_state(
        clock,
        rows,
        t_star,
        phase,
        gate_active,
        stop_at_ms,
        CompletionError::Absent,
    )
}

#[allow(clippy::too_many_arguments)]
fn setup_state(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    t_star: f64,
    phase: AgenticPhase,
    gate_active: bool,
    stop_at_ms: Option<i64>,
    state: CompletionError,
) -> Rc<Driver> {
    setup_policy(
        clock,
        rows,
        t_star,
        phase,
        gate_active,
        StopConfig {
            expected_duration_ns: stop_at_ms.map(|ms| ms * MS),
            ..Default::default()
        },
        state,
        false,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn setup_policy(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    t_star: f64,
    phase: AgenticPhase,
    gate_active: bool,
    stop: StopConfig,
    state: CompletionError,
    chain: bool,
    zero_idle: bool,
    fail_fast: bool,
) -> Rc<Driver> {
    let dispatcher = Rc::new(Dispatch {
        clock: clock.clone(),
        state,
        calls: Cell::new(0),
    });
    setup_policy_with_dispatcher(
        clock,
        rows,
        t_star,
        phase,
        gate_active,
        stop,
        chain,
        zero_idle,
        fail_fast,
        dispatcher,
    )
}

#[allow(clippy::too_many_arguments)]
fn setup_policy_with_dispatcher(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    t_star: f64,
    phase: AgenticPhase,
    gate_active: bool,
    stop: StopConfig,
    chain: bool,
    zero_idle: bool,
    fail_fast: bool,
    dispatcher: Rc<dyn TurnDispatcher>,
) -> Rc<Driver> {
    let duration_bound = stop.expected_duration_ns.is_some();
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        dispatcher,
        stop,
        duration_bound,
        match phase {
            AgenticPhase::Warmup => crate::timing::Phase::Warmup,
            AgenticPhase::Profiling => crate::timing::Phase::Profiling,
        },
    );
    let config = fixture_config(rows, t_star, phase);
    let (shapes, roots) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&config.trees).unwrap();
    let book = Rc::new(RefCell::new(
        InstanceBook::realize_plan(
            &config.lanes,
            &shapes,
            &roots,
            config.benchmark_id.clone(),
            CacheBustTarget::None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap(),
    ));
    let ledger = Rc::new(RefCell::new(AgenticBranchLedger::default()));
    crate::phase_decision::agentic_replay::phase::register_phase_members(&book, &shapes, &ledger);
    let gate = super::prepare_replay_gate(
        &book.borrow(),
        super::prepare_predecessors(&shapes),
        (phase == AgenticPhase::Profiling)
            .then_some(config.root_idle_gap_cap_seconds)
            .flatten(),
        gate_active,
    )
    .unwrap();
    let driver = Driver::new(
        runtime,
        Rc::new(RefCell::new(source(rows))),
        book,
        Rc::new(shapes),
        config.lanes.clone(),
        None,
        DriveConfig {
            phase,
            priming: false,
            chain,
            zero_idle,
            build_options: TurnBuildOptions::default(),
            quota_per_lane: None,
            recycle_on_drain: false,
            gate_active,
            fail_fast,
        },
        ledger,
        gate,
    );
    driver.open_leases();
    driver
}

fn credit(driver: &Rc<Driver>, occurrence: usize, final_turn: bool) -> IssuedCredit {
    let turn = driver.build_next(0, occurrence).unwrap();
    let mut credit = turn.to_issued_credit(1, driver.runtime.now_ns(), None);
    if final_turn {
        credit.num_turns = credit.turn_index + 1;
    }
    credit
}

#[test]
fn built_child_turn_distinguishes_spawn_from_fork_and_stamps_parent_correlation() {
    for mode_fork in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[0].spawn_branch[0].mode_fork = mode_fork;
            let driver = setup(
                runtime_clock,
                &rows,
                5.0,
                AgenticPhase::Profiling,
                false,
                None,
            );
            let parent_session_id = driver.book.borrow().lanes[0].as_ref().unwrap().members[0]
                .session_id
                .clone();
            assert!(parent_session_id.is_some());
            let turn = driver.build_next(0, 1).unwrap();
            assert_eq!(turn.is_spawn, !mode_fork);
            assert_eq!(
                turn.parent_correlation_id.as_deref(),
                parent_session_id.as_deref()
            );
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn actual_dispatch_callback_uses_record_error_not_canceled_terminal_or_diagnostics() {
    for state in [CompletionError::Absent, CompletionError::Present] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let driver = setup_state(
                runtime_clock,
                &rows(),
                5.0,
                AgenticPhase::Profiling,
                false,
                None,
                state,
            );
            let turn = driver.build_next(0, 1).unwrap();
            assert!(driver.issue(0, 1, turn, 0, DispatchKind::Member));
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            let s = driver.ledger.borrow().snapshot();
            assert_eq!(
                s.children_completed,
                u64::from(state == CompletionError::Absent)
            );
            assert_eq!(
                s.children_errored,
                u64::from(state == CompletionError::Present)
            );
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn canceled_clean_vs_real_error_and_absent_or_late_callbacks() {
    for (state, without_record) in [
        (CompletionError::Absent, false),
        (CompletionError::Present, false),
        (CompletionError::Absent, true),
    ] {
        for completed_phase in [false, true] {
            let clock = Rc::new(SimClock::new());
            let runtime_clock: Rc<dyn Clock> = clock.clone();
            let result = drive_sim(clock, move |_| async move {
                let driver = setup(
                    runtime_clock,
                    &rows(),
                    5.0,
                    AgenticPhase::Profiling,
                    false,
                    None,
                );
                let credit = credit(&driver, 1, true);
                driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
                    FirstDisposition::Issued;
                if completed_phase {
                    driver.complete_phase();
                }
                let before = driver.book.borrow().lanes[0].as_ref().unwrap().members[1].next_index;
                let returned = if without_record {
                    no_record_cancellation(0, MS)
                } else {
                    outcome(0, MS, state)
                };
                driver.on_return(0, 1, &credit, &returned).await;
                let s = driver.ledger.borrow().snapshot();
                let eligible = !completed_phase;
                assert_eq!(
                    s.children_completed,
                    u64::from(eligible && state == CompletionError::Absent)
                );
                assert_eq!(
                    s.children_errored,
                    u64::from(eligible && state == CompletionError::Present)
                );
                if !eligible {
                    assert_eq!(
                        driver.book.borrow().lanes[0].as_ref().unwrap().members[1].next_index,
                        before
                    );
                }
                driver.close_leases();
            });
            assert!(!result.deadlocked);
        }
    }
}

#[test]
fn live_waiting_join_defers_body_and_anchors_delay_at_interception() {
    for child_end_ms in [160, 180] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].delay_ms = Some(50.0);
            rows[1].turns.truncate(1);
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                false,
                false,
            );
            let parent_credit = credit(&driver, 0, false);
            let child_credit = credit(&driver, 1, true);
            let builds = Rc::new(Cell::new(0));
            let (build_times, captures, responses) = {
                let mut book = driver.book.borrow_mut();
                let session = book.lanes[0].as_mut().unwrap().members[0]
                    .session
                    .as_mut()
                    .unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.clock = Some(runtime_clock.clone());
                let probes = (
                    backend.build_times.clone(),
                    backend.captures.clone(),
                    backend.responses.clone(),
                );
                session.backend = Rc::new(backend);
                probes
            };
            runtime_clock.clone().sleep(120 * MS).await;
            let mut returned = outcome(0, 100 * MS, CompletionError::Absent);
            returned.terminal = ReplayTerminalStatus::Completed;
            returned.response_text = "saved-live-reply".to_owned();
            returned.completion_tokens = Some(3);
            driver.on_return(0, 0, &parent_credit, &returned).await;
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.members[0].next_index, 1);
                assert_eq!(instance.parked_joins.len(), 1);
                assert_eq!(instance.parked_joins[0].target_ns, 170 * MS);
                assert!(matches!(
                    instance.parked_joins[0].turn,
                    ParkedTurn::UnbuiltContinuation { .. }
                ));
            }
            assert_eq!(builds.get(), 0);
            runtime_clock.clone().sleep((child_end_ms - 120) * MS).await;
            driver
                .on_return(
                    0,
                    1,
                    &child_credit,
                    &outcome(0, child_end_ms * MS, CompletionError::Absent),
                )
                .await;
            if child_end_ms < 170 {
                assert_eq!(builds.get(), 0);
                runtime_clock.clone().sleep(9 * MS).await;
                assert_eq!(builds.get(), 0);
            } else {
                assert_eq!(builds.get(), 1);
            }
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(builds.get(), 1);
            assert_eq!(&*build_times.borrow(), &[child_end_ms.max(170) * MS]);
            assert_eq!(captures.get(), 1);
            let responses = responses.borrow();
            assert_eq!(responses.len(), 1);
            assert_eq!(responses[0].text, "saved-live-reply");
            assert_eq!(responses[0].completion_tokens, Some(3));
            assert_eq!(responses[0].terminal, ReplayTerminalStatus::Completed);
            drop(responses);
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            assert!(!driver.runtime.has_fatal_error());
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert!(instance.parked_joins.is_empty());
            assert_eq!(instance.gate_pending, 0);
            drop(book);
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn live_waiting_join_preserves_custody_across_reply_preparation() {
    for stop in ["ready", "fatal", "cutoff"] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].delay_ms = Some(50.0);
            rows[1].turns.truncate(1);
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig {
                    expected_duration_ns: (stop == "cutoff").then_some(165 * MS),
                    ..Default::default()
                },
                CompletionError::Absent,
                true,
                false,
                false,
            );
            let parent_credit = credit(&driver, 0, false);
            let child_credit = credit(&driver, 1, true);
            let builds = Rc::new(Cell::new(0));
            let (root_uuid, session_id, build_times, captures) = {
                let mut book = driver.book.borrow_mut();
                let instance = book.lanes[0].as_mut().unwrap();
                // Read the identity before the mutable borrow of `members`
                // below: the accessor takes `&self`.
                let root_uuid = instance.root_uuid();
                let member = &mut instance.members[0];
                let session = member.session.as_mut().unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.clock = Some(runtime_clock.clone());
                backend.capture_delay_ns = 60 * MS;
                let probes = (
                    root_uuid,
                    member.session_id.clone(),
                    backend.build_times.clone(),
                    backend.captures.clone(),
                );
                session.backend = Rc::new(backend);
                probes
            };
            runtime_clock.clone().sleep(120 * MS).await;
            let parent_outcome = outcome(0, 100 * MS, CompletionError::Absent);
            let parent_return = driver.on_return(0, 0, &parent_credit, &parent_outcome);
            let control = async {
                runtime_clock.clone().sleep(40 * MS).await;
                {
                    let book = driver.book.borrow();
                    let instance = book.lanes[0].as_ref().unwrap();
                    assert_eq!(instance.root_uuid(), root_uuid);
                    assert_eq!(instance.members[0].session_id, session_id);
                    assert_eq!(instance.members[0].state, MemberState::Live);
                    assert_eq!(instance.members[0].next_index, 1);
                    assert!(instance.parked_joins.is_empty());
                }
                assert_eq!(builds.get(), 0);
                assert_eq!(captures.get(), 1);
                driver
                    .on_return(
                        0,
                        1,
                        &child_credit,
                        &outcome(0, 160 * MS, CompletionError::Absent),
                    )
                    .await;
                if stop != "ready" {
                    runtime_clock.clone().sleep(5 * MS).await;
                    if stop == "fatal" {
                        driver
                            .runtime
                            .record_fatal_error(anyhow::anyhow!("injected phase failure"));
                    } else {
                        driver.settle_cutoff();
                    }
                }
            };
            tokio::join!(parent_return, control);
            if stop == "fatal" {
                driver.settle_cutoff();
            }
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(captures.get(), 1);
            assert_eq!(builds.get(), usize::from(stop == "ready"));
            assert_eq!(
                &*build_times.borrow(),
                if stop == "ready" {
                    &[180 * MS][..]
                } else {
                    &[]
                }
            );
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                u64::from(stop == "ready")
            );
            assert_eq!(driver.runtime.has_fatal_error(), stop == "fatal");
            driver.close_leases();
        });
        assert!(!result.deadlocked, "{stop}");
    }
}

#[test]
fn live_waiting_join_build_failure_is_deferred_and_cutoff_skips_it() {
    for cutoff in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].delay_ms = Some(50.0);
            rows[1].turns.truncate(1);
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig {
                    expected_duration_ns: cutoff.then_some(165 * MS),
                    ..Default::default()
                },
                CompletionError::Absent,
                true,
                false,
                false,
            );
            let parent_credit = credit(&driver, 0, false);
            let child_credit = credit(&driver, 1, true);
            let builds = Rc::new(Cell::new(0));
            let mints = Rc::new(Cell::new(0));
            *driver.source.borrow_mut() = Box::new(FaultSource {
                inner: source(&rows),
                fail_mint: true,
                mints: mints.clone(),
                builds: builds.clone(),
            });
            {
                let mut book = driver.book.borrow_mut();
                let session = book.lanes[0].as_mut().unwrap().members[0]
                    .session
                    .as_mut()
                    .unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.fail_continuation = true;
                session.backend = Rc::new(backend);
            }
            runtime_clock.clone().sleep(120 * MS).await;
            driver
                .on_return(
                    0,
                    0,
                    &parent_credit,
                    &outcome(0, 100 * MS, CompletionError::Absent),
                )
                .await;
            assert_eq!((mints.get(), builds.get()), (0, 0));
            runtime_clock.clone().sleep(40 * MS).await;
            driver
                .on_return(
                    0,
                    1,
                    &child_credit,
                    &outcome(0, 160 * MS, CompletionError::Absent),
                )
                .await;
            assert_eq!((mints.get(), builds.get()), (0, 0));
            if cutoff {
                runtime_clock.clone().sleep(6 * MS).await;
                driver.runtime.scheduler().cancel_pending();
                driver.settle_cutoff();
            }
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(mints.get(), 0);
            assert_eq!(builds.get(), usize::from(!cutoff));
            assert_eq!(driver.runtime.admission_state().requests_sent, 0);
            assert!(!driver.runtime.has_fatal_error());
            assert_eq!(driver.ledger.borrow().snapshot().children_errored, 0);
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(
                instance.members[0].state,
                if cutoff {
                    MemberState::Live
                } else {
                    MemberState::Terminal
                }
            );
            assert_eq!(instance.members[0].next_index, 1);
            assert!(instance.parked_joins.is_empty());
            assert_eq!(instance.gate_pending, 0);
            drop(book);
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn live_waiting_join_retains_reply_until_replay_release_or_cutoff() {
    for cutoff in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].delay_ms = Some(50.0);
            rows[1].turns.truncate(1);
            spawn_overlap(&mut rows[0].turns[0], "peer-branch", "peer", 0.0);
            rows[0].turns[0].spawn_branch[1].source_order = 1;
            rows.push(conversation("root", "peer", Some("root"), &[20.0]));
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                true,
                StopConfig {
                    expected_duration_ns: cutoff.then_some(195 * MS),
                    ..Default::default()
                },
                CompletionError::Absent,
                true,
                false,
                false,
            );
            assert!(
                super::prepare_predecessors(&driver.shapes)[&super::ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 1,
                }]
                    .contains(&super::ReplayTurnKey {
                        conversation_id: "peer".into(),
                        turn_index: 0,
                    })
            );
            let parent_credit = credit(&driver, 0, false);
            let child_credit = credit(&driver, 1, true);
            let builds = Rc::new(Cell::new(0));
            let build_times = {
                let mut book = driver.book.borrow_mut();
                let session = book.lanes[0].as_mut().unwrap().members[0]
                    .session
                    .as_mut()
                    .unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.clock = Some(runtime_clock.clone());
                let times = backend.build_times.clone();
                session.backend = Rc::new(backend);
                times
            };
            let peer = driver
                .prepare_initial_profiling_member(0, 2, 200 * MS, false)
                .unwrap();
            driver.arm_initial_profiling_member(peer);
            runtime_clock.clone().sleep(120 * MS).await;
            driver
                .on_return(
                    0,
                    0,
                    &parent_credit,
                    &outcome(0, 100 * MS, CompletionError::Absent),
                )
                .await;
            runtime_clock.clone().sleep(40 * MS).await;
            driver
                .on_return(
                    0,
                    1,
                    &child_credit,
                    &outcome(0, 160 * MS, CompletionError::Absent),
                )
                .await;
            runtime_clock.clone().sleep(20 * MS).await;
            assert_eq!(builds.get(), 0);
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert!(instance.parked_joins.is_empty());
                assert_eq!(instance.gate_pending, 1);
                assert_eq!(instance.members[0].next_index, 1);
                let parked = driver.parked.borrow();
                assert_eq!(parked.len(), 1);
                assert!(matches!(
                    parked.values().next().unwrap().turn,
                    ParkedTurn::UnbuiltContinuation { .. }
                ));
            }
            assert_eq!(driver.ledger.borrow().snapshot().parents_resumed, 1);
            if cutoff {
                runtime_clock.clone().sleep(16 * MS).await;
                driver.runtime.scheduler().cancel_pending();
                driver.settle_cutoff();
            }
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(builds.get(), usize::from(!cutoff));
            assert_eq!(
                &*build_times.borrow(),
                if cutoff { &[] } else { &[201 * MS][..] }
            );
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                if cutoff { 0 } else { 2 }
            );
            assert!(driver.parked.borrow().is_empty());
            assert_eq!(
                driver.book.borrow().lanes[0].as_ref().unwrap().gate_pending,
                0
            );
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn live_continuation_preserves_satisfied_join_and_zero_idle_timing() {
    for zero_idle in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].delay_ms = Some(50.0);
            rows[1].turns.truncate(1);
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                zero_idle,
                false,
            );
            let parent_credit = credit(&driver, 0, false);
            let child_credit = credit(&driver, 1, true);
            let builds = Rc::new(Cell::new(0));
            let build_times = {
                let mut book = driver.book.borrow_mut();
                let session = book.lanes[0].as_mut().unwrap().members[0]
                    .session
                    .as_mut()
                    .unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.clock = Some(runtime_clock.clone());
                let times = backend.build_times.clone();
                session.backend = Rc::new(backend);
                times
            };
            let mut child_credit = Some(child_credit);
            if !zero_idle {
                runtime_clock.clone().sleep(110 * MS).await;
                driver
                    .on_return(
                        0,
                        1,
                        &child_credit.take().unwrap(),
                        &outcome(0, 110 * MS, CompletionError::Absent),
                    )
                    .await;
                runtime_clock.clone().sleep(10 * MS).await;
            } else {
                runtime_clock.clone().sleep(120 * MS).await;
            }
            driver
                .on_return(
                    0,
                    0,
                    &parent_credit,
                    &outcome(0, 100 * MS, CompletionError::Absent),
                )
                .await;
            if zero_idle {
                assert_eq!(builds.get(), 0);
                assert_eq!(
                    driver.book.borrow().lanes[0].as_ref().unwrap().parked_joins[0].target_ns,
                    120 * MS
                );
                runtime_clock.clone().sleep(40 * MS).await;
                driver
                    .on_return(
                        0,
                        1,
                        &child_credit.take().unwrap(),
                        &outcome(0, 160 * MS, CompletionError::Absent),
                    )
                    .await;
            } else {
                assert_eq!(builds.get(), 1);
                assert!(
                    driver.book.borrow().lanes[0]
                        .as_ref()
                        .unwrap()
                        .parked_joins
                        .is_empty()
                );
                runtime_clock.clone().sleep(29 * MS).await;
                assert_eq!(driver.runtime.admission_state().requests_sent, 0);
            }
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(builds.get(), 1);
            assert_eq!(
                &*build_times.borrow(),
                &[if zero_idle { 160 * MS } else { 120 * MS }]
            );
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn initial_waiting_join_builds_only_after_children_and_deadline() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        rows[1].turns[1].timestamp_ms = Some(20.0);
        let driver = setup(
            runtime_clock.clone(),
            &rows,
            5.0,
            AgenticPhase::Profiling,
            true,
            None,
        );
        if let Some(prepared) = driver.prepare_initial_profiling_member(0, 0, 50 * MS, false) {
            driver.arm_initial_profiling_member(prepared);
        };
        if let Some(prepared) = driver.prepare_initial_profiling_member(0, 1, 10 * MS, false) {
            driver.arm_initial_profiling_member(prepared);
        };
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert!(matches!(
                instance.parked_joins[0].turn,
                ParkedTurn::Unbuilt { .. }
            ));
            assert!(instance.members[0].session.is_none());
            assert!(!instance.members[0].built_any);
        }
        runtime_clock.clone().sleep(20 * MS).await;
        assert!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[0]
                .session
                .is_none()
        );
        driver.runtime.scheduler().wait_idle().await;
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert!(instance.members[0].built_any);
        assert_eq!(instance.members[0].next_index, 2);
        assert_eq!(driver.runtime.admission_state().requests_sent, 2);
        assert!(!driver.runtime.has_fatal_error());
        drop(book);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn preregistered_initial_members_settle_cutoff_without_timer_enrollment() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            true,
            Some(1),
        );
        let parent = driver
            .prepare_initial_profiling_member(0, 0, 50 * MS, false)
            .unwrap();
        let child = driver
            .prepare_initial_profiling_member(0, 1, 100 * MS, false)
            .unwrap();
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.armed_timers, 0);
            assert_eq!(instance.parked_joins.len(), 1);
            assert!(instance.members[1].pending_dispatch);
        }
        runtime_clock.clone().sleep(2 * MS).await;
        driver.settle_cutoff();
        driver.arm_initial_profiling_member(parent);
        driver.arm_initial_profiling_member(child);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.children_truncated, 1);
        assert_eq!(stats.children_completed, 0);
        assert_eq!(stats.parents_suspended, 1);
        assert_eq!(stats.parents_resumed, 0);
        assert_eq!(stats.joins_suppressed, 1);
        assert_eq!(driver.runtime.admission_state().requests_sent, 0);
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert!(instance.parked_joins.is_empty());
        assert_eq!(instance.gate_pending, 0);
        assert_eq!(instance.armed_timers, 0);
        assert!(
            instance
                .members
                .iter()
                .all(|member| member.session.is_none())
        );
        assert!(instance.members.iter().all(|member| !member.built_any));
        drop(book);
        driver.settle_cutoff();
        assert_eq!(driver.ledger.borrow().snapshot(), stats);
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn initial_waiting_join_retains_metadata_until_gate_release_or_cutoff() {
    for cutoff in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[1].turns[1].timestamp_ms = Some(20.0);
            spawn_overlap(&mut rows[0].turns[0], "peer-branch", "peer", 0.0);
            rows[0].turns[0].spawn_branch[1].source_order = 1;
            rows.push(conversation("root", "peer", Some("root"), &[0.0, 20.0]));
            let driver = setup(
                runtime_clock.clone(),
                &rows,
                5.0,
                AgenticPhase::Profiling,
                true,
                cutoff.then_some(70),
            );
            let predecessors = super::prepare_predecessors(&driver.shapes);
            assert!(
                predecessors[&super::ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 1,
                }]
                    .contains(&super::ReplayTurnKey {
                        conversation_id: "peer".into(),
                        turn_index: 1,
                    })
            );
            assert_eq!(
                driver.book.borrow().lanes[0].as_ref().unwrap().members[2].next_index,
                1
            );
            if let Some(prepared) = driver.prepare_initial_profiling_member(0, 0, 50 * MS, false) {
                driver.arm_initial_profiling_member(prepared);
            };
            if let Some(prepared) = driver.prepare_initial_profiling_member(0, 1, 10 * MS, false) {
                driver.arm_initial_profiling_member(prepared);
            };
            if let Some(prepared) = driver.prepare_initial_profiling_member(0, 2, 80 * MS, false) {
                driver.arm_initial_profiling_member(prepared);
            };
            runtime_clock.clone().sleep(60 * MS).await;
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert!(instance.parked_joins.is_empty());
                assert_eq!(instance.gate_pending, 1);
                assert!(instance.members[0].session.is_none());
                assert!(!instance.members[0].built_any);
                let parked = driver.parked.borrow();
                assert_eq!(parked.len(), 1);
                let retained = parked.values().next().unwrap();
                assert!(matches!(retained.kind, DispatchKind::Join));
                assert!(matches!(retained.turn, ParkedTurn::Unbuilt { .. }));
                assert_eq!(retained.turn.conversation_id(), "root");
                assert_eq!(retained.turn.turn_index(), 1);
            }
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            assert_eq!(driver.ledger.borrow().snapshot().parents_resumed, 1);
            if cutoff {
                runtime_clock.clone().sleep(15 * MS).await;
                driver.runtime.scheduler().cancel_pending();
                driver.settle_cutoff();
            } else {
                driver.runtime.scheduler().wait_idle().await;
            }
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.gate_pending, 0);
                assert!(instance.parked_joins.is_empty());
                assert_eq!(instance.members[0].built_any, !cutoff);
                assert_eq!(instance.members[0].session.is_none(), cutoff);
                assert_eq!(instance.members[0].next_index, if cutoff { 1 } else { 2 });
            }
            assert!(driver.parked.borrow().is_empty());
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                if cutoff { 1 } else { 3 }
            );
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(stats.parents_suspended, 1);
            assert_eq!(stats.parents_resumed, 1);
            assert_eq!(stats.joins_suppressed, 0);
            assert_eq!(stats.children_completed, if cutoff { 1 } else { 2 });
            assert_eq!(stats.children_truncated, u64::from(cutoff));
            assert!(!driver.runtime.has_fatal_error());
            driver.settle_cutoff();
            assert_eq!(driver.ledger.borrow().snapshot(), stats);
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn initial_waiting_join_defers_mint_and_build_failures_and_skips_them_at_cutoff() {
    for fail_mint in [false, true] {
        for cutoff in [false, true] {
            let clock = Rc::new(SimClock::new());
            let runtime_clock: Rc<dyn Clock> = clock.clone();
            let result = drive_sim(clock, move |_| async move {
                let mut rows = rows();
                rows[1].turns[1].timestamp_ms = Some(20.0);
                let driver = setup(
                    runtime_clock.clone(),
                    &rows,
                    5.0,
                    AgenticPhase::Profiling,
                    true,
                    cutoff.then_some(40),
                );
                let root_session_id = driver.book.borrow().lanes[0].as_ref().unwrap().members[0]
                    .session_id
                    .clone();
                assert!(root_session_id.is_some());
                let mints = Rc::new(Cell::new(0));
                let builds = Rc::new(Cell::new(0));
                *driver.source.borrow_mut() = Box::new(FaultSource {
                    inner: source(&rows),
                    fail_mint,
                    mints: mints.clone(),
                    builds: builds.clone(),
                });
                if let Some(prepared) =
                    driver.prepare_initial_profiling_member(0, 0, 50 * MS, false)
                {
                    driver.arm_initial_profiling_member(prepared);
                };
                if let Some(prepared) =
                    driver.prepare_initial_profiling_member(0, 1, 10 * MS, false)
                {
                    driver.arm_initial_profiling_member(prepared);
                };
                runtime_clock.clone().sleep(30 * MS).await;
                assert_eq!((mints.get(), builds.get()), (0, 0));
                assert!(!driver.runtime.has_fatal_error());
                assert_eq!(driver.runtime.admission_state().requests_sent, 1);
                if cutoff {
                    runtime_clock.clone().sleep(15 * MS).await;
                    driver.runtime.scheduler().cancel_pending();
                    driver.settle_cutoff();
                } else {
                    driver.runtime.scheduler().wait_idle().await;
                }
                assert_eq!(mints.get(), usize::from(!cutoff));
                assert_eq!(builds.get(), usize::from(!cutoff && !fail_mint));
                assert_eq!(driver.runtime.has_fatal_error(), !cutoff);
                assert_eq!(driver.runtime.admission_state().requests_sent, 1);
                {
                    let book = driver.book.borrow();
                    let instance = book.lanes[0].as_ref().unwrap();
                    assert_eq!(instance.members[0].next_index, 1);
                    assert!(!instance.members[0].built_any);
                    if cutoff {
                        assert_eq!(instance.members[0].state, MemberState::Live);
                        assert_eq!(instance.members[0].session_id, root_session_id);
                        assert!(instance.members[0].session.is_none());
                    } else {
                        assert_eq!(instance.members[0].state, MemberState::Terminal);
                        assert!(instance.members[0].session_id.is_none());
                    }
                }
                let stats = driver.ledger.borrow().snapshot();
                assert_eq!(stats.children_completed, 1);
                assert_eq!(stats.children_errored, 0);
                assert_eq!(stats.children_truncated, 0);
                assert_eq!(stats.parents_suspended, 1);
                assert_eq!(stats.parents_resumed, 0);
                assert_eq!(stats.joins_suppressed, u64::from(cutoff));
                driver.settle_cutoff();
                assert_eq!(driver.ledger.borrow().snapshot(), stats);
                assert_eq!(mints.get(), usize::from(!cutoff));
                assert_eq!(builds.get(), usize::from(!cutoff && !fail_mint));
                driver.close_leases();
            });
            assert!(!result.deadlocked);
        }
    }
}

#[test]
fn initial_waiting_join_cutoff_suppresses_without_building_a_body() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            false,
            Some(1),
        );
        if let Some(prepared) = driver.prepare_initial_profiling_member(0, 0, 50 * MS, false) {
            driver.arm_initial_profiling_member(prepared);
        };
        if let Some(prepared) = driver.prepare_initial_profiling_member(0, 1, 100 * MS, false) {
            driver.arm_initial_profiling_member(prepared);
        };
        runtime_clock.clone().sleep(2 * MS).await;
        driver.runtime.scheduler().cancel_pending();
        driver.settle_cutoff();
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert!(instance.members[0].session.is_none());
        assert!(!instance.members[0].built_any);
        assert!(instance.parked_joins.is_empty());
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_truncated,
                stats.parents_suspended,
                stats.parents_resumed,
                stats.joins_suppressed
            ),
            (1, 1, 1, 0, 1)
        );
        assert_eq!(driver.runtime.admission_state().requests_sent, 0);
        drop(book);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn seeded_dispatch_cutoff_releases_join_after_wire_admission_stops() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            false,
            Some(1),
        );
        driver.schedule_member(0, 0, 50 * MS);
        driver.schedule_member(0, 1, 100 * MS);
        runtime_clock.clone().sleep(2 * MS).await;
        driver.runtime.scheduler().cancel_pending();
        assert!(!driver.runtime.can_issue(false));
        driver.settle_cutoff();
        let s = driver.ledger.borrow().snapshot();
        assert_eq!(
            s.children_delayed, 0,
            "inherited offset is not a causal SPAWN delay"
        );
        assert_eq!(
            (
                s.children_spawned,
                s.children_truncated,
                s.parents_suspended,
                s.parents_resumed,
                s.joins_suppressed
            ),
            (1, 1, 1, 0, 1)
        );
        assert!(
            driver.book.borrow().lanes[0]
                .as_ref()
                .unwrap()
                .parked_joins
                .is_empty()
        );
        assert!(
            !driver.lanes_drained(),
            "an unissued join has no synthetic terminal callback"
        );
        driver.settle_cutoff();
        assert_eq!(
            driver.ledger.borrow().snapshot(),
            s,
            "cleanup is idempotent"
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn join_deadline_only_does_not_truncate_its_parent() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock,
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            true,
            None,
        );
        driver.schedule_member(0, 0, 50 * MS);
        driver.runtime.scheduler().cancel_pending();
        driver.settle_cutoff();
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert_eq!(instance.members[0].state, MemberState::Live);
        assert_eq!(driver.ledger.borrow().snapshot().children_truncated, 0);
        assert!(instance.parked_joins[0].deadline_elapsed.get());
        drop(book);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn causal_delayed_cutoff_rolls_back_spawn_but_not_delay() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        rows[1].turns[0].timestamp_ms = Some(20.0);
        rows[0].turns[0].spawn_branch[0].start_timestamp_ms = Some(20.0);
        let driver = setup(
            runtime_clock,
            &rows,
            0.0,
            AgenticPhase::Profiling,
            false,
            None,
        );
        driver.fire_branches_at_issue(0, 0, 0, uuid::Uuid::new_v4());
        driver.runtime.scheduler().cancel_pending();
        driver.settle_cutoff();
        let s = driver.ledger.borrow().snapshot();
        assert_eq!(
            (s.children_spawned, s.children_truncated, s.children_delayed),
            (0, 1, 1)
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn gate_retained_then_cutoff_keeps_spawn_and_uses_real_retained_join_disposition() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            true,
            Some(1),
        );
        driver.gate.borrow_mut().pause_releases();
        let turn = driver.build_next(0, 1).unwrap();
        assert_eq!(
            driver.submit_or_issue(0, 1, ParkedTurn::Built(turn), 0, DispatchKind::Member),
            Some(true)
        );
        driver.schedule_member(0, 0, 50 * MS);
        runtime_clock.clone().sleep(2 * MS).await;
        driver.runtime.scheduler().cancel_pending();
        assert!(!driver.runtime.can_issue(false));
        driver.settle_cutoff();
        let s = driver.ledger.borrow().snapshot();
        assert_eq!(
            (
                s.children_spawned,
                s.children_truncated,
                s.parents_resumed,
                s.joins_suppressed
            ),
            (1, 1, 1, 0)
        );
        assert!(driver.parked.borrow().is_empty());
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().gate_pending,
            0
        );
        assert!(
            !driver.lanes_drained(),
            "an unissued join has no synthetic terminal callback"
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn phase_reseed_resets_first_disposition_and_suspension_deduplicates_only_same_root() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        // Keep the recorded join after its child frontier: no replay cycle.
        rows[0].turns[1].timestamp_ms = Some(150.0);
        let driver = setup(
            runtime_clock,
            &rows,
            5.0,
            AgenticPhase::Profiling,
            true,
            None,
        );
        let first_root = driver.book.borrow().lanes[0].as_ref().unwrap().root_uuid();
        driver.schedule_member(0, 0, 0);
        assert_eq!(driver.ledger.borrow().snapshot().parents_suspended, 1);
        driver.schedule_member(0, 1, 0);
        driver.runtime.scheduler().wait_idle().await;
        assert!(
            driver.lanes_drained(),
            "recycle only a genuinely drained tree"
        );
        // recycle_lane already builds/schedules the new root turn 0. Let its
        // real callback advance the cursor and fire its child; never build that
        // same turn 0 again merely to manufacture a callback credit.
        driver.recycle_lane(0);
        driver.runtime.scheduler().wait_idle().await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.members[0].next_index, 1);
            assert_eq!(instance.members[1].next_index, 1);
            assert_eq!(
                instance.members[1].first_disposition,
                FirstDisposition::Issued
            );
        }
        // A recycled root UUID on the same lane is a separate suspension key.
        driver.schedule_member(0, 0, 50 * MS);
        assert_ne!(
            driver.book.borrow().lanes[0].as_ref().unwrap().root_uuid(),
            first_root
        );
        assert_eq!(driver.ledger.borrow().snapshot().parents_suspended, 2);
        let fresh = Rc::new(RefCell::new(AgenticBranchLedger::default()));
        crate::phase_decision::agentic_replay::phase::register_phase_members(
            &driver.book,
            &driver.shapes,
            &fresh,
        );
        let s = fresh.borrow().snapshot();
        assert_eq!((s.children_spawned, s.parents_suspended), (1, 1));
        let book = driver.book.borrow();
        let child = &book.lanes[0].as_ref().unwrap().members[1];
        assert_eq!(
            (child.origin, child.first_disposition),
            (RegistrationOrigin::Seeded, FirstDisposition::Pending)
        );
        drop(book);
        driver.runtime.scheduler().cancel_pending();
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn unknown_active_child_fact_fails_phase_without_inventing_counts() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock,
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            true,
            None,
        );
        let credit = credit(&driver, 1, true);
        driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
            FirstDisposition::Issued;
        let root = driver.book.borrow().lanes[0].as_ref().unwrap().root_id();
        let prefixes = driver.gate.borrow().completed_prefixes(&root).unwrap();
        let released = driver.gate.borrow().released().to_vec();
        let ledger = driver.ledger.borrow().snapshot();
        let mut returned = no_record_cancellation(0, MS);
        returned.completion_error = CompletionError::Unknown;
        driver.on_return(0, 1, &credit, &returned).await;
        assert!(driver.runtime.has_fatal_error());
        assert_eq!(
            driver.gate.borrow().completed_prefixes(&root).unwrap(),
            prefixes
        );
        assert_eq!(driver.gate.borrow().released(), released.as_slice());
        assert_eq!(driver.ledger.borrow().snapshot(), ledger);
        let s = driver.ledger.borrow().snapshot();
        assert_eq!(
            (
                s.children_completed,
                s.children_errored,
                s.children_truncated
            ),
            (0, 0, 0)
        );
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[1].next_index,
            1
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn causal_first_native_refusal_rolls_back_registration() {
    for refused in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[0].spawn_branch[0].start_timestamp_ms = Some(1.0);
            rows[1].turns[0].timestamp_ms = Some(20.0);
            let driver = setup(
                runtime_clock,
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                Some(if refused { 1 } else { 100 }),
            );
            assert_eq!(
                driver.book.borrow().lanes[0].as_ref().unwrap().members[1].state,
                MemberState::Dormant,
            );
            // Firing builds turn 0 once and owns it in the delayed dispatch.
            // Let that timer reach REAL admission, rather than canceling it and
            // rebuilding turn 0 on an already-advanced native dataset walker.
            driver.fire_branches_at_issue(0, 0, 0, uuid::Uuid::new_v4());
            assert_eq!(driver.ledger.borrow().snapshot().children_spawned, 1);
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                u64::from(!refused)
            );
            let s = driver.ledger.borrow().snapshot();
            assert_eq!(
                (s.children_spawned, s.children_truncated),
                if refused { (0, 1) } else { (1, 0) },
            );
            assert_eq!(s.children_delayed, 1);
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn actual_gate_deferred_then_later_native_refusal_retains_registration() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            true,
            Some(1),
        );
        let child = driver.build_next(0, 1).unwrap();
        assert_eq!(
            driver.submit_or_issue(0, 1, ParkedTurn::Built(child), 0, DispatchKind::Member),
            Some(true)
        );
        assert_eq!(
            driver.parked.borrow().len(),
            1,
            "real recorded predecessor retains child"
        );
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[1].first_disposition,
            FirstDisposition::Deferred
        );
        runtime_clock.clone().sleep(2 * MS).await;
        let root_return = credit(&driver, 0, true);
        driver
            .on_return(
                0,
                0,
                &root_return,
                &outcome(0, 2 * MS, CompletionError::Absent),
            )
            .await;
        let s = driver.ledger.borrow().snapshot();
        assert_eq!((s.children_spawned, s.children_truncated), (1, 1));
        assert!(driver.parked.borrow().is_empty());
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

struct MintFailure {
    inner: Box<dyn ConversationSource>,
}

impl ConversationSource for MintFailure {
    // Fault-injection fixture uses an explicitly local, direct-only scope.
    fn identity_basis(&self) -> Option<crate::multiturn::IdentityBasis> {
        Some(crate::multiturn::IdentityBasis::LocalDeclared)
    }

    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.inner.conversations()
    }
    fn next(
        &mut self,
        id: Option<String>,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.next(id)
    }
    fn session_for(
        &self,
        template: &str,
        id: String,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        if template == "child" {
            anyhow::bail!("fixture child mint failed");
        }
        self.inner.session_for(template, id)
    }
}

#[test]
fn actual_source_first_build_failure_distinguishes_seeded_and_causal_origins() {
    for seeded in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            if !seeded {
                rows[0].turns[0].spawn_branch[0].start_timestamp_ms = Some(1.0);
            }
            let driver = setup(
                runtime_clock,
                &rows,
                if seeded { 5.0 } else { 0.0 },
                AgenticPhase::Profiling,
                false,
                None,
            );
            *driver.source.borrow_mut() = Box::new(MintFailure {
                inner: source(&rows),
            });
            if !seeded {
                driver.fire_branches_at_issue(0, 0, 0, uuid::Uuid::new_v4());
                driver.runtime.scheduler().cancel_pending();
            } else {
                driver.schedule_member(0, 1, 0);
            }
            let s = driver.ledger.borrow().snapshot();
            assert_eq!(
                (s.children_spawned, s.children_errored, s.children_truncated),
                if seeded { (1, 0, 0) } else { (0, 1, 0) }
            );
            assert_eq!(driver.runtime.has_fatal_error(), seeded);
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn routed_rejection_failure_and_cancellation_keep_final_child_error_semantics() {
    for (terminal, fact) in [
        (ReplayTerminalStatus::Rejected, CompletionError::Present),
        (ReplayTerminalStatus::Failed, CompletionError::Present),
        (ReplayTerminalStatus::Canceled, CompletionError::Absent),
        (ReplayTerminalStatus::Completed, CompletionError::Absent),
    ] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let driver = setup(
                runtime_clock,
                &rows(),
                5.0,
                AgenticPhase::Profiling,
                true,
                None,
            );
            let credit = credit(&driver, 1, true);
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
                FirstDisposition::Issued;
            let mut returned = no_record_cancellation(0, MS);
            returned.terminal = terminal;
            returned.completion_error = fact;
            driver.on_return(0, 1, &credit, &returned).await;
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(
                stats.children_errored,
                u64::from(fact == CompletionError::Present)
            );
            assert_eq!(
                stats.children_completed,
                u64::from(fact == CompletionError::Absent)
            );
            assert_eq!(stats.children_truncated, 0);
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn no_record_canceled_nonfinal_warmup_root_aborts_without_child_error() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = vec![conversation("root", "root", None, &[0.0, 100.0, 200.0])];
        let driver = setup(runtime_clock, &rows, 5.0, AgenticPhase::Warmup, true, None);
        let returned_credit = credit(&driver, 0, false);
        assert!(!returned_credit.is_final_turn());
        driver
            .on_return(0, 0, &returned_credit, &no_record_cancellation(0, MS))
            .await;
        assert!(driver.runtime.has_fatal_error());
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!((stats.children_completed, stats.children_errored), (0, 0));
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn final_child_join_is_retained_before_completion_after_cutoff_with_deadline_control() {
    for cancel_deadline in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            // J directly depends on the child's FINAL turn; all other
            // predecessors are seeded complete. No transitive blocker masks it.
            rows[0].turns[1].timestamp_ms = Some(150.0);
            let driver = setup(
                runtime_clock,
                &rows,
                5.0,
                AgenticPhase::Profiling,
                true,
                Some(1),
            );
            driver.schedule_member(0, 0, if cancel_deadline { 100 * MS } else { 0 });
            let child = driver.build_next(0, 1).unwrap();
            assert!(driver.issue(0, 1, child, 0, DispatchKind::Member));
            let runtime = driver.runtime.clone();
            driver.runtime.scheduler().schedule_observer_at_ns(
                2 * MS,
                Box::pin(async move { runtime.scheduler().cancel_pending() }),
            );
            driver.runtime.scheduler().wait_idle().await;
            assert!(!driver.runtime.can_issue(false));
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            driver.settle_cutoff();
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!((stats.children_completed, stats.children_truncated), (1, 0));
            assert_eq!(
                (stats.parents_resumed, stats.joins_suppressed),
                if cancel_deadline { (0, 1) } else { (1, 0) },
                "elapsed join retains before child frontier completion; canceled deadline releases later",
            );
            assert!(driver.parked.borrow().is_empty());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn nested_join_refusal_never_runs_child_dispatch_truncation_cleanup() {
    for gate_active in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = rows();
            rows[0].turns[1].timestamp_ms = Some(300.0);
            rows[1] = conversation("root", "child", Some("root"), &[0.0, 10.0, 200.0]);
            // Initial snapshots seed direct children only, just like the
            // oracle. Declare the nested branch on the child's NEXT live turn
            // so real issuance activates and builds the dormant grandchild.
            spawn_overlap(&mut rows[1].turns[1], "nested", "grandchild", 10.0);
            join_on(&mut rows[1].turns[2], "nested", "grandchild");
            rows.push(conversation("root", "grandchild", Some("child"), &[10.0]));
            let driver = setup_policy(
                runtime_clock,
                &rows,
                5.0,
                AgenticPhase::Profiling,
                gate_active,
                StopConfig {
                    expected_duration_ns: Some(MS),
                    ..Default::default()
                },
                CompletionError::Absent,
                true,
                true,
                false,
            );
            {
                let book = driver.book.borrow();
                let grandchild = &book.lanes[0].as_ref().unwrap().members[2];
                assert_eq!(grandchild.state, MemberState::Dormant);
                assert!(grandchild.session_id.is_none());
            }
            driver.schedule_member(0, 0, 0);
            driver.schedule_member(0, 1, 0);
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(driver.runtime.admission_state().requests_sent, 2);
            assert!(!driver.runtime.can_issue(false));
            assert_eq!(driver.ledger.borrow().snapshot().parents_suspended, 2);
            driver.settle_cutoff();
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(
                (
                    stats.children_spawned,
                    stats.children_completed,
                    stats.children_truncated
                ),
                (2, 1, 0),
                "a refused nested JOIN is not a refused child dispatch",
            );
            assert_eq!(
                (stats.parents_resumed, stats.joins_suppressed),
                if gate_active { (1, 0) } else { (0, 1) },
            );
            assert!(driver.parked.borrow().is_empty());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn warmup_drain_retains_released_join_without_profiling_cutoff_settlement() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        rows[0].turns[1].timestamp_ms = Some(150.0);
        let driver = setup(runtime_clock, &rows, 5.0, AgenticPhase::Warmup, true, None);
        driver.schedule_member(0, 0, 0);
        let child = driver.build_next(0, 1).unwrap();
        assert!(driver.issue(0, 1, child, 0, DispatchKind::Member));
        driver.draining.set(true);
        driver.gate.borrow_mut().pause_releases();
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!((stats.parents_resumed, stats.joins_suppressed), (1, 0));
        assert_eq!((stats.children_completed, stats.children_truncated), (1, 0));
        assert_eq!(driver.runtime.admission_state().requests_sent, 1);
        let parked = driver.parked.borrow();
        assert_eq!(parked.len(), 1, "join remains retained for warmup handoff");
        assert!(
            parked
                .values()
                .all(|dispatch| dispatch.kind == DispatchKind::Join)
        );
        drop(parked);
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[0].next_index,
            1
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn warmup_drain_nonfinal_return_still_intercepts_and_counts_join_suspension() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        rows[1].turns.truncate(1);
        let driver = setup_policy(
            runtime_clock,
            &rows,
            0.0,
            AgenticPhase::Warmup,
            true,
            StopConfig::default(),
            CompletionError::Absent,
            true,
            true,
            false,
        );
        let turn = driver.build_next(0, 0).unwrap();
        let builds = Rc::new(Cell::new(0));
        {
            let mut book = driver.book.borrow_mut();
            let session = book.lanes[0].as_mut().unwrap().members[0]
                .session
                .as_mut()
                .unwrap();
            session.backend = Rc::new(FaultBackend::new(session.backend.clone(), builds.clone()));
        }
        let mut returned = no_record_cancellation(0, MS);
        // The root itself succeeded. Only the drain latch is ending pressure.
        returned.terminal = ReplayTerminalStatus::Completed;
        let credit = turn.to_issued_credit(1, 0, None);
        driver.fire_branches_at_issue(0, 0, 0, uuid::Uuid::new_v4());
        driver.runtime.scheduler().cancel_pending();
        driver.draining.set(true);
        driver.gate.borrow_mut().pause_releases();
        let before = driver.ledger.borrow().snapshot().parents_suspended;
        driver.on_return(0, 0, &credit, &returned).await;
        assert!(!driver.runtime.has_fatal_error());
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.parents_suspended, before + 1);
        assert_eq!(stats.children_truncated, 0);
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.members[0].next_index, 1);
            assert_eq!(instance.parked_joins.len(), 1);
            assert!(matches!(
                instance.parked_joins[0].turn,
                ParkedTurn::UnbuiltContinuation { .. }
            ));
            assert_eq!(builds.get(), 0);
        }
        let child_credit = self::credit(&driver, 1, true);
        driver
            .on_return(0, 1, &child_credit, &no_record_cancellation(0, MS))
            .await;
        assert_eq!(builds.get(), 0);
        assert_eq!(driver.ledger.borrow().snapshot().parents_resumed, 1);
        assert_eq!(driver.ledger.borrow().snapshot().joins_suppressed, 0);
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert!(instance.parked_joins.is_empty());
        assert_eq!(instance.gate_pending, 1);
        let parked = driver.parked.borrow();
        assert_eq!(parked.len(), 1);
        assert!(matches!(
            parked.values().next().unwrap().turn,
            ParkedTurn::UnbuiltContinuation { .. }
        ));
        let handoff = instance.to_handoff(
            &driver.shapes[instance.shape_index],
            instance
                .members
                .iter()
                .map(|member| (member.template_id.clone(), member.next_index))
                .collect(),
        );
        let root = handoff
            .members
            .iter()
            .find(|member| member.occurrence == 0)
            .unwrap();
        assert_eq!(root.next_turn_index, 1);
        assert_eq!(
            Some(&root.session_uuid),
            instance.members[0].session_id.as_ref()
        );
        assert_eq!(handoff.root_uuid, instance.root_id().to_string());
        drop(parked);
        drop(book);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn immediate_join_final_credit_is_suppressed_but_really_issued_with_nonfinal_control() {
    for final_credit in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let driver = setup_policy(
                runtime_clock,
                &rows(),
                5.0,
                AgenticPhase::Profiling,
                false,
                StopConfig {
                    total_expected_requests: Some(if final_credit { 1 } else { 2 }),
                    ..Default::default()
                },
                CompletionError::Absent,
                false,
                true,
                false,
            );
            let join = driver.build_next(0, 0).unwrap();
            driver.park_join(0, 0, ParkedTurn::Built(join), 0);
            driver.book.borrow_mut().lanes[0]
                .as_mut()
                .unwrap()
                .mark_terminal(1);
            driver.release_ready_joins(0);
            // The return value is only the oracle's counter quirk, not refusal.
            assert_eq!(driver.runtime.admission_state().requests_sent, 1);
            assert_eq!(driver.runtime.is_sending_complete(), final_credit);
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(
                (stats.parents_resumed, stats.joins_suppressed),
                if final_credit { (0, 1) } else { (1, 0) },
            );
            assert_eq!(stats.children_truncated, 0);
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(
                driver.book.borrow().lanes[0].as_ref().unwrap().members[0].next_index,
                2
            );
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn actual_nonfinal_generic_error_does_not_increment_terminal_child_counters() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = rows();
        rows[1] = conversation("root", "child", Some("root"), &[0.0, 100.0, 200.0]);
        let driver = setup_state(
            runtime_clock,
            &rows,
            5.0,
            AgenticPhase::Profiling,
            false,
            None,
            CompletionError::Present,
        );
        let turn = driver.build_next(0, 1).unwrap();
        assert!(!turn.to_issued_credit(1, 0, None).is_final_turn());
        assert!(driver.issue(0, 1, turn, 0, DispatchKind::Member));
        driver.runtime.scheduler().wait_idle().await;
        let s = driver.ledger.borrow().snapshot();
        assert_eq!(
            (
                s.children_completed,
                s.children_errored,
                s.children_truncated
            ),
            (0, 0, 0)
        );
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[1].state,
            MemberState::Live
        );
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

/// A deferred at-issue SPAWN child is scheduled from the REPORTED captured
/// HTTP start, not from the admission instant.
///
/// The test drives the driver's start path directly: a pending child entry is
/// released by `on_transport_start`, which must build and schedule it (the
/// observable `pending_dispatch` latch) at the reported start.
#[test]
fn deferred_issue_child_schedules_from_the_reported_transport_start() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock.clone(),
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            false,
            None,
        );
        driver.install_transport_start_observer();
        let turn_uuid = uuid::Uuid::new_v4();
        driver
            .pending_issue_children
            .borrow_mut()
            .insert(turn_uuid, vec![(0, 1, 0.0, 0)]);
        driver.on_transport_start(turn_uuid, 5 * MS);
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().expect("lane realized");
            assert!(
                instance.members[1].pending_dispatch,
                "the deferred child must be built and scheduled from the reported start"
            );
        }
        assert!(
            driver.pending_issue_children.borrow().is_empty(),
            "the start report drains the pending entry exactly once"
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

/// End-to-end SimClock proof of the dispatch-side anchor: the
/// declaring parent is dispatched through the runtime, its captured HTTP start
/// is reported through the production placement callback, and the overlap
/// SPAWN child is released at that start plus the recorded offset in one clock
/// domain.
///
/// The branch is declared on the parent's SECOND turn (recorded t=50 ms) with
/// an explicit recorded start of 60 ms, so at t*=5 ms the snapshot marks it
/// Unborn and the child stays dormant. The parent chain runs through
/// `TimingDispatch`: turn 0 entry 0 / captured start 3 ms / end 4 ms; turn 1
/// continuation at 14 ms / captured start 17 ms; the child's recorded offset is
/// 60 - 50 = 10 ms, so its timer must fire at 27 ms (the admission anchor would
/// be 24 ms). The child's own captured start is 30 ms.
#[test]
fn overlap_child_dispatches_at_captured_start_plus_recorded_delay() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        // Root turn 0 is after t*=5 ms so the snapshot leaves the root at
        // index 0; the branch is declared on turn 1 (t=50 ms), Unborn at t*.
        let mut root = conversation("root", "root", None, &[10.0, 50.0]);
        spawn_overlap(&mut root.turns[1], "b", "child", 60.0);
        let child = conversation("root", "child", Some("root"), &[60.0, 100.0]);
        let rows = vec![root, child];
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(TimingDispatch {
            clock: runtime_clock.clone(),
            start_gap_ns: 3 * MS,
            log: log.clone(),
        });
        let driver = setup_policy_with_dispatcher(
            runtime_clock.clone(),
            &rows,
            5.0,
            AgenticPhase::Profiling,
            false,
            StopConfig::default(),
            true,
            false,
            false,
            dispatcher,
        );
        driver.install_transport_start_observer();
        assert!(
            driver.runtime.supports_transport_start(),
            "the runtime must see the dispatcher's start capability"
        );
        // Dispatch the parent through the real placement path; the branch
        // fires at the declaring turn's issue and the captured start arrives
        // through the installed observer.
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let entries = log.borrow().clone();
        let entry = |turn: usize| {
            entries
                .iter()
                .find(|(conversation, index, _, _)| conversation == "root" && *index == turn)
                .map(|(_, _, entry_ns, start_ns)| (*entry_ns, *start_ns))
                .expect("parent turn dispatched")
        };
        assert_eq!(entry(0), (0, 3 * MS), "parent turn 0");
        assert_eq!(entry(1), (14 * MS, 17 * MS), "parent turn 1");
        let (_, _, entry_ns, start_ns) = entries
            .iter()
            .find(|(conversation, _, _, _)| conversation == "child")
            .expect("the overlap child dispatched");
        assert_eq!(
            *entry_ns,
            27 * MS,
            "child timer fires at captured start (17 ms) + recorded offset (10 ms)"
        );
        assert_eq!(
            *start_ns,
            30 * MS,
            "the child's own captured start includes its 3 ms gap"
        );
        assert!(
            *start_ns >= 27 * MS,
            "start >= captured parent start + recorded delay"
        );
        assert_eq!(
            driver.ledger.borrow().snapshot().children_spawned,
            1,
            "the overlap child is spawned exactly once"
        );
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

/// Cold-start control: an explicit-start branch whose declaring turn has
/// already passed at t* is Activated by the snapshot, and its child is seeded
/// Live. The at-issue path must not spawn it a second time.
#[test]
fn explicit_start_branch_seeds_the_child_live_and_does_not_refire() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock,
            &rows(),
            5.0,
            AgenticPhase::Profiling,
            false,
            None,
        );
        let spawned_before = driver.ledger.borrow().snapshot().children_spawned;
        driver.fire_branches_at_issue(0, 0, 0, uuid::Uuid::new_v4());
        assert_eq!(
            driver.ledger.borrow().snapshot().children_spawned,
            spawned_before,
            "a snapshot-seeded child must not be spawned again at issue"
        );
        assert!(
            driver.pending_issue_children.borrow().is_empty(),
            "a seeded child is not deferred"
        );
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().expect("lane realized");
        assert_eq!(
            instance.members[1].state,
            MemberState::Live,
            "the explicit-start child is live from the cold-start snapshot"
        );
        drop(book);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}
