// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-path spawnability controls for the shared recycle draw (oracle
//! `next_recycle_conversation_id` at pin e4bb2f83): a zero-turn
//! root occupying the next sampler
//! position is skipped inside one bounded pass by BOTH recycle callers — the
//! drain-path [`Driver::recycle_lane`] and the profiling refill in
//! [`super::super::phase::execute_profiling`] — so it can never realize an
//! empty tree (whose turn-0 build would fail the phase on the drain path) or
//! darken a refilled lane.
//!
//! Fixture note: the production dataset contract rejects zero-turn
//! conversations ("contains no turns"), so the session source below carries
//! only the spawnable rows while the STATIC plan (tree specs and recycle pool)
//! is built over the full rows including the zero-turn root. The runtime
//! controls therefore pin the skip through the callers' real shape
//! predicates; the dataset boundary's earlier rejection is separate,
//! fail-closed behavior these tests do not weaken.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::agentx::handoff::WarmupHandoff;
use crate::agentx::synth::ChatMessage;
use crate::agentx::trajectory_snapshot::CanonicalTraceIndex;
use crate::timing::StopConfig;
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::registry::EndpointId;
use async_trait::async_trait;
use {crate::agentx::loader::ReconstructedConversation, crate::agentx::loader::ReconstructedTurn};
use {
    crate::multiturn::ConversationSource, crate::multiturn::NativeDatasetConversationSource,
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::prepare_resident_dataset,
};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};

use crate::phase_decision::agentic_replay::drive::Driver;
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};
use {
    crate::scheduling::scheduled::ScheduledRuntime, crate::scheduling::scheduled::TurnDispatcher,
};

const MS: i64 = 1_000_000;

/// Auto-completing dispatcher: logs `(conversation_id, turn_index)` and
/// answers after a 1ms virtual round trip with a clean completion.
struct Recorder {
    clock: Rc<dyn Clock>,
    log: Rc<RefCell<Vec<(String, usize)>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for Recorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.log
            .borrow_mut()
            .push((turn.conversation_id.clone(), turn.turn_index));
        let start_ns = self.clock.now_ns();
        self.clock.clone().sleep(MS).await;
        Ok(TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(0),
            http: Default::default(),
        })
    }
}

fn build_runtime(
    clock: Rc<dyn Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    phase: crate::timing::Phase,
) -> Rc<ScheduledRuntime> {
    crate::scheduling::test_util::scheduled_runtime(clock, 0, dispatcher, stop, enforce_stop, phase)
}

fn turn(timestamp_ms: f64, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: Some(1.0),
        source_trace_id: "spawnable-recycle-source".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "test-model".into(),
        max_tokens: 1,
        raw_messages: vec![ChatMessage::plain("user", content)],
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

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
            .map(|(index, ts)| turn(*ts, &format!("{id} q{index}")))
            .collect(),
    }
}

fn build_source(rows: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = crate::agentx::source_programs::compile_dataset(
        rows,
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
                use_server_token_count: true,
                ..Default::default()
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
    let dataset = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(dataset),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

/// Full static rows: lane root `R` (one turn), the zero-turn root `EMPTY`,
/// and the valid recycle root `POOL` (two turns).
fn control_rows() -> Vec<ReconstructedConversation> {
    vec![
        conversation("R", "R", None, &[0.0]),
        conversation("EMPTY", "EMPTY", None, &[]),
        conversation("POOL", "POOL", None, &[5.0, 6.0]),
    ]
}

/// Session-plane rows: the spawnable conversations only (see the module doc).
fn source_rows() -> Vec<ReconstructedConversation> {
    vec![
        conversation("R", "R", None, &[0.0]),
        conversation("POOL", "POOL", None, &[5.0, 6.0]),
    ]
}

/// The control plan: one lane on `R`; the shared recycle pool is
/// `[R, EMPTY, POOL]` in source order with one initial draw consumed, so the
/// next recycle draw examines `EMPTY` (zero turns — unspawnable) before `POOL`.
fn control_config(rows: &[ReconstructedConversation], phase: AgenticPhase) -> AgenticReplayConfig {
    let index = CanonicalTraceIndex::build(rows).unwrap();
    let lanes = vec![index.snapshot_at("R", 0.0).unwrap().unwrap()];
    AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "spawnable-recycle".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes,
            recycle_roots: vec!["R".into(), "EMPTY".into(), "POOL".into()],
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

/// Drain the old tree and close its lease before exercising the recycle method.
/// Automatic recycling is off so each idle wait is finite; the actual recycle
/// predicate must skip EMPTY and dispatch POOL without a fatal build failure.
#[test]
fn drain_recycle_skips_zero_turn_root_without_fatal_or_dark_lane() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            log: log.clone(),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher,
            StopConfig::default(),
            false,
            crate::timing::Phase::Warmup,
        );
        let rows = control_rows();
        let cfg = control_config(&rows, AgenticPhase::Warmup);
        let (shapes, by_root) = super::super::phase::build_shapes(&cfg.trees).unwrap();
        let book = Rc::new(RefCell::new(
            crate::phase_decision::agentic_replay::instance::InstanceBook::realize_plan(
                &cfg.lanes,
                &shapes,
                &by_root,
                cfg.benchmark_id.clone(),
                cfg.cache_bust_target,
                aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
            )
            .unwrap(),
        ));
        let ledger = Rc::new(RefCell::new(
            crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger::default(),
        ));
        super::super::phase::register_phase_members(&book, &shapes, &ledger);
        let gate = super::prepare_replay_gate(
            &book.borrow(),
            super::prepare_predecessors(&shapes),
            None,
            true,
        )
        .unwrap();
        let driver = Driver::new(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&source_rows()))),
            book,
            Rc::new(shapes),
            cfg.lanes.clone(),
            None,
            super::DriveConfig {
                phase: AgenticPhase::Warmup,
                priming: false,
                chain: false,
                zero_idle: true,
                build_options: aiperf_core::dispatch::turn::TurnBuildOptions::default(),
                quota_per_lane: None,
                recycle_on_drain: false,
                gate_active: true,
                fail_fast: false,
            },
            ledger,
            gate,
        );
        driver.open_leases();
        driver.schedule_member(0, 0, runtime.now_ns());
        runtime.scheduler().wait_idle().await;
        assert!(driver.lanes_drained());
        driver.close_leases();
        driver.recycle_lane(0);
        runtime.scheduler().wait_idle().await;
        driver.complete_phase();
        driver.close_leases();
        assert!(
            !runtime.has_fatal_error(),
            "the zero-turn root must never be realized"
        );
        assert_eq!(
            log.borrow().as_slice(),
            &[("R".to_owned(), 0), ("POOL".to_owned(), 0)],
            "the drained root is replaced by the first spawnable pool root"
        );
        let book = driver.book().borrow();
        assert_eq!(
            book.recycle_draws, 2,
            "the skip and the selection each consume one sampler draw"
        );
        let instance = book.lanes[0].as_ref().unwrap();
        assert_eq!(instance.root_template, "POOL");
        assert_eq!(instance.members.len(), 1);
        assert_eq!(instance.members[0].next_index, 1);
    });
    assert!(!outcome.deadlocked);
}

/// Refill path: the handoff carrier holds an empty-but-real warmup handoff, so
/// every lane refills. The draw must skip `EMPTY` and dispatch `POOL`'s first
/// turn; realizing the empty root instead would darken the lane (it is Terminal
/// and never schedules). A one-request stop bound keeps the phase finite.
#[test]
fn profiling_refill_skips_zero_turn_root_and_dispatches_the_valid_root() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            log: log.clone(),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(1),
                ..Default::default()
            },
            true,
            crate::timing::Phase::Profiling,
        );
        let rows = control_rows();
        let cfg = control_config(&rows, AgenticPhase::Profiling);
        *cfg.warmup_handoff.lock().unwrap() = Some(WarmupHandoff::default());
        let ledger_slot: super::super::phase::LedgerSlot = Rc::new(RefCell::new(None));
        let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
        super::super::phase::execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&source_rows()))),
            &cfg,
            None,
            &ledger_slot,
            &driver_slot,
            super::super::phase::prepare_profiling(
                &cfg,
                aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
            )
            .unwrap(),
            false,
        )
        .await
        .unwrap();
        assert!(
            !runtime.has_fatal_error(),
            "the zero-turn root must never be realized"
        );
        assert_eq!(
            log.borrow().as_slice(),
            &[("POOL".to_owned(), 0)],
            "the refill skips EMPTY and dispatches POOL's first turn"
        );
    });
    assert!(!outcome.deadlocked);
}
