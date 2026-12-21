// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Continuation-timing parity controls for the canonical AgentX driver:
//! a non-final turn's continuation fires at the ACTUAL prior
//! return plus the recorded end-to-start `delay_ms` (oracle
//! `_dispatch_next_turn`, pinned ai-dynamo/aiperf @ 62510dc2b; identical in agentx-v1.0.12 @ e4bb2f83). This holds on the error and
//! cancellation paths too: the oracle's callback handler routes every returned
//! credit — completed, failed, or cancelled — into `handle_credit_return`, and
//! the strategy re-issues with the recorded delay unless the turn is final or a
//! classified context overflow. These tests pin that timing under SimClock with
//! scripted terminal outcomes, including a failed and a cancelled non-final turn.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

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
use crate::phase_decision::agentic_replay::phase::LedgerSlot;
use crate::scheduling::scheduled::TurnDispatcher;
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};

const MS: i64 = 1_000_000;

/// One scripted dispatch: the wall (virtual) times at dispatch entry and at
/// terminal, plus the scripted outcome returned to the driver.
#[derive(Debug, Clone)]
struct DispatchLogEntry {
    conversation_id: String,
    turn_index: usize,
    start_ns: i64,
    end_ns: i64,
}

/// A dispatcher that sleeps a fixed virtual millisecond per request (the
/// stand-in for server processing time) and returns a per-turn scripted
/// terminal outcome, logging exact dispatch/end times for the assertions.
struct ScriptedDispatcher {
    clock: Rc<dyn Clock>,
    /// terminal status + completion error per turn index; missing entries
    /// complete successfully.
    script: Vec<(ReplayTerminalStatus, CompletionError)>,
    /// Extra virtual ns slept AFTER the terminal is stamped but BEFORE the
    /// driver observes the return — a delayed terminal notification. Per turn
    /// index; missing entries deliver promptly.
    late_notification_ns: Vec<i64>,
    log: Rc<RefCell<Vec<DispatchLogEntry>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for ScriptedDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.clock.clone().sleep(MS).await;
        let end_ns = self.clock.now_ns();
        let (terminal, completion_error) = self
            .script
            .get(turn.turn_index)
            .copied()
            .unwrap_or((ReplayTerminalStatus::Completed, CompletionError::Absent));
        self.log.borrow_mut().push(DispatchLogEntry {
            conversation_id: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            start_ns,
            end_ns,
        });
        // Model a delayed notification: the terminal is already stamped above,
        // so any scheduling anchored to `end_ns` keeps that absolute deadline;
        // only receipt is late.
        if let Some(extra_ns) = self.late_notification_ns.get(turn.turn_index) {
            self.clock.clone().sleep(*extra_ns).await;
        }
        Ok(TurnDispatchOutcome {
            completion_error,
            start_ns,
            end_ns,
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(0),
            chat_capture: None,
            http: Default::default(),
        })
    }
}

fn turn(timestamp_ms: f64, delay_ms: Option<f64>, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(1.0),
        source_trace_id: "continuation-timing-source".into(),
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

/// One three-turn root: recorded end-to-start delays of 9 ms into turn 1 and
/// 7 ms into turn 2.
fn rows() -> Vec<ReconstructedConversation> {
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: [
            turn(0.0, None, "root q0"),
            turn(10.0, Some(9.0), "root q1"),
            turn(25.0, Some(7.0), "root q2"),
        ]
        .into_iter()
        .collect(),
    }]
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

fn config(rows: &[ReconstructedConversation]) -> AgenticReplayConfig {
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", 0.0)
        .unwrap()
        .unwrap();
    AgenticReplayConfig {
        phase: AgenticPhase::Profiling,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "continuation-timing".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            // No recycle pool: the lane drains at the final turn and the phase
            // goes idle instead of starting a fresh root.
            recycle_roots: Vec::new(),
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

/// Drive the profiling phase with the scripted dispatcher, asserting inside
/// the clock body (drive_sim discards the future's return value).
fn run_phase(script: Vec<(ReplayTerminalStatus, CompletionError)>, expected_turns: u64) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(ScriptedDispatcher {
            clock: runtime_clock.clone(),
            script,
            late_notification_ns: Vec::new(),
            log: log.clone(),
        });
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(expected_turns),
                ..Default::default()
            },
            false,
            crate::timing::Phase::Profiling,
        );
        let rows = rows();
        let cfg = config(&rows);
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
        super::super::phase::execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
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
            "profiling-phase request failures/cancellations must not abort the run"
        );
        assert_continuation_timing(&log.borrow());
    });
    assert!(!outcome.deadlocked, "profiling phase must not deadlock");
}

/// Assert the exact continuation geometry: turn k dispatches at turn k-1's
/// ACTUAL end plus the recorded end-to-start delay — 9 ms into turn 1, 7 ms
/// into turn 2 — regardless of how turn k-1 terminated.
fn assert_continuation_timing(log: &[DispatchLogEntry]) {
    assert_eq!(
        log.len(),
        3,
        "all three turns must dispatch exactly once: {log:?}"
    );
    assert_eq!(log[0].turn_index, 0);
    assert_eq!(log[1].turn_index, 1);
    assert_eq!(log[2].turn_index, 2);
    // Turn 0 fires at the phase anchor (t* = 0, offset 0).
    assert_eq!(log[0].start_ns, 0, "initial dispatch at phase start");
    // Continuation anchors on the ACTUAL prior return, not the recorded
    // timestamp: end(k-1) + delay(k).
    assert_eq!(
        log[1].start_ns - log[0].end_ns,
        9 * MS,
        "turn 1 fires at turn 0's actual end + recorded 9ms delay"
    );
    assert_eq!(
        log[2].start_ns - log[1].end_ns,
        7 * MS,
        "turn 2 fires at turn 1's actual end + recorded 7ms delay"
    );
}

#[test]
fn success_continuation_fires_at_prior_end_plus_recorded_delay() {
    run_phase(Vec::new(), 3);
}

/// Oracle error path: a generic non-final failure still advances the chain,
/// and the next turn keeps the recorded delay measured from the ERROR return
/// (oracle 62510dc2b `handle_credit_return` -> `_dispatch_next_turn`; e4bb2f83 identical).
#[test]
fn nonfinal_error_continuation_fires_at_error_end_plus_recorded_delay() {
    run_phase(
        vec![
            (ReplayTerminalStatus::Failed, CompletionError::Present),
            (ReplayTerminalStatus::Completed, CompletionError::Absent),
        ],
        3,
    );
}

/// Oracle cancellation path: a cancelled non-final turn is routed into
/// `handle_credit_return` with no error and likewise continues the chain with
/// the recorded delay from the cancellation return.
#[test]
fn nonfinal_cancellation_continuation_fires_at_cancel_end_plus_recorded_delay() {
    run_phase(
        vec![
            (ReplayTerminalStatus::Canceled, CompletionError::Absent),
            (ReplayTerminalStatus::Completed, CompletionError::Absent),
        ],
        3,
    );
}

/// A zero recorded delay fires the continuation immediately at the prior
/// return (the loader already floors recorded overlap to a zero delay).
#[test]
fn zero_delay_continuation_fires_immediately_at_prior_end() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(ScriptedDispatcher {
            clock: runtime_clock.clone(),
            script: Vec::new(),
            late_notification_ns: Vec::new(),
            log: log.clone(),
        });
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(2),
                ..Default::default()
            },
            false,
            crate::timing::Phase::Profiling,
        );
        let rows = vec![ReconstructedConversation {
            session_id: "root".into(),
            replay_scope_id: "root".into(),
            parent_conversation_id: None,
            turns: [turn(0.0, None, "root q0"), turn(5.0, Some(0.0), "root q1")]
                .into_iter()
                .collect(),
        }];
        let cfg = config(&rows);
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
        super::super::phase::execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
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
        assert!(!runtime.has_fatal_error());
        let log = log.borrow();
        assert_eq!(log.len(), 2, "both turns dispatch: {log:?}");
        assert_eq!(
            log[1].start_ns, log[0].end_ns,
            "zero recorded delay dispatches the continuation at the prior return"
        );
    });
    assert!(!outcome.deadlocked, "profiling phase must not deadlock");
}

/// Captured send-time credits for the concurrent pressure witnesses.
#[derive(Default)]
struct PressureCredits(RefCell<Vec<(String, usize, i64)>>);

impl crate::scheduling::scheduled::TurnLifecycleObserver for PressureCredits {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        true
    }
    fn on_first_token(&self, _: uuid::Uuid) {}
    fn on_terminal(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        _: &TurnDispatchOutcome,
    ) {
        self.0.borrow_mut().push((
            credit.conversation_id.clone(),
            credit.turn_index,
            credit.issued_ns,
        ));
    }
}

fn concurrent_pressure_case(duration_cutoff: bool) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(ScriptedDispatcher {
                clock: runtime_clock,
                script: Vec::new(),
                late_notification_ns: Vec::new(),
                log: log.clone(),
            }),
            StopConfig::default(),
            false,
            crate::timing::Phase::Warmup,
        );
        let credits = Rc::new(PressureCredits::default());
        runtime.set_turn_lifecycle_observer(credits.clone());
        let mut root = ReconstructedConversation {
            session_id: "root".into(),
            replay_scope_id: "root".into(),
            parent_conversation_id: None,
            turns: [turn(0.0, None, "parent"), turn(10.0, Some(9.0), "later")]
                .into_iter()
                .collect(),
        };
        root.turns[0]
            .spawn_branch
            .push(crate::agentx::loader::SpawnBranch {
                branch_id: "children".into(),
                source_order: 0,
                child_session_ids: vec!["a".into(), "b".into(), "c".into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(0.0),
                overlaps_parent_issue: true,
            });
        let mut rows = vec![root];
        for child in ["a", "b", "c"] {
            rows.push(ReconstructedConversation {
                session_id: child.into(),
                replay_scope_id: "root".into(),
                parent_conversation_id: Some("root".into()),
                turns: [turn(0.0, None, child)].into_iter().collect(),
            });
        }
        let mut cfg = config(&rows);
        cfg.phase = AgenticPhase::Warmup;
        cfg.warmup_requests_per_lane = (!duration_cutoff).then_some(4);
        cfg.cache_warmup_duration_s = duration_cutoff.then_some(0.0005);
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        super::super::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &ledger_slot,
            false,
        )
        .await
        .unwrap();
        assert!(!runtime.has_fatal_error());
        let log = log.borrow();
        let handoff = cfg.warmup_handoff.lock().unwrap().clone().unwrap();
        if duration_cutoff {
            assert_eq!(
                log.len(),
                4,
                "issued overlap requests must drain across the duration cutoff: {log:?}"
            );
            assert!(
                log.iter()
                    .all(|entry| entry.start_ns == 0 && entry.end_ns == MS)
            );
            let lane = &handoff.lanes[&0];
            assert_eq!(lane.members.len(), 1);
            assert_eq!(lane.members[0].template_id, "root");
            assert_eq!(
                lane.members[0].next_turn_index, 1,
                "the unsent parent continuation retains its original cursor"
            );
            for child in ["a", "b", "c"] {
                assert_eq!(lane.completed_prefixes[child], 1);
                assert!(
                    lane.members
                        .iter()
                        .all(|member| member.template_id != child)
                );
            }
            assert_eq!(handoff.recycle_draws, 0);
            for entry in log.iter() {
                let credit = credits
                    .0
                    .borrow()
                    .iter()
                    .find(|(id, turn, _)| id == &entry.conversation_id && *turn == entry.turn_index)
                    .cloned()
                    .unwrap();
                assert_eq!(credit.2, entry.start_ns);
            }
        } else {
            assert_eq!(
                log.len(),
                4,
                "quota admits parent and three child sends: {log:?}"
            );
            for entry in log.iter() {
                assert_eq!(
                    entry.start_ns, 0,
                    "overlap children send with their parent, before its response"
                );
                let credit = credits
                    .0
                    .borrow()
                    .iter()
                    .find(|(id, turn, _)| id == &entry.conversation_id && *turn == entry.turn_index)
                    .cloned()
                    .unwrap();
                assert_eq!(
                    credit.2, entry.start_ns,
                    "credit time must describe actual concurrent send"
                );
            }
            assert_eq!(handoff.lanes[&0].members[0].next_turn_index, 1);
        }
        assert_eq!(runtime.scheduler().task_count(), 0);
    });
    assert!(
        !outcome.deadlocked,
        "concurrent pressure and retained future work must drain"
    );
}

#[test]
fn pressure_keeps_two_actually_primed_streams_concurrent() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(ScriptedDispatcher {
                clock: runtime_clock,
                script: Vec::new(),
                late_notification_ns: Vec::new(),
                log: log.clone(),
            }),
            StopConfig::default(),
            false,
            crate::timing::Phase::Warmup,
        );
        let mut root = ReconstructedConversation {
            session_id: "root".into(),
            replay_scope_id: "root".into(),
            parent_conversation_id: None,
            turns: [
                turn(0.0, None, "root0"),
                turn(1000.0, None, "root1"),
                turn(1010.0, None, "root2"),
            ]
            .into_iter()
            .collect(),
        };
        root.turns[0]
            .spawn_branch
            .push(crate::agentx::loader::SpawnBranch {
                branch_id: "child".into(),
                source_order: 0,
                child_session_ids: vec!["child".into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(0.0),
                overlaps_parent_issue: true,
            });
        let rows = vec![
            root,
            ReconstructedConversation {
                session_id: "child".into(),
                replay_scope_id: "root".into(),
                parent_conversation_id: Some("root".into()),
                turns: [
                    turn(0.0, None, "child0"),
                    turn(1000.0, None, "child1"),
                    turn(1010.0, None, "child2"),
                ]
                .into_iter()
                .collect(),
            },
        ];
        let mut cfg = config(&rows);
        cfg.phase = AgenticPhase::Warmup;
        cfg.warmup_requests_per_lane = Some(4);
        Arc::make_mut(&mut cfg.lanes).lanes = vec![
            CanonicalTraceIndex::build(&rows)
                .unwrap()
                .snapshot_at("root", 500.0)
                .unwrap()
                .unwrap(),
        ];
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        super::super::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &ledger_slot,
            false,
        )
        .await
        .unwrap();
        assert!(!runtime.has_fatal_error());
        let log = log.borrow();
        assert_eq!(
            log.len(),
            6,
            "two primers plus four admitted pressure turns: {log:?}"
        );
        for turn_index in 0..3 {
            let starts = log
                .iter()
                .filter(|entry| entry.turn_index == turn_index)
                .map(|entry| entry.start_ns)
                .collect::<Vec<_>>();
            assert_eq!(
                starts,
                [turn_index as i64 * MS; 2],
                "both actually primed streams remain concurrent"
            );
        }
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn pressure_overlap_children_send_concurrently_without_shifting_credit_time() {
    concurrent_pressure_case(false);
}

#[test]
fn pressure_duration_cutoff_drains_issued_overlap_and_retains_parent_cursor() {
    concurrent_pressure_case(true);
}

#[test]
fn timestamp_less_initial_lanes_do_not_shift_recorded_spread_anchors() {
    for cap_seconds in [None, Some(300.0)] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let log = Rc::new(RefCell::new(Vec::new()));
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(ScriptedDispatcher {
                    clock: runtime_clock,
                    script: Vec::new(),
                    late_notification_ns: Vec::new(),
                    log: log.clone(),
                }),
                StopConfig {
                    total_expected_requests: Some(4),
                    ..Default::default()
                },
                false,
                crate::timing::Phase::Profiling,
            );
            let mut untimed_turns = vec![
                turn(0.0, None, "old"),
                turn(0.0, Some(20.0), "resume"),
                turn(0.0, Some(100.0), "next"),
            ];
            for turn in &mut untimed_turns {
                turn.timestamp_ms = None;
            }
            let rows = vec![
                ReconstructedConversation {
                    session_id: "root".into(),
                    replay_scope_id: "root".into(),
                    parent_conversation_id: None,
                    turns: [
                        turn(900_000.0, None, "first"),
                        turn(900_101.0, Some(100.0), "next"),
                    ]
                    .into_iter()
                    .collect(),
                },
                ReconstructedConversation {
                    session_id: "untimed".into(),
                    replay_scope_id: "untimed".into(),
                    parent_conversation_id: None,
                    turns: untimed_turns.into_iter().collect(),
                },
            ];
            let index = CanonicalTraceIndex::build(&rows).unwrap();
            let mut cfg = config(&rows);
            cfg.concurrency = 2;
            cfg.root_idle_gap_cap_seconds = cap_seconds;
            cfg.lanes = Arc::new(AgenticLanePlan {
                lanes: vec![
                    index.snapshot_at("root", 0.0).unwrap().unwrap(),
                    index
                        .snapshot_without_timestamps("untimed", 1)
                        .unwrap()
                        .unwrap(),
                ],
                recycle_roots: Vec::new(),
                sampler_draws: 2,
                loop_layout: None,
            });
            let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
            let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
            super::super::phase::execute_profiling(
                runtime.clone(),
                Rc::new(RefCell::new(build_source(&rows))),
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
            assert!(!runtime.has_fatal_error());
            let log = log.borrow();
            assert_eq!(log.len(), 4);
            for (root, first_index) in [("root", 0), ("untimed", 1)] {
                let first = log
                    .iter()
                    .find(|entry| entry.conversation_id == root && entry.turn_index == first_index)
                    .unwrap();
                let next = log
                    .iter()
                    .find(|entry| {
                        entry.conversation_id == root && entry.turn_index == first_index + 1
                    })
                    .unwrap();
                assert_eq!(
                    first.start_ns, 0,
                    "untimed lanes start immediately and must not shift the timestamped lane"
                );
                assert_eq!(next.start_ns, first.end_ns + 100 * MS);
            }
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn profiling_preserves_global_recorded_offsets_with_a_finite_idle_cap() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(ScriptedDispatcher {
            clock: runtime_clock.clone(),
            script: Vec::new(),
            late_notification_ns: Vec::new(),
            log: log.clone(),
        });
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(16),
                ..Default::default()
            },
            false,
            crate::timing::Phase::Profiling,
        );
        let rows = (0..8)
            .map(|lane| {
                let root = if lane == 0 {
                    "root".to_owned()
                } else {
                    format!("lane{lane}")
                };
                let first_ms = 900_000.0 + (7 - lane) as f64 * 1000.0;
                ReconstructedConversation {
                    session_id: root.clone(),
                    replay_scope_id: root,
                    parent_conversation_id: None,
                    turns: [
                        turn(first_ms, None, "first"),
                        turn(first_ms + 101.0, Some(100.0), "next"),
                    ]
                    .into_iter()
                    .collect(),
                }
            })
            .collect::<Vec<_>>();
        let index = CanonicalTraceIndex::build(&rows).unwrap();
        let mut cfg = config(&rows);
        cfg.concurrency = 8;
        cfg.root_idle_gap_cap_seconds = Some(300.0);
        cfg.lanes = Arc::new(AgenticLanePlan {
            lanes: rows
                .iter()
                .map(|row| index.snapshot_at(&row.session_id, 0.0).unwrap().unwrap())
                .collect(),
            recycle_roots: Vec::new(),
            sampler_draws: 8,
            loop_layout: None,
        });
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
        super::super::phase::execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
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
        assert!(!runtime.has_fatal_error());
        let log = log.borrow();
        assert_eq!(log.len(), 16);
        for (lane, row) in rows.iter().enumerate() {
            let first = log
                .iter()
                .find(|entry| entry.conversation_id == row.session_id && entry.turn_index == 0)
                .unwrap();
            let next = log
                .iter()
                .find(|entry| entry.conversation_id == row.session_id && entry.turn_index == 1)
                .unwrap();
            // The pinned Python release subtracts the global minimum offset;
            // the 300-second idle watchdog does not redistribute lane starts.
            assert_eq!(first.start_ns, (7 - lane) as i64 * 1_000 * MS);
            assert_eq!(next.start_ns, first.end_ns + 100 * MS);
        }
    });
    assert!(
        !outcome.deadlocked,
        "global-spread profiling must not deadlock"
    );
}

/// Warmup-spread divergence witness: the warmup lead clamp FUNCTION
/// is `min(lead, cap)` in the oracle and natively, but the CAP SOURCE
/// differs. The oracle (pinned ai-dynamo/aiperf @ 62510dc2b) binds the TRACE
/// idle cap (`_phase_offset_cap_ms`; 300 s in the MVP recipe), so a 20 s lead
/// survives and the global t*-alignment spread is 15 s. Native (like agentx-v1.0.12 @ e4bb2f83) binds the
/// SYSTEM idle cap
/// (10 s), clamping that lead to 10 s and tightening the spread to 5 s. This
/// control pins the native wiring: lane A's primer leads t* by 20 s, lane B's
/// by 5 s; under the system cap lane B fires 5 s after lane A (not 15 s).
#[test]
fn warmup_spread_leads_clamp_at_the_system_idle_cap() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(ScriptedDispatcher {
            clock: runtime_clock.clone(),
            script: Vec::new(),
            late_notification_ns: Vec::new(),
            log: log.clone(),
        });
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(2),
                ..Default::default()
            },
            false,
            crate::timing::Phase::Warmup,
        );
        let rows = vec![
            ReconstructedConversation {
                session_id: "laneA".into(),
                replay_scope_id: "laneA".into(),
                parent_conversation_id: None,
                turns: [
                    turn(80_000.0, None, "laneA q0"),
                    turn(100_000.0, Some(500.0), "laneA q1"),
                ]
                .into_iter()
                .collect(),
            },
            ReconstructedConversation {
                session_id: "laneB".into(),
                replay_scope_id: "laneB".into(),
                parent_conversation_id: None,
                turns: [
                    turn(95_000.0, None, "laneB q0"),
                    turn(100_000.0, Some(500.0), "laneB q1"),
                ]
                .into_iter()
                .collect(),
            },
        ];
        let index = CanonicalTraceIndex::build(&rows).unwrap();
        let lanes: Vec<_> = ["laneA", "laneB"]
            .iter()
            .map(|root| index.snapshot_at(root, 100_000.0).unwrap().unwrap())
            .collect();
        let cfg = AgenticReplayConfig {
            phase: AgenticPhase::Warmup,
            // The native wiring: the SYSTEM idle cap feeds the warmup lead
            // clamp (harness lineage), not the trace cap.
            system_idle_gap_cap_ms: Some(10_000.0),
            burst_phase_starts: false,
            benchmark_id: "warmup-spread-witness".into(),
            cache_bust_target: CacheBustTarget::None,
            trees: Rc::new(build_tree_specs(&rows).unwrap()),
            concurrency: 2,
            lanes: Arc::new(AgenticLanePlan {
                lanes,
                recycle_roots: Vec::new(),
                sampler_draws: 2,
                loop_layout: None,
            }),
            cache_warmup_duration_s: None,
            warmup_requests_per_lane: None,
            max_tokens_override: None,
            warmup_handoff: new_warmup_handoff_carrier(),
            root_idle_gap_cap_seconds: None,
        };
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        super::super::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &ledger_slot,
            false,
        )
        .await
        .unwrap();
        assert!(!runtime.has_fatal_error());
        let log = log.borrow();
        assert_eq!(log.len(), 2, "each lane primes exactly once: {log:?}");
        assert_eq!(log[0].conversation_id, "laneA");
        assert_eq!(log[1].conversation_id, "laneB");
        assert_eq!(
            log[0].start_ns, 0,
            "the furthest-before-t* primer fires at 0"
        );
        assert_eq!(
            log[1].start_ns,
            5_000 * MS,
            // Public oracle reference: ai-dynamo/aiperf @ `62510dc2b`.
            "system-cap wiring: lane B fires 5s after lane A (the oracle's \
             trace-cap wiring would give 15s — recorded divergence)"
        );
    });
    assert!(!outcome.deadlocked, "warmup phase must not deadlock");
}

/// Drive the two-turn profiling phase with a per-turn delayed terminal
/// notification, returning the dispatch log (collected inside the clock body).
fn run_two_turn_with_late_notification(late_notification_ns: Vec<i64>) -> Vec<DispatchLogEntry> {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let log = Rc::new(RefCell::new(Vec::new()));
    let log_for_body = log.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(ScriptedDispatcher {
            clock: runtime_clock.clone(),
            script: Vec::new(),
            late_notification_ns,
            log: log_for_body.clone(),
        });
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(2),
                ..Default::default()
            },
            false,
            crate::timing::Phase::Profiling,
        );
        // Recorded end-to-start delay of 9 ms into turn 1.
        let rows = vec![ReconstructedConversation {
            session_id: "root".into(),
            replay_scope_id: "root".into(),
            parent_conversation_id: None,
            turns: [turn(0.0, None, "root q0"), turn(10.0, Some(9.0), "root q1")]
                .into_iter()
                .collect(),
        }];
        let cfg = config(&rows);
        let ledger_slot: LedgerSlot = Rc::new(RefCell::new(None));
        let driver_slot: RefCell<Option<Rc<Driver>>> = RefCell::new(None);
        super::super::phase::execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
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
        assert!(!runtime.has_fatal_error());
    });
    assert!(!outcome.deadlocked, "profiling phase must not deadlock");
    let log = log.borrow().clone();
    assert_eq!(log.len(), 2, "both turns dispatch exactly once: {log:?}");
    log
}

/// A delayed terminal notification must not shift the authored deadline.
/// The continuation target is the CAPTURED terminal
/// plus the recorded delay, an absolute deadline: when the notification
/// arrives late but the deadline is still ahead, the turn fires at exactly the
/// deadline, absorbing the notification latency.
#[test]
fn delayed_notification_inside_the_delay_fires_at_the_authored_deadline() {
    let log = run_two_turn_with_late_notification(vec![3 * MS]);
    assert_eq!(
        log[1].start_ns - log[0].end_ns,
        9 * MS,
        "turn 1 fires at end(0) + 9 ms; a 3 ms late notification is absorbed, \
         not added"
    );
}

/// When the delayed notification arrives AFTER the authored deadline, the turn
/// releases on receipt — never before it, and never re-adding the delay on top
/// of the late receipt.
#[test]
fn delayed_notification_past_the_deadline_releases_on_receipt_not_receipt_plus_delay() {
    let log = run_two_turn_with_late_notification(vec![20 * MS]);
    assert_eq!(
        log[1].start_ns - log[0].end_ns,
        20 * MS,
        "turn 1 releases at the 20 ms late receipt, not 20 + 9 ms"
    );
}
