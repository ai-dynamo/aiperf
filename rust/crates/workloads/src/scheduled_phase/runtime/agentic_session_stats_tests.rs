// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX root-credit statistics through the real phase runner and observer.
//!
//! Source fixtures use the compiled resident-dataset construction from
//! agentic_replay/drive/quota_recycle_handoff_tests.rs; no expected counter is
//! injected into a runtime. The designated oracle counts root starts and final
//! root returns, not tree-slot retirement.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use async_trait::async_trait;
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};
use {
    aiperf_workloads::agentx::loader::JoinPrerequisite,
    aiperf_workloads::agentx::loader::ReconstructedConversation,
    aiperf_workloads::agentx::loader::ReconstructedTurn,
    aiperf_workloads::agentx::loader::SpawnBranch,
};
use {
    aiperf_workloads::multiturn::ConversationSource,
    aiperf_workloads::multiturn::NativeDatasetConversationSource,
    aiperf_workloads::multiturn::PreparedEndpointTableResolver,
    aiperf_workloads::multiturn::prepare_resident_dataset,
};
use {
    aiperf_workloads::timing::ClockPhaseRunner, aiperf_workloads::timing::GracePeriod,
    aiperf_workloads::timing::PhaseBranchStats, aiperf_workloads::timing::PhaseLiveCounters,
    aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseProgress,
    aiperf_workloads::timing::PhaseProgressCounters, aiperf_workloads::timing::PhaseRunner,
    aiperf_workloads::timing::StopConfig,
};
use {
    aiperf_workloads::timing::phase::SessionEnd, aiperf_workloads::timing::phase::SessionRetirement,
};

use super::*;
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::WarmupHandoffCarrier,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan,
    aiperf_workloads::scheduling::agentic_tree::build_tree_specs,
};

const MS: i64 = 1_000_000;

type ContextSlot = Rc<RefCell<Option<PhaseContext>>>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Wire {
    phase: CreditPhase,
    conversation: String,
    turn: usize,
    correlation: String,
}

#[derive(Default)]
struct SessionObserver {
    completed: RefCell<Vec<PhaseStats>>,
    mirrors: RefCell<BTreeMap<usize, Arc<PhaseLiveCounters>>>,
}

impl PhaseObserver for SessionObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {}
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}

    fn on_phase_complete(&self, stats: PhaseStats, _: Option<PhaseBranchStats>) {
        let live = self.mirrors.borrow()[&stats.phase_index].load_consistent();
        assert_eq!(live.sent_sessions, stats.sent_sessions);
        assert_eq!(live.completed_sessions, stats.completed_sessions);
        assert_eq!(live.cancelled_sessions, stats.cancelled_sessions);
        self.completed.borrow_mut().push(stats);
    }

    fn wants_live_counters(&self) -> bool {
        true
    }

    fn on_live_counters(&self, index: usize, counters: Arc<PhaseLiveCounters>) {
        self.mirrors.borrow_mut().insert(index, counters);
    }
}

struct Recorder {
    clock: Rc<dyn Clock>,
    context: ContextSlot,
    wires: RefCell<Vec<Wire>>,
    physical_at_dispatch: RefCell<Vec<PhaseProgressCounters>>,
    root_terminal: ReplayTerminalStatus,
    probe_child_hold: bool,
    while_child_held: RefCell<Vec<PhaseProgressCounters>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for Recorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.wires.borrow_mut().push(Wire {
            phase: turn.credit_phase,
            conversation: turn.conversation_id.clone(),
            turn: turn.turn_index,
            correlation: turn.x_correlation_id.clone(),
        });
        self.physical_at_dispatch.borrow_mut().push(
            self.context
                .borrow()
                .as_ref()
                .unwrap()
                .progress()
                .snapshot(),
        );
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        if self.probe_child_hold && turn.agent_depth > 0 {
            self.clock.clone().sleep(5 * MS).await;
            self.while_child_held.borrow_mut().push(
                self.context
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .progress()
                    .snapshot(),
            );
            self.clock.clone().sleep(100 * MS).await;
        } else {
            self.clock.clone().sleep(MS).await;
        }
        let terminal = if turn.agent_depth == 0 && turn.is_final_turn() {
            self.root_terminal
        } else {
            ReplayTerminalStatus::Completed
        };
        on_first_token(self.clock.now_ns() - start_ns);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, terminal);
        Ok(TurnDispatchOutcome {
            completion_error: if matches!(
                terminal,
                ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
            ) {
                CompletionError::Present
            } else {
                CompletionError::Absent
            },
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: Some(self.clock.now_ns()),
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
}

/// Capture the actual runner context while delegating all execution to production.
struct CaptureFactory {
    inner: Rc<ScheduledPhaseExecutionFactory>,
    context: ContextSlot,
}

impl PhaseExecutionFactory for CaptureFactory {
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        *self.context.borrow_mut() = Some(context.clone());
        self.inner.create(config, context)
    }
}

async fn run_phase(
    plan: ScheduledPhasePlan,
    clock: Rc<dyn Clock>,
    dispatcher: Rc<Recorder>,
    observer: Rc<SessionObserver>,
) -> (PhaseStats, Rc<ScheduledRuntime>, PhaseContext) {
    let config = plan.config.clone();
    let factory = Rc::new(ScheduledPhaseExecutionFactory {
        clock: clock.clone(),
        credit_returns: CreditReturnDemux::new(dispatcher.clone()),
        dispatcher: dispatcher.clone(),
        plans: RefCell::new(BTreeMap::from([(config.id.clone(), plan)])),
        reports: Rc::new(RefCell::new(Vec::new())),
        runtimes: RefCell::new(Vec::new()),
        defer_reports: false,
        native_results: aiperf_results::metrics::native_report_observer_factory(),
        capture_ledgers: RefCell::new(Vec::new()),
    });
    let capture = Rc::new(CaptureFactory {
        inner: factory.clone(),
        context: dispatcher.context.clone(),
    });
    let runner = ClockPhaseRunner::new(config, clock, observer, capture).unwrap();
    let stats = runner.run(true).await.unwrap();
    let runtime = factory.runtimes.borrow()[0].clone();
    let context = dispatcher.context.borrow().as_ref().unwrap().clone();
    (stats, runtime, context)
}

fn turn(timestamp_ms: f64, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: Some(1.0),
        source_trace_id: "root-session-stats-source".into(),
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

fn conversation(id: &str, parent: Option<&str>, timestamps: &[f64]) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: parent.map(str::to_string),
        turns: timestamps
            .iter()
            .enumerate()
            .map(|(index, ts)| turn(*ts, &format!("{id} q{index}")))
            .collect(),
    }
}

fn source(rows: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        rows,
        true,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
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

fn workload(
    rows: &[ReconstructedConversation],
    phase: AgenticPhase,
    t_star: f64,
    quota: Option<u32>,
    carrier: WarmupHandoffCarrier,
) -> Rc<AgenticReplayWorkload> {
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", t_star)
        .unwrap()
        .unwrap();
    let config = AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "root-session-stats".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: Vec::new(),
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: quota,
        max_tokens_override: None,
        warmup_handoff: carrier,
        root_idle_gap_cap_seconds: None,
    };
    Rc::new(AgenticReplayWorkload::new(source(rows), config).unwrap())
}

fn plan(
    id: &str,
    kind: PhaseKind,
    phase_index: usize,
    requests: Option<u64>,
    workload: Rc<AgenticReplayWorkload>,
) -> ScheduledPhasePlan {
    ScheduledPhasePlan::new(
        PhaseConfig::new(
            id,
            kind,
            StopConfig {
                total_expected_requests: requests,
                ..Default::default()
            },
        )
        .with_phase_index(phase_index)
        .with_grace_period(GracePeriod::Infinite),
        workload,
        ScheduledAncillaryPolicies::default(),
    )
    .with_enforce_stop(false)
}

fn assert_retired(runtime: &ScheduledRuntime, context: &PhaseContext) {
    let physical = runtime.admission_state();
    assert_eq!(physical.open_owner_sessions, 0);
    assert_eq!(physical.total_session_turns, physical.root_requests_sent);
    let progress = context.progress().snapshot();
    assert_eq!(progress.open_owner_sessions, 0);
    assert_eq!(progress.pending_branch_work, 0);
    assert_eq!(progress.total_session_turns, progress.root_requests_sent);
    assert_eq!(runtime.session_retire_errors(), 0);
    assert_eq!(runtime.active_session_count(), 0);
}

#[test]
fn rootless_child_only_phase_reports_zero_root_sessions() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let mut root = conversation("root", None, &[0.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "background".into(),
            source_order: 0,
            child_session_ids: vec!["child".into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(0.5),
            overlaps_parent_issue: true,
        });
        let rows = vec![
            root,
            conversation("child", Some("root"), &[0.5, 10.0, 20.0]),
        ];
        let snapshot = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at("root", 5.0)
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.members.len(), 1);
        assert_eq!(snapshot.members[0].template_id, "child");
        assert_eq!(snapshot.members[0].next_turn_index, 1);
        assert!(snapshot.members[0].agent_depth > 0);
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            context: Rc::new(RefCell::new(None)),
            wires: RefCell::new(Vec::new()),
            physical_at_dispatch: RefCell::new(Vec::new()),
            root_terminal: ReplayTerminalStatus::Completed,
            probe_child_hold: false,
            while_child_held: RefCell::new(Vec::new()),
        });
        let observer = Rc::new(SessionObserver::default());
        let (stats, runtime, context) = run_phase(
            plan(
                "rootless",
                PhaseKind::Profiling,
                0,
                Some(2),
                workload(
                    &rows,
                    AgenticPhase::Profiling,
                    5.0,
                    None,
                    new_warmup_handoff_carrier(),
                ),
            ),
            runtime_clock,
            dispatcher.clone(),
            observer.clone(),
        )
        .await;
        assert_eq!((stats.requests_sent, stats.requests_completed), (2, 2));
        assert_eq!(
            (
                stats.sent_sessions,
                stats.completed_sessions,
                stats.cancelled_sessions
            ),
            (0, 0, 0)
        );
        assert_eq!(
            (stats.final_sent_sessions, stats.final_completed_sessions),
            (Some(0), Some(0))
        );
        assert_eq!(
            dispatcher
                .wires
                .borrow()
                .iter()
                .map(|wire| (wire.conversation.as_str(), wire.turn))
                .collect::<Vec<_>>(),
            [("child", 1), ("child", 2)]
        );
        for actual in dispatcher.physical_at_dispatch.borrow().iter() {
            assert_eq!(actual.sent_sessions, 1);
            assert_eq!(actual.open_owner_sessions, 1);
            assert!(actual.pending_branch_work > 0);
        }
        assert_eq!(context.progress().snapshot().sent_sessions, 1);
        assert_retired(&runtime, &context);
        assert_eq!(observer.completed.borrow().len(), 1);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn quota_cut_root_hands_off_without_semantic_finish_and_resumes_fresh_phase() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let rows = vec![conversation("root", None, &[0.0, 10.0, 20.0])];
        let carrier = new_warmup_handoff_carrier();
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            context: Rc::new(RefCell::new(None)),
            wires: RefCell::new(Vec::new()),
            physical_at_dispatch: RefCell::new(Vec::new()),
            root_terminal: ReplayTerminalStatus::Completed,
            probe_child_hold: false,
            while_child_held: RefCell::new(Vec::new()),
        });
        let observer = Rc::new(SessionObserver::default());
        let (warmup, warmup_runtime, warmup_context) = run_phase(
            plan(
                "warmup",
                PhaseKind::Warmup,
                0,
                None,
                workload(&rows, AgenticPhase::Warmup, 0.0, Some(1), carrier.clone()),
            ),
            runtime_clock.clone(),
            dispatcher.clone(),
            observer.clone(),
        )
        .await;
        assert_eq!((warmup.requests_sent, warmup.requests_completed), (1, 1));
        assert_eq!(
            (
                warmup.sent_sessions,
                warmup.completed_sessions,
                warmup.cancelled_sessions
            ),
            (1, 0, 0)
        );
        assert_eq!(
            (warmup.final_sent_sessions, warmup.final_completed_sessions),
            (Some(1), Some(0))
        );
        assert_retired(&warmup_runtime, &warmup_context);
        let handoff = carrier.lock().unwrap().clone().unwrap();
        let retained = &handoff.lanes[&0];
        assert_eq!(retained.members.len(), 1);
        assert_eq!(retained.members[0].next_turn_index, 1);
        let root_uuid = retained.root_uuid.clone();
        assert_eq!(retained.members[0].session_uuid, root_uuid);
        assert_eq!(handoff.recycle_draws, 0);
        assert_eq!(
            dispatcher.wires.borrow().as_slice(),
            &[Wire {
                phase: CreditPhase::Warmup,
                conversation: "root".into(),
                turn: 0,
                correlation: root_uuid.clone(),
            }]
        );

        // source() recompiles a new resident source here, after warmup; the
        // production factory also creates an independent profiling runtime.
        let (profiling, profiling_runtime, profiling_context) = run_phase(
            plan(
                "profiling",
                PhaseKind::Profiling,
                1,
                Some(2),
                workload(&rows, AgenticPhase::Profiling, 0.0, None, carrier.clone()),
            ),
            runtime_clock,
            dispatcher.clone(),
            observer.clone(),
        )
        .await;
        assert!(!Rc::ptr_eq(&warmup_runtime, &profiling_runtime));
        assert_eq!(
            (profiling.requests_sent, profiling.requests_completed),
            (2, 2)
        );
        assert_eq!(
            (
                profiling.sent_sessions,
                profiling.completed_sessions,
                profiling.cancelled_sessions
            ),
            (1, 1, 0)
        );
        assert_eq!(
            (
                profiling.final_sent_sessions,
                profiling.final_completed_sessions
            ),
            (Some(1), Some(1))
        );
        assert_eq!(
            dispatcher.wires.borrow().as_slice(),
            &[
                Wire {
                    phase: CreditPhase::Warmup,
                    conversation: "root".into(),
                    turn: 0,
                    correlation: root_uuid.clone()
                },
                Wire {
                    phase: CreditPhase::Profiling,
                    conversation: "root".into(),
                    turn: 1,
                    correlation: root_uuid.clone()
                },
                Wire {
                    phase: CreditPhase::Profiling,
                    conversation: "root".into(),
                    turn: 2,
                    correlation: root_uuid
                },
            ]
        );
        assert!(carrier.lock().unwrap().is_none());
        assert_retired(&profiling_runtime, &profiling_context);
        assert_eq!(observer.completed.borrow().len(), 2);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn default_owner_statistics_keep_physical_tree_terminal_contract() {
    let progress = PhaseProgress::new(StopConfig::default());
    progress.admit_tree_owner(0).unwrap();
    assert_eq!(progress.snapshot().session_stats().sent, 1);
    assert!(progress.snapshot().root_credit_sessions.is_none());
    progress
        .retire_tree_owner(&SessionRetirement {
            session_id: "rootless-physical-owner",
            planned: 0,
            issued: 0,
            end: SessionEnd::Finished,
        })
        .unwrap();
    progress.mark_sending_complete();
    progress.freeze_completed_counts();
    let physical = progress.snapshot();
    let reported = physical.session_stats();
    assert_eq!(
        (reported.sent, reported.completed, reported.cancelled),
        (1, 1, 0)
    );
    assert_eq!(
        (reported.final_sent, reported.final_completed),
        (Some(1), Some(1))
    );
    assert_eq!(physical.open_owner_sessions, 0);
}

#[test]
fn final_root_return_counts_once_while_background_tree_remains_owned() {
    for terminal in [
        ReplayTerminalStatus::Completed,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
        ReplayTerminalStatus::Canceled,
    ] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let mut root = conversation("root", None, &[0.0]);
            root.turns[0].spawn_branch.push(SpawnBranch {
                branch_id: "background".into(),
                source_order: 0,
                child_session_ids: vec!["child".into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(0.5),
                overlaps_parent_issue: true,
            });
            let rows = vec![root, conversation("child", Some("root"), &[0.5])];
            let dispatcher = Rc::new(Recorder {
                clock: runtime_clock.clone(),
                context: Rc::new(RefCell::new(None)),
                wires: RefCell::new(Vec::new()),
                physical_at_dispatch: RefCell::new(Vec::new()),
                root_terminal: terminal,
                probe_child_hold: true,
                while_child_held: RefCell::new(Vec::new()),
            });
            let observer = Rc::new(SessionObserver::default());
            let (stats, runtime, context) = run_phase(
                plan(
                    "background-final",
                    PhaseKind::Profiling,
                    0,
                    Some(2),
                    workload(
                        &rows,
                        AgenticPhase::Profiling,
                        0.0,
                        None,
                        new_warmup_handoff_carrier(),
                    ),
                ),
                runtime_clock,
                dispatcher.clone(),
                observer,
            )
            .await;
            let expected = if terminal == ReplayTerminalStatus::Canceled {
                (1, 0, 1)
            } else {
                (1, 1, 0)
            };
            let probes = dispatcher.while_child_held.borrow();
            assert_eq!(
                probes.len(),
                1,
                "the background request must actually remain in flight"
            );
            let physical = &probes[0];
            let root_stats = physical.session_stats();
            assert_eq!(
                (root_stats.sent, root_stats.completed, root_stats.cancelled),
                expected
            );
            assert_eq!(
                physical.open_owner_sessions, 1,
                "root final is not whole-tree drain"
            );
            assert!(physical.pending_branch_work > 0);
            assert_eq!(
                physical.completed_sessions, 0,
                "the physical owner has not retired"
            );
            assert_eq!(
                (
                    stats.sent_sessions,
                    stats.completed_sessions,
                    stats.cancelled_sessions
                ),
                expected,
                "child return and physical teardown must not add another root terminal"
            );
            assert_eq!(
                stats.request_errors,
                u64::from(matches!(
                    terminal,
                    ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
                ))
            );
            assert_eq!(
                stats.requests_cancelled,
                u64::from(terminal == ReplayTerminalStatus::Canceled)
            );
            assert_eq!(stats.requests_sent, 2);
            assert_eq!(dispatcher.wires.borrow().len(), 2);
            assert_retired(&runtime, &context);
        });
        assert!(!outcome.deadlocked, "terminal={terminal:?}");
    }
}

#[test]
fn final_root_on_first_request_freezes_the_actual_session_start() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let rows = vec![conversation("root", None, &[0.0])];
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            context: Rc::new(RefCell::new(None)),
            wires: RefCell::new(Vec::new()),
            physical_at_dispatch: RefCell::new(Vec::new()),
            root_terminal: ReplayTerminalStatus::Completed,
            probe_child_hold: false,
            while_child_held: RefCell::new(Vec::new()),
        });
        let (stats, runtime, context) = run_phase(
            plan(
                "first-final",
                PhaseKind::Profiling,
                0,
                Some(1),
                workload(
                    &rows,
                    AgenticPhase::Profiling,
                    0.0,
                    None,
                    new_warmup_handoff_carrier(),
                ),
            ),
            runtime_clock,
            dispatcher,
            Rc::new(SessionObserver::default()),
        )
        .await;
        assert_eq!(
            (stats.final_sent_sessions, stats.final_completed_sessions),
            (Some(1), Some(1))
        );
        assert_eq!((stats.requests_sent, stats.requests_completed), (1, 1));
        assert_retired(&runtime, &context);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn gated_parent_admission_counts_before_any_root_wire_without_double_start() {
    use {
        aiperf_workloads::agentx::replay_dependencies::RecordedTurnInterval,
        aiperf_workloads::agentx::replay_dependencies::ReplayTurnKey,
        aiperf_workloads::agentx::replay_dependencies::infer_cross_stream_predecessors,
        aiperf_workloads::agentx::replay_dependencies::weka_replay_dependency_scope,
    };

    for requests in [1_u64, 2_u64] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            // This join consumes child turn 1, whose recorded interval ends at
            // 101ms. An earlier join would make interval inference order that
            // child after the root join, contradicting the explicit child gate.
            let mut root = conversation("root", None, &[0.0, 150.0]);
            root.turns[0].spawn_branch.push(SpawnBranch {
                branch_id: "join-child".into(),
                source_order: 0,
                child_session_ids: vec!["child".into()],
                background: false,
                mode_fork: false,
                start_timestamp_ms: Some(0.5),
                overlaps_parent_issue: true,
            });
            root.turns[1].join_prerequisite.push(JoinPrerequisite {
                branch_id: "join-child".into(),
                child_session_ids: vec!["child".into()],
            });
            let rows = vec![root, conversation("child", Some("root"), &[0.5, 100.0])];
            assert_eq!(
                weka_replay_dependency_scope("child", "root"),
                weka_replay_dependency_scope("root", "root"),
            );
            let trees = build_tree_specs(&rows).unwrap();
            let tree = trees.iter().find(|tree| tree.root == "root").unwrap();
            let intervals = tree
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
                .collect::<Vec<_>>();
            let predecessors = infer_cross_stream_predecessors(&intervals);
            let root_join = ReplayTurnKey {
                conversation_id: "root".into(),
                turn_index: 1,
            };
            let child_tail = ReplayTurnKey {
                conversation_id: "child".into(),
                turn_index: 1,
            };
            assert_eq!(predecessors[&root_join], vec![child_tail.clone()]);
            assert_eq!(
                predecessors[&child_tail],
                vec![ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 0
                }],
                "the first child wire must depend only on the already-completed root prefix",
            );
            let snapshot = CanonicalTraceIndex::build(&rows)
                .unwrap()
                .snapshot_at("root", 5.0)
                .unwrap()
                .unwrap();
            assert_eq!(snapshot.members.len(), 2);
            assert_eq!(snapshot.members[0].template_id, "root");
            assert_eq!(snapshot.members[0].next_turn_index, 1);
            assert!(snapshot.members[0].waiting_on_children);
            assert!(!snapshot.members[1].waiting_on_children);
            let dispatcher = Rc::new(Recorder {
                clock: runtime_clock.clone(),
                context: Rc::new(RefCell::new(None)),
                wires: RefCell::new(Vec::new()),
                physical_at_dispatch: RefCell::new(Vec::new()),
                root_terminal: ReplayTerminalStatus::Completed,
                probe_child_hold: false,
                while_child_held: RefCell::new(Vec::new()),
            });
            let (stats, runtime, context) = run_phase(
                plan(
                    "gated",
                    PhaseKind::Profiling,
                    0,
                    Some(requests),
                    workload(
                        &rows,
                        AgenticPhase::Profiling,
                        5.0,
                        None,
                        new_warmup_handoff_carrier(),
                    ),
                ),
                runtime_clock,
                dispatcher.clone(),
                Rc::new(SessionObserver::default()),
            )
            .await;
            let wires = dispatcher.wires.borrow();
            assert_eq!(wires[0].conversation, "child");
            assert_eq!(wires[0].turn, 1);
            let first_dispatch = dispatcher.physical_at_dispatch.borrow()[0];
            assert_eq!(
                first_dispatch.root_requests_sent, 0,
                "no root credit has been issued"
            );
            assert_eq!(first_dispatch.open_owner_sessions, 1);
            let admitted = first_dispatch.session_stats();
            assert_eq!(
                (admitted.sent, admitted.completed, admitted.cancelled),
                (1, 0, 0),
                "oracle acquire_lane_credit counts this gated root before its first wire"
            );
            assert_eq!(
                stats.sent_sessions, 1,
                "the eventual join cannot start the session twice"
            );
            assert_eq!(stats.completed_sessions, u64::from(requests == 2));
            assert_eq!(
                stats.cancelled_sessions, 0,
                "cutting off a gated root is not a final-root cancellation"
            );
            assert_eq!(wires.len(), requests as usize);
            if requests == 2 {
                assert_eq!((wires[1].conversation.as_str(), wires[1].turn), ("root", 1));
            }
            assert_retired(&runtime, &context);
        });
        assert!(!outcome.deadlocked, "requests={requests}");
    }
}
