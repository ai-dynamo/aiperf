// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical native AgentX joins require both replay deadline and live child drain.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::replay_dependencies::{
    RecordedTurnInterval, ReplayTurnKey, infer_cross_stream_predecessors,
};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    GracePeriod, NoopPhaseObserver, PhaseConfig, PhaseKind, StopConfig,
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

#[derive(Clone, Debug)]
struct Seen {
    conversation_id: String,
    correlation_id: String,
    root_id: String,
    turn_index: usize,
    dispatch_ms: f64,
}

struct SimDispatcher {
    clock: Rc<dyn Clock>,
    child_terminal: ReplayTerminalStatus,
    child_delay_ns: i64,
    overflow_member: Option<&'static str>,
    seen: RefCell<Vec<Seen>>,
    closed: RefCell<Vec<String>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for SimDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        let root_id = turn
            .root_correlation_id
            .clone()
            .expect("explicit canonical root UUID");
        self.seen.borrow_mut().push(Seen {
            conversation_id: turn.conversation_id.clone(),
            correlation_id: turn.x_correlation_id.clone(),
            root_id,
            turn_index: turn.turn_index,
            dispatch_ms: start_ns as f64 / 1_000_000.0,
        });
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock
            .clone()
            .sleep(if turn.conversation_id == "child" {
                self.child_delay_ns
            } else {
                10_000_000
            })
            .await;
        on_first_token(10_000_000);
        observer.on_token(turn.uuid, self.clock.now_ns());
        let context_overflow = self.overflow_member == Some(turn.conversation_id.as_str());
        let terminal = if context_overflow {
            ReplayTerminalStatus::Failed
        } else if turn.conversation_id == "child" {
            self.child_terminal
        } else {
            ReplayTerminalStatus::Completed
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
            last_content_ns: None,
            terminal,
            response_text: format!("reply-{}", turn.turn_index),
            model_response: ModelResponseMetadata {
                context_overflow,
                ..Default::default()
            },
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }

    fn close_session(&self, id: &str) {
        self.closed.borrow_mut().push(id.to_owned());
    }
}

fn turn(timestamp_ms: f64, delay_ms: Option<f64>) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(10.0),
        source_trace_id: "parent".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "test-model".into(),
        max_tokens: 1,
        raw_messages: vec![ChatMessage::plain("user", format!("at-{timestamp_ms}"))],
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

fn canonical_fixture(
    join_delay_ms: f64,
    child_start_ms: f64,
    nonfinal_child: bool,
    skipped_prefix: bool,
) -> Vec<ReconstructedConversation> {
    let mut parent_turns = if skipped_prefix {
        vec![
            turn(-100.0, None),
            turn(0.0, None),
            turn(10.0 + join_delay_ms, Some(join_delay_ms)),
        ]
    } else {
        vec![
            turn(0.0, None),
            turn(10.0 + join_delay_ms, Some(join_delay_ms)),
        ]
    };
    let declaring = usize::from(skipped_prefix);
    let join = declaring + 1;
    parent_turns[declaring].spawn_branch.push(SpawnBranch {
        branch_id: "parent:spawn:child".into(),
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
        source_order: 0,
    });
    parent_turns[join].join_prerequisite.push(JoinPrerequisite {
        branch_id: "parent:spawn:child".into(),
        child_session_ids: vec!["child".into()],
    });
    if nonfinal_child {
        parent_turns.push(turn(220.0 + join_delay_ms, Some(100.0)));
    }
    let mut child_turns = vec![turn(child_start_ms, None)];
    if nonfinal_child {
        // The recorded child finishes before the recorded parent join; live
        // latency is injected by the dispatcher, not contradictory source times.
        child_turns.push(turn(50.0, Some(40.0)));
    }
    vec![
        ReconstructedConversation {
            session_id: "parent".into(),
            replay_scope_id: "parent".into(),
            parent_conversation_id: None,
            turns: parent_turns,
        },
        ReconstructedConversation {
            session_id: "child".into(),
            replay_scope_id: "parent".into(),
            parent_conversation_id: Some("parent".into()),
            turns: child_turns,
        },
    ]
}

fn source(conversations: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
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

fn run(
    conversations: Vec<ReconstructedConversation>,
    idle_cap_ms: Option<f64>,
    duration_ns: Option<i64>,
    warmup: bool,
    child_terminal: ReplayTerminalStatus,
    child_delay_ns: i64,
) -> (Vec<Seen>, WarmupHandoffCarrier) {
    run_with_overflow(
        conversations,
        idle_cap_ms,
        duration_ns,
        warmup,
        child_terminal,
        child_delay_ns,
        None,
    )
}

fn run_with_overflow(
    conversations: Vec<ReconstructedConversation>,
    idle_cap_ms: Option<f64>,
    duration_ns: Option<i64>,
    warmup: bool,
    child_terminal: ReplayTerminalStatus,
    child_delay_ns: i64,
    overflow_member: Option<&'static str>,
) -> (Vec<Seen>, WarmupHandoffCarrier) {
    let trees = build_tree_specs(&conversations).unwrap();
    let snapshot = CanonicalTraceIndex::build(&conversations)
        .unwrap()
        .snapshot_at("parent", 0.0)
        .unwrap()
        .unwrap();
    let lanes = Arc::new(AgenticLanePlan {
        lanes: vec![snapshot],
        recycle_roots: vec!["parent".into()],
        sampler_draws: 1,
        loop_layout: None,
    });
    let handoff = new_warmup_handoff_carrier();
    let config = AgenticReplayConfig {
        phase: if warmup {
            AgenticPhase::Warmup
        } else {
            AgenticPhase::Profiling
        },
        system_idle_gap_cap_ms: idle_cap_ms,
        burst_phase_starts: false,
        benchmark_id: "canonical-join-deadline".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(trees),
        concurrency: 1,
        lanes,
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: warmup.then_some(4),
        max_tokens_override: warmup.then_some(1),
        warmup_handoff: handoff.clone(),
        root_idle_gap_cap_seconds: None,
    };
    let agentic = Rc::new(AgenticReplayWorkload::new(source(&conversations), config).unwrap());
    let additional = Vec::new();
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SimDispatcher {
        clock: clock.clone(),
        child_terminal,
        child_delay_ns,
        overflow_member,
        seen: RefCell::new(Vec::new()),
        closed: RefCell::new(Vec::new()),
    });
    let seen = dispatcher.clone();
    let phase = PhaseConfig::new(
        if warmup { "warmup" } else { "profiling" },
        if warmup {
            PhaseKind::Warmup
        } else {
            PhaseKind::Profiling
        },
        StopConfig {
            expected_duration_ns: duration_ns,
            expected_num_sessions: duration_ns.is_none().then_some(1),
            ..Default::default()
        },
    )
    .with_grace_period(if duration_ns.is_some() {
        GracePeriod::Disabled
    } else {
        GracePeriod::Infinite
    })
    .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(
        phase,
        agentic as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_additional_observers(additional);
    let clock_for_run = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        if warmup {
            // This fixture checks the warmup workload's quota and handoff,
            // not a warmup-only run (the phase orchestrator requires profiling).
            run_scheduled_workload(
                plan.workload,
                clock_for_run,
                0,
                dispatcher,
                plan.config.stop,
                true,
            )
            .await
            .unwrap();
            return;
        }
        let report = run_scheduled_phases(
            vec![plan],
            clock_for_run,
            dispatcher,
            Rc::new(NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
        if overflow_member.is_some() {
            let stats = &report.phases[0];
            assert_eq!(stats.sent_sessions, 1);
            // No final root turn returned: session accounting stays outstanding,
            // independently of drained requests and native transport-owner cleanup.
            assert_eq!(stats.completed_sessions, 0);
            assert_eq!(stats.cancelled_sessions, 0);
            assert_eq!(stats.in_flight_sessions, 1);
            assert_eq!(stats.in_flight_requests, 0);
            assert_eq!(stats.pending_branch_work, 0);
        }
    });
    assert!(!outcome.deadlocked, "canonical join phase must drain");
    let rows = seen.seen.borrow().clone();
    if overflow_member.is_some() {
        let members = rows
            .iter()
            .map(|row| &row.correlation_id)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            seen.closed.borrow().len(),
            members.len(),
            "every dispatched tree member must release its native transport session"
        );
    }
    (rows, handoff)
}

fn first_parent_joins(rows: &[Seen], join_index: usize) -> Vec<f64> {
    let first_root = &rows
        .iter()
        .find(|r| r.conversation_id == "parent")
        .unwrap()
        .correlation_id;
    assert!(
        uuid::Uuid::parse_str(first_root).is_ok(),
        "runtime identity is a UUID, not a template"
    );
    rows.iter()
        .filter(|r| {
            r.conversation_id == "parent"
                && &r.correlation_id == first_root
                && r.turn_index == join_index
        })
        .map(|r| r.dispatch_ms)
        .collect()
}

#[test]
fn parent_join_waits_for_its_recorded_replay_deadline() {
    let (rows, _) = run(
        canonical_fixture(100.0, 0.0, false, false),
        None,
        None,
        false,
        ReplayTerminalStatus::Completed,
        10_000_000,
    );
    let joins = first_parent_joins(&rows, 1);
    assert_eq!(joins.len(), 1);
    assert!(
        (109.0..120.0).contains(&joins[0]),
        "fast child must not erase deadline: {rows:?}"
    );
}

#[test]
fn parent_join_waits_for_a_slow_child_after_its_deadline() {
    let (rows, _) = run(
        canonical_fixture(100.0, 0.0, false, false),
        None,
        None,
        false,
        ReplayTerminalStatus::Completed,
        210_000_000,
    );
    let joins = first_parent_joins(&rows, 1);
    assert_eq!(joins.len(), 1);
    assert!(
        (209.0..220.0).contains(&joins[0]),
        "elapsed deadline must not bypass live child: {rows:?}"
    );
}

// A child completes only at its authored final turn; generic errors still
// advance its cursor. Explicit context overflow is a different policy and is
// not modeled here.
#[test]
fn nonfinal_child_error_continues_until_authored_final_before_join() {
    for terminal in [
        ReplayTerminalStatus::Canceled,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
    ] {
        let (rows, carrier) = run(
            canonical_fixture(100.0, 0.0, true, false),
            None,
            None,
            true,
            terminal,
            10_000_000,
        );
        let child_first = rows
            .iter()
            .find(|r| r.conversation_id == "child" && r.turn_index == 0)
            .expect("first child request must issue");
        let child_final = rows
            .iter()
            .find(|r| r.conversation_id == "child" && r.turn_index == 1)
            .expect("generic nonfinal child error must not suppress its continuation");
        let parent_join = rows
            .iter()
            .find(|r| r.conversation_id == "parent" && r.turn_index == 1)
            .expect("authored final child return must release parent join");
        assert_eq!(child_first.correlation_id, child_final.correlation_id);
        assert!(
            parent_join.dispatch_ms >= child_final.dispatch_ms + 10.0,
            "{terminal:?} nonfinal return must not release join early: {rows:?}"
        );
        assert_eq!(rows.len(), 4, "quota is exactly four additional requests");
        let guard = carrier.lock().unwrap();
        let handoff = guard.as_ref().expect("typed warmup handoff is published");
        let members = handoff
            .lanes
            .values()
            .flat_map(|tree| &tree.members)
            .collect::<Vec<_>>();
        assert!(
            members.iter().all(|member| member.template_id != "child"),
            "authored-final child has no unplayed turn to resume: {handoff:?}"
        );
        assert!(
            members
                .iter()
                .any(|member| member.template_id == "parent" && member.next_turn_index == 2),
            "quota-deferred parent retains original next cursor: {handoff:?}"
        );
    }
}

#[test]
fn authored_final_child_error_releases_join_without_erasing_deadline() {
    for terminal in [
        ReplayTerminalStatus::Canceled,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
    ] {
        let (rows, _) = run(
            canonical_fixture(100.0, 0.0, false, false),
            None,
            None,
            false,
            terminal,
            10_000_000,
        );
        assert_eq!(
            rows.iter().filter(|r| r.conversation_id == "child").count(),
            1
        );
        let joins = first_parent_joins(&rows, 1);
        assert_eq!(
            joins.len(),
            1,
            "authored-final {terminal:?} child must release join"
        );
        assert!(
            (109.0..120.0).contains(&joins[0]),
            "final error cannot erase replay deadline: {rows:?}"
        );
    }
}

#[test]
fn nonfinal_child_context_overflow_preserves_unplayed_barrier_predecessor() {
    let conversations = canonical_fixture(100.0, 0.0, true, false);
    let intervals = conversations
        .iter()
        .flat_map(|conversation| {
            conversation
                .turns
                .iter()
                .enumerate()
                .map(move |(index, turn)| RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: conversation.session_id.clone(),
                        turn_index: index as i64,
                    },
                    stream_id: conversation.session_id.clone(),
                    start_ms: turn.timestamp_ms,
                    api_time_ms: turn.api_time_ms,
                })
        })
        .collect::<Vec<_>>();
    let predecessors = infer_cross_stream_predecessors(&intervals);
    for turn_index in [1, 2] {
        assert_eq!(
            predecessors[&ReplayTurnKey {
                conversation_id: "parent".into(),
                turn_index,
            }],
            vec![ReplayTurnKey {
                conversation_id: "child".into(),
                turn_index: 1,
            }]
        );
    }
    // Pinned e4bb on_child_stopped satisfies branch join bookkeeping, but
    // issuer.dispatch_join_turn still submits through ReplayIssueGate. Its
    // recorded frontier requires an ACTUAL child1 completion: truncating the
    // child cannot manufacture that completion. The real oracle barrier probe
    // confirms retention until gate cleanup, not a parent wire dispatch.
    for child_delay_ns in [10_000_000, 210_000_000] {
        for overflow in [true, false] {
            let (rows, _) = run_with_overflow(
                conversations.clone(),
                None,
                None,
                false,
                ReplayTerminalStatus::Failed,
                child_delay_ns,
                overflow.then_some("child"),
            );
            let children = rows
                .iter()
                .filter(|row| row.conversation_id == "child")
                .collect::<Vec<_>>();
            let parent = rows
                .iter()
                .filter(|row| row.conversation_id == "parent")
                .collect::<Vec<_>>();
            let child_indices = children
                .iter()
                .map(|row| row.turn_index)
                .collect::<Vec<_>>();
            let parent_indices = parent.iter().map(|row| row.turn_index).collect::<Vec<_>>();
            if overflow {
                assert_eq!(
                    child_indices,
                    [0],
                    "overflow must not issue original child1: {rows:?}"
                );
                assert_eq!(
                    parent_indices,
                    [0],
                    "unplayed child1 must not satisfy the recorded barrier: {rows:?}"
                );
                assert_eq!(rows.len(), 2);
            } else {
                // Matched control: the same generic Failed terminal must
                // continue child1 and permit both original parent continuations.
                assert_eq!(
                    child_indices,
                    [0, 1],
                    "generic failure must continue: {rows:?}"
                );
                assert_eq!(parent_indices, [0, 1, 2]);
                assert_eq!(rows.len(), 5);
                let expected_join_ms =
                    (children[1].dispatch_ms + child_delay_ns as f64 / 1_000_000.0).max(110.0);
                assert!(
                    (expected_join_ms..expected_join_ms + 10.0).contains(&parent[1].dispatch_ms),
                    "actual child1 return and the replay deadline both gate the parent: {rows:?}"
                );
            }
            assert_eq!(children[0].root_id, parent[0].correlation_id);
            assert_ne!(children[0].correlation_id, parent[0].correlation_id);
            assert!(
                parent
                    .iter()
                    .all(|row| row.correlation_id == parent[0].correlation_id)
            );
            assert!(
                children
                    .iter()
                    .all(|row| row.correlation_id == children[0].correlation_id
                        && row.root_id == parent[0].correlation_id)
            );
        }
    }
}

#[test]
fn nonfinal_root_context_overflow_suppresses_return_branch_and_next_turn() {
    let mut conversations = canonical_fixture(100.0, 10.0, false, false);
    let branch = &mut conversations[0].turns[0].spawn_branch[0];
    branch.overlaps_parent_issue = false;
    branch.start_timestamp_ms = Some(10.0);
    let (rows, _) = run_with_overflow(
        conversations,
        None,
        None,
        false,
        ReplayTerminalStatus::Completed,
        10_000_000,
        Some("parent"),
    );
    assert_eq!(
        rows.len(),
        1,
        "overflow must suppress the return-causal child and original parent1: {rows:?}"
    );
    assert_eq!(rows[0].conversation_id, "parent");
    assert_eq!(rows[0].turn_index, 0);
    assert_eq!(rows[0].root_id, rows[0].correlation_id);
}

#[test]
fn parent_join_deadline_under_idle_cap_holds_recorded_residual() {
    let (rows, _) = run(
        canonical_fixture(100.0, 0.0, false, false),
        Some(10_000.0),
        Some(1_500_000_000),
        false,
        ReplayTerminalStatus::Completed,
        10_000_000,
    );
    let mut per_instance = std::collections::BTreeMap::<&str, usize>::new();
    for row in rows
        .iter()
        .filter(|r| r.conversation_id == "parent" && r.turn_index == 1)
    {
        *per_instance.entry(&row.correlation_id).or_default() += 1;
        assert_eq!(row.root_id, row.correlation_id);
    }
    assert!(
        per_instance.len() > 1,
        "drained lane must recycle full canonical tree"
    );
    assert!(
        per_instance.values().all(|count| *count == 1),
        "{per_instance:?}"
    );
    let joins = first_parent_joins(&rows, 1);
    assert_eq!(joins.len(), 1);
    assert!(
        (109.0..120.0).contains(&joins[0]),
        "under-cap deadline changed: {rows:?}"
    );
}

#[test]
fn parent_join_deadline_over_idle_cap_releases_at_the_cap() {
    let (rows, _) = run(
        canonical_fixture(100_000.0, 0.0, false, false),
        Some(1_000.0),
        Some(1_500_000_000),
        false,
        ReplayTerminalStatus::Completed,
        10_000_000,
    );
    let joins = first_parent_joins(&rows, 1);
    assert_eq!(joins.len(), 1);
    assert!(
        (1_005.0..1_200.0).contains(&joins[0]),
        "idle cap must advance parked deadline: {rows:?}"
    );
}

#[test]
fn resumed_parent_join_uses_original_index_and_original_deadline() {
    let (rows, _) = run(
        canonical_fixture(100.0, 0.0, false, true),
        None,
        None,
        false,
        ReplayTerminalStatus::Completed,
        10_000_000,
    );
    assert!(
        !rows
            .iter()
            .any(|r| r.conversation_id == "parent" && r.turn_index == 0)
    );
    let joins = first_parent_joins(&rows, 2);
    assert_eq!(joins.len(), 1);
    assert!(
        (109.0..120.0).contains(&joins[0]),
        "resuming at original1 must not rebase join2: {rows:?}"
    );
}
