// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Finite-grace drain when a late parent cannot recreate a fan-in prerequisite.

use std::cell::RefCell;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::{SimClock, drive_sim};
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use aiperf_core::model::exchange::measure::{ModelResponseMetadata, TurnDispatchOutcome};
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::phase_decision::agentic_replay::{
    AgenticPhase, AgenticReplayConfig, AgenticReplayWorkload, new_warmup_handoff_carrier,
};
use aiperf_workloads::scheduled_phase::runtime::{ScheduledPhasePlan, run_scheduled_phases};
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{GracePeriod, PhaseConfig, PhaseKind, PhaseStats, StopConfig};
use async_trait::async_trait;

const MS: i64 = 1_000_000;

fn conversation(id: &str, parent: Option<&str>, timestamps: &[f64]) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: parent.map(str::to_string),
        turns: timestamps
            .iter()
            .enumerate()
            .map(|(index, timestamp)| ReconstructedTurn {
                timestamp_ms: Some(*timestamp),
                delay_ms: (index > 0).then_some(10.0),
                api_time_ms: Some(0.0),
                source_trace_id: "trace".into(),
                source_outer_idx: 0,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "test-model".into(),
                max_tokens: 4,
                raw_messages: vec![ChatMessage::plain("user", format!("{id} q{index}"))],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }
}

fn spawn(
    turn: &mut ReconstructedTurn,
    branch_id: &str,
    child: &str,
    start_ms: f64,
    overlaps_parent_issue: bool,
) {
    turn.spawn_branch.push(SpawnBranch {
        branch_id: branch_id.into(),
        source_order: 0,
        child_session_ids: vec![child.into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(start_ms),
        overlaps_parent_issue,
    });
}

fn join_on(turn: &mut ReconstructedTurn, branch_id: &str, child: &str) {
    turn.join_prerequisite.push(JoinPrerequisite {
        branch_id: branch_id.into(),
        child_session_ids: vec![child.into()],
    });
}

struct RecordingDispatcher {
    clock: Rc<dyn Clock>,
    calls: RefCell<Vec<(String, usize)>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.calls
            .borrow_mut()
            .push((turn.conversation_id.clone(), turn.turn_index));
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(20 * MS).await;
        let end_ns = self.clock.now_ns();
        on_first_token(end_ns);
        observer.on_token(turn.uuid, end_ns);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            chat_capture: None,
            start_ns,
            end_ns,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: "ok".into(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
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

#[derive(Default)]
struct CaptureObserver(RefCell<Vec<PhaseStats>>);

impl aiperf_workloads::timing::PhaseObserver for CaptureObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {}
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}
    fn on_phase_complete(
        &self,
        stats: PhaseStats,
        _: Option<aiperf_workloads::timing::PhaseBranchStats>,
    ) {
        self.0.borrow_mut().push(stats);
    }
}

#[test]
fn finite_grace_drains_unreachable_fan_in_without_late_parent_branch_events() {
    let mut root = conversation("root", None, &[0.0, 150.0]);
    // The early prerequisite is admitted before the cutoff. The late one's
    // spawn point is the same parent's post-cutoff return and must stay closed.
    spawn(&mut root.turns[0], "early", "early", 0.0, true);
    spawn(&mut root.turns[0], "late", "late", 100.0, false);
    root.turns[0].spawn_branch[1].source_order = 1;
    join_on(&mut root.turns[1], "early", "early");
    join_on(&mut root.turns[1], "late", "late");
    let conversations = vec![
        root,
        conversation("early", Some("root"), &[0.0]),
        conversation("late", Some("root"), &[100.0]),
    ];
    let index = CanonicalTraceIndex::build(&conversations).unwrap();
    let workload = Rc::new(
        AgenticReplayWorkload::new(
            source(&conversations),
            AgenticReplayConfig {
                phase: AgenticPhase::Profiling,
                system_idle_gap_cap_ms: None,
                burst_phase_starts: false,
                benchmark_id: "late-parent-cutoff".into(),
                cache_bust_target: CacheBustTarget::None,
                trees: Rc::new(build_tree_specs(&conversations).unwrap()),
                concurrency: 1,
                lanes: std::sync::Arc::new(AgenticLanePlan {
                    lanes: vec![index.snapshot_at("root", 0.0).unwrap().unwrap()],
                    recycle_roots: Vec::new(),
                    sampler_draws: 1,
                    loop_layout: None,
                }),
                cache_warmup_duration_s: None,
                warmup_requests_per_lane: None,
                max_tokens_override: None,
                warmup_handoff: new_warmup_handoff_carrier(),
                root_idle_gap_cap_seconds: None,
            },
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(RecordingDispatcher {
        clock: clock.clone(),
        calls: RefCell::new(Vec::new()),
    });
    let observer = Rc::new(CaptureObserver::default());
    let plan = ScheduledPhasePlan::new(
        PhaseConfig::new(
            "profiling",
            PhaseKind::Profiling,
            StopConfig {
                expected_duration_ns: Some(5 * MS),
                ..StopConfig::default()
            },
        )
        .with_grace_period(GracePeriod::Finite(50 * MS))
        .with_runtime_intervals(MS, MS),
        workload.clone() as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_enforce_stop(false);
    let run_clock = clock.clone();
    let run_dispatcher = dispatcher.clone();
    let run_observer = observer.clone();
    let outcome = drive_sim(clock.clone(), move |_| async move {
        run_scheduled_phases(
            vec![plan],
            run_clock,
            run_dispatcher,
            run_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
    });
    assert!(
        !outcome.deadlocked,
        "finite grace must drain the retained tree"
    );
    assert_eq!(clock.now_ns(), 20 * MS, "the phase ends at the last return");
    assert_eq!(
        dispatcher.calls.borrow().as_slice(),
        &[("root".into(), 0), ("early".into(), 0)],
        "neither the late child nor the unreachable parent join may dispatch"
    );
    let stats = workload.branch_stats_snapshot().unwrap();
    assert_eq!(
        (
            stats.children_spawned,
            stats.children_completed,
            stats.children_errored,
            stats.children_truncated,
            stats.children_delayed,
        ),
        (1, 1, 0, 0, 0),
        "only the pre-cutoff child contributes branch events"
    );
    assert_eq!(
        (
            stats.parents_suspended,
            stats.parents_resumed,
            stats.joins_suppressed,
        ),
        (0, 0, 0),
        "the stopped parent must not recreate its fan-in gate"
    );
    let phases = observer.0.borrow();
    assert_eq!(phases.len(), 1);
    assert!(!phases[0].grace_period_timeout_triggered);
}
