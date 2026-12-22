// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SimClock coverage for AgentX profiling phase-start anchors.
//!
//! Drives the real canonical `AgenticReplayWorkload` with two trace trees.
//! Spread uses the earliest dispatchable offset globally; burst anchors each
//! tree independently while retaining its internal offsets and original cursors.

use std::cell::RefCell;
use std::collections::BTreeMap;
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
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn, SpawnBranch};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{
    AgenticLanePlan, build_tree_specs, validate_agentic_plan,
};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    GracePeriod, PhaseBranchStats, PhaseConfig, PhaseKind, PhaseObserver, PhaseStats, StopConfig,
};
use async_trait::async_trait;
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

struct NoopPhaseObserver;

impl PhaseObserver for NoopPhaseObserver {
    fn on_phase_start(&self, _config: &PhaseConfig, _stats: PhaseStats) {}

    fn on_progress(&self, _stats: PhaseStats) {}

    fn on_sending_complete(&self, _stats: PhaseStats) {}

    fn on_phase_complete(&self, _stats: PhaseStats, _branch: Option<PhaseBranchStats>) {}
}

struct RecordingDispatcher {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    seen: RefCell<Vec<(String, i64)>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        assert_eq!(
            turn.turn_index,
            usize::from(turn.conversation_id.ends_with("-root"))
        );
        let start_ns = self.clock.now_ns();
        self.seen
            .borrow_mut()
            .push((turn.conversation_id.clone(), start_ns - self.origin_ns));
        observer.on_admit(turn.uuid, start_ns - self.origin_ns, 0);
        // The phase deadline arrives before this synthetic request can complete,
        // preventing recycle from obscuring the initial anchor timestamps.
        self.clock.clone().sleep(10_000_000_000).await;
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

fn canonical_fixture() -> Vec<ReconstructedConversation> {
    let mut conversations = Vec::new();
    for (root, child, root_ms, child_ms) in [
        ("a-root", "a-child", 300.0, 800.0),
        ("b-root", "b-child", 500.0, 900.0),
    ] {
        let make_turn = |timestamp_ms| ReconstructedTurn {
            timestamp_ms: Some(timestamp_ms),
            delay_ms: None,
            // Recorded intervals overlap just as the injected 10s requests do,
            // so this anchor witness has no unrelated cross-stream barrier.
            api_time_ms: Some(10_000.0),
            source_trace_id: root.into(),
            source_outer_idx: 0,
            source_inner_idx: None,
            source_kind: "weka_main".into(),
            model: "test-model".into(),
            max_tokens: 1,
            raw_messages: vec![ChatMessage::plain("user", "anchor fixture")],
            reset_context: false,
            theoretical_prefix_cache_hit_blocks: 0,
            theoretical_prefix_cache_total_blocks: 0,
            input_kind: None,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        };
        // Keep the pre-snapshot declaration in the FULL source. At t*=250
        // both branches have genuinely started, while the next root requests
        // retain original index 1 and their original 300/500ms timestamps.
        let mut declaration = make_turn(200.0);
        declaration.api_time_ms = Some(10.0);
        declaration.spawn_branch.push(SpawnBranch {
            branch_id: format!("{root}:child"),
            source_order: 0,
            child_session_ids: vec![child.into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(205.0),
            overlaps_parent_issue: true,
        });
        let mut root_turn = make_turn(root_ms);
        root_turn.source_outer_idx = 1;
        conversations.push(ReconstructedConversation {
            session_id: root.into(),
            replay_scope_id: root.into(),
            parent_conversation_id: None,
            turns: vec![declaration, root_turn],
        });
        conversations.push(ReconstructedConversation {
            session_id: child.into(),
            replay_scope_id: root.into(),
            parent_conversation_id: Some(root.into()),
            turns: vec![make_turn(child_ms)],
        });
    }
    conversations
}

fn source(
    conversations: &[ReconstructedConversation],
    trees: &[aiperf_workloads::scheduling::agentic_tree::TreeSpec],
    lanes: &AgenticLanePlan,
) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
        true,
        false,
        CacheBustTarget::None,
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

fn run_profile(burst_phase_starts: bool) -> BTreeMap<String, i64> {
    let conversations = canonical_fixture();
    let trees = Rc::new(build_tree_specs(&conversations).unwrap());
    let index = CanonicalTraceIndex::build(&conversations).unwrap();
    let lanes = Arc::new(AgenticLanePlan {
        lanes: ["a-root", "b-root"]
            .into_iter()
            .map(|root| {
                let snapshot = index.snapshot_at(root, 250.0).unwrap().unwrap();
                assert_eq!(snapshot.members.len(), 2);
                assert_eq!(snapshot.members[0].next_turn_index, 1);
                assert_eq!(snapshot.members[1].next_turn_index, 0);
                assert_eq!(snapshot.completed_prefixes[root], 1);
                snapshot
            })
            .collect(),
        recycle_roots: vec!["a-root".into(), "b-root".into()],
        sampler_draws: 2,
        loop_layout: None,
    });
    let source = source(&conversations, &trees, &lanes);
    let workload: Rc<dyn Workload> = Rc::new(
        AgenticReplayWorkload::new(
            source,
            AgenticReplayConfig {
                phase: AgenticPhase::Profiling,
                system_idle_gap_cap_ms: None,
                burst_phase_starts,
                benchmark_id: "anchor-test".into(),
                cache_bust_target: CacheBustTarget::None,
                trees,
                concurrency: 2,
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
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(RecordingDispatcher {
        clock: clock.clone(),
        origin_ns: clock.now_ns(),
        seen: RefCell::new(Vec::new()),
    });
    let seen = dispatcher.clone();
    let phase = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        StopConfig {
            expected_duration_ns: Some(620_000_000),
            ..StopConfig::default()
        },
    )
    .with_grace_period(GracePeriod::Disabled)
    .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(phase, workload, ScheduledAncillaryPolicies::default())
        .with_enforce_stop(false);
    let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
    let outcome = drive_sim(clock.clone(), move |_handle| async move {
        run_scheduled_phases(
            vec![plan],
            clock,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
    });
    assert!(!outcome.deadlocked, "profiling phase must drain");
    let rows = seen.seen.borrow();
    assert_eq!(rows.len(), 4, "one dispatch per canonical live member");
    rows.iter().cloned().collect()
}

#[test]
fn profiling_spread_anchors_across_two_trees() {
    assert_eq!(
        run_profile(false),
        BTreeMap::from([
            ("a-root".into(), 0),
            ("a-child".into(), 500_000_000),
            ("b-root".into(), 200_000_000),
            ("b-child".into(), 600_000_000),
        ]),
    );
}

#[test]
fn profiling_burst_anchors_each_tree_independently() {
    assert_eq!(
        run_profile(true),
        BTreeMap::from([
            ("a-root".into(), 0),
            ("a-child".into(), 500_000_000),
            ("b-root".into(), 0),
            ("b-child".into(), 400_000_000),
        ]),
    );
}
