// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SimClock end-to-end coverage for canonical AgentX DAG identity stamping.
//!
//! Drives the real canonical [`AgenticReplayWorkload`] instance scheduler over a
//! branched tree (root `t` + child `t::sa:a`) and records the DAG identity fields
//! on every dispatched turn. The canonical scheduler stamps MINTED instance
//! identity — never template ids, never literal UUIDs asserted here:
//!
//! - every issued turn carries `agent_depth` from static lineage (root 0, child
//!   1), `parent_correlation_id` = the parent OCCURRENCE's live session UUID
//!   (absent on the root), and `root_correlation_id = Some(root instance UUID)` —
//!   INCLUDING the root itself, which stamps its own runtime id (the oracle's
//!   `_snapshot_for` root-state rule);
//! - a drained lane recycles its WHOLE tree from the shared roots-only sampler:
//!   the fresh instance mints a fresh root UUID and fresh member UUIDs, and the
//!   base trace's cache-bust marker pass advances (the `InstanceBook` ledger)
//!   when the run's cache-bust target mints per-tree markers; a child never
//!   recycles alone;
//! - every tree turn rides the native tree-owner lease, so the issuer stamps
//!   `TurnAccounting::OwnedRoot` on root wires and `TurnAccounting::DagChild` on
//!   child wires;
//! - canonical agentic datasets are all-tree by construction — every
//!   conversation is a member of a [`TreeSpec`] — so a non-tree conversation at
//!   root defaults has no standing.
//!
//! `warmup_primers_and_profiling_resume_share_one_identity_graph` pins the
//! cross-phase contract: the pure [`aiperf_workloads::agentx::handoff::WarmupHandoff`] DTO
//! carries the lane's root UUID and per-occurrence session UUIDs unchanged, and
//! profiling dispatches resume under those same identities.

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
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::handoff::WarmupHandoffMode;
use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn, SpawnBranch};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    PreparedTurnEndpointResolver, prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, TreeSpec, build_tree_specs};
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

/// One observed dispatch: template id, minted session id, static lineage stamps,
/// original turn position, virtual dispatch instant, accounting arm, and the
/// bound cache-bust marker digest (when the run's target mints one).
#[derive(Clone, Debug)]
struct Seen {
    conversation_id: String,
    correlation_id: String,
    depth: u32,
    parent: Option<String>,
    root: Option<String>,
    turn_index: usize,
    dispatch_ns: i64,
    accounting: TurnAccounting,
    marker: Option<String>,
}

/// Extract the 12-hex cache-bust digest the instance bound into the first user
/// message (`[rid:<hex>]` placement); `None` when the run's target mints no
/// per-tree marker.
fn dispatched_marker_hex(turn: &TurnToSend) -> Option<String> {
    let body = turn.request_body.as_ref()?;
    let wire = body.to_wire().ok()?;
    let json: serde_json::Value = serde_json::from_slice(&wire).ok()?;
    let content = json["messages"][0]["content"].as_str()?;
    let hex = content.strip_prefix("[rid:")?.get(..12)?;
    (hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| hex.to_string())
}

/// Records each dispatched turn's DAG stamp and completes the request after a
/// uniform 10ms sim sleep. With a two-turn root and a one-turn child, the child
/// terminates first and the lane drains at the root's terminal, recycling the
/// whole tree at that instant.
struct RecordingDispatcher {
    clock: Rc<dyn Clock>,
    seen: RefCell<Vec<Seen>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.seen.borrow_mut().push(Seen {
            conversation_id: turn.conversation_id.clone(),
            correlation_id: turn.x_correlation_id.clone(),
            depth: turn.agent_depth,
            parent: turn.parent_correlation_id.clone(),
            root: turn.root_correlation_id.clone(),
            turn_index: turn.turn_index,
            dispatch_ns: start_ns,
            accounting: turn.accounting,
            marker: dispatched_marker_hex(&turn),
        });
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(10_000_000).await;
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: format!("reply-{}", turn.turn_index),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
}

fn turn(timestamp_ms: f64, delay_ms: Option<f64>) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(10.0),
        source_trace_id: "t".into(),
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

/// Push the canonical `t -> br:a -> t::sa:a` branch declaration onto the root's
/// declaring turn: explicit recorded start 50ms, overlap-SPAWN so the child
/// fires at the parent's admitted issue, 50ms after it.
fn declare_branch(root_turn: &mut ReconstructedTurn) {
    root_turn.spawn_branch.push(SpawnBranch {
        branch_id: "br:a".into(),
        source_order: 0,
        child_session_ids: vec!["t::sa:a".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(50.0),
        overlaps_parent_issue: true,
    });
}

/// Two-turn root (turns at 0/100ms, 90ms recorded continuation delay) and a
/// one-turn child at 50ms. Snapshotted at t\\* = 0 the branch is UNBORN, so the
/// child mints its occurrence identity through causal firing at the root's
/// issue; recycles replay the same shape from turn 0.
fn branched_fixture() -> Vec<ReconstructedConversation> {
    let mut root_turns = vec![turn(0.0, None), turn(100.0, Some(90.0))];
    declare_branch(&mut root_turns[0]);
    vec![
        ReconstructedConversation {
            session_id: "t".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: None,
            turns: root_turns,
        },
        ReconstructedConversation {
            session_id: "t::sa:a".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: Some("t".into()),
            turns: vec![turn(50.0, None)],
        },
    ]
}

/// Three-turn root (0/100/200ms) and a two-turn child (50/250ms), snapshotted
/// mid-flight at t\\* = 150: the root is live at original cursor 2 and the child
/// at original cursor 1, so the warmup primer pass re-issues root turn 1 and
/// child turn 0 and profiling resumes the SAME instance at turns 2 and 1.
fn midflight_fixture() -> Vec<ReconstructedConversation> {
    let mut root_turns = vec![
        turn(0.0, None),
        turn(100.0, Some(90.0)),
        turn(200.0, Some(90.0)),
    ];
    declare_branch(&mut root_turns[0]);
    vec![
        ReconstructedConversation {
            session_id: "t".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: None,
            turns: root_turns,
        },
        ReconstructedConversation {
            session_id: "t::sa:a".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: Some("t".into()),
            turns: vec![turn(50.0, None), turn(250.0, Some(190.0))],
        },
    ]
}

/// The resident-dataset conversation source over the compiled canonical source
/// programs (streaming chat, no ignore_eos), like the engine's prepared path.
fn source(
    conversations: &[ReconstructedConversation],
    cache_bust_target: CacheBustTarget,
) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
        true,
        false,
        cache_bust_target,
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
    let resolver: Rc<dyn PreparedTurnEndpointResolver> = Rc::new(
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

/// Canonical static facts plus a one-lane plan: the tree's initial snapshot at
/// `t_star_ms`, recycling the same root from the shared sequential sampler
/// (one initial draw already consumed).
fn plan(
    conversations: &[ReconstructedConversation],
    t_star_ms: f64,
) -> (Rc<Vec<TreeSpec>>, Arc<AgenticLanePlan>) {
    let trees = build_tree_specs(conversations).unwrap();
    let snapshot = CanonicalTraceIndex::build(conversations)
        .unwrap()
        .snapshot_at("t", t_star_ms)
        .unwrap()
        .unwrap();
    (
        Rc::new(trees),
        Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: vec!["t".into()],
            sampler_draws: 1,
            loop_layout: None,
        }),
    )
}

fn config(
    phase: AgenticPhase,
    carrier: WarmupHandoffCarrier,
    trees: Rc<Vec<TreeSpec>>,
    lanes: Arc<AgenticLanePlan>,
    cache_bust_target: CacheBustTarget,
) -> AgenticReplayConfig {
    AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "dag-identity-test".into(),
        cache_bust_target,
        trees,
        concurrency: 1,
        lanes,
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: carrier,
        root_idle_gap_cap_seconds: None,
    }
}

/// Drive one agentic phase to completion on the shared virtual clock, appending
/// to the shared dispatch recording.
fn run_phase(
    clock: &Rc<SimClock>,
    dispatcher: &Rc<RecordingDispatcher>,
    conversations: &[ReconstructedConversation],
    config: AgenticReplayConfig,
    stop: StopConfig,
) {
    let kind = match config.phase {
        AgenticPhase::Warmup => PhaseKind::Warmup,
        AgenticPhase::Profiling => PhaseKind::Profiling,
    };
    let cache_bust_target = config.cache_bust_target;
    let workload: Rc<dyn Workload> = Rc::new(
        AgenticReplayWorkload::new(source(conversations, cache_bust_target), config).unwrap(),
    );
    if kind == PhaseKind::Warmup {
        // A warmup-only scenario is not a benchmark (the orchestrator requires
        // a profiling phase): drive the real warmup-configured workload
        // through the single-workload profiling-lifecycle wrapper
        // (`run_scheduled_workload`). Its infinite grace matches this
        // harness's non-deadline warmup policy, and explicit stop enforcement
        // matches the plan path's default policy.
        let clock_for_run = clock.clone();
        let dispatcher_for_run = dispatcher.clone();
        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            run_scheduled_workload(workload, clock_for_run, 0, dispatcher_for_run, stop, true)
                .await
                .unwrap();
        });
        assert!(!outcome.deadlocked, "agentic phase must drain");
        return;
    }
    let grace = if stop.expected_duration_ns.is_some() {
        GracePeriod::Disabled
    } else {
        GracePeriod::Infinite
    };
    let phase = PhaseConfig::new("profiling", kind, stop)
        .with_grace_period(grace)
        .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(phase, workload, ScheduledAncillaryPolicies::default());
    let clock_for_run = clock.clone();
    let dispatcher_for_run = dispatcher.clone();
    let outcome = drive_sim(clock.clone(), move |_handle| async move {
        run_scheduled_phases(
            vec![plan],
            clock_for_run,
            dispatcher_for_run,
            Rc::new(NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
    });
    assert!(!outcome.deadlocked, "agentic phase must drain");
}

#[test]
fn profiling_stamps_dag_identity_across_first_pass_and_recycle() {
    let conversations = branched_fixture();
    let (trees, lanes) = plan(&conversations, 0.0);
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(RecordingDispatcher {
        clock: clock.clone(),
        seen: RefCell::new(Vec::new()),
    });
    // The run's whole budget; the trailing-instance proof below ties the
    // exclusion to this exact cutoff.
    let deadline_ns = 2_000_000_000;
    run_phase(
        &clock,
        &dispatcher,
        &conversations,
        config(
            AgenticPhase::Profiling,
            new_warmup_handoff_carrier(),
            trees,
            lanes,
            CacheBustTarget::FirstTurnPrefix,
        ),
        StopConfig {
            expected_duration_ns: Some(deadline_ns),
            ..StopConfig::default()
        },
    );
    let seen = dispatcher.seen.borrow();

    // Canonical first-pass + recycle timeline on one lane (uniform 10ms turn
    // latency): the child terminates before the two-turn root, so the lane
    // drains at the root's terminal and recycles the WHOLE tree immediately;
    // the recycled child fires causally at its recorded branch offset.
    //   0ms   t turn 0 (instance A)      — the branch fires at its issue
    //   50ms  t::sa:a turn 0 (A)         — child at its recorded offset
    //   60ms  child A terminal
    //   100ms t turn 1 (A)               — recorded 90ms continuation delay
    //   110ms root A terminal -> drain -> recycle: t turn 0 (instance B)
    //   160ms t::sa:a turn 0 (B); 210ms t turn 1 (B); drain 220ms; ...
    assert!(
        seen.len() >= 12,
        "the lane keeps recycling under the deadline: {seen:?}"
    );
    let prefix: Vec<(&str, usize, i64)> = seen
        .iter()
        .take(6)
        .map(|row| {
            (
                row.conversation_id.as_str(),
                row.turn_index,
                row.dispatch_ns,
            )
        })
        .collect();
    assert_eq!(
        prefix,
        vec![
            ("t", 0, 0),
            ("t::sa:a", 0, 50_000_000),
            ("t", 1, 100_000_000),
            ("t", 0, 110_000_000),
            ("t::sa:a", 0, 160_000_000),
            ("t", 1, 210_000_000),
        ],
        "a drained lane recycles its whole tree immediately, child at its offset"
    );

    // Structural identity: minted UUIDs, static lineage, occurrence-resolved
    // parent/root stamps — never a template id, and no literal UUID asserted.
    for row in seen.iter() {
        assert!(
            uuid::Uuid::parse_str(&row.correlation_id).is_ok(),
            "runtime identity is a minted UUID4, not a template id: {row:?}"
        );
        assert_ne!(row.correlation_id, row.conversation_id);
        let root = row
            .root
            .as_deref()
            .expect("canonical agentic turns always stamp the instance root UUID");
        assert!(uuid::Uuid::parse_str(root).is_ok());
        if row.conversation_id == "t" {
            assert_eq!((row.depth, &row.parent), (0, &None), "{row:?}");
            assert_eq!(
                root,
                row.correlation_id.as_str(),
                "the root stamps its OWN runtime id (oracle _snapshot_for root state)"
            );
            assert_eq!(row.accounting, TurnAccounting::OwnedRoot);
        } else {
            assert_eq!(row.conversation_id, "t::sa:a");
            assert_eq!(row.depth, 1, "{row:?}");
            assert_eq!(
                row.parent.as_deref(),
                Some(root),
                "a child stamps the parent occurrence's live session id"
            );
            assert_eq!(row.accounting, TurnAccounting::DagChild);
            assert!(
                seen.iter()
                    .any(|other| other.conversation_id == "t" && other.correlation_id == root),
                "a child never recycles alone: its instance root is present"
            );
        }
    }

    // Group the dispatch stream into consecutive tree instances by their root
    // UUID (one lane: an instance drains fully before the next mints). The
    // phase deadline can cut the FINAL instance mid-flight — and a cutoff is
    // not a drain. When the trailing instance's root never reached its last
    // recorded turn, PROVE the exclusion is deadline-attributed (its root
    // turn 0 issued inside the budget but the child's recorded +50ms branch
    // offset lands past the cutoff) before scoping the per-instance
    // child/freshness contract to fully-played instances. The per-row
    // identity/marker checks above already cover the truncated root row.
    let mut instances: Vec<&str> = Vec::new();
    for row in seen.iter() {
        let root = row.root.as_deref().unwrap();
        if instances.last().copied() != Some(root) {
            instances.push(root);
        }
    }
    if let Some(root) = instances.last().copied() {
        let root_turns: Vec<&Seen> = seen
            .iter()
            .filter(|row| row.root.as_deref() == Some(root) && row.conversation_id == "t")
            .collect();
        if !root_turns.iter().any(|row| row.turn_index == 1) {
            let issued_ns = root_turns
                .iter()
                .find(|row| row.turn_index == 0)
                .map(|row| row.dispatch_ns)
                .expect("a truncated instance still issued its root turn");
            assert!(
                (0..deadline_ns).contains(&issued_ns),
                "trailing root must have issued inside the phase budget"
            );
            assert!(
                issued_ns + 50_000_000 > deadline_ns,
                "trailing instance excluded only when its child offset crosses the cutoff: \
                 root issued at {issued_ns}ns, child due at +50ms, deadline {deadline_ns}ns"
            );
            instances.pop();
        }
    }
    assert!(
        instances.len() >= 4,
        "recycles continue to the deadline: {instances:?}"
    );
    let child_id_of = |root: &str| {
        seen.iter()
            .find(|row| row.conversation_id == "t::sa:a" && row.root.as_deref() == Some(root))
            .map(|row| row.correlation_id.as_str())
            .expect("every instance plays its child")
    };
    let marker_of = |root: &str| {
        seen.iter()
            .find(|row| row.root.as_deref() == Some(root))
            .and_then(|row| row.marker.as_deref())
            .expect("FirstTurnPrefix binds a marker digest per instance")
    };
    for window in instances.windows(2) {
        assert_ne!(
            window[0], window[1],
            "a recycled tree mints a FRESH root UUID"
        );
        assert_ne!(
            child_id_of(window[0]),
            child_id_of(window[1]),
            "a recycled tree mints FRESH member UUIDs"
        );
        assert_ne!(
            marker_of(window[0]),
            marker_of(window[1]),
            "the shared cache-bust ledger advances the base trace's pass per fresh instance"
        );
    }
    // One minted marker digest per instance, shared by every member session.
    for row in seen.iter() {
        let root = row.root.as_deref().unwrap();
        let marker = row
            .marker
            .as_deref()
            .expect("marker bound before body build");
        assert_eq!(marker.len(), 12);
        assert_eq!(
            row.marker.as_deref(),
            Some(marker_of(root)),
            "one minted marker digest per tree instance, shared by all members"
        );
    }
    assert!(
        seen.iter().all(|row| row.dispatch_ns < 2_000_000_000),
        "every dispatch must precede the configured profiling deadline"
    );
}

#[test]
fn warmup_primers_and_profiling_resume_share_one_identity_graph() {
    let conversations = midflight_fixture();
    let (trees, lanes) = plan(&conversations, 150.0);
    let carrier = new_warmup_handoff_carrier();
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(RecordingDispatcher {
        clock: clock.clone(),
        seen: RefCell::new(Vec::new()),
    });
    // WARMUP: baseline snapshot primers only (no pressure). Leads against
    // t\* = 150: the child primer (turn 0 at ts 50, lead 100) fires at 0ms and
    // the root primer (turn 1 at ts 100, lead 50) fires at 50ms under global
    // spread alignment.
    run_phase(
        &clock,
        &dispatcher,
        &conversations,
        config(
            AgenticPhase::Warmup,
            carrier.clone(),
            trees.clone(),
            lanes.clone(),
            CacheBustTarget::None,
        ),
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
    );
    let (root_uuid, child_uuid) = {
        let seen = dispatcher.seen.borrow();
        assert_eq!(
            seen.len(),
            2,
            "baseline warmup issues exactly the mid-flight primers: {seen:?}"
        );
        let child_primer = &seen[0];
        let root_primer = &seen[1];
        assert_eq!(
            (
                child_primer.conversation_id.as_str(),
                child_primer.turn_index,
                child_primer.dispatch_ns
            ),
            ("t::sa:a", 0, 0)
        );
        assert_eq!(
            (
                root_primer.conversation_id.as_str(),
                root_primer.turn_index,
                root_primer.dispatch_ns
            ),
            ("t", 1, 50_000_000)
        );
        let root_uuid = root_primer.correlation_id.clone();
        let child_uuid = child_primer.correlation_id.clone();
        assert_eq!(root_primer.depth, 0);
        assert!(root_primer.parent.is_none());
        assert_eq!(root_primer.root.as_deref(), Some(root_uuid.as_str()));
        assert_eq!(child_primer.depth, 1);
        assert_eq!(
            child_primer.parent.as_deref(),
            Some(root_uuid.as_str()),
            "warmup primers ride the SAME identity graph as profiling turns"
        );
        assert_eq!(child_primer.root.as_deref(), Some(root_uuid.as_str()));
        (root_uuid, child_uuid)
    };
    // The pure handoff DTO carries the lane's identity graph unchanged: same
    // root UUID, same per-occurrence session UUIDs, unadvanced cursors.
    let handoff = carrier
        .lock()
        .unwrap()
        .clone()
        .expect("warmup publishes the typed handoff");
    assert_eq!(handoff.mode, WarmupHandoffMode::BaselinePrimers);
    assert_eq!(handoff.recycle_draws, 0);
    let tree = &handoff.lanes[&0];
    assert_eq!(tree.root_template, "t");
    assert_eq!(
        tree.root_uuid, root_uuid,
        "the DTO carries the live root UUID"
    );
    assert_eq!(tree.origin_ms, 150.0);
    assert_eq!(tree.marker_hex, None);
    assert_eq!(tree.members.len(), 2);
    let root_member = &tree.members[0];
    assert_eq!(root_member.template_id, "t");
    assert_eq!(root_member.occurrence, 0);
    assert_eq!(root_member.session_uuid, root_uuid);
    assert_eq!(
        root_member.next_turn_index, 2,
        "primers never advance the cursor"
    );
    assert!(!root_member.waiting_on_children);
    let child_member = &tree.members[1];
    assert_eq!(child_member.template_id, "t::sa:a");
    assert_eq!(child_member.occurrence, 1);
    assert_eq!(
        child_member.session_uuid, child_uuid,
        "the per-occurrence session UUID crosses the boundary unchanged"
    );
    assert_eq!(child_member.next_turn_index, 1);
    assert!(child_member.join_memberships.is_empty());
    assert_eq!(
        tree.completed_prefixes,
        BTreeMap::from([("t".to_string(), 2_usize), ("t::sa:a".to_string(), 1)])
    );
    // PROFILING resumes the same instance: the frontier plays under the SAME
    // root/member UUIDs the warmup primers used (resumed root turn 2 anchors
    // the phase; the resumed child turn 1 keeps its recorded 50ms lead).
    run_phase(
        &clock,
        &dispatcher,
        &conversations,
        config(
            AgenticPhase::Profiling,
            carrier.clone(),
            trees,
            lanes,
            CacheBustTarget::None,
        ),
        StopConfig {
            expected_duration_ns: Some(400_000_000),
            ..StopConfig::default()
        },
    );
    let seen = dispatcher.seen.borrow();
    let resumed_root = &seen[2];
    assert_eq!(
        (
            resumed_root.conversation_id.as_str(),
            resumed_root.turn_index
        ),
        ("t", 2)
    );
    assert_eq!(
        resumed_root.correlation_id, root_uuid,
        "profiling resumes under the warmup instance's root UUID"
    );
    assert_eq!(resumed_root.depth, 0);
    assert!(resumed_root.parent.is_none());
    assert_eq!(resumed_root.root.as_deref(), Some(root_uuid.as_str()));
    let resumed_child = &seen[3];
    assert_eq!(
        (
            resumed_child.conversation_id.as_str(),
            resumed_child.turn_index
        ),
        ("t::sa:a", 1)
    );
    assert_eq!(
        resumed_child.correlation_id, child_uuid,
        "profiling resumes the child under its warmup session UUID"
    );
    assert_eq!(resumed_child.parent.as_deref(), Some(root_uuid.as_str()));
    assert_eq!(resumed_child.root.as_deref(), Some(root_uuid.as_str()));
    assert_eq!(
        resumed_child.dispatch_ns - resumed_root.dispatch_ns,
        50_000_000,
        "resumed members keep their origin-anchored offsets against the phase anchor"
    );
    // Once the resumed frontier drains (root terminal at +10ms, child at
    // +60ms), the lane still recycles a FRESH tree from turn 0 under a newly
    // minted root UUID.
    let recycled_root = &seen[4];
    assert_eq!(
        (
            recycled_root.conversation_id.as_str(),
            recycled_root.turn_index
        ),
        ("t", 0)
    );
    assert_ne!(
        recycled_root.correlation_id, root_uuid,
        "profiling recycle mints a fresh root UUID"
    );
    assert_eq!(
        recycled_root.root.as_deref(),
        Some(recycled_root.correlation_id.as_str())
    );
}
