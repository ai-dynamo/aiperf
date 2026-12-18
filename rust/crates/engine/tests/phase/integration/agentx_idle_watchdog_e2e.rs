// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic SimClock coverage of the production canonical AgentX workload:
//! per-root and system idle watchdogs, natural drain, and instance-bound markers
//! through continuations, consuming joins, replacement windows and media arrays.

use std::cell::{Cell, RefCell};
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
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::model::ConversationContextMode;
use aiperf_workloads::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, SessionTextValue, TextEdge,
    session_value_key,
};
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{
    AgenticLanePlan, build_tree_specs, validate_agentic_plan,
};
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRuntime, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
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

/// Actual native request bytes and identity observed at dispatch, not a mock body.
#[derive(Clone, Debug)]
struct Seen {
    conversation_id: String,
    turn_index: usize,
    dispatch_ms: f64,
    completion_ms: Option<f64>,
    correlation_id: String,
    root_id: String,
    request_body: serde_json::Value,
}

struct SimDispatcher {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    ttft_ns: i64,
    seen: RefCell<Vec<Seen>>,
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
        let seen_index = self.seen.borrow().len();
        self.seen.borrow_mut().push(Seen {
            conversation_id: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            dispatch_ms: (start_ns - self.origin_ns) as f64 / 1_000_000.0,
            completion_ms: None,
            correlation_id: turn.x_correlation_id.clone(),
            root_id: turn
                .root_correlation_id
                .clone()
                .expect("canonical tree identity"),
            request_body: serde_json::from_slice(
                &turn.request_body.as_ref().unwrap().to_wire().unwrap(),
            )
            .unwrap(),
        });
        observer.on_admit(turn.uuid, start_ns - self.origin_ns, 0);
        self.clock.clone().sleep(self.ttft_ns).await;
        on_first_token(self.ttft_ns);
        observer.on_token(turn.uuid, self.clock.now_ns() - self.origin_ns);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        self.seen.borrow_mut()[seen_index].completion_ms =
            Some((self.clock.now_ns() - self.origin_ns) as f64 / 1_000_000.0);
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
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

fn turn(text: &str, timestamp_ms: f64, delay_ms: Option<f64>) -> ReconstructedTurn {
    ReconstructedTurn {
        raw_messages: vec![ChatMessage::plain("user", text)],
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(10.0),
        source_trace_id: "idle-watchdog-fixture".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "test-model".into(),
        max_tokens: 1,
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 0,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

fn conversation(id: &str, mut turns: Vec<ReconstructedTurn>) -> ReconstructedConversation {
    for (index, turn) in turns.iter_mut().enumerate() {
        turn.source_trace_id = id.into();
        turn.source_outer_idx = i64::try_from(index).unwrap();
    }
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: id.into(),
        parent_conversation_id: None,
        turns,
    }
}

fn three_turn_fixture() -> Vec<ReconstructedConversation> {
    vec![conversation(
        "root",
        vec![
            turn("opening user", 0.0, None),
            turn("second user", 10.0, Some(0.0)),
            turn("third user", 20.0, Some(0.0)),
        ],
    )]
}

/// Full original two-turn streams: the idle recorded gap is 100s, busy is 50ms.
fn idle_fixture() -> Vec<ReconstructedConversation> {
    [("idle", 100_000.0), ("busy", 50.0)]
        .into_iter()
        .map(|(id, gap)| {
            conversation(
                id,
                vec![
                    turn(&format!("{id} q0 alpha beta gamma"), 0.0, None),
                    turn(&format!("{id} q1 alpha beta gamma"), 10.0 + gap, Some(gap)),
                ],
            )
        })
        .collect()
}

fn native_source(dataset: Dataset) -> Box<dyn ConversationSource> {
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
            4,
            resolver,
        )
        .unwrap(),
    )
}

fn profiling_config(conversations: &[ReconstructedConversation]) -> AgenticReplayConfig {
    let trees = build_tree_specs(conversations).unwrap();
    let index = CanonicalTraceIndex::build(conversations).unwrap();
    let roots: Vec<_> = trees.iter().map(|tree| tree.root.clone()).collect();
    let lanes = roots
        .iter()
        .map(|root| {
            index
                .snapshot_at(root, 0.0)
                .unwrap()
                .expect("live canonical lane at explicit origin")
        })
        .collect::<Vec<_>>();
    let concurrency = lanes.len();
    AgenticReplayConfig {
        phase: AgenticPhase::Profiling,
        system_idle_gap_cap_ms: Some(1_000.0),
        burst_phase_starts: false,
        benchmark_id: "system-idle-test".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(trees),
        concurrency,
        lanes: Arc::new(AgenticLanePlan {
            lanes,
            recycle_roots: roots,
            sampler_draws: concurrency as u64,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: None,
    }
}

#[derive(Default)]
struct PhaseEndSidecar {
    end_ns: Cell<Option<i64>>,
}

impl ScheduledPhaseSidecar for PhaseEndSidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }
    fn on_phase_end(&self, timestamp_ns: i64) {
        self.end_ns.set(Some(timestamp_ns));
    }
    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Default)]
struct SendingCompleteObserver {
    sent_end_ns: Cell<Option<i64>>,
}

impl PhaseObserver for SendingCompleteObserver {
    fn on_phase_start(&self, _config: &PhaseConfig, _stats: PhaseStats) {}
    fn on_progress(&self, _stats: PhaseStats) {}
    fn on_sending_complete(&self, stats: PhaseStats) {
        self.sent_end_ns.set(stats.sent_end_ns);
    }
    fn on_phase_complete(&self, _stats: PhaseStats, _branch: Option<PhaseBranchStats>) {}
}

/// A scheduler task is not an arriving request and must not defeat system idle.
struct ControlPlaneActiveWorkload {
    inner: Rc<AgenticReplayWorkload>,
}

#[async_trait(?Send)]
impl Workload for ControlPlaneActiveWorkload {
    fn name(&self) -> &'static str {
        "system_idle_control_plane_test"
    }
    fn has_credit_timestamps(&self) -> bool {
        self.inner.has_credit_timestamps()
    }
    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        let control_clock = runtime.clock();
        runtime.scheduler().schedule_at_ns(
            runtime.now_ns(),
            Box::pin(async move {
                control_clock.sleep(10_000_000_000).await;
            }),
        );
        self.inner.execute(runtime).await
    }
}

struct ProfileResult {
    rows: Vec<Seen>,
    end_ms: f64,
    stop_ms: Option<f64>,
}

fn run_profile(
    conversations: &[ReconstructedConversation],
    config: AgenticReplayConfig,
    dataset: Option<Dataset>,
    stop: StopConfig,
    grace: GracePeriod,
    control_plane: bool,
) -> ProfileResult {
    let dataset = dataset.unwrap_or_else(|| {
        aiperf_workloads::agentx::source_programs::compile_dataset(
            conversations,
            true,
            false,
            config.cache_bust_target,
            aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap()
    });
    validate_agentic_plan(&dataset, &config.trees, &config.lanes).unwrap();
    let agentic = Rc::new(AgenticReplayWorkload::new(native_source(dataset), config).unwrap());
    let additional = Vec::new();
    let workload: Rc<dyn Workload> = if control_plane {
        Rc::new(ControlPlaneActiveWorkload { inner: agentic })
    } else {
        agentic
    };
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SimDispatcher {
        clock: clock.clone(),
        origin_ns: clock.now_ns(),
        ttft_ns: 10_000_000,
        seen: RefCell::new(Vec::new()),
    });
    let seen = dispatcher.clone();
    let phase = PhaseConfig::new("profiling", PhaseKind::Profiling, stop)
        .with_grace_period(grace)
        .with_runtime_intervals(1_000_000, 1_000_000);
    let phase_end = Rc::new(PhaseEndSidecar::default());
    let observed_stop = Rc::new(SendingCompleteObserver::default());
    let phase_observer = observed_stop.clone();
    let plan = ScheduledPhasePlan::new(phase, workload, ScheduledAncillaryPolicies::default())
        .with_enforce_stop(false)
        .with_additional_observers(additional)
        .with_sidecars(vec![phase_end.clone()]);
    let clock_for_run = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        run_scheduled_phases(
            vec![plan],
            clock_for_run,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
    });
    assert!(!result.deadlocked, "production AgentX phase must drain");
    let rows = seen.seen.borrow().clone();
    ProfileResult {
        rows,
        end_ms: (phase_end.end_ns.get().unwrap() - seen.origin_ns) as f64 / 1_000_000.0,
        stop_ms: observed_stop
            .sent_end_ns
            .get()
            .map(|ns| (ns - seen.origin_ns) as f64 / 1_000_000.0),
    }
}

fn marker_profiling_rows(
    conversations: &[ReconstructedConversation],
    target: CacheBustTarget,
    request_limit: u64,
    dataset: Option<Dataset>,
) -> Vec<Seen> {
    let mut config = profiling_config(conversations);
    config.system_idle_gap_cap_ms = None;
    config.cache_bust_target = target;
    let result = run_profile(
        conversations,
        config,
        dataset,
        StopConfig {
            total_expected_requests: Some(request_limit),
            ..Default::default()
        },
        GracePeriod::Disabled,
        false,
    );
    assert_eq!(result.rows.len() as u64, request_limit);
    result.rows
}

fn role_content(row: &Seen, role: &str) -> serde_json::Value {
    row.request_body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == role)
        .unwrap()["content"]
        .clone()
}

fn content_text(content: &serde_json::Value) -> String {
    if let Some(text) = content.as_str() {
        return text.to_string();
    }
    content
        .as_array()
        .unwrap()
        .iter()
        .filter(|part| part["type"] == "text")
        .map(|part| part["text"].as_str().unwrap())
        .collect::<Vec<_>>()
        .join("")
}

fn marker_in(row: &Seen, role: &str) -> String {
    let text = content_text(&role_content(row, role));
    let start = text.find("[rid:").expect("dispatch must carry a marker");
    let end = start + text[start..].find(']').unwrap() + 1;
    text[start..end].to_string()
}

/// Markers are minted per realized tree, including its initial play, not baked
/// into source data. Every original-index continuation keeps that scalar.
#[test]
fn recycled_multiturn_dispatch_keeps_its_fresh_marker_on_every_turn() {
    for target in [
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
        CacheBustTarget::None,
    ] {
        let conversations = three_turn_fixture();
        let rows = marker_profiling_rows(&conversations, target, 9, None);
        let mut markers = std::collections::BTreeSet::new();
        let mut correlations = std::collections::BTreeSet::new();
        let mut roots = std::collections::BTreeSet::new();
        for turns in rows.as_chunks::<3>().0 {
            assert!(correlations.insert(turns[0].correlation_id.clone()));
            assert!(roots.insert(turns[0].root_id.clone()));
            let first_content = content_text(&role_content(&turns[0], "user"));
            if target != CacheBustTarget::None {
                assert!(
                    markers.insert(marker_in(&turns[0], "user")),
                    "fresh instance marker: {target:?}"
                );
                if matches!(
                    target,
                    CacheBustTarget::FirstTurnSuffix | CacheBustTarget::SystemSuffix
                ) {
                    assert!(first_content.starts_with("opening user\n\n[rid:"));
                } else {
                    assert!(first_content.ends_with("]\n\nopening user"));
                }
            } else {
                assert_eq!(first_content, "opening user");
            }
            for (index, row) in turns.iter().enumerate() {
                assert_eq!(row.turn_index, index);
                assert_eq!(row.correlation_id, turns[0].correlation_id);
                assert_eq!(row.root_id, turns[0].root_id);
                assert_eq!(content_text(&role_content(row, "user")), first_content);
                assert_eq!(
                    row.request_body.to_string().matches("[rid:").count(),
                    usize::from(target != CacheBustTarget::None)
                );
            }
        }
        assert_eq!(
            conversations[0].turns[0].raw_messages[0].content.as_ref(),
            "opening user"
        );
    }
}

/// The recycled join releases only on its own child's actual completion. Both
/// child and root use the instance's shared marker, with fresh UUIDs each play.
#[test]
fn recycled_released_join_dispatch_keeps_marker_on_every_turn() {
    let mut conversations = vec![
        conversation(
            "root",
            vec![
                turn("opening user", 0.0, None),
                turn("joined user", 60.0, Some(0.0)),
                turn("after join user", 70.0, Some(0.0)),
            ],
        ),
        conversation("child", vec![turn("child user", 50.0, None)]),
    ];
    conversations[0].turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "root:child".into(),
        source_order: 0,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(50.0),
        overlaps_parent_issue: false,
    });
    conversations[0].turns[1]
        .join_prerequisite
        .push(JoinPrerequisite {
            branch_id: "root:child".into(),
            child_session_ids: vec!["child".into()],
        });
    conversations[1].parent_conversation_id = Some("root".into());
    conversations[1].replay_scope_id = "root".into();
    let rows = marker_profiling_rows(&conversations, CacheBustTarget::FirstTurnPrefix, 8, None);
    let roots: Vec<_> = rows
        .iter()
        .filter(|row| row.conversation_id == "root")
        .collect();
    let children: Vec<_> = rows
        .iter()
        .filter(|row| row.conversation_id == "child")
        .collect();
    assert_eq!(roots.len(), 6, "both roots finish every original turn");
    assert_eq!(
        children.len(),
        2,
        "a recycled child must release the recycled join"
    );
    assert_ne!(roots[0].correlation_id, roots[3].correlation_id);
    assert_ne!(children[0].correlation_id, children[1].correlation_id);
    assert!(children[0].completion_ms.unwrap() < roots[3].dispatch_ms);
    assert!(roots[3].completion_ms.unwrap() < children[1].completion_ms.unwrap());
    assert_eq!(roots[1].dispatch_ms, children[0].completion_ms.unwrap());
    assert_eq!(roots[4].dispatch_ms, children[1].completion_ms.unwrap());
    assert_ne!(marker_in(roots[0], "user"), marker_in(roots[3], "user"));
    for (play, turns) in roots.as_chunks::<3>().0.iter().enumerate() {
        for (index, row) in turns.iter().enumerate() {
            assert_eq!(row.turn_index, index);
            assert_eq!(row.correlation_id, turns[0].correlation_id);
            assert_eq!(row.root_id, turns[0].root_id);
            assert_eq!(marker_in(row, "user"), marker_in(turns[0], "user"));
            assert_eq!(row.request_body.to_string().matches("[rid:").count(), 1);
        }
        assert_eq!(children[play].root_id, turns[0].root_id);
        assert_ne!(children[play].correlation_id, turns[0].correlation_id);
        assert_eq!(
            marker_in(children[play], "user"),
            marker_in(turns[0], "user")
        );
    }
}

/// Replacement windows are compiled at preparation, not implemented by a reset
/// composer. Every fresh program window must bind the same instance scalar.
#[test]
fn recycled_system_marker_survives_delta_and_reset_snapshots() {
    for reset in [false, true] {
        for target in [CacheBustTarget::SystemPrefix, CacheBustTarget::SystemSuffix] {
            let mut conversations = three_turn_fixture();
            for (index, turn) in conversations[0].turns.iter_mut().enumerate() {
                if index == 0 || reset {
                    turn.raw_messages
                        .insert(0, ChatMessage::plain("system", "system instructions"));
                }
                turn.reset_context = reset && index > 0;
            }
            let rows = marker_profiling_rows(&conversations, target, 9, None);
            let mut markers = std::collections::BTreeSet::new();
            let mut correlations = std::collections::BTreeSet::new();
            for turns in rows.as_chunks::<3>().0 {
                let first_system = role_content(&turns[0], "system");
                assert!(markers.insert(marker_in(&turns[0], "system")));
                assert!(correlations.insert(turns[0].correlation_id.clone()));
                for (index, row) in turns.iter().enumerate() {
                    assert_eq!(row.turn_index, index);
                    assert_eq!(row.correlation_id, turns[0].correlation_id);
                    assert_eq!(role_content(row, "system"), first_system);
                    assert_eq!(row.request_body.to_string().matches("[rid:").count(), 1);
                    assert!(!content_text(&role_content(row, "user")).contains("[rid:"));
                    let system = content_text(&role_content(row, "system"));
                    if target == CacheBustTarget::SystemPrefix {
                        assert!(system.ends_with("\n\nsystem instructions"));
                    } else {
                        assert!(system.starts_with("system instructions\n\n"));
                    }
                    if reset {
                        assert_eq!(row.request_body["messages"].as_array().unwrap().len(), 2);
                        assert_eq!(
                            role_content(row, "user"),
                            ["opening user", "second user", "third user"][index]
                        );
                    }
                }
            }
        }
    }
}

/// WEKA ChatMessage currently has string-only content. This fixture deliberately
/// starts one layer lower: real native message programs with a media array and
/// the same structural scalar patch used by source_programs::compile_dataset.
/// It proves native program emission, NOT WEKA image-array authoring support.
fn multimodal_program_dataset(
    conversations: &[ReconstructedConversation],
    target: CacheBustTarget,
) -> Dataset {
    let canonical = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
        true,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let mut compiled = canonical.conversations().to_vec();
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let suffix = target == CacheBustTarget::FirstTurnSuffix;
    let before = store
        .intern_raw(serde_json::to_vec(if suffix { "\n\n[rid:" } else { "[rid:" }).unwrap())
        .unwrap();
    let after = store
        .intern_raw(serde_json::to_vec(if suffix { "]" } else { "]\n\n" }).unwrap())
        .unwrap();
    let mut prefix = None;
    let mut patch = None;
    let mut window_root = None;
    for (index, turn) in compiled[0].turns.iter_mut().enumerate() {
        let messages = if index == 0 {
            serde_json::json!([
                {"role":"system", "content":"untouched system"},
                {"role":"user", "content":[
                    {"type":"text", "text":"opening user"},
                    {"type":"image_url", "image_url":{"url":"https://example.invalid/fixture.png"}}
                ]}
            ])
        } else {
            serde_json::json!([{"role":"user", "content":(["opening user", "second user", "third user"][index])}])
        };
        let fragment = store
            .intern_raw(serde_json::to_vec(&messages).unwrap())
            .unwrap();
        let root = programs
            .node(prefix, &[PromptItem::Transcript(fragment)], 1, 0, &store)
            .unwrap();
        if index == 0 {
            patch = Some(MessageTextPatch {
                target: MessageTextTarget {
                    node: root,
                    item: 0,
                    message: 1,
                },
                edge: if suffix {
                    TextEdge::Suffix
                } else {
                    TextEdge::Prefix
                },
                before: Some(before),
                after: Some(after),
                value: Some(SessionTextValue {
                    key: session_value_key(0).unwrap(),
                    width: 12,
                }),
                scope: MessagePatchScope::All,
            });
        }
        turn.message_program = Some(root);
        turn.message_window = Some(aiperf_workloads::dataset::program_bindings::MessageWindow {
            root: *window_root.get_or_insert(root),
            first_turn: 0,
        });
        turn.message_patch = patch;
        turn.input_tokens = Some(programs.arena().node(root).unwrap().counts.tokens);
        prefix = Some(root);
    }
    let published = store.freeze_with_programs(&mut programs).unwrap();
    Dataset::new(
        compiled,
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap()
}

#[test]
fn recycled_multimodal_dispatch_rewrites_array_marker_without_changing_image() {
    for target in [
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
    ] {
        let conversations = three_turn_fixture();
        let dataset = multimodal_program_dataset(&conversations, target);
        let rows = marker_profiling_rows(&conversations, target, 9, Some(dataset));
        let original_content = role_content(&rows[0], "user");
        let original_parts = original_content.as_array().expect("real multimodal array");
        let original_media: Vec<_> = original_parts
            .iter()
            .filter(|part| part["type"] != "text")
            .collect();
        assert_eq!(original_media.len(), 1);
        assert_eq!(
            original_media[0],
            &serde_json::json!({
                "type": "image_url",
                "image_url": {"url": "https://example.invalid/fixture.png"}
            })
        );
        let mut markers = std::collections::BTreeSet::new();
        let mut correlations = std::collections::BTreeSet::new();
        for turns in rows.as_chunks::<3>().0 {
            assert!(markers.insert(marker_in(&turns[0], "user")));
            assert!(correlations.insert(turns[0].correlation_id.clone()));
            for (index, row) in turns.iter().enumerate() {
                assert_eq!(row.turn_index, index);
                assert_eq!(row.correlation_id, turns[0].correlation_id);
                assert_eq!(role_content(row, "system"), "untouched system");
                assert_eq!(role_content(row, "user"), role_content(&turns[0], "user"));
                assert_eq!(row.request_body.to_string().matches("[rid:").count(), 1);
                let content = role_content(row, "user");
                let parts = content.as_array().unwrap();
                let media: Vec<_> = parts.iter().filter(|part| part["type"] != "text").collect();
                assert_eq!(media, original_media);
                // The pinned worker inserts a NEW edge text part containing
                // marker.strip(); original text and media parts stay untouched.
                let marker_part = serde_json::json!({"type":"text", "text":marker_in(row, "user")});
                let text_part = serde_json::json!({"type":"text", "text":"opening user"});
                let image_part = serde_json::json!({
                    "type":"image_url", "image_url":{"url":"https://example.invalid/fixture.png"}
                });
                let expected = if target == CacheBustTarget::FirstTurnPrefix {
                    serde_json::json!([marker_part, text_part, image_part])
                } else {
                    serde_json::json!([text_part, image_part, marker_part])
                };
                assert_eq!(content, expected);
            }
        }
    }
}

#[test]
fn production_profiling_trace_cap_advances_only_its_idle_tree() {
    let conversations = idle_fixture();
    let mut config = profiling_config(&conversations);
    config.system_idle_gap_cap_ms = None;
    config.root_idle_gap_cap_seconds = Some(5.0);
    // One shared sampler continues after the two initial draws. Busy drains
    // first and draws idle; the original idle then drains and draws busy.
    // Initial idle-cap and busy timing remain independent scheduling proofs.
    let result = run_profile(
        &conversations,
        config,
        None,
        StopConfig {
            expected_num_sessions: Some(4),
            ..Default::default()
        },
        GracePeriod::Disabled,
        false,
    );
    let rows = &result.rows;
    let second = |id: &str| {
        rows.iter()
            .find(|row| row.conversation_id == id && row.turn_index == 1)
            .unwrap()
            .dispatch_ms
    };
    assert!((second("idle") - 5010.0).abs() < 1.0);
    assert!((second("busy") - 60.0).abs() < 1.0);
    let mut timeline = rows
        .iter()
        .map(|row| {
            (
                row.conversation_id.as_str(),
                row.turn_index,
                row.dispatch_ms as i64,
            )
        })
        .collect::<Vec<_>>();
    timeline.sort_unstable();
    let mut expected = vec![
        ("idle", 0, 0),
        ("busy", 0, 0),
        ("busy", 1, 60),
        ("idle", 0, 70),
        ("idle", 1, 5010),
        ("busy", 0, 5020),
        ("busy", 1, 5080),
        ("idle", 1, 5080),
    ];
    expected.sort_unstable();
    assert_eq!(timeline, expected);
    for row in rows {
        assert!((row.completion_ms.unwrap() - row.dispatch_ms - 10.0).abs() < 0.001);
    }
    for id in ["idle", "busy"] {
        let firsts: Vec<_> = rows
            .iter()
            .filter(|row| row.conversation_id == id && row.turn_index == 0)
            .collect();
        assert_eq!(firsts.len(), 2);
        assert_ne!(firsts[0].root_id, firsts[1].root_id);
        for first in firsts {
            assert_eq!(
                rows.iter()
                    .filter(|row| row.root_id == first.root_id)
                    .count(),
                2
            );
        }
    }
    let last_completion_ms = rows
        .iter()
        .filter_map(|row| row.completion_ms)
        .fold(0.0, f64::max);
    assert_eq!(last_completion_ms, 5090.0);
    assert!(
        (result.end_ms - last_completion_ms).abs() < 2.0,
        "natural drain included observer cap: end={}, actual_completion={last_completion_ms}",
        result.end_ms
    );
}

#[test]
fn profiling_trace_watchdog_rearmed_after_stop_does_not_delay_phase_end() {
    let conversations = vec![
        conversation("first", vec![turn("first q0", 0.0, None)]),
        conversation("second", vec![turn("second q0", 0.0, None)]),
    ];
    let mut config = profiling_config(&conversations);
    config.system_idle_gap_cap_ms = None;
    config.root_idle_gap_cap_seconds = Some(5.0);
    let result = run_profile(
        &conversations,
        config,
        None,
        StopConfig {
            total_expected_requests: Some(2),
            ..Default::default()
        },
        GracePeriod::Finite(1_000_000_000),
        false,
    );
    assert_eq!(result.rows.len(), 2);
    let last_dispatch_ms = result
        .rows
        .iter()
        .map(|row| row.dispatch_ms)
        .fold(0.0, f64::max);
    let stop_ms = result.stop_ms.unwrap();
    assert!(
        stop_ms < last_dispatch_ms + 10.0,
        "sending did not stop before last response: {stop_ms}"
    );
    assert!(
        (result.end_ms - last_dispatch_ms - 10.0).abs() < 2.0,
        "post-stop watchdog prolonged phase: end={}, last_dispatch={last_dispatch_ms}",
        result.end_ms
    );
}

#[test]
fn system_idle_cap_ignores_an_active_control_plane_task() {
    let mut conversations = idle_fixture();
    conversations.truncate(1);
    let config = profiling_config(&conversations);
    let result = run_profile(
        &conversations,
        config,
        None,
        StopConfig {
            expected_duration_ns: Some(2_000_000_000),
            ..Default::default()
        },
        GracePeriod::Disabled,
        true,
    );
    let second = result
        .rows
        .iter()
        .find(|row| row.conversation_id == "idle" && row.turn_index == 1)
        .expect("system idle cap must advance the delayed continuation");
    assert!(
        (1_000.0..2_000.0).contains(&second.dispatch_ms),
        "a non-wire control task must not postpone the 1s cap; got {}ms",
        second.dispatch_ms
    );
}

/// Both watchdog lanes use explicit snapshots over complete canonical source
/// streams and dispatch through the production workload, not a test scheduler.
#[test]
fn idle_root_advances_early_while_busy_root_is_untouched() {
    let conversations = idle_fixture();
    let mut config = profiling_config(&conversations);
    config.system_idle_gap_cap_ms = None;
    config.root_idle_gap_cap_seconds = Some(1.0);
    let result = run_profile(
        &conversations,
        config,
        None,
        StopConfig {
            expected_num_sessions: Some(2),
            ..Default::default()
        },
        GracePeriod::Disabled,
        false,
    );
    assert_eq!(
        result.rows.len(),
        4,
        "both complete original two-turn lanes"
    );
    let busy_second = result
        .rows
        .iter()
        .find(|row| row.conversation_id == "busy" && row.turn_index == 1)
        .expect("busy lane's second turn dispatched");
    assert!(
        (busy_second.dispatch_ms - 60.0).abs() < 5.0,
        "busy lane must retain its recorded ~60ms offset, got {}",
        busy_second.dispatch_ms
    );
    let idle_second = result
        .rows
        .iter()
        .find(|row| row.conversation_id == "idle" && row.turn_index == 1)
        .expect("watchdog must advance idle lane's second turn");
    assert!(
        idle_second.dispatch_ms < 2_000.0,
        "idle cap must advance the recorded ~100010ms target, got {}",
        idle_second.dispatch_ms
    );
    assert!(
        idle_second.dispatch_ms > 500.0,
        "idle lane must not fire before its cap, got {}",
        idle_second.dispatch_ms
    );
    assert!((idle_second.dispatch_ms - 1010.0).abs() < 1.0);
}

#[test]
fn trace_cap_survives_a_nonissuing_join_deadline_at_watchdog_expiry() {
    let mut conversations = vec![
        conversation(
            "root",
            vec![
                turn("root q0", 0.0, None),
                turn("root join", 5_020.0, Some(300.0)),
            ],
        ),
        conversation("child", vec![turn("child q0", 5_000.0, None)]),
    ];
    conversations[0].turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "root:child".into(),
        source_order: 0,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: false,
    });
    conversations[0].turns[1]
        .join_prerequisite
        .push(JoinPrerequisite {
            branch_id: "root:child".into(),
            child_session_ids: vec!["child".into()],
        });
    conversations[1].parent_conversation_id = Some("root".into());
    conversations[1].replay_scope_id = "root".into();
    let mut config = profiling_config(&conversations);
    config.system_idle_gap_cap_ms = None;
    config.root_idle_gap_cap_seconds = Some(0.3);

    let result = run_profile(
        &conversations,
        config,
        None,
        StopConfig {
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        GracePeriod::Disabled,
        false,
    );

    assert_eq!(result.rows.len(), 3);
    let child = result
        .rows
        .iter()
        .find(|row| row.conversation_id == "child")
        .expect("the expired cap must advance the future child");
    assert!(
        (child.dispatch_ms - 310.0).abs() < 1.0,
        "a non-issuing join deadline absorbed the cap and stranded the child: {:?}",
        result.rows
    );
    let join = result
        .rows
        .iter()
        .find(|row| row.conversation_id == "root" && row.turn_index == 1)
        .expect("the child completion releases its parent join");
    assert!(
        join.dispatch_ms >= child.completion_ms.unwrap(),
        "cap enforcement must not bypass the live join: {:?}",
        result.rows
    );
}
