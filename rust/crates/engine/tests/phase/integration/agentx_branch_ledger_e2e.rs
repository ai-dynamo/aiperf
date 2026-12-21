// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical branch-ledger integration coverage: the real
//! per-phase event sites in `agentic_replay::drive` — NOT the ledger-primitive
//! vectors (those live in `ledger.rs`'s unit tests mirroring the executed
//! oracle probe). Each case drives the actual `AgenticReplayWorkload` under
//! the SimClock and asserts the phase's `BranchStats` snapshot from
//! `Workload::branch_stats_snapshot()`.
//!
//! Probe-verified expectations cite the executed Python AIPerf vectors (pinned
//! e4bb2f83); cases without a probe are marked as such. The executed vectors are also covered
//! one level down by the ledger unit tests.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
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
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    GracePeriod, NoopPhaseObserver, PhaseConfig, PhaseKind, StopConfig,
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

/// One recorded turn: absolute timestamp, recorded inter-turn delay, recorded
/// output cap 4, single user message.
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

/// The recorded dispatcher: every turn returns Completed with a 1 ms
/// first-token cost; the `child` conversation sleeps 20 ms before its terminal,
/// every other conversation 1 ms.
struct SimDispatcher {
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl TurnDispatcher for SimDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock
            .clone()
            .sleep(if turn.conversation_id == "child" {
                20_000_000
            } else {
                1_000_000
            })
            .await;
        on_first_token(1_000_000);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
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

struct RecordingDispatcher {
    inner: SimDispatcher,
    roots: Rc<std::cell::RefCell<Vec<String>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.roots.borrow_mut().push(turn.conversation_id.clone());
        self.inner
            .dispatch_turn(turn, observer, on_first_token)
            .await
    }
}

/// Build a canonical resident source for the fixture conversations.
fn source(conversations: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let trees = Rc::new(build_tree_specs(conversations).unwrap());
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
    let _ = trees;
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

/// Run one agentic phase over the fixture under the SimClock and return the
/// workload handle (its `branch_stats_snapshot` reads the phase's ledger).
fn run_phase(
    conversations: &[ReconstructedConversation],
    roots: &[&str],
    t_star_ms: f64,
    phase: AgenticPhase,
) -> Rc<AgenticReplayWorkload> {
    run_phase_with_stop(
        conversations,
        roots,
        t_star_ms,
        phase,
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
        roots.iter().map(|root| (*root).to_string()).collect(),
    )
}

fn run_phase_with_stop(
    conversations: &[ReconstructedConversation],
    roots: &[&str],
    t_star_ms: f64,
    phase: AgenticPhase,
    stop: StopConfig,
    recycle_roots: Vec<String>,
) -> Rc<AgenticReplayWorkload> {
    run_phase_with_stop_and_clock(conversations, roots, t_star_ms, phase, stop, recycle_roots).0
}

fn run_phase_with_stop_and_clock(
    conversations: &[ReconstructedConversation],
    roots: &[&str],
    t_star_ms: f64,
    phase: AgenticPhase,
    stop: StopConfig,
    recycle_roots: Vec<String>,
) -> (Rc<AgenticReplayWorkload>, Rc<SimClock>) {
    run_phase_with_dispatcher(
        conversations,
        roots,
        t_star_ms,
        phase,
        stop,
        recycle_roots,
        |clock| -> Rc<dyn TurnDispatcher> { Rc::new(SimDispatcher { clock }) },
    )
}

/// Build the agentic workload over the fixture conversations, surfacing its
/// construction error (an invalid `AIPERF_DAG_FAIL_FAST` fails here).
fn build_workload(
    conversations: &[ReconstructedConversation],
    roots: &[&str],
    t_star_ms: f64,
    phase: AgenticPhase,
    recycle_roots: Vec<String>,
) -> anyhow::Result<AgenticReplayWorkload> {
    let trees = Rc::new(build_tree_specs(conversations).unwrap());
    let index = CanonicalTraceIndex::build(conversations).unwrap();
    let lanes = std::sync::Arc::new(AgenticLanePlan {
        lanes: roots
            .iter()
            .map(|root| index.snapshot_at(root, t_star_ms).unwrap().unwrap())
            .collect(),
        recycle_roots,
        sampler_draws: roots.len() as u64,
        loop_layout: None,
    });
    AgenticReplayWorkload::new(
        source(conversations),
        AgenticReplayConfig {
            phase,
            system_idle_gap_cap_ms: None,
            burst_phase_starts: false,
            benchmark_id: "bench".into(),
            cache_bust_target: CacheBustTarget::None,
            trees,
            concurrency: roots.len(),
            lanes,
            cache_warmup_duration_s: None,
            warmup_requests_per_lane: None,
            max_tokens_override: None,
            warmup_handoff: new_warmup_handoff_carrier(),
            root_idle_gap_cap_seconds: None,
        },
    )
}

/// [`run_phase_with_stop_and_clock`] with a caller-built dispatcher.
fn run_phase_with_dispatcher(
    conversations: &[ReconstructedConversation],
    roots: &[&str],
    t_star_ms: f64,
    phase: AgenticPhase,
    stop: StopConfig,
    recycle_roots: Vec<String>,
    make_dispatcher: impl FnOnce(Rc<dyn Clock>) -> Rc<dyn TurnDispatcher>,
) -> (Rc<AgenticReplayWorkload>, Rc<SimClock>) {
    let workload =
        Rc::new(build_workload(conversations, roots, t_star_ms, phase, recycle_roots).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = make_dispatcher(clock.clone());
    let observer: Rc<dyn aiperf_workloads::timing::PhaseObserver> = Rc::new(NoopPhaseObserver);
    let config_phase = PhaseConfig::new("profiling", PhaseKind::Profiling, stop)
        .with_grace_period(GracePeriod::Infinite)
        .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(
        config_phase,
        workload.clone() as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_additional_observers(Vec::new());
    let final_clock = clock.clone();
    let outcome = drive_sim(clock.clone(), move |_h| async move {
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
    assert!(!outcome.deadlocked, "the phase must drain");
    (workload, final_clock)
}

#[derive(Default)]
struct OwnerDrainObserver(std::cell::RefCell<Vec<aiperf_workloads::timing::PhaseStats>>);

impl aiperf_workloads::timing::PhaseObserver for OwnerDrainObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_progress(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_sending_complete(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_phase_complete(
        &self,
        stats: aiperf_workloads::timing::PhaseStats,
        _: Option<aiperf_workloads::timing::PhaseBranchStats>,
    ) {
        self.0.borrow_mut().push(stats);
    }
}

#[test]
fn full_pass_covers_every_root_once_with_real_initial_lanes() {
    let conversations = (0..5)
        .map(|index| {
            let id = format!("r{index}");
            conversation(&id, &id, None, &[index as f64 * 10.0])
        })
        .collect::<Vec<_>>();
    let recycle_roots = (0..5).map(|index| format!("r{index}")).collect::<Vec<_>>();
    let mut workload = build_workload(
        &conversations,
        &["r0", "r1"],
        0.0,
        AgenticPhase::Profiling,
        recycle_roots,
    )
    .expect("two real initial lanes and five recycle roots");
    workload.set_full_pass(0);
    let workload = Rc::new(workload);
    let dispatched = Rc::new(std::cell::RefCell::new(Vec::new()));
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(RecordingDispatcher {
        inner: SimDispatcher {
            clock: clock.clone(),
        },
        roots: dispatched.clone(),
    });
    let observer: Rc<dyn aiperf_workloads::timing::PhaseObserver> = Rc::new(NoopPhaseObserver);
    let config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        StopConfig {
            expected_num_sessions: Some(5),
            ..StopConfig::default()
        },
    )
    .with_grace_period(GracePeriod::Infinite)
    .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(
        config,
        workload as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_additional_observers(Vec::new());
    let outcome = drive_sim(clock.clone(), move |_h| async move {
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
    assert!(
        !outcome.deadlocked,
        "full pass must drain all initial and refill lanes"
    );
    let roots = dispatched.borrow();
    assert_eq!(roots.len(), 5, "raw dispatch root identities: {roots:?}");
    let mut unique = roots.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique, ["r0", "r1", "r2", "r3", "r4"]);
}

/// Isolate the retained-owner cycle with one accepted request and no branches.
/// A virtual-clock watchdog makes a regression fail promptly instead of letting
/// the phase's periodic progress loop spin forever under infinite grace.
#[test]
fn request_cap_retires_owner_after_real_callback_before_return_barrier() {
    for num_turns in [1, 2] {
        let conversations = vec![conversation(
            "root",
            "root",
            None,
            if num_turns == 1 { &[0.0] } else { &[0.0, 10.0] },
        )];
        let index = CanonicalTraceIndex::build(&conversations).unwrap();
        let workload = Rc::new(
            AgenticReplayWorkload::new(
                source(&conversations),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "owner-drain".into(),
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
        let observer = Rc::new(OwnerDrainObserver::default());
        let observed = observer.clone();
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let plan = ScheduledPhasePlan::new(
            PhaseConfig::new(
                "profiling",
                PhaseKind::Profiling,
                StopConfig {
                    total_expected_requests: Some(1),
                    ..StopConfig::default()
                },
            )
            .with_grace_period(GracePeriod::Infinite)
            .with_runtime_intervals(1_000_000, 1_000_000),
            workload.clone() as Rc<dyn Workload>,
            ScheduledAncillaryPolicies::default(),
        );
        let result = drive_sim(clock, move |_| async move {
            let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(SimDispatcher {
                clock: body_clock.clone(),
            });
            let run = run_scheduled_phases(
                vec![plan],
                body_clock.clone(),
                dispatcher,
                observed,
                aiperf_results::metrics::native_report_observer_factory(),
            );
            tokio::pin!(run);
            tokio::select! {
                report = &mut run => {
                    let report = report.unwrap();
                    assert_eq!(report.reports[0].report.session_retire_errors, 0);
                    assert_eq!(report.reports[0].report.turns.len(), 1, "only the genuinely admitted request is measured");
                }
                () = body_clock.sleep(50_000_000) => panic!("retained owner prevented return completion after one settled request"),
            }
        });
        assert!(!result.deadlocked);
        let phases = observer.0.borrow();
        assert_eq!(phases.len(), 1);
        assert_eq!(
            phases[0].requests_completed, 1,
            "the accepted callback remains eligible during drain"
        );
        assert_eq!(phases[0].completed_sessions, u64::from(num_turns == 1));
        assert_eq!(
            phases[0].cancelled_sessions, 0,
            "retiring the physical owner does not cancel an unissued final root turn"
        );
        let stats = workload.branch_stats_snapshot().unwrap();
        assert_eq!(
            (
                stats.children_completed,
                stats.children_errored,
                stats.children_truncated
            ),
            (0, 0, 0)
        );
    }
}

/// Reproduce the actual duration-runner abort, not a component call to
/// Driver::settle_cutoff. Controls cover an unissued canceled child, an accepted
/// final child returning during grace, and an entirely admitted join.
#[test]
fn duration_runner_cutoff_settles_pending_child_and_join_without_dropping_grace_callback() {
    for cutoff_ms in [5, 100, 300] {
        let mut root = conversation("root", "root", None, &[0.0, 150.0]);
        spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
        join_on(&mut root.turns[1], "b", "child");
        // Its recorded interval overlaps the child's last recorded request.
        // J depends on the child's seeded completed turn at 100ms, while the
        // pending 200ms child does NOT depend backwards on the blocked J.
        root.turns[1].api_time_ms = Some(100.0);
        let conversations = vec![
            root,
            conversation("root", "child", Some("root"), &[0.0, 100.0, 200.0]),
            // Establish the phase anchor at snapshot t*=105, leaving the
            // child's real pending dispatch at +95ms and J's deadline at +45ms.
            conversation("anchor", "anchor", None, &[0.0, 105.0]),
        ];
        let workload = run_phase_with_stop(
            &conversations,
            &["root", "anchor"],
            105.0,
            AgenticPhase::Profiling,
            StopConfig {
                expected_duration_ns: Some(cutoff_ms * 1_000_000),
                ..StopConfig::default()
            },
            // Bound the fixture to these two initial trees; no recycle traffic
            // may alter the pending-child/join event vector being asserted.
            Vec::new(),
        );
        let stats = workload.branch_stats_snapshot().unwrap();
        assert_eq!((stats.children_spawned, stats.parents_suspended), (1, 1));
        assert_eq!(stats.children_errored, 0);
        assert_eq!(
            (
                stats.children_completed,
                stats.children_truncated,
                stats.parents_resumed,
                stats.joins_suppressed,
            ),
            match cutoff_ms {
                5 => (0, 1, 0, 1),
                100 => (1, 0, 0, 1),
                300 => (1, 0, 1, 0),
                _ => unreachable!(),
            },
            "cutoff={cutoff_ms}ms: pending dispatch versus live grace callback versus admitted join",
        );
        let before = stats;
        workload.on_sending_complete();
        workload.on_phase_complete();
        assert_eq!(
            workload.branch_stats_snapshot().unwrap(),
            before,
            "phase cleanup is idempotent"
        );
    }
}

/// A nonfinal child admitted at +95ms returns at +115ms. After a 100ms
/// cutoff it must stop at that return, not after its 500ms continuation timer.
/// The admitted control must really play that continuation instead of truncating.
#[test]
fn duration_runner_late_nonfinal_child_stops_at_return_using_child_admission() {
    for cutoff_ms in [100, 1_000] {
        let mut root = conversation("root", "root", None, &[0.0, 150.0]);
        spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
        join_on(&mut root.turns[1], "b", "child");
        // Keep the parent's join interval overlapping the pending child chain:
        // the join is ready on seeded history without a backward gate cycle.
        root.turns[1].api_time_ms = Some(1_000.0);
        let mut child = conversation("root", "child", Some("root"), &[0.0, 100.0, 200.0, 700.0]);
        child.turns[3].delay_ms = Some(500.0);
        let conversations = vec![
            root,
            child,
            conversation("anchor", "anchor", None, &[0.0, 105.0]),
        ];
        let (workload, clock) = run_phase_with_stop_and_clock(
            &conversations,
            &["root", "anchor"],
            105.0,
            AgenticPhase::Profiling,
            StopConfig {
                expected_duration_ns: Some(cutoff_ms * 1_000_000),
                ..StopConfig::default()
            },
            Vec::new(),
        );
        let stats = workload.branch_stats_snapshot().unwrap();
        assert_eq!(
            (
                stats.children_spawned,
                stats.parents_suspended,
                stats.children_errored
            ),
            (1, 1, 0)
        );
        if cutoff_ms == 100 {
            assert_eq!(
                (
                    stats.children_completed,
                    stats.children_truncated,
                    stats.parents_resumed,
                    stats.joins_suppressed
                ),
                (0, 1, 0, 1),
            );
            assert!(
                clock.now_ns() <= 130_000_000,
                "the accepted nonfinal child must settle at its 115ms return, not wake a new 615ms timer: {}ns",
                clock.now_ns(),
            );
        } else {
            assert_eq!(
                (
                    stats.children_completed,
                    stats.children_truncated,
                    stats.parents_resumed,
                    stats.joins_suppressed
                ),
                (1, 0, 1, 0),
            );
            assert!(
                clock.now_ns() >= 635_000_000,
                "the admitted control must actually play the delayed final turn"
            );
            assert!(clock.now_ns() < 650_000_000);
        }
    }
}

struct StopPathWorkload {
    inner: Rc<AgenticReplayWorkload>,
    clock: Rc<dyn Clock>,
    fail_after_scheduling: bool,
}

#[async_trait(?Send)]
impl Workload for StopPathWorkload {
    fn name(&self) -> &'static str {
        self.inner.name()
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
    async fn execute(
        &self,
        runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    ) -> anyhow::Result<()> {
        let execution = self.inner.execute(runtime);
        tokio::pin!(execution);
        if !self.fail_after_scheduling {
            return execution.await;
        }
        tokio::select! {
            result = &mut execution => result,
            () = self.clock.clone().sleep(5_000_000) => {
                // A genuine workload Err, not an invented completion error or
                // a Canceled-to-Present mutation in an accepted credit callback.
                anyhow::bail!("fixture workload failure after native scheduling")
            }
        }
    }
}

#[derive(Default)]
struct StopPathObserver(std::cell::RefCell<Vec<aiperf_workloads::timing::PhaseStats>>);

impl aiperf_workloads::timing::PhaseObserver for StopPathObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_progress(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_sending_complete(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_phase_complete(
        &self,
        stats: aiperf_workloads::timing::PhaseStats,
        _: Option<aiperf_workloads::timing::PhaseBranchStats>,
    ) {
        self.0.borrow_mut().push(stats);
    }
}

/// Native failure/cancel paths must settle physically canceled pending work
/// without admitting a new root join. This pins native terminal publication,
/// not oracle hard-failure counter/publication equivalence.
#[test]
fn real_runner_failure_and_cancel_settle_pending_dispatch_without_new_root_admission() {
    for fail_after_scheduling in [false, true] {
        let mut root = conversation("root", "root", None, &[0.0, 150.0]);
        spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
        join_on(&mut root.turns[1], "b", "child");
        root.turns[1].api_time_ms = Some(100.0);
        let conversations = vec![
            root,
            conversation("root", "child", Some("root"), &[0.0, 100.0, 200.0]),
            conversation("anchor", "anchor", None, &[0.0, 105.0]),
        ];
        let index = CanonicalTraceIndex::build(&conversations).unwrap();
        let lanes = std::sync::Arc::new(AgenticLanePlan {
            lanes: ["root", "anchor"]
                .into_iter()
                .map(|root| index.snapshot_at(root, 105.0).unwrap().unwrap())
                .collect(),
            recycle_roots: Vec::new(),
            sampler_draws: 2,
            loop_layout: None,
        });
        let inner = Rc::new(
            AgenticReplayWorkload::new(
                source(&conversations),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "stop-path".into(),
                    cache_bust_target: CacheBustTarget::None,
                    trees: Rc::new(build_tree_specs(&conversations).unwrap()),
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
        let workload = Rc::new(StopPathWorkload {
            inner: inner.clone(),
            clock: clock.clone(),
            fail_after_scheduling,
        });
        let observer = Rc::new(StopPathObserver::default());
        let observe = observer.clone();
        let plan = ScheduledPhasePlan::new(
            PhaseConfig::new(
                "profiling",
                PhaseKind::Profiling,
                StopConfig {
                    expected_duration_ns: Some(1_000_000_000),
                    ..StopConfig::default()
                },
            )
            .with_grace_period(GracePeriod::Infinite),
            workload as Rc<dyn Workload>,
            ScheduledAncillaryPolicies::default(),
        );
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let request_cancel = cancellation.clone();
        let body_clock = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(SimDispatcher {
                clock: body_clock.clone(),
            });
            let run =
                aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation(
                    vec![plan],
                    body_clock.clone(),
                    dispatcher,
                    observe,
                    aiperf_results::metrics::native_report_observer_factory(),
                    Some(cancellation),
                    None,
                );
            let control = async move {
                if !fail_after_scheduling {
                    body_clock.sleep(5_000_000).await;
                    request_cancel.cancel();
                }
            };
            let (run, ()) = tokio::join!(run, control);
            if fail_after_scheduling {
                assert!(
                    run.is_err(),
                    "the actual workload Err must remain a failed run"
                );
            } else {
                assert!(
                    run.is_ok(),
                    "ordinary cooperative cancellation retains the native report"
                );
            }
        });
        assert!(!result.deadlocked);
        let phases = observer.0.borrow();
        assert_eq!(phases.len(), 1, "native terminal publication is retained");
        assert_eq!(
            phases[0].requests_sent, 1,
            "only the original anchor request may be admitted; cleanup must not admit its released root join"
        );
        let stats = inner.branch_stats_snapshot().unwrap();
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_errored,
                stats.children_truncated
            ),
            (1, 0, 0, 1)
        );
        assert_eq!((stats.parents_resumed, stats.joins_suppressed), (0, 1));
    }
}

/// Deliberately nonconforming producer used only to exercise the authoritative
/// completion-fact boundary. It does not invent an error body or map cancellation
/// to Present: Unknown explicitly means this producer omitted its required fact.
struct MissingChildFactDispatcher {
    inner: SimDispatcher,
    omit_fact: bool,
}

#[async_trait(?Send)]
impl TurnDispatcher for MissingChildFactDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let child = turn.agent_depth > 0;
        let mut outcome = self
            .inner
            .dispatch_turn(turn, observer, on_first_token)
            .await?;
        if child && self.omit_fact {
            outcome.completion_error =
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown;
        }
        Ok(outcome)
    }
}

/// The child is accepted at 0, sending stops at 10ms, and the final child returns
/// at 20ms during INFINITE grace. Missing completion evidence must fail the actual
/// run, not strand the retained owner or disappear with the aborted execute.
#[test]
fn unknown_child_return_after_cutoff_fails_real_runner_without_ledger_events_or_owner_cycle() {
    for omit_fact in [false, true] {
        let mut root = conversation("root", "root", None, &[0.0]);
        spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
        let conversations = vec![
            root,
            conversation("root", "child", Some("root"), &[0.0, 100.0]),
        ];
        let snapshot = CanonicalTraceIndex::build(&conversations)
            .unwrap()
            .snapshot_at("root", 5.0)
            .unwrap()
            .unwrap();
        assert_eq!(
            snapshot.members.len(),
            1,
            "rootless snapshot admits only the live child"
        );
        assert_eq!(snapshot.members[0].template_id, "child");
        let workload = Rc::new(
            AgenticReplayWorkload::new(
                source(&conversations),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    system_idle_gap_cap_ms: None,
                    burst_phase_starts: false,
                    benchmark_id: "unknown-after-cutoff".into(),
                    cache_bust_target: CacheBustTarget::None,
                    trees: Rc::new(build_tree_specs(&conversations).unwrap()),
                    concurrency: 1,
                    lanes: std::sync::Arc::new(AgenticLanePlan {
                        lanes: vec![snapshot],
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
        let body_clock = clock.clone();
        let observer = Rc::new(OwnerDrainObserver::default());
        let observe = observer.clone();
        let plan = ScheduledPhasePlan::new(
            PhaseConfig::new(
                "profiling",
                PhaseKind::Profiling,
                StopConfig {
                    expected_duration_ns: Some(10_000_000),
                    ..StopConfig::default()
                },
            )
            .with_grace_period(GracePeriod::Infinite)
            .with_runtime_intervals(1_000_000, 1_000_000),
            workload.clone() as Rc<dyn Workload>,
            ScheduledAncillaryPolicies::default(),
        );
        let result = drive_sim(clock, move |_| async move {
            let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(MissingChildFactDispatcher {
                inner: SimDispatcher {
                    clock: body_clock.clone(),
                },
                omit_fact,
            });
            let run = run_scheduled_phases(
                vec![plan],
                body_clock.clone(),
                dispatcher,
                observe,
                aiperf_results::metrics::native_report_observer_factory(),
            );
            tokio::pin!(run);
            tokio::select! {
                result = &mut run => {
                    if omit_fact {
                        let error = result.expect_err("the actual run must fail closed on Unknown child evidence");
                        assert!(format!("{error:#}").contains("agentic child completion lacks authoritative error evidence"));
                    } else {
                        let report = result.unwrap();
                        assert_eq!(report.reports[0].report.turns.len(), 1);
                        assert_eq!(report.reports[0].report.session_retire_errors, 0);
                    }
                }
                () = body_clock.sleep(100_000_000) => panic!("fatal child return stranded the retained owner under infinite grace"),
            }
        });
        assert!(!result.deadlocked);
        let stats = workload.branch_stats_snapshot().unwrap();
        assert_eq!(stats.children_spawned, 1);
        assert_eq!(stats.children_completed, u64::from(!omit_fact));
        assert_eq!(
            (stats.children_errored, stats.children_truncated),
            (0, 0),
            "Unknown is neither an error outcome nor a synthetic stopped-child event"
        );
        let phases = observer.0.borrow();
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].requests_sent, 1);
        assert_eq!(
            phases[0].requests_completed, 1,
            "the accepted credit really returned before retirement"
        );
        assert_eq!(
            (
                phases[0].sent_sessions,
                phases[0].completed_sessions,
                phases[0].cancelled_sessions,
            ),
            (0, 0, 0),
            "child-only credits do not manufacture semantic root-session terminals"
        );
    }
}

/// A branchless lane reports a PRESENT all-zero snapshot: the
/// Python AIPerf export carries the object for agentic runs even with no branches.
/// Probe case `d_zero_branch_seed`.
#[test]
fn branchless_phase_reports_present_zero_ledger() {
    let conversations = vec![conversation("root", "root", None, &[0.0, 10.0])];
    let workload = run_phase(&conversations, &["root"], 5.0, AgenticPhase::Profiling);
    let snapshot = workload
        .branch_stats_snapshot()
        .expect("an agentic phase always carries a branch ledger");
    assert_eq!(snapshot.children_spawned, 0);
    assert_eq!(snapshot.children_completed, 0);
    assert_eq!(snapshot.children_errored, 0);
    assert_eq!(snapshot.children_truncated, 0);
    assert_eq!(snapshot.children_delayed, 0);
    assert_eq!(snapshot.parents_suspended, 0);
    assert_eq!(snapshot.parents_resumed, 0);
    assert_eq!(snapshot.parents_failed_due_to_child_error, 0);
    assert_eq!(snapshot.joins_suppressed, 0);
}

/// A spawned child that plays to its authored final turn counts spawned +
/// completed exactly once (probe e1's child side; the join side is covered by
/// the join test below).
#[test]
fn spawned_child_completes_once() {
    let mut root = conversation("root", "root", None, &[0.0, 10.0]);
    spawn_overlap(&mut root.turns[0], "root:spawn:child", "child", 0.0);
    let child = conversation("root", "child", Some("root"), &[0.0, 10.0]);
    let workload = run_phase(&[root, child], &["root"], 0.0, AgenticPhase::Profiling);
    let snapshot = workload.branch_stats_snapshot().unwrap();
    assert_eq!(snapshot.children_spawned, 1);
    assert_eq!(snapshot.children_completed, 1);
    assert_eq!(snapshot.children_truncated, 0);
    assert_eq!(snapshot.children_errored, 0);
    assert_eq!(snapshot.children_delayed, 0);
}

/// A parent whose join turn gates on a live child counts suspended at the
/// park and resumed at the release (probe e1: retained-by-gate still counts
/// resumed).
#[test]
fn join_suspends_and_resumes() {
    let mut root = conversation("root", "root", None, &[0.0, 10.0]);
    spawn_overlap(&mut root.turns[0], "root:spawn:child", "child", 0.0);
    join_on(&mut root.turns[1], "root:spawn:child", "child");
    let child = conversation("root", "child", Some("root"), &[0.0, 10.0]);
    let workload = run_phase(&[root, child], &["root"], 0.0, AgenticPhase::Profiling);
    let snapshot = workload.branch_stats_snapshot().unwrap();
    assert_eq!(snapshot.children_spawned, 1);
    assert_eq!(snapshot.children_completed, 1);
    assert_eq!(snapshot.parents_suspended, 1);
    assert_eq!(snapshot.parents_resumed, 1);
    assert_eq!(snapshot.joins_suppressed, 0);
}

#[test]
fn primers_do_not_seed_pressure_handoff_preserves_and_profiling_reseeds_fresh() {
    for pressure in [false, true] {
        let mut root = conversation("root", "root", None, &[0.0, 200.0]);
        spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
        join_on(&mut root.turns[1], "b", "child");
        let conversations = vec![
            root,
            conversation("root", "child", Some("root"), &[0.0, 100.0]),
        ];
        let snapshot = CanonicalTraceIndex::build(&conversations)
            .unwrap()
            .snapshot_at("root", 5.0)
            .unwrap()
            .unwrap();
        let carrier = new_warmup_handoff_carrier();
        let base = AgenticReplayConfig {
            phase: AgenticPhase::Warmup,
            system_idle_gap_cap_ms: None,
            burst_phase_starts: false,
            benchmark_id: "phase-ledger".into(),
            cache_bust_target: CacheBustTarget::None,
            trees: Rc::new(build_tree_specs(&conversations).unwrap()),
            concurrency: 1,
            lanes: std::sync::Arc::new(AgenticLanePlan {
                lanes: vec![snapshot],
                recycle_roots: vec!["root".into()],
                sampler_draws: 1,
                loop_layout: None,
            }),
            cache_warmup_duration_s: None,
            warmup_requests_per_lane: pressure.then_some(1),
            max_tokens_override: None,
            warmup_handoff: carrier,
            root_idle_gap_cap_seconds: None,
        };
        let warmup =
            Rc::new(AgenticReplayWorkload::new(source(&conversations), base.clone()).unwrap());
        let profiling = Rc::new(
            AgenticReplayWorkload::new(
                source(&conversations),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    ..base
                },
            )
            .unwrap(),
        );
        let make_plan = |phase: PhaseKind, workload: Rc<AgenticReplayWorkload>| {
            ScheduledPhasePlan::new(
                PhaseConfig::new(
                    if phase == PhaseKind::Warmup {
                        "warmup"
                    } else {
                        "profiling"
                    },
                    phase,
                    StopConfig {
                        expected_num_sessions: Some(1),
                        ..Default::default()
                    },
                )
                .with_grace_period(GracePeriod::Infinite)
                .with_runtime_intervals(1_000_000, 1_000_000),
                workload as Rc<dyn Workload>,
                ScheduledAncillaryPolicies::default(),
            )
        };
        let plans = vec![
            make_plan(PhaseKind::Warmup, warmup.clone()),
            make_plan(PhaseKind::Profiling, profiling.clone()),
        ];
        let clock = Rc::new(SimClock::new());
        let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(SimDispatcher {
            clock: clock.clone(),
        });
        let result = drive_sim(clock.clone(), move |_| async move {
            run_scheduled_phases(
                plans,
                clock,
                dispatcher,
                Rc::new(NoopPhaseObserver),
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
            .unwrap();
        });
        assert!(!result.deadlocked);
        let w = warmup.branch_stats_snapshot().unwrap();
        let p = profiling.branch_stats_snapshot().unwrap();
        if pressure {
            assert_eq!(
                (
                    w.children_spawned,
                    w.children_completed,
                    w.children_truncated
                ),
                (1, 1, 0)
            );
            assert_eq!(
                (
                    p.children_spawned,
                    p.children_completed,
                    p.children_truncated
                ),
                (0, 0, 0)
            );
        } else {
            assert_eq!(
                (
                    w.children_spawned,
                    w.children_completed,
                    w.parents_suspended
                ),
                (0, 0, 0)
            );
            assert_eq!(
                (
                    p.children_spawned,
                    p.children_completed,
                    p.children_truncated
                ),
                (1, 1, 0)
            );
        }
    }
}

/// Actual native factory/run cancellation, not a direct execute-task abort.
mod warmup_runner_lifecycle {
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;

    use aiperf_core::clock::cancellation::RunCancellation;
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::credit::IssuedCredit;
    use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
    use aiperf_workloads::agentx::handoff::WarmupHandoff;
    use aiperf_workloads::phase_decision::agentic_replay::WarmupHandoffCarrier;
    use aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation;
    use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
    use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
    use tokio::sync::{Notify, oneshot};

    use super::*;

    #[derive(Debug)]
    enum Event {
        PhaseStarted(String),
        CancelRequested,
        NativeDiscard(uuid::Uuid),
        ExecuteDropped {
            phase: &'static str,
            returned: bool,
            abort_epoch: u64,
        },
    }

    #[derive(Default)]
    struct Probe {
        events: RefCell<Vec<Event>>,
        issues: RefCell<Vec<(&'static str, IssuedCredit)>>,
        records: RefCell<Vec<(&'static str, uuid::Uuid, ReplayTerminalStatus)>>,
        profiling_entry_carrier: RefCell<Option<Option<WarmupHandoff>>>,
    }

    struct Records {
        phase: &'static str,
        probe: Rc<Probe>,
    }

    #[async_trait(?Send)]
    impl TurnRecordProcessor for Records {
        fn on_issue(&self, credit: &IssuedCredit) {
            self.probe
                .issues
                .borrow_mut()
                .push((self.phase, credit.clone()));
        }

        async fn process(
            &self,
            credit: &IssuedCredit,
            outcome: &TurnDispatchOutcome,
        ) -> anyhow::Result<()> {
            self.probe
                .records
                .borrow_mut()
                .push((self.phase, credit.turn_uuid, outcome.terminal));
            Ok(())
        }
    }

    struct ExecuteWitness {
        phase: &'static str,
        runtime: Rc<ScheduledRuntime>,
        probe: Rc<Probe>,
        returned: Cell<bool>,
    }

    impl Drop for ExecuteWitness {
        fn drop(&mut self) {
            self.probe.events.borrow_mut().push(Event::ExecuteDropped {
                phase: self.phase,
                returned: self.returned.get(),
                abort_epoch: self.runtime.scheduler().abort_epoch(),
            });
        }
    }

    type ObservedRuntimes = Rc<RefCell<Vec<(&'static str, Rc<ScheduledRuntime>)>>>;

    struct ObservedWorkload {
        phase: &'static str,
        inner: Rc<AgenticReplayWorkload>,
        probe: Rc<Probe>,
        // Kept outside Probe: runtime-owned record processors and dispatcher
        // retain Probe, so putting strong runtimes there would create a cycle.
        runtimes: ObservedRuntimes,
        carrier: WarmupHandoffCarrier,
    }

    #[async_trait(?Send)]
    impl Workload for ObservedWorkload {
        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn session_stats_contract(&self) -> aiperf_workloads::timing::phase::SessionStatsContract {
            self.inner.session_stats_contract()
        }

        fn has_credit_timestamps(&self) -> bool {
            self.inner.has_credit_timestamps()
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

        async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
            if self.phase == "profiling" {
                *self.probe.profiling_entry_carrier.borrow_mut() =
                    Some(self.carrier.lock().unwrap().clone());
            }
            self.runtimes
                .borrow_mut()
                .push((self.phase, runtime.clone()));
            runtime.add_record_processor(Rc::new(Records {
                phase: self.phase,
                probe: self.probe.clone(),
            }));
            let witness = ExecuteWitness {
                phase: self.phase,
                runtime: runtime.clone(),
                probe: self.probe.clone(),
                returned: Cell::new(false),
            };
            let result = self.inner.execute(runtime).await;
            witness.returned.set(true);
            result
        }
    }

    struct Observer(Rc<Probe>);

    impl aiperf_workloads::timing::PhaseObserver for Observer {
        fn on_phase_start(&self, config: &PhaseConfig, _: aiperf_workloads::timing::PhaseStats) {
            self.0
                .events
                .borrow_mut()
                .push(Event::PhaseStarted(config.id.clone()));
        }
        fn on_progress(&self, _: aiperf_workloads::timing::PhaseStats) {}
        fn on_sending_complete(&self, _: aiperf_workloads::timing::PhaseStats) {}
        fn on_phase_complete(
            &self,
            _: aiperf_workloads::timing::PhaseStats,
            _: Option<aiperf_workloads::timing::PhaseBranchStats>,
        ) {
        }
    }

    struct BarrierDispatcher {
        clock: Rc<dyn Clock>,
        probe: Rc<Probe>,
        pending: RefCell<BTreeMap<uuid::Uuid, oneshot::Sender<()>>>,
        changed: Notify,
    }

    impl BarrierDispatcher {
        async fn wait_for_warmup_pair(&self) {
            loop {
                let notified = self.changed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.pending.borrow().len() == 2 {
                    return;
                }
                notified.await;
            }
        }

        fn release_warmup_pair(&self) {
            for (_, release) in self.pending.take() {
                release.send(()).unwrap();
            }
        }
    }

    #[async_trait(?Send)]
    impl TurnDispatcher for BarrierDispatcher {
        fn discard_turn(&self, uuid: uuid::Uuid) {
            self.pending.borrow_mut().remove(&uuid);
            self.probe
                .events
                .borrow_mut()
                .push(Event::NativeDiscard(uuid));
        }

        async fn dispatch_turn(
            &self,
            turn: aiperf_core::dispatch::turn::TurnToSend,
            observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
            on_first_token: &dyn Fn(i64),
        ) -> anyhow::Result<TurnDispatchOutcome> {
            let start_ns = self.clock.now_ns();
            observer.on_admit(turn.uuid, start_ns, 0);
            if turn.credit_phase == CreditPhase::Warmup {
                let (release, wait) = oneshot::channel();
                assert!(
                    self.pending
                        .borrow_mut()
                        .insert(turn.uuid, release)
                        .is_none()
                );
                self.changed.notify_waiters();
                wait.await?;
            }
            on_first_token(0);
            observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
            Ok(TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
                start_ns,
                end_ns: self.clock.now_ns(),
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: "fixture completion".into(),
                model_response: ModelResponseMetadata::default(),
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: Some(1),
                http: Default::default(),
            })
        }
    }

    fn actual_runner_case(cancel: bool) {
        let mut root = conversation("root", "root", None, &[0.0, 10.0]);
        root.turns[0].api_time_ms = Some(2.0);
        spawn_overlap(&mut root.turns[0], "spawn-child", "root::sa:child", 1.0);
        let mut child = conversation("root", "root::sa:child", Some("root"), &[1.0]);
        child.replay_scope_id = "root::sa:child".into();
        let rows = vec![root, child];
        let snapshot = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at("root", 0.0)
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.members.len(), 1);
        assert_eq!(snapshot.members[0].next_turn_index, 0);
        assert_eq!(
            snapshot.branches[0].disposition,
            aiperf_workloads::agentx::trajectory_snapshot::BranchDisposition::Unborn
        );
        let carrier = new_warmup_handoff_carrier();
        let base = AgenticReplayConfig {
            phase: AgenticPhase::Warmup,
            system_idle_gap_cap_ms: None,
            burst_phase_starts: false,
            benchmark_id: "actual-warmup-cancel".into(),
            cache_bust_target: CacheBustTarget::None,
            trees: Rc::new(build_tree_specs(&rows).unwrap()),
            concurrency: 1,
            lanes: std::sync::Arc::new(AgenticLanePlan {
                lanes: vec![snapshot],
                recycle_roots: vec!["root".into()],
                sampler_draws: 1,
                loop_layout: None,
            }),
            cache_warmup_duration_s: None,
            warmup_requests_per_lane: Some(2),
            max_tokens_override: Some(1),
            warmup_handoff: carrier.clone(),
            root_idle_gap_cap_seconds: None,
        };
        let warmup = Rc::new(AgenticReplayWorkload::new(source(&rows), base.clone()).unwrap());
        let profiling = Rc::new(
            AgenticReplayWorkload::new(
                source(&rows),
                AgenticReplayConfig {
                    phase: AgenticPhase::Profiling,
                    warmup_requests_per_lane: None,
                    max_tokens_override: None,
                    ..base
                },
            )
            .unwrap(),
        );
        let probe = Rc::new(Probe::default());
        let runtimes = Rc::new(RefCell::new(Vec::new()));
        let make_plan = |phase: &'static str, kind: PhaseKind, inner: Rc<AgenticReplayWorkload>| {
            ScheduledPhasePlan::new(
                PhaseConfig::new(
                    phase,
                    kind,
                    StopConfig {
                        total_expected_requests: (kind == PhaseKind::Profiling).then_some(1),
                        ..Default::default()
                    },
                )
                .with_grace_period(GracePeriod::Infinite),
                Rc::new(ObservedWorkload {
                    phase,
                    inner,
                    probe: probe.clone(),
                    runtimes: runtimes.clone(),
                    carrier: carrier.clone(),
                }) as Rc<dyn Workload>,
                ScheduledAncillaryPolicies::default(),
            )
        };
        let plans = vec![
            make_plan("warmup", PhaseKind::Warmup, warmup.clone()),
            make_plan("profiling", PhaseKind::Profiling, profiling),
        ];
        let clock = Rc::new(SimClock::new());
        let dispatcher = Rc::new(BarrierDispatcher {
            clock: clock.clone(),
            probe: probe.clone(),
            pending: RefCell::new(BTreeMap::new()),
            changed: Notify::new(),
        });
        let cancellation = RunCancellation::new();
        let request_cancel = cancellation.clone();
        let task_probe = probe.clone();
        let task_dispatcher = dispatcher.clone();
        let finished = Rc::new(RefCell::new(None));
        let result_slot = finished.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let run = run_scheduled_phases_with_cancellation(
                plans,
                clock,
                task_dispatcher.clone(),
                Rc::new(Observer(task_probe.clone())),
                aiperf_results::metrics::native_report_observer_factory(),
                Some(cancellation),
                None,
            );
            let control = async {
                task_dispatcher.wait_for_warmup_pair().await;
                if cancel {
                    task_probe.events.borrow_mut().push(Event::CancelRequested);
                    request_cancel.cancel();
                } else {
                    task_dispatcher.release_warmup_pair();
                }
            };
            let (run, ()) = tokio::join!(run, control);
            *result_slot.borrow_mut() = Some(run.unwrap());
        });
        assert!(!outcome.deadlocked);
        let report = finished.borrow_mut().take().unwrap();
        let observed_carrier = carrier.lock().unwrap().clone();
        eprintln!(
            "cancel={cancel} events={:?} carrier_after_run={observed_carrier:?} profile_entry_carrier={:?} ledger={:?}",
            probe.events.borrow(),
            probe.profiling_entry_carrier.borrow(),
            warmup.branch_stats_snapshot()
        );
        assert!(dispatcher.pending.borrow().is_empty());
        for (_, runtime) in runtimes.borrow().iter() {
            assert_eq!(runtime.scheduler().task_count(), 0);
            assert_eq!(runtime.active_session_count(), 0);
            assert_eq!(runtime.active_url_index_count(), 0);
            assert_eq!(runtime.session_retire_errors(), 0);
        }
        for stats in &report.phases {
            assert_eq!(stats.in_flight_requests, 0);
            assert_eq!(
                stats.pending_branch_work, 0,
                "native tree-owner brackets must retire"
            );
            assert!(!stats.forced_completion);
            assert!(!stats.cancel_drain_timeout_triggered);
            assert_eq!(stats.stuck_session_slots_released, 0);
        }
        for phase in &report.reports {
            assert_eq!(phase.report.session_retire_errors, 0);
        }
        let events = probe.events.borrow();
        let starts = events
            .iter()
            .filter_map(|event| match event {
                Event::PhaseStarted(phase) => Some(phase.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let drops = events
            .iter()
            .filter_map(|event| match event {
                Event::ExecuteDropped {
                    phase,
                    returned,
                    abort_epoch,
                } => {
                    eprintln!(
                        "execute_drop phase={phase} returned={returned} abort_epoch={abort_epoch}"
                    );
                    Some(*phase)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut discarded = events
            .iter()
            .filter_map(|event| match event {
                Event::NativeDiscard(uuid) => Some(*uuid),
                _ => None,
            })
            .collect::<Vec<_>>();
        discarded.sort_unstable();
        let ledger = warmup.branch_stats_snapshot().unwrap();
        assert_eq!(ledger.children_errored, 0);
        if cancel {
            assert_eq!(starts, ["warmup"]);
            assert_eq!(drops, ["warmup"]);
            assert_eq!(runtimes.borrow().len(), 1);
            assert!(probe.profiling_entry_carrier.borrow().is_none());
            assert!(
                probe
                    .issues
                    .borrow()
                    .iter()
                    .all(|(phase, _)| *phase == "warmup")
            );
            assert_eq!(probe.issues.borrow().len(), 2);
            assert!(
                probe.records.borrow().is_empty(),
                "native phase cancellation must not fabricate records"
            );
            let mut accepted = probe
                .issues
                .borrow()
                .iter()
                .map(|(_, credit)| credit.turn_uuid)
                .collect::<Vec<_>>();
            accepted.sort_unstable();
            assert_eq!(
                discarded, accepted,
                "each accepted native turn is discarded exactly once"
            );
            assert_eq!(report.phases.len(), 1);
            assert!(report.phases[0].was_cancelled);
            assert_eq!(report.phases[0].requests_completed, 0);
            assert_eq!(ledger.children_completed, 0);
            assert!(report.reports.iter().all(|phase| {
                phase
                    .report
                    .turns
                    .iter()
                    .all(|turn| turn.terminal_status != Some(ReplayTerminalStatus::Completed))
            }));
            assert!(runtimes.borrow()[0].1.scheduler().abort_epoch() > 0);
            let request = events
                .iter()
                .position(|event| matches!(event, Event::CancelRequested))
                .unwrap();
            let drop = events
                .iter()
                .position(|event| {
                    matches!(
                        event,
                        Event::ExecuteDropped {
                            phase: "warmup",
                            ..
                        }
                    )
                })
                .unwrap();
            assert!(request < drop);
            // Carrier presence is recorded above, not assumed empty. No factory
            // entry/exit or literal-drop-before-factory ordering is fabricated.
        } else {
            assert_eq!(starts, ["warmup", "profiling"]);
            assert_eq!(drops, ["warmup", "profiling"]);
            assert!(discarded.is_empty());
            let entry = probe.profiling_entry_carrier.borrow();
            let handoff = entry.as_ref().unwrap().as_ref().unwrap();
            assert!(
                handoff.lanes[&0]
                    .members
                    .iter()
                    .any(|member| member.template_id == "root" && member.next_turn_index == 1)
            );
            assert!(
                observed_carrier.is_none(),
                "profiling consumes the clean handoff"
            );
            assert_eq!(report.phases.len(), 2);
            assert!(report.phases.iter().all(|phase| !phase.was_cancelled));
            assert_eq!(probe.issues.borrow().len(), 3);
            assert_eq!(probe.records.borrow().len(), 3);
            assert!(
                probe
                    .records
                    .borrow()
                    .iter()
                    .all(|(_, _, terminal)| *terminal == ReplayTerminalStatus::Completed)
            );
            assert_eq!(ledger.children_completed, 1);
        }
    }

    #[test]
    fn actual_native_warmup_cancel_prevents_profiling_and_fabricated_records() {
        actual_runner_case(true);
    }

    #[test]
    fn actual_native_clean_warmup_handoff_reaches_profiling() {
        actual_runner_case(false);
    }
}

/// Recorded dispatcher for the DAG fail-fast cases: child `a` errors on its
/// only (final) turn after 5 ms; every other turn completes cleanly after
/// 1 ms. Records the conversation id of every dispatched turn.
struct FailFastDispatcher {
    clock: Rc<dyn Clock>,
    dispatched: Rc<std::cell::RefCell<Vec<String>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for FailFastDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.dispatched
            .borrow_mut()
            .push(turn.conversation_id.clone());
        let errors = turn.conversation_id == "a";
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock
            .clone()
            .sleep(if errors { 5_000_000 } else { 1_000_000 })
            .await;
        on_first_token(1_000_000);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error: if errors {
                aiperf_core::model::exchange::measure::observe::CompletionError::Present
            } else {
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent
            },
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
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

/// The held-sibling fixture through the real phase entry point: R's turn 0
/// spawns A (one turn, errors) and three-turn B (recorded at 0/10/20 ms); R's
/// turn 1, recorded at `join_turn_ms`, joins on both. Returns the exported
/// branch snapshot and every dispatched conversation id.
fn run_held_sibling_phase(
    join_turn_ms: f64,
) -> (
    aiperf_core::model::report::report_output::BranchStats,
    Vec<String>,
) {
    let mut root = conversation("root", "root", None, &[0.0, join_turn_ms]);
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "b".into(),
        source_order: 0,
        child_session_ids: vec!["a".into(), "b".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
    });
    root.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: "b".into(),
        child_session_ids: vec!["a".into(), "b".into()],
    });
    let conversations = vec![
        root,
        conversation("root", "a", Some("root"), &[0.0]),
        conversation("root", "b", Some("root"), &[0.0, 10.0, 20.0]),
    ];
    let dispatched = Rc::new(std::cell::RefCell::new(Vec::new()));
    let recorded = dispatched.clone();
    let (workload, _) = run_phase_with_dispatcher(
        &conversations,
        &["root"],
        0.0,
        AgenticPhase::Profiling,
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
        vec!["root".into()],
        move |clock| -> Rc<dyn TurnDispatcher> {
            Rc::new(FailFastDispatcher {
                clock,
                dispatched: recorded,
            })
        },
    );
    let snapshot = workload
        .branch_stats_snapshot()
        .expect("an agentic phase always carries a branch ledger");
    let dispatched = dispatched.borrow().clone();
    (snapshot, dispatched)
}

fn dispatched_turns(dispatched: &[String], conversation: &str) -> usize {
    dispatched.iter().filter(|id| *id == conversation).count()
}

/// `AIPERF_DAG_FAIL_FAST=1` reaches the phase driver: A's final error abandons
/// R (its join turn is never sent), detaches multi-turn B — which still plays
/// all three of its turns — and the exported counter is nonzero. Child-isolated
/// because it sets a process environment variable.
#[test]
fn dag_fail_fast_env_opt_in_reaches_the_phase_driver() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_fail_fast_env_opt_in_reaches_the_phase_driver"
        ),
        &[("AIPERF_DAG_FAIL_FAST", Some("1"))],
    ) {
        return;
    }
    // R's join turn is recorded after B's last turn, so no B turn is
    // replay-ordered behind it.
    let (snapshot, dispatched) = run_held_sibling_phase(30.0);
    let context = format!("{snapshot:?} dispatched={dispatched:?}");
    assert_eq!(snapshot.parents_failed_due_to_child_error, 1, "{context}");
    assert_eq!(snapshot.children_spawned, 2, "{context}");
    assert_eq!(snapshot.children_errored, 1, "{context}");
    assert_eq!(snapshot.children_completed, 0, "B is detached: {context}");
    assert_eq!(snapshot.children_truncated, 0, "{context}");
    assert_eq!(snapshot.parents_suspended, 1, "{context}");
    assert_eq!(snapshot.parents_resumed, 0, "R never resumes: {context}");
    assert_eq!(dispatched_turns(&dispatched, "root"), 1, "{context}");
    assert_eq!(dispatched_turns(&dispatched, "a"), 1, "{context}");
    assert_eq!(
        dispatched_turns(&dispatched, "b"),
        3,
        "the detached sibling keeps replaying its trajectory: {context}"
    );
}

/// The control: with `AIPERF_DAG_FAIL_FAST` unset the same fixture takes the
/// ordinary child-done join path and R resumes after B.
#[test]
fn dag_fail_fast_env_unset_keeps_the_ordinary_join_path() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_fail_fast_env_unset_keeps_the_ordinary_join_path"
        ),
        &[("AIPERF_DAG_FAIL_FAST", None)],
    ) {
        return;
    }
    // R's join turn is recorded after B's last turn, so no B turn is
    // replay-ordered behind it.
    let (snapshot, dispatched) = run_held_sibling_phase(30.0);
    let context = format!("{snapshot:?} dispatched={dispatched:?}");
    assert_eq!(snapshot.parents_failed_due_to_child_error, 0, "{context}");
    assert_eq!(snapshot.children_errored, 1, "{context}");
    assert_eq!(snapshot.children_completed, 1, "{context}");
    assert_eq!(snapshot.children_truncated, 0, "{context}");
    assert_eq!(snapshot.parents_suspended, 1, "{context}");
    assert_eq!(snapshot.parents_resumed, 1, "{context}");
    assert_eq!(dispatched_turns(&dispatched, "root"), 2, "{context}");
    assert_eq!(dispatched_turns(&dispatched, "b"), 3, "{context}");
}

/// The opt-in with R's join turn recorded at 10 ms, BEFORE B's 20 ms turn:
/// the replay gate orders B's last turn behind R's join turn, which the
/// cascade abandoned and which is therefore never issued. B stalls after two
/// turns until the phase ends — and the phase-end settlement must not count
/// the detached B as truncated (the oracle's popped `_child_to_join` entry
/// makes `on_child_stopped` return early).
#[test]
fn dag_fail_fast_stalled_detached_orphan_is_not_truncated_at_phase_end() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_fail_fast_stalled_detached_orphan_is_not_truncated_at_phase_end"
        ),
        &[("AIPERF_DAG_FAIL_FAST", Some("1"))],
    ) {
        return;
    }
    let (snapshot, dispatched) = run_held_sibling_phase(10.0);
    let context = format!("{snapshot:?} dispatched={dispatched:?}");
    assert_eq!(snapshot.parents_failed_due_to_child_error, 1, "{context}");
    assert_eq!(snapshot.children_errored, 1, "{context}");
    assert_eq!(snapshot.children_completed, 0, "{context}");
    assert_eq!(
        snapshot.children_truncated, 0,
        "the detached orphan is not truncated: {context}"
    );
    assert_eq!(snapshot.parents_resumed, 0, "{context}");
    assert_eq!(dispatched_turns(&dispatched, "root"), 1, "{context}");
    assert_eq!(
        dispatched_turns(&dispatched, "b"),
        2,
        "B's gate-ordered last turn never issues: {context}"
    );
}

/// An unrecognized `AIPERF_DAG_FAIL_FAST` value fails the workload before any
/// phase runs, naming the variable, as the oracle's settings validation
/// rejects it; a typo must not silently run the strict policy off.
#[test]
fn dag_fail_fast_env_unrecognized_value_fails_the_run() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_fail_fast_env_unrecognized_value_fails_the_run"
        ),
        &[("AIPERF_DAG_FAIL_FAST", Some("enabled"))],
    ) {
        return;
    }
    let conversations = vec![conversation("root", "root", None, &[0.0, 10.0])];
    let Err(error) = build_workload(
        &conversations,
        &["root"],
        0.0,
        AgenticPhase::Profiling,
        vec!["root".into()],
    ) else {
        panic!("an unrecognized AIPERF_DAG_FAIL_FAST value must fail the run");
    };
    let message = format!("{error:#}");
    assert!(message.contains("AIPERF_DAG_FAIL_FAST"), "{message}");
    assert!(message.contains("enabled"), "{message}");
}

/// Per-conversation dispatch counts shared with the test body.
#[derive(Clone, Default)]
struct DispatchCounts(Rc<std::cell::RefCell<std::collections::BTreeMap<String, usize>>>);

/// Deterministic dispatcher identical to [`SimDispatcher`] but recording each
/// conversation dispatch, so a finite pass can prove each root ran once.
struct CountingDispatcher {
    clock: Rc<dyn Clock>,
    counts: DispatchCounts,
}

#[async_trait(?Send)]
impl TurnDispatcher for CountingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        *self
            .counts
            .0
            .borrow_mut()
            .entry(turn.conversation_id.to_string())
            .or_default() += 1;
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        let pause = if turn.conversation_id == "child" {
            20_000_000
        } else {
            1_000_000
        };
        self.clock.clone().sleep(pause).await;
        on_first_token(1_000_000);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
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

/// Build a profiling workload from an already-selected lane plan.
fn build_workload_from_lanes(
    conversations: &[ReconstructedConversation],
    lanes: AgenticLanePlan,
) -> anyhow::Result<AgenticReplayWorkload> {
    let concurrency = lanes.lanes.len();
    AgenticReplayWorkload::new(
        source(conversations),
        AgenticReplayConfig {
            phase: AgenticPhase::Profiling,
            system_idle_gap_cap_ms: None,
            burst_phase_starts: false,
            benchmark_id: "finite".into(),
            cache_bust_target: CacheBustTarget::None,
            trees: Rc::new(build_tree_specs(conversations).unwrap()),
            concurrency,
            lanes: std::sync::Arc::new(lanes),
            cache_warmup_duration_s: None,
            warmup_requests_per_lane: None,
            max_tokens_override: None,
            warmup_handoff: new_warmup_handoff_carrier(),
            root_idle_gap_cap_seconds: None,
        },
    )
}

/// Finite lifecycle under the SimClock: the production finite selector
/// runs each distinct root once at its recorded turn 0, publishes no recycle
/// roots, and the phase drains only after the spawned descendant completes.
#[test]
fn finite_pass_dispatches_each_root_once_and_drains_descendants() {
    let mut root = conversation("root", "root", None, &[0.0, 150.0]);
    spawn_overlap(&mut root.turns[0], "b", "child", 0.0);
    join_on(&mut root.turns[1], "b", "child");
    root.turns[1].api_time_ms = Some(100.0);
    let conversations = vec![
        root,
        conversation("root", "child", Some("root"), &[0.0, 100.0, 200.0]),
        conversation("anchor", "anchor", None, &[0.0, 105.0]),
    ];
    let selected = aiperf_workloads::agentx::weka_dataset::select_finite_trajectory_lanes(
        &conversations,
        &aiperf_workloads::agentx::weka_dataset::TrajectoryLaneOptions {
            concurrency: 2,
            base_seed: 7,
            start_min_ratio: 0.0,
            start_max_ratio: 1.0,
            allow_dataset_wrap: false,
            cache_bust_enabled: false,
            expected_num_sessions: None,
            full_pass: false,
            total_expected_requests: None,
            expected_duration_sec: None,
        },
    )
    .unwrap();
    assert!(
        selected.recycle_roots.is_empty(),
        "finite selection publishes no recycle roots"
    );
    assert_eq!(selected.lanes.len(), 2);
    let lanes = AgenticLanePlan {
        lanes: selected.lanes,
        recycle_roots: selected.recycle_roots,
        sampler_draws: selected.sampler_draws,
        loop_layout: selected.loop_layout,
    };
    let workload = Rc::new(build_workload_from_lanes(&conversations, lanes).unwrap());
    let clock = Rc::new(SimClock::new());
    let counts = DispatchCounts::default();
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(CountingDispatcher {
        clock: clock.clone(),
        counts: counts.clone(),
    });
    let observer: Rc<dyn aiperf_workloads::timing::PhaseObserver> = Rc::new(NoopPhaseObserver);
    let config_phase = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        StopConfig {
            expected_num_sessions: Some(2),
            ..StopConfig::default()
        },
    )
    .with_grace_period(GracePeriod::Infinite)
    .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(
        config_phase,
        workload.clone() as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_additional_observers(Vec::new());
    let outcome = drive_sim(clock.clone(), move |_h| async move {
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
    assert!(!outcome.deadlocked, "the finite phase must drain");
    {
        let counts = counts.0.borrow();
        assert_eq!(
            counts.get("root"),
            Some(&2),
            "root dispatched its two authored turns exactly once (no recycle)"
        );
        assert_eq!(
            counts.get("anchor"),
            Some(&2),
            "the second root dispatched exactly once"
        );
        assert!(
            counts.get("child").copied().unwrap_or(0) >= 1,
            "the spawned descendant dispatched"
        );
    }
    let stats = workload.branch_stats_snapshot().unwrap();
    assert_eq!(stats.children_spawned, 1);
    assert_eq!(stats.children_completed, 1);
    assert_eq!(stats.children_errored, 0);
    assert_eq!(stats.children_truncated, 0);
}
