// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Warmup-pressure quota recycle/handoff lifecycle at the canonical phase seam.
//!
//! Pins the pinned-oracle contract for a lane whose tree drains exactly at its
//! pressure quota BEFORE the phase-wide budget latch: the lane still draws the
//! next sampler root at drain time, the fresh root's first turn defers at
//! quota admission, and the handoff carries it at original cursor 0 (oracle
//! `_dispatch_recycled_on_lane` + `_admit_cache_warmup_turn` DEFER retention at pin e4bb2f83), so profiling resumes
//! it from turn 0 and consumes no refill draw. The negative half pins the other
//! boundary: a drain after the all-lanes budget latch draws nothing, and the
//! emptied lane draws its next root only at the profiling refill.

#[path = "gate_release_reentry_tests.rs"]
mod gate_release_reentry_tests;
#[path = "initial_pressure_context_tests.rs"]
mod initial_pressure_context_tests;
#[path = "paired_credit_return_tests.rs"]
mod paired_credit_return_tests;
#[path = "pressure_ready_registration_tests.rs"]
mod pressure_ready_registration_tests;
#[path = "rootless_pressure_frontier_tests.rs"]
mod rootless_pressure_frontier_tests;
#[path = "warmup_overflow_handoff_tests.rs"]
mod warmup_overflow_handoff_tests;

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
use {
    crate::agentx::loader::JoinPrerequisite, crate::agentx::loader::ReconstructedConversation,
    crate::agentx::loader::ReconstructedTurn, crate::agentx::loader::SpawnBranch,
};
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

/// Records every issued `(conversation_id, turn_index)` and answers it after a
/// 1ms virtual round trip with a clean, non-overflowing completion.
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
    phase: crate::timing::Phase,
) -> Rc<ScheduledRuntime> {
    crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        dispatcher,
        StopConfig::default(),
        false,
        phase,
    )
}

fn turn(timestamp_ms: f64, delay_ms: Option<f64>, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms,
        api_time_ms: Some(1.0),
        source_trace_id: "quota-recycle-source".into(),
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
            .map(|(index, ts)| turn(*ts, None, &format!("{id} q{index}")))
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

fn config(
    rows: &[ReconstructedConversation],
    lane_roots: &[&str],
    recycle_root: &str,
    phase: AgenticPhase,
    quota: Option<u32>,
    carrier: super::super::WarmupHandoffCarrier,
) -> AgenticReplayConfig {
    let index = CanonicalTraceIndex::build(rows).unwrap();
    let lanes = lane_roots
        .iter()
        .map(|root| index.snapshot_at(root, 0.0).unwrap().unwrap())
        .collect();
    AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "quota-recycle-handoff".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: lane_roots.len(),
        lanes: Arc::new(AgenticLanePlan {
            lanes,
            recycle_roots: vec![recycle_root.into()],
            sampler_draws: lane_roots.len() as u64,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: quota,
        max_tokens_override: None,
        warmup_handoff: carrier,
        root_idle_gap_cap_seconds: None,
    }
}

/// Add independent pre-snapshot history for two primed streams without
/// pre-spawning the peer/child streams whose later callback order is tested.
/// The two streams do not impose a pressure send limit.
fn add_primed_pressure_seed(rows: &mut Vec<ReconstructedConversation>, root: &str) -> String {
    let seed = format!("{root}::sa:pressure-seed");
    for row in rows
        .iter_mut()
        .filter(|row| row.session_id == root || row.parent_conversation_id.is_some())
    {
        for turn in &mut row.turns {
            turn.timestamp_ms = turn.timestamp_ms.map(|time| time + 10.0);
            for branch in &mut turn.spawn_branch {
                branch.start_timestamp_ms = branch.start_timestamp_ms.map(|time| time + 10.0);
                // Only the root gained a branch. Descendants keep their own
                // contiguous parent-local ordinal space.
                if row.session_id == root {
                    branch.source_order += 1;
                }
            }
        }
    }
    let mut primer = turn(0.0, None, "pressure root primer");
    primer.spawn_branch.push(SpawnBranch {
        branch_id: "pressure-seed".into(),
        source_order: 0,
        child_session_ids: vec![seed.clone()],
        background: true,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
    });
    rows.iter_mut()
        .find(|row| row.session_id == root)
        .unwrap()
        .turns
        .insert(0, primer);
    rows.push(conversation(&seed, &seed, Some(root), &[0.0, 6.0]));
    seed
}

/// Select the actual root/seed snapshot: both primers have cursor one, while
/// the original post-snapshot branches remain unborn.
fn use_two_primed_pressure_streams(
    cfg: &mut AgenticReplayConfig,
    rows: &[ReconstructedConversation],
    root: &str,
) {
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at(root, 5.0)
        .unwrap()
        .unwrap();
    assert_eq!(
        snapshot
            .members
            .iter()
            .filter(|member| member.next_turn_index > 0 && !member.waiting_on_children)
            .count(),
        2
    );
    Arc::make_mut(&mut cfg.lanes).lanes = vec![snapshot];
}

/// Observe the synchronous issue seam, not asynchronously polled HTTP/backend
/// dispatch order (the recorded global dispatch index has the same authority).
#[derive(Default)]
struct InitialPressureIssueOrder(RefCell<Vec<(String, usize)>>);

#[async_trait(?Send)]
impl aiperf_core::model::exchange::dispatch::TurnRecordProcessor for InitialPressureIssueOrder {
    fn on_issue(&self, credit: &aiperf_core::model::exchange::credit::IssuedCredit) {
        self.0
            .borrow_mut()
            .push((credit.conversation_id.clone(), credit.turn_index));
    }

    async fn process(
        &self,
        _: &aiperf_core::model::exchange::credit::IssuedCredit,
        _: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Pinned e4bb oracle source control: a rootless snapshot at t*=7.5 has
/// A0/B0/F1 in source order and one free F0 primer. Initial pressure admits
/// A0/B0 before F1; quota two therefore retains F1, not A0. The open-quota
/// neighbor pins the complete order without relying only on missing members.
fn initial_pressure_snapshot_order_case(quota: u32) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let issue_order = Rc::new(InitialPressureIssueOrder::default());
        runtime.add_record_processor(issue_order.clone());
        let mut root = conversation("R", "R", None, &[0.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "R:spawn".into(),
            source_order: 0,
            child_session_ids: vec!["A".into(), "B".into(), "F".into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(0.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation("R", "A", Some("R"), &[10.0, 20.0, 30.0]),
            conversation("R", "B", Some("R"), &[10.0, 20.0, 30.0]),
            conversation("R", "F", Some("R"), &[0.0, 10.0, 20.0, 30.0]),
        ];
        let carrier = new_warmup_handoff_carrier();
        let mut cfg = config(
            &rows,
            &["R"],
            "R",
            AgenticPhase::Warmup,
            Some(quota),
            carrier.clone(),
        );
        let snapshot = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at("R", 7.5)
            .unwrap()
            .unwrap();
        assert_eq!(
            snapshot
                .members
                .iter()
                .map(|member| (member.template_id.as_str(), member.next_turn_index))
                .collect::<Vec<_>>(),
            vec![("A", 0), ("B", 0), ("F", 1)],
        );
        let mut plan = (*cfg.lanes).clone();
        plan.lanes[0] = snapshot;
        cfg.lanes = Arc::new(plan);
        let ledger = Rc::new(RefCell::new(None));
        let task_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &ledger,
                false,
            )
            .await
        });
        ready_until(|| dispatcher.has("F", 0)).await;
        assert_eq!(issue_order.0.borrow().as_slice(), &[("F".to_owned(), 0)]);
        dispatcher.release("F", 0);
        // The primer count does not cap pressure sends. Hold the complete
        // quota-admitted source prefix concurrently before returning any turn.
        ready_until(|| {
            issue_order.0.borrow().len() == quota as usize + 1
                && dispatcher.pending.borrow().len() == quota as usize
        })
        .await;
        let issued_at_boundary = issue_order.0.borrow().clone();
        let pending = dispatcher
            .pending
            .borrow()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for (conversation, turn) in pending {
            dispatcher.release(&conversation, turn);
        }
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(
            runtime.admission_state().total_session_turns,
            runtime.admission_state().root_requests_sent,
        );
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        let mut expected: Vec<(String, usize)> =
            vec![("F".into(), 0), ("A".into(), 0), ("B".into(), 0)];
        if quota == 3 {
            expected.push(("F".into(), 1));
        }
        // Compare only after every genuinely admitted request and owner has
        // settled, so the expected RED baseline leaves no held dispatches.
        assert_eq!(
            issued_at_boundary, expected,
            "initial pressure preserves source admission order before quota closes",
        );
        assert_eq!(issue_order.0.borrow().len(), expected.len());
        let handoff = carrier.lock().unwrap().clone().unwrap();
        let lane = &handoff.lanes[&0];
        let f = lane
            .members
            .iter()
            .find(|member| member.template_id == "F")
            .unwrap();
        assert_eq!(f.next_turn_index, if quota == 2 { 1 } else { 2 });
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn initial_pressure_source_order_selects_last_quota_members() {
    initial_pressure_snapshot_order_case(2);
}

#[test]
fn initial_pressure_source_order_with_open_credit() {
    initial_pressure_snapshot_order_case(3);
}

/// A lane whose tree drains exactly at its pressure quota while another lane is
/// still below quota (the budget latch never arms) must recycle at drain time:
/// the drawn root's first turn defers at admission and the handoff carries it
/// at cursor 0, so the profiling phase resumes it without a refill draw.
#[test]
fn at_quota_drain_before_budget_latch_recycles_and_hands_off_fresh_root() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            log: Rc::new(RefCell::new(Vec::new())),
        });
        let runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        // Lane 1's root resumes at turn 1 (its snapshot t* is past the
        // declaring turn 0), parked on a join whose FORK child never
        // terminates: the child's only recorded turn sits at the i64 clock
        // horizon, so its dispatch parks as an uncounted observer (no idle
        // cap is configured) and it never issues. Lane 1 admits nothing
        // against its pressure quota and the all-lanes budget latch never
        // arms.
        let mut lane_b = conversation("laneB", "laneB", None, &[0.0, 10.0]);
        lane_b.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "br:kid".into(),
            source_order: 0,
            child_session_ids: vec!["laneB::kid".into()],
            background: false,
            mode_fork: true,
            start_timestamp_ms: Some(100.0),
            overlaps_parent_issue: false,
        });
        lane_b.turns[1].join_prerequisite.push(JoinPrerequisite {
            branch_id: "br:kid".into(),
            child_session_ids: vec!["laneB::kid".into()],
        });
        let mut pool_c = conversation("poolC", "poolC", None, &[0.0, 1_000_000_000.0]);
        // Keep the recycled root's continuation parked far in the future so the
        // profiling half stays inside its first turn until the assertions run.
        pool_c.turns[1].delay_ms = Some(1_000_000_000.0);
        let rows = vec![
            conversation("laneA", "laneA", None, &[0.0, 10.0]),
            lane_b,
            conversation("laneB", "laneB::kid", Some("laneB"), &[1e13]),
            pool_c,
        ];
        let carrier = new_warmup_handoff_carrier();
        let mut warmup_cfg = config(
            &rows,
            &["laneA", "laneB"],
            "poolC",
            AgenticPhase::Warmup,
            Some(2),
            carrier.clone(),
        );
        // Resume lane 1's root at turn 1: its snapshot t* sits past the
        // declaring turn 0, so the recorded prefix covers the declaration.
        let mut plan = (*warmup_cfg.lanes).clone();
        plan.lanes[1] = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at("laneB", 5.0)
            .unwrap()
            .unwrap();
        warmup_cfg.lanes = Arc::new(plan);
        let source = Rc::new(RefCell::new(build_source(&rows)));
        let ledger_slot = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            runtime.clone(),
            source.clone(),
            &warmup_cfg,
            None,
            &ledger_slot,
            false,
        )
        .await
        .unwrap();

        // Lane B issued only its quota-free baseline primer (turn 0, before
        // the pressure pass); lane A issued exactly its two turns (the second
        // drains the tree at quota); the recycled root never issued.
        assert_eq!(
            dispatcher.log.borrow().as_slice(),
            &[
                ("laneB".to_string(), 0),
                ("laneA".to_string(), 0),
                ("laneA".to_string(), 1),
            ],
            "lane B's quota-free primer, then only lane A's pressure turns"
        );
        let handoff = carrier
            .lock()
            .unwrap()
            .clone()
            .expect("warmup handoff published");
        assert_eq!(
            handoff.recycle_draws, 1,
            "the at-quota pre-latch drain drew the next sampler root"
        );
        let lane0 = &handoff.lanes[&0];
        assert_eq!(lane0.root_template, "poolC");
        assert_eq!(lane0.members.len(), 1);
        assert_eq!(
            lane0.members[0].next_turn_index, 0,
            "the deferred fresh root rides the handoff at cursor 0"
        );
        let lane1 = &handoff.lanes[&1];
        assert_eq!(lane1.root_template, "laneB");
        // The root rides the handoff parked at its join turn; the horizon-
        // parked child rides it live at cursor 0.
        assert_eq!(lane1.members.len(), 2);
        assert_eq!(
            lane1.members[0].next_turn_index, 1,
            "lane B's root rides the handoff parked at its join turn"
        );
        assert!(lane1.members[0].waiting_on_children);
        assert_eq!(lane1.members[1].template_id, "laneB::kid");
        assert_eq!(lane1.members[1].next_turn_index, 0);

        // Profiling resumes the handed-off root from turn 0 and draws nothing.
        let profiling_cfg = config(
            &rows,
            &["laneA", "laneB"],
            "poolC",
            AgenticPhase::Profiling,
            None,
            carrier.clone(),
        );
        let driver_slot = Rc::new(RefCell::new(None));
        let slot_in_task = driver_slot.clone();
        // Match production's per-phase source/runtime ownership: warmup's
        // cached sessions already advanced beyond the retained resume cursor.
        let profiling_runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Profiling,
        );
        let profiling_source = Rc::new(RefCell::new(build_source(&rows)));
        let profiling_ledger = Rc::new(RefCell::new(None));
        let task_runtime = profiling_runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_profiling(
                task_runtime,
                profiling_source,
                &profiling_cfg,
                None,
                &profiling_ledger,
                &slot_in_task,
                crate::phase_decision::agentic_replay::phase::prepare_profiling(
                    &profiling_cfg,
                    aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
                )
                .unwrap(),
                false,
            )
            .await
        });
        for _ in 0..100 {
            if dispatcher.log.borrow().len() >= 4 {
                break;
            }
            runtime_clock.clone().sleep(MS).await;
        }
        assert!(
            dispatcher.log.borrow().len() >= 4,
            "profiling did not resume the retained root within 100ms: {:?}",
            dispatcher.log.borrow()
        );
        assert_eq!(
            dispatcher.log.borrow()[3],
            ("poolC".to_string(), 0),
            "profiling replays the deferred handoff root from turn 0"
        );
        {
            let slot = driver_slot.borrow();
            let driver: &Rc<Driver> = slot.as_ref().expect("driver installed before dispatch");
            assert_eq!(
                driver.book().borrow().recycle_draws,
                1,
                "profiling refill drew nothing: the handoff carried the root"
            );
        }
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let driver = driver_slot.borrow_mut().take().unwrap();
        driver.complete_phase();
        profiling_runtime.cancel_outstanding_credits();
        profiling_runtime.scheduler().cancel_all();
        profiling_runtime.scheduler().wait_idle().await;
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

/// Once every lane reached its pressure quota (the budget latch), a drain must
/// not consume a sampler draw; the emptied lane draws its next root only at the
/// profiling refill.
#[test]
fn post_latch_drain_draws_nothing_and_refill_waits_for_profiling() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            log: Rc::new(RefCell::new(Vec::new())),
        });
        let runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut pool_n = conversation("poolN", "poolN", None, &[0.0, 1_000_000_000.0]);
        pool_n.turns[1].delay_ms = Some(1_000_000_000.0);
        let rows = vec![
            conversation("negA", "negA", None, &[0.0]),
            conversation("negB", "negB", None, &[0.0]),
            pool_n,
        ];
        let carrier = new_warmup_handoff_carrier();
        let warmup_cfg = config(
            &rows,
            &["negA", "negB"],
            "poolN",
            AgenticPhase::Warmup,
            Some(1),
            carrier.clone(),
        );
        let source = Rc::new(RefCell::new(build_source(&rows)));
        let ledger_slot = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            runtime.clone(),
            source.clone(),
            &warmup_cfg,
            None,
            &ledger_slot,
            false,
        )
        .await
        .unwrap();

        // Both single-turn roots issued their only turn; the second admission
        // completed the all-lanes budget, so both drains landed post-latch.
        assert_eq!(
            dispatcher.log.borrow().as_slice(),
            &[("negA".to_string(), 0), ("negB".to_string(), 0)],
        );
        let handoff = carrier
            .lock()
            .unwrap()
            .clone()
            .expect("warmup handoff published");
        assert_eq!(
            handoff.recycle_draws, 0,
            "post-latch drains must not consume sampler draws"
        );
        assert!(handoff.lanes[&0].members.is_empty());
        assert!(handoff.lanes[&1].members.is_empty());

        // Both emptied lanes draw their refill roots only inside profiling.
        let profiling_cfg = config(
            &rows,
            &["negA", "negB"],
            "poolN",
            AgenticPhase::Profiling,
            None,
            carrier.clone(),
        );
        let driver_slot = Rc::new(RefCell::new(None));
        let slot_in_task = driver_slot.clone();
        // Match production's per-phase source/runtime ownership: warmup's
        // cached sessions already advanced beyond the retained resume cursor.
        let profiling_runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Profiling,
        );
        let profiling_source = Rc::new(RefCell::new(build_source(&rows)));
        let profiling_ledger = Rc::new(RefCell::new(None));
        let task_runtime = profiling_runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_profiling(
                task_runtime,
                profiling_source,
                &profiling_cfg,
                None,
                &profiling_ledger,
                &slot_in_task,
                crate::phase_decision::agentic_replay::phase::prepare_profiling(
                    &profiling_cfg,
                    aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
                )
                .unwrap(),
                false,
            )
            .await
        });
        for _ in 0..100 {
            if dispatcher.log.borrow().len() >= 4 {
                break;
            }
            runtime_clock.clone().sleep(MS).await;
        }
        assert!(
            dispatcher.log.borrow().len() >= 4,
            "profiling did not refill both lanes within 100ms: {:?}",
            dispatcher.log.borrow()
        );
        assert_eq!(
            dispatcher.log.borrow()[2..],
            [("poolN".to_string(), 0), ("poolN".to_string(), 0)],
        );
        {
            let slot = driver_slot.borrow();
            let driver: &Rc<Driver> = slot.as_ref().expect("driver installed before dispatch");
            assert_eq!(
                driver.book().borrow().recycle_draws,
                2,
                "both emptied lanes drew their next root at the profiling refill"
            );
        }
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let driver = driver_slot.borrow_mut().take().unwrap();
        driver.complete_phase();
        profiling_runtime.cancel_outstanding_credits();
        profiling_runtime.scheduler().cancel_all();
        profiling_runtime.scheduler().wait_idle().await;
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

struct BarrierRecorder {
    clock: Rc<dyn Clock>,
    pending: RefCell<std::collections::BTreeMap<(String, usize), tokio::sync::oneshot::Sender<()>>>,
    issued: RefCell<Vec<(String, usize)>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for BarrierRecorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let key = (turn.conversation_id.clone(), turn.turn_index);
        let (release, wait) = tokio::sync::oneshot::channel();
        assert!(
            self.pending
                .borrow_mut()
                .insert(key.clone(), release)
                .is_none()
        );
        self.issued.borrow_mut().push(key);
        let start_ns = self.clock.now_ns();
        wait.await
            .map_err(|_| anyhow::anyhow!("completion barrier dropped"))?;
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

impl BarrierRecorder {
    fn release(&self, conversation: &str, turn: usize) {
        self.pending
            .borrow_mut()
            .remove(&(conversation.to_owned(), turn))
            .expect("release only a genuinely dispatched turn")
            .send(())
            .expect("dispatcher still awaits its completion barrier");
    }

    fn has(&self, conversation: &str, turn: usize) -> bool {
        self.pending
            .borrow()
            .contains_key(&(conversation.to_owned(), turn))
    }
}

async fn ready_until(predicate: impl Fn() -> bool) {
    for _ in 0..1000 {
        if predicate() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("production dispatch/callback did not reach the expected ready frontier");
}

fn assert_quota_counter(driver: &Driver) {
    let limit = driver.cfg.quota_per_lane.unwrap();
    let book = driver.book.borrow();
    let used = driver.quota_used.borrow();
    let pending = book
        .lanes
        .iter()
        .enumerate()
        .filter(|(lane, instance)| {
            instance.is_some() && used.get(lane).copied().unwrap_or(0) < limit
        })
        .count();
    assert_eq!(driver.quota_pending_lanes.get(), pending);
}

#[test]
fn quota_counter_matches_lane_scan_through_admissions_and_latched_deferrals() {
    for quota in [0, 1, 10] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let rows = vec![conversation("A", "A", None, &[0.0, 1.0])];
            let cfg = config(
                &rows,
                &["A", "A", "A"],
                "A",
                AgenticPhase::Warmup,
                Some(quota),
                new_warmup_handoff_carrier(),
            );
            let (shapes, by_root) =
                crate::phase_decision::agentic_replay::phase::build_shapes(&cfg.trees).unwrap();
            let mut book =
                crate::phase_decision::agentic_replay::instance::InstanceBook::realize_plan(
                    &cfg.lanes,
                    &shapes,
                    &by_root,
                    cfg.benchmark_id.clone(),
                    cfg.cache_bust_target,
                    aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
                )
                .unwrap();
            book.lanes[1] = None;
            let dispatcher = Rc::new(Recorder {
                clock: runtime_clock.clone(),
                log: Rc::new(RefCell::new(Vec::new())),
            });
            let gate =
                super::prepare_replay_gate(&book, super::prepare_predecessors(&shapes), None, true)
                    .unwrap();
            let driver = Driver::new(
                build_runtime(runtime_clock, dispatcher, crate::timing::Phase::Warmup),
                Rc::new(RefCell::new(build_source(&rows))),
                Rc::new(RefCell::new(book)),
                Rc::new(shapes),
                cfg.lanes.clone(),
                None,
                super::DriveConfig {
                    phase: AgenticPhase::Warmup,
                    priming: false,
                    chain: true,
                    zero_idle: true,
                    build_options: Default::default(),
                    quota_per_lane: Some(quota),
                    recycle_on_drain: true,
                    gate_active: true,
                    fail_fast: false,
                },
                Rc::new(RefCell::new(Default::default())),
                gate,
            );
            assert_quota_counter(&driver);
            assert!(!driver.quota_budget_latched.get());
            driver.open_leases();
            if quota == 0 {
                driver.schedule_member(0, 0, driver.runtime.now_ns());
                driver.runtime.scheduler().wait_idle().await;
                assert!(driver.quota_budget_latched.get());
                assert!(driver.quota_used.borrow().is_empty());
            } else {
                driver.recycle_lane(1);
                assert_eq!(driver.quota_pending_lanes.get(), 3);
                assert_quota_counter(&driver);
                driver.runtime.scheduler().wait_idle().await;
                assert_eq!(driver.quota_used.borrow().get(&1), Some(&quota));
                assert_eq!(driver.quota_pending_lanes.get(), 2);
                assert_quota_counter(&driver);
                assert!(!driver.quota_budget_latched.get());
            }
            for round in 0..quota {
                let order = if round % 2 == 0 { [0, 2] } else { [2, 0] };
                for lane in order {
                    driver.charge_quota(lane, quota);
                    assert_quota_counter(&driver);
                    assert_eq!(
                        driver.quota_budget_latched.get(),
                        driver.quota_pending_lanes.get() == 0
                    );
                }
            }
            for _ in 0..16 {
                driver.latch_quota_budget();
                assert_quota_counter(&driver);
                assert!(driver.quota_budget_latched.get());
            }
            let probe = crate::agentx::replay_gate::ReplayTurn::new(
                "quota-counter-probe",
                "unconstrained",
                0,
            );
            let mut gate = driver.gate.borrow_mut();
            let released = gate.released().len();
            gate.submit(probe.clone()).unwrap();
            assert_eq!(gate.released().len(), released);
            assert_eq!(gate.pending_turns("quota-counter-probe"), vec![probe]);
            drop(gate);
            driver.close_leases();
        });
        assert!(!outcome.deadlocked);
    }
}

fn pressure_return_order_case(open_budget: bool) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut rows = vec![
            conversation("A", "A", None, &[0.0, 1.0]),
            conversation("B", "B", None, &[0.0, 1.0, 2.0]),
        ];
        let roots = if open_budget {
            rows.push(conversation("C", "C", None, &[0.0, 1.0, 2.0]));
            vec!["A", "B", "C"]
        } else {
            vec!["A", "B"]
        };
        rows.push(conversation("POOL", "POOL", None, &[0.0, 1.0, 2.0]));
        let cfg = config(
            &rows,
            &roots,
            "POOL",
            AgenticPhase::Warmup,
            Some(2),
            new_warmup_handoff_carrier(),
        );
        let (shapes, by_root) =
            crate::phase_decision::agentic_replay::phase::build_shapes(&cfg.trees).unwrap();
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
        crate::phase_decision::agentic_replay::phase::register_phase_members(
            &book, &shapes, &ledger,
        );
        let gate = super::prepare_replay_gate(
            &book.borrow(),
            super::prepare_predecessors(&shapes),
            None,
            true,
        )
        .unwrap();
        let driver = Driver::new(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            book,
            Rc::new(shapes),
            cfg.lanes.clone(),
            None,
            super::DriveConfig {
                phase: AgenticPhase::Warmup,
                priming: false,
                chain: true,
                zero_idle: true,
                build_options: aiperf_core::dispatch::turn::TurnBuildOptions::default(),
                quota_per_lane: Some(2),
                recycle_on_drain: true,
                gate_active: true,
                fail_fast: false,
            },
            ledger,
            gate,
        );
        driver.open_leases();
        assert_quota_counter(&driver);
        for lane in 0..roots.len() {
            driver.schedule_member(lane, 0, runtime.now_ns());
        }
        ready_until(|| {
            dispatcher.pending.borrow().len() == roots.len()
                && runtime.scheduler().task_count() == roots.len()
        })
        .await;
        dispatcher.release("A", 0);
        ready_until(|| {
            dispatcher.has("A", 1)
                && dispatcher.has("B", 0)
                && runtime.scheduler().task_count() == roots.len()
        })
        .await;
        // Both actual dispatcher futures are already pending. Wake A's
        // final and B's nonfinal return in the same local ready batch.
        dispatcher.release("A", 1);
        dispatcher.release("B", 0);
        let held = if open_budget { 2 } else { 1 };
        ready_until(|| {
            dispatcher.has("B", 1)
                && dispatcher.pending.borrow().len() == held
                && runtime.scheduler().task_count() == held
        })
        .await;
        let paired_draws = driver.book().borrow().recycle_draws;
        let paired_frontier = {
            let book = driver.book().borrow();
            book.lanes[0].as_ref().map(|instance| {
                (
                    instance.root_template.clone(),
                    instance.members[0].next_index,
                )
            })
        };
        assert_quota_counter(&driver);
        let paired_latched = driver.quota_budget_latched.get();
        let paired_issued = dispatcher.issued.borrow().clone();
        // Settle all remaining genuine wire credits before checking the
        // witness, so the expected RED result leaves no request tasks live.
        for _ in 0..20 {
            let pending = dispatcher
                .pending
                .borrow()
                .keys()
                .cloned()
                .collect::<Vec<_>>();
            for (conversation, turn) in pending {
                dispatcher.release(&conversation, turn);
            }
            for _ in 0..100 {
                tokio::task::yield_now().await;
            }
            if runtime.scheduler().task_count() == 0 {
                break;
            }
        }
        driver.complete_phase();
        runtime.cancel_outstanding_credits();
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert!(!runtime.has_fatal_error());
        assert_eq!(paired_latched, !open_budget);
        let expected = if open_budget { 1 } else { 0 };
        assert_eq!(
            paired_draws, expected,
            "pinned oracle paired-return draw boundary: open_budget={open_budget}, \
             issued={paired_issued:?}, frontier={paired_frontier:?}"
        );
        if open_budget {
            assert_eq!(paired_frontier, Some(("POOL".to_owned(), 0)));
        }
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn queued_pressure_returns_close_budget_before_recycle_draw() {
    pressure_return_order_case(false);
}

#[test]
fn queued_pressure_returns_keep_open_budget_recycle_cursor_zero() {
    pressure_return_order_case(true);
}

fn profiling_member_order_case(mode: Option<crate::agentx::handoff::WarmupHandoffMode>) {
    const ROOT_UUID: &str = "00000000-0000-4000-8000-000000000010";
    const LEFT_UUID: &str = "00000000-0000-4000-8000-000000000002";
    const RIGHT_UUID: &str = "00000000-0000-4000-8000-000000000001";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        // A real two-wire stop prevents a drained rootless tree from recycling
        // after both genuinely dispatched child turns return.
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock,
            0,
            dispatcher.clone(),
            StopConfig {
                total_expected_requests: Some(2),
                ..Default::default()
            },
            true,
            crate::timing::Phase::Profiling,
        );
        let mut root = conversation("R", "R", None, &[-1.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "backgrounds".to_owned(),
            source_order: 0,
            child_session_ids: vec!["R::sa:LEFT".to_owned(), "R::sa:RIGHT".to_owned()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(0.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation("R", "R::sa:LEFT", Some("R"), &[0.0]),
            conversation("R", "R::sa:RIGHT", Some("R"), &[0.0]),
        ];
        let carrier = new_warmup_handoff_carrier();
        let cfg = config(
            &rows,
            &["R"],
            "R",
            AgenticPhase::Profiling,
            None,
            carrier.clone(),
        );
        if let Some(mode) = mode {
            let snapshot = &cfg.lanes.lanes[0];
            let tree = crate::agentx::handoff::TreeHandoff {
                root_template: "R".to_owned(),
                root_uuid: ROOT_UUID.to_owned(),
                origin_ms: snapshot.t_star_ms,
                marker_hex: None,
                marker_text: None,
                members: vec![
                    crate::agentx::handoff::MemberHandoff {
                        template_id: "R::sa:LEFT".to_owned(),
                        occurrence: 1,
                        session_uuid: LEFT_UUID.to_owned(),
                        next_turn_index: 0,
                        waiting_on_children: false,
                        join_memberships: Vec::new(),
                    },
                    crate::agentx::handoff::MemberHandoff {
                        template_id: "R::sa:RIGHT".to_owned(),
                        occurrence: 2,
                        session_uuid: RIGHT_UUID.to_owned(),
                        next_turn_index: 0,
                        waiting_on_children: false,
                        join_memberships: Vec::new(),
                    },
                ],
                completed_prefixes: snapshot.completed_prefixes.clone(),
                fired_branches: snapshot
                    .branches
                    .iter()
                    .map(|seed| seed.branch.clone())
                    .collect(),
            };
            *carrier.lock().unwrap() = Some(crate::agentx::handoff::WarmupHandoff {
                lanes: [(0, tree)].into_iter().collect(),
                mode,
                ..Default::default()
            });
        }
        let driver_slot = Rc::new(RefCell::new(None));
        let task_slot = driver_slot.clone();
        let task_runtime = runtime.clone();
        let source = Rc::new(RefCell::new(build_source(&rows)));
        let task = tokio::task::spawn_local(async move {
            let ledger_slot = Rc::new(RefCell::new(None));
            crate::phase_decision::agentic_replay::phase::execute_profiling(
                task_runtime,
                source,
                &cfg,
                None,
                &ledger_slot,
                &task_slot,
                crate::phase_decision::agentic_replay::phase::prepare_profiling(
                    &cfg,
                    aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
                )
                .unwrap(),
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has("R::sa:LEFT", 0)
                && dispatcher.has("R::sa:RIGHT", 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        let submission_order = dispatcher.issued.borrow().clone();
        let driver = driver_slot.borrow().as_ref().unwrap().clone();
        let stored_members = {
            let book = driver.book().borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            instance
                .members
                .iter()
                .skip(1)
                .map(|member| {
                    (
                        member.occurrence,
                        member.template_id.clone(),
                        member.session_id.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        // Settle the actual backend futures; execute_profiling performs its own
        // scheduler drain, phase close, and lease cleanup BEFORE assertions.
        for (conversation, index) in &submission_order {
            dispatcher.release(conversation, *index);
        }
        let result = task.await.unwrap();
        runtime.scheduler().wait_idle().await;
        assert!(result.is_ok(), "{result:?}");
        assert!(!runtime.has_fatal_error());
        assert!(dispatcher.pending.borrow().is_empty());
        assert!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .lease
                .is_none()
        );
        assert_eq!(
            stored_members
                .iter()
                .map(|(index, name, _)| (*index, name.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, "R::sa:LEFT"), (2, "R::sa:RIGHT")],
            "scheduler sorting must never reorder occurrence storage"
        );
        if mode.is_some() {
            assert_eq!(stored_members[0].2.as_deref(), Some(LEFT_UUID));
            assert_eq!(stored_members[1].2.as_deref(), Some(RIGHT_UUID));
        }
        let expected = if mode == Some(crate::agentx::handoff::WarmupHandoffMode::Pressure) {
            vec![("R::sa:RIGHT".to_owned(), 0), ("R::sa:LEFT".to_owned(), 0)]
        } else {
            vec![("R::sa:LEFT".to_owned(), 0), ("R::sa:RIGHT".to_owned(), 0)]
        };
        assert_eq!(
            submission_order, expected,
            "actual first submissions, mode={mode:?}"
        );
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn pressure_handoff_dispatches_equal_deadline_children_by_retained_uuid() {
    profiling_member_order_case(Some(crate::agentx::handoff::WarmupHandoffMode::Pressure));
}

#[test]
fn baseline_handoff_preserves_equal_deadline_child_occurrence_order() {
    profiling_member_order_case(Some(
        crate::agentx::handoff::WarmupHandoffMode::BaselinePrimers,
    ));
}

#[test]
fn initial_profile_preserves_equal_deadline_child_occurrence_order() {
    profiling_member_order_case(None);
}

/// Narrow builder for the pressure-pass driver over root-only lanes (the
/// primer pass is vacuous at cursor 0): real book/shapes/ledger, genuine
/// admission through the owned issuance seam, and the production pressure
/// DriveConfig shape (`phase.rs` 197-209) with a configurable quota.
fn pressure_driver(
    runtime: &Rc<ScheduledRuntime>,
    rows: &[ReconstructedConversation],
    lane_roots: &[&str],
    quota: Option<u32>,
) -> Rc<Driver> {
    let cfg = config(
        rows,
        lane_roots,
        "POOL",
        AgenticPhase::Warmup,
        quota,
        new_warmup_handoff_carrier(),
    );
    let (shapes, by_root) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&cfg.trees).unwrap();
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
    crate::phase_decision::agentic_replay::phase::register_phase_members(&book, &shapes, &ledger);
    let gate = super::prepare_replay_gate(
        &book.borrow(),
        super::prepare_predecessors(&shapes),
        None,
        true,
    )
    .unwrap();
    let driver = Driver::new(
        runtime.clone(),
        Rc::new(RefCell::new(build_source(rows))),
        book,
        Rc::new(shapes),
        cfg.lanes.clone(),
        None,
        super::DriveConfig {
            phase: AgenticPhase::Warmup,
            priming: false,
            chain: true,
            zero_idle: true,
            build_options: aiperf_core::dispatch::turn::TurnBuildOptions::default(),
            quota_per_lane: quota,
            recycle_on_drain: true,
            gate_active: true,
            fail_fast: false,
        },
        ledger,
        gate,
    );
    driver.open_leases();
    driver
}

type QueuedDriverAction = Box<dyn FnOnce(Rc<Driver>)>;

/// Barrier recorder that additionally runs one queued driver action as a
/// scheduler task AFTER a genuine barrier-held dispatch future completes and
/// BEFORE the outcome returns to the settle path. `on_return` (and therefore
/// `after_member_terminal`) only runs once the outcome is returned, so the
/// action task is queued strictly ahead of the drain callback's queued recycle
/// task; both poll after the drain. This is what makes the queued-recycle
/// window observable: `LocalSet::run_until` may tick a whole batch of child
/// tasks between test-body polls, so the test body can never interpose between
/// the drain and the recycle task — but a scheduler task queued inside the
/// dispatcher always can. The action receives the real driver through a `Weak`
/// upgrade; no fake completions, no field latches, no manual book mutation.
struct GuardedBarrierRecorder {
    inner: BarrierRecorder,
    scheduler: RefCell<Option<Rc<crate::timing::scheduler::ClockTaskScheduler>>>,
    driver: RefCell<std::rc::Weak<Driver>>,
    action: RefCell<Option<QueuedDriverAction>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for GuardedBarrierRecorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        sleeper: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let outcome = self.inner.dispatch_turn(turn, observer, sleeper).await?;
        if let Some(action) = self.action.borrow_mut().take() {
            let scheduler = self
                .scheduler
                .borrow()
                .as_ref()
                .expect("guarded recorder attaches before any issuance")
                .clone();
            let weak = self.driver.borrow().clone();
            scheduler.execute_async(Box::pin(async move {
                if let Some(driver) = weak.upgrade() {
                    action(driver);
                }
            }));
        }
        Ok(outcome)
    }
}

impl GuardedBarrierRecorder {
    fn attach(&self, runtime: &Rc<ScheduledRuntime>, driver: &Rc<Driver>) {
        *self.scheduler.borrow_mut() = Some(runtime.scheduler());
        *self.driver.borrow_mut() = Rc::downgrade(driver);
    }

    fn on_first_completion(&self, action: impl FnOnce(Rc<Driver>) + 'static) {
        *self.action.borrow_mut() = Some(Box::new(action));
    }

    fn release(&self, conversation: &str, turn: usize) {
        self.inner.release(conversation, turn);
    }

    fn has(&self, conversation: &str, turn: usize) -> bool {
        self.inner.has(conversation, turn)
    }

    fn issued(&self) -> Vec<(String, usize)> {
        self.inner.issued.borrow().clone()
    }
}

/// One drained root-only lane A plus the POOL recycle root, with the guarded
/// recorder attached: A:0 is genuinely issued through admission and held at
/// the completion barrier, and `action` runs as a scheduler task after A:0's
/// genuine terminal return, ahead of the drain's queued recycle task.
fn arrange_guarded_drain(
    runtime_clock: Rc<dyn Clock>,
    action: impl FnOnce(Rc<Driver>) + 'static,
) -> (Rc<ScheduledRuntime>, Rc<GuardedBarrierRecorder>, Rc<Driver>) {
    let recorder = Rc::new(GuardedBarrierRecorder {
        inner: BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        },
        scheduler: RefCell::new(None),
        driver: RefCell::new(std::rc::Weak::new()),
        action: RefCell::new(None),
    });
    let runtime = build_runtime(
        runtime_clock,
        recorder.clone(),
        crate::timing::Phase::Warmup,
    );
    let rows = vec![
        conversation("A", "A", None, &[0.0]),
        conversation("POOL", "POOL", None, &[0.0, 1.0]),
    ];
    let driver = pressure_driver(&runtime, &rows, &["A"], None);
    recorder.attach(&runtime, &driver);
    recorder.on_first_completion(action);
    driver.schedule_member(0, 0, runtime.now_ns());
    (runtime, recorder, driver)
}

/// Queued-recycle lifecycle, phase-close arm: the drain queues the recycle as
/// a real scheduler task (the oracle's `schedule_later(0)` boundary). When the
/// phase's callback eligibility closes after the genuine terminal but before
/// that task polls, the task consumes no sampler draw, mints no root, and its
/// custody guard clears. Assertions run at the stable frontier (custody
/// released, scheduler idle), never against the transient queued poll.
#[test]
fn queued_recycle_after_phase_close_draws_nothing() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let (runtime, recorder, driver) =
            arrange_guarded_drain(runtime_clock.clone(), |driver| driver.complete_phase());
        ready_until(|| recorder.has("A", 0)).await;
        recorder.release("A", 0);
        ready_until(|| {
            driver.pending_recycles.borrow().is_empty() && runtime.scheduler().task_count() == 0
        })
        .await;
        assert_eq!(
            driver.book().borrow().recycle_draws,
            0,
            "a phase-closed queued recycle must not consume a sampler draw"
        );
        assert_eq!(
            recorder.issued().as_slice(),
            &[("A".to_owned(), 0)],
            "no fresh root was issued"
        );
        assert_eq!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .root_template,
            "A",
            "the closed phase never replaces the drained root"
        );
        runtime.cancel_outstanding_credits();
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert!(!runtime.has_fatal_error());
        assert_eq!(
            runtime.admission_state().open_owner_sessions,
            0,
            "the drain-closed owner lease retired when its return settled"
        );
    });
    assert!(!outcome.deadlocked);
}

/// Queued-recycle lifecycle, duplicate-queue arm: a repeated terminal callback
/// for the same lane while its recycle task is still queued finds the custody
/// key already present and queues nothing. Exactly one draw follows and the
/// recycled root issues once. Component-guard scope: the duplicate invokes the
/// driver's real `after_member_terminal` entry directly, since the runtime
/// never double-delivers a genuine terminal credit; the entry takes no UUID,
/// so this pins the dedup-custody path only, not stale-identity rejection.
#[test]
fn duplicate_drain_callback_while_queued_recycles_once() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let (runtime, recorder, driver) = arrange_guarded_drain(runtime_clock.clone(), |driver| {
            driver.after_member_terminal(0, 0)
        });
        ready_until(|| recorder.has("A", 0)).await;
        recorder.release("A", 0);
        ready_until(|| recorder.has("POOL", 0) && driver.pending_recycles.borrow().is_empty())
            .await;
        assert_eq!(
            driver.book().borrow().recycle_draws,
            1,
            "exactly one draw despite the duplicate queued-drain callback"
        );
        assert_eq!(
            recorder.issued().as_slice(),
            &[("A".to_owned(), 0), ("POOL".to_owned(), 0)],
            "the recycled root issued exactly once"
        );
        assert_eq!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .root_template,
            "POOL"
        );
        driver.complete_phase();
        recorder.release("POOL", 0);
        ready_until(|| runtime.scheduler().task_count() == 0).await;
        runtime.cancel_outstanding_credits();
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert!(!runtime.has_fatal_error());
    });
    assert!(!outcome.deadlocked);
}

/// Queued-recycle lifecycle, stale-identity arm: an earlier scheduler action
/// replaces the drained lane through the driver's real `recycle_lane` entry
/// (one genuine draw, one genuine POOL:0 issuance). The drain's already-queued
/// recycle task must not draw again or displace the fresh root. Replacement
/// also leaves pending work, so this pins combined stale/busy rejection rather
/// than the UUID check alone. The early replacement invokes the real owner
/// entry directly; no manual quota, cursor, latch, or book mutation.
#[test]
fn stale_queued_recycle_rejects_replaced_root() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let (runtime, recorder, driver) =
            arrange_guarded_drain(runtime_clock.clone(), |driver| driver.recycle_lane(0));
        ready_until(|| recorder.has("A", 0)).await;
        recorder.release("A", 0);
        ready_until(|| recorder.has("POOL", 0) && driver.pending_recycles.borrow().is_empty())
            .await;
        assert_eq!(
            driver.book().borrow().recycle_draws,
            1,
            "the stale queued task must not draw after the lane was replaced"
        );
        assert_eq!(
            recorder.issued().as_slice(),
            &[("A".to_owned(), 0), ("POOL".to_owned(), 0)],
            "POOL:0 issued exactly once, from the real replacement"
        );
        assert_eq!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .root_template,
            "POOL",
            "the queued task never displaces the fresh root"
        );
        driver.complete_phase();
        recorder.release("POOL", 0);
        ready_until(|| runtime.scheduler().task_count() == 0).await;
        runtime.cancel_outstanding_credits();
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert!(!runtime.has_fatal_error());
    });
    assert!(!outcome.deadlocked);
}

/// Queued-recycle lifecycle, cancellation arm: cancelling the scheduler after
/// the genuine terminal but before the queued recycle task polls drops it
/// unpolled. The custody guard clears through `PendingRecycle::drop`, no draw
/// happens, the drained root stays, and the cancelled task retains no driver
/// reference. A's genuine settlement finishes before this action polls;
/// cancellation targets queued work, not an unsettled completion.
#[test]
fn cancelled_unpolled_recycle_clears_custody_without_draw() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let (runtime, recorder, driver) = arrange_guarded_drain(runtime_clock.clone(), |driver| {
            driver.runtime.scheduler().cancel_all()
        });
        ready_until(|| recorder.has("A", 0)).await;
        recorder.release("A", 0);
        ready_until(|| {
            driver.pending_recycles.borrow().is_empty() && runtime.scheduler().task_count() == 0
        })
        .await;
        assert_eq!(
            driver.book().borrow().recycle_draws,
            0,
            "an unpolled cancelled recycle must not draw"
        );
        assert_eq!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .root_template,
            "A",
            "the cancelled recycle never replaces the drained root"
        );
        assert_eq!(
            Rc::strong_count(&driver),
            1,
            "the cancelled task released its driver custody"
        );
        driver.complete_phase();
        runtime.cancel_outstanding_credits();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert!(!runtime.has_fatal_error());
    });
    assert!(!outcome.deadlocked);
}

/// A real parent return offers its return-only SPAWN child before its ready
/// continuation. With one pressure credit left, only that child may issue.
/// The paired-return tests above independently retain the next boundary:
/// continuation admission stays ahead of a separately queued recycle draw.
#[test]
fn pressure_return_child_precedes_continuation_at_last_lane_credit() {
    use crate::agentx::trajectory_snapshot::BranchDisposition;
    use {
        crate::agentx::replay_dependencies::RecordedTurnInterval,
        crate::agentx::replay_dependencies::ReplayTurnKey,
        crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
        crate::agentx::replay_dependencies::weka_replay_dependency_scope,
    };

    const ROOT: &str = "root";
    const CHILD: &str = "root::sa:000";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 3.0, 6.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "return-child".into(),
            source_order: 0,
            child_session_ids: vec![CHILD.into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(2.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation(ROOT, CHILD, Some(ROOT), &[2.0]),
            conversation("POOL", "POOL", None, &[0.0, 3.0, 6.0]),
        ];
        assert_ne!(
            weka_replay_dependency_scope(ROOT, ROOT),
            weka_replay_dependency_scope(CHILD, ROOT),
            "a real subagent's independent interval scope must not gate the ready root continuation",
        );
        let carrier = new_warmup_handoff_carrier();
        let cfg = config(
            &rows,
            &[ROOT],
            "POOL",
            AgenticPhase::Warmup,
            Some(2),
            carrier.clone(),
        );
        let tree = cfg.trees.iter().find(|tree| tree.root == ROOT).unwrap();
        assert!(
            tree.joins.is_empty(),
            "the ready continuation has no explicit child gate"
        );
        // Use the same source-owned scope partition and interval inference as
        // Driver::new: neither contender may be gated behind the other.
        let mut scopes: std::collections::BTreeMap<String, Vec<RecordedTurnInterval>> =
            std::collections::BTreeMap::new();
        for interval in &tree.recorded_intervals {
            scopes
                .entry(weka_replay_dependency_scope(
                    &interval.template_id,
                    &tree.root,
                ))
                .or_default()
                .push(RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: interval.template_id.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: interval.template_id.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                });
        }
        let predecessors = scopes
            .values()
            .flat_map(|intervals| infer_cross_stream_predecessors(intervals))
            .collect::<std::collections::HashMap<_, _>>();
        assert!(
            predecessors[&ReplayTurnKey {
                conversation_id: ROOT.into(),
                turn_index: 1
            }]
                .is_empty()
        );
        assert!(
            predecessors[&ReplayTurnKey {
                conversation_id: CHILD.into(),
                turn_index: 0
            }]
                .is_empty()
        );
        // At t*=0 only root turn0 is live, with no preceding request to prime.
        // The configured two ADDITIONAL requests are therefore root0 plus the
        // single remaining pressure admission contested by child0 and root1.
        let snapshot = &cfg.lanes.lanes[0];
        assert_eq!(snapshot.members.len(), 1);
        assert_eq!(snapshot.members[0].template_id, ROOT);
        assert_eq!(snapshot.members[0].next_turn_index, 0);
        assert_eq!(snapshot.branches[0].disposition, BranchDisposition::Unborn);
        let ledger = Rc::new(RefCell::new(None));
        let task_runtime = runtime.clone();
        let task_ledger = ledger.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &task_ledger,
                false,
            )
            .await
        });
        ready_until(|| dispatcher.has(ROOT, 0) && runtime.scheduler().task_count() == 1).await;
        assert_eq!(
            dispatcher.issued.borrow().as_slice(),
            &[(ROOT.to_owned(), 0)],
            "non-overlap SPAWN must not fire on the parent's issue",
        );
        dispatcher.release(ROOT, 0);
        ready_until(|| {
            dispatcher.issued.borrow().len() == 2
                && dispatcher.pending.borrow().len() == 1
                && runtime.scheduler().task_count() == 1
        })
        .await;
        let issued_at_boundary = dispatcher.issued.borrow().clone();
        // Complete whichever request production really admitted. Assertions
        // run only after its actual callback and the real handoff finish, so
        // the expected RED baseline leaves no outstanding dispatch or lease.
        let admitted = dispatcher.pending.borrow().keys().next().cloned().unwrap();
        dispatcher.release(&admitted.0, admitted.1);
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(
            runtime.admission_state().total_session_turns,
            runtime.admission_state().root_requests_sent,
        );
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(
            issued_at_boundary,
            [(ROOT.to_owned(), 0), (CHILD.to_owned(), 0)],
            "pinned callback order is immediate return-child, then continuation, then queued recycle",
        );
        assert_eq!(dispatcher.issued.borrow().len(), 2);
        assert_eq!(handoff.recycle_draws, 0, "the original root is not drained");
        let retained = &handoff.lanes[&0];
        assert_eq!(retained.root_template, ROOT);
        let root = retained
            .members
            .iter()
            .find(|member| member.template_id == ROOT)
            .unwrap();
        assert_eq!(
            root.next_turn_index, 1,
            "root continuation deferred at the real lane quota"
        );
        assert_eq!(root.session_uuid, retained.root_uuid);
        assert!(
            !retained
                .members
                .iter()
                .any(|member| member.template_id == CHILD)
        );
        assert_eq!(retained.completed_prefixes[ROOT], 1);
        assert_eq!(retained.completed_prefixes[CHILD], 1);
    });
    assert!(!outcome.deadlocked);
}

/// A return-child gather yields to an already-ready peer callback. This is
/// distinct from the single-parent child-before-own-continuation boundary:
/// globally inlining every child would incorrectly give C0 this last credit.
fn paired_return_child_yields_to_ready_peer_continuation_case(quota: u32, reverse: bool) {
    use crate::agentx::trajectory_snapshot::BranchDisposition;
    use {
        crate::agentx::replay_dependencies::RecordedTurnInterval,
        crate::agentx::replay_dependencies::ReplayTurnKey,
        crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
        crate::agentx::replay_dependencies::weka_replay_dependency_scope,
    };

    const ROOT: &str = "R";
    const S: &str = "R::sa:S";
    const C: &str = "R::sa:C";
    assert!(matches!(quota, 4 | 5));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 4.0]);
        for (turn, branch_id, child, source_order, start) in
            [(0, "spawn-S", S, 0, 2.0), (1, "spawn-C", C, 1, 5.0)]
        {
            root.turns[turn].spawn_branch.push(SpawnBranch {
                branch_id: branch_id.into(),
                source_order,
                child_session_ids: vec![child.into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(start),
                overlaps_parent_issue: false,
            });
        }
        let mut rows = vec![
            root,
            conversation(ROOT, S, Some(ROOT), &[2.0, 6.0, 10.0]),
            conversation(ROOT, C, Some(ROOT), &[5.0]),
            conversation("POOL", "POOL", None, &[0.0, 4.0]),
        ];
        let seed = add_primed_pressure_seed(&mut rows, ROOT);
        let carrier = new_warmup_handoff_carrier();
        let mut cfg = config(
            &rows,
            &[ROOT],
            "POOL",
            AgenticPhase::Warmup,
            Some(quota + 1),
            carrier.clone(),
        );
        use_two_primed_pressure_streams(&mut cfg, &rows, ROOT);
        let snapshot = &cfg.lanes.lanes[0];
        assert_eq!(snapshot.members.len(), 2);
        assert_eq!(snapshot.members[0].template_id, ROOT);
        assert_eq!(snapshot.members[0].next_turn_index, 1);
        assert_eq!(snapshot.branches.len(), 3);
        assert_eq!(
            snapshot
                .branches
                .iter()
                .filter(|branch| branch.disposition == BranchDisposition::Unborn)
                .count(),
            2
        );
        // The original non-overlap branches still fire only on their actual
        // parent returns, after the independent primed history seed has drained.
        let tree = cfg.trees.iter().find(|tree| tree.root == ROOT).unwrap();
        assert!(tree.joins.is_empty());
        let mut scopes: std::collections::BTreeMap<String, Vec<RecordedTurnInterval>> =
            std::collections::BTreeMap::new();
        for interval in &tree.recorded_intervals {
            scopes
                .entry(weka_replay_dependency_scope(&interval.template_id, ROOT))
                .or_default()
                .push(RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: interval.template_id.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: interval.template_id.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                });
        }
        assert_eq!(
            scopes.len(),
            4,
            "root, both real subagents and the primed history seed have independent interval scopes"
        );
        let predecessors = scopes
            .values()
            .flat_map(|intervals| infer_cross_stream_predecessors(intervals))
            .collect::<std::collections::HashMap<_, _>>();
        for (conversation_id, turn_index) in [(ROOT, 2), (S, 0), (S, 1), (C, 0)] {
            assert!(
                predecessors[&ReplayTurnKey {
                    conversation_id: conversation_id.into(),
                    turn_index,
                }]
                    .is_empty(),
                "the real callback contenders must not be dependency-gated"
            );
        }
        let task_runtime = runtime.clone();
        let ledger = Rc::new(RefCell::new(None));
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &ledger,
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(&seed, 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        dispatcher.release(ROOT, 0);
        dispatcher.release(&seed, 0);
        ready_until(|| {
            dispatcher.has(ROOT, 1)
                && dispatcher.has(&seed, 1)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        dispatcher.release(&seed, 1);
        ready_until(|| runtime.scheduler().task_count() == 1).await;
        dispatcher.release(ROOT, 1);
        ready_until(|| {
            dispatcher.has(ROOT, 2)
                && dispatcher.has(S, 0)
                && dispatcher.pending.borrow().len() == 2
                && runtime.scheduler().task_count() == 2
        })
        .await;
        // Do not impose the single-parent ordering here: its separate RED
        // witness owns that assertion. Both genuinely issued requests must be
        // pending before this independent paired-callback control begins.
        assert_eq!(runtime.admission_state().requests_sent, 6);
        assert_eq!(dispatcher.issued.borrow().len(), 6);
        if reverse {
            dispatcher.release(S, 0);
            dispatcher.release(ROOT, 2);
        } else {
            dispatcher.release(ROOT, 2);
            dispatcher.release(S, 0);
        }
        // No await separates the releases: both real returns join the same
        // local ready batch. The seed consumed the one added quota credit.
        let new_wires = (quota - 3) as usize;
        ready_until(|| {
            dispatcher.issued.borrow().len() == quota as usize + 3
                && dispatcher.pending.borrow().len() == new_wires
                && runtime.scheduler().task_count() == new_wires
        })
        .await;
        let paired_order = dispatcher.issued.borrow()[6..].to_vec();
        let admitted = dispatcher
            .pending
            .borrow()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for (conversation, turn) in admitted {
            dispatcher.release(&conversation, turn);
        }
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(
            runtime.admission_state().total_session_turns,
            runtime.admission_state().root_requests_sent
        );
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        let expected = if quota == 4 {
            vec![(S.to_owned(), 1)]
        } else {
            vec![(S.to_owned(), 1), (C.to_owned(), 0)]
        };
        assert_eq!(
            paired_order, expected,
            "oracle gather yields to peer S0's continuation before admitting R2's child C0: quota={quota}, reverse={reverse}"
        );
        assert_eq!(dispatcher.issued.borrow().len(), quota as usize + 3);
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(
            handoff.recycle_draws, 0,
            "S still has a real unissued tail turn"
        );
        let retained = &handoff.lanes[&0];
        assert!(
            !retained
                .members
                .iter()
                .any(|member| member.template_id == ROOT)
        );
        let s = retained
            .members
            .iter()
            .find(|member| member.template_id == S)
            .unwrap();
        assert_eq!(
            s.next_turn_index, 2,
            "S1 consumed the paired callback's first available credit"
        );
        assert_eq!(retained.completed_prefixes[ROOT], 3);
        assert_eq!(retained.completed_prefixes[&seed], 2);
        assert!(
            !retained
                .members
                .iter()
                .any(|member| member.template_id == seed)
        );
        assert_eq!(retained.completed_prefixes[S], 2);
        if quota == 4 {
            let c = retained
                .members
                .iter()
                .find(|member| member.template_id == C)
                .unwrap();
            assert_eq!(
                c.next_turn_index, 0,
                "C0 remains an unissued logical handoff frontier"
            );
            assert_eq!(retained.completed_prefixes[C], 0);
        } else {
            assert!(
                !retained
                    .members
                    .iter()
                    .any(|member| member.template_id == C)
            );
            assert_eq!(retained.completed_prefixes[C], 1);
        }
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn paired_return_child_yields_to_ready_peer_continuation_at_last_credit() {
    paired_return_child_yields_to_ready_peer_continuation_case(4, false);
}

#[test]
fn paired_return_child_follows_ready_peer_continuation_with_open_credit() {
    paired_return_child_yields_to_ready_peer_continuation_case(5, false);
}

#[test]
fn reversed_paired_return_child_still_follows_ready_peer_continuation() {
    paired_return_child_yields_to_ready_peer_continuation_case(4, true);
}

/// A spawning callback and an already-at-quota peer terminal share one ready
/// batch. The final real pressure admission must close the phase-wide budget
/// before the peer's queued recycle can burn another sampler draw.
/// This deliberately accepts either native last-credit contender: the separate
/// child-before-own-continuation witness owns that admission-order assertion.
#[test]
fn return_child_pressure_boundary_closes_budget_before_peer_recycle_draw() {
    use crate::agentx::trajectory_snapshot::BranchDisposition;
    use {
        crate::agentx::replay_dependencies::RecordedTurnInterval,
        crate::agentx::replay_dependencies::ReplayTurnKey,
        crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
        crate::agentx::replay_dependencies::weka_replay_dependency_scope,
    };

    const ROOT: &str = "R";
    const CHILD: &str = "R::sa:C";
    const PEER: &str = "A";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 4.0, 8.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "return-child".into(),
            source_order: 0,
            child_session_ids: vec![CHILD.into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(2.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation(ROOT, CHILD, Some(ROOT), &[2.0]),
            conversation(PEER, PEER, None, &[0.0, 4.0]),
            conversation("POOL", "POOL", None, &[0.0, 4.0]),
        ];
        let carrier = new_warmup_handoff_carrier();
        let cfg = config(
            &rows,
            &[ROOT, PEER],
            "POOL",
            AgenticPhase::Warmup,
            Some(2),
            carrier.clone(),
        );
        for snapshot in &cfg.lanes.lanes {
            assert_eq!(snapshot.members.len(), 1);
            assert_eq!(snapshot.members[0].next_turn_index, 0);
            assert!(
                snapshot
                    .branches
                    .iter()
                    .all(|branch| branch.disposition == BranchDisposition::Unborn)
            );
        }
        // No real primer precedes either cursor0. Root R0 consumes R's first
        // configured credit; A0/A1 consume both A credits through actual sends.
        let tree = cfg.trees.iter().find(|tree| tree.root == ROOT).unwrap();
        assert!(tree.joins.is_empty());
        let mut scopes: std::collections::BTreeMap<String, Vec<RecordedTurnInterval>> =
            std::collections::BTreeMap::new();
        for interval in &tree.recorded_intervals {
            scopes
                .entry(weka_replay_dependency_scope(&interval.template_id, ROOT))
                .or_default()
                .push(RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: interval.template_id.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: interval.template_id.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                });
        }
        assert_eq!(scopes.len(), 2);
        let predecessors = scopes
            .values()
            .flat_map(|intervals| infer_cross_stream_predecessors(intervals))
            .collect::<std::collections::HashMap<_, _>>();
        for (conversation_id, turn_index) in [(ROOT, 1), (CHILD, 0)] {
            assert!(
                predecessors[&ReplayTurnKey {
                    conversation_id: conversation_id.into(),
                    turn_index,
                }]
                    .is_empty(),
                "neither last-credit contender may wait on a recorded cross-stream predecessor"
            );
        }
        let ledger = Rc::new(RefCell::new(None));
        let task_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &ledger,
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(PEER, 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        assert_eq!(runtime.admission_state().requests_sent, 2);
        dispatcher.release(PEER, 0);
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(PEER, 1)
                && dispatcher.pending.borrow().len() == 2
                && runtime.scheduler().task_count() == 2
        })
        .await;
        assert_eq!(runtime.admission_state().requests_sent, 3);
        assert_eq!(dispatcher.issued.borrow().len(), 3);
        // Both genuine dispatcher futures already wait on barriers. Release
        // R0 FIRST and A1 SECOND, with no await between these wakeups.
        dispatcher.release(ROOT, 0);
        dispatcher.release(PEER, 1);
        ready_until(|| {
            dispatcher.issued.borrow().len() == 4
                && dispatcher.pending.borrow().len() == 1
                && runtime.scheduler().task_count() == 1
        })
        .await;
        let issued_at_boundary = dispatcher.issued.borrow().clone();
        let admitted = dispatcher.pending.borrow().keys().next().cloned().unwrap();
        // Admission-agnostic cleanup supports both baseline R1 and corrected
        // child C0 winners. An extra DRAW can occur without any extra wire.
        dispatcher.release(&admitted.0, admitted.1);
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(
            runtime.admission_state().total_session_turns,
            runtime.admission_state().root_requests_sent
        );
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        assert_eq!(dispatcher.issued.borrow().len(), 4);
        assert!(
            admitted == (ROOT.to_owned(), 1) || admitted == (CHILD.to_owned(), 0),
            "the last pressure credit belongs to one of the two actually ready R-lane contenders",
        );
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(
            handoff.recycle_draws, 0,
            "R's last pressure admission must latch the all-lanes budget before A's queued recycle draws: issued={issued_at_boundary:?}",
        );
        let peer = &handoff.lanes[&1];
        assert_eq!(
            peer.root_template, PEER,
            "the exhausted peer must not become POOL"
        );
        assert!(peer.members.is_empty());
        assert_eq!(peer.completed_prefixes[PEER], 2);
        assert_eq!(handoff.lanes[&0].root_template, ROOT);
    });
    assert!(!outcome.deadlocked);
}

/// A real causal child retained on R1's recorded predecessor is released by
/// R1's actual return. That release is a queued dispatch, not inline priority
/// over the already-ready peer S0 callback's continuation.
#[test]
fn gate_released_causal_child_yields_to_ready_peer_continuation_at_quota() {
    use crate::agentx::trajectory_snapshot::BranchDisposition;
    use {
        crate::agentx::replay_dependencies::RecordedTurnInterval,
        crate::agentx::replay_dependencies::ReplayTurnKey,
        crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
        crate::agentx::replay_dependencies::weka_replay_dependency_scope,
    };

    const ROOT: &str = "R";
    const S: &str = "R::sa:S";
    const C: &str = "R::aux:000";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 2.0]);
        for (branch_id, child, source_order, start) in
            [("spawn-S", S, 0, 1.0), ("spawn-C", C, 1, 3.0)]
        {
            root.turns[0].spawn_branch.push(SpawnBranch {
                branch_id: branch_id.into(),
                source_order,
                child_session_ids: vec![child.into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(start),
                overlaps_parent_issue: false,
            });
        }
        let mut rows = vec![
            root,
            conversation(ROOT, S, Some(ROOT), &[1.0, 2.0, 3.0]),
            conversation(ROOT, C, Some(ROOT), &[3.0]),
            conversation("POOL", "POOL", None, &[0.0, 2.0]),
        ];
        let seed = add_primed_pressure_seed(&mut rows, ROOT);
        let carrier = new_warmup_handoff_carrier();
        let mut cfg = config(
            &rows,
            &[ROOT],
            "POOL",
            AgenticPhase::Warmup,
            Some(5),
            carrier.clone(),
        );
        use_two_primed_pressure_streams(&mut cfg, &rows, ROOT);
        let snapshot = &cfg.lanes.lanes[0];
        assert_eq!(snapshot.members.len(), 2);
        assert_eq!(snapshot.members[0].template_id, ROOT);
        assert_eq!(snapshot.members[0].next_turn_index, 1);
        assert_eq!(snapshot.branches.len(), 3);
        assert_eq!(
            snapshot
                .branches
                .iter()
                .filter(|branch| branch.disposition == BranchDisposition::Unborn)
                .count(),
            2
        );
        // C is born on the real R1 return, never snapshot-seeded. Its shifted
        // interval starts when R2's [12,13] finishes, so source inference must
        // retain it on R2 while independent subagent S remains dispatchable.
        assert_eq!(weka_replay_dependency_scope(C, ROOT), ROOT);
        assert_ne!(weka_replay_dependency_scope(S, ROOT), ROOT);
        let tree = cfg.trees.iter().find(|tree| tree.root == ROOT).unwrap();
        assert!(tree.joins.is_empty());
        let mut scopes: std::collections::BTreeMap<String, Vec<RecordedTurnInterval>> =
            std::collections::BTreeMap::new();
        for interval in &tree.recorded_intervals {
            scopes
                .entry(weka_replay_dependency_scope(&interval.template_id, ROOT))
                .or_default()
                .push(RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: interval.template_id.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: interval.template_id.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                });
        }
        let predecessors = scopes
            .values()
            .flat_map(|intervals| infer_cross_stream_predecessors(intervals))
            .collect::<std::collections::HashMap<_, _>>();
        let r2 = ReplayTurnKey {
            conversation_id: ROOT.into(),
            turn_index: 2,
        };
        assert_eq!(
            predecessors[&ReplayTurnKey {
                conversation_id: C.into(),
                turn_index: 0
            }],
            vec![r2.clone()]
        );
        assert!(predecessors[&r2].is_empty());
        for index in [0, 1] {
            assert!(
                predecessors[&ReplayTurnKey {
                    conversation_id: S.into(),
                    turn_index: index
                }]
                    .is_empty()
            );
        }
        let ledger = Rc::new(RefCell::new(None));
        let task_ledger = ledger.clone();
        let task_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &task_ledger,
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(&seed, 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        dispatcher.release(ROOT, 0);
        dispatcher.release(&seed, 0);
        ready_until(|| {
            dispatcher.has(ROOT, 1)
                && dispatcher.has(&seed, 1)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        dispatcher.release(&seed, 1);
        ready_until(|| runtime.scheduler().task_count() == 1).await;
        dispatcher.release(ROOT, 1);
        ready_until(|| {
            dispatcher.has(ROOT, 2)
                && dispatcher.has(S, 0)
                && dispatcher.pending.borrow().len() == 2
                && runtime.scheduler().task_count() == 2
        })
        .await;
        assert_eq!(runtime.admission_state().requests_sent, 6);
        assert_eq!(dispatcher.issued.borrow().len(), 6);
        assert!(!dispatcher.has(C, 0));
        let live_ledger = ledger.borrow().as_ref().unwrap().clone();
        let registered = live_ledger.borrow().snapshot();
        assert_eq!(registered.children_spawned, 3);
        assert_eq!(registered.children_errored, 0);
        // The seed plus both causal children registered successfully. C has
        // its unmet R2 predecessor, and no child timer remains outside the two
        // real wire futures: C is held by the actual gate, not a fake entry.
        dispatcher.release(ROOT, 2);
        dispatcher.release(S, 0);
        ready_until(|| {
            dispatcher.issued.borrow().len() == 7
                && dispatcher.pending.borrow().len() == 1
                && runtime.scheduler().task_count() == 1
        })
        .await;
        let paired_tail = dispatcher.issued.borrow()[6..].to_vec();
        let admitted = dispatcher.pending.borrow().keys().next().cloned().unwrap();
        dispatcher.release(&admitted.0, admitted.1);
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(
            runtime.admission_state().total_session_turns,
            runtime.admission_state().root_requests_sent
        );
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        assert_eq!(dispatcher.issued.borrow().len(), 7);
        assert_eq!(
            paired_tail,
            [(S.to_owned(), 1)],
            "pinned forward same-batch gate release queues C0 behind the already-ready S0 continuation"
        );
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(handoff.recycle_draws, 0);
        let retained = &handoff.lanes[&0];
        let s = retained
            .members
            .iter()
            .find(|member| member.template_id == S)
            .unwrap();
        assert_eq!(s.next_turn_index, 2);
        assert_eq!(retained.completed_prefixes[ROOT], 3);
        assert_eq!(retained.completed_prefixes[&seed], 2);
        // After accounting for the independent primed seed, the designated
        // forward last-credit probe retains ONLY S at cursor2. This cleanup
        // assertion is specific to that causally spawned gate-release refusal;
        // it makes no claim about snapshot-origin or reverse-batch retention.
        assert!(
            !retained
                .members
                .iter()
                .any(|member| member.template_id == C)
        );
        assert!(
            !retained
                .members
                .iter()
                .any(|member| member.template_id == ROOT)
        );
        assert_eq!(retained.members.len(), 1);
    });
    assert!(!outcome.deadlocked);
}

/// Paired mint-stage controls for the return-child deferral predicate (oracle:
/// a failed `start_branch_child` mint is
/// never appended to the gather and an empty gather does not yield, so the
/// parent's own continuation stays inline; a post-mint first-turn build
/// failure rides the gather, whose yield keeps the continuation queued behind
/// it — so a same-batch peer drain recycle observes the still-open budget).
///
/// Both arms release the spawning R0 return and the peer A1 terminal return in
/// one ready batch with R's lane one pressure credit short of its quota.
struct MintFailSource {
    inner: Box<dyn ConversationSource>,
}

impl ConversationSource for MintFailSource {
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
        if template == "R::sa:C" {
            anyhow::bail!("fixture child mint failed");
        }
        self.inner.session_for(template, id)
    }
}

/// Mint succeeds; the first-turn build fails inside the dispatch trial.
#[derive(Debug)]
struct FailTurnBuildBackend {
    inner: Rc<dyn aiperf_core::dispatch::turn::RuntimeSessionBackend>,
}

impl aiperf_core::dispatch::turn::RuntimeSessionBackend for FailTurnBuildBackend {
    fn available_turns(&self) -> usize {
        self.inner.available_turns()
    }

    fn reformat_current_turn(
        &self,
        turn: &mut TurnToSend,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<()> {
        self.inner.reformat_current_turn(turn, options)
    }

    fn build_first_turn(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        max_turns: Option<usize>,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner.build_first_turn(owner, max_turns, options)
    }

    fn build_turn_at(
        &self,
        _owner: &aiperf_core::dispatch::turn::SampledSession,
        _start_index: usize,
        _max_turns: Option<usize>,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        anyhow::bail!("fixture child first-turn build failed")
    }

    fn next_metadata(
        &self,
        turn_index: usize,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnMetadata> {
        self.inner.next_metadata(turn_index)
    }

    fn build_next_turn(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        current: &TurnToSend,
        response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn(owner, current, response, options)
    }

    fn build_next_turn_at(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        index: usize,
        num_turns: usize,
        response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn_at(owner, index, num_turns, response, options)
    }
}

struct BuildFailSource {
    inner: Box<dyn ConversationSource>,
}

impl ConversationSource for BuildFailSource {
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
        let session = self.inner.session_for(template, id)?;
        if template == "R::sa:C" {
            return Ok(aiperf_core::dispatch::turn::SampledSession {
                backend: Rc::new(FailTurnBuildBackend {
                    inner: session.backend,
                }),
                ..session
            });
        }
        Ok(session)
    }
}

/// The shared batch: R0's return fires C and R's own continuation R1; A1's
/// terminal return drains the peer lane and queues its recycle. R1 is the
/// fourth and final wire in BOTH arms: pre-mint it admits inline during R0's
/// callback (latching the budget before the recycle can check it); post-mint
/// it stays queued behind the dispatch batch, so the recycle observes the open
/// budget and draws — and the drawn POOL root defers at the already-spent
/// quota without ever wiring (the recycle draw is not a wire).
fn child_mint_stage_case(post_mint_build_failure: bool) {
    child_mint_stage_join_case(post_mint_build_failure, false);
}

fn child_mint_stage_join_case(post_mint_build_failure: bool, gated_parent: bool) {
    const ROOT: &str = "R";
    const CHILD: &str = "R::sa:C";
    const PEER: &str = "A";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 4.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "return-child".into(),
            source_order: 0,
            child_session_ids: vec![CHILD.into()],
            background: !gated_parent,
            mode_fork: false,
            start_timestamp_ms: Some(2.0),
            overlaps_parent_issue: false,
        });
        if gated_parent {
            root.turns[1].join_prerequisite.push(JoinPrerequisite {
                branch_id: "return-child".into(),
                child_session_ids: vec![CHILD.into()],
            });
        }
        let rows = vec![
            root,
            conversation(ROOT, CHILD, Some(ROOT), &[2.0]),
            conversation(PEER, PEER, None, &[0.0, 4.0]),
            conversation("POOL", "POOL", None, &[0.0]),
        ];
        let inner = build_source(&rows);
        let source: Box<dyn ConversationSource> = if post_mint_build_failure {
            Box::new(BuildFailSource { inner })
        } else {
            Box::new(MintFailSource { inner })
        };
        let carrier = new_warmup_handoff_carrier();
        let cfg = config(
            &rows,
            &[ROOT, PEER],
            "POOL",
            AgenticPhase::Warmup,
            Some(2),
            carrier.clone(),
        );
        let ledger = Rc::new(RefCell::new(None));
        let final_ledger = ledger.clone();
        let task_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(source)),
                &cfg,
                None,
                &ledger,
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(PEER, 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        dispatcher.release(PEER, 0);
        ready_until(|| dispatcher.has(PEER, 1) && runtime.scheduler().task_count() == 2).await;
        assert_eq!(dispatcher.issued.borrow().len(), 3);
        // No await separates the releases: both real returns join the same
        // local ready batch, R0 first.
        dispatcher.release(ROOT, 0);
        dispatcher.release(PEER, 1);
        // R1 wires fourth in both arms (inline pre-mint, queued post-mint).
        ready_until(|| dispatcher.has(ROOT, 1)).await;
        let issued_at_boundary = dispatcher.issued.borrow().clone();
        // Settle the fourth wire and let the phase finish BEFORE asserting.
        dispatcher.release(ROOT, 1);
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        assert_eq!(issued_at_boundary.len(), 4);
        assert_eq!(
            issued_at_boundary[3],
            (ROOT.to_owned(), 1),
            "the fourth wire is R's own continuation in both arms"
        );
        assert!(
            !issued_at_boundary.contains(&(CHILD.to_owned(), 0)),
            "the child never reaches the wire in either arm"
        );
        let handoff = carrier.lock().unwrap().clone().unwrap();
        let peer = &handoff.lanes[&1];
        if post_mint_build_failure {
            assert_eq!(
                handoff.recycle_draws, 1,
                "the peer recycle observes the still-open budget while R1 is queued"
            );
            assert_eq!(
                peer.root_template, "POOL",
                "the exhausted peer lane recycled to the next sampler root"
            );
            assert_eq!(
                peer.members[0].next_turn_index, 0,
                "the drawn root defers at the spent quota and rides the handoff at cursor 0"
            );
        } else {
            assert_eq!(
                handoff.recycle_draws, 0,
                "R1's inline admission latches the budget before the peer recycle checks it"
            );
            assert_eq!(
                peer.root_template, PEER,
                "the exhausted peer keeps its original root, terminal at its played cursor"
            );
            assert!(peer.members.is_empty());
            assert_eq!(peer.completed_prefixes[PEER], 2);
        }
        // Never-issued identity custody (oracle: no credit, no gather entry,
        // rollback pops all bookkeeping): the failed child appears in NO
        // lane's handoff members in either arm, and R's lane carries only the
        // prefix-complete root.
        assert!(
            !handoff
                .lanes
                .values()
                .flat_map(|lane| lane.members.iter())
                .any(|member| member.template_id == CHILD),
            "the never-issued child must not leak its identity into the handoff"
        );
        let root_lane = &handoff.lanes[&0];
        assert!(
            root_lane.members.is_empty(),
            "R played to its authored end; no cursor rides its handoff lane"
        );
        assert_eq!(root_lane.completed_prefixes[ROOT], 2);
        let counts = final_ledger.borrow().as_ref().unwrap().borrow().snapshot();
        assert_eq!(counts.children_spawned, 0);
        assert_eq!(counts.children_errored, 1);
        assert_eq!(counts.parents_suspended, 0);
        assert_eq!(counts.parents_resumed, 0);
        assert_eq!(counts.joins_suppressed, 0);
    });
    assert!(!outcome.deadlocked);
}

/// Pre-mint failure: the child never enters the dispatch batch, the parent's
/// continuation stays inline, and the closed budget blocks the peer recycle.
#[test]
fn return_child_premint_failure_keeps_parent_continuation_inline() {
    child_mint_stage_case(false);
}

/// Post-mint first-turn build failure: the child entered the dispatch batch,
/// so the parent's continuation stays queued behind it and the peer's recycle
/// observes the still-open budget first (oracle gather-yield ordering).
#[test]
fn return_child_postmint_build_failure_defers_parent_continuation() {
    child_mint_stage_case(true);
}

#[test]
fn premint_failed_child_does_not_suspend_vacuous_next_join() {
    child_mint_stage_join_case(false, true);
}

#[test]
fn postmint_failed_child_does_not_suspend_vacuous_next_join() {
    child_mint_stage_join_case(true, true);
}

/// A final spawning parent has no continuation to defer. Post-mint rollback
/// must still wait for the child batch before making its lane recyclable.
fn final_parent_child_failure_recycle_order_case(post_mint_build_failure: bool) {
    const ROOT: &str = "R";
    const CHILD: &str = "R::sa:C";
    const PEER: &str = "A";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "return-child".into(),
            source_order: 0,
            child_session_ids: vec![CHILD.into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(2.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation(ROOT, CHILD, Some(ROOT), &[2.0]),
            conversation(PEER, PEER, None, &[0.0]),
            conversation("P0", "P0", None, &[0.0, 4.0]),
            conversation("P1", "P1", None, &[0.0, 4.0]),
        ];
        let inner = build_source(&rows);
        let source: Box<dyn ConversationSource> = if post_mint_build_failure {
            Box::new(BuildFailSource { inner })
        } else {
            Box::new(MintFailSource { inner })
        };
        let carrier = new_warmup_handoff_carrier();
        let mut cfg = config(
            &rows,
            &[ROOT, PEER],
            "P0",
            AgenticPhase::Warmup,
            Some(2),
            carrier.clone(),
        );
        let mut plan = (*cfg.lanes).clone();
        plan.recycle_roots = vec!["P0".into(), "P1".into()];
        plan.sampler_draws = 0;
        cfg.lanes = Arc::new(plan);
        let ledger = Rc::new(RefCell::new(None));
        let task_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(source)),
                &cfg,
                None,
                &ledger,
                false,
            )
            .await
        });
        ready_until(|| {
            dispatcher.has(ROOT, 0)
                && dispatcher.has(PEER, 0)
                && runtime.scheduler().task_count() == 2
        })
        .await;
        // Both callbacks are ready before either runs; R's final return first.
        dispatcher.release(ROOT, 0);
        dispatcher.release(PEER, 0);
        ready_until(|| dispatcher.has("P0", 0) && dispatcher.has("P1", 0)).await;
        let issued_at_boundary = dispatcher.issued.borrow().clone();
        dispatcher.release("P0", 0);
        dispatcher.release("P1", 0);
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        assert_eq!(issued_at_boundary.len(), 4);
        assert!(!issued_at_boundary.contains(&(CHILD.to_owned(), 0)));
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(handoff.recycle_draws, 2);
        // A post-mint failure yields before recycling, so the ready peer
        // consumes the shared sampler's first root instead of skipping by lane.
        let (root_draw, peer_draw) = if post_mint_build_failure {
            ("P1", "P0")
        } else {
            ("P0", "P1")
        };
        assert_eq!(handoff.lanes[&0].root_template, root_draw);
        assert_eq!(handoff.lanes[&1].root_template, peer_draw);
        // Preserve the independent timing proof: a post-mint child failure
        // yields to the already-ready peer before recycling the failed parent.
        let recycle_issue_order = vec![("P0".to_owned(), 0), ("P1".to_owned(), 0)];
        assert_eq!(&issued_at_boundary[2..], recycle_issue_order.as_slice());
        for lane in handoff.lanes.values() {
            assert_eq!(lane.members.len(), 1);
            assert_eq!(lane.members[0].next_turn_index, 1);
            assert_eq!(lane.completed_prefixes[&lane.root_template], 1);
        }
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn final_parent_premint_child_failure_recycles_before_ready_peer() {
    final_parent_child_failure_recycle_order_case(false);
}

#[test]
fn final_parent_postmint_child_failure_recycles_after_ready_peer() {
    final_parent_child_failure_recycle_order_case(true);
}

#[derive(Clone, Copy)]
enum PrimerFailure {
    Mint,
    Build,
}

/// Only the mandatory primer fails; a retry or later pressure build succeeds.
/// This prevents a later failure from hiding admission past the failed primer.
struct PrimerFailureSource {
    inner: Box<dyn ConversationSource>,
    failure: PrimerFailure,
    mint_attempts: Rc<std::cell::Cell<usize>>,
    build_attempts: Rc<RefCell<Vec<usize>>>,
}

impl ConversationSource for PrimerFailureSource {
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
        if template != "R::sa:C" {
            return self.inner.session_for(template, id);
        }
        let previous = self.mint_attempts.get();
        self.mint_attempts.set(previous + 1);
        if matches!(self.failure, PrimerFailure::Mint) && previous == 0 {
            anyhow::bail!("fixture mandatory primer mint failed");
        }
        let session = self.inner.session_for(template, id)?;
        if matches!(self.failure, PrimerFailure::Build) {
            return Ok(aiperf_core::dispatch::turn::SampledSession {
                backend: Rc::new(PrimerBuildFailureBackend {
                    inner: session.backend,
                    trials: self.build_attempts.clone(),
                }),
                ..session
            });
        }
        Ok(session)
    }
}

#[derive(Debug)]
struct PrimerBuildFailureBackend {
    inner: Rc<dyn aiperf_core::dispatch::turn::RuntimeSessionBackend>,
    trials: Rc<RefCell<Vec<usize>>>,
}

impl aiperf_core::dispatch::turn::RuntimeSessionBackend for PrimerBuildFailureBackend {
    fn available_turns(&self) -> usize {
        self.inner.available_turns()
    }

    fn reformat_current_turn(
        &self,
        turn: &mut TurnToSend,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<()> {
        self.inner.reformat_current_turn(turn, options)
    }

    fn build_first_turn(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        max_turns: Option<usize>,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner.build_first_turn(owner, max_turns, options)
    }

    fn build_turn_at(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        start_index: usize,
        max_turns: Option<usize>,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.trials.borrow_mut().push(start_index);
        if start_index == 0 {
            anyhow::bail!("fixture mandatory primer build failed");
        }
        self.inner
            .build_turn_at(owner, start_index, max_turns, options)
    }

    fn next_metadata(
        &self,
        turn_index: usize,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnMetadata> {
        self.inner.next_metadata(turn_index)
    }

    fn build_next_turn(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        current: &TurnToSend,
        response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn(owner, current, response, options)
    }

    fn build_next_turn_at(
        &self,
        owner: &aiperf_core::dispatch::turn::SampledSession,
        index: usize,
        num_turns: usize,
        response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        self.inner
            .build_next_turn_at(owner, index, num_turns, response, options)
    }
}

fn mandatory_primer_failure_case(failure: PrimerFailure, quota: Option<u32>) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let issued = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            log: issued.clone(),
        });
        let runtime = build_runtime(runtime_clock, dispatcher, crate::timing::Phase::Warmup);
        let mut root = conversation("R", "R", None, &[0.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "snapshot-child".into(),
            source_order: 0,
            child_session_ids: vec!["R::sa:C".into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(0.0),
            overlaps_parent_issue: false,
        });
        let rows = vec![
            root,
            conversation("R", "R::sa:C", Some("R"), &[0.0, 10.0, 20.0]),
        ];
        let carrier = new_warmup_handoff_carrier();
        let mut cfg = config(
            &rows,
            &["R"],
            "R",
            AgenticPhase::Warmup,
            quota,
            carrier.clone(),
        );
        let snapshot = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at("R", 5.0)
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.members.len(), 1);
        assert_eq!(snapshot.members[0].template_id, "R::sa:C");
        assert_eq!(snapshot.members[0].next_turn_index, 1);
        let mut plan = (*cfg.lanes).clone();
        plan.lanes[0] = snapshot;
        cfg.lanes = Arc::new(plan);
        let mint_attempts = Rc::new(std::cell::Cell::new(0));
        let build_attempts = Rc::new(RefCell::new(Vec::new()));
        let source: Box<dyn ConversationSource> = Box::new(PrimerFailureSource {
            inner: build_source(&rows),
            failure,
            mint_attempts: mint_attempts.clone(),
            build_attempts: build_attempts.clone(),
        });
        let ledger = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(source)),
            &cfg,
            None,
            &ledger,
            false,
        )
        .await
        .unwrap();
        // Assert only after genuine phase cleanup, including the expected RED
        // baseline's accidentally admitted pressure request, has completed.
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(
            runtime.has_fatal_error(),
            "mandatory primer failure must fail the phase"
        );
        assert!(
            carrier.lock().unwrap().is_none(),
            "failed warmup must publish no successful handoff"
        );
        assert!(
            issued.borrow().is_empty(),
            "no pressure request may bypass the failed primer"
        );
        assert_eq!(
            mint_attempts.get(),
            1,
            "failed primer mint must not be retried as pressure"
        );
        match failure {
            PrimerFailure::Mint => assert!(build_attempts.borrow().is_empty()),
            PrimerFailure::Build => assert_eq!(build_attempts.borrow().as_slice(), &[0]),
        }
        let counts = ledger.borrow().as_ref().unwrap().borrow().snapshot();
        assert_eq!(counts.children_spawned, 0);
        assert_eq!(
            counts.children_errored, 0,
            "primer preparation is not a causal child dispatch error"
        );
        assert_eq!(counts.children_truncated, 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn baseline_mandatory_primer_mint_failure_aborts_without_handoff() {
    mandatory_primer_failure_case(PrimerFailure::Mint, None);
}

#[test]
fn quota_mandatory_primer_mint_failure_cannot_retry_into_pressure() {
    mandatory_primer_failure_case(PrimerFailure::Mint, Some(1));
}

#[test]
fn baseline_mandatory_primer_build_failure_aborts_without_handoff() {
    mandatory_primer_failure_case(PrimerFailure::Build, None);
}

#[test]
fn quota_mandatory_primer_build_failure_cannot_skip_into_pressure() {
    mandatory_primer_failure_case(PrimerFailure::Build, Some(1));
}
