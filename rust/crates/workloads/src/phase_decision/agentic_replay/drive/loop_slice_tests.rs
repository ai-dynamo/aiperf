// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loop-scenario (AgentPerf v2) profiling on the virtual clock: per-lane loop
//! recycling with laps, slice stamping of root and subagent turns, the finish
//! once every lane has replayed past its slice, and the unfinished-slice
//! warning (oracle `agentic_replay.py` `_mark_outside_slice`,
//! `_finish_lane_past_its_slice`, `next_loop_root`, `finalize_phase`).
//!
//! Fixture: two roots end to end on a 700 ms loop, two lanes, no burn-in, so
//! each lane's slice is 350 ms. Lane 0 enters at `R0` (t = 0); lane 1's entry
//! (350) is past `R0`'s last turn, so it starts at `R1` (t = 400).
//!
//! | root | turns (ms)         | child (ms)  |
//! |------|--------------------|-------------|
//! | `R0` | 0, 100, 200, 300   | `K0` 10, 50 |
//! | `R1` | 400, 450, 600, 700 | `K1` 420, 430 |
//!
//! Each request takes 1 ms of virtual time.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::agentx::loader::{JoinPrerequisite, SpawnBranch};
use crate::agentx::scenario::LoopRules;
use crate::agentx::synth::ChatMessage;
use crate::agentx::weka_dataset::{TrajectoryLaneOptions, select_loop_trajectory_lanes};
use crate::timing::StopConfig;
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
use aiperf_test_support::tracing_capture::capture_logs;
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

/// One dispatched request as the server saw it.
#[derive(Clone, Debug, PartialEq)]
struct Sent {
    conversation: String,
    turn_index: usize,
    outside_slice: bool,
    slice_lane: Option<u32>,
    at_ms: i64,
}

/// Records every dispatched turn and answers after 1 ms of virtual time.
struct Recorder {
    clock: Rc<dyn Clock>,
    log: Rc<RefCell<Vec<Sent>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for Recorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.log.borrow_mut().push(Sent {
            conversation: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            outside_slice: turn.outside_slice,
            slice_lane: turn.slice_lane,
            at_ms: start_ns / MS,
        });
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

fn turn(timestamp_ms: f64, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: Some(1.0),
        source_trace_id: "loop-source".into(),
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

/// A root with one child fired from turn 0 and joined at turn 1.
fn tree(
    root: &str,
    child: &str,
    turns: &[f64],
    child_turns: &[f64],
) -> [ReconstructedConversation; 2] {
    let mut parent = conversation(root, root, None, turns);
    parent.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: format!("{root}-branch"),
        source_order: 0,
        child_session_ids: vec![child.into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(child_turns[0]),
        overlaps_parent_issue: false,
    });
    parent.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: format!("{root}-branch"),
        child_session_ids: vec![child.into()],
    });
    [parent, conversation(root, child, Some(root), child_turns)]
}

fn rows() -> Vec<ReconstructedConversation> {
    let [r0, k0] = tree("R0", "K0", &[0.0, 100.0, 200.0, 300.0], &[10.0, 50.0]);
    let [r1, k1] = tree("R1", "K1", &[400.0, 450.0, 600.0, 700.0], &[420.0, 430.0]);
    vec![r0, k0, r1, k1]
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

/// The production loop selector over the fixture, as the lowering calls it.
fn loop_config(rows: &[ReconstructedConversation]) -> AgenticReplayConfig {
    let selected = select_loop_trajectory_lanes(
        rows,
        &LoopRules::new(0.0, 0.0, vec![1.0], 3_600.0).unwrap(),
        &TrajectoryLaneOptions {
            concurrency: 2,
            base_seed: 0,
            start_min_ratio: 0.0,
            start_max_ratio: 1.0,
            allow_dataset_wrap: true,
            cache_bust_enabled: false,
            expected_num_sessions: None,
            full_pass: false,
            total_expected_requests: None,
            expected_duration_sec: None,
        },
    )
    .unwrap();
    assert_eq!(
        selected
            .lanes
            .iter()
            .map(|lane| lane.root_id.as_str())
            .collect::<Vec<_>>(),
        ["R0", "R1"]
    );
    AgenticReplayConfig {
        phase: AgenticPhase::Profiling,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "loop-slices".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 2,
        lanes: Arc::new(AgenticLanePlan {
            lanes: selected.lanes,
            recycle_roots: selected.recycle_roots,
            sampler_draws: selected.sampler_draws,
            loop_layout: selected.loop_layout,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: None,
    }
}

/// What one profiling run produced.
struct Outcome {
    sent: Vec<Sent>,
    end_ms: i64,
    /// `(root_index, laps)` of each lane's loop cursor at the end.
    cursors: Vec<(usize, u64)>,
    is_loop_finished: bool,
    has_fatal_error: bool,
}

fn run_profiling(stop: StopConfig) -> Outcome {
    run_profiling_rows(rows(), stop)
}

fn run_profiling_rows(rows: Vec<ReconstructedConversation>, stop: StopConfig) -> Outcome {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = Rc::new(RefCell::new(None));
    let slot = result.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let log = Rc::new(RefCell::new(Vec::new()));
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(Recorder {
                clock: runtime_clock,
                log: log.clone(),
            }),
            stop,
            true,
            crate::timing::Phase::Profiling,
        );
        let cfg = loop_config(&rows);
        let ledger_slot: super::super::phase::LedgerSlot = Rc::new(RefCell::new(None));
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
        let driver = driver_slot.borrow().clone().unwrap();
        let layout = cfg.lanes.loop_layout.as_ref().unwrap();
        let cursors = (0..2)
            .map(|lane| {
                let cursor = driver.book().borrow().loop_cursor(lane, layout).unwrap();
                (cursor.root_index(), cursor.laps())
            })
            .collect();
        *slot.borrow_mut() = Some(Outcome {
            sent: log.borrow().clone(),
            end_ms: runtime.now_ns() / MS,
            cursors,
            is_loop_finished: driver.is_loop_finished(),
            has_fatal_error: runtime.has_fatal_error(),
        });
    });
    assert!(!outcome.deadlocked);
    result.borrow_mut().take().unwrap()
}

/// The full loop: slices stamped per lane (subagents with their tree), both
/// lanes recycle along the loop (lane 1 wraps with a lap), and the last lane
/// past its slice ends issuance: no later root, continuation or child turn
/// is sent, and the phase ends once the in-flight requests return.
#[test]
fn loop_profiling_stamps_slices_recycles_along_the_loop_and_finishes() {
    let outcome = run_profiling(StopConfig::default());
    assert!(!outcome.has_fatal_error);
    let last_send_ms = outcome.sent.iter().map(|sent| sent.at_ms).max().unwrap();
    let mut sent: Vec<_> = outcome
        .sent
        .iter()
        .map(|sent| {
            (
                sent.conversation.as_str(),
                sent.turn_index,
                sent.outside_slice,
                sent.slice_lane,
            )
        })
        .collect();
    sent.sort_unstable();
    let recycled_at = |conversation: &str| {
        outcome
            .sent
            .iter()
            .filter(|sent| sent.conversation == conversation && sent.turn_index == 0)
            .map(|sent| sent.at_ms)
            .max()
            .unwrap()
    };
    assert_eq!(
        sent,
        [
            // Lane 0 measures R0 and its subagent K0.
            ("K0", 0, false, Some(0)),
            ("K0", 1, false, Some(0)),
            // Lane 1 measures R1 and its subagent K1.
            ("K1", 0, false, Some(1)),
            ("K1", 1, false, Some(1)),
            ("R0", 0, false, Some(0)),
            // Lane 1 recycles into R0 on its next lap: not its slice.
            ("R0", 0, true, None),
            ("R0", 1, false, Some(0)),
            ("R0", 2, false, Some(0)),
            ("R0", 3, false, Some(0)),
            ("R1", 0, false, Some(1)),
            // Lane 0 recycles into R1: lane 1's slice, not lane 0's.
            ("R1", 0, true, None),
            ("R1", 1, false, Some(1)),
            ("R1", 2, false, Some(1)),
            // t = 700 is the loop seam, place 0 of the next lap.
            ("R1", 3, true, None),
        ]
    );
    // Lane 1 passed its slice at the R1 t = 700 return and lane 0 at its
    // recycled R1 return, which ended issuance: neither recycled tree sent a
    // child or a second turn, and the phase ended once those requests
    // returned rather than waiting out the recorded schedule.
    assert!(outcome.is_loop_finished);
    assert_eq!(recycled_at("R0"), last_send_ms);
    assert_eq!(recycled_at("R1"), last_send_ms);
    assert_eq!(outcome.end_ms, last_send_ms + 1);
    // Both lanes advanced one root along the loop; lane 1 wrapped with a lap.
    assert_eq!(outcome.cursors, [(1, 0), (0, 1)]);
}

/// Every lane is still in its slice when a request cap ends the phase: the
/// driver warns once that the results do not cover the whole loop.
#[test]
fn a_phase_cut_short_warns_that_slices_are_unfinished() {
    let (outcome, captured) = capture_logs(|| {
        run_profiling(StopConfig {
            total_expected_requests: Some(4),
            ..StopConfig::default()
        })
    });
    assert_eq!(outcome.sent.len(), 4);
    assert!(!outcome.is_loop_finished);
    assert_eq!(
        captured
            .matches(
                "Loop: stopped with 2 of 2 slices unfinished, so these results do not cover the whole loop."
            )
            .count(),
        1,
        "{captured}"
    );
    assert!(!captured.contains("passed its slice"), "{captured}");
}

/// The finish is logged lane by lane as each passes its slice.
#[test]
fn each_lane_past_its_slice_is_logged_with_the_lanes_left() {
    let (_, captured) = capture_logs(|| run_profiling(StopConfig::default()));
    let first = captured.find("Loop: lane 1 passed its slice, 1 left");
    let last = captured.find("Loop: lane 0 passed its slice, 0 left");
    assert!(
        first.is_some() && last.is_some() && first < last,
        "{captured}"
    );
    assert!(!captured.contains("slices unfinished"), "{captured}");
    // Both lanes measured their slice, so neither is reported unmeasured.
    assert!(
        !captured.contains("without sending a measured request"),
        "{captured}"
    );
}

/// A source turn with no recorded timestamp has no loop place. It is sent
/// outside every slice on each lap, but warned about once per source turn
/// rather than on every send; partial timestamps are not refused.
#[test]
fn an_untimed_turn_is_warned_once_however_often_it_is_sent() {
    let mut rows = rows();
    // R1's first turn: the root still has timed turns, so it keeps its place
    // on the loop, and both lanes send this turn.
    rows[2].turns[0].timestamp_ms = None;
    let (outcome, captured) = capture_logs(|| run_profiling_rows(rows, StopConfig::default()));
    assert!(!outcome.has_fatal_error);
    let untimed: Vec<&Sent> = outcome
        .sent
        .iter()
        .filter(|sent| sent.conversation == "R1" && sent.turn_index == 0)
        .collect();
    assert!(untimed.len() >= 2, "{:?}", outcome.sent);
    assert!(
        untimed
            .iter()
            .all(|sent| sent.outside_slice && sent.slice_lane.is_none())
    );
    assert_eq!(
        captured.matches("No loop place for \"R1\"").count(),
        1,
        "{captured}"
    );
}
