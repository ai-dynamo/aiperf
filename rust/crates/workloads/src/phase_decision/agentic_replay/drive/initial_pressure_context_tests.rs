// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-derived pressure submission/issue discriminator without wall-time assertions.

use std::collections::BTreeMap;
use tokio::sync::{Notify, oneshot};

use super::*;
use {
    crate::phase_decision::agentic_replay::phase::PRESSURE_ORDER_PROBE,
    crate::phase_decision::agentic_replay::phase::PressureOrderProbe,
};

// Keep the nonvirtual issuance branch while advancing authored scheduling waits
// on the same paused reactor as the gated request futures.
struct NonvirtualPressureClock(Rc<aiperf_core::clock::test_util::paused_clock::PausedClock>);

impl NonvirtualPressureClock {
    fn new() -> Rc<Self> {
        Rc::new(Self(
            aiperf_core::clock::test_util::paused_clock::PausedClock::new(),
        ))
    }
}

impl Clock for NonvirtualPressureClock {
    fn now_ns(&self) -> i64 {
        self.0.now_ns()
    }

    fn sleep(
        self: Rc<Self>,
        duration_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        self.0.clone().sleep(duration_ns)
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

const ROOT: &str = "117ebe75819d050f308a0a81647893abd02d";
const T_STAR_MS: f64 = 853_764.501_784_209_2;

type Issue = (String, String, usize);

#[derive(Default)]
struct ContextIssues(RefCell<Vec<Issue>>);

#[async_trait(?Send)]
impl aiperf_core::model::exchange::dispatch::TurnRecordProcessor for ContextIssues {
    fn on_issue(&self, credit: &aiperf_core::model::exchange::credit::IssuedCredit) {
        self.0.borrow_mut().push((
            credit.root_correlation_id.clone().unwrap(),
            credit.conversation_id.clone(),
            credit.turn_index,
        ));
    }

    async fn process(
        &self,
        _: &aiperf_core::model::exchange::credit::IssuedCredit,
        _: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

struct ContextGate {
    clock: Rc<dyn Clock>,
    pending: RefCell<Vec<oneshot::Sender<()>>>,
    changed: Notify,
}

impl ContextGate {
    async fn wait_count(&self, count: usize) {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.pending.borrow().len() >= count {
                return;
            }
            notified.await;
        }
    }

    fn release_all(&self) {
        for sender in self.pending.borrow_mut().drain(..) {
            sender.send(()).unwrap();
        }
    }

    fn release_in_context(&self, cross_thread: bool) {
        if !cross_thread {
            self.release_all();
            return;
        }
        let pending = self.pending.take();
        // Queue all remote wakes FIFO before the LocalSet can poll again.
        // Only Send channel endpoints cross the boundary, never Rc state.
        std::thread::spawn(move || {
            for sender in pending {
                sender.send(()).unwrap();
            }
        })
        .join()
        .unwrap();
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for ContextGate {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        assert_eq!(turn.is_spawn, turn.parent_correlation_id.is_some());
        let start_ns = self.clock.now_ns();
        let (sender, receiver) = oneshot::channel();
        self.pending.borrow_mut().push(sender);
        self.changed.notify_waiters();
        receiver.await.unwrap();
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
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
}

fn source_rows() -> Vec<ReconstructedConversation> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/initial_pressure_117e.json")).unwrap();
    let source = fixture["conversations"].as_array().unwrap();
    source
        .iter()
        .map(|metadata| {
            let id = metadata["conversation_id"].as_str().unwrap();
            let turns = metadata["turns"].as_array().unwrap();
            let times = turns
                .iter()
                .map(|turn| turn["timestamp_ms"].as_f64().unwrap())
                .collect::<Vec<_>>();
            let mut row = conversation(
                ROOT,
                id,
                metadata["parent_conversation_id"].as_str(),
                &times,
            );
            row.replay_scope_id = metadata["replay_scope_id"].as_str().unwrap().to_owned();
            for (turn, original) in row.turns.iter_mut().zip(turns) {
                turn.delay_ms = original["delay_ms"].as_f64();
                turn.api_time_ms = original["api_time_ms"].as_f64();
                turn.source_trace_id = original["source_trace_id"].as_str().unwrap().to_owned();
                turn.source_outer_idx = original["source_outer_idx"].as_i64().unwrap();
                turn.source_inner_idx = original["source_inner_idx"].as_i64();
                turn.source_kind = original["source_kind"].as_str().unwrap().to_owned();
                turn.theoretical_prefix_cache_hit_blocks =
                    original["theoretical_prefix_cache_hit_blocks"]
                        .as_i64()
                        .unwrap();
                turn.theoretical_prefix_cache_total_blocks =
                    original["theoretical_prefix_cache_total_blocks"]
                        .as_i64()
                        .unwrap();
            }
            for (source_order, branch) in
                metadata["branches"].as_array().unwrap().iter().enumerate()
            {
                let branch_id = branch["branch_id"].as_str().unwrap();
                let children = branch["child_conversation_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|child| child.as_str().unwrap().to_owned())
                    .collect::<Vec<_>>();
                let declaring = turns
                    .iter()
                    .position(|turn| {
                        turn["branch_ids"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|id| id.as_str() == Some(branch_id))
                    })
                    .unwrap();
                let start = branch["start_timestamp_ms"].as_f64();
                let parent = &row.turns[declaring];
                let overlaps = parent
                    .timestamp_ms
                    .zip(parent.api_time_ms)
                    .zip(start)
                    .is_some_and(|((timestamp, duration), start)| {
                        duration > 0.0 && start < timestamp + duration
                    });
                row.turns[declaring].spawn_branch.push(SpawnBranch {
                    branch_id: branch_id.to_owned(),
                    source_order,
                    child_session_ids: children.clone(),
                    background: branch["is_background"].as_bool().unwrap(),
                    mode_fork: branch["mode"].as_str() == Some("fork"),
                    start_timestamp_ms: start,
                    overlaps_parent_issue: overlaps,
                });
                for (index, turn) in turns.iter().enumerate() {
                    if turn["prerequisites"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|item| {
                            item["kind"].as_str() == Some("spawn_join")
                                && item["branch_id"].as_str() == Some(branch_id)
                        })
                    {
                        row.turns[index].join_prerequisite.push(JoinPrerequisite {
                            branch_id: branch_id.to_owned(),
                            child_session_ids: children.clone(),
                        });
                    }
                }
            }
            row
        })
        .collect()
}

struct ProbeGuard;

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        PRESSURE_ORDER_PROBE.with(|slot| *slot.borrow_mut() = None);
    }
}

async fn context_case(clock: Rc<dyn Clock>, width: usize) {
    context_case_with_release(clock, width, false).await;
}

async fn context_case_with_release(clock: Rc<dyn Clock>, width: usize, cross_thread: bool) {
    PRESSURE_ORDER_PROBE.with(|slot| *slot.borrow_mut() = Some(PressureOrderProbe::default()));
    let _probe_guard = ProbeGuard;
    let rows = source_rows();
    let snapshot = CanonicalTraceIndex::build(&rows)
        .unwrap()
        .snapshot_at(ROOT, T_STAR_MS)
        .unwrap()
        .unwrap();
    let states = snapshot
        .members
        .iter()
        .map(|member| (member.template_id.clone(), member.next_turn_index))
        .collect::<Vec<_>>();
    let mut expected_members = vec![(ROOT.to_owned(), 23)];
    let children = [
        ("subagent_004_6a00b9ff", 3),
        ("subagent_005_0ae5b9c5", 0),
        ("subagent_006_255c3e39", 0),
        ("subagent_007_5da4769e", 0),
        ("subagent_008_e3325228", 0),
        ("subagent_009_3e00fd36", 0),
    ]
    .map(|(child, index)| (format!("{ROOT}::sa:{child}"), index));
    expected_members.extend(children.iter().cloned());
    assert_eq!(
        states, expected_members,
        "actual source snapshot member/cursor premise"
    );
    let pressure_capacity = snapshot
        .members
        .iter()
        .filter(|member| member.next_turn_index > 0 && !member.waiting_on_children)
        .count()
        .max(1);
    assert_eq!(
        pressure_capacity, 1,
        "only the primed non-waiting child owns a pressure slot"
    );
    let carrier = new_warmup_handoff_carrier();
    let lane_roots = vec![ROOT; width];
    let mut cfg = config(
        &rows,
        &lane_roots,
        ROOT,
        AgenticPhase::Warmup,
        Some(6),
        carrier,
    );
    let mut plan = (*cfg.lanes).clone();
    plan.lanes = vec![snapshot; width];
    cfg.lanes = Arc::new(plan);
    cfg.burst_phase_starts = true;
    let gate = Rc::new(ContextGate {
        clock: clock.clone(),
        pending: RefCell::new(Vec::new()),
        changed: Notify::new(),
    });
    let expected_primer_ns = if clock.is_virtual() {
        0
    } else {
        crate::phase_decision::agentic_replay::SCHEDULE_START_LEAD_NS
    };
    let schedule_clock = clock.clone();
    let runtime = build_runtime(clock, gate.clone(), crate::timing::Phase::Warmup);
    let issues = Rc::new(ContextIssues::default());
    runtime.add_record_processor(issues.clone());
    let task_runtime = runtime.clone();
    let task = tokio::task::spawn_local(async move {
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            task_runtime,
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &Rc::new(RefCell::new(None)),
            false,
        )
        .await
    });
    gate.wait_count(2 * width).await;
    assert_eq!(
        schedule_clock.now_ns(),
        expected_primer_ns,
        "nonvirtual primers retain their authored scheduling lead"
    );
    assert_eq!(
        issues.0.borrow().len(),
        2 * width,
        "two mandatory primers per lane"
    );
    gate.release_in_context(cross_thread);
    // All six source turns admit in the same order, but only the frozen
    // per-lane send capacity may reach the held dispatcher at one time.
    for sent in (0..children.len()).step_by(pressure_capacity) {
        let wave = pressure_capacity.min(children.len() - sent) * width;
        gate.wait_count(wave).await;
        if sent == 0 {
            ready_until(|| {
                PRESSURE_ORDER_PROBE.with(|slot| {
                    slot.borrow()
                        .as_ref()
                        .is_some_and(|probe| probe.submitted.len() == children.len() * width)
                })
            })
            .await;
        }
        assert_eq!(
            gate.pending.borrow().len(),
            wave,
            "pressure must not exceed its primed lane slots"
        );
        gate.release_in_context(cross_thread);
    }
    task.await.unwrap().unwrap();
    let at_boundary = issues.0.borrow()[2 * width..].to_vec();
    let probe = PRESSURE_ORDER_PROBE.with(|slot| slot.borrow_mut().take().unwrap());
    assert!(!runtime.has_fatal_error());
    assert_eq!(runtime.scheduler().task_count(), 0);
    assert_eq!(runtime.admission_state().open_owner_sessions, 0);
    let mut issued_by_root = BTreeMap::<String, Vec<(String, usize)>>::new();
    for (root, conversation, turn) in at_boundary {
        issued_by_root
            .entry(root)
            .or_default()
            .push((conversation, turn));
    }
    assert_eq!(issued_by_root.len(), width);
    for lane in 0..width {
        let source = probe
            .members
            .iter()
            .filter(|entry| entry.lane == lane)
            .collect::<Vec<_>>();
        let submitted = probe
            .submitted
            .iter()
            .filter(|entry| entry.lane == lane)
            .collect::<Vec<_>>();
        let source_values = source
            .iter()
            .map(|entry| (entry.conversation_id.clone(), entry.turn_index))
            .collect::<Vec<_>>();
        let submitted_values = submitted
            .iter()
            .map(|entry| (entry.conversation_id.clone(), entry.turn_index))
            .collect::<Vec<_>>();
        let root_id = &source[0].root_id;
        let issued = &issued_by_root[root_id];
        eprintln!(
            "cross_thread={cross_thread} width={width} lane={lane} source={source_values:?} submitted={submitted_values:?} issued={issued:?} occurrences={:?}",
            source
                .iter()
                .map(|entry| entry.occurrence)
                .collect::<Vec<_>>()
        );
        assert_eq!(source_values, expected_members, "book/source order");
        assert_eq!(
            submitted_values, children,
            "dispatch submission order excludes waiting root"
        );
        assert_eq!(
            issued.as_slice(),
            children,
            "live-context source admission order"
        );
    }
}

#[test]
fn initial_pressure_actual_117e_issue_order_nonvirtual_driver() {
    for width in [1, 32] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            context_case(NonvirtualPressureClock::new(), width).await;
        });
    }
}

#[test]
fn initial_pressure_actual_117e_issue_order_sim_driver() {
    for width in [1, 32] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| context_case(runtime_clock, width));
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn initial_pressure_actual_117e_issue_order_cross_thread_nonvirtual_driver() {
    for width in [1, 32] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            context_case_with_release(NonvirtualPressureClock::new(), width, true).await;
        });
    }
}

#[test]
fn initial_pressure_actual_117e_issue_order_cross_thread_sim_driver() {
    for width in [1, 32] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| {
            context_case_with_release(runtime_clock, width, true)
        });
        assert!(!outcome.deadlocked);
    }
}
