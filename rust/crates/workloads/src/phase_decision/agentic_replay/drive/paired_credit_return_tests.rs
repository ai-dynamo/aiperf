// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Same-batch real credit returns must preserve the oracle's peer admission order.

use super::*;
use crate::agentx::trajectory_snapshot::BranchDisposition;
use std::collections::BTreeMap;
use std::future::poll_fn;
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    crate::scheduling::scheduled::CreditReturnDemux,
    crate::scheduling::scheduled::TurnCreditReport,
    crate::scheduling::scheduled::TurnCreditReportKind,
    crate::scheduling::scheduled::TurnCreditTransport,
};
use {
    aiperf_core::request_execution::credit::CreditCancellation,
    aiperf_core::request_execution::credit::CreditResponses,
};

struct CreditBarrierRecorder {
    clock: Rc<dyn Clock>,
    pending: RefCell<BTreeMap<(String, usize), (TurnToSend, i64)>>,
    issued: RefCell<Vec<(String, usize)>>,
    reports: mpsc::Sender<TurnCreditReport>,
    incoming: RefCell<mpsc::Receiver<TurnCreditReport>>,
    read_order: RefCell<Vec<Uuid>>,
}

impl CreditBarrierRecorder {
    fn new(clock: Rc<dyn Clock>) -> Rc<Self> {
        let (reports, incoming) = mpsc::channel(16);
        Rc::new(Self {
            clock,
            pending: RefCell::new(BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
            reports,
            incoming: RefCell::new(incoming),
            read_order: RefCell::new(Vec::new()),
        })
    }

    fn has(&self, conversation: &str, index: usize) -> bool {
        self.pending
            .borrow()
            .contains_key(&(conversation.into(), index))
    }

    fn release(&self, conversation: &str, index: usize) -> Uuid {
        let (turn, start_ns) = self
            .pending
            .borrow_mut()
            .remove(&(conversation.into(), index))
            .expect("only an actually routed credit can return");
        let uuid = turn.uuid;
        self.reports
            .try_send(TurnCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid,
                kind: TurnCreditReportKind::CreditReturn(Box::new(Ok(TurnDispatchOutcome {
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
                }))),
            })
            .expect("the bounded fixture queue has room for both real returns");
        uuid
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for CreditBarrierRecorder {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("this control must use centralized credit placement")
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl TurnCreditTransport for CreditBarrierRecorder {
    fn send_credit(
        &self,
        turn: TurnToSend,
        _: CreditCancellation,
        _: CreditResponses,
    ) -> anyhow::Result<()> {
        let key = (turn.conversation_id.clone(), turn.turn_index);
        self.issued.borrow_mut().push(key.clone());
        assert!(
            self.pending
                .borrow_mut()
                .insert(key, (turn, self.clock.now_ns()))
                .is_none()
        );
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        let report = poll_fn(|cx| self.incoming.borrow_mut().poll_recv(cx)).await;
        if let Some(report) = &report {
            self.read_order.borrow_mut().push(report.uuid);
        }
        report
    }

    fn cancel_credits(&self) {
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        for (_, (turn, _)) in pending {
            self.reports
                .try_send(TurnCreditReport {
                    origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                    uuid: turn.uuid,
                    kind: TurnCreditReportKind::Cancelled,
                })
                .expect("all pending fixture cancellations fit the report queue");
        }
    }

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

fn paired_credit_case(quota: u32, reverse: bool) {
    const ROOT: &str = "R";
    const S: &str = "R::sa:S";
    const C: &str = "R::sa:C";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let dispatcher = CreditBarrierRecorder::new(runtime_clock.clone());
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        runtime.enable_credit_dispatch().unwrap();
        let demux = CreditReturnDemux::new(dispatcher.clone());
        demux.attach(runtime.clone());
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 4.0]);
        for (index, branch_id, child, source_order, start) in
            [(0, "spawn-S", S, 0, 2.0), (1, "spawn-C", C, 1, 5.0)]
        {
            root.turns[index].spawn_branch.push(SpawnBranch {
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
        assert_eq!(cfg.lanes.lanes[0].members.len(), 2);
        assert_eq!(
            cfg.lanes.lanes[0]
                .branches
                .iter()
                .filter(|branch| branch.disposition == BranchDisposition::Unborn)
                .count(),
            2,
            "the original S and C branches must remain unborn",
        );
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
            dispatcher.has(ROOT, 2) && dispatcher.has(S, 0) && runtime.scheduler().task_count() == 2
        })
        .await;
        assert_eq!(runtime.admission_state().requests_sent, 6);
        // Both reports are buffered before the sole demux can poll again.
        let pair = if reverse {
            [dispatcher.release(S, 0), dispatcher.release(ROOT, 2)]
        } else {
            [dispatcher.release(ROOT, 2), dispatcher.release(S, 0)]
        };
        let new_wires = (quota - 3) as usize;
        ready_until(|| {
            dispatcher.issued.borrow().len() == quota as usize + 3
                && dispatcher.pending.borrow().len() == new_wires
                && runtime.scheduler().task_count() == new_wires
        })
        .await;
        assert_eq!(&dispatcher.read_order.borrow()[4..6], &pair);
        let order = dispatcher.issued.borrow()[6..].to_vec();
        let pending = dispatcher
            .pending
            .borrow()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for (conversation, index) in pending {
            dispatcher.release(&conversation, index);
        }
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();
        runtime.scheduler().wait_idle().await;
        demux.detach(&runtime);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        let expected = if quota == 4 {
            vec![(S.to_owned(), 1)]
        } else {
            vec![(S.to_owned(), 1), (C.to_owned(), 0)]
        };
        assert_eq!(
            order, expected,
            "same-batch credit returns: quota={quota}, reverse={reverse}"
        );
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(handoff.recycle_draws, 0);
        let lane = &handoff.lanes[&0];
        assert_eq!(lane.completed_prefixes[ROOT], 3);
        assert_eq!(lane.completed_prefixes[&seed], 2);
        assert!(!lane.members.iter().any(|member| member.template_id == seed));
        let s = lane
            .members
            .iter()
            .find(|member| member.template_id == S)
            .unwrap();
        assert_eq!(s.next_turn_index, 2);
        assert_eq!(lane.completed_prefixes[S], 2);
        if quota == 4 {
            let c = lane
                .members
                .iter()
                .find(|member| member.template_id == C)
                .unwrap();
            assert_eq!(c.next_turn_index, 0);
        } else {
            assert!(!lane.members.iter().any(|member| member.template_id == C));
            assert_eq!(lane.completed_prefixes[C], 1);
        }
    });
    assert!(!result.deadlocked);
}

#[test]
fn paired_credit_returns_preserve_the_last_credit_for_a_ready_peer() {
    paired_credit_case(4, false);
}

#[test]
fn paired_credit_returns_keep_peer_before_child_with_open_credit() {
    paired_credit_case(5, false);
}

#[test]
fn reversed_credit_returns_preserve_the_last_credit_for_a_ready_peer() {
    paired_credit_case(4, true);
}

#[test]
fn reversed_credit_returns_keep_peer_before_child_with_open_credit() {
    paired_credit_case(5, true);
}
