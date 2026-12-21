// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native original-index requests retain one tree owner through child settlement.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::{RuntimeSessionBackend, TurnBuildOptions, TurnToSend};
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::phase_report::PhasedScheduledRunReport;
use aiperf_workloads::scheduling::scheduled::tree_owner::{TreeOwnerCloseStatus, TreeSessionLease};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRuntime, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use aiperf_workloads::timing::{
    GracePeriod, PhaseBranchStats, PhaseConfig, PhaseKind, PhaseObserver, PhaseStats,
    RoundRobinUrlSelector, StopConfig,
};
use async_trait::async_trait;
use uuid::Uuid;
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

fn source() -> Box<dyn ConversationSource> {
    let rows = ["root", "child-a", "child-b"]
        .into_iter()
        .map(|id| ReconstructedConversation {
            session_id: id.into(),
            replay_scope_id: "root".into(),
            parent_conversation_id: (id != "root").then(|| "root".into()),
            turns: (0..3)
                .map(|index| ReconstructedTurn {
                    timestamp_ms: Some(index as f64 * 100.0),
                    delay_ms: None,
                    api_time_ms: None,
                    source_trace_id: "source".into(),
                    source_outer_idx: index,
                    source_inner_idx: None,
                    source_kind: "weka_main".into(),
                    model: "model".into(),
                    max_tokens: 8,
                    raw_messages: vec![ChatMessage::plain("user", format!("{id}-{index}"))],
                    reset_context: false,
                    theoretical_prefix_cache_hit_blocks: 0,
                    theoretical_prefix_cache_total_blocks: 1,
                    input_kind: None,
                    spawn_branch: Vec::new(),
                    join_prerequisite: Vec::new(),
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &rows,
        false,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let id = RegistryId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&id, RawEndpointConfig::default())
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference {
                key,
                endpoint_id: id,
            },
        )
        .unwrap(),
    );
    let dataset = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(dataset),
            "model",
            8,
            resolver,
        )
        .unwrap(),
    )
}

struct Seen {
    template: String,
    correlation: String,
    index: usize,
    num_turns: usize,
    accounting: TurnAccounting,
    url: Option<u32>,
    backend: Rc<dyn RuntimeSessionBackend>,
    body: serde_json::Value,
}

struct Dispatcher {
    clock: Rc<dyn Clock>,
    delay_ns: i64,
    fail_children: bool,
    seen: RefCell<Vec<Seen>>,
    closed: RefCell<Vec<String>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for Dispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        assert!(!turn.session.backend.is_owner_managed());
        assert!(matches!(
            turn.request_body.as_ref(),
            Some(RequestBody::Views(_))
        ));
        self.seen.borrow_mut().push(Seen {
            template: turn.conversation_id.clone(),
            correlation: turn.x_correlation_id.clone(),
            index: turn.turn_index,
            num_turns: turn.num_turns,
            accounting: turn.accounting,
            url: turn.url_index,
            backend: turn.session.backend.clone(),
            body: serde_json::from_slice(&turn.request_body.as_ref().unwrap().to_wire()?)?,
        });
        let start = self.clock.now_ns();
        observer.on_admit(turn.uuid, start, 0);
        on_first_token(0);
        self.clock.clone().sleep(self.delay_ns).await;
        let end = self.clock.now_ns();
        let terminal = if self.fail_children && turn.agent_depth > 0 {
            ReplayTerminalStatus::Failed
        } else {
            ReplayTerminalStatus::Completed
        };
        observer.on_terminal(turn.uuid, terminal);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: start,
            end_ns: end,
            last_content_ns: Some(end),
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            chat_capture: None,
            http: Default::default(),
        })
    }

    fn close_session(&self, id: &str) {
        self.closed.borrow_mut().push(id.into());
    }
}

struct OwnerWorkload {
    source: RefCell<Box<dyn ConversationSource>>,
    rootless: bool,
    runtime: RefCell<Option<Rc<ScheduledRuntime>>>,
    backends: RefCell<HashMap<String, Rc<dyn RuntimeSessionBackend>>>,
    closed_pending: Rc<Cell<bool>>,
}

impl OwnerWorkload {
    fn turn(&self, template: &str, correlation: Uuid, root: Uuid, index: usize) -> TurnToSend {
        let session = self
            .source
            .borrow()
            .session_for(template, correlation.to_string())
            .unwrap();
        self.backends
            .borrow_mut()
            .insert(template.into(), session.backend.clone());
        let mut turn = session
            .build_turn_at(index, None, TurnBuildOptions::default())
            .unwrap();
        turn.root_correlation_id = Some(root.to_string());
        if correlation != root {
            turn.agent_depth = 1;
            turn.parent_correlation_id = Some(root.to_string());
        }
        turn
    }
}

#[async_trait(?Send)]
impl Workload for OwnerWorkload {
    fn name(&self) -> &'static str {
        "native_tree_owner"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        *self.runtime.borrow_mut() = Some(runtime.clone());
        let root = Uuid::from_u128(0x100);
        let lease = runtime.try_open_tree_owner(root, u64::from(!self.rootless))?;
        assert!(
            runtime
                .try_open_tree_owner(Uuid::from_u128(0x101), 0)
                .is_err()
        );
        let holder: Rc<RefCell<Option<TreeSessionLease>>> = Rc::new(RefCell::new(Some(lease)));
        if !self.rootless {
            assert!(
                runtime
                    .issue_tree_turn(
                        holder.borrow().as_ref().unwrap(),
                        self.turn("root", root, root, 2),
                        runtime.now_ns(),
                        None,
                        Box::new(|_, _| Box::pin(async {})),
                    )
                    .is_some()
            );
        }
        let children = if self.rootless {
            vec![("child-a", 1), ("child-b", 2)]
        } else {
            vec![("child-a", 1)]
        };
        let last = children.len() - 1;
        for (position, (template, index)) in children.into_iter().enumerate() {
            let runtime_for_child = runtime.clone();
            let holder = holder.clone();
            let closed_pending = self.closed_pending.clone();
            let child = self.turn(
                template,
                Uuid::from_u128(0x200 + position as u128),
                root,
                index,
            );
            let target = runtime.now_ns() + 50_000_000 + position as i64 * 10_000_000;
            runtime.scheduler().schedule_at_ns(
                target,
                Box::pin(async move {
                    let _ = runtime_for_child.issue_tree_turn(
                        holder.borrow().as_ref().unwrap(),
                        child,
                        target,
                        None,
                        Box::new(|_, _| Box::pin(async {})),
                    );
                    if position == last {
                        let status = holder
                            .borrow_mut()
                            .take()
                            .unwrap()
                            .close(SessionEnd::Finished);
                        closed_pending.set(matches!(status, TreeOwnerCloseStatus::Pending));
                    }
                }),
            );
        }
        // Delayed children are still part of this issuance strategy. Returning
        // early tells the phase runner to freeze sends and cancel their timers.
        runtime.scheduler().wait_idle().await;
        Ok(())
    }
}

use aiperf_workloads::timing::phase::SessionEnd;

struct NoopObserver;
impl PhaseObserver for NoopObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {}
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}
    fn on_phase_complete(&self, _: PhaseStats, _: Option<PhaseBranchStats>) {}
}

fn run(
    rootless: bool,
    fail_children: bool,
    stop: StopConfig,
    delay_ns: i64,
) -> (PhasedScheduledRunReport, Rc<OwnerWorkload>, Rc<Dispatcher>) {
    let clock = Rc::new(SimClock::new());
    let workload = Rc::new(OwnerWorkload {
        source: RefCell::new(source()),
        rootless,
        runtime: RefCell::new(None),
        backends: RefCell::new(HashMap::new()),
        closed_pending: Rc::new(Cell::new(false)),
    });
    let dispatcher = Rc::new(Dispatcher {
        clock: clock.clone(),
        delay_ns,
        fail_children,
        seen: RefCell::new(Vec::new()),
        closed: RefCell::new(Vec::new()),
    });
    let ancillary = ScheduledAncillaryPolicies {
        url_selector: Some(Box::new(
            RoundRobinUrlSelector::new(vec!["a".into(), "b".into()]).unwrap(),
        )),
        ..Default::default()
    };
    let grace = if stop.expected_duration_ns.is_some() {
        GracePeriod::Disabled
    } else {
        GracePeriod::Infinite
    };
    let config = PhaseConfig::new("profiling", PhaseKind::Profiling, stop)
        .with_grace_period(grace)
        .with_runtime_intervals(1_000_000, 1_000_000);
    let plan = ScheduledPhasePlan::new(config, workload.clone(), ancillary);
    let slot = Rc::new(RefCell::new(None));
    let result_slot = slot.clone();
    let clock_for_run = clock.clone();
    let dispatch = dispatcher.clone();
    let result = drive_sim(clock, move |_| async move {
        *result_slot.borrow_mut() = Some(
            run_scheduled_phases(
                vec![plan],
                clock_for_run,
                dispatch,
                Rc::new(NoopObserver),
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
            .unwrap(),
        );
    });
    assert!(!result.deadlocked);
    let report = slot.borrow_mut().take().unwrap();
    let runtime = workload.runtime.borrow().as_ref().unwrap().clone();
    assert_eq!(runtime.active_session_count(), 0);
    assert_eq!(runtime.active_url_index_count(), 0);
    assert_eq!(runtime.session_retire_errors(), 0);
    assert_eq!(report.phases[0].pending_branch_work, 0);
    (report, workload, dispatcher)
}

#[test]
fn original_final_root_holds_one_session_through_delayed_child() {
    let (report, workload, dispatcher) = run(
        false,
        false,
        StopConfig {
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        10_000_000,
    );
    let stats = &report.phases[0];
    assert_eq!(
        (
            stats.sent_sessions,
            stats.completed_sessions,
            stats.cancelled_sessions
        ),
        (1, 1, 0)
    );
    assert_eq!((stats.requests_sent, stats.requests_completed), (2, 2));
    assert_eq!(stats.total_session_turns, 1);
    assert!(workload.closed_pending.get());
    let rows = dispatcher.seen.borrow();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (rows[0].template.as_str(), rows[0].index, rows[0].num_turns),
        ("root", 2, 3)
    );
    assert_eq!(
        (rows[1].template.as_str(), rows[1].index, rows[1].num_turns),
        ("child-a", 1, 3)
    );
    assert_eq!(rows[0].accounting, TurnAccounting::OwnedRoot);
    assert_eq!(rows[1].accounting, TurnAccounting::DagChild);
    assert_eq!((rows[0].url, rows[1].url), (Some(0), Some(1)));
    for row in rows.iter() {
        assert!(Rc::ptr_eq(
            &row.backend,
            &workload.backends.borrow()[&row.template]
        ));
        assert!(
            row.body["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap()
                .ends_with(&row.index.to_string())
        );
        assert!(dispatcher.closed.borrow().contains(&row.correlation));
    }
}

#[test]
fn rootless_children_count_one_owner_even_with_a_terminal_failure() {
    for failed in [false, true] {
        let (report, _, dispatcher) = run(
            true,
            failed,
            StopConfig {
                expected_num_sessions: Some(1),
                ..Default::default()
            },
            10_000_000,
        );
        let stats = &report.phases[0];
        assert_eq!((stats.sent_sessions, stats.completed_sessions), (1, 1));
        assert_eq!(stats.total_session_turns, 0);
        assert_eq!(stats.requests_sent, 2);
        assert_eq!(stats.request_errors, if failed { 2 } else { 0 });
        assert!(
            dispatcher
                .seen
                .borrow()
                .iter()
                .all(|r| r.accounting == TurnAccounting::DagChild)
        );
    }
}

#[test]
fn request_cap_cancels_delayed_child_without_leaking_tree_owner() {
    let (report, _, dispatcher) = run(
        false,
        false,
        StopConfig {
            total_expected_requests: Some(1),
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        10_000_000,
    );
    assert_eq!(dispatcher.seen.borrow().len(), 1);
    assert_eq!(report.phases[0].sent_sessions, 1);
    assert_eq!(report.phases[0].requests_sent, 1);
    assert_eq!(report.phases[0].cancelled_sessions, 1);
}

#[test]
fn duration_abort_settles_owner_after_dispatch_callback_is_discarded() {
    let (report, _, _) = run(
        false,
        false,
        StopConfig {
            expected_num_sessions: Some(1),
            expected_duration_ns: Some(20_000_000),
            ..Default::default()
        },
        100_000_000,
    );
    assert_eq!(report.phases[0].sent_sessions, 1);
    assert_eq!(report.phases[0].cancelled_sessions, 1);
    assert_eq!(report.phases[0].in_flight_requests, 0);
}
