// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Activity balance and binding lifetime at the canonical AgentX driver seam.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use crate::agentx::replay_dependencies::ReplayTurnKey;
use crate::agentx::replay_gate::ReplayTurn;
use crate::agentx::synth::ChatMessage;
use crate::agentx::trajectory_snapshot::CanonicalTraceIndex;
use crate::timing::StopConfig;
use crate::timing::phase::SessionEnd;
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use async_trait::async_trait;
use tokio::sync::Notify;
use uuid::Uuid;
use {crate::agentx::loader::ReconstructedConversation, crate::agentx::loader::ReconstructedTurn};
use {
    crate::multiturn::ConversationSource, crate::multiturn::NativeDatasetConversationSource,
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::prepare_resident_dataset,
};
use {aiperf_core::dispatch::turn::TurnBuildOptions, aiperf_core::dispatch::turn::TurnToSend};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};

use crate::phase_decision::agentic_replay::instance::{InstanceBook, ParkedTurn};
use crate::phase_decision::agentic_replay::phase::{
    INITIAL_IDLE_ORDER_PROBE, InitialIdleOrderEvent, arm_initial_profiling_members,
};
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::AgenticReplayWorkload,
    crate::phase_decision::agentic_replay::SYSTEM_IDLE_GROUP,
    crate::phase_decision::agentic_replay::SystemIdleObserver,
    crate::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    crate::phase_decision::agentic_replay::drive::DispatchKind,
    crate::phase_decision::agentic_replay::drive::DriveConfig,
    crate::phase_decision::agentic_replay::drive::Driver,
    crate::phase_decision::agentic_replay::drive::ParkedDispatch,
    crate::phase_decision::agentic_replay::drive::PreparedInitialMember,
};
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};
use {
    crate::scheduling::scheduled::ScheduledRuntime, crate::scheduling::scheduled::TurnDispatcher,
    crate::scheduling::scheduled::TurnLifecycleObserver, crate::scheduling::scheduled::Workload,
};

const MS: i64 = 1_000_000;

// This component dispatcher supplies only a terminal or a pending response. It
// never calls measurement observers or supplies records; capture is covered by
// the separate actual-executor regression.
struct TerminalDispatcher {
    clock: Rc<dyn Clock>,
    terminal: Option<ReplayTerminalStatus>,
    calls: Cell<usize>,
    entered: Notify,
}

impl TerminalDispatcher {
    fn new(clock: Rc<dyn Clock>, terminal: Option<ReplayTerminalStatus>) -> Rc<Self> {
        Rc::new(Self {
            clock,
            terminal,
            calls: Cell::new(0),
            entered: Notify::new(),
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for TerminalDispatcher {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.calls.set(self.calls.get() + 1);
        self.entered.notify_one();
        let Some(terminal) = self.terminal else {
            return std::future::pending().await;
        };
        let start_ns = self.clock.now_ns();
        self.clock.clone().sleep(MS).await;
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            chat_capture: None,
            http: Default::default(),
        })
    }
}

struct RejectIssue(Cell<usize>);

impl TurnLifecycleObserver for RejectIssue {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        self.0.set(self.0.get() + 1);
        false
    }

    fn on_first_token(&self, _: Uuid) {}
    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
}

fn runtime(clock: Rc<dyn Clock>, dispatcher: Rc<dyn TurnDispatcher>) -> Rc<ScheduledRuntime> {
    crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        dispatcher,
        StopConfig::default(),
        false,
        crate::timing::Phase::Profiling,
    )
}

fn rows() -> Vec<ReconstructedConversation> {
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: (0..2)
            .map(|index| ReconstructedTurn {
                timestamp_ms: Some(index as f64 * 10.0),
                delay_ms: (index > 0).then_some(9.0),
                api_time_ms: Some(1.0),
                source_trace_id: "balance-source".into(),
                source_outer_idx: index,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "test-model".into(),
                max_tokens: 1,
                raw_messages: vec![ChatMessage::plain("user", format!("turn-{index}"))],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }]
}

fn source(rows: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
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

fn config(rows: &[ReconstructedConversation]) -> AgenticReplayConfig {
    let trace_index = CanonicalTraceIndex::build(rows).unwrap();
    let snapshots = rows
        .iter()
        .map(|conversation| {
            trace_index
                .snapshot_at(&conversation.session_id, 0.0)
                .unwrap()
                .unwrap()
        })
        .collect::<Vec<_>>();
    let recycle_roots = rows
        .iter()
        .map(|conversation| conversation.session_id.clone())
        .collect::<Vec<_>>();
    AgenticReplayConfig {
        phase: AgenticPhase::Profiling,
        system_idle_gap_cap_ms: Some(10.0),
        burst_phase_starts: false,
        benchmark_id: "idle-activity-balance".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: snapshots,
            recycle_roots,
            sampler_draws: rows.len() as u64,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: None,
    }
}

fn driver(runtime: Rc<ScheduledRuntime>, idle: Rc<SystemIdleObserver>) -> Rc<Driver> {
    driver_with_root_cap(runtime, idle, None)
}

fn driver_with_root_cap(
    runtime: Rc<ScheduledRuntime>,
    idle: Rc<SystemIdleObserver>,
    root_cap_seconds: Option<f64>,
) -> Rc<Driver> {
    driver_with_root_cap_and_rows(runtime, idle, root_cap_seconds, rows())
}

fn driver_with_root_cap_and_rows(
    runtime: Rc<ScheduledRuntime>,
    idle: Rc<SystemIdleObserver>,
    root_cap_seconds: Option<f64>,
    rows: Vec<ReconstructedConversation>,
) -> Rc<Driver> {
    let mut config = config(&rows);
    config.root_idle_gap_cap_seconds = root_cap_seconds;
    let (shapes, by_root) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&config.trees).unwrap();
    let book = InstanceBook::realize_plan(
        &config.lanes,
        &shapes,
        &by_root,
        config.benchmark_id.clone(),
        config.cache_bust_target,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    let gate = super::prepare_replay_gate(
        &book,
        super::prepare_predecessors(&shapes),
        config.root_idle_gap_cap_seconds,
        true,
    )
    .unwrap();
    let driver = Driver::new(
        runtime,
        Rc::new(RefCell::new(source(&rows))),
        Rc::new(RefCell::new(book)),
        Rc::new(shapes),
        config.lanes.clone(),
        Some(idle),
        DriveConfig {
            phase: AgenticPhase::Profiling,
            priming: false,
            chain: false,
            zero_idle: false,
            build_options: TurnBuildOptions::default(),
            quota_per_lane: None,
            recycle_on_drain: false,
            gate_active: true,
            fail_fast: false,
        },
        Rc::new(RefCell::new(
            crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger::default(),
        )),
        gate,
    );
    driver.open_leases();
    driver
}

fn first_turn(driver: &Rc<Driver>) -> TurnToSend {
    driver.ensure_session(0, 0).unwrap();
    let mut turn = {
        let book = driver.book.borrow();
        book.lanes[0].as_ref().unwrap().members[0]
            .session
            .as_ref()
            .unwrap()
            .build_turn_at(0, None, driver.cfg.build_options)
            .unwrap()
    };
    driver.stamp_identity(0, 0, &mut turn);
    turn
}

fn activity(idle: &SystemIdleObserver) -> (HashSet<Uuid>, Option<i64>, u64) {
    let gate = idle.gate.borrow();
    (gate.arrived.clone(), gate.idle_started_ns, gate.generation)
}

fn probe(runtime: &Rc<ScheduledRuntime>, target_ns: i64) -> Rc<Cell<Option<i64>>> {
    let fired = Rc::new(Cell::new(None));
    let seen = fired.clone();
    let runtime_for_probe = runtime.clone();
    runtime.scheduler().schedule_grouped_at_ns(
        target_ns,
        &[SYSTEM_IDLE_GROUP.into()],
        Box::pin(async move { seen.set(Some(runtime_for_probe.now_ns())) }),
    );
    fired
}

fn root_probe(
    runtime: &Rc<ScheduledRuntime>,
    root_id: &str,
    target_ns: i64,
) -> Rc<Cell<Option<i64>>> {
    let fired = Rc::new(Cell::new(None));
    let seen = fired.clone();
    let runtime_for_probe = runtime.clone();
    runtime.scheduler().schedule_grouped_at_ns(
        target_ns,
        &[root_id.to_owned()],
        Box::pin(async move { seen.set(Some(runtime_for_probe.now_ns())) }),
    );
    fired
}

fn root_id(driver: &Driver) -> String {
    driver.book.borrow().lanes[0]
        .as_ref()
        .unwrap()
        .root_id()
        .to_string()
}

#[test]
fn system_idle_drain_preserves_the_original_idle_interval() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher.clone());
        let idle = SystemIdleObserver::new(10.0);
        let binding = idle.bind_runtime(runtime.clone());
        let fired = probe(&runtime, 100 * MS);
        runtime.scheduler().wait_idle().await;
        let idle_started = activity(&idle).1;
        drop(binding);
        assert_eq!(fired.get(), Some(10 * MS));
        assert_eq!(dispatcher.calls.get(), 0);
        assert_eq!(
            idle_started,
            Some(0),
            "a cap firing does not begin a new request-idle interval"
        );
    });
    assert!(!result.deadlocked);
}

#[test]
fn system_idle_drain_rechecks_after_a_nonissuing_callback() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher.clone());
        let idle = SystemIdleObserver::new(10.0);
        let binding = idle.bind_runtime(runtime.clone());
        let first = probe(&runtime, 100 * MS);
        let second = probe(&runtime, 1000 * MS);
        runtime.scheduler().wait_idle().await;
        drop(binding);
        assert_eq!(dispatcher.calls.get(), 0);
        assert_eq!(first.get(), Some(10 * MS));
        assert_eq!(
            second.get(),
            Some(10 * MS),
            "the first callback drains without a request; the original idle cap remains expired"
        );
    });
    assert!(!result.deadlocked);
}

#[test]
fn same_deadline_nonissuing_peer_does_not_cap_while_a_real_request_is_active() {
    for issue_first in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let dispatcher =
                TerminalDispatcher::new(runtime_clock.clone(), Some(ReplayTerminalStatus::Failed));
            let runtime = runtime(runtime_clock, dispatcher.clone());
            let idle = SystemIdleObserver::new(10.0);
            let _binding = idle.bind_runtime(runtime.clone());
            let driver = driver(runtime.clone(), idle.clone());
            let removed = Rc::new(RefCell::new(None));
            let detached = removed.clone();
            let issuing_driver = driver.clone();
            let issue = Box::pin(async move {
                issuing_driver.issue(
                    0,
                    0,
                    first_turn(&issuing_driver),
                    10 * MS,
                    DispatchKind::Member,
                );
                // Retain the real lease while preventing subsequent member work.
                *detached.borrow_mut() = issuing_driver.book.borrow_mut().lanes[0].take();
            });
            let schedule_issue = || {
                runtime.scheduler().schedule_grouped_at_ns(
                    100 * MS,
                    &[SYSTEM_IDLE_GROUP.into()],
                    issue,
                );
            };
            let peer = if issue_first {
                schedule_issue();
                probe(&runtime, 100 * MS)
            } else {
                let peer = probe(&runtime, 100 * MS);
                schedule_issue();
                peer
            };
            let later = probe(&runtime, 1000 * MS);
            runtime.scheduler().wait_idle().await;
            assert_eq!(peer.get(), Some(10 * MS));
            assert_eq!(dispatcher.calls.get(), 1);
            assert_eq!(runtime.admission_state().requests_sent, 1);
            assert_eq!(
                later.get(),
                Some(21 * MS),
                "the peer cannot advance work before the real return at 11ms plus the idle cap"
            );
            assert_eq!(activity(&idle).1, Some(11 * MS));
            let mut removed = removed.borrow_mut().take().unwrap();
            removed.lease.take().unwrap().close(SessionEnd::Finished);
            assert_eq!(runtime.admission_state().open_owner_sessions, 0);
            assert_eq!(runtime.session_retire_errors(), 0);
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn stale_binding_drop_cannot_unregister_a_later_drain_observer() {
    for reuse_runtime in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let old_runtime = runtime(runtime_clock.clone(), dispatcher.clone());
            let next_runtime = if reuse_runtime {
                old_runtime.clone()
            } else {
                runtime(runtime_clock, dispatcher)
            };
            let idle = SystemIdleObserver::new(10.0);
            let old_binding = idle.bind_runtime(old_runtime);
            let next_binding = idle.bind_runtime(next_runtime.clone());
            drop(old_binding);
            let first = probe(&next_runtime, 100 * MS);
            let second = probe(&next_runtime, 1000 * MS);
            next_runtime.scheduler().wait_idle().await;
            assert_eq!(first.get(), Some(10 * MS));
            assert_eq!(second.get(), Some(10 * MS));
            assert!(idle.runtime.borrow().is_some());
            drop(next_binding);
            assert!(idle.runtime.borrow().is_none());
        });
        assert!(!result.deadlocked);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedEvent {
    level: tracing::Level,
    message: String,
    has_root_field: bool,
    has_shifted_ns_field: bool,
}

/// Capture DEBUG and higher events without the global INFO-level capture or
/// the oracle subscriber's additional `bootstrap_logger` field.
fn capture_events<T>(run: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use std::sync::Mutex;
    use tracing::field::{Field, Visit};
    use tracing::{Event, Subscriber};
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt as _};

    #[derive(Default)]
    struct Fields {
        message: String,
        has_root_field: bool,
        has_shifted_ns_field: bool,
    }

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            match field.name() {
                "message" => self.message = format!("{value:?}"),
                "root" => self.has_root_field = true,
                "shifted_ns" => self.has_shifted_ns_field = true,
                _ => {}
            }
        }

        fn record_i64(&mut self, field: &Field, _value: i64) {
            if field.name() == "shifted_ns" {
                self.has_shifted_ns_field = true;
            }
        }

        fn record_str(&mut self, field: &Field, _value: &str) {
            if field.name() == "root" {
                self.has_root_field = true;
            }
        }
    }

    struct Capture(Arc<Mutex<Vec<CapturedEvent>>>);

    impl<S: Subscriber> Layer<S> for Capture {
        fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
            let mut fields = Fields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(CapturedEvent {
                level: *event.metadata().level(),
                message: fields.message,
                has_root_field: fields.has_root_field,
                has_shifted_ns_field: fields.has_shifted_ns_field,
            });
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(Capture(events.clone()));
    let outcome = tracing::subscriber::with_default(subscriber, run);
    let events = events.lock().unwrap().clone();
    (outcome, events)
}

#[test]
fn idle_cap_jump_logs_at_debug_not_info() {
    let (outcome, events) = capture_events(|| {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(
                runtime_clock.clone(),
                Some(ReplayTerminalStatus::Completed),
            );
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(1.0));
            let root = "root";
            driver.gate.borrow_mut().observe_idle_root(root);
            runtime.scheduler().schedule_grouped_at_ns(
                5_500_000_000,
                &[root.to_owned()],
                Box::pin(async {}),
            );
            driver.arm_idle_watchdog(root);
            runtime.scheduler().wait_idle().await;
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);

    let jumps: Vec<_> = events
        .iter()
        .filter(|event| event.message.contains("idle cap advanced replay root"))
        .cloned()
        .collect();
    assert_eq!(
        jumps,
        vec![CapturedEvent {
            level: tracing::Level::DEBUG,
            message: "Per-trace idle cap advanced replay root root by 4.500s".to_owned(),
            has_root_field: false,
            has_shifted_ns_field: false,
        }]
    );
    assert!(!events.iter().any(|event| {
        event.level == tracing::Level::INFO && event.message.contains("Per-trace idle cap advanced")
    }));
}

#[test]
fn root_idle_watchdogs_retire_on_issue_and_close_without_advancing_live_caps() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher =
            TerminalDispatcher::new(runtime_clock.clone(), Some(ReplayTerminalStatus::Completed));
        let runtime = runtime(runtime_clock, dispatcher);
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
        for index in 0..6_000 {
            let root = format!("closed-{index}");
            driver.gate.borrow_mut().observe_idle_root(&root);
            driver.arm_idle_watchdog(&root);
            if index % 2 == 0 {
                driver.observe_root_issued(&root, Some("root"), 0);
                assert!(!driver.idle_watchdogs.borrow().contains_key(&root));
            }
            driver.close_root(&root);
        }
        for _ in 0..200 {
            tokio::task::yield_now().await;
        }
        assert!(driver.idle_watchdogs.borrow().is_empty());
        assert_eq!(clock_for_body.now_ns(), 0);

        let root = driver.book.borrow().lanes[0]
            .as_ref()
            .unwrap()
            .root_id()
            .to_string();
        driver.gate.borrow_mut().observe_idle_root(&root);
        driver.arm_idle_watchdog(&root);
        clock_for_body.clone().sleep(100_000_000_000).await;
        driver.observe_root_issued(&root, Some("root"), 0);
        driver.gate.borrow_mut().complete(
            &root,
            crate::agentx::replay_dependencies::ReplayTurnKey {
                conversation_id: "root".into(),
                turn_index: 0,
            },
        );
        driver.arm_idle_watchdog(&root);
        let fired = Rc::new(Cell::new(None));
        let seen = fired.clone();
        let runtime_for_probe = runtime.clone();
        runtime.scheduler().schedule_grouped_at_ns(
            1_000_000_000_000,
            &[root],
            Box::pin(async move { seen.set(Some(runtime_for_probe.now_ns())) }),
        );
        runtime.scheduler().wait_idle().await;
        assert_eq!(fired.get(), Some(400_000_000_000));
        assert!(driver.idle_watchdogs.borrow().is_empty());
        assert!(!runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn root_idle_cap_reenforces_after_due_nonissuing_timers() {
    for control_delay_ns in [-MS, MS] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
            let root = root_id(&driver);
            driver.gate.borrow_mut().observe_idle_root(&root);
            driver.gate.borrow_mut().mark_idle_cap_expired(&root);
            runtime.scheduler().schedule_grouped_at_ns(
                control_delay_ns,
                std::slice::from_ref(&root),
                Box::pin(async {}),
            );
            let request = root_probe(&runtime, &root, 5_000 * MS);

            driver.enforce_idle_cap(&root);
            runtime.scheduler().wait_idle().await;

            assert_eq!(request.get(), Some(0));
            assert!(!runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn root_idle_cap_stops_after_a_grouped_timer_issues() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher);
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
        let root = root_id(&driver);
        driver.gate.borrow_mut().observe_idle_root(&root);
        driver.gate.borrow_mut().mark_idle_cap_expired(&root);
        let issuing_driver = driver.clone();
        let issuing_root = root.clone();
        runtime.scheduler().schedule_grouped_at_ns(
            0,
            std::slice::from_ref(&root),
            Box::pin(async move {
                issuing_driver.observe_root_issued(&issuing_root, Some("root"), 0);
            }),
        );
        let later = root_probe(&runtime, &root, 5_000 * MS);

        driver.enforce_idle_cap(&root);
        runtime.scheduler().wait_idle().await;

        assert_eq!(
            later.get(),
            Some(5_000 * MS),
            "an issued request clears cap expiry before the completion observer runs"
        );
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn nonissuing_timer_before_root_cap_expiry_keeps_replay_spacing() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher);
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
        let root = root_id(&driver);
        driver.gate.borrow_mut().observe_idle_root(&root);
        runtime.scheduler().schedule_grouped_at_ns(
            0,
            std::slice::from_ref(&root),
            Box::pin(async {}),
        );
        let later = root_probe(&runtime, &root, 5_000 * MS);

        runtime.scheduler().wait_idle().await;

        assert_eq!(later.get(), Some(5_000 * MS));
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn root_idle_cap_expiring_during_activation_yield_reenforces_on_return() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
            let root = root_id(&driver);
            driver.gate.borrow_mut().observe_idle_root(&root);

            // Register the watchdog first in the same due batch. The control
            // keeps running_group_tasks=1 through the watchdog decision, then
            // its completion observer re-enforces and pulls the far probe forward.
            let watchdog_driver = driver.clone();
            let watchdog_root = root.clone();
            runtime.scheduler().schedule_observer_at_ns(
                0,
                Box::pin(async move {
                    watchdog_driver.enforce_idle_cap(&watchdog_root);
                }),
            );
            runtime.scheduler().schedule_grouped_at_ns(
                0,
                std::slice::from_ref(&root),
                Box::pin(async {}),
            );
            let later = root_probe(&runtime, &root, 5_000 * MS);

            runtime.scheduler().wait_idle().await;

            assert_eq!(later.get(), Some(0));
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    for expected in [
        "deferred, running_group_tasks=1",
        "re-enforcing after a timer ran without issuing a request",
    ] {
        assert!(
            events.iter().any(|event| event.message.contains(expected)),
            "missing {expected:?} in {events:?}"
        );
    }
}

#[test]
fn trace_idle_watchdog_emits_every_oracle_decision() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let clock_for_body = clock.clone();
    let expected_root = Rc::new(RefCell::new(String::new()));
    let expected_root_for_body = expected_root.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
            let root = root_id(&driver);
            *expected_root_for_body.borrow_mut() = root.clone();
            let root_uuid = driver.book.borrow().lanes[0].as_ref().unwrap().root_uuid();
            driver.gate.borrow_mut().observe_idle_root(&root);
            driver.arm_idle_watchdog(&root);
            driver.arm_idle_watchdog(&root);
            driver.observe_root_issued(&root, Some("root"), 0);
            driver.observe_root_issued(&root, Some("root"), 1);
            driver.complete_root(
                root_uuid,
                &root,
                ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 1,
                },
                "root",
            );
            driver.enforce_idle_cap(&root);
            driver.complete_root(
                root_uuid,
                &root,
                ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 0,
                },
                "root",
            );

            // Register the control before the watchdog fires. Its activation
            // defers the cap until its completion observer re-enforces.
            runtime.scheduler().schedule_grouped_at_ns(
                clock_for_body.now_ns() + 50 * MS,
                std::slice::from_ref(&root),
                Box::pin(async {}),
            );
            clock_for_body.clone().sleep(50 * MS).await;
            let later = root_probe(&runtime, &root, clock_for_body.now_ns() + 5_000 * MS);
            runtime.scheduler().wait_idle().await;
            assert_eq!(later.get(), Some(50 * MS));
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    let expected_root = expected_root.borrow();
    let lines = events
        .into_iter()
        .map(|event| event.message)
        .filter(|message| message.starts_with("Idle watchdog root="))
        .collect::<Vec<_>>();
    assert_eq!(
        lines,
        vec![
            format!("Idle watchdog root={expected_root}: armed for 0.050s, in_flight=0"),
            format!("Idle watchdog root={expected_root}: already armed, not re-armed"),
            format!("Idle watchdog root={expected_root}: cancelled by root#0 issue, in_flight=1"),
            format!(
                "Idle watchdog root={expected_root}: not armed after root#1 completed, in_flight=1"
            ),
            format!("Idle watchdog root={expected_root}: fired with in_flight=1, nothing advanced"),
            format!("Idle watchdog root={expected_root}: armed for 0.050s, in_flight=0"),
            // The activated control defers the watchdog until its completion
            // observer can re-enforce with the finished task excluded.
            format!("Idle watchdog root={expected_root}: deferred, running_group_tasks=1"),
            format!(
                "Idle watchdog root={expected_root}: re-enforcing after a timer ran without issuing a request"
            ),
            format!(
                "Idle watchdog root={expected_root}: re-enforcing after a timer ran without issuing a request"
            ),
            format!(
                "Idle watchdog root={expected_root}: fired but advanced nothing, pending_timers=0"
            ),
        ]
    );
}

#[test]
fn complete_root_matches_oracle_watchdog_order_and_paused_return() {
    // The DEBUG callsite cache is process-wide. Another parallel test can
    // first register the arm callsite without this thread's capture subscriber.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(complete_root_matches_oracle_watchdog_order_and_paused_return)
        ),
        &[],
    ) {
        return;
    }
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
            let root = root_id(&driver);
            let root_uuid = driver.book.borrow().lanes[0].as_ref().unwrap().root_uuid();
            driver.observe_root_issued(&root, Some("root"), 1);

            let turn = first_turn(&driver);
            let key = ReplayTurnKey {
                conversation_id: "root".into(),
                turn_index: 0,
            };
            driver
                .gate
                .borrow_mut()
                .submit(ReplayTurn::new(&root, "root", 0))
                .unwrap();
            driver.parked.borrow_mut().insert(
                (root_uuid, key),
                ParkedDispatch {
                    kind: DispatchKind::Member,
                    lane: 0,
                    occurrence: 0,
                    turn: ParkedTurn::Built(turn),
                    scheduled_ns: 0,
                },
            );
            driver.complete_root(
                root_uuid,
                &root,
                ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 1,
                },
                "root",
            );

            // The released issue above leaves one request in flight. Pausing
            // completion must suppress both the arm decision and any new drain.
            driver.gate.borrow_mut().pause_releases();
            driver.complete_root(
                root_uuid,
                &root,
                ReplayTurnKey {
                    conversation_id: "root".into(),
                    turn_index: 0,
                },
                "root",
            );
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    let root = events
        .iter()
        .find_map(|event| {
            event
                .message
                .strip_prefix("Idle watchdog root=")
                .and_then(|rest| rest.split(':').next())
                .map(str::to_owned)
        })
        .expect("a watchdog decision");
    let lines = events
        .into_iter()
        .map(|event| event.message)
        .filter(|message| message.starts_with("Idle watchdog root="))
        .collect::<Vec<_>>();
    assert_eq!(
        lines,
        vec![
            format!("Idle watchdog root={root}: armed for 0.050s, in_flight=0"),
            format!("Idle watchdog root={root}: cancelled by root#0 issue, in_flight=1"),
        ]
    );
}

#[test]
fn due_initial_member_issues_before_idle_observation() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[0].pending_dispatch = true;
            let (root_uuid, root_id) = {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                (instance.root_uuid(), instance.root_id())
            };
            let prepared = vec![PreparedInitialMember {
                lane: 0,
                occurrence: 0,
                root_uuid,
                root_id: root_id.clone(),
                next_index: 0,
                target_ns: 0,
                due_at_anchor: true,
                join_deadline: None,
            }];

            let armed = arm_initial_profiling_members(&driver, &runtime, prepared).await;

            assert_eq!(armed, 1);
            assert_eq!(driver.gate.borrow().root_in_flight(&root_id), Some(1));
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    assert!(!events.iter().any(|event| {
        event.message.starts_with("Idle watchdog root=")
            && (event.message.contains("armed for") || event.message.contains("cancelled by"))
    }));
}

#[test]
fn positive_offset_initial_member_remains_timer_backed() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
        driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[0].pending_dispatch = true;
        let (root_uuid, root_id) = {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            (instance.root_uuid(), instance.root_id())
        };
        let prepared = vec![PreparedInitialMember {
            lane: 0,
            occurrence: 0,
            root_uuid,
            root_id: root_id.clone(),
            next_index: 0,
            target_ns: 100 * MS,
            due_at_anchor: false,
            join_deadline: None,
        }];

        // Move past the timer target. The explicit anchor flag, not the
        // preparation clock, must keep this member timer-backed regardless of preparation time.
        runtime_clock.clone().sleep(200 * MS).await;
        let armed = arm_initial_profiling_members(&driver, &runtime, prepared).await;

        assert_eq!(armed, 1);
        // Inline issue would synchronously mark the root busy and leave no
        // watchdog. Those state transitions, not a dispatch-task poll count,
        // distinguish the explicit anchor flag from a clock comparison.
        assert_eq!(driver.gate.borrow().root_in_flight(&root_id), Some(0));
        assert!(driver.idle_watchdogs.borrow().contains_key(&*root_id));
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn due_initial_refusal_does_not_recreate_closed_root_watchdog() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher);
            runtime.set_turn_lifecycle_observer(Rc::new(RejectIssue(Cell::new(0))));
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[0].pending_dispatch = true;
            let (root_uuid, root_id) = {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                (instance.root_uuid(), instance.root_id())
            };
            let prepared = vec![PreparedInitialMember {
                lane: 0,
                occurrence: 0,
                root_uuid,
                root_id: root_id.clone(),
                next_index: 0,
                target_ns: 0,
                due_at_anchor: true,
                join_deadline: None,
            }];

            let armed = arm_initial_profiling_members(&driver, &runtime, prepared).await;

            assert_eq!(armed, 1);
            assert_eq!(driver.gate.borrow().root_in_flight(&root_id), None);
            assert!(driver.idle_watchdogs.borrow().is_empty());
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    assert!(
        !events
            .iter()
            .any(|event| event.message.starts_with("Idle watchdog root=")),
        "a closed root must not be recreated for an arm decision: {events:?}"
    );
}

#[test]
fn future_member_scheduling_does_not_observe_initial_idle_root() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher);
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.05));
        let root = root_id(&driver);

        driver.schedule_member(0, 0, 5_000 * MS);

        assert!(driver.idle_watchdogs.borrow().is_empty());
        assert!(!driver.gate.borrow().idle_watchdog_is_armed(&root));
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn initial_idle_observation_precedes_the_deferred_yield_before_the_next_lane() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock, dispatcher);
        let mut rows = rows();
        let mut second = rows[0].clone();
        second.session_id = "second".into();
        second.replay_scope_id = "second".into();
        rows.push(second);
        let driver = driver_with_root_cap_and_rows(
            runtime.clone(),
            SystemIdleObserver::new(10.0),
            Some(0.05),
            rows,
        );
        for lane in 0..2 {
            driver.book.borrow_mut().lanes[lane]
                .as_mut()
                .unwrap()
                .members[0]
                .pending_dispatch = true;
        }
        let root_ids = driver
            .book
            .borrow()
            .lanes
            .iter()
            .map(|lane| {
                let instance = lane.as_ref().unwrap();
                (instance.root_uuid(), instance.root_id())
            })
            .collect::<Vec<_>>();
        let prepared = (0..1026)
            .map(|index| {
                let lane = if index < 1025 { 0 } else { 1 };
                let (root_uuid, root_id) = &root_ids[lane];
                PreparedInitialMember {
                    lane,
                    occurrence: 0,
                    root_uuid: *root_uuid,
                    root_id: root_id.clone(),
                    next_index: 0,
                    target_ns: 5_000 * MS,
                    due_at_anchor: false,
                    join_deadline: None,
                }
            })
            .collect();
        INITIAL_IDLE_ORDER_PROBE.with(|slot| *slot.borrow_mut() = Some(Vec::new()));

        let armed = arm_initial_profiling_members(&driver, &runtime, prepared).await;

        assert_eq!(armed, 1026);
        let events = INITIAL_IDLE_ORDER_PROBE.with(|slot| slot.borrow_mut().take().unwrap());
        assert_eq!(
            events,
            vec![
                InitialIdleOrderEvent::Observe(root_ids[0].1.to_string()),
                InitialIdleOrderEvent::Yield(1025),
                InitialIdleOrderEvent::Observe(root_ids[1].1.to_string()),
            ]
        );
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn dropping_driver_aborts_its_armed_root_watchdog() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher =
            TerminalDispatcher::new(runtime_clock.clone(), Some(ReplayTerminalStatus::Completed));
        let runtime = runtime(runtime_clock, dispatcher);
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(300.0));
        let root = driver.book.borrow().lanes[0]
            .as_ref()
            .unwrap()
            .root_id()
            .to_string();
        driver.gate.borrow_mut().observe_idle_root(&root);
        driver.arm_idle_watchdog(&root);
        tokio::task::yield_now().await;
        let handle = driver.idle_watchdogs.borrow()[&root].clone();
        assert!(!handle.is_finished());
        driver.close_leases();
        drop(driver);
        for _ in 0..200 {
            tokio::task::yield_now().await;
        }
        assert!(handle.is_finished());
        assert_eq!(clock_for_body.now_ns(), 0);
        assert_eq!(runtime.scheduler().task_count(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn refused_native_issue_does_not_insert_activity_or_invalidate_initial_cap() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher =
            TerminalDispatcher::new(runtime_clock.clone(), Some(ReplayTerminalStatus::Completed));
        let runtime = runtime(runtime_clock, dispatcher.clone());
        let idle = SystemIdleObserver::new(10.0);
        let _binding = idle.bind_runtime(runtime.clone());
        let driver = driver(runtime.clone(), idle.clone());
        let reject = Rc::new(RejectIssue(Cell::new(0)));
        runtime.set_turn_lifecycle_observer(reject.clone());
        let before = activity(&idle);
        let fired = probe(&runtime, 100 * MS);
        driver.issue(0, 0, first_turn(&driver), 0, DispatchKind::Member);
        assert_eq!(reject.0.get(), 1, "refusal reached real runtime admission");
        assert_eq!(activity(&idle), before);
        assert_eq!(dispatcher.calls.get(), 0);
        assert_eq!(runtime.admission_state().requests_sent, 0);
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[0].state,
            super::MemberState::Terminal
        );
        driver.close_leases();
        runtime.scheduler().wait_idle().await;
        assert_eq!(fired.get(), Some(10 * MS));
        assert!(!runtime.has_fatal_error());
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn nonfinal_error_returns_clear_activity_before_missing_instance_lookup() {
    for terminal in [
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
        ReplayTerminalStatus::Canceled,
    ] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), Some(terminal));
            let runtime = runtime(runtime_clock, dispatcher.clone());
            let idle = SystemIdleObserver::new(10.0);
            let _binding = idle.bind_runtime(runtime.clone());
            let driver = driver(runtime.clone(), idle.clone());
            let turn = first_turn(&driver);
            let uuid = turn.uuid;
            assert_eq!((turn.turn_index, turn.num_turns), (0, 2));
            driver.issue(0, 0, turn, 0, DispatchKind::Member);
            assert_eq!(activity(&idle).0, HashSet::from([uuid]));
            let active_generation = activity(&idle).2;
            // Keep the real lease alive while the real returned-credit callback
            // observes an evicted lane. No manufactured credit/record is fed in.
            let mut removed = driver.book.borrow_mut().lanes[0].take().unwrap();
            runtime.scheduler().wait_idle().await;
            assert_eq!(dispatcher.calls.get(), 1);
            assert!(driver.book.borrow().lanes[0].is_none());
            let returned = activity(&idle);
            assert!(returned.0.is_empty());
            assert_eq!(returned.1, Some(MS));
            // The actual return and the global callback drain each recheck the
            // same interval, superseding the prior observer generation.
            assert_eq!(returned.2, active_generation.wrapping_add(2));
            idle.request_returned(uuid);
            assert_eq!(activity(&idle), returned, "duplicate terminal is inert");
            let fired = probe(&runtime, 100 * MS);
            runtime.scheduler().wait_idle().await;
            assert_eq!(fired.get(), Some(11 * MS));
            removed.lease.take().unwrap().close(SessionEnd::Finished);
            assert_eq!(runtime.admission_state().open_owner_sessions, 0);
            assert_eq!(runtime.session_retire_errors(), 0);
        });
        assert!(
            !outcome.deadlocked,
            "returned {terminal:?} credit must settle"
        );
    }
}

#[test]
fn overlapping_activity_arms_only_after_last_distinct_uuid_returns() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let idle = SystemIdleObserver::new(10.0);
        let _binding = idle.bind_runtime(runtime.clone());
        let fired = probe(&runtime, 100 * MS);
        let first = Uuid::from_u128(1);
        let second = Uuid::from_u128(2);
        idle.request_issued(first);
        idle.request_issued(second);
        let busy = activity(&idle);
        assert_eq!(busy.0, HashSet::from([first, second]));
        assert_eq!(busy.1, None);
        idle.request_issued(first);
        assert_eq!(activity(&idle), busy, "duplicate acceptance is inert");
        runtime_clock.clone().sleep(12 * MS).await;
        assert_eq!(fired.get(), None, "initial timer cannot cap busy work");
        idle.request_returned(first);
        let one_active = activity(&idle);
        assert_eq!(one_active.0, HashSet::from([second]));
        assert_eq!(one_active.1, None);
        assert_eq!(one_active.2, busy.2);
        idle.request_returned(first);
        assert_eq!(activity(&idle), one_active);
        runtime_clock.clone().sleep(5 * MS).await;
        assert_eq!(fired.get(), None);
        idle.request_returned(second);
        let returned = activity(&idle);
        assert!(returned.0.is_empty());
        assert_eq!(returned.1, Some(17 * MS));
        assert_eq!(returned.2, busy.2.wrapping_add(1));
        idle.request_returned(second);
        assert_eq!(activity(&idle), returned);
        runtime.scheduler().wait_idle().await;
        assert_eq!(fired.get(), Some(27 * MS));
        assert_eq!(dispatcher.calls.get(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn binding_drop_clears_idle_or_busy_state_and_ignores_late_activity() {
    for is_busy in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock, dispatcher.clone());
            let idle = SystemIdleObserver::new(10.0);
            let binding = idle.bind_runtime(runtime.clone());
            let fired = probe(&runtime, 100 * MS);
            let uuid = Uuid::from_u128(1);
            if is_busy {
                idle.request_issued(uuid);
                idle.request_issued(Uuid::from_u128(2));
            }
            let generation = activity(&idle).2;
            drop(binding);
            assert!(idle.runtime.borrow().is_none());
            let cleared = activity(&idle);
            assert!(cleared.0.is_empty());
            assert_eq!(cleared.1, None);
            assert_eq!(cleared.2, generation.wrapping_add(1));
            idle.request_returned(uuid);
            idle.request_returned(Uuid::from_u128(2));
            idle.request_issued(Uuid::from_u128(3));
            assert_eq!(activity(&idle), cleared);
            runtime.scheduler().wait_idle().await;
            assert_eq!(
                fired.get(),
                Some(100 * MS),
                "unbound timer must not advance old phase work"
            );
            assert_eq!(activity(&idle), cleared);
            assert!(idle.runtime.borrow().is_none());
            assert_eq!(dispatcher.calls.get(), 0);
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn stale_binding_timer_cannot_mutate_a_later_binding_or_old_phase_timers() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let old_runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let new_runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let idle = SystemIdleObserver::new(10.0);
        let old_binding = idle.bind_runtime(old_runtime.clone());
        let old_fired = probe(&old_runtime, 100 * MS);
        drop(old_binding);
        runtime_clock.clone().sleep(5 * MS).await;
        let _new_binding = idle.bind_runtime(new_runtime.clone());
        let new_fired = probe(&new_runtime, 200 * MS);
        let rebound = activity(&idle);
        assert_eq!(rebound.1, Some(5 * MS));
        runtime_clock.clone().sleep(7 * MS).await;
        assert_eq!(
            activity(&idle),
            rebound,
            "old 10ms observer must be generation-stale"
        );
        assert_eq!(old_fired.get(), None);
        assert_eq!(new_fired.get(), None);
        assert!(Rc::ptr_eq(
            idle.runtime.borrow().as_ref().unwrap(),
            &new_runtime
        ));
        new_runtime.scheduler().wait_idle().await;
        assert_eq!(new_fired.get(), Some(15 * MS));
        old_runtime.scheduler().wait_idle().await;
        assert_eq!(old_fired.get(), Some(100 * MS));
        assert_eq!(dispatcher.calls.get(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn root_idle_cap_preserves_spacing_while_admitted_dispatch_is_held() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let times = Rc::new(RefCell::new(Vec::new()));
    let observed = times.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let driver =
            driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.02));
        let root = driver.book.borrow().lanes[0]
            .as_ref()
            .unwrap()
            .root_id()
            .to_string();
        let root_uuid = driver.book.borrow().lanes[0].as_ref().unwrap().root_uuid();
        // A physical watchdog is required: the spacing assertion alone also
        // passes when admission has no pending idle watchdog to remove.
        runtime_clock.clone().sleep(990 * MS).await;
        driver.gate.borrow_mut().observe_idle_root(&root);
        driver.arm_idle_watchdog(&root);
        assert!(driver.idle_watchdogs.borrow().contains_key(&root));
        let issuing_driver = driver.clone();
        let issuing_clock = runtime_clock.clone();
        let issued = observed.clone();
        driver.arm_timer(
            0,
            1_000 * MS,
            Box::pin(async move {
                issued.borrow_mut().push(("a", issuing_clock.now_ns()));
                let turn = first_turn(&issuing_driver);
                issuing_driver.issue(0, 0, turn, 0, DispatchKind::Member);
            }),
        );
        let deadline_elapsed = Rc::new(Cell::new(false));
        driver.arm_join_deadline(0, 0, root_uuid, 1_050 * MS, deadline_elapsed.clone());
        let far_driver = driver.clone();
        let far_clock = runtime_clock.clone();
        let far_root = root.clone();
        let fired = observed.clone();
        driver.arm_timer(
            0,
            1_400 * MS,
            Box::pin(async move {
                fired.borrow_mut().push(("e", far_clock.now_ns()));
                far_driver.close_root(&far_root);
            }),
        );
        dispatcher.entered.notified().await;
        assert_eq!(runtime_clock.now_ns(), 1_000 * MS);
        assert!(runtime_clock.now_ns() < 1_010 * MS);
        assert!(!driver.idle_watchdogs.borrow().contains_key(&root));
        runtime_clock.sleep(500 * MS).await;
        assert_eq!(dispatcher.calls.get(), 1);
        assert_eq!(runtime.admission_state().requests_sent, 1);
        assert!(deadline_elapsed.get());
        let (a, e) = {
            let events = observed.borrow();
            (
                events.iter().find(|(label, _)| *label == "a").unwrap().1,
                events.iter().find(|(label, _)| *label == "e").unwrap().1,
            )
        };
        assert!(
            e - a >= 350 * MS,
            "admitted dispatch held before wire start must preserve 0.40s spacing: a={a}, e={e}"
        );
        runtime.scheduler().cancel_all();
        driver.close_leases();
        runtime.scheduler().wait_idle().await;
        assert!(!runtime.has_fatal_error());
        assert_eq!(runtime.session_retire_errors(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn root_idle_watchdog_defers_during_grouped_timer_activation_yield() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let fired = Rc::new(Cell::new(None));
    let observed = fired.clone();
    let expected_root = Rc::new(RefCell::new(String::new()));
    let root_sink = expected_root.clone();
    let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .without_time()
        .with_ansi(false)
        .with_target(false)
        .with_writer(writer.clone())
        .finish();
    let outcome = tracing::subscriber::with_default(subscriber, || {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock.clone(), dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.02));
            let root = driver.book.borrow().lanes[0]
                .as_ref()
                .unwrap()
                .root_id()
                .to_string();
            *root_sink.borrow_mut() = root.clone();
            driver.gate.borrow_mut().observe_idle_root(&root);
            // Register the watchdog first. At the common deadline both tasks
            // activate, then the watchdog resumes while the root task remains
            // in its initial yield, before its non-issuing body can run.
            driver.arm_idle_watchdog(&root);
            runtime.scheduler().schedule_grouped_at_ns(
                20 * MS,
                std::slice::from_ref(&root),
                Box::pin(async {}),
            );
            let runtime_for_probe = runtime.clone();
            runtime.scheduler().schedule_grouped_at_ns(
                5_000 * MS,
                std::slice::from_ref(&root),
                Box::pin(async move { observed.set(Some(runtime_for_probe.now_ns())) }),
            );
            runtime_clock.sleep(30 * MS).await;
            assert_eq!(
                fired.get(),
                Some(20 * MS),
                "the completion observer must re-enforce immediately after excluding the finished timer"
            );
            assert_eq!(runtime.scheduler().running_count_for_group(&root), 0);
            assert!(driver.gate.borrow().root_idle_cap_expired(&root));
            assert!(!driver.idle_watchdogs.borrow().contains_key(&root));
            runtime.scheduler().wait_idle().await;
            assert!(!runtime.has_fatal_error());
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    let logs = writer.contents();
    assert!(
        logs.contains(&format!(
            "Idle watchdog root={}: deferred, running_group_tasks=1",
            expected_root.borrow()
        )),
        "{logs}"
    );
}

#[test]
fn root_idle_cap_waits_for_all_started_timers_before_reenforcing() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let fired = Rc::new(Cell::new(None));
    let observed = fired.clone();
    let expected_root = Rc::new(RefCell::new(String::new()));
    let root_sink = expected_root.clone();
    let (outcome, events) = capture_events(|| {
        drive_sim(clock, move |_| async move {
            let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
            let runtime = runtime(runtime_clock.clone(), dispatcher);
            let driver =
                driver_with_root_cap(runtime.clone(), SystemIdleObserver::new(10.0), Some(0.02));
            let root = root_id(&driver);
            *root_sink.borrow_mut() = root.clone();
            driver.gate.borrow_mut().observe_idle_root(&root);
            driver.arm_idle_watchdog(&root);

            let slow_clock = runtime_clock.clone();
            runtime.scheduler().schedule_grouped_at_ns(
                20 * MS,
                std::slice::from_ref(&root),
                Box::pin(async move {
                    // Started but still non-issuing: in_flight remains zero
                    // while the callback owns a running-group slot until t=40.
                    slow_clock.sleep(20 * MS).await;
                }),
            );
            let quick_clock = runtime_clock.clone();
            runtime.scheduler().schedule_grouped_at_ns(
                25 * MS,
                std::slice::from_ref(&root),
                Box::pin(async move {
                    quick_clock.sleep(5 * MS).await;
                }),
            );
            let observer_driver = driver.clone();
            let observer_root = root.clone();
            runtime.scheduler().schedule_observer_at_ns(
                25 * MS,
                Box::pin(async move {
                    assert_eq!(
                        observer_driver.gate.borrow().root_in_flight(&observer_root),
                        Some(0),
                        "started grouped callbacks have not issued yet"
                    );
                    observer_driver.enforce_idle_cap(&observer_root);
                }),
            );
            let runtime_for_probe = runtime.clone();
            runtime.scheduler().schedule_grouped_at_ns(
                5_000 * MS,
                std::slice::from_ref(&root),
                Box::pin(async move { observed.set(Some(runtime_for_probe.now_ns())) }),
            );

            runtime_clock.sleep(60 * MS).await;
            assert_eq!(
                fired.get(),
                Some(40 * MS),
                "only the final non-issuing completion may advance the far timer"
            );
            assert_eq!(runtime.scheduler().running_count_for_group(&root), 0);
            runtime.scheduler().wait_idle().await;
            assert!(!runtime.has_fatal_error());
            driver.close_leases();
        })
    });
    assert!(!outcome.deadlocked);
    let root = expected_root.borrow();
    let prefix = format!("Idle watchdog root={root}: ");
    let lines = events
        .into_iter()
        .map(|event| event.message)
        .filter(|message| message.starts_with(&prefix))
        .collect::<Vec<_>>();
    let deferred_one = format!("{prefix}deferred, running_group_tasks=1");
    let deferred_two = format!("{prefix}deferred, running_group_tasks=2");
    let deferred_two_index = lines
        .iter()
        .position(|message| message == &deferred_two)
        .expect("direct enforcement must defer while both callbacks run");
    assert!(
        lines[..deferred_two_index].contains(&deferred_one),
        "the physical watchdog must first defer with only the slow callback active: {lines:?}"
    );
    let quick_completion_sequence = [
        format!("{prefix}re-enforcing after a timer ran without issuing a request"),
        deferred_one.clone(),
    ];
    assert_eq!(
        lines.get(deferred_two_index + 1..deferred_two_index + 3),
        Some(quick_completion_sequence.as_slice()),
        "quick completion must re-enforce and defer again with only slow remaining: {lines:?}"
    );
}

#[test]
fn aborting_actual_workload_execute_drops_binding_with_an_accepted_request() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = TerminalDispatcher::new(runtime_clock.clone(), None);
        let runtime = runtime(runtime_clock.clone(), dispatcher.clone());
        let rows = rows();
        let workload = Rc::new(AgenticReplayWorkload::new(source(&rows), config(&rows)).unwrap());
        let idle = workload.system_idle_observer.as_ref().unwrap().clone();
        let run_runtime = runtime.clone();
        let task = tokio::task::spawn_local(async move { workload.execute(run_runtime).await });
        dispatcher.entered.notified().await;
        let accepted = activity(&idle);
        assert_eq!(accepted.0.len(), 1);
        assert_eq!(accepted.1, None);
        assert!(idle.runtime.borrow().is_some());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        // Assert execute's RAII Drop before requesting scheduler cancellation.
        assert!(idle.runtime.borrow().is_none());
        let cleared = activity(&idle);
        assert!(cleared.0.is_empty());
        assert_eq!(cleared.1, None);
        assert_eq!(cleared.2, accepted.2.wrapping_add(1));
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        for uuid in accepted.0 {
            idle.request_returned(uuid);
        }
        idle.request_issued(Uuid::from_u128(99));
        runtime_clock.clone().sleep(20 * MS).await;
        assert_eq!(activity(&idle), cleared);
        assert!(idle.runtime.borrow().is_none());
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert_eq!(dispatcher.calls.get(), 1);
    });
    assert!(!outcome.deadlocked);
}
