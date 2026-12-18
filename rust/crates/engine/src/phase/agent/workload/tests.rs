// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::HashMap;

use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim_body;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ChatCapture;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_workloads::timing::StopConfig;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use {
    aiperf_workloads::agent::api::environment::AgentEnvironment,
    aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource,
    aiperf_workloads::agent::api::environment::EnvironmentError,
    aiperf_workloads::agent::api::environment::EnvironmentMetadata,
};

use super::*;
use aiperf_workloads::scheduling::agent_task::AgentTaskEntry;
use {
    aiperf_workloads::scheduling::scheduled::TurnDispatcher,
    aiperf_workloads::scheduling::scheduled::TurnLifecycleObserver,
};

/// A scripted chat plane: every session calls `echo` until its scripted
/// submit call, then `submit`. Session `n` (first-seen order) submits on
/// call `10 + (7n mod 31)` (10..=40). `park_ns` holds each call open on
/// the injected timeline first.
struct ScriptedSessions {
    clock: Rc<dyn Clock>,
    park_ns: i64,
    calls: RefCell<HashMap<String, (u64, u32)>>,
    dispatched: Cell<u64>,
    arrival_times: RefCell<Vec<i64>>,
    dispatch_started: Notify,
}

impl ScriptedSessions {
    fn new(clock: Rc<dyn Clock>, park_ns: i64) -> Rc<Self> {
        Rc::new(Self {
            clock,
            park_ns,
            calls: RefCell::new(HashMap::new()),
            dispatched: Cell::new(0),
            arrival_times: RefCell::new(Vec::new()),
            dispatch_started: Notify::new(),
        })
    }

    /// One tool call; ids are unique per dispatch (the state machine
    /// refuses a repeated call id within a session).
    fn tool_call(name: &str, id: u64) -> Box<ChatCapture> {
        Box::new(ChatCapture {
            message: Some(ChatMessage {
                role: ChatRole::Assistant,
                content: None,
                tool_calls: vec![ToolCallWire {
                    id: ToolCallId::new(format!("call-{id}")).expect("bounded id"),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: name.into(),
                        arguments: "{}".into(),
                    },
                }],
                tool_call_id: None,
                reasoning: None,
            }),
            finish: Some(FinishReason::ToolCalls),
            history_content_bytes: 2,
            failure: None,
            retry_after: None,
            canonical_output_observed: true,
            positive_output_usage_observed: true,
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for ScriptedSessions {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        panic!("agent turns carry a token and take the cancellable path")
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.dispatched.set(self.dispatched.get() + 1);
        self.arrival_times.borrow_mut().push(self.clock.now_ns());
        self.dispatch_started.notify_one();
        let submit = {
            let mut calls = self.calls.borrow_mut();
            let next = calls.len() as u64;
            let entry = calls
                .entry(turn.x_correlation_id.clone())
                .or_insert((next, 0));
            entry.1 += 1;
            let submit_on = 10 + (entry.0 * 7 % 31) as u32;
            entry.1 >= submit_on
        };
        if self.park_ns > 0 {
            self.clock.clone().sleep(self.park_ns).await;
        }
        let now = self.clock.now_ns();
        Ok(Some(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: now,
            end_ns: now,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: Some(Self::tool_call(
                if submit { "submit" } else { "echo" },
                self.dispatched.get(),
            )),
            prompt_tokens: Some(10),
            completion_tokens: Some(2),
            http: RequestTrace::default(),
        }))
    }
}

fn echo_inputs(model_calls: u32) -> AgentRunInputs {
    agent_inputs(model_calls, None)
}

/// The echo agent's run inputs; with `environments` the run opts into the
/// Docker sandbox through that source.
fn agent_inputs(
    model_calls: u32,
    environments: Option<Arc<dyn AgentEnvironmentFactorySource>>,
) -> AgentRunInputs {
    let mut agent = serde_json::json!({
        "kind": "native",
        "preset": "echo",
        "limits": { "model_calls": model_calls },
        "sampling": { "temperature": 0.0, "max_output_tokens": 16 },
        "environment": { "kind": "none", "allow_docker": false },
        "trajectory": "off",
        "delegation": null
    });
    if environments.is_some() {
        agent["environment"] =
            serde_json::json!({ "kind": "docker", "allow_docker": true, "image": "fake:test" });
    }
    let agent: aiperf_core::config::model::agent::Agent =
        serde_json::from_value(agent).expect("the echo agent decodes");
    let plan = AgentTaskPlan::new(
        agent,
        vec![AgentTaskEntry {
            task_id: "t0".into(),
            instruction: "do the task".into(),
        }],
        environments,
    )
    .expect("the plan builds");
    AgentRunInputs::new(
        plan,
        SessionEnvelope {
            streaming: true,
            uses_codex_instructions: false,
            secret_values: Default::default(),
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            model: "mock".into(),
            use_legacy_max_tokens: false,
            continuous_usage: false,
            extra: None,
        },
        PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: RegistryId::new("chat").expect("chat endpoint id"),
        },
        Vec::new(),
        Vec::new(),
        std::env::temp_dir(),
    )
    .expect("the run inputs mint a label root")
}

fn test_services(
    inputs: &AgentRunInputs,
    worker: usize,
    workers: usize,
    clock: &Rc<dyn Clock>,
) -> Result<Rc<AgentWorkerServices>> {
    AgentWorkerServices::build_with_trajectories(
        inputs,
        worker,
        workers,
        clock,
        TrajectoryStore::in_memory_off,
    )
}

#[test]
fn agent_identity_uses_absolute_worker_grid_and_refuses_truncation() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let inputs = echo_inputs(1);
    for worker in [0, 1, u32::MAX as usize] {
        let services = test_services(&inputs, worker, worker.saturating_add(1), &clock).unwrap();
        assert_eq!(services.identity_lane().unwrap(), (worker as u64) << 32);
    }
    if let Some(worker) = (u32::MAX as usize).checked_add(1) {
        let services = test_services(&inputs, worker, worker.saturating_add(1), &clock).unwrap();
        assert!(services.identity_lane().is_err());
    }
}

#[test]
fn sandbox_label_roots_are_docker_safe_hex_and_never_repeat() {
    // Entropy quality is the os_entropy owner's contract; this pins the
    // label shape the sweep composes and per-execution freshness.
    let roots = (0..16)
        .map(|_| mint_label_root().expect("the OS RNG mints a label root"))
        .collect::<Vec<_>>();
    for root in &roots {
        let suffix = root
            .strip_prefix("aiperf-profile-")
            .unwrap_or_else(|| panic!("unprefixed label root {root:?}"));
        assert!(
            suffix.len() == 32
                && suffix
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "not 32 lowercase hex characters: {root:?}"
        );
    }
    let distinct = roots.iter().collect::<std::collections::HashSet<_>>();
    assert_eq!(distinct.len(), roots.len(), "a label root repeated");
}

#[test]
fn concurrent_executions_of_one_configuration_never_share_a_sweep_label() {
    // Two executions of one identical configuration, the case a seeded label
    // would collide on: an ending run's phase-end sweep must never select the
    // other run's live sandbox at the same worker and phase coordinates.
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let backend = Arc::new(FlakyBackend::new(0, std::iter::empty()));
    let sweep_label = |inputs: &AgentRunInputs, worker: usize, phase: usize| {
        test_services(inputs, worker, 2, &clock)
            .expect("services")
            .environment_sidecar(phase, clock.clone())
            .expect("the sidecar builds")
            .expect("a sandboxed run has a sidecar")
            .label
            .as_str()
            .to_owned()
    };
    let first = agent_inputs(1, Some(Arc::new(FlakySource(backend.clone()))));
    let second = agent_inputs(1, Some(Arc::new(FlakySource(backend))));
    assert_ne!(first.label_root, second.label_root);
    for worker in 0..2 {
        for phase in 0..2 {
            let label = sweep_label(&first, worker, phase);
            assert_eq!(label, format!("{}-w{worker}-p{phase}", first.label_root));
            assert_ne!(
                label,
                sweep_label(&second, worker, phase),
                "worker {worker} phase {phase}"
            );
        }
    }
}

fn with_workload_clock<F: std::future::Future>(body: impl FnOnce(Rc<dyn Clock>) -> F) -> F::Output {
    // Surface the session runner's warnings (sink/guard faults) in the
    // test output.
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::DEBUG)
        .try_init();
    let timeline = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = Rc::new(WorkloadClock(timeline.clone()));
    assert!(!clock.is_virtual());
    drive_sim_body(timeline, body(clock))
}

// Exercise nonvirtual admission horizons without waiting for elapsed host time.
struct WorkloadClock(Rc<SimClock>);

impl Clock for WorkloadClock {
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

#[test]
fn controller_agent_credit_classification_keeps_ordinary_stops_normal() {
    use aiperf_core::model::agent::limits::AgentLimitKind;
    use aiperf_core::model::agent::stop::HarnessFaultCode;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    for stop in [
        AgentStopReason::Submitted,
        AgentStopReason::Limit {
            limit: AgentLimitKind::ModelCalls,
        },
        AgentStopReason::Limit {
            limit: AgentLimitKind::WallTime,
        },
        AgentStopReason::ContextOverflow,
        AgentStopReason::FormatErrors { consecutive: 3 },
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Refused,
        },
    ] {
        assert_eq!(
            session_credit_return_kind(stop),
            CreditReturnKind::Normal,
            "{stop:?}"
        );
    }
    for class in [
        ProviderFailureClass::Unavailable,
        ProviderFailureClass::RateLimitExhausted,
        ProviderFailureClass::Malformed,
        ProviderFailureClass::Auth,
        ProviderFailureClass::ModelNotFound,
        ProviderFailureClass::RequestRejected,
    ] {
        assert_eq!(
            session_credit_return_kind(AgentStopReason::ProviderFailed { class }),
            CreditReturnKind::Failed
        );
    }
    assert_eq!(
        session_credit_return_kind(AgentStopReason::SandboxLost),
        CreditReturnKind::Failed
    );
    assert_eq!(
        session_credit_return_kind(AgentStopReason::HarnessFault {
            code: HarnessFaultCode::SettlementLost
        }),
        CreditReturnKind::Failed
    );
    assert_eq!(
        session_credit_return_kind(AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }),
        CreditReturnKind::Cancelled
    );
}

#[derive(Default)]
struct SessionCreditSource {
    commands: RefCell<
        std::collections::VecDeque<
            aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        >,
    >,
    events: RefCell<Vec<aiperf_workloads::scheduling::credit_work::WorkerCreditEvent>>,
    changed: Notify,
    waits_for_commands: bool,
    completes_on_return: bool,
    on_pong: Option<Box<dyn Fn()>>,
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::credit_work::CreditWorkSource for SessionCreditSource {
    async fn recv(
        &self,
    ) -> Result<Option<aiperf_workloads::scheduling::credit_work::ControllerWorkCommand>> {
        loop {
            let changed = self.changed.notified();
            if let Some(command) = self.commands.borrow_mut().pop_front() {
                return Ok(Some(command));
            }
            if !self.waits_for_commands {
                return Ok(None);
            }
            changed.await;
        }
    }
    async fn report(
        &self,
        event: aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    ) -> Result<()> {
        use {
            aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
            aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
        };
        if matches!(&event, WorkerCreditEvent::Pong { .. })
            && let Some(on_pong) = &self.on_pong
        {
            on_pong();
        }
        if self.completes_on_return && matches!(&event, WorkerCreditEvent::Return { .. }) {
            self.commands
                .borrow_mut()
                .push_back(ControllerWorkCommand::PhaseComplete { phase: 0 });
            self.changed.notify_one();
        }
        self.events.borrow_mut().push(event);
        Ok(())
    }
    fn worker_slots(&self) -> u32 {
        2
    }
}

#[test]
fn controller_agent_credit_runs_one_whole_dynamic_session() {
    use {
        aiperf_workloads::scheduling::credit_work::ControllerCredit,
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let services = test_services(&echo_inputs(40), 1, 2, &clock).unwrap();
        let source = Rc::new(SessionCreditSource::default());
        let credit = CreditId(0);
        source.commands.borrow_mut().extend([
            ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit,
                x_correlation_id: "agent-session-0".into(),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })),
            ControllerWorkCommand::PhaseComplete { phase: 0 },
        ]);
        let workload = AgentWorkload::new(services, None, None, None)
            .unwrap()
            .with_controller(source.clone(), 0);
        aiperf_core::clock::timeout(&clock, 5_000_000_000, workload.execute(runtime.clone()))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            dispatcher.dispatched.get(),
            10,
            "one session runs multiple model calls"
        );
        let returns: Vec<_> = source
            .events
            .borrow()
            .iter()
            .filter_map(|event| match event {
                WorkerCreditEvent::Return { credit, kind, .. } => Some((*credit, *kind)),
                _ => None,
            })
            .collect();
        assert_eq!(returns, vec![(credit, CreditReturnKind::Normal)]);
        assert_eq!(workload.state().live.get(), 0);
    });
}

#[test]
fn controller_agent_idle_and_paused_groups_stay_live_beyond_the_eviction_timeout() {
    use aiperf_workloads::scheduling::credit_work::{ControllerWorkCommand, WorkerCreditEvent};
    with_workload_clock(|clock| async move {
        for paused in [false, true] {
            let dispatcher = ScriptedSessions::new(clock.clone(), 0);
            let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                clock.clone(),
                clock.now_ns(),
                dispatcher,
                StopConfig::default(),
                false,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            let workload = if paused {
                tripped_workload(&clock, Box::new(|| Box::pin(std::future::pending())))
            } else {
                let services = test_services(&echo_inputs(4), 1, 2, &clock).unwrap();
                AgentWorkload::new(services, None, None, None).unwrap()
            };
            let source = Rc::new(SessionCreditSource {
                waits_for_commands: true,
                ..Default::default()
            });
            let workload = workload.with_controller(source.clone(), 0);
            let finish_source = source.clone();
            let finish_clock = clock.clone();
            tokio::task::spawn_local(async move {
                finish_clock.sleep(601_000_000_000).await;
                finish_source
                    .commands
                    .borrow_mut()
                    .push_back(ControllerWorkCommand::PhaseComplete { phase: 0 });
                finish_source.changed.notify_one();
            });
            aiperf_core::clock::timeout(&clock, 603_000_000_000, workload.execute(runtime))
                .await
                .expect("the idle phase ends on the injected timeline")
                .expect("an idle live group is not an error");
            let expected = !paused;
            let ticks = source
                .events
                .borrow()
                .iter()
                .filter(|event| {
                    matches!(event, WorkerCreditEvent::Dispatchable(value) if *value == expected)
                })
                .count();
            assert!(
                ticks >= 600,
                "paused={paused}: only {ticks} credit-free liveness proofs crossed the 600 s horizon"
            );
        }
    });
}

#[test]
fn controller_agent_rejoin_ignores_only_completed_prefix_boundaries() {
    use {
        aiperf_workloads::scheduling::credit_work::ControllerCredit,
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };
    for already_advanced in [false, true] {
        with_workload_clock(|clock| async move {
            let dispatcher = ScriptedSessions::new(clock.clone(), 0);
            let runtime = || {
                crate::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    clock.now_ns(),
                    dispatcher.clone(),
                    StopConfig::default(),
                    false,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                )
            };
            let source = Rc::new(SessionCreditSource::default());
            if !already_advanced {
                // A retained FIFO boundary advances the fresh consumer before
                // the issuer's completed-prefix replay arrives on the same lane.
                source
                    .commands
                    .borrow_mut()
                    .push_back(ControllerWorkCommand::PhaseComplete { phase: 0 });
                let first = AgentWorkload::new(
                    test_services(&echo_inputs(40), 1, 2, &clock).unwrap(),
                    None,
                    None,
                    None,
                )
                .unwrap()
                .with_controller(source.clone(), 0);
                first.execute(runtime()).await.unwrap();
            }
            let phase = if already_advanced { 2 } else { 1 };
            for completed in 0..phase {
                source
                    .commands
                    .borrow_mut()
                    .push_back(ControllerWorkCommand::PhaseComplete { phase: completed });
            }
            let credit = CreditId(7);
            source.commands.borrow_mut().extend([
                ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                    execution_phase: phase,
                    profiling: true,
                    cache_bust: None,
                    credit,
                    x_correlation_id: "agent-rejoined-session".into(),
                    conversation_index: 0,
                    turn_index: 0,
                    is_final_turn: true,
                    dispatch_ordinal: 0,
                    phase_credit_index: 0,
                    dispatched_utc_ns: None,
                    agentic: None,
                    graph_loop: None,
                })),
                ControllerWorkCommand::PhaseComplete { phase },
            ]);
            let workload = AgentWorkload::new(
                test_services(&echo_inputs(40), 1, 2, &clock).unwrap(),
                None,
                None,
                None,
            )
            .unwrap()
            .with_controller(source.clone(), phase);
            aiperf_core::clock::timeout(&clock, 5_000_000_000, workload.execute(runtime()))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(dispatcher.dispatched.get(), 10);
            let returns: Vec<_> = source
                .events
                .borrow()
                .iter()
                .filter_map(|event| match event {
                    WorkerCreditEvent::Return { credit, kind, .. } => Some((*credit, *kind)),
                    _ => None,
                })
                .collect();
            assert_eq!(returns, vec![(credit, CreditReturnKind::Normal)]);
            assert!(source.commands.borrow().is_empty());
            assert_eq!(workload.state().live.get(), 0);
        });
    }
}

#[test]
fn controller_agent_replayed_prefix_does_not_excuse_a_future_boundary() {
    use aiperf_workloads::scheduling::credit_work::ControllerWorkCommand;
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let source = Rc::new(SessionCreditSource::default());
        source.commands.borrow_mut().extend([
            ControllerWorkCommand::PhaseComplete { phase: 0 },
            ControllerWorkCommand::PhaseComplete { phase: 2 },
        ]);
        let workload = AgentWorkload::new(
            test_services(&echo_inputs(40), 1, 2, &clock).unwrap(),
            None,
            None,
            None,
        )
        .unwrap()
        .with_controller(source, 1);
        let error = workload.execute(runtime).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("agent credit phase boundary mismatch")
        );
        assert_eq!(dispatcher.dispatched.get(), 0);
        assert_eq!(workload.state().live.get(), 0);
    });
}

#[test]
fn controller_agent_breaker_retains_credit_and_handles_ping_until_recovery() {
    use aiperf_workloads::routing::ids::Tick;
    use {
        aiperf_workloads::scheduling::credit_work::ControllerCredit,
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let healthy = Rc::new(Cell::new(false));
        let health_changed = Rc::new(Notify::new());
        let probe_calls = Rc::new(Cell::new(0));
        let probe: AdmissionProbe = Box::new({
            let healthy = healthy.clone();
            let health_changed = health_changed.clone();
            let probe_calls = probe_calls.clone();
            move || {
                probe_calls.set(probe_calls.get() + 1);
                let healthy = healthy.clone();
                let health_changed = health_changed.clone();
                Box::pin(async move {
                    while !healthy.get() {
                        health_changed.notified().await;
                    }
                    true
                })
            }
        });
        let workload = tripped_workload(&clock, probe);
        let breaker = workload.services.breaker.clone();
        let source = Rc::new(SessionCreditSource {
            waits_for_commands: true,
            completes_on_return: true,
            on_pong: Some(Box::new({
                let breaker = breaker.clone();
                move || {
                    assert!(
                        breaker.is_paused(),
                        "PING remains serviceable during recovery"
                    );
                    healthy.set(true);
                    health_changed.notify_one();
                }
            })),
            ..Default::default()
        });
        source.commands.borrow_mut().extend([
            ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(9),
                x_correlation_id: "held-agent-session".into(),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })),
            ControllerWorkCommand::Ping { at: Tick(123) },
        ]);
        let workload = workload.with_controller(source.clone(), 0);
        aiperf_core::clock::timeout(&clock, 5_000_000_000, workload.execute(runtime))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(breaker.resumes(), 1);
        assert_eq!(probe_calls.get(), 1);
        assert_eq!(
            dispatcher.dispatched.get(),
            4,
            "the same retained credit runs its per-session model-call limit after recovery"
        );
        let events = source.events.borrow();
        let returns: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                WorkerCreditEvent::Return { credit, kind, .. } => Some((*credit, *kind)),
                _ => None,
            })
            .collect();
        assert_eq!(
            returns,
            vec![(CreditId(9), CreditReturnKind::Normal)],
            "a pause never spends the credit as a fake failed session"
        );
        let paused = events
            .iter()
            .position(|event| matches!(event, WorkerCreditEvent::Dispatchable(false)))
            .unwrap();
        let pong = events
            .iter()
            .position(|event| matches!(event, WorkerCreditEvent::Pong { .. }))
            .unwrap();
        let resumed = events
            .iter()
            .position(|event| matches!(event, WorkerCreditEvent::Dispatchable(true)))
            .unwrap();
        assert!(paused < pong && pong < resumed);
        assert_eq!(workload.state().live.get(), 0);
    });
}

#[test]
fn controller_agent_pending_credit_cancels_without_waiting_for_recovery() {
    use aiperf_workloads::routing::ids::Tick;
    use {
        aiperf_workloads::scheduling::credit_work::ControllerCredit,
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };
    let timeline = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = Rc::new(WorkloadClock(timeline.clone()));
    drive_sim_body(timeline, async {
        assert!(!clock.is_virtual());
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let workload = tripped_workload(&clock, Box::new(|| Box::pin(std::future::pending())));
        let source = Rc::new(SessionCreditSource {
            waits_for_commands: true,
            completes_on_return: true,
            ..Default::default()
        });
        source.commands.borrow_mut().extend([
            ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(9),
                x_correlation_id: "cancel-held-agent-session".into(),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })),
            ControllerWorkCommand::Cancel {
                credits: vec![CreditId(9)],
            },
            ControllerWorkCommand::Ping { at: Tick(456) },
        ]);
        let workload = workload.with_controller(source.clone(), 0);
        aiperf_core::clock::timeout(&clock, 5_000_000_000, workload.execute(runtime))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(clock.now_ns(), 0);
        assert_eq!(dispatcher.dispatched.get(), 0);
        assert!(source.events.borrow().iter().any(|event| matches!(
            event,
            WorkerCreditEvent::Return {
                credit: CreditId(9),
                kind: CreditReturnKind::Cancelled,
                ..
            }
        )));
        assert!(
            source
                .events
                .borrow()
                .iter()
                .any(|event| matches!(event, WorkerCreditEvent::Pong { ping_at: Tick(456) }))
        );
        assert!(
            workload
                .controller
                .as_ref()
                .unwrap()
                .owned
                .borrow()
                .is_empty()
        );
    });
}

#[test]
fn controller_agent_rejects_wrong_phase_or_role_before_task_lookup() {
    use aiperf_workloads::scheduling::credit_work::{ControllerCredit, ControllerWorkCommand};
    for (execution_phase, profiling) in [(1, true), (0, false)] {
        with_workload_clock(|clock| async move {
            let dispatcher = ScriptedSessions::new(clock.clone(), 10_000_000);
            let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                clock.clone(),
                clock.now_ns(),
                dispatcher,
                StopConfig::default(),
                false,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            let services = test_services(&echo_inputs(40), 0, 1, &clock).unwrap();
            let source = Rc::new(SessionCreditSource::default());
            source
                .commands
                .borrow_mut()
                .push_back(ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                    execution_phase,
                    profiling,
                    cache_bust: None,
                    credit: CreditId(0),
                    x_correlation_id: "invalid-phase".into(),
                    conversation_index: u64::MAX,
                    turn_index: 0,
                    is_final_turn: true,
                    dispatch_ordinal: 0,
                    phase_credit_index: 0,
                    dispatched_utc_ns: None,
                    agentic: None,
                    graph_loop: None,
                })));
            let workload = AgentWorkload::new(services, None, None, None)
                .unwrap()
                .with_controller(source, 0);
            let error = workload.execute(runtime).await.unwrap_err().to_string();
            assert!(error.contains("execution phase/role"), "{error}");
            assert!(
                workload
                    .controller
                    .as_ref()
                    .unwrap()
                    .owned
                    .borrow()
                    .is_empty()
            );
            assert_eq!(workload.state().live.get(), 0);
        });
    }
}

#[test]
fn controller_agent_shutdown_soft_stops_and_drains_the_session_credit() {
    use {
        aiperf_workloads::scheduling::credit_work::ControllerCredit,
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 10_000_000);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher,
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let services = test_services(&echo_inputs(40), 0, 1, &clock).unwrap();
        let source = Rc::new(SessionCreditSource::default());
        source.commands.borrow_mut().extend([
            ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(0),
                x_correlation_id: "agent-session-0".into(),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })),
            ControllerWorkCommand::Shutdown,
        ]);
        let workload = AgentWorkload::new(services, None, None, None)
            .unwrap()
            .with_controller(source.clone(), 0);
        aiperf_core::clock::timeout(&clock, 5_000_000_000, workload.execute(runtime))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(workload.state().live.get(), 0);
        assert!(
            source.events.borrow().iter().any(|event| matches!(
                event,
                WorkerCreditEvent::Return {
                    credit: CreditId(0),
                    kind: CreditReturnKind::Cancelled,
                    ..
                }
            )),
            "shutdown cancels, rather than normally completes, the held session credit"
        );
    });
}

#[test]
fn agent_rate_wake_retargets_single_issuers_and_preserves_peer_exclusion() {
    for (workers, new_rate, expected_ns) in [
        (1, 100.0, 20_000_000),
        (1, 0.5, 1_000_000_000),
        (2, 100.0, 1_000_000_000),
    ] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        drive_sim_body(clock.clone(), async move {
            let dispatcher = ScriptedSessions::new(injected.clone(), 50_000_000);
            let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                injected.clone(),
                0,
                dispatcher.clone(),
                StopConfig {
                    total_expected_requests: Some(1),
                    ..StopConfig::default()
                },
                true,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            runtime.set_agent_request_reservation(true);
            let arrivals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(
                Box::new(aiperf_workloads::adaptive::intervals::Constant::new(1.0).unwrap()),
            ));
            let services =
                test_services(&echo_inputs(20), 0, workers, &injected).expect("services");
            let workload =
                AgentWorkload::new(services.clone(), Some(arrivals.clone()), None, None).unwrap();
            let execute = workload.execute(runtime.clone());
            tokio::pin!(execute);
            assert!(
                std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                    execute.as_mut(),
                    cx
                )))
                .await
                .is_pending()
            );
            clock.advance_to(10_000_000);
            arrivals.borrow_mut().set_rate(new_rate).unwrap();
            assert!(
                std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                    execute.as_mut(),
                    cx
                )))
                .await
                .is_pending()
            );
            clock.advance_to(expected_ns);
            assert!(
                std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                    execute.as_mut(),
                    cx
                )))
                .await
                .is_pending()
            );
            assert_eq!(services.admitted.get(), 1);
            // Observe dispatch before advancing the held call's completion deadline.
            aiperf_core::clock::timeout(&injected, 5_000_000_000, async {
                tokio::select! {
                    result = execute.as_mut() => panic!("completed before dispatch: {result:?}"),
                    () = dispatcher.dispatch_started.notified() => {}
                }
            })
            .await
            .expect("the first model call starts");
            clock.advance_to(expected_ns + 50_000_000);
            aiperf_core::clock::timeout(&injected, 5_000_000_000, execute)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(*dispatcher.arrival_times.borrow(), vec![expected_ns]);
            assert_eq!(injected.now_ns(), expected_ns + 50_000_000);
            assert_eq!(runtime.finish("agent", None).turns.len(), 1);
            assert_eq!(workload.state().live.get(), 0);
            assert_eq!(runtime.active_session_count(), 0);
        });
    }
}

#[test]
fn agent_rate_wake_duration_stops_admission_and_drains_a_live_call() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let injected: Rc<dyn Clock> = clock.clone();
    drive_sim_body(clock.clone(), async move {
        let dispatcher = ScriptedSessions::new(injected.clone(), 50_000_000);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            injected.clone(),
            0,
            dispatcher.clone(),
            StopConfig {
                expected_duration_ns: Some(30_000_000),
                ..StopConfig::default()
            },
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let arrivals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(Box::new(
            aiperf_workloads::adaptive::intervals::Constant::new(1.0).unwrap(),
        )));
        let services = test_services(&echo_inputs(20), 0, 1, &injected).unwrap();
        let workload =
            AgentWorkload::new(services.clone(), Some(arrivals.clone()), None, None).unwrap();
        let execute = workload.execute(runtime.clone());
        tokio::pin!(execute);
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                execute.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        clock.advance_to(10_000_000);
        arrivals.borrow_mut().set_rate(100.0).unwrap();
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                execute.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        clock.advance_to(20_000_000);
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                execute.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        assert_eq!(services.admitted.get(), 1);
        aiperf_core::clock::timeout(&injected, 5_000_000_000, async {
            tokio::select! {
                result = execute.as_mut() => panic!("completed before dispatch: {result:?}"),
                () = dispatcher.dispatch_started.notified() => {}
            }
        })
        .await
        .expect("the first model call starts");
        clock.advance_to(30_000_000);
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                execute.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        clock.advance_to(70_000_000);
        aiperf_core::clock::timeout(&injected, 5_000_000_000, execute)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(*dispatcher.arrival_times.borrow(), vec![20_000_000]);
        assert_eq!(injected.now_ns(), 70_000_000);
        assert_eq!(workload.state().live.get(), 0);
        assert_eq!(runtime.active_session_count(), 0);
    });
}

/// `concurrency: 8, requests: 1000, model_calls: 250`, with
/// sessions submitting after 10–40 calls. Each open session reserves its
/// owed turns, so only about four admit at first; admission continues as
/// early-closing sessions release their reservations, and the workload
/// ends with exactly 1000 requests sent, every session closed, and no
/// hang (a finite simulated-time bound fails the test).
#[test]
fn requests_phase_with_retirement_admits_until_the_budget_and_drains() {
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig {
                total_expected_requests: Some(1000),
                ..StopConfig::default()
            },
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        runtime.set_agent_request_reservation(true);
        let services = test_services(&echo_inputs(250), 0, 1, &clock).expect("services");
        let workload = AgentWorkload::new(services, None, Some(Rc::new(SlotPool::new(8))), None)
            .expect("workload");
        aiperf_core::clock::timeout(&clock, 60_000_000_000, workload.execute(runtime.clone()))
            .await
            .expect("the requests phase ends without hanging")
            .expect("the workload succeeds");
        let report = runtime.finish("agent", None);
        assert_eq!(
            report.turns.len(),
            1000,
            "exactly the request budget is sent"
        );
        assert_eq!(dispatcher.dispatched.get(), 1000);
        assert_eq!(report.session_retire_errors, 0);
        let (completed, cancelled, not_started) = workload.state().counts();
        let sessions = dispatcher.calls.borrow().len() as u64;
        assert!(
            sessions > 8,
            "early closes re-admitted sessions: {sessions}"
        );
        assert_eq!(
            completed + cancelled,
            sessions,
            "every admitted session that issued is counted exactly once \
             (not started: {not_started})"
        );
        assert_eq!(
            workload.state().live.get(),
            0,
            "execute returns after the drain"
        );
        assert_eq!(runtime.active_session_count(), 0);
    });
}

/// Shared state of the claim-5 backend: scripted open failures, scripted
/// probe verdicts, and the ordered event log.
struct FlakyBackend {
    open_failures_left: std::sync::atomic::AtomicU32,
    probe_results: std::sync::Mutex<std::collections::VecDeque<bool>>,
    events: std::sync::Mutex<Vec<&'static str>>,
}

impl FlakyBackend {
    fn new(open_failures: u32, probe_results: impl IntoIterator<Item = bool>) -> Self {
        Self {
            open_failures_left: std::sync::atomic::AtomicU32::new(open_failures),
            probe_results: std::sync::Mutex::new(probe_results.into_iter().collect()),
            events: std::sync::Mutex::default(),
        }
    }

    fn log(&self, event: &'static str) {
        self.events.lock().expect("event log").push(event);
    }

    fn events(&self) -> Vec<&'static str> {
        self.events.lock().expect("event log").clone()
    }
}

/// The `Send + Sync` source over a shared [`FlakyBackend`].
struct FlakySource(Arc<FlakyBackend>);

impl AgentEnvironmentFactorySource for FlakySource {
    fn build(
        &self,
        _worker_id: &str,
        _clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn AgentEnvironmentFactory>, EnvironmentError> {
        Ok(Rc::new(FlakyFactory(self.0.clone())))
    }
}

struct FlakyFactory(Arc<FlakyBackend>);

#[async_trait(?Send)]
impl AgentEnvironmentFactory for FlakyFactory {
    async fn open(
        &self,
        _spec: &ResolvedEnvironmentSpec,
        cx: EnvironmentOpenContext<'_>,
    ) -> Result<AgentEnvironmentGuard, EnvironmentError> {
        let left = &self.0.open_failures_left;
        if left.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            left.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            self.0.log("open_fail");
            return Err(EnvironmentError::Open("the daemon is down".into()));
        }
        self.0.log("open_ok");
        Ok(AgentEnvironmentGuard::new(
            Box::new(EchoEnvironment::default()),
            &cx,
        ))
    }

    async fn sweep(&self, _label: &EnvLabel) -> Result<usize, EnvironmentError> {
        Ok(0)
    }

    async fn probe(&self, _clock: &Rc<dyn Clock>) -> bool {
        let verdict = self
            .0
            .probe_results
            .lock()
            .expect("probe script")
            .pop_front()
            .unwrap_or(true);
        self.0
            .log(if verdict { "probe_pass" } else { "probe_fail" });
        verdict
    }
}

/// A sandbox whose only tool is the echo preset's.
struct EchoEnvironment {
    metadata: EnvironmentMetadata,
}

impl Default for EchoEnvironment {
    fn default() -> Self {
        Self {
            metadata: EnvironmentMetadata {
                backend_identity: "fake".into(),
            },
        }
    }
}

#[async_trait(?Send)]
impl AgentEnvironment for EchoEnvironment {
    fn tool_dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>> {
        Some(Rc::new(
            aiperf_workloads::agent::presets::EchoToolDispatcher::new(Bytes::from_static(
                ECHO_TOOL_OUTPUT,
            )),
        ))
    }

    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }

    async fn close(self: Box<Self>) -> Result<(), EnvironmentError> {
        Ok(())
    }
}

/// Claim 5: a paused breaker makes admission wait and resume, not exit.
/// Three sandbox opens fail (the breaker's threshold), so the breaker
/// trips; admission then waits through two failing probe rounds — no
/// session is admitted and no sandbox opens meanwhile — and resumes on the
/// passing round, after which the phase runs to its request budget.
#[test]
fn a_tripped_breaker_pauses_admission_until_its_probes_pass() {
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig {
                total_expected_requests: Some(40),
                ..StopConfig::default()
            },
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let backend = Arc::new(FlakyBackend::new(3, [false, false, true]));
        let mut inputs = agent_inputs(40, Some(Arc::new(FlakySource(backend.clone()))));
        inputs.admission = AdmissionPolicy {
            failure_threshold: 3,
            window_ns: 60_000_000_000,
            probe_interval_ns: 0,
        };
        let services = test_services(&inputs, 0, 1, &clock).expect("services");
        let sidecar = services
            .environment_sidecar(0, clock.clone())
            .expect("the sidecar builds")
            .expect("a sandboxed run has a sidecar");
        sidecar.start().await.expect("the sidecar starts");
        let workload = AgentWorkload::new(
            services.clone(),
            None,
            Some(Rc::new(SlotPool::new(1))),
            Some(sidecar.clone()),
        )
        .expect("workload");
        aiperf_core::clock::timeout(&clock, 60_000_000_000, workload.execute(runtime.clone()))
            .await
            .expect("no hang")
            .expect("a paused breaker never fails or ends the workload");
        sidecar.finish().await.expect("the sidecar finishes");
        assert_eq!(services.breaker.trips(), 1);
        assert_eq!(services.breaker.resumes(), 1);
        assert_eq!(
            dispatcher.dispatched.get(),
            40,
            "admission resumed and ran the phase to its budget"
        );
        let events = backend.events();
        assert_eq!(
            events[..6],
            [
                "open_fail",
                "open_fail",
                "open_fail",
                "probe_fail",
                "probe_fail",
                "probe_pass"
            ],
            "nothing opens while the breaker is paused: {events:?}"
        );
        assert!(
            events.len() > 6 && events[6..].iter().all(|event| *event == "open_ok"),
            "every session after the resume opens: {events:?}"
        );
        assert_eq!(workload.state().live.get(), 0);
        assert_eq!(runtime.active_session_count(), 0);
    });
}

/// A workload over services whose breaker is already tripped and whose
/// only probe is `probe`.
fn tripped_workload(clock: &Rc<dyn Clock>, probe: AdmissionProbe) -> AgentWorkload {
    let inputs = echo_inputs(4);
    let services = test_services(&inputs, 0, 1, clock).expect("services");
    let breaker = AdmissionBreaker::new(
        clock.clone(),
        AdmissionPolicy {
            failure_threshold: 1,
            window_ns: 60_000_000_000,
            probe_interval_ns: 20_000_000,
        },
        vec![probe],
    )
    .expect("breaker");
    assert!(breaker.record_infrastructure_failure(), "one failure trips");
    let services = Rc::new(AgentWorkerServices {
        breaker: Rc::new(breaker),
        ..Rc::try_unwrap(services).ok().expect("sole owner")
    });
    AgentWorkload::new(services, None, None, None).expect("workload")
}

/// A live session's fault while the breaker is paused ends admission (the
/// paused wait races session progress), instead of parking until the
/// probes pass.
#[test]
fn a_workload_failure_ends_a_paused_admission_wait() {
    let timeline = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = Rc::new(WorkloadClock(timeline.clone()));
    drive_sim_body(timeline, async {
        assert!(!clock.is_virtual());
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            ScriptedSessions::new(clock.clone(), 0),
            StopConfig::default(),
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let workload = Rc::new(tripped_workload(
            &clock,
            Box::new(|| Box::pin(async { false })),
        ));
        let state = workload.state().clone();
        let fail_clock = clock.clone();
        tokio::task::spawn_local(async move {
            fail_clock.sleep(50_000_000).await;
            state.fail("a live session hit a harness fault");
        });
        let admitted =
            aiperf_core::clock::timeout(&clock, 10_000_000_000, workload.admit_one(&runtime))
                .await
                .expect("the failure wakes the paused wait");
        assert!(admitted.is_none(), "admission ends on the failure");
        assert_eq!(clock.now_ns(), 50_000_000);
    });
}

/// Session closes during a pause do not restart the probe round: with a
/// close every millisecond and a 20 ms probe interval, admission still
/// resumes.
#[test]
fn session_closes_never_starve_a_paused_breakers_probe_round() {
    let timeline = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = Rc::new(WorkloadClock(timeline.clone()));
    drive_sim_body(timeline, async {
        assert!(!clock.is_virtual());
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            ScriptedSessions::new(clock.clone(), 0),
            StopConfig::default(),
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let workload = Rc::new(tripped_workload(
            &clock,
            Box::new(|| Box::pin(async { true })),
        ));
        let state = workload.state().clone();
        let ticker = clock.clone();
        let closes = tokio::task::spawn_local(async move {
            loop {
                ticker.clone().sleep(1_000_000).await;
                state.progress.notify_one();
            }
        });
        let admitted =
            aiperf_core::clock::timeout(&clock, 10_000_000_000, workload.admit_one(&runtime))
                .await
                .expect("the probe round completes despite the closes");
        assert_eq!(clock.now_ns(), 20_000_000);
        closes.abort();
        assert!(admitted.is_some(), "admission resumes");
        assert!(!workload.services.breaker.is_paused());
        assert_eq!(workload.services.breaker.resumes(), 1);
    });
}

/// Refuses exactly one issue: the first root turn zero. It sits on the
/// lifecycle seam, which only the issue path consults, so the refusal
/// cannot be spent by an admission probe (`can_issue`) racing the
/// session's first model call. Under profile every root turn-zero
/// refusal is a transient no-session (`agent/src/runner.rs`), so this
/// drives the same `NotStarted` arm an `IssuanceGate` refusal does.
#[derive(Default)]
struct RejectFirstTurnZero {
    spent: Cell<bool>,
}

impl TurnLifecycleObserver for RejectFirstTurnZero {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        if turn.turn_index == 0 && !self.spent.get() {
            self.spent.set(true);
            return false;
        }
        true
    }
    fn on_first_token(&self, _uuid: Uuid) {}
    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
}

/// Claim 8: a turn-0 refusal while `can_issue(false)` holds is transient:
/// the session ends `NotStarted`, its slot releases, and the loop
/// re-admits after the close — it exits only on `!can_issue(false)`.
#[test]
fn turn_zero_refusal_is_transient_admission() {
    with_workload_clock(|clock| async move {
        let dispatcher = ScriptedSessions::new(clock.clone(), 0);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig {
                total_expected_requests: Some(40),
                ..StopConfig::default()
            },
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let rejecter = Rc::new(RejectFirstTurnZero::default());
        runtime.set_turn_lifecycle_observer(rejecter.clone());
        let services = test_services(&echo_inputs(40), 0, 1, &clock).expect("services");
        let workload = AgentWorkload::new(services, None, Some(Rc::new(SlotPool::new(1))), None)
            .expect("workload");
        aiperf_core::clock::timeout(&clock, 60_000_000_000, workload.execute(runtime.clone()))
            .await
            .expect("no hang")
            .expect("the workload succeeds");
        let (_, _, not_started) = workload.state().counts();
        assert!(rejecter.spent.get(), "one turn zero was refused");
        assert_eq!(
            not_started, 1,
            "the refused session is a transient no-session"
        );
        assert_eq!(
            dispatcher.dispatched.get(),
            40,
            "admission continued after the transient refusal"
        );
        assert_eq!(runtime.active_session_count(), 0);
    });
}

/// Claims 3 and 12 (soft stop): dropping the workload future (the phase
/// stop won its select) fires `phase_stop`; a session with a model call
/// in flight lets it settle and then stops `Cancelled{PhaseEnd}` — the
/// in-flight call is not cancelled.
#[test]
fn phase_drop_soft_stops_sessions_and_in_flight_calls_settle() {
    with_workload_clock(|clock| async move {
        // Each call is held open 50 ms.
        let dispatcher = ScriptedSessions::new(clock.clone(), 50_000_000);
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let services = test_services(&echo_inputs(100), 0, 1, &clock).expect("services");
        let workload = AgentWorkload::new(services, None, Some(Rc::new(SlotPool::new(2))), None)
            .expect("workload");
        let state = workload.state().clone();
        {
            let execute = workload.execute(runtime.clone());
            tokio::pin!(execute);
            aiperf_core::clock::timeout(&clock, 5_000_000_000, async {
                tokio::select! {
                    result = execute.as_mut() => panic!("completed before phase stop: {result:?}"),
                    () = async {
                        while dispatcher.dispatched.get() < 2 {
                            dispatcher.dispatch_started.notified().await;
                        }
                    } => {}
                }
            })
            .await
            .expect("both sessions enter their held model calls");
            assert_eq!(dispatcher.dispatched.get(), 2);
            assert_eq!(clock.now_ns(), 0);
        }
        // The dropped future fired `phase_stop`; the live sessions finish
        // their in-flight calls and close.
        aiperf_core::clock::timeout(&clock, 10_000_000_000, async {
            while state.live.get() > 0 {
                state.progress.notified().await;
            }
        })
        .await
        .expect("the soft-stopped sessions close");
        assert_eq!(clock.now_ns(), 50_000_000);
        let (completed, cancelled, _) = state.counts();
        assert_eq!(
            cancelled, 2,
            "both live sessions stop Cancelled{{PhaseEnd}}"
        );
        assert_eq!(completed, 0);
        assert_eq!(
            runtime.finish("agent", None).turns.len() as u64,
            dispatcher.dispatched.get(),
            "every dispatched (in-flight) call settled and was recorded"
        );
    });
}
