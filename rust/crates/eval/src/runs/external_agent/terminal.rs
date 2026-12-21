// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External terminal exchange over shared lifecycle custody and its original deadline.

use crate::execution::artifacts::Deadline;
use crate::execution::contracts::capture_evidence::ExternalTerminalReceipt;
use crate::execution::contracts::external_driver::ExternalTrialSession;
use crate::execution::external_terminal::finish_terminal_session;
use crate::model::wire::execution_error::EvalExecutionError;
use std::time::Duration;

/// Resolves only an explicitly admitted external adapter from its sealed package selector.
/// This pure dispatch carries no task effects or process authority.
pub fn select_external_driver(
    package: &crate::model::wire::package::NativeGraphPackagePlan,
) -> Result<
    std::sync::Arc<
        dyn crate::execution::contracts::external_driver::NativeGraphExternalDriverFactory,
    >,
    crate::execution::contracts::external_driver::ExternalDriverError,
> {
    use crate::execution::contracts::external_driver::{
        ExternalDriverError, NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
    };
    use crate::model::wire::external_driver::TERMINAL_V1_SELECTOR;
    use crate::model::wire::package::NativeGraphProfile;
    if package.profile() != NativeGraphProfile::ExternallyDriven {
        return Err(ExternalDriverError::PreparationRejected);
    }
    let selector = package
        .external_driver_factory_id()
        .ok_or(ExternalDriverError::PreparationRejected)?;
    let factory: std::sync::Arc<dyn NativeGraphExternalDriverFactory> = match selector.as_str() {
        TERMINAL_V1_SELECTOR => std::sync::Arc::new(TerminalV1ExternalDriverFactory),
        _ => return Err(ExternalDriverError::PreparationRejected),
    };
    if factory.id() != selector.as_str() {
        return Err(ExternalDriverError::PreparationRejected);
    }
    Ok(factory)
}

/// Runs one terminal transaction with unconditional cleanup before receipt handoff.
/// The original absolute Driver deadline is never sampled and restarted.
pub async fn run_terminal_session<T>(
    deadline: &Deadline,
    session: &mut dyn ExternalTrialSession,
    after_terminal: impl AsyncFnOnce(ExternalTerminalReceipt) -> Result<T, EvalExecutionError>,
) -> Result<T, EvalExecutionError> {
    let outcome = match deadline.remaining() {
        Ok(_) => {
            let terminal = session.request_terminal();
            let timer = deadline.clock_deadline().timer();
            tokio::pin!(terminal);
            tokio::pin!(timer);
            tokio::select! {
                biased;
                result = &mut terminal => result,
                () = &mut timer => Err(deadline.remaining().err().unwrap_or(
                    EvalExecutionError::InvalidRecipe("external Driver deadline observation")
                )),
            }
        }
        Err(error) => Err(error),
    };
    finish_terminal_session(
        outcome,
        session,
        || deadline.remaining().map(|_| ()),
        after_terminal,
    )
    .await
}

use crate::execution::contracts::adapter_protocol::AdapterProtocolConfig;
use crate::execution::contracts::adapter_supervision::{
    AdapterSupervisionError, CancelReason, ProtocolExternalDriverSession, StrictSupervisedAdapter,
    SupervisedAdapter,
};
use crate::execution::contracts::capture_evidence::ExternalCaptureSession;
use crate::execution::contracts::execution::DriverSessionTrace;
use crate::execution::contracts::external_driver::{
    PreparedExternalDriver, external_driver_protocol,
};
use crate::execution::task_runtime::{PreparedExternalDriverCommand, TaskCommandAdapterProcess};
use crate::runs::trial::ExternalTerminalCompletion;
use async_trait::async_trait;
use std::sync::{Arc, Mutex};

struct SharedTerminalSession {
    prepared_driver: Box<dyn PreparedExternalDriver>,
    adapter: Option<Box<dyn SupervisedAdapter>>,
    protocol: AdapterProtocolConfig,
    capture_session: ExternalCaptureSession,
    trace: Arc<Mutex<DriverSessionTrace>>,
}

#[async_trait(?Send)]
impl ExternalTrialSession for SharedTerminalSession {
    async fn request_terminal(&mut self) -> Result<ExternalTerminalReceipt, EvalExecutionError> {
        let adapter = self
            .adapter
            .as_deref_mut()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "live external Driver session",
            ))?;
        let mut session = ProtocolExternalDriverSession::new(
            adapter,
            self.protocol.clone(),
            self.capture_session.clone(),
        )
        .map_err(|error| {
            EvalExecutionError::ProcessFailure(format!(
                "external Driver protocol admission failed: {error}"
            ))
        })?;
        self.prepared_driver
            .run(&mut session)
            .await
            .map_err(|error| {
                EvalExecutionError::ProcessFailure(format!("external Driver failed: {error}"))
            })
    }

    async fn cancel_and_reap(&mut self) -> Result<(), EvalExecutionError> {
        let adapter = self
            .adapter
            .take()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "live external Driver cleanup",
            ))?;
        let mut adapter = adapter;
        adapter
            .cancel_and_reap(CancelReason::HostShutdown)
            .await
            .map(|_| ())
            .map_err(supervision_error)
    }

    async fn close_stdin_and_await_exit(
        &mut self,
        grace: Duration,
    ) -> Result<Option<i32>, EvalExecutionError> {
        let Some(adapter) = self.adapter.as_deref_mut() else {
            return Ok(None);
        };
        let status = adapter
            .close_stdin_and_await_exit(grace)
            .await
            .map_err(supervision_error)?;
        if let Some(status) = status
            && let Ok(mut recorded) = self.trace.lock()
        {
            recorded.exec_exit_status = Some(status);
        }
        Ok(status)
    }
}

fn supervision_error(_: AdapterSupervisionError) -> EvalExecutionError {
    EvalExecutionError::ProcessFailure("external Driver supervision failed".into())
}

/// Runs exact prepared terminal work on its original activated shared task command.
/// Returns live receipt and disposition only; the lifecycle still validates grading admission.
pub async fn run_prepared_terminal(
    opener: PreparedExternalDriverCommand,
) -> Result<ExternalTerminalCompletion, EvalExecutionError> {
    let trial = opener.trial().clone();
    let protocol = external_driver_protocol(&trial)
        .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver protocol"))?;
    let capture_session = ExternalCaptureSession::from_resolved_trial(&trial).ok_or(
        EvalExecutionError::InvalidRecipe("external Driver capture session"),
    )?;
    let deadline = opener.deadline().clone();
    let bounds = opener.deadlines();
    deadline.remaining()?;
    let (prepared_driver, command) = opener.open(&deadline).await.map_err(|error| {
        use crate::model::wire::task::runtime::TaskRuntimeError;
        if matches!(
            error,
            TaskRuntimeError::Deadline | TaskRuntimeError::NotStartedDeadline
        ) && let Err(expired) = deadline.remaining()
        {
            return expired;
        }
        EvalExecutionError::ProcessFailure("external Driver command could not open".into())
    })?;
    let process = TaskCommandAdapterProcess::new(command, deadline.clone(), bounds)
        .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver protocol command"))?;
    let observer = process.observer();
    let mut adapter = StrictSupervisedAdapter::from_prestarted_process(
        protocol.clone(),
        Box::new(process),
        bounds,
        protocol.max_frame_bytes().min(64 * 1024),
        16 * 1024,
    );
    let trace = Arc::new(Mutex::new(DriverSessionTrace::default()));
    let startup = {
        let establish = adapter.negotiate_startup(&protocol, trace.clone());
        let timer = deadline.clock_deadline().timer();
        tokio::pin!(establish);
        tokio::pin!(timer);
        tokio::select! {
            biased;
            result = &mut establish => result.map_err(supervision_error),
            () = &mut timer => Err(deadline.remaining().err().unwrap_or(
                EvalExecutionError::InvalidRecipe("external Driver startup deadline")
            )),
        }
    };
    if let Err(primary) = startup {
        return match adapter
            .cancel_and_reap(CancelReason::OperationFailure)
            .await
        {
            Ok(_) => Err(primary),
            Err(error) => Err(EvalExecutionError::CleanupFailure {
                primary: Box::new(primary),
                cleanup: Box::new(supervision_error(error)),
            }),
        };
    }
    let mut session = SharedTerminalSession {
        prepared_driver,
        adapter: Some(Box::new(adapter)),
        protocol,
        capture_session,
        trace,
    };
    let receipt =
        run_terminal_session(&deadline, &mut session, async |receipt| Ok(receipt)).await?;
    let settlement = observer.wait_terminal(bounds.reap()).await.map_err(|_| {
        EvalExecutionError::ProcessFailure("external Driver disposition was not proven".into())
    })?;
    deadline.remaining()?;
    Ok(ExternalTerminalCompletion {
        receipt,
        settlement,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::contracts::adapter_protocol::{
        AdapterEnvelope, AdapterMessage, HostEnvelope,
    };
    use crate::execution::contracts::adapter_supervision::AdapterExit;
    use crate::execution::contracts::external_driver::test_support::{
        TERMINAL_TASK, terminal_fixture,
    };
    use crate::execution::contracts::external_driver::{
        NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
    };
    use crate::model::wire::artifacts::ArtifactDownloadHandle;
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use std::{cell::Cell, rc::Rc};
    struct TerminalCandidateAdapter {
        candidate: Option<AdapterEnvelope>,
        sent: Vec<HostEnvelope>,
        clock: std::rc::Rc<aiperf_core::clock::SimClock>,
        cleanup_ns: i64,
        fails_cleanup: bool,
        cleaned: std::rc::Rc<std::cell::Cell<bool>>,
    }

    #[async_trait(?Send)]
    impl SupervisedAdapter for TerminalCandidateAdapter {
        async fn send(&mut self, message: HostEnvelope) -> Result<(), AdapterSupervisionError> {
            self.sent.push(message);
            Ok(())
        }

        async fn receive(&mut self) -> Result<AdapterEnvelope, AdapterSupervisionError> {
            self.candidate
                .take()
                .ok_or(AdapterSupervisionError::EndOfStream)
        }

        async fn receive_heartbeat(&mut self) -> Result<AdapterEnvelope, AdapterSupervisionError> {
            Err(AdapterSupervisionError::EndOfStream)
        }

        async fn receive_idle(&mut self) -> Result<AdapterEnvelope, AdapterSupervisionError> {
            Err(AdapterSupervisionError::EndOfStream)
        }

        async fn reset(&mut self, _: HostEnvelope) -> Result<(), AdapterSupervisionError> {
            Err(AdapterSupervisionError::InvalidResetTransition)
        }

        fn release_download_handle(
            &mut self,
            _: &ArtifactDownloadHandle,
        ) -> Result<(), AdapterSupervisionError> {
            Ok(())
        }

        async fn cancel_and_reap(
            &mut self,
            _: CancelReason,
        ) -> Result<AdapterExit, AdapterSupervisionError> {
            self.cleaned.set(true);
            self.clock
                .advance_to(self.cleanup_ns.max(self.clock.now_ns()));
            if self.fails_cleanup {
                return Err(AdapterSupervisionError::Process(
                    "fixture cleanup failed".into(),
                ));
            }
            Ok(AdapterExit::Reaped)
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn terminal_cleanup_and_original_expiry_precede_receipt_handoff() {
        for case in 0..5 {
            let (_, trial) = terminal_fixture(TERMINAL_TASK, b"terminal-cleanup-control");
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let deadline = Deadline::from_phase_timeout(
                clock,
                crate::model::wire::execution_error::EvalExecutionPhase::Agent,
                Duration::from_nanos(10),
            );
            let cleaned = Rc::new(Cell::new(false));
            let protocol = external_driver_protocol(&trial).unwrap();
            let candidate = AdapterEnvelope::new(
                trial.trial_id().as_str(),
                "external-driver-terminal",
                1,
                "external-driver-terminal",
                AdapterMessage::TrialTerminalCandidate {
                    output: serde_json::json!({"answer":"done"}),
                },
            );
            let driver = TerminalV1ExternalDriverFactory
                .prepare(trial.package(), &trial)
                .unwrap()
                .into_driver_for(trial.package(), &trial)
                .unwrap();
            let mut session = SharedTerminalSession {
                prepared_driver: driver,
                adapter: Some(Box::new(TerminalCandidateAdapter {
                    candidate: (case != 3).then_some(candidate),
                    sent: Vec::new(),
                    clock: sim.clone(),
                    cleanup_ns: if case == 1 { 11 } else { 1 },
                    fails_cleanup: case >= 2 && case != 4,
                    cleaned: cleaned.clone(),
                })),
                protocol,
                capture_session: ExternalCaptureSession::from_resolved_trial(&trial).unwrap(),
                trace: Arc::new(Mutex::new(DriverSessionTrace::default())),
            };
            if case == 4 {
                sim.advance_to(10);
            }
            let handed = Cell::new(false);
            let result = run_terminal_session(&deadline, &mut session, async |_| {
                assert!(cleaned.get());
                handed.set(true);
                Ok(())
            })
            .await;
            assert!(cleaned.get());
            assert_eq!(handed.get(), case == 0);
            match case {
                0 => assert!(result.is_ok()),
                1 | 4 => assert!(matches!(result, Err(EvalExecutionError::Timeout { .. }))),
                2 => assert!(matches!(result, Err(EvalExecutionError::ProcessFailure(_)))),
                3 => assert!(matches!(
                    result,
                    Err(EvalExecutionError::CleanupFailure { .. })
                )),
                _ => panic!("unexpected test case"),
            }
        }
    }
    #[tokio::test(flavor = "current_thread")]
    async fn shared_completion_preserves_order_and_error_precedence() {
        use std::cell::RefCell;

        struct CompletionSession {
            events: Rc<RefCell<Vec<&'static str>>>,
            fails_cleanup: bool,
        }

        #[async_trait(?Send)]
        impl ExternalTrialSession for CompletionSession {
            async fn request_terminal(
                &mut self,
            ) -> Result<ExternalTerminalReceipt, EvalExecutionError> {
                panic!("completion must not request another terminal exchange")
            }

            async fn close_stdin_and_await_exit(
                &mut self,
                grace: Duration,
            ) -> Result<Option<i32>, EvalExecutionError> {
                assert_eq!(grace, Duration::from_secs(2));
                self.events.borrow_mut().push("eof");
                Err(EvalExecutionError::InvalidRecipe("ignored EOF failure"))
            }

            async fn cancel_and_reap(&mut self) -> Result<(), EvalExecutionError> {
                self.events.borrow_mut().push("cleanup");
                if self.fails_cleanup {
                    Err(EvalExecutionError::InvalidRecipe("cleanup failure"))
                } else {
                    Ok(())
                }
            }
        }

        for case in 0..7 {
            let events = Rc::new(RefCell::new(Vec::new()));
            let mut session = CompletionSession {
                events: events.clone(),
                fails_cleanup: matches!(case, 2 | 4 | 6),
            };
            let outcome = if (3..=4).contains(&case) {
                Err(EvalExecutionError::InvalidRecipe("primary failure"))
            } else {
                Ok(foreign_terminal_receipt().await)
            };
            let result = finish_terminal_session(
                outcome,
                &mut session,
                || {
                    events.borrow_mut().push("deadline");
                    if case == 1 || case == 2 {
                        Err(EvalExecutionError::Timeout {
                            phase: crate::model::wire::execution_error::EvalExecutionPhase::Agent,
                            timeout: Duration::from_nanos(10),
                        })
                    } else {
                        Ok(())
                    }
                },
                async |_| {
                    events.borrow_mut().push("handoff");
                    if case == 5 {
                        Err(EvalExecutionError::InvalidRecipe("callback failure"))
                    } else {
                        Ok(())
                    }
                },
            )
            .await;
            let expected = match case {
                0 | 5 => vec!["eof", "cleanup", "deadline", "handoff"],
                1 | 2 | 6 => vec!["eof", "cleanup", "deadline"],
                3 | 4 => vec!["cleanup"],
                _ => panic!("unexpected test case"),
            };
            assert_eq!(*events.borrow(), expected);
            match (case, result) {
                (0, Ok(())) => (),
                (1, Err(EvalExecutionError::Timeout { .. })) => (),
                (2, Err(EvalExecutionError::CleanupFailure { primary, cleanup })) => {
                    assert!(matches!(*primary, EvalExecutionError::Timeout { .. }));
                    assert!(matches!(
                        *cleanup,
                        EvalExecutionError::InvalidRecipe("cleanup failure")
                    ));
                }
                (3, Err(EvalExecutionError::InvalidRecipe("primary failure"))) => (),
                (4, Err(EvalExecutionError::CleanupFailure { primary, cleanup })) => {
                    assert!(matches!(
                        *primary,
                        EvalExecutionError::InvalidRecipe("primary failure")
                    ));
                    assert!(matches!(
                        *cleanup,
                        EvalExecutionError::InvalidRecipe("cleanup failure")
                    ));
                }
                (5, Err(EvalExecutionError::InvalidRecipe("callback failure"))) => (),
                (6, Err(EvalExecutionError::InvalidRecipe("cleanup failure"))) => (),
                (_, result) => panic!("unexpected completion case {case}: {result:?}"),
            }
        }
    }

    /// Produces a genuine receipt for a different resolved run, never a report DTO.
    pub(super) async fn foreign_terminal_receipt() -> ExternalTerminalReceipt {
        let (_, trial) = terminal_fixture(TERMINAL_TASK, b"foreign-lifecycle-session");
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let deadline = Deadline::from_phase_timeout(
            clock,
            crate::model::wire::execution_error::EvalExecutionPhase::Agent,
            Duration::from_nanos(10),
        );
        let cleaned = Rc::new(Cell::new(false));
        let protocol = external_driver_protocol(&trial).unwrap();
        let candidate = AdapterEnvelope::new(
            trial.trial_id().as_str(),
            "external-driver-terminal",
            1,
            "external-driver-terminal",
            AdapterMessage::TrialTerminalCandidate {
                output: serde_json::json!({"answer":"done"}),
            },
        );
        let driver = TerminalV1ExternalDriverFactory
            .prepare(trial.package(), &trial)
            .unwrap()
            .into_driver_for(trial.package(), &trial)
            .unwrap();
        let mut session = SharedTerminalSession {
            prepared_driver: driver,
            adapter: Some(Box::new(TerminalCandidateAdapter {
                candidate: Some(candidate),
                sent: Vec::new(),
                clock: sim.clone(),
                cleanup_ns: 1,
                fails_cleanup: false,
                cleaned: cleaned.clone(),
            })),
            protocol,
            capture_session: ExternalCaptureSession::from_resolved_trial(&trial).unwrap(),
            trace: Arc::new(Mutex::new(DriverSessionTrace::default())),
        };
        run_terminal_session(&deadline, &mut session, async |receipt| Ok(receipt))
            .await
            .unwrap()
    }
}

#[cfg(test)]
mod wire_tests {
    use super::*;
    use crate::execution::contracts::adapter_protocol::{
        AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
    };
    use crate::execution::contracts::external_driver::test_support::{
        TERMINAL_TASK, terminal_fixture,
    };
    use crate::execution::contracts::external_driver::{
        NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
    };
    use crate::execution::task_runtime::{
        EvalTaskFactory, OpenTaskBudget, OpenedTask, TaskAdmissionRequest,
        test_support::{FakeCommand, FakeMechanism},
    };
    use crate::model::wire::task::runtime::{CommandState, TaskRole};
    use aiperf_core::clock::Clock;
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_workloads::agent::api::environment::{EnvLabel, ResolvedEnvironmentSpec};
    use aiperf_workloads::agent::api::environment::{EnvironmentOpenContext, EnvironmentReaper};
    use std::{collections::BTreeMap, rc::Rc};
    fn spec() -> ResolvedEnvironmentSpec {
        ResolvedEnvironmentSpec {
            image_platform: None,
            accelerators: Default::default(),
            image: "sha256:fake-image".into(),
            workdir: "/work".into(),
            environment: BTreeMap::new(),
            secret_environment: BTreeMap::new(),
            network_lease: "none".into(),
            user: Some("0".into()),
            cpus: None,
            memory_bytes: None,
            workspace: None,
        }
    }
    async fn open_spec_role(
        fake: &FakeMechanism,
        spec: &ResolvedEnvironmentSpec,
        clock: Rc<dyn Clock>,
        role: TaskRole,
    ) -> (OpenedTask, Rc<EnvironmentReaper>, Rc<dyn Clock>) {
        let reaper = EnvironmentReaper::new(clock.clone(), 16, 1_000_000_000);
        let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
        let label = EnvLabel::new("task-runtime-test").unwrap();
        let prepared = factory
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec,
                label: &label,
                task_id: "execution-agent",
                execution: None,
                role,
            })
            .unwrap();
        let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
        let opened = factory
            .open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::CurrentV1(provision.clone()),
            )
            .await
            .unwrap();
        (opened, reaper, clock)
    }
    #[tokio::test(flavor = "current_thread")]
    async fn private_ready_correlation_is_not_exposed_by_startup_errors() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"shared-wire");
                let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                    "driver-private-ready-canary",
                    "startup",
                    0,
                    "hello",
                    AdapterMessage::Ready {
                        protocol_version: 1,
                        capabilities: vec![ProtocolCapability::Driver],
                        implementation_digest: ArtifactDigest::from_bytes(
                            b"external-driver-transaction",
                        ),
                    },
                ))
                .unwrap();
                stdout.push(b'\n');
                stdout.extend(
                    serde_json::to_vec(&AdapterEnvelope::new(
                        trial.trial_id().as_str(),
                        "external-driver-terminal",
                        1,
                        "external-driver-terminal",
                        AdapterMessage::TrialTerminalCandidate {
                            output: serde_json::json!({"private":"discard-me"}),
                        },
                    ))
                    .unwrap(),
                );
                stdout.push(b'\n');
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    stdout,
                    is_interactive: true,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> =
                    crate::runs::external_agent::fixture_clock::FixtureClock::new();
                let (opened, reaper, _) =
                    open_spec_role(&fake, &spec(), clock, TaskRole::Agent).await;
                opened.task.activate_agent(None).unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap();
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let error = match run_prepared_terminal(opener).await {
                    Ok(_) => panic!("private foreign Ready was admitted"),
                    Err(error) => error,
                };
                assert!(!error.to_string().contains("driver-private-ready-canary"));
                assert_eq!(fake.commands().len(), 1);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
                assert_eq!(fake.deletes(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn actual_shared_command_negotiates_then_returns_original_live_proof() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"shared-wire");
                let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                    trial.trial_id().as_str(),
                    "startup",
                    0,
                    "hello",
                    AdapterMessage::Ready {
                        protocol_version: 1,
                        capabilities: vec![ProtocolCapability::Driver],
                        implementation_digest: ArtifactDigest::from_bytes(
                            b"external-driver-transaction",
                        ),
                    },
                ))
                .unwrap();
                stdout.push(b'\n');
                stdout.extend(
                    serde_json::to_vec(&AdapterEnvelope::new(
                        trial.trial_id().as_str(),
                        "external-driver-terminal",
                        1,
                        "external-driver-terminal",
                        AdapterMessage::TrialTerminalCandidate {
                            output: serde_json::json!({"private":"discard-me"}),
                        },
                    ))
                    .unwrap(),
                );
                stdout.push(b'\n');
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    stdout,
                    is_interactive: true,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> =
                    crate::runs::external_agent::fixture_clock::FixtureClock::new();
                let (opened, reaper, _) =
                    open_spec_role(&fake, &spec(), clock, TaskRole::Agent).await;
                opened.task.activate_agent(None).unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap();
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let completion = run_prepared_terminal(opener).await.unwrap();
                let evidence = opened
                    .task
                    .validate_agent_protocol_settlement(completion.settlement)
                    .await
                    .unwrap();
                assert_eq!(evidence.identity(), opened.admission.identity());
                assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
                assert_eq!(fake.commands().len(), 1);
                assert_eq!(fake.stops(), 0);
                let input = fake.command_stdin();
                let frames: Vec<HostEnvelope> = input[0]
                    .split(|byte| *byte == b'\n')
                    .filter(|bytes| !bytes.is_empty())
                    .map(|bytes| serde_json::from_slice(bytes).unwrap())
                    .collect();
                assert!(matches!(
                    frames.as_slice(),
                    [
                        HostEnvelope {
                            message: HostMessage::Hello { .. },
                            ..
                        },
                        HostEnvelope {
                            message: HostMessage::RequestTrialTerminal { .. },
                            ..
                        }
                    ]
                ));
                assert_eq!(
                    completion.receipt.session(),
                    &ExternalCaptureSession::from_resolved_trial(&trial).unwrap()
                );
                opened.guard.close().await.unwrap();
                reaper.drain().await;
                assert_eq!(fake.deletes(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn actual_shared_command_ignored_eof_keeps_original_stop_and_identity() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"shared-wire");
                let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                    trial.trial_id().as_str(),
                    "startup",
                    0,
                    "hello",
                    AdapterMessage::Ready {
                        protocol_version: 1,
                        capabilities: vec![ProtocolCapability::Driver],
                        implementation_digest: ArtifactDigest::from_bytes(
                            b"external-driver-transaction",
                        ),
                    },
                ))
                .unwrap();
                stdout.push(b'\n');
                stdout.extend(
                    serde_json::to_vec(&AdapterEnvelope::new(
                        trial.trial_id().as_str(),
                        "external-driver-terminal",
                        1,
                        "external-driver-terminal",
                        AdapterMessage::TrialTerminalCandidate {
                            output: serde_json::json!({"private":"discard-me"}),
                        },
                    ))
                    .unwrap(),
                );
                stdout.push(b'\n');
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    stdout,
                    is_interactive: true,
                    is_held: true,
                    ..Default::default()
                });
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock: Rc<dyn Clock> = sim.clone();
                let (opened, reaper, _) =
                    open_spec_role(&fake, &spec(), clock, TaskRole::Agent).await;
                opened.task.activate_agent(None).unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap();
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let original_deadline = opener.deadline().clone();
                let mut pending = Box::pin(run_prepared_terminal(opener));
                tokio::select! {
                    biased;
                    _ = &mut pending => panic!("held Driver exited before EOF grace"),
                    _ = async { for _ in 0..64 { tokio::task::yield_now().await; } } => {},
                }
                let command_id = opened
                    .task
                    .active_session()
                    .unwrap()
                    .command_id()
                    .to_owned();
                assert_eq!(fake.commands().len(), 1);
                assert_eq!(fake.stops(), 0);
                sim.advance_to(2_000_000_000);
                let completion = pending.await.unwrap();
                assert!(original_deadline.remaining().is_ok());
                assert_eq!(completion.settlement.command_id(), command_id);

                let evidence = opened
                    .task
                    .validate_agent_protocol_settlement(completion.settlement)
                    .await
                    .unwrap();
                assert_eq!(evidence.identity(), opened.admission.identity());
                assert_eq!(
                    evidence.state(),
                    CommandState::Settled {
                        exit_code: 137,
                        cause: crate::model::wire::task::runtime::SettlementCause::Cancelled,
                    }
                );
                assert_eq!(fake.commands().len(), 1);
                assert_eq!(fake.stops(), 1);
                let input = fake.command_stdin();
                let frames: Vec<HostEnvelope> = input[0]
                    .split(|byte| *byte == b'\n')
                    .filter(|bytes| !bytes.is_empty())
                    .map(|bytes| serde_json::from_slice(bytes).unwrap())
                    .collect();
                assert!(matches!(
                    frames.as_slice(),
                    [
                        HostEnvelope {
                            message: HostMessage::Hello { .. },
                            ..
                        },
                        HostEnvelope {
                            message: HostMessage::RequestTrialTerminal { .. },
                            ..
                        }
                    ]
                ));
                assert_eq!(
                    completion.receipt.session(),
                    &ExternalCaptureSession::from_resolved_trial(&trial).unwrap()
                );
                opened.guard.close().await.unwrap();
                reaper.drain().await;
                assert_eq!(fake.deletes(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn actual_shared_command_expiry_during_eof_cannot_return_candidate() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"shared-wire");
                let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                    trial.trial_id().as_str(),
                    "startup",
                    0,
                    "hello",
                    AdapterMessage::Ready {
                        protocol_version: 1,
                        capabilities: vec![ProtocolCapability::Driver],
                        implementation_digest: ArtifactDigest::from_bytes(
                            b"external-driver-transaction",
                        ),
                    },
                ))
                .unwrap();
                stdout.push(b'\n');
                stdout.extend(
                    serde_json::to_vec(&AdapterEnvelope::new(
                        trial.trial_id().as_str(),
                        "external-driver-terminal",
                        1,
                        "external-driver-terminal",
                        AdapterMessage::TrialTerminalCandidate {
                            output: serde_json::json!({"private":"discard-me"}),
                        },
                    ))
                    .unwrap(),
                );
                stdout.push(b'\n');
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    stdout,
                    is_interactive: true,
                    is_held: true,
                    ..Default::default()
                });
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock: Rc<dyn Clock> = sim.clone();
                let (opened, reaper, _) =
                    open_spec_role(&fake, &spec(), clock, TaskRole::Agent).await;
                opened.task.activate_agent(None).unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap();
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let original_deadline = opener.deadline().clone();
                let mut pending = Box::pin(run_prepared_terminal(opener));
                tokio::select! {
                    biased;
                    _ = &mut pending => panic!("held Driver exited before EOF grace"),
                    _ = async { for _ in 0..64 { tokio::task::yield_now().await; } } => {},
                }
                let command_id = opened
                    .task
                    .active_session()
                    .unwrap()
                    .command_id()
                    .to_owned();
                assert_eq!(fake.commands().len(), 1);
                assert_eq!(fake.stops(), 0);
                sim.advance_to(30_000_000_000);
                let error = match pending.await {
                    Ok(_) => panic!("expired Driver returned accepted candidate"),
                    Err(error) => error,
                };
                assert!(
                    matches!(error, EvalExecutionError::Timeout { .. }),
                    "{error:?}"
                );
                assert!(original_deadline.remaining().is_err());
                assert_eq!(fake.commands().len(), 1);
                assert_eq!(fake.stops(), 1);
                assert_eq!(
                    opened.task.active_session().unwrap().command_id(),
                    command_id
                );
                assert!(!opened.task.has_live_command());
                assert!(!error.to_string().contains("discard-me"));
                opened.guard.close().await.unwrap();
                reaper.drain().await;
                assert_eq!(fake.deletes(), 1);
            })
            .await;
    }

    use crate::capture::run_config::SandboxConfig;
    use crate::execution::task::harbor::BoundHarborTask;
    use crate::execution::task::image::TaskImage;
    use crate::model::wire::policy::PhaseNetwork;
    use crate::model::wire::policy::TrialNetworks;
    use crate::model::wire::policy::{VerifierEgress, VerifyMode};
    use crate::runs::run_plan::write_trial_json_at;
    use crate::runs::trial::fake::{FakeContainerState, FakeScript};
    use crate::runs::trial::{
        AgentPhaseOutcome, AgentStage, ExternalDriverRequest, HarborWorker, LocalProvider,
        StepVerificationSelection, TrialPlan, harbor_trial_fields, run_agent_stage,
    };
    use serde_json::Value;
    use sha2::{Digest as _, Sha256};

    fn terminal_lifecycle_plan(verify: VerifyMode) -> TrialPlan {
        TrialPlan {
            verify,
            agent_budget: Some(Duration::from_secs(600)),
            networks: TrialNetworks {
                agent: PhaseNetwork::Public,
                verifier: PhaseNetwork::NoNetwork,
            },
        }
    }
    fn sandbox(verify: VerifyMode, verifier_egress: VerifierEgress) -> SandboxConfig {
        SandboxConfig {
            extra_docker_compose: Vec::new(),
            force_build: false,
            verify,
            verifier_egress,
            image_ledger: None,
            image: None,
            source_cache: None,
            offline_images: None,
            workdir: None,
            backend: Default::default(),
            kubernetes: None,
        }
    }
    #[tokio::test(flavor = "current_thread")]
    async fn terminal_completion_freezes_verifies_and_writes_absent_native_observations() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for expected_answer in ["42", "wrong"] {
                use crate::execution::contracts::external_driver::test_support::{
                    TERMINAL_TASK, terminal_fixture,
                };
                use crate::execution::task_runtime::test_support::FakeMechanism;
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"lifecycle-wire");
                let mechanism = FakeMechanism::new();
                mechanism.set_agent_protocol_support(true);
                let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
                let prepared = select_external_driver(trial.package().native_graph().unwrap()).unwrap()
                    .prepare(trial.package(), &trial)
                    .unwrap()
                    .with_keyless_endpoint(
                        crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                            "http://keyless.example/v1".into(),
                        )
                        .unwrap(),
                    );
                let mut task = BoundHarborTask::bind_terminal_package(
                    &trial, &prepared, &factory, crate::execution::task::source_identity::TaskSourceIdentity::from_package(trial.imported(), "terminal"), None,
                )
                .unwrap();
                let agent_registry = terminal_registry_image(r#"{"os":"linux","architecture":"amd64","config":{}}"#);
                let verifier_registry = terminal_registry_image(r#"{"os":"linux","architecture":"amd64","config":{"Labels":{"fixture":"verifier"}}}"#);
                let reference = agent_registry.identity.image_reference();
                let verifier_reference = verifier_registry.identity.image_reference();
                task.image = TaskImage::Registry(agent_registry);
                let verifier = task.verifier.as_mut().unwrap();
                verifier.registry_image = Some(verifier_registry);
                crate::execution::task::image::workdir::resolve(&mut task, None).unwrap();
                let store = tempfile::tempdir().unwrap();
                let store_path = store.path().join("images.json");
                let images = BTreeMap::from([
                    (reference.clone(), serde_json::json!(["agent", {"/logs/artifacts/answer.txt":"42"}])),
                    (verifier_reference, serde_json::json!(["grader", {
                        "/tests/test.sh":"bundled verifier",
                        "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/logs/artifacts/answer.txt":expected_answer})).unwrap()
                    }])),
                ]);
                std::fs::write(&store_path, serde_json::to_vec(&serde_json::json!({
                    "images": images, "tags": {}, "workdirs": {}
                })).unwrap()).unwrap();
                let state = FakeContainerState::new(FakeScript { image_store: Some(store_path), ..Default::default() });
                        let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                            trial.trial_id().as_str(),
                            "startup",
                            0,
                            "hello",
                            AdapterMessage::Ready {
                                protocol_version: 1,
                                capabilities: vec![ProtocolCapability::Driver],
                                implementation_digest: ArtifactDigest::from_bytes(
                                    b"external-driver-transaction",
                                ),
                            },
                        ))
                        .unwrap();
                        stdout.push(b'\n');
                        stdout.extend(
                            serde_json::to_vec(&AdapterEnvelope::new(
                                trial.trial_id().as_str(),
                                "external-driver-terminal",
                                1,
                                "external-driver-terminal",
                                AdapterMessage::TrialTerminalCandidate {
                                    output: serde_json::json!({"private":"discard-me", "score":99}),
                                },
                            ))
                            .unwrap(),
                        );
                        stdout.push(b'\n');
                state.set_agent_protocol_transcript(vec!["/tools/driver.sh".into()], stdout);

                let clock: Rc<dyn Clock> = crate::runs::external_agent::fixture_clock::FixtureClock::new();
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let execution_identity = crate::model::wire::task::runtime::TrialExecutionContext { profile: "terminal".to_owned(),
                task: crate::model::wire::task::identity::direct_execution_task_id(&trial.trial().task),
                repetition_index: 0,
                trial: 0,
                generation: 0, };
                let mut services = worker.services(&clock);
                services.execution = Some(&execution_identity);
                let terminal_plan = terminal_lifecycle_plan(VerifyMode::Authored);
                let request = ExternalDriverRequest::new(prepared, trial).unwrap();
                let dir = tempfile::tempdir().unwrap();
                let trial = dir.path().join("trial");
                std::fs::create_dir(&trial).unwrap();
                let trial_custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&trial).unwrap();
                let sealed_agent = std::cell::RefCell::new(None);
                let (record, seal) = crate::runs::external_agent::run::run_uncaptured(
                    &task, terminal_plan, &services, &trial_custody, &sealed_agent, None, Some(request), &mut (),
                    async |_, _, _, _, terminal, _runtime, _state| {
                        let terminal = terminal.unwrap();
                        match run_prepared_terminal(terminal).await {
                            Ok(completion) => AgentPhaseOutcome::Terminal(Box::new(completion)),
                            Err(error) => AgentPhaseOutcome::ExecutionFailure(Box::new(error)),
                        }
                    }, async |_, _| Ok(()), async |_, _, _| Ok(()), None).await.unwrap();
                let control: Value = serde_json::from_slice(&std::fs::read(trial.join("agent-stage.json")).unwrap()).unwrap();
                assert_eq!(control["execution"], serde_json::to_value(&execution_identity).unwrap());
                assert_eq!(control["artifact_capture"], serde_json::to_value(&seal).unwrap());
                assert!(sealed_agent.borrow().is_some());
                let facts = {
                    let sealed = sealed_agent.borrow();
                    let original = &sealed.as_ref().unwrap().1;
                    assert!(original.agent.is_none());
                    assert!(original.patch.is_none());
                    original.external_terminal.clone().unwrap()
                };
                assert_eq!(facts.identity().image, reference);
                assert!(record.agent.is_none());
                assert!(record.patch.is_none());
                let (starts, stops, input) = state.agent_protocol_observations();
                assert_eq!((starts, stops), (1, 0));
                let frames: Vec<HostEnvelope> = input.split(|byte| *byte == b'\n').filter(|bytes| !bytes.is_empty()).map(|bytes| serde_json::from_slice(bytes).unwrap()).collect();
                assert!(matches!(frames.as_slice(), [HostEnvelope { message: HostMessage::Hello { .. }, .. }, HostEnvelope { message: HostMessage::RequestTrialTerminal { .. }, .. }]));
                assert!(record.artifacts.iter().any(|artifact| artifact.declaration.source() == "/logs/artifacts" && matches!(artifact.outcome, crate::runs::trial::ArtifactOutcome::Collected { .. })));
                assert_eq!(record.reward(), Some(if expected_answer == "42" { 1.0 } else { 0.0 }), "{:?}", record.verification);
                assert_eq!(record.external_terminal.as_ref(), Some(&facts));
                assert!(record.agent.is_none());
                assert!(record.patch.is_none());

                let annotations = crate::runs::trial::write_harbor_trial_artifacts_at(
                    &trial_custody, &trial.canonicalize().unwrap(), &record,
                    crate::runs::trial::HarborArtifactLayout::Trial,
                ).unwrap();
                assert!(annotations.iter().any(|entry| entry["source"] == "/logs/artifacts" && entry["status"] == "ok"));
                let mut fields = harbor_trial_fields(
                    &sandbox(VerifyMode::Authored, VerifierEgress::None),
                    terminal_lifecycle_plan(VerifyMode::Authored).networks,
                    &record,
                    0,
                )
                .unwrap();
                fields.insert("artifacts".into(), Value::Array(annotations));
                write_trial_json_at(
                    &trial_custody,
                    "org__repo-1",
                    None,
                    &crate::runs::run_plan::capture_trial_clock(&clock),
                    fields,
                )
                .unwrap();
                let document: Value =
                    serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap())
                        .unwrap();
                assert_eq!(
                    document["external_terminal"],
                    serde_json::to_value(&facts).unwrap()
                );
                for field in ["stop", "counters", "ledger", "trajectory"] {
                    assert_eq!(document.get(field), Some(&Value::Null));
                }
                assert!(
                    !String::from_utf8(std::fs::read(trial.join("trial.json")).unwrap())
                        .unwrap()
                        .contains("discard-me")
                );
                assert_ne!(record.image_id, record.verifier_image_id);
                assert!(record.teardown_errors.is_empty());
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
                }
            })
            .await;
    }
    fn terminal_registry_image(
        config_json: &str,
    ) -> crate::execution::task::image::PreparedRegistryImage {
        use crate::model::wire::image::ImagePlatform;
        use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
        use crate::model::wire::image::RegistryImageIdentity;
        let config_json = config_json.to_owned();
        let config_digest = format!("sha256:{:x}", Sha256::digest(config_json.as_bytes()));
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config_json.len()
            },
            "layers": []
        })
        .to_string();
        let identity = RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.into(),
            repository: "registry.example/tasks/networks".into(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest_json.as_bytes())),
            config_digest,
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        };
        crate::execution::task::image::PreparedRegistryImage {
            identity,
            manifest_json,
            config_json,
            entry_sha256: "a".repeat(64),
            uv_is_proven: false,
        }
    }

    #[test]
    fn closed_external_selector_resolves_only_the_exact_immutable_selector() {
        let (selected, _) = terminal_fixture(TERMINAL_TASK, b"closed-selector");
        let selected_package = selected.package.native_graph().unwrap().clone();

        let factory = select_external_driver(&selected_package)
            .expect("the sealed built-in selector resolves exactly");
        assert_eq!(factory.id(), "terminal_v1");

        let unknown = TERMINAL_TASK.replace(
            "external_driver_factory_id = \"terminal_v1\"",
            "external_driver_factory_id = \"unregistered\"",
        );
        let (unknown, _) = terminal_fixture(&unknown, b"closed-selector");
        let unknown_package = unknown.package.native_graph().unwrap().clone();
        let error = match select_external_driver(&unknown_package) {
            Ok(_) => panic!("an unregistered selector must not fall back to another driver"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::execution::contracts::external_driver::ExternalDriverError::PreparationRejected
        ));
    }
    #[tokio::test(flavor = "current_thread")]
    async fn terminal_completion_rechecks_identity_allowances_and_cancellation() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for case in 0..5 {
                    // Case 0 is the accepted operator-cancellation path. Cases
                    // 1-3 are refused, each for its own control: an expired
                    // allowance, an expired driver deadline, and a foreign
                    // receipt. Case 4 is a SECOND acceptance: a later command does
                    // not invalidate an earlier settlement, because the
                    // lookup resolves the settlement by the id it was registered
                    // under rather than by "the newest record", and that stays
                    // valid until eviction. Case 4 asserts that rule.
                    let is_refused = matches!(case, 1..=3);
                    use crate::execution::contracts::external_driver::test_support::{
                        TERMINAL_TASK, terminal_fixture,
                    };
                    use crate::execution::contracts::external_driver::{
                        NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
                    };
                    use crate::execution::task_runtime::test_support::FakeMechanism;
                    let (_, trial) = terminal_fixture(TERMINAL_TASK, b"lifecycle-wire");
                    let mechanism = FakeMechanism::new();
                    mechanism.set_agent_protocol_support(true);
                    let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
                    let prepared = TerminalV1ExternalDriverFactory
                        .prepare(trial.package(), &trial)
                        .unwrap()
                        .with_keyless_endpoint(
                            crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                                "http://keyless.example/v1".into(),
                            )
                            .unwrap(),
                        );
                    let mut task = BoundHarborTask::bind_terminal_package(
                        &trial,
                        &prepared,
                        &factory,
                        crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                            trial.imported(),
                            "terminal",
                        ),
                        None,
                    )
                    .unwrap();
                    use crate::model::wire::image::ImagePlatform;
                    use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
                    use crate::model::wire::image::RegistryImageIdentity;
                    let config_json =
                        r#"{"os":"linux","architecture":"amd64","config":{}}"#.to_owned();
                    let config_digest =
                        format!("sha256:{:x}", Sha256::digest(config_json.as_bytes()));
                    let manifest_json = serde_json::json!({
                        "schemaVersion": 2,
                        "mediaType": "application/vnd.oci.image.manifest.v1+json",
                        "config": {
                            "mediaType": "application/vnd.oci.image.config.v1+json",
                            "digest": config_digest,
                            "size": config_json.len()
                        },
                        "layers": []
                    })
                    .to_string();
                    let identity = RegistryImageIdentity {
                        schema: REGISTRY_IMAGE_SCHEMA.into(),
                        repository: "registry.example/tasks/networks".into(),
                        manifest_digest: format!(
                            "sha256:{:x}",
                            Sha256::digest(manifest_json.as_bytes())
                        ),
                        config_digest,
                        platform: ImagePlatform {
                            os: "linux".into(),
                            architecture: "amd64".into(),
                            variant: None,
                        },
                    };
                    let reference = identity.image_reference();
                    task.image =
                        TaskImage::Registry(crate::execution::task::image::PreparedRegistryImage {
                            identity,
                            manifest_json,
                            config_json,
                            entry_sha256: "a".repeat(64),
                            uv_is_proven: false,
                        });
                    let TaskImage::Registry(registry) = &task.image else {
                        panic!("unexpected test case")
                    };
                    let verifier = task.verifier.as_mut().unwrap();
                    verifier.registry_image = Some(registry.clone());
                    crate::execution::task::image::workdir::resolve(&mut task, None).unwrap();
                    let state = FakeContainerState::new(FakeScript::default());
                    let driver_sim = Rc::new(aiperf_core::clock::SimClock::new());
                    let clock: Rc<dyn Clock> = if case == 2 {
                        driver_sim.clone()
                    } else {
                        crate::runs::external_agent::fixture_clock::FixtureClock::new()
                    };
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                            .unwrap();
                    let sim = Rc::new(aiperf_core::clock::SimClock::new());
                    let allowance_clock: Rc<dyn Clock> = sim.clone();
                    let mut services = worker.services(&clock);
                    services.allowance_clock = &allowance_clock;
                    let cancellation = aiperf_workloads::agent::api::cancel::CancelLatch::new();
                    services.factory = &factory;
                    services.image_runtime = None;
                    let terminal_plan = terminal_lifecycle_plan(VerifyMode::Authored);
                    let request = ExternalDriverRequest::new(prepared, trial).unwrap();
                    let stage = run_agent_stage(
                        &task,
                        terminal_plan,
                        &services,
                        None,
                        Some(&cancellation),
                        Some(request),
                        &mut (),
                        async |dispatcher, _, _, _, terminal, _runtime, _state| {
                            let terminal = terminal.unwrap();
                            assert_eq!(terminal.identity().image, reference);
                            let original_driver_deadline = terminal.deadline().clone();
                            let trial = terminal.trial();
                            let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                                trial.trial_id().as_str(),
                                "startup",
                                0,
                                "hello",
                                AdapterMessage::Ready {
                                    protocol_version: 1,
                                    capabilities: vec![ProtocolCapability::Driver],
                                    implementation_digest: ArtifactDigest::from_bytes(
                                        b"external-driver-transaction",
                                    ),
                                },
                            ))
                            .unwrap();
                            stdout.push(b'\n');
                            stdout.extend(
                                serde_json::to_vec(&AdapterEnvelope::new(
                                    trial.trial_id().as_str(),
                                    "external-driver-terminal",
                                    1,
                                    "external-driver-terminal",
                                    AdapterMessage::TrialTerminalCandidate {
                                        output: serde_json::json!({"private":"discard-me"}),
                                    },
                                ))
                                .unwrap(),
                            );
                            stdout.push(b'\n');
                            mechanism.push_command(FakeCommand {
                                stdout,
                                is_interactive: true,
                                ..Default::default()
                            });
                            let mut completion = run_prepared_terminal(terminal).await.unwrap();
                            assert!(original_driver_deadline.remaining().is_ok());
                            match case {
                                0 => {
                                    cancellation
                                        .fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                                }
                                1 => {
                                    sim.advance_to(601_000_000_000);
                                    assert!(original_driver_deadline.remaining().is_ok());
                                }
                                2 => {
                                    driver_sim.advance_to(31_000_000_000);
                                    assert!(original_driver_deadline.remaining().is_err());
                                    assert_eq!(allowance_clock.now_ns(), 0);
                                }
                                3 => {
                                    let foreign = super::tests::foreign_terminal_receipt().await;
                                    assert_ne!(completion.receipt.session(), foreign.session());
                                    completion.receipt = foreign;
                                    assert!(original_driver_deadline.remaining().is_ok());
                                    assert_eq!(allowance_clock.now_ns(), 0);
                                }
                                4 => {
                                    use aiperf_workloads::agent::api::cancel::CancelLatch;
                                    use aiperf_workloads::agent::api::tool::ToolCallContext;
                                    use aiperf_core::model::agent::tool::ToolCall;
                                    use aiperf_core::model::agent::tool::ToolTermination;
                                    let previous_count = mechanism.commands().len();

                                    let call = ToolCall {
                                        call_id: aiperf_core::model::exchange::wire::ToolCallId::new(
                                            "write-answer",
                                        )
                                        .unwrap(),
                                        name: "bash".into(),
                                        args: bytes::Bytes::from_static(
                                            br#"{"command":"write answer.txt 42"}"#,
                                        ),
                                    };
                                    let stop = CancelLatch::new();
                                    let termination = dispatcher
                                        .dispatch(
                                            &call,
                                            &ToolCallContext {
                                                max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                                                planned_seq: None,
                                                stop: &stop,
                                                timeout_ns: Some(1_000_000_000),
                                            },
                                        )
                                        .await
                                        .termination;
                                    assert_eq!(termination, ToolTermination::Exited { code: 0 });
                                    let commands = mechanism.commands();
                                    assert_eq!(commands.len(), previous_count + 1);
                                    assert_ne!(
                                        commands.last().unwrap().command,
                                        completion.settlement.command_id()
                                    );
                                    assert!(original_driver_deadline.remaining().is_ok());
                                    assert_eq!(allowance_clock.now_ns(), 0);
                                }
                                _ => panic!("unexpected test case"),
                            }
                            AgentPhaseOutcome::Terminal(Box::new(completion))
                        },
                        async |_, _| Ok(()),
                        StepVerificationSelection::Enabled,
                    )
                    .await;
                    if case == 4 {
                        // A later command does not invalidate an earlier
                        // settlement: the lookup resolves it by the id it was
                        // registered under rather than by "the newest record",
                        // and that stays valid until eviction. Case 4 therefore
                        // asserts the ACCEPTANCE — the stage freezes to verify —
                        // where 1-3 assert the refusal.
                        assert!(
                            matches!(stage, AgentStage::Frozen(_)),
                            "an accepted terminal completion freezes the stage to verify"
                        );
                        worker.close().await;
                        assert_eq!(state.live_containers(), 0);
                        continue;
                    }
                    let AgentStage::Terminal(record) = stage else {
                        panic!("expired or cancelled terminal completion froze");
                    };
                    assert!(record.agent.is_none());
                    assert!(record.patch.is_none());
                    assert!(record.reward().is_none());
                    assert_eq!(record.external_terminal.is_none(), is_refused);
                    if is_refused {
                        assert!(matches!(
                            record.verification,
                            crate::model::wire::trial::record::VerifyRecord::Failed(
                                crate::model::wire::trial::record::StageFailure {
                                    stage: crate::model::wire::trial::stage::TrialStage::Agent,
                                    ..
                                }
                            )
                        ));
                    } else {
                        assert!(matches!(
                            record.verification,
                            crate::model::wire::trial::record::VerifyRecord::NotRun {}
                        ));
                    }
                    assert_eq!(mechanism.creates(), 1);
                    assert_eq!(mechanism.deletes(), 1);
                    worker.close().await;
                    assert_eq!(state.live_containers(), 0);
                }
            })
            .await;
    }
}
