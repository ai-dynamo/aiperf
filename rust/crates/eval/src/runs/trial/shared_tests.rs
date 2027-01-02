// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full trial regressions over framed effects under the actual shared runtime.

use super::*;
use crate::model::wire::plan::ComposeServiceName;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use fake::{FakeContainerState, FakeFault, FakeOperation, FakeScript};

mod artifacts;
mod fresh_replay;
#[cfg(unix)]
use aiperf_test_support::isolation;
#[cfg(unix)]
mod lifecycle_step_driver;
use crate::runs::trial::paused_clock;
mod successor_callbacks;
mod verifier_permissions;
mod verifier_timeout;
#[cfg(unix)]
mod verify_admission;

use successor_callbacks::successor_callbacks;

pub(super) fn task(solution: bool) -> BoundHarborTask {
    let root = tempfile::tempdir().unwrap();
    for directory in ["environment", "tests"] {
        std::fs::create_dir(root.path().join(directory)).unwrap();
    }
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        br#"{"task":"networks","files":{}}"#,
    )
    .unwrap();
    std::fs::write(
        root.path().join("tests/fake-expect.json"),
        br#"{"answer.txt":"42"}"#,
    )
    .unwrap();
    std::fs::write(root.path().join("tests/test.sh"), b"#!/bin/sh\n").unwrap();
    if solution {
        std::fs::create_dir(root.path().join("solution")).unwrap();
        std::fs::write(
            root.path().join("solution/solve.sh"),
            b"write answer.txt 42\n",
        )
        .unwrap();
    }
    let mut manifest = super::tests::manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork);
    manifest.agent_timeout = Some(Duration::from_secs(600));
    BoundHarborTask::synthetic(manifest, "write the answer", root)
}
#[test]
fn cpu_limits_reach_the_runtime_without_millicore_narrowing() {
    for value in [0.5, 0.0001, 5_000_000.0] {
        let cpu = aiperf_core::host_probe::cpu::CpuLimit::try_from(value).unwrap();
        let mut task = task(false);
        task.manifest.resources = Some(crate::model::wire::plan::ContainerResources {
            cpus: Some(cpu),
            memory_mb: None,
        });
        assert_eq!(
            environment_spec(&task, "fixture-image", "none").cpus,
            Some(cpu)
        );
    }
}

fn plan(verify: VerifyMode) -> TrialPlan {
    TrialPlan {
        verify,
        agent_budget: Some(Duration::from_secs(600)),
        networks: TrialNetworks {
            agent: PhaseNetwork::NoNetwork,
            verifier: PhaseNetwork::NoNetwork,
        },
    }
}
fn outcome() -> AgentOutcome {
    AgentOutcome {
        stop: AgentStopReason::Submitted,
        ledger: Default::default(),
        counters: Default::default(),
        trajectory: None,
        submit_call: None,
        child_fault: None,
    }
}
async fn write_answer(dispatcher: Rc<dyn ToolDispatcher>, wait_ns: u64) -> ToolTermination {
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("write-answer").unwrap(),
        name: "bash".into(),
        args: bytes::Bytes::from_static(br#"{"command":"write answer.txt 42"}"#),
    };
    let stop = CancelLatch::new();
    dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(wait_ns),
            },
        )
        .await
        .termination
}

async fn write_scoped_successor_answer(
    dispatcher: Rc<dyn ToolDispatcher>,
    wait_ns: u64,
) -> ToolTermination {
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("next-wire-id").unwrap(),
        name: "bash".into(),
        args: bytes::Bytes::from_static(br#"{"command":"write answer.txt 42"}"#),
    };
    let stop = CancelLatch::new();
    dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: Some(17),
                stop: &stop,
                timeout_ns: Some(wait_ns),
            },
        )
        .await
        .termination
}

#[tokio::test(flavor = "current_thread")]
async fn explicit_agent_secrets_travel_only_in_agent_start_and_are_redacted() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_workloads::agent::api::environment::SecretValue;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("secret-boundary").unwrap();
            let mut spec = environment_spec(&task(false), "fixture-image", "unrestricted");
            let sentinel = "explicit-agent-secret-sentinel";
            spec.secret_environment
                .insert("PROVIDER_CREDENTIAL".into(), SecretValue::new(sentinel));
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "secret-task",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            assert!(!format!("{:?}", prepared.identity).contains(sentinel));
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            assert!(
                !runtime
                    .command_context()
                    .unwrap()
                    .environment
                    .contains_key("PROVIDER_CREDENTIAL")
            );
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            let harness = runtime.resolve_user("0", &deadline).await.unwrap();
            assert!(!harness.environment.contains_key("PROVIDER_CREDENTIAL"));
            let run = async |purpose| {
                mechanism.push_command(FakeCommand {
                    stdout: sentinel.as_bytes().to_vec(),
                    stderr: sentinel.as_bytes().to_vec(),
                    ..Default::default()
                });
                let request = runtime.command(purpose, vec!["/bin/true".into()]).unwrap();
                let output = commands::run(runtime, request, &clock, Duration::from_secs(2))
                    .await
                    .unwrap();
                assert!(!String::from_utf8_lossy(output.stdout()).contains(sentinel));
                assert!(!String::from_utf8_lossy(output.stderr()).contains(sentinel));
            };
            run(CommandPurpose::Harness).await;
            runtime.activate_agent(None).unwrap();
            run(CommandPurpose::Agent).await;
            runtime.quiesce_agent(&deadline).await.unwrap();
            run(CommandPurpose::Verifier).await;
            let requests = mechanism.commands();
            assert_eq!(requests.len(), 3);
            for request in requests {
                assert!(!request.argv.iter().any(|value| value.contains(sentinel)));
                assert_eq!(
                    request
                        .environment
                        .get("PROVIDER_CREDENTIAL")
                        .map(String::as_str),
                    (request.purpose == CommandPurpose::Agent).then_some(sentinel)
                );
            }
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn provider_override_credential_reaches_only_the_agent_command() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_workloads::agent::api::environment::SecretValue;

    const CANARY: &str = "controller-authority-canary";
    const CONTAINER_VAR: &str = "ANTHROPIC_API_KEY";

    // The exact shape the scheduler's `DriverSelection::External` branch
    // produces from the admitted controller authority.
    let provider = ProviderEnvironmentOverride {
        environment: BTreeMap::new(),
        secret_environment: BTreeMap::from([(CONTAINER_VAR.to_owned(), SecretValue::new(CANARY))]),
        control_secrets: Vec::new(),
    };
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("provider-override").unwrap();
            let spec = agent_environment_spec(
                &task(false),
                "fixture-image",
                "unrestricted",
                Some(&provider),
            );
            assert_eq!(
                spec.secret_environment[CONTAINER_VAR].exposed(),
                CANARY,
                "the override's credential reaches the agent spec's secret environment"
            );
            assert!(
                !spec
                    .environment
                    .values()
                    .any(|value| value.contains(CANARY)),
                "the credential never reaches the public agent environment"
            );
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "provider-override-task",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            assert_eq!(
                prepared.inputs.agent_secret_environment[CONTAINER_VAR].exposed(),
                CANARY,
                "the admitted window carries the credential in the secret overlay"
            );
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            assert!(
                !runtime
                    .command_context()
                    .unwrap()
                    .environment
                    .contains_key(CONTAINER_VAR),
                "the public command context never carries the credential"
            );
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            let harness = runtime.resolve_user("0", &deadline).await.unwrap();
            assert!(!harness.environment.contains_key(CONTAINER_VAR));
            let run = async |purpose| {
                mechanism.push_command(FakeCommand::default());
                let request = runtime.command(purpose, vec!["/bin/true".into()]).unwrap();
                commands::run(runtime, request, &clock, Duration::from_secs(2))
                    .await
                    .unwrap();
            };
            run(CommandPurpose::Harness).await;
            runtime.activate_agent(None).unwrap();
            run(CommandPurpose::Agent).await;
            runtime.quiesce_agent(&deadline).await.unwrap();
            run(CommandPurpose::Verifier).await;
            let requests = mechanism.commands();
            assert_eq!(requests.len(), 3);
            for request in requests {
                assert!(
                    !request.argv.iter().any(|value| value.contains(CANARY)),
                    "no command argv carries the credential"
                );
                assert_eq!(
                    request.environment.get(CONTAINER_VAR).map(String::as_str),
                    (request.purpose == CommandPurpose::Agent).then_some(CANARY),
                    "only the Agent command receives the credential"
                );
            }
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn production_phase_binding_separates_semantic_harness_and_retained_private_values() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(false);
            task.resolve_environment_overrides(
                &BTreeMap::from([
                    ("MODE".into(), "safe".into()),
                    ("COUNT".into(), "1".into()),
                    ("PASSWORD".into(), "agent-canary".into()),
                ]),
                &BTreeMap::from([
                    ("PASSWORD".into(), "verifier-canary".into()),
                    ("VERSION".into(), "${PRIVATE_VERSION}".into()),
                ]),
                |name| (name == "PRIVATE_VERSION").then(|| "1.2.3".to_owned()),
            )
            .unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                aiperf_core::model::exchange::redact::SecretValues::default(),
            );
            let mut services = services;
            services.persistence_secrets = Some(scope.clone());
            let label = EnvLabel::new("phase-diagnostics").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            assert!(
                spec.secret_environment.is_empty(),
                "task values are not provider credentials"
            );
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "phase-diagnostics",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            let bytes = b"1.2.3 safe 1 agent-canary verifier-canary";
            mechanism.push_command(FakeCommand {
                stdout: bytes.to_vec(),
                stderr: bytes.to_vec(),
                ..Default::default()
            });
            let request = runtime
                .command(CommandPurpose::Harness, vec!["probe".into()])
                .unwrap();
            let output = commands::run(runtime, request, &clock, Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(
                output.stdout(),
                bytes,
                "Git/version/du inputs are not persistence projections"
            );
            assert_eq!(
                output.stderr(),
                b"1.2.3 safe 1 [REDACTED] verifier-canary",
                "Verifier-only provenance is not imported into Agent diagnostics"
            );
            mechanism.push_command(FakeCommand {
                stdout: b"1.2.3 (Claude Code)".to_vec(),
                ..Default::default()
            });
            let setup = crate::execution::environment::provider_setup::setup_task(
                crate::execution::environment::provider_setup::TaskSetupTarget {
                    task: runtime,
                    clock: clock.clone(),
                    network: "unrestricted",
                    timeout: Some(Duration::from_secs(10)),
                },
                crate::capture::run_config::ExternalAgentProvider::ClaudeCode,
                Some("1.2.3"),
                false,
            )
            .await;
            assert!(setup.failure.is_none(), "{:?}", setup.failure);
            assert_eq!(
                setup.installed_version.as_deref(),
                Some("1.2.3"),
                "semantic version parsing precedes diagnostic projection"
            );
            assert!(setup.commands[0].stdout.contains("1.2.3"));
            assert!(
                !setup.commands[0].stdout.contains("[REDACTED]"),
                "Verifier-only version does not classify Agent setup output"
            );
            runtime.activate_agent(None).unwrap();
            mechanism.push_command(FakeCommand {
                stdout: bytes.to_vec(),
                ..Default::default()
            });
            let dispatcher =
                crate::execution::environment::task_dispatcher::TaskToolDispatcher::new(
                    opened.task.clone(),
                    clock.clone(),
                    10_000,
                );
            let stop = CancelLatch::new();
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("phase-output")
                    .unwrap(),
                name: "bash".into(),
                args: bytes::Bytes::from_static(br#"{"command":"probe"}"#),
            };
            let observed = dispatcher
                .dispatch(
                    &call,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(
                observed.output.as_ref(),
                bytes,
                "semantic tool output reaches the agent before persistence projection"
            );
            assert_eq!(
                scope.snapshot().unwrap().redact_bytes(&observed.output),
                b"1.2.3 safe 1 [REDACTED:env-sourced] verifier-canary",
                "Agent persistence excludes Verifier-only values"
            );
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            runtime
                .retain_diagnostic_redactions(task.output_redactions(true))
                .unwrap();
            mechanism.push_command(FakeCommand {
                stdout: bytes.to_vec(),
                stderr: bytes.to_vec(),
                ..Default::default()
            });
            let request = commands::command(
                &contexts.verifier,
                CommandPurpose::Verifier,
                vec!["verify".into()],
            );
            let output = commands::run_verifier(runtime, request, &clock, &deadline)
                .await
                .unwrap();
            assert_eq!(output.stdout(), b"[REDACTED] safe 1 [REDACTED] [REDACTED]");
            assert_eq!(output.stderr(), output.stdout());
            let requests = mechanism.commands();
            assert!(!requests[0].environment.contains_key("PASSWORD"));
            assert!(!requests[1].environment.contains_key("PASSWORD"));
            assert_eq!(requests[2].environment["PASSWORD"], "agent-canary");
            assert_eq!(requests[3].environment["PASSWORD"], "verifier-canary");
            assert!(!requests[3].environment.contains_key("COUNT"));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_script_without_terminal_remains_infrastructure_and_keeps_custody() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};

    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("verifier-uncertainty").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "verifier-uncertainty",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            runtime.activate_agent(None).unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            for _ in 0..3 {
                mechanism.push_command(FakeCommand::default());
            }
            mechanism.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let observed = Rc::new(std::cell::Cell::new(0));
            let count = observed.clone();
            let mut services = services;
            services.verifier_terminal = Some(Rc::new(move |_| count.set(count.get() + 1)));
            let outcome = run_verifier(
                &services,
                &task,
                &VerifyStage::enter(),
                runtime,
                &contexts,
                PatchApply::InPlace,
                Duration::from_secs(60),
            )
            .await;
            assert!(matches!(
                outcome.result,
                Err(VerifierError::Infrastructure(_))
            ));
            let requests = mechanism.commands();
            assert_eq!(requests.len(), 4);
            assert_eq!(requests[3].argv, verifier_command());
            assert_eq!(
                observed.get(),
                0,
                "uncertainty is not a confirmed verifier exit"
            );
            assert!(runtime.has_live_command());
            let next = commands::command(
                &contexts.verifier,
                CommandPurpose::Verifier,
                vec!["never-admitted".into()],
            );
            assert!(matches!(
                runtime.start(next, &deadline).await,
                Err(crate::model::wire::task::runtime::TaskRuntimeError::Busy)
            ));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn verifier_deadline_retains_settled_partial_output_without_fabricating_a_reward() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};

    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("verifier-timeout-evidence").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "verifier-timeout-evidence",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            runtime.activate_agent(None).unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            for _ in 0..3 {
                mechanism.push_command(FakeCommand::default());
            }
            mechanism.push_command(FakeCommand {
                stdout: b"pytest collected 66 items\nstill running".to_vec(),
                stderr: b"warning: slow test".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let outcome = run_verifier(
                &services,
                &task,
                &VerifyStage::enter(),
                runtime,
                &contexts,
                PatchApply::InPlace,
                Duration::from_millis(500),
            )
            .await;
            assert!(
                matches!(
                    outcome.result,
                    Err(VerifierError::NoReward(NoRewardCause::VerifierTimeout))
                ),
                "the proven deadline stays an authored no-reward, never a measured result"
            );
            assert!(clock.now_ns() >= 500_000_000);
            let (stdout, stderr) = outcome
                .output
                .as_ref()
                .expect("the settled verifier's redacted partial output is timeout evidence");
            assert_eq!(stdout, b"pytest collected 66 items\nstill running");
            assert_eq!(stderr, b"warning: slow test");
            assert_eq!(
                outcome.exit_status, None,
                "a deadline is never a measured exit status"
            );
            let requests = mechanism.commands();
            assert_eq!(
                requests[3].argv,
                verifier_command(),
                "the verifier command follows the three setup commands"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_deadline_retains_no_diagnostic_output() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};

    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("harness-timeout-no-evidence").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "harness-timeout-no-evidence",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            mechanism.push_command(FakeCommand {
                stdout: b"semantic-not-diagnostic".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let request = runtime
                .command(CommandPurpose::Harness, vec!["held".into()])
                .unwrap();
            let error =
                match commands::run(runtime, request, &clock, Duration::from_millis(500)).await {
                    Err(error) => error,
                    Ok(_) => panic!("the held command cannot complete inside its lifetime"),
                };
            assert!(
                matches!(error, commands::CommandError::Deadline(None)),
                "Harness stdout is semantic input, never retained as a diagnostic"
            );
            assert!(clock.now_ns() >= 500_000_000);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolved_home_and_agent_overlays_must_fit_before_factory_readiness() {
    use crate::execution::task_runtime::{
        TaskContextRequest, TaskHomePolicy, test_support::FakeMechanism,
    };
    use aiperf_workloads::agent::api::environment::SecretValue;
    tokio::task::LocalSet::new()
        .run_until(async {
            for has_secret in [false, true] {
                let mechanism = Rc::new(FakeMechanism::new());
                let environment = (0..crate::model::wire::task::protocol::MAX_ITEMS
                    - usize::from(has_secret))
                    .map(|index| (format!("VARIABLE_{index}"), String::new()))
                    .collect();
                mechanism.set_command_context_base(TaskContextRequest {
                    user: crate::execution::task_runtime::TaskUserResolution::Lookup(
                        "1000".into(),
                    ),
                    cwd: "/work".into(),
                    environment,
                    home_policy: TaskHomePolicy::ResolvedUserDefault,
                });
                let factory = EvalTaskFactory::new(mechanism.clone());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let label = EnvLabel::new("resolved-home-framing").unwrap();
                let mut spec = environment_spec(&task(false), "fixture-image", "unrestricted");
                if has_secret {
                    spec.secret_environment.insert(
                        "PROVIDER_CREDENTIAL".into(),
                        SecretValue::new("sentinel"),
                    );
                }
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "resolved-home",
                        role: TaskRole::Agent,
                        execution: None,
                    })
                    .unwrap();
                let result = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                            clock.clone(),
                            Duration::from_secs(10),
                        )),
                    )
                    .await;
                assert!(
                    matches!(result, Err(TaskRuntimeError::Admission)),
                    "derived HOME must fit both public and explicit Agent environments before OpenedTask"
                );
                reaper.drain().await;
                assert_eq!(mechanism.creates(), 1);
                assert_eq!(mechanism.deletes(), 1, "the same guard owns refusal cleanup");
                assert!(
                    mechanism.commands().is_empty(),
                    "no authored Start can precede context admission"
                );
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn finite_nonpositive_phase_multipliers_expire_without_phase_effects() {
    tokio::task::LocalSet::new().run_until(async {
    for factor in [0.0, -2.0] {
        for phase in ["agent", "verifier", "build"] {
            for ready in [false, true] {
                let allowance_clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                // Freeze/export uses real async disk IO. Its finite transport
                // deadlines must not be advanced by the bare simulation pump.
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                    let mut task = task(false);
                    let multipliers = run_config::TimeoutMultipliers {
                        agent: (phase == "agent").then_some(factor),
                        verifier: (phase == "verifier").then_some(factor),
                        environment_build: (phase == "build").then_some(factor),
                        ..Default::default()
                    };
                    task.bind_timeout_multipliers(Some(multipliers)).unwrap();
                    let state = FakeContainerState::new(FakeScript::default());
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                            .unwrap();
                    let budgets = crate::model::wire::budget::ResolvedBudgets {
                        policy: crate::model::wire::budget::BudgetPolicy::ReadyV2,
                        admission_wait_seconds: Some(600.0),
                        agent_provision_seconds: Some(600.0),
                        verifier_provision_seconds: Some(600.0),
                        sources: [crate::model::wire::budget::BudgetSource::HarborDefault; 3],
                    };
                    let mut services = worker.services(&clock);
                    services.allowance_clock = &allowance_clock;
                    if ready {
                        services.budgets = Some(&budgets);
                    }
                    let mut plan = plan(VerifyMode::Fresh);
                    plan.agent_budget = Some(
                        multipliers
                            .scale(Duration::from_secs(600), multipliers.agent)
                            .unwrap(),
                    );
                    let called = std::cell::Cell::new(false);
                    let record =
                        run_trial(&task, plan, &services, async |dispatcher, _, _, _, _terminal, _runtime| crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            called.set(true);
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        })))
                        .await;
                    let log = state.log();
                    if phase == "agent" {
                        assert!(
                            !called.get(),
                            "expired Agent never starts a model or tool call"
                        );
                        assert!(record.agent.is_none(), "no callback outcome was returned");
                        let failure = record.agent_failure.as_ref().unwrap();
                        assert_eq!(failure.kind, OrdinaryAgentFailureKind::Timeout);
                        assert_eq!(failure.failure.stage, TrialStage::Agent);
                        assert!(failure.failure.admission.is_none());
                        assert_eq!(
                            record.reward(),
                            Some(0.0),
                            "the untouched baseline is still verified"
                        );
                        assert!(!log.iter().any(|event| event.starts_with("agent:")));
                    } else {
                        let expected = if phase == "build" {
                            TrialStage::Provision
                        } else {
                            TrialStage::Verify
                        };
                        assert!(
                            matches!(&record.verification, VerifyRecord::Failed(failure) if failure.stage == expected)
                        );
                        assert_eq!(called.get(), phase != "build");
                        assert_eq!(record.reward(), None);
                        assert!(!log.iter().any(|event| event.starts_with("verify:")));
                        if phase == "build" {
                            assert!(!log.iter().any(|event| event.starts_with("image_build:")
                                || event.starts_with("create:")));
                            let runtime = services.image_runtime.as_deref().unwrap();
                            assert!(matches!(
                                crate::execution::task::image::build_task_image(
                                    runtime,
                                    &task,
                                    "must-not-build"
                                ),
                                Err(EvalExecutionError::Timeout {
                                    timeout: Duration::ZERO,
                                    ..
                                })
                            ));
                            assert_eq!(
                                state.log(),
                                log,
                                "preflight build also expires before provider calls"
                            );
                        } else {
                            assert_eq!(
                                log.iter()
                                    .filter(|event| event.starts_with("create:"))
                                    .count(),
                                1,
                                "expired verifier must not create a fresh target"
                            );
                        }
                    }
                    worker.close().await;
                    assert_eq!(state.live_containers(), 0);
            }
        }
    }
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn missing_wall_budget_finishes_and_verifies_after_long_injected_elapsed_time() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace] {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let allowance_clock: Rc<dyn Clock> = sim.clone();
                let mut task = task(false);
                task.manifest.agent_timeout = None;
                let state = FakeContainerState::new(FakeScript::default());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut plan = plan(mode);
                plan.agent_budget = None;
                let mut services = worker.services(&clock);
                services.allowance_clock = &allowance_clock;
                let record = run_trial(
                    &task,
                    plan,
                    &services,
                    async |dispatcher, wall_ns, deadline, _, _terminal, _runtime| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            assert_eq!(wall_ns, None);
                            assert!(deadline.is_none());
                            // Cross the ordinary 600-second Agent allowance without
                            // advancing real disk/transport deadlines or waiting in real time.
                            sim.advance_to(1_200_000_000_000);
                            assert_eq!(services.allowance_clock.now_ns(), 1_200_000_000_000);
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        }))
                    },
                )
                .await;
                assert_eq!(
                    record.agent.as_ref().unwrap().stop,
                    AgentStopReason::Submitted
                );
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_binding_refuses_native_plain_command_and_oracle_fallback_before_effects() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored] {
                use crate::execution::contracts::external_driver::test_support::{
                    TERMINAL_TASK, terminal_fixture,
                };
                use crate::execution::contracts::external_driver::{
                    NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
                };
                use crate::execution::task_runtime::test_support::FakeMechanism;
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"fallback-refusal");
                let mechanism = FakeMechanism::new();
                mechanism.set_agent_protocol_support(true);
                let factory = EvalTaskFactory::new(Rc::new(mechanism));
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap()
                    .with_keyless_endpoint(
                        crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                            "http://keyless.example/v1".into(),
                        )
                        .unwrap(),
                    );
                let task = BoundHarborTask::bind_terminal_package(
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
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let before = state.log();
                let AgentStage::Terminal(record) = run_agent_stage(
                    &task,
                    plan(mode),
                    &services,
                    None,
                    None,
                    None,
                    &mut (),
                    async |_, _, _, _, _terminal, _runtime, _state| {
                        panic!("terminal metadata reached an ordinary agent callback")
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await
                else {
                    panic!("terminal metadata froze without explicit admission")
                };
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure {
                        stage: TrialStage::Provision,
                        admission: Some(AdmissionFailure::Refused),
                        ..
                    })
                ));
                assert!(record.agent.is_none());
                assert!(record.image_id.is_none());
                let OracleRun::Ran { record, solve } =
                    run_oracle_attempt(&task, plan(mode), &services, None, None).await
                else {
                    panic!("terminal fixture must carry an oracle solution")
                };
                assert!(solve.is_none());
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure {
                        stage: TrialStage::Provision,
                        admission: Some(AdmissionFailure::Refused),
                        ..
                    })
                ));
                assert_eq!(
                    state.log(),
                    before,
                    "no image or task operation may precede terminal admission"
                );
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_preparation_runs_only_reference_solution_without_driver_capability() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for expected_answer in ["42", "wrong"] {
                let mode = VerifyMode::Authored;
                use crate::execution::contracts::external_driver::test_support::{
                    TERMINAL_TASK, terminal_fixture,
                };
                let task_toml = TERMINAL_TASK.replacen(
                    "\n[task]", "\nartifacts = [\"/work/answer.txt\"]\n[task]", 1,
                );
                let (imported, _) = terminal_fixture(&task_toml, b"reference-only");
                let source = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                    &imported, "terminal",
                );
                let mut task = BoundHarborTask::bind_terminal_preparation(&imported, source.clone(), Some("/work")).unwrap();
                let store = tempfile::tempdir().unwrap();
                let reference = format!("sha256:{}", "b".repeat(64));
                let verifier_reference = format!("sha256:{}", "c".repeat(64));
                let store_path = store.path().join("images.json");
                let images = BTreeMap::from([
                    (reference.clone(), serde_json::json!(["agent", {}])),
                    (
                        verifier_reference.clone(),
                        serde_json::json!(["grader", {
                            "/tests/test.sh":"bundled verifier",
                            "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/work/answer.txt":expected_answer})).unwrap()
                        }]),
                    ),
                ]);
                std::fs::write(&store_path, serde_json::to_vec(&serde_json::json!({
                    "images":images, "tags":{}, "workdirs":{reference.clone():"/", verifier_reference.clone():"/"}
                })).unwrap()).unwrap();
                let state = FakeContainerState::new(FakeScript {
                    image_store: Some(store_path),
                    ..Default::default()
                });

                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let before = state.log();
                let AgentStage::Terminal(record) = run_agent_stage(
                    &task,
                    plan(mode),
                    &services, None,
                    None,
                    None,
                    &mut (),
                    async |_, _, _, _, _terminal, _runtime, _state| {
                        panic!("terminal metadata reached an ordinary agent callback")
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await
                else {
                    panic!("terminal metadata froze without explicit admission")
                };
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure {
                        stage: TrialStage::Provision,
                        admission: Some(AdmissionFailure::Refused),
                        ..
                    })
                ));
                assert!(record.agent.is_none());
                assert!(record.image_id.is_none());
                assert_eq!(state.log(), before);
                let tag = format!("aiperf-eval-task:{}", &source.normalized_package_digest.bare_hex()[..16]);
                state.set_image_build_outputs(vec![
                    (format!("{tag}-verifier"), verifier_reference.clone()),
                    (tag.clone(), reference.clone()),
                ]).unwrap();
                let verifier_image = crate::execution::task::image::prepare_verifier_image(
                    &state.runtime(), &task, &reference,
                ).unwrap().unwrap();
                let verifier = task.verifier.as_mut().unwrap();
                verifier.workdir = Some(verifier_image.workdir.clone());
                verifier.image = Some(verifier_image);
                assert!(!LocalProvider::Fake(state.clone()).ordinary_runtime_facts().unwrap().supports_agent_protocol);
                let OracleRun::Ran { record, solve } =
                    run_oracle_attempt(&task, plan(mode), &services, None, None).await
                else {
                    panic!("terminal fixture must carry an oracle solution")
                };
                assert!(solve.is_some(), "{:?}", record.verification);
                assert_eq!(record.reward(), Some(if expected_answer == "42" { 1.0 } else { 0.0 }), "{:?}", record.verification);
                assert!(!state.log().iter().any(|line| line.contains("tools/driver.sh")));
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn agent_attempt_follows_a_recreate_before_freeze_and_verifies() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let record = run_trial(
                    &task,
                    plan(mode),
                    &services,
                    async |dispatcher, _, _, _, _terminal, _runtime| {
                        assert_eq!(
                            write_answer(dispatcher, 1_000_000_000).await,
                            ToolTermination::Exited { code: 0 }
                        );
                        // The container is recreated between the agent's work and
                        // the freeze: the runtime follows the re-resolved
                        // generation, and freeze + verification still proceed.
                        state.recreate_task("networks");
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new(outcome()))
                    },
                )
                .await;
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                assert_eq!(state.live_containers(), 0);
                worker.close().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn agent_phase_failures_do_not_fabricate_outcomes_or_verify() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let AgentStage::Terminal(record) = run_agent_stage(
                    &task,
                    plan(mode),
                    &services, None,
                    None,
                    None,
                    &mut (),
                    async |_, _, _, _, terminal, _runtime, _state| {
                        assert!(terminal.is_none());
                        if mode == VerifyMode::Fresh {
                            AgentPhaseOutcome::RuntimeFailure(TaskRuntimeError::Deadline)
                        } else {
                            AgentPhaseOutcome::DriverFailure(
                                crate::execution::contracts::external_driver::ExternalDriverError::TerminalReceiptRejected
                            )
                        }
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                ).await else { panic!("unproven phase failure authorized freeze") };
                assert!(record.agent.is_none(), "no native outcome or zero metrics may be fabricated");
                assert!(record.patch.is_none());
                assert!(record.reward().is_none());
                assert!(matches!(record.verification, VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Agent, ..
                })));
                assert!(!state.log().iter().any(|entry| entry.starts_with("freeze:") || entry.starts_with("verify:")));
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn factory_admission_identity_survives_provision_activation_and_freeze() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let mut opened = match provision_stage(
                    &task,
                    plan(mode),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    ProvisionPurpose::Agent,
                    None,
                )
                .await
                {
                    Ok(opened) => opened,
                    Err(record) => panic!("provision failed: {:?}", record.verification),
                };
                let admitted_identity = opened.resource.admission.identity().clone();
                assert_eq!(opened.task.identity(), admitted_identity);
                assert!(opened.activate(&services).unwrap());
                assert_eq!(opened.resource.admission.identity(), &admitted_identity);
                assert_eq!(
                    write_answer(opened.dispatcher().unwrap(), 1_000_000_000).await,
                    ToolTermination::Exited { code: 0 }
                );
                opened.record.agent = Some(outcome());
                let AgentStage::Frozen(frozen) =
                    freeze_stage(&task, &services, opened, None, None).await
                else {
                    panic!("readiness-bound trial did not freeze")
                };
                assert_eq!(frozen.identity, admitted_identity);
                assert_eq!(frozen.quiescence.identity(), &admitted_identity);
                assert!(frozen.resource.windows.is_some());
                assert!(frozen.resource.agent_guard.is_some());
                let record = run_verify_stage(
                    &task,
                    plan(mode),
                    &services,
                    None,
                    *frozen,
                    async |_| Ok(()),
                )
                .await;
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                if mode == VerifyMode::Fresh {
                    let patch = record.patch.as_ref().unwrap();
                    assert!(!patch.bytes.is_empty());
                    assert_eq!(patch.sha256, format!("{:x}", Sha256::digest(&patch.bytes)));
                } else {
                    assert!(record.patch.is_none());
                    assert!(record.base_commit.is_none());
                    assert!(record.base_tree.is_none());
                }
                let VerifyRecord::Verified { apply, .. } = record.verification else {
                    panic!("missing verified result")
                };
                assert_eq!(
                    apply,
                    if mode == VerifyMode::Fresh {
                        PatchApply::Index
                    } else {
                        PatchApply::InPlace
                    }
                );
                let log = state.log();
                assert_eq!(
                    log.iter()
                        .filter(|entry| entry.starts_with("create:"))
                        .count(),
                    if mode == VerifyMode::Fresh { 2 } else { 1 }
                );
                if mode == VerifyMode::Fresh {
                    assert!(
                        log.iter().position(|s| s.starts_with("freeze:")).unwrap()
                            < log.iter().position(|s| s.starts_with("verify:")).unwrap()
                    );
                } else {
                    assert!(!log.iter().any(|s| s.starts_with("freeze:")));
                }
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn frozen_verification_rejects_an_identical_manifest_from_another_source() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (mode, retained) in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored]
                .into_iter()
                .flat_map(|mode| [false, true].map(|retained| (mode, retained)))
            {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let mut opened = match provision_stage(
                    &task,
                    plan(mode),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    ProvisionPurpose::Agent,
                    None,
                )
                .await
                {
                    Ok(opened) => opened,
                    Err(record) => panic!("provision failed: {:?}", record.verification),
                };
                assert!(opened.activate(&services).unwrap());
                assert_eq!(
                    write_answer(opened.dispatcher().unwrap(), 1_000_000_000).await,
                    ToolTermination::Exited { code: 0 }
                );
                opened.record.agent = Some(outcome());
                let AgentStage::Frozen(frozen) =
                    freeze_stage(&task, &services, opened, None, None).await
                else {
                    panic!("readiness-bound trial did not freeze")
                };
                let mut replacement = self::task(false);
                replacement.manifest = task.manifest.clone();
                let record = if retained {
                    match frozen
                        .verify_shared_step(&replacement, &services, None)
                        .await
                    {
                        Ok(_) => panic!("foreign source authorized retained grading"),
                        Err(record) => *record,
                    }
                } else {
                    run_verify_stage(
                        &replacement,
                        plan(mode),
                        &services,
                        None,
                        *frozen,
                        async |_| panic!("foreign source authorized publication"),
                    )
                    .await
                };
                assert!(record.reward().is_none());
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure {
                        stage: TrialStage::Verify,
                        ..
                    })
                ));
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                assert_eq!(state.live_containers(), 0);
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn shared_verifier_work_retains_original_resource_until_explicit_final_close() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let simulated = Rc::new(SimClock::new());
            simulated.advance_to(7_000_000_000);
            let clock: Rc<dyn Clock> = simulated;
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let services = worker.services(&clock);
            let mut opened = provision_stage(
                &task,
                plan(VerifyMode::InPlace),
                StepVerificationSelection::Enabled,
                &services,
                None,
                ProvisionPurpose::Agent,
                None,
            )
            .await
            .unwrap_or_else(|record| panic!("provision failed: {:?}", record.verification));
            assert!(opened.activate(&services).unwrap());
            assert_eq!(
                write_answer(opened.dispatcher().unwrap(), 1_000_000_000).await,
                ToolTermination::Exited { code: 0 }
            );
            opened.record.agent = Some(outcome());
            let AgentStage::Frozen(frozen) =
                freeze_stage(&task, &services, opened, None, None).await
            else {
                panic!("original window did not freeze")
            };
            let observations = Rc::new(std::cell::RefCell::new(Vec::new()));
            let observed = observations.clone();
            assert_eq!(clock.now_ns(), 7_000_000_000);
            let mut services = services;
            services.verifier_terminal = Some(Rc::new(move |observation| {
                observed.borrow_mut().push(observation);
                panic!("optional observation fixture");
            }));
            let verified = frozen
                .verify_shared_step(&task, &services, None)
                .await
                .unwrap_or_else(|record| {
                    panic!("retained Shared grading failed: {:?}", record.verification)
                });
            assert_eq!(clock.now_ns(), 7_000_000_000);
            {
                let observations = observations.borrow();
                let [observation] = observations.as_slice() else {
                    panic!("one original confirmed verifier exit");
                };
                assert_eq!(observation.exit_status, 0);
                assert_eq!(observation.at_ns, 7_000_000_000);
            }
            assert_eq!(verified.record().reward(), Some(1.0));
            let FrozenTrial {
                mut resource,
                mut record,
                task: original,
                quiescence,
                ..
            } = verified.frozen;
            let identity = original.identity().clone();
            assert_eq!(record.reward(), Some(1.0));
            assert_eq!(state.live_containers(), 1);
            assert!(resource.agent_guard.is_some());
            assert!(original.command_context().is_ok());
            let next = resource
                .windows
                .as_mut()
                .unwrap()
                .advance(
                    quiescence,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &Deadline::from_timeout(clock.clone(), Duration::from_secs(2)),
                )
                .await
                .unwrap();
            assert_eq!(next.identity(), identity);
            assert!(matches!(
                original.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            phase_contexts(&next, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            let dispatcher = Rc::new(
                crate::execution::environment::task_dispatcher::TaskToolDispatcher::new(
                    next.clone(),
                    clock.clone(),
                    10_000,
                ),
            );
            next.activate_agent(None).unwrap();
            assert_eq!(
                write_answer(dispatcher, 1_000_000_000).await,
                ToolTermination::Exited { code: 0 }
            );
            assert_eq!(state.live_containers(), 1);
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count(),
                1
            );
            assert!(resource.close(&mut record).await);
            assert!(matches!(
                next.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
            assert_eq!(record.reward(), Some(1.0));
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn retained_shared_grading_preserves_zero_and_closes_failure_custody() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (write_expected, fault, expected_reward) in [
                (false, None, Some(0.0)),
                (true, None, Some(1.0)),
                (true, Some(FakeOperation::Verifier), None),
                (true, Some(FakeOperation::VerifierNoReward), None),
                (true, Some(FakeOperation::VerifierInvalidReward), None),
            ] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript {
                    faults: fault
                        .map(|op| FakeFault {
                            task: "networks".into(),
                            op,
                            times: 1,
                        })
                        .into_iter()
                        .collect(),
                    ..FakeScript::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let mut opened = provision_stage(
                    &task,
                    plan(VerifyMode::InPlace),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    ProvisionPurpose::Agent,
                    None,
                )
                .await
                .unwrap_or_else(|record| panic!("provision failed: {:?}", record.verification));
                assert!(opened.activate(&services).unwrap());
                if write_expected {
                    assert_eq!(
                        write_answer(opened.dispatcher().unwrap(), 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                }
                opened.record.agent = Some(outcome());
                let AgentStage::Frozen(frozen) =
                    freeze_stage(&task, &services, opened, None, None).await
                else {
                    panic!("original window did not freeze")
                };
                match frozen.verify_shared_step(&task, &services, None).await {
                    Ok(verified) => {
                        assert!(expected_reward.is_some());
                        assert_eq!(verified.record().reward(), expected_reward);
                        assert_eq!(state.live_containers(), 1);
                        let record = verified.close().await;
                        assert_eq!(record.reward(), expected_reward);
                    }
                    Err(record) => {
                        assert!(expected_reward.is_none(), "{:?}", record.verification);
                        assert!(record.reward().is_none());
                    }
                }
                assert_eq!(state.live_containers(), 0);
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn fresh_and_in_place_use_the_same_freeze_and_reward_path() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace, VerifyMode::Authored] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let record = run_trial(
                    &task,
                    plan(mode),
                    &worker.services(&clock),
                    async |dispatcher, _, _, _, _terminal, _runtime| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        }))
                    },
                )
                .await;
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                if mode == VerifyMode::Fresh {
                    let patch = record.patch.as_ref().unwrap();
                    assert!(!patch.bytes.is_empty());
                    assert_eq!(patch.sha256, format!("{:x}", Sha256::digest(&patch.bytes)));
                } else {
                    assert!(record.patch.is_none());
                    assert!(record.base_commit.is_none());
                    assert!(record.base_tree.is_none());
                }
                let VerifyRecord::Verified { apply, .. } = record.verification else {
                    panic!("missing verified result")
                };
                assert_eq!(
                    apply,
                    if mode == VerifyMode::Fresh {
                        PatchApply::Index
                    } else {
                        PatchApply::InPlace
                    }
                );
                let log = state.log();
                assert_eq!(
                    log.iter()
                        .filter(|entry| entry.starts_with("create:"))
                        .count(),
                    if mode == VerifyMode::Fresh { 2 } else { 1 }
                );
                if mode == VerifyMode::Fresh {
                    assert!(
                        log.iter().position(|s| s.starts_with("freeze:")).unwrap()
                            < log.iter().position(|s| s.starts_with("verify:")).unwrap()
                    );
                } else {
                    assert!(!log.iter().any(|s| s.starts_with("freeze:")));
                }
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn local_artifact_spool_failure_is_diagnostic_only_for_live_authority() {
    use crate::execution::task_runtime::test_support::FakeMechanism;

    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(local_artifact_spool_failure_is_diagnostic_only_for_live_authority)
        ),
        &[("TMPDIR", Some("/dev/null"))],
    ) {
        return;
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(
                &LocalProvider::Fake(FakeContainerState::new(Default::default())),
                &clock,
                None,
            )
            .unwrap();
            let services = worker.services(&clock);
            let factory = EvalTaskFactory::new(Rc::new(FakeMechanism::new()));
            let spec = ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "fake-image".into(),
                workdir: "/work".into(),
                user: Some("0".into()),
                environment: Default::default(),
                secret_environment: Default::default(),
                network_lease: "none".into(),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    spec: &spec,
                    label: services.label,
                    task_id: "local-artifact-spool",
                    execution: None,
                    role: TaskRole::Agent,
                    topology: None,
                    source_install: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: services.reaper,
                        clock: &clock,
                        label: services.label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            let declared = [ArtifactSpec::collected_for_service(
                "/logs/artifacts".into(),
                None,
                Vec::new(),
                ComposeServiceName::main(),
            )];
            // The invalid temporary directory fails locally, before opening a helper stream.
            let context = opened.task.command_context().unwrap();
            let artifacts =
                collect_declared_artifacts(&opened.task, context, &services, &declared, None, true)
                    .await
                    .unwrap();
            assert!(matches!(artifacts[0].outcome, ArtifactOutcome::Unavailable));
            assert!(matches!(
                collect_declared_artifacts(
                    &opened.task,
                    context,
                    &services,
                    &declared,
                    None,
                    false
                )
                .await,
                Err(TaskRuntimeError::Transport),
            ));
            assert!(!opened.task.has_live_command());
            opened.task.activate_agent(None).unwrap();
            opened
                .task
                .quiesce_agent(&Deadline::from_timeout(
                    clock.clone(),
                    Duration::from_secs(5),
                ))
                .await
                .unwrap();
            opened.guard.close().await.unwrap();
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn declared_artifacts_use_task_tar_and_stream_large_binary_payloads() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use std::io::Write;
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(
                &LocalProvider::Fake(FakeContainerState::new(Default::default())),
                &clock,
                None,
            )
            .unwrap();
            let services = worker.services(&clock);
            let fake = FakeMechanism::new();
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let spec = ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "fake-image".into(),
                workdir: "/work".into(),
                user: Some("0".into()),
                environment: [("LC_ALL".into(), "C.UTF-8".into())].into(),
                secret_environment: Default::default(),
                network_lease: "none".into(),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            // This fake reports its explicit observed context, not spec.environment.
            fake.set_context(TaskCommandContext {
                cwd: spec.workdir.clone(),
                environment: spec.environment.clone(),
                uid: 0,
                gid: 0,
                groups: vec![],
            });
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: services.label,
                    task_id: "artifact-tar",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: services.reaper,
                        clock: &clock,
                        label: services.label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            let context = opened.task.command_context().unwrap().clone();
            assert_eq!(context.environment, spec.environment);
            fake.push_command(FakeCommand {
                exit_code: 1,
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                exit_code: 2,
                stderr: b"unreadable source".to_vec(),
                ..Default::default()
            });
            let missing = collect_declared_artifacts(
                &opened.task,
                &context,
                &services,
                &[ArtifactSpec::exact_file_for_service(
                    "/work/absent".into(),
                    ComposeServiceName::main(),
                )],
                None,
                true,
            )
            .await
            .unwrap();
            assert!(matches!(missing[0].outcome, ArtifactOutcome::Unavailable));
            assert_eq!(missing[0].collection_kind, Some(ArtifactKind::File));
            assert!(!opened.task.has_live_command());
            // A directory probe overrides a misleading source suffix even when
            // the completed copy utility fails under independent verification.
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand { exit_code: 2, ..Default::default() });
            let selected = [ArtifactSpec::collected("/work/directory.txt".into(), None, vec!["cache".into()])];
            let failed = collect_declared_artifacts(&opened.task, &context, &services, &selected, None, false).await.unwrap();
            assert!(matches!(failed[0].outcome, ArtifactOutcome::Unavailable));
            assert_eq!(failed[0].collection_kind, Some(ArtifactKind::Directory));
            let manifest = crate::runs::trial::artifact::manifest::Entry::captured(&failed[0]).unwrap().control_value().unwrap();
            assert_eq!(manifest["type"], "directory");
            assert_eq!(manifest["exclude"], serde_json::json!(["cache"]));
            // A proven stopped probe takes Python's suffix fallback, rather
            // than treating settlement as a successful directory observation.
            fake.push_command(FakeCommand { is_held: true, ..Default::default() });
            fake.push_command(FakeCommand { exit_code: 2, ..Default::default() });
            let selected = [ArtifactSpec::collected("/work/foo.".into(), None, vec!["excluded".into()])];
            let before = fake.commands().len();
            let collect = collect_declared_artifacts(&opened.task, &context, &services, &selected, None, false);
            let stop_probe = async {
                for _ in 0..1000 {
                    if fake.commands().len() > before { break; }
                    tokio::task::yield_now().await;
                }
                assert!(fake.commands().len() > before);
                opened.task.active_session().unwrap().settle(Duration::from_secs(5)).await.unwrap();
            };
            let (failed, ()) = tokio::join!(collect, stop_probe);
            let failed = failed.unwrap();
            assert_eq!(failed[0].collection_kind, Some(ArtifactKind::Directory));
            assert!(matches!(failed[0].outcome, ArtifactOutcome::Unavailable));
            assert!(!opened.task.has_live_command());
            // The actual command-frame receiver and decoder both cross a
            // 64 MiB boundary without an archive/payload-sized fixture Vec.
            let length = 64 * 1024 * 1024 + 1u64;
            let mut raw = tempfile::NamedTempFile::new().unwrap();
            let mut header = tar::Header::new_gnu();
            header.set_size(length);
            header.set_mode(0o600);
            header.set_cksum();
            {
                let mut builder = tar::Builder::new(raw.as_file_mut());
                builder
                    .append_data(
                        &mut header,
                        "large",
                        std::io::Read::take(std::io::repeat(0xab), length),
                    )
                    .unwrap();
                builder.finish().unwrap();
            }
            fake.push_command(FakeCommand {
                exit_code: 1,
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                stdout_file: Some(Rc::new(raw)),
                ..Default::default()
            });
            let large = collect_declared_artifacts(
                &opened.task,
                &context,
                &services,
                &[ArtifactSpec::exact_file_for_service(
                    "/work/large".into(),
                    ComposeServiceName::main(),
                )],
                None,
                false,
            )
            .await
            .unwrap();
            let ArtifactOutcome::Collected { payload } = &large[0].outcome else {
                panic!("large artifact must be disk-backed");
            };
            assert_eq!(payload.len(), 1);
            assert_eq!(payload.path(0).unwrap(), Path::new(""));
            assert_eq!(payload.member(0).unwrap().length, length);
            assert_eq!(payload.reader().unwrap().length().unwrap(), length);
            let mut digest = Sha256::new();
            let block = [0xabu8; 64 * 1024];
            let mut remaining = length;
            while remaining > 0 {
                let count = remaining.min(block.len() as u64) as usize;
                digest.update(&block[..count]);
                remaining -= count as u64;
            }
            assert_eq!(
                payload.member(0).unwrap().sha256,
                <[u8; 32]>::from(digest.finalize())
            );
            assert!(matches!(
                large.clone()[0].outcome,
                ArtifactOutcome::Collected { .. }
            ));
            let mut tree = tempfile::NamedTempFile::new().unwrap();
            {
                let mut builder = tar::Builder::new(tree.as_file_mut());
                for (name, kind, data) in [
                    (".", tar::EntryType::Directory, b"".as_slice()),
                    ("./data", tar::EntryType::Regular, b"data".as_slice()),
                    ("./empty", tar::EntryType::Directory, b"".as_slice()),
                    ("./link", tar::EntryType::Symlink, b"".as_slice()),
                ] {
                    let mut header = tar::Header::new_gnu();
                    header.set_mode(0o755);
                    header.set_entry_type(kind);
                    header.set_size(data.len() as u64);
                    if kind == tar::EntryType::Symlink {
                        header.set_link_name("../escape").unwrap();
                    }
                    header.set_cksum();
                    builder.append_data(&mut header, name, data).unwrap();
                }
                builder.finish().unwrap();
            }
            tree.flush().unwrap();
            let tree = Rc::new(tree);
            for _ in 0..2 {
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    stdout_file: Some(tree.clone()),
                    ..Default::default()
                });
            }
            let declaration = ArtifactSpec::collected_for_service(
                "/work/tree".into(),
                Some("bundle".into()),
                vec!["[[:alpha:]]".into(), "./cache".into()],
                ComposeServiceName::main(),
            );
            let artifacts = collect_declared_artifacts(
                &opened.task,
                &context,
                &services,
                &[
                    declaration.clone(),
                    ArtifactSpec::collected_for_service(
                        "/other".into(),
                        Some("bundle/nested".into()),
                        vec![],
                        ComposeServiceName::main(),
                    ),
                    declaration.clone(),
                ],
                None,
                false,
            )
            .await
            .unwrap();
            assert!(artifacts[0].is_directory());
            assert_eq!(artifacts[0].destination(), "bundle");
            assert_eq!(artifacts[0].declaration, declaration);
            let ArtifactOutcome::Collected { payload } = &artifacts[0].outcome else {
                panic!("tree not collected");
            };
            assert_eq!(
                (0..payload.len())
                    .map(|i| payload.path(i).unwrap())
                    .collect::<Vec<_>>(),
                ["", "data", "empty", "link"].map(std::path::PathBuf::from)
            );
            assert_eq!(payload.member(2).unwrap().kind, MemberKind::Dir);
            assert_eq!(payload.member(3).unwrap().kind, MemberKind::Symlink);
            assert_eq!(payload.link_target(3).unwrap().unwrap(), b"../escape");
            assert!(matches!(artifacts[1].outcome, ArtifactOutcome::Collision));
            assert!(matches!(
                artifacts[2].outcome,
                ArtifactOutcome::Collected { .. }
            ));
            let commands = fake.commands();
            let inputs = fake.command_stdin();
            let ordinal = inputs.iter().position(|input| input.starts_with(b"exec tar cf - '--exclude=[[:alpha:]]'")).unwrap();
            let pack = &commands[ordinal];
            assert_eq!(pack.argv, ["/bin/sh", "-s"]);
            assert_eq!(inputs[ordinal], b"exec tar cf - '--exclude=[[:alpha:]]' '--exclude=./cache' '-C' '/work/tree' '.'\n");
            assert_eq!(
                pack.environment.get("LC_ALL").map(String::as_str),
                Some("C.UTF-8")
            );
            assert_eq!(pack.uid, 0);
            assert_eq!(pack.purpose, CommandPurpose::Harness);
            assert!(!opened.task.has_live_command());
            let cancellation = aiperf_workloads::agent::api::cancel::CancelLatch::new();
            fake.push_command(FakeCommand { is_held: true, ..Default::default() });
            let prior_commands = fake.commands().len();
            let prior_stops = fake.stops();
            let declarations = [ArtifactSpec::exact_file_for_service("/work/cancelled".into(), ComposeServiceName::main())];
            let mut pending = Box::pin(collect_declared_artifacts(&opened.task, &context, &services, &declarations, Some(&cancellation), true));
            assert!(std::future::poll_fn(|cx| std::task::Poll::Ready(pending.as_mut().poll(cx).is_pending())).await);
            while fake.commands().len() == prior_commands { tokio::task::yield_now().await; }
            cancellation.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
            let cancelled = pending.await.unwrap();
            assert!(matches!(cancelled[0].outcome, ArtifactOutcome::Unavailable));
            assert_eq!(fake.stops(), prior_stops + 1);
            assert!(!opened.task.has_live_command());
            assert_eq!(fake.commands().len(), prior_commands + 1, "cancellation must not launch tar after the kind probe");
            opened.guard.close().await.unwrap();
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_agent_cleanup_retries_before_fresh_verification() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript {
                faults: vec![FakeFault {
                    task: "networks".into(),
                    op: FakeOperation::Delete,
                    times: 1,
                }],
                ..Default::default()
            });
            let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let services = worker.services(&clock);
            let frozen = run_agent_stage(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _terminal, _runtime, _state| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        assert_eq!(
                            write_answer(dispatcher, 1_000_000_000).await,
                            ToolTermination::Exited { code: 0 }
                        );
                        outcome()
                    }))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await;
            let AgentStage::Frozen(frozen) = frozen else {
                panic!("no frozen patch")
            };
            let record = run_verify_stage(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                None,
                *frozen,
                async |_| Ok(()),
            )
            .await;
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            assert!(record.teardown_errors.is_empty());
            assert_eq!(worker.leaked_environments(), 0);
            assert!(clock.now_ns() >= 100_000_000);
            let log = state.log();
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count(),
                2
            );
            assert!(log.iter().any(|entry| entry.starts_with("verify:")));
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn refused_agent_cleanup_fences_fresh_verification_until_exact_recovery() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript {
                faults: vec![FakeFault {
                    task: "networks".into(),
                    op: FakeOperation::DeleteRefused,
                    times: 1,
                }],
                ..Default::default()
            });
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let services = worker.services(&clock);
            let stage = run_agent_stage(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _terminal, _runtime, _state| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        assert_eq!(
                            write_answer(dispatcher, 1_000_000_000).await,
                            ToolTermination::Exited { code: 0 }
                        );
                        outcome()
                    }))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await;
            let AgentStage::Frozen(frozen) = stage else {
                panic!("no frozen patch")
            };
            let identity = frozen.identity.clone();
            let patch = frozen.record().patch.clone();
            let record = run_verify_stage(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                None,
                *frozen,
                async |_| panic!("uncertain close cannot publish original closure"),
            )
            .await;
            assert!(matches!(
                record.verification,
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Teardown,
                    ..
                })
            ));
            assert_eq!(record.reward(), None);
            assert_eq!(record.teardown_errors.len(), 1);
            assert_eq!(worker.leaked_environments(), 1);
            assert_eq!(state.live_containers(), 1);
            let log = state.log();
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count(),
                1
            );
            assert!(!log.iter().any(|entry| entry.starts_with("verify:")));
            // Restored cleanup authority still requires explicit exact-generation
            // recovery; the failed foreground close never starts a verifier itself.
            assert!(
                state
                    .task_mechanism("recovery", clock.clone())
                    .delete(&identity)
                    .await
                    .unwrap()
                    .is_absent
            );
            let recovered = run_verify_only(
                &task,
                &services,
                record.image_id.as_deref().unwrap(),
                PhaseNetwork::NoNetwork,
                None,
                VerifyOnlyInputs {
                    fresh_replay: None,
                    custody_root: None,
                    patch,
                    artifacts: Vec::new(),
                    expected_verifier_image_id: None,
                },
            )
            .await;
            assert_eq!(recovered.reward(), Some(1.0));
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn oracle_staging_and_verify_only_retry_share_the_runtime() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(true);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let OracleRun::Ran { record, solve } =
                run_oracle_attempt(&task, plan(VerifyMode::Fresh), &svc, None, None).await
            else {
                panic!("oracle omitted")
            };
            assert_eq!(solve, Some(ToolTermination::Exited { code: 0 }));
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            let agent_count = state
                .log()
                .iter()
                .filter(|s| s.starts_with("agent:"))
                .count();
            let retried = run_verify_only(
                &task,
                &svc,
                record.image_id.as_deref().unwrap(),
                PhaseNetwork::NoNetwork,
                None,
                VerifyOnlyInputs {
                    fresh_replay: None,
                    custody_root: None,
                    patch: record.patch,
                    artifacts: Vec::new(),
                    expected_verifier_image_id: None,
                },
            )
            .await;
            assert_eq!(retried.reward(), Some(1.0), "{:?}", retried.verification);
            assert_eq!(
                agent_count,
                state
                    .log()
                    .iter()
                    .filter(|s| s.starts_with("agent:"))
                    .count()
            );
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn deferred_workdir_attempt_and_verify_only_retry_observe_the_image_default() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(true);
            task.manifest.workdir = String::new();
            task.image_workdir_pending = true;
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let OracleRun::Ran { record, solve } =
                run_oracle_attempt(&task, plan(VerifyMode::Fresh), &svc, None, None).await
            else {
                panic!("oracle omitted")
            };
            assert_eq!(solve, Some(ToolTermination::Exited { code: 0 }));
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            // Every environment open inspected the provisioned image for the
            // deferred workdir; nothing resolved it before the trial.
            assert!(
                state
                    .log()
                    .iter()
                    .any(|entry| entry.starts_with("image_workdir:")),
                "{:?}",
                state.log()
            );
            let retried = run_verify_only(
                &task,
                &svc,
                record.image_id.as_deref().unwrap(),
                PhaseNetwork::NoNetwork,
                None,
                VerifyOnlyInputs {
                    fresh_replay: None,
                    custody_root: None,
                    patch: record.patch,
                    artifacts: Vec::new(),
                    expected_verifier_image_id: None,
                },
            )
            .await;
            assert_eq!(retried.reward(), Some(1.0), "{:?}", retried.verification);
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn freeze_and_verifier_faults_never_synthesize_rewards() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (op, stage) in [
                (FakeOperation::Freeze, TrialStage::Freeze),
                (FakeOperation::Verifier, TrialStage::Verify),
            ] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript {
                    faults: vec![FakeFault {
                        task: "networks".into(),
                        op,
                        times: 1,
                    }],
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let record = run_trial(
                    &task,
                    plan(VerifyMode::Fresh),
                    &worker.services(&clock),
                    async |_, _, _, _, _terminal, _runtime| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new(outcome()))
                    },
                )
                .await;
                assert_eq!(record.reward(), None);
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure { stage: actual, .. }) if actual == stage
                ));
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_preserves_actual_agent_outcome_and_denies_freeze() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let cancellation = CancelLatch::new();
            let result = run_agent_stage(
                &task,
                plan(VerifyMode::Fresh),
                &worker.services(&clock),
                None,
                Some(&cancellation),
                None,
                &mut (),
                async |_, _, _, _, _terminal, _runtime, _state| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        cancellation.fire(CancelSource::Operator);
                        outcome()
                    }))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await;
            let AgentStage::Terminal(record) = result else {
                panic!("cancelled trial froze")
            };
            assert_eq!(record.agent.unwrap().stop, AgentStopReason::Submitted);
            assert_eq!(record.verification, VerifyRecord::NotRun {});
            assert!(
                state
                    .log()
                    .iter()
                    .all(|s| !s.starts_with("freeze:") && !s.starts_with("verify:"))
            );
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_live_command_is_settled_before_freeze_without_a_second_lifecycle() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript {
                blocked_tasks: vec!["networks".into()],
                ..Default::default()
            });
            let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let record = run_trial(
                &task,
                plan(VerifyMode::InPlace),
                &worker.services(&clock),
                async |dispatcher, _, _, _, _terminal, _runtime| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        assert!(matches!(
                            write_answer(dispatcher, 1_000_000).await,
                            ToolTermination::Running { .. }
                        ));
                        outcome()
                    }))
                },
            )
            .await;
            assert_eq!(record.reward(), Some(0.0), "{:?}", record.verification);
            assert!(record.patch.is_none());
            assert!(!state.log().iter().any(|entry| entry.starts_with("freeze:")));
            assert!(clock.now_ns() >= 1_000_000);
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn registry_provision_is_independent_of_the_docker_image_service() {
    use crate::model::wire::image::ImagePlatform;
    use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
    use crate::model::wire::image::RegistryImageIdentity;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(false);
            let config_json = r#"{"os":"linux","architecture":"amd64","config":{}}"#.to_owned();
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
            let reference = identity.image_reference();
            task.image =
                TaskImage::Registry(crate::execution::task::image::PreparedRegistryImage {
                    identity,
                    manifest_json,
                    config_json,
                    entry_sha256: "a".repeat(64),
                    uv_is_proven: false,
                });
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let mut svc = worker.services(&clock);
            svc.image_runtime = None;
            assert_eq!(
                provision_task_image(&task, &svc).await.unwrap().image_id,
                reference
            );
            assert!(state.log().is_empty());
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn openlab_pin_refuses_a_stale_prepared_image_at_provision() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(false);
            task.set_openlab_image_pin(format!(
                "registry.example/openlab@sha256:{}",
                "a".repeat(64)
            ));
            let stale = format!("sha256:{}", "b".repeat(64));
            task.image = TaskImage::Prepared(crate::execution::task::image::PreparedImage {
                image_id: stale.clone(),
                entry_sha256: "c".repeat(64),
                uv_is_proven: false,
                emulation: None,
            });
            let state = FakeContainerState::new(FakeScript::default());
            state.seed_resident_image(&stale, 1024);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let error = provision_task_image(&task, &worker.services(&clock))
                .await
                .unwrap_err();
            assert!(error.to_string().contains("unproven Docker ledger image"));
            assert_eq!(state.live_containers(), 0);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lazy_build_on_an_arm64_daemon_builds_the_amd64_pin_and_records_emulation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(false);
            task.manifest.dataset_name = "swebench-verified".into();
            let state = FakeContainerState::new(FakeScript::default());
            state.set_image_platform("linux", "arm64");
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let provisioned = provision_task_image(&task, &svc).await.unwrap();
            // The fake reports every built image as linux/amd64 and the
            // identity binding refuses any other requested platform, so the
            // successful build is provably the explicit `--platform
            // linux/amd64` build, never a silent native arm64 one; the
            // trial's evidence carries the emulation label the eager pool
            // would record in its ledger.
            assert_eq!(
                provisioned.emulation,
                Some(crate::execution::task::image::ImageEmulation::Amd64OnArm64)
            );
            assert!(
                state
                    .log()
                    .iter()
                    .any(|entry| entry == "image_build:networks"),
                "{:?}",
                state.log()
            );
            // The observation survives past the provisioning return value: the
            // trial's durable record carries it, and the persisted trial
            // fields disclose it under the plan dataset's field name.
            let record = run_trial(
                &task,
                plan(VerifyMode::InPlace),
                &worker.services(&clock),
                async |dispatcher, _, _, _, _terminal, _runtime| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        write_answer(dispatcher, 1_000_000_000).await;
                        outcome()
                    }))
                },
            )
            .await;
            assert!(record.agent.is_some(), "{:?}", record.verification);
            assert_eq!(
                record.image_emulation,
                Some(crate::execution::task::image::ImageEmulation::Amd64OnArm64)
            );
            let sandbox = SandboxConfig {
                extra_docker_compose: Vec::new(),
                force_build: false,
                verify: VerifyMode::InPlace,
                verifier_egress: VerifierEgress::None,
                image_ledger: None,
                image: None,
                workdir: None,
                backend: Default::default(),
                kubernetes: None,
                source_cache: None,
                offline_images: None,
            };
            let fields =
                harbor_trial_fields(&sandbox, plan(VerifyMode::InPlace).networks, &record, 0)
                    .unwrap();
            assert_eq!(fields["sandbox"]["emulation"], "amd64_on_arm64");
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lazy_build_of_an_unpinned_task_on_an_arm64_daemon_stays_native() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            state.set_image_platform("linux", "arm64");
            // The fake's built images inspect as linux/amd64 by default; model
            // a native arm64 build product so the identity binding admits the
            // un-pinned (native) build request.
            let bytes = br#"{"task":"networks","files":{}}"#;
            let built = format!("sha256:{:x}", Sha256::digest(bytes));
            state.seed_resident_image_on(&built, 1024, "linux", "arm64");
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let provisioned = provision_task_image(&task, &svc).await.unwrap();
            assert_eq!(provisioned.image_id, built);
            assert_eq!(provisioned.emulation, None);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lazy_build_on_an_unsupported_daemon_refuses_an_amd64_pinned_task_before_any_build() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut task = task(false);
            task.manifest.dataset_name = "swebench-verified".into();
            let state = FakeContainerState::new(FakeScript::default());
            state.set_image_platform("linux", "s390x");
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            // The same refusal the eager pool's E-ARCH admission raises.
            let error = provision_task_image(&task, &svc).await.unwrap_err();
            assert!(error.to_string().contains("E-ARCH"), "{error}");
            assert!(error.to_string().contains("no silent emulation"), "{error}");
            assert!(
                !state
                    .log()
                    .iter()
                    .any(|entry| entry.starts_with("image_build:")),
                "{:?}",
                state.log()
            );
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn deferred_workdir_is_observed_from_the_provisioned_image_at_provision() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            std::fs::create_dir(root.path().join("environment")).unwrap();
            std::fs::create_dir(root.path().join("tests")).unwrap();
            // The image configures its own WORKDIR, distinct from any authored
            // value, so the observed directory is provably the image's.
            std::fs::write(
                root.path().join("environment/fake-image.json"),
                br#"{"task":"networks","files":{},"workdir":"/image/dir"}"#,
            )
            .unwrap();
            std::fs::write(
                root.path().join("tests/fake-expect.json"),
                br#"{"answer.txt":"42"}"#,
            )
            .unwrap();
            std::fs::write(root.path().join("tests/test.sh"), b"#!/bin/sh\n").unwrap();
            let mut manifest =
                super::tests::manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork);
            manifest.agent_timeout = Some(Duration::from_secs(600));
            manifest.workdir = String::new();
            let mut task = BoundHarborTask::synthetic(manifest, "write the answer", root);
            task.image_workdir_pending = true;
            assert!(task.has_deferred_image_workdir());
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let opened = provision_stage(
                &task,
                plan(VerifyMode::Fresh),
                StepVerificationSelection::Enabled,
                &svc,
                None,
                ProvisionPurpose::Agent,
                None,
            )
            .await
            .unwrap_or_else(|record| panic!("deferred-workdir provisioning failed: {record:?}"));
            // The environment opened with the image's observed WORKDIR; the
            // shared task kept the deferred state unbound.
            assert_eq!(opened.contexts.harness.cwd, "/image/dir");
            assert!(task.manifest.workdir.is_empty());
            assert!(task.image_workdir_pending);
            // The observation inspected the exact image this trial built —
            // nothing was built or inspected before provision.
            let log = state.log();
            let built = log
                .iter()
                .position(|entry| entry.starts_with("image_build:"))
                .expect("the trial built the task image");
            let inspected = log
                .iter()
                .position(|entry| entry.starts_with("image_workdir:"))
                .expect("the provisioned image was inspected for its workdir");
            assert!(built < inspected, "{log:?}");
            opened.close().await;
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn ready_v2_native_discovery_deadline_is_retained_without_restart() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let allowance_clock: Rc<dyn Clock> = sim.clone();
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let budgets = crate::model::wire::budget::ResolvedBudgets {
                policy: crate::model::wire::budget::BudgetPolicy::ReadyV2,
                admission_wait_seconds: Some(600.0),
                agent_provision_seconds: Some(600.0),
                verifier_provision_seconds: Some(600.0),
                sources: [crate::model::wire::budget::BudgetSource::HarborDefault; 3],
            };
            let mut svc = worker.services(&clock);
            svc.allowance_clock = &allowance_clock;
            svc.budgets = Some(&budgets);
            let mut opened = provision_stage(
                &task,
                plan(VerifyMode::Fresh),
                StepVerificationSelection::Enabled,
                &svc,
                None,
                ProvisionPurpose::Agent,
                None,
            )
            .await
            .unwrap_or_else(|_| panic!("fixture provisioning failed"));
            opened.start_agent_allowance(&svc);
            let started = opened
                .budget
                .as_ref()
                .unwrap()
                .clock_deadline()
                .started_ns();
            sim.advance_to(1_000_000_000);
            assert!(opened.activate(&svc).unwrap());
            assert_eq!(
                opened
                    .budget
                    .as_ref()
                    .unwrap()
                    .clock_deadline()
                    .started_ns(),
                started
            );
            assert_eq!(
                opened.budget.as_ref().unwrap().remaining().unwrap(),
                Duration::from_secs(599)
            );
            opened.close().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn current_v1_charges_open_but_ready_v2_starts_at_handoff() {
    struct CreateClock {
        timers: Rc<dyn Clock>,
        state: std::sync::Arc<FakeContainerState>,
    }
    impl Clock for CreateClock {
        fn now_ns(&self) -> i64 {
            self.state.setup_elapsed_ns()
        }
        fn sleep(
            self: Rc<Self>,
            ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            self.timers.clone().sleep(ns)
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            for ready in [false, true] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                state.advance_create_by(Duration::from_secs(10));
                let clock: Rc<dyn Clock> = Rc::new(CreateClock {
                    timers: Rc::new(SimClock::new()),
                    state: state.clone(),
                });
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut svc = worker.services(&clock);
                let budgets = crate::model::wire::budget::ResolvedBudgets {
                    policy: crate::model::wire::budget::BudgetPolicy::ReadyV2,
                    admission_wait_seconds: Some(600.0),
                    agent_provision_seconds: Some(600.0),
                    verifier_provision_seconds: Some(600.0),
                    sources: [crate::model::wire::budget::BudgetSource::HarborDefault; 3],
                };
                if ready {
                    svc.budgets = Some(&budgets);
                }
                let result = run_agent_stage(
                    &task,
                    plan(VerifyMode::Fresh),
                    &svc,
                    None,
                    None,
                    None,
                    &mut (),
                    async |_, wall, native_deadline, _, _terminal, _runtime, _state| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            let native_deadline = native_deadline.unwrap();
                            assert!(Rc::ptr_eq(native_deadline.clock(), svc.allowance_clock));
                            assert_eq!(
                                native_deadline.started_ns(),
                                if ready { 10_000_000_000 } else { 0 }
                            );
                            assert_eq!(native_deadline.timeout_ns(), 598_000_000_000);
                            assert_eq!(
                                Duration::from_nanos(wall.unwrap()) + WALL_STOP_GUARD,
                                Duration::from_secs(if ready { 600 } else { 590 })
                            );
                            let mut stop = outcome();
                            stop.stop = AgentStopReason::SandboxLost;
                            stop
                        }))
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await;
                assert!(matches!(result, AgentStage::Terminal(_)));
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restored_reward_files_cannot_substitute_for_verifier_output() {
    tokio::task::LocalSet::new().run_until(async {
        use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
        for (no_reward, selected_step) in [(true, false), (false, false), (true, true), (false, true)] {
            let root = tempfile::tempdir().unwrap();
            for directory in ["environment", "tests"] { std::fs::create_dir(root.path().join(directory)).unwrap(); }
            std::fs::write(root.path().join("task.toml"), "artifacts = ['/logs/verifier/reward.json']\n[environment]\nworkdir = '/work'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\n").unwrap();
            std::fs::write(root.path().join("instruction.md"), "write answer").unwrap();
            std::fs::write(root.path().join("environment/Dockerfile"), "FROM fixture").unwrap();
            std::fs::write(root.path().join("environment/fake-image.json"), br#"{"task":"agent","files":{"/logs/verifier/reward.json":"{\"reward\":0.75}"}}"#).unwrap();
            std::fs::write(root.path().join("tests/test.sh"), "bundled tests").unwrap();
            std::fs::write(root.path().join("tests/fake-image.json"), serde_json::to_vec(&serde_json::json!({"task":"grader","files":{
                "/tests/test.sh":"bundled verifier",
                "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/tests/test.sh":"bundled verifier", "/tests/loose-only":null})).unwrap()
            }})).unwrap()).unwrap();
            if selected_step {
                let manifest = std::fs::read_to_string(root.path().join("task.toml")).unwrap();
                std::fs::write(root.path().join("task.toml"), format!("{manifest}\n[[steps]]\nname = 'selected'\n")).unwrap();
                std::fs::create_dir_all(root.path().join("steps/selected/tests")).unwrap();
                std::fs::write(root.path().join("steps/selected/instruction.md"), "selected bundled fixture").unwrap();
                std::fs::write(root.path().join("steps/selected/tests/test.sh"), "loose step poison").unwrap();
                std::fs::write(root.path().join("steps/selected/tests/loose-only"), "must not reach bundled image").unwrap();
                std::fs::write(root.path().join("tests/loose-only"), "root poison").unwrap();
            }
            let imported = HarborImporter::new(&NativeSourceAcquirer).import(&HarborSource::local(root.path().to_string_lossy()).unwrap()).unwrap();
            let mut bound = if selected_step {
                let identity = crate::execution::task::source_identity::TaskSourceIdentity::from_package(&imported, "reward-artifact");
                crate::execution::task::harbor::OriginalHarborTask::materialize(imported.clone()).unwrap().bind_step(identity, 0, None).unwrap()
            } else {
                BoundHarborTask::bind_package(&imported, "reward-artifact", None).unwrap()
            };
            let script = FakeScript { faults: if no_reward { vec![FakeFault { task: "grader".into(), op: FakeOperation::VerifierNoReward, times: 1 }] } else { vec![] }, ..FakeScript::default() };
            let state = FakeContainerState::new(script);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let runtime = svc.image_runtime.as_deref().unwrap();
            crate::execution::task_image::build_bound_task_image(runtime, &root.path().join("tests"), "grader:fixture", "none", &bound.manifest.source_digest, None).unwrap();
            crate::execution::task::image::workdir::resolve(&mut bound, Some(runtime)).unwrap();
            let stage = run_agent_stage(
                &bound,
                plan(VerifyMode::Authored),
                &svc, None,
                None,
                None,
                &mut (),
                async |_, _, _, _, _terminal, _runtime, _state| crate::runs::trial::AgentPhaseOutcome::Session(Box::new(outcome())),
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            ).await;
            let AgentStage::Frozen(frozen) = stage else { panic!("agent did not seal") };
            assert!(frozen.record().artifacts.iter().any(|artifact| artifact.declaration.source() == "/logs/verifier/reward.json" && matches!(artifact.outcome, ArtifactOutcome::Collected { .. })));
            let record = run_verify_stage(&bound, plan(VerifyMode::Authored), &svc, None, *frozen, async |_| Ok(())).await;
            assert_eq!(record.reward(), if no_reward { None } else { Some(1.0) }, "{:?}", record.verification);
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        }
    }).await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn separate_prebuilt_verifier_uses_bundled_tests_artifacts_and_retained_retry_identity() {
    tokio::task::LocalSet::new().run_until(async {
        use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
        let root = tempfile::tempdir().unwrap();
        for directory in ["environment", "tests", "solution"] { std::fs::create_dir(root.path().join(directory)).unwrap(); }
        std::fs::write(root.path().join("task.toml"), "artifacts = [{source = '/testbed/answer.txt', destination = 'shared/sub/f'}, {source = '/testbed/parent-output', destination = 'shared'}, {source = '/testbed/missing.txt', destination = 'empty/sub/f'}, {source = '/testbed/empty-output', destination = 'empty'}, {source = '/testbed/many', destination = 'many'}, {source = '/tests/agent-output'}, {source = '/logs/verifier/agent-output'}]\n[environment]\nworkdir = '/testbed'\n[verifier]\nuser = 'grader-only'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/grade'\ncpus = 0.5\nmemory_mb = 768\n").unwrap();
        std::fs::write(root.path().join("instruction.md"), "write answer").unwrap();
        std::fs::write(root.path().join("environment/Dockerfile"), "FROM fixture").unwrap();
        let member_count = 350;
        let link_count = 4200;
        let directory_count = 12;
        let shared_prefix = vec!["x".repeat(250); directory_count].join("/");
        let many: BTreeMap<String, String> = (0..member_count).map(|index| {
            // Shared long directory names cross the same one-MiB inventory
            // boundary without fsyncing thousands of distinct tiny files on
            // every fresh verification and retained retry. Components stay
            // within 255 bytes; anchored materialization traverses them via
            // directory descriptors rather than opening the complete path.
            (format!("/testbed/many/{shared_prefix}/{index:04}-{}", "x".repeat(250)), index.to_string())
        }).collect();
        let mut agent_files = many.clone();
        agent_files.insert("/tests/agent-output".into(), "preserved tests artifact".into());
        agent_files.insert("/logs/verifier/agent-output".into(), "preserved reward-dir artifact".into());
        let agent_image = serde_json::json!({"task":"networks", "files": agent_files});
        std::fs::write(root.path().join("environment/fake-image.json"), serde_json::to_vec(&agent_image).unwrap()).unwrap();
        std::fs::write(root.path().join("solution/solve.sh"), "write /testbed/answer.txt 42\n").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "must not replace bundled verifier").unwrap();
        std::fs::write(root.path().join("tests/fake-expect.json"), br#"{"answer.txt":"wrong-host-tests"}"#).unwrap();
        let mut image = serde_json::json!({"task":"grader","workdir":"/grade","files":{
            "/testbed/empty-output/sub/stale.txt":"must be removed by the empty-tree upload",
            "/tests/test.sh":"bundled verifier", "/tests/fake-expect.json":"{\"/testbed/answer.txt\":\"42\",\"/testbed/parent-output/sub/f\":\"42\",\"/testbed/empty-output/sub/stale.txt\":null}"}});
        let mut expected: BTreeMap<String, Option<String>> = serde_json::from_str(image["files"]["/tests/fake-expect.json"].as_str().unwrap()).unwrap();
        expected.extend(many.into_iter().map(|(path, value)| (path, Some(value))));
        expected.insert("/tests/agent-output".into(), Some("preserved tests artifact".into()));
        expected.insert("/logs/verifier/agent-output".into(), Some("preserved reward-dir artifact".into()));
        image["files"]["/tests/fake-expect.json"] = serde_json::to_string(&expected).unwrap().into();
        std::fs::write(root.path().join("tests/fake-image.json"), serde_json::to_vec(&image).unwrap()).unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer).import(&HarborSource::local(root.path().to_string_lossy()).unwrap()).unwrap();
        let mut bound = BoundHarborTask::bind_package(&imported, "networks", None).unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        // Distinct symlinks keep the complete capture/replay path above
        // MAX_ITEMS without fsyncing another 4200 regular-file payloads.
        // The raw tar path is uncapped today; this guards against a future
        // aggregate count cap, not an existing bounded TransferMember codec.
        // The grader starts with no links and requires every restored target.
        state.set_artifact_link_fixture("networks", "grader", (0..link_count).map(|index| {
            (format!("/testbed/many/link-{index:04}"), b".".to_vec())
        }).collect());
        let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
        let worker = HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
        let svc = worker.services(&clock);
        let runtime = svc.image_runtime.as_deref().unwrap();
        crate::execution::task_image::build_bound_task_image(runtime, &root.path().join("tests"), "grader:fixture", "none", &bound.manifest.source_digest, None).unwrap();
        crate::execution::task::image::workdir::resolve(&mut bound, Some(runtime)).unwrap();
        let stage = run_agent_stage(
            &bound,
            plan(VerifyMode::Fresh),
            &svc, None,
            None,
            None,
            &mut (),
            async |dispatcher, _, _, _, _terminal, _runtime, _state| crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
            let call = ToolCall { call_id: aiperf_core::model::exchange::wire::ToolCallId::new("write-artifact").unwrap(), name: "bash".into(), args: bytes::Bytes::from_static(br#"{"command":"write /testbed/answer.txt 42"}"#) };
            let stop = CancelLatch::new();
            dispatcher.dispatch(&call, &ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL, stop: &stop, timeout_ns: Some(1_000_000_000), planned_seq: None }).await;
            clock.clone().sleep(5_000_000).await;
            outcome()
        })),
            async |_, _| Ok(()),
            StepVerificationSelection::Enabled,
        ).await;
        let AgentStage::Frozen(frozen) = stage else { panic!("separate task did not seal") };
        assert!(clock.now_ns() >= 5_000_000, "scripted sleep must advance virtual time");
        assert!(frozen.record().verifier_image_id.is_none());
        assert!(frozen.record().patch.is_none());
        assert!(frozen.record().base_commit.is_none());
        assert!(frozen.record().base_tree.is_none());
        assert_eq!(frozen.record().verification_authority, Some(crate::model::core::verification::VerificationAuthority::DeclaredArtifacts));
        assert_eq!(frozen.record().selected_verifier_image_id, bound.verifier_image_reference());
        assert!(frozen.record().artifacts.iter().any(|artifact| artifact.declaration.source() == "/testbed/answer.txt" && matches!(artifact.outcome, ArtifactOutcome::Collected { .. })));
        assert!(frozen.record().artifacts.iter().any(|artifact| artifact.declaration.source() == "/testbed/parent-output" && artifact.declaration.service() == "main" && matches!(artifact.outcome, ArtifactOutcome::Collision)));
        assert!(frozen.record().artifacts.iter().any(|artifact| artifact.declaration.source() == "/testbed/missing.txt" && matches!(artifact.outcome, ArtifactOutcome::Unavailable) && artifact.collection_kind == Some(ArtifactKind::File)));
        assert!(frozen.record().artifacts.iter().any(|artifact| artifact.declaration.source() == "/testbed/empty-output" && matches!(artifact.outcome, ArtifactOutcome::Collision)));
        let many_bundle = frozen.record().artifacts.iter().find(|artifact| artifact.declaration.source() == "/testbed/many").unwrap();
        let ArtifactOutcome::Collected { payload } = &many_bundle.outcome else { panic!("large artifact was not collected") };
        assert_eq!(payload.len(), member_count + link_count + directory_count + 1);
        assert!(payload.len() > crate::model::wire::task::protocol::MAX_ITEMS);
        assert_eq!((0..payload.len()).filter(|&index| {
            payload.member(index).unwrap().kind == crate::model::wire::task::protocol::MemberKind::Symlink
        }).count(), link_count);
        let inventory_bytes: usize = (0..payload.len())
            .map(|index| payload.raw_path(index).unwrap().len())
            .sum();
        assert!(inventory_bytes > 1024 * 1024, "the member inventory is not envelope-capped");
        let record = run_verify_stage(&bound, plan(VerifyMode::Fresh), &svc, None, *frozen, async |_| Ok(())).await;
        assert_eq!(record.selected_verifier_image_id, record.verifier_image_id);
        let OracleRun::Ran { record: oracle, .. } = run_oracle_attempt(&bound, plan(VerifyMode::Fresh), &svc, None, None).await else { panic!("missing oracle") };
        assert_eq!(oracle.reward(), Some(1.0), "{:?}", oracle.verification);
        assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
        assert_ne!(record.image_id, record.verifier_image_id);
        assert!(matches!(record.verification, VerifyRecord::Verified { apply: PatchApply::Artifacts, .. }));
        let rerun = run_verify_only(&bound, &svc, record.image_id.as_deref().unwrap(), PhaseNetwork::NoNetwork, None, VerifyOnlyInputs { fresh_replay: None, custody_root: None, patch: record.patch.clone(), artifacts: record.artifacts.clone(), expected_verifier_image_id: record.verifier_image_id.clone() }).await;
        assert_eq!(rerun.reward(), Some(1.0), "{:?}", rerun.verification);
        let mut opaque_artifacts = record.artifacts.clone();
        opaque_artifacts.iter_mut().find(|artifact| artifact.declaration.source() == "/testbed/missing.txt").unwrap().collection_kind = None;
        let opaque = run_verify_only(&bound, &svc, record.image_id.as_deref().unwrap(), PhaseNetwork::NoNetwork, None, VerifyOnlyInputs { fresh_replay: None, custody_root: None, patch: record.patch.clone(), artifacts: opaque_artifacts, expected_verifier_image_id: record.verifier_image_id.clone() }).await;
        assert_eq!(opaque.reward(), None, "unknown collection kind must stop exact final-view replay: {:?}", opaque.verification);
        assert!(matches!(opaque.verification, VerifyRecord::Failed(_)));
        assert!(opaque.artifact_transfer.iter().any(|issue| matches!(issue, ArtifactTransferIssue::Unavailable { cause: ArtifactTransferCause::CollectionKindProvenanceUnavailable, .. })));
        let refused = run_verify_only(&bound, &svc, record.image_id.as_deref().unwrap(), PhaseNetwork::NoNetwork, None, VerifyOnlyInputs { fresh_replay: None, custody_root: None, patch: record.patch.clone(), artifacts: record.artifacts.clone(), expected_verifier_image_id: Some("different-original-grader".into()) }).await;
        assert!(matches!(refused.verification, VerifyRecord::Failed(_)));
        worker.close().await;
        assert_eq!(state.live_containers(), 0);
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn prebuilt_environment_assets_are_staged_at_workdir_before_baseline_and_fresh_verify() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
            let root = tempfile::tempdir().unwrap();
            for directory in ["environment", "tests", "solution", "image-context"] {
                std::fs::create_dir(root.path().join(directory)).unwrap();
            }
            std::fs::write(
                root.path().join("task.toml"),
                "[environment]\ndocker_image = 'agent:assets'\nworkdir = '/testbed'\n",
            )
            .unwrap();
            std::fs::write(root.path().join("instruction.md"), "write answer").unwrap();
            std::fs::write(root.path().join("environment/seed.txt"), "immutable input").unwrap();
            std::fs::write(root.path().join("tests/test.sh"), "exit 0").unwrap();
            std::fs::write(
                root.path().join("tests/fake-expect.json"),
                br#"{"/testbed/seed.txt":"immutable input","answer.txt":"42"}"#,
            )
            .unwrap();
            std::fs::write(
                root.path().join("solution/solve.sh"),
                "write answer.txt 42\n",
            )
            .unwrap();
            std::fs::write(
                root.path().join("image-context/fake-image.json"),
                br#"{"task":"assets","files":{},"workdir":"/testbed"}"#,
            )
            .unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
                .unwrap();
            let mut bound = BoundHarborTask::bind_package(&imported, "assets", None).unwrap();
            assert!(bound.inputs.environment_context().is_none());
            assert!(bound.inputs.environment_upload().is_some());
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let runtime = svc.image_runtime.as_deref().unwrap();
            crate::execution::task_image::build_bound_task_image(
                runtime,
                &root.path().join("image-context"),
                "agent:assets",
                "none",
                &bound.manifest.source_digest,
                None,
            )
            .unwrap();
            crate::execution::task::image::workdir::resolve(&mut bound, Some(runtime)).unwrap();
            let OracleRun::Ran { record, .. } =
                run_oracle_attempt(&bound, plan(VerifyMode::Fresh), &svc, None, None).await
            else {
                panic!("missing oracle")
            };
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            let patch = record.patch.as_ref().unwrap();
            let patch_bytes = &patch.bytes;
            assert!(
                !String::from_utf8_lossy(patch_bytes).contains("seed.txt"),
                "asset must be in baseline, not agent patch"
            );
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_request_binds_actual_readiness_without_starting_a_helper() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (mode, case) in [
                (VerifyMode::Fresh, 0),
                (VerifyMode::Authored, 0),
                (VerifyMode::Fresh, 1),
                (VerifyMode::Authored, 1),
                (VerifyMode::Fresh, 2),
                (VerifyMode::Authored, 2),
                (VerifyMode::Fresh, 3),
                (VerifyMode::Authored, 3),
            ] {
                use crate::execution::contracts::external_driver::test_support::{
                    TERMINAL_TASK, terminal_fixture,
                };
                use crate::execution::contracts::external_driver::{
                    NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
                };
                use crate::execution::task_runtime::test_support::FakeMechanism;
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"fallback-refusal");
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
                let config_json = r#"{"os":"linux","architecture":"amd64","config":{}}"#.to_owned();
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
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut services = worker.services(&clock);
                services.factory = &factory;
                services.image_runtime = None;
                let provider = ProviderEnvironmentOverride {
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::from([(
                        "TASK_PRIVATE".into(),
                        aiperf_workloads::agent::api::environment::SecretValue::new(
                            "private-canary",
                        ),
                    )]),
                    control_secrets: Vec::new(),
                };
                services.provider_environment_override = (case == 3).then_some(&provider);
                let request = ExternalDriverRequest::new(prepared, trial).unwrap();
                let called = std::cell::Cell::new(false);
                let ready_identity = std::cell::RefCell::new(None);
                let mut terminal_plan = plan(mode);
                terminal_plan.networks.agent = PhaseNetwork::Public;
                if case == 2 {
                    terminal_plan.agent_budget = Some(Duration::ZERO);
                }
                let AgentStage::Terminal(record) = run_agent_stage(
                    &task,
                    terminal_plan,
                    &services,
                    None,
                    None,
                    Some(request),
                    &mut (),
                    async |_, _, _, _, terminal, _runtime, _state| {
                        called.set(true);
                        let terminal =
                            terminal.expect("actual terminal request must retain its opener");
                        assert!(terminal.deadline().remaining().is_ok());
                        assert_eq!(terminal.identity().image, reference);
                        *ready_identity.borrow_mut() = Some(terminal.identity().clone());
                        assert!(
                            !mechanism
                                .commands()
                                .iter()
                                .any(|command| command.argv == ["/tools/driver.sh"])
                        );
                        if case == 1 {
                            AgentPhaseOutcome::Session(Box::new(outcome()))
                        } else {
                            AgentPhaseOutcome::RuntimeFailure(TaskRuntimeError::Deadline)
                        }
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await
                else {
                    panic!("unproven terminal callback failure froze the workspace")
                };
                assert!(
                    called.get() == (case != 2),
                    "provision failed before the explicit callback: {:?}",
                    record.verification
                );
                assert!(
                    record.agent.is_none(),
                    "no native outcome or zero metrics may be fabricated"
                );
                assert!(record.patch.is_none());
                assert!(record.reward().is_none());
                if case == 2 {
                    assert!(matches!(record.verification, VerifyRecord::NotRun {}));
                    assert!(
                        record.agent_failure.is_none(),
                        "terminal-v1 zero keeps its distinct contract"
                    );
                } else {
                    assert!(matches!(
                        record.verification,
                        VerifyRecord::Failed(StageFailure {
                            stage: TrialStage::Agent,
                            ..
                        })
                    ));
                }
                assert_eq!(mechanism.creates(), 1);
                assert_eq!(mechanism.deletes(), 1);
                if case != 2 {
                    assert_eq!(
                        mechanism.deleted_targets(),
                        vec![ready_identity.into_inner().unwrap()]
                    );
                } else {
                    assert_eq!(mechanism.deleted_targets().len(), 1);
                }
                assert!(
                    !mechanism
                        .commands()
                        .iter()
                        .any(|command| command.argv == ["/tools/driver.sh"])
                );
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_request_rechecks_effective_authority_before_provider_effects() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in 0..9 {
                use crate::execution::contracts::external_driver::test_support::{
                    TERMINAL_TASK, terminal_fixture,
                };
                use crate::execution::contracts::external_driver::{
                    NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
                };
                use crate::execution::task_runtime::test_support::FakeMechanism;
                let (_, trial) = terminal_fixture(TERMINAL_TASK, b"fallback-refusal");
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
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut services = worker.services(&clock);
                services.factory = &factory;
                let before = state.log();
                let mut terminal_plan = plan(VerifyMode::Fresh);
                terminal_plan.networks.agent = PhaseNetwork::Public;
                let mut provider = ProviderEnvironmentOverride {
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::new(),
                    control_secrets: Vec::new(),
                };
                match case {
                    0 => mechanism.set_agent_protocol_support(false),
                    1 => terminal_plan.networks.agent = PhaseNetwork::NoNetwork,
                    2 => terminal_plan.verify = VerifyMode::InPlace,
                    3 => services.native_task_prompt = true,
                    4 => {
                        provider
                            .environment
                            .insert("openai_base_url".into(), "private-canary".into());
                    }
                    5 => {
                        provider.secret_environment.insert(
                            "openai_api_key".into(),
                            aiperf_workloads::agent::api::environment::SecretValue::new(
                                "private-canary",
                            ),
                        );
                    }
                    6 => task.bind_command_only(),
                    7 => {
                        task.manifest.source_digest =
                            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                                b"foreign",
                            )
                    }
                    8 => task
                        .resolve_environment_overrides(
                            &BTreeMap::from([("OPENAI_API_KEY".into(), "private-canary".into())]),
                            &BTreeMap::new(),
                            |_| None,
                        )
                        .unwrap(),
                    _ => panic!("unexpected test case"),
                }
                services.provider_environment_override = Some(&provider);
                let request = ExternalDriverRequest::new(prepared, trial).unwrap();
                let AgentStage::Terminal(record) = run_agent_stage(
                    &task,
                    terminal_plan,
                    &services,
                    None,
                    None,
                    Some(request),
                    &mut (),
                    async |_, _, _, _, _, _runtime, _state| {
                        panic!("refused terminal request reached callback")
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await
                else {
                    panic!("refused terminal request froze")
                };
                assert!(matches!(
                    record.verification,
                    VerifyRecord::Failed(StageFailure {
                        stage: TrialStage::Provision,
                        admission: Some(AdmissionFailure::Refused),
                        ..
                    })
                ));
                assert!(record.agent.is_none());
                assert!(record.image_id.is_none());
                let VerifyRecord::Failed(failure) = &record.verification else {
                    panic!("unexpected test case")
                };
                assert!(!failure.reason.contains("private-canary"));
                assert_eq!(state.log(), before);
                assert_eq!(
                    (
                        mechanism.creates(),
                        mechanism.inspections(),
                        mechanism.attachments()
                    ),
                    (0, 0, 0)
                );
                assert!(mechanism.commands().is_empty());
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn closed_agent_publication_precedes_fresh_verification_and_fences_failures() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [
                "ok",
                "publication-failed",
                "missing-guard",
                "drop-publication",
            ] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript {
                    faults: vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::Delete,
                        times: 1,
                    }],
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = paused_clock::PausedClock::new();
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let frozen = run_agent_stage(
                    &task,
                    plan(VerifyMode::Fresh),
                    &services,
                    None,
                    None,
                    None,
                    &mut (),
                    async |dispatcher, _, _, _, _terminal, _runtime, _state| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        }))
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await;
                let AgentStage::Frozen(mut frozen) = frozen else {
                    panic!("no frozen patch")
                };
                let original_identity = frozen.identity.clone();
                if mode == "missing-guard" {
                    frozen
                        .resource
                        .agent_guard
                        .take()
                        .unwrap()
                        .close()
                        .await
                        .unwrap();
                }
                let published = std::cell::Cell::new(false);
                let mut verification = Box::pin(run_verify_stage(
                    &task,
                    plan(VerifyMode::Fresh),
                    &services,
                    None,
                    *frozen,
                    async |closed| {
                        published.set(true);
                        assert_eq!(closed.identity(), &original_identity);
                        assert_eq!(
                            closed.record().verification_authority,
                            Some(closed.authority())
                        );
                        assert_eq!(closed.network(), plan(VerifyMode::Fresh).networks.verifier);
                        assert_eq!(state.live_containers(), 0);
                        assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                        if mode == "drop-publication" {
                            std::future::pending::<()>().await;
                        }
                        if mode == "publication-failed" {
                            Err(FreshVerifyPublicationError)
                        } else {
                            Ok(())
                        }
                    },
                ));
                if mode == "drop-publication" {
                    std::future::poll_fn(|cx| {
                        use std::{future::Future, task::Poll};
                        match verification.as_mut().poll(cx) {
                            Poll::Pending if published.get() => Poll::Ready(()),
                            Poll::Pending => Poll::Pending,
                            Poll::Ready(_) => panic!("publication did not remain pending"),
                        }
                    })
                    .await;
                    drop(verification);
                    assert!(clock.now_ns() >= 100_000_000);
                    assert_eq!(state.live_containers(), 0);
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    worker.close().await;
                    continue;
                }
                let record = verification.await;
                assert!(clock.now_ns() >= 100_000_000);
                assert_eq!(published.get(), mode != "missing-guard");
                if mode == "ok" {
                    assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                    assert!(state.log().iter().any(|entry| entry.starts_with("verify:")));
                } else {
                    assert_eq!(record.reward(), None);
                    assert!(matches!(
                        record.verification,
                        VerifyRecord::Failed(StageFailure {
                            stage: TrialStage::Freeze | TrialStage::Teardown,
                            ..
                        })
                    ));
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                }
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

fn selected_harness_task(helper_only: bool) -> BoundHarborTask {
    let root = tempfile::tempdir().unwrap();
    for directory in ["environment", "tests"] {
        std::fs::create_dir(root.path().join(directory)).unwrap();
    }
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        br#"{"task":"networks","files":{}}"#,
    )
    .unwrap();
    std::fs::write(
        root.path().join("tests/fake-expect.json"),
        br#"{"answer.txt":"ROOT_ONLY_MUST_FAIL"}"#,
    )
    .unwrap();
    std::fs::write(root.path().join("tests/test.sh"), b"#!/bin/sh\n").unwrap();
    std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    std::fs::write(
        root.path().join("instruction.md"),
        "unused root instruction",
    )
    .unwrap();
    std::fs::write(root.path().join("task.toml"), "schema_version = '1.0'\n[environment]\nworkdir = '/testbed'\nallow_internet = false\n[[steps]]\nname = 'selected'\n").unwrap();
    std::fs::create_dir_all(root.path().join("steps/selected/tests")).unwrap();
    std::fs::write(
        root.path().join("steps/selected/instruction.md"),
        "selected instruction",
    )
    .unwrap();
    std::fs::write(root.path().join("tests/root-helper"), "root survives").unwrap();
    std::fs::write(root.path().join("tests/collision"), "root must lose").unwrap();
    std::fs::write(
        root.path().join("steps/selected/tests/collision"),
        "selected wins",
    )
    .unwrap();
    if !helper_only {
        std::fs::write(
            root.path().join("steps/selected/tests/test.sh"),
            "selected script",
        )
        .unwrap();
    }
    std::fs::write(
        root.path().join("steps/selected/tests/fake-expect.json"),
        serde_json::to_vec(&serde_json::json!({
            "/tests/root-helper":"root survives",
            "/tests/collision":"selected wins",
            "/tests/test.sh": if helper_only { "#!/bin/sh\n" } else { "selected script" },
            "answer.txt":"42"
        }))
        .unwrap(),
    )
    .unwrap();
    let imported =
        crate::source::import::HarborImporter::new(&crate::source::import::NativeSourceAcquirer)
            .import(
                &crate::source::import::HarborSource::local(root.path().to_string_lossy()).unwrap(),
            )
            .unwrap();
    let identity = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
        &imported, "networks",
    );
    crate::execution::task::harbor::OriginalHarborTask::materialize(imported)
        .unwrap()
        .bind_step(identity, 0, None)
        .unwrap()
}
#[tokio::test(flavor = "current_thread")]
async fn selected_harness_upload_merges_original_root_and_step_without_losing_helpers() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (mode, helper_only) in [
                (VerifyMode::InPlace, false),
                (VerifyMode::InPlace, true),
                (VerifyMode::Fresh, false),
                (VerifyMode::Fresh, true),
            ] {
                let task = selected_harness_task(helper_only);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let record = run_trial(
                    &task,
                    plan(mode),
                    &worker.services(&clock),
                    async |dispatcher, _, _, _, _terminal, _runtime| {
                        crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        }))
                    },
                )
                .await;
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                if mode == VerifyMode::Fresh {
                    let patch = record.patch.as_ref().unwrap();
                    assert!(!patch.bytes.is_empty());
                    assert_eq!(patch.sha256, format!("{:x}", Sha256::digest(&patch.bytes)));
                } else {
                    assert!(record.patch.is_none());
                    assert!(record.base_commit.is_none());
                    assert!(record.base_tree.is_none());
                }
                let VerifyRecord::Verified { apply, .. } = record.verification else {
                    panic!("missing verified result")
                };
                assert_eq!(
                    apply,
                    if mode == VerifyMode::Fresh {
                        PatchApply::Index
                    } else {
                        PatchApply::InPlace
                    }
                );
                let log = state.log();
                assert_eq!(
                    log.iter()
                        .filter(|entry| entry.starts_with("create:"))
                        .count(),
                    if mode == VerifyMode::Fresh { 2 } else { 1 }
                );
                if mode == VerifyMode::Fresh {
                    assert!(
                        log.iter().position(|s| s.starts_with("freeze:")).unwrap()
                            < log.iter().position(|s| s.starts_with("verify:")).unwrap()
                    );
                } else {
                    assert!(!log.iter().any(|s| s.starts_with("freeze:")));
                }
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

fn successor_task_root(
    temporary: &tempfile::TempDir,
    has_final_separate_verifier: bool,
) -> std::path::PathBuf {
    let task_root = temporary.path().join("multi-step-task");
    std::fs::create_dir_all(task_root.join("environment")).unwrap();
    std::fs::create_dir_all(task_root.join("tests")).unwrap();
    std::fs::create_dir_all(task_root.join("steps/one")).unwrap();
    std::fs::create_dir_all(task_root.join("steps/two/tests")).unwrap();
    let verifier_one = "[steps.verifier]\ntimeout_sec = 5\nuser = '1101'\n";
    let verifier_two = if has_final_separate_verifier {
        "[steps.verifier]\nenvironment_mode = 'separate'\ntimeout_sec = 9\nuser = '1102'\n[steps.verifier.environment]\ndocker_image = 'second:checker'\nworkdir = '/second'\nnetwork_mode = 'no-network'\ncpus = 2\nstorage_mb = 22\n[steps.verifier.environment.env]\nREADY = 'second-ready'\n"
    } else {
        "[steps.verifier]\ntimeout_sec = 9\nuser = '1102'\n"
    };
    std::fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = ["/work/result.txt"]

[task]
name = "example/multi-step-runtime"

[environment]
workdir = "/work"
network_mode = "no-network"
[environment.env]
BASE = "root"
[agent]
user = "1001"
timeout_sec = 17
[[steps]]
name = "one"
artifacts = ["/work/one.txt"]
[steps.agent]
user = "1002"
timeout_sec = 3

{verifier_one}
[steps.verifier.env]
SELECTED = "first"
[[steps]]
name = "two"
artifacts = ["/work/two.txt"]

{verifier_two}
[steps.verifier.env]
SELECTED = "second""#,
        ),
    )
    .unwrap();
    std::fs::write(task_root.join("instruction.md"), "Top-level instruction.\n").unwrap();
    std::fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    std::fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
    std::fs::write(
        task_root.join("steps/one/instruction.md"),
        "First instruction.\n",
    )
    .unwrap();
    std::fs::write(
        task_root.join("steps/two/instruction.md"),
        "Second instruction.\n",
    )
    .unwrap();
    std::fs::write(task_root.join("steps/two/tests/test.sh"), "exit 0\n").unwrap();
    for (name, text) in [
        ("tests/helpers.sh", "root-helper"),
        ("solution/solve.sh", "root-solution-must-not-fallback"),
        ("steps/one/solution/solve.sh", "first-solution"),
        ("steps/two/tests/helpers.sh", "second-helper"),
    ] {
        let path = task_root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    if has_final_separate_verifier {
        std::fs::write(
            task_root.join("steps/two/tests/Dockerfile"),
            "FROM second:private-checker\n",
        )
        .unwrap();
    }
    task_root
}

async fn write_persisted_successor_input(
    dispatcher: Rc<dyn ToolDispatcher>,
    wait_ns: u64,
) -> ToolTermination {
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("write-persistent-input")
            .unwrap(),
        name: "bash".into(),
        args: bytes::Bytes::from_static(br#"{"command":"write persist.txt first"}"#),
    };
    let stop = CancelLatch::new();
    dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(wait_ns),
            },
        )
        .await
        .termination
}

#[tokio::test(flavor = "current_thread")]
async fn authored_shared_successor_publishes_before_preparation_and_keeps_one_resource() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::task::{
                harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
            };
            use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
            use aiperf_core::model::exchange::redact::PersistenceSecrets;
            use aiperf_core::model::exchange::redact::SecretValues;
            let root = tempfile::tempdir().unwrap();
            let source = successor_task_root(&root, false);
            std::fs::write(
                source.join("environment/fake-image.json"),
                br#"{"task":"networks","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::write(
                source.join("tests/fake-expect.json"),
                br#"{"answer.txt":"42","persist.txt":"first"}"#,
            )
            .unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                .unwrap();
            let member = TaskSourceIdentity::from_package(&imported, "networks");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            let first = original.bind_step(member.clone(), 0, None).unwrap();
            let second = original.bind_step(member, 1, None).unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let old_scope =
                PersistenceSecrets::new(SecretValues::new(["fixture-private-value".into()]));
            old_scope.register_model("old-session", 0, true).unwrap();
            old_scope
                .register_tool_owner(17, "old-session", "old-wire-id")
                .unwrap();
            let mut services = worker.services(&clock);
            services.persistence_secrets = Some(old_scope.clone());
            let frozen = match run_agent_stage(
                &first,
                plan(VerifyMode::Authored),
                &services,
                None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _, _runtime, _state| {
                    assert_eq!(
                        write_answer(dispatcher.clone(), 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    assert_eq!(
                        write_persisted_successor_input(dispatcher, 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    AgentPhaseOutcome::Session(Box::new(outcome()))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await
            {
                AgentStage::Frozen(frozen) => frozen,
                AgentStage::Terminal(record) => panic!(
                    "first authored step did not freeze: {:?}",
                    record.verification
                ),
            };
            let previous_runtime = frozen.task.clone();
            assert_eq!(previous_runtime.command_context().unwrap().uid, 1002);
            let identity = frozen.identity.clone();
            let verified = frozen
                .verify_shared_step(&first, &services, None)
                .await
                .unwrap_or_else(|record| {
                    panic!("Shared grading failed: {:?}", record.verification)
                });
            let events = std::cell::RefCell::new(Vec::new());
            let handoff = verified
                .run_successor(
                    &second,
                    plan(VerifyMode::Authored),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    &second.imported().unwrap().package.execution_plan().steps()[1],
                    &mut successor_callbacks(
                        async |record, selected, physical| {
                            assert_eq!(record.reward(), Some(1.0));
                            assert_eq!(selected.ordinal(), 0);
                            assert_eq!(physical, &identity);
                            let deadline =
                                Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
                            assert!(
                                transfers::export_optional_file(
                                    &previous_runtime,
                                    "/tests/test.sh",
                                    1024,
                                    &deadline
                                )
                                .await
                                .unwrap()
                                .is_some()
                            );
                            events.borrow_mut().push("publish");
                            Ok(())
                        },
                        async |scope: PersistenceSecrets| {
                            assert_eq!(&*events.borrow(), &["publish"]);
                            let deadline =
                                Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
                            assert!(
                                transfers::export_optional_file(
                                    &previous_runtime,
                                    "/tests/test.sh",
                                    1024,
                                    &deadline
                                )
                                .await
                                .unwrap()
                                .is_none()
                            );
                            assert!(
                                transfers::export_optional_file(
                                    &previous_runtime,
                                    "/logs/verifier/reward.json",
                                    1024,
                                    &deadline
                                )
                                .await
                                .unwrap()
                                .is_none()
                            );
                            assert_eq!(scope.model_privacy("old-session", 0).unwrap(), None);
                            scope
                                .register_tool_owner(17, "next-session", "next-wire-id")
                                .unwrap();
                            scope.register_model("next-session", 0, false).unwrap();
                            let mut stdout = vec![b'x'; 20_000];
                            let private = b"fixture-private-value";
                            stdout[4_992..4_992 + private.len()].copy_from_slice(private);
                            state.set_agent_stdout(stdout);
                            assert!(
                                scope
                                    .snapshot()
                                    .unwrap()
                                    .contains_text("fixture-private-value")
                            );
                            events.borrow_mut().push("prepare");
                            Ok((scope, None, CancelLatch::new(), None))
                        },
                        async |scope: &mut PersistenceSecrets,
                               dispatcher,
                               _,
                               _,
                               instruction,
                               terminal,
                               _runtime| {
                            assert_eq!(&*events.borrow(), &["publish", "prepare"]);
                            assert_eq!(
                                scope.model_privacy("next-session", 0).unwrap(),
                                Some(false)
                            );
                            assert!(instruction.is_none());
                            assert!(terminal.is_none());
                            assert_eq!(
                                write_scoped_successor_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            events.borrow_mut().push("agent");
                            AgentPhaseOutcome::Session(Box::new(outcome()))
                        },
                        async |scope: PersistenceSecrets, stage: &mut AgentStage| {
                            assert!(matches!(stage, AgentStage::Frozen(_)));
                            assert_eq!(
                                scope.model_privacy("next-session", 0).unwrap(),
                                Some(false)
                            );
                            // Observe the active framed-output cut; freeze has already
                            // detached runtime provenance before this finalizer.
                            assert!(scope.withholds_tool(17, "next-session").unwrap());
                            assert!(!old_scope.withholds_tool(17, "old-session").unwrap());
                            events.borrow_mut().push("finish");
                            Ok(())
                        },
                    ),
                )
                .await;
            assert_eq!(
                &*events.borrow(),
                &["publish", "prepare", "agent", "finish"]
            );
            assert_eq!(old_scope.model_privacy("next-session", 0).unwrap(), None);
            assert_eq!(handoff.completed.reward(), Some(1.0));
            let AgentStage::Frozen(next) = handoff.successor.unwrap_or_else(|record| {
                panic!("successor transition failed: {:?}", record.verification)
            }) else {
                panic!("successor did not freeze")
            };
            assert_eq!(next.identity, identity);
            assert_eq!(next.task.command_context().unwrap().uid, 1001);
            assert_eq!(next.task.command_context().unwrap().cwd, "/work");
            assert!(matches!(
                previous_runtime.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            assert_eq!(next.resource.original_step.ordinal(), 1);
            let record = run_verify_stage(
                &second,
                plan(VerifyMode::Authored),
                &services,
                None,
                *next,
                async |_| Ok(()),
            )
            .await;
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count(),
                1
            );
            assert_eq!(state.live_containers(), 0);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn shared_successor_failures_keep_predecessor_and_fence_later_effects() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in [
                "zero",
                "publication",
                "zero-publication",
                "preparation",
                "finish",
                "cancel-after-publication",
                "cancel-after-preparation",
                "active-cancellation",
                "wrong-ordinal",
                "wrong-source",
            ] {
                use crate::execution::task::{
                    harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
                };
                use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
                use aiperf_core::model::exchange::redact::PersistenceSecrets;
                use aiperf_core::model::exchange::redact::SecretValues;
                let root = tempfile::tempdir().unwrap();
                let source = successor_task_root(&root, false);
                std::fs::write(
                    source.join("environment/fake-image.json"),
                    br#"{"task":"networks","workdir":"/work","files":{}}"#,
                )
                .unwrap();
                std::fs::write(
                    source.join("tests/fake-expect.json"),
                    br#"{"answer.txt":"42","persist.txt":"first"}"#,
                )
                .unwrap();
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported.clone()).unwrap();
                let first = original.bind_step(member.clone(), 0, None).unwrap();
                let second = original.bind_step(member.clone(), 1, None).unwrap();
                let foreign = OriginalHarborTask::materialize(imported).unwrap();
                let foreign_next = foreign.bind_step(member, 1, None).unwrap();
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let old_scope =
                    PersistenceSecrets::new(SecretValues::new(["fixture-private-value".into()]));
                old_scope.register_model("old-session", 0, true).unwrap();
                old_scope
                    .register_tool_owner(17, "old-session", "old-wire-id")
                    .unwrap();
                let mut services = worker.services(&clock);
                services.persistence_secrets = Some(old_scope.clone());
                let frozen = match run_agent_stage(
                    &first,
                    plan(VerifyMode::Authored),
                    &services,
                    None,
                    None,
                    None,
                    &mut (),
                    async |dispatcher, _, _, _, _, _runtime, _state| {
                        if !case.starts_with("zero") {
                            assert_eq!(
                                write_answer(dispatcher.clone(), 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                        }
                        assert_eq!(
                            write_persisted_successor_input(dispatcher, 1_000_000_000).await,
                            ToolTermination::Exited { code: 0 }
                        );
                        AgentPhaseOutcome::Session(Box::new(outcome()))
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await
                {
                    AgentStage::Frozen(frozen) => frozen,
                    AgentStage::Terminal(record) => panic!(
                        "first authored step did not freeze: {:?}",
                        record.verification
                    ),
                };
                let previous_runtime = frozen.task.clone();
                assert_eq!(previous_runtime.command_context().unwrap().uid, 1002);
                let identity = frozen.identity.clone();
                let verified = frozen
                    .verify_shared_step(&first, &services, None)
                    .await
                    .unwrap_or_else(|record| {
                        panic!("Shared grading failed: {:?}", record.verification)
                    });
                let expected_reward = if case.starts_with("zero") { 0.0 } else { 1.0 };
                assert_eq!(verified.record().reward(), Some(expected_reward));
                let events = std::cell::RefCell::new(Vec::new());
                let cancellation = CancelLatch::new();
                let selected = match case {
                    "wrong-ordinal" => &first,
                    "wrong-source" => &foreign_next,
                    _ => &second,
                };
                let handoff = verified
                    .run_successor(
                        selected,
                        plan(VerifyMode::Authored),
                        StepVerificationSelection::Enabled,
                        &services,
                        Some(&cancellation),
                        &(selected)
                            .imported()
                            .unwrap()
                            .package
                            .execution_plan()
                            .steps()[1],
                        &mut successor_callbacks(
                            async |record, source, physical| {
                                assert_eq!(record.reward(), Some(expected_reward));
                                assert_eq!(source.ordinal(), 0);
                                assert_eq!(physical, &identity);
                                events.borrow_mut().push("publish");
                                if case.ends_with("publication")
                                    && case != "cancel-after-publication"
                                {
                                    return Err(StageFailure {
                                        stage: TrialStage::Freeze,
                                        reason: "fixture step publication failed".into(),
                                        admission: None,
                                    });
                                }
                                if case == "cancel-after-publication" {
                                    cancellation.fire(CancelSource::Parent);
                                }
                                Ok(())
                            },
                            async |scope: PersistenceSecrets| {
                                events.borrow_mut().push("prepare");
                                assert_eq!(scope.model_privacy("old-session", 0).unwrap(), None);
                                scope
                                    .register_tool_owner(17, "next-session", "next-wire-id")
                                    .unwrap();
                                if case == "preparation" {
                                    return Err(StageFailure {
                                        stage: TrialStage::Provision,
                                        reason: "fixture session preparation failed".into(),
                                        admission: None,
                                    });
                                }
                                if case == "cancel-after-preparation" {
                                    cancellation.fire(CancelSource::Parent);
                                }
                                let abort = CancelLatch::new();
                                Ok(((scope, abort.clone()), None, abort, None))
                            },
                            async |agent: &mut (PersistenceSecrets, CancelLatch),
                                   dispatcher,
                                   _,
                                   _,
                                   _,
                                   _,
                                   _runtime| {
                                events.borrow_mut().push("agent");
                                let mut observed = outcome();
                                observed.counters.model_calls = 7;
                                observed.ledger.wall_time_ns = 13;
                                if case == "active-cancellation" {
                                    cancellation.fire(CancelSource::Parent);
                                    agent.1.cancelled().await;
                                    assert_eq!(agent.1.source(), Some(CancelSource::Parent));
                                    observed.stop = AgentStopReason::Cancelled {
                                        source: CancelSource::Parent,
                                    };
                                    events.borrow_mut().push("settled");
                                } else {
                                    assert_eq!(
                                        write_answer(dispatcher, 1_000_000_000).await,
                                        ToolTermination::Exited { code: 0 }
                                    );
                                }
                                AgentPhaseOutcome::Session(Box::new(observed))
                            },
                            async |agent: (PersistenceSecrets, CancelLatch),
                                   _stage: &mut AgentStage| {
                                events.borrow_mut().push("finish");
                                assert_eq!(agent.0.model_privacy("old-session", 0).unwrap(), None);
                                if case == "finish" {
                                    return Err(StageFailure {
                                        stage: TrialStage::Freeze,
                                        reason: "fixture session finalization failed".into(),
                                        admission: None,
                                    });
                                }
                                Ok(())
                            },
                        ),
                    )
                    .await;
                assert_eq!(handoff.completed.reward(), Some(expected_reward), "{case}");
                assert_eq!(
                    old_scope.model_privacy("old-session", 0).unwrap(),
                    Some(true)
                );
                if case == "zero" {
                    let AgentStage::Frozen(next) = handoff.successor.unwrap_or_else(|record| {
                        panic!("zero grade blocked continuation: {:?}", record.verification)
                    }) else {
                        panic!("zero grade lost next frozen handoff")
                    };
                    let record = run_verify_stage(
                        &second,
                        plan(VerifyMode::Authored),
                        &services,
                        None,
                        *next,
                        async |_| Ok(()),
                    )
                    .await;
                    assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                } else {
                    let record = match handoff.successor {
                        Err(record) => record,
                        Ok(_) => panic!("{case} authorized a successor handoff"),
                    };
                    assert!(record.reward().is_none(), "{case}");
                    if matches!(case, "finish" | "active-cancellation") {
                        let actual = record.agent.as_ref().unwrap();
                        assert_eq!(actual.counters.model_calls, 7);
                        assert_eq!(actual.ledger.wall_time_ns, 13);
                        if case == "active-cancellation" {
                            assert_eq!(
                                actual.stop,
                                AgentStopReason::Cancelled {
                                    source: CancelSource::Parent
                                }
                            );
                        }
                    } else {
                        assert!(record.agent.is_none(), "{case} invented an Agent outcome");
                    }
                }
                let expected: &[&str] = match case {
                    "wrong-ordinal" | "wrong-source" => &[],
                    "publication" | "zero-publication" | "cancel-after-publication" => &["publish"],
                    "preparation" => &["publish", "prepare"],
                    "cancel-after-preparation" => &["publish", "prepare", "finish"],
                    "active-cancellation" => &["publish", "prepare", "agent", "settled", "finish"],
                    _ => &["publish", "prepare", "agent", "finish"],
                };
                assert_eq!(&*events.borrow(), expected, "{case}");
                assert_eq!(
                    state
                        .log()
                        .iter()
                        .filter(|entry| entry.starts_with("create:"))
                        .count(),
                    1,
                    "{case}"
                );
                assert_eq!(state.live_containers(), 0, "{case}");
                assert!(matches!(
                    previous_runtime.command_context(),
                    Err(TaskRuntimeError::Closed)
                ));
                worker.close().await;
            }
        })
        .await;
}

async fn write_declared_successor_output(
    dispatcher: Rc<dyn ToolDispatcher>,
    wait_ns: u64,
) -> ToolTermination {
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("next-wire-id").unwrap(),
        name: "bash".into(),
        args: bytes::Bytes::from_static(
            br#"{"command":"write /work/two.txt 42 successor-only-provider-value"}"#,
        ),
    };
    let stop = CancelLatch::new();
    dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: Some(17),
                stop: &stop,
                timeout_ns: Some(wait_ns),
            },
        )
        .await
        .termination
}

#[tokio::test(flavor = "current_thread")]
async fn shared_successor_finishes_with_independent_sealed_artifact_verification() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_core::model::exchange::redact::PersistenceSecrets;
            use aiperf_core::model::exchange::redact::SecretValues;
            use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
            use crate::execution::task::{
                harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
            };
            let root = tempfile::tempdir().unwrap();
            let source = successor_task_root(&root, true);
            std::fs::write(
                source.join("environment/fake-image.json"),
                br#"{"task":"networks","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::write(
                source.join("tests/fake-expect.json"),
                br#"{"answer.txt":"42","persist.txt":"first"}"#,
            )
            .unwrap();
            let expected = serde_json::json!({
                "/work/two.txt": "42 successor-only-provider-value", "/work/persist.txt": null,
                "/work/answer.txt": null, "/grader-marker.txt": "second-only"
            });
            let image = serde_json::json!({"task":"grader", "workdir":"/second", "files": {
                "/tests/test.sh": "bundled verifier", "/tests/fake-expect.json": expected.to_string(),
                "/grader-marker.txt": "second-only"
            }});
            std::fs::write(source.join("steps/two/tests/fake-image.json"), serde_json::to_vec(&image).unwrap()).unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                .unwrap();
            let member = TaskSourceIdentity::from_package(&imported, "networks");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            let first = original.bind_step(member.clone(), 0, None).unwrap();
            let mut second = original.bind_step(member, 1, None).unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let image_runtime = worker.services(&clock).image_runtime.unwrap();
            crate::execution::task_image::build_bound_task_image(image_runtime.as_ref(),
                &source.join("steps/two/tests"), "second:checker", "none", &second.manifest.source_digest, None).unwrap();
            crate::execution::task::image::workdir::resolve(&mut second, Some(image_runtime.as_ref())).unwrap();
            let verifier_image = second.verifier_image_reference().unwrap();
            let old_scope =
                PersistenceSecrets::new(SecretValues::new(["fixture-private-value".into()]));
            old_scope.register_model("old-session", 0, true).unwrap();
            old_scope
                .register_tool_owner(17, "old-session", "old-wire-id")
                .unwrap();
            let mut services = worker.services(&clock);
            services.persistence_secrets = Some(old_scope.clone());
            let frozen = match run_agent_stage(
                &first,
                plan(VerifyMode::Authored),
                &services, None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _, _runtime, _state| {
                    assert_eq!(
                        write_answer(dispatcher.clone(), 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    assert_eq!(
                        write_persisted_successor_input(dispatcher, 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    AgentPhaseOutcome::Session(Box::new(outcome()))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await
            {
                AgentStage::Frozen(frozen) => frozen,
                AgentStage::Terminal(record) => panic!(
                    "first authored step did not freeze: {:?}",
                    record.verification
                ),
            };
            let previous_runtime = frozen.task.clone();
            assert_eq!(previous_runtime.command_context().unwrap().uid, 1002);
            let identity = frozen.identity.clone();
            let verified = frozen
                .verify_shared_step(&first, &services, None)
                .await
                .unwrap_or_else(|record| {
                    panic!("Shared grading failed: {:?}", record.verification)
                });
            let events = std::cell::RefCell::new(Vec::new());
            let handoff = verified.run_successor(&second, plan(VerifyMode::Authored), StepVerificationSelection::Enabled, &services, None, &second.imported().unwrap().package.execution_plan().steps()[1], &mut successor_callbacks(async |record, selected, physical| {
                assert_eq!(record.reward(), Some(1.0));
                assert_eq!(selected.ordinal(), 0);
                assert_eq!(physical, &identity);
                let deadline =
                    Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
                assert!(
                    transfers::export_optional_file(
                        &previous_runtime,
                        "/tests/test.sh",
                        1024,
                        &deadline
                    )
                    .await
                    .unwrap()
                    .is_some()
                );
                events.borrow_mut().push("publish");
                Ok(())
            }, async |scope: PersistenceSecrets| {
                assert_eq!(&*events.borrow(), &["publish"]);
                let deadline =
                    Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
                assert!(
                    transfers::export_optional_file(
                        &previous_runtime,
                        "/tests/test.sh",
                        1024,
                        &deadline
                    )
                    .await
                    .unwrap()
                    .is_none()
                );
                assert!(
                    transfers::export_optional_file(
                        &previous_runtime,
                        "/logs/verifier/reward.json",
                        1024,
                        &deadline
                    )
                    .await
                    .unwrap()
                    .is_none()
                );
                assert_eq!(scope.model_privacy("old-session", 0).unwrap(), None);
                scope
                    .register_tool_owner(17, "next-session", "next-wire-id")
                    .unwrap();
                scope.register_model("next-session", 0, false).unwrap();
                let mut stdout = vec![b'x'; 20_000];
                let private = b"fixture-private-value";
                stdout[4_992..4_992 + private.len()].copy_from_slice(private);
                state.set_agent_stdout(stdout);
                assert!(
                    scope
                        .snapshot()
                        .unwrap()
                        .contains_text("fixture-private-value")
                );
                events.borrow_mut().push("prepare");
                state.echo_verifier_artifact("/work/two.txt".into());
                let provider = ProviderEnvironmentOverride {
                    environment: Default::default(),
                    secret_environment: Default::default(),
                    control_secrets: vec![aiperf_workloads::agent::api::environment::SecretValue::new("successor-only-provider-value")],
                };
                Ok((scope, Some(provider), CancelLatch::new(), None))
            }, async |scope: &mut PersistenceSecrets,
                   dispatcher,
                   _,
                   _,
                   instruction,
                   terminal, _runtime| {
                assert_eq!(&*events.borrow(), &["publish", "prepare"]);
                assert_eq!(scope.model_privacy("next-session", 0).unwrap(), Some(false));
                assert!(instruction.is_none());
                assert!(terminal.is_none());
                assert_eq!(
                    write_declared_successor_output(dispatcher, 1_000_000_000).await,
                    ToolTermination::Exited { code: 0 }
                );
                events.borrow_mut().push("agent");
                AgentPhaseOutcome::Session(Box::new(outcome()))
            }, async |scope: PersistenceSecrets, stage: &mut AgentStage| {
                assert!(matches!(stage, AgentStage::Frozen(_)));
                assert_eq!(scope.model_privacy("next-session", 0).unwrap(), Some(false));
                // Observe the active framed-output cut; freeze has already
                // detached runtime provenance before this finalizer.
                assert!(scope.withholds_tool(17, "next-session").unwrap());
                assert!(!old_scope.withholds_tool(17, "old-session").unwrap());
                events.borrow_mut().push("finish");
                Ok(())
            }))
                .await;
            assert_eq!(
                &*events.borrow(),
                &["publish", "prepare", "agent", "finish"]
            );
            assert_eq!(old_scope.model_privacy("next-session", 0).unwrap(), None);
            assert_eq!(handoff.completed.reward(), Some(1.0));
            let AgentStage::Frozen(next) = handoff.successor.unwrap_or_else(|record| {
                panic!("successor transition failed: {:?}", record.verification)
            }) else {
                panic!("successor did not freeze")
            };
            assert_eq!(next.identity, identity);
            assert_eq!(next.task.command_context().unwrap().uid, 1001);
            assert_eq!(next.task.command_context().unwrap().cwd, "/work");
            assert!(matches!(
                previous_runtime.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            assert_eq!(next.resource.original_step.ordinal(), 1);
            let record = run_verify_stage(&second, plan(VerifyMode::Authored), &services, None, *next, async |closed| {
                assert_eq!(closed.identity(), &identity);
                assert_eq!(state.live_containers(), 0);
                assert_eq!(state.log().iter().filter(|entry| entry.starts_with("create:")).count(), 1);
                events.borrow_mut().push("agent-closed");
                Ok(())
            })
            .await;
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            assert!(!old_scope.snapshot().unwrap().contains_text("successor-only-provider-value"));
            let (stdout, stderr) = record.verifier_output.as_ref().unwrap();
            for bytes in [stdout, stderr] {
                let text = String::from_utf8_lossy(bytes);
                assert!(text.contains("42"), "verifier echo was not observed");
                assert!(!text.contains("successor-only-provider-value"));
            }
            let persisted = tempfile::tempdir().unwrap();
            crate::runs::trial::harbor_run::write_harbor_trial_artifacts(
                persisted.path(), &record,
                crate::runs::trial::harbor_run::HarborArtifactLayout::VerificationGeneration,
            ).unwrap();
            for (file, expected) in [("stdout.txt", stdout), ("stderr.txt", stderr)] {
                assert_eq!(&std::fs::read(persisted.path().join(file)).unwrap(), expected);
            }
            assert_eq!(&*events.borrow(), &["publish", "prepare", "agent", "finish", "agent-closed"]);
            assert_eq!(record.verifier_image_id.as_deref(), Some(verifier_image.as_str()));
            assert_eq!(record.selected_verifier_image_id, record.verifier_image_id);
            assert_ne!(record.image_id, record.verifier_image_id);
            assert!(record.patch.is_none());
            assert!(matches!(record.verification, VerifyRecord::Verified { apply: PatchApply::Artifacts, .. }));
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count(),
                2
            );
            assert_eq!(state.live_containers(), 0);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn successor_record_carries_its_own_admitted_workdir() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::task::{
                harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
            };
            use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
            use aiperf_core::model::exchange::redact::PersistenceSecrets;
            use aiperf_core::model::exchange::redact::SecretValues;
            let root = tempfile::tempdir().unwrap();
            let source = successor_task_root(&root, false);
            std::fs::write(
                source.join("environment/fake-image.json"),
                br#"{"task":"networks","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::write(
                source.join("tests/fake-expect.json"),
                br#"{"answer.txt":"42","persist.txt":"first"}"#,
            )
            .unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                .unwrap();
            let member = TaskSourceIdentity::from_package(&imported, "networks");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            let first = original.bind_step(member.clone(), 0, None).unwrap();
            // The successor binds its own operator workdir: its windows must
            // admit exactly it and its record must document exactly it.
            let second = original.bind_step(member, 1, Some("/override")).unwrap();
            assert_eq!(second.manifest.workdir, "/override");
            assert!(!second.image_workdir_pending);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let old_scope =
                PersistenceSecrets::new(SecretValues::new(["fixture-private-value".into()]));
            old_scope.register_model("old-session", 0, true).unwrap();
            old_scope
                .register_tool_owner(17, "old-session", "old-wire-id")
                .unwrap();
            let mut services = worker.services(&clock);
            services.persistence_secrets = Some(old_scope.clone());
            let frozen = match run_agent_stage(
                &first,
                plan(VerifyMode::Authored),
                &services,
                None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _, _runtime, _state| {
                    assert_eq!(
                        write_answer(dispatcher.clone(), 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    assert_eq!(
                        write_persisted_successor_input(dispatcher, 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    AgentPhaseOutcome::Session(Box::new(outcome()))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await
            {
                AgentStage::Frozen(frozen) => frozen,
                AgentStage::Terminal(record) => panic!(
                    "first authored step did not freeze: {:?}",
                    record.verification
                ),
            };
            // The authored first step records its own admitted directory.
            assert_eq!(frozen.record().effective_workdir.as_deref(), Some("/work"));
            assert_eq!(frozen.task.command_context().unwrap().cwd, "/work");
            let verified = frozen
                .verify_shared_step(&first, &services, None)
                .await
                .unwrap_or_else(|record| {
                    panic!("Shared grading failed: {:?}", record.verification)
                });
            let handoff = verified
                .run_successor(
                    &second,
                    plan(VerifyMode::Authored),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    &second.imported().unwrap().package.execution_plan().steps()
                        [second.step_ordinal()],
                    &mut successor_callbacks(
                        async |_, _, _| Ok(()),
                        async |scope: PersistenceSecrets| {
                            scope
                                .register_tool_owner(17, "next-session", "next-wire-id")
                                .unwrap();
                            scope.register_model("next-session", 0, false).unwrap();
                            Ok((scope, None, CancelLatch::new(), None))
                        },
                        async |_: &mut PersistenceSecrets, dispatcher, _, _, _, _, _runtime| {
                            assert_eq!(
                                write_scoped_successor_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            AgentPhaseOutcome::Session(Box::new(outcome()))
                        },
                        async |_: PersistenceSecrets, _: &mut AgentStage| Ok(()),
                    ),
                )
                .await;
            assert_eq!(
                handoff.completed.effective_workdir.as_deref(),
                Some("/work")
            );
            let AgentStage::Frozen(next) = handoff.successor.unwrap_or_else(|record| {
                panic!("successor transition failed: {:?}", record.verification)
            }) else {
                panic!("successor did not freeze")
            };
            // The recorded directory is the one this step's windows admitted,
            // never the predecessor's.
            assert_eq!(next.task.command_context().unwrap().cwd, "/override");
            assert_eq!(
                next.record().effective_workdir.as_deref(),
                Some("/override")
            );
            let record = run_verify_stage(
                &second,
                plan(VerifyMode::Authored),
                &services,
                None,
                *next,
                async |_| Ok(()),
            )
            .await;
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn deferred_successor_admits_and_records_the_retained_directory() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::task::{
                harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
            };
            use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
            use aiperf_core::model::exchange::redact::PersistenceSecrets;
            use aiperf_core::model::exchange::redact::SecretValues;
            let root = tempfile::tempdir().unwrap();
            let source = successor_task_root(&root, false);
            std::fs::write(
                source.join("environment/fake-image.json"),
                br#"{"task":"networks","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::write(
                source.join("tests/fake-expect.json"),
                br#"{"answer.txt":"42","persist.txt":"first"}"#,
            )
            .unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                .unwrap();
            let member = TaskSourceIdentity::from_package(&imported, "networks");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            let mut first = original.bind_step(member.clone(), 0, None).unwrap();
            let mut second = original.bind_step(member, 1, None).unwrap();
            // Both steps leave the workdir to the image default, deferred past
            // planning (Harbor's container-start rule).
            for task in [&mut first, &mut second] {
                task.manifest.workdir = String::new();
                task.image_workdir_pending = true;
            }
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let old_scope =
                PersistenceSecrets::new(SecretValues::new(["fixture-private-value".into()]));
            old_scope.register_model("old-session", 0, true).unwrap();
            old_scope
                .register_tool_owner(17, "old-session", "old-wire-id")
                .unwrap();
            let mut services = worker.services(&clock);
            services.persistence_secrets = Some(old_scope.clone());
            let frozen = match run_agent_stage(
                &first,
                plan(VerifyMode::Authored),
                &services,
                None,
                None,
                None,
                &mut (),
                async |dispatcher, _, _, _, _, _runtime, _state| {
                    assert_eq!(
                        write_answer(dispatcher.clone(), 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    assert_eq!(
                        write_persisted_successor_input(dispatcher, 1_000_000_000).await,
                        ToolTermination::Exited { code: 0 }
                    );
                    AgentPhaseOutcome::Session(Box::new(outcome()))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await
            {
                AgentStage::Frozen(frozen) => frozen,
                AgentStage::Terminal(record) => panic!(
                    "first deferred step did not freeze: {:?}",
                    record.verification
                ),
            };
            // Provision observed the exact provisioned image's WORKDIR; the
            // record carries that observation and the windows admitted it.
            assert_eq!(frozen.record().effective_workdir.as_deref(), Some("/work"));
            assert_eq!(frozen.task.command_context().unwrap().cwd, "/work");
            let verified = frozen
                .verify_shared_step(&first, &services, None)
                .await
                .unwrap_or_else(|record| {
                    panic!("Shared grading failed: {:?}", record.verification)
                });
            let handoff = verified
                .run_successor(
                    &second,
                    plan(VerifyMode::Authored),
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    &second.imported().unwrap().package.execution_plan().steps()
                        [second.step_ordinal()],
                    &mut successor_callbacks(
                        async |_, _, _| Ok(()),
                        async |scope: PersistenceSecrets| {
                            scope
                                .register_tool_owner(17, "next-session", "next-wire-id")
                                .unwrap();
                            scope.register_model("next-session", 0, false).unwrap();
                            Ok((scope, None, CancelLatch::new(), None))
                        },
                        async |_: &mut PersistenceSecrets, dispatcher, _, _, _, _, _runtime| {
                            assert_eq!(
                                write_scoped_successor_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            AgentPhaseOutcome::Session(Box::new(outcome()))
                        },
                        async |_: PersistenceSecrets, _: &mut AgentStage| Ok(()),
                    ),
                )
                .await;
            assert_eq!(
                handoff.completed.effective_workdir.as_deref(),
                Some("/work")
            );
            // The deferred successor resolves the same pinned image's WORKDIR
            // at admission (never its empty manifest value): its windows run
            // there and its record carries the retained observation of that
            // same directory.
            let AgentStage::Frozen(next) = handoff.successor.unwrap_or_else(|record| {
                panic!(
                    "deferred successor transition failed: {:?}",
                    record.verification
                )
            }) else {
                panic!("deferred successor did not freeze")
            };
            assert_eq!(next.task.command_context().unwrap().cwd, "/work");
            assert_eq!(next.record().effective_workdir.as_deref(), Some("/work"));
            let record = run_verify_stage(
                &second,
                plan(VerifyMode::Authored),
                &services,
                None,
                *next,
                async |_| Ok(()),
            )
            .await;
            assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
            worker.close().await;
        })
        .await;
}

/// A deterministic provision refusal that runs before `provision_task_image`
/// is an admission refusal, not retryable infrastructure loss.
///
/// Both cases return from `provision_stage` before the first effect,
/// `provision_task_image`, so no task was created and `AdmissionFailure::Refused`
/// ("no remaining task custody") is honest. Without the cause the record
/// classifies as `environment_open`, which the suite scheduler retries up to
/// `run.retry.max_trials` and which marks the run incomplete.
///
/// The two cases are the two sites reachable through the suite path. The
/// `verification_authority` and verifier-network refusals in the same function
/// are defensive re-checks: `check_bound_tasks` calls `attempt_networks` for
/// every member before the run and refuses first.
#[tokio::test(flavor = "current_thread")]
async fn pre_effect_provision_refusals_are_admission_refusals_not_retryable_infrastructure() {
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    fn authored_task(root: &std::path::Path, environment: &str, compose: bool) -> BoundHarborTask {
        std::fs::create_dir_all(root.join("environment")).unwrap();
        std::fs::create_dir_all(root.join("tests")).unwrap();
        std::fs::write(
            root.join("task.toml"),
            format!(
                "schema_version = \"1.0\"\n[task]\nname = \"aiperf/refusal-task\"\n\
                 [environment]\nworkdir = \"/work\"\n{environment}\n\
                 [agent]\ntimeout_sec = 30.0\n"
            ),
        )
        .unwrap();
        std::fs::write(root.join("instruction.md"), "write the answer").unwrap();
        std::fs::write(root.join("environment/Dockerfile"), "FROM alpine:3.20\n").unwrap();
        std::fs::write(root.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        if compose {
            std::fs::write(
                root.join("environment/docker-compose.yaml"),
                "services:\n  main:\n    build: .\n",
            )
            .unwrap();
        }
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.to_string_lossy()).unwrap())
            .unwrap();
        BoundHarborTask::bind_package(&imported, "refusal-task", None).unwrap()
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            for case in 0..2 {
                let root = tempfile::tempdir().unwrap();
                let (task, trial_plan) = match case {
                    // Fresh verification over an authored Compose topology.
                    0 => (
                        authored_task(root.path(), "", true),
                        plan(VerifyMode::Fresh),
                    ),
                    // A native shell agent cannot forward HTTP MCP headers.
                    1 => (
                        authored_task(
                            root.path(),
                            "mcp_servers = [{ name = \"docs\", transport = \"http\", \
                             url = \"https://mcp.example/http\", \
                             headers = { X-Task-Value = \"canary\" } }]",
                            false,
                        ),
                        plan(VerifyMode::InPlace),
                    ),
                    _ => panic!("unexpected test case"),
                };
                if case == 0 {
                    assert!(
                        task.topology().is_some(),
                        "case 0 must carry an authored Compose topology"
                    );
                }
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut services = worker.services(&clock);
                services.native_task_prompt = true;
                let before = state.log();
                let Err(record) = provision_stage(
                    &task,
                    trial_plan,
                    StepVerificationSelection::Enabled,
                    &services,
                    None,
                    ProvisionPurpose::Agent,
                    None,
                )
                .await
                else {
                    panic!("case {case}: a deterministic refusal provisioned a task")
                };
                assert!(
                    matches!(
                        record.verification,
                        VerifyRecord::Failed(StageFailure {
                            stage: TrialStage::Provision,
                            admission: Some(AdmissionFailure::Refused),
                            ..
                        })
                    ),
                    "case {case}: a pre-effect refusal must be an admission refusal, got {:?}",
                    record.verification
                );
                assert!(record.agent.is_none());
                assert!(record.image_id.is_none());
                assert_eq!(
                    state.log(),
                    before,
                    "case {case}: no task effect may precede the refusal"
                );
                assert_eq!(
                    state.live_containers(),
                    0,
                    "case {case}: refusal must leave no task custody before close"
                );
                worker.close().await;
            }
        })
        .await;
}
