// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored environment readiness before Agent setup or fresh-verifier work.

use std::{rc::Rc, time::Duration};

use crate::execution::contracts::execution::HealthcheckSchedule;
use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::plan::{EnvironmentPlan, HealthcheckPlan};
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::{CommandState, SettlementCause, TaskCommandContext};
use aiperf_core::clock::Clock;

/// Readiness has authored retries and lifetime; ready_v2 excludes it from Agent time.
/// Diagnostic output never enters errors: authored scripts can print secrets.
pub(super) async fn run(
    task: &TaskRuntime,
    clock: &Rc<dyn Clock>,
    environment: Option<&EnvironmentPlan>,
    resolved: &std::collections::BTreeMap<
        String,
        aiperf_workloads::agent::api::environment::SecretValue,
    >,
) -> Result<(), String> {
    let Some(environment) = environment else {
        return Ok(());
    };
    let Some(plan) = environment.healthcheck() else {
        return Ok(());
    };
    let public = environment
        .env()
        .iter()
        .filter_map(|(name, binding)| {
            binding
                .literal()
                .map(|value| (name.clone(), value.to_owned()))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    if environment
        .env()
        .iter()
        .any(|(name, binding)| binding.literal().is_none() && !resolved.contains_key(name))
    {
        return Err("environment readiness binding is unresolved".into());
    }
    let _scope = task
        .scope_readiness_environment(resolved.clone())
        .map_err(|error| error.to_string())?;
    let context = task
        .resolve_context(
            environment.user(),
            environment.workdir(),
            &public,
            &Deadline::from_timeout(clock.clone(), super::HARNESS_COMMAND_TIMEOUT),
        )
        .await
        .map_err(|e| e.to_string())?;
    let mut schedule = HealthcheckSchedule::new(plan, clock.now_ns());
    loop {
        let started_ns = clock.now_ns();
        if probe(task, &context, clock, plan, schedule.timeout()).await? {
            return Ok(());
        }
        let Some(delay) = schedule.after_failure(started_ns) else {
            return Err("authored environment healthcheck exhausted its retries".into());
        };
        clock
            .clone()
            .sleep(i64::try_from(delay.as_nanos()).unwrap_or(i64::MAX))
            .await;
    }
}

/// A step's authored readiness check, run under the step's agent-phase
/// context after its workdir overlay and setup complete (pinned Harbor
/// `MultiStepTrial._run_step_healthcheck`).
pub(super) async fn run_step(
    task: &TaskRuntime,
    clock: &Rc<dyn Clock>,
    plan: &HealthcheckPlan,
    context: &TaskCommandContext,
) -> Result<(), String> {
    let mut schedule = HealthcheckSchedule::new(plan, clock.now_ns());
    loop {
        let started_ns = clock.now_ns();
        if probe(task, context, clock, plan, schedule.timeout()).await? {
            return Ok(());
        }
        let Some(delay) = schedule.after_failure(started_ns) else {
            return Err("step healthcheck exhausted its retries".into());
        };
        clock
            .clone()
            .sleep(i64::try_from(delay.as_nanos()).unwrap_or(i64::MAX))
            .await;
    }
}

async fn probe(
    task: &TaskRuntime,
    context: &TaskCommandContext,
    clock: &Rc<dyn Clock>,
    plan: &HealthcheckPlan,
    timeout: Duration,
) -> Result<bool, String> {
    let deadline = Deadline::from_timeout(clock.clone(), timeout);
    let mut command =
        super::commands::command(context, CommandPurpose::Harness, plan.command().to_vec());
    command.lifetime = Some(timeout);
    let mut session = task
        .start(command, &deadline)
        .await
        .map_err(|e| e.to_string())?;
    loop {
        let observation = session
            .observe(timeout.min(Duration::from_secs(60)))
            .await
            .map_err(|e| e.to_string())?;
        match observation.state {
            CommandState::Exited { exit_code } => return Ok(exit_code == 0),
            CommandState::Settled {
                cause: SettlementCause::Deadline,
                ..
            } => return timed_out(task),
            CommandState::Settled { .. } => {
                return Err("environment healthcheck was interrupted".into());
            }
            CommandState::Running if deadline.remaining().is_err() => {
                // A local timeout is not a health result until exact lineage settles.
                session
                    .settle(Duration::from_secs(60))
                    .await
                    .map_err(|e| e.to_string())?;
                return timed_out(task);
            }
            CommandState::Running => {}
        }
    }
}

fn timed_out(task: &TaskRuntime) -> Result<bool, String> {
    match task.healthcheck_timeout_disposition() {
        crate::execution::task_runtime::HealthcheckTimeoutDisposition::Abort => {
            Err("environment healthcheck command timed out after proven settlement".into())
        }
        crate::execution::task_runtime::HealthcheckTimeoutDisposition::RetrySettled => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task_runtime::{
        EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest, TaskContextRequest, TaskHomePolicy,
        TaskUserResolution,
        test_support::{FakeCommand, FakeMechanism},
    };
    use crate::model::wire::task::runtime::TaskRole;
    use crate::runs::trial::paused_clock::PausedClock;
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
    use aiperf_workloads::agent::api::environment::{
        EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
    };
    use std::collections::BTreeMap;

    fn readiness(retries: u32) -> EnvironmentPlan {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("task.toml"), format!(
            "schema_version = '1.0'\n[task]\nname = 'health'\n[environment]\nuser = 'alice'\nworkdir = '/health'\n[environment.env]\nLAYER = 'baseline'\n[environment.healthcheck]\ncommand = 'test \"$LAYER\" = baseline'\ninterval_sec = 0.000001\ntimeout_sec = 0.01\nretries = {retries}\n"
        )).unwrap();
        std::fs::write(root.path().join("instruction.md"), "task").unwrap();
        std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "true\n").unwrap();
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap()
            .package
            .execution_plan()
            .environment()
            .clone()
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn readiness_executes_literal_shell_in_baseline_context_and_retries_proven_exits() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for (first_code, omit_terminal, is_held, retry_timeout, retries, succeeds, count) in [
                    (0, false, false, false, 3, true, 1),
                    (1, false, false, false, 3, true, 2),
                    (124, false, false, false, 1, false, 1),
                    (0, true, false, true, 3, false, 1),
                    (0, false, true, true, 3, true, 2),
                    (0, false, true, false, 3, false, 1),
                ] {
                    let mechanism = Rc::new(FakeMechanism::new());
                    mechanism.set_healthcheck_timeout_disposition(if retry_timeout {
                        crate::execution::task_runtime::HealthcheckTimeoutDisposition::RetrySettled
                    } else {
                        crate::execution::task_runtime::HealthcheckTimeoutDisposition::Abort
                    });
                    mechanism.set_context(TaskCommandContext {
                        uid: 0,
                        gid: 0,
                        groups: vec![],
                        cwd: "/image".into(),
                        environment: BTreeMap::from([
                            ("IMAGE_ONLY".into(), "retained".into()),
                            ("LAYER".into(), "image".into()),
                        ]),
                    });
                    mechanism.set_command_context_base(TaskContextRequest {
                        user: TaskUserResolution::Lookup("root".into()),
                        cwd: "/agent".into(),
                        environment: BTreeMap::from([
                            ("AGENT_ONLY".into(), "not-health".into()),
                            ("LAYER".into(), "agent".into()),
                        ]),
                        home_policy: TaskHomePolicy::Preserve,
                    });
                    let clock: Rc<dyn Clock> = PausedClock::new();
                    let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                    let label = EnvLabel::new("health").unwrap();
                    let spec = ResolvedEnvironmentSpec {
                        image_platform: None,
                        accelerators: Default::default(),
                        image: "fixture".into(),
                        workdir: "/agent".into(),
                        environment: BTreeMap::new(),
                        secret_environment: BTreeMap::new(),
                        network_lease: "unrestricted".into(),
                        user: None,
                        cpus: None,
                        memory_bytes: None,
                        workspace: None,
                    };
                    let factory = EvalTaskFactory::new(mechanism.clone());
                    let prepared = factory
                        .admit(TaskAdmissionRequest {
                            source_install: None,
                            topology: None,
                            spec: &spec,
                            label: &label,
                            task_id: "health",
                            execution: None,
                            role: TaskRole::Agent,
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
                    mechanism.push_command(FakeCommand {
                        exit_code: first_code,
                        omit_terminal,
                        is_held,
                        ..Default::default()
                    });
                    mechanism.push_command(FakeCommand::default());
                    let environment = readiness(retries);
                    // Harbor EnvironmentConfig ignores extra `user`; readiness
                    // retains the image user, not the Agent phase's user overlay.
                    assert_eq!(environment.user(), None);
                    let started_ns = clock.now_ns();
                    let result = run(&opened.task, &clock, Some(&environment), &BTreeMap::new()).await;
                    assert_eq!(result.is_ok(), succeeds, "{result:?}");
                    let elapsed_ns = clock.now_ns() - started_ns;
                    if is_held {
                        assert!(elapsed_ns >= 10_000_000);
                    } else if first_code == 1 {
                        assert!(elapsed_ns >= 1_000);
                    }
                    let commands = mechanism.commands();
                    assert_eq!(commands.len(), count);
                    for command in commands {
                        assert_eq!(command.purpose, CommandPurpose::Harness);
                        assert_eq!(command.uid, 0);
                        assert_eq!(command.cwd, "/health");
                        assert_eq!(command.environment["LAYER"], "baseline");
                        assert_eq!(command.environment["IMAGE_ONLY"], "retained");
                        assert!(!command.environment.contains_key("AGENT_ONLY"));
                        assert_eq!(&command.argv[..2], ["/bin/bash", "-c"]);
                    }
                    let _ = opened.guard.close().await;
                    reaper.drain().await;
                }
            })
            .await;
    }
}
