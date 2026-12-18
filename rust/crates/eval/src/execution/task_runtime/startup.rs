// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One topology startup runner over the ordinary framed command/transfer runtime.

use std::{collections::BTreeMap, rc::Rc, sync::Arc, time::Duration};

use crate::model::wire::task::protocol::{
    CommandPurpose, InstallRequest, MemberKind, TransferMember,
};
use crate::model::wire::task::runtime::{CommandState, TaskCommand, TaskRuntimeError};
use crate::model::wire::task::topology::{
    ServiceActivation, TaskStartupPlan, TaskStartupStep, parse_service_activation,
};
use aiperf_core::clock::Clock;
use sha2::{Digest, Sha256};

use super::{TaskRuntime, TaskTopologyRequest};
use crate::execution::Deadline;

pub(super) async fn run(
    runtime: &TaskRuntime,
    source: &TaskTopologyRequest,
    plan: TaskStartupPlan,
    clock: &Rc<dyn Clock>,
    provision: &Deadline,
) -> Result<(ServiceActivation, Deadline), TaskRuntimeError> {
    source.validate()?;
    let mut provision = provision.clone();
    let owner = runtime.command_context()?.clone();
    let mut activation = None;
    for step in plan.steps {
        provision
            .remaining()
            .map_err(|_| TaskRuntimeError::ProvisionExpired)?;
        match step {
            TaskStartupStep::InstallEnvironment { destination } => {
                runtime
                    .install_source_archive(
                        source.environment_archive.clone(),
                        &destination,
                        &owner,
                        &provision,
                    )
                    .await?;
            }
            TaskStartupStep::InstallFile {
                destination,
                bytes,
                mode,
            } => {
                install_file(runtime, &destination, Arc::from(bytes), mode, &provision).await?;
            }
            TaskStartupStep::BeginReadiness {
                timeout: Some(timeout),
            } => {
                provision = Deadline::from_timeout(
                    clock.clone(),
                    timeout.min(
                        provision
                            .remaining()
                            .map_err(|_| TaskRuntimeError::ProvisionExpired)?,
                    ),
                );
            }
            TaskStartupStep::BeginReadiness { timeout: None } => {}
            TaskStartupStep::Run {
                argv,
                environment,
                timeout,
            } => {
                let (code, _, _) =
                    execute(runtime, argv, environment, clock, timeout, &provision).await?;
                if code != 0 {
                    return Err(TaskRuntimeError::Transport);
                }
            }
            TaskStartupStep::Poll {
                argv,
                environment,
                interval,
                timeout,
            } => {
                let deadline = Deadline::from_timeout(
                    clock.clone(),
                    timeout.min(
                        provision
                            .remaining()
                            .map_err(|_| TaskRuntimeError::ProvisionExpired)?,
                    ),
                );
                loop {
                    let (code, _, _) = execute(
                        runtime,
                        argv.clone(),
                        environment.clone(),
                        clock,
                        deadline
                            .remaining()
                            .map_err(|_| TaskRuntimeError::ProvisionExpired)?,
                        &deadline,
                    )
                    .await?;
                    if code == 0 {
                        break;
                    }
                    let remaining = deadline
                        .remaining()
                        .map_err(|_| TaskRuntimeError::ProvisionExpired)?;
                    clock.clone().sleep(nanos(interval.min(remaining))).await;
                }
            }
            TaskStartupStep::ObserveService {
                service,
                argv,
                output_path,
                environment,
                timeout,
            } => {
                let (code, _, _) =
                    execute(runtime, argv, environment, clock, timeout, &provision).await?;
                if code != 0 {
                    return Err(TaskRuntimeError::Protocol);
                }
                if activation.is_some() {
                    return Err(TaskRuntimeError::Identity);
                }
                let output = export_observation(runtime, &output_path, &provision).await?;
                activation = Some(
                    parse_service_activation(&service, &output)
                        .map_err(|_| TaskRuntimeError::Identity)?,
                );
            }
        }
    }
    provision
        .remaining()
        .map_err(|_| TaskRuntimeError::ProvisionExpired)?;
    Ok((activation.ok_or(TaskRuntimeError::Identity)?, provision))
}

async fn export_observation(
    runtime: &TaskRuntime,
    path: &str,
    deadline: &Deadline,
) -> Result<Vec<u8>, TaskRuntimeError> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (root, name) = path.rsplit_once('/').ok_or(TaskRuntimeError::Admission)?;
    let file = tempfile::tempfile().map_err(|_| TaskRuntimeError::Transport)?;
    let reader = file.try_clone().map_err(|_| TaskRuntimeError::Transport)?;
    let mut output = tokio::fs::File::from_std(file);
    let receipt = runtime
        .export(
            crate::model::wire::task::protocol::ExportRequest {
                exclude: Vec::new(),
                root: root.into(),
                paths: vec![name.into()],
                max_bytes: u64::MAX,
            },
            Box::new(
                output
                    .try_clone()
                    .await
                    .map_err(|_| TaskRuntimeError::Transport)?,
            ),
            deadline,
        )
        .await?;
    output
        .flush()
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    if receipt.members().len() != 1 || receipt.members()[0].kind != MemberKind::File {
        return Err(TaskRuntimeError::Protocol);
    }
    let mut reader = tokio::fs::File::from_std(reader);
    tokio::io::AsyncSeekExt::rewind(&mut reader)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    Ok(bytes)
}

pub(super) async fn install_file(
    runtime: &TaskRuntime,
    destination: &str,
    bytes: Arc<[u8]>,
    mode: u32,
    deadline: &Deadline,
) -> Result<(), TaskRuntimeError> {
    let (root, name) = destination
        .rsplit_once('/')
        .ok_or(TaskRuntimeError::Admission)?;
    let owner = runtime.command_context()?;
    let request = InstallRequest {
        replace_directories: Vec::new(),
        root: if root.is_empty() {
            "/".into()
        } else {
            root.into()
        },
        uid: owner.uid,
        gid: owner.gid,
        members: vec![TransferMember {
            path: name.into(),
            kind: MemberKind::File,
            mode,
            length: bytes.len() as u64,
            sha256: Sha256::digest(&bytes).into(),
        }],
    };
    runtime
        .install(request, Box::new(std::io::Cursor::new(bytes)), deadline)
        .await?;
    Ok(())
}

async fn execute(
    runtime: &TaskRuntime,
    argv: Vec<String>,
    environment: BTreeMap<String, String>,
    clock: &Rc<dyn Clock>,
    timeout: Duration,
    provision: &Deadline,
) -> Result<(i32, Vec<u8>, bool), TaskRuntimeError> {
    let timeout = timeout.min(
        provision
            .remaining()
            .map_err(|_| TaskRuntimeError::ProvisionExpired)?,
    );
    let deadline = Deadline::from_timeout(clock.clone(), timeout);
    let context = runtime.command_context()?;
    let mut effective_environment = context.environment.clone();
    effective_environment.extend(environment);
    let command = TaskCommand {
        purpose: CommandPurpose::Harness,
        argv,
        cwd: context.cwd.clone(),
        environment: effective_environment,
        uid: context.uid,
        gid: context.gid,
        groups: context.groups.clone(),
        stdin: vec![],
        lifetime: Some(timeout),
    };
    let mut session = runtime.start(command, &deadline).await?;
    loop {
        let observation = session
            .observe(Duration::from_secs(60).min(timeout))
            .await?;
        match observation.state {
            CommandState::Exited { exit_code } => {
                return Ok((exit_code, observation.stdout, observation.is_truncated));
            }
            CommandState::Settled { .. } => return Err(TaskRuntimeError::ProvisionExpired),
            CommandState::Running if deadline.remaining().is_err() => {
                session.settle(Duration::from_secs(60)).await?;
                return Err(TaskRuntimeError::ProvisionExpired);
            }
            CommandState::Running => {}
        }
    }
}

fn nanos(duration: Duration) -> i64 {
    i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task_runtime::{
        EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest, TaskContextRequest, TaskHomePolicy,
        TaskUserResolution,
        test_support::{FakeCommand, FakeMechanism},
    };
    use crate::model::wire::plan::{ComposeProjectPlan, ComposeServiceName};
    use crate::model::wire::task::runtime::TaskRole;
    use crate::model::wire::task::topology::{
        ComposeMainSource, ComposeNetworkPolicy, HarborComposeTopology,
    };
    use aiperf_core::clock::SimClock;
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_workloads::agent::api::environment::{
        EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
    };

    #[tokio::test(flavor = "current_thread")]
    async fn topology_whole_start_clock_budget_is_shared_and_readiness_only_tightens() {
        use aiperf_core::clock::SimClock;
        for (up_seconds, ready_seconds, cap, succeeds) in [
            (200, 0, None, true),
            (401, 0, None, false),
            (121, 0, Some(Duration::from_secs(120)), false),
            (100, 0, Some(Duration::from_secs(120)), true),
            (0, 200, None, true),
            (200, 201, None, false),
            (100, 21, Some(Duration::from_secs(120)), false),
        ] {
            tokio::task::LocalSet::new().run_until(async {
                let simulated = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = simulated.clone();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let archive: Arc<[u8]> = Arc::from(tar::Builder::new(Vec::new()).into_inner().unwrap());
                let topology = TaskTopologyRequest {
                    topology: HarborComposeTopology {
                        project: ComposeProjectPlan {
                            definition_path: "environment/docker-compose.yaml".into(),
                            services: std::collections::BTreeSet::from([ComposeServiceName::main()]),
                            build_timeout: Duration::from_secs(600), startup_timeout: cap,
                        },
                        compose_file: Some(b"services: {}".to_vec()), extra_overlays: vec![],
                        main_source: ComposeMainSource::Build, storage_mb: None,
                        environment_archive_digest: ArtifactDigest::from_bytes(&archive),
                        writable_mount_targets: vec![], network: ComposeNetworkPolicy::Public,
                    }, environment_archive: archive,
                };
                let mechanism = Rc::new(FakeMechanism::new());
                mechanism.set_command_context_base(TaskContextRequest {
                    user: TaskUserResolution::Lookup("root".into()), cwd: "/".into(),
                    environment: BTreeMap::new(), home_policy: TaskHomePolicy::Preserve,
                });
                let output_path = "/harbor/inspect.json";
                mechanism.set_export_file(output_path.into(), serde_json::to_vec(&serde_json::json!({
                    "Id":"a".repeat(64), "Image":format!("sha256:{}", "b".repeat(64)),
                    "Config":{"Image":"built-main", "User":"", "Env":[], "WorkingDir":"/workspace"},
                    "State":{"Running":true,"Status":"running","StartedAt":"2026-10-19T00:00:00Z"},
                    "RestartCount":0,"Mounts":[],
                })).unwrap());
                let command = |name: &str| TaskStartupStep::Run {
                    argv: vec![name.into()], environment: BTreeMap::new(), timeout: Duration::from_secs(600),
                };
                mechanism.set_startup_plan(TaskStartupPlan { steps: vec![
                    command("build"), TaskStartupStep::BeginReadiness { timeout: cap }, command("up"),
                    TaskStartupStep::Poll { argv:vec!["ready".into()], environment:BTreeMap::new(),
                        interval:Duration::from_secs(1), timeout:Duration::from_secs(600) },
                    TaskStartupStep::ObserveService { service:"main".into(), argv:vec!["inspect".into()],
                        output_path:output_path.into(), environment:BTreeMap::new(), timeout:Duration::from_secs(600) },
                ] });
                mechanism.push_command(FakeCommand { is_held: true, ..Default::default() });
                mechanism.push_command(FakeCommand { is_held: true, ..Default::default() });
                mechanism.push_command(FakeCommand { is_held: ready_seconds > 0, ..Default::default() });
                mechanism.push_command(FakeCommand::default());
                let label = EnvLabel::new("topology-clock").unwrap();
                let spec = ResolvedEnvironmentSpec {
                    image_platform:None, accelerators:Default::default(), image:"topology-source".into(),
                    workdir:"/workspace".into(), environment:BTreeMap::new(), secret_environment:BTreeMap::new(),
                    network_lease:"unrestricted".into(), user:None, cpus:None, memory_bytes:None, workspace:None,
                };
                let factory = EvalTaskFactory::new(mechanism.clone());
                let prepared = factory.admit(TaskAdmissionRequest { source_install:None, topology:Some(&topology),
                    spec:&spec,label:&label,task_id:"topology-clock",execution:None,role:TaskRole::Agent }).unwrap();
                let opening = factory.open_task(&prepared, EnvironmentOpenContext {
                    reaper:&reaper,clock:&clock,label:&label,agent_deadline:None,
                }, OpenTaskBudget::ReadyV2 {
                    admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(2000)),
                    provision_timeout: Duration::from_secs(2000),
                });
                let advancing = async {
                    for (count, seconds) in [(1, 200), (2, 200 + up_seconds)] {
                        while mechanism.commands().len() < count { tokio::task::yield_now().await; }
                        simulated.advance_to(Duration::from_secs(seconds).as_nanos() as i64);
                        mechanism.release();
                    }
                    if ready_seconds > 0 {
                        while mechanism.commands().len() < 3 { tokio::task::yield_now().await; }
                        simulated.advance_to(Duration::from_secs(200 + up_seconds + ready_seconds).as_nanos() as i64);
                        mechanism.release();
                    }
                };
                let (result, ()) = tokio::join!(opening, advancing);
                assert_eq!(result.is_ok(), succeeds, "up={up_seconds} ready={ready_seconds} cap={cap:?}");
                let commands = mechanism.commands();
                assert_eq!(commands[0].argv, ["build"]);
                assert_eq!(commands[1].argv, ["up"]);
                if let Ok(opened) = result {
                    assert_eq!(opened.task.identity().container, "main");
                    opened.guard.close().await.unwrap();
                } else {
                    assert!(matches!(result, Err(TaskRuntimeError::ProvisionExpired)));
                    assert_eq!(commands.len(), if ready_seconds > 0 { 3 } else { 2 }, "no identity probe after deadline");
                }
                reaper.drain().await;
                assert_eq!(mechanism.deletes(), 1, "timeout retains cleanup custody");
            }).await;
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn topology_factory_stages_all_source_and_activates_only_after_verified_observation() {
        let simulated = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = simulated.clone();
        tokio::task::LocalSet::new().run_until(async move {
            let mut archive = tar::Builder::new(Vec::new());
            let mut header = tar::Header::new_gnu();
            header.set_size(8); header.set_mode(0o755); header.set_cksum();
            archive.append_data(&mut header, "tool", &b"captured"[..]).unwrap();
            let archive: Arc<[u8]> = Arc::from(archive.into_inner().unwrap());
            let topology = TaskTopologyRequest {
                topology: HarborComposeTopology {
                    project: ComposeProjectPlan { definition_path: "environment/docker-compose.yaml".into(), services: std::collections::BTreeSet::from([ComposeServiceName::main()]), build_timeout: Duration::from_secs(10), startup_timeout: Some(Duration::from_secs(10)) },
                    compose_file: Some(b"services: {}".to_vec()), extra_overlays: vec![], main_source: ComposeMainSource::Build, storage_mb: None, environment_archive_digest: ArtifactDigest::from_bytes(&archive), writable_mount_targets: vec![], network: ComposeNetworkPolicy::Public,
                }, environment_archive: archive,
            };
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_command_context_base(TaskContextRequest { user: TaskUserResolution::Lookup("root".into()), cwd: "/".into(), environment: BTreeMap::new(), home_policy: TaskHomePolicy::Preserve });
            let output_path = "/harbor/inspect.json";
            let inspect = serde_json::to_vec(&serde_json::json!({
                "Id": "a".repeat(64), "Image": format!("sha256:{}", "b".repeat(64)),
                "Config": {"Image":"built-main", "User":"", "Env":["A=literal"], "WorkingDir":"/workspace"},
                "State":{"Running":true,"Status":"running","StartedAt":"2026-10-19T00:00:00Z"}, "RestartCount":0,
                "Mounts": [],
            })).unwrap();
            mechanism.set_export_file(output_path.into(), inspect);
            mechanism.set_startup_plan(TaskStartupPlan { steps: vec![
                TaskStartupStep::InstallEnvironment { destination: "/harbor/environment".into() },
                TaskStartupStep::Poll { argv: vec!["docker".into(), "info".into()], environment: BTreeMap::new(), interval: Duration::from_micros(1), timeout: Duration::from_secs(10) },
                TaskStartupStep::ObserveService { service:"main".into(), argv:vec!["inspect".into()], output_path:output_path.into(), environment:BTreeMap::new(), timeout:Duration::from_secs(10) },
            ] });
            mechanism.push_command(FakeCommand { exit_code:1, ..Default::default() });
            mechanism.push_command(FakeCommand::default());
            mechanism.push_command(FakeCommand::default());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("topology").unwrap();
            let spec = ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(), image:"topology-source".into(), workdir:"/workspace".into(), environment:BTreeMap::new(),secret_environment:BTreeMap::new(),network_lease:"unrestricted".into(),user:None,cpus:None,memory_bytes:None,workspace:None };
            let root = tempfile::tempdir().unwrap();
            let directory = std::fs::File::open(root.path()).unwrap();
            let execution = crate::model::wire::task::runtime::TrialExecutionContext { profile: "model".into(), task: "topology".into(), repetition_index: 0, trial: 0, generation: 1 };
            let recorder = if cfg!(unix) { Some(crate::execution::task_custody::recording::TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Agent).unwrap()) } else { None };
            let has_activated = Rc::new(std::cell::Cell::new(false));
            if let Some(recorder) = &recorder { recorder.set_after_append_hook({ let mechanism = mechanism.clone(); let has_activated = has_activated.clone(); move |event| {
                if let crate::model::wire::task::resource_custody::TaskResourceCustodyEventV1::Activated { ordinal, identity } = event {
                    assert_eq!(*ordinal, 0);
                    assert_eq!(identity.task_id, "topology");
                    assert_eq!(identity.generation, "fake-generation-1");
                    assert_eq!(identity.container, "main");
                    assert_eq!(identity.container_generation.as_deref(), Some("a".repeat(64).as_str()));
                    assert_eq!(mechanism.contexts(), 1);
                    assert!(!has_activated.replace(true));
                }
            }}).unwrap(); }
            let factory = EvalTaskFactory::new(mechanism.clone());
            let factory = if let Some(recorder) = &recorder { factory.with_resource_custody(recorder.clone()) } else { factory };
            let prepared = factory.admit(TaskAdmissionRequest { source_install: None, topology:Some(&topology),spec:&spec,label:&label,task_id:"topology",execution:Some(&execution),role:TaskRole::Agent }).unwrap();
            let opening = factory.open_task(&prepared, EnvironmentOpenContext { reaper:&reaper,clock:&clock,label:&label,agent_deadline:None },OpenTaskBudget::CurrentV1(Deadline::from_timeout(clock.clone(),Duration::from_secs(10))));
            tokio::pin!(opening);
            // Advance only the readiness retry, not protocol deadlines while
            // archive work is still pending on its blocking owner.
            let advance_retry = async {
                while simulated.next_event_time() != Some(1_000) {
                    tokio::task::yield_now().await;
                }
                simulated.advance_to(1_000);
            };
            let mut opened = tokio::select! {
                biased;
                result = &mut opening => panic!("readiness completed before its retry timer: {:?}", result.err()),
                () = advance_retry => opening.await.unwrap(),
            };
            assert_eq!(opened.task.identity().container,"main");
            assert_eq!(opened.task.identity().container_generation.as_deref(),Some("a".repeat(64).as_str()));
            assert!(opened.task.bootstrap().is_some());
            assert_eq!(mechanism.commands().len(),3);
            assert_eq!(clock.now_ns(), 1_000, "only the failed readiness poll advances time");
            let installs = mechanism.installs();
            assert_eq!(installs.len(),1);
            assert_eq!(installs[0].0.members[0].path,"environment/tool");
            assert_eq!(installs[0].1,b"captured");
            assert_eq!(mechanism.contexts(), 2);
            let activated_identity = opened.task.identity();
            if recorder.is_some() { assert!(has_activated.get()); }
            let old_bootstrap = opened.task.bootstrap().unwrap();
            let stale_bootstrap_command = old_bootstrap.command(CommandPurpose::Harness, vec!["stale".into()]).unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            let boundary = opened.task.quiesce_agent(&limit).await.unwrap();
            let next = opened.windows.advance(boundary, crate::execution::task_runtime::TaskWindowInputs::default(), &limit).await.unwrap();
            assert_eq!(next.identity(), activated_identity);
            assert!(opened.task.bootstrap().is_none());
            assert!(matches!(old_bootstrap.command_context(), Err(TaskRuntimeError::Closed)));
            assert!(matches!(old_bootstrap.start(stale_bootstrap_command, &limit).await, Err(TaskRuntimeError::Closed)));
            let next_bootstrap = next.bootstrap().unwrap();
            assert_eq!(next_bootstrap.identity(), old_bootstrap.identity());
            let command = next_bootstrap.command(CommandPurpose::Harness, vec!["next-bootstrap".into()]).unwrap();
            let mut observer = next_bootstrap.start(command, &limit).await.unwrap();
            assert!(matches!(observer.observe(Duration::from_secs(1)).await.unwrap().state, CommandState::Exited { exit_code: 0 }));
            next.activate_agent(None).unwrap();
            let command = next.command(CommandPurpose::Agent, vec!["next-agent".into()]).unwrap();
            let mut observer = next.start(command, &limit).await.unwrap();
            assert!(matches!(observer.observe(Duration::from_secs(1)).await.unwrap().state, CommandState::Exited { exit_code: 0 }));
            assert_eq!(mechanism.creates(), 1);
            assert_eq!(mechanism.commands().len(), 5);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(mechanism.deleted_targets(), vec![activated_identity]);
            if let Some(recorder) = recorder {
                let snapshot = recorder.snapshot().unwrap();
                assert_eq!(snapshot.prefix.records, 6);
                assert_eq!(snapshot.history.unresolved_resources().count(), 0);
            }
        }).await;
    }
}
