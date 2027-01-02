// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scripted effect transport beneath the real factory, deframer and task runtime.

mod artifact_restore;
mod native_restore;

use super::{FakeContainer, FakeContainerRuntime, FakeContainerState, FakeOperation};
use crate::execution::task_runtime::{
    HelperTransport, LocalBoxFuture, PreparedTaskOpen, TaskAdmissionRequest, TaskContextRequest,
    TaskHomePolicy, TaskMechanism, TaskUserResolution,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperExit, HelperMode, OwnedTaskIdentity, TargetObservation,
    TaskCommandContext, TaskPathProtections, TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use std::{rc::Rc, sync::Arc};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub(super) struct FakeTaskMechanism {
    pub state: Arc<FakeContainerState>,
    pub clock: Rc<dyn Clock>,
}

impl TaskMechanism for FakeTaskMechanism {
    fn supports_agent_protocol(&self) -> bool {
        self.state.supports_agent_protocol()
    }

    /// The scripted container exposes the same concrete container-generation
    /// identity the Docker backend does, so keyed capture is admitted.
    fn admits_keyed_capture(&self) -> bool {
        true
    }

    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        let spec = request.spec;
        #[cfg(any(test, feature = "test-util"))]
        if let Some(execution) = request.execution {
            self.state
                .lock()
                .executions
                .push((execution.clone(), request.role));
        }
        let user = if spec.user.as_deref() == Some("grader-only") {
            let inner = self.state.lock();
            if !inner
                .store
                .images
                .get(&spec.image)
                .is_some_and(|(task, _)| task == "grader")
            {
                return Err(TaskRuntimeError::Admission);
            }
            resolve("1001")?
        } else {
            resolve(spec.user.as_deref().unwrap_or("0"))?
        };
        let environment = spec.environment.clone();
        let context = TaskCommandContext {
            cwd: spec.workdir.clone(),
            environment,
            uid: user.uid,
            gid: user.gid,
            groups: user.groups,
        };
        let identity = OwnedTaskIdentity {
            task_id: request.task_id.into(),
            backend: crate::docker::task_mechanism::DOCKER_TASK_BACKEND.into(),
            site: "scripted-image-store".into(),
            resource: format!("fake-{}", request.task_id),
            generation: String::new(),
            container_generation: None,
            container: "main".into(),
            image: spec.image.clone(),
        };
        Ok(PreparedTaskOpen {
            source_install: None,
            topology: None,
            identity,
            role: request.role,
            inputs: Default::default(),
            provider: Rc::new((
                context,
                match spec.network_lease.as_str() {
                    // This fixture models Docker's concrete network attachment;
                    // the shared engine supplies the provider-neutral policy.
                    "unrestricted" => crate::docker::PUBLIC_NETWORK_LEASE.to_owned(),
                    lease => lease.to_owned(),
                },
            )),
        })
    }
    /// The scripted helper identity is recognized only by this effect transport;
    /// it is never executed as a host path or used as a real-provider fallback.
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        let inner = self.state.lock();
        let recreated = inner
            .recreations
            .get(&target.resource)
            .copied()
            .unwrap_or(0);
        let current_generation = if recreated == 0 {
            target.task_id.clone()
        } else {
            format!("{}#r{recreated}", target.task_id)
        };
        if target.generation != current_generation
            || !inner.containers.contains_key(&target.resource)
        {
            return Err(TaskRuntimeError::Identity);
        }
        let mut protections = TaskPathProtections::scripted_fake();
        protections.command_authority = Some(artifact_restore::HELPER.into());
        protections
            .protected_leaves
            .push(artifact_restore::HELPER.into());
        Ok(protections)
    }
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let (context, network) = open
                .provider
                .downcast_ref::<(TaskCommandContext, String)>()
                .ok_or(TaskRuntimeError::Admission)?;
            #[cfg(any(test, feature = "test-util"))]
            let mut parked_throttle = None;
            let result = {
                let mut inner = self.state.lock();
                let (task, files) = inner
                    .store
                    .images
                    .get(&open.identity.image)
                    .cloned()
                    .ok_or(TaskRuntimeError::Admission)?;
                inner.log.push(format!("create:{task}:{network}"));
                if inner.faulted(&task, FakeOperation::AdmissionCapacity) {
                    return Err(TaskRuntimeError::DefiniteCreateRejection);
                }
                if inner.faulted(&task, FakeOperation::AdmissionRefused) {
                    return Err(TaskRuntimeError::PermanentCreateRejection);
                }
                if open.role == crate::model::wire::task::runtime::TaskRole::Verifier
                    && inner.faulted(&task, FakeOperation::VerifierAdmissionThrottle)
                {
                    #[cfg(any(test, feature = "test-util"))]
                    {
                        parked_throttle = inner.parked_throttle.take();
                    }
                    Err(TaskRuntimeError::CreateThrottled)
                } else {
                    let ambiguous = inner.faulted(&task, FakeOperation::AmbiguousCreate);
                    if inner.faulted(&task, FakeOperation::Create) {
                        return Err(TaskRuntimeError::Transport);
                    }
                    #[cfg(test)]
                    {
                        inner.setup_elapsed_ns += inner.create_advance_ns;
                    }
                    #[cfg(test)]
                    let artifact_links = inner
                        .artifact_link_fixtures
                        .get(&task)
                        .cloned()
                        .unwrap_or_default();
                    #[cfg(test)]
                    let expected_artifact_links =
                        inner.verifier_link_expectations.get(&task).cloned();
                    inner.containers.insert(
                        open.identity.resource.clone(),
                        FakeContainer {
                            #[cfg(test)]
                            artifact_links,
                            #[cfg(test)]
                            expected_artifact_links,
                            task,
                            network: network.clone(),
                            base: files.clone(),
                            expected: files
                                .get("/tests/fake-expect.json")
                                .and_then(|bytes| serde_json::from_str(bytes).ok()),
                            files,
                            ..Default::default()
                        },
                    );
                    if ambiguous {
                        return Err(TaskRuntimeError::Transport);
                    }
                    let mut identity = open.identity.clone();
                    identity.generation = identity.task_id.clone();
                    Ok(TargetObservation {
                        identity,
                        is_ready: true,
                        is_admitted: true,
                        context: Some(context.clone()),
                        restart: None,
                        recreate: None,
                    })
                }
            };
            // End the lock's lexical scope before the test-only milestone wait.
            #[cfg(any(test, feature = "test-util"))]
            if let Some((parked, release)) = parked_throttle {
                let _ = parked.send(());
                let _ = release.await;
            }
            result
        })
    }
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            #[cfg(any(test, feature = "test-util"))]
            {
                let gate = self.state.lock().held_inspection.take();
                if let Some((entered, held)) = gate {
                    let _ = entered.send(());
                    held.await.map_err(|_| TaskRuntimeError::Transport)?;
                    self.state
                        .lock()
                        .log
                        .push("held-inspection:released".into());
                }
            }
            let inner = self.state.lock();
            let recreated = inner
                .recreations
                .get(&target.resource)
                .copied()
                .unwrap_or(0);
            let current_generation = if recreated == 0 {
                target.task_id.clone()
            } else {
                format!("{}#r{recreated}", target.task_id)
            };
            if !inner.containers.contains_key(&target.resource) {
                return Err(TaskRuntimeError::Identity);
            }
            if target.generation == current_generation {
                return Ok(TargetObservation {
                    identity: target.clone(),
                    is_ready: true,
                    is_admitted: true,
                    context: None,
                    restart: None,
                    recreate: None,
                });
            }
            // A followed recreate: the stored generation moved past the
            // target's pin; re-resolve and report the transition.
            let mut identity = target.clone();
            let transition = crate::model::wire::task::runtime::RecreateTransition {
                previous_identity: target.clone(),
                previous_image_id: identity.image.clone(),
                observed_image_id: identity.image.clone(),
                previous_generation_retired: true,
                previous_generation_absent: true,
                previous_started_at: "t0".into(),
                observed_started_at: format!("t{recreated}"),
                previous_restart_count: 0,
                observed_restart_count: 0,
            };
            identity.generation = current_generation;
            Ok(TargetObservation {
                identity,
                is_ready: true,
                is_admitted: true,
                context: None,
                restart: None,
                recreate: Some(transition),
            })
        })
    }
    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async move {
            self.inspect(target).await?;
            // Scripted images model files, not an OS image configuration. Their
            // explicit command defaults are root, '/', and an empty environment.
            Ok(TaskContextRequest {
                user: TaskUserResolution::Lookup("0".into()),
                cwd: "/".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            })
        })
    }
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let mut inner = self.state.lock();
            let recreated = inner
                .recreations
                .get(&target.resource)
                .copied()
                .unwrap_or(0);
            let current_generation = if recreated == 0 {
                target.task_id.clone()
            } else {
                format!("{}#r{recreated}", target.task_id)
            };
            // Predecessors (earlier generations of the recreate lineage) are
            // deleted by ID at cleanup; they are never name-resolved.
            let is_predecessor = target.generation == target.task_id
                || (1..=recreated).any(|n| target.generation == format!("{}#r{n}", target.task_id));
            if !target.generation.is_empty()
                && target.generation != current_generation
                && !is_predecessor
            {
                return Err(TaskRuntimeError::Identity);
            }
            let task = inner
                .containers
                .get(&target.resource)
                .map(|container| container.task.clone());
            if task
                .as_ref()
                .is_some_and(|task| inner.faulted(task, FakeOperation::DeleteRefused))
            {
                return Err(TaskRuntimeError::Admission);
            }
            if task.is_some_and(|task| inner.faulted(&task, FakeOperation::Delete)) {
                return Err(TaskRuntimeError::Transport);
            }
            if let Some(container) = inner.containers.remove(&target.resource) {
                #[cfg(any(test, feature = "test-util"))]
                inner.log.push(format!("delete:{}", container.task));
                #[cfg(not(any(test, feature = "test-util")))]
                let _ = container;
            }
            Ok(DeletionObservation { is_absent: true })
        })
    }
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        _mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        Box::pin(async move {
            self.inspect(target).await?;
            let (client, server) = tokio::io::duplex(128 * 1024);
            let (output, input) = tokio::io::split(client);
            let state = self.state.clone();
            let target = target.clone();
            let clock = self.clock.clone();
            let (sent, received) = tokio::sync::oneshot::channel();
            let task = tokio::task::spawn_local(async move {
                let result = serve(state, target, clock, server).await;
                let _ = sent.send(result);
            });
            Ok(HelperTransport {
                input: Box::new(input),
                output: Box::new(output),
                stderr: Box::new(tokio::io::empty()),
                completion: Box::pin(async move {
                    received.await.map_err(|_| TaskRuntimeError::Transport)?
                }),
                custody: Box::new(Custody(task)),
            })
        })
    }
}
struct Custody(tokio::task::JoinHandle<()>);
impl Drop for Custody {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn read(
    input: &mut (impl tokio::io::AsyncRead + Unpin),
) -> Result<crate::model::wire::task::protocol::Frame, TaskRuntimeError> {
    let mut header = [0; 5];
    input
        .read_exact(&mut header)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let (kind, length) = crate::model::wire::task::protocol::decode_header(header)
        .map_err(|_| TaskRuntimeError::Protocol)?;
    let mut payload = vec![0; length];
    input
        .read_exact(&mut payload)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    Ok(crate::model::wire::task::protocol::Frame { kind, payload })
}
async fn write(
    output: &mut (impl tokio::io::AsyncWrite + Unpin),
    kind: crate::model::wire::task::protocol::FrameKind,
    payload: &[u8],
) -> Result<(), TaskRuntimeError> {
    let mut bytes = Vec::new();
    crate::model::wire::task::protocol::write_frame(&mut bytes, kind, payload)
        .map_err(|_| TaskRuntimeError::Protocol)?;
    output
        .write_all(&bytes)
        .await
        .map_err(|_| TaskRuntimeError::Transport)
}

// Effect dispatch is below the real shared SessionValidator. It never constructs
// runtime authority tokens or replaces the runtime's command/phase state machine.
async fn serve(
    state: Arc<FakeContainerState>,
    target: OwnedTaskIdentity,
    clock: Rc<dyn Clock>,
    stream: tokio::io::DuplexStream,
) -> Result<HelperExit, TaskRuntimeError> {
    use crate::model::wire::task::protocol::{
        self as task_protocol, CommandRequest, ExportRequest, FrameKind, InstallRequest,
        ResolveRequest, StartedIdentity,
    };
    let (mut input, mut output) = tokio::io::split(stream);
    let first = read(&mut input).await?;
    match first.kind {
        FrameKind::Start => {
            let request = protocol(CommandRequest::decode(&first.payload))?;
            if request.task != target.task_id {
                return Err(TaskRuntimeError::Identity);
            }
            let started = StartedIdentity {
                task: request.task.clone(),
                command: request.command.clone(),
                supervisor_pid: 10,
                supervisor_start: 100,
                leader_pid: 11,
                leader_start: 101,
            };
            write(
                &mut output,
                FrameKind::Started,
                &protocol(started.encode())?,
            )
            .await?;
            #[cfg(any(test, feature = "test-util"))]
            if request.purpose == task_protocol::CommandPurpose::Agent {
                let transcript = {
                    let mut inner = state.lock();
                    match inner.agent_protocol.as_mut() {
                        Some(script) if script.argv == request.argv => {
                            if script.starts != 0 {
                                return Err(TaskRuntimeError::Protocol);
                            }
                            script.starts += 1;
                            Some(script.stdout.clone())
                        }
                        _ => None,
                    }
                };
                if let Some(stdout) = transcript {
                    return serve_agent_protocol(&state, &clock, &stdout, &mut input, &mut output)
                        .await;
                }
            }
            let mut stopped = false;
            let mut artifact_input = artifact_restore::is_request(&request)
                .then(tempfile::NamedTempFile::new)
                .transpose()
                .map_err(|_| TaskRuntimeError::Transport)?;
            // Only the exact, bounded collector-script fixture consumes stdin.
            // Other fake commands retain their prior drain-only behavior.
            let mut stdin = (request.purpose == task_protocol::CommandPurpose::Harness
                && request
                    .argv
                    .iter()
                    .map(String::as_str)
                    .eq(["/bin/sh", "-s"]))
            .then(Vec::new);
            loop {
                let frame = read(&mut input).await?;
                match frame.kind {
                    FrameKind::Stdin => {
                        if let Some(spool) = &mut artifact_input {
                            std::io::Write::write_all(spool.as_file_mut(), &frame.payload)
                                .map_err(|_| TaskRuntimeError::Transport)?;
                        }
                        if let Some(bytes) = &mut stdin {
                            if frame.payload.len() <= 512usize.saturating_sub(bytes.len()) {
                                bytes.extend_from_slice(&frame.payload);
                            } else {
                                stdin = None;
                            }
                        }
                    }
                    FrameKind::StdinEof => break,
                    FrameKind::Stop => {
                        stopped = true;
                        break;
                    }
                    _ => return Err(TaskRuntimeError::Protocol),
                }
            }
            #[cfg(any(test, feature = "test-util"))]
            let mut agent_output = {
                let mut inner = state.lock();
                let task = inner
                    .containers
                    .get(&target.resource)
                    .ok_or(TaskRuntimeError::Identity)?
                    .task
                    .clone();
                if request.purpose == task_protocol::CommandPurpose::Agent {
                    inner
                        .agent_output
                        .get_mut(&task)
                        .and_then(|outputs| outputs.pop_front())
                        .unwrap_or_default()
                } else {
                    super::FakeAgentOutput::default()
                }
            };
            #[cfg(any(test, feature = "test-util"))]
            if !stopped && let Some(started) = agent_output.hold_after_started.take() {
                let _ = started.send(());
                if read(&mut input).await?.kind != FrameKind::Stop {
                    return Err(TaskRuntimeError::Protocol);
                }
                stopped = true;
            }
            #[cfg(any(test, feature = "test-util"))]
            if request.purpose == task_protocol::CommandPurpose::Agent && !stopped {
                let started = {
                    let mut inner = state.lock();
                    let container = inner
                        .containers
                        .get(&target.resource)
                        .ok_or(TaskRuntimeError::Identity)?;
                    if inner
                        .blocked_agent
                        .as_ref()
                        .is_some_and(|(task, _)| task == &container.task)
                    {
                        inner.blocked_agent.take().map(|(_, started)| started)
                    } else {
                        None
                    }
                };
                if let Some(started) = started {
                    let _ = started.send(());
                    if read(&mut input).await?.kind != FrameKind::Stop {
                        return Err(TaskRuntimeError::Protocol);
                    }
                    stopped = true;
                }
            }
            if request.purpose == task_protocol::CommandPurpose::Agent && !stopped {
                loop {
                    let blocked = {
                        let inner = state.lock();
                        let container = inner
                            .containers
                            .get(&target.resource)
                            .ok_or(TaskRuntimeError::Identity)?;
                        inner.script.blocked_tasks.contains(&container.task) && !inner.is_released
                    };
                    if !blocked {
                        break;
                    }
                    tokio::select! {
                        frame=read(&mut input)=>{if frame?.kind!=FrameKind::Stop{return Err(TaskRuntimeError::Protocol);}stopped=true;break;},
                        _=clock.clone().sleep(1_000_000)=>{},
                    }
                }
            }
            #[cfg(any(test, feature = "test-util"))]
            if request.purpose == task_protocol::CommandPurpose::Verifier
                && request.argv.as_slice() == crate::runs::trial::verifier_command().as_slice()
                && !stopped
            {
                let started = state.lock().blocked_verifier.take();
                if let Some(started) = started {
                    let _ = started.send(());
                    if read(&mut input).await?.kind != FrameKind::Stop {
                        return Err(TaskRuntimeError::Protocol);
                    }
                    stopped = true;
                }
            }
            if stopped {
                #[cfg(any(test, feature = "test-util"))]
                for (kind, bytes) in [
                    (FrameKind::Stdout, &agent_output.stdout),
                    (FrameKind::Stderr, &agent_output.stderr),
                ] {
                    if let Some(bytes) = bytes {
                        for chunk in bytes.chunks(task_protocol::MAX_FRAME_BYTES) {
                            write(&mut output, kind, chunk).await?;
                        }
                    }
                }
                #[cfg(any(test, feature = "test-util"))]
                if !agent_output.loss.is_empty() {
                    write(
                        &mut output,
                        FrameKind::OutputIncomplete,
                        &protocol(agent_output.loss.encode())?,
                    )
                    .await?;
                }
                write(&mut output, FrameKind::Settled, &137u32.to_be_bytes()).await?;
            } else {
                #[cfg(any(test, feature = "test-util"))]
                let result_pause = {
                    let mut inner = state.lock();
                    let container = inner
                        .containers
                        .get(&target.resource)
                        .ok_or(TaskRuntimeError::Identity)?;
                    if request.purpose == task_protocol::CommandPurpose::Harness
                        && inner.held_harness_result.as_ref().is_some_and(|pause| {
                            pause.task == container.task && pause.argv == request.argv
                        })
                    {
                        inner.held_harness_result.take()
                    } else {
                        None
                    }
                };
                #[cfg(unix)]
                let captured = super::git_replay::capture(&state, &target, &request)?;
                let result = match artifact_input {
                    Some(spool) => artifact_restore::restore(&state, &target, &request, &spool)?,
                    None => {
                        #[cfg(unix)]
                        if let Some(capture) = &captured {
                            crate::execution::contracts::execution::DockerExecOutput::new(
                                capture.exit_code,
                                Vec::new(),
                                capture.stderr.clone(),
                            )
                        } else {
                            run_command(&state, &target, request, stdin.as_deref().unwrap_or(&[]))?
                        }
                        #[cfg(not(unix))]
                        run_command(&state, &target, request, stdin.as_deref().unwrap_or(&[]))?
                    }
                };
                #[cfg(any(test, feature = "test-util"))]
                if let Some(pause) = result_pause {
                    let _ = pause.ready.send(());
                    pause
                        .release
                        .await
                        .map_err(|_| TaskRuntimeError::Transport)?;
                }
                #[cfg(unix)]
                if let Some(capture) = captured {
                    let mut file = tokio::fs::File::from_std(capture.stdout);
                    let mut bytes = vec![0_u8; task_protocol::MAX_FRAME_BYTES];
                    loop {
                        let count = file
                            .read(&mut bytes)
                            .await
                            .map_err(|_| TaskRuntimeError::Transport)?;
                        if count == 0 {
                            break;
                        }
                        write(&mut output, FrameKind::Stdout, &bytes[..count]).await?;
                    }
                }
                let stdout = result.stdout();
                let stderr = result.stderr();
                #[cfg(any(test, feature = "test-util"))]
                let stdout = agent_output.stdout.as_deref().unwrap_or(stdout);
                #[cfg(any(test, feature = "test-util"))]
                let stderr = agent_output.stderr.as_deref().unwrap_or(stderr);
                for chunk in stdout.chunks(task_protocol::MAX_FRAME_BYTES) {
                    write(&mut output, FrameKind::Stdout, chunk).await?;
                }
                for chunk in stderr.chunks(task_protocol::MAX_FRAME_BYTES) {
                    write(&mut output, FrameKind::Stderr, chunk).await?;
                }
                #[cfg(any(test, feature = "test-util"))]
                if !agent_output.loss.is_empty() {
                    write(
                        &mut output,
                        FrameKind::OutputIncomplete,
                        &protocol(agent_output.loss.encode())?,
                    )
                    .await?;
                }
                write(
                    &mut output,
                    FrameKind::Exited,
                    &(result.exit_code() as u32).to_be_bytes(),
                )
                .await?;
            }
        }
        FrameKind::Resolve => {
            let request = protocol(ResolveRequest::decode(&first.payload))?;
            let user = if request.name == "grader-only" {
                let inner = state.lock();
                if !inner
                    .containers
                    .get(&target.resource)
                    .is_some_and(|container| container.task == "grader")
                {
                    return Err(TaskRuntimeError::Admission);
                }
                resolve("1001")?
            } else {
                resolve(&request.name)?
            };
            write(&mut output, FrameKind::Resolved, &protocol(user.encode())?).await?;
        }
        FrameKind::Install | FrameKind::InstallPrivateRoot => {
            let request = protocol(InstallRequest::decode(&first.payload))?;
            if first.kind == FrameKind::InstallPrivateRoot {
                protocol(request.validate_private_root())?;
                let mut inner = state.lock();
                let container = inner
                    .containers
                    .get_mut(&target.resource)
                    .ok_or(TaskRuntimeError::Identity)?;
                let prefix = format!("{}/", request.root);
                if container.artifact_directories.contains(&request.root)
                    || container
                        .files
                        .keys()
                        .chain(container.binary_files.keys())
                        .chain(container.artifact_links.keys())
                        .any(|path| path == &request.root || path.starts_with(&prefix))
                {
                    return Err(TaskRuntimeError::Refused);
                }
                // Synthetic inventory only; real mode/no-follow proof belongs to the helper tests.
                container.artifact_directories.insert(request.root.clone());
            }
            if request.root == crate::runs::trial::fresh_replay::INSTALL_ROOT {
                if first.kind != FrameKind::Install {
                    return Err(TaskRuntimeError::Protocol);
                }
                install_baseline_pack(&state, &target, &request, &mut input).await?;
                write(&mut output, FrameKind::TransferComplete, &[]).await?;
                output
                    .shutdown()
                    .await
                    .map_err(|_| TaskRuntimeError::Transport)?;
                return Ok(HelperExit { is_success: true });
            }
            let total = request.members.iter().try_fold(0u64, |sum, m| {
                sum.checked_add(m.length).ok_or(TaskRuntimeError::Protocol)
            })?;
            if total > 256 * 1024 * 1024 {
                return Err(TaskRuntimeError::Protocol);
            }
            let mut bytes = Vec::new();
            while (bytes.len() as u64) < total {
                let frame = read(&mut input).await?;
                if frame.kind != FrameKind::TransferData {
                    return Err(TaskRuntimeError::Protocol);
                }
                bytes.extend(frame.payload);
            }
            if bytes.len() as u64 != total {
                return Err(TaskRuntimeError::Protocol);
            }
            if read(&mut input).await?.kind != FrameKind::TransferComplete {
                return Err(TaskRuntimeError::Protocol);
            }
            install(&state, &target, &request, &bytes)?;
            if first.kind == FrameKind::InstallPrivateRoot {
                #[cfg(any(test, feature = "test-util"))]
                super::native_archive::seed(&state, &target, &request.root)?;
                write(&mut output, FrameKind::PrivateRootReady, &[]).await?;
                loop {
                    let control = read(&mut input).await?;
                    match control.kind {
                        FrameKind::Export => {
                            let selected = protocol(ExportRequest::decode(&control.payload))?;
                            if selected.root != request.root
                                || selected.paths.is_empty()
                                || selected.paths.iter().any(|path| path == ".")
                            {
                                return Err(TaskRuntimeError::Protocol);
                            }
                            let (members, bytes) = export(&state, &target, &selected)?;
                            #[cfg(any(test, feature = "test-util"))]
                            super::native_archive::exported(&state, &target, &bytes)?;
                            let metadata = native_restore::metadata(
                                &state,
                                &target,
                                &request.root,
                                members,
                                request.uid,
                                request.gid,
                            )?;
                            write(
                                &mut output,
                                FrameKind::PrivateArchiveOmissions,
                                &protocol(task_protocol::encode_private_archive_omissions(&[]))?,
                            )
                            .await?;
                            for chunk in metadata
                                .chunks(8)
                                .chain(metadata.is_empty().then_some(&[][..]))
                            {
                                write(
                                    &mut output,
                                    FrameKind::PrivateArchiveManifest,
                                    &protocol(task_protocol::encode_private_archive_members(
                                        chunk,
                                    ))?,
                                )
                                .await?;
                            }
                            for chunk in bytes.chunks(task_protocol::MAX_FRAME_BYTES) {
                                write(&mut output, FrameKind::TransferData, chunk).await?;
                            }
                            write(&mut output, FrameKind::TransferComplete, &[]).await?;
                        }
                        FrameKind::RestorePrivateRoot => {
                            let restored =
                                native_restore::restore(&state, &target, &request.root, &mut input)
                                    .await?;
                            write(
                                &mut output,
                                if restored {
                                    FrameKind::TransferComplete
                                } else {
                                    FrameKind::Failed
                                },
                                &[],
                            )
                            .await?;
                        }
                        FrameKind::RetirePrivateRoot => {
                            #[cfg(any(test, feature = "test-util"))]
                            if super::native_archive::refuses_retirement(&state, &target)? {
                                return Err(TaskRuntimeError::Uncertain);
                            }
                            let mut inner = state.lock();
                            let container = inner
                                .containers
                                .get_mut(&target.resource)
                                .ok_or(TaskRuntimeError::Identity)?;
                            let prefix = format!("{}/", request.root);
                            container
                                .artifact_directories
                                .retain(|path| path != &request.root && !path.starts_with(&prefix));
                            container.files.retain(|path, _| {
                                path != &request.root && !path.starts_with(&prefix)
                            });
                            container.binary_files.retain(|path, _| {
                                path != &request.root && !path.starts_with(&prefix)
                            });
                            container.artifact_links.retain(|path, _| {
                                path != &request.root && !path.starts_with(&prefix)
                            });
                            container.native_metadata.retain(|path, _| {
                                path != &request.root && !path.starts_with(&prefix)
                            });
                            #[cfg(any(test, feature = "test-util"))]
                            {
                                let task = container.task.clone();
                                if inner.private_root_files.contains_key(&task) {
                                    inner.log.push(format!("private-root-retired:{task}"));
                                }
                            }
                            break;
                        }
                        _ => return Err(TaskRuntimeError::Protocol),
                    }
                }
            }
            write(&mut output, FrameKind::TransferComplete, &[]).await?;
        }
        FrameKind::Export => {
            let request = protocol(ExportRequest::decode(&first.payload))?;
            let (members, bytes) = export(&state, &target, &request)?;
            for chunk in members
                .chunks(8)
                .chain(members.is_empty().then_some(&[][..]))
            {
                write(
                    &mut output,
                    FrameKind::TransferManifest,
                    &protocol(task_protocol::encode_members(chunk))?,
                )
                .await?;
            }
            for chunk in bytes.chunks(task_protocol::MAX_FRAME_BYTES) {
                write(&mut output, FrameKind::TransferData, chunk).await?;
            }
            write(&mut output, FrameKind::TransferComplete, &[]).await?;
        }
        _ => return Err(TaskRuntimeError::Protocol),
    }
    output
        .shutdown()
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    Ok(HelperExit { is_success: true })
}

#[cfg(any(test, feature = "test-util"))]
async fn serve_agent_protocol(
    state: &FakeContainerState,
    clock: &Rc<dyn Clock>,
    stdout: &[u8],
    input: &mut (impl tokio::io::AsyncRead + Unpin),
    output: &mut (impl tokio::io::AsyncWrite + Unpin),
) -> Result<HelperExit, TaskRuntimeError> {
    use crate::model::wire::task::protocol::{self as task_protocol, FrameKind};
    let delay_ns = state.lock().agent_protocol_terminal_delay_ns;
    let split = if delay_ns > 0 {
        stdout
            .iter()
            .position(|byte| *byte == b'\n')
            .ok_or(TaskRuntimeError::Protocol)?
            + 1
    } else {
        stdout.len()
    };
    for chunk in stdout[..split].chunks(task_protocol::MAX_FRAME_BYTES) {
        write(output, FrameKind::Stdout, chunk).await?;
    }
    let mut terminal_released = delay_ns == 0;
    let mut stopped = false;
    loop {
        let frame = read(input).await?;
        match frame.kind {
            FrameKind::Stdin => {
                let release_terminal = {
                    let mut inner = state.lock();
                    let script = inner
                        .agent_protocol
                        .as_mut()
                        .ok_or(TaskRuntimeError::Protocol)?;
                    if frame.payload.len() > (512 * 1024usize).saturating_sub(script.stdin.len()) {
                        return Err(TaskRuntimeError::Protocol);
                    }
                    script.stdin.extend_from_slice(&frame.payload);
                    !terminal_released && script.stdin.split(|byte| *byte == b'\n').any(|line| {
                        serde_json::from_slice::<crate::execution::contracts::adapter_protocol::HostEnvelope>(line)
                            .is_ok_and(|envelope| matches!(envelope.message,
                                crate::execution::contracts::adapter_protocol::HostMessage::RequestTrialTerminal { .. }))
                    })
                };
                if release_terminal {
                    clock.clone().sleep(delay_ns).await;
                    for chunk in stdout[split..].chunks(task_protocol::MAX_FRAME_BYTES) {
                        write(output, FrameKind::Stdout, chunk).await?;
                    }
                    terminal_released = true;
                }
            }
            FrameKind::StdinEof => break,
            FrameKind::Stop => {
                stopped = true;
                break;
            }
            _ => return Err(TaskRuntimeError::Protocol),
        }
    }
    if stopped {
        state
            .lock()
            .agent_protocol
            .as_mut()
            .ok_or(TaskRuntimeError::Protocol)?
            .stops += 1;
    }
    write(
        output,
        if stopped {
            FrameKind::Settled
        } else {
            FrameKind::Exited
        },
        &if stopped { 137u32 } else { 0u32 }.to_be_bytes(),
    )
    .await?;
    output
        .shutdown()
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    Ok(HelperExit { is_success: true })
}

fn protocol<T>(
    result: Result<T, crate::model::wire::task::protocol::ProtocolError>,
) -> Result<T, TaskRuntimeError> {
    result.map_err(|_| TaskRuntimeError::Protocol)
}

fn run_command(
    state: &Arc<FakeContainerState>,
    target: &OwnedTaskIdentity,
    request: crate::model::wire::task::protocol::CommandRequest,
    stdin: &[u8],
) -> Result<crate::execution::contracts::execution::DockerExecOutput, TaskRuntimeError> {
    use crate::execution::contracts::execution::DockerExecRequest;
    use crate::model::wire::execution_error::EvalExecutionPhase;
    use crate::model::wire::task::protocol::CommandPurpose;
    let network = state
        .lock()
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?
        .network
        .clone();
    let phase = match request.purpose {
        CommandPurpose::Agent => EvalExecutionPhase::Agent,
        CommandPurpose::Harness => EvalExecutionPhase::CollectionHook,
        CommandPurpose::Verifier => EvalExecutionPhase::Verifier,
    };
    let user = if request.uid == 0 {
        "root".to_owned()
    } else {
        request.uid.to_string()
    };
    let exec = DockerExecRequest::new(
        &target.resource,
        request.argv,
        request.environment,
        Default::default(),
    )
    .with_phase(phase, Some(&user), Some(&request.cwd), &network, None);
    let runtime = FakeContainerRuntime(state.clone());
    let result = if request.purpose == CommandPurpose::Agent {
        runtime.agent_command(&exec)
    } else {
        runtime.artifact_fixture(&exec, stdin)
    };
    result.map_err(|_| TaskRuntimeError::Transport)
}

fn resolve(
    name: &str,
) -> Result<crate::model::wire::task::protocol::ResolvedUser, TaskRuntimeError> {
    let (user, group) = name
        .split_once(':')
        .map_or((name, None), |(u, g)| (u, Some(g)));
    let uid = match user {
        "" | "root" => 0,
        "agent" | "alice" => 1000,
        _ => user.parse().map_err(|_| TaskRuntimeError::Admission)?,
    };
    let gid = match group {
        Some("root") => 0,
        Some("agent" | "alice") => 1000,
        Some(g) => g.parse().map_err(|_| TaskRuntimeError::Admission)?,
        None => uid,
    };
    Ok(crate::model::wire::task::protocol::ResolvedUser {
        uid,
        gid,
        groups: vec![],
        home: if uid == 0 {
            "/root".into()
        } else {
            "/home/agent".into()
        },
        shell: "/bin/sh".into(),
    })
}

// The private replay leaf is binary and may exceed artifact-family limits.
// Retain its actual framed bytes on disk, not in the fake's String/Vec inventory.
async fn install_baseline_pack(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    request: &crate::model::wire::task::protocol::InstallRequest,
    input: &mut (impl tokio::io::AsyncRead + Unpin),
) -> Result<(), TaskRuntimeError> {
    use crate::model::wire::task::protocol::{FrameKind, MemberKind};
    use sha2::{Digest, Sha256};
    use std::io::Write;
    let [member] = request.members.as_slice() else {
        return Err(TaskRuntimeError::Protocol);
    };
    if member.path != crate::runs::trial::fresh_replay::PACK_LEAF
        || member.kind != MemberKind::File
        || member.mode != 0o600
        || !request.replace_directories.is_empty()
    {
        return Err(TaskRuntimeError::Protocol);
    }
    let mut file = tempfile::tempfile().map_err(|_| TaskRuntimeError::Transport)?;
    let mut remaining = member.length;
    let mut hash = Sha256::new();
    while remaining > 0 {
        let frame = read(input).await?;
        if frame.kind != FrameKind::TransferData
            || frame.payload.is_empty()
            || frame.payload.len() as u64 > remaining
        {
            return Err(TaskRuntimeError::Protocol);
        }
        file.write_all(&frame.payload)
            .map_err(|_| TaskRuntimeError::Transport)?;
        hash.update(&frame.payload);
        #[cfg(any(test, feature = "test-util"))]
        {
            let pause = {
                let mut inner = state.lock();
                let container = inner
                    .containers
                    .get(&target.resource)
                    .ok_or(TaskRuntimeError::Identity)?;
                if inner
                    .held_fresh_pack
                    .as_ref()
                    .is_some_and(|pause| pause.task == container.task)
                {
                    inner.held_fresh_pack.take()
                } else {
                    None
                }
            };
            if let Some(pause) = pause {
                let _ = pause.ready.send(());
                pause
                    .release
                    .await
                    .map_err(|_| TaskRuntimeError::Transport)?;
            }
        }
        remaining -= frame.payload.len() as u64;
    }
    let complete = read(input).await?;
    let actual: [u8; 32] = hash.finalize().into();
    if complete.kind != FrameKind::TransferComplete
        || !complete.payload.is_empty()
        || actual != member.sha256
    {
        return Err(TaskRuntimeError::Protocol);
    }
    file.sync_all().map_err(|_| TaskRuntimeError::Transport)?;
    let mut inner = state.lock();
    let container = inner
        .containers
        .get_mut(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    container.fresh_baseline_pack = Some(Arc::new(file));
    let task = container.task.clone();
    inner
        .log
        .push(format!("fresh-pack-installed:{task}:{}", member.length));
    Ok(())
}

fn install(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    request: &crate::model::wire::task::protocol::InstallRequest,
    bytes: &[u8],
) -> Result<(), TaskRuntimeError> {
    use crate::model::wire::task::protocol::MemberKind;
    use sha2::{Digest, Sha256};
    let mut inner = state.lock();
    for directory in &request.replace_directories {
        let prefix = if directory == "." {
            format!("{}/", request.root.trim_end_matches('/'))
        } else {
            format!("{}/{directory}/", request.root.trim_end_matches('/'))
        };
        let retained = if directory == "." {
            request.root.clone()
        } else {
            format!("{}/{directory}", request.root.trim_end_matches('/'))
        };
        let container = inner
            .containers
            .get_mut(&target.resource)
            .ok_or(TaskRuntimeError::Identity)?;
        if container.files.contains_key(&retained)
            || container.binary_files.contains_key(&retained)
            || container.artifact_links.contains_key(&retained)
        {
            return Err(TaskRuntimeError::Refused);
        }
        container.files.retain(|path, _| !path.starts_with(&prefix));
        container
            .binary_files
            .retain(|path, _| !path.starts_with(&prefix));
        container
            .artifact_links
            .retain(|path, _| !path.starts_with(&prefix));
        container
            .artifact_directories
            .retain(|path| !path.starts_with(&prefix));
        container
            .native_metadata
            .retain(|path, _| !path.starts_with(&prefix));
        container.artifact_directories.insert(retained);
    }
    let installed_metadata = |member: &crate::model::wire::task::protocol::TransferMember| {
        crate::model::wire::task::protocol::PrivateArchiveMember {
            member: member.clone(),
            uid: request.uid,
            gid: request.gid,
            // The modeled filesystem uses this fixed observation clock. A new
            // install must not retain the restored file's old owner/mode/times.
            modified_seconds: 123,
            modified_nanoseconds: 456,
        }
    };
    let mut offset: usize = 0;
    for member in &request.members {
        if member.kind == MemberKind::Dir {
            let path = if member.path == "." {
                request.root.clone()
            } else {
                format!("{}/{}", request.root.trim_end_matches('/'), member.path)
            };
            let container = inner
                .containers
                .get_mut(&target.resource)
                .ok_or(TaskRuntimeError::Identity)?;
            container.artifact_directories.insert(path.clone());
            container
                .native_metadata
                .insert(path, installed_metadata(member));
            continue;
        }
        if member.kind != MemberKind::File {
            return Err(TaskRuntimeError::Protocol);
        }
        let length = usize::try_from(member.length).map_err(|_| TaskRuntimeError::Protocol)?;
        let end = offset
            .checked_add(length)
            .ok_or(TaskRuntimeError::Protocol)?;
        let content = bytes.get(offset..end).ok_or(TaskRuntimeError::Protocol)?;
        offset = end;
        let digest: [u8; 32] = Sha256::digest(content).into();
        if digest != member.sha256 {
            return Err(TaskRuntimeError::Protocol);
        }
        let destination = format!("{}/{}", request.root.trim_end_matches('/'), member.path);
        let container = inner
            .containers
            .get_mut(&target.resource)
            .ok_or(TaskRuntimeError::Identity)?;
        match destination.as_str() {
            "/tests/fake-expect.json" => {
                container.expected =
                    Some(serde_json::from_slice(content).map_err(|_| TaskRuntimeError::Protocol)?)
            }
            "/solution/solve.sh" => {
                container.solution = Some(
                    String::from_utf8(content.to_vec()).map_err(|_| TaskRuntimeError::Protocol)?,
                )
            }
            _ => {
                if super::is_staged_command_payload_path(&destination) {
                    container
                        .command_payloads
                        .insert(destination.clone(), content.to_vec());
                } else if destination == crate::runs::trial::VERIFY_PATCH_PATH {
                    container.staged_patch = Some(content.to_vec());
                } else {
                    let content = String::from_utf8(content.to_vec())
                        .map_err(|_| TaskRuntimeError::Protocol)?;
                    container.binary_files.remove(&destination);
                    container.files.insert(destination.clone(), content);
                }
            }
        }
        container
            .native_metadata
            .insert(destination, installed_metadata(member));
    }
    Ok(())
}

fn export(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    request: &crate::model::wire::task::protocol::ExportRequest,
) -> Result<
    (
        Vec<crate::model::wire::task::protocol::TransferMember>,
        Vec<u8>,
    ),
    TaskRuntimeError,
> {
    use crate::model::wire::task::protocol::{MemberKind, TransferMember};
    use sha2::{Digest, Sha256};
    let inner = state.lock();
    let container = inner
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    let mut inventory = std::collections::BTreeMap::<String, Option<&[u8]>>::new();
    for path in &request.paths {
        let source = if path == "." {
            inventory.insert(path.clone(), None);
            request.root.clone()
        } else {
            format!("{}/{}", request.root.trim_end_matches('/'), path)
        };
        let content = match source.as_str() {
            "/tmp/aiperf-freeze/patch.diff" => container.frozen_patch.as_deref(),
            "/logs/verifier/reward.json" => container
                .reward
                .as_deref()
                .or_else(|| container.files.get(&source).map(|s| s.as_bytes())),
            _ => container
                .artifact_links
                .get(&source)
                .or_else(|| container.binary_files.get(&source))
                .map(Vec::as_slice)
                .or_else(|| container.files.get(&source).map(|s| s.as_bytes())),
        };
        if let Some(content) = content {
            inventory.insert(path.clone(), Some(content));
            continue;
        }
        let prefix = format!("{}/", source.trim_end_matches('/'));
        if container.artifact_directories.contains(&source) {
            inventory.insert(path.clone(), None);
        }
        for directory in &container.artifact_directories {
            if let Some(relative) = directory.strip_prefix(&prefix) {
                let member = if path == "." {
                    relative.to_owned()
                } else {
                    format!("{path}/{relative}")
                };
                inventory.insert(member, None);
            }
        }
        for (file, content) in container
            .files
            .iter()
            .map(|(path, content)| (path, content.as_bytes()))
            .chain(
                container
                    .binary_files
                    .iter()
                    .map(|(path, content)| (path, content.as_slice())),
            )
            .chain(
                container
                    .artifact_links
                    .iter()
                    .map(|(path, target)| (path, target.as_slice())),
            )
        {
            let Some(relative) = file.strip_prefix(&prefix) else {
                continue;
            };
            inventory.insert(path.clone(), None);
            let member = if path == "." {
                relative.to_owned()
            } else {
                format!("{path}/{relative}")
            };
            if request
                .excludes_member(&member)
                .map_err(|_| TaskRuntimeError::Protocol)?
            {
                continue;
            }
            for (index, _) in member.match_indices('/') {
                let directory = &member[..index];
                if path == "." || directory == path || directory.starts_with(&format!("{path}/")) {
                    inventory.entry(directory.into()).or_insert(None);
                }
            }
            inventory.insert(member, Some(content));
        }
    }
    let mut members = Vec::new();
    let mut bytes = Vec::new();
    for (path, content) in inventory {
        if request
            .excludes_member(&path)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            continue;
        }
        let source = if path == "." {
            request.root.clone()
        } else {
            format!("{}/{}", request.root.trim_end_matches('/'), path)
        };
        let (kind, length, sha256) = match content {
            Some(content) => {
                if content.len() as u64 > request.max_bytes.saturating_sub(bytes.len() as u64) {
                    return Err(TaskRuntimeError::Protocol);
                }
                bytes.extend_from_slice(content);
                (
                    if container.artifact_links.contains_key(&source) {
                        MemberKind::Symlink
                    } else {
                        MemberKind::File
                    },
                    content.len() as u64,
                    Sha256::digest(content).into(),
                )
            }
            None => (MemberKind::Dir, 0, [0; 32]),
        };
        members.push(TransferMember {
            path,
            kind,
            mode: container.native_metadata.get(&source).map_or_else(
                || match kind {
                    MemberKind::Dir => 0o755,
                    MemberKind::File => 0o600,
                    MemberKind::Symlink => 0o777,
                },
                |metadata| metadata.member.mode,
            ),
            length,
            sha256,
        });
    }
    Ok((members, bytes))
}

#[cfg(test)]
mod native_export_tests;

#[cfg(test)]
mod artifact_fault_tests {
    use super::super::{FakeFault, FakeScript};
    use super::*;
    use crate::model::wire::task::protocol::{
        CommandPurpose, CommandRequest, FrameKind, SessionValidator,
    };

    async fn command(
        state: &Arc<FakeContainerState>,
        operation: FakeOperation,
        prior: u32,
    ) -> (Result<HelperExit, TaskRuntimeError>, bool, Option<u32>) {
        let target = OwnedTaskIdentity {
            task_id: "session".into(),
            backend: "docker".into(),
            site: "fake".into(),
            resource: "resource".into(),
            generation: "session".into(),
            container_generation: None,
            container: "main".into(),
            image: "image".into(),
        };
        let request = CommandRequest {
            task: target.task_id.clone(),
            command: format!("command-{prior}"),
            purpose: CommandPurpose::Harness,
            argv: vec!["/bin/sh".into(), "-s".into()],
            cwd: "/".into(),
            environment: Default::default(),
            uid: 0,
            gid: 0,
            groups: vec![],
        };
        let (mut client, server) = tokio::io::duplex(128 * 1024);
        let helper = serve(
            state.clone(),
            target,
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            server,
        );
        let caller = async {
            write(&mut client, FrameKind::Start, &request.encode().unwrap())
                .await
                .unwrap();
            let started = read(&mut client).await.unwrap();
            assert_eq!(started.kind, FrameKind::Started);
            let mut validator =
                SessionValidator::command(request.task.clone(), request.command.clone());
            validator.accept(started).unwrap();
            // The fault must not fire during admission, probing, or Start.
            assert_eq!(
                state
                    .lock()
                    .occurrences
                    .get(&("task".into(), operation))
                    .copied()
                    .unwrap_or(0),
                prior
            );
            write(
                &mut client,
                FrameKind::Stdin,
                b"exec tar cf - '-C' '/logs/artifacts' '.'\n",
            )
            .await
            .unwrap();
            write(&mut client, FrameKind::StdinEof, &[]).await.unwrap();
            let mut exit = None;
            while let Ok(frame) = read(&mut client).await {
                if frame.kind == FrameKind::Exited {
                    exit = Some(u32::from_be_bytes(
                        frame.payload.as_slice().try_into().unwrap(),
                    ));
                }
                validator.accept(frame).unwrap();
            }
            (validator.is_terminal(), exit)
        };
        let (result, (terminal, exit)) = tokio::join!(helper, caller);
        (result, terminal, exit)
    }

    // Derived from command above: the same raw helper and SessionValidator,
    // with an actual Stop handshake instead of artifact fault consumption.
    async fn agent_gate_command(
        state: &Arc<FakeContainerState>,
        task: &str,
        purpose: CommandPurpose,
        mut gate: Option<&mut tokio::sync::oneshot::Receiver<()>>,
    ) -> (FrameKind, u32) {
        let target = OwnedTaskIdentity {
            task_id: "session".into(),
            backend: "docker".into(),
            site: "fake".into(),
            resource: task.into(),
            generation: "session".into(),
            container_generation: None,
            container: "main".into(),
            image: "image".into(),
        };
        let request = CommandRequest {
            task: target.task_id.clone(),
            command: "gate-command".into(),
            purpose,
            argv: vec!["/bin/sh".into(), "-lc".into(), "true".into()],
            cwd: "/".into(),
            environment: Default::default(),
            uid: 0,
            gid: 0,
            groups: vec![],
        };
        let (mut client, server) = tokio::io::duplex(128 * 1024);
        let helper = serve(
            state.clone(),
            target,
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            server,
        );
        let caller = async {
            write(&mut client, FrameKind::Start, &request.encode().unwrap())
                .await
                .unwrap();
            let started = read(&mut client).await.unwrap();
            assert_eq!(started.kind, FrameKind::Started);
            let mut validator =
                SessionValidator::command(request.task.clone(), request.command.clone());
            validator.accept(started).unwrap();
            if let Some(gate) = gate.as_mut() {
                assert_eq!(
                    gate.try_recv(),
                    Err(tokio::sync::oneshot::error::TryRecvError::Empty)
                );
            }
            write(&mut client, FrameKind::StdinEof, &[]).await.unwrap();
            if let Some(gate) = gate {
                gate.await.unwrap();
                assert!(!state.lock().log.iter().any(|event| event == "agent:task"));
                write(&mut client, FrameKind::Stop, &[]).await.unwrap();
            }
            let mut terminal = None;
            while let Ok(frame) = read(&mut client).await {
                if matches!(frame.kind, FrameKind::Exited | FrameKind::Settled) {
                    terminal = Some((
                        frame.kind,
                        u32::from_be_bytes(frame.payload.as_slice().try_into().unwrap()),
                    ));
                }
                validator.accept(frame).unwrap();
            }
            assert!(validator.is_terminal());
            terminal.unwrap()
        };
        let (result, terminal) = tokio::join!(helper, caller);
        assert!(result.unwrap().is_success);
        terminal
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agent_gate_requires_selected_task_and_real_start_then_stop() {
        let state = FakeContainerState::new(FakeScript::default());
        for task in ["task", "other"] {
            state.lock().containers.insert(
                task.into(),
                FakeContainer {
                    task: task.into(),
                    ..Default::default()
                },
            );
        }
        let mut gate = state.block_next_agent("task");
        for (task, purpose) in [
            ("task", CommandPurpose::Harness),
            ("task", CommandPurpose::Verifier),
            ("other", CommandPurpose::Agent),
        ] {
            assert_eq!(
                agent_gate_command(&state, task, purpose, None).await,
                (FrameKind::Exited, 0)
            );
            assert_eq!(
                gate.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            );
        }
        assert_eq!(
            agent_gate_command(&state, "task", CommandPurpose::Agent, Some(&mut gate)).await,
            (FrameKind::Settled, 137)
        );
        assert!(state.lock().blocked_agent.is_none());
        assert_eq!(
            agent_gate_command(&state, "task", CommandPurpose::Agent, None).await,
            (FrameKind::Exited, 0)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn collector_faults_fire_after_started_and_retain_distinct_terminal_custody() {
        for operation in [
            FakeOperation::ArtifactExportRefused,
            FakeOperation::ArtifactExport,
        ] {
            let state = FakeContainerState::new(FakeScript {
                faults: vec![FakeFault {
                    task: "task".into(),
                    op: operation,
                    times: 1,
                }],
                ..Default::default()
            });
            let mut container = FakeContainer {
                task: "task".into(),
                ..Default::default()
            };
            container
                .files
                .insert("/logs/artifacts/file".into(), "proof".into());
            state.lock().containers.insert("resource".into(), container);
            let (result, terminal, exit) = command(&state, operation, 0).await;
            if operation == FakeOperation::ArtifactExportRefused {
                assert!(result.unwrap().is_success);
                assert!(terminal);
                assert_eq!(exit, Some(2));
            } else {
                assert!(matches!(result, Err(TaskRuntimeError::Transport)));
                assert!(!terminal);
                assert_eq!(exit, None);
            }
            let (result, terminal, exit) = command(&state, operation, 1).await;
            assert!(result.unwrap().is_success);
            assert!(terminal);
            assert_eq!(exit, Some(0));
            assert_eq!(
                state.lock().occurrences.get(&("task".into(), operation)),
                Some(&2)
            );
        }
    }
}
