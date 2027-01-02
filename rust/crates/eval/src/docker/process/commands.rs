// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Bounded Docker/Compose command construction, captured exec, and output redaction.

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::execution::contracts::execution::RUN_LABEL;
use crate::model::wire::plan::ComposeServiceName;

pub(super) fn remaining_provider_deadline(
    clock: &Rc<dyn Clock>,
    deadline_ns: i64,
    target: &str,
) -> Result<Duration, EvalExecutionError> {
    let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
    if remaining_ns <= 0 {
        return Err(EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "Docker provider deadline elapsed".to_owned(),
        });
    }
    Ok(Duration::from_nanos(remaining_ns as u64))
}

pub(super) fn provider_deadline_ns(clock: &Rc<dyn Clock>, deadline: Duration) -> i64 {
    clock
        .now_ns()
        .saturating_add(deadline.as_nanos().min(i64::MAX as u128) as i64)
}

pub(super) fn remaining_optional_provider_deadline(
    clock: &Rc<dyn Clock>,
    deadline_ns: Option<i64>,
    project: &ComposeProjectId,
) -> Result<Option<Duration>, EvalExecutionError> {
    deadline_ns
        .map(|deadline_ns| remaining_provider_deadline(clock, deadline_ns, project.as_str()))
        .transpose()
}

pub(super) fn compose_verifier_lookup_deadline(
    clock: &Rc<dyn Clock>,
    deadline_ns: Option<i64>,
    project: &ComposeProjectId,
) -> Result<Duration, EvalExecutionError> {
    Ok(
        remaining_optional_provider_deadline(clock, deadline_ns, project)?
            .unwrap_or(super::super::engine_exec::PROVIDER_HANDSHAKE_TIMEOUT),
    )
}

pub(super) fn compose_project_arguments(
    project: &ComposeProjectId,
    directory: &std::path::Path,
) -> Vec<String> {
    let generated = directory.join("aiperf.generated.compose.yaml");
    let overlay = directory.join("environment/docker-compose.yaml");
    compose_arguments(project, directory, &generated, &overlay)
}

pub(super) fn compose_arguments(
    project: &ComposeProjectId,
    directory: &std::path::Path,
    generated: &std::path::Path,
    overlay: &std::path::Path,
) -> Vec<String> {
    vec![
        "compose".to_owned(),
        "--project-name".to_owned(),
        project.as_str().to_owned(),
        "--project-directory".to_owned(),
        directory.to_string_lossy().into_owned(),
        "--file".to_owned(),
        generated.to_string_lossy().into_owned(),
        "--file".to_owned(),
        overlay.to_string_lossy().into_owned(),
    ]
}

fn compose_command(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    phase: EvalExecutionPhase,
    capture_stdout: bool,
) -> Result<Vec<u8>, EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let mut command = Command::new("docker");
    command
        .env("COMPOSE_DISABLE_ENV_FILE", "1")
        .args(&arguments)
        .stdin(Stdio::null());
    let (status, output, diagnostic) = docker_output_no_deadline(
        clock,
        command,
        target,
        phase,
        MAX_DOCKER_ARCHIVE_BYTES,
        capture_stdout,
        None,
    )?;
    if status.success() {
        Ok(if capture_stdout { output } else { Vec::new() })
    } else {
        Err(EvalExecutionError::ProcessFailure(docker_command_failure(
            docker_command_kind(arguments.first().map(String::as_str)),
            target,
            phase,
            &status.to_string(),
            &String::from_utf8_lossy(&diagnostic),
        )))
    }
}

pub(super) fn compose_config_command_bounded(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
) -> Result<Vec<u8>, EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let Some(deadline) = deadline else {
        return compose_command(clock, arguments, target, phase, true);
    };
    let mut command = Command::new("docker");
    command
        .env("COMPOSE_DISABLE_ENV_FILE", "1")
        .args(&arguments)
        .stdin(Stdio::null());
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        &mut output,
        MAX_DOCKER_ARCHIVE_BYTES,
        &mut std::io::sink(),
        usize::MAX,
        None,
        DiagnosticRetention::Tail,
    )?;
    docker_command_status(status, &diagnostic, &arguments, target, phase)?;
    Ok(output)
}

pub(super) fn compose_command_bounded(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let Some(deadline) = deadline else {
        return compose_command(clock, arguments, target, phase, false).map(|_| ());
    };
    let mut command = Command::new("docker");
    command
        .env("COMPOSE_DISABLE_ENV_FILE", "1")
        .args(&arguments)
        .stdin(Stdio::null());
    // Compose startup/build progress is not a result payload. Discard stdout
    // without imposing a size bound on healthy verbose runs; the bounded,
    // redacted stderr tail carries the failure diagnostic.
    let (status, diagnostic) = docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        &mut std::io::sink(),
        usize::MAX,
        &mut std::io::sink(),
        usize::MAX,
        None,
        DiagnosticRetention::Tail,
    )?;
    docker_command_status(status, &diagnostic, &arguments, target, phase)
}

pub(super) fn compose_stop_arguments(container: &str, deadline: Option<Duration>) -> Vec<String> {
    // `docker stop` otherwise waits for the daemon's ten-second default grace,
    // which can consume a collection window before its sidecar hooks start.
    let mut arguments = vec!["stop".to_owned()];
    if deadline.is_some() {
        // A CLI timeout only kills the client; the daemon keeps a graceful stop
        // running after that client is gone. Force the terminal state now.
        arguments.extend(["--time".to_owned(), "0".to_owned()]);
    }
    arguments.push(container.to_owned());
    arguments
}

pub(crate) fn docker_exec_arguments(request: &DockerExecRequest) -> Vec<String> {
    let mut arguments = vec!["exec".to_owned()];
    for (name, value) in request.public_environment() {
        arguments.extend(["--env".to_owned(), format!("{name}={value}")]);
    }
    for (name, value) in request.secret_environment() {
        arguments.extend(["--env".to_owned(), format!("{name}={}", value.exposed())]);
    }
    if let Some(user) = request.user() {
        arguments.extend(["--user".to_owned(), user.to_owned()]);
    }
    if let Some(workdir) = request.workdir() {
        arguments.extend(["--workdir".to_owned(), workdir.to_owned()]);
    }
    arguments.push(request.container().to_owned());
    arguments.extend(request.public_arguments().iter().cloned());
    arguments
}

pub(super) fn docker_command_bounded(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    docker_command_bounded_for_phase(
        clock,
        arguments,
        target,
        EvalExecutionPhase::CollectionHook,
        deadline,
    )
}

pub(super) fn docker_command_bounded_for_phase(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let Some(deadline) = deadline else {
        let mut command = Command::new("docker");
        command.args(&arguments).stdin(Stdio::null());
        return run_docker_exec_without_deadline(
            clock,
            command,
            target,
            phase,
            &std::collections::BTreeMap::new(),
        );
    };
    let mut command = Command::new("docker");
    command.args(&arguments).stdin(Stdio::null());
    let (status, diagnostic) = docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        &mut std::io::sink(),
        usize::MAX,
        &mut std::io::sink(),
        usize::MAX,
        None,
        DiagnosticRetention::Tail,
    )?;
    docker_command_status(status, &diagnostic, &arguments, target, phase)
}

// Only static command kinds may enter diagnostics, never arbitrary argv or env values.
fn docker_command_kind(subcommand: Option<&str>) -> &'static str {
    match subcommand {
        Some("build") => "docker build",
        Some("container") => "docker container",
        Some("compose") => "docker compose",
        Some("cp") => "docker cp",
        Some("create") => "docker create",
        Some("exec") => "docker exec",
        Some("image") => "docker image",
        Some("inspect") => "docker inspect",
        Some("network") => "docker network",
        Some("pull") => "docker pull",
        Some("push") => "docker push",
        Some("rm") => "docker rm",
        Some("run") => "docker run",
        Some("start") => "docker start",
        Some("stop") => "docker stop",
        Some("tag") => "docker tag",
        Some("volume") => "docker volume",
        _ => "docker command",
    }
}

/// Bounded `docker` invocation that sets exactly one environment variable.
///
/// Publication uses this to point `DOCKER_CONFIG` at an explicit credential
/// directory. The value is a path, never a secret, and it is never logged: the
/// bounded driver's diagnostics carry only the static command kind.
pub(super) fn docker_command_bounded_with_env(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    env_name: &str,
    env_value: &std::path::Path,
    target: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let phase = EvalExecutionPhase::CollectionHook;
    let Some(deadline) = deadline else {
        let mut command = Command::new("docker");
        command
            .env(env_name, env_value)
            .args(&arguments)
            .stdin(Stdio::null());
        return run_docker_exec_without_deadline(
            clock,
            command,
            target,
            phase,
            &std::collections::BTreeMap::new(),
        );
    };
    let mut command = Command::new("docker");
    command
        .env(env_name, env_value)
        .args(&arguments)
        .stdin(Stdio::null());
    let (status, diagnostic) = docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        &mut std::io::sink(),
        usize::MAX,
        &mut std::io::sink(),
        usize::MAX,
        None,
        DiagnosticRetention::Tail,
    )?;
    docker_command_status(status, &diagnostic, &arguments, target, phase)
}

pub(super) fn docker_command_status(
    status: std::process::ExitStatus,
    diagnostic: &[u8],
    arguments: &[String],
    target: &str,
    phase: EvalExecutionPhase,
) -> Result<(), EvalExecutionError> {
    if status.success() {
        Ok(())
    } else {
        Err(EvalExecutionError::ProcessFailure(docker_command_failure(
            docker_command_kind(arguments.first().map(String::as_str)),
            target,
            phase,
            &status.to_string(),
            &String::from_utf8_lossy(diagnostic),
        )))
    }
}

/// Public diagnostic for a captured stderr that overflowed its budget, could
/// not be read, or never closed: redaction needs the complete stream, so the
/// diagnostic reports the withholding instead of a partial capture.
pub(super) const WITHHELD_DOCKER_DIAGNOSTIC: &str =
    "<withheld: docker command output exceeds the maximum size or could not be read>";

pub(super) fn docker_command_failure(
    kind: &str,
    target: &str,
    phase: EvalExecutionPhase,
    status: &str,
    stderr: &str,
) -> String {
    let stderr = bounded_redacted_diagnostic(stderr);
    let stderr = if stderr.is_empty() {
        "<empty>"
    } else {
        stderr.as_str()
    };
    format!("{kind} ({phase}, target={target:?}) failed: status={status}; stderr={stderr}")
}

/// Public projection of a captured diagnostic: redacts the COMPLETE input,
/// then keeps its trimmed tail within 4 KiB on a char boundary under a
/// `<truncated>` marker.
///
/// Redaction must precede the cut. A cut first can orphan a credential from
/// the context the redactor recognizes it by (URL userinfo needs its `@host`,
/// a value needs its field name), so callers pass the whole capture, never a
/// pre-cut prefix or tail of raw bytes.
pub(super) fn bounded_redacted_diagnostic(stderr: &str) -> String {
    const CAP: usize = 4096;
    const TRUNCATED: &str = "<truncated>\n";
    let redacted = aiperf_core::model::exchange::redact::redact_error_detail(stderr);
    let redacted = redacted.trim();
    if redacted.len() <= CAP {
        return redacted.to_owned();
    }
    // Reserve the marker's bytes so no second trim can remove it or split a
    // UTF-8 code point.
    let mut tail = redacted.len() - (CAP - TRUNCATED.len());
    while !redacted.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{TRUNCATED}{}", &redacted[tail..])
}

pub(super) fn run_docker_exec_without_deadline(
    clock: Rc<dyn Clock>,
    command: Command,
    target: &str,
    phase: EvalExecutionPhase,
    secrets: &std::collections::BTreeMap<super::super::EnvName, super::super::SecretValue>,
) -> Result<(), EvalExecutionError> {
    let kind = docker_command_kind(command.get_args().next().and_then(|arg| arg.to_str()));
    let (status, _, stderr) =
        docker_output_no_deadline(clock, command, target, phase, 0, false, None)?;
    if status.success() {
        return Ok(());
    }
    // Redact the complete bounded capture before selecting its diagnostic tail.
    // Oversized/unreadable output is withheld, not allowed to hide the exit status.
    let stderr = redact_docker_output(stderr, secrets)
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_else(|_| WITHHELD_DOCKER_DIAGNOSTIC.to_owned());
    Err(EvalExecutionError::ProcessFailure(docker_command_failure(
        kind,
        target,
        phase,
        &status.to_string(),
        &stderr,
    )))
}

pub(super) fn docker_exec_verifier_status(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
) -> Result<i32, EvalExecutionError> {
    docker_exec_verifier_output(clock, request, false).map(|output| output.exit_code())
}

pub(super) fn docker_exec_verifier_output(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    capture: bool,
) -> Result<DockerExecOutput, EvalExecutionError> {
    let outcome = super::super::engine_exec::execute(clock.clone(), request, capture);
    if matches!(
        outcome,
        Err(EvalExecutionError::Timeout { .. } | EvalExecutionError::TerminalUncertainty { .. })
    ) {
        remove_timed_out_container(
            clock,
            request.container(),
            Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64),
        )?;
    }
    outcome
}

pub(super) fn docker_exec_verifier_retained(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
) -> Result<(i32, super::super::RetainedVerifierOutput), EvalExecutionError> {
    let outcome = super::super::engine_exec::execute_retained(clock.clone(), request);
    if matches!(
        outcome,
        Err(EvalExecutionError::Timeout { .. } | EvalExecutionError::TerminalUncertainty { .. })
    ) {
        remove_timed_out_container(
            clock,
            request.container(),
            Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64),
        )?;
    }
    outcome
}

/// Redacts phase secrets from a retained verifier stream without failing the
/// verifier. Head and tail are redacted separately only when omitted bytes sit
/// between them; then any secret prefix ending the head or suffix starting the
/// tail is masked too, since its remainder may have fallen into the omitted
/// span (a coincidental match is over-masked, the fail-closed direction).
/// Content that cannot be redacted within the output bound is withheld.
pub(super) fn redact_retained_output(
    stream: &mut super::super::RetainedOutputStream,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
) {
    let values = secrets
        .values()
        .map(|secret| secret.exposed().as_bytes())
        .filter(|secret| !secret.is_empty())
        .collect::<Vec<_>>();
    stream.rewrite(|head, tail, is_cut| {
        if !is_cut {
            let mut joined = head;
            joined.extend_from_slice(&tail);
            return redact_docker_output(joined, secrets)
                .ok()
                .map(|joined| (joined, Vec::new()));
        }
        let mut head = redact_docker_output(head, secrets).ok()?;
        let mut tail = redact_docker_output(tail, secrets).ok()?;
        let cut_prefix = values
            .iter()
            .flat_map(|secret| (1..secret.len()).filter(|&k| head.ends_with(&secret[..k])))
            .max();
        if let Some(length) = cut_prefix {
            head.truncate(head.len() - length);
            head.extend_from_slice(b"[REDACTED]");
        }
        let cut_suffix = values
            .iter()
            .flat_map(|secret| {
                (1..secret.len()).filter(|&k| tail.starts_with(&secret[secret.len() - k..]))
            })
            .max();
        if let Some(length) = cut_suffix {
            tail.splice(..length, b"[REDACTED]".iter().copied());
        }
        Some((head, tail))
    });
}

/// Execute and capture a bounded Docker command with exact remote cleanup.
pub fn docker_exec_captured(
    clock: Rc<dyn Clock>,
    container: &str,
    arguments: Vec<String>,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
    cancel: Option<&RunCancellation>,
) -> Result<DockerExecOutput, EvalExecutionError> {
    if clock.is_virtual() {
        return Err(EvalExecutionError::RuntimeContext(
            "captured Docker command execution requires a real clock",
        ));
    }
    let mut command = Command::new("docker");
    command.args(&arguments);
    let mut stdout = Vec::new();
    let result = docker_output_command_bounded_retention(
        clock.clone(),
        command,
        container,
        phase,
        deadline.unwrap_or(Duration::from_nanos(i64::MAX as u64)),
        &mut stdout,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        &mut std::io::sink(),
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        cancel,
        DiagnosticRetention::Complete,
    );
    let (status, stderr) = match result {
        Ok(completed) => completed,
        Err(error @ EvalExecutionError::Timeout { .. })
        | Err(error @ EvalExecutionError::TerminalUncertainty { .. }) => {
            remove_timed_out_container(
                clock,
                container,
                Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64),
            )?;
            return Err(error);
        }
        Err(EvalExecutionError::BoundedOutputTooLarge) => {
            remove_timed_out_container(
                clock,
                container,
                Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64),
            )?;
            return Err(EvalExecutionError::ProcessFailure(
                "docker command output exceeds the maximum size".to_owned(),
            ));
        }
        Err(error) => return Err(error),
    };
    Ok(DockerExecOutput::new(
        status.code().unwrap_or(-1),
        redact_docker_output(stdout, secrets)?,
        redact_docker_output(stderr, secrets)?,
    ))
}

pub(crate) struct PendingCapturedDockerExec<'a> {
    pub(crate) child: Option<tokio::process::Child>,
    pub(crate) container: String,
    pub(crate) phase: EvalExecutionPhase,
    pub(crate) cleanup: &'a mut Option<DockerCommandCleanup>,
}

fn terminate_cancelled_captured_docker_exec(
    mut child: tokio::process::Child,
    container: String,
    phase: EvalExecutionPhase,
) -> Result<(), EvalExecutionError> {
    let clock = RealClock::new();
    let deadline_ns = clock.now_ns().saturating_add(TERMINAL_DOCKER_CLEANUP_NS);
    let kill = child.start_kill();
    let removal = remove_timed_out_container(
        clock.clone(),
        &container,
        Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64),
    );
    let reap = loop {
        match child.try_wait() {
            Ok(Some(_)) => break Ok(()),
            Err(_) => break Err(()),
            Ok(None) if clock.now_ns() >= deadline_ns => break Err(()),
            Ok(None) => thread::sleep(Duration::from_nanos(
                deadline_ns
                    .saturating_sub(clock.now_ns())
                    .min(DOCKER_EXEC_POLL_NS) as u64,
            )),
        }
    };
    removal?;
    if kill.is_err() || reap.is_err() {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase,
            container,
            reason: "cancelled Docker exec client kill or bounded reap failed".to_owned(),
        });
    }
    Ok(())
}

impl Drop for PendingCapturedDockerExec<'_> {
    fn drop(&mut self) {
        let Some(child) = self.child.take() else {
            return;
        };
        let fence = Arc::new(DockerCommandCleanupFence::new(
            self.container.clone(),
            self.phase,
        ));
        *self.cleanup = Some(fence.clone());
        schedule_captured_docker_cleanup(child, self.container.clone(), self.phase, fence);
    }
}

pub(crate) fn schedule_captured_docker_cleanup(
    child: tokio::process::Child,
    container: String,
    phase: EvalExecutionPhase,
    fence: DockerCommandCleanup,
) {
    let work = Arc::new(Mutex::new(Some((child, container, phase))));
    let worker_work = work.clone();
    let worker_fence = fence.clone();
    let spawned = thread::Builder::new()
        .name("aiperf-docker-exec-cleanup".to_owned())
        .spawn(move || {
            let owned = worker_work
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some((child, container, phase)) = owned {
                let failure_container = container.clone();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    terminate_cancelled_captured_docker_exec(child, container, phase)
                }))
                .unwrap_or_else(|_| {
                    Err(EvalExecutionError::TerminalUncertainty {
                        phase,
                        container: failure_container,
                        reason: "cancelled Docker exec cleanup worker panicked".to_owned(),
                    })
                });
                worker_fence.complete(result);
            }
        });
    if spawned.is_err() {
        let owned = work
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some((child, container, phase)) = owned {
            fence.complete(terminate_cancelled_captured_docker_exec(
                child, container, phase,
            ));
        }
    }
}

async fn drain_async_output_bounded(
    mut source: impl tokio::io::AsyncRead + Unpin,
) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let count = source.read(&mut buffer).await?;
        if count == 0 {
            return Ok(output);
        }
        let retained = count.min(MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(output.len()));
        output.extend_from_slice(&buffer[..retained]);
    }
}

/// Capture a bounded Docker command while retaining an OS-owned cleanup fence.
pub async fn docker_exec_captured_async(
    clock: Rc<dyn Clock>,
    container: &str,
    arguments: Vec<String>,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
    cleanup: &mut Option<DockerCommandCleanup>,
) -> Result<DockerExecOutput, EvalExecutionError> {
    if clock.is_virtual() {
        return Err(EvalExecutionError::RuntimeContext(
            "captured Docker command execution requires a real clock",
        ));
    }
    let timeout = deadline.ok_or(EvalExecutionError::InvalidRecipe(
        "NativeGraph Open Lab command deadline",
    ))?;
    let deadline_ns = clock
        .now_ns()
        .saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64);
    let child = TokioCommand::new("docker")
        .args(&arguments)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| EvalExecutionError::ProcessSpawn("docker guarded command".to_owned()))?;
    let mut pending = PendingCapturedDockerExec {
        child: Some(child),
        container: container.to_owned(),
        phase,
        cleanup,
    };
    let stdout = pending
        .child
        .as_mut()
        .and_then(|child| child.stdout.take())
        .ok_or_else(|| {
            EvalExecutionError::ProcessFailure(
                "docker guarded command did not provide stdout".to_owned(),
            )
        })?;
    let stderr = pending
        .child
        .as_mut()
        .and_then(|child| child.stderr.take())
        .ok_or_else(|| {
            EvalExecutionError::ProcessFailure(
                "docker guarded command did not provide stderr".to_owned(),
            )
        })?;
    let timer = clock
        .clone()
        .sleep(deadline_ns.saturating_sub(clock.now_ns()));
    tokio::pin!(timer);
    let client = pending.child.as_mut().ok_or_else(|| {
        EvalExecutionError::ProcessFailure("docker guarded command lost its client".to_owned())
    })?;
    let outcome = tokio::select! {
        biased;
        outcome = async {
            tokio::join!(
                client.wait(),
                drain_async_output_bounded(stdout),
                drain_async_output_bounded(stderr),
            )
        } => Some(outcome),
        () = &mut timer => None,
    };
    let Some((status, stdout, stderr)) = outcome else {
        return Err(EvalExecutionError::Timeout { phase, timeout });
    };
    if clock.now_ns() >= deadline_ns {
        return Err(EvalExecutionError::Timeout { phase, timeout });
    }
    let status = status.map_err(|_| {
        EvalExecutionError::ProcessFailure("docker guarded command wait failed".to_owned())
    })?;
    pending.child.take();
    let stdout = stdout.map_err(|_| {
        EvalExecutionError::ProcessFailure("docker guarded command stdout read failed".to_owned())
    })?;
    let stderr = stderr.map_err(|_| {
        EvalExecutionError::ProcessFailure("docker guarded command stderr read failed".to_owned())
    })?;
    Ok(DockerExecOutput::new(
        status.code().unwrap_or(-1),
        redact_docker_output(stdout, secrets)?,
        redact_docker_output(stderr, secrets)?,
    ))
}

pub(super) fn redact_docker_output(
    bytes: Vec<u8>,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
) -> Result<Vec<u8>, EvalExecutionError> {
    let mut secrets = secrets
        .values()
        .map(|secret| secret.exposed().as_bytes())
        .filter(|secret| !secret.is_empty())
        .collect::<Vec<_>>();
    secrets
        .sort_unstable_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));

    // Bucket the sorted secrets by first byte: only a secret whose first byte
    // matches can start at an offset, so each offset scans one bucket instead
    // of every secret. Bucket order preserves the sort, so the span merging
    // below is unchanged.
    let mut buckets: [Vec<&[u8]>; 256] = std::array::from_fn(|_| Vec::new());
    for &secret in &secrets {
        buckets[secret[0] as usize].push(secret);
    }

    // Visit every start offset, even inside an earlier match. Otherwise a
    // cross-overlapping secret can leak its suffix after greedy consumption.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for offset in 0..bytes.len() {
        for &secret in &buckets[bytes[offset] as usize] {
            if bytes[offset..].starts_with(secret) {
                let end = offset + secret.len();
                if let Some((_, previous_end)) = spans.last_mut()
                    && offset < *previous_end
                {
                    *previous_end = (*previous_end).max(end);
                } else {
                    // Adjacent disjoint matches retain their separate markers.
                    spans.push((offset, end));
                }
            }
        }
    }

    let mut redacted = Vec::with_capacity(bytes.len());
    let mut spans = spans.into_iter().peekable();
    let mut offset = 0;
    while offset < bytes.len() {
        if let Some(&(start, end)) = spans.peek()
            && start == offset
        {
            let remaining = MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(redacted.len());
            if b"[REDACTED]".len() > remaining {
                return Err(EvalExecutionError::ProcessFailure(
                    "docker command output exceeds the maximum size".to_owned(),
                ));
            }
            redacted.extend_from_slice(b"[REDACTED]");
            offset = end;
            spans.next();
        } else {
            if redacted.len() == MAX_DOCKER_COMMAND_OUTPUT_BYTES {
                return Err(EvalExecutionError::ProcessFailure(
                    "docker command output exceeds the maximum size".to_owned(),
                ));
            }
            redacted.push(bytes[offset]);
            offset += 1;
        }
    }
    Ok(redacted)
}

/// Execute without a caller deadline while retaining the bounded driver's
/// process-group and post-exit pipe fences. The execution window is effectively
/// unbounded; only the two-second post-exit pipe watchdog introduces a new bound.
pub(super) fn docker_output_no_deadline(
    clock: Rc<dyn Clock>,
    command: Command,
    target: &str,
    phase: EvalExecutionPhase,
    max_output_bytes: usize,
    capture_output: bool,
    cancel: Option<&RunCancellation>,
) -> Result<(std::process::ExitStatus, Vec<u8>, Vec<u8>), EvalExecutionError> {
    let mut output = Vec::new();
    let mut discarded = std::io::sink();
    let output_writer: &mut dyn Write = if capture_output {
        &mut output
    } else {
        &mut discarded
    };
    let result = docker_output_command_bounded_retention_with_stderr_policy(
        clock,
        command,
        target,
        phase,
        Duration::from_nanos(i64::MAX as u64),
        output_writer,
        if capture_output {
            max_output_bytes
        } else {
            usize::MAX
        },
        &mut std::io::sink(),
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        cancel,
        DiagnosticRetention::Complete,
        true,
    );
    match result {
        Ok((status, diagnostic)) => Ok((status, output, diagnostic)),
        Err(EvalExecutionError::BoundedOutputTooLarge) => Err(EvalExecutionError::ProcessFailure(
            "docker command output exceeds the maximum size".to_owned(),
        )),
        Err(error) => Err(error),
    }
}

pub(super) fn docker_output_bounded(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = String>,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
) -> Result<Vec<u8>, EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    if let Some(deadline) = deadline {
        let mut output = Vec::new();
        let (status, diagnostic) = docker_output_stream_bounded_tail(
            clock,
            &arguments,
            target,
            phase,
            deadline,
            &mut output,
            MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            "docker",
            // Sweep/listing helpers stay uncancelled: shutdown cleanup relies
            // on them.
            None,
        )?;
        docker_command_status(status, &diagnostic, &arguments, target, phase)?;
        return Ok(output);
    }
    let mut command = Command::new("docker");
    command.args(&arguments).stdin(Stdio::null());
    let (status, output, diagnostic) = docker_output_no_deadline(
        clock,
        command,
        target,
        phase,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        true,
        None,
    )?;
    docker_command_status(status, &diagnostic, &arguments, target, phase)?;
    Ok(output)
}

/// Parses exact full resource IDs from a Docker listing, refusing the first
/// malformed nonempty line instead of feeding it to an authority-bound caller.
pub(super) fn parse_exact_ids(
    output: &[u8],
    target: &str,
) -> Result<Vec<String>, EvalExecutionError> {
    let output = std::str::from_utf8(output).map_err(|_| {
        EvalExecutionError::ProcessFailure(format!(
            "{target} returned a non-UTF-8 resource identity"
        ))
    })?;
    output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            if crate::model::wire::image::is_sha256_hex(line) {
                Ok(line.to_owned())
            } else {
                Err(EvalExecutionError::ProcessFailure(format!(
                    "{target} returned a malformed full resource identifier"
                )))
            }
        })
        .collect()
}

/// Parses Docker volume names from `docker volume ls --quiet`. Volumes are
/// addressed by name, not by a truncatable 64-hex ID.
pub(super) fn parse_compose_volume_names(
    output: &[u8],
    target: &str,
) -> Result<Vec<String>, EvalExecutionError> {
    let output = std::str::from_utf8(output).map_err(|_| {
        EvalExecutionError::ProcessFailure(format!("{target} returned a non-UTF-8 volume name"))
    })?;
    output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            if crate::execution::compose::policy::is_safe_resource_name(line) {
                Ok(line.to_owned())
            } else {
                Err(EvalExecutionError::ProcessFailure(format!(
                    "{target} returned a malformed volume name"
                )))
            }
        })
        .collect()
}

/// Lists the IDs of every container carrying the exact `label` (`name=value`)
/// filter, for the agent environment label sweep.
///
/// The sweep is the orphan backstop behind the environment reaper's
/// full-queue fallback, so it lists only exact label matches and never
/// widens to unlabelled or foreign-labelled containers.
pub fn docker_container_ids_by_label(
    clock: Rc<dyn Clock>,
    label: &str,
    deadline: Duration,
) -> Result<Vec<String>, EvalExecutionError> {
    let output = docker_output_bounded(
        clock,
        [
            "container".to_owned(),
            "ls".to_owned(),
            "--all".to_owned(),
            "--quiet".to_owned(),
            "--no-trunc".to_owned(),
            "--filter".to_owned(),
            format!("label={label}"),
        ],
        "Docker label sweep listing",
        EvalExecutionPhase::Cleanup,
        Some(deadline),
    )?;
    parse_exact_ids(&output, "Docker label sweep listing")
}

/// Lists the IDs of every network carrying the exact `label` (`name=value`)
/// filter, for the run-label sweep's network pass (a crashed run
/// can leave a helper container's bridge behind; the container pass never
/// sees it).
pub fn docker_network_ids_by_label(
    clock: Rc<dyn Clock>,
    label: &str,
    deadline: Duration,
) -> Result<Vec<String>, EvalExecutionError> {
    let output = docker_output_bounded(
        clock,
        [
            "network".to_owned(),
            "ls".to_owned(),
            "--quiet".to_owned(),
            "--no-trunc".to_owned(),
            "--filter".to_owned(),
            format!("label={label}"),
        ],
        "Docker network label sweep listing",
        EvalExecutionPhase::Cleanup,
        Some(deadline),
    )?;
    parse_exact_ids(&output, "Docker network label sweep listing")
}

/// Why a run-label sweep did not complete.
///
/// The distinction is diagnostic only: both outcomes prove nothing about
/// resource absence, so every caller keeps its cleanup uncertainty.
#[derive(Debug)]
pub enum RunLabelSweepError {
    /// The blocking sweep thread did not complete.
    Worker,
    /// A Docker CLI listing or removal failed.
    Execution(EvalExecutionError),
}

impl std::fmt::Display for RunLabelSweepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Worker => f.write_str("label sweep worker"),
            Self::Execution(error) => write!(f, "{error}"),
        }
    }
}

/// The run-label sweep: removes every container and every owned network still
/// carrying `label` and reports how many were removed.
///
/// This is the orphan backstop behind exact guards and a crashed process. The
/// network pass covers a crashed capture-plane run's netns sidecar bridge,
/// which the container pass never sees. List and remove both run on a blocking
/// thread through the host CLI provider, so no injected worker clock bounds
/// them; each call is bounded by the supplied timeout instead. Both passes
/// filter on the exact label and never widen to unlabelled or foreign-labelled
/// resources.
pub async fn sweep_run_label(
    label: &str,
    open_timeout: Duration,
    close_timeout: Duration,
) -> Result<usize, RunLabelSweepError> {
    let filter = format!("{RUN_LABEL}={label}");
    let sweep_label = label.to_owned();
    tracing::debug!(label = %sweep_label, "sweeping the run label's leftover containers and networks");
    let started = std::time::Instant::now();
    let removed = tokio::task::spawn_blocking(move || {
        let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
        let containers = docker_container_ids_by_label(RealClock::new(), &filter, open_timeout)?;
        let mut removed = 0_usize;
        for container in &containers {
            runtime.remove(
                &DockerRemoveRequest::new(["rm", "--force", "--volumes", container])
                    .with_deadline(close_timeout),
            )?;
            removed += 1;
        }
        // Networks after containers: a bridge whose containers were just
        // force-removed is removable; the filter is exact-match only.
        for network in docker_network_ids_by_label(RealClock::new(), &filter, open_timeout)? {
            runtime.remove(
                &DockerRemoveRequest::new(["network", "rm", &network]).with_deadline(close_timeout),
            )?;
            removed += 1;
        }
        Ok::<usize, EvalExecutionError>(removed)
    })
    .await
    .map_err(|_| RunLabelSweepError::Worker)?
    .map_err(RunLabelSweepError::Execution)?;
    tracing::debug!(
        label = %sweep_label,
        removed,
        elapsed = ?started.elapsed(),
        "run-label sweep finished"
    );
    Ok(removed)
}

/// The CLI provider's ownership-probe implementation.
///
/// The environment factory's failed-open compensation removes an incumbent
/// only when the probed label value proves same-run ownership. Any read that
/// is not a clean absence or a well-formed labels object is an uncertainty
/// error, and the caller must leave the incumbent to the label sweep.
pub(super) fn docker_container_label_probe(
    clock: Rc<dyn Clock>,
    container: &str,
    label_key: &str,
    deadline: Duration,
) -> Result<ContainerLabelProbe, EvalExecutionError> {
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded(
        clock,
        &[
            "container".to_owned(),
            "inspect".to_owned(),
            "--format".to_owned(),
            "{{json .Config.Labels}}".to_owned(),
            container.to_owned(),
        ],
        container,
        EvalExecutionPhase::Cleanup,
        deadline,
        &mut output,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        "docker",
        // The ownership probe backs compensation and the label sweep; it must
        // not be cancelled by an operator shutdown.
        None,
    )?;
    if !status.success() {
        if reports_absent_resource(&diagnostic, container, false) {
            return Ok(ContainerLabelProbe::Absent);
        }
        return Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Cleanup,
            container: container.to_owned(),
            reason: "container label ownership probe did not complete".to_owned(),
        });
    }
    let labels: serde_json::Value =
        serde_json::from_slice(&output).map_err(|_| EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Cleanup,
            container: container.to_owned(),
            reason: "container label ownership probe returned malformed evidence".to_owned(),
        })?;
    match labels {
        serde_json::Value::Null => Ok(ContainerLabelProbe::Present(None)),
        serde_json::Value::Object(map) => Ok(ContainerLabelProbe::Present(
            map.get(label_key)
                .and_then(|value| value.as_str())
                .map(str::to_owned),
        )),
        _ => Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Cleanup,
            container: container.to_owned(),
            reason: "container label ownership probe returned a non-object".to_owned(),
        }),
    }
}

#[cfg(windows)]
pub(super) fn read_docker_pipe<P: Read + AsRawHandle>(
    pipe: &mut P,
    buffer: &mut [u8],
) -> io::Result<Option<usize>> {
    let mut available = 0_u32;
    // SAFETY: the borrowed child pipe handle stays live for this call; no bytes are copied.
    let result = unsafe {
        PeekNamedPipe(
            pipe.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            &mut available,
            std::ptr::null_mut(),
        )
    };
    if result == 0 {
        let error = io::Error::last_os_error();
        return if matches!(
            error.raw_os_error(),
            Some(code) if [ERROR_BROKEN_PIPE, ERROR_NO_DATA, ERROR_PIPE_NOT_CONNECTED]
                .contains(&(code as u32))
        ) {
            Ok(Some(0))
        } else {
            Err(error)
        };
    }
    if available == 0 {
        return Ok(None);
    }
    let read_size = buffer.len().min(available as usize);
    pipe.read(&mut buffer[..read_size]).map(Some)
}

#[cfg(not(windows))]
pub(super) fn read_docker_pipe(
    pipe: &mut impl Read,
    buffer: &mut [u8],
) -> io::Result<Option<usize>> {
    pipe.read(buffer).map(Some)
}

/// Run the original prefix-retaining provider pipe pump with its owned reap fence.
#[allow(clippy::too_many_arguments)]
pub fn docker_output_stream_bounded(
    clock: Rc<dyn Clock>,
    arguments: &[String],
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    program: &str,
    cancel: Option<&RunCancellation>,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    docker_output_stream_bounded_stdin(
        clock,
        arguments,
        Stdio::null(),
        target,
        phase,
        deadline,
        output,
        max_bytes,
        program,
        cancel,
        DiagnosticRetention::Prefix,
    )
}

/// Complete-retaining variant of [`docker_output_stream_bounded`] for a
/// caller that both classifies its failure and reports it.
///
/// The returned diagnostic is the RAW, unredacted complete stderr stream (up
/// to the raw capture budget), so exact absence matchers compare the whole
/// daemon response. A caller that reports the failure passes this complete
/// capture to [`docker_command_failure`], which redacts before its display
/// cut. An over-budget stream collapses to a fixed content-free marker that
/// no absence matcher accepts.
#[allow(clippy::too_many_arguments)]
pub(super) fn docker_output_stream_bounded_complete(
    clock: Rc<dyn Clock>,
    arguments: &[String],
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    program: &str,
    cancel: Option<&RunCancellation>,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    docker_output_stream_bounded_stdin(
        clock,
        arguments,
        Stdio::null(),
        target,
        phase,
        deadline,
        output,
        max_bytes,
        program,
        cancel,
        DiagnosticRetention::Complete,
    )
}

/// Tail-retaining variant of [`docker_output_stream_bounded`] for the build
/// path: the builder's failure summary ENDS the stderr stream, so the
/// returned diagnostic is the REDACTED stream's last 4 KiB under a
/// `<truncated>` marker instead of the leading progress bytes (redaction runs
/// on the complete capture — see `retain_diagnostic_tail` — never on a
/// pre-cut tail). Every other caller matches leading capability lines and
/// keeps the prefix.
#[allow(clippy::too_many_arguments)]
pub fn docker_output_stream_bounded_tail(
    clock: Rc<dyn Clock>,
    arguments: &[String],
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    program: &str,
    cancel: Option<&RunCancellation>,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    docker_output_stream_bounded_stdin(
        clock,
        arguments,
        Stdio::null(),
        target,
        phase,
        deadline,
        output,
        max_bytes,
        program,
        cancel,
        DiagnosticRetention::Tail,
    )
}

/// Same bounded pump with an explicit stdin source. Feeding bytes from an
/// already-written file keeps the child's stdin out of the poll loop: the OS
/// drains it without backpressure against the deadline.
#[allow(clippy::too_many_arguments)]
fn docker_output_stream_bounded_stdin(
    clock: Rc<dyn Clock>,
    arguments: &[String],
    stdin: Stdio,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    program: &str,
    cancel: Option<&RunCancellation>,
    retention: DiagnosticRetention,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    let mut command = Command::new(program);
    command.args(arguments).stdin(stdin);
    docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        output,
        max_bytes,
        &mut std::io::sink(),
        usize::MAX,
        cancel,
        retention,
    )
}

/// A spawn failure the host can clear in scheduler time: fork at the pid
/// limit (EAGAIN), overcommit memory (ENOMEM), or an executable that some
/// process still holds open for writing (ETXTBSY). That writer is either the
/// binary being replaced under us, or a descriptor inherited by a child that
/// another thread of this process forked and has not yet exec'd: such a child
/// carries every descriptor this process held at the fork, including the
/// write handle of an executable written moments earlier, until its own exec
/// closes it. Every other failure is a real refusal.
pub(super) fn spawn_failure_is_transient(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::OutOfMemory | io::ErrorKind::ExecutableFileBusy
    )
}

/// Spawns a host command, retrying only the transient host-pressure classes
/// (`spawn_failure_is_transient`) before giving up. The returned error keeps
/// its kind and raw OS code so a failure is self-classifying instead of an
/// opaque "could not spawn". This synchronous host-operation retry precedes
/// the provider execution deadline (at most five 200 ms backoffs). Its callers
/// refuse virtual clocks; Clock::sleep is asynchronous and cannot be pumped
/// inside this blocking provider without nesting a runtime.
pub fn spawn_host_command_retried(command: &mut Command) -> io::Result<std::process::Child> {
    retry_host_spawn(|| command.spawn(), || thread::sleep(HOST_SPAWN_BACKOFF))
}

/// Spawn attempts, including the first, before a transient failure is final.
const HOST_SPAWN_ATTEMPTS: u32 = 6;
/// Spacing between transient spawn attempts.
pub(super) const HOST_SPAWN_BACKOFF: Duration = Duration::from_millis(200);

/// The one retry decision shared by the sync and async spawn loops: a
/// transient refusal earns another attempt until the attempt budget is spent;
/// the final attempt always returns its outcome.
fn retries_host_spawn(attempt: u32, error: &io::Error) -> bool {
    attempt < HOST_SPAWN_ATTEMPTS && spawn_failure_is_transient(error)
}

pub(super) fn retry_host_spawn<T>(
    mut spawn: impl FnMut() -> io::Result<T>,
    mut backoff: impl FnMut(),
) -> io::Result<T> {
    let mut attempt = 1;
    loop {
        match spawn() {
            Err(error) if retries_host_spawn(attempt, &error) => backoff(),
            outcome => return outcome,
        }
        attempt += 1;
    }
}

/// How one async spawn attempt failed, relative to whether an OS process exists.
#[derive(Debug)]
pub(super) enum AsyncSpawnFailure {
    /// The OS refused the spawn itself; no child exists, so a transient class
    /// may be retried without running the command twice.
    BeforeChild(io::Error),
    /// The std spawn succeeded but Tokio's reactor registration (pipes, pidfd,
    /// SIGCHLD) failed afterwards. That child is already running and Tokio has
    /// dropped it without kill-on-drop custody, so retrying would start a
    /// second concurrent client (a second `docker create`, `network create` or
    /// `exec`). This is final whatever its error class.
    AfterChild(io::Error),
}

/// The async counterpart of [`retry_host_spawn`]: the same decision and
/// spacing, but the backoff sleeps on the injected clock instead of blocking
/// the `LocalSet` thread, dropping the future abandons the retry, and only a
/// refusal that created no child is ever retried.
///
/// The backoff spans whatever the clock's timeline says: on a real clock it is
/// real time in which the transient condition (a sibling fork reaching exec, a
/// pid or memory limit easing) can clear. On a virtual clock (paused or `SimClock`)
/// it spans no real time, so the absorption only holds on the real
/// clock; virtual-clock callers keep the attempt count and its observable
/// virtual delay, not the real-time window.
pub(super) async fn retry_host_spawn_async<T>(
    clock: &Rc<dyn Clock>,
    mut spawn: impl FnMut() -> Result<T, AsyncSpawnFailure>,
) -> io::Result<T> {
    let mut attempt = 1;
    loop {
        match spawn() {
            Ok(spawned) => return Ok(spawned),
            Err(AsyncSpawnFailure::BeforeChild(error)) if retries_host_spawn(attempt, &error) => {
                clock
                    .clone()
                    .sleep(i64::try_from(HOST_SPAWN_BACKOFF.as_nanos()).unwrap_or(i64::MAX))
                    .await;
            }
            Err(AsyncSpawnFailure::BeforeChild(error) | AsyncSpawnFailure::AfterChild(error)) => {
                return Err(error);
            }
        }
        attempt += 1;
    }
}

/// Spawns one Docker task-mechanism CLI client through [`retry_host_spawn_async`].
///
/// `spawn_with` (Tokio's `tokio_unstable` API, part of this workspace's
/// compile contract in `rust/.cargo/config.toml`) separates the std spawn from
/// Tokio's post-spawn registration, so only a refusal of the spawn itself is
/// classified [`AsyncSpawnFailure::BeforeChild`] and eligible for retry.
pub(crate) async fn spawn_host_command_retried_async(
    command: &mut tokio::process::Command,
    clock: &Rc<dyn Clock>,
) -> io::Result<tokio::process::Child> {
    retry_host_spawn_async(clock, || {
        let mut is_std_spawn_refused = false;
        command
            .spawn_with(|std_command| {
                let spawned = std_command.spawn();
                is_std_spawn_refused = spawned.is_err();
                spawned
            })
            .map_err(|error| {
                if is_std_spawn_refused {
                    AsyncSpawnFailure::BeforeChild(error)
                } else {
                    AsyncSpawnFailure::AfterChild(error)
                }
            })
    })
    .await
}

/// Which part of the bounded stderr stream the returned diagnostic keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DiagnosticRetention {
    /// The raw leading 4 KiB, for capability probes and classifiers that
    /// read the leading line. A raw prefix is cut before redaction, so it must
    /// never reach a displayed diagnostic.
    Prefix,
    /// The redacted complete stream's last 4 KiB: build failure evidence ends
    /// the stream.
    Tail,
    /// The raw complete stream up to the raw capture budget, for callers that
    /// match exact absence on the unredacted text and also report failures
    /// (redacting the whole capture before the display cut).
    Complete,
}

/// Runs an already authority-bound host command with the common reap/output
/// fence, keeping the leading bytes of stderr as the returned diagnostic.
#[allow(clippy::too_many_arguments)]
pub fn docker_output_command_bounded(
    clock: Rc<dyn Clock>,
    command: Command,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    stderr_output: &mut impl Write,
    stderr_max_bytes: usize,
    cancel: Option<&RunCancellation>,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    docker_output_command_bounded_retention(
        clock,
        command,
        target,
        phase,
        deadline,
        output,
        max_bytes,
        stderr_output,
        stderr_max_bytes,
        cancel,
        DiagnosticRetention::Prefix,
    )
}

/// Runs an already authority-bound host command with the common reap/output fence.
///
/// `cancel` is the image pool's operator-shutdown source: the poll loop
/// observes it within one `DOCKER_EXEC_POLL_NS` slice and stops the child
/// process group through the same kill/reap fence the error path uses, so a
/// shutdown never waits out a stage-length deadline (builds and commits run
/// under 30-minute bounds). The daemon-side work ends with the client's
/// disconnect; owned containers are reclaimed by the worker's close.
/// Both streams must reach EOF before returning status. The separately bounded
/// stderr sink can retain complete private evidence; the returned diagnostic
/// retention cannot establish completeness. Callers still flush their own sinks.
#[allow(clippy::too_many_arguments)]
pub(super) fn docker_output_command_bounded_retention(
    clock: Rc<dyn Clock>,
    command: Command,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut impl Write,
    max_bytes: usize,
    stderr_output: &mut impl Write,
    stderr_max_bytes: usize,
    cancel: Option<&RunCancellation>,
    retention: DiagnosticRetention,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    docker_output_command_bounded_retention_with_stderr_policy(
        clock,
        command,
        target,
        phase,
        deadline,
        output,
        max_bytes,
        stderr_output,
        stderr_max_bytes,
        cancel,
        retention,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn docker_output_command_bounded_retention_with_stderr_policy(
    clock: Rc<dyn Clock>,
    mut command: Command,
    target: &str,
    phase: EvalExecutionPhase,
    deadline: Duration,
    output: &mut (impl Write + ?Sized),
    max_bytes: usize,
    stderr_output: &mut impl Write,
    stderr_max_bytes: usize,
    cancel: Option<&RunCancellation>,
    retention: DiagnosticRetention,
    allow_stderr_overflow: bool,
) -> Result<(std::process::ExitStatus, Vec<u8>), EvalExecutionError> {
    if clock.is_virtual() {
        return Err(EvalExecutionError::RuntimeContext(
            "bounded Docker provider output requires a real clock",
        ));
    }
    if cancel.is_some_and(|cancel| cancel.is_cancelled()) {
        return Err(EvalExecutionError::Cancelled);
    }
    let deadline_ns = provider_deadline_ns(&clock, deadline);
    if deadline.is_zero() {
        return Err(EvalExecutionError::Timeout {
            phase,
            timeout: deadline,
        });
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = spawn_host_command_retried(&mut command).map_err(|error| {
        EvalExecutionError::ProcessSpawn(format!("bounded Docker output: {error}"))
    })?;
    let mut stdout = child.stdout.take().ok_or_else(|| {
        EvalExecutionError::ProcessFailure("bounded Docker stdout missing".to_owned())
    })?;
    let mut stderr = child.stderr.take().ok_or_else(|| {
        EvalExecutionError::ProcessFailure("bounded Docker stderr missing".to_owned())
    })?;
    #[cfg(not(windows))]
    if super::super::engine_exec::set_nonblocking(&stdout).is_err()
        || super::super::engine_exec::set_nonblocking(&stderr).is_err()
    {
        super::super::engine_exec::stop_docker_child_group(&mut child);
        if !super::super::engine_exec::reap_docker_child(&clock, &mut child) {
            return Err(EvalExecutionError::TerminalUncertainty {
                phase,
                container: target.to_owned(),
                reason: "bounded Docker child could not be reaped".to_owned(),
            });
        }
        return Err(EvalExecutionError::ProcessFailure(
            "bounded Docker pipe setup failed".to_owned(),
        ));
    }
    let mut stdout_done = false;
    let mut stderr_done = false;
    let mut stderr_retained = Vec::new();
    // Tail and complete retention capture the raw stream whole (up to a raw
    // budget) so redaction runs with full context; the flag latches when the
    // budget collapsed the capture to the fixed overflow marker.
    let mut has_capture_overflowed = false;
    let mut stdout_bytes = 0usize;
    let mut stderr_bytes = 0usize;
    let mut status = None;
    let mut exited_at = None;
    let mut buffer = [0_u8; 8192];
    let outcome = loop {
        let now = clock.now_ns();
        let mut made_progress = false;
        if cancel.is_some_and(|cancel| cancel.is_cancelled()) {
            break Err(EvalExecutionError::Cancelled);
        }
        if now >= deadline_ns {
            break Err(EvalExecutionError::Timeout {
                phase,
                timeout: deadline,
            });
        }
        if status.is_none() {
            match child.try_wait() {
                Ok(Some(terminal)) => {
                    status = Some(terminal);
                    exited_at = Some(now);
                    made_progress = true;
                }
                Ok(None) => {}
                Err(_) => {
                    break Err(EvalExecutionError::ProcessFailure(
                        "bounded Docker child status failed".to_owned(),
                    ));
                }
            }
        }
        if let Some(exited_at) = exited_at
            && now.saturating_sub(exited_at) >= 2_000_000_000
            && !(stdout_done && stderr_done)
        {
            break Err(EvalExecutionError::ProcessFailure(
                "bounded Docker child left output pipes open".to_owned(),
            ));
        }
        if !stdout_done {
            match read_docker_pipe(&mut stdout, &mut buffer) {
                Ok(Some(0)) => {
                    stdout_done = true;
                    made_progress = true;
                }
                Ok(Some(read)) => {
                    made_progress = true;
                    if read > max_bytes.saturating_sub(stdout_bytes) {
                        break Err(EvalExecutionError::BoundedOutputTooLarge);
                    }
                    stdout_bytes += read;
                    if output.write_all(&buffer[..read]).is_err() {
                        break Err(EvalExecutionError::ArtifactCollection(
                            "could not write bounded Docker output".to_owned(),
                        ));
                    }
                }
                Ok(None) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    break Err(EvalExecutionError::ProcessFailure(
                        "bounded Docker stdout read failed".to_owned(),
                    ));
                }
            }
        }
        if !stderr_done {
            match read_docker_pipe(&mut stderr, &mut buffer) {
                Ok(Some(0)) => {
                    stderr_done = true;
                    made_progress = true;
                }
                Ok(Some(read)) => {
                    made_progress = true;
                    if read > stderr_max_bytes.saturating_sub(stderr_bytes) {
                        if !allow_stderr_overflow {
                            break Err(EvalExecutionError::BoundedOutputTooLarge);
                        }
                        has_capture_overflowed = true;
                        stderr_bytes = stderr_max_bytes;
                    } else {
                        stderr_bytes += read;
                        if stderr_output.write_all(&buffer[..read]).is_err() {
                            break Err(EvalExecutionError::ArtifactCollection(
                                "could not write bounded Docker stderr".to_owned(),
                            ));
                        }
                        match retention {
                            DiagnosticRetention::Prefix => {
                                retain_diagnostic_prefix(&mut stderr_retained, &buffer[..read]);
                            }
                            DiagnosticRetention::Tail | DiagnosticRetention::Complete => {
                                retain_diagnostic_tail(
                                    &mut stderr_retained,
                                    &buffer[..read],
                                    &mut has_capture_overflowed,
                                );
                            }
                        }
                    }
                }
                Ok(None) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    break Err(EvalExecutionError::ProcessFailure(
                        "bounded Docker stderr read failed".to_owned(),
                    ));
                }
            }
        }
        if stdout_done
            && stderr_done
            && let Some(status) = status
        {
            break Ok((
                status,
                match retention {
                    // Raw evidence: the caller matches it and, for a complete
                    // capture, redacts it whole before any display cut.
                    DiagnosticRetention::Prefix => stderr_retained,
                    DiagnosticRetention::Complete
                        if allow_stderr_overflow && has_capture_overflowed =>
                    {
                        WITHHELD_DOCKER_DIAGNOSTIC.as_bytes().to_vec()
                    }
                    DiagnosticRetention::Complete => stderr_retained,
                    // Redact with the complete capture's context intact, then
                    // keep the tail within the public diagnostic bound.
                    DiagnosticRetention::Tail => {
                        finalize_tail_diagnostic(stderr_retained, has_capture_overflowed)
                    }
                },
            ));
        }
        if !made_progress {
            thread::sleep(Duration::from_nanos(
                deadline_ns
                    .saturating_sub(clock.now_ns())
                    .clamp(1, DOCKER_EXEC_POLL_NS) as u64,
            ));
        }
    };
    if outcome.is_err() {
        super::super::engine_exec::stop_docker_child_group(&mut child);
    }
    if !super::super::engine_exec::reap_docker_child(&clock, &mut child) {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase,
            container: target.to_owned(),
            reason: "bounded Docker child could not be reaped".to_owned(),
        });
    }
    outcome
}

pub(super) fn retain_diagnostic_prefix(captured: &mut Vec<u8>, bytes: &[u8]) {
    let retained = bytes.len().min(4096usize.saturating_sub(captured.len()));
    captured.extend_from_slice(&bytes[..retained]);
}

/// Raw stderr retention budget for the tail diagnostic. Redaction requires
/// the COMPLETE stream context — any cut before redaction can orphan a secret
/// value from the field name the redactor recognizes, across chunk and line
/// boundaries alike — so capture retains the whole stream up to this budget
/// and never tail-truncates mid-stream. 1 MiB bounds memory per concurrent
/// build while covering real builder output.
const DIAGNOSTIC_RAW_CAP: usize = 1 << 20;

/// The fixed content-free marker an over-budget capture collapses to. The
/// diagnostic then honestly reports the overflow instead of presenting a
/// misleading partial tail (or a fabricated rate-limit/classification match).
const DIAGNOSTIC_OVERFLOW: &[u8] = b"<truncated: stderr exceeded the diagnostic capture budget>\n";

/// Retains raw stderr for the tail or complete diagnostic: the whole stream up to
/// [`DIAGNOSTIC_RAW_CAP`]. Past the budget the capture collapses to
/// [`DIAGNOSTIC_OVERFLOW`] and stays there; `overflowed` latches so later
/// reads cannot append content after the marker.
pub(super) fn retain_diagnostic_tail(captured: &mut Vec<u8>, bytes: &[u8], overflowed: &mut bool) {
    if *overflowed {
        return;
    }
    if captured.len() + bytes.len() > DIAGNOSTIC_RAW_CAP {
        *overflowed = true;
        *captured = DIAGNOSTIC_OVERFLOW.to_vec();
        return;
    }
    captured.extend_from_slice(bytes);
}

/// Finalizes a tail capture: redacts the COMPLETE stream with its full
/// context intact, then keeps the tail within the public 4 KiB diagnostic
/// bound on a char boundary under a `<truncated>` marker. Redaction precedes
/// the tail cut, so the cut can only split benign or already-masked text. An
/// overflowed capture is already the fixed content-free marker.
pub(super) fn finalize_tail_diagnostic(captured: Vec<u8>, overflowed: bool) -> Vec<u8> {
    const CAP: usize = 4096;
    const MARKER: &str = "<truncated>\n";
    if overflowed {
        return captured;
    }
    let redacted = aiperf_core::model::exchange::redact::redact_error_detail(
        &String::from_utf8_lossy(&captured),
    );
    if redacted.len() <= CAP {
        return redacted.into_bytes();
    }
    let mut tail = redacted.len() - (CAP - MARKER.len());
    while !redacted.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{MARKER}{}", &redacted[tail..]).into_bytes()
}

/// Match complete bounded evidence for an absent image or its Docker Hub alias.
pub fn is_exact_missing_image_diagnostic(diagnostic: &[u8], tag: &str, output: &[u8]) -> bool {
    if !(output.is_empty() || output == b"\n" || output == b"[]\n") {
        return false;
    }
    let without_registry = tag.strip_prefix("docker.io/").unwrap_or(tag);
    let familiar = without_registry
        .strip_prefix("library/")
        .filter(|repository| !repository.contains('/'))
        .unwrap_or(without_registry);
    diagnostic == format!("Error response from daemon: No such image: {tag}\n").as_bytes()
        || diagnostic
            == format!("Error response from daemon: No such image: {familiar}\n").as_bytes()
}

pub(super) fn is_exact_missing_reward_diagnostic(
    diagnostic: &[u8],
    source: &str,
    container: &str,
    archive_is_empty: bool,
) -> bool {
    archive_is_empty
        && diagnostic
            == format!(
            "Error response from daemon: Could not find the file {source} in container {container}\n"
        )
        .as_bytes()
}

/// Resolve one exact full container ID under the original Compose ownership filters.
pub fn compose_service_container(
    clock: Rc<dyn Clock>,
    project: &ComposeProjectId,
    service: &ComposeServiceName,
    phase: EvalExecutionPhase,
    deadline: Option<Duration>,
) -> Result<String, EvalExecutionError> {
    let mut arguments = vec![
        "container".to_owned(),
        "ls".to_owned(),
        "--all".to_owned(),
        "--quiet".to_owned(),
        // Authority admission compares against the daemon's exact full Id.
        "--no-trunc".to_owned(),
    ];
    for filter in compose_ownership_filters(project) {
        arguments.extend(["--filter".to_owned(), filter]);
    }
    arguments.extend([
        "--filter".to_owned(),
        format!("label=com.docker.compose.service={}", service.as_str()),
    ]);
    let output = docker_output_bounded(clock, arguments, project.as_str(), phase, deadline)?;
    let containers = parse_exact_ids(
        &output,
        &format!(
            "Compose service {:?} lookup for project {:?}",
            service.as_str(),
            project.as_str()
        ),
    )?;
    match containers.as_slice() {
        [] => Err(EvalExecutionError::ContainerTeardown {
            container: project.as_str().to_owned(),
            reason: format!("Compose service {:?} is absent", service.as_str()),
        }),
        [container] => Ok(container.clone()),
        _ => Err(EvalExecutionError::ContainerTeardown {
            container: project.as_str().to_owned(),
            reason: format!(
                "Compose service {:?} has ambiguous containers",
                service.as_str()
            ),
        }),
    }
}

/// Exact project and run ownership filters used by actual Compose resource queries.
pub fn compose_ownership_filters(project: &ComposeProjectId) -> Vec<String> {
    let mut filters = vec![format!(
        "label=com.docker.compose.project={}",
        project.as_str()
    )];
    for (name, value) in project.ownership_labels() {
        filters.push(format!("label={name}={value}"));
    }
    filters
}

#[cfg(test)]
mod output_diagnostics_tests {
    use std::collections::BTreeMap;

    use super::super::super::{RetainedOutputStream, SecretValue};
    use super::{
        EvalExecutionPhase, docker_command_failure, docker_command_kind, redact_retained_output,
    };

    #[test]
    fn command_failure_reports_status_phase_target_and_empty_stderr() {
        assert_eq!(
            docker_command_failure(
                docker_command_kind(Some("exec")),
                "main-container",
                EvalExecutionPhase::Agent,
                "exit status: 1",
                " \n",
            ),
            "docker exec (agent, target=\"main-container\") failed: status=exit status: 1; stderr=<empty>"
        );
        assert_eq!(docker_command_kind(Some("secret-argv")), "docker command");
    }

    #[test]
    fn command_failure_preserves_signal_and_redacts_stderr_credentials() {
        let message = docker_command_failure(
            docker_command_kind(Some("exec")),
            "main-container",
            EvalExecutionPhase::Agent,
            "signal: 9 (SIGKILL)",
            "failed: password=do-not-print\n",
        );
        assert!(message.contains("status=signal: 9 (SIGKILL); stderr=failed:"));
        assert!(message.contains("<redacted>"));
        assert!(!message.contains("do-not-print"));
        assert!(message.starts_with("docker exec (agent, target=\"main-container\") failed:"));
    }

    #[test]
    fn command_failure_bounds_the_redacted_tail_at_a_utf8_boundary() {
        let stderr = format!("{}final error", "é".repeat(3000));
        let message = docker_command_failure(
            "docker exec",
            "main-container",
            EvalExecutionPhase::Agent,
            "exit status: 2",
            &stderr,
        );
        let (_, tail) = message.split_once("stderr=").unwrap();
        assert!(tail.len() <= 4096);
        assert!(tail.starts_with("<truncated>\n"));
        assert!(tail.ends_with("final error"));
    }

    const HEAD: usize = RetainedOutputStream::HEAD_BYTES;
    const TAIL: usize = RetainedOutputStream::TAIL_BYTES;

    fn secrets(value: &str) -> BTreeMap<String, SecretValue> {
        BTreeMap::from([("TOKEN".to_owned(), SecretValue::new(value))])
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }

    #[test]
    fn contiguous_retention_redacts_a_secret_across_the_head_boundary() {
        let mut bytes = vec![b'a'; HEAD - 4];
        bytes.extend_from_slice(b"TOPSECRETVALUE");
        bytes.extend(vec![b'b'; 100]);
        let mut stream = RetainedOutputStream::default();
        for chunk in bytes.chunks(777) {
            stream.push(chunk);
        }
        redact_retained_output(&mut stream, &secrets("TOPSECRETVALUE"));
        let mut expected = vec![b'a'; HEAD - 4];
        expected.extend_from_slice(b"[REDACTED]");
        expected.extend(vec![b'b'; 100]);
        assert_eq!(stream.retained(), expected);
        assert_eq!(stream.observed_bytes(), bytes.len() as u64);
        assert_eq!(stream.omitted_at(), None);
        assert!(stream.is_redacted());
    }

    #[test]
    fn retention_without_a_secret_is_unredacted_and_exactly_accounted() {
        let mut stream = RetainedOutputStream::default();
        stream.push(b"PASSED tests/test_x.py::test_y\n");
        redact_retained_output(&mut stream, &secrets("TOPSECRETVALUE"));
        assert!(!stream.is_redacted());
        assert!(!stream.is_withheld());
        assert_eq!(stream.retained(), b"PASSED tests/test_x.py::test_y\n");
        assert_eq!(
            stream.observed_bytes(),
            stream.retained().len() as u64 + stream.omitted_bytes()
        );
    }

    #[test]
    fn cut_retention_masks_secret_fragments_on_both_sides_of_the_omission() {
        let mut bytes = vec![b'a'; HEAD - 6];
        bytes.extend_from_slice(b"TOPSEC"); // head ends inside the secret
        bytes.extend_from_slice(b"RETVALUE omitted middle ");
        bytes.extend_from_slice(b"VALUE"); // tail starts inside a secret
        let mut tail = b"tail TOPSECRETVALUE tail".to_vec();
        tail.extend(vec![b'c'; TAIL - tail.len() - 5]);
        bytes.extend_from_slice(&tail);
        let mut stream = RetainedOutputStream::default();
        stream.push(&bytes);
        assert_eq!(stream.omitted_at(), Some(HEAD));
        redact_retained_output(&mut stream, &secrets("TOPSECRETVALUE"));
        let retained = stream.retained();
        for fragment in [&b"TOPSEC"[..], b"VALUE", b"TOPSECRETVALUE"] {
            assert!(!contains(&retained, fragment), "{fragment:?} leaked");
        }
        let head = stream.omitted_at().unwrap();
        assert!(retained[..head].ends_with(b"a[REDACTED]"));
        assert!(retained[head..].starts_with(b"[REDACTED]tail [REDACTED] tail"));
        assert_eq!(stream.observed_bytes(), bytes.len() as u64);
        assert!(stream.is_redacted());
    }

    #[test]
    fn unredactable_content_is_withheld_with_its_accounting() {
        let mut stream = RetainedOutputStream::default();
        stream.push(&vec![b'z'; HEAD + TAIL + 1]);
        redact_retained_output(&mut stream, &secrets("z"));
        assert!(stream.is_withheld());
        assert!(!stream.is_redacted());
        assert!(stream.retained().is_empty());
        assert_eq!(stream.observed_bytes(), (HEAD + TAIL + 1) as u64);
        assert_eq!(stream.omitted_bytes(), stream.observed_bytes());
        assert_eq!(stream.omitted_at(), None);
        // Later output is counted but never resurrects withheld content.
        stream.push(b"late");
        assert!(stream.retained().is_empty());
        assert_eq!(stream.observed_bytes(), (HEAD + TAIL + 5) as u64);
        assert_eq!(stream.omitted_bytes(), stream.observed_bytes());
    }
}
