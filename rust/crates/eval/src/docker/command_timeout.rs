// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Recoverable guarded command deadlines, distinct from trial cancellation.

use std::{io, rc::Rc, time::Duration};

use aiperf_core::clock::Clock;
use tokio::{io::AsyncReadExt, process::Command};

use super::process::{
    PendingCapturedDockerExec, TERMINAL_DOCKER_CLEANUP_NS, docker_exec_arguments,
    docker_exec_captured_async,
};
use super::{DockerExecOutput, DockerExecRequest, EvalExecutionError, EvalExecutionPhase};
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::execution::contracts::execution::DockerCommandCleanupFence;
pub(super) use crate::execution::contracts::execution::{
    AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET,
};

const MAX_GROUP_HEADER_BYTES: usize = 65_536;

pub(crate) const AUTHORITY_EXECUTABLE: &str = "/aiperf-command-authority/command-authority";
#[cfg(unix)]
const MAX_AUTHORITY_BYTES: usize = 16 * 1024 * 1024;
use crate::execution::command_authority::BYTES as AUTHORITY_BYTES;

mod authority;
mod session;
pub(super) use session::start_session;

pub fn append_authority_mounts(
    arguments: &mut Vec<String>,
    workspace: &std::path::Path,
    target: Option<&str>,
) -> Result<(), EvalExecutionError> {
    authority::append_mounts(arguments, workspace, target).map_err(|_| {
        EvalExecutionError::UnsupportedEnforcement("immutable command authority staging")
    })
}

/// Read-only admission half of [`append_authority_mounts`]: canonicalizes the
/// workspace and applies the authority's reserved-path rules, returning the
/// canonical root without creating directories or writing bytes. The task
/// mechanism's admission stays free of host effects; staging writes happen on
/// its asynchronous pending-open path, before intent when ownership is recorded.
#[cfg(unix)]
pub(crate) fn validate_authority_staging(
    workspace: &std::path::Path,
    target: Option<&str>,
) -> Result<std::path::PathBuf, EvalExecutionError> {
    authority::validate_workspace(workspace, target).map_err(|_| {
        EvalExecutionError::UnsupportedEnforcement("immutable command authority staging")
    })
}

/// Non-unix builds have no bind-mount boundary; validation refuses exactly as
/// staging would.
#[cfg(not(unix))]
pub(crate) fn validate_authority_staging(
    _workspace: &std::path::Path,
    _target: Option<&str>,
) -> Result<std::path::PathBuf, EvalExecutionError> {
    Err(EvalExecutionError::UnsupportedEnforcement(
        "immutable command authority staging",
    ))
}

/// Re-admission of a created task's inspect record for the task mechanism:
/// the same mount and mask proof the per-command admission requires, over
/// the daemon's own inspect bytes. Task containers carry no capability drops
/// or no-new-privileges (Harbor parity), so admission proves the authority
/// boundary, not a restricted capability set.
pub fn validate_authority_inspect(bytes: &[u8], container: &str) -> Result<(), EvalExecutionError> {
    authority::validate_inspect(bytes, container)
        .map(|_| ())
        .map_err(|_| {
            EvalExecutionError::UnsupportedEnforcement("immutable command authority inspection")
        })
}

/// Appends the writable task-workspace bind to a `docker create` argv.
///
/// The bind is `--mount type=bind`, never `--volume`: a `--volume` source the
/// daemon cannot see (a containerized or remote daemon that does not share
/// this process's TMPDIR) is silently auto-created empty and root-owned on
/// the daemon host, so the task would run against a workspace that diverges
/// from the one staged here and the run would look healthy. `--mount` fails
/// the create closed instead (see `classify_invisible_bind_source`). Callers
/// append it BEFORE [`append_authority_mounts`], whose alias mask must
/// shadow this writable bind. The source is canonicalized, the same root the
/// authority stages under, so the daemon-reported alias is the path the
/// authority admission masks. A comma, quote, or control byte cannot be
/// carried through the `--mount` field syntax unambiguously and is refused.
pub fn append_workspace_bind(
    arguments: &mut Vec<String>,
    workspace: &std::path::Path,
    target: &str,
) -> Result<(), EvalExecutionError> {
    let canonical = std::fs::canonicalize(workspace).map_err(|error| {
        EvalExecutionError::Materialization(format!("workspace bind source: {error}"))
    })?;
    let source = canonical.to_str().ok_or_else(|| {
        EvalExecutionError::Materialization("workspace bind source is not UTF-8".to_owned())
    })?;
    let unrepresentable = |value: &str| {
        value.is_empty() || value.contains([',', '"']) || value.chars().any(char::is_control)
    };
    if unrepresentable(source) || unrepresentable(target) {
        return Err(EvalExecutionError::Materialization(format!(
            "workspace bind cannot be expressed as a Docker bind mount: {source} -> {target}"
        )));
    }
    arguments.extend([
        "--mount".to_owned(),
        format!("type=bind,source={source},target={target}"),
    ]);
    Ok(())
}

/// Whether this build carries the static command-authority helper.
///
/// This reads the same compiled-in bytes `require_authority` refuses on, so
/// the environment factory's construction preflight and the per-command
/// admission can never disagree (degraded builds embed an empty
/// marker).
pub fn command_authority_available() -> bool {
    !AUTHORITY_BYTES.is_empty()
}

/// Bounded process-group identity decoded by the original authority wire parser.
#[derive(Debug, PartialEq, Eq)]
pub struct ProcessGroup {
    /// Exact framed process-group leader.
    pub pgid: u32,
    /// Exact framed process start identity.
    pub start: u64,
    baseline: String,
}

/// Decode the original bounded authority identity header.
pub fn parse_group(header: &[u8]) -> io::Result<ProcessGroup> {
    let invalid = || io::Error::other("guarded process group proof is invalid");
    let text = std::str::from_utf8(header).map_err(|_| invalid())?;
    let mut fields = text.split_ascii_whitespace();
    if fields.next() != Some("AIPERF-PGID-v1") {
        return Err(invalid());
    }
    let pgid: u32 = fields
        .next()
        .ok_or_else(invalid)?
        .parse()
        .map_err(|_| invalid())?;
    let start: u64 = fields
        .next()
        .ok_or_else(invalid)?
        .parse()
        .map_err(|_| invalid())?;
    if !(2..=i32::MAX as u32).contains(&pgid) || start == 0 {
        return Err(invalid());
    }
    let mut identities = std::collections::BTreeSet::new();
    for field in fields {
        let (pid, birth) = field.split_once(':').ok_or_else(invalid)?;
        let pid: u32 = pid.parse().map_err(|_| invalid())?;
        let birth: u64 = birth.parse().map_err(|_| invalid())?;
        if pid == 0 || birth == 0 || !identities.insert((pid, birth)) || identities.len() > 4097 {
            return Err(invalid());
        }
    }
    if !identities.contains(&(pgid, start)) {
        return Err(invalid());
    }
    let baseline = identities
        .iter()
        .map(|(pid, birth)| format!("{pid}:{birth}"))
        .collect::<Vec<_>>()
        .join(" ");
    Ok(ProcessGroup {
        pgid,
        start,
        baseline,
    })
}

async fn drain(
    mut source: impl tokio::io::AsyncRead + Unpin,
    output: &mut Vec<u8>,
) -> io::Result<()> {
    let mut buffer = [0u8; 8192];
    loop {
        let count = source.read(&mut buffer).await?;
        if count == 0 {
            return Ok(());
        }
        let retained = count.min(MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(output.len()));
        output.extend_from_slice(&buffer[..retained]);
    }
}

/// Read one original bounded identity header from the actual helper stream.
pub async fn read_group(mut source: impl tokio::io::AsyncRead + Unpin) -> io::Result<ProcessGroup> {
    let invalid = || io::Error::other("invalid private command authority frame");
    let mut header = Vec::new();
    loop {
        let byte = source.read_u8().await?;
        if byte == b'\n' {
            return parse_group(&header);
        }
        if header.len() >= MAX_GROUP_HEADER_BYTES {
            return Err(invalid());
        }
        header.push(byte);
    }
}

#[cfg(test)]
async fn drain_authority(
    mut source: impl tokio::io::AsyncRead + Unpin,
    output: &mut Vec<u8>,
    group: &mut Option<ProcessGroup>,
    completion: &mut Option<i32>,
) -> io::Result<()> {
    *group = Some(read_group(&mut source).await?);
    drain_frames(source, output, completion).await
}

/// Drain the original bounded payload/completion framing to EOF.
pub async fn drain_frames(
    source: impl tokio::io::AsyncRead + Unpin,
    output: &mut Vec<u8>,
    completion: &mut Option<i32>,
) -> io::Result<()> {
    drain_frames_with(
        source,
        |bytes| {
            let retained = bytes
                .len()
                .min(MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(output.len()));
            output.extend_from_slice(&bytes[..retained]);
        },
        completion,
    )
    .await
}

async fn drain_frames_with(
    mut source: impl tokio::io::AsyncRead + Unpin,
    mut push: impl FnMut(&[u8]),
    completion: &mut Option<i32>,
) -> io::Result<()> {
    let invalid = || io::Error::other("invalid private command authority frame");
    let mut buffer = [0; 8192];
    loop {
        let kind = match source.read_u8().await {
            Ok(kind) => kind,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof && completion.is_some() => {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        if completion.is_some() {
            return Err(invalid());
        }
        let length = source.read_u32_le().await? as usize;
        match (kind, length) {
            (1, 1..=8192) => {
                let mut remaining = length;
                while remaining != 0 {
                    let count = source.read(&mut buffer[..remaining]).await?;
                    if count == 0 {
                        return Err(invalid());
                    }
                    push(&buffer[..count]);
                    remaining -= count;
                }
            }
            (2, 4) => {
                let code = source.read_i32_le().await?;
                if !(0..=255).contains(&code) {
                    return Err(invalid());
                }
                *completion = Some(code);
            }
            _ => return Err(invalid()),
        }
    }
}

// Every live output tail is checked for ambiguous credential prefixes, even on ordinary exit.
// Merge their coverage with complete matches; caps, deadlines and cancellation add no bypass.
fn redact_live_output(
    bytes: Vec<u8>,
    secrets: &std::collections::BTreeMap<super::EnvName, super::SecretValue>,
) -> Result<Vec<u8>, EvalExecutionError> {
    let mut values = secrets
        .values()
        .map(|secret| secret.exposed().as_bytes())
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    values
        .sort_unstable_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    // Bucket the sorted values by first byte: `remaining` is non-empty here, so
    // any value that is a prefix of it, or of which it is a prefix, shares its
    // first byte. Each offset then scans one bucket, and bucket order preserves
    // the sort, so the first-match selection below is unchanged.
    let mut buckets: [Vec<&[u8]>; 256] = std::array::from_fn(|_| Vec::new());
    for &value in &values {
        buckets[value[0] as usize].push(value);
    }
    let mut output = Vec::with_capacity(bytes.len().min(MAX_DOCKER_COMMAND_OUTPUT_BYTES));
    let mut cursor = 0;
    let mut span: Option<(usize, usize, bool)> = None;
    // Inspect every start position: consuming a complete match can hide an overlapping
    // credential. Merging coverage also prevents a suffix cut exposing an earlier match.
    for offset in 0..bytes.len() {
        let remaining = &bytes[offset..];
        let bucket = &buckets[bytes[offset] as usize];
        let is_incomplete = bucket
            .iter()
            .any(|value| remaining.len() < value.len() && value.starts_with(remaining));
        let end = if is_incomplete {
            bytes.len()
        } else if let Some(value) = bucket.iter().find(|value| remaining.starts_with(value)) {
            offset + value.len()
        } else {
            continue;
        };
        span = match span {
            Some((start, previous_end, is_partial)) if offset <= previous_end => {
                Some((start, previous_end.max(end), is_partial || is_incomplete))
            }
            Some(previous) => {
                let Some(next) = redact_live_span(&mut output, &bytes, cursor, previous)? else {
                    return Ok(output);
                };
                cursor = next;
                Some((offset, end, is_incomplete))
            }
            None => Some((offset, end, is_incomplete)),
        };
    }
    if let Some(last) = span {
        let Some(next) = redact_live_span(&mut output, &bytes, cursor, last)? else {
            return Ok(output);
        };
        cursor = next;
    }
    append_live_redacted(&mut output, &bytes[cursor..])?;
    Ok(output)
}

fn redact_live_span(
    output: &mut Vec<u8>,
    bytes: &[u8],
    cursor: usize,
    (start, end, is_incomplete): (usize, usize, bool),
) -> Result<Option<usize>, EvalExecutionError> {
    append_live_redacted(output, &bytes[cursor..start])?;
    if is_incomplete {
        return Ok(None);
    }
    append_live_redacted(output, b"[REDACTED]")?;
    Ok(Some(end))
}

fn append_live_redacted(output: &mut Vec<u8>, bytes: &[u8]) -> Result<(), EvalExecutionError> {
    if bytes.len() > MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(output.len()) {
        return Err(EvalExecutionError::ProcessFailure(
            "docker command output exceeds the maximum size".to_owned(),
        ));
    }
    output.extend_from_slice(bytes);
    Ok(())
}

fn uncertainty(request: &DockerExecRequest) -> EvalExecutionError {
    EvalExecutionError::TerminalUncertainty {
        phase: request.phase(),
        container: request.container().to_owned(),
        reason: "guarded command process group termination could not be proven".to_owned(),
    }
}

fn failed_admission_fence(
    request: &DockerExecRequest,
    cleanup: &mut Option<std::sync::Arc<DockerCommandCleanupFence>>,
) -> EvalExecutionError {
    let fence = std::sync::Arc::new(DockerCommandCleanupFence::new(
        request.container().to_owned(),
        request.phase(),
    ));
    fence.complete(Err(uncertainty(request)));
    *cleanup = Some(fence);
    uncertainty(request)
}

fn require_authority(
    bytes: &[u8],
    request: &DockerExecRequest,
    cleanup: &mut Option<std::sync::Arc<DockerCommandCleanupFence>>,
) -> Result<(), EvalExecutionError> {
    if !bytes.is_empty() {
        return Ok(());
    }
    let unavailable = || {
        EvalExecutionError::TerminalUncertainty {
        phase: request.phase(),
        container: request.container().to_owned(),
        reason: "static command-authority helper unavailable; command execution and timeout recovery refused"
            .to_owned(),
    }
    };
    let fence = std::sync::Arc::new(DockerCommandCleanupFence::new(
        request.container().to_owned(),
        request.phase(),
    ));
    fence.complete(Err(unavailable()));
    *cleanup = Some(fence);
    Err(unavailable())
}

async fn admit(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    deadline_ns: i64,
    cleanup: &mut Option<std::sync::Arc<DockerCommandCleanupFence>>,
) -> Result<(), EvalExecutionError> {
    // Host-daemon configuration, not a task executable or task-provided JSON, is authority.
    let child = Command::new("docker")
        .args([
            "inspect",
            "--type",
            "container",
            "--format",
            "{{json .}}",
            request.container(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| failed_admission_fence(request, cleanup))?;
    let mut pending = PendingCapturedDockerExec {
        child: Some(child),
        container: request.container().to_owned(),
        phase: request.phase(),
        cleanup,
    };
    let child = pending.child.as_mut().ok_or_else(|| uncertainty(request))?;
    let stdout = child.stdout.take().ok_or_else(|| uncertainty(request))?;
    let stderr = child.stderr.take().ok_or_else(|| uncertainty(request))?;
    let mut bytes = Vec::new();
    let mut discarded = Vec::new();
    let inspect_deadline = deadline_ns.min(clock.now_ns().saturating_add(3_000_000_000));
    let outcome = {
        let execution = async {
            tokio::join!(
                child.wait(),
                drain(stdout, &mut bytes),
                drain(stderr, &mut discarded)
            )
        };
        tokio::pin!(execution);
        let timer = clock
            .clone()
            .sleep(inspect_deadline.saturating_sub(clock.now_ns()));
        tokio::pin!(timer);
        tokio::select! { biased; result = &mut execution => Some(result), () = &mut timer => None }
    };
    let Some((status, stdout, stderr)) = outcome else {
        return Err(uncertainty(request));
    };
    if clock.now_ns() >= inspect_deadline
        || !status.map_err(|_| uncertainty(request))?.success()
        || stdout.is_err()
        || stderr.is_err()
    {
        return Err(uncertainty(request));
    }
    let mask_evidence = authority::validate_inspect(&bytes, request.container())
        .map_err(|_| uncertainty(request))?;
    tracing::debug!(
        ?mask_evidence,
        "guarded command authority admitted from daemon evidence"
    );
    pending.child.take();
    Ok(())
}

pub(super) async fn execute(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    is_command_deadline: bool,
    cleanup: &mut Option<std::sync::Arc<DockerCommandCleanupFence>>,
) -> Result<DockerExecOutput, EvalExecutionError> {
    if clock.is_virtual() || request.phase() != EvalExecutionPhase::Agent {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "live Docker process group execution",
        ));
    }
    require_authority(AUTHORITY_BYTES, request, cleanup)?;
    let [shell, flag, command] = request.public_arguments() else {
        return Err(EvalExecutionError::InvalidRecipe(
            "live Docker shell command",
        ));
    };
    if shell != "/bin/sh" || flag != "-lc" {
        return Err(EvalExecutionError::InvalidRecipe(
            "live Docker shell command",
        ));
    }
    let timeout = request.deadline();
    let deadline_ns = timeout.map(|timeout| {
        clock
            .now_ns()
            .saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64)
    });
    // Admission stays bounded even when the authored command has no deadline.
    admit(
        clock.clone(),
        request,
        deadline_ns.unwrap_or(i64::MAX),
        cleanup,
    )
    .await?;
    let mut arguments = docker_exec_arguments(request);
    arguments.truncate(arguments.len() - 3);
    arguments.extend([AUTHORITY_EXECUTABLE, "launch", command].map(str::to_owned));
    let child = Command::new("docker")
        .args(&arguments)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| failed_admission_fence(request, cleanup))?;
    let mut pending = PendingCapturedDockerExec {
        child: Some(child),
        container: request.container().to_owned(),
        phase: request.phase(),
        cleanup,
    };
    let child = pending.child.as_mut().ok_or_else(|| uncertainty(request))?;
    let mut stdout = child.stdout.take().ok_or_else(|| uncertainty(request))?;
    let stderr = child.stderr.take().ok_or_else(|| uncertainty(request))?;
    let launch_deadline =
        deadline_ns.unwrap_or_else(|| clock.now_ns().saturating_add(3_000_000_000));
    let group =
        read_group_before_deadline(clock.clone(), request, &mut stdout, launch_deadline).await?;
    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();
    let mut completion = None;
    let (status, is_timed_out) = {
        // Keep this future alive across termination: cancelling and reconstructing the deframer
        // would lose a partial frame. The same protected launcher must finish the original stream.
        let execution = capture_command(
            child.wait(),
            stdout,
            stderr,
            &mut stdout_bytes,
            &mut stderr_bytes,
            &mut completion,
        );
        tokio::pin!(execution);
        let timer = wait_for_deadline(clock.clone(), deadline_ns);
        tokio::pin!(timer);
        let outcome = tokio::select! {
            biased;
            result = &mut execution => Some(result),
            () = &mut timer => None,
        };
        if let Some(result) = outcome {
            if deadline_ns.is_some_and(|deadline| clock.now_ns() >= deadline) {
                return Err(uncertainty(request));
            }
            (result.map_err(|_| uncertainty(request))?, false)
        } else {
            let timeout = timeout.ok_or_else(|| uncertainty(request))?;
            if !is_command_deadline {
                return Err(EvalExecutionError::Timeout {
                    phase: request.phase(),
                    timeout,
                });
            }
            terminate_group(clock.clone(), request, &group).await?;
            let reap_timer = clock.clone().sleep(TERMINAL_DOCKER_CLEANUP_NS);
            tokio::pin!(reap_timer);
            let result = tokio::select! {
                biased;
                result = &mut execution => result,
                () = &mut reap_timer => return Err(uncertainty(request)),
            };
            (result.map_err(|_| uncertainty(request))?, true)
        }
    };
    // The host Docker client can survive a killed launcher while a descendant holds stderr open.
    // Only successful host exit AND the authenticated completion frame establish launcher survival.
    let code = authenticated_completion(request, Ok(status), Ok(()), Ok(()), completion)?;
    pending.child.take();
    let stdout_bytes = redact_live_output(stdout_bytes, request.secret_environment())?;
    let stderr_bytes = redact_live_output(stderr_bytes, request.secret_environment())?;
    if is_timed_out {
        Ok(DockerExecOutput::command_timeout(
            stdout_bytes,
            stderr_bytes,
        ))
    } else {
        Ok(DockerExecOutput::new(code, stdout_bytes, stderr_bytes))
    }
}

async fn capture_command(
    status: impl std::future::Future<Output = io::Result<std::process::ExitStatus>>,
    stdout: impl tokio::io::AsyncRead + Unpin,
    stderr: impl tokio::io::AsyncRead + Unpin,
    stdout_bytes: &mut Vec<u8>,
    stderr_bytes: &mut Vec<u8>,
    completion: &mut Option<i32>,
) -> io::Result<std::process::ExitStatus> {
    let host = async {
        let status = status.await?;
        if !status.success() {
            return Err(io::Error::other("command authority host failed"));
        }
        Ok(status)
    };
    let (status, (), ()) = tokio::try_join!(
        host,
        drain_frames(stdout, stdout_bytes, completion),
        drain(stderr, stderr_bytes),
    )?;
    Ok(status)
}

async fn read_group_before_deadline(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    source: impl tokio::io::AsyncRead + Unpin,
    deadline_ns: i64,
) -> Result<ProcessGroup, EvalExecutionError> {
    let header = read_group(source);
    tokio::pin!(header);
    let timer = wait_for_deadline(clock.clone(), Some(deadline_ns));
    tokio::pin!(timer);
    let group = tokio::select! {
        biased;
        result = &mut header => result.map_err(|_| uncertainty(request))?,
        () = &mut timer => return Err(uncertainty(request)),
    };
    if clock.now_ns() >= deadline_ns {
        return Err(uncertainty(request));
    }
    Ok(group)
}

async fn wait_for_deadline(clock: Rc<dyn Clock>, deadline_ns: Option<i64>) {
    match deadline_ns {
        Some(deadline) => {
            let remaining = deadline.saturating_sub(clock.now_ns());
            clock.sleep(remaining).await;
        }
        None => std::future::pending::<()>().await,
    }
}

fn authenticated_completion(
    request: &DockerExecRequest,
    status: io::Result<std::process::ExitStatus>,
    stdout_result: io::Result<()>,
    stderr_result: io::Result<()>,
    completion: Option<i32>,
) -> Result<i32, EvalExecutionError> {
    let status = status.map_err(|_| uncertainty(request))?;
    stdout_result.map_err(|_| uncertainty(request))?;
    stderr_result.map_err(|_| uncertainty(request))?;
    if status.code() != Some(0) {
        return Err(uncertainty(request));
    }
    completion.ok_or_else(|| uncertainty(request))
}

async fn terminate_group(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    group: &ProcessGroup,
) -> Result<(), EvalExecutionError> {
    let pgid = group.pgid.to_string();
    let start = group.start.to_string();
    let helper = DockerExecRequest::new(
        request.container(),
        [
            AUTHORITY_EXECUTABLE,
            "terminate",
            &pgid,
            &start,
            &group.baseline,
        ],
        request.public_environment().clone(),
        request.secret_environment().clone(),
    )
    .with_phase(
        request.phase(),
        request.user(),
        request.workdir(),
        request.network_lease(),
        Some(Duration::from_secs(3)),
    );
    let mut helper_cleanup = None;
    let proof = docker_exec_captured_async(
        clock,
        request.container(),
        docker_exec_arguments(&helper),
        request.phase(),
        helper.deadline(),
        request.secret_environment(),
        &mut helper_cleanup,
    )
    .await
    .map_err(|_| uncertainty(request))?;
    if proof.exit_code() != 0 {
        return Err(uncertainty(request));
    }
    Ok(())
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "../../tests/docker/support/authority_host.rs"]
mod authority_host;

#[cfg(test)]
mod tests {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    use super::authority_host::thread_group_survives_from;
    use super::*;

    /// The mandatory macOS helper remains embedded for its Linux Docker VM.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_build_embeds_the_linux_command_authority() {
        assert!(
            command_authority_available(),
            "this macOS build embeds no command authority; run `rustup target add {}-unknown-linux-musl` and rebuild",
            std::env::consts::ARCH
        );
        assert_eq!(&AUTHORITY_BYTES[..4], b"\x7fELF");
        let machine = u16::from_le_bytes([AUTHORITY_BYTES[18], AUTHORITY_BYTES[19]]);
        // The Docker VM runs the Mac's own architecture: EM_AARCH64 or EM_X86_64.
        assert_eq!(
            machine,
            if cfg!(target_arch = "aarch64") {
                183
            } else {
                62
            }
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn absent_command_deadline_has_no_timer() {
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let mut untimed = Box::pin(wait_for_deadline(clock.clone(), None));
        assert!(futures::poll!(&mut untimed).is_pending());
        wait_for_deadline(clock.clone(), Some(clock.now_ns())).await;
        assert!(futures::poll!(&mut untimed).is_pending());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn malformed_completion_fails_without_waiting_for_host_or_stderr() {
        let (_writer, stderr) = tokio::io::duplex(32);
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();
        let mut completion = None;
        let mut capture = Box::pin(capture_command(
            std::future::pending(),
            &b""[..],
            stderr,
            &mut stdout_bytes,
            &mut stderr_bytes,
            &mut completion,
        ));
        assert!(matches!(
            futures::poll!(&mut capture),
            std::task::Poll::Ready(Err(_))
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ready_header_after_deadline_is_rejected() {
        let clock: Rc<dyn Clock> = crate::docker::frozen_clock::FrozenClock::new();
        let request = DockerExecRequest::new(
            "exact-container",
            ["/bin/sh", "-lc", "true"],
            Default::default(),
            Default::default(),
        );
        let deadline = clock.now_ns();
        assert!(
            read_group_before_deadline(
                clock,
                &request,
                &b"AIPERF-PGID-v1 42 123 42:123\n"[..],
                deadline,
            )
            .await
            .is_err()
        );
    }

    #[test]
    fn group_header_is_bounded_identity_not_shell_input() {
        let group = parse_group(b"AIPERF-PGID-v1 42 123 1:1 42:123").unwrap();
        assert_eq!(group.pgid, 42);
        assert_eq!(group.baseline, "1:1 42:123");
        for invalid in [
            "AIPERF-PGID-v1 1 123 1:123",
            "AIPERF-PGID-v1 42 123 42:124",
            "AIPERF-PGID-v1 42;kill 123",
            "AIPERF-PGID-v1 42 123 42:123 42:123",
            "forged",
        ] {
            assert!(parse_group(invalid.as_bytes()).is_err(), "{invalid}");
        }
    }

    fn framed_output(payload: &[u8], code: i32) -> Vec<u8> {
        let mut bytes = b"AIPERF-PGID-v1 42 123 42:123\n".to_vec();
        for chunk in payload.chunks(8192) {
            bytes.push(1);
            bytes.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            bytes.extend_from_slice(chunk);
        }
        bytes.push(2);
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&code.to_le_bytes());
        bytes
    }

    #[test]
    fn unavailable_authority_refuses_execution_and_retains_exact_container_fence() {
        let request = DockerExecRequest::new(
            "exact-container",
            ["/bin/sh", "-lc", "sleep 600"],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Agent,
            None,
            None,
            "no-network",
            Some(Duration::from_secs(1)),
        );
        let mut cleanup = None;
        assert!(require_authority(b"available", &request, &mut cleanup).is_ok());
        assert!(cleanup.is_none());
        let refusal = require_authority(&[], &request, &mut cleanup).unwrap_err();
        for error in [refusal, cleanup.unwrap().wait(Duration::ZERO).unwrap_err()] {
            let EvalExecutionError::TerminalUncertainty {
                phase,
                container,
                reason,
            } = error
            else {
                panic!("missing helper must retain terminal uncertainty");
            };
            assert_eq!(phase, EvalExecutionPhase::Agent);
            assert_eq!(container, "exact-container");
            assert!(reason.contains("static command-authority helper unavailable"));
            assert!(reason.contains("recovery refused"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn recovery_requires_original_authenticated_completion_and_successful_host_exit() {
        use std::os::unix::process::ExitStatusExt;
        let request = DockerExecRequest::new(
            "exact-container",
            ["/bin/sh", "-lc", "sleep 600"],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Agent,
            None,
            None,
            "no-network",
            Some(Duration::from_secs(1)),
        );
        for code in [124, 137] {
            assert_eq!(
                authenticated_completion(
                    &request,
                    Ok(std::process::ExitStatus::from_raw(0)),
                    Ok(()),
                    Ok(()),
                    Some(code)
                )
                .unwrap(),
                code
            );
        }
        for (status, frame, completion) in [
            (0, Ok(()), None),
            (137 << 8, Ok(()), Some(137)),
            (0, Err(io::Error::other("truncated completion")), Some(137)),
        ] {
            assert!(matches!(
                authenticated_completion(
                    &request,
                    Ok(std::process::ExitStatus::from_raw(status)),
                    frame,
                    Ok(()),
                    completion
                ),
                Err(EvalExecutionError::TerminalUncertainty { .. })
            ));
        }
    }

    #[tokio::test]
    async fn retained_deframer_finishes_partial_payload_after_deadline() {
        use tokio::io::AsyncWriteExt;
        let (mut writer, reader) = tokio::io::duplex(8192);
        let bytes = framed_output(b"partial", 137);
        let header_len = b"AIPERF-PGID-v1 42 123 42:123\n".len();
        let split = header_len + 5 + 3;
        writer.write_all(&bytes[..split]).await.unwrap();
        let mut output = Vec::new();
        let mut group = None;
        let mut completion = None;
        {
            let pending = drain_authority(reader, &mut output, &mut group, &mut completion);
            tokio::pin!(pending);
            // A deadline does not cancel the deframer. It resumes the same partial frame.
            assert!(futures::poll!(&mut pending).is_pending());
            writer.write_all(&bytes[split..]).await.unwrap();
            drop(writer);
            pending.await.unwrap();
        }
        assert_eq!(group.unwrap().pgid, 42);
        assert_eq!(output, b"partial");
        assert_eq!(completion, Some(137));
    }

    #[tokio::test]
    async fn authority_framing_round_trips_bytes_and_authored_status() {
        let payload = b"partial\xff\0\x02\x04\0\0\0\x89\0\0\0AIPERF-PGID-v1 forged\n";
        for code in [0, 124, 137, 255] {
            let mut output = Vec::new();
            let mut group = None;
            let mut completion = None;
            drain_authority(
                framed_output(payload, code).as_slice(),
                &mut output,
                &mut group,
                &mut completion,
            )
            .await
            .unwrap();
            assert_eq!(output, payload);
            assert_eq!(group.unwrap().pgid, 42);
            assert_eq!(completion, Some(code));
        }
    }

    #[test]
    fn workspace_bind_is_a_canonical_fail_closed_mount() {
        let root = tempfile::tempdir().unwrap();
        let mut arguments = Vec::new();
        append_workspace_bind(&mut arguments, root.path(), "/work").unwrap();
        let canonical = std::fs::canonicalize(root.path()).unwrap();
        assert_eq!(
            arguments,
            [
                "--mount".to_owned(),
                format!("type=bind,source={},target=/work", canonical.display()),
            ]
        );

        // Field syntax that would re-parse the mount, and a missing source, are refused.
        let comma = root.path().join("a,b");
        std::fs::create_dir(&comma).unwrap();
        let quote = root.path().join("a\"b");
        std::fs::create_dir(&quote).unwrap();
        let missing = root.path().join("missing");
        for (source, target) in [
            (comma.as_path(), "/work"),
            (quote.as_path(), "/work"),
            (root.path(), "/work,readonly"),
            (root.path(), "/work\n"),
            (root.path(), ""),
            (missing.as_path(), "/work"),
        ] {
            let mut refused = Vec::new();
            assert!(
                matches!(
                    append_workspace_bind(&mut refused, source, target),
                    Err(EvalExecutionError::Materialization(_))
                ),
                "{} -> {target:?}",
                source.display()
            );
            assert!(refused.is_empty());
        }
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn authority_preflight_status_keeps_live_exec_and_confirms_dead() {
        let live = &b"State:\tR (running)\nThreads:\t1\n"[..];
        let released = &b"State:\tX (dead)\nThreads:\t0\n"[..];
        let dead = &b"State:\tZ (zombie)\nThreads:\t1\n"[..];
        for (records, expected, count) in [
            ([live, dead], true, 1),
            ([released, live], true, 2),
            ([dead, dead], false, 2),
        ] {
            let mut calls = 0;
            assert_eq!(
                thread_group_survives_from(|| {
                    let record = records[calls];
                    calls += 1;
                    Ok(record)
                }),
                expected
            );
            assert_eq!(calls, count);
        }
        for error in [1, 2, 3] {
            let mut calls = 0;
            assert!(thread_group_survives_from(|| {
                calls += 1;
                Err::<std::fs::File, _>(std::io::Error::from_raw_os_error(error))
            }));
            assert_eq!(calls, 1, "even vanish conservatively counts alive");
        }
        for malformed in [&b"Threads:\t1\n"[..], &b"State:\tZZ\nThreads:\t1\n"[..]] {
            assert!(thread_group_survives_from(|| Ok(malformed)));
        }
    }

    /// Compiles the authority helper's own source with `rustc --test` and runs
    /// its unit pins; compiler spawn/build failures fail the test. Runtime
    /// `RUSTC` overrides the compiler captured from Cargo at build time.
    /// The mid-scan vanish classification (ENOENT/ESRCH
    /// on open or read, and the kernel's 0/-1/-1 sentinel record — emitted
    /// complete under any state letter by a task released between
    /// do_task_stat's state read and its sighand lock — skip the entry; every
    /// other read or parse failure, including a never-observed zero-byte stat,
    /// stays fail-closed) is pinned there against synthesized readers and
    /// errors, the open arm's own routing through the vanish table, and the
    /// exact probe-captured records, because no host can schedule an ESRCH
    /// between a chosen open and read on demand. The zombie-leader consult
    /// (a leader whose main thread exits while its threads keep
    /// running reports Z with Threads: above 1 and must not count as dead) is
    /// pinned there against synthesized status records and a forked live
    /// shape — a real setsid escapee whose leader is Z with a live worker.
    /// The suite pins old-Z-stat/new-live-status exec, fresh-open dead
    /// confirmation, and confirmation routing through both liveness callers.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn command_authority_source_unit_tests() {
        // Keep writable executable staging outside the parallel test process.
        if crate::docker::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(command_authority_source_unit_tests)
            ),
            &[],
        ) {
            return;
        }
        // Root-run witnesses execute this public test binary as an authored UID;
        // a private inherited TMPDIR must not make its ancestors untraversable.
        let workspace = tempfile::Builder::new()
            .prefix("aiperf-command-authority-tests-")
            .tempdir_in("/tmp")
            .unwrap();
        let binary = workspace.path().join("command-authority-tests");
        let compiler = std::env::var_os("RUSTC")
            .unwrap_or_else(|| crate::execution::command_authority::BUILD_RUSTC.into());
        let compile = std::process::Command::new(&compiler)
            .args([
                "--edition=2024",
                "--test",
                // Mirror build.rs: the helper always builds standalone. Without
                // the cfg, the path-included `operations` module selects the
                // library-only `crate::model` import, which the helper lacks.
                "--cfg",
                "aiperf_command_authority_standalone",
                crate::execution::command_authority::SOURCE_PATH,
                "-o",
            ])
            .arg(&binary)
            .output();
        match compile {
            Ok(output) if output.status.success() => {}
            Ok(output) => panic!(
                "authority helper source unit-test build failed: {}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ),
            Err(error) => {
                panic!(
                    "authority helper source unit-test compiler could not be spawned: {compiler:?}: {error}"
                )
            }
        }
        use std::os::unix::fs::PermissionsExt;

        // A private inherited umask also makes rustc's output owner-only.
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
        let helper = workspace.path().join("command-authority");
        assert!(
            !crate::execution::command_authority::BYTES.is_empty(),
            "embedded authority helper is unavailable"
        );
        std::fs::write(&helper, crate::execution::command_authority::BYTES).unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Root-run source witnesses drop to the authored UID and execute this
        // harness binary; the temporary directory must permit that traversal.
        std::fs::set_permissions(workspace.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let status = std::process::Command::new(&binary)
            .env("AIPERF_TEST_HELPER", &helper)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "authority helper source unit tests failed: {status}"
        );
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn command_authority_source_pins_fail_when_compiler_cannot_spawn() {
        let workspace = tempfile::tempdir().unwrap();
        let non_executable = workspace.path().join("non-executable-rustc");
        std::fs::write(&non_executable, b"not an executable").unwrap();
        let missing = workspace.path().join("missing-rustc");
        for compiler in [&missing, &non_executable] {
            // Child-only environment changes keep the parallel test process untouched.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    // libtest names are crate-relative; `module_path!()` would
                    // prepend `crate::`, so name the test directly.
                    "docker::command_timeout::tests::command_authority_source_unit_tests",
                    "--nocapture",
                ])
                .env("RUSTC", compiler)
                .env("PATH", workspace.path())
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(101), "{output:?}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stdout.contains("running 1 test"), "{stdout}");
            assert!(
                stderr.contains("authority helper source unit-test compiler could not be spawned"),
                "{stderr}"
            );
        }
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn command_authority_source_pins_honor_failing_compiler_override() {
        use std::os::unix::fs::PermissionsExt;

        let workspace = tempfile::tempdir().unwrap();
        let compiler = workspace.path().join("failing-rustc");
        std::fs::write(
            &compiler,
            "#!/bin/sh\nprintf 'compiler-override-witness\\n' >&2\nexit 23\n",
        )
        .unwrap();
        std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o700)).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                // libtest names are crate-relative; `module_path!()` would
                // prepend `crate::`, so name the test directly.
                "docker::command_timeout::tests::command_authority_source_unit_tests",
                "--nocapture",
            ])
            .env("RUSTC", &compiler)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(101), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stdout.contains("running 1 test"), "{stdout}");
        assert!(
            stderr.contains("authority helper source unit-test build failed"),
            "{stderr}"
        );
        assert!(stderr.contains("compiler-override-witness"), "{stderr}");
    }

    #[tokio::test]
    async fn authority_framing_refuses_truncation_and_desynchronization() {
        let bytes = framed_output(b"payload", 137);
        for end in 0..bytes.len() {
            let mut output = Vec::new();
            let mut group = None;
            let mut completion = None;
            assert!(
                drain_authority(&bytes[..end], &mut output, &mut group, &mut completion)
                    .await
                    .is_err(),
                "prefix {end}"
            );
        }
        for suffix in [vec![1], vec![2, 4, 0, 0, 0, 0, 0, 0, 0]] {
            let mut malformed = bytes.clone();
            malformed.extend(suffix);
            assert!(
                drain_authority(malformed.as_slice(), &mut Vec::new(), &mut None, &mut None)
                    .await
                    .is_err()
            );
        }
        let header_len = b"AIPERF-PGID-v1 42 123 42:123\n".len();
        for (kind, length) in [(0, 1_u32), (1, 0), (1, 8193), (2, 3)] {
            let mut malformed = bytes[..header_len].to_vec();
            malformed.push(kind);
            malformed.extend_from_slice(&length.to_le_bytes());
            assert!(
                drain_authority(malformed.as_slice(), &mut Vec::new(), &mut None, &mut None)
                    .await
                    .is_err()
            );
        }
        for code in [-1, 256] {
            assert!(
                drain_authority(
                    framed_output(b"", code).as_slice(),
                    &mut Vec::new(),
                    &mut None,
                    &mut None
                )
                .await
                .is_err()
            );
        }
    }

    #[tokio::test]
    async fn cap_straddling_secret_prefix_is_not_returned() {
        let secret = "credential-secret-value";
        let secrets = std::collections::BTreeMap::from([(
            "TOKEN".to_owned(),
            super::super::SecretValue::new(secret),
        )]);
        for prefix_len in 1..secret.len() {
            let mut bytes = vec![b'x'; MAX_DOCKER_COMMAND_OUTPUT_BYTES - prefix_len];
            bytes.extend_from_slice(secret.as_bytes());
            bytes.extend_from_slice(b"\xffmore-output");
            let mut retained = Vec::new();
            drain_authority(
                framed_output(&bytes, 0).as_slice(),
                &mut retained,
                &mut None,
                &mut None,
            )
            .await
            .unwrap();
            assert_eq!(retained.len(), MAX_DOCKER_COMMAND_OUTPUT_BYTES);
            let redacted = redact_live_output(retained, &secrets).unwrap();
            assert_eq!(
                redacted,
                vec![b'x'; MAX_DOCKER_COMMAND_OUTPUT_BYTES - prefix_len]
            );
        }
        assert_eq!(
            redact_live_output(
                b"\xffcredential-secret-value\xfecredential-".to_vec(),
                &secrets
            )
            .unwrap(),
            b"\xff[REDACTED]\xfe"
        );
    }

    #[tokio::test]
    async fn overlapping_secret_cap_boundaries_preserve_only_unrelated_bytes() {
        for (short, long, retained_suffix) in [
            (
                "credential-",
                "credential-secret-value",
                "credential-secret-",
            ),
            ("abcd", "cdEFGHIJ", "abcdEFG"),
        ] {
            let secrets = std::collections::BTreeMap::from([
                ("SHORT".to_owned(), super::super::SecretValue::new(short)),
                ("LONG".to_owned(), super::super::SecretValue::new(long)),
            ]);
            let safe = b"safe\xff\0";
            for stream in ["stdout", "stderr"] {
                let retained = [safe.as_slice(), retained_suffix.as_bytes()].concat();
                assert_eq!(redact_live_output(retained, &secrets).unwrap(), safe);
                let padding = MAX_DOCKER_COMMAND_OUTPUT_BYTES - retained_suffix.len();
                let mut bytes = vec![b'~'; padding];
                bytes.extend_from_slice(retained_suffix.as_bytes());
                bytes.extend_from_slice(b"HIJmore");
                let mut captured = Vec::new();
                if stream == "stdout" {
                    drain_authority(
                        framed_output(&bytes, 0).as_slice(),
                        &mut captured,
                        &mut None,
                        &mut None,
                    )
                    .await
                    .unwrap();
                } else {
                    drain(bytes.as_slice(), &mut captured).await.unwrap();
                }
                assert_eq!(
                    redact_live_output(captured, &secrets).unwrap(),
                    vec![b'~'; padding]
                );
            }
        }
        let secrets = std::collections::BTreeMap::from([
            ("A".to_owned(), super::super::SecretValue::new("abcd")),
            ("B".to_owned(), super::super::SecretValue::new("cdEFG")),
        ]);
        assert_eq!(
            redact_live_output(b"\xffabcdEFG\xfe".to_vec(), &secrets).unwrap(),
            b"\xff[REDACTED]\xfe"
        );
        let secrets = std::collections::BTreeMap::from([(
            "TINY".to_owned(),
            super::super::SecretValue::new("x"),
        )]);
        assert!(
            redact_live_output(b"x~".repeat(MAX_DOCKER_COMMAND_OUTPUT_BYTES / 2), &secrets)
                .is_err()
        );
    }

    #[tokio::test]
    async fn cancelled_drain_retains_bytes_but_redacts_incomplete_secret() {
        use tokio::io::AsyncWriteExt;
        let (mut writer, reader) = tokio::io::duplex(8192);
        let mut bytes = framed_output(b"partial\xffcredential-secret-", 0);
        // Remove completion, then advertise a longer payload than has arrived: cancellation
        // must retain already-read payload, not a cancelled read_exact's private buffer.
        bytes.truncate(bytes.len() - 9);
        let header_len = b"AIPERF-PGID-v1 42 123 42:123\n".len();
        bytes[header_len + 1..header_len + 5].copy_from_slice(&100_u32.to_le_bytes());
        writer.write_all(&bytes).await.unwrap();
        let mut output = Vec::new();
        let mut group = None;
        let mut completion = None;
        {
            let pending = drain_authority(reader, &mut output, &mut group, &mut completion);
            tokio::pin!(pending);
            assert!(futures::poll!(&mut pending).is_pending());
            // Writer remains open: dropping this pending future is actual capture cancellation.
        }
        assert_eq!(group.unwrap().pgid, 42);
        assert_eq!(output, b"partial\xffcredential-secret-");
        let secrets = std::collections::BTreeMap::from([
            (
                "TOKEN".to_owned(),
                super::super::SecretValue::new("credential-secret-value"),
            ),
            (
                "SHORT".to_owned(),
                super::super::SecretValue::new("credential-"),
            ),
        ]);
        assert_eq!(
            redact_live_output(output, &secrets).unwrap(),
            b"partial\xff"
        );
    }

    #[test]
    fn ordinary_exit_124_is_not_a_deadline() {
        assert!(!DockerExecOutput::new(124, Vec::new(), Vec::new()).is_timed_out());
        let timeout = DockerExecOutput::command_timeout(b"partial".to_vec(), Vec::new());
        assert_eq!(timeout.exit_code(), 124);
        assert!(timeout.is_timed_out());
    }
}
