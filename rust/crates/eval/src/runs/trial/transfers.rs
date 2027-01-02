// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task-owned payload transfers and private streamed artifact archives.

use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::task::protocol::{
    ExportRequest, InstallRequest, MemberKind, TransferMember,
};
use crate::model::wire::task::runtime::{TaskCommandContext, TaskRuntimeError};
use aiperf_core::clock::Clock;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    io,
    path::Path,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
};
use tokio::io::{AsyncReadExt, AsyncWrite, AsyncWriteExt};

const MAX_BYTES: u64 = aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES;

fn file_member(path: String, bytes: &[u8], mode: u32) -> TransferMember {
    TransferMember {
        path,
        kind: MemberKind::File,
        mode,
        length: bytes.len() as u64,
        sha256: Sha256::digest(bytes).into(),
    }
}

pub(crate) async fn install_file(
    task: &TaskRuntime,
    owner: &TaskCommandContext,
    clock: &Rc<dyn Clock>,
    destination: &str,
    bytes: Vec<u8>,
) -> Result<(), String> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err("task payload exceeds the artifact envelope".into());
    }
    let destination = Path::new(destination);
    let root = destination
        .parent()
        .and_then(Path::to_str)
        .ok_or("invalid task payload parent")?;
    let name = destination
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid task payload name")?;
    install(
        task,
        clock,
        InstallRequest {
            replace_directories: Vec::new(),
            root: root.into(),
            uid: owner.uid,
            gid: owner.gid,
            members: vec![file_member(name.into(), &bytes, 0o600)],
        },
        bytes,
    )
    .await
}

pub(crate) async fn install_directory(
    task: &TaskRuntime,
    owner: &TaskCommandContext,
    clock: &Rc<dyn Clock>,
    source: &Path,
    destination: &str,
) -> Result<(), String> {
    let destination = Path::new(destination);
    // A root workdir overlay installs at the filesystem root: no parent
    // directory or basename component exists to prefix members with.
    if destination.parent().is_none() {
        let mut members = Vec::new();
        let payload = tempfile::NamedTempFile::new().map_err(|_| "creating task upload spool")?;
        let mut output =
            tokio::fs::File::from_std(payload.reopen().map_err(|_| "opening task upload spool")?);
        let mut entries = Vec::new();
        let mut directory = tokio::fs::read_dir(source)
            .await
            .map_err(|_| "reading task payload directory")?;
        while let Some(entry) = directory
            .next_entry()
            .await
            .map_err(|_| "reading task payload member")?
        {
            entries.push(entry);
        }
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let component = entry.file_name();
            let component = component.to_str().ok_or("non-UTF8 task payload path")?;
            Box::pin(inventory(
                &entry.path(),
                component,
                &mut members,
                &mut output,
            ))
            .await?;
        }
        output
            .flush()
            .await
            .map_err(|_| "flushing task upload spool")?;
        return install_files(
            task,
            clock,
            InstallRequest {
                replace_directories: Vec::new(),
                root: "/".into(),
                uid: owner.uid,
                gid: owner.gid,
                members,
            },
            payload.reopen().map_err(|_| "opening task upload spool")?,
        )
        .await;
    }
    let root = destination
        .parent()
        .and_then(Path::to_str)
        .ok_or("invalid task directory parent")?;
    let name = destination
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid task directory name")?;
    let mut members = Vec::new();
    let payload = tempfile::NamedTempFile::new().map_err(|_| "creating task upload spool")?;
    let mut output =
        tokio::fs::File::from_std(payload.reopen().map_err(|_| "opening task upload spool")?);
    inventory(source, name, &mut members, &mut output).await?;
    output
        .flush()
        .await
        .map_err(|_| "flushing task upload spool")?;
    install_files(
        task,
        clock,
        InstallRequest {
            replace_directories: Vec::new(),
            root: root.into(),
            uid: owner.uid,
            gid: owner.gid,
            members,
        },
        payload.reopen().map_err(|_| "opening task upload spool")?,
    )
    .await
}

async fn inventory(
    source: &Path,
    name: &str,
    members: &mut Vec<TransferMember>,
    output: &mut tokio::fs::File,
) -> Result<(), String> {
    let metadata = tokio::fs::symlink_metadata(source)
        .await
        .map_err(|_| "reading task payload metadata")?;
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o7777
    };
    #[cfg(not(unix))]
    let mode = if metadata.is_dir() { 0o755 } else { 0o644 };
    if metadata.file_type().is_symlink() {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let target = tokio::fs::read_link(source)
                .await
                .map_err(|_| "reading task payload link")?;
            let target = target.as_os_str().as_bytes();
            let mut member = file_member(name.into(), target, mode);
            member.kind = MemberKind::Symlink;
            output
                .write_all(target)
                .await
                .map_err(|_| "writing task upload spool")?;
            members.push(member);
            return Ok(());
        }
        #[cfg(not(unix))]
        return Err("task payload links require Unix".into());
    }
    if metadata.is_dir() {
        members.push(TransferMember {
            path: name.into(),
            kind: MemberKind::Dir,
            mode,
            length: 0,
            sha256: [0; 32],
        });
        let mut directory = tokio::fs::read_dir(source)
            .await
            .map_err(|_| "reading task payload directory")?;
        let mut entries = Vec::new();
        while let Some(entry) = directory
            .next_entry()
            .await
            .map_err(|_| "reading task payload member")?
        {
            entries.push(entry);
        }
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let component = entry.file_name();
            let component = component.to_str().ok_or("non-UTF8 task payload path")?;
            Box::pin(inventory(
                &entry.path(),
                &format!("{name}/{component}"),
                members,
                output,
            ))
            .await?;
        }
    } else if metadata.is_file() {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
        }
        let file = options.open(source).map_err(|_| "opening task payload")?;
        let opened = file
            .metadata()
            .map_err(|_| "reading opened task payload metadata")?;
        if !opened.is_file() || opened.len() != metadata.len() {
            return Err("task payload identity changed".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if opened.dev() != metadata.dev() || opened.ino() != metadata.ino() {
                return Err("task payload identity changed".into());
            }
        }
        let mut input = tokio::fs::File::from_std(file);
        let mut remaining = metadata.len();
        let mut digest = Sha256::new();
        let mut buffer = vec![0; 64 * 1024];
        while remaining > 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            input
                .read_exact(&mut buffer[..count])
                .await
                .map_err(|_| "reading task payload")?;
            digest.update(&buffer[..count]);
            output
                .write_all(&buffer[..count])
                .await
                .map_err(|_| "writing task upload spool")?;
            remaining -= count as u64;
            tokio::task::yield_now().await;
        }
        if input
            .read(&mut buffer[..1])
            .await
            .map_err(|_| "checking task payload end")?
            != 0
        {
            return Err("task payload changed during read".into());
        }
        members.push(TransferMember {
            path: name.into(),
            kind: MemberKind::File,
            mode,
            length: metadata.len(),
            sha256: digest.finalize().into(),
        });
    } else {
        return Err("task payload is not a regular file or directory".into());
    }
    Ok(())
}

async fn install(
    task: &TaskRuntime,
    clock: &Rc<dyn Clock>,
    request: InstallRequest,
    bytes: Vec<u8>,
) -> Result<(), String> {
    let deadline = Deadline::from_timeout(clock.clone(), super::HARNESS_COMMAND_TIMEOUT);
    let receipt = task
        .install(request, Box::new(std::io::Cursor::new(bytes)), &deadline)
        .await
        .map_err(|e| e.to_string())?;
    if receipt.identity() != &task.identity() {
        return Err("task payload receipt identity changed".into());
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) enum ArtifactCollectionFailure {
    /// An exact-generation utility exited normally with nonzero status.
    TerminalFailure {
        kind: crate::runs::trial::ArtifactKind,
    },
    /// Runtime uncertainty never becomes a best-effort utility failure.
    Runtime {
        kind: Option<crate::runs::trial::ArtifactKind>,
        error: TaskRuntimeError,
    },
}
impl ArtifactCollectionFailure {
    pub(crate) fn kind(&self) -> Option<crate::runs::trial::ArtifactKind> {
        match self {
            Self::TerminalFailure { kind } => Some(*kind),
            Self::Runtime { kind, .. } => *kind,
        }
    }
}
impl std::fmt::Display for ArtifactCollectionFailure {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TerminalFailure { .. } => {
                output.write_str("artifact utility exited unsuccessfully")
            }
            Self::Runtime { error, .. } => write!(output, "{error}"),
        }
    }
}
impl std::error::Error for ArtifactCollectionFailure {}

/// Task-owned tar performs selection/exclusions in the task's actual locale.
/// Only raw stdout crosses to private controller disk; no task staging can become
/// a member of the selected tree. Captured metadata remains hostile input.
pub(crate) async fn export_artifact_spool(
    task: &TaskRuntime,
    context: &TaskCommandContext,
    clock: &Rc<dyn Clock>,
    declaration: &crate::model::wire::plan::ArtifactSpec,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> Result<crate::runs::trial::ArtifactPayload, ArtifactCollectionFailure> {
    use crate::model::wire::task::runtime::CommandState;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let kind = probe_artifact_kind(task, context, clock, declaration.source(), cancellation)
        .await
        .map_err(|error| ArtifactCollectionFailure::Runtime { kind: None, error })?;
    let runtime = |error| ArtifactCollectionFailure::Runtime {
        kind: Some(kind),
        error,
    };
    let is_directory = kind.is_directory();
    let command = artifact_tar_command(context, declaration, is_directory).map_err(runtime)?;
    // The pinned Harbor pack command uses 600 seconds. No payload/name/member
    // quota or controller-side approximation of GNU tar/locale matching applies.
    let deadline = Deadline::from_timeout(clock.clone(), std::time::Duration::from_secs(600));
    let capture = capture_harness_command(task, command, &deadline, cancellation)
        .await
        .map_err(runtime)?;
    if capture.settlement().identity() != &task.identity() {
        return Err(runtime(TaskRuntimeError::Identity));
    }
    match capture.settlement().state() {
        CommandState::Exited { exit_code: 0 } => {}
        CommandState::Exited { .. } => {
            return Err(ArtifactCollectionFailure::TerminalFailure { kind });
        }
        _ => return Err(runtime(TaskRuntimeError::Transport)),
    }
    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let cancelled = Arc::new(AtomicBool::new(false));
    let _custody = CancelOnDrop(cancelled.clone());
    let cancellation = cancellation.map(|latch| latch.token().clone());
    let archive = tokio::task::spawn_blocking(move || {
        crate::runs::trial::archive_normalize::normalize(
            capture.file(),
            capture.sha256(),
            capture.length(),
            &mut || {
                if cancelled.load(Ordering::Acquire)
                    || cancellation
                        .as_ref()
                        .is_some_and(|token| token.is_cancelled())
                {
                    Err(io::Error::other("artifact normalization cancelled"))
                } else {
                    Ok(())
                }
            },
        )
    })
    .await
    .map_err(|_| runtime(TaskRuntimeError::Transport))?
    .map_err(|_| runtime(TaskRuntimeError::Protocol))?;
    let mut payload = crate::runs::trial::ArtifactPayload {
        archive,
        is_directory,
    };
    if !is_directory {
        // A selected file/link occupies the declaration's destination itself;
        // retain its original archive name separately in the disk-backed index.
        if payload.archive.members.len() != 1 || payload.archive.members[0].kind == MemberKind::Dir
        {
            return Err(runtime(TaskRuntimeError::Protocol));
        }
        payload.archive.members[0].path.length = 0;
    }
    Ok(payload)
}

async fn probe_artifact_kind(
    task: &TaskRuntime,
    context: &TaskCommandContext,
    clock: &Rc<dyn Clock>,
    source: &str,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> Result<crate::runs::trial::ArtifactKind, TaskRuntimeError> {
    use crate::model::wire::task::protocol::CommandPurpose;
    use crate::model::wire::task::runtime::CommandState;
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err(TaskRuntimeError::Transport);
    }
    let deadline = Deadline::from_timeout(clock.clone(), std::time::Duration::from_secs(10));
    let command = crate::runs::trial::commands::command(
        context,
        CommandPurpose::Harness,
        vec![
            "/bin/sh".into(),
            "-c".into(),
            "test -d \"$1\"".into(),
            "aiperf-artifact-kind".into(),
            source.into(),
        ],
    );
    let previous = task
        .active_session()
        .map(|session| session.command_id().to_owned());
    let mut operation = task.capture_harness_stdout(command, &deadline);
    // Capture registration is synchronous. Do not accept a prior command's
    // terminal as proof that this probe settled or failed before execution.
    let mut session = task
        .active_session()
        .filter(|session| Some(session.command_id()) != previous.as_deref());
    let result = if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            result = &mut operation => result,
            _ = cancellation.token().cancelled() => {
                drop(operation);
                if let Some(session) = &mut session { session.settle(std::time::Duration::from_secs(60)).await?; }
                return Err(TaskRuntimeError::Transport);
            }
        }
    } else {
        operation.await
    };
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err(TaskRuntimeError::Transport);
    }
    match result {
        Ok(probe) => {
            if probe.settlement().identity() != &task.identity() {
                return Err(TaskRuntimeError::Identity);
            }
            match probe.settlement().state() {
                CommandState::Exited { exit_code } => Ok(
                    crate::runs::trial::ArtifactKind::from_directory(exit_code == 0),
                ),
                CommandState::Settled { .. } => {
                    Ok(crate::runs::trial::artifact::payload::suffix_kind(source))
                }
                CommandState::Running => Err(TaskRuntimeError::Transport),
            }
        }
        Err(error) => {
            // Only a retained, identity-proven settled probe can take Harbor's
            // exception fallback. Uncertain framing/transport remains fenced.
            let Some(session) = &mut session else {
                return Err(error);
            };
            match session.observe(std::time::Duration::ZERO).await {
                Ok(observation) if observation.state != CommandState::Running => {}
                _ => return Err(error),
            }
            let terminal = session.settle(std::time::Duration::ZERO).await?;
            if terminal.identity() != &task.identity()
                || terminal.command_id() != session.command_id()
            {
                return Err(TaskRuntimeError::Identity);
            }
            match terminal.state() {
                CommandState::Exited { .. } | CommandState::Settled { .. } => {
                    Ok(crate::runs::trial::artifact::payload::suffix_kind(source))
                }
                CommandState::Running => Err(error),
            }
        }
    }
}

fn artifact_tar_command(
    context: &TaskCommandContext,
    declaration: &crate::model::wire::plan::ArtifactSpec,
    is_directory: bool,
) -> Result<crate::model::wire::task::runtime::TaskCommand, TaskRuntimeError> {
    // The authored list has no CommandRequest argv-count/frame quota. Send a
    // literal POSIX script over existing framed stdin instead of truncating it
    // or writing a staging file inside a possibly selected source directory.
    fn argument(script: &mut Vec<u8>, prefix: &[u8], value: &str) -> Result<(), TaskRuntimeError> {
        if value.contains('\0') {
            return Err(TaskRuntimeError::Admission);
        }
        let extra = value
            .len()
            .checked_mul(4)
            .and_then(|length| length.checked_add(prefix.len() + 3))
            .ok_or(TaskRuntimeError::Admission)?;
        script
            .try_reserve(extra)
            .map_err(|_| TaskRuntimeError::Admission)?;
        script.extend_from_slice(b" '");
        script.extend_from_slice(prefix);
        for byte in value.bytes() {
            if byte == b'\'' {
                script.extend_from_slice(b"'\\''");
            } else {
                script.push(byte);
            }
        }
        script.push(b'\'');
        Ok(())
    }
    let mut script = b"exec tar cf -".to_vec();
    if is_directory {
        for pattern in declaration.exclude() {
            argument(&mut script, b"--exclude=", pattern)?;
        }
        argument(&mut script, b"", "-C")?;
        argument(&mut script, b"", declaration.source())?;
        argument(&mut script, b"", ".")?;
    } else {
        let source = Path::new(declaration.source());
        let parent = source
            .parent()
            .and_then(Path::to_str)
            .filter(|value| !value.is_empty())
            .unwrap_or(".");
        let name = source
            .file_name()
            .and_then(|value| value.to_str())
            .ok_or(TaskRuntimeError::Admission)?;
        argument(&mut script, b"", "-C")?;
        argument(&mut script, b"", parent)?;
        argument(&mut script, b"./", name)?;
    }
    script
        .try_reserve(1)
        .map_err(|_| TaskRuntimeError::Admission)?;
    script.push(b'\n');
    let mut command = crate::runs::trial::commands::command(
        context,
        crate::model::wire::task::protocol::CommandPurpose::Harness,
        vec!["/bin/sh".into(), "-s".into()],
    );
    command.stdin = script;
    Ok(command)
}

#[cfg(test)]
#[test]
fn artifact_tar_script_preserves_unrestricted_literal_patterns_beyond_argv_frame_limits() {
    use crate::model::wire::plan::{ArtifactSpec, ComposeServiceName};
    let context = TaskCommandContext {
        cwd: "/work".into(),
        environment: Default::default(),
        uid: 0,
        gid: 0,
        groups: vec![],
    };
    let mut patterns: Vec<String> = (0..4100)
        .map(|index| format!("never-match-{index:04}"))
        .collect();
    patterns.extend([
        "".into(),
        "./cache/".into(),
        "[[:alpha:]]".into(),
        "quote'\n$(false)`false`\\*".into(),
    ]);
    let declaration = ArtifactSpec::collected_for_service(
        "/work/source'\n".into(),
        None,
        patterns.clone(),
        ComposeServiceName::main(),
    );
    let command = artifact_tar_command(&context, &declaration, true).unwrap();
    assert_eq!(command.argv, ["/bin/sh", "-s"]);
    assert!(command.stdin.len() > crate::model::wire::task::protocol::MAX_FRAME_BYTES);
    let script = String::from_utf8(command.stdin).unwrap();
    assert_eq!(script.matches("--exclude=").count(), patterns.len());
    assert!(script.contains("'--exclude=quote'\\''\n$(false)`false`\\*'"));
    assert!(script.ends_with(" '-C' '/work/source'\\''\n' '.'\n"));
    let bad = ArtifactSpec::collected_for_service(
        "/work".into(),
        None,
        vec!["bad\0value".into()],
        ComposeServiceName::main(),
    );
    assert!(artifact_tar_command(&context, &bad, true).is_err());
}

pub(super) async fn capture_harness_command(
    task: &TaskRuntime,
    command: crate::model::wire::task::runtime::TaskCommand,
    deadline: &Deadline,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> Result<crate::execution::task_runtime::CommandOutputSpool, TaskRuntimeError> {
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err(TaskRuntimeError::Transport);
    }
    let mut operation = task.capture_harness_stdout(command, deadline);
    // Registration is synchronous: retain this exact record before awaiting,
    // never look up a possibly newer command when cancellation arrives.
    let mut session = task.active_session();
    let result = if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            result = &mut operation => result,
            _ = cancellation.token().cancelled() => {
                drop(operation);
                if let Some(session) = &mut session {
                    session.settle(std::time::Duration::from_secs(60)).await?;
                }
                Err(TaskRuntimeError::Transport)
            }
        }
    } else {
        operation.await
    };
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err(TaskRuntimeError::Transport);
    }
    result.map_err(|error| {
        // A failure after registration without a proven terminal is an
        // unproven remote disposition (mid-frame loss), never a clean local
        // failure: surface it as uncertainty so collection cannot grade over
        // it. A failure before registration (no record for this command) is
        // provably local and keeps its exact error.
        let unproven = session
            .as_ref()
            .and_then(|session| session.partial_observation(false).ok())
            .is_some_and(|observation| {
                observation.state == crate::model::wire::task::runtime::CommandState::Running
            });
        if unproven && matches!(error, TaskRuntimeError::Transport) {
            TaskRuntimeError::Uncertain
        } else {
            error
        }
    })
}

pub(crate) async fn export_file(
    task: &TaskRuntime,
    clock: &Rc<dyn Clock>,
    source: &str,
    max: u64,
) -> Result<Vec<u8>, TaskRuntimeError> {
    let deadline = Deadline::from_timeout(clock.clone(), super::HARNESS_COMMAND_TIMEOUT);
    export_optional_file(task, source, max, &deadline)
        .await?
        .ok_or(TaskRuntimeError::Missing)
}

pub(crate) async fn export_optional_file(
    task: &TaskRuntime,
    source: &str,
    max: u64,
    deadline: &Deadline,
) -> Result<Option<Vec<u8>>, TaskRuntimeError> {
    let source = Path::new(source);
    let root = source
        .parent()
        .and_then(Path::to_str)
        .ok_or(TaskRuntimeError::Admission)?;
    let name = source
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or(TaskRuntimeError::Admission)?;
    let bytes = Rc::new(RefCell::new(Vec::new()));
    let writer = BoundedWriter {
        bytes: bytes.clone(),
        max,
    };
    let receipt = task
        .export_optional(
            ExportRequest {
                exclude: Vec::new(),
                root: root.into(),
                paths: vec![name.into()],
                max_bytes: max,
            },
            Box::new(writer),
            deadline,
        )
        .await?;
    if receipt.identity() != &task.identity() {
        return Err(TaskRuntimeError::Identity);
    }
    if receipt.members().is_empty() {
        return if bytes.borrow().is_empty() {
            Ok(None)
        } else {
            Err(TaskRuntimeError::Protocol)
        };
    }
    let [member] = receipt.members() else {
        return Err(TaskRuntimeError::Protocol);
    };
    if member.path != name
        || member.kind != MemberKind::File
        || member.length > max
        || member.length != bytes.borrow().len() as u64
    {
        return Err(TaskRuntimeError::Protocol);
    }
    Ok(Some(std::mem::take(&mut *bytes.borrow_mut())))
}

/// Install controller-owned regular input files; collected artifact links never enter here.
pub(crate) async fn install_files(
    task: &TaskRuntime,
    clock: &Rc<dyn Clock>,
    request: InstallRequest,
    input: std::fs::File,
) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    use tokio::io::AsyncReadExt;

    crate::model::wire::task::protocol::validate_members(&request.members)
        .map_err(|_| "invalid input file inventory")?;
    if request
        .members
        .iter()
        .any(|member| member.kind == MemberKind::Symlink)
    {
        return Err("symbolic links do not grant Install authority".into());
    }
    let replacement = InstallRequest {
        members: request
            .members
            .iter()
            .filter(|member| request.replace_directories.contains(&member.path))
            .cloned()
            .collect(),
        root: request.root.clone(),
        uid: request.uid,
        gid: request.gid,
        replace_directories: request.replace_directories.clone(),
    };
    replacement
        .encode()
        .map_err(|_| "invalid artifact replacement")?;
    let total = request.members.iter().try_fold(0u64, |total, member| {
        total
            .checked_add(member.length)
            .ok_or("artifact length overflow")
    })?;
    if input
        .metadata()
        .map_err(|_| "reading artifact payload")?
        .len()
        != total
    {
        return Err("artifact payload length changed".into());
    }
    let deadline = Deadline::from_timeout(clock.clone(), super::HARNESS_COMMAND_TIMEOUT);
    let mut offset = 0;
    // Bound each request, not the artifact tree. At most 64 maximum-length
    // paths plus their replacement declarations fit within the wire envelope.
    for members in request.members.chunks(64) {
        let bytes: u64 = members.iter().map(|member| member.length).sum();
        let mut part = input.try_clone().map_err(|_| "opening artifact payload")?;
        part.seek(SeekFrom::Start(offset))
            .map_err(|_| "seeking artifact payload")?;
        let batch = InstallRequest {
            members: members.to_vec(),
            replace_directories: request
                .replace_directories
                .iter()
                .filter(|path| members.iter().any(|member| member.path == **path))
                .cloned()
                .collect(),
            root: request.root.clone(),
            uid: request.uid,
            gid: request.gid,
        };
        let receipt = task
            .install(
                batch,
                Box::new(tokio::fs::File::from_std(part).take(bytes)),
                &deadline,
            )
            .await
            .map_err(|error| error.to_string())?;
        if receipt.identity() != &task.identity() {
            return Err("artifact install identity changed".into());
        }
        offset += bytes;
    }
    Ok(())
}

struct BoundedWriter {
    bytes: Rc<RefCell<Vec<u8>>>,
    max: u64,
}
impl AsyncWrite for BoundedWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        input: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut bytes = self.bytes.borrow_mut();
        if input.len() as u64 > self.max.saturating_sub(bytes.len() as u64) {
            return Poll::Ready(Err(io::Error::other("task artifact envelope exceeded")));
        }
        bytes.extend_from_slice(input);
        Poll::Ready(Ok(input.len()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn uploaded_trees_stream_beyond_diagnostic_limits_and_keep_modes() {
        use std::os::unix::fs::PermissionsExt;
        let source = tempfile::tempdir().unwrap();
        std::fs::set_permissions(source.path(), std::fs::Permissions::from_mode(0o750)).unwrap();
        for index in 0..4100 {
            std::fs::write(source.path().join(format!("small-{index:04}")), b"").unwrap();
        }
        let large = std::fs::File::create(source.path().join("large")).unwrap();
        large.set_len(MAX_BYTES + 1).unwrap();
        large
            .set_permissions(std::fs::Permissions::from_mode(0o600))
            .unwrap();
        std::os::unix::fs::symlink("large", source.path().join("link")).unwrap();
        let spool = tempfile::NamedTempFile::new().unwrap();
        let mut output = tokio::fs::File::from_std(spool.reopen().unwrap());
        let mut members = Vec::new();
        let upload = inventory(source.path(), "upload", &mut members, &mut output);
        assert!(
            std::mem::size_of_val(&upload) < 16 * 1024,
            "upload futures must not embed payload buffers"
        );
        upload.await.unwrap();
        output.flush().await.unwrap();
        assert_eq!(members.len(), 4103);
        assert_eq!(members[0].mode, 0o750);
        let large = members
            .iter()
            .find(|member| member.path == "upload/large")
            .unwrap();
        assert_eq!(large.length, MAX_BYTES + 1);
        assert_eq!(large.mode, 0o600);
        let link = members
            .iter()
            .find(|member| member.path == "upload/link")
            .unwrap();
        assert_eq!(link.kind, MemberKind::Symlink);
        assert_eq!(link.length, 5);
        assert_eq!(spool.as_file().metadata().unwrap().len(), MAX_BYTES + 6);
        crate::model::wire::task::protocol::validate_members(&members).unwrap();
    }
}
