// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Bounded stream/archive readers and bounded removal with late-create compensation.

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;

pub(super) fn docker_remove_bounded(
    clock: Rc<dyn Clock>,
    arguments: Vec<&str>,
    timeout: Duration,
) -> Result<(), EvalExecutionError> {
    docker_remove_bounded_status(clock, arguments, timeout).map(|_| ())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DockerRemoveStatus {
    Removed,
    Absent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DockerRemovalKind {
    Image,
    Volume,
    Other,
}

fn docker_remove_bounded_status(
    clock: Rc<dyn Clock>,
    arguments: Vec<&str>,
    timeout: Duration,
) -> Result<DockerRemoveStatus, EvalExecutionError> {
    let target = arguments.last().copied().unwrap_or("Docker lease");
    let kind = match arguments.first().copied() {
        Some("image") => DockerRemovalKind::Image,
        Some("volume") => DockerRemovalKind::Volume,
        _ => DockerRemovalKind::Other,
    };
    let stderr = tempfile::tempfile().map_err(|_| EvalExecutionError::ContainerTeardown {
        container: target.to_owned(),
        reason: "could not allocate bounded Docker removal diagnostics".to_owned(),
    })?;
    let mut stderr_reader =
        stderr
            .try_clone()
            .map_err(|_| EvalExecutionError::ContainerTeardown {
                container: target.to_owned(),
                reason: "could not retain bounded Docker removal diagnostics".to_owned(),
            })?;
    let child = Command::new("docker")
        .args(&arguments)
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|_| EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "could not start bounded Docker removal".to_owned(),
        })?;
    let mut process = DockerExecChild { child };
    let mut no_remove = |_target: &str, _: Duration| Ok(());
    let outcome = drive_docker_exec(
        clock,
        &mut process,
        target,
        EvalExecutionPhase::Cleanup,
        timeout,
        &mut no_remove,
        &mut std::thread::sleep,
    );
    stderr_reader
        .seek(SeekFrom::Start(0))
        .map_err(|_| EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "could not read bounded Docker removal diagnostics".to_owned(),
        })?;
    let diagnostics = read_complete_diagnostic(stderr_reader).map_err(|_| {
        EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "could not read bounded Docker removal diagnostics".to_owned(),
        }
    })?;
    classify_bounded_remove_result(target, outcome, &diagnostics, kind)
}

/// Reads a file-backed stderr capture whole, up to
/// [`MAX_DOCKER_COMMAND_OUTPUT_BYTES`]. Redaction needs the complete stream,
/// so an over-budget capture becomes the content-free withheld marker, which
/// no absence matcher accepts, instead of a raw cut that could orphan a
/// credential from its context. The read is bounded even if a descendant is
/// still appending.
pub(super) fn read_complete_diagnostic(diagnostics: impl Read) -> io::Result<Vec<u8>> {
    let mut captured = Vec::new();
    diagnostics
        .take(MAX_DOCKER_COMMAND_OUTPUT_BYTES as u64 + 1)
        .read_to_end(&mut captured)?;
    if captured.len() > MAX_DOCKER_COMMAND_OUTPUT_BYTES {
        return Ok(WITHHELD_DOCKER_DIAGNOSTIC.as_bytes().to_vec());
    }
    Ok(captured)
}

pub(super) fn classify_bounded_remove_result(
    target: &str,
    outcome: Result<(), EvalExecutionError>,
    diagnostics: &[u8],
    kind: DockerRemovalKind,
) -> Result<DockerRemoveStatus, EvalExecutionError> {
    let is_absent = match kind {
        DockerRemovalKind::Image => reports_absent_resource(diagnostics, target, true),
        DockerRemovalKind::Volume => reports_absent_volume(diagnostics, target),
        DockerRemovalKind::Other => reports_absent_resource(diagnostics, target, false),
    };
    match outcome {
        Ok(()) => Ok(DockerRemoveStatus::Removed),
        Err(EvalExecutionError::ProcessFailure(_)) if is_absent => Ok(DockerRemoveStatus::Absent),
        // A failed removal client reports its exit and the complete capture,
        // redacted before the display cut. Timeouts and uncertain outcomes
        // keep the fixed reason: their capture may be incomplete.
        Err(EvalExecutionError::ProcessFailure(status)) => {
            let command = match kind {
                DockerRemovalKind::Image => "docker image",
                DockerRemovalKind::Volume => "docker volume",
                DockerRemovalKind::Other => "docker remove",
            };
            let status = status
                .strip_prefix("docker exec exited with ")
                .unwrap_or(&status);
            Err(EvalExecutionError::ContainerTeardown {
                container: target.to_owned(),
                reason: format!(
                    "bounded Docker removal did not complete cleanly: {}",
                    docker_command_failure(
                        command,
                        target,
                        EvalExecutionPhase::Cleanup,
                        status,
                        &String::from_utf8_lossy(diagnostics),
                    )
                ),
            })
        }
        Err(_) => Err(EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "bounded Docker removal did not complete cleanly".to_owned(),
        }),
    }
}

pub(super) fn compensate_late_docker_create(
    clock: Rc<dyn Clock>,
    target: &str,
    deadline: Duration,
) -> Result<(), EvalExecutionError> {
    compensate_late_create_with(
        clock.clone(),
        target,
        deadline,
        |remaining| {
            docker_remove_bounded_status(
                clock.clone(),
                vec!["rm", "--force", "--volumes", target],
                remaining,
            )
        },
        &mut std::thread::sleep,
    )
}

pub(super) fn compensate_late_create_with<F, W>(
    clock: Rc<dyn Clock>,
    target: &str,
    deadline: Duration,
    mut remove: F,
    wait: &mut W,
) -> Result<(), EvalExecutionError>
where
    F: FnMut(Duration) -> Result<DockerRemoveStatus, EvalExecutionError>,
    W: BlockingWait,
{
    const CREATE_CLEANUP_POLL: Duration = Duration::from_millis(10);
    const CREATE_CLEANUP_SETTLE: Duration = Duration::from_millis(100);
    let deadline_ns = provider_deadline_ns(&clock, deadline);
    let mut quiet_since_ns = clock.now_ns();
    let mut consecutive_absences = 0_u8;
    loop {
        let remaining = remaining_provider_deadline(&clock, deadline_ns, target)?;
        match remove(remaining)? {
            DockerRemoveStatus::Removed => {
                quiet_since_ns = clock.now_ns();
                consecutive_absences = 0;
            }
            DockerRemoveStatus::Absent
                if clock.now_ns().saturating_sub(quiet_since_ns)
                    >= CREATE_CLEANUP_SETTLE.as_nanos() as i64 =>
            {
                consecutive_absences += 1;
                if consecutive_absences == 2 {
                    return Ok(());
                }
            }
            DockerRemoveStatus::Absent => consecutive_absences = 0,
        }
        let remaining = remaining_provider_deadline(&clock, deadline_ns, target)?;
        wait.block_for(remaining.min(CREATE_CLEANUP_POLL));
    }
}

/// Streaming reader for the no-deadline `docker cp` archive route.
///
/// Stderr is captured in an anonymous file rather than a pipe, so neither
/// finishing nor dropping the reader waits on a stderr writer once the CLI
/// has exited; dropping closes the file.
pub(super) struct DockerArchiveReader {
    pub(super) child: Child,
    pub(super) stdout: ChildStdout,
    pub(super) diagnostics: fs::File,
    pub(super) container: String,
    pub(super) is_complete: bool,
}

impl DockerArchiveReader {
    pub(super) fn finish(&mut self) -> io::Result<()> {
        if self.is_complete {
            return Ok(());
        }
        let status = self.child.wait()?;
        self.is_complete = true;
        if status.success() {
            return Ok(());
        }
        // The exited CLI's own writes are complete; the capture is redacted
        // whole before the display cut, or withheld when over budget.
        let diagnostic = self
            .diagnostics
            .seek(SeekFrom::Start(0))
            .and_then(|_| read_complete_diagnostic(&mut self.diagnostics))
            .map_or_else(
                |_| WITHHELD_DOCKER_DIAGNOSTIC.to_owned(),
                |bytes| String::from_utf8_lossy(&bytes).into_owned(),
            );
        Err(io::Error::other(docker_command_failure(
            "docker cp",
            &self.container,
            EvalExecutionPhase::CollectionHook,
            &status.to_string(),
            &diagnostic,
        )))
    }
}

impl Read for DockerArchiveReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.stdout.read(buffer)?;
        if count == 0 {
            self.finish()?;
        }
        Ok(count)
    }
}

impl Drop for DockerArchiveReader {
    fn drop(&mut self) {
        if !self.is_complete && self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

pub(super) struct BoundedArchiveReader {
    pub(super) archive: NamedTempFile,
}

impl Read for BoundedArchiveReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.archive.as_file_mut().read(buffer)
    }
}
